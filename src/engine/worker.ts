import { analyze, RATE } from './analysis'
import { demo } from './audio'
import { getChimera, SYNTH_RATE } from './chimera'
import { experiment } from './experiments'
import type { Reply, Request } from './jobs'
import { cleanRecording } from './noise-reduction'
import { simulate } from './physics'
import { calibrateTimbre, estimateReferenceModel, referenceProfile } from './reference-profile'
import { transferVoice } from './voice-transfer'
import { hasHangul, hasLatin, normalizeSpeechText } from './speech-text'
import { applySpeechTimbre } from './timbre'
import { VOWEL_CALIBRATION_VERSION } from './vowel-calibration'

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  const send = (message: Reply, transfer: Transferable[] = []) => self.postMessage(message, { transfer })
  const progress = (fraction: number) => send({ progress: fraction })
  try {
    const run = async () => {
      switch (data.kind) {
        case 'analyze': return analyze(data.samples ?? demo(), data.duration, progress)
        case 'physics': return simulate(data.length / 100, data.cells, data.area1, data.area1, data.loss)
        case 'synthesize': {
          const adjustment = data.mode === 'vowel' ? data.timbre?.find(entry => entry.vowel === data.voice.vowel)?.articulation : undefined
          const result = (await getChimera(data.wasm)).synthesize(data.voice, data.mode, data.text, undefined, adjustment)
          if (data.mode === 'vowel' && data.timbre?.length) {
            result.samples = applySpeechTimbre(result.samples, SYNTH_RATE,
              [{ ipa: data.voice.vowel, kind: 'vowel', t0: 0, t1: result.samples.length / SYNTH_RATE }], data.timbre, progress)
          }
          return result
        }
        case 'inverse': return (await getChimera(data.wasm)).fit(data.target, data.voice, progress)
        case 'transfer': return transferVoice(await getChimera(data.wasm), data.speech, data.voice, progress, data.noiseReduced, data.timbre, data.prosody)
        case 'cleanRecording': return cleanRecording(data.samples, progress)
        case 'voiceModel': {
          const recording = await cleanRecording(data.samples, fraction => progress(0.2 * fraction))
          const analysis = analyze(recording.samples, recording.samples.length / RATE, fraction => progress(0.2 + 0.48 * fraction),
            { averageStableCycles: recording.noiseReduced })
          const { f0, observations, prosody } = referenceProfile(analysis, data.cues)
          if (!observations.length) return { ...recording, analysis }
          const engine = await getChimera(data.wasm)
          const fit = estimateReferenceModel(engine, observations, { ...data.voice, f0: prosody?.f0 ?? f0 ?? observations[0].f0 },
            fraction => progress(0.68 + 0.24 * fraction))
          const timbre = calibrateTimbre(engine, recording.samples, analysis, observations, fit.voice,
            fraction => progress(0.92 + 0.08 * fraction), data.cues)
          return { ...recording, analysis, model: { ...fit, timbre, timbreVersion: VOWEL_CALIBRATION_VERSION, prosody: prosody ?? null } }
        }
        case 'speak': {
          const text = normalizeSpeechText(data.text)
          const engine = await getChimera(data.wasm)
          let dictionary = ''
          if (!hasHangul(text) || hasLatin(text)) {
            const response = await fetch(new URL('cmudict.txt.gz', data.wasm))
            if (!response.ok) throw new Error('영어 발음 사전을 불러올 수 없습니다.')
            const bytes = new Uint8Array(await response.arrayBuffer())
            dictionary = bytes[0] === 31 && bytes[1] === 139
              ? await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text()
              : new TextDecoder().decode(bytes)
          }
          return engine.speak(data.voice, text, dictionary, progress, data.timbre, data.prosody)
        }
        case 'experiment': {
          const engine = ['D', 'E', 'G'].includes(data.id) ? await getChimera(data.wasm) : undefined
          return experiment(data.id, data.voice, data.settings, engine, data.samples, progress)
        }
      }
    }
    const value = await run()
    const transfer = value && 'noiseReduced' in value ? [value.samples.buffer] : []
    send({ value }, transfer)
  } catch (error) { send({ error: error instanceof Error ? error.message : String(error) }) }
}
