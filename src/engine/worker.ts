import { analyze, RATE } from './analysis'
import { demo } from './audio'
import { getChimera, SYNTH_RATE, type Voice } from './chimera'
import { experiment } from './experiments'
import type { GeneratedVoice, Reply, Request } from './jobs'
import { cleanRecording } from './noise-reduction'
import type { VoiceConversionOptions } from './openvoice'
import { simulate } from './physics'
import { calibrateTimbre, estimateReferenceModel, referenceProfile } from './reference-profile'
import { transferVoice } from './voice-transfer'
import { hasHangul, hasLatin, normalizeSpeechText } from './speech-text'
import { applySpeechTimbre } from './timbre'
import { VOWEL_CALIBRATION_VERSION } from './vowel-calibration'
import { SPEAKER_PROFILE_REVISION, validSpeaker, type SpeakerProfile } from './speaker-profile'
import type { RecordingCue } from './reference-profile'

async function recordedProfile(wasm: string, reference?: Float32Array, cues?: RecordingCue[], saved?: SpeakerProfile) {
  const previous = validSpeaker(saved) ? saved : undefined
  if (!reference || previous?.revision === SPEAKER_PROFILE_REVISION) return previous
  try {
    const { learnSpeaker } = await import('./openvoice')
    return await learnSpeaker(wasm, reference, cues?.find(cue => cue.section === 'sentences')?.time)
  } catch (error) { console.warn('OpenVoice speaker encoding unavailable', error) }
  return previous
}

async function recordedSpeech(wasm: string, samples: Float32Array, rate: number, steps: number | undefined, speaker: SpeakerProfile | undefined,
  progress: (fraction: number) => void, options?: VoiceConversionOptions): Promise<GeneratedVoice | undefined> {
  if (!speaker) return undefined
  try {
    const { convertVoice } = await import('./openvoice')
    return { samples: await convertVoice(wasm, samples, rate, speaker, steps ?? 0, progress, options), rate, method: 'neural', speaker }
  } catch (error) { console.warn('OpenVoice synthesis unavailable', error) }
  return undefined
}

const withPitch = (voice: Voice, steps = 0): Voice => steps
  ? { ...voice, f0: Math.max(60, Math.min(600, voice.f0 * 2 ** (steps / 12))) } : voice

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
        case 'transfer': {
          const speaker = await recordedProfile(data.wasm, data.reference, data.cues, data.speaker)
          const converted = await recordedSpeech(data.wasm, data.speech, RATE, data.pitchSteps, speaker, progress, { calibrate: true })
          if (converted) return converted
          const { samples } = transferVoice(await getChimera(data.wasm), data.speech, withPitch(data.voice, data.pitchSteps),
            progress, data.noiseReduced, data.timbre, data.prosody)
          return { samples, rate: RATE, method: 'physical', speaker } satisfies GeneratedVoice
        }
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
            fraction => progress(0.92 + 0.05 * fraction), data.cues)
          const speaker = await recordedProfile(data.wasm, recording.samples, data.cues)
          return { ...recording, analysis, model: { ...fit, timbre, timbreVersion: VOWEL_CALIBRATION_VERSION, prosody: prosody ?? null, speaker } }
        }
        case 'speak': {
          const text = normalizeSpeechText(data.text)
          const speaker = await recordedProfile(data.wasm, data.reference, data.cues, data.speaker)
          if (speaker && hasHangul(text) && !hasLatin(text)) {
            try {
              const convert = (samples: Float32Array, rate: number, start: number, end: number, retainConsonants = false) =>
                recordedSpeech(data.wasm, samples, rate, data.pitchSteps, speaker, fraction => progress(start + (end - start) * fraction),
                  { referenceProsody: data.prosody, textTimbre: true, retainConsonants })
              let nativeProgress = 0
              let connectFallback = true
              try {
                const { hasKssVoice, speakWithKoreanStyle } = await import('./korean-style')
                // Keep the short-phrase pronunciation route for voices with a close VITS match.
                connectFallback = !hasKssVoice(speaker.voiceprint)
                const native = await speakWithKoreanStyle(data.wasm, text, speaker, data.pitchSteps ?? 0, fraction => {
                  nativeProgress = 0.32 * fraction
                  progress(nativeProgress)
                })
                if (native) {
                  progress(1)
                  return { ...native, method: 'neural', speaker } satisfies GeneratedVoice
                }
              } catch (error) { console.warn('Reference-guided Korean style unavailable', error) }
              let fallbackStart = nativeProgress
              try {
                const { makeSupertonicSpeech, SUPERTONIC_SPEECH_RATE } = await import('./supertonic')
                const { preservesSpeechDetail } = await import('./consonant-detail')
                const draftEnd = nativeProgress + (1 - nativeProgress) * 0.24
                const draft = await makeSupertonicSpeech(data.wasm, text, fraction => progress(nativeProgress + (draftEnd - nativeProgress) * fraction),
                  undefined, connectFallback)
                fallbackStart = 0.72
                const converted = await convert(draft, SUPERTONIC_SPEECH_RATE, draftEnd, fallbackStart, true)
                if (converted && preservesSpeechDetail(draft, converted.samples, converted.rate)) {
                  return { ...converted, pronunciation: 'korean-supertonic' } satisfies GeneratedVoice
                }
              } catch (error) { console.warn('Supertonic Korean pronunciation unavailable', error) }
              const { makeKoreanSpeech, KOREAN_SPEECH_RATE } = await import('./korean-speech')
              const fallbackSynthesis = fallbackStart + 0.27 * (1 - fallbackStart)
              const spoken = await makeKoreanSpeech(data.wasm, text, fraction => progress(fallbackStart + (fallbackSynthesis - fallbackStart) * fraction))
              const converted = await convert(spoken, KOREAN_SPEECH_RATE, fallbackSynthesis, 1)
              if (converted) return { ...converted, pronunciation: 'korean-vits' } satisfies GeneratedVoice
            } catch (error) { console.warn('Korean neural pronunciation unavailable', error) }
          }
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
          const adjusted = withPitch(data.voice, data.pitchSteps)
          const source = speaker ? data.voice : adjusted
          const samples = engine.speak(source, text, dictionary,
            fraction => progress((speaker ? 0.36 : 1) * fraction), data.timbre, data.prosody)
          const converted = await recordedSpeech(data.wasm, samples, SYNTH_RATE, data.pitchSteps, speaker, fraction => progress(0.36 + 0.64 * fraction))
          if (converted) return converted
          const fallback = source === adjusted ? samples : engine.speak(adjusted, text, dictionary, undefined, data.timbre, data.prosody)
          return { samples: fallback, rate: SYNTH_RATE, method: 'physical', speaker } satisfies GeneratedVoice
        }
        case 'experiment': {
          const engine = ['D', 'E', 'G'].includes(data.id) ? await getChimera(data.wasm) : undefined
          return experiment(data.id, data.voice, data.settings, engine, data.samples, progress)
        }
      }
    }
    const value = await run()
    const transfer = value && 'samples' in value && value.samples.buffer instanceof ArrayBuffer ? [value.samples.buffer] : []
    send({ value }, transfer)
  } catch (error) { send({ error: error instanceof Error ? error.message : String(error) }) }
}
