import { analyze, RATE } from './analysis'
import { demo } from './audio'
import { getChimera } from './chimera'
import { experiment } from './experiments'
import type { Reply, Request } from './jobs'
import { simulate } from './physics'
import { referenceProfile } from './reference-profile'
import { estimateTransferModel, transferVoice } from './voice-transfer'
import { hasHangul, hasLatin, normalizeSpeechText } from './speech-text'

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  const send = (message: Reply) => self.postMessage(message)
  const progress = (fraction: number) => send({ progress: fraction })
  try {
    const run = async () => {
      switch (data.kind) {
        case 'analyze': return analyze(data.samples ?? demo(), data.duration, progress)
        case 'physics': return simulate(data.length / 100, data.cells, data.area1, data.area1, data.loss)
        case 'synthesize': return (await getChimera(data.wasm)).synthesize(data.voice, data.mode, data.text)
        case 'inverse': return (await getChimera(data.wasm)).fit(data.target, data.voice, progress)
        case 'transferModel': return estimateTransferModel(await getChimera(data.wasm), data.observations, data.voice, progress)
        case 'transfer': return transferVoice(await getChimera(data.wasm), data.speech, data.voice, progress)
        case 'voiceModel': {
          const analysis = analyze(data.samples, data.samples.length / RATE, fraction => progress(0.62 * fraction))
          const { f0, observations } = referenceProfile(analysis, data.cues)
          const model = observations.length ? estimateTransferModel(
            await getChimera(data.wasm), observations, { ...data.voice, f0: f0 ?? observations[0].f0 },
            fraction => progress(0.62 + 0.38 * fraction),
          ) : undefined
          return { analysis, model }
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
          return engine.speak(data.voice, data.text, dictionary, progress)
        }
        case 'experiment': {
          const engine = ['D', 'E', 'G'].includes(data.id) ? await getChimera(data.wasm) : undefined
          return experiment(data.id, data.voice, data.settings, engine, data.samples, progress)
        }
      }
    }
    send({ value: await run() })
  } catch (error) { send({ error: error instanceof Error ? error.message : String(error) }) }
}
