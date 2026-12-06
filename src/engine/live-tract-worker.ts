import { getChimera, NEUTRAL_CONTROLS, type Tract, type TractControls, type Voice } from './chimera'

export type TractRequest = { type: 'init'; wasm: string; voice: Voice }
  | { type: 'controls'; controls: TractControls }
  | { type: 'start'; rate: number; port: MessagePort }
  | { type: 'stop' }
export type TractReply = { type: 'ready' } | { type: 'frame'; tract: Tract } | { type: 'error'; message: string }

let engine: Awaited<ReturnType<typeof getChimera>>
let voice: Voice
let controls = NEUTRAL_CONTROLS
let stream: { vowel: ReturnType<typeof engine.openSustainedVowel>; port: MessagePort } | undefined

function stop() {
  stream?.port.close()
  stream?.vowel.close()
  stream = undefined
}

function report(error: unknown) {
  stop()
  self.postMessage({ type: 'error', message: error instanceof Error ? error.message : '지속 모음을 합성하지 못했습니다.' } satisfies TractReply)
}

self.onmessage = async ({ data }: MessageEvent<TractRequest>) => {
  try {
    switch (data.type) {
      case 'init':
        voice = data.voice
        engine = await getChimera(data.wasm)
        self.postMessage({ type: 'ready' } satisfies TractReply)
        break
      case 'controls': {
        const next = data.controls
        if (next.pitch !== controls.pitch) stream?.vowel.setPitch(next.pitch)
        if (next.tongue !== controls.tongue || next.jaw !== controls.jaw || next.lips !== controls.lips) {
          stream?.vowel.setArticulation(next)
          self.postMessage({ type: 'frame', tract: engine.controlledTract(voice, next) } satisfies TractReply)
        }
        controls = next
        break
      }
      case 'start': {
        stop()
        const { port, rate } = data
        const vowel = engine.openSustainedVowel(voice, controls, rate)
        stream = { port, vowel }
        // Render only when the output queue requests another 20 ms of audio.
        const frames = Math.round(rate * 0.02)
        port.onmessage = () => {
          try {
            const block = vowel.render(frames)
            port.postMessage(block, [block.buffer])
          } catch (error) { report(error) }
        }
        break
      }
      case 'stop':
        stop()
        break
    }
  } catch (error) { report(error) }
}
