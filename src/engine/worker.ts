import { analyze } from './analysis'
import { demo } from './audio'
import { getChimera } from './chimera'
import { experiment } from './experiments'
import type { Reply, Request } from './jobs'
import { simulate } from './physics'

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
        case 'experiment': {
          const engine = ['D', 'E', 'G'].includes(data.id) ? await getChimera(data.wasm) : undefined
          return experiment(data.id, data.voice, data.settings, engine, data.samples, progress)
        }
      }
    }
    send({ value: await run() })
  } catch (error) { send({ error: error instanceof Error ? error.message : String(error) }) }
}
