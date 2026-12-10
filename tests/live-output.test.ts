import { readFileSync } from 'node:fs'
import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vitest'

type Worklet = {
  port: { onmessage: (event: { data: { postMessage: () => void; onmessage?: (message: { data: Float32Array }) => void } }) => void }
  process: (inputs: unknown[], outputs: Float32Array[][]) => boolean
}

describe('live tract audio queue', () => {
  it('fades in after buffering and fades out an underrun before restarting', () => {
    let processor!: new () => Worklet
    runInNewContext(readFileSync('src/engine/live-tract-output.js', 'utf8'), {
      sampleRate: 32000,
      AudioWorkletProcessor: class { port = {} },
      registerProcessor: (_name: string, implementation: new () => Worklet) => { processor = implementation },
    })
    const output = new processor()
    let requests = 0
    const input: { postMessage: () => void; onmessage?: (message: { data: Float32Array }) => void } = {
      postMessage: () => { requests++ },
    }
    output.port.onmessage({ data: input })
    expect(requests).toBe(4)
    const receive = () => input.onmessage!({ data: new Float32Array(128).fill(0.5) })
    const render = () => {
      const block = new Float32Array(128)
      expect(output.process([], [[block]])).toBe(true)
      return block
    }
    receive()
    receive()
    expect(render().every(sample => sample === 0)).toBe(true)
    receive()
    const onset = render()
    expect(onset[0]).toBeLessThan(0.01)
    expect(onset.at(-1)).toBeCloseTo(0.5)
    expect(render().every(sample => sample === 0.5)).toBe(true)
    expect(render().every(sample => sample === 0.5)).toBe(true)
    const tail = render()
    expect(tail[0]).toBeGreaterThan(0.49)
    expect(tail.at(-1)).toBe(0)
    expect(render().every(sample => sample === 0)).toBe(true)
    receive(); receive(); receive()
    expect(render().every(sample => sample === 0)).toBe(true)
    receive(); receive()
    expect(render()[0]).toBeLessThan(0.01)
  })
})
