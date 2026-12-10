import { describe, expect, it } from 'vitest'
import { shortenLongSilentGaps } from '../src/engine/speech-pauses'

const RATE = 22050
const gap = (seconds: number, amplitude = 0) =>
  new Float32Array(Math.round(seconds * RATE)).fill(amplitude)
const voiced = (seconds: number) => Float32Array.from({ length: Math.round(seconds * RATE) },
  (_, i) => 0.15 * Math.sin(2 * Math.PI * 173 * i / RATE))
const join = (...parts: Float32Array[]) => {
  const result = new Float32Array(parts.reduce((total, part) => total + part.length, 0))
  let at = 0
  for (const part of parts) {
    result.set(part, at)
    at += part.length
  }
  return result
}

describe('natural pacing of neural speech', () => {
  it('shortens only a long digital silence, without changing either spoken phrase', () => {
    const first = voiced(0.8), second = voiced(0.9)
    const input = join(first, gap(1.2), second)
    const original = input.slice()
    const output = shortenLongSilentGaps(input, RATE)
    // Detection rounds to 10 ms frames, leaving the boundary frames intact.
    expect(Math.abs(output.length / RATE - (0.8 + 0.45 + 0.9))).toBeLessThan(0.02)
    expect(output.subarray(0, first.length)).toEqual(first)
    expect(output.subarray(-second.length)).toEqual(second)
    expect(input).toEqual(original)
  })

  it('keeps short pauses, faint audible breath, and leading/trailing silence', () => {
    const input = join(gap(0.9), voiced(0.7), gap(0.5), voiced(0.7),
      gap(1, 0.0005), voiced(0.6), gap(1))
    expect(shortenLongSilentGaps(input, RATE)).toBe(input)
  })

  it('leaves a wholly silent or very short input unchanged', () => {
    const silence = gap(2), short = voiced(0.25)
    expect(shortenLongSilentGaps(silence, RATE)).toBe(silence)
    expect(shortenLongSilentGaps(short, RATE)).toBe(short)
  })
})
