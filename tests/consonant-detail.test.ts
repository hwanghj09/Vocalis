import { describe, expect, it } from 'vitest'
import { preservesSpeechDetail, restoreConsonantDetail } from '../src/engine/consonant-detail'

const RATE = 22050

describe('consonant detail in converted speech', () => {
  it('restores a weak short consonant while keeping the aligned waveform length', () => {
    const vowel = (i: number) => 0.18 * Math.sin(2 * Math.PI * 162 * i / RATE)
    const sample = (i: number, level: number) => {
      const elapsed = i / RATE - 0.35
      return elapsed >= 0 && elapsed < 0.07 ? level * Math.sin(i * i * 0.131) : vowel(i)
    }
    const draft = Float32Array.from({ length: RATE }, (_, i) => sample(i, 0.08))
    const converted = Float32Array.from({ length: RATE }, (_, i) => sample(i, 0.01))
    const restored = restoreConsonantDetail(draft, new Float32Array(converted), RATE)
    const transient = (audio: Float32Array) => audio.subarray(Math.ceil(0.37 * RATE), Math.floor(0.40 * RATE))
      .reduce((sum, value) => sum + value * value, 0)
    expect(transient(restored)).toBeGreaterThan(transient(converted) * 2)
    expect(restored).toHaveLength(draft.length)
    expect(restored.subarray(0, RATE / 5)).toEqual(converted.subarray(0, RATE / 5))
  })

  it('rejects shifted articulation even when the duration still matches', () => {
    const draft = Float32Array.from({ length: RATE }, (_, i) => i < 0.2 * RATE || i > 0.7 * RATE ? 0
      : 0.08 * Math.sin(i * i * 0.23) * Math.sin(2 * Math.PI * 3 * i / RATE))
    const shifted = new Float32Array(draft.length)
    shifted.set(draft.subarray(0, draft.length - RATE / 5), RATE / 5)
    expect(preservesSpeechDetail(draft, draft, RATE)).toBe(true)
    expect(preservesSpeechDetail(draft, shifted, RATE)).toBe(false)
  })
})
