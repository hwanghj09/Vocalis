import { describe, expect, it } from 'vitest'
import { meanVoice, SPEAKER_CHANNELS, validSpeaker } from '../src/engine/speaker-profile'

const profile = (...leading: number[]) => Array.from({ length: SPEAKER_CHANNELS }, (_, i) => leading[i] ?? 0)

describe('speaker profile calibration', () => {
  it('reduces a strongly voiced outlier in a recording with a recurring voice', () => {
    const examples = [
      { values: profile(1, 0.03), weight: 10 },
      { values: profile(1, 0.09), weight: 11 },
      { values: profile(1, -0.1), weight: 9 },
      { values: profile(0.08, 1), weight: 13 },
    ]
    const old = meanVoice(examples)
    const current = meanVoice(examples, true)
    expect(current[0]).toBeGreaterThan(old[0])
    expect(Math.abs(current[1])).toBeLessThan(0.35 * Math.abs(old[1]))
    expect(current).toHaveLength(SPEAKER_CHANNELS)
  })

  it('keeps short and previously saved profiles usable', () => {
    const values = profile(0.7, 0.2)
    expect(meanVoice([{ values, weight: 2 }], true)).toEqual(values)
    expect(validSpeaker({ version: 'openvoice-v2', values })).toBe(true)
    expect(validSpeaker({ version: 'openvoice-v2', values: profile(NaN) })).toBe(false)
  })
})
