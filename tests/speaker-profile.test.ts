import { describe, expect, it } from 'vitest'
import { acceptsTimbreCorrection, boostQuietSpeech, meanVoice, normalizeSpeakerLevel, refineTimbre, SPEAKER_CHANNELS, validSpeaker } from '../src/engine/speaker-profile'
import { acceptsSpeakerMatch } from '../src/engine/speaker-verifier'
import { matchVoiceBalance, voiceBalance } from '../src/engine/voice-balance'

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

  it('extracts the same normalized signal at different recording levels with silence present', () => {
    const rate = 16000
    const recording = new Float32Array(3 * rate)
    const voice = Float32Array.from({ length: rate }, (_, i) => 0.14 * Math.sin(2 * Math.PI * 179 * i / rate))
    recording.set(voice, rate)
    const normal = normalizeSpeakerLevel(recording, rate)
    const quiet = normalizeSpeakerLevel(recording.map(sample => sample * 0.15), rate)
    expect(quiet).toHaveLength(recording.length)
    expect(quiet.subarray(0, rate).every(sample => sample === 0)).toBe(true)
    expect(normal.every((sample, index) => Math.abs(sample - quiet[index]) < 1e-7)).toBe(true)
    expect(recording.slice(rate, 2 * rate)).toEqual(voice)
  })

  it('boosts quiet speech for conversion, without changing normal takes or stationary noise', () => {
    const rate = 16000
    const recording = new Float32Array(3 * rate)
    const voice = Float32Array.from({ length: rate }, (_, i) => 0.14 * Math.sin(2 * Math.PI * 179 * i / rate))
    recording.set(voice, rate)
    const quiet = recording.map(sample => sample * 0.125)
    expect(boostQuietSpeech(recording, rate)).toBe(recording)
    const improved = boostQuietSpeech(quiet, rate)
    expect(improved).toEqual(normalizeSpeakerLevel(quiet, rate))
    expect(improved.subarray(0, rate).every(sample => sample === 0)).toBe(true)
    expect(improved.length).toBe(quiet.length)
    const stationary = Float32Array.from({ length: rate * 2 }, (_, i) => 0.005 * Math.sin(2 * Math.PI * 180 * i / rate))
    expect(boostQuietSpeech(stationary, rate)).toBe(stationary)
    expect(boostQuietSpeech(new Float32Array(rate), rate)).toEqual(new Float32Array(rate))
  })

  it('accepts a stronger target match and rejects an increase in source voice leakage', () => {
    const target = profile(1, 0, 0)
    const source = profile(0, 1, 0)
    const before = profile(0.85, 0.1, 0.51)
    expect(acceptsTimbreCorrection(before, profile(0.98, 0.06, 0.15), target, source)).toBe(true)
    expect(acceptsTimbreCorrection(before, profile(0.89, 0.43, 0.15), target, source)).toBe(false)
    expect(acceptsTimbreCorrection(before, before, target, source)).toBe(false)
  })

  it('accepts a strong target match even when some features are shared with the source', () => {
    const target = profile(1, 0, 0)
    const source = profile(0.72, 0.69, 0)
    const before = profile(0.85, -0.22, 0.48)
    expect(acceptsTimbreCorrection(before, profile(0.94, 0.02, 0.34), target, source)).toBe(true)
    expect(acceptsTimbreCorrection(before, profile(0.94, 0.29, 0.18), target, source)).toBe(false)
  })

  it('limits the compensation when an output embedding differs sharply from the target', () => {
    const baseline = Float32Array.from(profile(1, 0))
    const corrected = refineTimbre(baseline, profile(1, 0), profile(0, 1), profile(-10, 0))
    expect(corrected[0] - baseline[0]).toBeCloseTo(0.7 * Math.SQRT2)
    expect(corrected[1]).toBe(0)
  })

  it('requires a better target match across the sampled phrases', () => {
    const match = (target: number, source: number, articulation = 0.89) => ({ target, source, articulation })
    const before = [match(0.4, 0.23), match(0.38, 0.19)]
    expect(acceptsSpeakerMatch(before, [match(0.47, 0.25), match(0.42, 0.21)])).toBe(true)
    expect(acceptsSpeakerMatch(before, [match(0.52, 0.25), match(0.34, 0.19)])).toBe(false)
    expect(acceptsSpeakerMatch(before, [match(0.44, 0.43), match(0.44, 0.38)])).toBe(false)
    expect(acceptsSpeakerMatch(before, [match(0.47, 0.25), match(0.42, 0.21, 0.85)])).toBe(false)
    expect(acceptsSpeakerMatch(before.slice(0, 1), [match(0.42, 0.17)])).toBe(false)
  })

  it('matches the reference spectral balance while preserving sample length and level', () => {
    const rate = 16000
    const tone = (sample: number, frequency: number) => Math.sin(2 * Math.PI * sample * frequency / rate)
    const brighter = (amount: number) => Float32Array.from({ length: rate }, (_, i) => 0.2 * tone(i, 400) + amount * tone(i, 3100))
    const recording = brighter(0.11)
    const input = brighter(0.03)
    const output = matchVoiceBalance(input, rate, voiceBalance(recording, rate))
    const level = (samples: Float32Array) => samples.reduce((sum, sample) => sum + sample ** 2, 0)
    const high = (samples: Float32Array) => samples.reduce((sum, sample, i) => sum + sample * tone(i, 3100), 0)
    expect(output).toHaveLength(input.length)
    expect(level(output) / level(input)).toBeCloseTo(1, 6)
    expect(high(output) / high(input)).toBeGreaterThan(1.15)
  })

  it('reduces excess upper-mid resonance toward the reference without changing level', () => {
    const rate = 16000
    const tone = (sample: number, frequency: number) => Math.sin(2 * Math.PI * sample * frequency / rate)
    const vowel = (amount: number) => Float32Array.from({ length: rate }, (_, i) => 0.2 * tone(i, 400) + amount * tone(i, 3100))
    const input = vowel(0.12)
    const output = matchVoiceBalance(input, rate, voiceBalance(vowel(0.03), rate), 0.35)
    const component = (frequency: number) => output.reduce((sum, sample, i) => sum + sample * tone(i, frequency), 0)
    const power = (samples: Float32Array) => samples.reduce((sum, sample) => sum + sample ** 2, 0)
    expect(output).toHaveLength(input.length)
    expect(power(output) / power(input)).toBeCloseTo(1, 6)
    expect(20 * Math.log10(component(3100) / component(400))).toBeLessThan(-7.5)
  })

})
