import { readFile } from 'node:fs/promises'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { analyze, mean, median, RATE } from '../src/engine/analysis'
import { resample } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE, VOWELS } from '../src/engine/chimera'
import { CLEANUP_RATE, cleanRecording } from '../src/engine/noise-reduction'
import { reduceSteadyNoise } from '../src/engine/spectral-cleanup'
import { estimateReferenceModel, referenceProfile } from '../src/engine/reference-profile'

function snr(clean: Float32Array, recorded: Float32Array) {
  let signal = 0, residual = 0
  for (const [i, sample] of clean.entries()) {
    signal += sample ** 2
    residual += (recorded[i] - sample) ** 2
  }
  return 10 * Math.log10(signal / residual)
}

function background(length: number, seed: number, type: 'fan' | 'changing' | 'hiss') {
  let low = 0
  return Float32Array.from({ length }, (_, i) => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    const white = seed / 2 ** 31 - 1
    const time = i / CLEANUP_RATE
    low = 0.96 * low + 0.04 * white
    if (type === 'fan') return 1.6 * low + 0.35 * Math.sin(2 * Math.PI * 60 * time) + 0.24 * white
    if (type === 'changing') return (0.4 + 0.6 * Math.abs(Math.sin(3 * time))) * (0.9 * white + 1.5 * low)
    return white
  })
}

describe('recording noise reduction', async () => {
  const { instance } = await WebAssembly.instantiate(new Uint8Array(await readFile('public/engine/chimera_wasm.wasm')).buffer)
  const engine = new Chimera(instance)

  // The package checks for a browser worker before constructing its embedded WASM.
  beforeAll(() => vi.stubGlobal('WorkerGlobalScope', class WorkerGlobalScope {}))
  afterAll(() => vi.unstubAllGlobals())

  it('reduces background noise and improves fit on separately evaluated vowels', async () => {
    const results = []
    for (const [index, type] of (['fan', 'changing', 'hiss'] as const).entries()) {
      const clean = new Float32Array(6 * CLEANUP_RATE)
      const vowels = VOWELS.map((vowel, i) => {
        const voice = { ...DEFAULT_VOICE, vowel, f0: 110 + index * 44 + i * 2.5, body: 0.24 + index * 0.28, jaw: 0.1 }
        const rendered = engine.synthesize(voice, 'vowel', '', 0.8)
        const start = 0.6 + i
        const rms = Math.sqrt(rendered.samples.reduce((sum, sample) => sum + sample ** 2, 0) / rendered.samples.length)
        clean.set(rendered.samples.map(sample => 0.11 * sample / rms), Math.round(start * CLEANUP_RATE))
        return { f0: voice.f0, start, frequencies: rendered.transfer.formants.slice(0, 4) }
      })
      const noise = background(clean.length, 1528 + index * 41, type)
      const ratio = Math.sqrt(clean.reduce((sum, sample) => sum + sample ** 2, 0) / noise.reduce((sum, sample) => sum + sample ** 2, 0))
      const input = clean.map((sample, i) => sample + 10 ** (-(7 + index * 2) / 20) * ratio * noise[i])
      const noisy = resample(input, SYNTH_RATE)
      const truth = resample(clean, SYNTH_RATE)
      const reduced = await cleanRecording(input)
      expect(reduced.noiseReduced).toBe(true)
      expect(reduced.samples).toHaveLength(noisy.length)
      const metrics = (samples: Float32Array, averageStableCycles: boolean) => {
        const analysis = analyze(samples, 6, undefined, { averageStableCycles })
        const pitchErrors = vowels.map(({ start, f0 }) => {
          const frames = analysis.frames.filter(frame => frame.time > start + 0.2 && frame.time < start + 0.65)
          const pitches = frames.flatMap(frame => frame.f0 ?? [])
          expect(pitches.length).toBeGreaterThan(10)
          return Math.abs(median(pitches) - f0)
        })
        const heldOut = vowels[4]
        const frames = analysis.frames.filter(frame => frame.time < heldOut.start)
        const { observations } = referenceProfile({ ...analysis, frames })
        const f0 = median(frames.flatMap(frame => frame.f0 ?? []))
        const model = estimateReferenceModel(engine, observations, { ...DEFAULT_VOICE, f0 })
        const predicted = engine.geometry({ ...model.voice, vowel: VOWELS[4] }).transfer.formants
        const fit = Math.sqrt(mean(heldOut.frequencies.map((value, i) => (value - predicted[i]) ** 2)))
        return { snr: snr(truth, samples), f0Error: mean(pitchErrors), fit }
      }
      const before = metrics(noisy, false)
      const after = metrics(reduced.samples, true)
      expect(after.snr - before.snr).toBeGreaterThan(5)
      expect(after.f0Error).toBeLessThan(1)
      results.push({ type, before, after })
    }
    const before = mean(results.map(row => row.before.fit))
    const after = mean(results.map(row => row.after.fit))
    if (process.env.VOCALIS_ACCURACY_REPORT) console.log('noisy reference recordings', JSON.stringify({ before, after, results }))
    expect(after).toBeLessThan(before * 0.65)
  }, 60000)

  it('reduces the noise floor while preserving a brief high-frequency release', () => {
    const noise = background(2 * RATE, 42, 'hiss').map(sample => 0.025 * sample)
    const clean = noise.map((_, i) => {
      const time = i / RATE
      if (time >= 0.4 && time < 0.8) return 0.15 * Math.sin(2 * Math.PI * 175 * time)
      if (time >= 0.9 && time < 0.93) return 0.035 * Math.sin(2 * Math.PI * 3100 * time)
      return 0
    })
    const input = noise.map((sample, i) => sample + clean[i])
    const reduced = reduceSteadyNoise(input)!
    const pausePower = (samples: Float32Array) => samples.subarray(1.2 * RATE, 1.8 * RATE)
      .reduce((power, sample) => power + sample ** 2, 0)
    const release = clean.subarray(0.9 * RATE, 0.93 * RATE)
    const energy = release.reduce((power, sample) => power + sample ** 2, 0)
    const retained = release.reduce((dot, sample, i) => dot + sample * reduced[i + 0.9 * RATE], 0)
    expect(reduced).toHaveLength(input.length)
    expect(pausePower(reduced) / pausePower(input)).toBeLessThan(0.055)
    expect(retained / energy).toBeGreaterThan(0.95)
  })

  it('preserves a quiet-room take and reduces noise in a vowel with no pauses', async () => {
    const voice = { ...DEFAULT_VOICE, f0: 149, vowel: 'a' as const }
    const rendered = engine.synthesize(voice, 'vowel', '', 2)
    const cleanTake = new Float32Array(3 * CLEANUP_RATE)
    cleanTake.set(rendered.samples, CLEANUP_RATE / 2)
    const quiet = await cleanRecording(cleanTake)
    expect(quiet.noiseReduced).toBe(false)
    expect(quiet.samples).toEqual(resample(cleanTake, SYNTH_RATE))

    const continuous = rendered.samples.slice(CLEANUP_RATE / 4, 1.65 * CLEANUP_RATE + 7)
    const rms = Math.sqrt(continuous.reduce((sum, sample) => sum + sample ** 2, 0) / continuous.length)
    const truth = continuous.map(sample => 0.1 * sample / rms)
    const noise = background(truth.length, 3839, 'changing')
    const input = truth.map((sample, i) => sample + 0.11 * noise[i])
    const expected = resample(truth, SYNTH_RATE)
    const raw = resample(input, SYNTH_RATE)
    const filtered = await cleanRecording(input)
    expect(filtered.noiseReduced).toBe(true)
    expect(filtered.samples).toHaveLength(expected.length)
    expect(snr(expected, filtered.samples)).toBeGreaterThan(snr(expected, raw) + 1)
    expect(analyze(filtered.samples, 2).f0.value).toBeCloseTo(voice.f0, 0)
  }, 20000)

  it('suppresses continuously noisy input without turning it into a usable vowel', async () => {
    const input = background(CLEANUP_RATE + 11, 901, 'hiss').map(sample => sample * 0.11)
    const raw = resample(input, SYNTH_RATE)
    const filtered = await cleanRecording(input)
    const power = (samples: Float32Array) => samples.reduce((sum, sample) => sum + sample ** 2, 0)
    expect(filtered.noiseReduced).toBe(true)
    expect(filtered.samples).toHaveLength(raw.length)
    expect(power(filtered.samples)).toBeLessThan(power(raw) * 0.2)
    expect(referenceProfile(analyze(filtered.samples, 2)).observations).toHaveLength(0)
  })
})
