import { readFile } from 'node:fs/promises'
import { describe, expect, it } from 'vitest'
import { analyze, mean, RATE } from '../src/engine/analysis'
import { resample } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE, VOWELS, type Voice } from '../src/engine/chimera'
import { selectFormantTarget } from '../src/engine/formant-target'

function noise(seed: number) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    return seed / 2 ** 31 - 1
  }
}

function voiced(frequency: (t: number) => number, partials: number[], duration = 1, noiseRms = 0) {
  const nextNoise = noise(81447)
  let phase = 0
  return Float32Array.from({ length: Math.round(RATE * duration) }, (_, i) => {
    phase += 2 * Math.PI * frequency(i / RATE) / RATE
    return partials.reduce((sum, amplitude, p) => sum + amplitude * Math.sin(phase * (p + 1)), 0) + Math.sqrt(3) * noiseRms * nextNoise()
  })
}

// A cascade of real second-order filters with a fractional-pitch pulse train. The
// frequency and radius of each complex pole are fixed independently of the analyzer.
function vowelSignal(f0: number, formants: number[], bandwidths: number[], snr: number) {
  const feedback = formants.map((frequency, i) => {
    const radius = Math.exp(-Math.PI * bandwidths[i] / RATE)
    return [2 * radius * Math.cos(2 * Math.PI * frequency / RATE), radius ** 2]
  })
  const previous = formants.map(() => [0, 0])
  let phase = 0, tail = 0
  const raw = Float32Array.from({ length: RATE * 1.4 }, () => {
    phase += f0 / RATE
    let sample = tail
    tail = 0
    if (phase >= 1) {
      phase -= 1
      tail = phase * RATE / f0
      sample += 1 - tail
    }
    feedback.forEach(([a, b], i) => {
      const memory = previous[i]
      sample += a * memory[0] - b * memory[1]
      memory[1] = memory[0]
      memory[0] = sample
    })
    return sample
  }).subarray(RATE / 5)
  const rms = Math.sqrt(raw.reduce((sum, x) => sum + x * x, 0) / raw.length)
  const nextNoise = noise(formants[0])
  return raw.map(sample => 0.075 * (sample / rms + Math.sqrt(3) * 10 ** (-snr / 20) * nextNoise()))
}

function stat(name: string, results: unknown) {
  if (process.env.VOCALIS_ACCURACY_REPORT) console.log(name, JSON.stringify(results))
}

describe('accuracy against known signals', () => {
  it('tracks low and high notes, weak fundamentals, and noisy voice while rejecting noise', () => {
    const cases = [
      { f0: 65, partials: [0.1, 0.14, 0.09, 0.03], noise: 0.025 },
      { f0: 82.4, partials: [0.12, 0.1, 0.07, 0.03], noise: 0.055 },
      { f0: 157, partials: [0.026, 0.18, 0.025, 0.025], noise: 0.023 },
      { f0: 230, partials: [0, 0.12, 0.12, 0.048], noise: 0.04 },
      { f0: 337, partials: [0.08, 0.1, 0.07], noise: 0.035 },
      { f0: 490, partials: [0.11, 0.04, 0.025], noise: 0.03 },
    ]
    const results = cases.map(({ f0, partials, noise }) => {
      const a = analyze(voiced(() => f0, partials, 1, noise), 1)
      return { expected: f0, measured: a.f0.value, coverage: a.voiced,
        correct: a.frames.filter(frame => frame.f0 !== null && Math.abs(frame.f0 / f0 - 1) <= 0.02).length / a.frames.length }
    })
    const glide = (time: number) => 105 + 200 * time
    const sweep = analyze(voiced(glide, [0.11, 0.08, 0.055], 1, 0.022), 1)
    const glideMae = mean(sweep.frames.flatMap(frame => frame.f0 === null ? [] : [Math.abs(frame.f0 - glide(frame.time))]))
    const noiseOnly = analyze(voiced(() => 100, [], 1, 0.07), 1).voiced
    stat('pitch', { results, glideMae, glideCoverage: sweep.voiced, noiseOnly })
    expect(Math.min(...results.map(result => result.correct))).toBeGreaterThan(0.9)
    expect(glideMae).toBeLessThan(2)
    expect(sweep.voiced).toBeGreaterThan(0.9)
    expect(noiseOnly).toBeLessThan(0.02)
  })

  it('keeps harmonic-to-noise measurements tied to the original audio', () => {
    const partials = [0.1, 0.06, 0.04]
    const noiseRms = 0.02
    const knownHnr = 10 * Math.log10(partials.reduce((sum, a) => sum + a ** 2 / 2, 0) / noiseRms ** 2)
    const analysis = analyze(voiced(() => 197.3, partials, 1, noiseRms), 1)
    expect(analysis.hnr.value).not.toBeNull()
    expect(Math.abs(analysis.hnr.value! - knownHnr)).toBeLessThan(1.2)
    expect(analyze(voiced(() => 197.3, [0.0006]), 1).f0.value).toBeCloseTo(197.3, 0)
  })

  it('recovers four known resonances across tract profiles and tolerates recording noise', () => {
    const cases = [
      { f0: 92.5, formants: [730, 1120, 2510, 3390], bandwidths: [75, 105, 150, 200], snr: 55 },
      { f0: 133.7, formants: [305, 2180, 3010, 3850], bandwidths: [70, 130, 150, 220], snr: 55 },
      { f0: 187.4, formants: [360, 935, 2295, 3215], bandwidths: [65, 95, 130, 205], snr: 55 },
      { f0: 238.6, formants: [430, 1970, 2835, 4020], bandwidths: [80, 125, 185, 240], snr: 50 },
      { f0: 116.2, formants: [580, 1465, 2645, 3510], bandwidths: [95, 125, 150, 200], snr: 30 },
      { f0: 171.3, formants: [680, 1280, 2450, 3370], bandwidths: [90, 110, 155, 210], snr: 24 },
    ]
    const rows = cases.map(({ f0, formants, bandwidths, snr }) => {
      const result = analyze(vowelSignal(f0, formants, bandwidths, snr), 1.2)
      return { f0, snr, expected: formants, observed: result.formants.map(m => m.value), support: result.formants.map(m => m.support) }
    })
    const errors = rows.flatMap(row => row.observed.map((value, i) => value === null ? Infinity : Math.abs(value - row.expected[i])))
    const singleHarmonic = analyze(voiced(() => 197, [0.2]), 1)
    stat('formants', { rows, mae: mean(errors), max: Math.max(...errors), sine: singleHarmonic.formants })
    expect(mean(errors)).toBeLessThan(25)
    expect(Math.max(...errors)).toBeLessThan(100)
    expect(rows.every(row => row.support.every(support => support > 0.7))).toBe(true)
    expect(singleHarmonic.formants.every(m => m.value === null)).toBe(true)
  })

  it('fits a coherent vowel instead of combining observations from different vowels', () => {
    const shortA = vowelSignal(110, [730, 1120, 2510, 3390], [75, 105, 150, 200], 45).subarray(0, RATE / 5)
    const longerI = vowelSignal(135, [305, 2180, 3010, 3850], [70, 130, 150, 220], 45).subarray(0, RATE * 0.52)
    const shortU = vowelSignal(185, [360, 935, 2295, 3215], [65, 95, 130, 205], 45).subarray(0, RATE / 5)
    const gap = RATE / 20
    const input = new Float32Array(shortA.length + longerI.length + shortU.length + 2 * gap)
    input.set(shortA)
    input.set(longerI, shortA.length + gap)
    input.set(shortU, shortA.length + longerI.length + 2 * gap)
    const target = selectFormantTarget(analyze(input, 1.02))
    expect(target).toBeDefined()
    expect(target!.start).toBeGreaterThanOrEqual(0.23)
    expect(target!.end).toBeLessThanOrEqual(0.79)
    expect(Math.abs(target!.frequencies[0] - 305)).toBeLessThan(65)
    expect(Math.abs(target!.frequencies[1] - 2180)).toBeLessThan(90)
    expect(target!.f0).toBeCloseTo(135, 0)
    expect(selectFormantTarget(analyze(voiced(() => 197, [0.2]), 1))).toBeUndefined()
  })
})

describe('accuracy against physical models', async () => {
  const bytes = await readFile('public/engine/chimera_wasm.wasm')
  const { instance } = await WebAssembly.instantiate(new Uint8Array(bytes).buffer)
  const engine = new Chimera(instance)

  it('recovers CHIMERA models between grid points from known transfer peaks', () => {
    const profiles: Partial<Voice>[] = [
      { body: 0.37, jaw: 0.33, vowel: 'a' },
      { body: 0.68, jaw: -0.24, vowel: 'i' },
      { body: 0.18, jaw: 0.41, vowel: 'u' },
      { body: 0.82, jaw: 0.09, vowel: 'e' },
    ]
    const rows = profiles.map(profile => {
      const expected = { ...DEFAULT_VOICE, ...profile }
      const reference = engine.geometry(expected)
      const fit = engine.fit(reference.transfer.formants.slice(0, 4), DEFAULT_VOICE)
      return { expected: profile, measured: { body: fit.voice.body, jaw: fit.voice.jaw, vowel: fit.voice.vowel },
        rmse: fit.best.rmse, lengthError: Math.abs(fit.tract.length - reference.tract.length) }
    })
    stat('inverse', { rows, rmse: mean(rows.map(row => row.rmse)), lengthMae: mean(rows.map(row => row.lengthError)) })
    expect(mean(rows.map(row => row.rmse))).toBeLessThan(8)
    expect(rows.every(row => row.expected.vowel === row.measured.vowel)).toBe(true)
    expect(mean(rows.map(row => row.lengthError))).toBeLessThan(0.1)
  }, 60_000)

  it('separates tract resonances from the glottal source in rendered vowels', () => {
    const rows = VOWELS.map(vowel => {
      const voice = { ...DEFAULT_VOICE, vowel, body: 0.25, f0: 145 }
      const { samples, transfer } = engine.synthesize(voice, 'vowel', '', 1)
      const measured = selectFormantTarget(analyze(resample(samples, SYNTH_RATE), 1))
      return { vowel, measured: measured?.frequencies ?? [], reference: transfer.formants.slice(0, 4) }
    })
    stat('rendered', rows)
    expect(rows.every(row => row.measured.length >= 3)).toBe(true)
    const errors = rows.flatMap(row => row.measured.map((value, i) => Math.abs(value - row.reference[i])))
    expect(mean(errors)).toBeLessThan(65)
    expect(Math.max(...errors)).toBeLessThan(200)
  }, 30_000)
})
