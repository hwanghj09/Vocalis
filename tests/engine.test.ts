import { readFile } from 'node:fs/promises'
import { describe, expect, it } from 'vitest'
import { analyze, powerSpectrum, RATE, spectralDistance } from '../src/engine/analysis'
import { demo, resample, wav } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE, VOWELS } from '../src/engine/chimera'
import { DEFAULT_PHYSICS, experiment } from '../src/engine/experiments'
import { fitTube, modes, oscillator, reflection, reflectionExperiment, simulate } from '../src/engine/physics'

const tone = (hz: number, seconds: number, rate = RATE) => Float32Array.from({ length: rate * seconds }, (_, i) => 0.2 * Math.sin(2 * Math.PI * hz * i / rate))

describe('acoustic measurements', () => {
  it('finds a known fundamental and a finite FFT across resampling', () => {
    const x = resample(tone(197, 1, 48000), 48000)
    const read = analyze(x, 1)
    expect(read.f0.value).toBeCloseTo(197, 0)
    expect(read.voiced).toBeGreaterThan(0.98)
    expect(read.jitter.value).not.toBeNull()
    const spectrum = Array.from(powerSpectrum(tone(250, 1024 / RATE)))
    expect(spectrum.indexOf(Math.max(...spectrum)) * RATE / 1024).toBe(250)
    expect(spectralDistance(read.spectrum, read.spectrum)).toBe(0)
  })

  it('handles silent, short, and non-finite inputs explicitly', () => {
    const silence = analyze(new Float32Array(RATE), 5)
    expect(silence.f0.value).toBeNull()
    expect(silence.hnr.value).toBeNull()
    expect(silence.formants.every(f => f.support === 0)).toBe(true)
    expect(silence.warnings.length).toBeGreaterThan(0)
    expect(() => analyze(new Float32Array(50))).toThrow()
    expect(() => analyze(new Float32Array(RATE).fill(NaN))).toThrow()
  })

  it('produces deterministic, labelled PCM with an intact data chunk', async () => {
    const a = demo(1), b = demo(1)
    expect(a).toEqual(b)
    const raw = await wav(a, RATE, true).arrayBuffer()
    const text = new TextDecoder().decode(raw)
    const view = new DataView(raw)
    expect(text.slice(0, 12)).toMatch(/^RIFF.{4}WAVE/s)
    expect(text).toContain('SYNTHETIC VOICE - VOCALIS')
    const data = text.indexOf('data')
    // Decode as one-byte characters when indexing the binary header.
    const byteAt = Array.from(new Uint8Array(raw).slice(0, 100), x => String.fromCharCode(x)).join('').indexOf('data')
    expect(data).toBeGreaterThan(36)
    expect(view.getUint32(byteAt + 4, true)).toBe(a.length * 2)
    expect(view.getUint32(4, true)).toBe(raw.byteLength - 8)
  })
})

describe('elementary physics', () => {
  it('matches a closed/open tube spectrum and refines coarse errors', () => {
    const coarse = simulate(0.17, 24, 4, 4)
    const fine = simulate(0.17, 96, 4, 4)
    const totalError = (data: typeof fine) => data.measured.reduce<number>((sum, x, i) => sum + Math.abs((x ?? 0) - data.predicted[i]), 0)
    expect(fine.measured[0]).toBeCloseTo(343 / 0.68, -1)
    expect(totalError(fine)).toBeLessThan(totalError(coarse))
    expect(fitTube(fine.measured as number[]).length).toBeCloseTo(0.17, 2)
    expect(modes(0.17)[1] / modes(0.17)[0]).toBeCloseTo(3, 12)
  })

  it('checks reflection, damping, and invalid numerical inputs', () => {
    const result = reflection(4, 1)
    expect(result.coefficient).toBe(0.6)
    expect(result.reflected + result.transmitted).toBe(1)
    expect(reflectionExperiment(0.17, 80, 4, 1).numerical).toBeCloseTo(0.6, 1)
    const energy = (loss: number) => simulate(0.17, 64, 4, 4, loss).trace.slice(-300).reduce((sum, x) => sum + x ** 2, 0)
    expect(energy(30)).toBeLessThan(energy(0))
    expect(oscillator(0.0001, 80)).toBeCloseTo(142.35, 1)
    expect(() => simulate(0.17, 64, 4, 4, 0, 1.1)).toThrow()
  })
})

describe('CHIMERA integration', async () => {
  const bytes = await readFile('public/engine/chimera_wasm.wasm')
  const { instance } = await WebAssembly.instantiate(new Uint8Array(bytes).buffer)
  const engine = new Chimera(instance)

  it('renders all supported vowels, an IPA sequence, and a melody with telemetry', () => {
    for (const vowel of VOWELS) {
      const result = engine.synthesize({ ...DEFAULT_VOICE, vowel }, 'vowel', '', 0.7)
      expect(result.samples.length).toBe(0.7 * SYNTH_RATE)
      expect(result.samples.some(x => Math.abs(x) > 0.00001)).toBe(true)
      expect(result.tract.length).toBeGreaterThan(5)
      expect(result.telemetry.at(-5)?.rms.some(x => x > 0)).toBe(true)
    }
    expect(engine.synthesize(DEFAULT_VOICE, 'ipa', 'ma mi mu').samples.length).toBeGreaterThan(SYNTH_RATE / 2)
    const melody = engine.synthesize(DEFAULT_VOICE, 'song')
    expect(melody.samples.length).toBe(3.2 * SYNTH_RATE)
    expect(Math.max(...melody.telemetry.map(t => t.f0))).toBeGreaterThan(DEFAULT_VOICE.f0 * 1.25)
  }, 30_000)

  it('recovers a known transfer model and emits deterministic experiment rows', () => {
    const voice = { ...DEFAULT_VOICE, body: 0.25, jaw: 0.18 }
    const { transfer } = engine.geometry(voice)
    const fit = engine.fit(transfer.formants.slice(0, 3), voice)
    expect(fit.best.rmse).toBeLessThan(0.01)
    expect(fit.voice.vowel).toBe(voice.vowel)
    expect(fit.voice.body).toBe(voice.body)
    const a = experiment('A', voice, DEFAULT_PHYSICS, undefined, demo(5), () => {})
    expect(a.rows[0].F0_Hz).toBeGreaterThan(100)
    expect(a.rows[0].repeat_delta_Hz).toBe(0)
    expect(a.rows.at(-1)?.status).toBe('insufficient audio')
    const b = experiment('B', voice, DEFAULT_PHYSICS, undefined, undefined, () => {})
    expect(b.rows).toHaveLength(12)
    expect(b.rows.every(row => typeof row.FDTD_Hz === 'number')).toBe(true)
  }, 60_000)
  it('runs all research protocols with a deterministic synthetic reference', () => {
    const input = demo()
    const run = (id: Parameters<typeof experiment>[0]) => experiment(id, DEFAULT_VOICE, DEFAULT_PHYSICS, engine, input, () => {})
    const a = run('A')
    const c = run('C'), d = run('D'), e = run('E'), f = run('F'), g = run('G')
    expect(a.rows.every(row => row.status === 'measured' && row.repeat_delta_Hz === 0)).toBe(true)
    expect(c.rows[0].R_FDTD).toBeCloseTo(0.6, 1)
    expect(d.rows.every(row => Number(row.F1_Hz) > 0 && Number(row.F2_Hz) > Number(row.F1_Hz))).toBe(true)
    expect(e.rows[0].length_error_cm).toBeCloseTo(0, 10)
    expect(e.rows.slice(1).some(row => typeof row.formant_RMSE_Hz === 'number')).toBe(true)
    expect(f.rows).toHaveLength(8)
    expect(f.rows.every(row => row.modes_found === 4 && row.stable === 'finite')).toBe(true)
    expect(g.rows.find(row => row.metric === 'Spectral distance (dB)')?.absolute_error).toBeGreaterThan(0)
    if (process.env.VOCALIS_RESEARCH_OUTPUT) console.log(JSON.stringify({ A: a.rows, E: e.rows, F: f.rows }, null, 2))
  }, 60_000)

})
