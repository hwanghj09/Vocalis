import { readFile } from 'node:fs/promises'
import { describe, expect, it } from 'vitest'
import { analyze, mean, RATE } from '../src/engine/analysis'
import { resample } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE, VOWELS } from '../src/engine/chimera'
import { selectFormantTargets } from '../src/engine/formant-target'
import { estimateReferenceModel, referenceProfile } from '../src/engine/reference-profile'
import { estimateTransferModel } from '../src/engine/voice-transfer'

describe('reference calibration', async () => {
  const { instance } = await WebAssembly.instantiate(new Uint8Array(await readFile('public/engine/chimera_wasm.wasm')).buffer)
  const engine = new Chimera(instance)

  it('reduces resonance error on vowels excluded from calibration', () => {
    const profiles = [
      { body: 0.12, jaw: 0.27, f0: 106 },
      { body: 0.28, jaw: -0.17, f0: 134 },
      { body: 0.44, jaw: 0.08, f0: 153 },
      { body: 0.59, jaw: -0.32, f0: 165 },
      { body: 0.76, jaw: 0.35, f0: 202 },
      { body: 0.91, jaw: -0.08, f0: 230 },
    ]
    const results = profiles.map((profile, index) => {
      const reference = { ...DEFAULT_VOICE, ...profile }
      const excluded = VOWELS[index % VOWELS.length]
      const take = new Float32Array(4 * RATE)
      for (const [i, vowel] of VOWELS.filter(vowel => vowel !== excluded).entries()) {
        const voice = { ...reference, vowel, f0: profile.f0 + (i - 1.5) * 5, jaw: profile.jaw + 0.06 * Math.sin(index + i * 2) }
        const rendered = engine.synthesize(voice, 'vowel', '', 0.85)
        take.set(resample(rendered.samples, SYNTH_RATE), i * RATE)
      }

      const analysis = analyze(take, take.length / RATE)
      const { f0, observations } = referenceProfile(analysis)
      const voice = { ...DEFAULT_VOICE, f0: f0! }
      const previous = estimateTransferModel(engine, selectFormantTargets(analysis, 5, 2), voice)
      const current = estimateReferenceModel(engine, observations, voice)
      const expected = engine.geometry({ ...reference, vowel: excluded }).transfer.formants.slice(0, 4)
      const error = (fitted: typeof previous) => {
        const predictions = engine.geometry({ ...fitted.voice, vowel: excluded }).transfer.formants
        return Math.sqrt(mean(expected.map((hz, i) => (hz - predictions[i]) ** 2)))
      }
      return { previous: error(previous), current: error(current), vowel: excluded, calibration: current.calibration }
    })
    const previous = mean(results.map(row => row.previous))
    const current = mean(results.map(row => row.current))
    if (process.env.VOCALIS_ACCURACY_REPORT) console.log('held-out reference vowels', JSON.stringify({ previous, current, results }))
    expect(results.every(row => (row.calibration?.vowels ?? 0) >= 2)).toBe(true)
    expect(current).toBeLessThan(previous * 0.85)
  }, 90_000)

  it('uses stable windows after the first minute and falls back for a single vowel', () => {
    const take = new Float32Array(68 * RATE)
    const voice = { ...DEFAULT_VOICE, body: 0.63, f0: 151 }
    const first = resample(engine.synthesize({ ...voice, vowel: 'i' }, 'vowel', '', 1.2).samples, SYNTH_RATE)
    const last = resample(engine.synthesize({ ...voice, vowel: 'a' }, 'vowel', '', 1.2).samples, SYNTH_RATE)
    take.set(first, RATE)
    take.set(first, 35 * RATE)
    take.set(last, 65 * RATE)
    const { observations } = referenceProfile(analyze(take, take.length / RATE))
    const fitted = estimateReferenceModel(engine, observations, voice)
    expect(observations.some(observation => observation.start > 65)).toBe(true)
    expect(fitted.calibration?.vowels).toBeGreaterThan(1)
    expect(fitted.calibration?.windows).toBeGreaterThanOrEqual(3)
    const single = estimateReferenceModel(engine, [observations[0]], voice)
    expect(single.calibration).toEqual({ windows: 1, vowels: 1 })
    expect(single.voice.vowel).toBe('i')
  }, 60_000)
})
