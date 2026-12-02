import { readFile } from 'node:fs/promises'
import { describe, expect, it } from 'vitest'
import { analyze, mean, RATE, spectralDistance } from '../src/engine/analysis'
import { resample } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE } from '../src/engine/chimera'
import { calibrateTimbre, estimateReferenceModel, referenceProfile, type RecordingCue } from '../src/engine/reference-profile'
import type { TimbreProfile } from '../src/engine/timbre'
import { RECORDING_VOWELS, type VowelArticulation } from '../src/engine/vowel-calibration'
import { transferVoice } from '../src/engine/voice-transfer'

describe('Korean vowel calibration', async () => {
  const { instance } = await WebAssembly.instantiate(new Uint8Array(await readFile('public/engine/chimera_wasm.wasm')).buffer)
  const engine = new Chimera(instance)

  it('fits distinct 어 and 으 articulations and improves held-out Korean speech', () => {
    const fixtures = [
      { body: 0.26, f0: 130, ʌ: { jaw: 0.32, tongue: -0.61 }, ɯ: { jaw: 0.18, tongue: 0.65 }, omit: undefined },
      { body: 0.72, f0: 179, ʌ: { jaw: -0.27, tongue: 0.57 }, ɯ: { jaw: 0.28, tongue: 0.42 }, omit: 'e' },
    ]
    const results = fixtures.map(({ body, f0, ʌ, ɯ, omit }) => {
      const person = { ...DEFAULT_VOICE, body, f0 }
      const shapes = new Map<string, VowelArticulation>([['ʌ', ʌ], ['ɯ', ɯ]])
      const interval = 1.12
      const end = RECORDING_VOWELS.length * interval
      const recording = new Float32Array(Math.round(end * RATE))
      for (const [index, { vowel }] of RECORDING_VOWELS.entries()) {
        if (vowel === omit) continue
        const audio = engine.renderCalibrationVowel({ ...person, vowel, f0: f0 + (index - 3) * 2 }, 0.83, shapes.get(vowel))
        recording.set(resample(audio, SYNTH_RATE), Math.round(index * interval * RATE))
      }
      const cues: RecordingCue[] = [{ time: 0, section: 'vowels', vowelGuide: true }, { time: end, section: 'sentences' }]
      const analysis = analyze(recording, recording.length / RATE)
      const reference = referenceProfile(analysis, cues)
      const fit = estimateReferenceModel(engine, reference.observations, { ...DEFAULT_VOICE, f0: reference.f0! })
      const timbre = calibrateTimbre(engine, recording, analysis, reference.observations, fit.voice, undefined, cues)
      expect(timbre).toHaveLength(omit ? 6 : 7)
      if (omit) expect(timbre.some(entry => entry.vowel === omit)).toBe(false)
      const playback = { ...fit.voice, f0: f0 + 10 }
      const before = timbre.filter(entry => entry.vowel !== 'ʌ' && entry.vowel !== 'ɯ').map(entry => ({
        vowel: entry.vowel, envelopeDb: entry.envelopeDb, windows: entry.windows, correctionDb: entry.correctionDb,
      }))
      const poseTruth: TimbreProfile = []
      const source = new Float32Array(3 * RATE)
      const target = new Float32Array(source.length)
      const resonance = (['ʌ', 'ɯ'] as const).map((vowel, index) => {
        const entry = timbre.find(item => item.vowel === vowel)
        expect(entry).toBeDefined()
        const truePose = { jaw: shapes.get(vowel)!.jaw + 0.035, tongue: shapes.get(vowel)!.tongue - 0.045 }
        poseTruth.push({ vowel, windows: 1, articulation: truePose, envelopeDb: Array(49).fill(0), correctionDb: Array(49).fill(0) })
        const old = engine.geometry({ ...playback, vowel }).transfer.formants.slice(0, 2)
        const current = engine.geometry({ ...playback, vowel }, entry!.articulation).transfer.formants.slice(0, 2)
        const expected = engine.geometry({ ...person, vowel }, truePose).transfer.formants.slice(0, 2)
        const error = (values: number[]) => Math.sqrt(mean(expected.map((value, i) => (value - values[i]) ** 2)))
        const at = Math.round(index * 1.15 * RATE)
        source.set(resample(engine.renderCalibrationVowel({ ...DEFAULT_VOICE, vowel, f0: f0 - 3 }, 0.80), SYNTH_RATE), at)
        target.set(resample(engine.renderCalibrationVowel({ ...person, vowel, f0: playback.f0 }, 0.80, truePose), SYNTH_RATE), at)
        return { vowel, before: error(old), after: error(current) }
      })

      const compare = (expected: Float32Array, old: Float32Array, current: Float32Array) => {
        const spectrum = (samples: Float32Array) => analyze(samples, samples.length / RATE).spectrum
        const truth = spectrum(expected)
        expect(current).toHaveLength(old.length)
        return { before: spectralDistance(truth, spectrum(old)), after: spectralDistance(truth, spectrum(current)) }
      }
      const text = '얼음은 그늘에 두어요. 어, 으.'
      const sentence = compare(
        resample(engine.speak({ ...person, f0: playback.f0 }, text, '', undefined, poseTruth), SYNTH_RATE),
        resample(engine.speak(playback, text, '', undefined, before), SYNTH_RATE),
        resample(engine.speak(playback, text, '', undefined, timbre), SYNTH_RATE),
      )
      const converted = compare(target, transferVoice(engine, source, playback, undefined, false, before).samples,
        transferVoice(engine, source, playback, undefined, false, timbre).samples)
      return { resonance, sentence, converted, vowels: timbre.map(entry => entry.vowel) }
    })
    const spectra = (mode: 'sentence' | 'converted') => ({
      before: mean(results.map(row => row[mode].before)), after: mean(results.map(row => row[mode].after)),
    })
    const rows = results.flatMap(result => result.resonance)
    const resonance = { before: mean(rows.map(row => row.before)), after: mean(rows.map(row => row.after)) }
    const sentence = spectra('sentence'), converted = spectra('converted')
    if (process.env.VOCALIS_ACCURACY_REPORT) console.log('Korean vowel calibration', JSON.stringify({ resonance, sentence, converted, results }))
    expect(resonance.after).toBeLessThan(resonance.before * 0.4)
    expect(sentence.after).toBeLessThan(sentence.before * 0.75)
    expect(converted.after).toBeLessThan(converted.before * 0.85)
  }, 90_000)
})
