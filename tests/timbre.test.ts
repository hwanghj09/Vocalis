import { readFile } from 'node:fs/promises'
import { describe, expect, it } from 'vitest'
import { analyze, mean, RATE, spectralDistance } from '../src/engine/analysis'
import { resample } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE, VOWELS, type Vowel } from '../src/engine/chimera'
import { calibrateTimbre, estimateReferenceModel, referenceProfile } from '../src/engine/reference-profile'
import { applySpeechTimbre } from '../src/engine/timbre'
import { transferVoice } from '../src/engine/voice-transfer'

function peakEq(input: Float32Array, frequency: number, gainDb: number, q: number) {
  const w = 2 * Math.PI * frequency / SYNTH_RATE
  const a = 10 ** (gainDb / 40), alpha = Math.sin(w) / (2 * q)
  const a0 = 1 + alpha / a, a1 = -2 * Math.cos(w), a2 = 1 - alpha / a
  const b0 = 1 + alpha * a, b1 = a1, b2 = 1 - alpha * a
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0
  return input.map(x => {
    const y = (b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0
    x2 = x1; x1 = x; y2 = y1; y1 = y
    return y
  })
}

describe('recording timbre calibration', async () => {
  const { instance } = await WebAssembly.instantiate(new Uint8Array(await readFile('public/engine/chimera_wasm.wasm')).buffer)
  const engine = new Chimera(instance)

  it('matches held-out speech and vowels more closely while retaining pitch and timing', () => {
    const examples = [
      { body: 0.35, jaw: 0.13, f0: 132, low: 6, high: -10, peak: 3400 },
      { body: 0.72, jaw: -0.08, f0: 182, low: -6, high: 10, peak: 2950 },
    ]
    const results = examples.map(({ body, jaw, f0, low, high, peak }) => {
      const person = { ...DEFAULT_VOICE, body, jaw, f0 }
      const color = (samples: Float32Array) => peakEq(peakEq(samples, 950, low, 1.25), peak, high, 1.0)
      const recording = new Float32Array(5 * RATE)
      for (const [index, vowel] of VOWELS.entries()) {
        const raw = engine.synthesize({ ...person, vowel, f0: f0 + (index - 2) * 3 }, 'vowel', '', 0.86).samples
        recording.set(resample(color(raw), SYNTH_RATE), index * RATE)
      }
      const analysis = analyze(recording, recording.length / RATE)
      const reference = referenceProfile(analysis)
      const model = estimateReferenceModel(engine, reference.observations, { ...DEFAULT_VOICE, f0: reference.f0! })
      const timbre = calibrateTimbre(engine, recording, analysis, reference.observations, model.voice)
      expect(timbre.length).toBeGreaterThanOrEqual(3)

      const check = (truth: Float32Array, old: Float32Array, current: Float32Array) => {
        const target = analyze(truth, truth.length / RATE)
        const before = analyze(old, old.length / RATE)
        const after = analyze(current, current.length / RATE)
        expect(current).toHaveLength(old.length)
        expect(current.every(Number.isFinite)).toBe(true)
        expect(Math.abs(after.f0.value! - before.f0.value!)).toBeLessThan(3)
        return { before: spectralDistance(target.spectrum, before.spectrum), after: spectralDistance(target.spectrum, after.spectrum) }
      }

      const text = '아이와 우유예요. 오이와 가지도 있어요. 그늘이 서늘해요.'
      const playback = { ...model.voice, f0: f0 + 8 }
      const ttsTruth = resample(color(engine.speak({ ...person, f0: playback.f0 }, text)), SYNTH_RATE)
      const ttsOld = resample(engine.speak(playback, text), SYNTH_RATE)
      const ttsNew = resample(engine.speak(playback, text, '', undefined, timbre), SYNTH_RATE)
      const tts = check(ttsTruth, ttsOld, ttsNew)

      const from = { ...DEFAULT_VOICE, body: 0.49, f0 }
      const vowels: Vowel[] = ['a', 'i', 'u']
      const source = new Float32Array(3 * RATE)
      const target = new Float32Array(source.length)
      for (const [index, vowel] of vowels.entries()) {
        source.set(resample(engine.synthesize({ ...from, vowel }, 'vowel', '', 0.72).samples, SYNTH_RATE), index * RATE)
        const heldOut = engine.synthesize({ ...person, vowel }, 'vowel', '', 0.72).samples
        target.set(resample(color(heldOut), SYNTH_RATE), index * RATE)
      }
      const targetVoice = { ...model.voice, f0 }
      const convertedOld = transferVoice(engine, source, targetVoice)
      const convertedNew = transferVoice(engine, source, targetVoice, undefined, false, timbre)
      const conversion = check(target, convertedOld.samples, convertedNew.samples)
      expect(convertedNew.samples.subarray(Math.round(0.76 * RATE), Math.round(0.96 * RATE)).every(value => value === 0)).toBe(true)
      return { tts, conversion, vowels: timbre.map(entry => entry.vowel) }
    })
    const summarize = (mode: 'tts' | 'conversion') => ({
      before: mean(results.map(row => row[mode].before)), after: mean(results.map(row => row[mode].after)),
    })
    const tts = summarize('tts'), conversion = summarize('conversion')
    if (process.env.VOCALIS_ACCURACY_REPORT) console.log('recorded timbre', JSON.stringify({ tts, conversion, results }))
    expect(tts.after).toBeLessThan(tts.before * 0.9)
    expect(conversion.after).toBeLessThan(conversion.before * 0.9)
  }, 90_000)

  it('applies recorded timbre inside vowels while preserving adjacent consonants and silence', () => {
    const input = Float32Array.from({ length: RATE }, (_, i) => i < 0.8 * RATE
      ? 0.08 * Math.sin(2 * Math.PI * 160 * i / RATE) + 0.04 * Math.sin(2 * Math.PI * 960 * i / RATE) : 0)
    const output = applySpeechTimbre(input, RATE, [
      { kind: 'fricative', ipa: 's', t0: 0, t1: 0.2 },
      { kind: 'vowel', ipa: 'a', t0: 0.2, t1: 0.6 },
      { kind: 'stop', ipa: 't', t0: 0.6, t1: 0.8 },
    ], [{ vowel: 'a', windows: 2, envelopeDb: Array(49).fill(0),
      correctionDb: Array.from({ length: 49 }, (_, i) => i < 4 ? -6 : 8) }])
    expect(output).toHaveLength(input.length)
    expect(output.subarray(0, RATE / 5)).toEqual(input.subarray(0, RATE / 5))
    expect(output.subarray(0.6 * RATE)).toEqual(input.subarray(0.6 * RATE))
    expect(output.subarray(0.25 * RATE, 0.55 * RATE).some((sample, i) => Math.abs(sample - input[0.25 * RATE + i]) > 0.01)).toBe(true)
  })
})
