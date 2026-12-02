import { readFile } from 'node:fs/promises'
import { describe, expect, it } from 'vitest'
import { analyze, mean, RATE, spectralDistance } from '../src/engine/analysis'
import { resample } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE, VOWELS, type Vowel } from '../src/engine/chimera'
import { calibrateTimbre, estimateReferenceModel, referenceProfile } from '../src/engine/reference-profile'
import { applySpeechTimbre, harmonicEnvelope } from '../src/engine/timbre'
import { transferVoice } from '../src/engine/voice-transfer'

function peakEq(input: Float32Array, frequency: number, gainDb: number, q: number, rate = SYNTH_RATE) {
  const w = 2 * Math.PI * frequency / rate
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

  it('corrects changing spectral coloration within the same vowel', () => {
    const speakers = [{ body: 0.36, f0: 138, jaw: 0.11, color: 6 }, { body: 0.72, f0: 188, jaw: -0.06, color: -6 }]
    const errors = speakers.map(({ color, ...properties }) => {
      const person = { ...DEFAULT_VOICE, ...properties }
      const render = (voice: typeof person, duration: number) => resample(engine.renderCalibrationVowel(voice, duration), SYNTH_RATE)
      const targetColor = (samples: Float32Array) => peakEq(peakEq(samples, 2100, color, 0.8, RATE), 3750, -color, 1.1, RATE)
      const recording = new Float32Array(5 * RATE)
      for (const [index, vowel] of VOWELS.entries()) recording.set(targetColor(render({ ...person, vowel }, 0.84)), index * RATE)
      const analysis = analyze(recording)
      const { observations } = referenceProfile(analysis)
      const model = estimateReferenceModel(engine, observations, { ...DEFAULT_VOICE, f0: person.f0 })
      const timbre = calibrateTimbre(engine, recording, analysis, observations, model.voice)

      const vowels: Vowel[] = ['a', 'i', 'o', 'u']
      const source = new Float32Array(vowels.length * RATE)
      const target = new Float32Array(source.length)
      for (const [index, vowel] of vowels.entries()) {
        const plain = render({ ...DEFAULT_VOICE, body: 0.49, f0: person.f0, vowel }, 0.86)
        const brighter = peakEq(peakEq(plain, 2400, -13, 0.6, RATE), 3900, 9, 1, RATE)
        const darker = peakEq(peakEq(plain, 2400, 13, 0.6, RATE), 3900, -9, 1, RATE)
        source.set(plain.map((_, i) => {
          const mix = 0.5 + 0.5 * Math.cos(Math.PI * i * 2.3 / RATE + index * 0.4)
          return mix * brighter[i] + (1 - mix) * darker[i]
        }), index * RATE)
        target.set(targetColor(render({ ...person, vowel }, 0.86)), index * RATE)
      }

      const f0 = analyze(source).f0.value!
      const converted = transferVoice(engine, source, { ...model.voice, f0 }, undefined, false, timbre).samples
      expect(converted).toHaveLength(target.length)
      const frames: number[] = []
      for (const index of vowels.keys()) for (let at = 0.24; at < 0.65; at += 0.06) {
        const envelope = (samples: Float32Array) => harmonicEnvelope(samples, RATE, index + at, person.f0)!.slice(2, 39)
        const truth = envelope(target)
        frames.push(Math.sqrt(mean(envelope(converted).map((db, band) => (db - truth[band]) ** 2))))
      }
      return mean(frames)
    })
    if (process.env.VOCALIS_ACCURACY_REPORT) console.log('Local vowel envelope error in dB', JSON.stringify({ errors, mean: mean(errors) }))
    expect(mean(errors)).toBeLessThan(2.3)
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
