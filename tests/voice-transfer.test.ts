import { readFile } from 'node:fs/promises'
import { describe, expect, it } from 'vitest'
import { analyze, median, RATE, spectralDistance } from '../src/engine/analysis'
import { resample, wav } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE, type Voice } from '../src/engine/chimera'
import { selectFormantTarget } from '../src/engine/formant-target'
import { referenceProfile } from '../src/engine/reference-profile'
import { estimateTransferModel, transferVoice } from '../src/engine/voice-transfer'

describe('voice transfer', async () => {
  const { instance } = await WebAssembly.instantiate(new Uint8Array(await readFile('public/engine/chimera_wasm.wasm')).buffer)
  const engine = new Chimera(instance)
  const render = (voice: Voice) => resample(engine.synthesize(voice, 'vowel', '', 0.9).samples, SYNTH_RATE)

  it('takes the reference pitch from the marked reading after the held vowels', () => {
    const held = render({ ...DEFAULT_VOICE, f0: 226 })
    const sentence = render({ ...DEFAULT_VOICE, vowel: 'e', f0: 124 })
    const offset = 3 * held.length + RATE / 5
    const recording = new Float32Array(offset + sentence.length)
    for (let i = 0; i < 3; i++) recording.set(held, i * held.length)
    recording.set(sentence, offset)
    const analysis = analyze(recording, recording.length / RATE)
    const firstSentence = offset / RATE
    const guided = referenceProfile(analysis, [
      { time: 0, section: 'vowels' }, { time: firstSentence, section: 'sentences' },
    ])
    expect(analysis.f0.value).toBeGreaterThan(210)
    expect(guided.f0).toBeCloseTo(124, -1)
    expect(guided.observations[0]?.end).toBeLessThan(firstSentence)
    expect(referenceProfile(analysis, [{ time: 0, section: 'vowels' }]).f0).toBe(analysis.f0.value)
  }, 30000)

  it('rejects a spurious leading pitch peak when preparing the reference tract', () => {
    const voice = { ...DEFAULT_VOICE, body: 0.625, vowel: 'i' as const, f0: 165 }
    const frequencies = engine.geometry(voice).transfer.formants.slice(0, 3)
    const fitted = estimateTransferModel(engine, [{ frequencies: [voice.f0, ...frequencies], f0: voice.f0, start: 0.2, end: 0.42, frames: 5 }], voice)
    expect(fitted.observation?.frequencies).toEqual(frequencies)
    expect(fitted.best.rmse).toBeLessThan(10)
  })

  it('uses an inferred reference voice while retaining source timing and relative pitch', async () => {
    const training = render({ ...DEFAULT_VOICE, body: 0.8, vowel: 'e', f0: 192 })
    const reference = selectFormantTarget(analyze(training, 0.9))
    expect(reference).toBeDefined()
    const inverse = engine.fit(reference!.frequencies, { ...DEFAULT_VOICE, f0: reference!.f0 })
    const first = render({ ...DEFAULT_VOICE, body: 0.12, vowel: 'a', f0: 110 })
    const second = render({ ...DEFAULT_VOICE, body: 0.12, vowel: 'u', f0: 147 })
    const offset = first.length + RATE / 5
    const utterance = new Float32Array(offset + second.length)
    utterance.set(first)
    utterance.set(second, offset)
    const result = transferVoice(engine, utterance, inverse.voice)
    const analysis = analyze(result.samples, 2)
    const original = analyze(utterance, 2)
    const estimate = (start: number, end: number) => median(analysis.frames.filter(frame => frame.time >= start && frame.time <= end).flatMap(frame => frame.f0 ?? []))
    const expectedLow = 110 * result.pitchRatio
    const expectedHigh = 147 * result.pitchRatio

    expect(result.samples).toHaveLength(utterance.length)
    expect(result.samples.every(Number.isFinite)).toBe(true)
    expect(result.samples.subarray(first.length + 320, offset - 320).every(x => x === 0)).toBe(true)
    expect(Math.abs(estimate(0.28, 0.6) - expectedLow)).toBeLessThan(8)
    expect(Math.abs(estimate(1.38, 1.66) - expectedHigh)).toBeLessThan(10)
    expect(analysis.f0.value! - original.f0.value!).toBeGreaterThan(35)
    expect(result.estimatedSource).toBe(true)
    const encoded = await wav(result.samples, RATE, true).arrayBuffer()
    expect(new TextDecoder().decode(encoded.slice(0, 100))).toContain('SYNTHETIC VOICE - VOCALIS')
  }, 30_000)

  it('changes the spectral envelope independently of pitch using the target tract', () => {
    const audio = render({ ...DEFAULT_VOICE, body: 0.45, f0: 136, vowel: 'a' })
    const common = { ...DEFAULT_VOICE, f0: 136 }
    const longerTract = transferVoice(engine, audio, { ...common, body: 0 })
    const shorterTract = transferVoice(engine, audio, { ...common, body: 1 })
    const longer = analyze(longerTract.samples, 0.9)
    const shorter = analyze(shorterTract.samples, 0.9)
    expect(Math.abs(longer.f0.value! - shorter.f0.value!)).toBeLessThan(3)
    expect(spectralDistance(longer.spectrum, shorter.spectrum)).toBeGreaterThan(2)
  }, 30_000)

  it('reports when the speech input lacks a voiced phrase', () => {
    expect(() => transferVoice(engine, new Float32Array(RATE), DEFAULT_VOICE)).toThrow('유성 발화')
    expect(() => transferVoice(engine, new Float32Array(RATE), { ...DEFAULT_VOICE, f0: NaN })).toThrow('기본 진동수')
  })
})
