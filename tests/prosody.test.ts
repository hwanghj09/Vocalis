import { readFile } from 'node:fs/promises'
import { describe, expect, it } from 'vitest'
import { analyze, mean, median, RATE, type Analysis } from '../src/engine/analysis'
import { resample } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE } from '../src/engine/chimera'
import { estimateSpeechProsody } from '../src/engine/prosody'
import { referenceProfile } from '../src/engine/reference-profile'
import { improvesSpeechPitch, planSpeechPitch } from '../src/engine/speech-pitch'
import { transferVoice } from '../src/engine/voice-transfer'

const phraseSpacing = 0.75
const startAt = 0.18
const voicedDuration = 0.5

function pitchRecording(center: number, spread: number, phase: number, syllablePitch: number[] = []) {
  const samples = new Float32Array(5 * RATE)
  const pitch = (time: number) => {
    const at = (time - startAt) / phraseSpacing
    const syllable = Math.floor(at)
    const elapsed = (at - syllable) * phraseSpacing
    const curve = Math.sin(2 * Math.PI * elapsed / voicedDuration + phase + syllable * 0.42)
      + 0.26 * Math.sin(2 * Math.PI * elapsed / voicedDuration * 2 + syllable * 0.55)
    return center * 2 ** ((spread * curve + (syllablePitch[syllable] ?? 0)) / 12)
  }
  for (let syllable = 0; syllable < 6; syllable++) {
    const onset = Math.round((startAt + syllable * phraseSpacing) * RATE)
    let cycle = 0
    for (let i = 0; i < voicedDuration * RATE; i++) {
      cycle += 2 * Math.PI * pitch((onset + i) / RATE) / RATE
      const fade = Math.min(1, i / 480, (voicedDuration * RATE - i) / 480)
      samples[onset + i] = fade * (0.12 * Math.sin(cycle) + 0.10 * Math.sin(2 * cycle) + 0.05 * Math.sin(3 * cycle))
    }
    // A brief broadband consonant in the gap has no reliable pitch.
    const release = onset + Math.round(0.58 * RATE)
    for (let i = 0; i < 320; i++) samples[release + i] = 0.075 * Math.sin(Math.PI * i / 320) * Math.sin(i * i * 0.217)
  }
  return { samples, pitch }
}

describe('reference speech intonation', async () => {
  const { instance } = await WebAssembly.instantiate(new Uint8Array(await readFile('public/engine/chimera_wasm.wasm')).buffer)
  const engine = new Chimera(instance)

  it('takes speaking pitch and spread from the sentence portion of the recording', () => {
    const speech = pitchRecording(142, 3.4, 0.7)
    const before = Float32Array.from({ length: 5 * RATE }, (_, i) => 0.14 * Math.sin(2 * Math.PI * 244 * i / RATE))
    const recording = new Float32Array(before.length + speech.samples.length)
    recording.set(before)
    recording.set(speech.samples, before.length)
    const analysis = analyze(recording, recording.length / RATE)
    const profile = referenceProfile(analysis, [{ time: 0, section: 'vowels' }, { time: 5, section: 'sentences' }])
    const expected = median(analysis.frames.filter(frame => frame.time >= 5 && (frame.hnr ?? 0) >= 6).map(frame => speech.pitch(frame.time - 5)))
    expect(profile.prosody!.f0).toBeCloseTo(expected, -1)
    expect(profile.prosody!.lower + profile.prosody!.upper).toBeGreaterThan(4.8)
    expect(estimateSpeechProsody(analyze(before).frames)).toBeUndefined()
    expect(estimateSpeechProsody(analyze(new Float32Array(RATE)).frames)).toBeUndefined()
  })

  it('recovers speaking pitch from an unmarked take or a late sentence marker', () => {
    const speech = pitchRecording(142, 3.4, 0.7).samples
    const expected = estimateSpeechProsody(analyze(speech).frames)
    expect(expected).toBeDefined()
    const tones = [194, 201, 210, 216, 223, 225, 240]
    const delay = tones.length * RATE
    const recording = new Float32Array(delay + speech.length)
    for (const [second, frequency] of tones.entries()) {
      for (let i = 0; i < 0.8 * RATE; i++) recording[second * RATE + i] = 0.14 * Math.sin(2 * Math.PI * frequency * i / RATE)
    }
    recording.set(speech, delay)
    const analysis = analyze(recording, recording.length / RATE)
    expect(estimateSpeechProsody(analysis.frames.filter(frame => frame.time < delay / RATE))).toBeUndefined()
    const unmarked = referenceProfile(analysis).prosody
    expect(unmarked?.f0).toBeCloseTo(expected!.f0, 1)
    expect(unmarked?.lower).toBeCloseTo(expected!.lower, 1)
    expect(unmarked?.upper).toBeCloseTo(expected!.upper, 1)
    expect(referenceProfile(analysis, [{ time: 0, section: 'vowels' }, { time: 11, section: 'sentences' }]).prosody).toEqual(unmarked)
  })

  it('matches narrower and wider target contours on held-out speech while keeping word timing', () => {
    const results = [{ from: 133, to: 169, sourceSpread: 4.6, targetSpread: 2.2 },
      { from: 174, to: 141, sourceSpread: 2.1, targetSpread: 4.1 }].map(({ from, to, sourceSpread, targetSpread }) => {
      const reference = analyze(pitchRecording(to, targetSpread, 0.37).samples)
      const prosody = estimateSpeechProsody(reference.frames)!
      expect(prosody).toBeDefined()
      const source = pitchRecording(from, sourceSpread, 0.96).samples
      const truth = pitchRecording(to, targetSpread, 0.96).pitch
      const target = { ...DEFAULT_VOICE, f0: prosody.f0 }
      const fixed = transferVoice(engine, source, target)
      const matched = transferVoice(engine, source, target, undefined, false, undefined, prosody)
      const accuracy = (samples: Float32Array) => {
        const stable = analyze(samples).frames.filter(frame => {
          const elapsed = (frame.time - startAt) % phraseSpacing
          return elapsed > 0.07 && elapsed < voicedDuration - 0.07
        })
        const errors = stable.flatMap(frame => frame.f0 === null ? [] : Math.abs(12 * Math.log2(frame.f0 / truth(frame.time))))
        return { error: mean(errors), coverage: errors.length / stable.length }
      }
      expect(matched.samples).toHaveLength(source.length)
      const gapStart = Math.round((startAt + 0.54) * RATE)
      const gapEnd = Math.round((startAt + 0.68) * RATE)
      expect(matched.samples.subarray(gapStart, gapEnd)).toEqual(source.subarray(gapStart, gapEnd))
      return { fixed: accuracy(fixed.samples), matched: accuracy(matched.samples) }
    })
    if (process.env.VOCALIS_ACCURACY_REPORT) console.log('Held-out pitch mean absolute error in semitones', JSON.stringify(results))
    for (const result of results) {
      expect(result.matched.coverage).toBeGreaterThan(0.88)
      expect(result.matched.error).toBeLessThan(result.fixed.error * 0.65)
    }
  }, 30_000)

  it('adapts the upper and lower pitch ranges independently in neural speech', () => {
    const { samples } = pitchRecording(156, 2.1, 0.37, [-4, -2, 0, 2, 4, 0])
    const measure = (audio: Float32Array) => estimateSpeechProsody(analyze(audio).frames)!
    const original = measure(samples)
    const reference = { f0: original.f0, lower: 1.3, upper: 6.8 }
    const render = planSpeechPitch(samples, RATE, 0, reference, [])
    const matched = render()
    const retuned = render(true)
    const raised = planSpeechPitch(samples, RATE, 4, reference, [])()
    const result = measure(matched)
    expect(result.lower).toBeLessThan(original.lower - 0.20)
    expect(result.upper).toBeGreaterThan(original.upper + 0.25)
    expect(Math.abs(12 * Math.log2(result.f0 / original.f0))).toBeLessThan(0.6)
    expect(12 * Math.log2(measure(raised).f0 / result.f0)).toBeCloseTo(4, 0)
    expect(matched).toHaveLength(samples.length)
    const gap = (audio: Float32Array) => audio.subarray(Math.round((startAt + 0.54) * RATE), Math.round((startAt + 0.68) * RATE))
    expect(gap(matched)).toEqual(gap(samples))
    expect(gap(retuned)).toEqual(gap(samples))
    expect(gap(raised)).toEqual(gap(samples))
    expect(retuned).toHaveLength(samples.length)
    expect(measure(retuned).lower).toBeLessThan(original.lower)
    expect(measure(retuned).upper).toBeGreaterThan(original.upper)

    const short = samples.slice(0, RATE)
    expect(planSpeechPitch(short, RATE, 0, reference, [])(true)).toEqual(short)
  })

  it('checks the retuned waveform against the reference range and requested pitch', () => {
    const reference = { f0: 150, lower: 3, upper: 4 }
    const wanted = reference.f0 * 2 ** (4 / 12)
    const baseline = { f0: wanted * 1.03, lower: 2, upper: 3 }
    expect(improvesSpeechPitch(baseline, { f0: wanted, lower: 2.5, upper: 3.5 }, reference, 4)).toBe(true)
    expect(improvesSpeechPitch(baseline, { f0: 150, lower: 3, upper: 4 }, reference, 4)).toBe(false)
    expect(improvesSpeechPitch(baseline, { f0: wanted, lower: 6, upper: 6 }, reference, 4)).toBe(false)
  })

  it('uses reference intonation in text without changing duration or disabling the pitch control', () => {
    const text = '오늘 하늘이 아주 맑아요. 오후에 같이 차 한 잔 마실까요? 그러면 이따가 만나요. 어디서 볼까요?'
    const speak = (f0: number, spread: number) => engine.speak({ ...DEFAULT_VOICE, f0 }, text, '', undefined, undefined,
      { f0: 156, lower: spread / 2, upper: spread / 2 })
    const restrained = speak(156, 1.8), expressive = speak(156, 8.0), raised = speak(190, 8.0)
    const analyzeSpeech = (samples: Float32Array): Analysis => analyze(resample(samples, SYNTH_RATE))
    const narrow = analyzeSpeech(restrained), wide = analyzeSpeech(expressive), high = analyzeSpeech(raised)
    const range = (audio: Analysis) => 12 * Math.log2(audio.f0.interval![1] / audio.f0.interval![0])
    expect(expressive).toHaveLength(restrained.length)
    expect(raised).toHaveLength(expressive.length)
    if (process.env.VOCALIS_ACCURACY_REPORT) console.log('Text pitch range in semitones', JSON.stringify({ narrow: range(narrow), wide: range(wide) }))
    expect(range(wide)).toBeGreaterThan(range(narrow) * 1.45)
    expect(high.f0.value! - wide.f0.value!).toBeGreaterThan(23)
  }, 30_000)
})
