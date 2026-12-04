import { analyze, percentile } from './analysis'
import { resample } from './audio'
import { cycleCorrelation, preserveBriefUnvoicedSounds, shiftVoicedPitch, voicedRegions } from './pitch-shift'
import { estimateSpeechProsody, type SpeechProsody } from './prosody'
import { clamp } from './spectral-envelope'

function ease(fraction: number) {
  const t = clamp(fraction, 0, 1)
  return t * t * (3 - 2 * t)
}

export function planSpeechPitch(samples: Float32Array<ArrayBuffer>, rate: number, steps: number, reference: SpeechProsody | null | undefined,
  pauseStarts: number[]) {
  const referenceF0 = reference?.f0 ?? 0
  const useReference = referenceF0 >= 60 && referenceF0 <= 600
  if (!steps && !useReference) return () => samples

  const { frames } = analyze(resample(samples, rate), samples.length / rate)
  const spoken = useReference ? estimateSpeechProsody(frames) : undefined
  const difference = spoken ? 12 * Math.log2(referenceF0 / spoken.f0) : 0
  const manual = clamp(steps, -12, 12)
  const regions = voicedRegions(frames, samples.length, rate)
  const base = manual + clamp(0.85 * difference, -3, 3)
  if (!spoken || !reference || ![reference.lower, reference.upper].every(value => Number.isFinite(value) && value >= 0)) {
    return () => shiftVoicedPitch(samples, frames, regions, 2 ** (base / 12), rate)
  }

  const lower = clamp(reference.lower / Math.max(0.85, spoken.lower), 0.50, 1.67)
  const upper = clamp(reference.upper / Math.max(0.85, spoken.upper), 0.50, 1.67)
  const adjustment = (frequency: number) => {
    const offset = 12 * Math.log2(frequency / spoken.f0)
    return clamp(0.65 * offset * ((offset < 0 ? lower : upper) - 1), -1.7, 1.7)
  }

  let supported = 0
  const anchors = new Map(regions.map(region => {
    const { start, end, firstFrame, lastFrame } = region
    const voiced = frames.slice(firstFrame, lastFrame + 1).filter(frame => (frame.hnr ?? 0) >= 6)
    const pause = pauseStarts.find(time => time >= end / rate - 0.05)
    // A long final region can contain multiple syllables and the sentence's cadence.
    const final = pause !== undefined && pause - end / rate < 0.16 && end - start >= 0.45 * rate
    if (!final) supported += voiced.filter(frame => frame.time > frames[firstFrame].time && frame.time < frames[lastFrame].time).length
    return [region, { steps: voiced.length >= 3 ? percentile(voiced.map(frame => adjustment(frame.f0!)), 0.5) : 0, pause, final }]
  }))
  // Match the range only when a second of reliable speech is available away from long phrase endings.
  const cycleWindow = Math.round(rate * 0.005)
  return (usePulseSpacing = false) => {
    const shift = usePulseSpacing ? manual + clamp(difference, -3.8, 3.8) : base
    const baseRatio = 2 ** (shift / 12)
    const pitched = shiftVoicedPitch(samples, frames, regions, supported < 50 ? baseRatio : (frequency, time, region) => {
      const { steps: anchor, pause, final } = anchors.get(region)!
      if (final) return baseRatio
      const onset = time - region.start / rate, release = region.end / rate - time
      const inside = ease((onset - 0.0054) / 0.012) * ease((release - 0.0066) / 0.012)
      const cadence = pause === undefined || time > pause ? 1 : ease((pause - time - 0.10) / 0.075)
      const periodicity = cycleCorrelation(samples, Math.round(rate * time), Math.round(rate / frequency), cycleWindow)
      const periodic = ease((periodicity - 0.41) / 0.43)
      // The local component changes the size of a rise or fall. The region's
      // median correction keeps the small pitch movements that shape its vowels.
      const movement = 0.72 * anchor + 0.28 * adjustment(frequency)
      return 2 ** ((shift + movement * inside * cadence * periodic) / 12)
    }, rate, usePulseSpacing)
    return usePulseSpacing ? preserveBriefUnvoicedSounds(samples, pitched, frames, regions, rate) : pitched
  }
}

export function improvesSpeechPitch(before: SpeechProsody, after: SpeechProsody, reference: SpeechProsody, steps: number) {
  const wanted = reference.f0 * 2 ** (clamp(steps, -12, 12) / 12)
  const center = (f0: number) => 12 * Math.abs(Math.log2(f0 / wanted))
  const range = (pitch: SpeechProsody) => (Math.abs(pitch.lower - reference.lower) + Math.abs(pitch.upper - reference.upper)) / 2
  const centerGain = center(before.f0) - center(after.f0)
  const rangeGain = range(before) - range(after)
  return centerGain >= -0.15 && rangeGain >= -0.15 && centerGain + 0.7 * rangeGain >= 0.06
}
