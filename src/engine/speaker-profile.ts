import { median } from './analysis'
import { clamp } from './spectral-envelope'

export const SPEAKER_CHANNELS = 256
export const SPEAKER_PROFILE_REVISION = 2
export type SpeakerProfile = { version: 'openvoice-v2'; values: number[]; revision?: number }
export type VoiceExample = { values: ArrayLike<number>; weight: number }

export function voiceSimilarity(a: ArrayLike<number>, b: ArrayLike<number>) {
  let dot = 0, aPower = 0, bPower = 0
  for (let i = 0; i < SPEAKER_CHANNELS; i++) {
    dot += a[i] * b[i]
    aPower += a[i] ** 2
    bPower += b[i] ** 2
  }
  return dot / Math.max(1e-9, Math.sqrt(aPower * bPower))
}

export function refineTimbre(baseline: Float32Array, target: number[], source: number[], measured: number[]) {
  const difference = target.map((value, i) => value - measured[i])
  const limit = 0.7 * Math.hypot(...target.map((value, i) => value - source[i]))
  const gain = Math.min(0.75, limit / Math.max(1e-9, Math.hypot(...difference)))
  return baseline.map((value, i) => value + gain * difference[i])
}

export function acceptsTimbreCorrection(before: number[], after: number[], target: number[], source: number[]) {
  const closer = voiceSimilarity(after, target) - voiceSimilarity(before, target)
  const sourceLeakage = voiceSimilarity(after, source) - voiceSimilarity(before, source)
  return closer >= 0.012 && closer >= 0.9 * sourceLeakage
}

export function validSpeaker(profile?: SpeakerProfile): profile is SpeakerProfile {
  return profile?.version === 'openvoice-v2' && profile.values.length === SPEAKER_CHANNELS && profile.values.every(Number.isFinite)
}

export function meanVoice(examples: VoiceExample[], favorRecurringVoice = false) {
  const weights = examples.map(example => example.weight)
  if (favorRecurringVoice && examples.length >= 3) {
    const agreement = examples.map((clip, i) => median(examples.flatMap((other, j) =>
      i === j ? [] : voiceSimilarity(clip.values, other.values),
    )))
    const typical = median(agreement)
    // De-emphasize a recording window whose voice differs from the rest of the take.
    for (let i = 0; i < weights.length; i++) weights[i] *= clamp(1 + 5 * (agreement[i] - typical), 0.15, 1.5)
  }
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  return Array.from({ length: SPEAKER_CHANNELS }, (_, channel) =>
    examples.reduce((sum, example, i) => sum + example.values[channel] * weights[i], 0) / total,
  )
}
