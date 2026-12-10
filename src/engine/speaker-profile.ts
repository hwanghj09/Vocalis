import { median, percentile } from './analysis'
import { clamp } from './spectral-envelope'

export const SPEAKER_CHANNELS = 256
export const VERIFY_CHANNELS = 192
export const SPEAKER_PROFILE_REVISION = 4
export type SpeakerProfile = { version: 'openvoice-v2'; values: number[]; revision?: number; voiceprint?: number[]; balance?: number[] }
export type VoiceExample = { values: ArrayLike<number>; weight: number }

export function frameLevels(samples: Float32Array, step: number) {
  return Array.from({ length: Math.ceil(samples.length / step) }, (_, frame) => {
    const part = samples.subarray(frame * step, (frame + 1) * step)
    let energy = 0
    for (const value of part) energy += value * value
    return Math.sqrt(energy / part.length)
  })
}

export function normalizeSpeakerLevel(samples: Float32Array, rate: number) {
  const levels = frameLevels(samples, Math.round(rate / 50))
  const floor = Math.max(0.00003, 0.075 * percentile(levels, 0.9))
  const speech = levels.filter(level => level > floor)
  if (speech.length < 14) return samples

  // Use the level of spoken frames so leading or trailing silence cannot set the gain.
  const peak = samples.reduce((largest, sample) => Math.max(largest, Math.abs(sample)), 0)
  const gain = Math.min(0.98 / peak, clamp(0.058 / percentile(speech, 0.6), 0.28, 10))
  return samples.map(sample => sample * gain)
}

// A low-level content recording can drive the neural converter out of its
// usual speech range even though the words are audible. Correct only clearly
// quiet takes; keep normal/loud speech and near-stationary noise unchanged.
export function boostQuietSpeech(samples: Float32Array, rate: number) {
  const levels = frameLevels(samples, Math.max(1, Math.round(rate / 50)))
  const upper = percentile(levels, 0.9)
  if (!(upper >= 0.001) || percentile(levels, 0.2) > upper * 0.3) return samples
  const active = levels.filter(level => level > Math.max(0.00003, 0.075 * upper))
  if (active.length < 14) return samples
  const typical = percentile(active, 0.6)
  const peak = samples.reduce((largest, sample) => Math.max(largest, Math.abs(sample)), 0)
  const gain = Math.min(0.98 / peak, 10, 0.058 / typical)
  return gain >= 2.5 ? samples.map(sample => sample * gain) : samples
}

export function voiceSimilarity(a: ArrayLike<number>, b: ArrayLike<number>) {
  let dot = 0, aPower = 0, bPower = 0
  for (let i = 0; i < a.length; i++) {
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
  const targetMatch = voiceSimilarity(after, target)
  const sourceMatch = voiceSimilarity(after, source)
  const closer = targetMatch - voiceSimilarity(before, target)
  const sourceLeakage = sourceMatch - voiceSimilarity(before, source)
  // Closely related voices can both gain similarity even when the target match is strong.
  const clearTarget = targetMatch >= 0.92 && targetMatch - sourceMatch >= 0.2 && closer >= 0.06
  return closer >= 0.012 && (closer >= 0.9 * sourceLeakage || clearTarget)
}

export function validSpeaker(profile?: SpeakerProfile): profile is SpeakerProfile {
  return profile?.version === 'openvoice-v2' && profile.values.length === SPEAKER_CHANNELS && profile.values.every(Number.isFinite)
}

export function validVoiceprint(values?: number[]): values is number[] {
  return Array.isArray(values) && values.length === VERIFY_CHANNELS && values.every(Number.isFinite)
    && Math.hypot(...values) > 0.001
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
  return Array.from({ length: examples[0].values.length }, (_, channel) =>
    examples.reduce((sum, example, i) => sum + example.values[channel] * weights[i], 0) / total,
  )
}
