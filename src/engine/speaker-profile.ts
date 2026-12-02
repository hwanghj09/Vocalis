import { median } from './analysis'
import { clamp } from './spectral-envelope'

export const SPEAKER_CHANNELS = 256
export const SPEAKER_PROFILE_REVISION = 2
export type SpeakerProfile = { version: 'openvoice-v2'; values: number[]; revision?: number }
export type VoiceExample = { values: ArrayLike<number>; weight: number }

export function validSpeaker(profile?: SpeakerProfile): profile is SpeakerProfile {
  return profile?.version === 'openvoice-v2' && profile.values.length === SPEAKER_CHANNELS && profile.values.every(Number.isFinite)
}

export function meanVoice(examples: VoiceExample[], favorRecurringVoice = false) {
  const weights = examples.map(example => example.weight)
  if (favorRecurringVoice && examples.length >= 3) {
    const unit = examples.map(({ values }) => {
      const size = Math.max(1e-9, Math.hypot(...Array.from(values)))
      return Array.from(values, value => value / size)
    })
    const agreement = unit.map((clip, i) => median(unit.flatMap((other, j) =>
      i === j ? [] : clip.reduce((sum, value, channel) => sum + value * other[channel], 0),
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
