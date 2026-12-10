import { percentile } from './analysis'
import { frameLevels } from './speaker-profile'

// Native synthesis sometimes places several hundred milliseconds of digital
// padding on both sides of a phrase. Remove only the middle of very quiet,
// unusually long internal gaps, leaving speech onsets, breath and end timing.
export function shortenLongSilentGaps(input: Float32Array<ArrayBuffer>, rate: number) {
  if (input.length < rate || !Number.isFinite(rate) || rate <= 0) return input
  const step = Math.max(1, Math.floor(0.01 * rate))
  const levels = frameLevels(input, step)
  const floor = Math.min(0.00012, Math.max(0.00003, 0.015 * percentile(levels, 0.9)))
  const minimum = Math.floor(0.65 * rate)
  const keep = Math.floor(0.45 * rate)
  const fade = Math.max(1, Math.round(0.006 * rate))
  const parts: Float32Array<ArrayBuffer>[] = []
  let start = -1, cursor = 0, length = input.length
  for (let frame = 0; frame <= levels.length; frame++) {
    if (frame < levels.length && levels[frame] < floor) {
      if (start < 0) start = frame
      continue
    }
    if (start < 0) continue
    const first = start * step
    const last = Math.min(input.length, frame * step)
    start = -1
    // Silence at either edge is not an inter-phrase pause.
    if (!first || last === input.length || last - first <= minimum) continue
    const left = first + Math.floor(keep / 2)
    const right = last - Math.ceil(keep / 2) - fade
    if (left - cursor < fade || right <= left) continue
    const part = input.slice(cursor, left)
    for (let i = 0; i < fade; i++) {
      const mix = i / Math.max(1, fade - 1)
      part[part.length - fade + i] = part[part.length - fade + i] * (1 - mix) + input[right + i] * mix
    }
    parts.push(part)
    cursor = right + fade
    length -= cursor - left
  }
  if (!parts.length) return input
  const result = new Float32Array(length)
  let at = 0
  for (const part of [...parts, input.subarray(cursor)]) {
    result.set(part, at)
    at += part.length
  }
  return result
}
