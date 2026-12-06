import { resample } from './audio'
import { speakerFilterbank, speechMotion } from './speaker-fbank'
import { frameLevels, voiceSimilarity } from './speaker-profile'
import { clamp } from './spectral-envelope'

const RADIUS = 64
const SMOOTH = Array.from({ length: 7 }, (_, i) => Math.exp(-0.5 * ((i - 3) / 0.75) ** 2))
const SMOOTH_TOTAL = SMOOTH.reduce((sum, value) => sum + value, 0)

function highBand(samples: Float32Array, kernel: Float64Array) {
  const result = new Float32Array(samples.length)
  for (let i = 0; i < samples.length; i++) {
    let value = samples[i] * kernel[0]
    for (let lag = 1; lag <= RADIUS; lag++) value += kernel[lag] * ((samples[i - lag] ?? 0) + (samples[i + lag] ?? 0))
    result[i] = value
  }
  return result
}

function speechLevel(levels: number[]) {
  const ordered = [...levels].sort((a, b) => a - b)
  const at = 0.9 * (ordered.length - 1), first = Math.floor(at)
  return ordered[first] + (at - first) * (ordered[Math.ceil(at)] - ordered[first])
}

export function restoreConsonantDetail(draft: Float32Array, result: Float32Array<ArrayBuffer>, rate: number) {
  const step = Math.floor(rate * 0.01)
  // The high-pass filter preserves alignment and excludes the pitch harmonics.
  const cutoff = 2 * 2200 / rate
  const kernel = Float64Array.from({ length: RADIUS + 1 }, (_, lag) => lag === 0 ? 1 - cutoff :
    -Math.sin(Math.PI * cutoff * lag) / (Math.PI * lag) * (0.54 + 0.46 * Math.cos(Math.PI * lag / RADIUS)))
  const gain = kernel.reduce((sum, tap, lag) => sum + (lag === 0 ? tap : 2 * tap * (-1) ** lag), 0)
  const response = kernel.map(tap => tap / gain)
  const originalHigh = highBand(draft, response), convertedHigh = highBand(result, response)
  const original = frameLevels(draft, step), converted = frameLevels(result, step)
  const level = speechLevel(original)
  if (level < 0.001) return result
  const scale = speechLevel(converted) / level
  const sourceDetail = frameLevels(originalHigh, step), targetDetail = frameLevels(convertedHigh, step)
  const weight = sourceDetail.map((band, i) => {
    const transient = clamp((band / Math.max(0.001, original[i]) - 0.20) / 0.30, 0, 1)
    const audible = clamp((band / level - 0.012) / 0.04, 0, 1)
    const loss = clamp(1 - targetDetail[i] / (0.8 * scale * band + 1e-5), 0, 1)
    return transient * audible * loss
  })
  const smoothed = weight.map((_, frame) => SMOOTH.reduce((sum, tap, i) => {
    const at = frame + i - 3
    const reflected = at < 0 ? -1 - at : at >= weight.length ? 2 * weight.length - 1 - at : at
    return sum + tap * weight[reflected]
  }, 0) / SMOOTH_TOTAL)
  for (let i = 0; i < result.length; i++) {
    const at = clamp(i / step - 0.5, 0, smoothed.length - 1), first = Math.floor(at)
    const mix = smoothed[first] + (at - first) * (smoothed[Math.ceil(at)] - smoothed[first])
    result[i] = clamp(result[i] + 0.45 * mix * (scale * originalHigh[i] - convertedHigh[i]), -0.98, 0.98)
  }
  return result
}

export function preservesSpeechDetail(draft: Float32Array, converted: Float32Array, rate: number) {
  const motion = (speech: Float32Array) => speechMotion(speakerFilterbank(resample(speech, rate)).features)
  if (draft.length !== converted.length || voiceSimilarity(motion(draft), motion(converted)) < 0.92) return false

  const windows = Math.ceil(draft.length / (rate * 4.4))
  for (let i = 0; i < windows && windows > 1; i++) {
    const first = Math.round(i * draft.length / windows), last = Math.round((i + 1) * draft.length / windows)
    if (voiceSimilarity(motion(draft.subarray(first, last)), motion(converted.subarray(first, last))) < 0.90) return false
  }
  return true
}
