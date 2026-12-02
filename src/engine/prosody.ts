import { median, percentile, type Frame } from './analysis'

// Semitone distances from the median to the lower and upper speech percentiles.
export type SpeechProsody = { f0: number; lower: number; upper: number }
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))

export function estimateSpeechProsody(frames: Frame[]): SpeechProsody | undefined {
  const runs: { time: number; pitch: number }[][] = []
  for (const frame of frames) {
    if (frame.f0 === null || frame.f0 < 60 || frame.f0 > 600 || (frame.hnr ?? 0) < 6) continue
    const pitch = 12 * Math.log2(frame.f0)
    const run = runs.at(-1)
    const prior = run?.at(-1)
    if (!run || !prior || frame.time - prior.time > 0.065 || Math.abs(pitch - prior.pitch) > 4) runs.push([{ time: frame.time, pitch }])
    else run.push({ time: frame.time, pitch })
  }
  // A sustained, nearly level calibration vowel should not dominate the statistics of speech.
  const pitches = runs.flatMap(run => {
    if (run.length < 4) return []
    const values = run.slice(1, -1).map(frame => frame.pitch)
    const held = run.at(-1)!.time - run[0].time > 0.5 && percentile(values, 0.9) - percentile(values, 0.1) < 0.65
    return held ? Array<number>(10).fill(median(values)) : values
  })
  if (pitches.length < 42) return undefined
  const center = median(pitches)
  const consistent = pitches.filter(pitch => Math.abs(pitch - center) <= 10)
  if (consistent.length < 42 || consistent.length < 0.7 * pitches.length) return undefined
  const mid = median(consistent)
  const lower = mid - percentile(consistent, 0.1), upper = percentile(consistent, 0.9) - mid
  return lower + upper >= 1.25 ? { f0: 2 ** (mid / 12), lower, upper } : undefined
}

// Log-F0 distribution mapping, with robust quantiles and conservative limits on octave shifts.
export function speakerPitchRatio(source: SpeechProsody, target: SpeechProsody, targetF0: number) {
  const anchor = source.f0 * clamp(targetF0 / source.f0, 0.55, 1.9)
  const global = (target.lower + target.upper) / (source.lower + source.upper)
  const lower = clamp(0.7 * target.lower / Math.max(0.65, source.lower) + 0.3 * global, 0.5, 2)
  const upper = clamp(0.7 * target.upper / Math.max(0.65, source.upper) + 0.3 * global, 0.5, 2)
  return (frequency: number) => {
    const offset = Math.log2(frequency / source.f0)
    const desired = anchor * 2 ** (offset * (offset < 0 ? lower : upper))
    return clamp(desired / frequency, 0.55, 1.9)
  }
}

export function plannedPitchScale(pitches: number[], reference: SpeechProsody) {
  if (pitches.length < 4) return 1
  const log = pitches.map(pitch => 12 * Math.log2(pitch))
  const range = Math.max(2, percentile(log, 0.9) - percentile(log, 0.1))
  return clamp((reference.lower + reference.upper) / range, 0.55, 1.9)
}
