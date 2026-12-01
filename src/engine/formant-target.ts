import { mean, median, percentile, type Analysis, type Frame } from './analysis'

export type FormantTarget = { frequencies: number[]; f0: number; start: number; end: number; frames: number }
export type FormantGroup = { frequencies: number[]; observation: FormantTarget; windows: number; weight: number }

export function similarVowels(a: number[], b: number[]) {
  return Math.abs(Math.log2(a[0] / b[0])) < 0.14 && Math.abs(Math.log2(a[1] / b[1])) < 0.14
}

export function selectFormantTargets(analysis: Analysis, limit: number, minimumFrames = 3): FormantTarget[] {
  const voiced = analysis.frames.filter(frame => frame.f0 !== null && (frame.hnr ?? 0) >= 5
    && frame.formants.length >= 2 && frame.formants[1] > frame.formants[0])
  const candidates: { run: Frame[]; score: number }[] = []

  // Frames are 40 ms apart for formants. Keep a single similar run; averaging
  // unrelated vowels can produce a formant vector that never occurred.
  for (const [index, seed] of voiced.entries()) {
    const run = [seed]
    for (let i = index + 1; i < voiced.length && run.length < 10; i++) {
      const next = voiced[i]
      if (next.time - run.at(-1)!.time > 0.081) break
      const f1Jump = Math.abs(next.formants[0] - seed.formants[0])
      const f2Jump = Math.abs(next.formants[1] - seed.formants[1])
      if (f1Jump > Math.max(60, seed.formants[0] * 0.10)
        || f2Jump > Math.max(110, seed.formants[1] * 0.08)) break
      run.push(next)
    }
    if (run.length < minimumFrames) continue
    const hnr = mean(run.map(frame => frame.hnr!))
    candidates.push({ run, score: run.length + Math.min(30, hnr) / 30 })
  }
  candidates.sort((a, b) => b.score - a.score)

  const selected: FormantTarget[] = []
  for (const { run } of candidates) {
    const start = Math.max(0, run[0].time - 0.02)
    const end = Math.min(analysis.duration, run.at(-1)!.time + 0.02)
    if (selected.some(target => start < target.end && end > target.start)) continue
    const frequencies: number[] = []
    for (let i = 0; i < 4; i++) {
      const values = run.flatMap(frame => frame.formants[i] ?? [])
      if (values.length < Math.ceil(run.length * 0.7)) break
      const middle = median(values)
      if (i > 0 && middle <= frequencies[i - 1]) break
      if (i > 1 && percentile(values, 0.9) - percentile(values, 0.1) > Math.max(160, middle * 0.07)) break
      frequencies.push(middle)
    }
    if (frequencies.length < 2 || selected.some(target => similarVowels(frequencies, target.frequencies))) continue
    selected.push({ frequencies, f0: median(run.map(frame => frame.f0!)), start, end, frames: run.length })
    if (selected.length >= limit) break
  }
  return selected
}

export function selectFormantTarget(analysis: Analysis) {
  return selectFormantTargets(analysis, 1)[0]
}
