import { median, type Analysis } from './analysis'
import { selectFormantTargets } from './formant-target'

export type RecordingCue = { time: number; section: 'vowels' | 'sentences' }

export function referenceProfile(analysis: Analysis, cues: RecordingCue[] = []) {
  const ranges = cues.map((cue, i) => ({
    ...cue, end: Math.min(analysis.duration, cues[i + 1]?.time ?? analysis.duration),
  }))
  const inSection = (time: number, section: RecordingCue['section']) =>
    ranges.some(range => range.section === section && time >= range.time + 0.04 && time <= range.end - 0.04)

  // A reader can leave the full script visible and read it straight through.
  // Use the entire signal when the first sentence's start wasn't marked.
  const sentences = analysis.frames.filter(frame => inSection(frame.time, 'sentences'))
  if (!sentences.length) return { f0: analysis.f0.value, observations: selectFormantTargets(analysis, 5, 2) }

  const pitch = sentences.flatMap(frame => (frame.hnr ?? 0) >= 5 ? frame.f0 ?? [] : [])
  const vowels = analysis.frames.filter(frame => inSection(frame.time, 'vowels'))
  const held = selectFormantTargets({ ...analysis, frames: vowels }, 4, 4)
  const spoken = selectFormantTargets({ ...analysis, frames: sentences }, 5 - held.length, 2)
  const observations = [...held, ...spoken]
  return {
    f0: pitch.length >= 12 ? median(pitch) : analysis.f0.value,
    observations: observations.length ? observations : selectFormantTargets(analysis, 5, 2),
  }
}
