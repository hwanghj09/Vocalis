import { median, percentile, RATE, type Analysis, type Frame } from './analysis'
import { resample } from './audio'
import { SYNTH_RATE, VOWELS, type Chimera, type Voice } from './chimera'
import { selectFormantTargets, similarVowels, type FormantGroup, type FormantTarget } from './formant-target'
import { estimatePitch, pitchSignal } from './pitch'
import { correctionCurve, harmonicEnvelope, measureVowelEnvelopes, medianEnvelope, type TimbreProfile } from './timbre'
import { estimateTransferModel } from './voice-transfer'

export type RecordingCue = { time: number; section: 'vowels' | 'sentences' }

function observationsAcrossRecording(analysis: Analysis, frames: Frame[], perWindow: number, minimumFrames: number) {
  // Sample each part of a take so long held vowels at the start cannot crowd out the rest.
  const span = Math.max(8, Math.ceil(analysis.duration / 15))
  const blocks = Array.from({ length: Math.ceil(analysis.duration / span) }, () => [] as Frame[])
  for (const frame of frames) blocks[Math.min(blocks.length - 1, Math.floor(frame.time / span))].push(frame)
  return blocks.flatMap(block => selectFormantTargets({ ...analysis, frames: block }, perWindow, minimumFrames))
}

export function referenceProfile(analysis: Analysis, cues: RecordingCue[] = []) {
  const ranges = cues.map((cue, i) => ({
    ...cue, end: Math.min(analysis.duration, cues[i + 1]?.time ?? analysis.duration),
  }))
  const inSection = (time: number, section: RecordingCue['section']) =>
    ranges.some(range => range.section === section && time >= range.time + 0.04 && time <= range.end - 0.04)

  // A reader can leave the full script visible and read it straight through.
  // Use the entire signal when the first sentence's start wasn't marked.
  const sentences = analysis.frames.filter(frame => inSection(frame.time, 'sentences'))
  const wholeTake = () => observationsAcrossRecording(analysis, analysis.frames, 5, 2)
  if (!sentences.length) return { f0: analysis.f0.value, observations: wholeTake() }

  const pitch = sentences.flatMap(frame => (frame.hnr ?? 0) >= 5 ? frame.f0 ?? [] : [])
  const vowels = analysis.frames.filter(frame => inSection(frame.time, 'vowels'))
  const held = observationsAcrossRecording(analysis, vowels, 5, 4)
  const spoken = observationsAcrossRecording(analysis, sentences, 5, 2)
  const observations = [...held, ...spoken]
  return {
    f0: pitch.length >= 12 ? median(pitch) : analysis.f0.value,
    observations: observations.length ? observations : wholeTake(),
  }
}

function groupRepeatedVowels(observations: FormantTarget[]): FormantGroup[] {
  const runs: FormantTarget[][] = []
  for (const observation of [...observations].sort((a, b) => b.frames - a.frames)) {
    const run = runs.find(group => similarVowels(group[0].frequencies, observation.frequencies))
    if (run) run.push(observation)
    else runs.push([observation])
  }
  return runs.map(run => {
    const frequencies: number[] = []
    for (let band = 0; band < 4; band++) {
      const values = run.flatMap(observation => observation.frequencies[band] ?? [])
      if (values.length < Math.ceil(run.length * 0.7)) break
      const center = median(values)
      if (band >= 2 && (center <= frequencies[band - 1]
        || percentile(values, 0.9) - percentile(values, 0.1) > Math.max(160, center * 0.07))) break
      frequencies.push(center)
    }
    // Use the median for inference and keep a real window for the 3D example and lab report.
    const deviation = (target: FormantTarget) => frequencies.reduce((sum, value, i) =>
      sum + Math.abs(Math.log2(target.frequencies[i] / value)), 0)
    const examples = run.filter(target => target.frequencies.length >= frequencies.length)
    const observation = examples.reduce((best, next) => deviation(next) < deviation(best) ? next : best)
    const support = Math.min(1, Math.sqrt(median(run.map(target => target.frames)) / 5))
    return { frequencies, observation, windows: run.length, weight: support * (0.7 + 0.1 * Math.min(3, run.length)) }
  })
}

export function estimateReferenceModel(engine: Chimera, observations: FormantTarget[], voice: Voice, progress?: (fraction: number) => void) {
  const groups = groupRepeatedVowels(observations)
  if (groups.length >= 2) {
    const fitted = engine.fitReference(groups, voice, fraction => progress?.(0.8 * fraction))
    if (fitted) {
      progress?.(1)
      return fitted
    }
  }
  const examples = [...new Set([...groups.map(group => group.observation), ...observations])].slice(0, 5)
  const fitted = estimateTransferModel(engine, examples, voice, fraction => progress?.(0.8 + 0.2 * fraction))
  return { ...fitted, calibration: { windows: 1, vowels: 1 } }
}

export function calibrateTimbre(engine: Chimera, samples: Float32Array, analysis: Analysis, observations: FormantTarget[], voice: Voice,
  progress?: (fraction: number) => void): TimbreProfile {
  const templates = VOWELS.map(vowel => ({ vowel, formants: engine.geometry({ ...voice, vowel }).transfer.formants }))
  const measured = measureVowelEnvelopes(samples, analysis, observations, templates)
  return measured.flatMap((entry, index) => {
    const raw = engine.synthesize({ ...voice, vowel: entry.vowel }, 'vowel', '', 0.74).samples
    const baseline = resample(raw, SYNTH_RATE)
    const filtered = pitchSignal(baseline)
    const envelopes = [0.28, 0.36, 0.44, 0.52].flatMap(time => {
      const start = Math.round((time - 0.02) * RATE)
      const estimate = estimatePitch(filtered.subarray(start / 2, start / 2 + 320), baseline.subarray(start, start + 640))
      const envelope = harmonicEnvelope(baseline, RATE, time, estimate?.frequency ?? voice.f0)
      return envelope ? [envelope] : []
    })
    progress?.((index + 1) / measured.length)
    return envelopes.length ? [{ ...entry, correctionDb: correctionCurve(entry.envelopeDb, medianEnvelope(envelopes)) }] : []
  })
}
