import { mean, median, percentile, powerSpectrum, RATE, type Analysis } from './analysis'
import type { FormantTarget } from './formant-target'
import { clamp, envelopeFftSize, shapeVoicedSpectrum } from './spectral-envelope'
import type { CalibrationVowel, VowelArticulation } from './vowel-calibration'

const BAND_STEP = 125
const BANDS = Array.from({ length: 49 }, (_, i) => BAND_STEP * (i + 1))
export type VowelTemplate = { vowel: CalibrationVowel; formants: number[] }
export type VowelObservation = FormantTarget & { guidedVowel?: CalibrationVowel }
type MeasuredVowel = VowelTemplate & { envelopeDb: number[]; windows: number; f0: number; guided: boolean }
export type TimbreProfile = (Pick<MeasuredVowel, 'vowel' | 'envelopeDb' | 'windows'> & {
  correctionDb: number[]; formants?: number[]; articulation?: VowelArticulation
})[]
export type TimedPhone = { ipa: string; kind: string; t0: number; t1: number }

// Sample the harmonic peaks in a window whose width depends on the measured F0.
// Integrating neighboring harmonics provides a smooth envelope between pitches.
export function harmonicEnvelope(samples: Float32Array, rate: number, time: number, f0: number) {
  const width = Math.round(rate * clamp(5 / f0, 0.032, 0.08))
  const start = Math.round(time * rate - width / 2)
  if (start < 0 || start + width > samples.length || !(f0 >= 60 && f0 <= 600)) return undefined
  const size = rate > 24000 ? 4096 : 2048
  const bins = powerSpectrum(samples.subarray(start, start + width), size)
  const resolution = rate / size
  const harmonics: number[] = []
  for (let hz = f0; hz <= 7200; hz += f0) {
    const bin = Math.round(hz / resolution)
    // Peak search tolerates fractional bins and mild pitch drift.
    const radius = Math.max(1, Math.floor(f0 * 0.18 / resolution))
    let power = 0
    for (let i = Math.max(1, bin - radius); i <= Math.min(bins.length - 1, bin + radius); i++) power = Math.max(power, bins[i])
    harmonics.push(power)
  }
  const peak = Math.max(...harmonics)
  if (!(peak > 1e-12)) return undefined
  const levels = BANDS.map(hz => {
    const radius = Math.max(165, 1.28 * f0, hz * 0.045)
    let weighted = 0, weights = 0
    for (let n = Math.max(1, Math.ceil((hz - radius) / f0)); n <= Math.min(harmonics.length, Math.floor((hz + radius) / f0)); n++) {
      const weight = 1 - Math.abs(n * f0 - hz) / radius
      weighted += weight * harmonics[n - 1]
      weights += weight
    }
    return 10 * Math.log10(Math.max(peak * 1e-5, weighted / (weights || 1)))
  })
  return normalizeEnvelope(levels)
}

function normalizeEnvelope(levels: number[]) {
  const center = mean(levels.slice(2, 26))
  return levels.map(level => level - center)
}

export function medianEnvelope(envelopes: number[][]) {
  return normalizeEnvelope(BANDS.map((_, i) => median(envelopes.map(envelope => envelope[i]))))
}

export function vowelDistance(formants: number[], template: number[]) {
  if (formants.length < 2 || template.length < 2) return Infinity
  const distance = (Math.log2(formants[0] / template[0]) / 0.27) ** 2 + (Math.log2(formants[1] / template[1]) / 0.25) ** 2
  const third = formants[2] && template[2] ? Math.min(3, (Math.log2(formants[2] / template[2]) / 0.25) ** 2) : 0
  return distance + 0.25 * third
}

export function measureVowelEnvelopes(
  input: Float32Array, analysis: Analysis, observations: VowelObservation[], templates: VowelTemplate[],
): MeasuredVowel[] {
  const measured = new Map<CalibrationVowel, { observation: VowelObservation; envelope: number[] }[]>()
  for (const observation of observations) {
    const ranked = templates.map(template => ({
      vowel: template.vowel, distance: vowelDistance(observation.frequencies, template.formants),
    })).sort((a, b) => a.distance - b.distance)
    const best = ranked[0]
    const vowel = observation.guidedVowel ?? (best && best.distance <= 2.8 && (ranked[1]?.distance ?? Infinity) >= best.distance + 0.3
      ? best.vowel : undefined)
    if (!vowel) continue

    const stable = analysis.frames.filter(frame => frame.time >= observation.start + 0.019 && frame.time <= observation.end - 0.019
      && frame.f0 !== null && (frame.hnr ?? 0) >= 7 && Math.abs(Math.log2(frame.f0 / observation.f0)) < 0.12)
    const count = Math.min(6, stable.length)
    const envelopes = Array.from({ length: count }, (_, i) => {
      const frame = stable[Math.floor((i + 0.5) * stable.length / count)]
      return harmonicEnvelope(input, RATE, frame.time, frame.f0!)
    }).filter(envelope => envelope !== undefined)
    if (envelopes.length < 2) continue
    const examples = measured.get(vowel) ?? []
    examples.push({ observation, envelope: medianEnvelope(envelopes) })
    measured.set(vowel, examples)
  }
  return [...measured].map(([vowel, examples]) => {
    const guides = examples.filter(example => example.observation.guidedVowel === vowel)
    const support = guides.length ? guides : examples
    const formants = [0, 1].map(band => median(support.map(example => example.observation.frequencies[band])))
    const third = support.flatMap(example => example.observation.frequencies[2] ?? [])
    if (third.length >= Math.ceil(0.7 * support.length) && percentile(third, 0.9) - percentile(third, 0.1) <= 210) {
      const f3 = median(third)
      if (f3 > formants[1] + 120) formants.push(f3)
    }
    return { vowel, formants, envelopeDb: medianEnvelope(support.map(example => example.envelope)), windows: support.length,
      f0: median(support.map(example => example.observation.f0)), guided: guides.length > 0 }
  })
}

export function correctionCurve(target: number[], baseline: number[]) {
  const difference = normalizeEnvelope(target.map((value, i) => value - baseline[i]))
  return difference.map((value, i) => clamp(0.60 * value + 0.20 * ((difference[i - 1] ?? value) + (difference[i + 1] ?? value)), -14, 14))
}

export function bandCorrection(curve: number[], frequency: number) {
  const position = clamp(frequency / BAND_STEP - 1, 0, curve.length - 1)
  const at = Math.floor(position)
  return curve[at] + ((curve[at + 1] ?? curve[at]) - curve[at]) * (position - at)
}

export function sharedTimbreCorrection(profile: TimbreProfile) {
  if (profile.length < 3) return undefined
  const common = medianEnvelope(profile.map(entry => entry.correctionDb))
  // Retain the broad coloration shared across several vowels, with the individual resonances smoothed out.
  return common.map((_, i) => mean(common.slice(Math.max(0, i - 4), i + 5)))
}

const CLOSE_VOWELS: Partial<Record<string, CalibrationVowel>> = { ɑ: 'a', ɐ: 'a', æ: 'e', ɛ: 'e', ɪ: 'i', ʊ: 'u', ɔ: 'o' }
function vowelCorrection(phone: string, profile: TimbreProfile, shared?: number[]) {
  const base = CLOSE_VOWELS[phone] ?? phone
  const entry = profile.find(item => item.vowel === base)
  if (!entry) return shared ? { curve: shared, strength: 0.45 } : undefined
  const strength = Math.min(0.94, 0.76 + 0.06 * entry.windows) * (base === phone ? 1 : 0.65)
  return { curve: entry.correctionDb, strength }
}

export function applySpeechTimbre(samples: Float32Array<ArrayBuffer>, rate: number, phones: TimedPhone[], profile: TimbreProfile,
  progress?: (fraction: number) => void) {
  const size = envelopeFftSize(rate)
  const gains = new Map<string, Float64Array>()
  const shared = sharedTimbreCorrection(profile)
  const regions = phones.flatMap(phone => {
    if (phone.kind !== 'vowel' || phone.t1 - phone.t0 < 0.028) return []
    const correction = vowelCorrection(phone.ipa, profile, shared)
    if (!correction) return []
    if (!gains.has(phone.ipa)) gains.set(phone.ipa, Float64Array.from({ length: size / 2 + 1 }, (_, bin) => {
      const hz = bin * rate / size
      const band = clamp((hz - 135) / 185, 0, 1) * clamp((6750 - hz) / 1500, 0, 1)
      return 10 ** (band * correction.strength * bandCorrection(correction.curve, hz) / 20)
    }))
    return [{ start: Math.max(0, Math.round(phone.t0 * rate)), end: Math.min(samples.length, Math.round(phone.t1 * rate)), ipa: phone.ipa }]
  })
  if (!regions.length) { progress?.(1); return samples }
  const output = shapeVoicedSpectrum(samples, rate, regions, (_, region) => gains.get(regions[region].ipa), progress)
  let peak = 0
  for (const sample of output) peak = Math.max(peak, Math.abs(sample))
  if (peak > 0.98) for (let i = 0; i < output.length; i++) output[i] *= 0.98 / peak
  return output
}
