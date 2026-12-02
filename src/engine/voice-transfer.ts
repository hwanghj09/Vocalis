import { analyze, median, RATE, type Frame } from './analysis'
import { type Chimera, DEFAULT_VOICE, type Inverse, type Voice, VOWELS } from './chimera'
import { transform } from './fft'
import { selectFormantTargets, type FormantTarget } from './formant-target'
import { preserveBriefUnvoicedSounds, shiftVoicedPitch, voicedRegions, type VoicedRegion } from './pitch-shift'

const SIZE = 1024
const HOP = SIZE / 4
const TAU = 2 * Math.PI
const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value))
const window = Float64Array.from({ length: SIZE }, (_, i) => Math.sqrt(0.5 - 0.5 * Math.cos(TAU * (i + 0.5) / SIZE)))
const FADE = Math.round(RATE * 0.018)

export type VoiceTransferResult = {
  samples: Float32Array<ArrayBuffer>; sourceF0: number; targetF0: number; pitchRatio: number
  voicedCoverage: number; estimatedSource: boolean
}

type Transfer = ReturnType<Chimera['geometry']>['transfer']
type Response = { formants: number[]; gainDb: Float64Array }

export function estimateTransferModel(
  engine: Chimera, observations: FormantTarget[], voice: Voice, progress: (fraction: number) => void = () => {},
): Inverse {
  if (!observations.length) throw new Error('역추정에 사용할 안정된 모음을 찾지 못했습니다.')
  let selected: Inverse | undefined
  let bestScore = Infinity
  // Speech can contain vowels outside the engine templates. Search several
  // stretches and keep the model that best explains a stable articulation.
  for (const [index, observation] of observations.entries()) {
    const fitOne = (frequencies: number[], penalty = 0) => {
      const fitted = engine.fit(frequencies, voice)
      const score = fitted.best.rmse + 35 * (4 - frequencies.length) + 20 / Math.sqrt(observation.frames) + penalty
      if (score < bestScore) {
        bestScore = score
        selected = { ...fitted, observation: { ...observation, frequencies } }
      }
      return fitted.best.rmse
    }
    const frequencies = observation.frequencies
    let error = fitOne(frequencies)
    if (frequencies.length === 4 && error > 85) error = Math.min(error, fitOne(frequencies.slice(0, 3)))
    if (frequencies.length > 2 && error > 140) {
      // In marginal speech a pole near F0 can precede the true first formant.
      // Compare the shifted sequence only when the original calibration failed.
      if (frequencies[0] < 1.25 * observation.f0 && frequencies[1] < 900) fitOne(frequencies.slice(1), 25)
      fitOne(frequencies.slice(0, 2))
    }
    progress((index + 1) / observations.length)
  }
  return selected!
}

function sampledResponse(transfer: Transfer) {
  const { freqs, db } = transfer
  let next = 1
  return Float64Array.from({ length: SIZE / 2 + 1 }, (_, bin) => {
    const frequency = bin * RATE / SIZE
    while (next < freqs.length - 1 && freqs[next] < frequency) next++
    const mix = clamp((frequency - freqs[next - 1]) / (freqs[next] - freqs[next - 1]), 0, 1)
    return db[next - 1] * (1 - mix) + db[next] * mix
  })
}

function vowelResponses(engine: Chimera, source: Voice, target: Voice): Response[] {
  return VOWELS.map(vowel => {
    const from = engine.geometry({ ...source, vowel }).transfer
    const to = engine.geometry({ ...target, vowel }).transfer
    const sourceDb = sampledResponse(from)
    const difference = sampledResponse(to).map((db, i) => db - sourceDb[i])
    const baseline = median(Array.from(difference.subarray(26, 257)))
    // Smooth the ratio so the model corrects the envelope across harmonics
    // without imposing narrow notches or amplifying numerical nulls.
    const gainDb = difference.map((_, bin) => {
      const hz = bin * RATE / SIZE
      const reveal = clamp((hz - 120) / 240, 0, 1) * clamp((6600 - hz) / 1700, 0, 1)
      const radius = Math.max(4, Math.round(bin * 0.045))
      let total = 0, weight = 0
      for (let j = Math.max(0, bin - radius); j <= Math.min(difference.length - 1, bin + radius); j++) {
        const kernel = radius + 1 - Math.abs(j - bin)
        total += difference[j] * kernel
        weight += kernel
      }
      return reveal * clamp(total / weight - baseline, -12, 12)
    })
    return { formants: from.formants, gainDb }
  })
}

function weightsFor(responses: Response[], formants: number[]) {
  if (formants.length < 2) return responses.map(() => 1 / responses.length)
  const distances = responses.map(response => Math.log2(formants[0] / (response.formants[0] ?? 550)) ** 2
    + Math.log2(formants[1] / (response.formants[1] ?? 1500)) ** 2)
  const nearest = Math.min(...distances)
  const weights = distances.map(distance => Math.exp(-7 * (distance - nearest)))
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  return weights.map(weight => weight / total)
}

function nearbyFormants(frames: Frame[], region: VoicedRegion, center: number) {
  const index = clamp(Math.round((center / RATE - frames[0].time) / 0.02), region.firstFrame, region.lastFrame)
  for (const offset of [0, -1, 1, -2, 2]) {
    const at = index + offset
    if (at < region.firstFrame || at > region.lastFrame) continue
    if (frames[at].formants.length >= 2) return frames[at].formants
  }
  return []
}

function applyEnvelope(
  input: Float32Array, frames: Frame[], regions: VoicedRegion[], responses: Response[], progress: (fraction: number) => void,
) {
  const accum = new Float64Array(input.length)
  const coverage = new Float64Array(input.length)
  const real = new Float64Array(SIZE)
  const imag = new Float64Array(SIZE)
  let regionIndex = 0
  for (let start = HOP - SIZE; start < input.length; start += HOP) {
    const center = start + SIZE / 2
    while (regionIndex < regions.length && center >= regions[regionIndex].end) regionIndex++
    const region = regions[regionIndex]
    const voiced = region && center >= region.start
    let level = 1
    if (voiced) {
      const weights = weightsFor(responses, nearbyFormants(frames, region, center))
      for (let i = 0; i < SIZE; i++) real[i] = (input[start + i] ?? 0) * window[i]
      imag.fill(0)
      transform(real, imag)
      let originalEnergy = 0, newEnergy = 0
      for (let i = 0; i < SIZE; i++) {
        const bin = Math.min(i, SIZE - i)
        const dB = responses.reduce((sum, response, j) => sum + weights[j] * response.gainDb[bin], 0)
        const gain = 10 ** (dB / 20)
        const energy = real[i] ** 2 + imag[i] ** 2
        originalEnergy += energy
        newEnergy += energy * gain ** 2
        real[i] *= gain
        imag[i] *= gain
      }
      level = clamp(Math.sqrt((originalEnergy + 1e-14) / (newEnergy + 1e-14)), 0.55, 1.8)
      transform(real, imag, true)
    }
    for (let i = Math.max(0, -start); i < Math.min(SIZE, input.length - start); i++) {
      const at = start + i
      const weight = window[i] ** 2
      accum[at] += voiced ? real[i] * window[i] * level : input[at] * weight
      coverage[at] += weight
    }
    if ((start + SIZE) % (HOP * 24) === 0) progress(clamp(center / input.length, 0, 1))
  }
  const output = new Float32Array(input)
  for (const { start, end } of regions) {
    for (let i = start; i < end; i++) {
      const blend = Math.min(1, (i - start) / FADE, (end - 1 - i) / FADE)
      output[i] = input[i] * (1 - blend) + accum[i] / coverage[i] * blend
    }
  }
  return output
}

export function transferVoice(
  engine: Chimera, speech: Float32Array, target: Voice, progress: (fraction: number) => void = () => {}, averageStableCycles = false,
): VoiceTransferResult {
  if (!Number.isFinite(target.f0) || target.f0 <= 0) throw new Error('기준 목소리의 기본 진동수를 측정할 수 없습니다.')
  const analysis = analyze(speech, 60, fraction => progress(0.38 * fraction), { averageStableCycles })
  const input = speech.subarray(0, Math.round(analysis.duration * RATE))
  const regions = voicedRegions(analysis.frames, input.length)
  if (!regions.length || analysis.f0.value === null) {
    throw new Error('내용 음성에서 이어지는 유성 발화를 찾지 못했습니다. 한 사람이 말한 녹음으로 다시 시도하세요.')
  }
  const sourceF0 = median(regions.flatMap(region => analysis.frames.slice(region.firstFrame, region.lastFrame + 1).map(frame => frame.f0!)))
  const observations = selectFormantTargets(analysis, 4, 2)
  const neutral = { ...DEFAULT_VOICE, f0: sourceF0 }
  const estimate = observations.length ? estimateTransferModel(engine, observations, neutral, fraction => progress(0.38 + 0.19 * fraction)) : undefined
  const estimatedSource = !!estimate && estimate.best.rmse <= 180
  const sourceVoice = estimatedSource ? estimate.voice : neutral
  const pitchRatio = clamp(target.f0 / sourceF0, 0.55, 1.9)
  progress(0.6)
  const shifted = shiftVoicedPitch(input, analysis.frames, regions, pitchRatio)
  const responses = vowelResponses(engine, sourceVoice, target)
  const samples = applyEnvelope(shifted, analysis.frames, regions, responses, fraction => progress(0.63 + 0.34 * fraction))
  preserveBriefUnvoicedSounds(input, samples, analysis.frames, regions)
  let peak = 0
  for (const sample of samples) {
    if (!Number.isFinite(sample)) throw new Error('목소리 변환 중 유효하지 않은 샘플이 생성됐습니다.')
    peak = Math.max(peak, Math.abs(sample))
  }
  if (peak > 0.98) for (let i = 0; i < samples.length; i++) samples[i] *= 0.98 / peak
  progress(1)
  return {
    samples, sourceF0, targetF0: clamp(sourceF0 * pitchRatio, 60, 600), pitchRatio, estimatedSource,
    voicedCoverage: regions.reduce((sum, region) => sum + region.end - region.start, 0) / input.length,
  }
}
