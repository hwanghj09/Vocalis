import { analyze, median, RATE, type Frame } from './analysis'
import { type Chimera, DEFAULT_VOICE, type Inverse, type Voice, VOWELS } from './chimera'
import { selectFormantTargets, type FormantTarget } from './formant-target'
import { preserveBriefUnvoicedSounds, shiftVoicedPitch, voicedRegions, type VoicedRegion } from './pitch-shift'
import { estimateSpeechProsody, speakerPitchRatio, type SpeechProsody } from './prosody'
import { clamp, envelopeFftSize, shapeVoicedSpectrum } from './spectral-envelope'
import { bandCorrection, correctionCurve, harmonicEnvelope, measureVowelEnvelopes, sharedTimbreCorrection, vowelDistance, type TimbreProfile } from './timbre'

const SIZE = envelopeFftSize(RATE)

export type VoiceTransferResult = {
  samples: Float32Array<ArrayBuffer>; sourceF0: number; targetF0: number; pitchRatio: number
  voicedCoverage: number; estimatedSource: boolean
}

type Transfer = ReturnType<Chimera['geometry']>['transfer']
type Response = { formants: number[]; gainDb: Float64Array; reference?: number[] }

const spectralBand = Float64Array.from({ length: SIZE / 2 + 1 }, (_, bin) => {
  const hz = bin * RATE / SIZE
  return clamp((hz - 120) / 240, 0, 1) * clamp((6600 - hz) / 1700, 0, 1)
})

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

function vowelResponses(engine: Chimera, source: Voice, target: Voice, input: Float32Array, analysis: ReturnType<typeof analyze>,
  observations: FormantTarget[], timbre?: TimbreProfile): Response[] {
  const vowels = [...new Set([...VOWELS, ...(timbre?.map(entry => entry.vowel) ?? [])])]
  const templates = vowels.map(vowel => ({ vowel, response: engine.geometry({ ...source, vowel }).transfer }))
  const measuredSource = timbre?.length
    ? measureVowelEnvelopes(input, analysis, observations, templates.map(({ vowel, response }) => ({ vowel, formants: response.formants }))) : []
  const shared = timbre && sharedTimbreCorrection(timbre)
  return templates.map(({ vowel, response: from }) => {
    const targetVowel = timbre?.find(entry => entry.vowel === vowel)
    const sourceVowel = measuredSource.find(entry => entry.vowel === vowel)
    const to = engine.geometry({ ...target, vowel }, targetVowel?.articulation).transfer
    const sourceDb = sampledResponse(from)
    const difference = sampledResponse(to).map((db, i) => db - sourceDb[i])
    const baseline = median(Array.from(difference.subarray(26, 257)))
    const measuredRatio = targetVowel && sourceVowel ? correctionCurve(targetVowel.envelopeDb, sourceVowel.envelopeDb) : undefined
    const measuredWeight = targetVowel && sourceVowel ? Math.min(0.92, 0.70 + 0.08 * Math.min(targetVowel.windows, sourceVowel.windows)) : 0
    // Smooth the ratio so the model corrects the envelope across harmonics
    // without imposing narrow notches or amplifying numerical nulls.
    const gainDb = difference.map((_, bin) => {
      const hz = bin * RATE / SIZE
      const reveal = spectralBand[bin]
      const radius = Math.max(4, Math.round(bin * 0.045))
      let total = 0, weight = 0
      for (let j = Math.max(0, bin - radius); j <= Math.min(difference.length - 1, bin + radius); j++) {
        const kernel = radius + 1 - Math.abs(j - bin)
        total += difference[j] * kernel
        weight += kernel
      }
      const physical = clamp(total / weight - baseline, -12, 12)
      if (measuredRatio) return reveal * ((1 - measuredWeight) * physical + measuredWeight * bandCorrection(measuredRatio, hz))
      const residual = targetVowel ? 0.75 * bandCorrection(targetVowel.correctionDb, hz) : shared ? 0.45 * bandCorrection(shared, hz) : 0
      return reveal * clamp(physical + residual, -14, 14)
    })
    return { formants: targetVowel?.formants && sourceVowel ? sourceVowel.formants : from.formants, gainDb,
      reference: targetVowel?.formants ? targetVowel.envelopeDb : undefined }
  })
}

function weightsFor(responses: Response[], formants: number[], measured: boolean) {
  if (formants.length < 2) return responses.map(() => 1 / responses.length)
  const distances = responses.map(response => measured && response.formants.length >= 2
    ? 0.16 * vowelDistance(formants, response.formants)
    : Math.log2(formants[0] / (response.formants[0] ?? 550)) ** 2 + Math.log2(formants[1] / (response.formants[1] ?? 1500)) ** 2)
  const nearest = Math.min(...distances)
  const weights = distances.map(distance => Math.exp(-7 * (distance - nearest)))
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  return weights.map(weight => weight / total)
}

function nearbyFormants(frames: Frame[], region: VoicedRegion, index: number) {
  for (const offset of [0, -1, 1, -2, 2]) {
    const at = index + offset
    if (at < region.firstFrame || at > region.lastFrame) continue
    if (frames[at].formants.length >= 2) return frames[at].formants
  }
  return []
}

function localCorrection(shifted: Float32Array, center: number, f0: number, formants: number[], responses: Response[], weights: number[]) {
  // Prefer the baseline response near vowel transitions or where the recording only supports other vowels.
  const candidates = responses.flatMap(({ formants: typical, reference }, i) => reference
    ? [{ reference, weight: weights[i] * clamp((4 - vowelDistance(formants, typical)) / 2.8, 0, 1) }] : [])
  const coverage = candidates.reduce((sum, candidate) => sum + candidate.weight, 0)
  if (coverage < 0.18) return undefined
  const actual = harmonicEnvelope(shifted, RATE, center / RATE, f0)
  if (!actual) return undefined
  const expected = actual.map((_, band) => candidates.reduce((sum, candidate) => sum + candidate.weight * candidate.reference[band], 0) / coverage)
  return { curve: correctionCurve(expected, actual), weight: 0.86 * coverage }
}

export function transferVoice(
  engine: Chimera, speech: Float32Array, target: Voice, progress: (fraction: number) => void = () => {}, averageStableCycles = false, timbre?: TimbreProfile,
  prosody?: SpeechProsody | null,
): VoiceTransferResult {
  if (!Number.isFinite(target.f0) || target.f0 <= 0) throw new Error('기준 목소리의 기본 진동수를 측정할 수 없습니다.')
  const analysis = analyze(speech, 60, fraction => progress(0.38 * fraction), { averageStableCycles })
  const input = speech.subarray(0, Math.round(analysis.duration * RATE))
  const regions = voicedRegions(analysis.frames, input.length)
  if (!regions.length || analysis.f0.value === null) {
    throw new Error('내용 음성에서 이어지는 유성 발화를 찾지 못했습니다. 한 사람이 말한 녹음으로 다시 시도하세요.')
  }
  const sourceProsody = prosody && estimateSpeechProsody(analysis.frames)
  const sourceF0 = sourceProsody?.f0 ?? median(regions.flatMap(region => analysis.frames.slice(region.firstFrame, region.lastFrame + 1).map(frame => frame.f0!)))
  const measured = timbre?.some(entry => entry.formants) ?? false
  const observations = selectFormantTargets(analysis, measured ? 7 : 4, 2)
  const neutral = { ...DEFAULT_VOICE, f0: sourceF0 }
  const estimate = observations.length ? estimateTransferModel(engine, observations.slice(0, 4), neutral, fraction => progress(0.38 + 0.19 * fraction)) : undefined
  const estimatedSource = !!estimate && estimate.best.rmse <= 180
  const sourceVoice = estimatedSource ? estimate.voice : neutral
  const pitchRatio = clamp(target.f0 / sourceF0, 0.55, 1.9)
  const localPitchRatio = sourceProsody && prosody ? speakerPitchRatio(sourceProsody, prosody, target.f0) : () => pitchRatio
  progress(0.6)
  const shifted = shiftVoicedPitch(input, analysis.frames, regions, sourceProsody ? localPitchRatio : pitchRatio)
  const responses = vowelResponses(engine, sourceVoice, target, input, analysis, observations, timbre)
  const gains = new Float64Array(SIZE / 2 + 1)
  const samples = shapeVoicedSpectrum(shifted, RATE, regions, (center, regionIndex) => {
    const region = regions[regionIndex]
    const index = clamp(Math.round((center / RATE - analysis.frames[0].time) / 0.02), region.firstFrame, region.lastFrame)
    const frame = analysis.frames[index]
    const formants = nearbyFormants(analysis.frames, region, index)
    const weights = weightsFor(responses, formants, measured)
    const edge = clamp((Math.min(center - region.start, region.end - center) / RATE - 0.018) / 0.028, 0, 1)
    const confidence = edge * clamp(((frame.hnr ?? 0) - 7) / 6, 0, 1)
    const local = measured && confidence > 0 && frame.f0 && formants.length >= 2
      ? localCorrection(shifted, center, clamp(frame.f0 * localPitchRatio(frame.f0), 60, 600), formants, responses, weights)
      : undefined
    const mix = confidence * (local?.weight ?? 0)
    for (let bin = 0; bin < gains.length; bin++) {
      const baseline = responses.reduce((total, response, i) => total + weights[i] * response.gainDb[bin], 0)
      const hz = bin * RATE / SIZE
      const db = local ? (1 - mix) * baseline + mix * spectralBand[bin] * bandCorrection(local.curve, hz) : baseline
      gains[bin] = 10 ** (db / 20)
    }
    return gains
  }, fraction => progress(0.63 + 0.34 * fraction))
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
