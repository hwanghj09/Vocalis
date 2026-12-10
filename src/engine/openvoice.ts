import { Tensor, type InferenceSession } from 'onnxruntime-web/wasm'
import { analyze, percentile, RATE } from './analysis'
import { resample } from './audio'
import { transform } from './fft'
import { restoreConsonantDetail } from './consonant-detail'
import { estimateSpeechProsody, type SpeechProsody } from './prosody'
import { speakerFilterbank, speechMotion } from './speaker-fbank'
import { improvesSpeechPitch, planSpeechPitch } from './speech-pitch'
import { acceptsTimbreCorrection, frameLevels, meanVoice, normalizeSpeakerLevel, refineTimbre, SPEAKER_CHANNELS, SPEAKER_PROFILE_REVISION, validVoiceprint,
  voiceSimilarity, type SpeakerProfile, type VoiceExample } from './speaker-profile'
import { acceptsSpeakerMatch, compareSpeaker, makeVoiceprint, measureSpeaker } from './speaker-verifier'
import { matchVoiceBalance, voiceBalance } from './voice-balance'
import { loadVoiceModel } from './voice-runtime'

const MODEL_RATE = 22050
const FFT_SIZE = 1024
const HOP = 256
const BINS = FFT_SIZE / 2 + 1
const PAD = (FFT_SIZE - HOP) / 2
const CHANNELS = 192
const CHUNK_FRAMES = 384
const CONTEXT_FRAMES = 64
const OVERLAP_FRAMES = 4
const CALIBRATION_FRAMES = Math.round(2.6 * MODEL_RATE / HOP)
const HANN = Float64Array.from({ length: FFT_SIZE }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / FFT_SIZE))

// OpenVoice uses periodic Hann, reflection padding and linear STFT magnitudes.
function spectrogram(samples: Float32Array, start: number, end: number) {
  const frames = end - start
  const result = new Float32Array(BINS * frames)
  const real = new Float64Array(FFT_SIZE)
  const imag = new Float64Array(FFT_SIZE)
  for (let frame = 0; frame < frames; frame++) {
    const offset = (start + frame) * HOP - PAD
    for (let i = 0; i < FFT_SIZE; i++) {
      const at = offset + i
      const reflected = at < 0 ? -at : at >= samples.length ? 2 * samples.length - at - 2 : at
      real[i] = samples[reflected] * HANN[i]
    }
    imag.fill(0)
    transform(real, imag)
    for (let bin = 0; bin < BINS; bin++) result[bin * frames + frame] = Math.sqrt(real[bin] ** 2 + imag[bin] ** 2 + 1e-6)
  }
  return new Tensor('float32', result, [1, BINS, frames])
}

function speakerClips(samples: Float32Array, rate: number, limit = 4) {
  const step = Math.round(rate / 50)
  const rms = frameLevels(samples, step)
  const floor = Math.max(0.0007, 0.055 * percentile(rms, 0.9))
  const clips: { signal: Float32Array; weight: number }[] = []
  for (let start = 0; start < rms.length; start += 200) {
    const active = rms.slice(start, start + 200).flatMap((level, index) => level > floor ? start + index : [])
    if (active.length < 14) continue
    const first = Math.max(start, active[0] - 4) * step
    const last = (active.at(-1)! + 5) * step
    clips.push({ signal: samples.subarray(first, last), weight: Math.sqrt(active.length) })
  }
  return clips.length <= limit ? clips : Array.from({ length: limit }, (_, i) => clips[Math.floor((i + 0.5) * clips.length / limit)])
}

async function encodeSpeaker(session: InferenceSession, clips: ReturnType<typeof speakerClips>, rate: number, recurring = false) {
  if (!clips.length) throw new Error('녹음에서 목소리 특징을 추출할 수 없습니다.')
  const examples: VoiceExample[] = []
  for (const { signal, weight } of clips) {
    const clip = rate === MODEL_RATE ? signal : resample(signal, rate, MODEL_RATE)
    const { speaker } = await session.run({ spec: spectrogram(clip, 0, Math.floor(clip.length / HOP)) })
    try {
      const values = speaker.data
      if (!(values instanceof Float32Array) || values.length !== SPEAKER_CHANNELS || !values.every(Number.isFinite)) {
        throw new Error('녹음의 화자 특징을 읽을 수 없습니다.')
      }
      examples.push({ values: new Float32Array(values), weight })
    } finally { speaker.dispose() }
  }
  return meanVoice(examples, recurring)
}

export async function learnSpeaker(engineUrl: string, reference: Float32Array, start = 0): Promise<SpeakerProfile> {
  const normalized = normalizeSpeakerLevel(reference, RATE)
  const section = normalized.subarray(Math.round(start * RATE))
  const marked = start ? speakerClips(section, RATE, 6) : []
  const clips = marked.length ? marked : speakerClips(normalized, RATE, 6)
  const session = await loadVoiceModel(engineUrl, 'openvoice_speaker')
  let values: number[]
  try { values = await encodeSpeaker(session, clips, RATE, true) }
  finally { await session.release() }
  let voiceprint: number[] | undefined
  try {
    const verifier = await loadVoiceModel(engineUrl, 'campplus_q8')
    try { voiceprint = await makeVoiceprint(verifier, clips, RATE) }
    finally { await verifier.release() }
  } catch (error) { console.warn('Voice similarity model unavailable', error) }
  const balance = voiceBalance(marked.length ? reference.subarray(Math.round(start * RATE)) : reference, RATE)
  return { version: 'openvoice-v2', revision: SPEAKER_PROFILE_REVISION, values, voiceprint, balance }
}

function latentNoise(frames: number) {
  let state = 69791
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return (state + 1) / 4294967297
  }
  const result = new Float32Array(CHANNELS * frames)
  for (let i = 0; i < result.length; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(random())), angle = 2 * Math.PI * random()
    result[i] = radius * Math.cos(angle)
    result[i + 1] = radius * Math.sin(angle)
  }
  return result
}

type RenderWindow = (start: number, end: number, timbre: Float32Array<ArrayBuffer>) => Promise<Float32Array<ArrayBuffer>>

function voiceRenderer(session: InferenceSession, input: Float32Array, source: number[], total: number): RenderWindow {
  const noise = latentNoise(total)
  const sourceTensor = new Tensor('float32', Float32Array.from(source), [1, SPEAKER_CHANNELS, 1])
  return async (first, last, timbre) => {
    const start = Math.max(0, first - CONTEXT_FRAMES), end = Math.min(total, last + CONTEXT_FRAMES)
    const frames = end - start
    const segmentNoise = new Float32Array(CHANNELS * frames)
    for (let channel = 0; channel < CHANNELS; channel++) {
      segmentNoise.set(noise.subarray(channel * total + start, channel * total + end), channel * frames)
    }
    const { audio } = await session.run({
      spec: spectrogram(input, start, end), spec_lengths: new Tensor('int64', [BigInt(frames)], [1]),
      g_src: sourceTensor, g_tgt: new Tensor('float32', timbre, [1, SPEAKER_CHANNELS, 1]),
      noise: new Tensor('float32', segmentNoise, [1, CHANNELS, frames]), tau: new Tensor('float32', [0.3], []),
    })
    try {
      const samples = audio.data
      if (!(samples instanceof Float32Array) || samples.length !== frames * HOP || !samples.every(Number.isFinite)) {
        throw new Error('목소리 변환에서 유효한 소리를 생성하지 못했습니다.')
      }
      return samples.slice((first - start) * HOP, (last - start) * HOP)
    } finally { audio.dispose() }
  }
}

function calibrationWindow(input: Float32Array, total: number) {
  const size = Math.min(total, CALIBRATION_FRAMES)
  const interval = Math.max(1, Math.round(size / 3))
  let best = 0, density = -1
  for (let first = 0; first <= total - size; first += interval) {
    const end = Math.min(input.length, (first + size) * HOP)
    const levels: number[] = []
    let active = 0
    for (let at = first * HOP; at < end; at += 8) {
      const value = Math.abs(input[at])
      levels.push(value)
      active += Number(value > 0.012)
    }
    // Prefer a mostly spoken span over one dominated by a breath or silence.
    const coverage = active / levels.length + 0.08 * percentile(levels, 0.6) / Math.max(0.01, percentile(levels, 0.99))
    if (coverage > density) { best = first; density = coverage }
  }
  return { first: best, last: best + size }
}

async function verifyCorrection(engineUrl: string, source: Float32Array, baseline: Float32Array, trial: Float32Array, reference: number[]) {
  const session = await loadVoiceModel(engineUrl, 'campplus_q8')
  try {
    const { voiceprint } = await measureSpeaker(session, source, MODEL_RATE)
    const inputPrint = Array.from(voiceprint)
    const middle = Math.floor(source.length / 2)
    const boundaries = source.length >= 2.3 * MODEL_RATE ? [0, middle, source.length] : [0, source.length]
    const before = [], after = []
    for (let i = 0; i + 1 < boundaries.length; i++) {
      const start = boundaries[i], end = boundaries[i + 1]
      const motion = speechMotion(speakerFilterbank(resample(source.subarray(start, end), MODEL_RATE)).features)
      const score = async (wave: Float32Array) => {
        const measured = await measureSpeaker(session, wave.subarray(start, end), MODEL_RATE)
        const articulation = voiceSimilarity(speechMotion(measured.features), motion)
        return compareSpeaker(measured.voiceprint, reference, inputPrint, articulation)
      }
      before.push(await score(baseline))
      after.push(await score(trial))
    }
    return acceptsSpeakerMatch(before, after)
  } finally { await session.release() }
}

async function calibratedVoice(encoder: InferenceSession, render: RenderWindow, engineUrl: string, input: Float32Array,
  total: number, source: number[], target: SpeakerProfile, baseline: Float32Array<ArrayBuffer>, textTimbre: boolean) {
  const { values, voiceprint } = target
  if (input.length < 2.1 * MODEL_RATE || voiceSimilarity(source, values) > 0.955) return undefined
  if (textTimbre && !validVoiceprint(voiceprint)) return undefined
  // Test the whole phrase when it already fits in one conversion window.
  const { first, last } = textTimbre && total <= CHUNK_FRAMES ? { first: 0, last: total } : calibrationWindow(input, total)
  const initial = await render(first, last, baseline)
  const original = { first, last, samples: initial, timbre: baseline }
  const measured = textTimbre ? undefined : await encodeSpeaker(encoder, speakerClips(initial, MODEL_RATE), MODEL_RATE)
  if (measured && voiceSimilarity(measured, values) >= 0.95) return original
  const timbre = measured ? refineTimbre(baseline, values, source, measured) : Float32Array.from(values)
  const trial = await render(first, last, timbre)
  const corrected = { first, last, samples: trial, timbre }
  if (validVoiceprint(voiceprint)) {
    try {
      const segment = input.subarray(first * HOP, last * HOP)
      if (await verifyCorrection(engineUrl, segment, initial, trial, voiceprint)) return corrected
    } catch (error) { console.warn('Voice similarity check unavailable', error) }
  }
  if (!measured) return original
  const checked = await encodeSpeaker(encoder, speakerClips(trial, MODEL_RATE), MODEL_RATE)
  return acceptsTimbreCorrection(measured, checked, values, source) ? corrected : original
}

function speechPauses(original: Float32Array, rate: number) {
  const step = Math.round(rate * 0.01)
  const levels = frameLevels(original, step)
  const floor = Math.max(0.0004, 0.015 * percentile(levels, 0.9))
  const pauses: { start: number; end: number }[] = []
  let began = -1
  for (let i = 0; i <= levels.length; i++) {
    if (i < levels.length && levels[i] < floor) {
      if (began === -1) began = i
      continue
    }
    if (began === -1) continue
    if (i - began >= 6) pauses.push({ start: began * step, end: Math.min(i * step, original.length) })
    began = -1
  }
  return pauses
}

function preservePauses(original: Float32Array, converted: Float32Array<ArrayBuffer>, rate: number, pauses: ReturnType<typeof speechPauses>) {
  const step = Math.round(rate * 0.01)
  for (const { start, end } of pauses) for (let at = start; at < end; at++) {
    const factor = Math.min(1, (at - start) / step, (end - at - 1) / step)
    converted[at] = (1 - factor) * converted[at] + factor * original[at]
  }
  return converted
}

async function preferRetunedSpeech(engineUrl: string, source: Float32Array, baseline: Float32Array, trial: Float32Array, rate: number,
  prosody: SpeechProsody, pitchSteps: number, voiceprint: number[]) {
  const pitch = (wave: Float32Array) => estimateSpeechProsody(analyze(resample(wave, rate), wave.length / rate).frames)
  const before = pitch(baseline), after = pitch(trial)
  if (!before || !after || !improvesSpeechPitch(before, after, prosody, pitchSteps)) return false

  // A change near the end of a long utterance can be missed by a single probe.
  const windows = Math.ceil(source.length / (CHUNK_FRAMES * HOP * rate / MODEL_RATE))
  const session = await loadVoiceModel(engineUrl, 'campplus_q8')
  try {
    for (let window = 0; window < windows; window++) {
      const start = Math.round(window * source.length / windows)
      const end = Math.round((window + 1) * source.length / windows)
      const motion = speechMotion(speakerFilterbank(resample(source.subarray(start, end), rate)).features)
      const score = async (wave: Float32Array) => {
        const measured = await measureSpeaker(session, wave.subarray(start, end), rate)
        return { likeness: voiceSimilarity(measured.voiceprint, voiceprint), articulation: voiceSimilarity(speechMotion(measured.features), motion) }
      }
      const original = await score(baseline), retuned = await score(trial)
      if (retuned.likeness < original.likeness + 0.008 || retuned.articulation < original.articulation - 0.008) return false
    }
    return true
  } finally { await session.release() }
}

export type VoiceConversionOptions = { calibrate?: boolean; referenceProsody?: SpeechProsody | null; textTimbre?: boolean; retainConsonants?: boolean }

export async function convertVoice(engineUrl: string, speech: Float32Array, rate: number, target: SpeakerProfile, pitchSteps: number,
  progress: (fraction: number) => void = () => {}, options: VoiceConversionOptions = {}) {
  const input = resample(speech, rate, MODEL_RATE)
  const encoder = await loadVoiceModel(engineUrl, 'openvoice_speaker')
  const total = Math.ceil(input.length / HOP)
  const output = new Float32Array(total * HOP)
  try {
    const source = await encodeSpeaker(encoder, speakerClips(input, MODEL_RATE), MODEL_RATE)
    progress(0.13)
    const converter = await loadVoiceModel(engineUrl, 'openvoice_converter_q8')
    try {
      const render = voiceRenderer(converter, input, source, total)
      // Increase the source-to-reference difference modestly to reduce source leakage.
      const baseline = Float32Array.from(target.values, (value, i) => value + 0.3 * (value - source[i]))
      const probe = options.calibrate || options.textTimbre
        ? await calibratedVoice(encoder, render, engineUrl, input, total, source, target, baseline, !!options.textTimbre)
          .catch(error => { console.warn('Voice timbre calibration unavailable', error) })
        : undefined
      const timbre = probe?.timbre ?? baseline
      if (!options.calibrate) {
        // Text synthesis already validates the pronunciation of its chosen
        // conversion. Preserve its original rendering windows exactly.
        const remaining = probe ? [[0, probe.first], [probe.last, total]] : [[0, total]]
        let processed = 0
        if (probe) {
          output.set(probe.samples, probe.first * HOP)
          processed = probe.last - probe.first
          progress(0.18 + 0.75 * processed / total)
        }
        for (const [start, end] of remaining) for (let first = start; first < end; first += CHUNK_FRAMES) {
          const last = Math.min(end, first + CHUNK_FRAMES)
          output.set(await render(first, last, timbre), first * HOP)
          processed += last - first
          progress(0.18 + 0.75 * processed / total)
        }
      } else if (probe?.first === 0 && probe.last === total) {
        output.set(probe.samples)
        progress(0.93)
      } else {
        // Neighboring renders have separate context windows. Blend their
        // overlapping audio to avoid a sharp waveform discontinuity at a seam.
        for (let first = 0; first < total; first += CHUNK_FRAMES) {
          const last = Math.min(total, first + CHUNK_FRAMES)
          const start = Math.max(0, first - OVERLAP_FRAMES)
          const rendered = await render(start, last, timbre)
          const overlap = (first - start) * HOP
          for (let i = 0; i < overlap; i++) {
            const mix = 0.5 - 0.5 * Math.cos(Math.PI * (i + 1) / overlap)
            const at = start * HOP + i
            output[at] += mix * (rendered[i] - output[at])
          }
          output.set(rendered.subarray(overlap), first * HOP)
          progress(0.18 + 0.75 * last / total)
        }
      }
    } finally { await converter.release() }
  } finally { await encoder.release() }

  const pauses = speechPauses(speech, rate)
  const { referenceProsody, textTimbre } = options
  const renderPitch = planSpeechPitch(output.subarray(0, input.length), MODEL_RATE, pitchSteps, referenceProsody, pauses.map(pause => pause.start / rate))
  const finish = (usePulseSpacing = false) => {
    const resized = resample(renderPitch(usePulseSpacing), MODEL_RATE, rate)
    const final = new Float32Array(speech.length)
    final.set(resized.subarray(0, final.length))
    const balanced = textTimbre ? matchVoiceBalance(final, rate, target.balance) : final
    const peak = balanced.reduce((max, value) => Math.max(max, Math.abs(value)), 0)
    if (peak < 1e-5) throw new Error('목소리 변환에서 유효한 소리를 생성하지 못했습니다.')
    if (peak > 0.98) for (let i = 0; i < balanced.length; i++) balanced[i] *= 0.98 / peak
    return preservePauses(speech, balanced, rate, pauses)
  }
  let result = finish()
  if (textTimbre && referenceProsody && validVoiceprint(target.voiceprint)) {
    try {
      const trial = finish(true)
      if (await preferRetunedSpeech(engineUrl, speech, result, trial, rate, referenceProsody, pitchSteps, target.voiceprint)) result = trial
    } catch (error) { console.warn('Retuned speech verification unavailable', error) }
  }
  if (options.retainConsonants) restoreConsonantDetail(speech, result, rate)
  progress(1)
  return result
}
