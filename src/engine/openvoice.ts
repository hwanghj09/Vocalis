import { env, InferenceSession, Tensor } from 'onnxruntime-web/wasm'
import ortModule from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url'
import ortWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import { analyze, percentile, RATE } from './analysis'
import { resample } from './audio'
import { transform } from './fft'
import { shiftVoicedPitch, voicedRegions } from './pitch-shift'
import { clamp } from './spectral-envelope'

const MODEL_RATE = 22050
const FFT_SIZE = 1024
const HOP = 256
const BINS = FFT_SIZE / 2 + 1
const PAD = (FFT_SIZE - HOP) / 2
const CHANNELS = 192
const EMBEDDING_SIZE = 256
const EMBEDDING_VERSION = 'openvoice-v2'
const HANN = Float64Array.from({ length: FFT_SIZE }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / FFT_SIZE))

export type SpeakerProfile = { version: typeof EMBEDDING_VERSION; values: number[] }

env.wasm.numThreads = 1
env.wasm.wasmPaths = {
  mjs: new URL(ortModule, import.meta.url).href,
  wasm: new URL(ortWasm, import.meta.url).href,
}

function model(engineUrl: string, name: string) {
  const url = new URL(`../voice-models/${name}.onnx`, engineUrl)
  return InferenceSession.create(url.href, { executionProviders: ['wasm'] })
}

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

function frameLevels(samples: Float32Array, step: number) {
  return Array.from({ length: Math.ceil(samples.length / step) }, (_, frame) => {
    const part = samples.subarray(frame * step, (frame + 1) * step)
    let energy = 0
    for (const value of part) energy += value * value
    return Math.sqrt(energy / part.length)
  })
}

function speakerClips(samples: Float32Array, rate: number) {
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
  return clips.length <= 4 ? clips : Array.from({ length: 4 }, (_, i) => clips[Math.floor((i + 0.5) * clips.length / 4)])
}

async function encodeSpeaker(session: InferenceSession, clips: ReturnType<typeof speakerClips>, rate: number) {
  if (!clips.length) throw new Error('녹음에서 목소리 특징을 추출할 수 없습니다.')
  const combined = Array<number>(EMBEDDING_SIZE).fill(0)
  const total = clips.reduce((weight, clip) => weight + clip.weight, 0)
  for (const { signal, weight } of clips) {
    const clip = rate === MODEL_RATE ? signal : resample(signal, rate, MODEL_RATE)
    const { speaker } = await session.run({ spec: spectrogram(clip, 0, Math.floor(clip.length / HOP)) })
    const values = speaker.data
    if (!(values instanceof Float32Array) || values.length !== combined.length || !values.every(Number.isFinite)) {
      throw new Error('녹음의 화자 특징을 읽을 수 없습니다.')
    }
    values.forEach((value, i) => { combined[i] += value * weight / total })
    speaker.dispose()
  }
  return combined
}

export async function learnSpeaker(engineUrl: string, reference: Float32Array, start = 0): Promise<SpeakerProfile> {
  const marked = start ? speakerClips(reference.subarray(Math.round(start * RATE)), RATE) : []
  const clips = marked.length ? marked : speakerClips(reference, RATE)
  const session = await model(engineUrl, 'openvoice_speaker')
  try { return { version: EMBEDDING_VERSION, values: await encodeSpeaker(session, clips, RATE) } }
  finally { await session.release() }
}

export function validSpeaker(profile?: SpeakerProfile) {
  return profile?.version === EMBEDDING_VERSION && profile.values.length === EMBEDDING_SIZE && profile.values.every(Number.isFinite)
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

function preservePauses(original: Float32Array, converted: Float32Array<ArrayBuffer>, rate: number) {
  const step = Math.round(rate * 0.01)
  const levels = frameLevels(original, step)
  const floor = Math.max(0.0004, 0.015 * percentile(levels, 0.9))
  let began = -1
  for (let i = 0; i <= levels.length; i++) {
    if (i < levels.length && levels[i] < floor) {
      if (began === -1) began = i
      continue
    }
    if (began === -1) continue
    if (i - began >= 6) {
      const end = Math.min(i * step, original.length)
      for (let at = began * step; at < end; at++) {
        const factor = Math.min(1, (at - began * step) / step, (end - at - 1) / step)
        converted[at] = (1 - factor) * converted[at] + factor * original[at]
      }
    }
    began = -1
  }
  return converted
}

function changePitch(signal: Float32Array<ArrayBuffer>, steps: number) {
  if (!steps) return signal
  const analysis = analyze(resample(signal, MODEL_RATE), signal.length / MODEL_RATE)
  const ratio = 2 ** (clamp(steps, -12, 12) / 12)
  return shiftVoicedPitch(signal, analysis.frames, voicedRegions(analysis.frames, signal.length, MODEL_RATE), ratio, MODEL_RATE)
}

export async function convertVoice(engineUrl: string, speech: Float32Array, rate: number, target: SpeakerProfile, pitchSteps: number,
  progress: (fraction: number) => void = () => {}) {
  const input = resample(speech, rate, MODEL_RATE)
  const encoder = await model(engineUrl, 'openvoice_speaker')
  let source: number[]
  try { source = await encodeSpeaker(encoder, speakerClips(input, MODEL_RATE), MODEL_RATE) }
  finally { await encoder.release() }

  progress(0.13)
  const converter = await model(engineUrl, 'openvoice_converter_q8')
  const total = Math.ceil(input.length / HOP)
  const output = new Float32Array(total * HOP)
  const noise = latentNoise(total)
  const sourceTensor = new Tensor('float32', Float32Array.from(source), [1, EMBEDDING_SIZE, 1])
  // A modest increase in the source-to-reference difference reduces source timbre leakage.
  const timbre = Float32Array.from(target.values, (value, i) => value + 0.3 * (value - source[i]))
  const targetTensor = new Tensor('float32', timbre, [1, EMBEDDING_SIZE, 1])
  try {
    const size = 384, context = 64
    for (let first = 0; first < total; first += size) {
      const last = Math.min(total, first + size)
      const start = Math.max(0, first - context), end = Math.min(total, last + context)
      const frames = end - start
      const segmentNoise = new Float32Array(CHANNELS * frames)
      for (let channel = 0; channel < CHANNELS; channel++) {
        segmentNoise.set(noise.subarray(channel * total + start, channel * total + end), channel * frames)
      }
      const { audio } = await converter.run({
        spec: spectrogram(input, start, end), spec_lengths: new Tensor('int64', [BigInt(frames)], [1]),
        g_src: sourceTensor, g_tgt: targetTensor, noise: new Tensor('float32', segmentNoise, [1, CHANNELS, frames]),
        tau: new Tensor('float32', [0.3], []),
      })
      const samples = audio.data
      if (!(samples instanceof Float32Array) || samples.length !== frames * HOP || !samples.every(Number.isFinite)) {
        throw new Error('목소리 변환에서 유효한 소리를 생성하지 못했습니다.')
      }
      output.set(samples.subarray((first - start) * HOP, (last - start) * HOP), first * HOP)
      audio.dispose()
      progress(0.18 + 0.75 * last / total)
    }
  } finally { await converter.release() }

  const pitched = changePitch(output.subarray(0, input.length), pitchSteps)
  const final = new Float32Array(speech.length)
  const resized = resample(pitched, MODEL_RATE, rate)
  final.set(resized.subarray(0, final.length))
  const peak = final.reduce((max, value) => Math.max(max, Math.abs(value)), 0)
  if (peak < 1e-5) throw new Error('목소리 변환에서 유효한 소리를 생성하지 못했습니다.')
  if (peak > 0.98) for (let i = 0; i < final.length; i++) final[i] *= 0.98 / peak
  progress(1)
  return preservePauses(speech, final, rate)
}
