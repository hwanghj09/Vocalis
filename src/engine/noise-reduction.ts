import type { Rnnoise } from '@shiguredo/rnnoise-wasm'
import { RATE } from './analysis'
import { resample } from './audio'
import { estimatePitch, pitchSignal } from './pitch'
import { reduceSteadyNoise } from './spectral-cleanup'

export const CLEANUP_RATE = 48000
const PCM_SCALE = 32768
const DRY_MIX = 0.12
let engine: Promise<Rnnoise> | undefined

export type CleanRecording = { samples: Float32Array<ArrayBuffer>; noiseReduced: boolean }

function mostlyCleanVoicing(samples: Float32Array) {
  const width = Math.round(0.04 * RATE)
  const checks = 24
  let coherent = 0
  for (let i = 0; i < checks; i++) {
    const start = Math.round((i + 0.5) * (samples.length - width) / checks)
    const frame = samples.subarray(start, start + width)
    const estimate = estimatePitch(pitchSignal(frame), frame)
    if ((estimate?.hnr ?? 0) >= 18) coherent++
  }
  return coherent >= 0.8 * checks
}

export async function cleanRecording(input: Float32Array, progress?: (fraction: number) => void): Promise<CleanRecording> {
  if (input.length < CLEANUP_RATE / 2 || !input.every(Number.isFinite)) throw new Error('0.5초 이상의 유효한 음성이 필요합니다.')
  const raw = resample(input, CLEANUP_RATE)
  const spectral = reduceSteadyNoise(raw, progress)
  if (spectral) return { samples: spectral, noiseReduced: spectral !== raw }
  if (mostlyCleanVoicing(raw)) return { samples: raw, noiseReduced: false }
  const samples = await reduceRecordingNoise(input, progress)
  return { samples, noiseReduced: true }
}

async function reduceRecordingNoise(input: Float32Array, progress?: (fraction: number) => void) {
  engine ??= import('@shiguredo/rnnoise-wasm').then(({ Rnnoise }) => Rnnoise.load()).catch(error => {
    engine = undefined
    throw error
  })
  const model = await engine
  const { frameSize } = model
  // The pinned RNNoise model delays synthesis by two 10 ms frames.
  const delay = 2 * frameSize
  const length = Math.ceil(input.length / frameSize) * frameSize + delay
  const frame = new Float32Array(frameSize)
  const filtered = new Float32Array(input.length)
  const state = model.createDenoiseState()
  try {
    for (let start = 0; start < length; start += frameSize) {
      for (let i = 0; i < frameSize; i++) frame[i] = (input[start + i] ?? 0) * PCM_SCALE
      state.processFrame(frame)
      const at = start - delay
      if (at >= 0) {
        for (let i = 0; i < Math.min(frameSize, input.length - at); i++) {
          filtered[at + i] = (1 - DRY_MIX) * frame[i] / PCM_SCALE + DRY_MIX * input[at + i]
        }
      }
      if (start % (frameSize * 25) === 0) progress?.(start / length)
    }
  } finally { state.destroy() }
  progress?.(1)
  return resample(filtered, CLEANUP_RATE)
}
