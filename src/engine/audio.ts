import { RATE } from './analysis'

export const MAX_INPUT_SECONDS = 60
export const MAX_REFERENCE_SECONDS = 120

export function resample(samples: Float32Array, rate: number, target = RATE) {
  if (rate === target) return new Float32Array(samples)
  const ratio = rate / target
  const cutoff = Math.min(1, 1 / ratio)
  return Float32Array.from({ length: Math.round(samples.length / ratio) }, (_, k) => {
    const at = k * ratio
    let sum = 0, weight = 0
    for (let i = Math.max(0, Math.ceil(at - 16)); i <= Math.min(samples.length - 1, Math.floor(at + 16)); i++) {
      const d = i - at
      const x = Math.PI * d * cutoff
      const kernel = cutoff * (x === 0 ? 1 : Math.sin(x) / x) * (0.5 + 0.5 * Math.cos(Math.PI * d / 16))
      sum += samples[i] * kernel
      weight += kernel
    }
    return sum / (weight || 1)
  })
}

export function wav(samples: Float32Array, rate: number, artificial = false) {
  const label = new TextEncoder().encode('SYNTHETIC VOICE - VOCALIS\0')
  const padded = label.length + label.length % 2
  const metadata = artificial ? 20 + padded : 0
  const buffer = new ArrayBuffer(44 + samples.length * 2 + metadata)
  const view = new DataView(buffer)
  const tag = (offset: number, text: string) => new Uint8Array(buffer, offset, text.length).set(new TextEncoder().encode(text))
  tag(0, 'RIFF')
  view.setUint32(4, buffer.byteLength - 8, true)
  tag(8, 'WAVEfmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, rate, true)
  view.setUint32(28, rate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  if (artificial) {
    tag(36, 'LIST')
    view.setUint32(40, 12 + padded, true)
    tag(44, 'INFOICMT')
    view.setUint32(52, label.length, true)
    new Uint8Array(buffer, 56, label.length).set(label)
  }
  const data = 36 + metadata
  tag(data, 'data')
  view.setUint32(data + 4, samples.length * 2, true)
  samples.forEach((sample, i) => view.setInt16(data + 8 + 2 * i, Math.round(Math.max(-1, Math.min(1, sample)) * 32767), true))
  return new Blob([buffer], { type: 'audio/wav' })
}

export async function decode(blob: Blob, maxSeconds = MAX_INPUT_SECONDS, sampleRate = RATE) {
  if (blob.size > 64 * 1024 * 1024 || blob.size < 16) throw new Error('16바이트 이상, 64MB 이하의 오디오 파일을 선택하세요.')
  const context = new AudioContext(sampleRate === RATE ? undefined : { sampleRate })
  try {
    const buffer = await context.decodeAudioData(await blob.arrayBuffer())
    if (buffer.duration < 0.5) throw new Error('최소 0.5초 분량의 음성이 필요합니다.')
    const length = Math.min(buffer.length, buffer.sampleRate * maxSeconds)
    const mono = new Float32Array(length)
    for (let c = 0; c < buffer.numberOfChannels; c++) {
      const channel = buffer.getChannelData(c)
      for (let i = 0; i < length; i++) mono[i] += channel[i] / buffer.numberOfChannels
    }
    return { samples: resample(mono, buffer.sampleRate, sampleRate), originalDuration: buffer.duration }
  } finally { await context.close() }
}

export function demo(seconds = 60) {
  const samples = new Float32Array(Math.round(RATE * seconds))
  let seed = 2026
  let phase = 0
  const state = [0, 0, 0, 0, 0, 0, 0, 0]
  const vowels = [[760, 1160, 2600, 3420], [310, 2090, 2950, 3610], [430, 820, 2460, 3310]]
  for (let i = 0; i < samples.length; i++) {
    const t = i / RATE
    const index = Math.floor(t / 0.83)
    const phaseInPhrase = (t % 0.83) / 0.83
    const env = Math.max(0, Math.sin(Math.PI * Math.min(1, phaseInPhrase / 0.86))) ** 0.8
    const f0 = 148 + 18 * Math.sin(t * 2.6) + 9 * Math.sin(t * 0.63)
    phase += f0 / RATE
    const pulse = phase >= 1 ? 0.16 : 0
    if (phase >= 1) phase -= 1
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    const noise = seed / 2 ** 32 * 2 - 1
    let y = 0
    for (let j = 0; j < 4; j++) {
      const r = 0.983 - j * 0.004
      const value = 2 * r * Math.cos(2 * Math.PI * vowels[index % vowels.length][j] / RATE) * state[j * 2] - r * r * state[j * 2 + 1] + pulse
      state[j * 2 + 1] = state[j * 2]
      state[j * 2] = value
      y += value * (0.18 - j * 0.033)
    }
    samples[i] = 0.002 * noise + env * (y + noise * 0.006)
  }
  return samples
}

export async function record(onTime: (seconds: number) => void, onStop: (audio: Blob) => void, autoStop = 20) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, autoGainControl: false, echoCancellation: false, noiseSuppression: false } })
  const context = new AudioContext()
  try {
    await context.audioWorklet.addModule(new URL('./recorder.js', import.meta.url))
    await context.resume()
    const source = context.createMediaStreamSource(stream)
    const processor = new AudioWorkletNode(context, 'vocalis-recorder', { numberOfOutputs: 0 })
    const chunks: Float32Array[] = []
    let size = 0
    let stopped = false
    const finish = () => {
      if (stopped) return
      stopped = true
      stream.getTracks().forEach(track => track.stop())
      source.disconnect()
      processor.disconnect()
      void context.close()
      const raw = new Float32Array(size)
      let offset = 0
      for (const block of chunks) { raw.set(block, offset); offset += block.length }
      onStop(wav(raw, context.sampleRate))
    }
    processor.port.onmessage = ({ data }: MessageEvent<Float32Array | "finished">) => {
      if (stopped) return
      if (data === "finished") { finish(); return }
      const block = data.subarray(0, Math.max(0, Math.round(autoStop * context.sampleRate) - size))
      chunks.push(block)
      size += block.length
      onTime(size / context.sampleRate)
      if (size >= autoStop * context.sampleRate) finish()
    }
    source.connect(processor)
    return () => { if (!stopped) processor.port.postMessage('flush') }
  } catch (error) {
    stream.getTracks().forEach(track => track.stop())
    await context.close()
    throw error
  }
}
