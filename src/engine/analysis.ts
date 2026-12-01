export const RATE = 16000
export const DURATIONS = [5, 10, 20, 40, 60]
const FFT_SIZE = 1024
const WINDOW = 640
const HOP = 320
const db = (power: number) => 10 * Math.log10(Math.max(power, 1e-12))
export const mean = (values: number[]) => values.reduce((total, value) => total + value, 0) / values.length
export const median = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b)
  const middle = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
}
export function percentile(values: number[], fraction: number) {
  const sorted = [...values].sort((a, b) => a - b)
  return sorted[Math.round((sorted.length - 1) * fraction)]
}
export type Reading = { value: number | null; support: number; interval?: [number, number] }
export type Frame = { time: number; intensity: number; f0: number | null; formants: number[]; hnr: number | null }
export type Analysis = {
  rate: number; duration: number; elapsed: number; speech: number; voiced: number; clipping: number
  noiseFloor: number; snr: number | null; activityRate: number; rms: number; warnings: string[]
  f0: Reading; formants: Reading[]; hnr: Reading; jitter: Reading; shimmer: Reading; tilt: Reading
  frames: Frame[]; bands: number[][]; spectrum: number[]; harmonics: { frequency: number; level: number }[]
  waveform: [number, number][]; segments: { start: number; end: number }[]
}

export function powerSpectrum(samples: ArrayLike<number>, size = FFT_SIZE, window = true) {
  const real = new Float64Array(size)
  const imag = new Float64Array(size)
  for (let i = 0, j = 0; i < size; i++) {
    if (i < samples.length) real[j] = samples[i] * (window ? 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (samples.length - 1)) : 1)
    let bit = size >> 1
    while (bit > 0 && j & bit) { j ^= bit; bit >>= 1 }
    j ^= bit
  }
  for (let length = 2; length <= size; length *= 2) {
    const angle = -2 * Math.PI / length
    for (let j = 0; j < length / 2; j++) {
      const cosine = Math.cos(angle * j)
      const sine = Math.sin(angle * j)
      for (let i = j; i < size; i += length) {
        const k = i + length / 2
        const r = cosine * real[k] - sine * imag[k]
        const q = sine * real[k] + cosine * imag[k]
        real[k] = real[i] - r
        imag[k] = imag[i] - q
        real[i] += r
        imag[i] += q
      }
    }
  }
  return real.slice(0, size / 2).map((r, i) => (r * r + imag[i] ** 2) * (4 / samples.length ** 2))
}

function pitch(frame: Float32Array) {
  const limit = Math.floor(RATE / 65)
  const difference = new Float64Array(limit + 1)
  const width = frame.length - limit
  let sum = 0
  for (let lag = 1; lag <= limit; lag++) {
    let error = 0
    for (let i = 0; i < width; i++) error += (frame[i] - frame[i + lag]) ** 2
    sum += error
    difference[lag] = sum > 0 ? error * lag / sum : 1
  }
  let lag = Math.floor(RATE / 500)
  while (lag < limit && difference[lag] > 0.19) lag++
  while (lag < limit && difference[lag + 1] < difference[lag]) lag++
  if (lag === limit || difference[lag] > 0.19) return null
  const left = difference[lag - 1], right = difference[lag + 1], center = difference[lag]
  const offset = (left - right) / (2 * (left + right - 2 * center) || 1)
  return { frequency: RATE / (lag + Math.max(-0.5, Math.min(0.5, offset))), hnr: Math.min(45, db((1 - center) / Math.max(center, 1e-6))) }
}

function lpcFormants(frame: Float32Array, f0: number) {
  const order = 18
  const emphasized = frame.map((sample, i) => (sample - 0.96 * (frame[i - 1] ?? sample)) * (0.54 - 0.46 * Math.cos(2 * Math.PI * i / (frame.length - 1))))
  const corr = Array.from({ length: order + 1 }, (_, lag) => {
    let result = 0
    for (let i = lag; i < emphasized.length; i++) result += emphasized[i] * emphasized[i - lag]
    return result
  })
  let residual = corr[0] * 1.0001
  let coefficients = [1, ...Array<number>(order).fill(0)]
  for (let i = 1; i <= order && residual > 1e-10; i++) {
    let error = corr[i]
    for (let j = 1; j < i; j++) error += coefficients[j] * corr[i - j]
    const reflection = -error / residual
    if (Math.abs(reflection) >= 1) break
    const previous = coefficients
    coefficients = previous.map((a, j) => j === i ? reflection : j > 0 && j < i ? a + reflection * previous[i - j] : a)
    residual *= 1 - reflection ** 2
  }
  // Peaks need finite bandwidth and prominence to reduce harmonic false positives.
  const response = Array.from({ length: 228 }, (_, k) => {
    const omega = 2 * Math.PI * (160 + k * 20) / RATE
    let real = 1, imag = 0
    for (let j = 1; j <= order; j++) {
      real += coefficients[j] * Math.cos(omega * j)
      imag += coefficients[j] * Math.sin(omega * j)
    }
    return -db(real ** 2 + imag ** 2)
  })
  const peaks: number[] = []
  for (let i = 4; i < response.length - 5 && peaks.length < 4; i++) {
    if (response[i] <= response[i - 1] || response[i] < response[i + 1]) continue
    const freq = 160 + i * 20
    const prominence = response[i] - Math.max(Math.min(...response.slice(i - 5, i)), Math.min(...response.slice(i + 1, i + 6)))
    if (freq > Math.max(200, f0 * 1.26) && prominence > 0.6 && freq - (peaks.at(-1) ?? 0) > 190) peaks.push(freq)
  }
  return peaks
}

function reading(values: number[], total: number): Reading {
  return values.length ? {
    value: median(values), support: values.length / Math.max(1, total),
    interval: [percentile(values, 0.1), percentile(values, 0.9)],
  } : { value: null, support: 0 }
}

function perturbation(samples: Float32Array, frames: Frame[]) {
  let stable = 0
  let best = 0
  let end = 0
  for (let i = 0; i < frames.length; i++) {
    const a = frames[i], b = frames[i - 1]
    stable = a.f0 && (a.hnr ?? 0) > 12 && b?.f0 && Math.abs(a.f0 - b.f0) / b.f0 < 0.025
      && Math.abs(a.intensity - b.intensity) < 2 ? stable + 1 : 0
    if (stable > best) { best = stable; end = i }
  }
  const missing = { value: null, support: 0 }
  if (best < 13) return { jitter: missing, shimmer: missing }
  const start = frames[end - best + 1].time * RATE
  const signal = samples.subarray(Math.round(start), Math.round(start + best * HOP))
  const f0 = median(frames.slice(end - best + 1, end + 1).map(frame => frame.f0!))
  const period = RATE / f0
  const periods: number[] = []
  const peaks: number[] = []
  let previous = -1
  for (let i = 1; i < signal.length; i++) {
    if (signal[i - 1] > 0 || signal[i] <= 0) continue
    const crossing = (i - 1) - signal[i - 1] / (signal[i] - signal[i - 1])
    if (previous >= 0 && crossing - previous < period * 0.67) continue
    if (previous >= 0 && crossing - previous <= period * 1.33) {
      let amplitude = 0
      for (let j = Math.ceil(previous); j < i; j++) amplitude = Math.max(amplitude, Math.abs(signal[j]))
      periods.push(crossing - previous)
      peaks.push(amplitude)
    } else if (previous >= 0) {
      // Long gaps break the consecutive-cycle measurement.
      return { jitter: missing, shimmer: missing }
    }
    previous = crossing
  }
  if (periods.length < 12 || mean(peaks) <= 0) return { jitter: missing, shimmer: missing }
  const local = (values: number[]) => 100 * mean(values.slice(1).map((value, i) => Math.abs(value - values[i]))) / mean(values)
  return { jitter: { value: local(periods), support: best / frames.length }, shimmer: { value: local(peaks), support: best / frames.length } }
}

export function analyze(input: Float32Array, duration = 20, progress?: (fraction: number) => void): Analysis {
  const began = performance.now()
  const length = Math.min(input.length, Math.round(duration * RATE))
  if (length < RATE / 2 || !input.subarray(0, length).every(Number.isFinite)) throw new Error('0.5초 이상의 유효한 음성이 필요합니다.')
  const original = input.subarray(0, length)
  const dc = original.reduce((sum, sample) => sum + sample, 0) / length
  const centered = original.map(sample => sample - dc)
  const power = centered.reduce((sum, sample) => sum + sample ** 2, 0) / length
  const level = db(power)
  const windows = Array.from({ length: Math.floor((length - WINDOW) / HOP) + 1 }, (_, i) => {
    const frame = centered.subarray(i * HOP, i * HOP + WINDOW)
    return db(frame.reduce((sum, sample) => sum + sample ** 2, 0) / WINDOW)
  })
  const noiseFloor = percentile(windows, 0.1)
  const loud = percentile(windows, 0.9)
  const threshold = Math.max(-54, Math.min(noiseFloor + 8, loud - 14))
  const scale = Math.min(24, 0.18 / Math.max(0.001, Math.sqrt(power)))
  const samples = centered.map(sample => sample * scale)
  const frames: Frame[] = []
  const bands: number[][] = []
  const spectrum = new Float64Array(FFT_SIZE / 2)
  const segments: Analysis['segments'] = []
  let active = 0
  let voiced = 0
  for (const [i, intensity] of windows.entries()) {
    const time = i * HOP / RATE
    const frame = samples.subarray(i * HOP, i * HOP + WINDOW)
    const isActive = intensity > threshold
    if (isActive) {
      active++
      const last = segments.at(-1)
      if (last && time - last.end < 0.12) last.end = time + HOP / RATE
      else segments.push({ start: time, end: time + HOP / RATE })
    }
    const estimate = isActive ? pitch(frame) : null
    if (estimate) voiced++
    frames.push({ time, intensity, f0: estimate?.frequency ?? null, hnr: estimate?.hnr ?? null, formants: estimate && i % 2 === 0 ? lpcFormants(frame, estimate.frequency) : [] })
    const bins = powerSpectrum(frame)
    bins.forEach((value, j) => { spectrum[j] += value })
    // Keep at most about 500 display columns and 96 bands below 6 kHz.
    if (i % Math.ceil(windows.length / 500) === 0) {
      bands.push(Array.from({ length: 96 }, (_, j) => db(Math.max(...bins.subarray(j * 4, j * 4 + 4)))))
    }
    if (i % 35 === 0) progress?.(i / windows.length)
  }
  const f0 = reading(frames.flatMap(frame => frame.f0 ?? []), frames.length)
  const f = f0.value ?? 0
  const formants = Array.from({ length: 4 }, (_, j) => reading(frames.flatMap(frame => frame.formants[j] ?? []), Math.ceil(frames.length / 2)))
  const spectrumDb = Array.from(spectrum, power => db(power / windows.length))
  const harmonics = f ? Array.from({ length: Math.min(12, Math.floor(5800 / f)) }, (_, i) => {
    const frequency = f * (i + 1)
    const bin = Math.round(frequency * FFT_SIZE / RATE)
    return { frequency, level: Math.max(...spectrumDb.slice(Math.max(0, bin - 1), bin + 2)) }
  }) : []
  const tilt: Reading = { value: null, support: 0 }
  if (harmonics.length >= 4 && (f0.interval![1] - f0.interval![0]) / f < 0.2) {
    const xs = harmonics.map(h => Math.log2(h.frequency))
    const ys = harmonics.map(h => h.level)
    tilt.value = xs.reduce((sum, x, i) => sum + (x - mean(xs)) * (ys[i] - mean(ys)), 0)
      / xs.reduce((sum, x) => sum + (x - mean(xs)) ** 2, 0)
    tilt.support = f0.support
  }
  const clipping = original.reduce((sum, sample) => sum + Number(Math.abs(sample) >= 0.995), 0) / length
  const waveform: Analysis['waveform'] = Array.from({ length: 420 }, (_, i) => {
    const chunk = centered.subarray(Math.floor(i * length / 420), Math.floor((i + 1) * length / 420))
    let low = 0, high = 0
    for (const x of chunk) { low = Math.min(low, x); high = Math.max(high, x) }
    return [low, high]
  })
  const speech = active / frames.length
  const snr = speech > 0.98 || loud - noiseFloor < 8 ? null : loud - noiseFloor
  const warnings = [
    ...(length < duration * RATE * 0.95 ? ['입력이 선택한 분석 길이보다 짧습니다.'] : []),
    ...(clipping > 0.001 ? ['클리핑된 샘플이 0.1%를 넘습니다.'] : []),
    ...(speech < 0.2 ? ['유효 발화 구간이 부족합니다.'] : []),
    ...(voiced / frames.length < 0.15 ? ['유성 구간이 적어 F0와 포먼트 해석에 주의가 필요합니다.'] : []),
    ...(snr !== null && snr < 18 ? ['활동 구간과 배경의 레벨 차이가 작습니다.'] : []),
  ]
  progress?.(1)
  return {
    rate: RATE, duration: length / RATE, elapsed: performance.now() - began, speech, voiced: voiced / frames.length, clipping,
    noiseFloor, snr, activityRate: segments.length / (length / RATE), rms: level, warnings, f0, formants,
    hnr: reading(frames.flatMap(frame => frame.hnr ?? []), frames.length), ...perturbation(samples, frames),
    tilt, frames, bands, spectrum: spectrumDb, harmonics, waveform, segments,
  }
}

export function spectralDistance(a: number[], b: number[]) {
  const low = 5, high = Math.min(a.length, b.length, 384)
  const x = a.slice(low, high), y = b.slice(low, high)
  const offset = mean(x) - mean(y)
  return Math.sqrt(mean(x.map((value, i) => (value - y[i] - offset) ** 2)))
}
