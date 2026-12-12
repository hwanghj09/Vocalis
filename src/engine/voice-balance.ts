import { median, percentile, RATE } from './analysis'
import { resample } from './audio'
import { transform } from './fft'
import { clamp } from './spectral-envelope'

const FFT_SIZE = 1024
const HALF = FFT_SIZE / 2
const HOP = 256
const BAND_COUNT = 24
const BANDS = Array.from({ length: BAND_COUNT }, (_, i) => 180 * (7300 / 180) ** (i / (BAND_COUNT - 1)))
const HANN = Float64Array.from({ length: FFT_SIZE }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / FFT_SIZE))
const BAND_WEIGHTS = BANDS.map(hz => {
  const width = Math.max(105, 0.19 * hz)
  const weights = Array.from({ length: HALF + 1 }, (_, bin) => Math.exp(-(((bin * RATE / FFT_SIZE - hz) / width) ** 2)))
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  return weights.flatMap((weight, bin) => weight > 0.0001 ? [{ bin, weight: weight / total }] : [])
})
const SMOOTH = Array.from({ length: 7 }, (_, i) => Math.exp(-0.5 * ((i - 3) / 1.15) ** 2))
const SMOOTH_WEIGHT = SMOOTH.reduce((sum, weight) => sum + weight, 0)

export function voiceBalance(signal: Float32Array, rate: number) {
  const input = rate === RATE ? signal : resample(signal, rate)
  const real = new Float64Array(FFT_SIZE)
  const imag = new Float64Array(FFT_SIZE)
  const power = new Float64Array(HALF + 1)
  const spectra: { level: number; voiced: boolean; bands: number[] }[] = []
  const hop = HOP * Math.max(1, Math.ceil(input.length / (600 * HOP)))
  for (let start = 0; start + FFT_SIZE <= input.length; start += hop) {
    for (let i = 0; i < FFT_SIZE; i++) real[i] = input[start + i] * HANN[i]
    imag.fill(0)
    transform(real, imag)
    let level = 0, low = 0
    for (let bin = 0; bin <= HALF; bin++) {
      power[bin] = real[bin] ** 2 + imag[bin] ** 2
      level += power[bin]
      if (bin >= 4 && bin <= 89) low += power[bin]
    }
    if (level <= 1e-8) continue
    const bands = BAND_WEIGHTS.map(weights => 10 * Math.log10(Math.max(1e-13,
      weights.reduce((sum, { bin, weight }) => sum + power[bin] * weight, 0) / level)))
    spectra.push({ level, voiced: low > 0.68 * level, bands })
  }
  if (spectra.length < 8) return undefined
  const threshold = 0.05 * percentile(spectra.map(frame => frame.level), 0.82)
  const voiced = spectra.filter(frame => frame.voiced && frame.level > threshold)
  if (voiced.length < 8) return undefined
  const typical = BANDS.map((_, band) => median(voiced.map(frame => frame.bands[band])))
  return typical.map((_, band) => SMOOTH.reduce((sum, weight, i) =>
    sum + weight * typical[clamp(band + i - 3, 0, BAND_COUNT - 1)], 0) / SMOOTH_WEIGHT)
}

export function matchVoiceBalance(input: Float32Array<ArrayBuffer>, rate: number, reference?: number[], strength = 0.8) {
  if (!Array.isArray(reference) || reference.length !== BAND_COUNT || !reference.every(Number.isFinite)) return input
  const measured = voiceBalance(input, rate)
  if (!measured) return input
  const difference = reference.map((value, band) => value - measured[band])
  const center = median(difference)
  const gains = [1, ...difference.map((db, band) => {
    const correction = clamp(db - center, -7, 7)
    // Tame excess upper-mid resonance only where the reference's voiced
    // spectrum is quieter. Taper both edges to avoid a narrow notch.
    const hz = BANDS[band]
    const presence = clamp((hz - 1500) / 900, 0, 1) * clamp((6000 - hz) / 1800, 0, 1)
    const excess = Math.max(0, -correction - 2)
    return 10 ** ((strength * correction - Math.min(0.2, strength) * presence * excess) / 20)
  }), 1]
  const frequencies = [0, ...BANDS, RATE / 2]
  const real = new Float64Array(FFT_SIZE)
  const imag = new Float64Array(FFT_SIZE)
  let band = 0
  for (let bin = 0; bin <= HALF; bin++) {
    const hz = bin * rate / FFT_SIZE
    while (band + 1 < frequencies.length - 1 && hz > frequencies[band + 1]) band++
    const mix = clamp((hz - frequencies[band]) / (frequencies[band + 1] - frequencies[band]), 0, 1)
    real[bin] = real[(FFT_SIZE - bin) % FFT_SIZE] = gains[band] + mix * (gains[band + 1] - gains[band])
  }
  transform(real, imag, true)
  const radius = 128
  const kernel = Float64Array.from({ length: radius + 1 }, (_, lag) => real[lag] * (0.54 + 0.46 * Math.cos(Math.PI * lag / radius)))
  // A symmetric filter preserves the timing of consonants and stops.
  const output = new Float32Array(input.length)
  let originalPower = 0, shapedPower = 0
  for (let i = 0; i < input.length; i++) {
    let value = input[i] * kernel[0]
    for (let lag = 1; lag <= radius; lag++) value += kernel[lag] * ((input[i - lag] ?? 0) + (input[i + lag] ?? 0))
    output[i] = value
    originalPower += input[i] ** 2
    shapedPower += value ** 2
  }
  const level = Math.sqrt(originalPower / Math.max(1e-12, shapedPower))
  return output.map(value => value * level)
}
