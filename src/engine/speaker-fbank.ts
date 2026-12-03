import { RATE } from './analysis'
import { transform } from './fft'

export const SPEAKER_MEL_BANDS = 80
const WINDOW = 400
const HOP = 160
const FFT_SIZE = 512
const PREEMPHASIS = 0.97
const POVEY = Float64Array.from({ length: WINDOW }, (_, i) => (0.5 - 0.5 * Math.cos(2 * Math.PI * i / (WINDOW - 1))) ** 0.85)
const mel = (hz: number) => 1127 * Math.log1p(hz / 700)
const lowMel = mel(20)
const melStep = (mel(RATE / 2) - lowMel) / (SPEAKER_MEL_BANDS + 1)
const melWeights = Array.from({ length: SPEAKER_MEL_BANDS }, (_, band) => {
  const center = lowMel + (band + 1) * melStep
  return Array.from({ length: FFT_SIZE / 2 }, (_, bin) => ({ bin, weight: 1 - Math.abs(mel(bin * RATE / FFT_SIZE) - center) / melStep }))
    .filter(({ weight }) => weight > 0)
})

// CAM++ expects Kaldi log filterbanks with utterance-level mean subtraction.
export function speakerFilterbank(signal: Float32Array) {
  const frames = Math.max(0, 1 + Math.floor((signal.length - WINDOW) / HOP))
  const features = new Float32Array(frames * SPEAKER_MEL_BANDS)
  const real = new Float64Array(FFT_SIZE)
  const imag = new Float64Array(FFT_SIZE)
  const power = new Float64Array(FFT_SIZE / 2)
  const means = new Float64Array(SPEAKER_MEL_BANDS)
  for (let frame = 0; frame < frames; frame++) {
    const start = frame * HOP
    let mean = 0
    for (let n = 0; n < WINDOW; n++) mean += signal[start + n] / WINDOW
    let prior = signal[start] - mean
    for (let n = 0; n < WINDOW; n++) {
      const sample = signal[start + n] - mean
      real[n] = (sample - PREEMPHASIS * prior) * POVEY[n]
      prior = sample
    }
    real.fill(0, WINDOW)
    imag.fill(0)
    transform(real, imag)
    for (let bin = 0; bin < power.length; bin++) power[bin] = real[bin] ** 2 + imag[bin] ** 2
    for (const [band, weights] of melWeights.entries()) {
      const energy = weights.reduce((sum, { bin, weight }) => sum + power[bin] * weight, 0)
      const index = frame * SPEAKER_MEL_BANDS + band
      features[index] = Math.log(Math.max(1.1920928955078125e-7, energy))
      means[band] += features[index] / frames
    }
  }
  for (let i = 0; i < features.length; i++) features[i] -= means[i % SPEAKER_MEL_BANDS]
  return { features, frames }
}

// Broad changes over 40 ms track speech events while reducing sensitivity to the average timbre.
export function speechMotion(features: Float32Array) {
  const frames = features.length / SPEAKER_MEL_BANDS
  const bands = 7
  const motion = new Float32Array(Math.max(0, frames - 4) * bands)
  for (let frame = 0; frame + 4 < frames; frame++) {
    const first = frame * SPEAKER_MEL_BANDS
    const last = first + 4 * SPEAKER_MEL_BANDS
    for (let band = 0; band < bands; band++) {
      const low = 10 * (band + 1)
      let delta = 0
      for (let bin = low; bin < low + 10; bin++) delta += features[last + bin] - features[first + bin]
      motion[frame * bands + band] = delta
    }
  }
  return motion
}
