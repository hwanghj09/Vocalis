import { percentile, RATE } from './analysis'
import { transform } from './fft'
import { alignedCycle, cubic } from './formants'
import { estimatePitch, pitchSignal } from './pitch'

const SIZE = 1024
const HOP = SIZE / 4
const HALF = SIZE / 2
const ACTIVE_SNR = 25 // assumed speech-to-noise power ratio for speech-presence estimation
const WINDOW = Float64Array.from({ length: SIZE }, (_, i) => Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 0.5) / SIZE)))

export function reduceSteadyNoise(input: Float32Array<ArrayBuffer>, progress?: (fraction: number) => void) {
  const levels: { start: number; power: number }[] = []
  for (let start = 0; start + SIZE <= input.length; start += HOP) {
    let energy = 0
    for (let i = start; i < start + SIZE; i++) energy += input[i] ** 2
    levels.push({ start, power: energy / SIZE })
  }
  const powers = levels.map(level => level.power)
  const speech = percentile(powers, 0.9)
  const quiet = Math.min(speech * 0.4, percentile(powers, 0.24) * 1.3)
  const pauses = levels.filter(level => level.power <= quiet)
  const hasPauses = pauses.length >= 5
  const pausePowers = pauses.map(pause => pause.power)
  const pauseFloor = hasPauses ? percentile(pausePowers, 0.5) : 0
  if (hasPauses && percentile(pausePowers, 0.8) <= Math.max(1e-9, speech * 0.0003)) return input
  const changingNoise = hasPauses && percentile(pausePowers, 0.9) > 2.5 * percentile(pausePowers, 0.1)

  const real = new Float64Array(SIZE), imag = new Float64Array(SIZE)
  const spectrumAt = (start: number, shift?: number) => {
    for (let i = 0; i < SIZE; i++) {
      const sample = input[start + i] ?? 0
      real[i] = (shift === undefined ? sample : (sample - cubic(input, start + i + shift)) * Math.SQRT1_2) * WINDOW[i]
    }
    imag.fill(0)
    transform(real, imag)
  }
  const noise = new Float64Array(HALF + 1)
  const candidates = hasPauses ? pauses : levels
  const profiles = Math.min(96, candidates.length)
  let used = 0
  for (let i = 0; i < profiles; i++) {
    const { start } = candidates[Math.floor(i * candidates.length / profiles)]
    let shift: number | undefined
    if (!hasPauses) {
      // A reliably repeated pitch cycle lets us measure the incoherent background in a held vowel.
      const frame = input.subarray(start + 192, start + 832)
      const pitch = estimatePitch(pitchSignal(frame), frame)
      if (!pitch || pitch.hnr < 5) continue
      const aligned = alignedCycle(input, start, SIZE, RATE / pitch.frequency)
      if (aligned === null) continue
      shift = aligned
    }
    spectrumAt(start, shift)
    for (let k = 0; k <= HALF; k++) noise[k] += real[k] ** 2 + imag[k] ** 2
    used++
  }
  if (used < Math.max(5, profiles * 0.6)) return undefined
  for (let k = 0; k <= HALF; k++) noise[k] /= used
  const noisePower = 4 * noise.reduce((sum, power) => sum + power, 0) / SIZE ** 2
  if (noisePower <= Math.max(1e-9, speech * (hasPauses ? 0.0003 : 0.006))) return input

  const output = new Float32Array(input.length)
  const smoothedPower = new Float64Array(HALF + 1)
  const background = noise.slice()
  for (let start = HOP - SIZE; start < input.length; start += HOP) {
    spectrumAt(start)
    const framePower = levels[start / HOP]?.power
    const pauseConfidence = pauseFloor > 0 && framePower !== undefined
      ? Math.max(0, Math.min(1, 3 - 2 * framePower / pauseFloor)) : 0
    for (let k = 0; k <= HALF; k++) {
      const power = real[k] ** 2 + imag[k] ** 2
      const floor = Math.max(1e-12, background[k])
      const posterior = power / floor
      if (changingNoise) {
        // Update the noise floor chiefly in bins with low speech-presence probability.
        const oddsOfNoise = (1 + ACTIVE_SNR) * Math.exp(-posterior * ACTIVE_SNR / (1 + ACTIVE_SNR))
        const change = 0.04 * oddsOfNoise / (1 + oddsOfNoise) * (power - floor)
        background[k] = Math.max(noise[k] * 0.5, Math.min(noise[k] * 4, floor + change))
      }
      smoothedPower[k] = 0.35 * smoothedPower[k] + 0.65 * power
      // Preserve short releases whose power rises faster than the running estimate.
      // Near the measured noise floor, retain the existing suppression.
      const onset = Math.min(1, Math.max(0, (posterior - 3) / 5))
      const estimate = smoothedPower[k] + onset * Math.max(0, power - smoothedPower[k])
      const gain = Math.max(0.08, 1 - 1.45 * floor / (estimate + 1e-12)) * (1 - 0.2 * pauseConfidence)
      real[k] *= gain
      imag[k] *= gain
      if (k && k < HALF) {
        real[SIZE - k] = real[k]
        imag[SIZE - k] = -imag[k]
      }
    }
    transform(real, imag, true)
    // Four overlapping square-root Hann windows sum to two after synthesis.
    for (let i = Math.max(0, -start); i < Math.min(SIZE, output.length - start); i++) output[start + i] += 0.5 * real[i] * WINDOW[i]
    if (start >= 0 && start % (HOP * 40) === 0) progress?.(start / input.length)
  }
  progress?.(1)
  return output
}
