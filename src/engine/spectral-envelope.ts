import { transform } from './fft'

export type SoundRegion = { start: number; end: number }
export const envelopeFftSize = (rate: number) => rate <= 24000 ? 1024 : 2048
export const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, value))

export function shapeVoicedSpectrum(
  input: Float32Array, rate: number, regions: SoundRegion[],
  gainsAt: (center: number, region: number) => Float64Array | undefined,
  progress?: (fraction: number) => void,
): Float32Array<ArrayBuffer> {
  if (!regions.length) return new Float32Array(input)
  const size = envelopeFftSize(rate), half = size / 2, hop = size / 4
  const window = Float64Array.from({ length: size }, (_, i) => Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 0.5) / size)))
  const accum = new Float64Array(input.length)
  const real = new Float64Array(size), imag = new Float64Array(size)
  let region = 0
  for (let start = hop - size; start < input.length; start += hop) {
    const center = start + half
    while (region < regions.length && center >= regions[region].end) region++
    const gains = region < regions.length && center >= regions[region].start ? gainsAt(center, region) : undefined
    let level = 1
    if (gains) {
      for (let i = 0; i < size; i++) real[i] = (input[start + i] ?? 0) * window[i]
      imag.fill(0)
      transform(real, imag)
      let before = 0, after = 0
      for (let i = 0; i < size; i++) {
        const gain = gains[Math.min(i, size - i)]
        const energy = real[i] ** 2 + imag[i] ** 2
        before += energy
        after += energy * gain ** 2
        real[i] *= gain
        imag[i] *= gain
      }
      level = clamp(Math.sqrt((before + 1e-14) / (after + 1e-14)), 0.55, 1.8)
      transform(real, imag, true)
    }
    for (let i = Math.max(0, -start); i < Math.min(size, input.length - start); i++) {
      const sample = gains ? real[i] * level : input[start + i] * window[i]
      // Four overlapping square-root Hann windows sum to two after synthesis.
      accum[start + i] += 0.5 * sample * window[i]
    }
    if ((start + size) % (hop * 32) === 0) progress?.(clamp(center / input.length, 0, 1))
  }
  const output = new Float32Array(input)
  const maxFade = Math.round(rate * 0.018)
  for (const { start, end } of regions) {
    const fade = Math.min(maxFade, (end - start) / 3)
    for (let i = start; i < end; i++) {
      const blend = Math.min(1, (i - start) / fade, (end - 1 - i) / fade)
      output[i] += (accum[i] - input[i]) * blend
    }
  }
  progress?.(1)
  return output
}
