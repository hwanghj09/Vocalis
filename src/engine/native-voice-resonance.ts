import { analyze } from './analysis'
import { resample } from './audio'
import { preserveBriefUnvoicedSounds, shiftVoicedPitch, voicedRegions } from './pitch-shift'

function restoreDuration(input: Float32Array, length: number, rate: number) {
  const output = new Float32Array(length)
  const hop = Math.round(rate * 0.018)
  const search = Math.round(rate * 0.007)
  const fade = Float32Array.from({ length: hop }, (_, i) => 0.5 - 0.5 * Math.cos(Math.PI * i / hop))
  output.set(input.subarray(0, Math.min(length, 2 * hop)))
  for (let at = hop; at < length; at += hop) {
    const expected = Math.round(at * input.length / length)
    const overlap = Math.min(hop, length - at)
    let best = Math.min(expected, input.length - 1), highest = -Infinity
    for (let from = Math.max(0, expected - search); from < Math.min(input.length, expected + search + 1); from += 3) {
      let dot = 0, power = 0, past = 0
      for (let i = 0; i < overlap; i += 3) {
        const a = output[at + i], b = input[from + i] ?? 0
        dot += a * b
        power += b * b
        past += a * a
      }
      const score = dot / Math.sqrt(power * past + 1e-14) - 0.02 * Math.abs(from - expected) / search
      if (score > highest) { best = from; highest = score }
    }
    for (let i = 0; i < overlap; i++) output[at + i] += fade[i] * ((input[best + i] ?? 0) - output[at + i])
    for (let i = hop; i < Math.min(2 * hop, length - at); i++) output[at + i] = input[best + i] ?? 0
  }
  return output
}

export function* nativeResonanceCandidates(input: Float32Array, rate: number) {
  const { frames } = analyze(resample(input, rate), input.length / rate)
  const regions = voicedRegions(frames, input.length, rate)
  if (!regions.length) return

  for (const ratio of [0.95, 1.05]) {
    // Resampling moves the pitch and the resonances together. Match the original
    // timing with waveform overlap, then test a second pitch setting independently.
    const warped = restoreDuration(resample(input, rate * ratio, rate), input.length, rate)
    const shiftedFrames = frames.map(frame => frame.f0 === null ? frame : { ...frame, f0: frame.f0 * ratio })
    for (const voiced of [warped, shiftVoicedPitch(warped, shiftedFrames, regions, ratio, rate, true)]) {
      const rendered = new Float32Array(input)
      const fade = Math.round(rate * 0.012)
      for (const { start, end } of regions) {
        for (let i = start; i < end; i++) {
          const mix = Math.min(1, (i - start) / fade, (end - 1 - i) / fade)
          rendered[i] += mix * (voiced[i] - input[i])
        }
      }
      yield preserveBriefUnvoicedSounds(input, rendered, frames, regions, rate)
    }
  }
}
