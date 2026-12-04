import { RATE, type Frame } from './analysis'

const HOP_SECONDS = 0.02
export type VoicedRegion = { start: number; end: number; firstFrame: number; lastFrame: number }

export function voicedRegions(frames: Frame[], length: number, rate = RATE) {
  const regions: VoicedRegion[] = []
  let start = -1
  for (let i = 0; i <= frames.length; i++) {
    const current = frames[i]
    const valid = current?.f0 != null && (current.hnr ?? 0) >= 2
    const before = frames[i - 1]?.f0
    const continuous = valid && before != null && Math.abs(Math.log2(current.f0! / before)) <= 0.43
    if (start >= 0 && !continuous) {
      if (i - start >= 3) regions.push({
        start: Math.max(0, Math.round((frames[start].time - HOP_SECONDS / 2) * rate)),
        end: Math.min(length, Math.round((frames[i - 1].time + HOP_SECONDS / 2) * rate)),
        firstFrame: start, lastFrame: i - 1,
      })
      start = -1
    }
    if (start < 0 && valid) start = i
  }
  return regions
}

function periodAt(frames: Frame[], region: VoicedRegion, index: number, rate: number) {
  const offset = (index / rate - frames[region.firstFrame].time) / HOP_SECONDS
  const exact = Math.max(region.firstFrame, Math.min(region.lastFrame, region.firstFrame + offset))
  const left = Math.floor(exact)
  const a = frames[left].f0!
  const b = frames[Math.min(region.lastFrame, left + 1)].f0!
  return rate / (a + (b - a) * (exact - left))
}

function matchingEpoch(input: Float32Array, anchor: number, period: number, end: number) {
  const expected = Math.round(anchor + period)
  const tolerance = Math.round(Math.min(24, period * 0.17))
  const span = Math.round(period * 0.28)
  let best = -1
  let selected = expected
  for (let i = Math.max(anchor + 1, expected - tolerance); i <= Math.min(end - span, expected + tolerance); i++) {
    let cross = 0, firstPower = 0, secondPower = 0
    for (let j = -span; j < span; j += 2) {
      const a = input[anchor + j], b = input[i + j]
      cross += a * b
      firstPower += a * a
      secondPower += b * b
    }
    const match = cross / Math.sqrt(firstPower * secondPower + 1e-20) - 0.055 * Math.abs(i - expected) / Math.max(1, tolerance)
    if (match > best) { best = match; selected = i }
  }
  return selected
}

function epochs(input: Float32Array, frames: Frame[], region: VoicedRegion, rate: number) {
  const period = Math.round(periodAt(frames, region, region.start, rate))
  let anchor = region.start + period
  for (let i = anchor; i < Math.min(region.end, region.start + 2 * period); i++) {
    if (Math.abs(input[i]) > Math.abs(input[anchor])) anchor = i
  }
  const marks = [anchor]
  while (anchor < region.end) {
    const next = matchingEpoch(input, anchor, periodAt(frames, region, anchor, rate), region.end)
    if (next >= region.end) break
    marks.push(next)
    anchor = next
  }
  return marks
}

export function shiftVoicedPitch(input: Float32Array, frames: Frame[], regions: VoicedRegion[],
  ratio: number | ((frequency: number, time: number, region: VoicedRegion) => number), rate = RATE, usePulseSpacing = false) {
  const output = new Float32Array(input)
  if (typeof ratio === 'number' && Math.abs(ratio - 1) < 0.005) return output

  const fade = Math.round(rate * 0.012)
  for (const region of regions) {
    const marks = epochs(input, frames, region, rate)
    if (marks.length < 2) continue
    const sum = new Float64Array(region.end - region.start)
    const weight = new Float64Array(sum.length)
    let mark = 0
    // Follow the input timeline while moving the pulse spacing. Reuse or skip
    // grains at the same time in the phrase to preserve its duration.
    for (let position = marks[0]; position < region.end;) {
      while (mark + 1 < marks.length && Math.abs(marks[mark + 1] - position) < Math.abs(marks[mark] - position)) mark++
      const source = marks[mark]
      const at = Math.round(position)
      const width = Math.round(periodAt(frames, region, source, rate) * (usePulseSpacing ? 1.25 : 1.12))
      for (let delta = -width + 1; delta < width; delta++) {
        const i = at + delta - region.start
        const j = source + delta
        if (i < 0 || i >= sum.length || j < region.start || j >= region.end) continue
        const window = 0.5 + 0.5 * Math.cos(Math.PI * delta / width)
        sum[i] += input[j] * window
        weight[i] += window
      }
      let period = periodAt(frames, region, position, rate)
      if (usePulseSpacing) {
        const left = Math.max(0, mark - 1), right = Math.min(marks.length - 1, mark + 1)
        const measured = (marks[right] - marks[left]) / (right - left)
        // Blend in the spacing of the actual pulses, bounded by the frame's pitch estimate.
        period += 0.55 * (Math.max(0.85 * period, Math.min(1.15 * period, measured)) - period)
      }
      const localRatio = typeof ratio === 'number' ? ratio : ratio(rate / period, position / rate, region)
      position += Math.max(rate / 600, Math.min(rate / 60, period / localRatio))
    }
    for (let i = 0; i < sum.length; i++) {
      if (weight[i] < 1e-6) continue
      const blend = Math.min(1, i / fade, (sum.length - 1 - i) / fade, weight[i] * 4)
      const at = region.start + i
      output[at] = (1 - blend) * input[at] + blend * sum[i] / weight[i]
    }
  }
  return output
}

export function preserveBriefUnvoicedSounds(input: Float32Array, processed: Float32Array<ArrayBuffer>, frames: Frame[], regions: VoicedRegion[], rate = RATE) {
  const step = Math.round(rate * 0.005)
  for (const region of regions) {
    // A 40 ms pitch frame can straddle a stop or fricative. Test shorter
    // fragments against adjacent cycles before applying the voiced changes.
    const supported = (center: number) => {
      const period = Math.round(periodAt(frames, region, center, rate))
      const local = cycleCorrelation(input, center, period, step, region.start, region.end)
      return Math.max(0, Math.min(1, (local - 0.28) / 0.40))
    }
    let previous = 0
    for (let start = region.start; start < region.end; start += step) {
      const end = Math.min(start + step, region.end)
      const next = supported(end)
      for (let i = start; i < end; i++) {
        const weight = previous + (next - previous) * (i - start) / (end - start)
        processed[i] = input[i] * (1 - weight) + processed[i] * weight
      }
      previous = next
    }
  }
  return processed
}

export function cycleCorrelation(input: Float32Array, center: number, period: number, radius: number, start = 0, end = input.length) {
  let power = 0, earlierPower = 0, laterPower = 0, backward = 0, forward = 0
  for (let i = Math.max(start + period, center - radius); i < Math.min(end - period, center + radius); i++) {
    const value = input[i], earlier = input[i - period], later = input[i + period]
    power += value ** 2
    earlierPower += earlier ** 2
    laterPower += later ** 2
    backward += value * earlier
    forward += value * later
  }
  return Math.max(backward / Math.sqrt(power * earlierPower + 1e-14), forward / Math.sqrt(power * laterPower + 1e-14))
}
