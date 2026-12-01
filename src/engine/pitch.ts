const PITCH_RATE = 8000
const MIN_F0 = 60
const MAX_F0 = 600
const MIN_LAG = Math.floor(PITCH_RATE / MAX_F0)
const MAX_LAG = Math.ceil(PITCH_RATE / MIN_F0)
const FILTER_RADIUS = 16
const cutoff = 1700 / (2 * PITCH_RATE)
const filter = Array.from({ length: 2 * FILTER_RADIUS + 1 }, (_, i) => {
  const offset = i - FILTER_RADIUS
  const sinc = offset === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * offset) / (Math.PI * offset)
  return sinc * (0.5 + 0.5 * Math.cos(Math.PI * offset / (FILTER_RADIUS + 1)))
})
const filterGain = filter.reduce((sum, value) => sum + value, 0)

// Input analysis is at 16 kHz. Low-pass before decimation to reduce the influence
// of high-frequency noise on the periodicity decision.
export function pitchSignal(input: Float32Array) {
  const output = new Float32Array(Math.ceil(input.length / 2))
  for (let i = 0; i < output.length; i++) {
    let sum = 0
    for (let k = 0; k < filter.length; k++) {
      sum += filter[k] * (input[2 * i + k - FILTER_RADIUS] ?? 0)
    }
    output[i] = sum / filterGain
  }
  return output
}

function correlation(sumA: number, sumB: number, energyA: number, energyB: number, cross: number, width: number) {
  const varianceA = Math.max(0, energyA - sumA ** 2 / width)
  const varianceB = Math.max(0, energyB - sumB ** 2 / width)
  const denom = Math.sqrt(varianceA * varianceB)
  return denom > 1e-12 ? (cross - sumA * sumB / width) / denom : 0
}

function originalCorrelation(frame: Float32Array, lag: number, width: number) {
  const at = Math.floor((frame.length - width - lag) / 2)
  let sumA = 0, sumB = 0, energyA = 0, energyB = 0, cross = 0
  for (let i = at; i < at + width; i++) {
    const a = frame[i], b = frame[i + lag]
    sumA += a
    sumB += b
    energyA += a * a
    energyB += b * b
    cross += a * b
  }
  return correlation(sumA, sumB, energyA, energyB, cross, width)
}

export function estimatePitch(frame: Float32Array, original: Float32Array) {
  const width = frame.length - MAX_LAG - 1
  const sums = new Float64Array(frame.length + 1)
  const squares = new Float64Array(frame.length + 1)
  for (let i = 0; i < frame.length; i++) {
    sums[i + 1] = sums[i] + frame[i]
    squares[i + 1] = squares[i] + frame[i] ** 2
  }
  const scores = new Float64Array(MAX_LAG + 2)
  for (let lag = MIN_LAG - 1; lag < scores.length; lag++) {
    // Center both comparison windows around the same frame midpoint for every lag.
    const a = Math.floor((frame.length - width - lag) / 2)
    const b = a + lag
    let cross = 0
    for (let k = 0; k < width; k++) cross += frame[a + k] * frame[b + k]
    scores[lag] = correlation(
      sums[a + width] - sums[a], sums[b + width] - sums[b],
      squares[a + width] - squares[a], squares[b + width] - squares[b], cross, width,
    )
  }
  const peaks: { lag: number; score: number }[] = []
  for (let lag = MIN_LAG; lag <= MAX_LAG; lag++) {
    const left = scores[lag - 1], middle = scores[lag], right = scores[lag + 1]
    if (middle <= left || middle < right) continue
    const offset = (left - right) / (2 * (left + right - 2 * middle))
    const period = lag + offset
    const frequency = PITCH_RATE / period
    if (frequency < MIN_F0 - 1 || frequency > MAX_F0 + 1) continue
    peaks.push({ lag: period, score: Math.min(1, middle - 0.25 * (left - right) * offset) })
  }
  const best = Math.max(0, ...peaks.map(peak => peak.score))
  if (best < 0.72) return null
  // A multiple of the true period can have a slightly higher correlation in noise.
  // Prefer the shortest period with nearly the same support as the strongest peak.
  const accepted = peaks.find(peak => peak.score >= Math.max(0.72, best - 0.04))!
  // Estimate HNR before low-pass filtering. Interpolate the correlation itself
  // because interpolating the waveform would also smooth the broadband noise.
  const lag = Math.round(2 * accepted.lag)
  const offset = 2 * accepted.lag - lag
  const left = originalCorrelation(original, lag - 1, 2 * width)
  const center = originalCorrelation(original, lag, 2 * width)
  const right = originalCorrelation(original, lag + 1, 2 * width)
  const raw = center + 0.5 * offset * (right - left + offset * (left + right - 2 * center))
  const coherent = Math.max(0.001, Math.min(0.99997, raw))
  return { frequency: PITCH_RATE / accepted.lag, hnr: 10 * Math.log10(coherent / (1 - coherent)) }
}
