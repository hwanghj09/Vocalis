const ORDER = 20
const TWO_PI = 2 * Math.PI

// Burg's forward/backward prediction avoids the artificial zero-padded samples
// introduced by autocorrelation LPC at the edges of a short analysis window.
function burg(frame: Float64Array) {
  const forward = frame.slice(1)
  const backward = frame.slice(0, -1)
  const coefficients = new Float64Array(ORDER + 1)
  coefficients[0] = 1

  for (let order = 1; order <= ORDER; order++) {
    const size = frame.length - order
    let cross = 0, power = 0
    for (let i = 0; i < size; i++) {
      cross += forward[i] * backward[i]
      power += forward[i] ** 2 + backward[i] ** 2
    }
    if (power <= 1e-16) return null
    const reflection = Math.max(-0.9999, Math.min(0.9999, -2 * cross / power))
    const previous = coefficients.slice(0, order)
    for (let i = 1; i < order; i++) coefficients[i] = previous[i] + reflection * previous[order - i]
    coefficients[order] = reflection

    for (let i = 0; i < size; i++) {
      const f = forward[i], b = backward[i]
      backward[i] = b + reflection * f
      if (i > 0) forward[i - 1] = f + reflection * b
    }
  }
  return coefficients
}

// Durand–Kerner iterations on the prediction polynomial. Reject an
// unconverged fit so that numerical noise is never reported as a resonance.
function roots(polynomial: Float64Array) {
  const n = polynomial.length - 1
  const real = new Float64Array(n)
  const imag = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const angle = TWO_PI * i / n + 0.4
    real[i] = 0.9 * Math.cos(angle)
    imag[i] = 0.9 * Math.sin(angle)
  }
  for (let iteration = 0; iteration < 96; iteration++) {
    let step = 0
    for (let i = 0; i < n; i++) {
      const a = real[i], b = imag[i]
      let pr = polynomial[0], pi = 0
      let dr = 1, di = 0
      for (let j = 1; j <= n; j++) {
        const next = pr * a - pi * b + polynomial[j]
        pi = pr * b + pi * a
        pr = next
      }
      for (let j = 0; j < n; j++) {
        if (i === j) continue
        const x = a - real[j], y = b - imag[j]
        const next = dr * x - di * y
        di = dr * y + di * x
        dr = next
      }
      const denominator = dr * dr + di * di
      if (denominator <= 1e-100 || !Number.isFinite(denominator)) return null
      const deltaR = (pr * dr + pi * di) / denominator
      const deltaI = (pi * dr - pr * di) / denominator
      real[i] -= deltaR
      imag[i] -= deltaI
      step = Math.max(step, Math.abs(deltaR) + Math.abs(deltaI))
    }
    if (step < 1e-8) return { real, imag }
    if (!Number.isFinite(step)) return null
  }
  return null
}

export function cubic(samples: Float32Array, position: number) {
  const i = Math.floor(position)
  const t = position - i
  const a = samples[i - 1], b = samples[i], c = samples[i + 1], d = samples[i + 2]
  return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
}

export function alignedCycle(samples: Float32Array, start: number, width: number, expected: number) {
  const center = Math.round(expected)
  const radius = 3
  if (start + center - radius < 2 || start + center + radius + width + 2 > samples.length) return null
  const scores = new Float64Array(2 * radius + 1)
  for (let k = 0; k < scores.length; k++) {
    const delay = center - radius + k
    let aa = 0, bb = 0, ab = 0
    for (let i = start; i < start + width; i++) {
      const a = samples[i], b = samples[i + delay]
      aa += a * a; bb += b * b; ab += a * b
    }
    if (bb > aa * 0.4 && bb < aa * 2.5) scores[k] = ab / Math.sqrt(aa * bb)
  }
  const best = scores.indexOf(Math.max(...scores))
  if (scores[best] < 0.78 || best === 0 || best === scores.length - 1) return null
  const left = scores[best - 1], right = scores[best + 1], peak = scores[best]
  const curvature = 2 * (left + right - 2 * peak)
  return center - radius + best + (curvature ? (left - right) / curvature : 0)
}

export function hasHarmonicStructure(spectrum: Float64Array, binHz: number, f0: number) {
  const floor = Math.max(...spectrum) * 10 ** (-36 / 10)
  let harmonics = 0
  for (let frequency = f0; frequency <= 4800; frequency += f0) {
    const bin = Math.round(frequency / binHz)
    if (Math.max(spectrum[bin - 1], spectrum[bin], spectrum[bin + 1]) > floor && ++harmonics >= 3) return true
  }
  return false
}

function resonantPoles(frame: Float64Array, center: number, rate: number, preEmphasis: number) {
  const tapered = frame.map((sample, i) => {
    const value = (sample - center) - preEmphasis * ((frame[i - 1] ?? sample) - center)
    return value * (0.54 - 0.46 * Math.cos(TWO_PI * i / (frame.length - 1)))
  })
  const polynomial = burg(tapered)
  const poles = polynomial && roots(polynomial)
  if (!poles) return []
  const resonances = []
  for (let i = 0; i < poles.imag.length; i++) {
    const a = poles.real[i], b = poles.imag[i]
    if (b <= 0) continue
    const frequency = Math.atan2(b, a) * rate / TWO_PI
    const bandwidth = -Math.log(Math.hypot(a, b)) * rate / Math.PI
    if (frequency >= 160 && frequency <= 5000 && bandwidth >= 15 && bandwidth <= 400 + 0.13 * frequency) {
      resonances.push({ frequency, bandwidth })
    }
  }
  resonances.sort((a, b) => a.frequency - b.frequency)
  const resolved: typeof resonances = []
  for (const pole of resonances) {
    const prior = resolved.at(-1)
    if (!prior || pole.frequency - prior.frequency >= 140) resolved.push(pole)
    else if (pole.bandwidth < prior.bandwidth) resolved[resolved.length - 1] = pole
  }
  return resolved.slice(0, 4).map(pole => pole.frequency)
}

export function estimateFormants(samples: Float32Array, start: number, width: number, rate: number, f0: number, stable: boolean, averageMore = false) {
  const period = rate / f0
  const canAverage = stable && start >= period + 2 && start + width + period + 2 <= samples.length
  const frame = new Float64Array(width)
  const shifts: number[] = []
  if (canAverage) {
    if (!averageMore) shifts.push(-period, period)
    else for (const cycle of [-4, -3, -2, -1, 1, 2, 3, 4]) {
      const shift = alignedCycle(samples, start, width, cycle * period)
      if (shift !== null) shifts.push(shift)
    }
  }
  let sum = 0
  for (let i = 0; i < width; i++) {
    const j = start + i
    const sample = samples[j]
    // Align adjacent cycles when the local F0 is stable. The fractional delay
    // preserves higher harmonics while uncorrelated noise is reduced.
    let total = sample
    for (const shift of shifts) total += cubic(samples, j + shift)
    frame[i] = total / (1 + shifts.length)
    sum += frame[i]
  }
  const center = sum / width
  let frequencies = resonantPoles(frame, center, rate, 0)
  if (frequencies[0] <= 2.4 * f0) {
    // A low pole can capture the glottal source rather than a tract resonance.
    // Check the fit after pre-emphasis only in that band, where source tilt matters most.
    const emphasized = resonantPoles(frame, center, rate, Math.exp(-TWO_PI * 250 / rate))
    const sourcePole = emphasized[0] - frequencies[0] > Math.max(60, frequencies[0] * 0.16)
    const crowdedLowPoles = frequencies[2] < 1300 && emphasized[2] >= 1300
    if (emphasized.length >= 2 && emphasized[0] <= 1350 && (sourcePole || crowdedLowPoles)) frequencies = emphasized
  }
  return frequencies[0] > 1350 ? [] : frequencies
}
