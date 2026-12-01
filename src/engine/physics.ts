import { mean, powerSpectrum } from './analysis'

export const SOUND_SPEED = 343
const DENSITY = 1.2
export const oscillator = (mass: number, stiffness: number) => Math.sqrt(stiffness / mass) / (2 * Math.PI)
export const modes = (length: number, count = 4) => Array.from({ length: count }, (_, i) => (2 * i + 1) * SOUND_SPEED / (4 * length))
export function reflection(from: number, to: number) {
  const coefficient = (from - to) / (from + to)
  return { coefficient, transmission: 1 + coefficient, reflected: coefficient ** 2, transmitted: 1 - coefficient ** 2 }
}

export function simulate(length: number, cells: number, from: number, to = from, loss = 4, courant = 0.9, seconds = 0.24) {
  if (![length, cells, from, to, loss, courant, seconds].every(Number.isFinite) || length <= 0 || cells < 16 || cells > 160
    || !Number.isInteger(cells) || from <= 0 || to <= 0 || loss < 0 || courant <= 0.2 || courant > 1 || seconds <= 0 || seconds > 0.5) {
    throw new Error('격자 및 관 설정을 확인하세요.')
  }
  const start = performance.now()
  const dx = length / cells
  const dt = courant * dx / SOUND_SPEED
  const p = new Float64Array(cells)
  const u = new Float64Array(cells + 1)
  const areas = p.map((_, i) => i < cells / 2 ? from : to)
  const damping = Math.exp(-loss * dt)
  const du = dt / (DENSITY * dx)
  const dp = DENSITY * SOUND_SPEED ** 2 * dt / dx
  const steps = Math.ceil(seconds / dt)
  const trace = new Float32Array(steps)
  const snapshots: number[][] = []
  const probe = Math.floor(cells / 5)
  for (let n = 0; n < steps; n++) {
    // Velocity is staggered by half a cell. A half-cell to the pressure-release lip
    // keeps the closed/open boundary separation equal to the specified length.
    for (let i = 1; i < cells; i++) u[i] = (u[i] - du * (p[i] - p[i - 1])) * damping
    u[cells] = (u[cells] + 2 * du * p[cells - 1]) * damping
    for (let i = 0; i < cells; i++) {
      const rightArea = i === cells - 1 ? areas[i] : 2 * areas[i] * areas[i + 1] / (areas[i] + areas[i + 1])
      const leftArea = i === 0 ? areas[i] : 2 * areas[i] * areas[i - 1] / (areas[i] + areas[i - 1])
      p[i] = (p[i] - dp * (rightArea * u[i + 1] - leftArea * u[i]) / areas[i]) * damping
    }
    if (n < 16) p[0] += 0.1 * Math.exp(-((n - 6) ** 2) / 8)
    trace[n] = p[probe]
    if (n < Math.max(200, Math.round(0.008 / dt)) && n % Math.max(1, Math.floor(0.00002 / dt)) === 0) snapshots.push(Array.from(p))
  }
  if (!trace.every(Number.isFinite) || !p.every(Number.isFinite)) throw new Error('FDTD 해가 발산했습니다.')
  const size = 2 ** Math.ceil(Math.log2(steps))
  const bins = powerSpectrum(trace, size, false)
  const freqs = bins.map((_, i) => i / (dt * size))
  const spectrum = Array.from(bins.subarray(0, Math.ceil(4200 * dt * size)), power => 10 * Math.log10(Math.max(1e-14, power)))
  const predicted = modes(length)
  const measured = predicted.map(freq => {
    const lo = Math.max(1, Math.round(freq * 0.82 * dt * size))
    const hi = Math.min(bins.length - 2, Math.round(freq * 1.18 * dt * size))
    if (lo > hi) return null
    let peak = lo
    for (let i = lo + 1; i <= hi; i++) if (bins[i] > bins[peak]) peak = i
    if (bins[peak] < bins[peak - 1] || bins[peak] < bins[peak + 1]) return null
    const a = Math.log(bins[peak - 1]), b = Math.log(bins[peak]), c = Math.log(bins[peak + 1])
    return freqs[peak] + (a - c) / (2 * (a - 2 * b + c) * dt * size)
  })
  return { dx, dt, elapsed: performance.now() - start, predicted, measured, spectrum, binHz: freqs[1], snapshots, trace }
}

export function reflectionExperiment(length: number, cells: number, from: number, to: number) {
  const uniform = simulate(length, cells, from, from, 0, 0.8, 0.025)
  const stepped = simulate(length, cells, from, to, 0, 0.8, 0.025)
  const probe = (Math.floor(cells / 5) + 0.5) * uniform.dx
  const travel = (length - 2 * probe) / SOUND_SPEED / uniform.dt
  const sourceTime = 6 + probe / SOUND_SPEED / uniform.dt
  const width = Math.min(Math.floor(travel * 0.35), 15)
  let cross = 0, energy = 0
  for (let k = -width; k <= width; k++) {
    const i = Math.max(0, Math.round(sourceTime + k))
    const j = Math.round(i + travel)
    const incident = uniform.trace[i]
    cross += incident * (stepped.trace[j] - uniform.trace[j])
    energy += incident ** 2
  }
  return { ...reflection(from, to), numerical: cross / energy }
}

export function fitTube(target: number[]) {
  if (target.length < 2) throw new Error('역추정에는 공명 피크가 두 개 이상 필요합니다.')
  const ranked = Array.from({ length: 201 }, (_, index) => {
    const length = (9 + index * 0.085) / 100
    const frequencies = modes(length, target.length)
    const rmse = Math.sqrt(mean(target.map((f, i) => (f - frequencies[i]) ** 2)))
    return { length, frequencies, rmse }
  }).sort((a, b) => a.rmse - b.rmse)
  const best = ranked[0]
  const near = ranked.filter(candidate => candidate.rmse <= best.rmse + 45)
  return { ...best, interval: [Math.min(...near.map(x => x.length)), Math.max(...near.map(x => x.length))] as [number, number] }
}
