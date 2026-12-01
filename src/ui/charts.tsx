import { useEffect, useRef } from 'react'
import type { Analysis } from '../engine/analysis'

const GRID = '#262631'
const TEXT = '#77788c'
const PALETTE = [[16, 13, 22], [38, 25, 69], [77, 53, 140], [128, 98, 217], [226, 116, 140], [255, 175, 102], [255, 220, 150]]

export function Canvas({ paint, label, height = 210 }: { paint: (ctx: CanvasRenderingContext2D, w: number, h: number) => void; label: string; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current!
    const draw = () => {
      const width = canvas.clientWidth
      if (!width) return
      const ratio = Math.min(2, devicePixelRatio || 1)
      canvas.width = Math.round(width * ratio)
      canvas.height = Math.round(height * ratio)
      const ctx = canvas.getContext('2d')!
      ctx.scale(ratio, ratio)
      paint(ctx, width, height)
    }
    const resize = new ResizeObserver(draw)
    resize.observe(canvas)
    draw()
    return () => resize.disconnect()
  }, [paint, height])
  return <canvas ref={ref} role="img" aria-label={label} style={{ width: '100%', height, display: 'block' }} />
}

export function Wave({ analysis, cursor, seek }: { analysis?: Analysis; cursor: number; seek?: (t: number) => void }) {
  return <div className="wave-hit" onClick={e => {
    if (!analysis || !seek) return
    const rect = e.currentTarget.getBoundingClientRect()
    seek(Math.max(0, Math.min(analysis.duration, ((e.clientX - rect.left - 40) / (rect.width - 48)) * analysis.duration)))
  }}><Canvas label="음성 파형" height={116} paint={(ctx, w, h) => {
    const inset = 40, width = w - 48, plot = h - 25
    ctx.font = '10px monospace'
    ctx.fillStyle = TEXT
    for (let i = 0; i <= 10; i++) {
      const x = inset + (i / 10) * width
      ctx.strokeStyle = GRID
      ctx.beginPath()
      ctx.moveTo(x, 4)
      ctx.lineTo(x, plot)
      ctx.stroke()
      if (i % 2 === 0 && analysis) ctx.fillText((i * analysis.duration / 10).toFixed(analysis.duration < 10 ? 1 : 0) + 's', Math.min(x - 4, w - 25), h - 7)
    }
    for (const value of [1, 0, -1]) {
      const y = (1 - value) * (plot - 8) / 2 + 4
      ctx.fillText(value.toFixed(1), 4, y + (value === 1 ? 7 : 3))
      ctx.strokeStyle = GRID
      ctx.beginPath()
      ctx.moveTo(inset, y)
      ctx.lineTo(w - 8, y)
      ctx.stroke()
    }
    if (!analysis) return
    const scale = Math.max(0.01, ...analysis.waveform.flatMap(([a, b]) => [-a, b]))
    ctx.strokeStyle = '#ff9961'
    ctx.lineWidth = 1.15
    ctx.beginPath()
    analysis.waveform.forEach(([a, b], i) => {
      const x = inset + i / analysis.waveform.length * width
      ctx.moveTo(x, plot / 2 - b / scale * (plot / 2 - 4))
      ctx.lineTo(x, plot / 2 - a / scale * (plot / 2 - 4))
    })
    ctx.stroke()
    const x = inset + Math.min(1, cursor / analysis.duration) * width
    ctx.strokeStyle = '#ffe4cf'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(x, 3)
    ctx.lineTo(x, plot)
    ctx.stroke()
  }} /></div>
}

export function Spectrogram({ analysis }: { analysis?: Analysis }) {
  return <Canvas label="STFT 스펙트로그램" height={192} paint={(ctx, w, h) => {
    const left = 40, top = 5, width = w - 48, height = h - 28
    ctx.fillStyle = '#110e19'
    ctx.fillRect(left, top, width, height)
    if (analysis?.bands.length) {
      const bins = analysis.bands[0].length
      const span = width / analysis.bands.length
      analysis.bands.forEach((col, i) => col.forEach((db, j) => {
        const strength = Math.max(0, Math.min(0.999, (db + 86) / 62)) * (PALETTE.length - 1)
        const floor = Math.floor(strength)
        const rgb = PALETTE[floor].map((a, k) => Math.round(a + (PALETTE[floor + 1][k] - a) * (strength % 1)))
        ctx.fillStyle = 'rgb(' + rgb.join(',') + ')'
        ctx.fillRect(Math.floor(left + i * span), Math.floor(top + height * (1 - (j + 1) / bins)), Math.ceil(span + 0.5), Math.ceil(height / bins + 0.5))
      }))
    }
    ctx.font = '10px monospace'
    ctx.fillStyle = TEXT
    for (let i = 0; i <= 3; i++) {
      const y = top + height * i / 3
      ctx.fillText(i === 3 ? '0' : (6 - i * 2) + 'k', 5, y + (i === 0 ? 9 : 3))
    }
    if (analysis) for (let i = 0; i <= 5; i++) ctx.fillText((i * analysis.duration / 5).toFixed(analysis.duration < 10 ? 1 : 0) + 's', Math.min(left + i / 5 * width - 4, w - 25), h - 4)
  }} />
}

export type Series = { color: string; points: [number, number | null][]; dots?: boolean }
export function Plot({ series, label, xUnit = '', yUnit = '', height = 222 }: { series: Series[]; label: string; xUnit?: string; yUnit?: string; height?: number }) {
  return <Canvas label={label} height={height} paint={(ctx, w, h) => {
    const points = series.flatMap(line => line.points.filter(([, value]) => value !== null && Number.isFinite(value)))
    const x0 = Math.min(0, ...points.map(([x]) => x)), x1 = Math.max(1, ...points.map(([x]) => x))
    const y0 = points.length ? Math.min(...points.map(([, y]) => y!)) : 0
    const y1 = Math.max(y0 + 1, ...points.map(([, y]) => y!))
    const a = 62, b = w - 20, c = 12, d = h - 26
    const x = (t: number) => a + (b - a) * (t - x0) / (x1 - x0)
    const y = (v: number) => d - (d - c) * (v - y0) / (y1 - y0)
    ctx.font = '10px monospace'
    for (let i = 0; i <= 5; i++) {
      const xx = a + (b - a) * i / 5, yy = c + (d - c) * i / 5
      ctx.strokeStyle = GRID
      ctx.beginPath()
      ctx.moveTo(a, yy); ctx.lineTo(b, yy); ctx.moveTo(xx, c); ctx.lineTo(xx, d)
      ctx.stroke()
      ctx.fillStyle = TEXT
      ctx.fillText((y1 - (y1 - y0) * i / 5).toFixed(y1 - y0 < 20 ? 1 : 0) + yUnit, 2, yy + 3)
      ctx.fillText((x0 + (x1 - x0) * i / 5).toFixed(x1 < 10 ? 1 : 0) + xUnit, Math.min(xx - 6, w - 38), h - 7)
    }
    for (const line of series) {
      ctx.lineWidth = 1.4
      ctx.fillStyle = ctx.strokeStyle = line.color
      ctx.beginPath()
      let pending = true
      for (const [t, v] of line.points) {
        if (v === null || !Number.isFinite(v)) { pending = true; continue }
        if (line.dots) ctx.fillRect(x(t) - 1.4, y(v) - 1.4, 2.8, 2.8)
        else if (pending) ctx.moveTo(x(t), y(v))
        else ctx.lineTo(x(t), y(v))
        pending = false
      }
      if (!line.dots) ctx.stroke()
    }
  }} />
}
