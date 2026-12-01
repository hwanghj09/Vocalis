import { useEffect, useRef, useState, type ReactNode } from 'react'
import { AudioWaveform, Pause, Play } from 'lucide-react'
import { download } from '../engine/sessions'

export const fmt = (value: number | null | undefined, digits = 1) => value === null || value === undefined || !Number.isFinite(value) ? '—' : value.toFixed(digits)
export const pct = (value: number) => fmt(value * 100, 0) + '%'
export const clock = (seconds: number) => Math.floor(seconds / 60).toString().padStart(2, '0') + ':' + Math.floor(seconds % 60).toString().padStart(2, '0')
export const COLORS = ['#ff9864', '#a38aff', '#52d6bb', '#f785b2']

export function Card({ title, detail, action, children, className = '' }: { title: string; detail?: string; action?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={'panel ' + className}><header className="panel-header"><div><h2>{title}</h2>{detail && <p>{detail}</p>}</div>{action}</header>{children}</section>
}

export function Empty({ text }: { text: string }) {
  return <div className="empty"><AudioWaveform size={22} /><p>{text}</p></div>
}

export function Table({ rows }: { rows: Record<string, string | number | null>[] }) {
  const keys = [...new Set(rows.flatMap(Object.keys))]
  if (!keys.length) return <Empty text="표시할 결과가 없습니다." />
  return <div className="table-scroll"><table><thead><tr>{keys.map(key => <th key={key}>{key.replaceAll('_', ' ')}</th>)}</tr></thead>
    <tbody>{rows.map((row, i) => <tr key={i}>{keys.map(key => <td key={key}>{typeof row[key] === 'number' ? fmt(row[key], Math.abs(row[key] as number) < 1 ? 4 : 2) : row[key] ?? '—'}</td>)}</tr>)}</tbody>
  </table></div>
}

export function Slider({ label, value, unit, min, max, step, onChange }: { label: string; value: number; unit: string; min: number; max: number; step: number; onChange: (n: number) => void }) {
  return <label className="slider"><span>{label}<strong>{fmt(value, step < 0.1 ? 2 : step < 1 ? 1 : 0)} {unit}</strong></span><input type="range" min={min} max={max} step={step} value={value} onChange={e => onChange(Number(e.target.value))} /></label>
}

export function useAudioUrl(blob?: Blob) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    if (!blob) { setUrl(''); return }
    const href = URL.createObjectURL(blob)
    setUrl(href)
    return () => URL.revokeObjectURL(href)
  }, [blob])
  return url
}

export function Player({ blob, label, duration, cursor, onTime, fileName, autoPlay = false }: { blob?: Blob; label: string; duration: number; cursor: number; onTime: (t: number) => void; fileName?: string; autoPlay?: boolean }) {
  const url = useAudioUrl(blob)
  const ref = useRef<HTMLAudioElement>(null)
  const [playing, play] = useState(false)
  useEffect(() => {
    if (!ref.current || Math.abs(ref.current.currentTime - cursor) < 0.35) return
    ref.current.currentTime = cursor
  }, [cursor])
  return <div className="player">
    <audio ref={ref} src={url || undefined} autoPlay={autoPlay} onEnded={() => play(false)} onPlay={() => play(true)} onPause={() => play(false)}
      onTimeUpdate={e => { if (e.currentTarget.currentTime >= duration) e.currentTarget.pause(); onTime(Math.min(duration, e.currentTarget.currentTime)) }} />
    <button className="play" type="button" disabled={!blob} aria-label={playing ? '일시정지' : '음성 재생'} onClick={() => {
      const audio = ref.current!
      if (audio.paused) {
        if (audio.currentTime >= duration) audio.currentTime = 0
        void audio.play().catch(() => play(false))
      } else audio.pause()
    }}>{playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}</button>
    <div className="player-label"><strong>{label}</strong><small>{clock(cursor)} / {clock(duration)}</small></div>
    <input type="range" aria-label="재생 위치" min="0" max={duration || 1} step="0.01" value={Math.min(duration, cursor)} disabled={!blob}
      onChange={e => { const value = Number(e.target.value); if (ref.current) ref.current.currentTime = value; onTime(value) }} />
    {blob && fileName && <button className="button small-button" onClick={() => download(fileName, blob)}>WAV 저장</button>}
  </div>
}
