import { useEffect, useRef, useState } from 'react'
import { RotateCcw, Square, Volume2 } from 'lucide-react'
import { NEUTRAL_CONTROLS, tractPitch, type Inverse, type TractControls } from '../engine/chimera'
import outputUrl from '../engine/live-tract-output.js?url&no-inline'
import type { TractReply, TractRequest } from '../engine/live-tract-worker'
import { Profile } from './anatomy'

const articulators = [
  { key: 'tongue', label: '혀 위치', low: '뒤로', high: '앞으로' },
  { key: 'lips', label: '입술 모양', low: '펴기', high: '둥글리기' },
  { key: 'jaw', label: '턱 벌리기', low: '좁게', high: '넓게' },
] as const

function send(worker: Worker, request: TractRequest, transfer: Transferable[] = []) {
  worker.postMessage(request, transfer)
}

export function LiveTract({ model, wasm, enabled }: { model: Inverse; wasm: string; enabled: boolean }) {
  const [controls, setControls] = useState(NEUTRAL_CONTROLS)
  const [tract, setTract] = useState(model.tract)
  const [ready, setReady] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [error, setError] = useState('')
  const worker = useRef<Worker>(null)
  const output = useRef<AudioContext>(null)

  function stop() {
    if (output.current) void output.current.close().catch(() => {})
    output.current = null
    if (worker.current) send(worker.current, { type: 'stop' })
    setPlaying(false)
  }

  useEffect(() => {
    setReady(false)
    setPlaying(false)
    setError('')
    setControls(NEUTRAL_CONTROLS)
    setTract(model.tract)
    const thread = new Worker(new URL('../engine/live-tract-worker.ts', import.meta.url), { type: 'module' })
    worker.current = thread
    const fail = (message: string) => { stop(); setError(message) }
    thread.onmessage = ({ data }: MessageEvent<TractReply>) => {
      if (data.type === 'ready') setReady(true)
      else if (data.type === 'frame') setTract(data.tract)
      else fail(data.message)
    }
    thread.onerror = () => { setReady(false); fail('발성기관 합성 모듈을 불러오지 못했습니다.') }
    send(thread, { type: 'init', wasm, voice: model.voice })
    return () => {
      thread.terminate()
      worker.current = null
      if (output.current) void output.current.close().catch(() => {})
      output.current = null
    }
  }, [model.voice, model.tract, wasm])

  useEffect(() => {
    const thread = worker.current
    if (!thread || !ready) return
    const frame = requestAnimationFrame(() => send(thread, { type: 'controls', controls }))
    return () => cancelAnimationFrame(frame)
  }, [controls, ready])

  useEffect(() => {
    if (!enabled && output.current) stop()
  }, [enabled])

  async function play() {
    const thread = worker.current
    if (!thread || !ready || output.current) return
    let context: AudioContext | undefined
    try {
      context = new AudioContext({ latencyHint: 'interactive' })
      output.current = context
      setPlaying(true)
      setError('')
      send(thread, { type: 'controls', controls })
      if (!context.audioWorklet) throw new Error('작업 모듈을 사용할 수 없습니다.')
      await Promise.all([context.audioWorklet.addModule(outputUrl), context.resume()])
      if (output.current !== context) return
      const node = new AudioWorkletNode(context, 'vocalis-live-tract', { numberOfInputs: 0, outputChannelCount: [1] })
      node.onprocessorerror = () => {
        if (output.current !== context) return
        stop()
        setError('지속 모음을 재생하는 중 오류가 발생했습니다.')
      }
      const gain = context.createGain()
      gain.gain.value = 0.65
      node.connect(gain).connect(context.destination)
      const { port1, port2 } = new MessageChannel()
      send(thread, { type: 'start', rate: context.sampleRate, port: port1 }, [port1])
      node.port.postMessage(port2, [port2])
    } catch {
      if (context && output.current !== context) return
      stop()
      setError('이 브라우저에서 지속 모음을 재생하지 못했습니다.')
    }
  }

  const changed = Object.values(controls).some(value => value !== 0)
  return <div className="live-tract" role="group" aria-label="발성기관 실시간 합성">
    <p className="small muted">녹음으로 추정한 성도 단면입니다. 모음을 재생한 채로 혀·입술·턱을 움직여 보세요.</p>
    <div className="studio-model"><Profile tract={tract} height={175} /></div>
    <div className="actions">
      <button className="button primary" disabled={!ready || !enabled} onClick={playing ? stop : play}>
        {playing ? <Square size={15} /> : <Volume2 size={16} />}{playing ? '지속 모음 정지' : '지속 모음 재생'}
      </button>
      <button className="button" disabled={!changed || !enabled} onClick={() => setControls(NEUTRAL_CONTROLS)}>
        <RotateCcw size={15} />기준값으로 되돌리기
      </button>
    </div>
    {error && <p className="small" role="alert">{error}</p>}
    {articulators.map(({ key, label, low, high }) => <label className="slider" key={key}>
      <span>{label}<small>{low} ↔ {high}</small></span>
      <input type="range" aria-label={label} min="-1" max="1" step="0.05" value={controls[key]} disabled={!ready || !enabled}
        onChange={event => setControls({ ...controls, [key]: Number(event.target.value) })} />
    </label>)}
    <label className="slider">
      <span>음높이 <strong>{Math.round(tractPitch(model.voice, controls.pitch))} Hz</strong></span>
      <input type="range" aria-label="지속 모음 음높이" min="-12" max="12" step="1" value={controls.pitch} disabled={!ready || !enabled}
        onChange={event => setControls({ ...controls, pitch: Number(event.target.value) })} />
    </label>
  </div>
}
