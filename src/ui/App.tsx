import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Activity, ArrowDownToLine, ArrowRight, ArrowRightLeft, AudioLines, AudioWaveform, Beaker, ChartNoAxesCombined,
  Check, CircleAlert, ClipboardList, FlaskConical, FolderOpen, LayoutDashboard, Menu, Mic,
  Plus, Radio, ShieldCheck, Square, Trash2, Upload, Waves, X,
} from 'lucide-react'
import { ANALYSIS_METHOD, DURATIONS, RATE, type Analysis } from '../engine/analysis'
import { decode, demo, MAX_INPUT_SECONDS, MAX_REFERENCE_SECONDS, record, wav } from '../engine/audio'
import { DEFAULT_VOICE, SYNTH_RATE, VOWELS, type Synthesis, type Voice } from '../engine/chimera'
import { DEFAULT_PHYSICS, EXPERIMENTS, type ExperimentId } from '../engine/experiments'
import { selectFormantTargets, type FormantTarget } from '../engine/formant-target'
import type { GeneratedVoice, Jobs, Reply } from '../engine/jobs'
import { CLEANUP_RATE } from '../engine/noise-reduction'
import { oscillator, reflection, simulate } from '../engine/physics'
import type { RecordingCue } from '../engine/reference-profile'
import { SPEAKER_PROFILE_REVISION } from '../engine/speaker-profile'
import { VOWEL_CALIBRATION_VERSION } from '../engine/vowel-calibration'
import { csv, deleteSession, download, listSessions, saveSession, sessionReport, type Session } from '../engine/sessions'
import { Profile, Tract3D } from './anatomy'
import { Plot, Spectrogram, Wave } from './charts'
import { Card, COLORS, Empty, fmt, pct, Player, Slider, Table } from './shared'
import { VoiceStudio, type VoiceClip } from './VoiceStudio'

const NAV = [
  { id: 'transfer', title: 'Voice Studio', caption: '목소리 만들기', icon: ArrowRightLeft },
  { id: 'dashboard', title: 'Dashboard', caption: '연구 개요', icon: LayoutDashboard },
  { id: 'audio', title: 'Audio Lab', caption: '음성 입력', icon: AudioLines },
  { id: 'anatomy', title: 'Voice Anatomy', caption: '가상 발성 기관', icon: Radio },
  { id: 'physics', title: 'Physics Lab', caption: '물리 시뮬레이션', icon: Waves },
  { id: 'analysis', title: 'Analysis Lab', caption: '음향 특징 분석', icon: ChartNoAxesCombined },
  { id: 'experiments', title: 'Experiment Lab', caption: '자동 반복 실험', icon: FlaskConical },
  { id: 'report', title: 'Research Report', caption: '연구보고서', icon: ClipboardList },
] as const
type View = typeof NAV[number]['id']
type Recording = { kind: 'reference' | 'speech'; seconds: number }
const VOWEL_NAMES = ['아', '이', '우', '에', '오']
const createSession = (sample = false): Session => ({
  id: crypto.randomUUID(), name: sample ? '예제 음성 세션' : '내 목소리', created: new Date().toISOString(), updated: new Date().toISOString(),
  consent: false, demo: sample, duration: 20, voice: DEFAULT_VOICE, settings: DEFAULT_PHYSICS,
  results: [], synthesisMode: 'vowel', phonemes: 'ma mi mu',
})
const WASM = new URL(import.meta.env.BASE_URL + 'engine/chimera_wasm.wasm', document.baseURI).href
const date = (value: string) => new Intl.DateTimeFormat('ko-KR', { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value))

export default function App() {
  const [view, setView] = useState<View>('transfer')
  const [mobile, setMobile] = useState(false)
  const [session, setSession] = useState<Session>(() => createSession(true))
  const [stored, setStored] = useState<Session[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [progress, setProgress] = useState(0)
  const [issue, setIssue] = useState('')
  const [notice, setNotice] = useState('')
  const [recording, setRecording] = useState<Recording | null>(null)
  const [promptLine, setPromptLine] = useState(0)
  const [speechConsent, setSpeechConsent] = useState(false)
  const [speech, setSpeech] = useState<{ clip: VoiceClip; samples: Float32Array }>()
  const [converted, setConverted] = useState<VoiceClip>()
  const [modelAudio, setModelAudio] = useState<VoiceClip>()
  const [spoken, setSpoken] = useState<VoiceClip>()
  const [pitchSteps, setPitchSteps] = useState(0)
  const [cursor, setCursor] = useState(0)
  const [syntheticCursor, setSyntheticCursor] = useState(0)
  const [synthesis, setSynthesis] = useState<Synthesis>()
  const [physics, setPhysics] = useState<ReturnType<typeof simulate>>()
  const [snapshot, setSnapshot] = useState(0)
  const [wavePlaying, setWavePlaying] = useState(false)
  const [experiment, setExperiment] = useState<ExperimentId>('A')
  const [dragging, setDragging] = useState(false)
  const [mass, setMass] = useState(0.1)
  const [stiffness, setStiffness] = useState(80)
  const [confirmation, setConfirmation] = useState<'audio' | 'session' | null>(null)
  const active = useRef<Worker | null>(null)
  const stopRecord = useRef<(() => void) | null>(null)
  const recordingGuide = useRef<{ time: number; cues: RecordingCue[] } | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const current = NAV.find(item => item.id === view)!
  const { analysis, inverse } = session
  const improvedAnalysis = analysis?.method === ANALYSIS_METHOD
  const observations = useMemo(() => analysis ? selectFormantTargets(analysis, 5, 2) : [], [analysis])
  const target = observations.find(observation => observation.frames >= 3)
  const cleanedReference = useMemo(() => session.noiseReduced && session.samples ? wav(session.samples, RATE) : undefined,
    [session.noiseReduced, session.samples])
  const inputBlob = useMemo(() => cleanedReference ?? session.original ?? (session.demo && analysis ? wav(demo(session.duration), RATE, true) : undefined),
    [cleanedReference, session.original, session.demo, session.duration, analysis])
  const syntheticBlob = useMemo(() => synthesis && wav(synthesis.samples, SYNTH_RATE, true), [synthesis])
  const reflectionValues = reflection(session.settings.area1, session.settings.area2)

  const mutate = (change: Partial<Session>) => setSession(value => ({ ...value, ...change, updated: new Date().toISOString() }))
  const navigate = (target: View) => { setView(target); setMobile(false); window.scrollTo(0, 0) }
  const showError = (error: unknown) => setIssue(error instanceof Error ? error.message : String(error))
  const refresh = () => listSessions().then(values => setStored(values.sort((a, b) => b.updated.localeCompare(a.updated)))).catch(showError)
  function stopJob() {
    active.current?.terminate()
    active.current = null
    setBusy(null)
    setProgress(0)
  }
  function run<K extends keyof Jobs>(kind: K, title: string, input: Jobs[K]['input'], finish: (result: Jobs[K]['output']) => void, transfer: Transferable[] = []) {
    stopJob()
    setBusy(title); setIssue(''); setNotice('')
    const worker = new Worker(new URL('../engine/worker.ts', import.meta.url), { type: 'module' })
    active.current = worker
    worker.onmessage = ({ data }: MessageEvent<Reply>) => {
      if (active.current !== worker) return
      if ('progress' in data) { setProgress(value => Math.max(value, data.progress)); return }
      stopJob()
      if ('error' in data) setIssue(data.error)
      else finish(data.value as Jobs[K]['output'])
    }
    worker.onerror = event => {
      if (active.current !== worker) return
      console.warn('Calculation worker failed', event.message)
      stopJob()
      setIssue('계산 워커를 시작하지 못했습니다. 작업을 다시 시도하세요. 계속 실패하면 저장할 목소리를 저장한 뒤 페이지를 새로고침하세요.')
    }
    worker.postMessage({ kind, wasm: WASM, ...input }, transfer)
  }

  useEffect(() => {
    void refresh()
    return () => { active.current?.terminate(); stopRecord.current?.() }
  }, [])

  useEffect(() => {
    if (view === 'dashboard' && session.demo && !analysis && !active.current) {
      run('analyze', '예제 음성 분석', { duration: session.duration }, value => mutate({ analysis: value }))
    }
  }, [view, session.id, session.demo, analysis])

  useEffect(() => {
    if (!wavePlaying || !physics) return
    const timer = setInterval(() => setSnapshot(n => (n + 1) % physics.snapshots.length), 32)
    return () => clearInterval(timer)
  }, [wavePlaying, physics])

  function resetDerived() {
    setSynthesis(undefined); setPhysics(undefined); setWavePlaying(false); setCursor(0); setSyntheticCursor(0)
    setSpeech(undefined); setSpeechConsent(false); setPitchSteps(0); clearReferenceOutput()
  }

  function clearReferenceOutput() { setModelAudio(undefined); setConverted(undefined); setSpoken(undefined) }

  function referenceConsent(consent: boolean) {
    mutate({ consent })
    if (!consent) clearReferenceOutput()
  }

  function clearSpeech() { setSpeech(undefined); setConverted(undefined) }

  async function loadAudio(blob: Blob, name: string, build = false, cues?: RecordingCue[]) {
    if (!session.consent) { setIssue('먼저 음성 사용 동의를 확인하세요.'); return }
    setIssue(''); setNotice(''); setBusy('오디오 디코딩')
    try {
      const sound = await decode(blob, build ? MAX_REFERENCE_SECONDS : MAX_INPUT_SECONDS, build ? CLEANUP_RATE : RATE)
      const duration = build ? MAX_INPUT_SECONDS : session.duration
      const updatingModel = build && blob === session.original && !!session.inverse
      const update = { original: blob, originalDuration: sound.originalDuration, sourceName: name, recordingCues: cues,
        duration, name: build && session.demo ? '내 목소리' : session.name, demo: false }
      if (!updatingModel) {
        setCursor(0); setPitchSteps(0); clearReferenceOutput()
        mutate({ ...update, samples: build ? undefined : sound.samples, noiseReduced: undefined, analysis: undefined, inverse: undefined })
      }
      if (build) {
        run('voiceModel', '잡음 제거 및 발성 모델 만들기', { samples: sound.samples, voice: DEFAULT_VOICE, cues }, result => {
          if (updatingModel && !result.model) { setIssue('모델을 다시 맞추는 데 필요한 안정된 모음을 찾지 못했습니다.'); return }
          mutate({ ...update, samples: result.samples, noiseReduced: result.noiseReduced, analysis: result.analysis, inverse: result.model })
          clearReferenceOutput()
        }, [sound.samples.buffer])
      } else run('analyze', '음향 특징 분석', { samples: sound.samples, duration }, result => mutate({ analysis: result }))
    } catch (error) { setBusy(null); showError(error instanceof DOMException ? new Error('오디오를 디코딩할 수 없습니다. 브라우저에서 지원하는 WAV 또는 다른 형식을 사용하세요.') : error) }
  }

  async function capture(kind: Recording['kind'], seconds: number, onTake: (blob: Blob) => void) {
    setIssue('')
    setRecording({ kind, seconds: 0 })
    try {
      stopRecord.current = await record(time => {
        if (kind === 'reference' && recordingGuide.current) recordingGuide.current.time = time
        setRecording({ kind, seconds: time })
      }, blob => {
        setRecording(null)
        stopRecord.current = null
        onTake(blob)
      }, seconds)
    } catch {
      if (kind === 'reference') recordingGuide.current = null
      setRecording(null)
      setIssue('마이크를 열 수 없습니다. HTTPS 연결과 브라우저 마이크 권한을 확인하세요.')
    }
  }

  function startRecording(build = false) {
    if (!session.consent) { setIssue('먼저 음성 사용 동의를 확인하세요.'); return }
    recordingGuide.current = build ? { time: 0, cues: [{ time: 0, section: 'vowels', vowelGuide: true }] } : null
    setPromptLine(0)
    void capture('reference', build ? MAX_REFERENCE_SECONDS : session.duration, blob => {
      const cues = recordingGuide.current?.cues
      recordingGuide.current = null
      void loadAudio(blob, '마이크 녹음.wav', build, cues)
    })
  }

  function movePrompt(line: number) {
    const guide = recordingGuide.current
    if (!guide || !stopRecord.current) return
    const section = line === 0 ? 'vowels' : 'sentences'
    if (guide.cues.at(-1)?.section !== section) guide.cues.push({ time: guide.time, section, vowelGuide: section === 'vowels' ? true : undefined })
    setPromptLine(line)
  }

  async function loadSpeech(blob: Blob, name: string) {
    if (!speechConsent) { setIssue('내용 음성 사용 동의를 먼저 확인하세요.'); return }
    setIssue(''); setNotice(''); setBusy('내용 음성 읽는 중')
    try {
      const sound = await decode(blob, MAX_INPUT_SECONDS, CLEANUP_RATE)
      run('cleanRecording', '내용 음성 잡음 줄이는 중', { samples: sound.samples }, ({ samples, noiseReduced }) => {
        setSpeech({ clip: { name, blob, duration: samples.length / RATE, cleaned: noiseReduced ? wav(samples, RATE) : undefined }, samples })
        setConverted(undefined)
      }, [sound.samples.buffer])
    } catch (error) {
      setBusy(null)
      showError(error instanceof DOMException ? new Error('내용 음성 파일을 읽을 수 없습니다. 지원하는 오디오 형식을 선택하세요.') : error)
    }
  }

  function buildModel(observation: FormantTarget) {
    run('inverse', '가상 성도 역추정', {
      target: observation.frequencies, voice: { ...session.voice, f0: analysis?.f0.value ?? observation.f0 },
    }, result => {
      mutate({ inverse: { ...result, observation } })
      clearReferenceOutput()
    })
  }

  async function persist(message = '이 브라우저에 세션을 저장했습니다.') {
    try {
      await saveSession(session)
      await refresh()
      setNotice(message)
    } catch (error) { showError(error) }
  }

  async function removal() {
    const target = confirmation
    setConfirmation(null)
    try {
      if (target === 'session') {
        await deleteSession(session.id)
        setSession(createSession())
        resetDerived()
        navigate(view === 'transfer' ? 'transfer' : 'dashboard')
        setNotice('연구 세션과 저장된 오디오를 삭제했습니다.')
      } else {
        const clear = (value: Session): Session => ({ ...value, original: undefined, samples: undefined, noiseReduced: undefined,
          recordingCues: undefined, updated: new Date().toISOString() })
        const previouslySaved = stored.find(value => value.id === session.id)
        if (previouslySaved) await saveSession(clear(previouslySaved))
        setSession(clear(session)); setCursor(0)
        setNotice('원본 음성과 전처리 샘플을 삭제했습니다. 기존 분석 결과는 유지됩니다.')
      }
      await refresh()
    } catch (error) { showError(error) }
  }

  const newSession = () => {
    stopJob(); resetDerived(); setSession(createSession()); setIssue(''); setNotice(''); navigate('transfer')
  }

  const fromSaved = (saved: Session, destination: View = 'dashboard') => {
    stopJob(); resetDerived(); setSession(saved); setIssue(''); setNotice(''); navigate(destination)
  }

  const example = () => {
    setCursor(0); clearReferenceOutput()
    mutate({ demo: true, samples: undefined, original: undefined, originalDuration: 60, sourceName: undefined, noiseReduced: undefined,
      recordingCues: undefined, analysis: undefined, inverse: undefined })
    run('analyze', '예제 음성 분석', { duration: session.duration }, result => mutate({ analysis: result }))
  }

  const sourceLabel = session.demo ? '예제 음성 · 합성' : session.sourceName ?? '입력 음성 없음'
  const metadata = analysis ? fmt(analysis.duration) + ' s · ' + analysis.rate / 1000 + ' kHz · MONO' : '16 kHz · MONO'
  const canWork = !busy && recording === null
  const inputPanel = (large = false) => <Card className="signal-panel" title="신호 모니터" detail={sourceLabel}
    action={<span className="chip signal-chip"><span className={analysis ? 'green dot' : 'dot'} />{metadata}</span>}>
    <div className="signal-body">
      <div className="chart-label"><span><i className="swatch orange" />파형</span><small>상대 진폭</small></div>
      <Wave analysis={analysis} cursor={cursor} seek={inputBlob ? setCursor : undefined} />
      <div className="chart-label divider"><span><i className="swatch violet" />스펙트로그램</span><small>STFT · 0–6 kHz</small></div>
      <Spectrogram analysis={analysis} />
      <div className="signal-footer"><Player blob={inputBlob} duration={analysis?.duration ?? (session.demo ? session.duration : session.originalDuration ?? 0)} cursor={cursor} onTime={setCursor} label={sourceLabel} />
        {large && session.original && <button className="button" onClick={() => download(session.sourceName ?? 'original.wav', session.original!)}><ArrowDownToLine size={15} />원본</button>}</div>
    </div>
  </Card>

  const metrics = [
    { name: '기본 진동수', acronym: 'F0', value: analysis?.f0.value, unit: 'Hz', icon: Activity, color: 'orange', help: '유성 구간 중앙값' },
    { name: '첫 번째 포먼트', acronym: 'F1', value: analysis?.formants[0].value, unit: 'Hz', icon: Radio, color: 'violet', help: 'LPC 공명 추정' },
    { name: '유성 구간', acronym: 'VOICED', value: analysis ? 100 * analysis.voiced : null, unit: '%', icon: AudioWaveform, color: 'teal', help: '전체 분석 프레임 대비' },
    { name: '배음 대 잡음비', acronym: 'HNR', value: analysis?.hnr.value, unit: 'dB', icon: Waves, color: 'peach', help: '주기성 기반 추정' },
  ]
  const metricCards = () => <div className="metrics">{metrics.map(({ icon: Icon, ...m }) =>
    <article className="metric panel" key={m.acronym}><div className="metric-over"><span className={'metric-icon ' + m.color}><Icon size={17} /></span><small>{m.acronym}</small></div>
      <p>{m.name}</p><strong>{fmt(m.value)} <span>{m.unit}</span></strong><small>{m.help}</small></article>)}</div>
  const quality = () => <Card title="입력 품질" detail="프레임 기반 검사" action={<ShieldCheck size={19} className="teal-text" />}>
    <div className="quality">
      {analysis ? <>
        <div><span>활동 구간</span><strong>{pct(analysis.speech)}</strong><meter min="0" max="1" value={analysis.speech} /></div>
        <div><span>유성 구간</span><strong>{pct(analysis.voiced)}</strong><meter min="0" max="1" value={analysis.voiced} /></div>
        <dl className="data-list"><div><dt>배경 레벨</dt><dd>{fmt(analysis.noiseFloor)} dBFS</dd></div><div><dt>신호·배경 차이</dt><dd>{analysis.snr === null ? '판별 보류' : fmt(analysis.snr) + ' dB'}</dd></div>
          <div><dt>클리핑</dt><dd>{fmt(analysis.clipping * 100, 2)}%</dd></div><div><dt>화자 수</dt><dd>수동 확인</dd></div></dl>
        {analysis.warnings.length ? analysis.warnings.map(w => <p className="warning small" key={w}><CircleAlert size={14} />{w}</p>) : <p className="valid-note"><Check size={14} />감지된 품질 경고 없음</p>}
      </> : <Empty text="음성을 분석하면 품질 지표가 표시됩니다." />}
    </div>
  </Card>
  const updateVoice = (patch: Partial<Voice>) => mutate({ voice: { ...session.voice, ...patch } })
  const result = session.results.findLast(item => item.id === experiment)
  const currentTract = synthesis?.tract ?? inverse?.tract
  const telemetry = synthesis?.telemetry[Math.min(synthesis.telemetry.length - 1, Math.floor(syntheticCursor / 0.02))]
  const dashboard = () => <>
    <section className="hero">
      <div className="hero-copy"><span className="eyebrow"><span className="dot" />VOCAL ACOUSTICS WORKSPACE</span><h1>목소리의 물리를<br /><em>눈으로 보다.</em></h1>
        <p>음성의 진동과 공명을 측정하고, 같은 특징을 설명하는 가상 발성 기관을 찾아보세요.</p>
        <div className="actions"><button className="button primary" disabled={!canWork} onClick={() => navigate('audio')}><Mic size={17} />음성 실험 시작<ArrowRight size={16} /></button>
          <button className="button subtle" onClick={() => navigate('experiments')}><FlaskConical size={16} />실험 보기</button></div></div>
      <div className="hero-visual" aria-hidden="true">
        <svg viewBox="0 0 540 280" preserveAspectRatio="xMidYMid slice">
          <defs><radialGradient id="hero-glow"><stop stopColor="#ad62dc" stopOpacity=".28"/><stop offset="1" stopColor="#ad62dc" stopOpacity="0"/></radialGradient>
            <linearGradient id="hero-wave" x1="0" x2="1"><stop stopColor="#906bf0" stopOpacity=".1"/><stop offset=".49" stopColor="#b989ff"/><stop offset=".8" stopColor="#ff9b71"/><stop offset="1" stopColor="#ffac7d" stopOpacity=".14"/></linearGradient></defs>
          <ellipse cx="337" cy="153" rx="235" ry="142" fill="url(#hero-glow)"/>
          {[32, 55, 78, 102, 126, 151].map((r, i) => <circle key={r} cx="344" cy="147" r={r} fill="none" stroke="#bd9cfb" strokeOpacity={0.25 - i * 0.026} strokeDasharray={i % 2 ? '3 7' : undefined} />)}
          {[85, 146, 207].map(y => <path key={y} d={'M54 ' + y + 'H540'} stroke="#a38ad0" strokeOpacity=".16" strokeDasharray="4 6"/>)}
          <path d="M344 0V280" stroke="#a38ad0" strokeOpacity=".23" strokeDasharray="4 6"/>
          {Array.from({ length: 10 }, (_, k) => {
            const d = Array.from({ length: 191 }, (_, i) => {
              const x = i * 2.9
              const spread = Math.exp(-(((x - 335) / (108 + k * 4)) ** 2))
              const y = 147 + spread * (15 + k * 5.6) * Math.sin(i * 0.174 + k * 0.35) + 5 * Math.sin(i * 0.34 + k * 0.7)
              return (i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1)
            }).join(' ')
            return <path key={k} d={d} stroke="url(#hero-wave)" strokeWidth={k === 8 ? '1.7' : '0.9'} opacity={0.35 + k / 18} fill="none"/>
          })}
          {[{x: 186, y: 145}, {x: 344, y: 92}, {x: 452, y: 182}, {x: 267, y: 200}].map(p => <circle key={p.x} cx={p.x} cy={p.y} r="2.4" fill="#ffc9ac"/>)}
        </svg>
      </div>
    </section>
    {metricCards()}
    <div className="split monitor-grid">{inputPanel()}{quality()}</div>
    <Card title="저장된 세션" detail="현재 브라우저의 연구 기록" action={<button className="button" onClick={() => void persist()} disabled={!canWork}><Check size={15} />현재 세션 저장</button>}>
      {stored.length ? <div className="saved-list">{stored.map(value => <button key={value.id} disabled={!canWork} onClick={() => fromSaved(value)}><FolderOpen size={18} /><span>{value.name}<small>{date(value.updated)} · 실험 {value.results.length}개</small></span><ArrowRight size={17} /></button>)}</div> : <Empty text="저장된 세션이 없습니다." />}
    </Card>
  </>

  const audioLab = () => <>
    <PageTitle label="Audio Lab" title="음성 입력" detail="약 20초의 음성을 녹음하거나 파일을 불러와 분석하세요." />
    <div className="split">
      <Card title="오디오 소스" detail="WAV · MP3 · M4A · FLAC · OGG">
        <div className="panel-body">
          <label className="consent"><input type="checkbox" checked={session.consent} disabled={!canWork} onChange={e => referenceConsent(e.target.checked)} />
            <span>본인의 음성이거나 사용 동의를 받은 음성입니다.</span></label>
          <div className={'drop-zone' + (dragging ? ' dragging' : '')} onDragOver={e => { e.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)}
            onDrop={e => { e.preventDefault(); setDragging(false); const f = e.dataTransfer.files[0]; if (f && canWork) void loadAudio(f, f.name) }}>
            <Upload size={28} /><strong>오디오 파일을 이곳에 놓으세요</strong><small>최대 64 MB · 브라우저 코덱에 따라 지원</small>
            <button className="button" disabled={!canWork || !session.consent} onClick={() => fileInput.current?.click()}>파일 선택</button>
          </div>
          <input ref={fileInput} aria-label="오디오 파일" type="file" hidden accept=".wav,.mp3,.m4a,.flac,.ogg,.webm,audio/*" onChange={e => {
            const file = e.target.files?.[0]; e.target.value = ''; if (file) void loadAudio(file, file.name)
          }} />
          <div className="actions">
            {recording?.kind !== 'reference' ? <button className="button primary" disabled={!canWork || !session.consent} onClick={() => startRecording()}><Mic size={16} />마이크 녹음</button> :
              <button className="button primary" disabled={!stopRecord.current} onClick={() => stopRecord.current?.()}><Square size={15} />녹음 종료 · {fmt(recording.seconds)}초</button>}
            <button className="button" disabled={!canWork} onClick={example}><AudioWaveform size={16} />예제 사용</button>
          </div>
          <p className="small muted">녹음은 선택한 분석 길이에 도달하면 멈춥니다. 입력 오디오는 이 기기에서 처리합니다.</p>
        </div>
      </Card>
      <Card title="분석 설정" detail="16 kHz · 모노 · DC 제거">
        <div className="panel-body"><label className="field"><span>세션 이름</span><input value={session.name} maxLength={70} onChange={e => mutate({ name: e.target.value })} /></label>
          <label className="field"><span>분석 길이</span><select value={session.duration} disabled={!canWork} onChange={e => mutate({ duration: Number(e.target.value) })}>{DURATIONS.map(d => <option key={d} value={d}>{d}초 {d === 20 ? '(기본)' : ''}</option>)}</select></label>
          <button className="button primary full" disabled={!canWork || (!session.samples && !session.demo)} onClick={() => {
            setCursor(0)
            run('analyze', '음향 특징 분석', { samples: session.samples, duration: session.duration }, value => {
              mutate({ analysis: value, inverse: undefined }); clearReferenceOutput()
            })
          }}><Activity size={17} />분석 실행</button>
          <dl className="data-list"><div><dt>입력 길이</dt><dd>{fmt(session.originalDuration ?? (session.demo ? 60 : undefined))} s</dd></div>
            <div><dt>계산 시간</dt><dd>{fmt(analysis?.elapsed, 0)} ms</dd></div><div><dt>활동 구간 수</dt><dd>{analysis?.segments.length ?? '—'}</dd></div></dl>
          {session.original && <button className="button danger full" disabled={!canWork} onClick={() => setConfirmation('audio')}><Trash2 size={16} />원본 음성 삭제</button>}
        </div>
      </Card>
    </div>
    <div className="split monitor-grid">{inputPanel(true)}{quality()}</div>
  </>

  const transferLab = () => {
    const model = session.consent && !session.demo ? inverse : undefined
    const referenceF0 = model?.voice.f0 ?? analysis?.f0.value
    const pitch = Math.max(60, Math.min(600, (referenceF0 ?? DEFAULT_VOICE.f0) * 2 ** (pitchSteps / 12)))
    const referenceVoice = model?.voice
    const inputControls = { enabled: canWork, canStop: !!stopRecord.current, onStop: () => stopRecord.current?.() }
    const referenceDuration = Math.min(session.originalDuration ?? analysis?.duration ?? 0, MAX_REFERENCE_SECONDS)
    const refreshSpeaker = model?.speaker?.revision !== SPEAKER_PROFILE_REVISION
    const canBuild = canWork && session.consent && !session.demo && !!session.original &&
      (!model?.calibration || model.timbreVersion !== VOWEL_CALIBRATION_VERSION || model.prosody === undefined || refreshSpeaker || session.noiseReduced === undefined)
      && (!analysis || !!model || observations.length > 0 || referenceDuration > analysis.duration + 0.1)
    const voiceInput = { pitchSteps, timbre: model?.timbre, prosody: model?.prosody, speaker: model?.speaker,
      reference: refreshSpeaker ? session.samples : undefined, cues: session.recordingCues }
    const resultClip = (result: GeneratedVoice, name: string): VoiceClip => {
      if (model && refreshSpeaker && result.speaker?.revision === SPEAKER_PROFILE_REVISION) mutate({ inverse: { ...model, speaker: result.speaker } })
      return { blob: wav(result.samples, result.rate, true), name, duration: result.samples.length / result.rate,
        method: result.method, pronunciation: result.pronunciation }
    }
    return <>
      <header className="studio-heading">
        <h1>내 목소리로 <em>말하기</em></h1>
        <p>한 번 녹음해 발성 모델을 만들고, 원하는 문장이나 다른 녹음을 그 목소리로 들어보세요.</p>
      </header>
      <VoiceStudio
        reference={{
          ...inputControls, consent: session.consent, onConsent: referenceConsent,
          clip: session.original ? { blob: session.original, name: session.sourceName ?? '기준 음성', duration: referenceDuration, cleaned: cleanedReference } : undefined,
          recording: recording?.kind === 'reference' ? recording.seconds : undefined,
          onFile: file => void loadAudio(file, file.name, true), onRecord: () => startRecording(true),
        }}
        speech={{
          ...inputControls, consent: speechConsent, clip: speech?.clip,
          recording: recording?.kind === 'speech' ? recording.seconds : undefined,
          onConsent: consent => { setSpeechConsent(consent); if (!consent) clearSpeech() },
          onFile: file => void loadSpeech(file, file.name),
          onRecord: () => void capture('speech', MAX_INPUT_SECONDS, blob => void loadSpeech(blob, '내용 마이크 녹음.wav')),
        }}
        promptLine={recording?.kind === 'reference' && recordingGuide.current ? promptLine : undefined}
        onPromptLine={movePrompt}
        model={model} wasm={WASM} pitch={pitch} pitchSteps={pitchSteps} enabled={canWork}
        preview={model && modelAudio} spoken={model && spoken} converted={model && speechConsent ? converted : undefined}
        canBuild={canBuild}
        currentId={session.id} models={stored.filter(item => item.consent && !item.demo && item.inverse)
          .map(item => ({ id: item.id, name: item.name + ' · ' + date(item.updated) }))}
        onBuild={() => {
          if (canBuild && session.original) void loadAudio(session.original, session.sourceName ?? '기준 음성', true, session.recordingCues)
        }}
        onPreview={() => {
          if (!referenceVoice) return
          run('speak', '기준 목소리로 예시 문장 만드는 중', { ...voiceInput, voice: referenceVoice, text: '안녕하세요. 제 목소리입니다.' },
            result => setModelAudio(resultClip(result, '기준 모델 합성음')))
        }}
        onSpeak={text => {
          if (!referenceVoice) return
          setSpoken(undefined)
          run('speak', '텍스트 음성 만드는 중', { ...voiceInput, text, voice: referenceVoice },
            result => setSpoken(resultClip(result, '텍스트 합성 음성')))
        }}
        onConvert={() => {
          if (!referenceVoice || !speech || !speechConsent) return
          setConverted(undefined)
          run('transfer', '내용 음성에 기준 목소리 적용', { ...voiceInput, speech: speech.samples, voice: referenceVoice,
            noiseReduced: !!speech.clip.cleaned }, result => setConverted(resultClip(result, '변환된 합성 음성')))
        }}
        onPitch={steps => { setPitchSteps(steps); clearReferenceOutput() }}
        onSave={() => void persist('이 브라우저에 목소리를 저장했습니다.')}
        onOpenModel={id => { const saved = stored.find(item => item.id === id); if (saved) fromSaved(saved, 'transfer') }}
        onClearSpeech={clearSpeech} />
    </>
  }

  const anatomyLab = () => <>
    <PageTitle label="Voice Anatomy" title="가상 발성 기관" detail="CHIMERA의 성도 구조와 음압 데이터를 관찰하고 물리 합성음을 들어보세요." />
    <div className="split monitor-grid">
      <Card title="성도 모델" detail={currentTract ? '성문 → 인두 → 구강 → 입술' : 'CHIMERA 모델을 실행해 구조를 표시합니다.'}
        action={currentTract && <span className="chip">{fmt(currentTract.length, 2)} cm</span>}>
        {currentTract ? <div className="anatomy-grid"><div><h3>측면 단면</h3><Profile tract={currentTract} /></div><div><h3>3D 단면 모델 · 드래그 회전</h3><Tract3D tract={currentTract} /></div></div>
          : <Empty text="합성 또는 역추정을 실행하세요." />}
      </Card>
      <Card title="합성 제어" detail="CHIMERA · 물리 기반 합성">
        <div className="panel-body">
          <label className="field"><span>합성 모드</span><select value={session.synthesisMode} onChange={e => mutate({ synthesisMode: e.target.value as Session['synthesisMode'] })}><option value="vowel">지속 모음</option><option value="ipa">IPA 음절·구절</option><option value="song">음표 가창 시연</option></select></label>
          {session.synthesisMode === 'ipa' ? <label className="field"><span>IPA 문자열</span><input value={session.phonemes} maxLength={70} onChange={e => mutate({ phonemes: e.target.value })} placeholder="ma mi mu" /></label>
            : <div className="button-group" aria-label="모음">{VOWELS.map((vowel, i) => <button aria-pressed={session.voice.vowel === vowel} className="button" key={vowel} onClick={() => updateVoice({ vowel })}>{VOWEL_NAMES[i]} /{vowel}/</button>)}</div>}
          <Slider label="기본 진동수" min={60} max={600} step={1} value={session.voice.f0} unit="Hz" onChange={f0 => updateVoice({ f0 })} />
          <Slider label="성도 템플릿 혼합" min={0} max={1} step={0.01} value={session.voice.body} unit="" onChange={body => updateVoice({ body })} />
          <Slider label="턱 개방 보정" min={-0.5} max={0.6} step={0.01} value={session.voice.jaw} unit="cm" onChange={jaw => updateVoice({ jaw })} />
          <Slider label="비강 개구" min={0} max={1.2} step={0.01} value={session.voice.nasal} unit="cm²" onChange={nasal => updateVoice({ nasal })} />
          <Slider label="폐 압력 설정" min={2} max={22} step={0.1} value={session.voice.pressure} unit="cmH₂O" onChange={pressure => updateVoice({ pressure })} />
          <button className="button primary full" disabled={!canWork} onClick={() => run('synthesize', 'CHIMERA 합성', { voice: session.voice, mode: session.synthesisMode, text: session.phonemes }, value => { setSyntheticCursor(0); setSynthesis(value) })}><Waves size={17} />합성 실행</button>
        </div>
      </Card>
    </div>
    {synthesis && <Card title="합성 음성" detail={'48 kHz · CHIMERA WASM · ' + fmt(synthesis.elapsed, 0) + ' ms'} action={<span className="chip orange-text">SYNTHETIC VOICE</span>}>
      <div className="panel-body"><Player blob={syntheticBlob} label="Vocalis · 합성 음성" duration={synthesis.samples.length / SYNTH_RATE} cursor={syntheticCursor} onTime={setSyntheticCursor} fileName="Vocalis-synthetic-voice.wav" />
        <p className="small muted">재생 위치에 따라 계산된 압력, 공기 흐름, 성문 개폐를 표시합니다.</p></div>
    </Card>}
    {currentTract && <div className="split equal">
      <Card title="성도 단면적" detail="성문으로부터의 거리 · CHIMERA 모델"><Plot label="성도 단면적" xUnit="cm" yUnit="cm²" series={[{ color: COLORS[0], points: currentTract.grid.map(cell => [cell.s, cell.area]) }]} /></Card>
      {telemetry && <Card title="성문 개폐" detail={'합성 샘플 · F0 ' + fmt(telemetry.f0) + ' Hz · 폐 압력 ' + fmt(telemetry.lung) + ' cmH₂O'}><Plot label="성문 개방 주기" yUnit="cm²" series={[{ color: COLORS[1], points: telemetry.glottal.map((size, i) => [i, size]) }]} /></Card>}
      {telemetry && <Card title="성도 음압" detail="셀별 RMS 압력"><Plot label="성도 압력" yUnit="Pa" series={[{ color: COLORS[1], points: telemetry.rms.map((value, i) => [i, value]) }]} /></Card>}
      {telemetry && <Card title="성도 공기 흐름" detail="셀별 부호 있는 유량"><Plot label="성도 유량" yUnit="" series={[{ color: COLORS[2], points: telemetry.flow.map((value, i) => [i, value]) }]} /></Card>}
    </div>}
    <Card title="발성 구성 요소" detail="음원이 생기고 공명하는 경로"><div className="panel-body small muted">
      폐와 기관은 공기와 압력을 공급합니다. 성대와 성문은 주기적 음원을 만듭니다. 인두와 구강은 공명을 형성하고, 혀·턱·입술은 단면을 조절합니다. 비강은 연구 모델에서 별도 분기이며 입술과 함께 방사 경로를 이룹니다.
    </div></Card>
  </>

  const physicsLab = () => <>
    <PageTitle label="Physics Lab" title="물리 시뮬레이션" detail="균일관의 정상파와 서로 다른 단면에서의 반사를 직접 계산합니다." />
    <div className="split">
      <Card title="관 설정" detail="1차원 교육용 FDTD · c = 343 m/s">
        <div className="panel-body">
          {([
            ['length', '성도 길이', 10, 25, 0.1, 'cm'], ['area1', '입사측 단면적', 0.3, 10, 0.1, 'cm²'],
            ['area2', '투과측 단면적', 0.3, 10, 0.1, 'cm²'], ['cells', '공간 격자 수', 24, 144, 8, '셀'], ['loss', '손실 계수', 0, 80, 1, 's⁻¹'],
          ] as const).map(([key, label, min, max, step, unit]) => <Slider key={key} label={label} min={min} max={max} step={step} unit={unit} value={session.settings[key]} onChange={value => {
            mutate({ settings: { ...session.settings, [key]: value } }); setPhysics(undefined); setWavePlaying(false)
          }} />)}
          <button className="button primary full" disabled={!canWork} onClick={() => run('physics', 'FDTD 계산', session.settings, value => { setSnapshot(0); setPhysics(value) })}><Activity size={17} />정상파 계산</button>
        </div>
      </Card>
      <div className="stack">
        <Card title="단면적과 반사" detail="R = (A₁ − A₂) / (A₁ + A₂)">
          <div className="panel-body"><div className="readout"><span>음압 반사 계수</span><strong>{fmt(reflectionValues.coefficient, 3)}</strong></div>
            <div className="energy"><i style={{ width: pct(reflectionValues.reflected) }} /></div><div className="energy-legend"><span>반사 {fmt(100 * reflectionValues.reflected)}%</span><span>투과 {fmt(100 * reflectionValues.transmitted)}%</span></div>
            <p className="small muted">손실 없는 경계에서의 에너지 비율입니다. Experiment C에서 수치 해와 비교할 수 있습니다.</p></div>
        </Card>
        <Card title="질량–용수철 성대" detail="f = √(k/m) / (2π)">
          <div className="panel-body"><Slider label="질량" min={0.02} max={0.8} step={0.01} value={mass} unit="g" onChange={setMass} />
            <Slider label="강성" min={1} max={400} step={1} value={stiffness} unit="N/m" onChange={setStiffness} />
            <div className="readout"><span>고유 진동수</span><strong>{fmt(oscillator(mass / 1000, stiffness))} Hz</strong></div></div>
        </Card>
      </div>
    </div>
    {physics && <>
      <Card title="정상파 시뮬레이션" detail={'Δx ' + fmt(physics.dx * 1000, 2) + ' mm · Δt ' + fmt(physics.dt * 1e6, 2) + ' μs · ' + fmt(physics.elapsed, 0) + ' ms'}
        action={<button className="button" onClick={() => setWavePlaying(value => !value)}>{wavePlaying ? '일시정지' : '파동 재생'}</button>}>
        <div className="panel-body">
          <Slider label="정규화된 시간 프레임" min={0} max={physics.snapshots.length - 1} step={1} value={snapshot} unit="" onChange={setSnapshot} />
          <Plot label="관의 위치별 모의 음압" yUnit="Pa" xUnit="cm" series={[{ color: COLORS[0], points: physics.snapshots[snapshot].map((p, i) => [100 * (i + 0.5) * physics.dx, p]) }]} />
          <p className="small muted">왼쪽에서 시작한 펄스의 진행파와 열린 오른쪽 끝의 반사파가 중첩됩니다.</p>
        </div>
      </Card>
      <div className="split equal">
        <Card title="공명 주파수" detail="fₙ = (2n − 1)c / (4L)"><Table rows={physics.predicted.map((f, i) => ({
          mode: i + 1, theory_Hz: f, FDTD_Hz: physics.measured[i], error_pct: physics.measured[i] === null ? null : Math.abs(1 - physics.measured[i]! / f) * 100,
        }))} /></Card>
        <Card title="계산 압력 스펙트럼" detail="관 내부 수신점 FFT"><Plot label="물리 시뮬레이션 압력 스펙트럼" xUnit="Hz" yUnit="dB" series={[{ color: COLORS[1], points: physics.spectrum.map((f, i) => [i * physics.binHz, f]) }]} /></Card>
      </div>
    </>}
  </>

  const analysisLab = () => <>
    <PageTitle label="Analysis Lab" title="음향 특징 분석" detail="음향 관측값과 물리 모델 추정값을 나누어 확인하세요." action={<button className="button" disabled={!analysis} onClick={() => download('Vocalis-analysis.json', JSON.stringify(analysis, null, 2), 'application/json')}><ArrowDownToLine size={16} />분석 JSON</button>} />
    {metricCards()}
    {analysis ? <>
      <div className="split equal">
        <Card title="기본 진동수와 억양" detail={(improvedAnalysis ? '정규화 자기상관' : 'YIN') + ' · 유성 프레임별 F0'}><Plot label="기본 진동수 궤적" xUnit="s" yUnit="Hz" series={[{ color: COLORS[0], points: analysis.frames.map(f => [f.time, f.f0]) }]} /></Card>
        <Card title="포먼트 추정" detail={(improvedAnalysis ? 'Burg LPC' : 'LPC') + ' · F1–F4 · 유성 프레임'}><Plot label="시간에 따른 포먼트" xUnit="s" yUnit="Hz" series={COLORS.map((color, i) => ({ color, dots: true, points: analysis.frames.map(f => [f.time, f.formants[i] ?? null]) }))} />
          <div className="legend">{COLORS.map((color, i) => <span key={color}><i style={{ backgroundColor: color }} /> F{i + 1}</span>)}</div></Card>
        <Card title="주파수 스펙트럼" detail="정규화된 프레임의 평균 FFT"><Plot label="전체 주파수 스펙트럼" xUnit="Hz" yUnit="dB" series={[{ color: COLORS[1], points: analysis.spectrum.map((level, i) => [i * RATE / 1024, level]) }]} /></Card>
        <Card title="강도와 리듬" detail="프레임 RMS · 활성 구간 기준"><Plot label="시간에 따른 상대 강도" xUnit="s" yUnit="dB" series={[{ color: COLORS[2], points: analysis.frames.map(f => [f.time, f.intensity]) }]} />
          <p className="panel-caption small muted">활동 구간 {analysis.segments.length}개 · {fmt(analysis.activityRate, 2)} 구간/초 · 음절 속도는 미측정</p></Card>
      </div>
      <div className="split equal">
        <Card title="측정값과 지원 범위" detail="측정 프레임 비율과 관측값 10–90백분위 · 신뢰구간과 별개">
          <Table rows={Object.entries({ 'F0 (Hz)': analysis.f0, ...Object.fromEntries(analysis.formants.map((m, i) => ['F' + (i + 1) + ' (Hz)', m])),
            'HNR (dB)': analysis.hnr, 'Jitter (%)': analysis.jitter, 'Shimmer (%)': analysis.shimmer, 'Tilt (dB/oct)': analysis.tilt }).map(([name, m]) => ({
            항목: name, 중앙값: m.value, 표본_범위: m.interval ? fmt(m.interval[0]) + ' – ' + fmt(m.interval[1]) : '—', 지원_비율: pct(m.support),
          }))} />
          <p className="panel-caption small muted">Jitter와 Shimmer는 연속 안정 발성에서만 계산합니다. 화자 분리와 음소 커버리지는 수동 검토가 필요합니다.</p>
        </Card>
        <Card title="배음 분석" detail="대표 F0의 정수배 주변 스펙트럼 레벨"><Plot label="배음 레벨" xUnit="Hz" yUnit="dB" series={[{ color: COLORS[0], dots: true, points: analysis.harmonics.map(h => [h.frequency, h.level]) }]} /></Card>
      </div>
      <Card title="발성 모델 역추정" detail="안정 유성 구간의 포먼트를 CHIMERA 성도 모델에 적합"
        action={<button className="button primary" disabled={!canWork || !target} onClick={() => { if (target) buildModel(target) }}><Activity size={16} />역추정 실행</button>}>
        <div className="panel-body">
          {!target && <p className="warning small">안정된 포먼트가 두 개 이상 필요합니다. 한 모음을 길게 발음한 녹음을 사용하세요.</p>}
          {!inverse && target && <p className="small muted">선택된 분석 구간 {fmt(target.start, 2)}–{fmt(target.end, 2)}초 · 포먼트 {target.frequencies.length}개</p>}
          {inverse && <>
            <dl className="data-list">
              {inverse.observation && <div><dt>{(inverse.calibration?.vowels ?? 0) > 1 ? '대표 분석 구간' : '선택된 분석 구간'}</dt><dd>{fmt(inverse.observation.start, 2)}–{fmt(inverse.observation.end, 2)}초 · 포먼트 {inverse.observation.frequencies.length}개</dd></div>}
              <div><dt>최적 후보</dt><dd>/{inverse.voice.vowel}/ · {fmt(inverse.tract.length, 2)} cm</dd></div>
              <div><dt>전달함수 포먼트 RMSE</dt><dd>{fmt(inverse.best.rmse)} Hz</dd></div>
              <div><dt>근접 후보의 길이 범위</dt><dd>{fmt(inverse.interval[0], 2)}–{fmt(inverse.interval[1], 2)} cm</dd></div>
              <div><dt>유효 후보 평가</dt><dd>{inverse.candidateCount}개 · {fmt(inverse.elapsed, 0)} ms</dd></div></dl>
            <Table rows={inverse.alternatives.map(row => ({ 모음: row.vowel, 혼합_계수: row.body, 턱_cm: row.jaw, 길이_cm: row.length, RMSE_Hz: row.rmse }))} />
            <p className="small muted">{(inverse.calibration?.vowels ?? 0) > 1
              ? '길이 범위는 여러 발성과 비슷하게 맞는 후보에서 계산합니다. 표의 RMSE는 각 후보의 대표 발성 구간에서 측정합니다.'
              : '길이 범위는 최적 오차 +100 Hz 이내인 모든 탐색 후보에서 계산합니다. 표에는 서로 다른 모양의 대표 후보를 표시합니다.'}</p>
            <div className="actions"><button className="button" onClick={() => { mutate({ voice: inverse.voice }); setSynthesis(undefined); navigate('anatomy') }}>모델을 Voice Anatomy에서 열기<ArrowRight size={16} /></button>
              {!session.demo && session.consent && <button className="button" onClick={() => navigate('transfer')}>이 모델로 목소리 변환<ArrowRightLeft size={16} /></button>}</div>
          </>}
        </div>
      </Card>
    </> : <Card title="분석 대기"><Empty text="Audio Lab에서 음성을 불러와 분석하세요." /></Card>}
  </>

  const experimentLab = () => {
    const descriptor = EXPERIMENTS.find(e => e.id === experiment)!
    const chartFields: Record<ExperimentId, [string, string[]]> = {
      A: ['seconds', ['F0_delta_Hz', 'F1_delta_Hz']], B: ['length_cm', ['ideal_Hz', 'FDTD_Hz']], C: ['transmitted_cm2', ['R_ideal', 'R_FDTD']],
      D: ['vowel', ['F1_Hz', 'F2_Hz', 'F3_Hz', 'F4_Hz']], E: ['noise', ['formant_RMSE_Hz']], F: ['cells', ['error_pct']], G: ['metric', ['observed', 'model']],
    }
    const [xKey, yKeys] = chartFields[experiment]
    const mixedUnits = experiment === 'G'
    const graphRows = result?.rows.filter(row => !mixedUnits || /^[F][0-4]$/.test(String(row.metric))) ?? []
    return <>
      <PageTitle label="Experiment Lab" title="자동 반복 실험" detail="연구 조건을 바꾸고 계산 결과를 표와 그래프로 비교하세요." />
      <div className="experiment-layout">
        <Card title="실험 목록" detail="A–G · 음향과 물리">
          <div className="experiment-menu">{EXPERIMENTS.map(item => <button key={item.id} aria-pressed={experiment === item.id} onClick={() => setExperiment(item.id)}><span>{item.id}</span><div>{item.name}<small>{session.results.filter(r => r.id === item.id).length}회 실행</small></div></button>)}</div>
        </Card>
        <div className="stack">
          <Card title={descriptor.name} detail={descriptor.description}>
            <div className="panel-body">
              <dl className="data-list"><div><dt>입력</dt><dd>{sourceLabel}</dd></div>
                <div><dt>조건</dt><dd>{fmt(session.settings.length)} cm · {session.settings.cells}셀 · F0 {session.voice.f0} Hz</dd></div></dl>
              <p className="small muted">관 조건은 Physics Lab, 합성 조건은 Voice Anatomy에서 조절할 수 있습니다.</p>
              <button className="button primary" disabled={!canWork || (experiment === 'G' && !session.samples)} onClick={() => run('experiment', '실험 ' + experiment + ' 계산', {
                id: experiment, voice: session.voice, settings: session.settings, samples: session.samples,
              }, value => setSession(s => ({ ...s, updated: new Date().toISOString(), results: [...s.results, value] })))}><FlaskConical size={17} />실험 실행</button>
            </div>
          </Card>
          <Card title="실험 결과" detail={result && date(result.time) + ' · ' + fmt(result.elapsed, 0) + ' ms'} action={result &&
            <div className="actions mini"><button className="button small-button" onClick={() => download('Vocalis-experiment-' + experiment + '.csv', csv(result), 'text/csv;charset=utf-8')}><ArrowDownToLine size={15} />CSV</button>
              <button className="button small-button" onClick={() => download('Vocalis-experiment-' + experiment + '.json', JSON.stringify(result, null, 2), 'application/json')}>JSON</button></div>}>
            {result ? <>
              <Plot label="실험 변수별 결과" series={yKeys.map((key, k) => ({ color: COLORS[k], dots: !['A', 'E'].includes(experiment),
                points: graphRows.map((row, i) => [typeof row[xKey] === 'number' ? row[xKey] as number : i + 1, typeof row[key] === 'number' ? row[key] as number : null]),
              }))} />
              <div className="legend">{yKeys.map((key, i) => <span key={key}><i style={{ backgroundColor: COLORS[i] }} />{key.replaceAll('_', ' ')}</span>)}</div>
              <Table rows={result.rows} /><p className="panel-caption small muted">{result.notes}</p>
            </> : <Empty text="실험을 실행하면 결과가 표시됩니다." />}
          </Card>
        </div>
      </div>
    </>
  }

  const reportMarkdown = () => {
    const data = sessionReport(session)
    return [
      '# Vocalis 연구보고서', '', '## 목적', '한정된 음성 구간에서 추정한 음향 지표를 물리적 성도 모델과 비교한다.', '',
      '## 세션', '- 이름 ' + session.name, '- 입력 ' + sourceLabel, '- 음성 사용 동의 ' + (session.consent ? '확인' : '개인 음성 미사용 또는 미확인'),
      '- 소프트웨어 ' + data.version, '- CHIMERA ' + data.chimeraRevision, '- 난수 시드 ' + data.seed, '- 실행 환경 ' + data.userAgent, '',
      '## 방법', '- 16 kHz 모노, DC 제거, 활동 구간 검출, 40 ms 분석창 / 20 ms 홉',
      ...(analysis ? ['- ' + (improvedAnalysis ? '정규화 자기상관 F0와 Burg LPC 포먼트' : 'YIN F0와 LPC 포먼트') + '. 표본 지원율과 10–90백분위를 함께 보고'] : []),
      '- 균일관 정상파 fₙ = (2n−1)c/(4L), 단면 경계 R = (A₁−A₂)/(A₁+A₂)',
      '- CHIMERA FDTD 성도 합성과 전달함수 공명. 후보 모델의 유효 길이와 포먼트 오차를 보고', '',
      '## 관측 결과', ...metrics.map(metric => '- ' + metric.name + ' ' + fmt(metric.value) + ' ' + metric.unit),
      ...(analysis?.warnings.map(text => '- ' + text) ?? []),
      ...(inverse ? ['', '## 역추정', '- 최적 모델 /' + inverse.voice.vowel + '/, ' + fmt(inverse.tract.length, 2) + ' cm, 포먼트 RMSE ' + fmt(inverse.best.rmse) + ' Hz',
        ...(inverse.observation ? ['- 분석 구간 ' + fmt(inverse.observation.start, 2) + '–' + fmt(inverse.observation.end, 2) + '초'] : [])] : []),
      '', '## 반복 실험', ...session.results.flatMap(r => {
        const columns = [...new Set(r.rows.flatMap(Object.keys))]
        return ['', '### ' + r.id + '. ' + EXPERIMENTS.find(e => e.id === r.id)!.name, r.notes, '', '- 실행 ' + date(r.time), '- 조건 `' + JSON.stringify(r.conditions) + '`', '',
          '| ' + columns.join(' | ') + ' |', '| ' + columns.map(() => '---').join(' | ') + ' |',
          ...r.rows.map(row => '| ' + columns.map(key => row[key] ?? '—').join(' | ') + ' |')]
      }), '', '## 한계', '여러 모델이 비슷한 공명을 만들 수 있다. 녹음 길이, 녹음 환경, 브라우저 디코더, 발음 내용에 따라 측정 결과가 달라진다.',
      '단일 세션에서는 20초의 충분성과 일반적인 화자 복원 정확도를 판단할 수 없다.', '',
    ].join('\n')
  }
  const reportLab = () => <>
    <PageTitle label="Research Report" title="연구보고서" detail="세션 조건과 관측 결과를 보관하고 재현에 필요한 데이터를 내보내세요." />
    <div className="split">
      <Card title={session.name || '이름 없는 세션'} detail={sourceLabel}>
        <div className="panel-body"><dl className="data-list"><div><dt>세션 생성</dt><dd>{date(session.created)}</dd></div><div><dt>음성 사용 동의</dt><dd>{session.consent ? '확인' : '미확인'}</dd></div>
          <div><dt>분석 구간</dt><dd>{analysis ? fmt(analysis.duration) + '초' : '—'}</dd></div><div><dt>실험 기록</dt><dd>{session.results.length}개</dd></div></dl>
          <div className="actions"><button className="button primary" onClick={() => download('Vocalis-research-report.md', reportMarkdown())}><ArrowDownToLine size={17} />보고서 MD</button>
            <button className="button" onClick={() => download('Vocalis-session.json', JSON.stringify(sessionReport(session), null, 2), 'application/json')}>세션 JSON</button>
            <button className="button" onClick={() => window.print()}>인쇄 / PDF</button></div>
        </div>
      </Card>
      <Card title="데이터 관리" detail="IndexedDB · 기기 내 보관">
        <div className="panel-body"><button className="button full" disabled={!canWork} onClick={() => void persist()}><Check size={15} />현재 세션 저장</button>
          <p className="small muted">저장하면 원본 및 전처리 샘플도 이 브라우저에 보관됩니다. 세션 JSON에는 오디오를 포함하지 않습니다.</p>
          <button className="button danger full" disabled={!canWork} onClick={() => setConfirmation('session')}><Trash2 size={15} />세션 전체 삭제</button></div>
      </Card>
    </div>
    <Card title="연구 방법 및 한계" detail="관측 지표와 모델 가정">
      <div className="panel-body report-body"><h3>음향 분석</h3><p>16 kHz 모노 신호에서 DC 성분을 제거하고 활동 구간을 검출합니다. 40 ms 창과 20 ms 홉으로 FFT와 STFT를 구합니다. {analysis && !improvedAnalysis ? '이 세션은 YIN으로 F0, LPC로 포먼트를 추정했습니다.' : '정규화 자기상관으로 F0, Burg LPC로 포먼트를 추정합니다.'}</p>
        <h3>물리 모델</h3><p>CHIMERA의 성문 음원과 성도 FDTD가 실험 음성을 계산합니다. 교육용 균일관은 fₙ = (2n−1)c/(4L), R = (A₁−A₂)/(A₁+A₂)로 수치 해를 검증합니다.</p>
        <h3>측정 및 비유일성</h3><p>LPC 포먼트는 혼합된 모음과 배음에 영향을 받습니다. 서로 다른 성도 후보가 같은 공명 범위를 설명할 수 있으므로 오차와 후보 범위를 함께 봅니다.</p>
        {analysis && <><h3>기본 진동수 관측 그래프</h3><Plot label="보고서 기본 진동수" xUnit="s" yUnit="Hz" series={[{ color: COLORS[0], points: analysis.frames.map(f => [f.time, f.f0]) }]} /></>}
        {session.results.map(r => <div key={r.id + r.time}><h3>실험 {r.id} · {EXPERIMENTS.find(e => e.id === r.id)?.name}</h3><p>{r.notes}</p><Table rows={r.rows} /></div>)}
      </div>
    </Card>
  </>

  const pages = { dashboard, audio: audioLab, transfer: transferLab, anatomy: anatomyLab, physics: physicsLab, analysis: analysisLab, experiments: experimentLab, report: reportLab }
  return <div className="app-shell">
    {mobile && <button className="scrim" aria-label="메뉴 닫기" onClick={() => setMobile(false)} />}
    <aside className={'sidebar' + (mobile ? ' visible' : '')}>
      <button className="brand" onClick={() => navigate('transfer')} aria-label="Vocalis 목소리 만들기">
        <span className="brand-icon"><AudioWaveform size={21} /></span><span><strong>Vocalis</strong><small>VOICE STUDIO</small></span>
      </button>
      <nav aria-label="Vocalis 메뉴">
        <button className={view === 'transfer' ? 'nav-active' : ''} aria-current={view === 'transfer' ? 'page' : undefined} onClick={() => navigate('transfer')}>
          <ArrowRightLeft size={18} /><span>Voice Studio<small>목소리 만들기</small></span>{view === 'transfer' && <i />}</button>
        <details className="studio-labs" open={view !== 'transfer'}>
          <summary>분석·실험 도구</summary>
          {NAV.filter(item => item.id !== 'transfer').map(({ id, title, caption, icon: Icon }) =>
            <button className={view === id ? 'nav-active' : ''} aria-current={view === id ? 'page' : undefined} key={id} onClick={() => navigate(id)}><Icon size={18} /><span>{title}<small>{caption}</small></span>{view === id && <i />}</button>)}
        </details>
      </nav>
      <div className="sidebar-bottom"><div className="local"><ShieldCheck size={17} /><div><strong>기기 내 분석</strong><small>음성 파일은 전송되지 않습니다</small></div></div><span>VOCALIS v0.1.0</span></div>
    </aside>
    <div className="workspace">
      <header className="topbar"><div><button className="icon-button menu-toggle" aria-label="메뉴" onClick={() => setMobile(value => !value)}><Menu size={21} /></button>
        <span className="breadcrumb">Workspace <i>/</i> <strong>{current.title}</strong></span></div>
        <div className="top-actions"><span className="local-status"><i className="green dot" />LOCAL PROCESSING</span>
          <button className="button small-button" disabled={!canWork} onClick={newSession}><Plus size={16} />새 목소리</button></div>
      </header>
      <main className="content">
        {busy && <div role="status" className="banner working"><Activity size={18} /><strong>{busy}</strong><progress max="1" value={progress || undefined} />
          {active.current && <button className="button small-button" onClick={stopJob}>중단</button>}</div>}
        {issue && <div role="alert" className="banner error"><CircleAlert size={18} /><span>{issue}</span><button className="icon-button" aria-label="오류 닫기" onClick={() => setIssue('')}><X size={16} /></button></div>}
        {notice && <div role="status" className="banner success"><Check size={18} /><span>{notice}</span><button className="icon-button" aria-label="알림 닫기" onClick={() => setNotice('')}><X size={16} /></button></div>}
        {pages[view]()}
      </main>
    </div>
    {confirmation && <div className="dialog-screen"><section className="dialog panel" role="alertdialog" aria-modal="true" aria-labelledby="confirm-title">
      <h2 id="confirm-title">{confirmation === 'audio' ? '원본 음성을 삭제할까요?' : '연구 세션을 삭제할까요?'}</h2>
      <p>{confirmation === 'audio' ? '원본과 전처리 샘플이 삭제됩니다. 분석 수치는 유지됩니다.' : '저장된 원본 음성, 분석 결과, 실험 기록이 삭제됩니다.'}</p>
      <div className="actions"><button autoFocus className="button" onClick={() => setConfirmation(null)}>취소</button><button className="button danger" onClick={() => void removal()}><Trash2 size={16} />삭제 확인</button></div>
    </section></div>}
  </div>
}

function PageTitle({ label, title, detail, action }: { label: string; title: string; detail: string; action?: React.ReactNode }) {
  return <header className="page-title"><div><span className="eyebrow"><Beaker size={14} />{label}</span><h1>{title}</h1><p>{detail}</p></div>{action}</header>
}
