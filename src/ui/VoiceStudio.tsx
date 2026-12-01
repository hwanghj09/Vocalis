import { useEffect, useMemo, useRef, useState } from 'react'
import { AudioLines, Box, Check, Mic, Square, Trash2, Type, Upload, Volume2 } from 'lucide-react'
import { RATE } from '../engine/analysis'
import { wav } from '../engine/audio'
import type { Inverse } from '../engine/chimera'
import { MAX_SPEECH_TEXT } from '../engine/speech-text'
import type { VoiceTransferResult } from '../engine/voice-transfer'
import { Profile, Tract3D } from './anatomy'
import { Card, fmt, Player } from './shared'

export type VoiceClip = { blob: Blob; name: string; duration: number }
type Input = {
  clip?: VoiceClip; consent: boolean; recording?: number; enabled: boolean; canStop: boolean
  onConsent: (consent: boolean) => void; onFile: (file: File) => void; onRecord: () => void; onStop: () => void
}
type Props = {
  reference: Input; speech: Input; model?: Inverse; pitch: number; pitchSteps: number
  preview?: VoiceClip; spoken?: VoiceClip; converted?: VoiceTransferResult; enabled: boolean; canBuild: boolean
  models: { id: string; name: string }[]; currentId: string
  onBuild: () => void; onPreview: () => void; onSpeak: (text: string) => void; onConvert: () => void
  onClearSpeech: () => void; onPitch: (steps: number) => void; onSave: () => void; onOpenModel: (id: string) => void
}

export const MODEL_RECORD_SECONDS = 20
const SCRIPT = [
  '아—, 에—, 이—, 오—, 우—.',
  '안녕하세요. 오늘은 제 목소리를 만들어 봅니다.',
  '바람이 부는 오후, 따뜻한 차를 마시며 창밖을 바라봅니다.',
  '오늘 하루도 기분 좋은 일만 가득하길 바랍니다.',
]
const SCRIPT_START = [0, 6, 10, 15]

function ClipPlayer({ clip, fileName, autoPlay = false }: { clip: VoiceClip; fileName?: string; autoPlay?: boolean }) {
  const [cursor, setCursor] = useState(0)
  useEffect(() => setCursor(0), [clip.blob])
  return <Player blob={clip.blob} duration={clip.duration} label={clip.name} cursor={cursor} onTime={setCursor} fileName={fileName} autoPlay={autoPlay} />
}

function InputControls({ input, reference = false }: { input: Input; reference?: boolean }) {
  const file = useRef<HTMLInputElement>(null)
  const label = reference ? '기준' : '내용'
  const unavailable = !input.enabled || !input.consent
  return <>
    <label className="consent"><input type="checkbox" checked={input.consent} disabled={!input.enabled} onChange={e => input.onConsent(e.target.checked)} />
      <span>{reference ? '이 목소리로 발성 모델을 만드는 데 동의받았습니다.' : '이 사람이 말한 음성을 목소리 변환에 사용하는 데 동의받았습니다.'}</span>
    </label>
    <input ref={file} aria-label={label + ' 음성 파일'} hidden type="file" accept=".wav,.mp3,.m4a,.flac,.ogg,.webm,audio/*" onChange={e => {
      const chosen = e.target.files?.[0]
      e.target.value = ''
      if (chosen) input.onFile(chosen)
    }} />
    <div className="actions">
      {input.recording === undefined
        ? <button className={reference ? 'button primary' : 'button'} disabled={unavailable} onClick={input.onRecord}>
          <Mic size={16} />{reference ? '내 목소리 녹음' : '내용 녹음'}</button>
        : <button className="button primary" disabled={!input.canStop} onClick={input.onStop}>
          <Square size={15} />{label} 녹음 종료 · {fmt(input.recording)}초</button>}
      <button className="button" disabled={unavailable} onClick={() => file.current?.click()}><Upload size={15} />{label} 파일 선택</button>
    </div>
    {input.clip && input.consent && <ClipPlayer clip={input.clip} />}
  </>
}

export function VoiceStudio(props: Props) {
  const { reference, speech, model, pitch, pitchSteps, preview, spoken, converted, enabled } = props
  const [mode, setMode] = useState<'text' | 'speech'>('text')
  const [text, setText] = useState('안녕하세요. 제 목소리로 읽어 드릴게요.')
  const [section, setSection] = useState(false)
  const currentLine = reference.recording === undefined ? -1 : SCRIPT_START.findLastIndex(start => reference.recording! >= start)
  const convertedClip = useMemo(() => converted && ({
    blob: wav(converted.samples, RATE, true), name: '변환된 합성 음성', duration: converted.samples.length / RATE,
  }), [converted])
  const rendered = mode === 'text' ? spoken : convertedClip

  return <>
    {props.models.length > 0 && <div className="studio-library">
      <label className="field"><span>저장한 목소리</span>
        <select value={props.models.some(item => item.id === props.currentId) ? props.currentId : ''} disabled={!enabled} onChange={event => props.onOpenModel(event.target.value)}>
          <option value="" disabled>목소리 불러오기</option>
          {props.models.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
      </label>
    </div>}
    <div className="studio-grid">
      <Card title="1. 내 목소리 녹음" detail="대본을 읽으면 발성 모델을 자동으로 만듭니다." action={<Mic size={19} className="orange-text" />}>
        <div className="panel-body">
          <div className="studio-script" aria-label="녹음 대본">
            <div className="studio-script-heading"><strong>녹음 대본</strong><small>약 {MODEL_RECORD_SECONDS}초</small></div>
            <p className="small muted">첫 줄은 모음마다 1초씩 길게 발음하세요.</p>
            {SCRIPT.map((line, index) => <p key={line} className={'script-line' + (currentLine === index ? ' current' : '')}>{line}</p>)}
            {reference.recording !== undefined && <progress aria-label="녹음 진행 시간" max={MODEL_RECORD_SECONDS} value={reference.recording} />}
          </div>
          <InputControls input={reference} reference />
          {props.canBuild && !model && <button className="button" onClick={props.onBuild}><Box size={16} />발성 모델 만들기</button>}
          {reference.enabled && reference.consent && reference.clip && !model && !props.canBuild
            && <p className="small warning">안정된 모음을 찾지 못했습니다. 대본의 첫 줄을 천천히 읽어 다시 녹음하세요.</p>}
        </div>
      </Card>
      <Card title="2. 발성 모델" detail={model ? '녹음에서 추정한 성도입니다. 드래그해 돌려보세요.' : '녹음이 끝나면 3D 모델이 표시됩니다.'} action={<Box size={19} className="teal-text" />}>
        {model ? <div className="panel-body">
          <div className="studio-model">{section ? <Profile tract={model.tract} /> : <Tract3D tract={model.tract} />}</div>
          <p className="valid-note"><Check size={14} />발성 모델 준비</p>
          <div className="actions">
            <button className="button" disabled={!enabled} onClick={props.onPreview}><Volume2 size={16} />모델 소리 듣기</button>
            <button className="button" onClick={() => setSection(value => !value)}>{section ? '3D 보기' : '측면 단면'}</button>
            <button className="button" disabled={!enabled} onClick={props.onSave}>목소리 저장</button>
          </div>
          {preview && <ClipPlayer clip={preview} autoPlay />}
          {model.best.rmse > 180 && <p className="small warning">목소리를 더 잘 맞추려면 대본의 모음을 길게 녹음해 보세요.</p>}
        </div> : <div className="studio-model-empty" aria-hidden="true"><Box size={42} /></div>}
      </Card>
      <Card title="3. 음성 만들기" detail="텍스트나 다른 녹음을 내 발성 모델로 재생합니다." action={<AudioLines size={19} className="teal-text" />}>
        <div className="panel-body">
          <div className="studio-mode" aria-label="음성 만드는 방식">
            <button className="button" aria-pressed={mode === 'text'} onClick={() => setMode('text')}><Type size={17} />텍스트로 말하기</button>
            <button className="button" aria-pressed={mode === 'speech'} onClick={() => setMode('speech')}><Mic size={16} />녹음 따라 말하기</button>
          </div>
          <label className="slider studio-pitch">
            <span>음높이 <strong>{model ? fmt(pitch, 0) + ' Hz' : '기준 모델 필요'}{pitchSteps ? ' · ' + (pitchSteps > 0 ? '+' : '') + pitchSteps + ' 반음' : ''}</strong></span>
            <input type="range" aria-label="음높이 조절" min="-12" max="12" step="1" value={pitchSteps} disabled={!model || !enabled} onChange={event => props.onPitch(Number(event.target.value))} />
          </label>
          {mode === 'text' ? <>
            <label className="field"><span className="studio-text-label">읽을 문장 <small>{text.length}/{MAX_SPEECH_TEXT}</small></span>
              <textarea rows={5} maxLength={MAX_SPEECH_TEXT} value={text} onChange={event => setText(event.target.value)} placeholder="한글이나 영어로 원하는 말을 적어 보세요." />
            </label>
            <button className="button primary full" disabled={!model || !enabled || !text.trim()} onClick={() => props.onSpeak(text)}><Volume2 size={17} />텍스트 음성 만들기</button>
          </> : <>
            <InputControls input={speech} />
            <p className="small muted">최대 60초까지 원래 말과 쉼을 유지하며 음높이와 공명 특성을 바꿉니다.</p>
            {speech.clip && <button className="button danger" disabled={!enabled} onClick={props.onClearSpeech}><Trash2 size={15} />내용 음성 지우기</button>}
            <button className="button primary full" disabled={!model || !enabled || !speech.clip || !speech.consent} onClick={props.onConvert}><AudioLines size={17} />기준 목소리로 변환</button>
          </>}
          {rendered && <div className="studio-result">
            <span className="chip orange-text">합성 음성</span>
            <ClipPlayer clip={rendered} fileName={mode === 'text' ? 'Vocalis-spoken-synthetic-voice.wav' : 'Vocalis-converted-synthetic-voice.wav'} />
          </div>}
        </div>
      </Card>
    </div>
  </>
}
