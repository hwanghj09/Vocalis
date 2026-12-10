import { useEffect, useRef, useState } from 'react'
import { ArrowDownToLine, AudioLines, Box, Check, ChevronLeft, ChevronRight, Mic, Square, Trash2, Type, Upload, Volume2 } from 'lucide-react'
import { MAX_INPUT_SECONDS, MAX_REFERENCE_SECONDS } from '../engine/audio'
import type { Inverse } from '../engine/chimera'
import type { GeneratedVoice } from '../engine/jobs'
import { download } from '../engine/sessions'
import { MAX_SPEECH_TEXT } from '../engine/speech-text'
import { RECORDING_VOWELS } from '../engine/vowel-calibration'
import { Profile, Tract3D } from './anatomy'
import { LiveTract } from './LiveTract'
import { Card, fmt, Player } from './shared'

export type VoiceClip = { blob: Blob; name: string; duration: number; cleaned?: Blob; method?: GeneratedVoice['method'];
  pronunciation?: GeneratedVoice['pronunciation'] }
type Input = {
  clip?: VoiceClip; consent: boolean; recording?: number; enabled: boolean; canStop: boolean
  onConsent: (consent: boolean) => void; onFile: (file: File) => void; onRecord: () => void; onStop: () => void
}
type Props = {
  reference: Input; speech: Input; model?: Inverse; wasm: string; pitch: number; pitchSteps: number
  preview?: VoiceClip; spoken?: VoiceClip; converted?: VoiceClip; enabled: boolean; canBuild: boolean
  promptLine?: number; onPromptLine: (line: number) => void
  models: { id: string; name: string }[]; currentId: string
  onBuild: () => void; onPreview: () => void; onSpeak: (text: string) => void; onConvert: () => void
  onClearSpeech: () => void; onPitch: (steps: number) => void; onSave: () => void; onOpenModel: (id: string) => void
}

const SCRIPT = [
  RECORDING_VOWELS.map(({ name }) => name + '—').join(', ') + '.',
  '안녕하세요. 오늘은 제 목소리를 만들어 봅니다.',
  '바람이 부는 오후, 따뜻한 차를 마시며 창밖을 바라봅니다.',
  '오늘 하루도 기분 좋은 일만 가득하길 바랍니다.',
  '어제는 친구와 작은 빵집에 들러 갓 구운 호두빵을 샀어요.',
  '푸른 숲을 지나 맑은 계곡물에 두 손을 담가 보았습니다.',
  '지도를 펴 보니, 우리가 찾던 우체국은 길 건너편에 있었어요.',
  '주말에 책을 빌리러 갈까요? 저녁엔 새로 생긴 식당에 가고 싶어요.',
  '굵은 빗방울이 지붕을 두드리자 강아지가 귀를 쫑긋 세웠습니다.',
  '서두르지 않고 가방에 수건과 물병을 챙겨 천천히 언덕을 올랐어요.',
  '노을이 진 뒤에는 둥근 달과 반짝이는 별이 하나둘 모습을 드러냈습니다.',
]

function synthesisLabel(method?: GeneratedVoice['method']) {
  if (method === 'neural') return '녹음 기반 합성'
  if (method === 'preset') return '신경망 합성 · 기본 음색'
  return '물리 모델 합성'
}

function ClipPlayer({ clip, fileName, autoPlay = false }: { clip: VoiceClip; fileName?: string; autoPlay?: boolean }) {
  const [cursor, setCursor] = useState(0)
  useEffect(() => setCursor(0), [clip.blob])
  return <Player blob={clip.blob} duration={clip.duration} label={clip.name} cursor={cursor} onTime={setCursor} fileName={fileName} autoPlay={autoPlay} />
}

function RecordedClip({ clip, reference }: { clip: VoiceClip; reference: boolean }) {
  const [original, setOriginal] = useState(false)
  useEffect(() => setOriginal(false), [clip.blob, clip.cleaned])
  const cleaned = clip.cleaned
  if (!cleaned) return <ClipPlayer clip={clip} />
  return <div className="studio-recorded-clip" role="group" aria-label={reference ? '기준 녹음 음원' : '내용 녹음 음원'}>
    <div className="actions studio-clip-switch">
      <button className="button small-button" aria-pressed={!original} onClick={() => setOriginal(false)}>잡음 제거</button>
      <button className="button small-button" aria-pressed={original} onClick={() => setOriginal(true)}>원본</button>
    </div>
    <ClipPlayer key={original ? 'original' : 'cleaned'} clip={original ? clip : { ...clip, blob: cleaned }} />
    <button className="button small-button" onClick={() => download(`Vocalis-${reference ? 'reference' : 'speech'}-cleaned.wav`, cleaned)}>
      <ArrowDownToLine size={15} />잡음 제거 WAV 저장
    </button>
  </div>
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
          <Square size={15} />{reference ? '녹음 끝내기' : `내용 녹음 종료 · ${fmt(input.recording)}초`}</button>}
      <button className="button" disabled={unavailable} onClick={() => file.current?.click()}><Upload size={15} />{label} 파일 선택</button>
    </div>
    {input.clip && input.consent && <RecordedClip clip={input.clip} reference={reference} />}
  </>
}

export function VoiceStudio(props: Props) {
  const { reference, speech, model, pitch, pitchSteps, preview, spoken, converted, enabled, promptLine } = props
  const [mode, setMode] = useState<'text' | 'speech' | 'tract'>('text')
  const [text, setText] = useState('안녕하세요. 제 목소리로 읽어 드릴게요.')
  const [section, setSection] = useState(false)
  const script = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const list = script.current
    const line = list?.querySelector<HTMLElement>('[aria-current="step"]')
    if (!list || !line) return
    if (line.offsetTop < list.scrollTop) list.scrollTop = line.offsetTop
    else if (line.offsetTop + line.offsetHeight > list.scrollTop + list.clientHeight) {
      list.scrollTop = line.offsetTop + line.offsetHeight - list.clientHeight
    }
  }, [promptLine])
  const rendered = mode === 'text' ? spoken : converted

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
      <Card title="1. 내 목소리 녹음" detail="배경 잡음을 줄인 녹음으로 발성 모델을 만듭니다." action={<Mic size={19} className="orange-text" />}>
        <div className="panel-body">
          <div className="studio-script" aria-label="녹음 대본">
            <div className="studio-script-heading"><strong>녹음 대본</strong>
              {reference.recording === undefined ? <small>최대 {MAX_REFERENCE_SECONDS}초</small>
                : <output role="timer" aria-label="녹음 시간">{fmt(reference.recording)}초</output>}</div>
            <p className="small muted">첫 줄의 모음을 1–2초씩 내고 사이에 잠깐 쉬세요. 문장은 평소 속도와 억양으로 읽으세요. 40–90초를 권장합니다.</p>
            <div className="studio-script-lines" ref={script} role="region" aria-label="대본 문장" tabIndex={0}>
              {SCRIPT.map((line, index) => <p key={line} aria-current={promptLine === index ? 'step' : undefined}
                className={'script-line' + (promptLine === index ? ' current' : '')}>{line}</p>)}
            </div>
            {promptLine !== undefined && <div className="studio-script-nav">
              <button className="button" disabled={!reference.canStop || promptLine === 0} onClick={() => props.onPromptLine(promptLine - 1)}><ChevronLeft size={15} />이전</button>
              <small>{promptLine + 1}/{SCRIPT.length}</small>
              <button className="button" disabled={!reference.canStop || promptLine === SCRIPT.length - 1} onClick={() => props.onPromptLine(promptLine + 1)}>다음 문장<ChevronRight size={15} /></button>
            </div>}
          </div>
          <InputControls input={reference} reference />
          {props.canBuild && <button className="button" onClick={props.onBuild}><Box size={16} />{model ? '녹음으로 모델 다시 맞추기' : '발성 모델 만들기'}</button>}
          {reference.enabled && reference.consent && reference.clip && !model && !props.canBuild
            && <p className="small warning">안정된 모음을 찾지 못했습니다. 대본의 첫 줄을 천천히 읽어 다시 녹음하세요.</p>}
        </div>
      </Card>
      <Card title="2. 발성 모델" detail={model ? '녹음에서 추정한 성도입니다. 드래그해 돌려보세요.' : '녹음이 끝나면 3D 모델이 표시됩니다.'} action={<Box size={19} className="teal-text" />}>
        {model ? <div className="panel-body">
          <div className="studio-model">{section ? <Profile tract={model.tract} /> : <Tract3D tract={model.tract} />}</div>
          <p className="valid-note"><Check size={14} />발성 모델 준비</p>
          {model.speaker && <p className="small muted">녹음 음색 모델 준비</p>}
          {model.timbre?.length ? <p className="small muted">녹음 음색 반영 · 모음 {model.timbre.length}종{model.prosody && ' · 말할 때의 음높이 변화 반영'}</p>
            : model.calibration && model.calibration.vowels > 1 && <p className="small muted">모음 {model.calibration.vowels}종 · 안정된 발성 구간 {model.calibration.windows}개 반영</p>}
          <div className="actions">
            <button className="button" disabled={!enabled} onClick={props.onPreview}><Volume2 size={16} />모델 소리 듣기</button>
            <button className="button" onClick={() => setSection(value => !value)}>{section ? '3D 보기' : '측면 단면'}</button>
            <button className="button" disabled={!enabled} onClick={props.onSave}>목소리 저장</button>
          </div>
          {preview && <><p className="small muted">{synthesisLabel(preview.method)}</p><ClipPlayer clip={preview} autoPlay /></>}
          {model.calibration?.vowels === 1 && <p className="small muted">다른 모음도 또렷하게 발음하면 여러 구간으로 목소리를 맞출 수 있습니다.</p>}
        </div> : <div className="studio-model-empty" aria-hidden="true"><Box size={42} /></div>}
      </Card>
      <Card title="3. 음성 만들기" action={<AudioLines size={19} className="teal-text" />}>
        <div className="panel-body">
          <div className="studio-mode" aria-label="음성 만드는 방식">
            <button className="button" aria-pressed={mode === 'text'} onClick={() => setMode('text')}><Type size={17} />텍스트로 말하기</button>
            <button className="button" aria-pressed={mode === 'speech'} onClick={() => setMode('speech')}><Mic size={16} />녹음 따라 말하기</button>
            <button className="button" aria-pressed={mode === 'tract'} onClick={() => setMode('tract')}><AudioLines size={16} />내 발성기관으로 말하기</button>
          </div>
          {mode === 'tract' ? (model
            ? <LiveTract key={props.currentId} model={model} wasm={props.wasm} enabled={enabled} />
            : <p className="small muted">기준 음성을 녹음하거나 저장한 목소리를 불러오세요.</p>) : <>
            <label className="slider studio-pitch">
              <span>음높이 <strong>{model ? fmt(pitch, 0) + ' Hz' : '기준 모델 필요'}{pitchSteps ? ' · ' + (pitchSteps > 0 ? '+' : '') + pitchSteps + ' 반음' : ''}</strong></span>
              <input type="range" aria-label="음높이 조절" min="-12" max="12" step="1" value={pitchSteps} disabled={!model || !enabled} onChange={event => props.onPitch(Number(event.target.value))} />
            </label>
            {mode === 'text' ? <>
              <label className="field"><span className="studio-text-label">읽을 문장 <small>{text.length}/{MAX_SPEECH_TEXT}</small></span>
                <textarea rows={5} maxLength={MAX_SPEECH_TEXT} value={text} onChange={event => setText(event.target.value)} placeholder="한글이나 영어로 원하는 말을 적어 보세요." />
              </label>
              <button className="button primary full" disabled={!model || !enabled || !text.trim()} onClick={() => props.onSpeak(text)}><Volume2 size={17} />텍스트 음성 만들기</button>
              <p className="small muted">한국어 합성에는 <a href={import.meta.env.BASE_URL + 'licenses/supertonic-3.txt'} target="_blank" rel="noreferrer">모델 이용 조건</a>이 적용됩니다.</p>
            </> : <>
              <InputControls input={speech} />
              <p className="small muted">최대 {MAX_INPUT_SECONDS}초까지 원래 말과 쉼을 유지하며 음높이와 공명 특성을 바꿉니다.</p>
              {speech.clip && <button className="button danger" disabled={!enabled} onClick={props.onClearSpeech}><Trash2 size={15} />내용 음성 지우기</button>}
              <button className="button primary full" disabled={!model || !enabled || !speech.clip || !speech.consent} onClick={props.onConvert}><AudioLines size={17} />기준 목소리로 변환</button>
            </>}
            {rendered && <div className="studio-result" data-pronunciation={rendered.pronunciation}>
              <span className="chip orange-text">{synthesisLabel(rendered.method)}</span>
              <ClipPlayer clip={rendered} fileName={mode === 'text' ? 'Vocalis-spoken-synthetic-voice.wav' : 'Vocalis-converted-synthetic-voice.wav'} />
            </div>}
          </>}
        </div>
      </Card>
    </div>
  </>
}
