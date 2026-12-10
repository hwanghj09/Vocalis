import { mean } from './analysis'
import type { FormantGroup, FormantTarget } from './formant-target'
import { hasHangul, normalizeSpeechText } from './speech-text'
import { applySpeechTimbre, type TimedPhone, type TimbreProfile } from './timbre'
import type { CalibrationVowel, VowelArticulation } from './vowel-calibration'
import { plannedPitchScale, type SpeechProsody } from './prosody'
import type { SpeakerProfile } from './speaker-profile'

export const CHIMERA_REVISION = '9ce7771455630d616f29a4aa5cf1e152643ddb75'
export const SYNTH_RATE = 48000
export const VOWELS = ['a', 'i', 'u', 'e', 'o'] as const
export type Vowel = typeof VOWELS[number]
export type Voice = { body: number; vowel: Vowel; f0: number; pressure: number; nasal: number; jaw: number }
export type CalibrationVoice = Omit<Voice, 'vowel'> & { vowel: CalibrationVowel }
export const DEFAULT_VOICE: Voice = { body: 0.2, vowel: 'a', f0: 145, pressure: 7.2, nasal: 0, jaw: 0 }
export type TractControls = { tongue: number; lips: number; jaw: number; pitch: number }
export const NEUTRAL_CONTROLS: TractControls = { tongue: 0, lips: 0, jaw: 0, pitch: 0 }
export const tractPitch = (voice: Voice, semitones: number) => clamp(voice.f0 * 2 ** (semitones / 12), 60, 600)
export type Point = { x: number; y: number }
export type Tract = {
  length: number; outer: Point[]; inner: Point[]; tongue: Point[]; nasalCavity: Point[];
  glottis: Point; grid: { mid: Point; area: number; s: number; region: number }[]
}
type Transfer = { freqs: number[]; db: number[]; formants: number[] }
type ModelArgs = { model: number; artic: Record<string, number> }
type FitCandidate = { voice: Voice; formants: number[]; rmse: number }
type Calibration = { windows: number; vowels: number }
type ReferenceCandidate = FitCandidate & { score: number; observation: FormantTarget; calibration: Calibration }
type PeakPattern = { bands: number[]; values: number[]; scales: number[]; penalty: number }
type Gesture = { t0: number; t1: number; rampIn: number; rampOut: number; strength: number; speed?: number; releaseHold?: number; tag?: number; label?: string; targets: Record<string, number> }
type Segment = { ipa: string; stress?: number; wordEnd?: boolean }
type Syllable = { onset: Segment[]; nucleus: Segment; coda: Segment[]; wordEnd: boolean }
type Phrase = { segments: Segment[]; intonation?: 'statement' | 'question'; pause?: number }
type SpeechPlan = { end: number; gestures: Gesture[]; segments: TimedPhone[] }
type Fn = (...values: number[]) => number
type EngineExports = Record<string, Fn> & { memory: WebAssembly.Memory }
type Catalog = { neutral: Record<string, number>; articKeys: string[]; vowelTargets: Record<string, Record<string, { artic: Record<string, number> }>> }
type Telemetry = { time: number; f0: number; lung: number; areas: number[]; rms: number[]; flow: number[]; glottal: number[] }
export type Synthesis = { samples: Float32Array<ArrayBuffer>; telemetry: Telemetry[]; voice: Voice; tract: Tract; transfer: Transfer; elapsed: number }
export type SynthesisMode = 'vowel' | 'ipa' | 'song'
export type Inverse = { voice: Voice; tract: Tract; best: { rmse: number; formants: number[]; length: number }; alternatives: { body: number; vowel: Vowel; jaw: number; length: number; rmse: number }[]; interval: [number, number]; candidateCount: number; elapsed: number; observation?: FormantTarget; calibration?: Calibration; timbre?: TimbreProfile; timbreVersion?: number; prosody?: SpeechProsody | null; speaker?: SpeakerProfile }

const FIT_BODIES = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]
const FIT_JAWS = [-0.5, -0.36, -0.18, 0, 0.18, 0.36, 0.48, 0.6]
const FIT_SCALES = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125]
const OUTLIER_COST = 4
const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x))
const fitBody = (value: number) => Math.round(clamp(value, 0, 1) * 1000) / 1000
const fitJaw = (value: number) => Math.round(clamp(value, -0.5, 0.6) * 1000) / 1000
const formantRmse = (predicted: number[], observed: number[]) => Math.sqrt(mean(predicted.map((value, i) => (value - observed[i]) ** 2)))
const bodyMix = (voice: CalibrationVoice) => ({ female: voice.body, child: 0 })
let loading: Promise<Chimera> | undefined
export function getChimera(url: string) {
  loading ??= (async () => {
    const response = await fetch(url)
    if (!response.ok) throw new Error('CHIMERA 모듈이 없습니다. npm run engine을 먼저 실행하세요.')
    const { instance } = await WebAssembly.instantiate(await response.arrayBuffer())
    return new Chimera(instance)
  })().catch(error => { loading = undefined; throw error })
  return loading
}

export class Chimera {
  private exports: EngineExports
  private catalog: Catalog
  private encoder = new TextEncoder()
  private decoder = new TextDecoder()
  private fitFormants = new Map<string, number[]>()
  private dictionaryLoaded = false

  constructor(instance: WebAssembly.Instance) {
    this.exports = instance.exports as unknown as EngineExports
    if (this.exports.chimera_layout_version() !== 1 || this.exports.chimera_gesture_record_size() !== 272) throw new Error('CHIMERA ABI 버전이 일치하지 않습니다.')
    this.catalog = this.call('catalog')
  }

  private call<T>(fn: string, args: Record<string, unknown> = {}): T {
    const e = this.exports
    const bytes = this.encoder.encode(JSON.stringify({ fn, ...args }))
    const pointer = e.chimera_alloc(bytes.byteLength)
    let status: number
    try {
      new Uint8Array(e.memory.buffer, pointer, bytes.length).set(bytes)
      status = e.chimera_call(pointer, bytes.length)
    } finally { e.chimera_free(pointer, bytes.length) }
    const out = JSON.parse(this.decoder.decode(new Uint8Array(e.memory.buffer, e.chimera_result_ptr(), e.chimera_result_len())))
    if (status) throw new Error(String(out.error))
    return out
  }

  private articulation(voice: CalibrationVoice, adjustment?: VowelArticulation) {
    const { neutral, vowelTargets, articKeys } = this.catalog
    const left = vowelTargets.male[voice.vowel]?.artic
    const right = vowelTargets.female[voice.vowel]?.artic
    if (!left || !right) throw new Error('지원하지 않는 모음입니다.')
    const settings = Object.fromEntries(articKeys.map(key => [key, (left[key] ?? neutral[key]) * (1 - voice.body) + (right[key] ?? neutral[key]) * voice.body]))
    settings.velum = voice.nasal
    settings.jaw = clamp(settings.jaw + voice.jaw, 0.12, 3)
    if (adjustment) {
      settings.jaw = clamp(settings.jaw + adjustment.jaw, 0.12, 3)
      settings.tbX = clamp(settings.tbX + adjustment.tongue, 1, 12)
    }
    return settings
  }

  private withModel<T>(voice: CalibrationVoice, read: (args: ModelArgs) => T, adjustment?: VowelArticulation) {
    const { model } = this.call<{ model: number }>('model', { sampleRate: SYNTH_RATE, body: bodyMix(voice) })
    try { return read({ model, artic: this.articulation(voice, adjustment) }) }
    finally { this.call('dropModel', { model }) }
  }

  geometry(voice: CalibrationVoice, adjustment?: VowelArticulation) {
    return this.withModel(voice, args => ({
      tract: this.call<Tract>('frame', args), transfer: this.call<Transfer>('transfer', args),
    }), adjustment)
  }

  private controlledArticulation(voice: Voice, controls: TractControls) {
    const artic = this.articulation(voice)
    if (controls.tongue) {
      const tbX = clamp(artic.tbX + 1.15 * controls.tongue, 1, 4.8)
      artic.ttX = clamp(artic.ttX + 0.3 * (tbX - artic.tbX), 3.5, 8)
      artic.tbX = tbX
    }
    if (controls.jaw) {
      const jaw = clamp(artic.jaw + 0.7 * controls.jaw, 0.12, 2.6)
      const opening = jaw - artic.jaw
      artic.ttY = clamp(artic.ttY - 0.85 * opening, 5, 10.8)
      artic.lipAp = clamp(artic.lipAp + 0.65 * opening, 0.06, 2.4)
      artic.jaw = jaw
    }
    if (controls.lips) {
      artic.lipProt = clamp(artic.lipProt + 0.48 * controls.lips, -0.2, 1.5)
      artic.lipWidth = clamp(artic.lipWidth - 0.34 * controls.lips, 0, 1)
      artic.lipAp = clamp(artic.lipAp - 0.1 * controls.lips, 0.06, 2.4)
    }
    return artic
  }

  controlledTract(voice: Voice, controls: TractControls) {
    return this.withModel(voice, ({ model }) => this.call<Tract>('frame', { model, artic: this.controlledArticulation(voice, controls) }))
  }

  openSustainedVowel(voice: Voice, controls: TractControls, rate: number) {
    const e = this.exports
    const handle = e.engine_new(rate)
    const setPitch = (pitch: number) => this.setSteadySource(handle, tractPitch(voice, pitch), voice.pressure, true)
    // Apply the same tongue-tip target to the drawn frame and the sounding tract.
    const setArticulation = (pose: TractControls) => this.setEngineArticulation(handle, this.controlledArticulation(voice, pose), false)
    try {
      e.engine_set_body(handle, voice.body, 0)
      setArticulation(controls)
      setPitch(controls.pitch)
      e.engine_set_gate(handle, 1)
    } catch (error) {
      e.engine_free(handle)
      throw error
    }
    return {
      setArticulation, setPitch,
      render: (frames: number) => {
        const address = e.engine_render(handle, frames)
        return new Float32Array(e.memory.buffer, address, frames).slice()
      },
      close: () => { e.engine_free(handle) },
    }
  }

  private setEngineArticulation(handle: number, artic: Record<string, number>, tipFree = true) {
    const e = this.exports
    const values = new Float64Array(e.memory.buffer, e.engine_values(handle), 32)
    values.fill(NaN)
    this.catalog.articKeys.forEach((key, i) => { values[i] = artic[key] })
    e.engine_set_artic(handle, Number(tipFree))
  }

  private setSteadySource(handle: number, f0: number, pressure: number, expressive = false) {
    const e = this.exports
    const source = new Float64Array(e.memory.buffer, e.engine_values(handle), 32)
    source.fill(NaN)
    source[0] = f0
    source[2] = pressure
    source[7] = 0
    // Keep the center pitch and add the engine's low-amplitude physiological drift.
    source[9] = expressive ? 8 : 0
    if (expressive) {
      source[3] = 0.19
      source[11] = 0.15
    }
    e.engine_set_source(handle)
  }

  fitVowelArticulation(voice: CalibrationVoice, target: number[]): VowelArticulation | undefined {
    if (target.length < 2) return undefined
    return this.withModel(voice, ({ model, artic }) => {
      const tones = target.slice(0, 3)
      const scale = [65, 100, 190]
      const cache = new Map<string, number>()
      const score = ({ jaw, tongue }: VowelArticulation) => {
        const key = `${jaw}:${tongue}`
        const previous = cache.get(key)
        if (previous !== undefined) return previous
        const { formants } = this.call<Transfer>('transfer', { model, artic: {
          ...artic, jaw: clamp(artic.jaw + jaw, 0.12, 3), tbX: clamp(artic.tbX + tongue, 1, 12),
        } })
        const distance = formants.length < tones.length ? Infinity : tones.reduce((sum, hz, i) => {
          const error = ((formants[i] - hz) / Math.max(scale[i], hz * 0.042, voice.f0 * 0.32)) ** 2
          return sum + (i === 2 ? 0.4 * Math.min(4, error) : error)
        }, 0)
        const value = distance + 0.12 * (jaw / 0.45) ** 2 + 0.12 * (tongue / 0.78) ** 2
        cache.set(key, value)
        return value
      }
      let best = { jaw: 0, tongue: 0 }
      const baseline = score(best)
      if (!Number.isFinite(baseline) || baseline < 0.12) return undefined
      let loss = baseline
      for (const step of [1, 0.5, 0.25, 0.125]) {
        const center = best
        for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) {
          const next = {
            jaw: Math.round(1000 * clamp(center.jaw + 0.24 * step * y, -0.45, 0.45)) / 1000,
            tongue: Math.round(1000 * clamp(center.tongue + 0.42 * step * x, -0.78, 0.78)) / 1000,
          }
          const value = score(next)
          if (value < loss) { best = next; loss = value }
        }
      }
      return baseline - loss >= Math.max(0.08, 0.20 * baseline) ? best : undefined
    })
  }

  private modelFormants(voice: Voice) {
    const key = [voice.vowel, voice.body, voice.jaw, voice.nasal].join(':')
    let peaks = this.fitFormants.get(key)
    if (!peaks) {
      peaks = this.withModel(voice, args => this.call<Transfer>('transfer', args).formants)
      if (this.fitFormants.size >= 4096) this.fitFormants.clear()
      this.fitFormants.set(key, peaks)
    }
    return peaks
  }

  private schedule(handle: number, gestures: Gesture[]) {
    const e = this.exports
    if (gestures.length > 4000) throw new Error('발음 시퀀스가 너무 깁니다.')
    const view = new DataView(e.memory.buffer, e.engine_records(handle), gestures.length * 272)
    const keys = [...this.catalog.articKeys, 'abduction', 'closure', 'breath', 'f0', 'vibrato']
    for (const [i, g] of gestures.entries()) {
      const at = i * 272
      const values = [g.t0, g.t1, g.rampIn, g.rampOut, g.strength, g.speed, g.releaseHold, g.tag, ...keys.map(key => g.targets[key])]
      values.forEach((v, j) => view.setFloat64(at + 8 * j, v ?? NaN, true))
      view.setUint8(at + 240, 255)
    }
    e.engine_schedule(handle, gestures.length, 0, 1)
  }

  private telemetry(handle: number): Telemetry {
    const e = this.exports
    const pointer = e.engine_telemetry(handle)
    const header = new Float64Array(e.memory.buffer, pointer, 16)
    const cells = header[12] + header[13]
    const view = new Float64Array(e.memory.buffer, pointer + (16 + header[11]) * 8, cells * 3 + header[14])
    return { time: header[10], f0: header[3], lung: header[5], areas: Array.from(view.subarray(0, cells)), rms: Array.from(view.subarray(cells, 2 * cells)), flow: Array.from(view.subarray(2 * cells, 3 * cells)), glottal: Array.from(view.subarray(3 * cells)) }
  }

  speak(voice: Voice, text: string, dictionary = '', progress?: (fraction: number) => void, timbre?: TimbreProfile, prosody?: SpeechProsody | null, expressive = false) {
    const normalized = normalizeSpeechText(text)
    if (dictionary && !this.dictionaryLoaded) {
      this.call('g2pLoad', { text: dictionary })
      this.dictionaryLoaded = true
    }
    const korean = hasHangul(normalized)
    const phrases = korean ? this.koreanPhrases(normalized) : this.call<Phrase[]>('g2pPhrases', { text: normalized })
    if (!phrases.some(phrase => phrase.segments.length)) throw new Error('읽을 수 있는 한글 또는 영어 문장을 입력하세요.')
    const plan = this.call<SpeechPlan>('planPhrases', {
      phrases,
      options: { t0: 0.08, body: bodyMix(voice), f0: voice.f0, rate: korean ? 1.03 : 1, accent: korean ? 0.08 : 0.14, englishSpeech: !korean },
    })
    if (plan.end > 40) throw new Error('말할 내용이 깁니다. 문장을 나눠서 다시 시도하세요.')
    if (prosody) {
      const pitches = plan.gestures.filter(gesture => gesture.label === 'pitch' && gesture.targets.f0 > 0)
      const scale = plannedPitchScale(pitches.map(gesture => gesture.targets.f0), prosody)
      for (const gesture of pitches) {
        const offset = 12 * scale * Math.log2(gesture.targets.f0 / voice.f0)
        // Leave room for the sentence-ending rise or fall beyond the speaker's usual range.
        const bounded = clamp(offset, -prosody.lower - 2.5, prosody.upper + 2.5)
        gesture.targets.f0 = clamp(voice.f0 * 2 ** (bounded / 12), 60, 600)
      }
    }
    const vowels = new Set(plan.segments.filter(segment => segment.kind === 'vowel').map(segment => segment.ipa))
    for (const gesture of plan.gestures) {
      if (!gesture.label || !vowels.has(gesture.label)) continue
      const adjustment = timbre?.find(entry => entry.vowel === gesture.label)?.articulation
      if (Number.isFinite(gesture.targets.jaw)) {
        gesture.targets.jaw = clamp(gesture.targets.jaw + voice.jaw * 0.65 + (adjustment?.jaw ?? 0), 0.12, 3)
      }
      if (adjustment && Number.isFinite(gesture.targets.tbX)) {
        gesture.targets.tbX = clamp(gesture.targets.tbX + adjustment.tongue, 1, 12)
      }
    }
    const samples = this.render(voice, 'ipa', '', 2, { plan,
      progress: timbre?.length ? fraction => progress?.(0.84 * fraction) : progress }, undefined, expressive).samples
    return timbre?.length ? applySpeechTimbre(samples, SYNTH_RATE, plan.segments, timbre, fraction => progress?.(0.84 + 0.16 * fraction)) : samples
  }

  private koreanPhrases(text: string): Phrase[] {
    return [...text.matchAll(/([^.,!?;:\n…]+)([.,!?;:\n…]*)/g)].flatMap(([, words, delimiter]) => {
      const syllables = this.call<Syllable[]>('lyricsToSyllables', { text: words, lang: 'en' })
      let wordStart = true
      const segments = syllables.flatMap(syllable => {
        const phones = [...syllable.onset, { ...syllable.nucleus, stress: syllable.nucleus.stress ?? (wordStart ? 2 : 0) }, ...syllable.coda]
        wordStart = syllable.wordEnd
        phones[phones.length - 1] = { ...phones[phones.length - 1], wordEnd: syllable.wordEnd }
        return phones
      })
      return segments.length ? [{ segments, intonation: delimiter.includes('?') ? 'question' : 'statement', pause: /[.!?\n…]/.test(delimiter) ? 0.22 : 0.12 }] : []
    })
  }

  synthesize(voice: Voice, mode: SynthesisMode = 'vowel', text = 'ma mi mu', seconds = 2, adjustment?: VowelArticulation, expressive = false): Synthesis {
    return this.render(voice, mode, text, seconds, undefined, adjustment, expressive)
  }

  renderCalibrationVowel(voice: CalibrationVoice, seconds = 0.74, adjustment?: VowelArticulation) {
    return this.render(voice, 'vowel', '', seconds, undefined, adjustment).samples
  }

  private render<V extends CalibrationVoice>(voice: V, mode: SynthesisMode, text: string, seconds: number,
    speech?: { plan: SpeechPlan; progress?: (fraction: number) => void }, adjustment?: VowelArticulation, expressive = false) {
    const start = performance.now()
    const { tract, transfer } = this.geometry(voice, adjustment)
    const e = this.exports
    const handle = e.engine_new(SYNTH_RATE)
    let out: Float32Array<ArrayBuffer>
    const telemetry: Telemetry[] = []
    try {
      e.engine_set_body(handle, voice.body, 0)
      this.setEngineArticulation(handle, this.articulation(voice, adjustment))
      this.setSteadySource(handle, voice.f0, voice.pressure, expressive)
      let duration = clamp(seconds, 0.5, 6)
      if (speech) {
        this.schedule(handle, speech.plan.gestures)
        duration = Math.max(0.7, speech.plan.end + 0.42)
      } else if (mode === 'ipa') {
        const segments = this.call<unknown[]>('tokenizeIpa', { text: text.slice(0, 70) })
        if (!segments.length) throw new Error('지원하는 IPA 기호를 입력하세요.')
        const plan = this.call<{ end: number; gestures: Gesture[] }>('planUtterance', {
          segments, options: { t0: 0.08, body: bodyMix(voice), f0: voice.f0, englishSpeech: false },
        })
        this.schedule(handle, plan.gestures)
        duration = clamp(plan.end + 0.45, 0.7, 12)
      } else e.engine_set_gate(handle, 1)
      if (mode === 'song') duration = 3.2
      out = new Float32Array(Math.round(duration * SYNTH_RATE))
      const block = 960
      for (let i = 0; i < out.length; i += block) {
        if (mode === 'song') {
          const note = [0, 2, 4, 7, 4, 2, 0, 0][Math.floor(i / (SYNTH_RATE * 0.4))] ?? 0
          const patch = new Float64Array(e.memory.buffer, e.engine_values(handle), 32)
          patch.fill(NaN)
          patch[0] = clamp(voice.f0 * 2 ** (note / 12), 65, 500)
          e.engine_set_source(handle)
        }
        if (mode !== 'ipa' && i / SYNTH_RATE >= duration - 0.15) e.engine_set_gate(handle, 0)
        const n = Math.min(block, out.length - i)
        const address = e.engine_render(handle, n)
        out.set(new Float32Array(e.memory.buffer, address, n), i)
        if (speech) {
          if (i % (block * 18) === 0) speech.progress?.((i + n) / out.length)
        } else telemetry.push(this.telemetry(handle))
      }
    } finally { e.engine_free(handle) }
    if (!out.every(Number.isFinite) || !out.some(sample => Math.abs(sample) > 1e-7)) throw new Error('CHIMERA가 유효한 합성 신호를 생성하지 못했습니다.')
    return { samples: out, telemetry, voice, tract, transfer, elapsed: performance.now() - start }
  }

  fit(target: number[], source: Voice, progress?: (fraction: number) => void): Inverse {
    if (target.length < 2 || target.length > 5 || !target.every((x, i) => Number.isFinite(x) && x > (target[i - 1] ?? 0))) {
      throw new Error('주파수 순서대로 나열된 포먼트가 두 개 이상 필요합니다.')
    }
    const start = performance.now()
    const sampled = new Map<string, FitCandidate | null>()
    const evaluate = (vowel: Vowel, mix: number, opening: number) => {
      const body = fitBody(mix)
      const jaw = fitJaw(opening)
      const key = [vowel, body, jaw, source.nasal].join(':')
      const existing = sampled.get(key)
      if (existing !== undefined) return existing

      const voice = { ...source, vowel, body, jaw }
      const formants = this.modelFormants(voice).slice(0, target.length)
      const candidate = formants.length === target.length && formants.every(Number.isFinite)
        ? { voice, formants, rmse: formantRmse(formants, target) }
        : null
      sampled.set(key, candidate)
      return candidate
    }
    const ranked = () => [...sampled.values()].filter(candidate => candidate !== null).sort((a, b) => a.rmse - b.rmse)
    for (const vowel of VOWELS) for (const body of FIT_BODIES) for (const jaw of FIT_JAWS) {
      evaluate(vowel, body, jaw)
    }
    const coarse = ranked()
    if (!coarse.length) throw new Error('일치하는 모델 후보가 없습니다.')

    // A change of body size can change the airway discretization. Refine
    // multiple starting body sizes for plausible vowels to cross those breaks.
    const seeds = VOWELS.flatMap(vowel => {
      const starts: FitCandidate[] = []
      for (const candidate of coarse) {
        if (candidate.voice.vowel !== vowel) continue
        if (starts.length && candidate.rmse > coarse[0].rmse + 100) break
        if (starts.every(seed => seed.voice.body !== candidate.voice.body)) starts.push(candidate)
        if (starts.length === 3) break
      }
      return starts
    })
    progress?.(0.4)
    for (const [index, seed] of seeds.entries()) {
      let best = seed
      for (const scale of FIT_SCALES) {
        const { body, jaw, vowel } = best.voice
        for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) {
          const next = evaluate(vowel, body + x * 0.0625 * scale, jaw + y * 0.10 * scale)
          if (next && next.rmse < best.rmse) best = next
        }
      }
      progress?.(0.4 + 0.55 * (index + 1) / seeds.length)
    }

    const results = ranked()
    return this.summarizeFit(results[0], results.filter(candidate => candidate.rmse <= results[0].rmse + 100), results.length, start)
  }

  fitReference(groups: FormantGroup[], source: Voice, progress?: (fraction: number) => void): Inverse | undefined {
    const start = performance.now()
    const sampled = new Map<string, ReferenceCandidate | null>()
    const tolerances = [65, 95, 115, 170]
    const measured = groups.map(group => {
      const { frequencies } = group
      const indices = frequencies.map((_, i) => i)
      const pattern = (bands: number[], penalty: number): PeakPattern => ({
        bands, penalty, values: bands.map(index => frequencies[index]),
        scales: bands.map((index, band) => Math.max(tolerances[band], frequencies[index] * 0.045, group.observation.f0 * 0.3)),
      })
      const patterns = [pattern(indices, 0)]
      if (indices.length > 2 && frequencies[1] < 950) {
        // A strong source harmonic can add a pole below the first two tract resonances.
        if (frequencies[0] < 1.25 * group.observation.f0) patterns.push(pattern(indices.slice(1), 0.35))
        if (frequencies[1] - frequencies[0] < 1.8 * group.observation.f0) patterns.push(pattern(indices.filter(index => index !== 1), 0.35))
      }
      return { ...group, patterns }
    })
    const weight = groups.reduce((sum, group) => sum + group.weight, 0)
    const distance = (formants: number[], pattern: PeakPattern) => {
      if (formants.length < 2) return OUTLIER_COST
      const error = (i: number) => {
        if (i >= formants.length) return 4
        const residual = Math.abs(formants[i] - pattern.values[i]) / pattern.scales[i]
        return residual < 1 ? residual ** 2 : 2 * residual - 1
      }
      const lower = (error(0) + error(1)) / 2 + pattern.penalty
      if (lower >= OUTLIER_COST) return OUTLIER_COST
      // Higher peaks constrain the tract as well, but LPC can skip or add a peak.
      const third = pattern.values.length > 2 ? 0.4 * Math.min(3, error(2)) : 0
      const fourth = pattern.values.length > 3 ? 0.08 * Math.min(3, error(3)) : 0
      return lower + third + fourth
    }
    const evaluate = (mix: number, opening: number) => {
      const body = fitBody(mix), jaw = fitJaw(opening)
      const key = `${body}:${jaw}`
      const existing = sampled.get(key)
      if (existing !== undefined) return existing
      const prototypes = VOWELS.map(vowel => {
        const voice = { ...source, vowel, body, jaw }
        return { voice, formants: this.modelFormants(voice) }
      })

      let score = 0, windows = 0, exemplarCost = Infinity
      let exemplar: Omit<FitCandidate, 'rmse'> & { observation: FormantTarget } | undefined
      const vowels = new Set<Vowel>()
      for (const group of measured) {
        let bestCost = OUTLIER_COST
        let match: typeof prototypes[number] | undefined
        let bands = group.patterns[0].bands
        for (const prototype of prototypes) {
          for (const pattern of group.patterns) {
            const cost = distance(prototype.formants, pattern)
            if (cost < bestCost) { bestCost = cost; match = prototype; bands = pattern.bands }
          }
        }
        // Bound the influence of windows that match none of the reference vowels.
        score += group.weight * bestCost
        if (!match) continue
        windows += group.windows
        vowels.add(match.voice.vowel)
        const cost = bestCost + 0.15 * (4 - bands.length) / group.weight
        if (cost < exemplarCost) {
          exemplarCost = cost
          exemplar = { ...match, observation: { ...group.observation, frequencies: bands.map(index => group.observation.frequencies[index]) } }
        }
      }

      let candidate: ReferenceCandidate | null = null
      if (exemplar && vowels.size >= 2) {
        const formants = exemplar.formants.slice(0, exemplar.observation.frequencies.length)
        const frequencies = exemplar.observation.frequencies.slice(0, formants.length)
        // Across vowels, a large common jaw offset needs stronger acoustic evidence.
        candidate = { ...exemplar, formants, rmse: formantRmse(formants, frequencies), score: score / weight + 0.15 * jaw ** 2,
          observation: { ...exemplar.observation, frequencies }, calibration: { windows, vowels: vowels.size } }
      }
      sampled.set(key, candidate)
      return candidate
    }
    const ranked = () => [...sampled.values()].filter(candidate => candidate !== null).sort((a, b) => a.score - b.score)
    for (const body of FIT_BODIES) for (const jaw of FIT_JAWS) evaluate(body, jaw)
    const coarse = ranked()
    if (!coarse.length) return undefined

    const seeds: ReferenceCandidate[] = []
    for (const candidate of coarse) {
      if (seeds.every(seed => seed.voice.body !== candidate.voice.body)) seeds.push(candidate)
      if (seeds.length === 4) break
    }
    progress?.(0.4)
    for (const [index, seed] of seeds.entries()) {
      let best = seed
      for (const scale of FIT_SCALES) {
        const { body, jaw } = best.voice
        for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) {
          const next = evaluate(body + x * 0.0625 * scale, jaw + y * 0.10 * scale)
          if (next && next.score < best.score) best = next
        }
      }
      progress?.(0.4 + 0.6 * (index + 1) / seeds.length)
    }
    const results = ranked()
    const best = results[0]
    const nearby = results.filter(candidate => candidate.score <= best.score + 0.35)
    return { ...this.summarizeFit(best, nearby, results.length, start), observation: best.observation, calibration: best.calibration }
  }

  private summarizeFit(best: FitCandidate, nearby: FitCandidate[], candidateCount: number, start: number): Inverse {
    const separated = (a: Voice, b: Voice) => a.vowel !== b.vowel || Math.abs(a.body - b.body) >= 0.10 || Math.abs(a.jaw - b.jaw) >= 0.14
    const tract = this.withModel(best.voice, args => this.call<Tract>('frame', args))
    const alternatives: Inverse['alternatives'] = []
    const displayed: Voice[] = []
    let minLength = tract.length, maxLength = tract.length
    for (const candidate of nearby) {
      const { body, vowel, jaw } = candidate.voice
      const length = candidate === best ? tract.length
        : this.withModel(candidate.voice, args => this.call<Tract>('frame', args).length)
      minLength = Math.min(minLength, length)
      maxLength = Math.max(maxLength, length)
      if (alternatives.length < 10 && displayed.every(voice => separated(voice, candidate.voice))) {
        displayed.push(candidate.voice)
        alternatives.push({ body, vowel, jaw, length, rmse: candidate.rmse })
      }
    }
    return { voice: best.voice, tract, best: { rmse: best.rmse, formants: best.formants, length: tract.length },
      alternatives, interval: [minLength, maxLength], candidateCount, elapsed: performance.now() - start }
  }
}
