import { mean } from './analysis'

export const CHIMERA_REVISION = '9ce7771455630d616f29a4aa5cf1e152643ddb75'
export const SYNTH_RATE = 48000
export const VOWELS = ['a', 'i', 'u', 'e', 'o'] as const
export type Vowel = typeof VOWELS[number]
export type Voice = { body: number; vowel: Vowel; f0: number; pressure: number; nasal: number; jaw: number }
export const DEFAULT_VOICE: Voice = { body: 0.2, vowel: 'a', f0: 145, pressure: 7.2, nasal: 0, jaw: 0 }
export type Point = { x: number; y: number }
export type Tract = {
  length: number; outer: Point[]; inner: Point[]; tongue: Point[]; nasalCavity: Point[];
  glottis: Point; grid: { mid: Point; area: number; s: number; region: number }[]
}
type Transfer = { freqs: number[]; db: number[]; formants: number[] }
type Gesture = { t0: number; t1: number; rampIn: number; rampOut: number; strength: number; speed?: number; releaseHold?: number; tag?: number; targets: Record<string, number> }
type Fn = (...values: number[]) => number
type EngineExports = Record<string, Fn> & { memory: WebAssembly.Memory }
type Catalog = { neutral: Record<string, number>; articKeys: string[]; vowelTargets: Record<string, Record<string, { artic: Record<string, number> }>> }
type Telemetry = { time: number; f0: number; lung: number; areas: number[]; rms: number[]; flow: number[]; glottal: number[] }
export type Synthesis = { samples: Float32Array<ArrayBuffer>; telemetry: Telemetry[]; voice: Voice; tract: Tract; transfer: Transfer; elapsed: number }
export type SynthesisMode = 'vowel' | 'ipa' | 'song'
export type Inverse = { voice: Voice; tract: Tract; best: { rmse: number; formants: number[]; length: number }; alternatives: { body: number; vowel: Vowel; jaw: number; length: number; rmse: number }[]; interval: [number, number]; candidateCount: number; elapsed: number }

const bodyMix = (voice: Voice) => ({ female: voice.body, child: 0 })
const clamp = (x: number, low: number, high: number) => Math.min(high, Math.max(low, x))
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

  private articulation(voice: Voice) {
    const { neutral, vowelTargets, articKeys } = this.catalog
    const left = vowelTargets.male[voice.vowel]?.artic
    const right = vowelTargets.female[voice.vowel]?.artic
    if (!left || !right) throw new Error('지원하지 않는 모음입니다.')
    const settings = Object.fromEntries(articKeys.map(key => [key, (left[key] ?? neutral[key]) * (1 - voice.body) + (right[key] ?? neutral[key]) * voice.body]))
    settings.velum = voice.nasal
    settings.jaw = clamp(settings.jaw + voice.jaw, 0.12, 3)
    return settings
  }

  geometry(voice: Voice) {
    const { model } = this.call<{ model: number }>('model', { sampleRate: SYNTH_RATE, body: bodyMix(voice) })
    try {
      const args = { model, artic: this.articulation(voice) }
      return { tract: this.call<Tract>('frame', args), transfer: this.call<Transfer>('transfer', args) }
    } finally { this.call('dropModel', { model }) }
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

  synthesize(voice: Voice, mode: SynthesisMode = 'vowel', text = 'ma mi mu', seconds = 2): Synthesis {
    const start = performance.now()
    const { tract, transfer } = this.geometry(voice)
    const e = this.exports
    const handle = e.engine_new(SYNTH_RATE)
    let out: Float32Array<ArrayBuffer>
    const telemetry: Telemetry[] = []
    try {
      e.engine_set_body(handle, voice.body, 0)
      const pointer = e.engine_values(handle)
      const values = new Float64Array(e.memory.buffer, pointer, 32)
      values.fill(NaN)
      const artic = this.articulation(voice)
      this.catalog.articKeys.forEach((key, i) => { values[i] = artic[key] })
      e.engine_set_artic(handle, 1)
      const source = new Float64Array(e.memory.buffer, e.engine_values(handle), 32)
      source.fill(NaN)
      source[0] = voice.f0
      source[2] = voice.pressure
      source[7] = 0
      source[9] = 0
      e.engine_set_source(handle)
      let duration = clamp(seconds, 0.5, 6)
      if (mode === 'ipa') {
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
        telemetry.push(this.telemetry(handle))
      }
    } finally { e.engine_free(handle) }
    if (!out.every(Number.isFinite) || !out.some(sample => Math.abs(sample) > 1e-7)) throw new Error('CHIMERA가 유효한 합성 신호를 생성하지 못했습니다.')
    return { samples: out, telemetry, voice, tract, transfer, elapsed: performance.now() - start }
  }

  fit(target: number[], source: Voice): Inverse {
    if (target.length < 2 || !target.every(x => Number.isFinite(x) && x > 0)) throw new Error('신뢰할 수 있는 포먼트가 두 개 이상 필요합니다.')
    const start = performance.now()
    const results = []
    for (const vowel of VOWELS) for (const body of [0, 0.25, 0.5, 0.75, 1]) for (const jaw of [-0.18, 0, 0.18]) {
      const voice = { ...source, vowel, body, jaw }
      const { tract, transfer } = this.geometry(voice)
      const formants = transfer.formants.slice(0, target.length)
      if (formants.length !== target.length) continue
      const rmse = Math.sqrt(mean(formants.map((value, i) => (value - target[i]) ** 2)))
      results.push({ voice, formants, rmse, length: tract.length })
    }
    results.sort((a, b) => a.rmse - b.rmse)
    const best = results[0]
    if (!best) throw new Error('일치하는 모델 후보가 없습니다.')
    const near = results.filter(x => x.rmse <= best.rmse + 100)
    return { voice: best.voice, tract: this.geometry(best.voice).tract, best, alternatives: near.slice(0, 10).map(x => ({
      body: x.voice.body, vowel: x.voice.vowel, jaw: x.voice.jaw, length: x.length, rmse: x.rmse,
    })), interval: [Math.min(...near.map(x => x.length)), Math.max(...near.map(x => x.length))], candidateCount: results.length, elapsed: performance.now() - start }
  }
}
