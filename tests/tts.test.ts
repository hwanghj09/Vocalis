import { readFile } from 'node:fs/promises'
import { gunzipSync } from 'node:zlib'
import { describe, expect, it } from 'vitest'
import { analyze } from '../src/engine/analysis'
import { resample } from '../src/engine/audio'
import { Chimera, DEFAULT_VOICE, SYNTH_RATE } from '../src/engine/chimera'
import { encodeKoreanVoice, normalizeSpeechText } from '../src/engine/speech-text'

describe('text speech', async () => {
  const { instance } = await WebAssembly.instantiate(new Uint8Array(await readFile('public/engine/chimera_wasm.wasm')).buffer)
  const engine = new Chimera(instance)

  it('normalizes Korean counts, dates, and decimals', () => {
    expect(normalizeSpeechText('3개를 주문하고 20명에게 알려요.')).toContain('세 개를')
    expect(normalizeSpeechText('3개를 주문하고 20명에게 알려요.')).toContain('스무 명에게')
    expect(normalizeSpeechText('10월에는 2.5%입니다.')).toMatch(/시월에는.*이 점 오 퍼센트/)
    expect(normalizeSpeechText('3시간 뒤에 만나요.')).toContain('세 시간')
    expect(normalizeSpeechText('2개월 동안 쉬어요.')).toContain('이 개월')
    expect(() => normalizeSpeechText('   ')).toThrow()
    expect(() => normalizeSpeechText('あいう')).toThrow('한글 또는 영어')
  })

  it('encodes Korean word boundaries and comma pauses in the format the voice was trained on', () => {
    const dictionary = new Map([[' ', 0], ['|', 3], ['.', 10], [',', 8], ['n', 22], ['ˈ', 6], ['e', 14], ['m', 21], ['u', 29]])
    expect(encodeKoreanVoice('n_ˈe | m_u', dictionary)).toEqual([1, 0, 22, 0, 6, 0, 14, 0, 8, 0, 5, 0, 21, 0, 29, 0, 5, 0, 10, 0, 5, 0, 2])
    expect(encodeKoreanVoice(' | ', dictionary)).toEqual([])
  })

  it('renders complete Korean sentences with the requested physical voice and pitch', () => {
    const voice = { ...DEFAULT_VOICE, body: 0.6, jaw: 0.12 }
    const text = '안녕하세요. 오늘도 만나서 반갑습니다.'
    const baseline = engine.speak({ ...voice, f0: 128 }, text)
    const raised = engine.speak({ ...voice, f0: 195 }, text)
    const short = engine.speak(voice, '반갑습니다.')
    expect(baseline.length).toBe(raised.length)
    expect(baseline.length / SYNTH_RATE).toBeGreaterThan(1.3)
    expect(short.length).toBeLessThan(baseline.length)
    expect(raised.every(Number.isFinite)).toBe(true)
    const before = analyze(resample(baseline, SYNTH_RATE))
    const after = analyze(resample(raised, SYNTH_RATE))
    expect(before.voiced).toBeGreaterThan(0.25)
    expect(after.voiced).toBeGreaterThan(0.25)
    expect(after.f0.value! - before.f0.value!).toBeGreaterThan(45)
  }, 30000)

  it('loads the packaged pronunciation dictionary for English and mixed text', async () => {
    const dictionary = gunzipSync(await readFile('public/engine/cmudict.txt.gz')).toString()
    const english = engine.speak(DEFAULT_VOICE, 'Good morning. Would you like some coffee?', dictionary)
    const mixed = engine.speak(DEFAULT_VOICE, '안녕하세요. Hello, Vocalis.')
    expect(english.length).toBeGreaterThan(SYNTH_RATE * 1.5)
    expect(mixed.length).toBeGreaterThan(SYNTH_RATE)
    expect(mixed.some(x => Math.abs(x) > 0.005)).toBe(true)
    expect(() => engine.speak(DEFAULT_VOICE, '...')).toThrow('읽을 수 있는')
  }, 30000)
})
