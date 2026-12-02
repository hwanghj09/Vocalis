import { Tensor } from 'onnxruntime-web/wasm'
import espeakModule from '@echogarden/espeak-ng-emscripten/espeak-ng.js?url'
import espeakData from '@echogarden/espeak-ng-emscripten/espeak-ng.data?url'
import { loadVoiceModel } from './voice-runtime'

export const KOREAN_SPEECH_RATE = 22050
const SENTENCES = /[^.!?…\n]+[.!?…\n]*/gu
const PAUSE = Math.round(KOREAN_SPEECH_RATE * 0.16)

type Phonemizer = {
  set_voice(language: string): number
  convert_to_phonemes(text: string, ipa: boolean): { ptr: number }
}
type ESpeak = {
  eSpeakNGWorker: new () => Phonemizer
  HEAPU8: Uint8Array
  _free(pointer: number): void
}

function phonemesFor(text: string, engine: ESpeak, voice: Phonemizer, vocabulary: Map<string, number>) {
  const { ptr } = voice.convert_to_phonemes(text, true)
  if (!ptr) return []
  try {
    const end = engine.HEAPU8.indexOf(0, ptr)
    const symbols = new TextDecoder().decode(engine.HEAPU8.subarray(ptr, end))
    return Array.from(symbols).flatMap(symbol => symbol === '_' ? [] : vocabulary.get(symbol) ?? [])
  } finally { engine._free(ptr) }
}

export async function makeKoreanSpeech(engineUrl: string, text: string, progress?: (fraction: number) => void) {
  const moduleUrl = new URL(espeakModule, import.meta.url).href
  const dataUrl = new URL(espeakData, import.meta.url).href
  const { default: create } = await import(/* @vite-ignore */ moduleUrl) as {
    default(options: { getPreloadedPackage: () => ArrayBuffer }): Promise<ESpeak>
  }
  const data = await fetch(dataUrl)
  if (!data.ok) throw new Error('한국어 발음 데이터를 불러올 수 없습니다.')
  const bytes = await data.arrayBuffer()
  const engine = await create({ getPreloadedPackage: () => bytes })
  const voice = new engine.eSpeakNGWorker()
  if (voice.set_voice('ko') !== 0) throw new Error('한국어 발음 모듈을 시작할 수 없습니다.')
  const phrases = Array.from(text.matchAll(SENTENCES), match => match[0].trim()).filter(Boolean)
  const tokens = await fetch(new URL('../voice-models/korean_vits_tokens.txt', engineUrl))
  if (!tokens.ok) throw new Error('한국어 발음 사전을 불러올 수 없습니다.')
  const vocabulary = new Map(Array.from((await tokens.text()).matchAll(/^(.) (\d+)\r?$/gmu), ([, symbol, id]) => [symbol, Number(id)]))
  const session = await loadVoiceModel(engineUrl, 'korean_vits_q8')
  const fragments: Float32Array[] = []
  let total = 0
  try {
    for (const [index, phrase] of phrases.entries()) {
      const phones = phonemesFor(phrase, engine, voice, vocabulary)
      if (!phones.some(id => id >= 11)) continue
      const ids = [1, 0, ...phones.flatMap(id => [id, 0]), 10, 0, 2, 0]
      const { output } = await session.run({
        input: new Tensor('int64', ids.map(BigInt), [1, ids.length]),
        input_lengths: new Tensor('int64', [BigInt(ids.length)], [1]),
        scales: new Tensor('float32', [0.55, 1, 0.6], [3]),
      })
      try {
        const signal = output.data
        if (!(signal instanceof Float32Array) || !signal.length || !signal.every(Number.isFinite)) {
          throw new Error('한국어 발음 음성을 만들 수 없습니다.')
        }
        fragments.push(new Float32Array(signal))
        total += signal.length + PAUSE
        if (total / KOREAN_SPEECH_RATE > 40) throw new Error('말할 내용이 깁니다. 문장을 나눠서 다시 시도하세요.')
      } finally { output.dispose() }
      progress?.((index + 1) / phrases.length)
    }
  } finally { await session.release() }

  if (!total) throw new Error('읽을 수 있는 한글을 입력하세요.')
  const result = new Float32Array(Math.max(total, Math.ceil(KOREAN_SPEECH_RATE / 2)))
  let at = 0
  for (const signal of fragments) {
    result.set(signal, at)
    at += signal.length + PAUSE
  }
  return result
}
