import { Tensor, type InferenceSession } from 'onnxruntime-web/wasm'
import { loadVoiceModel } from './voice-runtime'
import { resample } from './audio'
import { hasHangul, hasLatin } from './speech-text'

const RATE = 44100
export const SUPERTONIC_SPEECH_RATE = 22050
const CHUNK = 3072
const CHANNELS = 144
const STEPS = 8
export const DEFAULT_KOREAN_STYLE = 4
export const KOREAN_STYLES = 10
// Median voiced pitch measured on two synthetic Korean calibration sentences
// for each of the ten styles in the pinned Supertonic 3 bank.
const STYLE_PITCH = [213.76, 238.35, 169.83, 195.84, 160.89, 138.96, 91.81, 105.69, 119.32, 86.33]

export function closestPitchStyle(f0: number) {
  if (!Number.isFinite(f0) || f0 <= 0) return undefined
  const distance = STYLE_PITCH.map(value => Math.abs(Math.log2(value / f0)))
  const best = distance.indexOf(Math.min(...distance))
  return STYLE_PITCH.map((_, index) => Number(index === best))
}

const PAUSE = Math.round(0.18 * SUPERTONIC_SPEECH_RATE)

const syllables = (text: string) => text.match(/[가-힣]/gu)?.length ?? 0

export function supertonicPhrases(text: string, connectShort = false) {
  const sentences = text.split('\n').flatMap(paragraph => {
    const parts = paragraph.match(/[^.!?…]+[.!?…]*/gu)?.map(part => part.trim()).filter(Boolean) ?? []
    if (!connectShort) return parts
    const groups: string[] = []
    for (const part of parts) {
      const previous = groups.at(-1)
      // Give a brief opening phrase context without joining full sentences or questions.
      if (previous && previous.endsWith('.') && syllables(previous) <= 6
        && syllables(previous) + syllables(part) <= 20) {
        groups[groups.length - 1] += ' ' + part
      } else groups.push(part)
    }
    return groups
  })
  return sentences.flatMap(sentence => {
    const pieces: string[] = []
    let line = ''
    for (const word of sentence.trim().split(/\s+/u)) {
      if (line.length + word.length > 90 && line) {
        pieces.push(line)
        line = word
      } else line += (line ? ' ' : '') + word
    }
    if (line) pieces.push(line)
    return pieces
  })
}

async function asset(engineUrl: string, name: string) {
  const response = await fetch(new URL('../voice-models/supertonic/' + name, engineUrl))
  if (!response.ok) throw new Error('한국어 음성 모델을 불러올 수 없습니다.')
  return response.arrayBuffer()
}

function styleTensors(bytes: ArrayBuffer, weights: readonly number[]) {
  const ttlSize = 50 * 256, dpSize = 8 * 16, count = KOREAN_STYLES
  if (bytes.byteLength !== 48 + 4 * count * (ttlSize + dpSize)) throw new Error('한국어 발화 설정을 읽을 수 없습니다.')
  const compose = (offset: number, size: number) => {
    const values = new Float32Array(size)
    for (const [id, weight] of weights.entries()) {
      if (!weight) continue
      const preset = new Float32Array(bytes, offset + id * size * 4, size)
      for (let i = 0; i < size; i++) values[i] += weight * preset[i]
    }
    return values
  }
  const ttl = new Tensor('float32', compose(48, ttlSize), [1, 50, 256])
  const dp = new Tensor('float32', compose(48 + count * ttlSize * 4, dpSize), [1, 8, 16])
  return { ttl, dp }
}

function textTensors(phrase: string, indexer: Int32Array) {
  const text = phrase.normalize('NFKD').replace(/[“”]/g, '"').replace(/[‘’]/g, "'").replace(/[‐‑–—]/g, '-')
  const sentence = /[.!?…]$/u.test(text) ? text : text + '.'
  const lang = hasHangul(phrase) ? hasLatin(phrase) ? 'na' : 'ko' : 'en'
  const ids = Array.from('<' + lang + '>' + sentence + '</' + lang + '>').flatMap(symbol => {
    const id = indexer[symbol.codePointAt(0)!] ?? -1
    if (id >= 0) return [BigInt(id)]
    if (/\p{Letter}/u.test(symbol)) throw new Error('한국어 발음 모델에서 해당 글자를 읽을 수 없습니다.')
    return []
  })
  return {
    text_ids: new Tensor('int64', ids, [1, ids.length]),
    text_mask: ones([1, 1, ids.length], ids.length),
  }
}

function ones(shape: number[], length: number) {
  return new Tensor('float32', new Float32Array(length).fill(1), shape)
}

function noise(length: number) {
  let state = 493829
  const uniform = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return (state + 1) / 4294967297
  }
  const data = new Float32Array(length)
  for (let i = 0; i < length; i += 2) {
    const r = Math.sqrt(-2 * Math.log(uniform())), phase = 2 * Math.PI * uniform()
    data[i] = r * Math.cos(phase)
    data[i + 1] = r * Math.sin(phase)
  }
  return data
}

export async function makeSupertonicSpeech(engineUrl: string, text: string, progress?: (fraction: number) => void,
  styleWeights?: readonly number[], connectShort = false) {
  const phrases = supertonicPhrases(text, connectShort)
  if (!phrases.length) throw new Error('읽을 수 있는 한글을 입력하세요.')
  const [index, styles] = await Promise.all([asset(engineUrl, 'unicode_indexer.bin'), asset(engineUrl, 'voice.bin')])
  const indexer = new Int32Array(index)
  const style = styleTensors(styles, styleWeights ?? Array.from({ length: KOREAN_STYLES }, (_, id) => Number(id === DEFAULT_KOREAN_STYLE)))
  const sessions: InferenceSession[] = []
  const load = async (name: string) => {
    const session = await loadVoiceModel(engineUrl, 'supertonic/' + name + '.int8')
    sessions.push(session)
    return session
  }

  const fragments: Float32Array[] = []
  let total = 0
  try {
    const durationModel = await load('duration_predictor')
    const encoder = await load('text_encoder')
    const estimator = await load('vector_estimator')
    const vocoder = await load('vocoder')
    for (const [i, phrase] of phrases.entries()) {
      const input = textTensors(phrase, indexer)
      const { duration } = await durationModel.run({ ...input, style_dp: style.dp })
      const length = Math.floor(Number(duration.data[0]) * RATE)
      duration.dispose()
      if (length <= 0 || !Number.isFinite(length) || total + length / 2 > 40 * SUPERTONIC_SPEECH_RATE) throw new Error('발화 길이가 너무 깁니다.')
      const count = Math.ceil(length / CHUNK)
      const shape = [1, CHANNELS, count]
      const { text_emb } = await encoder.run({ ...input, style_ttl: style.ttl })
      let latent: Tensor = new Tensor('float32', noise(CHANNELS * count), shape)
      try {
        const latent_mask = ones([1, 1, count], count)
        const total_step = new Tensor('float32', [STEPS], [1])
        for (let step = 0; step < STEPS; step++) {
          const { denoised_latent } = await estimator.run({
            noisy_latent: latent, text_emb, style_ttl: style.ttl, text_mask: input.text_mask,
            latent_mask, current_step: new Tensor('float32', [step], [1]), total_step,
          })
          latent.dispose()
          latent = denoised_latent
        }
        const { wav_tts } = await vocoder.run({ latent })
        try {
          if (!(wav_tts.data instanceof Float32Array) || !wav_tts.data.every(Number.isFinite)) throw new Error('한국어 음성을 생성할 수 없습니다.')
          const audio = resample(wav_tts.data.subarray(0, length), RATE, SUPERTONIC_SPEECH_RATE)
          fragments.push(audio)
          total += audio.length + PAUSE
        } finally { wav_tts.dispose() }
      } finally {
        latent.dispose()
        text_emb.dispose()
      }
      progress?.((i + 1) / phrases.length)
    }
  } finally {
    for (const session of sessions.reverse()) await session.release()
  }
  const audio = new Float32Array(Math.max(SUPERTONIC_SPEECH_RATE / 2, total - PAUSE))
  let position = 0
  for (const fragment of fragments) {
    audio.set(fragment, position)
    position += fragment.length + PAUSE
  }
  return audio
}
