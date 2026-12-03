import { Tensor, type InferenceSession } from 'onnxruntime-web/wasm'
import { RATE } from './analysis'
import { resample } from './audio'
import { SPEAKER_MEL_BANDS, speakerFilterbank } from './speaker-fbank'
import { meanVoice, VERIFY_CHANNELS, voiceSimilarity, type VoiceExample } from './speaker-profile'

export async function measureSpeaker(session: InferenceSession, signal: Float32Array, rate: number) {
  const { features, frames } = speakerFilterbank(rate === RATE ? signal : resample(signal, rate))
  const { embedding } = await session.run({ x: new Tensor('float32', features, [1, frames, SPEAKER_MEL_BANDS]) })
  try {
    const values = embedding.data
    if (!(values instanceof Float32Array) || values.length !== VERIFY_CHANNELS || !values.every(Number.isFinite)) {
      throw new Error('화자 유사도를 측정할 수 없습니다.')
    }
    const norm = Math.hypot(...values)
    if (norm < 0.001) throw new Error('화자 유사도를 측정할 수 없습니다.')
    return { voiceprint: values.map(value => value / norm), features }
  } finally { embedding.dispose() }
}

export async function makeVoiceprint(session: InferenceSession, clips: { signal: Float32Array; weight: number }[], rate: number) {
  const spoken = clips.filter(({ signal }) => signal.length >= rate * 1.1)
  const count = Math.min(spoken.length, 4)
  const examples: VoiceExample[] = []
  for (let i = 0; i < count; i++) {
    const { signal, weight } = spoken[Math.floor((i + 0.5) * spoken.length / count)]
    const { voiceprint } = await measureSpeaker(session, signal, rate)
    examples.push({ values: voiceprint, weight })
  }
  return examples.length ? meanVoice(examples, true) : undefined
}

export type SpeakerMatch = { target: number; source: number; articulation: number }

export function compareSpeaker(candidate: Float32Array, target: number[], source: number[], articulation: number): SpeakerMatch {
  return { target: voiceSimilarity(candidate, target), source: voiceSimilarity(candidate, source), articulation }
}

export function acceptsSpeakerMatch(before: SpeakerMatch[], after: SpeakerMatch[]) {
  let gain = 0, spill = 0
  for (let i = 0; i < before.length; i++) {
    const improvement = after[i].target - before[i].target
    if (improvement < -0.025 || after[i].articulation < before[i].articulation - 0.018) return false
    gain += improvement
    spill += after[i].source - before[i].source
  }
  const minimum = before.length === 1 ? 0.04 : 0.025
  return gain >= minimum * before.length && gain - 0.4 * spill >= minimum * before.length
}
