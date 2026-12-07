import anchors from './korean-style-anchors.json'
import { preservesSpeechDetail } from './consonant-detail'
import { validVoiceprint, voiceSimilarity, type SpeakerProfile } from './speaker-profile'
import { measureSpeaker } from './speaker-verifier'
import { planSpeechPitch } from './speech-pitch'
import { makeSupertonicSpeech, SUPERTONIC_SPEECH_RATE } from './supertonic'
import { matchVoiceBalance } from './voice-balance'
import { loadVoiceModel } from './voice-runtime'

export function estimateKoreanStyle(voiceprint?: number[]) {
  if (!validVoiceprint(voiceprint)) return undefined
  const matches = anchors.map(anchor => voiceSimilarity(anchor, voiceprint))
  const best = matches.indexOf(Math.max(...matches))
  const weights: number[] = matches.map((_, i) => Number(i === best))
  let likeness = matches[best], second = -1, mix = 0
  // Fit a blend of two styles, with a margin for the nonlinearity of synthesized speech.
  for (const [other, anchor] of anchors.entries()) {
    if (other === best) continue
    const agreement = voiceSimilarity(anchors[best], anchor)
    for (const fraction of [0.2, 0.3, 0.4, 0.5]) {
      const first = 1 - fraction
      const norm = Math.sqrt(first * first + fraction * fraction + 2 * first * fraction * agreement)
      const predicted = (first * matches[best] + fraction * matches[other]) / norm - 0.025
      if (predicted > likeness) { likeness = predicted; second = other; mix = fraction }
    }
  }
  if (likeness < 0.74) return undefined
  if (second !== -1) { weights[best] = 1 - mix; weights[second] = mix }
  return weights
}

export async function speakWithKoreanStyle(wasm: string, text: string, speaker: SpeakerProfile, steps: number,
  progress: (fraction: number) => void) {
  const { voiceprint } = speaker
  if (!validVoiceprint(voiceprint)) return undefined
  const weights = estimateKoreanStyle(voiceprint)
  if (!weights) return undefined
  const wave = await makeSupertonicSpeech(wasm, text, progress, weights)
  const rate = SUPERTONIC_SPEECH_RATE
  const colored = matchVoiceBalance(wave, rate, speaker.balance, 0.35)
  const balanced = preservesSpeechDetail(wave, colored, rate) ? colored : wave
  const session = await loadVoiceModel(wasm, 'campplus_q8')
  try {
    const score = async (samples: Float32Array) => voiceSimilarity((await measureSpeaker(session, samples, rate)).voiceprint, voiceprint)
    const windows = Math.ceil(wave.length / (rate * 4.4))
    for (let i = 0; i < windows; i++) {
      const start = Math.round(i * balanced.length / windows), end = Math.round((i + 1) * balanced.length / windows)
      if (await score(balanced.subarray(start, end)) < 0.64) return undefined
    }
  } finally { await session.release() }
  const adjusted = planSpeechPitch(balanced, rate, steps, undefined, [])()
  const peak = adjusted.reduce((value, sample) => Math.max(value, Math.abs(sample)), 0)
  const samples = peak > 0.98 ? adjusted.map(value => value * (0.98 / peak)) : adjusted
  return { samples, rate }
}
