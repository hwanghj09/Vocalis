import anchors from './korean-style-anchors.json'
import atlas from './korean-style-atlas.json'
import { preservesSpeechDetail } from './consonant-detail'
import { nativeResonanceCandidates } from './native-voice-resonance'
import { validVoiceprint, voiceSimilarity, type SpeakerProfile } from './speaker-profile'
import { measureSpeaker } from './speaker-verifier'
import { planSpeechPitch } from './speech-pitch'
import { makeSupertonicSpeech, SUPERTONIC_SPEECH_RATE } from './supertonic'
import { matchVoiceBalance } from './voice-balance'
import { loadVoiceModel } from './voice-runtime'
import type { InferenceSession } from 'onnxruntime-web/wasm'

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

export function estimateKoreanBlend(voiceprint: number[], previous?: number[]) {
  let best: number[] | undefined
  let likeness = 0.75
  const singleMatches = anchors.map(anchor => voiceSimilarity(anchor, voiceprint))
  for (const { styles: [left, right], points } of atlas.pairs) {
    const path = [
      { mix: 0, features: anchors[left], likeness: singleMatches[left] },
      ...points.map(point => ({ ...point, likeness: voiceSimilarity(point.features, voiceprint) })),
      { mix: 1, features: anchors[right], likeness: singleMatches[right] },
    ]
    // Acoustic identities between two presets can change abruptly. Interpolate between measured blends.
    for (let i = 1; i < path.length; i++) {
      const a = path[i - 1], b = path[i]
      const agreement = voiceSimilarity(a.features, b.features)
      for (const amount of [0.25, 0.5, 0.75, 1]) {
        const mix = a.mix + amount * (b.mix - a.mix)
        if (mix < 0.18 || mix > 0.82) continue
        const prior = 1 - amount
        const norm = Math.sqrt(prior * prior + amount * amount + 2 * prior * amount * agreement)
        const uncertainty = 0.36 * (b.mix - a.mix) * amount * prior
        const predicted = (prior * a.likeness + amount * b.likeness) / norm - uncertainty
        if (predicted <= likeness) continue
        const weights = anchors.map((_, id) => id === left ? 1 - mix : id === right ? mix : 0)
        if (previous && weights.reduce((sum, weight, id) => sum + Math.abs(weight - previous[id]), 0) < 0.18) continue
        best = weights
        likeness = predicted
      }
    }
  }
  return best
}

export function canSpeakWithKss(text: string, voiceprint: number[]) {
  if (voiceSimilarity(atlas.mimic3, voiceprint) < 0.78) return false
  const clauses = text.match(/[^.!?…\n]+/gu)?.map(clause => clause.match(/[가-힣]/gu)?.length ?? 0) ?? []
  // The VITS model often drops or repeats syllables in brief clauses.
  return clauses.length > 0 && clauses.every(length => length >= 10)
}

async function voiceMatch(session: InferenceSession, wave: Float32Array, rate: number, voiceprint: number[]) {
  const windows = Math.ceil(wave.length / (rate * 4.4))
  let minimum = 1, total = 0
  for (let i = 0; i < windows; i++) {
    const start = Math.round(i * wave.length / windows), end = Math.round((i + 1) * wave.length / windows)
    const measured = await measureSpeaker(session, wave.subarray(start, end), rate)
    const likeness = voiceSimilarity(measured.voiceprint, voiceprint)
    minimum = Math.min(minimum, likeness)
    total += likeness
  }
  return { minimum, mean: total / windows }
}

async function verifiedStyle(session: InferenceSession, wave: Float32Array<ArrayBuffer>, rate: number,
  speaker: SpeakerProfile, voiceprint: number[], adaptResonance = false) {
  const colored = matchVoiceBalance(wave, rate, speaker.balance, 0.35)
  const balanced = preservesSpeechDetail(wave, colored, rate) ? colored : wave
  const baseline = await voiceMatch(session, balanced, rate, voiceprint)
  let best = balanced, score = baseline
  if (adaptResonance) for (const candidate of nativeResonanceCandidates(balanced, rate)) {
    if (!preservesSpeechDetail(wave, candidate, rate)) continue
    const trial = await voiceMatch(session, candidate, rate, voiceprint)
    if (trial.minimum < Math.max(0.64, baseline.minimum - 0.015) || trial.mean < baseline.mean + 0.028 || trial.mean <= score.mean) continue
    best = candidate
    score = trial
  }
  return score.minimum >= 0.64 ? best : undefined
}

export async function speakWithKoreanStyle(wasm: string, text: string, speaker: SpeakerProfile, steps: number,
  progress: (fraction: number) => void) {
  const { voiceprint } = speaker
  if (!validVoiceprint(voiceprint)) return undefined
  const weights = estimateKoreanStyle(voiceprint)
  const alternate = estimateKoreanBlend(voiceprint, weights)
  const styles = [weights, alternate].filter(style => style !== undefined)
  const kss = canSpeakWithKss(text, voiceprint)
  if (!kss && !styles.length) return undefined

  const session = await loadVoiceModel(wasm, 'campplus_q8')
  let balanced: Float32Array<ArrayBuffer> | undefined
  let rate = SUPERTONIC_SPEECH_RATE
  let pronunciation: 'korean-supertonic' | 'korean-vits' = 'korean-supertonic'
  const attempts = styles.length + Number(kss)
  try {
    if (kss) {
      const { makeKoreanSpeech, KOREAN_SPEECH_RATE } = await import('./korean-speech')
      const wave = await makeKoreanSpeech(wasm, text, fraction => progress(fraction / attempts))
      balanced = await verifiedStyle(session, wave, KOREAN_SPEECH_RATE, speaker, voiceprint, voiceSimilarity(atlas.mimic3, voiceprint) < 0.92)
      if (balanced) { rate = KOREAN_SPEECH_RATE; pronunciation = 'korean-vits' }
    }
    for (const [index, style] of styles.entries()) {
      if (balanced) break
      const wave = await makeSupertonicSpeech(wasm, text, fraction => progress((Number(kss) + index + fraction) / attempts), style)
      balanced = await verifiedStyle(session, wave, rate, speaker, voiceprint)
    }
  } finally { await session.release() }
  if (!balanced) return undefined
  const adjusted = planSpeechPitch(balanced, rate, steps, undefined, [])()
  const peak = adjusted.reduce((value, sample) => Math.max(value, Math.abs(sample)), 0)
  const samples = peak > 0.98 ? adjusted.map(value => value * (0.98 / peak)) : adjusted
  return { samples, rate, pronunciation }
}
