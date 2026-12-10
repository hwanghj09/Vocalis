import { describe, expect, it } from 'vitest'
import anchors from '../src/engine/korean-style-anchors.json'
import atlas from '../src/engine/korean-style-atlas.json'
import { canSpeakWithKss, estimateKoreanBlend, estimateKoreanStyle } from '../src/engine/korean-style'
import { nativeResonanceCandidates } from '../src/engine/native-voice-resonance'
import { closestPitchStyle, supertonicPhrases } from '../src/engine/supertonic'

describe('reference-guided Korean synthesis', () => {
  it('uses a matching style without adding an unrelated preset', () => {
    const weights = estimateKoreanStyle(anchors[0])
    expect(weights).toEqual(anchors.map((_, i) => Number(i === 0)))
  })

  it('can represent a reference between two styles', () => {
    const reference = anchors[0].map((value, i) => 0.55 * value + 0.45 * anchors[7][i])
    const weights = estimateKoreanStyle(reference)!
    expect(weights[0]).toBeGreaterThan(0.4)
    expect(weights[7]).toBeGreaterThan(0.3)
    expect(weights.reduce((sum, weight) => sum + weight)).toBeCloseTo(1)
  })

  it('leaves unsupported and legacy references on the conversion path', () => {
    expect(estimateKoreanStyle(anchors[0].map(value => -value))).toBeUndefined()
    expect(estimateKoreanStyle([0, 1, 2])).toBeUndefined()
    expect(estimateKoreanStyle()).toBeUndefined()
  })

  it('can recover a blend from recorded mixed-style examples', () => {
    const pair = atlas.pairs.find(({ styles }) => styles[0] === 0 && styles[1] === 5)!
    const weights = estimateKoreanBlend(pair.points[0].features)!
    expect(weights[0]).toBeCloseTo(0.5)
    expect(weights[5]).toBeCloseTo(0.5)
    expect(weights.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1)
  })

  it('requires a matching voice and enough syllables for direct KSS synthesis', () => {
    const sentence = '오래 걸어왔더니 멀리 작은 마을이 하나 보입니다.'
    expect(canSpeakWithKss(sentence, atlas.mimic3)).toBe(true)
    expect(canSpeakWithKss('반갑습니다. 오늘은 만나서 정말 기분이 좋습니다.', atlas.mimic3)).toBe(false)
    expect(canSpeakWithKss(sentence, anchors[0])).toBe(false)
  })

  it('changes voiced resonance without changing the duration or silent margins', () => {
    const rate = 22050
    const source = Float32Array.from({ length: rate }, (_, i) => {
      if (i < 2000 || i >= rate - 2000) return 0
      const phase = 2 * Math.PI * 172 * i / rate
      return 0.11 * Math.sin(phase) + 0.07 * Math.sin(3 * phase) + 0.05 * Math.sin(5 * phase)
    })
    const candidates = [...nativeResonanceCandidates(source, rate)]
    expect(candidates).toHaveLength(4)
    for (const samples of candidates) {
      expect(samples.length).toBe(source.length)
      expect(samples.slice(0, 1200).every(value => value === 0)).toBe(true)
      expect(samples.slice(-1200).every(value => value === 0)).toBe(true)
      expect(samples.every(Number.isFinite)).toBe(true)
      expect(samples.some((value, i) => Math.abs(value - source[i]) > 0.01)).toBe(true)
    }
  })
})

describe('Korean phrase context', () => {
  it('chooses a preset near the reference pitch when no speaker embedding is available', () => {
    expect(closestPitchStyle(91)?.[6]).toBe(1)
    expect(closestPitchStyle(241)?.[1]).toBe(1)
    expect(closestPitchStyle(150)?.reduce((sum, weight) => sum + weight, 0)).toBe(1)
    expect(closestPitchStyle(NaN)).toBeUndefined()
  })

  it('keeps a short opening and its continuation in the same model context', () => {
    const text = '안녕하십니까. 오늘은 책을 읽어 볼까요?'
    expect(supertonicPhrases(text, true)).toEqual([text])
    expect(supertonicPhrases(text)).toEqual(['안녕하십니까.', '오늘은 책을 읽어 볼까요?'])
  })

  it('respects explicit breaks, questions and full sentences', () => {
    const text = '괜찮으세요? 네.\n잠시 쉬세요.\n도서관으로 돌아가는 길에 지난주 이야기를 들었습니다. 늦게 도착했지만 친구들은 골목 끝에서 계속 기다렸습니다.'
    expect(supertonicPhrases(text, true)).toEqual(supertonicPhrases(text))
  })

  it('keeps a short final sentence separate from a full opening sentence', () => {
    const text = '꽃잎을 밟지 말고 앞문을 닫아 주세요. 값을 보고 책을 골라요.'
    expect(supertonicPhrases(text, true)).toEqual(supertonicPhrases(text))
  })
})
