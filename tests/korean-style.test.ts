import { describe, expect, it } from 'vitest'
import anchors from '../src/engine/korean-style-anchors.json'
import { estimateKoreanStyle } from '../src/engine/korean-style'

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
})
