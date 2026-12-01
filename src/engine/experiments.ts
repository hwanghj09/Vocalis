import { ANALYSIS_METHOD, analyze, DURATIONS, mean, RATE, spectralDistance } from './analysis'
import { demo, resample } from './audio'
import { type Chimera, DEFAULT_VOICE, type Voice, SYNTH_RATE, VOWELS } from './chimera'
import { selectFormantTarget } from './formant-target'
import { fitTube, reflectionExperiment, simulate } from './physics'

export const EXPERIMENTS = [
  { id: 'A', name: '입력 길이와 분석 안정성', description: '동일한 입력의 5·10·20·40·60초 구간을 비교합니다.' },
  { id: 'B', name: '관 길이와 정상파', description: '닫힌 관–열린 관의 이론 공명과 FDTD 결과를 비교합니다.' },
  { id: 'C', name: '단면적과 음압 반사', description: '관의 경계에서 반사 계수와 에너지 비율을 구합니다.' },
  { id: 'D', name: '모음과 성도 구조', description: '동일한 F0에서 다섯 모음의 전달함수 공명을 비교합니다.' },
  { id: 'E', name: '알려진 모델 역추정', description: '설정값이 알려진 합성 음성과 잡음 조건에서 복원 오차를 측정합니다.' },
  { id: 'F', name: '격자와 계산 해상도', description: '공간 격자와 시간 간격에 따른 오차와 계산 시간을 측정합니다.' },
  { id: 'G', name: '입력 음성 모델 비교', description: '입력과 적합 모델의 F0·포먼트·스펙트럼을 비교합니다.' },
] as const
export type ExperimentId = typeof EXPERIMENTS[number]['id']
export type Result = { id: ExperimentId; time: string; conditions: Record<string, unknown>; rows: Record<string, number | string | null>[]; notes: string; elapsed: number }
export type Settings = { length: number; cells: number; area1: number; area2: number; loss: number }
export const DEFAULT_PHYSICS: Settings = { length: 17.2, cells: 64, area1: 4, area2: 1, loss: 4 }

export function experiment(
  id: ExperimentId, voice: Voice, settings: Settings, engine: Chimera | undefined, audio: Float32Array | undefined,
  report: (fraction: number) => void,
): Result {
  const start = performance.now()
  const length = settings.length / 100
  const synth = (v: Voice) => resample(engine!.synthesize(v).samples, SYNTH_RATE, RATE)
  const conditions: Result['conditions'] = { voice, settings, sampleRateHz: RATE, seed: 2026, input: audio ? 'session' : 'synthetic-demo' }
  if (['A', 'E', 'G'].includes(id)) conditions.analysisMethod = ANALYSIS_METHOD
  let rows: Result['rows'] = []
  let notes = ''
  report(0.04)
  if (id === 'A') {
    const data = audio ?? demo()
    const supported = DURATIONS.filter(d => d * RATE <= data.length)
    const baseline = analyze(data, supported.at(-1) ?? data.length / RATE)
    conditions.referenceSeconds = baseline.duration
    rows = DURATIONS.map((d, i) => {
      report(i / DURATIONS.length)
      if (!supported.includes(d)) return { seconds: d, F0_Hz: null, F0_delta_Hz: null, F1_Hz: null, F1_delta_Hz: null, voiced_pct: null, repeat_delta_Hz: null, status: 'insufficient audio' }
      const a = analyze(data, d)
      const rerun = analyze(data, d)
      return { seconds: d, F0_Hz: a.f0.value, F0_delta_Hz: a.f0.value === null || baseline.f0.value === null ? null : Math.abs(a.f0.value - baseline.f0.value), F1_Hz: a.formants[0].value,
        F1_delta_Hz: a.formants[0].value === null || baseline.formants[0].value === null ? null : Math.abs(a.formants[0].value - baseline.formants[0].value), voiced_pct: 100 * a.voiced,
        repeat_delta_Hz: a.f0.value === null || rerun.f0.value === null ? null : Math.abs(a.f0.value - rerun.f0.value), status: 'measured' }
    })
    notes = '가장 긴 입력 구간과의 차이입니다. 입력 길이의 충분성이나 분석의 절대 정확도를 입증하려면 여러 참가자의 반복 자료가 필요합니다.'
  } else if (id === 'B') {
    rows = [-2, 0, 2].flatMap(offset => {
      const meters = length + offset / 100
      const model = simulate(meters, settings.cells, settings.area1, settings.area1, settings.loss)
      return model.predicted.map((ideal, j) => {
        const actual = model.measured[j]
        return { length_cm: meters * 100, mode: j + 1, ideal_Hz: ideal, FDTD_Hz: actual, error_pct: actual === null ? null : 100 * Math.abs(actual / ideal - 1) }
      })
    })
    notes = '압력 해방단과 강체단을 갖는 균일관입니다. 유효 관 길이의 끝단 보정은 적용하지 않았습니다.'
  } else if (id === 'C') {
    rows = [settings.area2, settings.area1, settings.area1 * 2].map(to => {
      const result = reflectionExperiment(length, settings.cells, settings.area1, to)
      return { incident_cm2: settings.area1, transmitted_cm2: to, R_ideal: result.coefficient, R_FDTD: result.numerical, T_pressure: result.transmission, reflected_pct: 100 * result.reflected, transmitted_pct: 100 * result.transmitted }
    })
    notes = 'FDTD 측정은 반사 예상 시점에서 균일관 기준 신호를 빼고 입사 펄스에 투영한 값입니다.'
  } else if (id === 'D') {
    rows = VOWELS.map(vowel => {
      const formants = engine!.geometry({ ...voice, vowel }).transfer.formants
      return { vowel, F0_Hz: voice.f0, F1_Hz: formants[0] ?? null, F2_Hz: formants[1] ?? null, F3_Hz: formants[2] ?? null, F4_Hz: formants[3] ?? null }
    })
    notes = '포먼트는 CHIMERA 선형 전달함수의 피크입니다. F0는 조건으로 고정합니다.'
  } else if (id === 'E') {
    const cleanVoice = { ...DEFAULT_VOICE, body: 0.25, vowel: 'a' as const }
    const reference = engine!.geometry(cleanVoice)
    conditions.referenceVoice = cleanVoice
    conditions.referenceLengthCm = reference.tract.length
    const clean = synth(cleanVoice)
    const ideal = reference.transfer.formants.slice(0, 4)
    const tube = fitTube(simulate(length, settings.cells, 4).measured.filter((f): f is number => f !== null))
    conditions.tubeLengthErrorCm = Math.abs(tube.length - length) * 100
    const measure = (condition: string, noise: number, target: number[]): Result['rows'][number] => {
      const fit = target.length >= 2 ? engine!.fit(target, cleanVoice) : null
      return {
        condition, noise, formants_used: target.length,
        body_error: fit ? Math.abs(cleanVoice.body - fit.voice.body) : null,
        length_error_cm: fit ? Math.abs(reference.tract.length - fit.tract.length) : null,
        formant_RMSE_Hz: fit?.best.rmse ?? null,
        reference_RMSE_Hz: fit ? Math.sqrt(mean(fit.best.formants.map((value, j) => (value - ideal[j]) ** 2))) : null,
        alternatives: fit?.alternatives.length ?? null,
        fitted_vowel: fit?.voice.vowel ?? null,
      }
    }
    rows.push(measure('transfer function', 0, ideal))
    rows.push(...[0, 0.001, 0.006].map((noise, i) => {
      report((i + 1) / 4)
      let seed = 2026
      const input = clean.map(value => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
        return value + noise * (seed / 2 ** 31 - 1)
      })
      const target = selectFormantTarget(analyze(input, 2))
      return measure('synthesized WAV + noise', noise, target?.frequencies.slice(0, ideal.length) ?? [])
    }))
    notes = 'Formant RMSE는 목표 관측값과의 차이이고 Reference RMSE는 알려진 전달함수와의 차이입니다. 음성에서는 안정 구간의 포먼트를 사용합니다.'
  } else if (id === 'F') {
    rows = [24, 48, 96, 128].flatMap(cells => [0.65, 0.9].map(courant => {
      report((cells / 128) * 0.85)
      const model = simulate(length, cells, settings.area1, settings.area1, settings.loss, courant)
      const errors = model.measured.flatMap((x, i) => x === null ? [] : [Math.abs(x / model.predicted[i] - 1)])
      return { cells, courant, dx_mm: model.dx * 1000, dt_us: model.dt * 1e6, error_pct: errors.length ? 100 * mean(errors) : null, modes_found: errors.length, milliseconds: model.elapsed, stable: 'finite' }
    }))
    notes = '계산 시간은 현재 기기에서 FFT를 포함해 측정합니다. 공간·시간 격자만 바꾼 비교입니다.'
  } else {
    if (!audio) throw new Error('Audio Lab에서 동의한 음성의 파일 또는 녹음을 먼저 불러오세요.')
    const a = analyze(audio)
    const target = selectFormantTarget(a)
    if (!target) throw new Error('포먼트가 안정된 유성 구간이 필요합니다. 한 모음을 길게 발음한 녹음을 사용하세요.')
    const fit = engine!.fit(target.frequencies, { ...voice, f0: target.f0 })
    const b = analyze(synth(fit.voice), 2)
    const modelTarget = selectFormantTarget(b)
    const pairs = [
      { metric: 'F0', observed: target.f0, model: modelTarget?.f0 ?? b.f0.value },
      ...target.frequencies.map((value, i) => ({ metric: 'F' + (i + 1), observed: value, model: modelTarget?.frequencies[i] ?? null })),
    ]
    rows = [
      ...pairs.map(pair => ({ ...pair, absolute_error: pair.model === null ? null : Math.abs(pair.observed - pair.model) })),
      { metric: 'Spectral distance (dB)', observed: null, model: null, absolute_error: spectralDistance(a.spectrum, b.spectrum) },
      { metric: 'Voiced coverage (%)', observed: a.voiced * 100, model: b.voiced * 100, absolute_error: null },
    ]
    conditions.fit = { ...fit, observation: target }
    notes = 'F0와 포먼트는 입력과 합성 각각의 안정 유성 구간에서 비교합니다. 스펙트럼 거리와 유성 커버리지는 전체 분석 구간을 기준으로 계산합니다.'
  }
  report(1)
  return { id, time: new Date().toISOString(), conditions, rows, notes, elapsed: performance.now() - start }
}
