import type { Analysis } from './analysis'
import type { Inverse, Synthesis, SynthesisMode, Voice } from './chimera'
import type { ExperimentId, Result, Settings } from './experiments'
import type { simulate } from './physics'

export type Jobs = {
  analyze: { input: { samples?: Float32Array; duration: number }; output: Analysis }
  physics: { input: Settings; output: ReturnType<typeof simulate> }
  synthesize: { input: { voice: Voice; mode: SynthesisMode; text: string }; output: Synthesis }
  inverse: { input: { target: number[]; voice: Voice }; output: Inverse }
  experiment: { input: { id: ExperimentId; voice: Voice; settings: Settings; samples?: Float32Array }; output: Result }
}
export type Request = { [K in keyof Jobs]: { kind: K; wasm: string } & Jobs[K]['input'] }[keyof Jobs]
export type Reply = { progress: number } | { value: Jobs[keyof Jobs]['output'] } | { error: string }
