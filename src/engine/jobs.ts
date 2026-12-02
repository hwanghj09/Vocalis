import type { Analysis } from './analysis'
import type { Inverse, Synthesis, SynthesisMode, Voice } from './chimera'
import type { ExperimentId, Result, Settings } from './experiments'
import type { simulate } from './physics'
import type { VoiceTransferResult } from './voice-transfer'
import type { RecordingCue } from './reference-profile'
import type { CleanRecording } from './noise-reduction'
import type { SpeechProsody } from './prosody'
import type { TimbreProfile } from './timbre'

export type Jobs = {
  analyze: { input: { samples?: Float32Array; duration: number }; output: Analysis }
  physics: { input: Settings; output: ReturnType<typeof simulate> }
  synthesize: { input: { voice: Voice; mode: SynthesisMode; text: string; timbre?: TimbreProfile }; output: Synthesis }
  inverse: { input: { target: number[]; voice: Voice }; output: Inverse }
  cleanRecording: { input: { samples: Float32Array }; output: CleanRecording }
  voiceModel: { input: { samples: Float32Array; voice: Voice; cues?: RecordingCue[] }; output: CleanRecording & { analysis: Analysis; model?: Inverse } }
  transfer: { input: { speech: Float32Array; voice: Voice; noiseReduced?: boolean; timbre?: TimbreProfile; prosody?: SpeechProsody | null }; output: VoiceTransferResult }
  speak: { input: { text: string; voice: Voice; timbre?: TimbreProfile; prosody?: SpeechProsody | null }; output: Float32Array<ArrayBuffer> }
  experiment: { input: { id: ExperimentId; voice: Voice; settings: Settings; samples?: Float32Array }; output: Result }
}
export type Request = { [K in keyof Jobs]: { kind: K; wasm: string } & Jobs[K]['input'] }[keyof Jobs]
export type Reply = { progress: number } | { value: Jobs[keyof Jobs]['output'] } | { error: string }
