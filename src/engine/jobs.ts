import type { Analysis } from './analysis'
import type { Inverse, Synthesis, SynthesisMode, Voice } from './chimera'
import type { ExperimentId, Result, Settings } from './experiments'
import type { simulate } from './physics'
import type { RecordingCue } from './reference-profile'
import type { CleanRecording } from './noise-reduction'
import type { SpeechProsody } from './prosody'
import type { TimbreProfile } from './timbre'
import type { SpeakerProfile } from './speaker-profile'

type VoiceInput = { voice: Voice; pitchSteps?: number; timbre?: TimbreProfile; prosody?: SpeechProsody | null; speaker?: SpeakerProfile;
  reference?: Float32Array; cues?: RecordingCue[] }
export type GeneratedVoice = { samples: Float32Array<ArrayBuffer>; rate: number; method: 'neural' | 'preset' | 'physical'; speaker?: SpeakerProfile;
  pronunciation?: 'korean-vits' | 'korean-supertonic' | 'supertonic' }

export type Jobs = {
  analyze: { input: { samples?: Float32Array; duration: number }; output: Analysis }
  physics: { input: Settings; output: ReturnType<typeof simulate> }
  synthesize: { input: { voice: Voice; mode: SynthesisMode; text: string; timbre?: TimbreProfile }; output: Synthesis }
  inverse: { input: { target: number[]; voice: Voice }; output: Inverse }
  cleanRecording: { input: { samples: Float32Array }; output: CleanRecording }
  voiceModel: { input: { samples: Float32Array; voice: Voice; cues?: RecordingCue[] }; output: CleanRecording & { analysis: Analysis; model?: Inverse } }
  transfer: { input: VoiceInput & { speech: Float32Array; noiseReduced?: boolean }; output: GeneratedVoice }
  speak: { input: VoiceInput & { text: string }; output: GeneratedVoice }
  experiment: { input: { id: ExperimentId; voice: Voice; settings: Settings; samples?: Float32Array }; output: Result }
}
export type Request = { [K in keyof Jobs]: { kind: K; wasm: string } & Jobs[K]['input'] }[keyof Jobs]
export type Reply = { progress: number } | { value: Jobs[keyof Jobs]['output'] } | { error: string }
