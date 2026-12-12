import { analyze, RATE } from './analysis'
import { demo } from './audio'
import { getChimera, SYNTH_RATE, type Voice } from './chimera'
import { experiment } from './experiments'
import type { GeneratedVoice, Reply, Request } from './jobs'
import { cleanRecording } from './noise-reduction'
import type { VoiceConversionOptions } from './openvoice'
import { simulate } from './physics'
import { calibrateTimbre, estimateReferenceModel, referenceProfile } from './reference-profile'
import { transferVoice } from './voice-transfer'
import { hasHangul, hasLatin, normalizeSpeechText } from './speech-text'
import { applySpeechTimbre } from './timbre'
import { shortenLongSilentGaps } from './speech-pauses'
import { VOWEL_CALIBRATION_VERSION } from './vowel-calibration'
import { boostQuietSpeech, SPEAKER_PROFILE_REVISION, validSpeaker, validVoiceprint, type SpeakerProfile } from './speaker-profile'
import type { RecordingCue } from './reference-profile'

async function recordedProfile(wasm: string, reference?: Float32Array, cues?: RecordingCue[], saved?: SpeakerProfile) {
  const previous = validSpeaker(saved) ? saved : undefined
  if (!reference || previous?.revision === SPEAKER_PROFILE_REVISION) return previous
  try {
    const { learnSpeaker } = await import('./openvoice')
    return await learnSpeaker(wasm, reference, cues?.find(cue => cue.section === 'sentences')?.time)
  } catch (error) { console.warn('OpenVoice speaker encoding unavailable', error) }
  return previous
}

async function recordedSpeech(wasm: string, samples: Float32Array, rate: number, steps: number | undefined, speaker: SpeakerProfile | undefined,
  progress: (fraction: number) => void, options?: VoiceConversionOptions): Promise<GeneratedVoice | undefined> {
  if (!speaker) return undefined
  try {
    const { convertVoice } = await import('./openvoice')
    return { samples: await convertVoice(wasm, samples, rate, speaker, steps ?? 0, progress, options), rate, method: 'neural', speaker }
  } catch (error) { console.warn('OpenVoice synthesis unavailable', error) }
  return undefined
}

const withPitch = (voice: Voice, steps = 0): Voice => steps
  ? { ...voice, f0: Math.max(60, Math.min(600, voice.f0 * 2 ** (steps / 12))) } : voice

self.onmessage = async ({ data }: MessageEvent<Request>) => {
  const send = (message: Reply, transfer: Transferable[] = []) => self.postMessage(message, { transfer })
  const progress = (fraction: number) => send({ progress: fraction })
  try {
    const run = async () => {
      switch (data.kind) {
        case 'analyze': return analyze(data.samples ?? demo(), data.duration, progress)
        case 'physics': return simulate(data.length / 100, data.cells, data.area1, data.area1, data.loss)
        case 'synthesize': {
          const adjustment = data.mode === 'vowel' ? data.timbre?.find(entry => entry.vowel === data.voice.vowel)?.articulation : undefined
          const result = (await getChimera(data.wasm)).synthesize(data.voice, data.mode, data.text, undefined, adjustment, true)
          if (data.mode === 'vowel' && data.timbre?.length) {
            result.samples = applySpeechTimbre(result.samples, SYNTH_RATE,
              [{ ipa: data.voice.vowel, kind: 'vowel', t0: 0, t1: result.samples.length / SYNTH_RATE }], data.timbre, progress)
          }
          return result
        }
        case 'inverse': return (await getChimera(data.wasm)).fit(data.target, data.voice, progress)
        case 'transfer': {
          const speaker = await recordedProfile(data.wasm, data.reference, data.cues, data.speaker)
          const converted = await recordedSpeech(data.wasm, boostQuietSpeech(data.speech, RATE), RATE, data.pitchSteps, speaker, progress, { calibrate: true, retainConsonants: true, referenceProsody: data.prosody })
          if (converted) return converted
          const { samples } = transferVoice(await getChimera(data.wasm), data.speech, withPitch(data.voice, data.pitchSteps),
            progress, data.noiseReduced, data.timbre, data.prosody)
          return { samples, rate: RATE, method: 'physical', speaker } satisfies GeneratedVoice
        }
        case 'cleanRecording': return cleanRecording(data.samples, progress)
        case 'voiceModel': {
          const recording = await cleanRecording(data.samples, fraction => progress(0.2 * fraction))
          const analysis = analyze(recording.samples, recording.samples.length / RATE, fraction => progress(0.2 + 0.48 * fraction),
            { averageStableCycles: recording.noiseReduced })
          const { f0, observations, prosody } = referenceProfile(analysis, data.cues)
          if (!observations.length) return { ...recording, analysis }
          const engine = await getChimera(data.wasm)
          const fit = estimateReferenceModel(engine, observations, { ...data.voice, f0: prosody?.f0 ?? f0 ?? observations[0].f0 },
            fraction => progress(0.68 + 0.24 * fraction))
          const timbre = calibrateTimbre(engine, recording.samples, analysis, observations, fit.voice,
            fraction => progress(0.92 + 0.05 * fraction), data.cues)
          const speaker = await recordedProfile(data.wasm, recording.samples, data.cues)
          return { ...recording, analysis, model: { ...fit, timbre, timbreVersion: VOWEL_CALIBRATION_VERSION, prosody: prosody ?? null, speaker } }
        }
        case 'speak': {
          const text = normalizeSpeechText(data.text)
          const speaker = await recordedProfile(data.wasm, data.reference, data.cues, data.speaker)
          const korean = hasHangul(text) && !hasLatin(text)
          const finish = (voice: GeneratedVoice) => ({
            ...voice,
            // Keep user-entered paragraph breaks, and the established multilingual
            // timing. Only Korean neural speech has been validated for this edit.
            samples: korean && !text.includes('\n') ? shortenLongSilentGaps(voice.samples, voice.rate) : voice.samples,
          })
          let preset: Pick<GeneratedVoice, 'samples' | 'rate' | 'pronunciation'> | undefined
          let nativeDraft: Float32Array<ArrayBuffer> | undefined
          let nativeProgress = 0
          let connectFallback = korean
          if (speaker) {
            try {
              const { hasKssVoice, speakWithKoreanStyle } = await import('./korean-style')
              connectFallback = korean && !hasKssVoice(speaker.voiceprint)
              const native = await speakWithKoreanStyle(data.wasm, text, speaker, data.pitchSteps ?? 0, fraction => {
                nativeProgress = 0.32 * fraction
                progress(nativeProgress)
              }, draft => { nativeDraft = draft })
              if (native) {
                progress(1)
                return finish({ ...native, method: 'neural', speaker })
              }
            } catch (error) { console.warn('Reference-guided speech unavailable', error) }
          }
          const convert = (samples: Float32Array, rate: number, start: number, end: number, retainConsonants = true) =>
            recordedSpeech(data.wasm, samples, rate, data.pitchSteps, speaker, fraction => progress(start + (end - start) * fraction),
              { referenceProsody: data.prosody, textTimbre: true, retainConsonants })
          try {
            const { makeSupertonicSpeech, SUPERTONIC_SPEECH_RATE, closestPitchStyle } = await import('./supertonic')
            const { preservesSpeechDetail } = await import('./consonant-detail')
            const draftEnd = nativeProgress + (1 - nativeProgress) * 0.24
            const { estimateKoreanStyle, estimateKoreanBlend } = await import('./korean-style')
            const voiceprint = speaker?.voiceprint
            const style = speaker && korean ? undefined :
              estimateKoreanStyle(voiceprint) ?? (validVoiceprint(voiceprint) ? estimateKoreanBlend(voiceprint) : undefined) ??
              closestPitchStyle(data.prosody?.f0 ?? data.voice.f0)
            const draft = nativeDraft ?? await makeSupertonicSpeech(data.wasm, text,
              fraction => progress(nativeProgress + (draftEnd - nativeProgress) * fraction), style, connectFallback)
            preset = { samples: draft, rate: SUPERTONIC_SPEECH_RATE, pronunciation: korean ? 'korean-supertonic' : 'supertonic' }
            if (speaker) {
              const converted = await convert(draft, preset.rate, draftEnd, 0.72)
              if (converted && preservesSpeechDetail(draft, converted.samples, converted.rate)) {
                return finish({ ...converted, pronunciation: preset.pronunciation })
              }
            }
          } catch (error) { console.warn('Supertonic speech unavailable', error) }
          if (korean && (speaker || !preset)) {
            try {
              const { makeKoreanSpeech, KOREAN_SPEECH_RATE } = await import('./korean-speech')
              const spoken = await makeKoreanSpeech(data.wasm, text, fraction => progress(0.72 + 0.08 * fraction))
              preset ??= { samples: spoken, rate: KOREAN_SPEECH_RATE, pronunciation: 'korean-vits' }
              if (speaker) {
                const converted = await convert(spoken, KOREAN_SPEECH_RATE, 0.80, 1, false)
                // Keep the established personalized VITS fallback. The motion
                // check is calibrated to the Supertonic draft; applying it to
                // VITS can reject otherwise valid recorded-voice conversions.
                if (converted) return finish({ ...converted, pronunciation: 'korean-vits' })
              }
            } catch (error) { console.warn('Korean fallback speech unavailable', error) }
          }
          if (preset) {
            // A native neural waveform remains intelligible when voice conversion
            // is unavailable or loses speech detail. Keep the distinction in the UI.
            const { planSpeechPitch } = await import('./speech-pitch')
            const adjusted = planSpeechPitch(preset.samples, preset.rate, data.pitchSteps ?? 0, undefined, [])()
            const peak = adjusted.reduce((value, sample) => Math.max(value, Math.abs(sample)), 0)
            const samples = peak > 0.98 ? adjusted.map(sample => sample * (0.98 / peak)) : adjusted
            progress(1)
            return finish({ ...preset, samples, method: 'preset', speaker })
          }
          const engine = await getChimera(data.wasm)
          let dictionary = ''
          if (!hasHangul(text) || hasLatin(text)) {
            const response = await fetch(new URL('cmudict.txt.gz', data.wasm))
            if (!response.ok) throw new Error('영어 발음 사전을 불러올 수 없습니다.')
            const bytes = new Uint8Array(await response.arrayBuffer())
            dictionary = bytes[0] === 31 && bytes[1] === 139
              ? await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text()
              : new TextDecoder().decode(bytes)
          }
          const adjusted = withPitch(data.voice, data.pitchSteps)
          const source = speaker ? data.voice : adjusted
          const samples = engine.speak(source, text, dictionary,
            fraction => progress((speaker ? 0.36 : 1) * fraction), data.timbre, data.prosody, true)
          const converted = await recordedSpeech(data.wasm, samples, SYNTH_RATE, data.pitchSteps, speaker, fraction => progress(0.36 + 0.64 * fraction))
          if (converted) return converted
          const fallback = source === adjusted ? samples : engine.speak(adjusted, text, dictionary, undefined, data.timbre, data.prosody, true)
          return { samples: fallback, rate: SYNTH_RATE, method: 'physical', speaker } satisfies GeneratedVoice
        }
        case 'experiment': {
          const engine = ['D', 'E', 'G'].includes(data.id) ? await getChimera(data.wasm) : undefined
          return experiment(data.id, data.voice, data.settings, engine, data.samples, progress)
        }
      }
    }
    const value = await run()
    const transfer = value && 'samples' in value && value.samples.buffer instanceof ArrayBuffer ? [value.samples.buffer] : []
    send({ value }, transfer)
  } catch (error) { send({ error: error instanceof Error ? error.message : String(error) }) }
}
