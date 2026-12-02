export const RECORDING_VOWELS = [
  { vowel: 'a', name: '아' }, { vowel: 'e', name: '에' }, { vowel: 'i', name: '이' },
  { vowel: 'o', name: '오' }, { vowel: 'u', name: '우' }, { vowel: 'ʌ', name: '어' }, { vowel: 'ɯ', name: '으' },
] as const

export type CalibrationVowel = typeof RECORDING_VOWELS[number]['vowel']
export type VowelArticulation = { jaw: number; tongue: number }
export const VOWEL_CALIBRATION_VERSION = 2
