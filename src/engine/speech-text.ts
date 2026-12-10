export const MAX_SPEECH_TEXT = 180
export const hasHangul = (text: string) => /[가-힣\u1100-\u11ff]/u.test(text)
export const hasLatin = (text: string) => /[a-z]/i.test(text.normalize('NFKC'))

export function encodeKoreanVoice(ipa: string, vocabulary: ReadonlyMap<string, number>) {
  const words = ipa.replace(/\s*\|\s*/gu, ', ').replace(/\s*‖\s*/gu, '. ').trim().split(/\s+/u)
  const ids = [1, 0]
  for (const word of [...words, '.']) {
    const phones = Array.from(word).flatMap(symbol => symbol === '_' ? [] : vocabulary.get(symbol) ?? [])
    if (!phones.length) continue
    // Mimic 3 KSS was trained with separate word and phoneme separators.
    for (const phone of phones) ids.push(phone, 0)
    ids.push(5, 0)
  }
  return ids.some(id => id >= 11) ? [...ids, 2] : []
}

const digits = ['영', '일', '이', '삼', '사', '오', '육', '칠', '팔', '구']
const units = ['', '한', '두', '세', '네', '다섯', '여섯', '일곱', '여덟', '아홉']
const tens = ['', '열', '스물', '서른', '마흔', '쉰', '예순', '일흔', '여든', '아흔']

function nativeCount(number: number) {
  if (number === 20) return '스무'
  return tens[Math.floor(number / 10)] + units[number % 10]
}

function koreanNumber(value: string) {
  const sayDigits = (part: string) => [...part].map(digit => digits[Number(digit)]).join('')
  const negative = value.startsWith('-')
  const [whole, fraction] = (negative ? value.slice(1) : value).split('.')
  const sign = negative ? '마이너스 ' : ''
  const suffix = fraction ? ' 점 ' + sayDigits(fraction) : ''
  if (whole.length > 8 || (whole.startsWith('0') && whole.length > 1)) return sign + sayDigits(whole) + suffix
  const group = (integer: number) => [...String(integer)].map((digit, i, value) => {
    const place = value.length - 1 - i
    return digit === '0' ? '' : (digit === '1' && place > 0 ? '' : digits[Number(digit)]) + ['', '십', '백', '천'][place]
  }).join('')
  const number = Number(whole)
  const head = Math.floor(number / 10000)
  const tail = number % 10000
  const spoken = (head ? (head === 1 ? '' : group(head)) + '만' : '') + (tail ? group(tail) : '')
  return sign + (spoken || '영') + suffix
}

export function normalizeSpeechText(text: string) {
  const cleaned = text.normalize('NFKC').normalize('NFD').replace(/\p{Mark}/gu, '').normalize('NFC').trim()
  if (!cleaned || [...cleaned].length > MAX_SPEECH_TEXT) throw new Error('읽을 문장을 1–180자로 입력하세요.')
  const unsupported = cleaned.replace(/[a-z가-힣\u1100-\u11ff0-9]/giu, '')
  if (/[\p{Letter}\p{Number}]/u.test(unsupported)) throw new Error('한글 또는 영어 문장을 입력하세요.')
  if (!hasHangul(cleaned)) return cleaned
  return cleaned.replace(/-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?/g, (raw, offset: number) => {
    const percent = raw.endsWith('%')
    const number = (percent ? raw.slice(0, -1) : raw).replaceAll(',', '')
    const end = cleaned.slice(offset + raw.length)
    if (!percent && /^[1-9]\d?$/.test(number) && /^\s*(?:시간|개(?!월)|명|마리|권|장|병|잔|살|가지|대|시)(?![간대장])/.test(end)) {
      return ' ' + nativeCount(Number(number)) + ' '
    }
    if (!percent && /^\s*월(?!요일)/.test(end) && (number === '6' || number === '10')) return number === '6' ? '유' : '시'
    return ' ' + koreanNumber(number) + (percent ? ' 퍼센트 ' : ' ')
  })
}
