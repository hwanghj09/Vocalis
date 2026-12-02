import { CHIMERA_REVISION, type Inverse, type SynthesisMode, type Voice } from './chimera'
import type { Analysis } from './analysis'
import type { Result, Settings } from './experiments'
import type { RecordingCue } from './reference-profile'

export const VERSION = '0.1.0'
export type Session = {
  id: string; name: string; created: string; updated: string; consent: boolean; demo: boolean
  original?: Blob; originalDuration?: number; samples?: Float32Array; sourceName?: string
  noiseReduced?: boolean; recordingCues?: RecordingCue[]
  duration: number; analysis?: Analysis; inverse?: Inverse; voice: Voice; settings: Settings; results: Result[]
  synthesisMode: SynthesisMode; phonemes: string
}

async function database(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('vocalis-lab', 1)
    request.onupgradeneeded = () => request.result.createObjectStore('sessions', { keyPath: 'id' })
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

async function transaction<T>(mode: IDBTransactionMode, read: (store: IDBObjectStore) => IDBRequest<T>) {
  const db = await database()
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction('sessions', mode)
      const request = read(tx.objectStore('sessions'))
      tx.oncomplete = () => resolve(request.result)
      tx.onabort = () => reject(tx.error)
      tx.onerror = () => reject(tx.error)
    })
  } finally { db.close() }
}

export const listSessions = () => transaction('readonly', store => store.getAll() as IDBRequest<Session[]>)
export const saveSession = (session: Session) => transaction('readwrite', store => store.put(session))
export const deleteSession = (id: string) => transaction('readwrite', store => store.delete(id))

export function sessionReport(session: Session) {
  const { original, samples, inverse, ...data } = session
  return { ...data, inverse: inverse && { ...inverse, speaker: undefined },
    inputAudioIncluded: false, originalStoredLocally: Boolean(original), analysisSamplesStoredLocally: Boolean(samples),
    version: VERSION, chimeraRevision: CHIMERA_REVISION, userAgent: navigator.userAgent, seed: 2026 }
}

export function csv(result: Result) {
  const columns = [...new Set(result.rows.flatMap(Object.keys))]
  const cell = (x: unknown) => {
    const value = x === null || x === undefined ? '' : String(x)
    return '"' + value.replaceAll('"', '""') + '"'
  }
  return '\uFEFF' + [columns.map(cell), ...result.rows.map(row => columns.map(key => cell(row[key])))].map(row => row.join(',')).join('\r\n')
}

export function download(name: string, content: Blob | string, type = 'text/plain;charset=utf-8') {
  const link = document.createElement('a')
  link.download = name
  link.href = URL.createObjectURL(typeof content === 'string' ? new Blob([content], { type }) : content)
  link.click()
  const href = link.href
  setTimeout(() => URL.revokeObjectURL(href), 30_000)
}
