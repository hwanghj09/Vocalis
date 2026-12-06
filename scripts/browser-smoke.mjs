import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { chromium } from 'playwright-core'
import { captureLiveTract, verifyLiveTract } from './live-tract-smoke.mjs'

function pcmWave(samples) {
  const data = Buffer.alloc(44 + samples.length * 2)
  data.write('RIFF'); data.writeUInt32LE(data.length - 8, 4); data.write('WAVEfmt ', 8)
  data.writeUInt32LE(16, 16); data.writeUInt16LE(1, 20); data.writeUInt16LE(1, 22)
  data.writeUInt32LE(16000, 24); data.writeUInt32LE(32000, 28); data.writeUInt16LE(2, 32); data.writeUInt16LE(16, 34)
  data.write('data', 36); data.writeUInt32LE(samples.length * 2, 40)
  for (let i = 0; i < samples.length; i++) data.writeInt16LE(Math.round(samples[i] * 28000), 44 + i * 2)
  return data
}

function resonantRecording(pitch, formants, length) {
  const poles = formants.map((frequency, i) => {
    const radius = Math.exp(-Math.PI * (75 + i * 30) / 16000)
    return { a: 2 * radius * Math.cos(2 * Math.PI * frequency / 16000), b: radius ** 2, previous: 0, older: 0 }
  })
  let phase = 0
  const samples = Float32Array.from({ length }, (_, i) => {
    phase += (typeof pitch === 'number' ? pitch : pitch(i / 16000)) / 16000
    let value = phase >= 1 ? 1 : 0
    if (phase >= 1) phase -= 1
    for (const pole of poles) {
      value += pole.a * pole.previous - pole.b * pole.older
      pole.older = pole.previous
      pole.previous = value
    }
    return value
  })
  const peak = samples.reduce((value, sample) => Math.max(value, Math.abs(sample)), 0)
  return pcmWave(samples.map(sample => 0.6 * sample / peak))
}

function withHiss(wave, amplitude, lead = 0, tail = 0) {
  let seed = 1429
  const length = (wave.length - 44) / 2
  return pcmWave(Float32Array.from({ length: length + lead + tail }, (_, i) => {
    const at = i - lead
    const voice = at >= 0 && at < length ? wave.readInt16LE(44 + 2 * at) / 28000 : 0
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return voice + amplitude * (seed / 2 ** 31 - 1)
  }))
}

function prefixPower(wave, frames) {
  let power = 0
  for (let i = 0; i < frames; i++) power += wave.readInt16LE(44 + 2 * i) ** 2
  return power / frames
}

const url = 'http://127.0.0.1:4173/Vocalis/'
const fixtures = await mkdtemp(join(tmpdir(), 'vocalis-smoke-'))
const microphone = join(fixtures, 'reference.wav')
await writeFile(microphone, resonantRecording(time => 184 * 2 ** (0.24 * Math.sin(time * 2 * Math.PI)), [760, 1400, 2700, 3890], 48000))
const server = spawn(process.execPath, ['node_modules/vite/bin/vite.js', 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort', '--base', '/Vocalis/'], { stdio: 'inherit' })
let browser
try {
  for (let i = 0; ; i++) {
    if (i === 100 || server.exitCode !== null) throw new Error('Vite preview did not start')
    if (await fetch(url).then(response => response.ok, () => false)) break
    await delay(100)
  }
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined, args: ['--enable-unsafe-swiftshader', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', '--use-file-for-fake-audio-capture=' + microphone] })
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })
  await captureLiveTract(page)
  page.setDefaultTimeout(30_000)
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  const button = name => page.getByRole('button', { name, exact: typeof name === 'string' })
  const nav = async label => {
    const link = page.getByRole('navigation').getByRole('button', { name: new RegExp(label) })
    if (!await link.isVisible()) await page.getByText('분석·실험 도구', { exact: true }).click()
    await link.click()
  }
  const resultTable = () => page.getByRole('table').first()
  await page.goto(url)
  await page.getByRole('heading', { name: '내 목소리로 말하기' }).waitFor()
  await page.getByText('아—, 에—, 이—, 오—, 우—, 어—, 으—.', { exact: true }).waitFor()
  assert.equal(await button('텍스트 음성 만들기').isDisabled(), true)
  if (process.env.VOCALIS_SCREENSHOT) await page.screenshot({ path: process.env.VOCALIS_SCREENSHOT, fullPage: true })
  await nav('Dashboard')
  await page.getByText('20.0 s · 16 kHz · MONO').waitFor()
  assert.equal(await page.getByRole('img', { name: 'STFT 스펙트로그램' }).count(), 1)
  assert.match(await page.locator('.metric').first().innerText(), /1\d\d\.\d Hz/)

  await nav('Analysis Lab')
  await button('역추정 실행').click()
  await page.getByText('선택된 분석 구간', { exact: true }).waitFor()
  await page.getByText('전달함수 포먼트 RMSE').waitFor()

  await nav('Audio Lab')
  assert.equal(await button('파일 선택').isDisabled(), true)
  await page.getByRole('checkbox').check()
  const frames = 16000 * 3
  const wav = pcmWave(Float32Array.from({ length: frames }, (_, i) => 0.25 * Math.sin(2 * Math.PI * 184 * i / 16000)))
  await page.getByLabel('오디오 파일', { exact: true }).setInputFiles({ name: 'known-tone.wav', mimeType: 'audio/wav', buffer: wav })
  await page.getByText('3.0 s · 16 kHz · MONO').waitFor()
  await button('음성 재생').click()
  await button('일시정지').waitFor()
  await button('일시정지').click()

  await nav('Analysis Lab')
  assert.equal(await button('역추정 실행').isDisabled(), true)

  await nav('Physics Lab')
  await button('정상파 계산').click()
  await resultTable().getByText('FDTD Hz').waitFor()
  assert.equal(await resultTable().locator('tbody tr').count(), 4)
  await nav('Voice Anatomy')
  await button('합성 실행').click()
  await page.getByText('SYNTHETIC VOICE', { exact: true }).waitFor()
  await page.getByRole('img', { name: 'CHIMERA 발성 기관 측면 단면' }).waitFor()
  await page.getByRole('img', { name: '드래그하여 회전하는 CHIMERA 성도 단면 3D 모델' }).waitFor()
  const [wave] = await Promise.all([page.waitForEvent('download'), button('WAV 저장').click()])
  assert.match(wave.suggestedFilename(), /synthetic-voice\.wav$/)

  await nav('Experiment Lab')
  await button(/관 길이와 정상파/).click()
  await button('실험 실행').click()
  await resultTable().getByText('FDTD Hz').waitFor()
  assert.equal(await resultTable().locator('tbody tr').count(), 12)
  const [csv] = await Promise.all([page.waitForEvent('download'), button('CSV').click()])
  assert.match(csv.suggestedFilename(), /experiment-B\.csv$/)

  await nav('Research Report')
  await button('현재 세션 저장').click()
  await page.getByText('이 브라우저에 세션을 저장했습니다.').waitFor()
  await page.reload()
  await nav('Dashboard')
  await button(/예제 음성 세션.*실험 1개/s).click()
  await page.getByText('3.0 s · 16 kHz · MONO').waitFor()
  await nav('Audio Lab')
  await button('원본 음성 삭제').click()
  await button('삭제 확인').click()
  await page.getByText(/기존 분석 결과는 유지됩니다/).waitFor()
  assert.equal(await button('음성 재생').isDisabled(), true)
  await nav('Research Report')
  await button('세션 전체 삭제').click()
  await button('삭제 확인').click()
  await page.getByText('저장된 세션이 없습니다.').waitFor()
  await page.setViewportSize({ width: 390, height: 844 })
  await button('메뉴').click()
  await nav('Audio Lab')
  await page.getByRole('heading', { name: '음성 입력', exact: true }).waitFor()
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
  await page.getByRole('checkbox').check()
  await button('마이크 녹음').click()
  await page.getByRole('button', { name: /녹음 종료 · [1-9]/ }).waitFor()
  await page.getByRole('button', { name: /녹음 종료/ }).click()
  await page.getByText('마이크 녹음.wav', { exact: true }).first().waitFor()
  await page.getByText(/1\.\d s · 16 kHz · MONO/).waitFor()

  await page.setViewportSize({ width: 1440, height: 1000 })
  await nav('Voice Studio')
  await button('내 목소리 녹음').click()
  const guide = page.locator('[aria-label="녹음 대본"]')
  const currentLine = guide.locator('[aria-current="step"]')
  await guide.getByText(/^7\.\d초$/).waitFor()
  assert.match(await currentLine.innerText(), /^아—/)
  await button('다음 문장').click()
  assert.match(await currentLine.innerText(), /^안녕하세요/)
  await guide.getByText(/^21\.\d초$/).waitFor()
  assert.match(await currentLine.innerText(), /^안녕하세요/)
  await button('다음 문장').click()
  assert.match(await currentLine.innerText(), /^바람이 부는/)
  await button('이전').click()
  assert.match(await currentLine.innerText(), /^안녕하세요/)
  const speakerVerifier = page.waitForResponse(response => response.url().endsWith('/voice-models/campplus_q8.onnx') && response.ok())
  await button('녹음 끝내기').click()
  await speakerVerifier
  await page.getByText('발성 모델 준비', { exact: true }).waitFor()
  await page.getByText('녹음 음색 모델 준비', { exact: true }).waitFor()
  const learnedTimbre = page.getByText(/녹음 음색 반영 · 모음 [1-7]종 · 말할 때의 음높이 변화 반영/)
  await learnedTimbre.waitFor()
  await verifyLiveTract(page)
  const referencePlayer = page.locator('section').filter({ has: page.getByRole('heading', { name: '1. 내 목소리 녹음', exact: true }) })
  assert.ok(Number(await referencePlayer.getByRole('slider', { name: '재생 위치' }).getAttribute('max')) >= 21)
  await page.getByRole('img', { name: '드래그하여 회전하는 CHIMERA 성도 단면 3D 모델' }).waitFor()
  const koreanModel = page.waitForResponse(response => response.url().endsWith('/voice-models/supertonic/vector_estimator.int8.onnx') && response.ok())
  await button('모델 소리 듣기').click()
  await koreanModel
  await page.getByText('기준 모델 합성음', { exact: true }).waitFor({ timeout: 90_000 })
  await page.getByText('녹음 기반 합성', { exact: true }).waitFor()
  const exampleAudio = page.locator('.player').filter({ hasText: '기준 모델 합성음' }).locator('audio')
  await page.waitForFunction(() => [...document.querySelectorAll('.player')].some(player =>
    player.textContent.includes('기준 모델 합성음') && player.querySelector('audio')?.getAttribute('src')))
  const example = Buffer.from(await exampleAudio.evaluate(async audio =>
    [...new Uint8Array(await fetch(audio.src).then(response => response.arrayBuffer()))]))
  const message = page.getByRole('textbox', { name: /읽을 문장/ })
  await message.fill('안녕하세요. 제 목소리입니다.')
  await button('텍스트 음성 만들기').click()
  await page.getByText('텍스트 합성 음성', { exact: true }).waitFor({ timeout: 90_000 })
  await page.locator('.studio-result').getByText('녹음 기반 합성', { exact: true }).waitFor()
  assert.match(await page.locator('.studio-result').getAttribute('data-pronunciation') ?? '', /^korean-(supertonic|vits)$/)
  const [spoken] = await Promise.all([page.waitForEvent('download'), button('WAV 저장').click()])
  assert.equal(spoken.suggestedFilename(), 'Vocalis-spoken-synthetic-voice.wav')
  const typed = await readFile(await spoken.path())
  assert.equal(typed.readUInt32LE(24), 22050)
  assert.ok(typed.equals(example), 'Preview and text playback should render the same phrase with the same voice model')
  const pitch = page.getByRole('slider', { name: '음높이 조절' })
  await pitch.focus()
  await pitch.press('ArrowUp')
  await page.getByText(/\+1 반음/).waitFor()
  await message.fill('Good morning. This is my voice.')
  const dictionary = page.waitForResponse(response => response.url().endsWith('/engine/cmudict.txt.gz') && response.ok())
  await button('텍스트 음성 만들기').click()
  await dictionary
  await page.getByText('텍스트 음성 만드는 중').waitFor({ state: 'hidden', timeout: 90_000 })
  assert.deepEqual(await page.getByRole('alert').allInnerTexts(), [])
  await page.getByText('텍스트 합성 음성', { exact: true }).waitFor()
  assert.equal(await page.locator('.studio-result').getAttribute('data-pronunciation'), null)
  await button('녹음 따라 말하기').click()
  assert.equal(await button('내용 파일 선택').isDisabled(), true)
  assert.equal(await button('기준 목소리로 변환').isDisabled(), true)
  await page.getByRole('checkbox', { name: /이 사람이 말한 음성/ }).check()
  const contentFrames = 5 * 16000
  const contentAudio = resonantRecording(time => 117 * 2 ** (0.14 * Math.sin(time * 2 * Math.PI)), [450, 1010, 2380, 3400], contentFrames)
  contentAudio.fill(0, 44 + 11200 * 2, 44 + 16000 * 2)
  await page.getByLabel('내용 음성 파일', { exact: true }).setInputFiles({
    name: 'speech.wav', mimeType: 'audio/wav', buffer: contentAudio,
  })
  await button('기준 목소리로 변환').click()
  await page.getByText('변환된 합성 음성', { exact: true }).waitFor({ timeout: 90_000 })
  await page.locator('.studio-result').getByText('녹음 기반 합성', { exact: true }).waitFor()
  const [converted] = await Promise.all([page.waitForEvent('download'), button('WAV 저장').click()])
  assert.equal(converted.suggestedFilename(), 'Vocalis-converted-synthetic-voice.wav')
  const generated = await readFile(await converted.path())
  assert.match(generated.subarray(0, 100).toString('ascii'), /SYNTHETIC VOICE - VOCALIS/)
  const audioChunk = generated.indexOf('data')
  assert.equal(generated.readUInt32LE(audioChunk + 4), contentFrames * 2)
  assert.ok(generated.subarray(audioChunk + 8 + 12800 * 2, audioChunk + 8 + 14400 * 2).every(byte => byte === 0))
  await button('내용 음성 지우기').click()
  assert.equal(await button('기준 목소리로 변환').isDisabled(), true)
  assert.equal(await page.getByText('변환된 합성 음성', { exact: true }).count(), 0)
  const modelAsset = page.waitForResponse(response => /\/rnnoise-[\w-]+\.js$/.test(response.url()) && response.ok())
  await page.getByLabel('내용 음성 파일', { exact: true }).setInputFiles({
    name: 'ambient-hiss.wav', mimeType: 'audio/wav', buffer: withHiss(pcmWave(new Float32Array(16000)), 0.14),
  })
  await modelAsset
  await page.getByRole('group', { name: '내용 녹음 음원' }).getByText('ambient-hiss.wav').waitFor()
  await button('내용 음성 지우기').click()
  await button('목소리 저장').click()
  await page.getByText('이 브라우저에 목소리를 저장했습니다.').waitFor()
  const voices = page.getByRole('combobox', { name: '저장한 목소리' })
  const savedVoice = await voices.inputValue()
  await button('새 목소리').click()
  await voices.selectOption(savedVoice)
  await page.getByText('발성 모델 준비', { exact: true }).waitFor()
  await page.getByText('녹음 음색 모델 준비', { exact: true }).waitFor()
  await learnedTimbre.waitFor()

  // Previous releases stored the speaker profile without the newer reference calibration.
  await page.evaluate(id => new Promise((resolve, reject) => {
    const request = indexedDB.open('vocalis-lab', 1)
    request.onerror = () => reject(request.error)
    request.onsuccess = () => {
      const database = request.result
      const transaction = database.transaction('sessions', 'readwrite')
      const sessions = transaction.objectStore('sessions')
      const load = sessions.get(id)
      load.onsuccess = () => {
        const saved = load.result
        delete saved.inverse.speaker.revision
        delete saved.inverse.speaker.voiceprint
        delete saved.inverse.speaker.balance
        sessions.put(saved)
      }
      transaction.oncomplete = () => { database.close(); resolve() }
      transaction.onabort = () => { database.close(); reject(transaction.error) }
    }
  }), savedVoice)
  await page.reload()
  await voices.selectOption(savedVoice)
  await button('녹음으로 모델 다시 맞추기').waitFor()
  await message.fill('안녕하세요.')
  await button('텍스트 음성 만들기').click()
  await page.locator('.studio-result').getByText('녹음 기반 합성', { exact: true }).waitFor()
  assert.match(await page.locator('.studio-result').getAttribute('data-pronunciation') ?? '', /^korean-(supertonic|vits)$/)
  await page.getByText('녹음 음색 모델 준비', { exact: true }).waitFor()
  await button('녹음으로 모델 다시 맞추기').waitFor({ state: 'hidden' })

  await button('새 목소리').click()
  await page.getByRole('checkbox', { name: /이 목소리로 발성 모델/ }).check()
  const longTake = pcmWave(new Float32Array(122 * 16000))
  resonantRecording(184, [760, 1400, 2700, 3890], 48000).copy(longTake, 44 + 116 * 32000, 44)
  await page.getByLabel('기준 음성 파일', { exact: true }).setInputFiles({ name: 'long-reference.wav', mimeType: 'audio/wav', buffer: longTake })
  await page.getByText('long-reference.wav', { exact: true }).waitFor()
  await page.getByText('발성 모델 준비', { exact: true }).waitFor()
  assert.equal(Number(await referencePlayer.getByRole('slider', { name: '재생 위치' }).getAttribute('max')), 120)
  await nav('Dashboard')
  await page.getByText('120.0 s · 16 kHz · MONO').waitFor()

  await button('새 목소리').click()
  await page.getByRole('checkbox', { name: /이 목소리로 발성 모델/ }).check()
  const noisyReference = withHiss(resonantRecording(184, [760, 1400, 2700, 3890], 48000), 0.05, 11200, 6400)
  await page.getByLabel('기준 음성 파일', { exact: true }).setInputFiles({ name: 'noisy-reference.wav', mimeType: 'audio/wav', buffer: noisyReference })
  await page.getByText('발성 모델 준비', { exact: true }).waitFor()
  const recording = page.getByRole('group', { name: '기준 녹음 음원' })
  const cleaned = recording.getByRole('button', { name: '잡음 제거', exact: true })
  assert.equal(await cleaned.getAttribute('aria-pressed'), 'true')
  await recording.getByRole('button', { name: '원본', exact: true }).click()
  assert.equal(await cleaned.getAttribute('aria-pressed'), 'false')
  await cleaned.click()
  const [savedCleanup] = await Promise.all([page.waitForEvent('download'), button('잡음 제거 WAV 저장').click()])
  assert.equal(savedCleanup.suggestedFilename(), 'Vocalis-reference-cleaned.wav')
  const cleanupWave = await readFile(await savedCleanup.path())
  assert.equal(cleanupWave.length, noisyReference.length)
  assert.ok(prefixPower(cleanupWave, 6000) < 0.25 * prefixPower(noisyReference, 6000))
  assert.deepEqual(errors, [])
  console.log('Browser smoke passed: self-paced and long recording, noise reduction and WAV export, saved speaker profile, 3D model, browser-local voice model synthesis and conversion, recovery, and mobile.')
} catch (error) {
  if (process.env.GITHUB_ACTIONS) {
    const message = String(error.stack ?? error).replaceAll('%', '%25').replaceAll('\r', '%0D').replaceAll('\n', '%0A')
    console.error(`::error title=Browser smoke test::${message}`)
  }
  throw error
} finally {
  await browser?.close()
  server.kill()
  await rm(fixtures, { recursive: true, force: true })
}
