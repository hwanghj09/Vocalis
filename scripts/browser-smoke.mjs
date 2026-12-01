import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { setTimeout as delay } from 'node:timers/promises'
import { chromium } from 'playwright-core'

const url = 'http://127.0.0.1:4173/Vocalis/'
const server = spawn(process.execPath, ['node_modules/vite/bin/vite.js', 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort', '--base', '/Vocalis/'], { stdio: 'inherit' })
let browser
try {
  for (let i = 0; ; i++) {
    if (i === 100 || server.exitCode !== null) throw new Error('Vite preview did not start')
    if (await fetch(url).then(response => response.ok, () => false)) break
    await delay(100)
  }
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined, args: ['--enable-unsafe-swiftshader', '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] })
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })
  page.setDefaultTimeout(30_000)
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  const button = name => page.getByRole('button', { name, exact: typeof name === 'string' })
  const nav = label => page.getByRole('navigation').getByRole('button', { name: new RegExp(label) }).click()
  const resultTable = () => page.getByRole('table').first()
  await page.goto(url)
  await page.getByText('20.0 s · 16 kHz · MONO').waitFor()
  assert.equal(await page.getByRole('img', { name: 'STFT 스펙트로그램' }).count(), 1)
  assert.match(await page.locator('.metric').first().innerText(), /1\d\d\.\d Hz/)
  if (process.env.VOCALIS_SCREENSHOT) await page.screenshot({ path: process.env.VOCALIS_SCREENSHOT, fullPage: true })

  await nav('Analysis Lab')
  await button('역추정 실행').click()
  await page.getByText('선택된 분석 구간', { exact: true }).waitFor()
  await page.getByText('전달함수 포먼트 RMSE').waitFor()

  await nav('Audio Lab')
  assert.equal(await button('파일 선택').isDisabled(), true)
  await page.getByRole('checkbox').check()
  const frames = 16000 * 3
  const wav = Buffer.alloc(44 + frames * 2)
  wav.write('RIFF'); wav.writeUInt32LE(wav.length - 8, 4); wav.write('WAVEfmt ', 8)
  wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22)
  wav.writeUInt32LE(16000, 24); wav.writeUInt32LE(32000, 28); wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34)
  wav.write('data', 36); wav.writeUInt32LE(frames * 2, 40)
  for (let i = 0; i < frames; i++) wav.writeInt16LE(Math.round(7000 * Math.sin(2 * Math.PI * 184 * i / 16000)), 44 + i * 2)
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
  assert.deepEqual(errors, [])
  console.log('Browser smoke passed: input, playback, inverse fitting, physics, WASM/3D, export, recovery, deletion, mobile.')
} finally {
  await browser?.close()
  server.kill()
}
