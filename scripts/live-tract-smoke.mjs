import assert from 'node:assert/strict'
import { writeFile } from 'node:fs/promises'

export async function captureLiveTract(page) {
  await page.addInitScript(() => {
    const connect = AudioNode.prototype.connect
    const TractNode = AudioWorkletNode
    const live = new WeakSet()
    window.AudioWorkletNode = class extends TractNode {
      constructor(context, name, options) {
        super(context, name, options)
        if (name === 'vocalis-live-tract') live.add(this)
      }
    }
    AudioNode.prototype.connect = function (destination, ...ports) {
      if (live.has(this) && destination instanceof GainNode) {
        const context = this.context
        const tap = context.createScriptProcessor(1024, 1, 1)
        const capture = { rate: context.sampleRate, blocks: [], context }
        window.tractCapture = capture
        tap.onaudioprocess = event => capture.blocks.push(Array.from(event.inputBuffer.getChannelData(0)))
        connect.call(destination, tap)
        connect.call(tap, context.destination)
      }
      return connect.call(this, destination, ...ports)
    }
  })
}

// Estimate the period of a stable vowel and compare the distribution of its harmonics.
function spectrum(samples, rate, target) {
  const step = 4
  const values = samples.filter((_, i) => i % step === 0)
  const period = rate / step / target
  const strength = lag => {
    let dot = 0, past = 0, current = 0
    for (let i = lag; i < values.length; i++) {
      dot += values[i] * values[i - lag]
      past += values[i - lag] ** 2
      current += values[i] ** 2
    }
    return dot / Math.sqrt(past * current)
  }
  let best = 0, peak = -1
  for (let lag = Math.round(period * 0.87); lag <= Math.round(period * 1.15); lag++) {
    const score = strength(lag)
    if (score > peak) { best = lag; peak = score }
  }
  assert.ok(peak > 0.7, `Expected stable voicing near ${target} Hz, correlation ${peak}`)
  const left = strength(best - 1), right = strength(best + 1)
  const f0 = rate / step / (best + 0.5 * (left - right) / (left + right - 2 * peak))
  const harmonic = []
  for (let h = 1; h <= 18; h++) {
    let real = 0, imaginary = 0
    for (let i = 0; i < values.length; i++) {
      const angle = 2 * Math.PI * h * f0 * step * i / rate
      const value = values[i] * (0.5 - 0.5 * Math.cos(2 * Math.PI * i / values.length))
      real += value * Math.cos(angle)
      imaginary += value * Math.sin(angle)
    }
    harmonic.push(real ** 2 + imaginary ** 2)
  }
  const total = harmonic.reduce((sum, value) => sum + value, 0)
  return { f0, harmonic: harmonic.map(value => value / total) }
}

function toWave(samples, rate) {
  const wave = Buffer.alloc(44 + samples.length * 2)
  wave.write('RIFF'); wave.writeUInt32LE(wave.length - 8, 4); wave.write('WAVEfmt ', 8)
  wave.writeUInt32LE(16, 16); wave.writeUInt16LE(1, 20); wave.writeUInt16LE(1, 22)
  wave.writeUInt32LE(rate, 24); wave.writeUInt32LE(rate * 2, 28)
  wave.writeUInt16LE(2, 32); wave.writeUInt16LE(16, 34)
  wave.write('data', 36); wave.writeUInt32LE(samples.length * 2, 40)
  for (let i = 0; i < samples.length; i++) wave.writeInt16LE(Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), 44 + 2 * i)
  return wave
}

export async function verifyLiveTract(page) {
  const button = name => page.getByRole('button', { name, exact: true })
  await button('내 발성기관으로 말하기').click()
  const panel = page.getByRole('group', { name: '발성기관 실시간 합성' })
  const view = panel.getByRole('img')
  // Wait for the initial drawing before using its pixels to check restoration.
  await page.waitForFunction(() => document.querySelector('.live-tract canvas')?.height > 150)
  const initial = await view.evaluate(canvas => canvas.toDataURL())
  const baseF0 = parseFloat(await panel.locator('strong').innerText())
  const reset = button('기준값으로 되돌리기')
  const marks = []
  const measure = async (label, target) => {
    const start = await page.evaluate(() => window.tractCapture.blocks.length)
    // Allow the playback queue and CHIMERA's articulators to settle before the measurement.
    await page.waitForFunction(index => window.tractCapture.blocks.length >= index + 30, start)
    const { rate, samples } = await page.evaluate(index => ({ rate: window.tractCapture.rate,
      samples: window.tractCapture.blocks.slice(index + 19, index + 30).flat(),
    }), start)
    for (let i = 0; i < samples.length; i += 1024) {
      assert.ok(samples.slice(i, i + 1024).some(sample => Math.abs(sample) > 0.0002), `Silence during ${label}`)
    }
    const result = spectrum(samples, rate, target)
    marks.push({ label, seconds: (start + 19) * 1024 / rate, f0: result.f0 })
    return result
  }
  const difference = (left, right) => left.harmonic.reduce((sum, power, i) => sum + Math.abs(power - right.harmonic[i]), 0) * 0.5

  await button('지속 모음 재생').click()
  await page.waitForFunction(() => window.tractCapture?.blocks.length > 2)
  const baseline = await measure('baseline', baseF0)
  for (const label of ['혀 위치', '입술 모양', '턱 벌리기']) {
    await panel.getByRole('slider', { name: label }).press('End')
    await page.waitForFunction(before => document.querySelector('.live-tract canvas').toDataURL() !== before, initial)
    const moved = await measure(label, baseF0)
    const change = difference(baseline, moved)
    marks.at(-1).harmonicChange = change
    assert.ok(change > 0.05, `${label} did not affect the sound: ${change}`)
    assert.ok(Math.abs(moved.f0 / baseline.f0 - 1) < 0.025, `${label} changed the pitch instead of resonance`)
    await reset.click()
    await page.waitForFunction(before => document.querySelector('.live-tract canvas').toDataURL() === before, initial)
  }
  const pitch = panel.getByRole('slider', { name: '지속 모음 음높이' })
  for (let i = 0; i < 5; i++) await pitch.press('ArrowUp')
  const raised = await measure('+5 semitones', baseF0 * 2 ** (5 / 12))
  assert.ok(Math.abs(12 * Math.log2(raised.f0 / baseline.f0) - 5) < 0.3)
  await reset.click()
  const restored = await measure('reset', baseF0)
  assert.ok(difference(baseline, restored) < 0.07)
  assert.ok(Math.abs(baseline.f0 - restored.f0) < 1)
  if (process.env.VOCALIS_TRACT_WAV) {
    const { samples, rate } = await page.evaluate(() => ({ samples: window.tractCapture.blocks.flat(), rate: window.tractCapture.rate }))
    await writeFile(process.env.VOCALIS_TRACT_WAV, toWave(samples, rate))
  }
  console.log('Live tract audio', JSON.stringify(marks))
  await button('지속 모음 정지').click()
  await page.waitForFunction(() => window.tractCapture.context.state === 'closed')
  await page.setViewportSize({ width: 390, height: 844 })
  const touch = await page.context().newCDPSession(page)
  await touch.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 1 })
  const tap = async (locator, right = false) => {
    // After resizing from desktop, force the target into the mobile viewport
    // and wait until layout and hit testing agree on the point to be touched.
    await locator.evaluate(element => element.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' }))
    const handle = await locator.elementHandle()
    await page.waitForFunction(({ element, right }) => {
      const box = element.getBoundingClientRect()
      const target = document.elementFromPoint(box.x + (right ? box.width - 12 : box.width / 2), box.y + box.height / 2)
      return target && (target === element || element.contains(target))
    }, { element: handle, right })
    const box = await locator.boundingBox()
    const point = { x: box.x + (right ? box.width - 12 : box.width / 2), y: box.y + box.height / 2 }
    await handle.dispose()
    await touch.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [point] })
    await touch.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
  }
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390)
  await tap(button('지속 모음 재생'))
  await button('지속 모음 정지').waitFor()
  try {
    await page.waitForFunction(() => window.tractCapture.context.state === 'running' && window.tractCapture.blocks.some(block => block.some(value => Math.abs(value) > 0.0002)))
  } catch (error) {
    console.error('Mobile tract state', await page.evaluate(() => ({
      context: window.tractCapture?.context.state, blocks: window.tractCapture?.blocks.length,
      alert: document.querySelector('.live-tract [role="alert"]')?.textContent,
    })))
    throw error
  }
  const jaw = panel.getByRole('slider', { name: '턱 벌리기' })
  await tap(jaw, true)
  await page.waitForFunction(() => Number(document.querySelector('.live-tract input[aria-label="턱 벌리기"]')?.value) > 0)
  await tap(button('텍스트로 말하기'))
  await page.waitForFunction(() => window.tractCapture.context.state === 'closed')
  await touch.send('Emulation.setTouchEmulationEnabled', { enabled: false })
  await touch.detach()
  await page.setViewportSize({ width: 1440, height: 1000 })
}
