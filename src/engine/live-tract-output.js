const QUEUE_BLOCKS = 4
const MAX_QUEUE_BLOCKS = 8

class LiveTractOutput extends AudioWorkletProcessor {
  constructor() {
    super()
    this.blocks = []
    this.pending = 0
    this.queueBlocks = QUEUE_BLOCKS
    this.offset = 0
    this.buffering = true
    this.fadeFrames = Math.max(1, Math.round(sampleRate * 0.004))
    this.gain = 0
    this.last = 0
    this.port.onmessage = ({ data: port }) => {
      this.input = port
      port.onmessage = ({ data: block }) => {
        this.pending--
        this.blocks.push(block)
      }
      this.refill()
    }
  }

  refill() {
    while (this.blocks.length + this.pending < this.queueBlocks) {
      this.input.postMessage(0)
      this.pending++
    }
  }

  process(_inputs, [channels]) {
    if (!this.input || (this.buffering && this.blocks.length < this.queueBlocks - 1)) return true
    this.buffering = false
    const [out] = channels
    let written = 0
    while (written < out.length && this.blocks.length) {
      const block = this.blocks[0]
      const count = Math.min(out.length - written, block.length - this.offset)
      out.set(block.subarray(this.offset, this.offset + count), written)
      written += count
      this.offset += count
      if (this.offset === block.length) {
        this.blocks.shift()
        this.offset = 0
      }
    }
    // Smooth the onset after buffering rather than switching a voiced waveform on abruptly.
    for (let i = 0; i < written && this.gain < 1; i++) {
      this.gain = Math.min(1, this.gain + 1 / this.fadeFrames)
      out[i] *= this.gain
    }
    if (written < out.length) {
      // A slow rendering block can exhaust the queue. Fade the available tail
      // and buffer again, preventing a hard edge at silence.
      if (written) {
        const fade = Math.min(written, this.fadeFrames)
        for (let i = 0; i < fade; i++) out[written - fade + i] *= (fade - 1 - i) / fade
      } else {
        const fade = Math.min(out.length, this.fadeFrames)
        for (let i = 0; i < fade; i++) out[i] = this.last * (fade - 1 - i) / fade
      }
      this.buffering = true
      this.gain = 0
      // A larger queue absorbs timing jitter on slower devices after an underrun.
      this.queueBlocks = Math.min(MAX_QUEUE_BLOCKS, this.queueBlocks + 2)
    }
    this.last = out[out.length - 1]
    this.refill()
    return true
  }
}

registerProcessor('vocalis-live-tract', LiveTractOutput)
