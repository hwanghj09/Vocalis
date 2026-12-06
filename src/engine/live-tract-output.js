class LiveTractOutput extends AudioWorkletProcessor {
  constructor() {
    super()
    this.blocks = []
    this.pending = 0
    this.offset = 0
    this.buffering = true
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
    while (this.blocks.length + this.pending < 3) {
      this.input.postMessage(0)
      this.pending++
    }
  }

  process(_inputs, [channels]) {
    if (this.buffering && this.blocks.length < 2) return true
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
    if (written < out.length) this.buffering = true
    this.refill()
    return true
  }
}

registerProcessor('vocalis-live-tract', LiveTractOutput)
