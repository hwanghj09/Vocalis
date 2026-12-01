class VocalisRecorder extends AudioWorkletProcessor {
  buffer = new Float32Array(2048)
  used = 0
  active = true

  constructor() {
    super()
    this.port.onmessage = () => {
      if (this.used) this.send()
      this.port.postMessage("finished")
      this.active = false
    }
  }

  send() {
    const data = this.buffer.slice(0, this.used)
    this.port.postMessage(data, [data.buffer])
    this.used = 0
  }

  process(inputs) {
    if (!this.active) return false
    const input = inputs[0]?.[0]
    if (input) {
      this.buffer.set(input, this.used)
      this.used += input.length
      if (this.used === this.buffer.length) this.send()
    }
    return true
  }
}
registerProcessor('vocalis-recorder', VocalisRecorder)
