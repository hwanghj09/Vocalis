export function transform(real: Float64Array, imag: Float64Array, inverse = false) {
  const size = real.length
  for (let i = 0, j = 0; i < size; i++) {
    if (i < j) {
      const r = real[i], q = imag[i]
      real[i] = real[j]; imag[i] = imag[j]
      real[j] = r; imag[j] = q
    }
    let bit = size >> 1
    while (bit > 0 && j & bit) { j ^= bit; bit >>= 1 }
    j ^= bit
  }
  for (let length = 2; length <= size; length *= 2) {
    const angle = (inverse ? 2 : -2) * Math.PI / length
    for (let j = 0; j < length / 2; j++) {
      const cosine = Math.cos(angle * j)
      const sine = Math.sin(angle * j)
      for (let i = j; i < size; i += length) {
        const k = i + length / 2
        const r = cosine * real[k] - sine * imag[k]
        const q = sine * real[k] + cosine * imag[k]
        real[k] = real[i] - r
        imag[k] = imag[i] - q
        real[i] += r
        imag[i] += q
      }
    }
  }
  if (inverse) for (let i = 0; i < size; i++) { real[i] /= size; imag[i] /= size }
}
