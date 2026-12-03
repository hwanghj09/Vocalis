import { stat } from 'node:fs/promises'

for (const name of ['chimera_wasm.wasm', 'CHIMERA-LICENSE.txt', 'cmudict.txt.gz', 'CMUDICT-LICENSE.txt']) {
  const path = 'public/engine/' + name
  if (!await stat(path).then(file => file.size > 0, () => false)) {
    console.error('CHIMERA is missing. Run npm run engine before building.')
    process.exitCode = 1
    break
  }
}

for (const name of ['openvoice_speaker.onnx', 'openvoice_converter_q8.onnx', 'campplus_q8.onnx', 'korean_vits_q8.onnx', 'korean_vits_tokens.txt', 'espeak-ng.js', 'espeak-ng.data']) {
  if (!await stat('public/voice-models/' + name).then(file => file.size > 0, () => false)) {
    console.error('Speech models are missing. Install onnx==1.23.2 and run npm run voice-models before building.')
    process.exitCode = 1
    break
  }
}
