import { stat } from 'node:fs/promises'

for (const path of ['public/engine/chimera_wasm.wasm', 'public/engine/CHIMERA-LICENSE.txt']) {
  if (!await stat(path).then(file => file.size > 0, () => false)) {
    console.error('CHIMERA is missing. Run npm run engine before building.')
    process.exitCode = 1
    break
  }
}
