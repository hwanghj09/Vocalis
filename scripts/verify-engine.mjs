import { stat } from 'node:fs/promises'

for (const name of ['chimera_wasm.wasm', 'CHIMERA-LICENSE.txt', 'cmudict.txt.gz', 'CMUDICT-LICENSE.txt']) {
  const path = 'public/engine/' + name
  if (!await stat(path).then(file => file.size > 0, () => false)) {
    console.error('CHIMERA is missing. Run npm run engine before building.')
    process.exitCode = 1
    break
  }
}
