import { env, InferenceSession } from 'onnxruntime-web/wasm'
import ortModule from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url'
import ortWasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'

env.wasm.numThreads = 1
env.wasm.wasmPaths = {
  mjs: new URL(ortModule, import.meta.url).href,
  wasm: new URL(ortWasm, import.meta.url).href,
}

export function loadVoiceModel(engineUrl: string, name: string) {
  const url = new URL(`../voice-models/${name}.onnx`, engineUrl)
  return InferenceSession.create(url.href, { executionProviders: ['wasm'] })
}
