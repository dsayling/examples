/**
 * clip.worker.js — Web Worker for CLIP embedding
 *
 * Loads CLIP ViT-B/32 vision + text encoders lazily on first request.
 * Reports model download progress to the main thread.
 *
 * Message API:
 *   IN  { type: 'embedImage', id, imageData: { data, width, height } }
 *   IN  { type: 'embedText',  id, text }
 *   OUT { type: 'result',        id, vector: number[] }
 *   OUT { type: 'modelProgress', file, progress }
 *   OUT { type: 'error',         id, error }
 */

import {
  env,
  AutoProcessor,
  AutoTokenizer,
  CLIPVisionModelWithProjection,
  CLIPTextModelWithProjection,
  RawImage,
} from '@huggingface/transformers'

// Serve models from public/models/ (downloaded via `npm run download:models`).
// In browser/webworker context allowLocalModels is false by default — must opt in.
// localModelPath already defaults to '/models/' which matches our public/ layout.
env.allowLocalModels = true
env.allowRemoteModels = false   // block HuggingFace fallback; fail fast if local files are missing

// ORT WASM runtime — served locally in production builds (public/ort-wasm/ → dist/ort-wasm/).
// In dev mode Vite intercepts dynamic imports of .mjs files from public/ and rejects them,
// so we fall through to transformers.js's default (jsDelivr CDN) during development.
if (import.meta.env.PROD) {
  env.backends.onnx.wasm.wasmPaths = '/ort-wasm/'
}

const MODEL_ID = 'Xenova/clip-vit-base-patch32'

let processor = null
let tokenizer = null
let visionModel = null
let textModel = null
let loadingPromise = null

function progressCallback(p) {
  // HuggingFace often can't report content-length (chunked transfer), so p.progress
  // is undefined. Instead we forward status so the main thread can track
  // which files have completed ('done') vs are in-flight ('download'/'initiate').
  self.postMessage({
    type: 'modelProgress',
    file: p.file,
    status: p.status,             // 'initiate' | 'download' | 'done' | 'ready'
    progress: p.progress ?? 0,   // 0–100 when available, 0 when unknown
  })
}

async function loadModels() {
  if (processor) return
  if (loadingPromise) return loadingPromise

  loadingPromise = (async () => {
    const opts = { dtype: 'q8', progress_callback: progressCallback }

    processor   = await AutoProcessor.from_pretrained(MODEL_ID)
    tokenizer   = await AutoTokenizer.from_pretrained(MODEL_ID)
    visionModel = await CLIPVisionModelWithProjection.from_pretrained(MODEL_ID, opts)
    textModel   = await CLIPTextModelWithProjection.from_pretrained(MODEL_ID, opts)
  })()

  return loadingPromise
}

async function embedImage({ id, imageData }) {
  await loadModels()

  const { data, width, height } = imageData
  // RawImage expects Uint8ClampedArray or Uint8Array, channels=4 (RGBA)
  const raw = new RawImage(new Uint8ClampedArray(data), width, height, 4)
  const inputs = await processor(raw)
  const { image_embeds } = await visionModel(inputs)
  const vector = Array.from(image_embeds.data)

  self.postMessage({ type: 'result', id, vector })
}

async function embedText({ id, text }) {
  await loadModels()

  const tokenized = tokenizer(text, { padding: true, truncation: true })
  const { text_embeds } = await textModel(tokenized)
  const vector = Array.from(text_embeds.data)

  self.postMessage({ type: 'result', id, vector })
}

self.onmessage = async (e) => {
  const msg = e.data
  try {
    if (msg.type === 'embedImage') {
      await embedImage(msg)
    } else if (msg.type === 'embedText') {
      await embedText(msg)
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: msg.id, error: err.message ?? String(err) })
  }
}
