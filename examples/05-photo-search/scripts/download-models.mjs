/**
 * download-models.mjs
 *
 * Downloads the CLIP ViT-B/32 model files from HuggingFace into public/models/
 * and copies the ORT WASM runtime into public/ort-wasm/ so the app runs fully
 * offline after `npm run build`.
 *
 * Usage:
 *   node scripts/download-models.mjs
 *
 * Files downloaded/copied (~174 MB total):
 *   - config.json, preprocessor_config.json, tokenizer files  (~few KB)
 *   - onnx/vision_model_quantized.onnx                        (~89 MB)
 *   - onnx/text_model_quantized.onnx                          (~64 MB)
 */

import { mkdir, writeFile, access } from 'fs/promises'
import { existsSync } from 'fs'
import { join, dirname } from 'path'
import { fileURLToPath } from 'url'

const __dirname = dirname(fileURLToPath(import.meta.url))
const ROOT = join(__dirname, '..')

const MODEL_ID  = 'Xenova/clip-vit-base-patch32'
const HF_BASE   = `https://huggingface.co/${MODEL_ID}/resolve/main`
const OUT_DIR   = join(ROOT, 'public', 'models', MODEL_ID)

// All files needed by AutoProcessor, AutoTokenizer, CLIPVisionModelWithProjection,
// and CLIPTextModelWithProjection with dtype='q8'.
const FILES = [
  'config.json',
  'preprocessor_config.json',
  'tokenizer.json',
  'tokenizer_config.json',
  'special_tokens_map.json',
  'vocab.json',
  'onnx/vision_model_quantized.onnx',
  'onnx/text_model_quantized.onnx',
]

async function download(relPath) {
  const url     = `${HF_BASE}/${relPath}`
  const outPath = join(OUT_DIR, relPath)
  const outDir  = dirname(outPath)

  // Skip if already downloaded
  if (existsSync(outPath)) {
    console.log(`  skip  ${relPath}  (already exists)`)
    return
  }

  await mkdir(outDir, { recursive: true })

  console.log(`  fetch ${relPath}`)
  const res = await fetch(url)

  if (!res.ok) {
    if (res.status === 404) {
      console.log(`  404   ${relPath}  (optional — skipping)`)
      return
    }
    throw new Error(`HTTP ${res.status} fetching ${url}`)
  }

  const totalBytes = Number(res.headers.get('content-length') ?? 0)
  const chunks = []
  let received = 0
  let lastPct  = -1

  for await (const chunk of res.body) {
    chunks.push(chunk)
    received += chunk.length
    if (totalBytes > 0) {
      const pct = Math.round((received / totalBytes) * 100)
      if (pct !== lastPct && pct % 10 === 0) {
        process.stdout.write(`\r  fetch ${relPath}  ${pct}%`)
        lastPct = pct
      }
    }
  }

  if (totalBytes > 0) process.stdout.write('\n')

  const buf = Buffer.concat(chunks)
  await writeFile(outPath, buf)
  const mb = (buf.byteLength / 1024 / 1024).toFixed(1)
  console.log(`  done  ${relPath}  (${mb} MB)`)
}

async function copyOrtWasm() {
  const srcDir = join(ROOT, 'node_modules', '@huggingface', 'transformers', 'dist')
  const dstDir = join(ROOT, 'public', 'ort-wasm')
  await mkdir(dstDir, { recursive: true })

  const files = ['ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.wasm']
  for (const f of files) {
    const dst = join(dstDir, f)
    if (existsSync(dst)) { console.log(`  skip  ort-wasm/${f}  (already exists)`); continue }
    const { copyFile } = await import('fs/promises')
    await copyFile(join(srcDir, f), dst)
    console.log(`  copy  ort-wasm/${f}`)
  }
}

async function main() {
  console.log(`Downloading ${MODEL_ID} → public/models/\n`)
  for (const f of FILES) {
    await download(f)
  }

  console.log('\nCopying ORT WASM runtime → public/ort-wasm/\n')
  await copyOrtWasm()

  console.log('\nDone. Run `npm run dev` or `npm run build` — models load from disk, no network needed.')
}

main().catch(err => { console.error(err); process.exit(1) })
