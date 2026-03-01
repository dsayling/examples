/**
 * main.js — UI coordination for private photo & video semantic search
 *
 * State:
 *   allItems — in-memory array of { key, embedding: Float32Array, metadata }
 *              populated from IndexedDB on startup, extended as new files arrive
 *
 * Startup sequence:
 *   1. loadAllEmbeddings() → populate allItems
 *   2. Update index stats
 *   3. Enable search input if allItems.length > 0
 *
 * File ingestion (drop / pick):
 *   Images → send embedImage to worker → saveEmbedding → push to allItems
 *   Videos → extractFrames → per frame: send embedImage → saveEmbedding
 *
 * Search (debounced 300ms):
 *   embedText → search() → rerank() → render grid
 *
 * Click on result → saveFeedback → rerank() → re-render
 * "Find similar" → use item.embedding as queryVec (skip text encoding)
 */

import { extractFrames, formatTimestamp } from './frames.js'
import { saveEmbedding, loadAllEmbeddings, hasEmbedding, saveFeedback, loadFeedback, clearAll, exportAll, importAll } from './store.js'
import { search, rerank } from './search.js'

// ── In-memory index ──────────────────────────────────────────────────────────
let allItems = []       // { key, embedding: Float32Array, metadata }
let queryVec = null     // last text/image query vector
let searchDebounce = null

// ── Worker ───────────────────────────────────────────────────────────────────
const worker = new Worker(new URL('./clip.worker.js', import.meta.url), { type: 'module' })

// Pending requests: id → { resolve, reject }
const pending = new Map()
let reqId = 0

function workerRequest(msg) {
  return new Promise((resolve, reject) => {
    const id = reqId++
    pending.set(id, { resolve, reject })
    worker.postMessage({ ...msg, id })
  })
}

worker.onmessage = (e) => {
  const { type, id, vector, error, file, status, progress } = e.data

  if (type === 'modelProgress') {
    updateModelProgress(file, status, progress)
    return
  }
  if (type === 'result') {
    pending.get(id)?.resolve(new Float32Array(vector))
    pending.delete(id)
    return
  }
  if (type === 'error') {
    pending.get(id)?.reject(new Error(error))
    pending.delete(id)
  }
}

// ── Model progress UI ─────────────────────────────────────────────────────────
const modelLabel      = document.getElementById('modelLabel')
const modelPct        = document.getElementById('modelPct')
const modelFill       = document.getElementById('modelFill')
const modelStatusText = document.getElementById('modelStatusText')

// Track which model files have been initiated and which have finished downloading.
// HuggingFace often sends chunked responses without content-length, so p.progress
// is always 0. We count completed files instead.
const filesInitiated = new Set()
const filesDone      = new Set()

function updateModelProgress(file, status, progress) {
  if (!file) return

  if (status === 'initiate' || status === 'download') filesInitiated.add(file)
  if (status === 'done' || status === 'ready')        filesDone.add(file)

  const total    = filesInitiated.size
  const done     = filesDone.size
  // If progress is available (content-length known), blend it in for the active file.
  // Otherwise fall back to counting completed files.
  const filePct  = (progress > 0 && status === 'download') ? progress : (status === 'done' ? 100 : 0)
  const overall  = total === 0 ? 0 : Math.round(((done * 100) + filePct) / Math.max(total, 1))
  const clamped  = Math.min(overall, 100)

  modelFill.style.width = `${clamped}%`
  modelPct.textContent  = `${clamped}%`

  if (done > 0 && done >= total && total > 0) {
    modelLabel.textContent      = 'Models ready'
    modelStatusText.textContent = 'CLIP vision + text encoders loaded'
  } else {
    modelLabel.textContent      = 'Downloading models…'
    modelStatusText.textContent = file.split('/').pop()
  }
}

// ── Stats UI ─────────────────────────────────────────────────────────────────
const statImages = document.getElementById('statImages')
const statFrames = document.getElementById('statFrames')

function updateStats() {
  const images = allItems.filter(i => i.metadata.type === 'image').length
  const frames = allItems.filter(i => i.metadata.type === 'frame').length
  statImages.textContent = images
  statFrames.textContent = frames
}

// ── Search UI ─────────────────────────────────────────────────────────────────
const searchInput = document.getElementById('searchInput')
const searchHint  = document.getElementById('searchHint')
const emptyState  = document.getElementById('emptyState')
const resultsGrid = document.getElementById('resultsGrid')

function enableSearch() {
  searchInput.disabled = false
  searchHint.textContent = `${allItems.length} items indexed — try "sunset", "dog", "indoor scene"…`
}

searchInput.addEventListener('input', () => {
  clearTimeout(searchDebounce)
  const q = searchInput.value.trim()
  if (!q) {
    showEmpty()
    return
  }
  searchDebounce = setTimeout(() => runTextSearch(q), 300)
})

async function runTextSearch(text) {
  queryVec = await workerRequest({ type: 'embedText', text })
  await renderResults()
}

async function renderResults() {
  if (!queryVec || !allItems.length) { showEmpty(); return }

  const top = search(queryVec, allItems, 24)
  const fb  = await loadFeedback()
  const ranked = rerank(queryVec, top, fb)

  showGrid(ranked)
}

function showEmpty() {
  emptyState.style.display = ''
  resultsGrid.style.display = 'none'
}

function showGrid(items) {
  emptyState.style.display = 'none'
  resultsGrid.style.display = ''
  resultsGrid.innerHTML = ''

  for (const item of items) {
    resultsGrid.appendChild(buildCard(item))
  }
}

function buildCard(item) {
  const { metadata, embedding, score } = item

  const card = document.createElement('div')
  card.className = 'result-card'

  const thumbWrap = document.createElement('div')
  thumbWrap.className = 'thumb-wrap'

  const img = document.createElement('img')
  img.src = metadata.thumbnail
  img.alt = metadata.filename
  thumbWrap.appendChild(img)

  // Score badge
  const scoreBadge = document.createElement('span')
  scoreBadge.className = 'score-badge'
  scoreBadge.textContent = score.toFixed(3)
  thumbWrap.appendChild(scoreBadge)

  // Timestamp badge for video frames
  if (metadata.type === 'frame' && metadata.timestamp != null) {
    const timeBadge = document.createElement('span')
    timeBadge.className = 'time-badge'
    timeBadge.textContent = `▶ ${formatTimestamp(metadata.timestamp)}`
    thumbWrap.appendChild(timeBadge)
  }

  const body = document.createElement('div')
  body.className = 'card-body'

  const fname = document.createElement('div')
  fname.className = 'filename'
  fname.title = metadata.filename
  fname.textContent = metadata.filename

  const similarBtn = document.createElement('button')
  similarBtn.className = 'similar-btn'
  similarBtn.textContent = 'Find similar'

  body.appendChild(fname)
  body.appendChild(similarBtn)
  card.appendChild(thumbWrap)
  card.appendChild(body)

  // Click card → log feedback → re-rank
  card.addEventListener('click', async (e) => {
    if (e.target === similarBtn) return
    if (queryVec) {
      await saveFeedback(queryVec, embedding)
      await renderResults()
    }
  })

  // "Find similar" → use this item's embedding as the query
  similarBtn.addEventListener('click', async (e) => {
    e.stopPropagation()
    queryVec = embedding
    searchInput.value = `Similar to: ${metadata.filename}`
    await renderResults()
  })

  return card
}

// ── Ingest UI ─────────────────────────────────────────────────────────────────
const ingestProgress = document.getElementById('ingestProgress')
const ingestText     = document.getElementById('ingestText')
const ingestFill     = document.getElementById('ingestFill')

function setIngestProgress(text, pct) {
  ingestProgress.classList.add('active')
  ingestText.textContent   = text
  ingestFill.style.width   = `${Math.round(pct)}%`
}
function clearIngestProgress() {
  ingestProgress.classList.remove('active')
  ingestFill.style.width = '0%'
}

// ── File ingestion ────────────────────────────────────────────────────────────
const THUMB_SIZE = 256

async function makeThumbnail(imageData) {
  const canvas = document.createElement('canvas')
  canvas.width  = THUMB_SIZE
  canvas.height = THUMB_SIZE
  const ctx = canvas.getContext('2d')

  // Draw the ImageData (could be from file or frame capture)
  const offscreen = document.createElement('canvas')
  offscreen.width  = imageData.width
  offscreen.height = imageData.height
  offscreen.getContext('2d').putImageData(imageData, 0, 0)
  ctx.drawImage(offscreen, 0, 0, THUMB_SIZE, THUMB_SIZE)

  return canvas.toDataURL('image/jpeg', 0.7)
}

async function fileToImageData(file) {
  return new Promise((resolve, reject) => {
    const img = new Image()
    const url = URL.createObjectURL(file)
    img.onload = () => {
      const canvas = document.createElement('canvas')
      canvas.width  = 224
      canvas.height = 224
      canvas.getContext('2d').drawImage(img, 0, 0, 224, 224)
      URL.revokeObjectURL(url)
      resolve(canvas.getContext('2d').getImageData(0, 0, 224, 224))
    }
    img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('Cannot load image')) }
    img.src = url
  })
}

async function ingestImage(file) {
  const key = `${file.name}:${file.lastModified}`
  if (await hasEmbedding(key)) return  // already indexed

  const imageData = await fileToImageData(file)
  const thumbnail  = await makeThumbnail(imageData)
  const embedding  = await workerRequest({ type: 'embedImage', imageData: {
    data: imageData.data,
    width: imageData.width,
    height: imageData.height,
  }})

  const metadata = { filename: file.name, type: 'image', thumbnail }
  await saveEmbedding(key, embedding, metadata)
  allItems.push({ key, embedding, metadata })
}

async function ingestVideo(file) {
  const frames = await extractFrames(file, (done, total) => {
    setIngestProgress(`${file.name} — extracting frames (${done}/${total})`, (done / total) * 50)
  })

  for (let i = 0; i < frames.length; i++) {
    const { timestamp, imageData } = frames[i]
    const key = `${file.name}:${file.lastModified}:frame:${timestamp.toFixed(2)}`

    if (await hasEmbedding(key)) continue

    setIngestProgress(`${file.name} — embedding frame ${i + 1}/${frames.length}`, 50 + (i / frames.length) * 50)

    const thumbnail = await makeThumbnail(imageData)
    const embedding = await workerRequest({ type: 'embedImage', imageData: {
      data: imageData.data,
      width: imageData.width,
      height: imageData.height,
    }})

    const metadata = { filename: file.name, type: 'frame', thumbnail, timestamp }
    await saveEmbedding(key, embedding, metadata)
    allItems.push({ key, embedding, metadata })
  }
}

async function ingestFiles(files) {
  const list = Array.from(files)
  if (!list.length) return

  for (let i = 0; i < list.length; i++) {
    const file = list[i]
    setIngestProgress(`Processing ${file.name} (${i + 1}/${list.length})…`, (i / list.length) * 100)

    if (file.type.startsWith('image/')) {
      await ingestImage(file)
    } else if (file.type.startsWith('video/')) {
      await ingestVideo(file)
    }

    updateStats()
    enableSearch()
  }

  clearIngestProgress()

  // Re-run search if there's an active query
  if (queryVec) await renderResults()
}

// ── Drop zone ─────────────────────────────────────────────────────────────────
const dropZone  = document.getElementById('dropZone')
const fileInput = document.getElementById('fileInput')

dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('drag-over') })
dropZone.addEventListener('dragleave', ()  => dropZone.classList.remove('drag-over'))
dropZone.addEventListener('drop', (e) => {
  e.preventDefault()
  dropZone.classList.remove('drag-over')
  ingestFiles(e.dataTransfer.files)
})
fileInput.addEventListener('change', () => {
  ingestFiles(fileInput.files)
  fileInput.value = ''  // reset so same file can be picked again
})

// ── Clear button ──────────────────────────────────────────────────────────────
document.getElementById('clearBtn').addEventListener('click', async () => {
  if (!confirm('Clear all indexed photos, video frames, and feedback? This cannot be undone.')) return
  await clearAll()
  allItems = []
  queryVec = null
  searchInput.disabled = true
  searchInput.value = ''
  searchHint.textContent = 'Add photos or videos to enable search'
  updateStats()
  showEmpty()
})

// ── Export ────────────────────────────────────────────────────────────────────
document.getElementById('exportBtn').addEventListener('click', async () => {
  if (!allItems.length) return
  const data = await exportAll()
  const blob = new Blob([JSON.stringify(data)], { type: 'application/json' })
  const url  = URL.createObjectURL(blob)
  const a    = document.createElement('a')
  a.href     = url
  a.download = `photo-search-index-${new Date().toISOString().slice(0, 10)}.json`
  a.click()
  URL.revokeObjectURL(url)
})

// ── Import ────────────────────────────────────────────────────────────────────
document.getElementById('importInput').addEventListener('change', async (e) => {
  const file = e.target.files[0]
  if (!file) return
  try {
    const data = JSON.parse(await file.text())
    const count = await importAll(data)
    allItems = await loadAllEmbeddings()
    updateStats()
    if (allItems.length > 0) enableSearch()
    if (queryVec) await renderResults()
    alert(`Imported ${count} item${count === 1 ? '' : 's'}.`)
  } catch (err) {
    alert(`Import failed: ${err.message}`)
  }
  e.target.value = ''
})

// ── Startup ───────────────────────────────────────────────────────────────────
async function init() {
  modelStatusText.textContent = 'Models load on first file — add photos or videos to begin'

  allItems = await loadAllEmbeddings()
  updateStats()

  if (allItems.length > 0) {
    enableSearch()
  }
}

init()
