/**
 * store.js — IndexedDB persistence via idb-keyval
 *
 * Two object stores in a single DB named "photo-search":
 *   embeddings: key = composite string, value = { embedding: Float32Array, metadata }
 *   feedback:   key = auto-incrementing id, value = { queryVector, clickedVector, ts }
 */

import { createStore, get, set, keys, del } from 'idb-keyval'

// Use separate DB names — idb-keyval opens each DB independently, so two stores
// in the same named DB can conflict on version upgrades when opened concurrently.
const embeddingStore = createStore('photo-search-embeddings', 'embeddings')
const feedbackStore  = createStore('photo-search-feedback',  'feedback')

let feedbackSeq = 0

/**
 * Persist an embedding to IndexedDB.
 * @param {string} key  — e.g. "photo.jpg:1712345678000" or "video.mp4:123:frame:4.5"
 * @param {Float32Array} embedding
 * @param {object} metadata — filename, type, thumbnail (data URL), timestamp?, etc.
 */
export async function saveEmbedding(key, embedding, metadata) {
  await set(key, { embedding, metadata }, embeddingStore)
}

/**
 * Load all persisted embeddings from IndexedDB.
 * @returns {Promise<Array<{ key: string, embedding: Float32Array, metadata: object }>>}
 */
export async function loadAllEmbeddings() {
  const allKeys = await keys(embeddingStore)
  const results = []
  for (const key of allKeys) {
    const record = await get(key, embeddingStore)
    if (record) {
      results.push({ key, embedding: record.embedding, metadata: record.metadata })
    }
  }
  return results
}

/**
 * Check whether a key is already indexed (avoids re-embedding on revisit).
 * @param {string} key
 * @returns {Promise<boolean>}
 */
export async function hasEmbedding(key) {
  const record = await get(key, embeddingStore)
  return record != null
}

/**
 * Delete a single embedding from IndexedDB.
 * @param {string} key
 */
export async function deleteEmbedding(key) {
  await del(key, embeddingStore)
}

/**
 * Save a feedback event (query + clicked item pair) for re-ranking.
 * @param {Float32Array} queryVector
 * @param {Float32Array} clickedVector
 */
export async function saveFeedback(queryVector, clickedVector) {
  const id = `fb_${Date.now()}_${feedbackSeq++}`
  await set(id, { queryVector, clickedVector, ts: Date.now() }, feedbackStore)
}

/**
 * Load all feedback events from IndexedDB.
 * @returns {Promise<Array<{ queryVector: Float32Array, clickedVector: Float32Array, ts: number }>>}
 */
export async function loadFeedback() {
  const allKeys = await keys(feedbackStore)
  const results = []
  for (const key of allKeys) {
    const record = await get(key, feedbackStore)
    if (record) results.push(record)
  }
  return results
}

/**
 * Wipe both stores — used by the "Clear index" button.
 */
export async function clearAll() {
  const embKeys = await keys(embeddingStore)
  for (const k of embKeys) await del(k, embeddingStore)

  const fbKeys = await keys(feedbackStore)
  for (const k of fbKeys) await del(k, feedbackStore)
}

/**
 * Serialize the entire index (embeddings + feedback) to a plain JSON-safe object.
 * Float32Arrays are converted to regular arrays for JSON serialization.
 * @returns {Promise<object>}
 */
export async function exportAll() {
  const embKeys = await keys(embeddingStore)
  const items = []
  for (const key of embKeys) {
    const record = await get(key, embeddingStore)
    if (record) items.push({ key, embedding: Array.from(record.embedding), metadata: record.metadata })
  }

  const fbKeys = await keys(feedbackStore)
  const feedback = []
  for (const key of fbKeys) {
    const record = await get(key, feedbackStore)
    if (record) feedback.push({
      key,
      queryVector:   Array.from(record.queryVector),
      clickedVector: Array.from(record.clickedVector),
      ts: record.ts,
    })
  }

  return { version: 1, exported: new Date().toISOString(), items, feedback }
}

/**
 * Restore an index exported by exportAll(). Merges into existing data —
 * items with matching keys are overwritten, new items are added.
 * @param {object} data — parsed JSON from an export file
 * @returns {Promise<number>} — count of items imported
 */
export async function importAll(data) {
  for (const item of data.items ?? []) {
    await set(item.key, {
      embedding: new Float32Array(item.embedding),
      metadata:  item.metadata,
    }, embeddingStore)
  }
  for (const fb of data.feedback ?? []) {
    await set(fb.key, {
      queryVector:   new Float32Array(fb.queryVector),
      clickedVector: new Float32Array(fb.clickedVector),
      ts: fb.ts,
    }, feedbackStore)
  }
  return data.items?.length ?? 0
}
