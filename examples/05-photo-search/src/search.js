/**
 * search.js — Cosine similarity search + attention-based re-ranking
 *
 * Uses two components from @ruvector/attention-unified-wasm:
 *   cosineSimilarity(a, b)              — scores each candidate
 *   WasmMultiHeadAttention(dim, heads)  — refines the query toward clicked items
 */

import init, { cosineSimilarity, WasmMultiHeadAttention }
  from '@ruvector/attention-unified-wasm'

// Initialize WASM module once at import time (top-level await, enabled by
// vite-plugin-top-level-await)
await init()

const DIM   = 512   // CLIP ViT-B/32 embedding dimension
const HEADS = 8     // attention heads (must divide DIM evenly)

/**
 * Score all items against queryVec and return the top-k ranked by similarity.
 *
 * @param {Float32Array} queryVec
 * @param {Array<{ key, embedding: Float32Array, metadata }>} allItems
 * @param {number} k
 * @returns {Array<{ key, embedding, metadata, score }>}
 */
export function search(queryVec, allItems, k = 24) {
  return allItems
    .map(item => ({ ...item, score: cosineSimilarity(queryVec, item.embedding) }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k)
}

/**
 * Re-rank candidates using WasmMultiHeadAttention over feedback click history.
 *
 * The attention mechanism produces a refined query that leans toward the
 * embeddings the user has previously clicked. If there is no feedback yet,
 * the original ranking is returned unchanged.
 *
 * @param {Float32Array} queryVec          — base CLIP embedding
 * @param {Array<object>} candidates       — output of search()
 * @param {Array<{ clickedVector: Float32Array }>} feedback
 * @returns {Array<object>}
 */
export function rerank(queryVec, candidates, feedback) {
  if (!feedback.length) return candidates

  const attn = new WasmMultiHeadAttention(DIM, HEADS)
  try {
    const clicked = feedback.map(f => f.clickedVector)
    const refined = attn.compute(queryVec, clicked, clicked)

    return candidates
      .map(c => ({ ...c, score: cosineSimilarity(refined, c.embedding) }))
      .sort((a, b) => b.score - a.score)
  } finally {
    attn.free()
  }
}
