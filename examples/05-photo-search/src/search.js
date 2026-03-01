/**
 * search.js — Cosine similarity search + GNN-based re-ranking
 *
 * Uses components from @ruvector/attention-unified-wasm:
 *   cosineSimilarity(a, b)                        — scores each candidate
 *   WasmGNNLayer(dim, dim, heads, 0.0)            — graph-attends candidates to neighbors
 */

import init, { cosineSimilarity, WasmGNNLayer }
  from '@ruvector/attention-unified-wasm'

// Initialize WASM module once at import time (top-level await, enabled by
// vite-plugin-top-level-await)
await init()

const DIM   = 512   // CLIP ViT-B/32 embedding dimension
const HEADS = 8     // attention heads (must divide DIM evenly)

// Lazy GNN singleton — created once on first rerank() call
let _gnn = null
function getGNN() {
  if (!_gnn) _gnn = new WasmGNNLayer(DIM, DIM, HEADS, 0.0)
  return _gnn
}

/** L2-normalize a Float32Array in-place, returning the result. */
function normalizeVec(v) {
  let norm = 0
  for (let i = 0; i < v.length; i++) norm += v[i] * v[i]
  norm = Math.sqrt(norm)
  if (norm < 1e-9) return v
  const out = new Float32Array(v.length)
  for (let i = 0; i < v.length; i++) out[i] = v[i] / norm
  return out
}

/**
 * Combine an array of signed concept chips into a single query vector via
 * algebraic CLIP vector math: embed("sunset") + embed("beach") − embed("people")
 *
 * @param {Array<{ sign: 1|-1, embedding: Float32Array }>} chips
 * @returns {Float32Array} L2-normalised sum
 */
export function combineChips(chips) {
  const sum = new Float32Array(DIM)
  for (const { sign, embedding } of chips) {
    for (let i = 0; i < DIM; i++) sum[i] += sign * embedding[i]
  }
  return normalizeVec(sum)
}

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
 * Re-rank candidates using WasmGNNLayer: each candidate attends to its visual
 * neighbors in the result graph, producing a refined embedding used for scoring.
 *
 * Feedback clicks bias the effective query toward clicked items before scoring.
 *
 * @param {Float32Array} queryVec             — base CLIP embedding
 * @param {Array<object>} candidates          — output of search()
 * @param {Array<{ clickedVector: Float32Array }>} feedback
 * @returns {Array<object>}
 */
export function rerank(queryVec, candidates, feedback) {
  if (!candidates.length) return candidates

  // Blend feedback into effectiveQuery: q = normalize(q + 0.3/n * Σ clicked)
  let effectiveQuery = queryVec
  if (feedback.length) {
    const q = new Float32Array(queryVec)
    const w = 0.3 / feedback.length
    for (const f of feedback) {
      for (let i = 0; i < DIM; i++) q[i] += w * f.clickedVector[i]
    }
    effectiveQuery = normalizeVec(q)
  }

  try {
    const gnn = getGNN()

    const refined = candidates.map(candidate => {
      // Find top-8 neighbors by cosine similarity (excluding self)
      const others = candidates.filter(c => c !== candidate)
      if (others.length === 0) {
        return { ...candidate, score: cosineSimilarity(effectiveQuery, candidate.embedding) }
      }

      const withSim = others
        .map(c => ({ c, sim: cosineSimilarity(candidate.embedding, c.embedding) }))
        .sort((a, b) => b.sim - a.sim)
        .slice(0, 8)

      const neighborEmbs  = withSim.map(n => n.c.embedding)
      const edgeWeights   = new Float32Array(withSim.map(n => Math.max(0, n.sim)))
      const refinedEmb    = gnn.forward(candidate.embedding, neighborEmbs, edgeWeights)

      return { ...candidate, score: cosineSimilarity(effectiveQuery, refinedEmb) }
    })

    return refined.sort((a, b) => b.score - a.score)
  } catch {
    // Fallback to plain cosine if GNN throws
    return candidates
      .map(c => ({ ...c, score: cosineSimilarity(effectiveQuery, c.embedding) }))
      .sort((a, b) => b.score - a.score)
  }
}

/**
 * Cluster items into k groups using k-means++ over cosine distance.
 * Returns clusters sorted by size (largest first).
 *
 * @param {Array<{ key, embedding: Float32Array, metadata }>} items
 * @param {number} k
 * @returns {Array<{ centroid: Float32Array, items: Array }>}
 */
export function clusterItems(items, k) {
  if (!items.length || k <= 0) return []
  k = Math.min(k, items.length)

  const embs = items.map(i => i.embedding)

  // K-means++ initialization: distance-squared seeding
  const centerIndices = [Math.floor(Math.random() * embs.length)]
  while (centerIndices.length < k) {
    const dists = embs.map((e, idx) => {
      if (centerIndices.includes(idx)) return 0
      const maxSim = Math.max(...centerIndices.map(ci => cosineSimilarity(e, embs[ci])))
      return Math.max(0, 1 - maxSim)   // cosine distance
    })
    const total = dists.reduce((s, d) => s + d * d, 0)
    if (total < 1e-9) break

    let r = Math.random() * total
    let chosen = 0
    for (let i = 0; i < dists.length; i++) {
      r -= dists[i] * dists[i]
      if (r <= 0) { chosen = i; break }
    }
    centerIndices.push(chosen)
  }

  let centroids = centerIndices.map(i => embs[i].slice())
  const assignments = new Int32Array(embs.length)

  // 15 iterations of k-means
  for (let iter = 0; iter < 15; iter++) {
    // Assign each point to nearest centroid
    for (let i = 0; i < embs.length; i++) {
      let bestSim = -Infinity, bestK = 0
      for (let j = 0; j < k; j++) {
        const sim = cosineSimilarity(embs[i], centroids[j])
        if (sim > bestSim) { bestSim = sim; bestK = j }
      }
      assignments[i] = bestK
    }

    // Recompute centroids as normalised sum of assigned embeddings
    const newCentroids = Array.from({ length: k }, () => new Float32Array(DIM))
    const counts = new Int32Array(k)
    for (let i = 0; i < embs.length; i++) {
      const c = assignments[i]
      for (let d = 0; d < DIM; d++) newCentroids[c][d] += embs[i][d]
      counts[c]++
    }
    for (let j = 0; j < k; j++) {
      if (counts[j] > 0) centroids[j] = normalizeVec(newCentroids[j])
    }
  }

  // Build cluster objects
  const clusters = Array.from({ length: k }, (_, j) => ({ centroid: centroids[j], items: [] }))
  for (let i = 0; i < embs.length; i++) clusters[assignments[i]].items.push(items[i])

  return clusters
    .filter(c => c.items.length > 0)
    .sort((a, b) => b.items.length - a.items.length)
}
