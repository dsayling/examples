# Example 05: ruvector WASM — Concept Proposals

This document details eight proposed directions for a fifth example demonstrating
ruvector's WASM-layer components. Examples 1–4 use ruvector's native Node.js
bindings (a compiled Rust binary via NAPI-RS). The WASM approach replaces that
binary with WebAssembly equivalents that run in browsers, edge functions, and
any environment where native addons are unavailable or undesirable.

---

## The WASM stack, briefly

The ruvector ecosystem publishes several WASM sub-packages alongside the main
Node.js package:

| Package | What it provides |
|---|---|
| `@ruvector/rvf-wasm` | Raw vector store: HNSW index compiled to WASM |
| `@ruvector/attention-unified-wasm` | `WasmGNNLayer`, `WasmMultiHeadAttention`, `WasmFlashAttention` — the neural components ruvector uses internally |
| `@ruvector/learning-wasm` | `WasmMicroLoRA`, `WasmScopedLoRA`, `WasmTrajectoryBuffer` — online weight adapters |
| `@ruvector/economy-wasm` | CRDT-based credit ledgers, reputation scores — collaborative filtering primitives |
| `@ruvector/attention-unified-wasm` | Mamba SSM and other attention variants |

Embeddings are handled separately by **Transformers.js** (`@huggingface/transformers`
v3), which runs ONNX models in the browser via its own WASM/WebGPU runtime. The two
libraries compose naturally: Transformers.js produces a float array, ruvector stores
and searches it.

Persistence in the browser uses **IndexedDB** instead of the REDB files used by the
native binary. The GNN learned state accumulates per-device, in the browser,
with no server involvement.

---

## What goes to external APIs

The central difference from examples 1–4: **in a pure search scenario, nothing
reaches Anthropic, OpenAI, or any external API.** Every computation happens
inside the browser's WASM sandbox. The only exception is if a generation step
is added on top of the search results (e.g., "summarize these results"), in
which case you control exactly what snippet is sent.

| Step | Examples 1–4 (Ollama / LangChain) | WASM examples |
|---|---|---|
| Embedding | Text sent to Ollama (local) or cloud API | Text/image/audio processed inside browser WASM — never leaves device |
| Vector search | Inside ruvector native binary (local) | Inside `@ruvector/rvf-wasm` inside browser — never leaves device |
| GNN re-ranking | Inside ruvector native binary (local) | Inside `@ruvector/attention-unified-wasm` inside browser — never leaves device |
| Generation | Text sent to Ollama / cloud LLM | Optional. If added: only the generated prompt snippet is sent |
| Persistence | REDB files on Docker volume / cloud bucket | IndexedDB in the user's browser — never leaves device |

---

## Example A — Private document semantic search

**The problem.** People accumulate documents they need to search later — meeting
notes, research papers, contracts, medical records, journal entries. Cloud
search services (Google Drive, Notion) ingest the content to build their
indexes. That is unacceptable for sensitive material.

**What it does.**
- User opens a static web page served from any host (GitHub Pages, a USB stick,
  a local `python -m http.server`)
- Drops or picks files via the browser File API: PDF, plain text, markdown
- Transformers.js (`nomic-embed-text-v1`, 768-dim) chunks and embeds each document
  client-side in a Web Worker, so the main thread stays responsive
- Chunks are indexed in `@ruvector/rvf-wasm` backed by IndexedDB
- User types a natural language query; the GNN layer (`@ruvector/attention-unified-wasm`)
  re-ranks results based on which results they have previously opened
- Results show the matching chunk plus the source document and page number
- Everything persists in IndexedDB — close the tab and reopen, the index is still
  there

**Technology stack.**

| Component | Package | Download size |
|---|---|---|
| Text embeddings | `@huggingface/transformers` + `nomic-embed-text-v1` | ~66 MB (int8 quantized, cached after first load) |
| Vector store | `@ruvector/rvf-wasm` | ~few MB |
| GNN re-ranking | `@ruvector/attention-unified-wasm` | ~few MB |
| Bundler | Vite 6 | build-time only |

**Data flow.**

```
User's files → File API (browser) → chunked in memory
  → Transformers.js ONNX runtime (WASM, browser) → float[768]
  → @ruvector/rvf-wasm index (browser memory + IndexedDB)

Search query (text) → Transformers.js → float[768]
  → @ruvector/rvf-wasm.search() → top-k chunks
  → @ruvector/attention-unified-wasm GNN re-rank
  → rendered results

Nothing → external API
```

**External API calls: zero.**

**Deployment.** A `dist/` folder of static assets. No server. No API key.
Deploy to GitHub Pages with `gh-pages`, Netlify drop, S3 static hosting, or
run locally. The model weights download from HuggingFace on first load and
are cached by the browser's Cache API indefinitely.

**Why WASM specifically.** A native Node.js server would require the user to
install Node, run a process, manage ports. The documents being indexed are
exactly the kind that users won't upload to a cloud indexing service. WASM
removes both barriers: no install, no upload.

**Realistic limitations.**
- First load: ~70 MB model download (progressive, background)
- Large document sets (thousands of pages) will take time to index on first run
- IndexedDB storage quota varies by browser; Chrome allows ~80% of available disk,
  Safari caps at ~1 GB per origin

---

## Example B — Cloudflare Workers edge semantic search

**The problem.** A knowledge base, documentation site, or FAQ needs semantic
search. Running a server just for search is expensive and introduces latency.
Cloudflare Workers cannot load native Node.js binaries (`.node` files are
forbidden in the Workers runtime), so the native ruvector package is
completely unusable in this environment.

**What it does.**
- A build script runs offline (on CI or a developer's machine) and pre-builds
  a vector index from the content corpus — markdown files, JSON records,
  whatever the data source is
- The pre-built binary index blob is uploaded to Cloudflare KV at deploy time
- At runtime, a Cloudflare Worker loads the index blob from KV into WASM memory
  (cold start: ~50ms; warm: ~5ms because KV is edge-local)
- The Worker receives a search query, embeds it using a lightweight ONNX model
  running in the Worker's WASM sandbox, searches the in-memory index, and
  returns ranked results as JSON
- The Worker then optionally calls a Claude or GPT API to generate a summary
  of the top results — this is the only step that touches an external API

**Technology stack.**

| Component | Where it runs | Notes |
|---|---|---|
| Index build | CI / developer machine | Node.js, native ruvector, runs once |
| Index blob | Cloudflare KV | Uploaded as a binary asset at deploy time |
| Embeddings (query-time) | Cloudflare Worker WASM sandbox | Lightweight model, <5ms per query |
| Vector search | `@ruvector/rvf-wasm` in Worker | Loaded from KV blob |
| LLM summary (optional) | External API call from Worker | Only the top-k result snippets are sent |
| Deploy | `wrangler publish` | Single command, no server provisioning |

**Data flow.**

```
[Build time — runs once, on CI]
Corpus files → native ruvector (Node.js) → binary index blob → Cloudflare KV

[Runtime — per query, at the edge]
Search query → Cloudflare Worker
  → lightweight ONNX embedder (WASM, in-Worker) → float[384]
  → @ruvector/rvf-wasm.search() → top-k results

[Optional generation step]
  top-k snippets (text only, ~500 tokens) → Claude / GPT API → summary
  summary + raw results → JSON response
```

**External API calls: zero for pure search. One call (top-k snippets only) if
generation is added.**

**Deployment.** `wrangler publish`. No VMs, no containers, no load balancers.
Runs in 300+ edge locations globally. Cost: Cloudflare Workers free tier covers
100,000 requests/day; paid tier is $0.50 per million requests.

**Why WASM specifically.** This is the one example where WASM is not optional —
it is the only mechanism that works. Native `.node` binaries are rejected by
the Workers runtime. Every other approach (serverless with a container, Lambda
with a layer, etc.) introduces cold starts, VPC configuration, and per-request
compute costs that WASM avoids.

**Realistic limitations.**
- Cloudflare Worker memory limit: 128 MB (free) / 512 MB (paid). The index size
  must fit within this
- WASM startup cost on cold start is ~30–80ms depending on blob size
- The embedded ONNX model must be small (≤50 MB) to stay within memory limits —
  rules out CLIP large or nomic-embed-text-v1; use `all-MiniLM-L6-v2` (384-dim,
  22 MB) instead

---

## Example C — Browser extension: semantic browsing history search

**The problem.** "I read something about distributed tracing last week but I
can't find it." Browser history search is exact-match on URL and title. Even
full-text search across saved pages requires a server (Pocket, Readwise) that
stores your reading history on their infrastructure.

**What it does.**
- A Chrome/Firefox extension (Manifest V3) intercepts page visits via the
  `tabs.onUpdated` API
- When a page finishes loading, the extension's background Service Worker reads
  the page's main content (via a content script), chunked to the first ~2000
  tokens
- A Web Worker running Transformers.js embeds the page content and stores the
  vector in `@ruvector/rvf-wasm`, persisted to IndexedDB
- The extension adds a browser action popup: a search bar that queries the
  indexed history semantically
- The GNN layer learns which results you actually navigate to and surfaces them
  higher in future similar queries
- No sync, no account, no server. The index lives entirely in the extension's
  IndexedDB storage

**Technology stack.**

| Component | Context | Notes |
|---|---|---|
| Page content extraction | Content script (injected into pages) | Reads `document.body.innerText`, strips boilerplate |
| Embeddings | Background Service Worker + Web Worker | Transformers.js with `all-MiniLM-L6-v2` (22 MB) |
| Vector store | Background Service Worker | `@ruvector/rvf-wasm` + IndexedDB |
| Search UI | Extension popup (HTML/JS) | Communicates with Service Worker via `chrome.runtime.sendMessage` |
| GNN learning | Background Service Worker | `@ruvector/attention-unified-wasm` updates on result click |

**Data flow.**

```
Page load → content script → page text (in-memory, browser only)
  → extension Service Worker → Transformers.js (Web Worker, WASM) → float[384]
  → @ruvector/rvf-wasm index (IndexedDB, browser only)

Search query → extension popup → Service Worker
  → Transformers.js embed → float[384]
  → @ruvector/rvf-wasm.search() → results
  → popup renders results, user clicks one
  → click logged → GNN weight update (local)

Nothing → external API
```

**External API calls: zero.**

**Deployment.** Pack the extension (`zip dist/`) and load unpacked for local
use, or publish to the Chrome Web Store / Firefox Add-on store. No backend to
deploy. Model weights are bundled in the extension package (not fetched at
runtime) to comply with Chrome Web Store's Content Security Policy.

**Why WASM specifically.** Chrome Manifest V3 Service Workers are ephemeral
(they spin down after ~30 seconds of inactivity). There is no persistent
Node.js process. The native ruvector binary requires a Node.js process and a
filesystem. WASM + IndexedDB is the correct architecture for the extension
context.

**Realistic limitations.**
- Manifest V3 limits extension package size to 10 MB for Chrome Web Store
  distribution. Bundling `all-MiniLM-L6-v2` (22 MB) requires sideloading the
  model or fetching it on first install from a self-hosted URL
- The Service Worker may be killed mid-indexing on a slow page; the extension
  must handle partial writes gracefully
- Private/incognito pages are not accessible by default

---

## Example D — Static site e-commerce product search

**The problem.** A small shop, marketplace, or catalog has hundreds to a few
thousand products. Elasticsearch is $95/month minimum. Algolia is $0.50 per
1,000 search operations. Both require ongoing server operations and send
product data to a third party. For a Shopify custom storefront, GitHub Pages
store, or Jamstack site, there is no server to run a search index on.

**What it does.**
- A build script (run at deploy time, not at query time) loads all product
  records, generates embeddings for each using native ruvector + Ollama or
  a cloud embedding API, and serializes the entire index as a binary blob
- That blob is checked into the repository or uploaded as a build artifact and
  served as a static file alongside the HTML
- In the browser, the static index blob is fetched once, loaded into
  `@ruvector/rvf-wasm`, and all subsequent searches run locally with zero
  network requests
- Search is instant after the index loads (~200ms for a 5,000-product catalog)
- The GNN layer learns per-session click patterns, meaning returning visitors
  get better results based on their own browsing behavior
- Adding a product: regenerate and re-deploy the index blob (CI runs the build
  script, exactly like regenerating a static site)

**Technology stack.**

| Component | Where | Notes |
|---|---|---|
| Index build | CI or developer machine | Node.js + native ruvector, runs at deploy time |
| Embeddings (build time) | CI / Ollama / cloud API | Whichever is available at build time; result is the blob |
| Index blob | Static file server (CDN) | Fetched once by the browser, cached aggressively |
| Vector search (query time) | `@ruvector/rvf-wasm` in browser | Loaded from blob, runs locally |
| Text embedding (query time) | Transformers.js `all-MiniLM-L6-v2` | Same model used at build time |
| GNN re-ranking | `@ruvector/attention-unified-wasm` | Per-session, IndexedDB-persisted |

**Data flow.**

```
[Build time — CI, runs on every deploy]
Product records → native ruvector + embedding model → binary index blob
  → uploaded as static asset

[Runtime — browser, per user]
index.bin (static file) → fetch once → loaded into @ruvector/rvf-wasm (memory)

Search query (text) → Transformers.js (WASM) → float[384]
  → @ruvector/rvf-wasm.search() → product records
  → GNN re-rank by session click history
  → rendered results

Nothing → external API
```

**External API calls: zero at runtime. Build-time only (if using a cloud
embedding API to generate the index).**

**Deployment.** `npm run build` produces a `dist/` folder containing the
static site plus `index.bin`. Push to GitHub, Netlify auto-deploys. Total
ongoing infrastructure cost: $0 (within CDN free tiers for typical catalog
sizes).

**Why WASM specifically.** The static site constraint is absolute — there is
nowhere to run a Node.js server. Pre-building the index and loading it as a
static asset is the only architecture that works. Native ruvector cannot run
in the browser; `@ruvector/rvf-wasm` can.

**Realistic limitations.**
- The index blob grows with catalog size: roughly 1 KB per product for 512-dim
  embeddings, so 10,000 products ≈ 10 MB blob. Acceptable.
- Index updates require a full rebuild and redeploy. Fine for catalogs that
  change infrequently; not suitable for real-time inventory.
- Real-time personalization across sessions requires IndexedDB (already
  included); cross-device personalization is not possible without a backend.

---

## Example E — Private local photo library search (CLIP)

**The problem.** Photo libraries grow to tens of thousands of images over years.
Google Photos and Apple Photos offer semantic search by indexing your photos
on their servers. Users who need privacy — medical images, legal evidence,
personal photography, sensitive personal moments — cannot use those services.
Existing local tools (digiKam, Shotwell) use tags and filenames, not semantics.

**What it does.**
- User opens the page and selects a folder of photos via the File System Access
  API (or drags files onto the page)
- Photos are processed client-side: Transformers.js loads the CLIP ViT-B/32
  vision encoder (89 MB int8 quantized) and embeds each image into a 512-dim
  vector
- Embeddings are indexed in `@ruvector/rvf-wasm` with metadata (filename,
  date, thumbnail as a data URL)
- Indexing runs in a Web Worker with a progress indicator; the main thread
  stays interactive throughout
- The user types a natural language query ("sunset over water",
  "kids birthday party", "close-up of a dog")
- Transformers.js runs the CLIP text encoder to embed the query — same 512-dim
  space as the images — and searches the index
- Results show photo thumbnails ranked by cosine similarity
- The user can also search by dropping in a reference image ("find photos
  similar to this one") — the image is embedded and used as the query vector
- The GNN layer (`@ruvector/attention-unified-wasm`) re-ranks based on which
  results the user has previously opened, improving over time for each user's
  taste
- The index persists in IndexedDB; re-adding the same folder on the next visit
  skips already-indexed files (checked by filename + last-modified date)

**Technology stack.**

| Component | Package | Download size |
|---|---|---|
| Image embeddings | `@huggingface/transformers` CLIP ViT-B/32 vision encoder | 89 MB (int8) |
| Text embeddings | `@huggingface/transformers` CLIP ViT-B/32 text encoder | 64 MB (int8) |
| Vector store | `@ruvector/rvf-wasm` | ~few MB |
| GNN re-ranking | `@ruvector/attention-unified-wasm` | ~few MB |
| Image access | File System Access API or `<input type="file">` | Browser native |
| Persistence | IndexedDB (via ruvector WASM) | Browser native |

**Data flow.**

```
User's photo files → File API (browser, no upload) → pixel data in memory
  → CLIP vision encoder (WASM, Web Worker) → float[512]
  → @ruvector/rvf-wasm index (browser memory + IndexedDB)

Text query → CLIP text encoder (WASM) → float[512]
  → @ruvector/rvf-wasm.search() → top-k photos
  → GNN re-rank → thumbnail results rendered

Reference image query → CLIP vision encoder → float[512]
  → same search pipeline

Nothing → external API. Photos never leave the device.
```

**External API calls: zero.**

**Deployment.** Static HTML/JS/WASM. No server required. Run locally with
`npx serve dist` or deploy to any static host.

**Why WASM specifically.** The privacy requirement is absolute. Uploading photos
to a server — even a self-hosted one — breaks the privacy guarantee. WASM in
the browser is the only architecture where the pixels never exist outside the
user's machine. Additionally, CLIP is a multimodal model: it produces vectors
for both images and text in the same space, enabling cross-modal search. This
is not a capability the native ruvector package exposes; it requires Transformers.js
as the embedding layer.

**Realistic limitations.**
- First load: 89 MB (vision) + 64 MB (text) = 153 MB total download. Cached
  after first load. On a 100 Mbps connection: ~13 seconds.
- Indexing speed: roughly 2–5 images per second on a modern CPU with WASM;
  faster with WebGPU. A 10,000-photo library takes ~30 minutes to index
  initially. Progress is saved continuously to IndexedDB.
- Safari WebGPU has memory limits that may prevent loading the vision encoder on
  older iPhones. Fall back to WASM for broad compatibility.
- No support for RAW formats (Canon CR3, Nikon NEF). JPEG, PNG, WebP, HEIC
  (in Safari) work natively.

---

## Example F — Audio sample / sound library finder (CLAP)

**The problem.** Professional audio sample libraries contain hundreds of
thousands of sounds. Sound designers, composers, and game developers spend
significant time manually browsing folders tagged with inconsistent metadata.
The libraries are often expensive and under NDA — they cannot be uploaded to
any cloud indexing service.

**What it does.**
- User selects a folder of audio samples (`.wav`, `.mp3`, `.flac`, `.ogg`)
  via the File System Access API
- Transformers.js loads the CLAP (Contrastive Language-Audio Pretraining) audio
  encoder (78 MB int8 quantized), which puts audio and text in the same 512-dim
  vector space
- Each sample is decoded (Web Audio API) and embedded client-side
- Embeddings are indexed in `@ruvector/rvf-wasm` with metadata: filename, duration,
  sample rate, and a waveform thumbnail (computed from the decoded audio buffer)
- The user types a description: "punchy 808 kick", "eerie ambient drone",
  "footsteps on gravel", "distorted guitar riff"
- The CLAP text encoder embeds the query and searches the audio index
- Results show the filename, waveform thumbnail, and a play button (no file upload
  — played directly from the File handle via the Web Audio API)
- The user can also search by reference audio: drag in a sound, embed it with
  the CLAP audio encoder, search for acoustically similar samples
- GNN re-ranking adapts to which samples the user actually plays after a search

**Technology stack.**

| Component | Package | Download size |
|---|---|---|
| Audio embeddings | `@huggingface/transformers` CLAP audio encoder (`Xenova/larger_clap_general`) | 78 MB (int8) |
| Text embeddings | `@huggingface/transformers` CLAP text encoder | 127 MB (int8) |
| Audio decoding | Web Audio API `AudioContext.decodeAudioData()` | Browser native |
| Vector store | `@ruvector/rvf-wasm` | ~few MB |
| GNN re-ranking | `@ruvector/attention-unified-wasm` | ~few MB |
| Persistence | IndexedDB | Browser native |

**Data flow.**

```
Audio files → File API (browser, no upload) → decoded PCM buffer (Web Audio API)
  → CLAP audio encoder (WASM, Web Worker) → float[512]
  → @ruvector/rvf-wasm index (browser memory + IndexedDB)

Text query → CLAP text encoder (WASM) → float[512]
  → @ruvector/rvf-wasm.search() → top-k samples
  → GNN re-rank → waveform thumbnails + play buttons rendered

Reference audio query → CLAP audio encoder → float[512]
  → same search pipeline

Nothing → external API. Audio files never leave the device.
```

**External API calls: zero.**

**Deployment.** Static HTML/JS/WASM. The CLAP text encoder (127 MB) is the
largest download; cached after first load. Deploy to any static host or run
as a local Electron app for a desktop-grade UX.

**Why WASM specifically.** The proprietary and commercial value of professional
sample libraries makes cloud indexing untenable — both legally (NDA/license
terms) and practically (users won't upload 500 GB of samples). WASM runs
entirely on the user's machine. The CLAP model is also a multimodal model that
only exists as an ONNX export for browser use; there is no Ollama-style local
server equivalent with the same cross-modal capability.

**Realistic limitations.**
- Total model download: 205 MB (78 MB audio + 127 MB text encoders). Cached
  after first load.
- Audio indexing speed: depends on sample length and CPU. A 2-second sample
  takes ~100ms to embed on WASM. A 10,000-sample library takes ~20 minutes on
  initial index.
- The CLAP model used here (`larger_clap_general`) is trained on general audio.
  It performs well on descriptive queries but may underperform on highly
  technical audio engineering terminology.
- Very long samples (>30 seconds) need to be chunked and averaged; the current
  CLAP model expects ~10 seconds of input.

---

## Example G — Meeting and lecture clip finder (Whisper + embeddings)

**The problem.** A two-hour meeting recording is useless as a reference document.
"Skip to where we discussed the API redesign" is not something any video player
can do. Transcription services (Otter.ai, Fireflies) are excellent but store
your recordings on their servers — a serious concern for legal calls, strategy
sessions, medical consultations, or anything under NDA.

**What it does.**
- User opens the page and loads a video or audio file (`.mp4`, `.webm`, `.mp3`,
  `.m4a`, `.wav`) via the File API — the file stays on disk, only a stream
  reference is held in memory
- The audio track is extracted via the Web Audio API
- Transformers.js runs Whisper (base model, ~150 MB with WebGPU acceleration)
  to transcribe the entire recording client-side, producing a time-stamped
  transcript (word-level timestamps)
- The transcript is segmented into ~30-second chunks, preserving sentence
  boundaries, each chunk annotated with its start/end timestamp
- Each chunk is embedded with a text embedding model and indexed in
  `@ruvector/rvf-wasm`, with metadata including the timestamp range and a short
  snippet
- The user types a natural language query: "when did we discuss rollback strategy",
  "find the part where Sarah talks about the budget"
- Results show matching transcript segments with their timestamps; clicking one
  seeks the media player to that exact moment
- The GNN layer learns which segments the user actually navigates to, surfacing
  the most useful parts of recordings faster over time
- The full index (transcript + embeddings) persists in IndexedDB keyed by a
  hash of the file, so reopening the same recording is instant

**Technology stack.**

| Component | Package | Notes |
|---|---|---|
| Transcription | `@huggingface/transformers` Whisper base | ~150 MB; WebGPU ~3x faster than WASM-only |
| Text embeddings | `@huggingface/transformers` `all-MiniLM-L6-v2` | 22 MB; one model for both chunk and query embedding |
| Audio extraction | Web Audio API | Browser native; no server |
| Video playback | HTML `<video>` element | File handle, no upload |
| Vector store | `@ruvector/rvf-wasm` | |
| GNN re-ranking | `@ruvector/attention-unified-wasm` | |
| Persistence | IndexedDB | Transcript + embeddings cached by file hash |

**Data flow.**

```
Video/audio file → File API (browser, no upload)
  → Web Audio API → PCM audio stream (in memory, browser only)
  → Whisper (WASM or WebGPU, Web Worker) → timestamped transcript (local)
  → chunked into 30s segments with timestamps
  → all-MiniLM-L6-v2 (WASM) → float[384] per chunk
  → @ruvector/rvf-wasm index (browser memory + IndexedDB)

Text query → all-MiniLM-L6-v2 (WASM) → float[384]
  → @ruvector/rvf-wasm.search() → top-k transcript segments
  → GNN re-rank → segment cards with timestamps rendered
  → user clicks segment → <video>.currentTime = segment.start

Nothing → external API. Recording never leaves the device.
```

**External API calls: zero.**

**Deployment.** Static HTML/JS/WASM. The most compute-intensive example here —
recommend serving via `localhost` for the best WebGPU acceleration experience.
For a production internal tool, a simple `node server.mjs` serving the static
`dist/` folder is sufficient; no database, no file storage.

**Why WASM specifically.** The privacy requirement is non-negotiable for the
target use cases. Legal strategy calls, medical consultations, and board-level
strategy sessions cannot be sent to a transcription API. Whisper running
entirely in the browser via WASM/WebGPU is the only path to a useful product
in these contexts. A secondary benefit: the WASM approach works completely
offline after the model is cached — useful in environments with restricted
outbound network access.

**Realistic limitations.**
- Whisper transcription speed: ~0.3× real-time on CPU-only WASM (a 1-hour
  meeting takes ~3 hours to transcribe). With WebGPU (Chrome 113+, Firefox 141+):
  ~1× to 3× real-time, so a 1-hour meeting transcribes in 20–60 minutes.
- Whisper base is less accurate than the larger models; for technical content
  or non-native English speakers, Whisper medium (~450 MB) is noticeably better
  but heavier.
- The `<video>` File API reference requires the file to remain at the same path;
  moving the file breaks playback (though the transcript index remains).
- Long recordings (>4 hours) will produce large IndexedDB entries; Safari's
  1 GB storage quota may be reached on devices with large libraries.

---

## Example H — Live webcam visual product / specimen finder (CLIP)

**The problem.** A warehouse worker needs to identify an unmarked part. A field
biologist needs to identify a plant or insect. A shop assistant needs to find
a matching product. In each case, they have the object in front of them and a
catalog to search — but searching by text requires knowing the name, which is
exactly what they don't know.

**What it does.**
- A build script pre-computes CLIP image embeddings for every item in a catalog
  (products, species, components) and serializes them as a static binary blob
- The user opens the page on any device with a camera (phone, tablet, laptop)
- The page loads the static index blob and the CLIP vision encoder (89 MB int8)
- The camera feed is displayed; a "search" button (or continuous mode) captures
  a frame, embeds it with CLIP, and searches the pre-built catalog index
- Results show the top matching catalog entries with similarity scores and images
- For reference: the GNN layer (`@ruvector/attention-unified-wasm`) learns
  per-device click patterns over many searches, improving ranking for that
  specific user's query style
- Works fully offline after the initial page load — relevant for warehouse
  environments or field use with poor connectivity

**Technology stack.**

| Component | Where | Notes |
|---|---|---|
| Image embeddings (catalog) | Build-time CI, native ruvector | Runs once per catalog update |
| Image embeddings (query) | Browser, `@huggingface/transformers` CLIP ViT-B/32 vision encoder | 89 MB int8, cached |
| Camera frame capture | `getUserMedia()` + Canvas API | Browser native |
| Vector store | `@ruvector/rvf-wasm` | Loaded from static blob |
| GNN re-ranking | `@ruvector/attention-unified-wasm` | Per-device, IndexedDB |
| Static index | Pre-built binary blob, served as static file | Fetched once, cached |

**Data flow.**

```
[Build time — runs once per catalog update]
Catalog images → native ruvector + CLIP vision encoder → binary index blob
  → uploaded to CDN / static host

[Runtime — per search, on-device]
index.bin (static CDN) → fetch once → @ruvector/rvf-wasm (memory, cached IndexedDB)

Camera frame → getUserMedia() → canvas.drawImage() → pixel data (browser only)
  → CLIP vision encoder (WASM, Web Worker) → float[512]
  → @ruvector/rvf-wasm.search() → top-k catalog matches
  → GNN re-rank → results rendered

Nothing → external API. Camera frames never leave the device.
```

**External API calls: zero at runtime. Build-time embedding generation only.**

**Deployment.** Static HTML/JS/WASM + the pre-built `catalog.bin` file. Mobile
browsers support `getUserMedia()` fully. Deployable to GitHub Pages, S3 +
CloudFront, or served locally. For catalog updates: re-run the build script
and redeploy (exactly like updating a static site).

**Why WASM specifically.** Sending camera frames to a cloud vision API introduces
unacceptable latency (~500ms round-trip vs ~50ms local), cost (per-image
pricing), and privacy exposure (camera feed leaves the device). WASM enables
~50ms inference on a mobile device with WebGPU, which is fast enough for a
point-and-search UX. The static pre-built index means zero per-query server
costs regardless of search volume.

**Realistic limitations.**
- CLIP ViT-B/32 accuracy for product matching: good for visually distinctive
  products; struggles with visually similar items that differ only in text labels
  (e.g., different SKUs of the same product family). Hybrid text+image search
  mitigates this.
- Webcam frame rate: CLIP embedding takes ~50ms with WebGPU, ~200ms with WASM-only.
  Continuous "live" mode is achievable with WebGPU; button-triggered mode is
  more practical for WASM-only.
- Catalog size: each item requires one 512-dim float32 vector = 2 KB. A 50,000-item
  catalog blob is ~100 MB — manageable but should be chunked and loaded
  progressively for very large catalogs.
- Safari on iOS limits `getUserMedia()` resolution; frame quality affects
  embedding accuracy.

---

## Comparison summary

| | A (doc search) | B (edge/Workers) | C (extension) | D (static shop) | E (photos) | F (audio) | G (meeting) | H (webcam) |
|---|---|---|---|---|---|---|---|---|
| Deployment | Static site | Cloudflare Workers | Browser extension | Static site | Static site | Static site | Static (local) | Static site |
| Embedding modality | Text | Text | Text | Text | Image + Text | Audio + Text | Text (via ASR) | Image |
| External API at query time | None | None | None | None | None | None | None | None |
| Model download (first load) | ~66 MB | ~22 MB (edge) | ~22 MB (bundled) | ~22 MB | ~153 MB | ~205 MB | ~172 MB | ~89 MB |
| Persistence | IndexedDB | Cloudflare KV | IndexedDB | IndexedDB + session | IndexedDB | IndexedDB | IndexedDB | IndexedDB |
| GNN learning | Per-user, local | Per-session | Per-user, local | Per-session | Per-user, local | Per-user, local | Per-user, local | Per-user, local |
| Shared learning across users | No | No (unless KV updated) | No | No | No | No | No | No |
| Why WASM is required | Privacy, no-install | Workers ban native binaries | No persistent process | No server exists | Privacy (photos) | Privacy (samples) | Privacy (recordings) | Latency + privacy |
| Multimedia | No | No | No | No | Yes (images) | Yes (audio) | Yes (audio/video) | Yes (camera) |
