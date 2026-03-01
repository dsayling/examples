# Deploying Example 4 to Production (GCP Cloud Run)

This guide answers: *how would you actually run this BDD converter as a real
service — not a toy — on Google Cloud Platform?*

The three things that need rethinking for production:

1. **Ollama** — you can't run a local inference server inside Cloud Run
2. **ruvector's learned state** — Cloud Run instances are ephemeral; any state
   accumulated by the GNN re-ranking layer disappears when the container stops
3. **Stateless HTTP** — the current script is a one-shot CLI tool; a service
   needs a request/response boundary

---

## The LLM & Embeddings problem: drop Ollama

Ollama requires a persistent server process and ideally a GPU. Cloud Run
supports GPUs (preview as of 2025), but provisioning a GPU instance just to
run `llama3.2` is expensive overkill when managed inference APIs exist.

Because the code uses **LangChain**, swapping the provider is two lines:

```js
// Current (local Ollama)
import { OllamaEmbeddings, ChatOllama } from '@langchain/ollama';
const embeddings = new OllamaEmbeddings({ model: 'nomic-embed-text' });
const llm        = new ChatOllama({ model: 'llama3.2', temperature: 0.2 });

// Option A: Vertex AI (native GCP — recommended)
import { VertexAIEmbeddings } from '@langchain/google-vertexai';
import { ChatVertexAI }       from '@langchain/google-vertexai';
const embeddings = new VertexAIEmbeddings({ model: 'text-embedding-004' }); // 768 dims — matches nomic-embed-text exactly
const llm        = new ChatVertexAI({ model: 'gemini-1.5-flash', temperature: 0.2 });

// Option B: OpenAI
import { OpenAIEmbeddings } from '@langchain/openai';
import { ChatOpenAI }       from '@langchain/openai';
const embeddings = new OpenAIEmbeddings({ model: 'text-embedding-3-small' }); // 1536 dims — update VectorDB({ dimensions: 1536 })
const llm        = new ChatOpenAI({ model: 'gpt-4o-mini', temperature: 0.2 });
```

Vertex AI `text-embedding-004` produces 768-dimensional vectors — the same as
`nomic-embed-text` — so you don't need to change `VectorDB({ dimensions: 768 })`
or re-embed your corpus when switching.

---

## The unified bucket: one place for everything

All persistent data lives in a single Cloud Storage bucket (or MinIO bucket
locally). This means there is one place to look, one set of IAM permissions,
and one thing to back up:

```
bdd-corpus/
├── corpus/
│   ├── glossary.json        ← source-of-truth domain glossary
│   └── steps.json           ← source-of-truth BDD step library
├── index/
│   ├── glossary.tar.gz      ← ruvector file snapshot (includes learned weights)
│   └── steps.tar.gz         ← ruvector file snapshot (includes learned weights)
├── feedback/
│   └── events.jsonl         ← append-only log: queryId, scenarioKey, acceptedScenario, timestamp
└── scenarios/
    └── {reqId}/
        └── {isoTimestamp}.feature  ← raw Gherkin, one file per /convert call
```

**Corpus data** changes when the team edits the glossary or step library —
infrequent, deliberate updates.

**Index snapshots** change every time the container shuts down gracefully —
they capture the current learned state so the next container starts exactly
where this one left off.

**Feedback log** is the durable audit trail of what the team accepted.
It is append-only and queryable (download and grep, or load into BigQuery).
If the index is ever lost, the feedback log is the source of truth to replay.

---

## Persistence mechanics

### Why not Cloud Storage FUSE directly?

ruvector uses **memory-mapped files** (`memmap2`) for vector data. mmap
requires a real local filesystem. Cloud Storage FUSE doesn't support mmap
reliably, so you can't point `storagePath` directly at a mounted GCS bucket.
The index files must live on local disk (`/tmp` or a Docker named volume),
which both Cloud Run and GCE provide.

### How the index survives deployments

ruvector's `storagePath` constructor option writes all index data — including
the GNN learned weights — to a local file automatically. No explicit
`save()` calls are needed. To make that survive a container stop:

```
┌─────────────────────────────────────────────────────┐
│                                                     │
│  Container starts                                   │
│    1. Check local volume for existing index files   │
│    2. If found → open directly (warm restart)       │
│    3. If not → download index/*.tar.gz from bucket  │
│    4. If no snapshot → build from corpus JSON       │
│       (embed + insert) → upload fresh snapshot      │
│                                                     │
│  Container receives SIGTERM (deploy / scale-down)   │
│    1. tar the storagePath files                     │
│    2. Upload to index/*.tar.gz in bucket            │
│    3. Exit                                          │
│                                                     │
└─────────────────────────────────────────────────────┘
```

Cloud Run and `docker compose down` both send SIGTERM before killing the
container. The `stop_grace_period: 30s` in `docker-compose.yml` gives the app
time to upload before Docker force-kills it.

This is implemented in `server.mjs`:

```js
process.on('SIGTERM', async () => {
  await snapshotIndexes();  // tar + upload to bucket
  process.exit(0);
});
```

And in `index.mjs`:

```js
const glossaryDB = new VectorDB({
  dimensions:     768,
  distanceMetric: 'Cosine',
  storagePath:    '/data/ruvector/glossary',  // writes automatically
});
```

### What about outages (unclean shutdown)?

If the container is killed without SIGTERM (OOM, crash, hardware failure),
the snapshot in the bucket is from the last graceful shutdown. The loss window
is everything learned since then. For an internal tool this is acceptable —
a redeployment or restart will load the last snapshot and continue.

For zero learning loss, write to the feedback log (`feedback/events.jsonl` in
the bucket) on every accepted scenario. The log is the durable record. The
snapshot is a performance optimisation so you don't have to replay the full log
on every start.

---

## The vector DB options

The current code creates `VectorDB` with `storagePath` set to a local file path
(see above). Here are the three deployment approaches in order of complexity:

---

### Option 1 — Re-index on startup (not recommended — loses learned state)

Skipping `storagePath` keeps the index in memory and rebuilds it from corpus
JSON on every cold start. This **permanently loses all GNN learned weights**
each time the container stops. Any relevance improvements ruvector accumulates
from feedback are discarded. Don't use this for anything you want to improve
over time.

It's only reasonable for quick throwaway experiments where the corpus is tiny
and you don't care about learned ranking.

---

### Option 2 — storagePath + bucket snapshot (recommended for this use case)

Use `storagePath` so ruvector writes to the local volume automatically. On each
graceful shutdown, snapshot to the bucket. On startup, restore from the snapshot.
This is what `server.mjs`, `index.mjs` (the `snapshotIndexes` / `restoreIndexes`
functions), and `docker-compose.yml` implement.

**The startup sequence in practice:**
1. Fresh deploy on a machine that has never run this: downloads snapshot,
   restores in seconds, serves — no re-embedding.
2. `docker compose down && docker compose up` (code change): container snapshots
   on SIGTERM, new container restores immediately.
3. `docker compose down -v` (nuked volumes): new container downloads snapshot
   from MinIO, restores — still no re-embedding.
4. First-ever run (no snapshot in bucket): embeds corpus, uploads snapshot,
   serves — next restart is fast.

---

### Option 3 — Use a managed vector database (PostgreSQL + pgvector)

For a team-facing service where the step library grows over time and multiple
people curate it, a managed database is the right call.

```
Cloud SQL (PostgreSQL) or AlloyDB
  └─ tables:
       ├─ glossary_embeddings   (id, term, definition, embedding vector(768))
       └─ step_embeddings       (id, step, type, category, description, embedding vector(768))

Cloud Run (stateless Node.js)
  request: pgvector similarity search → call Gemini → return Gherkin
```

**pgvector query (equivalent to ruvector search):**
```sql
SELECT term, definition,
       1 - (embedding <=> $1) AS similarity
FROM   glossary_embeddings
ORDER  BY embedding <=> $1
LIMIT  6;
```

**What you give up:** ruvector's GNN-based self-learning layer. pgvector does
plain ANN search. You'd implement an explicit feedback loop instead
(thumbs up/down → update a `helpful_count` column → boost in queries).

---

## Local POC with Docker Compose

Before deploying to GCP, the Docker Compose setup in this directory lets you
validate the full persistence story on your laptop. It uses **MinIO** as a
local S3-compatible bucket — the same `storage.mjs` code that talks to MinIO
will talk to GCS in production (GCS supports the S3 API; swap the endpoint
and credentials in `.env`).

```bash
# Generate package-lock.json if it doesn't exist (required by npm ci in the Dockerfile)
npm install --package-lock-only   # or: npm install

docker compose up --build
```

What this starts:
- **MinIO** — local bucket at `http://localhost:9000`, console at
  `http://localhost:9001` (minioadmin / minioadmin)
- **minio-init** — one-shot container that creates the `bdd-corpus` bucket and
  uploads `corpus/glossary.json` and `corpus/steps.json`
- **Ollama** — local LLM inference at `http://localhost:11434`
- **ollama-init** — one-shot container that pulls `nomic-embed-text` (~274 MB)
  and `llama3.2` (~2 GB) into the `ollama-models` volume before the app starts
- **app** — the BDD converter service at `http://localhost:8080`

**First run** (no models, no snapshot): `ollama-init` pulls the models (this is
the slow part — 2–3 GB depending on your connection), then the app embeds the
corpus and uploads a snapshot to MinIO. Subsequent starts load the snapshot
in seconds with no model re-download.

**Verifying persistence works:**

```bash
# 1. Start everything
docker compose up --build

# 2. Wait for /health to return 200
curl http://localhost:8080/health

# 3. Convert a requirement — response is JSON { id, scenarioKey, gherkin }
curl -s -X POST http://localhost:8080/convert \
  -H 'Content-Type: application/json' \
  -d '{"id":"REQ-001","title":"Password Reset","spec":"Users can reset their password via email link."}' \
  | node -e "const d=JSON.parse(require('fs').readFileSync('/dev/stdin','utf8')); console.log(d.gherkin)"

# Or with jq:
# curl -s … | jq -r .gherkin

# 4. Shut down — this triggers the SIGTERM snapshot
docker compose down

# 5. Check MinIO for the snapshot
# Open http://localhost:9001 → bdd-corpus/index/ → you should see glossary.tar.gz and steps.tar.gz

# 6. Restart (simulates a code redeployment)
docker compose up
# Watch the logs — it should say "Index files found on volume" and start in seconds

# 7. Delete volumes (simulates a fresh machine / first deploy)
docker compose down -v
docker compose up
# This time it says "Restoring indexes from bucket snapshots..." — still no re-embedding
```

**Switching to production (GCS):**

Change these env vars (in Cloud Run or your `.env`):

```
STORAGE_ENDPOINT=https://storage.googleapis.com
STORAGE_BUCKET=your-project-bdd-corpus
STORAGE_ACCESS_KEY=<GCS HMAC access key>
STORAGE_SECRET_KEY=<GCS HMAC secret>
```

Everything else stays the same. The `storage.mjs` module doesn't know or care
whether it's talking to MinIO or GCS.

---

## Recommended setup for a real internal tool

**Option 2 + Vertex AI** is the right starting point for a team BDD converter:

```
┌─────────────────────────────────────────────────────────┐
│  GCP Project                                            │
│                                                         │
│  Cloud Storage  (bdd-corpus bucket)                     │
│    corpus/glossary.json                                 │
│    corpus/steps.json                                    │
│    index/glossary.tar.gz     ← snapshotted on shutdown  │
│    index/steps.tar.gz        ← snapshotted on shutdown  │
│    feedback/events.jsonl     ← appended on /feedback    │
│                                                         │
│  Secret Manager                                         │
│    (no API keys needed — Vertex AI uses Workload        │
│     Identity; GCS HMAC keys stored here if needed)      │
│                                                         │
│  Cloud Run  (us-central1, 1 vCPU / 512 MB)             │
│    image: us-central1-docker.pkg.dev/…/bdd-converter    │
│    min-instances: 1  (keeps learned state warm)         │
│    env: STORAGE_BUCKET, RUVECTOR_DATA_DIR=/tmp/ruvector │
│    service account: bdd-converter-sa@…                  │
│      roles: storage.objectAdmin (bucket only)           │
│             aiplatform.user                             │
│                                                         │
│  Cloud Build  (CI/CD on push to main)                   │
│    → build image → push to Artifact Registry            │
│    → deploy new Cloud Run revision                      │
│       (old revision gets SIGTERM → snapshots → exits)   │
└─────────────────────────────────────────────────────────┘
```

Note `min-instances: 1`. Cloud Run with zero minimum instances will recycle
containers aggressively; each new container pays the restore cost and loses
any in-memory learning accumulated since the last snapshot. One warm instance
keeps the index resident and learning continuously between snapshots.

---

## Cost estimate (Vertex AI + Cloud Run, Option 2)

| Component | Usage | Monthly cost |
|---|---|---|
| Cloud Run | 10k requests/month, 1s avg, 512 MB, min 1 instance | ~$15–20 |
| Vertex AI embeddings (`text-embedding-004`) | 44 items × first-run only (snapshot after) | < $0.01 |
| Vertex AI generation (`gemini-1.5-flash`) | 10k reqs × ~2k tokens in/out | ~$5–10 |
| Cloud Storage | < 10 MB total (corpus + snapshots + feedback log) | < $0.01 |
| Cloud SQL (Option 3) | db-f1-micro, 10 GB | ~$10–25 |

A real internal tool serving a 20-person engineering team would cost
**under $30/month** using Option 2 + Vertex AI, with no separate database.
