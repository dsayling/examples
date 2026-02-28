# Deploying Example 4 to Production (GCP Cloud Run)

This guide answers: *how would you actually run this BDD converter as a real
service — not a toy — on Google Cloud Platform?*

The three things that need rethinking for production:

1. **Ollama** — you can't run a local inference server inside Cloud Run
2. **ruvector's in-memory DB** — Cloud Run instances are ephemeral; the index
   disappears when the container stops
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

## The vector DB problem: three real options

The current code creates `VectorDB` with no `storagePath`, so the index lives
only in memory. ruvector does support disk persistence — pass `storagePath` in
the constructor and it writes automatically using REDB (for metadata) and
memory-mapped files (for vectors). No explicit `save()` or `flush()` calls are
needed.

```js
// In-memory only (current behaviour)
const glossaryDB = new VectorDB({ dimensions: 768, distanceMetric: 'Cosine' });

// Persistent — ruvector writes to disk automatically
const glossaryDB = new VectorDB({
  dimensions: 768,
  distanceMetric: 'Cosine',
  storagePath: '/tmp/ruvector/glossary.db',  // directory, created if absent
});
```

The catch for Cloud Run: ruvector uses **memory-mapped files** (`memmap2`) for
vector data. mmap requires a real local filesystem. Cloud Storage FUSE mounts
don't support mmap reliably, so you can't point `storagePath` directly at a
mounted GCS bucket. The index must live on local disk (e.g. `/tmp`), which
Cloud Run provides as ephemeral tmpfs storage (up to 32 GB).

Here's how to handle this, in order of increasing complexity:

---

### Option 1 — Re-index on startup from Cloud Storage (recommended for this use case)

The corpus here is small: 12 glossary terms and ~35 step definitions. Re-embedding
them takes roughly 2–4 seconds and costs fractions of a cent. Skip `storagePath`
entirely and keep the index in-memory, rebuilding it from raw JSON on each cold
start.

**Architecture:**
```
Cloud Storage bucket
  └─ bdd-corpus/
       ├─ glossary.json       ← glossary terms (source of truth)
       └─ steps.json          ← step definitions (source of truth)

Cloud Run (Node.js, stateless)
  cold start: download JSON from GCS → embed → build ruvector in-memory index
  warm request: search cached in-memory index → call Gemini → return Gherkin
```

**What this looks like in code:**

```js
import { Storage } from '@google-cloud/storage';

const storage = new Storage();

async function loadCorpus() {
  const bucket = storage.bucket(process.env.CORPUS_BUCKET);
  const [glossaryData] = await bucket.file('bdd-corpus/glossary.json').download();
  const [stepsData]    = await bucket.file('bdd-corpus/steps.json').download();
  return {
    glossaryTerms: JSON.parse(glossaryData.toString()),
    existingSteps: JSON.parse(stepsData.toString()),
  };
}
```

Store the built indexes in module scope. Cloud Run reuses warm instances, so
most requests hit an already-indexed container. Cold starts pay the 2–4 second
setup cost once, then serve until the instance is recycled.

**Why this works well here:**
- Glossary and steps are semi-static (curated by the team, not updated per-request)
- The entire corpus fits in memory with room to spare
- No database to provision, patch, or pay for
- Adding a new step = update `steps.json` in GCS, trigger a new revision

**When it stops working:**
- Corpus grows to thousands of items (cold start becomes slow; embedding cost
  per new container instance adds up)
- Multiple services need the same index
- You need real-time updates without a redeployment

---

### Option 2 — Build the index once; stage it in GCS; load from local `/tmp` on startup

For a larger corpus, separate the expensive indexing work (embed + build) from
the cheap serving work (search). A Cloud Run Job runs whenever the corpus
changes, builds the index to a local directory, exports it to a single portable
RVF file, and stores that in GCS. The serving container downloads it on startup
and opens it locally.

**ruvector's RVF format** is a self-contained binary archive of the full index
(vectors, metadata, learned weights). The CLI that ships with ruvector handles
export and ingest:

```bash
# In the indexer job: build the index then export to RVF
node build-index.mjs          # writes to /tmp/ruvector/glossary.db/
npx ruvector rvf export /tmp/ruvector/glossary.db --output glossary.rvf
npx ruvector rvf export /tmp/ruvector/steps.db    --output steps.rvf

# Upload the snapshots to GCS
gcloud storage cp glossary.rvf gs://$CORPUS_BUCKET/index/glossary.rvf
gcloud storage cp steps.rvf    gs://$CORPUS_BUCKET/index/steps.rvf
```

```bash
# In the serving container: startup script
gcloud storage cp gs://$CORPUS_BUCKET/index/glossary.rvf /tmp/glossary.rvf
gcloud storage cp gs://$CORPUS_BUCKET/index/steps.rvf    /tmp/steps.rvf

npx ruvector rvf ingest /tmp/ruvector/glossary.db --input glossary.rvf
npx ruvector rvf ingest /tmp/ruvector/steps.db    --input steps.rvf
```

The Node.js service then opens the pre-built indexes with `storagePath` pointing
at `/tmp/ruvector/glossary.db` and `/tmp/ruvector/steps.db`. No re-embedding on
startup — just load and serve.

**Architecture:**
```
Cloud Storage bucket
  └─ index/
       ├─ glossary.rvf    ← pre-built ruvector snapshot
       └─ steps.rvf       ← pre-built ruvector snapshot

Cloud Run Job (indexer) — triggered on corpus change
  1. Embed glossary.json + steps.json via Vertex AI
  2. Write index to local /tmp with storagePath
  3. Export to .rvf → upload to GCS

Cloud Run Service (server) — startup
  1. Download *.rvf from GCS to /tmp
  2. Ingest into local index directories
  3. Open with storagePath → serve requests (mmap reads from /tmp)
```

**When this makes sense:** corpus is large enough that cold-start re-embedding
is expensive, but updates are still infrequent (daily or less). The indexer job
runs off the critical path; the server starts in seconds by loading a snapshot.

---

### Option 3 — Use a managed vector database (PostgreSQL + pgvector)

For a team-facing service where the step library grows over time and multiple
people curate it, a managed database is the right call.

**Architecture:**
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
ORDER  BY embedding <=> $1   -- cosine distance operator
LIMIT  6;
```

**When pgvector makes sense:**
- Step library maintained by multiple people via an admin UI
- You want audit history (who added this step, when)
- You need search across requirements history ("have we written scenarios for
  password reset before?")
- Compliance requirements around data storage

**What you give up:** ruvector's GNN-based self-learning layer. pgvector does
plain ANN search; it doesn't observe query patterns and re-rank. You'd implement
an explicit feedback loop instead (thumbs up/down → update a `helpful_count`
column → boost in queries).

---

## Recommended setup for a real internal tool

For a team BDD converter (a few hundred step definitions, used daily by
a handful of people), **Option 1 + Vertex AI** is the right starting point:

```
┌─────────────────────────────────────────────────────────┐
│  GCP Project                                            │
│                                                         │
│  Cloud Storage                                          │
│    bdd-corpus/glossary.json                             │
│    bdd-corpus/steps.json                                │
│                                                         │
│  Secret Manager                                         │
│    (no API keys needed — Vertex AI uses Workload        │
│     Identity; if using OpenAI, store key here)          │
│                                                         │
│  Cloud Run  (us-central1, 1 vCPU / 512 MB)             │
│    image: us-central1-docker.pkg.dev/…/bdd-converter    │
│    min-instances: 0  (scale to zero)                    │
│    env: CORPUS_BUCKET=my-project-bdd-corpus             │
│    service account: bdd-converter-sa@…                  │
│      roles: storage.objectViewer                        │
│             aiplatform.user                             │
│                                                         │
│  Cloud Build  (CI/CD on push to main)                   │
│    → build image → push to Artifact Registry            │
│    → deploy new Cloud Run revision                      │
└─────────────────────────────────────────────────────────┘
```

**Dockerfile:**
```dockerfile
FROM node:22-slim
WORKDIR /app
COPY package*.json ./
RUN npm ci --omit=dev
COPY examples/04-bdd-converter/ ./
# Convert the CLI entrypoint to an HTTP server (see below)
CMD ["node", "server.mjs"]
```

**Converting the CLI script to an HTTP service:**

The current `main()` function is a one-shot script. For Cloud Run, wrap it in a
small HTTP server. Keep `index.mjs` as-is for local dev; add a `server.mjs`:

```js
// server.mjs
import http from 'node:http';
import { buildIndexes, convertRequirement } from './index.mjs'; // refactor to export these

let indexes = null;

// Build indexes once on startup; reuse across requests
async function getIndexes() {
  if (!indexes) indexes = await buildIndexes();
  return indexes;
}

const server = http.createServer(async (req, res) => {
  if (req.method !== 'POST' || req.url !== '/convert') {
    res.writeHead(404); res.end(); return;
  }
  const body = await readBody(req);
  const { id, title, spec } = JSON.parse(body);

  const idx = await getIndexes();
  const gherkin = await convertRequirement(idx, { id, title, spec });

  res.writeHead(200, { 'Content-Type': 'text/plain' });
  res.end(gherkin);
});

server.listen(process.env.PORT || 8080);
```

Cloud Run injects `PORT` automatically. The service account's Workload Identity
gives the container permission to call Vertex AI and read from GCS — no API
keys in environment variables.

---

## Would you set up an actual database?

**For this exact use case: probably not, at first.**

The glossary and step library are developer-maintained artifacts that change
infrequently and fit comfortably in memory. JSON files in GCS with re-indexing
on startup is operationally simpler than provisioning and connecting to Cloud SQL.

**Reach for a database when any of these are true:**
- The step library has more than ~2,000 entries (cold start time becomes
  noticeable)
- Non-engineers need to curate the corpus via a UI
- You want to log every generated scenario and track which ones were accepted
  (that's the feedback loop that makes the self-learning meaningful)
- Multiple services share the same step library
- Regulatory requirements mandate structured data storage and audit trails

When you do add a database, AlloyDB (managed Postgres) with the pgvector
extension is the natural GCP choice. It coexists with Cloud Run easily via
the Cloud SQL Auth Proxy or private VPC peering.

---

## What about ruvector's self-learning?

The GNN re-ranking is ruvector's differentiating feature. It's also stateful:
the learned weights live inside the index that `storagePath` manages. In a
stateless Cloud Run deployment the learning either accumulates only within a
single instance's lifetime or you take deliberate steps to persist it.

**Option A — `min-instances: 1` (pragmatic for internal tools)**
Set at least one instance to always be warm. The index stays alive in `/tmp`,
and ruvector accumulates query pattern data continuously. You lose the learned
state on redeployment, which is acceptable if deployments are infrequent and
the team is okay restarting the learning curve. Cost: ~$15/month for a
small instance.

**Option B — periodic snapshot to GCS**
Use Option 2's RVF snapshot mechanism on a schedule: after every N accepted
scenarios (or on a cron), export the current index to GCS. New instances
(or instances after a deploy) download the latest snapshot and resume from
where learning left off. Requires one designated writer instance to avoid
concurrent export conflicts — use Cloud Run's `--max-instances 1` if the
traffic allows it, or coordinate via a GCS object lock.

**Option C — dedicated stateful service**
Run ruvector inside a single-replica container on Cloud Run with
`--no-cpu-throttling` and `min-instances: 1`, or on GKE with a persistent
disk. Expose it as an internal service that the stateless converter calls.
This is the right architecture when the self-learning feedback loop is a
product requirement, not an experiment.

---

## Cost estimate (Vertex AI + Cloud Run, Option 1)

| Component | Usage | Monthly cost |
|---|---|---|
| Cloud Run | 10k requests/month, 1s avg, 512 MB | ~$2 |
| Vertex AI embeddings (`text-embedding-004`) | 47 items × cold starts (est. 200/mo) | < $0.01 |
| Vertex AI generation (`gemini-1.5-flash`) | 10k reqs × ~2k tokens in/out | ~$5–10 |
| Cloud Storage | JSON corpus, < 1 MB | < $0.01 |
| Cloud SQL (Option 3) | db-f1-micro, 10 GB | ~$10–25 |

A real internal tool serving a 20-person engineering team would cost
**under $20/month** using Option 1 + Vertex AI, with no database.
