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

ruvector builds its index in memory and drops it when the process exits. In
Cloud Run that happens constantly. Here's how to handle it, in order of
increasing complexity:

---

### Option 1 — Re-index on startup from Cloud Storage (recommended for this use case)

The corpus here is small: 12 glossary terms and ~35 step definitions. Re-embedding
them takes roughly 2–4 seconds and costs fractions of a cent.

**Architecture:**
```
Cloud Storage bucket
  └─ bdd-corpus/
       ├─ glossary.json       ← your glossary terms
       └─ steps.json          ← your step definitions

Cloud Run (Node.js, stateless)
  startup: download JSON → embed → build ruvector index in memory
  request: search index → call Gemini → return Gherkin
```

**What this looks like in code:**

```js
import { Storage } from '@google-cloud/storage';

const storage = new Storage();

async function loadCorpus() {
  const [glossaryData] = await storage
    .bucket(process.env.CORPUS_BUCKET)
    .file('bdd-corpus/glossary.json')
    .download();
  return JSON.parse(glossaryData.toString());
}
```

Store the indexes in module scope. Cloud Run will reuse warm instances, so
most requests hit an already-indexed container. Cold starts pay the 2–4 second
setup cost once.

**Why this works well here:**
- Glossary and steps are semi-static (updated by the team, not per-request)
- Corpus fits in memory with room to spare
- No database to provision, patch, or pay for
- Adding a new step = update `steps.json` in GCS, deploy a new revision

**When it stops working:**
- Corpus grows to thousands of items (slow cold start, high embedding API cost on
  every new container instance)
- Multiple services need the same index
- You need real-time updates without redeployment

---

### Option 2 — Persist the serialized index to Cloud Storage

If ruvector adds serialization support (`db.save()` / `VectorDB.load()`), you can
write the built index to GCS and read it back on startup. This separates the
indexing step from the serving step:

```
Cloud Run Job (indexer) — runs on corpus change
  1. Download glossary.json + steps.json from GCS
  2. Call Vertex AI embeddings for each item
  3. Build ruvector indexes
  4. Serialize to glossary.bin + steps.bin → upload to GCS

Cloud Run Service (server) — startup
  1. Download glossary.bin + steps.bin from GCS
  2. Deserialize into ruvector indexes in memory
  3. Serve requests
```

**When ruvector's self-learning matters:** if you instrument accepted/rejected
scenario feedback, those learned weights need to be written back to GCS after
each update. That requires careful handling — don't write on every request
(race conditions across instances), write from a designated writer instance or
a background job.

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
Cloud SQL Auth Proxy (runs as a sidecar) or private VPC peering.

---

## What about ruvector's self-learning?

The GNN re-ranking is the differentiating feature of ruvector. In a stateless
Cloud Run deployment it goes dormant unless you do one of:

1. **Persist learned weights to GCS** after each update batch. Simple but
   requires a single writer to avoid race conditions across instances.
2. **Use `min-instances: 1`** in Cloud Run so at least one container is always
   warm and accumulates learning in memory. You lose it on redeploy. Acceptable
   for a low-traffic internal tool.
3. **Dedicated stateful service** — run ruvector inside a single-replica
   container on GKE with a persistent disk, and expose it as an internal gRPC
   service that Cloud Run calls. Expensive to operate; worth it only when the
   self-learning demonstrably improves quality for your team.

For most teams, option 2 (min-instances: 1) is the pragmatic choice: it costs
roughly $15/month for a small instance and keeps the learned state alive across
normal operation, surviving only planned deployments.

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
