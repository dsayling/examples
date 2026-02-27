# ruvector Practical Examples

## What is ruvector, in plain English?

It's a **vector database** written in Rust with Node.js bindings. You store
"embeddings" (arrays of numbers that represent the *meaning* of text, code,
images, whatever) and then search by similarity instead of exact match.

The thing that makes the ruvector author lose his mind with excitement is the
**self-learning** part: a Graph Neural Network layer watches your query
patterns over time and automatically re-ranks results so the stuff you
actually care about floats to the top. You don't tune anything — it just
gets better the more you use it.

### How that self-learning actually works (simplified):

1. You search for "retry logic" and click on result #3 instead of result #1
2. ruvector's GNN layer notices: "for queries like this, result #3 was preferred"
3. It adjusts the internal embeddings/rankings via attention weights
4. Next time someone searches for "retry logic", the good result is #1
5. This happens in under 1ms per query — no batch retraining, no manual tuning

Think of it like Google's search ranking, but local, private, and for your
specific data.

## The 3 examples

Each example is a standalone script that demonstrates a real-world use case.
They use fake embeddings so you can read and understand the flow without
needing to install a model. In production, swap `fakeEmbed()` for a real
embedding model (see notes in each file).

### Example 1: Support Ticket Dedup & Routing

**File:** `examples/01-support-ticket-search/index.mjs`

**The problem:** Your support team gets hundreds of tickets a day. Half are
duplicates. Engineers waste time triaging the same issues.

**What it does:**
- Indexes support tickets as vectors with metadata (priority, category, assignee)
- When a new ticket arrives, searches for similar existing tickets
- Flags potential duplicates and auto-routes to the right team

**Why vectors beat text search:** "Login broken on Chrome" and "Can't sign in
using Google Chrome" are the same issue. `LIKE '%login%'` misses this entirely.
Vector search catches it because the *meaning* is similar.

```
npm run example:tickets
```

### Example 2: Codebase Search

**File:** `examples/02-codebase-search/index.mjs`

**The problem:** You wrote a utility function and wonder if someone already
wrote something similar. Or you found a bug and want to find all code with
the same pattern.

**What it does:**
- Indexes functions from a simulated codebase with file paths and descriptions
- Searches by natural language ("retry logic with backoff") or by code similarity
- Finds semantically similar code, not just text matches

**Why this beats grep:** grep finds the word "retry" in comments and variable
names. This finds actual retry *logic* even if the code never uses that word.

```
npm run example:code
```

### Example 3: RAG Document Store

**File:** `examples/03-rag-doc-store/index.mjs`

**The problem:** Internal docs are scattered everywhere. When someone asks
"how do we handle database migrations?" they get a link to a 50-page wiki
and have to dig through it themselves.

**What it does:**
- Chunks documents (runbooks, architecture docs, guides) into paragraphs
- Embeds and stores each chunk with source/team/date metadata
- Retrieves the most relevant chunks for a natural language question
- Those chunks become context for an LLM to generate an actual answer

**This is RAG** (Retrieval-Augmented Generation) — the most common production
use case for vector databases. Instead of fine-tuning a model on your docs,
you retrieve relevant context at query time and pass it to the model.

```
npm run example:rag
```

## Swapping in real embeddings

Every example uses a `fakeEmbed()` function. To use real embeddings:

```js
// Option A: Local model via transformers.js (free, private, ~384 dimensions)
import { pipeline } from '@xenova/transformers';
const embedder = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');

async function embed(text) {
  const output = await embedder(text, { pooling: 'mean', normalize: true });
  return new Float32Array(output.data);
}

// Option B: OpenAI API (paid, 1536 dimensions)
async function embed(text) {
  const res = await fetch('https://api.openai.com/v1/embeddings', {
    method: 'POST',
    headers: {
      'Authorization': `Bearer ${process.env.OPENAI_API_KEY}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ input: text, model: 'text-embedding-3-small' }),
  });
  const data = await res.json();
  return new Float32Array(data.data[0].embedding);
}
```

When switching to real embeddings, update the `dimensions` in each example's
`new VectorDB()` call to match the model (384 for MiniLM, 1536 for OpenAI).

## Install & run

```bash
npm install
npm run example:tickets
npm run example:code
npm run example:rag
```
