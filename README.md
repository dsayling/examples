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

## Prerequisites

All examples use [Ollama](https://ollama.com) for local embeddings and LLM
inference. Nothing leaves your machine.

```bash
# Install Ollama, then pull the two models used across all examples:
ollama pull nomic-embed-text   # 768-dim embeddings (~274 MB)
ollama pull llama3.2           # chat/generation model (~2 GB)
```

Examples 1–3 call Ollama directly via `fetch`. Example 4 uses
**LangChain TypeScript** (`@langchain/ollama`) as the model and embeddings
interface, so the provider can be swapped in one place.

## The 4 examples

Each example is a standalone script demonstrating a real-world use case.

### Example 1: Support Ticket Dedup & Routing

**File:** `examples/01-support-ticket-search/index.mjs`

**The problem:** Your support team gets hundreds of tickets a day. Half are
duplicates. Engineers waste time triaging the same issues.

**What it does:**
- Embeds existing tickets with **Ollama** (`nomic-embed-text`, 768 dims)
- When a new ticket arrives, searches ruvector for similar existing tickets
- Flags potential duplicates above a cosine similarity threshold
- Calls **Ollama** (`llama3.2`) to generate a one-sentence routing explanation

**Why vectors beat text search:** "Login broken on Chrome" and "Can't sign in
using Google Chrome" are the same issue. `LIKE '%login%'` misses it. Vector
search catches it because the *meaning* is similar.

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

### Example 4: Requirements & Spec → BDD Converter

**File:** `examples/04-bdd-converter/index.mjs`

**The problem:** Teams write requirements in plain language (user stories,
acceptance criteria, spec docs) but need them in BDD format
(Feature/Scenario/Given-When-Then) for automated testing. Converting
manually is slow and produces inconsistent scenarios that duplicate existing
step definitions or ignore the domain glossary.

**What it does:**
- Loads a **domain glossary** into ruvector — precise definitions for terms
  like "User", "Checkout", "Discount Code" — so the LLM speaks your language
- Loads **existing BDD step definitions** into ruvector — Given/When/Then steps
  your team has already implemented in test code
- For each incoming requirement:
  1. Retrieves the most relevant glossary terms (semantic search in ruvector)
  2. Finds the most relevant reusable steps (semantic search in ruvector)
  3. Feeds both into a **LangChain** prompt chain → **ChatOllama** → Gherkin output

**Why ruvector + LangChain together:**
- ruvector retrieves the right context: "proceed to payment" matches
  "When I proceed to checkout" semantically, not just by keyword
- LangChain structures the LLM interaction with typed prompt templates and
  output parsers, making the provider swappable without touching glue code
- Everything runs locally via Ollama — specs never leave your machine

```
npm run example:bdd
```

**Deploying to production?** See
[`examples/04-bdd-converter/DEPLOYMENT.md`](examples/04-bdd-converter/DEPLOYMENT.md)
for a full guide covering Cloud Run, what to do with the in-memory ruvector
index, whether you need a database, replacing Ollama with managed APIs, and a
cost estimate for a real internal tool.

**Swapping the LLM or embedding provider** (in `index.mjs`):

```js
// Current: Ollama (local)
import { OllamaEmbeddings, ChatOllama } from '@langchain/ollama';
const embeddings = new OllamaEmbeddings({ model: 'nomic-embed-text' });
const llm = new ChatOllama({ model: 'llama3.2' });

// Swap to OpenAI — change these two lines, nothing else
import { OpenAIEmbeddings } from '@langchain/openai';
import { ChatOpenAI } from '@langchain/openai';
const embeddings = new OpenAIEmbeddings({ model: 'text-embedding-3-small' }); // 1536 dims → update VectorDB
const llm = new ChatOpenAI({ model: 'gpt-4o-mini' });
```

## Install & run

```bash
npm install

# Requires Ollama running with nomic-embed-text + llama3.2 pulled
npm run example:tickets
npm run example:bdd

# Examples 2 & 3 still use fake embeddings (no Ollama required)
npm run example:code
npm run example:rag
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model name |
| `OLLAMA_CHAT_MODEL` | `llama3.2` | Chat/generation model name |
