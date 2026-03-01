/**
 * Example 4: Requirements & Spec → BDD Converter
 *
 * The problem: Teams write requirements in plain language (user stories, acceptance
 * criteria, spec docs) but need them in BDD format (Feature/Scenario/Given-When-Then)
 * for automated testing. Converting manually is slow and produces inconsistent scenarios
 * that duplicate existing step definitions or contradict the domain glossary.
 *
 * What this does:
 *   1. Loads a domain glossary into ruvector — terms like "User", "Checkout", "Order"
 *      with precise definitions, so the LLM uses language that matches your codebase
 *   2. Loads already-written BDD step definitions into ruvector — Given/When/Then
 *      steps your team has already implemented in test code
 *   3. For each incoming requirement/spec:
 *      a. Retrieves the most relevant glossary terms (so the LLM speaks your domain)
 *      b. Finds the most relevant existing steps (so generated scenarios reuse them)
 *      c. Uses LangChain + ChatOllama to generate complete Gherkin scenarios
 *
 * Corpus data lives in corpus/glossary.json and corpus/steps.json — edit those
 * files to extend the domain without touching this code.
 *
 * Persistence: when RUVECTOR_DATA_DIR is set (e.g. /data/ruvector), indexes are
 * written to disk automatically via ruvector's storagePath option. snapshotIndexes()
 * and restoreIndexes() handle moving those directories to/from the bucket so learned
 * state survives container restarts and redeployments.
 *
 * Prerequisites (local CLI use):
 *   - Ollama running locally: https://ollama.com
 *   - Pull the embedding model:  ollama pull nomic-embed-text
 *   - Pull the chat model:       ollama pull llama3.2
 *   - Install dependencies:      npm install
 */

import { VectorDB } from 'ruvector';
import { OllamaEmbeddings } from '@langchain/ollama';
import { ChatOllama } from '@langchain/ollama';
import { ChatPromptTemplate } from '@langchain/core/prompts';
import { StringOutputParser } from '@langchain/core/output_parsers';
import { readFileSync, existsSync, mkdirSync } from 'node:fs';
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as storage from './storage.mjs';

const execFileAsync = promisify(execFile);
const __dirname = dirname(fileURLToPath(import.meta.url));

const OLLAMA_BASE_URL = process.env.OLLAMA_BASE_URL   || 'http://localhost:11434';
const EMBEDDING_MODEL = process.env.OLLAMA_EMBED_MODEL || 'nomic-embed-text';
const CHAT_MODEL      = process.env.OLLAMA_CHAT_MODEL  || 'llama3.2';

// When set, ruvector writes indexes to disk automatically via storagePath.
// Docker Compose mounts a named volume at this path so data survives restarts.
const DATA_DIR = process.env.RUVECTOR_DATA_DIR || null;

// --- LangChain clients ---
// OllamaEmbeddings wraps the Ollama /api/embeddings endpoint with a consistent
// interface. Swap to OpenAIEmbeddings or VertexAIEmbeddings here without
// touching any other code.
const ollamaEmbeddings = new OllamaEmbeddings({
  model:   EMBEDDING_MODEL,
  baseUrl: OLLAMA_BASE_URL,
});

// ChatOllama wraps the Ollama chat/generate API.
const llm = new ChatOllama({
  model:       CHAT_MODEL,
  baseUrl:     OLLAMA_BASE_URL,
  temperature: 0.2,
});

async function embed(text) {
  const vector = await ollamaEmbeddings.embedQuery(text);
  return new Float32Array(vector);
}

// --- Corpus loading ---
// Reads from corpus/glossary.json and corpus/steps.json bundled alongside this
// file. In production these files are baked into the container image. To update
// the corpus without rebuilding the image, see DEPLOYMENT.md Option 2.
function loadCorpus() {
  const glossaryPath = join(__dirname, 'corpus', 'glossary.json');
  const stepsPath    = join(__dirname, 'corpus', 'steps.json');
  return {
    glossaryTerms: JSON.parse(readFileSync(glossaryPath, 'utf8')),
    existingSteps: JSON.parse(readFileSync(stepsPath, 'utf8')),
  };
}

// --- LangChain BDD Generation Chain ---
// ChatPromptTemplate keeps the prompt version-controlled and makes variables explicit.
// Pipe it through the LLM and a StringOutputParser to get a plain string back.
const bddPrompt = ChatPromptTemplate.fromTemplate(`You are a BDD (Behavior-Driven Development) expert who writes precise Gherkin scenarios.

DOMAIN GLOSSARY — use these exact terms and definitions:
{glossaryContext}

EXISTING STEP DEFINITIONS — reuse these verbatim wherever they fit:
{stepsContext}

REQUIREMENT:
Title: {requirementTitle}
Spec:
{requirementSpec}

INSTRUCTIONS:
1. Write a Feature block followed by one or more Scenario blocks.
2. REUSE existing step definitions wherever they fit — copy the exact step text including parameter placeholders like {{string}} or {{int}}.
3. For any behavior not covered by existing steps, write new steps in the same style.
4. Use the domain glossary terms consistently and precisely.
5. Cover the happy path and all meaningful edge/sad paths described in the spec.
6. Keep scenarios focused: one behaviour per scenario.
7. Output Gherkin only — no prose, no code fences, no explanation.

OUTPUT:`);

const bddChain = bddPrompt.pipe(llm).pipe(new StringOutputParser());

// --- Index paths (null when DATA_DIR is not configured) ---

function indexPaths() {
  if (!DATA_DIR) return null;
  return {
    glossary: join(DATA_DIR, 'glossary'),
    steps:    join(DATA_DIR, 'steps'),
  };
}

// --- Snapshot / restore ---
// Snapshots tar the storagePath directories (REDB metadata + mmap vector files,
// which includes any learned GNN weights) and upload to the bucket. This is how
// learned state survives deploys. Called from server.mjs's SIGTERM handler.

export async function snapshotIndexes() {
  const paths = indexPaths();
  if (!paths) return;

  console.log('Snapshotting indexes to bucket...');
  for (const [name, dir] of Object.entries(paths)) {
    if (!existsSync(dir)) continue;
    const tarPath = `/tmp/ruvector-${name}.tar.gz`;
    await execFileAsync('tar', ['-czf', tarPath, '-C', dirname(dir), name]);
    const data = await readFile(tarPath);
    await storage.upload(`index/${name}.tar.gz`, data);
    console.log(`  Uploaded index/${name}.tar.gz`);
  }
}

export async function restoreIndexes() {
  const paths = indexPaths();
  if (!paths) return false;

  // If the volume already has data from a previous run, use it directly.
  const glossaryFiles = existsSync(paths.glossary)
    ? await readdir(paths.glossary).catch(() => [])
    : [];
  if (glossaryFiles.length > 0) {
    console.log('Index directories found on volume — skipping restore from bucket.');
    return true;
  }

  // Try to restore from bucket snapshots.
  if (!(await storage.exists('index/glossary.tar.gz'))) return false;

  console.log('Restoring indexes from bucket snapshots...');
  mkdirSync(DATA_DIR, { recursive: true });

  for (const name of ['glossary', 'steps']) {
    const data = await storage.download(`index/${name}.tar.gz`);
    if (!data) continue;
    const tarPath = `/tmp/ruvector-${name}.tar.gz`;
    await writeFile(tarPath, data);
    await execFileAsync('tar', ['-xzf', tarPath, '-C', DATA_DIR]);
    console.log(`  Restored ${name} index from bucket`);
  }

  return true;
}

// --- Core logic (exported for use by server.mjs) ---

/**
 * Build both vector indexes from the corpus JSON files.
 * If DATA_DIR is set, ruvector persists data to disk automatically via storagePath.
 */
export async function buildIndexes() {
  const { glossaryTerms, existingSteps } = loadCorpus();
  const paths = indexPaths();

  if (paths) {
    mkdirSync(paths.glossary, { recursive: true });
    mkdirSync(paths.steps,    { recursive: true });
  }

  const glossaryDB = new VectorDB({
    dimensions:     768,
    distanceMetric: 'Cosine',
    ...(paths ? { storagePath: paths.glossary } : {}),
  });

  const stepsDB = new VectorDB({
    dimensions:     768,
    distanceMetric: 'Cosine',
    ...(paths ? { storagePath: paths.steps } : {}),
  });

  console.log(`Building glossary index (${glossaryTerms.length} terms)...`);
  for (const item of glossaryTerms) {
    const vector = await embed(`${item.term}: ${item.definition}`);
    await glossaryDB.insert({ vector, metadata: { term: item.term, definition: item.definition } });
  }

  console.log(`Building step definitions index (${existingSteps.length} steps)...`);
  for (const step of existingSteps) {
    // Embed both the step text and its description for richer semantic matching.
    // "proceed to payment" will match "When I proceed to checkout" because the
    // description "Navigate from cart to checkout flow" bridges the vocabulary gap.
    const vector = await embed(`${step.step} — ${step.description}`);
    await stepsDB.insert({ vector, metadata: step });
  }

  console.log('Indexes ready.\n');
  return { glossaryDB, stepsDB };
}

/**
 * Convert a single requirement to a Gherkin feature string.
 * @param {{ glossaryDB: VectorDB, stepsDB: VectorDB }} indexes
 * @param {{ id: string, title: string, spec: string }} req
 * @returns {Promise<string>}
 */
export async function convertRequirement(indexes, req) {
  const { glossaryDB, stepsDB } = indexes;
  const reqVector = await embed(req.spec);

  // Retrieve the most relevant glossary terms for this requirement.
  // k=6 gives the LLM enough domain context without flooding the prompt.
  const glossaryMatches = await glossaryDB.search({ vector: reqVector, k: 6 });
  const glossaryContext = glossaryMatches
    .map(m => `  - ${m.metadata?.term}: ${m.metadata?.definition}`)
    .join('\n');

  // Retrieve the most relevant existing steps.
  // k=10 casts a wide net; the LLM decides which ones actually apply.
  const stepsMatches = await stepsDB.search({ vector: reqVector, k: 10 });
  const stepsContext = stepsMatches
    .map(m => `  - [${m.metadata?.type?.toUpperCase()}] ${m.metadata?.step}`)
    .join('\n');

  return bddChain.invoke({
    glossaryContext,
    stepsContext,
    requirementTitle: req.title,
    requirementSpec:  req.spec.trim(),
  });
}

// --- CLI entrypoint ---
// Sample requirements used when running the script directly.

const requirements = [
  {
    id:    'REQ-001',
    title: 'Password Reset Flow',
    spec: `Users should be able to reset their password when they forget it.
The user enters their registered email address on the forgot-password screen.
They receive a password reset link via email within a few minutes.
Clicking the link takes them to a form where they set a new password.
After success they see a confirmation message and can log in with the new password.
If the email is not registered, we still show a generic success message (security: no account enumeration).`,
  },
  {
    id:    'REQ-002',
    title: 'Checkout with Discount Code',
    spec: `A logged-in user with items in their cart can apply a discount code during checkout.
The discount is reflected in the order total before they confirm payment.
If the code is invalid or expired, an error message is shown and the total is unchanged.
After successful payment the user sees an order confirmation page with a unique order ID.
Cover both the happy path (valid code) and the sad path (invalid code).`,
  },
  {
    id:    'REQ-003',
    title: 'Out-of-Stock Product Handling',
    spec: `When a product has zero stock, it must not be purchasable.
The add-to-cart button should be visually disabled on the product page.
The product listing should display an out-of-stock label.
If a user somehow submits an add-to-cart request for an out-of-stock product
(e.g., stock ran out between page load and click), they should see a clear error
and the cart should remain unchanged.`,
  },
];

async function main() {
  console.log('=== Requirements & Spec → BDD Converter ===\n');
  console.log(`Ollama base URL : ${OLLAMA_BASE_URL}`);
  console.log(`Embedding model : ${EMBEDDING_MODEL}  (via LangChain OllamaEmbeddings)`);
  console.log(`Chat model      : ${CHAT_MODEL}  (via LangChain ChatOllama)\n`);

  const indexes = await buildIndexes();

  for (const req of requirements) {
    console.log(`REQUIREMENT: [${req.id}] ${req.title}`);
    console.log(req.spec.trim().split('\n').map(l => `  ${l.trim()}`).join('\n'));
    console.log('\n  Generating BDD scenarios via LangChain ChatOllama...\n');

    const gherkin = await convertRequirement(indexes, req);
    console.log(gherkin.trim().split('\n').map(l => `  ${l}`).join('\n'));
    console.log('\n---\n');
  }

  console.log('=== Done ===');
}

// Only run main() when executed directly, not when imported by server.mjs
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  main().catch(console.error);
}
