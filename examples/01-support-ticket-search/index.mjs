/**
 * Example 1: Support Ticket Dedup & Routing
 *
 * The problem: Your support team gets 500 tickets/day. Half of them are duplicates
 * or near-duplicates of existing tickets. Engineers waste time triaging the same
 * issues over and over.
 *
 * What this does:
 *   1. Takes incoming support tickets and generates real semantic embeddings via Ollama
 *   2. Stores them in ruvector with metadata (priority, category, status, assignee)
 *   3. When a new ticket comes in, searches for similar existing tickets
 *   4. Suggests duplicates and uses Ollama to explain routing decisions
 *
 * Why ruvector over a regular DB with LIKE queries:
 *   - "Login broken on Chrome" and "Can't sign in using Google Chrome" are the SAME
 *     issue, but a text search would miss that completely. Vector search catches it.
 *   - Metadata filtering lets you narrow results (e.g., only open tickets, only P0s)
 *   - The self-learning bit: ruvector's GNN layer watches which search results your
 *     team actually clicks on / marks as duplicates, and over time it re-ranks future
 *     results so the best matches float to the top without you tuning anything.
 *
 * Prerequisites:
 *   - Ollama running locally: https://ollama.com
 *   - Pull the embedding model:  ollama pull nomic-embed-text
 *   - Pull the chat model:       ollama pull llama3.2
 */

import { VectorDB } from 'ruvector';

const OLLAMA_BASE_URL = process.env.OLLAMA_BASE_URL || 'http://localhost:11434';
const EMBEDDING_MODEL = process.env.OLLAMA_EMBED_MODEL || 'nomic-embed-text';
const CHAT_MODEL = process.env.OLLAMA_CHAT_MODEL || 'llama3.2';

// --- Ollama embedding function ---
// Uses nomic-embed-text which produces 768-dimensional vectors.
// These are real semantic embeddings — "login error" and "sign in failed" will
// be close in vector space, even though they share no keywords.
async function embed(text) {
  const response = await fetch(`${OLLAMA_BASE_URL}/api/embeddings`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: EMBEDDING_MODEL, prompt: text }),
  });
  if (!response.ok) {
    throw new Error(`Ollama embeddings failed (${response.status}): ${response.statusText}`);
  }
  const data = await response.json();
  return new Float32Array(data.embedding);
}

// --- Ollama routing explanation ---
// Asks the LLM to explain why a new ticket should go to the same team as the best match.
// This gives your support team an auditable reason, not just a similarity score.
async function explainRouting(incomingTicket, bestMatch) {
  const response = await fetch(`${OLLAMA_BASE_URL}/api/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: CHAT_MODEL,
      prompt: `You are a support ticket triage assistant. In one concise sentence, explain why the new ticket should be routed to the same team as the existing ticket.

New ticket: "${incomingTicket.title}"
Body: ${incomingTicket.body}

Existing ticket: "${bestMatch.metadata?.title}"
Assigned to: ${bestMatch.metadata?.assignee}

One-sentence explanation:`,
      stream: false,
    }),
  });
  if (!response.ok) {
    throw new Error(`Ollama generate failed (${response.status}): ${response.statusText}`);
  }
  const data = await response.json();
  return data.response.trim();
}

// --- Sample support tickets (the kind you see every day) ---
const existingTickets = [
  {
    title: "Login page returns 500 error on Chrome",
    body: "When I try to log in on Chrome 120, the page crashes with an internal server error.",
    priority: "P0",
    category: "auth",
    status: "open",
    assignee: "backend-team",
  },
  {
    title: "Cannot upload files larger than 10MB",
    body: "Dragging a 15MB PDF into the upload widget gives a generic error. No useful message.",
    priority: "P1",
    category: "uploads",
    status: "open",
    assignee: "storage-team",
  },
  {
    title: "Dark mode colors are wrong on the settings page",
    body: "The background is white but text is also white when dark mode is enabled in settings.",
    priority: "P2",
    category: "ui",
    status: "open",
    assignee: "frontend-team",
  },
  {
    title: "API rate limit hit when syncing calendar",
    body: "Our calendar integration fails after about 100 requests. Getting 429 Too Many Requests.",
    priority: "P1",
    category: "integrations",
    status: "resolved",
    assignee: "integrations-team",
  },
  {
    title: "Password reset email never arrives",
    body: "Clicked forgot password, entered my email, but never received the reset link. Checked spam.",
    priority: "P0",
    category: "auth",
    status: "open",
    assignee: "backend-team",
  },
  {
    title: "Mobile app crashes on Android 14 when opening notifications",
    body: "The app force closes every time I tap on a push notification on my Pixel 8.",
    priority: "P0",
    category: "mobile",
    status: "open",
    assignee: "mobile-team",
  },
  {
    title: "Export to CSV includes deleted records",
    body: "When I export the user list to CSV, it includes users we soft-deleted months ago.",
    priority: "P2",
    category: "data",
    status: "open",
    assignee: "backend-team",
  },
  {
    title: "Search returns no results for exact match queries",
    body: "If I search for a user by their exact email, the search returns empty. Partial matches work.",
    priority: "P1",
    category: "search",
    status: "open",
    assignee: "backend-team",
  },
];

// --- New tickets coming in (some are duplicates / near-duplicates) ---
const incomingTickets = [
  {
    title: "Can't sign in - server error on Chrome",
    body: "I get a 500 error when trying to log in. Using Chrome on Windows.",
  },
  {
    title: "Notification tap crashes the Android app",
    body: "Every time I tap a notification on my Android phone, the app closes immediately.",
  },
  {
    title: "Webhook delivery failing with timeout",
    body: "Our webhook endpoint isn't receiving events. Looks like the requests are timing out.",
  },
];

async function main() {
  console.log("=== Support Ticket Dedup & Routing ===\n");
  console.log(`Ollama base URL : ${OLLAMA_BASE_URL}`);
  console.log(`Embedding model : ${EMBEDDING_MODEL}`);
  console.log(`Chat model      : ${CHAT_MODEL}\n`);

  // Step 1: Create a vector database.
  // nomic-embed-text produces 768-dimensional vectors. Update this if you switch
  // embedding models (e.g., mxbai-embed-large → 1024, OpenAI ada-002 → 1536).
  const db = new VectorDB({
    dimensions: 768,
    distanceMetric: 'Cosine',
  });

  // Step 2: Index all existing tickets
  console.log(`Indexing ${existingTickets.length} existing tickets via Ollama embeddings...\n`);

  const ticketIds = [];
  for (const ticket of existingTickets) {
    const text = `${ticket.title} ${ticket.body}`;
    const vector = await embed(text);

    const id = await db.insert({
      vector,
      metadata: {
        title: ticket.title,
        priority: ticket.priority,
        category: ticket.category,
        status: ticket.status,
        assignee: ticket.assignee,
      },
    });
    ticketIds.push(id);
    process.stdout.write('.');
  }
  console.log(`\n\nIndexed ${ticketIds.length} tickets.\n`);
  console.log("---\n");

  // Step 3: Process incoming tickets - find duplicates and route
  for (const incoming of incomingTickets) {
    console.log(`NEW TICKET: "${incoming.title}"`);
    console.log(`  Body: ${incoming.body}\n`);

    const queryVector = await embed(`${incoming.title} ${incoming.body}`);

    // Search for similar tickets. k=3 means "give me the 3 closest matches".
    const results = await db.search({
      vector: queryVector,
      k: 3,
    });

    // Score threshold: anything above 0.85 cosine similarity is likely a duplicate
    // when using real embeddings. Tune this based on observed scores with your data.
    const DUPLICATE_THRESHOLD = 0.85;

    const potentialDupes = results.filter(r => r.score >= DUPLICATE_THRESHOLD);

    if (potentialDupes.length > 0) {
      console.log(`  ⚠ POTENTIAL DUPLICATES FOUND (${potentialDupes.length}):`);
      for (const match of potentialDupes) {
        console.log(`    - [${match.score.toFixed(3)}] "${match.metadata?.title}"`);
        console.log(`      Status: ${match.metadata?.status} | Assignee: ${match.metadata?.assignee}`);
      }

      // Auto-route: assign to the same team as the best matching ticket
      const bestMatch = potentialDupes[0];
      const explanation = await explainRouting(incoming, bestMatch);

      console.log(`\n  → AUTO-ROUTE: Assign to ${bestMatch.metadata?.assignee}`);
      console.log(`    Reason: ${explanation}`);
    } else {
      console.log("  ✓ No duplicates found. This is a new issue.");
      console.log("  → Route to triage queue for manual assignment.");

      // Show what DID match, even if below threshold, for context
      if (results.length > 0) {
        console.log(`\n  Closest existing tickets (below threshold):`);
        for (const match of results.slice(0, 2)) {
          console.log(`    - [${match.score.toFixed(3)}] "${match.metadata?.title}"`);
        }
      }
    }
    console.log("\n---\n");
  }

  // Step 4: Demonstrate metadata filtering
  // "Show me only open P0 tickets similar to this query"
  console.log("=== Filtered Search: Open P0 tickets related to 'auth' ===\n");

  const authQuery = await embed("authentication login sign in error");
  const filtered = await db.search({
    vector: authQuery,
    k: 5,
    filter: { priority: "P0", status: "open" },
  });

  for (const match of filtered) {
    console.log(`  [${match.score.toFixed(3)}] ${match.metadata?.title}`);
    console.log(`    ${match.metadata?.priority} | ${match.metadata?.category} | ${match.metadata?.assignee}`);
  }

  console.log("\n=== Done ===");
}

main().catch(console.error);
