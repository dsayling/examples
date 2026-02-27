/**
 * Example 3: RAG Document Store - Index Docs, Query with Natural Language
 *
 * The problem: You have internal docs (runbooks, architecture decisions, API specs,
 * onboarding guides) scattered across markdown files, Notion, Confluence, whatever.
 * When someone asks "how do we handle database migrations?" they get a link to a
 * 50-page Confluence space and have to dig through it themselves.
 *
 * What this does:
 *   1. Chunks your documents into paragraphs
 *   2. Embeds and stores each chunk with source metadata
 *   3. When someone asks a question, finds the most relevant chunks
 *   4. Those chunks become context for an LLM to generate an actual answer
 *
 * This is RAG (Retrieval-Augmented Generation) - the most common production use
 * case for vector databases. Instead of fine-tuning a model on your docs (expensive,
 * stale), you retrieve relevant context at query time and pass it to the model.
 *
 * Why ruvector for RAG:
 *   - Sub-millisecond retrieval means your chatbot doesn't add latency on top of
 *     the already-slow LLM response time.
 *   - Self-learning: the GNN layer observes which retrieved chunks users actually
 *     find helpful (thumbs up/down on answers) and adjusts retrieval ranking.
 *     After a few weeks, retrieval quality improves without re-indexing.
 *   - Metadata filtering: query only "architecture" docs, or docs updated in the
 *     last 30 days, or docs owned by a specific team.
 */

import { VectorDB } from 'ruvector';

// --- Fake embedding (same approach as other examples) ---
function fakeEmbed(text) {
  const vec = new Float32Array(128);
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    vec[i % 128] += c * 0.001;
    vec[(i * 7 + 13) % 128] += c * 0.0005;
    vec[(i * 3 + 41) % 128] += c * 0.0003;
  }
  const mag = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
  for (let i = 0; i < vec.length; i++) vec[i] /= mag || 1;
  return vec;
}

// --- Simulated internal documentation ---
// Each doc has a source, title, category, and content split into chunks.
const documents = [
  {
    source: "runbooks/database-migrations.md",
    title: "Database Migration Runbook",
    category: "runbook",
    team: "platform",
    lastUpdated: "2025-11-15",
    chunks: [
      "Database migrations are managed through Flyway. All migration scripts live in db/migrations/ and follow the naming convention V{version}__{description}.sql. Never edit an existing migration that has been applied to production.",
      "To create a new migration, run 'make db-migrate-create name=add_users_table'. This generates a timestamped SQL file. Write your DDL changes there. Always include a rollback comment block at the bottom showing how to reverse the change.",
      "Before deploying a migration to production, it must pass review from the platform team. Migrations that lock tables for more than 5 seconds must use the online DDL process: create new table, backfill, swap, drop old. See the 'Zero-Downtime Migrations' section.",
      "Rollback procedure: If a migration fails in production, DO NOT manually edit the database. Run 'make db-migrate-rollback' which executes the rollback block from the failed migration. If that fails, page the on-call DBA.",
    ],
  },
  {
    source: "architecture/auth-system.md",
    title: "Authentication System Architecture",
    category: "architecture",
    team: "security",
    lastUpdated: "2025-09-22",
    chunks: [
      "Authentication uses a JWT-based flow. The auth service issues short-lived access tokens (15 min TTL) and long-lived refresh tokens (30 day TTL). Access tokens are stored in memory only. Refresh tokens are stored in HttpOnly secure cookies.",
      "Token refresh happens automatically via the API client interceptor. When a request returns 401, the interceptor calls /auth/refresh with the cookie, gets a new access token, and retries the original request. This is transparent to the calling code.",
      "For service-to-service auth, we use mTLS with certificates managed by our internal CA. Each service has a unique certificate with its service name in the CN field. The API gateway validates certificates and passes the service identity in X-Service-Name header.",
      "MFA is required for all admin accounts. We support TOTP (Google Authenticator) and WebAuthn (hardware keys). MFA enrollment is enforced on first login for users in the 'admin' role. The MFA challenge is issued after password verification.",
    ],
  },
  {
    source: "guides/onboarding.md",
    title: "New Developer Onboarding Guide",
    category: "guide",
    team: "engineering",
    lastUpdated: "2025-12-01",
    chunks: [
      "Welcome! Start by cloning the monorepo: git clone git@github.com:company/platform.git. Then run 'make setup' which installs dependencies, sets up your local database, seeds test data, and configures git hooks.",
      "Our stack: TypeScript everywhere. Backend is Node.js with Fastify, frontend is React with Next.js, mobile is React Native. Database is PostgreSQL with Redis for caching. Message queue is RabbitMQ. CI/CD is GitHub Actions.",
      "Development workflow: Create a branch from main, make changes, open a PR. PRs require 2 approvals and passing CI (lint, type check, unit tests, integration tests). Merges to main auto-deploy to staging. Production deploys happen via the release train every Tuesday.",
      "Monitoring and debugging: All services log to Datadog. Traces are available in the APM tab. For local debugging, run 'make dev' which starts all services with hot reload. Use 'make logs service=api' to tail logs for a specific service.",
    ],
  },
  {
    source: "runbooks/incident-response.md",
    title: "Incident Response Playbook",
    category: "runbook",
    team: "sre",
    lastUpdated: "2025-10-08",
    chunks: [
      "Severity levels: SEV1 = complete outage or data loss, SEV2 = major feature broken affecting >10% of users, SEV3 = minor feature degraded, SEV4 = cosmetic issue. SEV1 and SEV2 require an incident commander and a dedicated Slack channel.",
      "When paged for an incident: 1) Acknowledge the page within 5 minutes. 2) Join #incidents in Slack. 3) Assess severity and declare it. 4) For SEV1/2, open a Zoom bridge and post the link. 5) Begin investigation. 6) Post status updates every 15 minutes.",
      "After resolution, the incident commander creates a post-mortem within 48 hours. Use the template in docs/templates/postmortem.md. Focus on timeline, root cause, and action items. No blame. Post-mortems are reviewed in the weekly engineering meeting.",
    ],
  },
  {
    source: "architecture/api-design.md",
    title: "API Design Guidelines",
    category: "architecture",
    team: "platform",
    lastUpdated: "2025-08-30",
    chunks: [
      "All APIs follow REST conventions. Use nouns for resources (GET /users, POST /orders). Use HTTP status codes correctly: 200 for success, 201 for created, 400 for bad input, 401 for unauthenticated, 403 for unauthorized, 404 for not found, 500 for server errors.",
      "Pagination: Use cursor-based pagination for all list endpoints. Response format: { data: [...], pagination: { next_cursor: 'abc', has_more: true } }. Do NOT use offset-based pagination as it breaks with concurrent writes.",
      "Versioning: APIs are versioned via URL path (/v1/users, /v2/users). Breaking changes require a new version. Non-breaking additions (new optional fields, new endpoints) can be added to existing versions. Deprecated versions are supported for 6 months.",
      "Rate limiting: All endpoints are rate-limited. Default is 100 requests per minute per API key. Higher limits require approval from the platform team. Rate limit headers (X-RateLimit-Remaining, X-RateLimit-Reset) are included in every response.",
    ],
  },
];

async function main() {
  console.log("=== RAG Document Store ===\n");

  const db = new VectorDB({
    dimensions: 128,
    distanceMetric: 'Cosine',
  });

  // Step 1: Index all document chunks
  let totalChunks = 0;
  for (const doc of documents) {
    for (let i = 0; i < doc.chunks.length; i++) {
      const chunk = doc.chunks[i];
      const vector = fakeEmbed(chunk);

      await db.insert({
        vector,
        metadata: {
          source: doc.source,
          title: doc.title,
          category: doc.category,
          team: doc.team,
          lastUpdated: doc.lastUpdated,
          chunkIndex: i,
          text: chunk,
        },
      });
      totalChunks++;
    }
  }

  console.log(`Indexed ${totalChunks} chunks from ${documents.length} documents.\n`);

  // Step 2: Answer questions using retrieved context
  const questions = [
    {
      question: "How do I create a database migration?",
      note: "Should pull from the database migration runbook",
    },
    {
      question: "What happens when a JWT token expires?",
      note: "Should find the auth system architecture chunks about token refresh",
    },
    {
      question: "What do I do when I get paged for an outage?",
      note: "Should find the incident response playbook",
    },
    {
      question: "How does API pagination work?",
      note: "Should find the API design guidelines about cursor-based pagination",
    },
  ];

  for (const { question, note } of questions) {
    console.log(`QUESTION: "${question}"`);
    console.log(`(Expected: ${note})\n`);

    const queryVector = fakeEmbed(question);

    // Retrieve top 3 most relevant chunks
    const results = await db.search({
      vector: queryVector,
      k: 3,
    });

    console.log("  Retrieved context:");
    for (const [i, match] of results.entries()) {
      const text = match.metadata?.text || "";
      const preview = text.length > 120 ? text.slice(0, 120) + "..." : text;
      console.log(`\n  ${i + 1}. [${match.score.toFixed(3)}] from "${match.metadata?.title}"`);
      console.log(`     Source: ${match.metadata?.source} (chunk ${match.metadata?.chunkIndex})`);
      console.log(`     Team: ${match.metadata?.team} | Updated: ${match.metadata?.lastUpdated}`);
      console.log(`     "${preview}"`);
    }

    // In production, you'd now pass these chunks to an LLM:
    //
    //   const context = results.map(r => r.metadata.text).join('\n\n');
    //   const answer = await llm.chat({
    //     messages: [
    //       { role: 'system', content: `Answer based on this context:\n${context}` },
    //       { role: 'user', content: question },
    //     ]
    //   });
    //
    // The LLM gets grounded, accurate answers because it has the real docs as context,
    // not whatever it hallucinated from training data.

    console.log("\n  → In production: pass these chunks as context to your LLM");
    console.log("    The model answers from YOUR docs, not hallucinated training data.\n");
    console.log("  ---\n");
  }

  // Step 3: Demonstrate filtered retrieval
  console.log("=== Filtered Retrieval: Only 'runbook' docs from 'sre' or 'platform' team ===\n");

  const filteredQuery = fakeEmbed("how to handle production issues and rollbacks");
  const filteredResults = await db.search({
    vector: filteredQuery,
    k: 3,
    filter: { category: "runbook" },
  });

  for (const match of filteredResults) {
    const text = match.metadata?.text || "";
    const preview = text.length > 100 ? text.slice(0, 100) + "..." : text;
    console.log(`  [${match.score.toFixed(3)}] ${match.metadata?.title} (${match.metadata?.team})`);
    console.log(`    "${preview}"\n`);
  }

  console.log("  → Filtering by category/team ensures you only retrieve relevant docs.");
  console.log("    No runbook answers leak into architecture questions, and vice versa.\n");

  console.log("=== Done ===");
}

main().catch(console.error);
