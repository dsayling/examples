/**
 * server.mjs — HTTP server for the BDD converter
 *
 * Wraps the core logic from index.mjs in a small HTTP server suitable for
 * Cloud Run or any container runtime. Indexes are built once on startup and
 * reused across all requests.
 *
 * Routes:
 *   GET  /health    — 200 once indexes are ready, 503 during startup
 *   POST /convert   — body: { id, title, spec } → plain-text Gherkin
 *   POST /feedback  — body: { queryId, acceptedStepId } → logs to bucket
 *
 * Persistence:
 *   On startup the server tries to restore indexes from the bucket snapshot
 *   before falling back to a full rebuild from the corpus JSON. On SIGTERM
 *   (sent by `docker compose down` and Cloud Run before container shutdown)
 *   it snapshots the current index state back to the bucket before exiting,
 *   so learned state is never lost across deployments.
 */

import http from 'node:http';
import { buildIndexes, convertRequirement, restoreIndexes, snapshotIndexes } from './index.mjs';
import * as storage from './storage.mjs';

const PORT = parseInt(process.env.PORT || '8080', 10);

let indexes   = null;   // set once startup completes
let ready     = false;

// --- Startup ---

async function startup() {
  console.log('Starting BDD converter service...');

  // Try to restore from a bucket snapshot first — skips re-embedding entirely
  // if the indexes were previously built (either warm volume or bucket snapshot).
  const restored = await restoreIndexes();
  if (restored) {
    console.log('Index state restored. Building in-memory VectorDB from disk...');
  } else {
    console.log('No snapshot found. Building indexes from corpus (first run)...');
  }

  indexes = await buildIndexes();
  ready   = true;

  // If this was a first run, export a snapshot so future starts are fast.
  if (!restored) {
    await snapshotIndexes();
  }

  console.log(`Server ready on port ${PORT}`);
}

// --- Graceful shutdown ---
// docker compose down and Cloud Run both send SIGTERM before killing the container.
// We use that window to snapshot the learned index state to the bucket.

async function shutdown(signal) {
  console.log(`\nReceived ${signal} — snapshotting indexes before exit...`);
  try {
    await snapshotIndexes();
    console.log('Snapshot complete. Exiting.');
  } catch (err) {
    console.error('Snapshot failed:', err.message);
  }
  process.exit(0);
}

process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT',  () => shutdown('SIGINT'));

// --- Request handling ---

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', chunk => chunks.push(chunk));
    req.on('end',  () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function send(res, status, body, contentType = 'text/plain') {
  res.writeHead(status, { 'Content-Type': contentType });
  res.end(typeof body === 'string' ? body : JSON.stringify(body));
}

const server = http.createServer(async (req, res) => {
  // Health check — used by Docker Compose depends_on and Cloud Run startup probes
  if (req.method === 'GET' && req.url === '/health') {
    return ready
      ? send(res, 200, 'ok')
      : send(res, 503, 'starting');
  }

  // Convert a requirement to Gherkin
  if (req.method === 'POST' && req.url === '/convert') {
    if (!ready) return send(res, 503, 'Service is starting up, try again shortly.');
    try {
      const { id, title, spec } = JSON.parse(await readBody(req));
      if (!title || !spec) return send(res, 400, 'Body must include title and spec.');
      const gherkin = await convertRequirement(indexes, { id: id || 'REQ', title, spec });
      return send(res, 200, gherkin.trim());
    } catch (err) {
      console.error('/convert error:', err.message);
      return send(res, 500, 'Conversion failed: ' + err.message);
    }
  }

  // Record accepted feedback — appends to feedback/events.jsonl in the bucket.
  // This is the durable record of what the team accepted. It survives any
  // infrastructure failure and can be replayed to re-train a fresh index.
  if (req.method === 'POST' && req.url === '/feedback') {
    try {
      const { queryId, acceptedStepId } = JSON.parse(await readBody(req));
      if (!acceptedStepId) return send(res, 400, 'Body must include acceptedStepId.');
      await storage.append('feedback/events.jsonl', {
        queryId,
        acceptedStepId,
        timestamp: new Date().toISOString(),
      });
      return send(res, 200, 'ok');
    } catch (err) {
      console.error('/feedback error:', err.message);
      return send(res, 500, 'Feedback record failed: ' + err.message);
    }
  }

  send(res, 404, 'Not found');
});

server.listen(PORT, async () => {
  try {
    await startup();
  } catch (err) {
    console.error('Startup failed:', err);
    process.exit(1);
  }
});
