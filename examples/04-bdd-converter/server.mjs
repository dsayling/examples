/**
 * server.mjs — HTTP server for the BDD converter
 *
 * Routes:
 *   GET  /           — browser UI (inlined HTML)
 *   GET  /health     — 200 once indexes are ready, 503 during startup
 *   POST /convert    — body: { id, title, spec } → JSON { id, scenarioKey, gherkin }
 *   POST /feedback   — body: { queryId, scenarioKey, acceptedScenario } → logs to bucket
 *   GET  /scenarios  — list of all stored .feature files (newest first)
 *   GET  /scenario?key=… — raw Gherkin text for a single stored scenario
 */

import http from 'node:http';
import { buildIndexes, convertRequirement, restoreIndexes, snapshotIndexes } from './index.mjs';
import * as storage from './storage.mjs';

const PORT = parseInt(process.env.PORT || '8080', 10);

let indexes = null;
let ready   = false;

// --- Startup ---

async function startup() {
  console.log('Starting BDD converter service...');
  const restored = await restoreIndexes();
  if (restored) {
    console.log('Index state restored. Building in-memory VectorDB from disk...');
  } else {
    console.log('No snapshot found. Building indexes from corpus (first run)...');
  }
  indexes = await buildIndexes();
  ready   = true;
  if (!restored) {
    await snapshotIndexes();
  }
  console.log(`Server ready on port ${PORT}`);
}

// --- Graceful shutdown ---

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

// --- Helpers ---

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

function isoFilename() {
  return new Date().toISOString().replace(/:/g, '-');
}

// --- Browser UI ---

const UI_HTML = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>BDD Converter</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: system-ui, -apple-system, sans-serif; background: #f5f5f5; color: #1a1a1a; min-height: 100vh; }

    header { background: #1e293b; color: #fff; padding: 1rem 2rem; display: flex; align-items: center; gap: 1rem; }
    header h1 { font-size: 1.25rem; font-weight: 600; flex: 1; }
    .badge { padding: 0.25rem 0.75rem; border-radius: 999px; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.04em; }
    .badge.ready    { background: #16a34a; color: #fff; }
    .badge.starting { background: #d97706; color: #fff; }
    .badge.offline  { background: #dc2626; color: #fff; }

    main { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; padding: 1.5rem; max-width: 1400px; margin: 0 auto; }
    @media (max-width: 800px) { main { grid-template-columns: 1fr; } }

    .panel { background: #fff; border-radius: 0.75rem; padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    .panel h2 { font-size: 1rem; font-weight: 600; color: #374151; margin-bottom: 1rem; }

    label { display: block; font-size: 0.875rem; font-weight: 500; color: #374151; margin-bottom: 0.25rem; }
    input, textarea {
      width: 100%; padding: 0.5rem 0.75rem; border: 1px solid #d1d5db; border-radius: 0.5rem;
      font-family: inherit; font-size: 0.875rem; transition: border-color 0.15s;
    }
    input:focus, textarea:focus { outline: none; border-color: #6366f1; box-shadow: 0 0 0 3px rgba(99,102,241,0.12); }
    textarea { resize: vertical; min-height: 180px; }
    .field { margin-bottom: 1rem; }

    button {
      padding: 0.625rem 1.25rem; border: none; border-radius: 0.5rem;
      font-family: inherit; font-size: 0.875rem; font-weight: 600; cursor: pointer; transition: opacity 0.15s;
    }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary { background: #6366f1; color: #fff; width: 100%; margin-top: 0.25rem; }
    .btn-primary:hover:not(:disabled) { background: #4f46e5; }
    .btn-save { background: #16a34a; color: #fff; }
    .btn-save:hover { background: #15803d; }

    .error-banner {
      background: #fef2f2; color: #dc2626; border: 1px solid #fecaca;
      border-radius: 0.5rem; padding: 0.75rem; margin-top: 0.75rem; font-size: 0.875rem;
    }

    .spinner-wrap { display: flex; align-items: center; gap: 0.75rem; padding: 2rem 0; color: #6b7280; font-size: 0.875rem; }
    .spinner { width: 22px; height: 22px; border: 3px solid #e5e7eb; border-top-color: #6366f1; border-radius: 50%; animation: spin 0.75s linear infinite; flex-shrink: 0; }
    @keyframes spin { to { transform: rotate(360deg); } }

    .result-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.75rem; gap: 0.5rem; flex-wrap: wrap; }
    .result-key { font-size: 0.775rem; color: #6b7280; font-family: monospace; flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    pre#gherkin-output {
      background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 0.5rem;
      padding: 1rem; font-family: 'Menlo', 'Monaco', 'Courier New', monospace;
      font-size: 0.8rem; line-height: 1.6; overflow-x: auto; white-space: pre-wrap; word-break: break-word;
    }
    .kw-purple { color: #7c3aed; font-weight: 600; }
    .kw-blue   { color: #2563eb; font-weight: 600; }
    .kw-green  { color: #15803d; font-weight: 600; }
    .kw-amber  { color: #b45309; font-weight: 600; }
    .kw-gray   { color: #9ca3af; font-style: italic; }
    .save-confirm { color: #16a34a; font-size: 0.875rem; font-weight: 500; margin-top: 0.5rem; }
    .placeholder-msg { color: #9ca3af; font-size: 0.875rem; padding: 2rem 0; }

    footer { max-width: 1400px; margin: 0 auto; padding: 0 1.5rem 1.5rem; }
    .scenarios-panel { background: #fff; border-radius: 0.75rem; padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    .scenarios-panel h2 { font-size: 1rem; font-weight: 600; color: #374151; margin-bottom: 0.75rem; }
    #scenarios-list { list-style: none; }
    #scenarios-list li {
      display: flex; align-items: center; gap: 0.75rem; padding: 0.6rem 0.75rem;
      border-radius: 0.5rem; cursor: pointer; transition: background 0.1s; font-size: 0.875rem;
    }
    #scenarios-list li:hover { background: #f1f5f9; }
    #scenarios-list li.empty { color: #9ca3af; cursor: default; font-style: italic; }
    #scenarios-list li.empty:hover { background: none; }
    .req-id { font-family: monospace; font-weight: 700; color: #6366f1; background: #eef2ff; padding: 0.125rem 0.5rem; border-radius: 0.25rem; flex-shrink: 0; }
    .ts   { color: #6b7280; font-size: 0.8rem; }
    .sz   { color: #9ca3af; font-size: 0.75rem; margin-left: auto; flex-shrink: 0; }
  </style>
</head>
<body>
  <header>
    <h1>BDD Converter</h1>
    <span id="status-badge" class="badge starting">Starting\u2026</span>
  </header>

  <main>
    <div class="panel">
      <h2>Requirement</h2>
      <form id="convert-form">
        <div class="field">
          <label for="req-id">Request ID</label>
          <input id="req-id" type="text" placeholder="REQ-001" />
        </div>
        <div class="field">
          <label for="title">Title <span style="color:#dc2626">*</span></label>
          <input id="title" type="text" placeholder="e.g. Password Reset Flow" required />
        </div>
        <div class="field">
          <label for="spec">Spec <span style="color:#dc2626">*</span></label>
          <textarea id="spec" placeholder="Describe the requirement in plain language\u2026" required></textarea>
        </div>
        <div id="error-banner" class="error-banner" style="display:none"></div>
        <button type="submit" class="btn-primary" id="generate-btn">Generate</button>
      </form>
    </div>

    <div class="panel">
      <h2>Result</h2>
      <div id="spinner" class="spinner-wrap" style="display:none">
        <div class="spinner"></div>
        Generating Gherkin\u2026 this may take 30\u201360 s on CPU
      </div>
      <div id="result-pane" style="display:none">
        <div class="result-header">
          <span class="result-key" id="result-key"></span>
          <button class="btn-save" id="save-btn">Save as accepted</button>
        </div>
        <pre id="gherkin-output"></pre>
        <div id="save-confirm" class="save-confirm" style="display:none">\u2713 Saved to feedback log</div>
      </div>
      <div id="placeholder" class="placeholder-msg">Fill in a requirement and click Generate.</div>
    </div>
  </main>

  <footer>
    <div class="scenarios-panel">
      <h2>Recent Scenarios</h2>
      <ul id="scenarios-list">
        <li class="empty">No scenarios yet</li>
      </ul>
    </div>
  </footer>

  <script>
    var currentGherkin = null;
    var currentScenarioKey = null;

    function escHtml(s) {
      return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    }

    function highlightGherkin(text) {
      return text.split('\\n').map(function(line) {
        var t = line.trimStart();
        var cls = '';
        if (/^(Feature:|Background:)/.test(t))                     cls = 'kw-purple';
        else if (/^(Scenario:|Scenario Outline:|Examples:)/.test(t)) cls = 'kw-blue';
        else if (/^(Given |When |Then )/.test(t))                   cls = 'kw-green';
        else if (/^(And |But )/.test(t))                            cls = 'kw-amber';
        else if (/^#/.test(t))                                       cls = 'kw-gray';
        var esc = escHtml(line);
        return cls ? '<span class="' + cls + '">' + esc + '</span>' : esc;
      }).join('\\n');
    }

    function showResult(gherkin, key) {
      currentGherkin = gherkin;
      currentScenarioKey = key;
      document.getElementById('gherkin-output').innerHTML = highlightGherkin(gherkin);
      document.getElementById('result-key').textContent = key ? key.split('/').slice(1).join('/') : '';
      document.getElementById('result-pane').style.display = '';
      document.getElementById('placeholder').style.display = 'none';
      document.getElementById('save-confirm').style.display = 'none';
    }

    document.getElementById('convert-form').addEventListener('submit', function(e) {
      e.preventDefault();
      var reqId = document.getElementById('req-id').value.trim() || 'REQ';
      var title = document.getElementById('title').value.trim();
      var spec  = document.getElementById('spec').value.trim();
      var btn   = document.getElementById('generate-btn');
      btn.disabled = true;
      btn.textContent = 'Generating\u2026';
      document.getElementById('spinner').style.display = '';
      document.getElementById('result-pane').style.display = 'none';
      document.getElementById('placeholder').style.display = 'none';
      document.getElementById('error-banner').style.display = 'none';

      fetch('/convert', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id: reqId, title: title, spec: spec}),
      })
      .then(function(res) {
        if (!res.ok) return res.text().then(function(t) { throw new Error('HTTP ' + res.status + ': ' + t); });
        return res.json();
      })
      .then(function(data) {
        showResult(data.gherkin, data.scenarioKey);
        fetchRecentScenarios();
      })
      .catch(function(err) {
        var banner = document.getElementById('error-banner');
        banner.textContent = err.message;
        banner.style.display = '';
        document.getElementById('placeholder').style.display = '';
      })
      .finally(function() {
        document.getElementById('spinner').style.display = 'none';
        btn.disabled = false;
        btn.textContent = 'Generate';
      });
    });

    document.getElementById('save-btn').addEventListener('click', function() {
      if (!currentGherkin || !currentScenarioKey) return;
      fetch('/feedback', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          queryId: currentScenarioKey,
          scenarioKey: currentScenarioKey,
          acceptedScenario: currentGherkin,
        }),
      })
      .then(function() {
        document.getElementById('save-confirm').style.display = '';
        fetchRecentScenarios();
      });
    });

    function loadScenario(key) {
      fetch('/scenario?key=' + encodeURIComponent(key))
      .then(function(res) {
        if (!res.ok) throw new Error('Not found');
        return res.text();
      })
      .then(function(text) { showResult(text, key); })
      .catch(function() {});
    }

    function fetchRecentScenarios() {
      fetch('/scenarios')
      .then(function(res) { return res.json(); })
      .then(function(items) {
        var list = document.getElementById('scenarios-list');
        if (!items.length) {
          list.innerHTML = '<li class="empty">No scenarios yet</li>';
          return;
        }
        list.innerHTML = items.map(function(item) {
          var ts = '';
          try { ts = new Date(item.timestamp).toLocaleString(); } catch(e) { ts = item.timestamp || ''; }
          var sz = item.size > 1024 ? (item.size / 1024).toFixed(1) + ' KB' : item.size + ' B';
          return '<li data-key="' + escHtml(item.key) + '" onclick="loadScenario(this.dataset.key)">' +
                 '<span class="req-id">' + escHtml(item.reqId) + '</span>' +
                 '<span class="ts">' + escHtml(ts) + '</span>' +
                 '<span class="sz">' + escHtml(sz) + '</span></li>';
        }).join('');
      })
      .catch(function() {});
    }

    function checkHealth() {
      var badge = document.getElementById('status-badge');
      fetch('/health')
      .then(function(res) {
        if (res.ok) { badge.textContent = 'Ready'; badge.className = 'badge ready'; }
        else        { badge.textContent = 'Starting\u2026'; badge.className = 'badge starting'; }
      })
      .catch(function() { badge.textContent = 'Offline'; badge.className = 'badge offline'; });
    }

    checkHealth();
    setInterval(checkHealth, 10000);
    fetchRecentScenarios();
    setInterval(fetchRecentScenarios, 30000);
  </script>
</body>
</html>`;

// --- Request handling ---

const server = http.createServer(async (req, res) => {
  const url  = new URL(req.url, 'http://localhost');
  const path = url.pathname;

  // Browser UI
  if (req.method === 'GET' && path === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end(UI_HTML);
  }

  // Health check
  if (req.method === 'GET' && path === '/health') {
    return ready
      ? send(res, 200, 'ok')
      : send(res, 503, 'starting');
  }

  // Convert a requirement to Gherkin, upload to bucket, return JSON
  if (req.method === 'POST' && path === '/convert') {
    if (!ready) return send(res, 503, 'Service is starting up, try again shortly.');
    try {
      const { id, title, spec } = JSON.parse(await readBody(req));
      if (!title || !spec) return send(res, 400, 'Body must include title and spec.');
      const reqId = id || 'REQ';
      const gherkin = await convertRequirement(indexes, { id: reqId, title, spec });
      const scenarioKey = `scenarios/${reqId}/${isoFilename()}.feature`;
      await storage.upload(scenarioKey, gherkin.trim());
      return send(res, 200, { id: reqId, scenarioKey, gherkin: gherkin.trim() }, 'application/json');
    } catch (err) {
      console.error('/convert error:', err.message);
      return send(res, 500, 'Conversion failed: ' + err.message);
    }
  }

  // Record accepted feedback — stores full scenario text for auditability
  if (req.method === 'POST' && path === '/feedback') {
    try {
      const { queryId, scenarioKey, acceptedScenario } = JSON.parse(await readBody(req));
      if (!acceptedScenario) return send(res, 400, 'Body must include acceptedScenario.');
      await storage.append('feedback/events.jsonl', {
        queryId,
        scenarioKey,
        acceptedScenario,
        timestamp: new Date().toISOString(),
      });
      return send(res, 200, 'ok');
    } catch (err) {
      console.error('/feedback error:', err.message);
      return send(res, 500, 'Feedback record failed: ' + err.message);
    }
  }

  // List all stored scenarios (newest first)
  if (req.method === 'GET' && path === '/scenarios') {
    try {
      const objects = await storage.list('scenarios/');
      const items = objects.map(obj => {
        const parts    = obj.key.split('/');
        const reqId    = parts[1];
        const filename = parts[parts.length - 1].replace('.feature', '');
        // Reverse the colon→dash substitution made by isoFilename() (only in time portion)
        const timestamp = filename.replace(/T(\d{2})-(\d{2})-(\d{2})/, 'T$1:$2:$3');
        return { key: obj.key, reqId, timestamp, size: obj.size };
      });
      return send(res, 200, items, 'application/json');
    } catch (err) {
      console.error('/scenarios error:', err.message);
      return send(res, 500, 'Failed to list scenarios: ' + err.message);
    }
  }

  // Fetch raw Gherkin for a single stored scenario
  if (req.method === 'GET' && path === '/scenario') {
    const key = url.searchParams.get('key');
    if (!key || !key.startsWith('scenarios/')) {
      return send(res, 400, 'Invalid or missing key parameter.');
    }
    try {
      const data = await storage.download(key);
      if (!data) return send(res, 404, 'Scenario not found.');
      return send(res, 200, data.toString('utf8'), 'text/plain');
    } catch (err) {
      console.error('/scenario error:', err.message);
      return send(res, 500, 'Failed to fetch scenario: ' + err.message);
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
