/**
 * Example 2: Codebase Search - Find Similar Functions Across a Project
 *
 * The problem: You're working in a large codebase. You just wrote a utility
 * function and wonder "did someone already write something like this?" Or you
 * found a bug in one function and want to find all similar implementations
 * that might have the same bug.
 *
 * What this does:
 *   1. Indexes code snippets (functions, classes, etc.) as vectors with metadata
 *   2. Lets you search by description ("retry logic with exponential backoff")
 *   3. Finds semantically similar code, not just text matches
 *
 * Why this beats grep/ripgrep:
 *   - grep finds "retry" in variable names and comments. This finds ACTUAL retry
 *     logic even if the code never uses the word "retry".
 *   - You can search by intent: "function that validates email" finds the code
 *     even if it's called `checkUserInput` and uses a regex internally.
 *
 * Why ruvector specifically:
 *   - Fast enough to run on every save in your editor (sub-millisecond search)
 *   - The self-learning aspect: as you search and pick results, the GNN layer
 *     learns which code patterns you consider "similar" and adjusts ranking.
 *     After a week of use, searches for "error handling" will prioritize the
 *     patterns YOUR team uses, not generic matches.
 */

import { VectorDB } from 'ruvector';

// --- Fake embedding (same approach as example 1) ---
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

// --- Simulated codebase: functions you'd find in a real project ---
const codeSnippets = [
  {
    filePath: "src/api/client.ts",
    name: "fetchWithRetry",
    language: "typescript",
    description: "HTTP fetch wrapper with exponential backoff retry logic",
    code: `async function fetchWithRetry(url: string, options: RequestInit, maxRetries = 3) {
  for (let attempt = 0; attempt < maxRetries; attempt++) {
    try {
      const response = await fetch(url, options);
      if (response.ok) return response;
      if (response.status >= 500) throw new Error(\`Server error: \${response.status}\`);
      return response; // 4xx errors don't retry
    } catch (err) {
      if (attempt === maxRetries - 1) throw err;
      await new Promise(r => setTimeout(r, Math.pow(2, attempt) * 1000));
    }
  }
}`,
  },
  {
    filePath: "src/utils/validation.ts",
    name: "validateEmail",
    language: "typescript",
    description: "Email address validation using regex",
    code: `function validateEmail(email: string): boolean {
  const re = /^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$/;
  return re.test(email);
}`,
  },
  {
    filePath: "src/services/cache.ts",
    name: "LRUCache",
    language: "typescript",
    description: "Least recently used cache with TTL expiration",
    code: `class LRUCache<K, V> {
  private cache = new Map<K, { value: V; expiry: number }>();
  constructor(private maxSize: number, private ttlMs: number) {}

  get(key: K): V | undefined {
    const entry = this.cache.get(key);
    if (!entry) return undefined;
    if (Date.now() > entry.expiry) { this.cache.delete(key); return undefined; }
    this.cache.delete(key);
    this.cache.set(key, entry); // Move to end (most recent)
    return entry.value;
  }

  set(key: K, value: V): void {
    this.cache.delete(key);
    if (this.cache.size >= this.maxSize) {
      const oldest = this.cache.keys().next().value;
      this.cache.delete(oldest);
    }
    this.cache.set(key, { value, expiry: Date.now() + this.ttlMs });
  }
}`,
  },
  {
    filePath: "src/middleware/auth.ts",
    name: "verifyJWT",
    language: "typescript",
    description: "JWT token verification middleware for Express",
    code: `function verifyJWT(req: Request, res: Response, next: NextFunction) {
  const header = req.headers.authorization;
  if (!header?.startsWith('Bearer ')) return res.status(401).json({ error: 'No token' });
  try {
    const token = header.slice(7);
    const payload = jwt.verify(token, process.env.JWT_SECRET!);
    req.user = payload;
    next();
  } catch (err) {
    return res.status(403).json({ error: 'Invalid token' });
  }
}`,
  },
  {
    filePath: "src/utils/strings.ts",
    name: "slugify",
    language: "typescript",
    description: "Convert a string to a URL-safe slug",
    code: `function slugify(text: string): string {
  return text
    .toLowerCase()
    .trim()
    .replace(/[^\\w\\s-]/g, '')
    .replace(/[\\s_]+/g, '-')
    .replace(/-+/g, '-');
}`,
  },
  {
    filePath: "src/db/queries.ts",
    name: "paginatedQuery",
    language: "typescript",
    description: "Database query helper with cursor-based pagination",
    code: `async function paginatedQuery<T>(
  table: string,
  cursor?: string,
  limit = 50
): Promise<{ items: T[]; nextCursor?: string }> {
  let query = db.select().from(table).orderBy('created_at').limit(limit + 1);
  if (cursor) query = query.where('created_at', '>', cursor);
  const rows = await query;
  const hasMore = rows.length > limit;
  return {
    items: rows.slice(0, limit) as T[],
    nextCursor: hasMore ? rows[limit - 1].created_at : undefined,
  };
}`,
  },
  {
    filePath: "src/workers/queue.ts",
    name: "processJobQueue",
    language: "typescript",
    description: "Background job processor with retry and dead letter queue",
    code: `async function processJobQueue(queueName: string) {
  while (true) {
    const job = await redis.brpop(queueName, 30);
    if (!job) continue;
    try {
      const payload = JSON.parse(job[1]);
      await handlers[payload.type](payload.data);
      await redis.del(\`job:\${payload.id}:lock\`);
    } catch (err) {
      const retries = await redis.incr(\`job:\${job.id}:retries\`);
      if (retries >= 3) {
        await redis.lpush(\`\${queueName}:dead\`, job[1]);
      } else {
        await redis.lpush(queueName, job[1]); // Re-queue
        await new Promise(r => setTimeout(r, retries * 2000));
      }
    }
  }
}`,
  },
  {
    filePath: "src/api/ratelimit.ts",
    name: "rateLimiter",
    language: "typescript",
    description: "Sliding window rate limiter using Redis",
    code: `async function rateLimiter(key: string, maxRequests: number, windowMs: number) {
  const now = Date.now();
  const windowStart = now - windowMs;
  await redis.zremrangebyscore(key, 0, windowStart);
  const count = await redis.zcard(key);
  if (count >= maxRequests) {
    const oldestTimestamp = await redis.zrange(key, 0, 0, 'WITHSCORES');
    const retryAfter = windowMs - (now - Number(oldestTimestamp[1]));
    throw new RateLimitError(retryAfter);
  }
  await redis.zadd(key, now, \`\${now}:\${Math.random()}\`);
  await redis.expire(key, Math.ceil(windowMs / 1000));
}`,
  },
  {
    filePath: "src/services/upload.ts",
    name: "uploadToS3",
    language: "typescript",
    description: "Multipart file upload to S3 with progress tracking",
    code: `async function uploadToS3(file: Buffer, key: string, onProgress?: (pct: number) => void) {
  const PART_SIZE = 5 * 1024 * 1024; // 5MB parts
  const parts = Math.ceil(file.length / PART_SIZE);
  const { UploadId } = await s3.createMultipartUpload({ Bucket: BUCKET, Key: key });
  const uploaded = [];
  for (let i = 0; i < parts; i++) {
    const start = i * PART_SIZE;
    const partData = file.slice(start, start + PART_SIZE);
    const { ETag } = await s3.uploadPart({
      Bucket: BUCKET, Key: key, UploadId, PartNumber: i + 1, Body: partData,
    });
    uploaded.push({ ETag, PartNumber: i + 1 });
    onProgress?.(Math.round(((i + 1) / parts) * 100));
  }
  await s3.completeMultipartUpload({
    Bucket: BUCKET, Key: key, UploadId,
    MultipartUpload: { Parts: uploaded },
  });
}`,
  },
  {
    filePath: "src/utils/debounce.ts",
    name: "debounce",
    language: "typescript",
    description: "Debounce function to limit how often a callback fires",
    code: `function debounce<T extends (...args: any[]) => any>(fn: T, delayMs: number) {
  let timer: ReturnType<typeof setTimeout>;
  return (...args: Parameters<T>) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), delayMs);
  };
}`,
  },
];

async function main() {
  console.log("=== Codebase Search: Find Similar Functions ===\n");

  // Create a vector database for our code index
  const db = new VectorDB({
    dimensions: 128,
    distanceMetric: 'Cosine',
  });

  // Index all code snippets
  // We embed both the description AND the code itself for better matching.
  console.log(`Indexing ${codeSnippets.length} code snippets...\n`);

  for (const snippet of codeSnippets) {
    // Combine description + code for richer embeddings
    // In production, you might use a code-specific model like CodeBERT
    const textToEmbed = `${snippet.description}\n${snippet.code}`;
    const vector = fakeEmbed(textToEmbed);

    await db.insert({
      vector,
      metadata: {
        filePath: snippet.filePath,
        name: snippet.name,
        language: snippet.language,
        description: snippet.description,
        // Store the actual code so we can display it in results
        code: snippet.code,
      },
    });
  }

  console.log("Done indexing.\n");

  // --- Search scenarios ---

  const searches = [
    {
      label: "Search 1: 'retry logic with backoff'",
      query: "retry logic with exponential backoff when requests fail",
      why: "Should find fetchWithRetry AND processJobQueue - both have retry patterns",
    },
    {
      label: "Search 2: 'check if user input is valid'",
      query: "validate user input check if data is correct format",
      why: "Should find validateEmail even though the query never says 'email'",
    },
    {
      label: "Search 3: 'prevent too many API calls'",
      query: "limit the number of requests to prevent abuse throttling",
      why: "Should find rateLimiter and possibly debounce - both control call frequency",
    },
    {
      label: "Search 4: 'authentication check middleware'",
      query: "verify user is authenticated before allowing access to route",
      why: "Should find verifyJWT - semantic match on intent, not keyword",
    },
  ];

  for (const { label, query, why } of searches) {
    console.log(`--- ${label} ---`);
    console.log(`Query: "${query}"`);
    console.log(`Expected: ${why}\n`);

    const queryVector = fakeEmbed(query);
    const results = await db.search({ vector: queryVector, k: 3 });

    for (const [i, match] of results.entries()) {
      console.log(`  ${i + 1}. [${match.score.toFixed(3)}] ${match.metadata?.name}`);
      console.log(`     File: ${match.metadata?.filePath}`);
      console.log(`     Desc: ${match.metadata?.description}`);
    }
    console.log();
  }

  // --- Bonus: Find functions similar to a given function ---
  console.log("--- Bonus: 'Find code similar to THIS function' ---\n");

  const myNewCode = `async function retryOperation(operation, maxAttempts = 5) {
  for (let i = 0; i < maxAttempts; i++) {
    try {
      return await operation();
    } catch (error) {
      if (i === maxAttempts - 1) throw error;
      const delay = Math.min(1000 * Math.pow(2, i), 30000);
      await new Promise(resolve => setTimeout(resolve, delay));
    }
  }
}`;

  console.log("My new function:");
  console.log(myNewCode);
  console.log("\nSearching for similar existing code...\n");

  const codeVector = fakeEmbed(myNewCode);
  const similar = await db.search({ vector: codeVector, k: 3 });

  for (const [i, match] of similar.entries()) {
    console.log(`  ${i + 1}. [${match.score.toFixed(3)}] ${match.metadata?.name} (${match.metadata?.filePath})`);
    console.log(`     "${match.metadata?.description}"`);
  }

  console.log("\n  → These existing functions have similar patterns.");
  console.log("    Check if you're duplicating work or if they share a bug.\n");

  console.log("=== Done ===");
}

main().catch(console.error);
