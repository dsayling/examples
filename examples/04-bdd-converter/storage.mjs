/**
 * storage.mjs — S3-compatible bucket wrapper
 *
 * Works with MinIO locally and GCS in production (GCS exposes an S3-compatible
 * XML API — enable it in the GCS console and create HMAC keys for the service
 * account; then set STORAGE_ENDPOINT=https://storage.googleapis.com).
 *
 * Environment variables:
 *   STORAGE_ENDPOINT    — http://minio:9000 locally, https://storage.googleapis.com in prod
 *   STORAGE_BUCKET      — bucket name (e.g. bdd-corpus)
 *   STORAGE_ACCESS_KEY  — MinIO root user / GCS HMAC access key
 *   STORAGE_SECRET_KEY  — MinIO root password / GCS HMAC secret
 *   STORAGE_REGION      — optional, defaults to "us-east-1" (MinIO ignores it)
 */

import {
  S3Client,
  GetObjectCommand,
  PutObjectCommand,
  HeadObjectCommand,
  ListObjectsV2Command,
} from '@aws-sdk/client-s3';
import { Readable } from 'node:stream';
import { buffer } from 'node:stream/consumers';

const {
  STORAGE_ENDPOINT = 'http://minio:9000',
  STORAGE_BUCKET   = 'bdd-corpus',
  STORAGE_ACCESS_KEY = 'minioadmin',
  STORAGE_SECRET_KEY = 'minioadmin',
  STORAGE_REGION   = 'us-east-1',
} = process.env;

const client = new S3Client({
  endpoint:        STORAGE_ENDPOINT,
  region:          STORAGE_REGION,
  credentials: {
    accessKeyId:     STORAGE_ACCESS_KEY,
    secretAccessKey: STORAGE_SECRET_KEY,
  },
  // Required for MinIO (path-style URLs). GCS S3 interop also supports this.
  forcePathStyle: true,
});

/**
 * Download an object and return its contents as a Buffer.
 * Returns null if the key does not exist.
 */
export async function download(key) {
  try {
    const res = await client.send(new GetObjectCommand({
      Bucket: STORAGE_BUCKET,
      Key:    key,
    }));
    return buffer(res.Body);
  } catch (err) {
    if (err.name === 'NoSuchKey' || err.$metadata?.httpStatusCode === 404) {
      return null;
    }
    throw err;
  }
}

/**
 * Upload a Buffer or string to the given key.
 */
export async function upload(key, body) {
  const data = typeof body === 'string' ? Buffer.from(body, 'utf8') : body;
  await client.send(new PutObjectCommand({
    Bucket: STORAGE_BUCKET,
    Key:    key,
    Body:   data,
  }));
}

/**
 * Append a JSON-serialisable value as a newline-delimited JSON record.
 *
 * S3/GCS have no native append, so this downloads, appends, and re-uploads.
 * Fine for a low-frequency feedback log. For high-throughput use cases,
 * buffer writes in memory and flush periodically instead.
 */
export async function append(key, record) {
  const existing = await download(key);
  const line     = JSON.stringify(record) + '\n';
  const combined = existing ? Buffer.concat([existing, Buffer.from(line)]) : Buffer.from(line);
  await upload(key, combined);
}

/**
 * List all objects under a prefix, returning key, size, and lastModified.
 * Results are sorted newest-first.
 */
export async function list(prefix) {
  const results = [];
  let token;
  do {
    const res = await client.send(new ListObjectsV2Command({
      Bucket: STORAGE_BUCKET, Prefix: prefix, ContinuationToken: token,
    }));
    for (const obj of res.Contents ?? []) {
      results.push({ key: obj.Key, size: obj.Size, lastModified: obj.LastModified });
    }
    token = res.IsTruncated ? res.NextContinuationToken : undefined;
  } while (token);
  return results.sort((a, b) => b.lastModified - a.lastModified);
}

/**
 * Return true if the key exists in the bucket.
 */
export async function exists(key) {
  try {
    await client.send(new HeadObjectCommand({ Bucket: STORAGE_BUCKET, Key: key }));
    return true;
  } catch {
    return false;
  }
}
