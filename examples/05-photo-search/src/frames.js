/**
 * frames.js — Video frame extraction via <video> + Canvas
 *
 * Seeks to evenly-spaced timestamps (5% – 95% of duration) to avoid
 * black frames and credits. Returns ImageData objects ready for CLIP embedding.
 */

const FRAME_SIZE = 224  // CLIP ViT-B/32 expects 224×224

/**
 * How many frames to extract (logarithmic scale: min 5, max 30).
 * Short clips get fewer frames; long ones get proportionally more without
 * blowing up the index.
 */
export function targetFrameCount(durationSecs) {
  return Math.min(30, Math.max(5, Math.round(10 * Math.log10(durationSecs))))
}

/**
 * Format seconds as "M:SS" for display in the timestamp badge.
 */
export function formatTimestamp(secs) {
  const m = Math.floor(secs / 60)
  const s = Math.floor(secs % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

/**
 * Extract frames from a File object (video).
 *
 * @param {File} file
 * @param {(done: number, total: number) => void} [onProgress]
 * @returns {Promise<Array<{ timestamp: number, imageData: ImageData }>>}
 */
export async function extractFrames(file, onProgress) {
  const url = URL.createObjectURL(file)

  try {
    const video = await loadVideo(url)
    const duration = video.duration

    const count = targetFrameCount(duration)
    // Evenly spaced from 5% to 95%
    const timestamps = Array.from({ length: count }, (_, i) =>
      duration * (0.05 + (0.90 * i) / Math.max(count - 1, 1))
    )

    const canvas = document.createElement('canvas')
    canvas.width  = FRAME_SIZE
    canvas.height = FRAME_SIZE
    const ctx = canvas.getContext('2d')

    const frames = []
    for (let i = 0; i < timestamps.length; i++) {
      const ts = timestamps[i]
      const imageData = await seekAndCapture(video, ctx, canvas, ts)
      frames.push({ timestamp: ts, imageData })
      onProgress?.(i + 1, timestamps.length)
    }

    video.src = ''
    return frames
  } finally {
    URL.revokeObjectURL(url)
  }
}

/** Load a video element from a blob URL and wait for metadata. */
function loadVideo(url) {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video')
    video.muted = true
    video.preload = 'metadata'
    video.crossOrigin = 'anonymous'
    video.onloadedmetadata = () => resolve(video)
    video.onerror = () => reject(new Error('Failed to load video'))
    video.src = url
  })
}

/** Seek to a timestamp and capture a 224×224 frame as ImageData. */
function seekAndCapture(video, ctx, canvas, timestamp) {
  return new Promise((resolve) => {
    const onSeeked = () => {
      video.removeEventListener('seeked', onSeeked)
      ctx.drawImage(video, 0, 0, FRAME_SIZE, FRAME_SIZE)
      resolve(ctx.getImageData(0, 0, FRAME_SIZE, FRAME_SIZE))
    }
    video.addEventListener('seeked', onSeeked)
    video.currentTime = timestamp
  })
}
