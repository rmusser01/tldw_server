import { toBase64 } from "@/libs/to-base64"
import { bgRequest } from "@/services/background-proxy"
import type { AllowedPath } from "@/services/tldw/openapi-guard"

/**
 * Note attachments are served from an authenticated endpoint, so a plain
 * `<img src>` (which sends no API key / bearer token) cannot load them. These
 * helpers fetch the bytes through `bgRequest` and hand out cached blob URLs.
 */

export const NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS = 30_000

const NOTE_ATTACHMENT_PATH =
  /^\/api\/v1\/notes\/([^/?#]+)\/attachments\/([^/?#]+)(\?dataset_id=[^&#]*)?$/

const isSafeSegment = (segment: string): boolean => {
  let decoded: string
  try {
    decoded = decodeURIComponent(segment)
  } catch {
    return false
  }
  return decoded !== "." && decoded !== ".." && !/[/\\]/.test(decoded)
}

/**
 * Returns `src` unchanged when it is a same-server note attachment path, else
 * null. Strict on purpose: markdown reaches the renderer from imports, sync and
 * LLM output, and a match turns into an authenticated request.
 */
export const parseNoteAttachmentPath = (src: string): string | null => {
  const match = NOTE_ATTACHMENT_PATH.exec(String(src || ""))
  if (!match) return null
  return isSafeSegment(match[1]) && isSafeSegment(match[2]) ? match[0] : null
}

type CacheEntry = {
  refCount: number
  objectUrl?: string
  promise?: Promise<string>
  revokeTimer?: ReturnType<typeof setTimeout>
  failed?: boolean
}

const cache = new Map<string, CacheEntry>()

const dropEntry = (path: string, entry: CacheEntry) => {
  if (entry.revokeTimer) clearTimeout(entry.revokeTimer)
  if (entry.objectUrl) URL.revokeObjectURL(entry.objectUrl)
  if (cache.get(path) === entry) cache.delete(path)
}

export async function acquireNoteAttachmentObjectUrl(path: string): Promise<string> {
  if (parseNoteAttachmentPath(path) !== path) {
    throw new Error("Not a note attachment path")
  }
  const existing = cache.get(path)
  if (existing) {
    existing.refCount += 1
    if (existing.revokeTimer) {
      clearTimeout(existing.revokeTimer)
      existing.revokeTimer = undefined
    }
    if (existing.objectUrl) return existing.objectUrl
    if (existing.promise) return await existing.promise
  }

  const entry: CacheEntry = { refCount: 1 }
  cache.set(path, entry)
  entry.promise = bgRequest<{
    ok: boolean
    status: number
    data?: ArrayBuffer
    error?: string
    headers?: Record<string, string>
  }>({
    path: path as AllowedPath,
    method: "GET",
    responseType: "arrayBuffer",
    returnResponse: true
  })
    .then(async (response) => {
      if (!response?.ok) {
        throw new Error(response?.error || `Attachment fetch failed: ${response?.status ?? "unknown"}`)
      }
      const type = new Headers(response.headers || {}).get("content-type") || "application/octet-stream"
      const bytes = response.data ?? new Uint8Array()
      // An SVG opened from a blob: URL ("Open image in new tab") runs as a page
      // of this app's origin; a data: URL gets an opaque origin instead.
      const objectUrl = type.split(";")[0].trim().toLowerCase() === "image/svg+xml"
        ? await toBase64(new File([bytes], "attachment.svg", { type: "image/svg+xml" }))
        : URL.createObjectURL(new Blob([bytes], { type }))
      if (cache.get(path) !== entry) {
        // Cache was cleared while loading; don't leak the URL into a dead entry.
        URL.revokeObjectURL(objectUrl)
        return objectUrl
      }
      entry.objectUrl = objectUrl
      entry.promise = undefined
      if (entry.refCount <= 0) {
        entry.revokeTimer = setTimeout(() => dropEntry(path, entry), NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS)
      }
      return objectUrl
    })
    .catch((error) => {
      // Kept like a loaded image, so the remounts the preview does on every
      // keystroke get this failure instead of refetching it.
      if (cache.get(path) === entry) {
        entry.failed = true
        if (entry.refCount <= 0) {
          entry.revokeTimer = setTimeout(() => dropEntry(path, entry), NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS)
        }
      }
      throw error
    })
  return await entry.promise
}

/**
 * Revokes after a grace period rather than immediately: the notes preview
 * re-renders on every keystroke and react-markdown remounts images when their
 * siblings shift, so an immediate revoke would refetch on each remount.
 */
export function releaseNoteAttachmentObjectUrl(path: string): void {
  const entry = cache.get(path)
  if (!entry) return
  entry.refCount -= 1
  if (entry.refCount > 0 || (!entry.objectUrl && !entry.failed)) return
  if (entry.revokeTimer) clearTimeout(entry.revokeTimer)
  entry.revokeTimer = setTimeout(() => dropEntry(path, entry), NOTE_ATTACHMENT_URL_REVOKE_DELAY_MS)
}

export function clearNoteAttachmentObjectUrlCache(): void {
  cache.forEach((entry, path) => dropEntry(path, entry))
  cache.clear()
}
