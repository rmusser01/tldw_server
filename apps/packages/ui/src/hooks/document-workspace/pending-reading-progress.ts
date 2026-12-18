import type { TldwApiClient } from "@/services/tldw/TldwApiClient"
import { tldwClient } from "@/services/tldw"
import type { QuickIngestOperation } from "@/services/tldw/quick-ingest-authority"

export type ReadingPosition = Parameters<TldwApiClient["updateReadingProgress"]>[1]
type SavedPosition = Awaited<ReturnType<TldwApiClient["updateReadingProgress"]>>

// The verified authority key distinguishes server, user, organization, and single-user credential scope.
const storageKey = (owner: QuickIngestOperation, mediaId: number) =>
  `tldw:document-workspace:pending-progress:${owner.authorityKey}:${mediaId}`

export function readPendingPosition(
  owner: QuickIngestOperation,
  mediaId: number
): ReadingPosition | null {
  try {
    const raw = localStorage.getItem(storageKey(owner, mediaId))
    if (!raw) return null
    const entry = JSON.parse(raw)
    const value = entry?.progress
    if (
      entry?.mediaId !== mediaId ||
      !Number.isInteger(value?.current_page) ||
      value.current_page < 1 ||
      !Number.isInteger(value.total_pages) ||
      value.total_pages < 1 ||
      !Number.isInteger(value.zoom_level) ||
      value.zoom_level < 25 ||
      value.zoom_level > 400 ||
      !["single", "continuous", "thumbnails"].includes(value.view_mode) ||
      (value.cfi !== undefined && typeof value.cfi !== "string") ||
      (value.percentage !== undefined &&
        (!Number.isFinite(value.percentage) || value.percentage < 0 || value.percentage > 100))
    )
      return null
    return value
  } catch {
    return null
  }
}

export function persistPendingPosition(
  owner: QuickIngestOperation,
  mediaId: number,
  progress: ReadingPosition
) {
  try {
    localStorage.setItem(storageKey(owner, mediaId), JSON.stringify({ mediaId, progress }))
    return true
  } catch {
    // The normal authenticated write still runs when browser storage is unavailable.
    return false
  }
}

function acknowledgePosition(
  owner: QuickIngestOperation,
  mediaId: number,
  progress: ReadingPosition,
  saved: SavedPosition
) {
  if (
    saved?.media_id !== mediaId ||
    saved.current_page !== progress.current_page ||
    saved.total_pages !== progress.total_pages ||
    saved.zoom_level !== (progress.zoom_level ?? 100) ||
    saved.view_mode !== (progress.view_mode ?? "single") ||
    (saved.cfi ?? null) !== (progress.cfi ?? null) ||
    (progress.percentage !== undefined &&
      (!Number.isFinite(saved.percent_complete) ||
        Math.abs(saved.percent_complete - progress.percentage) > 0.051))
  ) {
    throw new Error("Reading position save acknowledgement was incomplete")
  }
  // A delayed result must not remove a newer position queued in this or another tab.
  try {
    const key = storageKey(owner, mediaId)
    if (localStorage.getItem(key) === JSON.stringify({ mediaId, progress }))
      localStorage.removeItem(key)
  } catch {
    // Retaining an acknowledged PUT is safe to replay on the next open.
  }
}

// Both cold recovery and normal saves write to the same server row.
const writes = new Map<string, { snapshot: string; result: Promise<SavedPosition> }>()

export async function savePosition(
  owner: QuickIngestOperation,
  mediaId: number,
  progress: ReadingPosition
): Promise<SavedPosition> {
  owner.assertCurrent()
  const key = JSON.stringify([owner.authorityKey, owner.authorityRevision, mediaId])
  const previous = writes.get(key)
  const snapshot = JSON.stringify(progress)
  if (previous?.snapshot === snapshot) return previous.result
  const send = async () => {
    owner.assertCurrent()
    const saved = await tldwClient.updateReadingProgress(mediaId, progress, owner)
    owner.assertCurrent()
    acknowledgePosition(owner, mediaId, progress, saved)
    return saved
  }
  const result = previous ? previous.result.then(send, send) : send()
  writes.set(key, { snapshot, result })
  try {
    return await result
  } finally {
    if (writes.get(key)?.result === result) writes.delete(key)
  }
}
