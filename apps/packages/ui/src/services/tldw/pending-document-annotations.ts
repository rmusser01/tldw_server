import { deriveServerFingerprint } from "@/utils/media-navigation-scope"

export const PENDING_ANNOTATIONS_STORAGE_PREFIX =
  "tldw:document-workspace:pending-annotations:"

export const pendingAnnotationsStorageKey = (
  scopeKey: string,
  mediaId: number
): string => `${PENDING_ANNOTATIONS_STORAGE_PREFIX}${scopeKey}:${mediaId}`

/** Avoid a principal lookup at logout when this server has no pending drafts. */
export function hasPendingAnnotations(serverUrl: string): boolean {
  if (!serverUrl?.trim()) return false
  const prefix = PENDING_ANNOTATIONS_STORAGE_PREFIX + deriveServerFingerprint(serverUrl) + ":"
  try {
    for (let i = 0; i < localStorage.length; i += 1) {
      if (localStorage.key(i)?.startsWith(prefix)) return true
    }
  } catch {
    // Unavailable storage must not block sign-out.
  }
  return false
}

/** Only retire document keys owned by the verified departing account. */
export const clearPersistedPendingAnnotations = (scopeKey: string | null): void => {
  if (!scopeKey) return
  const prefix = PENDING_ANNOTATIONS_STORAGE_PREFIX + scopeKey + ":"
  try {
    const keysToRemove: string[] = []
    for (let i = 0; i < localStorage.length; i += 1) {
      const key = localStorage.key(i)
      if (key?.startsWith(prefix) && /^[0-9]+$/.test(key.slice(prefix.length))) {
        keysToRemove.push(key)
      }
    }
    for (const key of keysToRemove) {
      localStorage.removeItem(key)
    }
  } catch (error) {
    console.warn("Clearing persisted pending annotations failed:", error)
  }
}
