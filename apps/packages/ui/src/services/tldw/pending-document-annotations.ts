export const PENDING_ANNOTATIONS_STORAGE_PREFIX =
  "tldw:document-workspace:pending-annotations:"

export const pendingAnnotationsStorageKey = (
  scopeKey: string,
  mediaId: number
): string => `${PENDING_ANNOTATIONS_STORAGE_PREFIX}${scopeKey}:${mediaId}`

/**
 * Remove all locally persisted pending Document Workspace annotations on logout
 * so offline drafts do not outlive the signed-in session.
 */
export const clearPersistedPendingAnnotations = (): void => {
  if (typeof localStorage === "undefined") return
  try {
    const keysToRemove: string[] = []
    for (let i = 0; i < localStorage.length; i += 1) {
      const key = localStorage.key(i)
      if (key && key.startsWith(PENDING_ANNOTATIONS_STORAGE_PREFIX)) {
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
