export interface SetComposerMessageEventDetail {
  message?: string
  append?: boolean
  focus?: boolean
  images?: string[]
  documents?: unknown[]
}

export interface ComposerDraftEventTargets {
  getCurrentMessage: () => string
  setMessage: (value: string) => void
  setImage: (value: string) => void
  setImages?: (images: string[]) => void
  clearSelectedDocuments: () => void
  addDocument: (doc: any) => void
  focusComposer: () => void
}

/**
 * Applies a `tldw:set-composer-message` CustomEvent payload to the active
 * Playground composer (used by Empty starter prompts, Rewind to here, and
 * Transcript Selection Quote).
 */
export const applySetComposerMessageEvent = (
  detail: SetComposerMessageEventDetail | null | undefined,
  targets: ComposerDraftEventTargets
): void => {
  if (!detail) return
  if (typeof detail.message === "string") {
    if (detail.append) {
      const current = String(targets.getCurrentMessage() || "")
      const nextValue =
        current.trim().length > 0
          ? `${current.replace(/\s+$/, "")}\n\n${detail.message}`
          : detail.message
      targets.setMessage(nextValue)
    } else if (
      detail.message.length > 0 ||
      Array.isArray(detail.images) ||
      Array.isArray(detail.documents)
    ) {
      targets.setMessage(detail.message)
    }
  }
  if (Array.isArray(detail.images)) {
    const validImages = detail.images.filter(
      (img): img is string => typeof img === "string" && img.trim().length > 0
    )
    if (targets.setImages) {
      targets.setImages(validImages)
    }
    targets.setImage(validImages[0] ?? "")
  }
  if (Array.isArray(detail.documents) && detail.documents.length > 0) {
    targets.clearSelectedDocuments()
    for (const doc of detail.documents) {
      if (doc && typeof doc === "object") {
        targets.addDocument(doc)
      }
    }
  }
  if (detail.focus && typeof document !== "undefined" && document.visibilityState === "visible") {
    targets.focusComposer()
  }
}
