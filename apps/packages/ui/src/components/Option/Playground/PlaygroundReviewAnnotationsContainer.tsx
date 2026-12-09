import React from "react"
import { db } from "@/db/dexie/schema"
import type { ChatReviewAnnotationRow } from "@/db/dexie/types"
import type { Message } from "@/store/option"
import {
  captureSelectionAnchor,
  reanchorSelection,
  type AnchorMatchStatus
} from "@/utils/canvas-anchor"
import {
  ReviewAnnotationDrawer,
  type ReviewAnnotationCreateInput
} from "./ReviewAnnotationDrawer"
import type { TranscriptSelectionPayload } from "./TranscriptSelectionPill"

export interface PlaygroundReviewAnnotationsContainerProps {
  open: boolean
  seed: TranscriptSelectionPayload | null
  conversationKey: string
  messages: Message[]
  onClose: () => void
}

export const PlaygroundReviewAnnotationsContainer: React.FC<
  PlaygroundReviewAnnotationsContainerProps
> = ({ open, seed, conversationKey, messages, onClose }) => {
  const [annotations, setAnnotations] = React.useState<ChatReviewAnnotationRow[]>(
    []
  )

  const targetKey = conversationKey || "active"

  React.useEffect(() => {
    if (!open) return
    let cancelled = false
    void Promise.resolve()
      .then(async () => {
        if (!db?.chatReviewAnnotations) return []
        return db.chatReviewAnnotations
          .where("targetKey")
          .equals(targetKey)
          .reverse()
          .sortBy("createdAt")
      })
      .then((rows) => {
        if (!cancelled) setAnnotations(rows)
      })
      .catch(() => {
        if (!cancelled) setAnnotations([])
      })
    return () => {
      cancelled = true
    }
  }, [open, targetKey])

  const resolveAnchorStatus = React.useCallback(
    (annotation: ChatReviewAnnotationRow): AnchorMatchStatus => {
      const targetMsg = annotation.messageId
        ? messages.find(
            (m) =>
              m.id === annotation.messageId ||
              (m.serverMessageId != null &&
                String(m.serverMessageId) === annotation.messageId)
          )
        : undefined
      const currentText = targetMsg?.message || ""
      if (!currentText) return "needs_review"
      return reanchorSelection(currentText, annotation).status
    },
    [messages]
  )

  const handleCreate = React.useCallback(
    async (input: ReviewAnnotationCreateInput) => {
      const targetMsg = input.messageId
        ? messages.find(
            (m) =>
              m.id === input.messageId ||
              (m.serverMessageId != null &&
                String(m.serverMessageId) === input.messageId)
          )
        : undefined
      const fullText = targetMsg?.message || input.surroundingText || input.quote
      const anchor = captureSelectionAnchor(fullText, input.quote)
      const now = Date.now()
      const row: ChatReviewAnnotationRow = {
        id: `ann-${now.toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
        targetKey,
        messageId: input.messageId,
        documentId: null,
        revisionId: null,
        quote: anchor.quote,
        prefix: anchor.prefix,
        suffix: anchor.suffix,
        startOffset: anchor.startOffset,
        endOffset: anchor.endOffset,
        sha256: anchor.sha256,
        comment: input.comment,
        status: "open",
        createdAt: now,
        updatedAt: now
      }
      setAnnotations((prev) => [row, ...prev])
      try {
        await db.chatReviewAnnotations?.put(row)
      } catch {
        // Ignore IndexedDB failures in restricted environments.
      }
    },
    [messages, targetKey]
  )

  const handleResolve = React.useCallback(async (id: string) => {
    const now = Date.now()
    setAnnotations((prev) =>
      prev.map((row) =>
        row.id === id ? { ...row, status: "resolved", updatedAt: now } : row
      )
    )
    try {
      await db.chatReviewAnnotations?.update(id, {
        status: "resolved",
        updatedAt: now
      })
    } catch {
      // Ignore IndexedDB failures.
    }
  }, [])

  const handleDelete = React.useCallback(async (id: string) => {
    setAnnotations((prev) => prev.filter((row) => row.id !== id))
    try {
      await db.chatReviewAnnotations?.delete(id)
    } catch {
      // Ignore IndexedDB failures.
    }
  }, [])

  return (
    <ReviewAnnotationDrawer
      open={open}
      seed={seed}
      annotations={annotations}
      resolveAnchorStatus={resolveAnchorStatus}
      onCreateAnnotation={handleCreate}
      onResolveAnnotation={handleResolve}
      onDeleteAnnotation={handleDelete}
      onClose={onClose}
    />
  )
}
