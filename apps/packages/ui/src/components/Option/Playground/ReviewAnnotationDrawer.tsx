import React from "react"
import { useTranslation } from "react-i18next"
import { CheckCircle2, MessageSquarePlus, Trash2, X } from "lucide-react"
import type { ChatReviewAnnotationRow } from "@/db/dexie/types"
import type { AnchorMatchStatus } from "@/utils/canvas-anchor"
import type { TranscriptSelectionPayload } from "./TranscriptSelectionPill"

export interface ReviewAnnotationCreateInput {
  quote: string
  surroundingText: string
  messageId: string | null
  comment: string
}

export interface ReviewAnnotationDrawerProps {
  open: boolean
  seed: TranscriptSelectionPayload | null
  annotations: ChatReviewAnnotationRow[]
  resolveAnchorStatus: (annotation: ChatReviewAnnotationRow) => AnchorMatchStatus
  onCreateAnnotation: (input: ReviewAnnotationCreateInput) => void | Promise<void>
  onResolveAnnotation: (id: string) => void | Promise<void>
  onDeleteAnnotation: (id: string) => void | Promise<void>
  onClose: () => void
}

const statusChipClass = (status: AnchorMatchStatus): string => {
  if (status === "attached") {
    return "border-success/40 bg-success/10 text-success"
  }
  if (status === "reattached") {
    return "border-primary/40 bg-primary/10 text-primaryStrong"
  }
  return "border-warn/40 bg-warn/10 text-warn"
}

const statusChipLabel = (status: AnchorMatchStatus): string => {
  if (status === "attached") return "Attached"
  if (status === "reattached") return "Re-anchored"
  return "Needs review"
}

export const ReviewAnnotationDrawer: React.FC<ReviewAnnotationDrawerProps> = ({
  open,
  seed,
  annotations,
  resolveAnchorStatus,
  onCreateAnnotation,
  onResolveAnnotation,
  onDeleteAnnotation,
  onClose
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [comment, setComment] = React.useState("")

  React.useEffect(() => {
    if (seed) {
      setComment("")
    }
  }, [seed])

  React.useEffect(() => {
    if (!open) return
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        onClose()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [onClose, open])

  if (!open) return null

  const handleSave = () => {
    if (!seed || !comment.trim()) return
    void onCreateAnnotation({
      quote: seed.excerpt,
      surroundingText: seed.surroundingText,
      messageId: seed.messageId,
      comment: comment.trim()
    })
    setComment("")
  }

  return (
    <aside
      data-testid="review-annotation-drawer"
      role="dialog"
      aria-modal="true"
      aria-label={t(
        "playground:annotations.drawerTitle",
        "Revision-anchored annotations"
      )}
      className="fixed inset-y-0 right-0 z-50 flex w-full max-w-md flex-col border-l border-border bg-surface text-text shadow-xl"
    >
      <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-3">
        <div className="flex items-center gap-2">
          <MessageSquarePlus className="h-4 w-4 text-text-muted" aria-hidden="true" />
          <div>
            <h2 className="text-sm font-semibold text-text">
              {t("playground:annotations.drawerTitle", "Review annotations")}
            </h2>
            <p className="text-[11px] text-text-muted">
              {t(
                "playground:annotations.localNotice",
                "On this device · Anchored to source text"
              )}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label={t("common:close", "Close")}
          className="inline-flex min-h-8 min-w-8 items-center justify-center rounded-md text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>

      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-4 py-3 text-xs">
        {seed ? (
          <section className="space-y-2 rounded-lg border border-border bg-surface2/50 p-3">
            <div className="text-[11px] font-medium text-text-muted">
              {t("playground:annotations.selectedQuote", "Selected passage")}
            </div>
            <blockquote className="border-l-2 border-primary/50 pl-2.5 italic text-text">
              “{seed.excerpt}”
            </blockquote>
            <textarea
              data-testid="annotation-comment-input"
              rows={3}
              value={comment}
              onChange={(event) => setComment(event.target.value)}
              placeholder={t(
                "playground:annotations.commentPlaceholder",
                "Add a review note anchored to this passage…"
              )}
              className="w-full rounded-md border border-border bg-surface p-2 text-xs text-text placeholder:text-text-subtle focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            />
            <div className="flex justify-end">
              <button
                type="button"
                data-testid="annotation-save-button"
                disabled={!comment.trim()}
                onClick={handleSave}
                className="inline-flex min-h-8 items-center rounded-md bg-primary px-3 text-xs font-medium text-primary-foreground hover:bg-primaryStrong disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {t("playground:annotations.save", "Save annotation")}
              </button>
            </div>
          </section>
        ) : null}

        <section className="space-y-2">
          <div className="flex items-center justify-between text-[11px] font-medium text-text-muted">
            <span>
              {t("playground:annotations.savedList", "Saved annotations")}
            </span>
            <span className="tabular-nums">{annotations.length}</span>
          </div>

          {annotations.length === 0 ? (
            <p className="rounded-md border border-dashed border-border bg-surface2/30 p-3 text-text-muted">
              {t(
                "playground:annotations.empty",
                "Select any passage in the transcript and choose Annotate to attach a review note."
              )}
            </p>
          ) : (
            <ul className="space-y-2">
              {annotations.map((annotation) => {
                const anchorStatus = resolveAnchorStatus(annotation)
                return (
                  <li
                    key={annotation.id}
                    data-testid={`review-annotation-item-${annotation.id}`}
                    className="rounded-lg border border-border bg-surface2/40 p-2.5"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${statusChipClass(
                          anchorStatus
                        )}`}
                      >
                        {statusChipLabel(anchorStatus)}
                      </span>
                      <div className="flex items-center gap-1">
                        {annotation.status !== "resolved" ? (
                          <button
                            type="button"
                            onClick={() => void onResolveAnnotation(annotation.id)}
                            aria-label={t(
                              "playground:annotations.resolve",
                              "Mark resolved"
                            )}
                            className="inline-flex min-h-7 items-center gap-1 rounded border border-border bg-surface px-2 text-[10px] font-medium text-text-muted hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                          >
                            <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                            {t("playground:annotations.resolveShort", "Resolve")}
                          </button>
                        ) : (
                          <span className="text-[10px] text-text-subtle">
                            {t("playground:annotations.resolved", "Resolved")}
                          </span>
                        )}
                        <button
                          type="button"
                          onClick={() => void onDeleteAnnotation(annotation.id)}
                          aria-label={t("common:delete", "Delete")}
                          className="inline-flex min-h-7 min-w-7 items-center justify-center rounded text-text-muted hover:bg-surface hover:text-danger focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                        >
                          <Trash2 className="h-3 w-3" aria-hidden="true" />
                        </button>
                      </div>
                    </div>
                    <blockquote className="mt-1.5 line-clamp-2 border-l-2 border-border pl-2 text-[11px] text-text-muted">
                      “{annotation.quote}”
                    </blockquote>
                    <p className="mt-1.5 whitespace-pre-wrap break-words text-xs text-text">
                      {annotation.comment}
                    </p>
                  </li>
                )
              })}
            </ul>
          )}
        </section>
      </div>
    </aside>
  )
}
