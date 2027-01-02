import React from "react"
import { X } from "lucide-react"

import { clipPlainText } from "@/utils/plain-text-preview"
import type { SidepanelChatHandoffPageContext } from "@/services/sidepanel-chat-handoff"

export function SidepanelImportedContextBanner({
  context,
  onRemove,
  labels,
}: {
  context: SidepanelChatHandoffPageContext
  onRemove: () => void
  labels?: {
    defaultTitle?: string
    regionLabel?: string
    removeContext?: (title: string) => string
    snippetSummary?: (count: number) => string
    noSnippets?: string
  }
}) {
  const title =
    context.title || labels?.defaultTitle || "Imported sidepanel context"
  const snippetCount = context.snippets.length
  const snippetSummary =
    snippetCount > 0
      ? labels?.snippetSummary?.(snippetCount) ??
        `${snippetCount} snippet${snippetCount === 1 ? "" : "s"}`
      : labels?.noSnippets ?? "No snippets"
  const first = context.snippets[0]
  const selection = first?.text.trim()
  const preview = selection ? clipPlainText(selection, 120, first.truncated) : ""
  const removeLabel =
    labels?.removeContext?.(title) || `Remove imported context from ${title}`

  return (
    <section
      aria-label={labels?.regionLabel || "Imported sidepanel context"}
      className="mb-2 rounded-lg border border-border bg-surface2/70 px-3 py-2 text-caption text-text"
    >
      <div className="flex min-w-0 items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="line-clamp-2 break-words text-body font-medium">{title}</div>
          {context.url ? (
            <div className="truncate text-text-muted">{context.url}</div>
          ) : null}
          <div className="truncate text-text-muted">
            {preview ? `${snippetSummary} - ${preview}` : snippetSummary}
          </div>
        </div>
        <button
          type="button"
          onClick={onRemove}
          aria-label={removeLabel}
          className="inline-flex size-8 shrink-0 items-center justify-center rounded-lg text-text-subtle hover:bg-surface hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          <X className="h-4 w-4" aria-hidden="true" />
        </button>
      </div>
    </section>
  )
}
