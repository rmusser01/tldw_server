import React from "react"
import { useAnnounce } from "@/hooks/useAnnounce"
import { useTranslation } from "react-i18next"
import { ChevronDown, ChevronRight, Layers, X } from "lucide-react"

// Keep the request outside virtual rows, which can unmount just by scrolling.
export function useSummaryClearFeedback(
  scope: string,
  messageId: string | undefined,
  onClear?: () => void
) {
  const announce = useAnnounce()
  const { t } = useTranslation("playground")
  const pending = React.useRef<{ scope: string; messageId: string } | null>(null)

  React.useEffect(() => {
    const request = pending.current
    if (!request || (request.scope === scope && request.messageId === messageId)) return
    pending.current = null
    if (request.scope === scope && !messageId) {
      announce(t("playground:compaction.cleared", "Chat summary cleared."))
    }
  }, [announce, messageId, scope, t])

  if (!onClear || !messageId) return undefined
  return () => {
    pending.current = { scope, messageId }
    onClear()
  }
}

export interface CompactionBoundaryRuleProps {
  archivedCount: number
  summaryText: string
  auxiliaryModel?: string | null
  createdAt?: string | null
  onClear?: () => void
}

export const CompactionBoundaryRule: React.FC<CompactionBoundaryRuleProps> = ({
  archivedCount,
  summaryText,
  auxiliaryModel,
  createdAt,
  onClear
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [expanded, setExpanded] = React.useState(false)

  return (
    <div
      data-testid="compaction-boundary-rule"
      role="region"
      aria-live="off"
      aria-label={t(
        "playground:compaction.boundaryAria",
        "Chat summary"
      )}
      className="my-3 min-w-0 rounded-lg border border-border bg-surface2/60 px-3 py-2 text-caption text-text"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          data-testid="compaction-boundary-toggle"
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
          className="inline-flex min-h-8 min-w-0 max-w-full items-center gap-1.5 rounded-lg px-1 text-left font-medium text-text hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
          )}
          <Layers className="h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
          <span className="min-w-0 break-words">
            {t("playground:compaction.boundaryLabel", {
              count: archivedCount,
              defaultValue: archivedCount === 1
                ? "Summary of {{count}} earlier message"
                : "Summary of {{count}} earlier messages"
            })}
          </span>
        </button>

        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">
          {auxiliaryModel ? (
            <span className="min-w-0 max-w-full break-words rounded-lg border border-border bg-surface px-2 py-0.5 font-mono text-text-muted">
              {auxiliaryModel}
            </span>
          ) : null}
          {onClear ? (
            <button
              type="button"
              data-testid="compaction-boundary-clear"
              onClick={(event) => {
                const button = event.currentTarget
                if (button === button.ownerDocument.activeElement) {
                  button.closest<HTMLElement>('[role="log"]')?.focus({ preventScroll: true })
                }
                onClear()
              }}
              className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-border bg-surface px-2 py-0.5 font-medium text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <X className="h-3 w-3 shrink-0" aria-hidden="true" />
              {t("playground:compaction.clear", "Clear summary")}
            </button>
          ) : null}
        </div>
      </div>

      {expanded ? (
        <div className="mt-2 border-t border-border/70 pt-2">
          <p className="whitespace-pre-wrap break-words text-text-muted">
            {summaryText}
          </p>
          {createdAt ? (
            <p className="mt-1 break-words text-text-subtle">
              {t("playground:compaction.createdAt", {
                date: createdAt,
                defaultValue: "Created on {{date}}"
              })}
            </p>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
