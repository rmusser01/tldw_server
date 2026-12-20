import React from "react"
import { useAnnounce } from "@/hooks/useAnnounce"
import { useTranslation } from "react-i18next"
import { Layers, X } from "lucide-react"
import { wrapTabAtDialogEdges } from "@/components/Common/dialog-tab-wrap"
import { toChatTurnPreview } from "@/utils/plain-text-preview"

export interface CompactionCandidateMessage {
  id?: string
  isBot?: boolean
  role?: string
  message?: string
}

export interface CompactionApplyPayload {
  boundaryMessageId: string
  archivedCount: number
  summaryText: string
  auxiliaryModel: string | null
  createdAt: string
}

export interface CompactionPreviewModalProps {
  open: boolean
  messages: CompactionCandidateMessage[]
  availableModels?: string[]
  defaultAuxiliaryModel?: string | null
  initialSummary?: string
  onApply: (payload: CompactionApplyPayload) => void
  onClose: () => void
}

const estimateTokens = (text: string): number =>
  Math.max(1, Math.ceil(text.trim().length / 4))

const buildDraftSummary = (messages: CompactionCandidateMessage[]): string => {
  const lines: string[] = []
  for (const msg of messages) {
    const role = msg.role || (msg.isBot ? "Assistant" : "User")
    const snippet = toChatTurnPreview(
      String(msg.message || ""), msg.isBot ? "assistant" : role.toLowerCase(), 140
    )
    if (snippet) lines.push(`- ${role}: ${snippet}`)
    if (lines.length === 8) break
  }
  return lines.join("\n")
}

export const CompactionPreviewModal: React.FC<CompactionPreviewModalProps> = ({
  open,
  messages,
  availableModels = [],
  defaultAuxiliaryModel = null,
  initialSummary,
  onApply,
  onClose
}) => {
  const announce = useAnnounce()
  const { t } = useTranslation(["playground", "common"])
  const defaultKeepRecent = Math.min(2, Math.max(1, Math.floor(messages.length / 2)))
  const [keepRecentCount, setKeepRecentCount] = React.useState(defaultKeepRecent)
  const [auxiliaryModel, setAuxiliaryModel] = React.useState<string>(
    defaultAuxiliaryModel || ""
  )

  const compactableCount = Math.max(1, messages.length - keepRecentCount)
  const compactedMessages = React.useMemo(
    () => messages.slice(0, compactableCount),
    [compactableCount, messages]
  )
  const boundaryMessage = compactedMessages[compactedMessages.length - 1]

  const draft = React.useMemo(() => {
    if (!open) return ""
    return initialSummary?.trim() ? initialSummary : buildDraftSummary(compactedMessages)
  }, [compactedMessages, initialSummary, open])
  const [summaryText, setSummaryText] = React.useState(draft)

  React.useEffect(() => {
    setSummaryText(draft)
  }, [draft, open, boundaryMessage?.id])

  const dialogRef = React.useRef<HTMLDialogElement>(null)
  const closeRef = React.useRef<HTMLButtonElement>(null)
  const openerRef = React.useRef<HTMLElement | null>(null)
  React.useLayoutEffect(() => {
    if (!open) {
      // React can remove the dialog before native close restores focus.
      const opener = openerRef.current
      openerRef.current = null
      if (document.activeElement === document.body && opener) {
        const target = opener.isConnected ? opener : document.getElementById("main-content")
        target?.focus()
      }
      return
    }
    const dialog = dialogRef.current
    if (!dialog) return
    const active = document.activeElement
    if (active instanceof HTMLElement && active !== document.body && !dialog.contains(active)) {
      openerRef.current = active
    }
    if (dialog.showModal) dialog.showModal()
    else dialog.open = true
    closeRef.current?.focus()
    return () => dialog.close?.()
  }, [open])

  if (!open) return null

  const compactedTokens = compactedMessages.reduce(
    (sum, msg) => sum + estimateTokens(String(msg.message || "")),
    0
  )
  const summaryTokens = estimateTokens(summaryText || " ")
  const tokenEstimate = (count: number) =>
    t("playground:compaction.tokenEstimate", {
      count,
      defaultValue: count === 1 ? "~{{count}} token" : "~{{count}} tokens"
    })
  const canApply =
    Boolean(boundaryMessage?.id) && summaryText.trim().length > 0

  return (
    <dialog
      ref={dialogRef}
      data-testid="compaction-preview-modal"
      aria-modal="true"
      onKeyDown={(event) => {
        // Keep Chat shortcuts out of the dialog without cancelling native Escape.
        event.stopPropagation()
        wrapTabAtDialogEdges(event)
      }}
      onCancel={(event) => {
        event.preventDefault()
        onClose()
      }}
      aria-label={t(
        "playground:compaction.modalTitle",
        "Summarize earlier messages"
      )}
      className="fixed inset-0 z-50 m-0 h-full max-h-none w-full max-w-none items-center justify-center border-0 bg-bg/70 p-4 text-caption backdrop-blur-xs open:flex backdrop:bg-transparent"
    >
      <div className="max-h-full w-full max-w-lg overflow-y-auto rounded-xl border border-border bg-surface text-text shadow-xl">
        <div className="flex items-center justify-between gap-3 border-b border-border px-4 py-3">
          <div className="flex min-w-0 items-center gap-2">
            <Layers className="h-4 w-4 shrink-0 text-text-muted" aria-hidden="true" />
            <h2 className="min-w-0 break-words text-body font-semibold text-text">
              {t(
                "playground:compaction.modalTitle",
                "Summarize earlier messages"
              )}
            </h2>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label={t("common:close", "Close")}
            className="inline-flex min-h-8 min-w-8 items-center justify-center rounded-lg text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        <div className="space-y-3 px-4 py-3">
          <p className="rounded-md border border-border bg-surface2/50 px-3 py-2 text-text-muted">
            {t(
              "playground:compaction.nonDestructiveHint",
              "Review the summary before applying it. Your original messages stay in this chat."
            )}
          </p>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <label className="flex min-w-0 flex-col gap-1">
              <span className="font-medium text-text">
                {t("playground:compaction.keepRecentLabel", "Recent messages to leave out")}
              </span>
              <input
                type="number"
                min={1}
                max={Math.max(1, messages.length - 1)}
                value={keepRecentCount}
                onChange={(event) => {
                  const parsed = Number.parseInt(event.target.value, 10)
                  if (Number.isFinite(parsed)) {
                    setKeepRecentCount(
                      Math.max(1, Math.min(Math.max(1, messages.length - 1), parsed))
                    )
                  }
                }}
                className="min-h-8 rounded-lg border border-border bg-surface2 px-2.5 py-1.5 text-caption text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              />
            </label>

            <label className="flex min-w-0 flex-col gap-1">
              <span className="font-medium text-text">
                {t("playground:compaction.auxiliaryModelLabel", "Summary model")}
              </span>
              <select
                data-testid="compaction-auxiliary-model-select"
                value={auxiliaryModel}
                onChange={(event) => setAuxiliaryModel(event.target.value)}
                className="min-h-8 w-full rounded-lg border border-border bg-surface2 py-1.5 pl-2.5 pr-8 text-caption text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <option value="">
                  {t("playground:compaction.useActiveModel", "Active chat model")}
                </option>
                {availableModels.map((model) => (
                  <option key={model} value={model}>
                    {model}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/70 bg-surface2/30 px-3 py-2 tabular-nums text-text-muted">
            <span>
              {t("playground:compaction.scopeSummary", {
                count: compactedMessages.length,
                estimate: tokenEstimate(compactedTokens),
                defaultValue: compactedMessages.length === 1
                  ? "{{count}} earlier message · {{estimate}}"
                  : "{{count}} earlier messages · {{estimate}}"
              })}
            </span>
            <span>
              {t("playground:compaction.summarySize", {
                estimate: tokenEstimate(summaryTokens),
                defaultValue: "Summary · {{estimate}}"
              })}
            </span>
          </div>

          <label className="flex flex-col gap-1">
            <span className="font-medium text-text">
              {t("playground:compaction.summaryLabel", "Summary")}
            </span>
            <textarea
              data-testid="compaction-summary-input"
              rows={5}
              value={summaryText}
              onChange={(event) => setSummaryText(event.target.value)}
              className="w-full rounded-lg border border-border bg-surface2 p-2.5 text-caption text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-2 border-t border-border px-4 py-3">
          <button
            type="button"
            onClick={onClose}
            className="inline-flex min-h-8 items-center rounded-lg border border-border bg-surface px-3 font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {t("common:cancel", "Cancel")}
          </button>
          <button
            type="button"
            data-testid="compaction-apply-button"
            disabled={!canApply}
            onClick={() => {
              if (!boundaryMessage?.id) return
              onApply({
                boundaryMessageId: boundaryMessage.id,
                archivedCount: compactedMessages.length,
                summaryText: summaryText.trim(),
                auxiliaryModel: auxiliaryModel.trim() || null,
                createdAt: new Date().toISOString()
              })
              announce(t("playground:compaction.applied", "Summary applied to this chat."))
            }}
            className="inline-flex min-h-8 items-center rounded-lg bg-primary px-3 font-medium text-primary-foreground hover:bg-primaryStrong disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {t("playground:compaction.apply", "Apply summary")}
          </button>
        </div>
      </div>
    </dialog>
  )
}
