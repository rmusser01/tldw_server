import React from "react"
import { useTranslation } from "react-i18next"

import type {
  cancelChatMacroRun,
  ChatMacroBranchSummary,
  ChatMacroRunDetailResponse
} from "@/services/chat-macros"
import { describeMacroFailure, describeMacroRequestError } from "@/utils/server-error-message"

export interface ChatMacroStatusMetadata {
  run_id: string
  name?: string | null
  command?: string | null
  status: string
  detail_url?: string | null
  output_profile?: string | null
  branch_count?: number | null
}

export interface MacroStatusCardProps {
  metadata: ChatMacroStatusMetadata
  runDetail?: ChatMacroRunDetailResponse | null
  onCancel?: typeof cancelChatMacroRun
  onOpenDetail?: (runId: string) => void
  className?: string
  turnPosition?: string
}

const CANCELLABLE_STATUSES = new Set(["pending", "queued", "running", "processing"])

const CANCEL_OUTCOMES = new Set(["cancel_requested", "cancelled", "completed", "failed"])

export function macroStatusLabel(status: string, t: (key: string, fallback: string) => string) {
  if (status === "cancel_requested") return t("requestError.macroCancelRequested", "Cancellation requested")
  if (status === "cancelled") return t("requestError.macroCancelled", "Cancelled")
  return status
}

const branchLabel = (branch: ChatMacroBranchSummary): string =>
  branch.label || branch.output_name || branch.step_id || branch.branch_id

const formatBranchCount = (count: number): string =>
  count === 1 ? "1 branch" : `${count} branches`

export const MacroStatusCard = ({
  metadata,
  runDetail,
  onCancel,
  onOpenDetail,
  turnPosition,
  className
}: MacroStatusCardProps) => {
  const positionId = React.useId()
  const run = runDetail?.run
  const command = metadata.command || metadata.name || run?.macro_command || run?.macro_name || "macro"
  const { t } = useTranslation("common")
  const detailsRef = React.useRef<HTMLButtonElement>(null)
  const [pending, setPending] = React.useState(false)
  const [error, setError] = React.useState<string | null>(null)
  const [confirmedStatus, setConfirmedStatus] = React.useState<string | null>(null)
  const reportedStatus = run?.status || metadata.status
  const status = confirmedStatus && CANCELLABLE_STATUSES.has(reportedStatus) ? confirmedStatus : reportedStatus
  const statusLabel = macroStatusLabel(status, t)
  const runError = run ? describeMacroFailure("run", run, t) : null
  const cancel = async (event: React.MouseEvent<HTMLButtonElement>) => {
    if (pending || !onCancel) return
    const trigger = event.currentTarget
    setPending(true)
    setError(null)
    try {
      const response = await onCancel(metadata.run_id)
      if (!response.ok || response.data?.run_id !== metadata.run_id || !CANCEL_OUTCOMES.has(response.data.status)) {
        setError(describeMacroRequestError("cancel", response, t))
        return
      }
      const next = response.data.status
      if (trigger === trigger.ownerDocument.activeElement) {
        detailsRef.current?.focus()
      }
      setConfirmedStatus(next)
    } catch (cause) {
      setError(describeMacroRequestError("cancel", cause, t))
    } finally {
      setPending(false)
    }
  }
  const label = `/${command} macro run ${statusLabel}`
  const outputProfile = run?.output_profile || metadata.output_profile || "default"
  const branches = runDetail?.branches ?? []
  const branchCount =
    branches.length > 0
      ? branches.length
      : typeof metadata.branch_count === "number"
        ? metadata.branch_count
        : null
  const canCancel = Boolean(onCancel && CANCELLABLE_STATUSES.has(status))
  const canOpenDetail = Boolean(onOpenDetail)

  return (
    <article
      className={[
        "rounded-md border border-border bg-surface px-3 py-3 text-sm text-text shadow-sm",
        className
      ]
        .filter(Boolean)
        .join(" ")}
      aria-label={label}
      aria-describedby={turnPosition ? positionId : undefined}
      tabIndex={turnPosition ? -1 : undefined}
    >
      {turnPosition && (
        <>
          <h3 className="sr-only">{label}</h3>
          <span id={positionId} className="sr-only">{turnPosition}</span>
        </>
      )}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold">/{command}</span>
            <span role="status" className="rounded-sm border border-border bg-bg px-2 py-0.5 text-xs font-medium text-text-muted">
              {pending && canCancel ? t("requestError.macroCancelling", "Requesting cancellation…") : statusLabel}
            </span>
          </div>
          <p className="mt-1 break-all text-xs text-text-muted">
            Run {metadata.run_id}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {canOpenDetail ? (
            <button
              type="button"
              className="inline-flex min-h-[32px] items-center rounded-lg border border-border px-3 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              ref={detailsRef}
              onClick={() => onOpenDetail?.(metadata.run_id)}
              aria-label="View macro run detail"
            >
              Details
            </button>
          ) : null}
          {canCancel ? (
            <button
              type="button"
              className="inline-flex min-h-[32px] items-center rounded-lg border border-danger/50 px-3 py-1.5 text-xs font-medium text-danger transition-colors hover:bg-danger/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              aria-disabled={pending}
              onClick={cancel}
              aria-label="Cancel macro run"
            >
              Cancel
            </button>
          ) : null}
        </div>
      </div>

      {error && canCancel && <p role="alert" className="mt-2 text-sm text-danger">{error}</p>}
      {runError && <p className="mt-2 text-sm text-danger">{runError}</p>}
      <dl className="mt-3 grid gap-2 text-xs text-text-muted sm:grid-cols-2">
        {branchCount !== null ? (
          <div>
            <dt className="font-medium text-text-muted">Branches</dt>
            <dd className="text-text">{formatBranchCount(branchCount)}</dd>
          </div>
        ) : null}
        <div>
          <dt className="font-medium text-text-muted">Output profile</dt>
          <dd className="text-text">{outputProfile}</dd>
        </div>
      </dl>

      {branches.length > 0 ? (
        <ul className="mt-3 space-y-2">
          {branches.map((branch) => {
            const safeError = describeMacroFailure("branch", branch, t)
            return (
              <li
                key={branch.branch_id}
                className="rounded-md border border-border bg-bg px-3 py-2"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium">{branchLabel(branch)}</span>
                  <span className="text-xs text-text-muted">
                    Branch status: {macroStatusLabel(branch.status, t)}
                  </span>
                </div>
                {safeError ? (
                  <p className="mt-1 break-words text-xs text-text-muted">
                    {safeError}
                  </p>
                ) : null}
              </li>
            )
          })}
        </ul>
      ) : null}
    </article>
  )
}

export const isChatMacroStatusComplete = (status: string | null | undefined): boolean =>
  status === "completed" || status === "posted"
