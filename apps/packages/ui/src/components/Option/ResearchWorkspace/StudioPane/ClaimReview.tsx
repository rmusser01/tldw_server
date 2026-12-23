import React, { useState } from "react"
import { useTranslation } from "react-i18next"
import type { LedgerRow, ReviewAction } from "@/services/workspace-claim-ledger"
import type { WorkspaceSource } from "@/types/workspace"
import type { ClaimReview } from "./hooks/useClaimReview"

const button =
  "min-h-9 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50"
const primary = button + " border-primary text-primary"
const notices = {
  retired: "Reopen this table in the current workspace to review it.",
  unavailable: "Owner review unavailable. Reopen this saved table or refresh the ledger.",
  changed: "The ledger changed. Check the latest evidence before deciding again.",
  quota: "Recheck quota reached. Try again later.",
  invalid: "This action is unavailable for the current table or evidence.",
  retry: "The request could not be confirmed. Retry the same request to check its outcome.",
  checking: "Rechecking saved rows…",
  installing: "Verification finished. Waiting for the ledger to update…",
  installed: "Recheck installed. Review the updated rows.",
  superseded: "Recheck superseded. The table, evidence or review changed.",
  failed: "Recheck failed. No new results were applied.",
  cancelled: "Recheck cancelled. No new results were applied.",
  expired: "Recheck expired. Start a new check to try again."
}

function ConfirmRecheck({ review }: { review: ClaimReview }) {
  const { t } = useTranslation(["playground"])
  return (
    <div
      className="space-y-2 rounded-md bg-surface2 p-2"
      role="group"
      aria-label={t("playground:ledger.confirm", "Confirm recheck")}
    >
      <p>
        {review.confirm === "full"
          ? t(
              "playground:ledger.resetAll",
              "Check every row against the selected sources. A new run resets all current decisions."
            )
          : t(
              "playground:ledger.resetRow",
              "Check this row against the selected sources. A new run resets its decision."
            )}
      </p>
      <p>
        {t("playground:ledger.cost", "This may incur provider costs. Earlier decisions stay in history.")}
      </p>
      <div className="flex flex-wrap gap-2">
        <button type="button" className={primary} disabled={review.busy} onClick={review.recheck}>
          {t("playground:ledger.start", "Start recheck")}
        </button>
        <button type="button" className={button} onClick={() => review.setConfirm(undefined)}>
          {t("playground:ledger.cancel", "Cancel")}
        </button>
      </div>
    </div>
  )
}

export function ReviewToolbar({ review }: { review: ClaimReview }) {
  const { t } = useTranslation(["playground"])
  const { snapshot, notice, busy } = review
  const rows = snapshot?.state === "current" ? snapshot.occurrences : []
  return (
    <div className="space-y-2 border-y border-border py-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <strong>{t("playground:ledger.owner", "Owner review")}</strong>
        <div className="flex flex-wrap gap-2">
          {notice !== "retired" && (
            <button type="button" className={button} disabled={busy} onClick={review.refresh}>
              {t("playground:ledger.refresh", "Refresh ledger")}
            </button>
          )}
          {snapshot && (
            <button
              type="button"
              className={primary}
              disabled={busy || !!review.confirm}
              onClick={() => review.setConfirm("full")}
            >
              {t("playground:ledger.full", "Recheck table")}
            </button>
          )}
        </div>
      </div>
      {snapshot?.state === "current" && (
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-text-muted">
            {t("playground:ledger.worksheet", "Private worksheet")}
          </span>
          {(
            [
              ["json", "JSON"],
              ["csv", "CSV"],
              ["md", "Markdown"]
            ] as const
          ).map(([format, label]) => (
            <button
              key={format}
              type="button"
              className={button}
              aria-label={t("playground:ledger.downloadWorksheet", "Download {{format}} worksheet", {
                format: label
              })}
              disabled={busy || !!review.confirm}
              onClick={() => review.downloadWorksheet(format)}
            >
              {label}
            </button>
          ))}
        </div>
      )}
      <div role="status" className="space-y-1">
        {snapshot?.state === "current" && (
          <p>
            {t("playground:ledger.reviewed", "{{count}} of {{total}} rows reviewed", {
              count: rows.filter((row) => row.action !== "pending").length,
              total: rows.length
            })}
          </p>
        )}
        {snapshot?.state === "stale" && (
          <p className="text-warn">
            {t(
              "playground:ledger.stale",
              "Evidence changed or is unavailable. Recheck the table before reviewing."
            )}
          </p>
        )}
        {(snapshot?.state === "uninitialized" || snapshot?.state === "pending") && (
          <p>{t("playground:ledger.startReview", "Recheck this saved table to start reviewing.")}</p>
        )}
        {notice ? (
          <p>{t("playground:ledger.notice." + notice, notices[notice])}</p>
        ) : (
          busy && <p>{t("playground:ledger.loading", "Updating ledger…")}</p>
        )}
      </div>
      {notice === "retry" && (
        <button type="button" className={primary} onClick={review.retry}>
          {t("playground:ledger.retry", "Retry request")}
        </button>
      )}
      {review.confirm === "full" && <ConfirmRecheck review={review} />}
    </div>
  )
}

const decisions = {
  pending: "Pending",
  approve: "Approved",
  flag: "Flagged",
  reject: "Rejected",
  reopen: "Reopened"
}
const actions = { approve: "Approve", flag: "Flag", reject: "Reject", reopen: "Reopen" }

/** Open the comparison screen with an editable question. Nothing starts by itself. */
export type CompareRow = (seed: { question: string; sourceIds: string[] }, opener: HTMLElement) => void

export function RowReview({
  review,
  row,
  text,
  sources,
  onCompare
}: {
  review: ClaimReview
  row: LedgerRow
  text: string
  sources: WorkspaceSource[]
  onCompare?: CompareRow
}) {
  const { t } = useTranslation(["playground"])
  const [reason, setReason] = useState("")
  const history = review.history?.id === row.occurrence_id ? review.history : undefined
  const supported = row.machine_status === "verified" && !row.issues.length && !!row.evidence.length
  const choices: ReviewAction[] = row.action === "pending" ? ["approve", "flag", "reject"] : ["reopen"]
  const disabled = review.busy || !!review.confirm
  const label = (value: keyof typeof decisions) => t("playground:ledger.decision." + value, decisions[value])
  return (
    <div className="space-y-2 pt-1">
      {row.evidence.map((passage, index) => (
        <blockquote key={index} className="border-l-2 border-primary pl-2">
          <p className="font-medium">
            {sources.find((source) => source.id === passage.source_id)?.title ??
              t("playground:ledger.sourceLabel", "Selected source")}
          </p>
          <p className="whitespace-pre-wrap">{passage.snippet}</p>
        </blockquote>
      ))}
      {!supported && row.action === "pending" && (
        <p className="text-text-muted">
          {t(
            "playground:ledger.needsSupport",
            "Approval requires a supported row with a current evidence passage."
          )}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <strong>{label(row.action)}</strong>
        <time className="text-text-muted" dateTime={row.checked_at}>
          {t("playground:ledger.checkedAt", "Checked {{date}}", {
            date: new Date(row.checked_at).toLocaleString()
          })}
        </time>
        {row.origin_run_id && !row.review_version && (
          <span>{t("playground:ledger.kept", "Retained from an earlier check")}</span>
        )}
      </div>
      {row.reason && <p className="whitespace-pre-wrap">{row.reason}</p>}
      <input
        className="w-full min-w-0 rounded border border-border bg-surface p-2 text-xs text-text"
        aria-label={t("playground:ledger.reason", "Review reason")}
        value={reason}
        maxLength={1000}
        placeholder={t("playground:ledger.reasonHint", "Reason (required to flag)")}
        disabled={disabled}
        onChange={(event) => setReason(event.target.value)}
      />
      <div className="flex flex-wrap gap-2">
        {choices.map((choice) => (
          <button
            key={choice}
            type="button"
            className={choice === "approve" ? primary : button}
            disabled={
              disabled || (choice === "approve" && !supported) || (choice === "flag" && !reason.trim())
            }
            onClick={() => review.decide(row, choice, reason)}
          >
            {t("playground:ledger.action." + choice, actions[choice])}
          </button>
        ))}
        <button type="button" className={button} disabled={disabled} onClick={() => review.setConfirm(row)}>
          {t("playground:ledger.target", "Recheck row")}
        </button>
        {onCompare && row.machine_status === "contested" && (
          <button
            type="button"
            className={button}
            disabled={disabled}
            onClick={({ currentTarget }) =>
              review.compare(row, (sourceIds) =>
                onCompare(
                  {
                    question: t("playground:comparison.fromRow", "Do the sources agree on this? {{claim}}", {
                      claim: text
                    }).slice(0, 1000),
                    sourceIds
                  },
                  currentTarget
                )
              )
            }
          >
            {t("playground:comparison.title", "Compare evidence")}
          </button>
        )}
        <button type="button" className={button} disabled={disabled} onClick={() => review.loadHistory(row)}>
          {t("playground:ledger.history", "Review history")}
        </button>
        {row.origin_run_id && (
          <button
            type="button"
            className={button}
            disabled={disabled}
            onClick={() => review.loadHistory(row, true)}
          >
            {t("playground:ledger.earlier", "Earlier history")}
          </button>
        )}
      </div>
      {review.confirm === row && <ConfirmRecheck review={review} />}
      {history && (
        <div className="space-y-2 rounded bg-surface2 p-2">
          <strong>
            {history.earlier
              ? t("playground:ledger.earlier", "Earlier history")
              : t("playground:ledger.history", "Review history")}
          </strong>
          {!history.events.length && (
            <p>{t("playground:ledger.noHistory", "No decisions for this check.")}</p>
          )}
          {history.events.map((event) => (
            <div key={event.event_id}>
              {label(event.action)} ·{" "}
              <time dateTime={event.decided_at}>{new Date(event.decided_at).toLocaleString()}</time>
              {event.reason && <p className="whitespace-pre-wrap">{event.reason}</p>}
            </div>
          ))}
          {history.more && (
            <button
              type="button"
              className={button}
              disabled={disabled}
              onClick={() => review.loadHistory(row, history.earlier, true)}
            >
              {t("playground:ledger.more", "More history")}
            </button>
          )}
          <button type="button" className={button} onClick={review.closeHistory}>
            {t("playground:ledger.hide", "Hide history")}
          </button>
        </div>
      )}
    </div>
  )
}
