import React, { useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import type { LedgerRow, ReviewAction } from "@/services/workspace-claim-ledger"
import type { WorkspaceSource } from "@/types/workspace"
import type { ClaimReview } from "./hooks/useClaimReview"

const button =
  "min-h-9 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50"
const primary = button + " border-primary text-primary"
const notices = {
  no_sources: "This table cannot be checked because no source is selected. Select a source, then recheck.",
  too_many_sources:
    "This table cannot be checked with more than 120 selected sources. Deselect some, then recheck.",
  duplicate_document:
    "This table cannot be checked because two selected sources are the same document. Deselect one, then recheck.",
  source_unavailable:
    "This table cannot be checked because a selected source is no longer available. Deselect it, then recheck.",
  empty_source:
    "This table cannot be checked because a selected source has no readable text. Deselect it, then recheck.",
  sources_too_large:
    "This table cannot be checked because the selected sources are too large together. Deselect some, then recheck.",
  too_many_rows: "This table has too many rows to check. The limit is 120.",
  row_too_long: "A row in this table is too long to check. The limit is 2,000 characters.",
  offline: "The server did not answer. What you see may be out of date.",
  retired: "Reopen this table in the current workspace to review it.",
  unavailable: "Owner review unavailable. Reopen this saved table or refresh the ledger.",
  changed: "The ledger changed. Check the latest evidence before deciding again.",
  quota: "Recheck quota reached. Try again later.",
  invalid: "This action is unavailable for the current table or evidence.",
  retry: "The request could not be confirmed. Retry the same request to check its outcome.",
  checking: "Rechecking saved rows…",
  still: "Still checking. A long table can take several minutes. You can close this and come back later.",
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
  const { snapshot, busy } = review
  // The outcome of the owner's own action comes first. Then the reason that the server gives for a stale ledger.
  const notice = review.notice ?? (snapshot?.state === "stale" ? (snapshot.reason ?? undefined) : undefined)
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
  const { t, i18n } = useTranslation(["playground"])
  const [reason, setReason] = useState("")
  const historyButton = useRef<HTMLButtonElement>(null)
  // A saved decision took the reason with it. A decision on another row did not.
  const [decided, setDecided] = useState(row.review_version)
  if (decided !== row.review_version) {
    setDecided(row.review_version)
    setReason("")
  }
  const history = review.history?.id === row.occurrence_id ? review.history : undefined
  const supported = row.machine_status === "verified" && !row.issues.length && !!row.evidence.length
  const choices: ReviewAction[] = row.action === "pending" ? ["approve", "flag", "reject"] : ["reopen"]
  const disabled = review.busy || !!review.confirm
  const label = (value: keyof typeof decisions) => t("playground:ledger.decision." + value, decisions[value])
  return (
    <div className="space-y-2 pt-1" data-row-review>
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
            date: new Date(row.checked_at).toLocaleString(i18n?.language)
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
        disabled={!!review.confirm}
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
        <button
          type="button"
          className={button}
          disabled={disabled}
          onClick={() => review.setConfirm(row.occurrence_id)}
        >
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
        <button
          ref={historyButton}
          type="button"
          className={button}
          disabled={disabled}
          onClick={() => review.loadHistory(row)}
        >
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
      {review.confirm === row.occurrence_id && <ConfirmRecheck review={review} />}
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
              <time dateTime={event.decided_at}>
                {new Date(event.decided_at).toLocaleString(i18n?.language)}
              </time>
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
          <button
            type="button"
            className={button}
            onClick={() => {
              review.closeHistory()
              historyButton.current?.focus()
            }}
          >
            {t("playground:ledger.hide", "Hide history")}
          </button>
        </div>
      )}
    </div>
  )
}
