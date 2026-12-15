import React, { useEffect, useMemo, useState } from "react"
import {
  BookOpenCheck,
  Clock,
  HelpCircle,
  ShieldAlert,
  ShieldOff,
} from "lucide-react"
import type {
  ACPApprovalScope,
  ACPPendingAskUser,
  ACPPendingPermission,
} from "@/services/acp/types"
import type { LessonProposalSnapshot } from "@/services/execution-host/execution-host-types"
import { cn } from "@/libs/utils"

export interface AgentPinnedDecisionSlotProps {
  sessionId?: string | null
  activeAttemptId?: string | null
  activeGeneration?: number
  pendingPermissions: ACPPendingPermission[]
  pendingAskUsers: ACPPendingAskUser[]
  pendingLessons?: LessonProposalSnapshot[]
  hasActiveSteerDraft?: boolean
  onApprovePermission?: (params: {
    requestId: string
    approved: boolean
    scope: ACPApprovalScope
    attemptId?: string | null
    generation?: number
  }) => void
  onRevokeSessionGrants?: () => void
  onAnswerAskUser?: (params: {
    requestId: string
    selectedOptionIds: string[]
    freeText?: string | null
    attemptId?: string | null
    generation?: number
  }) => void
  onApplyLesson?: (proposal: LessonProposalSnapshot) => void
  onPromoteLesson?: (
    proposal: LessonProposalSnapshot,
    destination: "workspace_instructions" | "managed_skill",
    approveTrust?: boolean
  ) => void
  onDismissLesson?: (proposalId: string) => void
  nowMs?: number
  className?: string
}

const isDecisionStaleOrExpired = (params: {
  expiresAt?: string | null
  attemptId?: string | null
  generation?: number
  activeAttemptId?: string | null
  activeGeneration?: number
  nowMs: number
}): { stale: boolean; expired: boolean; remainingSec: number | null } => {
  const stale =
    Boolean(params.attemptId && params.activeAttemptId && params.attemptId !== params.activeAttemptId) ||
    (typeof params.generation === "number" &&
      typeof params.activeGeneration === "number" &&
      params.activeGeneration > 0 &&
      params.generation !== params.activeGeneration)

  if (!params.expiresAt) {
    return { stale, expired: false, remainingSec: null }
  }
  const expiresMs = Date.parse(params.expiresAt)
  if (!Number.isFinite(expiresMs)) {
    return { stale, expired: false, remainingSec: null }
  }
  const remainingSec = Math.max(0, Math.ceil((expiresMs - params.nowMs) / 1000))
  return { stale, expired: remainingSec <= 0, remainingSec }
}

const AskUserCard: React.FC<{
  ask: ACPPendingAskUser
  activeAttemptId?: string | null
  activeGeneration?: number
  nowMs: number
  onAnswer?: AgentPinnedDecisionSlotProps["onAnswerAskUser"]
}> = ({ ask, activeAttemptId, activeGeneration, nowMs, onAnswer }) => {
  // Zero silent preselection (A06)
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [freeText, setFreeText] = useState("")

  useEffect(() => {
    setSelectedIds([])
    setFreeText("")
  }, [ask.request_id])

  const { stale, expired, remainingSec } = isDecisionStaleOrExpired({
    expiresAt: ask.expires_at,
    attemptId: ask.attempt_id,
    generation: ask.generation,
    activeAttemptId,
    activeGeneration,
    nowMs,
  })
  const blocked = stale || expired
  const canSubmit =
    !blocked &&
    (selectedIds.length > 0 || (ask.allow_free_text && freeText.trim().length > 0))

  const toggleOption = (id: string) => {
    if (blocked) return
    if (ask.multi_select) {
      setSelectedIds((prev) =>
        prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
      )
    } else {
      setSelectedIds([id])
    }
  }

  return (
    <div
      data-testid="agent-ask-user-card"
      data-request-id={ask.request_id}
      className="min-w-0 rounded-lg border border-warn/50 bg-surface p-3 text-caption text-text shadow-sm"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex min-w-0 items-start gap-1.5 text-body font-semibold">
          <HelpCircle className="mt-0.5 size-4 shrink-0 text-warn" aria-hidden="true" />
          <span>Agent needs your input</span>
        </div>
        {remainingSec !== null ? (
          <span className="inline-flex shrink-0 items-center gap-1 tabular-nums text-text-muted">
            <Clock className="size-3 shrink-0" aria-hidden="true" />
            {expired ? "Expired" : `${remainingSec}s`}
          </span>
        ) : null}
      </div>

      <p className="mt-1.5 break-words text-body">{ask.question}</p>

      {ask.options.length > 0 ? (
        <div className="mt-2 space-y-1.5" role={ask.multi_select ? "group" : "radiogroup"}>
          {ask.options.map((opt) => {
            const checked = selectedIds.includes(opt.id)
            return (
              <label
                key={opt.id}
                className={cn(
                  "flex min-h-8 cursor-pointer items-start gap-2 rounded-md border border-border px-2.5 py-1.5 transition-colors hover:bg-surface2",
                  checked && "border-primary bg-surface2",
                  blocked && "cursor-not-allowed opacity-60"
                )}
              >
                <input
                  type={ask.multi_select ? "checkbox" : "radio"}
                  name={`ask-${ask.request_id}`}
                  value={opt.id}
                  checked={checked}
                  disabled={blocked}
                  onChange={() => toggleOption(opt.id)}
                  className="mt-0.5 shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                />
                <span className="min-w-0 flex-1 break-words">
                  <span className="block font-medium text-text">{opt.label}</span>
                  {opt.description ? (
                    <span className="block text-text-muted">
                      {opt.description}
                    </span>
                  ) : null}
                </span>
              </label>
            )
          })}
        </div>
      ) : null}

      {ask.allow_free_text ? (
        <input
          type="text"
          value={freeText}
          disabled={blocked}
          onChange={(e) => setFreeText(e.target.value)}
          placeholder="Or type a custom response..."
          aria-label="Custom response"
          className="mt-2 min-h-8 w-full rounded-md border border-border bg-surface2 px-2.5 py-1.5 text-caption text-text placeholder:text-text-muted focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        />
      ) : null}

      {blocked ? (
        <p className="mt-2 text-danger">
          {expired
            ? "This question expired and can no longer be answered."
            : "This question belongs to a stale attempt and is disabled."}
        </p>
      ) : null}

      <div className="mt-2.5 flex items-center justify-end gap-2">
        <button
          type="button"
          disabled={!canSubmit}
          onClick={() =>
            onAnswer?.({
              requestId: ask.request_id,
              selectedOptionIds: selectedIds,
              freeText: ask.allow_free_text && freeText.trim() ? freeText.trim() : null,
              attemptId: ask.attempt_id,
              generation: ask.generation,
            })
          }
          className="min-h-8 rounded-md bg-primary px-3 py-1 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground disabled:cursor-not-allowed disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          Submit response
        </button>
      </div>
    </div>
  )
}

/**
 * Zone 3 Pinned Decision Slot: renders run-isolated Scoped Approval Cards,
 * Structured Ask-User Cards, and Foreground Lesson Review Cards above the composer.
 * Calm default: returns null when idle / no pending items exist.
 */
export const AgentPinnedDecisionSlot: React.FC<AgentPinnedDecisionSlotProps> = ({
  activeAttemptId,
  activeGeneration,
  pendingPermissions,
  pendingAskUsers,
  pendingLessons = [],
  hasActiveSteerDraft = false,
  onApprovePermission,
  onRevokeSessionGrants,
  onAnswerAskUser,
  onApplyLesson,
  onPromoteLesson,
  onDismissLesson,
  nowMs: controlledNowMs,
  className,
}) => {
  const [tickNowMs, setTickNowMs] = useState(() => Date.now())
  const nowMs = controlledNowMs ?? tickNowMs

  const hasTimedCard = useMemo(
    () =>
      pendingPermissions.some((p) => Boolean(p.expires_at)) ||
      pendingAskUsers.some((a) => Boolean(a.expires_at)),
    [pendingPermissions, pendingAskUsers]
  )

  useEffect(() => {
    if (controlledNowMs !== undefined || !hasTimedCard) return
    const timer = setInterval(() => setTickNowMs(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [controlledNowMs, hasTimedCard])

  const reviewLessons = pendingLessons.filter((l) => l.status === "pending_review")

  if (
    pendingPermissions.length === 0 &&
    pendingAskUsers.length === 0 &&
    reviewLessons.length === 0
  ) {
    return null
  }

  return (
    <div
      data-testid="agent-pinned-decision-slot"
      className={cn("mb-2 flex flex-col gap-2", className)}
    >
      {pendingPermissions.map((perm) => {
        const { stale, expired, remainingSec } = isDecisionStaleOrExpired({
          expiresAt: perm.expires_at,
          attemptId: perm.attempt_id,
          generation: perm.generation,
          activeAttemptId,
          activeGeneration,
          nowMs,
        })
        const disabled = stale || expired
        return (
          <div
            key={perm.request_id}
            data-testid="agent-approval-card"
            data-request-id={perm.request_id}
            className="min-w-0 rounded-lg border border-warn/60 bg-surface p-3 text-caption text-text shadow-sm"
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div className="flex min-w-0 items-start gap-1.5">
                <ShieldAlert className="mt-0.5 size-4 shrink-0 text-warn" aria-hidden="true" />
                <span className="min-w-0 break-words text-body font-semibold">
                  Approval required: {perm.tool_name}
                </span>
              </div>
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <span className="rounded bg-surface2 px-1.5 py-0.5 font-medium uppercase text-text-muted">
                  {perm.tier}
                </span>
                {remainingSec !== null ? (
                  <span className="inline-flex shrink-0 items-center gap-1 tabular-nums text-text-muted">
                    <Clock className="size-3 shrink-0" aria-hidden="true" />
                    {expired ? "Expired" : `${remainingSec}s`}
                  </span>
                ) : null}
              </div>
            </div>

            {perm.policy_snapshot_fingerprint ? (
              <div className="mt-1 break-words text-text-muted">
                Policy fingerprint:{" "}
                <code className="font-mono">{perm.policy_snapshot_fingerprint}</code>
              </div>
            ) : null}

            <pre className="mt-2 max-h-28 overflow-auto rounded-md border border-border bg-surface2 p-2 font-mono leading-normal text-text">
              {JSON.stringify(perm.tool_arguments || {}, null, 2)}
            </pre>

            {hasActiveSteerDraft ? (
              <p className="mt-1.5 text-warn">
                Steering messages cannot satisfy a pending tool approval; choose an explicit decision below.
              </p>
            ) : null}

            {disabled ? (
              <p className="mt-1.5 text-danger">
                {expired
                  ? "Approval request expired; actions disabled."
                  : "Approval belongs to a stale attempt; actions disabled."}
              </p>
            ) : null}

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
              {onRevokeSessionGrants ? (
                <button
                  type="button"
                  onClick={onRevokeSessionGrants}
                  className="inline-flex min-h-8 items-center gap-1 rounded-md border border-border px-2 py-1 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  <ShieldOff className="size-3 shrink-0" aria-hidden="true" />
                  Revoke session grants
                </button>
              ) : (
                <span />
              )}
              <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() =>
                    onApprovePermission?.({
                      requestId: perm.request_id,
                      approved: false,
                      scope: "once",
                      attemptId: perm.attempt_id,
                      generation: perm.generation,
                    })
                  }
                  className="min-h-8 rounded-md border border-danger/40 px-2.5 py-1 font-medium text-danger hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Deny
                </button>
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() =>
                    onApprovePermission?.({
                      requestId: perm.request_id,
                      approved: true,
                      scope: "session_exact",
                      attemptId: perm.attempt_id,
                      generation: perm.generation,
                    })
                  }
                  className="min-h-8 rounded-md border border-border bg-surface2 px-2.5 py-1 font-medium hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Approve exact for session
                </button>
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() =>
                    onApprovePermission?.({
                      requestId: perm.request_id,
                      approved: true,
                      scope: "once",
                      attemptId: perm.attempt_id,
                      generation: perm.generation,
                    })
                  }
                  className="min-h-8 rounded-md bg-primary px-3 py-1 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Approve once
                </button>
              </div>
            </div>
          </div>
        )
      })}

      {pendingAskUsers.map((ask) => (
        <AskUserCard
          key={ask.request_id}
          ask={ask}
          activeAttemptId={activeAttemptId}
          activeGeneration={activeGeneration}
          nowMs={nowMs}
          onAnswer={onAnswerAskUser}
        />
      ))}

      {reviewLessons.map((lesson) => (
        <div
          key={lesson.proposal_id}
          data-testid="agent-lesson-review-card"
          data-proposal-id={lesson.proposal_id}
          className="min-w-0 rounded-lg border border-border bg-surface p-3 text-caption text-text shadow-sm"
        >
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="flex min-w-0 items-start gap-1.5">
              <BookOpenCheck className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden="true" />
              <span className="min-w-0 break-words text-body font-semibold">
                Lesson proposal: {lesson.title}
              </span>
            </div>
            {lesson.actor_role === "subagent" ? (
              <span className="min-w-0 break-words rounded bg-surface2 px-1.5 py-0.5 text-text-muted">
                Subagent draft · owner review required
              </span>
            ) : null}
          </div>
          <p className="mt-1.5 line-clamp-3 whitespace-pre-wrap break-words rounded border border-border bg-surface2 p-2">
            {lesson.markdown}
          </p>
          <div className="mt-2.5 flex flex-wrap items-center justify-end gap-1.5">
            {onDismissLesson ? (
              <button
                type="button"
                onClick={() => onDismissLesson(lesson.proposal_id)}
                className="min-h-8 rounded-md border border-border px-2 py-1 text-text-muted hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                Dismiss
              </button>
            ) : null}
            {onPromoteLesson ? (
              <>
                <button
                  type="button"
                  onClick={() => onPromoteLesson(lesson, "workspace_instructions", false)}
                  className="min-h-8 rounded-md border border-border bg-surface2 px-2.5 py-1 font-medium hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  Promote to AGENTS.md
                </button>
                <button
                  type="button"
                  onClick={() => onPromoteLesson(lesson, "managed_skill", false)}
                  className="min-h-8 rounded-md border border-border bg-surface2 px-2.5 py-1 font-medium hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  Promote to Skill (Untrusted)
                </button>
              </>
            ) : null}
            {onApplyLesson ? (
              <button
                type="button"
                onClick={() => onApplyLesson(lesson)}
                className="min-h-8 rounded-md bg-primary px-3 py-1 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                Save to Note
              </button>
            ) : null}
          </div>
        </div>
      ))}
    </div>
  )
}

export default AgentPinnedDecisionSlot
