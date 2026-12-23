import React from "react"
import { useInRouterContext, useNavigate } from "react-router-dom"

import { useVerifiedChatOwner } from "@/hooks/useChatDraftOwner"
import {
  extractChatMacroErrorCode,
  getChatMacroRun,
  openChatMacroACPBranch,
  type ChatMacroBranchSummary,
  type ChatMacroOpenACPBranchRequest,
  type ChatMacroRunDetailResponse
} from "@/services/chat-macros"
import { sanitizeServerErrorMessage } from "@/utils/server-error-message"

export interface MacroRunDetailDrawerProps {
  runId: string | null
  open: boolean
  onClose: () => void
  onOpenACPSession?: (sessionId: string) => void
}

const TERMINAL_RUN_STATUSES = new Set(["completed", "failed", "cancelled"])
const OPEN_POLL_INTERVAL_MS = 1000
const OPEN_POLL_MAX_ATTEMPTS = 60
const HISTORY_ONLY_DISCLOSURE =
  "Restores saved conversation history and lineage only (fresh runtime; no tool/workspace checkpoints)."

const DEFINITIVE_CONFLICT_CODES = new Set([
  "stale_branch_precondition",
  "stale_branch_generation",
  "operation_closed_refresh_required",
  "idempotency_input_conflict",
  "history_expired",
  "history_not_restorable",
  "cleanup_pending",
  "recovery_required",
  "prompt_in_progress",
  "macro_run_not_terminal",
  "branch_not_retained",
  "permission_denied",
  "session_not_found"
])

const CONFLICT_MESSAGES: Record<string, string> = {
  stale_branch_precondition: "Branch state was updated on the server. Detail refreshed; start a new Open in ACP action.",
  stale_branch_generation: "Branch generation was updated on the server (stale_branch_generation). Detail refreshed; start a new action.",
  operation_closed_refresh_required: "Previous open operation closed. Detail refreshed; start a new action.",
  idempotency_input_conflict: "Open request conflicted with an earlier request key. Detail refreshed; start a new action.",
  history_expired: "Saved macro branch history has expired and cannot be reopened.",
  history_not_restorable: "Saved macro branch history is not restorable.",
  cleanup_pending: "Runtime cleanup is still pending. Try again after cleanup finishes.",
  recovery_required: "Branch requires recovery before reopening.",
  prompt_in_progress: "A prompt is currently in progress for this branch.",
  macro_run_not_terminal: "Wait for the macro run to finish before opening a branch in ACP.",
  branch_not_retained: "This branch does not have retained ACP history.",
  permission_denied: "You no longer have permission to open this macro branch in ACP.",
  session_not_found: "Saved ACP session could not be found."
}

type BranchActionState = {
  pendingRequest: ChatMacroOpenACPBranchRequest | null
  status: "idle" | "submitting" | "polling" | "uncertain_error" | "conflict_error"
  message: string | null
  errorCode: string | null
}

const EMPTY_ACTION_STATE: BranchActionState = {
  pendingRequest: null,
  status: "idle",
  message: null,
  errorCode: null
}

const mintIdempotencyKey = (): string => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID()
  }
  return `open-acp-${Date.now()}-${Math.random().toString(36).slice(2)}`
}

const branchTitle = (branch: ChatMacroBranchSummary): string =>
  branch.label || branch.output_name || branch.step_id || branch.branch_id

const hasACPChild = (branch: ChatMacroBranchSummary): boolean =>
  Boolean(branch.acp_latest_session_id || branch.acp_child_session_id)

const canRenderOpenInACP = (
  runStatus: string,
  branch: ChatMacroBranchSummary,
  actionState: BranchActionState
): boolean => {
  if (!TERMINAL_RUN_STATUSES.has(runStatus)) return false
  if (branch.execution_strategy === "chat_native") return false
  if (!hasACPChild(branch)) return false
  if (!branch.acp_history_status || branch.acp_history_status === "none") return false
  return (
    Boolean(branch.permitted_actions?.includes("open_acp"))
    || isBranchOpenUnsafe(branch)
    || actionState.status === "submitting"
    || actionState.status === "polling"
    || actionState.status === "uncertain_error"
  )
}

const isBranchOpenUnsafe = (branch: ChatMacroBranchSummary): boolean =>
  branch.lifecycle_state === "expired"
  || branch.acp_history_status === "expired"
  || branch.acp_history_status === "unavailable"
  || branch.lifecycle_state === "cleanup_pending"
  || branch.lifecycle_state === "recovery_required"
  || branch.active_operation?.state === "pending"
  || branch.active_operation?.state === "recovery_required"

const getRetentionBadge = (
  branch: ChatMacroBranchSummary
): { label: string; className: string } | null => {
  if (branch.acp_history_status === "expired" || branch.lifecycle_state === "expired") {
    return { label: "Expired", className: "border-danger/40 bg-danger/10 text-danger" }
  }
  if (branch.acp_history_status === "unavailable") {
    return { label: "Unavailable", className: "border-border bg-surface2 text-text-muted" }
  }
  if (branch.acp_runtime_status === "active" || branch.lifecycle_state === "active") {
    return { label: "Active", className: "border-success/40 bg-success/10 text-success" }
  }
  if (branch.acp_history_status === "saved" || branch.lifecycle_state === "saved") {
    return { label: "Saved", className: "border-primary/40 bg-primary/10 text-primary" }
  }
  return null
}

const getOperationBadge = (
  branch: ChatMacroBranchSummary,
  actionState: BranchActionState
): { label: string; className: string } | null => {
  if (
    branch.lifecycle_state === "recovery_required"
    || branch.active_operation?.state === "recovery_required"
  ) {
    return { label: "Recovery Required", className: "border-danger/40 bg-danger/10 text-danger" }
  }
  const isReopenPending =
    actionState.status === "polling"
    || actionState.status === "submitting"
    || (
      branch.active_operation?.state === "pending"
      && (branch.active_operation.kind === "reopen" || branch.active_operation.kind === "create")
    )
  if (isReopenPending) {
    return { label: "Opening in ACP…", className: "border-primary/40 bg-primary/10 text-primary" }
  }
  if (
    branch.lifecycle_state === "cleanup_pending"
    || (branch.active_operation?.state === "pending" && branch.active_operation.kind === "stop")
  ) {
    return {
      label: "Cleanup Pending",
      className: "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-300"
    }
  }
  return null
}

const RouterNavigateBridge = ({
  navigateRef
}: {
  navigateRef: React.MutableRefObject<((path: string) => void) | null>
}) => {
  const navigate = useNavigate()
  React.useEffect(() => {
    navigateRef.current = (path: string) => navigate(path)
    return () => {
      navigateRef.current = null
    }
  }, [navigate, navigateRef])
  return null
}

export const MacroRunDetailDrawer = ({
  runId,
  open,
  onClose,
  onOpenACPSession
}: MacroRunDetailDrawerProps) => {
  const inRouter = useInRouterContext()
  const navigateRef = React.useRef<((path: string) => void) | null>(null)
  const [detail, setDetail] = React.useState<ChatMacroRunDetailResponse | null>(null)
  const [loading, setLoading] = React.useState(false)
  const [error, setError] = React.useState<string | null>(null)
  const [branchActions, setBranchActions] = React.useState<Record<string, BranchActionState>>({})
  const [ownerRevision, setOwnerRevision] = React.useState(0)

  const branchActionsRef = React.useRef<Record<string, BranchActionState>>({})
  const pollTimersRef = React.useRef<Record<string, ReturnType<typeof setTimeout>>>({})
  const pollAttemptsRef = React.useRef<Record<string, number>>({})
  const actionEpochRef = React.useRef(0)
  const mountedRef = React.useRef(true)
  const schedulePollRef = React.useRef<
    ((
      targetRunId: string,
      branchId: string,
      capturedEpoch: number,
      capturedOwner: string | null,
      expectedMinGeneration: number
    ) => void) | null
  >(null)

  const updateBranchAction = React.useCallback((branchId: string, next: BranchActionState) => {
    branchActionsRef.current = { ...branchActionsRef.current, [branchId]: next }
    setBranchActions(branchActionsRef.current)
  }, [])

  const clearPollTimer = React.useCallback((branchId: string) => {
    const timer = pollTimersRef.current[branchId]
    if (timer) {
      clearTimeout(timer)
      delete pollTimersRef.current[branchId]
    }
  }, [])

  const cancelAllPendingActions = React.useCallback(() => {
    actionEpochRef.current += 1
    for (const timer of Object.values(pollTimersRef.current)) {
      clearTimeout(timer)
    }
    pollTimersRef.current = {}
    pollAttemptsRef.current = {}
    branchActionsRef.current = {}
    setBranchActions({})
  }, [])

  const handleAccountChange = React.useCallback(() => {
    cancelAllPendingActions()
    setDetail(null)
    setError(null)
  }, [cancelAllPendingActions])

  const { ownerKey, serverScopeKey, isCurrent } = useVerifiedChatOwner({
    onAccountChange: handleAccountChange
  })
  const ownerSnapshot = ownerKey || serverScopeKey
    ? `${ownerKey ?? ""}::${serverScopeKey ?? ""}`
    : null
  const ownerSnapshotRef = React.useRef<string | null>(ownerSnapshot)
  const establishedOwnerRef = React.useRef<string | null>(ownerSnapshot)
  const isCurrentRef = React.useRef(isCurrent)

  React.useEffect(() => {
    isCurrentRef.current = isCurrent
  }, [isCurrent])

  React.useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      for (const timer of Object.values(pollTimersRef.current)) {
        clearTimeout(timer)
      }
      pollTimersRef.current = {}
    }
  }, [])

  // Invalidate pending open requests & polling if the active user/workspace changes.
  React.useEffect(() => {
    ownerSnapshotRef.current = ownerSnapshot
    if (establishedOwnerRef.current !== null && ownerSnapshot !== establishedOwnerRef.current) {
      cancelAllPendingActions()
      setDetail(null)
      setError(null)
      setOwnerRevision((revision) => revision + 1)
    }
    if (ownerSnapshot !== null) {
      establishedOwnerRef.current = ownerSnapshot
    }
  }, [ownerSnapshot, cancelAllPendingActions])

  const isActionValid = React.useCallback(
    (capturedEpoch: number, capturedOwner: string | null): boolean => {
      if (!mountedRef.current) return false
      if (actionEpochRef.current !== capturedEpoch) return false
      if (capturedOwner !== null) {
        if (ownerSnapshotRef.current !== capturedOwner) return false
        if (typeof isCurrentRef.current === "function" && !isCurrentRef.current()) return false
      } else if (
        ownerSnapshotRef.current !== null
        && (typeof isCurrentRef.current !== "function" || !isCurrentRef.current())
      ) {
        return false
      }
      return true
    },
    []
  )

  const navigateToACPSession = React.useCallback(
    (sessionId: string) => {
      if (onOpenACPSession) {
        onOpenACPSession(sessionId)
        return
      }
      const targetPath = `/acp-playground?session=${encodeURIComponent(sessionId)}`
      if (navigateRef.current) {
        navigateRef.current(targetPath)
        return
      }
      if (typeof window !== "undefined") {
        window.location.assign(targetPath)
      }
    },
    [onOpenACPSession]
  )

  type RefreshResult =
    | { status: "ok"; data: ChatMacroRunDetailResponse }
    | { status: "fatal"; errorCode: string | null; message: string }
    | { status: "transient" }

  const refreshRunDetail = React.useCallback(
    async (
      targetRunId: string,
      capturedEpoch: number,
      capturedOwner: string | null
    ): Promise<RefreshResult> => {
      try {
        const response = await getChatMacroRun(targetRunId)
        if (!isActionValid(capturedEpoch, capturedOwner)) return { status: "transient" }
        if (!response.ok || !response.data) {
          if (response.status === 403 || response.status === 404) {
            const errorCode = extractChatMacroErrorCode(response)
            const fallbackCode = response.status === 403 ? "permission_denied" : "session_not_found"
            const resolvedCode = errorCode ?? fallbackCode
            const message =
              CONFLICT_MESSAGES[resolvedCode]
              || sanitizeServerErrorMessage(
                response.error,
                `Unable to refresh macro run (${response.status}).`
              )
            return { status: "fatal", errorCode: resolvedCode, message }
          }
          return { status: "transient" }
        }
        setDetail(response.data)
        return { status: "ok", data: response.data }
      } catch {
        return { status: "transient" }
      }
    },
    [isActionValid]
  )

  const schedulePoll = React.useCallback(
    (
      targetRunId: string,
      branchId: string,
      capturedEpoch: number,
      capturedOwner: string | null,
      expectedMinGeneration: number
    ) => {
      clearPollTimer(branchId)
      const attempts = (pollAttemptsRef.current[branchId] ?? 0) + 1
      pollAttemptsRef.current[branchId] = attempts
      if (attempts > OPEN_POLL_MAX_ATTEMPTS) {
        updateBranchAction(branchId, {
          pendingRequest: null,
          status: "conflict_error",
          errorCode: "poll_timeout",
          message: "Timed out waiting for ACP session readiness. Refresh detail and try again."
        })
        return
      }
      pollTimersRef.current[branchId] = setTimeout(() => {
        void (async () => {
          if (!isActionValid(capturedEpoch, capturedOwner)) return
          const result = await refreshRunDetail(targetRunId, capturedEpoch, capturedOwner)
          if (!isActionValid(capturedEpoch, capturedOwner)) return
          if (result.status === "fatal") {
            clearPollTimer(branchId)
            updateBranchAction(branchId, {
              pendingRequest: null,
              status: "conflict_error",
              errorCode: result.errorCode,
              message: result.message
            })
            return
          }
          if (result.status !== "ok") {
            schedulePollRef.current?.(
              targetRunId,
              branchId,
              capturedEpoch,
              capturedOwner,
              expectedMinGeneration
            )
            return
          }
          const branch = result.data.branches.find((item) => item.branch_id === branchId)
          if (!branch) {
            clearPollTimer(branchId)
            updateBranchAction(branchId, {
              pendingRequest: null,
              status: "conflict_error",
              errorCode: "session_not_found",
              message: "Branch is no longer available in run detail."
            })
            return
          }
          if (
            branch.acp_runtime_status === "active"
            && branch.acp_latest_session_id
            && (branch.acp_generation ?? 0) >= expectedMinGeneration
            && branch.acp_history_status !== "expired"
            && branch.acp_history_status !== "unavailable"
            && branch.active_operation?.state !== "pending"
          ) {
            clearPollTimer(branchId)
            delete pollAttemptsRef.current[branchId]
            updateBranchAction(branchId, EMPTY_ACTION_STATE)
            navigateToACPSession(branch.acp_latest_session_id)
            return
          }
          if (
            branch.lifecycle_state === "recovery_required"
            || branch.active_operation?.state === "recovery_required"
          ) {
            clearPollTimer(branchId)
            updateBranchAction(branchId, {
              pendingRequest: null,
              status: "conflict_error",
              errorCode: "recovery_required",
              message: CONFLICT_MESSAGES.recovery_required
            })
            return
          }
          if (
            branch.lifecycle_state === "expired"
            || branch.acp_history_status === "expired"
            || branch.acp_history_status === "unavailable"
          ) {
            const isExpired =
              branch.lifecycle_state === "expired" || branch.acp_history_status === "expired"
            clearPollTimer(branchId)
            updateBranchAction(branchId, {
              pendingRequest: null,
              status: "conflict_error",
              errorCode: isExpired ? "history_expired" : "history_not_restorable",
              message: isExpired
                ? CONFLICT_MESSAGES.history_expired
                : CONFLICT_MESSAGES.history_not_restorable
            })
            return
          }
          if (branch.active_operation?.state !== "pending") {
            clearPollTimer(branchId)
            updateBranchAction(branchId, {
              pendingRequest: null,
              status: "conflict_error",
              errorCode: "operation_closed_refresh_required",
              message: CONFLICT_MESSAGES.operation_closed_refresh_required
            })
            return
          }
          schedulePollRef.current?.(
            targetRunId,
            branchId,
            capturedEpoch,
            capturedOwner,
            expectedMinGeneration
          )
        })()
      }, OPEN_POLL_INTERVAL_MS)
    },
    [clearPollTimer, isActionValid, navigateToACPSession, refreshRunDetail, updateBranchAction]
  )

  React.useEffect(() => {
    schedulePollRef.current = schedulePoll
  }, [schedulePoll])

  const submitOpenBranch = React.useCallback(
    async (branch: ChatMacroBranchSummary) => {
      if (!runId) return
      const existing = branchActionsRef.current[branch.branch_id] ?? EMPTY_ACTION_STATE
      const request: ChatMacroOpenACPBranchRequest =
        existing.pendingRequest ?? {
          idempotency_key: mintIdempotencyKey(),
          expected_generation: branch.acp_generation ?? 0,
          expected_history_revision: branch.acp_history_revision ?? 0
        }
      const capturedEpoch = actionEpochRef.current
      const capturedOwner = ownerSnapshotRef.current
      clearPollTimer(branch.branch_id)
      pollAttemptsRef.current[branch.branch_id] = 0
      updateBranchAction(branch.branch_id, {
        pendingRequest: request,
        status: "submitting",
        message: null,
        errorCode: null
      })

      try {
        const response = await openChatMacroACPBranch(runId, branch.branch_id, request)
        if (!isActionValid(capturedEpoch, capturedOwner)) return

        if (response.ok && response.data) {
          if (response.status === 200 && response.data.status === "ready" && response.data.session_id) {
            updateBranchAction(branch.branch_id, EMPTY_ACTION_STATE)
            navigateToACPSession(response.data.session_id)
            return
          }
          if (response.status === 202 || response.data.status === "pending") {
            const expectedMinGeneration =
              typeof response.data.generation === "number" && response.data.generation > 0
                ? response.data.generation
                : request.expected_generation + 1
            updateBranchAction(branch.branch_id, {
              pendingRequest: request,
              status: "polling",
              message: null,
              errorCode: null
            })
            schedulePoll(
              runId,
              branch.branch_id,
              capturedEpoch,
              capturedOwner,
              expectedMinGeneration
            )
            return
          }
        }

        const errorCode = extractChatMacroErrorCode(response)
        const isDefinitiveConflict =
          response.status === 409
          || response.status === 403
          || response.status === 404
          || (errorCode !== null && DEFINITIVE_CONFLICT_CODES.has(errorCode))
        if (isDefinitiveConflict) {
          const message =
            (errorCode && CONFLICT_MESSAGES[errorCode])
            || sanitizeServerErrorMessage(
              response.error,
              errorCode ? `Unable to open branch in ACP (${errorCode}).` : `Unable to open branch in ACP (${response.status}).`
            )
          updateBranchAction(branch.branch_id, {
            pendingRequest: null,
            status: "conflict_error",
            errorCode,
            message
          })
          await refreshRunDetail(runId, capturedEpoch, capturedOwner)
          return
        }

        updateBranchAction(branch.branch_id, {
          pendingRequest: request,
          status: "uncertain_error",
          errorCode,
          message: sanitizeServerErrorMessage(
            response.error,
            "Open request outcome is uncertain. Retry Open reuses the same request key."
          )
        })
      } catch (err) {
        if (!isActionValid(capturedEpoch, capturedOwner)) return
        updateBranchAction(branch.branch_id, {
          pendingRequest: request,
          status: "uncertain_error",
          errorCode: null,
          message: sanitizeServerErrorMessage(
            err,
            "Open request outcome is uncertain. Retry Open reuses the same request key."
          )
        })
      }
    },
    [clearPollTimer, isActionValid, navigateToACPSession, refreshRunDetail, runId, schedulePoll, updateBranchAction]
  )

  React.useEffect(() => {
    cancelAllPendingActions()
    if (!open || !runId) return

    let cancelled = false
    setLoading(true)
    setError(null)
    setDetail(null)

    getChatMacroRun(runId)
      .then((response) => {
        if (cancelled) return
        if (!response.ok || !response.data) {
          setError(
            sanitizeServerErrorMessage(
              response.error,
              `Unable to load macro run (${response.status})`
            )
          )
          return
        }
        setDetail(response.data)
      })
      .catch((err) => {
        if (cancelled) return
        setError(sanitizeServerErrorMessage(err, "Unable to load macro run"))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [cancelAllPendingActions, open, ownerRevision, runId])

  if (!open) return null

  return (
    <aside
      className="fixed inset-y-0 right-0 z-50 flex w-full max-w-xl flex-col border-l border-border bg-surface text-text shadow-xl"
      role="dialog"
      aria-modal="true"
      aria-label="Macro run detail"
    >
      {inRouter ? <RouterNavigateBridge navigateRef={navigateRef} /> : null}
      <div className="flex items-center justify-between gap-3 border-b border-border px-4 py-3">
        <div>
          <h2 className="text-base font-semibold">Macro run detail</h2>
          {runId ? (
            <p className="mt-1 break-all text-xs text-text-muted">Run {runId}</p>
          ) : null}
        </div>
        <button
          type="button"
          className="inline-flex min-h-[32px] items-center rounded-md border border-border px-3 py-1.5 text-sm font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          onClick={onClose}
          aria-label="Close macro run detail"
        >
          Close
        </button>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">
        {loading ? (
          <p className="text-sm text-text-muted">Loading macro run</p>
        ) : null}
        {error ? (
          <p className="text-sm font-medium text-danger" role="alert">
            {error}
          </p>
        ) : null}

        {detail ? (
          <div className="space-y-4">
            <section className="rounded-md border border-border bg-surface px-3 py-3">
              <dl className="grid gap-2 text-sm sm:grid-cols-2">
                <div>
                  <dt className="text-xs font-medium text-text-muted">Status</dt>
                  <dd>{detail.run.status}</dd>
                </div>
                <div>
                  <dt className="text-xs font-medium text-text-muted">Macro</dt>
                  <dd>/{detail.run.macro_command}</dd>
                </div>
                <div>
                  <dt className="text-xs font-medium text-text-muted">Output profile</dt>
                  <dd>{detail.run.output_profile || "default"}</dd>
                </div>
              </dl>
            </section>

            <section>
              <h3 className="text-sm font-semibold">Branches</h3>
              <div className="mt-2 space-y-2">
                {detail.branches.length > 0 ? (
                  detail.branches.map((branch) => {
                    const actionState = branchActions[branch.branch_id] ?? EMPTY_ACTION_STATE
                    const retentionBadge = getRetentionBadge(branch)
                    const operationBadge = getOperationBadge(branch, actionState)
                    const showOpenAction = canRenderOpenInACP(detail.run.status, branch, actionState)
                    const openDisabled =
                      !branch.permitted_actions?.includes("open_acp")
                      || isBranchOpenUnsafe(branch)
                      || actionState.status === "submitting"
                      || actionState.status === "polling"
                      || actionState.status === "uncertain_error"
                    const disclosureId = `macro-branch-disclosure-${branch.branch_id}`
                    return (
                      <article
                        key={branch.branch_id}
                        className="rounded-md border border-border bg-surface px-3 py-3"
                      >
                        <div className="flex flex-wrap items-center gap-2">
                          <h4 className="text-sm font-semibold">{branchTitle(branch)}</h4>
                          <span className="text-xs text-text-muted">
                            Branch status: {branch.status}
                          </span>
                          {retentionBadge ? (
                            <span
                              className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[11px] font-medium ${retentionBadge.className}`}
                            >
                              {retentionBadge.label}
                            </span>
                          ) : null}
                          {operationBadge ? (
                            <span
                              className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[11px] font-medium ${operationBadge.className}`}
                            >
                              {operationBadge.label}
                            </span>
                          ) : null}
                          {typeof branch.acp_generation === "number" && branch.acp_generation > 0 ? (
                            <span className="rounded bg-surface2 px-1.5 py-0.5 text-[11px] text-text-muted">
                              Gen {branch.acp_generation}
                            </span>
                          ) : null}
                        </div>
                        {branch.execution_strategy || branch.fallback_reason ? (
                          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-text-muted">
                            {branch.execution_strategy ? (
                              <span>Strategy: {branch.execution_strategy}</span>
                            ) : null}
                            {branch.fallback_reason ? (
                              <span>Fallback: {branch.fallback_reason}</span>
                            ) : null}
                          </div>
                        ) : null}
                        {branch.output ? (
                          <p className="mt-2 whitespace-pre-wrap break-words text-sm">
                            {branch.output}
                          </p>
                        ) : null}
                        {branch.error_code || branch.error ? (
                          <p className="mt-2 break-words text-sm text-danger">
                            {branch.error_code ||
                              sanitizeServerErrorMessage(branch.error, "Branch failed")}
                          </p>
                        ) : null}
                        {showOpenAction ? (
                          <div className="mt-3 space-y-2 border-t border-border pt-2">
                            <p id={disclosureId} className="text-xs text-text-muted">
                              {HISTORY_ONLY_DISCLOSURE}
                            </p>
                            <div className="flex flex-wrap items-center gap-2">
                              <button
                                type="button"
                                disabled={openDisabled}
                                aria-describedby={disclosureId}
                                onClick={() => void submitOpenBranch(branch)}
                                className="inline-flex min-h-[30px] items-center rounded-md border border-primary/40 bg-primary px-2.5 py-1 text-xs font-medium text-white transition-colors hover:bg-primaryStrong focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
                              >
                                Open in ACP
                              </button>
                              {actionState.status === "uncertain_error" && actionState.pendingRequest ? (
                                <button
                                  type="button"
                                  disabled={isBranchOpenUnsafe(branch) || !branch.permitted_actions?.includes("open_acp")}
                                  onClick={() => void submitOpenBranch(branch)}
                                  className="inline-flex min-h-[30px] items-center rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
                                >
                                  Retry Open
                                </button>
                              ) : null}
                            </div>
                          </div>
                        ) : null}
                        {actionState.message ? (
                          <p className="mt-2 text-xs font-medium text-danger" role="alert">
                            {actionState.message}
                          </p>
                        ) : null}
                      </article>
                    )
                  })
                ) : (
                  <p className="text-sm text-text-muted">No branch detail yet.</p>
                )}
              </div>
            </section>
          </div>
        ) : null}
      </div>
    </aside>
  )
}
