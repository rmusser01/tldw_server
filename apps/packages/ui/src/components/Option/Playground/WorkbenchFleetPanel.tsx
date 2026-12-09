import React, { useState } from "react"
import {
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  Loader2,
  Network,
  Send,
  Trash2,
  XCircle,
} from "lucide-react"
import type { ACPExtendedUsage } from "@/services/acp/types"
import type {
  FleetChildSnapshot,
  WorktreeSummary,
} from "@/services/execution-host/execution-host-types"

export interface WorkbenchFleetPanelProps {
  parentSessionId: string | null
  childrenRuns: FleetChildSnapshot[]
  worktrees: WorktreeSummary[]
  usage?: ACPExtendedUsage | null
  onCancelChild?: (childId: string) => void
  onSteerChild?: (childId: string, content: string) => void
  onFollowUpChild?: (childId: string, content: string) => void
  onPreviewWorktreeDiff?: (worktreeId: string) => void
  onApplyWorktree?: (worktreeId: string, baseCommit?: string) => void
  onDiscardWorktree?: (worktreeId: string) => void
}

/**
 * Zone 4 Fleet & Worktrees Panel (A12-A15, W08).
 *
 * Shows parallel subagent tree with per-child isolated consent badges,
 * per-child cancel/steer/follow-up, cache+child spend summary (strictly rendering
 * "Unknown" when estimated_cost_usd === null), and survivor Git worktree review cards.
 */
export const WorkbenchFleetPanel: React.FC<WorkbenchFleetPanelProps> = ({
  parentSessionId,
  childrenRuns,
  worktrees,
  usage,
  onCancelChild,
  onSteerChild,
  onFollowUpChild,
  onPreviewWorktreeDiff,
  onApplyWorktree,
  onDiscardWorktree,
}) => {
  const [steerDraftByChild, setSteerDraftByChild] = useState<Record<string, string>>({})
  const [confirmApplyWorktreeId, setConfirmApplyWorktreeId] = useState<string | null>(null)

  const formatCost = (cost: number | null | undefined): string => {
    if (cost === null || cost === undefined || !Number.isFinite(cost)) {
      return "Unknown"
    }
    return `$${cost.toFixed(4)}`
  }

  return (
    <div data-testid="workbench-fleet-panel" className="flex flex-col gap-3 p-3 text-xs text-text">
      <div className="flex items-center justify-between border-b border-border pb-2">
        <div className="flex items-center gap-2">
          <Network className="size-4 text-primary" aria-hidden="true" />
          <span className="font-semibold text-text">Subagent Fleet & Worktrees</span>
        </div>
        {parentSessionId ? (
          <code className="font-mono text-[10px] text-text-muted">
            {parentSessionId.slice(0, 12)}
          </code>
        ) : null}
      </div>

      {/* Cache-aware + child spend summary (A15/D01) */}
      <div
        data-testid="workbench-fleet-usage-summary"
        className="grid grid-cols-2 gap-2 rounded-lg border border-border bg-surface2/60 p-2.5 text-[11px]"
      >
        <div>
          <span className="block text-text-muted">Total tokens</span>
          <span className="font-semibold tabular-nums text-text">
            {(usage?.total_tokens ?? 0).toLocaleString()}
          </span>
        </div>
        <div>
          <span className="block text-text-muted">Estimated cost</span>
          <span data-testid="workbench-fleet-cost" className="font-semibold tabular-nums text-text">
            {formatCost(usage?.estimated_cost_usd)}
          </span>
        </div>
        <div>
          <span className="block text-text-muted">Cache read / write</span>
          <span className="tabular-nums text-text">
            {(usage?.cache_read_tokens ?? 0).toLocaleString()} /{" "}
            {(usage?.cache_write_tokens ?? 0).toLocaleString()}
          </span>
        </div>
        <div>
          <span className="block text-text-muted">Child tokens</span>
          <span className="tabular-nums text-text">
            {(
              usage?.child_tokens ??
              childrenRuns.reduce((sum, c) => sum + (c.used_tokens || 0), 0)
            ).toLocaleString()}
          </span>
        </div>
      </div>

      {/* Subagent children tree */}
      <div className="space-y-2">
        <h3 className="text-[11px] font-semibold uppercase tracking-wide text-text-muted">
          Subagents ({childrenRuns.length})
        </h3>
        {childrenRuns.length === 0 ? (
          <p className="rounded-md border border-border bg-surface2/40 p-3 text-text-muted">
            No subagents spawned for this session yet.
          </p>
        ) : (
          childrenRuns.map((child) => {
            const draft = steerDraftByChild[child.child_id] || ""
            return (
              <div
                key={child.child_id}
                data-testid={`fleet-child-${child.child_id}`}
                data-child-status={child.status}
                className="rounded-lg border border-border bg-surface p-2.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 font-medium text-text">
                      {child.status === "running" ? (
                        <Loader2 className="size-3.5 animate-spin text-primary" aria-hidden="true" />
                      ) : child.status === "completed" ? (
                        <CheckCircle2 className="size-3.5 text-primary" aria-hidden="true" />
                      ) : (
                        <XCircle className="size-3.5 text-danger" aria-hidden="true" />
                      )}
                      <span className="truncate">{child.label || child.child_id}</span>
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[10px] text-text-muted">
                      <span>Status: {child.status}</span>
                      <span>·</span>
                      <span>Consent: {child.consent_scope}</span>
                      <span>·</span>
                      <span className="tabular-nums">{child.used_tokens} tok</span>
                    </div>
                  </div>
                  {child.status === "running" && onCancelChild ? (
                    <button
                      type="button"
                      onClick={() => onCancelChild(child.child_id)}
                      className="rounded border border-danger/40 px-2 py-0.5 text-[11px] font-medium text-danger hover:bg-surface2"
                    >
                      Cancel
                    </button>
                  ) : null}
                </div>

                {child.result_summary ? (
                  <p className="mt-1.5 rounded bg-surface2 p-1.5 text-[11px] text-text-muted">
                    {child.result_summary}
                  </p>
                ) : null}

                {child.status === "running" && (onSteerChild || onFollowUpChild) ? (
                  <div className="mt-2 flex items-center gap-1">
                    <input
                      type="text"
                      value={draft}
                      onChange={(e) =>
                        setSteerDraftByChild((prev) => ({
                          ...prev,
                          [child.child_id]: e.target.value,
                        }))
                      }
                      placeholder="Steer or follow up with subagent..."
                      aria-label={`Steer ${child.label || child.child_id}`}
                      className="min-w-0 flex-1 rounded border border-border bg-surface2 px-2 py-1 text-[11px] text-text placeholder:text-text-muted"
                    />
                    {onSteerChild ? (
                      <button
                        type="button"
                        disabled={!draft.trim()}
                        onClick={() => {
                          onSteerChild(child.child_id, draft.trim())
                          setSteerDraftByChild((prev) => ({ ...prev, [child.child_id]: "" }))
                        }}
                        className="inline-flex items-center gap-1 rounded bg-primary px-2 py-1 text-[11px] font-medium text-primary-foreground hover:bg-primaryStrong disabled:opacity-50"
                      >
                        <Send className="size-3" aria-hidden="true" />
                        Steer
                      </button>
                    ) : null}
                  </div>
                ) : null}
              </div>
            )
          })
        )}
      </div>

      {/* Survivor Git Worktrees (W08) */}
      <div className="space-y-2">
        <h3 className="text-[11px] font-semibold uppercase tracking-wide text-text-muted">
          Worktree Review ({worktrees.length})
        </h3>
        {worktrees.length === 0 ? (
          <p className="rounded-md border border-border bg-surface2/40 p-3 text-text-muted">
            No isolated Git worktrees active.
          </p>
        ) : (
          worktrees.map((wt) => (
            <div
              key={wt.worktree_id}
              data-testid={`worktree-card-${wt.worktree_id}`}
              className="rounded-lg border border-border bg-surface p-2.5"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 font-mono text-[11px] font-medium text-text">
                    <GitBranch className="size-3.5 text-primary" aria-hidden="true" />
                    <span className="truncate">{wt.branch_name}</span>
                  </div>
                  <div className="mt-0.5 text-[10px] text-text-muted">
                    Status: {wt.status} · Base: {wt.base_commit.slice(0, 8)}
                  </div>
                </div>
              </div>

              {wt.status === "failed_setup" ? (
                <div className="mt-2 flex items-start gap-1.5 rounded border border-danger/40 bg-surface2 p-2 text-[11px] text-danger">
                  <AlertTriangle className="mt-0.5 size-3.5 shrink-0" aria-hidden="true" />
                  <span>Worktree setup failed: {wt.error || "Check git repository state."}</span>
                </div>
              ) : null}

              {wt.patch ? (
                <pre className="mt-2 max-h-32 overflow-auto rounded border border-border bg-surface2 p-2 font-mono text-[10px] text-text">
                  {wt.patch}
                </pre>
              ) : null}

              <div className="mt-2 flex flex-wrap items-center justify-end gap-1.5">
                {onPreviewWorktreeDiff && wt.status === "active" ? (
                  <button
                    type="button"
                    onClick={() => onPreviewWorktreeDiff(wt.worktree_id)}
                    className="rounded border border-border bg-surface2 px-2 py-1 text-[11px] text-text hover:bg-surface"
                  >
                    View Diff
                  </button>
                ) : null}
                {onDiscardWorktree && wt.status !== "discarded" ? (
                  <button
                    type="button"
                    onClick={() => onDiscardWorktree(wt.worktree_id)}
                    className="inline-flex items-center gap-1 rounded border border-danger/40 px-2 py-1 text-[11px] text-danger hover:bg-surface2"
                  >
                    <Trash2 className="size-3" aria-hidden="true" />
                    Discard
                  </button>
                ) : null}
                {onApplyWorktree && wt.status === "active" ? (
                  confirmApplyWorktreeId === wt.worktree_id ? (
                    <button
                      type="button"
                      onClick={() => {
                        setConfirmApplyWorktreeId(null)
                        onApplyWorktree(wt.worktree_id, wt.base_commit)
                      }}
                      className="rounded bg-primary px-2.5 py-1 text-[11px] font-medium text-primary-foreground hover:bg-primaryStrong"
                    >
                      Confirm Apply
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmApplyWorktreeId(wt.worktree_id)}
                      className="rounded bg-primary px-2.5 py-1 text-[11px] font-medium text-primary-foreground hover:bg-primaryStrong"
                    >
                      Apply to Workspace
                    </button>
                  )
                ) : null}
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  )
}

export default WorkbenchFleetPanel
