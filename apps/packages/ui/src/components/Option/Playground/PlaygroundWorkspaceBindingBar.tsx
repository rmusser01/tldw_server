import React, { useMemo, useState } from "react"
import {
  CheckSquare,
  FolderGit2,
  FolderPlus,
  Search,
  Sparkles,
  Square,
} from "lucide-react"
import { cn } from "@/libs/utils"

export interface WorkspaceOption {
  id: string
  name: string
  rootReady?: boolean
}

export interface WorkspaceSourceCandidate {
  id: string
  title: string
  sourceType?: string
  staged: boolean
}

export interface PlaygroundWorkspaceBindingBarProps {
  workspaces: WorkspaceOption[]
  activeWorkspaceId: string | null
  activeScratchId: string | null
  sources?: WorkspaceSourceCandidate[]
  sendWithStagedContext?: boolean
  onSelectWorkspace?: (workspaceId: string | null) => void
  onStartScratch?: () => void
  onPromoteScratch?: (workspaceName: string) => void
  onToggleSourceStage?: (sourceId: string) => void
  onToggleSendWithStagedContext?: (enabled: boolean) => void
  className?: string
}

/**
 * Compact Workspace & Private Scratch binding bar + filterable Source Browser (W01-W03).
 * Migrates `/chat-workspace` source staging & binding readiness into `/chat`'s calm Inspector.
 */
export const PlaygroundWorkspaceBindingBar: React.FC<PlaygroundWorkspaceBindingBarProps> = ({
  workspaces,
  activeWorkspaceId,
  activeScratchId,
  sources = [],
  sendWithStagedContext = true,
  onSelectWorkspace,
  onStartScratch,
  onPromoteScratch,
  onToggleSourceStage,
  onToggleSendWithStagedContext,
  className,
}) => {
  const [sourceQuery, setSourceQuery] = useState("")
  const [promoteName, setPromoteName] = useState("")

  const activeWorkspace = useMemo(
    () => workspaces.find((w) => w.id === activeWorkspaceId) || null,
    [workspaces, activeWorkspaceId]
  )

  const filteredSources = useMemo(() => {
    const q = sourceQuery.trim().toLowerCase()
    if (!q) return sources
    return sources.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        (s.sourceType || "").toLowerCase().includes(q)
    )
  }, [sourceQuery, sources])

  const stagedCount = sources.filter((s) => s.staged).length

  const readinessLabel = activeWorkspace
    ? activeWorkspace.rootReady === false
      ? "Root pending"
      : "Bound & ready"
    : activeScratchId
      ? "Private scratch"
      : "Unbound"

  return (
    <section
      data-testid="playground-workspace-binding-bar"
      aria-label="Workspace binding and staged sources"
      className={cn(
        "flex flex-col gap-2.5 rounded-lg border border-border bg-surface p-3 text-xs text-text",
        className
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 font-semibold text-text">
          <FolderGit2 className="size-4 text-primary" aria-hidden="true" />
          Workspace Binding
        </span>
        <span
          data-testid="workspace-binding-readiness"
          className="rounded-full border border-border bg-surface2 px-2 py-0.5 text-[10px] font-medium text-text"
        >
          {readinessLabel}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <select
          aria-label="Select workspace"
          value={activeWorkspaceId || ""}
          onChange={(e) => onSelectWorkspace?.(e.target.value || null)}
          className="min-w-0 flex-1 rounded-md border border-border bg-surface2 px-2 py-1 text-xs text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          <option value="">No workspace bound (calm chat)</option>
          {workspaces.map((ws) => (
            <option key={ws.id} value={ws.id}>
              {ws.name}
            </option>
          ))}
        </select>

        {onStartScratch && !activeScratchId ? (
          <button
            type="button"
            onClick={onStartScratch}
            className="inline-flex items-center gap-1 rounded-md border border-border bg-surface2 px-2 py-1 text-xs font-medium text-text hover:bg-surface"
          >
            <FolderPlus className="size-3.5 text-primary" aria-hidden="true" />
            Private Scratch
          </button>
        ) : null}
      </div>

      {activeScratchId && onPromoteScratch ? (
        <div className="flex items-center gap-1.5 rounded-md border border-border bg-surface2 p-2">
          <input
            type="text"
            value={promoteName}
            onChange={(e) => setPromoteName(e.target.value)}
            placeholder="Name to promote scratch..."
            aria-label="Promoted workspace name"
            className="min-w-0 flex-1 rounded border border-border bg-surface px-2 py-1 text-xs text-text"
          />
          <button
            type="button"
            onClick={() => {
              onPromoteScratch(promoteName.trim() || "Promoted Scratch")
              setPromoteName("")
            }}
            className="inline-flex items-center gap-1 rounded bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground hover:bg-primaryStrong"
          >
            <Sparkles className="size-3" aria-hidden="true" />
            Promote
          </button>
        </div>
      ) : null}

      {/* Filterable Source Staging Browser (migrated from /chat-workspace) */}
      {sources.length > 0 ? (
        <div className="space-y-1.5 border-t border-border pt-2">
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium text-text">
              Workspace Sources ({stagedCount}/{sources.length} staged)
            </span>
            {onToggleSendWithStagedContext ? (
              <label className="inline-flex cursor-pointer items-center gap-1 text-[11px] text-text-muted">
                <input
                  type="checkbox"
                  checked={sendWithStagedContext}
                  onChange={(e) => onToggleSendWithStagedContext(e.target.checked)}
                />
                <span>Send with staged context</span>
              </label>
            ) : null}
          </div>

          <div className="relative">
            <Search className="pointer-events-none absolute left-2 top-1/2 size-3.5 -translate-y-1/2 text-text-muted" aria-hidden="true" />
            <input
              type="search"
              value={sourceQuery}
              onChange={(e) => setSourceQuery(e.target.value)}
              placeholder="Filter workspace sources..."
              aria-label="Filter workspace sources"
              className="w-full rounded-md border border-border bg-surface2 py-1 pl-7 pr-2 text-xs text-text placeholder:text-text-muted"
            />
          </div>

          <ul className="max-h-36 space-y-1 overflow-y-auto">
            {filteredSources.map((src) => (
              <li key={src.id}>
                <button
                  type="button"
                  onClick={() => onToggleSourceStage?.(src.id)}
                  aria-pressed={src.staged}
                  className={cn(
                    "flex w-full items-center justify-between gap-2 rounded-md border px-2 py-1 text-left transition",
                    src.staged
                      ? "border-primary/50 bg-surface2 text-text"
                      : "border-border bg-surface text-text-muted hover:text-text"
                  )}
                >
                  <span className="flex min-w-0 items-center gap-1.5">
                    {src.staged ? (
                      <CheckSquare className="size-3.5 shrink-0 text-primary" aria-hidden="true" />
                    ) : (
                      <Square className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
                    )}
                    <span className="truncate">{src.title}</span>
                  </span>
                  <span className="shrink-0 text-[10px] text-text-muted">
                    {src.staged ? "Staged" : "Stage"}
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  )
}

export default PlaygroundWorkspaceBindingBar
