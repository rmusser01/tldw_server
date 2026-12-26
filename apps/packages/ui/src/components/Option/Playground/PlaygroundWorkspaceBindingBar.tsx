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
  scratchPending?: boolean
  scratchUnavailable?: string
  scratchError?: string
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
  scratchPending = false,
  scratchUnavailable,
  scratchError,
  onStartScratch,
  onPromoteScratch,
  onToggleSourceStage,
  onToggleSendWithStagedContext,
  className,
}) => {
  const [sourceQuery, setSourceQuery] = useState("")
  const [promoteName, setPromoteName] = useState("")

  const selector = React.useRef<HTMLSelectElement>(null)
  const nameInput = React.useRef<HTMLInputElement>(null)
  const scratchButton = React.useRef<HTMLButtonElement>(null)
  const previousScratch = React.useRef(activeScratchId)

  React.useEffect(() => {
    if (scratchPending || previousScratch.current === activeScratchId) return
    previousScratch.current = activeScratchId
    setPromoteName("")
    // Follow the action only if its button disappeared while it had focus.
    if (scratchButton.current && !scratchButton.current.isConnected && document.activeElement === document.body) {
      const target = activeScratchId ? nameInput : selector
      target.current?.focus()
    }
    scratchButton.current = null
  }, [activeScratchId, scratchPending])

  const scratchAction = (submit: () => void) => ({
    disabled: !!scratchUnavailable,
    "aria-disabled": scratchPending || undefined,
    "aria-busy": scratchPending,
    onClick: (event: React.MouseEvent<HTMLButtonElement>) => {
      if (scratchPending || scratchUnavailable) return
      scratchButton.current = document.activeElement === event.currentTarget ? event.currentTarget : null
      submit()
    }
  })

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
        "flex flex-col gap-2.5 rounded-lg border border-border bg-surface p-3 text-caption text-text",
        className
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-body font-semibold text-text">
          <FolderGit2 className="size-4 shrink-0 text-primary" aria-hidden="true" />
          Workspace Binding
        </span>
        <span
          data-testid="workspace-binding-readiness"
          className="rounded-full border border-border bg-surface2 px-2 py-0.5 font-medium text-text"
        >
          {readinessLabel}
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-1.5">
        <select
          ref={selector}
          disabled={scratchPending}
          aria-label="Select workspace"
          value={activeWorkspaceId || ""}
          onChange={(e) => onSelectWorkspace?.(e.target.value || null)}
          className="min-h-8 min-w-0 max-w-full grow basis-40 rounded-lg border border-border bg-surface2 py-1 pl-2 pr-8 text-caption text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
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
            {...scratchAction(onStartScratch)}
            className="inline-flex min-h-8 items-center gap-1 rounded-lg border border-border bg-surface2 px-2 py-1 font-medium text-text hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <FolderPlus className="size-3.5 text-primary" aria-hidden="true" />
            Private Scratch
          </button>
        ) : null}
      </div>

      {activeScratchId && onPromoteScratch ? (
        <div className="flex flex-wrap items-center gap-1.5 rounded-md border border-border bg-surface2 p-2">
          <input
            type="text"
            ref={nameInput}
            readOnly={scratchPending}
            value={promoteName}
            onChange={(e) => setPromoteName(e.target.value)}
            placeholder="Name to promote scratch..."
            aria-label="Promoted workspace name"
            className="min-h-8 min-w-0 grow basis-36 rounded-lg border border-border bg-surface px-2 py-1 text-caption text-text placeholder:text-text-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          />
          <button
            type="button"
            {...scratchAction(() => onPromoteScratch(promoteName.trim() || "Promoted Scratch"))}
            className="inline-flex min-h-8 items-center gap-1 rounded-lg bg-primary px-2.5 py-1 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <Sparkles className="size-3" aria-hidden="true" />
            Promote
          </button>
        </div>
      ) : null}

      {scratchUnavailable ? (
        <div role="status" className="[overflow-wrap:anywhere]">{scratchUnavailable}</div>
      ) : scratchError ? (
        <div role="alert" className="text-danger [overflow-wrap:anywhere]">{scratchError}</div>
      ) : null}

      {/* Filterable Source Staging Browser (migrated from /chat-workspace) */}
      {sources.length > 0 ? (
        <div className="space-y-1.5 border-t border-border pt-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-text">
              Workspace Sources ({stagedCount}/{sources.length} staged)
            </span>
            {onToggleSendWithStagedContext ? (
              <label className="inline-flex min-h-7 cursor-pointer items-center gap-1 text-text-muted">
                <input
                  type="checkbox"
                  checked={sendWithStagedContext}
                  onChange={(e) => onToggleSendWithStagedContext(e.target.checked)}
                  className="shrink-0 focus-visible:ring-focus"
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
              className="min-h-8 w-full rounded-lg border border-border bg-surface2 py-1 pl-7 pr-2 text-caption text-text placeholder:text-text-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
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
                    "flex min-h-8 w-full items-center justify-between gap-2 rounded-lg border px-2 py-1 text-left transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus",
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
                  <span className="shrink-0 text-text-muted">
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
