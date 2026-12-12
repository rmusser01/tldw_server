import React, { useEffect, useMemo, useRef, useState } from "react"
import {
  AlertTriangle,
  Plus,
  ShieldCheck,
  Terminal as TerminalIcon,
  XCircle,
  Zap,
} from "lucide-react"
import { browserExecutionHost } from "@/services/execution-host/BrowserExecutionHostClient"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"
import type { ManagedTerminalSnapshot } from "@/services/execution-host/execution-host-types"
import { cn } from "@/libs/utils"

export interface WorkbenchTerminalPanelProps {
  workspaceId: string | null
  onCreateTerminal?: (workspaceId: string) => Promise<ManagedTerminalSnapshot | null> | void
  onCloseTerminal?: (workspaceId: string, terminalId: string) => Promise<{ cleanup_complete?: boolean; warning?: string | null } | void> | void
}

/**
 * Zone 4 Persistent Terminal Panel (W05-W06).
 *
 * Bound to BrowserExecutionHostClient + useAgentWorkbenchStore scrollback so
 * closing or switching Zone 4 tabs preserves live PTY process state & scrollback.
 * Uses ResizeObserver to refit cols/rows cleanly and distinguishes owner User CLI
 * from read-only Agent Shell output.
 */
export const WorkbenchTerminalPanel: React.FC<WorkbenchTerminalPanelProps> = ({
  workspaceId,
  onCreateTerminal,
  onCloseTerminal,
}) => {
  const terminalsById = useAgentWorkbenchStore((s) => s.terminalsById)
  const removeTerminal = useAgentWorkbenchStore((s) => s.removeTerminal)
  const upsertTerminal = useAgentWorkbenchStore((s) => s.upsertTerminal)

  const workspaceTerminals = useMemo(
    () =>
      Object.values(terminalsById).filter(
        (t) => !workspaceId || t.workspaceId === workspaceId
      ),
    [terminalsById, workspaceId]
  )

  const [selectedTerminalId, setSelectedTerminalId] = useState<string>(
    () => workspaceTerminals[0]?.terminalId || ""
  )
  const [commandInput, setCommandInput] = useState("")
  const [cleanupWarning, setCleanupWarning] = useState<string | null>(null)
  const containerRef = useRef<HTMLDivElement | null>(null)

  const activeTerminal = useMemo(
    () =>
      workspaceTerminals.find((t) => t.terminalId === selectedTerminalId) ||
      workspaceTerminals[0] ||
      null,
    [selectedTerminalId, workspaceTerminals]
  )

  // Subscribe to D3 host (observer-only detach on unmount -> PTY survives tab switches!)
  const ingestTerminalEvent = useAgentWorkbenchStore((s) => s.ingestTerminalEvent)
  useEffect(() => {
    if (!activeTerminal) return
    const detach = browserExecutionHost.attachTerminal(
      activeTerminal.workspaceId,
      activeTerminal.terminalId,
      (event) => {
        ingestTerminalEvent(event)
      },
      {
        fromSeq: activeTerminal.lastSeq,
        connectSocket: true,
        authorityLane: activeTerminal.authorityLane,
      }
    )
    return () => {
      detach()
    }
  }, [activeTerminal?.terminalId, activeTerminal?.workspaceId, ingestTerminalEvent])

  // ResizeObserver keeps PTY dimensions in sync with Zone 4 standard/wide panel width
  useEffect(() => {
    if (!activeTerminal || !containerRef.current || typeof ResizeObserver === "undefined") {
      return
    }
    const el = containerRef.current
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect
      if (!rect || rect.width <= 0 || rect.height <= 0) return
      const cols = Math.max(40, Math.floor(rect.width / 7.5))
      const rows = Math.max(10, Math.floor(rect.height / 18))
      browserExecutionHost.resizeTerminal(activeTerminal.terminalId, cols, rows)
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [activeTerminal?.terminalId])

  const handleSendInput = (e: React.FormEvent) => {
    e.preventDefault()
    if (!activeTerminal || activeTerminal.authorityLane !== "user_cli" || !commandInput) return
    browserExecutionHost.sendTerminalInput(activeTerminal.terminalId, `${commandInput}\r`)
    setCommandInput("")
  }

  const handleExplicitClose = async () => {
    if (!activeTerminal) return
    setCleanupWarning(null)
    browserExecutionHost.closeTerminal(activeTerminal.terminalId)
    if (onCloseTerminal) {
      const res = await onCloseTerminal(activeTerminal.workspaceId, activeTerminal.terminalId)
      if (res && res.cleanup_complete === false) {
        setCleanupWarning(
          res.warning || "Terminal process cleanup was incomplete; check running processes."
        )
        upsertTerminal({
          terminalId: activeTerminal.terminalId,
          workspaceId: activeTerminal.workspaceId,
          running: false,
          cleanupWarning: res.warning || "Cleanup incomplete",
        })
        return
      }
    }
    removeTerminal(activeTerminal.terminalId)
  }

  return (
    <div
      data-testid="workbench-terminal-panel"
      className="flex h-full min-h-0 min-w-0 flex-col gap-2 p-3 text-caption text-text"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-2 text-body font-semibold">
            <TerminalIcon className="size-4 shrink-0 text-primary" aria-hidden="true" />
            Persistent Terminal
          </span>
          {activeTerminal ? (
            <span
              data-testid="workbench-terminal-authority-badge"
              className="inline-flex items-center gap-1 rounded border border-border bg-surface2 px-1.5 py-0.5 font-medium"
            >
              <ShieldCheck className="size-3 shrink-0 text-primary" aria-hidden="true" />
              {activeTerminal.authorityLane === "user_cli"
                ? "User CLI (owner-only)"
                : "Agent Shell (read-only)"}
            </span>
          ) : null}
        </div>
        <div className="flex min-w-0 flex-wrap items-center gap-1.5">
          {workspaceId && onCreateTerminal ? (
            <button
              type="button"
              onClick={() => void onCreateTerminal(workspaceId)}
              className="inline-flex min-h-7 items-center gap-1 rounded-md border border-border bg-surface2 px-2 py-1 font-medium hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <Plus className="size-3 shrink-0" aria-hidden="true" />
              New Terminal
            </button>
          ) : null}
          {activeTerminal && activeTerminal.running ? (
            <>
              <button
                type="button"
                onClick={() =>
                  browserExecutionHost.sendTerminalSignal(activeTerminal.terminalId, "SIGINT")
                }
                className="inline-flex min-h-7 items-center gap-1 rounded-md border border-border px-2 py-1 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <Zap className="size-3 shrink-0" aria-hidden="true" />
                SIGINT
              </button>
              <button
                type="button"
                onClick={() => void handleExplicitClose()}
                className="inline-flex min-h-7 items-center gap-1 rounded-md border border-danger/40 px-2 py-1 font-medium text-danger hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <XCircle className="size-3 shrink-0" aria-hidden="true" />
                Close Terminal
              </button>
            </>
          ) : null}
        </div>
      </div>

      {cleanupWarning || activeTerminal?.cleanupWarning ? (
        <div
          role="alert"
          data-testid="workbench-terminal-cleanup-warning"
          className="flex items-start gap-2 rounded-md border border-warn/60 bg-surface2 p-2 text-warn"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
          <span className="min-w-0 break-words">{cleanupWarning || activeTerminal?.cleanupWarning}</span>
        </div>
      ) : null}

      {workspaceTerminals.length > 1 ? (
        <div className="flex flex-wrap gap-1">
          {workspaceTerminals.map((term) => (
            <button
              key={term.terminalId}
              type="button"
              onClick={() => setSelectedTerminalId(term.terminalId)}
              className={cn(
                "min-h-7 rounded border px-2 py-0.5 font-mono focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus",
                activeTerminal?.terminalId === term.terminalId
                  ? "border-primary bg-surface2 text-text"
                  : "border-border bg-surface text-text-muted"
              )}
            >
              {term.terminalId.slice(0, 10)} {term.running ? "●" : "○"}
            </button>
          ))}
        </div>
      ) : null}

      {!activeTerminal ? (
        <div
          data-testid="workbench-terminal-empty"
          className="flex flex-1 flex-col items-center justify-center gap-2 rounded-lg border border-border bg-surface2/50 p-6 text-center text-text-muted"
        >
          <TerminalIcon className="size-6" aria-hidden="true" />
          <p className="text-body font-medium text-text">No active terminal in this workspace</p>
          <p>
            {workspaceId
              ? "Start a persistent User CLI session; switching tabs keeps it running."
              : "Bind a Workspace or Private Scratch first to open a terminal."}
          </p>
        </div>
      ) : (
        <>
          <div
            ref={containerRef}
            data-testid="workbench-terminal-output"
            className="min-h-[200px] min-w-0 flex-1 overflow-auto rounded-lg border border-border bg-surface2 p-2.5 font-mono leading-normal text-text"
          >
            {activeTerminal.scrollback.length === 0 ? (
              <span className="text-text-muted">
                Connected ({activeTerminal.cols}×{activeTerminal.rows}) · Waiting for output...
              </span>
            ) : (
              <pre className="whitespace-pre-wrap break-words">
                {activeTerminal.scrollback.map((chunk) => chunk.data).join("")}
              </pre>
            )}
          </div>

          {activeTerminal.authorityLane === "user_cli" ? (
            <form onSubmit={handleSendInput} className="flex flex-wrap items-center gap-1.5">
              <input
                type="text"
                value={commandInput}
                disabled={!activeTerminal.running}
                onChange={(e) => setCommandInput(e.target.value)}
                placeholder="Type command and press Enter (owner User CLI)..."
                aria-label="Terminal command input"
                className="min-h-8 min-w-0 grow basis-36 rounded-md border border-border bg-surface2 px-2.5 py-1.5 font-mono text-caption text-text placeholder:text-text-muted focus:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={!activeTerminal.running || !commandInput}
                className="min-h-8 rounded-md bg-primary px-3 py-1.5 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50"
              >
                Run
              </button>
            </form>
          ) : (
            <p className="text-text-muted">
              Agent Shell streams are read-only here; open a User CLI terminal to run owner commands.
            </p>
          )}
        </>
      )}
    </div>
  )
}

export default WorkbenchTerminalPanel
