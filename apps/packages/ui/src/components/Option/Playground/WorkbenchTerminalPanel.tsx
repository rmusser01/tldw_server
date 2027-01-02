import React, { useEffect, useMemo, useRef, useState } from "react"
import {
  AlertTriangle,
  Plus,
  ShieldCheck,
  Terminal as TerminalIcon,
  XCircle,
  Zap,
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"
import { browserExecutionHost } from "@/services/execution-host/BrowserExecutionHostClient"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"
import type { ManagedTerminalSnapshot } from "@/services/execution-host/execution-host-types"
import { cn } from "@/libs/utils"

export interface WorkbenchTerminalPanelProps {
  workspaceId: string | null
  disconnected?: boolean
  listing?: boolean
  listFailure?: { error: unknown; retry: () => void }
  onCreateTerminal?: (workspaceId: string) => Promise<ManagedTerminalSnapshot | null> | void
  onCloseTerminal?: (workspaceId: string, terminalId: string) => Promise<{ closed?: boolean; cleanup_complete?: boolean; warning?: string | null } | void> | void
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
  disconnected = false,
  listing = false,
  listFailure,
  onCreateTerminal,
  onCloseTerminal,
}) => {
  const { t } = useTranslation(["playground", "common"])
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
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const [pending, setPending] = useState<"create" | "close" | null>(null)
  const [notice, setNotice] = useState<{ terminalId?: string; error: boolean; text: string } | null>(null)
  const createRef = useRef<HTMLButtonElement>(null)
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

  const terminalId = activeTerminal?.terminalId
  const commandInput = terminalId ? drafts[terminalId] ?? "" : ""
  const unavailable = disconnected || listing || !!pending
  const visible = !notice?.terminalId || notice.terminalId === terminalId ? notice : null
  const cleanup = t("playground:terminalPanel.cleanup", "Terminal closed, but some processes may still be running. Check running processes.")
  const warning = visible?.error ? visible.text : activeTerminal?.cleanupWarning ? cleanup : null
  const status = workspaceId && disconnected
    ? t("playground:terminalPanel.disconnected", "Connect to the server to manage terminals.")
    : listing ? t("playground:terminalPanel.loading", "Loading terminals…")
    : visible && !visible.error ? visible.text : null

  const handleCreate = async () => {
    if (unavailable || !workspaceId || !onCreateTerminal) return
    setPending("create")
    setNotice(null)
    try {
      const created = await onCreateTerminal(workspaceId)
      if (!created) throw new Error("Missing terminal")
      setSelectedTerminalId(created.terminalId)
      setNotice({ terminalId: created.terminalId, error: false, text: t("playground:terminalPanel.created", "Terminal created.") })
    } catch (error) {
      const summary = t("playground:terminalPanel.createFailed", "Could not confirm terminal creation.")
      setNotice({ error: true, text: formatServerRequestErrorToast(error, summary, t, "reviewTerminals", { connectionRecovery: "reviewTerminals" }) })
    } finally {
      setPending(null)
    }
  }

  const send = (action: "input" | "interrupt") => {
    if (!terminalId || !activeTerminal?.running || disconnected || pending === "close") return
    if (action === "input" && (activeTerminal.authorityLane !== "user_cli" || !commandInput)) return
    try {
      const sent = action === "input"
        ? browserExecutionHost.sendTerminalInput(terminalId, commandInput + "\r")
        : browserExecutionHost.sendTerminalSignal(terminalId, "SIGINT")
      if (sent) {
        if (action === "input") setDrafts(current => ({ ...current, [terminalId]: "" }))
        setNotice(null)
        return
      }
    } catch {
      // A socket can close between checking readiness and sending.
    }
    setNotice({ terminalId, error: true, text: action === "input"
      ? t("playground:terminalPanel.inputFailed", "Command not sent. Check the terminal connection and try again.")
      : t("playground:terminalPanel.interruptFailed", "Interrupt not sent. Check the terminal connection and try again.")
    })
  }

  const handleExplicitClose = async (trigger: HTMLButtonElement) => {
    if (unavailable || !activeTerminal || !terminalId) return
    setPending("close")
    setNotice(null)
    try {
      const res = await onCloseTerminal?.(activeTerminal.workspaceId, terminalId)
      if (onCloseTerminal && (!res || res.closed === false)) throw new Error("Unconfirmed close")
      if (document.activeElement === trigger) createRef.current?.focus({ preventScroll: true })
      browserExecutionHost.closeTerminal(terminalId)
      if (res && res.cleanup_complete === false) {
        upsertTerminal({ terminalId, workspaceId: activeTerminal.workspaceId, running: false, cleanupWarning: cleanup })
        return
      }
      removeTerminal(terminalId)
      setDrafts(current => {
        const next = { ...current }
        delete next[terminalId]
        return next
      })
      setNotice({ error: false, text: t("playground:terminalPanel.closed", "Terminal closed.") })
    } catch (error) {
      const summary = t("playground:terminalPanel.closeFailed", "Could not confirm that the terminal closed.")
      setNotice({ terminalId, error: true, text: formatServerRequestErrorToast(error, summary, t) })
    } finally {
      setPending(null)
    }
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
              disabled={disconnected || listing}
              aria-disabled={pending ? true : undefined}
              ref={createRef}
              aria-busy={pending === "create" || undefined}
              onClick={() => void handleCreate()}
              className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-border bg-surface2 px-2 py-1 font-medium hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <Plus className="size-3 shrink-0" aria-hidden="true" />
              New Terminal
            </button>
          ) : null}
          {activeTerminal && activeTerminal.running ? (
            <>
              <button
                type="button"
                disabled={disconnected || pending === "close"}
                onClick={() => send("interrupt")}
                className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-border px-2 py-1 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <Zap className="size-3 shrink-0" aria-hidden="true" />
                SIGINT
              </button>
              <button
                type="button"
                disabled={disconnected || listing}
                aria-disabled={pending ? true : undefined}
                aria-busy={pending === "close" || undefined}
                onClick={event => void handleExplicitClose(event.currentTarget)}
                className="inline-flex min-h-7 items-center gap-1 rounded-lg border border-danger/40 px-2 py-1 font-medium text-danger hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                <XCircle className="size-3 shrink-0" aria-hidden="true" />
                Close Terminal
              </button>
            </>
          ) : null}
        </div>
      </div>

      <div role="status" className="empty:sr-only [overflow-wrap:anywhere]">{status}</div>
      {listFailure && (
        <div className="flex flex-wrap items-center gap-2">
          <p role="alert" className="text-danger [overflow-wrap:anywhere]">
            {formatServerRequestErrorToast(listFailure.error, t("playground:terminalPanel.listFailed", "Could not load terminals."), t)}
          </p>
          <button type="button" className="min-h-8 rounded-lg border border-border px-2" onClick={listFailure.retry}>
            {t("common:retry", "Retry")}
          </button>
        </div>
      )}
      {warning ? (
        <div
          role="alert"
          data-testid="workbench-terminal-cleanup-warning"
          className="flex items-start gap-2 rounded-md border border-warn/60 bg-surface2 p-2 text-warn"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
          <span className="min-w-0 break-words">{warning}</span>
        </div>
      ) : null}

      {workspaceTerminals.length > 1 ? (
        <div className="flex flex-wrap gap-1">
          {workspaceTerminals.map((term) => (
            <button
              key={term.terminalId}
              type="button"
              aria-pressed={terminalId === term.terminalId}
              onClick={() => setSelectedTerminalId(term.terminalId)}
              className={cn(
                "min-h-7 rounded-lg border px-2 py-0.5 font-mono focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus",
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

      {!activeTerminal && !listing && !listFailure && !(workspaceId && disconnected) && (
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
      )}
      {activeTerminal && (
        <>
          <div
            ref={containerRef}
            data-testid="workbench-terminal-output"
            className="min-h-[200px] min-w-0 flex-1 overflow-auto rounded-lg border border-border bg-surface2 p-2.5 font-mono leading-normal text-text"
          >
            {activeTerminal.scrollback.length === 0 ? (
              <span className="text-text-muted">
                {activeTerminal.running
                  ? t("playground:terminalPanel.waiting", "Waiting for output…")
                  : t("playground:terminalPanel.stopped", "Terminal stopped.")}
              </span>
            ) : (
              <pre className="whitespace-pre-wrap break-words">
                {activeTerminal.scrollback.map((chunk) => chunk.data).join("")}
              </pre>
            )}
          </div>

          {activeTerminal.authorityLane === "user_cli" ? (
            <form onSubmit={(event) => { event.preventDefault(); send("input") }} className="flex flex-wrap items-center gap-1.5">
              <input
                type="text"
                value={commandInput}
                disabled={disconnected || pending === "close" || !activeTerminal.running}
                onChange={(event) => {
                  const value = event.target.value
                  setDrafts(current => ({ ...current, [activeTerminal.terminalId]: value }))
                }}
                placeholder="Type command and press Enter (owner User CLI)..."
                aria-label="Terminal command input"
                className="min-h-8 min-w-0 grow basis-36 rounded-lg border border-border bg-surface2 px-2.5 py-1.5 font-mono text-caption text-text placeholder:text-text-muted focus:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={disconnected || pending === "close" || !activeTerminal.running || !commandInput}
                className="min-h-8 rounded-lg bg-primary px-3 py-1.5 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50"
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
