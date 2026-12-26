import React, { useMemo, useState } from "react"
import {
  AlertTriangle,
  FileDiff as FileDiffIcon,
  MessageSquarePlus,
  RotateCcw,
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { describeUndoRequestError, formatServerRequestErrorToast } from "@/utils/server-error-message"
import { getStructuredApiErrorCode } from "@/services/tldw/api-error"
import { parseDiff } from "@/components/Agent/DiffViewer"
import type { TurnDiffSnapshot } from "@/services/execution-host/execution-host-types"
import { cn } from "@/libs/utils"

type WriteResult = { refreshFailed?: boolean }
type Draft = { comment: string; hunk: number }
type Notice = { target: string; error: boolean; text: string }

export interface WorkbenchChangesPanelProps {
  disconnected?: boolean
  turnDiffs: TurnDiffSnapshot[]
  onAddFeedback?: (params: {
    workspaceId: string
    attemptId: string
    filePath: string
    hunkIndex: number
    comment: string
  }) => Promise<WriteResult | void> | void
  onGuardedUndo?: (params: {
    workspaceId: string
    attemptId: string
    paths?: string[]
    expectedNewSha256ByPath: Record<string, string | null>
  }) => Promise<(WriteResult & { conflict?: boolean; conflictMessage?: string }) | void> | void
}

/**
 * Zone 4 Changes Tab (W07): per-turn file list, unified diff inspection,
 * anchored hunk/line review feedback, and sha256-guarded Undo with 409 conflict banner.
 */
export const WorkbenchChangesPanel: React.FC<WorkbenchChangesPanelProps> = ({
  turnDiffs,
  disconnected = false,
  onAddFeedback,
  onGuardedUndo,
}) => {
  const [selectedAttemptId, setSelectedAttemptId] = useState<string>(
    () => turnDiffs[0]?.attempt_id || ""
  )
  const [selectedFilePath, setSelectedFilePath] = useState<string>("")
  const { t } = useTranslation(["playground", "common"])
  const [drafts, setDrafts] = useState<Record<string, Draft>>({})
  const [notice, setNotice] = useState<Notice | null>(null)
  const [pending, setPending] = useState<{ target: string; action: "undo" | "comment" } | null>(null)

  const activeDiff = useMemo(
    () =>
      turnDiffs.find((d) => d.attempt_id === selectedAttemptId) || turnDiffs[0] || null,
    [selectedAttemptId, turnDiffs]
  )

  const activeFile = useMemo(() => {
    if (!activeDiff || activeDiff.files.length === 0) return null
    return (
      activeDiff.files.find((f) => f.path === selectedFilePath) || activeDiff.files[0]
    )
  }, [activeDiff, selectedFilePath])

  const parsedPatch = useMemo(() => {
    if (!activeFile?.patch) return []
    try {
      return parseDiff(activeFile.patch)
    } catch {
      return []
    }
  }, [activeFile])

  if (!activeDiff) {
    return (
      <div
        data-testid="workbench-changes-empty"
        className="flex flex-col items-center justify-center gap-2 p-6 text-center text-caption text-text-muted"
      >
        <FileDiffIcon className="size-6 text-text-muted" aria-hidden="true" />
        <p className="text-body font-medium text-text">{t("playground:turnChanges.empty", "No file changes yet")}</p>
        <p>
          {t("playground:turnChanges.emptyHint", "When the agent edits a file, you can review the changes here, leave comments or undo the edits.")}
        </p>
      </div>
    )
  }

  const fileFeedback = (activeDiff.feedback || []).filter(
    (fb) => !activeFile || fb.file_path === activeFile.path
  )

  const turnKey = JSON.stringify([activeDiff.workspace_id, activeDiff.attempt_id, activeDiff.id])
  const fileKey = JSON.stringify([turnKey, activeFile?.path])
  const draft = drafts[fileKey] ?? { comment: "", hunk: 0 }
  const updateDraft = (change: Partial<Draft>) =>
    setDrafts(current => ({ ...current, [fileKey]: { ...draft, ...change } }))
  const visible = notice?.target === turnKey || notice?.target === fileKey ? notice : null
  const unavailable = disconnected || pending !== null

  const handleUndo = async (paths?: string[]) => {
    if (!onGuardedUndo || unavailable) return
    const target = paths ? fileKey : turnKey
    setNotice(null)
    setPending({ target, action: "undo" })
    const conflict = () => setNotice({
      target, error: true,
      text: t("playground:turnChanges.conflict", "A file changed after the agent finished. Review the latest changes before undoing.")
    })
    try {
      const targetFiles = paths
        ? activeDiff.files.filter((f) => paths.includes(f.path))
        : activeDiff.files
      const expectedMap: Record<string, string | null> = {}
      for (const f of targetFiles) {
        expectedMap[f.path] = f.new_sha256
      }
      const res = await onGuardedUndo({
        workspaceId: activeDiff.workspace_id,
        attemptId: activeDiff.attempt_id,
        paths,
        expectedNewSha256ByPath: expectedMap,
      })
      if (res && res.conflict) return conflict()
      setNotice({
        target, error: false,
        text: res && res.refreshFailed
          ? t("playground:turnChanges.undoRefresh", "Undo completed, but the file list could not refresh. Check the files before continuing.")
          : t("playground:turnChanges.undone", "Undo completed.")
      })
    } catch (error) {
      if ((error as { status?: number })?.status === 409 || getStructuredApiErrorCode(error) === "file_modified_since_turn") {
        conflict()
      } else {
        setNotice({ target, error: true, text: describeUndoRequestError(error, t) })
      }
    } finally {
      setPending(null)
    }
  }

  const handleFeedbackSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!activeFile || !draft.comment.trim() || !onAddFeedback || unavailable) return
    setNotice(null)
    setPending({ target: fileKey, action: "comment" })
    try {
      const result = await onAddFeedback({
        workspaceId: activeDiff.workspace_id,
        attemptId: activeDiff.attempt_id,
        filePath: activeFile.path,
        hunkIndex: draft.hunk,
        comment: draft.comment.trim(),
      })
      setDrafts(current => {
        if (current[fileKey] !== draft) return current
        const next = { ...current }
        delete next[fileKey]
        return next
      })
      setNotice({
        target: fileKey, error: false,
        text: result && result.refreshFailed
          ? t("playground:turnChanges.commentRefresh", "Comment saved, but the list could not refresh. Check the comments before posting again.")
          : t("playground:turnChanges.commented", "Comment saved.")
      })
    } catch (error) {
      const summary = t("playground:turnChanges.commentFailed", "Could not confirm the comment. Your draft is still here.")
      setNotice({ target: fileKey, error: true, text: formatServerRequestErrorToast(error, summary, t) })
    } finally {
      setPending(null)
    }
  }

  return (
    <div data-testid="workbench-changes-panel" className="flex min-w-0 flex-col gap-3 p-3 text-caption text-text">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-2 text-body font-semibold text-text">
            <FileDiffIcon className="size-4 shrink-0 text-primary" aria-hidden="true" />
            {t("playground:turnChanges.title", "File changes")}
          </span>
          {turnDiffs.length > 1 ? (
            <select
              aria-label={t("playground:turnChanges.selectAttempt", "Choose an attempt")}
              value={activeDiff.attempt_id}
              onChange={(e) => setSelectedAttemptId(e.target.value)}
              className="min-h-8 min-w-0 max-w-full rounded-lg border border-border bg-surface2 py-1 pl-2 pr-8 text-caption text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {turnDiffs.map((d) => (
                <option key={d.attempt_id} value={d.attempt_id}>
                  Attempt {d.attempt_id.slice(0, 10)}
                </option>
              ))}
            </select>
          ) : null}
        </div>
        <button
          type="button"
          disabled={!onGuardedUndo || disconnected || activeDiff.reverted}
          aria-disabled={pending ? true : undefined}
          aria-busy={pending?.target === turnKey || undefined}
          onClick={() => void handleUndo()}
          className="inline-flex min-h-8 items-center gap-1 rounded-lg border border-border bg-surface2 px-2.5 py-1 font-medium text-text hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50 aria-disabled:opacity-50"
        >
          <RotateCcw className="size-3.5" aria-hidden="true" />
          {activeDiff.reverted ? t("playground:turnChanges.reverted", "Reverted") : t("playground:turnChanges.undoAll", "Undo edits from this attempt")}
        </button>
      </div>

      <div role="status" className="empty:sr-only [overflow-wrap:anywhere]">
        {disconnected
          ? t("playground:turnChanges.disconnected", "Connect to the server to undo changes or post comments.")
          : visible && !visible.error ? visible.text : null}
      </div>
      {visible?.error ? (
        <div
          role="alert"
          data-testid="workbench-undo-conflict-banner"
          className="flex items-start gap-2 rounded-md border border-danger/50 bg-surface2 p-2.5 text-danger"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
          <span className="min-w-0 [overflow-wrap:anywhere]">{visible.text}</span>
        </div>
      ) : null}

      <div className="flex flex-wrap gap-1.5">
        {activeDiff.files.map((file) => {
          const active = activeFile?.path === file.path
          return (
            <button
              key={file.path}
              type="button"
              onClick={() => setSelectedFilePath(file.path)}
              className={cn(
                "min-h-7 min-w-0 max-w-full break-words rounded-lg border px-2 py-1 text-start font-mono transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus",
                active
                  ? "border-primary bg-surface2 font-medium text-text"
                  : "border-border bg-surface text-text-muted hover:text-text"
              )}
            >
              {file.path}
              {file.reverted ? " (reverted)" : ""}
            </button>
          )
        })}
      </div>

      {activeFile ? (
        <div className="min-w-0 rounded-lg border border-border bg-surface2/60">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-2.5 py-1.5">
            <code className="min-w-0 max-w-full break-words font-mono font-medium text-text">
              {activeFile.path}
            </code>
            <button
              type="button"
              disabled={!onGuardedUndo || disconnected || activeFile.reverted}
              aria-disabled={pending ? true : undefined}
              aria-busy={(pending?.target === fileKey && pending.action === "undo") || undefined}
              onClick={() => void handleUndo([activeFile.path])}
              className="min-h-7 rounded-lg border border-border px-2 py-0.5 text-text-muted hover:bg-surface hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50 aria-disabled:opacity-50"
            >
              Undo file
            </button>
          </div>
          <div className="max-h-64 overflow-auto p-2 font-mono leading-relaxed">
            {parsedPatch.length > 0 ? (
              parsedPatch.map((pf) =>
                pf.hunks.map((hunk, hIdx) => (
                  <div key={hunk.id} className="mb-2">
                    <div className="mb-0.5 flex flex-wrap items-center justify-between gap-1.5 rounded bg-surface px-1.5 py-0.5 text-text-muted">
                      <span>
                        @@ -{hunk.oldStart},{hunk.oldCount} +{hunk.newStart},{hunk.newCount} @@
                      </span>
                      <button
                        type="button"
                        onClick={() => updateDraft({ hunk: hIdx })}
                        className="min-h-7 rounded-lg px-1 text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      >
                        Anchor hunk #{hIdx}
                      </button>
                    </div>
                    {hunk.lines.map((line, lIdx) => (
                      <div
                        key={lIdx}
                        className={cn(
                          "whitespace-pre-wrap break-words px-1.5",
                          line.type === "add" && "bg-primary/10 text-text",
                          line.type === "remove" && "bg-danger/10 text-danger"
                        )}
                      >
                        {line.type === "add" ? "+" : line.type === "remove" ? "-" : " "}
                        {line.content}
                      </div>
                    ))}
                  </div>
                ))
              )
            ) : (
              <pre className="whitespace-pre-wrap break-words text-text">{activeFile.patch || "(no diff lines)"}</pre>
            )}
          </div>
        </div>
      ) : null}

      {activeFile && onAddFeedback ? (
        <form onSubmit={handleFeedbackSubmit} className="flex flex-col gap-1.5 rounded-lg border border-border bg-surface p-2.5">
          <div className="flex items-start gap-1 font-medium text-text">
            <MessageSquarePlus className="mt-0.5 size-3.5 shrink-0 text-primary" aria-hidden="true" />
            <span className="min-w-0 break-words">
              Anchored feedback ({activeFile.path} · hunk #{draft.hunk})
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <input
              type="text"
              value={draft.comment}
              onChange={(e) => updateDraft({ comment: e.target.value })}
              placeholder="Leave feedback on this hunk..."
              aria-label="Hunk feedback comment"
              className="min-h-8 min-w-0 grow basis-36 rounded-lg border border-border bg-surface2 px-2 py-1 text-caption text-text placeholder:text-text-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            />
            <button
              type="submit"
              disabled={disconnected || !draft.comment.trim()}
              aria-disabled={pending ? true : undefined}
              aria-busy={(pending?.target === fileKey && pending.action === "comment") || undefined}
              className="min-h-8 rounded-lg bg-primary px-2.5 py-1 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50 aria-disabled:opacity-50"
            >
              Comment
            </button>
          </div>
          {fileFeedback.length > 0 ? (
            <ul className="mt-1 space-y-1">
              {fileFeedback.map((fb) => (
                <li
                  key={fb.id}
                  className="break-words rounded border border-border bg-surface2 px-2 py-1 text-text"
                >
                  <span className="font-mono text-text-muted">
                    hunk #{fb.hunk_index}:{" "}
                  </span>
                  {fb.comment}
                </li>
              ))}
            </ul>
          ) : null}
        </form>
      ) : null}
    </div>
  )
}

export default WorkbenchChangesPanel
