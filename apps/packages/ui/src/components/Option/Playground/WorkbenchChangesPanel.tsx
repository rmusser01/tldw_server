import React, { useMemo, useState } from "react"
import {
  AlertTriangle,
  FileDiff as FileDiffIcon,
  MessageSquarePlus,
  RotateCcw,
} from "lucide-react"
import { parseDiff } from "@/components/Agent/DiffViewer"
import type { TurnDiffSnapshot } from "@/services/execution-host/execution-host-types"
import { cn } from "@/libs/utils"

export interface WorkbenchChangesPanelProps {
  turnDiffs: TurnDiffSnapshot[]
  onAddFeedback?: (params: {
    workspaceId: string
    attemptId: string
    filePath: string
    hunkIndex: number
    comment: string
  }) => Promise<void> | void
  onGuardedUndo?: (params: {
    workspaceId: string
    attemptId: string
    paths?: string[]
    expectedNewSha256ByPath: Record<string, string | null>
  }) => Promise<{ conflict?: boolean; conflictMessage?: string } | void> | void
}

/**
 * Zone 4 Changes Tab (W07): per-turn file list, unified diff inspection,
 * anchored hunk/line review feedback, and sha256-guarded Undo with 409 conflict banner.
 */
export const WorkbenchChangesPanel: React.FC<WorkbenchChangesPanelProps> = ({
  turnDiffs,
  onAddFeedback,
  onGuardedUndo,
}) => {
  const [selectedAttemptId, setSelectedAttemptId] = useState<string>(
    () => turnDiffs[0]?.attempt_id || ""
  )
  const [selectedFilePath, setSelectedFilePath] = useState<string>("")
  const [feedbackDraft, setFeedbackDraft] = useState("")
  const [feedbackHunkIndex, setFeedbackHunkIndex] = useState(0)
  const [conflictBanner, setConflictBanner] = useState<string | null>(null)
  const [undoBusy, setUndoBusy] = useState(false)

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
        <p className="text-body font-medium text-text">No turn file changes yet</p>
        <p>
          File edits made during an agent turn appear here with unified diffs,
          anchored feedback, and SHA-256 guarded undo.
        </p>
      </div>
    )
  }

  const fileFeedback = (activeDiff.feedback || []).filter(
    (fb) => !activeFile || fb.file_path === activeFile.path
  )

  const handleUndo = async (paths?: string[]) => {
    if (!onGuardedUndo) return
    setConflictBanner(null)
    setUndoBusy(true)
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
      if (res && res.conflict) {
        setConflictBanner(
          res.conflictMessage ||
            "File was modified since the turn completed (409 file_modified_since_turn). Review changes before undoing."
        )
      }
    } catch (err: unknown) {
      const apiErr = err as { status?: number; code?: string; message?: string }
      if (apiErr?.status === 409 || apiErr?.code === "file_modified_since_turn") {
        setConflictBanner(
          apiErr.message ||
            "File was modified since the turn completed (409 file_modified_since_turn)."
        )
      } else {
        setConflictBanner(apiErr?.message || "Failed to undo turn changes.")
      }
    } finally {
      setUndoBusy(false)
    }
  }

  const handleFeedbackSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!activeFile || !feedbackDraft.trim() || !onAddFeedback) return
    await onAddFeedback({
      workspaceId: activeDiff.workspace_id,
      attemptId: activeDiff.attempt_id,
      filePath: activeFile.path,
      hunkIndex: feedbackHunkIndex,
      comment: feedbackDraft.trim(),
    })
    setFeedbackDraft("")
  }

  return (
    <div data-testid="workbench-changes-panel" className="flex min-w-0 flex-col gap-3 p-3 text-caption text-text">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-2 text-body font-semibold text-text">
            <FileDiffIcon className="size-4 shrink-0 text-primary" aria-hidden="true" />
            Turn changes
          </span>
          {turnDiffs.length > 1 ? (
            <select
              aria-label="Select turn attempt"
              value={activeDiff.attempt_id}
              onChange={(e) => setSelectedAttemptId(e.target.value)}
              className="min-h-8 min-w-0 max-w-full rounded-md border border-border bg-surface2 py-1 pl-2 pr-8 text-caption text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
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
          disabled={undoBusy || activeDiff.reverted}
          onClick={() => void handleUndo()}
          className="inline-flex min-h-8 items-center gap-1 rounded-md border border-border bg-surface2 px-2.5 py-1 font-medium text-text hover:bg-surface focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RotateCcw className="size-3.5" aria-hidden="true" />
          {activeDiff.reverted ? "Reverted" : "Undo turn"}
        </button>
      </div>

      {conflictBanner ? (
        <div
          role="alert"
          data-testid="workbench-undo-conflict-banner"
          className="flex items-start gap-2 rounded-md border border-danger/50 bg-surface2 p-2.5 text-danger"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
          <span className="min-w-0 break-words">{conflictBanner}</span>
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
                "min-h-7 min-w-0 max-w-full break-words rounded-md border px-2 py-1 text-start font-mono transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus",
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
              disabled={undoBusy || activeFile.reverted}
              onClick={() => void handleUndo([activeFile.path])}
              className="min-h-7 rounded-md border border-border px-2 py-0.5 text-text-muted hover:bg-surface hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50"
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
                        onClick={() => setFeedbackHunkIndex(hIdx)}
                        className="min-h-7 rounded-md px-1 text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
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
              Anchored feedback ({activeFile.path} · hunk #{feedbackHunkIndex})
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            <input
              type="text"
              value={feedbackDraft}
              onChange={(e) => setFeedbackDraft(e.target.value)}
              placeholder="Leave feedback on this hunk..."
              aria-label="Hunk feedback comment"
              className="min-h-8 min-w-0 grow basis-36 rounded-md border border-border bg-surface2 px-2 py-1 text-caption text-text placeholder:text-text-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            />
            <button
              type="submit"
              disabled={!feedbackDraft.trim()}
              className="min-h-8 rounded-md bg-primary px-2.5 py-1 font-medium text-primary-foreground hover:bg-primaryStrong hover:text-primary-strong-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:opacity-50"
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
