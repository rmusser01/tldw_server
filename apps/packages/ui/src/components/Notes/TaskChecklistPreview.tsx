import React from "react"
import { Tooltip } from "antd"
import { useTranslation } from "react-i18next"
import type { NoteTask, NoteTaskStatus } from "@/services/notes-tasks"
import {
  getNextTaskStatus,
  parseChecklistItems,
  stripChecklistMetadataForLabel,
  type ParsedChecklistItem
} from "@/components/Notes/task-markdown"

export type TaskChecklistTogglePayload = {
  item: ParsedChecklistItem
  task?: NoteTask
  lineNumber: number
  checked: boolean
  nextStatus: NoteTaskStatus
}

export interface TaskChecklistPreviewProps {
  content: string
  tasks?: NoteTask[]
  isDirty?: boolean
  disabled?: boolean
  compact?: boolean
  onToggleLocal?: (payload: TaskChecklistTogglePayload) => void
  onToggleTaskStatus?: (payload: TaskChecklistTogglePayload) => void
}

const PROJECTION_LABELS: Partial<Record<NoteTask["projection_status"], string>> = {
  ambiguous: "Ambiguous",
  unlinked: "Unlinked",
  deleted: "Deleted"
}

const taskLineNumber = (task: NoteTask): number | null => {
  const lineNumber = Number(task.projection?.line_number)
  return Number.isFinite(lineNumber) && lineNumber > 0 ? Math.trunc(lineNumber) : null
}

export const buildTaskLineMap = (tasks: NoteTask[]): Map<number, NoteTask> => {
  const out = new Map<number, NoteTask>()
  for (const task of tasks) {
    const lineNumber = taskLineNumber(task)
    if (lineNumber == null || out.has(lineNumber)) continue
    out.set(lineNumber, task)
  }
  return out
}

/**
 * How a task checkbox toggles, wherever it is drawn: the payload, and whether
 * it goes to the local Markdown toggle or the server status toggle. A clean
 * note's line with no projected task cannot toggle yet (`target` is null).
 * A dirty note's state is its unsaved Markdown: the task keeps its saved
 * status (and line) until the note is saved and reconciled.
 */
export const resolveTaskToggle = (
  item: ParsedChecklistItem,
  task: NoteTask | undefined,
  isDirty: boolean
): { payload: TaskChecklistTogglePayload; target: "local" | "status" | null } => {
  const checked = task && !isDirty ? task.status === "done" : item.checked
  return {
    payload: {
      item,
      task,
      lineNumber: item.lineNumber,
      checked,
      nextStatus: getNextTaskStatus(checked)
    },
    target: isDirty ? "local" : task ? "status" : null
  }
}

const TaskChecklistPreview: React.FC<TaskChecklistPreviewProps> = ({
  content,
  tasks = [],
  isDirty = false,
  disabled = false,
  compact = false,
  onToggleLocal,
  onToggleTaskStatus
}) => {
  const { t } = useTranslation(["option"])
  const items = React.useMemo(() => parseChecklistItems(content), [content])
  const taskByLine = React.useMemo(() => buildTaskLineMap(tasks), [tasks])

  if (items.length === 0) return null

  return (
    <div
      className={`notes-task-checklist-preview rounded-lg border border-border bg-surface p-2.5${
        compact ? " is-compact p-2" : ""
      }`}
    >
      <ul className="notes-task-checklist-preview__list m-0 list-none space-y-1.5 p-0">
        {items.map((item) => {
          const task = taskByLine.get(item.lineNumber)
          const { payload, target } = resolveTaskToggle(item, task, isDirty)
          const { checked } = payload
          const label = stripChecklistMetadataForLabel(task?.text || item.text)
          const projectionLabel = task?.projection_status
            ? PROJECTION_LABELS[task.projection_status]
            : null
          const unprojectedClean = target === null
          const toggleDisabled = disabled || unprojectedClean
          const meta = task?.metadata

          const row = (
            <label
              className={`notes-task-checklist-preview__row flex min-w-0 flex-1 items-start gap-2 text-sm text-text ${
                toggleDisabled ? "cursor-not-allowed opacity-70" : "cursor-pointer"
              }`}
            >
              <input
                type="checkbox"
                checked={checked}
                disabled={toggleDisabled}
                className="mt-0.5 h-4 w-4 shrink-0 rounded border-border accent-primary"
                aria-label={label ? `Task: ${label}` : `Task on line ${item.lineNumber}`}
                onChange={() => {
                  if (target === "local") onToggleLocal?.(payload)
                  else if (target === "status") onToggleTaskStatus?.(payload)
                }}
              />
              <span
                className={`notes-task-checklist-preview__text break-words leading-snug ${
                  checked ? "line-through text-text-muted" : "text-text"
                }`}
              >
                {label || item.text}
              </span>
            </label>
          )

          return (
            <li
              key={`${item.lineNumber}:${item.rawLine}`}
              className="notes-task-checklist-preview__item flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/60 bg-surface2 px-2.5 py-1.5"
            >
              {unprojectedClean ? (
                <Tooltip
                  title={t("option:notesSearch.taskUnprojectedDisabledHint", {
                    defaultValue: "Save or reconcile this note to sync this checklist item as a task."
                  })}
                >
                  {row}
                </Tooltip>
              ) : (
                row
              )}
              <span
                className="notes-task-checklist-preview__badges flex flex-wrap items-center gap-1 text-caption font-medium"
                aria-live="polite"
              >
                {meta?.due_date ? (
                  <span className="notes-task-checklist-preview__badge rounded-full border border-border bg-surface px-1.5 py-0.5 text-text-muted">
                    {t("option:notesSearch.taskDueBadge", {
                      defaultValue: "Due {{date}}",
                      date: meta.due_date
                    })}
                  </span>
                ) : null}
                {meta?.priority ? (
                  <span className="notes-task-checklist-preview__badge rounded-full border border-primary/30 bg-primary/10 px-1.5 py-0.5 text-primary">
                    {meta.priority}
                  </span>
                ) : null}
                {meta?.estimate ? (
                  <span className="notes-task-checklist-preview__badge rounded-full border border-border bg-surface px-1.5 py-0.5 text-text-muted">
                    {meta.estimate}
                  </span>
                ) : null}
                {projectionLabel ? (
                  <span className="notes-task-checklist-preview__badge rounded-full border border-warn/40 bg-warn/10 px-1.5 py-0.5 text-warn">
                    {projectionLabel}
                  </span>
                ) : null}
                {item.hasChildContent ? (
                  <span className="notes-task-checklist-preview__badge rounded-full border border-border bg-surface px-1.5 py-0.5 text-text-muted">
                    {t("option:notesSearch.taskHasDetailsBadge", { defaultValue: "Has details" })}
                  </span>
                ) : null}
              </span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

export default TaskChecklistPreview
