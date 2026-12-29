import React from "react"
import { useQuery } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { listTasks, type NoteTask } from "@/services/notes-tasks"
import type { NotesRecentOpenedEntry } from "@/services/settings/ui-settings"

export type DueCounts = { overdue: number; dueToday: number }

/** Local calendar date as YYYY-MM-DD (not UTC, which is wrong for part of every day). */
export const localDateString = (now: Date = new Date()): string =>
  `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`

/** Counts open tasks due before / on `today` (local YYYY-MM-DD), by the date part of due_date. */
export const summarizeDueTasks = (tasks: NoteTask[], today: string): DueCounts => {
  const counts: DueCounts = { overdue: 0, dueToday: 0 }
  for (const task of tasks) {
    if (task.status !== "open") continue
    const due = task.metadata?.due_date?.slice(0, 10)
    if (!due || !/^\d{4}-\d{2}-\d{2}$/.test(due)) continue
    if (due < today) counts.overdue += 1
    else if (due === today) counts.dueToday += 1
  }
  return counts
}

export interface NotesResumeBlockProps {
  lastNote: NotesRecentOpenedEntry | null
  dueCounts: DueCounts
  onOpenNote: (id: string) => void
  onOpenTasks: () => void
}

/** 44 px touch targets below the sm breakpoint, like the other Notes controls. */
export const RESUME_TOUCH_TARGET_CLASS = "inline-flex min-h-[44px] items-center sm:min-h-0"

const buttonClass =
  `${RESUME_TOUCH_TARGET_CLASS} pointer-events-auto rounded text-text-muted underline-offset-2 hover:text-text hover:underline focus-visible:outline focus-visible:outline-2 focus-visible:outline-primary`

export const NotesResumeBlock: React.FC<NotesResumeBlockProps> = ({
  lastNote,
  dueCounts,
  onOpenNote,
  onOpenTasks
}) => {
  const { t } = useTranslation(["option"])
  const canContinue = Boolean(lastNote?.id)
  const dueTotal = dueCounts.overdue + dueCounts.dueToday
  if (!canContinue && dueTotal === 0) return null
  const parts: string[] = []
  if (dueCounts.overdue > 0) {
    parts.push(
      t("option:notesSearch.resumeOverdue", { defaultValue: "{{count}} overdue", count: dueCounts.overdue })
    )
  }
  if (dueCounts.dueToday > 0) {
    parts.push(
      t("option:notesSearch.resumeDueToday", { defaultValue: "{{count}} due today", count: dueCounts.dueToday })
    )
  }
  return (
    <div className="pointer-events-none flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-text-muted">
      {canContinue && lastNote ? (
        <button type="button" className={buttonClass} onClick={() => onOpenNote(lastNote.id)}>
          {t("option:notesSearch.resumeContinue", {
            defaultValue: "Continue “{{title}}”",
            title: lastNote.title
          })}
        </button>
      ) : null}
      {dueTotal > 0 ? (
        <span className="inline-flex items-center gap-2">
          <span>{parts.join(" · ")}</span>
          <button type="button" className={buttonClass} onClick={onOpenTasks}>
            {t("option:notesSearch.resumeOpenTasks", { defaultValue: "Open tasks" })}
          </button>
        </span>
      ) : null}
    </div>
  )
}

export interface NotesResumeCuesProps {
  isOnline: boolean
  /** The editor's placeholder, drawn here so the cues can sit below it however it wraps. */
  placeholder: string
  recentNotes: NotesRecentOpenedEntry[]
  onOpenNote: (id: string) => void
  onOpenTasks: () => void
}

/**
 * Resume cues for the blank draft: laid over the empty textarea, never
 * focusable before it and never in the way of typing (ADR-142). The overlay
 * draws the placeholder text itself (the textarea hides its own while the cues
 * show), so the cues follow it in flow at any wrap width.
 * Mounted only while the draft is blank, so the tasks query runs only then.
 */
export const NotesResumeCues: React.FC<NotesResumeCuesProps> = ({
  isOnline,
  placeholder,
  recentNotes,
  onOpenNote,
  onOpenTasks
}) => {
  // Same key and fetch as NotesTasksWorkspace for open / all / 100, so the cache is shared.
  const tasksQuery = useQuery({
    queryKey: ["notes-global-tasks", "open", "all", 100],
    enabled: isOnline,
    staleTime: 60_000,
    retry: false,
    refetchOnWindowFocus: false,
    queryFn: () => listTasks({ status: "open", projection_status: null, limit: 100 })
  })
  const dueCounts = React.useMemo(
    () => summarizeDueTasks(tasksQuery.data?.tasks ?? [], localDateString()),
    [tasksQuery.data]
  )
  return (
    <div className="pointer-events-none absolute inset-x-0 top-0" data-testid="notes-resume-cues">
      {/* Matches the textarea's text metrics, so it sits where the placeholder was. */}
      <p aria-hidden="true" className="text-base leading-7 text-text-muted">
        {placeholder}
      </p>
      <div className="mt-2">
        <NotesResumeBlock
          lastNote={recentNotes[0] ?? null}
          dueCounts={dueCounts}
          onOpenNote={onOpenNote}
          onOpenTasks={onOpenTasks}
        />
      </div>
    </div>
  )
}
