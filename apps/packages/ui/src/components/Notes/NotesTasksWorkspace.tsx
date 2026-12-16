import React from "react"
import { MetaText } from "@/components/Common/MetaText"
import { Button, Input, Select, Spin, Typography } from "antd"
import { CheckSquare, ExternalLink, Plus, RefreshCw, Trash2, AlertTriangle } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useQuery, useQueryClient } from "@tanstack/react-query"
import { useAnnounce } from "@/components/a11y/LiveAnnouncer"
import {
  createNoteTask,
  deleteNoteTask,
  listTaskProjectionDrifts,
  listTasks,
  reconcileNoteTasks,
  relinkNoteTask,
  resolveTaskProjectionDrift,
  setNoteTaskStatus,
  updateNoteTask,
  type NoteTask,
  type NoteTaskPriority,
  type NoteTaskProjectionDrift,
  type NoteTaskProjectionDriftResolveAction,
  type NoteTaskProjectionStatus,
  type NoteTaskStatus,
} from "@/services/notes-tasks"
import { fetchNoteDetailSummary, searchNotesByTitle, type NoteSearchOptionRow } from "@/services/notes-workspace"
import type { NoteListItem } from "./notes-manager-types"

export interface NotesTasksWorkspaceProps {
  isOnline: boolean
  notes: NoteListItem[]
  selectedNoteId: string | number | null
  onSelectNote: (noteId: string) => void | Promise<unknown>
  onBackToNotes: () => void
  onRefreshNotes?: (mutatedNoteId?: string | number | null) => void | Promise<unknown>
}

export const NotesTasksWorkspace: React.FC<NotesTasksWorkspaceProps> = ({
  isOnline,
  notes,
  selectedNoteId,
  onSelectNote,
  onBackToNotes,
  onRefreshNotes,
}) => {
  const { t } = useTranslation(["option", "common"])
  const announce = useAnnounce()
  const queryClient = useQueryClient()
  const [statusFilter, setStatusFilter] = React.useState<"all" | NoteTaskStatus>("open")
  const [projectionFilter, setProjectionFilter] = React.useState<"all" | NoteTaskProjectionStatus>("all")
  const [taskLimit, setTaskLimit] = React.useState<number>(100)
  const [newTaskText, setNewTaskText] = React.useState("")
  const [newTaskNoteId, setNewTaskNoteId] = React.useState<string>(
    selectedNoteId != null ? String(selectedNoteId) : notes[0]?.id != null ? String(notes[0].id) : ""
  )
  const [newTaskDueDate, setNewTaskDueDate] = React.useState("")
  const [newTaskPriority, setNewTaskPriority] = React.useState<NoteTaskPriority | "">("")
  const [newTaskEstimate, setNewTaskEstimate] = React.useState("")
  // The form stays behind "Add task" until asked for (R2-TSK-04).
  const [createOpen, setCreateOpen] = React.useState(false)
  // The target picker searches the whole library, not just the loaded page.
  const [noteSearch, setNoteSearch] = React.useState("")
  const [searchedNotes, setSearchedNotes] = React.useState<NoteSearchOptionRow[] | null>(null)
  const [newTaskNoteLabel, setNewTaskNoteLabel] = React.useState("")
  const [creating, setCreating] = React.useState(false)
  const [busyTaskId, setBusyTaskId] = React.useState<string | null>(null)
  const [editingTaskId, setEditingTaskId] = React.useState<string | null>(null)
  const [editDraftText, setEditDraftText] = React.useState("")
  const [editDraftDueDate, setEditDraftDueDate] = React.useState("")
  const [editDraftPriority, setEditDraftPriority] = React.useState<NoteTaskPriority | "">("")
  const [editDraftEstimate, setEditDraftEstimate] = React.useState("")
  const [driftNoteId, setDriftNoteId] = React.useState<string | null>(null)
  const [actionError, setActionError] = React.useState<string | null>(null)

  React.useEffect(() => {
    if (!newTaskNoteId && (selectedNoteId != null || notes[0]?.id != null)) {
      setNewTaskNoteId(
        selectedNoteId != null ? String(selectedNoteId) : String(notes[0].id)
      )
    }
  }, [newTaskNoteId, notes, selectedNoteId])

  React.useEffect(() => {
    const query = noteSearch.trim()
    if (!query) {
      setSearchedNotes(null)
      return
    }
    let cancelled = false
    const timer = window.setTimeout(() => {
      searchNotesByTitle(query, 20).then(
        (rows) => { if (!cancelled) setSearchedNotes(rows) },
        () => { if (!cancelled) setSearchedNotes([]) }
      )
    }, 250)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [noteSearch])

  const targetNoteOptions = React.useMemo(() => {
    const rows = searchedNotes ?? notes.map((n) => ({ id: String(n.id), title: n.title || `Note ${n.id}` }))
    const options = rows.map((row) => ({ value: String(row.id), label: row.title || `Note ${row.id}` }))
    if (newTaskNoteId && !options.some((option) => option.value === newTaskNoteId)) {
      const known = notes.find((n) => String(n.id) === newTaskNoteId)
      options.unshift({ value: newTaskNoteId, label: newTaskNoteLabel || known?.title || `Note ${newTaskNoteId}` })
    }
    return options
  }, [newTaskNoteId, newTaskNoteLabel, notes, searchedNotes])

  const tasksQuery = useQuery({
    queryKey: ["notes-global-tasks", statusFilter, projectionFilter, taskLimit],
    enabled: isOnline,
    retry: false,
    refetchOnWindowFocus: false,
    queryFn: () =>
      listTasks({
        status: statusFilter === "all" ? null : statusFilter,
        projection_status: projectionFilter === "all" ? null : projectionFilter,
        limit: taskLimit,
      }),
  })

  const driftsQuery = useQuery({
    queryKey: ["notes-task-drifts", driftNoteId],
    enabled: Boolean(isOnline && driftNoteId),
    retry: false,
    refetchOnWindowFocus: false,
    queryFn: () => listTaskProjectionDrifts({ note_id: driftNoteId!, status: "open", limit: 50 }),
  })

  const tasks = tasksQuery.data?.tasks ?? []
  const drifts = driftsQuery.data?.drifts ?? []

  const refreshTasks = async (mutatedNoteId?: string | number | null) => {
    await queryClient.invalidateQueries({ queryKey: ["notes-global-tasks"] })
    if (driftNoteId) {
      await queryClient.invalidateQueries({ queryKey: ["notes-task-drifts", driftNoteId] })
    }
    if (onRefreshNotes) {
      try {
        await onRefreshNotes(mutatedNoteId)
      } catch {
        // Best-effort refresh of parent notes metadata.
      }
    }
  }

  const handleCreateTask = async (event: React.FormEvent) => {
    event.preventDefault()
    const trimmed = newTaskText.trim()
    if (!trimmed || !newTaskNoteId) return
    const targetNote = notes.find((note) => String(note.id) === newTaskNoteId)
    const taskKnownNoteVersion = tasks.reduce((max, item) => {
      if (String(item.note_id) !== newTaskNoteId) return max
      const ver = Number(item.note?.version ?? 0)
      return Number.isFinite(ver) && ver > max ? ver : max
    }, 0)
    let expectedNoteVersion = Math.max(Number(targetNote?.version ?? 1), taskKnownNoteVersion)
    setCreating(true)
    setActionError(null)
    try {
      try {
        const latestNote = await fetchNoteDetailSummary(newTaskNoteId)
        if (typeof latestNote?.version === "number" && Number.isFinite(latestNote.version)) {
          expectedNoteVersion = latestNote.version
        }
      } catch {
        // Fall back to the highest locally observed version when direct fetch is unavailable.
      }
      await createNoteTask(newTaskNoteId, {
        text: trimmed,
        status: "open",
        expected_note_version: expectedNoteVersion,
        metadata: {
          due_date: newTaskDueDate.trim() || null,
          priority: newTaskPriority || null,
          estimate: newTaskEstimate.trim() || null,
        },
      })
      setNewTaskText("")
      setNewTaskDueDate("")
      setNewTaskPriority("")
      setNewTaskEstimate("")
      await refreshTasks(newTaskNoteId)
    } catch (err: any) {
      setActionError(
        err?.message ||
          t("option:notesSearch.taskCreateError", { defaultValue: "Could not create task." })
      )
    } finally {
      setCreating(false)
    }
  }

  const handleToggleStatus = async (task: NoteTask) => {
    const status = task.status === "done" ? "open" : "done"
    setBusyTaskId(task.id)
    setActionError(null)
    try {
      await setNoteTaskStatus([
        {
          task_id: task.id,
          status,
          expected_task_version: task.version,
          expected_note_version: task.note?.version ?? null,
        },
      ])
      announce(
        status === "done"
          ? t("option:notesSearch.taskCompletedAnnouncement", { defaultValue: "Task marked complete." })
          : t("option:notesSearch.taskReopenedAnnouncement", { defaultValue: "Task reopened." })
      )
      await refreshTasks(task.note_id)
    } catch (err: any) {
      setActionError(
        err?.message ||
          t("option:notesSearch.taskToggleError", { defaultValue: "Could not update task status." })
      )
    } finally {
      setBusyTaskId(null)
    }
  }

  const handleSaveEdit = async (task: NoteTask) => {
    const trimmed = editDraftText.trim()
    if (!trimmed) return
    setBusyTaskId(task.id)
    setActionError(null)
    try {
      await updateNoteTask(task.id, {
        text: trimmed,
        expected_task_version: task.version,
        expected_note_version: task.note?.version ?? null,
        metadata: {
          due_date: editDraftDueDate.trim() || null,
          priority: editDraftPriority || null,
          estimate: editDraftEstimate.trim() || null,
        },
      })
      setEditingTaskId(null)
      await refreshTasks(task.note_id)
    } catch (err: any) {
      setActionError(
        err?.message ||
          t("option:notesSearch.taskUpdateError", { defaultValue: "Could not save task changes." })
      )
    } finally {
      setBusyTaskId(null)
    }
  }

  const handleDeleteTask = async (task: NoteTask) => {
    setBusyTaskId(task.id)
    setActionError(null)
    const recordOnly = task.projection_status === "unlinked"
    try {
      await deleteNoteTask(task.id, {
        expected_task_version: task.version,
        expected_note_version: recordOnly ? null : (task.note?.version ?? null),
        ...(recordOnly ? { record_only: true } : {}),
      })
      await refreshTasks(task.note_id)
    } catch (err: any) {
      setActionError(
        err?.message ||
          t("option:notesSearch.taskDeleteError", { defaultValue: "Could not delete task." })
      )
    } finally {
      setBusyTaskId(null)
    }
  }

  const handleRelinkTask = async (task: NoteTask) => {
    setBusyTaskId(task.id)
    setActionError(null)
    try {
      let noteVersion: number | null =
        typeof task.note?.version === "number" && Number.isFinite(task.note.version)
          ? task.note.version
          : null
      if (noteVersion == null) {
        const localNote = notes.find((n) => String(n.id) === String(task.note_id))
        if (typeof localNote?.version === "number" && Number.isFinite(localNote.version)) {
          noteVersion = localNote.version
        }
      }
      if (noteVersion == null) {
        try {
          const latestNote = await fetchNoteDetailSummary(task.note_id)
          if (typeof latestNote?.version === "number" && Number.isFinite(latestNote.version)) {
            noteVersion = latestNote.version
          }
        } catch {
          // Leave null to surface a clear actionable error below.
        }
      }
      if (noteVersion == null) {
        setActionError(
          t("option:notesSearch.taskRelinkMissingVersion", {
            defaultValue: "Could not resolve parent note version to relink this task.",
          })
        )
        return
      }
      await relinkNoteTask(task.id, {
        note_id: task.note_id,
        expected_task_version: task.version,
        expected_note_version: noteVersion,
      })
      await refreshTasks(task.note_id)
    } catch (err: any) {
      setActionError(
        err?.message ||
          t("option:notesSearch.taskRelinkError", { defaultValue: "Could not relink task." })
      )
    } finally {
      setBusyTaskId(null)
    }
  }

  // Plain words for a task's link to its note, shared by the filter and the row badge (R2-TSK-03).
  const taskLinkLabel = (status: "all" | NoteTaskProjectionStatus) =>
    status === "all"
      ? t("option:notesSearch.tasksLinkAll", { defaultValue: "Any link" })
      : status === "live"
        ? t("option:notesSearch.tasksLinkLive", { defaultValue: "Synced" })
        : status === "unlinked"
          ? t("option:notesSearch.tasksLinkUnlinked", { defaultValue: "Unlinked" })
          : status === "ambiguous"
            ? t("option:notesSearch.tasksLinkAmbiguous", { defaultValue: "Needs review" })
            : t("option:notesSearch.tasksLinkDeleted", { defaultValue: "Deleted" })
  const driftReasonLabel = (reasonCode: string) =>
    reasonCode === "both_changed"
      ? t("option:notesSearch.taskDriftBothChanged", { defaultValue: "The task and its line in the note were both edited." })
      : reasonCode === "duplicate_marker"
        ? t("option:notesSearch.taskDriftDuplicate", { defaultValue: "This task's line appears more than once in the note." })
        : reasonCode === "malformed_marker"
          ? t("option:notesSearch.taskDriftMalformed", { defaultValue: "The hidden link between this task and its line is damaged." })
          : reasonCode === "marker_scope_mismatch"
            ? t("option:notesSearch.taskDriftOtherNote", { defaultValue: "This task's line was copied from another note." })
            : t("option:notesSearch.taskDriftUnmatched", { defaultValue: "The task no longer matches its line in the note." })

  const handleReconcileNote = async (noteId: string) => {
    setActionError(null)
    try {
      await reconcileNoteTasks(noteId)
      await refreshTasks(noteId)
    } catch (err: any) {
      setActionError(
        err?.message ||
          t("option:notesSearch.taskReconcileError", { defaultValue: "Could not re-check this note's tasks." })
      )
    }
  }

  const handleResolveDrift = async (
    drift: NoteTaskProjectionDrift,
    action: NoteTaskProjectionDriftResolveAction
  ) => {
    setBusyTaskId(drift.task_id)
    setActionError(null)
    try {
      await resolveTaskProjectionDrift(drift.task_id, drift.id, {
        note_id: drift.note_id,
        action,
        expected_lifecycle_revision: drift.lifecycle_revision,
        expected_note_head_cursor: drift.note_head_cursor ?? null,
        expected_note_head_hash: drift.note_head_hash ?? null,
        expected_task_head_cursor: drift.task_head_cursor ?? null,
        expected_task_head_hash: drift.task_head_hash ?? null,
      })
      await refreshTasks(drift.note_id)
    } catch (err: any) {
      setActionError(
        err?.message ||
          t("option:notesSearch.taskDriftResolveError", {
            defaultValue: "Could not apply that choice.",
          })
      )
    } finally {
      setBusyTaskId(null)
    }
  }

  return (
    <section
      className="flex min-w-0 flex-1 flex-col overflow-hidden rounded-lg border border-border bg-surface ml-0 md:ml-4"
      aria-label={t("option:notesSearch.tasksWorkspaceAria", { defaultValue: "Note tasks workspace" })}
      data-testid="notes-tasks-workspace"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-3">
        <div className="flex items-center gap-2">
          <CheckSquare className="h-4 w-4 text-primary" aria-hidden="true" />
          <Typography.Title level={4} className="!mb-0 !text-base !text-text">
            {t("option:notesSearch.tasksWorkspaceTitle", { defaultValue: "Tasks across notes" })}
          </Typography.Title>
        </div>
        <div className="flex items-center gap-2">
          <Button
            size="small"
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            loading={tasksQuery.isFetching}
            onClick={() => {
              void tasksQuery.refetch()
              void onRefreshNotes?.()
            }}
          >
            {t("common:refresh", { defaultValue: "Refresh" })}
          </Button>
          <Button size="small" onClick={onBackToNotes} data-testid="notes-tasks-back">
            {t("option:notesSearch.backToNotes", { defaultValue: "Back to notes" })}
          </Button>
        </div>
      </div>

      <div className="flex-1 overflow-auto p-4 space-y-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1" role="group" aria-label="Task status filter">
            {(["all", "open", "done"] as const).map((status) => (
              <button
                key={status}
                type="button"
                aria-pressed={statusFilter === status}
                onClick={() => setStatusFilter(status)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                  statusFilter === status
                    ? "bg-primary text-primary-foreground"
                    : "bg-surface2 text-text-muted hover:text-text"
                }`}
                data-testid={`notes-tasks-status-${status}`}
              >
                {status === "all"
                  ? t("option:notesSearch.tasksFilterAll", { defaultValue: "All" })
                  : status === "open"
                    ? t("option:notesSearch.tasksFilterOpen", { defaultValue: "Open" })
                    : t("option:notesSearch.tasksFilterDone", { defaultValue: "Done" })}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1" role="group" aria-label="Task link status filter">
            {(["all", "live", "unlinked", "ambiguous", "deleted"] as const).map((proj) => (
              <button
                key={proj}
                type="button"
                aria-pressed={projectionFilter === proj}
                onClick={() => setProjectionFilter(proj)}
                className={`rounded-md px-2 py-1 text-xs font-medium ${
                  projectionFilter === proj
                    ? "bg-surface2 ring-1 ring-primary text-text"
                    : "bg-surface text-text-muted hover:text-text border border-border"
                }`}
                data-testid={`notes-tasks-projection-${proj}`}
              >
                {taskLinkLabel(proj)}
              </button>
            ))}
          </div>
        </div>

        {createOpen ? (
          <form
            onSubmit={(e) => void handleCreateTask(e)}
            className="rounded-lg border border-border bg-surface2 p-3 space-y-2"
            data-testid="notes-tasks-create-form"
          >
            <div className="flex flex-wrap items-center gap-2">
              <Input
                size="small"
                className="w-full sm:flex-1 sm:min-w-[200px]"
                value={newTaskText}
                onChange={(e) => setNewTaskText(e.target.value)}
                placeholder={t("option:notesSearch.taskCreatePlaceholder", {
                  defaultValue: "Add a task to a note...",
                })}
                disabled={!isOnline || creating}
                autoFocus
                data-testid="notes-tasks-create-input"
              />
              <Select
                size="small"
                className="w-full sm:w-auto sm:min-w-[180px]"
                value={newTaskNoteId || undefined}
                placeholder={t("option:notesSearch.taskSelectNotePlaceholder", {
                  defaultValue: "Target note",
                })}
                aria-label={t("option:notesSearch.taskSelectNotePlaceholder", {
                  defaultValue: "Target note",
                })}
                showSearch
                filterOption={false}
                onSearch={setNoteSearch}
                onChange={(value, option) => {
                  setNewTaskNoteId(String(value || ""))
                  setNewTaskNoteLabel(String((option as { label?: unknown } | undefined)?.label ?? ""))
                  setNoteSearch("")
                }}
                options={targetNoteOptions}
                data-testid="notes-tasks-create-note-select"
              />
              <Button
                size="small"
                type="primary"
                htmlType="submit"
                icon={<Plus className="h-3.5 w-3.5" />}
                loading={creating}
                disabled={!isOnline || !newTaskText.trim() || !newTaskNoteId}
                data-testid="notes-tasks-create-submit"
              >
                {t("option:notesSearch.taskCreateSubmit", { defaultValue: "Add task" })}
              </Button>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Input
                size="small"
                type="date"
                className="w-40"
                value={newTaskDueDate}
                onChange={(e) => setNewTaskDueDate(e.target.value)}
                aria-label={t("option:notesSearch.taskDueLabel", { defaultValue: "Due date" })}
              />
              <Select
                size="small"
                allowClear
                className="w-32"
                value={newTaskPriority || undefined}
                onChange={(val) => setNewTaskPriority((val as NoteTaskPriority) || "")}
                placeholder={t("option:notesSearch.taskPriorityPlaceholder", { defaultValue: "Priority" })}
                aria-label={t("option:notesSearch.taskPriorityPlaceholder", { defaultValue: "Priority" })}
                options={[
                  { value: "high", label: "High" },
                  { value: "medium", label: "Medium" },
                  { value: "low", label: "Low" },
                ]}
              />
              <Input
                size="small"
                className="w-28"
                value={newTaskEstimate}
                onChange={(e) => setNewTaskEstimate(e.target.value)}
                placeholder={t("option:notesSearch.taskEstimatePlaceholder", { defaultValue: "Est. (e.g. 30m)" })}
                aria-label="Time estimate"
              />
              <Button size="small" className="ml-auto" onClick={() => setCreateOpen(false)} data-testid="notes-tasks-create-close">
                {t("common:cancel", { defaultValue: "Cancel" })}
              </Button>
            </div>
          </form>
        ) : (
          <Button
            size="small"
            icon={<Plus className="h-3.5 w-3.5" />}
            className="self-start"
            onClick={() => setCreateOpen(true)}
            disabled={!isOnline}
            data-testid="notes-tasks-create-open"
          >
            {t("option:notesSearch.taskCreateSubmit", { defaultValue: "Add task" })}
          </Button>
        )}

        {actionError && (
          <div
            className="rounded border border-danger/40 bg-danger/10 px-3 py-2 text-xs text-danger"
            role="alert"
            data-testid="notes-tasks-action-error"
          >
            {actionError}
          </div>
        )}

        {tasksQuery.data?.reconciliation?.status === "incomplete" && (
          <div className="rounded border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn" role="status">
            {t("option:notesSearch.taskIncompleteReconciliationWarning", {
              defaultValue: "Some notes still have tasks reconciling in the background.",
            })}
          </div>
        )}

        {!isOnline ? (
          <Typography.Text type="secondary" className="text-sm text-text-muted">
            {t("option:notesSearch.tasksOffline", {
              defaultValue: "Connect to the server to view and manage cross-note tasks.",
            })}
          </Typography.Text>
        ) : tasksQuery.isLoading ? (
          <div className="flex items-center gap-2 py-8 text-sm text-text-muted">
            <Spin size="small" />
            <span>{t("common:loading.title", { defaultValue: "Loading..." })}</span>
          </div>
        ) : tasksQuery.isError ? (
          // A failed fetch is not "no tasks" (R2-TSK-02).
          <div
            role="alert"
            className="flex items-center justify-between gap-3 rounded-lg border border-danger/40 bg-danger/10 p-4 text-sm text-danger"
            data-testid="notes-tasks-error"
          >
            <span>{t("option:notesSearch.tasksLoadError", { defaultValue: "Couldn't load tasks." })}</span>
            <Button size="small" loading={tasksQuery.isFetching} onClick={() => void tasksQuery.refetch()}>
              {t("common:retry", { defaultValue: "Retry" })}
            </Button>
          </div>
        ) : tasks.length === 0 ? (
          <div className="rounded-lg border border-dashed border-border p-6 text-center text-sm text-text-muted" data-testid="notes-tasks-empty">
            {t("option:notesSearch.tasksEmpty", {
              defaultValue: "No tasks match the current filters. Start a line with - [ ] in any note, or use Add task.",
            })}
          </div>
        ) : (
          <>
          <ul className="space-y-2" data-testid="notes-tasks-list">
            {tasks.map((task) => {
              const isEditing = editingTaskId === task.id
              const isBusy = busyTaskId === task.id
              const isDeleted = task.projection_status === "deleted"
              return (
                <li
                  key={task.id}
                  className="rounded-lg border border-border bg-surface p-3"
                  data-testid={`notes-task-row-${task.id}`}
                >
                  {isEditing ? (
                    <div className="space-y-2">
                      <Input
                        size="small"
                        value={editDraftText}
                        onChange={(e) => setEditDraftText(e.target.value)}
                        onPressEnter={() => void handleSaveEdit(task)}
                      />
                      <div className="flex flex-wrap items-center gap-2">
                        <Input
                          size="small"
                          className="w-36"
                          type="date"
                          value={editDraftDueDate}
                          onChange={(e) => setEditDraftDueDate(e.target.value)}
                          aria-label={t("option:notesSearch.taskDueLabel", { defaultValue: "Due date" })}
                        />
                        <Select
                          size="small"
                          allowClear
                          className="w-28"
                          value={editDraftPriority || undefined}
                          onChange={(val) => setEditDraftPriority((val as NoteTaskPriority) || "")}
                          placeholder="Priority"
                          aria-label={t("option:notesSearch.taskPriorityPlaceholder", { defaultValue: "Priority" })}
                          options={[
                            { value: "high", label: "High" },
                            { value: "medium", label: "Medium" },
                            { value: "low", label: "Low" },
                          ]}
                        />
                        <Input
                          size="small"
                          className="w-28"
                          value={editDraftEstimate}
                          onChange={(e) => setEditDraftEstimate(e.target.value)}
                          placeholder="Estimate"
                        />
                        <Button size="small" type="primary" loading={isBusy} onClick={() => void handleSaveEdit(task)}>
                          {t("common:save", { defaultValue: "Save" })}
                        </Button>
                        <Button size="small" onClick={() => setEditingTaskId(null)}>
                          {t("common:cancel", { defaultValue: "Cancel" })}
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div className="flex items-start gap-2.5 min-w-0 flex-1">
                        <input
                          type="checkbox"
                          checked={task.status === "done"}
                          disabled={isBusy || task.projection_status !== "live"}
                          onChange={() => void handleToggleStatus(task)}
                          className="mt-1 h-4 w-4 accent-primary"
                          aria-label={task.text}
                          data-testid={`notes-task-checkbox-${task.id}`}
                        />
                        <div className="min-w-0">
                          <div className={`break-words text-body ${task.status === "done" ? "line-through text-text-muted" : "text-text"}`}>
                            {task.text}
                          </div>
                          <div className="mt-1 flex flex-wrap items-center gap-1.5 text-caption text-text-muted">
                            <button
                              type="button"
                              onClick={() => {
                                void onSelectNote(task.note_id)
                                onBackToNotes()
                              }}
                              className="inline-flex min-h-7 max-w-full items-center gap-1 text-start text-control text-primary hover:underline"
                            >
                              <span className="min-w-0 break-words">{task.note?.title || `Note ${task.note_id}`}</span>
                              <ExternalLink className="h-3 w-3 shrink-0" />
                            </button>
                            {task.metadata?.due_date && (
                              <span className="rounded bg-surface2 px-1.5 py-0.5 border border-border">
                                {`Due ${task.metadata.due_date}`}
                              </span>
                            )}
                            {task.metadata?.priority && (
                              <span className="rounded bg-surface2 px-1.5 py-0.5 border border-border capitalize">
                                {task.metadata.priority}
                              </span>
                            )}
                            {task.metadata?.estimate && (
                              <span className="rounded bg-surface2 px-1.5 py-0.5 border border-border">
                                {task.metadata.estimate}
                              </span>
                            )}
                            {task.projection_status !== "live" && (
                              <span className="rounded border border-warn/40 bg-warn/10 px-1.5 py-0.5 text-warn">
                                {taskLinkLabel(task.projection_status)}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-1">
                        {task.projection_status === "live" && (
                          <Button
                            size="small"
                            type="text"
                            onClick={() => {
                              setEditingTaskId(task.id)
                              setEditDraftText(task.text)
                              setEditDraftDueDate(task.metadata?.due_date || "")
                              setEditDraftPriority(task.metadata?.priority || "")
                              setEditDraftEstimate(task.metadata?.estimate || "")
                            }}
                          >
                            {t("common:edit", { defaultValue: "Edit" })}
                          </Button>
                        )}
                        {task.projection_status === "unlinked" && (
                          <Button size="small" loading={isBusy} onClick={() => void handleRelinkTask(task)}>
                            {t("option:notesSearch.taskRelinkAction", { defaultValue: "Relink" })}
                          </Button>
                        )}
                        {(task.projection_status === "ambiguous" || task.projection_status === "unlinked") && (
                          <Button
                            size="small"
                            icon={<AlertTriangle className="h-3 w-3" />}
                            onClick={() => setDriftNoteId(task.note_id)}
                            data-testid={`notes-task-review-drifts-${task.id}`}
                          >
                            {t("option:notesSearch.taskReviewDrifts", { defaultValue: "Review" })}
                          </Button>
                        )}
                        {/* Only a task that has drifted from its note needs a re-check; the Inspector keeps it for synced notes. */}
                        {task.projection_status !== "live" && !isDeleted && (
                          <Button
                            size="small"
                            type="text"
                            onClick={() => void handleReconcileNote(task.note_id)}
                          >
                            {t("option:notesSearch.taskReconcileShort", { defaultValue: "Re-check note" })}
                          </Button>
                        )}
                        {isDeleted ? (
                          <span className="px-1.5 py-0.5 text-caption text-text-muted">
                            {t("option:notesSearch.taskDeletedHint", { defaultValue: "Deleted" })}
                          </span>
                        ) : task.projection_status === "live" || task.projection_status === "unlinked" ? (
                          <Button
                            size="small"
                            type="text"
                            danger
                            icon={<Trash2 className="h-3.5 w-3.5" />}
                            loading={isBusy}
                            onClick={() => void handleDeleteTask(task)}
                            aria-label={t("common:delete", { defaultValue: "Delete" })}
                          />
                        ) : null}
                      </div>
                    </div>
                  )}
                </li>
              )
            })}
          </ul>
          {tasks.length >= taskLimit && taskLimit < 500 && (
            <div className="pt-1 text-center">
              <Button
                size="small"
                loading={tasksQuery.isFetching}
                onClick={() => setTaskLimit((prev) => Math.min(500, prev + 150))}
                data-testid="notes-tasks-load-more"
              >
                {t("option:notesSearch.tasksLoadMore", { defaultValue: "Load more tasks" })}
              </Button>
            </div>
          )}
          </>
        )}

        {driftNoteId && (
          <div
            className="rounded-lg border border-warn/40 bg-warn/10 p-3 space-y-2"
            data-testid="notes-task-drifts-panel"
          >
            <div className="flex items-center justify-between gap-2">
              <strong className="text-caption text-text">
                {t("option:notesSearch.taskDriftsHeading", {
                  defaultValue: "Tasks that no longer match their note",
                })}
              </strong>
              <Button size="small" type="text" onClick={() => setDriftNoteId(null)}>
                {t("common:close", { defaultValue: "Close" })}
              </Button>
            </div>
            {driftsQuery.isLoading ? (
              <Spin size="small" />
            ) : drifts.length === 0 ? (
              <MetaText className="block">
                {t("option:notesSearch.taskDriftsEmpty", {
                  defaultValue: "Nothing to review for this note.",
                })}
              </MetaText>
            ) : (
              <div className="space-y-2">
                {drifts.map((drift) => (
                  <div
                    key={drift.id}
                    className="flex flex-wrap items-center justify-between gap-2 rounded border border-border bg-surface p-2 text-xs"
                    data-testid={`notes-task-drift-${drift.id}`}
                  >
                    <div>
                      <div className="font-medium text-text">
                        {tasks.find((task) => task.id === drift.task_id)?.text ||
                          t("option:notesSearch.taskDriftUnknownTask", { defaultValue: "A task in this note" })}
                      </div>
                      <div className="text-caption text-text-muted">{driftReasonLabel(drift.reason_code)}</div>
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {(["keep_task", "accept_markdown", "unlink", "dismiss"] as const).map((action) => (
                        <Button
                          key={action}
                          size="small"
                          onClick={() => void handleResolveDrift(drift, action)}
                        >
                          {action === "keep_task"
                            ? t("option:notesSearch.taskDriftKeepTask", { defaultValue: "Keep task" })
                            : action === "accept_markdown"
                              ? t("option:notesSearch.taskDriftUseNote", { defaultValue: "Use the note's line" })
                              : action === "unlink"
                                ? t("option:notesSearch.taskRelinkUnlink", { defaultValue: "Unlink" })
                                : t("option:notesSearch.taskDriftDismiss", { defaultValue: "Dismiss" })}
                        </Button>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  )
}

export default NotesTasksWorkspace
