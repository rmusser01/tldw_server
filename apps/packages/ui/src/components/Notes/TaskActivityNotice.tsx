import React from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import type { NoteTaskActivityEvent } from "@/services/notes-tasks"

export type TaskActivityNoticeProps = {
  events: NoteTaskActivityEvent[]
  noteTitle?: string | null
  testId?: string
  compact?: boolean
  dismissingEventId?: string | null
  onInspect?: () => void
  onDismiss?: (eventId: string) => void
  onDismissAll?: (eventIds: string[]) => void
}

const eventActorLabel = (event: NoteTaskActivityEvent): string => {
  const actorId = String(event.actor_id || "").trim()
  if (actorId) return actorId
  const actorType = String(event.actor_type || "").trim()
  return actorType || "Agent"
}

const eventToolLabel = (event: NoteTaskActivityEvent): string => {
  const toolName = String(event.tool_name || "").trim()
  if (toolName) return toolName
  return String(event.event_type || "task activity").replace(/_/g, " ")
}

const taskCountLabel = (count: number): string => `${count} task${count === 1 ? "" : "s"}`

const TaskActivityNotice: React.FC<TaskActivityNoticeProps> = ({
  events,
  noteTitle,
  testId = "notes-task-activity-notice",
  compact = false,
  dismissingEventId = null,
  onInspect,
  onDismiss,
  onDismissAll
}) => {
  const { t } = useTranslation(["option", "common"])
  const firstEvent = events[0]
  if (!firstEvent) return null

  const uniqueActors = Array.from(new Set(events.map(eventActorLabel)))
  const actorLabel = eventActorLabel(firstEvent)
  const uniqueTools = Array.from(new Set(events.map(eventToolLabel)))
  const toolLabel = eventToolLabel(firstEvent)
  const extraActors = uniqueActors.length > 1 ? uniqueActors.length - 1 : 0
  const extraTools = uniqueTools.length > 1 ? uniqueTools.length - 1 : 0
  const multiSourceTitle =
    extraActors > 0 || extraTools > 0
      ? `Actors: ${uniqueActors.join(", ")} · Tools: ${uniqueTools.join(", ")}`
      : undefined
  const affectedLabel = noteTitle?.trim() || t("option:notesSearch.taskActivityThisNote", {
    defaultValue: "this note"
  })
  const countLabel = taskCountLabel(events.length)
  const summaryDefault = `${actorLabel} via ${toolLabel} changed ${countLabel} in ${affectedLabel}.`
  const summary = t("option:notesSearch.taskActivitySummary", {
    defaultValue: summaryDefault,
    actor: actorLabel,
    tool: toolLabel,
    count: events.length,
    countLabel,
    note: affectedLabel
  })

  const handleDismiss = () => {
    if (events.length > 1 && onDismissAll) {
      onDismissAll(events.map((event) => event.id))
      return
    }
    onDismiss?.(firstEvent.id)
  }

  return (
    <div
      className={
        compact
          ? "mt-2 rounded-md border border-warn/40 bg-warn/10 px-2 py-1 text-caption text-warn"
          : "mt-2 rounded border border-primary/40 bg-primary/10 px-2 py-2 text-caption text-primary"
      }
      role="status"
      aria-live="polite"
      data-testid={testId}
    >
      <div className="break-words font-medium" title={multiSourceTitle}>{summary}</div>
      <div className="mt-1 flex flex-wrap items-center gap-2">
        {onInspect ? (
          <Button
            size="small"
            type="link"
            className="h-auto !px-0 text-caption"
            aria-label={t("option:notesSearch.taskActivityInspectAria", {
              defaultValue: "Inspect task activity"
            })}
            onClick={onInspect}
          >
            {t("option:notesSearch.taskActivityInspect", { defaultValue: "Inspect" })}
          </Button>
        ) : null}
        {onDismiss || onDismissAll ? (
          <Button
            size="small"
            type="link"
            className="h-auto !px-0 text-caption"
            loading={dismissingEventId === firstEvent.id || dismissingEventId === "all"}
            aria-label={t("option:notesSearch.taskActivityDismissAria", {
              defaultValue: "Dismiss task activity"
            })}
            onClick={handleDismiss}
          >
            {events.length > 1 && onDismissAll
              ? t("option:notesSearch.taskActivityDismissAll", { defaultValue: "Dismiss all" })
              : t("option:notesSearch.taskActivityDismiss", { defaultValue: "Dismiss" })}
          </Button>
        ) : null}
      </div>
    </div>
  )
}

export default TaskActivityNotice
