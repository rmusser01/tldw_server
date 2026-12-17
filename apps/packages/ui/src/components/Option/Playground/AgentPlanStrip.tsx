import React, { useState } from "react"
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  CircleDot,
  AlertTriangle,
  ListChecks,
} from "lucide-react"
import type { ACPPlanTaskItem } from "@/services/acp/types"
import { cn } from "@/libs/utils"

export interface AgentPlanStripProps {
  tasks: ACPPlanTaskItem[]
  className?: string
}

/**
 * Calm 1-row collapsible Plan/Todo progress bar (A05).
 * Strictly distinct from model thinking disclosures; renders null when no plan exists.
 */
export const AgentPlanStrip: React.FC<AgentPlanStripProps> = ({
  tasks,
  className,
}) => {
  const [expanded, setExpanded] = useState(false)

  if (!tasks || tasks.length === 0) {
    return null
  }

  const completedCount = tasks.filter((t) => t.status === "completed").length
  const activeTask =
    tasks.find((t) => t.status === "in_progress") ||
    tasks.find((t) => t.status === "blocked") ||
    tasks.find((t) => t.status === "pending")

  const renderStatusIcon = (status: ACPPlanTaskItem["status"]) => {
    switch (status) {
      case "completed":
        return <CheckCircle2 className="size-3.5 shrink-0 text-primary" aria-hidden="true" />
      case "in_progress":
        return <CircleDot className="size-3.5 shrink-0 text-primaryStrong" aria-hidden="true" />
      case "blocked":
        return <AlertTriangle className="size-3.5 shrink-0 text-warn" aria-hidden="true" />
      case "pending":
      default:
        return <Circle className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
    }
  }

  return (
    <div
      data-testid="agent-plan-strip"
      className={cn(
        "mb-2 min-w-0 rounded-lg border border-border bg-surface text-caption text-text",
        className
      )}
    >
      <button
        type="button"
        aria-expanded={expanded}
        onClick={() => setExpanded((prev) => !prev)}
        className="flex min-h-8 w-full items-center gap-2 rounded-lg px-3 py-1.5 text-left hover:bg-surface2 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
      >
        <span className="flex min-w-0 flex-1 items-center gap-2">
          <ListChecks className="size-3.5 shrink-0 text-primary" aria-hidden="true" />
          <span className="shrink-0 whitespace-nowrap font-medium tabular-nums text-text">
            Plan: {completedCount}/{tasks.length}
          </span>
          <span className="min-w-0 truncate text-text-muted">
            {activeTask ? activeTask.title : "All steps complete"}
          </span>
        </span>
        {expanded ? (
          <ChevronDown className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
        ) : (
          <ChevronRight className="size-3.5 shrink-0 text-text-muted" aria-hidden="true" />
        )}
      </button>

      {expanded ? (
        <ul
          data-testid="agent-plan-task-list"
          className="space-y-1 border-t border-border px-3 py-2"
        >
          {tasks.map((task) => (
            <li
              key={task.id}
              data-task-status={task.status}
              className="flex items-start gap-2"
            >
              <span className="mt-0.5 shrink-0">{renderStatusIcon(task.status)}</span>
              <span className="min-w-0 flex-1 break-words">
                <span
                  className={cn(
                    "block",
                    task.status === "completed"
                      ? "line-through text-text-muted"
                      : "text-text"
                  )}
                >
                  {task.title}
                </span>
                {task.detail ? (
                  <span className="block text-text-muted">
                    {task.detail}
                  </span>
                ) : null}
              </span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}

export default AgentPlanStrip
