import React from "react"
import { MarkdownErrorBoundary } from "@/components/Common/MarkdownErrorBoundary"
import type { MarkdownVariant } from "@/components/Common/Markdown"
import type { TaskLabel } from "@/components/Common/rehype-task-source-lines"

const Markdown = React.lazy(() => import("@/components/Common/Markdown"))

export interface MarkdownPreviewProps {
  content: string
  className?: string
  size?: "xs" | "sm" | "base"
  variant?: MarkdownVariant
  /** Enables task checkboxes; called with the item's 1-based line in `content`. */
  onTaskToggle?: (sourceLine: number, checked: boolean) => void
  /** Whether a click can change the task at this line; absent, every task can. */
  isTaskToggleEnabled?: (sourceLine: number) => boolean
  /** Names each task box; absent, the English "Task: <text>". */
  taskLabel?: TaskLabel
}

export const MarkdownPreview: React.FC<MarkdownPreviewProps> = ({
  content,
  className = "",
  size = "sm",
  variant,
  onTaskToggle,
  isTaskToggleEnabled,
  taskLabel
}) => {
  const sizeClass = size === "xs" ? "prose-xs" : size === "sm" ? "prose-sm" : ""

  return (
    <MarkdownErrorBoundary fallbackText={content}>
      <React.Suspense
        fallback={<div className="whitespace-pre-wrap">{content}</div>}>
        <Markdown
          message={content}
          variant={variant}
          onTaskToggle={onTaskToggle}
          isTaskToggleEnabled={isTaskToggleEnabled}
          taskLabel={taskLabel}
          enableCodeArtifactActions={false}
          className={`prose ${sizeClass} break-words dark:prose-invert max-w-none prose-p:leading-relaxed prose-pre:p-0 dark:prose-dark [&_.task-list-item]:list-none [&_.task-list-item]:pl-0 ${className}`}
        />
      </React.Suspense>
    </MarkdownErrorBoundary>
  )
}

export default MarkdownPreview
