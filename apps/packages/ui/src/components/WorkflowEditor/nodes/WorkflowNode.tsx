/**
 * WorkflowNode Component
 *
 * Base node component for all workflow step types.
 * Renders the node with appropriate styling based on step type,
 * execution status, and selection state.
 */

import { Fragment, memo, useMemo } from "react"
import { Handle, Position } from "@xyflow/react"
import type { NodeProps } from "@xyflow/react"
import {
  AlertCircle,
  CheckCircle2,
  Loader2,
  Clock4,
  XCircle,
  Hand
} from "lucide-react"
import type {
  WorkflowNodeData,
  StepExecutionStatus
} from "@/types/workflow-editor"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import { getStepMetadata, PORT_COLORS } from "@/services/workflow-editor/step-registry"
import { STEP_ICON_COMPONENTS, DEFAULT_STEP_ICON } from "../step-icons"

type WorkflowNodeProps = NodeProps & {
  data: WorkflowNodeData
}

// Icon mapping (from registry icon keys)
const FALLBACK_ICON = DEFAULT_STEP_ICON

// Status icons
const STATUS_ICONS: Record<
  StepExecutionStatus,
  React.ComponentType<{ className?: string }>
> = {
  idle: Clock4,
  queued: Clock4,
  running: Loader2,
  success: CheckCircle2,
  failed: XCircle,
  skipped: XCircle,
  waiting_human: Hand,
  waiting_approval: Hand,
  cancelled: XCircle
}

// Status colors
const STATUS_COLORS: Record<StepExecutionStatus, string> = {
  idle: "text-text-subtle",
  queued: "text-primary",
  running: "text-primary animate-spin",
  success: "text-success",
  failed: "text-danger",
  skipped: "text-text-subtle",
  waiting_human: "text-warn animate-pulse",
  waiting_approval: "text-warn animate-pulse",
  cancelled: "text-text-muted"
}

// theme-exempt: workflow category colors
const CATEGORY_STYLES: Record<string, { border: string; bg: string; header: string }> = {
  ai: {
    border: "border-primary",
    bg: "bg-primary/10",
    header: "bg-primary"
  },
  search: {
    border: "border-primary",
    bg: "bg-primary/10",
    header: "bg-primary"
  },
  media: {
    border: "border-indigo-500",
    bg: "bg-indigo-50 dark:bg-indigo-950/30",
    header: "bg-indigo-500"
  },
  text: {
    border: "border-cyan-500",
    bg: "bg-cyan-50 dark:bg-cyan-950/30",
    header: "bg-cyan-500"
  },
  research: {
    border: "border-violet-500",
    bg: "bg-violet-50 dark:bg-violet-950/30",
    header: "bg-violet-500"
  },
  audio: {
    border: "border-teal-500",
    bg: "bg-teal-50 dark:bg-teal-950/30",
    header: "bg-teal-500"
  },
  video: {
    border: "border-emerald-500",
    bg: "bg-emerald-50 dark:bg-emerald-950/30",
    header: "bg-emerald-500"
  },
  control: {
    border: "border-indigo-500",
    bg: "bg-indigo-50 dark:bg-indigo-950/30",
    header: "bg-indigo-500"
  },
  io: {
    border: "border-success",
    bg: "bg-success/10",
    header: "bg-success"
  },
  utility: {
    border: "border-gray-500",
    bg: "bg-surface",
    header: "bg-gray-500"
  }
}

export const WorkflowNode = memo(({ id, data, selected }: WorkflowNodeProps) => {
  const nodeStates = useWorkflowEditorStore((s) => s.nodeStates)
  const stepRegistry = useWorkflowEditorStore((s) => s.stepRegistry)
  // Primitive selectors, so a validate pass re-renders only the nodes it changes.
  const issueMessage = useWorkflowEditorStore(
    (s) => s.issues.find((i) => i.nodeId === id && i.severity === "error")?.message
  )
  const namedBySaveError = useWorkflowEditorStore((s) => s.saveErrorStepIds.includes(id))
  const executionState = nodeStates[id]

  const metadata = useMemo(
    () => getStepMetadata(data.stepType, stepRegistry),
    [data.stepType, stepRegistry]
  )

  const Icon =
    (metadata?.icon && STEP_ICON_COMPONENTS[metadata.icon]) || FALLBACK_ICON
  const category = metadata?.category || "utility"
  const styles = CATEGORY_STYLES[category]

  const typeBadge = metadata?.label || data.stepType

  const StatusIcon = executionState?.status
    ? STATUS_ICONS[executionState.status]
    : null

  const statusColor = executionState?.status
    ? STATUS_COLORS[executionState.status]
    : ""

  // Determine if node is running
  const isRunning = executionState?.status === "running"
  const isWaiting =
    executionState?.status === "waiting_human" ||
    executionState?.status === "waiting_approval"
  const hasError =
    executionState?.status === "failed" || issueMessage !== undefined || namedBySaveError
  // The node's title already names the step, so drop the "<label>: " the issue starts with.
  const errorMessage =
    executionState?.error ||
    (issueMessage?.startsWith(`${data.label}: `)
      ? issueMessage.slice(data.label.length + 2)
      : issueMessage)

  return (
    <div
      className={`
        relative rounded-lg border-2 shadow-md min-w-[180px] max-w-[280px]
        transition-all duration-200
        ${styles.border}
        ${styles.bg}
        ${selected ? "ring-2 ring-primary ring-offset-2 ring-offset-bg" : ""}
        ${isRunning ? "ring-2 ring-primary animate-pulse" : ""}
        ${isWaiting ? "ring-2 ring-warn" : ""}
        ${hasError ? "ring-2 ring-danger" : ""}
      `}
    >
      {/* Header */}
      <div
        className={`
          flex items-center gap-2 px-3 py-2 rounded-t-md
          ${styles.header} text-white
        `}
      >
        <Icon className="w-4 h-4 shrink-0" />
        <span className="text-sm font-medium truncate flex-1">
          {data.label}
        </span>
        {StatusIcon && (
          <StatusIcon className={`w-4 h-4 shrink-0 ${statusColor}`} />
        )}
      </div>

      {/* Body */}
      <div className="px-3 py-2">
        {/* Step type badge */}
        {typeBadge.trim().toLowerCase() !== data.label.trim().toLowerCase() && (
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs text-text-muted uppercase tracking-wide">
              {typeBadge}
            </span>
          </div>
        )}

        {/* Streaming output preview (for prompt nodes) */}
        {executionState?.streamingOutput && (
          <div className="mt-2 p-2 bg-surface rounded text-xs font-mono max-h-20 overflow-y-auto">
            {executionState.streamingOutput.slice(-200)}
            {executionState.status === "running" && (
              <span className="animate-pulse">|</span>
            )}
          </div>
        )}

        {/* Error message */}
        {errorMessage && (
          <div className="mt-2 p-2 bg-danger/10 rounded text-xs text-danger flex items-start gap-1">
            <AlertCircle className="w-3 h-3 mt-0.5 shrink-0" />
            <span className="line-clamp-2">{errorMessage}</span>
          </div>
        )}

        {/* Duration */}
        {executionState?.durationMs && (
          <div className="mt-2 text-xs text-text-subtle">
            {(executionState.durationMs / 1000).toFixed(2)}s
          </div>
        )}
      </div>

      {/* Input Handles */}
      {metadata?.inputs.map((input, idx) => (
        <Handle
          key={input.id}
          type="target"
          position={Position.Left}
          id={input.id}
          className={`
            !w-3 !h-3 !border-2 !border-surface
            ${PORT_COLORS[input.dataType] || PORT_COLORS.any}
          `}
          style={{
            top: `${((idx + 1) / (metadata.inputs.length + 1)) * 100}%`
          }}
        />
      ))}

      {/* Output Handles, labelled when there is more than one to tell apart */}
      {metadata?.outputs.map((output, idx) => {
        const top = `${((idx + 1) / (metadata.outputs.length + 1)) * 100}%`
        return (
          <Fragment key={output.id}>
            <Handle
              type="source"
              position={Position.Right}
              id={output.id}
              className={`
                !w-3 !h-3 !border-2 !border-surface
                ${PORT_COLORS[output.dataType] || PORT_COLORS.any}
              `}
              style={{ top }}
            />
            {metadata.outputs.length > 1 && (
              <span
                className="absolute left-full ml-2 -translate-y-full text-[11px] text-text-muted whitespace-nowrap pointer-events-none"
                style={{ top }}
              >
                <span className="sr-only">Output </span>
                {output.label}
              </span>
            )}
          </Fragment>
        )
      })}
    </div>
  )
})

WorkflowNode.displayName = "WorkflowNode"

// Build node types map for React Flow registration
export const buildWorkflowNodeTypes = (stepTypes: string[] = []) => {
  const mapping: Record<string, typeof WorkflowNode> = {}
  stepTypes.forEach((type) => {
    mapping[type] = WorkflowNode
  })
  mapping.default = WorkflowNode
  return mapping
}
