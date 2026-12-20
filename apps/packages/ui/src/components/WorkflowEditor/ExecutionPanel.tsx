/**
 * ExecutionPanel Component
 *
 * Displays workflow execution status, step progress,
 * and handles human-in-the-loop approvals.
 */

import { useEffect, useMemo, useRef, useState } from "react"
import { useConfirmDanger } from "@/components/Common/confirm-danger"
import {
  Button,
  Progress,
  Timeline,
  Empty,
  Input,
  Spin,
  Tag
} from "antd"
import {
  Play,
  Square,
  Pause,
  RotateCcw,
  CheckCircle2,
  XCircle,
  Clock,
  Loader2,
  Hand,
  ChevronRight
} from "lucide-react"
import { WorkflowRunInspector } from "@/components/Common/Workflow"
import { Alert } from "@/components/ui/primitives"
import type { StepExecutionStatus } from "@/types/workflow-editor"
import type { WorkflowEditorApi } from "@/hooks/useWorkflowEditorApi"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import { SafeRouterLink } from "@/components/Option/ResearchWorkspace/SafeRouterLink"
import { RunOutput } from "./RunOutput"
import { knownFailureFix } from "./failure-fixes"

const { TextArea } = Input

// Status configuration
const STATUS_CONFIG: Record<
  StepExecutionStatus,
  { color: string; icon: React.ReactNode; label: string }
> = {
  idle: {
    color: "gray",
    icon: <Clock className="w-4 h-4" />,
    label: "Idle"
  },
  queued: {
    color: "blue",
    icon: <Clock className="w-4 h-4" />,
    label: "Queued"
  },
  running: {
    color: "processing",
    icon: <Loader2 className="w-4 h-4 animate-spin" />,
    label: "Running"
  },
  success: {
    color: "success",
    icon: <CheckCircle2 className="w-4 h-4" />,
    label: "Success"
  },
  failed: {
    color: "error",
    icon: <XCircle className="w-4 h-4" />,
    label: "Failed"
  },
  skipped: {
    color: "default",
    icon: <ChevronRight className="w-4 h-4" />,
    label: "Skipped"
  },
  waiting_human: {
    color: "warning",
    icon: <Hand className="w-4 h-4" />,
    label: "Waiting"
  },
  waiting_approval: {
    color: "warning",
    icon: <Hand className="w-4 h-4" />,
    label: "Waiting Approval"
  },
  cancelled: {
    color: "default",
    icon: <XCircle className="w-4 h-4" />,
    label: "Cancelled"
  }
}

interface ExecutionPanelProps {
  className?: string
  api?: WorkflowEditorApi
}

export const ExecutionPanel = ({ className = "", api }: ExecutionPanelProps) => {
  const [inputJson, setInputJson] = useState(() => JSON.stringify(useWorkflowEditorStore.getState().pendingRunSubmission?.inputs ?? {}, null, 2))
  // Store state
  const nodes = useWorkflowEditorStore((s) => s.nodes)
  const runId = useWorkflowEditorStore((s) => s.runId)
  const pendingSubmission = useWorkflowEditorStore((s) => s.pendingRunSubmission)
  const status = useWorkflowEditorStore((s) => s.status)
  const nodeStates = useWorkflowEditorStore((s) => s.nodeStates)
  const selectedNodeIds = useWorkflowEditorStore((s) => s.selectedNodeIds)
  const selectNode = useWorkflowEditorStore((s) => s.selectNode)
  const pendingApproval = useWorkflowEditorStore((s) => s.pendingApproval)
  const error = useWorkflowEditorStore((s) => s.error)
  const startedAt = useWorkflowEditorStore((s) => s.startedAt)
  const completedAt = useWorkflowEditorStore((s) => s.completedAt)
  const runInvestigation = useWorkflowEditorStore((s) => s.runInvestigation)
  const runInvestigationLoading = useWorkflowEditorStore((s) => s.runInvestigationLoading)
  const runInvestigationError = useWorkflowEditorStore((s) => s.runInvestigationError)
  // A save error that names steps is shown once, in the editor's banner with its Show buttons.
  const hasSaveErrorSteps = useWorkflowEditorStore((s) => s.saveErrorStepIds.length > 0)

  // Store actions
  const resetExecution = useWorkflowEditorStore((s) => s.resetExecution)
  const confirmDanger = useConfirmDanger()
  const loadRunInvestigation = useWorkflowEditorStore((s) => s.loadRunInvestigation)

  // Calculate progress
  const progress = useMemo(() => {
    const executable = nodes.filter((node) => node.data.stepType !== "start" && node.data.stepType !== "end")
    const total = executable.length
    if (total === 0) return 0

    const completed = executable.filter(
      (node) => nodeStates[node.id]?.status === "success" || nodeStates[node.id]?.status === "skipped"
    ).length

    return Math.round((completed / total) * 100)
  }, [nodes, nodeStates])

  const [now, setNow] = useState(Date.now)
  // Intentional nullish checks below: null/undefined mean absent; epoch 0 is valid.
  useEffect(() => {
    if (startedAt == null || completedAt != null) return
    setNow(Date.now())
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [startedAt, completedAt])

  // Calculate elapsed time from the clock snapshot; completed runs stay fixed.
  const computedSeconds = useMemo(() => {
    if (startedAt == null) return null
    const end = completedAt ?? now
    return Math.max(0, Math.floor((end - startedAt) / 1000))
  }, [startedAt, completedAt, now])

  // ponytail: the client timer ticks past the end until the next poll (1.5 s) sees it, so the finished
  // figure can sit up to 2 s above the server's. A client clock more than 2 s ahead of the server's still
  // drops to the server's figure on finish. Upgrade path: estimate clock skew from a server Date header.
  // The last value shown, kept in state so React sees the adjustment (refs cannot be read in render).
  const [shown, setShown] = useState<{ runId: string | null; seconds: number }>({ runId, seconds: 0 })
  const last = shown.runId === runId ? shown.seconds : 0
  const seconds = computedSeconds == null ? null : computedSeconds < last && last - computedSeconds <= 2 ? last : computedSeconds
  if (seconds != null && (shown.runId !== runId || shown.seconds !== seconds)) setShown({ runId, seconds })
  const elapsed = seconds == null ? null : `${Math.floor(seconds / 60)}:${(seconds % 60).toString().padStart(2, "0")}`

  // Build timeline items from node states
  const selectedStepId = selectedNodeIds.length === 1 ? selectedNodeIds[0] : undefined
  const timelineItems = useMemo(() => {
    return nodes
      .filter((node) => nodeStates[node.id])
      .map((node) => {
        const state = nodeStates[node.id]
        const config = STATUS_CONFIG[state.status]

        return {
          key: node.id,
          color: config.color,
          dot: config.icon,
          children: (
            <div className="flex items-center justify-between gap-2">
              <div>
                <button
                  type="button"
                  aria-current={node.id === selectedStepId ? "true" : undefined}
                  onClick={() => selectNode(node.id, false, false)}
                  className={`text-left font-medium text-sm ${node.id === selectedStepId ? "underline" : ""}`}
                >
                  {node.data.label}
                </button>
                {state.durationMs && (
                  <div className="text-xs text-text-subtle">
                    {(state.durationMs / 1000).toFixed(2)}s
                  </div>
                )}
                {state.error && (
                  <div className="text-xs text-danger mt-1">
                    {state.error}
                  </div>
                )}
              </div>
              <Tag color={config.color}>{config.label}</Tag>
            </div>
          )
        }
      })
  }, [nodes, nodeStates, selectedStepId, selectNode])

  const selectedNode = selectedStepId && nodeStates[selectedStepId] ? nodes.find((node) => node.id === selectedStepId) : undefined
  const selectedState = selectedNode ? nodeStates[selectedNode.id] : undefined

  const handleStartRun = () => {
    void api?.run(inputJson)
  }

  const recommendation = runInvestigation?.primary_failure?.retry_recommendation
  const failureFix = knownFailureFix(runInvestigation?.primary_failure)
  const unsafeReason = { definition: "the workflow or its inputs need a change first.", policy: "a policy refused this step.", credential: "the model provider's API key needs fixing first." }[runInvestigation?.primary_failure?.category ?? ""] ?? "the server says repeating this step isn't safe."
  // When Approve, Reject or Retry settles and focus has fallen to the page (the clicked button was removed, or
  // disabled while pending) or is still where it was when the action started (a closing confirm dialog keeps it
  // until its animation ends): it moves to the panel heading, or back to the button if the button is still there.
  // Focus the user has moved elsewhere is left alone.
  const heading = useRef<HTMLHeadingElement>(null)
  const settled = useRef<{ button: HTMLElement; startFocus: Element | null } | null>(null)
  const [settledCount, setSettledCount] = useState(0)
  const pending = api?.pending === true
  useEffect(() => {
    if (!settled.current || pending) return
    const { button, startFocus } = settled.current
    settled.current = null
    const active = document.activeElement
    if (active === document.body || active === startFocus) (button.isConnected ? button : heading.current)?.focus()
  }, [settledCount, pending])
  const keepFocus = (button: HTMLElement, start: () => Promise<unknown> | undefined) => {
    const startFocus = document.activeElement
    void start()?.finally(() => { settled.current = { button, startFocus }; setSettledCount((count) => count + 1) })
  }

  const handleRetry = async (button: HTMLElement) => {
    if (recommendation === "conditional" && !(await confirmDanger({ title: "Retry the failed step?", content: "This step may already have had side effects, such as a message sent or a file written. Check them before retrying.", okText: "Retry" }))) return
    keepFocus(button, () => api?.retry())
  }

  const handleApprove = (event: React.MouseEvent<HTMLElement>) => {
    if (!pendingApproval) return
    keepFocus(event.currentTarget, () => api?.review("approve"))
  }

  const handleReject = (event: React.MouseEvent<HTMLElement>) => {
    if (!pendingApproval) return
    keepFocus(event.currentTarget, () => api?.review("reject"))
  }

  const isRunning = status === "running" || status === "queued"
  const isPaused = status === "paused"
  const isWaiting = status === "waiting_human" || status === "waiting_approval"
  const isIdle = status === "idle"
  const isCompleted = status === "completed" || status === "failed" || status === "cancelled"

  useEffect(() => {
    if (!api && status === "failed" && runId) void loadRunInvestigation(runId)
  }, [api, loadRunInvestigation, runId, status])

  return (
    <div className={`flex flex-col h-full ${className}`}>
      {/* Header */}
      <div className="p-3 border-b border-border">
        <div className="flex items-center justify-between mb-2">
          <h3 ref={heading} tabIndex={-1} className="text-sm font-semibold text-text-muted flex items-center gap-2">
            <Play className="w-4 h-4" />
            Execution
          </h3>
          {elapsed && (
            <span className="text-xs text-text-subtle">{elapsed}</span>
          )}
        </div>

        {/* Control buttons */}
        {isIdle && <div className="mb-3"><label htmlFor="workflow-run-inputs" className="text-xs font-medium">Run inputs (JSON object)</label><TextArea id="workflow-run-inputs" aria-label="Run inputs" value={inputJson} onChange={(event) => setInputJson(event.target.value)} rows={4} className="font-mono" /></div>}
        {isIdle && pendingSubmission && <Alert variant="warning" title="Run submission has an unknown outcome" className="mb-3">Retry the original inputs to recover the same server run. Starting a new attempt may repeat work already accepted by the server.<Button size="small" disabled={api?.pending} onClick={async () => { if (await confirmDanger({ title: "Reset this submission?", content: "A new run may repeat work already accepted by the server.", okText: "Reset" })) resetExecution() }}>Reset pending submission</Button></Alert>}
        {isIdle && api?.connectionError && <p id="workflow-run-disabled-reason" className="mb-2 text-xs text-text-muted">Connect to the tldw server to run workflows.</p>}
        <div className="flex items-center gap-2">
          {isIdle && (
            <Button
              type="primary"
              size="small"
              icon={<Play className="w-4 h-4" />}
              onClick={handleStartRun}
              disabled={!api?.ready || api.pending}
              aria-describedby={api?.connectionError ? "workflow-run-disabled-reason" : undefined}
              className="flex-1"
            >
              Start run
            </Button>
          )}

          {isRunning && (
            <>
              <Button
                size="small"
                icon={<Pause className="w-4 h-4" />}
                onClick={() => void api?.control("pause")}
                disabled={!api?.ready || api.pending}
                className="flex-1"
              >
                Pause
              </Button>
              <Button
                danger
                size="small"
                icon={<Square className="w-4 h-4" />}
                onClick={() => void api?.control("cancel")}
                disabled={!api?.ready || api.pending}
              >
                Stop
              </Button>
            </>
          )}

          {isPaused && (
            <>
              <Button
                type="primary"
                size="small"
                icon={<Play className="w-4 h-4" />}
                onClick={() => void api?.control("resume")}
                disabled={!api?.ready || api.pending}
                className="flex-1"
              >
                Resume
              </Button>
              <Button
                danger
                size="small"
                icon={<Square className="w-4 h-4" />}
                onClick={() => void api?.control("cancel")}
                disabled={!api?.ready || api.pending}
              >
                Stop
              </Button>
            </>
          )}

          {isCompleted && (
            <Button
              size="small"
              icon={<RotateCcw className="w-4 h-4" />}
              onClick={resetExecution}
              className="flex-1"
            >
              Reset
            </Button>
          )}
          {isWaiting && <Button danger size="small" disabled={!api?.ready || api.pending} onClick={() => void api?.control("cancel")}>Stop</Button>}
        </div>

        {/* Progress bar */}
        {(isRunning || isPaused || isWaiting) && (
          <Progress
            percent={progress}
            size="small"
            status={isWaiting ? "active" : isRunning ? "active" : "normal"}
            className="mt-3"
          />
        )}
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-3">
        {api?.error && !hasSaveErrorSteps && <Alert variant="error" title="Workflow request failed" className="mb-3">{api.error}</Alert>}
        {status === "completed" && <div className="mb-3"><h4 className="text-sm font-medium">Result</h4><RunOutput value={api?.output ?? undefined} emptyText="The run returned no result." /></div>}
        {/* Error display */}
        {error && (
          <Alert
            variant="error"
            title="Execution Error"
            className="mb-3"
          >
            {error}
          </Alert>
        )}

        {status === "failed" && runId && (
          <div className="mb-4">
            {failureFix && <Alert variant="info" className="mb-3">{failureFix.text} <SafeRouterLink to={failureFix.to}>{failureFix.linkLabel}</SafeRouterLink></Alert>}
            {(recommendation === "safe" || recommendation === "conditional") && (
              <Button size="small" icon={<RotateCcw className="w-4 h-4" />} onClick={(event) => void handleRetry(event.currentTarget)} disabled={!api?.ready || api.pending} className="mb-3">Retry failed step</Button>
            )}
            {recommendation === "unsafe" && <p className="mb-3 text-xs text-text-subtle">Retry isn't offered: {unsafeReason}</p>}
            {runInvestigationLoading ? (
              <div className="rounded-lg border border-border p-3">
                <Spin size="small" />
                <span className="ml-2 text-xs text-text-subtle">
                  Loading run diagnostics...
                </span>
              </div>
            ) : runInvestigationError ? (
              <Alert
                variant="warning"
                title="Diagnostics unavailable"
                action={{
                  label: "Retry diagnostics",
                  onClick: () => { if (api) void api.inspect(); else void loadRunInvestigation(runId) }
                }}
              >
                {runInvestigationError}
              </Alert>
            ) : runInvestigation ? (
              <WorkflowRunInspector investigation={runInvestigation} />
            ) : null}
          </div>
        )}

        {/* Pending approval */}
        {pendingApproval && (
          <div className="mb-4 p-3 bg-warn/10 rounded-lg border border-warn/30">
            <div className="flex items-start gap-2 mb-2">
              <Hand className="w-5 h-5 text-warn shrink-0" />
              <div>
                <div className="font-medium text-sm">
                  Approval required
                </div>
                <p className="text-xs text-text-muted mt-1">
                  {pendingApproval.promptMessage}
                </p>
              </div>
            </div>

            {/* Data preview */}
            <div className="mt-2">
              <h4 className="text-xs font-medium">{pendingApproval.reviewLabel}</h4>
              <RunOutput key={pendingApproval.id} value={pendingApproval.dataToReview} truncated={pendingApproval.dataTruncated} />
            </div>

            <div className="flex items-center gap-2 mt-3">
              <Button
                type="primary"
                size="small"
                icon={<CheckCircle2 className="w-4 h-4" />}
                onClick={handleApprove}
                disabled={!api?.ready || api.pending}
                className="flex-1"
              >
                Approve
              </Button>
              <Button
                danger
                size="small"
                icon={<XCircle className="w-4 h-4" />}
                onClick={handleReject}
                disabled={!api?.ready || api.pending}
                className="flex-1"
              >
                Reject
              </Button>
            </div>
          </div>
        )}

        {/* Timeline */}
        {timelineItems.length > 0 ? (
          <>
            <Timeline items={timelineItems} />
            {!selectedNode && <p className="mt-2 text-xs text-text-subtle">Select a step to see its output.</p>}
            {selectedNode && selectedState && (
              <div className="mt-2">
                <h4 className="text-sm font-medium">Output of "{selectedNode.data.label}"</h4>
                {selectedState.status === "waiting_human" || selectedState.status === "waiting_approval" ? (
                  <p className="text-xs text-text-subtle">Waiting for a reviewer.</p>
                ) : (
                  <RunOutput key={selectedNode.id} value={selectedState.output} truncated={selectedState.outputTruncated} />
                )}
              </div>
            )}
          </>
        ) : (
          <Empty
            image={Empty.PRESENTED_IMAGE_SIMPLE}
            description={
              isIdle
                ? "Select Start run to run the workflow."
                : "No steps executed yet"
            }
          />
        )}
      </div>

      {/* Run info */}
      {runId && (
        <div className="p-3 border-t border-border bg-surface">
          <div className="text-xs text-text-subtle">
            Run ID: <code className="font-mono">{runId}</code>
          </div>
        </div>
      )}
    </div>
  )
}

export default ExecutionPanel
