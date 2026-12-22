/**
 * WorkflowEditor Component
 *
 * Main workflow editor component that combines:
 * - Toolbar with workflow actions
 * - Canvas for visual editing
 * - Sidebar with palette, config, and execution panels
 */

import { useConfirmDanger } from "@/components/Common/confirm-danger"
import { Alert } from "@/components/ui/primitives"
import { SafeRouterLink } from "@/components/Option/ResearchWorkspace/SafeRouterLink"
import { useEffect, useCallback, useRef, useState, lazy, Suspense } from "react"
import {
  Button,
  Input,
  Tooltip,
  Dropdown,
  Segmented,
  Badge,
  Drawer,
  Modal,
  Popover,
  Select,
  message
} from "antd"
import {
  Save,
  Undo2,
  Redo2,
  Grid3X3,
  Map,
  FileDown,
  FileUp,
  Settings,
  Palette,
  Play,
  MoreVertical,
  AlertCircle,
  Plus,
  Trash2,
  PanelLeft,
  Pencil
} from "lucide-react"
import type {
  SidebarPanel,
  WorkflowInputValidator,
  WorkflowRunStatus
} from "@/types/workflow-editor"
import { useWorkflowEditorApi } from "@/hooks/useWorkflowEditorApi"
import { workflowCanvasKey } from "@/services/workflow-editor-definition"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import { stepLabel } from "@/services/workflow-editor/step-registry"
import { useDesktop } from "@/hooks/useMediaQuery"
import { WorkflowCanvas } from "./WorkflowCanvas"
import { NodePalette } from "./NodePalette"

const RUN_STATUS_LABELS: Record<WorkflowRunStatus, string> = {
  idle: "Not run",
  queued: "Queued",
  running: "Running",
  paused: "Paused",
  waiting_human: "Waiting for approval",
  waiting_approval: "Waiting for approval",
  completed: "Completed",
  failed: "Failed",
  cancelled: "Cancelled"
}

const LazyNodeConfigPanel = lazy(() =>
  import("./NodeConfigPanel").then((module) => ({
    default: module.NodeConfigPanel
  }))
)

const LazyExecutionPanel = lazy(() =>
  import("./ExecutionPanel").then((module) => ({
    default: module.ExecutionPanel
  }))
)

interface WorkflowEditorProps {
  className?: string
  validateInputs?: WorkflowInputValidator
}

export const WorkflowEditor = ({ className = "", validateInputs }: WorkflowEditorProps) => {
  const isDesktop = useDesktop()
  const api = useWorkflowEditorApi(validateInputs)

  // Store state
  const workflowName = useWorkflowEditorStore((s) => s.workflowName)
  const isDirty = useWorkflowEditorStore((s) => s.isDirty)
  const nodes = useWorkflowEditorStore((s) => s.nodes)
  const edges = useWorkflowEditorStore((s) => s.edges)
  const isMiniMapVisible = useWorkflowEditorStore((s) => s.isMiniMapVisible)
  const isGridVisible = useWorkflowEditorStore((s) => s.isGridVisible)
  const sidebarPanel = useWorkflowEditorStore((s) => s.sidebarPanel)
  const issues = useWorkflowEditorStore((s) => s.issues)
  const status = useWorkflowEditorStore((s) => s.status)
  const stepTypesStatus = useWorkflowEditorStore((s) => s.stepTypesStatus)
  const stepTypesError = useWorkflowEditorStore((s) => s.stepTypesError)
  const stepSchemas = useWorkflowEditorStore((s) => s.stepSchemas)
  const saveErrorStepIds = useWorkflowEditorStore((s) => s.saveErrorStepIds)
  const stepRegistry = useWorkflowEditorStore((s) => s.stepRegistry)

  // Store actions
  const setWorkflowMeta = useWorkflowEditorStore((s) => s.setWorkflowMeta)
  const newWorkflow = useWorkflowEditorStore((s) => s.newWorkflow)
  const saveWorkflow = useWorkflowEditorStore((s) => s.saveWorkflow)
  const toggleMiniMap = useWorkflowEditorStore((s) => s.toggleMiniMap)
  const toggleGrid = useWorkflowEditorStore((s) => s.toggleGrid)
  const setSidebarPanel = useWorkflowEditorStore((s) => s.setSidebarPanel)
  const undo = useWorkflowEditorStore((s) => s.undo)
  const redo = useWorkflowEditorStore((s) => s.redo)
  const canUndo = useWorkflowEditorStore((s) => s.canUndo)
  const canRedo = useWorkflowEditorStore((s) => s.canRedo)
  const validate = useWorkflowEditorStore((s) => s.validate)
  const clearCanvas = useWorkflowEditorStore((s) => s.clearCanvas)
  const loadStepTypes = useWorkflowEditorStore((s) => s.loadStepTypes)
  const selectNode = useWorkflowEditorStore((s) => s.selectNode)

  const [isEditing, setIsEditing] = useState(false)
  const [editName, setEditName] = useState(workflowName)
  const saveButton = useRef<HTMLButtonElement>(null)
  const nameChanged = isEditing && editName !== workflowName
  const hasUnsavedChanges = isDirty || nameChanged
  const confirmDanger = useConfirmDanger()
  const confirmDiscard = useCallback(
    (title: string, okText: string, content = "Your unsaved changes will be lost.") => confirmDanger({ title, content, okText }),
    [confirmDanger]
  )

  useEffect(() => {
    if (!hasUnsavedChanges) return
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault()
      event.returnValue = ""
    }
    window.addEventListener("beforeunload", warn)
    return () => window.removeEventListener("beforeunload", warn)
  }, [hasUnsavedChanges])
  const [isMobilePanelsOpen, setIsMobilePanelsOpen] = useState(false)
  const [isOpenPickerVisible, setIsOpenPickerVisible] = useState(false)
  const [isIssueListOpen, setIsIssueListOpen] = useState(false)
  const issueListTrigger = useRef<HTMLButtonElement>(null)
  const [selectedWorkflow, setSelectedWorkflow] = useState<number | undefined>()

  useEffect(() => {
    if (isDesktop) {
      setIsMobilePanelsOpen(false)
    }
  }, [isDesktop])

  // Load server-driven step types once
  useEffect(() => {
    if (api.ready && stepTypesStatus === "idle") {
      void loadStepTypes()
    }
  }, [api.ready, stepTypesStatus, loadStepTypes])

  // Validate on graph/config changes with a short debounce for typing comfort
  useEffect(() => {
    const timeoutId = window.setTimeout(() => {
      validate()
    }, 120)
    return () => window.clearTimeout(timeoutId)
  }, [nodes, edges, stepSchemas, validate])

  const handleSave = async () => {
    if (nameChanged) {
      setWorkflowMeta(editName, useWorkflowEditorStore.getState().workflowDescription)
      setIsEditing(false)
    }
    const saved = await api.save()
    if (saved) message.success(saved.clean ? `Workflow saved (version ${saved.version})` : `Version ${saved.version} saved; newer changes remain unsaved`)
  }

  useEffect(() => {
    const saveShortcut = (event: KeyboardEvent) => {
      const matches = (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s"
      if (!matches || event.defaultPrevented || event.isComposing || event.altKey || event.shiftKey) return
      event.preventDefault()
      if (!event.repeat) saveButton.current?.click()
    }
    window.addEventListener("keydown", saveShortcut)
    return () => window.removeEventListener("keydown", saveShortcut)
  }, [])

  const handleExport = useCallback(() => {
    const workflow = saveWorkflow()
    const blob = new Blob([JSON.stringify(workflow, null, 2)], {
      type: "application/json"
    })
    const url = URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = `${workflow.name.toLowerCase().replace(/\s+/g, "-")}.json`
    a.click()
    URL.revokeObjectURL(url)
    message.success("Workflow exported")
  }, [saveWorkflow])

  const importRevision = useRef(0)
  useEffect(() => () => { importRevision.current += 1 }, [])

  const handleImport = useCallback(async () => {
    const revision = ++importRevision.current
    const before = useWorkflowEditorStore.getState()
    const key = workflowCanvasKey(before.saveWorkflow())
    if (hasUnsavedChanges && !(await confirmDiscard("Replace the current workflow?", "Replace"))) return
    const input = document.createElement("input")
    input.type = "file"
    input.accept = ".json"
    input.onchange = async (e) => {
      const file = (e.target as HTMLInputElement).files?.[0]
      if (!file) return

      try {
        const text = await file.text()
        const workflow = JSON.parse(text)
        if (!Array.isArray(workflow.nodes) || !Array.isArray(workflow.edges) || typeof workflow.name !== "string") throw new Error("Malformed canvas")
        // The file picker and file read can both outlive the draft that was approved for replacement.
        if (revision !== importRevision.current) return
        const current = useWorkflowEditorStore.getState()
        if (current.ownerScopeKey !== before.ownerScopeKey || current.viewRevision !== before.viewRevision) return
        if (workflowCanvasKey(current.saveWorkflow()) !== key) {
          message.warning("Workflow changed during import. Review your draft before importing again.")
          return
        }
        current.loadWorkflow({ ...workflow, id: undefined, version: undefined })
        useWorkflowEditorStore.setState({ isDirty: true })
        message.success("Workflow imported")
      } catch {
        if (revision === importRevision.current) message.error("Failed to import workflow")
      }
    }
    input.click()
  }, [hasUnsavedChanges, confirmDiscard])

  const handleOpenRunPanel = useCallback(() => {
    setSidebarPanel("execution")
    if (!isDesktop) {
      setIsMobilePanelsOpen(true)
    }
  }, [isDesktop, setSidebarPanel])

  // Select a step and open its settings, wherever the panels are.
  const focusStep = useCallback((nodeId: string) => {
    selectNode(nodeId)
    if (!isDesktop) {
      setIsMobilePanelsOpen(true)
    }
  }, [isDesktop, selectNode])

  const handleNameEdit = useCallback(() => {
    if (isEditing) {
      setWorkflowMeta(editName, useWorkflowEditorStore.getState().workflowDescription)
    }
    setIsEditing(!isEditing)
  }, [isEditing, editName, setWorkflowMeta])

  const sidebarPanelOptions = [
    { value: "palette", icon: <Palette className="w-4 h-4" />, label: "Nodes" },
    { value: "config", icon: <Settings className="w-4 h-4" />, label: "Config" },
    { value: "execution", icon: <Play className="w-4 h-4" />, label: "Run" }
  ]

  const moreMenuItems = [
    {
      key: "new",
      icon: <Plus className="w-4 h-4" />,
      label: "New Workflow",
      onClick: async () => {
        if (!hasUnsavedChanges || (await confirmDiscard("Start a new workflow?", "Discard changes"))) newWorkflow()
      }
    },
    { type: "divider" as const },
    {
      key: "clear",
      icon: <Trash2 className="w-4 h-4" />,
      label: "Clear Canvas",
      danger: true,
      onClick: async () => {
        if (await confirmDiscard("Clear the canvas?", "Clear", "This removes every step from the canvas.")) clearCanvas()
      }
    }
  ]

  const errorCount = issues.filter((i) => i.severity === "error").length
  const warningCount = issues.filter((i) => i.severity === "warning").length
  const hasListedIssues = errorCount + warningCount > 0
  // The list unmounts with its last issue; it must not pop open again with the next one.
  useEffect(() => {
    if (!hasListedIssues) setIsIssueListOpen(false)
  }, [hasListedIssues])
  // Only the non-ready states are worth the user's attention.
  const stepTypesStatusLabel =
    stepTypesStatus === "loading"
      ? "Loading step types…"
      : stepTypesStatus === "error"
        ? "Step types unavailable"
        : null
  const count = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`
  // "1 error, 2 warnings"; empty when there are none.
  const issueCounts = [
    errorCount > 0 ? count(errorCount, "error") : "",
    warningCount > 0 ? count(warningCount, "warning") : ""
  ].filter(Boolean).join(", ")
  // "No issues found" only once the required checks have run and no error says otherwise.
  const validationSummaryLabel =
    issueCounts || (stepTypesStatus === "ready" && !api.error ? "No issues found" : null)
  const validationIssuesAriaLabel = `Validation issues: ${issueCounts}`

  const renderSidebarPanel = () => {
    if (sidebarPanel === "config") {
      return (
        <Suspense fallback={null}>
          <LazyNodeConfigPanel className="h-full" />
        </Suspense>
      )
    }

    if (sidebarPanel === "execution") {
      return (
        <Suspense fallback={null}>
          <LazyExecutionPanel className="h-full" api={api} />
        </Suspense>
      )
    }

    return <NodePalette className="h-full" />
  }

  const sidebarContent = (
    <>
      <div className="flex items-center p-2 border-b border-border">
        <Segmented
          size="small"
          value={sidebarPanel || "palette"}
          onChange={(value) => setSidebarPanel(value as SidebarPanel)}
          options={sidebarPanelOptions.map((opt) => ({
            value: opt.value,
            label: (
              <Tooltip title={opt.label}>
                <span className="inline-flex items-center justify-center">
                  <span aria-hidden="true">{opt.icon}</span>
                  <span className="sr-only">{opt.label}</span>
                </span>
              </Tooltip>
            ),
            title: opt.label
          }))}
          block
        />
      </div>

      <div className="flex-1 overflow-hidden">
        {renderSidebarPanel()}
      </div>
    </>
  )

  return (
    <div className={`flex flex-col h-full bg-bg ${className}`}>
      <h1 className="sr-only">Workflow Editor</h1>
      {/* Toolbar */}
      <div className="flex items-center gap-2 px-3 py-2 bg-surface border-b border-border">
        {/* Workflow name */}
        <div className="flex items-center gap-2 min-w-[200px]">
          {isEditing ? (
            <Input
              value={editName}
              onChange={(e) => {
                // The name is local until blur, so the stored canvas does not include it yet.
                importRevision.current += 1
                setEditName(e.target.value)
              }}
              onBlur={handleNameEdit}
              onPressEnter={handleNameEdit}
              size="small"
              autoFocus
              aria-label="Workflow name"
              className="max-w-[180px]"
            />
          ) : (
            <button
              onClick={() => {
                setEditName(workflowName)
                setIsEditing(true)
              }}
              aria-label={`Rename workflow "${workflowName}"`}
              title="Rename"
              className="flex items-center gap-1 min-w-0 max-w-[180px] text-sm font-medium text-text hover:text-primary"
            >
              <span className="truncate">{workflowName}</span>
              <Pencil className="w-3 h-3 shrink-0" aria-hidden="true" />
            </button>
          )}
          {hasUnsavedChanges && (
            <span className="text-xs text-text-subtle">*</span>
          )}
        </div>

        <div className="h-4 w-px bg-border" />

        {/* Undo/Redo */}
        <div className="flex items-center gap-1">
          <Tooltip title="Undo (Cmd+Z)">
            <Button
              type="text"
              size="small"
              aria-label="Undo"
              icon={<Undo2 className="w-4 h-4" />}
              disabled={!canUndo()}
              onClick={undo}
            />
          </Tooltip>
          <Tooltip title="Redo (Cmd+Shift+Z)">
            <Button
              type="text"
              size="small"
              aria-label="Redo"
              icon={<Redo2 className="w-4 h-4" />}
              disabled={!canRedo()}
              onClick={redo}
            />
          </Tooltip>
        </div>

        <div className="h-4 w-px bg-border" />

        {/* View controls */}
        <div className="flex items-center gap-1">
          {!isDesktop && (
            <Tooltip title="Open workflow panels">
              <Button
                type="text"
                size="small"
                aria-label="Open workflow panels"
                icon={<PanelLeft className="w-4 h-4" />}
                onClick={() => setIsMobilePanelsOpen(true)}
              />
            </Tooltip>
          )}
          <Tooltip title="Toggle Grid">
            <Button
              type={isGridVisible ? "primary" : "text"}
              size="small"
              aria-label="Toggle Grid"
              icon={<Grid3X3 className="w-4 h-4" />}
              onClick={toggleGrid}
            />
          </Tooltip>
          <Tooltip title="Toggle Minimap">
            <Button
              type={isMiniMapVisible ? "primary" : "text"}
              size="small"
              aria-label="Toggle Minimap"
              icon={<Map className="w-4 h-4" />}
              onClick={toggleMiniMap}
            />
          </Tooltip>
        </div>

        {/* Spacer */}
        <div className="flex-1" />

        {/* Validation status */}
        {hasListedIssues && (
          // Its own container, so the list is inserted right after the trigger.
          <span className="inline-flex">
            <Popover
              trigger="click"
              placement="bottomRight"
              open={isIssueListOpen}
              onOpenChange={setIsIssueListOpen}
              destroyOnHidden
              // Next to its trigger, so the list follows it in tab order.
              getPopupContainer={(trigger) => trigger.parentElement ?? document.body}
              content={
                <ul className="max-w-xs space-y-1">
                  {issues.map((issue) => {
                    const node = nodes.find((n) => n.id === issue.nodeId)
                    return (
                      <li key={issue.id} className="flex items-start gap-1 text-xs">
                        <AlertCircle
                          className={`w-3 h-3 shrink-0 mt-0.5 ${
                            issue.severity === "error" ? "text-danger" : "text-warn"
                          }`}
                        />
                        <span className="flex-1">{issue.message}</span>
                        {node && (
                          <Button
                            type="link"
                            size="small"
                            className="h-auto p-0"
                            aria-label={`Show step "${stepLabel(node, stepRegistry)}"`}
                            onClick={() => {
                              setIsIssueListOpen(false)
                              // The list is destroyed with focus inside it; keep focus on the page.
                              issueListTrigger.current?.focus()
                              focusStep(node.id)
                            }}
                          >
                            Show step
                          </Button>
                        )}
                      </li>
                    )
                  })}
                </ul>
              }
            >
              <Badge
                count={errorCount || warningCount}
                color={errorCount > 0 ? "red" : "orange"}
                size="small"
              >
                <Button
                  ref={issueListTrigger}
                  type="text"
                  size="small"
                  aria-label={validationIssuesAriaLabel}
                  aria-expanded={isIssueListOpen}
                  icon={
                    <AlertCircle
                      className={`w-4 h-4 ${
                        errorCount > 0 ? "text-danger" : "text-warn"
                      }`}
                    />
                  }
                />
              </Badge>
            </Popover>
          </span>
        )}

        {/* Save button */}
        <Tooltip
          title={
            api.connectionError
              ? "Connect to the tldw server to save"
              : !api.ready
                ? "Connecting to the tldw server…"
                : !hasUnsavedChanges
                  ? "No unsaved changes"
                  : "Save (Ctrl/Cmd+S)"
          }
        >
          {/* antd's Tooltip replaces its child's aria-describedby, so the Button sits in a span. */}
          <span className="inline-flex">
            <Button
              ref={saveButton}
              aria-describedby={api.connectionError ? "workflow-connection-notice" : undefined}
              aria-keyshortcuts="Control+S Meta+S"
              type="primary"
              size="small"
              icon={<Save className="w-4 h-4" />}
              onClick={handleSave}
              disabled={!hasUnsavedChanges || !api.ready || api.pending}
              loading={api.pending}
            >
              Save
            </Button>
          </span>
        </Tooltip>

        {/* More menu */}
        <Dropdown
          menu={{ items: moreMenuItems }}
          trigger={["click"]}
          placement="bottomRight"
        >
          <Tooltip title="More actions">
            <Button
              type="text"
              size="small"
              aria-label="More actions"
              icon={<MoreVertical className="w-4 h-4" />}
            />
          </Tooltip>
        </Dropdown>
      </div>

      <section
        aria-label="Workflow editor status summary"
        className="flex flex-wrap items-center gap-2 border-b border-border bg-surface2 px-3 py-2 text-xs text-text-muted"
        data-testid="workflow-editor-status-summary"
      >
        {stepTypesStatusLabel ? (
          <span className="inline-flex items-center rounded-full border border-border bg-surface px-2 py-0.5 font-medium text-text">
            {stepTypesStatusLabel}
          </span>
        ) : null}
        {stepTypesError ? (
          <span className="max-w-full truncate text-state-error">{stepTypesError}</span>
        ) : null}
        {validationSummaryLabel ? (
          <span className="inline-flex items-center rounded-full border border-border bg-surface px-2 py-0.5 font-medium text-text">
            {validationSummaryLabel}
          </span>
        ) : null}
        <span className="inline-flex items-center rounded-full border border-border bg-surface px-2 py-0.5 font-medium text-text">
          {hasUnsavedChanges ? "Unsaved changes" : useWorkflowEditorStore.getState().workflowId ? `Saved version ${useWorkflowEditorStore.getState().workflowVersion}` : "Not saved on server"}
        </span>
        {status !== "idle" ? (
          <span className="inline-flex items-center rounded-full border border-border bg-surface px-2 py-0.5 font-medium text-text">
            {`Run ${RUN_STATUS_LABELS[status].toLowerCase()}`}
          </span>
        ) : null}
        <div className="ml-auto flex flex-wrap items-center gap-1">
          <Button size="small" aria-label="Open saved workflow" disabled={!api.ready || api.pending} onClick={() => { setSelectedWorkflow(undefined); setIsOpenPickerVisible(true); void api.list() }}>Open saved</Button>
          <Button
            size="small"
            aria-label="Import workflow"
            icon={<FileUp className="w-4 h-4" />}
            onClick={handleImport}
          >
            Import
          </Button>
          <Button
            size="small"
            aria-label="Export workflow"
            icon={<FileDown className="w-4 h-4" />}
            onClick={handleExport}
          >
            Export
          </Button>
          <Button
            size="small"
            aria-label="Open run panel"
            icon={<Play className="w-4 h-4" />}
            onClick={handleOpenRunPanel}
          >
            Run
          </Button>
        </div>
      </section>

      {api.connectionError && (
        <Alert variant="warning" title="Not connected to the tldw server" className="mx-3 my-2">
          <span id="workflow-connection-notice">{api.connectionError} Save and Run stay off until the editor connects.</span>{" "}
          <SafeRouterLink to="/settings/tldw">Open server settings</SafeRouterLink>
        </Alert>
      )}

      {/* The Run panel shows other errors itself; a save error needs this banner's Show buttons. */}
      {api.error && (sidebarPanel !== "execution" || saveErrorStepIds.length > 0) && (
        <div role="alert" className="flex flex-wrap items-center gap-2 px-3 py-2 text-danger">
          <span>{api.error}</span>
          {saveErrorStepIds.map((id) => {
            const node = nodes.find((n) => n.id === id)
            return node ? (
              <Button key={id} size="small" onClick={() => focusStep(id)}>
                {`Show "${stepLabel(node, stepRegistry)}"`}
              </Button>
            ) : null
          })}
        </div>
      )}
      <Modal title="Open saved workflow" open={isOpenPickerVisible} onCancel={() => setIsOpenPickerVisible(false)} okText="Open" confirmLoading={api.pending} okButtonProps={{ "aria-label": "Open selected workflow", disabled: selectedWorkflow === undefined || api.pending }} onOk={async () => {
        if (selectedWorkflow === undefined || (hasUnsavedChanges && !(await confirmDiscard("Discard unsaved changes?", "Discard and open")))) return
        if (await api.open(selectedWorkflow)) setIsOpenPickerVisible(false)
      }}>
        {api.error && <div role="alert">{api.error}</div>}
        <Select aria-label="Saved workflow" className="w-full" value={selectedWorkflow} onChange={setSelectedWorkflow} placeholder="Choose a saved workflow" loading={api.pending} options={api.definitions.filter((definition) => definition.is_active).map((definition) => ({ value: definition.id, label: `${definition.name} — version ${definition.version}` }))} />
      </Modal>

      {/* Main content */}
      <div className="flex flex-1 overflow-hidden">
        {/* Sidebar (desktop only) */}
        {isDesktop && (
          <div className="w-72 flex flex-col bg-surface border-r border-border">
            {sidebarContent}
          </div>
        )}

        {/* Canvas */}
        <div className="flex-1 overflow-hidden">
          <WorkflowCanvas />
        </div>
      </div>

      {!isDesktop && (
        <Drawer
          title="Workflow panels"
          placement="left"
          open={isMobilePanelsOpen}
          onClose={() => setIsMobilePanelsOpen(false)}
          styles={{
            wrapper: { width: 320 },
            body: { padding: 0, display: "flex", flexDirection: "column" }
          }}
        >
          {sidebarContent}
        </Drawer>
      )}

      {/* Status bar */}
      <div className="flex items-center justify-between px-3 py-1 bg-surface border-t border-border text-xs text-text-subtle">
        <div className="flex items-center gap-3">
          <span>
            {useWorkflowEditorStore.getState().nodes.length} nodes
          </span>
          <span>
            {useWorkflowEditorStore.getState().edges.length} connections
          </span>
        </div>
        <div className="flex items-center gap-2">
          {status !== "idle" && (
            <span className="flex items-center gap-1">
              <span
                className={`w-2 h-2 rounded-full ${
                  status === "running"
                    ? "bg-primary animate-pulse"
                    : status === "completed"
                    ? "bg-success"
                    : status === "failed"
                    ? "bg-danger"
                    : "bg-warn"
                }`}
              />
              {RUN_STATUS_LABELS[status]}
            </span>
          )}
        </div>
      </div>
    </div>
  )
}

export default WorkflowEditor
