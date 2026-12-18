import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import type { WorkflowEdge, WorkflowNode } from "@/types/workflow-editor"
import { WorkflowEditor } from "../WorkflowEditor"

const io = vi.hoisted(() => ({ request: vi.fn(), loadOwner: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: (...args: unknown[]) => io.request(...args) }))
vi.mock("@/services/service-prompts", () => ({ loadServicePromptSnapshot: (...args: unknown[]) => io.loadOwner(...args) }))

vi.mock("@/hooks/useMediaQuery", () => ({
  useDesktop: () => false
}))

vi.mock("../WorkflowCanvas", () => ({
  WorkflowCanvas: () => <div data-testid="workflow-canvas">Canvas</div>
}))

vi.mock("../NodePalette", () => ({
  NodePalette: () => <div data-testid="panel-palette">Palette Panel</div>
}))

vi.mock("../NodeConfigPanel", () => ({
  NodeConfigPanel: () => <div data-testid="panel-config">Config Panel</div>
}))

vi.mock("../ExecutionPanel", () => ({
  ExecutionPanel: () => <div data-testid="panel-execution">Execution Panel</div>
}))

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

const originalState = {
  newWorkflow: useWorkflowEditorStore.getState().newWorkflow,
  loadStepTypes: useWorkflowEditorStore.getState().loadStepTypes,
  validate: useWorkflowEditorStore.getState().validate,
  canUndo: useWorkflowEditorStore.getState().canUndo,
  canRedo: useWorkflowEditorStore.getState().canRedo
}

beforeEach(() => {
  io.request.mockReset()
  const owner = new AbortController()
  io.loadOwner.mockResolvedValue({ scopeKey: "owner-1", requestScope: { config: { serverUrl: "http://workflow.test", authMode: "single-user", authSource: "cookie-session" }, userId: "1" }, scopeSignal: owner.signal, scopeInvalidatedSignal: owner.signal, release: vi.fn() })
  useWorkflowEditorStore.setState({
    workflowName: "Untitled Workflow",
    isDirty: false,
    nodes: [],
    edges: [],
    isMiniMapVisible: true,
    isGridVisible: true,
    sidebarPanel: "palette",
    selectedNodeIds: [],
    issues: [],
    status: "idle",
    stepTypesStatus: "ready",
    newWorkflow: vi.fn(),
    loadStepTypes: vi.fn().mockResolvedValue(undefined),
    validate: vi.fn(() => ({ isValid: true, issues: [] })),
    canUndo: vi.fn(() => false),
    canRedo: vi.fn(() => false)
  })
})

afterEach(() => {
  cleanup()
  useWorkflowEditorStore.setState({
    newWorkflow: originalState.newWorkflow,
    loadStepTypes: originalState.loadStepTypes,
    validate: originalState.validate,
    canUndo: originalState.canUndo,
    canRedo: originalState.canRedo
  })
})

describe("WorkflowEditor responsive layout", () => {
  it("surfaces compact workflow readiness before the canvas", () => {
    useWorkflowEditorStore.setState({
      isDirty: true,
      stepTypesStatus: "ready",
      issues: [
        {
          id: "error-1",
          severity: "error",
          message: "Prompt node is missing a model"
        },
        {
          id: "warn-1",
          severity: "warning",
          message: "Workflow has no description"
        }
      ]
    })

    render(<WorkflowEditor />)

    const summary = screen.getByTestId("workflow-editor-status-summary")
    expect(summary).not.toHaveTextContent(/step types/i)
    expect(summary).toHaveTextContent("1 error")
    expect(summary).toHaveTextContent("1 warning")
    expect(summary).toHaveTextContent("Unsaved changes")
    expect(
      screen.getByRole("button", { name: "Open workflow panels" })
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Import workflow" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Export workflow" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Open run panel" })).toBeInTheDocument()
  })

  it("names workflow step-type loading and failure states", () => {
    useWorkflowEditorStore.setState({
      stepTypesStatus: "loading"
    })

    const { rerender } = render(<WorkflowEditor />)

    expect(screen.getByTestId("workflow-editor-status-summary")).toHaveTextContent(
      "Loading step types…"
    )

    useWorkflowEditorStore.setState({
      stepTypesStatus: "error",
      stepTypesError: "Step type registry unavailable"
    })
    rerender(<WorkflowEditor />)

    expect(screen.getByTestId("workflow-editor-status-summary")).toHaveTextContent(
      "Step types unavailable"
    )
    expect(screen.getByTestId("workflow-editor-status-summary")).toHaveTextContent(
      "Step type registry unavailable"
    )
  })

  it("shows a named validation-ready state when there are no issues", () => {
    render(<WorkflowEditor />)

    expect(screen.getByTestId("workflow-editor-status-summary")).toHaveTextContent(
      "No issues found"
    )
  })

  it("states a waiting run in words and hides the idle run status", () => {
    useWorkflowEditorStore.setState({ status: "waiting_human" })
    const { rerender } = render(<WorkflowEditor />)
    const summary = screen.getByTestId("workflow-editor-status-summary")
    expect(summary).toHaveTextContent("Run waiting for approval")
    expect(document.body).not.toHaveTextContent("waiting_human")

    useWorkflowEditorStore.setState({ status: "idle" })
    rerender(<WorkflowEditor />)
    expect(within(summary).queryByText(/^Run /)).toBeNull()
  })

  it("keeps Import and Export out of the More menu", async () => {
    render(<WorkflowEditor />)
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    expect(await screen.findByText("New Workflow")).toBeInTheDocument()
    expect(screen.queryByRole("menuitem", { name: /^(Import|Export)$/ })).toBeNull()
    expect(screen.getByRole("button", { name: "Import workflow" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Export workflow" })).toBeInTheDocument()
  })

  it("opens workflow panels in a drawer on non-desktop viewports", () => {
    render(<WorkflowEditor />)

    expect(screen.getByTestId("workflow-canvas")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Open workflow panels" })
    ).toBeInTheDocument()
    expect(screen.queryByText("Workflow panels")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Open workflow panels" }))

    expect(screen.getByText("Workflow panels")).toBeInTheDocument()
    expect(screen.getByTestId("panel-palette")).toBeInTheDocument()
  })

  it("includes validation issue counts in the icon-only control label", () => {
    useWorkflowEditorStore.setState({
      issues: [
        {
          id: "warn-1",
          severity: "warning",
          message: "Configuration warning"
        },
        {
          id: "warn-2",
          severity: "warning",
          message: "Another warning"
        }
      ]
    })

    render(<WorkflowEditor />)

    expect(
      screen.getByRole("button", {
        name: "Validation issues: 2 warnings"
      })
    ).toBeInTheDocument()
  })

  it("renders the selected non-default sidebar panel through its lazy boundary", async () => {
    useWorkflowEditorStore.setState({
      sidebarPanel: "config"
    })

    render(<WorkflowEditor />)

    fireEvent.click(screen.getByRole("button", { name: "Open workflow panels" }))
    expect(await screen.findByTestId("panel-config")).toBeInTheDocument()
    expect(screen.queryByTestId("panel-execution")).not.toBeInTheDocument()
  })
})

const logCanvas: { nodes: WorkflowNode[]; edges: WorkflowEdge[] } = {
  nodes: [
    { id: "s", type: "start", position: { x: 0, y: 0 }, data: { label: "Start", stepType: "start", config: {} } },
    { id: "n1", type: "log", position: { x: 200, y: 0 }, data: { label: "Log", stepType: "log", config: {} } },
    { id: "e", type: "end", position: { x: 400, y: 0 }, data: { label: "End", stepType: "end", config: {} } }
  ],
  edges: [
    { id: "e1", source: "s", target: "n1" },
    { id: "e2", source: "n1", target: "e" }
  ]
}

describe("WorkflowEditor points errors at their step", () => {
  it.each(["click", "Enter"])("lists the validation issues on %s and shows the step", async (how) => {
    const user = userEvent.setup()
    useWorkflowEditorStore.setState({
      ...logCanvas,
      issues: [
        { id: "required-n1-message", nodeId: "n1", field: "message", severity: "error", message: "Log: Message is required" }
      ]
    })
    render(<WorkflowEditor />)
    const button = screen.getByRole("button", { name: "Validation issues: 1 errors" })
    expect(screen.queryByText("Log: Message is required")).toBeNull()

    if (how === "click") await user.click(button)
    else {
      button.focus()
      await user.keyboard("{Enter}")
    }
    expect(await screen.findByText("Log: Message is required")).toBeInTheDocument()
    expect(button).toHaveAttribute("aria-expanded", "true")
    const show = screen.getByRole("button", { name: 'Show step "Log"' })
    expect(show).toHaveTextContent(/^Show step$/)
    // The list sits right after its trigger, so Tab reaches it before Save.
    expect(show.compareDocumentPosition(screen.getByRole("button", { name: "Save" })) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    await user.click(show)
    expect(useWorkflowEditorStore.getState().selectedNodeIds).toEqual(["n1"])
    expect(useWorkflowEditorStore.getState().sidebarPanel).toBe("config")
    expect(screen.getByText("Workflow panels")).toBeInTheDocument()
    // The list leaves after antd's close animation, which jsdom ends at its deadline.
    await waitFor(() => expect(screen.queryByText("Log: Message is required")).toBeNull(), { timeout: 3000 })
    expect(button).toHaveAttribute("aria-expanded", "false")
  })

  it("offers to show the step a failed save names", async () => {
    io.request.mockImplementation(async ({ path }: { path: string }) => {
      if (path === "/api/v1/workflows/preflight") return { valid: false, errors: [{ code: "definition_invalid", message: "Invalid config for step 'n1': missing required field 'message'", step_id: null }], warnings: [] }
      throw new Error(`Unexpected request: ${path}`)
    })
    useWorkflowEditorStore.setState({ ...logCanvas, isDirty: true })
    render(<WorkflowEditor />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    const show = await screen.findByRole("button", { name: 'Show "Log"' })
    expect(show.closest('[role="alert"]')).toHaveTextContent('Invalid config for step "Log"')
    fireEvent.click(show)
    expect(useWorkflowEditorStore.getState().selectedNodeIds).toEqual(["n1"])
    expect(useWorkflowEditorStore.getState().sidebarPanel).toBe("config")
    // Selecting the step is not an edit: the error and its button stay.
    expect(show).toBeInTheDocument()
    expect(show.closest('[role="alert"]')).toHaveTextContent('Invalid config for step "Log"')
  })
})
