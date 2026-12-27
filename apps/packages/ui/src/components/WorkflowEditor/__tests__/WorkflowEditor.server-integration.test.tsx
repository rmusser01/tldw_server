import { MemoryRouter } from "react-router-dom"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import { WorkflowEditor } from "../WorkflowEditor"
import { validateWithAjv } from "../../../../../../tldw-frontend/lib/ajv"
import { compileWorkflowCanvas, workflowCanvasKey } from "@/services/workflow-editor-definition"

const io = vi.hoisted(() => ({ request: vi.fn(), loadOwner: vi.fn(), ownerController: undefined as AbortController | undefined }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: (...args: unknown[]) => io.request(...args) }))
vi.mock("@/services/service-prompts", () => ({ loadServicePromptSnapshot: (...args: unknown[]) => io.loadOwner(...args) }))
vi.mock("@/hooks/useMediaQuery", () => ({ useDesktop: () => true }))
vi.mock("../WorkflowCanvas", () => ({ WorkflowCanvas: () => <div aria-label="Workflow canvas" /> }))
vi.mock("../NodePalette", () => ({ NodePalette: () => <div>Palette</div> }))

const initialState = useWorkflowEditorStore.getState()

// Each test mounts the whole editor, which runs close to the 15 s default on a busy machine.
vi.setConfig({ testTimeout: 30_000 })

// The run panel is lazy; its cold load takes longer than Testing Library's 1 s wait.
beforeAll(async () => {
  await import("../ExecutionPanel")
}, 60_000)
const validateInputs = (data: unknown, schema: Record<string, unknown>) => validateWithAjv(data, schema, { strict: true })
const nodes = [
  { id: "start", type: "start", position: { x: 0, y: 0 }, data: { label: "Start", stepType: "start", config: { inputSchema: { type: "object", properties: { text: { type: "string" } }, required: ["text"] } } } },
  { id: "clean", type: "step", position: { x: 200, y: 0 }, data: { label: "Text Clean", stepType: "text_clean", config: { text: "{{ inputs.text }}", operations: ["strip"] } } },
  { id: "render", type: "step", position: { x: 400, y: 0 }, data: { label: "Template Render", stepType: "template_render", config: { template: "Clean: {{ prev.text }}" } } },
  { id: "end", type: "end", position: { x: 600, y: 0 }, data: { label: "End", stepType: "end", config: {} } }
]
const edges = [
  { id: "e1", source: "start", target: "clean", sourceHandle: "output", targetHandle: "input" },
  { id: "e2", source: "clean", target: "render", sourceHandle: "output", targetHandle: "input" },
  { id: "e3", source: "render", target: "end", sourceHandle: "output", targetHandle: "input" }
]

beforeEach(() => {
  window.sessionStorage.clear()
  io.request.mockReset()
  io.loadOwner.mockReset()
  const ownerController = new AbortController()
  io.ownerController = ownerController
  io.loadOwner.mockResolvedValue({
    scopeKey: "workflow-owner-1", requestScope: { userId: "1", config: { serverUrl: "http://workflow.test", authMode: "single-user", authSource: "cookie-session" } },
    scopeSignal: ownerController.signal, scopeInvalidatedSignal: ownerController.signal, release: vi.fn()
  })
  io.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path.endsWith("/preflight")) return { valid: true, errors: [], warnings: [] }
    if (path === "/api/v1/workflows") return { id: 17, name: "C12 text workflow", version: 1, description: "", tags: [], is_active: true }
    throw new Error(`Unexpected request: ${path}`)
  })
  useWorkflowEditorStore.setState({ ...initialState, nodes: structuredClone(nodes), edges: structuredClone(edges), workflowName: "C12 text workflow", isDirty: true, stepTypesStatus: "ready", sidebarPanel: "execution" })
})
afterEach(() => {
  cleanup()
  useWorkflowEditorStore.setState(initialState, true)
  vi.restoreAllMocks()
})

describe("workflow editor server integration", () => {
  it("shows that the workflow name can be renamed", async () => {
    render(<WorkflowEditor validateInputs={validateInputs} />)
    const rename = await screen.findByRole("button", { name: 'Rename workflow "C12 text workflow"' })
    expect(rename).toHaveTextContent("C12 text workflow")
    expect(rename).toHaveAttribute("title", "Rename")
    fireEvent.click(rename)
    expect(await screen.findByRole("textbox", { name: "Workflow name" })).toBeInTheDocument()
  })

  it("keeps the rename cue visible beside a long name", async () => {
    const longName = "A very long workflow name ".repeat(3).trim()
    useWorkflowEditorStore.setState({ workflowName: longName })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    const rename = await screen.findByRole("button", { name: `Rename workflow "${longName}"` })
    expect(rename.querySelector("svg")).not.toBeNull()
    expect(within(rename).getByText(longName)).toHaveClass("truncate")
    expect(rename).not.toHaveClass("truncate")
  })

  it("links to server settings when the server is not configured and says why Save and Run are off", async () => {
    const notConfigured = "tldw server is not configured. Open Settings → tldw server and set the server URL and API key."
    io.loadOwner.mockRejectedValue(new Error(notConfigured))
    render(<MemoryRouter><WorkflowEditor validateInputs={validateInputs} /></MemoryRouter>)
    const alert = await screen.findByRole("alert", undefined, { timeout: 5000 })
    expect(within(alert).getByText("Not connected to the tldw server")).toBeInTheDocument()
    expect(alert).toHaveTextContent(notConfigured)
    expect(alert).toHaveTextContent("Save and Run stay off until the editor connects.")
    expect(within(alert).getByRole("link", { name: "Open server settings" })).toHaveAttribute("href", "/settings/tldw")
    const notice = document.getElementById("workflow-connection-notice")
    expect(notice).not.toBeNull()
    expect(alert).toContainElement(notice)
    expect(screen.getByRole("button", { name: "Save" })).toHaveAttribute("aria-describedby", "workflow-connection-notice")
    const reason = await screen.findByText("Connect to the tldw server to run workflows.")
    expect(reason).toHaveAttribute("id", "workflow-run-disabled-reason")
    expect(screen.getByRole("button", { name: "Start run" })).toHaveAttribute("aria-describedby", "workflow-run-disabled-reason")
    expect(screen.getAllByText(notConfigured, { exact: false })).toHaveLength(1)
  })

  it("saves a real private definition before acknowledging Save", async () => {
    render(<WorkflowEditor validateInputs={validateInputs} />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({
      path: "/api/v1/workflows", method: "POST", body: expect.objectContaining({ name: "C12 text workflow", visibility: "private", steps: [
        expect.objectContaining({ id: "clean", type: "text_clean", config: nodes[1].data.config }),
        expect.objectContaining({ id: "render", type: "template_render", config: nodes[2].data.config })
      ] })
    })))
    expect(useWorkflowEditorStore.getState().workflowId).toBe("17")
    expect(useWorkflowEditorStore.getState().isDirty).toBe(false)
  })

  it("refuses Run without required input and never invents a run ID", async () => {
    const canvas = useWorkflowEditorStore.getState().saveWorkflow()
    useWorkflowEditorStore.setState({ workflowId: "17", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(canvas), isDirty: false })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    const panel = await screen.findByRole("heading", { name: "Execution" })
    const execution = panel.closest("div")?.parentElement?.parentElement
    expect(execution).not.toBeNull()
    await waitFor(() => expect(within(execution as HTMLElement).getByRole("button", { name: "Start run" })).toBeEnabled())
    fireEvent.click(within(execution as HTMLElement).getByRole("button", { name: "Start run" }))
    await act(async () => { await Promise.resolve() })
    expect(useWorkflowEditorStore.getState().runId).toBeNull()
    expect(io.request.mock.calls.some(([request]) => request.path.includes("/run"))).toBe(false)
    expect(await screen.findByText(/must have required property 'text'/)).toBeInTheDocument()
  })

  it("keeps changes dirty after a failed Save and allows retry", async () => {
    io.request.mockRejectedValueOnce(new Error("Permission denied"))
    render(<WorkflowEditor validateInputs={validateInputs} />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    expect(await screen.findByText("Permission denied")).toBeInTheDocument()
    expect(useWorkflowEditorStore.getState().isDirty).toBe(true)
    expect(useWorkflowEditorStore.getState().workflowId).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(useWorkflowEditorStore.getState().workflowId).toBe("17"))
    expect(useWorkflowEditorStore.getState().isDirty).toBe(false)
  })

  it("offers to show the step a failed save names while the Run panel is open, saying it once", async () => {
    io.request.mockImplementation(async ({ path }: { path: string }) => {
      if (path.endsWith("/preflight")) return { valid: false, errors: [{ code: "definition_invalid", message: "Invalid config for step 'clean': missing required field 'text'", step_id: null }], warnings: [] }
      throw new Error(`Unexpected request: ${path}`)
    })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    expect(await screen.findByRole("heading", { name: "Execution" })).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Save" }))

    const show = await screen.findByRole("button", { name: 'Show "Text Clean"' })
    expect(screen.getAllByText(`Invalid config for step "Text Clean": missing required field 'text'`)).toHaveLength(1)
    fireEvent.click(show)
    expect(useWorkflowEditorStore.getState().selectedNodeIds).toEqual(["clean"])
    expect(useWorkflowEditorStore.getState().sidebarPanel).toBe("config")
  })

  it("dispatches valid inputs once and displays actual server steps and output", async () => {
    const canvas = useWorkflowEditorStore.getState().saveWorkflow()
    useWorkflowEditorStore.setState({ workflowId: "17", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(canvas), isDirty: false })
    const actualRun = { run_id: "server-run-44", workflow_id: 17, user_id: "1", definition_version: 1, inputs: { text: "hello" }, status: "succeeded", outputs: { text: "Clean: hello" } }
    io.request.mockImplementation(async ({ path }: { path: string }) => {
      if (path.endsWith("/run?mode=async")) return { ...actualRun, status: "queued", outputs: null }
      if (path.endsWith("/steps")) return { run_id: actualRun.run_id, steps: [{ step_id: "clean", status: "succeeded" }, { step_id: "render", status: "succeeded" }] }
      if (path.endsWith("/server-run-44")) return actualRun
      throw new Error(`Unexpected request: ${path}`)
    })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    const inputs = await screen.findByRole("textbox", { name: "Run inputs" })
    fireEvent.change(inputs, { target: { value: '{"text":"hello"}' } })
    const runButton = within(inputs.parentElement!.parentElement!).getByRole("button", { name: "Start run" })
    await waitFor(() => expect(runButton).toBeEnabled())
    fireEvent.click(runButton)
    fireEvent.click(runButton)
    expect(await screen.findByText(/Clean: hello/)).toBeInTheDocument()
    expect(useWorkflowEditorStore.getState().status).toBe("completed")
    expect(useWorkflowEditorStore.getState().runId).toBe("server-run-44")
    expect(Object.values(useWorkflowEditorStore.getState().nodeStates).map((step) => step.status)).toEqual(["success", "success"])
    const dispatches = io.request.mock.calls.map(([request]) => request).filter((request) => request.path.endsWith("/run?mode=async"))
    expect(dispatches).toHaveLength(1)
    expect(dispatches[0]).toEqual(expect.objectContaining({ path: "/api/v1/workflows/17/run?mode=async", method: "POST", body: { inputs: { text: "hello" }, validation_mode: "block", idempotency_key: expect.any(String) }, headers: { "X-TLDW-Expected-User-ID": "1" }, servicePromptConfig: expect.objectContaining({ expectedUserId: "1" }) }))
  })

  const startServerRun = async (run: Record<string, unknown>, steps: Record<string, unknown>[]) => {
    const canvas = useWorkflowEditorStore.getState().saveWorkflow()
    useWorkflowEditorStore.setState({ workflowId: "17", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(canvas), isDirty: false })
    const actualRun = { run_id: "server-run-44", workflow_id: 17, user_id: "1", definition_version: 1, inputs: { text: "hello" }, ...run }
    io.request.mockImplementation(async ({ path }: { path: string }) => {
      if (path.endsWith("/run?mode=async")) return { ...actualRun, status: "queued", outputs: null }
      if (path.endsWith("/steps")) return { run_id: actualRun.run_id, steps }
      if (path.endsWith("/investigation")) return { run_id: actualRun.run_id, attempts: [], recommended_actions: [], evidence: {} }
      if (path.endsWith("/server-run-44")) return actualRun
      throw new Error(`Unexpected request: ${path}`)
    })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    const inputs = await screen.findByRole("textbox", { name: "Run inputs" })
    fireEvent.change(inputs, { target: { value: '{"text":"hello"}' } })
    const runButton = within(inputs.parentElement!.parentElement!).getByRole("button", { name: "Start run" })
    await waitFor(() => expect(runButton).toBeEnabled())
    fireEvent.click(runButton)
  }

  const timedSteps = [
    { step_id: "clean", status: "succeeded", started_at: "2026-12-19T10:00:00Z", ended_at: "2026-12-19T10:00:01Z" },
    { step_id: "render", status: "succeeded", started_at: "2026-12-19T10:00:01Z", ended_at: "2026-12-19T10:00:01Z" }
  ]

  it.each(["succeeded", "failed", "cancelled"])("shows a %s run's whole duration from the run's own start and end", async (status) => {
    await startServerRun({ status, outputs: null, started_at: "2026-12-19T10:00:00Z", ended_at: "2026-12-19T10:00:07Z" }, timedSteps)
    expect(await screen.findByText("0:07", undefined, { timeout: 5000 })).toBeInTheDocument()
  })

  it("prefers the run's created time over its started time for elapsed time", async () => {
    await startServerRun({ status: "succeeded", outputs: null, created_at: "2026-12-19T10:00:00Z", started_at: "2026-12-19T10:00:04Z", ended_at: "2026-12-19T10:00:07Z" }, timedSteps)
    expect(await screen.findByText("0:07", undefined, { timeout: 5000 })).toBeInTheDocument()
  })

  it("falls back to step times when the server sends no run times", async () => {
    await startServerRun({ status: "succeeded", outputs: null }, timedSteps)
    expect(await screen.findByText("0:01", undefined, { timeout: 5000 })).toBeInTheDocument()
  })

  it("shows the output of the step selected in the timeline, and the run's result", async () => {
    await startServerRun({ status: "succeeded", outputs: { text: "Clean: hello" } }, [
      { step_id: "clean", status: "succeeded", outputs: { text: "hello" } },
      { step_id: "render", status: "succeeded", outputs: { text: "Clean: hello" } }
    ])
    expect(await screen.findByRole("heading", { name: "Result" }, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.getByText(/Clean: hello/)).toBeInTheDocument()
    const timelineButton = await screen.findByRole("button", { name: "Text Clean" }, { timeout: 5000 })
    expect(screen.getByText("Select a step to see its output.")).toBeInTheDocument()
    fireEvent.click(timelineButton)
    expect(screen.queryByText("Select a step to see its output.")).not.toBeInTheDocument()
    expect(await screen.findByRole("heading", { name: 'Output of "Text Clean"' })).toBeInTheDocument()
    expect(screen.getByText(/"text": "hello"/)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Text Clean" })).toHaveAttribute("aria-current", "true")
    expect(useWorkflowEditorStore.getState().sidebarPanel).toBe("execution")
    act(() => useWorkflowEditorStore.getState().setSelectedNodes(["render"]))
    expect(await screen.findByRole("heading", { name: 'Output of "Template Render"' })).toBeInTheDocument()
  })

  it("shows no previous run's step output after Reset and a new run", async () => {
    await startServerRun({ status: "succeeded", outputs: { text: "Clean: hello" } }, [
      { step_id: "clean", status: "succeeded", outputs: { text: "hello" } }
    ])
    fireEvent.click(await screen.findByRole("button", { name: "Text Clean" }, { timeout: 5000 }))
    expect(await screen.findByRole("heading", { name: 'Output of "Text Clean"' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Reset" }))
    io.request.mockImplementation(async ({ path }: { path: string }) => {
      const run = { run_id: "server-run-45", workflow_id: 17, user_id: "1", definition_version: 1, inputs: { text: "hello" }, status: "queued", outputs: null }
      if (path.endsWith("/run?mode=async")) return run
      if (path.endsWith("/steps")) return { run_id: "server-run-45", steps: [] }
      if (path.endsWith("/server-run-45")) return run
      throw new Error(`Unexpected request: ${path}`)
    })
    const start = await screen.findByRole("button", { name: "Start run" })
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    await waitFor(() => expect(useWorkflowEditorStore.getState().runId).toBe("server-run-45"), { timeout: 5000 })
    expect(screen.queryByRole("heading", { name: /^Output of/ })).not.toBeInTheDocument()
  })

  it("says a completed run returned no result", async () => {
    await startServerRun({ status: "succeeded", outputs: null }, [{ step_id: "clean", status: "succeeded" }])
    expect(await screen.findByRole("heading", { name: "Result" }, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.getByText("The run returned no result.")).toBeInTheDocument()
  })

  it("shows a waiting step as waiting, not its status object", async () => {
    await startServerRun({ status: "waiting_human", outputs: null }, [
      { step_id: "clean", status: "succeeded", outputs: { text: "hello" } },
      { step_id: "render", status: "waiting_human", outputs: { __status__: "waiting_human" } }
    ])
    fireEvent.click(await screen.findByRole("button", { name: "Template Render" }, { timeout: 5000 }))
    expect(await screen.findByText("Waiting for a reviewer.")).toBeInTheDocument()
    expect(screen.queryByText(/__status__/)).not.toBeInTheDocument()
  })

  describe("approval card", () => {
    const approvalNodes = [
      nodes[0],
      { id: "greet", type: "step", position: { x: 200, y: 0 }, data: { label: "Log", stepType: "log", config: { message: "Hello" } } },
      { id: "review", type: "step", position: { x: 400, y: 0 }, data: { label: "Review", stepType: "wait_for_human", config: { instructions: "Live canvas text" } } },
      nodes[3]
    ]
    const approvalEdges = [
      { id: "e1", source: "start", target: "greet", sourceHandle: "output", targetHandle: "input" },
      { id: "e2", source: "greet", target: "review", sourceHandle: "output", targetHandle: "input" },
      { id: "e3", source: "review", target: "end", sourceHandle: "output", targetHandle: "input" }
    ]
    const bothSteps = [
      { step_id: "greet", status: "succeeded", outputs: { message: "Hello Ada" } },
      { step_id: "review", status: "waiting_human", outputs: { __status__: "waiting_human", assigned_to: "1" } }
    ]
    const savedVersion = (reviewConfig: Record<string, unknown>) => ({
      id: 17, name: "C12 text workflow", version: 1, is_active: true,
      definition: { name: "C12 text workflow", version: 1, steps: [
        { id: "greet", type: "log", config: { message: "Hello" } },
        { id: "review", type: "wait_for_human", config: reviewConfig }
      ] }
    })
    const actualRun = { run_id: "server-run-44", workflow_id: 17, user_id: "1", definition_version: 1, inputs: { text: "hello" }, status: "waiting_human", outputs: null }
    const startApproval = async (steps: Record<string, unknown>[], getVersion: () => unknown | Promise<unknown>, extra?: (request: { path: string; method?: string }) => unknown) => {
      useWorkflowEditorStore.setState({ nodes: structuredClone(approvalNodes), edges: structuredClone(approvalEdges) })
      const canvas = useWorkflowEditorStore.getState().saveWorkflow()
      useWorkflowEditorStore.setState({ workflowId: "17", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(canvas), isDirty: false })
      io.request.mockImplementation(async (request: { path: string; method?: string }) => {
        const custom = extra?.(request)
        if (custom !== undefined) return custom
        const { path, method } = request
        if (path.endsWith("/run?mode=async")) return { ...actualRun, status: "queued" }
        if (path.endsWith("/steps")) return { run_id: actualRun.run_id, steps }
        if (path === "/api/v1/workflows/17") return getVersion()
        if (path.endsWith("/approve") && method === "POST") return { ok: true }
        if (path.endsWith("/server-run-44")) return actualRun
        throw new Error(`Unexpected request: ${path}`)
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const inputs = await screen.findByRole("textbox", { name: "Run inputs" })
      fireEvent.change(inputs, { target: { value: '{"text":"hello"}' } })
      const runButton = within(inputs.parentElement!.parentElement!).getByRole("button", { name: "Start run" })
      await waitFor(() => expect(runButton).toBeEnabled())
      fireEvent.click(runButton)
    }
    const defaultText = "Check the output below. Approve to let the run continue, or reject it."
    const fetchesOfVersion = () => io.request.mock.calls.filter(([call]) => call.path === "/api/v1/workflows/17" && call.method === "GET").length

    it("shows the saved version's instructions and the previous step's output on the approval card", async () => {
      await startApproval(bothSteps, () => savedVersion({ instructions: "Saved text: check the greeting is polite." }))
      expect(await screen.findByText("Saved text: check the greeting is polite.", undefined, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.getByRole("heading", { name: 'Output of "Log"' })).toBeInTheDocument()
      expect(screen.getByText(/Hello Ada/)).toBeInTheDocument()
      expect(screen.queryByText(/__status__/)).not.toBeInTheDocument()
      expect(screen.queryByText(/Live canvas text/)).not.toBeInTheDocument()
    })

    it("the approval card reviews the step that feeds it, not a later side step", async () => {
      await startApproval([
        { step_id: "greet", status: "succeeded", outputs: { message: "Hello Ada" }, started_at: "2026-12-19T10:00:00Z" },
        { step_id: "audit", status: "succeeded", outputs: { message: "side" }, started_at: "2026-12-19T10:00:01Z" },
        { step_id: "review", status: "waiting_human", outputs: { __status__: "waiting_human" }, started_at: "2026-12-19T10:00:02Z" }
      ], () => savedVersion({}))
      expect(await screen.findByRole("heading", { name: 'Output of "Log"' }, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.getByText(/Hello Ada/)).toBeInTheDocument()
      expect(screen.queryByText(/"side"/)).not.toBeInTheDocument()
    })

    it("the approval card reviews the latest attempt of a re-run step", async () => {
      await startApproval([
        { step_id: "greet", status: "succeeded", outputs: { message: "Hello Bob" }, started_at: "2026-12-19T10:00:00Z" },
        { step_id: "greet", status: "succeeded", outputs: { message: "Hello Ada" }, started_at: "2026-12-19T10:00:05Z" },
        { step_id: "review", status: "waiting_human", outputs: { __status__: "waiting_human" }, started_at: "2026-12-19T10:00:06Z" }
      ], () => savedVersion({}))
      expect(await screen.findByText(/Hello Ada/, undefined, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.queryByText(/Hello Bob/)).not.toBeInTheDocument()
    })

    it("the approval card reviews the step that feeds it after a rejected attempt is retried", async () => {
      await startApproval([
        { step_id: "greet", status: "succeeded", outputs: { message: "Hello Ada" }, started_at: "2026-12-19T10:00:00Z" },
        { step_id: "review", status: "failed", error: "Rejected by the reviewer", started_at: "2026-12-19T10:00:01Z" },
        { step_id: "review", status: "waiting_human", outputs: { __status__: "waiting_human" }, started_at: "2026-12-19T10:00:09Z" }
      ], () => savedVersion({}))
      expect(await screen.findByRole("heading", { name: 'Output of "Log"' }, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.getByText(/Hello Ada/)).toBeInTheDocument()
    })

    it("the approval card reviews the run inputs when the approval is the saved version's first step", async () => {
      const firstStep = savedVersion({})
      firstStep.definition.steps.reverse()
      await startApproval([
        { step_id: "review", status: "failed", error: "Rejected by the reviewer", started_at: "2026-12-19T10:00:01Z" },
        { step_id: "review", status: "waiting_human", outputs: { __status__: "waiting_human" }, started_at: "2026-12-19T10:00:09Z" }
      ], () => firstStep)
      expect(await screen.findByRole("heading", { name: "Run inputs" }, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.getByText(/"text": "hello"/)).toBeInTheDocument()
    })

    it.each(["Approve", "Reject"])("focus moves to the panel heading after %s removes the card", async (action) => {
      let reviewed = false
      await startApproval(bothSteps, () => savedVersion({}), ({ path, method }) => {
        if (method === "POST" && path.endsWith(`/steps/review/${action.toLowerCase()}`)) { reviewed = true; return { ok: true } }
        if (reviewed && path.endsWith("/server-run-44")) return { ...actualRun, status: "running" }
        return undefined
      })
      const button = await screen.findByRole("button", { name: action }, { timeout: 5000 })
      await waitFor(() => expect(button).toBeEnabled())
      act(() => button.focus())
      fireEvent.click(button)
      await waitFor(() => expect(screen.queryByText("Approval required")).not.toBeInTheDocument(), { timeout: 5000 })
      await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Execution" })))
    })

    it("leaves focus where the reviewer moved it while Approve was pending", async () => {
      let reviewed = false
      let release: () => void = () => {}
      await startApproval(bothSteps, () => savedVersion({}), ({ path, method }) => {
        if (method === "POST" && path.endsWith("/approve")) return new Promise((resolve) => { release = () => { reviewed = true; resolve({ ok: true }) } })
        if (reviewed && path.endsWith("/server-run-44")) return { ...actualRun, status: "running" }
        return undefined
      })
      const approve = await screen.findByRole("button", { name: "Approve" }, { timeout: 5000 })
      await waitFor(() => expect(approve).toBeEnabled())
      act(() => approve.focus())
      fireEvent.click(approve)
      const step = screen.getByRole("button", { name: "Log" })
      act(() => step.focus())
      await act(async () => release())
      await waitFor(() => expect(screen.queryByText("Approval required")).not.toBeInTheDocument(), { timeout: 5000 })
      await waitFor(() => expect(screen.getByRole("button", { name: "Pause" })).toBeEnabled())
      expect(document.activeElement).toBe(step)
    })

    it("focus returns to Approve when the approval fails", async () => {
      let fail: () => void = () => {}
      await startApproval(bothSteps, () => savedVersion({}), ({ path, method }) => method === "POST" && path.endsWith("/approve") ? new Promise((_resolve, reject) => { fail = () => reject(Object.assign(new Error("Server error"), { status: 500 })) }) : undefined)
      const approve = await screen.findByRole("button", { name: "Approve" }, { timeout: 5000 })
      await waitFor(() => expect(approve).toBeEnabled())
      act(() => approve.focus())
      fireEvent.click(approve)
      await waitFor(() => expect(approve).toBeDisabled())
      // Chrome drops focus from a disabled button; jsdom keeps it and ignores blur() on it, so drop it by hand.
      act(() => { const away = document.body.appendChild(document.createElement("button")); away.focus(); away.remove() })
      expect(document.activeElement).toBe(document.body)
      await act(async () => fail())
      await waitFor(() => expect(approve).toBeEnabled())
      expect(screen.getByText("Approval required")).toBeInTheDocument()
      await waitFor(() => expect(document.activeElement).toBe(approve))
    })

    it("shows default instructions when the step has none", async () => {
      await startApproval(bothSteps, () => savedVersion({}))
      expect(await screen.findByText(defaultText, undefined, { timeout: 5000 })).toBeInTheDocument()
    })

    it("still offers Approve and Reject when the saved version cannot be read", async () => {
      await startApproval(bothSteps, () => { throw new Error("gone") })
      expect(await screen.findByText("This step's saved instructions could not be loaded. Check the output below. Approve to let the run continue, or reject it.", undefined, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.queryByText(defaultText)).not.toBeInTheDocument()
      const approve = screen.getByRole("button", { name: /Approve/ })
      expect(approve).toBeEnabled()
      fireEvent.click(approve)
      await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: expect.stringMatching(/\/steps\/review\/approve$/), method: "POST" })))
    })

    it("labels the run inputs when the approval step runs first", async () => {
      await startApproval([bothSteps[1]], () => savedVersion({}))
      expect(await screen.findByRole("heading", { name: "Run inputs" }, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.getByText(/"text": "hello"/)).toBeInTheDocument()
    })

    it("fetches the saved version once while the run waits", async () => {
      await startApproval(bothSteps, () => savedVersion({}))
      await screen.findByText(defaultText, undefined, { timeout: 5000 })
      const stepsRequests = () => io.request.mock.calls.filter(([call]) => call.path.endsWith("/steps")).length
      await waitFor(() => expect(stepsRequests()).toBeGreaterThanOrEqual(2), { timeout: 5000 })
      expect(fetchesOfVersion()).toBe(1)
    })

    it("drops a held approval fetch when the canvas is replaced", async () => {
      let release: (value: unknown) => void = () => {}
      await startApproval(bothSteps, () => new Promise((resolve) => { release = resolve }))
      await waitFor(() => expect(fetchesOfVersion()).toBe(1), { timeout: 5000 })
      act(() => useWorkflowEditorStore.getState().newWorkflow())
      await act(async () => release(savedVersion({})))
      expect(useWorkflowEditorStore.getState().runId).toBeNull()
      expect(screen.queryByText(defaultText)).not.toBeInTheDocument()
    })
  })

  it("does not mark newer graph edits clean when a Save acknowledgement arrives", async () => {
    let release: (value: unknown) => void = () => {}
    io.request.mockImplementation(async ({ path }: { path: string }) => path.endsWith("/preflight") ? { valid: true, errors: [], warnings: [] } : new Promise((resolve) => { release = resolve }))
    render(<WorkflowEditor validateInputs={validateInputs} />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workflows", method: "POST" })))
    act(() => useWorkflowEditorStore.getState().updateNode("clean", { config: { text: "newer input" } }))
    await act(async () => release({ id: 17, name: "C12 text workflow", version: 1, is_active: true }))
    expect(useWorkflowEditorStore.getState().isDirty).toBe(true)
    expect(useWorkflowEditorStore.getState().nodes[1].data.config).toEqual({ text: "newer input" })
    expect(useWorkflowEditorStore.getState().workflowId).toBe("17")
  })

  it("ignores a Save acknowledgement after the canvas is replaced", async () => {
    let release: (value: unknown) => void = () => {}
    io.request.mockImplementation(async ({ path }: { path: string }) => path.endsWith("/preflight") ? { valid: true, errors: [], warnings: [] } : new Promise((resolve) => { release = resolve }))
    render(<WorkflowEditor validateInputs={validateInputs} />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workflows", method: "POST" })))
    act(() => useWorkflowEditorStore.getState().newWorkflow())
    await act(async () => release({ id: 17, name: "C12 text workflow", version: 1, is_active: true }))
    expect(useWorkflowEditorStore.getState().workflowName).toBe("Untitled Workflow")
    expect(useWorkflowEditorStore.getState().workflowId).toBeNull()
  })

  it("reopens the acknowledged server version with its canvas and input schema", async () => {
    const definition = compileWorkflowCanvas(useWorkflowEditorStore.getState().saveWorkflow())
    io.request.mockImplementation(async ({ path }: { path: string }) => {
      if (path === "/api/v1/workflows") return [{ id: 17, name: "C12 text workflow", version: 1, is_active: true }]
      if (path === "/api/v1/workflows/17") return { id: 17, name: "C12 text workflow", version: 1, is_active: true, definition }
      throw new Error(`Unexpected request: ${path}`)
    })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Open saved workflow" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Open saved workflow" }))
    const select = await screen.findByRole("combobox", { name: "Saved workflow" })
    fireEvent.mouseDown(select)
    fireEvent.click(await screen.findByText("C12 text workflow — version 1"))
    const openButton = await screen.findByRole("button", { name: "Open selected workflow" })
    await waitFor(() => expect(openButton).toBeEnabled())
    fireEvent.click(openButton)
    fireEvent.click(await screen.findByRole("button", { name: "Discard and open" }))
    await waitFor(() => expect(useWorkflowEditorStore.getState().workflowId).toBe("17"))
    expect(useWorkflowEditorStore.getState().nodes[0].data.config.inputSchema).toEqual(nodes[0].data.config.inputSchema)
    expect(useWorkflowEditorStore.getState().savedCanvasKey).toBe(workflowCanvasKey(useWorkflowEditorStore.getState().saveWorkflow()))
    expect(useWorkflowEditorStore.getState().isDirty).toBe(false)
  })

  it("sends real pause, resume and Stop controls and projects refreshed server status", async () => {
    let serverStatus = "running"
    useWorkflowEditorStore.setState({ workflowId: "17", workflowVersion: 1, ownerScopeKey: "workflow-owner-1", runId: "actual-running", runWorkflowId: 17, runWorkflowVersion: 1, status: "running" })
    io.request.mockImplementation(async ({ path, method }: { path: string; method: string }) => {
      if (method === "POST") { serverStatus = path.endsWith("/pause") ? "paused" : path.endsWith("/resume") ? "running" : "cancelled"; return { ok: true, result: "applied" } }
      if (path.endsWith("/steps")) return { run_id: "actual-running", steps: [{ step_id: "clean", status: serverStatus === "cancelled" ? "cancelled" : "running" }] }
      return { run_id: "actual-running", workflow_id: 17, user_id: "1", definition_version: 1, status: serverStatus, inputs: { text: "hello" } }
    })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    const pause = await screen.findByRole("button", { name: "Pause" })
    await waitFor(() => expect(pause).toBeEnabled())
    fireEvent.click(pause)
    const resume = await screen.findByRole("button", { name: "Resume" })
    expect(useWorkflowEditorStore.getState().status).toBe("paused")
    await waitFor(() => expect(resume).toBeEnabled())
    fireEvent.click(resume)
    await waitFor(() => expect(useWorkflowEditorStore.getState().status).toBe("running"))
    const stop = screen.getByRole("button", { name: "Stop" })
    await waitFor(() => expect(stop).toBeEnabled())
    fireEvent.click(stop)
    await waitFor(() => expect(useWorkflowEditorStore.getState().status).toBe("cancelled"))
    expect(io.request.mock.calls.map(([request]) => request).filter((request) => request.method === "POST").map((request) => request.path)).toEqual(["/api/v1/workflows/runs/actual-running/pause", "/api/v1/workflows/runs/actual-running/resume", "/api/v1/workflows/runs/actual-running/cancel"])
  })

  it("retains the verified running state when server control is denied", async () => {
    useWorkflowEditorStore.setState({ workflowId: "17", workflowVersion: 1, ownerScopeKey: "workflow-owner-1", runId: "actual-running", runWorkflowId: 17, runWorkflowVersion: 1, status: "running" })
    io.request.mockImplementation(async ({ path, method }: { path: string; method: string }) => {
      if (method === "POST") throw new Error("Control permission denied")
      if (path.endsWith("/steps")) return { run_id: "actual-running", steps: [] }
      return { run_id: "actual-running", workflow_id: 17, user_id: "1", definition_version: 1, status: "running", inputs: {} }
    })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    const stop = await screen.findByRole("button", { name: "Stop" })
    await waitFor(() => expect(stop).toBeEnabled())
    fireEvent.click(stop)
    expect(await screen.findByText("Control permission denied")).toBeInTheDocument()
    expect(useWorkflowEditorStore.getState().status).toBe("running")
    expect(useWorkflowEditorStore.getState().runId).toBe("actual-running")
  })

  describe("retrying a failed run", () => {
    const failedRun = { run_id: "actual-failed", workflow_id: 17, user_id: "1", definition_version: 1, status: "failed", inputs: {}, error: "boom", ended_at: "2026-12-19T10:00:05Z" }
    const seedFailed = () => useWorkflowEditorStore.setState({ workflowId: "17", workflowVersion: 1, ownerScopeKey: "workflow-owner-1", runId: "actual-failed", runWorkflowId: 17, runWorkflowVersion: 1, status: "failed" })
    const investigation = (failure: Record<string, unknown>) => ({ run_id: "actual-failed", status: "failed", schema_version: 1, derived_from_event_seq: 1, primary_failure: failure, attempts: [], recommended_actions: [], evidence: {} })
    const serve = (failure: Record<string, unknown>, extra?: (request: { path: string; method: string }) => unknown) => io.request.mockImplementation(async (request: { path: string; method: string }) => {
      const custom = extra?.(request)
      if (custom !== undefined) return custom
      if (request.path.endsWith("/steps")) return { run_id: "actual-failed", steps: [] }
      if (request.path.endsWith("/investigation")) return investigation(failure)
      if (request.path.endsWith("/actual-failed")) return failedRun
      throw new Error(`Unexpected request: ${request.path}`)
    })
    const posts = () => io.request.mock.calls.map(([request]) => request).filter((request) => request.method === "POST")

    it("retries a run the server reports as safe to retry and follows the new attempt", async () => {
      seedFailed()
      let retried = false
      let reads = 0
      const retryShownAtRead: boolean[] = []
      serve({ category: "runtime", retry_recommendation: "safe" }, ({ path, method }) => {
        if (method === "POST") { retried = true; return { ok: true, result: "applied" } }
        if (retried && path.endsWith("/actual-failed")) { retryShownAtRead.push(screen.queryByRole("button", { name: "Retry failed step" }) !== null); reads += 1; return reads === 1 ? failedRun : { ...failedRun, status: reads === 2 ? "running" : "succeeded", error: null, outputs: { text: "ok" }, ended_at: reads === 2 ? null : "2026-12-19T10:00:09Z" } }
        return undefined
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      fireEvent.click(retry)
      fireEvent.click(retry)
      await waitFor(() => expect(useWorkflowEditorStore.getState().status).toBe("completed"), { timeout: 9000 })
      expect(useWorkflowEditorStore.getState().runId).toBe("actual-failed")
      expect(posts().map((request) => request.path)).toEqual(["/api/v1/workflows/runs/actual-failed/retry"])
      expect(screen.queryByRole("button", { name: "Retry failed step" })).not.toBeInTheDocument()
      // The store resets at once, so Retry is gone while the held old failure is still being re-read.
      // (The first read is issued in the same tick as the reset, before React has rendered it.)
      expect(retryShownAtRead.length).toBeGreaterThanOrEqual(3)
      expect(retryShownAtRead.slice(1).every((shown) => !shown)).toBe(true)
    }, 30_000)

    it("focus moves to the panel heading after Retry", async () => {
      seedFailed()
      let retried = false
      serve({ category: "runtime", retry_recommendation: "safe" }, ({ path, method }) => {
        if (method === "POST") { retried = true; return { ok: true, result: "applied" } }
        if (retried && path.endsWith("/actual-failed")) return { ...failedRun, status: "running", error: null, ended_at: null }
        return undefined
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      act(() => retry.focus())
      fireEvent.click(retry)
      await waitFor(() => expect(screen.queryByRole("button", { name: "Retry failed step" })).not.toBeInTheDocument())
      await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Execution" })))
    })

    it("shows a refused retry as refused", async () => {
      seedFailed()
      serve({ category: "runtime", retry_recommendation: "safe" }, ({ method }) => method === "POST" ? { ok: true, result: "invalid_state" } : undefined)
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      fireEvent.click(retry)
      expect(await screen.findByText("Retry refused: the run is no longer in a failed state.")).toBeInTheDocument()
      expect(screen.queryByText(/invalid_state/)).not.toBeInTheDocument()
      expect(useWorkflowEditorStore.getState().status).toBe("failed")
    })

    it("a refused retry shows the run's current status", async () => {
      seedFailed()
      let refused = false
      serve({ category: "runtime", retry_recommendation: "safe" }, ({ path, method }) => {
        if (method === "POST") { refused = true; return { ok: true, result: "invalid_state" } }
        if (refused && path.endsWith("/actual-failed")) return { ...failedRun, status: "running", error: null, ended_at: null }
        return undefined
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      fireEvent.click(retry)
      expect(await screen.findByText("Retry refused: the run is no longer in a failed state.")).toBeInTheDocument()
      await waitFor(() => expect(useWorkflowEditorStore.getState().status).toBe("running"), { timeout: 5000 })
      expect(screen.queryByRole("button", { name: "Retry failed step" })).not.toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Pause" })).toBeInTheDocument()
    })

    it("asks before retrying a step whose retry needs review", async () => {
      seedFailed()
      serve({ category: "runtime", retry_recommendation: "conditional" }, ({ method }) => method === "POST" ? { ok: true, result: "applied" } : undefined)
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      fireEvent.click(retry)
      expect((await screen.findAllByText("Retry the failed step?")).length).toBeGreaterThan(0)
      fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
      await waitFor(() => expect(screen.getByRole("dialog")).toHaveClass("ant-zoom-leave"))
      expect(posts()).toHaveLength(0)
      fireEvent.click(retry)
      await screen.findAllByText("Retry the failed step?")
      fireEvent.click(screen.getAllByRole("button", { name: "Retry" }).at(-1) as HTMLElement)
      await waitFor(() => expect(posts()).toHaveLength(1))
    })

    it("a retry the server never starts says so after the watch", async () => {
      seedFailed()
      let retried = false
      let skipped = 0
      const realNow = Date.now.bind(Date)
      const now = vi.spyOn(Date, "now")
      serve({ category: "runtime", retry_recommendation: "safe" }, ({ path, method }) => {
        if (method === "POST") { retried = true; return { ok: true, result: "applied" } }
        if (retried && path.endsWith("/actual-failed")) { skipped += 1; if (skipped > 1) now.mockImplementation(() => realNow() + 16_000); return failedRun }
        return undefined
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      fireEvent.click(retry)
      expect(await screen.findByText("The retry didn't start, so the run is still failed. Check the failure before trying again.", undefined, { timeout: 5000 })).toBeInTheDocument()
      expect(await screen.findByRole("button", { name: "Retry failed step" })).toBeInTheDocument()
      now.mockRestore()
    }, 15_000)

    it("a slow retry POST does not use up the watch window", async () => {
      seedFailed()
      const realNow = Date.now.bind(Date)
      let offset = 0
      const now = vi.spyOn(Date, "now").mockImplementation(() => realNow() + offset)
      serve({ category: "runtime", retry_recommendation: "safe" }, ({ method }) => {
        if (method === "POST") { offset = 16_000; return { ok: true, result: "applied" } }
        return undefined
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      fireEvent.click(retry)
      await waitFor(() => expect(posts()).toHaveLength(1))
      await act(async () => { await new Promise((resolve) => setTimeout(resolve, 300)) })
      expect(screen.queryByText(/The retry didn't start/)).not.toBeInTheDocument()
      now.mockRestore()
    })

    it("a not_found refusal does not re-read the run", async () => {
      seedFailed()
      let posted = false
      let readsAfterPost = 0
      serve({ category: "runtime", retry_recommendation: "safe" }, ({ path, method }) => {
        if (method === "POST") { posted = true; return { ok: true, result: "not_found" } }
        if (posted && method === "GET" && path.endsWith("/actual-failed")) readsAfterPost += 1
        return undefined
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      fireEvent.click(retry)
      expect(await screen.findByText("Retry refused: the run no longer exists.")).toBeInTheDocument()
      expect(readsAfterPost).toBe(0)
    })

    it("focus moves to the panel heading when a confirmed Retry settles while the dialog still holds focus", async () => {
      seedFailed()
      let release: () => void = () => {}
      let retried = false
      serve({ category: "runtime", retry_recommendation: "conditional" }, ({ path, method }) => {
        if (method === "POST") return new Promise((resolve) => { release = () => { retried = true; resolve({ ok: true, result: "applied" }) } })
        if (retried && path.endsWith("/actual-failed")) return { ...failedRun, status: "running", error: null, ended_at: null }
        return undefined
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      const retry = await screen.findByRole("button", { name: "Retry failed step" })
      await waitFor(() => expect(retry).toBeEnabled())
      act(() => retry.focus())
      fireEvent.click(retry)
      await screen.findAllByText("Retry the failed step?")
      const ok = screen.getAllByRole("button", { name: "Retry" }).at(-1) as HTMLElement
      act(() => ok.focus())
      fireEvent.click(ok)
      await waitFor(() => expect(posts()).toHaveLength(1))
      // The dialog's close animation is still running, so its button keeps focus while the retry settles.
      expect(document.activeElement).toBe(ok)
      await act(async () => release())
      await waitFor(() => expect(screen.queryByRole("button", { name: "Retry failed step" })).not.toBeInTheDocument())
      await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Execution" })))
    })

    it("offers no Retry for an unsafe failure and says why", async () => {
      seedFailed()
      serve({ category: "definition", retry_recommendation: "unsafe", retryable: true })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      expect(await screen.findByText("Retry isn't offered: the workflow or its inputs need a change first.")).toBeInTheDocument()
      expect(screen.queryByRole("button", { name: "Retry failed step" })).not.toBeInTheDocument()
      expect(screen.getByText("Not safe to retry")).toBeInTheDocument()
      expect(screen.queryByText("Retryable")).not.toBeInTheDocument()
    })

    it("says nothing about retry while diagnostics load or when they fail", async () => {
      seedFailed()
      let fail: () => void = () => {}
      io.request.mockImplementation(async ({ path }: { path: string }) => {
        if (path.endsWith("/steps")) return { run_id: "actual-failed", steps: [] }
        if (path.endsWith("/investigation")) return new Promise((_resolve, reject) => { fail = () => reject(new Error("Diagnostics are down")) })
        return failedRun
      })
      render(<WorkflowEditor validateInputs={validateInputs} />)
      expect(await screen.findByText("Loading run diagnostics...")).toBeInTheDocument()
      expect(screen.queryByText(/Retry isn't offered/)).not.toBeInTheDocument()
      expect(screen.queryByRole("button", { name: "Retry failed step" })).not.toBeInTheDocument()
      act(() => fail())
      expect(await screen.findByText("Diagnostics unavailable")).toBeInTheDocument()
      expect(screen.queryByText(/Retry isn't offered/)).not.toBeInTheDocument()
      expect(screen.queryByRole("button", { name: "Retry failed step" })).not.toBeInTheDocument()
    })

    it("the credential fix follows the server's code", async () => {
      seedFailed()
      serve({ reason_code_core: "provider_credential_error", category: "credential", retry_recommendation: "unsafe", error_summary: "Mistral API Key required." })
      render(<MemoryRouter><WorkflowEditor validateInputs={validateInputs} /></MemoryRouter>)
      expect(await screen.findByText(/API key is missing or was rejected/)).toBeInTheDocument()
      expect(screen.getByRole("link", { name: "Open provider keys" })).toHaveAttribute("href", "/settings/provider-keys")
      expect(screen.getByText("Retry isn't offered: the model provider's API key needs fixing first.")).toBeInTheDocument()
    })

    it("offers no provider-keys fix for an API key error without the code", async () => {
      seedFailed()
      serve({ reason_code_core: "runtime_error", category: "runtime", retry_recommendation: "safe", error_summary: "Webhook API key invalid" })
      render(<MemoryRouter><WorkflowEditor validateInputs={validateInputs} /></MemoryRouter>)
      expect(await screen.findByText("Webhook API key invalid")).toBeInTheDocument()
      expect(screen.queryByRole("link", { name: "Open provider keys" })).not.toBeInTheDocument()
    })
  })

  it("refuses a held Save result after canonical owner invalidation", async () => {
    let release: (value: unknown) => void = () => {}
    io.request.mockImplementation(async ({ path }: { path: string }) => path.endsWith("/preflight") ? { valid: true, errors: [], warnings: [] } : new Promise((resolve) => { release = resolve }))
    render(<WorkflowEditor validateInputs={validateInputs} />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Save" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workflows", method: "POST" })))
    act(() => io.ownerController?.abort())
    await act(async () => release({ id: 17, name: "C12 text workflow", version: 1, is_active: true }))
    expect(useWorkflowEditorStore.getState().workflowId).toBeNull()
    expect(useWorkflowEditorStore.getState().ownerScopeKey).toBeNull()
    expect(useWorkflowEditorStore.getState().nodes.some((node) => node.id === "clean")).toBe(false)
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled()
    const alert = await screen.findByRole("alert")
    expect(within(alert).getByText("Not connected to the tldw server")).toBeInTheDocument()
    expect(alert).toHaveTextContent(/The authenticated workflow owner changed\. Reopen the editor to reconnect\./)
    expect(screen.getByRole("button", { name: "Save" })).toHaveAttribute("aria-describedby", "workflow-connection-notice")
    fireEvent.mouseEnter(screen.getByRole("button", { name: "Save" }).parentElement as HTMLElement)
    expect(await screen.findByText("Connect to the tldw server to save")).toBeInTheDocument()
    expect(screen.queryByText(/Connecting/)).not.toBeInTheDocument()
  })

  describe("saving and reopening the current graph", () => {
    const graph = () => useWorkflowEditorStore.getState().saveWorkflow()
    const editor = () => render(<WorkflowEditor validateInputs={validateInputs} />)
    const resetMemory = () => useWorkflowEditorStore.setState({ ...initialState, stepTypesStatus: "ready" }, true)
    let stored: ReturnType<typeof compileWorkflowCanvas> | undefined
    beforeEach(() => {
      stored = undefined
      io.request.mockImplementation(async ({ path, method, body }) => {
        if (path.endsWith("/step-types")) return []
        if (path.endsWith("/preflight")) return { valid: true, errors: [], warnings: [] }
        if (path === "/api/v1/workflows" && method === "POST") stored = structuredClone(body)
        else if (path !== "/api/v1/workflows/17" || method !== "GET") throw new Error(`Unexpected request ${method} ${path}`)
        if (!stored) throw new Error("Missing test workflow")
        return { id: 17, name: stored.name, description: stored.description, version: 1, is_active: true, definition: stored }
      })
    })

    it.each(["toolbar", "Control+S", "Command+S"])("restores the saved graph after a fresh page using %s", async (action) => {
      const expected = graph()
      const first = editor()
      const save = screen.getByRole("button", { name: "Save" })
      await waitFor(() => expect(save).toBeEnabled())
      if (action === "toolbar") fireEvent.click(save)
      else fireEvent.keyDown(window, { key: "s", ctrlKey: action === "Control+S", metaKey: action === "Command+S" })
      await waitFor(() => expect(useWorkflowEditorStore.getState().workflowId).toBe("17"))
      expect(useWorkflowEditorStore.getState().isDirty).toBe(false)
      first.unmount()
      resetMemory()
      editor()
      await waitFor(() => expect(useWorkflowEditorStore.getState().workflowId).toBe("17"))
      expect(graph()).toMatchObject({ name: expected.name, nodes: expected.nodes, edges: expected.edges })
      expect(useWorkflowEditorStore.getState().isDirty).toBe(false)
      expect(io.request.mock.calls.filter(([call]) => call.method === "POST" && call.path === "/api/v1/workflows")).toHaveLength(1)
    })

    const saveAndReset = async () => {
      const first = editor()
      const save = screen.getByRole("button", { name: "Save" })
      await waitFor(() => expect(save).toBeEnabled())
      fireEvent.click(save)
      await waitFor(() => expect(useWorkflowEditorStore.getState().workflowId).toBe("17"))
      first.unmount()
      resetMemory()
      io.request.mockClear()
    }

    it("saves the current workflow name from the focused editor field", async () => {
      useWorkflowEditorStore.setState({ isDirty: false })
      editor()
      await waitFor(() => expect(screen.getByRole("button", { name: "Open saved workflow" })).toBeEnabled())
      fireEvent.click(screen.getByRole("button", { name: 'Rename workflow "C12 text workflow"' }))
      const name = screen.getByDisplayValue("C12 text workflow")
      fireEvent.change(name, { target: { value: "Renamed before Save" } })
      fireEvent.keyDown(name, { key: "s", ctrlKey: true })
      await waitFor(() => expect(stored?.name).toBe("Renamed before Save"))
    })

    it("leaves a different owner's fresh editor empty", async () => {
      await saveAndReset()
      const owner = await io.loadOwner()
      io.loadOwner.mockResolvedValue({ ...owner, scopeKey: "workflow-owner-2" })
      editor()
      await waitFor(() => expect(screen.getByRole("button", { name: "Open saved workflow" })).toBeEnabled())
      expect(io.request.mock.calls.some(([call]) => call.path === "/api/v1/workflows/17")).toBe(false)
      expect(useWorkflowEditorStore.getState().workflowName).toBe("Untitled Workflow")
    })

    it("preserves edits made while the saved graph is reopening", async () => {
      await saveAndReset()
      const server = io.request.getMockImplementation()!
      let release!: () => void
      const held = new Promise<void>(resolve => { release = resolve })
      io.request.mockImplementation(async (...args) => {
        if (args[0].path === "/api/v1/workflows/17") await held
        return server(...args)
      })
      editor()
      await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workflows/17" })))
      act(() => useWorkflowEditorStore.getState().setWorkflowMeta("New local edits", ""))
      await act(async () => release())
      expect(useWorkflowEditorStore.getState().workflowName).toBe("New local edits")
      expect(useWorkflowEditorStore.getState().isDirty).toBe(true)
    })

    it.each(["new", "import"])("does not reopen the previous graph after the author chooses %s", async (action) => {
      await saveAndReset()
      const second = editor()
      await waitFor(() => expect(useWorkflowEditorStore.getState().workflowId).toBe("17"))
      if (action === "new") {
        fireEvent.click(screen.getByRole("button", { name: "More actions" }))
        fireEvent.click(await screen.findByText("New Workflow"))
      } else {
        const chooseFile = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => {})
        fireEvent.click(screen.getByRole("button", { name: "Import workflow" }))
        const picker = chooseFile.mock.contexts[0] as HTMLInputElement
        await act(async () => {
          fireEvent.change(picker, { target: { files: [{ text: async () => JSON.stringify({ ...graph(), name: "Imported draft" }) }] } })
        })
        expect(useWorkflowEditorStore.getState().workflowName).toBe("Imported draft")
        expect(useWorkflowEditorStore.getState().isDirty).toBe(true)
      }
      expect(useWorkflowEditorStore.getState().workflowId).toBeNull()
      second.unmount()
      resetMemory()
      io.request.mockClear()
      editor()
      await waitFor(() => expect(screen.getByRole("button", { name: "Open saved workflow" })).toBeEnabled())
      expect(io.request.mock.calls.some(([call]) => call.path === "/api/v1/workflows/17")).toBe(false)
      expect(useWorkflowEditorStore.getState().workflowName).toBe("Untitled Workflow")
    })

    it("preserves an intentional new graph while resolving the current owner", async () => {
      await saveAndReset()
      const owner = await io.loadOwner()
      let identify!: (snapshot: typeof owner) => void
      io.loadOwner.mockReturnValueOnce(new Promise(resolve => { identify = resolve }))
      const second = editor()
      fireEvent.click(screen.getByRole("button", { name: "More actions" }))
      fireEvent.click(await screen.findByText("New Workflow"))
      await act(async () => identify(owner))
      expect(io.request.mock.calls.some(([call]) => call.path === "/api/v1/workflows/17")).toBe(false)
      second.unmount()
      resetMemory()
      editor()
      await waitFor(() => expect(screen.getByRole("button", { name: "Open saved workflow" })).toBeEnabled())
      expect(useWorkflowEditorStore.getState().workflowId).toBeNull()
    })

    it("still saves to the server when the browser cannot remember the definition", async () => {
      vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new DOMException("Storage unavailable") })
      editor()
      const save = screen.getByRole("button", { name: "Save" })
      await waitFor(() => expect(save).toBeEnabled())
      fireEvent.click(save)
      await waitFor(() => expect(useWorkflowEditorStore.getState().workflowId).toBe("17"))
      expect(stored?.name).toBe("C12 text workflow")
      expect(useWorkflowEditorStore.getState().isDirty).toBe(false)
    })
  })
})
