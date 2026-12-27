import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import { compileWorkflowCanvas } from "@/services/workflow-editor-definition"
import { WorkflowEditor } from "../WorkflowEditor"

const io = vi.hoisted(() => ({ request: vi.fn(), loadOwner: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: (...args: unknown[]) => io.request(...args) }))
vi.mock("@/services/service-prompts", () => ({ loadServicePromptSnapshot: (...args: unknown[]) => io.loadOwner(...args) }))
vi.mock("@/hooks/useMediaQuery", () => ({ useDesktop: () => true }))
vi.mock("../WorkflowCanvas", () => ({ WorkflowCanvas: () => <div aria-label="Workflow canvas" /> }))
vi.mock("../NodePalette", () => ({ NodePalette: () => <div>Palette</div> }))

const initialState = useWorkflowEditorStore.getState()
vi.setConfig({ testTimeout: 30_000 })
beforeAll(async () => {
  await import("../ExecutionPanel")
}, 60_000)

const nodes = [
  { id: "start", type: "start", position: { x: 0, y: 0 }, data: { label: "Start", stepType: "start", config: {} } },
  { id: "log", type: "step", position: { x: 200, y: 0 }, data: { label: "Log", stepType: "log", config: { message: "hi" } } },
  { id: "end", type: "end", position: { x: 400, y: 0 }, data: { label: "End", stepType: "end", config: {} } }
]
const edges = [
  { id: "e1", source: "start", target: "log", sourceHandle: "output", targetHandle: "input" },
  { id: "e2", source: "log", target: "end", sourceHandle: "output", targetHandle: "input" }
]
const validateInputs = async (): Promise<string[]> => []

const leave = () => window.dispatchEvent(new Event("beforeunload", { cancelable: true }))

beforeEach(() => {
  io.request.mockReset()
  io.loadOwner.mockReset()
  const controller = new AbortController()
  io.loadOwner.mockResolvedValue({
    scopeKey: "owner-1", requestScope: { userId: "1", config: { serverUrl: "http://workflow.test", authMode: "single-user", authSource: "cookie-session" } },
    scopeSignal: controller.signal, scopeInvalidatedSignal: controller.signal, release: vi.fn()
  })
  io.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path === "/api/v1/workflows/step-types") return []
    if (path.endsWith("/preflight")) return { valid: true, errors: [], warnings: [] }
    if (path === "/api/v1/workflows") return { id: 17, name: "Untitled Workflow", version: 1, description: "", tags: [], is_active: true }
    throw new Error(`Unexpected request: ${path}`)
  })
  useWorkflowEditorStore.setState({ ...initialState, nodes: structuredClone(nodes), edges: structuredClone(edges), isDirty: true, stepTypesStatus: "ready" })
})
afterEach(() => {
  cleanup()
  useWorkflowEditorStore.setState(initialState, true)
  vi.restoreAllMocks()
})

describe("workflow editor unsaved work", () => {
  it("renders exactly one h1, named Workflow Editor", () => {
    render(<WorkflowEditor validateInputs={validateInputs} />)
    expect(screen.getAllByRole("heading", { level: 1 }).map((h) => h.textContent)).toEqual(["Workflow Editor"])
  })

  it("asks before leaving only with unsaved changes", async () => {
    render(<WorkflowEditor validateInputs={validateInputs} />)
    expect(leave()).toBe(false)
    act(() => useWorkflowEditorStore.setState({ isDirty: false }))
    expect(leave()).toBe(true)
  })

  it("stops asking after a successful save", async () => {
    render(<WorkflowEditor validateInputs={validateInputs} />)
    expect(leave()).toBe(false)
    const save = await screen.findByRole("button", { name: "Save" })
    await waitFor(() => expect(save).toBeEnabled())
    fireEvent.click(save)
    await waitFor(() => expect(useWorkflowEditorStore.getState().isDirty).toBe(false))
    expect(leave()).toBe(true)
  })

  it.each(["metadata", "rename", "owner", "view", "unmount", "unchanged"])(
    "finishes a delayed file import safely after %s",
    async (change) => {
      useWorkflowEditorStore.setState({ isDirty: false })
      const { unmount } = render(<WorkflowEditor validateInputs={validateInputs} />)
      await waitFor(() => expect(screen.getByRole("button", { name: "Open saved workflow" })).toBeEnabled())
      const picker = vi.spyOn(HTMLInputElement.prototype, "click").mockImplementation(() => {})
      fireEvent.click(screen.getByRole("button", { name: "Import workflow" }))
      const input = picker.mock.contexts[0] as HTMLInputElement
      let finish!: (text: string) => void
      const text = new Promise<string>((resolve) => { finish = resolve })
      fireEvent.change(input, { target: { files: [{ text: () => text }] } })
      const initial = useWorkflowEditorStore.getState()
      if (change === "metadata") act(() => initial.setWorkflowMeta("New draft", "Keep this"))
      if (change === "owner") act(() => useWorkflowEditorStore.setState({ ownerScopeKey: "owner-2" }))
      if (change === "view") act(() => initial.loadWorkflow(initial.saveWorkflow()))
      if (change === "unmount") unmount()
      if (change === "rename") {
        fireEvent.click(screen.getByRole("button", { name: `Rename workflow "${initial.workflowName}"` }))
        fireEvent.change(screen.getByDisplayValue(initial.workflowName), { target: { value: "Typing" } })
      }
      const before = useWorkflowEditorStore.getState()
      await act(async () => {
        finish(JSON.stringify({ name: "Imported", nodes, edges }))
        await text
      })
      const current = useWorkflowEditorStore.getState()
      if (change === "unchanged") {
        expect(current.workflowName).toBe("Imported")
        expect(current.isDirty).toBe(true)
      } else {
        expect(current.workflowName).toBe(before.workflowName)
        expect(current.workflowDescription).toBe(before.workflowDescription)
        expect(current.viewRevision).toBe(before.viewRevision)
        expect(current.isDirty).toBe(before.isDirty)
      }
    }
  )

  it("import asks before replacing unsaved changes", async () => {
    render(<WorkflowEditor validateInputs={validateInputs} />)
    const create = vi.spyOn(document, "createElement")
    fireEvent.click(screen.getByRole("button", { name: "Import workflow" }))
    const dialog = await screen.findByRole("dialog", { name: "Replace the current workflow?" })
    expect(within(dialog).getByText("Your unsaved changes will be lost.")).toBeTruthy()
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }))
    await act(async () => {})
    expect(create.mock.calls.some(([tag]) => tag === "input")).toBe(false)
    expect(useWorkflowEditorStore.getState().nodes.map((n) => n.id)).toEqual(["start", "log", "end"])
  })

  it.each([
    [/New Workflow/, "Start a new workflow?", "Discard changes", "Your unsaved changes will be lost."],
    [/Clear Canvas/, "Clear the canvas?", "Clear", "This removes every step from the canvas."]
  ])("%s asks with a dialog, not window.confirm", async (menuItem, title, ok, body) => {
    const confirm = vi.spyOn(window, "confirm")
    render(<WorkflowEditor validateInputs={validateInputs} />)
    fireEvent.click(screen.getByRole("button", { name: "More actions" }))
    fireEvent.click(await screen.findByText(menuItem))
    const dialog = await screen.findByRole("dialog", { name: title })
    expect(within(dialog).getByText(body)).toBeTruthy()
    fireEvent.click(within(dialog).getByRole("button", { name: ok }))
    await waitFor(() => expect(useWorkflowEditorStore.getState().nodes.length).not.toBe(3))
    expect(confirm).not.toHaveBeenCalled()
  })

  it("Open saved asks with a dialog, not window.confirm", async () => {
    const confirm = vi.spyOn(window, "confirm")
    const definition = compileWorkflowCanvas(useWorkflowEditorStore.getState().saveWorkflow())
    io.request.mockImplementation(async ({ path }: { path: string }) => {
      if (path === "/api/v1/workflows") return [{ id: 17, name: "Saved one", version: 1, is_active: true }]
      if (path === "/api/v1/workflows/17") return { id: 17, name: "Saved one", version: 1, is_active: true, definition }
      throw new Error(`Unexpected request: ${path}`)
    })
    render(<WorkflowEditor validateInputs={validateInputs} />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Open saved workflow" })).toBeEnabled())
    fireEvent.click(screen.getByRole("button", { name: "Open saved workflow" }))
    fireEvent.mouseDown(await screen.findByRole("combobox", { name: "Saved workflow" }))
    fireEvent.click(await screen.findByText("Saved one — version 1"))
    const open = await screen.findByRole("button", { name: "Open selected workflow" })
    await waitFor(() => expect(open).toBeEnabled())
    fireEvent.click(open)
    expect(await screen.findByRole("button", { name: "Discard and open" })).toBeTruthy()
    expect(confirm).not.toHaveBeenCalled()
  })
})
