import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { ExecutionPanel } from "../ExecutionPanel"
import { useWorkflowEditorStore } from "@/store/workflow-editor"

vi.mock("@/components/Common/Workflow", () => ({
  WorkflowRunInspector: () => <div data-testid="workflow-run-inspector" />
}))

const originalLoadRunInvestigation =
  useWorkflowEditorStore.getState().loadRunInvestigation

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.clearAllMocks()
  useWorkflowEditorStore.setState({
    nodes: [],
    edges: [],
    runId: null,
    status: "idle",
    nodeStates: {},
    pendingApproval: null,
    error: null,
    startedAt: null,
    completedAt: null,
    pendingRunSubmission: null,
    runInvestigation: null,
    runInvestigationLoading: false,
    runInvestigationError: null,
    loadRunInvestigation: originalLoadRunInvestigation
  })
})

describe("ExecutionPanel design-system alerts", () => {
  it("updates elapsed time during a run and freezes at completion", () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date("2026-09-10T12:00:05Z"))
    const startedAt = Date.parse("2026-09-10T12:00:00Z")
    useWorkflowEditorStore.setState({ status: "running", startedAt })
    const { unmount } = render(<ExecutionPanel />)
    expect(screen.getByText("0:05")).toBeInTheDocument()
    act(() => vi.advanceTimersByTime(2000))
    expect(screen.getByText("0:07")).toBeInTheDocument()
    act(() => useWorkflowEditorStore.setState({ status: "completed", completedAt: startedAt + 8000 }))
    act(() => vi.advanceTimersByTime(3000))
    expect(screen.getByText("0:08")).toBeInTheDocument()
    unmount()
    expect(vi.getTimerCount()).toBe(0)
  })

  it("renders execution errors through the design-system Alert", () => {
    useWorkflowEditorStore.setState({
      status: "failed",
      error: "Workflow step failed",
      loadRunInvestigation: vi.fn().mockResolvedValue(undefined)
    })

    render(<ExecutionPanel />)

    const error = screen.getByText("Workflow step failed")
    const alert = error.closest('[data-ds-component="Alert"]')
    expect(alert).not.toBeNull()
    const alertEl = alert as HTMLElement
    expect(alertEl).toHaveTextContent("Execution Error")
    expect(alertEl).toHaveTextContent("Workflow step failed")
  })

  it("renders diagnostics failures through the design-system Alert", () => {
    useWorkflowEditorStore.setState({
      status: "failed",
      runId: "run-1",
      runInvestigationError: "Diagnostics service unavailable",
      loadRunInvestigation: vi.fn().mockResolvedValue(undefined)
    })

    render(<ExecutionPanel />)

    const error = screen.getByText("Diagnostics service unavailable")
    const alert = error.closest('[data-ds-component="Alert"]')
    expect(alert).not.toBeNull()
    const alertEl = alert as HTMLElement
    expect(alertEl).toHaveTextContent("Diagnostics unavailable")
    expect(
      within(alertEl).getByRole("button", { name: "Retry diagnostics" })
    ).toBeInTheDocument()
  })

  it("labels the start button, shows the run id once, and names the button in the empty state", () => {
    useWorkflowEditorStore.setState({ runId: "run-xyz-1" })
    render(<ExecutionPanel />)
    expect(screen.getByRole("button", { name: "Start run" })).toBeInTheDocument()
    expect(screen.getAllByText(/run-xyz-1/)).toHaveLength(1)
    expect(screen.getByText("Select Start run to run the workflow.")).toBeInTheDocument()
  })

  it.each([
    ["Cancel", false],
    ["Reset", true]
  ])("%s in the dialog (clears: %s) the pending submission, without window.confirm", async (button, clears) => {
    const confirm = vi.spyOn(window, "confirm")
    const pending = { key: "k", idempotencyKey: "i", inputs: {} }
    useWorkflowEditorStore.setState({ status: "idle", pendingRunSubmission: pending })
    render(<ExecutionPanel />)
    fireEvent.click(screen.getByRole("button", { name: "Reset pending submission" }))
    expect(await screen.findByText("A new run may repeat work already accepted by the server.")).toBeInTheDocument()
    fireEvent.click(await screen.findByRole("button", { name: button }))
    await act(async () => {})
    if (clears) await waitFor(() => expect(useWorkflowEditorStore.getState().pendingRunSubmission).toBeNull())
    else expect(useWorkflowEditorStore.getState().pendingRunSubmission).toEqual(pending)
    expect(confirm).not.toHaveBeenCalled()
  })
})
