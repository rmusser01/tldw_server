import { afterEach, describe, expect, it, vi } from "vitest"
import { act, cleanup, render, screen } from "@testing-library/react"
import { ExecutionPanel } from "../ExecutionPanel"
import { useWorkflowEditorStore } from "@/store/workflow-editor"

vi.mock("@/components/Common/Workflow", () => ({
  WorkflowRunInspector: () => <div data-testid="workflow-run-inspector" />
}))

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  useWorkflowEditorStore.setState({ nodes: [], edges: [], runId: null, status: "idle", nodeStates: {}, error: null, startedAt: null, completedAt: null })
})

describe("ExecutionPanel elapsed time", () => {
  it("never shows a smaller elapsed time when the run finishes", () => {
    vi.useFakeTimers()
    const T0 = Date.parse("2026-12-19T10:00:00Z")
    vi.setSystemTime(T0)
    const set = (state: Record<string, unknown>) => act(() => useWorkflowEditorStore.setState(state))
    set({ runId: "r1", status: "running", startedAt: T0, completedAt: null })
    render(<ExecutionPanel />)
    act(() => vi.advanceTimersByTime(11200))
    expect(screen.getByText("0:11")).toBeInTheDocument()
    set({ status: "completed", completedAt: T0 + 10000 })
    expect(screen.getByText("0:11")).toBeInTheDocument()

    vi.setSystemTime(T0)
    set({ runId: "r3", status: "running", startedAt: T0, completedAt: null })
    act(() => vi.advanceTimersByTime(15000))
    expect(screen.getByText("0:15")).toBeInTheDocument()
    set({ status: "completed", completedAt: T0 + 10000 })
    expect(screen.getByText("0:10")).toBeInTheDocument()

    vi.setSystemTime(T0)
    set({ runId: "r4", status: "running", startedAt: T0 + 3000, completedAt: null })
    expect(screen.getByText("0:00")).toBeInTheDocument()

    set({ runId: "r2", status: "completed", startedAt: T0, completedAt: T0 + 7000 })
    expect(screen.getByText("0:07")).toBeInTheDocument()
  })
})
