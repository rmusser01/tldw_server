import { afterEach, describe, expect, it, vi } from "vitest"
import { cleanup, render, screen } from "@testing-library/react"
import { ExecutionPanel } from "../ExecutionPanel"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import type { WorkflowNode } from "@/types/workflow-editor"

vi.mock("@/components/Common/Workflow", () => ({
  WorkflowRunInspector: () => <div data-testid="workflow-run-inspector" />
}))

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  useWorkflowEditorStore.setState({ nodes: [], edges: [], runId: null, status: "idle", nodeStates: {}, error: null, startedAt: null, completedAt: null })
})

describe("ExecutionPanel timeline", () => {
  it("shows each step's status without antd Timeline deprecation warnings", () => {
    const logged: string[] = []
    const record = (...args: unknown[]) => { logged.push(args.map(String).join(" ")) }
    vi.spyOn(console, "error").mockImplementation(record)
    vi.spyOn(console, "warn").mockImplementation(record)
    const node: WorkflowNode = { id: "n1", type: "step", position: { x: 0, y: 0 }, data: { label: "Log", stepType: "log", config: {} } }
    useWorkflowEditorStore.setState({
      nodes: [node],
      runId: "r1",
      status: "completed",
      nodeStates: { n1: { nodeId: "n1", status: "success", durationMs: 1200 } }
    })

    render(<ExecutionPanel />)

    expect(screen.getByRole("button", { name: "Log" })).toBeInTheDocument()
    expect(screen.getByText("1.20s")).toBeInTheDocument()
    expect(logged.filter((line) => line.includes("[antd: Timeline]"))).toEqual([])
  })
})
