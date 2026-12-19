import { afterEach, describe, expect, it } from "vitest"
import { cleanup, render, screen } from "@testing-library/react"
import { ReactFlowProvider } from "@xyflow/react"
import { WorkflowNode } from "../WorkflowNode"
import { useWorkflowEditorStore, type WorkflowEditorState } from "@/store/workflow-editor"

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

const initial = useWorkflowEditorStore.getState()

const renderNode = (
  data: { label: string; stepType: string },
  { id = "n1", state = {} }: { id?: string; state?: Partial<WorkflowEditorState> } = {}
) => {
  useWorkflowEditorStore.setState(state)
  return render(
    <ReactFlowProvider>
      <WorkflowNode
        {...({
          id,
          data: { config: {}, ...data },
          selected: false
        } as any)}
      />
    </ReactFlowProvider>
  )
}

afterEach(() => {
  cleanup()
  useWorkflowEditorStore.setState(initial, true)
})

describe("WorkflowNode type badge", () => {
  it("is hidden when the title already says the step type", () => {
    renderNode({ label: "Log", stepType: "log" })
    expect(screen.getAllByText(/^log$/i)).toHaveLength(1)
  })

  it("shows the step type under a custom title", () => {
    renderNode({ label: "Greet", stepType: "log" })
    expect(screen.getByText("Greet")).toBeInTheDocument()
    expect(screen.getByText("Log")).toBeInTheDocument()
  })
})

describe("WorkflowNode errors", () => {
  it("rings a node with an error issue and shows the message without its name", () => {
    const { container } = renderNode(
      { label: "Log", stepType: "log" },
      {
        id: "n1",
        state: {
          issues: [
            { id: "required-n1-message", nodeId: "n1", field: "message", severity: "error", message: "Log: Message is required" }
          ]
        }
      }
    )
    expect(container.querySelector(".ring-danger")).not.toBeNull()
    // The node's title already names the step.
    expect(screen.getByText("Message is required")).toBeInTheDocument()
    expect(screen.queryByText("Log: Message is required")).toBeNull()
  })

  it("rings a node that a failed save named", () => {
    const { container } = renderNode(
      { label: "Log", stepType: "log" },
      { id: "n1", state: { saveErrorStepIds: ["n1"] } }
    )
    expect(container.querySelector(".ring-danger")).not.toBeNull()
  })

  it("leaves other nodes unringed", () => {
    const { container } = renderNode(
      { label: "Log", stepType: "log" },
      { id: "n2", state: { saveErrorStepIds: ["n1"] } }
    )
    expect(container.querySelector(".ring-danger")).toBeNull()
  })
})

describe("WorkflowNode output labels", () => {
  it("shows a label on each output of a multi-output node", () => {
    renderNode({ label: "Human Approval", stepType: "wait_for_human" })
    expect(screen.getByText("Approved")).toBeInTheDocument()
    expect(screen.getByText("Rejected")).toBeInTheDocument()
    // Announced as an output, not as a status next to the title.
    expect(screen.getByText("Approved").parentElement).toHaveTextContent("Output Approved")
  })

  it("shows no output label on a single-output node", () => {
    renderNode({ label: "Log", stepType: "log" })
    expect(screen.queryByText("Passthrough")).toBeNull()
  })
})
