import { afterEach, describe, expect, it } from "vitest"
import { cleanup, render, screen } from "@testing-library/react"
import { ReactFlowProvider } from "@xyflow/react"
import { WorkflowNode } from "../WorkflowNode"

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

const renderNode = (data: { label: string; stepType: string }) =>
  render(
    <ReactFlowProvider>
      <WorkflowNode
        {...({
          id: "n1",
          data: { config: {}, ...data },
          selected: false
        } as any)}
      />
    </ReactFlowProvider>
  )

afterEach(cleanup)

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
