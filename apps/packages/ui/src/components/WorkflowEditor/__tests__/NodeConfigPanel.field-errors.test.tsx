import { afterEach, expect, it, vi } from "vitest"
import { cleanup, render, screen } from "@testing-library/react"
import NodeConfigPanel from "../NodeConfigPanel"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import { buildStepRegistry } from "@/services/workflow-editor/step-registry"

// Unlike NodeConfigPanel.test.tsx, antd's Form.Item stays real here: it is what
// draws the field's error state.
vi.mock("../dynamic-options", () => ({
  useWorkflowDynamicOptions: () => ({ optionsByKey: {}, loadingByKey: {} })
}))

const initial = useWorkflowEditorStore.getState()

afterEach(() => {
  cleanup()
  useWorkflowEditorStore.setState(initial, true)
})

it("shows a required-field error on the field itself", () => {
  useWorkflowEditorStore.setState({
    nodes: [
      {
        id: "n1",
        type: "log",
        position: { x: 0, y: 0 },
        data: { label: "Log", stepType: "log", config: {} }
      }
    ],
    edges: [],
    selectedNodeIds: ["n1"],
    stepRegistry: buildStepRegistry([]),
    stepSchemas: {
      log: {
        type: "object",
        properties: { message: { type: "string" } },
        required: ["message"]
      }
    }
  })
  useWorkflowEditorStore.getState().validate()

  render(<NodeConfigPanel />)

  const help = screen.getByText("Log: Message is required")
  expect(help.closest(".ant-form-item")).toHaveClass("ant-form-item-has-error")
  expect(help.closest(".ant-form-item")).toHaveTextContent("Message")
  // Assistive technology hears the error, not only sees it.
  const control = help.closest(".ant-form-item")!.querySelector("textarea")
  expect(control).toHaveAttribute("aria-invalid", "true")
  expect(control).toHaveAccessibleDescription("Log: Message is required")
})
