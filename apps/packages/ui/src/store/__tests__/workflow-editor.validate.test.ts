// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest"
import { useWorkflowEditorStore } from "../workflow-editor"
import type { WorkflowNode } from "@/types/workflow-editor"

const node = (id: string, stepType: string): WorkflowNode =>
  ({
    id,
    type: stepType,
    position: { x: 0, y: 0 },
    data: { label: id, stepType, config: {} }
  }) as WorkflowNode

describe("workflow editor connectivity warnings", () => {
  beforeEach(() => {
    useWorkflowEditorStore.getState().newWorkflow()
  })

  it("a blank workflow has no warnings", () => {
    const { issues } = useWorkflowEditorStore.getState().validate()
    expect(issues).toEqual([])
  })

  it("still warns about unconnected Start, Log and End nodes", () => {
    useWorkflowEditorStore.setState({
      nodes: [node("s", "start"), node("l", "log"), node("e", "end")],
      edges: []
    })
    const { issues } = useWorkflowEditorStore.getState().validate()
    expect(issues.filter((i) => i.severity === "warning").length).toBeGreaterThan(0)
  })
})
