// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useWorkflowEditorStore } from "../workflow-editor"
import { getWorkflowStepTypes } from "@/services/tldw/workflows"
import { compileWorkflowCanvas } from "@/services/workflow-editor-definition"
import type { ServerWorkflowDefinition, WorkflowNode, WorkflowStepSchema } from "@/types/workflow-editor"

vi.mock("@/services/tldw/workflows", () => ({
  getWorkflowStepTypes: vi.fn(),
  getWorkflowInvestigation: vi.fn()
}))

const DELAY_SCHEMA = {
  type: "object",
  properties: { milliseconds: { type: "integer", minimum: 1, default: 1000 } },
  required: ["milliseconds"]
} as WorkflowStepSchema

const node = (id: string, type: string, stepType: string): WorkflowNode =>
  ({ id, type, position: { x: 0, y: 0 }, data: { label: id, stepType, config: {} } }) as WorkflowNode

const canvas = (): ServerWorkflowDefinition => ({
  name: "Imported",
  description: "",
  nodes: [node("start", "start", "start"), node("wait", "step", "delay"), node("end", "end", "end")],
  edges: [
    { id: "e1", source: "start", target: "wait", sourceHandle: "output", targetHandle: "input" },
    { id: "e2", source: "wait", target: "end", sourceHandle: "output", targetHandle: "input" }
  ]
})

const delayConfig = () => useWorkflowEditorStore.getState().nodes.find((n) => n.id === "wait")!.data.config

describe("workflow editor import", () => {
  beforeEach(() => {
    useWorkflowEditorStore.getState().newWorkflow()
    useWorkflowEditorStore.setState({ stepSchemas: { delay: DELAY_SCHEMA }, stepTypesStatus: "ready" })
  })

  it("fills a required default when a canvas is imported", () => {
    useWorkflowEditorStore.getState().importWorkflow(canvas())

    const state = useWorkflowEditorStore.getState()
    expect(delayConfig()).toEqual({ milliseconds: 1000 })
    expect(state.isDirty).toBe(true)
    expect(state.validate().issues.filter((issue) => issue.id.startsWith("required-"))).toEqual([])
    expect(compileWorkflowCanvas(state.saveWorkflow()).steps[0].config.milliseconds).toBe(1000)
  })

  it("leaves a reopened workflow's config untouched", () => {
    useWorkflowEditorStore.getState().loadWorkflow(canvas())

    expect(delayConfig()).toEqual({})
    expect(useWorkflowEditorStore.getState().isDirty).toBe(false)
  })

  it("fills the default once when step types arrive after an import", async () => {
    useWorkflowEditorStore.setState({ stepSchemas: {}, stepTypesStatus: "idle" })
    let resolve!: (steps: Awaited<ReturnType<typeof getWorkflowStepTypes>>) => void
    vi.mocked(getWorkflowStepTypes).mockReturnValueOnce(new Promise((r) => { resolve = r }))
    const loading = useWorkflowEditorStore.getState().loadStepTypes()

    useWorkflowEditorStore.getState().importWorkflow(canvas())
    expect(delayConfig()).toEqual({})

    resolve([{ name: "delay", description: "Pause", schema: DELAY_SCHEMA }])
    await loading
    const filled = delayConfig()
    expect(filled).toEqual({ milliseconds: 1000 })

    vi.mocked(getWorkflowStepTypes).mockResolvedValueOnce([{ name: "delay", description: "Pause", schema: DELAY_SCHEMA }])
    await useWorkflowEditorStore.getState().loadStepTypes(true)
    expect(delayConfig()).toBe(filled)
  })
})
