// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useWorkflowEditorStore } from "../workflow-editor"
import { BASE_STEP_REGISTRY } from "@/components/WorkflowEditor/step-registry"
import { getWorkflowStepTypes } from "@/services/tldw/workflows"
import type { WorkflowNode, WorkflowStepSchema } from "@/types/workflow-editor"

vi.mock("@/services/tldw/workflows", () => ({
  getWorkflowStepTypes: vi.fn(),
  getWorkflowInvestigation: vi.fn()
}))

const node = (id: string, stepType: string): WorkflowNode =>
  ({
    id,
    type: stepType,
    position: { x: 0, y: 0 },
    data: { label: id, stepType, config: {} }
  }) as WorkflowNode

const LOG_SCHEMA: WorkflowStepSchema = {
  type: "object",
  properties: { message: { type: "string" } },
  required: ["message"]
}

// As GET /api/v1/workflows/step-types returns it.
const DELAY_SCHEMA = {
  type: "object",
  properties: { milliseconds: { type: "integer", minimum: 1, default: 1000 } },
  required: ["milliseconds"],
  additionalProperties: false,
  example: { milliseconds: 500 },
  min_engine_version: "0.1.0"
} as WorkflowStepSchema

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

describe("workflow editor required config fields", () => {
  beforeEach(() => {
    useWorkflowEditorStore.getState().newWorkflow()
  })

  const requiredIssues = () =>
    useWorkflowEditorStore
      .getState()
      .validate()
      .issues.filter((issue) => issue.id.startsWith("required-"))

  it("flags an empty required field until it is filled", () => {
    useWorkflowEditorStore.setState({ stepSchemas: { log: LOG_SCHEMA } })
    const id = useWorkflowEditorStore
      .getState()
      .addNode({ type: "log", position: { x: 0, y: 0 } })

    expect(requiredIssues()).toEqual([
      {
        id: `required-${id}-message`,
        nodeId: id,
        field: "message",
        severity: "error",
        message: "Log: Message is required"
      }
    ])

    useWorkflowEditorStore.getState().updateNode(id, { config: { message: "hi" } })
    expect(requiredIssues()).toEqual([])
  })

  it("ignores a required field that is hidden by its showWhen", () => {
    useWorkflowEditorStore.setState({
      stepSchemas: { log: LOG_SCHEMA },
      stepRegistry: {
        ...BASE_STEP_REGISTRY,
        log: {
          ...BASE_STEP_REGISTRY.log,
          configSchema: [
            {
              key: "message",
              type: "textarea",
              label: "Message",
              showWhen: { field: "level", value: "error" }
            }
          ]
        }
      }
    })
    useWorkflowEditorStore.setState({
      nodes: [{ ...node("l", "log"), data: { label: "Log", stepType: "log", config: { level: "info" } } }]
    })

    expect(requiredIssues()).toEqual([])
  })

  it("ignores a required key with no resolved field", () => {
    useWorkflowEditorStore.setState({
      stepSchemas: { log: { type: "object", properties: { level: { type: "string" } }, required: ["message"] } },
      nodes: [node("l", "log")]
    })

    expect(requiredIssues()).toEqual([])
  })

  it("ignores registry-only required fields when the server sends no schema", () => {
    useWorkflowEditorStore.setState({ stepSchemas: {}, nodes: [node("r", "rag_search")] })

    expect(requiredIssues()).toEqual([])
  })

  it("seeds a new Delay node with the server's default milliseconds", () => {
    useWorkflowEditorStore.setState({ stepSchemas: { delay: DELAY_SCHEMA } })
    const id = useWorkflowEditorStore
      .getState()
      .addNode({ type: "delay", position: { x: 0, y: 0 } })

    const delay = useWorkflowEditorStore.getState().nodes.find((n) => n.id === id)!
    expect(delay.data.config.milliseconds).toBe(1000)
    expect(requiredIssues()).toEqual([])
  })

  it("seeds a Delay node added before the step types load", async () => {
    const id = useWorkflowEditorStore
      .getState()
      .addNode({ type: "delay", position: { x: 0, y: 0 } })
    const before = useWorkflowEditorStore.getState().nodes.find((n) => n.id === id)!
    expect(before.data.config.milliseconds).toBeUndefined()
    vi.mocked(getWorkflowStepTypes).mockResolvedValue([
      { name: "delay", description: "Pause", schema: DELAY_SCHEMA }
    ])

    await useWorkflowEditorStore.getState().loadStepTypes()

    const delay = useWorkflowEditorStore.getState().nodes.find((n) => n.id === id)!
    expect(delay.data.config.milliseconds).toBe(1000)
  })

  it("keeps the same nodes when the step types fill nothing", async () => {
    const nodes = useWorkflowEditorStore.getState().nodes
    vi.mocked(getWorkflowStepTypes).mockResolvedValue([
      { name: "delay", description: "Pause", schema: DELAY_SCHEMA }
    ])

    await useWorkflowEditorStore.getState().loadStepTypes()

    expect(useWorkflowEditorStore.getState().nodes).toBe(nodes)
  })
})

describe("workflow editor selectNode", () => {
  it("leaves only the chosen node selected on the canvas", () => {
    useWorkflowEditorStore.setState({
      nodes: [
        { ...node("a", "log"), selected: true },
        node("b", "log"),
        { ...node("c", "log"), selected: true }
      ]
    })

    useWorkflowEditorStore.getState().selectNode("b")

    const state = useWorkflowEditorStore.getState()
    expect(state.nodes.filter((n) => n.selected).map((n) => n.id)).toEqual(["b"])
    expect(state.selectedNodeIds).toEqual(["b"])
    expect(state.sidebarPanel).toBe("config")
  })
})
