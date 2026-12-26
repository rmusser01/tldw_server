import { describe, expect, it } from "vitest"
import { compileWorkflowCanvas, nameStepsInMessage, reopenWorkflowDefinition } from "../workflow-editor-definition"
import type { ServerWorkflowDefinition, WorkflowNode } from "@/types/workflow-editor"

const canvas = (count = 2): ServerWorkflowDefinition => {
  const ids = ["start", ...Array.from({ length: count }, (_, index) => `step-${index}`), "end"]
  return { name: "Linear workflow", nodes: ids.map((id, index) => ({ id, type: id === "start" || id === "end" ? id : "step", position: { x: index * 100, y: 0 }, data: { label: id, stepType: id === "start" || id === "end" ? id : "text_clean", config: id === "start" ? { inputSchema: { type: "object", required: ["text"], properties: { text: { type: "string" } } } } : id === "end" ? {} : { text: "{{ inputs.text }}" } } })), edges: ids.slice(0, -1).map((id, index) => ({ id: `edge-${index}`, source: id, target: ids[index + 1] })) }
}

describe("workflow canvas definition boundary", () => {
  it.each(Array.from({ length: 12 }, (_, index) => index + 1))("keeps connected execution order and round-trip identity for %s steps irrespective of canvas order", (count) => {
    const original = canvas(count)
    original.nodes.reverse()
    const definition = compileWorkflowCanvas(original)
    expect(definition.steps.map((step) => step.id)).toEqual(Array.from({ length: count }, (_, index) => `step-${index}`))
    expect(reopenWorkflowDefinition({ id: 4, name: definition.name, version: 1, is_active: true, definition }).nodes).toEqual(original.nodes)
  })
  it("refuses an edge wired from a Rejected handle but compiles one from Approved", () => {
    const value = canvas(2)
    value.edges[1].sourceHandle = "approved"
    expect(() => compileWorkflowCanvas(value)).not.toThrow()
    value.edges[1].sourceHandle = "rejected"
    expect(() => compileWorkflowCanvas(value)).toThrow("A rejection stops the run. Connect the next step from Approved.")
  })
  it("accepts actual server defaults without treating them as a changed canvas", () => {
    const definition = compileWorkflowCanvas(canvas())
    definition.steps = definition.steps.map((step) => ({ ...step, retry: 0, timeout_seconds: 300, on_success: null, on_failure: null, on_timeout: null }))
    expect(reopenWorkflowDefinition({ id: 4, name: definition.name, version: 1, is_active: true, definition }).id).toBe("4")
  })
  it.each(["fan-out", "disconnected", "cycle", "output-mapping", "branch", "invalid-schema"])("refuses unsupported %s authoring before Save or Run", (kind) => {
    const value = canvas()
    if (kind === "fan-out") value.edges.push({ id: "extra", source: "start", target: "step-1" })
    if (kind === "disconnected") value.edges.pop()
    if (kind === "cycle") value.edges[2].target = "step-0"
    if (kind === "output-mapping") value.nodes[3].data.config.outputMapping = "$.text"
    if (kind === "branch") value.nodes[1].data.stepType = "branch"
    if (kind === "invalid-schema") value.nodes[0].data.config.inputSchema = "{"
    expect(() => compileWorkflowCanvas(value)).toThrow()
  })
  it("refuses presentation metadata that changes the executable saved config", () => {
    const definition = compileWorkflowCanvas(canvas())
    definition.steps[0].config = { text: "a different executable instruction" }
    expect(() => reopenWorkflowDefinition({ id: 4, name: definition.name, version: 1, is_active: true, definition })).toThrow("does not match")
  })
  it.each(["plain webhook", "editor webhook", "adapter metadata", "default inputs", "tags", "future editor metadata"])("refuses %s that Open and Save cannot preserve", (kind) => {
    const definition = compileWorkflowCanvas(canvas())
    if (kind === "plain webhook") { delete definition.metadata; Object.assign(definition, { on_completion_webhook: "https://workflow.test/completed" }) }
    if (kind === "editor webhook") Object.assign(definition, { on_completion_webhook: { url: "https://workflow.test/completed", include_outputs: true } })
    if (kind === "adapter metadata") definition.metadata = { ...definition.metadata, adapter: { output_format: "research" } }
    if (kind === "default inputs") definition.inputs = { text: "saved default" }
    if (kind === "tags") Object.assign(definition, { tags: ["research"] })
    if (kind === "future editor metadata") definition.metadata = { editor: { version: 2, canvas: canvas() } }
    expect(() => reopenWorkflowDefinition({ id: 4, name: definition.name, version: 1, is_active: true, definition })).toThrow(/cannot preserve|unsupported editor metadata/)
  })
})

describe("nameStepsInMessage", () => {
  const nameOf = (node: WorkflowNode) => node.data.label
  it("replaces a quoted step id with the step's name", () => {
    const nodes = [{ id: "node-1-abc", data: { label: "Log" } }] as WorkflowNode[]
    expect(nameStepsInMessage("Invalid config for step 'node-1-abc': missing required field 'message'", nodes, nameOf)).toEqual({
      message: `Invalid config for step "Log": missing required field 'message'`,
      stepIds: ["node-1-abc"]
    })
  })

  it("renames a quoted id only where the message names a step", () => {
    const nodes = [{ id: "message", data: { label: "Log" } }] as WorkflowNode[]
    expect(nameStepsInMessage("Invalid config for step 'message': missing required field 'message'", nodes, nameOf)).toEqual({
      message: `Invalid config for step "Log": missing required field 'message'`,
      stepIds: ["message"]
    })
  })

  it("leaves a quoted id that does not follow 'step'", () => {
    const nodes = [{ id: "message", data: { label: "Log" } }] as WorkflowNode[]
    expect(nameStepsInMessage("unknown field 'message'", nodes, nameOf)).toEqual({ message: "unknown field 'message'", stepIds: [] })
  })

  it("names both steps in a routing message", () => {
    const nodes = [{ id: "a", data: { label: "First" } }, { id: "b", data: { label: "Second" } }] as WorkflowNode[]
    expect(nameStepsInMessage("Step 'a' on_success points to unknown step 'b'", nodes, nameOf)).toEqual({
      message: `Step "First" on_success points to unknown step "Second"`,
      stepIds: ["a", "b"]
    })
  })

  it("names an unlabelled step by its type in a compile error", () => {
    const value = canvas(1)
    const step = value.nodes.find((node) => node.id === "step-0")!
    step.data = { ...step.data, label: "", stepType: "branch" }
    expect(() => compileWorkflowCanvas(value)).toThrow("Unsupported routing or configuration in Branch.")
  })

  it("labels a reopened unnamed step by its type", () => {
    const definition = { name: "Plain", version: 1, steps: [{ id: "s1", type: "wait_for_human", config: {} }] }
    const reopened = reopenWorkflowDefinition({ id: 4, name: "Plain", version: 1, is_active: true, definition } as never)
    expect(reopened.nodes.find((node) => node.id === "s1")?.data.label).toBe("Human Approval")
  })

  it("lets the longer of two overlapping ids name its own step", () => {
    const nodes = [{ id: "a", data: { label: "First" } }, { id: "a'b", data: { label: "Second" } }] as WorkflowNode[]
    expect(nameStepsInMessage("Invalid config for step 'a'b': missing required field 'message'", nodes, nameOf)).toEqual({
      message: `Invalid config for step "Second": missing required field 'message'`,
      stepIds: ["a'b"]
    })
  })
})
