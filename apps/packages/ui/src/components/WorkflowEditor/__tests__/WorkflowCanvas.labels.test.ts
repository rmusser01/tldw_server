import { describe, expect, it } from "vitest"
import { renderHook } from "@testing-library/react"
import { FOCUS_CLASSES, labelEdges, useLabelledEdges } from "../WorkflowCanvas"
import { BASE_STEP_REGISTRY } from "@/services/workflow-editor/step-registry"

const node = (id: string, label: string) =>
  ({ id, type: "log", position: { x: 0, y: 0 }, data: { label, stepType: "log", config: {} } }) as any

describe("labelEdges", () => {
  it("names both ends by label", () => {
    const [edge] = labelEdges(
      [{ id: "e1", source: "a", target: "b" } as any],
      [node("a", "Start"), node("b", "Log")],
      {}
    )
    expect(edge.ariaLabel).toBe("Connection from Start to Log")
  })

  it("names a blank-labelled node by its step type's label, not its id", () => {
    const blank = { ...node("n-17", "  "), data: { label: "  ", stepType: "start", config: {} } }
    const [edge] = labelEdges(
      [{ id: "e1", source: "n-17", target: "b" } as any],
      [blank, node("b", "Log")],
      { start: { label: "Start" } } as any
    )
    expect(edge.ariaLabel).toBe("Connection from Start to Log")
  })

  it("names the output a connection leaves on a step with more than one", () => {
    const approval = { id: "h", type: "step", position: { x: 0, y: 0 }, data: { label: "Human Approval", stepType: "wait_for_human", config: {} } } as any
    const end = { id: "end", type: "end", position: { x: 0, y: 0 }, data: { label: "End", stepType: "end", config: {} } } as any
    const [edge] = labelEdges([{ id: "e1", source: "h", target: "end", sourceHandle: "approved" } as any], [approval, end], BASE_STEP_REGISTRY)
    expect(edge.ariaLabel).toBe("Connection from Human Approval (Approved) to End")
  })

  it("keeps a single-output step's connection name", () => {
    const [edge] = labelEdges([{ id: "e1", source: "a", target: "b", sourceHandle: "output" } as any], [node("a", "Log"), node("b", "End")], BASE_STEP_REGISTRY)
    expect(edge.ariaLabel).toBe("Connection from Log to End")
  })

  it("falls back to the id when a node is missing", () => {
    const [edge] = labelEdges([{ id: "e1", source: "a", target: "zz" } as any], [node("a", "Start")], {})
    expect(edge.ariaLabel).toBe("Connection from Start to zz")
  })
})

describe("useLabelledEdges", () => {
  it("keeps edge identity when a node only moves", () => {
    const edges = [{ id: "e1", source: "a", target: "b" } as any]
    const registry = {}
    const nodes = [node("a", "Start"), node("b", "Log")]
    const { result, rerender } = renderHook(({ n }) => useLabelledEdges(edges, n, registry), { initialProps: { n: nodes } })
    const first = result.current
    rerender({ n: nodes.map((x) => ({ ...x, position: { x: 5, y: 5 } })) })
    expect(result.current).toBe(first)
    rerender({ n: [node("a", "Renamed"), nodes[1]] })
    expect(result.current[0].ariaLabel).toBe("Connection from Renamed to Log")
  })
})

describe("FOCUS_CLASSES", () => {
  it("has no unescaped double underscore (Tailwind turns _ into a space)", () => {
    expect(FOCUS_CLASSES).toContain("react-flow\\_\\_node")
    // Dashed and offset further out, so it differs from the selection ring.
    expect(FOCUS_CLASSES).toContain("!outline-dashed")
    expect(FOCUS_CLASSES).toContain("!outline-offset-4")
    expect(/(?<!\\)__/.test(FOCUS_CLASSES)).toBe(false)
    expect(/react-flow(?!\\_\\_)/.test(FOCUS_CLASSES)).toBe(false)
  })
})
