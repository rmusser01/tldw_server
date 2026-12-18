import { describe, expect, it } from "vitest"
import { renderHook } from "@testing-library/react"
import { FOCUS_CLASSES, labelEdges, useLabelledEdges } from "../WorkflowCanvas"

const node = (id: string, label: string) =>
  ({ id, type: "log", position: { x: 0, y: 0 }, data: { label, stepType: "log", config: {} } }) as any

describe("labelEdges", () => {
  it("names both ends by label", () => {
    const [edge] = labelEdges(
      [{ id: "e1", source: "a", target: "b" } as any],
      [node("a", "Start"), node("b", "Log")]
    )
    expect(edge.ariaLabel).toBe("Connection from Start to Log")
  })

  it("falls back to the id when a node is missing", () => {
    const [edge] = labelEdges([{ id: "e1", source: "a", target: "zz" } as any], [node("a", "Start")])
    expect(edge.ariaLabel).toBe("Connection from Start to zz")
  })
})

describe("useLabelledEdges", () => {
  it("keeps edge identity when a node only moves", () => {
    const edges = [{ id: "e1", source: "a", target: "b" } as any]
    const nodes = [node("a", "Start"), node("b", "Log")]
    const { result, rerender } = renderHook(({ n }) => useLabelledEdges(edges, n), { initialProps: { n: nodes } })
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
    expect(/(?<!\\)__/.test(FOCUS_CLASSES)).toBe(false)
    expect(/react-flow(?!\\_\\_)/.test(FOCUS_CLASSES)).toBe(false)
  })
})
