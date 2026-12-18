import { describe, expect, it } from "vitest"
import { labelEdges } from "../WorkflowCanvas"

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
