import { describe, it, expect } from "vitest"
import { planSourceLayout, type SourceLayoutWitness } from "../source-layout"

const local = [{ id: "a", mediaId: 1 }, { id: "b", mediaId: 2 }, { id: "c", mediaId: 3 }]
const native = local.map(s => ({ id: "native-" + s.id, media_id: s.mediaId, selected: true }))
const observed: SourceLayoutWitness = { workspaceId: "w", scopeKey: "s", local, selected: [], native }
describe("native Research source layout", () => {
  it("unlinks and reorders observed associations while retaining remote-only rows", () => {
    const remote = [native[0], { id: "new", media_id: 9, selected: false }, ...native.slice(1)]
    expect(planSourceLayout(observed, [local[2], local[0]], remote)).toEqual({
      ordered_ids: ["native-c", "new", "native-a"], remove_ids: ["native-b"],
    })
  })
  it("rejects an overlapping remote reorder or a rebound source ID", () => {
    const desired = [local[1], local[0]]
    expect(() => planSourceLayout(observed, desired, [...native].reverse())).toThrow("changed")
    expect(() => planSourceLayout(observed, desired, [{ ...native[0], media_id: 9 }, ...native.slice(1)])).toThrow("changed")
  })
})
