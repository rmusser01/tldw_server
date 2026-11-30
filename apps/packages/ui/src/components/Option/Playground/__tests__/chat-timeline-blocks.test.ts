import { describe, expect, it } from "vitest"

import { buildChatTimelineBlocks } from "../chat-timeline-blocks"

type Row = { clusterId?: string; messageType?: string; message_type?: string }
const single = (index: number) => ({ kind: "single", index })
const compare = (clusterId: string, userIndex: number, ...assistantIndices: number[]) =>
  ({ kind: "compare", clusterId, userIndex, assistantIndices })

// Count accesses to the history itself, including visits which produce no block.
function countReads(rows: Row[]) {
  let reads = 0
  const messages = new Proxy(rows, {
    get(target, key, receiver) {
      if (typeof key === "string" && /^\d+$/.test(key)) reads++
      return Reflect.get(target, key, receiver)
    }
  })
  return { messages, reads: () => reads }
}

describe.each(["chat", "model-playground"] as const)("%s comparison timeline", (surface) => {
  it.each([50, 100, 250, 500])("groups %i model comparisons in linear visits", (groups) => {
    const rows = Array.from({ length: groups }, (_, i) =>
      ["compare:user", "compare:reply", "compare:reply"].map((messageType) => ({
        messageType,
        clusterId: String(i)
      }))
    ).flat()
    const counter = countReads(rows)
    const blocks = buildChatTimelineBlocks(counter.messages, surface)
    expect(blocks).toHaveLength(groups)
    expect(blocks[groups - 1]).toEqual(compare(String(groups - 1), rows.length - 3, rows.length - 2, rows.length - 1))
    expect(counter.reads()).toBeLessThanOrEqual(2 * rows.length)
  })

  it("keeps single-model histories in order", () => {
    const rows = Array.from({ length: 200 }, () => ({}))
    const counter = countReads(rows)
    expect(buildChatTimelineBlocks(counter.messages, surface)).toEqual(rows.map((_, i) => single(i)))
    expect(counter.reads()).toBeLessThanOrEqual(2 * rows.length)
  })

  it("keeps orphan and ordinary rows in place when a new reply arrives", () => {
    const rows = [
      {},
      { clusterId: "a", messageType: "compare:reply" },
      { clusterId: "a", messageType: "compare:user" },
      { clusterId: "b", messageType: "compare:user" },
      { clusterId: "b", messageType: "compare:reply" },
      { clusterId: "a", messageType: "compare:user" },
      { clusterId: "a", messageType: "unknown" },
      { clusterId: "orphan", messageType: "compare:reply" },
      {}
    ]
    const before = buildChatTimelineBlocks(rows, surface)
    expect(before).toEqual([single(0), single(1), compare("a", 2, 1), compare("b", 3, 4), single(7), single(8)])
    const appended = [...rows, { clusterId: "a", messageType: "compare:reply" }]
    expect(buildChatTimelineBlocks(appended, surface)).toEqual([
      single(0), single(1), compare("a", 2, 1, 9), compare("b", 3, 4), single(7), single(8)
    ])
    expect(before[2]).toEqual(compare("a", 2, 1))
  })
})

it("preserves each surface’s image and legacy message visibility", () => {
  const rows = [
    { message_type: "image-generation:user" },
    { messageType: "image-generation:assistant" },
    { clusterId: "a", message_type: "compare:user" },
    { clusterId: "a", message_type: "compare:reply" },
    { messageType: "ordinary", message_type: "image-generation:user" },
    { clusterId: "b", messageType: "compare:user" },
    { clusterId: "b", messageType: "compare:reply" }
  ]
  expect(buildChatTimelineBlocks(rows, "chat")).toEqual([single(1), compare("a", 2, 3), single(4), compare("b", 5, 6)])
  expect(buildChatTimelineBlocks(rows, "model-playground")).toEqual([
    single(0), single(1), single(2), single(3), single(4), compare("b", 5, 6)
  ])
})
