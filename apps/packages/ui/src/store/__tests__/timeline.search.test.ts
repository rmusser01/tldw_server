import { afterEach, expect, it, vi } from "vitest"
import { useTimelineStore } from "../timeline"

const buildGraph = vi.hoisted(() => vi.fn(async () => ({
  nodes: [{ id: "a", type: "message", message_ids: ["a", "b"], content: "next team meeting" }]
})))

vi.mock("@/services/timeline", async () => ({
  timelineGraphBuilder: { buildGraphForConversation: buildGraph },
  timelineSearch: (await import("@/services/timeline/search")).timelineSearch
}))

afterEach(() => {
  useTimelineStore.getState().closeTimeline()
  vi.useRealTimers()
})

it("runs a query entered while loading and marks stale results pending until the new mode settles", async () => {
  vi.useFakeTimers()
  const state = useTimelineStore.getState
  const opening = state().openTimeline("chat")
  state().setSearchQuery("next meeting")
  await opening
  expect(state().searchResults).toHaveLength(1)
  expect(state().searchPending).toBe(false)

  state().setSearchMode("substring")
  expect(state().searchPending).toBe(true)
  vi.runAllTimers()
  expect(state().searchPending).toBe(false)
  expect(state().searchResults).toHaveLength(0)

  state().setSearchQuery("meeting")
  expect(state().searchPending).toBe(true)
  state().clearSearch()
  vi.runAllTimers()
  expect(state().searchPending).toBe(false)
  expect(state().searchResults).toHaveLength(0)
})

it("keeps only a recovery key after a failed load or refresh", async () => {
  const state = useTimelineStore.getState
  buildGraph.mockRejectedValueOnce(new Error("Conversation private-chat-id not found"))
  await state().openTimeline("private-chat-id")
  expect(state().error).toBe("checkDeviceHistory")
  buildGraph.mockRejectedValueOnce(new Error("request_config_scope_changed"))
  await state().refreshGraph()
  expect(state().error).toBe("scopeChanged")
  await state().refreshGraph()
  expect(state().error).toBeNull()
})

it("shows an empty timeline for a graph with only the synthetic root", async () => {
  const state = useTimelineStore.getState
  const root = { nodes: [{ id: "root", type: "root", message_ids: [], content: "" }] }
  buildGraph.mockResolvedValueOnce(root)
  await state().openTimeline("chat", "missing")
  expect(state().graph).toBeNull()
  expect(state().selectedNodeId).toBeNull()
  await state().refreshGraph()
  expect(state().graph).not.toBeNull()
  state().selectNode("a")
  buildGraph.mockResolvedValueOnce(root)
  await state().refreshGraph()
  expect(state().graph).toBeNull()
  expect(state().selectedNodeId).toBeNull()
})

it("discards a load that finishes after the timeline closes", async () => {
  const state = useTimelineStore.getState
  const opening = state().openTimeline("chat")
  state().closeTimeline()
  await opening
  expect(state().graph).toBeNull()
  expect(state().isLoading).toBe(false)
})

it("retains the selected message when the builder groups it with another turn", async () => {
  const state = useTimelineStore.getState
  await state().openTimeline("chat", "b")
  expect(state().selectedNodeId).toBe("a")
  await state().refreshGraph()
  expect(state().selectedNodeId).toBe("a")
})
