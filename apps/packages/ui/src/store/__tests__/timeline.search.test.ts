import { afterEach, expect, it, vi } from "vitest"
import { useTimelineStore } from "../timeline"

vi.mock("@/services/timeline", async () => ({
  timelineGraphBuilder: {
    buildGraphForConversation: async () => ({
      nodes: [{ id: "a", type: "user", content: "next team meeting" }]
    })
  },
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
