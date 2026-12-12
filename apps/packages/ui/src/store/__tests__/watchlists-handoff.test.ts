import { expect, it } from "vitest"
import { useWatchlistsStore } from "../watchlists"

it("clears an article suggestion when the Watchlist changes", () => {
  const state = useWatchlistsStore.getState
  state().setSelectedWatchlistId(1)
  state().setAlertSeed({ title: "Release", sourceId: 2 })
  state().setActiveTab("alerts")
  expect(state().alertSeed?.sourceId).toBe(2)
  state().setSelectedWatchlistId(3)
  expect(state().alertSeed).toBeNull()
  state().resetStore()
})

it("keeps report inputs across tabs but clears them on a different Watchlist", () => {
  const state = useWatchlistsStore.getState
  state().setSelectedWatchlistId(1)
  state().setReportSelection({ generation: 1, page: 1, queueRun: null, items: [] })
  state().setActiveTab("outputs")
  expect(state().reportSelection?.generation).toBe(1)
  state().setSelectedWatchlistId(2)
  expect(state().reportSelection).toBeNull()
  state().resetStore()
})
