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
