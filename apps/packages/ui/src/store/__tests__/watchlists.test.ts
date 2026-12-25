import { beforeEach, describe, expect, it } from "vitest"
import { useWatchlistsStore } from "../watchlists"

describe("useWatchlistsStore cross-watchlist state isolation", () => {
  beforeEach(() => {
    useWatchlistsStore.getState().resetStore()
  })

  it("resets all watchlist-scoped filters, selections, drawers, and pages when switching between non-null watchlists", () => {
    const store = useWatchlistsStore.getState()
    store.setSelectedWatchlistId(1)
    store.setSelectedGroupId(10)
    store.setSelectedTagName("security")
    store.setSourcesSearch("cve")
    store.setSourcesPage(3)
    store.setJobsPage(2)
    store.setRunsJobFilter(44)
    store.setRunsStatusFilter("failed")
    store.setRunsPage(4)
    store.openRunDetail(99)
    store.setOutputsJobFilter(44)
    store.setOutputsRunFilter(99)
    store.setOutputsPage(5)
    store.openOutputPreview(123)
    store.setItemsSelectedSourceId(7)
    store.setItemsStatusFilter("filtered")
    store.setItemsSmartFilter("unread")
    store.setItemsSearchQuery("zero-day")
    store.setAlertsFilter({ itemId: 501, ruleId: 22 })
    store.openSourceForm(7)
    store.openJobForm(44)

    // Switch to a different Watchlist
    useWatchlistsStore.getState().setSelectedWatchlistId(2)

    const next = useWatchlistsStore.getState()
    expect(next.selectedWatchlistId).toBe(2)
    expect(next.selectedGroupId).toBeNull()
    expect(next.selectedTagName).toBeNull()
    expect(next.sourcesSearch).toBe("")
    expect(next.sourcesPage).toBe(1)
    expect(next.jobsPage).toBe(1)
    expect(next.runsJobFilter).toBeNull()
    expect(next.runsStatusFilter).toBeNull()
    expect(next.runsPage).toBe(1)
    expect(next.selectedRunId).toBeNull()
    expect(next.runDetailOpen).toBe(false)
    expect(next.outputsJobFilter).toBeNull()
    expect(next.outputsRunFilter).toBeNull()
    expect(next.outputsPage).toBe(1)
    expect(next.selectedOutputId).toBeNull()
    expect(next.outputPreviewOpen).toBe(false)
    expect(next.itemsSelectedSourceId).toBeNull()
    expect(next.itemsStatusFilter).toBe("all")
    expect(next.itemsSmartFilter).toBe("all")
    expect(next.itemsSearchQuery).toBe("")
    expect(next.alertsItemFilter).toBeNull()
    expect(next.alertsRuleFilter).toBeNull()
    expect(next.sourceFormOpen).toBe(false)
    expect(next.sourceFormEditId).toBeNull()
    expect(next.jobFormOpen).toBe(false)
    expect(next.jobFormEditId).toBeNull()
  })

  it("preserves filters during initial selection from null and when preserveFilters is true", () => {
    const store = useWatchlistsStore.getState()
    store.setRunsJobFilter(44)
    store.openRunDetail(55)
    store.setAlertsItemFilter(777)

    // Initial selection (null -> 1) preserves hydrated deep-link state
    useWatchlistsStore.getState().setSelectedWatchlistId(1)
    expect(useWatchlistsStore.getState().runsJobFilter).toBe(44)
    expect(useWatchlistsStore.getState().selectedRunId).toBe(55)
    expect(useWatchlistsStore.getState().runDetailOpen).toBe(true)
    expect(useWatchlistsStore.getState().alertsItemFilter).toBe(777)

    // Deep-link owner resolution switching 1 -> 9 with preserveFilters: true keeps deep-link state
    useWatchlistsStore.getState().setSelectedWatchlistId(9, { preserveFilters: true })
    expect(useWatchlistsStore.getState().selectedWatchlistId).toBe(9)
    expect(useWatchlistsStore.getState().runsJobFilter).toBe(44)
    expect(useWatchlistsStore.getState().selectedRunId).toBe(55)
    expect(useWatchlistsStore.getState().runDetailOpen).toBe(true)
    expect(useWatchlistsStore.getState().alertsItemFilter).toBe(777)
  })

  it("supports alerts item and rule filters and clearing them", () => {
    const store = useWatchlistsStore.getState()
    store.setAlertsItemFilter(101)
    store.setAlertsRuleFilter(15)
    expect(useWatchlistsStore.getState().alertsItemFilter).toBe(101)
    expect(useWatchlistsStore.getState().alertsRuleFilter).toBe(15)

    store.setAlertsFilter({ ruleId: 20 })
    expect(useWatchlistsStore.getState().alertsItemFilter).toBe(101)
    expect(useWatchlistsStore.getState().alertsRuleFilter).toBe(20)

    store.clearAlertsFilter()
    expect(useWatchlistsStore.getState().alertsItemFilter).toBeNull()
    expect(useWatchlistsStore.getState().alertsRuleFilter).toBeNull()
  })
})
