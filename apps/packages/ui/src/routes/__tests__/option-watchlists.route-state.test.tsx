// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { Link, MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router-dom"
import OptionWatchlists from "../option-watchlists"

const routeStateMocks = vi.hoisted(() => ({
  setActiveTab: vi.fn(),
  setSelectedWatchlistId: vi.fn(),
  listeners: new Set<() => void>(),
  setReaderContext: vi.fn(),
  setItemsSelectedSourceId: vi.fn(),
  setItemsSmartFilter: vi.fn(),
  setItemsStatusFilter: vi.fn(),
  setItemsSearchQuery: vi.fn(),
  setRunsJobFilter: vi.fn(),
  setRunsStatusFilter: vi.fn(),
  openRunDetail: vi.fn(),
  setOutputsJobFilter: vi.fn(),
  setOutputsRunFilter: vi.fn(),
  openOutputPreview: vi.fn(),
  stateRef: { current: {} as Record<string, unknown> }
}))

const serviceMocks = vi.hoisted(() => ({
  getWatchlistRun: vi.fn().mockRejectedValue(new Error("not found")),
  getWatchlistJob: vi.fn().mockRejectedValue(new Error("not found")),
  getWatchlistOutput: vi.fn().mockRejectedValue(new Error("not found"))
}))
vi.mock("@/services/watchlists", () => serviceMocks)

vi.mock("@/components/Layouts/Layout", () => ({
  __esModule: true,
  default: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="option-layout">{children}</div>
  )
}))

vi.mock("@/components/Common/RouteErrorBoundary", () => ({
  RouteErrorBoundary: ({
    children,
    routeId,
    routeLabel
  }: {
    children: React.ReactNode
    routeId: string
    routeLabel: string
  }) => (
    <div data-route-boundary={routeId} data-route-label={routeLabel}>
      {children}
    </div>
  )
}))

vi.mock("@/components/Option/Watchlists/WatchlistsPlaygroundPage", () => ({
  WatchlistsPlaygroundPage: () => <div data-testid="watchlists-playground">
    <Link to="/watchlists?tab=items&source_id=22&item_q=orbit">Another source</Link>
  </div>
}))

vi.mock("@/store/watchlists", async () => {
  const { useSyncExternalStore } = await import("react")
  const subscribe = (listener: () => void) => {
    routeStateMocks.listeners.add(listener)
    return () => { routeStateMocks.listeners.delete(listener) }
  }
  const useWatchlistsStore = (selector: (state: Record<string, unknown>) => unknown) =>
    useSyncExternalStore(subscribe, () => selector(routeStateMocks.stateRef.current))
  return {
    useWatchlistsStore: Object.assign(useWatchlistsStore, { getState: () => routeStateMocks.stateRef.current })
  }
})

const createStoreState = (): Record<string, unknown> => ({
  activeTab: "overview",
  selectedWatchlistId: null,
  setActiveTab: routeStateMocks.setActiveTab,
  setSelectedWatchlistId: routeStateMocks.setSelectedWatchlistId,
  setReaderContext: routeStateMocks.setReaderContext,
  setItemsSelectedSourceId: routeStateMocks.setItemsSelectedSourceId,
  setItemsSmartFilter: routeStateMocks.setItemsSmartFilter,
  setItemsStatusFilter: routeStateMocks.setItemsStatusFilter,
  setItemsSearchQuery: routeStateMocks.setItemsSearchQuery,
  setRunsJobFilter: routeStateMocks.setRunsJobFilter,
  setRunsStatusFilter: routeStateMocks.setRunsStatusFilter,
  openRunDetail: routeStateMocks.openRunDetail,
  setOutputsJobFilter: routeStateMocks.setOutputsJobFilter,
  setOutputsRunFilter: routeStateMocks.setOutputsRunFilter,
  openOutputPreview: routeStateMocks.openOutputPreview
})

const renderAt = (path: string) =>
  render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/watchlists" element={<OptionWatchlists />} />
      </Routes>
    </MemoryRouter>
  )

describe("option-watchlists route query handoff", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    routeStateMocks.stateRef.current = createStoreState()
  })

  it("applies items deep-link filters from query params", async () => {
    renderAt("/watchlists?tab=items&source_id=12&item_smart=todayUnread&item_status=filtered&item_q=chip")

    await waitFor(() => {
      expect(routeStateMocks.setActiveTab).toHaveBeenCalledWith("items")
    })
    expect(routeStateMocks.setItemsSelectedSourceId).toHaveBeenCalledWith(12)
    expect(routeStateMocks.setItemsSmartFilter).toHaveBeenCalledWith("todayUnread")
    expect(routeStateMocks.setItemsStatusFilter).toHaveBeenCalledWith("filtered")
    expect(routeStateMocks.setItemsSearchQuery).toHaveBeenCalledWith("chip")
  })

  it("retains source links through delayed hydration and closes a folder on in-place navigation", async () => {
    const { useWatchlistsStore } = await vi.importActual<typeof import("@/store/watchlists")>("@/store/watchlists")
    const store = useWatchlistsStore.getState
    store().resetStore()
    routeStateMocks.stateRef.current = { ...store() }
    renderAt("/watchlists?tab=items&source_id=12&item_smart=unread&item_status=ingested&item_q=chip")
    await waitFor(() => expect(store().itemsSelectedSourceId).toBe(12))
    store().setSelectedWatchlistId(42)
    expect(store()).toMatchObject({
      itemsSelectedSourceId: 12, itemsSmartFilter: "unread", itemsStatusFilter: "ingested", itemsSearchQuery: "chip"
    })
    store().setReaderContext({ kind: "folder", uid: "topic", returnTo: "all" })
    fireEvent.click(screen.getByText("Another source"))
    await waitFor(() => expect(store().itemsSelectedSourceId).toBe(22))
    expect(store()).toMatchObject({ readerContext: { kind: "source" }, itemsSearchQuery: "orbit" })
    store().setSelectedWatchlistId(81)
    expect(store()).toMatchObject({ itemsSelectedSourceId: null, itemsSearchQuery: "" })
  })

  it("applies run deep-link context and opens run detail when tab is runs", async () => {
    renderAt("/watchlists?tab=runs&job_id=44&run_id=55&run_status=failed")

    await waitFor(() => {
      expect(routeStateMocks.setActiveTab).toHaveBeenCalledWith("runs")
    })
    expect(routeStateMocks.setRunsJobFilter).toHaveBeenCalledWith(44)
    expect(routeStateMocks.setOutputsJobFilter).toHaveBeenCalledWith(44)
    expect(routeStateMocks.setOutputsRunFilter).toHaveBeenCalledWith(55)
    expect(routeStateMocks.setRunsStatusFilter).toHaveBeenCalledWith("failed")
    expect(routeStateMocks.openRunDetail).toHaveBeenCalledWith(55)
  })

  it("applies output deep-link context without forcing run drawer", async () => {
    renderAt("/watchlists?tab=outputs&job_id=8&run_id=13&output_id=377")

    await waitFor(() => {
      expect(routeStateMocks.setActiveTab).toHaveBeenCalledWith("outputs")
    })
    expect(routeStateMocks.setOutputsJobFilter).toHaveBeenCalledWith(8)
    expect(routeStateMocks.setOutputsRunFilter).toHaveBeenCalledWith(13)
    expect(routeStateMocks.openOutputPreview).toHaveBeenCalledWith(377)
    expect(routeStateMocks.openRunDetail).not.toHaveBeenCalled()
  })

  it("wraps the watchlists route in the shared route error boundary", () => {
    const { container } = renderAt("/watchlists")

    expect(container.querySelector('[data-route-boundary="watchlists"]')).toHaveAttribute(
      "data-route-label",
      "Watchlists"
    )
    expect(screen.getByTestId("option-layout")).toContainElement(
      screen.getByTestId("watchlists-playground")
    )
  })

  it("accepts user-facing tab aliases and camelCase deep-link params", async () => {
    renderAt(
      "/watchlists?tab=activity&sourceId=12&itemSmart=todayUnread&itemStatus=ingested&itemQuery=chips&jobId=44&runId=55&open_run=1"
    )

    await waitFor(() => {
      expect(routeStateMocks.setActiveTab).toHaveBeenCalledWith("runs")
    })
    expect(routeStateMocks.setItemsSelectedSourceId).toHaveBeenCalledWith(12)
    expect(routeStateMocks.setItemsSmartFilter).toHaveBeenCalledWith("todayUnread")
    expect(routeStateMocks.setItemsStatusFilter).toHaveBeenCalledWith("ingested")
    expect(routeStateMocks.setItemsSearchQuery).toHaveBeenCalledWith("chips")
    expect(routeStateMocks.setRunsJobFilter).toHaveBeenCalledWith(44)
    expect(routeStateMocks.setOutputsJobFilter).toHaveBeenCalledWith(44)
    expect(routeStateMocks.setOutputsRunFilter).toHaveBeenCalledWith(55)
    expect(routeStateMocks.openRunDetail).toHaveBeenCalledWith(55)
  })
  it("applies the Watchlist from the URL and accepts the tab names users see", async () => {
    renderAt("/watchlists?watchlist=7&tab=updates")

    await waitFor(() => {
      expect(routeStateMocks.setSelectedWatchlistId).toHaveBeenCalledWith(7)
      expect(routeStateMocks.setActiveTab).toHaveBeenCalledWith("items")
    })
  })
})

describe("option-watchlists keeps the URL in step with the page", () => {
  const renderLive = (entries: string[]) => {
    const location = { current: "" }
    const navigate: { current: ((delta: number) => void) | null } = { current: null }
    const Probe = () => {
      const current = useLocation()
      const go = useNavigate()
      location.current = `${current.pathname}${current.search}`
      navigate.current = (delta) => go(delta)
      return null
    }
    render(
      <MemoryRouter initialEntries={entries}>
        <Probe />
        <Routes>
          <Route path="/watchlists" element={<OptionWatchlists />} />
        </Routes>
      </MemoryRouter>
    )
    return { location, navigate }
  }

  beforeEach(() => {
    vi.clearAllMocks()
    const listeners = new Set<() => void>()
    const state = {
      ...createStoreState(),
      activeTab: "overview",
      selectedWatchlistId: null as number | null
    }
    const set = (patch: Record<string, unknown>) => {
      Object.assign(state, patch)
      listeners.forEach((listener) => listener())
    }
    routeStateMocks.setActiveTab.mockImplementation((activeTab: string) => set({ activeTab }))
    routeStateMocks.setSelectedWatchlistId.mockImplementation((id: number) => set({ selectedWatchlistId: id }))
    routeStateMocks.listeners = listeners
    routeStateMocks.stateRef.current = state
  })

  it("keeps All watchlists in the URL", async () => {
    renderAt("/watchlists?watchlist=4&tab=all")
    await waitFor(() => expect(routeStateMocks.setActiveTab).toHaveBeenCalledWith("all"))
    expect(routeStateMocks.setSelectedWatchlistId).toHaveBeenCalledWith(4)
  })

  it("writes the selected Watchlist and view, so reload and sharing keep the place", async () => {
    const { location } = renderLive(["/watchlists"])

    act(() => routeStateMocks.setSelectedWatchlistId(7))
    await waitFor(() => expect(location.current).toBe("/watchlists?watchlist=7"))
    act(() => routeStateMocks.setActiveTab("jobs"))
    await waitFor(() => expect(location.current).toBe("/watchlists?watchlist=7&tab=monitors"))
  })

  it("goes back to the previous view", async () => {
    const { location, navigate } = renderLive(["/watchlists?watchlist=7"])
    await waitFor(() => expect(routeStateMocks.stateRef.current.selectedWatchlistId).toBe(7))

    act(() => routeStateMocks.setActiveTab("sources"))
    await waitFor(() => expect(location.current).toBe("/watchlists?watchlist=7&tab=feeds"))
    act(() => navigate.current?.(-1))
    await waitFor(() => expect(routeStateMocks.stateRef.current.activeTab).toBe("overview"))
    expect(location.current).toBe("/watchlists?watchlist=7")
  })

  it("drops one-time link details once the user moves on", async () => {
    const { location } = renderLive(["/watchlists?watchlist=7&tab=activity&run_id=55"])
    await waitFor(() => expect(routeStateMocks.openRunDetail).toHaveBeenCalledWith(55))

    act(() => routeStateMocks.setActiveTab("outputs"))
    await waitFor(() => expect(location.current).toBe("/watchlists?watchlist=7&tab=reports"))
    expect(routeStateMocks.openRunDetail).toHaveBeenCalledTimes(1)
  })

  it("keeps link details when the page fills in the Watchlist", async () => {
    const { location } = renderLive(["/watchlists?tab=activity&run_id=55"])

    act(() => routeStateMocks.setSelectedWatchlistId(7))
    await waitFor(() => expect(location.current).toBe("/watchlists?tab=activity&run_id=55&watchlist=7"))
  })

  it.each([
    ["job_id=44", 44],
    ["run_id=55", 44],
    ["output_id=66", 44]
  ])("opens the Watchlist that owns a link with only %s", async (query, jobId) => {
    serviceMocks.getWatchlistRun.mockResolvedValue({ id: 55, job_id: 44 })
    serviceMocks.getWatchlistOutput.mockResolvedValue({ id: 66, job_id: 44 })
    serviceMocks.getWatchlistJob.mockResolvedValue({ id: 44, watchlist_id: 9 })
    renderLive([`/watchlists?tab=activity&${query}`])

    await waitFor(() => expect(routeStateMocks.setSelectedWatchlistId).toHaveBeenCalledWith(9))
    expect(serviceMocks.getWatchlistJob).toHaveBeenCalledWith(jobId)
  })

  it("does not look up the owner when the link names its Watchlist", async () => {
    renderLive(["/watchlists?watchlist=7&tab=activity&run_id=55"])
    await waitFor(() => expect(routeStateMocks.openRunDetail).toHaveBeenCalledWith(55))
    expect(serviceMocks.getWatchlistRun).not.toHaveBeenCalled()
  })

  it("does not rewrite a deep link while it is being applied", async () => {
    const { location } = renderLive(["/watchlists?watchlist=7&tab=activity&run_id=55"])

    await waitFor(() => expect(routeStateMocks.stateRef.current.activeTab).toBe("runs"))
    expect(location.current).toBe("/watchlists?watchlist=7&tab=activity&run_id=55")
  })

  it("drops stale watchlist param when switching to the All watchlists tab", async () => {
    const { location } = renderLive(["/watchlists?watchlist=7&tab=feeds"])
    await waitFor(() => expect(routeStateMocks.stateRef.current.selectedWatchlistId).toBe(7))

    act(() => routeStateMocks.setActiveTab("all"))
    await waitFor(() => expect(location.current).toBe("/watchlists?tab=all"))
  })
})
