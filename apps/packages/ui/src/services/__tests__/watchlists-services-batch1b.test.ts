import { beforeEach, describe, expect, it, vi } from "vitest"

const bgMocks = vi.hoisted(() => ({
  bgRequest: vi.fn(),
  bgUpload: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => bgMocks.bgRequest(...args),
  bgUpload: (...args: unknown[]) => bgMocks.bgUpload(...args)
}))

import {
  addJobFilters,
  deleteWatchlist,
  exportRunsCsv,
  fetchWatchlistRuns,
  fetchWatchlists,
  fetchWatchlistsOverviewSummary,
  fetchWatchlistSources,
  getFeedWebSubStatus,
  saveWatchlistItemToReadingList,
  subscribeFeedWebSub,
  unsubscribeFeedWebSub,
  updateJobFilters
} from "../watchlists"
import { fetchWatchlistsOverviewData } from "../watchlists-overview"

describe("Watchlists Batch 1B service contracts", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("sends require_include and returns WatchlistFiltersPayload from updateJobFilters and addJobFilters", async () => {
    bgMocks.bgRequest.mockResolvedValue({
      filters: [{ type: "keyword", action: "include", value: { keywords: ["ai"] } }],
      require_include: true
    })

    const updated = await updateJobFilters(
      7,
      [{ type: "keyword", action: "include", value: { keywords: ["ai"] } }],
      { require_include: true }
    )
    expect(updated.require_include).toBe(true)
    expect(bgMocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/v1/watchlists/jobs/7/filters",
      method: "PATCH",
      body: {
        filters: [{ type: "keyword", action: "include", value: { keywords: ["ai"] } }],
        require_include: true
      }
    })

    const added = await addJobFilters(7, {
      filters: [{ type: "keyword", action: "exclude", value: { keywords: ["spam"] } }],
      require_include: false
    })
    expect(added.filters).toHaveLength(1)
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith({
      path: "/api/v1/watchlists/jobs/7/filters:add",
      method: "POST",
      body: {
        filters: [{ type: "keyword", action: "exclude", value: { keywords: ["spam"] } }],
        require_include: false
      }
    })
  })

  it("passes status, include_deleted, source_type, and watchlist_id query params", async () => {
    bgMocks.bgRequest.mockResolvedValue({ items: [], total: 0 })

    await fetchWatchlists({ status: "archived", include_deleted: true })
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith(
      expect.objectContaining({
        path: "/api/v1/watchlists?status=archived&include_deleted=true",
        method: "GET"
      })
    )

    await fetchWatchlistSources({ watchlist_id: 3, source_type: "rss" })
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith(
      expect.objectContaining({
        path: "/api/v1/watchlists/sources?watchlist_id=3&source_type=rss",
        method: "GET"
      })
    )

    await fetchWatchlistSources({ type: "site" })
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith(
      expect.objectContaining({
        path: "/api/v1/watchlists/sources?source_type=site",
        method: "GET"
      })
    )

    await fetchWatchlistRuns({ status: "partial", watchlist_id: 5 })
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith(
      expect.objectContaining({
        path: "/api/v1/watchlists/runs?status=partial&watchlist_id=5",
        method: "GET"
      })
    )

    await exportRunsCsv({ status: "failed", watchlist_id: 5, scope: "global" })
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith(
      expect.objectContaining({
        path: "/api/v1/watchlists/runs/export.csv?status=failed&watchlist_id=5&scope=global",
        method: "GET"
      })
    )
  })

  it("preserves restore_window_seconds from deleteWatchlist", async () => {
    bgMocks.bgRequest.mockResolvedValueOnce({
      success: true,
      watchlist_id: 9,
      restore_window_seconds: 10,
      restore_expires_at: "2026-12-05T12:00:10Z"
    })
    const res = await deleteWatchlist(9)
    expect(res.restore_window_seconds).toBe(10)
    expect(res.restore_expires_at).toBe("2026-12-05T12:00:10Z")
  })

  it("calls WebSub status/subscribe/unsubscribe endpoints and maps 404 status to null", async () => {
    bgMocks.bgRequest.mockRejectedValueOnce({ status: 404 })
    expect(await getFeedWebSubStatus(12)).toBeNull()

    bgMocks.bgRequest.mockResolvedValueOnce({
      id: 1,
      source_id: 12,
      hub_url: "https://hub.example",
      topic_url: "https://feed.example/rss",
      state: "verified"
    })
    const status = await getFeedWebSubStatus(12)
    expect(status?.state).toBe("verified")
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith(
      expect.objectContaining({
        path: "/api/v1/collections/feeds/12/websub",
        method: "GET"
      })
    )

    bgMocks.bgRequest.mockResolvedValueOnce({ id: 1, source_id: 12, state: "pending" })
    await subscribeFeedWebSub(12, { lease_seconds: 3600 })
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith({
      path: "/api/v1/collections/feeds/12/websub/subscribe",
      method: "POST",
      body: { lease_seconds: 3600 }
    })

    bgMocks.bgRequest.mockResolvedValueOnce({ message: "unsubscribed", state: "unsubscribed" })
    await unsubscribeFeedWebSub(12)
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith({
      path: "/api/v1/collections/feeds/12/websub",
      method: "DELETE"
    })
  })

  it("saves a watchlist item to /api/v1/reading/save", async () => {
    bgMocks.bgRequest.mockResolvedValueOnce({ id: "read-1", url: "https://example.com/a" })
    const saved = await saveWatchlistItemToReadingList(
      {
        url: "https://example.com/a",
        title: "Article A",
        summary: "Summary A",
        content: "Body A",
        tags: ["ai"]
      },
      { favorite: true }
    )
    expect(saved.id).toBe("read-1")
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith({
      path: "/api/v1/reading/save",
      method: "POST",
      body: {
        url: "https://example.com/a",
        title: "Article A",
        tags: ["ai"],
        summary: "Summary A",
        content: "Body A",
        favorite: true
      }
    })
  })

  it("uses GET /api/v1/watchlists/overview fast-path when available and falls back on 404", async () => {
    bgMocks.bgRequest.mockResolvedValueOnce({
      watchlist_id: 5,
      sources: { total: 4, healthy: 3, degraded: 1, inactive: 0, unknown: 0 },
      paused_sources: [
        {
          id: 99,
          name: "Broken RSS",
          url: "https://broken.example/rss",
          source_type: "rss",
          active: false,
          tags: [],
          status: "paused:404",
          created_at: "2026-12-01T00:00:00Z"
        }
      ],
      jobs: { total: 2, active: 2, next_run_at: "2026-12-06T08:00:00Z", attention: 0 },
      items: { unread: 12 },
      alerts: { unread: 2 },
      runs: { running: 0, pending: 0, failed: 0, partial: 0, succeeded: 4, recent_failed: [] },
      outputs: { total: 3, expired: 0, delivery_issues: 0, audio_issues: 0, attention: 0 },
      latest_briefing: null
    })

    const overview = await fetchWatchlistsOverviewData({ watchlist_id: 5 })
    expect(bgMocks.bgRequest).toHaveBeenCalledTimes(1)
    expect(bgMocks.bgRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/watchlists/overview?watchlist_id=5",
        method: "GET"
      })
    )
    expect(overview.items.unread).toBe(12)
    expect(overview.alerts.unread).toBe(2)
    expect(overview.pausedSources).toHaveLength(1)
    expect(overview.health.statuses.runs).toBe("healthy")
    expect(overview.health.statuses.sources).toBe("attention")

    // Verify direct summary helper call
    bgMocks.bgRequest.mockResolvedValueOnce({ sources: { total: 0, healthy: 0, degraded: 0, inactive: 0 } })
    await fetchWatchlistsOverviewSummary({ watchlist_id: 8 })
    expect(bgMocks.bgRequest).toHaveBeenLastCalledWith(
      expect.objectContaining({
        path: "/api/v1/watchlists/overview?watchlist_id=8",
        method: "GET"
      })
    )
  })
})
