import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  bgRequest: vi.fn(),
  bgUpload: vi.fn()
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args),
  bgUpload: (...args: unknown[]) => mocks.bgUpload(...args)
}))

import {
  batchDeleteScrapedItems,
  checkWatchlistSourcesNow,
  deleteScrapedItem,
  restoreScrapedItems
} from "../watchlists"

describe("watchlist item delete, restore, and watchlist-wide check-now service contract", () => {
  beforeEach(() => {
    vi.resetAllMocks()
    mocks.bgRequest.mockResolvedValue({})
  })

  it("sends DELETE to /api/v1/watchlists/items/{item_id} and returns the reversible delete response", async () => {
    const response = {
      success: true,
      item_id: 91,
      deleted_ids: [91],
      deleted_count: 1,
      restore_window_seconds: 30,
      restore_expires_at: "2026-12-28T22:35:00Z"
    }
    mocks.bgRequest.mockResolvedValueOnce(response)

    const result = await deleteScrapedItem(91)

    expect(result).toEqual(response)
    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/v1/watchlists/items/91",
      method: "DELETE"
    })
  })

  it("posts explicit item_ids batch delete requests to /api/v1/watchlists/items/batch-delete", async () => {
    const response = {
      dry_run: false,
      matched: 2,
      deletable: 2,
      deleted_count: 2,
      skipped_queued_count: 0,
      deleted_ids: [11, 12],
      capped: false,
      limit: 5000,
      restore_window_seconds: 30,
      restore_expires_at: "2026-12-28T22:35:00Z"
    }
    mocks.bgRequest.mockResolvedValueOnce(response)

    const payload = {
      watchlist_id: 42,
      item_ids: [11, 12],
      exclude_queued: true,
      dry_run: false
    }
    const result = await batchDeleteScrapedItems(payload)

    expect(result).toEqual(response)
    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/v1/watchlists/items/batch-delete",
      method: "POST",
      body: payload
    })
  })

  it("posts scoped batch delete dry-run requests with older_than_days and include_noise", async () => {
    const response = {
      dry_run: true,
      matched: 15,
      deletable: 12,
      deleted_count: 0,
      skipped_queued_count: 3,
      deleted_ids: [],
      capped: false,
      limit: 5000,
      restore_window_seconds: null,
      restore_expires_at: null
    }
    mocks.bgRequest.mockResolvedValueOnce(response)

    const payload = {
      watchlist_id: 42,
      scope: {
        status: "ingested",
        reviewed: true,
        older_than_days: 30,
        include_noise: true
      },
      exclude_queued: true,
      dry_run: true,
      limit: 5000
    }
    const result = await batchDeleteScrapedItems(payload)

    expect(result).toEqual(response)
    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/v1/watchlists/items/batch-delete",
      method: "POST",
      body: payload
    })
  })

  it("posts item_ids to /api/v1/watchlists/items/restore", async () => {
    const response = {
      restored_count: 2,
      restored_ids: [11, 12],
      expired_ids: [13]
    }
    mocks.bgRequest.mockResolvedValueOnce(response)

    const result = await restoreScrapedItems([11, 12, 13])

    expect(result).toEqual(response)
    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/v1/watchlists/items/restore",
      method: "POST",
      body: { item_ids: [11, 12, 13] }
    })
  })

  it("chunks restoreScrapedItems requests exceeding 5000 IDs and merges results", async () => {
    const ids = Array.from({ length: 5002 }, (_, index) => index + 1)
    mocks.bgRequest
      .mockResolvedValueOnce({
        restored_count: 4999,
        restored_ids: ids.slice(0, 4999),
        expired_ids: [5000]
      })
      .mockResolvedValueOnce({
        restored_count: 2,
        restored_ids: [5001, 5002],
        expired_ids: []
      })

    const result = await restoreScrapedItems(ids)

    expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
    expect(mocks.bgRequest).toHaveBeenNthCalledWith(1, {
      path: "/api/v1/watchlists/items/restore",
      method: "POST",
      body: { item_ids: ids.slice(0, 5000) }
    })
    expect(mocks.bgRequest).toHaveBeenNthCalledWith(2, {
      path: "/api/v1/watchlists/items/restore",
      method: "POST",
      body: { item_ids: [5001, 5002] }
    })
    expect(result).toEqual({
      restored_count: 5001,
      restored_ids: [...ids.slice(0, 4999), 5001, 5002],
      expired_ids: [5000]
    })
  })

  it("sends watchlist-wide check-now without source_ids when all_watchlist_sources and watchlist_id are set", async () => {
    const response = {
      items: [],
      total: 3,
      success: 3,
      failed: 0,
      ingested: 7,
      truncated: true
    }
    mocks.bgRequest.mockResolvedValueOnce(response)

    const result = await checkWatchlistSourcesNow([1, 2], {
      watchlist_id: 42,
      all_watchlist_sources: true
    })

    expect(result).toEqual(response)
    expect(mocks.bgRequest).toHaveBeenCalledWith({
      path: "/api/v1/watchlists/sources/check-now",
      method: "POST",
      timeoutMs: 600000,
      body: {
        watchlist_id: 42,
        all_watchlist_sources: true
      }
    })
  })

  it("keeps explicit source_ids when all_watchlist_sources is false or watchlist_id is missing", async () => {
    await checkWatchlistSourcesNow([7, 8], { watchlist_id: 42 })
    expect(mocks.bgRequest).toHaveBeenLastCalledWith({
      path: "/api/v1/watchlists/sources/check-now",
      method: "POST",
      timeoutMs: 600000,
      body: {
        source_ids: [7, 8],
        watchlist_id: 42
      }
    })

    await checkWatchlistSourcesNow([7], { all_watchlist_sources: true })
    expect(mocks.bgRequest).toHaveBeenLastCalledWith({
      path: "/api/v1/watchlists/sources/check-now",
      method: "POST",
      timeoutMs: 600000,
      body: {
        source_ids: [7]
      }
    })
  })
})
