import { describe, expect, it, vi } from "vitest"
import { fetchAllWatchlistPages } from "../fetchAllPages"

describe("fetchAllWatchlistPages", () => {
  it("fetches every page until total is reached", async () => {
    const fetchPage = vi.fn(async ({ page }: { page: number; size: number }) => {
      if (page === 1) {
        return { items: [{ id: 1 }, { id: 2 }], total: 5, page: 1, size: 2, has_more: true }
      }
      if (page === 2) {
        return { items: [{ id: 3 }, { id: 4 }], total: 5, page: 2, size: 2, has_more: true }
      }
      return { items: [{ id: 5 }], total: 5, page: 3, size: 2, has_more: false }
    })

    const result = await fetchAllWatchlistPages(fetchPage, { pageSize: 2 })
    expect(fetchPage).toHaveBeenCalledTimes(3)
    expect(result.items.map((item) => item.id)).toEqual([1, 2, 3, 4, 5])
    expect(result.total).toBe(5)
    expect(result.has_more).toBe(false)
  })

  it("stops safely on empty pages and enforces maxPages cap", async () => {
    const emptyFollowup = vi.fn(async ({ page }: { page: number; size: number }) =>
      page === 1
        ? { items: [{ id: 1 }], total: 10, page: 1, size: 2, has_more: true }
        : { items: [], total: 10, page, size: 2, has_more: false }
    )
    const emptyResult = await fetchAllWatchlistPages(emptyFollowup, { pageSize: 2 })
    expect(emptyFollowup).toHaveBeenCalledTimes(2)
    expect(emptyResult.items).toEqual([{ id: 1 }])

    const cappedFetch = vi.fn(async ({ page }: { page: number; size: number }) => ({
      items: [{ id: page }],
      total: 100,
      page,
      size: 1,
      has_more: true
    }))
    const cappedResult = await fetchAllWatchlistPages(cappedFetch, { pageSize: 1, maxPages: 3 })
    expect(cappedFetch).toHaveBeenCalledTimes(3)
    expect(cappedResult.items).toEqual([{ id: 1 }, { id: 2 }, { id: 3 }])
    expect(cappedResult.has_more).toBe(true)
  })
})
