import { describe, expect, it, vi } from "vitest"
import { fetchFilteredJobRuns } from "../runs-filter-fetch"
import type { WatchlistRun } from "@/types/watchlists"

const buildRun = (id: number, status: WatchlistRun["status"]): WatchlistRun => ({
  id,
  job_id: 9,
  status,
  started_at: "2026-02-24T08:00:00Z",
  finished_at: null,
  stats: {},
  error_msg: null,
  log_path: null
})

describe("runs-filter-fetch", () => {
  it("delegates status filtering directly to server pagination in a single request", async () => {
    const fetchPage = vi.fn().mockResolvedValue({
      items: Array.from({ length: 20 }, (_unused, index) => buildRun(1001 + index, "failed")),
      total: 42,
      has_more: true
    })

    const result = await fetchFilteredJobRuns({
      jobId: 9,
      statusFilter: "failed",
      currentPage: 1,
      pageSize: 20,
      fetchPage
    })

    expect(fetchPage).toHaveBeenCalledTimes(1)
    expect(fetchPage).toHaveBeenCalledWith(9, { page: 1, size: 20, status: "failed" })
    expect(result.filteredItems).toHaveLength(20)
    expect(result.total).toBe(42)
    expect(result.hasMoreInSource).toBe(true)
    expect(result.exactTotal).toBe(true)
    expect(result.truncated).toBe(false)
  })

  it("returns exact totals when the final server page is reached", async () => {
    const fetchPage = vi.fn().mockResolvedValue({
      items: Array.from({ length: 12 }, (_unused, index) => buildRun(index + 1, "failed")),
      total: 12,
      has_more: false
    })

    const result = await fetchFilteredJobRuns({
      jobId: 9,
      statusFilter: "failed",
      currentPage: 1,
      pageSize: 20,
      fetchPage
    })

    expect(fetchPage).toHaveBeenCalledTimes(1)
    expect(result.filteredItems).toHaveLength(12)
    expect(result.total).toBe(12)
    expect(result.hasMoreInSource).toBe(false)
    expect(result.exactTotal).toBe(true)
    expect(result.truncated).toBe(false)
  })
})
