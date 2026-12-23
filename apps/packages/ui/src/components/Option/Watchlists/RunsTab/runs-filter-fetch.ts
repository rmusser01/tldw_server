import type { WatchlistRun } from "@/types/watchlists"
import { normalizeWatchlistRunStatus } from "../shared/runStatus"

export interface JobRunsPageResponse {
  items?: WatchlistRun[]
  total?: number
  has_more?: boolean
}

export type JobRunsPageFetcher = (
  jobId: number,
  params: { page: number; size: number; status?: string }
) => Promise<JobRunsPageResponse>

export interface FetchFilteredJobRunsParams {
  jobId: number
  statusFilter: string
  currentPage: number
  pageSize: number
  fetchPage: JobRunsPageFetcher
}

export interface FetchFilteredJobRunsResult {
  filteredItems: WatchlistRun[]
  total: number
  hasMoreInSource: boolean
  exactTotal: boolean
  truncated: boolean
}

export const parseRunStatusFilterSet = (statusFilter: string): Set<string> =>
  new Set(
    String(statusFilter || "")
      .split(",")
      .map((token) => normalizeWatchlistRunStatus(token))
      .filter(Boolean)
  )

export const matchesRunStatusFilter = (
  runStatus: unknown,
  statusFilter: string | null | undefined
): boolean => {
  if (!statusFilter) return true
  const allowed = parseRunStatusFilterSet(statusFilter)
  if (allowed.size === 0) return true
  return allowed.has(normalizeWatchlistRunStatus(runStatus))
}

/**
 * Delegates run status filtering directly to server-side `GET /jobs/{id}/runs?status=...`
 * in a single paginated request instead of scanning up to 25 pages client-side.
 */
export const fetchFilteredJobRuns = async ({
  jobId,
  statusFilter,
  currentPage,
  pageSize,
  fetchPage
}: FetchFilteredJobRunsParams): Promise<FetchFilteredJobRunsResult> => {
  const page = Math.max(1, currentPage)
  const size = Math.max(1, pageSize)
  const response = await fetchPage(jobId, {
    page,
    size,
    status: statusFilter || undefined
  })
  const items = Array.isArray(response.items) ? response.items : []
  const total = typeof response.total === "number" ? response.total : items.length
  const hasMoreInSource = response.has_more === true || page * size < total
  return {
    filteredItems: items,
    total,
    hasMoreInSource,
    exactTotal: true,
    truncated: false
  }
}
