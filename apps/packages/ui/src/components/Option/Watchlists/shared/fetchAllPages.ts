import type { PaginatedResponse } from "@/types/watchlists"

export const WATCHLISTS_FULL_FETCH_PAGE_SIZE = 200
export const WATCHLISTS_FULL_FETCH_MAX_PAGES = 25

export interface FetchAllWatchlistPagesOptions {
  pageSize?: number
  maxPages?: number
  signal?: AbortSignal
}

/**
 * Fetch all pages of a paginated Watchlists endpoint (bounded by maxPages)
 * so client-only filters operate over the full matching dataset rather than
 * only the currently visible server page.
 */
export const fetchAllWatchlistPages = async <T>(
  fetchPage: (
    params: { page: number; size: number },
    signal?: AbortSignal
  ) => Promise<PaginatedResponse<T>>,
  options: FetchAllWatchlistPagesOptions = {}
): Promise<PaginatedResponse<T>> => {
  const pageSize = Math.max(1, options.pageSize ?? WATCHLISTS_FULL_FETCH_PAGE_SIZE)
  const maxPages = Math.max(1, options.maxPages ?? WATCHLISTS_FULL_FETCH_MAX_PAGES)
  const items: T[] = []
  let total = 0
  let page = 1
  let hasMore = false

  while (page <= maxPages) {
    if (options.signal?.aborted) {
      break
    }

    const response = await fetchPage({ page, size: pageSize }, options.signal)
    const pageItems = Array.isArray(response?.items) ? response.items : []
    if (page === 1) {
      total =
        typeof response?.total === "number" && Number.isFinite(response.total)
          ? response.total
          : pageItems.length
    }
    items.push(...pageItems)

    const reachedTotal = total > 0 && items.length >= total
    const hasMoreByFlag = response?.has_more === true
    const hasMoreBySize = pageItems.length >= pageSize
    const hasMoreByTotal = total > 0 && items.length < total
    const shouldContinue =
      pageItems.length > 0 &&
      !reachedTotal &&
      (hasMoreByFlag || hasMoreBySize || hasMoreByTotal)

    if (!shouldContinue) {
      hasMore = false
      break
    }

    if (page === maxPages) {
      hasMore = true
      break
    }

    page += 1
  }

  return {
    items,
    total: total > 0 ? Math.max(total, items.length) : items.length,
    page: 1,
    size: items.length,
    has_more: hasMore
  }
}
