import { useEffect, useState } from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import { useRefreshWatchlistsQuery, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import type { PaginatedResponse } from "@/types/watchlists"

export const FIRST_CATALOG_PAGE = { page: 1, size: 100 }

export function useWatchlistsCatalog<T>(
  resource: string,
  watchlistId: number | string | null,
  read: (params: typeof FIRST_CATALOG_PAGE, signal: AbortSignal) => Promise<PaginatedResponse<T>>,
  enabled = true,
  firstPageParams = FIRST_CATALOG_PAGE
) {
  const [cursor, setCursor] = useState({ watchlistId, page: 1 })
  const scope = watchlistId == null ? {} : { watchlist_id: watchlistId }
  const first = useWatchlistsQuery(resource, { ...scope, ...firstPageParams },
    ({ signal }) => read(firstPageParams, signal), { enabled })
  const page = cursor.watchlistId === watchlistId ? cursor.page : 1
  const params = { ...firstPageParams, page }
  const later = useWatchlistsQuery(resource, { ...scope, ...params },
    ({ signal }) => read(params, signal), { enabled: enabled && page > 1 })
  const query = page === 1 ? first : later
  const total = query.data?.total ?? first.data?.total ?? 0
  const pages = Math.max(query.data ? 1 : page, Math.ceil(total / firstPageParams.size))
  const refreshPage = useRefreshWatchlistsQuery()
  useEffect(() => {
    if (page <= pages) return
    const owner = watchlistId == null ? {} : { watchlist_id: watchlistId }
    void refreshPage(resource, { ...owner, ...firstPageParams, page: pages })
    setCursor({ watchlistId, page: pages })
  }, [firstPageParams, page, pages, refreshPage, resource, watchlistId])

  return { first, query, pagination: { page, pages, setPage: (page: number) => setCursor({ watchlistId, page }) } }
}

interface CatalogPaginationProps {
  label: string
  page: number
  pages: number
  setPage: (page: number) => void
}

export function WatchlistsCatalogPagination({ label, page, pages, setPage }: CatalogPaginationProps) {
  const { t } = useTranslation(["watchlists", "common"])
  if (pages <= 1) return null
  return (
    <nav aria-label={label} className="flex flex-wrap items-center gap-2">
      <Button size="small" disabled={page <= 1} onClick={() => setPage(page - 1)}>
        {t("common:previous", "Previous")}
      </Button>
      <span className="text-sm text-text-muted" aria-live="polite">
        {t("watchlists:catalog.pageOf", "Page {{page}} of {{pages}}", { page, pages })}
      </span>
      <Button size="small" disabled={page >= pages} onClick={() => setPage(page + 1)}>
        {t("common:next", "Next")}
      </Button>
    </nav>
  )
}
