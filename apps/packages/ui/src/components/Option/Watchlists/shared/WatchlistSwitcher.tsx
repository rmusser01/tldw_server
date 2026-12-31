import React, { useEffect, useRef } from "react"
import { Select } from "antd"
import { useTranslation } from "react-i18next"
import { Badge } from "@/components/ui/primitives/Badge"
import type { WatchlistContainer, WatchlistSummary } from "@/types/watchlists"

export type WatchlistChoice = number | "all"

const OPEN_REFETCH_STALE_MS = 30_000
const SEARCH_DEBOUNCE_MS = 250

interface WatchlistSwitcherProps {
  watchlists: WatchlistContainer[]
  hasOtherPages?: boolean
  totalWatchlists?: number
  value: WatchlistChoice | null
  onSelect: (choice: WatchlistChoice) => void
  /** Called when the list opens and data is stale, so its counts can be refreshed. */
  onOpen: () => void
  /** Optional server-backed debounced search callback when catalog spans multiple pages. */
  onSearch?: (query: string) => void
  staleMs?: number
}

type Counts = { unread: number; problems: number }

export const countProblems = (summary: WatchlistSummary): number =>
  summary.feed_problems + summary.failing_monitors

const toCounts = (summary: WatchlistSummary | null | undefined): Counts | null =>
  summary ? { unread: summary.unread, problems: countProblems(summary) } : null

export const WatchlistSwitcher: React.FC<WatchlistSwitcherProps> = ({
  watchlists,
  hasOtherPages = false,
  totalWatchlists,
  value,
  onSelect,
  onOpen,
  onSearch,
  staleMs = OPEN_REFETCH_STALE_MS
}) => {
  const { t } = useTranslation(["watchlists"])
  const lastOpenedAtRef = useRef<number | null>(null)
  const searchTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    return () => {
      if (searchTimerRef.current) {
        clearTimeout(searchTimerRef.current)
      }
    }
  }, [])

  const handleSearch = (query: string) => {
    if (!onSearch) return
    if (searchTimerRef.current) {
      clearTimeout(searchTimerRef.current)
    }
    searchTimerRef.current = setTimeout(() => {
      onSearch(query)
    }, SEARCH_DEBOUNCE_MS)
  }

  const isTruncated =
    hasOtherPages ||
    (typeof totalWatchlists === "number" && totalWatchlists > watchlists.length)
  const displayTotal =
    typeof totalWatchlists === "number" && totalWatchlists > watchlists.length
      ? totalWatchlists
      : null

  const known = watchlists.map((watchlist) => toCounts(watchlist.summary)).filter((counts) => counts !== null)
  const total = known.reduce<Counts>(
    (sum, counts) => ({ unread: sum.unread + counts.unread, problems: sum.problems + counts.problems }),
    { unread: 0, problems: 0 }
  )
  const options = [
    ...(hasOtherPages || watchlists.length > 1
      ? [{
          value: "all" as WatchlistChoice,
          label: t("watchlists:containers.all", "All watchlists"),
          counts: !hasOtherPages && known.length > 0 ? total : null
        }]
      : []),
    ...watchlists.map((watchlist) => ({
      value: watchlist.id as WatchlistChoice,
      label: watchlist.name,
      counts: toCounts(watchlist.summary)
    }))
  ]

  const handleOpenChange = (open: boolean) => {
    if (!open) return
    const now = Date.now()
    if (lastOpenedAtRef.current == null || now - lastOpenedAtRef.current >= staleMs) {
      lastOpenedAtRef.current = now
      onOpen()
    }
  }

  return (
    <Select<WatchlistChoice, (typeof options)[number]>
      aria-label={t("watchlists:containers.selectorLabel", "Watchlist")}
      className="min-w-64 max-w-full sm:w-80"
      showSearch
      optionFilterProp="label"
      value={value ?? undefined}
      onChange={(choice) => onSelect(choice)}
      onOpenChange={handleOpenChange}
      onSearch={onSearch ? handleSearch : undefined}
      options={options}
      popupRender={(menu) => (
        <>
          {menu}
          {isTruncated && (
            <div
              className="border-t border-border px-3 py-1.5 text-xs text-text-muted"
              data-testid="watchlists-switcher-truncation-notice"
            >
              {displayTotal != null
                ? t(
                    "watchlists:containers.showingOfTotal",
                    "Showing {{shown}} of {{total}} watchlists — type to filter or switch pages.",
                    { shown: watchlists.length, total: displayTotal }
                  )
                : t(
                    "watchlists:containers.morePagesHint",
                    "Showing {{shown}} watchlists on this page — use page controls to browse more.",
                    { shown: watchlists.length }
                  )}
            </div>
          )}
        </>
      )}
      optionRender={({ data }) => (
        <span className="flex items-center gap-2">
          <span data-watchlist-name className="min-w-0 flex-1 truncate">{data.label}</span>
          {data.counts && data.counts.problems > 0 && (
            <Badge variant="warning">
              {t("watchlists:containers.problems", "{{count}} problems", { count: data.counts.problems })}
            </Badge>
          )}
          {data.counts && data.counts.unread > 0 && (
            <span className="shrink-0 text-xs text-text-muted">
              {t("watchlists:containers.unread", "{{count}} unread", { count: data.counts.unread })}
            </span>
          )}
        </span>
      )}
      data-testid="watchlists-container-selector"
    />
  )
}
