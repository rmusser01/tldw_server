import React, { useMemo, useState } from "react"
import { Button, Input, Spin } from "antd"
import { Plus, Search } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Badge, type BadgeVariant } from "@/components/ui/primitives/Badge"
import type { WatchlistContainer, WatchlistDomain, WatchlistPriority, WatchlistTab } from "@/types/watchlists"
import { describeNextRun } from "./next-run"
import { countProblems } from "./WatchlistSwitcher"

export type AllWatchlistsFilter = "all" | "attention" | "active" | "paused" | "archived"

interface AllWatchlistsProps {
  watchlists: WatchlistContainer[]
  archivedWatchlists?: WatchlistContainer[]
  archivedLoading?: boolean
  onOpen: (watchlistId: number, tab: WatchlistTab) => void
  onFilterChange?: (filter: AllWatchlistsFilter) => void
  onCreateWatchlist?: () => void
}

const DOMAIN_LABELS: Record<WatchlistDomain, string> = {
  cti_osint: "CTI / OSINT",
  news: "News",
  sports: "Sports",
  culture: "Culture",
  creator: "Creator",
  general: "General"
}

const PRIORITY_LABELS: Record<WatchlistPriority, string> = {
  low: "Low",
  medium: "Medium",
  high: "High",
  critical: "Critical"
}

/** Every Watchlist at a glance, those that need the user first. */
export const AllWatchlists: React.FC<AllWatchlistsProps> = ({
  watchlists,
  archivedWatchlists,
  archivedLoading = false,
  onOpen,
  onFilterChange,
  onCreateWatchlist
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [search, setSearch] = useState("")
  const [filter, setFilter] = useState<AllWatchlistsFilter>("all")

  const problems = (watchlist: WatchlistContainer) => (watchlist.summary ? countProblems(watchlist.summary) : 0)

  const handleFilterChange = (next: AllWatchlistsFilter) => {
    setFilter(next)
    onFilterChange?.(next)
  }

  const activeSourceList = useMemo(() => {
    if (filter === "archived") {
      return archivedWatchlists ?? watchlists.filter((w) => w.status === "archived")
    }
    return watchlists
  }, [archivedWatchlists, filter, watchlists])

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase()
    const base = activeSourceList.filter((watchlist) => {
      if (filter === "attention" && problems(watchlist) === 0) return false
      if (filter === "active" && watchlist.status !== "active") return false
      if (filter === "paused" && watchlist.status !== "paused") return false
      if (filter === "archived" && watchlist.status !== "archived") return false
      if (!query) return true
      const haystack = [
        watchlist.name,
        watchlist.objective ?? "",
        watchlist.description ?? "",
        DOMAIN_LABELS[watchlist.domain] || watchlist.domain,
        ...(Array.isArray(watchlist.tags) ? watchlist.tags : [])
      ]
        .join(" ")
        .toLowerCase()
      return haystack.includes(query)
    })

    return [...base].sort(
      (left, right) =>
        problems(right) - problems(left) ||
        (right.summary?.unread ?? 0) - (left.summary?.unread ?? 0) ||
        left.name.localeCompare(right.name)
    )
  }, [activeSourceList, filter, search])

  const filterPills: Array<{ key: AllWatchlistsFilter; label: string }> = [
    { key: "all", label: t("common:all", "All") },
    { key: "attention", label: t("watchlists:overview.attention.heading", "Needs attention") },
    { key: "active", label: t("common:active", "Active") },
    { key: "paused", label: t("common:paused", "Paused") },
    { key: "archived", label: t("common:archived", "Archived") }
  ]

  return (
    <div className="space-y-4" data-testid="watchlists-all">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
          <Input
            prefix={<Search className="h-4 w-4 text-text-muted" aria-hidden />}
            placeholder={t("common:search", "Search watchlists...")}
            aria-label={t("common:search", "Search watchlists")}
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            allowClear
            className="min-w-48 max-w-xs"
            data-testid="watchlists-all-search"
          />
          <div className="flex flex-wrap gap-1.5" role="group" aria-label={t("common:filter", "Filter watchlists")}>
            {filterPills.map((pill) => {
              const selected = filter === pill.key
              return (
                <button
                  key={pill.key}
                  type="button"
                  aria-pressed={selected}
                  data-testid={`watchlists-all-filter-${pill.key}`}
                  onClick={() => handleFilterChange(pill.key)}
                  className={`min-h-9 rounded-full border px-3 py-1 text-xs font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                    selected
                      ? "border-primary bg-primary/15 text-text"
                      : "border-border bg-surface text-text-muted hover:bg-surface-hover hover:text-text"
                  }`}
                >
                  {pill.label}
                </button>
              )
            })}
          </div>
        </div>
        {onCreateWatchlist && (
          <Button
            type="primary"
            className="min-h-11"
            icon={<Plus className="h-4 w-4" aria-hidden />}
            onClick={onCreateWatchlist}
            data-testid="watchlists-all-create"
          >
            {t("watchlists:containers.create", "Create Watchlist")}
          </Button>
        )}
      </div>

      {filter === "archived" && archivedLoading ? (
        <div className="flex items-center justify-center py-8" data-testid="watchlists-all-archived-loading">
          <Spin />
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded-lg border border-dashed border-border bg-surface p-6 text-center text-sm text-text-muted" data-testid="watchlists-all-empty">
          {t("watchlists:commandPalette.noResults", "No matching watchlists")}
        </div>
      ) : (
        <ul className="m-0 grid list-none gap-3 p-0 sm:grid-cols-2 xl:grid-cols-3" data-testid="watchlists-all-list">
          {filtered.map((watchlist) => {
            const { summary } = watchlist
            const narrative = watchlist.objective || watchlist.description
            const links: Array<{ tab: WatchlistTab; label: string; variant: BadgeVariant }> = []
            if (summary?.failing_monitors) {
              links.push({
                tab: "runs",
                label: t("watchlists:containers.failingMonitors", "Failing monitors: {{count}}", { count: summary.failing_monitors }),
                variant: "danger"
              })
            }
            if (summary?.feed_problems) {
              links.push({
                tab: "sources",
                label: t("watchlists:containers.feedProblems", "Feeds with problems: {{count}}", { count: summary.feed_problems }),
                variant: "warning"
              })
            }
            if (summary?.unread) {
              links.push({
                tab: "items",
                label: t("watchlists:containers.unread", "{{count}} unread", { count: summary.unread }),
                variant: "secondary"
              })
            }
            return (
              <li key={watchlist.id} className="flex flex-col justify-between gap-2.5 rounded-lg border border-border bg-surface p-4">
                <div className="space-y-1.5">
                  <div className="flex items-start justify-between gap-2">
                    <h2 className="m-0 text-base font-semibold">
                      <button
                        type="button"
                        className="min-h-11 text-start text-text hover:text-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                        onClick={() => onOpen(watchlist.id, "overview")}
                      >
                        {watchlist.name}
                      </button>
                    </h2>
                    <div className="flex shrink-0 flex-wrap items-center gap-1 pt-2">
                      {watchlist.domain !== "general" && (
                        <Badge variant="info">{DOMAIN_LABELS[watchlist.domain] || watchlist.domain}</Badge>
                      )}
                      {watchlist.priority !== "medium" && (
                        <Badge variant={watchlist.priority === "critical" ? "danger" : watchlist.priority === "high" ? "warning" : "secondary"}>
                          {PRIORITY_LABELS[watchlist.priority] || watchlist.priority}
                        </Badge>
                      )}
                      {watchlist.status !== "active" && (
                        <Badge variant="secondary">{watchlist.status}</Badge>
                      )}
                    </div>
                  </div>
                  {narrative && (
                    <p className="m-0 line-clamp-2 text-sm text-text-muted">{narrative}</p>
                  )}
                </div>

                {links.length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {links.map(({ tab, label, variant }) => (
                      <button
                        key={tab}
                        type="button"
                        onClick={() => onOpen(watchlist.id, tab)}
                        className="min-h-9 rounded-full border-0 bg-transparent p-0 text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                      >
                        <Badge variant={variant} className="cursor-pointer px-2.5 py-1">
                          {label}
                        </Badge>
                      </button>
                    ))}
                  </div>
                )}

                {summary && (
                  <p className="m-0 text-xs text-text-muted">
                    {summary.next_run_at
                      ? describeNextRun(summary.next_run_at, t)
                      : t("watchlists:containers.noNextRun", "No scheduled run")}
                  </p>
                )}
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
