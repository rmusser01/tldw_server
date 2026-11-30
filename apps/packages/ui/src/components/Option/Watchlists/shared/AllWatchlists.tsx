import React from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import type { WatchlistContainer, WatchlistTab } from "@/types/watchlists"
import { describeNextRun } from "./next-run"
import { countProblems } from "./WatchlistSwitcher"

interface AllWatchlistsProps {
  watchlists: WatchlistContainer[]
  onOpen: (watchlistId: number, tab: WatchlistTab) => void
}

/** Every Watchlist at a glance, those that need the user first. */
export const AllWatchlists: React.FC<AllWatchlistsProps> = ({ watchlists, onOpen }) => {
  const { t } = useTranslation(["watchlists"])
  const problems = (watchlist: WatchlistContainer) => (watchlist.summary ? countProblems(watchlist.summary) : 0)
  const sorted = [...watchlists].sort(
    (left, right) =>
      problems(right) - problems(left) ||
      (right.summary?.unread ?? 0) - (left.summary?.unread ?? 0) ||
      left.name.localeCompare(right.name)
  )

  return (
    <ul className="m-0 grid list-none gap-3 p-0 sm:grid-cols-2 xl:grid-cols-3" data-testid="watchlists-all">
      {sorted.map((watchlist) => {
        const { summary } = watchlist
        const links: Array<[WatchlistTab, string]> = []
        if (summary?.unread) {
          links.push(["items", t("watchlists:containers.unread", "{{count}} unread", { count: summary.unread })])
        }
        if (summary?.feed_problems) {
          links.push(["sources", t("watchlists:containers.feedProblems", "Feeds with problems: {{count}}", { count: summary.feed_problems })])
        }
        if (summary?.failing_monitors) {
          links.push(["runs", t("watchlists:containers.failingMonitors", "Failing monitors: {{count}}", { count: summary.failing_monitors })])
        }
        return (
          <li key={watchlist.id} className="space-y-2 rounded-lg border border-border bg-surface p-4">
            <h2 className="m-0 text-base font-semibold">
              <button
                type="button"
                className="min-h-11 text-start text-text hover:text-primary"
                onClick={() => onOpen(watchlist.id, "overview")}
              >
                {watchlist.name}
              </button>
            </h2>
            {links.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {links.map(([tab, label]) => (
                  <Button key={tab} onClick={() => onOpen(watchlist.id, tab)}>{label}</Button>
                ))}
              </div>
            )}
            {summary && (
              <p className="m-0 text-sm text-text-muted">
                {summary.next_run_at
                  ? describeNextRun(summary.next_run_at, t)
                  : t("watchlists:containers.noNextRun", "No scheduled run")}
              </p>
            )}
          </li>
        )
      })}
    </ul>
  )
}
