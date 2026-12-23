import React from "react"
import { Button, Popover, Tooltip } from "antd"
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Compass,
  MoreHorizontal,
  Plus
} from "lucide-react"
import type { TFunction } from "i18next"
import { Badge } from "@/components/ui/primitives/Badge"
import type {
  WatchlistContainer,
  WatchlistDomain,
  WatchlistPriority,
  WatchlistStatus
} from "@/types/watchlists"
import { WatchlistsCatalogPagination } from "./shared/WatchlistsCatalog"
import { WatchlistSwitcher, type WatchlistChoice } from "./shared/WatchlistSwitcher"

export const WATCHLIST_DOMAIN_LABELS: Record<WatchlistDomain, string> = {
  cti_osint: "CTI / OSINT",
  news: "News",
  sports: "Sports",
  culture: "Culture",
  creator: "Creator",
  general: "General"
}

export const WATCHLIST_STATUS_LABELS: Record<WatchlistStatus, string> = {
  active: "Active",
  paused: "Paused",
  archived: "Archived"
}

export const WATCHLIST_PRIORITY_LABELS: Record<WatchlistPriority, string> = {
  low: "Low",
  medium: "Medium",
  high: "High",
  critical: "Critical"
}

export interface WatchlistsHeaderProps {
  t: TFunction
  helpTriggerId: string
  selectedWatchlist: WatchlistContainer | null
  selectedWatchlistId: number | null
  showingAll: boolean
  switcherWatchlists: WatchlistContainer[]
  totalWatchlists: number
  catalogPagination: {
    page: number
    pages: number
    setPage: (page: number) => void
  }
  onSelectWatchlist: (choice: WatchlistChoice) => void
  onOpenSwitcher: () => void
  watchlistViewsAvailable: boolean
  healthPopoverOpen: boolean
  onHealthPopoverOpenChange: (open: boolean) => void
  healthPopoverContent: React.ReactNode
  workspaceAttentionTotal: number
  runsAttentionCount: number
  onOpenCreateWatchlist: () => void
  onOpenDiscoveryChat: () => void
  moreActionsOpen: boolean
  onMoreActionsOpenChange: (open: boolean) => void
  moreActionsMenuContent: React.ReactNode
  onOpenShortcutsHelp: () => void
}

export const WatchlistsHeader: React.FC<WatchlistsHeaderProps> = ({
  t,
  helpTriggerId,
  selectedWatchlist,
  selectedWatchlistId,
  showingAll,
  switcherWatchlists,
  totalWatchlists,
  catalogPagination,
  onSelectWatchlist,
  onOpenSwitcher,
  watchlistViewsAvailable,
  healthPopoverOpen,
  onHealthPopoverOpenChange,
  healthPopoverContent,
  workspaceAttentionTotal,
  runsAttentionCount,
  onOpenCreateWatchlist,
  onOpenDiscoveryChat,
  moreActionsOpen,
  onMoreActionsOpenChange,
  moreActionsMenuContent,
  onOpenShortcutsHelp
}) => (
  <div className="mb-3 flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
    <div
      className="flex min-w-0 flex-wrap items-center gap-2.5"
      role={selectedWatchlist ? "region" : undefined}
      aria-label={selectedWatchlist ? t("watchlists:containers.shellAria", "Selected Watchlist") : undefined}
      data-testid={selectedWatchlist ? "watchlists-container-shell" : undefined}
    >
      <h1 className="m-0 text-2xl font-semibold text-text">
        {t("watchlists:title", "Watchlists")}
      </h1>
      {selectedWatchlist && (
        <>
          {!showingAll && <h2 className="sr-only">{selectedWatchlist.name}</h2>}
          <WatchlistSwitcher
            watchlists={switcherWatchlists}
            hasOtherPages={catalogPagination.pages > 1}
            totalWatchlists={totalWatchlists}
            value={showingAll ? "all" : selectedWatchlistId}
            onSelect={onSelectWatchlist}
            onOpen={onOpenSwitcher}
          />
          <WatchlistsCatalogPagination
            label={t("watchlists:catalog.workspacePages", "Watchlist pages")}
            {...catalogPagination}
          />
          {!showingAll && selectedWatchlist.domain !== "general" && (
            <Badge variant="info" size="sm">
              {WATCHLIST_DOMAIN_LABELS[selectedWatchlist.domain] || selectedWatchlist.domain}
            </Badge>
          )}
          {!showingAll && selectedWatchlist.priority !== "medium" && (
            <Badge
              variant={
                selectedWatchlist.priority === "critical"
                  ? "danger"
                  : selectedWatchlist.priority === "high"
                    ? "warning"
                    : "secondary"
              }
              size="sm"
            >
              {WATCHLIST_PRIORITY_LABELS[selectedWatchlist.priority] || selectedWatchlist.priority}
            </Badge>
          )}
          {!showingAll && selectedWatchlist.status !== "active" && (
            <Badge variant="secondary" size="sm">
              {WATCHLIST_STATUS_LABELS[selectedWatchlist.status] || selectedWatchlist.status}
            </Badge>
          )}
        </>
      )}
      {watchlistViewsAvailable && (
        <Popover
          trigger="click"
          placement="bottomLeft"
          open={healthPopoverOpen}
          onOpenChange={onHealthPopoverOpenChange}
          content={healthPopoverContent}
        >
          <button
            type="button"
            data-testid="watchlists-health-pill"
            aria-expanded={healthPopoverOpen}
            aria-label={t("watchlists:accessibilityHardening.health.show", "Show Watchlists health details")}
            className="inline-flex min-h-11 sm:min-h-9 cursor-pointer items-center gap-1.5 rounded-full border border-border bg-surface px-3 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
          >
            {workspaceAttentionTotal > 0 ? (
              <>
                <AlertTriangle
                  className={`h-3.5 w-3.5 ${runsAttentionCount > 0 ? "text-danger" : "text-warn"}`}
                  aria-hidden
                />
                <Badge
                  variant={runsAttentionCount > 0 ? "danger" : "warning"}
                  size="sm"
                  className="!bg-transparent !p-0"
                >
                  {t("watchlists:containers.problems", "{{count}} problems", {
                    count: workspaceAttentionTotal
                  })}
                </Badge>
              </>
            ) : (
              <>
                <CheckCircle2 className="h-3.5 w-3.5 text-success" aria-hidden />
                <span className="text-text-muted">
                  {t("watchlists:overview.health.healthyTitle", "All healthy")}
                </span>
              </>
            )}
          </button>
        </Popover>
      )}
    </div>
    <div className="flex flex-wrap items-center gap-1.5">
      {selectedWatchlist && !showingAll && (
        <>
          <Button
            className="min-h-11"
            icon={<Plus className="h-4 w-4" aria-hidden />}
            data-testid="watchlists-create-container"
            onClick={onOpenCreateWatchlist}
          >
            {t("watchlists:containers.create", "Create Watchlist")}
          </Button>
          <Button
            className="min-h-11"
            icon={<Compass className="h-4 w-4" aria-hidden />}
            data-testid="watchlists-open-discovery-chat"
            onClick={onOpenDiscoveryChat}
          >
            {t("watchlists:discoveryChat.findFeedsButton", "Find Feeds")}
          </Button>
        </>
      )}
      <Tooltip
        title={
          moreActionsOpen
            ? undefined
            : t("watchlists:header.moreActionsAria", "Watchlist actions")
        }
      >
        <Popover
          trigger="click"
          placement="bottomRight"
          open={moreActionsOpen}
          onOpenChange={onMoreActionsOpenChange}
          content={moreActionsMenuContent}
        >
          <Button
            type="text"
            className="min-h-11 min-w-11"
            icon={<MoreHorizontal className="h-5 w-5" aria-hidden />}
            aria-label={t("watchlists:header.moreActionsAria", "Watchlist actions")}
            aria-expanded={moreActionsOpen}
            data-testid="watchlists-more-actions"
          />
        </Popover>
      </Tooltip>
      <Tooltip title={t("watchlists:accessibilityHardening.help.open", "Open Watchlists help")}>
        <Button
          id={helpTriggerId}
          type="text"
          className="min-h-11"
          icon={<BookOpen className="h-4 w-4" aria-hidden />}
          aria-label={t("watchlists:accessibilityHardening.help.open", "Open Watchlists help")}
          onClick={onOpenShortcutsHelp}
          data-testid="watchlists-help-icon"
        >
          <span className="hidden sm:inline">{t("watchlists:help.shortLabel", "Guide")}</span>
        </Button>
      </Tooltip>
    </div>
  </div>
)
