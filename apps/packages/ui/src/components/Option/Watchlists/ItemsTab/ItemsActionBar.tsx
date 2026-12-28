import React, { useState } from "react"
import { Button, Checkbox, Popover, Tooltip } from "antd"
import { ChevronDown, RefreshCw } from "lucide-react"
import type { TFunction } from "i18next"
import type { ItemsCleanupPreset } from "./ItemsCleanupModal"

export interface ItemsActionBarProps {
  allPageItemsSelected: boolean
  somePageItemsSelected: boolean
  singleFeedSelected: boolean
  checkingFeeds: boolean
  checkFeedsDisabled: boolean
  pageUnreviewedCount: number
  allFilteredUnreadEstimate: number
  busy: boolean
  canCleanup: boolean
  onToggleSelectPage: (checked: boolean) => void
  onCheckFeeds: () => void
  onMarkPageRead: () => void
  onMarkAllFilteredRead: () => void
  onMarkOlderThanDaysRead: (days: number) => void
  onOpenCleanup: (preset: ItemsCleanupPreset) => void
  t: TFunction<["watchlists", "common"]>
}

const menuItemClass =
  "flex w-full items-center rounded-md px-2.5 py-1.5 text-left text-sm text-text transition-colors hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-primary disabled:cursor-not-allowed disabled:opacity-50"

const dangerMenuItemClass =
  "flex w-full items-center rounded-md px-2.5 py-1.5 text-left text-sm text-danger transition-colors hover:bg-danger/10 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-danger disabled:cursor-not-allowed disabled:opacity-50"

export const ItemsActionBar: React.FC<ItemsActionBarProps> = ({
  allPageItemsSelected,
  somePageItemsSelected,
  singleFeedSelected,
  checkingFeeds,
  checkFeedsDisabled,
  pageUnreviewedCount,
  allFilteredUnreadEstimate,
  busy,
  canCleanup,
  onToggleSelectPage,
  onCheckFeeds,
  onMarkPageRead,
  onMarkAllFilteredRead,
  onMarkOlderThanDaysRead,
  onOpenCleanup,
  t
}) => {
  const [cleanupMenuOpen, setCleanupMenuOpen] = useState(false)

  const handleMarkOlder = (days: number) => {
    setCleanupMenuOpen(false)
    onMarkOlderThanDaysRead(days)
  }

  const handleOpenCleanupPreset = (preset: ItemsCleanupPreset) => {
    setCleanupMenuOpen(false)
    onOpenCleanup(preset)
  }

  const checkFeedsLabel = singleFeedSelected
    ? t("watchlists:items.actionBar.checkFeed", "Check feed")
    : t("watchlists:items.actionBar.checkFeeds", "Check feeds")
  const checkFeedsTooltip = singleFeedSelected
    ? t("watchlists:items.actionBar.checkFeedTooltip", "Check this feed for new updates")
    : t("watchlists:items.actionBar.checkFeedsTooltip", "Check feeds for new updates")

  const cleanupMenuContent = (
    <div
      role="menu"
      aria-label={t("watchlists:items.cleanup.menuAria", "Cleanup actions")}
      className="min-w-52 space-y-0.5 py-0.5"
    >
      <button
        type="button"
        role="menuitem"
        disabled={busy}
        className={menuItemClass}
        data-testid="watchlists-items-mark-older-7"
        onClick={() => handleMarkOlder(7)}
      >
        {t("watchlists:items.cleanup.markOlder7", "Mark older than 7 days read")}
      </button>
      <button
        type="button"
        role="menuitem"
        disabled={busy}
        className={menuItemClass}
        data-testid="watchlists-items-mark-older-30"
        onClick={() => handleMarkOlder(30)}
      >
        {t("watchlists:items.cleanup.markOlder30", "Mark older than 30 days read")}
      </button>
      <div role="separator" className="my-1 border-t border-border" />
      <button
        type="button"
        role="menuitem"
        disabled={busy}
        className={dangerMenuItemClass}
        data-testid="watchlists-items-cleanup-read"
        onClick={() => handleOpenCleanupPreset("read")}
      >
        {t("watchlists:items.cleanup.deleteRead", "Delete read items")}
      </button>
      <button
        type="button"
        role="menuitem"
        disabled={busy}
        className={dangerMenuItemClass}
        data-testid="watchlists-items-cleanup-older-7"
        onClick={() => handleOpenCleanupPreset("older7")}
      >
        {t("watchlists:items.cleanup.deleteOlder7", "Delete older than 7 days")}
      </button>
      <button
        type="button"
        role="menuitem"
        disabled={busy}
        className={dangerMenuItemClass}
        data-testid="watchlists-items-cleanup-older-30"
        onClick={() => handleOpenCleanupPreset("older30")}
      >
        {t("watchlists:items.cleanup.deleteOlder30", "Delete older than 30 days")}
      </button>
      <button
        type="button"
        role="menuitem"
        disabled={busy}
        className={menuItemClass}
        data-testid="watchlists-items-cleanup-custom"
        onClick={() => handleOpenCleanupPreset("custom")}
      >
        {t("watchlists:items.cleanup.custom", "Custom cleanup…")}
      </button>
    </div>
  )

  return (
    <div
      className="flex flex-wrap items-center gap-1.5 rounded-lg border border-border bg-surface2/40 px-2.5 py-1.5"
      data-testid="watchlists-items-tools"
    >
      <Checkbox
        checked={allPageItemsSelected}
        indeterminate={somePageItemsSelected}
        onChange={(event) => onToggleSelectPage(event.target.checked)}
        data-testid="watchlists-items-select-page"
      >
        {t("watchlists:items.batch.selectPage", "Select page")}
      </Checkbox>

      <Tooltip title={checkFeedsTooltip}>
        <Button
          size="small"
          icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />}
          loading={checkingFeeds}
          disabled={checkFeedsDisabled}
          onClick={onCheckFeeds}
          data-testid="watchlists-items-check-feeds"
        >
          {checkFeedsLabel}
        </Button>
      </Tooltip>

      <Button
        size="small"
        disabled={pageUnreviewedCount === 0 || busy}
        onClick={onMarkPageRead}
        data-testid="watchlists-items-mark-page"
      >
        {t("watchlists:items.actionBar.markPageRead", "Mark page read")}
      </Button>

      <Button
        size="small"
        type="text"
        disabled={(allFilteredUnreadEstimate === 0 && pageUnreviewedCount === 0) || busy}
        onClick={onMarkAllFilteredRead}
        data-testid="watchlists-items-mark-all-filtered"
      >
        {t("watchlists:items.actionBar.markAllFilteredRead", "Mark all filtered read")}
      </Button>

      <Tooltip
        title={
          canCleanup
            ? undefined
            : t("watchlists:items.cleanup.selectWatchlistFirst", "Select a Watchlist first")
        }
      >
        <span className="inline-flex">
          <Popover
            trigger="click"
            placement="bottomRight"
            open={canCleanup && cleanupMenuOpen}
            onOpenChange={(nextOpen) => {
              if (!canCleanup) return
              setCleanupMenuOpen(nextOpen)
            }}
            content={cleanupMenuContent}
            rootClassName="watchlists-portal"
          >
            <Button
              size="small"
              disabled={!canCleanup}
              aria-haspopup="menu"
              aria-expanded={canCleanup && cleanupMenuOpen}
              data-testid="watchlists-items-cleanup-menu"
            >
              <span className="inline-flex items-center gap-1">
                <span>{t("watchlists:items.cleanup.button", "Clean up")}</span>
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              </span>
            </Button>
          </Popover>
        </span>
      </Tooltip>
    </div>
  )
}
