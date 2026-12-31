import React from "react"
import { Button, Empty, Input, Select, Spin } from "antd"
import { FolderOpen } from "lucide-react"
import type { TFunction } from "i18next"
import type { WatchlistGroup, WatchlistSource } from "@/types/watchlists"
import { getSourceStatusVisual } from "../SourcesTab/sourceStatus"

const { Search } = Input

export interface SmartFeedRowItem {
  key: string
  label: string
  count: number
  icon: React.ReactNode
  tier?: "primary" | "secondary"
}

export interface ItemsSidebarProps {
  filtersOpen: boolean
  onToggleFiltersOpen: () => void
  selectedSourceName: string
  smartFeedRows: SmartFeedRowItem[]
  smartFilter: string
  onSmartFilterChange: (key: string) => void
  activePresetId: string | null
  activePresetIsSystem: boolean
  viewPresetOptions: Array<{ label: string; value: string }>
  viewPresetsLoading: boolean
  onSelectPreset: (presetId: string | null) => void
  onSaveCurrentView: () => void
  onDeleteActiveView: () => void
  canImportLocalViews: boolean
  importingLocalViews: boolean
  onImportLocalViews: () => void
  groups: WatchlistGroup[]
  selectedGroupId: number | null
  onGroupSelect: (groupId: number | null) => void
  sourceSearch: string
  onSourceSearchChange: (value: string) => void
  sourceListRef: React.RefObject<HTMLDivElement>
  onExpandSources: () => void
  selectedSourceId: number | null
  onSourceSelect: (sourceId: number | null) => void
  /** Undefined until loaded. */
  allFeedsCount?: number
  /** Updates per source id. Undefined until loaded, or when the server does not report them. */
  feedCounts?: Record<string, number>
  sourcesLoading: boolean
  orderedSourcesCount: number
  visibleSources: WatchlistSource[]
  hasCollapsedSources: boolean
  sourcesCappedAtLimit: boolean
  sourceLoadMaxItems: number
  getDomain: (url: string | null | undefined) => string | null
  t: TFunction<["watchlists", "common"]>
}

export const ItemsSidebar: React.FC<ItemsSidebarProps> = ({
  filtersOpen,
  onToggleFiltersOpen,
  selectedSourceName,
  smartFeedRows,
  smartFilter,
  onSmartFilterChange,
  activePresetId,
  activePresetIsSystem,
  viewPresetOptions,
  viewPresetsLoading,
  onSelectPreset,
  onSaveCurrentView,
  onDeleteActiveView,
  canImportLocalViews,
  importingLocalViews,
  onImportLocalViews,
  groups,
  selectedGroupId,
  onGroupSelect,
  sourceSearch,
  onSourceSearchChange,
  sourceListRef,
  onExpandSources,
  selectedSourceId,
  onSourceSelect,
  allFeedsCount,
  feedCounts,
  sourcesLoading,
  orderedSourcesCount,
  visibleSources,
  hasCollapsedSources,
  sourcesCappedAtLimit,
  sourceLoadMaxItems,
  getDomain,
  t
}) => (
  <aside
    className="min-h-0 border-b border-border bg-surface/70 p-3 lg:col-span-2 xl:col-span-1 xl:overflow-y-auto xl:border-b-0 xl:border-r"
    aria-label={t("watchlists:items.feedFiltersRegionAria", "Feed filters")}
    data-testid="watchlists-items-left-pane"
  >
    <div className="xl:hidden">
      <Button
        block
        className="min-h-11"
        aria-expanded={filtersOpen}
        onClick={onToggleFiltersOpen}
        data-testid="watchlists-items-filters-toggle"
      >
        {t("watchlists:items.filtersToggle", "Feeds and filters: {{feed}}", {
          feed: selectedSourceName
        })}
      </Button>
    </div>
    <div className={`space-y-4 ${filtersOpen ? "mt-3" : "hidden"} xl:mt-0 xl:block`}>
      <div>
        <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-text-subtle">
          {t("watchlists:items.smartFeeds", "Smart Feeds")}
        </p>
        <div className="space-y-1">
          {smartFeedRows
            .filter((row) => row.tier !== "secondary")
            .map((row) => {
              const isActive = smartFilter === row.key
              return (
                <button
                  key={row.key}
                  type="button"
                  aria-pressed={isActive}
                  className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-sm transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                    isActive
                      ? "bg-primary/15 font-medium text-text"
                      : "text-text-muted hover:bg-surface2 hover:text-text"
                  }`}
                  onClick={() => onSmartFilterChange(row.key)}
                  data-testid={`watchlists-items-smart-feed-${row.key}`}
                >
                  <span className="flex items-center gap-2">
                    {row.icon}
                    <span>{row.label}</span>
                  </span>
                  <span className="text-xs font-semibold tabular-nums text-text-subtle">
                    {row.count}
                  </span>
                </button>
              )
            })}
        </div>
        {smartFeedRows.some((row) => row.tier === "secondary") && (
          <div className="mt-2.5 border-t border-border/70 pt-2">
            <p className="mb-1 px-1 text-xs font-medium uppercase tracking-wide text-text-subtle">
              {t("watchlists:items.moreViews", "More views")}
            </p>
            <div className="space-y-0.5">
              {smartFeedRows
                .filter((row) => row.tier === "secondary")
                .map((row) => {
                  const isActive = smartFilter === row.key
                  return (
                    <button
                      key={row.key}
                      type="button"
                      aria-pressed={isActive}
                      className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-xs transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                        isActive
                          ? "bg-primary/15 font-medium text-text"
                          : "text-text-muted hover:bg-surface2 hover:text-text"
                      }`}
                      onClick={() => onSmartFilterChange(row.key)}
                      data-testid={`watchlists-items-smart-feed-${row.key}`}
                    >
                      <span className="flex items-center gap-2">
                        {row.icon}
                        <span>{row.label}</span>
                      </span>
                      <span className="text-xs font-medium tabular-nums text-text-subtle">
                        {row.count}
                      </span>
                    </button>
                  )
                })}
            </div>
          </div>
        )}
      </div>

      {/* Saved Views in the left navigation rail */}
      <div data-testid="watchlists-items-saved-views-rail">
        <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-text-subtle">
          {t("watchlists:items.savedViews.label", "Saved views")}
        </p>
        <div className="space-y-2">
          <Select
            size="small"
            allowClear
            aria-label={t("watchlists:items.savedViews.label", "Saved views")}
            value={activePresetId ?? undefined}
            placeholder={t("watchlists:items.savedViews.placeholder", "Select a saved view")}
            options={viewPresetOptions}
            loading={viewPresetsLoading}
            onChange={(presetId) => onSelectPreset(presetId ? String(presetId) : null)}
            className="w-full"
            data-testid="watchlists-items-view-presets-select"
          />
          <div className="flex flex-wrap items-center gap-1.5">
            <Button
              size="small"
              onClick={onSaveCurrentView}
              data-testid="watchlists-items-view-save"
            >
              {activePresetId && !activePresetIsSystem
                ? t("watchlists:items.savedViews.update", "Update view")
                : t("watchlists:items.savedViews.save", "Save view")}
            </Button>
            {activePresetId && !activePresetIsSystem && (
              <Button
                size="small"
                danger
                onClick={onDeleteActiveView}
                data-testid="watchlists-items-view-delete"
              >
                {t("watchlists:items.savedViews.delete", "Delete view")}
              </Button>
            )}
          </div>
          {canImportLocalViews && (
            <Button
              size="small"
              block
              onClick={onImportLocalViews}
              loading={importingLocalViews}
              data-testid="watchlists-items-import-local-views"
            >
              {t("watchlists:items.savedViews.importLocal", "Import local views")}
            </Button>
          )}
        </div>
      </div>

      {/* Feed Groups filtering in left rail */}
      {groups.length > 0 && (
        <div data-testid="watchlists-items-groups-rail">
          <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-text-subtle">
            {t("watchlists:items.groups", "Groups")}
          </p>
          <div className="space-y-1">
            <button
              type="button"
              aria-pressed={selectedGroupId === null}
              data-testid="watchlists-items-group-row-all"
              className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-sm transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                selectedGroupId === null
                  ? "bg-primary/15 text-text"
                  : "text-text-muted hover:bg-surface2 hover:text-text"
              }`}
              onClick={() => onGroupSelect(null)}
            >
              <span className="flex items-center gap-2 truncate">
                <FolderOpen className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">
                  {t("watchlists:items.allGroups", "All groups")}
                </span>
              </span>
            </button>
            {groups.map((group) => {
              const active = selectedGroupId === group.id
              return (
                <button
                  key={group.id}
                  type="button"
                  aria-pressed={active}
                  data-testid={`watchlists-items-group-row-${group.id}`}
                  className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-sm transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                    active
                      ? "bg-primary/15 text-text"
                      : "text-text-muted hover:bg-surface2 hover:text-text"
                  }`}
                  onClick={() => onGroupSelect(group.id)}
                >
                  <span className="truncate">{group.name}</span>
                </button>
              )
            })}
          </div>
        </div>
      )}

      <div>
        <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-text-subtle">
          {t("watchlists:items.feeds", "Feeds")}
        </p>
        <Search
          placeholder={t("watchlists:items.sourceSearchPlaceholder", "Search feeds...")}
          value={sourceSearch}
          onChange={(event) => onSourceSearchChange(event.target.value)}
          allowClear
          className="mb-2"
        />
        <div
          ref={sourceListRef}
          className="max-h-[430px] space-y-1 overflow-y-auto pr-1"
          onScroll={onExpandSources}
          role="region"
          aria-label={t("watchlists:items.feedListAria", "Feeds list")}
          data-testid="watchlists-items-source-list"
        >
          <button
            type="button"
            aria-pressed={selectedSourceId === null}
            data-testid="watchlists-items-source-row-all"
            className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-sm transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
              selectedSourceId === null
                ? "bg-primary/15 text-text"
                : "text-text-muted hover:bg-surface2 hover:text-text"
            }`}
            onClick={() => onSourceSelect(null)}
          >
            <span className="truncate">{t("watchlists:items.allFeeds", "All Feeds")}</span>
            <span className="text-xs font-semibold tabular-nums text-text-subtle">
              {allFeedsCount}
            </span>
          </button>

          {sourcesLoading ? (
            <div className="flex items-center justify-center py-8">
              <Spin size="small" />
            </div>
          ) : orderedSourcesCount === 0 ? (
            <Empty
              image={Empty.PRESENTED_IMAGE_SIMPLE}
              description={t("watchlists:items.noFeeds", "No feeds found")}
            />
          ) : (
            visibleSources.map((source) => {
              const selected = selectedSourceId === source.id
              const sourceVisual = getSourceStatusVisual(source.status, source.active, t)
              return (
                <button
                  key={source.id}
                  type="button"
                  aria-pressed={selected}
                  data-testid={`watchlists-items-source-row-${source.id}`}
                  className={`flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-2 text-left text-sm transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
                    selected
                      ? "bg-primary/15 text-text"
                      : "text-text-muted hover:bg-surface2 hover:text-text"
                  }`}
                  onClick={() => onSourceSelect(source.id)}
                >
                  <div className="min-w-0">
                    <div className="truncate font-medium">{source.name}</div>
                    <div className="flex items-center gap-2 text-xs text-text-subtle">
                      <span className="truncate">{getDomain(source.url) || source.url}</span>
                      {sourceVisual.color === "red" && (
                        <span className="max-w-full shrink-0 truncate text-danger">{sourceVisual.label}</span>
                      )}
                    </div>
                  </div>
                  {feedCounts && (
                    <span
                      className="shrink-0 text-xs font-semibold tabular-nums text-text-subtle"
                      data-testid={`watchlists-items-source-count-${source.id}`}
                    >
                      {feedCounts[source.id] ?? 0}
                    </span>
                  )}
                </button>
              )
            })
          )}
        </div>
        {hasCollapsedSources && (
          <p
            className="mt-2 text-xs text-text-subtle"
            data-testid="watchlists-items-source-window-hint"
          >
            {t(
              "watchlists:items.sourceWindowHint",
              "Showing {{visible}} of {{total}} feeds. Scroll to load more.",
              {
                visible: visibleSources.length,
                total: orderedSourcesCount
              }
            )}
          </p>
        )}
        {sourcesCappedAtLimit && (
          <p
            className="mt-1 text-xs text-warn"
            data-testid="watchlists-items-source-cap-hint"
          >
            {t(
              "watchlists:items.sourceCapHint",
              "Showing first {{limit}} feeds. Use Feeds tab filters to narrow your source list.",
              { limit: sourceLoadMaxItems }
            )}
          </p>
        )}
      </div>
    </div>
  </aside>
)
