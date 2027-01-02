import React, { useMemo, useState } from "react"
import { Select, Tabs, Tag } from "antd"
import { Folder, Rss, Tags } from "lucide-react"
import { useTranslation } from "react-i18next"
import {
  fetchWatchlistGroups,
  fetchWatchlistTags
} from "@/services/watchlists"
import type { JobScope } from "@/types/watchlists"
import { useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { useScopeSources } from "./useScopeSources"

interface ScopeSelectorProps {
  value: JobScope
  onChange: (scope: JobScope) => void
  watchlistId?: number | null
}

type ScopeMode = "all" | "sources" | "groups" | "tags"
const CATALOG_PARAMS = { page: 1, size: 200 }

export const ScopeSelector: React.FC<ScopeSelectorProps> = ({
  value,
  onChange,
  watchlistId
}) => {
  const { t } = useTranslation(["watchlists"])

  const { sources, loading: sourcesLoading, isError: sourcesError } = useScopeSources(watchlistId)
  const groupsQuery = useWatchlistsQuery("groups", CATALOG_PARAMS, ({ signal }) => fetchWatchlistGroups(CATALOG_PARAMS, signal))
  const tagsQuery = useWatchlistsQuery("tags", CATALOG_PARAMS, ({ signal }) => fetchWatchlistTags(CATALOG_PARAMS, signal))

  const showAllMode = watchlistId != null || Boolean(value.all_watchlist_sources)

  // Initialize active mode once from initial value; do not yank tabs when user edits selections
  const getInitialMode = (): ScopeMode => {
    if (value.all_watchlist_sources) return "all"
    if (value.sources?.length) return "sources"
    if (value.groups?.length) return "groups"
    if (value.tags?.length) return "tags"
    return watchlistId != null ? "all" : "sources"
  }

  const [activeMode, setActiveMode] = useState<ScopeMode>(getInitialMode)
  const effectiveActiveMode: ScopeMode = value.all_watchlist_sources
    ? "all"
    : activeMode === "all" && !showAllMode
      ? "sources"
      : activeMode

  const selectedSourceCount = value.sources?.length ?? 0
  const selectedGroupCount = value.groups?.length ?? 0
  const selectedTagCount = value.tags?.length ?? 0
  const inactiveSourcesCount = sources.filter((s) => !s.active).length

  const resolvedScopeSummary = useMemo(() => {
    if (value.all_watchlist_sources) {
      let activeCount = 0
      let pausedCount = 0
      for (const source of sources) {
        if (source.active) activeCount += 1
        else pausedCount += 1
      }
      return {
        uniqueCount: sources.length,
        activeCount,
        pausedCount,
        hasAnySelection: true
      }
    }
    const selectedSourceIds = new Set(value.sources ?? [])
    const selectedGroupIds = new Set(value.groups ?? [])
    const selectedTagsLower = new Set(
      (value.tags ?? []).map((tag) => String(tag).trim().toLowerCase()).filter(Boolean)
    )
    const hasAnySelection =
      selectedSourceIds.size > 0 || selectedGroupIds.size > 0 || selectedTagsLower.size > 0
    if (!hasAnySelection) {
      return { uniqueCount: 0, activeCount: 0, pausedCount: 0, hasAnySelection: false }
    }

    const matchedIds = new Set<number>()
    let activeCount = 0
    let pausedCount = 0
    for (const source of sources) {
      const matchedById = selectedSourceIds.has(source.id)
      const matchedByGroup =
        selectedGroupIds.size > 0 &&
        Array.isArray(source.group_ids) &&
        source.group_ids.some((gid) => selectedGroupIds.has(gid))
      const matchedByTag =
        selectedTagsLower.size > 0 &&
        Array.isArray(source.tags) &&
        source.tags.some((tag) => selectedTagsLower.has(String(tag).trim().toLowerCase()))
      if (matchedById || matchedByGroup || matchedByTag) {
        matchedIds.add(source.id)
        if (source.active) activeCount += 1
        else pausedCount += 1
      }
    }
    // Include explicitly selected IDs that may not be present in the loaded slice
    for (const id of selectedSourceIds) {
      if (!matchedIds.has(id)) {
        matchedIds.add(id)
        activeCount += 1
      }
    }
    return {
      uniqueCount: matchedIds.size,
      activeCount,
      pausedCount,
      hasAnySelection: true
    }
  }, [sources, value.all_watchlist_sources, value.groups, value.sources, value.tags])

  // Handle mode change
  const handleModeChange = (mode: string) => {
    const nextMode = mode as ScopeMode
    setActiveMode(nextMode)
    if (nextMode === "all") {
      onChange({ all_watchlist_sources: true })
      return
    }
    if (value.all_watchlist_sources) {
      const { all_watchlist_sources: _removed, ...rest } = value
      onChange(rest)
    }
  }

  // Handle source selection
  const handleSourcesChange = (sourceIds: number[]) => {
    const { all_watchlist_sources: _removed, ...rest } = value
    onChange({
      ...rest,
      sources: sourceIds.length > 0 ? sourceIds : undefined
    })
  }

  // Handle group selection
  const handleGroupsChange = (groupIds: number[]) => {
    const { all_watchlist_sources: _removed, ...rest } = value
    onChange({
      ...rest,
      groups: groupIds.length > 0 ? groupIds : undefined
    })
  }

  // Handle tag selection
  const handleTagsChange = (tagNames: string[]) => {
    const { all_watchlist_sources: _removed, ...rest } = value
    onChange({
      ...rest,
      tags: tagNames.length > 0 ? tagNames : undefined
    })
  }

  const tabItems = [
    ...(showAllMode
      ? [
          {
            key: "all",
            label: (
              <span className="flex items-center gap-1.5" data-testid="watchlists-scope-mode-all">
                <Rss className="h-3.5 w-3.5" />
                <span>
                  {t(
                    "watchlists:jobs.scope.summary.allWatchlistFeeds",
                    "All feeds in this Watchlist"
                  )}
                </span>
              </span>
            ),
            children: (
              <div className="space-y-1.5 text-sm text-text-muted">
                {sourcesError && (
                  <p role="alert">
                    {t(
                      "watchlists:jobs.scope.incomplete",
                      "Some feeds could not be loaded. The list may be incomplete."
                    )}
                  </p>
                )}
                <p className="m-0">
                  {t(
                    "watchlists:jobs.scope.allWatchlistFeedsDescription",
                    "Automatically includes every active feed currently in this Watchlist and any feeds you add later."
                  )}
                </p>
              </div>
            )
          }
        ]
      : []),
    {
      key: "sources",
      label: (
        <span className="flex items-center gap-1.5" data-testid="scope-tab-sources">
          <Rss className="h-3.5 w-3.5" />
          <span>{t("watchlists:jobs.scope.sources", "Feeds")}</span>
          {selectedSourceCount > 0 && (
            <span
              className="rounded-full bg-primary/15 px-1.5 text-xs font-medium text-primary tabular-nums"
              data-testid="scope-count-sources"
            >
              ({selectedSourceCount})
            </span>
          )}
        </span>
      ),
      children: (
        <div className="space-y-1.5">
          {sourcesError && <p role="alert">{t("watchlists:jobs.scope.incomplete", "Some feeds could not be loaded. The list may be incomplete.")}</p>}
          <Select
            aria-label={t("watchlists:jobs.scope.sources", "Feeds")}
            mode="multiple"
            placeholder={t("watchlists:jobs.scope.selectSources", "Select feeds to include")}
            value={value.sources || []}
            onChange={handleSourcesChange}
            loading={sourcesLoading}
            className="w-full"
            optionFilterProp="label"
            options={sources.map((s) => ({
              label: s.active ? s.name : `${s.name} (inactive)`,
              value: s.id,
              disabled: !s.active
            }))}
            tagRender={(props) => {
              const source = sources.find((s) => s.id === props.value)
              return (
                <Tag closable={props.closable} onClose={props.onClose} className="mr-1">
                  {source?.name || props.value}
                </Tag>
              )
            }}
          />
          {inactiveSourcesCount > 0 && (
            <div className="text-xs text-text-muted" data-testid="scope-inactive-feeds-hint">
              {t(
                "watchlists:jobs.scope.inactiveFeedsHint",
                "Inactive or paused feeds are disabled. Enable them in Feeds to include them here."
              )}
            </div>
          )}
        </div>
      )
    },
    {
      key: "groups",
      label: (
        <span className="flex items-center gap-1.5" data-testid="scope-tab-groups">
          <Folder className="h-3.5 w-3.5" />
          <span>{t("watchlists:jobs.scope.groups", "Groups")}</span>
          {selectedGroupCount > 0 && (
            <span
              className="rounded-full bg-primary/15 px-1.5 text-xs font-medium text-primary tabular-nums"
              data-testid="scope-count-groups"
            >
              ({selectedGroupCount})
            </span>
          )}
        </span>
      ),
      children: (
        <div className="space-y-1.5">
          <Select
            mode="multiple"
            showSearch
            aria-label={t("watchlists:jobs.scope.selectGroups", "Select groups to include")}
            placeholder={t("watchlists:jobs.scope.selectGroups", "Select groups to include")}
            value={value.groups || []}
            onChange={handleGroupsChange}
            loading={groupsQuery.isFetching}
            className="w-full"
            optionFilterProp="label"
            options={(groupsQuery.data?.items ?? []).map((g) => ({
              label: g.name,
              value: g.id
            }))}
            tagRender={(props) => {
              const group = groupsQuery.data?.items.find((g) => g.id === props.value)
              return (
                <Tag closable={props.closable} onClose={props.onClose} className="mr-1">
                  {group?.name || props.value}
                </Tag>
              )
            }}
          />
          {typeof groupsQuery.data?.total === "number" &&
            groupsQuery.data.total > (groupsQuery.data.items?.length ?? 0) && (
              <div
                className="text-xs text-text-muted"
                data-testid="scope-groups-truncation-notice"
              >
                {t(
                  "watchlists:jobs.scope.showingGroupsOfTotal",
                  "Showing {{shown}} of {{total}} groups.",
                  {
                    shown: groupsQuery.data.items.length,
                    total: groupsQuery.data.total
                  }
                )}
              </div>
            )}
        </div>
      )
    },
    {
      key: "tags",
      label: (
        <span className="flex items-center gap-1.5" data-testid="scope-tab-tags">
          <Tags className="h-3.5 w-3.5" />
          <span>{t("watchlists:jobs.scope.tags", "Tags")}</span>
          {selectedTagCount > 0 && (
            <span
              className="rounded-full bg-primary/15 px-1.5 text-xs font-medium text-primary tabular-nums"
              data-testid="scope-count-tags"
            >
              ({selectedTagCount})
            </span>
          )}
        </span>
      ),
      children: (
        <div className="space-y-1.5">
          <Select
            mode="multiple"
            showSearch
            aria-label={t("watchlists:jobs.scope.selectTags", "Select tags to include")}
            placeholder={t("watchlists:jobs.scope.selectTags", "Select tags to include")}
            value={value.tags || []}
            onChange={handleTagsChange}
            loading={tagsQuery.isFetching}
            className="w-full"
            optionFilterProp="label"
            options={(tagsQuery.data?.items ?? []).map((t) => ({
              label: t.name,
              value: t.name
            }))}
          />
          {typeof tagsQuery.data?.total === "number" &&
            tagsQuery.data.total > (tagsQuery.data.items?.length ?? 0) && (
              <div
                className="text-xs text-text-muted"
                data-testid="scope-tags-truncation-notice"
              >
                {t(
                  "watchlists:jobs.scope.showingTagsOfTotal",
                  "Showing {{shown}} of {{total}} tags.",
                  {
                    shown: tagsQuery.data.items.length,
                    total: tagsQuery.data.total
                  }
                )}
              </div>
            )}
        </div>
      )
    }
  ]

  return (
    <div className="border border-border rounded-lg p-3">
      <Tabs
        activeKey={effectiveActiveMode}
        onChange={handleModeChange}
        items={tabItems}
        size="small"
      />
      <div className="mt-2 space-y-1 text-xs text-text-muted">
        <div>
          {effectiveActiveMode === "all" &&
            t(
              "watchlists:jobs.scope.allWatchlistFeedsHelp",
              "Monitor dynamically tracks all active feeds in this Watchlist."
            )}
          {effectiveActiveMode === "sources" &&
            t("watchlists:jobs.scope.sourcesHelp", "Monitor will fetch directly from selected feeds")}
          {effectiveActiveMode === "groups" &&
            t("watchlists:jobs.scope.groupsHelp", "Monitor will fetch from all feeds in selected groups")}
          {effectiveActiveMode === "tags" &&
            t("watchlists:jobs.scope.tagsHelp", "Monitor will fetch from all feeds with selected tags")}
        </div>
        {effectiveActiveMode !== "all" && (
          <div data-testid="scope-union-explainer">
            {t(
              "watchlists:jobs.scope.unionHelp",
              "Selections across Feeds, Groups, and Tags are combined (OR) — a feed is included if it matches any selection."
            )}
          </div>
        )}
        {resolvedScopeSummary.hasAnySelection && (
          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span
              className="rounded-full bg-primary/15 px-2 py-0.5 font-medium text-primary tabular-nums"
              data-testid="scope-resolved-feed-count"
            >
              {t(
                "watchlists:jobs.scope.resolvedFeedCount",
                "{{count}} unique feeds matched",
                { count: resolvedScopeSummary.uniqueCount }
              )}
            </span>
            {resolvedScopeSummary.pausedCount > 0 && (
              <span
                className="text-warn"
                role="status"
                data-testid="scope-paused-selection-warning"
              >
                {t(
                  "watchlists:jobs.scope.pausedSelectionWarning",
                  "{{count}} matched feed(s) are paused and will be skipped until resumed.",
                  { count: resolvedScopeSummary.pausedCount }
                )}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
