import React, { useState } from "react"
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

type ScopeMode = "sources" | "groups" | "tags"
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

  // Initialize active mode once from initial value; do not yank tabs when user edits selections
  const getInitialMode = (): ScopeMode => {
    if (value.sources?.length) return "sources"
    if (value.groups?.length) return "groups"
    if (value.tags?.length) return "tags"
    return "sources"
  }

  const [activeMode, setActiveMode] = useState<ScopeMode>(getInitialMode)

  const selectedSourceCount = value.sources?.length ?? 0
  const selectedGroupCount = value.groups?.length ?? 0
  const selectedTagCount = value.tags?.length ?? 0
  const inactiveSourcesCount = sources.filter((s) => !s.active).length

  // Handle mode change
  const handleModeChange = (mode: string) => {
    setActiveMode(mode as ScopeMode)
  }

  // Handle source selection
  const handleSourcesChange = (sourceIds: number[]) => {
    onChange({
      ...value,
      sources: sourceIds.length > 0 ? sourceIds : undefined
    })
  }

  // Handle group selection
  const handleGroupsChange = (groupIds: number[]) => {
    onChange({
      ...value,
      groups: groupIds.length > 0 ? groupIds : undefined
    })
  }

  // Handle tag selection
  const handleTagsChange = (tagNames: string[]) => {
    onChange({
      ...value,
      tags: tagNames.length > 0 ? tagNames : undefined
    })
  }

  const tabItems = [
    {
      key: "sources",
      label: (
        <span className="flex items-center gap-1.5" data-testid="scope-tab-sources">
          <Rss className="h-3.5 w-3.5" />
          <span>{t("watchlists:jobs.scope.sources", "Feeds")}</span>
          {selectedSourceCount > 0 && (
            <span
              className="rounded-full bg-primary/15 px-1.5 text-[11px] font-medium text-primary tabular-nums"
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
              Inactive or paused feeds are disabled. Enable them in Feeds to include them here.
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
              className="rounded-full bg-primary/15 px-1.5 text-[11px] font-medium text-primary tabular-nums"
              data-testid="scope-count-groups"
            >
              ({selectedGroupCount})
            </span>
          )}
        </span>
      ),
      children: (
        <Select
          mode="multiple"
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
              className="rounded-full bg-primary/15 px-1.5 text-[11px] font-medium text-primary tabular-nums"
              data-testid="scope-count-tags"
            >
              ({selectedTagCount})
            </span>
          )}
        </span>
      ),
      children: (
        <Select
          mode="multiple"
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
      )
    }
  ]

  return (
    <div className="border border-border rounded-lg p-3">
      <Tabs
        activeKey={activeMode}
        onChange={handleModeChange}
        items={tabItems}
        size="small"
      />
      <div className="mt-2 text-xs text-text-muted">
        {activeMode === "sources" &&
          t("watchlists:jobs.scope.sourcesHelp", "Monitor will fetch directly from selected feeds")}
        {activeMode === "groups" &&
          t("watchlists:jobs.scope.groupsHelp", "Monitor will fetch from all feeds in selected groups")}
        {activeMode === "tags" &&
          t("watchlists:jobs.scope.tagsHelp", "Monitor will fetch from all feeds with selected tags")}
      </div>
    </div>
  )
}
