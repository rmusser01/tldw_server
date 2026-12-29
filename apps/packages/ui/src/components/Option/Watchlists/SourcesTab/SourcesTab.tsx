import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Empty,
  Input,
  Pagination,
  Popover,
  Select,
  Space,
  Switch,
  Table,
  Tooltip
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useAntdModal } from "@/hooks/useAntdModal"
import type { ColumnsType } from "antd/es/table"
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Circle,
  Clock,
  Compass,
  Copy,
  Download,
  Edit2,
  ExternalLink,
  Eye,
  LoaderCircle,
  MoreHorizontal,
  Play,
  Plus,
  RefreshCw,
  Trash2,
  UploadCloud,
  XCircle
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { useUndoNotification } from "@/hooks/useUndoNotification"
import { UndoOutcomeError } from "@/utils/server-error-message"
import { useFetchWatchlistsQuery, useInvalidateWatchlists, useIsCurrentWatchlistsAccount, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { useWatchlistsStore } from "@/store/watchlists"
import {
  checkWatchlistSourcesNow,
  createWatchlistSource,
  deleteWatchlistSource,
  detachWatchlistSource,
  exportOpml,
  fetchWatchlistJobs,
  fetchWatchlistSources,
  fetchWatchlistGroups,
  fetchWatchlistTags,
  getWatchlistSettings,
  getWatchlistSource,
  restoreWatchlistSource,
  updateWatchlistJob,
  updateWatchlistSource
} from "@/services/watchlists"
import type {
  WatchlistGroup,
  WatchlistJob,
  WatchlistSource,
  WatchlistSourceCreate,
  WatchlistTag,
  SourceType
} from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { SourceFormModal } from "./SourceFormModal"
import { GroupsTree } from "./GroupsTree"
import { SourcesBulkImport } from "./SourcesBulkImport"
import { SourceSeenDrawer } from "./SourceSeenDrawer"
import {
  getSourcesTableEmptyDescription,
  shouldShowUnifiedWatchlistsEmptyState
} from "./empty-state"
import {
  normalizeSourceIds,
  shouldConfirmMultiSourceCheck
} from "./check-now-utils"
import { countToggleImpact, summarizeSourceSelection } from "./bulk-action-summary"
import {
  restoreDeletedSources,
  resolveBulkSourceUndoWindow,
  resolveSourceUndoWindowSeconds,
  SOURCE_DELETE_UNDO_WINDOW_SECONDS,
  toSourceRestoreId
} from "./source-undo"
import { Alert } from "@/components/ui/primitives/Alert"
import { Badge } from "@/components/ui/primitives/Badge"
import { tagColorToBadgeVariant } from "../shared/StatusTag"
import {
  SOURCE_STATUS_BADGE,
  getSourceHealthCategory,
  getSourceStatusVisual,
  isSourcePaused,
  type SourceHealthCategory,
  type SourceStatusIconToken
} from "./sourceStatus"
import {
  findActiveSourceUsage,
  findScheduledSourceUsage,
  mapActiveSourceUsage,
  mapScheduledSourceUsage
} from "./source-usage"
import { createWatchlistsUndoScopeChangedError, mapWatchlistsError, toWatchlistsUndoError } from "../shared/watchlists-error"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import { buildClonedWatchlistSourcePayload } from "./clone-utils"

const { Search } = Input

const SOURCE_TYPE_COLORS: Record<SourceType, string> = {
  rss: "blue",
  site: "green",
  forum: "purple"
}
const EMPTY_SOURCES: WatchlistSource[] = []
const EMPTY_GROUPS: WatchlistGroup[] = []
const EMPTY_JOBS: WatchlistJob[] = []
const EMPTY_TAGS: WatchlistTag[] = []
const CATALOG_PARAMS = { page: 1, size: 200 }
const SOURCE_USAGE_LOOKUP_PAGE_SIZE = 200
const SOURCE_USAGE_LOOKUP_MAX_PAGES = 10
const BULK_MOVE_NO_GROUP_VALUE = "__none__"
const SOURCES_ADVANCED_COLUMNS_STORAGE_KEY = "watchlists:sources:advanced-columns:v1"

const readStoredDisclosureState = (key: string): boolean | null => {
  if (typeof window === "undefined") return null
  try {
    const raw = window.localStorage.getItem(key)
    if (raw === "1") return true
    if (raw === "0") return false
  } catch {
    return null
  }
  return null
}

const persistDisclosureState = (key: string, value: boolean): void => {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(key, value ? "1" : "0")
  } catch {
    // Ignore storage persistence failures
  }
}

// The app stylesheet gives every antd Tag the same neutral colours; Badge keeps the meaning.
const renderSourceStatusIcon = (iconToken: SourceStatusIconToken) => {
  if (iconToken === "healthy") return <CheckCircle2 className="h-3.5 w-3.5" aria-hidden />
  if (iconToken === "activity") return <LoaderCircle className="h-3.5 w-3.5" aria-hidden />
  if (iconToken === "attention") return <AlertTriangle className="h-3.5 w-3.5" aria-hidden />
  if (iconToken === "error") return <XCircle className="h-3.5 w-3.5" aria-hidden />
  return <Circle className="h-3.5 w-3.5" aria-hidden />
}

type BulkMoveTargetValue = number | typeof BULK_MOVE_NO_GROUP_VALUE | null

const toNormalizedGroupIds = (source: WatchlistSource): number[] => {
  if (!Array.isArray(source.group_ids)) return []
  return source.group_ids
    .map((groupId) => Number(groupId))
    .filter((groupId) => Number.isFinite(groupId))
}

export const SourcesTab: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const modal = useAntdModal()
  const { showUndoNotification } = useUndoNotification()
  const { isConstrained } = useWatchlistsViewport()

  // Store state
  const sourcesSearch = useWatchlistsStore((s) => s.sourcesSearch)
  const sourcesPage = useWatchlistsStore((s) => s.sourcesPage)
  const sourcesPageSize = useWatchlistsStore((s) => s.sourcesPageSize)
  const selectedGroupId = useWatchlistsStore((s) => s.selectedGroupId)
  const selectedTagName = useWatchlistsStore((s) => s.selectedTagName)
  const sourceFormOpen = useWatchlistsStore((s) => s.sourceFormOpen)
  const sourceFormEditId = useWatchlistsStore((s) => s.sourceFormEditId)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)

  // Store actions
  const setSourcesSearch = useWatchlistsStore((s) => s.setSourcesSearch)
  const setSourcesPage = useWatchlistsStore((s) => s.setSourcesPage)
  const setSourcesPageSize = useWatchlistsStore((s) => s.setSourcesPageSize)
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setSelectedGroupId = useWatchlistsStore((s) => s.setSelectedGroupId)
  const setSelectedTagName = useWatchlistsStore((s) => s.setSelectedTagName)
  const openSourceForm = useWatchlistsStore((s) => s.openSourceForm)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)
  const closeSourceForm = useWatchlistsStore((s) => s.closeSourceForm)
  const openDiscoveryChat = useWatchlistsStore((s) => s.openDiscoveryChat)
  const openStarterLists = useWatchlistsStore((s) => s.openStarterLists)

  // Local state
  const [selectedTypeFilter, setSelectedTypeFilter] = useState<string | null>(
    null
  )
  const [selectedHealthFilter, setSelectedHealthFilter] = useState<SourceHealthCategory | null>(
    null
  )
  const [selectedRowKeys, setSelectedRowKeys] = useState<React.Key[]>([])
  const [bulkWorking, setBulkWorking] = useState(false)
  const [resumingPaused, setResumingPaused] = useState(false)
  const [sourceCloneDraft, setSourceCloneDraft] = useState<WatchlistSourceCreate | null>(null)
  const [bulkMoveTargetValue, setBulkMoveTargetValue] = useState<BulkMoveTargetValue>(null)
  const [checkingSourceIds, setCheckingSourceIds] = useState<number[]>([])
  const [checkingAllFeeds, setCheckingAllFeeds] = useState(false)
  const checkingAllTokenRef = useRef<symbol | null>(null)
  const [attachingSourceIds, setAttachingSourceIds] = useState<number[]>([])
  const attachingSourceIdsRef = useRef<Set<number>>(new Set())
  const [attachingMonitorIds, setAttachingMonitorIds] = useState<number[]>([])
  const attachingMonitorIdsRef = useRef<Set<number>>(new Set())
  const [attachPopoverSourceId, setAttachPopoverSourceId] = useState<number | null>(null)
  const [importOpen, setImportOpen] = useState(false)
  const [seenDrawerSourceId, setSeenDrawerSourceId] = useState<number | null>(null)
  const [feedToolsOpen, setFeedToolsOpen] = useState(false)
  const feedToolsRef = useRef<HTMLDivElement | null>(null)
  const feedToolsTriggerRef = useRef<HTMLButtonElement | null>(null)
  const feedToolsMenuRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (!feedToolsOpen) return
    const handlePointerDown = (event: MouseEvent) => {
      if (feedToolsRef.current && !feedToolsRef.current.contains(event.target as Node)) {
        setFeedToolsOpen(false)
      }
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        setFeedToolsOpen(false)
        feedToolsTriggerRef.current?.focus()
      }
    }
    document.addEventListener("mousedown", handlePointerDown)
    document.addEventListener("keydown", handleKeyDown)
    return () => {
      document.removeEventListener("mousedown", handlePointerDown)
      document.removeEventListener("keydown", handleKeyDown)
    }
  }, [feedToolsOpen])

  const handleFeedToolsMenuKeyDown = useCallback((event: React.KeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(
      feedToolsMenuRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:not([disabled])') ?? []
    )
    if (items.length === 0) return
    const currentIndex = items.findIndex((item) => item === document.activeElement)
    let nextIndex: number | null = null
    if (event.key === "ArrowDown") {
      nextIndex = currentIndex < 0 ? 0 : (currentIndex + 1) % items.length
    } else if (event.key === "ArrowUp") {
      nextIndex = currentIndex < 0 ? items.length - 1 : (currentIndex - 1 + items.length) % items.length
    } else if (event.key === "Home") {
      nextIndex = 0
    } else if (event.key === "End") {
      nextIndex = items.length - 1
    } else if (event.key === "Tab") {
      setFeedToolsOpen(false)
      return
    }
    if (nextIndex == null) return
    event.preventDefault()
    items[nextIndex]?.focus()
  }, [])
  const [showAdvancedColumns, setShowAdvancedColumns] = useState<boolean>(() => {
    const stored = readStoredDisclosureState(SOURCES_ADVANCED_COLUMNS_STORAGE_KEY)
    return stored ?? false
  })
  const invalidateWatchlists = useInvalidateWatchlists()
  const isCurrentAccount = useIsCurrentWatchlistsAccount()
  const fetchWatchlistsQuery = useFetchWatchlistsQuery()
  const refreshSourceCatalog = useCallback(
    () => invalidateWatchlists("sources", "source-seen", "groups", "tags", "job-preview", "overview"),
    [invalidateWatchlists]
  )
  const sourceFilters = {
    watchlist_id: selectedWatchlistId ?? undefined,
    q: sourcesSearch || undefined,
    tags: selectedTagName ? [selectedTagName] : undefined,
    groups: selectedGroupId != null ? [selectedGroupId] : undefined,
    source_type: selectedTypeFilter || undefined,
    health_status: selectedHealthFilter || undefined
  }
  const sourceParams = { ...sourceFilters, page: sourcesPage, size: sourcesPageSize }
  const sourcesQuery = useWatchlistsQuery(
    "sources",
    sourceParams,
    ({ signal }) => fetchWatchlistSources(sourceParams, signal)
  )
  const allFetchedSources = Array.isArray(sourcesQuery.data?.items)
    ? sourcesQuery.data.items
    : EMPTY_SOURCES
  const pausedSources = useMemo(
    () => allFetchedSources.filter(isSourcePaused),
    [allFetchedSources]
  )
  const serverPausedCount =
    typeof sourcesQuery.data?.paused_count === "number"
      ? sourcesQuery.data.paused_count
      : pausedSources.length
  const sources = useMemo(
    () =>
      selectedHealthFilter
        ? allFetchedSources.filter(
            (source) => getSourceHealthCategory(source) === selectedHealthFilter
          )
        : allFetchedSources,
    [allFetchedSources, selectedHealthFilter]
  )
  const sourcesLoading = sourcesQuery.isFetching
  const serverSourcesTotal = sourcesQuery.data?.total ?? allFetchedSources.length
  const sourcesTotal = serverSourcesTotal
  const hasCompleteSourceCatalog = serverSourcesTotal <= allFetchedSources.length

  useEffect(() => {
    if (typeof window === "undefined") return
    const win = window as { __tldwWatchlistsOpenOpmlImport?: boolean }
    if (win.__tldwWatchlistsOpenOpmlImport) {
      delete win.__tldwWatchlistsOpenOpmlImport
      setImportOpen(true)
    }
    const handleOpenOpmlImport = () => {
      delete win.__tldwWatchlistsOpenOpmlImport
      setImportOpen(true)
    }
    window.addEventListener("tldw-watchlists-open-opml-import", handleOpenOpmlImport)
    return () => {
      window.removeEventListener("tldw-watchlists-open-opml-import", handleOpenOpmlImport)
    }
  }, [])
  const sourcesLoadError = sourcesQuery.error
    ? mapWatchlistsError(sourcesQuery.error, {
        t,
        context: t("watchlists:sources.title", "Feeds"),
        fallbackMessage: t("watchlists:sources.fetchError", "Failed to load feeds")
      })
    : null
  const refreshSources = () => void invalidateWatchlists("sources", "source-seen")

  const groupsParams = {
    ...CATALOG_PARAMS,
    watchlist_id: selectedWatchlistId ?? undefined
  }
  const groupsQuery = useWatchlistsQuery("groups", groupsParams, ({ signal }) => fetchWatchlistGroups(groupsParams, signal))
  const groups = Array.isArray(groupsQuery.data?.items) ? groupsQuery.data.items : EMPTY_GROUPS
  const groupsLoading = groupsQuery.isFetching
  const sourceCountsByGroupId = useMemo(() => {
    const serverCounts: Record<number, number> = {}
    let hasServerCounts = false
    groups.forEach((group) => {
      if (typeof group.source_count === "number") {
        serverCounts[group.id] = group.source_count
        hasServerCounts = true
      }
    })
    if (hasServerCounts) return serverCounts
    if (!hasCompleteSourceCatalog) return undefined
    const counts: Record<number, number> = {}
    allFetchedSources.forEach((source) => {
      toNormalizedGroupIds(source).forEach((groupId) => {
        counts[groupId] = (counts[groupId] ?? 0) + 1
      })
    })
    return counts
  }, [allFetchedSources, groups, hasCompleteSourceCatalog])
  const { data: tagsPage } = useWatchlistsQuery("tags", CATALOG_PARAMS, ({ signal }) => fetchWatchlistTags(CATALOG_PARAMS, signal))
  const tags = Array.isArray(tagsPage?.items) ? tagsPage.items : EMPTY_TAGS
  const watchlistJobsParams = {
    watchlist_id: selectedWatchlistId ?? undefined,
    page: 1,
    size: 200
  }
  const watchlistJobsQuery = useWatchlistsQuery(
    "jobs",
    watchlistJobsParams,
    ({ signal }) => fetchWatchlistJobs(watchlistJobsParams, signal),
    { enabled: selectedWatchlistId != null }
  )
  const watchlistJobs = Array.isArray(watchlistJobsQuery.data?.items)
    ? watchlistJobsQuery.data.items
    : EMPTY_JOBS
  const scheduledUsageBySourceId = useMemo(
    () => mapScheduledSourceUsage(watchlistJobs, sources),
    [watchlistJobs, sources]
  )
  const hasActiveScheduledAllFeedsMonitor = useMemo(
    () =>
      watchlistJobs.some(
        (job) =>
          job.active &&
          Boolean(job.schedule_expr?.trim()) &&
          Boolean(job.scope?.all_watchlist_sources)
      ),
    [watchlistJobs]
  )
  const explicitScheduledMonitors = useMemo(
    () =>
      watchlistJobs.filter(
        (job) =>
          job.active &&
          Boolean(job.schedule_expr?.trim()) &&
          !job.scope?.all_watchlist_sources
      ),
    [watchlistJobs]
  )
  const { data: settings } = useWatchlistsQuery("settings", {}, ({ signal }) => getWatchlistSettings(signal))

  const selectedSources = useMemo(
    () => sources.filter((source) => selectedRowKeys.includes(source.id)),
    [sources, selectedRowKeys]
  )
  const selectedSourceIds = useMemo(
    () => selectedSources.map((source) => source.id),
    [selectedSources]
  )
  const selectedSourceSummary = useMemo(
    () => summarizeSourceSelection(selectedSources),
    [selectedSources]
  )
  const hasActiveFilters = useMemo(
    () =>
      Boolean(
        selectedGroupId != null ||
          selectedTagName ||
          selectedTypeFilter ||
          selectedHealthFilter ||
          sourcesSearch.trim().length > 0
      ),
    [selectedGroupId, selectedTagName, selectedTypeFilter, selectedHealthFilter, sourcesSearch]
  )
  const isFilteredWatchlistCheck = selectedWatchlistId != null && hasActiveFilters
  const unifiedEmptyState = shouldShowUnifiedWatchlistsEmptyState({
    groupsCount: groups.length,
    sourcesCount: sources.length,
    hasActiveFilters,
    groupsLoading,
    sourcesLoading
  })
  const tableEmptyDescription = getSourcesTableEmptyDescription(hasActiveFilters)

  useEffect(() => {
    if (selectedRowKeys.length === 0 && bulkMoveTargetValue !== null) {
      setBulkMoveTargetValue(null)
    }
  }, [bulkMoveTargetValue, selectedRowKeys.length])

  useEffect(() => {
    persistDisclosureState(SOURCES_ADVANCED_COLUMNS_STORAGE_KEY, showAdvancedColumns)
  }, [showAdvancedColumns])

  // Handle toggle active
  const handleToggleActive = async (source: WatchlistSource) => {
    try {
      await updateWatchlistSource(source.id, {
        active: !source.active
      })
      void invalidateWatchlists("sources", "source-seen", "job-preview", "overview")
      message.success(
        source.active
          ? t("watchlists:sources.disabled", "Source disabled")
          : t("watchlists:sources.enabled", "Source enabled")
      )
    } catch (err) {
      console.error("Failed to toggle source:", err)
      message.error(t("watchlists:sources.toggleError", "Failed to update source"))
    }
  }

  const loadJobsForSourceUsageCheck = useCallback(() => {
    // Feed deletion affects every Watchlist that uses the feed.
    const params = { size: SOURCE_USAGE_LOOKUP_PAGE_SIZE }
    return fetchWatchlistsQuery("jobs", { ...params, maxPages: SOURCE_USAGE_LOOKUP_MAX_PAGES }, async ({ signal }) => {
      const allJobs = new Map<number, WatchlistJob>()
      for (let page = 1; page <= SOURCE_USAGE_LOOKUP_MAX_PAGES; page += 1) {
        const response = await fetchWatchlistJobs({ ...params, page }, signal)
        for (const job of response.items) allJobs.set(job.id, job)
        if (allJobs.size === response.total && !response.has_more) return Array.from(allJobs.values())
        if (!response.items.length) break
      }
      throw new Error("Incomplete monitor lookup")
    })
  }, [fetchWatchlistsQuery])

  // Handle delete
  const handleDelete = async (sourceId: number) => {
    if (!isCurrentAccount()) return
    const deletedSource = sources.find((source) => source.id === sourceId)
    try {
      const deleteResult = await deleteWatchlistSource(sourceId)
      if (!isCurrentAccount()) return
      void refreshSourceCatalog()
      if (!deletedSource) {
        message.success(t("watchlists:sources.deleted", "Feed deleted"))
        return
      }
      const undoWindowSeconds = resolveSourceUndoWindowSeconds(
        deleteResult?.restore_window_seconds,
        SOURCE_DELETE_UNDO_WINDOW_SECONDS
      )

      showUndoNotification({
        title: t("watchlists:sources.undoDeleteTitle", "Feed deleted"),
        description: t(
          "watchlists:sources.undoDeleteDescription",
          "Undo restores this feed's tags, groups, and active state for {{seconds}} seconds.",
          { seconds: undoWindowSeconds }
        ),
        duration: undoWindowSeconds,
        onUndo: async () => {
          if (!isCurrentAccount()) throw createWatchlistsUndoScopeChangedError()
          try {
            await restoreWatchlistSource(toSourceRestoreId(deletedSource))
          } catch (error) {
            throw toWatchlistsUndoError(error, t, t("watchlists:sources.title", "Feeds"))
          } finally {
            await refreshSourceCatalog()
          }
        }
      })
    } catch (err) {
      console.error("Failed to delete source:", err)
      message.error(t("watchlists:sources.deleteError", "Failed to delete source"))
    }
  }

  const handleDetachFromWatchlist = useCallback(async (source: WatchlistSource) => {
    if (!isCurrentAccount() || selectedWatchlistId == null) return
    const previousWatchlistIds = Array.isArray(source.watchlist_ids) ? [...source.watchlist_ids] : []
    try {
      await detachWatchlistSource(selectedWatchlistId, source.id)
      void refreshSourceCatalog()
      showUndoNotification({
        title: t("watchlists:sources.detachedTitle", "Removed {{name}} from this watchlist", {
          name: source.name
        }),
        description: t(
          "watchlists:sources.detachedDescription",
          "The feed remains active in its other watchlists. Undo re-attaches it here."
        ),
        duration: SOURCE_DELETE_UNDO_WINDOW_SECONDS,
        onUndo: async () => {
          if (!isCurrentAccount()) throw createWatchlistsUndoScopeChangedError()
          await updateWatchlistSource(source.id, {
            watchlist_ids: Array.from(new Set([...previousWatchlistIds, selectedWatchlistId]))
          })
          await refreshSourceCatalog()
        }
      })
    } catch (err) {
      console.error("Failed to detach source from watchlist:", err)
      message.error(t("watchlists:sources.detachError", "Failed to remove feed from this watchlist"))
    }
  }, [isCurrentAccount, message, refreshSourceCatalog, selectedWatchlistId, showUndoNotification, t])

  const requestDeleteConfirmation = useCallback(async (source: WatchlistSource) => {
    let lookupFailed = false
    let activeUsage: Array<{ id: number; name: string }> = []
    try {
      const jobs = await loadJobsForSourceUsageCheck()
      activeUsage = findActiveSourceUsage(jobs, source)
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return
      console.error("Failed to check source usage:", err)
      lookupFailed = true
    }

    if (!isCurrentAccount()) return
    const usageCount = activeUsage.length
    const sharedAcrossWatchlists =
      selectedWatchlistId != null &&
      Array.isArray(source.watchlist_ids) &&
      source.watchlist_ids.length > 1
    let confirmModalRef: { destroy: () => void } | null = null
    confirmModalRef = modal.confirm({
      rootClassName: "watchlists-portal",
      title: sharedAcrossWatchlists
        ? t("watchlists:sources.deleteOrDetachTitle", "Remove or delete shared feed?")
        : usageCount > 0
          ? t("watchlists:sources.deleteConfirmInUseTitle", "Feed is used by active monitors")
          : t("watchlists:sources.deleteConfirm", "Delete this feed?"),
      content:
        !sharedAcrossWatchlists && !lookupFailed && usageCount === 0
          ? t(
              "watchlists:sources.deleteConfirmDescription",
              "You can undo this deletion for {{seconds}} seconds.",
              { seconds: SOURCE_DELETE_UNDO_WINDOW_SECONDS }
            )
          : (
        <div className="space-y-2">
          {sharedAcrossWatchlists && (
            <div className="rounded-md border border-border bg-surface2/60 p-2.5 text-sm">
              <p className="mb-2 text-text">
                {t(
                  "watchlists:sources.sharedAcrossWatchlistsNotice",
                  "This feed belongs to {{count}} watchlists. You can detach it from this watchlist only, or delete it everywhere.",
                  { count: source.watchlist_ids?.length ?? 2 }
                )}
              </p>
              <Button
                size="small"
                type="primary"
                data-testid="watchlists-source-detach-only"
                onClick={() => {
                  confirmModalRef?.destroy()
                  void handleDetachFromWatchlist(source)
                }}
              >
                {t("watchlists:sources.detachFromWatchlist", "Detach from this watchlist")}
              </Button>
            </div>
          )}
          {lookupFailed ? (
            <p>{t("watchlists:sources.deleteUsageLookupError", "Could not verify active monitor usage before deletion.")}</p>
          ) : usageCount > 0 ? (
            <>
              <p>
                {t(
                  "watchlists:sources.deleteConfirmInUseDescription",
                  "This feed is referenced by {{count}} active monitors. Deleting it may break scheduled runs.",
                  {
                    count: usageCount
                  }
                )}
              </p>
              <p className="text-sm text-text-muted">
                {t(
                  "watchlists:sources.deleteConfirmDescription",
                  "You can undo this deletion for {{seconds}} seconds.",
                  { seconds: SOURCE_DELETE_UNDO_WINDOW_SECONDS }
                )}
              </p>
              <ul className="list-disc pl-5">
                {activeUsage.slice(0, 5).map((job) => (
                  <li key={job.id}>{job.name}</li>
                ))}
              </ul>
              {usageCount > 5 && (
                <p className="text-xs text-text-muted">
                  {t(
                    "watchlists:sources.deleteConfirmInUseMore",
                    "+{{count}} more active monitors",
                    {
                      count: usageCount - 5
                    }
                  )}
                </p>
              )}
            </>
          ) : (
            <p>
              {t(
                "watchlists:sources.deleteConfirmDescription",
                "You can undo this deletion for {{seconds}} seconds.",
                { seconds: SOURCE_DELETE_UNDO_WINDOW_SECONDS }
              )}
            </p>
          )}
        </div>
      ),
      okText: sharedAcrossWatchlists
        ? t("watchlists:sources.deleteEverywhere", "Delete everywhere")
        : lookupFailed || usageCount > 0
          ? t("watchlists:sources.deleteConfirmForce", "Delete anyway")
          : t("watchlists:sources.delete", "Delete"),
      cancelText: t("common:cancel", "Cancel"),
      okButtonProps: { danger: true },
      onOk: () => handleDelete(source.id)
    })
  }, [handleDelete, handleDetachFromWatchlist, isCurrentAccount, loadJobsForSourceUsageCheck, selectedWatchlistId, t])

  const handleBulkToggle = async (active: boolean) => {
    if (!isCurrentAccount() || selectedSources.length === 0) return
    const toggledSources = [...selectedSources]
    setBulkWorking(true)
    try {
      const results = await Promise.allSettled(
        toggledSources.map((source) =>
          updateWatchlistSource(source.id, { active })
        )
      )
      let successCount = 0
      const previouslyToggledSources: WatchlistSource[] = []
      results.forEach((result, idx) => {
        if (result.status === "fulfilled") {
          const source = toggledSources[idx]
          previouslyToggledSources.push(source)
          successCount += 1
        }
      })
      const failedCount = toggledSources.length - successCount

      if (successCount > 0) {
        void refreshSourceCatalog()
        showUndoNotification({
          title: t(
            "watchlists:sources.undoBulkToggleTitle",
            "Updated {{count}} feeds",
            { count: successCount }
          ),
          description: t(
            "watchlists:sources.undoBulkToggleDescription",
            "Undo restores previous feed states for {{seconds}} seconds.",
            { seconds: SOURCE_DELETE_UNDO_WINDOW_SECONDS }
          ),
          duration: SOURCE_DELETE_UNDO_WINDOW_SECONDS,
          onUndo: async () => {
            if (!isCurrentAccount()) throw createWatchlistsUndoScopeChangedError()
            const restoreResults = await Promise.allSettled(
              previouslyToggledSources.map((source) =>
                updateWatchlistSource(source.id, { active: source.active })
              )
            )
            let restoredCount = 0
            let restoreFailures = 0
            restoreResults.forEach((result) => {
              if (result.status === "fulfilled") {
                restoredCount += 1
              } else {
                restoreFailures += 1
              }
            })

            await refreshSourceCatalog()
            if (restoreFailures > 0) {
              throw new UndoOutcomeError(
                t(
                  "watchlists:sources.undoBulkTogglePartialError",
                  "{{restored}} restored, {{failed}} failed to restore",
                  {
                    restored: restoredCount,
                    failed: restoreFailures
                  }
                ),
                restoredCount > 0
              )
            }
          }
        })
      }

      if (failedCount > 0) {
        message.warning(
          t(
            "watchlists:sources.bulkUpdatePartial",
            "Updated {{success}} feeds, {{failed}} failed",
            { success: successCount, failed: failedCount }
          )
        )
      }

      if (successCount === 0) {
        message.error(t("watchlists:sources.bulkError", "Bulk update failed"))
      }
    } catch (err) {
      console.error("Bulk update failed:", err)
      message.error(t("watchlists:sources.bulkError", "Bulk update failed"))
    } finally {
      setBulkWorking(false)
      setSelectedRowKeys([])
      setBulkMoveTargetValue(null)
    }
  }

  const handleBulkDelete = async () => {
    if (!isCurrentAccount() || selectedSources.length === 0) return
    const deletedSources = [...selectedSources]
    setBulkWorking(true)
    try {
      const results = await Promise.allSettled(
        deletedSources.map((source) => deleteWatchlistSource(source.id))
      )
      let successCount = 0
      const removedSources: WatchlistSource[] = []
      const successfulDeletePayloads: Array<{ restore_window_seconds?: number | string | null }> = []
      results.forEach((result, idx) => {
        if (result.status === "fulfilled") {
          const removedSource = deletedSources[idx]
          removedSources.push(removedSource)
          successfulDeletePayloads.push(result.value)
          successCount += 1
        }
      })
      const failedCount = deletedSources.length - successCount

      if (successCount > 0) {
        void refreshSourceCatalog()
        const undoWindow = resolveBulkSourceUndoWindow(
          successfulDeletePayloads,
          SOURCE_DELETE_UNDO_WINDOW_SECONDS
        )
        const undoDescription = t(
          "watchlists:sources.undoBulkDeleteDescription",
          "Undo restores deleted feeds, tags, groups, and active states for {{seconds}} seconds.",
          { seconds: undoWindow.seconds }
        )
        const variableWindowHint = undoWindow.hasMixedWindows
          ? ` ${t(
              "watchlists:sources.undoBulkDeleteVariableWindowHint",
              "Some feeds expire sooner; use Undo before this timer ends."
            )}`
          : ""

        showUndoNotification({
          title: t(
            "watchlists:sources.undoBulkDeleteTitle",
            "{{count}} feeds deleted",
            { count: successCount }
          ),
          description: `${undoDescription}${variableWindowHint}`,
          duration: undoWindow.seconds,
          onUndo: async () => {
            if (!isCurrentAccount()) throw createWatchlistsUndoScopeChangedError()
            const restoreSummary = await restoreDeletedSources(
              removedSources,
              restoreWatchlistSource
            )
            await refreshSourceCatalog()
            if (restoreSummary.failed > 0) {
              throw new UndoOutcomeError(
                t(
                  "watchlists:sources.undoBulkRestorePartialError",
                  "{{restored}} restored, {{failed}} failed to restore. Refresh Feeds and retry while the undo timer is active.",
                  {
                    restored: restoreSummary.restored,
                    failed: restoreSummary.failed
                  }
                ),
                restoreSummary.restored > 0
              )
            }
          }
        })
      }

      if (failedCount > 0) {
        message.warning(
          t(
            "watchlists:sources.bulkDeletePartial",
            "Deleted {{success}} feeds, {{failed}} failed",
            { success: successCount, failed: failedCount }
          )
        )
      }

      if (successCount === 0) {
        message.error(t("watchlists:sources.bulkDeleteError", "Bulk delete failed"))
      }
    } catch (err) {
      console.error("Bulk delete failed:", err)
      message.error(t("watchlists:sources.bulkDeleteError", "Bulk delete failed"))
    } finally {
      setBulkWorking(false)
      setSelectedRowKeys([])
      setBulkMoveTargetValue(null)
    }
  }

  const requestBulkToggle = useCallback((active: boolean) => {
    if (selectedSources.length === 0) return
    const impacted = countToggleImpact(selectedSources, active)
    modal.confirm({
      rootClassName: "watchlists-portal",
      title: active
        ? t("watchlists:sources.bulkEnableConfirmTitle", "Enable selected feeds?")
        : t("watchlists:sources.bulkDisableConfirmTitle", "Disable selected feeds?"),
      content: t(
        "watchlists:sources.bulkToggleConfirmDescription",
        "{{total}} selected ({{active}} active, {{inactive}} inactive). {{impacted}} will change state.",
        {
          total: selectedSourceSummary.total,
          active: selectedSourceSummary.active,
          inactive: selectedSourceSummary.inactive,
          impacted
        }
      ),
      okText: active
        ? t("watchlists:sources.bulkEnable", "Enable")
        : t("watchlists:sources.bulkDisable", "Disable"),
      cancelText: t("common:cancel", "Cancel"),
      onOk: () => handleBulkToggle(active)
    })
  }, [selectedSourceSummary, selectedSources, t])

  const requestBulkDelete = useCallback(async () => {
    if (!isCurrentAccount() || selectedSources.length === 0) return

    const selectedIds = selectedSources.map((source) => source.id)
    let lookupFailed = false
    let usageMap = new Map<number, Array<{ id: number; name: string }>>()

    try {
      const jobs = await loadJobsForSourceUsageCheck()
      usageMap = mapActiveSourceUsage(jobs, selectedSources)
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return
      console.error("Failed to check selected source usage:", err)
      lookupFailed = true
    }

    if (!isCurrentAccount()) return
    const impactedSourcesCount = selectedIds.filter((id) => (usageMap.get(id)?.length ?? 0) > 0).length
    const impactedJobs = Array.from(
      new Map(
        selectedIds.flatMap((id) => (usageMap.get(id) || []).map((job) => [job.id, job]))
      ).values()
    )

    modal.confirm({
      rootClassName: "watchlists-portal",
      title: t(
        "watchlists:sources.bulkDeleteConfirmTitle",
        "Delete {{count}} selected feeds?",
        { count: selectedSourceSummary.total }
      ),
      content: (
        <div className="space-y-2">
          <p>
            {t(
              "watchlists:sources.bulkDeleteConfirmDescription",
              "This will delete {{count}} feeds ({{active}} active, {{inactive}} inactive). Undo is available for {{seconds}} seconds.",
              {
                count: selectedSourceSummary.total,
                active: selectedSourceSummary.active,
                inactive: selectedSourceSummary.inactive,
                seconds: SOURCE_DELETE_UNDO_WINDOW_SECONDS
              }
            )}
          </p>
          {lookupFailed && <p role="alert">{t("watchlists:sources.deleteUsageLookupError", "Could not verify active monitor usage before deletion.")}</p>}
          {impactedSourcesCount > 0 && (
            <>
              <p>
                {t(
                  "watchlists:sources.bulkDeleteConfirmInUseSummary",
                  "{{count}} selected feeds are referenced by {{monitors}}.",
                  {
                    count: impactedSourcesCount,
                    monitors: t("watchlists:sources.activeMonitorCount", "{{count}} active monitors", {
                      count: impactedJobs.length
                    })
                  }
                )}
              </p>
              <ul className="list-disc pl-5">
                {impactedJobs.slice(0, 5).map((job) => (
                  <li key={job.id}>{job.name}</li>
                ))}
              </ul>
              {impactedJobs.length > 5 && (
                <p className="text-xs text-text-muted">
                  {t(
                    "watchlists:sources.bulkDeleteConfirmInUseMore",
                    "+{{count}} more active monitors",
                    {
                      count: impactedJobs.length - 5
                    }
                  )}
                </p>
              )}
            </>
          )}
        </div>
      ),
      okText: t("watchlists:sources.bulkDelete", "Delete"),
      cancelText: t("common:cancel", "Cancel"),
      okButtonProps: { danger: true },
      onOk: () => handleBulkDelete()
    })
  }, [handleBulkDelete, isCurrentAccount, loadJobsForSourceUsageCheck, selectedSourceSummary, selectedSources, t])

  const handleBulkMoveToGroup = useCallback(async (targetGroupId: number | null) => {
    if (!isCurrentAccount() || selectedSources.length === 0) return
    const movedSources = [...selectedSources]
    const previousGroupIdsBySourceId = new Map<number, number[]>()
    movedSources.forEach((source) => {
      previousGroupIdsBySourceId.set(source.id, toNormalizedGroupIds(source))
    })

    setBulkWorking(true)
    try {
      const results = await Promise.allSettled(
        movedSources.map((source) =>
          updateWatchlistSource(source.id, {
            group_ids: targetGroupId == null ? [] : [targetGroupId]
          })
        )
      )

      const updatedSources: WatchlistSource[] = []
      let successCount = 0
      results.forEach((result, idx) => {
        if (result.status !== "fulfilled") return
        const source = movedSources[idx]
        updatedSources.push(source)
        successCount += 1
      })
      const failedCount = movedSources.length - successCount

      if (successCount > 0) {
        void refreshSourceCatalog()
        showUndoNotification({
          title: t("watchlists:sources.undoBulkMoveTitle", "Moved {{count}} feeds", {
            count: successCount
          }),
          description: t(
            "watchlists:sources.undoBulkMoveDescription",
            "Undo restores previous group assignments for {{seconds}} seconds.",
            { seconds: SOURCE_DELETE_UNDO_WINDOW_SECONDS }
          ),
          duration: SOURCE_DELETE_UNDO_WINDOW_SECONDS,
          onUndo: async () => {
            if (!isCurrentAccount()) throw createWatchlistsUndoScopeChangedError()
            const restoreResults = await Promise.allSettled(
              updatedSources.map((source) =>
                updateWatchlistSource(source.id, {
                  group_ids: previousGroupIdsBySourceId.get(source.id) || []
                })
              )
            )
            let restoredCount = 0
            let restoreFailures = 0
            restoreResults.forEach((result) => {
              if (result.status === "fulfilled") {
                restoredCount += 1
              } else {
                restoreFailures += 1
              }
            })
            await refreshSourceCatalog()
            if (restoreFailures > 0) {
              throw new UndoOutcomeError(
                t(
                  "watchlists:sources.undoBulkMovePartialError",
                  "{{restored}} restored, {{failed}} failed to restore",
                  {
                    restored: restoredCount,
                    failed: restoreFailures
                  }
                ),
                restoredCount > 0
              )
            }
          }
        })
      }

      if (failedCount > 0) {
        message.warning(
          t(
            "watchlists:sources.bulkMovePartial",
            "Moved {{success}} feeds, {{failed}} failed",
            { success: successCount, failed: failedCount }
          )
        )
      }

      if (successCount === 0) {
        message.error(t("watchlists:sources.bulkMoveError", "Bulk move failed"))
      }
    } catch (err) {
      console.error("Failed to bulk move sources:", err)
      message.error(t("watchlists:sources.bulkMoveError", "Bulk move failed"))
    } finally {
      setBulkWorking(false)
      setSelectedRowKeys([])
      setBulkMoveTargetValue(null)
    }
  }, [isCurrentAccount, refreshSourceCatalog, selectedSources, showUndoNotification, t])

  const requestBulkMoveToGroup = useCallback(() => {
    if (selectedSources.length === 0 || bulkMoveTargetValue == null) return
    const parsedTargetGroupId = bulkMoveTargetValue === BULK_MOVE_NO_GROUP_VALUE
      ? null
      : Number(bulkMoveTargetValue)

    if (parsedTargetGroupId !== null && !Number.isFinite(parsedTargetGroupId)) {
      message.error(t("watchlists:sources.bulkMoveError", "Bulk move failed"))
      return
    }

    const targetGroupName = parsedTargetGroupId == null
      ? t("watchlists:sources.moveTargetNone", "No group")
      : groups.find((group) => group.id === parsedTargetGroupId)?.name ||
        t("watchlists:sources.moveUnknownGroup", "Selected group")

    modal.confirm({
      rootClassName: "watchlists-portal",
      title: t(
        "watchlists:sources.bulkMoveConfirmTitle",
        "Move {{count}} selected feeds?",
        { count: selectedSourceSummary.total }
      ),
      content: t(
        "watchlists:sources.bulkMoveConfirmDescription",
        "Feeds will be assigned to {{group}}.",
        { group: targetGroupName }
      ),
      okText: t("watchlists:sources.bulkMove", "Move"),
      cancelText: t("common:cancel", "Cancel"),
      onOk: () => handleBulkMoveToGroup(parsedTargetGroupId)
    })
  }, [
    bulkMoveTargetValue,
    groups,
    handleBulkMoveToGroup,
    selectedSourceSummary.total,
    selectedSources.length,
    t
  ])

  const executeCheckNow = useCallback(async (sourceIds: number[]) => {
    const normalizedIds = normalizeSourceIds(sourceIds)
    if (!isCurrentAccount() || normalizedIds.length === 0) return

    setCheckingSourceIds((prev) => Array.from(new Set([...prev, ...normalizedIds])))
    try {
      const result =
        selectedWatchlistId != null
          ? await checkWatchlistSourcesNow(normalizedIds, { watchlist_id: selectedWatchlistId })
          : await checkWatchlistSourcesNow(normalizedIds)
      const successCount = typeof result.success === "number"
        ? result.success
        : (Array.isArray(result.items) ? result.items.filter((item) => item.status === "ok").length : 0)
      const failedCount = typeof result.failed === "number"
        ? result.failed
        : Math.max(normalizedIds.length - successCount, 0)
      const viewRunsAction = (
        <Button
          type="link"
          size="small"
          className="px-0"
          onClick={() => setActiveTab("runs")}
        >
          {t("watchlists:sources.viewRuns", "View Runs")}
        </Button>
      )

      if (failedCount === 0) {
        message.success({
          content: (
            <span>
              {t(
                "watchlists:sources.checkNowSuccess",
                "Checked {{count}} sources",
                {
                  count: successCount
                }
              )}{" "}
              {viewRunsAction}
            </span>
          )
        })
      } else if (successCount > 0) {
        message.warning({
          content: (
            <span>
              {t(
                "watchlists:sources.checkNowPartial",
                "Checked {{count}} sources, {{failed}} failed",
                {
                  count: successCount,
                  failed: failedCount
                }
              )}{" "}
              {viewRunsAction}
            </span>
          )
        })
      } else {
        message.error(t("watchlists:sources.checkNowError", "Failed to check selected sources"))
      }

      await invalidateWatchlists("sources", "source-seen", "job-preview", "runs", "items", "outputs", "overview")
    } catch (err) {
      console.error("Failed to check sources now:", err)
      message.error(t("watchlists:sources.checkNowError", "Failed to check selected sources"))
    } finally {
      setCheckingSourceIds((prev) => prev.filter((id) => !normalizedIds.includes(id)))
    }
  }, [invalidateWatchlists, isCurrentAccount, selectedWatchlistId, setActiveTab, t])

  const requestCheckNow = useCallback((sourceIds: number[]) => {
    const normalizedIds = normalizeSourceIds(sourceIds)
    if (normalizedIds.length === 0) return

    if (shouldConfirmMultiSourceCheck(normalizedIds)) {
      modal.confirm({
        rootClassName: "watchlists-portal",
        title: t(
          "watchlists:sources.checkNowMultiConfirmTitle",
          "Check {{count}} sources now?",
          { count: normalizedIds.length }
        ),
        content: t(
          "watchlists:sources.checkNowMultiConfirmDescription",
          "This will manually force a refresh for all selected sources."
        ),
        okText: t("watchlists:sources.checkNow", "Check Now"),
        cancelText: t("common:cancel", "Cancel"),
        onOk: () => executeCheckNow(normalizedIds)
      })
      return
    }

    void executeCheckNow(normalizedIds)
  }, [executeCheckNow, t])

  const executeCheckAllFeeds = useCallback(async () => {
    if (!isCurrentAccount() || checkingAllTokenRef.current) return
    const fallbackActiveIds = normalizeSourceIds(
      allFetchedSources.filter((source) => source.active).map((source) => source.id)
    )
    if (selectedWatchlistId == null && fallbackActiveIds.length === 0) {
      message.info(
        t(
          "watchlists:items.checkFeeds.noActiveFeedsGlobal",
          "No active feeds to check. Enable or add feeds in the Feeds tab."
        )
      )
      return
    }
    const token = Symbol()
    checkingAllTokenRef.current = token
    setCheckingAllFeeds(true)
    try {
      const result =
        selectedWatchlistId != null
          ? await checkWatchlistSourcesNow([], {
              watchlist_id: selectedWatchlistId,
              all_watchlist_sources: true
            })
          : await checkWatchlistSourcesNow(fallbackActiveIds)
      if (!isCurrentAccount() || checkingAllTokenRef.current !== token) return
      const checkedCount =
        typeof result.total === "number"
          ? result.total
          : Array.isArray(result.items)
            ? result.items.length
            : 0
      const ingestedCount = typeof result.ingested === "number" ? result.ingested : 0
      const failedCount = typeof result.failed === "number" ? result.failed : 0
      const successCount =
        typeof result.success === "number"
          ? result.success
          : Math.max(checkedCount - failedCount, 0)
      const viewUpdatesAction = (
        <Button
          type="link"
          size="small"
          className="px-0"
          data-testid="watchlists-sources-view-updates"
          onClick={() => setActiveTab("items")}
        >
          {t("watchlists:sources.viewInUpdates", "View in Updates")}
        </Button>
      )

      if (checkedCount === 0 && failedCount === 0) {
        message.info(
          t(
            "watchlists:items.checkFeeds.noActiveFeeds",
            "No active feeds in this watchlist. Enable or add feeds in the Feeds tab."
          )
        )
      } else if (failedCount === 0) {
        message.success({
          content: (
            <span>
              {ingestedCount > 0
                ? t(
                    "watchlists:items.checkFeeds.successWithNew",
                    "Checked {{count}} feeds · {{ingested}} new updates",
                    { count: checkedCount, ingested: ingestedCount }
                  )
                : t(
                    "watchlists:items.checkFeeds.successUpToDate",
                    "Checked {{count}} feeds · All up to date",
                    { count: checkedCount }
                  )}{" "}
              {viewUpdatesAction}
            </span>
          )
        })
      } else if (successCount > 0) {
        message.warning({
          content: (
            <span>
              {ingestedCount > 0
                ? t(
                    "watchlists:items.checkFeeds.partialWithNew",
                    "Checked {{count}} feeds · {{ingested}} new updates · {{failed}} failed",
                    { count: checkedCount, ingested: ingestedCount, failed: failedCount }
                  )
                : t(
                    "watchlists:items.checkFeeds.partial",
                    "Checked {{count}} feeds · {{failed}} failed",
                    { count: checkedCount, failed: failedCount }
                  )}{" "}
              {viewUpdatesAction}
            </span>
          )
        })
      } else {
        message.error(t("watchlists:sources.checkAllError", "Failed to check feeds"))
      }

      await invalidateWatchlists("sources", "items", "items-counts", "overview")
    } catch (err) {
      console.error("Failed to check all feeds:", err)
      if (isCurrentAccount() && checkingAllTokenRef.current === token) {
        message.error(t("watchlists:sources.checkAllError", "Failed to check feeds"))
      }
    } finally {
      if (checkingAllTokenRef.current === token) {
        checkingAllTokenRef.current = null
        setCheckingAllFeeds(false)
      }
    }
  }, [allFetchedSources, invalidateWatchlists, isCurrentAccount, message, selectedWatchlistId, setActiveTab, t])

  const requestCheckAllFeeds = useCallback(() => {
    if ((!isFilteredWatchlistCheck && serverSourcesTotal === 0) || checkingAllFeeds || checkingAllTokenRef.current) return
    if (isFilteredWatchlistCheck) {
      modal.confirm({
        rootClassName: "watchlists-portal",
        title: t(
          "watchlists:sources.checkAllActiveConfirmTitle",
          "Check all active feeds in this Watchlist now?"
        ),
        content: t(
          "watchlists:sources.checkAllConfirmDescription",
          "This will check every active feed in this Watchlist for new updates."
        ),
        okText: t("watchlists:sources.checkAllFeeds", "Check all feeds"),
        cancelText: t("common:cancel", "Cancel"),
        onOk: () => executeCheckAllFeeds()
      })
      return
    }
    if (serverSourcesTotal > 1) {
      modal.confirm({
        rootClassName: "watchlists-portal",
        title: t(
          "watchlists:sources.checkAllConfirmTitle",
          "Check all {{count}} feeds now?",
          { count: serverSourcesTotal }
        ),
        content: t(
          "watchlists:sources.checkAllConfirmDescription",
          "This will check every active feed in this Watchlist for new updates."
        ),
        okText: t("watchlists:sources.checkAllFeeds", "Check all feeds"),
        cancelText: t("common:cancel", "Cancel"),
        onOk: () => executeCheckAllFeeds()
      })
      return
    }
    void executeCheckAllFeeds()
  }, [checkingAllFeeds, executeCheckAllFeeds, isFilteredWatchlistCheck, modal, serverSourcesTotal, t])

  const handleAttachSourceToMonitor = useCallback(async (
    source: WatchlistSource,
    monitor: WatchlistJob
  ) => {
    if (
      !isCurrentAccount() ||
      attachingSourceIdsRef.current.has(source.id) ||
      attachingMonitorIdsRef.current.has(monitor.id)
    ) return
    attachingSourceIdsRef.current.add(source.id)
    attachingMonitorIdsRef.current.add(monitor.id)
    setAttachingSourceIds((prev) => Array.from(new Set([...prev, source.id])))
    setAttachingMonitorIds((prev) => Array.from(new Set([...prev, monitor.id])))
    try {
      const nextSources = Array.from(new Set([...(monitor.scope?.sources ?? []), source.id]))
      await updateWatchlistJob(monitor.id, {
        scope: { ...monitor.scope, sources: nextSources }
      })
      if (!isCurrentAccount()) return
      setAttachPopoverSourceId((current) => (current === source.id ? null : current))
      message.success(
        t("watchlists:sources.includedInMonitor", "Added {{source}} to {{monitor}}", {
          source: source.name,
          monitor: monitor.name
        })
      )
      await invalidateWatchlists("jobs", "sources", "overview")
    } catch (err) {
      console.error("Failed to attach feed to monitor:", err)
      if (isCurrentAccount()) {
        message.error(t("watchlists:sources.includeInMonitorError", "Failed to add feed to monitor"))
      }
    } finally {
      attachingSourceIdsRef.current.delete(source.id)
      attachingMonitorIdsRef.current.delete(monitor.id)
      setAttachingSourceIds((prev) => prev.filter((id) => id !== source.id))
      setAttachingMonitorIds((prev) => prev.filter((id) => id !== monitor.id))
    }
  }, [invalidateWatchlists, isCurrentAccount, message, t])

  const toggleSourceSelection = useCallback((source: WatchlistSource) => {
    setSelectedRowKeys((previousKeys) => {
      const selectedSet = new Set(previousKeys.map((key) => String(key)))
      const sourceKey = String(source.id)
      if (selectedSet.has(sourceKey)) {
        return previousKeys.filter((key) => String(key) !== sourceKey)
      }
      return [...previousKeys, source.id]
    })
  }, [])

  const handleOpenNewSourceForm = useCallback(() => {
    setSourceCloneDraft(null)
    openSourceForm()
  }, [openSourceForm])

  const handleOpenExistingSourceForm = useCallback((sourceId: number) => {
    setSourceCloneDraft(null)
    openSourceForm(sourceId)
  }, [openSourceForm])

  const handleCloseSourceForm = useCallback(() => {
    setSourceCloneDraft(null)
    closeSourceForm()
  }, [closeSourceForm])

  const handleResumeAllPaused = async () => {
    if (!isCurrentAccount() || serverPausedCount === 0 || resumingPaused) return
    setResumingPaused(true)
    try {
      let targets = [...pausedSources]
      if (!hasCompleteSourceCatalog || targets.length < serverPausedCount) {
        const seen = new Set(targets.map((s) => s.id))
        const pausedFilters = { ...sourceFilters, health_status: "paused" as const }
        for (let page = 1; page <= 5; page += 1) {
          const batch = await fetchWatchlistSources({ ...pausedFilters, page, size: 200 })
          const items = Array.isArray(batch?.items) ? batch.items : []
          items.filter(isSourcePaused).forEach((src) => {
            if (!seen.has(src.id)) {
              seen.add(src.id)
              targets.push(src)
            }
          })
          const batchTotal = typeof batch?.total === "number" ? batch.total : items.length
          if (items.length < 200 || page * 200 >= batchTotal) break
        }
      }
      const results = await Promise.allSettled(
        targets.map((source) => updateWatchlistSource(source.id, { active: true }))
      )
      const succeeded = results.filter((r) => r.status === "fulfilled").length
      const failed = results.length - succeeded
      if (succeeded > 0) {
        void refreshSourceCatalog()
      }
      if (failed === 0) {
        message.success(
          t("watchlists:sources.resumedPausedSuccess", "Resumed {{count}} paused feeds", {
            count: succeeded
          })
        )
      } else if (succeeded > 0) {
        message.warning(
          t(
            "watchlists:sources.resumedPausedPartial",
            "Resumed {{succeeded}} paused feeds, {{failed}} failed",
            { succeeded, failed }
          )
        )
      } else {
        message.error(t("watchlists:sources.toggleError", "Failed to update source"))
      }
    } catch (err) {
      console.error("Failed to resume paused sources:", err)
      message.error(t("watchlists:sources.toggleError", "Failed to update source"))
    } finally {
      setResumingPaused(false)
    }
  }

  // Handle form submit
  const handleFormSubmit = async (
    values: {
      name: string
      url: string
      source_type: SourceType
      tags: string[]
      group_ids?: number[]
      settings?: Record<string, unknown> | null
    }
  ) => {
    if (!isCurrentAccount()) return
    if (sourceFormEditId) {
      await updateWatchlistSource(sourceFormEditId, values)
      message.success(t("watchlists:sources.updated", "Source updated"))
    } else {
      const created = await createWatchlistSource({
        ...values,
        ...(sourceCloneDraft
          ? {
              active: false,
              group_ids: values.group_ids ?? sourceCloneDraft.group_ids,
              watchlist_id: sourceCloneDraft.watchlist_id ?? selectedWatchlistId ?? undefined
            }
          : {
              watchlist_id: selectedWatchlistId ?? undefined
            })
      })
      if (!isCurrentAccount()) return
      const createdIsUnscheduled =
        !sourceCloneDraft &&
        watchlistJobsQuery.isSuccess &&
        findScheduledSourceUsage(watchlistJobs, {
          id: typeof created?.id === "number" ? created.id : -1,
          group_ids: Array.isArray(created?.group_ids)
            ? created.group_ids
            : values.group_ids ?? [],
          tags: Array.isArray(created?.tags) ? created.tags : values.tags ?? [],
          watchlist_ids: Array.isArray(created?.watchlist_ids)
            ? created.watchlist_ids
            : selectedWatchlistId != null
              ? [selectedWatchlistId]
              : undefined
        }).length === 0
      message.success(
        sourceCloneDraft
          ? t(
              "watchlists:sources.cloneSuccess",
              "Feed cloned as an inactive copy. Review and enable it when ready."
            )
          : createdIsUnscheduled
            ? t("watchlists:sources.createdNotScheduled", "Added · Not on a schedule yet")
            : t("watchlists:sources.created", "Source created")
      )
    }
    handleCloseSourceForm()
    void refreshSourceCatalog()
  }

  const handleExport = async () => {
    try {
      const opml = await exportOpml({
        tag: selectedTagName ? [selectedTagName] : undefined,
        group: selectedGroupId ? [selectedGroupId] : undefined,
        type: selectedTypeFilter || undefined,
        watchlist_id: selectedWatchlistId ?? undefined
      })
      const blob = new Blob([opml], { type: "application/xml" })
      const url = URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = `watchlists_sources_${Date.now()}.opml`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
      message.success(t("watchlists:sources.exported", "OPML exported"))
    } catch (err) {
      console.error("Failed to export OPML:", err)
      message.error(t("watchlists:sources.exportError", "Failed to export OPML"))
    }
  }

  const handleCloneSource = (source: WatchlistSource) => {
    setSourceCloneDraft(buildClonedWatchlistSourcePayload(source, selectedWatchlistId))
    openSourceForm()
  }

  // Get source for editing (fetch by ID if not in current paginated slice)
  const localEditingSource = sourceFormEditId
    ? allFetchedSources.find((s) => s.id === sourceFormEditId)
    : undefined
  const needsSourceDetail = Boolean(sourceFormOpen && sourceFormEditId != null && !localEditingSource)
  const editingSourceQuery = useWatchlistsQuery(
    "sources",
    { sourceId: sourceFormEditId },
    () =>
      sourceFormEditId == null || typeof getWatchlistSource !== "function"
        ? Promise.resolve(null)
        : getWatchlistSource(sourceFormEditId),
    { enabled: needsSourceDetail }
  )
  const editingSource = localEditingSource ?? editingSourceQuery.data ?? undefined
  const editSourceLoadError =
    needsSourceDetail && editingSourceQuery.error
      ? mapWatchlistsError(editingSourceQuery.error, {
          t,
          context: t("watchlists:sources.title", "Feeds"),
          fallbackMessage: t("watchlists:sources.fetchError", "Failed to load feeds")
        })
      : null
  const sourceFormInitialValues = editingSource ?? sourceCloneDraft ?? undefined
  const sourceFormMode = sourceFormEditId ? "edit" : "create"

  // Table columns
  const tagsColumn: ColumnsType<WatchlistSource>[number] = {
    title: t("watchlists:sources.columns.tags", "Tags"),
    dataIndex: "tags",
    key: "tags",
    width: 200,
    render: (tags: string[]) => (
      <div className="flex flex-wrap gap-1">
        {tags.slice(0, 3).map((tag) => (
          <Badge key={tag} variant="secondary" size="sm">
            {tag}
          </Badge>
        ))}
        {tags.length > 3 && (
          <Badge variant="secondary" size="sm">+{tags.length - 3}</Badge>
        )}
      </div>
    )
  }

  const columns: ColumnsType<WatchlistSource> = [
    {
      title: t("watchlists:sources.columns.name", "Name"),
      dataIndex: "name",
      key: "name",
      render: (name: string, record) => {
        const safeUrl = safeExternalUrl(record.url)
        return (
        <div className="space-y-0.5">
          <div className="flex items-center gap-2">
            <span className="font-medium">{name}</span>
            {safeUrl && (
              <Tooltip title={record.url}>
                <a
                  href={safeUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  aria-label={t(
                    "watchlists:accessibilityHardening.source.openWebsite",
                    "Open feed website: {{name}}",
                    { name: record.name }
                  )}
                  className="inline-flex min-h-6 min-w-6 items-center justify-center text-text-subtle hover:text-text-muted"
                  onClick={(e) => e.stopPropagation()}
                >
                  <ExternalLink className="h-3.5 w-3.5" aria-hidden />
                </a>
              </Tooltip>
            )}
          </div>
          {!showAdvancedColumns && (
            <div className="text-xs text-text-muted" data-testid={`source-compact-summary-${record.id}`}>
              {t(
                "watchlists:sources.compactSummary",
                "{{groups}} • {{tags}}",
                {
                  groups: t("watchlists:sources.groupCount", "{{count}} groups", {
                    count: toNormalizedGroupIds(record).length
                  }),
                  tags: t("watchlists:sources.tagCount", "{{count}} tags", { count: (record.tags || []).length })
                }
              )}
            </div>
          )}
        </div>
        )
      }
    },
    {
      title: t("watchlists:sources.columns.type", "Type"),
      dataIndex: "source_type",
      key: "source_type",
      width: 80,
      render: (type: SourceType) => (
        <Badge variant={tagColorToBadgeVariant(SOURCE_TYPE_COLORS[type])} size="sm">
          {type.toUpperCase()}
        </Badge>
      )
    },
    {
      title: t("watchlists:sources.columns.status", "Status"),
      key: "status",
      width: 240,
      render: (_, record) => renderSourceStatus(record)
    },
    {
      title: t("watchlists:sources.columns.lastScraped", "Last checked"),
      dataIndex: "last_scraped_at",
      key: "last_scraped_at",
      width: 150,
      render: (date: string | null, record) => {
        const checkNowLoading = checkingSourceIds.includes(record.id)
        const checkNowTooltip = t(
          "watchlists:accessibilityHardening.source.checkNow",
          "Check now: {{name}}",
          { name: record.name }
        )

        return (
          <div className="flex items-center gap-1.5">
            {date ? (
              <span className="text-sm text-text-muted">
                {formatRelativeTime(date, t)}
              </span>
            ) : (
              <span className="text-sm text-text-subtle">
                {t("watchlists:sources.never", "Never")}
              </span>
            )}
            <Tooltip title={checkNowTooltip}>
              <Button
                type="text"
                size="small"
                shape="circle"
                icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden />}
                loading={checkNowLoading}
                aria-label={checkNowTooltip}
                onClick={(event) => {
                  event.stopPropagation()
                  requestCheckNow([record.id])
                }}
              />
            </Tooltip>
          </div>
        )
      }
    },
    {
      title: t("watchlists:sources.columns.active", "Active"),
      dataIndex: "active",
      key: "active",
      width: 120,
      align: "center",
      render: (active: boolean, record) => (
        <span className="inline-flex items-center gap-2">
          <Switch
            checked={active}
            size="small"
            aria-label={t("watchlists:accessibilityHardening.source.toggleActive", "Toggle active: {{name}}", { name: record.name })}
            onChange={() => handleToggleActive(record)}
          />
          <span className="text-xs text-text-muted">
            {active
              ? t("common:enabled", "Enabled")
              : t("common:disabled", "Disabled")}
          </span>
        </span>
      )
    },
    {
      title: t("watchlists:sources.columns.actions", "Actions"),
      key: "actions",
      width: 140,
      align: "center",
      render: (_, record) => (
        <Space size="small">
          <Tooltip title={t("common:edit", "Edit")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:accessibilityHardening.source.edit", "Edit feed: {{name}}", { name: record.name })}
              icon={<Edit2 className="h-4 w-4" aria-hidden />}
              onClick={() => handleOpenExistingSourceForm(record.id)}
            />
          </Tooltip>
          <Tooltip title={t("watchlists:sources.seenInfo", "Feed health")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:accessibilityHardening.source.openHealth", "Open feed health: {{name}}", { name: record.name })}
              icon={<Eye className="h-4 w-4" aria-hidden />}
              onClick={() => setSeenDrawerSourceId(record.id)}
            />
          </Tooltip>
          <Tooltip title={t("watchlists:sources.clone", "Clone")}>
            <Button
              type="text"
              size="small"
              aria-label={t("watchlists:sources.cloneFeedAria", "Clone {{name}}", { name: record.name })}
              icon={<Copy className="h-4 w-4" />}
              onClick={() => handleCloneSource(record)}
            />
          </Tooltip>
          <Tooltip title={t("common:delete", "Delete")}>
            <Button
              type="text"
              size="small"
              danger
              aria-label={t("watchlists:accessibilityHardening.source.delete", "Delete feed: {{name}}", { name: record.name })}
              icon={<Trash2 className="h-4 w-4" aria-hidden />}
              onClick={() => void requestDeleteConfirmation(record)}
            />
          </Tooltip>
        </Space>
      )
    }
  ]

  const tableColumns = showAdvancedColumns
    ? [columns[0], columns[1], columns[2], tagsColumn, columns[3], columns[4], columns[5]]
    : columns

  const renderSourceStatus = (source: WatchlistSource) => {
    const statusVisual = getSourceStatusVisual(source.status, source.active, t)
    const deferUntil = source.defer_until
    const consecutiveNotModified = source.consec_not_modified ?? 0
    const hasBackoff = source.active && typeof deferUntil === "string" && Date.parse(deferUntil) > Date.now()

    return (
      <div className="flex flex-wrap items-center gap-1">
        <Badge variant={SOURCE_STATUS_BADGE[statusVisual.color]}>
          <span className="inline-flex items-center gap-1">
            {renderSourceStatusIcon(statusVisual.iconToken)}
            <span>{statusVisual.label}</span>
          </span>
        </Badge>
        {consecutiveNotModified >= 5 && (
          <Badge variant="secondary" size="sm">
            {t("watchlists:sources.unchangedChecks", "No new items in {{count}} checks", {
              count: consecutiveNotModified
            })}
          </Badge>
        )}
        {hasBackoff && (
          <Tooltip title={new Date(deferUntil).toLocaleString()}>
            <span className="inline-flex">
              <Badge variant="warning" size="sm">
                {t("watchlists:sources.nextCheck", "Next check {{time}}", {
                  time: formatRelativeTime(deferUntil, t, { compact: true })
                })}
              </Badge>
            </span>
          </Tooltip>
        )}
        {isSourcePaused(source) && (
          <Button
            size="small"
            aria-label={t("watchlists:sources.resumeAria", "Resume feed: {{name}}", { name: source.name })}
            onClick={() => void handleToggleActive(source)}
          >
            {t("watchlists:sources.resume", "Resume feed")}
          </Button>
        )}
        {watchlistJobsQuery.isSuccess &&
          source.active &&
          (scheduledUsageBySourceId.get(source.id)?.length ?? 0) === 0 && (
            <>
              <Badge
                variant="warning"
                size="sm"
                data-testid={`watchlists-source-not-scheduled-${source.id}`}
              >
                <span className="inline-flex items-center gap-1">
                  <Clock className="h-3 w-3" aria-hidden />
                  <span>{t("watchlists:sources.notScheduled", "Not scheduled")}</span>
                </span>
              </Badge>
              {explicitScheduledMonitors.length === 1 ? (() => {
                const targetMonitor = explicitScheduledMonitors[0]
                const isAttachBusy =
                  attachingSourceIds.includes(source.id) ||
                  attachingMonitorIds.includes(targetMonitor.id)
                return (
                  <Button
                    size="small"
                    loading={isAttachBusy}
                    disabled={isAttachBusy}
                    data-testid={`watchlists-source-include-monitor-${source.id}`}
                    onClick={() => void handleAttachSourceToMonitor(source, targetMonitor)}
                  >
                    {t("watchlists:sources.includeInMonitor", "Include in monitor")}
                  </Button>
                )
              })() : explicitScheduledMonitors.length > 1 ? (
                <Popover
                  rootClassName="watchlists-portal"
                  trigger="click"
                  open={attachPopoverSourceId === source.id}
                  onOpenChange={(open) => setAttachPopoverSourceId(open ? source.id : null)}
                  content={
                    <div className="flex min-w-44 flex-col gap-1">
                      {explicitScheduledMonitors.map((monitor) => {
                        const isMonitorBusy =
                          attachingSourceIds.includes(source.id) ||
                          attachingMonitorIds.includes(monitor.id)
                        return (
                          <Button
                            key={monitor.id}
                            type="text"
                            size="small"
                            block
                            className="justify-start"
                            loading={isMonitorBusy}
                            disabled={isMonitorBusy}
                            onClick={() => void handleAttachSourceToMonitor(source, monitor)}
                          >
                            {monitor.name}
                          </Button>
                        )
                      })}
                    </div>
                  }
                >
                  <Button
                    size="small"
                    loading={attachingSourceIds.includes(source.id)}
                    data-testid={`watchlists-source-include-monitor-${source.id}`}
                  >
                    {t("watchlists:sources.includeInMonitor", "Include in monitor")}
                  </Button>
                </Popover>
              ) : (
                <Button
                  size="small"
                  data-testid={`watchlists-source-setup-schedule-${source.id}`}
                  onClick={() => {
                    setActiveTab("jobs")
                    openJobForm()
                  }}
                >
                  {t("watchlists:sources.setUpSchedule", "Set up schedule")}
                </Button>
              )}
            </>
          )}
      </div>
    )
  }

  const clearAllSourceFilters = useCallback(() => {
    setSelectedGroupId(null)
    setSelectedTagName(null)
    setSelectedTypeFilter(null)
    setSelectedHealthFilter(null)
    setSourcesSearch("")
    setSourcesPage(1)
  }, [setSelectedGroupId, setSelectedTagName, setSourcesPage, setSourcesSearch])

  const renderSourcesEmptyState = () => (
    <Empty
      image={Empty.PRESENTED_IMAGE_SIMPLE}
      description={t(
        hasActiveFilters
          ? "watchlists:sources.emptyTableFiltered"
          : "watchlists:sources.emptyTableDescription",
        tableEmptyDescription
      )}
    >
      {hasActiveFilters ? (
        <Button size="small" onClick={clearAllSourceFilters}>
          {t("watchlists:jobs.clearFilters", "Clear filters")}
        </Button>
      ) : (
        <Button type="primary" size="small" onClick={handleOpenNewSourceForm}>
          {t("watchlists:sources.addFeed", "Add Feed")}
        </Button>
      )}
    </Empty>
  )

  const renderConstrainedSourceList = () => (
    <div className="space-y-3" data-testid="watchlists-sources-constrained-list">
      {!sourcesLoading && (!Array.isArray(sources) || sources.length === 0) ? (
        <div className="rounded-lg border border-border bg-surface p-4">
          {renderSourcesEmptyState()}
        </div>
      ) : null}
      {(Array.isArray(sources) ? sources : []).map((source) => {
        const groupCount = toNormalizedGroupIds(source).length
        const sourceTags = Array.isArray(source.tags) ? source.tags : []
        const checkNowLoading = checkingSourceIds.includes(source.id)
        const isSelected = selectedRowKeys.some((key) => String(key) === String(source.id))
        const sourceSafeUrl = safeExternalUrl(source.url)
        const sourceWebsiteLabel = t(
          "watchlists:accessibilityHardening.source.openWebsite",
          "Open feed website: {{name}}",
          { name: source.name }
        )

        return (
          <article
            key={source.id}
            className="rounded-lg border border-border bg-surface p-3"
            data-testid={`watchlists-source-card-${source.id}`}
          >
            <div className="flex items-start justify-between gap-3">
              <label
                htmlFor={`watchlists-source-select-${source.id}`}
                className="flex min-w-0 items-start gap-3"
              >
                <input
                  id={`watchlists-source-select-${source.id}`}
                  type="checkbox"
                  className="mt-1 h-4 w-4 shrink-0"
                  checked={isSelected}
                  aria-label={t("watchlists:sources.selectSourceAria", "Select {{name}}", { name: source.name })}
                  onChange={() => toggleSourceSelection(source)}
                />
                <span className="min-w-0">
                  <span className="block truncate font-medium text-text">{source.name}</span>
                </span>
              </label>
              <Badge
                variant={tagColorToBadgeVariant(SOURCE_TYPE_COLORS[source.source_type])}
                size="sm"
                className="shrink-0"
              >
                {source.source_type.toUpperCase()}
              </Badge>
            </div>
            {sourceSafeUrl ? (
              <a
                href={sourceSafeUrl}
                target="_blank"
                rel="noopener noreferrer"
                aria-label={sourceWebsiteLabel}
                className="mt-1 inline-flex min-h-11 items-center gap-1 text-xs text-text-muted hover:text-primary"
                onClick={(event) => event.stopPropagation()}
              >
                {sourceWebsiteLabel}
                <ExternalLink className="h-3.5 w-3.5" aria-hidden />
              </a>
            ) : null}

            <div className="mt-3 flex flex-wrap gap-1.5">
              {sourceTags.slice(0, 4).map((tag) => (
                <Badge key={tag} variant="secondary" size="sm">{tag}</Badge>
              ))}
              {sourceTags.length > 4 ? <Badge variant="secondary" size="sm">+{sourceTags.length - 4}</Badge> : null}
              <Badge variant="secondary" size="sm">
                {t("watchlists:sources.groupCount", "{{count}} groups", { count: groupCount })}
              </Badge>
            </div>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
              {renderSourceStatus(source)}
              <span className="text-xs text-text-muted">
                {source.last_scraped_at
                  ? formatRelativeTime(source.last_scraped_at, t)
                  : t("watchlists:sources.never", "Never")}
              </span>
            </div>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
              <span className="inline-flex items-center gap-2">
                <Switch
                  checked={source.active}
                  size="small"
                  aria-label={t("watchlists:accessibilityHardening.source.toggleActive", "Toggle active: {{name}}", { name: source.name })}
                  onChange={() => handleToggleActive(source)}
                />
                <span className="text-xs text-text-muted">
                  {source.active ? t("common:enabled", "Enabled") : t("common:disabled", "Disabled")}
                </span>
              </span>
              <Space size="small">
                <Button
                  type="text"
                  size="small"
                  className="min-h-11 min-w-11"
                  aria-label={t("watchlists:accessibilityHardening.source.checkNow", "Check now: {{name}}", { name: source.name })}
                  icon={<RefreshCw className="h-4 w-4" aria-hidden />}
                  loading={checkNowLoading}
                  onClick={() => requestCheckNow([source.id])}
                />
                <Button
                  type="text"
                  size="small"
                  className="min-h-11 min-w-11"
                  aria-label={t("watchlists:accessibilityHardening.source.openHealth", "Open feed health: {{name}}", { name: source.name })}
                  icon={<Eye className="h-4 w-4" aria-hidden />}
                  onClick={() => setSeenDrawerSourceId(source.id)}
                />
                <Button
                  type="text"
                  size="small"
                  className="min-h-11 min-w-11"
                  aria-label={t("watchlists:sources.cloneFeedAria", "Clone {{name}}", { name: source.name })}
                  icon={<Copy className="h-4 w-4" />}
                  onClick={() => handleCloneSource(source)}
                />
                <Button
                  type="text"
                  size="small"
                  className="min-h-11 min-w-11"
                  aria-label={t("watchlists:accessibilityHardening.source.edit", "Edit feed: {{name}}", { name: source.name })}
                  icon={<Edit2 className="h-4 w-4" aria-hidden />}
                  onClick={() => handleOpenExistingSourceForm(source.id)}
                />
                <Button
                  type="text"
                  size="small"
                  className="min-h-11 min-w-11"
                  danger
                  aria-label={t("watchlists:accessibilityHardening.source.delete", "Delete feed: {{name}}", { name: source.name })}
                  icon={<Trash2 className="h-4 w-4" aria-hidden />}
                  onClick={() => void requestDeleteConfirmation(source)}
                />
              </Space>
            </div>
          </article>
        )
      })}
      <div className="text-xs text-text-subtle">
        {t("watchlists:sources.totalItems", "{{total}} sources", { total: sourcesTotal, count: sourcesTotal })}
      </div>
      {sourcesTotal > sourcesPageSize && (
        <Pagination
          current={sourcesPage}
          pageSize={sourcesPageSize}
          total={sourcesTotal}
          showSizeChanger
          showTotal={(total) => t("watchlists:sources.totalItems", "{{total}} sources", { total, count: total })}
          onChange={(page, pageSize) => {
            setSourcesPage(page)
            if (pageSize !== sourcesPageSize) {
              setSourcesPageSize(pageSize)
            }
          }}
        />
      )}
    </div>
  )

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="w-64 max-w-full">
            <Search
              placeholder={t("watchlists:sources.searchPlaceholder", "Search sources...")}
              value={sourcesSearch}
              onChange={(e) => setSourcesSearch(e.target.value)}
              onSearch={refreshSources}
              allowClear
            />
          </div>
          <Select
            aria-label={t("watchlists:sources.filterByTag", "Filter by tag")}
            placeholder={t("watchlists:sources.filterByTag", "Filter by tag")}
            value={selectedTagName}
            onChange={setSelectedTagName}
            allowClear
            className="w-40"
            options={(Array.isArray(tags) ? tags : []).map((tag) => ({
              label: tag.name,
              value: tag.name
            }))}
          />
          <Select
            aria-label={t("watchlists:sources.filterByType", "Filter by type")}
            placeholder={t("watchlists:sources.filterByType", "Filter by type")}
            value={selectedTypeFilter}
            onChange={(value) => {
              setSelectedTypeFilter(value)
              setSourcesPage(1)
            }}
            allowClear
            className="w-36"
            options={[
              { label: t("watchlists:sources.types.rss", "RSS"), value: "rss" },
              { label: t("watchlists:sources.types.site", "Site"), value: "site" },
              { label: t("watchlists:sources.types.forum", "Forum"), value: "forum" }
            ]}
          />
          <Select
            aria-label={t("watchlists:sources.filterByStatus", "Filter by status")}
            placeholder={t("watchlists:sources.allStatuses", "All statuses")}
            value={selectedHealthFilter}
            onChange={(value) => {
              setSelectedHealthFilter((value as SourceHealthCategory | null) ?? null)
              setSourcesPage(1)
            }}
            allowClear
            className="w-40"
            data-testid="watchlists-sources-health-filter"
            options={[
              { label: t("watchlists:sources.healthOptions.healthy", "Healthy"), value: "healthy" },
              { label: t("watchlists:sources.healthOptions.paused", "Paused"), value: "paused" },
              { label: t("watchlists:sources.healthOptions.error", "Error / Backoff"), value: "error" },
              { label: t("watchlists:sources.healthOptions.inactive", "Inactive"), value: "inactive" }
            ]}
          />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {serverPausedCount > 0 && (
            <Button
              icon={<Play className="h-4 w-4" />}
              loading={resumingPaused}
              onClick={() => void handleResumeAllPaused()}
              data-testid="watchlists-sources-resume-paused"
            >
              {t("watchlists:sources.resumePausedCount", "Resume paused ({{count}})", {
                count: serverPausedCount
              })}
            </Button>
          )}
          <Button
            icon={<RefreshCw className="h-4 w-4" aria-hidden />}
            loading={checkingAllFeeds}
            disabled={(!isFilteredWatchlistCheck && serverSourcesTotal === 0) || checkingAllFeeds}
            onClick={requestCheckAllFeeds}
            data-testid="watchlists-sources-check-all"
          >
            {t("watchlists:sources.checkAllFeeds", "Check all feeds")}
          </Button>
          <Button
            icon={<BookOpen className="h-4 w-4" />}
            onClick={openStarterLists}
            data-testid="watchlists-sources-starter-lists"
          >
            {t("watchlists:starterLists.toolbarButton", "Starter Packs")}
          </Button>
          <Tooltip title={t("watchlists:sources.importTooltip", "Import feeds from an OPML file (standard RSS reader export format)")}>
            <Button
              icon={<UploadCloud className="h-4 w-4" />}
              onClick={() => setImportOpen(true)}
            >
              {t("watchlists:sources.import", "Import OPML")}
            </Button>
          </Tooltip>
          <div ref={feedToolsRef} className="relative">
            <Button
              ref={feedToolsTriggerRef}
              icon={<MoreHorizontal className="h-4 w-4" aria-hidden />}
              aria-label={t("watchlists:sources.feedTools", "Feed tools")}
              aria-haspopup="menu"
              aria-expanded={feedToolsOpen}
              data-testid="watchlists-sources-tools-menu"
              onClick={() => setFeedToolsOpen((open) => !open)}
              onKeyDown={(event) => {
                if (event.key === "ArrowDown") {
                  event.preventDefault()
                  setFeedToolsOpen(true)
                  requestAnimationFrame(() => {
                    feedToolsMenuRef.current
                      ?.querySelector<HTMLElement>('[role="menuitem"]:not([disabled])')
                      ?.focus()
                  })
                }
              }}
            >
              {t("watchlists:sources.feedTools", "Feed tools")}
            </Button>
            {feedToolsOpen && (
              <div
                ref={feedToolsMenuRef}
                role="menu"
                aria-label={t("watchlists:sources.feedTools", "Feed tools")}
                data-testid="watchlists-sources-tools-popover"
                onKeyDown={handleFeedToolsMenuKeyDown}
                className="absolute end-0 top-full z-30 mt-1 flex w-56 flex-col gap-1 rounded-lg border border-border bg-surface p-1.5 shadow-lg"
              >
                <Button
                  type="text"
                  role="menuitem"
                  block
                  className="justify-start"
                  icon={<Compass className="h-4 w-4" />}
                  data-testid="watchlists-sources-discover-ai"
                  onClick={() => {
                    setFeedToolsOpen(false)
                    openDiscoveryChat()
                  }}
                >
                  {t("watchlists:discoveryChat.discoverWithAi", "Discover with AI")}
                </Button>
                <Button
                  type="text"
                  role="menuitem"
                  block
                  className="justify-start"
                  icon={<RefreshCw className="h-4 w-4" />}
                  onClick={() => {
                    setFeedToolsOpen(false)
                    refreshSources()
                  }}
                  loading={sourcesLoading}
                >
                  {t("watchlists:sources.reloadList", "Reload list")}
                </Button>
                <Button
                  type="text"
                  role="menuitem"
                  block
                  className="justify-start"
                  icon={<Download className="h-4 w-4" />}
                  onClick={() => {
                    setFeedToolsOpen(false)
                    void handleExport()
                  }}
                >
                  {t("watchlists:sources.export", "Export OPML")}
                </Button>
                <Button
                  type="text"
                  role="menuitem"
                  block
                  className="justify-start"
                  data-testid="watchlists-sources-advanced-toggle"
                  onClick={() => {
                    setShowAdvancedColumns((previous) => !previous)
                    setFeedToolsOpen(false)
                  }}
                >
                  {showAdvancedColumns
                    ? t("watchlists:sources.hideAdvancedDetails", "Hide advanced details")
                    : t("watchlists:sources.showAdvancedDetails", "Show advanced details")}
                </Button>
              </div>
            )}
          </div>
          <Button
            type="primary"
            icon={<Plus className="h-4 w-4" />}
            onClick={handleOpenNewSourceForm}
          >
            {t("watchlists:sources.addFeed", "Add Feed")}
          </Button>
        </div>
      </div>

      {sourcesLoadError && (
        <Alert
          variant={sourcesLoadError.severity === "error" ? "error" : "warning"}
          title={sourcesLoadError.title}
          action={{
            label: t("watchlists:errors.retry", "Retry"),
            onClick: () => void sourcesQuery.refetch(),
            loading: sourcesLoading
          }}
        >
          {sourcesLoadError.description}
        </Alert>
      )}

      {needsSourceDetail && !editingSource && (
        <Alert
          variant={editSourceLoadError ? (editSourceLoadError.severity === "error" ? "error" : "warning") : "info"}
          title={editSourceLoadError?.title ?? t("common:loading.title", "Loading…")}
          action={
            editSourceLoadError
              ? {
                  label: t("watchlists:errors.retry", "Retry"),
                  onClick: () => void editingSourceQuery.refetch(),
                  loading: editingSourceQuery.isFetching
                }
              : undefined
          }
          secondaryAction={{
            label: t("common:cancel", "Cancel"),
            onClick: handleCloseSourceForm
          }}
        >
          {editSourceLoadError?.description}
        </Alert>
      )}

      {selectedRowKeys.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg border border-dashed border-border p-3 text-sm">
          <span className="text-text-muted">
            {t("watchlists:sources.selectedCount", "{{count}} selected", { count: selectedRowKeys.length })}
          </span>
          <Button
            size="small"
            icon={<RefreshCw className="h-3.5 w-3.5" />}
            aria-label={t(
              "watchlists:sources.checkNowSelectedTooltip",
              "Check now for {{count}} selected sources",
              { count: selectedSourceIds.length }
            )}
            onClick={() => requestCheckNow(selectedSourceIds)}
            loading={selectedSourceIds.some((id) => checkingSourceIds.includes(id))}
            disabled={bulkWorking}
          >
            {t("watchlists:sources.checkNow", "Check Now")}
          </Button>
          <Button size="small" onClick={() => requestBulkToggle(true)} loading={bulkWorking}>
            {t("watchlists:sources.bulkEnable", "Enable")}
          </Button>
          <Button size="small" onClick={() => requestBulkToggle(false)} loading={bulkWorking}>
            {t("watchlists:sources.bulkDisable", "Disable")}
          </Button>
          <Select
            size="small"
            allowClear
            className="w-52"
            aria-label={t("watchlists:sources.moveSelectGroup", "Move to group")}
            placeholder={t("watchlists:sources.moveSelectGroup", "Move to group")}
            value={bulkMoveTargetValue}
            onChange={(value) => setBulkMoveTargetValue((value as BulkMoveTargetValue) ?? null)}
            options={[
              {
                value: BULK_MOVE_NO_GROUP_VALUE,
                label: t("watchlists:sources.moveTargetNone", "No group")
              },
              ...(Array.isArray(groups) ? groups : []).map((group) => ({
                value: group.id,
                label: group.name
              }))
            ]}
            disabled={bulkWorking}
          />
          <Button
            size="small"
            onClick={requestBulkMoveToGroup}
            loading={bulkWorking}
            disabled={bulkMoveTargetValue == null}
          >
            {t("watchlists:sources.bulkMove", "Move")}
          </Button>
          <Button size="small" danger loading={bulkWorking} onClick={() => void requestBulkDelete()}>
            {t("watchlists:sources.bulkDelete", "Delete")}
          </Button>
          <Button size="small" onClick={() => setSelectedRowKeys([])}>
            {t("common:clear", "Clear")}
          </Button>
        </div>
      )}

      {unifiedEmptyState ? (
        <div className="rounded-lg border border-dashed border-border bg-surface p-8">
          <Empty
            description={
              <div className="space-y-2">
                <p className="text-text-muted">
                  {t("watchlists:sources.emptyInitialTitle", "No feeds yet")}
                </p>
                <p className="text-sm text-text-subtle">
                  {t(
                    "watchlists:sources.emptyInitialDescription",
                    "Add a feed, or import the feeds you already follow."
                  )}
                </p>
              </div>
            }
          >
            <Space orientation="vertical" align="center" size="middle">
              <Space wrap className="justify-center">
                <Button
                  type="primary"
                  size="large"
                  icon={<Plus className="h-4 w-4" />}
                  onClick={handleOpenNewSourceForm}
                >
                  {t("watchlists:sources.addFeed", "Add Feed")}
                </Button>
                <Button
                  size="large"
                  icon={<BookOpen className="h-4 w-4" />}
                  onClick={openStarterLists}
                  data-testid="watchlists-sources-empty-starter-lists"
                >
                  {t("watchlists:starterLists.emptyStateButton", "Browse starter packs")}
                </Button>
                <Button
                  size="large"
                  icon={<Compass className="h-4 w-4" />}
                  onClick={openDiscoveryChat}
                  data-testid="watchlists-sources-empty-discover-ai"
                >
                  {t("watchlists:discoveryChat.discoverWithAi", "Discover with AI")}
                </Button>
                <Tooltip title={t("watchlists:sources.importTooltip", "Import feeds from an OPML file (standard RSS reader export format)")}>
                  <Button
                    size="large"
                    icon={<UploadCloud className="h-4 w-4" />}
                    onClick={() => setImportOpen(true)}
                  >
                    {t("watchlists:sources.import", "Import OPML")}
                  </Button>
                </Tooltip>
              </Space>
              <Button
                type="link"
                onClick={() => {
                  if (typeof window !== "undefined") {
                    ;(window as { __tldwWatchlistsOpenBriefingSetup?: boolean }).__tldwWatchlistsOpenBriefingSetup = true
                    window.dispatchEvent(new Event("tldw-watchlists-open-briefing-setup"))
                  }
                  setActiveTab("overview")
                }}
              >
                {t("watchlists:sources.setUpBriefingCta", "Or set up a briefing in one go")}
              </Button>
            </Space>
          </Empty>
        </div>
      ) : (
        <div className={`flex flex-col gap-4 ${groups.length > 0 ? "xl:flex-row" : ""}`}>
          <div className={groups.length > 0 ? "w-full shrink-0 xl:w-56" : "w-full"}>
            <GroupsTree
              groups={groups}
              selectedGroupId={selectedGroupId}
              loading={groupsLoading}
              sourceCountsByGroupId={sourceCountsByGroupId}
              onSelect={setSelectedGroupId}
              onRefresh={() => void refreshSourceCatalog()}
            />
          </div>

          <div className="min-w-0 flex-1 overflow-x-auto">
            {isConstrained ? (
              renderConstrainedSourceList()
            ) : (
              <Table
                dataSource={Array.isArray(sources) ? sources : []}
                columns={tableColumns}
                rowKey="id"
                aria-label={t("watchlists:sources.tableAria", "Feeds table")}
                loading={sourcesLoading}
                locale={{
                  emptyText: renderSourcesEmptyState()
                }}
                rowSelection={{
                  selectedRowKeys,
                  onChange: setSelectedRowKeys,
                  getCheckboxProps: (record): { disabled?: boolean } & React.AriaAttributes => ({
                    "aria-label": t("watchlists:sources.selectSourceAria", "Select {{name}}", { name: record.name })
                  }),
                  getTitleCheckboxProps: () => ({
                    "aria-label": t("watchlists:sources.selectAllAria", "Select all feeds on this page")
                  })
                }}
                pagination={{
                  current: sourcesPage,
                  pageSize: sourcesPageSize,
                  total: sourcesTotal,
                  showSizeChanger: true,
                  showTotal: (total) =>
                    t("watchlists:sources.totalItems", "{{total}} sources", { total, count: total }),
                  onChange: (page, pageSize) => {
                    setSourcesPage(page)
                    if (pageSize !== sourcesPageSize) {
                      setSourcesPageSize(pageSize)
                    }
                  }
                }}
                size="middle"
                className="min-w-[44rem]"
              />
            )}
          </div>
        </div>
      )}

      <SourceFormModal
        open={sourceFormOpen && (sourceFormEditId == null || Boolean(editingSource))}
        onClose={handleCloseSourceForm}
        onSubmit={handleFormSubmit}
        initialValues={sourceFormInitialValues}
        mode={sourceFormMode}
        existingTags={(Array.isArray(tags) ? tags : []).map((t) => t.name)}
        groups={groups}
        forumsEnabled={Boolean(settings?.forums_enabled)}
      />

      <SourcesBulkImport
        open={importOpen}
        onClose={() => setImportOpen(false)}
        groups={groups}
        tags={tags}
        defaultGroupId={selectedGroupId}
        watchlistId={selectedWatchlistId}
        onImported={() => {
          void refreshSourceCatalog()
          if (watchlistJobsQuery.isSuccess && !hasActiveScheduledAllFeedsMonitor) {
            message.info(
              t("watchlists:sources.createdNotScheduled", "Added · Not on a schedule yet")
            )
          }
        }}
      />

      <SourceSeenDrawer
        open={seenDrawerSourceId !== null}
        onClose={() => setSeenDrawerSourceId(null)}
        sourceId={seenDrawerSourceId}
        source={allFetchedSources.find((s) => s.id === seenDrawerSourceId)}
        onResume={(source) => void handleToggleActive(source)}
        onEdit={(id) => {
          setSeenDrawerSourceId(null)
          handleOpenExistingSourceForm(id)
        }}
      />
    </div>
  )
}
