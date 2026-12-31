import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  Button,
  Checkbox,
  Drawer,
  Empty,
  Input,
  Modal,
  Pagination,
  Select,
  Segmented,
  Space,
  Spin,
  Tooltip
} from "antd"
import { useAntdModal } from "@/hooks/useAntdModal"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { createPortal } from "react-dom"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import type { InputRef } from "antd"
import { useVirtualizer } from "@tanstack/react-virtual"
import { sanitizeWatchlistArticleHtml } from "./article-html-sanitize"
import { ItemsBulkBar } from "./ItemsBulkBar"
import { ItemsListRow } from "./ItemsListRow"
import { ItemsReaderPane } from "./ItemsReaderPane"
import { ItemsSidebar } from "./ItemsSidebar"
import { useItemsKeyboardNav } from "./useItemsKeyboardNav"
import {
  Bell,
  Bookmark,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Inbox,
  Keyboard,
  Layers,
  RefreshCw,
  SlidersHorizontal,
  Sun
} from "lucide-react"
import { useTranslation } from "react-i18next"
import type { TFunction } from "i18next"
import {
  batchUpdateScrapedItems,
  createWatchlistItemView,
  fetchWatchlists,
  deleteWatchlistItemView,
  checkWatchlistSourcesNow,
  fetchScrapedItemSmartCounts,
  fetchItemStories,
  fetchScrapedItems,
  fetchWatchlistGroups,
  fetchWatchlistItemViews,
  fetchWatchlistRuns,
  fetchWatchlistSources,
  saveWatchlistItemToReadingList,
  updateWatchlistItemView,
  updateScrapedItem
} from "@/services/watchlists"
import {
  canUseReader,
  readerUnavailable,
  runReaderAction,
  useReaderRefresh
} from "../shared/ReaderActions"
import { useWatchlistsOwnerSignal } from "../shared/WatchlistsOwnerBoundary"
import { ReaderUpgrade } from "./ReaderUpgrade"
import { SmartFolderReader } from "./SmartFolderReader"
import type { FetchItemsParams } from "@/services/watchlists"
import { Alert, Badge, type BadgeVariant } from "@/components/ui/primitives"
import {
  useCancelWatchlistsQuery,
  useInvalidateWatchlists,
  useSetWatchlistsQueryData,
  useWatchlistsAccountGeneration,
  useWatchlistsQuery
} from "@/hooks/useWatchlistsQuery"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { ReplacementReportNotice } from "../shared/ReplacementReportNotice"
import { useWatchlistsStore } from "@/store/watchlists"
import type {
  ScrapedItem,
  ScrapedItemAlertSummary,
  ReaderAction,
  WatchlistContentAlertSeverity,
  WatchlistGroup,
  WatchlistItemSavedView,
  WatchlistItemSavedViewFilters,
  WatchlistRun,
  WatchlistSource
} from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { openExternalUrl } from "@/utils/safe-external-url"
import {
  ITEMS_GROUP_STORIES_STORAGE_KEY,
  arrangeByStory,
  buildServerItemViewCreatePayload,
  buildDefaultItemsViewPresets,
  DEFAULT_ITEMS_SORT_MODE,
  extractImageUrl,
  filterSourcesForReader,
  getInitialSourceRenderCount,
  getNextSourceRenderCount,
  ITEM_PAGE_SIZE_OPTIONS,
  isSystemItemsViewPresetId,
  loadPersistedItemsSortMode,
  loadPersistedItemPageSize,
  loadPersistedItemsViewPresets,
  normalizeReaderSortMode,
  orderSourcesForReader,
  persistItemsSortMode,
  persistItemPageSize,
  persistItemsViewPresets,
  provisionItemsViewPresets,
  type PersistedItemsViewPreset,
  type ReaderSortMode,
  resolveSelectedItemId,
  shouldExpandSourceRenderWindow,
  SOURCE_LIST_INITIAL_RENDER_COUNT,
  SOURCE_LOAD_MAX_ITEMS,
  SOURCE_LOAD_PAGE_SIZE,
  SYSTEM_ITEMS_VIEW_PRESET_IDS,
  stripHtmlToText,
  toServerItemSortMode
} from "./items-utils"
import { ReportBuilderDrawer } from "../OutputsTab/ReportBuilderDrawer"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"

import { useNavigate } from "react-router-dom"
import {
  type WatchlistChatHandoffPayload,
  type WatchlistChatArticle,
  dispatchWatchlistChatHandoff,
  getWatchlistChatTotalChars,
  stripHtmlForChatContext,
  WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD
} from "@/services/tldw/watchlist-chat-handoff"
import { isEditableTarget } from "@/utils/editable-target"

const { Search } = Input

type ReaderStatusFilter = "all" | "ingested" | "error" | "filtered" | "duplicate"
type SmartFeedFilter = "all" | "today" | "todayUnread" | "unread" | "reviewed" | "needsReview" | "queued" | "alertMatches"
type BatchReviewScope = "selected" | "page" | "allFiltered"
type BatchReviewPhase = "running" | "complete" | "partial" | "failed"
type ItemsViewPreset = Omit<PersistedItemsViewPreset, "smartFilter" | "statusFilter" | "sortMode"> & {
  smartFilter: SmartFeedFilter
  statusFilter: ReaderStatusFilter
  sortMode: ReaderSortMode
  serverId?: number
  serverView?: WatchlistItemSavedView
}
const SHORTCUTS_HINT_DISMISSED_STORAGE_KEY = "watchlists:items:shortcuts-hint-dismissed"
const UNDO_TOAST_TIMEOUT_MS = 8000
const DESCRIPTION_ROWS_STORAGE_KEY = "watchlists:items:description-rows"
const SAVED_READING_LIST_STORAGE_KEY = "watchlists:items:saved-reading-list"
const DEFAULT_DESCRIPTION_ROWS = 2
const DESCRIPTION_ROW_OPTIONS = [2, 3, 4, 5].map((value) => ({ value, label: String(value) }))
const MAX_PERSISTED_SAVED_IDS = 500
const EMPTY_SOURCES: WatchlistSource[] = []
const EMPTY_GROUPS: WatchlistGroup[] = []
const EMPTY_RUNS: WatchlistRun[] = []
const EMPTY_ITEMS: ScrapedItem[] = []
const EMPTY_STORIES: number[][] = []
const EMPTY_SMART_COUNTS: Record<SmartFeedFilter, number> = {
  all: 0,
  today: 0,
  todayUnread: 0,
  unread: 0,
  reviewed: 0,
  needsReview: 0,
  queued: 0,
  alertMatches: 0
}
const ITEMS_POLL_INTERVAL_MS = 30_000

interface BatchReviewProgress {
  scope: BatchReviewScope
  phase: BatchReviewPhase
  isRunning: boolean
  total: number
  processed: number
  succeeded: number
  failed: number
  action: ReaderAction
  failedItemIds: string[]
}

const needsAction = (item: ScrapedItem, action: ReaderAction): item is ScrapedItem & { uid: string } => {
  if (!canUseReader(item)) return false
  if (action === "review") return !item.reviewed
  if (action === "unreview") return item.reviewed
  // Explicit read intent also applies to automatic clearances and to linked articles.
  return true
}

// Older servers lack UIDs. Their rows remain selectable for chat and reports only.
const selectionKey = (item: ScrapedItem) => item.uid ? "uid:" + item.uid : "id:" + item.id

const normalizeSmartFilter = (value: string): SmartFeedFilter => {
  if (value === "today_unread") return "todayUnread"
  if (value === "alerted") return "alertMatches"
  if (
    value === "today" ||
    value === "todayUnread" ||
    value === "unread" ||
    value === "reviewed" ||
    value === "needsReview" ||
    value === "queued" ||
    value === "alertMatches"
  ) {
    return value
  }
  return "all"
}

const normalizeStatusFilter = (value: string): ReaderStatusFilter => {
  if (
    value === "ingested" ||
    value === "error" ||
    value === "filtered" ||
    value === "duplicate"
  ) {
    return value
  }
  return "all"
}

const toReaderSortModeFromServer = (value: string | null | undefined): ReaderSortMode => {
  if (value === "created_asc" || value === "published_asc") return "oldest"
  if (value === "unread_first") return "unreadFirst"
  if (value === "alert_severity_desc") return "alertSeverity"
  return DEFAULT_ITEMS_SORT_MODE
}

const getSmartFilterFromServerFilters = (
  filters: WatchlistItemSavedViewFilters
): SmartFeedFilter => {
  if (filters.smart_filter) return normalizeSmartFilter(filters.smart_filter)
  if (filters.has_alert) return "alertMatches"
  if (filters.queued_for_briefing) return "queued"
  if (filters.reviewed === true) return "reviewed"
  if (filters.reviewed === false) return "needsReview"
  return "all"
}

const toItemsViewPresetFromServer = (view: WatchlistItemSavedView): ItemsViewPreset => ({
  id: `server-${view.id}`,
  serverId: view.id,
  serverView: view,
  reviewed: view.filters.reviewed,
  name: view.name,
  sourceId: typeof view.filters.source_id === "number" ? view.filters.source_id : null,
  groupId: typeof view.filters.group_id === "number" ? view.filters.group_id : null,
  smartFilter: getSmartFilterFromServerFilters(view.filters),
  statusFilter: normalizeStatusFilter(String(view.filters.status || "all")),
  sortMode: toReaderSortModeFromServer(view.sort),
  searchQuery: String(view.filters.q || view.filters.search || "")
})

const makeCurrentViewPreset = (
  name: string,
  sourceId: number | null,
  groupId: number | null,
  smartFilter: SmartFeedFilter,
  statusFilter: ReaderStatusFilter,
  sortMode: ReaderSortMode,
  searchQuery: string
): PersistedItemsViewPreset => ({
  id: "current",
  name,
  sourceId,
  groupId: sourceId == null ? groupId : null,
  smartFilter,
  statusFilter,
  sortMode,
  searchQuery
})

const severityRank: Record<WatchlistContentAlertSeverity, number> = {
  info: 0,
  low: 1,
  medium: 2,
  high: 3,
  critical: 4
}

const severityBadgeVariant = (
  severity: WatchlistContentAlertSeverity | null | undefined
): BadgeVariant => {
  if (severity === "critical" || severity === "high") return "danger"
  if (severity === "medium") return "warning"
  if (severity === "low") return "info"
  return "secondary"
}

const getItemStatusBadge = (
  status: string,
  t: TFunction
): { label: string; variant: BadgeVariant } | null => {
  if (status === "error") {
    return {
      label: t("watchlists:items.filters.error", "Summary only"),
      variant: "warning"
    }
  }
  if (status === "filtered") {
    return {
      label: t("watchlists:items.filters.filtered", "Filtered out"),
      variant: "secondary"
    }
  }
  if (status === "duplicate") {
    return {
      label: t("watchlists:items.filters.duplicate", "Duplicate"),
      variant: "secondary"
    }
  }
  if (status === "ignored") {
    return {
      label: t("watchlists:items.filters.ignored", "Ignored"),
      variant: "secondary"
    }
  }
  return null
}

const formatSeverityLabel = (
  severity: WatchlistContentAlertSeverity | null | undefined
): string => {
  if (!severity) return "Alert"
  return severity.charAt(0).toUpperCase() + severity.slice(1)
}

const getHighestSeverity = (
  summary: ScrapedItemAlertSummary | null | undefined
): WatchlistContentAlertSeverity | null => {
  if (!summary) return null
  if (summary.highest_severity) return summary.highest_severity
  return (summary.severities || []).reduce<WatchlistContentAlertSeverity | null>(
    (highest, severity) => {
      if (!highest) return severity
      return severityRank[severity] > severityRank[highest] ? severity : highest
    },
    null
  )
}

const hasAlertSummary = (summary: ScrapedItemAlertSummary | null | undefined): boolean =>
  Boolean(summary && Number(summary.total || 0) > 0)

const formatAlertSummaryLabel = (
  summary: ScrapedItemAlertSummary | null | undefined
): string => {
  const severity = getHighestSeverity(summary)
  const prefix = formatSeverityLabel(severity)
  return `${prefix} alert match`
}

const startOfTodayIso = (): string => {
  const now = new Date()
  now.setHours(0, 0, 0, 0)
  return now.toISOString()
}

const renderItemTimestamp = (item: ScrapedItem, t: TFunction) => {
  if (item.published_at) return formatRelativeTime(item.published_at, t)
  return formatRelativeTime(item.created_at, t)
}

const loadPersistedSavedIds = (): number[] => {
  if (typeof window === "undefined") return []
  try {
    const raw = window.localStorage.getItem(SAVED_READING_LIST_STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.filter((id): id is number => typeof id === "number" && Number.isFinite(id))
  } catch {
    return []
  }
}

const persistSavedIds = (ids: number[]) => {
  if (typeof window === "undefined") return
  try {
    window.localStorage.setItem(
      SAVED_READING_LIST_STORAGE_KEY,
      JSON.stringify(ids.slice(-MAX_PERSISTED_SAVED_IDS))
    )
  } catch {
    // Ignore storage write errors (private browsing, quota, etc.)
  }
}

const isLikelyHtml = (value: string): boolean => /<\/?[a-z][\s\S]*>/i.test(value)

const formatReaderDate = (value: string | null | undefined): string => {
  if (!value) return ""
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return ""
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit"
  }).format(parsed)
}

const getDomain = (url: string | null | undefined): string | null => {
  if (!url) return null
  try {
    return new URL(url).hostname
  } catch {
    return null
  }
}

// Ant Select renders its option list in a portal; keys there belong to the select.
const isShortcutBlockedTarget = (target: EventTarget | null): boolean =>
  isEditableTarget(target) ||
  (target instanceof Element && target.closest(".ant-select-dropdown") !== null)

/** The pipeline marks an item "error" when only the feed's own summary could be kept. */
const isSummaryOnly = (item: ScrapedItem): boolean => String(item.status) === "error"

const itemRowId = (itemId: number): string => `watchlists-item-row-${itemId}`

const useSafeNavigate = () => {
  try {
    return useNavigate()
  } catch {
    return null
  }
}

export const ItemsTab = ({ globalOnly = false }: { globalOnly?: boolean }) => {
  const invalidateWatchlists = useInvalidateWatchlists()
  // A folder decision can change a cached source page while its query is disabled.
  const refreshReader = useCallback(() => {
    void invalidateWatchlists("items", "items-counts", "overview")
  }, [invalidateWatchlists])
  useReaderRefresh(refreshReader)
  const [upgradeVersion, setUpgradeVersion] = useState(0)
  const onUpgrade = useCallback(() => {
    // Capabilities are withheld until the last historical link is resolved.
    setUpgradeVersion((version) => version + 1)
    refreshReader()
  }, [refreshReader])

  return (
    <SmartFolderReader globalOnly={globalOnly} upgradeVersion={upgradeVersion}>
      {(context, editing) => (
        <>
          {!globalOnly && <SourceReader active={context.kind === "source"} editing={editing} onUpgrade={onUpgrade} />}
          {(context.kind === "all" || (context.kind === "folder" && context.returnTo === "all")) && (
            <SourceReader allSources active={context.kind === "all"} editing={editing} onUpgrade={onUpgrade} />
          )}
        </>
      )}
    </SmartFolderReader>
  )
}

// Global searches have no Saved View and cannot overwrite the current Watchlist's criteria.
function useReaderFilter<T>(global: boolean, initial: T, source: T, update: (value: T) => void) {
  const [value, setValue] = useState<T>(initial)
  return global ? [value, setValue] as const : [source, update] as const
}

const SourceReader = ({ active, editing, allSources = false, onUpgrade }: {
  active: boolean; editing: boolean; allSources?: boolean; onUpgrade: () => void
}) => {
  const owner = useWatchlistsOwnerSignal()
  const [todaySince, setTodaySince] = useState(startOfTodayIso)
  useEffect(() => {
    const next = new Date()
    next.setHours(24, 0, 0, 0)
    const refresh = () => setTodaySince(startOfTodayIso())
    const timer = window.setTimeout(refresh, Math.max(1, next.getTime() - Date.now()))
    document.addEventListener("visibilitychange", refresh)
    return () => {
      window.clearTimeout(timer)
      document.removeEventListener("visibilitychange", refresh)
    }
  }, [todaySince])
  const navigate = useSafeNavigate()
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const modal = useAntdModal()
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setAlertsFilter = useWatchlistsStore((s) => s.setAlertsFilter)
  const openSourceForm = useWatchlistsStore((s) => s.openSourceForm)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)
  const openRunDetail = useWatchlistsStore((s) => s.openRunDetail)
  const setRunsJobFilter = useWatchlistsStore((s) => s.setRunsJobFilter)
  const setRunsStatusFilter = useWatchlistsStore((s) => s.setRunsStatusFilter)
  const setOutputsJobFilter = useWatchlistsStore((s) => s.setOutputsJobFilter)
  const setOutputsRunFilter = useWatchlistsStore((s) => s.setOutputsRunFilter)
  const selectedRunId = useWatchlistsStore((s) => allSources ? null : s.selectedRunId)
  const storeSelectedItemId = useWatchlistsStore((s) => allSources ? null : s.itemsSelectedItemId)
  const setStoreSelectedItemId = useWatchlistsStore((s) => s.setItemsSelectedItemId)
  const [selectedSourceId, setStoreSelectedSourceId] = useReaderFilter(allSources, null,
    useWatchlistsStore((s) => s.itemsSelectedSourceId), useWatchlistsStore((s) => s.setItemsSelectedSourceId))
  const [statusFilterState, setStoreStatusFilter] = useReaderFilter(allSources, "all",
    useWatchlistsStore((s) => s.itemsStatusFilter), useWatchlistsStore((s) => s.setItemsStatusFilter))
  const [smartFilterState, setStoreSmartFilter] = useReaderFilter(allSources, "all",
    useWatchlistsStore((s) => s.itemsSmartFilter), useWatchlistsStore((s) => s.setItemsSmartFilter))
  const [itemsSearch, setStoreItemsSearch] = useReaderFilter(allSources, "",
    useWatchlistsStore((s) => s.itemsSearchQuery), useWatchlistsStore((s) => s.setItemsSearchQuery))
  const selectedWatchlistId = useWatchlistsStore((s) => allSources ? null : s.selectedWatchlistId)
  const savedView = useWatchlistsStore((s) =>
    !allSources && s.itemsSavedView?.watchlist_id === s.selectedWatchlistId ? s.itemsSavedView : null
  )
  const setSavedView = useWatchlistsStore((s) => s.setItemsSavedView)
  const savedReviewFilter = savedView?.filters.reviewed

  const invalidateWatchlists = useInvalidateWatchlists()
  const setWatchlistsQueryData = useSetWatchlistsQueryData()
  const cancelWatchlistsQuery = useCancelWatchlistsQuery()
  const [selectedGroupId, setSelectedGroupId] = useState<number | null>(savedView?.filters.group_id ?? null)
  const [showHiddenNoise, setShowHiddenNoise] = useState(false)
  const [pipelineFiltersOpen, setPipelineFiltersOpen] = useState(false)
  const [collapsedStories, setCollapsedStories] = useState<Record<number, boolean>>({})
  const [mobileReaderOpen, setMobileReaderOpen] = useState(false)
  const [savingToReadingListId, setSavingToReadingListId] = useState<number | null>(null)
  const [savedToReadingListIds, setSavedToReadingListIds] = useState<number[]>(loadPersistedSavedIds)
  const [savingToNotesId, setSavingToNotesId] = useState<number | null>(null)
  const [savedToNotesIds, setSavedToNotesIds] = useState<number[]>([])
  const [undoBatch, setUndoBatch] = useState<{
    ids: string[]
    action: "review" | "unreview"
    messageText: string
  } | null>(null)
  const [undoingBatch, setUndoingBatch] = useState(false)
  const [sourceSearch, setSourceSearch] = useState("")
  const accountGeneration = useWatchlistsAccountGeneration()
  // Restore the incoming report handoff once. Subscribing here would feed our own
  // setReportSelection writes back into the live items query on every refresh.
  const [handoff] = useState(() => {
    const selection = useWatchlistsStore.getState().reportSelection
    return !allSources && selection?.generation === accountGeneration ? selection : null
  })
  const [queueRunFilter, setQueueRunFilter] = useState<number | null>(() => handoff ? handoff.queueRun : savedView ? savedView.filters.run_id ?? null : selectedRunId)
  const [visibleSourceCount, setVisibleSourceCount] = useState(SOURCE_LIST_INITIAL_RENDER_COUNT)
  const [selectedItemId, setSelectedItemId] = useState<number | null>(null)
  const [descriptionRows, setDescriptionRows] = useState(() => {
    try {
      const saved = Number(window.localStorage.getItem(DESCRIPTION_ROWS_STORAGE_KEY))
      if (DESCRIPTION_ROW_OPTIONS.some(({ value }) => value === saved)) return saved
    } catch {
      // The display setting also works when browser storage is unavailable.
    }
    return DEFAULT_DESCRIPTION_ROWS
  })
  const [itemsPage, setItemsPage] = useState(() => handoff?.page ?? 1)
  const [itemsPageSize, setItemsPageSize] = useState<number>(() =>
    loadPersistedItemPageSize(
      typeof window !== "undefined" ? window.localStorage : undefined
    )
  )
  const [sortMode, setSortMode] = useState<ReaderSortMode>(() =>
    savedView ? toReaderSortModeFromServer(savedView.sort) : loadPersistedItemsSortMode(
      typeof window !== "undefined" ? window.localStorage : undefined
    )
  )
  const [groupStories, setGroupStories] = useState(() => {
    if (typeof window === "undefined") return false
    try {
      return window.localStorage.getItem(ITEMS_GROUP_STORIES_STORAGE_KEY) === "1"
    } catch {
      return false
    }
  })
  const [updatingItemId, setUpdatingItemId] = useState<number | null>(null)
  const setAlertSeed = useWatchlistsStore((s) => s.setAlertSeed)
  const [report, setReport] = useState<{ runId: number, ids?: number[], combined?: ScrapedItem[] } | null>(null)
  useEffect(() => setReport(null), [selectedWatchlistId, accountGeneration])
  const containers = useWatchlistsQuery("containers", { page: 1, size: 100 },
    ({ signal }) => fetchWatchlists({ page: 1, size: 100 }, signal), { enabled: active && !!report })
  const openOutputPreview = useWatchlistsStore(s => s.openOutputPreview)
  const replacementReport = useWatchlistsStore(s => s.replacementReport)
  const setReplacementReport = useWatchlistsStore(s => s.setReplacementReport)
  const { isConstrained } = useWatchlistsViewport()
  const setReportSelection = useWatchlistsStore(s => s.setReportSelection)
  const [checkedKeys, setCheckedKeys] = useState<string[]>(() => handoff?.items.map(selectionKey) ?? [])
  const [batchAction, setBatchAction] = useState<ReaderAction>("review")
  const [batchReviewScope, setBatchReviewScope] = useState<BatchReviewScope | null>(null)
  const [batchReviewProgress, setBatchReviewProgress] = useState<BatchReviewProgress | null>(null)
  const [collectingAllFiltered, setCollectingAllFiltered] = useState(false)
  const [shortcutsOpen, setShortcutsOpen] = useState(false)
  const [filtersOpen, setFiltersOpen] = useState(false)
  const [toolsOpen, setToolsOpen] = useState(false)
  const previousSelectedCountRef = useRef(checkedKeys.length)
  const pendingPageJumpRef = useRef<"first" | "last" | null>(null)
  const [retryingSource, setRetryingSource] = useState(false)
  const [shortcutsHintVisible, setShortcutsHintVisible] = useState<boolean>(() => {
    if (typeof window === "undefined") return true
    try {
      const raw = window.localStorage.getItem(SHORTCUTS_HINT_DISMISSED_STORAGE_KEY)
      return raw !== "1"
    } catch {
      return true
    }
  })
  const [itemsLiveAnnouncement, setItemsLiveAnnouncement] = useState("")
  const statusFilter = normalizeStatusFilter(statusFilterState)
  const smartFilter = normalizeSmartFilter(smartFilterState)
  const defaultViewPresets = useMemo(
    () =>
      buildDefaultItemsViewPresets({
        [SYSTEM_ITEMS_VIEW_PRESET_IDS.unreadToday]: t(
          "watchlists:items.savedViews.defaults.unreadToday",
          "Unread today"
        ),
        [SYSTEM_ITEMS_VIEW_PRESET_IDS.highPriority]: t(
          "watchlists:items.savedViews.defaults.highPriority",
          "High-priority"
        ),
        [SYSTEM_ITEMS_VIEW_PRESET_IDS.needsReview]: t(
          "watchlists:reader.needsReview",
          "Needs review"
        )
      }),
    [t]
  )
  const [localViewPresets, setLocalViewPresets] = useState(() =>
    loadPersistedItemsViewPresets(
      typeof window !== "undefined" ? window.localStorage : undefined
    )
  )
  const [importedLocalViewIds, setImportedLocalViewIds] = useState<Record<number, string[]>>({})
  const [importingLocalViews, setImportingLocalViews] = useState(false)
  const [activePresetId, setActivePresetId] = useState<string | null>(null)
  const [saveViewModalOpen, setSaveViewModalOpen] = useState(false)
  const [newViewName, setNewViewName] = useState("")
  const origin = savedView ? "saved_view" : "source"
  const searchQuery = itemsSearch.trim()
  const [effectiveSearchQuery, setEffectiveSearchQuery] = useState(searchQuery)
  // A page or filter can change while collecting targets, freezing them or waiting for confirmation.
  const decisionRequest = useRef<AbortController>()
  React.useLayoutEffect(() => {
    const controller = new AbortController()
    decisionRequest.current = controller
    setBatchReviewScope(null)
    setBatchReviewProgress(null)
    setCollectingAllFiltered(false)
    setUndoBatch(null)
    setUpdatingItemId(null)
    return () => controller.abort()
  }, [active, editing, origin, accountGeneration, selectedGroupId, showHiddenNoise, selectedWatchlistId, selectedSourceId, savedView, smartFilter,
    statusFilter, queueRunFilter, searchQuery, sortMode, itemsPage, itemsPageSize])

  const guardDecision = useCallback(() => {
    const signal = decisionRequest.current?.signal
    return () => active && !editing && !!signal && !signal.aborted
  }, [active, editing])

  useEffect(() => {
    const timeout = setTimeout(() => {
      setEffectiveSearchQuery(searchQuery)
    }, 180)
    return () => clearTimeout(timeout)
  }, [searchQuery])

  const includeNoise = showHiddenNoise || statusFilter !== "all"

  const navigationFilters = useMemo(() => ({
    watchlist_id: selectedWatchlistId ?? undefined,
    source_id: selectedSourceId ?? undefined,
    group_id: selectedSourceId == null ? selectedGroupId ?? undefined : undefined,
    status: statusFilter === "all" ? undefined : statusFilter,
    include_noise: includeNoise,
    q: effectiveSearchQuery || undefined
  }), [effectiveSearchQuery, includeNoise, selectedGroupId, selectedSourceId, selectedWatchlistId, statusFilter])
  const scopedFilters = useMemo(() => {
    const criteria = { ...savedView?.filters }
    delete criteria.smart_filter
    delete criteria.search
    return {
      ...criteria,
      ...navigationFilters,
      status: navigationFilters.status ?? criteria.status
    }
  }, [navigationFilters, savedView])

  const buildBaseFilterParams = useCallback(
    (
      overrides: Partial<FetchItemsParams> = {},
      queryOverride: string = effectiveSearchQuery
    ): FetchItemsParams => {
      const params: FetchItemsParams = {
        ...scopedFilters,
        sort: savedView && sortMode === toReaderSortModeFromServer(savedView.sort)
          ? savedView.sort : toServerItemSortMode(sortMode),
        include_alert_summary: true,
        q: queryOverride || undefined,
        ...overrides
      }

      if (smartFilter === "today" || smartFilter === "todayUnread") {
        if (!params.since || Date.parse(params.since) < Date.parse(todaySince)) params.since = todaySince
      }
      if (smartFilter === "unread" || smartFilter === "todayUnread") {
        params.is_read = false
      } else if (smartFilter === "needsReview") {
        params.reviewed = false
      } else if (smartFilter === "reviewed") {
        params.reviewed = true
      } else if (smartFilter === "queued") {
        params.queued_for_briefing = true
        params.run_id = queueRunFilter ?? undefined
      } else if (smartFilter === "alertMatches") {
        params.has_alert = true
      }

      return params
    },
    [effectiveSearchQuery, queueRunFilter, savedView, scopedFilters, smartFilter, sortMode, todaySince]
  )

  const sourceParams = {
    watchlist_id: selectedWatchlistId ?? undefined,
    size: SOURCE_LOAD_PAGE_SIZE,
    maxItems: SOURCE_LOAD_MAX_ITEMS
  }
  const sourcesQuery = useWatchlistsQuery("sources", sourceParams, async ({ signal }) => {
    const loaded: WatchlistSource[] = []
    let total = 0
    let page = 1
    while (loaded.length < SOURCE_LOAD_MAX_ITEMS) {
      const response = await fetchWatchlistSources({
        watchlist_id: sourceParams.watchlist_id,
        page,
        size: sourceParams.size
      }, signal)
      signal.throwIfAborted()
      const batch = Array.isArray(response.items) ? response.items : []
      if (page === 1) total = Number(response.total || batch.length)
      loaded.push(...batch)
      if (batch.length < SOURCE_LOAD_PAGE_SIZE || loaded.length >= (response.total || 0)) break
      page += 1
    }
    return { items: loaded.slice(0, SOURCE_LOAD_MAX_ITEMS), total }
  }, { enabled: active })
  const sources = sourcesQuery.data?.items ?? EMPTY_SOURCES
  const sourcesLoading = sourcesQuery.isLoading
  // A successful empty catalog means that the first-feed setup replaces triage controls.
  const trulyEmptyWatchlists = sourcesQuery.data !== undefined && sources.length === 0
  const sourcesCappedAtLimit = (sourcesQuery.data?.total ?? 0) > SOURCE_LOAD_MAX_ITEMS

  const groupsQuery = useWatchlistsQuery("groups", { page: 1, size: 200 }, ({ signal }) =>
    typeof fetchWatchlistGroups === "function"
      ? fetchWatchlistGroups({ page: 1, size: 200 }, signal)
      : Promise.resolve({ items: EMPTY_GROUPS, total: 0, page: 1, size: 200, has_more: false }),
    { enabled: active }
  )
  const groups = Array.isArray(groupsQuery.data?.items) ? groupsQuery.data.items : EMPTY_GROUPS

  const runsParams = { watchlist_id: selectedWatchlistId ?? undefined, page: 1, size: 200 }
  const runsQuery = useWatchlistsQuery("runs", runsParams, ({ signal }) => fetchWatchlistRuns(runsParams, signal), { enabled: active })
  const runs = Array.isArray(runsQuery.data?.items) ? runsQuery.data.items : EMPTY_RUNS
  const runsLoading = runsQuery.isFetching

  const itemParams = buildBaseFilterParams({ page: itemsPage, size: itemsPageSize })
  const itemsQuery = useWatchlistsQuery("items", itemParams, ({ signal }) => fetchScrapedItems(itemParams, signal), {
    enabled: active,
    refetchInterval: ITEMS_POLL_INTERVAL_MS
  })
  const items = Array.isArray(itemsQuery.data?.items) ? itemsQuery.data.items : EMPTY_ITEMS
  const itemsLoading = itemsQuery.isLoading
  const itemsTotal = itemsQuery.data?.total ?? items.length

  const reviewRequired = (itemsQuery.error as { status?: number } | null)?.status === 409
  const checkedUpdates = useMemo(() => {
    const keys = new Set(checkedKeys)
    return items.filter((item) => keys.has(selectionKey(item)))
  }, [items, checkedKeys])
  const selectedItemIds = useMemo(() => checkedUpdates.map((item) => item.id), [checkedUpdates])
  const navigationQueueRun = queueRunFilter ?? selectedRunId ?? runs[0]?.id
  const countParams = { ...navigationFilters, today_since: todaySince, queue_run_id: navigationQueueRun }
  const smartCountsQuery = useWatchlistsQuery("items-counts", countParams, async ({ signal }) => {
    const [counts, alertCounts] = await Promise.all([
      fetchScrapedItemSmartCounts(countParams, signal),
      fetchScrapedItemSmartCounts({ ...countParams, has_alert: true }, signal)
    ])
    return {
      all: Number(counts.all || 0),
      today: Number(counts.today || 0),
      todayUnread: Number(counts.today_unread || 0),
      unread: Number(counts.unread || 0),
      reviewed: Number(counts.reviewed || 0),
      needsReview: Math.max(0, Number(counts.all || 0) - Number(counts.reviewed || 0)),
      queued: Number(counts.queued || 0),
      alertMatches: Number(alertCounts.all || 0)
    }
  }, { enabled: active && !reviewRequired, refetchInterval: ITEMS_POLL_INTERVAL_MS })
  // Backend /items/smart-counts already excludes filtered and repeated duplicate rows from unread/todayUnread.
  const smartCounts = smartCountsQuery.data ?? EMPTY_SMART_COUNTS
  const { refetch: reloadSources } = sourcesQuery
  const { refetch: reloadItems } = itemsQuery
  const { isStale: smartCountsStale, refetch: reloadSmartCounts } = smartCountsQuery

  const savedViewsQuery = useWatchlistsQuery(
    "saved-views",
    { watchlist_id: selectedWatchlistId },
    ({ signal }) => fetchWatchlistItemViews(selectedWatchlistId!, signal),
    { enabled: active && selectedWatchlistId != null }
  )
  const viewPresetsLoading = savedViewsQuery.isFetching
  const normalizeViewPresets = useCallback(
    (presets: PersistedItemsViewPreset[]): ItemsViewPreset[] =>
      provisionItemsViewPresets(presets, defaultViewPresets).map((preset) => ({
        ...preset,
        smartFilter: normalizeSmartFilter(preset.smartFilter),
        statusFilter: normalizeStatusFilter(preset.statusFilter),
        sortMode: normalizeReaderSortMode(preset.sortMode)
      })),
    [defaultViewPresets]
  )
  const viewPresets = useMemo(() => {
    if (Array.isArray(savedViewsQuery.data?.items)) {
      return normalizeViewPresets(savedViewsQuery.data.items.map(toItemsViewPresetFromServer))
    }
    return normalizeViewPresets(selectedWatchlistId == null || savedViewsQuery.isError ? localViewPresets : [])
  }, [localViewPresets, normalizeViewPresets, savedViewsQuery.data, savedViewsQuery.isError, selectedWatchlistId])
  const legacyViewPresets = localViewPresets.filter((preset) =>
    selectedWatchlistId != null &&
    !isSystemItemsViewPresetId(preset.id) &&
    !importedLocalViewIds[selectedWatchlistId]?.includes(preset.id)
  )

  const sourceNameById = useMemo(
    () => new Map<number, string>(sources.map((source) => [source.id, source.name])),
    [sources]
  )

  const groupNameById = useMemo(
    () => new Map<number, string>(groups.map((group) => [group.id, group.name])),
    [groups]
  )

  const selectedSourceName = useMemo(() => {
    if (selectedSourceId !== null) {
      return (
        sourceNameById.get(selectedSourceId) ||
        t("watchlists:items.unknownSource", "Unknown source")
      )
    }
    if (selectedGroupId !== null) {
      return (
        groupNameById.get(selectedGroupId) ||
        t("watchlists:items.allFeeds", "All Feeds")
      )
    }
    return t("watchlists:items.allFeeds", "All Feeds")
  }, [groupNameById, selectedGroupId, selectedSourceId, sourceNameById, t])

  const queueRunOptions = useMemo(
    () =>
      runs.map((run) => ({
        value: run.id,
        label: t("watchlists:items.queue.runOption", "Run #{{id}}", {
          id: run.id
        })
      })),
    [runs, t]
  )

  const groupScopedSources = useMemo(() => {
    if (selectedGroupId == null) return sources
    return sources.filter(
      (source) => Array.isArray(source.group_ids) && source.group_ids.includes(selectedGroupId)
    )
  }, [selectedGroupId, sources])

  const filteredSources = useMemo(
    () => filterSourcesForReader(groupScopedSources, sourceSearch),
    [groupScopedSources, sourceSearch]
  )
  const orderedSources = useMemo(
    () => orderSourcesForReader(filteredSources, selectedSourceId),
    [filteredSources, selectedSourceId]
  )
  const visibleSources = useMemo(
    () => orderedSources.slice(0, visibleSourceCount),
    [orderedSources, visibleSourceCount]
  )
  const hasCollapsedSources = visibleSources.length < orderedSources.length

  const storyItemIdsParam = items.map((item) => item.id)
  const storiesQuery = useWatchlistsQuery(
    "item-stories",
    items.map(selectionKey),
    ({ signal }) => fetchItemStories(storyItemIdsParam, signal),
    { enabled: active && groupStories && storyItemIdsParam.length > 1 }
  )
  const stories = groupStories ? storiesQuery.data : undefined
  const arranged = useMemo(() => arrangeByStory(items, stories ?? EMPTY_STORIES), [items, stories])
  const sortedItems = arranged.items
  const displayedItems = useMemo(() => {
    if (!groupStories) return sortedItems
    return sortedItems.filter((item) => {
      const leadId = arranged.leadByMemberId.get(item.id)
      if (leadId == null) return true
      return !collapsedStories[leadId]
    })
  }, [arranged.leadByMemberId, collapsedStories, groupStories, sortedItems])

  const selectedItem = useMemo(
    () => displayedItems.find((item) => item.id === selectedItemId) || null,
    [displayedItems, selectedItemId]
  )

  const selectedItemRawBody = selectedItem
    ? selectedItem.content || selectedItem.summary || ""
    : ""

  const selectedItemBodyIsHtml = isLikelyHtml(selectedItemRawBody)

  const selectedItemBodyHtml = useMemo(() => {
    if (!selectedItemRawBody) return ""
    const fallbackAlt =
      selectedItem?.title ||
      t("watchlists:items.articleImageAlt", "Article image")
    return sanitizeWatchlistArticleHtml(
      selectedItemRawBody,
      fallbackAlt,
      selectedItem?.id ?? null
    )
  }, [selectedItem?.id, selectedItem?.title, selectedItemRawBody, t])

  const selectedItemPreviewImage = useMemo(
    () => extractImageUrl(selectedItem?.content || selectedItem?.summary || null),
    [selectedItem]
  )

  const itemImagesById = useMemo(() => {
    const map = new Map<number, string>()
    for (const item of items) {
      const image = extractImageUrl(item.content || item.summary)
      if (image) map.set(item.id, image)
    }
    return map
  }, [items])

  const itemDescriptionsById = useMemo(() => {
    const map = new Map<number, string>()
    for (const item of items) {
      const description = stripHtmlToText(item.summary ?? "") || stripHtmlToText(item.content ?? "")
      if (description) map.set(item.id, description)
    }
    return map
  }, [items])

  const currentUnreadCount = smartCounts.unread
  const sourceListRef = useRef<HTMLDivElement | null>(null)
  const itemsListScrollRef = useRef<HTMLDivElement | null>(null)
  const searchInputRef = useRef<InputRef | null>(null)

  const rowVirtualizer = useVirtualizer({
    count: displayedItems.length,
    getScrollElement: () => itemsListScrollRef.current,
    estimateSize: () => 136,
    overscan: 6
  })
  const virtualRows = rowVirtualizer.getVirtualItems()
  const useVirtualizedList = !isConstrained && virtualRows.length > 0

  useEffect(() => {
    if (!useVirtualizedList || selectedItemId == null) return
    const selectedIndex = displayedItems.findIndex((item) => item.id === selectedItemId)
    if (selectedIndex >= 0) {
      rowVirtualizer.scrollToIndex(selectedIndex, { align: "auto" })
    }
  }, [displayedItems, rowVirtualizer, selectedItemId, useVirtualizedList])
  const shortcutsTriggerRef = useRef<HTMLElement | null>(null)
  const shortcutsHelpButtonRef = useRef<HTMLButtonElement | null>(null)
  const saveViewTriggerRef = useRef<HTMLElement | null>(null)
  const wasShortcutsOpenRef = useRef(false)
  const wasSaveViewModalOpenRef = useRef(false)
  const hasItemsAnnouncementBaselineRef = useRef(false)
  const previousSelectedItemIdRef = useRef<number | null>(null)
  const skippedInitialAutoSelectionRef = useRef(false)

  useEffect(() => {
    const currentSelectedId = selectedItem?.id ?? null

    if (!hasItemsAnnouncementBaselineRef.current) {
      hasItemsAnnouncementBaselineRef.current = true
      previousSelectedItemIdRef.current = currentSelectedId
      return
    }

    if (previousSelectedItemIdRef.current === currentSelectedId) return

    if (
      !skippedInitialAutoSelectionRef.current &&
      previousSelectedItemIdRef.current == null &&
      currentSelectedId != null
    ) {
      skippedInitialAutoSelectionRef.current = true
      previousSelectedItemIdRef.current = currentSelectedId
      return
    }

    if (!selectedItem) {
      setItemsLiveAnnouncement(
        t("watchlists:items.live.selectionCleared", "No update selected.")
      )
    } else {
      const title = selectedItem.title || t("watchlists:items.untitled", "Untitled item")
      const source =
        sourceNameById.get(selectedItem.source_id) ||
        t("watchlists:items.unknownSource", "Unknown source")
      const readState = !canUseReader(selectedItem)
        ? t("watchlists:reader.unavailableState", "Reading unavailable")
        : selectedItem.is_read
          ? t("watchlists:reader.readState", "Read")
          : t("watchlists:items.rowStatusUnread", "Unread")
      setItemsLiveAnnouncement(
        t(
          "watchlists:items.live.selectionChanged",
          "Selected {{title}} from {{source}} ({{state}}).",
          {
            title,
            source,
            state: readState
          }
        )
      )
    }

    previousSelectedItemIdRef.current = currentSelectedId
  }, [selectedItem, sourceNameById, t])

  const expandVisibleSourcesIfNeeded = useCallback(() => {
    const listElement = sourceListRef.current
    if (!listElement) return
    if (!hasCollapsedSources) return
    if (
      !shouldExpandSourceRenderWindow(
        listElement.scrollTop,
        listElement.scrollHeight,
        listElement.clientHeight
      )
    ) {
      return
    }
    setVisibleSourceCount((currentCount) =>
      getNextSourceRenderCount(currentCount, orderedSources.length)
    )
  }, [hasCollapsedSources, orderedSources.length])

  const refreshItemsView = useCallback(() => {
    void reloadSources()
    void reloadItems().then(({ data, isError }) => {
      if (isError && data) message.error(t("watchlists:items.fetchError", "Failed to load updates"))
    })
    if (smartCountsStale) void reloadSmartCounts()
  }, [reloadItems, reloadSmartCounts, reloadSources, smartCountsStale, t])

  useEffect(() => {
    if (!sourcesQuery.error) return
    console.error("Failed to load watchlist sources:", sourcesQuery.error)
    message.error(t("watchlists:items.sourcesError", "Failed to load sources"))
  }, [sourcesQuery.error, t])

  useEffect(() => {
    if (!itemsQuery.error || reviewRequired) return
    console.error("Failed to load watchlist items:", itemsQuery.error)
    if (!itemsQuery.data) {
      message.error(t("watchlists:items.fetchError", "Failed to load updates"))
    }
  }, [itemsQuery.data, itemsQuery.error, reviewRequired, t])

  useEffect(() => {
    if (runsQuery.error) console.error("Failed to load watchlist runs:", runsQuery.error)
  }, [runsQuery.error])

  useEffect(() => {
    if (smartCountsQuery.error && (smartCountsQuery.error as { status?: number }).status !== 409) console.error("Failed to load smart feed counts:", smartCountsQuery.error)
  }, [smartCountsQuery.error])

  useEffect(() => {
    if (!savedViewsQuery.error) return
    console.error("Failed to load watchlist item saved views:", savedViewsQuery.error)
    message.error(t("watchlists:items.savedViews.loadError", "Failed to load saved views."))
  }, [savedViewsQuery.error, t])

  useEffect(() => {
    setVisibleSourceCount((currentCount) => {
      const nextInitial = getInitialSourceRenderCount(orderedSources.length, sourceSearch)
      if (nextInitial === 0) return 0
      if (sourceSearch.trim().length > 0) {
        return orderedSources.length
      }
      if (currentCount === 0) return nextInitial
      return Math.min(currentCount, orderedSources.length)
    })
  }, [orderedSources.length, sourceSearch])

  useEffect(() => {
    expandVisibleSourcesIfNeeded()
  }, [expandVisibleSourcesIfNeeded, visibleSourceCount])

  useEffect(() => {
    persistItemPageSize(
      typeof window !== "undefined" ? window.localStorage : undefined,
      itemsPageSize
    )
  }, [itemsPageSize])

  useEffect(() => {
    if (selectedWatchlistId != null) return
    persistItemsViewPresets(
      typeof window !== "undefined" ? window.localStorage : undefined,
      localViewPresets
    )
  }, [localViewPresets, selectedWatchlistId])

  useEffect(() => {
    persistItemsSortMode(
      typeof window !== "undefined" ? window.localStorage : undefined,
      sortMode
    )
  }, [sortMode])

  useEffect(() => {
    if (typeof window === "undefined") return
    try {
      window.localStorage.setItem(
        SHORTCUTS_HINT_DISMISSED_STORAGE_KEY,
        shortcutsHintVisible ? "0" : "1"
      )
    } catch {
      // Ignore storage write errors (private browsing, quota, etc.)
    }
  }, [shortcutsHintVisible])

  useEffect(() => {
    if (shortcutsOpen) {
      wasShortcutsOpenRef.current = true
      return
    }

    if (wasShortcutsOpenRef.current) {
      wasShortcutsOpenRef.current = false
      restoreFocusToElement(shortcutsTriggerRef.current)
    }
  }, [shortcutsOpen])

  useEffect(() => {
    if (saveViewModalOpen) {
      wasSaveViewModalOpenRef.current = true
      return
    }

    if (wasSaveViewModalOpenRef.current) {
      wasSaveViewModalOpenRef.current = false
      restoreFocusToElement(saveViewTriggerRef.current)
    }
  }, [saveViewModalOpen])

  useEffect(() => {
    if (!active || itemsLoading) return
    const visibleKeys = new Set(sortedItems.map(selectionKey))
    setCheckedKeys((prev) => {
      const filtered = prev.filter((key) => visibleKeys.has(key))
      return filtered.length === prev.length ? prev : filtered
    })
  }, [active, sortedItems, itemsLoading])

  useEffect(() => {
    if (!active || itemsLoading) return
    if (pendingPageJumpRef.current && displayedItems.length > 0) {
      const targetItem =
        pendingPageJumpRef.current === "last"
          ? displayedItems[displayedItems.length - 1]
          : displayedItems[0]
      pendingPageJumpRef.current = null
      if (targetItem) {
        setSelectedItemId(targetItem.id)
        requestAnimationFrame(() => {
          const row = document.getElementById(itemRowId(targetItem.id))
          row?.scrollIntoView?.({ block: "nearest" })
          row?.querySelector<HTMLButtonElement>("button[aria-pressed]")?.focus?.({ preventScroll: true })
        })
        return
      }
    }
    if (storeSelectedItemId != null) {
      const matched = displayedItems.find((item) => item.id === storeSelectedItemId)
      if (matched) {
        setSelectedItemId(matched.id)
        setStoreSelectedItemId?.(null)
        requestAnimationFrame(() => {
          document.getElementById(itemRowId(matched.id))?.scrollIntoView?.({ block: "nearest" })
        })
        return
      }
      setStoreSelectedItemId?.(null)
    }
    setSelectedItemId((prev) => resolveSelectedItemId(prev, displayedItems))
  }, [active, displayedItems, itemsLoading, setStoreSelectedItemId, storeSelectedItemId])

  useEffect(() => {
    const previousCount = previousSelectedCountRef.current
    previousSelectedCountRef.current = selectedItemIds.length
    if (previousCount === 0 && selectedItemIds.length > 0) {
      setToolsOpen(true)
    }
  }, [selectedItemIds.length])

  useEffect(() => {
    if (batchReviewProgress != null || collectingAllFiltered) {
      setToolsOpen(true)
    }
  }, [batchReviewProgress, collectingAllFiltered])

  const pageScope = JSON.stringify([
    selectedGroupId, showHiddenNoise, sortMode, savedView,
    accountGeneration, selectedWatchlistId, selectedSourceId, smartFilter, statusFilter,
    searchQuery, itemsPage, itemsPageSize, smartFilter === "queued" ? queueRunFilter : null
  ])
  const previousScope = useRef(pageScope)
  useEffect(() => {
    if (previousScope.current === pageScope) return
    previousScope.current = pageScope
    setCheckedKeys(prev => prev.length ? [] : prev)
  }, [pageScope])

  useEffect(() => {
    if (!savedView && selectedRunId && queueRunFilter == null) {
      setQueueRunFilter(selectedRunId)
    }
  }, [savedView, queueRunFilter, selectedRunId])

  useEffect(() => {
    if (savedView || smartFilter !== "queued") return
    if (queueRunFilter != null) return
    const firstRunId = runs[0]?.id
    if (typeof firstRunId === "number") {
      setQueueRunFilter(firstRunId)
    }
  }, [savedView, queueRunFilter, runs, smartFilter])

  useEffect(() => {
    const matchingPreset = viewPresets.find(
      (preset) =>
        preset.serverId === savedView?.id &&
        preset.reviewed === savedReviewFilter &&
        preset.sourceId === selectedSourceId &&
        (preset.groupId ?? null) === (selectedSourceId == null ? selectedGroupId : null) &&
        preset.smartFilter === smartFilter &&
        preset.statusFilter === statusFilter &&
        preset.sortMode === sortMode &&
        preset.searchQuery === searchQuery
    )
    const nextId = matchingPreset?.id ?? null
    setActivePresetId((prev) => (prev === nextId ? prev : nextId))
  }, [savedView, savedReviewFilter, searchQuery, selectedGroupId, selectedSourceId, smartFilter, sortMode, statusFilter, viewPresets])

  useEffect(() => {
    setSelectedGroupId(savedView?.filters.group_id ?? null)
  }, [selectedWatchlistId])

  useEffect(() => {
    if (!undoBatch) return
    const timer = setTimeout(() => {
      setUndoBatch(null)
    }, UNDO_TOAST_TIMEOUT_MS)
    return () => clearTimeout(timer)
  }, [undoBatch])

  const handleGroupSelect = (groupId: number | null) => {
    setSelectedGroupId(groupId)
    setStoreSelectedSourceId(null)
    setItemsPage(1)
  }

  const handleSourceSelect = (sourceId: number | null) => {
    setStoreSelectedSourceId(sourceId)
    setItemsPage(1)
  }

  const handleStatusChange = (nextStatus: ReaderStatusFilter) => {
    if (savedView && nextStatus === "all") {
      const filters = { ...savedView.filters }
      delete filters.status
      setSavedView({ ...savedView, filters })
    }
    setStoreStatusFilter(nextStatus)
    setItemsPage(1)
  }

  const handleSmartFilterChange = (nextFilter: SmartFeedFilter) => {
    if (nextFilter === "queued") setQueueRunFilter(navigationQueueRun ?? null)
    setStoreSmartFilter(nextFilter)
    setItemsPage(1)
  }

  const handleQueueRunFilterChange = (runId: number | null) => {
    if (savedView) {
      setSavedView({ ...savedView, filters: { ...savedView.filters, run_id: runId ?? undefined } })
    }
    setQueueRunFilter(runId)
    setItemsPage(1)
  }

  const handleSaveToReadingList = useCallback(
    async (item: ScrapedItem) => {
      if (!item.url || savingToReadingListId === item.id) return
      setSavingToReadingListId(item.id)
      try {
        await saveWatchlistItemToReadingList(item)
        setSavedToReadingListIds((prev) => {
          const next = prev.includes(item.id) ? prev : [...prev, item.id]
          persistSavedIds(next)
          return next
        })
        message.success(
          <span>
            {t("watchlists:items.savedToReadingList", "Saved to Reading List.")}{" "}
            <a
              href="#/reading"
              onClick={(event) => {
                if (navigate) {
                  event.preventDefault()
                  navigate("/reading")
                }
              }}
              className="font-medium underline"
            >
              {t("watchlists:items.openReadingList", "Open Reading List")}
            </a>
          </span>
        )
      } catch (error) {
        console.error("Failed to save watchlist item to reading list:", error)
        message.error(
          t("watchlists:items.saveToReadingListError", "Failed to save to Reading List.")
        )
      } finally {
        setSavingToReadingListId(null)
      }
    },
    [message, navigate, savingToReadingListId, t]
  )

  const handleSaveToNotes = useCallback(
    async (item: ScrapedItem) => {
      if (savingToNotesId === item.id) return
      const bodyText = stripHtmlToText(item.content ?? "") || stripHtmlToText(item.summary ?? "")
      if (!bodyText && !item.title) return
      setSavingToNotesId(item.id)
      try {
        await tldwClient.initialize().catch(() => null)
        const sourceLabel =
          sourceNameById.get(item.source_id) ||
          t("watchlists:items.unknownSource", "Unknown source")
        const provenance = item.url
          ? `Source: ${sourceLabel} (${item.url})`
          : `Source: ${sourceLabel}`
        const markdown = bodyText ? `${bodyText}\n\n---\n${provenance}` : provenance
        await tldwClient.createNote(markdown, {
          title: item.title || t("watchlists:items.untitled", "Untitled item"),
          keywords: ["from-watchlists", ...(item.tags ?? []).slice(0, 5)]
        })
        setSavedToNotesIds((prev) => (prev.includes(item.id) ? prev : [...prev, item.id]))
        message.success(
          <span>
            {t("watchlists:items.savedToNotes", "Saved to Notes.")}{" "}
            <a
              href="#/notes"
              onClick={(event) => {
                if (navigate) {
                  event.preventDefault()
                  navigate("/notes")
                }
              }}
              className="font-medium underline"
            >
              {t("watchlists:items.openNotes", "Open Notes")}
            </a>
          </span>
        )
      } catch (error) {
        console.error("Failed to save watchlist item to notes:", error)
        message.error(t("watchlists:items.saveToNotesError", "Failed to save to Notes."))
      } finally {
        setSavingToNotesId(null)
      }
    },
    [message, navigate, savingToNotesId, sourceNameById, t]
  )

  const handleReaderAction = useCallback(async (item: ScrapedItem, action: ReaderAction) => {
    if (!canUseReader(item)) return
    const isCurrent = guardDecision()
    setUpdatingItemId(item.id)
    try {
      await runReaderAction(t, { action, origin, ids: [item.uid] }, { modal, owner, isCurrent })
    } finally {
      if (isCurrent()) setUpdatingItemId(null)
    }
  }, [guardDecision, modal, origin, owner, t])

  const handleToggleBriefingQueue = useCallback(async (item: ScrapedItem) => {
    const isQueued = Boolean(item.queued_for_briefing)
    const nextQueued = !isQueued
    const previousItemsData = itemsQuery.data
    const previousSmartCounts = smartCountsQuery.data
    const title = item.title || t("watchlists:items.untitled", "Untitled item")
    setUpdatingItemId(item.id)
    void cancelWatchlistsQuery("items", itemParams)
    setWatchlistsQueryData<typeof previousItemsData>("items", itemParams, (current) => {
      if (!current || !Array.isArray(current.items)) return current
      return {
        ...current,
        items: current.items.map((entry) =>
          entry.id === item.id ? { ...entry, queued_for_briefing: nextQueued } : entry
        )
      }
    })
    setWatchlistsQueryData<typeof previousSmartCounts>("items-counts", countParams, (current) => {
      if (!current) return current
      return {
        ...current,
        queued: Math.max(0, current.queued + (nextQueued ? 1 : -1))
      }
    })
    setItemsLiveAnnouncement(
      nextQueued
        ? t("watchlists:items.live.queuedForReport", "Added {{title}} to the report queue.", {
            title
          })
        : t("watchlists:items.live.removedFromReport", "Removed {{title}} from the report queue.", {
            title
          })
    )
    try {
      await updateScrapedItem(item.id, {
        queued_for_briefing: nextQueued
      })
      void invalidateWatchlists("items", "items-counts", "overview")
    } catch (error) {
      console.error("Failed to update watchlist item report queue:", error)
      setWatchlistsQueryData("items", itemParams, () => previousItemsData)
      setWatchlistsQueryData("items-counts", countParams, () => previousSmartCounts)
      message.error(
        t(
          "watchlists:items.reportQueueError",
          "Failed to update report queue."
        )
      )
    } finally {
      setUpdatingItemId(null)
    }
  }, [
    cancelWatchlistsQuery,
    countParams,
    invalidateWatchlists,
    itemParams,
    itemsQuery.data,
    message,
    setWatchlistsQueryData,
    smartCountsQuery.data,
    t
  ])

  const pageItemIds = useMemo(() => sortedItems.map((item) => item.id), [sortedItems])

  const selectedItemIdSet = useMemo(
    () => new Set(selectedItemIds),
    [selectedItemIds]
  )

  useEffect(() => {
    if (allSources || !active || (itemsLoading && checkedKeys.length)) return
    setReportSelection(checkedUpdates.length ? {
      generation: accountGeneration, page: itemsPage, queueRun: queueRunFilter, items: checkedUpdates
    } : null)
  }, [active, allSources, accountGeneration, checkedUpdates, itemsLoading, itemsPage, queueRunFilter, checkedKeys.length, setReportSelection])
  const checkedRun = checkedUpdates[0]?.run_id
  const combinesRuns = checkedUpdates.some(item => item.run_id !== checkedRun)
  const canReport = !!checkedRun && checkedUpdates.length === checkedKeys.length &&
    (!combinesRuns || selectedWatchlistId != null)

  const readerAvailable = items.some(canUseReader) || (itemsTotal > items.length && items.some((item) => item.reader_ready))
  const pageTargets = sortedItems.filter((item): item is ScrapedItem & { uid: string } => needsAction(item, batchAction))
  const selectedTargets = pageTargets.filter((item) => selectedItemIdSet.has(item.id))
  const selectedUnqueuedItemIds = useMemo(
    () =>
      sortedItems
        .filter((item) => selectedItemIdSet.has(item.id) && !item.queued_for_briefing)
        .map((item) => item.id),
    [selectedItemIdSet, sortedItems]
  )

  const allPageItemsSelected = useMemo(
    () => pageItemIds.length > 0 && pageItemIds.every((id) => selectedItemIdSet.has(id)),
    [pageItemIds, selectedItemIdSet]
  )

  const somePageItemsSelected = useMemo(
    () => !allPageItemsSelected && pageItemIds.some((id) => selectedItemIdSet.has(id)),
    [allPageItemsSelected, pageItemIds, selectedItemIdSet]
  )

  const pageSizeOptions = useMemo(
    () =>
      ITEM_PAGE_SIZE_OPTIONS.map((value) => ({
        label: t("common:pagination.itemsPerPage", "{{count}} / page", { count: value }),
        value
      })),
    [t]
  )

  const getBatchScopeLabel = useCallback(
    (scope: BatchReviewScope, count: number) => {
      if (scope === "selected") {
        return t("watchlists:items.batch.scope.selected", "selected updates", { count })
      }
      if (scope === "page") {
        return t("watchlists:items.batch.scope.page", "updates on this page")
      }
      return t("watchlists:items.batch.scope.allFiltered", "all filtered updates")
    },
    [t]
  )

  const viewPresetOptions = useMemo(
    () =>
      viewPresets.map((preset) => ({
        label: preset.name,
        value: preset.id
      })),
    [viewPresets]
  )
  const buildCurrentServerViewPayload = useCallback(
    (name: string) => {
      if (savedView) {
        const filters = { ...savedView.filters }
        if (selectedSourceId == null) delete filters.source_id
        else filters.source_id = selectedSourceId
        if (selectedGroupId == null || selectedSourceId != null) delete filters.group_id
        else filters.group_id = selectedGroupId
        if (statusFilter !== "all") filters.status = statusFilter
        if (searchQuery !== (filters.q || filters.search || "")) {
          delete filters.search
          if (searchQuery) filters.q = searchQuery
          else delete filters.q
        }
        return {
          name,
          filters,
          sort: sortMode === toReaderSortModeFromServer(savedView.sort)
            ? savedView.sort : toServerItemSortMode(sortMode),
          is_default: savedView.is_default
        }
      }
      const payload = buildServerItemViewCreatePayload(
        makeCurrentViewPreset(
          name,
          selectedSourceId,
          selectedGroupId,
          smartFilter,
          statusFilter,
          sortMode,
          searchQuery
        )
      )
      if (smartFilter === "queued" && queueRunFilter != null) payload.filters.run_id = queueRunFilter
      return payload
    },
    [queueRunFilter, selectedGroupId, savedView, searchQuery, selectedSourceId, smartFilter, sortMode, statusFilter]
  )

  const activePresetIsSystem = useMemo(
    () => isSystemItemsViewPresetId(activePresetId),
    [activePresetId]
  )

  const handleToggleItemSelected = useCallback((itemId: number, checked: boolean) => {
    const item = items.find((entry) => entry.id === itemId)
    if (!item) return
    const key = selectionKey(item)
    setCheckedKeys((prev) => checked ? [...new Set([...prev, key])] : prev.filter((value) => value !== key))
  }, [items])

  const handleToggleSelectPage = useCallback((checked: boolean) => {
    setCheckedKeys(checked ? items.map(selectionKey) : [])
  }, [items])

  const applyBatch = async (scope: BatchReviewScope, ids: string[], action = batchAction) => {
    const isCurrent = guardDecision()
    if (!ids.length) {
      message.info(t("watchlists:reader.noTargets", "No updates need this change."))
      return
    }
    setBatchReviewScope(scope)
    const total = ids.length
    const initial: BatchReviewProgress = {
      scope, action, total, phase: "running", isRunning: true, processed: 0,
      succeeded: 0, failed: 0, failedItemIds: []
    }
    try {
      const result = await runReaderAction(t, { action, origin, ids }, {
        isCurrent,
        modal,
        owner,
        scope: getBatchScopeLabel(scope, total),
        onStart: () => setBatchReviewProgress(initial)
      })
      if (!isCurrent()) return
      if (!result) {
        setBatchReviewProgress((prev) => prev === initial ? null : prev)
        return
      }
      // Outcomes include linked articles. Only selected source entries may be retried.
      const completed = new Set([...result.changed, ...result.unchanged])
      const failed = new Set(result.failed)
      const failedItemIds = ids.filter((uid) => failed.has(uid))
      const succeeded = ids.filter((uid) => completed.has(uid)).length
      const successKeys = new Set(Array.from(completed, (uid) => "uid:" + uid))
      const changed = new Set(result.changed)
      const changedIds = ids.filter((uid) => changed.has(uid))
      setCheckedKeys((prev) => prev.filter((key) => !successKeys.has(key)))
      // Review actions have a single inverse. A read may have changed linked copies.
      if (changedIds.length && (action === "review" || action === "unreview")) {
        setUndoBatch({
          ids: changedIds,
          action: action === "review" ? "unreview" : "review",
          messageText: t("watchlists:reader.batchSummary", "{{succeeded}} of {{total}} updates succeeded, {{failed}} failed.", {
            succeeded, total, failed: failedItemIds.length
          })
        })
      }
      setBatchReviewProgress({
        ...initial,
        isRunning: false,
        phase: succeeded === total ? "complete" : succeeded ? "partial" : "failed",
        processed: total,
        succeeded,
        failed: failedItemIds.length,
        failedItemIds
      })
    } finally {
      if (isCurrent()) setBatchReviewScope(null)
    }
  }

  const handleUndoBatch = async () => {
    if (!undoBatch || undoingBatch) return
    const isCurrent = guardDecision()
    setUndoingBatch(true)
    try {
      const { action, ids } = undoBatch
      const result = await runReaderAction(t, { action, origin, ids }, { modal, owner, isCurrent })
      if (result && isCurrent()) setUndoBatch(null)
    } finally {
      setUndoingBatch(false)
    }
  }

  const handleAllFiltered = async () => {
    const isCurrent = guardDecision()
    setCollectingAllFiltered(true)
    try {
      const params = buildBaseFilterParams({ include_alert_summary: false }, searchQuery)
      const targets: string[] = []
      const seen = new Set<string>()
      let total: number | undefined
      // Only explicit IDs may be frozen. Never confirm a truncated or shifting page set.
      for (let page = 1; ; page++) {
        const response = await fetchScrapedItems({ ...params, page, size: 200 }, decisionRequest.current?.signal)
        if (!isCurrent()) return
        total ??= response.total
        if (total > 5000) {
          message.warning(t("watchlists:reader.limit", "Narrow the filters to 5,000 updates or fewer and try again."))
          return
        }
        if (response.total !== total) {
          message.warning(readerUnavailable(t))
          return
        }
        for (const item of response.items) {
          if (!item.reader_ready || item.reader_eligible == null || !item.uid || seen.has(item.uid)) {
            message.warning(readerUnavailable(t))
            return
          }
          seen.add(item.uid)
          if (needsAction(item, batchAction)) targets.push(item.uid)
        }
        if (seen.size === total && !response.has_more) break
        if (!response.items.length || seen.size >= total || response.has_more === false) {
          message.warning(readerUnavailable(t))
          return
        }
      }
      setCollectingAllFiltered(false)
      await applyBatch("allFiltered", targets)
    } catch {
      if (isCurrent()) message.error(t("watchlists:items.fetchError", "Failed to load updates"))
    } finally {
      if (isCurrent()) setCollectingAllFiltered(false)
    }
  }

  const handleQueueSelectedForBriefing = useCallback(async () => {
    if (selectedWatchlistId == null || selectedUnqueuedItemIds.length === 0) {
      return
    }
    setBatchReviewScope("selected")
    try {
      await batchUpdateScrapedItems({
        watchlist_id: selectedWatchlistId,
        item_ids: selectedUnqueuedItemIds,
        queued_for_briefing: true
      })
      const queuedKeys = new Set(checkedUpdates.filter((item) => selectedUnqueuedItemIds.includes(item.id)).map(selectionKey))
      setCheckedKeys((prev) => prev.filter((key) => !queuedKeys.has(key)))
      void invalidateWatchlists("items", "items-counts", "overview")
      message.success(
        t("watchlists:items.batch.queuedSelected", "Queued {{count}} selected updates for briefing.", {
          count: selectedUnqueuedItemIds.length
        })
      )
    } catch (error) {
      console.error("Failed to queue selected items:", error)
      message.error(
        t("watchlists:items.briefingIncludeError", "Failed to include item in briefing.")
      )
    } finally {
      setBatchReviewScope(null)
    }
  }, [checkedUpdates, invalidateWatchlists, selectedUnqueuedItemIds, selectedWatchlistId, t])

  const handleMarkStoryRead = (storyItems: ScrapedItem[]) => {
    if (batchReviewScope !== null || collectingAllFiltered) return
    void applyBatch("selected", storyItems.filter(canUseReader).map((item) => item.uid), "read")
  }

  const batchProgressPercent = useMemo(() => {
    if (!batchReviewProgress) return 0
    if (batchReviewProgress.total <= 0) return 0
    return Math.min(100, Math.round((batchReviewProgress.processed / batchReviewProgress.total) * 100))
  }, [batchReviewProgress])

  const batchProgressSummary = useMemo(() => {
    if (!batchReviewProgress) return null
    if (batchReviewProgress.phase === "running") {
      return t(
        "watchlists:items.batch.progressRunning",
        "Processing {{processed}} of {{total}} items ({{succeeded}} succeeded, {{failed}} failed).",
        {
          processed: batchReviewProgress.processed,
          total: batchReviewProgress.total,
          succeeded: batchReviewProgress.succeeded,
          failed: batchReviewProgress.failed
        }
      )
    }
    return t(
      "watchlists:reader.batchSummary",
      "{{succeeded}} of {{total}} updates succeeded, {{failed}} failed.",
      {
        succeeded: batchReviewProgress.succeeded,
        total: batchReviewProgress.total,
        failed: batchReviewProgress.failed
      }
    )
  }, [batchReviewProgress, t])

  const retryFailedBatchReview = () => {
    if (!batchReviewProgress?.failedItemIds.length) return
    const { scope, failedItemIds, action } = batchReviewProgress
    void applyBatch(scope, failedItemIds, action)
  }

  const handleSortModeChange = useCallback((nextSortMode: string) => {
    setSortMode(normalizeReaderSortMode(nextSortMode))
    setItemsPage(1)
  }, [])

  const applyViewPreset = useCallback((presetId: string) => {
    const preset = viewPresets.find((candidate) => candidate.id === presetId)
    if (!preset) return
    const view = preset.serverView
    if (view) {
      const filters = view.filters
      if (
        view.watchlist_id !== selectedWatchlistId ||
        (filters.search && filters.q && filters.search !== filters.q) ||
        (["todayUnread", "unread"].includes(preset.smartFilter) && filters.is_read === true) ||
        (preset.smartFilter === "reviewed" && filters.reviewed === false) ||
        (preset.smartFilter === "queued" && filters.queued_for_briefing === false)
      ) {
        message.warning(t("watchlists:reader.invalidView", "This saved view cannot be applied safely. Check the watchlist and filters."))
        return
      }
      setQueueRunFilter(view.filters.run_id ?? null)
    }
    setStoreSelectedSourceId(preset.sourceId)
    setSelectedGroupId(preset.sourceId == null ? (preset.groupId ?? null) : null)
    setStoreSmartFilter(preset.smartFilter)
    if (!allSources) setSavedView(view ?? null)
    setEffectiveSearchQuery(preset.searchQuery.trim())
    setStoreStatusFilter(preset.statusFilter)
    setSortMode(normalizeReaderSortMode(preset.sortMode))
    setStoreItemsSearch(preset.searchQuery)
    setItemsPage(1)
    setActivePresetId(preset.id)
  }, [
    allSources,
    selectedWatchlistId,
    setSavedView,
    setStoreItemsSearch,
    setStoreSelectedSourceId,
    setStoreSmartFilter,
    setStoreStatusFilter,
    setSortMode,
    t,
    viewPresets
  ])

  const saveCurrentView = useCallback(async () => {
    if (activePresetId && !isSystemItemsViewPresetId(activePresetId)) {
      const preset = viewPresets.find((candidate) => candidate.id === activePresetId)
      if (!preset) return
      const payload = buildCurrentServerViewPayload(preset.name)

      if (selectedWatchlistId != null && typeof preset.serverId === "number") {
        try {
          const updated = await updateWatchlistItemView(
            selectedWatchlistId,
            preset.serverId,
            payload
          )
          await invalidateWatchlists("saved-views")
          setSavedView(updated)
          setActivePresetId(toItemsViewPresetFromServer(updated).id)
          message.success(t("watchlists:items.savedViews.updated", "Saved view updated."))
        } catch (error) {
          console.error("Failed to update item saved view:", error)
          message.error(
            t("watchlists:items.savedViews.updateError", "Failed to update saved view.")
          )
        }
        return
      }

      setLocalViewPresets((prev) =>
        prev.map((candidate) =>
          candidate.id === activePresetId
            ? {
                ...candidate,
                sourceId: selectedSourceId,
                groupId: selectedSourceId == null ? selectedGroupId : null,
                smartFilter,
                statusFilter,
                sortMode,
                searchQuery
              }
            : candidate
        )
      )
      message.success(t("watchlists:items.savedViews.updated", "Saved view updated."))
      return
    }

    setNewViewName(
      t("watchlists:items.savedViews.defaultName", "My view")
    )
    saveViewTriggerRef.current = getFocusableActiveElement()
    setSaveViewModalOpen(true)
  }, [
    activePresetId,
    setSavedView,
    buildCurrentServerViewPayload,
    invalidateWatchlists,
    searchQuery,
    selectedSourceId,
    selectedWatchlistId,
    smartFilter,
    sortMode,
    statusFilter,
    t,
    viewPresets
  ])

  const openShortcuts = useCallback((source: "button" | "keyboard" = "button") => {
    const activeElement = getFocusableActiveElement()
    const shortcutsButton =
      shortcutsHelpButtonRef.current ||
      (typeof document !== "undefined"
        ? document.querySelector<HTMLButtonElement>(
            "[data-testid='watchlists-items-shortcuts-help']"
          )
        : null)
    if (source === "keyboard") {
      shortcutsTriggerRef.current = shortcutsButton || activeElement
    } else {
      shortcutsTriggerRef.current = activeElement || shortcutsButton
    }
    setShortcutsOpen(true)
  }, [])

  const closeShortcuts = useCallback(() => {
    setShortcutsOpen(false)
  }, [])

  const createViewPreset = useCallback(async () => {
    const trimmedName = newViewName.trim()
    if (!trimmedName) {
      message.error(
        t("watchlists:items.savedViews.nameRequired", "Saved view name is required.")
      )
      return
    }

    if (selectedWatchlistId != null) {
      try {
        const created = await createWatchlistItemView(
          selectedWatchlistId,
          buildCurrentServerViewPayload(trimmedName)
        )
        const createdPreset = toItemsViewPresetFromServer(created)
        await invalidateWatchlists("saved-views")
        setSavedView(created)
        setActivePresetId(createdPreset.id)
        setSaveViewModalOpen(false)
        setNewViewName("")
        message.success(t("watchlists:items.savedViews.created", "Saved view created."))
      } catch (error) {
        console.error("Failed to create item saved view:", error)
        message.error(
          t("watchlists:items.savedViews.createError", "Failed to create saved view.")
        )
      }
      return
    }

    const newPreset: ItemsViewPreset = {
      id: `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
      name: trimmedName,
      sourceId: selectedSourceId,
      smartFilter,
      statusFilter,
      sortMode,
      searchQuery
    }
    setLocalViewPresets((prev) => [newPreset, ...prev])
    setActivePresetId(newPreset.id)
    setSaveViewModalOpen(false)
    setNewViewName("")
    message.success(t("watchlists:items.savedViews.created", "Saved view created."))
  }, [
    setSavedView,
    buildCurrentServerViewPayload,
    invalidateWatchlists,
    newViewName,
    searchQuery,
    selectedSourceId,
    selectedWatchlistId,
    smartFilter,
    sortMode,
    statusFilter,
    t
  ])

  const deleteActiveView = useCallback(() => {
    if (!activePresetId) return
    if (isSystemItemsViewPresetId(activePresetId)) return
    const preset = viewPresets.find((candidate) => candidate.id === activePresetId)
    if (!preset) return
    modal.confirm({
      rootClassName: "watchlists-portal",
      title: t("watchlists:items.savedViews.deleteTitle", "Delete saved view?"),
      content: t(
        "watchlists:items.savedViews.deleteDescription",
        "Delete saved view \"{{name}}\"?",
        { name: preset.name }
      ),
      okText: t("common:delete", "Delete"),
      okButtonProps: { danger: true },
      cancelText: t("common:cancel", "Cancel"),
      onOk: async () => {
        if (selectedWatchlistId != null && typeof preset.serverId === "number") {
          await deleteWatchlistItemView(selectedWatchlistId, preset.serverId)
          setSavedView(null)
          await invalidateWatchlists("saved-views")
        } else {
          setLocalViewPresets((prev) => prev.filter((candidate) => candidate.id !== activePresetId))
        }
        setActivePresetId((prev) => (prev === activePresetId ? null : prev))
        message.success(t("watchlists:items.savedViews.deleted", "Saved view deleted."))
      }
    })
  }, [activePresetId, setSavedView, invalidateWatchlists, modal, selectedWatchlistId, t, viewPresets])

  const importLegacySavedViews = useCallback(async () => {
    if (selectedWatchlistId == null || legacyViewPresets.length === 0) return
    setImportingLocalViews(true)
    try {
      const results = await Promise.allSettled(
        legacyViewPresets.map((preset) =>
          createWatchlistItemView(
            selectedWatchlistId,
            buildServerItemViewCreatePayload(preset)
          )
        )
      )
      const importedIds = legacyViewPresets
        .filter((_, index) => results[index]?.status === "fulfilled")
        .map((preset) => preset.id)
      const failedCount = results.length - importedIds.length
      if (importedIds.length > 0) {
        setImportedLocalViewIds((prev) => ({
          ...prev,
          [selectedWatchlistId]: [...(prev[selectedWatchlistId] ?? []), ...importedIds]
        }))
        await invalidateWatchlists("saved-views")
        message.success(
          t("watchlists:items.savedViews.imported", "Imported {{count}} saved views.", {
            count: importedIds.length
          })
        )
      }
      if (failedCount > 0) {
        message.warning(
          t(
            "watchlists:items.savedViews.importPartialError",
            "{{count}} saved views could not be imported and can be retried.",
            {
              count: failedCount
            }
          )
        )
      }
    } catch (error) {
      console.error("Failed to import local item saved views:", error)
      message.error(
        t("watchlists:items.savedViews.importError", "Failed to import saved views.")
      )
    } finally {
      setImportingLocalViews(false)
    }
  }, [invalidateWatchlists, legacyViewPresets, selectedWatchlistId, t])

  const readerPaneRef = useRef<HTMLElement | null>(null)
  const scrollRowIntoView = useCallback((itemId: number, syncFocus = false) => {
    // Wait for the row to render as selected before measuring it.
    requestAnimationFrame(() => {
      const row = document.getElementById(itemRowId(itemId))
      row?.scrollIntoView?.({ block: "nearest" })
      if (syncFocus) {
        row?.querySelector<HTMLButtonElement>("button[aria-pressed]")?.focus?.({ preventScroll: true })
      }
    })
  }, [])

  const openItem = useCallback((itemId: number) => {
    setSelectedItemId(itemId)
    // Below lg (1024px), open the article in a clean slide-over drawer.
    if (window.matchMedia?.("(max-width: 1023px)").matches) {
      setMobileReaderOpen(true)
    }
  }, [])

  const retrySelectedSource = useCallback(async (sourceId: number) => {
    setRetryingSource(true)
    try {
      if (selectedWatchlistId != null) {
        await checkWatchlistSourcesNow([sourceId], { watchlist_id: selectedWatchlistId })
      } else {
        await checkWatchlistSourcesNow([sourceId])
      }
      message.success(t("watchlists:items.summaryOnly.retried", "Feed checked. New text appears if it could be read."))
      refreshItemsView()
    } catch (err) {
      console.error("Failed to check watchlist feed again:", err)
      message.error(t("watchlists:items.summaryOnly.retryError", "Could not check this feed. Try again later."))
    } finally {
      setRetryingSource(false)
    }
  }, [refreshItemsView, selectedWatchlistId, t])

  const moveSelectionBy = useCallback((offset: number, syncFocus = false) => {
    if (displayedItems.length === 0) return
    const currentIndex = displayedItems.findIndex((item) => item.id === selectedItemId)
    if (offset > 0 && currentIndex === displayedItems.length - 1 && itemsPage * itemsPageSize < itemsTotal) {
      pendingPageJumpRef.current = "first"
      setItemsPage((page) => page + 1)
      return
    }
    if (offset < 0 && currentIndex === 0 && itemsPage > 1) {
      pendingPageJumpRef.current = "last"
      setItemsPage((page) => Math.max(1, page - 1))
      return
    }
    const baseIndex =
      currentIndex === -1 ? (offset >= 0 ? 0 : displayedItems.length - 1) : currentIndex
    const nextIndex = Math.max(0, Math.min(displayedItems.length - 1, baseIndex + offset))
    const nextId = displayedItems[nextIndex]?.id ?? null
    setSelectedItemId(nextId)
    if (nextId != null) scrollRowIntoView(nextId, syncFocus)
  }, [displayedItems, itemsPage, itemsPageSize, itemsTotal, scrollRowIntoView, selectedItemId])

  const openSelectedItemOriginal = useCallback(() => {
    if (!selectedItem?.url) return
    openExternalUrl(selectedItem.url, "_blank", "noopener,noreferrer")
  }, [selectedItem])

  const buildUpdatesReturnPath = useCallback(
    (itemId?: number | null) => {
      const params = new URLSearchParams()
      params.set("tab", "updates")
      if (selectedWatchlistId != null) {
        params.set("watchlist", String(selectedWatchlistId))
      }
      if (itemId != null) {
        params.set("item_id", String(itemId))
      }
      return `/watchlists?${params.toString()}`
    },
    [selectedWatchlistId]
  )

  const dispatchChatWithSizeGuard = useCallback(
    (articles: WatchlistChatArticle[], itemId?: number | null) => {
      if (articles.length === 0) return
      const payload: WatchlistChatHandoffPayload = {
        articles,
        returnPath: buildUpdatesReturnPath(itemId)
      }
      const totalChars = getWatchlistChatTotalChars(payload)
      if (totalChars > WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD) {
        modal.confirm({
          rootClassName: "watchlists-portal",
          title: t("watchlists:items.chatSizeWarningTitle", "Large content warning"),
          content: t(
            "watchlists:items.chatSizeWarningContent",
            "Selected updates contain {{chars}} characters of content. This may use significant tokens. Continue with full content?",
            { chars: totalChars.toLocaleString() }
          ),
          okText: t("watchlists:items.chatSizeWarningOk", "Use full content"),
          cancelText: t("watchlists:items.chatSizeWarningCancel", "Cancel"),
          onOk: () => {
            void dispatchWatchlistChatHandoff(payload, navigate)
          }
        })
        return
      }
      void dispatchWatchlistChatHandoff(payload, navigate)
    },
    [buildUpdatesReturnPath, modal, navigate, t]
  )

  const handleChatAboutItem = useCallback(
    (item: ScrapedItem) => {
      const rawContent = item.content || item.summary || ""
      const cleanContent = rawContent ? stripHtmlForChatContext(rawContent) : undefined
      const article: WatchlistChatArticle = {
        title: item.title || undefined,
        url: item.url || undefined,
        content: cleanContent || undefined,
        sourceType: "item",
        mediaId: item.media_id ?? undefined
      }
      if (!article.title && !article.content) return
      dispatchChatWithSizeGuard([article], item.id)
    },
    [dispatchChatWithSizeGuard]
  )

  const handleChatAboutSelected = useCallback(() => {
    const selected = items.filter((item) => selectedItemIdSet.has(item.id))
    if (selected.length === 0) return
    const articles: WatchlistChatArticle[] = selected.map((item) => {
      const rawContent = item.content || item.summary || ""
      const cleanContent = rawContent ? stripHtmlForChatContext(rawContent) : undefined
      return {
        title: item.title || undefined,
        url: item.url || undefined,
        content: cleanContent || undefined,
        sourceType: "item" as const,
        mediaId: item.media_id ?? undefined
      }
    })
    dispatchChatWithSizeGuard(articles)
  }, [dispatchChatWithSizeGuard, items, selectedItemIdSet])

  const openSelectedItemMonitor = useCallback(() => {
    if (!selectedItem) return
    setActiveTab("jobs")
    openJobForm(selectedItem.job_id)
  }, [openJobForm, selectedItem, setActiveTab])

  const openSelectedItemRun = useCallback(() => {
    if (!selectedItem) return
    setRunsJobFilter(selectedItem.job_id)
    setRunsStatusFilter(null)
    setActiveTab("runs")
    openRunDetail(selectedItem.run_id)
  }, [
    openRunDetail,
    selectedItem,
    setActiveTab,
    setRunsJobFilter,
    setRunsStatusFilter
  ])

  const openSelectedItemOutputs = useCallback(() => {
    if (!selectedItem) return
    setOutputsJobFilter(selectedItem.job_id)
    setOutputsRunFilter(selectedItem.run_id)
    setActiveTab("outputs")
  }, [selectedItem, setActiveTab, setOutputsJobFilter, setOutputsRunFilter])

  const openAlertsTab = useCallback(() => {
    if (selectedItem) {
      setAlertsFilter?.({ itemId: selectedItem.id })
    }
    setActiveTab("alerts")
  }, [selectedItem, setActiveTab, setAlertsFilter])

  const openQuickCreateFlow = useCallback(() => {
    setActiveTab("sources")
    openSourceForm()
  }, [openSourceForm, setActiveTab])

  const shortcutRows = useMemo(
    () => [
      {
        keys: "j / k",
        description: t(
          "watchlists:items.shortcuts.nextPrevious",
          "Move to next or previous update in the list."
        )
      },
      {
        keys: "m",
        description: t(
          "watchlists:items.shortcuts.toggleReviewed",
          "Toggle read / unread state for the selected update."
        )
      },
      {
        keys: "s",
        description: t(
          "watchlists:items.shortcuts.toggleQueue",
          "Star or toggle briefing queue for the selected update."
        )
      },
      {
        keys: "c",
        description: t(
          "watchlists:items.shortcuts.chat",
          "Open Chat about the selected update."
        )
      },
      {
        keys: "/",
        description: t(
          "watchlists:items.shortcuts.focusSearch",
          "Focus the updates search box."
        )
      },
      {
        keys: "x",
        description: t(
          "watchlists:items.shortcuts.toggleSelect",
          "Toggle checkbox selection for the selected update."
        )
      },
      {
        keys: "Shift + A",
        description: t(
          "watchlists:items.shortcuts.markPageRead",
          "Mark all visible updates on this page as read."
        )
      },
      {
        keys: "o",
        description: t(
          "watchlists:items.shortcuts.openOriginal",
          "Open the selected update in a new tab."
        )
      },
      {
        keys: "r",
        description: t(
          "watchlists:items.shortcuts.refresh",
          "Refresh feeds, updates, and smart counts."
        )
      },
      {
        keys: "n",
        description: t(
          "watchlists:items.shortcuts.newFlow",
          "Start a new feed flow by opening Add Source."
        )
      }
    ],
    [t]
  )

  useItemsKeyboardNav({
    isBlockedTarget: (target) => !active || editing || reviewRequired || isShortcutBlockedTarget(target),
    shortcutsOpen,
    closeShortcuts,
    selectedItem,
    selectedItemIdSet,
    updatingItemId,
    batchReviewScope,
    searchInputRef,
    onMoveSelectionBy: moveSelectionBy,
    onMarkPageRead: () => {
      if (batchReviewScope !== null || collectingAllFiltered) return
      void applyBatch("page", sortedItems.filter(canUseReader).map((item) => item.uid), "read")
    },
    onToggleRead: (item) => {
      void handleReaderAction(item, item.is_read ? "unread" : "read")
    },
    onToggleBriefingQueue: (item) => {
      void handleToggleBriefingQueue(item)
    },
    onChatAboutItem: handleChatAboutItem,
    onToggleItemSelected: handleToggleItemSelected,
    onOpenOriginal: openSelectedItemOriginal,
    onRefresh: refreshItemsView,
    onQuickCreate: openQuickCreateFlow
  })

  const smartFeedRows: Array<{
    key: SmartFeedFilter
    label: string
    count: number
    icon: React.ReactNode
    tier: "primary" | "secondary"
  }> = [
    {
      key: "todayUnread",
      label: t("watchlists:items.unreadToday", "New today"),
      count: smartCounts.todayUnread,
      icon: <Sun className="h-4 w-4" aria-hidden="true" />,
      tier: "primary"
    },
    {
      key: "unread",
      label: t("watchlists:items.unread", "All Unread"),
      count: smartCounts.unread,
      icon: <Inbox className="h-4 w-4" aria-hidden="true" />,
      tier: "primary"
    },
    {
      key: "alertMatches",
      label: t("watchlists:items.alertMatches", "Alert matches"),
      count: smartCounts.alertMatches,
      icon: <Bell className="h-4 w-4" aria-hidden="true" />,
      tier: "primary"
    },
    {
      key: "queued",
      label: t("watchlists:items.reportQueue", "Report queue"),
      count: smartCounts.queued,
      icon: <Bookmark className="h-4 w-4" aria-hidden="true" />,
      tier: "primary"
    },
    {
      key: "today",
      label: t("watchlists:items.today", "Collected today"),
      count: smartCounts.today,
      icon: <Clock className="h-3.5 w-3.5" aria-hidden="true" />,
      tier: "secondary"
    },
    {
      key: "needsReview",
      label: t("watchlists:reader.needsReview", "Needs review"),
      count: smartCounts.needsReview,
      icon: <Inbox className="h-3.5 w-3.5" aria-hidden="true" />,
      tier: "secondary"
    },
    {
      key: "reviewed",
      label: t("watchlists:reader.reviewedState", "Reviewed"),
      count: smartCounts.reviewed,
      icon: <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />,
      tier: "secondary"
    },
    {
      key: "all",
      label: t("watchlists:items.filters.all", "All"),
      count: smartCounts.all,
      icon: <Layers className="h-3.5 w-3.5" aria-hidden="true" />,
      tier: "secondary"
    }
  ]

  const activeListFilterCount =
    (statusFilter !== "all" ? 1 : 0) +
    (groupStories ? 1 : 0) +
    (showHiddenNoise ? 1 : 0)

  const selectedItemIndex = useMemo(
    () => (selectedItem ? displayedItems.findIndex((entry) => entry.id === selectedItem.id) : -1),
    [displayedItems, selectedItem]
  )
  const canMovePrev = selectedItemIndex > 0
  const canMoveNext =
    selectedItemIndex >= 0 && selectedItemIndex < displayedItems.length - 1

  const handleToggleStoryCollapsed = useCallback((itemId: number) => {
    setCollapsedStories((prev) => ({
      ...prev,
      [itemId]: !prev[itemId]
    }))
  }, [])

  const renderArticleContent = (articleItem: ScrapedItem, inDrawer = false) => {
    const statusBadge = getItemStatusBadge(articleItem.status, t)
    const isSavedToReadingList = savedToReadingListIds.includes(articleItem.id)
    const isSavedToNotes = savedToNotesIds.includes(articleItem.id)
    const isStarred = Boolean(articleItem.queued_for_briefing)
    const sourceName =
      sourceNameById.get(articleItem.source_id) ||
      t("watchlists:items.unknownSource", "Unknown source")

    return (
      <ItemsReaderPane
        articleItem={articleItem}
        inDrawer={inDrawer}
        rowId={itemRowId(articleItem.id)}
        sourceName={sourceName}
        domain={getDomain(articleItem.url)}
        formattedDate={formatReaderDate(articleItem.published_at || articleItem.created_at)}
        statusBadge={statusBadge}
        isStarred={isStarred}
        isSavedToReadingList={isSavedToReadingList}
        isSavedToNotes={isSavedToNotes}
        summaryOnly={isSummaryOnly(articleItem)}
        retryingSource={retryingSource}
        updatingItemId={updatingItemId}
        savingToReadingListId={savingToReadingListId}
        savingToNotesId={savingToNotesId}
        hasAlert={hasAlertSummary(articleItem.alert_summary)}
        alertSeverity={getHighestSeverity(articleItem.alert_summary)}
        alertSummaryLabel={formatAlertSummaryLabel(articleItem.alert_summary)}
        severityBadgeVariant={severityBadgeVariant}
        previewImage={selectedItemPreviewImage}
        rawBody={selectedItemRawBody}
        bodyIsHtml={selectedItemBodyIsHtml}
        sanitizedBodyHtml={selectedItemBodyHtml}
        onToggleBriefingQueue={(item) => void handleToggleBriefingQueue(item)}
        onSaveToReadingList={(item) => void handleSaveToReadingList(item)}
        onSaveToNotes={(item) => void handleSaveToNotes(item)}
        onSeedAlert={(item) => {
          setAlertSeed({ title: item.title || "", sourceId: item.source_id })
          setActiveTab("alerts")
        }}
        onOpenOriginal={openSelectedItemOriginal}
        onChatAboutItem={handleChatAboutItem}
        onReaderAction={(action) => void handleReaderAction(articleItem, action)}
        readerBusy={updatingItemId !== null || batchReviewScope !== null || collectingAllFiltered}
        onRetrySource={(sourceId) => void retrySelectedSource(sourceId)}
        onOpenAlertsTab={openAlertsTab}
        onJumpMonitor={openSelectedItemMonitor}
        onJumpRun={openSelectedItemRun}
        onJumpOutputs={openSelectedItemOutputs}
        t={t}
      />
    )
  }

  const reportAction = selectedItemIds.length > 0 && (
    <Button
      type="primary"
      size={isConstrained ? "large" : "small"}
      disabled={!canReport}
      data-testid="watchlists-items-report-selected"
      onClick={() => canReport && setReport({
        runId: checkedRun,
        ids: checkedUpdates.map(item => item.id),
        combined: combinesRuns ? checkedUpdates : undefined
      })}
    >
      {replacementReport
        ? t("watchlists:outputs.createReplacement", "New report from {{count}}", { count: selectedItemIds.length })
        : t("watchlists:items.batch.report", "Report from {{count}}", { count: selectedItemIds.length })}
    </Button>
  )

  if (!active) return null
  if (reviewRequired) return <ReaderUpgrade onResolved={onUpgrade} />

  return (
    <div className="space-y-3" data-testid="watchlists-items-tab">
      {replacementReport && (
        <ReplacementReportNotice title={replacementReport} onCancel={() => setReplacementReport(null)} />
      )}
      {isConstrained && reportAction && createPortal(
        <div data-tutorial-prompt-blocker="active" className="fixed end-4 z-30 bottom-[calc(1rem+env(safe-area-inset-bottom))] shadow-lg">
          {reportAction}
        </div>,
        document.body
      )}
      {report && (
        <ReportBuilderDrawer
          open
          selectedWatchlist={containers.data?.items.find(item => item.id === selectedWatchlistId)}
          scopeId={selectedWatchlistId ?? undefined}
          defaultRunId={report.runId}
          fixedItemIds={report.ids}
          combinedItems={report.combined}
          onClose={() => setReport(null)}
          onCreated={output => {
            setReport(null)
            void invalidateWatchlists("outputs", "runs", "overview")
            setOutputsRunFilter(output.run_id)
            setOutputsJobFilter(output.job_id ?? null)
            setReplacementReport(null)
            openOutputPreview(output.id)
            setActiveTab("outputs")
          }}
        />
      )}
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="sr-only"
        data-testid="watchlists-items-live-region"
      >
        {itemsLiveAnnouncement}
      </div>

      <div
        className="overflow-hidden rounded-2xl border border-border bg-surface"
        data-testid="watchlists-items-layout">
        <div className="grid grid-cols-1 lg:h-[calc(100dvh-14.5rem)] lg:min-h-[540px] lg:grid-cols-[minmax(340px,40%)_minmax(0,1fr)] lg:grid-rows-[auto_minmax(0,1fr)] xl:grid-cols-[240px_minmax(360px,34%)_minmax(0,1fr)] xl:grid-rows-1">
          <ItemsSidebar
            filtersOpen={filtersOpen}
            onToggleFiltersOpen={() => setFiltersOpen((open) => !open)}
            selectedSourceName={selectedSourceName}
            smartFeedRows={smartFeedRows}
            smartFilter={smartFilter}
            onSmartFilterChange={(key) => handleSmartFilterChange(key as SmartFeedFilter)}
            activePresetId={activePresetId}
            activePresetIsSystem={activePresetIsSystem}
            viewPresetOptions={viewPresetOptions}
            viewPresetsLoading={viewPresetsLoading}
            onSelectPreset={(presetId) => {
              if (!presetId) {
                if (!allSources) setSavedView(null)
                setActivePresetId(null)
                return
              }
              applyViewPreset(presetId)
            }}
            onSaveCurrentView={saveCurrentView}
            onDeleteActiveView={deleteActiveView}
            canImportLocalViews={selectedWatchlistId != null && legacyViewPresets.length > 0}
            importingLocalViews={importingLocalViews}
            onImportLocalViews={() => void importLegacySavedViews()}
            groups={groups}
            selectedGroupId={selectedGroupId}
            onGroupSelect={handleGroupSelect}
            sourceSearch={sourceSearch}
            onSourceSearchChange={setSourceSearch}
            sourceListRef={sourceListRef}
            onExpandSources={expandVisibleSourcesIfNeeded}
            selectedSourceId={selectedSourceId}
            onSourceSelect={handleSourceSelect}
            allFeedsCount={smartCounts.all}
            sourcesLoading={sourcesLoading}
            orderedSourcesCount={orderedSources.length}
            visibleSources={visibleSources}
            hasCollapsedSources={hasCollapsedSources}
            sourcesCappedAtLimit={sourcesCappedAtLimit}
            sourceLoadMaxItems={SOURCE_LOAD_MAX_ITEMS}
            getDomain={getDomain}
            t={t}
          />

          <section
            className="flex min-h-0 flex-col border-b border-border p-3 lg:border-b-0 lg:border-r"
            aria-label={t("watchlists:items.articleListRegionAria", "Updates list and triage controls")}
            data-testid="watchlists-items-list-pane">
            <div className="mb-2 space-y-2 pb-1 lg:max-h-[75%] lg:overflow-y-auto">
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-baseline gap-2">
                  <h2 className="truncate text-lg font-semibold text-text">{selectedSourceName}</h2>
                  <span className="shrink-0 text-sm text-text-muted">
                    {t("watchlists:items.unreadCount", "{{count}} unread", {
                      count: currentUnreadCount
                    })}
                  </span>
                </div>
                <div className="flex shrink-0 items-center">
                  <Tooltip title={t("watchlists:items.shortcuts.readerHelpHint", "Reader keyboard shortcuts")}>
                    <Button
                      ref={shortcutsHelpButtonRef}
                      type="text"
                      icon={<Keyboard className="h-4 w-4" aria-hidden />}
                      aria-label={t("watchlists:items.shortcuts.button", "Shortcuts")}
                      onClick={() => openShortcuts("button")}
                      data-testid="watchlists-items-shortcuts-help"
                    />
                  </Tooltip>
                  <Tooltip title={t("common:refresh", "Refresh")}>
                    <Button
                      type="text"
                      icon={<RefreshCw className="h-4 w-4" aria-hidden />}
                      aria-label={t("common:refresh", "Refresh")}
                      onClick={refreshItemsView}
                      loading={sourcesQuery.isFetching || itemsQuery.isFetching}
                    />
                  </Tooltip>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Search
                  ref={searchInputRef}
                  placeholder={t("watchlists:items.searchPlaceholder", "Search updates...")}
                  value={itemsSearch}
                  onChange={(event) => {
                    setStoreItemsSearch(event.target.value)
                    setItemsPage(1)
                  }}
                  allowClear
                  className="min-w-[160px] flex-1"
                />
                <Select<ReaderSortMode>
                  size="small"
                  value={sortMode}
                  options={[
                    {
                      label: t("watchlists:items.sort.newest", "Newest first"),
                      value: "newest"
                    },
                    {
                      label: t("watchlists:items.sort.unreadFirst", "Unread first"),
                      value: "unreadFirst"
                    },
                    {
                      label: t("watchlists:items.sort.alertSeverity", "Alert severity"),
                      value: "alertSeverity"
                    },
                    {
                      label: t("watchlists:items.sort.oldest", "Oldest first"),
                      value: "oldest"
                    }
                  ]}
                  onChange={(nextSortMode) => handleSortModeChange(nextSortMode)}
                  className="min-w-[132px]"
                  aria-label={t("watchlists:items.sort.label", "Sort")}
                  data-testid="watchlists-items-sort-select"
                />
                <Button
                  size="small"
                  type={pipelineFiltersOpen || activeListFilterCount > 0 ? "default" : "text"}
                  icon={<SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />}
                  aria-expanded={pipelineFiltersOpen || statusFilter !== "all"}
                  onClick={() =>
                    setPipelineFiltersOpen((open) => {
                      const next = !open
                      if (next && selectedItemIds.length === 0) {
                        setToolsOpen(false)
                      }
                      return next
                    })
                  }
                  data-testid="watchlists-items-pipeline-filters-toggle"
                >
                  <span>{t("watchlists:items.filtersAndDisplay", "Filters")}</span>
                  {activeListFilterCount > 0 && (
                    <Badge variant="primary" size="sm" className="ms-1">
                      {activeListFilterCount}
                    </Badge>
                  )}
                </Button>
              </div>

              {(groupStories && storiesQuery.isError) ||
              (groupStories && stories && arranged.feedsByFirstItem.size === 0) ? (
                <div className="text-xs text-text-muted" role="status">
                  {groupStories && storiesQuery.isError
                    ? t(
                        "watchlists:items.stories.error",
                        "Stories could not be grouped. Showing every update."
                      )
                    : t(
                        "watchlists:items.stories.none",
                        "No story on this page is in more than one feed."
                      )}
                </div>
              ) : null}

              {(pipelineFiltersOpen || statusFilter !== "all") && (
                <div className="space-y-2.5 rounded-lg border border-border bg-surface2/50 p-2.5">
                  <div className="overflow-x-auto pb-0.5">
                    <Segmented<ReaderStatusFilter>
                      size="small"
                      style={{ width: "max-content" }}
                      className="min-w-max"
                      aria-label={t("watchlists:items.filters.label", "Collected text")}
                      value={statusFilter}
                      onChange={(value) => handleStatusChange(value)}
                      data-testid="watchlists-items-pipeline-filters"
                      options={[
                        { label: t("watchlists:items.filters.all", "All"), value: "all" },
                        { label: t("watchlists:items.filters.ingested", "Full text"), value: "ingested" },
                        { label: t("watchlists:items.filters.summary", "Summary"), value: "error" },
                        { label: t("watchlists:items.filters.filtered", "Filtered out"), value: "filtered" },
                        { label: t("watchlists:items.filters.duplicates", "Duplicates"), value: "duplicate" }
                      ]}
                    />
                  </div>
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
                    <div className="flex items-center gap-1.5">
                      <span className="text-xs text-text-muted">
                        {t("watchlists:items.descriptionRows", "Description rows")}
                      </span>
                      <Select<number>
                        aria-label={t("watchlists:items.descriptionRows", "Description rows")}
                        size="small"
                        className="min-w-[3.5rem]"
                        virtual={false}
                        options={DESCRIPTION_ROW_OPTIONS}
                        value={descriptionRows}
                        onChange={(value) => {
                          setDescriptionRows(value)
                          try {
                            window.localStorage.setItem(DESCRIPTION_ROWS_STORAGE_KEY, String(value))
                          } catch {
                            // The display setting also works when browser storage is unavailable.
                          }
                        }}
                      />
                    </div>
                    <Checkbox
                      checked={groupStories}
                      onChange={(event) => {
                        setGroupStories(event.target.checked)
                        try {
                          window.localStorage.setItem(ITEMS_GROUP_STORIES_STORAGE_KEY, event.target.checked ? "1" : "0")
                        } catch {
                          // Ignore storage write errors (private browsing, quota, etc.)
                        }
                      }}
                    >
                      {t("watchlists:items.stories.group", "Group by story")}
                    </Checkbox>
                    <Tooltip
                      title={t(
                        "watchlists:items.showHiddenTooltip",
                        "Include filtered and duplicate items excluded from the default feed"
                      )}
                    >
                      <Checkbox
                        checked={showHiddenNoise}
                        onChange={(event) => {
                          setShowHiddenNoise(event.target.checked)
                          setItemsPage(1)
                        }}
                        data-testid="watchlists-items-show-hidden"
                      >
                        {t("watchlists:items.showHidden", "Show hidden")}
                      </Checkbox>
                    </Tooltip>
                  </div>
                </div>
              )}

              {smartFilter === "queued" && (
                <div className="flex flex-wrap items-center gap-2">
                  <Select<number>
                    data-testid="watchlists-items-queue-run-filter"
                    aria-label={t("watchlists:items.queue.runPlaceholder", "Select run")}
                    placeholder={t("watchlists:items.queue.runPlaceholder", "Select run")}
                    value={queueRunFilter ?? undefined}
                    onChange={(value) =>
                      handleQueueRunFilterChange(
                        typeof value === "number" ? value : null
                      )
                    }
                    allowClear
                    loading={runsLoading}
                    className="min-w-[200px]"
                    options={queueRunOptions}
                  />
                  <Button
                    size="small"
                    data-testid="watchlists-items-queue-generate-report"
                    disabled={!queueRunFilter || !!replacementReport}
                    onClick={() => queueRunFilter && setReport({ runId: queueRunFilter })}
                  >
                    {t("watchlists:items.queue.generateReport", "Generate report from queue")}
                  </Button>
                </div>
              )}

              {undoBatch && (
                <div
                  role="status"
                  aria-live="polite"
                  className="flex items-center justify-between gap-2 rounded-lg border border-primary/30 bg-primary/10 px-3 py-1.5 text-xs text-text"
                  data-testid="watchlists-items-undo-bar"
                >
                  <span>{undoBatch.messageText}</span>
                  <div className="flex items-center gap-1">
                    <Button
                      size="small"
                      type="link"
                      className="!text-primaryStrong dark:!text-primary"
                      loading={undoingBatch}
                      onClick={() => void handleUndoBatch()}
                      data-testid="watchlists-items-undo-button"
                    >
                      {t("common:undo.action", "Undo")}
                    </Button>
                    <Button
                      size="small"
                      type="text"
                      onClick={() => setUndoBatch(null)}
                    >
                      {t("common:dismiss", "Dismiss")}
                    </Button>
                  </div>
                </div>
              )}

              {/* Hide the triage machinery only when there is genuinely
                  nothing to triage: no feeds AND no (historical) items -
                  deleting all sources does not delete collected items. */}
              {!(trulyEmptyWatchlists && !itemsLoading && items.length === 0) ? (
                <ItemsBulkBar
                  toolsOpen={toolsOpen}
                  onToggleToolsOpen={() => setToolsOpen((open) => !open)}
                  allPageItemsSelected={allPageItemsSelected}
                  somePageItemsSelected={somePageItemsSelected}
                  selectedCount={selectedItemIds.length}
                  isConstrained={isConstrained}
                  reportAction={reportAction}
                  canReport={canReport}
                  batchAction={batchAction}
                  onBatchAction={setBatchAction}
                  selectedTargetCount={selectedTargets.length}
                  pageTargetCount={pageTargets.length}
                  selectedUnqueuedCount={selectedWatchlistId == null ? 0 : selectedUnqueuedItemIds.length}
                  readerAvailable={readerAvailable}
                  itemsTotal={itemsTotal}
                  batchReviewScope={batchReviewScope}
                  collectingAllFiltered={collectingAllFiltered}
                  batchReviewProgress={batchReviewProgress}
                  batchProgressPercent={batchProgressPercent}
                  batchProgressSummary={batchProgressSummary}
                  onToggleSelectPage={handleToggleSelectPage}
                  onApplySelected={() => void applyBatch("selected", selectedTargets.map((item) => item.uid))}
                  onQueueSelectedForBriefing={() => void handleQueueSelectedForBriefing()}
                  onApplyPage={() => void applyBatch("page", pageTargets.map((item) => item.uid))}
                  onApplyAllFiltered={() => void handleAllFiltered()}
                  onChatAboutSelected={handleChatAboutSelected}
                  onRetryFailedBatchReview={retryFailedBatchReview}
                  onDismissBatchProgress={() => setBatchReviewProgress(null)}
                  t={t}
                />
              ) : null}
            </div>

            <div
              ref={itemsListScrollRef}
              className={`min-h-0 flex-1 space-y-1 pr-1 lg:overflow-y-auto ${isConstrained && reportAction ? "pb-[calc(5rem+env(safe-area-inset-bottom))]" : ""}`}
              role="region"
              aria-label={t("watchlists:items.articleListAria", "Updates list")}
              data-testid="watchlists-items-list">
              {itemsLoading ? (
                <div className="flex items-center justify-center py-12">
                  <Spin />
                </div>
              ) : itemsQuery.isError ? (
                <div className="p-2" data-testid="watchlists-items-load-error">
                  <Alert
                    variant="error"
                    title={t("watchlists:items.fetchError", "Failed to load updates")}
                    action={{
                      label: t("watchlists:errors.retry", "Retry"),
                      onClick: refreshItemsView,
                      loading: itemsQuery.isFetching
                    }}
                  />
                </div>
              ) : displayedItems.length === 0 ? (
                (() => {
                  const hasActiveItemFilter = Boolean(
                    itemsSearch.trim() ||
                      statusFilter !== "all" ||
                      selectedSourceId != null ||
                      selectedGroupId != null ||
                      smartFilter !== "all" ||
                      showHiddenNoise
                  )
                  return (
                    <Empty
                      image={Empty.PRESENTED_IMAGE_SIMPLE}
                      description={
                        trulyEmptyWatchlists
                          ? t(
                              "watchlists:items.emptyNoWatchlists",
                              "No watchlist feeds yet. Create a watchlist to start collecting updates."
                            )
                          : t("watchlists:items.empty", "No updates found")
                      }
                    >
                      {trulyEmptyWatchlists ? (
                        <Button type="primary" onClick={openQuickCreateFlow}>
                          {t("watchlists:items.createWatchlist", "Create a watchlist")}
                        </Button>
                      ) : hasActiveItemFilter ? (
                        <Button
                          size="small"
                          onClick={() => {
                            setStoreItemsSearch("")
                            handleStatusChange("all")
                            handleSourceSelect(null)
                            handleGroupSelect(null)
                            handleSmartFilterChange("all")
                            setShowHiddenNoise(false)
                            setItemsPage(1)
                          }}
                        >
                          {t("watchlists:jobs.clearFilters", "Clear filters")}
                        </Button>
                      ) : null}
                    </Empty>
                  )
                })()
              ) : (() => {
                const renderItemRow = (item: ScrapedItem) => {
                  const sourceLabel =
                    sourceNameById.get(item.source_id) ||
                    t("watchlists:items.unknownSource", "Unknown source")
                  const alertSummary = item.alert_summary
                  return (
                    <ItemsListRow
                      key={selectionKey(item)}
                      item={item}
                      rowId={itemRowId(item.id)}
                      selected={item.id === selectedItemId}
                      checked={selectedItemIdSet.has(item.id)}
                      isStoryMember={arranged.storyItemIds.has(item.id)}
                      storyFeeds={arranged.feedsByFirstItem.get(item.id)}
                      storyMembers={arranged.storyByFirstItem.get(item.id)}
                      isStoryCollapsed={Boolean(collapsedStories[item.id])}
                      sourceLabel={sourceLabel}
                      description={itemDescriptionsById.get(item.id)}
                      imageUrl={itemImagesById.get(item.id)}
                      timestampLabel={renderItemTimestamp(item, t)}
                      descriptionRows={descriptionRows}
                      alertSeverity={getHighestSeverity(alertSummary)}
                      alertSummaryLabel={
                        hasAlertSummary(alertSummary) ? formatAlertSummaryLabel(alertSummary) : null
                      }
                      severityBadgeVariant={severityBadgeVariant}
                      onToggleStoryCollapsed={handleToggleStoryCollapsed}
                      onMarkStoryRead={handleMarkStoryRead}
                      onToggleSelected={handleToggleItemSelected}
                      onOpenItem={openItem}
                      t={t}
                    />
                  )
                }

                if (useVirtualizedList) {
                  return (
                    <div
                      data-testid="watchlists-items-virtual-container"
                      style={{
                        height: `${rowVirtualizer.getTotalSize()}px`,
                        width: "100%",
                        position: "relative"
                      }}
                    >
                      {virtualRows.map((virtualRow) => {
                        const item = displayedItems[virtualRow.index]
                        if (!item) return null
                        return (
                          <div
                            key={selectionKey(item)}
                            data-index={virtualRow.index}
                            ref={rowVirtualizer.measureElement}
                            style={{
                              position: "absolute",
                              top: 0,
                              left: 0,
                              width: "100%",
                              transform: `translateY(${virtualRow.start}px)`
                            }}
                          >
                            {renderItemRow(item)}
                          </div>
                        )
                      })}
                    </div>
                  )
                }

                return displayedItems.map((item) => renderItemRow(item))
              })()}
            </div>

            <div className="mt-3">
              <div className="mb-2 flex items-center justify-end gap-2">
                <span className="text-xs text-text-muted">
                  {t("watchlists:items.pageSizeLabel", "Items per page")}
                </span>
                <Select
                  size="small"
                  aria-label={t("watchlists:items.pageSizeLabel", "Items per page")}
                  value={itemsPageSize}
                  options={pageSizeOptions}
                  onChange={(nextPageSize) => {
                    setItemsPage(1)
                    setItemsPageSize(nextPageSize)
                  }}
                  className="min-w-[132px]"
                  data-testid="watchlists-items-page-size-select"
                />
              </div>
              <Pagination
                current={itemsPage}
                pageSize={itemsPageSize}
                total={itemsTotal}
                onChange={(page) => setItemsPage(page)}
                showSizeChanger={false}
                size="small"
                showTotal={(total) =>
                  t("watchlists:items.totalItems", "{{total}} items", { total, count: total })
                }
              />
            </div>
          </section>

          <section
            ref={readerPaneRef}
            className="hidden min-h-0 min-w-0 scroll-mt-4 p-5 lg:block lg:overflow-y-auto"
            aria-label={t("watchlists:items.readerRegionAria", "Update reader")}
            data-testid="watchlists-items-reader-pane"
          >
            {itemsLoading && !selectedItem ? (
              <div className="flex h-full items-center justify-center">
                <Spin />
              </div>
            ) : !selectedItem ? (
              <div className="flex h-full items-center justify-center">
                <Empty
                  description={t(
                    "watchlists:items.selectPrompt",
                    "Select an item to view its content"
                  )}
                />
              </div>
            ) : mobileReaderOpen ? null : (
              renderArticleContent(selectedItem, false)
            )}
          </section>
        </div>
      </div>

      {/* Mobile / Narrow-viewport Slide-Over Article Drawer (< 1024px) */}
      <Drawer
        rootClassName="watchlists-portal"
        open={mobileReaderOpen && Boolean(selectedItem)}
        onClose={() => setMobileReaderOpen(false)}
        size="100%"
        placement="right"
        destroyOnHidden
        data-testid="watchlists-items-mobile-reader-drawer"
        title={
          <div className="flex items-center justify-between gap-2">
            <Button
              size="small"
              onClick={() => setMobileReaderOpen(false)}
              data-testid="watchlists-items-mobile-reader-close"
            >
              {t("watchlists:items.backToList", "Back to list")}
            </Button>
            <div className="flex items-center gap-1">
              <Button
                size="small"
                icon={<ChevronLeft className="h-4 w-4" />}
                disabled={!canMovePrev}
                onClick={() => moveSelectionBy(-1)}
                aria-label={t("watchlists:items.previousUpdate", "Previous update")}
                data-testid="watchlists-items-mobile-reader-prev"
              >
                {t("common:previous", "Prev")}
              </Button>
              <Button
                size="small"
                icon={<ChevronRight className="h-4 w-4" />}
                disabled={!canMoveNext}
                onClick={() => moveSelectionBy(1)}
                aria-label={t("watchlists:items.nextUpdate", "Next update")}
                data-testid="watchlists-items-mobile-reader-next"
              >
                {t("common:next", "Next")}
              </Button>
            </div>
          </div>
        }
      >
        {selectedItem && renderArticleContent(selectedItem, true)}
      </Drawer>

      {shortcutsHintVisible && (
        <div
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-surface/70 px-3 py-2"
          data-testid="watchlists-items-shortcuts-hint-strip"
        >
          <p className="text-sm text-text-muted">
            {t(
              "watchlists:items.shortcuts.readerHintStrip",
              "Shortcuts: j/k navigate, m toggles read, s stars/queues, c chats, / searches, o opens original."
            )}
          </p>
          <Space size="small">
            <Button
              size="small"
              type="link"
              className="!text-primaryStrong dark:!text-primary"
              onClick={() => openShortcuts("button")}
              data-testid="watchlists-items-shortcuts-hint-open"
            >
              {t("watchlists:items.shortcuts.openPanel", "View all")}
            </Button>
            <Button
              size="small"
              onClick={() => setShortcutsHintVisible(false)}
              data-testid="watchlists-items-shortcuts-hint-dismiss"
            >
              {t("watchlists:items.shortcuts.dismissHint", "Dismiss")}
            </Button>
          </Space>
        </div>
      )}
      {!shortcutsHintVisible && (
            <Button
              size="small"
              onClick={() => setShortcutsHintVisible(true)}
              data-testid="watchlists-items-shortcuts-hint-restore"
            >
              {t("watchlists:items.shortcuts.restoreHint", "Show shortcut hints")}
            </Button>
          )}

      <Modal
        rootClassName="watchlists-portal"
        title={t("watchlists:items.savedViews.saveTitle", "Save current view")}
        open={saveViewModalOpen}
        onCancel={() => {
          setSaveViewModalOpen(false)
          setNewViewName("")
        }}
        onOk={createViewPreset}
        okText={t("watchlists:items.savedViews.save", "Save view")}
        cancelText={t("common:cancel", "Cancel")}
        destroyOnHidden
      >
        <div className="space-y-2" data-testid="watchlists-items-view-save-modal">
          <p className="text-sm text-text-muted">
            {t(
              "watchlists:items.savedViews.saveDescription",
              "Save the current source, smart feed, status, and search filters."
            )}
          </p>
          <Input
            aria-label={t("watchlists:items.savedViews.nameAria", "Saved view name")}
            value={newViewName}
            onChange={(event) => setNewViewName(event.target.value)}
            placeholder={t("watchlists:items.savedViews.namePlaceholder", "Daily triage")}
            maxLength={64}
            autoFocus
            data-testid="watchlists-items-view-name-input"
          />
        </div>
      </Modal>

      <Modal
        rootClassName="watchlists-portal"
        title={t("watchlists:items.shortcuts.title", "Keyboard shortcuts")}
        open={shortcutsOpen}
        onCancel={closeShortcuts}
        footer={null}
        destroyOnHidden
      >
        <div className="space-y-2" data-testid="watchlists-items-shortcuts-modal">
          <div className="flex justify-end">
            <Button
              size="small"
              type="link"
              onClick={closeShortcuts}
              data-testid="watchlists-items-shortcuts-close"
            >
              {t("common:close", "Close")}
            </Button>
          </div>
          {shortcutRows.map((shortcut) => (
            <div
              key={shortcut.keys}
              className="flex items-start justify-between gap-3 rounded-lg border border-border bg-surface/70 px-3 py-2.5"
            >
              <kbd className="rounded-md border border-border bg-surface px-2 py-0.5 font-mono text-xs font-semibold text-text">
                {shortcut.keys}
              </kbd>
              <p className="flex-1 text-sm text-text-muted">{shortcut.description}</p>
            </div>
          ))}
        </div>
      </Modal>
    </div>
  )
}
