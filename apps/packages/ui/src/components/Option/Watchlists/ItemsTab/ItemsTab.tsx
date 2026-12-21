import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import {
  Checkbox,
  Button,
  Drawer,
  Empty,
  Input,
  Modal,
  Pagination,
  Progress,
  Select,
  Segmented,
  Space,
  Spin,
  Tooltip
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { createPortal } from "react-dom"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import type { InputRef } from "antd"
import DOMPurify from "dompurify"
import {
  AlertTriangle,
  Bell,
  Bookmark,
  BookMarked,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  ExternalLink,
  FolderOpen,
  Keyboard,
  MessageSquare,
  NotebookPen,
  RefreshCw,
  Rss,
  SlidersHorizontal,
  Star,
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
import type { FetchItemsParams } from "@/services/watchlists"
import { Badge, type BadgeVariant } from "@/components/ui/primitives"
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
  ScrapedItemBatchScope,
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
import { getSourceStatusVisual } from "../SourcesTab/sourceStatus"
import { isDialogOpen } from "../shared/useWatchlistsKeyboardShortcuts"
import {
  getFocusableActiveElement,
  restoreFocusToElement
} from "../shared/focus-management"
import { keepPreviousData } from "@tanstack/react-query"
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
type SmartFeedFilter = "all" | "today" | "todayUnread" | "unread" | "reviewed" | "queued" | "alertMatches"
type BatchReviewScope = "selected" | "page" | "allFiltered"
type BatchReviewPhase = "running" | "complete" | "partial" | "failed"
type ItemsViewPreset = Omit<PersistedItemsViewPreset, "smartFilter" | "statusFilter" | "sortMode"> & {
  smartFilter: SmartFeedFilter
  statusFilter: ReaderStatusFilter
  sortMode: ReaderSortMode
  serverId?: number
}
const SHORTCUTS_HINT_DISMISSED_STORAGE_KEY = "watchlists:items:shortcuts-hint-dismissed"
const BULK_CONFIRM_THRESHOLD = 50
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
  incomplete: boolean
  failedIds: number[]
  failedItemIds: number[]
}

type BatchScopeDraft = ScrapedItemBatchScope & {
  watchlist_id?: number
  include_alert_summary?: boolean
  include_noise?: boolean
  page?: number
  size?: number
  sort?: FetchItemsParams["sort"]
}

interface AllFilteredBatchParams {
  countParams: FetchItemsParams
  batchScope: ScrapedItemBatchScope
}

const normalizeSmartFilter = (value: string): SmartFeedFilter => {
  if (value === "today_unread") return "todayUnread"
  if (value === "alerted") return "alertMatches"
  if (
    value === "today" ||
    value === "todayUnread" ||
    value === "unread" ||
    value === "reviewed" ||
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
  if (filters.reviewed === false) return "unread"
  return "all"
}

const toItemsViewPresetFromServer = (view: WatchlistItemSavedView): ItemsViewPreset => ({
  id: `server-${view.id}`,
  serverId: view.id,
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

export const ItemsTab: React.FC = () => {
  const navigate = useSafeNavigate()
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const [modal, modalContextHolder] = Modal.useModal()
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setAlertsFilter = useWatchlistsStore((s) => s.setAlertsFilter)
  const openSourceForm = useWatchlistsStore((s) => s.openSourceForm)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)
  const openRunDetail = useWatchlistsStore((s) => s.openRunDetail)
  const setRunsJobFilter = useWatchlistsStore((s) => s.setRunsJobFilter)
  const setRunsStatusFilter = useWatchlistsStore((s) => s.setRunsStatusFilter)
  const setOutputsJobFilter = useWatchlistsStore((s) => s.setOutputsJobFilter)
  const setOutputsRunFilter = useWatchlistsStore((s) => s.setOutputsRunFilter)
  const selectedRunId = useWatchlistsStore((s) => s.selectedRunId)
  const selectedSourceId = useWatchlistsStore((s) => s.itemsSelectedSourceId)
  const setStoreSelectedSourceId = useWatchlistsStore((s) => s.setItemsSelectedSourceId)
  const storeSelectedItemId = useWatchlistsStore((s) => s.itemsSelectedItemId)
  const setStoreSelectedItemId = useWatchlistsStore((s) => s.setItemsSelectedItemId)
  const statusFilterState = useWatchlistsStore((s) => s.itemsStatusFilter)
  const setStoreStatusFilter = useWatchlistsStore((s) => s.setItemsStatusFilter)
  const smartFilterState = useWatchlistsStore((s) => s.itemsSmartFilter)
  const setStoreSmartFilter = useWatchlistsStore((s) => s.setItemsSmartFilter)
  const itemsSearch = useWatchlistsStore((s) => s.itemsSearchQuery)
  const setStoreItemsSearch = useWatchlistsStore((s) => s.setItemsSearchQuery)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)

  const invalidateWatchlists = useInvalidateWatchlists()
  const setWatchlistsQueryData = useSetWatchlistsQueryData()
  const cancelWatchlistsQuery = useCancelWatchlistsQuery()
  const [selectedGroupId, setSelectedGroupId] = useState<number | null>(null)
  const [showHiddenNoise, setShowHiddenNoise] = useState(false)
  const [pipelineFiltersOpen, setPipelineFiltersOpen] = useState(false)
  const [collapsedStories, setCollapsedStories] = useState<Record<number, boolean>>({})
  const [mobileReaderOpen, setMobileReaderOpen] = useState(false)
  const [savingToReadingListId, setSavingToReadingListId] = useState<number | null>(null)
  const [savedToReadingListIds, setSavedToReadingListIds] = useState<number[]>(loadPersistedSavedIds)
  const [savingToNotesId, setSavingToNotesId] = useState<number | null>(null)
  const [savedToNotesIds, setSavedToNotesIds] = useState<number[]>([])
  const [undoBatch, setUndoBatch] = useState<{
    itemIds: number[]
    previousReviewed: boolean
    messageText: string
  } | null>(null)
  const [undoingBatch, setUndoingBatch] = useState(false)
  const [sourceSearch, setSourceSearch] = useState("")
  const accountGeneration = useWatchlistsAccountGeneration()
  const selection = useWatchlistsStore(s => s.reportSelection)
  const handoff = selection?.generation === accountGeneration ? selection : null
  const [queueRunFilter, setQueueRunFilter] = useState<number | null>(() => handoff ? handoff.queueRun : selectedRunId)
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
    loadPersistedItemsSortMode(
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
    ({ signal }) => fetchWatchlists({ page: 1, size: 100 }, signal), { enabled: !!report })
  const openOutputPreview = useWatchlistsStore(s => s.openOutputPreview)
  const replacementReport = useWatchlistsStore(s => s.replacementReport)
  const setReplacementReport = useWatchlistsStore(s => s.setReplacementReport)
  const { isConstrained } = useWatchlistsViewport()
  const setReportSelection = useWatchlistsStore(s => s.setReportSelection)
  const [selectedItemIds, setSelectedItemIds] = useState<number[]>(() =>
    handoff?.items.map(item => item.id) ?? []
  )
  const [batchReviewScope, setBatchReviewScope] = useState<BatchReviewScope | null>(null)
  const [batchReviewProgress, setBatchReviewProgress] = useState<BatchReviewProgress | null>(null)
  const [collectingAllFiltered, setCollectingAllFiltered] = useState(false)
  const [shortcutsOpen, setShortcutsOpen] = useState(false)
  const [filtersOpen, setFiltersOpen] = useState(false)
  const [toolsOpen, setToolsOpen] = useState(false)
  const previousSelectedCountRef = useRef(selectedItemIds.length)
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
          "watchlists:items.savedViews.defaults.needsReview",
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
  const searchQuery = itemsSearch.trim()
  const [effectiveSearchQuery, setEffectiveSearchQuery] = useState(searchQuery)

  useEffect(() => {
    const timeout = setTimeout(() => {
      setEffectiveSearchQuery(searchQuery)
    }, 180)
    return () => clearTimeout(timeout)
  }, [searchQuery])

  const includeNoise = showHiddenNoise || statusFilter !== "all"

  const buildBaseFilterParams = useCallback(
    (
      overrides: Partial<FetchItemsParams> = {},
      queryOverride: string = effectiveSearchQuery
    ): FetchItemsParams => {
      const params: FetchItemsParams = {
        watchlist_id: selectedWatchlistId ?? undefined,
        source_id: selectedSourceId ?? undefined,
        group_id: selectedSourceId == null ? (selectedGroupId ?? undefined) : undefined,
        status: statusFilter === "all" ? undefined : statusFilter,
        include_noise: includeNoise,
        sort: toServerItemSortMode(sortMode),
        include_alert_summary: true,
        q: queryOverride || undefined,
        ...overrides
      }

      if (smartFilter === "today") {
        params.since = startOfTodayIso()
      } else if (smartFilter === "todayUnread") {
        params.since = startOfTodayIso()
        params.reviewed = false
      } else if (smartFilter === "unread") {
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
    [effectiveSearchQuery, includeNoise, queueRunFilter, selectedGroupId, selectedSourceId, selectedWatchlistId, smartFilter, sortMode, statusFilter]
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
  })
  const sources = sourcesQuery.data?.items ?? EMPTY_SOURCES
  const sourcesLoading = sourcesQuery.isLoading
  // A successful empty catalog means that the first-feed setup replaces triage controls.
  const trulyEmptyWatchlists = sourcesQuery.data !== undefined && sources.length === 0
  const sourcesCappedAtLimit = (sourcesQuery.data?.total ?? 0) > SOURCE_LOAD_MAX_ITEMS

  const groupsQuery = useWatchlistsQuery("groups", { page: 1, size: 200 }, ({ signal }) =>
    typeof fetchWatchlistGroups === "function"
      ? fetchWatchlistGroups({ page: 1, size: 200 }, signal)
      : Promise.resolve({ items: EMPTY_GROUPS, total: 0, page: 1, size: 200, has_more: false })
  )
  const groups = Array.isArray(groupsQuery.data?.items) ? groupsQuery.data.items : EMPTY_GROUPS

  const runsParams = { watchlist_id: selectedWatchlistId ?? undefined, page: 1, size: 200 }
  const runsQuery = useWatchlistsQuery("runs", runsParams, ({ signal }) => fetchWatchlistRuns(runsParams, signal))
  const runs = Array.isArray(runsQuery.data?.items) ? runsQuery.data.items : EMPTY_RUNS
  const runsLoading = runsQuery.isFetching

  const itemParams = buildBaseFilterParams({ page: itemsPage, size: itemsPageSize })
  const itemsQuery = useWatchlistsQuery("items", itemParams, ({ signal }) => fetchScrapedItems(itemParams, signal), {
    refetchInterval: ITEMS_POLL_INTERVAL_MS
  })
  const items = Array.isArray(itemsQuery.data?.items) ? itemsQuery.data.items : EMPTY_ITEMS
  const itemsLoading = itemsQuery.isLoading
  const itemsTotal = itemsQuery.data?.total ?? items.length

  const todaySinceIso = startOfTodayIso()
  const countParams = {
    watchlist_id: selectedWatchlistId ?? undefined,
    source_id: selectedSourceId ?? undefined,
    group_id: selectedSourceId == null ? (selectedGroupId ?? undefined) : undefined,
    status: statusFilter === "all" ? undefined : statusFilter,
    include_noise: includeNoise,
    today_since: todaySinceIso,
    q: effectiveSearchQuery || undefined,
    queue_run_id: queueRunFilter ?? undefined
  }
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
      queued: Number(counts.queued || 0),
      alertMatches: Number(alertCounts.all || 0)
    }
  }, { refetchInterval: ITEMS_POLL_INTERVAL_MS })
  // Backend /items/smart-counts already excludes filtered and repeated duplicate rows from unread/todayUnread.
  const smartCounts = smartCountsQuery.data ?? EMPTY_SMART_COUNTS
  const { refetch: reloadSources } = sourcesQuery
  const { refetch: reloadItems } = itemsQuery
  const { isStale: smartCountsStale, refetch: reloadSmartCounts } = smartCountsQuery

  const savedViewsQuery = useWatchlistsQuery(
    "saved-views",
    { watchlist_id: selectedWatchlistId },
    ({ signal }) => fetchWatchlistItemViews(selectedWatchlistId!, signal),
    { enabled: selectedWatchlistId != null }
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
    storyItemIdsParam,
    ({ signal }) => fetchItemStories(storyItemIdsParam, signal),
    // Keep the old grouping while the page changes, so the list does not jump.
    { enabled: groupStories && storyItemIdsParam.length > 1, placeholderData: keepPreviousData }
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
    return DOMPurify.sanitize(selectedItemRawBody, { USE_PROFILES: { html: true } })
  }, [selectedItemRawBody])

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
  const searchInputRef = useRef<InputRef | null>(null)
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
      const reviewState = selectedItem.reviewed
        ? t("watchlists:items.rowStatusReviewed", "Reviewed")
        : t("watchlists:items.rowStatusUnread", "Unread")
      setItemsLiveAnnouncement(
        t(
          "watchlists:items.live.selectionChanged",
          "Selected {{title}} from {{source}} ({{state}}).",
          {
            title,
            source,
            state: reviewState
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
    if (!itemsQuery.error) return
    console.error("Failed to load watchlist items:", itemsQuery.error)
    if (!itemsQuery.data) {
      message.error(t("watchlists:items.fetchError", "Failed to load updates"))
    }
  }, [itemsQuery.data, itemsQuery.error, t])

  useEffect(() => {
    if (runsQuery.error) console.error("Failed to load watchlist runs:", runsQuery.error)
  }, [runsQuery.error])

  useEffect(() => {
    if (smartCountsQuery.error) console.error("Failed to load smart feed counts:", smartCountsQuery.error)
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
    if (itemsLoading) return
    const visibleIds = new Set(sortedItems.map((item) => item.id))
    setSelectedItemIds((prev) => {
      if (prev.length === 0) return prev
      const filtered = prev.filter((id) => visibleIds.has(id))
      return filtered.length === prev.length ? prev : filtered
    })
  }, [sortedItems, itemsLoading])

  useEffect(() => {
    if (itemsLoading) return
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
  }, [displayedItems, itemsLoading, setStoreSelectedItemId, storeSelectedItemId])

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
    accountGeneration, selectedWatchlistId, selectedSourceId, smartFilter, statusFilter,
    searchQuery, itemsPage, itemsPageSize, smartFilter === "queued" ? queueRunFilter : null
  ])
  const previousScope = useRef(pageScope)
  useEffect(() => {
    if (previousScope.current === pageScope) return
    previousScope.current = pageScope
    setSelectedItemIds(prev => prev.length ? [] : prev)
  }, [pageScope])

  useEffect(() => {
    if (selectedRunId && queueRunFilter == null) {
      setQueueRunFilter(selectedRunId)
    }
  }, [queueRunFilter, selectedRunId])

  useEffect(() => {
    if (smartFilter !== "queued") return
    if (queueRunFilter != null) return
    const firstRunId = runs[0]?.id
    if (typeof firstRunId === "number") {
      setQueueRunFilter(firstRunId)
    }
  }, [queueRunFilter, runs, smartFilter])

  useEffect(() => {
    const matchingPreset = viewPresets.find(
      (preset) =>
        preset.sourceId === selectedSourceId &&
        (preset.groupId ?? null) === (selectedSourceId == null ? selectedGroupId : null) &&
        preset.smartFilter === smartFilter &&
        preset.statusFilter === statusFilter &&
        preset.sortMode === sortMode &&
        preset.searchQuery === searchQuery
    )
    const nextId = matchingPreset?.id ?? null
    setActivePresetId((prev) => (prev === nextId ? prev : nextId))
  }, [searchQuery, selectedGroupId, selectedSourceId, smartFilter, sortMode, statusFilter, viewPresets])

  useEffect(() => {
    setSelectedGroupId(null)
    setUndoBatch(null)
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
    setStoreStatusFilter(nextStatus)
    setItemsPage(1)
  }

  const handleSmartFilterChange = (nextFilter: SmartFeedFilter) => {
    setStoreSmartFilter(nextFilter)
    setItemsPage(1)
  }

  const handleQueueRunFilterChange = (runId: number | null) => {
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

  const handleToggleReviewed = useCallback(async (item: ScrapedItem) => {
    const nextReviewed = !item.reviewed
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
          entry.id === item.id ? { ...entry, reviewed: nextReviewed } : entry
        )
      }
    })
    setWatchlistsQueryData<typeof previousSmartCounts>("items-counts", countParams, (current) => {
      if (!current) return current
      const delta = nextReviewed ? -1 : 1
      return {
        ...current,
        unread: Math.max(0, current.unread + delta),
        reviewed: Math.max(0, current.reviewed - delta)
      }
    })
    setItemsLiveAnnouncement(
      nextReviewed
        ? t("watchlists:items.live.markedReviewed", "Marked {{title}} as read.", { title })
        : t("watchlists:items.live.markedUnreviewed", "Marked {{title}} as unread.", { title })
    )
    try {
      await updateScrapedItem(item.id, { reviewed: nextReviewed })
      void invalidateWatchlists("items", "items-counts", "overview")
    } catch (error) {
      console.error("Failed to update watchlist item:", error)
      setWatchlistsQueryData("items", itemParams, () => previousItemsData)
      setWatchlistsQueryData("items-counts", countParams, () => previousSmartCounts)
      message.error(t("watchlists:items.updateError", "Failed to update item"))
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

  const pageUnreviewedItemIds = useMemo(
    () => sortedItems.filter((item) => !item.reviewed).map((item) => item.id),
    [sortedItems]
  )

  const selectedItemIdSet = useMemo(
    () => new Set(selectedItemIds),
    [selectedItemIds]
  )

  const checkedUpdates = useMemo(() => items.filter(item => selectedItemIdSet.has(item.id)), [items, selectedItemIdSet])
  useEffect(() => {
    if (itemsLoading && selectedItemIds.length) return
    setReportSelection(checkedUpdates.length ? {
      generation: accountGeneration, page: itemsPage, queueRun: queueRunFilter, items: checkedUpdates
    } : null)
  }, [accountGeneration, checkedUpdates, itemsLoading, itemsPage, queueRunFilter, selectedItemIds.length, setReportSelection])
  const checkedRun = checkedUpdates[0]?.run_id
  const combinesRuns = checkedUpdates.some(item => item.run_id !== checkedRun)
  const canReport = !!checkedRun && checkedUpdates.length === selectedItemIds.length &&
    (!combinesRuns || selectedWatchlistId != null)

  const selectedUnreviewedItemIds = useMemo(
    () =>
      sortedItems
        .filter((item) => selectedItemIdSet.has(item.id) && !item.reviewed)
        .map((item) => item.id),
    [selectedItemIdSet, sortedItems]
  )
  const selectedReviewedItemIds = useMemo(
    () =>
      sortedItems
        .filter((item) => selectedItemIdSet.has(item.id) && item.reviewed)
        .map((item) => item.id),
    [selectedItemIdSet, sortedItems]
  )
  const selectedUnqueuedItemIds = useMemo(
    () =>
      sortedItems
        .filter((item) => selectedItemIdSet.has(item.id) && !item.queued_for_briefing)
        .map((item) => item.id),
    [selectedItemIdSet, sortedItems]
  )
  const selectedUnreviewedCount = selectedUnreviewedItemIds.length
  const pageUnreviewedCount = pageUnreviewedItemIds.length
  const allFilteredUnreadEstimate = useMemo(() => {
    if (smartFilter === "reviewed") return 0
    if (smartFilter === "today" || smartFilter === "todayUnread") return smartCounts.todayUnread
    if (smartFilter === "queued") return smartCounts.queued
    if (smartFilter === "alertMatches") return smartCounts.alertMatches
    return smartCounts.unread
  }, [smartCounts, smartFilter])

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
    (name: string) =>
      buildServerItemViewCreatePayload(
        makeCurrentViewPreset(
          name,
          selectedSourceId,
          selectedGroupId,
          smartFilter,
          statusFilter,
          sortMode,
          searchQuery
        )
      ),
    [searchQuery, selectedGroupId, selectedSourceId, smartFilter, sortMode, statusFilter]
  )

  const activePresetIsSystem = useMemo(
    () => isSystemItemsViewPresetId(activePresetId),
    [activePresetId]
  )

  const handleToggleItemSelected = useCallback((itemId: number, checked: boolean) => {
    setSelectedItemIds((prev) => {
      if (checked) return Array.from(new Set([...prev, itemId]))
      return prev.filter((id) => id !== itemId)
    })
  }, [])

  const handleToggleSelectPage = useCallback((checked: boolean) => {
    setSelectedItemIds((prev) => {
      const next = new Set(prev)
      if (checked) {
        pageItemIds.forEach((id) => next.add(id))
      } else {
        pageItemIds.forEach((id) => next.delete(id))
      }
      return Array.from(next)
    })
  }, [pageItemIds])

  const buildAllFilteredBatchParams = useCallback((): AllFilteredBatchParams | null => {
    if (smartFilter === "reviewed") {
      return null
    }
    const countParams = { ...buildBaseFilterParams({}, searchQuery), reviewed: false }
    delete countParams.include_alert_summary
    delete countParams.page
    delete countParams.size
    delete countParams.sort

    const batchScope: BatchScopeDraft = { ...countParams }
    delete batchScope.watchlist_id
    delete batchScope.include_alert_summary
    delete batchScope.include_noise
    delete batchScope.page
    delete batchScope.size
    delete batchScope.sort

    return {
      countParams,
      batchScope
    }
  }, [buildBaseFilterParams, searchQuery, smartFilter])

  const countAllFilteredBatchScope = useCallback(async (
    scope: FetchItemsParams
  ): Promise<number> => {
    const response = await fetchScrapedItems({
      ...scope,
      page: 1,
      size: 1
    })
    return Number(response.total || 0)
  }, [])

  const markItemsReviewed = useCallback(async (
    itemIds: number[] | null,
    scope: BatchReviewScope,
    estimatedCount?: number,
    batchScopeParams?: ScrapedItemBatchScope | null,
    targetReviewed: boolean = true
  ): Promise<void> => {
    if (selectedWatchlistId == null) {
      message.error(t("watchlists:items.batch.watchlistRequired", "Select a Watchlist first."))
      return
    }

    const uniqueIds = Array.from(new Set(itemIds || []))
    const resolvedBatchScope = itemIds
      ? null
      : (batchScopeParams ?? buildAllFilteredBatchParams()?.batchScope ?? null)
    const totalEstimate = itemIds ? uniqueIds.length : Number(estimatedCount || 0)
    if (totalEstimate === 0) return
    if (!itemIds && !resolvedBatchScope) {
      message.info(
        t(
          "watchlists:items.batch.noFiltered",
          "No matching unread updates to review."
        )
      )
      return
    }

    setBatchReviewScope(scope)
    setBatchReviewProgress({
      scope,
      phase: "running",
      isRunning: true,
      total: totalEstimate,
      processed: 0,
      succeeded: 0,
      failed: 0,
      incomplete: false,
      failedIds: [],
      failedItemIds: []
    })
    try {
      const result = await batchUpdateScrapedItems(
        itemIds
          ? {
              watchlist_id: selectedWatchlistId,
              item_ids: uniqueIds,
              reviewed: targetReviewed
            }
          : {
              watchlist_id: selectedWatchlistId,
              scope: resolvedBatchScope ?? undefined,
              reviewed: targetReviewed
            }
      )

      const changedIdsList = Array.isArray(result.changed_ids) ? result.changed_ids : uniqueIds
      const changedIds = new Set(changedIdsList)
      if (changedIds.size > 0) {
        setSelectedItemIds((prev) => prev.filter((id) => !changedIds.has(id)))
      }

      const cappedOrIncomplete = result.capped === true || result.exhausted === false
      const finalPhase: BatchReviewPhase =
        cappedOrIncomplete
          ? "partial"
          : Number(result.failed || 0) === 0
          ? "complete"
          : Number(result.changed || 0) > 0
            ? "partial"
            : "failed"
      const matched = Number(result.matched || totalEstimate)
      const changed = Number(result.changed || 0)
      const failed = Number(result.failed || 0)
      const failedItemIds = Array.isArray(result.failed_ids) ? result.failed_ids : []
      setBatchReviewProgress((previous) =>
        previous
          ? {
              ...previous,
              phase: finalPhase,
              isRunning: false,
              total: matched,
              processed: matched,
              succeeded: changed,
              failed,
              incomplete: cappedOrIncomplete,
              failedIds: [...failedItemIds],
              failedItemIds
            }
          : previous
      )

      if (changed > 0 && failed === 0 && !cappedOrIncomplete) {
        const scopeLabel = getBatchScopeLabel(scope, changed)
        const successText = targetReviewed
          ? t("watchlists:items.batch.completedScoped", "Marked {{count}} {{scope}} as reviewed.", {
              count: changed,
              scope: scopeLabel
            })
          : t("watchlists:items.batch.completedUnreadScoped", "Marked {{count}} {{scope}} as unread.", {
              count: changed,
              scope: scopeLabel
            })
        if (changedIdsList.length > 0 && changed < BULK_CONFIRM_THRESHOLD) {
          setUndoBatch({
            itemIds: changedIdsList,
            previousReviewed: !targetReviewed,
            messageText: successText
          })
        }
        message.success(successText)
      } else if (changed > 0 && cappedOrIncomplete) {
        const scopeLabel = getBatchScopeLabel(scope, changed)
        message.warning(
          t(
            "watchlists:items.batch.incompleteScoped",
            "Marked {{success}} {{scope}} as reviewed; more matching updates may remain.",
            {
              success: changed,
              scope: scopeLabel
            }
          )
        )
      } else if (changed > 0) {
        const scopeLabel = getBatchScopeLabel(scope, changed)
        message.warning(
          t(
            "watchlists:items.batch.partialScoped",
            "Marked {{success}} {{scope}} as reviewed; {{failed}} failed.",
            {
              success: changed,
              scope: scopeLabel,
              failed
            }
          )
        )
      } else {
        const scopeLabel = getBatchScopeLabel(scope, matched)
        message.error(
          t("watchlists:items.batch.failedScoped", "Failed to mark {{scope}} as reviewed.", {
            scope: scopeLabel
          })
        )
      }

      void invalidateWatchlists("items", "items-counts", "overview")
    } catch (error) {
      console.error("Failed to apply batch reviewed update:", error)
      const scopeLabel = getBatchScopeLabel(scope, totalEstimate)
      setBatchReviewProgress((previous) =>
        previous
          ? {
              ...previous,
              phase: "failed",
              isRunning: false
            }
          : previous
      )
      message.error(
        t("watchlists:items.batch.failedScoped", "Failed to mark {{scope}} as reviewed.", {
          scope: scopeLabel
        })
      )
    } finally {
      setBatchReviewScope(null)
    }
  }, [
    buildAllFilteredBatchParams,
    getBatchScopeLabel,
    invalidateWatchlists,
    selectedWatchlistId,
    t
  ])

  const handleUndoBatch = useCallback(async () => {
    if (!undoBatch || selectedWatchlistId == null || undoingBatch) return
    setUndoingBatch(true)
    try {
      await batchUpdateScrapedItems({
        watchlist_id: selectedWatchlistId,
        item_ids: undoBatch.itemIds,
        reviewed: undoBatch.previousReviewed
      })
      setUndoBatch(null)
      void invalidateWatchlists("items", "items-counts", "overview")
      message.success(t("watchlists:items.batch.undone", "Action undone."))
    } catch (error) {
      console.error("Failed to undo batch update:", error)
      message.error(t("watchlists:items.batch.undoError", "Failed to undo batch update."))
    } finally {
      setUndoingBatch(false)
    }
  }, [invalidateWatchlists, selectedWatchlistId, t, undoBatch, undoingBatch])

  const openBatchConfirm = useCallback((
    scope: BatchReviewScope,
    itemIds: number[] | null,
    count: number,
    title: string,
    batchScopeParams?: ScrapedItemBatchScope | null,
    targetReviewed: boolean = true
  ) => {
    if (count === 0) return
    if (count < BULK_CONFIRM_THRESHOLD) {
      void markItemsReviewed(itemIds, scope, count, batchScopeParams, targetReviewed)
      return
    }
    const scopeLabel = getBatchScopeLabel(scope, count)
    modal.confirm({
      title,
      content: t(
        "watchlists:items.batch.confirmDescriptionScoped",
        "Scope: {{scope}}. This will mark {{count}} updates as read.",
        { scope: scopeLabel, count }
      ),
      okText: t("watchlists:items.markReviewed", "Mark as reviewed"),
      cancelText: t("common:cancel", "Cancel"),
      onOk: () => markItemsReviewed(itemIds, scope, count, batchScopeParams, targetReviewed)
    })
  }, [getBatchScopeLabel, markItemsReviewed, modal, t])

  const handleMarkSelectedReviewed = useCallback(() => {
    if (selectedUnreviewedItemIds.length === 0) {
      message.info(
        t("watchlists:items.batch.noSelected", "Select one or more items to review.")
      )
      return
    }

    openBatchConfirm(
      "selected",
      selectedUnreviewedItemIds,
      selectedUnreviewedItemIds.length,
      t("watchlists:items.batch.confirmSelectedTitle", "Mark selected updates as reviewed?")
    )
  }, [openBatchConfirm, selectedUnreviewedItemIds, t])

  const handleMarkSelectedUnread = useCallback(() => {
    if (selectedReviewedItemIds.length === 0) {
      message.info(
        t("watchlists:items.batch.noSelectedUnread", "Select one or more read items to mark unread.")
      )
      return
    }

    openBatchConfirm(
      "selected",
      selectedReviewedItemIds,
      selectedReviewedItemIds.length,
      t("watchlists:items.batch.confirmSelectedUnreadTitle", "Mark selected updates as unread?"),
      null,
      false
    )
  }, [openBatchConfirm, selectedReviewedItemIds, t])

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
      setSelectedItemIds((prev) => prev.filter((id) => !selectedUnqueuedItemIds.includes(id)))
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
  }, [invalidateWatchlists, selectedUnqueuedItemIds, selectedWatchlistId, t])

  const handleMarkStoryRead = useCallback((storyItems: ScrapedItem[]) => {
    const unreadIds = storyItems.filter((entry) => !entry.reviewed).map((entry) => entry.id)
    if (unreadIds.length === 0) return
    void markItemsReviewed(unreadIds, "selected", unreadIds.length, null, true)
  }, [markItemsReviewed])

  const handleMarkPageReviewed = useCallback(() => {
    if (pageUnreviewedItemIds.length === 0) {
      message.info(
        t("watchlists:items.batch.noPage", "All updates on this page are already reviewed.")
      )
      return
    }

    openBatchConfirm(
      "page",
      pageUnreviewedItemIds,
      pageUnreviewedItemIds.length,
      t("watchlists:items.batch.confirmPageTitle", "Mark this page of updates as reviewed?")
    )
  }, [openBatchConfirm, pageUnreviewedItemIds, t])

  const handleMarkAllFilteredReviewed = useCallback(async () => {
    const batchParams = buildAllFilteredBatchParams()
    if (!batchParams) {
      message.info(
        t(
          "watchlists:items.batch.noFiltered",
          "No matching unread updates to review."
        )
      )
      return
    }

    setCollectingAllFiltered(true)
    try {
      const totalEstimate = await countAllFilteredBatchScope(batchParams.countParams)
      if (totalEstimate === 0) {
        message.info(
          t(
            "watchlists:items.batch.noFiltered",
            "No matching unread updates to review."
          )
        )
        return
      }

      openBatchConfirm(
        "allFiltered",
        null,
        totalEstimate,
        t("watchlists:items.batch.confirmAllFilteredTitle", "Mark all filtered updates as reviewed?"),
        batchParams.batchScope
      )
    } catch (error) {
      console.error("Failed to count filtered items for batch review:", error)
      message.error(t("watchlists:items.fetchError", "Failed to load updates"))
    } finally {
      setCollectingAllFiltered(false)
    }
  }, [buildAllFilteredBatchParams, countAllFilteredBatchScope, openBatchConfirm, t])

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
    if (batchReviewProgress.phase === "complete") {
      return t(
        "watchlists:items.batch.progressComplete",
        "Batch review complete: {{succeeded}} succeeded, {{failed}} failed.",
        {
          succeeded: batchReviewProgress.succeeded,
          failed: batchReviewProgress.failed
        }
      )
    }
    if (batchReviewProgress.phase === "partial") {
      if (batchReviewProgress.incomplete) {
        return t(
          "watchlists:items.batch.progressIncomplete",
          "Batch review partial: {{succeeded}} succeeded; more matching updates may remain.",
          {
            succeeded: batchReviewProgress.succeeded
          }
        )
      }
      return t(
        "watchlists:items.batch.progressPartial",
        "Batch review complete: {{succeeded}} succeeded, {{failed}} failed.",
        {
          succeeded: batchReviewProgress.succeeded,
          failed: batchReviewProgress.failed
        }
      )
    }
    return t(
      "watchlists:items.batch.progressFailed",
      "Batch review failed: {{failed}} failed.",
      {
        failed: batchReviewProgress.failed
      }
    )
  }, [batchReviewProgress, t])

  const retryFailedBatchReview = useCallback(() => {
    if (!batchReviewProgress) return
    if (batchReviewScope !== null) return
    if (batchReviewProgress.failedItemIds.length === 0) return
    void markItemsReviewed(
      batchReviewProgress.failedItemIds,
      batchReviewProgress.scope,
      batchReviewProgress.failedItemIds.length
    )
  }, [batchReviewProgress, batchReviewScope, markItemsReviewed])

  const handleSortModeChange = useCallback((nextSortMode: string) => {
    setSortMode(normalizeReaderSortMode(nextSortMode))
    setItemsPage(1)
  }, [])

  const applyViewPreset = useCallback((presetId: string) => {
    const preset = viewPresets.find((candidate) => candidate.id === presetId)
    if (!preset) return
    setStoreSelectedSourceId(preset.sourceId)
    setSelectedGroupId(preset.sourceId == null ? (preset.groupId ?? null) : null)
    setStoreSmartFilter(preset.smartFilter)
    setStoreStatusFilter(preset.statusFilter)
    setSortMode(normalizeReaderSortMode(preset.sortMode))
    setStoreItemsSearch(preset.searchQuery)
    setItemsPage(1)
    setActivePresetId(preset.id)
  }, [
    setStoreItemsSearch,
    setStoreSelectedSourceId,
    setStoreSmartFilter,
    setStoreStatusFilter,
    setSortMode,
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
          await invalidateWatchlists("saved-views")
        } else {
          setLocalViewPresets((prev) => prev.filter((candidate) => candidate.id !== activePresetId))
        }
        setActivePresetId((prev) => (prev === activePresetId ? null : prev))
        message.success(t("watchlists:items.savedViews.deleted", "Saved view deleted."))
      }
    })
  }, [activePresetId, invalidateWatchlists, modal, selectedWatchlistId, t, viewPresets])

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

  const handleShortcutKeyDown = useCallback((event: KeyboardEvent) => {
    if (event.defaultPrevented) return
    if (event.metaKey || event.ctrlKey || event.altKey) return
    if (isShortcutBlockedTarget(event.target)) return
    if (shortcutsOpen && event.key !== "Escape") return
    if (!shortcutsOpen && isDialogOpen()) return

    if (shortcutsOpen && event.key === "Escape") {
      event.preventDefault()
      closeShortcuts()
      return
    }

    // Do NOT intercept Space (natural reader scrolling) or ? (Watchlists Help modal).
    if (event.key === " " || event.key === "?") return

    if (event.shiftKey) {
      if (event.key.toLowerCase() === "a") {
        event.preventDefault()
        handleMarkPageReviewed()
      }
      return
    }

    const normalizedKey = event.key.toLowerCase()

    if (normalizedKey === "j") {
      event.preventDefault()
      moveSelectionBy(1, true)
      return
    }

    if (normalizedKey === "k") {
      event.preventDefault()
      moveSelectionBy(-1, true)
      return
    }

    if (normalizedKey === "m") {
      if (!selectedItem || updatingItemId !== null || batchReviewScope !== null) return
      event.preventDefault()
      void handleToggleReviewed(selectedItem)
      return
    }

    if (normalizedKey === "s") {
      if (!selectedItem || updatingItemId !== null || batchReviewScope !== null) return
      event.preventDefault()
      void handleToggleBriefingQueue(selectedItem)
      return
    }

    if (normalizedKey === "c") {
      if (!selectedItem || (!selectedItem.content && !selectedItem.summary && !selectedItem.title)) {
        return
      }
      event.preventDefault()
      handleChatAboutItem(selectedItem)
      return
    }

    if (event.key === "/") {
      event.preventDefault()
      searchInputRef.current?.focus?.()
      return
    }

    if (normalizedKey === "x") {
      if (!selectedItem) return
      event.preventDefault()
      handleToggleItemSelected(selectedItem.id, !selectedItemIdSet.has(selectedItem.id))
      return
    }

    if (normalizedKey === "o") {
      if (!selectedItem?.url) return
      event.preventDefault()
      openSelectedItemOriginal()
      return
    }

    if (normalizedKey === "r") {
      event.preventDefault()
      refreshItemsView()
      return
    }

    if (normalizedKey === "n") {
      event.preventDefault()
      openQuickCreateFlow()
    }
  }, [
    batchReviewScope,
    closeShortcuts,
    handleChatAboutItem,
    handleMarkPageReviewed,
    handleToggleBriefingQueue,
    handleToggleItemSelected,
    handleToggleReviewed,
    moveSelectionBy,
    openQuickCreateFlow,
    openSelectedItemOriginal,
    refreshItemsView,
    selectedItem,
    selectedItemIdSet,
    shortcutsOpen,
    updatingItemId
  ])

  useEffect(() => {
    // Capture, so the reader claims its own keys before page-level shortcuts,
    // while leaving Space and ? untouched for scrolling and Watchlists Help.
    document.addEventListener("keydown", handleShortcutKeyDown, true)
    return () => document.removeEventListener("keydown", handleShortcutKeyDown, true)
  }, [handleShortcutKeyDown])

  const smartFeedRows: Array<{ key: SmartFeedFilter; label: string; count: number; icon: React.ReactNode }> = [
    {
      key: "todayUnread",
      label: t("watchlists:items.unreadToday", "New today"),
      count: smartCounts.todayUnread,
      icon: <Sun className="h-4 w-4" />
    },
    {
      key: "unread",
      label: t("watchlists:items.unread", "All Unread"),
      count: smartCounts.unread,
      icon: <Rss className="h-4 w-4" />
    },
    {
      key: "today",
      label: t("watchlists:items.today", "Collected today"),
      count: smartCounts.today,
      icon: <Rss className="h-4 w-4" />
    },
    {
      key: "alertMatches",
      label: t("watchlists:items.alertMatches", "Alert matches"),
      count: smartCounts.alertMatches,
      icon: <Bell className="h-4 w-4" />
    },
    {
      key: "reviewed",
      label: t("watchlists:items.reviewedOnly", "Reviewed"),
      count: smartCounts.reviewed,
      icon: <CheckCircle2 className="h-4 w-4" />
    },
    {
      key: "queued",
      label: t("watchlists:items.reportQueue", "Report queue"),
      count: smartCounts.queued,
      icon: <Bookmark className="h-4 w-4" />
    },
    {
      key: "all",
      label: t("watchlists:items.filters.all", "All"),
      count: smartCounts.all,
      icon: <RefreshCw className="h-4 w-4" />
    }
  ]

  const selectedItemIndex = useMemo(
    () => (selectedItem ? displayedItems.findIndex((entry) => entry.id === selectedItem.id) : -1),
    [displayedItems, selectedItem]
  )
  const canMovePrev = selectedItemIndex > 0
  const canMoveNext =
    selectedItemIndex >= 0 && selectedItemIndex < displayedItems.length - 1

  const renderArticleContent = (articleItem: ScrapedItem, inDrawer = false) => {
    const statusBadge = getItemStatusBadge(articleItem.status, t)
    const isSavedToReadingList = savedToReadingListIds.includes(articleItem.id)
    const isSavedToNotes = savedToNotesIds.includes(articleItem.id)
    const isStarred = Boolean(articleItem.queued_for_briefing)

    return (
      <article
        className="mx-auto max-w-[68ch] space-y-5"
        data-testid="watchlists-item-reader"
      >
        <header className="space-y-3 border-b border-border pb-4">
          {!inDrawer && (
            <div className="lg:hidden">
              <Button
                size="small"
                onClick={() =>
                  document.getElementById(itemRowId(articleItem.id))?.scrollIntoView?.({
                    block: "nearest"
                  })
                }
              >
                {t("watchlists:items.backToList", "Back to list")}
              </Button>
            </div>
          )}
          <h2 className="text-2xl font-semibold leading-tight text-text">
            {articleItem.title || t("watchlists:items.untitled", "Untitled item")}
          </h2>
          <div className="flex flex-wrap items-center gap-2 text-sm text-text-muted">
            <span className="font-medium text-text">
              {sourceNameById.get(articleItem.source_id) ||
                t("watchlists:items.unknownSource", "Unknown source")}
            </span>
            {getDomain(articleItem.url) && <span>{getDomain(articleItem.url)}</span>}
            <span>{formatReaderDate(articleItem.published_at || articleItem.created_at)}</span>
            <Badge variant={articleItem.reviewed ? "secondary" : "primary"} size="sm">
              {articleItem.reviewed
                ? t("watchlists:items.reviewed", "Reviewed")
                : t("watchlists:items.rowStatusUnread", "Unread")}
            </Badge>
            {statusBadge && (
              <Badge
                variant={statusBadge.variant}
                size="sm"
                data-testid="watchlists-item-status-badge"
              >
                {statusBadge.label}
              </Badge>
            )}
            {isStarred && (
              <Badge variant="info" size="sm">
                {t("watchlists:items.queuedTag", "Queued")}
              </Badge>
            )}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Tooltip
              title={
                isStarred
                  ? t("watchlists:items.removeFromReportQueueHint", "Remove from report queue (s)")
                  : t("watchlists:items.queueForReportHint", "Queue for report (s)")
              }
            >
              <Button
                size="small"
                icon={
                  <Star
                    className={`h-3.5 w-3.5 ${isStarred ? "fill-current text-warn" : ""}`}
                    aria-hidden="true"
                  />
                }
                loading={updatingItemId === articleItem.id}
                onClick={() => void handleToggleBriefingQueue(articleItem)}
                aria-pressed={isStarred}
                data-testid="watchlists-item-include-briefing"
              >
                {isStarred
                  ? t(
                      "watchlists:items.removeFromReportQueue",
                      "Remove from report queue"
                    )
                  : t(
                      "watchlists:items.queueForReport",
                      "Queue for report"
                    )}
              </Button>
            </Tooltip>
            <Tooltip title={t("watchlists:items.saveToReadingListHint", "Save to Reading List")}>
              <Button
                size="small"
                icon={<BookMarked className="h-3.5 w-3.5" aria-hidden="true" />}
                loading={savingToReadingListId === articleItem.id}
                disabled={!articleItem.url}
                onClick={() => void handleSaveToReadingList(articleItem)}
                data-testid="watchlists-item-save-reading-list"
              >
                {isSavedToReadingList
                  ? t("watchlists:items.savedToReadingListButton", "Saved")
                  : t("watchlists:items.saveToReadingList", "Save to Reading List")}
              </Button>
            </Tooltip>
            <Tooltip title={t("watchlists:items.saveToNotesHint", "Save article to Notes")}>
              <Button
                size="small"
                icon={<NotebookPen className="h-3.5 w-3.5" aria-hidden="true" />}
                loading={savingToNotesId === articleItem.id}
                disabled={!articleItem.content && !articleItem.summary && !articleItem.title}
                onClick={() => void handleSaveToNotes(articleItem)}
                data-testid="watchlists-item-save-note"
              >
                {isSavedToNotes
                  ? t("watchlists:items.savedToNotesButton", "Saved to Notes")
                  : t("watchlists:items.saveToNotes", "Save to Notes")}
              </Button>
            </Tooltip>
            <Button size="small" onClick={() => {
              setAlertSeed({ title: articleItem.title || "", sourceId: articleItem.source_id })
              setActiveTab("alerts")
            }}>
              {t("watchlists:items.seedAlert", "Create alert from article")}
            </Button>
            {articleItem.url && (
              <Tooltip title={articleItem.url}>
                <Button
                  size="small"
                  icon={<ExternalLink className="h-3.5 w-3.5" />}
                  onClick={openSelectedItemOriginal}
                >
                  {t("watchlists:items.openOriginal", "Open Original")}
                </Button>
              </Tooltip>
            )}
            <Tooltip title={t("watchlists:items.chatAbout", "Chat about this article (c)")}>
              <Button
                size="small"
                icon={<MessageSquare className="h-3.5 w-3.5" />}
                onClick={() => handleChatAboutItem(articleItem)}
                disabled={!articleItem.content && !articleItem.summary && !articleItem.title}
                data-testid="watchlists-item-chat-about"
              >
                {t("watchlists:items.chatAboutButton", "Chat")}
              </Button>
            </Tooltip>
            <Button
              size="small"
              loading={updatingItemId === articleItem.id}
              onClick={() => void handleToggleReviewed(articleItem)}
            >
              {articleItem.reviewed
                ? t("watchlists:items.markUnreviewed", "Mark as unreviewed")
                : t("watchlists:items.markReviewed", "Mark as reviewed")}
            </Button>
          </div>
        </header>

        {isSummaryOnly(articleItem) && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-surface2 px-3 py-2 text-sm text-text">
            <span>
              {t(
                "watchlists:items.summaryOnly.explain",
                "The full article could not be read, so this is the feed's summary. The site may block automated reading."
              )}
            </span>
            <Button
              size="small"
              loading={retryingSource}
              onClick={() => void retrySelectedSource(articleItem.source_id)}
            >
              {t("watchlists:items.summaryOnly.retry", "Check {{feed}} again", {
                feed:
                  sourceNameById.get(articleItem.source_id) ||
                  t("watchlists:items.unknownSource", "Unknown source")
              })}
            </Button>
          </div>
        )}

        {hasAlertSummary(articleItem.alert_summary) && (
          <div
            className="rounded-lg border border-warn/30 bg-warn/10 px-3 py-3 text-sm text-text"
            data-testid="watchlists-item-alert-summary-panel"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-warn" />
                <span className="font-semibold">
                  {formatAlertSummaryLabel(articleItem.alert_summary)}
                </span>
                <Badge
                  variant={severityBadgeVariant(getHighestSeverity(articleItem.alert_summary))}
                  size="sm"
                >
                  {t("watchlists:items.alertSummary.total", "{{count}} matches", {
                    count: articleItem.alert_summary?.total || 0
                  })}
                </Badge>
              </div>
              <Button
                size="small"
                onClick={openAlertsTab}
                data-testid="watchlists-item-open-alerts"
              >
                {t("watchlists:items.alertSummary.openAlerts", "Open Alerts")}
              </Button>
            </div>
            {articleItem.alert_summary?.latest_matched_text && (
              <p className="mt-2 text-text-muted">
                {articleItem.alert_summary.latest_matched_text}
              </p>
            )}
          </div>
        )}

        {selectedItemPreviewImage && !selectedItemBodyHtml.includes("<img") && (
          <img
            src={selectedItemPreviewImage}
            alt={articleItem.title || "article image"}
            className="max-h-[420px] w-full rounded-xl object-cover"
          />
        )}

        {selectedItemRawBody ? (
          selectedItemBodyIsHtml ? (
            <div
              className="space-y-4 text-[15px] leading-7 text-text [&_a]:text-primary [&_a]:underline [&_h1]:text-3xl [&_h1]:font-semibold [&_h2]:text-2xl [&_h2]:font-semibold [&_img]:my-4 [&_img]:max-h-[460px] [&_img]:w-full [&_img]:rounded-lg [&_img]:object-cover [&_p]:my-3"
              dangerouslySetInnerHTML={{ __html: selectedItemBodyHtml }}
            />
          ) : (
            <div className="whitespace-pre-wrap text-[15px] leading-7 text-text">
              {selectedItemRawBody}
            </div>
          )
        ) : (
          <Empty
            image={Empty.PRESENTED_IMAGE_SIMPLE}
            description={t("watchlists:items.noSummary", "No summary available")}
          />
        )}

        {!articleItem.url && (
          <Badge variant="secondary">
            {t(
              "watchlists:items.noUrlHint",
              "This item does not include an original URL."
            )}
          </Badge>
        )}

        <footer className="border-t border-border pt-3">
          <details
            className="rounded-lg border border-border bg-surface/60 px-3 py-2 text-xs text-text-muted"
            data-testid="watchlists-item-operator-meta"
          >
            <summary className="cursor-pointer select-none font-medium text-text-muted hover:text-text">
              {t("watchlists:items.operatorLinks", "Monitor, run & report links")}
            </summary>
            <div className="mt-2 flex flex-wrap items-center gap-1">
              <Button
                size="small"
                type="text"
                onClick={openSelectedItemMonitor}
                data-testid="watchlists-item-jump-monitor"
              >
                {t("watchlists:items.openMonitor", "Open Monitor")}
              </Button>
              <Button
                size="small"
                type="text"
                onClick={openSelectedItemRun}
                data-testid="watchlists-item-jump-run"
              >
                {t("watchlists:items.openRunActivity", "Open Run")}
              </Button>
              <Button
                size="small"
                type="text"
                onClick={openSelectedItemOutputs}
                data-testid="watchlists-item-jump-outputs"
              >
                {t("watchlists:items.openRunOutputs", "View Reports")}
              </Button>
            </div>
          </details>
        </footer>
      </article>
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
      {modalContextHolder}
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
        <div className="grid grid-cols-1 lg:h-[calc(100dvh-7rem)] lg:min-h-[560px] lg:grid-cols-[minmax(340px,40%)_minmax(0,1fr)] lg:grid-rows-[auto_minmax(0,1fr)] xl:grid-cols-[240px_minmax(360px,34%)_minmax(0,1fr)] xl:grid-rows-1">
          <aside
            className="min-h-0 border-b border-border bg-surface/70 p-3 lg:col-span-2 xl:col-span-1 xl:overflow-y-auto xl:border-b-0 xl:border-r"
            aria-label={t("watchlists:items.feedFiltersRegionAria", "Feed filters")}
            data-testid="watchlists-items-left-pane">
            {/* antd sets display on buttons, so the wrapper does the hiding. */}
            <div className="xl:hidden">
              <Button
                block
                aria-expanded={filtersOpen}
                onClick={() => setFiltersOpen((open) => !open)}
                data-testid="watchlists-items-filters-toggle"
              >
                {t("watchlists:items.filtersToggle", "Feeds and filters: {{feed}}", { feed: selectedSourceName })}
              </Button>
            </div>
            <div className={`space-y-4 ${filtersOpen ? "mt-3" : "hidden"} xl:mt-0 xl:block`}>
              <div>
                <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-text-subtle">
                  {t("watchlists:items.smartFeeds", "Smart Feeds")}
                </p>
                <div className="space-y-1">
                  {smartFeedRows.map((row) => {
                    const isActive = smartFilter === row.key
                    return (
                      <button
                        key={row.key}
                        type="button"
                        className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-sm transition ${
                          isActive
                            ? "bg-primary/15 text-text"
                            : "text-text-muted hover:bg-surface2 hover:text-text"
                        }`}
                        onClick={() => handleSmartFilterChange(row.key)}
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
              </div>

              {/* Saved Views moved into the left navigation rail */}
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
                    onChange={(presetId) => {
                      if (!presetId) {
                        setActivePresetId(null)
                        return
                      }
                      applyViewPreset(presetId)
                    }}
                    className="w-full"
                    data-testid="watchlists-items-view-presets-select"
                  />
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Button
                      size="small"
                      onClick={saveCurrentView}
                      data-testid="watchlists-items-view-save"
                    >
                      {activePresetId && !activePresetIsSystem
                        ? t("watchlists:items.savedViews.update", "Update view")
                        : t("watchlists:items.savedViews.save", "Save view")}
                    </Button>
                    <Button
                      size="small"
                      danger
                      disabled={!activePresetId || activePresetIsSystem}
                      onClick={deleteActiveView}
                      data-testid="watchlists-items-view-delete"
                    >
                      {t("watchlists:items.savedViews.delete", "Delete view")}
                    </Button>
                  </div>
                  {selectedWatchlistId != null && legacyViewPresets.length > 0 && (
                    <Button
                      size="small"
                      block
                      onClick={() => void importLegacySavedViews()}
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
                      data-testid="watchlists-items-group-row-all"
                      className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-sm transition ${
                        selectedGroupId === null
                          ? "bg-primary/15 text-text"
                          : "text-text-muted hover:bg-surface2 hover:text-text"
                      }`}
                      onClick={() => handleGroupSelect(null)}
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
                          data-testid={`watchlists-items-group-row-${group.id}`}
                          className={`flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-sm transition ${
                            active
                              ? "bg-primary/15 text-text"
                              : "text-text-muted hover:bg-surface2 hover:text-text"
                          }`}
                          onClick={() => handleGroupSelect(group.id)}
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
                  onChange={(event) => setSourceSearch(event.target.value)}
                  allowClear
                  className="mb-2"
                />
                <div
                  ref={sourceListRef}
                  className="max-h-[430px] space-y-1 overflow-y-auto pr-1"
                  onScroll={expandVisibleSourcesIfNeeded}
                  role="region"
                  aria-label={t("watchlists:items.feedListAria", "Feeds list")}
                  data-testid="watchlists-items-source-list"
                >
                  <button
                    type="button"
                    data-testid="watchlists-items-source-row-all"
                    className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-sm transition ${
                      selectedSourceId === null
                        ? "bg-primary/15 text-text"
                        : "text-text-muted hover:bg-surface2 hover:text-text"
                    }`}
                    onClick={() => handleSourceSelect(null)}
                  >
                    <span className="truncate">{t("watchlists:items.allFeeds", "All Feeds")}</span>
                    <span className="text-xs font-semibold tabular-nums text-text-subtle">
                      {smartCounts.all}
                    </span>
                  </button>

                  {sourcesLoading ? (
                    <div className="flex items-center justify-center py-8">
                      <Spin size="small" />
                    </div>
                  ) : orderedSources.length === 0 ? (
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
                          data-testid={`watchlists-items-source-row-${source.id}`}
                          className={`w-full rounded-lg px-2.5 py-2 text-left text-sm transition ${
                            selected
                              ? "bg-primary/15 text-text"
                              : "text-text-muted hover:bg-surface2 hover:text-text"
                          }`}
                          onClick={() => handleSourceSelect(source.id)}
                        >
                          <div className="truncate font-medium">{source.name}</div>
                          <div className="flex items-center gap-2 text-xs text-text-subtle">
                            <span className="truncate">{getDomain(source.url) || source.url}</span>
                            {sourceVisual.color === "red" && (
                              <span className="shrink-0 text-danger">{sourceVisual.label}</span>
                            )}
                          </div>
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
                        total: orderedSources.length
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
                      { limit: SOURCE_LOAD_MAX_ITEMS }
                    )}
                  </p>
                )}
              </div>
            </div>
          </aside>

          <section
            className="flex min-h-0 flex-col border-b border-border p-3 lg:border-b-0 lg:border-r"
            aria-label={t("watchlists:items.articleListRegionAria", "Updates list and triage controls")}
            data-testid="watchlists-items-list-pane">
            <div className="mb-2 space-y-2 lg:max-h-[55%] lg:overflow-y-auto">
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

              <div className="flex items-center gap-2">
                <Search
                  ref={searchInputRef}
                  placeholder={t("watchlists:items.searchPlaceholder", "Search updates...")}
                  value={itemsSearch}
                  onChange={(event) => {
                    setStoreItemsSearch(event.target.value)
                    setItemsPage(1)
                  }}
                  allowClear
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
                  className="min-w-[150px]"
                  aria-label={t("watchlists:items.sort.label", "Sort")}
                  data-testid="watchlists-items-sort-select"
                />
              </div>
              <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                  <div className="flex items-center gap-2">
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
                  {groupStories && storiesQuery.isError ? (
                    <span className="text-xs text-text-muted" role="status">
                      {t("watchlists:items.stories.error", "Stories could not be grouped. Showing every update.")}
                    </span>
                  ) : groupStories && stories && arranged.feedsByFirstItem.size === 0 ? (
                    <span className="text-xs text-text-muted" role="status">
                      {t("watchlists:items.stories.none", "No story on this page is in more than one feed.")}
                    </span>
                  ) : null}
                </div>
                <Button
                  size="small"
                  type="text"
                  icon={<SlidersHorizontal className="h-3.5 w-3.5" aria-hidden="true" />}
                  aria-expanded={pipelineFiltersOpen || statusFilter !== "all"}
                  onClick={() => setPipelineFiltersOpen((open) => !open)}
                  data-testid="watchlists-items-pipeline-filters-toggle"
                >
                  {t("watchlists:items.showPipelineFilters", "Show pipeline filters")}
                </Button>
              </div>

              {(pipelineFiltersOpen || statusFilter !== "all") && (
                <Segmented<ReaderStatusFilter>
                  block
                  size="small"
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
              <details
                className="sticky top-0 z-10 rounded-lg border border-border bg-surface/95 backdrop-blur-sm"
                open={toolsOpen}
                data-testid="watchlists-items-tools"
              >
              <summary
                className="flex cursor-pointer items-center justify-between gap-2 px-2.5 py-1.5 text-sm text-text-muted"
                onClick={(event) => {
                  event.preventDefault()
                  setToolsOpen((open) => !open)
                }}
              >
                <span className="flex items-center gap-2">
                  <span>{t("watchlists:items.bulkToolsToggle", "Bulk actions")}</span>
                  {selectedItemIds.length > 0 && !toolsOpen && (
                    <Badge variant="primary" size="sm">
                      {t("watchlists:items.batch.selectedCount", "{{count}} selected", {
                        count: selectedItemIds.length
                      })}
                    </Badge>
                  )}
                </span>
              </summary>

              <div className="border-t border-border p-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <Checkbox
                    checked={allPageItemsSelected}
                    indeterminate={somePageItemsSelected}
                    onChange={(event) => handleToggleSelectPage(event.target.checked)}
                    data-testid="watchlists-items-select-page"
                  >
                    {t("watchlists:items.batch.selectPage", "Select page")}
                  </Checkbox>

                  <span
                    className="text-xs text-text-muted"
                    role="status"
                    data-testid="watchlists-items-selected-count"
                  >
                    {t("watchlists:items.batch.selectedCount", "{{count}} selected", {
                      count: selectedItemIds.length
                    })}
                  </span>
                  {!isConstrained && reportAction}
                </div>

                <div className="mt-2 flex flex-wrap items-center gap-2">
                  {selectedItemIds.length > 0 && (
                    <p role="status" className="text-xs text-text-muted">
                      {canReport
                        ? t("watchlists:items.batch.pageOnly", "Changing page or filters clears checks. Your report queue stays saved.")
                        : t("watchlists:items.batch.chooseScope", "Choose a Watchlist before combining updates across runs.")}
                    </p>
                  )}
                  <Button
                    size="small"
                    onClick={handleMarkSelectedReviewed}
                    disabled={selectedUnreviewedItemIds.length === 0 || batchReviewScope !== null || collectingAllFiltered}
                    loading={batchReviewScope === "selected"}
                    data-testid="watchlists-items-mark-selected"
                  >
                    {t("watchlists:items.batch.markSelected", "Mark selected as reviewed")}
                  </Button>

                  <Button
                    size="small"
                    onClick={handleMarkSelectedUnread}
                    disabled={selectedReviewedItemIds.length === 0 || batchReviewScope !== null || collectingAllFiltered}
                    data-testid="watchlists-items-mark-selected-unread"
                  >
                    {t("watchlists:items.batch.markSelectedUnread", "Mark selected unread")}
                  </Button>

                  <Button
                    size="small"
                    onClick={() => void handleQueueSelectedForBriefing()}
                    disabled={selectedUnqueuedItemIds.length === 0 || batchReviewScope !== null || collectingAllFiltered}
                    data-testid="watchlists-items-queue-selected"
                  >
                    {t("watchlists:items.batch.queueSelected", "Queue for briefing")}
                  </Button>

                  <Button
                    size="small"
                    onClick={handleMarkPageReviewed}
                    disabled={pageUnreviewedItemIds.length === 0 || batchReviewScope !== null || collectingAllFiltered}
                    loading={batchReviewScope === "page"}
                    data-testid="watchlists-items-mark-page"
                  >
                    {t("watchlists:items.batch.markPage", "Mark page as reviewed")}
                  </Button>

                  <Button
                    size="small"
                    onClick={() => void handleMarkAllFilteredReviewed()}
                    disabled={batchReviewScope !== null}
                    loading={batchReviewScope === "allFiltered" || collectingAllFiltered}
                    data-testid="watchlists-items-mark-all-filtered"
                  >
                    {t(
                      "watchlists:items.batch.markAllFiltered",
                      "Mark all filtered updates"
                    )}
                  </Button>

                  <Button
                    size="small"
                    icon={<MessageSquare className="h-3.5 w-3.5" />}
                    onClick={handleChatAboutSelected}
                    disabled={selectedItemIds.length === 0}
                    data-testid="watchlists-items-chat-selected"
                  >
                    {t("watchlists:items.batch.chatSelected", "Chat about selected ({{count}})", {
                      count: selectedItemIds.length
                    })}
                  </Button>
                </div>

                {collectingAllFiltered && (
                  <p
                    className="mt-2 text-xs text-text-subtle"
                    data-testid="watchlists-items-batch-collecting-all-filtered"
                  >
                    {t(
                      "watchlists:items.batch.collectingAllFiltered",
                      "Collecting unread items that match current filters..."
                    )}
                  </p>
                )}

                {batchReviewProgress && (
                  <div
                    className="mt-2 space-y-2 rounded-lg border border-border bg-surface px-3 py-2"
                    role="status"
                    aria-live="polite"
                    data-testid="watchlists-items-batch-progress"
                  >
                    <span className="sr-only" data-testid="watchlists-items-batch-progress-panel" />
                    <div className="flex items-center justify-between gap-2 text-xs font-semibold uppercase tracking-wide text-text-subtle">
                      <span>
                        {t("watchlists:items.batch.progressLabel", "Batch review progress")}
                      </span>
                      <span data-testid="watchlists-items-batch-progress-count">
                        {batchReviewProgress.processed} / {batchReviewProgress.total}
                      </span>
                    </div>
                    <Progress
                      percent={batchProgressPercent}
                      size="small"
                      status={batchReviewProgress.phase === "failed" ? "exception" : "active"}
                      showInfo={false}
                    />
                    <p
                      className="text-xs text-text-muted"
                      data-testid="watchlists-items-batch-progress-summary"
                    >
                      {batchProgressSummary}
                    </p>
                    <div className="flex flex-wrap items-center gap-2">
                      {batchReviewScope === null && batchReviewProgress.failedItemIds.length > 0 && (
                        <Button
                          size="small"
                          onClick={retryFailedBatchReview}
                          data-testid="watchlists-items-batch-retry-failed"
                        >
                          {t("watchlists:items.batch.retryFailed", "Retry {{count}} failed", {
                            count: batchReviewProgress.failedItemIds.length
                          })}
                        </Button>
                      )}
                      {batchReviewScope === null && (
                        <Button
                          size="small"
                          type="text"
                          onClick={() => setBatchReviewProgress(null)}
                          data-testid="watchlists-items-batch-progress-dismiss"
                        >
                          {t("watchlists:items.batch.dismissProgress", "Dismiss")}
                        </Button>
                      )}
                    </div>
                  </div>
                )}

                <p
                  className="mt-2 text-xs text-text-subtle"
                  data-testid="watchlists-items-batch-scope-summary"
                >
                  {t(
                    "watchlists:items.batch.scopeSummary",
                    "Selected: {{selected}} unread • This page: {{page}} unread • All filtered: {{allFiltered}} unread.",
                    {
                      selected: selectedUnreviewedCount,
                      page: pageUnreviewedCount,
                      allFiltered: allFilteredUnreadEstimate
                    }
                  )}
                </p>

              </div>
              </details>
              ) : null}
            </div>

            <div
              className={`min-h-0 flex-1 space-y-1 pr-1 lg:overflow-y-auto ${isConstrained && reportAction ? "pb-[calc(5rem+env(safe-area-inset-bottom))]" : ""}`}
              role="region"
              aria-label={t("watchlists:items.articleListAria", "Updates list")}
              data-testid="watchlists-items-list">
              {itemsLoading ? (
                <div className="flex items-center justify-center py-12">
                  <Spin />
                </div>
              ) : displayedItems.length === 0 ? (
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
                  {trulyEmptyWatchlists && navigate ? (
                    <Button type="primary" onClick={() => navigate("/watchlists")}>
                      {t("watchlists:items.createWatchlist", "Create a watchlist")}
                    </Button>
                  ) : null}
                </Empty>
              ) : (
                displayedItems.map((item) => {
                  const selected = item.id === selectedItemId
                  const rowTitle = item.title || t("watchlists:items.untitled", "Untitled item")
                  const sourceLabel =
                    sourceNameById.get(item.source_id) ||
                    t("watchlists:items.unknownSource", "Unknown source")
                  const description = itemDescriptionsById.get(item.id)
                  const noSummary = t("watchlists:items.noSummary", "No summary available")
                  const imageUrl = itemImagesById.get(item.id)
                  const reviewStateLabel = item.reviewed
                    ? t("watchlists:items.rowStatusReviewed", "Reviewed")
                    : t("watchlists:items.rowStatusUnread", "Unread")
                  const alertSummary = item.alert_summary
                  const alertSeverity = getHighestSeverity(alertSummary)
                  const rowAriaLabel = t(
                    "watchlists:accessibilityHardening.item.open",
                    "Open update: {{title}}",
                    { title: rowTitle }
                  )
                  const rowDescription = t(
                    "watchlists:accessibilityHardening.item.description",
                    "{{state}}. Source: {{source}}.",
                    {
                      source: sourceLabel,
                      state: reviewStateLabel
                    }
                  )
                  const rowDescriptionId = `watchlists-item-row-description-${item.id}`
                  const storyFeeds = arranged.feedsByFirstItem.get(item.id)
                  const storyMembers = arranged.storyByFirstItem.get(item.id)
                  const isStoryCollapsed = Boolean(collapsedStories[item.id])
                  const storyUnreadCount = storyMembers
                    ? storyMembers.filter((member) => !member.reviewed).length
                    : 0

                  return (
                    <React.Fragment key={item.id}>
                    {storyFeeds !== undefined && storyMembers && (
                      <div
                        className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface2/60 px-2.5 py-1.5 text-xs"
                        data-testid={`watchlists-story-header-${item.id}`}
                      >
                        <button
                          type="button"
                          className="inline-flex items-center gap-1.5 font-semibold text-text-muted hover:text-text"
                          aria-expanded={!isStoryCollapsed}
                          onClick={() =>
                            setCollapsedStories((prev) => ({
                              ...prev,
                              [item.id]: !prev[item.id]
                            }))
                          }
                          data-testid={`watchlists-story-toggle-${item.id}`}
                        >
                          {isStoryCollapsed ? (
                            <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                          ) : (
                            <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                          )}
                          <span>
                            {t("watchlists:items.stories.heading", "Same story in {{count}} feeds", {
                              count: storyFeeds
                            })}
                          </span>
                          <Badge variant="secondary" size="sm">
                            {t("watchlists:items.stories.articleCount", "{{count}} articles", {
                              count: storyMembers.length
                            })}
                          </Badge>
                        </button>
                        {storyUnreadCount > 0 && (
                          <Button
                            size="small"
                            type="link"
                            onClick={() => handleMarkStoryRead(storyMembers)}
                            data-testid={`watchlists-story-mark-read-${item.id}`}
                          >
                            {t("watchlists:items.stories.markStoryRead", "Mark story read")}
                          </Button>
                        )}
                      </div>
                    )}
                    <div
                      id={itemRowId(item.id)}
                      data-testid={`watchlists-item-row-${item.id}`}
                      className={`flex w-full items-start gap-3 rounded-xl border px-3 py-3 text-left transition ${
                        arranged.storyItemIds.has(item.id) ? "border-s-2 border-s-border ps-4 " : ""
                      }${
                        selected
                          ? "border-primary bg-primary/15"
                          : "border-transparent hover:border-border hover:bg-surface2"
                      }`}
                    >
                      <div className="pt-0.5">
                        <Checkbox
                          checked={selectedItemIdSet.has(item.id)}
                          aria-label={t(
                            "watchlists:accessibilityHardening.item.select",
                            "Select update: {{title}}",
                            { title: rowTitle }
                          )}
                          onChange={(event) =>
                            handleToggleItemSelected(item.id, event.target.checked)
                          }
                          data-testid={`watchlists-item-select-${item.id}`}
                        />
                      </div>

                      <div className="min-w-0 flex-1">
                          <button
                            type="button"
                            aria-label={rowAriaLabel}
                            aria-describedby={rowDescriptionId}
                            aria-pressed={selected}
                            className="flex w-full items-start gap-3 rounded-lg text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                            onClick={() => openItem(item.id)}
                          >
                            <div className="mt-1.5 shrink-0" aria-hidden="true">
                              {item.reviewed ? (
                                <CheckCircle2
                                  className="h-3.5 w-3.5 text-text-subtle/70"
                                  aria-label={t("watchlists:items.rowStatusReviewed", "Reviewed")}
                                />
                              ) : (
                                <span
                                  className="block h-2.5 w-2.5 rounded-full bg-primary"
                                  role="img"
                                  aria-label={t("watchlists:items.rowStatusUnread", "Unread")}
                                />
                              )}
                            </div>

                            {imageUrl ? (
                              <img
                                src={imageUrl}
                                alt={item.title || "article"}
                                loading="lazy"
                                className="h-12 w-12 shrink-0 rounded-md object-cover"
                              />
                            ) : (
                              <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-md bg-surface2 text-sm font-semibold uppercase text-text-subtle">
                                {sourceLabel.charAt(0) || "?"}
                              </div>
                            )}

                            <div className="min-w-0 flex-1 space-y-1">
                              <span id={rowDescriptionId} className="sr-only">
                                {rowDescription}
                              </span>
                              <div className="flex items-start justify-between gap-2">
                                <h3
                                  className={`line-clamp-2 text-base ${
                                    item.reviewed
                                      ? "font-normal text-text-muted"
                                      : "font-semibold text-text"
                                  }`}
                                >
                                  {rowTitle}
                                </h3>
                                <div className="flex shrink-0 flex-col items-end gap-1">
                                  <span
                                    className="sr-only"
                                    data-testid={`watchlists-item-row-review-state-${item.id}`}
                                  >
                                    {reviewStateLabel}
                                  </span>
                                  <span className="text-xs font-medium text-text-subtle">
                                    {renderItemTimestamp(item, t)}
                                  </span>
                                </div>
                              </div>
                              <p className="line-clamp-2 break-words text-sm text-text-muted" style={{ WebkitLineClamp: descriptionRows }}>
                                {description || noSummary}
                              </p>
                              {hasAlertSummary(alertSummary) && (
                                <div
                                  className="flex flex-wrap items-center gap-1.5 text-xs text-text-subtle"
                                  data-testid={`watchlists-item-row-alert-summary-${item.id}`}
                                >
                                  <Badge variant={severityBadgeVariant(alertSeverity)} size="sm">
                                    {formatAlertSummaryLabel(alertSummary)}
                                  </Badge>
                                  {alertSummary?.latest_matched_text && (
                                    <span className="line-clamp-1">
                                      {alertSummary.latest_matched_text}
                                    </span>
                                  )}
                                </div>
                              )}
                              <p className="truncate text-xs font-medium text-text-subtle">
                                {sourceLabel}
                              </p>
                            </div>
                          </button>
                      </div>
                    </div>
                    </React.Fragment>
                  )
                })
              )}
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
