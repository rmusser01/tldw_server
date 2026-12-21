import React, { Suspense, useCallback, useEffect, useMemo, useRef } from "react"
import { Button, Drawer, Input, Modal, Popover, Select, Switch, Tabs, Tag, Tooltip } from "antd"
import { Alert as DesignSystemAlert } from "@/components/ui/primitives"
import { Badge } from "@/components/ui/primitives/Badge"
import ConfigProvider from "antd/es/config-provider"
import type { TabsProps } from "antd"
import {
  AlertTriangle,
  BellRing,
  BookOpen,
  CalendarClock,
  CheckCircle2,
  Command,
  Compass,
  ExternalLink,
  FileOutput,
  FileText,
  HelpCircle,
  LayoutDashboard,
  MoreHorizontal,
  Newspaper,
  Pencil,
  Plus,
  Play,
  RefreshCw,
  Rss,
  Settings,
  ShieldAlert,
  Upload,
  Wrench
} from "lucide-react"
import { useLocation } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import { useServerOnline } from "@/hooks/useServerOnline"
import {
  useInvalidateWatchlists,
  useIsCurrentWatchlistsAccount,
  useSetWatchlistsQueryData,
  useWatchlistsAccountGeneration,
  useWatchlistsQuery
} from "@/hooks/useWatchlistsQuery"
import { PageShell } from "@/components/Common/PageShell"
import WorkspaceConnectionGate from "@/components/Common/WorkspaceConnectionGate"
import { downloadBlob } from "@/utils/download-blob"
import {
  bulkCreateSources,
  createWatchlist,
  createWatchlistJob,
  createWatchlistSource,
  exportOpml,
  exportRunsCsv,
  fetchWatchlistRuns,
  fetchWatchlists,
  getWatchlist,
  triggerWatchlistRun,
  updateWatchlist,
  updateWatchlistJob,
  updateWatchlistSource
} from "@/services/watchlists"
import { fetchWatchlistsOverviewData } from "@/services/watchlists-overview"
import { useWatchlistsStore } from "@/store/watchlists"
import { useHeldDocumentTitle } from "@/utils/document-title"
import { useTutorialStore } from "@/store/tutorials"
import type {
  PaginatedResponse,
  WatchlistContainer,
  WatchlistDomain,
  WatchlistJobCreate,
  WatchlistJobUpdate,
  WatchlistPriority,
  WatchlistRun,
  WatchlistSourceCreate,
  WatchlistStatus,
  WatchlistTab
} from "@/types/watchlists"
import { getWizardSourceLink, type RecordCreatedSource } from "./OverviewTab/pipeline-wizard-sources"
import {
  WatchlistSetupWizard,
  type WatchlistSetupCompleteResult,
  type WatchlistSetupPreset
} from "./SetupWizard"
import {
  WATCHLISTS_ISSUE_REPORT_URL,
  WATCHLISTS_MAIN_DOCS_URL,
  WATCHLISTS_TAB_HELP_DOCS
} from "./shared/help-docs"
import {
  WatchlistsMobileNavigation,
  type WatchlistsMobileNavigationGroup
} from "./shared/WatchlistsMobileNavigation"
import { useWatchlistsViewport } from "./shared/useWatchlistsViewport"
import { WatchlistsCommandPalette, useWatchlistsCommands } from "./shared/WatchlistsCommandPalette"
import { useWatchlistsKeyboardShortcuts } from "./shared/useWatchlistsKeyboardShortcuts"
import {
  buildRunStateNotificationKey,
  dedupeRunNotificationEvents,
  groupRunNotificationEvents,
  getRunFailureHint,
  resolveRunNotificationsPollPlan,
  resolveStalledRunNotification,
  resolveRunTransitionNotification,
  shouldNotifyNewTerminalRun
} from "./RunsTab/run-notifications"
import { trackWatchlistsOnboardingTelemetry } from "@/utils/watchlists-onboarding-telemetry"
import { deleteWatchlistAndPauseMonitors, undoDeleteWatchlist } from "./watchlist-delete"
import {
  readLastWatchlistId,
  resolvePreferredWatchlistId,
  writeLastWatchlistId
} from "./watchlist-selection"
import { restoreFocusToElement } from "./shared/focus-management"
import { AllWatchlists, type AllWatchlistsFilter } from "./shared/AllWatchlists"
import { FIRST_CATALOG_PAGE, useWatchlistsCatalog, WatchlistsCatalogPagination } from "./shared/WatchlistsCatalog"
import { getWatchlistsErrorStatus } from "./shared/watchlists-error"
import { WatchlistSubViews } from "./shared/WatchlistSubViews"
import { WatchlistSwitcher, type WatchlistChoice } from "./shared/WatchlistSwitcher"

const RUN_NOTIFICATIONS_POLL_MS = 15_000
const WATCHLISTS_PAGE = { ...FIRST_CATALOG_PAGE, include_summary: true }
const EMPTY_WATCHLISTS: WatchlistContainer[] = []
const RUN_NOTIFICATIONS_PAGE_SIZE = 25
const RUN_NOTIFICATIONS_REDUCED_PAGE_SIZE = 10
const RUN_NOTIFICATIONS_MIN_POLL_MS = 100
const RUN_NOTIFICATIONS_BACKGROUND_POLL_MS = 60_000
const RUN_NOTIFICATIONS_RUNS_TAB_POLL_MS = 30_000
const RUN_STALLED_THRESHOLD_MS = 45 * 60_000
const SHOW_ALL_VIEWS_STORAGE_KEY = "watchlists:show-all-views:v1"
const TUTORIAL_ID = "watchlists-basics"
const HELP_TRIGGER_ID = "watchlists-help-trigger"
const SUCCESSFUL_RUN_STATUSES = new Set(["completed", "succeeded", "success", "done", "finished"])
const TAB_PANEL_FALLBACK = (
  <div className="py-6 text-sm text-text-muted" data-testid="watchlists-tab-loading" />
)

const OverviewTab = React.lazy(() =>
  import("./OverviewTab/OverviewTab").then((module) => ({ default: module.OverviewTab }))
)
const SourcesTab = React.lazy(() =>
  import("./SourcesTab/SourcesTab").then((module) => ({ default: module.SourcesTab }))
)
const JobsTab = React.lazy(() =>
  import("./JobsTab/JobsTab").then((module) => ({ default: module.JobsTab }))
)
const RunsTab = React.lazy(() =>
  import("./RunsTab/RunsTab").then((module) => ({ default: module.RunsTab }))
)
const ItemsTab = React.lazy(() =>
  import("./ItemsTab/ItemsTab").then((module) => ({ default: module.ItemsTab }))
)
const OutputsTab = React.lazy(() =>
  import("./OutputsTab/OutputsTab").then((module) => ({ default: module.OutputsTab }))
)
const TemplatesTab = React.lazy(() =>
  import("./TemplatesTab/TemplatesTab").then((module) => ({ default: module.TemplatesTab }))
)
const SettingsTab = React.lazy(() =>
  import("./SettingsTab/SettingsTab").then((module) => ({ default: module.SettingsTab }))
)
const AlertsTab = React.lazy(() =>
  import("./AlertsTab/AlertsTab").then((module) => ({ default: module.AlertsTab }))
)
const WatchlistsDiscoveryChatDrawer = React.lazy(() =>
  import("./DiscoveryChat/WatchlistsDiscoveryChatDrawer").then((module) => ({
    default: module.WatchlistsDiscoveryChatDrawer
  }))
)
const StarterListsModal = React.lazy(() =>
  import("./StarterLists/StarterListsModal").then((module) => ({
    default: module.StarterListsModal
  }))
)

/** Primary 5 cadence-aligned tabs in the progressive disclosure layout (ADR-141). */
const PROGRESSIVE_PRIMARY_TABS = ["overview", "items", "alerts", "outputs", "sources"] as const

/** Full 9-tab order used in flat tab bar mode. */
const ALL_TAB_KEYS: WatchlistsTabKey[] = [
  "overview",
  "sources",
  "jobs",
  "runs",
  "items",
  "alerts",
  "outputs",
  "templates",
  "settings"
]

/** Views that share a primary tab with another view */
const SECONDARY_IN_PRIMARY: Record<string, string> = {
  jobs: "sources",      // Monitors section inside Setup & Health tab
  runs: "sources",      // Activity section inside Setup & Health tab
  templates: "outputs", // Templates section inside Reports tab
  settings: "overview"  // Settings opens in a drawer on desktop
}

const readShowAllViews = (): boolean => {
  if (typeof window === "undefined") return false
  try {
    return localStorage.getItem(SHOW_ALL_VIEWS_STORAGE_KEY) === "true"
  } catch {
    return false
  }
}

const writeShowAllViews = (value: boolean): void => {
  if (typeof window === "undefined") return
  try {
    localStorage.setItem(SHOW_ALL_VIEWS_STORAGE_KEY, String(value))
  } catch {
    // localStorage may be unavailable
  }
}

type WatchlistsTabKey =
  | "overview"
  | "sources"
  | "jobs"
  | "runs"
  | "items"
  | "alerts"
  | "outputs"
  | "templates"
  | "settings"

interface OrientationAction {
  key: string
  label: string
  target: WatchlistsTabKey
}

interface TabOrientation {
  title: string
  description: string
  actions: OrientationAction[]
}

interface WatchlistFormState {
  name: string
  description: string
  objective: string
  domain: WatchlistDomain
  status: WatchlistStatus
  priority: WatchlistPriority
  tagsText: string
}

interface SetupWizardLaunchConfig {
  preset?: WatchlistSetupPreset
  includeAudio?: boolean
  importOpml?: boolean
}

const WATCHLIST_FORM_DEFAULTS: WatchlistFormState = {
  name: "",
  description: "",
  objective: "",
  domain: "general",
  status: "active",
  priority: "medium",
  tagsText: ""
}

const WATCHLIST_DOMAIN_LABELS: Record<WatchlistDomain, string> = {
  cti_osint: "CTI / OSINT",
  news: "News",
  sports: "Sports",
  culture: "Culture",
  creator: "Creator",
  general: "General"
}

const WATCHLIST_STATUS_LABELS: Record<WatchlistStatus, string> = {
  active: "Active",
  paused: "Paused",
  archived: "Archived"
}

const WATCHLIST_PRIORITY_LABELS: Record<WatchlistPriority, string> = {
  low: "Low",
  medium: "Medium",
  high: "High",
  critical: "Critical"
}

const SETUP_DESTINATION_TAB: Record<WatchlistSetupCompleteResult["destination"], WatchlistsTabKey> = {
  sources: "sources",
  jobs: "jobs",
  outputs: "outputs"
}

const toWatchlistFormState = (watchlist: WatchlistContainer | null): WatchlistFormState => {
  if (!watchlist) return WATCHLIST_FORM_DEFAULTS
  return {
    name: watchlist.name || "",
    description: watchlist.description || "",
    objective: watchlist.objective || "",
    domain: watchlist.domain || "general",
    status: watchlist.status || "active",
    priority: watchlist.priority || "medium",
    tagsText: Array.isArray(watchlist.tags) ? watchlist.tags.join(", ") : ""
  }
}

const toOptionalText = (value: string): string | undefined => {
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : undefined
}

const toTags = (value: string): string[] =>
  value
    .split(",")
    .map((tag) => tag.trim())
    .filter((tag) => tag.length > 0)

const resolveRunNotificationsPollMs = (): number => {
  if (typeof window === "undefined") return RUN_NOTIFICATIONS_POLL_MS
  const override = Number(
    (window as { __TLDW_WATCHLISTS_RUN_NOTIFICATIONS_POLL_MS?: unknown })
      .__TLDW_WATCHLISTS_RUN_NOTIFICATIONS_POLL_MS
  )
  if (!Number.isFinite(override)) return RUN_NOTIFICATIONS_POLL_MS
  return Math.max(RUN_NOTIFICATIONS_MIN_POLL_MS, Math.floor(override))
}

/** Main container for the Watchlists module: pick a Watchlist, then work in its views. */
export const WatchlistsPlaygroundPage: React.FC = () => (
  <WatchlistsPage key={useWatchlistsAccountGeneration()} />
)

const useSafeLocationSearch = (): string => {
  try {
    return useLocation().search
  } catch {
    return typeof window !== "undefined" ? window.location.search : ""
  }
}

const WatchlistsPage: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const routerSearch = useSafeLocationSearch()
  const isOnline = useServerOnline()
  const notification = useAntdNotification()

  const activeTab = useWatchlistsStore((s) => s.activeTab)
  const runsPollingActive = useWatchlistsStore((s) => s.pollingActive)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)
  const catalog = useWatchlistsCatalog("containers", null, fetchWatchlists, true, WATCHLISTS_PAGE)
  const firstPage = catalog.first.data
  const firstItems = Array.isArray(firstPage?.items) ? firstPage.items : EMPTY_WATCHLISTS
  const watchlists = Array.isArray(catalog.query.data?.items) ? catalog.query.data.items : EMPTY_WATCHLISTS
  const requestedId = selectedWatchlistId ?? readLastWatchlistId()
  const listed = watchlists.find(item => item.id === requestedId) ?? firstItems.find(item => item.id === requestedId)
  const needsLookup = requestedId != null && !listed && firstPage != null && firstPage.total > firstItems.length
  const target = useWatchlistsQuery("container", { id: requestedId }, async ({ signal }) => {
    try {
      return await getWatchlist(requestedId!, signal)
    } catch (error) {
      const status = getWatchlistsErrorStatus(error)
      if (status === 404 || status === 410) return null
      throw error
    }
  }, { enabled: needsLookup })
  const requestedWatchlist = listed ?? (needsLookup ? target.data : null)
  const selectedWatchlist = selectedWatchlistId === requestedWatchlist?.id ? requestedWatchlist : null
  const selectionPending = needsLookup && !target.isSuccess
  const selectionError = needsLookup && target.isError
  const overviewQuery = useWatchlistsQuery("overview", { watchlist_id: selectedWatchlistId },
    ({ signal }) => fetchWatchlistsOverviewData({ watchlist_id: selectedWatchlistId ?? undefined }, signal), {
      enabled: selectedWatchlist != null
    })
  const overviewData = overviewQuery.data
  const overviewHealth = overviewData?.health
  const setQueryData = useSetWatchlistsQueryData()
  const invalidate = useInvalidateWatchlists()
  const isCurrentAccount = useIsCurrentWatchlistsAccount()
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const openRunDetail = useWatchlistsStore((s) => s.openRunDetail)
  const openSourceForm = useWatchlistsStore((s) => s.openSourceForm)
  const openJobForm = useWatchlistsStore((s) => s.openJobForm)
  const setSelectedWatchlistId = useWatchlistsStore((s) => s.setSelectedWatchlistId)
  const resetStore = useWatchlistsStore((s) => s.resetStore)
  const discoveryChatOpen = useWatchlistsStore((s) => s.discoveryChatOpen)
  const openDiscoveryChat = useWatchlistsStore((s) => s.openDiscoveryChat)
  const closeDiscoveryChat = useWatchlistsStore((s) => s.closeDiscoveryChat)
  const starterListsOpen = useWatchlistsStore((s) => s.starterListsOpen)
  const openStarterLists = useWatchlistsStore((s) => s.openStarterLists)
  const closeStarterLists = useWatchlistsStore((s) => s.closeStarterLists)
  const startTutorial = useTutorialStore((s) => s.startTutorial)
  const runStatusRef = useRef<Map<number, string>>(new Map())
  const notifiedRunStatesRef = useRef<Set<string>>(new Set())
  const initializedRunPollingRef = useRef(false)
  const lastNotificationReadRef = useRef(0)
  const runNotificationKeysRef = useRef(new Set<string>())
  const notificationRef = useRef(notification)
  notificationRef.current = notification
  const sessionStartedAtMsRef = useRef<number>(Date.now())
  const [documentVisible, setDocumentVisible] = React.useState<boolean>(() => {
    if (typeof document === "undefined") return true
    return document.visibilityState !== "hidden"
  })
  const lastNonSettingsTabRef = useRef<WatchlistTab>("overview")

  const [dirtyAlert, setDirtyAlert] = React.useState(false)
  const [showAllViews, setShowAllViews] = React.useState(readShowAllViews)
  const [settingsDrawerOpen, setSettingsDrawerOpen] = React.useState(false)
  const [commandPaletteOpen, setCommandPaletteOpen] = React.useState(false)
  const [hasOpenedDiscoveryChat, setHasOpenedDiscoveryChat] = React.useState(false)
  useEffect(() => {
    if (discoveryChatOpen) {
      setHasOpenedDiscoveryChat(true)
    }
  }, [discoveryChatOpen])
  const [hasOpenedStarterLists, setHasOpenedStarterLists] = React.useState(false)
  useEffect(() => {
    if (starterListsOpen) {
      setHasOpenedStarterLists(true)
    }
  }, [starterListsOpen])
  const [shortcutsHelpOpen, setShortcutsHelpOpen] = React.useState(false)
  const [moreActionsOpen, setMoreActionsOpen] = React.useState(false)
  const [healthPopoverOpen, setHealthPopoverOpen] = React.useState(false)
  const [allWatchlistsFilter, setAllWatchlistsFilter] = React.useState<AllWatchlistsFilter>("all")
  const pendingHelpActionRef = useRef<(() => void) | null>(null)
  const [setupWizardOpen, setSetupWizardOpen] = React.useState(false)
  const [setupWizardConfig, setSetupWizardConfig] = React.useState<SetupWizardLaunchConfig>({})
  const [watchlistFormOpen, setWatchlistFormOpen] = React.useState(false)
  const [watchlistFormSaving, setWatchlistFormSaving] = React.useState(false)
  const [watchlistForm, setWatchlistForm] = React.useState<WatchlistFormState>(WATCHLIST_FORM_DEFAULTS)
  const [deleteConfirmOpen, setDeleteConfirmOpen] = React.useState(false)
  const [deleting, setDeleting] = React.useState(false)
  const { isConstrained } = useWatchlistsViewport()

  const showingAll = activeTab === "all" && firstItems.length > 0
  const archivedWatchlistsQuery = useWatchlistsQuery(
    "containers-archived",
    { ...WATCHLISTS_PAGE, status: "archived" },
    ({ signal }) => fetchWatchlists({ ...WATCHLISTS_PAGE, status: "archived" }, signal),
    { enabled: showingAll && allWatchlistsFilter === "archived" }
  )
  const archivedWatchlists = Array.isArray(archivedWatchlistsQuery.data?.items)
    ? archivedWatchlistsQuery.data.items
    : EMPTY_WATCHLISTS

  const closeHelpThen = useCallback((action: () => void) => {
    pendingHelpActionRef.current = action
    setShortcutsHelpOpen(false)
  }, [])

  const handleHelpAfterOpenChange = useCallback((open: boolean) => {
    if (open) return
    const action = pendingHelpActionRef.current
    pendingHelpActionRef.current = null
    action?.()
  }, [])
  useEffect(() => {
    if (!firstPage || selectionPending) return
    const nextId = requestedWatchlist?.id ?? resolvePreferredWatchlistId(firstItems, selectedWatchlistId, readLastWatchlistId())
    if (nextId !== selectedWatchlistId) setSelectedWatchlistId(nextId)
    else if (nextId != null) writeLastWatchlistId(nextId)
  }, [firstPage, firstItems, requestedWatchlist, selectionPending, selectedWatchlistId, setSelectedWatchlistId])

  useHeldDocumentTitle(
    selectedWatchlist
      ? t("watchlists:documentTitle", "{{name}} | Watchlists", { name: selectedWatchlist.name })
      : t("watchlists:title", "Watchlists")
  )

  const catalogPage = catalog.pagination.page
  const updateVisibleCatalogPages = useCallback((
    update: (data: PaginatedResponse<WatchlistContainer> | undefined, page: number) => PaginatedResponse<WatchlistContainer> | undefined
  ) => {
    for (const page of new Set([1, catalogPage])) {
      setQueryData<PaginatedResponse<WatchlistContainer>>("containers", { ...WATCHLISTS_PAGE, page }, current => update(current, page))
    }
  }, [catalogPage, setQueryData])

  const cacheWatchlist = useCallback((watchlist: WatchlistContainer, added = true) => {
    if (!isCurrentAccount()) return
    setQueryData<WatchlistContainer>("container", { id: watchlist.id }, () => watchlist)
    updateVisibleCatalogPages((current, page) => {
      if (!current) return page === 1 ? { items: [watchlist], total: 1 } : current
      if (current.items.some(item => item.id === watchlist.id)) {
        return { ...current, items: current.items.map(item => item.id === watchlist.id ? watchlist : item) }
      }
      if (!added) return current
      const items = page === 1 ? [watchlist, ...current.items].slice(0, FIRST_CATALOG_PAGE.size) : current.items
      return { ...current, items, total: current.total + 1 }
    })
    setSelectedWatchlistId(watchlist.id)
    void invalidate("containers", "overview")
  }, [invalidate, isCurrentAccount, setQueryData, setSelectedWatchlistId, updateVisibleCatalogPages])

  const openCreateWatchlistForm = useCallback((config: SetupWizardLaunchConfig = {}) => {
    setSetupWizardConfig(config)
    setSetupWizardOpen(true)
  }, [])

  const openEditWatchlistForm = useCallback(() => {
    setMoreActionsOpen(false)
    setWatchlistForm(toWatchlistFormState(selectedWatchlist))
    setWatchlistFormOpen(true)
  }, [selectedWatchlist])

  const closeWatchlistForm = useCallback(() => {
    if (watchlistFormSaving) return
    setWatchlistFormOpen(false)
  }, [watchlistFormSaving])

  const saveWatchlistForm = useCallback(async () => {
    if (!selectedWatchlist) return
    const name = watchlistForm.name.trim()
    if (!name) {
      notification.error({
        message: t("watchlists:containers.nameRequired", "Enter a Watchlist name"),
        placement: "bottomRight",
        duration: 5
      })
      return
    }

    const payload = {
      name,
      description: toOptionalText(watchlistForm.description),
      objective: toOptionalText(watchlistForm.objective),
      domain: watchlistForm.domain,
      status: watchlistForm.status,
      priority: watchlistForm.priority,
      tags: toTags(watchlistForm.tagsText)
    }

    setWatchlistFormSaving(true)
    try {
      const updated = await updateWatchlist(selectedWatchlist.id, payload)
      if (!isCurrentAccount()) return
      cacheWatchlist(updated, false)
      notification.success({
        message: t("watchlists:containers.updated", "Watchlist updated"),
        placement: "bottomRight",
        duration: 5
      })
      setWatchlistFormOpen(false)
    } catch (err) {
      if (!isCurrentAccount()) return
      console.error("Failed to save Watchlist:", err)
      notification.error({
        message: t("watchlists:containers.saveError", "Failed to save Watchlist"),
        placement: "bottomRight",
        duration: 5
      })
    } finally {
      setWatchlistFormSaving(false)
    }
  }, [
    cacheWatchlist,
    isCurrentAccount,
    notification,
    selectedWatchlist,
    t,
    watchlistForm
  ])

  const deleteSelectedWatchlist = useCallback(async () => {
    const watchlist = selectedWatchlist
    if (!watchlist) return
    setDeleting(true)
    try {
      const pausedMonitorIds = await deleteWatchlistAndPauseMonitors(watchlist.id)
      const restoreWindowSeconds = pausedMonitorIds.restoreWindowSeconds ?? 10
      if (!isCurrentAccount()) return
      setDeleteConfirmOpen(false)
      setWatchlistFormOpen(false)
      updateVisibleCatalogPages(current => current && ({
        ...current,
        items: current.items.filter((item) => item.id !== watchlist.id),
        total: Math.max(0, current.total - 1)
      }))
      setQueryData<WatchlistContainer | null>("container", { id: watchlist.id }, () => null)
      void invalidate("containers", "overview", "jobs")
      const key = `watchlists-deleted-${watchlist.id}`
      const undo = async () => {
        notification.destroy(key)
        try {
          const restored = await undoDeleteWatchlist(watchlist, pausedMonitorIds)
          if (!isCurrentAccount()) return
          cacheWatchlist(restored)
          void invalidate("jobs")
        } catch (err) {
          if (!isCurrentAccount()) return
          console.error("Failed to restore Watchlist:", err)
          notification.error({
            message: t("watchlists:containers.restoreError", "Could not restore the Watchlist"),
            placement: "bottomRight",
            duration: 0
          })
        }
      }
      notification.success({
        key,
        message: t("watchlists:containers.deleted", "Deleted {{name}}", { name: watchlist.name }),
        placement: "bottomRight",
        duration: restoreWindowSeconds,
        actions: (
          <Button size="small" onClick={() => void undo()} data-testid="watchlists-delete-undo">
            {t("watchlists:containers.undoDelete", "Undo")}
          </Button>
        )
      })
    } catch (err) {
      if (!isCurrentAccount()) return
      console.error("Failed to delete Watchlist:", err)
      notification.error({
        message: t("watchlists:containers.deleteError", "Could not delete the Watchlist"),
        placement: "bottomRight",
        duration: 5
      })
    } finally {
      setDeleting(false)
    }
  }, [cacheWatchlist, invalidate, isCurrentAccount, notification, selectedWatchlist, setQueryData, t, updateVisibleCatalogPages])

  const createSetupSources = useCallback(async (
    watchlistId: number,
    sources: WatchlistSourceCreate[],
    recordCreated: RecordCreatedSource
  ): Promise<number[]> => {
    const scopedSources = sources.map((source) => ({
      ...source,
      watchlist_id: watchlistId
    }))

    if (scopedSources.length === 0) return []
    if (scopedSources.length === 1) {
      const created = await createWatchlistSource(scopedSources[0])
      recordCreated(0, created.id, getWizardSourceLink(created))
      return [created.id]
    }

    const response = await bulkCreateSources(scopedSources)
    const createdIds = response.items
      .filter((item) => item.status === "created" && typeof item.id === "number")
      .map((item) => item.id as number)

    response.items.forEach((item, index) => {
      if (item.status === "created" && typeof item.id === "number") {
        recordCreated(index, item.id, getWizardSourceLink(item))
      }
    })
    if (createdIds.length !== scopedSources.length) {
      const rejected = response.items.find((item) => item.status === "error")
      throw new Error(
        rejected?.error
          ? `${rejected.url} — ${rejected.error}`
          : t("watchlists:setupWizard.errors.sources", "Failed to create all Watchlist sources")
      )
    }

    return createdIds
  }, [t])

  const createSetupJob = useCallback(async (
    watchlistId: number,
    job: WatchlistJobCreate
  ) => {
    return createWatchlistJob({
      ...job,
      watchlist_id: watchlistId
    })
  }, [])

  const updateSetupSource = useCallback(async (
    sourceId: number,
    source: Parameters<typeof updateWatchlistSource>[1]
  ) => updateWatchlistSource(sourceId, source), [])

  const updateSetupJob = useCallback(async (
    jobId: number,
    job: WatchlistJobUpdate
  ) => updateWatchlistJob(jobId, job), [])

  const completeSetupWizard = useCallback((result: WatchlistSetupCompleteResult) => {
    if (!isCurrentAccount()) return
    cacheWatchlist(result.watchlist)
    void invalidate("sources", "jobs", "runs", "items", "outputs")
    setActiveTab(SETUP_DESTINATION_TAB[result.destination])
    setSetupWizardOpen(false)
    setSetupWizardConfig({})
    if (result.openOpmlImport && typeof window !== "undefined") {
      ;(window as { __tldwWatchlistsOpenOpmlImport?: boolean }).__tldwWatchlistsOpenOpmlImport = true
      window.setTimeout(() => {
        window.dispatchEvent(new Event("tldw-watchlists-open-opml-import"))
      }, 0)
    }
    if (!result.suppressCreatedNotification) {
      notification.success({
        message: result.job
          ? result.job.active && result.job.schedule_expr
            ? t("watchlists:setup.scheduledSuccess", "Briefing scheduled. Edit feeds, filters or delivery in Monitors.")
            : t("watchlists:setup.savedSuccess", "Monitor saved. Run or edit it in Monitors.")
          : t("watchlists:containers.created", "Watchlist created"),
        placement: "bottomRight",
        duration: 5
      })
    }
  }, [cacheWatchlist, invalidate, isCurrentAccount, notification, setActiveTab, t])

  const toggleShowAllViews = useCallback(() => {
    setShowAllViews((prev) => {
      const next = !prev
      writeShowAllViews(next)
      return next
    })
  }, [])

  const useProgressiveLayout = !showAllViews

  const navigateToTab = useCallback((key: string) => {
    setActiveTab(key as typeof activeTab)
  }, [setActiveTab])

  const navigateFromHelp = useCallback((key: string) => {
    closeHelpThen(() => {
      navigateToTab(key)
      restoreFocusToElement(document.getElementById(HELP_TRIGGER_ID))
    })
  }, [closeHelpThen, navigateToTab])

  const triggerRefresh = useCallback(() => {
    void invalidate()
  }, [invalidate])

  const exportSourcesFromPalette = useCallback(async () => {
    try {
      const opml = await exportOpml()
      downloadBlob(new Blob([opml], { type: "application/xml" }), `watchlists_sources_${Date.now()}.opml`)
      notification.success({
        message: t("watchlists:sources.exported", "OPML exported"),
        placement: "bottomRight",
        duration: 5
      })
    } catch (err) {
      console.error("Failed to export watchlist feeds from command palette:", err)
      notification.error({
        message: t("watchlists:sources.exportError", "Failed to export OPML"),
        placement: "bottomRight",
        duration: 5
      })
    }
  }, [notification, t])

  const exportRunsFromPalette = useCallback(async () => {
    try {
      const csv = await exportRunsCsv({ scope: "global", include_tallies: true })
      downloadBlob(new Blob([csv], { type: "text/csv;charset=utf-8" }), `watchlists_runs_${Date.now()}.csv`)
      notification.success({
        message: t("watchlists:runs.exported", "Activity CSV exported"),
        placement: "bottomRight",
        duration: 5
      })
    } catch (err) {
      console.error("Failed to export watchlist activity from command palette:", err)
      notification.error({
        message: t("watchlists:runs.exportError", "Failed to export activity CSV"),
        placement: "bottomRight",
        duration: 5
      })
    }
  }, [notification, t])

  const tabHelpLabels = {
    overview: t("watchlists:help.tabs.overview", "Overview guidance"),
    sources: t("watchlists:help.tabs.sources", "Feeds setup"),
    jobs: t("watchlists:help.tabs.jobs", "Monitor scheduling"),
    runs: t("watchlists:help.tabs.runs", "Activity guidance"),
    items: t("watchlists:help.tabs.items", "Updates review"),
    alerts: t("watchlists:help.tabs.alerts", "Alert guidance"),
    outputs: t("watchlists:help.tabs.outputs", "Reports guidance"),
    templates: t("watchlists:help.tabs.templates", "Template authoring"),
    settings: t("watchlists:help.tabs.settings", "Workspace settings")
  } as const

  const tabOrientation: Record<WatchlistsTabKey, TabOrientation> = {
    overview: {
      title: t("watchlists:orientation.overview.title", "Overview: watchlist health at a glance"),
      description: t(
        "watchlists:orientation.overview.description",
        "Review current health and attention signals, then start by adding or refining feeds."
      ),
      actions: [
        {
          key: "open-feeds",
          label: t("watchlists:orientation.actions.openFeeds", "Open Feeds"),
          target: "sources"
        },
        {
          key: "open-monitors",
          label: t("watchlists:orientation.actions.openMonitors", "Open Monitors"),
          target: "jobs"
        }
      ]
    },
    sources: {
      title: t("watchlists:orientation.sources.title", "Feeds: define what to collect"),
      description: t(
        "watchlists:orientation.sources.description",
        "Add or clean feed inputs here. Next, configure monitors to schedule collection."
      ),
      actions: [
        {
          key: "open-monitors",
          label: t("watchlists:orientation.actions.openMonitors", "Open Monitors"),
          target: "jobs"
        },
        {
          key: "open-activity",
          label: t("watchlists:orientation.actions.openActivity", "Open Activity"),
          target: "runs"
        }
      ]
    },
    jobs: {
      title: t("watchlists:orientation.jobs.title", "Monitors: control schedule and processing"),
      description: t(
        "watchlists:orientation.jobs.description",
        "Monitors run your feed pipeline. Next, check Activity to confirm runs are healthy."
      ),
      actions: [
        {
          key: "open-activity",
          label: t("watchlists:orientation.actions.openActivity", "Open Activity"),
          target: "runs"
        },
        {
          key: "open-articles",
          label: t("watchlists:orientation.actions.openArticles", "Open Updates"),
          target: "items"
        }
      ]
    },
    runs: {
      title: t("watchlists:orientation.runs.title", "Activity: run health and history"),
      description: t(
        "watchlists:orientation.runs.description",
        "Inspect failures and logs here. Next, open Reports to view generated briefings."
      ),
      actions: [
        {
          key: "open-reports",
          label: t("watchlists:orientation.actions.openReports", "Open Reports"),
          target: "outputs"
        },
        {
          key: "open-articles",
          label: t("watchlists:orientation.actions.openArticles", "Open Updates"),
          target: "items"
        }
      ]
    },
    items: {
      title: t("watchlists:orientation.items.title", "Updates: triage captured content"),
      description: t(
        "watchlists:orientation.items.description",
        "Review and prioritize captured updates. Next, tune monitor scope or open reports."
      ),
      actions: [
        {
          key: "open-monitors",
          label: t("watchlists:orientation.actions.openMonitors", "Open Monitors"),
          target: "jobs"
        },
        {
          key: "open-reports",
          label: t("watchlists:orientation.actions.openReports", "Open Reports"),
          target: "outputs"
        }
      ]
    },
    alerts: {
      title: t("watchlists:orientation.alerts.title", "Alerts: review matched content"),
      description: t(
        "watchlists:orientation.alerts.description",
        "Create content alert rules and triage item matches here. Run failures stay in Activity as health issues."
      ),
      actions: [
        {
          key: "open-articles",
          label: t("watchlists:orientation.actions.openArticles", "Open Updates"),
          target: "items"
        },
        {
          key: "open-activity",
          label: t("watchlists:orientation.actions.openActivity", "Open Activity"),
          target: "runs"
        }
      ]
    },
    outputs: {
      title: t("watchlists:orientation.outputs.title", "Reports: generated briefing outputs"),
      description: t(
        "watchlists:orientation.outputs.description",
        "Download, review, or regenerate briefings. Next, edit templates when format needs change."
      ),
      actions: [
        {
          key: "open-templates",
          label: t("watchlists:orientation.actions.openTemplates", "Open Templates"),
          target: "templates"
        },
        {
          key: "open-activity",
          label: t("watchlists:orientation.actions.openActivity", "Open Activity"),
          target: "runs"
        }
      ]
    },
    templates: {
      title: t("watchlists:orientation.templates.title", "Templates: define briefing format"),
      description: t(
        "watchlists:orientation.templates.description",
        "Template changes apply to future output generation. Next, run monitors or open reports."
      ),
      actions: [
        {
          key: "open-monitors",
          label: t("watchlists:orientation.actions.openMonitors", "Open Monitors"),
          target: "jobs"
        },
        {
          key: "open-reports",
          label: t("watchlists:orientation.actions.openReports", "Open Reports"),
          target: "outputs"
        }
      ]
    },
    settings: {
      title: t("watchlists:orientation.settings.title", "Settings: workspace-level watchlists defaults"),
      description: t(
        "watchlists:orientation.settings.description",
        "Adjust watchlists defaults and integration settings. Return to overview to validate health."
      ),
      actions: [
        {
          key: "open-overview",
          label: t("watchlists:orientation.actions.openOverview", "Open Overview"),
          target: "overview"
        },
        {
          key: "open-feeds",
          label: t("watchlists:orientation.actions.openFeeds", "Open Feeds"),
          target: "sources"
        }
      ]
    }
  }
  const activeTabOrientation = tabOrientation[activeTab as WatchlistsTabKey] || tabOrientation.overview

  const activeTabHelpHref = WATCHLISTS_TAB_HELP_DOCS[activeTab] || WATCHLISTS_MAIN_DOCS_URL
  const activeTabHelpLabel = tabHelpLabels[activeTab] || t("watchlists:help.docs", "Watchlists docs")

  useEffect(() => {
    if (typeof document === "undefined") return
    const handleVisibilityChange = () => {
      setDocumentVisible(document.visibilityState !== "hidden")
    }
    document.addEventListener("visibilitychange", handleVisibilityChange)
    return () => {
      document.removeEventListener("visibilitychange", handleVisibilityChange)
    }
  }, [])

  const startTour = useCallback(() => {
    setActiveTab("overview")
    startTutorial(TUTORIAL_ID)
  }, [setActiveTab, startTutorial])

  // Reset store on unmount — use ref to avoid re-firing if selector returns new reference
  const resetStoreRef = useRef(resetStore)
  resetStoreRef.current = resetStore
  useEffect(() => {
    return () => {
      resetStoreRef.current()
    }
  }, [])

  // Handle URL params for progressive disclosure features (works under HashRouter and BrowserRouter)
  useEffect(() => {
    const searchSource =
      routerSearch || (typeof window !== "undefined" ? window.location.search : "")
    if (!searchSource) return
    const params = new URLSearchParams(searchSource)

    // ?view=all → force show all views
    if (params.get("view") === "all") {
      setShowAllViews(true)
      writeShowAllViews(true)
    }

    // ?settings=open → open settings drawer (or inline tab on mobile)
    if (params.get("settings") === "open") {
      if (isConstrained) {
        setActiveTab("settings")
      } else {
        setSettingsDrawerOpen(true)
      }
    }
  }, [isConstrained, routerSearch, setActiveTab])

  const switcherWatchlists = useMemo(
    () =>
      selectedWatchlist && !watchlists.some(item => item.id === selectedWatchlist.id)
        ? [selectedWatchlist, ...watchlists]
        : watchlists,
    [selectedWatchlist, watchlists]
  )

  const selectWatchlist = useCallback((choice: WatchlistChoice, tab?: WatchlistTab) => {
    if (choice === "all") {
      setActiveTab("all")
      return
    }
    const next = switcherWatchlists.find(item => item.id === choice)
    if (!next) return
    setQueryData<WatchlistContainer>("container", { id: choice }, () => next)
    setSelectedWatchlistId(choice)
    if (tab) setActiveTab(tab)
    else if (activeTab === "all") setActiveTab("overview")
  }, [activeTab, setActiveTab, setQueryData, setSelectedWatchlistId, switcherWatchlists])

  const openBriefingSetupFromPalette = useCallback(() => {
    navigateToTab("overview")
    if (typeof window !== "undefined") {
      window.setTimeout(() => {
        window.dispatchEvent(new Event("tldw-watchlists-open-briefing-setup"))
      }, 0)
    }
  }, [navigateToTab])

  // Command palette commands — stabilize actions object to avoid re-creating on every render
  const commandPaletteActions = useMemo(() => ({
    setActiveTab: navigateToTab,
    openSourceForm: () => openSourceForm(),
    openJobForm: () => openJobForm(),
    openSettings: () => setSettingsDrawerOpen(true),
    refreshCurrentView: triggerRefresh,
    startTour,
    createWatchlist: () => openCreateWatchlistForm(),
    exportSources: exportSourcesFromPalette,
    exportRuns: exportRunsFromPalette,
    watchlists: switcherWatchlists,
    onSelectWatchlist: selectWatchlist,
    toggleShowAllViews,
    openBriefingSetup: selectedWatchlist ? openBriefingSetupFromPalette : undefined,
    openDiscoveryChat,
    openStarterLists
  }), [
    navigateToTab,
    openSourceForm,
    openJobForm,
    triggerRefresh,
    startTour,
    openCreateWatchlistForm,
    exportSourcesFromPalette,
    exportRunsFromPalette,
    switcherWatchlists,
    selectWatchlist,
    toggleShowAllViews,
    selectedWatchlist,
    openBriefingSetupFromPalette,
    openDiscoveryChat,
    openStarterLists
  ])
  const commandPaletteCommands = useWatchlistsCommands(commandPaletteActions)

  // Keyboard shortcuts — memoize actions to avoid event listener churn
  const keyboardShortcutActions = useMemo(() => ({
    onOpenCommandPalette: () => setCommandPaletteOpen(true),
    onSwitchTab: (index: number) => {
      if (selectedWatchlistId == null) return
      const targetTabs = showAllViews ? ALL_TAB_KEYS : PROGRESSIVE_PRIMARY_TABS
      if (index >= 0 && index < targetTabs.length) {
        navigateToTab(targetTabs[index])
      }
    },
    onNewEntity: () => {
      if (activeTab === "all" || selectedWatchlistId == null) {
        openCreateWatchlistForm()
        return
      }
      if (activeTab === "jobs") {
        openJobForm()
        return
      }
      navigateToTab("sources")
      openSourceForm()
    },
    onRefresh: triggerRefresh,
    onFocusSearch: () => {
      const searchInput = document.querySelector<HTMLInputElement>(
        '[data-watchlists-search-input], [data-testid*="search"] input, [data-testid="watchlists-tab-content-shell"] input[type="search"]'
      )
      if (searchInput) searchInput.focus()
    },
    onShowHelp: () => setShortcutsHelpOpen(true)
  }), [activeTab, navigateToTab, openCreateWatchlistForm, openJobForm, openSourceForm, selectedWatchlistId, showAllViews, triggerRefresh])
  useWatchlistsKeyboardShortcuts(
    keyboardShortcutActions,
    isOnline,
    showAllViews ? ALL_TAB_KEYS.length : PROGRESSIVE_PRIMARY_TABS.length
  )

  const openRunFromNotification = useCallback((runId: number, key: string) => {
    if (!isCurrentAccount()) return
    notification.destroy(key)
    navigateToTab("runs")
    openRunDetail(runId)
  }, [isCurrentAccount, notification, openRunDetail, navigateToTab])

  const openRunsTabFromNotification = useCallback((key: string) => {
    if (!isCurrentAccount()) return
    notification.destroy(key)
    navigateToTab("runs")
  }, [isCurrentAccount, notification, navigateToTab])

  useEffect(() => {
    const keys = runNotificationKeysRef.current
    return () => {
      for (const key of keys) notificationRef.current.destroy(key)
      keys.clear()
    }
  }, [])

  const runNotificationsPollPlan = React.useMemo(() => {
    const basePollMs = resolveRunNotificationsPollMs()
    return resolveRunNotificationsPollPlan({
      isOnline,
      activeTab,
      runsPollingActive,
      documentVisible,
      baseIntervalMs: basePollMs,
      minIntervalMs: RUN_NOTIFICATIONS_MIN_POLL_MS,
      defaultPageSize: RUN_NOTIFICATIONS_PAGE_SIZE,
      reducedPageSize: RUN_NOTIFICATIONS_REDUCED_PAGE_SIZE,
      backgroundIntervalMs: RUN_NOTIFICATIONS_BACKGROUND_POLL_MS,
      runsTabIntervalMs: RUN_NOTIFICATIONS_RUNS_TAB_POLL_MS
    })
  }, [activeTab, documentVisible, isOnline, runsPollingActive])

  const showRunNotification = useCallback((run: WatchlistRun, kind: "completed" | "partial" | "failed", hint?: string | null) => {
    const key = `watchlists-run-${run.id}-${run.status}`
    const onOpenRun = () => openRunFromNotification(run.id, key)
    const messageText = kind === "failed"
      ? t("watchlists:notifications.runFailedTitle", "Run failed")
      : kind === "partial"
        ? t("watchlists:notifications.runPartialTitle", "Run finished with problems")
        : t("watchlists:notifications.runCompletedTitle", "Run completed")
    const descriptionText = kind === "failed"
      ? t(
          "watchlists:notifications.runFailedDescription",
          "Run #{{id}} failed. {{hint}}",
          {
            id: run.id,
            hint: hint || getRunFailureHint(run.error_msg, t) || ""
          }
        )
      : kind === "partial"
        ? t("watchlists:notifications.runPartialDescription", "Run #{{id}}: {{hint}}", {
            id: run.id,
            hint: hint || run.error_msg || ""
          })
        : t("watchlists:notifications.runCompletedDescription", "Run #{{id}} completed successfully.", {
            id: run.id
          })

    const onRetryRun = async () => {
      if (!run.job_id || !isCurrentAccount()) return
      try {
        notification.destroy(key)
        await triggerWatchlistRun(run.job_id)
        if (!isCurrentAccount()) return
        void invalidate("runs", "overview")
        notification.success({
          message: t("watchlists:notifications.retryTriggered", "Retry started"),
          placement: "bottomRight",
          duration: 5
        })
      } catch {
        if (!isCurrentAccount()) return
        notification.error({
          message: t("watchlists:notifications.retryFailed", "Failed to retry run"),
          placement: "bottomRight",
          duration: 5
        })
      }
    }

    runNotificationKeysRef.current.add(key)
    notification[kind === "failed" ? "error" : kind === "partial" ? "warning" : "success"]({
      key,
      message: messageText,
      description: descriptionText,
      placement: "bottomRight",
      duration: kind === "failed" ? 0 : 8,
      onClick: onOpenRun,
      actions: (
        <div className="flex items-center gap-2">
          <Button
            size="small"
            type="link"
            onClick={(event) => {
              event.preventDefault()
              event.stopPropagation()
              onOpenRun()
            }}
          >
            {t("watchlists:notifications.viewRun", "View run")}
          </Button>
          {kind === "failed" && run.job_id && (
            <Button
              size="small"
              type="link"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                void onRetryRun()
              }}
            >
              {t("watchlists:errors.retry", "Retry")}
            </Button>
          )}
        </div>
      )
    })
  }, [invalidate, isCurrentAccount, notification, openRunFromNotification, t])

  const showGroupedRunNotification = useCallback(
    (group: { kind: "completed" | "partial" | "failed" | "stalled"; count: number; deepLinkRunId: number; hint: string | null }) => {
      const key = `watchlists-run-group-${group.kind}-${group.deepLinkRunId}-${group.count}`
      const onOpenPrimaryRun = () => openRunFromNotification(group.deepLinkRunId, key)
      const onOpenActivity = () => openRunsTabFromNotification(key)

      const mode: "success" | "warning" | "error" =
        group.kind === "failed"
          ? "error"
          : group.kind === "stalled" || group.kind === "partial"
            ? "warning"
            : "success"
      const messageText =
        group.kind === "failed"
          ? t("watchlists:notifications.runFailedGroupedTitle", "Multiple runs failed")
          : group.kind === "stalled"
            ? t("watchlists:notifications.runStalledTitle", "Run appears stalled")
            : group.kind === "partial"
              ? t("watchlists:notifications.runPartialGroupedTitle", "Runs finished with problems")
            : t("watchlists:notifications.runCompletedGroupedTitle", "Runs completed")
      const descriptionText =
        group.kind === "failed"
          ? t("watchlists:notifications.runFailedGroupedDescription", "{{count}} runs failed. {{hint}}", {
              count: group.count,
              hint: group.hint || t(
                "watchlists:notifications.failureHints.unknownEmpty",
                "Open run details to inspect logs and retry."
              )
            })
          : group.kind === "stalled"
            ? t("watchlists:notifications.runStalledDescription", "{{count}} runs appear stalled. {{hint}}", {
                count: group.count,
                hint: group.hint || t(
                  "watchlists:notifications.stalledHint",
                  "Open Activity to inspect logs, then cancel or retry."
                )
              })
            : group.kind === "partial"
              ? t("watchlists:notifications.runPartialGroupedDescription", "{{count}} runs had feeds with problems.", {
                  count: group.count
                })
            : t("watchlists:notifications.runCompletedGroupedDescription", "{{count}} runs completed successfully.", {
                count: group.count
              })

      runNotificationKeysRef.current.add(key)
      notification[mode]({
        key,
        message: messageText,
        description: descriptionText,
        placement: "bottomRight",
        duration: mode === "success" ? 8 : 0,
        onClick: onOpenPrimaryRun,
        actions: (
          <div className="flex items-center gap-2">
            <Button
              size="small"
              type="link"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                onOpenPrimaryRun()
              }}
            >
              {t("watchlists:notifications.viewRun", "View run")}
            </Button>
            <Button
              size="small"
              type="link"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                onOpenActivity()
              }}
            >
              {t("watchlists:notifications.openActivity", "Open Activity")}
            </Button>
          </div>
        )
      })
    },
    [notification, openRunFromNotification, openRunsTabFromNotification, t]
  )

  const notificationRunParams = {
    watchlist_id: selectedWatchlistId ?? undefined,
    page: 1,
    size: runNotificationsPollPlan.pageSize
  }
  const notificationsEnabled = runNotificationsPollPlan.enabled && selectedWatchlist != null
  const { data: notificationRuns, dataUpdatedAt: notificationRunsUpdatedAt } = useWatchlistsQuery(
    "runs", notificationRunParams, ({ signal }) => fetchWatchlistRuns(notificationRunParams, signal), {
      enabled: notificationsEnabled,
      refetchInterval: notificationsEnabled ? runNotificationsPollPlan.intervalMs : false,
      refetchIntervalInBackground: false
    }
  )

  useEffect(() => {
    runStatusRef.current.clear()
    notifiedRunStatesRef.current.clear()
    initializedRunPollingRef.current = false
    lastNotificationReadRef.current = 0
    sessionStartedAtMsRef.current = Date.now()
  }, [selectedWatchlistId])

  useEffect(() => {
    if (!notificationsEnabled || !notificationRuns || notificationRunsUpdatedAt === lastNotificationReadRef.current) return
    lastNotificationReadRef.current = notificationRunsUpdatedAt
    const response = notificationRuns
    const nextRuns = Array.isArray(response.items) ? response.items : []
    const firstSuccessfulRun = nextRuns.find((run) =>
      SUCCESSFUL_RUN_STATUSES.has(String(run.status || "").toLowerCase())
    )
    if (firstSuccessfulRun) {
      void trackWatchlistsOnboardingTelemetry({
        type: "first_run_succeeded",
        runId: firstSuccessfulRun.id
      })
    }
    const previousStatusMap = runStatusRef.current
    const nextStatusMap = new Map<number, string>()
    const initialized = initializedRunPollingRef.current
    const nowMs = Date.now()
    const runById = new Map<number, WatchlistRun>()
    const candidateEvents: Array<{
      eventKey: string
      kind: "completed" | "partial" | "failed" | "stalled"
      runId: number
      hint?: string | null
    }> = []

    nextRuns.forEach((run) => {
      runById.set(run.id, run)
      nextStatusMap.set(run.id, String(run.status || ""))
      const previousStatus = previousStatusMap.get(run.id)

      const transition = resolveRunTransitionNotification(previousStatus, run, t)
      if (initialized && transition) {
        candidateEvents.push({
          eventKey: buildRunStateNotificationKey(run.id, run.status),
          kind: transition.kind,
          runId: run.id,
          hint: transition.hint || null
        })
      }

      if (
        initialized &&
        !previousStatus &&
        shouldNotifyNewTerminalRun(run, sessionStartedAtMsRef.current)
      ) {
        const status = String(run.status || "").toLowerCase()
        const kind = status === "failed" || status === "partial" ? status : "completed"
        const hint = kind === "failed"
          ? getRunFailureHint(run.error_msg, t)
          : kind === "partial"
            ? run.error_msg || null
            : null
        candidateEvents.push({
          eventKey: buildRunStateNotificationKey(run.id, run.status),
          kind,
          runId: run.id,
          hint
        })
      }

      if (initialized) {
        const stalled = resolveStalledRunNotification(
          run,
          nowMs,
          RUN_STALLED_THRESHOLD_MS,
          t
        )
        if (stalled) {
          candidateEvents.push(stalled)
        }
      }
    })

    const freshEvents = dedupeRunNotificationEvents(
      candidateEvents,
      notifiedRunStatesRef.current
    )
    const groupedEvents = groupRunNotificationEvents(freshEvents).filter((group) =>
      runNotificationsPollPlan.suppressCompleted ? group.kind !== "completed" : true
    )

    groupedEvents.forEach((group) => {
      if (group.count === 1 && group.kind !== "stalled") {
        const run = runById.get(group.deepLinkRunId)
        if (!run) return
        const event = freshEvents.find((entry) => entry.eventKey === group.eventKeys[0])
        showRunNotification(run, group.kind, event?.hint || group.hint)
        return
      }
      showGroupedRunNotification(group)
    })

    runStatusRef.current = nextStatusMap
    initializedRunPollingRef.current = true
  }, [
    notificationRuns,
    notificationRunsUpdatedAt,
    notificationsEnabled,
    runNotificationsPollPlan.suppressCompleted,
    showGroupedRunNotification,
    showRunNotification,
    t
  ])

  const overviewBadges = overviewHealth?.tabBadges || {
    sources: 0,
    runs: 0,
    outputs: 0
  }
  const unreadUpdatesCount = overviewData?.items?.unread ?? 0
  const unreadAlertsCount = overviewData?.alerts?.unread ?? 0
  const setupHealthAttentionCount = overviewBadges.sources + overviewBadges.runs
  const workspaceAttentionTotal = overviewHealth?.attention?.total ?? 0

  const tabAttentionBadge = (
    count: number,
    tone: "danger" | "warning" | "neutral" = "danger"
  ): React.ReactNode => {
    if (count <= 0) return null
    const toneClass =
      tone === "danger"
        ? "bg-danger text-primary-foreground"
        : tone === "warning"
          ? "bg-warn text-primary-foreground"
          : "bg-surface2 text-text-muted"
    const ariaLabel =
      tone === "neutral"
        ? t("watchlists:containers.unread", "{{count}} unread", { count })
        : t("watchlists:tabs.attentionBadgeAria", "{{count}} attention items", { count })
    return (
      <span
        className={`inline-flex min-w-5 items-center justify-center rounded-full px-1.5 text-xs font-semibold leading-4 ${toneClass}`}
        aria-label={ariaLabel}
      >
        {count > 99 ? "99+" : count}
      </span>
    )
  }

  const renderWatchlistsTab = useCallback((tab: WatchlistsTabKey): React.ReactNode => {
    switch (tab) {
      case "overview":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <OverviewTab />
          </Suspense>
        )
      case "sources":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <SourcesTab />
          </Suspense>
        )
      case "jobs":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <JobsTab />
          </Suspense>
        )
      case "runs":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <RunsTab />
          </Suspense>
        )
      case "items":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <ItemsTab />
          </Suspense>
        )
      case "alerts":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <AlertsTab onDirtyChange={setDirtyAlert} />
          </Suspense>
        )
      case "outputs":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <OutputsTab />
          </Suspense>
        )
      case "templates":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <TemplatesTab />
          </Suspense>
        )
      case "settings":
        return (
          <Suspense fallback={TAB_PANEL_FALLBACK}>
            <SettingsTab />
          </Suspense>
        )
      default:
        return null
    }
  }, [])

  // One tab per view (used in "Flat tab bar" mode)
  const allTabItems: TabsProps["items"] = [
    {
      key: "overview",
      label: (
        <span className="flex items-center gap-2">
          <LayoutDashboard className="h-4 w-4" aria-hidden />
          {t("watchlists:tabs.overview", "Briefing")}
        </span>
      ),
      children: renderWatchlistsTab("overview")
    },
    {
      key: "sources",
      label: (
        <Tooltip title={t("watchlists:tabs.sourcesTooltip", "RSS feeds, websites, or forums you want to monitor")}>
          <span className="flex items-center gap-2" data-tour="watchlists-add-feeds">
            <Rss className="h-4 w-4" aria-hidden />
            {t("watchlists:tabs.sources", "Feeds")}
            {tabAttentionBadge(overviewBadges.sources, "warning")}
          </span>
        </Tooltip>
      ),
      children: renderWatchlistsTab("sources")
    },
    {
      key: "jobs",
      label: (
        <Tooltip title={t("watchlists:tabs.jobsTooltip", "Scheduled tasks that check your feeds for new content")}>
          <span className="flex items-center gap-2">
            <CalendarClock className="h-4 w-4" aria-hidden />
            {t("watchlists:tabs.jobs", "Monitors")}
          </span>
        </Tooltip>
      ),
      children: renderWatchlistsTab("jobs")
    },
    {
      key: "runs",
      label: (
        <Tooltip title={t("watchlists:tabs.runsTooltip", "Individual execution records of your monitors")}>
          <span className="flex items-center gap-2">
            <Play className="h-4 w-4" aria-hidden />
            {t("watchlists:tabs.runs", "Activity")}
            {tabAttentionBadge(overviewBadges.runs, "danger")}
          </span>
        </Tooltip>
      ),
      children: renderWatchlistsTab("runs")
    },
    {
      key: "items",
      label: (
        <Tooltip title={t("watchlists:tabs.itemsTooltip", "Updates collected from your feeds")}>
          <span className="flex items-center gap-2" data-tour="watchlists-review-updates">
            <Newspaper className="h-4 w-4" aria-hidden />
            {t("watchlists:tabs.items", "Updates")}
            {unreadUpdatesCount > 0 ? tabAttentionBadge(unreadUpdatesCount, "neutral") : null}
          </span>
        </Tooltip>
      ),
      children: renderWatchlistsTab("items")
    },
    {
      key: "alerts",
      label: (
        <Tooltip title={t("watchlists:tabs.alertsTooltip", "Content matches from your Watchlist alert rules")}>
          <span className="flex items-center gap-2">
            <BellRing className="h-4 w-4" aria-hidden />
            {t("watchlists:tabs.alerts", "Alerts")}
            {tabAttentionBadge(unreadAlertsCount, "warning")}
          </span>
        </Tooltip>
      ),
      children: renderWatchlistsTab("alerts")
    },
    {
      key: "outputs",
      label: (
        <span className="flex items-center gap-2" data-tour="watchlists-view-reports">
          <FileOutput className="h-4 w-4" aria-hidden />
          {t("watchlists:tabs.outputs", "Reports")}
          {tabAttentionBadge(overviewBadges.outputs, "warning")}
        </span>
      ),
      children: renderWatchlistsTab("outputs")
    },
    {
      key: "templates",
      label: (
        <span className="flex items-center gap-2">
          <FileText className="h-4 w-4" aria-hidden />
          {t("watchlists:tabs.templates", "Templates")}
        </span>
      ),
      children: renderWatchlistsTab("templates")
    },
    {
      key: "settings",
      label: (
        <span className="flex items-center gap-2">
          <Settings className="h-4 w-4" aria-hidden />
          {t("watchlists:tabs.settings", "Settings")}
        </span>
      ),
      children: renderWatchlistsTab("settings")
    }
  ]

  const renderSubViews = (
    label: string,
    views: Array<{ key: WatchlistsTabKey; label: string; badge?: React.ReactNode }>
  ): React.ReactNode => (
    <>
      <WatchlistSubViews label={label} active={activeTab} views={views} onSelect={navigateToTab} />
      {renderWatchlistsTab(views.some((view) => view.key === activeTab) ? (activeTab as WatchlistsTabKey) : views[0].key)}
    </>
  )

  // Five cadence-aligned primary tabs (ADR-141); related views sit behind a sub-view switcher
  const progressiveTabItems: TabsProps["items"] = [
    {
      key: "overview",
      label: (
        <span className="flex items-center gap-2">
          <LayoutDashboard className="h-4 w-4" aria-hidden />
          {t("watchlists:tabs.overview", "Briefing")}
        </span>
      ),
      children: renderWatchlistsTab("overview")
    },
    {
      key: "items",
      label: (
        <Tooltip title={t("watchlists:tabs.itemsTooltip", "Updates collected from your feeds")}>
          <span className="flex items-center gap-2" data-tour="watchlists-review-updates">
            <Newspaper className="h-4 w-4" aria-hidden />
            {t("watchlists:tabs.items", "Updates")}
            {unreadUpdatesCount > 0 ? tabAttentionBadge(unreadUpdatesCount, "neutral") : null}
          </span>
        </Tooltip>
      ),
      children: renderWatchlistsTab("items")
    },
    {
      key: "alerts",
      label: (
        <Tooltip title={t("watchlists:tabs.alertsTooltip", "Content matches from your Watchlist alert rules")}>
          <span className="flex items-center gap-2">
            <BellRing className="h-4 w-4" aria-hidden />
            {t("watchlists:tabs.alerts", "Alerts")}
            {tabAttentionBadge(unreadAlertsCount, "warning")}
          </span>
        </Tooltip>
      ),
      children: renderWatchlistsTab("alerts")
    },
    {
      key: "outputs",
      label: (
        <Tooltip title={t("watchlists:tabs.outputsTooltip", "Generated reports and summaries from your feeds")}>
          <span className="flex items-center gap-2" data-tour="watchlists-view-reports">
            <FileOutput className="h-4 w-4" aria-hidden />
            {t("watchlists:tabs.outputs", "Reports")}
            {tabAttentionBadge(overviewBadges.outputs, "warning")}
          </span>
        </Tooltip>
      ),
      children: renderSubViews(t("watchlists:subViews.reports", "Reports and templates"), [
        { key: "outputs", label: t("watchlists:tabs.outputs", "Reports"), badge: tabAttentionBadge(overviewBadges.outputs, "warning") },
        { key: "templates", label: t("watchlists:tabs.templates", "Templates") }
      ])
    },
    {
      key: "sources",
      label: (
        <Tooltip title={t("watchlists:tabs.sourcesTooltip", "Feeds, monitors, and run activity for this Watchlist")}>
          <span className="flex items-center gap-2" data-tour="watchlists-add-feeds">
            <Wrench className="h-4 w-4" aria-hidden />
            {t("watchlists:subViews.collect", "Setup & Health")}
            {tabAttentionBadge(
              setupHealthAttentionCount,
              overviewBadges.runs > 0 ? "danger" : "warning"
            )}
          </span>
        </Tooltip>
      ),
      children: renderSubViews(t("watchlists:subViews.collect", "Setup & Health"), [
        { key: "sources", label: t("watchlists:tabs.sources", "Feeds"), badge: tabAttentionBadge(overviewBadges.sources, "warning") },
        { key: "jobs", label: t("watchlists:tabs.jobs", "Monitors"), badge: tabAttentionBadge(overviewHealth?.attention?.jobs ?? 0, "warning") },
        { key: "runs", label: t("watchlists:tabs.runs", "Activity"), badge: tabAttentionBadge(overviewBadges.runs, "danger") }
      ])
    }
  ]

  // Resolve which tab set to render based on mode
  const useGroupedTabs = useProgressiveLayout && !(isConstrained && activeTab === "settings")
  const renderedTabItems: TabsProps["items"] = useGroupedTabs
    ? progressiveTabItems
    : allTabItems

  // Resolve active tab for the tab bar (in progressive mode, secondary tabs map to their parent)
  const resolvedActiveTab = useGroupedTabs && SECONDARY_IN_PRIMARY[activeTab]
    ? SECONDARY_IN_PRIMARY[activeTab]
    : activeTab

  useEffect(() => {
    if (activeTab !== "settings") {
      lastNonSettingsTabRef.current = activeTab
      return
    }
    setSettingsDrawerOpen(useProgressiveLayout && !isConstrained)
  }, [activeTab, isConstrained, useProgressiveLayout])

  const closeSettingsDrawer = useCallback(() => {
    setSettingsDrawerOpen(false)
    if (!isConstrained && activeTab === "settings") {
      setActiveTab(lastNonSettingsTabRef.current || "overview")
    }
  }, [activeTab, isConstrained, setActiveTab])

  const constrainedNavigationGroups = useMemo<WatchlistsMobileNavigationGroup[]>(
    () => [
      {
        key: "overview",
        label: t("watchlists:mobileNav.overviewGroup", "Briefing"),
        items: [
          {
            key: "overview",
            label: t("watchlists:tabs.overview", "Briefing"),
            description: t("watchlists:mobileNav.overviewDescription", "Intent, health, and next actions")
          }
        ]
      },
      {
        key: "review",
        label: t("watchlists:mobileNav.reviewGroup", "Updates & Alerts"),
        items: [
          {
            key: "items",
            label: t("watchlists:tabs.items", "Updates"),
            description: t("watchlists:mobileNav.itemsDescription", "Triage, saved views, and report queue"),
            count: unreadUpdatesCount > 0 ? unreadUpdatesCount : undefined,
            badgeVariant: "secondary"
          },
          {
            key: "alerts",
            label: t("watchlists:tabs.alerts", "Alerts"),
            description: t("watchlists:mobileNav.alertsDescription", "Content matches and alert rules"),
            count: unreadAlertsCount > 0 ? unreadAlertsCount : undefined,
            badgeVariant: "warning"
          }
        ]
      },
      {
        key: "reports",
        label: t("watchlists:mobileNav.reportsGroup", "Reports"),
        items: [
          {
            key: "outputs",
            label: t("watchlists:tabs.outputs", "Reports"),
            description: t("watchlists:mobileNav.outputsDescription", "Generated reports, evidence, and downloads"),
            count: overviewBadges.outputs,
            badgeVariant: "warning"
          },
          {
            key: "templates",
            label: t("watchlists:tabs.templates", "Templates"),
            description: t("watchlists:mobileNav.templatesDescription", "Report template authoring and preview")
          }
        ]
      },
      {
        key: "collect",
        label: t("watchlists:mobileNav.collectGroup", "Setup & Health"),
        items: [
          {
            key: "sources",
            label: t("watchlists:tabs.sources", "Feeds"),
            description: t("watchlists:mobileNav.sourcesDescription", "Feeds, groups, tags, and imports"),
            count: overviewBadges.sources,
            badgeVariant: "warning"
          },
          {
            key: "jobs",
            label: t("watchlists:tabs.jobs", "Monitors"),
            description: t("watchlists:mobileNav.jobsDescription", "Schedules, scope, filters, and run now"),
            count: overviewHealth?.attention?.jobs,
            badgeVariant: "warning"
          },
          {
            key: "runs",
            label: t("watchlists:tabs.runs", "Activity"),
            description: t("watchlists:mobileNav.runsDescription", "Run history, health, and details"),
            count: overviewBadges.runs,
            badgeVariant: "danger"
          }
        ]
      },
      {
        key: "settings",
        label: t("watchlists:mobileNav.settingsGroup", "Settings"),
        items: [
          {
            key: "settings",
            label: t("watchlists:tabs.settings", "Settings"),
            description: t("watchlists:mobileNav.settingsDescription", "Lifecycle, defaults, and subscriptions")
          }
        ]
      }
    ],
    [
      overviewBadges.outputs,
      overviewBadges.runs,
      overviewBadges.sources,
      overviewHealth?.attention?.jobs,
      t,
      unreadAlertsCount,
      unreadUpdatesCount
    ]
  )
  const activeStarterWatchlist =
    !showingAll && selectedWatchlist
      ? { id: selectedWatchlist.id, name: selectedWatchlist.name }
      : null
  const watchlistViewsAvailable = Boolean(selectedWatchlist && selectedWatchlistId != null) && !showingAll
  const renderWatchlistContainerShell = (): React.ReactNode => {
    if (catalog.first.isLoading || (selectionPending && !selectionError)) {
      return (
        <DesignSystemAlert
          variant="info"
          className="mb-4"
          data-testid="watchlists-container-loading"
          title={t("watchlists:containers.loading", "Loading Watchlists")}
        >
          {t(
            "watchlists:containers.loadingDescription",
            "Preparing your monitoring workspaces."
          )}
        </DesignSystemAlert>
      )
    }

    if ((catalog.first.isError && !firstPage) || selectionError) {
      return (
        <DesignSystemAlert
          variant="error"
          className="mb-4"
          data-testid="watchlists-container-error"
          title={t("watchlists:containers.errorTitle", "Watchlists unavailable")}
          action={{
            label: t("watchlists:errors.retry", "Retry"),
            onClick: () => void (selectionError ? target : catalog.first).refetch()
          }}
        >
          {t("watchlists:containers.fetchError", "Failed to load Watchlists")}
        </DesignSystemAlert>
      )
    }

    if (!selectedWatchlist) {
      const intentCards: Array<{
        key: string
        title: string
        description: string
        icon: React.ReactNode
        onClick: () => void
      }> = [
        {
          key: "packs",
          title: t("watchlists:starterLists.toolbarButton", "Starter Packs"),
          description: t(
            "watchlists:starterLists.emptyCardDescription",
            "Start immediately with curated feed packs for AI, Cybersecurity, Science, and News."
          ),
          icon: <Compass className="h-5 w-5 text-primary" aria-hidden />,
          onClick: () => openStarterLists()
        },
        {
          key: "news",
          title: "Daily News Digest",
          description: "Track developing news with a scheduled written briefing and optional spoken audio.",
          icon: <Newspaper className="h-5 w-5 text-primary" aria-hidden />,
          onClick: () => openCreateWatchlistForm({ preset: "news", includeAudio: false })
        },
        {
          key: "cti",
          title: "CTI / Advisory Watch",
          description: "Monitor advisories, CVEs, and threat feeds with briefings and content alert rules.",
          icon: <ShieldAlert className="h-5 w-5 text-warn" aria-hidden />,
          onClick: () => openCreateWatchlistForm({ preset: "cti_osint", includeAudio: false })
        },
        {
          key: "research",
          title: "Research & Release Tracker",
          description: "Follow releases, papers, or blogs and turn new updates into a clean written digest.",
          icon: <BookOpen className="h-5 w-5 text-success" aria-hidden />,
          onClick: () => openCreateWatchlistForm({ preset: "general", includeAudio: false })
        },
        {
          key: "opml",
          title: "Import OPML",
          description: "Create a Watchlist and jump straight into importing your existing RSS feed subscriptions.",
          icon: <Upload className="h-5 w-5 text-text-muted" aria-hidden />,
          onClick: () => openCreateWatchlistForm({ preset: "general", importOpml: true })
        }
      ]
      return (
        <div
          className="mb-4 space-y-5 rounded-xl border border-border bg-surface p-6"
          data-testid="watchlists-container-empty"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="max-w-2xl">
              <h2 className="m-0 text-lg font-semibold text-text">
                {t("watchlists:containers.emptyTitle", "Create a Watchlist")}
              </h2>
              <p className="mt-1 mb-0 text-sm text-text-muted">
                {t(
                  "watchlists:containers.emptyDescription",
                  "Pick a starting point below to organize feeds, scheduled monitors, alerts, and briefings."
                )}
              </p>
            </div>
            <Button
              type="primary"
              className="min-h-11"
              icon={<Plus className="h-4 w-4" aria-hidden />}
              data-testid="watchlists-create-container"
              onClick={() => openCreateWatchlistForm()}
            >
              {t("watchlists:containers.create", "Create Watchlist")}
            </Button>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5" data-testid="watchlists-starter-intents">
            {intentCards.map((card) => (
              <button
                key={card.key}
                type="button"
                data-testid={`watchlists-starter-intent-${card.key}`}
                onClick={card.onClick}
                className="flex min-h-28 cursor-pointer flex-col items-start gap-2 rounded-lg border border-border bg-bg/50 p-4 text-start transition-colors hover:border-primary/50 hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
              >
                <span>{card.icon}</span>
                <span className="text-sm font-semibold text-text">{card.title}</span>
                <span className="text-xs leading-relaxed text-text-muted">{card.description}</span>
              </button>
            ))}
          </div>
        </div>
      )
    }

    const summary = selectedWatchlist.objective || selectedWatchlist.description
    if (showingAll || (!summary && !(catalog.pagination.page > 1 && catalog.query.isError))) {
      return null
    }

    return (
      <div className="mb-2 space-y-1.5">
        {catalog.pagination.page > 1 && catalog.query.isError && (
          <DesignSystemAlert variant="error" title={t("watchlists:containers.fetchError", "Failed to load Watchlists")}
            action={{ label: t("watchlists:errors.retry", "Retry"), onClick: () => void catalog.query.refetch() }} />
        )}
        {!showingAll && summary && (
          <p className="m-0 min-w-0 max-w-4xl text-sm text-text-muted">{summary}</p>
        )}
      </div>
    )
  }

  const healthPopoverContent = (
    <div className="w-72 space-y-3 text-sm" data-testid="watchlists-health-popover">
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold text-text">
          {workspaceAttentionTotal > 0
            ? t("watchlists:overview.health.degradedTitle", "System requires attention")
            : t("watchlists:overview.health.healthyTitle", "All healthy")}
        </span>
        <Button
          type="text"
          size="small"
          icon={<RefreshCw className="h-3.5 w-3.5" aria-hidden />}
          aria-label={t("watchlists:accessibilityHardening.health.refresh", "Refresh Watchlists health")}
          onClick={() => void invalidate("overview")}
        />
      </div>
      {overviewData?.sources && overviewData?.jobs && overviewData?.runs && overviewData?.outputs ? (
        <div className="grid grid-cols-2 gap-2 text-xs">
          <button
            type="button"
            className="rounded-md border border-border bg-surface p-2 text-start hover:bg-surface2"
            onClick={() => {
              setHealthPopoverOpen(false)
              navigateToTab("sources")
            }}
          >
            <div className="text-text-muted">{t("watchlists:tabs.sources", "Feeds")}</div>
            <div className="font-semibold text-text">
              {overviewData.sources.total}
              {overviewData.sources.degraded > 0 ? ` (${overviewData.sources.degraded})` : ""}
            </div>
          </button>
          <button
            type="button"
            className="rounded-md border border-border bg-surface p-2 text-start hover:bg-surface2"
            onClick={() => {
              setHealthPopoverOpen(false)
              navigateToTab("jobs")
            }}
          >
            <div className="text-text-muted">{t("watchlists:tabs.jobs", "Monitors")}</div>
            <div className="font-semibold text-text">
              {overviewData.jobs.active}/{overviewData.jobs.total}
            </div>
          </button>
          <button
            type="button"
            className="rounded-md border border-border bg-surface p-2 text-start hover:bg-surface2"
            onClick={() => {
              setHealthPopoverOpen(false)
              navigateToTab("runs")
            }}
          >
            <div className="text-text-muted">{t("watchlists:tabs.runs", "Activity")}</div>
            <div className={overviewBadges.runs > 0 ? "font-semibold text-danger" : "font-semibold text-text"}>
              {overviewData.runs.failed > 0
                ? t("watchlists:healthBar.runsFailed", "{{count}} failed", { count: overviewData.runs.failed })
                : overviewBadges.runs > 0
                  ? `${overviewBadges.runs}`
                  : t("watchlists:healthBar.runsOk", "OK")}
            </div>
          </button>
          <button
            type="button"
            className="rounded-md border border-border bg-surface p-2 text-start hover:bg-surface2"
            onClick={() => {
              setHealthPopoverOpen(false)
              navigateToTab("outputs")
            }}
          >
            <div className="text-text-muted">{t("watchlists:tabs.outputs", "Reports")}</div>
            <div className="font-semibold text-text">{overviewData.outputs.total}</div>
          </button>
        </div>
      ) : (
        <p className="m-0 text-xs text-text-muted">
          {t("watchlists:healthBar.noData", "No watchlist data yet")}
        </p>
      )}
      <div className="flex flex-wrap gap-2 border-t border-border pt-2">
        <Button
          size="small"
          onClick={() => {
            setHealthPopoverOpen(false)
            navigateToTab(overviewBadges.runs > 0 ? "runs" : "sources")
          }}
          data-testid="watchlists-health-open-setup"
        >
          {t("watchlists:subViews.collect", "Setup & Health")}
        </Button>
        <Button
          size="small"
          type="link"
          onClick={() => {
            setHealthPopoverOpen(false)
            navigateToTab("overview")
          }}
        >
          {t("watchlists:tabs.overview", "Briefing")}
        </Button>
      </div>
    </div>
  )

  const moreActionsMenuContent = (
    <div className="flex w-64 flex-col gap-1 text-sm" data-testid="watchlists-more-menu">
      {selectedWatchlist && !showingAll && (
        <Button
          type="text"
          block
          className="min-h-11 justify-start"
          icon={<Pencil className="h-4 w-4" aria-hidden />}
          data-testid="watchlists-edit-container"
          onClick={openEditWatchlistForm}
        >
          {t("watchlists:containers.editTitle", "Edit Watchlist")}
        </Button>
      )}
      <div className="flex items-center justify-between gap-3 rounded-md px-3 py-2">
        <div className="min-w-0">
          <div id="watchlists-show-all-views-label" className="font-medium text-text">
            {t("watchlists:healthBar.showAllViews", "Flat tab bar")}
          </div>
          <div id="watchlists-show-all-views-description" className="text-xs text-text-muted">
            {t("watchlists:healthBar.showAllViewsTooltip", "Show all 9 views as separate tabs")}
          </div>
        </div>
        <Switch
          checked={showAllViews}
          onChange={() => {
            setMoreActionsOpen(false)
            toggleShowAllViews()
          }}
          aria-labelledby="watchlists-show-all-views-label"
          aria-describedby="watchlists-show-all-views-description"
          data-testid="watchlists-show-all-views-toggle"
        />
      </div>
      <Button
        type="text"
        block
        className="min-h-11 justify-start"
        icon={<Command className="h-4 w-4" aria-hidden />}
        data-testid="watchlists-open-command-palette"
        onClick={() => {
          setMoreActionsOpen(false)
          setCommandPaletteOpen(true)
        }}
      >
        <span className="flex flex-1 items-center justify-between gap-2">
          <span>{t("watchlists:commandPalette.open", "Command palette")}</span>
          <kbd className="rounded border border-border bg-surface px-1.5 py-0.5 font-mono text-xs text-text-muted">.</kbd>
        </span>
      </Button>
      {selectedWatchlist && (
        <Button
          type="text"
          block
          className="min-h-11 justify-start"
          icon={<Settings className="h-4 w-4" aria-hidden />}
          aria-label={t("watchlists:accessibilityHardening.health.settings", "Open Watchlists settings")}
          data-testid="watchlists-open-settings"
          onClick={() => {
            setMoreActionsOpen(false)
            if (isConstrained) {
              navigateToTab("settings")
            } else {
              setSettingsDrawerOpen(true)
            }
          }}
        >
          {t("watchlists:tabs.settings", "Settings")}
        </Button>
      )}
      <Button
        type="text"
        block
        className="min-h-11 justify-start"
        icon={<Play className="h-4 w-4" aria-hidden />}
        data-testid="watchlists-start-guide"
        onClick={() => {
          setMoreActionsOpen(false)
          startTour()
        }}
      >
        {t("watchlists:guide.start", "Start guided tour")}
      </Button>
    </div>
  )

  return (
    // Even a 0.01ms inset transition makes the popup measure its offscreen staging position.
    <ConfigProvider select={{ classNames: { popup: { root: "motion-reduce:transition-none" } } }}>
    <WorkspaceConnectionGate
      featureName={t("watchlists:title", "Watchlists")}
      setupDescription={t(
        "watchlists:setupRequired",
        "Watchlists depends on your connected tldw server to monitor feeds, run scheduled monitors, and save reports."
      )}
      maxWidthClassName="max-w-[1920px]"
    >
      <PageShell className="watchlists-root min-w-0 w-full max-w-full overflow-x-hidden py-5" maxWidthClassName="max-w-[1920px]">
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
                hasOtherPages={catalog.pagination.pages > 1}
                value={showingAll ? "all" : selectedWatchlistId}
                onSelect={selectWatchlist}
                onOpen={() => void catalog.query.refetch()}
              />
              <WatchlistsCatalogPagination label={t("watchlists:catalog.workspacePages", "Watchlist pages")} {...catalog.pagination} />
              {!showingAll && selectedWatchlist.domain !== "general" && (
                <Badge variant="secondary" size="sm">
                  {WATCHLIST_DOMAIN_LABELS[selectedWatchlist.domain] || selectedWatchlist.domain}
                </Badge>
              )}
              {!showingAll && selectedWatchlist.priority !== "medium" && (
                <Badge variant={selectedWatchlist.priority === "critical" || selectedWatchlist.priority === "high" ? "warning" : "secondary"} size="sm">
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
              onOpenChange={setHealthPopoverOpen}
              content={healthPopoverContent}
            >
              <button
                type="button"
                data-testid="watchlists-health-pill"
                aria-expanded={healthPopoverOpen}
                aria-label={t("watchlists:accessibilityHardening.health.show", "Show Watchlists health details")}
                className="inline-flex min-h-9 cursor-pointer items-center gap-1.5 rounded-full border border-border bg-surface px-3 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
              >
                {workspaceAttentionTotal > 0 ? (
                  <>
                    <AlertTriangle
                      className={`h-3.5 w-3.5 ${overviewBadges.runs > 0 ? "text-danger" : "text-warn"}`}
                      aria-hidden
                    />
                    <Badge variant={overviewBadges.runs > 0 ? "danger" : "warning"} size="sm" className="!bg-transparent !p-0">
                      {t("watchlists:containers.problems", "{{count}} problems", { count: workspaceAttentionTotal })}
                    </Badge>
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5 text-success" aria-hidden />
                    <span className="text-text-muted">{t("watchlists:overview.health.healthyTitle", "All healthy")}</span>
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
                onClick={() => openCreateWatchlistForm()}
              >
                {t("watchlists:containers.create", "Create Watchlist")}
              </Button>
              <Button
                className="min-h-11"
                icon={<Compass className="h-4 w-4" aria-hidden />}
                data-testid="watchlists-open-discovery-chat"
                onClick={openDiscoveryChat}
              >
                {t("watchlists:discoveryChat.findFeedsButton", "Find Feeds")}
              </Button>
            </>
          )}
          <Popover
            trigger="click"
            placement="bottomRight"
            open={moreActionsOpen}
            onOpenChange={setMoreActionsOpen}
            content={moreActionsMenuContent}
          >
            <Button
              type="text"
              className="min-h-11 min-w-11"
              icon={<MoreHorizontal className="h-5 w-5" aria-hidden />}
              aria-label={t("watchlists:tabs.moreViews", "Watchlist actions")}
              aria-expanded={moreActionsOpen}
              data-testid="watchlists-more-actions"
            />
          </Popover>
          <Tooltip title={t("watchlists:accessibilityHardening.help.open", "Open Watchlists help")}>
            <Button
              id={HELP_TRIGGER_ID}
              type="text"
              className="min-h-11"
              icon={<BookOpen className="h-4 w-4" aria-hidden />}
              aria-label={t("watchlists:accessibilityHardening.help.open", "Open Watchlists help")}
              onClick={() => setShortcutsHelpOpen(true)}
              data-testid="watchlists-help-icon"
            >
              <span className="hidden sm:inline">{t("watchlists:help.shortLabel", "Guide")}</span>
            </Button>
          </Tooltip>
        </div>
      </div>

      <div data-testid="watchlists-canonical-controls">
        <div data-testid="watchlists-outcome-first-region">
          {renderWatchlistContainerShell()}
        </div>

        {showingAll && (
          <AllWatchlists
            watchlists={watchlists}
            archivedWatchlists={archivedWatchlists}
            archivedLoading={archivedWatchlistsQuery.isLoading}
            onOpen={selectWatchlist}
            onFilterChange={setAllWatchlistsFilter}
            onCreateWatchlist={() => openCreateWatchlistForm()}
          />
        )}

      {watchlistViewsAvailable && isConstrained && (
        <WatchlistsMobileNavigation
          activeKey={activeTab}
          attentionCount={workspaceAttentionTotal}
          fallbackLabel={t("watchlists:mobileNav.fallbackLabel", "Manage Watchlist")}
          groups={constrainedNavigationGroups}
          navigationLabel={t("watchlists:mobileNav.navigationLabel", "Watchlist management destinations")}
          onNavigate={navigateToTab}
          title={t("watchlists:mobileNav.title", "Manage Watchlist")}
        />
      )}

      {watchlistViewsAvailable && (
        <div
          className="min-w-0 max-w-full w-full"
          data-testid="watchlists-tab-content-shell"
        >
          <Tabs
            renderTabBar={isConstrained ? () => null : undefined}
            activeKey={resolvedActiveTab}
            onChange={navigateToTab}
            // Retain only an unfinished rule in this account's page, never in browser storage.
            items={renderedTabItems.map(item => ({
              ...item,
              destroyOnHidden: item.key !== "alerts" || !dirtyAlert
            }))}
            className={
              showAllViews
                ? "watchlists-tabs watchlists-tabs-flat w-full min-w-0 [&_.ant-tabs-nav-list]:gap-0.5 xl:[&_.ant-tabs-nav-list]:gap-1 [&_.ant-tabs-tab]:!mx-0 [&_.ant-tabs-tab]:!px-1.5 xl:[&_.ant-tabs-tab]:!px-2.5 [&_.ant-tabs-tab-btn]:text-xs xl:[&_.ant-tabs-tab-btn]:text-sm"
                : "watchlists-tabs w-full min-w-0 [&_.ant-tabs-nav-list]:gap-1 [&_.ant-tabs-tab]:!mx-0 [&_.ant-tabs-tab]:!px-2.5"
            }
          />
        </div>
      )}

      </div>

      {/* Settings drawer (desktop only; mobile renders inline tab to avoid dual containers) */}
      <Drawer
        title={t("watchlists:tabs.settings", "Settings")}
        open={settingsDrawerOpen && !isConstrained}
        onClose={closeSettingsDrawer}
        keyboard
        size={isConstrained ? "100%" : 520}
        data-testid="watchlists-settings-drawer"
      >
        {renderWatchlistsTab("settings")}
      </Drawer>

      <WatchlistSetupWizard
        open={setupWizardOpen}
        initialPreset={setupWizardConfig.preset}
        initialIncludeAudio={setupWizardConfig.includeAudio}
        initialImportOpml={setupWizardConfig.importOpml}
        onCancel={() => {
          setSetupWizardOpen(false)
          setSetupWizardConfig({})
        }}
        onCreateWatchlist={createWatchlist}
        onCreateSources={createSetupSources}
        onUpdateSource={updateSetupSource}
        onCreateJob={createSetupJob}
        onUpdateJob={updateSetupJob}
        onComplete={completeSetupWizard}
      />

      <Modal
        open={watchlistFormOpen}
        onCancel={closeWatchlistForm}
        onOk={() => void saveWatchlistForm()}
        title={t("watchlists:containers.editTitle", "Edit Watchlist")}
        okText={t("common:save", "Save")}
        cancelText={t("common:cancel", "Cancel")}
        confirmLoading={watchlistFormSaving}
        destroyOnHidden
      >
        <div className="space-y-4">
          <div>
            <label htmlFor="watchlist-container-name" className="mb-1 block text-sm font-medium text-text">
              {t("watchlists:containers.nameLabel", "Name")}
            </label>
            <Input
              id="watchlist-container-name"
              aria-label={t("watchlists:containers.nameLabel", "Name")}
              value={watchlistForm.name}
              onChange={(event) => setWatchlistForm((previous) => ({
                ...previous,
                name: event.target.value
              }))}
              placeholder={t("watchlists:containers.namePlaceholder", "Healthcare ransomware")}
            />
          </div>
          <div>
            <label htmlFor="watchlist-container-objective" className="mb-1 block text-sm font-medium text-text">
              {t("watchlists:containers.objectiveLabel", "Objective")}
            </label>
            <Input.TextArea
              id="watchlist-container-objective"
              aria-label={t("watchlists:containers.objectiveLabel", "Objective")}
              value={watchlistForm.objective}
              rows={3}
              onChange={(event) => setWatchlistForm((previous) => ({
                ...previous,
                objective: event.target.value
              }))}
              placeholder={t(
                "watchlists:containers.objectivePlaceholder",
                "Track new updates and alert-worthy changes for this investigation."
              )}
            />
          </div>
          <div>
            <label htmlFor="watchlist-container-description" className="mb-1 block text-sm font-medium text-text">
              {t("watchlists:containers.descriptionLabel", "Description")}
            </label>
            <Input.TextArea
              id="watchlist-container-description"
              aria-label={t("watchlists:containers.descriptionLabel", "Description")}
              value={watchlistForm.description}
              rows={2}
              onChange={(event) => setWatchlistForm((previous) => ({
                ...previous,
                description: event.target.value
              }))}
            />
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div>
              <label htmlFor="watchlist-container-domain" className="mb-1 block text-sm font-medium text-text">
                {t("watchlists:containers.domainLabel", "Domain")}
              </label>
              <Select
                id="watchlist-container-domain"
                aria-label={t("watchlists:containers.domainLabel", "Domain")}
                className="w-full"
                value={watchlistForm.domain}
                onChange={(domain) => setWatchlistForm((previous) => ({
                  ...previous,
                  domain: domain as WatchlistDomain
                }))}
                options={[
                  { value: "general", label: WATCHLIST_DOMAIN_LABELS.general },
                  { value: "cti_osint", label: WATCHLIST_DOMAIN_LABELS.cti_osint },
                  { value: "news", label: WATCHLIST_DOMAIN_LABELS.news },
                  { value: "sports", label: WATCHLIST_DOMAIN_LABELS.sports },
                  { value: "culture", label: WATCHLIST_DOMAIN_LABELS.culture },
                  { value: "creator", label: WATCHLIST_DOMAIN_LABELS.creator }
                ]}
              />
            </div>
            <div>
              <label htmlFor="watchlist-container-priority" className="mb-1 block text-sm font-medium text-text">
                {t("watchlists:containers.priorityLabel", "Priority")}
              </label>
              <Select
                id="watchlist-container-priority"
                aria-label={t("watchlists:containers.priorityLabel", "Priority")}
                className="w-full"
                value={watchlistForm.priority}
                onChange={(priority) => setWatchlistForm((previous) => ({
                  ...previous,
                  priority: priority as WatchlistPriority
                }))}
                options={[
                  { value: "low", label: WATCHLIST_PRIORITY_LABELS.low },
                  { value: "medium", label: WATCHLIST_PRIORITY_LABELS.medium },
                  { value: "high", label: WATCHLIST_PRIORITY_LABELS.high },
                  { value: "critical", label: WATCHLIST_PRIORITY_LABELS.critical }
                ]}
              />
            </div>
            <div>
              <label htmlFor="watchlist-container-status" className="mb-1 block text-sm font-medium text-text">
                {t("watchlists:containers.statusLabel", "Status")}
              </label>
              <Select
                id="watchlist-container-status"
                aria-label={t("watchlists:containers.statusLabel", "Status")}
                className="w-full"
                value={watchlistForm.status}
                onChange={(status) => setWatchlistForm((previous) => ({
                  ...previous,
                  status: status as WatchlistStatus
                }))}
                options={[
                  { value: "active", label: WATCHLIST_STATUS_LABELS.active },
                  { value: "paused", label: WATCHLIST_STATUS_LABELS.paused },
                  { value: "archived", label: WATCHLIST_STATUS_LABELS.archived }
                ]}
              />
            </div>
          </div>
          <div>
            <label htmlFor="watchlist-container-tags" className="mb-1 block text-sm font-medium text-text">
              {t("watchlists:containers.tagsLabel", "Tags")}
            </label>
            <Input
              id="watchlist-container-tags"
              aria-label={t("watchlists:containers.tagsLabel", "Tags")}
              value={watchlistForm.tagsText}
              onChange={(event) => setWatchlistForm((previous) => ({
                ...previous,
                tagsText: event.target.value
              }))}
              placeholder={t("watchlists:containers.tagsPlaceholder", "ransomware, hospitals")}
            />
          </div>
          {selectedWatchlist && (
            <div className="border-t border-border pt-4">
              <Button
                danger
                onClick={() => setDeleteConfirmOpen(true)}
                data-testid="watchlists-delete-container"
              >
                {t("watchlists:containers.delete", "Delete Watchlist")}
              </Button>
            </div>
          )}
        </div>
      </Modal>

      {/* Delete confirmation */}
      <Modal
        open={deleteConfirmOpen}
        title={t("watchlists:containers.deleteTitle", "Delete {{name}}?", { name: selectedWatchlist?.name ?? "" })}
        okText={t("watchlists:containers.delete", "Delete Watchlist")}
        okButtonProps={{ danger: true }}
        cancelText={t("common:cancel", "Cancel")}
        confirmLoading={deleting}
        onOk={() => void deleteSelectedWatchlist()}
        onCancel={() => setDeleteConfirmOpen(false)}
        destroyOnHidden
      >
        <p>
          {t(
            "watchlists:containers.deleteBody",
            "Its monitors stop running and it leaves this list. Feeds, updates and reports are kept, and you can undo right after deleting."
          )}
        </p>
      </Modal>

      <WatchlistsCommandPalette
        open={commandPaletteOpen}
        onClose={() => setCommandPaletteOpen(false)}
        commands={commandPaletteCommands}
      />

      {(hasOpenedDiscoveryChat || discoveryChatOpen) && (
        <Suspense fallback={null}>
          <WatchlistsDiscoveryChatDrawer
            open={discoveryChatOpen}
            onClose={closeDiscoveryChat}
            selectedWatchlistId={showingAll ? null : selectedWatchlistId}
            watchlists={switcherWatchlists}
          />
        </Suspense>
      )}

      {(hasOpenedStarterLists || starterListsOpen) && (
        <Suspense fallback={null}>
          <StarterListsModal
            open={starterListsOpen}
            onClose={closeStarterLists}
            activeWatchlist={activeStarterWatchlist}
            onOpenDiscoveryChat={openDiscoveryChat}
            onApplied={(response) => {
              if (response.created_watchlist && response.watchlist?.id != null) {
                cacheWatchlist(response.watchlist)
                if (activeTab === "all") {
                  setActiveTab("overview")
                }
              }
            }}
          />
        </Suspense>
      )}

      {/* Watchlists help: Docs links, contextual guidance, and keyboard shortcuts */}
      <Modal
        open={shortcutsHelpOpen}
        onCancel={() => setShortcutsHelpOpen(false)}
        afterOpenChange={handleHelpAfterOpenChange}
        title={t("watchlists:accessibilityHardening.help.title", "Watchlists help")}
        footer={null}
        width={isConstrained ? "100%" : 520}
        className={isConstrained ? "max-w-full" : undefined}
        data-testid="watchlists-shortcuts-help"
      >
        <div
          className="min-w-0 max-w-full space-y-5 overflow-x-hidden break-words text-sm text-start"
          data-testid="watchlists-help-panel"
        >
          <div className="flex min-w-0 flex-wrap gap-3">
            <a
              href={WATCHLISTS_MAIN_DOCS_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex min-h-11 min-w-0 max-w-full items-center gap-1 break-words text-primary [overflow-wrap:anywhere] hover:underline"
              data-testid="watchlists-main-docs-link"
            >
              {t("watchlists:help.docs", "Watchlists docs")}
              <ExternalLink className="h-3.5 w-3.5" aria-hidden />
            </a>
            <a
              href={activeTabHelpHref}
              target="_blank"
              rel="noreferrer"
              className="inline-flex min-h-11 min-w-0 max-w-full items-center gap-1 break-words text-primary [overflow-wrap:anywhere] hover:underline"
              data-testid="watchlists-context-docs-link"
            >
              {t("watchlists:help.learnMoreTab", "Learn more: {{tab}}", { tab: activeTabHelpLabel })}
              <ExternalLink className="h-3.5 w-3.5" aria-hidden />
            </a>
            <a
              href={WATCHLISTS_ISSUE_REPORT_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex min-h-11 min-w-0 max-w-full items-center gap-1 break-words text-primary [overflow-wrap:anywhere] hover:underline"
            >
              {t("watchlists:help.reportIssue", "Report an issue")}
              <ExternalLink className="h-3.5 w-3.5" aria-hidden />
            </a>
          </div>

          <div className="rounded-lg border border-border p-3" data-testid="watchlists-orientation-help">
            <div className="font-medium text-text" data-testid="watchlists-orientation-title">
              {activeTabOrientation.title}
            </div>
            <p className="mt-1 break-words text-text-muted [overflow-wrap:anywhere]" data-testid="watchlists-orientation-description">
              {activeTabOrientation.description}
            </p>
            <div className="mt-2 flex flex-wrap gap-2">
              {activeTabOrientation.actions.map((action) => (
                <Button
                  key={action.key}
                  className="min-h-11"
                  data-testid={`watchlists-orientation-action-${action.key}`}
                  onClick={() => navigateFromHelp(action.target)}
                >
                  {action.label}
                </Button>
              ))}
            </div>
          </div>

          <div className="space-y-2">
            <div className="font-medium text-text">
              {t("watchlists:keyboardShortcuts.title", "Keyboard shortcuts")}
            </div>
            {[
              { keys: ".", label: t("watchlists:keyboardShortcuts.commandPalette", "Command palette") },
              { keys: showAllViews ? "1 \u2013 9" : "1 \u2013 5", label: t("watchlists:keyboardShortcuts.switchTab", "Switch tab") },
              { keys: "N", label: t("watchlists:keyboardShortcuts.newEntity", "Add a feed (or a monitor, in Monitors)") },
              { keys: "R", label: t("watchlists:keyboardShortcuts.refresh", "Refresh") },
              { keys: "/", label: t("watchlists:keyboardShortcuts.focusSearch", "Focus search") },
              { keys: "?", label: t("watchlists:keyboardShortcuts.showHelp", "Show shortcuts") }
            ].map((shortcut) => (
              <div key={shortcut.keys} className="flex items-center justify-between gap-3">
                <span>{shortcut.label}</span>
                <kbd className="rounded border border-border bg-surface px-1.5 py-0.5 font-mono text-xs">
                  {shortcut.keys}
                </kbd>
              </div>
            ))}
          </div>
        </div>
      </Modal>
      </PageShell>
    </WorkspaceConnectionGate>
    </ConfigProvider>
  )
}
