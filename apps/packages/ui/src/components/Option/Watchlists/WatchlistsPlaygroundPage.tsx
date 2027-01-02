import React, { Suspense, useCallback, useEffect, useMemo, useRef } from "react"
import { Button, Drawer, Switch, Tabs, Tooltip } from "antd"
import { Alert as DesignSystemAlert } from "@/components/ui/primitives"
import ConfigProvider from "antd/es/config-provider"
import type { TabsProps } from "antd"
import {
  BellRing,
  BookOpen,
  CalendarClock,
  Command,
  Compass,
  FileOutput,
  FileText,
  HelpCircle,
  LayoutDashboard,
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
  fetchWatchlists,
  getWatchlist,
  updateWatchlist,
  updateWatchlistJob,
  updateWatchlistSource
} from "@/services/watchlists"
import { fetchWatchlistsOverviewData } from "@/services/watchlists-overview"
import { useWatchlistsStore } from "@/store/watchlists"
import { useHeldDocumentTitle } from "@/utils/document-title"
import { useTutorialStore } from "@/store/tutorials"
import { useReaderRefresh } from "./shared/ReaderActions"
import { WatchlistsOwnerBoundary } from "./shared/WatchlistsOwnerBoundary"
import type {
  PaginatedResponse,
  WatchlistContainer,
  WatchlistJobCreate,
  WatchlistJobUpdate,
  WatchlistSourceCreate,
  WatchlistTab
} from "@/types/watchlists"
import { getWizardSourceLink, type RecordCreatedSource } from "./OverviewTab/pipeline-wizard-sources"
import type { WatchlistSetupCompleteResult } from "./SetupWizard"
import {
  WATCHLISTS_MAIN_DOCS_URL,
  WATCHLISTS_TAB_HELP_DOCS
} from "./shared/help-docs"
import {
  WatchlistsMobileNavigation,
  type WatchlistsMobileNavigationGroup
} from "./shared/WatchlistsMobileNavigation"
import { useWatchlistsViewport } from "./shared/useWatchlistsViewport"
import { useWatchlistsCommands } from "./shared/WatchlistsCommandPalette"
import { useWatchlistsKeyboardShortcuts } from "./shared/useWatchlistsKeyboardShortcuts"
import { deleteWatchlistAndPauseMonitors, undoDeleteWatchlist } from "./watchlist-delete"
import {
  readLastWatchlistId,
  resolvePreferredWatchlistId,
  writeLastWatchlistId
} from "./watchlist-selection"
import { restoreFocusToElement } from "./shared/focus-management"
import { AllWatchlists, type AllWatchlistsFilter } from "./shared/AllWatchlists"
import { FIRST_CATALOG_PAGE, useWatchlistsCatalog } from "./shared/WatchlistsCatalog"
import { getWatchlistsErrorStatus } from "./shared/watchlists-error"
import { WatchlistSubViews } from "./shared/WatchlistSubViews"
import type { WatchlistChoice } from "./shared/WatchlistSwitcher"
import { WatchlistsHeader } from "./WatchlistsHeader"
import { useWatchlistsToastPoller } from "./WatchlistsToastPoller"
import {
  WatchlistsModalsHost,
  type SetupWizardLaunchConfig,
  type TabOrientation,
  type WatchlistFormState,
  type WatchlistsTabKey
} from "./WatchlistsModalsHost"

const WATCHLISTS_PAGE = { ...FIRST_CATALOG_PAGE, include_summary: true }
const EMPTY_WATCHLISTS: WatchlistContainer[] = []
const SHOW_ALL_VIEWS_STORAGE_KEY = "watchlists:show-all-views:v1"
const TUTORIAL_ID = "watchlists-basics"
const HELP_TRIGGER_ID = "watchlists-help-trigger"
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

const WATCHLIST_FORM_DEFAULTS: WatchlistFormState = {
  name: "",
  description: "",
  objective: "",
  domain: "general",
  status: "active",
  priority: "medium",
  tagsText: ""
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

/** Main container for the Watchlists module: pick a Watchlist, then work in its views. */
export const WatchlistsPlaygroundPage: React.FC = () => (
  <WatchlistsOwnerBoundary>
    <WatchlistsPage key={useWatchlistsAccountGeneration()} />
  </WatchlistsOwnerBoundary>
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
  useReaderRefresh(useCallback(() => {
    if (activeTab !== "items") void invalidate("items", "items-counts", "overview", "containers")
  }, [activeTab, invalidate]))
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
  const [watchlistFormNameError, setWatchlistFormNameError] = React.useState<string | null>(null)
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
    setWatchlistFormNameError(null)
    setWatchlistForm(toWatchlistFormState(selectedWatchlist))
    setWatchlistFormOpen(true)
  }, [selectedWatchlist])

  const closeWatchlistForm = useCallback(() => {
    if (watchlistFormSaving) return
    setWatchlistFormNameError(null)
    setWatchlistFormOpen(false)
  }, [watchlistFormSaving])

  const saveWatchlistForm = useCallback(async () => {
    if (!selectedWatchlist) return
    const name = watchlistForm.name.trim()
    if (!name) {
      const requiredMessage = t("watchlists:containers.nameRequired", "Enter a Watchlist name")
      setWatchlistFormNameError(requiredMessage)
      notification.error({
        message: requiredMessage,
        placement: "bottomRight",
        duration: 5
      })
      return
    }
    setWatchlistFormNameError(null)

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
    overview: t("watchlists:help.tabs.overview", "Briefing guidance"),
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
      title: t("watchlists:orientation.overview.title", "Briefing: watchlist health at a glance"),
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
        "Adjust watchlists defaults and integration settings. Return to Briefing to validate health."
      ),
      actions: [
        {
          key: "open-overview",
          label: t("watchlists:orientation.actions.openOverview", "Open Briefing"),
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

  useWatchlistsToastPoller({
    t,
    isOnline,
    activeTab,
    runsPollingActive,
    selectedWatchlist,
    selectedWatchlistId,
    isCurrentAccount,
    invalidate,
    notification,
    navigateToTab,
    openRunDetail
  })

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
          title: t("watchlists:containers.emptyPresets.newsTitle", "Daily News Digest"),
          description: t(
            "watchlists:containers.emptyPresets.newsDescription",
            "Track developing news with a scheduled written briefing and optional spoken audio."
          ),
          icon: <Newspaper className="h-5 w-5 text-primary" aria-hidden />,
          onClick: () => openCreateWatchlistForm({ preset: "news", includeAudio: false })
        },
        {
          key: "cti",
          title: t("watchlists:containers.emptyPresets.ctiTitle", "CTI / Advisory Watch"),
          description: t(
            "watchlists:containers.emptyPresets.ctiDescription",
            "Monitor advisories, CVEs, and threat feeds with briefings and content alert rules."
          ),
          icon: <ShieldAlert className="h-5 w-5 text-warn" aria-hidden />,
          onClick: () => openCreateWatchlistForm({ preset: "cti_osint", includeAudio: false })
        },
        {
          key: "research",
          title: t("watchlists:containers.emptyPresets.researchTitle", "Research & Release Tracker"),
          description: t(
            "watchlists:containers.emptyPresets.researchDescription",
            "Follow releases, papers, or blogs and turn new updates into a clean written digest."
          ),
          icon: <BookOpen className="h-5 w-5 text-success" aria-hidden />,
          onClick: () => openCreateWatchlistForm({ preset: "general", includeAudio: false })
        },
        {
          key: "opml",
          title: t("watchlists:sources.import", "Import OPML"),
          description: t(
            "watchlists:containers.emptyPresets.opmlDescription",
            "Create a Watchlist and jump straight into importing your existing RSS feed subscriptions."
          ),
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
            className="rounded-md border border-border bg-surface p-2 text-start hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            onClick={() => {
              setHealthPopoverOpen(false)
              navigateToTab("sources")
            }}
          >
            <div className="text-text-muted">{t("watchlists:tabs.sources", "Feeds")}</div>
            <div className="font-semibold text-text">
              {t("watchlists:healthBar.feedsSummary", "{{count}} feeds", {
                count: overviewData.sources.total
              })}
              {overviewData.sources.degraded > 0 && (
                <span className="font-normal text-warn">
                  {" · "}
                  {t("watchlists:healthBar.feedsDegraded", "{{count}} need review", {
                    count: overviewData.sources.degraded
                  })}
                </span>
              )}
            </div>
          </button>
          <button
            type="button"
            className="rounded-md border border-border bg-surface p-2 text-start hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            onClick={() => {
              setHealthPopoverOpen(false)
              navigateToTab("jobs")
            }}
          >
            <div className="text-text-muted">{t("watchlists:tabs.jobs", "Monitors")}</div>
            <div className="font-semibold text-text">
              {t("watchlists:overview.stats.monitorsActive", "{{active}} of {{total}} active", {
                active: overviewData.jobs.active,
                total: overviewData.jobs.total
              })}
            </div>
          </button>
          <button
            type="button"
            className="rounded-md border border-border bg-surface p-2 text-start hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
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
                  ? t("watchlists:healthBar.runsAttention", "{{count}} need review", { count: overviewBadges.runs })
                  : t("watchlists:healthBar.runsOk", "Healthy")}
            </div>
          </button>
          <button
            type="button"
            className="rounded-md border border-border bg-surface p-2 text-start hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            onClick={() => {
              setHealthPopoverOpen(false)
              navigateToTab("outputs")
            }}
          >
            <div className="text-text-muted">{t("watchlists:tabs.outputs", "Reports")}</div>
            <div className="font-semibold text-text">
              {t("watchlists:healthBar.reportsCount", "{{count}} saved", {
                count: overviewData.outputs.total
              })}
            </div>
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
      <WatchlistsHeader
        t={t}
        helpTriggerId={HELP_TRIGGER_ID}
        selectedWatchlist={selectedWatchlist}
        selectedWatchlistId={selectedWatchlistId}
        showingAll={showingAll}
        switcherWatchlists={switcherWatchlists}
        totalWatchlists={catalog.query.data?.total ?? firstPage?.total ?? switcherWatchlists.length}
        catalogPagination={catalog.pagination}
        onSelectWatchlist={selectWatchlist}
        onOpenSwitcher={() => void catalog.query.refetch()}
        watchlistViewsAvailable={watchlistViewsAvailable}
        healthPopoverOpen={healthPopoverOpen}
        onHealthPopoverOpenChange={setHealthPopoverOpen}
        healthPopoverContent={healthPopoverContent}
        workspaceAttentionTotal={workspaceAttentionTotal}
        runsAttentionCount={overviewBadges.runs}
        onOpenCreateWatchlist={() => openCreateWatchlistForm()}
        onOpenDiscoveryChat={openDiscoveryChat}
        moreActionsOpen={moreActionsOpen}
        onMoreActionsOpenChange={setMoreActionsOpen}
        moreActionsMenuContent={moreActionsMenuContent}
        onOpenShortcutsHelp={() => setShortcutsHelpOpen(true)}
      />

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
        rootClassName="watchlists-portal"
        title={t("watchlists:tabs.settings", "Settings")}
        open={settingsDrawerOpen && !isConstrained}
        onClose={closeSettingsDrawer}
        keyboard
        size={isConstrained ? "100%" : 520}
        data-testid="watchlists-settings-drawer"
      >
        {renderWatchlistsTab("settings")}
      </Drawer>

      <WatchlistsModalsHost
        t={t}
        isConstrained={isConstrained}
        showAllViews={showAllViews}
        selectedWatchlist={selectedWatchlist}
        selectedWatchlistId={selectedWatchlistId}
        showingAll={showingAll}
        switcherWatchlists={switcherWatchlists}
        setupWizardOpen={setupWizardOpen}
        setupWizardConfig={setupWizardConfig}
        onCancelSetupWizard={() => {
          setSetupWizardOpen(false)
          setSetupWizardConfig({})
        }}
        onCreateWatchlist={createWatchlist}
        onCreateSetupSources={createSetupSources}
        onUpdateSetupSource={updateSetupSource}
        onCreateSetupJob={createSetupJob}
        onUpdateSetupJob={updateSetupJob}
        onCompleteSetupWizard={completeSetupWizard}
        watchlistFormOpen={watchlistFormOpen}
        watchlistFormSaving={watchlistFormSaving}
        watchlistForm={watchlistForm}
        watchlistFormNameError={watchlistFormNameError}
        onWatchlistFormChange={(updater) => {
          setWatchlistFormNameError(null)
          setWatchlistForm(updater)
        }}
        onCloseWatchlistForm={closeWatchlistForm}
        onSaveWatchlistForm={() => void saveWatchlistForm()}
        onOpenDeleteConfirm={() => setDeleteConfirmOpen(true)}
        deleteConfirmOpen={deleteConfirmOpen}
        deleting={deleting}
        onConfirmDeleteWatchlist={() => void deleteSelectedWatchlist()}
        onCancelDeleteConfirm={() => setDeleteConfirmOpen(false)}
        commandPaletteOpen={commandPaletteOpen}
        onCloseCommandPalette={() => setCommandPaletteOpen(false)}
        commandPaletteCommands={commandPaletteCommands}
        hasOpenedDiscoveryChat={hasOpenedDiscoveryChat}
        discoveryChatOpen={discoveryChatOpen}
        onCloseDiscoveryChat={closeDiscoveryChat}
        hasOpenedStarterLists={hasOpenedStarterLists}
        starterListsOpen={starterListsOpen}
        onCloseStarterLists={closeStarterLists}
        activeStarterWatchlist={activeStarterWatchlist}
        onOpenDiscoveryChat={openDiscoveryChat}
        onStarterListApplied={(response) => {
          if (response.created_watchlist && response.watchlist?.id != null) {
            cacheWatchlist(response.watchlist)
            if (activeTab === "all") {
              setActiveTab("overview")
            }
          }
        }}
        shortcutsHelpOpen={shortcutsHelpOpen}
        onCloseShortcutsHelp={() => setShortcutsHelpOpen(false)}
        onHelpAfterOpenChange={handleHelpAfterOpenChange}
        activeTabHelpHref={activeTabHelpHref}
        activeTabHelpLabel={activeTabHelpLabel}
        activeTabOrientation={activeTabOrientation}
        onNavigateFromHelp={navigateFromHelp}
        onStartTour={() => {
          setShortcutsHelpOpen(false)
          startTour()
        }}
      />
      </PageShell>
    </WorkspaceConnectionGate>
    </ConfigProvider>
  )
}
