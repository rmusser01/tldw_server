import { createWithEqualityFn } from "zustand/traditional"
import type { ReaderContext } from "@/types/smart-folders"
import type { ReadingSync, ScrapedItem, WatchlistItemSavedView, WatchlistTab } from "@/types/watchlists"

type AlertSeed = { title: string; sourceId: number }

interface WatchlistsViewState {
  replacementReport: string | null
  reportSelection: { generation: number; page: number; queueRun: number | null; items: ScrapedItem[] } | null
  alertSeed: AlertSeed | null
  activeTab: WatchlistTab
  selectedWatchlistId: number | null
  selectedGroupId: number | null
  selectedTagName: string | null
  sourcesSearch: string
  sourcesPage: number
  sourcesPageSize: number
  jobsPage: number
  jobsPageSize: number
  selectedRunId: number | null
  runsJobFilter: number | null
  runsStatusFilter: string | null
  runsPage: number
  runsPageSize: number
  pollingActive: boolean
  selectedOutputId: number | null
  outputsJobFilter: number | null
  outputsRunFilter: number | null
  outputsPage: number
  outputsPageSize: number
  itemsSelectedSourceId: number | null
  itemsSelectedItemId: number | null
  itemsStatusFilter: string
  readingPreference: ReadingSync | null
  readerContext: ReaderContext
  itemsSavedView: WatchlistItemSavedView | null
  itemsSmartFilter: string
  itemsSearchQuery: string
  alertsItemFilter: number | null
  alertsRuleFilter: number | null
  sourceFormOpen: boolean
  sourceFormEditId: number | null
  jobFormOpen: boolean
  jobFormEditId: number | null
  runDetailOpen: boolean
  outputPreviewOpen: boolean
  discoveryChatOpen: boolean
  starterListsOpen: boolean
}

export interface SetSelectedWatchlistOptions {
  preserveFilters?: boolean
}

interface WatchlistsViewActions {
  setAlertSeed: (seed: AlertSeed | null) => void
  setReplacementReport: (title: string | null) => void
  setReportSelection: (selection: WatchlistsViewState["reportSelection"]) => void
  setActiveTab: (tab: WatchlistTab) => void
  setSelectedWatchlistId: (id: number | null, options?: SetSelectedWatchlistOptions) => void
  setSelectedGroupId: (id: number | null) => void
  setSelectedTagName: (name: string | null) => void
  setSourcesSearch: (search: string) => void
  setSourcesPage: (page: number) => void
  setSourcesPageSize: (size: number) => void
  setJobsPage: (page: number) => void
  setJobsPageSize: (size: number) => void
  setRunsJobFilter: (jobId: number | null) => void
  setRunsStatusFilter: (status: string | null) => void
  setRunsPage: (page: number) => void
  setRunsPageSize: (size: number) => void
  setPollingActive: (active: boolean) => void
  setOutputsJobFilter: (jobId: number | null) => void
  setOutputsRunFilter: (runId: number | null) => void
  setOutputsPage: (page: number) => void
  setOutputsPageSize: (size: number) => void
  setItemsSelectedSourceId: (sourceId: number | null) => void
  setItemsSelectedItemId: (itemId: number | null) => void
  jumpToWatchlistItem: (target: { itemId?: number | null; sourceId?: number | null; searchQuery?: string }) => void
  setItemsStatusFilter: (status: string) => void
  setReadingPreference: (preference: ReadingSync | null) => void
  setReaderContext: (context: ReaderContext) => void
  setItemsSavedView: (view: WatchlistItemSavedView | null) => void
  setItemsSmartFilter: (smartFilter: string) => void
  setItemsSearchQuery: (query: string) => void
  setAlertsItemFilter: (itemId: number | null) => void
  setAlertsRuleFilter: (ruleId: number | null) => void
  setAlertsFilter: (filter: { itemId?: number | null; ruleId?: number | null }) => void
  clearAlertsFilter: () => void
  openSourceForm: (editId?: number | null) => void
  closeSourceForm: () => void
  openJobForm: (editId?: number | null) => void
  closeJobForm: () => void
  openRunDetail: (runId: number) => void
  closeRunDetail: () => void
  openOutputPreview: (outputId: number) => void
  closeOutputPreview: () => void
  openDiscoveryChat: () => void
  closeDiscoveryChat: () => void
  openStarterLists: () => void
  closeStarterLists: () => void
  resetStore: () => void
}

const initialPages = { sourcesPage: 1, jobsPage: 1, runsPage: 1, outputsPage: 1 }

const watchlistScopedResetState = {
  ...initialPages,
  replacementReport: null,
  reportSelection: null,
  alertSeed: null,
  selectedGroupId: null,
  selectedTagName: null,
  sourcesSearch: "",
  selectedRunId: null,
  runsJobFilter: null,
  runsStatusFilter: null,
  runDetailOpen: false,
  selectedOutputId: null,
  outputsJobFilter: null,
  outputsRunFilter: null,
  outputPreviewOpen: false,
  itemsSelectedSourceId: null,
  itemsSelectedItemId: null,
  itemsStatusFilter: "all",
  itemsSmartFilter: "all",
  readerContext: { kind: "source" } as const,
  itemsSavedView: null,
  itemsSearchQuery: "",
  alertsItemFilter: null,
  alertsRuleFilter: null,
  sourceFormOpen: false,
  sourceFormEditId: null,
  jobFormOpen: false,
  jobFormEditId: null
}

const initialState: WatchlistsViewState = {
  ...watchlistScopedResetState,
  readingPreference: null,
  activeTab: "overview",
  selectedWatchlistId: null,
  sourcesPageSize: 20,
  jobsPageSize: 20,
  runsPageSize: 20,
  pollingActive: false,
  outputsPageSize: 20,
  discoveryChatOpen: false,
  starterListsOpen: false
}

export const useWatchlistsStore = createWithEqualityFn<WatchlistsViewState & WatchlistsViewActions>()((set) => ({
  ...initialState,
  setReplacementReport: (replacementReport) => set(replacementReport == null
    ? { replacementReport }
    : { replacementReport, reportSelection: null }),
  setReportSelection: (reportSelection) => set({ reportSelection }),
  setAlertSeed: (alertSeed) => set({ alertSeed }),
  setActiveTab: (activeTab) => set(activeTab === "alerts" ? { activeTab } : { activeTab, alertSeed: null }),
  setSelectedWatchlistId: (selectedWatchlistId, options) =>
    set((state) => {
      if (state.selectedWatchlistId === selectedWatchlistId) {
        return state
      }
      const switchingBetweenNonNull =
        state.selectedWatchlistId != null && selectedWatchlistId != null
      if (switchingBetweenNonNull && !options?.preserveFilters) {
        return {
          ...watchlistScopedResetState,
          selectedWatchlistId
        }
      }
      return {
        ...initialPages,
        alertSeed: null,
        replacementReport: null,
        reportSelection: null,
        readerContext: { kind: "source" } as const,
        itemsSavedView: null,
        selectedWatchlistId,
        runsJobFilter:
          options?.preserveFilters || state.selectedWatchlistId == null
            ? state.runsJobFilter
            : null
      }
    }),
  setSelectedGroupId: (selectedGroupId) => set({ selectedGroupId, sourcesPage: 1 }),
  setSelectedTagName: (selectedTagName) => set({ selectedTagName, sourcesPage: 1 }),
  setSourcesSearch: (sourcesSearch) => set({ sourcesSearch, sourcesPage: 1 }),
  setSourcesPage: (sourcesPage) => set({ sourcesPage }),
  setSourcesPageSize: (sourcesPageSize) => set({ sourcesPageSize, sourcesPage: 1 }),
  setJobsPage: (jobsPage) => set({ jobsPage }),
  setJobsPageSize: (jobsPageSize) => set({ jobsPageSize, jobsPage: 1 }),
  setRunsJobFilter: (runsJobFilter) => set({ runsJobFilter, runsPage: 1 }),
  setRunsStatusFilter: (runsStatusFilter) => set({ runsStatusFilter, runsPage: 1 }),
  setRunsPage: (runsPage) => set({ runsPage }),
  setRunsPageSize: (runsPageSize) => set({ runsPageSize, runsPage: 1 }),
  setPollingActive: (pollingActive) => set({ pollingActive }),
  setOutputsJobFilter: (outputsJobFilter) => set({ outputsJobFilter, outputsPage: 1 }),
  setOutputsRunFilter: (outputsRunFilter) => set({ outputsRunFilter, outputsPage: 1 }),
  setOutputsPage: (outputsPage) => set({ outputsPage }),
  setOutputsPageSize: (outputsPageSize) => set({ outputsPageSize, outputsPage: 1 }),
  setItemsSelectedSourceId: (itemsSelectedSourceId) => set({ itemsSelectedSourceId }),
  setItemsSelectedItemId: (itemsSelectedItemId) => set({ itemsSelectedItemId }),
  jumpToWatchlistItem: ({ itemId = null, sourceId = null, searchQuery = "" }) =>
    set({
      activeTab: "items",
      reportSelection: null,
      itemsSmartFilter: "all",
      readerContext: { kind: "source" } as const,
      itemsSavedView: null,
      itemsStatusFilter: "all",
      itemsSelectedSourceId: sourceId,
      itemsSelectedItemId: itemId,
      itemsSearchQuery: searchQuery
    }),
  setItemsStatusFilter: (itemsStatusFilter) => set({ itemsStatusFilter }),
  setReadingPreference: (readingPreference) => set((state) =>
    readingPreference && state.readingPreference && readingPreference.version < state.readingPreference.version
      ? state : { readingPreference }),
  setReaderContext: (readerContext) => set({ readerContext }),
  setItemsSavedView: (itemsSavedView) => set({ itemsSavedView }),
  setItemsSmartFilter: (itemsSmartFilter) => set({ itemsSmartFilter, itemsSavedView: null }),
  setItemsSearchQuery: (itemsSearchQuery) => set({ itemsSearchQuery }),
  setAlertsItemFilter: (alertsItemFilter) => set({ alertsItemFilter }),
  setAlertsRuleFilter: (alertsRuleFilter) => set({ alertsRuleFilter }),
  setAlertsFilter: (filter) =>
    set((state) => ({
      alertsItemFilter:
        "itemId" in filter ? (filter.itemId ?? null) : state.alertsItemFilter,
      alertsRuleFilter:
        "ruleId" in filter ? (filter.ruleId ?? null) : state.alertsRuleFilter
    })),
  clearAlertsFilter: () => set({ alertsItemFilter: null, alertsRuleFilter: null }),
  openSourceForm: (editId = null) => set({ sourceFormOpen: true, sourceFormEditId: editId }),
  closeSourceForm: () => set({ sourceFormOpen: false, sourceFormEditId: null }),
  openJobForm: (editId = null) => set({ jobFormOpen: true, jobFormEditId: editId }),
  closeJobForm: () => set({ jobFormOpen: false, jobFormEditId: null }),
  openRunDetail: (runId) => set({ runDetailOpen: true, selectedRunId: runId }),
  closeRunDetail: () => set({ runDetailOpen: false }),
  openOutputPreview: (outputId) => set({ outputPreviewOpen: true, selectedOutputId: outputId }),
  closeOutputPreview: () => set({ outputPreviewOpen: false }),
  openDiscoveryChat: () => set({ discoveryChatOpen: true }),
  closeDiscoveryChat: () => set({ discoveryChatOpen: false }),
  openStarterLists: () => set({ starterListsOpen: true }),
  closeStarterLists: () => set({ starterListsOpen: false }),
  resetStore: () => set(initialState)
}))

if (typeof window !== "undefined") {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any -- Playwright/debug window store hook
  ;(window as any).__tldw_useWatchlistsStore = useWatchlistsStore
}
