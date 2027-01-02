import React, { useEffect } from "react"
import { useSearchParams } from "react-router-dom"
import { RouteErrorBoundary } from "@/components/Common/RouteErrorBoundary"
import OptionLayout from "@/components/Layouts/Layout"
import { WatchlistsPlaygroundPage } from "@/components/Option/Watchlists/WatchlistsPlaygroundPage"
import { getWatchlistJob, getWatchlistOutput, getWatchlistRun } from "@/services/watchlists"
import { useWatchlistsStore } from "@/store/watchlists"
import type { WatchlistTab } from "@/types/watchlists"

const WATCHLIST_TABS: Set<WatchlistTab> = new Set([
  "all",
  "overview",
  "sources",
  "jobs",
  "runs",
  "items",
  "alerts",
  "outputs",
  "templates",
  "settings"
])

/** Backward-compat: map new user-facing tab names to internal keys */
const TAB_ALIASES: Record<string, WatchlistTab> = {
  briefing: "overview",
  setup: "sources",
  feeds: "sources",
  monitors: "jobs",
  activity: "runs",
  updates: "items",
  articles: "items",
  reports: "outputs"
}

/** Names written to the URL; they match the labels on the page. */
const TAB_URL_NAMES: Partial<Record<WatchlistTab, string>> = {
  sources: "feeds",
  jobs: "monitors",
  runs: "activity",
  items: "updates",
  outputs: "reports"
}
const WATCHLIST_PARAMS = ["watchlist", "watchlist_id"]

const parsePositiveIntegerParam = (
  params: URLSearchParams,
  keys: string[]
): number | undefined => {
  for (const key of keys) {
    const raw = params.get(key)
    if (!raw) continue
    const parsed = Number(raw)
    if (Number.isInteger(parsed) && parsed > 0) {
      return parsed
    }
  }
  return undefined
}

const parseStringParam = (
  params: URLSearchParams,
  keys: string[]
): string | undefined => {
  for (const key of keys) {
    if (!params.has(key)) continue
    return params.get(key) ?? ""
  }
  return undefined
}

const parseTabParam = (params: URLSearchParams): WatchlistTab | undefined => {
  const rawTab = parseStringParam(params, ["tab"])
  if (!rawTab) return undefined
  // Check canonical tab names first
  if (WATCHLIST_TABS.has(rawTab as WatchlistTab)) return rawTab as WatchlistTab
  // Check aliases (feeds→sources, monitors→jobs, etc.)
  const aliased = TAB_ALIASES[rawTab.toLowerCase()]
  if (aliased) return aliased
  return undefined
}

/** Links from other pages name a monitor, run or report; find the Watchlist that owns it. */
const resolveOwningWatchlistId = async (params: URLSearchParams): Promise<number | null> => {
  const runId = parsePositiveIntegerParam(params, ["run_id", "runId"])
  const outputId = parsePositiveIntegerParam(params, ["output_id", "outputId"])
  const jobId =
    parsePositiveIntegerParam(params, ["job_id", "jobId"]) ??
    (runId !== undefined
      ? (await getWatchlistRun(runId)).job_id
      : outputId !== undefined
        ? (await getWatchlistOutput(outputId)).job_id
        : undefined)
  return jobId ? (await getWatchlistJob(jobId)).watchlist_id ?? null : null
}

const OptionWatchlists = () => {
  const [searchParams, setSearchParams] = useSearchParams()
  const activeTab = useWatchlistsStore((s) => s.activeTab)
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId)
  const setSelectedWatchlistId = useWatchlistsStore((s) => s.setSelectedWatchlistId)
  const setActiveTab = useWatchlistsStore((s) => s.setActiveTab)
  const setReaderContext = useWatchlistsStore((s) => s.setReaderContext)
  const setItemsSelectedSourceId = useWatchlistsStore((s) => s.setItemsSelectedSourceId)
  const setItemsSelectedItemId = useWatchlistsStore((s) => s.setItemsSelectedItemId)
  const setItemsSmartFilter = useWatchlistsStore((s) => s.setItemsSmartFilter)
  const setItemsStatusFilter = useWatchlistsStore((s) => s.setItemsStatusFilter)
  const setItemsSearchQuery = useWatchlistsStore((s) => s.setItemsSearchQuery)
  const setRunsJobFilter = useWatchlistsStore((s) => s.setRunsJobFilter)
  const setRunsStatusFilter = useWatchlistsStore((s) => s.setRunsStatusFilter)
  const openRunDetail = useWatchlistsStore((s) => s.openRunDetail)
  const setOutputsJobFilter = useWatchlistsStore((s) => s.setOutputsJobFilter)
  const setOutputsRunFilter = useWatchlistsStore((s) => s.setOutputsRunFilter)
  const openOutputPreview = useWatchlistsStore((s) => s.openOutputPreview)
  const deepLinkSignature = searchParams.toString()

  useEffect(() => {
    const params = new URLSearchParams(deepLinkSignature)
    const tab = parseTabParam(params)
    const shouldOpenRun = params.get("open_run") === "1"
    const shouldOpenOutput = params.get("open_output") === "1"

    // A URL without a tab means Overview, so Back returns there.
    setActiveTab(tab ?? "overview")

    const watchlistId = parsePositiveIntegerParam(params, WATCHLIST_PARAMS)
    if (watchlistId !== undefined) {
      setSelectedWatchlistId(watchlistId)
    }

    const sourceId = parsePositiveIntegerParam(params, ["source_id", "sourceId"])
    const itemSmartFilter = parseStringParam(params, ["item_smart", "itemSmart"])
    const itemStatusFilter = parseStringParam(params, ["item_status", "itemStatus"])
    const itemSearchQuery = parseStringParam(params, ["item_q", "itemQuery", "q"])
    const itemId = parsePositiveIntegerParam(params, ["item_id", "itemId"])
    if ([itemId, sourceId, itemSmartFilter, itemStatusFilter, itemSearchQuery].some((value) => value !== undefined)) {
      setReaderContext({ kind: "source" })
    }
    if (sourceId !== undefined) {
      setItemsSelectedSourceId(sourceId)
    }

    if (itemId !== undefined) {
      setItemsSelectedItemId?.(itemId)
    }

    if (itemSmartFilter !== undefined) {
      setItemsSmartFilter(itemSmartFilter)
    }

    if (itemStatusFilter !== undefined) {
      setItemsStatusFilter(itemStatusFilter)
    }

    if (itemSearchQuery !== undefined) {
      setItemsSearchQuery(itemSearchQuery)
    }

    const jobId = parsePositiveIntegerParam(params, ["job_id", "jobId"])
    if (jobId !== undefined) {
      setRunsJobFilter(jobId)
      setOutputsJobFilter(jobId)
    }

    const runStatus = parseStringParam(params, ["run_status", "runStatus"])
    if (runStatus !== undefined) {
      setRunsStatusFilter(runStatus || null)
    }

    const runId = parsePositiveIntegerParam(params, ["run_id", "runId"])
    if (runId !== undefined) {
      setOutputsRunFilter(runId)
      if (tab === "runs" || shouldOpenRun) {
        openRunDetail(runId)
      }
    }

    const outputId = parsePositiveIntegerParam(params, ["output_id", "outputId"])
    if (outputId !== undefined && (tab === "outputs" || shouldOpenOutput)) {
      openOutputPreview(outputId)
    }
  }, [
    deepLinkSignature,
    openOutputPreview,
    openRunDetail,
    setActiveTab,
    setReaderContext,
    setItemsSearchQuery,
    setItemsSelectedItemId,
    setItemsSelectedSourceId,
    setItemsSmartFilter,
    setItemsStatusFilter,
    setOutputsJobFilter,
    setOutputsRunFilter,
    setRunsJobFilter,
    setRunsStatusFilter,
    setSelectedWatchlistId
  ])

  useEffect(() => {
    const params = new URLSearchParams(deepLinkSignature)
    if (parsePositiveIntegerParam(params, WATCHLIST_PARAMS) !== undefined) return
    let stale = false
    resolveOwningWatchlistId(params)
      .then((id) => {
        if (!stale && id != null) {
          setSelectedWatchlistId(id, { preserveFilters: true })
        }
      })
      .catch((error) => {
        // The linked item may be gone; the page still opens on the usual Watchlist.
        console.warn("Could not find the Watchlist for this link:", error)
      })
    return () => { stale = true }
    // Only the link the page was opened with needs an owner.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    // Read the store: the effect above may just have applied this URL.
    const current = useWatchlistsStore.getState()
    const params = new URLSearchParams(deepLinkSignature)
    const urlTab = parseTabParam(params) ?? "overview"
    const urlWatchlistId = parsePositiveIntegerParam(params, WATCHLIST_PARAMS) ?? null
    const tabChanged = current.activeTab !== urlTab
    if (!tabChanged && (current.selectedWatchlistId === urlWatchlistId || current.selectedWatchlistId == null)) return

    // Filling in the Watchlist keeps a deep link intact. After that only the place is
    // kept; one-time details such as run_id have done their job.
    const next = new URLSearchParams(tabChanged || urlWatchlistId != null ? undefined : params)
    if (current.selectedWatchlistId != null && current.activeTab !== "all") {
      next.set("watchlist", String(current.selectedWatchlistId))
    }
    if (current.activeTab !== "overview") {
      next.set("tab", TAB_URL_NAMES[current.activeTab] ?? current.activeTab)
    }
    setSearchParams(next, { replace: !tabChanged })
    // deepLinkSignature and setSearchParams are left out: this runs when the page moves, not the URL.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab, selectedWatchlistId])

  return (
    <RouteErrorBoundary routeId="watchlists" routeLabel="Watchlists">
      <OptionLayout>
        <WatchlistsPlaygroundPage />
      </OptionLayout>
    </RouteErrorBoundary>
  )
}

export default OptionWatchlists
