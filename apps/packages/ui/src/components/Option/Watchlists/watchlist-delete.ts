import {
  deleteWatchlist,
  fetchWatchlistJobs,
  restoreWatchlist,
  updateWatchlist,
  updateWatchlistJob
} from "@/services/watchlists"
import type {
  WatchlistContainer,
  WatchlistDeleteResponse,
  WatchlistJob
} from "@/types/watchlists"

const PAGE_SIZE = 200

/** Matches backend WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS default. */
export const DEFAULT_WATCHLIST_RESTORE_WINDOW_SECONDS = 10

export interface DeleteWatchlistResult {
  pausedMonitorIds: number[]
  restoreWindowSeconds: number
  restoreExpiresAt: string | null
}

/**
 * Backward-compatible array result that also exposes `pausedMonitorIds`,
 * `restoreWindowSeconds`, and `restoreExpiresAt` as non-enumerable properties
 * so both `const paused = await ...` and
 * `const { pausedMonitorIds, restoreWindowSeconds } = await ...` work cleanly.
 */
export type DeleteWatchlistPausedMonitorsResult = number[] & DeleteWatchlistResult

const resolveRestoreWindowSeconds = (
  response: WatchlistDeleteResponse | null | undefined
): number => {
  const raw = response?.restore_window_seconds
  if (typeof raw === "number" && Number.isFinite(raw) && raw >= 1) {
    return Math.floor(raw)
  }
  return DEFAULT_WATCHLIST_RESTORE_WINDOW_SECONDS
}

const fetchActiveMonitorIds = async (watchlistId: number): Promise<number[]> => {
  const jobs: WatchlistJob[] = []
  for (let page = 1; ; page += 1) {
    const response = await fetchWatchlistJobs({ watchlist_id: watchlistId, page, size: PAGE_SIZE })
    jobs.push(...response.items)
    if (response.items.length === 0 || jobs.length >= response.total) break
  }
  return jobs.filter((job) => job.active).map((job) => job.id)
}

const setMonitorsActive = async (jobIds: number[], active: boolean): Promise<void> => {
  for (const jobId of jobIds) await updateWatchlistJob(jobId, { active })
}

/** Monitors outlive their Watchlist, so a deleted one would keep running and sending reports. */
export const deleteWatchlistAndPauseMonitors = async (
  watchlistId: number
): Promise<DeleteWatchlistPausedMonitorsResult> => {
  const paused: number[] = []
  let deleteResponse: WatchlistDeleteResponse | undefined
  try {
    for (const jobId of await fetchActiveMonitorIds(watchlistId)) {
      await updateWatchlistJob(jobId, { active: false })
      paused.push(jobId)
    }
    deleteResponse = await deleteWatchlist(watchlistId)
  } catch (error) {
    await setMonitorsActive(paused, true)
    throw error
  }

  const restoreWindowSeconds = resolveRestoreWindowSeconds(deleteResponse)
  const restoreExpiresAt = deleteResponse?.restore_expires_at ?? null
  const result = [...paused] as DeleteWatchlistPausedMonitorsResult
  Object.defineProperties(result, {
    pausedMonitorIds: { value: [...paused], enumerable: false, configurable: true },
    restoreWindowSeconds: { value: restoreWindowSeconds, enumerable: false, configurable: true },
    restoreExpiresAt: { value: restoreExpiresAt, enumerable: false, configurable: true }
  })
  return result
}

/** Explicit object form returning `{ pausedMonitorIds, restoreWindowSeconds, restoreExpiresAt }`. */
export const deleteWatchlistWithUndoInfo = async (
  watchlistId: number
): Promise<DeleteWatchlistResult> => {
  const result = await deleteWatchlistAndPauseMonitors(watchlistId)
  return {
    pausedMonitorIds: [...result],
    restoreWindowSeconds: result.restoreWindowSeconds,
    restoreExpiresAt: result.restoreExpiresAt
  }
}

/** Deleting also archives, so undo puts the earlier status back. */
export const undoDeleteWatchlist = async (
  watchlist: WatchlistContainer,
  pausedMonitorIdsOrResult: number[] | Pick<DeleteWatchlistResult, "pausedMonitorIds">
): Promise<WatchlistContainer> => {
  const pausedMonitorIds = Array.isArray(pausedMonitorIdsOrResult)
    ? pausedMonitorIdsOrResult
    : pausedMonitorIdsOrResult.pausedMonitorIds
  await restoreWatchlist(watchlist.id)
  const restored = await updateWatchlist(watchlist.id, { status: watchlist.status })
  await setMonitorsActive(pausedMonitorIds, true)
  return restored
}
