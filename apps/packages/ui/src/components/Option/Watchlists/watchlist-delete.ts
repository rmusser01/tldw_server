import {
  deleteWatchlist,
  fetchWatchlistJobs,
  restoreWatchlist,
  updateWatchlist,
  updateWatchlistJob
} from "@/services/watchlists"
import type { WatchlistContainer, WatchlistJob } from "@/types/watchlists"

const PAGE_SIZE = 200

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
export const deleteWatchlistAndPauseMonitors = async (watchlistId: number): Promise<number[]> => {
  const paused: number[] = []
  try {
    for (const jobId of await fetchActiveMonitorIds(watchlistId)) {
      await updateWatchlistJob(jobId, { active: false })
      paused.push(jobId)
    }
    await deleteWatchlist(watchlistId)
  } catch (error) {
    await setMonitorsActive(paused, true)
    throw error
  }
  return paused
}

/** Deleting also archives, so undo puts the earlier status back. */
export const undoDeleteWatchlist = async (
  watchlist: WatchlistContainer,
  pausedMonitorIds: number[]
): Promise<WatchlistContainer> => {
  await restoreWatchlist(watchlist.id)
  const restored = await updateWatchlist(watchlist.id, { status: watchlist.status })
  await setMonitorsActive(pausedMonitorIds, true)
  return restored
}
