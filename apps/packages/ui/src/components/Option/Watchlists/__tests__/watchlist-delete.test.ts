import { beforeEach, describe, expect, it, vi } from "vitest"
import type { WatchlistContainer } from "@/types/watchlists"
import {
  DEFAULT_WATCHLIST_RESTORE_WINDOW_SECONDS,
  deleteWatchlistAndPauseMonitors,
  deleteWatchlistWithUndoInfo,
  undoDeleteWatchlist
} from "../watchlist-delete"

const api = vi.hoisted(() => ({
  fetchWatchlistJobs: vi.fn(),
  updateWatchlistJob: vi.fn(),
  deleteWatchlist: vi.fn(),
  restoreWatchlist: vi.fn(),
  updateWatchlist: vi.fn()
}))
vi.mock("@/services/watchlists", () => api)

const watchlist = { id: 7, name: "Morning", status: "active" } as WatchlistContainer

describe("deleting a Watchlist", () => {
  beforeEach(() => {
    vi.resetAllMocks()
    api.fetchWatchlistJobs.mockResolvedValue({
      items: [
        { id: 1, active: true },
        { id: 2, active: false },
        { id: 3, active: true }
      ],
      total: 3
    })
    api.updateWatchlistJob.mockResolvedValue({})
    api.deleteWatchlist.mockResolvedValue({ success: true })
  })

  it("pauses its running monitors first, so nothing keeps running out of sight", async () => {
    const paused = await deleteWatchlistAndPauseMonitors(7)

    expect(paused).toEqual([1, 3])
    expect(api.updateWatchlistJob.mock.calls).toEqual([
      [1, { active: false }],
      [3, { active: false }]
    ])
    expect(api.deleteWatchlist).toHaveBeenCalledWith(7)
    expect(api.updateWatchlistJob.mock.invocationCallOrder[1]).toBeLessThan(
      api.deleteWatchlist.mock.invocationCallOrder[0]
    )
  })

  it("reads every page of monitors", async () => {
    api.fetchWatchlistJobs
      .mockResolvedValueOnce({ items: [{ id: 1, active: true }], total: 2 })
      .mockResolvedValueOnce({ items: [{ id: 2, active: true }], total: 2 })

    expect(await deleteWatchlistAndPauseMonitors(7)).toEqual([1, 2])
    expect(api.fetchWatchlistJobs).toHaveBeenLastCalledWith({ watchlist_id: 7, page: 2, size: 200 })
  })

  it("restarts the monitors it paused when the delete fails", async () => {
    api.deleteWatchlist.mockRejectedValue(new Error("offline"))

    await expect(deleteWatchlistAndPauseMonitors(7)).rejects.toThrow("offline")
    expect(api.updateWatchlistJob).toHaveBeenCalledWith(1, { active: true })
    expect(api.updateWatchlistJob).toHaveBeenCalledWith(3, { active: true })
  })

  it("undo restores the Watchlist, its status and its monitors", async () => {
    api.restoreWatchlist.mockResolvedValue({ ...watchlist, status: "archived" })
    api.updateWatchlist.mockResolvedValue(watchlist)

    expect(await undoDeleteWatchlist(watchlist, [1, 3])).toBe(watchlist)
    expect(api.restoreWatchlist).toHaveBeenCalledWith(7)
    expect(api.updateWatchlist).toHaveBeenCalledWith(7, { status: "active" })
    expect(api.updateWatchlistJob.mock.calls).toEqual([
      [1, { active: true }],
      [3, { active: true }]
    ])
  })

  it("aligns restoreWindowSeconds with the backend response and defaults to 10s", async () => {
    const defaultResult = await deleteWatchlistAndPauseMonitors(7)
    expect(defaultResult.restoreWindowSeconds).toBe(DEFAULT_WATCHLIST_RESTORE_WINDOW_SECONDS)
    expect(defaultResult.restoreWindowSeconds).toBe(10)
    expect(defaultResult.pausedMonitorIds).toEqual([1, 3])
    expect(defaultResult.restoreExpiresAt).toBeNull()

    api.deleteWatchlist.mockResolvedValueOnce({
      success: true,
      watchlist_id: 7,
      restore_window_seconds: 12,
      restore_expires_at: "2026-12-05T12:00:12Z"
    })
    const custom = await deleteWatchlistWithUndoInfo(7)
    expect(custom).toEqual({
      pausedMonitorIds: [1, 3],
      restoreWindowSeconds: 12,
      restoreExpiresAt: "2026-12-05T12:00:12Z"
    })

    api.restoreWatchlist.mockResolvedValue({ ...watchlist, status: "archived" })
    api.updateWatchlist.mockResolvedValue(watchlist)
    expect(await undoDeleteWatchlist(watchlist, custom)).toBe(watchlist)
  })
})
