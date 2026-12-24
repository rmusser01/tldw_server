import { afterEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({ bgRequest: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))

import { checkWatchlistSourcesNow, triggerWatchlistRun, retryWatchlistRunAudio, retryWatchlistRunDelivery, retryWatchlistBriefingStage } from "@/services/watchlists"

afterEach(() => {
  vi.useRealTimers()
  vi.clearAllMocks()
})

describe("Watchlist synchronous worker requests", () => {
  it.each([
    ["Check Now", () => checkWatchlistSourcesNow([7])],
    ["Run Now", () => triggerWatchlistRun(9)]
  ] as const)("%s can finish after the generic ten-second request budget", async (_name, action) => {
    vi.useFakeTimers()
    const response = { id: 12, status: "succeeded" }
    mocks.bgRequest.mockImplementation(({ timeoutMs = 10000 }: { timeoutMs?: number }) =>
      new Promise((resolve, reject) => {
        const abort = setTimeout(() => reject(new Error("request timeout")), timeoutMs)
        setTimeout(() => { clearTimeout(abort); resolve(response) }, 18000)
      })
    )
    let settled = false
    const pending = action().then(
      value => { settled = true; return { value } },
      error => { settled = true; return { error } }
    )
    await vi.advanceTimersByTimeAsync(10001)
    expect(settled).toBe(false)
    await vi.advanceTimersByTimeAsync(8000)
    expect(await pending).toEqual({ value: response })
    expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
    expect(mocks.bgRequest).toHaveBeenCalledWith(expect.objectContaining({ timeoutMs: 600000 }))
  })
})

it.each([
  () => triggerWatchlistRun(17),
  () => retryWatchlistRunAudio(17),
  () => retryWatchlistRunDelivery(17),
  () => retryWatchlistBriefingStage(17, "generate_audio")
])("coalesces duplicate submissions until the original settles %#", async action => {
  let finish!: () => void
  mocks.bgRequest.mockReturnValue(new Promise<void>(resolve => { finish = resolve }))
  const first = action()
  const repeat = action()
  expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
  finish()
  await Promise.all([first, repeat])
  await action()
  expect(mocks.bgRequest).toHaveBeenCalledTimes(2)
})

it("releases the pending action on failure and keeps other monitor IDs independent", async () => {
  mocks.bgRequest.mockRejectedValueOnce(new Error("offline")).mockResolvedValue({ id: 13 })
  const first = triggerWatchlistRun(1)
  const second = triggerWatchlistRun(2)
  await expect(first).rejects.toThrow("offline")
  await expect(second).resolves.toEqual({ id: 13 })
  await expect(triggerWatchlistRun(1)).resolves.toEqual({ id: 13 })
  expect(mocks.bgRequest).toHaveBeenCalledTimes(3)
})
