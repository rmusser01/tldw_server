import { afterEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({ bgRequest: vi.fn(), owner: vi.fn(async (): Promise<{ ownerId: string } | null> => ({ ownerId: "alice" })) }))
vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: mocks.owner
}))
vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.bgRequest(...args)
}))

import { checkWatchlistSourcesNow, triggerWatchlistRun, retryWatchlistRunAudio, retryWatchlistRunDelivery, retryWatchlistBriefingStage } from "@/services/watchlists"

afterEach(() => {
  vi.useRealTimers()
  sessionStorage.clear()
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
  await vi.waitFor(() => expect(mocks.bgRequest).toHaveBeenCalledTimes(1))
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

const sentKey = (index: number) => mocks.bgRequest.mock.calls[index][0].headers?.["Idempotency-Key"]

it("recovers an uncertain run after a reload and starts a new intent after acknowledgement", async () => {
  mocks.bgRequest.mockRejectedValueOnce(new Error("connection lost")).mockResolvedValue({ id: 122 })
  await expect(triggerWatchlistRun(4)).rejects.toThrow("connection lost")
  expect(sentKey(0)).toMatch(/^[a-f0-9-]{36}$/)
  vi.resetModules()
  const reloaded = await import("@/services/watchlists")
  await reloaded.triggerWatchlistRun(4)
  expect(sentKey(1)).toBe(sentKey(0))
  await reloaded.triggerWatchlistRun(4)
  expect(sentKey(2)).not.toBe(sentKey(1))
})

it("isolates uncertain operations by owner, target, retry stage and consent", async () => {
  mocks.bgRequest.mockRejectedValue(new Error("timeout"))
  const attempt = async (confirm = false) => {
    await expect(retryWatchlistBriefingStage(19, "generate_audio", {
      confirm_unknown_delivery_retry: confirm
    })).rejects.toThrow("timeout")
  }
  await attempt()
  mocks.owner.mockResolvedValueOnce({ ownerId: "bob" })
  await attempt()
  await attempt(true)
  await expect(retryWatchlistRunAudio(19)).rejects.toThrow("timeout")
  await expect(retryWatchlistRunDelivery(19)).rejects.toThrow("timeout")
  await expect(triggerWatchlistRun(19)).rejects.toThrow("timeout")
  await attempt()
  expect(sentKey(6)).toBe(sentKey(0))
  expect(new Set([0, 1, 2, 3, 4, 5].map(sentKey)).size).toBe(6)
})

it("allows a corrected request after a definite validation refusal", async () => {
  mocks.bgRequest.mockRejectedValueOnce(Object.assign(new Error("invalid"), { status: 422 }))
    .mockResolvedValue({ id: 2 })
  await expect(triggerWatchlistRun(5)).rejects.toThrow("invalid")
  await triggerWatchlistRun(5)
  expect(sentKey(0)).not.toBe(sentKey(1))
})

it("keeps a pending operation on conflict but releases a refused stage", async () => {
  const refused = (code: string) => Object.assign(new Error(code), { status: 409, details: { detail: { code } } })
  mocks.bgRequest.mockRejectedValueOnce(refused("watchlist_operation_pending"))
    .mockRejectedValueOnce(refused("audio_retry_run_in_progress"))
    .mockResolvedValue({ queued: true })
  await expect(retryWatchlistRunAudio(9)).rejects.toThrow("watchlist_operation_pending")
  await expect(retryWatchlistRunAudio(9)).rejects.toThrow("audio_retry_run_in_progress")
  await retryWatchlistRunAudio(9)
  expect(sentKey(1)).toEqual(sentKey(0))
  expect(sentKey(2)).not.toEqual(sentKey(0))
})

it("does not persist an unidentified owner and supports HTTP-only local installations", async () => {
  const uuid = vi.spyOn(crypto, "randomUUID")
  try {
    Object.defineProperty(crypto, "randomUUID", { configurable: true, value: undefined })
    mocks.owner.mockResolvedValueOnce(null)
    mocks.bgRequest.mockRejectedValueOnce(new Error("offline"))
    await expect(triggerWatchlistRun(41)).rejects.toThrow("offline")
    expect(sentKey(0)).toMatch(/^[a-f0-9-]{32,36}$/)
    expect(sessionStorage.length).toBe(0)
  } finally {
    uuid.mockRestore()
  }
})

it("retains the intent when an audio task was submitted before a superseded update", async () => {
  const failure = Object.assign(new Error("superseded"), {
    status: 409, details: { detail: { code: "audio_retry_superseded" } }
  })
  mocks.bgRequest.mockRejectedValueOnce(failure).mockResolvedValue({ queued: true })
  await expect(retryWatchlistRunAudio(49)).rejects.toThrow("superseded")
  await retryWatchlistRunAudio(49)
  expect(sentKey(1)).toBe(sentKey(0))
})

it("waits for identity before replaying a scoped request", async () => {
  mocks.bgRequest.mockRejectedValueOnce(new Error("lost")).mockResolvedValue({ id: 56 })
  await expect(triggerWatchlistRun(56)).rejects.toThrow("lost")
  mocks.owner.mockResolvedValueOnce(null)
  await expect(triggerWatchlistRun(56)).rejects.toThrow(/account/i)
  expect(mocks.bgRequest).toHaveBeenCalledTimes(1)
  await triggerWatchlistRun(56)
  expect(sentKey(1)).toBe(sentKey(0))
  expect(sessionStorage.length).toBe(0)
})

it("keeps a memory-only key as identity resolves and after a temporary refusal", async () => {
  mocks.owner.mockResolvedValueOnce(null)
  mocks.bgRequest.mockRejectedValueOnce(new Error("lost"))
    .mockRejectedValueOnce(Object.assign(new Error("rate limited"), { status: 429 }))
    .mockResolvedValue({ id: 57 })
  await expect(triggerWatchlistRun(57)).rejects.toThrow("lost")
  await expect(triggerWatchlistRun(57)).rejects.toThrow("rate limited")
  await triggerWatchlistRun(57)
  expect(sentKey(1)).toBe(sentKey(0))
  expect(sentKey(2)).toBe(sentKey(0))
  expect(sessionStorage.length).toBe(0)
})
