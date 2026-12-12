import { act, renderHook } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { UseCharacterImportQueueDeps } from "../useCharacterImportQueue"
import { useCharacterImportQueue } from "../useCharacterImportQueue"

const mocks = vi.hoisted(() => ({
  user: 1, verified: true, retry: vi.fn(), upload: vi.fn(),
  clear: undefined as undefined | (() => void)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: { importCharacterFile: mocks.upload } }))
vi.mock("@/hooks/useChatDraftOwner", () => ({
  useVerifiedChatOwner: ({ clearComposer, verifyBrowserPrincipal }: { clearComposer: () => void; verifyBrowserPrincipal: boolean }) => {
    expect(verifyBrowserPrincipal).toBe(true)
    mocks.clear = clearComposer
    const user = mocks.user
    return {
      requestScope: mocks.verified ? { config: { serverUrl: "https://card.test" }, userId: user } : null,
      isCurrent: () => mocks.verified && mocks.user === user,
      retryVerification: mocks.retry
    }
  }
}))

const file = (name: string) => new File([name], name + ".json")
const preview = (card: File) => ({
  id: card.name, file: card, fileName: card.name, format: "json", name: card.name,
  description: "", tagCount: 0, fieldCount: 1, avatarUrl: null, parseError: null
})

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>(done => { resolve = done })
  return { resolve, promise }
}

function openQueue() {
  const notification = { error: vi.fn(), warning: vi.fn(), success: vi.fn() }
  const invalidateQueries = vi.fn()
  const parse = vi.fn(async (card: File) => preview(card))
  const deps = {
    notification: notification as unknown as UseCharacterImportQueueDeps["notification"],
    qc: { invalidateQueries } as unknown as UseCharacterImportQueueDeps["qc"],
    parseCharacterImportPreview: parse,
    t: (key: string, opts?: Record<string, unknown>) => String(opts?.defaultValue ?? key)
  }
  const hook = renderHook(() => useCharacterImportQueue(deps))
  const choose = (...cards: File[]) => act(async () => { await hook.result.current.handleImportUpload(cards[0], cards) })
  const switchAccount = () => {
    act(() => { mocks.user++; mocks.clear?.() })
    hook.rerender()
  }
  return { ...hook, choose, switchAccount, parse, notification, invalidateQueries }
}

beforeEach(() => {
  vi.resetAllMocks()
  mocks.upload.mockResolvedValue({ success: true })
  mocks.verified = true
  mocks.user = 1
  mocks.clear = undefined
})

describe("card import queue account ownership", () => {
  it("discards a late preview when the account changes during parsing", async () => {
    const q = openQueue()
    const work = deferred<ReturnType<typeof preview>>()
    const card = file("Private")
    q.parse.mockImplementationOnce(() => work.promise)
    let pending!: Promise<unknown>
    act(() => { pending = q.result.current.handleImportUpload(card, [card]) })
    q.switchAccount()
    await act(async () => { work.resolve(preview(card)); await pending })
    expect(q.result.current.importPreviewOpen).toBe(false)
    expect(q.result.current.importPreviewItems).toHaveLength(0)
    expect(mocks.upload).not.toHaveBeenCalled()
  })

  it("discards the old review and blocks a stale confirmation after the new account opens its own file", async () => {
    const q = openQueue()
    const first = file("First")
    const second = file("Second")
    await q.choose(first)
    const staleConfirm = q.result.current.handleConfirmImportPreview
    q.switchAccount()
    expect(q.result.current.importPreviewItems).toHaveLength(0)
    await q.choose(second)
    await act(async () => { await staleConfirm() })
    expect(mocks.upload).not.toHaveBeenCalled()
    await act(async () => { await q.result.current.handleConfirmImportPreview() })
    expect(mocks.upload).toHaveBeenCalledWith(second, expect.objectContaining({
      requestScope: expect.objectContaining({ userId: 2 }), signal: expect.any(AbortSignal)
    }))
  })

  it("aborts the active request, skips remaining files and suppresses late progress after an account switch", async () => {
    const q = openQueue()
    const work = deferred<{ success: boolean }>()
    const first = file("First")
    const second = file("Second")
    mocks.upload.mockImplementationOnce(() => work.promise)
    await q.choose(first, second)
    let pending!: Promise<void>
    act(() => { pending = q.result.current.handleConfirmImportPreview() })
    expect(mocks.upload).toHaveBeenCalledTimes(1)
    const options = mocks.upload.mock.calls[0][1]
    q.switchAccount()
    await act(async () => { work.resolve({ success: true }); await pending })
    expect(options.requestScope?.userId).toBe(1)
    expect(options.signal?.aborted).toBe(true)
    expect(mocks.upload).toHaveBeenCalledTimes(1)
    expect(q.notification.success).not.toHaveBeenCalled()
    expect(q.invalidateQueries).not.toHaveBeenCalled()
  })

  it("retries within the reviewed owner and rejects a retired retry", async () => {
    const q = openQueue()
    const card = file("Failed")
    mocks.upload.mockRejectedValue(new Error("failed"))
    await q.choose(card)
    await act(async () => { await q.result.current.handleConfirmImportPreview() })
    await act(async () => { await q.result.current.handleRetryFailedImportPreview() })
    const staleRetry = q.result.current.handleRetryFailedImportPreview
    q.switchAccount()
    await act(async () => { await staleRetry() })
    expect(mocks.upload).toHaveBeenCalledTimes(2)
    expect(mocks.upload.mock.calls.map(([, opts]) => opts.requestScope?.userId)).toEqual([1, 1])
  })

  it("requests account verification before reading files", async () => {
    mocks.verified = false
    const q = openQueue()
    await q.choose(file("Unowned"))
    expect(q.parse).not.toHaveBeenCalled()
    expect(q.result.current.importPreviewOpen).toBe(false)
    expect(mocks.retry).toHaveBeenCalled()
    expect(q.notification.warning).toHaveBeenCalled()
  })
})
