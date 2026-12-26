import { useQuery } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { AccountQueryClientProvider } from "@/components/Common/AccountQueryClientProvider"
import { getQueryClient } from "../query-client"

vi.mock("wxt/browser", () => ({ browser: { runtime: { id: null } } }))

const models = vi.hoisted(() => ({
  getConfig: vi.fn(),
  getChatModels: vi.fn(),
  getCachedChatModels: vi.fn(),
  clearCache: vi.fn(),
  subscribeInvalidation: vi.fn()
}))
vi.mock("@/services/tldw", () => ({
  tldwClient: { getConfig: (...args: unknown[]) => models.getConfig(...args) },
  tldwModels: {
    getChatModels: (...args: unknown[]) => models.getChatModels(...args),
    getCachedChatModels: (...args: unknown[]) => models.getCachedChatModels(...args),
    clearCache: (...args: unknown[]) => models.clearCache(...args),
    subscribeInvalidation: (...args: unknown[]) => models.subscribeInvalidation(...args)
  }
}))
vi.mock("@/services/app", () => ({ setNoOfRetrievedDocs: vi.fn(), setTotalFilePerKB: vi.fn() }))

const readiness = [
  {
    key: "playground:providersStatus",
    old: { any_configured: true, providers: [{ name: "openai", configured: true }] },
    current: { any_configured: false, providers: [{ name: "openai", configured: false }] }
  },
  {
    key: "playground:chatModels",
    old: [{ model: "old-server-model", provider: "openai", is_configured: true }],
    current: []
  }
]
const boundaries = [
  ["server", "tldw:config-updated", { authorityChanged: true }],
  ["account", "tldw:auth-principal-changed", { kind: "logout" }],
  ["credentials", "tldw:auth-credentials-changed", {}]
] as const

afterEach(() => getQueryClient().clear())

describe("shared Chat readiness query cache", () => {
  for (const { key, old, current } of readiness) {
    it.each(boundaries)("retires cached " + key + " on a %s boundary", async (_kind, event, detail) => {
      const client = getQueryClient()
      const queryKey = [key]
      const queryFn = vi.fn().mockResolvedValueOnce(old).mockResolvedValueOnce(current)
      await client.fetchQuery({ queryKey, queryFn, staleTime: 60_000 })

      window.dispatchEvent(new CustomEvent(event, { detail }))

      expect(client.getQueryData(queryKey)).toBeUndefined()
      expect(await getQueryClient().fetchQuery({ queryKey, queryFn, staleTime: 60_000 })).toEqual(current)
    })

    it("keeps cached " + key + " after a same-authority update", async () => {
      const client = getQueryClient()
      const queryKey = [key]
      const queryFn = vi.fn().mockResolvedValue(old)
      await client.fetchQuery({ queryKey, queryFn, staleTime: 60_000 })

      window.dispatchEvent(new CustomEvent("tldw:config-updated", {
        detail: { authorityChanged: false }
      }))

      expect(await client.fetchQuery({ queryKey, queryFn, staleTime: 60_000 })).toEqual(old)
      expect(queryFn).toHaveBeenCalledTimes(1)
    })
  }

  it("refreshes mounted readiness and rejects publication from a retired pending query", async () => {
    const { key, old, current } = readiness[0]
    let release!: (value: unknown) => void
    const held = new Promise(resolve => { release = resolve })
    const queryFn = vi.fn().mockReturnValueOnce(held).mockResolvedValue(current)
    const { result, unmount } = renderHook(() => useQuery({
      queryKey: [key], queryFn, staleTime: 60_000, retry: false
    }), { wrapper: AccountQueryClientProvider })
    try {
      act(() => { window.dispatchEvent(new CustomEvent("tldw:config-updated", {
        detail: { authorityChanged: true }
      })) })
      await waitFor(() => expect(result.current.data).toEqual(current))
      release(old)
      await held
      await Promise.resolve()
      expect(result.current.data).toEqual(current)
      expect(queryFn).toHaveBeenCalledTimes(2)
    } finally {
      release(old)
      unmount()
    }
  })

  it("rejects publication from a held read across a first-connection boundary", async () => {
    const { key, old, current } = readiness[0]
    const queryClient = getQueryClient()
    let release!: (value: unknown) => void
    const held = new Promise(resolve => { release = resolve })
    const queryFn = vi.fn().mockReturnValueOnce(held).mockResolvedValue(current)
    const shown: unknown[] = []
    const { result, unmount } = renderHook(() => {
      const query = useQuery({ queryKey: [key], queryFn, staleTime: 60_000, retry: false })
      shown.push(query.data)
      return query
    }, { wrapper: AccountQueryClientProvider })
    try {
      act(() => { window.dispatchEvent(new CustomEvent("tldw:config-updated", {
        detail: { authorityChanged: true, firstConnection: true }
      })) })
      await waitFor(() => expect(result.current.data).toEqual(current))
      release(old)
      await held
      await Promise.resolve()
      expect(result.current.data).toEqual(current)
      expect(queryFn).toHaveBeenCalledTimes(2)
      expect(shown).not.toContainEqual(old)
      expect(getQueryClient()).toBe(queryClient)
    } finally {
      release(old)
      unmount()
    }
  })

  it("preserves unrelated data on ordinary updates and releases it when its owner signs out", () => {
    const key = ["serverChatHistory", "existing-owner"]
    getQueryClient().setQueryData(key, [{ id: "owned-chat" }])
    window.dispatchEvent(new CustomEvent("tldw:config-updated", { detail: { authorityChanged: false } }))
    expect(getQueryClient().getQueryData(key)).toEqual([{ id: "owned-chat" }])
    window.dispatchEvent(new CustomEvent("tldw:auth-principal-changed", {
      detail: { kind: "logout" }
    }))
    expect(getQueryClient().getQueryData(key)).toBeUndefined()
  })

  it("refreshes the real model service after later connection listeners retire its cache", async () => {
    models.getConfig.mockResolvedValue({
      serverUrl: "http://127.0.0.1:19999", authMode: "single-user", apiKey: "test-key"
    })
    models.getChatModels.mockResolvedValueOnce([
      { id: "old", name: "Old", provider: "openai", type: "chat" }
    ]).mockResolvedValue([
      { id: "current", name: "Current", provider: "openai", type: "chat" }
    ])
    models.getCachedChatModels.mockResolvedValue([])
    let notify: ((token: string) => void) | undefined
    let revision = 0
    models.subscribeInvalidation.mockImplementation((listener: (token: string) => void) => {
      notify = listener
      return () => undefined
    })
    models.clearCache.mockImplementation(async () => { notify?.("models-" + ++revision) })
    // The shared client listener is already installed; load the actual model service afterward.
    const { fetchChatModels } = await import("@/services/tldw-server")
    const { result, unmount } = renderHook(() => useQuery({
      queryKey: ["playground:chatModels"],
      queryFn: () => fetchChatModels({ returnEmpty: true }),
      staleTime: 60_000,
      retry: false
    }), { wrapper: AccountQueryClientProvider })
    try {
      await waitFor(() => expect(result.current.data).toEqual([
        expect.objectContaining({ model: "tldw:old" })
      ]))
      act(() => { window.dispatchEvent(new CustomEvent("tldw:config-updated", {
        detail: { authorityChanged: true }
      })) })
      await waitFor(() => expect(result.current.data).toEqual([
        expect.objectContaining({ model: "tldw:current" })
      ]))
    } finally {
      unmount()
    }
  })
})
