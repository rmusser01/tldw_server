import React from "react"
import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { bgRequest } from "@/services/background-proxy"
import { useConnectionStore } from "@/store/connection"
import { useMediaSearch } from "../useMediaSearch"

vi.mock("@/services/background-proxy", () => ({ bgRequest: vi.fn() }))
vi.mock("@plasmohq/storage", () => ({
  Storage: class {
    get = async () => undefined
    set = async () => undefined
  }
}))

const t = (key: string, options?: Record<string, unknown>) => String(options?.defaultValue ?? key)
const mediaListing = "/api/v1/media/?page=1&results_per_page=20&include_keywords=true"
const mediaPageTwo = "/api/v1/media/?page=2&results_per_page=20&include_keywords=true"
const mediaSearch = "/api/v1/media/search?page=1&results_per_page=20&include_keywords=true"
const notesListing = "/api/v1/notes/?limit=20&offset=0&include_keywords=true"

function mediaPage(title: string, total: number, count = 1) {
  const items = Array.from({ length: count }, (_, index) => ({
    id: index + 1,
    title: `${title} ${index + 1}`
  }))
  return { items, pagination: { total, total_items: total, total_pages: Math.ceil(total / 20) } }
}

function notesPage(title: string, total: number) {
  return {
    items: [{ id: "note", title, content: "note body" }],
    pagination: { limit: 20, offset: 0, total }
  }
}

type Pending = {
  path: string
  signal?: AbortSignal
  resolve: (value: unknown) => void
  reject: (error: Error) => void
}

function mountSearch() {
  const pending: Pending[] = []
  vi.mocked(bgRequest).mockImplementation(
    (request) =>
      new Promise((resolve, reject) => {
        const url = new URL(String(request.path), "http://localhost")
        // Both listing variants return the same page of media rows.
        if (url.pathname === "/api/v1/media/") url.searchParams.delete("include_media_types")
        pending.push({ path: url.pathname + url.search, signal: request.abortSignal, resolve, reject })
      })
  )
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const message = { error: vi.fn(), warning: vi.fn() }
  const { result } = renderHook(() => useMediaSearch({ t, message }), {
    wrapper: ({ children }: React.PropsWithChildren) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    )
  })
  async function take(path: string) {
    await waitFor(() => expect(pending.some((request) => request.path === path)).toBe(true))
    return pending.splice(
      pending.findIndex((request) => request.path === path),
      1
    )[0]
  }
  return { result, take, message }
}

const reply = async (request: Pending, value: unknown) => act(async () => request.resolve(value))
const fail = async (request: Pending) =>
  act(async () => {
    request.reject(
      Object.assign(new Error(`Service unavailable (${request.path})`), { status: 503 })
    )
  })

beforeEach(() => {
  useConnectionStore.setState(({ state }) => ({
    state: { ...state, isConnected: true, serverUrl: "http://fixture.invalid" }
  }))
  vi.clearAllMocks()
})
afterEach(cleanup)

describe("Media Inspector result counts", () => {
  it("returns cached rows with their own total and page count throughout a pending refresh", async () => {
    const { result, take } = mountSearch()
    await reply(await take(mediaListing), mediaPage("Inventory", 401, 20))
    await waitFor(() => expect(result.current.results).toHaveLength(20))
    act(() => result.current.setQuery("focused"))
    await reply(await take(mediaSearch), mediaPage("Focused", 7))
    await waitFor(() => expect(result.current.totalPages).toBe(1))

    act(() => result.current.setQuery(""))
    const refresh = await take(mediaListing)
    expect(result.current.results[0].title).toBe("Inventory 1")
    expect(result.current).toMatchObject({
      mediaTotal: 401,
      notesTotal: 0,
      activeTotalCount: 401,
      totalPages: 21,
      isFetching: true
    })
    await reply(refresh, mediaPage("Updated", 99, 20))
    await waitFor(() => expect(result.current.results[0]?.title).toBe("Updated 1"))
    expect(result.current).toMatchObject({ mediaTotal: 99, activeTotalCount: 99, totalPages: 5 })
    expect(bgRequest).toHaveBeenCalledTimes(3)
  })

  it("clears a failed page's count and returns refreshed rows to navigation and undo callers on retry", async () => {
    const { result, take, message } = mountSearch()
    await reply(await take(mediaListing), mediaPage("Inventory", 99, 20))
    await waitFor(() => expect(result.current.totalPages).toBe(5))
    act(() => result.current.setPage(2))
    await fail(await take(mediaPageTwo))
    await waitFor(() => expect(result.current.isFetching).toBe(false))
    expect(message.error).toHaveBeenCalledWith("Failed to search media")
    expect(result.current).toMatchObject({
      results: [],
      mediaTotal: 0,
      activeTotalCount: 0,
      totalPages: 0
    })

    let retry!: ReturnType<typeof result.current.refetch>
    act(() => {
      retry = result.current.refetch()
    })
    await reply(await take(mediaPageTwo), mediaPage("Recovered", 86, 20))
    const refreshed = await retry
    await waitFor(() => expect(result.current.results[0]?.title).toBe("Recovered 1"))
    expect(result.current).toMatchObject({
      page: 2,
      mediaTotal: 86,
      activeTotalCount: 86,
      totalPages: 5
    })
    expect(refreshed?.data).toEqual(result.current.results)
  })

  it("publishes both source counts with the matching rows, including a partial failure and recovery", async () => {
    const { result, take, message } = mountSearch()
    await reply(await take(mediaListing), mediaPage("Inventory", 99))
    await waitFor(() => expect(result.current.results).toHaveLength(1))
    act(() => result.current.setKinds({ media: true, notes: true }))
    const media = await take(mediaListing)
    await reply(await take(notesListing), notesPage("Notebook", 58))
    expect(result.current).toMatchObject({
      results: [],
      mediaTotal: 0,
      notesTotal: 0,
      activeTotalCount: 0
    })
    await fail(media)
    await waitFor(() => expect(result.current.results[0]?.title).toBe("Notebook"))
    expect(message.error).toHaveBeenCalledWith("Failed to search media")
    expect(result.current).toMatchObject({
      mediaTotal: 0,
      notesTotal: 58,
      combinedTotal: 58,
      totalPages: 3
    })

    act(() => {
      void result.current.refetch()
    })
    const notesRetry = await take(notesListing)
    await reply(await take(mediaListing), mediaPage("Recovered", 43))
    expect(result.current).toMatchObject({ mediaTotal: 0, notesTotal: 58, combinedTotal: 58 })
    await reply(notesRetry, notesPage("Updated note", 61))
    await waitFor(() =>
      expect(result.current.results.map((row) => row.title)).toEqual([
        "Recovered 1",
        "Updated note"
      ])
    )
    expect(result.current).toMatchObject({
      mediaTotal: 43,
      notesTotal: 61,
      combinedTotal: 104,
      totalPages: 6
    })
  })

  it.each(["resolve", "reject"] as const)(
    "ignores a superseded page that later settles via %s after a filter resets page one",
    async (settle) => {
      const { result, take, message } = mountSearch()
      await reply(await take(mediaListing), mediaPage("Inventory", 99))
      await waitFor(() => expect(result.current.totalPages).toBe(5))
      act(() => result.current.setPage(2))
      const stale = await take(mediaPageTwo)
      act(() => result.current.setMediaTypes(["pdf"]))
      await reply(await take(mediaSearch), mediaPage("Filtered", 7))
      await waitFor(() => expect(result.current.results[0]?.title).toBe("Filtered 1"))
      expect(stale.signal?.aborted).toBe(true)
      if (settle === "reject") await fail(stale)
      else await reply(stale, mediaPage("Old", 99))
      expect(result.current.results.map((row) => row.title)).toEqual(["Filtered 1"])
      expect(result.current).toMatchObject({ page: 1, activeTotalCount: 7, totalPages: 1 })
      expect(message.error).not.toHaveBeenCalled()
    }
  )
})
