import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useCollectionsStore } from "@/store/collections"
import type { Highlight, HighlightColor } from "@/types/collections"
import { HighlightsList } from "../HighlightsList"

const api = vi.hoisted(() => ({
  listHighlightsPage: vi.fn(),
  getReadingList: vi.fn(),
  getHighlights: vi.fn(),
  deleteHighlight: vi.fn()
}))
const owner = { config: { serverUrl: "http://fixture", authMode: "single-user" }, userId: null }
const authority = {
  serverScopeKey: "fixture-owner",
  requestScope: owner,
  verificationState: "ready",
  isCurrent: () => true
}
vi.mock("@/hooks/useChatDraftOwner", () => ({ useChatDraftOwner: () => authority }))
vi.mock("@/hooks/useTldwApiClient", () => ({ useTldwApiClient: () => api }))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))
vi.mock("../HighlightEditor", () => ({
  HighlightEditor: () => <div>Editing selected highlight</div>
}))

const seed = (count: number) =>
  Array.from(
    { length: count },
    (_, idx): Highlight => ({
      id: String(idx + 1),
      item_id: String(1001 + idx),
      item_title: "Article " + (idx + 1),
      quote: "Quote " + (idx + 1),
      note: idx === 20 ? "100%_proof" : "",
      color: idx % 2 === 0 ? "yellow" : "blue",
      state: "active",
      anchor_strategy: "fuzzy_quote",
      created_at: "2026-01-01T00:00:00Z"
    })
  )
const httpError = (status: number) => Object.assign(new Error("HTTP " + status), { status })
let rows: Highlight[]
let client: QueryClient
const open = () =>
  render(
    <QueryClientProvider client={client}>
      <HighlightsList />
    </QueryClientProvider>
  )
const quote = (i: number) => screen.findByText('"Quote ' + i + '"')
const cards = () => Array.from(document.querySelectorAll("blockquote"))
const page = async (n: number) => {
  const link = screen.getByRole("button", { name: `Page ${n}` })
  link.focus()
  await userEvent.keyboard("{Enter}")
}

beforeEach(() => {
  vi.resetAllMocks()
  authority.serverScopeKey = "fixture-owner"
  useCollectionsStore.getState().resetStore()
  rows = seed(21)
  client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: Infinity } } })
  api.listHighlightsPage.mockImplementation(
    async ({
      page,
      size,
      q,
      color
    }: {
      page: number
      size: number
      q?: string
      color?: HighlightColor
    }) => {
      const filtered = rows.filter(
        (row) =>
          (!color || row.color === color) &&
          (!q || (row.quote + " " + row.note).toLowerCase().includes(q.toLowerCase()))
      )
      return {
        items: filtered.slice((page - 1) * size, page * size),
        total: filtered.length,
        page,
        size
      }
    }
  )
  api.getReadingList.mockImplementation(async ({ page, size }: { page: number; size: number }) => ({
    total: rows.length,
    items: rows
      .slice((page - 1) * size, page * size)
      .map((r) => ({ id: r.item_id, title: r.item_title }))
  }))
  api.getHighlights.mockImplementation(async (id: string) => rows.filter((r) => r.item_id === id))
  api.deleteHighlight.mockImplementation(async (id: string) => {
    rows = rows.filter((r) => r.id !== id)
  })
})
afterEach(() => {
  cleanup()
  client.clear()
})

describe("collection-wide highlight pages", () => {
  it.each([40, 401])(
    "loads the visible page with one request in a library of %i articles",
    async (count) => {
      rows = seed(count)
      open()
      await quote(1)
      expect(cards()).toHaveLength(20)
      expect(api.listHighlightsPage).toHaveBeenCalledTimes(1)
      expect(api.getReadingList).not.toHaveBeenCalled()
      expect(api.getHighlights).not.toHaveBeenCalled()
    }
  )

  it("deletes the only row on page two by keyboard and restores the twenty remaining cards", async () => {
    open()
    await quote(1)
    await page(2)
    await quote(21)
    screen.getByRole("button", { name: "Delete" }).focus()
    await userEvent.keyboard("{Enter}")
    const dialog = await screen.findByRole("dialog")
    within(dialog).getByRole("button", { name: "Delete" }).focus()
    await userEvent.keyboard("{Enter}")
    await quote(1)
    expect(api.deleteHighlight.mock.calls.map((call) => call[0])).toEqual(["21"])
    expect(cards()).toHaveLength(20)
    expect(useCollectionsStore.getState().highlightsPage).toBe(1)
    expect(screen.queryByText("No highlights yet")).toBeNull()
    screen.getAllByRole("button", { name: "View Article" })[0].focus()
    await userEvent.keyboard("{Enter}")
    expect(useCollectionsStore.getState().selectedItemId).toBe("1001")
  })

  it("clamps an externally shortened page, then shows the genuine empty state after refresh", async () => {
    rows = seed(42)
    useCollectionsStore.getState().setHighlightsPage(3)
    open()
    await quote(41)
    rows = rows.slice(0, 23)
    await userEvent.click(screen.getByRole("button", { name: "Refresh" }))
    await quote(21)
    expect(cards()).toHaveLength(3)
    expect(useCollectionsStore.getState().highlightsPage).toBe(2)
    rows = []
    await userEvent.click(screen.getByRole("button", { name: "Refresh" }))
    await screen.findByText("No highlights yet")
    expect(useCollectionsStore.getState().highlightsPage).toBe(1)
  })

  it("requests only the settled server filter during typing", async () => {
    open()
    await quote(1)
    await userEvent.type(screen.getByPlaceholderText("Search highlights..."), "100%_proof")
    await waitFor(() => expect(cards()).toHaveLength(1))
    expect(api.listHighlightsPage.mock.calls.map(([params]) => params.q || "")).toEqual([
      "",
      "100%_proof"
    ])
  })

  it("searches the server from page one and groups rows under the correct article", async () => {
    open()
    await quote(1)
    await page(2)
    await quote(21)
    fireEvent.change(screen.getByPlaceholderText("Search highlights..."), {
      target: { value: "100%_proof" }
    })
    await waitFor(() =>
      expect(api.listHighlightsPage.mock.calls.at(-1)?.[0]).toMatchObject({
        page: 1,
        q: "100%_proof"
      })
    )
    act(() => {
      useCollectionsStore.getState().setFilterColor("yellow")
      useCollectionsStore.getState().setHighlightsGroupByItem(true)
    })
    await screen.findByText("Article 21")
    expect(api.listHighlightsPage.mock.calls.at(-1)?.[0]).toMatchObject({
      q: "100%_proof",
      color: "yellow"
    })
    await userEvent.click(screen.getByRole("button", { name: "Edit" }))
    expect(useCollectionsStore.getState().editingHighlight?.id).toBe("21")
  })

  it.each([401, 403, 500])(
    "shows an aggregate %i and offers retry without per-article calls",
    async (status) => {
      api.listHighlightsPage.mockRejectedValueOnce(httpError(status))
      open()
      await screen.findByText("HTTP " + status)
      expect(api.getReadingList).not.toHaveBeenCalled()
      const retry = screen.getByRole("button", { name: "Retry" })
      retry.focus()
      await userEvent.keyboard("{Enter}")
      await quote(1)
    }
  )

  it("retires a pending legacy result before another account can render it", async () => {
    let completePrevious!: (value: Highlight[]) => void
    let oldSignal: AbortSignal | undefined
    rows = seed(1)
    api.listHighlightsPage.mockRejectedValueOnce(httpError(404))
    api.getHighlights.mockImplementationOnce((_id: string, options: { signal: AbortSignal }) => {
      oldSignal = options.signal
      return new Promise<Highlight[]>((resolve) => {
        completePrevious = resolve
      })
    })
    const view = open()
    await waitFor(() => expect(api.getHighlights).toHaveBeenCalledTimes(1))
    const oldRows = rows
    rows = [{ ...rows[0], quote: "Second account" }]
    authority.serverScopeKey = "another-owner"
    view.rerender(
      <QueryClientProvider client={client}>
        <HighlightsList />
      </QueryClientProvider>
    )
    await screen.findByText('"Second account"')
    expect(oldSignal?.aborted).toBe(true)
    await act(async () => {
      completePrevious(oldRows)
    })
    expect(screen.queryByText('"Quote 1"')).toBeNull()
    expect(api.listHighlightsPage).toHaveBeenCalledTimes(2)
  })

  it("keeps an entirely unreadable legacy library retryable without declaring it empty", async () => {
    rows = seed(1)
    api.listHighlightsPage.mockRejectedValueOnce(httpError(404))
    api.getHighlights.mockRejectedValueOnce(httpError(403))
    open()
    const warning = await screen.findByRole("alert")
    expect(warning).toHaveAttribute("data-ds-component", "Alert")
    expect(warning).toHaveTextContent("Some articles could not load their highlights.")
    expect(screen.queryByText("No highlights yet")).toBeNull()

    let finishRetry!: (highlights: Highlight[]) => void
    api.getHighlights.mockImplementationOnce(
      () => new Promise<Highlight[]>((resolve) => { finishRetry = resolve })
    )
    const retry = within(warning).getByRole("button", { name: "Retry" })
    await userEvent.click(retry)
    await waitFor(() => {
      expect(api.getHighlights).toHaveBeenCalledTimes(2)
      expect(retry).toBeDisabled()
      expect(retry).toHaveAttribute("aria-busy", "true")
    })
    await act(async () => finishRetry(rows))
    await quote(1)
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it.each([404, 405])(
    "bounds legacy requests on aggregate %i and retries only a failed article",
    async (status) => {
      rows = seed(401)
      api.listHighlightsPage.mockRejectedValue(httpError(status))
      let active = 0
      let peak = 0
      let denied = true
      api.getHighlights.mockImplementation(async (id: string) => {
        active++
        peak = Math.max(peak, active)
        await new Promise((resolve) => setTimeout(resolve, 0))
        active--
        if (id === "1001" && denied) throw httpError(403)
        return rows.filter((r) => r.item_id === id)
      })
      open()
      await quote(2)
      expect(peak).toBeGreaterThan(0)
      expect(peak).toBeLessThanOrEqual(8)
      expect(api.getHighlights).toHaveBeenCalledTimes(401)
      expect(api.getReadingList).toHaveBeenCalledTimes(3)
      expect(screen.getByRole("alert")).toBeVisible()
      await page(20)
      await quote(401)
      expect(cards()).toHaveLength(20)
      denied = false
      const retry = screen.getByRole("button", { name: "Retry" })
      retry.focus()
      await userEvent.keyboard("{Enter}")
      await waitFor(() => expect(screen.queryByRole("alert")).toBeNull())
      expect(api.getHighlights).toHaveBeenCalledTimes(402)
      expect(api.getHighlights.mock.calls.at(-1)?.[0]).toBe("1001")
      expect(api.getReadingList).toHaveBeenCalledTimes(3)
      expect(api.listHighlightsPage).toHaveBeenCalledTimes(1)
      await page(1)
      await quote(1)
    }
  )
})
