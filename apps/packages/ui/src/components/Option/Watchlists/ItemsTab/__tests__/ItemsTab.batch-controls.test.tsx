// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi, type Mock } from "vitest"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import watchlistsEn from "@/assets/locale/en/watchlists.json"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { ItemsTab } from "../ItemsTab"
import { useWatchlistsStore } from "@/store/watchlists"
import type { ScrapedItem } from "@/types/watchlists"
import {
  ITEMS_PAGE_SIZE_STORAGE_KEY,
  ITEMS_SORT_MODE_STORAGE_KEY,
  ITEMS_VIEW_PRESETS_STORAGE_KEY
} from "../items-utils"

const serviceMocks = vi.hoisted(() => ({
  batchDeleteScrapedItems: vi.fn(),
  batchUpdateScrapedItems: vi.fn(),
  checkWatchlistSourcesNow: vi.fn(),
  createWatchlistItemView: vi.fn(),
  createWatchlistOutput: vi.fn(),
  deleteWatchlistItemView: vi.fn(),
  fetchScrapedItemSmartCounts: vi.fn(),
  fetchWatchlistItemViews: vi.fn(),
  fetchWatchlistSources: vi.fn(),
  fetchWatchlistRuns: vi.fn(),
  fetchScrapedItems: vi.fn(),
  restoreScrapedItems: vi.fn(),
  updateWatchlistItemView: vi.fn(),
  updateScrapedItem: vi.fn()
}))

const accountBoundaryMock = vi.hoisted(() => ({
  generation: 1,
  listeners: new Set<() => void>()
}))

const uiMocks = vi.hoisted(() => ({
  modalConfirm: vi.fn(),
  messageSuccess: vi.fn(),
  messageInfo: vi.fn(),
  messageWarning: vi.fn(),
  messageError: vi.fn(),
  showUndoNotification: vi.fn()
}))

const interpolate = (template: string, values?: Record<string, unknown>) => {
  if (!values) return template
  return template.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
    const value = values[token]
    return value == null ? "" : String(value)
  })
}

const stableTranslate = (
  key: string,
  fallbackOrOptions?: string | { defaultValue?: string },
  maybeOptions?: Record<string, unknown>
) => {
  if (maybeOptions?.count === 1) {
    const singular = `${key.replace(/^watchlists:/, "")}_one`
      .split(".")
      .reduce<unknown>((node, part) => (node as Record<string, unknown> | undefined)?.[part], watchlistsEn)
    if (typeof singular === "string") return interpolate(singular, maybeOptions)
  }
  if (typeof fallbackOrOptions === "string") {
    return interpolate(fallbackOrOptions, maybeOptions)
  }
  if (fallbackOrOptions && typeof fallbackOrOptions === "object") {
    const maybeDefault = fallbackOrOptions.defaultValue
    if (typeof maybeDefault === "string") {
      return interpolate(maybeDefault, maybeOptions)
    }
  }
  return key
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: stableTranslate
  })
}))

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  const mockedModal = Object.assign(actual.Modal, {
    confirm: (config: Record<string, unknown>) => uiMocks.modalConfirm(config),
    useModal: () => [
      {
        confirm: (config: Record<string, unknown>) => uiMocks.modalConfirm(config)
      },
      null
    ]
  })
  return {
    ...actual,
    Modal: mockedModal,
    message: {
      success: (...args: unknown[]) => uiMocks.messageSuccess(...args),
      info: (...args: unknown[]) => uiMocks.messageInfo(...args),
      warning: (...args: unknown[]) => uiMocks.messageWarning(...args),
      error: (...args: unknown[]) => uiMocks.messageError(...args)
    }
  }
})

vi.mock("@/services/watchlists-account-boundary", () => ({
  getWatchlistsAccountGeneration: () => accountBoundaryMock.generation,
  watchWatchlistsAccountChanges: (listener: () => void) => {
    accountBoundaryMock.listeners.add(listener)
    return () => {
      accountBoundaryMock.listeners.delete(listener)
    }
  }
}))

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({
    showUndoNotification: (...args: unknown[]) => uiMocks.showUndoNotification(...args)
  })
}))

vi.mock("@/services/watchlists", () => ({
  batchDeleteScrapedItems: (...args: unknown[]) => serviceMocks.batchDeleteScrapedItems(...args),
  batchUpdateScrapedItems: async (...args: unknown[]) => {
    const result = await serviceMocks.batchUpdateScrapedItems(...args)
    for (const id of result.changed_ids ?? []) {
      itemUpdates.set(id, { ...itemUpdates.get(id), reviewed: true })
    }
    return result
  },
  checkWatchlistSourcesNow: (...args: unknown[]) => serviceMocks.checkWatchlistSourcesNow(...args),
  createWatchlistItemView: (...args: unknown[]) =>
    serviceMocks.createWatchlistItemView(...args),
  createWatchlistOutput: (...args: unknown[]) => serviceMocks.createWatchlistOutput(...args),
  deleteWatchlistItemView: (...args: unknown[]) =>
    serviceMocks.deleteWatchlistItemView(...args),
  fetchScrapedItemSmartCounts: (...args: unknown[]) =>
    serviceMocks.fetchScrapedItemSmartCounts(...args),
  fetchWatchlistItemViews: (...args: unknown[]) =>
    serviceMocks.fetchWatchlistItemViews(...args),
  fetchWatchlistJobs: async () => ({ items: [] }),
  fetchWatchlistTemplates: async () => ({ items: [] }),
  fetchWatchlists: async () => ({ items: [] }),
  fetchWatchlistSources: (...args: unknown[]) => serviceMocks.fetchWatchlistSources(...args),
  fetchWatchlistRuns: (...args: unknown[]) => serviceMocks.fetchWatchlistRuns(...args),
  fetchScrapedItems: (...args: unknown[]) => serviceMocks.fetchScrapedItems(...args),
  restoreScrapedItems: (...args: unknown[]) => serviceMocks.restoreScrapedItems(...args),
  updateWatchlistItemView: (...args: unknown[]) =>
    serviceMocks.updateWatchlistItemView(...args),
  updateScrapedItem: async (id: number, updates: Partial<ScrapedItem>) => {
    const result = await serviceMocks.updateScrapedItem(id, updates)
    itemUpdates.set(id, { ...itemUpdates.get(id), ...updates })
    return result
  }
}))

const itemUpdates = new Map<number, Partial<ScrapedItem>>()

const makeItems = (): ScrapedItem[] => ([
  {
    id: 101,
    run_id: 1,
    job_id: 1,
    source_id: 1,
    url: "https://example.com/one",
    title: "Item One",
    summary: "Summary one",
    tags: ["tech"],
    status: "ingested",
    reviewed: false,
    queued_for_briefing: false,
    created_at: "2026-02-18T08:00:00Z",
    published_at: "2026-02-18T08:00:00Z"
  },
  {
    id: 102,
    run_id: 1,
    job_id: 1,
    source_id: 1,
    url: "https://example.com/two",
    title: "Item Two",
    summary: "Summary two",
    tags: ["tech"],
    status: "ingested",
    reviewed: false,
    queued_for_briefing: false,
    created_at: "2026-02-18T08:10:00Z",
    published_at: "2026-02-18T08:10:00Z"
  },
  {
    id: 103,
    run_id: 1,
    job_id: 1,
    source_id: 1,
    url: "https://example.com/three",
    title: "Item Three",
    summary: "Summary three",
    tags: ["tech"],
    status: "ingested",
    reviewed: true,
    queued_for_briefing: false,
    created_at: "2026-02-18T08:20:00Z",
    published_at: "2026-02-18T08:20:00Z"
  }
])

const createDeferred = <TValue,>() => {
  let resolve!: (value: TValue | PromiseLike<TValue>) => void
  const promise = new Promise<TValue>((res) => {
    resolve = res
  })
  return { promise, resolve }
}

const setupFetchScrapedItemsMock = (listItems = makeItems()) => {
  ;(serviceMocks.fetchScrapedItems as Mock).mockImplementation(async (params?: Record<string, unknown>) => {
    const filteredItems = listItems.map((item) => ({ ...item, ...itemUpdates.get(item.id) })).filter((item) => {
      if (
        typeof params?.run_id === "number" &&
        Number.isInteger(params.run_id) &&
        item.run_id !== Number(params.run_id)
      ) {
        return false
      }
      if (
        typeof params?.reviewed === "boolean" &&
        item.reviewed !== params.reviewed
      ) {
        return false
      }
      if (
        typeof params?.status === "string" &&
        params.status.length > 0 &&
        item.status !== params.status
      ) {
        return false
      }
      if (
        typeof params?.queued_for_briefing === "boolean" &&
        Boolean(item.queued_for_briefing) !== params.queued_for_briefing
      ) {
        return false
      }
      return true
    })

    const page = Number(params?.page || 1)
    const pageSize = Number(params?.size || 25)
    if (pageSize === 1) {
      return {
        items: [],
        total: filteredItems.length,
        page,
        size: 1,
        has_more: false
      }
    }

    const start = (page - 1) * pageSize
    const pageItems = filteredItems.slice(start, start + pageSize)
    return {
      items: pageItems,
      total: filteredItems.length,
      page,
      size: pageSize,
      has_more: start + pageSize < filteredItems.length
    }
  })
}

const expectAllFilteredBatchPayload = (expectedScope: Record<string, unknown>) => {
  const countPayload = [...serviceMocks.fetchScrapedItems.mock.calls]
    .reverse()
    .find(([params]) => {
      const request = params as Record<string, unknown> | undefined
      return request?.page === 1 && request?.size === 1
    })?.[0] as Record<string, unknown> | undefined
  const payload = serviceMocks.batchUpdateScrapedItems.mock.calls.at(-1)?.[0] as {
    watchlist_id?: number
    reviewed?: boolean
    scope?: Record<string, unknown>
  }
  expect(countPayload).toEqual(expect.objectContaining({
    watchlist_id: 42,
    ...expectedScope
  }))
  expect(payload).toMatchObject({
    watchlist_id: 42,
    reviewed: true
  })
  expect(payload.scope).toEqual(expect.objectContaining(expectedScope))
  expect(payload.scope).not.toHaveProperty("watchlist_id")
}

describe("ItemsTab batch throughput controls", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    accountBoundaryMock.generation = 1
    accountBoundaryMock.listeners.clear()
    itemUpdates.clear()
    window.localStorage.clear()
    useWatchlistsStore.getState().resetStore()
    useWatchlistsStore.getState().setSelectedWatchlistId(42)
    ;(serviceMocks.fetchScrapedItemSmartCounts as Mock).mockResolvedValue({
      all: 3,
      today: 3,
      today_unread: 2,
      unread: 2,
      reviewed: 1,
      queued: 0
    })

    serviceMocks.fetchWatchlistItemViews.mockResolvedValue({ items: [] })
    serviceMocks.createWatchlistItemView.mockImplementation(
      async (_watchlistId: number, payload: Record<string, unknown>) => ({
        id: 501,
        watchlist_id: 42,
        created_at: "2026-02-18T08:00:00Z",
        updated_at: "2026-02-18T08:00:00Z",
        ...payload
      })
    )
    serviceMocks.updateWatchlistItemView.mockImplementation(
      async (_watchlistId: number, viewId: number, payload: Record<string, unknown>) => ({
        id: viewId,
        watchlist_id: 42,
        name: "Updated server view",
        filters: {},
        sort: "published_desc",
        is_default: false,
        created_at: "2026-02-18T08:00:00Z",
        updated_at: "2026-02-18T08:05:00Z",
        ...payload
      })
    )
    serviceMocks.deleteWatchlistItemView.mockResolvedValue(undefined)
    serviceMocks.batchUpdateScrapedItems.mockImplementation(async (payload: Record<string, unknown>) => {
      const explicitIds = Array.isArray(payload.item_ids)
        ? payload.item_ids.map((id) => Number(id))
        : null
      const changedIds = explicitIds || [101, 102]
      return {
        matched: changedIds.length,
        changed: changedIds.length,
        unchanged: 0,
        failed: 0,
        matched_ids: changedIds,
        changed_ids: changedIds,
        unchanged_ids: [],
        failed_ids: [],
        capped: false,
        exhausted: true,
        limit: Number(payload.limit || 10000)
      }
    })

    if (!window.matchMedia) {
      Object.defineProperty(window, "matchMedia", {
        writable: true,
        value: vi.fn().mockImplementation((query: string) => ({
          matches: false,
          media: query,
          onchange: null,
          addListener: vi.fn(),
          removeListener: vi.fn(),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
          dispatchEvent: vi.fn()
        }))
      })
    }

    serviceMocks.fetchWatchlistSources.mockResolvedValue({
      items: [
        {
          id: 1,
          name: "Tech Daily",
          url: "https://example.com/rss.xml",
          source_type: "rss",
          active: true,
          tags: ["tech"],
          created_at: "2026-02-18T07:00:00Z",
          updated_at: "2026-02-18T07:00:00Z",
          last_scraped_at: "2026-02-18T08:00:00Z",
          status: "healthy"
        }
      ],
      total: 1,
      page: 1,
      size: 200,
      has_more: false
    })

    serviceMocks.fetchWatchlistRuns.mockResolvedValue({
      items: [
        {
          id: 1,
          job_id: 1,
          status: "completed",
          started_at: "2026-02-18T08:00:00Z",
          finished_at: "2026-02-18T08:10:00Z",
          stats: { items_found: 3, items_ingested: 2, items_filtered: 1 }
        }
      ],
      total: 1,
      page: 1,
      size: 200,
      has_more: false
    })

    serviceMocks.checkWatchlistSourcesNow.mockResolvedValue({
      items: [],
      total: 1,
      success: 1,
      failed: 0,
      ingested: 0
    })
    serviceMocks.batchDeleteScrapedItems.mockResolvedValue({
      dry_run: false,
      matched: 0,
      deletable: 0,
      deleted_count: 0,
      skipped_queued_count: 0,
      deleted_ids: [],
      capped: false,
      limit: 10000
    })
    serviceMocks.restoreScrapedItems.mockResolvedValue({
      restored_count: 1,
      restored_ids: [101],
      expired_ids: []
    })

    setupFetchScrapedItemsMock()
    serviceMocks.updateScrapedItem.mockImplementation(async (itemId: number) => ({
      id: itemId,
      reviewed: true
    }))
    serviceMocks.createWatchlistOutput.mockResolvedValue({ id: 9001, run_id: 1 })

    uiMocks.modalConfirm.mockImplementation((config: Record<string, unknown>) => {
      const onOk = config?.onOk
      if (typeof onOk === "function") {
        return Promise.resolve(onOk())
      }
      return undefined
    })
  })

  it("shows selection bar automatically when selection exists and applies small batches immediately with Undo", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Unread")
    expect(screen.getByTestId("watchlists-item-row-review-state-103")).toHaveTextContent("Read")

    expect(screen.queryByTestId("watchlists-items-selection-bar")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    expect(screen.getByTestId("watchlists-items-batch-scope-summary")).toHaveTextContent(
      "Selected: 1 unread"
    )
    const markSelectedButton = screen.getByTestId("watchlists-items-mark-selected")
    expect(markSelectedButton).not.toBeDisabled()
    expect(screen.getByTestId("watchlists-items-selected-count")).toHaveTextContent("1 selected")

    fireEvent.click(markSelectedButton)

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalledWith({
        watchlist_id: 42,
        item_ids: [101],
        reviewed: true
      })
    })
    expect(uiMocks.modalConfirm).not.toHaveBeenCalled()
    expect(serviceMocks.updateScrapedItem).not.toHaveBeenCalled()
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith("Marked 1 selected update as read.")
    expect(screen.getByTestId("watchlists-items-undo-bar")).toBeInTheDocument()
  })

  it("respects persisted page-size, supports mark-page immediately without blocking modal, and persists changed size", async () => {
    window.localStorage.setItem(ITEMS_PAGE_SIZE_STORAGE_KEY, "50")
    render(<ItemsTab />)

    await screen.findByTestId("watchlists-item-row-101")

    expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
      expect.objectContaining({
        page: 1,
        size: 50
      }),
      expect.any(AbortSignal)
    )

    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalledWith({
        watchlist_id: 42,
        item_ids: [101, 102],
        reviewed: true
      })
    })
    expect(uiMocks.modalConfirm).not.toHaveBeenCalled()
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith(
      "Marked 2 updates on this page as read."
    )

    const pageSizeSelect = screen.getByTestId("watchlists-items-page-size-select")
    fireEvent.mouseDown(pageSizeSelect)
    fireEvent.click(await screen.findByText("20 / page"))

    await waitFor(() => {
      expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
        expect.objectContaining({
          page: 1,
          size: 20
        }),
        expect.any(AbortSignal)
      )
    })

    expect(window.localStorage.getItem(ITEMS_PAGE_SIZE_STORAGE_KEY)).toBe("20")
  })

  it("supports all-filtered batch scope and applies unread-only updates immediately for small counts", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalled()
    })
    expect(uiMocks.modalConfirm).not.toHaveBeenCalled()
    expectAllFilteredBatchPayload({ reviewed: false })
    expect(serviceMocks.updateScrapedItem).not.toHaveBeenCalled()
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith(
      "Marked 2 all filtered updates as read."
    )
  })

  it("shows batch progress state while updates are running and keeps terminal summary visible", async () => {
    const pendingBatch = createDeferred<{
      matched: number
      changed: number
      unchanged: number
      failed: number
      matched_ids: number[]
      changed_ids: number[]
      unchanged_ids: number[]
      failed_ids: number[]
      capped: boolean
      exhausted: boolean
      limit: number
    }>()
    serviceMocks.batchUpdateScrapedItems.mockReturnValue(pendingBatch.promise)

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-progress")).toBeInTheDocument()
      expect(screen.getByTestId("watchlists-items-batch-progress-count")).toHaveTextContent("0 / 2")
    })

    pendingBatch.resolve({
      matched: 2,
      changed: 2,
      unchanged: 0,
      failed: 0,
      matched_ids: [101, 102],
      changed_ids: [101, 102],
      unchanged_ids: [],
      failed_ids: [],
      capped: false,
      exhausted: true,
      limit: 10000
    })

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-progress-count")).toHaveTextContent("2 / 2")
      expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
        "Batch review complete: 2 succeeded, 0 failed."
      )
    })
  })

  it("supports server saved view save, apply, and delete", async () => {
    serviceMocks.fetchWatchlistItemViews.mockResolvedValue({
      items: [
        {
          id: 77,
          watchlist_id: 42,
          name: "Server unread CVEs",
          filters: { smart_filter: "unread", q: "CVE" },
          sort: "unread_first",
          is_default: false,
          created_at: "2026-02-18T08:00:00Z",
          updated_at: "2026-02-18T08:00:00Z"
        }
      ]
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-reviewed"))
    await waitFor(() => {
      expect(useWatchlistsStore.getState().itemsSmartFilter).toBe("reviewed")
    })

    const sortSelect = screen.getByTestId("watchlists-items-sort-select")
    fireEvent.mouseDown(sortSelect)
    fireEvent.click(await screen.findByText("Unread first"))

    const searchInput = screen.getByPlaceholderText("Search updates...")
    fireEvent.change(searchInput, { target: { value: "alpha" } })

    fireEvent.click(screen.getByTestId("watchlists-items-view-save"))
    const nameInput = await screen.findByTestId("watchlists-items-view-name-input")
    fireEvent.change(nameInput, { target: { value: "Triage Alpha" } })
    const saveButtons = screen.getAllByRole("button", { name: "Save view" })
    fireEvent.click(saveButtons[saveButtons.length - 1])

    await waitFor(() => {
      expect(serviceMocks.createWatchlistItemView).toHaveBeenCalledWith(42, {
        name: "Triage Alpha",
        filters: {
          smart_filter: "reviewed",
          q: "alpha"
        },
        sort: "unread_first",
        is_default: false
      })
    })

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-all"))
    await waitFor(() => {
      expect(useWatchlistsStore.getState().itemsSmartFilter).toBe("all")
    })

    fireEvent.change(searchInput, { target: { value: "beta" } })
    fireEvent.mouseDown(sortSelect)
    fireEvent.click(await screen.findByText("Newest first"))

    const presetsSelect = screen.getByTestId("watchlists-items-view-presets-select")
    fireEvent.mouseDown(presetsSelect)
    fireEvent.click(await screen.findByText("Server unread CVEs"))
    expect(searchInput).toHaveValue("CVE")
    expect(sortSelect).toHaveTextContent("Unread first")
    expect(useWatchlistsStore.getState().itemsSmartFilter).toBe("unread")

    fireEvent.click(screen.getByTestId("watchlists-items-view-save"))
    await waitFor(() => {
      expect(serviceMocks.updateWatchlistItemView).toHaveBeenCalledWith(
        42,
        77,
        expect.objectContaining({
          filters: expect.objectContaining({ smart_filter: "unread", q: "CVE" }),
          sort: "unread_first"
        })
      )
    })

    fireEvent.click(screen.getByTestId("watchlists-items-view-delete"))
    await waitFor(() => {
      expect(serviceMocks.deleteWatchlistItemView).toHaveBeenCalledWith(42, 77)
    })
  }, 20_000)

  it("offers a recoverable import path for legacy local saved views", async () => {
    window.localStorage.setItem(
      ITEMS_VIEW_PRESETS_STORAGE_KEY,
      JSON.stringify([
        {
          id: "legacy-cve",
          name: "Legacy CVE queue",
          sourceId: null,
          smartFilter: "unread",
          statusFilter: "all",
          sortMode: "unreadFirst",
          searchQuery: "CVE"
        }
      ])
    )

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-import-local-views")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-import-local-views"))

    await waitFor(() => {
      expect(serviceMocks.createWatchlistItemView).toHaveBeenCalledWith(42, {
        name: "Legacy CVE queue",
        filters: {
          smart_filter: "unread",
          q: "CVE"
        },
        sort: "unread_first",
        is_default: false
      })
    })
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith("Imported 1 saved view.")
  })

  it("transitions smart feed filters and requests matching reviewed states", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-reviewed"))
    expect(useWatchlistsStore.getState().itemsSmartFilter).toBe("reviewed")

    await waitFor(() => {
      expect(
        (serviceMocks.fetchScrapedItems as Mock).mock.calls.some(([params]) =>
          params?.reviewed === true && params?.size === 25
        )
      ).toBe(true)
    })

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-unread"))
    expect(useWatchlistsStore.getState().itemsSmartFilter).toBe("unread")

    await waitFor(() => {
      expect(
        (serviceMocks.fetchScrapedItems as Mock).mock.calls.some(([params]) =>
          params?.reviewed === false && params?.size === 25
        )
      ).toBe(true)
    })
  })

  it("refreshes a previously opened unread feed after marking an update reviewed", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-unread"))
    await screen.findByTestId("watchlists-item-row-101")
    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-all"))
    fireEvent.click(screen.getByRole("button", { name: "Open update: Item One" }))
    fireEvent.click(screen.getByRole("button", { name: "Mark as read" }))
    await waitFor(() =>
      expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Read")
    )

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-unread"))
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-102")).toBeInTheDocument()
      expect(screen.queryByTestId("watchlists-item-row-101")).toBeNull()
    })
  })

  it("surfaces alert-match context and filters updates by alert presence", async () => {
    setupFetchScrapedItemsMock([
      {
        ...makeItems()[0],
        alert_summary: {
          total: 2,
          unread: 1,
          read: 0,
          dismissed: 1,
          highest_severity: "critical",
          latest_alert_id: 900,
          latest_alert_status: "unread",
          latest_alert_created_at: "2026-02-18T08:30:00Z",
          latest_matched_text: "CVE-2026-4242",
          rule_ids: [7],
          severities: ["critical"]
        }
      },
      makeItems()[1]
    ])
    serviceMocks.fetchScrapedItemSmartCounts.mockImplementation(
      async (params?: Record<string, unknown>) => {
        if (params?.has_alert === true) {
          return {
            all: 1,
            today: 1,
            today_unread: 1,
            unread: 1,
            reviewed: 0,
            queued: 0
          }
        }
        return {
          all: 2,
          today: 2,
          today_unread: 2,
          unread: 2,
          reviewed: 0,
          queued: 0
        }
      }
    )

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-alert-summary-101")).toHaveTextContent(
        "Critical alert match"
      )
    })

    expect(screen.getByTestId("watchlists-item-alert-summary-panel")).toHaveTextContent(
      "CVE-2026-4242"
    )

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-alertMatches"))

    await waitFor(() => {
      expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
        expect.objectContaining({
          has_alert: true,
          include_alert_summary: true
        }),
        expect.any(AbortSignal)
      )
    })

    fireEvent.click(await screen.findByTestId("watchlists-item-open-alerts"))
    expect(useWatchlistsStore.getState().activeTab).toBe("alerts")
    expect(useWatchlistsStore.getState().alertsItemFilter).toBe(101)
  })

  it("supports triage sort changes and persists sort preference", async () => {
    setupFetchScrapedItemsMock([
      {
        id: 201,
        run_id: 1,
        job_id: 1,
        source_id: 1,
        url: "https://example.com/reviewed-newest",
        title: "Reviewed newest",
        summary: "summary",
        tags: ["tech"],
        status: "ingested",
        reviewed: true,
        queued_for_briefing: false,
        created_at: "2026-02-18T08:20:00Z",
        published_at: "2026-02-18T08:20:00Z"
      },
      {
        id: 202,
        run_id: 1,
        job_id: 1,
        source_id: 1,
        url: "https://example.com/unread-mid",
        title: "Unread mid",
        summary: "summary",
        tags: ["tech"],
        status: "ingested",
        reviewed: false,
        queued_for_briefing: false,
        created_at: "2026-02-18T08:10:00Z",
        published_at: "2026-02-18T08:10:00Z"
      },
      {
        id: 203,
        run_id: 1,
        job_id: 1,
        source_id: 1,
        url: "https://example.com/unread-oldest",
        title: "Unread oldest",
        summary: "summary",
        tags: ["tech"],
        status: "ingested",
        reviewed: false,
        queued_for_briefing: false,
        created_at: "2026-02-18T08:00:00Z",
        published_at: "2026-02-18T08:00:00Z"
      }
    ])

    render(<ItemsTab />)

    const orderedRowIds = () =>
      screen.getAllByTestId(/^watchlists-item-row-\d+$/).map((node) =>
        Number(String(node.getAttribute("data-testid") || "").replace("watchlists-item-row-", ""))
      )

    await waitFor(() => {
      expect(orderedRowIds()).toEqual([201, 202, 203])
    })
    expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
      expect.objectContaining({
        sort: "published_desc",
        include_alert_summary: true
      }),
      expect.any(AbortSignal)
    )

    const sortSelect = screen.getByTestId("watchlists-items-sort-select")
    fireEvent.mouseDown(sortSelect)
    fireEvent.click(await screen.findByText("Unread first"))

    await waitFor(() => {
      expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
        expect.objectContaining({
          sort: "unread_first",
          include_alert_summary: true
        }),
        expect.any(AbortSignal)
      )
      expect(orderedRowIds()).toEqual([201, 202, 203])
    })
    expect(window.localStorage.getItem(ITEMS_SORT_MODE_STORAGE_KEY)).toBe("unreadFirst")

    fireEvent.mouseDown(sortSelect)
    fireEvent.click(await screen.findByText("Oldest first"))

    await waitFor(() => {
      expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
        expect.objectContaining({
          sort: "published_asc",
          include_alert_summary: true
        }),
        expect.any(AbortSignal)
      )
      expect(orderedRowIds()).toEqual([201, 202, 203])
    })
    expect(window.localStorage.getItem(ITEMS_SORT_MODE_STORAGE_KEY)).toBe("oldest")
  })

  it("reconciles partial batch-review failures without losing successful row updates", async () => {
    serviceMocks.batchUpdateScrapedItems.mockResolvedValue({
      matched: 2,
      changed: 1,
      unchanged: 0,
      failed: 1,
      matched_ids: [101, 102],
      changed_ids: [101],
      unchanged_ids: [],
      failed_ids: [102],
      capped: false,
      exhausted: true,
      limit: 10000
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))

    await waitFor(() => {
      expect(uiMocks.messageWarning).toHaveBeenCalledWith(
        "Marked 1 updates on this page as read; 1 failed."
      )
    })

    await waitFor(() =>
      expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Read")
    )
    expect(screen.getByTestId("watchlists-item-row-review-state-102")).toHaveTextContent("Unread")
    expect(screen.getByTestId("watchlists-items-batch-retry-failed")).toHaveTextContent(
      "Retry 1 failed"
    )
  })

  it("retries failed batch updates from the recovery entrypoint", async () => {
    serviceMocks.batchUpdateScrapedItems
      .mockResolvedValueOnce({
        matched: 2,
        changed: 1,
        unchanged: 0,
        failed: 1,
        matched_ids: [101, 102],
        changed_ids: [101],
        unchanged_ids: [],
        failed_ids: [102],
        capped: false,
        exhausted: true,
        limit: 10000
      })
      .mockResolvedValueOnce({
        matched: 1,
        changed: 1,
        unchanged: 0,
        failed: 0,
        matched_ids: [102],
        changed_ids: [102],
        unchanged_ids: [],
        failed_ids: [],
        capped: false,
        exhausted: true,
        limit: 10000
      })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-retry-failed")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-batch-retry-failed"))

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenLastCalledWith({
        watchlist_id: 42,
        item_ids: [102],
        reviewed: true
      })
      expect(screen.getByTestId("watchlists-item-row-review-state-102")).toHaveTextContent("Read")
      expect(screen.queryByTestId("watchlists-items-batch-retry-failed")).not.toBeInTheDocument()
    })
  })

  it("uses a backend all-filtered review scope for thousand-item datasets", async () => {
    const highVolumeItems = Array.from({ length: 1200 }, (_item, index) => {
      const id = index + 1
      const minute = String(index % 60).padStart(2, "0")
      return {
        id,
        run_id: 1,
        job_id: 1,
        source_id: 1,
        url: `https://example.com/high-volume-${id}`,
        title: `High Volume Item ${id}`,
        summary: "summary",
        tags: ["tech"],
        status: "ingested",
        reviewed: false,
        created_at: `2026-02-18T08:${minute}:00Z`,
        published_at: `2026-02-18T08:${minute}:00Z`
      }
    })

    ;(serviceMocks.fetchScrapedItems as Mock).mockImplementation(async (params?: Record<string, unknown>) => {
      const page = Number(params?.page || 1)
      const size = Number(params?.size || 25)

      const start = (page - 1) * size
      return {
        items: highVolumeItems.slice(start, start + size),
        total: highVolumeItems.length,
        page,
        size,
        has_more: start + size < highVolumeItems.length
      }
    })

    serviceMocks.fetchScrapedItemSmartCounts.mockResolvedValue({
      all: 1200,
      today: 1200,
      today_unread: 1200,
      unread: 1200,
      reviewed: 0,
      queued: 0
    })
    serviceMocks.batchUpdateScrapedItems.mockResolvedValue({
      matched: 1200,
      changed: 1200,
      unchanged: 0,
      failed: 0,
      matched_ids: highVolumeItems.map((item) => item.id),
      changed_ids: highVolumeItems.map((item) => item.id),
      unchanged_ids: [],
      failed_ids: [],
      capped: false,
      exhausted: true,
      limit: 10000
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-1")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalled()
    })
    expectAllFilteredBatchPayload({ reviewed: false })
    expect(serviceMocks.updateScrapedItem).not.toHaveBeenCalled()
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith("Marked 1200 all filtered updates as read.")
  })

  it("supports item handoff to monitor/run/reports and report queue action", async () => {
    serviceMocks.updateScrapedItem.mockImplementation(async (itemId: number, updates?: Record<string, unknown>) => {
      const item = makeItems().find((entry) => entry.id === itemId)
      return {
        ...(item || { id: itemId }),
        reviewed: Boolean(updates?.reviewed ?? item?.reviewed),
        status: typeof updates?.status === "string" ? updates.status : item?.status,
        queued_for_briefing:
          typeof updates?.queued_for_briefing === "boolean"
            ? updates.queued_for_briefing
            : item?.queued_for_briefing
      }
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-103")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Open update: Item Three" }))
    fireEvent.click(screen.getByTestId("watchlists-item-include-briefing"))

    await waitFor(() => {
      expect(serviceMocks.updateScrapedItem).toHaveBeenCalledWith(103, { queued_for_briefing: true })
    })
    expect(screen.getByTestId("watchlists-items-live-region")).toHaveTextContent(
      "Added Item Three to the report queue."
    )
    expect(uiMocks.messageSuccess).not.toHaveBeenCalled()

    fireEvent.click(screen.getByTestId("watchlists-item-more-actions"))
    fireEvent.click(screen.getByText("Create alert from article"))
    expect(useWatchlistsStore.getState().alertSeed).toEqual({ title: "Item Three", sourceId: 1 })
    expect(useWatchlistsStore.getState().activeTab).toBe("alerts")

    fireEvent.click(screen.getByTestId("watchlists-item-jump-monitor"))
    expect(useWatchlistsStore.getState().activeTab).toBe("jobs")
    expect(useWatchlistsStore.getState().jobFormOpen).toBe(true)
    expect(useWatchlistsStore.getState().jobFormEditId).toBe(1)

    fireEvent.click(screen.getByTestId("watchlists-item-jump-run"))
    expect(useWatchlistsStore.getState().activeTab).toBe("runs")
    expect(useWatchlistsStore.getState().runsJobFilter).toBe(1)
    expect(useWatchlistsStore.getState().runDetailOpen).toBe(true)
    expect(useWatchlistsStore.getState().selectedRunId).toBe(1)

    fireEvent.click(screen.getByTestId("watchlists-item-jump-outputs"))
    expect(useWatchlistsStore.getState().activeTab).toBe("outputs")
    expect(useWatchlistsStore.getState().outputsJobFilter).toBe(1)
    expect(useWatchlistsStore.getState().outputsRunFilter).toBe(1)
  })

  it("keeps queue action stateful as items move in and out of report queue", async () => {
    serviceMocks.updateScrapedItem.mockImplementation(async (itemId: number, updates?: Record<string, unknown>) => {
      const item = makeItems().find((entry) => entry.id === itemId)
      return {
        ...(item || { id: itemId }),
        reviewed: Boolean(updates?.reviewed ?? item?.reviewed),
        status: typeof updates?.status === "string" ? updates.status : item?.status,
        queued_for_briefing:
          typeof updates?.queued_for_briefing === "boolean"
            ? updates.queued_for_briefing
            : item?.queued_for_briefing
      }
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Open update: Item One" }))
    expect(screen.getByTestId("watchlists-item-include-briefing")).toHaveTextContent(
      "Queue for report"
    )
    expect(screen.queryByTestId("watchlists-item-star")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Open update: Item Three" }))
    const includeButton = screen.getByTestId("watchlists-item-include-briefing")
    fireEvent.click(includeButton)

    await waitFor(() => {
      expect(serviceMocks.updateScrapedItem).toHaveBeenCalledWith(103, { queued_for_briefing: true })
    })
    expect(screen.getByTestId("watchlists-items-live-region")).toHaveTextContent(
      "Added Item Three to the report queue."
    )
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-include-briefing")).toHaveTextContent(
        "Remove from report queue"
      )
    })

    fireEvent.click(screen.getByTestId("watchlists-item-include-briefing"))
    await waitFor(() => {
      expect(serviceMocks.updateScrapedItem).toHaveBeenCalledWith(103, { queued_for_briefing: false })
    })
    expect(screen.getByTestId("watchlists-items-live-region")).toHaveTextContent(
      "Removed Item Three from the report queue."
    )
    expect(uiMocks.messageSuccess).not.toHaveBeenCalled()
  })

  it("returns from Reports to the page with the checked articles", async () => {
    window.localStorage.setItem(ITEMS_PAGE_SIZE_STORAGE_KEY, "25")
    const rows = Array.from({ length: 27 }, (_, i) => ({ ...makeItems()[0], id: i + 1 }))
    setupFetchScrapedItemsMock(rows)
    const view = render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-select-1")
    fireEvent.click(screen.getByText("2", { selector: "li[title] > a" }))
    fireEvent.click(await screen.findByTestId("watchlists-item-select-27"))
    view.unmount()
    render(<ItemsTab />)
    expect(await screen.findByTestId("watchlists-item-select-27")).toBeChecked()
  })

  it("explains replacement selection and allows leaving it without generating", async () => {
    useWatchlistsStore.getState().setReplacementReport("Morning report")
    setupFetchScrapedItemsMock(makeItems())
    render(<ItemsTab />)
    expect(await screen.findByText(/Original inputs for .*Morning report/)).toBeVisible()
    fireEvent.click(await screen.findByTestId("watchlists-item-select-101"))
    const reportAction = screen.getByTestId("watchlists-items-report-selected")
    expect(reportAction).toHaveAccessibleName("New report from 1")
    expect(reportAction).toBeEnabled()
    fireEvent.click(screen.getByText("Cancel replacement"))
    expect(reportAction).toHaveAccessibleName("Report from 1")
    expect(reportAction).toBeEnabled()
    expect(serviceMocks.createWatchlistOutput).not.toHaveBeenCalled()
  })

  it("freezes checked updates without adding other queued articles", async () => {
    setupFetchScrapedItemsMock(makeItems().map(item => ({ ...item, queued_for_briefing: item.id === 103 })))
    render(<ItemsTab />)
    fireEvent.click(await screen.findByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))
    fireEvent.click(screen.getByTestId("watchlists-items-report-selected"))
    fireEvent.click(await screen.findByText("Proceed with warnings", {}, { timeout: 5000 }))
    await waitFor(() => expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith(
      expect.objectContaining({ item_ids: [101, 102] })
    ))
  })

  it("combines checked articles across runs only in the active Watchlist", async () => {
    setupFetchScrapedItemsMock(makeItems().map(item => ({ ...item, run_id: item.id })))
    render(<ItemsTab />)
    fireEvent.click(await screen.findByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))
    fireEvent.click(screen.getByTestId("watchlists-items-report-selected"))
    expect(await screen.findByText(/2 runs.*#101.*#102/)).toBeVisible()
    expect(screen.queryByText("Include excluded trail")).toBeNull()
    fireEvent.click(await screen.findByText("Proceed with warnings", {}, { timeout: 5000 }))
    await waitFor(() => expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith(
      expect.objectContaining({
        selection_watchlist_id: 42, item_ids: [101, 102], include_excluded_items: false,
        generate_audio: false, generate_tts: false,
        deliveries: { email: { enabled: false }, chatbook: { enabled: false } }
      })
    ))
  })

  it("requires a Watchlist to combine runs", async () => {
    useWatchlistsStore.getState().setSelectedWatchlistId(null)
    setupFetchScrapedItemsMock(makeItems().map(item => ({ ...item, run_id: item.id })))
    render(<ItemsTab />)
    fireEvent.click(await screen.findByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))
    expect(screen.getByTestId("watchlists-items-report-selected")).toBeDisabled()
    expect(screen.getByText(/choose a watchlist/i)).toBeInTheDocument()
  })

  it("supports explicit queued view and run-scoped report generation", async () => {
    const queueItems = [
      {
        ...makeItems()[0],
        id: 101,
        run_id: 1,
        queued_for_briefing: true
      },
      {
        ...makeItems()[1],
        id: 102,
        run_id: 1,
        queued_for_briefing: false
      },
      {
        ...makeItems()[2],
        id: 201,
        run_id: 2,
        queued_for_briefing: true
      }
    ]
    setupFetchScrapedItemsMock(queueItems)
    serviceMocks.fetchWatchlistRuns.mockResolvedValue({
      items: [
        { id: 1, job_id: 1, status: "completed" },
        { id: 2, job_id: 1, status: "completed" }
      ],
      total: 2,
      page: 1,
      size: 200,
      has_more: false
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-queued"))

    await waitFor(() => {
      const queuedRequests = (serviceMocks.fetchScrapedItems as Mock).mock.calls
        .map((call) => call[0] as Record<string, unknown>)
        .filter((params) => params?.queued_for_briefing === true && params?.size !== 1)
      expect(
        queuedRequests.some((params) => params.run_id === 1)
      ).toBe(true)
    })

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })
    expect(screen.queryByTestId("watchlists-item-row-201")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-items-queue-generate-report"))

    fireEvent.click(await screen.findByText("Proceed with warnings", {}, { timeout: 5000 }))
    await waitFor(() => {
      expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith(expect.objectContaining({
        run_id: 1,
        item_ids: [101],
        deliveries: { email: { enabled: false }, chatbook: { enabled: false } },
        generate_audio: false,
        generate_tts: false
      }))
    })
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith("Report generated.")
    expect(useWatchlistsStore.getState().activeTab).toBe("outputs")
    expect(useWatchlistsStore.getState().outputsRunFilter).toBe(1)
    expect(useWatchlistsStore.getState().selectedOutputId).toBe(9001)
    expect(useWatchlistsStore.getState().outputPreviewOpen).toBe(true)
  })

  it("marks all filtered items as reviewed with scoped confirmation messaging when >= 50 items", async () => {
    const largeUnreadSet: ScrapedItem[] = Array.from({ length: 55 }, (_value, index) => ({
      id: 500 + index,
      run_id: 9,
      job_id: 3,
      source_id: 1,
      url: `https://example.com/${500 + index}`,
      title: `Bulk Item ${500 + index}`,
      summary: `Summary ${500 + index}`,
      tags: ["ops"],
      status: "ingested",
      reviewed: false,
      queued_for_briefing: false,
      created_at: "2026-02-18T10:00:00Z",
      published_at: "2026-02-18T10:00:00Z"
    }))
    setupFetchScrapedItemsMock(largeUnreadSet)
    serviceMocks.fetchScrapedItemSmartCounts.mockResolvedValue({
      all: 55,
      today: 55,
      today_unread: 55,
      unread: 55,
      reviewed: 0,
      queued: 0
    })
    serviceMocks.batchUpdateScrapedItems.mockResolvedValue({
      matched: 55,
      changed: 55,
      unchanged: 0,
      failed: 0,
      matched_ids: largeUnreadSet.map((item) => item.id),
      changed_ids: largeUnreadSet.map((item) => item.id),
      unchanged_ids: [],
      failed_ids: [],
      capped: false,
      exhausted: true,
      limit: 10000
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-500")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })
    const confirmConfig = uiMocks.modalConfirm.mock.calls[0]?.[0] as Record<string, unknown>
    expect(confirmConfig?.title).toBe("Mark all filtered updates as read?")
    expect(confirmConfig?.content).toBe(
      "Scope: all filtered updates. This will mark 55 updates as read."
    )

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalled()
    })
    expectAllFilteredBatchPayload({ reviewed: false })
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith(
      "Marked 55 all filtered updates as read."
    )
  })

  it("uses the active queued filter scope and count for mark all filtered", async () => {
    const queueItems = [
      {
        ...makeItems()[0],
        id: 101,
        run_id: 1,
        reviewed: false,
        queued_for_briefing: true
      },
      {
        ...makeItems()[1],
        id: 102,
        run_id: 1,
        reviewed: true,
        queued_for_briefing: true
      },
      {
        ...makeItems()[2],
        id: 201,
        run_id: 2,
        reviewed: false,
        queued_for_briefing: true
      }
    ]
    setupFetchScrapedItemsMock(queueItems)
    serviceMocks.fetchWatchlistRuns.mockResolvedValue({
      items: [
        { id: 1, job_id: 1, status: "completed" },
        { id: 2, job_id: 1, status: "completed" }
      ],
      total: 2,
      page: 1,
      size: 200,
      has_more: false
    })
    serviceMocks.fetchScrapedItemSmartCounts.mockResolvedValue({
      all: 3,
      today: 3,
      today_unread: 2,
      unread: 2,
      reviewed: 1,
      queued: 3
    })
    serviceMocks.batchUpdateScrapedItems.mockResolvedValue({
      matched: 1,
      changed: 1,
      unchanged: 0,
      failed: 0,
      matched_ids: [101],
      changed_ids: [101],
      unchanged_ids: [],
      failed_ids: [],
      capped: false,
      exhausted: true,
      limit: 10000
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-queued"))

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalled()
    })
    expect(uiMocks.modalConfirm).not.toHaveBeenCalled()
    expectAllFilteredBatchPayload({
      queued_for_briefing: true,
      run_id: 1,
      reviewed: false
    })
  })

  it("treats capped all-filtered batch responses as partial work", async () => {
    serviceMocks.batchUpdateScrapedItems.mockResolvedValue({
      matched: 2,
      changed: 2,
      unchanged: 0,
      failed: 0,
      matched_ids: [101, 102],
      changed_ids: [101, 102],
      unchanged_ids: [],
      failed_ids: [],
      capped: true,
      exhausted: false,
      limit: 2
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(uiMocks.messageWarning).toHaveBeenCalledWith(
        "Marked 2 all filtered updates as read; more matching updates may remain."
      )
    })
    expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
      "Batch review partial: 2 succeeded; more matching updates may remain."
    )
  })

  it("shows partial-failure feedback and keeps failed selections for retry", async () => {
    serviceMocks.batchUpdateScrapedItems.mockResolvedValue({
      matched: 2,
      changed: 1,
      unchanged: 0,
      failed: 1,
      matched_ids: [101, 102],
      changed_ids: [101],
      unchanged_ids: [],
      failed_ids: [102],
      capped: false,
      exhausted: true,
      limit: 10000
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))
    fireEvent.click(screen.getByTestId("watchlists-items-mark-selected"))

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalledWith({
        watchlist_id: 42,
        item_ids: [101, 102],
        reviewed: true
      })
    })

    expect(uiMocks.messageWarning).toHaveBeenCalledWith(
      "Marked 1 selected update as read; 1 failed."
    )
    await waitFor(() =>
      expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Read")
    )
    expect(screen.getByTestId("watchlists-item-row-review-state-102")).toHaveTextContent("Unread")
    expect(screen.getByTestId("watchlists-items-selected-count")).toHaveTextContent("1 selected")
  })

  it("handles high-volume all-filtered review operations", async () => {
    const largeUnreadSet: ScrapedItem[] = Array.from({ length: 240 }, (_value, index) => ({
      id: 800 + index,
      run_id: 9,
      job_id: 3,
      source_id: 1,
      url: `https://example.com/${800 + index}`,
      title: `Large Item ${800 + index}`,
      summary: `Summary ${800 + index}`,
      tags: ["ops"],
      status: "ingested",
      reviewed: false,
      queued_for_briefing: false,
      created_at: "2026-02-18T10:00:00Z",
      published_at: "2026-02-18T10:00:00Z"
    }))
    setupFetchScrapedItemsMock(largeUnreadSet)
    serviceMocks.fetchScrapedItemSmartCounts.mockResolvedValue({
      all: 240,
      today: 240,
      today_unread: 240,
      unread: 240,
      reviewed: 0,
      queued: 0
    })
    serviceMocks.batchUpdateScrapedItems.mockResolvedValue({
      matched: 240,
      changed: 240,
      unchanged: 0,
      failed: 0,
      matched_ids: largeUnreadSet.map((item) => item.id),
      changed_ids: largeUnreadSet.map((item) => item.id),
      unchanged_ids: [],
      failed_ids: [],
      capped: false,
      exhausted: true,
      limit: 10000
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-800")).toBeInTheDocument()
    })

    const start = performance.now()
    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(
      () => {
        expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalledTimes(1)
      },
      { timeout: 15000 }
    )
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith(
      "Marked 240 all filtered updates as read."
    )
    expect(performance.now() - start).toBeLessThan(15000)
  })

  it("surfaces in-progress batch status and completion summary for high-volume operations", async () => {
    const largeUnreadSet: ScrapedItem[] = Array.from({ length: 45 }, (_value, index) => ({
      id: 900 + index,
      run_id: 9,
      job_id: 3,
      source_id: 1,
      url: `https://example.com/${900 + index}`,
      title: `Progress Item ${900 + index}`,
      summary: `Summary ${900 + index}`,
      tags: ["ops"],
      status: "ingested",
      reviewed: false,
      queued_for_briefing: false,
      created_at: "2026-02-18T10:00:00Z",
      published_at: "2026-02-18T10:00:00Z"
    }))
    setupFetchScrapedItemsMock(largeUnreadSet)

    serviceMocks.fetchScrapedItemSmartCounts.mockResolvedValue({
      all: 45,
      today: 45,
      today_unread: 45,
      unread: 45,
      reviewed: 0,
      queued: 0
    })
    const pendingBatch = createDeferred<{
      matched: number
      changed: number
      unchanged: number
      failed: number
      matched_ids: number[]
      changed_ids: number[]
      unchanged_ids: number[]
      failed_ids: number[]
      capped: boolean
      exhausted: boolean
      limit: number
    }>()
    serviceMocks.batchUpdateScrapedItems.mockReturnValue(pendingBatch.promise)

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-900")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalledTimes(1)
    })

    expect(screen.getByTestId("watchlists-items-batch-progress-panel")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-batch-progress-count")).toHaveTextContent("0 / 45")
    expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
      "Processing 0 of 45 items"
    )

    pendingBatch.resolve({
      matched: 45,
      changed: 45,
      unchanged: 0,
      failed: 0,
      matched_ids: largeUnreadSet.map((item) => item.id),
      changed_ids: largeUnreadSet.map((item) => item.id),
      unchanged_ids: [],
      failed_ids: [],
      capped: false,
      exhausted: true,
      limit: 10000
    })

    await waitFor(
      () => {
        expect(screen.getByTestId("watchlists-items-batch-progress-count")).toHaveTextContent("45 / 45")
      },
      { timeout: 15000 }
    )
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
        "Batch review complete: 45 succeeded, 0 failed."
      )
    })
  })

  it("offers retry for failed batch items and reconciles selection after successful retry", async () => {
    serviceMocks.batchUpdateScrapedItems
      .mockResolvedValueOnce({
        matched: 2,
        changed: 1,
        unchanged: 0,
        failed: 1,
        matched_ids: [101, 102],
        changed_ids: [101],
        unchanged_ids: [],
        failed_ids: [102],
        capped: false,
        exhausted: true,
        limit: 10000
      })
      .mockResolvedValueOnce({
        matched: 1,
        changed: 1,
        unchanged: 0,
        failed: 0,
        matched_ids: [102],
        changed_ids: [102],
        unchanged_ids: [],
        failed_ids: [],
        capped: false,
        exhausted: true,
        limit: 10000
      })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))
    fireEvent.click(screen.getByTestId("watchlists-items-mark-selected"))

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalledWith({
        watchlist_id: 42,
        item_ids: [101, 102],
        reviewed: true
      })
    })

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
        "Batch review complete: 1 succeeded, 1 failed."
      )
    })

    const retryButton = screen.getByTestId("watchlists-items-batch-retry-failed")
    fireEvent.click(retryButton)

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenLastCalledWith({
        watchlist_id: 42,
        item_ids: [102],
        reviewed: true
      })
    })
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-review-state-102")).toHaveTextContent(
        "Read"
      )
    })

    expect(screen.getByTestId("watchlists-items-selected-count")).toHaveTextContent("0 selected")
    // The bar stays open to show the result, so Chat must not act on an empty selection.
    expect(screen.getByTestId("watchlists-items-chat-selected")).toBeDisabled()
    expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
      "Batch review complete: 1 succeeded, 0 failed."
    )
  })

  it("shows each feed's own count and keeps the All Feeds total when a feed is selected", async () => {
    const source = (id: number, name: string) => ({
      id,
      name,
      url: `https://example.com/${id}.xml`,
      source_type: "rss",
      active: true,
      tags: [],
      group_ids: [5],
      created_at: "2026-02-18T07:00:00Z",
      updated_at: "2026-02-18T07:00:00Z",
      status: "healthy"
    })
    serviceMocks.fetchWatchlistSources.mockResolvedValue({
      items: [source(1, "Al-Jazeera RSS"), source(2, "Al-Jazeera"), source(3, "Quiet feed")],
      total: 3,
      page: 1,
      size: 200,
      has_more: false
    })
    const perFeed: Record<string, number> = { "1": 52, "2": 1 }
    serviceMocks.fetchScrapedItemSmartCounts.mockImplementation(
      async (params?: Record<string, unknown>) => {
        const id = params?.source_id as number | undefined
        const all = id == null ? 53 : (perFeed[id] ?? 0)
        return {
          all,
          today: 0,
          today_unread: 0,
          unread: all,
          reviewed: 0,
          queued: 0,
          by_source: id == null ? perFeed : { [id]: all }
        }
      }
    )
    const expectFeedCounts = () => {
      expect(screen.getByTestId("watchlists-items-source-row-all")).toHaveTextContent(/53$/)
      expect(screen.getByTestId("watchlists-items-source-count-1")).toHaveTextContent(/^52$/)
      expect(screen.getByTestId("watchlists-items-source-count-2")).toHaveTextContent(/^1$/)
      expect(screen.getByTestId("watchlists-items-source-count-3")).toHaveTextContent(/^0$/)
    }

    render(<ItemsTab />)
    await screen.findByTestId("watchlists-items-source-row-2")
    await waitFor(expectFeedCounts)

    fireEvent.click(screen.getByTestId("watchlists-items-source-row-2"))
    // Smart Feeds follow the selected feed; the feed list keeps every feed's number.
    await waitFor(() =>
      expect(screen.getByTestId("watchlists-items-smart-feed-all")).toHaveTextContent(/1$/)
    )
    expect(screen.getByTestId("watchlists-items-smart-feed-all")).not.toHaveTextContent("53")
    expectFeedCounts()

    // A new search keeps the numbers in place until its own arrive.
    const pending = createDeferred<Record<string, unknown>>()
    serviceMocks.fetchScrapedItemSmartCounts.mockReturnValue(pending.promise)
    fireEvent.change(screen.getByPlaceholderText("Search updates..."), { target: { value: "gaza" } })
    await waitFor(() =>
      expect(serviceMocks.fetchScrapedItemSmartCounts).toHaveBeenCalledWith(
        expect.objectContaining({ q: "gaza", source_id: undefined }),
        expect.any(AbortSignal)
      )
    )
    expectFeedCounts()
    pending.resolve({
      all: 4, today: 0, today_unread: 0, unread: 4, reviewed: 0, queued: 0, by_source: { "1": 4 }
    })
    await waitFor(() =>
      expect(screen.getByTestId("watchlists-items-source-row-all")).toHaveTextContent(/Feeds4$/)
    )
    expect(screen.getByTestId("watchlists-items-source-count-2")).toHaveTextContent(/^0$/)
  })

  it("shows no All Feeds number when its count cannot be loaded", async () => {
    const logged = vi.spyOn(console, "error").mockImplementation(() => {})
    useWatchlistsStore.getState().setItemsSelectedSourceId(1)
    serviceMocks.fetchScrapedItemSmartCounts.mockImplementation(
      async (params?: Record<string, unknown>) => {
        if (params?.source_id == null) throw new Error("offline")
        return { all: 7, today: 0, today_unread: 0, unread: 7, reviewed: 0, queued: 0 }
      }
    )
    render(<ItemsTab />)
    await waitFor(() =>
      expect(logged).toHaveBeenCalledWith("Failed to load feed counts:", expect.any(Error))
    )
    expect(screen.getByTestId("watchlists-items-source-row-all")).toHaveTextContent(/^All Feeds$/)
    logged.mockRestore()
  })

  it("leaves feed badges out when the server does not report per-feed counts", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-items-source-row-1")
    await waitFor(() =>
      expect(screen.getByTestId("watchlists-items-source-row-all")).toHaveTextContent(/3$/)
    )
    expect(screen.queryByTestId("watchlists-items-source-count-1")).not.toBeInTheDocument()
  })

  it("checks feeds across watchlist, single feed, >20 confirm, and 0-active info branches", async () => {
    serviceMocks.checkWatchlistSourcesNow.mockResolvedValueOnce({
      items: [{ source_id: 1, status: "ok" }],
      total: 1,
      success: 1,
      failed: 0,
      ingested: 2
    })
    const view = render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    fireEvent.click(screen.getByTestId("watchlists-items-check-feeds"))
    await waitFor(() => {
      expect(serviceMocks.checkWatchlistSourcesNow).toHaveBeenCalledWith([], {
        watchlist_id: 42,
        all_watchlist_sources: true
      })
    })
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith("Checked 1 feeds · 2 new updates")

    // Single feed selected
    fireEvent.click(screen.getByTestId("watchlists-items-source-row-1"))
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-check-feeds")).toHaveTextContent("Check feed")
    })
    fireEvent.click(screen.getByTestId("watchlists-items-check-feeds"))
    await waitFor(() => {
      expect(serviceMocks.checkWatchlistSourcesNow).toHaveBeenLastCalledWith([1], {
        watchlist_id: 42
      })
    })
    expect(uiMocks.messageSuccess).toHaveBeenCalledWith("Checked 1 feeds · All up to date")
    view.unmount()

    // Reset selected source so Check feeds targets the whole watchlist.
    useWatchlistsStore.getState().setItemsSelectedSourceId(null)

    // >20 active feeds asks confirmation first
    const manySources = Array.from({ length: 21 }, (_, idx) => ({
      id: idx + 1,
      name: `Feed ${idx + 1}`,
      url: `https://example.com/${idx + 1}.xml`,
      source_type: "rss",
      active: true,
      tags: [],
      created_at: "2026-02-18T07:00:00Z",
      updated_at: "2026-02-18T07:00:00Z",
      status: "healthy"
    }))
    serviceMocks.fetchWatchlistSources.mockResolvedValueOnce({
      items: manySources,
      total: 21,
      page: 1,
      size: 200,
      has_more: false
    })
    const confirmView = render(<ItemsTab />)
    await screen.findByTestId("watchlists-items-source-row-21")
    fireEvent.click(screen.getByTestId("watchlists-items-check-feeds"))
    await waitFor(() => expect(uiMocks.modalConfirm).toHaveBeenCalled())
    confirmView.unmount()

    // Loaded sources with 0 active shows info pointing to Feeds
    serviceMocks.fetchWatchlistSources.mockResolvedValueOnce({
      items: [
        {
          id: 9,
          name: "Paused Feed",
          url: "https://example.com/paused.xml",
          source_type: "rss",
          active: false,
          tags: [],
          created_at: "2026-02-18T07:00:00Z",
          updated_at: "2026-02-18T07:00:00Z",
          status: "paused"
        }
      ],
      total: 1,
      page: 1,
      size: 200,
      has_more: false
    })
    const callsBefore = serviceMocks.checkWatchlistSourcesNow.mock.calls.length
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-items-source-row-9")
    fireEvent.click(screen.getByTestId("watchlists-items-check-feeds"))
    expect(uiMocks.messageInfo).toHaveBeenCalledWith(
      expect.stringContaining("Feeds tab")
    )
    expect(serviceMocks.checkWatchlistSourcesNow).toHaveBeenCalledTimes(callsBefore)
  })

  it("marks older-than-7-days items read and runs cleanup preview/confirm with undo and 410 expiry", async () => {
    serviceMocks.batchDeleteScrapedItems
      .mockResolvedValueOnce({
        dry_run: true,
        matched: 1,
        deletable: 1,
        deleted_count: 0,
        skipped_queued_count: 0,
        deleted_ids: [],
        capped: false,
        limit: 10000
      })
      .mockResolvedValueOnce({
        dry_run: false,
        matched: 1,
        deletable: 1,
        deleted_count: 1,
        skipped_queued_count: 0,
        deleted_ids: [101],
        capped: false,
        limit: 10000,
        restore_window_seconds: 15
      })

    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-menu"))
    fireEvent.click(await screen.findByTestId("watchlists-items-mark-older-7"))
    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalledWith({
        watchlist_id: 42,
        scope: expect.objectContaining({
          older_than_days: 7,
          reviewed: false,
          include_noise: false
        }),
        reviewed: true
      })
    })

    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-menu"))
    fireEvent.click(await screen.findByTestId("watchlists-items-cleanup-read"))

    await waitFor(() => {
      expect(serviceMocks.batchDeleteScrapedItems).toHaveBeenCalledWith({
        watchlist_id: 42,
        scope: {
          include_noise: false,
          reviewed: true
        },
        exclude_queued: true,
        dry_run: true
      })
    })

    await screen.findByText("Will delete 1 updates")
    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-confirm"))

    await waitFor(() => {
      expect(serviceMocks.batchDeleteScrapedItems).toHaveBeenLastCalledWith({
        watchlist_id: 42,
        scope: {
          include_noise: false,
          reviewed: true
        },
        exclude_queued: true,
        dry_run: false
      })
    })

    // Deleting currently selected item 101 advances reader selection to 102
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item Two")
    })

    expect(uiMocks.showUndoNotification).toHaveBeenCalledTimes(1)
    const undoConfig = uiMocks.showUndoNotification.mock.calls[0]?.[0] as {
      title: string
      onUndo: () => Promise<void>
    }
    expect(undoConfig.title).toBe("Deleted 1 update")

    // Undo restores deleted IDs
    await undoConfig.onUndo()
    expect(serviceMocks.restoreScrapedItems).toHaveBeenCalledWith([101])

    // HTTP 410 translates to "Undo window expired" (including nested response.status)
    serviceMocks.restoreScrapedItems.mockRejectedValueOnce(
      Object.assign(new Error("Gone"), { response: { status: 410 } })
    )
    await expect(undoConfig.onUndo()).rejects.toThrow("Undo window expired")

    // Changing account rejects with scope-changed AbortError instead of claiming success
    const restoreCallsBeforeAccountChange = serviceMocks.restoreScrapedItems.mock.calls.length
    accountBoundaryMock.generation += 1
    await expect(undoConfig.onUndo()).rejects.toMatchObject({
      name: "AbortError",
      details: { detail: { code: "request_config_scope_changed" } }
    })
    expect(serviceMocks.restoreScrapedItems).toHaveBeenCalledTimes(restoreCallsBeforeAccountChange)
  })

  it("deletes small non-queued selection immediately with exclude_queued false and confirms queued selections", async () => {
    setupFetchScrapedItemsMock([
      makeItems()[0],
      { ...makeItems()[1], queued_for_briefing: true },
      makeItems()[2]
    ])
    serviceMocks.batchDeleteScrapedItems.mockResolvedValue({
      dry_run: false,
      matched: 1,
      deletable: 1,
      deleted_count: 1,
      skipped_queued_count: 0,
      deleted_ids: [101],
      capped: false,
      limit: 10000,
      restore_window_seconds: 15
    })

    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-items-delete-selected"))

    await waitFor(() => {
      expect(serviceMocks.batchDeleteScrapedItems).toHaveBeenCalledWith({
        watchlist_id: 42,
        item_ids: [101],
        exclude_queued: false,
        dry_run: false
      })
    })
    expect(uiMocks.modalConfirm).not.toHaveBeenCalled()

    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))
    fireEvent.click(screen.getByTestId("watchlists-items-delete-selected"))
    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalledTimes(1)
    })
  })

  it("includes active status and search filters in the cleanup modal scope label", async () => {
    useWatchlistsStore.getState().setItemsStatusFilter("ingested")
    useWatchlistsStore.getState().setItemsSearchQuery("alpha")
    serviceMocks.batchDeleteScrapedItems.mockResolvedValue({
      dry_run: true,
      matched: 1,
      deletable: 1,
      deleted_count: 0,
      skipped_queued_count: 0,
      deleted_ids: [],
      capped: false,
      limit: 10000
    })

    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-menu"))
    fireEvent.click(await screen.findByTestId("watchlists-items-cleanup-read"))

    const modal = await screen.findByTestId("watchlists-items-cleanup-modal")
    expect(modal).toHaveTextContent('All Feeds · Full text · matching "alpha"')
  })

  it("omits smart-filter since predicate when marking older than 7 days read under Today Unread", async () => {
    useWatchlistsStore.getState().setItemsSmartFilter("todayUnread")
    serviceMocks.batchUpdateScrapedItems.mockResolvedValue({
      matched: 3,
      changed: 3,
      unchanged: 0,
      failed: 0,
      matched_ids: [201, 202, 203],
      changed_ids: [201, 202, 203],
      unchanged_ids: [],
      failed_ids: [],
      capped: false,
      exhausted: true,
      limit: 1000
    })

    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    fireEvent.click(screen.getByTestId("watchlists-items-cleanup-menu"))
    fireEvent.click(await screen.findByTestId("watchlists-items-mark-older-7"))

    await waitFor(() => {
      expect(serviceMocks.batchUpdateScrapedItems).toHaveBeenCalledWith({
        watchlist_id: 42,
        scope: {
          older_than_days: 7,
          reviewed: false,
          include_noise: false
        },
        reviewed: true
      })
    })
    const sentScope = serviceMocks.batchUpdateScrapedItems.mock.calls[0]?.[0]?.scope
    expect(sentScope).not.toHaveProperty("since")
    expect(sentScope).not.toHaveProperty("queued_for_briefing")
    expect(sentScope).not.toHaveProperty("has_alert")
  })

  it("shows no-active-feeds info toast instead of posting check-now when a watchlist has zero feeds left", async () => {
    serviceMocks.fetchWatchlistSources.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 200,
      has_more: false
    })

    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    await waitFor(() => {
      expect(serviceMocks.fetchWatchlistSources).toHaveBeenCalled()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-check-feeds"))

    await waitFor(() => {
      expect(uiMocks.messageInfo).toHaveBeenCalledWith(
        "No active feeds in this watchlist. Enable or add feeds in the Feeds tab."
      )
    })
    expect(serviceMocks.checkWatchlistSourcesNow).not.toHaveBeenCalled()
  })
})
