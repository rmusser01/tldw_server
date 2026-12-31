// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi, type Mock } from "vitest"
import { act, fireEvent, screen, waitFor } from "@testing-library/react"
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
  freezeReaderSelection: vi.fn(),
  applyReaderAction: vi.fn(),
  createWatchlistItemView: vi.fn(),
  createWatchlistOutput: vi.fn(),
  deleteWatchlistItemView: vi.fn(),
  fetchScrapedItemSmartCounts: vi.fn(),
  fetchWatchlistItemViews: vi.fn(),
  fetchWatchlistSources: vi.fn(),
  fetchWatchlistRuns: vi.fn(),
  fetchScrapedItems: vi.fn(),
  updateWatchlistItemView: vi.fn(),
  updateScrapedItem: vi.fn()
}))

const uiMocks = vi.hoisted(() => ({
  modalConfirm: vi.fn(),
  messageSuccess: vi.fn(),
  messageInfo: vi.fn(),
  messageWarning: vi.fn(),
  messageError: vi.fn()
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

vi.mock("@/services/smart-folders", () => ({
  folderCapabilities: async () => ({ enabled: false })
}))

vi.mock("@/services/watchlists", () => ({
  freezeReaderSelection: serviceMocks.freezeReaderSelection,
  applyReaderAction: serviceMocks.applyReaderAction,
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
    uid: "entry-101",
    reader_ready: true,
    reader_eligible: true,
    is_read: true,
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
    uid: "entry-102",
    reader_ready: true,
    reader_eligible: true,
    is_read: false,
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
    uid: "entry-103",
    reader_ready: true,
    reader_eligible: true,
    is_read: false,
    run_id: 1,
    job_id: 1,
    source_id: 1,
    url: "https://example.com/three",
    title: "Item Three",
    summary: "Summary three",
    tags: ["tech"],
    status: "filtered",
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

let confirmedIds: string[] = []
const reviewResult = (changed: string[], failed: string[] = []) => ({
  changed, failed, unchanged: [], skipped: [], pending: []
})
const setupFetchScrapedItemsMock = (listItems = makeItems()) => {
  listItems.forEach((item) => {
    item.uid ??= "entry-" + item.id
    item.reader_ready ??= true
    item.reader_eligible ??= true
  })
  serviceMocks.applyReaderAction.mockImplementation(async ({ action }) => {
    listItems.forEach((item) => {
      if (!item.uid || !confirmedIds.includes(item.uid)) return
      if (action === "review" || action === "read_and_review") item.reviewed = true
      if (action === "unreview") item.reviewed = false
      if (action === "read" || action === "read_and_review") item.is_read = true
      if (action === "unread") item.is_read = false
    })
    return reviewResult(confirmedIds)
  })
  ;(serviceMocks.fetchScrapedItems as Mock).mockImplementation(async (params?: Record<string, unknown>) => {
    const filteredItems = listItems.map((item) => ({ ...item, ...itemUpdates.get(item.id) })).filter((item) => {
      if (typeof params?.is_read === "boolean" && item.is_read !== params.is_read) return false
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

const expectAllFilteredBatchPayload = (scope: Record<string, unknown> = {}) => {
  expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(expect.objectContaining({
    watchlist_id: 42, page: 1, size: 200, ...scope
  }), expect.any(AbortSignal))
  expect(serviceMocks.applyReaderAction).toHaveBeenCalledWith({
    action: "review", selection_id: "snapshot", operation_id: expect.any(String)
  }, expect.any(AbortSignal))
}

describe("ItemsTab batch throughput controls", () => {
  beforeEach(() => {
    vi.clearAllMocks()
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
        sort: "created_desc",
        is_default: false,
        created_at: "2026-02-18T08:00:00Z",
        updated_at: "2026-02-18T08:05:00Z",
        ...payload
      })
    )
    serviceMocks.deleteWatchlistItemView.mockResolvedValue(undefined)
    confirmedIds = []
    serviceMocks.freezeReaderSelection.mockImplementation(async ({ ids }) => {
      confirmedIds = ids
      return { selection_id: "snapshot", entry_count: ids.length, article_count: 0, skipped_count: 0, feeds: [] }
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

  it("enables mark-selected only when selection exists and confirms before applying", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Read · Needs review")
    expect(screen.getByTestId("watchlists-item-row-review-state-103")).toHaveTextContent("Reviewed")

    expect(screen.getByTestId("watchlists-items-batch-scope-summary")).toHaveTextContent(
      "Selected targets 0"
    )

    const markSelectedButton = screen.getByTestId("watchlists-items-mark-selected")
    expect(markSelectedButton).toBeDisabled()
    expect(screen.getByTestId("watchlists-items-selected-count")).toHaveTextContent("0 selected")

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    expect(markSelectedButton).not.toBeDisabled()
    expect(screen.getByTestId("watchlists-items-selected-count")).toHaveTextContent("1 selected")

    fireEvent.click(markSelectedButton)

    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })

    const confirmConfig = uiMocks.modalConfirm.mock.calls[0]?.[0] as Record<string, unknown>
    expect(confirmConfig?.title).toBe("Mark reviewed")
    expect(confirmConfig?.content).toBe(
      "selected update · Feed entries (1) · Collections articles (0) · Skipped links (0)"
    )

    await waitFor(() => {
      expect(serviceMocks.freezeReaderSelection).toHaveBeenCalledWith({
        ids: ["entry-101"], origin: "source", action: "review"
      }, expect.any(AbortSignal))
    })
    expect(serviceMocks.updateScrapedItem).not.toHaveBeenCalled()
    expect(confirmedIds).toHaveLength(1)
    fireEvent.click(await screen.findByTestId("watchlists-items-undo-button"))
    await waitFor(() => expect(serviceMocks.freezeReaderSelection).toHaveBeenLastCalledWith({
      ids: ["entry-101"], origin: "source", action: "unreview"
    }, expect.any(AbortSignal)))
    await waitFor(() => expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Read · Needs review"))
  })

  it("respects persisted page-size, supports mark-page, and persists changed size", async () => {
    window.localStorage.setItem(ITEMS_PAGE_SIZE_STORAGE_KEY, "50")
    render(<ItemsTab />)

    await waitFor(() => {
      expect(serviceMocks.fetchScrapedItems).toHaveBeenCalled()
    })

    expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
      expect.objectContaining({
        page: 1,
        size: 50
      }), expect.any(AbortSignal)
    )

    await screen.findByTestId("watchlists-item-row-101")
    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))
    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })

    const confirmConfig = uiMocks.modalConfirm.mock.calls[0]?.[0] as Record<string, unknown>
    expect(confirmConfig?.title).toBe("Mark reviewed")
    expect(confirmConfig?.content).toBe(
      "updates on this page · Feed entries (2) · Collections articles (0) · Skipped links (0)"
    )

    await waitFor(() => {
      expect(serviceMocks.freezeReaderSelection).toHaveBeenCalledWith({
        ids: ["entry-101", "entry-102"], origin: "source", action: "review"
      }, expect.any(AbortSignal))
    })
    expect(confirmedIds).toHaveLength(2)

    const pageSizeSelect = screen.getByTestId("watchlists-items-page-size-select")
    fireEvent.mouseDown(pageSizeSelect)
    fireEvent.click(await screen.findByText("20 / page"))

    await waitFor(() => {
      expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
        expect.objectContaining({
          page: 1,
          size: 20
        }), expect.any(AbortSignal)
      )
    })

    expect(window.localStorage.getItem(ITEMS_PAGE_SIZE_STORAGE_KEY)).toBe("20")
  })

  it("drops a frozen confirmation after the temporary search changes", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    uiMocks.modalConfirm.mockImplementationOnce(() => undefined)
    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))
    await waitFor(() => expect(uiMocks.modalConfirm).toHaveBeenCalledOnce())
    fireEvent.change(screen.getByPlaceholderText("Search updates..."), { target: { value: "another filter" } })
    await act(async () => { uiMocks.modalConfirm.mock.calls[0][0].onOk() })
    expect(serviceMocks.applyReaderAction).not.toHaveBeenCalled()
  })

  it("drops a single source decision if the reader changes while freezing", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    let release!: () => void
    serviceMocks.freezeReaderSelection.mockImplementationOnce(async () => {
      await new Promise<void>((resolve) => { release = resolve })
      return { selection_id: "old", entry_count: 1, article_count: 0, skipped_count: 0, feeds: [] }
    })
    fireEvent.click(screen.getByText("Mark read"))
    await waitFor(() => expect(release).toBeDefined())
    fireEvent.click(screen.getByTestId("watchlists-items-source-row-all"))
    act(() => useWatchlistsStore.getState().setSelectedWatchlistId(56))
    await act(async () => { release() })
    expect(serviceMocks.applyReaderAction).not.toHaveBeenCalled()
  })

  it("supports all-filtered batch confirmation scope and applies unreviewed updates independently of reading", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })

    const confirmConfig = uiMocks.modalConfirm.mock.calls[0]?.[0] as Record<string, unknown>
    expect(confirmConfig?.title).toBe("Mark reviewed")
    expect(confirmConfig?.content).toBe(
      "all filtered updates · Feed entries (2) · Collections articles (0) · Skipped links (0)"
    )

    await waitFor(() => {
      expect(serviceMocks.applyReaderAction).toHaveBeenCalled()
    })
    expectAllFilteredBatchPayload()
    expect(serviceMocks.updateScrapedItem).not.toHaveBeenCalled()
    expect(confirmedIds).toHaveLength(2)
  })

  it("shows batch progress state while updates are running and keeps terminal summary visible", async () => {
    const pendingBatch = createDeferred<ReturnType<typeof reviewResult>>()
    serviceMocks.applyReaderAction.mockReturnValue(pendingBatch.promise)

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))
    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-progress")).toBeInTheDocument()
      expect(screen.getByTestId("watchlists-items-batch-progress-count")).toHaveTextContent("0 / 2")
    })

    pendingBatch.resolve(reviewResult(confirmedIds))

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-progress-count")).toHaveTextContent("2 / 2")
      expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
        "2 of 2 updates succeeded, 0 failed."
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
          params?.is_read === false && params?.reviewed === undefined && params?.size === 25
        )
      ).toBe(true)
    })
  })

  it.each([
    { filter: "reviewed", viewFilters: { reviewed: false }, expected: [103] },
    { filter: "all", viewFilters: { run_id: 1 }, expected: [101, 102, 103] },
    { filter: "queued", viewFilters: { reviewed: false }, expected: [101] }
  ])("matches the $filter badge to the rows opened from a saved view", async ({ filter, viewFilters, expected }) => {
    const rows = makeItems()
    rows[0].queued_for_briefing = true
    rows[1].run_id = 2
    rows[1].queued_for_briefing = true
    rows[2].run_id = 2
    rows[2].status = "ingested"
    setupFetchScrapedItemsMock(rows)
    const retained = { source_id: 1, status: "ingested", q: "Item" }
    serviceMocks.fetchWatchlistItemViews.mockResolvedValue({
      items: [{
        id: 83, watchlist_id: 42, name: "Narrow view",
        filters: { ...retained, ...viewFilters }, sort: "created_desc", is_default: false
      }]
    })
    serviceMocks.fetchScrapedItemSmartCounts.mockImplementation(async (params) => {
      const matches = rows.filter((row) =>
        (params.reviewed == null || params.reviewed === row.reviewed) &&
        (params.run_id == null || params.run_id === row.run_id))
      return {
        all: matches.length,
        reviewed: matches.filter((row) => row.reviewed).length,
        queued: matches.filter((row) =>
          row.queued_for_briefing && (params.queue_run_id == null || params.queue_run_id === row.run_id)
        ).length
      }
    })
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-103")
    fireEvent.mouseDown(screen.getByTestId("watchlists-items-view-presets-select"))
    fireEvent.click(await screen.findByText("Narrow view"))
    await waitFor(() => expect(screen.queryByTestId("watchlists-item-row-103")).toBeNull())
    const button = screen.getByTestId("watchlists-items-smart-feed-" + filter)
    await waitFor(() => expect(Number(button.textContent?.match(/\d+$/)?.[0])).toBe(expected.length))
    const count = Number(button.textContent?.match(/\d+$/)?.[0])
    fireEvent.click(button)
    await waitFor(() => expect(screen.getAllByTestId(/^watchlists-item-row-\d+$/)).toHaveLength(expected.length))
    for (const id of expected) expect(screen.getByTestId("watchlists-item-row-" + id)).toBeInTheDocument()
    expect(count).toBe(screen.getAllByTestId(/^watchlists-item-row-\d+$/).length)
    expect(serviceMocks.fetchScrapedItems).toHaveBeenLastCalledWith(expect.objectContaining(retained), expect.any(AbortSignal))
    expect(serviceMocks.fetchScrapedItemSmartCounts).toHaveBeenCalledWith(expect.objectContaining(retained), expect.any(AbortSignal))
  })

  it("keeps the selected run when saving a queued view", async () => {
    const rows = makeItems()
    rows[0].queued_for_briefing = true
    setupFetchScrapedItemsMock(rows)
    serviceMocks.fetchWatchlistRuns.mockResolvedValue({ items: [{ id: 1, job_id: 1, status: "completed" }] })
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-queued"))
    await waitFor(() => expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
      expect.objectContaining({ run_id: 1, queued_for_briefing: true }), expect.any(AbortSignal)
    ))
    fireEvent.click(screen.getByTestId("watchlists-items-view-save"))
    fireEvent.change(await screen.findByTestId("watchlists-items-view-name-input"), { target: { value: "Run queue" } })
    const saveButtons = screen.getAllByRole("button", { name: "Save view" })
    fireEvent.click(saveButtons[saveButtons.length - 1])
    await waitFor(() => expect(serviceMocks.createWatchlistItemView).toHaveBeenCalledWith(
      42, expect.objectContaining({ filters: { smart_filter: "queued", run_id: 1 } })
    ))
  })

  it("keeps every saved criterion when remounting, freezing all matches and saving", { timeout: 30000 }, async () => {
    const filters = {
      is_read: false, reviewed: false, run_id: 1, job_id: 1,
      since: "2025-01-01T00:00:00Z", until: "2026-03-01T00:00:00Z",
      has_alert: true, alert_rule_id: 2, alert_status: "unread", alert_severity: "high",
      queued_for_briefing: false, status: "ingested", source_id: 1, q: "tech"
    }
    const view = { id: 84, watchlist_id: 42, name: "Exact scope", filters, sort: "published_desc", is_default: true }
    serviceMocks.fetchWatchlistItemViews.mockResolvedValue({ items: [view] })
    const { unmount } = render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    fireEvent.mouseDown(screen.getByTestId("watchlists-items-view-presets-select"))
    fireEvent.click(await screen.findByText("Exact scope"))
    await waitFor(() => expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
      expect.objectContaining({ ...filters, watchlist_id: 42, sort: "published_desc" }), expect.any(AbortSignal)
    ))
    unmount()
    serviceMocks.fetchScrapedItems.mockClear()
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-102")
    expect(serviceMocks.fetchScrapedItems.mock.calls[0][0]).toMatchObject(filters)
    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))
    await waitFor(() => expect(serviceMocks.freezeReaderSelection).toHaveBeenCalledWith({
      origin: "saved_view", action: "review", ids: ["entry-102"]
    }, expect.any(AbortSignal)))
    expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(expect.objectContaining({ ...filters, size: 200 }), expect.any(AbortSignal))
    fireEvent.click(screen.getByTestId("watchlists-items-view-save"))
    await waitFor(() => expect(serviceMocks.updateWatchlistItemView).toHaveBeenCalledWith(
      42, 84, expect.objectContaining({ filters, sort: "published_desc", is_default: true })
    ))
  })

  it("excludes diagnostic rows from page and filtered targets", async () => {
    const rows = makeItems()
    rows[0].reader_eligible = false
    setupFetchScrapedItemsMock(rows)
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))
    await waitFor(() => expect(confirmedIds).toEqual(["entry-102"]))
    await waitFor(() => expect(screen.getByTestId("watchlists-items-mark-page")).toBeDisabled())
  })

  it("separates Needs review from Unread and preserves reviewed=false in legacy views", { timeout: 15000 }, async () => {
    serviceMocks.fetchWatchlistItemViews.mockResolvedValue({
      items: [
        { id: 80, watchlist_id: 42, name: "Legacy triage", filters: { reviewed: false, q: "legacy" }, sort: "created_desc" },
        { id: 81, watchlist_id: 42, name: "Unread triage", filters: { smart_filter: "unread" }, sort: "created_desc" },
        { id: 82, watchlist_id: 42, name: "Combined triage", filters: { smart_filter: "unread", reviewed: false }, sort: "created_desc" }
      ]
    })
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    const select = screen.getByTestId("watchlists-items-view-presets-select")
    fireEvent.mouseDown(select)
    fireEvent.click(await screen.findByText("Legacy triage"))
    expect(await screen.findByTestId("watchlists-item-row-101")).toHaveTextContent("Read · Needs review")
    expect(screen.queryByTestId("watchlists-item-row-103")).toBeNull()
    expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(expect.objectContaining({ reviewed: false }), expect.any(AbortSignal))
    fireEvent.mouseDown(select)
    fireEvent.click(await screen.findByText("Unread triage"))
    expect(await screen.findByTestId("watchlists-item-row-103")).toHaveTextContent("Unread · Reviewed")
    expect(screen.queryByTestId("watchlists-item-row-101")).toBeNull()
    expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(expect.objectContaining({ is_read: false }), expect.any(AbortSignal))
    fireEvent.mouseDown(select)
    fireEvent.click(await screen.findByText("Combined triage"))
    expect(await screen.findByTestId("watchlists-item-row-102")).toHaveTextContent("Unread · Needs review")
    expect(screen.queryByTestId("watchlists-item-row-103")).toBeNull()
    expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(expect.objectContaining({ is_read: false, reviewed: false }), expect.any(AbortSignal))
    fireEvent.click(screen.getByTestId("watchlists-items-view-save"))
    await waitFor(() => expect(serviceMocks.updateWatchlistItemView).toHaveBeenCalledWith(
      42, 82, expect.objectContaining({ filters: { smart_filter: "unread", reviewed: false } })
    ))
  })

  it.each([
    ["Mark read", "read", ["entry-101", "entry-102", "entry-103"]],
    ["Mark unread", "unread", ["entry-101", "entry-102", "entry-103"]],
    ["Remove review", "unreview", ["entry-103"]],
    ["Mark read and reviewed", "read_and_review", ["entry-101", "entry-102", "entry-103"]]
  ])("honors explicit %s even for entries already at that read value", async (label, action, ids) => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    fireEvent.mouseDown(screen.getByTestId("watchlists-items-batch-action"))
    const options = await screen.findAllByText(label as string)
    fireEvent.click(options[options.length - 1])
    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))
    await waitFor(() => expect(serviceMocks.freezeReaderSelection).toHaveBeenCalledWith({
      origin: "source", action, ids
    }, expect.any(AbortSignal)))
    expect(serviceMocks.applyReaderAction).toHaveBeenCalledWith({
      action, selection_id: "snapshot", operation_id: expect.any(String)
    }, expect.any(AbortSignal))
  })

  it("refreshes a previously opened unread feed after marking an update read", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-unread"))
    await screen.findByTestId("watchlists-item-row-102")
    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-all"))
    fireEvent.click(await screen.findByRole("button", { name: "Open update: Item Two" }))
    fireEvent.click(screen.getByRole("button", { name: "Mark read" }))
    await waitFor(() => expect(screen.getByTestId("watchlists-item-row-review-state-102"))
      .toHaveTextContent("Read · Needs review"))
    fireEvent.click(screen.getByTestId("watchlists-items-smart-feed-unread"))
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-103")).toBeInTheDocument()
      expect(screen.queryByTestId("watchlists-item-row-102")).toBeNull()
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
        }), expect.any(AbortSignal)
      )
    })

    fireEvent.click(await screen.findByTestId("watchlists-item-open-alerts"))
    expect(useWatchlistsStore.getState().activeTab).toBe("alerts")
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
    serviceMocks.applyReaderAction.mockImplementationOnce(async () => {
      const rows = makeItems()
      rows[0].reviewed = true
      setupFetchScrapedItemsMock(rows)
      return reviewResult(["entry-101"], ["entry-102"])
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-page"))

    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })

    await waitFor(() => {
      expect(uiMocks.messageWarning).toHaveBeenCalledWith(
        "0 skipped, 0 pending, 1 failed."
      )
    })

    expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Reviewed")
    expect(screen.getByTestId("watchlists-item-row-review-state-102")).toHaveTextContent("Unread")
    expect(screen.getByTestId("watchlists-items-batch-retry-failed")).toHaveTextContent(
      "Retry 1 failed"
    )
  })

  it("retries failed batch updates from the recovery entrypoint", async () => {
    serviceMocks.applyReaderAction.mockImplementationOnce(async () => {
      const rows = makeItems()
      rows[0].reviewed = true
      setupFetchScrapedItemsMock(rows)
      return reviewResult(["entry-101"], ["entry-102"])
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
      expect(serviceMocks.freezeReaderSelection).toHaveBeenLastCalledWith({
        ids: ["entry-102"], origin: "source", action: "review"
      }, expect.any(AbortSignal))
      expect(screen.getByTestId("watchlists-item-row-review-state-102")).toHaveTextContent("Reviewed")
      expect(screen.queryByTestId("watchlists-items-batch-retry-failed")).not.toBeInTheDocument()
    })
  })

  it("freezes all matching pages before confirming a thousand-item review", async () => {
    const highVolumeItems = Array.from({ length: 1200 }, (_item, index) => {
      const id = index + 1
      const uid = "entry-" + id
      const minute = String(index % 60).padStart(2, "0")
      return {
        id, uid, reader_ready: true, reader_eligible: true,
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

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-1")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })

    await waitFor(() => {
      expect(serviceMocks.applyReaderAction).toHaveBeenCalled()
    })
    expectAllFilteredBatchPayload()
    expect(serviceMocks.updateScrapedItem).not.toHaveBeenCalled()
    expect(confirmedIds).toHaveLength(1200)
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
    const rows = Array.from({ length: 27 }, (_, i) => ({ ...makeItems()[0], id: i + 1, uid: `entry-${i + 1}` }))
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

  it("marks all filtered items as reviewed with scoped confirmation messaging", async () => {
    const largeUnreadSet: ScrapedItem[] = Array.from({ length: 45 }, (_value, index) => ({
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
      all: 45,
      today: 45,
      today_unread: 45,
      unread: 45,
      reviewed: 0,
      queued: 0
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
    expect(confirmConfig?.title).toBe("Mark reviewed")
    expect(confirmConfig?.content).toBe(
      "all filtered updates · Feed entries (45) · Collections articles (0) · Skipped links (0)"
    )

    await waitFor(() => {
      expect(serviceMocks.applyReaderAction).toHaveBeenCalled()
    })
    expectAllFilteredBatchPayload()
    expect(confirmedIds).toHaveLength(45)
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
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })
    const confirmConfig = uiMocks.modalConfirm.mock.calls[0]?.[0] as Record<string, unknown>
    expect(confirmConfig?.content).toBe(
      "all filtered updates · Feed entries (1) · Collections articles (0) · Skipped links (0)"
    )

    await waitFor(() => {
      expect(serviceMocks.applyReaderAction).toHaveBeenCalled()
    })
    expectAllFilteredBatchPayload({
      queued_for_briefing: true,
      run_id: 1
    })
    expect(confirmedIds).toEqual(["entry-101"])
  })

  it("rejects a truncated filtered result before freezing any targets", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    serviceMocks.fetchScrapedItems.mockResolvedValueOnce({ items: makeItems().slice(0, 2), total: 3, has_more: false })
    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))
    await waitFor(() => expect(uiMocks.messageWarning).toHaveBeenCalledWith(
      "Some updates are unavailable. Refresh or narrow the filters and try again."
    ))
    expect(serviceMocks.freezeReaderSelection).not.toHaveBeenCalled()
    expect(serviceMocks.applyReaderAction).not.toHaveBeenCalled()
  })

  it("refuses all-filtered work larger than the supported selection", async () => {
    serviceMocks.fetchScrapedItems.mockResolvedValue({ items: makeItems(), total: 5001, has_more: true })
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))
    await waitFor(() => expect(uiMocks.messageWarning).toHaveBeenCalledWith(expect.stringContaining("5,000")))
    expect(serviceMocks.freezeReaderSelection).not.toHaveBeenCalled()
    expect(serviceMocks.applyReaderAction).not.toHaveBeenCalled()
  })

  it("shows partial-failure feedback and keeps failed selections for retry", async () => {
    serviceMocks.applyReaderAction.mockImplementationOnce(async () => {
      const rows = makeItems()
      rows[0].reviewed = true
      setupFetchScrapedItemsMock(rows)
      return reviewResult(["entry-101"], ["entry-102"])
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))
    fireEvent.click(screen.getByTestId("watchlists-items-mark-selected"))

    await waitFor(() => {
      expect(serviceMocks.freezeReaderSelection).toHaveBeenCalledWith({
        ids: ["entry-101", "entry-102"], origin: "source", action: "review"
      }, expect.any(AbortSignal))
    })

    expect(uiMocks.messageWarning).toHaveBeenCalledWith(
      "0 skipped, 0 pending, 1 failed."
    )
    expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Reviewed")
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

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-800")).toBeInTheDocument()
    })

    const start = performance.now()
    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(
      () => {
        expect(serviceMocks.applyReaderAction).toHaveBeenCalledTimes(1)
      },
      { timeout: 15000 }
    )
    expect(confirmedIds).toHaveLength(240)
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
    const pendingBatch = createDeferred<ReturnType<typeof reviewResult>>()
    serviceMocks.applyReaderAction.mockReturnValue(pendingBatch.promise)

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-900")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-mark-all-filtered"))

    await waitFor(() => {
      expect(serviceMocks.applyReaderAction).toHaveBeenCalledTimes(1)
    })

    expect(screen.getByTestId("watchlists-items-batch-progress-panel")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-batch-progress-count")).toHaveTextContent("0 / 45")
    expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
      "Processing 0 of 45 items"
    )

    pendingBatch.resolve(reviewResult(confirmedIds))

    await waitFor(
      () => {
        expect(screen.getByTestId("watchlists-items-batch-progress-count")).toHaveTextContent("45 / 45")
      },
      { timeout: 15000 }
    )
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
        "45 of 45 updates succeeded, 0 failed."
      )
    })
  })

  it("offers retry for failed batch items and reconciles selection after successful retry", async () => {
    serviceMocks.applyReaderAction.mockImplementationOnce(async () => {
      const rows = makeItems()
      rows[0].reviewed = true
      setupFetchScrapedItemsMock(rows)
      return reviewResult(["entry-101"], ["entry-102"])
    })

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))
    fireEvent.click(screen.getByTestId("watchlists-items-mark-selected"))

    await waitFor(() => {
      expect(serviceMocks.freezeReaderSelection).toHaveBeenCalledWith({
        ids: ["entry-101", "entry-102"], origin: "source", action: "review"
      }, expect.any(AbortSignal))
    })

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
        "1 of 2 updates succeeded, 1 failed."
      )
    })

    const retryButton = screen.getByTestId("watchlists-items-batch-retry-failed")
    fireEvent.click(retryButton)

    await waitFor(() => {
      expect(serviceMocks.freezeReaderSelection).toHaveBeenLastCalledWith({
        ids: ["entry-102"], origin: "source", action: "review"
      }, expect.any(AbortSignal))
    })
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-review-state-102")).toHaveTextContent(
        "Reviewed"
      )
    })

    expect(screen.getByTestId("watchlists-items-selected-count")).toHaveTextContent("0 selected")
    expect(screen.getByTestId("watchlists-items-batch-progress-summary")).toHaveTextContent(
      "1 of 1 updates succeeded, 0 failed."
    )
  })
})
