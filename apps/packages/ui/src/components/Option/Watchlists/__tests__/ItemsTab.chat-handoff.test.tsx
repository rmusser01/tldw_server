// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi, type Mock } from "vitest"
import { fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { ItemsTab } from "../ItemsTab/ItemsTab"
import { useWatchlistsStore } from "@/store/watchlists"

const serviceMocks = vi.hoisted(() => ({
  createWatchlistOutput: vi.fn(),
  fetchScrapedItemSmartCounts: vi.fn(),
  fetchWatchlistGroups: vi.fn(),
  fetchWatchlistSources: vi.fn(),
  fetchWatchlistRuns: vi.fn(),
  fetchScrapedItems: vi.fn(),
  saveWatchlistItemToReadingList: vi.fn(),
  updateScrapedItem: vi.fn()
}))

const settingsMocks = vi.hoisted(() => ({
  setSetting: vi.fn()
}))

const navigationMocks = vi.hoisted(() => ({
  navigate: vi.fn()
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

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>(
    "react-router-dom"
  )
  return {
    ...actual,
    useNavigate: () => navigationMocks.navigate
  }
})

vi.mock("@/services/watchlists", () => ({
  createWatchlistOutput: (...args: unknown[]) => serviceMocks.createWatchlistOutput(...args),
  fetchScrapedItemSmartCounts: (...args: unknown[]) =>
    serviceMocks.fetchScrapedItemSmartCounts(...args),
  fetchWatchlistGroups: (...args: unknown[]) => serviceMocks.fetchWatchlistGroups(...args),
  fetchWatchlistSources: (...args: unknown[]) => serviceMocks.fetchWatchlistSources(...args),
  fetchWatchlistRuns: (...args: unknown[]) => serviceMocks.fetchWatchlistRuns(...args),
  fetchScrapedItems: (...args: unknown[]) => serviceMocks.fetchScrapedItems(...args),
  saveWatchlistItemToReadingList: (...args: unknown[]) =>
    serviceMocks.saveWatchlistItemToReadingList(...args),
  updateScrapedItem: (...args: unknown[]) => serviceMocks.updateScrapedItem(...args)
}))

vi.mock("@/services/settings", () => ({
  setSetting: (...args: unknown[]) => settingsMocks.setSetting(...args)
}))

const makeItems = () => [
  {
    id: 101,
    run_id: 1,
    job_id: 1,
    source_id: 1,
    url: "https://example.com/one",
    title: "Item One",
    summary: "Summary one",
    content: "Full content of item one",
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
    content: "Full content of item two",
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
    title: null,
    summary: null,
    content: null,
    tags: ["tech"],
    status: "ingested",
    reviewed: true,
    queued_for_briefing: false,
    created_at: "2026-02-18T08:20:00Z",
    published_at: "2026-02-18T08:20:00Z"
  },
  {
    id: 104,
    run_id: 1,
    job_id: 1,
    source_id: 1,
    url: "https://example.com/filtered-noise",
    title: "Filtered Noise Item",
    summary: "Should be excluded by default",
    content: "Filtered out content",
    tags: ["tech"],
    status: "filtered",
    reviewed: false,
    queued_for_briefing: false,
    created_at: "2026-02-18T08:25:00Z",
    published_at: "2026-02-18T08:25:00Z"
  },
  {
    id: 105,
    run_id: 1,
    job_id: 1,
    source_id: 1,
    url: "https://example.com/dup-noise",
    title: "Duplicate Noise Item",
    summary: "Duplicate summary",
    content: "Duplicate content",
    tags: ["tech"],
    status: "duplicate",
    reviewed: false,
    queued_for_briefing: false,
    created_at: "2026-02-18T08:26:00Z",
    published_at: "2026-02-18T08:26:00Z"
  }
]

const setupFetchScrapedItemsMock = (listItems = makeItems()) => {
  ;(serviceMocks.fetchScrapedItems as Mock).mockImplementation(
    async (params?: Record<string, unknown>) => {
      const filteredItems = listItems.filter((item) => {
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
          params?.include_noise === false &&
          !params?.status &&
          (item.status === "filtered" || item.status === "duplicate")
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
    }
  )
}

describe("ItemsTab chat handoff", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    useWatchlistsStore.getState().resetStore()
    ;(serviceMocks.fetchScrapedItemSmartCounts as Mock).mockResolvedValue({
      all: 3,
      today: 3,
      today_unread: 2,
      unread: 2,
      reviewed: 1,
      queued: 0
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

    serviceMocks.fetchWatchlistGroups.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 200,
      has_more: false
    })
    serviceMocks.saveWatchlistItemToReadingList.mockResolvedValue({
      id: 777,
      url: "https://example.com/one",
      title: "Item One"
    })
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

    settingsMocks.setSetting.mockResolvedValue(undefined)

    uiMocks.modalConfirm.mockImplementation((config: Record<string, unknown>) => {
      const onOk = config?.onOk
      if (typeof onOk === "function") {
        return Promise.resolve(onOk())
      }
      return undefined
    })
  })

  it("shows Chat button in action bar for selected item", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    // Select an item with content
    fireEvent.click(screen.getByTestId("watchlists-item-row-101"))

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item One")
    })

    // The Chat button should be visible in the action bar
    const chatButton = screen.getByTestId("watchlists-item-chat-about")
    expect(chatButton).toBeInTheDocument()
    expect(chatButton).not.toBeDisabled()
  })

  it("disables Chat button when item has no usable content", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-103")).toBeInTheDocument()
    })

    // Select the item with no title, summary, or content. Selection lives on
    // the row's inner "Open update" button, not the wrapper div.
    fireEvent.click(
      within(screen.getByTestId("watchlists-item-row-103")).getByRole("button", {
        name: /open update/i
      })
    )

    await waitFor(() => {
      const chatButton = screen.getByTestId("watchlists-item-chat-about")
      expect(chatButton).toBeDisabled()
    })
  })

  it("stores handoff payload and dispatches event on Chat click", async () => {
    const dispatchSpy = vi.spyOn(window, "dispatchEvent")

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    // Ensure item 101 is selected in the reader
    fireEvent.click(screen.getByTestId("watchlists-item-row-101"))

    const chatButton = screen.getByTestId("watchlists-item-chat-about")
    fireEvent.click(chatButton)

    await waitFor(() => {
      expect(settingsMocks.setSetting).toHaveBeenCalled()
    })

    // Verify setSetting was called with the correct payload structure
    const setSettingCall = settingsMocks.setSetting.mock.calls[0]
    const payload = setSettingCall[1]
    expect(payload).toHaveProperty("articles")
    expect(payload.articles).toHaveLength(1)
    expect(payload.articles[0]).toMatchObject({
      title: "Item One",
      url: "https://example.com/one",
      sourceType: "item"
    })

    // Verify the custom event was dispatched
    const customEvents = dispatchSpy.mock.calls.filter(
      ([event]) => event instanceof CustomEvent && event.type === "tldw:discuss-watchlist"
    )
    expect(customEvents).toHaveLength(1)
    const eventDetail = (customEvents[0][0] as CustomEvent).detail
    expect(eventDetail.articles).toHaveLength(1)
    expect(eventDetail.articles[0].title).toBe("Item One")

    dispatchSpy.mockRestore()
  })

  it("navigates to /chat with returnPath and strips HTML on Chat click", async () => {
    setupFetchScrapedItemsMock([
      {
        ...makeItems()[0],
        content: "<p>Hello <strong>analyst</strong></p><script>alert(1)</script>"
      }
    ])
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-item-row-101"))

    const chatButton = screen.getByTestId("watchlists-item-chat-about")
    fireEvent.click(chatButton)

    await waitFor(() => {
      expect(navigationMocks.navigate).toHaveBeenCalledWith("/chat")
    })

    const setSettingCall = settingsMocks.setSetting.mock.calls[0]
    const payload = setSettingCall[1]
    expect(payload.returnPath).toBe("/watchlists?tab=updates&item_id=101")
    expect(payload.articles[0].content).toBe("Hello analyst")
    expect(payload.articles[0].content).not.toContain("<p>")
    expect(payload.articles[0].content).not.toContain("<script>")
  })

  it("enforces WATCHLIST_CHAT_CONTENT_WARN_THRESHOLD on single-item chat handoff", async () => {
    setupFetchScrapedItemsMock([
      {
        ...makeItems()[0],
        content: "x".repeat(85_000)
      }
    ])
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-item-chat-about"))

    await waitFor(() => {
      expect(uiMocks.modalConfirm).toHaveBeenCalled()
    })
    await waitFor(() => {
      expect(navigationMocks.navigate).toHaveBeenCalledWith("/chat")
    })
  })

  it("requests server-side noise exclusion by default and includes hidden items when Show hidden is checked", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
      expect.objectContaining({ include_noise: false }),
      expect.any(AbortSignal)
    )
    expect(serviceMocks.fetchScrapedItemSmartCounts).toHaveBeenCalledWith(
      expect.objectContaining({ include_noise: false, today_since: expect.any(String) }),
      expect.any(AbortSignal)
    )
    expect(screen.queryByTestId("watchlists-item-row-104")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-item-row-105")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-items-pipeline-filters-toggle"))
    fireEvent.click(screen.getByTestId("watchlists-items-show-hidden"))

    await waitFor(() => {
      expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
        expect.objectContaining({ include_noise: true }),
        expect.any(AbortSignal)
      )
    })
    expect(await screen.findByTestId("watchlists-item-row-104")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-item-row-105")).toBeInTheDocument()
  })

  it("saves the selected article to Reading List and shows a confirmation toast", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-item-more-actions"))
    const saveButton = screen.getByTestId("watchlists-item-save-reading-list")
    fireEvent.click(saveButton)

    await waitFor(() => {
      expect(serviceMocks.saveWatchlistItemToReadingList).toHaveBeenCalledWith(
        expect.objectContaining({
          id: 101,
          url: "https://example.com/one",
          title: "Item One"
        })
      )
    })
    expect(uiMocks.messageSuccess).toHaveBeenCalled()
  })

  it("shows Chat about selected with count when items are checked", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    // Check two items via their checkboxes
    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    fireEvent.click(screen.getByTestId("watchlists-item-select-102"))

    const selectionBar = screen.getByTestId("watchlists-items-selection-bar")
    expect(within(selectionBar).getByTestId("watchlists-items-selected-count")).toHaveTextContent(
      "2 selected"
    )
    const chatSelectedButton = within(selectionBar).getByTestId("watchlists-items-chat-selected")
    expect(chatSelectedButton).toHaveAccessibleName("Chat")
    expect(chatSelectedButton).not.toBeDisabled()

    fireEvent.click(chatSelectedButton)

    await waitFor(() => {
      expect(navigationMocks.navigate).toHaveBeenCalledWith("/chat")
    })
    const payload = settingsMocks.setSetting.mock.calls[0][1]
    expect(payload.articles.map((article: { title?: string }) => article.title)).toEqual([
      "Item One",
      "Item Two"
    ])
  })

  it("offers Chat about selected only while items are checked", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    expect(screen.queryByTestId("watchlists-items-chat-selected")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    expect(screen.getByTestId("watchlists-items-chat-selected")).not.toBeDisabled()

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    expect(screen.queryByTestId("watchlists-items-chat-selected")).not.toBeInTheDocument()
  })
})
