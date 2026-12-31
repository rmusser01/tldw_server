// @vitest-environment jsdom

import React from "react"
import { ConfigProvider } from "antd"
import i18next from "i18next"
import { beforeAll, beforeEach, describe, expect, it, vi, type Mock } from "vitest"
import { fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import userEvent from "@testing-library/user-event"
import { ItemsTab } from "../ItemsTab"
import { useWatchlistsStore } from "@/store/watchlists"
import commonEn from "@/assets/locale/en/common.json"
import watchlistsEn from "@/assets/locale/en/watchlists.json"

const serviceMocks = vi.hoisted(() => ({
  fetchScrapedItemSmartCounts: vi.fn(),
  fetchWatchlistSources: vi.fn(),
  fetchWatchlistRuns: vi.fn(),
  fetchScrapedItems: vi.fn(),
  updateScrapedItem: vi.fn(),
  checkWatchlistSourcesNow: vi.fn(),
  fetchItemStories: vi.fn()
}))

const uiMocks = vi.hoisted(() => ({
  messageSuccess: vi.fn(),
  messageInfo: vi.fn(),
  messageWarning: vi.fn(),
  messageError: vi.fn(),
  i18nRef: { current: null as ReturnType<typeof i18next.createInstance> | null },
  translate: (
    key: string,
    fallbackOrOptions?: string | { defaultValue?: string },
    maybeOptions?: Record<string, unknown>
  ) => {
    const fallback = typeof fallbackOrOptions === "string"
      ? fallbackOrOptions
      : fallbackOrOptions?.defaultValue
    return uiMocks.i18nRef.current?.t(key, { defaultValue: fallback, ...maybeOptions }) ?? key
  }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: uiMocks.translate
  })
}))

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  return {
    ...actual,
    message: {
      success: (...args: unknown[]) => uiMocks.messageSuccess(...args),
      info: (...args: unknown[]) => uiMocks.messageInfo(...args),
      warning: (...args: unknown[]) => uiMocks.messageWarning(...args),
      error: (...args: unknown[]) => uiMocks.messageError(...args)
    }
  }
})

vi.mock("@/services/watchlists", () => ({
  fetchScrapedItemSmartCounts: (...args: unknown[]) =>
    serviceMocks.fetchScrapedItemSmartCounts(...args),
  fetchWatchlistSources: (...args: unknown[]) => serviceMocks.fetchWatchlistSources(...args),
  fetchWatchlistRuns: (...args: unknown[]) => serviceMocks.fetchWatchlistRuns(...args),
  fetchScrapedItems: (...args: unknown[]) => serviceMocks.fetchScrapedItems(...args),
  updateScrapedItem: (...args: unknown[]) => serviceMocks.updateScrapedItem(...args),
  checkWatchlistSourcesNow: (...args: unknown[]) => serviceMocks.checkWatchlistSourcesNow(...args),
  fetchItemStories: (...args: unknown[]) => serviceMocks.fetchItemStories(...args)
}))

describe("ItemsTab reading layout", () => {
  beforeAll(async () => {
    const instance = i18next.createInstance()
    await instance.init({
      lng: "en",
      fallbackLng: false,
      resources: { en: { common: commonEn, watchlists: watchlistsEn } },
      ns: ["watchlists", "common"],
      defaultNS: "watchlists",
      interpolation: { escapeValue: false }
    })
    uiMocks.i18nRef.current = instance
  })

  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    useWatchlistsStore.getState().resetStore()
    ;(serviceMocks.fetchScrapedItemSmartCounts as Mock).mockResolvedValue({
      all: 2,
      today: 2,
      today_unread: 2,
      unread: 2,
      reviewed: 0,
      queued: 0
    })
    ;(serviceMocks.fetchWatchlistRuns as Mock).mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 200,
      has_more: false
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
          name: "BBC",
          url: "https://bbc.example/rss.xml",
          source_type: "rss",
          active: true,
          tags: ["tech"],
          created_at: "2026-02-18T07:00:00Z",
          updated_at: "2026-02-18T07:00:00Z",
          last_scraped_at: "2026-02-18T08:00:00Z",
          status: "healthy"
        },
        {
          id: 2,
          name: "NPR",
          url: "https://npr.example/rss.xml",
          source_type: "rss",
          active: true,
          tags: ["news"],
          created_at: "2026-02-18T07:00:00Z",
          updated_at: "2026-02-18T07:00:00Z",
          last_scraped_at: "2026-02-18T08:00:00Z",
          status: "healthy"
        },
        {
          id: 3,
          name: "The Guardian",
          url: "https://guardian.example/rss.xml",
          source_type: "rss",
          active: true,
          tags: ["news"],
          created_at: "2026-02-18T07:00:00Z",
          updated_at: "2026-02-18T07:00:00Z",
          last_scraped_at: "2026-02-18T08:00:00Z",
          status: "healthy"
        }
      ],
      total: 3,
      page: 1,
      size: 200,
      has_more: false
    })

    const reviewedItemIds = new Set<number>()
    ;(serviceMocks.fetchScrapedItems as Mock).mockImplementation(async (params?: Record<string, unknown>) => {
      if (params?.size === 1) {
        if (params?.reviewed === false) return { items: [], total: 2, page: 1, size: 1, has_more: false }
        if (params?.reviewed === true) return { items: [], total: 0, page: 1, size: 1, has_more: false }
        return { items: [], total: 2, page: 1, size: 1, has_more: false }
      }
      return {
        items: [
          {
            id: 101,
            run_id: 1,
            job_id: 1,
            source_id: 1,
            url: "https://example.com/one",
            title: "BBC title",
            summary: `Summary one. ${"Additional description text. ".repeat(7)}End of feed description.`,
            content: `<p>Article opening ${"word ".repeat(497)}limit overflow</p>`,
            tags: ["tech"],
            status: "ingested",
            reviewed: reviewedItemIds.has(101),
            created_at: "2026-02-18T08:00:00Z",
            published_at: "2026-02-18T08:00:00Z"
          },
          {
            id: 102,
            run_id: 1,
            job_id: 1,
            source_id: 2,
            url: "https://example.com/two",
            title: "NPR title",
            summary: "Summary two",
            tags: ["tech"],
            status: "error",
            reviewed: false,
            created_at: "2026-02-18T08:10:00Z",
            published_at: "2026-02-18T08:10:00Z"
          },
          {
            id: 103,
            run_id: 1,
            job_id: 1,
            source_id: 3,
            url: "https://example.com/three",
            title: "Guardian title",
            summary: "Summary three",
            tags: ["news"],
            status: "ingested",
            reviewed: false,
            created_at: "2026-02-18T08:20:00Z",
            published_at: "2026-02-18T08:20:00Z"
          }
        ],
        total: 3,
        page: Number(params?.page || 1),
        size: Number(params?.size || 25),
        has_more: false
      }
    })

    ;(serviceMocks.updateScrapedItem as Mock).mockImplementation(async (itemId: number, { reviewed }: { reviewed: boolean }) => {
      if (reviewed) reviewedItemIds.add(itemId)
      else reviewedItemIds.delete(itemId)
      return { id: itemId, reviewed }
    })
  })

  const setNarrow = (narrow: boolean) => {
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: narrow,
      media: query,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn()
    }))
  }
  const scrolled: Element[] = []
  beforeEach(() => {
    scrolled.length = 0
    Element.prototype.scrollIntoView = function scrollIntoView() { scrolled.push(this) }
    setNarrow(false)
  })

  it("hides its narrow-screen controls from a wrapper, because antd buttons override display utilities", async () => {
    render(<ItemsTab />)
    const toggle = await screen.findByTestId("watchlists-items-filters-toggle")
    expect(toggle).not.toHaveClass("xl:hidden")
    expect(toggle.parentElement).toHaveClass("xl:hidden")
    const back = await screen.findByText("Back to list", {}, { timeout: 5000 }).then((label) => label.closest("button")!)
    expect(back).not.toHaveClass("lg:hidden")
    expect(back.parentElement).toHaveClass("lg:hidden")
  })

  it("keeps the selected update in view when moving with j and k", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    fireEvent.keyDown(document.body, { key: "j" })
    await waitFor(() => expect(scrolled).toContain(screen.getByTestId("watchlists-item-row-102")))
    scrolled.length = 0
    fireEvent.keyDown(document.body, { key: "k" })
    await waitFor(() => expect(scrolled).toContain(screen.getByTestId("watchlists-item-row-101")))
  })

  it("opens the article in a slide-over drawer with Prev/Next and Close on a narrow screen", async () => {
    setNarrow(true)
    render(<ItemsTab />)

    fireEvent.click(
      within(await screen.findByTestId("watchlists-item-row-102")).getByRole("button", {
        name: "Open update: NPR title"
      })
    )
    expect(
      await screen.findByTestId("watchlists-items-mobile-reader-drawer")
    ).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-mobile-reader-prev")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-mobile-reader-next")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-items-mobile-reader-close"))
    await waitFor(() =>
      expect(screen.queryByTestId("watchlists-items-mobile-reader-drawer")).not.toBeInTheDocument()
    )
  })

  it("does not scroll the page when an article is opened beside the list", async () => {
    render(<ItemsTab />)
    fireEvent.click(within(await screen.findByTestId("watchlists-item-row-102")).getByRole("button", { name: "Open update: NPR title" }))
    const reader = await screen.findByTestId("watchlists-item-reader")
    expect(within(reader).getByRole("heading", { name: "NPR title", level: 2 })).toBeInTheDocument()
    expect(scrolled).not.toContain(screen.getByTestId("watchlists-items-reader-pane"))
  })

  const openUpdate = async (id: number, title: string) => {
    fireEvent.click(within(await screen.findByTestId(`watchlists-item-row-${id}`)).getByRole("button", { name: `Open update: ${title}` }))
    await screen.findByRole("heading", { name: title, level: 2 })
  }

  it("starts at the top when another update is opened beside the list", async () => {
    render(<ItemsTab />)
    await openUpdate(102, "NPR title")
    const pane = screen.getByTestId("watchlists-items-reader-pane")
    pane.scrollTop = 800

    await openUpdate(103, "Guardian title")
    expect(pane.scrollTop).toBe(0)
  })

  it("starts at the top when moving to the next update in the narrow-screen drawer", async () => {
    setNarrow(true)
    render(<ItemsTab />)
    await openUpdate(102, "NPR title")
    const drawerBody = screen.getByTestId("watchlists-item-reader").closest<HTMLElement>(".ant-drawer-body")!
    drawerBody.scrollTop = 800

    fireEvent.click(screen.getByTestId("watchlists-items-mobile-reader-next"))
    await screen.findByRole("heading", { name: "Guardian title", level: 2 })
    expect(drawerBody.scrollTop).toBe(0)
  })

  it("keeps the reading position when the open update is marked read", async () => {
    render(<ItemsTab />)
    await openUpdate(101, "BBC title")
    const pane = screen.getByTestId("watchlists-items-reader-pane")
    pane.scrollTop = 800

    fireEvent.click(within(pane).getByRole("button", { name: "Mark as read" }))
    await within(pane).findByRole("button", { name: "Mark as unread" })
    expect(pane.scrollTop).toBe(800)
  })

  it("remembers how many description rows the reader wants to see", async () => {
    const user = userEvent.setup()
    const view = render(<ItemsTab />)
    const row = await screen.findByTestId("watchlists-item-row-101")
    const description = within(row).getByText(/^Summary one/)
    expect(description.style.getPropertyValue("-webkit-line-clamp")).toBe("2")

    fireEvent.click(screen.getByTestId("watchlists-items-pipeline-filters-toggle"))
    await user.click(screen.getByRole("combobox", { name: "Description rows" }))
    expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual(["2", "3", "4", "5"])
    await user.click(screen.getByRole("option", { name: "5" }))
    expect(description.style.getPropertyValue("-webkit-line-clamp")).toBe("5")
    expect(description).toHaveTextContent("End of feed description.")

    view.unmount()
    render(<ItemsTab />)
    const restoredRow = await screen.findByTestId("watchlists-item-row-101")
    expect(within(restoredRow).getByText(/^Summary one/).style.getPropertyValue("-webkit-line-clamp")).toBe("5")
  })

  it("does not obstruct the desktop split-pane reader with hover or focus popovers while keeping selection", async () => {
    const user = userEvent.setup()
    render(<ConfigProvider theme={{ token: { motion: false } }}><ItemsTab /></ConfigProvider>)
    const current = await screen.findByRole("button", { name: "Open update: Guardian title" })
    fireEvent.click(current)
    const article = await screen.findByRole("button", { name: "Open update: BBC title" })
    await user.hover(article)
    fireEvent.focus(article)

    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument()
    expect(article).toHaveAttribute("aria-pressed", "false")
    expect(current).toHaveAttribute("aria-pressed", "true")
    expect(serviceMocks.updateScrapedItem).not.toHaveBeenCalled()
  })

  it("shows the selection bar automatically when items are checked and hides it when cleared", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    const tools = screen.getByTestId("watchlists-items-tools")
    expect(tools.tagName).not.toBe("DETAILS")
    expect(screen.queryByTestId("watchlists-items-selection-bar")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    const selectionBar = await screen.findByTestId("watchlists-items-selection-bar")
    expect(selectionBar).toBeInTheDocument()

    fireEvent.click(within(selectionBar).getByTestId("watchlists-items-clear-selected"))
    await waitFor(() =>
      expect(screen.queryByTestId("watchlists-items-selection-bar")).not.toBeInTheDocument()
    )
  })

  it("selects a deep-jumped item from the store and resets restrictive filters", async () => {
    useWatchlistsStore.getState().setItemsSmartFilter("unread")
    useWatchlistsStore.getState().setItemsStatusFilter("ingested")
    useWatchlistsStore.getState().jumpToWatchlistItem({ itemId: 102, sourceId: 2, searchQuery: "NPR" })

    expect(useWatchlistsStore.getState().itemsSmartFilter).toBe("all")
    expect(useWatchlistsStore.getState().itemsStatusFilter).toBe("all")
    expect(useWatchlistsStore.getState().itemsSelectedItemId).toBe(102)

    render(<ItemsTab />)
    const reader = await screen.findByTestId("watchlists-item-reader")
    await waitFor(() => {
      expect(within(reader).getByRole("heading", { name: "NPR title", level: 2 })).toBeInTheDocument()
    })
  })

  it("keeps the action bar visible and reveals the selection bar when an item is checked", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    expect(screen.getByTestId("watchlists-items-tools")).toBeVisible()
    expect(screen.getByTestId("watchlists-items-check-feeds")).toBeVisible()
    expect(screen.queryByTestId("watchlists-items-selection-bar")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-item-select-101"))
    await waitFor(() =>
      expect(screen.getByTestId("watchlists-items-selection-bar")).toBeInTheDocument()
    )
  })

  it("explains an update whose article could not be read, and retries its feed", async () => {
    serviceMocks.checkWatchlistSourcesNow.mockResolvedValue({ items: [] })
    render(<ItemsTab />)
    fireEvent.click(within(await screen.findByTestId("watchlists-item-row-102")).getByRole("button", { name: "Open update: NPR title" }))

    const reader = await screen.findByTestId("watchlists-item-reader")
    expect(reader).toHaveTextContent("Summary only")
    expect(reader).toHaveTextContent("The full article could not be read")
    expect(within(reader).queryByText("error")).not.toBeInTheDocument()

    fireEvent.click(within(reader).getByRole("button", { name: "Check NPR again" }))
    await waitFor(() => expect(serviceMocks.checkWatchlistSourcesNow).toHaveBeenCalledWith([2]))
  })

  it("tucks pipeline filters behind a toggle and filters by collected text when opened", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    expect(screen.queryByTestId("watchlists-items-pipeline-filters")).not.toBeInTheDocument()
    fireEvent.click(screen.getByTestId("watchlists-items-pipeline-filters-toggle"))
    expect(screen.getByTestId("watchlists-items-pipeline-filters")).toBeInTheDocument()

    fireEvent.click(screen.getByText("Summary"))
    await waitFor(() =>
      expect(serviceMocks.fetchScrapedItems).toHaveBeenCalledWith(
        expect.objectContaining({ status: "error" }),
        expect.any(AbortSignal)
      )
    )
    expect(screen.getByText("Full text")).toBeInTheDocument()
    expect(screen.getByText("Duplicates")).toBeInTheDocument()
  })

  it("shows feeds by site, not by full feed address", async () => {
    render(<ItemsTab />)
    const feed = await screen.findByTestId("watchlists-items-source-row-1")
    expect(feed).toHaveTextContent("bbc.example")
    expect(feed).not.toHaveTextContent("rss.xml")
  })

  const rowOrder = () =>
    screen.getAllByTestId(/^watchlists-item-row-\d+$/).map((row) => row.getAttribute("data-testid")?.split("-").pop())

  it("groups updates by story when asked, remembers it, and moves through them in that order", async () => {
    serviceMocks.fetchItemStories.mockResolvedValue([[101, 103]])
    const view = render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    expect(serviceMocks.fetchItemStories).not.toHaveBeenCalled()

    fireEvent.click(screen.getByTestId("watchlists-items-pipeline-filters-toggle"))
    fireEvent.click(screen.getByRole("checkbox", { name: "Group by story" }))

    expect(await screen.findByText("Same story in 2 feeds")).toBeInTheDocument()
    expect(serviceMocks.fetchItemStories).toHaveBeenCalledWith([101, 102, 103], expect.any(AbortSignal))
    expect(rowOrder()).toEqual(["101", "103", "102"])

    fireEvent.keyDown(document, { key: "j" })
    await waitFor(() =>
      expect(
        within(screen.getByTestId("watchlists-item-row-103")).getByRole("button", {
          name: "Open update: Guardian title"
        })
      ).toHaveAttribute("aria-pressed", "true")
    )

    view.unmount()
    render(<ItemsTab />)
    expect(await screen.findByText("Same story in 2 feeds")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("watchlists-items-pipeline-filters-toggle"))
    expect(screen.getByRole("checkbox", { name: "Group by story" })).toBeChecked()
  })

  it("keeps the list when stories cannot be loaded, and says when there are none", async () => {
    window.localStorage.setItem("watchlists:items:group-stories", "1")
    serviceMocks.fetchItemStories.mockRejectedValueOnce(new Error("offline"))
    const view = render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    expect(await screen.findByText("Stories could not be grouped. Showing every update.")).toBeInTheDocument()
    expect(rowOrder()).toEqual(["101", "102", "103"])
    view.unmount()

    serviceMocks.fetchItemStories.mockResolvedValue([])
    render(<ItemsTab />)
    expect(await screen.findByText("No story on this page is in more than one feed.")).toBeInTheDocument()
  })
})
