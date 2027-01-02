// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi, type Mock } from "vitest"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "@/components/Option/Watchlists/shared/__tests__/render-with-watchlists-query"
import { ItemsTab } from "../ItemsTab"
import { useWatchlistsStore } from "@/store/watchlists"

const serviceMocks = vi.hoisted(() => ({
  createWatchlistOutput: vi.fn(),
  deleteScrapedItem: vi.fn(),
  fetchScrapedItemSmartCounts: vi.fn(),
  fetchWatchlistSources: vi.fn(),
  fetchWatchlistRuns: vi.fn(),
  fetchScrapedItems: vi.fn(),
  restoreScrapedItems: vi.fn(),
  updateScrapedItem: vi.fn()
}))

const uiMocks = vi.hoisted(() => ({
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

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({
    showUndoNotification: (...args: unknown[]) => uiMocks.showUndoNotification(...args)
  })
}))

vi.mock("@/services/watchlists", () => ({
  createWatchlistOutput: (...args: unknown[]) => serviceMocks.createWatchlistOutput(...args),
  deleteScrapedItem: (...args: unknown[]) => serviceMocks.deleteScrapedItem(...args),
  fetchScrapedItemSmartCounts: (...args: unknown[]) =>
    serviceMocks.fetchScrapedItemSmartCounts(...args),
  fetchWatchlistSources: (...args: unknown[]) => serviceMocks.fetchWatchlistSources(...args),
  fetchWatchlistRuns: (...args: unknown[]) => serviceMocks.fetchWatchlistRuns(...args),
  fetchScrapedItems: (...args: unknown[]) => serviceMocks.fetchScrapedItems(...args),
  restoreScrapedItems: (...args: unknown[]) => serviceMocks.restoreScrapedItems(...args),
  updateScrapedItem: (...args: unknown[]) => serviceMocks.updateScrapedItem(...args)
}))

const itemsFixture = [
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
    created_at: "2026-02-18T08:20:00Z",
    published_at: "2026-02-18T08:20:00Z"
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
  }
]

describe("ItemsTab keyboard shortcuts", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    useWatchlistsStore.getState().resetStore()
    serviceMocks.fetchScrapedItemSmartCounts.mockResolvedValue({
      all: 2,
      today: 2,
      today_unread: 2,
      unread: 2,
      reviewed: 0,
      queued: 0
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
      items: [{ id: 1, job_id: 1, status: "completed" }],
      total: 1,
      page: 1,
      size: 200,
      has_more: false
    })
    serviceMocks.createWatchlistOutput.mockResolvedValue({ id: 1, run_id: 1 })
    serviceMocks.deleteScrapedItem.mockResolvedValue({
      success: true,
      deleted_count: 1,
      deleted_ids: [101],
      restore_window_seconds: 15
    })
    serviceMocks.restoreScrapedItems.mockResolvedValue({
      restored_count: 1,
      restored_ids: [101],
      expired_ids: []
    })

    ;(serviceMocks.fetchScrapedItems as Mock).mockImplementation(async (params?: Record<string, unknown>) => {
      if (params?.size === 1) {
        if (params?.reviewed === false) return { items: [], total: 2, page: 1, size: 1, has_more: false }
        if (params?.reviewed === true) return { items: [], total: 0, page: 1, size: 1, has_more: false }
        return { items: [], total: 2, page: 1, size: 1, has_more: false }
      }
      return {
        items: itemsFixture,
        total: itemsFixture.length,
        page: Number(params?.page || 1),
        size: Number(params?.size || 20),
        has_more: false
      }
    })

    ;(serviceMocks.updateScrapedItem as Mock).mockImplementation(async (itemId: number, payload: { reviewed?: boolean }) => {
      const existing = itemsFixture.find((item) => item.id === itemId)
      return {
        ...(existing || { id: itemId }),
        reviewed: Boolean(payload?.reviewed)
      }
    })
  })

  it("supports j/k/m/s/x/o/r/n and / shortcuts without hijacking Space or ?", async () => {
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null)
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })
    expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item One")

    fireEvent.keyDown(document, { key: "j" })
    expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item Two")

    fireEvent.keyDown(document, { key: "k" })
    expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item One")

    const searchInput = screen.getByPlaceholderText("Search updates...")
    searchInput.focus()
    fireEvent.keyDown(searchInput, { key: "j" })
    expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item One")
    searchInput.blur()

    // Space must NOT be hijacked (allows natural scrolling).
    const spaceNotPrevented = fireEvent.keyDown(document, { key: " " })
    expect(spaceNotPrevented).toBe(true)
    expect(serviceMocks.updateScrapedItem).not.toHaveBeenCalled()

    // ? must NOT be hijacked (bubbles to Watchlists Help modal).
    const questionNotPrevented = fireEvent.keyDown(document, { key: "?", shiftKey: true })
    expect(questionNotPrevented).toBe(true)
    expect(screen.queryByTestId("watchlists-items-shortcuts-modal")).not.toBeInTheDocument()

    // m toggles read/unread
    fireEvent.keyDown(document, { key: "m" })
    await waitFor(() => {
      expect(serviceMocks.updateScrapedItem).toHaveBeenCalledWith(101, { reviewed: true })
    })

    // s stars/queues for briefing
    fireEvent.keyDown(document, { key: "s" })
    await waitFor(() => {
      expect(serviceMocks.updateScrapedItem).toHaveBeenCalledWith(101, {
        queued_for_briefing: true
      })
    })

    // x toggles checkbox selection
    fireEvent.keyDown(document, { key: "x" })
    expect(screen.getByTestId("watchlists-item-select-101")).toBeChecked()

    // / focuses updates search
    fireEvent.keyDown(document, { key: "/" })
    expect(searchInput).toHaveFocus()
    searchInput.blur()

    fireEvent.keyDown(document, { key: "o" })
    expect(openSpy).toHaveBeenCalledWith(
      "https://example.com/one",
      "_blank",
      "noopener,noreferrer"
    )

    const refreshCallCount = (serviceMocks.fetchScrapedItems as Mock).mock.calls.length
    fireEvent.keyDown(document, { key: "r" })
    await waitFor(() => {
      expect((serviceMocks.fetchScrapedItems as Mock).mock.calls.length).toBeGreaterThan(
        refreshCallCount
      )
    })

    fireEvent.keyDown(document, { key: "n" })
    expect(useWatchlistsStore.getState().activeTab).toBe("sources")
    expect(useWatchlistsStore.getState().sourceFormOpen).toBe(true)
  })

  it("opens the selected article only once after reader focus and review toggle interactions", async () => {
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null)
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-item-reader"))
    fireEvent.keyDown(document, { key: "m" })
    await waitFor(() => {
      expect(serviceMocks.updateScrapedItem).toHaveBeenCalledWith(101, { reviewed: true })
    })

    fireEvent.keyDown(document, { key: "o" })
    expect(openSpy).toHaveBeenCalledTimes(1)
    expect(openSpy).toHaveBeenCalledWith(
      "https://example.com/one",
      "_blank",
      "noopener,noreferrer"
    )
  })

  it("ignores navigation shortcuts when focus is inside contenteditable regions", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    const editable = document.createElement("div")
    editable.setAttribute("contenteditable", "true")
    editable.textContent = "Draft note"
    document.body.appendChild(editable)
    editable.focus()

    fireEvent.keyDown(editable, { key: "j" })
    expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item One")

    editable.remove()
  })

  it("announces reader selection changes in a screen-reader live region", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    const liveRegion = screen.getByTestId("watchlists-items-live-region")
    expect(liveRegion).toHaveTextContent("")

    fireEvent.keyDown(document, { key: "j" })
    await waitFor(() => {
      expect(liveRegion).toHaveTextContent("Selected Item Two from Tech Daily (Unread).")
    })
  })

  it("provides row-level aria labels for list navigation context", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    const openButton = screen.getByRole("button", { name: "Open update: Item One" })
    expect(openButton).toHaveAttribute(
      "aria-describedby",
      "watchlists-item-row-description-101"
    )
    expect(document.getElementById("watchlists-item-row-description-101")).toHaveTextContent(
      "Unread. Source: Tech Daily."
    )
  })

  it("handles reader keys before page-level shortcuts while letting ? and Space bubble", async () => {
    const pageKeys: string[] = []
    const onPageKey = (event: KeyboardEvent) => {
      if (!event.defaultPrevented) pageKeys.push(event.key)
    }
    document.addEventListener("keydown", onPageKey)
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")

    for (const key of ["j", "k", "r", "n", "?", " "]) fireEvent.keyDown(document.body, { key })
    document.removeEventListener("keydown", onPageKey)
    expect(pageKeys).toEqual(["?", " "])
  })

  it("leaves keys alone while another dialog is open", async () => {
    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-row-101")
    const dialog = document.createElement("div")
    dialog.setAttribute("role", "dialog")
    document.body.appendChild(dialog)

    expect(fireEvent.keyDown(document.body, { key: "j" })).toBe(true)
    dialog.remove()
    expect(fireEvent.keyDown(document.body, { key: "j" })).toBe(false)
  })

  it("opens shortcut help panel from button and lists m shortcut", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("watchlists-items-shortcuts-help"))
    expect(await screen.findByTestId("watchlists-items-shortcuts-modal")).toBeInTheDocument()
    expect(screen.getByText("j / k")).toBeInTheDocument()
    expect(screen.getByText("m")).toBeInTheDocument()
  })

  it("supports shortcut hint strip dismiss and restore lifecycle", async () => {
    const { unmount } = render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    expect(screen.getByTestId("watchlists-items-shortcuts-hint-strip")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("watchlists-items-shortcuts-hint-dismiss"))
    expect(screen.queryByTestId("watchlists-items-shortcuts-hint-strip")).not.toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-shortcuts-hint-restore")).toBeInTheDocument()
    expect(window.localStorage.getItem("watchlists:items:shortcuts-hint-dismissed")).toBe("1")

    unmount()
    render(<ItemsTab />)
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })
    expect(screen.queryByTestId("watchlists-items-shortcuts-hint-strip")).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-items-shortcuts-hint-restore"))
    expect(screen.getByTestId("watchlists-items-shortcuts-hint-strip")).toBeInTheDocument()
    expect(window.localStorage.getItem("watchlists:items:shortcuts-hint-dismissed")).toBe("0")
  })

  it("restores focus to shortcuts button after dismissing help opened from button", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    const shortcutsButton = screen.getByTestId("watchlists-items-shortcuts-help")
    shortcutsButton.focus()
    fireEvent.click(shortcutsButton)
    expect(await screen.findByTestId("watchlists-items-shortcuts-modal")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-items-shortcuts-close"))

    await waitFor(() => {
      expect(shortcutsButton).toHaveFocus()
    })
  })

  it("blocks navigation shortcuts while help is open", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    const shortcutsButton = screen.getByTestId("watchlists-items-shortcuts-help")
    fireEvent.click(shortcutsButton)
    expect(await screen.findByTestId("watchlists-items-shortcuts-modal")).toBeInTheDocument()

    fireEvent.keyDown(document, { key: "j" })
    expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item One")
  })

  it("keeps reader panes and triage controls available in narrow viewport", async () => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      writable: true,
      value: 390
    })
    window.dispatchEvent(new Event("resize"))

    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    expect(screen.getByTestId("watchlists-items-left-pane")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-list-pane")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-reader-pane")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-shortcuts-help")).toBeInTheDocument()
    expect(screen.getByTestId("watchlists-items-mark-page")).toBeInTheDocument()
  })

  it("deletes selected update on Delete key with undo, and never deletes on Backspace", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    // Backspace must NOT delete the selected update.
    const backspaceNotPrevented = fireEvent.keyDown(document, { key: "Backspace" })
    expect(backspaceNotPrevented).toBe(true)
    expect(serviceMocks.deleteScrapedItem).not.toHaveBeenCalled()
    expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item One")

    // Delete inside search input must NOT trigger item deletion.
    const searchInput = screen.getByPlaceholderText("Search updates...")
    searchInput.focus()
    fireEvent.keyDown(searchInput, { key: "Delete" })
    expect(serviceMocks.deleteScrapedItem).not.toHaveBeenCalled()
    searchInput.blur()

    // Delete while another dialog is open must NOT trigger item deletion.
    const dialog = document.createElement("div")
    dialog.setAttribute("role", "dialog")
    document.body.appendChild(dialog)
    fireEvent.keyDown(document.body, { key: "Delete" })
    dialog.remove()
    expect(serviceMocks.deleteScrapedItem).not.toHaveBeenCalled()

    // Delete on the reader deletes the selected item, advances selection, and offers undo.
    fireEvent.keyDown(document, { key: "Delete" })
    await waitFor(() => {
      expect(serviceMocks.deleteScrapedItem).toHaveBeenCalledWith(101)
    })
    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item Two")
    })
    expect(uiMocks.showUndoNotification).toHaveBeenCalledTimes(1)
    const undoConfig = uiMocks.showUndoNotification.mock.calls[0]?.[0] as {
      title: string
      onUndo: () => Promise<void>
    }
    expect(undoConfig.title).toBe("Deleted 1 update")
    await undoConfig.onUndo()
    expect(serviceMocks.restoreScrapedItems).toHaveBeenCalledWith([101])
  })

  it("lists Delete in the shortcuts modal and hint strip", async () => {
    render(<ItemsTab />)

    await waitFor(() => {
      expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
    })

    expect(screen.getByTestId("watchlists-items-shortcuts-hint-strip")).toHaveTextContent(
      "Delete removes update"
    )

    fireEvent.click(screen.getByTestId("watchlists-items-shortcuts-help"))
    expect(await screen.findByTestId("watchlists-items-shortcuts-modal")).toBeInTheDocument()
    expect(screen.getByText("Delete")).toBeInTheDocument()
  })

  it("deletes the active update from reader More actions menu and mobile reader header", async () => {
    const originalMatchMedia = window.matchMedia
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      writable: true,
      value: vi.fn().mockImplementation((query: string) => ({
        matches: query.includes("1023px"),
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn()
      }))
    })

    try {
      render(<ItemsTab />)

      await waitFor(() => {
        expect(screen.getByTestId("watchlists-item-row-101")).toBeInTheDocument()
      })

      // Desktop/inline More actions menu Delete update menuitem
      fireEvent.click(screen.getByTestId("watchlists-item-more-actions"))
      const deleteMenuItem = await screen.findByTestId("watchlists-item-delete")
      expect(deleteMenuItem).toHaveAttribute("role", "menuitem")
      fireEvent.click(deleteMenuItem)

      await waitFor(() => {
        expect(serviceMocks.deleteScrapedItem).toHaveBeenCalledWith(101)
      })
      await waitFor(() => {
        expect(screen.getByTestId("watchlists-item-reader")).toHaveTextContent("Item Two")
      })

      // Mobile reader drawer header Delete button
      serviceMocks.deleteScrapedItem.mockResolvedValueOnce({
        success: true,
        deleted_count: 1,
        deleted_ids: [102],
        restore_window_seconds: 15
      })
      fireEvent.click(screen.getByRole("button", { name: "Open update: Item Two" }))
      const mobileDeleteButton = await screen.findByTestId("watchlists-items-mobile-reader-delete")
      fireEvent.click(mobileDeleteButton)

      await waitFor(() => {
        expect(serviceMocks.deleteScrapedItem).toHaveBeenCalledWith(102)
      })
    } finally {
      Object.defineProperty(window, "matchMedia", {
        configurable: true,
        writable: true,
        value: originalMatchMedia
      })
    }
  })

  it("ignores concurrent single-item deletes until the in-flight delete settles", async () => {
    let resolveFirst!: (value: {
      success: boolean
      deleted_count: number
      deleted_ids: number[]
      restore_window_seconds: number
    }) => void
    const firstDelete = new Promise<{
      success: boolean
      deleted_count: number
      deleted_ids: number[]
      restore_window_seconds: number
    }>((resolve) => {
      resolveFirst = resolve
    })
    serviceMocks.deleteScrapedItem
      .mockReturnValueOnce(firstDelete)
      .mockResolvedValueOnce({
        success: true,
        deleted_count: 1,
        deleted_ids: [102],
        restore_window_seconds: 15
      })

    render(<ItemsTab />)
    await screen.findByTestId("watchlists-item-quick-delete-101")

    const delete101 = screen.getByTestId("watchlists-item-quick-delete-101")
    const delete102 = screen.getByTestId("watchlists-item-quick-delete-102")

    fireEvent.click(delete101)
    fireEvent.click(delete101)
    fireEvent.click(delete102)

    expect(serviceMocks.deleteScrapedItem).toHaveBeenCalledTimes(1)
    expect(serviceMocks.deleteScrapedItem).toHaveBeenCalledWith(101)
    expect(delete101).toBeDisabled()

    resolveFirst({
      success: true,
      deleted_count: 1,
      deleted_ids: [101],
      restore_window_seconds: 15
    })
    await waitFor(() => {
      expect(uiMocks.showUndoNotification).toHaveBeenCalledTimes(1)
      expect(delete101).not.toBeDisabled()
    })

    fireEvent.click(delete102)
    await waitFor(() => {
      expect(serviceMocks.deleteScrapedItem).toHaveBeenCalledTimes(2)
      expect(serviceMocks.deleteScrapedItem).toHaveBeenLastCalledWith(102)
    })
  })
})
