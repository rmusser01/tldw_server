import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { message, Modal } from "antd"
import { ItemsWorkspace } from "../ItemsWorkspace"

const apiMock = vi.hoisted(() => ({
  getItems: vi.fn(),
  bulkUpdateItems: vi.fn(),
  getOutputTemplates: vi.fn(),
  generateOutput: vi.fn()
}))

const undoNotificationMock = vi.hoisted(() => ({
  showUndoNotification: vi.fn()
}))

const connectionMocks = vi.hoisted(() => ({
  useConnectionUxState: vi.fn()
}))

const routerMocks = vi.hoisted(() => ({
  navigate: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string }
    ) => {
      if (typeof fallbackOrOptions === "string") return fallbackOrOptions
      if (fallbackOrOptions && typeof fallbackOrOptions === "object") {
        return fallbackOrOptions.defaultValue || key
      }
      return key
    }
  })
}))

vi.mock("react-router-dom", () => ({
  useLocation: () => ({ pathname: "/items", search: "", hash: "", state: null }),
  useNavigate: () => routerMocks.navigate
}))

vi.mock("@/hooks/useTldwApiClient", () => ({
  useTldwApiClient: () => apiMock
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionUxState: () => connectionMocks.useConnectionUxState()
}))

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => undoNotificationMock
}))

const isoForLocalDate = (value: string, boundary: "start" | "end") => {
  const [year, month, day] = value.split("-").map(Number)
  const date =
    boundary === "start"
      ? new Date(year, month - 1, day, 0, 0, 0, 0)
      : new Date(year, month - 1, day, 23, 59, 59, 999)
  return date.toISOString()
}

const localDateLabel = (value: string) => {
  const date = new Date(value)
  const year = date.getFullYear()
  const month = String(date.getMonth() + 1).padStart(2, "0")
  const day = String(date.getDate()).padStart(2, "0")
  return `${year}-${month}-${day}`
}

describe("ItemsWorkspace", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    connectionMocks.useConnectionUxState.mockReturnValue({
      uxState: "connected_ok",
      hasCompletedFirstRun: true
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

    apiMock.getItems.mockResolvedValue({
      items: [
        {
          id: "101",
          content_item_id: "101",
          uid: "article-101",
          title: "Shared Item",
          status: "reading",
          tags: ["research"],
          type: "watchlist"
        }
      ],
      total: 1,
      page: 1,
      size: 25
    })
    apiMock.getOutputTemplates.mockResolvedValue({
      items: [{ id: "77", name: "Briefing", format: "md" }],
      total: 1
    })
    apiMock.generateOutput.mockResolvedValue({ id: "501" })
  })

  afterEach(() => {
    Modal.destroyAll()
    message.destroy()
  })

  it("renders items from shared items endpoint", async () => {
    render(<ItemsWorkspace />)

    await waitFor(() => {
      expect(apiMock.getItems).toHaveBeenCalled()
    })
    expect(await screen.findByText("Shared Item")).toBeTruthy()
  })

  it("announces an empty list after the initial request resolves", async () => {
    let finishLoad!: () => void
    apiMock.getItems.mockReturnValueOnce(new Promise((resolve) => {
      finishLoad = () => resolve({ items: [], total: 0 })
    }))
    render(<ItemsWorkspace />)

    const results = screen.getByRole("status", { name: /^Items$/ })
    expect(results.textContent).toBe("")
    expect(screen.queryByRole("heading", { name: "No items available" })).toBeNull()

    finishLoad()

    expect(await screen.findByRole("heading", { name: "No items available" })).toBeTruthy()
    expect(results.textContent).toBe("No items available")
  })

  it("announces when filters have no matches and reloads after clearing them", async () => {
    render(<ItemsWorkspace />)
    expect(await screen.findByText("Shared Item")).toBeTruthy()
    const results = screen.getByRole("status", { name: /^Items$/ })
    apiMock.getItems.mockResolvedValueOnce({ items: [], total: 0 })

    fireEvent.change(screen.getByPlaceholderText("Search items..."), {
      target: { value: "missing item" }
    })

    expect(await screen.findByRole("heading", { name: "No items match your filters" })).toBeTruthy()
    expect(results.textContent).toBe("No items match your filters")
    expect(apiMock.getItems).toHaveBeenLastCalledWith(expect.objectContaining({ q: "missing item" }))

    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }))

    expect(await screen.findByText("Shared Item")).toBeTruthy()
    expect(results.textContent).toBe("")
  })

  it.each(["empty response", "load failure"])(
    "ignores an earlier search's %s while the latest search is pending",
    async (earlierOutcome) => {
      render(<ItemsWorkspace />)
      expect(await screen.findByText("Shared Item")).toBeTruthy()
      const results = screen.getByRole("status", { name: /^Items$/ })
      let finishEarlier!: () => void
      let finishLatest!: () => void
      apiMock.getItems
        .mockReturnValueOnce(new Promise((resolve, reject) => {
          finishEarlier = earlierOutcome === "empty response"
            ? () => resolve({ items: [], total: 0 })
            : () => reject(new Error("Earlier search failed"))
        }))
        .mockReturnValueOnce(new Promise((resolve) => {
          finishLatest = () => resolve({ items: [], total: 0 })
        }))
      const search = screen.getByPlaceholderText("Search items...")
      fireEvent.change(search, { target: { value: "first search" } })
      fireEvent.change(search, { target: { value: "latest search" } })

      await act(async () => { finishEarlier() })

      expect(results.textContent).toBe("")
      expect(screen.queryByRole("heading", { name: "No items match your filters" })).toBeNull()
      expect(screen.queryByRole("heading", { name: "Failed to load items" })).toBeNull()
      expect(screen.queryByText("Earlier search failed")).toBeNull()

      await act(async () => { finishLatest() })

      expect(results.textContent).toBe("No items match your filters")
    }
  )

  it("keeps the load error detail and recovers through Retry", async () => {
    apiMock.getItems.mockRejectedValueOnce(new Error("Items service is temporarily unavailable"))
    render(<ItemsWorkspace />)

    const heading = await screen.findByRole("heading", { name: "Failed to load items" })
    const errorPanel = within(heading.closest("section")!)
    expect(errorPanel.getByText("Items service is temporarily unavailable")).toBeTruthy()
    expect(screen.queryByRole("heading", { name: "No items available" })).toBeNull()

    fireEvent.click(errorPanel.getByRole("button", { name: "Retry" }))

    expect(await screen.findByText("Shared Item")).toBeTruthy()
    expect(screen.queryByRole("heading", { name: "Failed to load items" })).toBeNull()
    expect(apiMock.getItems).toHaveBeenCalledTimes(2)
  })

  it("never transfers a checkbox across media and article identities with the same number", async () => {
    const media = { id: "42", media_id: "42", title: "Media only", tags: [] }
    const first = { ...media, title: "First", content_item_id: "42", uid: "article-A" }
    const second = { ...first, title: "Replacement", uid: "article-B" }
    apiMock.getItems.mockResolvedValueOnce({ items: [first] })
      .mockResolvedValueOnce({ items: [media] })
      .mockResolvedValueOnce({ items: [second] })
      .mockResolvedValueOnce({ items: [first] })
    render(<ItemsWorkspace />)
    await screen.findByText("First")
    fireEvent.click(screen.getByText("Select"))
    fireEvent.click(screen.getByLabelText("Toggle selection for First"))
    expect(screen.getByText("1 selected")).toBeInTheDocument()
    const search = screen.getByPlaceholderText("Search items...")
    fireEvent.change(search, { target: { value: "media" } })
    await screen.findByText("Media only")
    const checkbox = screen.getByLabelText("Toggle selection for Media only")
    expect(checkbox).toBeDisabled()
    expect(checkbox).not.toBeChecked()
    fireEvent.click(screen.getByText("Select all on this page"))
    fireEvent.change(search, { target: { value: "" } })
    await screen.findByText("Replacement")
    expect(screen.getByLabelText("Toggle selection for Replacement")).not.toBeChecked()
    fireEvent.click(screen.getByLabelText("Toggle selection for Replacement"))
    fireEvent.change(search, { target: { value: "first" } })
    await screen.findByText("First")
    expect(screen.getByLabelText("Toggle selection for First")).not.toBeChecked()
    expect(screen.queryByText("Delete permanently")).toBeNull()
    expect(apiMock.bulkUpdateItems).not.toHaveBeenCalled()
  })

  it("applies native date range filters with local day boundaries", async () => {
    render(<ItemsWorkspace />)

    expect(await screen.findByText("Shared Item")).toBeTruthy()

    fireEvent.change(screen.getByLabelText("Date from"), {
      target: { value: "2026-02-10" }
    })

    await waitFor(() => {
      expect(apiMock.getItems).toHaveBeenLastCalledWith(
        expect.objectContaining({
          date_from: isoForLocalDate("2026-02-10", "start")
        })
      )
    })

    fireEvent.change(screen.getByLabelText("Date to"), {
      target: { value: "2026-02-12" }
    })

    await waitFor(() => {
      expect(apiMock.getItems).toHaveBeenLastCalledWith(
        expect.objectContaining({
          date_from: isoForLocalDate("2026-02-10", "start"),
          date_to: isoForLocalDate("2026-02-12", "end")
        })
      )
    })

    fireEvent.change(screen.getByLabelText("Date from"), {
      target: { value: "" }
    })

    await waitFor(() => {
      expect(apiMock.getItems).toHaveBeenLastCalledWith(
        expect.objectContaining({
          date_from: undefined,
          date_to: isoForLocalDate("2026-02-12", "end")
        })
      )
    })
  })

  it("formats valid published dates without changing invalid labels", async () => {
    apiMock.getItems.mockResolvedValue({
      items: [
        {
          id: "101",
          content_item_id: "101",
          uid: "article-101",
          title: "Dated Item",
          status: "reading",
          tags: [],
          published_at: "2026-02-18T08:20:00.000Z"
        },
        {
          id: "202",
          content_item_id: "202",
          uid: "article-202",
          title: "Raw Date Item",
          status: "saved",
          tags: [],
          published_at: "not-a-date"
        }
      ],
      total: 2,
      page: 1,
      size: 25
    })

    render(<ItemsWorkspace />)

    expect(await screen.findByText("Dated Item")).toBeTruthy()
    expect(screen.getByText(localDateLabel("2026-02-18T08:20:00.000Z"))).toBeTruthy()
    expect(screen.getByText("not-a-date")).toBeTruthy()
  })

  it("generates output from selected item ids", async () => {
    render(<ItemsWorkspace />)

    expect(await screen.findByText("Shared Item")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: /Select/i }))
    fireEvent.click(screen.getByLabelText("Toggle selection for Shared Item"))
    fireEvent.click(screen.getByRole("button", { name: /Generate output/i }))

    await waitFor(() => {
      expect(apiMock.getOutputTemplates).toHaveBeenCalled()
    })

    await screen.findByText("Generate output for selected items")
    const generateButtons = screen.getAllByRole("button", {
      name: /^Generate output$/i
    })
    expect(generateButtons.length).toBeGreaterThan(1)
    fireEvent.click(generateButtons[generateButtons.length - 1])

    await waitFor(() => {
      expect(apiMock.generateOutput).toHaveBeenCalledWith({
        template_id: "77",
        item_ids: ["101"],
        title: undefined
      })
    })
  }, 15000)

  it("uses reversible delete by default and restores status via undo", async () => {
    apiMock.bulkUpdateItems
      .mockResolvedValueOnce({
        total: 1,
        succeeded: 1,
        failed: 0,
        results: [{ item_id: "101", success: true }]
      })
      .mockResolvedValueOnce({
        total: 1,
        succeeded: 1,
        failed: 0,
        results: [{ item_id: "101", success: true }]
      })

    render(<ItemsWorkspace />)
    expect(await screen.findByText("Shared Item")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: /Select/i }))
    fireEvent.click(screen.getByLabelText("Toggle selection for Shared Item"))
    fireEvent.click(screen.getAllByRole("button", { name: /^Delete$/i })[0])

    const deleteBody = await screen.findByText(
      /Selected items will be moved to archived\. You can undo this action\./i
    )
    const deleteDialog = deleteBody.closest('[role="dialog"]') as HTMLElement
    fireEvent.click(within(deleteDialog).getByRole("button", { name: /^Delete$/i }))

    await waitFor(() => {
      expect(apiMock.bulkUpdateItems).toHaveBeenCalledWith({
        item_ids: ["101"],
        item_uids: { "101": "article-101" },
        action: "delete",
        hard: false
      })
    })
    expect(undoNotificationMock.showUndoNotification).toHaveBeenCalled()

    const undoOptions =
      undoNotificationMock.showUndoNotification.mock.calls[
        undoNotificationMock.showUndoNotification.mock.calls.length - 1
      ]?.[0]
    fireEvent.change(screen.getByPlaceholderText("Search items..."), {
      target: { value: "shared" }
    })
    await waitFor(() => {
      expect(apiMock.getItems).toHaveBeenLastCalledWith(expect.objectContaining({ q: "shared" }))
    })
    const fetchCount = apiMock.getItems.mock.calls.length

    await act(async () => { await undoOptions.onUndo() })

    await waitFor(() => {
      expect(apiMock.bulkUpdateItems).toHaveBeenCalledWith({
        item_ids: ["101"],
        item_uids: { "101": "article-101" },
        action: "set_status",
        status: "reading"
      })
    })
    expect(apiMock.getItems).toHaveBeenCalledTimes(fetchCount + 1)
    expect(apiMock.getItems).toHaveBeenLastCalledWith(expect.objectContaining({ q: "shared" }))
  }, 15000)

  it("refreshes confirmed restores when another status group cannot be restored", async () => {
    apiMock.getItems.mockResolvedValue({
      items: [
        { id: "101", content_item_id: "101", uid: "article-101", title: "First item", status: "reading", tags: [] },
        { id: "202", content_item_id: "202", uid: "article-202", title: "Second item", status: "saved", tags: [] }
      ],
      total: 2
    })
    apiMock.bulkUpdateItems
      .mockResolvedValueOnce({
        total: 2, succeeded: 2, failed: 0,
        results: [{ item_id: "101", success: true }, { item_id: "202", success: true }]
      })
      .mockResolvedValueOnce({ total: 1, succeeded: 1, failed: 0, results: [{ item_id: "101", success: true }] })
      .mockRejectedValueOnce(Object.assign(new Error("Private item failure"), { status: 429 }))
    render(<ItemsWorkspace />)
    expect(await screen.findByText("First item")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /Select/i }))
    fireEvent.click(screen.getByLabelText("Toggle selection for First item"))
    fireEvent.click(screen.getByLabelText("Toggle selection for Second item"))
    fireEvent.click(screen.getAllByRole("button", { name: /^Delete$/i })[0])
    const deleteBody = await screen.findByText(/Selected items will be moved to archived/)
    fireEvent.click(within(deleteBody.closest('[role="dialog"]') as HTMLElement).getByRole("button", { name: /^Delete$/i }))
    await waitFor(() => expect(undoNotificationMock.showUndoNotification).toHaveBeenCalledOnce())
    const { onUndo } = undoNotificationMock.showUndoNotification.mock.calls[0][0]
    const loadsBeforeUndo = apiMock.getItems.mock.calls.length

    await act(async () => {
      await expect(onUndo()).rejects.toMatchObject({
        partiallyRestored: true,
        message: "Some items were restored. Could not confirm the rest. Wait a moment and try again."
      })
    })
    expect(apiMock.getItems).toHaveBeenCalledTimes(loadsBeforeUndo + 1)
  })

  it("supports deliberate hard delete as a secondary action", async () => {
    apiMock.bulkUpdateItems.mockResolvedValueOnce({
      total: 1,
      succeeded: 1,
      failed: 0,
      results: [{ item_id: "101", success: true }]
    })

    render(<ItemsWorkspace />)
    expect(await screen.findByText("Shared Item")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: /Select/i }))
    fireEvent.click(screen.getByLabelText("Toggle selection for Shared Item"))
    fireEvent.click(screen.getByRole("button", { name: /Delete permanently/i }))

    const deleteBody = await screen.findByText(
      /This permanently deletes selected items and cannot be undone\. Continue\?/i
    )
    const deleteDialog = deleteBody.closest('[role="dialog"]') as HTMLElement
    fireEvent.click(within(deleteDialog).getByRole("button", { name: /Delete permanently/i }))

    await waitFor(() => {
      expect(apiMock.bulkUpdateItems).toHaveBeenCalledWith({
        item_ids: ["101"],
        item_uids: { "101": "article-101" },
        action: "delete",
        hard: true
      })
    })
    expect(undoNotificationMock.showUndoNotification).not.toHaveBeenCalled()
  }, 15000)

  it("keeps undo scoped to successfully deleted items in mixed-result responses", async () => {
    apiMock.getItems.mockResolvedValue({
      items: [
        {
          id: "101",
          content_item_id: "101",
          uid: "article-101",
          title: "Shared Item A",
          status: "reading",
          tags: ["research"],
          type: "watchlist"
        },
        {
          id: "202",
          content_item_id: "202",
          uid: "article-202",
          title: "Shared Item B",
          status: "saved",
          tags: ["research"],
          type: "watchlist"
        }
      ],
      total: 2,
      page: 1,
      size: 25
    })
    apiMock.bulkUpdateItems
      .mockResolvedValueOnce({
        total: 2,
        succeeded: 1,
        failed: 1,
        results: [
          { item_id: "101", success: true },
          { item_id: "202", success: false, error: "item_not_found" }
        ]
      })
      .mockResolvedValueOnce({
        total: 1,
        succeeded: 1,
        failed: 0,
        results: [{ item_id: "101", success: true }]
      })
      .mockResolvedValue({
        total: 1,
        succeeded: 1,
        failed: 0,
        results: [{ item_id: "101", success: true }]
      })

    render(<ItemsWorkspace />)
    expect(await screen.findByText("Shared Item A")).toBeTruthy()
    expect(await screen.findByText("Shared Item B")).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: /Select/i }))
    fireEvent.click(screen.getByLabelText("Toggle selection for Shared Item A"))
    fireEvent.click(screen.getByLabelText("Toggle selection for Shared Item B"))
    await waitFor(() => {
      expect(screen.getByText("2 selected")).toBeInTheDocument()
    })
    fireEvent.click(screen.getAllByRole("button", { name: /^Delete$/i })[0])

    const deleteBody = await screen.findByText(
      /Selected items will be moved to archived\. You can undo this action\./i
    )
    const deleteDialog = deleteBody.closest('[role="dialog"]') as HTMLElement
    fireEvent.click(within(deleteDialog).getByRole("button", { name: /^Delete$/i }))

    await waitFor(() => {
      expect(apiMock.bulkUpdateItems).toHaveBeenCalledWith(
        expect.objectContaining({
          item_ids: expect.arrayContaining(["101"]),
          action: "delete",
          hard: false
        })
      )
    })
    expect(undoNotificationMock.showUndoNotification).toHaveBeenCalled()

    const undoOptions =
      undoNotificationMock.showUndoNotification.mock.calls[
        undoNotificationMock.showUndoNotification.mock.calls.length - 1
      ]?.[0]
    await undoOptions.onUndo()

    await waitFor(() => {
      expect(apiMock.bulkUpdateItems).toHaveBeenCalledWith({
        item_ids: ["101"],
        item_uids: { "101": "article-101" },
        action: "set_status",
        status: "reading"
      })
    })
  }, 15000)
})
