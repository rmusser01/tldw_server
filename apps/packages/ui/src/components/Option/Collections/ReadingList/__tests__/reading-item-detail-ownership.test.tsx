import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { message, Modal } from "antd"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useCollectionsStore } from "@/store/collections"
import type { ReadingItem } from "@/types/collections"
import { ReadingItemDetail } from "../ReadingItemDetail"

const api = vi.hoisted(() => ({
  getReadingItem: vi.fn(),
  getHighlights: vi.fn(),
  listReadingItemNoteLinks: vi.fn(),
  updateReadingItem: vi.fn(),
  summarizeReadingItem: vi.fn(),
  generateReadingItemTts: vi.fn(),
  deleteReadingItem: vi.fn(),
  createHighlight: vi.fn(),
  linkReadingItemToNote: vi.fn(),
  t: (key: string, fallback?: string) => fallback || key
}))

vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: api.t }) }))
vi.mock("@/services/notes-workspace", () => ({ searchNotesByTitle: async () => [] }))
vi.mock("@/hooks/useTldwApiClient", () => ({ useTldwApiClient: () => api }))

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason: Error) => void
  const promise = new Promise<T>((ok, fail) => {
    resolve = ok
    reject = fail
  })
  return { promise, resolve, reject }
}

const article = (id: string): ReadingItem => ({
  id,
  title: `Article ${id}`,
  notes: `Notes ${id}`,
  status: "saved",
  tags: [],
  favorite: false
})
const highlight = (id: string) => ({
  id: `highlight-${id}`,
  item_id: id,
  quote: `Quote ${id}`,
  color: "yellow",
  state: "active"
})
const noteLink = (id: string) => ({
  item_id: id,
  note_id: `linked-${id}`,
  created_at: "2026-03-01"
})

function select(id: string) {
  act(() => useCollectionsStore.getState().openItemDetail(id))
}

function ReadingSurface() {
  return useCollectionsStore((s) => s.itemDetailOpen) ? <ReadingItemDetail /> : null
}

function show() {
  select("A")
  render(<ReadingSurface />)
}

function editNotes(value: string) {
  fireEvent.click(screen.getByRole("tab", { name: "Notes" }))
  fireEvent.click(screen.getByRole("button", { name: "Edit Notes" }))
  fireEvent.change(screen.getByPlaceholderText("Add your notes..."), { target: { value } })
}

describe("Reading detail drawer selection ownership", { timeout: 15000 }, () => {
  beforeEach(() => {
    vi.resetAllMocks()
    useCollectionsStore.getState().resetStore()
    api.getReadingItem.mockImplementation(async (id: string) => article(id))
    api.getHighlights.mockImplementation(async (id: string) => [highlight(id)])
    api.listReadingItemNoteLinks.mockImplementation(async (id: string) => [noteLink(id)])
    api.updateReadingItem.mockResolvedValue({})
    api.summarizeReadingItem.mockResolvedValue({ summary: "Summary B" })
    vi.spyOn(message, "error").mockReturnValue(undefined)
    vi.spyOn(message, "success").mockReturnValue(undefined)
    vi.spyOn(Modal, "confirm")
  })

  it.each(["success", "failure"])(
    "keeps B's draft and actions after a late detail %s for A",
    async (outcome) => {
      const old = deferred<ReturnType<typeof article>>()
      api.getReadingItem.mockImplementation((id: string) =>
        id === "A" ? old.promise : Promise.resolve(article(id))
      )
      show()
      select("B")
      await screen.findByRole("heading", { name: "Article B" })
      editNotes("B draft")

      await act(async () => {
        if (outcome === "success") old.resolve(article("A"))
        else old.reject(new Error("Obsolete A detail"))
      })

      expect(useCollectionsStore.getState().selectedItemId).toBe("B")
      expect(screen.getByRole("heading", { name: "Article B" })).toBeInTheDocument()
      expect(screen.getByPlaceholderText("Add your notes...")).toHaveValue("B draft")
      expect(message.error).not.toHaveBeenCalled()
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Save" }))
      })
      expect(api.updateReadingItem).toHaveBeenCalledWith("B", { notes: "B draft" })
      expect(screen.getByText("B draft")).toBeInTheDocument()
      expect(message.success).toHaveBeenCalledWith("Notes saved")
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Summarize" }))
      })
      expect(api.summarizeReadingItem).toHaveBeenCalledWith("B")
    }
  )

  it("keeps the newer same-article visit loading when an earlier visit finishes", async () => {
    const old = deferred<ReturnType<typeof article>>()
    const fresh = deferred<ReturnType<typeof article>>()
    api.getReadingItem.mockReturnValueOnce(old.promise).mockReturnValueOnce(fresh.promise)
    show()
    act(() => {
      useCollectionsStore.getState().closeItemDetail()
      useCollectionsStore.getState().openItemDetail("A")
    })

    await act(async () => old.resolve({ ...article("A"), title: "Old visit" }))
    expect(useCollectionsStore.getState().currentItemLoading).toBe(true)
    expect(screen.queryByRole("button", { name: "Summarize" })).not.toBeInTheDocument()
    await act(async () => fresh.resolve({ ...article("A"), title: "Fresh visit" }))
    expect(screen.getByRole("heading", { name: "Fresh visit" })).toBeInTheDocument()
  })

  it.each(["success", "failure"])(
    "keeps B's highlights and linked notes after A's late panels %s",
    async (outcome) => {
      const oldHighlights = deferred<ReturnType<typeof highlight>[]>()
      const oldLinks = deferred<ReturnType<typeof noteLink>[]>()
      api.getHighlights.mockImplementation((id: string) =>
        id === "A" ? oldHighlights.promise : Promise.resolve([highlight(id)])
      )
      api.listReadingItemNoteLinks.mockImplementation((id: string) =>
        id === "A" ? oldLinks.promise : Promise.resolve([noteLink(id)])
      )
      show()
      await screen.findByRole("heading", { name: "Article A" })
      select("B")
      await screen.findByRole("heading", { name: "Article B" })
      await act(async () => {
        if (outcome === "success") {
          oldHighlights.resolve([highlight("A")])
          oldLinks.resolve([noteLink("A")])
        } else {
          oldHighlights.reject(new Error("Obsolete A highlights"))
          oldLinks.reject(new Error("reading_note_links_disabled"))
        }
      })

      fireEvent.click(screen.getByRole("tab", { name: /Highlights/ }))
      expect(screen.getByText(/Quote B/)).toBeInTheDocument()
      fireEvent.click(screen.getByRole("tab", { name: "Notes" }))
      expect(screen.getByText("linked-B")).toBeInTheDocument()
      expect(useCollectionsStore.getState().readingNoteLinksEnabled).toBe(true)
    }
  )

  it.each(["success", "failure"])("keeps B open after A's save-on-close %s", async (outcome) => {
    const saving = deferred<unknown>()
    api.updateReadingItem.mockReturnValueOnce(saving.promise)
    show()
    await screen.findByRole("heading", { name: "Article A" })
    editNotes("A draft")
    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    expect(api.updateReadingItem).toHaveBeenCalledWith("A", { notes: "A draft" })
    select("B")
    await screen.findByRole("heading", { name: "Article B" })

    await act(async () => {
      if (outcome === "success") saving.resolve({})
      else saving.reject(new Error("Obsolete save"))
    })
    expect(useCollectionsStore.getState().currentItem?.id).toBe("B")
    expect(message.error).not.toHaveBeenCalled()
    expect(Modal.confirm).not.toHaveBeenCalled()
  })

  it("keeps completed summary and audio actions on their originating article", async () => {
    const summary = deferred<{ summary: string }>()
    const audio = deferred<{ audio_url: string }>()
    api.summarizeReadingItem.mockReturnValueOnce(summary.promise)
    api.generateReadingItemTts.mockReturnValueOnce(audio.promise)
    show()
    await screen.findByRole("heading", { name: "Article A" })
    fireEvent.click(screen.getByRole("button", { name: "Summarize" }))
    fireEvent.click(screen.getByRole("button", { name: "Generate Audio" }))
    expect(api.summarizeReadingItem).toHaveBeenCalledWith("A")
    expect(api.generateReadingItemTts).toHaveBeenCalledWith("A")
    select("B")
    await screen.findByRole("heading", { name: "Article B" })
    await act(async () => {
      summary.resolve({ summary: "Summary A" })
      audio.resolve({ audio_url: "https://example.org/A.mp3" })
    })
    expect(useCollectionsStore.getState().currentItem?.id).toBe("B")
    expect(screen.queryByRole("link", { name: "Download Audio" })).not.toBeInTheDocument()
    expect(message.success).not.toHaveBeenCalled()
  })

  it("removes a confirmed deletion from the list while keeping a subsequently opened article", async () => {
    const deleting = deferred<unknown>()
    api.deleteReadingItem.mockReturnValueOnce(deleting.promise)
    useCollectionsStore.setState({ items: [article("A"), article("B")], itemsTotal: 2 })
    show()
    await screen.findByRole("heading", { name: "Article A" })
    fireEvent.click(screen.getByRole("button", { name: "Delete" }))
    const title = await screen.findByText("Delete Article")
    const confirmation = title.closest('[role="dialog"]')
    expect(confirmation).toBeInstanceOf(HTMLElement)
    fireEvent.click(within(confirmation as HTMLElement).getByRole("button", { name: "Delete" }))
    expect(api.deleteReadingItem).toHaveBeenCalledWith("A", { hard: true })
    select("B")
    await screen.findByRole("heading", { name: "Article B" })
    await act(async () => deleting.resolve({}))
    expect(useCollectionsStore.getState().items.map((item) => item.id)).toEqual(["B"])
    expect(useCollectionsStore.getState().selectedItemId).toBe("B")
    expect(screen.getByRole("heading", { name: "Article B" })).toBeInTheDocument()
  })

  it("shows an active detail failure and closes the failed visit", async () => {
    api.getReadingItem.mockRejectedValueOnce(new Error("Current request failed"))
    show()
    await waitFor(() => expect(message.error).toHaveBeenCalledWith("Current request failed"))
    expect(useCollectionsStore.getState().itemDetailOpen).toBe(false)
  })

  it("clears cached actions immediately on selection and protects a pending visit after closing the drawer", async () => {
    const old = deferred<ReadingItem>()
    api.getReadingItem.mockImplementation((id: string) =>
      id === "B" ? old.promise : Promise.resolve(article(id))
    )
    show()
    await screen.findByRole("heading", { name: "Article A" })
    select("B")
    expect(useCollectionsStore.getState().currentItem).toBeNull()
    expect(screen.queryByRole("button", { name: "Delete" })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    select("C")
    await screen.findByRole("heading", { name: "Article C" })
    await act(async () => old.reject(new Error("Closed B visit")))
    expect(screen.getByRole("heading", { name: "Article C" })).toBeInTheDocument()
    expect(message.error).not.toHaveBeenCalled()
  })

  it("keeps an active autosave and simultaneous generated summary and audio", async () => {
    const summary = deferred<{ summary: string }>()
    const audio = deferred<{ audio_url: string }>()
    api.summarizeReadingItem.mockReturnValueOnce(summary.promise)
    api.generateReadingItemTts.mockReturnValueOnce(audio.promise)
    show()
    await screen.findByRole("heading", { name: "Article A" })
    fireEvent.click(screen.getByRole("button", { name: "Summarize" }))
    fireEvent.click(screen.getByRole("button", { name: "Generate Audio" }))
    editNotes("Autosaved A")
    await waitFor(
      () => expect(useCollectionsStore.getState().currentItem?.notes).toBe("Autosaved A"),
      { timeout: 3000 }
    )
    expect(api.updateReadingItem).toHaveBeenCalledWith("A", { notes: "Autosaved A" })
    await act(async () => {
      summary.resolve({ summary: "Summary A" })
      audio.resolve({ audio_url: "https://example.org/A.mp3" })
    })
    expect(useCollectionsStore.getState().currentItem).toMatchObject({
      id: "A",
      summary: "Summary A",
      tts_audio_url: "https://example.org/A.mp3",
      notes: "Autosaved A"
    })
    expect(message.success).toHaveBeenCalledWith("Summary generated")
    expect(message.success).toHaveBeenCalledWith("Audio generated")
  })

  it("updates the originating list row without changing a fresh visit to the same article", async () => {
    const saving = deferred<unknown>()
    api.updateReadingItem.mockReturnValueOnce(saving.promise)
    useCollectionsStore.setState({ items: [article("A")], itemsTotal: 1 })
    show()
    await screen.findByRole("heading", { name: "Article A" })
    editNotes("Previously saved A")
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    act(() => useCollectionsStore.getState().closeItemDetail())
    select("A")
    await screen.findByRole("heading", { name: "Article A" })
    editNotes("New draft A")
    await act(async () => saving.resolve({}))
    expect(useCollectionsStore.getState().items[0].notes).toBe("Previously saved A")
    expect(useCollectionsStore.getState().currentItem?.notes).toBe("Notes A")
    expect(screen.getByPlaceholderText("Add your notes...")).toHaveValue("New draft A")
    expect(screen.getByText("Unsaved changes")).toBeInTheDocument()
  })

  it("retains B's link capability and highlight form when A's mutations finish", async () => {
    const saving = deferred<ReturnType<typeof highlight>>()
    const linking = deferred<unknown>()
    api.createHighlight.mockReturnValueOnce(saving.promise)
    api.linkReadingItemToNote.mockReturnValueOnce(linking.promise)
    show()
    await screen.findByRole("heading", { name: "Article A" })
    fireEvent.click(screen.getByRole("tab", { name: "Highlights" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Quote" }), {
      target: { value: "Quote to save" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Add Highlight" }))
    expect(api.createHighlight).toHaveBeenCalledWith(
      expect.objectContaining({ item_id: "A", quote: "Quote to save" })
    )
    fireEvent.click(screen.getByRole("tab", { name: "Notes" }))
    fireEvent.change(within(screen.getByTestId("reading-link-note-select")).getByRole("combobox"), { target: { value: "new-note" } })
    fireEvent.click(screen.getByRole("button", { name: "Link" }))
    expect(api.linkReadingItemToNote).toHaveBeenCalledWith("A", "new-note")
    select("B")
    await screen.findByRole("heading", { name: "Article B" })
    fireEvent.click(screen.getByRole("tab", { name: "Highlights" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Quote" }), {
      target: { value: "Unsent B" }
    })
    await act(async () => {
      saving.resolve({ ...highlight("A"), quote: "Quote to save" })
      linking.reject(new Error("reading_note_links_disabled"))
    })
    expect(screen.getByRole("textbox", { name: "Quote" })).toHaveValue("Unsent B")
    expect(screen.queryByText(/Quote to save/)).not.toBeInTheDocument()
    expect(useCollectionsStore.getState().readingNoteLinksEnabled).toBe(true)
    expect(message.success).not.toHaveBeenCalled()
  })

  it("applies favorite, status and tag changes to the list row that submitted them", async () => {
    const updating = deferred<unknown>()
    api.updateReadingItem.mockReturnValue(updating.promise)
    useCollectionsStore.setState({ items: [article("A"), article("B")], itemsTotal: 2 })
    show()
    await screen.findByRole("heading", { name: "Article A" })
    const favorite = screen.getByRole("dialog").querySelector("button:has(.lucide-star)")
    expect(favorite).toBeInstanceOf(HTMLButtonElement)
    fireEvent.click(favorite as HTMLButtonElement)
    fireEvent.mouseDown(screen.getByRole("combobox"))
    fireEvent.click(
      await screen.findByText("Reading", { selector: ".ant-select-item-option-content" })
    )
    fireEvent.click(screen.getByRole("button", { name: "Add tag..." }))
    const tag = screen.getByPlaceholderText("Add tag...")
    fireEvent.change(tag, { target: { value: "task" } })
    fireEvent.keyDown(tag, { key: "Enter" })
    expect(api.updateReadingItem.mock.calls).toEqual([
      ["A", { favorite: true }],
      ["A", { status: "reading" }],
      ["A", { tags: ["task"] }]
    ])
    select("B")
    await screen.findByRole("heading", { name: "Article B" })
    await act(async () => updating.resolve({}))
    expect(useCollectionsStore.getState().items[0]).toMatchObject({
      favorite: true,
      status: "reading",
      tags: ["task"]
    })
    expect(useCollectionsStore.getState().currentItem).toMatchObject(article("B"))
    expect(message.success).not.toHaveBeenCalled()
  })

  it("offers to discard a current failed save and removes its prompt when another item opens", async () => {
    api.updateReadingItem.mockRejectedValue(new Error("Save failed on A"))
    show()
    await screen.findByRole("heading", { name: "Article A" })
    editNotes("Unsaved A")
    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    const discard = await screen.findByRole("button", { name: "Discard" })
    const dialog = discard.closest<HTMLElement>("[role='dialog']")!
    expect(message.error).toHaveBeenCalledWith("Save failed on A")
    expect(useCollectionsStore.getState().currentItem?.id).toBe("A")
    select("B")
    await waitFor(() => {
      if (dialog.isConnected) expect(dialog).toHaveClass("ant-zoom-leave-active")
    })
    fireEvent.click(discard)
    expect(useCollectionsStore.getState().selectedItemId).toBe("B")
    // jsdom needs the browser's animation-end notification to unmount an animated dialog.
    fireEvent.animationEnd(dialog)
    fireEvent(dialog, new Event("webkitAnimationEnd", { bubbles: true }))
    await waitFor(() => expect(discard).not.toBeInTheDocument())
    expect(await screen.findByRole("heading", { name: "Article B" })).toBeInTheDocument()
  })
})
