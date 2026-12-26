import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { NotesDockPanel } from "../NotesDockPanel"
import type { ServicePromptSnapshot } from "@/services/service-prompts"
import { useNotesDockStore } from "@/store/notes-dock"
import * as plainTextPreview from "@/utils/plain-text-preview"

const {
  mockBgRequest,
  mockNavigate,
  stableTranslate,
  stableMessageApi
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockNavigate: vi.fn(),
  stableTranslate: (
    key: string,
    defaultValueOrOptions?:
      | string
      | {
          defaultValue?: string
          [key: string]: unknown
        }
  ) => {
    if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
    if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
    return key
  },
  stableMessageApi: {
    error: vi.fn(),
    success: vi.fn(),
    warning: vi.fn(),
    info: vi.fn()
  }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: stableTranslate
  })
}))

vi.mock("react-router-dom", () => ({
  useNavigate: () => mockNavigate
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasNotes: true },
    loading: false
  })
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest
}))

vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: async (): Promise<ServicePromptSnapshot> => {
    const signal = new AbortController().signal
    return {
      scopeKey: "notes-archive-fixture",
      requestScope: {
        config: { serverUrl: "https://notes.example.test", authMode: "multi-user" },
        userId: 1
      },
      capability: "unchecked",
      definitions: {},
      scopeSignal: signal,
      scopeInvalidatedSignal: signal,
      release: vi.fn()
    }
  }
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => stableMessageApi
}))

class ResizeObserverMock {
  observe() {}
  unobserve() {}
  disconnect() {}
}

describe("NotesDockPanel stage 1 accessibility", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.stubGlobal("ResizeObserver", ResizeObserverMock as any)
    mockBgRequest.mockResolvedValue({ items: [], pagination: { total_items: 0, total_pages: 1 } })

    useNotesDockStore.setState({
      isOpen: true,
      position: { x: 24, y: 80 },
      size: { width: 640, height: 520 },
      notes: [
        {
          localId: "local-1",
          title: "Dirty dock note",
          content: "Unsaved content",
          keywords: [],
          version: null,
          snapshot: null,
          isDirty: true
        }
      ],
      activeNoteId: "local-1"
    })
  })

  afterEach(() => {
    useNotesDockStore.setState({
      isOpen: false,
      notes: [],
      activeNoteId: null
    })
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it("closes unsaved modal with Cancel and restores focus to dock close trigger", async () => {
    render(<NotesDockPanel />)

    const closeButton = screen.getByTestId("notes-dock-close-button")
    closeButton.focus()
    fireEvent.click(closeButton)

    await screen.findByTestId("notes-dock-unsaved-modal-body")
    fireEvent.click(screen.getByTestId("notes-dock-unsaved-cancel-button"))

    const unsavedDialog = screen.getByRole("dialog", { name: "Unsaved notes" })
    await waitFor(() => {
      expect(unsavedDialog.className).toContain("ant-zoom-leave")
    })
    await waitFor(() => {
      expect(closeButton).toHaveFocus()
    })
  })

  it("names the title and tags fields the way /notes does (R2-XS-02)", () => {
    render(<NotesDockPanel />)

    expect(screen.getByRole("textbox", { name: "Note title" })).toHaveAttribute("placeholder", "Title")
    expect(screen.getByRole("textbox", { name: "Tags" })).toHaveAttribute("placeholder", "Tags, separated by commas")
  })

  it("starts a note when you type into an empty dock, keeping the same field (R2-XS-02)", () => {
    useNotesDockStore.setState({ notes: [], activeNoteId: null })
    render(<NotesDockPanel />)

    const body = screen.getByRole("textbox", { name: "Note content" })
    fireEvent.change(body, { target: { value: "Quick thought" } })

    const { notes } = useNotesDockStore.getState()
    expect(notes).toHaveLength(1)
    expect(notes[0]).toEqual(expect.objectContaining({ content: "Quick thought", isDirty: true }))
    expect(screen.getByRole("textbox", { name: "Note content" })).toBe(body)
  })

  it("suggests notes for a [[ link in the dock and inserts the pick, as /notes does (R2-XS-02)", async () => {
    mockBgRequest.mockImplementation(async ({ path }) =>
      String(path).includes("title_only=true")
        ? { items: [{ id: 77, title: "Launch plan", version: 1 }] }
        : { items: [], pagination: { total_items: 0, total_pages: 1 } }
    )
    render(<NotesDockPanel />)
    const body = screen.getByRole("textbox", { name: "Note content" })
    body.focus()
    fireEvent.change(body, { target: { value: "See [[Lau" } })

    expect(await screen.findByRole("option", { name: /Launch plan/ })).toBeInTheDocument()
    expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: expect.stringContaining("title_only=true"),
      headers: expect.objectContaining({ "X-TLDW-Expected-User-ID": "1" })
    }))
    fireEvent.keyDown(body, { key: "Enter" })

    await waitFor(() => expect(body).toHaveValue("See [[Launch plan]]"))
    expect(screen.queryByRole("option", { name: /Launch plan/ })).not.toBeInTheDocument()
  })

  it("keeps both spelling variants of an exact dock title distinct across searches", async () => {
    const literal = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    const collapsed = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
    mockBgRequest.mockImplementation(async ({ path }) => {
      const query = new URL(path, "https://notes.example.test").searchParams.get("query")
      if (query === "Launch  plan") return { items: [{ id: literal, title: query }] }
      if (query === "Launch plan") return { items: [{ id: collapsed, title: query }] }
      return { items: [] }
    })
    render(<NotesDockPanel />)
    const body = screen.getByRole("textbox", { name: "Note content" })
    body.focus()
    fireEvent.change(body, { target: { value: "See [[Launch  plan" } })
    const options = await screen.findAllByRole("option")
    expect(options).toHaveLength(2)
    expect(options[0]).toHaveAccessibleName(`Launch plan (${literal})`)
    expect(options[1]).toHaveAccessibleName(`Launch plan (${collapsed})`)
    fireEvent.keyDown(body, { key: "ArrowDown" })
    fireEvent.keyDown(body, { key: "Enter" })
    expect(body).toHaveValue(`See [[id:${collapsed}]]`)
  })

  it("identifies a dock link when the matching title is outside the first eight results", async () => {
    const chosen = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    const items = [
      { id: chosen, title: "Launch plan" },
      ...Array.from({ length: 7 }, (_, i) => ({ id: i + 1, title: `Launch ${i}` })),
      { id: "cccccccc-cccc-4ccc-8ccc-cccccccccccc", title: "Launch  Plan" }
    ]
    mockBgRequest.mockImplementation(async ({ path }) =>
      String(path).includes("title_only=true") ? { items } : { items: [] }
    )
    render(<NotesDockPanel />)
    const body = screen.getByRole("textbox", { name: "Note content" })
    body.focus()
    fireEvent.change(body, { target: { value: "See [[Launch" } })
    const options = await screen.findAllByRole("option")
    expect(options).toHaveLength(8)
    expect(options[0]).toHaveAccessibleName(`Launch plan (${chosen})`)
    fireEvent.keyDown(body, { key: "Enter" })
    expect(body).toHaveValue(`See [[id:${chosen}]]`)
  })

  it("cancels a pending title search before Escape reaches the dock", async () => {
    let finish!: () => void
    const pending = new Promise<void>(resolve => { finish = resolve })
    mockBgRequest.mockImplementation(async ({ path }) => {
      if (!String(path).includes("title_only=true")) return { items: [] }
      await pending
      return { items: [{ id: 77, title: "Launch plan" }] }
    })
    render(<NotesDockPanel />)
    const body = screen.getByRole("textbox", { name: "Note content" })
    body.focus()
    fireEvent.change(body, { target: { value: "See [[Lau" } })
    await waitFor(() => expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: expect.stringContaining("title_only=true")
    })))
    const unhandled = fireEvent.keyDown(body, { key: "Escape" })
    await act(async () => {
      finish()
      await pending
    })
    expect(unhandled).toBe(false)
    expect(body).toHaveFocus()
    expect(body).toHaveValue("See [[Lau")
    expect(body).not.toHaveAttribute("aria-controls")
    expect(screen.queryByRole("dialog", { name: "Unsaved notes" })).not.toBeInTheDocument()
    fireEvent.keyDown(body, { key: "Escape" })
    expect(await screen.findByRole("dialog", { name: "Unsaved notes" })).toBeInTheDocument()
  })

  it("lets Escape reach the dock once a title search finishes without matches", async () => {
    render(<NotesDockPanel />)
    const body = screen.getByRole("textbox", { name: "Note content" })
    body.focus()
    fireEvent.change(body, { target: { value: "See [[Missing" } })
    await waitFor(() => expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({
      path: expect.stringContaining("title_only=true")
    })))
    fireEvent.keyDown(body, { key: "Escape" })
    expect(await screen.findByRole("dialog", { name: "Unsaved notes" })).toBeInTheDocument()
  })

  it("keeps modified and IME keys out of link selection and dismisses only the suggestions", async () => {
    mockBgRequest.mockImplementation(async ({ path }) =>
      String(path).includes("title_only=true")
        ? { items: [{ id: 77, title: "Launch plan" }, { id: 78, title: "Launch checklist" }] }
        : { items: [], pagination: { total_items: 0, total_pages: 1 } }
    )
    render(<NotesDockPanel />)
    const body = screen.getByRole("textbox", { name: "Note content" })
    body.focus()
    fireEvent.change(body, { target: { value: "See [[Lau" } })
    const plan = await screen.findByRole("option", { name: /Launch plan/ })
    for (const flags of [{ isComposing: true }, { keyCode: 229 }, { shiftKey: true }, { ctrlKey: true }]) {
      for (const key of ["Enter", "Tab", "ArrowDown"]) {
        expect(fireEvent.keyDown(body, { key, ...flags })).toBe(true)
      }
      expect(body).toHaveAttribute("aria-activedescendant", plan.id)
      expect(body).toHaveValue("See [[Lau")
    }
    for (const flags of [{ isComposing: true }, { keyCode: 229 }, { shiftKey: true }, { ctrlKey: true }, { metaKey: true }, { altKey: true }]) {
      expect(fireEvent.keyDown(body, { key: "Escape", ...flags })).toBe(true)
      expect(body).toHaveFocus()
      expect(plan).toBeInTheDocument()
      expect(screen.queryByRole("dialog", { name: "Unsaved notes" })).not.toBeInTheDocument()
    }

    fireEvent.keyDown(body, { key: "Escape" })
    expect(body).toHaveFocus()
    expect(body).not.toHaveAttribute("aria-controls")
    expect(plan).not.toBeInTheDocument()
    fireEvent.change(body, { target: { value: "See [[Laun" } })
    const checklist = await screen.findByRole("option", { name: /Launch checklist/ })
    fireEvent.keyDown(body, { key: "ArrowUp" })
    expect(body).toHaveAttribute("aria-activedescendant", checklist.id)
    fireEvent.keyDown(body, { key: "Tab" })
    expect(body).toHaveValue("See [[Launch checklist]]")
  })

  it("keeps the chosen note highlighted when the archive refreshes in another order", async () => {
    const plan = { id: 77, title: "Launch plan" }
    const tasks = { id: 78, title: "Launch checklist" }
    mockBgRequest.mockResolvedValue({ items: [plan, tasks] })
    render(<NotesDockPanel />)
    const body = screen.getByRole("textbox", { name: "Note content" })
    body.focus()
    fireEvent.change(body, { target: { value: "See [[" } })
    const option = await screen.findByRole("option", { name: /Launch checklist/ })
    fireEvent.keyDown(body, { key: "ArrowDown" })
    expect(body).toHaveAttribute("aria-activedescendant", option.id)
    mockBgRequest.mockResolvedValue({ items: [tasks, plan] })
    fireEvent.click(screen.getByRole("button", { name: "Refresh notes" }))
    await waitFor(() => expect(screen.getAllByRole("option")[0]).toHaveTextContent("Launch checklist"))
    expect(body).toHaveAttribute("aria-activedescendant", screen.getAllByRole("option")[0].id)
    fireEvent.keyDown(body, { key: "Enter" })
    expect(body).toHaveValue("See [[Launch checklist]]")
  })

  it("asks about unsaved dock notes before opening the Notes page (R2-XS-01)", async () => {
    render(<NotesDockPanel />)

    fireEvent.click(screen.getByRole("button", { name: "Open in Notes" }))

    expect(await screen.findByRole("dialog", { name: "Unsaved notes" })).toBeInTheDocument()
    expect(mockNavigate).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole("button", { name: "Discard" }))
    await waitFor(() => expect(mockNavigate).toHaveBeenCalledTimes(1))
    expect(String(mockNavigate.mock.calls[0][0])).toMatch(/^\/notes/)
  })

  it("names an archive row with readable preview text and opens the full note", async () => {
    const note = {
      id: 42,
      title: "Release checklist",
      content: [
        "# Release checklist",
        "<!-- tldw-knowledge:v1:%7B%22origin%22%3A%22knowledge_qa%22%7D -->",
        "- [ ] Review **status** in [[Launch|plan]].",
        "A second line remains in the editor."
      ].join("\n\n"),
      keywords: [],
      version: 1
    }
    mockBgRequest.mockImplementation(async ({ path }) =>
      path === "/api/v1/notes/42"
        ? note
        : { items: [note], pagination: { total_items: 1, total_pages: 1 } }
    )
    render(<NotesDockPanel />)
    const dock = screen.getByRole("dialog", { name: "Quick note" })

    const row = await within(dock).findByRole("button", { name: /^Release checklist/ })
    expect(row).toHaveAccessibleName("Release checklist Review status in plan.")
    fireEvent.click(row)

    const editor = await within(dock).findByPlaceholderText("Jot down notes, ideas, or observations...")
    expect(editor).toHaveValue(note.content)
  })

  it("names the Dock 'Quick note' and its list 'Notes', not 'Archive' (XP-11)", async () => {
    render(<NotesDockPanel />)
    const dock = screen.getByRole("dialog", { name: "Quick note" })

    expect(within(dock).getByText("Notes")).toBeInTheDocument()
    expect(within(dock).queryByText(/archive/i)).not.toBeInTheDocument()
    expect(within(dock).getByRole("button", { name: "Refresh notes" })).toBeInTheDocument()
    fireEvent.click(within(dock).getByRole("button", { name: "Collapse notes list" }))
    expect(within(dock).getByRole("button", { name: "Expand notes list" })).toBeInTheDocument()
    expect(dock.querySelector("[aria-label*='rchive']")).toBeNull()
  })

  it("shows the localized empty fallback for a note with only a repeated title", async () => {
    mockBgRequest.mockResolvedValue({
      items: [{ id: 43, title: "Title only", content: "# Title only", keywords: [] }],
      pagination: { total_items: 1, total_pages: 1 }
    })
    render(<NotesDockPanel />)

    const row = await screen.findByRole("button", { name: /^Title only/ })
    expect(row).toHaveAccessibleName("Title only No content")
  })

  it("keeps archive previews cached while a different note is edited", async () => {
    const formatPreview = vi.spyOn(plainTextPreview, "toPlainPreview")
    mockBgRequest.mockResolvedValue({
      items: [{ id: 42, title: "Saved note", content: "**Archive body**", keywords: [] }],
      pagination: { total_items: 1, total_pages: 1 }
    })
    render(<NotesDockPanel />)
    await screen.findByRole("button", { name: "Saved note Archive body" })
    formatPreview.mockClear()

    const editor = screen.getByPlaceholderText("Jot down notes, ideas, or observations...")
    fireEvent.change(editor, { target: { value: "Edited draft" } })

    expect(editor).toHaveValue("Edited draft")
    expect(formatPreview).not.toHaveBeenCalled()
  })
})
