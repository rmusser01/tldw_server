import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"

// Pin the notes authority scope like stage44. Without it, whether the notes
// list (and so every wikilink lookup) loads depends on ambient connection
// state from whichever test files ran beside this one.
const notesConnectionConfig = {
  serverUrl: "https://notes.example.test",
  authMode: "multi-user" as const,
  accessToken: "test-access-token"
}

vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    config: notesConnectionConfig,
    loading: false,
    authorityLoading: false
  })
}))

vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: {
    getCurrentUser: vi.fn(async () => ({ id: 1, is_active: true }))
  }
}))

vi.mock("@/components/Notes/hooks/useNotesGraphAuthorityScope", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/Notes/hooks/useNotesGraphAuthorityScope")>()
  return {
    ...actual,
    useNotesGraphAuthorityScope: () =>
      actual.createNotesGraphAuthorityScope(notesConnectionConfig.serverUrl, 1)
  }
})

const FAR_NOTE_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
const WEEKLY_OLD_ID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
const WEEKLY_NEW_ID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"

// The whole library. Only "Linked note" is on the loaded list page; the rest
// are reachable only through the server (resolve and title search).
const LIBRARY = [
  { id: "note-b", title: "Linked note" },
  { id: FAR_NOTE_ID, title: "Attention is all you need" },
  { id: WEEKLY_OLD_ID, title: "Weekly sync" },
  { id: WEEKLY_NEW_ID, title: "Weekly sync" }
]

const normalizeTitle = (title: string) => title.trim().replace(/\s+/g, " ").toLowerCase()

const {
  mockBgRequest,
  mockMessageSuccess,
  mockMessageError,
  mockMessageWarning,
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting
} = vi.hoisted(() => {
  return {
    mockBgRequest: vi.fn(),
    mockMessageSuccess: vi.fn(),
    mockMessageError: vi.fn(),
    mockMessageWarning: vi.fn(),
    mockNavigate: vi.fn(),
    mockConfirmDanger: vi.fn(),
    mockGetSetting: vi.fn(),
    mockClearSetting: vi.fn()
  }
})

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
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
    }
  })
}))

vi.mock("react-router-dom", () => ({
  useNavigate: () => mockNavigate
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/context/demo-mode", () => ({
  useDemoMode: () => ({ demoEnabled: false })
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasNotes: true },
    loading: false
  })
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => mockConfirmDanger
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({
    success: mockMessageSuccess,
    error: mockMessageError,
    warning: mockMessageWarning,
    info: vi.fn()
  })
}))

vi.mock("@/services/note-keywords", () => ({
  getAllNoteKeywordStats: vi.fn(async () => []),
  searchNoteKeywords: vi.fn(async () => [])
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setHistory: vi.fn(),
      setMessages: vi.fn(),
      setHistoryId: vi.fn(),
      setServerChatId: vi.fn(),
      setServerChatState: vi.fn(),
      setServerChatTopic: vi.fn(),
      setServerChatClusterId: vi.fn(),
      setServerChatSource: vi.fn(),
      setServerChatExternalRef: vi.fn()
    })
}))

vi.mock("@/services/settings/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/registry")>()
  return {
    ...actual,
    getSetting: mockGetSetting,
    clearSetting: mockClearSetting
  }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    getChat: vi.fn(async () => null),
    listChatMessages: vi.fn(async () => []),
    getCharacter: vi.fn(async () => null)
  }
}))

// A stand-in preview that renders the wikilink anchors the page emitted. The
// real Markdown rendering is covered by wikilinks.ux-contract.test.tsx and
// wikilinks.markdown-render.test.tsx.
vi.mock("@/components/Common/MarkdownPreview", () => ({
  MarkdownPreview: ({ content }: { content: string }) => {
    const links = Array.from(
      content.matchAll(/\]\((#note(?:-new)?:[^\s)]+)(?:\s+"([^"]*)")?\)/g)
    )
    if (links.length > 0) {
      return (
        <div>
          {links.map(([, href, title]) => (
            <a
              key={href}
              data-testid={
                href.startsWith("#note-new:")
                  ? "markdown-preview-create-link"
                  : "markdown-preview-note-link"
              }
              href={href}
              title={title}
            >
              wikilink
            </a>
          ))}
        </div>
      )
    }
    return <div data-testid="markdown-preview-content">{content}</div>
  }
}))

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: () => <div data-testid="notes-list-panel" />
}))

const renderPage = (client?: QueryClient) => {
  const queryClient = client ?? new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage />
    </QueryClientProvider>
  )
}

// antd-heavy page: each interaction can take seconds on a loaded runner.
describe("NotesManagerPage stage 7 wikilinks", { timeout: 60_000 }, () => {
  beforeEach(() => {
    // These tests read the Inspector: start with it open, as a user who opened it once (R2-WRI-04).
    localStorage.setItem("notes-inspector-open", "true")
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)

    mockBgRequest.mockImplementation(async (request: {
      path?: string
      method?: string
      body?: { titles?: unknown; ids?: unknown }
    }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()

      if (path === "/api/v1/notes/wikilinks/resolve" && method === "POST") {
        const titles: string[] = Array.isArray(request.body?.titles) ? request.body.titles : []
        const ids: string[] = Array.isArray(request.body?.ids) ? request.body.ids : []
        return {
          titles: titles.map((title) => {
            const matches = LIBRARY.filter((note) => normalizeTitle(note.title) === normalizeTitle(title))
            return {
              title,
              note_id: matches[0]?.id ?? null,
              note_title: matches[0]?.title ?? null,
              candidate_count: matches.length
            }
          }),
          ids: ids.map((id) => {
            const match = LIBRARY.find((note) => note.id === id)
            return { id, note_id: match?.id ?? null, note_title: match?.title ?? null }
          })
        }
      }
      if (path.startsWith("/api/v1/notes/search/?") && path.includes("title_only=true")) {
        const query = new URLSearchParams(path.split("?")[1]).get("query") || ""
        const items = LIBRARY.filter((note) =>
          note.title.toLowerCase().includes(query.toLowerCase())
        ).map((note) => ({ ...note, content: "", version: 1 }))
        return { items, total: items.length }
      }
      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [{ id: "note-b", title: "Linked note", content: "Linked body", version: 1 }],
          pagination: { total_items: 1, total_pages: 1 }
        }
      }
      if (path.startsWith("/api/v1/notes/note-b/neighbors")) {
        // The server projected a [[Linked note]] title link from the far note.
        return {
          nodes: [
            { id: "note-b", type: "note", label: "Linked note" },
            { id: FAR_NOTE_ID, type: "note", label: "Attention is all you need" }
          ],
          edges: [
            { id: "wl-1", source: FAR_NOTE_ID, target: "note-b", type: "wikilink", directed: true },
            { id: "bl-1", source: "note-b", target: FAR_NOTE_ID, type: "backlink", directed: true }
          ]
        }
      }
      if (path === "/api/v1/notes/note-b" && method === "GET") {
        return {
          id: "note-b",
          title: "Linked note",
          content: "Loaded linked content",
          metadata: { keywords: [] },
          version: 2,
          last_modified: "2026-02-18T11:00:00.000Z"
        }
      }
      if (path === `/api/v1/notes/${FAR_NOTE_ID}` && method === "GET") {
        return {
          id: FAR_NOTE_ID,
          title: "Attention is all you need",
          content: "A note beyond the loaded page",
          metadata: { keywords: [] },
          version: 1,
          last_modified: "2026-02-18T11:00:00.000Z"
        }
      }
      return {}
    })
  })

  const requestedPaths = (method: string) =>
    mockBgRequest.mock.calls
      .map(([request]) => request)
      .filter((request) => String(request?.method || "GET").toUpperCase() === method)
      .map((request) => String(request?.path || ""))

  const getEditor = () =>
    screen.getByPlaceholderText("Write your note here... (Markdown supported)")

  const openWikilink = async (mode: string, value: string, queryClient?: QueryClient) => {
    renderPage(queryClient)
    if (mode === "Markdown") {
      const textarea = getEditor()
      fireEvent.change(textarea, { target: { value } })
      return textarea
    }
    fireEvent.click(screen.getByTestId("notes-input-mode-wysiwyg"))
    const editor = await screen.findByTestId("notes-wysiwyg-editor")
    editor.focus()
    editor.textContent = value
    window.getSelection()?.collapse(editor.firstChild, value.length)
    fireEvent.keyUp(editor, { key: value.slice(-1) })
    return editor
  }

  it.each(["Markdown", "Rich"])("%s identifies the eighth option when the ninth has the same title", async mode => {
    const client = new QueryClient()
    const editor = await openWikilink(mode, "[[weekly", client)
    const list = await screen.findByTestId("notes-wikilink-suggestions")
    await waitFor(() => expect(within(list).getAllByRole("option")).toHaveLength(2))
    client.setQueriesData({ queryKey: ["notes-wikilink-suggest"] }, [
      ...Array.from({ length: 7 }, (_, i) => ({ id: String(i + 1), title: `Weekly agenda ${i}` })),
      ...LIBRARY.filter(note => note.title === "Weekly sync")
    ])
    await waitFor(() => expect(within(list).getAllByRole("option")).toHaveLength(8))
    fireEvent.keyDown(editor, { key: "ArrowUp" })
    const chosen = within(list).getByRole("option", { selected: true })
    expect(chosen).toHaveAccessibleName(`Weekly sync (${WEEKLY_OLD_ID})`)
    fireEvent.keyDown(editor, { key: "Tab" })
    const link = `[[id:${WEEKLY_OLD_ID}]]`
    if (mode === "Markdown") expect(editor).toHaveValue(link)
    else expect(editor).toHaveTextContent(link)
  })

  it.each(["Markdown", "Rich"])("%s keeps the chosen wikilink when library results reorder", async mode => {
    const client = new QueryClient()
    const editor = await openWikilink(mode, "[[weekly", client)
    const list = await screen.findByTestId("notes-wikilink-suggestions")
    await waitFor(() => expect(within(list).getAllByRole("option")).toHaveLength(2))
    fireEvent.keyDown(editor, { key: "ArrowDown" })
    const active = () => editor.getAttribute("aria-activedescendant")
    expect(active()).toBe(within(list).getAllByRole("option")[1].id)
    client.setQueriesData({ queryKey: ["notes-wikilink-suggest"] }, [
      { id: FAR_NOTE_ID, title: "Weekly agenda" },
      ...LIBRARY.filter(note => note.title === "Weekly sync")
    ])
    await waitFor(() => expect(within(list).getAllByRole("option")).toHaveLength(3))
    const chosen = within(list).getAllByRole("option")[2]
    expect(active()).toBe(chosen.id)
    expect(chosen).toHaveAttribute("aria-selected", "true")
    fireEvent.keyDown(editor, { key: "Enter" })
    const link = `[[id:${WEEKLY_NEW_ID}]]`
    if (mode === "Markdown") expect(editor).toHaveValue(link)
    else expect(editor).toHaveTextContent(link)
  })

  it.each(["Markdown", "Rich"])("%s preserves native editing keys during wikilink selection", async (mode) => {
    const editor = await openWikilink(mode, "[[Li")
    const list = await screen.findByTestId("notes-wikilink-suggestions")
    expect(list).toHaveTextContent("Linked note")
    for (const key of [
      { key: "Enter", isComposing: true },
      { key: "Escape", keyCode: 229 },
      { key: "ArrowUp", shiftKey: true },
      { key: "Tab", shiftKey: true },
      { key: "Enter", shiftKey: true }
    ]) {
      expect(fireEvent.keyDown(editor, key)).toBe(true)
      expect(list).toBeInTheDocument()
    }
    expect(fireEvent.keyDown(editor, { key: "Tab" })).toBe(false)
    if (mode === "Markdown") expect(editor).toHaveValue("[[Linked note]]")
    else expect(editor).toHaveTextContent("[[Linked note]]")
  })

  it.each(["Markdown", "Rich"])("%s matches repeated spaces before offering to create a duplicate", async mode => {
    const editor = await openWikilink(mode, "[[Attention  is all you need")
    const match = await screen.findByRole("option", { name: "Attention is all you need" })
    expect(editor).toHaveAttribute("aria-activedescendant", match.id)
    expect(screen.queryByTestId("notes-wikilink-suggestion-create")).not.toBeInTheDocument()
    fireEvent.keyDown(editor, { key: "Enter" })
    if (mode === "Markdown") expect(editor).toHaveValue("[[Attention is all you need]]")
    else expect(editor).toHaveTextContent("[[Attention is all you need]]")
  })

  it.each(["Markdown", "Rich"])("%s restores the editor only when the focused Create note action disappears", async mode => {
    const client = new QueryClient()
    const editor = await openWikilink(mode, "[[weekly", client)
    const list = await screen.findByTestId("notes-wikilink-suggestions")
    await waitFor(() => expect(within(list).getAllByRole("option")).toHaveLength(2))
    const create = screen.getByTestId("notes-wikilink-suggestion-create")
    create.focus()
    const update = (title: string) => client.setQueriesData({ queryKey: ["notes-wikilink-suggest"] }, [
      { id: FAR_NOTE_ID, title }
    ])
    update("Weekly agenda")
    await within(list).findByRole("option", { name: "Weekly agenda" })
    expect(create).toHaveFocus()
    update("Weekly")
    await waitFor(() => expect(create).not.toBeInTheDocument())
    expect(editor).toHaveFocus()
    if (mode === "Markdown") expect(editor).toHaveValue("[[weekly")
    else expect(editor).toHaveTextContent("[[weekly")
  })

  it.each(["Markdown", "Rich"])("%s reaches Create note after the last match without accepting it", async mode => {
    const editor = await openWikilink(mode, "[[Li")
    const list = await screen.findByTestId("notes-wikilink-suggestions")
    expect(list).toHaveTextContent("Linked note")
    const create = screen.getByTestId("notes-wikilink-suggestion-create")
    fireEvent.keyDown(editor, { key: "ArrowDown" })
    expect(create).toHaveFocus()
    fireEvent.keyDown(create, { key: "ArrowUp" })
    expect(editor).toHaveFocus()
    expect(create).toBeInTheDocument()
    fireEvent.keyDown(editor, { key: "ArrowDown" })
    expect(create).toHaveFocus()
    fireEvent.keyDown(create, { key: "Escape" })
    expect(editor).toHaveFocus()
    expect(create).not.toBeInTheDocument()
    if (mode === "Markdown") expect(editor).toHaveValue("[[Li")
    else expect(editor).toHaveTextContent("[[Li")
  })

  it.each(["Markdown", "Rich"])("%s closes Create note when focus leaves the suggestions", async mode => {
    const editor = await openWikilink(mode, "[[Novel title")
    const create = await screen.findByTestId("notes-wikilink-suggestion-create")
    fireEvent.keyDown(editor, { key: "ArrowDown" })
    expect(create).toHaveFocus()
    const title = screen.getByPlaceholderText("Title")
    title.focus()
    await waitFor(() => expect(create).not.toBeInTheDocument())
    expect(title).toHaveFocus()
  })

  it.each(["Markdown", "Rich"])("%s dismisses a create-only offer without editing", async (mode) => {
    const editor = await openWikilink(mode, "[[Novel title")
    const create = await screen.findByTestId("notes-wikilink-suggestion-create")
    fireEvent.keyDown(editor, { key: "Escape" })
    expect(create).not.toBeInTheDocument()
    if (mode === "Markdown") expect(editor).toHaveValue("[[Novel title")
    else expect(editor).toHaveTextContent("[[Novel title")
  })

  it("shows wikilink suggestions and inserts selected title", async () => {
    renderPage()

    const textarea = screen.getByPlaceholderText("Write your note here... (Markdown supported)")
    fireEvent.change(textarea, { target: { value: "See [[Li" } })

    const suggestions = await screen.findByTestId("notes-wikilink-suggestions")
    expect(suggestions).toHaveTextContent("Linked note")

    fireEvent.keyDown(textarea, { key: "Enter" })

    await waitFor(() => {
      expect(
        screen.getByPlaceholderText("Write your note here... (Markdown supported)")
      ).toHaveValue("See [[Linked note]]")
    })
  })

  // AX-12: the suggestions are a listbox the note textarea controls, so a
  // screen reader hears the highlighted note and how many there are. The
  // editor stays a textbox; it never reads as a combo box.
  it("points the note editor into its wikilink suggestion listbox", async () => {
    renderPage()
    const textarea = getEditor()
    expect(screen.getByRole("textbox", { name: "Note content" })).toBe(textarea)
    expect(textarea).not.toHaveAttribute("aria-expanded")
    expect(textarea).not.toHaveAttribute("aria-controls")

    fireEvent.change(textarea, { target: { value: "See [[Li" } })
    const suggestions = await screen.findByTestId("notes-wikilink-suggestions")
    expect(suggestions).toHaveAttribute("role", "listbox")
    expect(getEditor()).not.toHaveAttribute("role")
    expect(getEditor()).toHaveAttribute("aria-autocomplete", "list")
    expect(getEditor()).toHaveAttribute("aria-controls", suggestions.id)
    const options = within(suggestions).getAllByRole("option")
    expect(options[0]).toHaveTextContent("Linked note")
    expect(options[0]).toHaveAttribute("aria-selected", "true")
    expect(getEditor()).toHaveAttribute("aria-activedescendant", options[0].id)
    expect(within(suggestions).queryAllByRole("button")).toEqual([])
    // This file's translator leaves "{{count}}" as written.
    await waitFor(() => expect(screen.getByTestId("suggestion-count-status")).toHaveTextContent("{{count}} notes"))
  })

  it.each(['Enter', 'Tab'])('accepts a wikilink before list continuation with %s', async (key) => {
    renderPage()
    const textarea = getEditor() as HTMLTextAreaElement
    fireEvent.change(textarea, { target: { value: '- [[Li' } })
    textarea.setSelectionRange(6, 6)
    fireEvent.select(textarea)
    expect(await screen.findByTestId('notes-wikilink-suggestions')).toHaveTextContent('Linked note')
    fireEvent.keyDown(textarea, { key })
    await waitFor(() => expect(getEditor()).toHaveValue('- [[Linked note]]'))
  })

  it("opens resolved wikilink when clicked in preview mode", async () => {
    renderPage()

    const textarea = screen.getByPlaceholderText("Write your note here... (Markdown supported)")
    fireEvent.change(textarea, { target: { value: "[[Linked note]]" } })

    fireEvent.click(screen.getByRole("button", { name: "Preview" }))
    fireEvent.click(await screen.findByTestId("markdown-preview-note-link"))

    await waitFor(() => {
      const openedLinkedNote = mockBgRequest.mock.calls.some(([request]) => {
        const path = String(request?.path || "")
        const method = String(request?.method || "GET").toUpperCase()
        return path === "/api/v1/notes/note-b" && method === "GET"
      })
      expect(openedLinkedNote).toBe(true)
    })
  })

  it("opens resolved wikilink when clicked in split preview", async () => {
    renderPage()

    const textarea = screen.getByPlaceholderText("Write your note here... (Markdown supported)")
    fireEvent.change(textarea, { target: { value: "Reference [[Linked note]] here" } })

    fireEvent.click(screen.getByRole("button", { name: "Split" }))
    fireEvent.click(await screen.findByTestId("markdown-preview-note-link"))

    await waitFor(() => {
      const openedLinkedNote = mockBgRequest.mock.calls.some(([request]) => {
        const path = String(request?.path || "")
        const method = String(request?.method || "GET").toUpperCase()
        return path === "/api/v1/notes/note-b" && method === "GET"
      })
      expect(openedLinkedNote).toBe(true)
    })
  })

  // NE-02 (#3110): links and autocomplete must not depend on the loaded page.

  it("opens a [[Title]] link to a note beyond the loaded page", async () => {
    renderPage()

    fireEvent.change(getEditor(), { target: { value: "See [[attention is all you need]]" } })
    fireEvent.click(screen.getByRole("button", { name: "Preview" }))

    const link = await screen.findByTestId("markdown-preview-note-link")
    expect(link.getAttribute("href")).toBe(`#note:${FAR_NOTE_ID}`)
    fireEvent.click(link)

    await waitFor(() => {
      expect(requestedPaths("GET")).toContain(`/api/v1/notes/${FAR_NOTE_ID}`)
    })
  })

  it("opens an [[id:UUID]] link", async () => {
    renderPage()

    fireEvent.change(getEditor(), { target: { value: `See [[id:${FAR_NOTE_ID}]]` } })
    fireEvent.click(screen.getByRole("button", { name: "Preview" }))
    fireEvent.click(await screen.findByTestId("markdown-preview-note-link"))

    await waitFor(() => {
      expect(requestedPaths("GET")).toContain(`/api/v1/notes/${FAR_NOTE_ID}`)
    })
  })

  it("suggests notes from the whole library through the server title search", async () => {
    renderPage()

    fireEvent.change(getEditor(), { target: { value: "Read [[atten" } })

    const suggestions = await screen.findByTestId("notes-wikilink-suggestions")
    await waitFor(() => {
      expect(suggestions).toHaveTextContent("Attention is all you need")
    })
    expect(
      requestedPaths("GET").some(
        (path) =>
          path.startsWith("/api/v1/notes/search/?") &&
          path.includes("title_only=true") &&
          path.includes("query=atten")
      )
    ).toBe(true)

    fireEvent.keyDown(getEditor(), { key: "Enter" })

    await waitFor(() => {
      expect(getEditor()).toHaveValue("Read [[Attention is all you need]]")
    })
  })

  it("inserts an id link when the picked title is shared by several notes", async () => {
    renderPage()

    fireEvent.change(getEditor(), { target: { value: "[[weekly" } })

    const suggestions = await screen.findByTestId("notes-wikilink-suggestions")
    await waitFor(() => {
      expect(within(suggestions).getAllByRole("option")).toHaveLength(2)
    })

    fireEvent.keyDown(getEditor(), { key: "Enter" })

    await waitFor(() => {
      expect(getEditor()).toHaveValue(`[[id:${WEEKLY_OLD_ID}]]`)
    })
  })

  it("offers + Create note while typing a link to a title no note has (R2-LNK-02)", async () => {
    renderPage()

    fireEvent.change(getEditor(), { target: { value: "Plan: [[Brand new idea" } })

    // This file's t() mock does not interpolate {{title}}.
    expect(await screen.findByRole("button", { name: /\+ Create note/ })).toBeInTheDocument()
  })

  it("closes the typed link when + Create note starts the new note (R2-LNK-05)", async () => {
    renderPage()

    fireEvent.change(getEditor(), { target: { value: "Plan: [[Brand new idea" } })
    fireEvent.click(await screen.findByRole("button", { name: /\+ Create note/ }))

    await waitFor(() => expect(screen.getByPlaceholderText("Title")).toHaveValue("Brand new idea"))
    const savedSource = mockBgRequest.mock.calls
      .map(([request]) => request)
      .find((request) => request?.method === "POST" && request?.path === "/api/v1/notes/")
    expect(savedSource?.body?.content).toBe("Plan: [[Brand new idea]]")
  })

  it("offers to create the note for an unresolved link", async () => {
    renderPage()

    fireEvent.change(getEditor(), { target: { value: "Plan: [[Plain Title Test]]" } })
    fireEvent.click(screen.getByRole("button", { name: "Preview" }))

    const createLink = await screen.findByTestId("markdown-preview-create-link")
    expect(createLink.getAttribute("title")).toContain("Create note")
    // The preview styles create-note links as missing, so they look different from resolved links.
    expect(screen.getByTestId("notes-preview-surface").className).toContain("a[href^='#note-new:']")
    fireEvent.click(createLink)

    await waitFor(() => {
      expect(screen.getByPlaceholderText("Title")).toHaveValue("Plain Title Test")
    })
    // The new note is a draft: its body is empty and ready for typing.
    expect(getEditor()).toHaveValue("")
  })

  it("shows the note that links here by [[Title]] under Backlinks", async () => {
    renderPage()

    fireEvent.change(getEditor(), { target: { value: "[[Linked note]]" } })
    fireEvent.click(screen.getByRole("button", { name: "Preview" }))
    fireEvent.click(await screen.findByTestId("markdown-preview-note-link"))
    await waitFor(() => {
      expect(screen.getByPlaceholderText("Title")).toHaveValue("Linked note")
    })

    // Connections load on demand: the section must be opened first.
    fireEvent.click(screen.getByTestId("notes-section-connections-toggle"))

    const backlinks = await screen.findByTestId("notes-backlinks-list")
    expect(
      within(backlinks).getByRole("button", { name: "Attention is all you need" })
    ).toBeInTheDocument()
  })

  it("keeps an unknown title as plain text when the server can't answer", async () => {
    mockBgRequest.mockImplementation(async (request: { path?: string }) => {
      const path = String(request.path || "")
      if (path === "/api/v1/notes/wikilinks/resolve") throw new Error("offline")
      return {}
    })
    renderPage()

    fireEvent.change(getEditor(), { target: { value: "Plan: [[Plain Title Test]]" } })
    fireEvent.click(screen.getByRole("button", { name: "Preview" }))

    expect(await screen.findByTestId("markdown-preview-content")).toHaveTextContent(
      "Plan: [[Plain Title Test]]"
    )
    expect(screen.queryByTestId("markdown-preview-create-link")).toBeNull()
  })
})
