import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"

const notesConnectionConfig = {
  serverUrl: "https://notes.example.test",
  authMode: "multi-user" as const,
  accessToken: "test-access-token"
}

vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({ config: notesConnectionConfig, loading: false, authorityLoading: false })
}))
vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: { getCurrentUser: vi.fn(async () => ({ id: 1, is_active: true })) }
}))
vi.mock("@/components/Notes/hooks/useNotesGraphAuthorityScope", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/Notes/hooks/useNotesGraphAuthorityScope")>()
  return {
    ...actual,
    useNotesGraphAuthorityScope: () => actual.createNotesGraphAuthorityScope(notesConnectionConfig.serverUrl, 1)
  }
})

const { mockBgRequest, mockGetSetting } = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockGetSetting: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, d?: string | { defaultValue?: string }) =>
      typeof d === "string" ? d : d?.defaultValue || key
  })
}))
vi.mock("react-router-dom", () => ({ useNavigate: () => vi.fn() }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: mockBgRequest }))
vi.mock("@/hooks/useServerOnline", () => ({ useServerOnline: () => true }))
vi.mock("@/context/demo-mode", () => ({ useDemoMode: () => ({ demoEnabled: false }) }))
vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({ capabilities: { hasNotes: true }, loading: false })
}))
vi.mock("@/components/Common/confirm-danger", () => ({ useConfirmDanger: () => vi.fn() }))
vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn(), info: vi.fn() })
}))
vi.mock("@/services/note-keywords", () => ({
  getAllNoteKeywordStats: vi.fn(async () => []),
  searchNoteKeywords: vi.fn(async () => [])
}))
vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setHistory: vi.fn(), setMessages: vi.fn(), setHistoryId: vi.fn(), setServerChatId: vi.fn(),
      setServerChatState: vi.fn(), setServerChatTopic: vi.fn(), setServerChatClusterId: vi.fn(),
      setServerChatSource: vi.fn(), setServerChatExternalRef: vi.fn()
    })
}))
vi.mock("@/services/settings/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/registry")>()
  return { ...actual, getSetting: mockGetSetting, clearSetting: vi.fn(async () => undefined) }
})
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    getChat: vi.fn(async () => null),
    listChatMessages: vi.fn(async () => []),
    getCharacter: vi.fn(async () => null)
  }
}))
vi.mock("@/components/Common/MarkdownPreview", () => ({
  MarkdownPreview: ({ content }: { content: string }) => <div>{content}</div>
}))
vi.mock("@/components/Notes/NotesListPanel", () => ({ default: () => <div /> }))

const renderPage = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <NotesManagerPage />
    </QueryClientProvider>
  )

describe("NotesManagerPage slash menu", { timeout: 60_000 }, () => {
  beforeEach(() => {
    localStorage.setItem("notes-inspector-open", "true")
    vi.clearAllMocks()
    mockGetSetting.mockResolvedValue(null)
    mockBgRequest.mockImplementation(async (request: { path?: string }) => {
      const path = String(request.path || "")
      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [{ id: "note-b", title: "Linked note", content: "Linked body", version: 1 }],
          pagination: { total_items: 1, total_pages: 1 }
        }
      }
      return {}
    })
  })

  const editor = () =>
    screen.getByPlaceholderText("Write your note here... (Markdown supported)") as HTMLTextAreaElement

  const type = (value: string) => {
    const textarea = editor()
    fireEvent.change(textarea, { target: { value } })
    textarea.setSelectionRange(value.length, value.length)
    fireEvent.select(textarea)
  }

  it("inserts the picked block with Enter", async () => {
    renderPage()
    type("/che")
    const list = await screen.findByRole("listbox", { name: "Insert block" })
    expect(list).toHaveTextContent("Checklist")
    // This file's translator leaves "{{count}}" as written.
    await waitFor(() => {
      const live = screen.getAllByTestId("suggestion-count-status").map((n) => n.textContent).join(" ")
      expect(live).toContain("blocks")
      expect(live).not.toContain("notes")
    })
    expect(editor()).toHaveAttribute("aria-controls", list.id)
    fireEvent.keyDown(editor(), { key: "Enter" })
    expect(editor()).toHaveValue("- [ ] ")
    expect(screen.queryByRole("listbox", { name: "Insert block" })).toBeNull()
  })

  it("leaves Enter alone after Escape dismisses the menu", async () => {
    renderPage()
    type("/che")
    await screen.findByRole("listbox", { name: "Insert block" })
    fireEvent.keyDown(editor(), { key: "Escape" })
    expect(screen.queryByRole("listbox", { name: "Insert block" })).toBeNull()
    expect(editor()).not.toHaveAttribute("aria-controls")
    expect(fireEvent.keyDown(editor(), { key: "Enter" })).toBe(true)
    expect(editor()).toHaveValue("/che")
  })

  it("hands over to the wikilink list for Link to note", async () => {
    renderPage()
    type("/link")
    await screen.findByRole("listbox", { name: "Insert block" })
    fireEvent.keyDown(editor(), { key: "Enter" })
    expect(editor()).toHaveValue("[[")
    editor().setSelectionRange(2, 2)
    fireEvent.select(editor())
    expect(screen.queryByRole("listbox", { name: "Insert block" })).toBeNull()
    const links = await screen.findByRole("listbox", { name: "Wikilink suggestions" })
    expect(editor()).toHaveAttribute("aria-controls", links.id)
  })

  it("opens only the slash menu when / is typed before a [[link]]", async () => {
    renderPage()
    const textarea = editor()
    fireEvent.change(textarea, { target: { value: "/[[Alpha]]" } })
    textarea.setSelectionRange(1, 1)
    fireEvent.select(textarea)
    await screen.findByRole("listbox", { name: "Insert block" })
    expect(screen.getAllByRole("listbox")).toHaveLength(1)
  })

  it("opens nothing in Rich mode", async () => {
    renderPage()
    // Positive control: the same text opens the menu in Markdown mode, so the
    // absence below is about Rich mode, not about the probe.
    type("/che")
    await screen.findByRole("listbox", { name: "Insert block" })
    fireEvent.click(screen.getByRole("button", { name: /rich/i }))
    const rich = await screen.findByRole("textbox", { name: /note content/i })
    expect(screen.queryByRole("listbox", { name: "Insert block" })).toBeNull()
    rich.textContent = "/che"
    fireEvent.input(rich)
    fireEvent.keyUp(rich)
    expect(screen.queryByRole("listbox", { name: "Insert block" })).toBeNull()
  })
})
