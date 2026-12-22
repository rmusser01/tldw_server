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
vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: (props: { onSelectNote: (id: string) => void }) => (
    <button type="button" onClick={() => props.onSelectNote("11")}>Open Alpha</button>
  )
}))
const { askNotes } = vi.hoisted(() => ({ askNotes: vi.fn() }))
vi.mock("@/services/notes-ask", async () => ({
  ...(await vi.importActual<typeof import("@/services/notes-ask")>("@/services/notes-ask")),
  askNotes
}))

const renderPage = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <NotesManagerPage />
    </QueryClientProvider>
  )


describe("NotesManagerPage Ask tab", { timeout: 60_000 }, () => {
  beforeEach(() => {
    localStorage.clear()
    vi.clearAllMocks()
    mockGetSetting.mockResolvedValue(null)
    askNotes.mockResolvedValue({ answer: "Ferns need shade.", sources: [] })
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/?")) return { items: [], pagination: { total_items: 0, total_pages: 1 } }
      if (path === "/api/v1/notes/11") {
        return {
          id: 11, title: "Alpha", content: "Start. End.", metadata: { keywords: [] }, version: 1,
          last_modified: "2026-10-19T10:00:00.000Z", ...(method === "PUT" ? { version: 2 } : {})
        }
      }
      return {}
    })
  })

  const editor = () =>
    screen.getByPlaceholderText("Write your note here... (Markdown supported)") as HTMLTextAreaElement

  const openNote = async () => {
    renderPage()
    fireEvent.click(screen.getByRole("button", { name: "Open Alpha" }))
    await waitFor(() => expect(editor()).toHaveValue("Start. End."))
  }

  const askAndInsert = async () => {
    fireEvent.change(await screen.findByLabelText("Ask about your notes"), { target: { value: "Light?" } })
    fireEvent.click(screen.getByRole("button", { name: "Ask" }))
    fireEvent.click(await screen.findByRole("button", { name: "Insert answer" }))
  }

  const savedContent = async () => {
    fireEvent.click(screen.getByRole("button", { name: /^save/i }))
    await waitFor(() =>
      expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/notes/11", method: "PUT" }))
    )
    const put = mockBgRequest.mock.calls.map(([r]) => r).find((r) => r.method === "PUT")
    return put.body.content as string
  }

  it("opens the Inspector on the Ask tab from the note menu, below the auto-open width", async () => {
    await openNote()
    expect(screen.queryByTestId("notes-inspector-rail")).toBeNull()
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Ask about this note" }))
    expect(await screen.findByTestId("notes-inspector-rail")).toBeInTheDocument()
    expect(screen.getByTestId("notes-inspector-tab-ask")).toHaveAttribute("aria-selected", "true")
    expect(screen.getByLabelText("Ask about your notes")).toBeVisible()
  })

  // I3 and I4: the menu moves focus to the question, lifts the small-screen
  // height cap, and opens the Inspector without storing a layout choice.
  it("focuses the question without remembering the Inspector as open", async () => {
    await openNote()
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByRole("menuitem", { name: "Ask about this note" }))
    const question = await screen.findByLabelText("Ask about your notes")
    await waitFor(() => expect(document.activeElement).toBe(question))
    // Ruling 29: a larger but bounded cap, so the rail scrolls and the editor keeps height.
    const rail = screen.getByTestId("notes-inspector-rail")
    expect(rail).toHaveClass("max-h-[60%]", "overflow-auto", "xl:max-h-none")
    expect(rail).not.toHaveClass("max-h-[min(14rem,35%)]")
    expect(localStorage.getItem("notes-inspector-open")).toBeNull()

    fireEvent.click(screen.getByTestId("notes-inspector-tab-links"))
    expect(rail).toHaveClass("max-h-[min(14rem,35%)]")
    expect(rail).not.toHaveClass("max-h-[60%]")
  })

  // M4: another Inspector tab hides Ask without throwing away its answer.
  it("keeps the answer when the user switches Inspector tabs and back", async () => {
    localStorage.setItem("notes-inspector-open", "true")
    await openNote()
    fireEvent.click(screen.getByTestId("notes-inspector-tab-ask"))
    fireEvent.change(await screen.findByLabelText("Ask about your notes"), { target: { value: "Light?" } })
    fireEvent.click(screen.getByRole("button", { name: "Ask" }))
    // The answer is revealed once the lazy preview loads, so wait for it to show.
    await waitFor(() => expect(screen.getByText("Ferns need shade.")).toBeVisible())
    fireEvent.click(screen.getByTestId("notes-inspector-tab-links"))
    expect(screen.getByText("Ferns need shade.")).not.toBeVisible()
    fireEvent.click(screen.getByTestId("notes-inspector-tab-ask"))
    expect(screen.getByText("Ferns need shade.")).toBeVisible()
    expect(screen.getByLabelText("Ask about your notes")).toHaveValue("Light?")
  })

  // #63: a draft cannot use Ask yet, but it can still be handed to Chat.
  it("still offers Chat about this note for an unsaved draft with content", async () => {
    renderPage()
    fireEvent.change(editor(), { target: { value: "Draft thoughts" } })
    fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
    expect(await screen.findByRole("menuitem", { name: "Chat about this note" })).toBeInTheDocument()
    expect(screen.queryByRole("menuitem", { name: "Ask about this note" })).not.toBeInTheDocument()
  })

  it("inserts the answer at the Markdown caret and keeps the rest", async () => {
    localStorage.setItem("notes-inspector-open", "true")
    await openNote()
    fireEvent.click(await screen.findByTestId("notes-inspector-tab-ask"))
    editor().setSelectionRange(6, 6)
    fireEvent.select(editor())
    await askAndInsert()
    await waitFor(() => expect(editor().value).toContain("Ferns need shade."))
    const value = editor().value
    expect(value.startsWith("Start.")).toBe(true)
    expect(value.indexOf("**Q:** Light?")).toBeGreaterThan(value.indexOf("Start."))
    expect(value.endsWith("End.")).toBe(true)
    expect(value.indexOf("Ferns need shade.")).toBeLessThan(value.indexOf("End."))
    expect(await savedContent()).toBe(value)
  })

  it("keeps the next line out of the inserted paragraph", async () => {
    localStorage.setItem("notes-inspector-open", "true")
    mockBgRequest.mockImplementation(async (request: { path?: string }) => {
      const path = String(request.path || "")
      if (path.startsWith("/api/v1/notes/?")) return { items: [], pagination: { total_items: 0, total_pages: 1 } }
      if (path === "/api/v1/notes/11") {
        return { id: 11, title: "Alpha", content: "Line one\nLine two", metadata: { keywords: [] }, version: 1, last_modified: "2026-10-19T10:00:00.000Z" }
      }
      return {}
    })
    renderPage()
    fireEvent.click(screen.getByRole("button", { name: "Open Alpha" }))
    await waitFor(() => expect(editor()).toHaveValue("Line one\nLine two"))
    fireEvent.click(await screen.findByTestId("notes-inspector-tab-ask"))
    editor().setSelectionRange(8, 8)
    fireEvent.select(editor())
    await askAndInsert()
    await waitFor(() => expect(editor().value).toContain("Ferns need shade."))
    expect(editor().value).toBe("Line one\n\n**Q:** Light?\n\nFerns need shade.\n\nLine two")
  })

  it("appends the answer in Rich mode, shows it and saves it", async () => {
    localStorage.setItem("notes-inspector-open", "true")
    await openNote()
    fireEvent.click(screen.getByRole("button", { name: /rich/i }))
    const rich = await screen.findByRole("textbox", { name: /note content/i })
    fireEvent.click(await screen.findByTestId("notes-inspector-tab-ask"))
    await askAndInsert()
    await waitFor(() => expect(rich.textContent).toContain("Ferns need shade."))
    expect(rich.textContent).toContain("Start. End.")
    const saved = await savedContent()
    expect(saved).toContain("Ferns need shade.")
    expect(saved.startsWith("Start. End.")).toBe(true)
  })
})
