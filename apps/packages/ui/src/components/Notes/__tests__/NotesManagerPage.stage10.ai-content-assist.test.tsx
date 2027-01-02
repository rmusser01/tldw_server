import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"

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

const {
  mockBgRequest,
  mockMessageSuccess,
  mockMessageError,
  mockMessageWarning,
  mockMessageInfo,
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockSetSetting,
  mockClearSetting
} = vi.hoisted(() => {
  return {
    mockBgRequest: vi.fn(),
    mockMessageSuccess: vi.fn(),
    mockMessageError: vi.fn(),
    mockMessageWarning: vi.fn(),
    mockMessageInfo: vi.fn(),
    mockNavigate: vi.fn(),
    mockConfirmDanger: vi.fn(),
    mockGetSetting: vi.fn(),
    mockSetSetting: vi.fn(),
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
    info: mockMessageInfo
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
    setSetting: mockSetSetting,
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

vi.mock("@/components/Common/MarkdownPreview", () => ({
  MarkdownPreview: ({ content }: { content: string }) => (
    <div data-testid="markdown-preview-content">{content}</div>
  )
}))

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: ({
    notes,
    onSelectNote
  }: {
    notes?: Array<{ id: string | number; title?: string }>
    onSelectNote?: (id: string | number) => void
  }) => (
    <div data-testid="notes-list-panel">
      {(notes || []).map((note) => (
        <button
          key={String(note.id)}
          type="button"
          data-testid={`notes-open-button-${String(note.id)}`}
          onClick={() => onSelectNote?.(note.id)}
        >
          {note.title || `Note ${String(note.id)}`}
        </button>
      ))}
    </div>
  )
}))

const renderPage = () => {
  const queryClient = new QueryClient({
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

const openAssistMenu = () => fireEvent.click(screen.getByRole("button", { name: "Assist" }))

describe("NotesManagerPage stage 10 AI content assist actions", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockSetSetting.mockResolvedValue(undefined)
    mockClearSetting.mockResolvedValue(undefined)
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [
            { id: "note-a", title: "Alpha note", content: "Alpha source body", metadata: { keywords: [] }, version: 1 },
            { id: "note-b", title: "Beta note", content: "Beta source body", metadata: { keywords: [] }, version: 1 }
          ],
          pagination: { total_items: 2, total_pages: 1 }
        }
      }
      if (path === "/api/v1/notes/note-a" && method === "GET") {
        return {
          id: "note-a",
          title: "Alpha note",
          content: "Alpha source body",
          metadata: { keywords: [] },
          version: 1
        }
      }
      if (path === "/api/v1/notes/note-b" && method === "GET") {
        return {
          id: "note-b",
          title: "Beta note",
          content: "Beta source body",
          metadata: { keywords: [] },
          version: 1
        }
      }
      if (path.startsWith("/api/v1/notes/note-a/neighbors")) {
        return {
          nodes: [{ id: "note-a", type: "note", label: "Alpha note" }],
          edges: []
        }
      }
      if (path.startsWith("/api/v1/notes/note-b/neighbors")) {
        return {
          nodes: [{ id: "note-b", type: "note", label: "Beta note" }],
          edges: []
        }
      }
      if (path === "/api/v1/admin/notes/title-settings" && method === "GET") {
        return {
          llm_enabled: false,
          default_strategy: "heuristic",
          effective_strategy: "heuristic",
          strategies: ["heuristic", "llm", "llm_fallback"]
        }
      }
      return {}
    })
  })

  it.each([
    ["notes-toolbar-heading", "Heading 1"],
    ["notes-assist-menu", "Summarize"]
  ])("moves focus into %s and restores it on Escape", async (id, firstLabel) => {
    const user = userEvent.setup()
    renderPage()
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: { value: "Some draft content" }
    })
    const trigger = screen.getByTestId(id)
    expect(trigger).toHaveAttribute("aria-haspopup", "menu")
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    trigger.focus()
    await user.keyboard("{Enter}")
    const first = await screen.findByRole("menuitem", { name: firstLabel })
    await waitFor(() => expect(first).toHaveFocus())
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    expect(trigger).toHaveAttribute("aria-controls", first.closest('[role="menu"]')?.id)
    await user.keyboard("{Escape}")
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
  })

  it("keeps the assist actions in one Assist menu so the toolbar fits one row (R2-WRI-02)", async () => {
    renderPage()
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: { value: "Some draft content" }
    })
    expect(screen.queryByTestId("notes-assist-summarize")).not.toBeInTheDocument()
    expect(screen.queryByText("Formatting")).not.toBeInTheDocument()

    openAssistMenu()

    expect(await screen.findByRole("menuitem", { name: "Summarize" })).toHaveAttribute("data-testid", "notes-assist-summarize")
    expect(screen.getByRole("menuitem", { name: "Expand outline" })).toHaveAttribute("data-testid", "notes-assist-expand-outline")
    expect(screen.getByRole("menuitem", { name: "Suggest tags" })).toHaveAttribute("data-testid", "notes-assist-suggest-keywords")
  })

  it("applies summarize assist only after confirmation and reports latest assist", async () => {
    renderPage()
    const textarea = screen.getByPlaceholderText("Write your note here... (Markdown supported)")

    fireEvent.change(textarea, {
      target: {
        value:
          "Research notes explain baseline outcomes. They compare two model variants. Final section captures open questions."
      }
    })
    openAssistMenu()
    fireEvent.click(await screen.findByTestId("notes-assist-summarize"))

    await waitFor(() => {
      expect(mockConfirmDanger).toHaveBeenCalled()
    })

    await waitFor(() => {
      expect(
        (screen.getByPlaceholderText("Write your note here... (Markdown supported)") as HTMLTextAreaElement).value
      ).toContain("Summary:")
    })
    expect(screen.getByTestId("notes-editor-provenance")).toHaveClass("text-caption")
    expect(screen.getByTestId("notes-editor-provenance")).toHaveTextContent(
      "Latest AI assist (Summarize"
    )

    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: { value: "manual update after summary" }
    })
    await waitFor(() => {
      expect(screen.queryByTestId("notes-editor-provenance")).not.toBeInTheDocument()
    })
  })

  it("does not mutate content when summarize confirmation is rejected", async () => {
    mockConfirmDanger.mockResolvedValueOnce(false)
    renderPage()
    const textarea = screen.getByPlaceholderText(
      "Write your note here... (Markdown supported)"
    ) as HTMLTextAreaElement
    fireEvent.change(textarea, {
      target: { value: "Keep this draft exactly as typed." }
    })

    openAssistMenu()
    fireEvent.click(await screen.findByTestId("notes-assist-summarize"))

    await waitFor(() => {
      expect(mockConfirmDanger).toHaveBeenCalled()
    })
    expect(textarea.value).toBe("Keep this draft exactly as typed.")
    expect(screen.queryByTestId("notes-editor-provenance")).not.toBeInTheDocument()
  })

  it("keeps the draft and shows retry guidance when local assist fails", async () => {
    mockConfirmDanger.mockRejectedValueOnce(new Error("internal_assist_error"))
    renderPage()
    const textarea = screen.getByPlaceholderText("Write your note here... (Markdown supported)")
    fireEvent.change(textarea, { target: { value: "Keep this draft exactly as typed." } })
    openAssistMenu()
    fireEvent.click(await screen.findByTestId("notes-assist-summarize"))

    await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith("Could not finish the note suggestion. Try again."))
    expect(textarea).toHaveValue("Keep this draft exactly as typed.")
  })

  it("suggests keywords with explicit selection and reports latest assist after apply", async () => {
    const user = userEvent.setup()
    renderPage()
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: {
        value:
          "Quantum models track entanglement and decoherence. Quantum experiments repeat entanglement checks."
      }
    })

    await user.click(screen.getByRole("button", { name: "Assist" }))
    await user.click(await screen.findByTestId("notes-assist-suggest-keywords"))

    await screen.findByTestId("notes-assist-keyword-suggestions-modal", {}, { timeout: 10_000 })

    expect(mockConfirmDanger).not.toHaveBeenCalled()
    // NL-17: words used once are not offered, nothing new is pre-ticked, and the
    // modal says where the suggestions come from.
    expect(screen.getByTestId("notes-assist-keyword-source")).toHaveTextContent(
      "Based on word frequency in this note"
    )
    expect(screen.queryByTestId("notes-assist-keyword-option-checks")).not.toBeInTheDocument()
    const quantumOption = screen.getByTestId("notes-assist-keyword-option-quantum")
    expect(quantumOption).not.toBeChecked()
    expect(screen.getByTestId("notes-assist-keyword-option-entanglement")).not.toBeChecked()
    await user.click(quantumOption)
    await user.click(screen.getByRole("button", { name: "Apply selected" }))

    await waitFor(() => {
      expect(mockMessageSuccess).toHaveBeenCalledWith("Applied suggested tags.")
    })
    expect(screen.getByTestId("notes-editor-provenance")).toHaveTextContent(
      "Latest AI assist (Suggest tags"
    )
    const editorKeywordsControl = screen.getByTestId("notes-keywords-editor")
    expect(within(editorKeywordsControl).getByText("quantum")).toBeInTheDocument()
    expect(within(editorKeywordsControl).queryByText("entanglement")).not.toBeInTheDocument()
  })

  it("does not attach suggested keywords when the review modal is canceled", async () => {
    renderPage()
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: {
        value:
          "Quantum models track entanglement and decoherence. Quantum experiments repeat entanglement checks."
      }
    })

    openAssistMenu()
    fireEvent.click(await screen.findByTestId("notes-assist-suggest-keywords"))
    const modal = await screen.findByTestId("notes-assist-keyword-suggestions-modal")
    expect(modal).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))

    await waitFor(() => {
      expect(screen.queryByTestId("notes-editor-provenance")).not.toBeInTheDocument()
    })
    const editorKeywordsControl = screen.getByTestId("notes-keywords-editor")
    expect(within(editorKeywordsControl).queryByText("quantum")).not.toBeInTheDocument()
  })

  it("clears AI undo state when switching to a different note", async () => {
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-open-button-note-a"))
    await waitFor(() => {
      expect(screen.getByDisplayValue("Alpha note")).toBeInTheDocument()
    })

    openAssistMenu()
    fireEvent.click(await screen.findByTestId("notes-assist-summarize"))
    expect(await screen.findByTestId("notes-undo-assist")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("notes-open-button-note-b"))

    await waitFor(() => {
      expect(screen.getByDisplayValue("Beta note")).toBeInTheDocument()
    })
    expect(screen.getByDisplayValue("Beta source body")).toBeInTheDocument()
    expect(screen.queryByTestId("notes-undo-assist")).not.toBeInTheDocument()
  })
})
