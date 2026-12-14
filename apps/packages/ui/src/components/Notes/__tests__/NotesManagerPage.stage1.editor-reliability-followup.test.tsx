import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { LAST_NOTE_ID_SETTING } from "@/services/settings/ui-settings"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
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
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting,
  mockCapabilities
} = vi.hoisted(() => {
  return {
    mockBgRequest: vi.fn(),
    mockMessageSuccess: vi.fn(),
    mockMessageError: vi.fn(),
    mockMessageWarning: vi.fn(),
    mockNavigate: vi.fn(),
    mockConfirmDanger: vi.fn(),
    mockGetSetting: vi.fn(),
    mockClearSetting: vi.fn(),
    mockCapabilities: { hasNotes: true }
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
    capabilities: mockCapabilities,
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

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: () => <div data-testid="notes-list-panel" />
}))

const queryClients: QueryClient[] = []

const renderPage = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  queryClients.push(queryClient)
  return render(
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage />
    </QueryClientProvider>
  )
}

const createCalls = () =>
  mockBgRequest.mock.calls.filter(([request]) => {
    const path = String(request?.path || "")
    const method = String(request?.method || "GET").toUpperCase()
    return path === "/api/v1/notes/" && method === "POST"
  })

describe("NotesManagerPage stage 1 editor reliability follow-up", () => {
  beforeEach(() => {
    cleanup()
    vi.clearAllMocks()
    mockCapabilities.hasNotes = true
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)

    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()

      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [],
          pagination: { total_items: 0, total_pages: 1 }
        }
      }

      if (path === "/api/v1/notes/" && method === "POST") {
        return { id: 11, version: 1 }
      }

      if (path === "/api/v1/notes/11" && method === "GET") {
        return {
          id: 11,
          title: "Shortcut note",
          content: "Saved from keyboard",
          metadata: { keywords: [] },
          version: 1
        }
      }

      if (path === "/api/v1/notes/11" && method === "PUT") {
        return { id: 11, version: 2 }
      }

      return {}
    })
  })

  afterEach(async () => {
    cleanup()
    while (queryClients.length > 0) {
      const queryClient = queryClients.pop()
      if (!queryClient) continue
      await queryClient.cancelQueries()
      queryClient.clear()
    }
    vi.useRealTimers()
  })

  it.each([
    {
      reason: "the note is missing",
      failure: Object.assign(new Error("Private note path"), { status: 404 }),
      recovery: "Reload Notes and check whether this note is still available."
    },
    {
      reason: "permission is denied",
      failure: Object.assign(new Error("Private permission details"), { status: 403 }),
      recovery: "Your account does not have permission for this action."
    },
    {
      reason: "the connection is down",
      failure: new TypeError("Failed to fetch"),
      recovery: "Check the server connection and try again."
    },
    {
      reason: "the active account changes",
      failure: createServicePromptScopeChangedError("Private account details"),
      recovery: "The active server or account changed. Reopen the page and try again."
    }
  ])("explains a failed automatic note open and keeps the setting when $reason", async ({ failure, recovery }) => {
    mockGetSetting.mockImplementation(async (setting) =>
      setting === LAST_NOTE_ID_SETTING ? "pending-note" : null
    )
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()

      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [
            {
              id: "pending-note",
              title: "Pending note",
              content: "Preview",
              metadata: { keywords: [] },
              version: 1
            }
          ],
          pagination: { total_items: 1, total_pages: 1 }
        }
      }

      if (path === "/api/v1/notes/pending-note" && method === "GET") {
        throw failure
      }

      return {}
    })

    renderPage()

    await waitFor(() => {
      expect(mockMessageError).toHaveBeenCalledExactlyOnceWith(`Could not open this note. ${recovery}`)
    })
    expect(mockBgRequest.mock.calls.filter(([request]) => request.path === "/api/v1/notes/pending-note")).toHaveLength(1)
    expect(mockClearSetting).not.toHaveBeenCalled()
  })

  it("clears the saved open hint after the note loads", async () => {
    mockGetSetting.mockImplementation(async (setting) =>
      setting === LAST_NOTE_ID_SETTING ? "11" : null
    )

    renderPage()

    await waitFor(() => {
      expect(mockClearSetting).toHaveBeenCalledExactlyOnceWith(LAST_NOTE_ID_SETTING)
    })
    expect(mockBgRequest.mock.calls.filter(([request]) => request.path === "/api/v1/notes/11")).toHaveLength(1)
  })

  it("blocks study-pack launch while the selected note has unsaved edits", async () => {
    mockGetSetting.mockResolvedValue("11")
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()

      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [
            {
              id: "11",
              title: "Saved note",
              content: "Original saved content",
              metadata: { keywords: [] },
              version: 1
            }
          ],
          pagination: { total_items: 1, total_pages: 1 }
        }
      }

      if (path === "/api/v1/notes/11" && method === "GET") {
        return {
          id: 11,
          title: "Saved note",
          content: "Original saved content",
          metadata: { keywords: [] },
          version: 1
        }
      }

      return {}
    })

    renderPage()

    const contentInput = await screen.findByPlaceholderText(
      "Write your note here... (Markdown supported)"
    )
    await waitFor(() => {
      expect(screen.getByDisplayValue("Saved note")).toBeInTheDocument()
    })

    fireEvent.change(contentInput, {
      target: { value: "Unsaved update for study pack launch" }
    })

    fireEvent.click(screen.getByTestId("notes-study-menu-button"))
    const createStudyPackItem = await screen.findByRole("menuitem", { name: /Create study pack/ })
    await waitFor(() => {
      expect(createStudyPackItem).toHaveAttribute("aria-disabled", "true")
    })
    expect(createStudyPackItem).toHaveTextContent("Save and title first")

    fireEvent.click(createStudyPackItem)

    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it("explains in plain words that a title-only note needs text, without sending it (R2-WRI-11)", async () => {
    renderPage()

    fireEvent.change(screen.getByPlaceholderText("Title"), {
      target: { value: "Title only" }
    })
    fireEvent.click(screen.getByTestId("notes-save-button"))

    await waitFor(() => expect(mockMessageWarning).toHaveBeenCalledWith("Add some text to save this note."))
    expect(createCalls()).toHaveLength(0)
  })

  it("autosaves after idle delay without success toast spam", async () => {
    vi.useFakeTimers()
    renderPage()

    fireEvent.change(screen.getByPlaceholderText("Title"), {
      target: { value: "Autosave note" }
    })
    fireEvent.change(
      screen.getByPlaceholderText("Write your note here... (Markdown supported)"),
      {
        target: { value: "Autosaved content" }
      }
    )

    expect(createCalls()).toHaveLength(0)

    vi.advanceTimersByTime(4900)
    expect(createCalls()).toHaveLength(0)

    await act(async () => {
      vi.advanceTimersByTime(100)
      await Promise.resolve()
    })

    expect(createCalls()).toHaveLength(1)
    expect(mockMessageSuccess).not.toHaveBeenCalledWith("Note created")
  })
})
