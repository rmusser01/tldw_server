import type { AssistantSelection } from "@/types/assistant-selection"
import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { Playground } from "@/components/Option/Playground/Playground"
import { selectedAssistantStorage } from "@/utils/selected-assistant-storage"
import { resolveEffectiveAssistantState } from "@/hooks/chat/effective-assistant-state"
import { useChatSettingsRecord } from "@/hooks/chat/useChatSettingsRecord"
import { createFlashcardsGenerateHandoff } from "@/services/tldw/flashcards-generate-handoff"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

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
  mockClearSetting,
  mockGetAllNoteKeywordStats,
  mockSearchNoteKeywords,
  mockInitialize,
  mockGetChat,
  mockListChatMessages,
  mockGetCharacter,
  mockGetConfig,
  mockGetCurrentUser,
  mockTransferFlashcards,
  mockTransferStudyPack
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockMessageSuccess: vi.fn(),
  mockMessageError: vi.fn(),
  mockMessageWarning: vi.fn(),
  mockMessageInfo: vi.fn(),
  mockNavigate: vi.fn(),
  mockConfirmDanger: vi.fn(),
  mockGetSetting: vi.fn(),
  mockSetSetting: vi.fn(),
  mockClearSetting: vi.fn(),
  mockGetAllNoteKeywordStats: vi.fn(),
  mockSearchNoteKeywords: vi.fn(),
  mockInitialize: vi.fn(),
  mockGetChat: vi.fn(),
  mockListChatMessages: vi.fn(),
  mockGetCharacter: vi.fn(),
  mockGetConfig: vi.fn(),
  mockGetCurrentUser: vi.fn(),
  mockTransferFlashcards: vi.fn(),
  mockTransferStudyPack: vi.fn()
}))

vi.mock("@/hooks/useFlashcardsGenerateTransfer", () => ({
  useFlashcardsGenerateTransfer: () => mockTransferFlashcards,
  useStudyPackTransfer: () => mockTransferStudyPack
}))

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

vi.mock("@plasmohq/storage", () => import("../../../../../../tldw-frontend/extension/shims/plasmo-storage"))
vi.mock("@plasmohq/storage/hook", () => import("../../../../../../tldw-frontend/extension/shims/plasmo-storage-hook"))

vi.mock("react-router-dom", () => ({
  useNavigate: () => mockNavigate,
  useLocation: () => ({ pathname: "/chat", search: "", hash: "", state: null, key: "chat" })
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest, bgRequestClient: mockBgRequest, bgStream: vi.fn()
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
  getAllNoteKeywordStats: mockGetAllNoteKeywordStats,
  searchNoteKeywords: mockSearchNoteKeywords
}))

const chatAuthority = vi.hoisted(() => ({
  owner: "A", selection: { kind: "character", id: "5", name: "Robot", metadata: { selectionMode: "tracked" } } as AssistantSelection | null,
  controller: new AbortController(), setSelection: vi.fn()
}))
vi.mock("@/hooks/useSelectedAssistant", () => ({ useSelectedAssistant: () => [chatAuthority.selection, chatAuthority.setSelection] }))
vi.mock("@/services/service-prompts", () => ({
  isServicePromptScopeUnresolvedError: () => false,
  resolveServicePromptScope: async () => ({ config: { serverUrl: "http://server", authMode: "multi-user" }, userId: "A" }),
  loadServicePromptSnapshot: async () => ({
  scopeKey: "scope-A", scopeSignal: chatAuthority.controller.signal, scopeInvalidatedSignal: chatAuthority.controller.signal,
  requestScope: { config: { serverUrl: "http://server", authMode: "multi-user" }, userId: "A" }, release: vi.fn()
}) }))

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
    initialize: mockInitialize,
    getConfig: mockGetConfig,
    getChat: mockGetChat,
    listChatMessages: mockListChatMessages,
    getCharacter: mockGetCharacter,
    getProvidersStatus: async () => null
  }
}))


vi.mock("@/hooks/useMessageOption", () => ({ useMessageOption: () => {
  const state = useStoreMessageOption()
  const { settings } = useChatSettingsRecord({ historyId: state.historyId, serverChatId: state.serverChatId })
  const selection = chatAuthority.selection
  const canonicalId = state.serverChatAssistantKind === "character" ? state.serverChatCharacterId : state.serverChatAssistantId
  const canonicalAssistant = selection?.kind === state.serverChatAssistantKind && String(selection.id) === String(canonicalId) ? selection : null
  return {
    ...state, selectedAssistant: selection,
    effectiveAssistantState: resolveEffectiveAssistantState({
      tracked: {
        assistantKind: state.serverChatAssistantKind,
        assistantId: state.serverChatAssistantId,
        characterId: state.serverChatCharacterId,
        displayName: canonicalAssistant?.name,
        avatarUrl: canonicalAssistant?.avatar_url,
        systemPromptSnapshot: canonicalAssistant?.system_prompt
      },
      settings,
      draftSelection: selection
    }),
    selectedCharacter: selection?.kind === "character" ? { id: selection.id, name: selection.name } : null,
    setSelectedAssistant: chatAuthority.setSelection, setSelectedCharacter: vi.fn(), onSubmit: vi.fn(), regenerateLastMessage: vi.fn()
  }
} }))
vi.mock("@/components/Option/Playground/PlaygroundForm", () => ({ PlaygroundForm: ({ characterWorkflowActive, characterChatSendBlocker }: { characterWorkflowActive?: boolean; characterChatSendBlocker?: unknown }) => <div data-testid="loaded-chat-composer" data-character-workflow={String(characterWorkflowActive)} data-character-blocked={String(Boolean(characterChatSendBlocker))} /> }))
vi.mock("@/components/Option/Playground/PlaygroundChat", () => ({ PlaygroundChat: () => <div data-testid="loaded-chat-body">{useStoreMessageOption(state => state.messages).map(row => <p key={row.id}>{row.message}</p>)}</div> }))
vi.mock("@/components/Option/Playground/CharacterChatSessionsPanel", () => ({ CharacterChatSessionsPanel: () => null }))
vi.mock("@/components/Sidepanel/Chat/ArtifactsPanel", () => ({ ArtifactsPanel: () => null }))
vi.mock("@/hooks/useCharacterGreeting", () => ({ useCharacterGreeting: () => undefined }))
vi.mock("@/hooks/useLoadLocalConversation", () => ({ useLoadLocalConversation: () => vi.fn() }))
vi.mock("@/services/app", () => ({ webUIResumeLastChat: async () => false }))
vi.mock("@/services/chat-settings", async original => ({
  ...await original<typeof import("@/services/chat-settings")>(),
  syncChatSettingsForServerChat: async () => null
}))
vi.mock("@/services/chat-surface-scope", async original => ({ ...await original<typeof import("@/services/chat-surface-scope")>(), buildChatSurfaceScopeKeyFromConfig: () => "scope-A" }))
vi.mock("@/services/tldw-server", async original => ({ ...await original<typeof import("@/services/tldw-server")>(), fetchChatModels: async () => [] }))
vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: { getCurrentUser: mockGetCurrentUser }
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

const buildNoteListResponse = (conversationId: string) => ({
  items: [
    {
      id: "note-backlink-1",
      title: "Backlink note",
      content: "note content",
      conversation_id: conversationId,
      message_id: "msg-42",
      metadata: { keywords: [] },
      version: 1,
      last_modified: "2026-02-18T10:00:00.000Z"
    }
  ],
  pagination: { total_items: 1, total_pages: 1 }
})

const buildDetailResponse = (conversationId: string) => ({
  id: "note-backlink-1",
  title: "Backlink note",
  content: "note content",
  conversation_id: conversationId,
  message_id: "msg-42",
  metadata: { keywords: [] },
  version: 1,
  last_modified: "2026-02-18T10:00:00.000Z"
})

describe("NotesManagerPage stage 26 conversation backlink labels", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockSetSetting.mockResolvedValue(undefined)
    mockClearSetting.mockResolvedValue(undefined)
    mockGetAllNoteKeywordStats.mockResolvedValue([])
    mockSearchNoteKeywords.mockResolvedValue([])
    chatAuthority.owner = "A"
    chatAuthority.controller = new AbortController()
    chatAuthority.selection = { kind: "character", id: "5", name: "Robot", metadata: { selectionMode: "tracked" } }
    chatAuthority.setSelection.mockImplementation(async (selection, options) => { if (options?.isCurrent?.() !== false) chatAuthority.selection = selection })
    useStoreMessageOption.setState({ messages: [], history: [], historyId: null, serverChatId: "robot", serverChatCharacterId: "5", serverChatMetaLoaded: true, temporaryChat: false, streaming: false, isProcessing: false })
    usePlaygroundSessionStore.getState().saveSession({ historyId: "robot-history", serverChatId: "robot", scopeKey: "scope-A" })
    mockInitialize.mockResolvedValue(undefined)
    mockGetConfig.mockResolvedValue({
      serverUrl: "https://notes.example.test",
      authMode: "single-user",
      authSource: "cookie-session"
    })
    mockGetCurrentUser.mockResolvedValue({
      id: 1,
      username: "notes-user",
      is_active: true
    })
    mockListChatMessages.mockResolvedValue([])
    mockGetCharacter.mockResolvedValue(null)
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  const configureCommonRequests = (conversationId: string) => {
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/?")) {
        return buildNoteListResponse(conversationId)
      }
      if (path === "/api/v1/notes/note-backlink-1" && method === "GET") {
        return buildDetailResponse(conversationId)
      }
      if (path.startsWith("/api/v1/notes/note-backlink-1/neighbors")) {
        return {
          nodes: [{ id: "note-backlink-1", type: "note", label: "Backlink note" }],
          edges: []
        }
      }
      if (path === "/api/v1/admin/notes/title-settings" && method === "GET") {
        return {
          llm_enabled: false,
          default_strategy: "heuristic",
          effective_strategy: "heuristic",
          strategies: ["heuristic"]
        }
      }
      return {}
    })
  }

  it("waits for a verified principal before reading linked notes", async () => {
    configureCommonRequests("conv-verified")
    mockGetChat.mockResolvedValue({ id: "conv-verified", title: "Verified session" })
    let resolvePrincipal!: (user: {
      id: number
      username: string
      is_active: boolean
    }) => void
    // Every concurrent authority lookup stays pending until the principal is verified.
    mockGetCurrentUser.mockReturnValue(new Promise((resolve) => {
      resolvePrincipal = resolve
    }))

    renderPage()
    await waitFor(() => expect(mockGetCurrentUser).toHaveBeenCalled())
    expect(screen.queryByText("Verified session")).not.toBeInTheDocument()
    expect(mockBgRequest.mock.calls.some(([request]) =>
      request.path?.startsWith("/api/v1/notes/?")
    )).toBe(false)

    await act(async () => {
      resolvePrincipal({ id: 1, username: "notes-user", is_active: true })
    })
    expect(await screen.findByText("Verified session")).toBeInTheDocument()
  })

  it("shows conversation title labels in the list's 'From chat' link and the header", async () => {
    configureCommonRequests("conv-1234")
    mockGetChat.mockResolvedValue({
      id: "conv-1234",
      title: "Research session",
      topic_label: "Topic fallback"
    })

    renderPage()

    const listLabel = await screen.findByText("Research session")
    // NL-04: the row names the chat; its ids stay out of the list.
    expect(screen.getByTestId("notes-from-chat-note-backlink-1")).toContainElement(listLabel)

    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    await waitFor(() => {
      const labels = screen.getAllByText("Research session")
      expect(labels.length).toBeGreaterThan(1)
    })
    expect(mockGetChat).toHaveBeenCalledWith("conv-1234", expect.objectContaining({ signal: expect.any(AbortSignal) }))
  })

  it("falls back to topic label when conversation title is empty", async () => {
    configureCommonRequests("conv-topic")
    mockGetChat.mockResolvedValue({
      id: "conv-topic",
      title: "",
      topic_label: "Topic label"
    })

    renderPage()
    expect(await screen.findByText("Topic label")).toBeInTheDocument()
  })

  // XP-14: the raw id stays in the tooltip, never in the row.
  it("shows 'Linked chat', not the raw conversation ID, when metadata lookup fails", async () => {
    configureCommonRequests("conv-unavailable")
    mockGetChat.mockRejectedValue(new Error("missing chat"))

    renderPage()
    expect(await screen.findByText("From chat")).toBeInTheDocument()
    expect(screen.queryByText("conv-unavailable")).not.toBeInTheDocument()
    await waitFor(() => {
      expect(mockGetChat).toHaveBeenCalledWith("conv-unavailable", expect.objectContaining({ signal: expect.any(AbortSignal) }))
    })
  })

  it("retries transient conversation label lookups and hydrates once they recover", async () => {
    configureCommonRequests("conv-retry")
    mockGetChat
      .mockRejectedValueOnce(new Error("temporary upstream failure"))
      .mockResolvedValueOnce({
        id: "conv-retry",
        title: "Recovered session",
        topic_label: ""
      })

    renderPage()

    expect(await screen.findByText("From chat")).toBeInTheDocument()
    expect(mockGetChat).toHaveBeenCalledTimes(1)

    await waitFor(
      () => {
        expect(screen.getByText("Recovered session")).toBeInTheDocument()
      },
      { timeout: 3000 }
    )
    expect(mockGetChat).toHaveBeenCalledTimes(2)
  }, 7000)

  it("does not re-request a missing conversation label after the backlink is selected", async () => {
    configureCommonRequests("conv-unavailable")
    mockGetChat.mockRejectedValue(new Error("Chat session conv-unavailable not found"))

    renderPage()
    expect(await screen.findByText("From chat")).toBeInTheDocument()

    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    await waitFor(() => {
      expect(mockGetChat).toHaveBeenCalledTimes(1)
    })

    expect(mockGetChat).toHaveBeenCalledTimes(1)
  })

  // NL-04: visible rows resolve their chat titles, UUID ids included.
  it("resolves UUID conversation titles for the visible rows without opening the note", async () => {
    const uuidConversationId = "acd86f3a-492e-4a8b-90fb-ff282b9721fb"
    configureCommonRequests(uuidConversationId)
    mockGetChat.mockResolvedValue({ id: uuidConversationId, title: "Saved research chat" })

    renderPage()
    const label = await screen.findByText("Saved research chat")
    expect(screen.getByTestId("notes-from-chat-note-backlink-1")).toContainElement(label)
    expect(mockGetChat).toHaveBeenCalledWith(uuidConversationId, expect.objectContaining({ signal: expect.any(AbortSignal) }))
    expect(screen.queryByText(uuidConversationId)).not.toBeInTheDocument()
  })

  it("opens the linked chat from a row's 'From chat' link without opening the note", async () => {
    configureCommonRequests("conv-row")
    mockGetChat.mockResolvedValue({
      id: "conv-row",
      title: "Row chat",
      state: "in-progress",
      source: "chat",
      external_ref: null
    })
    mockListChatMessages.mockResolvedValue([
      { id: "msg-1", role: "user", content: "hello", created_at: "2026-02-18T10:01:00.000Z", version: 1 }
    ])

    renderPage()
    fireEvent.click(await screen.findByTestId("notes-from-chat-note-backlink-1"))

    await waitFor(() => {
      expect(mockNavigate).toHaveBeenCalledWith("/chat?chat=conv-row")
    })
    expect(mockBgRequest.mock.calls.some(([request]) => request?.path === "/api/v1/notes/note-backlink-1")).toBe(false)
  })

  it("keeps Notes open and explains a denied linked chat request", async () => {
    configureCommonRequests("conv-denied")
    mockGetChat.mockResolvedValue({ id: "conv-denied", title: "Linked chat" })
    mockListChatMessages.mockRejectedValueOnce(Object.assign(new Error("chat_access_denied GET /api/v1/chat/conv-denied"), {
      status: 403
    }))

    renderPage()
    fireEvent.click(await screen.findByTestId("notes-from-chat-note-backlink-1"))

    await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith(
      "Could not open the linked chat. Your account does not have permission for this action."
    ))
    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it("explains a refused Flashcards transfer and keeps the source note open", async () => {
    configureCommonRequests("conv-transfer")
    mockTransferFlashcards.mockRejectedValueOnce(Object.assign(new Error("access_denied at https://notes.example/internal"), {
      status: 403, code: "flashcards_handoff_unavailable"
    }))

    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-study-menu-button"))
    fireEvent.click(await screen.findByText(/^generate flashcards$/i))

    await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith(
      "Could not open Flashcards. Your account does not have permission for this action."
    ))
    expect(screen.getByDisplayValue("note content")).toBeInTheDocument()
    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it("reports a scope change while opening a study pack", async () => {
    configureCommonRequests("conv-transfer")
    mockTransferStudyPack.mockRejectedValueOnce(createServicePromptScopeChangedError("request_config_scope_changed"))

    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-study-menu-button"))
    const studyPack = await screen.findByRole("menuitem", { name: /create study pack/i })
    await waitFor(() => expect(studyPack).not.toHaveAttribute("aria-disabled", "true"))
    fireEvent.click(studyPack)

    await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith(
      "Could not open the study pack. The active server or account changed. Reopen the page and try again."
    ))
    expect(mockNavigate).not.toHaveBeenCalled()
  })

  it("keeps the browser-specific guidance for a local handoff failure", async () => {
    const locks = Object.getOwnPropertyDescriptor(navigator, "locks")
    Object.defineProperty(navigator, "locks", { value: undefined, configurable: true })
    configureCommonRequests("conv-transfer")
    mockTransferFlashcards.mockImplementationOnce(() => createFlashcardsGenerateHandoff({ text: "note content" }, "fixture-authority"))

    try {
      renderPage()
      fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
      fireEvent.click(await screen.findByTestId("notes-study-menu-button"))
      fireEvent.click(await screen.findByText(/^generate flashcards$/i))

      await waitFor(() => expect(mockMessageError).toHaveBeenCalledWith(
        "This browser cannot securely transfer source text. Keep the source open and use a browser with Web Locks support."
      ))
    } finally {
      if (locks) Object.defineProperty(navigator, "locks", locks)
      else Reflect.deleteProperty(navigator, "locks")
    }
  })

  it("opens linked conversations in the same tab by default", async () => {
    configureCommonRequests("conv-same-tab")
    mockGetChat.mockResolvedValue({
      id: "conv-same-tab",
      title: "Research session",
      topic_label: "Topic fallback",
      state: "in-progress",
      source: "chat",
      external_ref: null
    })
    mockListChatMessages.mockResolvedValue([
      {
        id: "msg-1",
        role: "user",
        content: "hello",
        created_at: "2026-02-18T10:01:00.000Z",
        version: 1
      }
    ])

    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null)
    renderPage()

    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    // "Open linked conversation" is now inside the overflow menu
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText(/open linked conversation/i))

    await waitFor(() => {
      expect(mockNavigate).toHaveBeenCalledWith("/chat?chat=conv-same-tab")
    })
    expect(openSpy).not.toHaveBeenCalled()
    openSpy.mockRestore()
  })
  it("restores Cedar identity and canonical saved-message IDs before navigation, replacing the Robot restore target", async () => {
    configureCommonRequests("cedar")
    mockGetChat.mockResolvedValue({ id: "cedar", title: "Cedar chat", character_id: 4, source: "webui-character-chat", version: 3 })
    mockListChatMessages.mockResolvedValue([{ id: "q", role: "user", content: "When?", created_at: "2026-02-18T10:00:00Z", version: 1 }, { id: "a", role: "assistant", content: "08:30", created_at: "2026-02-18T10:01:00Z", version: 1 }])
    const atNavigation: { chat: string | null; selection: AssistantSelection | null }[] = []
    mockNavigate.mockImplementation(() => atNavigation.push({ chat: useStoreMessageOption.getState().serverChatId, selection: chatAuthority.selection }))
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText(/open linked conversation/i))
    await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/chat?chat=cedar"))
    expect(atNavigation[0]).toMatchObject({ chat: "cedar", selection: { kind: "character", id: "4", metadata: { selectionMode: "tracked" } } })
    // H1 publishes identity/messages first; metadata admission remains pending at navigation.
    expect(useStoreMessageOption.getState()).toMatchObject({ serverChatId: "cedar", serverChatCharacterId: 4, serverChatVersion: 3, serverChatMetaLoaded: false, temporaryChat: false })
    expect(useStoreMessageOption.getState().messages).toMatchObject([{ serverMessageId: "q" }, { serverMessageId: "a", message: "08:30" }])
    expect(usePlaygroundSessionStore.getState()).toMatchObject({ serverChatId: "cedar", historyId: null, trackedCharacterId: "4", scopeKey: "scope-A" })
  })

  it("opens a linked branched chat on its newest path, without its older alternative reply (CM-N2)", async () => {
    configureCommonRequests("branched")
    mockGetChat.mockResolvedValue({ id: "branched", title: "Branched chat", version: 1 })
    mockListChatMessages.mockResolvedValue([
      { id: "q", role: "user", content: "When?", created_at: "2026-02-18T10:00:00Z", version: 1, parent_message_id: null },
      { id: "a-old", role: "assistant", content: "Noon", created_at: "2026-02-18T10:01:00Z", version: 1, parent_message_id: "q" },
      { id: "a-new", role: "assistant", content: "08:30", created_at: "2026-02-18T10:02:00Z", version: 1, parent_message_id: "q" }
    ])
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText(/open linked conversation/i))
    await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/chat?chat=branched"))
    expect(useStoreMessageOption.getState().messages.map((row) => row.serverMessageId)).toEqual(["q", "a-new"])
    expect(useStoreMessageOption.getState().history.map((row) => row.content)).toEqual(["When?", "08:30"])
  })

  it("keeps the linked Cedar reply through the real Playground mismatch and persisted-session initialization effects", async () => {
    configureCommonRequests("cedar")
    mockGetChat.mockResolvedValue({ id: "cedar", title: "Cedar chat", character_id: 4, source: "webui-character-chat", version: 3 })
    mockListChatMessages.mockResolvedValue([{ id: "q", role: "user", content: "When?", created_at: "2026-02-18T10:00:00Z", version: 1 }, { id: "a", role: "assistant", content: "Cedar opens at 08:30.", created_at: "2026-02-18T10:01:00Z", version: 1 }])
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
    const Route = () => {
      const [chat, setChat] = React.useState(false)
      mockNavigate.mockImplementation(() => setChat(true))
      return chat ? <Playground /> : <NotesManagerPage />
    }
    render(<QueryClientProvider client={queryClient}><Route /></QueryClientProvider>)
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText(/open linked conversation/i))
    expect(await screen.findByText("Cedar opens at 08:30.")).toBeInTheDocument()
    await waitFor(() => expect(screen.getByTestId("loaded-chat-composer")).toBeInTheDocument())
    expect(useStoreMessageOption.getState()).toMatchObject({ serverChatId: "cedar", serverChatCharacterId: 4 })
    expect(usePlaygroundSessionStore.getState()).toMatchObject({ serverChatId: "cedar", trackedCharacterId: "4" })
  })


  it("opens an ordinary Note source in ordinary workflow after a persisted Character session", async () => {
    localStorage.clear()
    await selectedAssistantStorage.set("playgroundChatWorkflowMode", "character")
    configureCommonRequests("ordinary")
    mockGetChat.mockResolvedValue({ id: "ordinary", title: "Ordinary chat", source: "webui-chat", version: 1 })
    mockListChatMessages.mockResolvedValue([{ id: "saved-user", role: "user", content: "When?", version: 1 }, { id: "saved-answer", role: "assistant", content: "An ordinary saved answer", version: 1 }])
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    const Route = () => {
      const [chat, setChat] = React.useState(false)
      mockNavigate.mockImplementation(() => setChat(true))
      return chat ? <Playground /> : <NotesManagerPage />
    }
    const view = render(<QueryClientProvider client={queryClient}><Route /></QueryClientProvider>)
    try {
      fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
      fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
      fireEvent.click(await screen.findByText(/open linked conversation/i))
      expect(await screen.findByText("An ordinary saved answer")).toBeInTheDocument()
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 30)) })
      await waitFor(() => expect(screen.getByTestId("loaded-chat-composer")).toHaveAttribute("data-character-workflow", "false"))
      expect(screen.getByTestId("loaded-chat-composer")).toHaveAttribute("data-character-blocked", "false")
      expect(screen.queryByText("Choose a character to start character chat")).not.toBeInTheDocument()
      expect(useStoreMessageOption.getState()).toMatchObject({ serverChatId: "ordinary", serverChatMetaLoaded: true, serverChatCharacterId: null })
      expect(await selectedAssistantStorage.get("playgroundChatWorkflowMode")).toBe("character")
    } finally { view.unmount(); localStorage.clear() }
  })

  it.each(["stream", "new-draft", "image-draft", "note-edit", "account", "restore", "selection"])("does not replace current work when %s changes during a linked read", async change => {
    configureCommonRequests("cedar")
    const chat = { id: "cedar", title: "Cedar chat", character_id: 4, source: "webui-character-chat" }
    let release!: (rows: unknown[]) => void
    mockGetChat.mockResolvedValue(chat)
    mockListChatMessages.mockReturnValue(new Promise(resolve => { release = resolve }))
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText(/open linked conversation/i))
    await waitFor(() => expect(mockListChatMessages).toHaveBeenCalled())
    act(() => {
      if (change === "stream") useStoreMessageOption.setState({ streaming: true })
      if (change === "new-draft") useStoreMessageOption.setState({ messages: [{ id: "draft", role: "user", isBot: false, name: "You", message: "Keep this thought" , sources: [] }] })
      if (change === "image-draft") useStoreMessageOption.setState({ messages: [{ id: "draft", role: "assistant", isBot: true, name: "Assistant", message: "", images: ["data:image/png;base64,YQ=="] , sources: [] }] })
      if (change === "account") chatAuthority.controller.abort()
      if (change === "restore") usePlaygroundSessionStore.getState().cancelPendingRestore()
      if (change === "selection") usePlaygroundSessionStore.getState().markSourceSelectionIntent()
    })
    if (change === "note-edit") fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), { target: { value: "New note edits" } })
    await act(async () => { release([{ id: "a", role: "assistant", content: "Late Cedar", version: 1 }]); await Promise.resolve(); await Promise.resolve() })
    expect(mockNavigate).not.toHaveBeenCalled()
    expect(useStoreMessageOption.getState().serverChatId).toBe("robot")
    expect(chatAuthority.selection.id).toBe("5")
  })

  it.each(["display-error", "user-error-text", "assistant-draft", "malformed-error", "user-image-only", "assistant-image-only", "error-image"])("opens past only a retained assistant display error (%s)", async kind => {
    configureCommonRequests("normal-saved")
    mockGetChat.mockResolvedValue({ id: "normal-saved", title: "Recovered chat", source: "webui-chat" })
    mockListChatMessages.mockResolvedValue([{ id: "server-user", role: "user", content: "Question" }, { id: "server-answer", role: "assistant", content: "Answer" }])
    const error = '__tldw_error__:{"summary":"Provider failed","hint":"Try again","detail":"Stream completion failed"}'
    useStoreMessageOption.setState({ historyId: "local-normal", serverChatId: "normal-saved", messages: [
      { id: "local-user", serverMessageId: "server-user", isBot: false, name: "You", message: "Question" , sources: [] },
      { id: "local-error", isBot: !kind.startsWith("user-"), role: kind.startsWith("user-") ? "user" : "assistant", name: "Assistant", images: kind.includes("image") ? ["data:image/png;base64,YQ=="] : undefined, message: kind.endsWith("image-only") ? "" : kind === "assistant-draft" ? "Unfinished reply" : kind === "malformed-error" ? "__tldw_error__:{broken" : error , sources: [] },
      { id: "local-answer", serverMessageId: "server-answer", isBot: true, name: "Assistant", message: "Answer" , sources: [] }
    ], streaming: false, isProcessing: false })
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText(/open linked conversation/i))
    if (kind === "display-error") {
      await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/chat?chat=normal-saved"))
      expect(useStoreMessageOption.getState().messages).toMatchObject([{ serverMessageId: "server-user" }, { serverMessageId: "server-answer" }])
    } else {
      expect(mockNavigate).not.toHaveBeenCalled()
      expect(mockListChatMessages).not.toHaveBeenCalled()
      expect(mockMessageWarning).toHaveBeenCalled()
    }
  })

  it("does not cancel an owned linked read when only an assistant display error is restored", async () => {
    configureCommonRequests("normal-saved")
    mockGetChat.mockResolvedValue({ id: "normal-saved", title: "Recovered chat", source: "webui-chat" })
    let release!: (rows: unknown[]) => void
    mockListChatMessages.mockReturnValue(new Promise(resolve => { release = resolve }))
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText(/open linked conversation/i))
    await waitFor(() => expect(mockListChatMessages).toHaveBeenCalled())
    act(() => useStoreMessageOption.setState({ messages: [{ id: "restored-error", role: "assistant", isBot: true, name: "Assistant", message: '__tldw_error__:{"summary":"Provider failed","hint":"Try again"}' , sources: [] }] }))
    await act(async () => { release([{ id: "saved-answer", role: "assistant", content: "Recovered answer" }]); await Promise.resolve(); await Promise.resolve() })
    await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/chat?chat=normal-saved"))
    expect(useStoreMessageOption.getState().messages).toMatchObject([{ serverMessageId: "saved-answer", message: "Recovered answer" }])
  })

  it.each([false, true])("opens a normally acknowledged saved Chat while retaining the unsent-draft guard (draft=%s)", async (withDraft) => {
    configureCommonRequests("normal-saved")
    mockGetChat.mockResolvedValue({ id: "normal-saved", title: "Normal saved chat", character_id: null, assistant_kind: null, assistant_id: null, source: "webui-chat", version: 1 })
    mockListChatMessages.mockResolvedValue([
      { id: "server-user", sender: "user", content: "Question" },
      { id: "server-answer", sender: "assistant", content: "Answer" }
    ])
    chatAuthority.selection = null
    useStoreMessageOption.setState({ historyId: "local-normal", serverChatId: "normal-saved", serverChatCharacterId: null, serverChatMetaLoaded: true, messages: [
      { id: "local-user", serverMessageId: "server-user", isBot: false, name: "You", message: "Question" , sources: [] },
      { id: "local-answer", serverMessageId: "server-answer", isBot: true, name: "Assistant", message: "Answer" , sources: [] },
      ...(withDraft ? [{ id: "unsent", isBot: false, name: "You", message: "Question" , sources: [] }] : [])
    ], history: [], streaming: false, isProcessing: false })
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
    fireEvent.click(await screen.findByText(/open linked conversation/i))
    if (withDraft) {
      expect(mockMessageWarning).toHaveBeenCalledWith("Finish or save the current chat before opening the linked conversation.")
      expect(mockNavigate).not.toHaveBeenCalled()
      expect(mockListChatMessages).not.toHaveBeenCalled()
    } else {
      await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/chat?chat=normal-saved"))
      expect(useStoreMessageOption.getState().serverChatId).toBe("normal-saved")
      expect(chatAuthority.selection).toBeNull()
    }
  })

  it.each(["history", "greeting"])("keeps the Temporary %s source and identity before linked-chat publication on Cancel", async kind => {
    configureCommonRequests("cedar")
    mockGetChat.mockResolvedValue({ id: "cedar", title: "Cedar chat", character_id: 4, version: 3 })
    mockListChatMessages.mockResolvedValue([{ id: "saved-a", role: "assistant", content: "Destination answer", version: 1 }])
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    act(() => useStoreMessageOption.setState({ temporaryChat: true, serverChatId: null, historyId: "temp",
      messages: kind === "greeting" ? [{ id: "greeting", role: "assistant", isBot: true, name: "Guide", message: "Keep this opening", messageType: "character:greeting", sources: [] }] : [],
      history: [{ role: "assistant", content: "Keep this opening" }] }))
    const source = useStoreMessageOption.getState()
    const session = usePlaygroundSessionStore.getState()
    const selection = chatAuthority.selection
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false)
    try {
      fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
      fireEvent.click(await screen.findByText(/open linked conversation/i))
      await waitFor(() => expect(confirm).toHaveBeenCalledOnce())
      expect(useStoreMessageOption.getState()).toBe(source)
      expect(usePlaygroundSessionStore.getState()).toBe(session)
      expect(chatAuthority.selection).toBe(selection)
      expect(mockNavigate).not.toHaveBeenCalled()
    } finally { confirm.mockRestore() }
  })

  it("publishes an accepted Temporary linked replacement after exactly one Settings and discard admission", async () => {
    configureCommonRequests("cedar")
    mockGetChat.mockResolvedValue({ id: "cedar", title: "Cedar chat", character_id: 4, source: "webui-character-chat", version: 3 })
    mockListChatMessages.mockResolvedValue([{ id: "saved-a", role: "assistant", content: "Destination answer", version: 1 }])
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    act(() => useStoreMessageOption.setState({ temporaryChat: true, serverChatId: null, historyId: "temp", messages: [], history: [{ role: "assistant", content: "Keep this opening" }] }))
    const settings = vi.fn()
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true)
    window.addEventListener("tldw:settings-navigation-request", settings)
    try {
      fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
      fireEvent.click(await screen.findByText(/open linked conversation/i))
      await waitFor(() => expect(mockNavigate).toHaveBeenCalledWith("/chat?chat=cedar"))
      expect(settings).toHaveBeenCalledOnce()
      expect(confirm).toHaveBeenCalledOnce()
      expect(useStoreMessageOption.getState()).toMatchObject({ temporaryChat: false, serverChatId: "cedar", messages: [{ serverMessageId: "saved-a", message: "Destination answer" }] })
      expect(usePlaygroundSessionStore.getState()).toMatchObject({ serverChatId: "cedar", trackedCharacterId: "4" })
      expect(usePlaygroundSessionStore.getState().serverChatSelectionIntent?.isCurrent?.()).toBe(true)
    } finally {
      window.removeEventListener("tldw:settings-navigation-request", settings)
      confirm.mockRestore()
    }
  })

  it("declines linked-chat Settings navigation before identity, session, and conversation publication", async () => {
    configureCommonRequests("cedar")
    renderPage()
    fireEvent.click(await screen.findByTestId("notes-open-button-note-backlink-1"))
    const source = useStoreMessageOption.getState()
    const session = usePlaygroundSessionStore.getState()
    const selection = chatAuthority.selection
    const settings = (event: Event) => event.preventDefault()
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true)
    window.addEventListener("tldw:settings-navigation-request", settings)
    try {
      fireEvent.click(await screen.findByTestId("notes-overflow-menu-button"))
      fireEvent.click(await screen.findByText(/open linked conversation/i))
      expect(useStoreMessageOption.getState()).toBe(source)
      expect(usePlaygroundSessionStore.getState()).toBe(session)
      expect(chatAuthority.selection).toBe(selection)
      expect(mockNavigate).not.toHaveBeenCalled()
      expect(confirm).not.toHaveBeenCalled()
    } finally {
      window.removeEventListener("tldw:settings-navigation-request", settings)
      confirm.mockRestore()
    }
  })

})
