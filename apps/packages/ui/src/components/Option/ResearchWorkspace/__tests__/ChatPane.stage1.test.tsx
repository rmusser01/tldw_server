import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { useStore } from "zustand"
import { createStore } from "zustand/vanilla"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { AnnounceContext } from "@/hooks/useAnnounce"
import { Modal } from "antd"
import { MemoryRouter } from "react-router-dom"
import { getDesignSystemState } from "@/design-system"
import { ConnectionPhase } from "@/types/connection"
import { CHAT_PATH, LOREBOOK_DEBUG_FOCUS } from "@/routes/route-paths"
import { buildWorkspaceChatSessionKey } from "@/store/workspace-chat-session-key"
import { ChatPane } from "../ChatPane"
import { fetchChatModels } from "@/services/tldw-server"
import { buildUnknownResearchWorkspaceCapabilities } from "../research-workspace-capabilities"

const announce = vi.fn()
const { createShare, verifyClaims } = vi.hoisted(() => ({ createShare: vi.fn(), verifyClaims: vi.fn() }))
const mockCheckConnectionOnce = vi.fn()
const mockSaveWorkspaceChatSession = vi.fn()
const mockGetWorkspaceChatSession = vi.fn()
const mockFocusSourceById = vi.fn()
const mockFocusSourceByMediaId = vi.fn()
const mockClearChatFocusTarget = vi.fn()
const mockCaptureToCurrentNote = vi.fn()
const mockSetMessages = vi.fn()
const mockSetHistory = vi.fn()
const mockSetHistoryId = vi.fn()
const mockSetServerChatId = vi.fn()
const mockSetStreaming = vi.fn()
const mockSetIsProcessing = vi.fn()
const mockStopStreamingRequest = vi.fn()
const mockListChatCommands = vi.fn()
const mockOnSubmit = vi.fn()
const mockSetRagMediaIds = vi.fn()
const mockSetChatMode = vi.fn()
const mockSetFileRetrievalEnabled = vi.fn()
const mockSetSelectedModel = vi.fn()
const mockRegenerateLastMessage = vi.fn()
const mockDeleteMessage = vi.fn()
const mockEditMessage = vi.fn()
const mockUseMessageOption = vi.fn()
const { mockScheduleWorkspaceUndoAction, mockUndoWorkspaceAction } = vi.hoisted(
  () => ({
    mockScheduleWorkspaceUndoAction: vi.fn(),
    mockUndoWorkspaceAction: vi.fn()
  })
)
const registryLabels = vi.hoisted(() => ({
  ready: "Registry Ready",
  degraded: "Registry Degraded"
}))

vi.mock("@/design-system", async (importActual) => {
  const actual = await importActual<typeof import("@/design-system")>()

  return {
    ...actual,
    getDesignSystemState: vi.fn(
      (key: Parameters<typeof actual.getDesignSystemState>[0]) => {
        const state = actual.getDesignSystemState(key)

        return {
          ...state,
          label:
            key === "ready"
              ? registryLabels.ready
              : key === "degraded"
                ? registryLabels.degraded
                : state.label
        }
      }
    )
  }
})

const connectionStoreState = {
  state: {
    phase: ConnectionPhase.CONNECTED,
    isChecking: false,
    lastError: null,
    isConnected: true,
    errorKind: "none" as "none" | "partial",
    knowledgeStatus: "ready" as const
  },
  checkOnce: mockCheckConnectionOnce
}

const workspaceSessions = new Map<
  string,
  {
    messages: Array<{ isBot: boolean; name: string; message: string; sources: any[] }>
    history: Array<{ role: "user" | "assistant" | "system"; content: string }>
    historyId: string | null
    serverChatId: string | null
  }
>()

const workspaceStoreState = {
  currentNote: { title: "", content: "", keywords: [], isDirty: false },
  sources: [] as Array<{
    id: string
    mediaId: number
    title: string
    type: string
    status?: "processing" | "ready" | "error"
    statusMessage?: string
    readiness?: {
      metadata_ready: boolean
      text_extracted: boolean
      fts_ready: boolean
      vector_ready: boolean
      citation_ready: boolean
      summary_ready: boolean
      tool_accessible: boolean
    }
    statusDetails?: {
      lifecycleState?: string
      statusReason?: string
    }
  }>,
  sourceFolders: [] as Array<{ id: string; parentFolderId: string | null }>,
  sourceFolderMemberships: [] as Array<{ sourceId: string; folderId: string }>,
  selectedSourceFolderIds: [] as string[],
  selectedSourceIds: [] as string[],
  getSelectedSources: () => [] as Array<{ id: string; title: string }>,
  getSelectedMediaIds: () => [] as number[],
  getEffectiveSelectedMediaIds: () => [] as number[],
  setSelectedSourceIds: vi.fn(),
  focusSourceById: mockFocusSourceById,
  focusSourceByMediaId: mockFocusSourceByMediaId,
  chatFocusTarget: null as { messageId: string; token: number } | null,
  clearChatFocusTarget: mockClearChatFocusTarget,
  captureToCurrentNote: mockCaptureToCurrentNote,
  workspaceId: "workspace-a",
  workspaceChatReferenceId: "workspace-a",
  saveWorkspaceChatSession: mockSaveWorkspaceChatSession,
  getWorkspaceChatSession: mockGetWorkspaceChatSession
}

const messageOptionState = {
  selectedModel: undefined as string | null | undefined,
  setSelectedModel: mockSetSelectedModel,
  selectedModelIsLoading: false,
  messages: [] as Array<{
    id: string
    isBot: boolean
    name: string
    role?: "user" | "assistant" | "system"
    message: string
    sources: any[]
  }>,
  setMessages: mockSetMessages,
  history: [] as Array<{ role: "user" | "assistant" | "system"; content: string }>,
  setHistory: mockSetHistory,
  streaming: false,
  setStreaming: mockSetStreaming,
  isProcessing: false,
  setIsProcessing: mockSetIsProcessing,
  onSubmit: mockOnSubmit,
  stopStreamingRequest: mockStopStreamingRequest,
  regenerateLastMessage: mockRegenerateLastMessage,
  deleteMessage: mockDeleteMessage,
  editMessage: mockEditMessage,
  historyId: null as string | null,
  setHistoryId: mockSetHistoryId,
  serverChatId: null as string | null,
  setServerChatId: mockSetServerChatId
}
const legacyMessageStore = createStore(() => ({ ...messageOptionState }))
let reactiveLegacySession = false
let ownerRevision = 0

// Persistence cases need real setter-driven renders, not inert spies.
function enableReactiveLegacySession() {
  reactiveLegacySession = true
  legacyMessageStore.setState({ ...messageOptionState }, true)
  mockSetMessages.mockImplementation((messages: typeof messageOptionState.messages) => legacyMessageStore.setState({ messages }))
  mockSetHistory.mockImplementation((history: typeof messageOptionState.history) => legacyMessageStore.setState({ history }))
  mockSetHistoryId.mockImplementation((historyId: string | null) => legacyMessageStore.setState({ historyId }))
  mockSetServerChatId.mockImplementation((serverChatId: string | null) => legacyMessageStore.setState({ serverChatId }))
  mockSetStreaming.mockImplementation((streaming: boolean) => legacyMessageStore.setState({ streaming }))
  mockSetIsProcessing.mockImplementation((isProcessing: boolean) => legacyMessageStore.setState({ isProcessing }))
  mockSaveWorkspaceChatSession.mockImplementation((key: string, session: NonNullable<ReturnType<typeof workspaceSessions.get>>) => {
    workspaceSessions.set(key, structuredClone(session))
  })
  const { messages, history, historyId, serverChatId } = legacyMessageStore.getState()
  const key = buildWorkspaceChatSessionKey(workspaceStoreState.workspaceId, workspaceStoreState.workspaceChatReferenceId)
  workspaceSessions.set(key, structuredClone({ messages, history, historyId, serverChatId }))
}

const messageOptionStoreState = {
  selectedModel: "ollama:gemma3:1b" as string | null
}

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => false
}))

vi.mock("@/hooks/useSmartScroll", () => ({
  useSmartScroll: () => ({
    containerRef: { current: null },
    isAutoScrollToBottom: true,
    autoScrollToBottom: vi.fn()
  })
}))

vi.mock("@/store/connection", () => ({
  useConnectionStore: (
    selector: (state: typeof connectionStoreState) => unknown
  ) => selector(connectionStoreState)
}))

vi.mock("@/store/workspace", () => ({
  useWorkspaceStore: (
    selector: (state: typeof workspaceStoreState) => unknown
  ) => selector(workspaceStoreState)
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (
    selector: (state: {
      setRagMediaIds: (ids: number[] | null) => void
      setChatMode: (mode: string) => void
      setFileRetrievalEnabled: (enabled: boolean) => void
      ragTopK: number
      setRagTopK: (value: number | null) => void
      ragAdvancedOptions: Record<string, unknown>
      setRagAdvancedOptions: (opts: Record<string, unknown>) => void
      selectedModel: string | null
      setSelectedModel: (model: string | null) => void
    }) => unknown
  ) =>
    selector({
      setRagMediaIds: mockSetRagMediaIds,
      setChatMode: mockSetChatMode,
      setFileRetrievalEnabled: mockSetFileRetrievalEnabled,
      ragTopK: 8,
      setRagTopK: vi.fn(),
      ragAdvancedOptions: {},
      setRagAdvancedOptions: vi.fn(),
      selectedModel: messageOptionStoreState.selectedModel,
      setSelectedModel: mockSetSelectedModel
    })
}))

vi.mock("@/store/model", () => ({
  useStoreChatModelSettings: (
    selector: (state: { apiProvider?: string }) => unknown
  ) => selector({ apiProvider: undefined })
}))

// Component-only owner seam; connected Scene suites exercise authenticated account ownership.
vi.mock("../ChatPane/useResearchActorScene", async () => {
  const React = await vi.importActual<typeof import("react")>("react")
  return {
    useResearchActorScene: (workspaceId: string, referenceId: string) => ({
      capturePrivateScene: React.useCallback(() => null, []),
      captureChatReferenceOwner: React.useCallback(() => {
        const captured = ownerRevision
        return {
          scopeKey: "component-owner",
          isCurrent: () => captured === ownerRevision &&
            workspaceStoreState.workspaceId === workspaceId &&
            workspaceStoreState.workspaceChatReferenceId === referenceId
        }
      }, [workspaceId, referenceId])
    })
  }
})

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: (...args: unknown[]) => {
    const chat = useStore(legacyMessageStore)
    mockUseMessageOption(...args)
    const state = reactiveLegacySession ? chat : messageOptionState
    return {
      ...state,
      selectedModel: state.selectedModel === undefined ? messageOptionStoreState.selectedModel : state.selectedModel
    }
  }
}))

vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: ({
    message,
    role,
    onDeleteMessage,
    currentMessageIndex
  }: {
    message: string
    role?: "user" | "assistant" | "system"
    onDeleteMessage?: () => Promise<void> | void
    currentMessageIndex?: number
  }) => (
    <div data-testid="playground-message" data-message-role={role}>
      <span>{message}</span>
      {onDeleteMessage && (
        <button
          type="button"
          aria-label={`delete-message-${currentMessageIndex ?? -1}`}
          onClick={() => void onDeleteMessage()}
        >
          Delete
        </button>
      )}
    </div>
  )
}))

vi.mock("@/components/Common/FeatureEmptyState", () => ({
  default: ({ title }: { title: string }) => <div>{title}</div>
}))

vi.mock("../undo-manager", () => ({
  WORKSPACE_UNDO_WINDOW_MS: 10000,
  scheduleWorkspaceUndoAction: mockScheduleWorkspaceUndoAction,
  undoWorkspaceAction: mockUndoWorkspaceAction
}))

vi.mock("../source-location-copy", () => ({
  getWorkspaceChatNoSourcesHint: () =>
    "Select sources from the Sources pane, then ask questions.",
  getWorkspaceChatSourcesExplainer: () =>
    "Selected sources keep answers grounded in this workspace."
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    createConversationShareLink: createShare,
    ragSearch: verifyClaims,
    listChatCommands: () => mockListChatCommands(),
    getChatLorebookDiagnostics: vi.fn(async () => ({
      chat_id: "chat",
      total_turns_with_diagnostics: 0,
      turns: [],
      page: 1,
      size: 8
    }))
  }
}))

vi.mock("@/services/tldw-server", () => ({
  fetchChatModels: vi.fn(async () => [
    {
      api_provider: "ollama",
      id: "ollama:gemma3:1b",
      label: "gemma3:1b",
      value: "ollama:gemma3:1b"
    }
  ])
}))

function renderChatPane(props: Record<string, unknown> = {}) {
  return render(
    <MemoryRouter>
      <ChatPane {...props} />
    </MemoryRouter>,
    { wrapper: ({ children }) => <AnnounceContext.Provider value={announce}>{children}</AnnounceContext.Provider> }
  )
}

describe("ChatPane Stage 1 reliability and controls", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockListChatCommands.mockResolvedValue([])
    reactiveLegacySession = false
    ownerRevision = 0
    mockSetMessages.mockReset()
    mockSetHistory.mockReset()
    mockSetHistoryId.mockReset()
    mockSetServerChatId.mockReset()
    mockSetStreaming.mockReset()
    mockSetIsProcessing.mockReset()
    mockSaveWorkspaceChatSession.mockReset()
    mockDeleteMessage.mockReset()
    workspaceSessions.clear()
    mockUndoWorkspaceAction.mockReturnValue(true)
    mockScheduleWorkspaceUndoAction.mockImplementation(
      ({
        apply
      }: {
        apply: () => void
        undo: () => void
      }) => {
        apply()
        return { id: "undo-1", expiresAt: Date.now() + 10000 }
      }
    )

    connectionStoreState.state.phase = ConnectionPhase.CONNECTED
    connectionStoreState.state.isChecking = false
    connectionStoreState.state.lastError = null
    connectionStoreState.state.isConnected = true
    connectionStoreState.state.errorKind = "none"
    connectionStoreState.state.knowledgeStatus = "ready"

    workspaceStoreState.workspaceId = "workspace-a"
    workspaceStoreState.workspaceChatReferenceId = "workspace-a"
    workspaceStoreState.sources = []
    workspaceStoreState.sourceFolders = []
    workspaceStoreState.sourceFolderMemberships = []
    workspaceStoreState.selectedSourceFolderIds = []
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.getSelectedSources = () => []
    workspaceStoreState.getSelectedMediaIds = () => []
    workspaceStoreState.getEffectiveSelectedMediaIds = () => []
    mockFocusSourceById.mockReset()
    mockFocusSourceByMediaId.mockReset()
    workspaceStoreState.chatFocusTarget = null

    messageOptionState.selectedModel = undefined
    messageOptionState.selectedModelIsLoading = false
    messageOptionStoreState.selectedModel = "ollama:gemma3:1b"
    messageOptionState.messages = []
    messageOptionState.history = []
    messageOptionState.historyId = null
    messageOptionState.serverChatId = null
    messageOptionState.streaming = false
    messageOptionState.isProcessing = false
    legacyMessageStore.setState({ ...messageOptionState }, true)
    mockOnSubmit.mockResolvedValue(undefined)
    mockUseMessageOption.mockReset()
    mockSetRagMediaIds.mockReset()
    mockSetChatMode.mockReset()
    mockSetFileRetrievalEnabled.mockReset()
    mockSetSelectedModel.mockReset()
    vi.mocked(fetchChatModels).mockResolvedValue([{ api_provider: "ollama", id: "ollama:gemma3:1b", label: "gemma3:1b", value: "ollama:gemma3:1b" }])

    mockGetWorkspaceChatSession.mockImplementation((workspaceId: string) => {
      return workspaceSessions.get(workspaceId) ?? null
    })
  })

  async function openCommands() {
    mockListChatCommands.mockResolvedValueOnce([
      { name: "find", description: "Find sources" },
      { name: "format", description: "Format answer" }
    ])
    renderChatPane()
    const input = screen.getByRole("textbox", { name: "Chat message" })
    act(() => input.focus())
    fireEvent.change(input, { target: { value: "/f" } })
    await screen.findByRole("listbox")
    return input
  }

  it("links workspace slash suggestions and wraps selection without sending", async () => {
    const input = await openCommands()
    const list = screen.getByRole("listbox", { name: "Commands" })
    expect(input).toHaveAttribute("aria-controls", list.id)
    expect(input).toHaveAttribute("aria-autocomplete", "list")
    expect(input).toHaveAttribute("aria-activedescendant", screen.getByRole("option", { name: /Find sources/ }).id)
    fireEvent.keyDown(input, { key: "ArrowUp" })
    const last = screen.getByRole("option", { selected: true })
    expect(last).toHaveTextContent("Format answer")
    expect(input).toHaveAttribute("aria-activedescendant", last.id)
    await waitFor(() => expect(screen.getByTestId("suggestion-count-status")).toHaveTextContent("commands"))
    fireEvent.keyDown(input, { key: "Tab" })
    expect(input).toHaveValue("/format ")
    expect(input).toHaveFocus()
    expect(input).not.toHaveAttribute("aria-controls")
    expect(input).not.toHaveAttribute("aria-activedescendant")
    expect(mockOnSubmit).not.toHaveBeenCalled()
  })

  it("protects workspace slash suggestions during composition and dismisses on Escape or blur", async () => {
    const input = await openCommands()
    fireEvent.keyDown(input, { key: "Enter", isComposing: true })
    fireEvent.keyDown(input, { key: "Enter", keyCode: 229 })
    fireEvent.keyDown(input, { key: "Tab", shiftKey: true })
    expect(input).toHaveValue("/f")
    expect(mockOnSubmit).not.toHaveBeenCalled()
    fireEvent.keyDown(input, { key: "Escape" })
    expect(screen.queryByRole("listbox")).toBeNull()
    fireEvent.change(input, { target: { value: "/fi" } })
    expect(screen.getByRole("listbox")).toBeInTheDocument()
    act(() => input.blur())
    expect(screen.queryByRole("listbox")).toBeNull()
    act(() => input.focus())
    const option = screen.getByRole("option")
    expect(fireEvent.mouseDown(option)).toBe(false)
    fireEvent.click(option)
    expect(input).toHaveValue("/find ")
    expect(input).toHaveFocus()
    expect(mockOnSubmit).not.toHaveBeenCalled()
  })

  it("waits for stored model hydration instead of claiming the catalog default", async () => {
    messageOptionStoreState.selectedModel = null
    messageOptionState.selectedModelIsLoading = true
    vi.mocked(fetchChatModels).mockResolvedValue([
      {
        model: "tldw:default",
        provider: "openai",
        nickname: "Default model",
        is_server_default: true
      }
    ])
    const view = renderChatPane()
    fireEvent.click(screen.getByTestId("model-selector"))
    await screen.findByText("Default model")
    expect(mockSetSelectedModel).not.toHaveBeenCalled()

    messageOptionState.selectedModelIsLoading = false
    messageOptionStoreState.selectedModel = "ollama:gemma3:1b"
    view.rerender(
      <MemoryRouter>
        <ChatPane />
      </MemoryRouter>
    )
    expect(mockSetSelectedModel).not.toHaveBeenCalled()
  })

  it("preserves a derived stored choice before the raw store's hydration effect publishes it", async () => {
    messageOptionStoreState.selectedModel = null
    messageOptionState.selectedModel = "ollama:gemma3:1b"
    messageOptionState.selectedModelIsLoading = false
    vi.mocked(fetchChatModels).mockResolvedValue([
      {
        model: "tldw:default",
        provider: "openai",
        nickname: "Default model",
        is_server_default: true
      }
    ])
    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))
    fireEvent.click(screen.getByTestId("model-selector"))
    await screen.findByText("Default model")
    expect(mockSetSelectedModel).not.toHaveBeenCalled()
  })

  it("shows stop button while streaming and triggers stopStreamingRequest", () => {
    messageOptionState.streaming = true

    renderChatPane()

    const stopButton = screen.getByRole("button", { name: "Stop" })
    fireEvent.click(stopButton)

    expect(mockStopStreamingRequest).toHaveBeenCalledTimes(1)
  })

  it("names only the server connection when selected-model readiness is unknown", () => {
    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    const selector = screen.getByTestId("model-selector")
    expect(selector).toHaveTextContent("Server connected")
    expect(selector).not.toHaveTextContent(registryLabels.ready)
    expect(selector).not.toHaveTextContent("Healthy")
  })

  it("uses the design-system registry label for degraded provider status", () => {
    connectionStoreState.state.errorKind = "partial"

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    const selector = screen.getByTestId("model-selector")
    expect(selector).toHaveTextContent(registryLabels.degraded)
    expect(vi.mocked(getDesignSystemState)).toHaveBeenCalledWith("degraded")
  })

  it("starts a workspace agent task from chat context", () => {
    const onStartWorkspaceTask = vi.fn()
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 42,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "ready"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.getSelectedSources = () => [
      { id: "source-1", title: "DSPy Prompting Talk" }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [42]
    workspaceStoreState.getEffectiveSelectedMediaIds = () => [42]
    messageOptionState.messages = [
      {
        id: "message-1",
        isBot: false,
        name: "User",
        message: "Find the places where the speaker contradicts the paper.",
        sources: []
      }
    ]

    renderChatPane({ onStartWorkspaceTask })

    fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))

    expect(onStartWorkspaceTask).toHaveBeenCalledWith(
      expect.objectContaining({
        title: expect.stringContaining("chat"),
        description: expect.stringContaining("DSPy Prompting Talk"),
        metadata: expect.objectContaining({
          entrypoint: "chat",
          workspaceId: "workspace-a",
          selectedSourceIds: ["source-1"],
          selectedSourceTitles: ["DSPy Prompting Talk"],
          messageCount: 1,
          latestUserMessagePreview:
            "Find the places where the speaker contradicts the paper."
        })
      })
    )
  })

  it("uses an unsent chat draft when starting a workspace agent task", () => {
    const onStartWorkspaceTask = vi.fn()

    renderChatPane({ onStartWorkspaceTask })

    fireEvent.change(screen.getByLabelText("Chat message"), {
      target: { value: "Use this draft as the task brief." }
    })
    fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))

    const prefill = onStartWorkspaceTask.mock.calls[0]?.[0]
    expect(prefill.description).toContain("Draft instructions:")
    expect(prefill.description).toContain("Use this draft as the task brief.")
    expect(prefill.description).not.toContain("Latest user message:")
    expect(prefill.metadata).toEqual(
      expect.objectContaining({
        latestUserMessagePreview: "Use this draft as the task brief."
      })
    )
  })

  it.each(["workspaceId", "workspaceChatReferenceId"] as const)(
    "isolates an unsent draft and agent task prefill when %s changes",
    (field) => {
      const onStartWorkspaceTask = vi.fn()
      const view = renderChatPane({ onStartWorkspaceTask })
      fireEvent.change(screen.getByLabelText("Chat message"), { target: { value: "Private draft A" } })
      workspaceStoreState[field] = "another-session"
      view.rerender(<MemoryRouter><ChatPane onStartWorkspaceTask={onStartWorkspaceTask} /></MemoryRouter>)
      expect(screen.getByLabelText("Chat message")).toHaveValue("")
      fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))
      expect(onStartWorkspaceTask.mock.calls[0][0].description).not.toContain("Private draft A")
    }
  )

  it("keeps a late failed send from restoring its draft into another chat", async () => {
    let fail!: (value: { status: "failed" }) => void
    mockOnSubmit.mockReturnValueOnce(new Promise((resolve) => { fail = resolve }))
    const onStartWorkspaceTask = vi.fn()
    const view = renderChatPane({ onStartWorkspaceTask })
    fireEvent.change(screen.getByLabelText("Chat message"), { target: { value: "Pending draft A" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    await waitFor(() => expect(mockOnSubmit).toHaveBeenCalled())
    workspaceStoreState.workspaceChatReferenceId = "session-b"
    view.rerender(<MemoryRouter><ChatPane onStartWorkspaceTask={onStartWorkspaceTask} /></MemoryRouter>)
    await act(async () => { fail({ status: "failed" }) })
    expect(screen.getByLabelText("Chat message")).toHaveValue("")
    fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))
    expect(onStartWorkspaceTask.mock.calls[0][0].description).not.toContain("Pending draft A")
  })

  it("caps selected source ids in chat workspace task metadata", () => {
    const onStartWorkspaceTask = vi.fn()
    workspaceStoreState.sources = Array.from({ length: 6 }, (_, index) => ({
      id: `source-${index + 1}`,
      mediaId: index + 1,
      title: `Source ${index + 1}`,
      type: "pdf",
      status: "ready" as const
    }))
    workspaceStoreState.selectedSourceIds = workspaceStoreState.sources.map(
      (source) => source.id
    )

    renderChatPane({ onStartWorkspaceTask })

    fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))

    expect(onStartWorkspaceTask).toHaveBeenCalledWith(
      expect.objectContaining({
        metadata: expect.objectContaining({
          selectedSourceIds: ["source-1", "source-2", "source-3", "source-4", "source-5"],
          selectedSourceTitles: ["Source 1", "Source 2", "Source 3", "Source 4", "Source 5"],
          selectedSourceCount: 6
        })
      })
    )
  })

  it("submits the composer with Cmd/Ctrl+Enter", async () => {
    renderChatPane()

    const textarea = screen.getByPlaceholderText("Type a message...")
    expect(screen.getByLabelText("Chat message")).toBe(textarea)
    fireEvent.change(textarea, { target: { value: "Shortcut submission" } })
    fireEvent.keyDown(textarea, { key: "Enter", metaKey: true })

    await waitFor(() => {
      expect(mockOnSubmit).toHaveBeenCalledWith({
        message: "Shortcut submission",
        ragQuery: "Shortcut submission",
        image: ""
      })
    })
  })

  it("blocks send without a selected model while preserving the draft", () => {
    messageOptionStoreState.selectedModel = null

    renderChatPane()

    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "Summarize this source" } })

    expect(textarea).not.toBeDisabled()
    expect(screen.getByTestId("model-selector")).toBeVisible()
    expect(
      screen.getByText("Select a chat model before sending.")
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Select a chat model" })
    ).toBeDisabled()
    expect(mockOnSubmit).not.toHaveBeenCalled()
    expect(textarea).toHaveValue("Summarize this source")
  })

  it("retains the draft and blocks Send while a displayed model is hydrating", () => {
    messageOptionState.selectedModelIsLoading = true
    renderChatPane()

    const textarea = screen.getByRole("textbox", { name: "Chat message" })
    fireEvent.change(textarea, { target: { value: "Keep this question" } })
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
    fireEvent.keyDown(textarea, { key: "Enter", metaKey: true })
    expect(mockOnSubmit).not.toHaveBeenCalled()
    expect(textarea).toHaveValue("Keep this question")
  })

  it("puts empty-state prompt chips into the composer and focuses it", async () => {
    renderChatPane()

    fireEvent.click(screen.getByText("More ways to start"))
    fireEvent.click(screen.getByTestId("workspace-chat-empty-prompt-chip-0"))

    const textarea = screen.getByPlaceholderText("Type a message...")
    await waitFor(() => {
      expect(textarea).toHaveValue("Help me frame a research question on this topic")
    })
    expect(textarea).toHaveFocus()
  })

  it("keeps selected-source RAG context intact when model selection blocks send", () => {
    messageOptionStoreState.selectedModel = null
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 42,
        title: "NotebookLM export",
        type: "pdf",
        status: "ready"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.getSelectedSources = () => [
      { id: "source-1", title: "NotebookLM export" }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [42]
    workspaceStoreState.getEffectiveSelectedMediaIds = () => [42]

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    const ragModeButton = screen.getByRole("button", { name: "RAG mode" })
    expect(ragModeButton).toBeDisabled()
    expect(ragModeButton).toHaveAttribute(
      "aria-pressed",
      "true"
    )
    expect(mockSetRagMediaIds).toHaveBeenLastCalledWith([42])

    fireEvent.click(screen.getByRole("button", { name: "Done" }))
    const textarea = screen.getByPlaceholderText("Ask about your sources...")
    fireEvent.change(textarea, { target: { value: "What evidence supports this?" } })

    expect(
      screen.getByRole("button", { name: "Select a chat model" })
    ).toBeDisabled()
    expect(mockOnSubmit).not.toHaveBeenCalled()
    expect(mockSetRagMediaIds).not.toHaveBeenLastCalledWith(null)
    expect(textarea).toHaveValue("What evidence supports this?")
  })

  it("labels advanced RAG controls for keyboard and screen-reader users", () => {
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 42,
        title: "NotebookLM export",
        type: "pdf",
        status: "ready"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.getSelectedSources = () => [
      { id: "source-1", title: "NotebookLM export" }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [42]
    workspaceStoreState.getEffectiveSelectedMediaIds = () => [42]

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    fireEvent.click(screen.getByRole("button", { name: "Advanced RAG settings" }))

    expect(screen.getByRole("slider", { name: "Top K" })).toBeInTheDocument()
    expect(
      screen.getByRole("slider", { name: "Similarity threshold" })
    ).toBeInTheDocument()
    expect(screen.getByRole("switch", { name: "Enable reranking" })).toBeInTheDocument()
  })

  it("keeps selected processing sources visible while grounded mode waits for queryable sources", async () => {
    workspaceStoreState.sources = [
      {
        id: "source-processing",
        mediaId: 52,
        title: "Processing Notebook Export",
        type: "pdf",
        status: "processing",
        statusMessage: "Indexing"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-processing"]
    workspaceStoreState.getSelectedSources = () => []
    workspaceStoreState.getSelectedMediaIds = () => []
    workspaceStoreState.getEffectiveSelectedMediaIds = () => []

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    expect(screen.getByText("Processing Notebook Export")).toBeInTheDocument()
    expect(screen.getByText("Processing")).toBeInTheDocument()
    expect(
      screen.getByText(
        "1 selected source is still indexing. Grounded mode will enable when extraction and indexing finish."
      )
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "RAG mode" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "RAG mode" })).toHaveAttribute(
      "aria-pressed",
      "false"
    )
    expect(mockSetRagMediaIds).toHaveBeenLastCalledWith(null)

    fireEvent.click(screen.getByRole("button", { name: "Done" }))
    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "Can you help me plan questions?" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => {
      expect(mockOnSubmit).toHaveBeenCalledWith({
        message: "Can you help me plan questions?",
        ragQuery: "Can you help me plan questions?",
        image: ""
      })
    })
  })

  it("uses only queryable selected media ids while showing non-queryable selected sources", () => {
    workspaceStoreState.sources = [
      {
        id: "source-ready",
        mediaId: 42,
        title: "Queryable Paper",
        type: "pdf",
        status: "ready"
      },
      {
        id: "source-processing",
        mediaId: 52,
        title: "Processing Notebook Export",
        type: "pdf",
        status: "processing"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-ready", "source-processing"]
    workspaceStoreState.getSelectedSources = () => [
      { id: "source-ready", title: "Queryable Paper" }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [42]
    workspaceStoreState.getEffectiveSelectedMediaIds = () => [42]

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    expect(screen.getByText("Queryable Paper")).toBeInTheDocument()
    expect(screen.getByText("Processing Notebook Export")).toBeInTheDocument()
    expect(
      screen.getByText(
        "Grounded chat will use 1 queryable source. 1 selected source is still processing or failed."
      )
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "RAG mode" })).toHaveAttribute(
      "aria-pressed",
      "true"
    )
    expect(mockSetRagMediaIds).toHaveBeenLastCalledWith([42])
  })

  it("uses partially queryable text-search-ready sources for grounded scope", () => {
    workspaceStoreState.sources = [
      {
        id: "source-partial",
        mediaId: 72,
        title: "Partial Text Source",
        type: "text",
        status: "processing",
        statusMessage: "Text search is available while vector indexing continues.",
        readiness: {
          metadata_ready: true,
          text_extracted: true,
          fts_ready: true,
          vector_ready: false,
          citation_ready: false,
          summary_ready: false,
          tool_accessible: true
        },
        statusDetails: {
          lifecycleState: "partially_queryable",
          statusReason: "vector_index_pending"
        }
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-partial"]
    workspaceStoreState.getSelectedSources = () => [
      { id: "source-partial", title: "Partial Text Source" }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [72]
    workspaceStoreState.getEffectiveSelectedMediaIds = () => [72]

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    expect(screen.getByText("Partial Text Source")).toBeInTheDocument()
    expect(screen.queryByText("Processing")).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "RAG mode" })).toHaveAttribute(
      "aria-pressed",
      "true"
    )
    expect(mockSetRagMediaIds).toHaveBeenLastCalledWith([72])
  })

  it("keeps selected failed sources visible without enabling grounded mode", () => {
    workspaceStoreState.sources = [
      {
        id: "source-failed",
        mediaId: 64,
        title: "Failed Notebook Export",
        type: "pdf",
        status: "error",
        statusMessage: "Extraction failed"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-failed"]
    workspaceStoreState.getSelectedSources = () => []
    workspaceStoreState.getSelectedMediaIds = () => []
    workspaceStoreState.getEffectiveSelectedMediaIds = () => []

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    expect(screen.getByText("Failed Notebook Export")).toBeInTheDocument()
    expect(screen.getByText("Failed")).toBeInTheDocument()
    expect(
      screen.getByText(
        "1 selected source failed. Retry it from Sources or select another queryable source."
      )
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "RAG mode" })).toBeDisabled()
    expect(mockSetRagMediaIds).toHaveBeenLastCalledWith(null)
  })

  it("keeps the draft and selected-source RAG context after a recoverable chat failure", async () => {
    mockOnSubmit.mockResolvedValueOnce({
      status: "failed",
      errorMessage: "no_provider_configured"
    })
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 42,
        title: "NotebookLM export",
        type: "pdf",
        status: "ready"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.getSelectedSources = () => [
      { id: "source-1", title: "NotebookLM export" }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [42]
    workspaceStoreState.getEffectiveSelectedMediaIds = () => [42]

    renderChatPane()

    const textarea = screen.getByPlaceholderText("Ask about your sources...")
    const draft = "  What evidence supports this?\n"
    fireEvent.change(textarea, {
      target: { value: draft }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => {
      expect(mockOnSubmit).toHaveBeenCalledWith({
        message: "What evidence supports this?",
        ragQuery: "What evidence supports this?",
        image: ""
      })
    })

    expect(textarea).toHaveValue(draft)
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))
    expect(screen.getByRole("button", { name: "RAG mode" })).toHaveAttribute(
      "aria-pressed",
      "true"
    )
    expect(mockSetRagMediaIds).not.toHaveBeenLastCalledWith(null)
    expect(screen.queryByText(/Unable to reach server/)).not.toBeInTheDocument()
  })

  it("removes only abandoned provisional rows and explains a skipped answer without blocking retry", async () => {
    mockOnSubmit.mockResolvedValueOnce({ status: "skipped", reason: "Conversation changed", discardedMessageIds: ["old-user", "old-answer"] })
    renderChatPane()
    mockSetMessages.mockClear()
    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "Explain this proposal" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    expect(await screen.findByText("Your sources or chat changed before answering. Review your selection and send the question again.")).toBeInTheDocument()
    const update = mockSetMessages.mock.calls.at(-1)?.[0]
    expect(typeof update).toBe("function")
    expect(update([{ id: "old-user" }, { id: "old-answer", message: "▋" }, { id: "newer-turn" }])).toEqual([{ id: "newer-turn" }])
    expect(textarea).toHaveValue("Explain this proposal")
    expect(screen.getByRole("button", { name: "Send" })).not.toBeDisabled()
  })

  it.each(["workspace", "chat reference"])("does not clean up a replacement %s after an old skipped answer", async boundary => {
    mockOnSubmit.mockImplementationOnce(async () => {
      if (boundary === "workspace") workspaceStoreState.workspaceId = "replacement-workspace"
      else workspaceStoreState.workspaceChatReferenceId = "replacement-reference"
      return { status: "skipped", reason: "Conversation changed", discardedMessageIds: ["old-user", "old-answer"] }
    })
    renderChatPane()
    mockSetMessages.mockClear()
    fireEvent.change(screen.getByPlaceholderText("Type a message..."), { target: { value: "Explain this proposal" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    await waitFor(() => expect(mockOnSubmit).toHaveBeenCalledOnce())
    expect(mockSetMessages.mock.calls.some(([update]) => typeof update === "function")).toBe(false)
    expect(screen.queryByText("Your sources or chat changed before answering. Review your selection and send the question again.")).not.toBeInTheDocument()
  })

  it("does not restore a failed submitted draft over newer composer edits", async () => {
    let resolveSubmit: (value: { status: "failed"; errorMessage: string }) => void = () => {}
    mockOnSubmit.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveSubmit = resolve as (value: {
            status: "failed"
            errorMessage: string
          }) => void
        })
    )

    renderChatPane()

    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "Original draft" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    await waitFor(() => {
      expect(textarea).toHaveValue("")
    })
    fireEvent.change(textarea, { target: { value: "New draft" } })

    resolveSubmit({ status: "failed", errorMessage: "no_provider_configured" })

    await waitFor(() => {
      expect(textarea).toHaveValue("New draft")
    })
  })

  it("clears an accepted draft optimistically while the chat request is pending", async () => {
    let resolveSubmit: (value: { status: "submitted" }) => void = () => {}
    mockOnSubmit.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveSubmit = resolve as (value: { status: "submitted" }) => void
        })
    )

    renderChatPane()

    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "Run the long request" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => {
      expect(mockOnSubmit).toHaveBeenCalledTimes(1)
    })
    expect(textarea).toHaveValue("")

    resolveSubmit({ status: "submitted" })
  })

  it("passes workspace scope into the shared chat hook", () => {
    renderChatPane()

    expect(mockUseMessageOption).toHaveBeenCalledWith({
      scope: { type: "workspace", workspaceId: "workspace-a" },
      hydrateServerChat: true,
      capturePrivateScene: expect.any(Function)
    })
  })

  it.each(["system", "user", "assistant"] as const)("forwards restored %s attribution to the existing message renderer", (role) => {
    messageOptionState.messages = [{
      id: "restored-row", role, isBot: role === "assistant", name: role === "system" ? "System" : "Speaker",
      message: "Restored content", sources: []
    }]
    renderChatPane()
    expect(screen.getByTestId("playground-message")).toHaveAttribute("data-message-role", role)
  })

  it("loads imported workspace chat before autosaving empty local state", () => {
    enableReactiveLegacySession()
    workspaceSessions.set("workspace-a", {
      messages: [
        {
          isBot: false,
          name: "You",
          message: "Imported chat question",
          sources: []
        },
        {
          isBot: true,
          name: "Assistant",
          message: "Imported chat answer",
          sources: []
        }
      ],
      history: [
        { role: "user", content: "Imported chat question" },
        { role: "assistant", content: "Imported chat answer" }
      ],
      historyId: "history-imported",
      serverChatId: null
    })

    renderChatPane()

    expect(mockSetMessages).toHaveBeenCalledWith([
      {
        isBot: false,
        name: "You",
        message: "Imported chat question",
        sources: []
      },
      {
        isBot: true,
        name: "Assistant",
        message: "Imported chat answer",
        sources: []
      }
    ])
    expect(mockSetHistory).toHaveBeenCalledWith([
      { role: "user", content: "Imported chat question" },
      { role: "assistant", content: "Imported chat answer" }
    ])
    expect(mockSetHistoryId).toHaveBeenCalledWith("history-imported", {
      preserveServerChatId: true
    })
    expect(mockSetServerChatId).toHaveBeenCalledWith(null)
    expect(mockSaveWorkspaceChatSession.mock.calls.map(([key, session]) => [key, session])).not.toContainEqual(["workspace-a", {
      messages: [],
      history: [],
      historyId: null,
      serverChatId: null
    }])
  })

  it("keeps transcript as a scrollable flex region anchored above the composer", () => {
    renderChatPane()

    const log = screen.getByRole("log", { name: "Chat messages" })
    expect(log).toBeEmptyDOMElement()
    expect(log).not.toHaveAttribute("tabindex")
    expect(screen.queryByRole("link", { name: "Skip to messages" })).toBeNull()
    const transcript = log.closest("[data-chat-scroll-container]")
    expect((transcript as HTMLElement).className).toContain("overflow-y-auto")
    expect((transcript as HTMLElement).className).toContain("flex-1")
    expect((transcript as HTMLElement).className).toContain("min-h-0")

    const composerFooter = screen.getByTestId("chat-drop-zone")
    expect(composerFooter).toHaveClass("shrink-0")
    expect(composerFooter).toHaveClass("sticky")
    expect(composerFooter).toHaveClass("bottom-0")
  })

  it("clears chat with confirmation and persists empty session state", () => {
    messageOptionState.messages = [
      {
        id: "m1",
        isBot: false,
        name: "You",
        message: "hello",
        sources: []
      }
    ]
    messageOptionState.history = [{ role: "user", content: "hello" }]
    messageOptionState.historyId = "history-a"
    messageOptionState.serverChatId = "server-chat-a"
    enableReactiveLegacySession()

    const confirmSpy = vi
      .spyOn(Modal, "confirm")
      .mockImplementation((config) => {
        config.onOk?.()
        return {
          destroy: vi.fn(),
          update: vi.fn()
        } as any
      })

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Clear chat" }))

    expect(confirmSpy).toHaveBeenCalled()
    expect(announce.mock.calls.filter(([text]) => text === "Chat cleared. Undo")).toEqual([["Chat cleared. Undo", "polite"]])
    expect(mockSetMessages).toHaveBeenCalledWith([])
    expect(mockSetHistory).toHaveBeenCalledWith([])
    expect(mockSetHistoryId).toHaveBeenCalledWith(null, {
      preserveServerChatId: true
    })
    expect(mockSetServerChatId).toHaveBeenCalledWith(null)
    expect(mockScheduleWorkspaceUndoAction).toHaveBeenCalledTimes(1)
    expect(mockSaveWorkspaceChatSession).toHaveBeenCalledWith("workspace-a", {
      messages: [],
      history: [],
      historyId: null,
      serverChatId: null
    }, expect.objectContaining({scopeKey: "component-owner", isCurrent: expect.any(Function), clear: true}))
    expect(workspaceSessions.get("workspace-a")).toEqual({ messages: [], history: [], historyId: null, serverChatId: null })
    expect(screen.queryByTestId("playground-message")).not.toBeInTheDocument()
  })

  it("restores previous chat session when clear-chat undo runs", () => {
    messageOptionState.messages = [
      {
        id: "m1",
        isBot: false,
        name: "You",
        message: "hello",
        sources: []
      }
    ]
    messageOptionState.history = [{ role: "user", content: "hello" }]
    messageOptionState.historyId = "history-a"
    messageOptionState.serverChatId = "server-chat-a"
    enableReactiveLegacySession()

    const confirmSpy = vi
      .spyOn(Modal, "confirm")
      .mockImplementation((config) => {
        config.onOk?.()
        return {
          destroy: vi.fn(),
          update: vi.fn()
        } as any
      })

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Clear chat" }))

    expect(confirmSpy).toHaveBeenCalled()
    const scheduledConfig = mockScheduleWorkspaceUndoAction.mock.calls[0]?.[0] as
      | { undo: () => void }
      | undefined
    expect(scheduledConfig).toBeDefined()

    act(() => { scheduledConfig?.undo() })

    expect(mockSetMessages).toHaveBeenLastCalledWith([
      {
        id: "m1",
        isBot: false,
        name: "You",
        message: "hello",
        sources: []
      }
    ])
    expect(mockSetHistory).toHaveBeenLastCalledWith([
      { role: "user", content: "hello" }
    ])
    expect(mockSetHistoryId).toHaveBeenLastCalledWith("history-a", {
      preserveServerChatId: true
    })
    expect(mockSetServerChatId).toHaveBeenLastCalledWith("server-chat-a")
    expect(mockSaveWorkspaceChatSession).toHaveBeenLastCalledWith("workspace-a", {
      messages: [
        {
          id: "m1",
          isBot: false,
          name: "You",
          message: "hello",
          sources: []
        }
      ],
      history: [{ role: "user", content: "hello" }],
      historyId: "history-a",
      serverChatId: "server-chat-a"
    }, expect.objectContaining({scopeKey: "component-owner", isCurrent: expect.any(Function), clear: false}))
    expect(workspaceSessions.get("workspace-a")).toEqual({
      messages: messageOptionState.messages, history: messageOptionState.history,
      historyId: "history-a", serverChatId: "server-chat-a"
    })
    expect(screen.getByTestId("playground-message")).toHaveTextContent("hello")
  })

  it("does not clear the transcript when the captured owner changes before confirmation", () => {
    messageOptionState.messages = [
      { id: "m1", isBot: false, name: "You", message: "Retained", sources: [] }
    ]
    enableReactiveLegacySession()
    const confirm = vi.spyOn(Modal, "confirm").mockReturnValue({
      destroy: vi.fn(),
      update: vi.fn()
    })

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Clear chat" }))
    expect(confirm).toHaveBeenCalledTimes(1)

    ownerRevision++
    act(() => { confirm.mock.calls[0][0].onOk?.() })
    expect(mockScheduleWorkspaceUndoAction).not.toHaveBeenCalled()
    expect(screen.getByTestId("playground-message")).toHaveTextContent("Retained")
    expect(workspaceSessions.get("workspace-a")?.messages).toEqual(messageOptionState.messages)
  })

  it("retains the local conversation Undo restore flow", async () => {
    messageOptionState.messages = [
      {
        id: "m1",
        isBot: false,
        name: "You",
        message: "First",
        sources: []
      },
      {
        id: "m2",
        isBot: true,
        name: "Assistant",
        message: "Second",
        sources: []
      }
    ]
    messageOptionState.history = [
      { role: "user", content: "First" },
      { role: "assistant", content: "Second" }
    ]
    messageOptionState.historyId = "history-a"
    messageOptionState.serverChatId = null
    enableReactiveLegacySession()
    mockDeleteMessage.mockImplementation(async (messageIndex: number) => {
      const chat = legacyMessageStore.getState()
      chat.setMessages(chat.messages.filter((_, index) => index !== messageIndex))
      chat.setHistory(chat.history.filter((_, index) => index !== messageIndex))
    })

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "delete-message-0" }))

    await waitFor(() => {
      expect(mockDeleteMessage).toHaveBeenCalledWith(0)
      expect(announce).toHaveBeenCalledWith("Message deleted. Undo", "polite")
      expect(mockScheduleWorkspaceUndoAction).toHaveBeenCalledTimes(1)
      expect(mockSaveWorkspaceChatSession).toHaveBeenCalledWith("workspace-a", {
        messages: [
          {
            id: "m2",
            isBot: true,
            name: "Assistant",
            message: "Second",
            sources: []
          }
        ],
        history: [{ role: "assistant", content: "Second" }],
        historyId: "history-a",
        serverChatId: null
      }, expect.objectContaining({scopeKey: "component-owner", isCurrent: expect.any(Function), clear: false}))
    })

    const scheduledConfig = mockScheduleWorkspaceUndoAction.mock.calls[0]?.[0] as
      | { undo: () => void }
      | undefined
    expect(scheduledConfig).toBeDefined()
    expect(workspaceSessions.get("workspace-a")?.messages.map(row => row.message)).toEqual(["Second"])
    expect(screen.getAllByTestId("playground-message")).toHaveLength(1)
    act(() => { scheduledConfig?.undo() })

    expect(mockSetMessages).toHaveBeenLastCalledWith([
      {
        id: "m1",
        isBot: false,
        name: "You",
        message: "First",
        sources: []
      },
      {
        id: "m2",
        isBot: true,
        name: "Assistant",
        message: "Second",
        sources: []
      }
    ])
    expect(mockSetHistory).toHaveBeenLastCalledWith([
      { role: "user", content: "First" },
      { role: "assistant", content: "Second" }
    ])
    expect(mockSetHistoryId).toHaveBeenLastCalledWith("history-a", {
      preserveServerChatId: true
    })
    expect(mockSetServerChatId).toHaveBeenLastCalledWith(null)
    expect(workspaceSessions.get("workspace-a")).toEqual({
      messages: messageOptionState.messages, history: messageOptionState.history,
      historyId: "history-a", serverChatId: null
    })
    expect(screen.getAllByTestId("playground-message")).toHaveLength(2)
  })

  const prepareAnswer = () => {
    messageOptionState.serverChatId = "server-chat-a"
    messageOptionState.messages = [{ id: "answer", isBot: true, name: "Assistant", message: "Answer", sources: [] }]
  }

  const prepareClaim = () => {
    prepareAnswer()
    workspaceStoreState.sources = [{ id: "s", mediaId: 42, title: "Book", type: "video", status: "ready" }]
    workspaceStoreState.selectedSourceIds = ["s"]
    workspaceStoreState.getSelectedSources = () => workspaceStoreState.sources
  }

  it("names the compact research link and keeps long claims and their status readable", async () => {
    prepareClaim()
    const longClaim = "unbroken".repeat(50)
    verifyClaims.mockResolvedValueOnce({ claims: [{ text: longClaim, status: "supported" }] })
    renderChatPane()
    const link = screen.getByRole("link", { name: "Deep Research" })
    expect(link).toHaveAttribute("href", "/research?from=research-workspace&source_workspace_id=workspace-a")
    expect(link.closest("header")).toHaveClass("flex-wrap")
    const strict = screen.getByRole("button", { name: "Strict (claim-checked)" })
    fireEvent.click(strict)
    expect(strict).toHaveAttribute("aria-pressed", "true")
    fireEvent.click(screen.getByRole("button", { name: "Verify claims" }))
    const claim = await screen.findByText(longClaim)
    const details = claim.closest("details")!
    fireEvent.click(details.querySelector("summary")!)
    expect(claim).toBeVisible()
    expect(claim.closest("li")).toHaveClass("flex-wrap")
    expect(screen.getByText("supported")).toHaveClass("text-caption")
  })

  it("ignores a late claim failure when another chat reuses the message ID", async () => {
    prepareClaim()
    let reject!: (reason: Error) => void
    verifyClaims.mockReturnValueOnce(new Promise((_, fail) => { reject = fail }))
    const view = renderChatPane()
    fireEvent.click(screen.getByTestId("chat-verify-claims-btn-0"))
    expect(verifyClaims).toHaveBeenCalledOnce()
    messageOptionState.serverChatId = "server-chat-b"
    view.rerender(<MemoryRouter><ChatPane /></MemoryRouter>)
    await act(async () => reject(new Error("old failure")))
    expect(screen.queryByText(/Could not verify claims/)).toBeNull()
    expect(screen.getByTestId("chat-verify-claims-btn-0")).toBeEnabled()
  })

  it("reports permission failure without putting the diagnostic in the claim result", async () => {
    prepareClaim()
    verifyClaims.mockRejectedValueOnce(Object.assign(new Error("private diagnostic"), { status: 403 }))
    renderChatPane()
    fireEvent.click(screen.getByTestId("chat-verify-claims-btn-0"))
    expect(await screen.findByText("Could not verify claims. Your account does not have permission for this action.")).toBeVisible()
    expect(screen.queryByText(/private diagnostic/)).toBeNull()
    expect(screen.getByTestId("chat-verify-claims-btn-0")).toBeEnabled()
  })

  it("announces a failed share request once without technical details", async () => {
    prepareAnswer()
    createShare.mockRejectedValueOnce({ status: 403, message: "private diagnostic" })
    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Share chat" }))
    await waitFor(() => expect(announce).toHaveBeenCalledWith(
      "Could not confirm that a share link was created. Your account does not have permission for this action.", "assertive"
    ))
    expect(announce).toHaveBeenCalledTimes(1)
    expect(screen.queryByText(/private diagnostic/)).toBeNull()
  })

  const withClipboard = async (run: (writeText: ReturnType<typeof vi.fn>) => Promise<void>) => {
    const writeText = vi.fn()
    const previous = Object.getOwnPropertyDescriptor(navigator, "clipboard")
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } })
    try {
      await run(writeText)
    } finally {
      if (previous) Object.defineProperty(navigator, "clipboard", previous)
      else Reflect.deleteProperty(navigator, "clipboard")
    }
  }

  it("does not copy a late share link into a different chat", async () => {
    prepareAnswer()
    let finish!: (result: { token: string }) => void
    createShare.mockReturnValueOnce(new Promise(resolve => { finish = resolve }))
    await withClipboard(async writeText => {
      const view = renderChatPane()
      fireEvent.click(screen.getByRole("button", { name: "Share chat" }))
      expect(createShare).toHaveBeenCalledOnce()
      messageOptionState.serverChatId = "server-chat-b"
      view.rerender(<MemoryRouter><ChatPane /></MemoryRouter>)
      await act(async () => finish({ token: "private-token" }))
      expect(writeText).not.toHaveBeenCalled()
      expect(announce).not.toHaveBeenCalled()
    })
  })

  it("offers manual copying for a created link and hides it after an owner change", async () => {
    prepareAnswer()
    createShare.mockResolvedValueOnce({ token: "private-token" })
    await withClipboard(async writeText => {
      writeText.mockRejectedValueOnce(new Error("denied"))
      const view = renderChatPane()
      fireEvent.click(screen.getByRole("button", { name: "Share chat" }))
      const input = await screen.findByRole("textbox", { name: "Share link to copy" })
      expect(input).toHaveValue(window.location.origin + "/knowledge/shared/private-token")
      expect(input).toHaveAttribute("readonly")
      expect(writeText).toHaveBeenCalledOnce()
      expect(createShare).toHaveBeenCalledOnce()
      expect(announce.mock.calls).toEqual([["Share link created. Select the link below to copy it manually.", "polite"]])
      ownerRevision++
      view.rerender(<MemoryRouter><ChatPane /></MemoryRouter>)
      expect(screen.queryByRole("textbox", { name: "Share link to copy" })).toBeNull()
    })
  })

  it("shows connection banner and retries connection check", () => {
    connectionStoreState.state.phase = ConnectionPhase.ERROR
    connectionStoreState.state.lastError = "server-unreachable"

    renderChatPane()

    expect(screen.getByText(/Unable to reach server/).textContent).toBe(
      "Unable to reach server. Check the server connection and try again.",
    );
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(mockCheckConnectionOnce).toHaveBeenCalledTimes(1)
  })

  it("disables the composer after a submit failure surfaces the retry banner", async () => {
    mockOnSubmit.mockRejectedValueOnce(new Error("offline"))

    renderChatPane()

    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "Check the latest notes" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Could not complete the chat request.")
    })

    expect(screen.getByRole("textbox")).toBeDisabled()
    expect(screen.getByRole("button", { name: /Chat unavailable/i })).toBeDisabled()
  })

  it("blocks chat from capability health without showing a connection failure", () => {
    const capabilities = buildUnknownResearchWorkspaceCapabilities()
    capabilities.capabilities.chat = {
      status: "unavailable",
      mode: "block",
      dependencies: ["llm"],
      reason_code: "llm_unavailable"
    }

    renderChatPane({ researchWorkspaceCapabilities: capabilities })

    expect(screen.queryByText(/Unable to reach server/)).not.toBeInTheDocument()
    expect(
      screen.getByText("Chat is unavailable while required services are offline.")
    ).toBeInTheDocument()
    expect(screen.getByRole("textbox")).toBeDisabled()
    expect(
      screen.getByRole("button", { name: /Chat unavailable/i })
    ).toBeDisabled()
  })

  it("explains provider-specific chat capability blocks", () => {
    const capabilities = buildUnknownResearchWorkspaceCapabilities()
    capabilities.capabilities.chat = {
      status: "unavailable",
      mode: "block",
      dependencies: ["llm"],
      reason_code: "provider_unavailable"
    }

    renderChatPane({ researchWorkspaceCapabilities: capabilities })

    expect(
      screen.getByText(
        "Chat is unavailable because the model provider is unavailable. Open model settings or retry status."
      )
    ).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Open model settings" })).toHaveAttribute("href", "/settings/tldw")
    expect(screen.getByRole("textbox")).toBeDisabled()
  })

  it("disables grounded mode when chat provider capability is blocked", () => {
    const capabilities = buildUnknownResearchWorkspaceCapabilities()
    capabilities.capabilities.chat = {
      status: "unavailable",
      mode: "block",
      dependencies: ["llm"],
      reason_code: "provider_unavailable"
    }
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 42,
        title: "Ready Notebook Export",
        type: "pdf",
        status: "ready"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.getSelectedSources = () => [
      { id: "source-1", title: "Ready Notebook Export" }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [42]
    workspaceStoreState.getEffectiveSelectedMediaIds = () => [42]

    renderChatPane({ researchWorkspaceCapabilities: capabilities })
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    expect(screen.getByRole("button", { name: "RAG mode" })).toBeDisabled()
    expect(
      screen.getByText(
        "Chat is unavailable because the model provider is unavailable. Open model settings or retry status."
      )
    ).toBeInTheDocument()
  })

  it("surfaces workspace service remediation inside the composer", () => {
    renderChatPane({
      workspaceCapabilities: {
        workspace_id: "workspace-a",
        workspace_kind: "research_workspace",
        access_level: "owner",
        source_summary: {
          total: 1,
          selected: 1,
          queryable: 1,
          partially_queryable: 0,
          processing: 0,
          failed: 0,
          missing: 0
        },
        workspace_services: {
          mcp: {
            state: "needs_approval",
            reason_code: "mcp_approval_required",
            management_surface: "mcp_hub"
          },
          provider: {
            state: "degraded",
            reason_code: "external_provider_only",
            management_surface: "model_settings"
          }
        },
        allowed_actions: {}
      }
    })

    expect(screen.getByTestId("workspace-capability-remediation")).toHaveTextContent(
      "Workspace readiness"
    )
    expect(screen.getByText("Approve workspace tool use before running MCP actions.")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Open MCP Hub" })).toHaveAttribute(
      "href",
      "/mcp-hub?workflow=workspaces&view=workspace-sets&workspace_id=workspace-a&source=research-workspace"
    )
  })

  it("refreshes stale capability health before blocking a chat submit", async () => {
    const staleCapabilities = buildUnknownResearchWorkspaceCapabilities()
    staleCapabilities.capabilities.chat = {
      status: "ready",
      mode: "allow",
      dependencies: ["llm"]
    }
    const refreshedCapabilities = buildUnknownResearchWorkspaceCapabilities()
    refreshedCapabilities.capabilities.chat = {
      status: "unavailable",
      mode: "block",
      dependencies: ["llm"],
      reason_code: "llm_unavailable"
    }
    const refreshCapabilities = vi.fn(async () => refreshedCapabilities)

    renderChatPane({
      researchWorkspaceCapabilities: staleCapabilities,
      researchWorkspaceCapabilitiesStale: true,
      onRefreshResearchWorkspaceCapabilities: refreshCapabilities
    })

    const textarea = screen.getByPlaceholderText("Type a message...")
    fireEvent.change(textarea, { target: { value: "Check this" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => {
      expect(refreshCapabilities).toHaveBeenCalledTimes(1)
    })
    expect(mockOnSubmit).not.toHaveBeenCalled()
  })

  it("lets a stale blocked snapshot refresh before allowing chat submit", async () => {
    const staleCapabilities = buildUnknownResearchWorkspaceCapabilities()
    staleCapabilities.capabilities.chat = {
      status: "unavailable",
      mode: "block",
      dependencies: ["llm"],
      reason_code: "llm_unavailable"
    }
    const refreshedCapabilities = buildUnknownResearchWorkspaceCapabilities()
    refreshedCapabilities.capabilities.chat = {
      status: "ready",
      mode: "allow",
      dependencies: ["llm"]
    }
    const refreshCapabilities = vi.fn(async () => refreshedCapabilities)

    renderChatPane({
      researchWorkspaceCapabilities: staleCapabilities,
      researchWorkspaceCapabilitiesStale: true,
      onRefreshResearchWorkspaceCapabilities: refreshCapabilities
    })

    const textarea = screen.getByPlaceholderText("Type a message...")
    expect(textarea).not.toBeDisabled()
    fireEvent.change(textarea, { target: { value: "Check this" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => {
      expect(refreshCapabilities).toHaveBeenCalledTimes(1)
      expect(mockOnSubmit).toHaveBeenCalledWith({
        message: "Check this",
        ragQuery: "Check this",
        image: ""
      })
    })
  })

  it("saves previous workspace chat and restores next workspace chat on switch", () => {
    messageOptionState.messages = [
      {
        id: "a-1",
        isBot: false,
        name: "You",
        message: "Workspace A message",
        sources: []
      }
    ]
    messageOptionState.history = [
      {
        role: "user",
        content: "Workspace A message"
      }
    ]
    messageOptionState.historyId = "history-a"
    messageOptionState.serverChatId = "server-chat-a"

    workspaceStoreState.workspaceChatReferenceId = "session-a"
    enableReactiveLegacySession()

    workspaceSessions.set("workspace-b::session-b", {
      messages: [
        {
          isBot: true,
          name: "Assistant",
          message: "Workspace B response",
          sources: []
        }
      ],
      history: [{ role: "assistant", content: "Workspace B response" }],
      historyId: "history-b",
      serverChatId: "server-chat-b"
    })

    const { rerender } = renderChatPane()

    workspaceStoreState.workspaceId = "workspace-b"
    workspaceStoreState.workspaceChatReferenceId = "session-b"
    rerender(
      <MemoryRouter>
        <ChatPane />
      </MemoryRouter>
    )

    expect(mockSaveWorkspaceChatSession).toHaveBeenCalledWith("workspace-a::session-a", {
      messages: [
        {
          id: "a-1",
          isBot: false,
          name: "You",
          message: "Workspace A message",
          sources: []
        }
      ],
      history: [{ role: "user", content: "Workspace A message" }],
      historyId: "history-a",
      serverChatId: "server-chat-a"
    }, expect.objectContaining({scopeKey: "component-owner", isCurrent: expect.any(Function), clear: false}))
    expect(mockSetMessages).toHaveBeenCalledWith([
      {
        isBot: true,
        name: "Assistant",
        message: "Workspace B response",
        sources: []
      }
    ])
    expect(mockSetHistory).toHaveBeenCalledWith([
      { role: "assistant", content: "Workspace B response" }
    ])
    expect(mockSetHistoryId).toHaveBeenCalledWith("history-b", {
      preserveServerChatId: true
    })
    expect(mockSetServerChatId).toHaveBeenCalledWith("server-chat-b")
    expect(workspaceSessions.get("workspace-a::session-a")).toEqual({
      messages: messageOptionState.messages, history: messageOptionState.history,
      historyId: "history-a", serverChatId: "server-chat-a"
    })
    expect(workspaceSessions.get("workspace-b::session-b")).not.toHaveProperty("checkpoint")
    expect(screen.getByTestId("playground-message")).toHaveTextContent("Workspace B response")
  })

  it("excludes roleplay lorebook diagnostics link from Research Chat (ADR-145)", () => {
    messageOptionState.messages = [
      {
        id: "m1",
        isBot: true,
        name: "Assistant",
        message: "Diagnostics available",
        sources: []
      }
    ]

    renderChatPane()

    expect(
      screen.queryByRole("link", {
        name: "Open full lorebook diagnostics"
      })
    ).not.toBeInTheDocument()
  })

  it.each([true, false])(
    "server message Delete does not offer a browser-only Undo after accepted=%s",
    async (accepted) => {
      messageOptionState.messages = [
        {
          id: "m1",
          isBot: true,
          name: "Assistant",
          message: "Saved reply",
          sources: []
        }
      ]
      messageOptionState.history = [{ role: "assistant", content: "Saved reply" }]
      messageOptionState.historyId = "owned-mirror"
      messageOptionState.serverChatId = "saved-chat"
      enableReactiveLegacySession()
      let release!: (value: boolean) => void
      mockDeleteMessage.mockImplementationOnce(
        () =>
          new Promise<boolean>((resolve) => {
            release = resolve
          })
      )
      renderChatPane()
      fireEvent.click(screen.getByRole("button", { name: "delete-message-0" }))
      await waitFor(() => expect(mockDeleteMessage).toHaveBeenCalledWith(0))
      expect(mockScheduleWorkspaceUndoAction).not.toHaveBeenCalled()
      await act(async () => {
        release(accepted)
      })
      expect(mockScheduleWorkspaceUndoAction).not.toHaveBeenCalled()
      expect(mockSaveWorkspaceChatSession).toHaveBeenCalled()
      for (const [key, saved, owner] of mockSaveWorkspaceChatSession.mock.calls) {
        expect(key).toBe("workspace-a")
        expect(saved).toEqual({
          messages: messageOptionState.messages, history: messageOptionState.history,
          historyId: "owned-mirror", serverChatId: "saved-chat"
        })
        expect(owner).toMatchObject({scopeKey: "component-owner", clear: false})
      }
    }
  )
})
