import { act, fireEvent, render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ConnectionPhase } from "@/types/connection"
import { ChatPane } from "../ChatPane"

const createDeferred = <T,>() => {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((resolver) => {
    resolve = resolver
  })
  return { promise, resolve }
}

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
const mockOnSubmit = vi.fn()
const mockRegenerateLastMessage = vi.fn()
const mockDeleteMessage = vi.fn()
const mockEditMessage = vi.fn()

const connectionStoreState = {
  state: {
    phase: ConnectionPhase.CONNECTED,
    isChecking: false,
    lastError: null
  },
  checkOnce: mockCheckConnectionOnce
}

const workspaceStoreState = {
  currentNote: { title: "", content: "", keywords: [], isDirty: false },
  sources: [] as Array<{ id: string; mediaId: number; title: string; type: string }>,
  selectedSourceIds: [] as string[],
  getSelectedSources: () => [] as Array<{ id: string; title: string }>,
  getSelectedMediaIds: () => [] as number[],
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
  selectedModel: null,
  setSelectedModel: vi.fn(),
  selectedModelIsLoading: false,
  messages: [] as Array<{
    id: string
    isBot: boolean
    name: string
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

const { tldwClientMock } = vi.hoisted(() => ({
  tldwClientMock: {
    getChatLorebookDiagnostics: vi.fn()
  }
}))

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
    }) => unknown
  ) =>
    selector({
      setRagMediaIds: vi.fn(),
      setChatMode: vi.fn(),
      setFileRetrievalEnabled: vi.fn(),
      ragTopK: 8,
      setRagTopK: vi.fn(),
      ragAdvancedOptions: {},
      setRagAdvancedOptions: vi.fn()
    })
}))

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => messageOptionState
}))

vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: ({ message }: { message: string }) => (
    <div data-testid="playground-message">{message}</div>
  )
}))

vi.mock("@/components/Common/FeatureEmptyState", () => ({
  default: ({ title }: { title: string }) => <div>{title}</div>
}))

vi.mock("../source-location-copy", () => ({
  getWorkspaceChatNoSourcesHint: () =>
    "Select sources from the Sources pane, then ask questions.",
  getWorkspaceChatSourcesExplainer: () =>
    "Selected sources keep answers grounded in this workspace."
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: tldwClientMock
}))

vi.mock("@/services/tldw-server", () => ({
  fetchChatModels: vi.fn(async () => [])
}))

const renderChatPane = () =>
  render(
    <MemoryRouter>
      <ChatPane />
    </MemoryRouter>
  )

describe("ChatPane Stage 4 lorebook activity", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    connectionStoreState.state.phase = ConnectionPhase.CONNECTED
    connectionStoreState.state.isChecking = false
    connectionStoreState.state.lastError = null

    workspaceStoreState.workspaceId = "workspace-a"
    workspaceStoreState.workspaceChatReferenceId = "workspace-a"
    workspaceStoreState.sources = []
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.getSelectedSources = () => []
    workspaceStoreState.getSelectedMediaIds = () => []
    workspaceStoreState.chatFocusTarget = null

    messageOptionState.messages = [
      {
        id: "bot-1",
        isBot: true,
        name: "Assistant",
        message: "First answer",
        sources: []
      }
    ]
    messageOptionState.history = []
    messageOptionState.historyId = "history-a"
    messageOptionState.serverChatId = "server-chat-a"
    messageOptionState.streaming = false
    messageOptionState.isProcessing = false

    mockGetWorkspaceChatSession.mockReturnValue(null)
  })

  it("renders turn-level lorebook activity from diagnostics data", async () => {
    tldwClientMock.getChatLorebookDiagnostics.mockResolvedValueOnce({
      chat_id: "server-chat-a",
      total_turns_with_diagnostics: 5,
      turns: [
        {
          turn_number: 12,
          message_preview: "Assistant summary for turn 12",
          diagnostics: [{ entry_id: 1 }, { entry_id: 2 }]
        },
        {
          turn_number: 11,
          message_preview: "Assistant summary for turn 11",
          diagnostics: [{ entry_id: 3 }]
        }
      ],
      page: 1,
      size: 8
    })

    renderChatPane()

    const disclosure = screen.getByRole("button", { name: "Lorebook Activity" })
    expect(disclosure).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByRole("link", { name: "Open full lorebook diagnostics" })).toBeNull()
    fireEvent.click(disclosure)
    expect(await screen.findByText("Turn 12: 2 entries fired")).toBeInTheDocument()
    expect(screen.getByText("Assistant summary for turn 12")).toBeInTheDocument()
    expect(
      screen.getByText("Showing 2 of 5 turns with diagnostics.")
    ).toBeInTheDocument()
  })

  it("keeps the reopened diagnostics when an earlier load returns late", async () => {
    const first = createDeferred<{ turns: [] }>()
    tldwClientMock.getChatLorebookDiagnostics
      .mockReturnValueOnce(first.promise)
      .mockResolvedValueOnce({
        turns: [{ turn_number: 2, diagnostics: [{ entry_id: 2 }] }]
      })
    renderChatPane()
    const disclosure = screen.getByRole("button", { name: "Lorebook Activity" })
    fireEvent.click(disclosure)
    fireEvent.click(disclosure)
    fireEvent.click(disclosure)
    expect(await screen.findByText("Turn 2: 1 entries fired")).toBeVisible()
    await act(async () => first.resolve({ turns: [] }))
    expect(screen.getByText("Turn 2: 1 entries fired")).toBeVisible()
    expect(screen.getByRole("button", { name: "Refresh" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Export" })).toBeEnabled()
  })

  it("hides detailed diagnostics when diagnostics API is forbidden", async () => {
    tldwClientMock.getChatLorebookDiagnostics.mockRejectedValueOnce(
      new Error("403 forbidden")
    )

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Lorebook Activity" }))

    expect(
      await screen.findByText("Lorebook activity is unavailable for this account.")
    ).toBeInTheDocument()
  })

  it("caps rendered turn cards for long diagnostic responses", async () => {
    const diagnosticsResponse = {
      chat_id: "server-chat-a",
      total_turns_with_diagnostics: 120,
      turns: Array.from({ length: 120 }, (_, index) => ({
        turn_number: index + 1,
        message_preview: `Preview ${index + 1}`,
        diagnostics: [{ entry_id: index + 1 }]
      })),
      page: 1,
      size: 8
    }
    const diagnosticsDeferred = createDeferred<typeof diagnosticsResponse>()
    tldwClientMock.getChatLorebookDiagnostics.mockReturnValueOnce(
      diagnosticsDeferred.promise
    )

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Lorebook Activity" }))

    expect(
      await screen.findByText("Loading lorebook activity…")
    ).toBeInTheDocument()
    expect(screen.queryAllByText(/entries fired/)).toHaveLength(0)

    diagnosticsDeferred.resolve(diagnosticsResponse)

    const turnCards = await screen.findAllByText(/entries fired/)
    expect(turnCards).toHaveLength(8)
    expect(
      screen.queryByText("Loading lorebook activity…")
    ).not.toBeInTheDocument()
    expect(
      screen.getByText("Showing 8 of 120 turns with diagnostics.")
    ).toBeInTheDocument()
  })
})
