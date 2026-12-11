import { StrictMode } from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ConnectionPhase } from "@/types/connection"
import type { Message as StoreMessage } from "@/store/option/types"
import { ChatPane } from "../ChatPane"
import { WORKSPACE_SOURCE_DRAG_TYPE } from "../drag-source"

const hoistedMocks = vi.hoisted(() => ({
  setSelectedModel: vi.fn(),
  fetchChatModels: vi.fn(),
  getModels: vi.fn(),
  setFavoriteModels: vi.fn(),
  setModelSortMode: vi.fn()
}))

const mockCheckConnectionOnce = vi.fn()
const mockSaveWorkspaceChatSession = vi.fn()
const mockGetWorkspaceChatSession = vi.fn()
const mockFocusSourceById = vi.fn()
const mockFocusSourceByMediaId = vi.fn()
const mockCaptureToCurrentNote = vi.fn()
const mockSetSelectedSourceIds = vi.fn()
const mockClearChatFocusTarget = vi.fn()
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
const mockCreateChatBranch = vi.fn()
const mockMessageInfo = vi.fn()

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
  sources: [] as Array<{
    id: string
    mediaId: number
    title: string
    type: "pdf" | "video" | "audio" | "website" | "document" | "text"
    status?: "processing" | "ready" | "error"
    addedAt?: Date
    url?: string
  }>,
  selectedSourceIds: [] as string[],
  getSelectedSources: () =>
    [] as Array<{ id: string; title: string; mediaId?: number; type?: string }>,
  getSelectedMediaIds: () => [] as number[],
  setSelectedSourceIds: mockSetSelectedSourceIds,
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

const deriveSelectedSources = () =>
  getWorkspaceSources().filter((source) =>
    workspaceStoreState.selectedSourceIds.includes(source.id)
  )

const deriveSelectedMediaIds = () =>
  deriveSelectedSources()
    .map((source) => source.mediaId)
    .filter((mediaId): mediaId is number => Number.isFinite(mediaId))

const getWorkspaceSources = () =>
  workspaceStoreState.sources.map((source) => ({
    status: "ready" as const,
    ...source
  }))

const messageOptionState = {
  messages: [] as StoreMessage[],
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
  createChatBranch: mockCreateChatBranch,
  historyId: null as string | null,
  setHistoryId: mockSetHistoryId,
  serverChatId: null as string | null,
  setServerChatId: mockSetServerChatId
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
  ) =>
    selector({
      ...workspaceStoreState,
      sources: getWorkspaceSources()
    })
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
      setSelectedModel: (model: string | null) => void
      selectedModel: string | null
    }) => unknown
  ) =>
    selector({
      setRagMediaIds: vi.fn(),
      setChatMode: vi.fn(),
      setFileRetrievalEnabled: vi.fn(),
      ragTopK: 8,
      setRagTopK: vi.fn(),
      ragAdvancedOptions: {},
      setRagAdvancedOptions: vi.fn(),
      setSelectedModel: hoistedMocks.setSelectedModel,
      selectedModel: messageOptionStoreState.selectedModel
    })
}))

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => ({
    ...messageOptionState,
    selectedModel: messageOptionStoreState.selectedModel,
    setSelectedModel: hoistedMocks.setSelectedModel,
    selectedModelIsLoading: false
  })
}))

vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: ({
    message,
    onSourceClick,
    sources,
    onSwipePrev,
    onSwipeNext,
    onNewBranch,
    currentMessageIndex,
    messageId
  }: {
    message: string
    onSourceClick?: (source: any) => void
    sources?: any[]
    onSwipePrev?: (messageId: string) => void
    onSwipeNext?: (messageId: string) => void
    onNewBranch?: (messageIndex: number) => void
    currentMessageIndex?: number
    messageId?: string
  }) => (
    <div data-testid="playground-message">
      <div>{message}</div>
      {sources && sources.length > 0 && (
        <button
          type="button"
          onClick={() => onSourceClick?.(sources[0])}
          aria-label="Open citation"
        >
          Open citation
        </button>
      )}
      {onSwipePrev && (
        <button
          type="button"
          onClick={() => {
            if (messageId) onSwipePrev(messageId)
          }}
          aria-label="Variant previous"
        >
          Variant previous
        </button>
      )}
      {onSwipeNext && (
        <button
          type="button"
          onClick={() => {
            if (messageId) onSwipeNext(messageId)
          }}
          aria-label="Variant next"
        >
          Variant next
        </button>
      )}
      {onNewBranch && (
        <button
          type="button"
          onClick={() => {
            if (typeof currentMessageIndex === "number") {
              onNewBranch(currentMessageIndex)
            }
          }}
          aria-label="Create branch"
        >
          Create branch
        </button>
      )}
    </div>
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
  tldwClient: {
    getModels: hoistedMocks.getModels,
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
  fetchChatModels: hoistedMocks.fetchChatModels
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, defaultValue: unknown) => {
    const initialValue =
      key === "favoriteChatModels"
        ? ["tldw:openai/gpt-4o"]
        : key === "modelSelectSortMode"
          ? "favorites"
          : defaultValue
    const setter =
      key === "favoriteChatModels"
        ? hoistedMocks.setFavoriteModels
        : key === "modelSelectSortMode"
          ? hoistedMocks.setModelSortMode
          : vi.fn()
    return [initialValue, setter, { isLoading: false }] as const
  }
}))

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  return {
    ...actual,
    message: {
      useMessage: () => [
        {
          info: mockMessageInfo,
          error: vi.fn(),
          success: vi.fn(),
          warning: vi.fn(),
          open: vi.fn(),
          destroy: vi.fn()
        },
        <></>
      ]
    }
  }
})

function renderChatPaneNode(onOpenCitationSource?: (sourceId: string, excerpt?: string) => void) {
  return (
    <MemoryRouter>
      <ChatPane onOpenCitationSource={onOpenCitationSource} />
    </MemoryRouter>
  )
}

function renderChatPane(onOpenCitationSource?: (sourceId: string, excerpt?: string) => void) {
  return render(renderChatPaneNode(onOpenCitationSource))
}

describe("ChatPane Stage 2 citation traceability and retrieval transparency", () => {
  beforeEach(() => {
    vi.clearAllMocks()

    connectionStoreState.state.phase = ConnectionPhase.CONNECTED
    connectionStoreState.state.isChecking = false
    connectionStoreState.state.lastError = null

    workspaceStoreState.workspaceId = "workspace-a"
    workspaceStoreState.workspaceChatReferenceId = "workspace-a"
    workspaceStoreState.sources = []
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.getSelectedSources = deriveSelectedSources
    workspaceStoreState.getSelectedMediaIds = deriveSelectedMediaIds
    workspaceStoreState.chatFocusTarget = null

    messageOptionStoreState.selectedModel = "ollama:gemma3:1b"
    mockFocusSourceById.mockReturnValue(true)
    mockFocusSourceByMediaId.mockReturnValue(true)
    mockSetSelectedSourceIds.mockReset()
    mockSetSelectedSourceIds.mockImplementation((ids: string[]) => {
      workspaceStoreState.selectedSourceIds = [...ids]
    })
    mockGetWorkspaceChatSession.mockReturnValue(null)
    hoistedMocks.setSelectedModel.mockReset()
    hoistedMocks.setFavoriteModels.mockReset()
    hoistedMocks.setModelSortMode.mockReset()
    hoistedMocks.fetchChatModels.mockResolvedValue([])
    hoistedMocks.getModels.mockResolvedValue([])

    messageOptionState.messages = []
    messageOptionState.history = []
    messageOptionState.historyId = null
    messageOptionState.serverChatId = null
    messageOptionState.streaming = false
    messageOptionState.isProcessing = false
    mockOnSubmit.mockResolvedValue(undefined)
  })

  it("shows +N more source summary and expands on click", () => {
    workspaceStoreState.selectedSourceIds = [
      "s1",
      "s2",
      "s3",
      "s4",
      "s5",
      "s6",
      "s7"
    ]
    workspaceStoreState.getSelectedSources = () =>
      workspaceStoreState.selectedSourceIds.map((id, index) => ({
        id,
        title: `Source ${index + 1}`
      }))

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    const moreButton = screen.getByRole("button", {
      name: "Show more sources"
    })
    expect(moreButton.textContent).toContain("+2")

    fireEvent.click(moreButton)
    expect(screen.getByRole("button", { name: "Show fewer sources" })).toBeInTheDocument()
  })

  it("routes citation clicks to media-id source focus action", () => {
    workspaceStoreState.sources = [
      {
        id: "source-42",
        mediaId: 42,
        title: "Primary Source",
        type: "pdf"
      }
    ]
    messageOptionState.messages = [
      {
        id: "bot-1",
        isBot: true,
        name: "Assistant",
        message: "Here is a grounded answer",
        sources: [
          {
            name: "Primary Source",
            content: "Observation at the stop.",
            metadata: { media_id: 42 }
          }
        ]
      }
    ]

    const openPreview = vi.fn()
    renderChatPane(openPreview)
    fireEvent.click(screen.getByRole("button", { name: "Open citation" }))

    expect(openPreview).toHaveBeenCalledWith("source-42", "Observation at the stop.")
    expect(mockFocusSourceByMediaId).toHaveBeenCalledWith(42)
    expect(mockFocusSourceById).not.toHaveBeenCalled()
  })

  it("keeps a historical citation from opening a replacement with the same title and URL", () => {
    mockFocusSourceByMediaId.mockReturnValue(false)
    const url = "https://example.test/report"
    workspaceStoreState.sources = [
      { id: "replacement", mediaId: 101, title: "Report", type: "pdf", url }
    ]
    messageOptionState.messages = [
      {
        id: "historical-answer",
        isBot: true,
        name: "Assistant",
        message: "A historical answer",
        sources: [
          { name: "Report", content: "Original passage", url, metadata: { media_id: 42 } }
        ]
      }
    ]

    const openPreview = vi.fn()
    renderChatPane(openPreview)
    fireEvent.click(screen.getByRole("button", { name: "Open citation" }))

    expect(openPreview).not.toHaveBeenCalled()
    expect(mockFocusSourceById).not.toHaveBeenCalled()
  })

  it("falls back to title-based source matching when citation media id is missing", () => {
    mockFocusSourceByMediaId.mockReturnValue(false)
    workspaceStoreState.sources = [
      {
        id: "source-alpha",
        mediaId: 101,
        title: "Alpha Source",
        type: "pdf"
      }
    ]
    messageOptionState.messages = [
      {
        id: "bot-2",
        isBot: true,
        name: "Assistant",
        message: "Citation by title",
        sources: [{ name: "Alpha Source" }]
      }
    ]

    const openPreview = vi.fn()
    renderChatPane(openPreview)
    fireEvent.click(screen.getByRole("button", { name: "Open citation" }))

    expect(openPreview).toHaveBeenCalledWith("source-alpha", undefined)
    expect(mockFocusSourceById).toHaveBeenCalledWith("source-alpha")
  })

  it("shows retrieval diagnostics from generation metadata", () => {
    messageOptionState.messages = [
      {
        id: "bot-3",
        isBot: true,
        name: "Assistant",
        message: "Diagnostics response",
        sources: [
          { name: "Doc A", metadata: { media_id: 10, score: 0.71 } },
          { name: "Doc B", metadata: { media_id: 11, score: 0.68 } },
          { name: "Doc C", metadata: { media_id: 12, score: 0.66 } },
          { name: "Doc D", metadata: { media_id: 13, score: 0.65 } }
        ],
        generationInfo: {
          retrieval: {
            chunks_retrieved: 4,
            source_count: 4,
            avg_relevance_score: 0.87
          },
          usage: {
            prompt_tokens: 120,
            completion_tokens: 240,
            total_tokens: 360,
            total_cost_usd: 0.012
          },
          faithfulness: {
            score: 0.91
          }
        }
      }
    ]

    renderChatPane()

    expect(screen.getByText("Retrieval info")).toBeInTheDocument()
    expect(screen.getByText(/Chunks retrieved/i)).toBeInTheDocument()
    expect(screen.getByText(/Sources used/i)).toBeInTheDocument()
    expect(screen.getByText(/Source list/i)).toBeInTheDocument()
    expect(screen.getByText(/Avg relevance score/i)).toBeInTheDocument()
    expect(screen.getByText(/120 prompt \+ 240 completion = 360 tokens/i)).toBeInTheDocument()
    expect(screen.getByText("$0.012")).toBeInTheDocument()
    expect(screen.getByText(/Faithfulness score/i)).toBeInTheDocument()
    expect(screen.getByText(/Confidence/i)).toBeInTheDocument()
    expect(screen.getByText("High")).toBeInTheDocument()
    expect(screen.getByText(/Doc A, Doc B, Doc C \+1 more/)).toBeInTheDocument()
  })

  it("renders chat model selector options and updates selected model", async () => {
    hoistedMocks.getModels.mockRejectedValue(new Error("legacy models unused"))
    hoistedMocks.fetchChatModels.mockResolvedValue([
      {
        model: "tldw:openai/gpt-4o",
        name: "tldw:openai/gpt-4o",
        nickname: "GPT-4o",
        provider: "openai"
      },
      {
        model: "tldw:anthropic/claude-3-5-sonnet",
        name: "tldw:anthropic/claude-3-5-sonnet",
        nickname: "Claude 3.5 Sonnet",
        provider: "anthropic"
      }
    ])

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    await waitFor(() => {
      expect(hoistedMocks.fetchChatModels).toHaveBeenCalledWith({
        returnEmpty: true
      })
    })
    expect(hoistedMocks.getModels).not.toHaveBeenCalled()

    const modelSelector = await screen.findByTestId("model-selector")
    expect(modelSelector.closest("label")).toBeNull()
    fireEvent.click(modelSelector)

    expect(
      await screen.findByPlaceholderText("Search models")
    ).toBeInTheDocument()
    expect(await screen.findByText("GPT-4o")).toBeInTheDocument()
    fireEvent.click(await screen.findByText("Claude 3.5 Sonnet"))

    expect(hoistedMocks.setSelectedModel).toHaveBeenCalledWith(
      "anthropic:anthropic/claude-3-5-sonnet"
    )
  })

  it("uses the chat model selector menu with favorites and search", async () => {
    hoistedMocks.getModels.mockRejectedValue(new Error("legacy models unused"))
    hoistedMocks.fetchChatModels.mockResolvedValue([
      {
        model: "tldw:openai/gpt-4o",
        name: "tldw:openai/gpt-4o",
        nickname: "GPT-4o",
        provider: "openai",
        details: {
          capabilities: ["vision", "tools", "streaming"],
          price_hint: "$5/$15"
        }
      },
      {
        model: "tldw:anthropic/claude-3-5-sonnet",
        name: "tldw:anthropic/claude-3-5-sonnet",
        nickname: "Claude 3.5 Sonnet",
        provider: "anthropic"
      }
    ])

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    await waitFor(() => {
      expect(hoistedMocks.fetchChatModels).toHaveBeenCalledWith({
        returnEmpty: true
      })
    })

    const modelSelector = await screen.findByTestId("model-selector")
    fireEvent.click(modelSelector)

    expect(
      await screen.findByPlaceholderText("Search models")
    ).toBeInTheDocument()
    expect(await screen.findByText("GPT-4o")).toBeInTheDocument()
    expect(screen.getAllByText("Favorites").length).toBeGreaterThan(0)
    expect(
      screen.getByRole("button", { name: "Remove from favorites" })
    ).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Remove from favorites" }))
    expect(hoistedMocks.setFavoriteModels).toHaveBeenCalledWith(
      expect.any(Function)
    )

    fireEvent.click(screen.getByText("Claude 3.5 Sonnet"))
    expect(hoistedMocks.setSelectedModel).toHaveBeenCalledWith(
      "anthropic:anthropic/claude-3-5-sonnet"
    )
  })

  it.each([false, true])("shows loading until the startup catalog settles (StrictMode=%s)", async (strict) => {
    let resolveModels!: (models: Array<{ model: string; provider: string }>) => void
    const pendingModels = new Promise<Array<{ model: string; provider: string }>>(resolve => {
      resolveModels = resolve
    })
    hoistedMocks.fetchChatModels.mockReturnValue(pendingModels)

    render(strict ? <StrictMode>{renderChatPaneNode()}</StrictMode> : renderChatPaneNode())
    fireEvent.click(screen.getByTestId("model-selector"))

    expect(await screen.findByTestId("model-loading")).toBeInTheDocument()
    expect(screen.queryByText("No models available. Connect your server in Settings.")).not.toBeInTheDocument()

    await act(async () => resolveModels([{ model: "deepseek-flash", provider: "deepseek" }]))
    expect(await screen.findByText("deepseek-flash")).toBeInTheDocument()
    expect(screen.queryByTestId("model-loading")).not.toBeInTheDocument()
  })

  it.each(["empty", "failed"])("shows loading during an empty catalog refresh until it settles %s", async (outcome) => {
    let resolveModels!: (models: []) => void
    let rejectModels!: (error: Error) => void
    const pendingModels = new Promise<[]>((resolve, reject) => {
      resolveModels = resolve
      rejectModels = reject
    })
    hoistedMocks.fetchChatModels.mockResolvedValueOnce([]).mockReturnValue(pendingModels)

    renderChatPane()
    await act(async () => {})
    fireEvent.click(screen.getByTestId("model-selector"))

    expect(await screen.findByTestId("model-loading")).toBeInTheDocument()
    expect(screen.queryByText("No models available. Connect your server in Settings.")).not.toBeInTheDocument()

    await act(async () => {
      if (outcome === "empty") resolveModels([])
      else rejectModels(new Error("Model discovery unavailable"))
    })
    expect(await screen.findByText("No models available. Connect your server in Settings.")).toBeInTheDocument()
    expect(screen.queryByTestId("model-loading")).not.toBeInTheDocument()
  })

  it("retains the settled startup catalog through StrictMode effect replay", async () => {
    const models = [{ model: "deepseek-flash", provider: "deepseek" }]
    hoistedMocks.fetchChatModels.mockImplementation((options) =>
      options?.forceRefresh ? new Promise(() => {}) : Promise.resolve(models)
    )

    render(<StrictMode>{renderChatPaneNode()}</StrictMode>)
    await act(async () => {})
    fireEvent.click(screen.getByTestId("model-selector"))

    expect(await screen.findByText("deepseek-flash")).toBeInTheDocument()
  })

  it("keeps the model selector usable with settings fallback when no models load", async () => {
    hoistedMocks.getModels.mockRejectedValue(new Error("legacy models unused"))
    hoistedMocks.fetchChatModels.mockResolvedValue([])

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    await waitFor(() => {
      expect(hoistedMocks.fetchChatModels).toHaveBeenCalledWith({
        returnEmpty: true
      })
    })

    const modelSelector = screen.getByTestId("model-selector")
    expect(modelSelector).not.toBeDisabled()
    fireEvent.click(modelSelector)

    expect(
      await screen.findByText("No models available. Connect your server in Settings.")
    ).toBeInTheDocument()
    expect(screen.getByText("Open model settings")).toBeInTheDocument()
  })

  it("retries chat model loading when the selector opens after an empty startup load", async () => {
    hoistedMocks.getModels.mockRejectedValue(new Error("legacy models unused"))
    hoistedMocks.fetchChatModels
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          model: "tldw:openai/gpt-4o",
          name: "tldw:openai/gpt-4o",
          nickname: "GPT-4o",
          provider: "openai"
        }
      ])

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Response settings" }))

    await waitFor(() => {
      expect(hoistedMocks.fetchChatModels).toHaveBeenCalledWith({
        returnEmpty: true
      })
    })

    fireEvent.click(await screen.findByTestId("model-selector"))

    await waitFor(() => {
      expect(hoistedMocks.fetchChatModels).toHaveBeenCalledWith({
        returnEmpty: true,
        forceRefresh: true
      })
    })
    expect(await screen.findByText("GPT-4o")).toBeInTheDocument()
  })

  it("handles partial retrieval metadata by inferring diagnostics from sources", () => {
    messageOptionState.messages = [
      {
        id: "bot-4",
        isBot: true,
        name: "Assistant",
        message: "Partial diagnostics response",
        sources: [
          { name: "Doc A", metadata: { score: 0.5 } },
          { name: "Doc B", metadata: { score: 0.7 } }
        ]
      }
    ]

    renderChatPane()

    expect(screen.getByText("Retrieval info")).toBeInTheDocument()
    expect(screen.getByText("0.600")).toBeInTheDocument()
  })

  it("shows token and cost diagnostics when usage metadata is present without retrieval fields", () => {
    messageOptionState.messages = [
      {
        id: "bot-usage-only",
        isBot: true,
        name: "Assistant",
        message: "Usage only response",
        sources: [],
        generationInfo: {
          usage: {
            prompt_tokens: 30,
            completion_tokens: 70,
            total_cost_usd: 0.006
          }
        }
      }
    ]

    renderChatPane()

    expect(screen.getByText("Retrieval info")).toBeInTheDocument()
    expect(screen.getByText(/30 prompt \+ 70 completion = 100 tokens/i)).toBeInTheDocument()
    expect(screen.getByText("$0.0060")).toBeInTheDocument()
  })

  it("normalizes percent-style faithfulness scores and marks low confidence", () => {
    messageOptionState.messages = [
      {
        id: "bot-4b",
        isBot: true,
        name: "Assistant",
        message: "Percent style confidence",
        sources: [{ name: "Doc X", metadata: { score: 0.21 } }],
        generationInfo: {
          faithfulness_score: 35
        }
      }
    ]

    renderChatPane()

    expect(screen.getByText("0.350")).toBeInTheDocument()
    expect(screen.getByText("Low")).toBeInTheDocument()
  })

  it("scopes chat to dropped source and seeds a prompt template", () => {
    workspaceStoreState.sources = [
      {
        id: "source-drag",
        mediaId: 77,
        title: "Dragged Source",
        type: "pdf"
      }
    ]

    renderChatPane()

    const dropZone = screen.getByTestId("chat-drop-zone")
    const dataTransfer = {
      types: [WORKSPACE_SOURCE_DRAG_TYPE],
      getData: (type: string) =>
        type === WORKSPACE_SOURCE_DRAG_TYPE
          ? JSON.stringify({
              sourceId: "source-drag",
              mediaId: 77,
              title: "Dragged Source",
              type: "pdf"
            })
          : "",
      dropEffect: ""
    }

    fireEvent.dragOver(dropZone, { dataTransfer })
    fireEvent.drop(dropZone, { dataTransfer })

    expect(mockSetSelectedSourceIds).toHaveBeenCalledWith(["source-drag"])
    const input = screen.getByPlaceholderText(
      "Ask about your sources..."
    ) as HTMLTextAreaElement
    expect(input.value).toContain("Dragged Source")
    expect(
      screen.getByRole("button", { name: "Restore previous selection" })
    ).toBeInTheDocument()
    expect(mockMessageInfo).toHaveBeenCalled()
  })

  it("restores previous source selection with explicit restore action", () => {
    workspaceStoreState.selectedSourceIds = ["source-a", "source-b"]
    workspaceStoreState.sources = [
      {
        id: "source-a",
        mediaId: 71,
        title: "Source A",
        type: "pdf"
      },
      {
        id: "source-b",
        mediaId: 72,
        title: "Source B",
        type: "pdf"
      },
      {
        id: "source-drag",
        mediaId: 77,
        title: "Dragged Source",
        type: "pdf"
      }
    ]

    renderChatPane()

    const dropZone = screen.getByTestId("chat-drop-zone")
    const dataTransfer = {
      types: [WORKSPACE_SOURCE_DRAG_TYPE],
      getData: (type: string) =>
        type === WORKSPACE_SOURCE_DRAG_TYPE
          ? JSON.stringify({
              sourceId: "source-drag",
              mediaId: 77,
              title: "Dragged Source",
              type: "pdf"
            })
          : "",
      dropEffect: ""
    }

    fireEvent.dragOver(dropZone, { dataTransfer })
    fireEvent.drop(dropZone, { dataTransfer })
    fireEvent.click(
      screen.getByRole("button", { name: "Restore previous selection" })
    )

    expect(mockSetSelectedSourceIds).toHaveBeenNthCalledWith(1, ["source-drag"])
    expect(mockSetSelectedSourceIds).toHaveBeenNthCalledWith(2, [
      "source-a",
      "source-b"
    ])
  })

  it("auto-restores previous source selection after sending with temporary scope", async () => {
    workspaceStoreState.selectedSourceIds = ["source-a", "source-b"]
    workspaceStoreState.sources = [
      {
        id: "source-a",
        mediaId: 71,
        title: "Source A",
        type: "pdf"
      },
      {
        id: "source-b",
        mediaId: 72,
        title: "Source B",
        type: "pdf"
      },
      {
        id: "source-drag",
        mediaId: 77,
        title: "Dragged Source",
        type: "pdf"
      }
    ]
    workspaceStoreState.getSelectedSources = () => [
      {
        id: "source-a",
        mediaId: 71,
        title: "Source A",
        type: "pdf"
      },
      {
        id: "source-b",
        mediaId: 72,
        title: "Source B",
        type: "pdf"
      }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [71, 72]
    messageOptionState.messages = [
      {
        id: "m1",
        isBot: true,
        name: "Assistant",
        message: "Previous response",
        sources: []
      }
    ]

    renderChatPane()

    const dropZone = screen.getByTestId("chat-drop-zone")
    const dataTransfer = {
      types: [WORKSPACE_SOURCE_DRAG_TYPE],
      getData: (type: string) =>
        type === WORKSPACE_SOURCE_DRAG_TYPE
          ? JSON.stringify({
              sourceId: "source-drag",
              mediaId: 77,
              title: "Dragged Source",
              type: "pdf"
            })
          : "",
      dropEffect: ""
    }

    fireEvent.dragOver(dropZone, { dataTransfer })
    fireEvent.drop(dropZone, { dataTransfer })

    const input = screen.getByPlaceholderText("Ask about your sources...")
    fireEvent.change(input, { target: { value: "Question scoped to dropped source" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => {
      expect(mockOnSubmit).toHaveBeenCalledWith({
        message: "Question scoped to dropped source",
        ragQuery: "Question scoped to dropped source",
        image: ""
      })
    })

    await waitFor(() => {
      expect(mockSetSelectedSourceIds).toHaveBeenLastCalledWith([
        "source-a",
        "source-b"
      ])
    })

    expect(mockMessageInfo).not.toHaveBeenCalledWith(
      expect.objectContaining({
        key: "research-workspace:source-context-warning"
      })
    )
  })

  it("shows a context change warning when sources are deselected mid-thread", () => {
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "Source 1",
        type: "pdf"
      },
      {
        id: "source-2",
        mediaId: 102,
        title: "Source 2",
        type: "pdf"
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-1", "source-2"]
    messageOptionState.messages = [
      {
        id: "m1",
        isBot: true,
        name: "Assistant",
        message: "Earlier answer",
        sources: []
      }
    ]

    const { rerender } = renderChatPane()

    workspaceStoreState.selectedSourceIds = ["source-1"]
    rerender(renderChatPaneNode())

    expect(mockMessageInfo).toHaveBeenCalledWith(
      expect.objectContaining({
        key: "research-workspace:source-context-warning"
      })
    )
  })

  it("routes message branch actions to createChatBranch", () => {
    messageOptionState.messages = [
      {
        id: "bot-branch",
        isBot: true,
        name: "Assistant",
        message: "Branch me",
        sources: []
      }
    ]

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Create branch" }))

    expect(mockCreateChatBranch).toHaveBeenCalledWith("bot-branch")
  })

  it("preserves the clicked comparison row model and cluster", () => {
    messageOptionState.messages = [{id: "compare-reply", isBot: true, name: "Assistant", message: "Choice", sources: [], messageType: "compare:reply", clusterId: "cluster", modelId: "provider:model"}]
    renderChatPane()
    fireEvent.click(screen.getByRole("button", {name: "Create branch"}))
    expect(mockCreateChatBranch).toHaveBeenCalledWith("compare-reply", {model_id: "provider:model", cluster_id: "cluster"})
  })

  it("does not fork a rendered row without a canonical ID", () => {
    messageOptionState.messages = [{id: "", isBot: true, name: "Assistant", message: "Missing", sources: []}]
    renderChatPane()
    fireEvent.click(screen.getByRole("button", {name: "Create branch"}))
    expect(mockCreateChatBranch).not.toHaveBeenCalled()
  })

  it("switches assistant variants using swipe handlers", () => {
    messageOptionState.messages = [
      {
        id: "bot-variant",
        isBot: true,
        name: "Assistant",
        message: "Variant A",
        sources: [],
        variants: [
          { id: "variant-a", message: "Variant A", sources: [] },
          { id: "variant-b", message: "Variant B", sources: [] }
        ],
        activeVariantIndex: 0
      }
    ]

    renderChatPane()
    fireEvent.click(screen.getByRole("button", { name: "Variant next" }))

    const updater = mockSetMessages.mock.calls.at(-1)?.[0]
    expect(typeof updater).toBe("function")
    if (typeof updater === "function") {
      const updatedMessages = updater(messageOptionState.messages)
      expect(updatedMessages[0]?.activeVariantIndex).toBe(1)
      expect(updatedMessages[0]?.message).toBe("Variant B")
    }
  })
})
