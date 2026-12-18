// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, screen, act, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"

import { PlaygroundChat } from "../PlaygroundChat"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"

const queryState = vi.hoisted(() => ({
  chatModels: [] as any[],
  chatModelsFetched: true,
  providersStatus: undefined as
    | undefined
    | { any_configured: boolean; providers: any[] }
}))

const useMessageOptionState = vi.hoisted(() => ({
  value: {
    messages: [],
    setMessages: vi.fn(),
    streaming: false,
    isProcessing: false,
    regenerateLastMessage: vi.fn(),
    isSearchingInternet: false,
    editMessage: vi.fn(),
    deleteMessage: vi.fn(),
    toggleMessagePinned: vi.fn(),
    ttsEnabled: false,
    onSubmit: vi.fn(),
    actionInfo: null,
    messageSteeringMode: "none",
    setMessageSteeringMode: vi.fn(),
    messageSteeringForceNarrate: false,
    setMessageSteeringForceNarrate: vi.fn(),
    clearMessageSteering: vi.fn(),
    createChatBranch: vi.fn(),
    createCompareBranch: vi.fn(),
    temporaryChat: false,
    serverChatId: "chat-1",
    serverChatCharacterId: null,
    serverChatLoadState: "failed",
    serverChatLoadError: "Failed to load conversation.",
    serverChatLoadRecovery: null as string | null,
    stopStreamingRequest: vi.fn(),
    isEmbedding: false,
    compareMode: false,
    compareFeatureEnabled: false,
    compareSelectionByCluster: {},
    setCompareSelectionForCluster: vi.fn(),
    compareActiveModelsByCluster: {},
    setCompareActiveModelsForCluster: vi.fn(),
    setCompareSelectedModels: vi.fn(),
    historyId: "history-1",
    setSelectedModel: vi.fn(),
    setCompareMode: vi.fn(),
    sendPerModelReply: vi.fn(),
    compareCanonicalByCluster: {},
    setCompareCanonicalForCluster: vi.fn(),
    compareContinuationModeByCluster: {},
    setCompareContinuationModeForCluster: vi.fn(),
    setCompareParentForHistory: vi.fn(),
    compareSplitChats: {},
    setCompareSplitChat: vi.fn(),
    compareMaxModels: 3
  }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValue?: string | { defaultValue?: string }) => (typeof defaultValue === "string" ? defaultValue : defaultValue?.defaultValue) || key
  })
}))

vi.mock("@tanstack/react-query", async (original) => {
  const actual = await original<typeof import("@tanstack/react-query")>()
  const queryClient = new actual.QueryClient()
  return {
    ...actual,
    useQueryClient: () => queryClient,
    useQuery: ({ queryKey }: { queryKey?: unknown[] }) => {
      const key = Array.isArray(queryKey) ? queryKey[0] : undefined
      if (key === "playground:chatModels") {
        return {
          data: queryState.chatModels,
          isFetched: queryState.chatModelsFetched,
          isSuccess: queryState.chatModelsFetched,
          isFetching: !queryState.chatModelsFetched,
          isError: false,
          refetch: vi.fn()
        }
      }
      if (key === "playground:providersStatus") {
        return {
          data: queryState.providersStatus,
          refetch: vi.fn()
        }
      }
      return { data: [] }
    }
  }
})

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string) => [key === "chatUserDisplayName" ? "" : false, vi.fn()]
}))

vi.mock("@/hooks/useConnectionState", () => ({
  useIsConnected: () => true
}))

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => useMessageOptionState.value
}))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({
    success: vi.fn(),
    error: vi.fn(),
    info: vi.fn(),
    warning: vi.fn()
  })
}))

vi.mock("@/hooks/chat/useChatSettingsRecord", () => ({
  useChatSettingsRecord: () => ({ settings: null, updateSettings: vi.fn() })
}))

vi.mock("../PlaygroundEmpty", () => ({
  PlaygroundEmpty: () => <div data-testid="playground-empty" />
}))

vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: () => null
}))

beforeEach(() => {
  vi.clearAllMocks()
  queryState.chatModels = []
  queryState.chatModelsFetched = true
  queryState.providersStatus = undefined
  useMessageOptionState.value = {
    ...useMessageOptionState.value,
    messages: [],
    serverChatId: "chat-1",
    serverChatLoadState: "failed",
    serverChatLoadError: "Failed to load conversation."
  }
  Object.assign(useMessageOptionState.value, {
    selectedAssistant: null,
    serverChatAssistantKind: null,
    serverChatAssistantId: null,
    serverChatCharacterId: null,
    serverChatMetaLoaded: false,
    effectiveAssistantState: {
      mode: "plain",
      kind: null,
      id: null,
      displayName: null,
      avatarUrl: null,
      systemPromptSnapshot: null,
      source: "none"
    }
  })
})

describe("PlaygroundChat selected server chat load state", () => {
  it("uses the tighter empty-state top spacing when no messages are present", () => {
    queryState.chatModels = [
      {
        api_name: "ollama",
        model: "gemma3:1b",
        provider: "ollama",
        is_configured: true
      }
    ]
    queryState.providersStatus = {
      any_configured: true,
      providers: [{ name: "ollama", configured: true, requires_api_key: false }]
    }
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatLoadState: "idle",
      serverChatLoadError: null
    }

    render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )

    const emptyState = screen.getByTestId("playground-empty")
    expect(emptyState.parentElement).toHaveClass("mt-1", "sm:mt-4")
    expect(emptyState.parentElement).not.toHaveClass("mt-8")
    expect(emptyState.parentElement?.parentElement).toHaveClass("pt-1", "sm:pt-8")
    expect(emptyState.parentElement?.parentElement).not.toHaveClass("pt-16")
  })

  it("omits the starter deck when the parent chat surface disallows it", () => {
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatLoadState: "idle",
      serverChatLoadError: null
    }

    render(<PlaygroundChat showStarterDeck={false} />)

    expect(screen.queryByTestId("playground-empty")).not.toBeInTheDocument()
  })

  it("shows a selected-chat load failure state instead of the empty state", () => {
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatLoadState: "failed",
      serverChatLoadError: "Failed to load conversation."
    }

    render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )

    expect(screen.getByText("Failed to load conversation.")).toBeInTheDocument()
    expect(screen.queryByTestId("playground-empty")).not.toBeInTheDocument()
  })

  it("explains a failed chat load in plain words, with Retry and the raw request detail tucked away (CS-06)", () => {
    const rawError =
      "Internal Server Error (GET /api/v1/chats/d64f6a52-aaaa/messages?scope_type=global&include_deleted=false&limit=200&offset=0)"
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatId: "chat-1",
      serverChatLoadState: "failed",
      serverChatLoadError: rawError,
      serverChatLoadRecovery: "Wait a moment and try again."
    }
    useStoreMessageOption.setState({
      serverChatId: "chat-1",
      serverChatLoadState: "failed",
      serverChatLoadError: rawError,
      serverChatLoadRecovery: "Wait a moment and try again."
    })
    usePlaygroundSessionStore.setState({ serverChatSelectionIntent: null })
    const openSidebar = vi.fn()
    window.addEventListener("tldw:open-chat-sidebar", openSidebar)

    render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )

    const panel = screen.getByRole("alert")
    expect(panel).toHaveClass("text-body", "border-danger/30", "bg-danger/5")
    expect(panel).toHaveTextContent("Could not load this chat.")
    expect(panel).toHaveTextContent("Wait a moment and try again.")
    const details = within(panel).getByText("Technical details").closest("details")
    expect(details).toHaveClass("text-caption")
    expect(details).not.toHaveAttribute("open")
    expect(within(details as HTMLElement).getByText(rawError)).toHaveClass("font-mono")

    const openAnother = within(panel).getByRole("button", { name: "Open another chat" })
    expect(within(openAnother).getByText("Open another chat")).toHaveClass("text-body")
    fireEvent.click(openAnother)
    expect(openSidebar).toHaveBeenCalledTimes(1)
    window.removeEventListener("tldw:open-chat-sidebar", openSidebar)

    const retry = within(panel).getByRole("button", { name: "Retry" })
    expect(retry).toHaveClass("bg-primary", "text-primary-foreground")
    expect(within(retry).getByText("Retry")).toHaveClass("text-body")
    fireEvent.click(retry)
    expect(
      usePlaygroundSessionStore.getState().serverChatSelectionIntent?.chatId
    ).toBe("chat-1")
    expect(useStoreMessageOption.getState().serverChatLoadState).toBe("loading")
    expect(useStoreMessageOption.getState().serverChatLoadError).toBeNull()
    expect(useStoreMessageOption.getState().serverChatLoadRecovery).toBeNull()
  })

  it("does not show the no-provider setup banner when usable chat models are present", () => {
    queryState.chatModels = [
      {
        api_name: "ollama",
        model: "gemma3:1b",
        provider: "ollama",
        is_configured: true
      }
    ]
    queryState.providersStatus = {
      any_configured: false,
      providers: [{ name: "ollama", configured: true, requires_api_key: false }]
    }
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatLoadState: "idle",
      serverChatLoadError: null
    }

    render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )

    expect(
      screen.queryByText("No LLM provider configured")
    ).not.toBeInTheDocument()
    expect(screen.getByTestId("playground-empty")).toBeInTheDocument()
  })

  it("does not show the no-provider setup banner when the model catalog marks a local model usable", () => {
    queryState.chatModels = [
      {
        api_name: "ollama",
        model: "gemma3:1b",
        provider: "ollama",
        is_configured: true,
        provider_is_configured: true
      }
    ]
    queryState.providersStatus = {
      any_configured: false,
      providers: []
    }
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatLoadState: "idle",
      serverChatLoadError: null
    }

    render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )

    expect(
      screen.queryByText("No LLM provider configured")
    ).not.toBeInTheDocument()
    expect(screen.getByTestId("playground-empty")).toBeInTheDocument()
  })

  it("treats null chat model responses as empty instead of crashing readiness", () => {
    queryState.chatModels = null as any
    queryState.providersStatus = {
      any_configured: true,
      providers: [{ name: "openai", configured: true, requires_api_key: true }]
    }
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatLoadState: "idle",
      serverChatLoadError: null
    }

    render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )

    expect(screen.getByRole("link", { name: "Prepare character cards" })).toHaveAttribute("href", "/characters")
    expect(screen.getByText("No AI models available")).toBeInTheDocument()
  })

  it("shows the no-provider setup banner when catalog rows are provider-unconfigured", () => {
    queryState.chatModels = [
      {
        api_name: "openai",
        model: "tldw:gpt-4o",
        provider: "openai"
      }
    ]
    queryState.providersStatus = {
      any_configured: false,
      providers: [{ name: "openai", configured: false, requires_api_key: true }]
    }
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatLoadState: "idle",
      serverChatLoadError: null
    }

    render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )

    expect(screen.getByText("No LLM provider configured")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Open Settings" })).toHaveAttribute(
      "href",
      "/settings/tldw"
    )
    expect(screen.getByRole("button", { name: "Refresh" })).toBeInTheDocument()
    expect(screen.queryByTestId("playground-empty")).not.toBeInTheDocument()
  })

  it("keeps model setup recovery primary when no usable models are available", () => {
    queryState.chatModels = []
    queryState.providersStatus = {
      any_configured: true,
      providers: [{ name: "openai", configured: true, requires_api_key: true }]
    }
    useMessageOptionState.value = {
      ...useMessageOptionState.value,
      serverChatLoadState: "idle",
      serverChatLoadError: null
    }

    render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )

    expect(screen.getByText("No AI models available")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "refresh models" })
    ).toBeInTheDocument()
    expect(screen.queryByTestId("playground-empty")).not.toBeInTheDocument()
  })
})
afterEach(() => { vi.useRealTimers() })

it("UAT355: a plain chat does not gain a greeting picker from a cross-tab mirror", async () => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] })
  Object.assign(useMessageOptionState.value, {
    historyId: null,
    serverChatId: null,
    serverChatAssistantKind: null,
    serverChatAssistantId: null,
    serverChatCharacterId: null,
    serverChatMetaLoaded: false,
    serverChatLoadState: "idle",
    serverChatLoadError: null,
    selectedAssistant: null,
    effectiveAssistantState: {
      mode: "plain",
      kind: null,
      id: null,
      displayName: null,
      avatarUrl: null,
      systemPromptSnapshot: null,
      source: "none"
    }
  })
  const view = render(
    <MemoryRouter>
      <PlaygroundChat />
    </MemoryRouter>
  )
  Object.assign(useMessageOptionState.value, {
    selectedAssistant: {
      kind: "character",
      id: "foreign-robot",
      name: "Foreign Robot",
      greeting: "Foreign greeting",
      system_prompt: "Foreign prompt"
    }
  })
  view.rerender(
    <MemoryRouter>
      <PlaygroundChat />
    </MemoryRouter>
  )
  await act(async () => {
    await vi.advanceTimersByTimeAsync(70)
  })
  expect
    .soft(screen.queryAllByText("Foreign greeting", { exact: true }))
    .toEqual([])
  expect.soft(screen.queryByText("Include greeting in context")).toBeNull()
  view.unmount()
})
it.each([null, "owned-chat"])(
  "UAT355: leaves owned Character greeting controls with the composer for chat %s",
  async (chatId) => {
    const selection = {
      kind: "character",
      id: "owned",
      name: "Owned Character",
      greeting: "Owned greeting",
      metadata: { selectionMode: "tracked" }
    }
    Object.assign(useMessageOptionState.value, {
      historyId: null,
      serverChatId: chatId,
      serverChatAssistantKind: chatId ? "character" : null,
      serverChatAssistantId: chatId ? "owned" : null,
      serverChatCharacterId: chatId ? "owned" : null,
      serverChatMetaLoaded: !!chatId,
      serverChatLoadState: "idle",
      serverChatLoadError: null,
      selectedAssistant: selection,
      effectiveAssistantState: {
        mode: "tracked_character",
        kind: "character",
        id: "owned",
        displayName: "Owned Character",
        avatarUrl: null,
        systemPromptSnapshot: null,
        source: "tracked"
      }
    })
    const view = render(
      <MemoryRouter>
        <PlaygroundChat />
      </MemoryRouter>
    )
    try {
      await act(async () => {})
      expect(screen.queryAllByText("Owned greeting", { exact: true })).toEqual(
        []
      )
      expect(
        screen.queryByRole("button", { name: "Start with this greeting" })
      ).not.toBeInTheDocument()
    } finally {
      view.unmount()
    }
  }
)
