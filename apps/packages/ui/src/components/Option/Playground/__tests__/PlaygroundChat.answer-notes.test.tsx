// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { PageAssistContext } from "@/context"
import { PlaygroundChat } from "../PlaygroundChat"

const useMessageOptionState = vi.hoisted(() => ({
  value: {
    messages: [] as any[],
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
    serverChatId: null as string | null,
    serverChatCharacterId: null as string | null,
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
    compareMaxModels: 3,
    selectedAssistant: null as unknown,
    webSearch: false,
    chatMode: "normal"
  }
}))

vi.mock("@/hooks/chat/useHistorySelection", async (original) => ({
  ...(await original<typeof import("@/hooks/chat/useHistorySelection")>()),
  useHistorySelectionContext: () => null
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValue?: string) => defaultValue || key
  })
}))

vi.mock("@tanstack/react-query", async (original) => {
  const actual = await original<typeof import("@tanstack/react-query")>()
  const queryClient = new actual.QueryClient()
  return {
    ...actual,
    useQueryClient: () => queryClient,
    useQuery: () => ({ data: [] })
  }
})

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: () => [false]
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

vi.mock("@/components/Common/ChatGreetingPicker", () => ({
  ChatGreetingPicker: () => <div data-testid="chat-greeting-picker" />
}))

vi.mock("./PlaygroundEmpty", () => ({
  PlaygroundEmpty: () => <div data-testid="playground-empty" />
}))

vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: (props: {
    message: string
    isBot: boolean
    showAnswerNotes?: boolean
    regenerateDisabledReason?: string | null
    onRetryWithWebSearch?: () => void
  }) => (
    <div
      data-testid="playground-message-mock"
      data-notes={String(Boolean(props.showAnswerNotes))}
      data-regenerate-blocked={props.isBot ? props.regenerateDisabledReason ?? "" : ""}>
      {props.message}
      {props.onRetryWithWebSearch && (
        <button type="button" onClick={props.onRetryWithWebSearch}>Retry with search</button>
      )}
    </div>
  )
}))

const failed = { webSearchFailed: true }

const renderChat = (overrides: Record<string, unknown> = {}) => {
  Object.assign(useMessageOptionState.value, {
    streaming: false,
    isProcessing: false,
    webSearch: false,
    chatMode: "normal",
    messages: [
      { id: "u1", role: "user", isBot: false, name: "You", message: "Earlier question" },
      { id: "a1", role: "assistant", isBot: true, name: "Assistant", message: "Earlier answer", metadataExtra: failed },
      { id: "u2", role: "user", isBot: false, name: "You", message: "What changed this week?" },
      { id: "a2", role: "assistant", isBot: true, name: "Assistant", message: "An answer", metadataExtra: failed }
    ],
    ...overrides
  })
  render(
    <PageAssistContext.Provider
      value={{ controller: null, setController: vi.fn(), embeddingController: null, setEmbeddingController: vi.fn() }}>
      <PlaygroundChat />
    </PageAssistContext.Provider>
  )
  return screen.getAllByTestId("playground-message-mock")
}

// Stage 4, Task 21: /chat answers say what happened; a failed search can be retried as a new question.
describe("PlaygroundChat answer notes", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("asks the question again with web search from Retry", () => {
    const rows = renderChat()
    expect(rows.map((row) => row.getAttribute("data-notes"))).toEqual(["true", "true", "true", "true"])
    const retry = screen.getAllByRole("button", { name: "Retry with search" })
    expect(retry).toHaveLength(1)
    fireEvent.click(retry[0])
    expect(useMessageOptionState.value.onSubmit).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        message: "What changed this week?",
        image: "",
        requestOverrides: expect.objectContaining({ webSearch: true })
      })
    )
  })

  // Final review: a retry must ask the same question, image included, and only where it can search.
  it("retries an image question with its image", () => {
    renderChat({
      messages: [
        { id: "u1", role: "user", isBot: false, name: "You", message: "What is in this photo?", images: ["data:image/png;base64,AAAA"] },
        { id: "a1", role: "assistant", isBot: true, name: "Assistant", message: "An answer", metadataExtra: failed }
      ]
    })
    fireEvent.click(screen.getByRole("button", { name: "Retry with search" }))
    expect(useMessageOptionState.value.onSubmit).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ message: "What is in this photo?", image: "data:image/png;base64,AAAA" })
    )
  })

  it("offers no retry while answers come only from sources", () => {
    renderChat({ chatMode: "rag" })
    expect(screen.queryByRole("button", { name: "Retry with search" })).toBeNull()
  })

  it("says why Regenerate is unavailable while web search is on", () => {
    const blocked = "Turn web search off to regenerate. Regenerating can't search the web."
    const rows = renderChat({ webSearch: true })
    expect(rows.map((row) => row.getAttribute("data-regenerate-blocked"))).toEqual(["", blocked, "", blocked])
  })

  it("leaves Regenerate alone while web search is off", () => {
    const rows = renderChat({ webSearch: false })
    expect(rows.map((row) => row.getAttribute("data-regenerate-blocked"))).toEqual(["", "", "", ""])
  })
})
