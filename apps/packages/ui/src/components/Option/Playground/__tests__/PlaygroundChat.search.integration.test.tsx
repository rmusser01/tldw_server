// @vitest-environment jsdom
import React from "react"
import { AnnounceContext } from "@/hooks/useAnnounce"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { PlaygroundChat } from "../PlaygroundChat"

const useMessageOptionState = vi.hoisted(() => ({
  value: {
    messages: [
      {
        id: "m-user",
        role: "user",
        isBot: false,
        name: "You",
        message: "Find this in search"
      },
      {
        id: "m-assistant",
        role: "assistant",
        isBot: true,
        name: "Model",
        message: "Assistant response for search highlighting"
      }
    ],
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
    t: (
      key: string,
      fallback?: string | ({ defaultValue?: string } & Record<string, unknown>),
      values?: Record<string, unknown>
    ) => {
      const template = typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
      const args = typeof fallback === "string" ? values : fallback
      return template.replace(/\{\{(\w+)\}\}/g, (match, name) => String(args?.[name] ?? match))
    }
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

vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [null]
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
    searchQuery?: string
    searchMatch?: "active" | "match" | null
  }) => (
    <div
      data-testid="playground-message-mock"
      data-search-query={props.searchQuery || ""}
      data-search-match={props.searchMatch || ""}
    >
      {props.message}
    </div>
  )
}))

it("pauses automatic scrolling when the reader navigates the Chat transcript with the keyboard", () => {
  const pauseAutoScroll = vi.fn()
  render(<PlaygroundChat onNavigateTranscript={pauseAutoScroll} />)

  const log = screen.getByRole("log", { name: "Chat messages" })
  log.focus()
  fireEvent.keyDown(log, { altKey: true, key: "ArrowUp" })

  const lastTurn = within(log).getAllByRole("group").at(-1)
  expect(lastTurn).toHaveTextContent("Assistant response for search highlighting")
  expect(lastTurn).toHaveFocus()
  expect(pauseAutoScroll).toHaveBeenCalledOnce()
})

it("moves between Chat turns across a compaction summary without counting it as a turn", () => {
  const clearCompaction = vi.fn()
  render(<PlaygroundChat
    compactionBoundary={{
      boundaryMessageId: "m-user",
      archivedCount: 1,
      summaryText: "Earlier conversation summary"
    }}
    onClearCompactionBoundary={clearCompaction}
  />)

  const log = screen.getByRole("log", { name: "Chat messages" })
  const groups = within(log).getAllByRole("group")
  const first = groups[0]
  const last = groups.at(-1)!
  log.focus()
  fireEvent.keyDown(log, { altKey: true, key: "ArrowDown" })
  expect(first).toHaveFocus()
  fireEvent.keyDown(first, { altKey: true, key: "ArrowDown" })
  expect(last).toHaveFocus()
  expect(last).toHaveAccessibleName("Chat item 2 of 2")
  fireEvent.keyDown(last, { altKey: true, key: "ArrowUp" })
  expect(first).toHaveFocus()

  const summary = within(log).getByRole("region", { name: "Chat summary" })
  fireEvent.click(within(summary).getByRole("button", { name: "Summary of 1 earlier message" }))
  expect(within(summary).getByText("Earlier conversation summary")).toBeInTheDocument()
  fireEvent.click(within(summary).getByRole("button", { name: "Clear summary" }))
  expect(clearCompaction).toHaveBeenCalledOnce()
})

it.each([false, true])("only announces confirmed summary removal in the same chat (switch=%s)", (switchChat) => {
  const announce = vi.fn()
  const clear = vi.fn()
  const boundary = { boundaryMessageId: "m-user", archivedCount: 1, summaryText: "Earlier" }
  const chat = (visible: boolean) => (
    <AnnounceContext.Provider value={announce}>
      <PlaygroundChat compactionBoundary={visible ? boundary : null} onClearCompactionBoundary={clear} />
    </AnnounceContext.Provider>
  )
  const { rerender } = render(chat(false))
  rerender(chat(true))
  const button = screen.getByRole("button", { name: "Clear summary" })
  button.focus()
  fireEvent.click(button)
  expect(clear).toHaveBeenCalledOnce()
  expect(announce).not.toHaveBeenCalled()
  const previousId = useMessageOptionState.value.serverChatId
  try {
    if (switchChat) useMessageOptionState.value.serverChatId = "chat-2"
    rerender(chat(false))
    rerender(chat(false))
    if (switchChat) expect(announce).not.toHaveBeenCalled()
    else {
      expect(screen.getByRole("log")).toHaveFocus()
      expect(announce).toHaveBeenCalledExactlyOnceWith("Chat summary cleared.")
    }
  } finally {
    useMessageOptionState.value.serverChatId = previousId
  }
})

describe("PlaygroundChat search integration", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("passes search query and active match metadata to message cards", () => {
    render(
      <PlaygroundChat
        searchQuery="search"
        matchedMessageIndices={new Set([1])}
        activeSearchMessageIndex={1}
      />
    )

    const cards = screen.getAllByTestId("playground-message-mock")
    expect(cards).toHaveLength(2)
    expect(cards[0]).toHaveAttribute("data-search-query", "search")
    expect(cards[0]).toHaveAttribute("data-search-match", "")
    expect(cards[1]).toHaveAttribute("data-search-query", "search")
    expect(cards[1]).toHaveAttribute("data-search-match", "active")
  })
})
