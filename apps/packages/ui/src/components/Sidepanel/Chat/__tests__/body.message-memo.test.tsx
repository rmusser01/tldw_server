// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { PageAssistContext } from "@/context"
import { SidePanelChatMain } from "../SidePanelChatMain"
import { SidePanelBody } from "../body"

// Per-row render counts for the memoized row spy, keyed by messageId.
const rowRenderCounts = vi.hoisted(() => new Map<string, number>())
const virtualWindow = vi.hoisted(() => ({
  indexes: null as number[] | null,
  observeParent: vi.fn(),
  scrollToIndex: vi.fn()
}))
const sidepanelMessageState = vi.hoisted(() => ({
  value: {
    messages: [] as any[],
    setMessages: vi.fn(),
    setHistory: vi.fn(),
    streaming: false,
    isProcessing: false,
    regenerateLastMessage: vi.fn(),
    editMessage: vi.fn(),
    deleteMessage: vi.fn(),
    isSearchingInternet: false,
    createChatBranch: vi.fn(),
    historyId: "history-1",
    temporaryChat: false,
    stopStreamingRequest: vi.fn(),
    serverChatId: null as string | null,
    isEmbedding: false
  }
}))

// Production's useMessage re-creates its action callbacks every render
// (deleteMessage's useCallback closes over the current `messages` snapshot;
// editMessage is a per-render factory product). The mock therefore hands
// body.tsx NEW deleteMessage/editMessage identities on every useMessage()
// call, so the row-memo contract below must hold under that per-render
// churn — not just for identity-stable mocks.
vi.mock("~/hooks/useMessage", () => ({
  useMessage: () => ({
    ...sidepanelMessageState.value,
    deleteMessage: vi.fn(),
    editMessage: vi.fn()
  })
}))

// Memoized row spy standing in for the real PlaygroundMessage: default
// shallow prop equality, the same contract the real React.memo boundary
// (with its comparator) enforces for the props body.tsx passes.
vi.mock("~/components/Common/Playground/Message", () => ({
  PlaygroundMessage: React.memo(function PlaygroundMessageSpy(props: {
    messageId?: string
    isStreaming: boolean
    isPending?: boolean
    message: string
  }) {
    const key = props.messageId ?? "unknown"
    rowRenderCounts.set(key, (rowRenderCounts.get(key) ?? 0) + 1)
    return (
      <article
        data-testid="sidepanel-row"
        tabIndex={0}
        data-is-streaming={props.isStreaming ? "true" : "false"}
        data-is-pending={props.isPending ? "true" : "false"}
      >
        {props.message}
      </article>
    )
  })
}))

vi.mock("@tanstack/react-virtual", async (importOriginal) => ({
  ...await importOriginal<typeof import("@tanstack/react-virtual")>(),
  useVirtualizer: ({ count, getScrollElement, getItemKey, rangeExtractor }: {
    count: number
    getScrollElement: () => HTMLElement | null
    getItemKey: (index: number) => string | number
    rangeExtractor?: (range: { startIndex: number; endIndex: number; overscan: number; count: number }) => number[]
  }) => ({
    getTotalSize: () => count * 120,
    getVirtualItems: () => {
      virtualWindow.observeParent(getScrollElement())
      const visible = virtualWindow.indexes ?? Array.from({ length: count }, (_, index) => index)
      const indexes = visible.length && rangeExtractor
        ? rangeExtractor({ startIndex: visible[0], endIndex: visible[visible.length - 1], overscan: 0, count })
        : visible
      return indexes.map((index) => ({
        index,
        key: getItemKey(index),
        start: index * 120
      }))
    },
    measureElement: vi.fn(),
    scrollToIndex: virtualWindow.scrollToIndex
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) =>
    React.useState(defaultValue)
}))

vi.mock("@/store/webui", () => ({
  useWebUI: () => ({ ttsEnabled: false })
}))

vi.mock("@/store/ui-mode", () => ({
  useUiModeStore: (selector: (state: { mode: string }) => unknown) =>
    selector({ mode: "pro" })
}))

vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [null]
}))

vi.mock("@/store/option", () => {
  // Dev's body.tsx routes Stop-button focus through useExplicitStopFocus,
  // which reads the draft snapshot via useStoreMessageOption.getState() (and
  // subscribes on stop); the memo harness keeps those inert.
  const optionState = {
    serverChatCharacterId: null,
    isLoading: false,
    streaming: false,
    isProcessing: false,
    chatDraftAddress: null,
    temporaryChat: false
  }
  return {
    useStoreMessageOption: Object.assign(
      (selector: (state: Record<string, unknown>) => unknown) =>
        selector(optionState),
      {
        getState: () => optionState,
        subscribe: () => () => {}
      }
    )
  }
})

vi.mock("@/components/Common/ChatGreetingPicker", () => ({
  ChatGreetingPicker: () => null
}))

vi.mock("../empty", () => ({
  EmptySidePanel: () => <div data-testid="empty-sidepanel" />
}))

vi.mock("@/db/dexie/helpers", () => ({
  generateID: () => "generated-id"
}))

const buildMessages = (count: number) =>
  Array.from({ length: count }, (_unused, index) => ({
    id: `msg-${index}`,
    isBot: index % 2 === 1,
    role: index % 2 === 1 ? "assistant" : "user",
    name: index % 2 === 1 ? "Assistant" : "User",
    message:
      index === count - 1
        ? "final assistant reply"
        : `message content ${index}`,
    messageType: undefined,
    serverMessageId: null
  }))

// Stage 1 semantics: a streaming flush replaces only the last message's
// entry; every other message object keeps referential identity.
const replaceLastMessage = (
  messages: any[],
  message: string
) => {
  const next = messages.slice()
  next[next.length - 1] = { ...next[next.length - 1], message }
  return next
}

const countRowsRendered = () =>
  Array.from(rowRenderCounts.values()).filter((count) => count > 0).length

describe("SidePanelBody pending reply (G19)", () => {
  const renderWithRequest = (controller: AbortController, lastMessage = "▋") => {
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      streaming: false,
      isProcessing: false,
      messages: replaceLastMessage(buildMessages(4), lastMessage)
    }
    const context = {
      controller,
      setController: vi.fn(),
      embeddingController: null,
      setEmbeddingController: vi.fn()
    }
    render(
      <PageAssistContext.Provider value={context}>
        <SidePanelBody />
      </PageAssistContext.Provider>
    )
    return screen
      .getAllByTestId("sidepanel-row")
      .map((row) => row.getAttribute("data-is-pending"))
  }

  it("marks only the last reply as pending while a request is in flight before streaming", () => {
    expect(renderWithRequest(new AbortController())).toEqual(["false", "false", "false", "true"])
  })

  it("does not mark the previous finished reply while the request is still being prepared", () => {
    // The controller is set before the pipeline adds the "▋" placeholder, and a
    // queued "Send after this reply" starts with the finished answer still last.
    expect(renderWithRequest(new AbortController(), "final assistant reply")).toEqual([
      "false",
      "false",
      "false",
      "false"
    ])
  })

  it("stops marking the reply as pending once the request is stopped", () => {
    const stopped = new AbortController()
    stopped.abort()
    expect(renderWithRequest(stopped)).toEqual(["false", "false", "false", "false"])
  })
})

describe("SidePanelBody row memoization (WP-02/WP-03/WP-09)", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    rowRenderCounts.clear()
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      messages: [],
      streaming: false,
      isProcessing: false
    }
  })

  it("a stream start plus token flush re-renders only the last row, not the other 49", () => {
    const initialMessages = buildMessages(50)
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      messages: initialMessages
    }

    const { rerender } = render(<SidePanelBody />)

    expect(screen.getAllByTestId("sidepanel-row")).toHaveLength(50)
    expect(countRowsRendered()).toBe(50)

    rowRenderCounts.clear()

    // Stream start: `streaming` flips true and the last message entry is
    // replaced with the first partial chunk.
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      streaming: true,
      messages: replaceLastMessage(initialMessages, "partial ")
    }
    rerender(<SidePanelBody />)

    // Guard: the last row DID re-render...
    expect(rowRenderCounts.get("msg-49")).toBe(1)
    // ...and no sibling row re-rendered.
    for (let index = 0; index < 49; index += 1) {
      expect(rowRenderCounts.get(`msg-${index}`) ?? 0).toBe(0)
    }

    rowRenderCounts.clear()

    // Token flush while streaming: only the last row's text changes.
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      messages: replaceLastMessage(initialMessages, "partial streamed text")
    }
    rerender(<SidePanelBody />)

    expect(rowRenderCounts.get("msg-49")).toBe(1)
    for (let index = 0; index < 49; index += 1) {
      expect(rowRenderCounts.get(`msg-${index}`) ?? 0).toBe(0)
    }
    expect(screen.getByText("partial streamed text")).toBeInTheDocument()
  })

  it("keeps sibling rows memo-stable when the hook re-creates delete/edit identities per render", () => {
    const initialMessages = buildMessages(50)
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      streaming: true,
      messages: initialMessages
    }

    const { rerender } = render(<SidePanelBody />)

    expect(screen.getAllByTestId("sidepanel-row")).toHaveLength(50)
    rowRenderCounts.clear()

    // Token flush: the useMessage mock hands body.tsx NEW deleteMessage and
    // editMessage identities on this render (production re-creates both per
    // streaming flush). Sibling rows must still not re-render — row props
    // must not depend on hook callback identity.
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      messages: replaceLastMessage(initialMessages, "next token")
    }
    rerender(<SidePanelBody />)

    expect(rowRenderCounts.get("msg-49")).toBe(1)
    for (let index = 0; index < 49; index += 1) {
      expect(rowRenderCounts.get(`msg-${index}`) ?? 0).toBe(0)
    }
    expect(screen.getByText("next token")).toBeInTheDocument()
  })

  it("narrows isStreaming so only the last row receives isStreaming=true while streaming", () => {
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      streaming: true,
      messages: buildMessages(6)
    }

    render(<SidePanelBody />)

    const rows = screen.getAllByTestId("sidepanel-row")
    expect(rows).toHaveLength(6)
    expect(
      rows.filter((row) => row.getAttribute("data-is-streaming") === "true")
    ).toHaveLength(1)
    // The streaming row is the last one.
    expect(rows[5]).toHaveAttribute("data-is-streaming", "true")
    for (let index = 0; index < 5; index += 1) {
      expect(rows[index]).toHaveAttribute("data-is-streaming", "false")
    }
  })

  it("clears the streaming flag on every row once streaming ends", () => {
    const messages = buildMessages(4)
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      streaming: true,
      messages
    }

    const { rerender } = render(<SidePanelBody />)

    expect(
      screen
        .getAllByTestId("sidepanel-row")
        .filter((row) => row.getAttribute("data-is-streaming") === "true")
    ).toHaveLength(1)

    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      streaming: false
    }
    rerender(<SidePanelBody />)

    expect(
      screen
        .getAllByTestId("sidepanel-row")
        .filter((row) => row.getAttribute("data-is-streaming") === "true")
    ).toHaveLength(0)
  })
})

// AX-11: one polite log that holds only the messages, busy while a reply
// streams; the finished reply's completion is announced beside it.
describe("SidePanelBody transcript log (AX-11)", () => {
  const renderBody = (state: { messages: any[]; streaming: boolean; isProcessing?: boolean }) => {
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      isProcessing: false,
      ...state
    }
    const context = {
      controller: null,
      setController: vi.fn(),
      embeddingController: null,
      setEmbeddingController: vi.fn()
    }
    render(
      <PageAssistContext.Provider value={context as any}>
        <SidePanelBody />
      </PageAssistContext.Provider>
    )
  }

  it("has one polite log of the messages, busy while a reply streams", () => {
    renderBody({ messages: buildMessages(3), streaming: true })
    const logs = screen.getAllByRole("log")
    expect(logs).toHaveLength(1)
    const [log] = logs
    expect(log).toHaveAccessibleName("Chat messages")
    expect(log).toHaveAttribute("aria-live", "polite")
    expect(log).toHaveAttribute("aria-relevant", "additions")
    expect(log).toHaveAttribute("aria-busy", "true")
    expect(within(log).getAllByTestId("sidepanel-row")).toHaveLength(3)
    expect(log).not.toContainElement(screen.getByTestId("chat-reply-announcer"))
  })

  it("keeps the log busy until processing finishes after streaming", () => {
    renderBody({ messages: buildMessages(4), streaming: false, isProcessing: true })
    expect(screen.getByRole("log")).toHaveAttribute("aria-busy", "true")
  })

  it("is busy while a request waits for its first token (AX-11)", () => {
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      streaming: false,
      isProcessing: false,
      messages: replaceLastMessage(buildMessages(4), "▋")
    }
    render(
      <PageAssistContext.Provider
        value={{ controller: new AbortController(), setController: vi.fn(), embeddingController: null, setEmbeddingController: vi.fn() } as any}
      >
        <SidePanelBody />
      </PageAssistContext.Provider>
    )
    expect(screen.getByRole("log", { name: "Chat messages" })).toHaveAttribute("aria-busy", "true")
  })

  it("is not busy once the reply settles, and keeps the empty state out of the log", () => {
    renderBody({ messages: [], streaming: false })
    const log = screen.getByRole("log", { name: "Chat messages" })
    expect(log).not.toHaveAttribute("aria-busy")
    expect(log).not.toContainElement(screen.getByTestId("empty-sidepanel"))
  })
})

describe("SidePanelBody keyboard reading (N23)", () => {
  const renderTranscript = () => {
    const parent = React.createRef<HTMLDivElement>()
    sidepanelMessageState.value = {
      ...sidepanelMessageState.value,
      serverChatId: "chat-1",
      streaming: false,
      isProcessing: false,
      messages: buildMessages(4)
    }
    const onTranscriptNavigate = vi.fn()
    const context = {
      controller: null,
      setController: vi.fn(),
      embeddingController: null,
      setEmbeddingController: vi.fn()
    }
    const view = () => (
      <PageAssistContext.Provider value={context}>
        <SidePanelChatMain sidebarOverlayOpen={false}>
          <div ref={parent} data-testid="scroll-parent">
            <SidePanelBody scrollParentRef={parent} onTranscriptNavigate={onTranscriptNavigate} />
          </div>
        </SidePanelChatMain>
        <textarea aria-label="Chat composer" />
      </PageAssistContext.Provider>
    )
    const { rerender } = render(view())
    return { onTranscriptNavigate, rerenderTranscript: () => rerender(view()) }
  }

  beforeEach(() => {
    virtualWindow.scrollToIndex.mockClear()
  })

  afterEach(() => {
    virtualWindow.indexes = null
    sidepanelMessageState.value.serverChatId = null
  })

  it("subscribes to the scroll parent without a later message update", () => {
    renderTranscript()
    expect(virtualWindow.observeParent).toHaveBeenLastCalledWith(screen.getByTestId("scroll-parent"))
  })

  it("leaves Alt+Arrow available after clearing the transcript", () => {
    const { rerenderTranscript } = renderTranscript()
    expect(screen.getByRole("link", { name: "Skip to messages" })).toBeInTheDocument()
    sidepanelMessageState.value = { ...sidepanelMessageState.value, messages: [] }
    rerenderTranscript()
    const log = screen.getByRole("log", { name: "Chat messages" })
    expect(screen.queryByRole("link", { name: "Skip to messages" })).toBeNull()
    expect(log).not.toHaveAttribute("aria-keyshortcuts")
    expect(fireEvent.keyDown(log, { altKey: true, key: "ArrowUp" })).toBe(true)
  })

  it("advertises the shortcuts and focuses the next or previous message", () => {
    const { onTranscriptNavigate } = renderTranscript()
    const log = screen.getByRole("log", { name: "Chat messages" })
    const [first, second] = within(log).getAllByRole("article")

    expect(log).toHaveAttribute("aria-keyshortcuts", "Alt+ArrowUp Alt+ArrowDown")
    const link = screen.getByRole("link", { name: "Skip to messages" })
    expect(link).toHaveAttribute("href", "#" + log.id)
    const url = location.href
    fireEvent.click(link)
    expect(location.href).toBe(url)
    expect(log).toHaveFocus()
    expect(fireEvent.keyDown(log, { key: "ArrowDown", altKey: true, keyCode: 229 })).toBe(true)
    expect(log).toHaveFocus()
    fireEvent.keyDown(log, { key: "ArrowDown", altKey: true })
    expect(first).toHaveFocus()
    fireEvent.keyDown(first, { key: "ArrowDown", altKey: true })
    expect(second).toHaveFocus()
    fireEvent.keyDown(second, { key: "ArrowUp", altKey: true })
    expect(first).toHaveFocus()
    fireEvent.keyDown(first, { key: "ArrowUp", altKey: true })
    expect(first).toHaveFocus()
    expect(onTranscriptNavigate).toHaveBeenCalledTimes(3)
  })

  it("leaves the shortcut available inside a message editor", () => {
    const { onTranscriptNavigate } = renderTranscript()
    const [first] = screen.getAllByRole("article")
    const editor = document.createElement("textarea")
    first.append(editor)
    editor.focus()

    expect(fireEvent.keyDown(editor, { key: "ArrowDown", altKey: true })).toBe(true)
    expect(editor).toHaveFocus()
    expect(onTranscriptNavigate).not.toHaveBeenCalled()
  })

  it("keeps the offscreen reply until its completion cue clears", () => {
    vi.useFakeTimers()
    try {
      virtualWindow.indexes = [0]
      const { rerenderTranscript } = renderTranscript()
      const first = screen.getByRole("article")
      first.focus()
      sidepanelMessageState.value.streaming = true
      rerenderTranscript()
      const reply = screen.getByText("final assistant reply")
      expect(screen.getAllByRole("article")).toHaveLength(2)
      sidepanelMessageState.value.streaming = false
      rerenderTranscript()
      expect(screen.getByText("final assistant reply")).toBe(reply)
      act(() => vi.advanceTimersByTime(2500))
      expect(reply).not.toBeInTheDocument()
      expect(first).toHaveFocus()
      expect(virtualWindow.scrollToIndex).not.toHaveBeenCalled()
    } finally {
      vi.useRealTimers()
    }
  })

  it("does not retain an offscreen reply in another chat with the same row IDs", () => {
    virtualWindow.indexes = [0]
    const { rerenderTranscript } = renderTranscript()
    sidepanelMessageState.value.streaming = true
    rerenderTranscript()
    expect(screen.getAllByRole("article")).toHaveLength(2)
    sidepanelMessageState.value = { ...sidepanelMessageState.value, streaming: false, serverChatId: "chat-2" }
    rerenderTranscript()
    expect(screen.getAllByRole("article")).toHaveLength(1)
    expect(screen.queryByText("final assistant reply")).toBeNull()
  })

  it("retains a focused message while scrolling and lets the next shortcut return to the reading position", () => {
    virtualWindow.indexes = [0]
    const { rerenderTranscript } = renderTranscript()
    const first = screen.getByRole("article")
    first.focus()
    virtualWindow.indexes = [3]
    rerenderTranscript()
    expect(first).toHaveFocus()
    expect(screen.getAllByRole("article")).toHaveLength(2)
    fireEvent.keyDown(first, { key: "ArrowDown", altKey: true })
    expect(virtualWindow.scrollToIndex).toHaveBeenCalledWith(1, { align: "center" })
    virtualWindow.indexes = [1]
    rerenderTranscript()
    expect(screen.getByText("message content 1")).toHaveFocus()
    rerenderTranscript()
    expect(first).not.toBeInTheDocument()
  })

  it("releases a focused control when another chat reuses the same row IDs", () => {
    virtualWindow.indexes = [0]
    const { rerenderTranscript } = renderTranscript()
    const action = document.createElement("button")
    screen.getByRole("article").append(action)
    action.focus()
    virtualWindow.indexes = [3]
    rerenderTranscript()
    expect(action).toHaveFocus()
    sidepanelMessageState.value = { ...sidepanelMessageState.value, serverChatId: "chat-2" }
    rerenderTranscript()
    expect(action).not.toBeInTheDocument()
    expect(screen.getAllByRole("article")).toHaveLength(1)
  })

  it("scrolls to an offscreen message and focuses it when the virtual window mounts it", () => {
    virtualWindow.indexes = [1]
    const { rerenderTranscript } = renderTranscript()
    const origin = screen.getByRole("article")
    origin.focus()

    fireEvent.keyDown(origin, { key: "ArrowDown", altKey: true })
    expect(virtualWindow.scrollToIndex).toHaveBeenCalledWith(2, { align: "center" })

    virtualWindow.indexes = [2, 3]
    rerenderTranscript()
    expect(screen.getByText("message content 2")).toHaveFocus()
  })

  it.each(["the composer takes focus", "another chat opens"])(
    "retires deferred focus when %s",
    (destination) => {
      virtualWindow.indexes = [0]
      const { rerenderTranscript } = renderTranscript()
      const origin = screen.getByRole("article")
      origin.focus()
      fireEvent.keyDown(origin, { key: "ArrowDown", altKey: true })
      expect(virtualWindow.scrollToIndex).toHaveBeenCalledWith(1, { align: "center" })

      const composer = screen.getByRole("textbox", { name: "Chat composer" })
      if (destination === "the composer takes focus") {
        composer.focus()
      } else {
        sidepanelMessageState.value = { ...sidepanelMessageState.value, serverChatId: "chat-2" }
      }
      virtualWindow.indexes = [1]
      rerenderTranscript()

      expect(screen.getByRole("article")).not.toHaveFocus()
      if (destination === "the composer takes focus") expect(composer).toHaveFocus()
    }
  )
})
