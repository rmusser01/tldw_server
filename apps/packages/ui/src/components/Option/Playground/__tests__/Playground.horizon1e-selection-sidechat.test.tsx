// @vitest-environment jsdom
import React from "react"
const announce = vi.hoisted(() => vi.fn())
vi.mock("@/hooks/useAnnounce", () => ({ useAnnounce: () => announce }))
vi.mock("antd", () => ({ message: { error: vi.fn() } }))
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor
} from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  TranscriptSelectionPill,
  formatQuotedMarkdown,
  type TranscriptSelectionPayload
} from "../TranscriptSelectionPill"
import { PlaygroundSelectionSideChat } from "../PlaygroundSelectionSideChat"
import { useStoreMessageOption } from "@/store/option"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : typeof defaultValueOrOptions === "object" &&
            defaultValueOrOptions !== null &&
            "defaultValue" in defaultValueOrOptions
          ? String(
              (defaultValueOrOptions as { defaultValue?: unknown })
                .defaultValue || key
            )
          : key
  })
}))

vi.mock("@/utils/resolve-api-provider", () => ({
  parseProviderQualifiedModelSelection: (id: string) => ({ modelId: id }),
  resolveApiProviderForModel: vi.fn(async () => "openai")
}))

vi.mock("@/services/chat-account-boundary", () => ({
  watchChatAccountChanges: () => () => {}
}))

describe("Horizon 1.5: Transcript Selection Pill & Ephemeral Selection Side-Chat", () => {
  beforeEach(() => {
    useStoreMessageOption.setState({
      messages: [],
      history: []
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    announce.mockClear()
    cleanup()
    window.getSelection()?.removeAllRanges()
  })

  it("formats multiline excerpts into Markdown blockquotes cleanly", () => {
    expect(formatQuotedMarkdown("Line one\nLine two")).toBe(
      "> Line one\n> Line two"
    )
  })

  it("shows floating 3-action pill for selections inside [data-message-body='true'] and dispatches Quote, Save to Note, and Ask side-chat", () => {
    const onSaveToNote = vi.fn()
    const onAskSideChat = vi.fn()
    const dispatched: CustomEvent[] = []
    const listener = (e: Event) => dispatched.push(e as CustomEvent)
    window.addEventListener("tldw:set-composer-message", listener)

    const Harness = () => {
      const ref = React.useRef<HTMLDivElement | null>(null)
      return (
        <div ref={ref}>
          <div data-testid="outside-prose">Not a message body</div>
          <div
            data-testid="transcript-container"
            data-message-body="true"
            data-message-id="msg-42"
            data-server-message-id="srv-42"
            data-message-role="assistant"
          >
            Architecture decisions should remain explicit and reversible.
          </div>
          <TranscriptSelectionPill
            containerRef={ref}
            onSaveToNote={onSaveToNote}
            onAskSideChat={onAskSideChat}
          />
        </div>
      )
    }

    render(<Harness />)

    // Selecting outside [data-message-body="true"] must NOT open the pill
    const outsideNode = screen.getByTestId("outside-prose").firstChild!
    const outsideRange = document.createRange()
    outsideRange.setStart(outsideNode, 0)
    outsideRange.setEnd(outsideNode, 10)
    outsideRange.getBoundingClientRect = () =>
      ({ top: 50, left: 50, right: 120, bottom: 70, width: 70, height: 20, x: 50, y: 50, toJSON: () => ({}) }) as DOMRect
    const sel = window.getSelection()!
    sel.removeAllRanges()
    sel.addRange(outsideRange)
    act(() => {
      fireEvent.mouseUp(screen.getByTestId("outside-prose"))
    })
    expect(screen.queryByTestId("transcript-selection-pill")).not.toBeInTheDocument()

    const textNode = screen.getByTestId("transcript-container").firstChild!
    const range = document.createRange()
    range.setStart(textNode, 0)
    range.setEnd(textNode, 22) // "Architecture decisions"
    range.getBoundingClientRect = () =>
      ({
        top: 20,
        left: 272,
        right: 312,
        bottom: 40,
        width: 40,
        height: 20,
        x: 272,
        y: 20,
        toJSON: () => ({})
      }) as DOMRect

    sel.removeAllRanges()
    sel.addRange(range)

    const viewportWidth = vi.spyOn(document.documentElement, "clientWidth", "get").mockReturnValue(320)
    const toolbarBounds = vi.spyOn(HTMLDivElement.prototype, "getBoundingClientRect")
      .mockReturnValue(new DOMRect(0, 0, 304, 74))
    try {
      act(() => {
        fireEvent.mouseUp(screen.getByTestId("transcript-container"))
      })

      const toolbar = screen.getByRole("toolbar", { name: "Selected text actions" })
      expect(toolbar).toHaveStyle({ left: "8px", top: "48px" })
      expect(toolbar).toHaveClass("text-caption")
    } finally {
      toolbarBounds.mockRestore()
      viewportWidth.mockRestore()
    }

    // 1. Quote
    fireEvent.click(screen.getByTestId("selection-action-quote"))
    expect(dispatched).toHaveLength(1)
    expect(dispatched[0].detail).toMatchObject({
      message: "> Architecture decisions",
      append: true,
      focus: true
    })

    // Re-select for Save to Note
    sel.removeAllRanges()
    sel.addRange(range)
    act(() => {
      fireEvent.mouseUp(screen.getByTestId("transcript-container"))
    })
    fireEvent.click(screen.getByTestId("selection-action-save-note"))
    expect(onSaveToNote).toHaveBeenCalledWith(
      expect.objectContaining({
        excerpt: "Architecture decisions",
        messageId: "msg-42",
        serverMessageId: "srv-42",
        role: "assistant"
      })
    )

    // Re-select for Ask side-chat
    sel.removeAllRanges()
    sel.addRange(range)
    act(() => {
      fireEvent.mouseUp(screen.getByTestId("transcript-container"))
    })
    fireEvent.click(screen.getByTestId("selection-action-side-chat"))
    expect(onAskSideChat).toHaveBeenCalledWith(
      expect.objectContaining({
        excerpt: "Architecture decisions",
        messageId: "msg-42",
        role: "assistant"
      })
    )

    window.removeEventListener("tldw:set-composer-message", listener)
  })

  it.each(["scope", "abort", "retired"])("handles stream failure (%s) without exposing details", async mode => {
    let finish!: () => void
    const pending = new Promise<void>(resolve => { finish = resolve })
    const service = {
      streamMessage: async function* () {
        yield "Partial answer"
        await pending
        if (mode === "abort") throw new DOMException("private detail", "AbortError")
        throw Object.assign(new Error("private detail"), { status: 412, code: "request_config_scope_changed" })
      },
      cancelStream: vi.fn()
    }
    const view = (excerpt: string) => (
      <PlaygroundSelectionSideChat
        seed={{ excerpt, role: "assistant", messageId: "m", serverMessageId: null, surroundingText: "" }}
        selectedModel="gpt-4.1-mini" chatService={service} onDiscard={vi.fn()}
      />
    )
    const { rerender } = render(view("Original selection"))
    fireEvent.change(screen.getByTestId("sidechat-input"), { target: { value: "Explain" } })
    fireEvent.click(screen.getByTestId("sidechat-send-button"))
    await screen.findByText("Partial answer")
    if (mode === "retired") rerender(view("New selection"))
    await act(async () => { finish(); await pending })
    if (mode === "scope") {
      expect(await screen.findByRole("alert")).toHaveTextContent("The active server or account changed.")
      expect(screen.getByText("Partial answer")).toBeVisible()
    } else {
      expect(screen.queryByRole("alert")).toBeNull()
    }
    expect(screen.queryByText(/private detail/)).toBeNull()
  })

  it("streams isolated Q&A in PlaygroundSelectionSideChat without mutating main ADR-049 conversation history", async () => {
    const seed: TranscriptSelectionPayload = {
      excerpt: "Zero mutation of main conversation",
      messageId: "msg-99",
      serverMessageId: "srv-99",
      role: "assistant",
      surroundingText:
        "Side-chat ensures Zero mutation of main conversation history."
    }

    const fakeStream = async function* () {
      yield "Isolated "
      yield "explanation."
    }
    const fakeService = {
      streamMessage: vi.fn(() => fakeStream()),
      cancelStream: vi.fn()
    }
    const onSaveNote = vi.fn()
    const onDiscard = vi.fn()

    render(
      <PlaygroundSelectionSideChat
        seed={seed}
        selectedModel="gpt-4.1-mini"
        chatService={fakeService as any}
        onSaveTurnToNote={onSaveNote}
        onDiscard={onDiscard}
      />
    )

    expect(screen.getByTestId("playground-selection-sidechat")).toHaveClass("text-caption")
    expect(screen.getByText(/Zero mutation of main conversation/)).toBeInTheDocument()

    const input = screen.getByTestId("sidechat-input")
    expect(input).toHaveClass("text-caption")
    fireEvent.change(input, { target: { value: "Explain why this matters?" } })
    fireEvent.click(screen.getByTestId("sidechat-send-button"))

    await waitFor(() => {
      expect(screen.getByText("Isolated explanation.")).toBeInTheDocument()
    })

    // Critical invariant: main conversation store was NEVER mutated
    expect(useStoreMessageOption.getState().messages).toHaveLength(0)
    expect(useStoreMessageOption.getState().history).toHaveLength(0)

    expect(screen.getByTestId("sidechat-save-note-button")).toHaveClass("size-7")
    expect(screen.getByRole("button", { name: "Copy" })).toHaveClass("size-7")
    expect(screen.getByRole("button", { name: "Retry" })).toHaveClass("size-7")

    const copy = screen.getByRole("button", { name: "Copy" })
    vi.stubGlobal("navigator", { clipboard: { writeText: vi.fn().mockRejectedValue(new Error("private")) } })
    fireEvent.click(copy)
    await waitFor(() => expect(announce).toHaveBeenCalledWith(
      "Couldn't copy. Check clipboard permissions and try again.", "assertive"
    ))
    expect(copy.querySelector(".lucide-check")).toBeNull()
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { clipboard: { writeText } })
    fireEvent.click(copy)
    await waitFor(() => expect(announce).toHaveBeenCalledWith("Copied"))
    expect(writeText).toHaveBeenCalledWith("Isolated explanation.")
    expect(copy.querySelector(".lucide-check")).toBeInTheDocument()

    // Save side-chat turn to Note preserves seed provenance
    fireEvent.click(screen.getByTestId("sidechat-save-note-button"))
    expect(onSaveNote).toHaveBeenCalledWith(
      expect.objectContaining({
        excerpt: "Isolated explanation.",
        messageId: "msg-99",
        serverMessageId: "srv-99"
      })
    )

    // Discard closes cleanly
    fireEvent.click(screen.getByTestId("sidechat-discard-button"))
    expect(onDiscard).toHaveBeenCalledTimes(1)
  })
})
