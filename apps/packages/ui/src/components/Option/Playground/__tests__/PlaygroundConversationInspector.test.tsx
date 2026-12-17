// @vitest-environment jsdom
import React from "react"
const announce = vi.hoisted(() => vi.fn())
vi.mock("@/hooks/useAnnounce", () => ({ useAnnounce: () => announce }))
vi.mock("antd", () => ({ message: { error: vi.fn() } }))
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { PlaygroundConversationInspector } from "../PlaygroundConversationInspector"
import {
  captureChatRequestDebugSnapshot,
  clearChatRequestDebugHistory,
  getChatRequestDebugHistory,
  setChatRequestDebugEnabled
} from "@/services/tldw/chat-request-debug"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string" ? defaultValueOrOptions : key
  })
}))

describe("Horizon 1.2: 3-View Conversation Inspector (Context | Usage & Cost | Exchange History)", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    announce.mockClear()
    cleanup()
    clearChatRequestDebugHistory()
    setChatRequestDebugEnabled(false)
  })

  const sampleMessages = [
    {
      id: "msg-u-1",
      isBot: false,
      role: "user" as const,
      name: "You",
      message: "Summarize the architecture decisions."
    },
    {
      id: "msg-a-1",
      isBot: true,
      role: "assistant" as const,
      name: "custom-local-unpriced-model",
      modelName: "custom-unpriced-v9",
      message: "<think>Checking notes</think>## Summary\n- [x] See **the plan**.<reason>unfinished",
      generationInfo: {
        usage: {
          prompt_tokens: 420,
          completion_tokens: 180,
          cached_tokens: 100
        }
      },
      toolCalls: [
        {
          id: "call-1",
          type: "function",
          function: { name: "search_notes", arguments: '{"q":"ADR"}' }
        }
      ],
      createdAt: 1733350000000
    }
  ]

  it.each([
    [false, "Chat failed.\nTry again."],
    [true, "Could not complete the chat request."]
  ] as const)("copies only public Chat error text and hides diagnostics (clipped=%s)", async (clipped, expected) => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { clipboard: { writeText } })
    const message = "__tldw_error__:" + JSON.stringify({
      summary: "Chat failed.", hint: "Try again.", detail: "<think>private_trace</think>"
    })
    render(<PlaygroundConversationInspector
      messages={[{ id: "failed", isBot: true, message: clipped ? message.slice(0, -2) : message }]}
      contextCapacity={{ maxTokens: 1000, source: "model_metadata", estimatedConversationTokens: 10 }}
    />)
    fireEvent.click(screen.getByRole("button", { name: /Exchange History/i }))
    const row = screen.getByTestId("inspector-exchange-item")
    expect(row).toHaveTextContent(expected.replace("\n", " "))
    expect(row).not.toHaveTextContent(/private_trace|tldw_error|Thinking/)
    fireEvent.click(within(row).getByRole("button", { name: "Copy turn content" }))
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(expected))
  })

  it("switches cleanly between Context, Usage & Cost, and Exchange History views", async () => {
    render(
      <PlaygroundConversationInspector
        contextContent={<div data-testid="context-slot">Context rail</div>}
        runtimeContent={<div data-testid="runtime-slot">Runtime rail</div>}
        messages={sampleMessages as any}
        selectedModel="custom-unpriced-v9"
        selectedProvider="custom"
        contextCapacity={{
          maxTokens: 32768,
          source: "fallback_32k",
          estimatedConversationTokens: 600
        }}
      />
    )

    // Default view is Context
    const inspector = screen.getByTestId("playground-conversation-inspector")
    expect(inspector).toHaveAttribute("data-inspector-view", "context")
    expect(screen.getByTestId("context-slot")).toBeInTheDocument()
    expect(screen.getByText(/32k fallback/i)).toBeInTheDocument()

    for (const tab of within(screen.getByRole("group", { name: "Conversation inspector views" })).getAllByRole("button")) {
      expect(tab).toHaveClass("min-w-0", "min-h-10", "flex-wrap")
    }
    // Switch to Usage & Cost
    fireEvent.click(screen.getByRole("button", { name: /Usage & Cost/i }))
    expect(inspector).toHaveAttribute("data-inspector-view", "usage")
    expect(screen.getByTestId("runtime-slot")).toBeInTheDocument()
    // Unpriced model MUST show "Unknown", never "$0.00"
    expect(screen.getAllByText("Unknown").length).toBeGreaterThan(0)
    expect(screen.queryByText("$0.00")).not.toBeInTheDocument()
    // Cached tokens and message-level drill-in by message ID
    expect(screen.getAllByText(/100/).length).toBeGreaterThan(0)
    expect(screen.getByText(/msg-a-1/)).toBeInTheDocument()

    // Switch to Exchange History
    fireEvent.click(screen.getByRole("button", { name: /Exchange History/i }))
    expect(inspector).toHaveAttribute("data-inspector-view", "exchanges")
    const list = screen.getByTestId("inspector-exchange-list")
    const items = within(list).getAllByTestId("inspector-exchange-item")
    // Reverse chronological: assistant turn first, user turn second
    expect(items).toHaveLength(2)
    expect(items[0]).toHaveAttribute("data-message-id", "msg-a-1")
    expect(items[1]).toHaveAttribute("data-message-id", "msg-u-1")
    expect(within(items[0]).getByRole("button", { name: "Copy turn content" })).toHaveClass("size-7")
    expect(within(items[0]).getByText("Summary See the plan.")).toBeVisible()
    expect(items[0]).not.toHaveTextContent("unfinished")
    expect(items[0]).not.toHaveTextContent("Checking notes")
    const copy = within(items[0]).getByRole("button", { name: "Copy turn content" })
    vi.stubGlobal("navigator", { clipboard: undefined })
    fireEvent.click(copy)
    await waitFor(() => expect(announce).toHaveBeenCalledWith(
      "Couldn't copy. Check clipboard permissions and try again.", "assertive"
    ))
    expect(copy.querySelector(".lucide-check")).toBeNull()
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal("navigator", { clipboard: { writeText } })
    fireEvent.click(copy)
    await waitFor(() => expect(announce).toHaveBeenCalledWith("Copied"))
    expect(writeText).toHaveBeenCalledWith(sampleMessages[1].message)
    expect(copy.querySelector(".lucide-check")).toBeInTheDocument()

    // Tool call + reasoning indicators visible and expandable
    expect(within(items[0]).getByText(/1 tool call/i)).toBeInTheDocument()
    expect(within(items[0]).getByText(/Thinking/i)).toBeInTheDocument()
    fireEvent.click(within(items[0]).getByRole("button", { name: /Details/i }))
    expect(within(items[0]).getByText(/Checking notes/i)).toBeInTheDocument()
    expect(within(items[0]).getByText("search_notes")).toBeInTheDocument()
  })

  it("enforces bounded ring buffer of 25 entries and clears on disable (WP-22)", () => {
    setChatRequestDebugEnabled(true)
    for (let i = 0; i < 30; i += 1) {
      captureChatRequestDebugSnapshot({
        endpoint: "/api/v1/chat/completions",
        method: "POST",
        mode: "stream",
        body: { idx: i }
      })
    }
    const history = getChatRequestDebugHistory()
    expect(history).toHaveLength(25)
    expect((history[0].body as any).idx).toBe(29)
    expect((history[24].body as any).idx).toBe(5)

    setChatRequestDebugEnabled(false)
    expect(getChatRequestDebugHistory()).toHaveLength(0)
  })

  it("captures bounded exchange debug snapshots into ring buffer while enabled", () => {
    setChatRequestDebugEnabled(true)
    captureChatRequestDebugSnapshot({
      endpoint: "/api/v1/chat/completions",
      method: "POST",
      mode: "stream",
      body: { model: "gpt-4.1-mini", messages: [{ role: "user", content: "Hi" }] }
    })
    captureChatRequestDebugSnapshot({
      endpoint: "/api/v1/chat/completions",
      method: "POST",
      mode: "stream",
      body: { model: "gpt-4.1-mini", messages: [{ role: "user", content: "Second" }] }
    })

    const history = getChatRequestDebugHistory()
    expect(history).toHaveLength(2)
    expect((history[0].body as any).messages[0].content).toBe("Second")
    expect((history[1].body as any).messages[0].content).toBe("Hi")
  })
})
