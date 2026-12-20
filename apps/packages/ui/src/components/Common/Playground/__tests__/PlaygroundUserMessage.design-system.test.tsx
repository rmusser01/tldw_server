// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { message } from "antd"
const announce = vi.hoisted(() => vi.fn())
vi.mock("@/hooks/useAnnounce", () => ({ useAnnounce: () => announce }))

import { PlaygroundUserMessageBubble } from "../PlaygroundUserMessage"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string) => fallback ?? _key
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => [defaultValue, vi.fn()]
}))

vi.mock("antd", async (importOriginal) => ({
  ...(await importOriginal<typeof import("antd")>()),
  Image: ({ src, alt, onError }: { src?: string; alt?: string; onError?: () => void }) => (
    <img alt={alt ?? ""} src={src ?? ""} onError={onError} />
  ),
  Tooltip: ({ children }: { children?: React.ReactNode }) => <>{children}</>
}))

vi.mock("@/hooks/useTTS", () => ({
  useTTS: () => ({
    cancel: vi.fn(),
    isSpeaking: false,
    speak: vi.fn()
  })
}))

vi.mock("../HumanMessge", () => ({
  HumanMessage: ({ message }: { message: string }) => <div>{message}</div>
}))

vi.mock("../EditMessageForm", () => ({
  EditMessageForm: () => <div data-testid="edit-message-form" />
}))

vi.mock("../DocumentChip", () => ({
  DocumentChip: () => <div data-testid="document-chip" />
}))

vi.mock("../DocumentFile", () => ({
  DocumentFile: () => <div data-testid="document-file" />
}))

vi.mock("@/utils/chat-style", () => ({
  buildChatTextClass: () => ""
}))

const uiMode = vi.hoisted(() => ({ value: "standard" }))

vi.mock("@/store/ui-mode", () => ({
  useUiModeStore: (selector: (state: { mode: string }) => unknown) =>
    selector({ mode: uiMode.value })
}))

const setReplyTarget = vi.hoisted(() => vi.fn())
vi.mock("@/store/option", () => ({
  useStoreMessageOption: (
    selector: (state: { setReplyTarget: (...args: unknown[]) => void }) => unknown
  ) =>
    selector({
      setReplyTarget
    })
}))

const renderUserMessage = (
  props: Partial<React.ComponentProps<typeof PlaygroundUserMessageBubble>> = {}
) =>
  render(
    <PlaygroundUserMessageBubble
      message="Review this research plan."
      isBot={false}
      name="You"
      ariaLabel="User message 1 of 1"
      currentMessageIndex={0}
      totalMessages={1}
      onRegenerate={() => undefined}
      onEditFormSubmit={() => undefined}
      isProcessing
      isStreaming={false}
      {...props}
    />
  )

it.each([
  ["# **Read** [[Guide|the guide]]\n- [ ] Check `<think>example</think>`", "Read the guide Check <think>example</think>"],
  ["x".repeat(138) + "👩🏽‍💻more", "x".repeat(138) + "👩🏽‍💻…"]
])("previews the chosen user message without losing its identity for %j", (message, preview) => {
  renderUserMessage({ message, isProcessing: false, messageView: "research", serverMessageId: "saved" })
  fireEvent.click(screen.getByRole("button", { name: "Reply" }))
  expect(setReplyTarget).toHaveBeenLastCalledWith({ id: "saved", name: "You", isBot: false, preview })
})

describe("Playground user message design-system badges", () => {
  it("keeps a readable counter and touch-sized branch controls", () => {
    const previous = vi.fn()
    renderUserMessage({
      variants: [{ id: "a" }, { id: "b" }],
      activeVariantIndex: 1,
      onSwipePrev: previous
    })
    expect(screen.getByText("2 / 2")).toHaveClass("text-caption")
    const back = screen.getByRole("button", { name: "Previous branch" })
    expect(back).toHaveClass("[@media(pointer:coarse)]:min-h-11")
    fireEvent.click(back)
    expect(previous).toHaveBeenCalledOnce()
  })

  it("renders system and message-type chips through the shared Badge", () => {
    renderUserMessage({
      role: "system",
      ariaLabel: "System message 1 of 1",
      message_type: "summary",
      messageId: "message-1"
    })

    expect(screen.getByTestId("chat-message")).toHaveAttribute("data-role", "system")
    expect(screen.getByText("Review this research plan.")).toBeInTheDocument()
    expect(screen.getByTestId("playground-system-message-badge")).toHaveAttribute(
      "data-ds-component",
      "Badge"
    )
    expect(screen.getByTestId("playground-system-message-badge")).toHaveTextContent(
      "System prompt"
    )
    expect(screen.getByTestId("playground-message-type-badge")).toHaveAttribute(
      "data-ds-component",
      "Badge"
    )
    expect(screen.getByTestId("playground-message-type-badge")).toHaveTextContent(
      "Summary"
    )
  })

  it("renders a human-readable fallback for unknown message-type chips", () => {
    renderUserMessage({
      message_type: "custom_review",
      messageId: "message-2"
    })

    const badge = screen.getByTestId("playground-message-type-badge")

    expect(badge).toHaveAttribute("data-ds-component", "Badge")
    expect(badge).toHaveTextContent("Custom review")
    expect(badge).not.toHaveTextContent("copilot.custom_review")
  })

  it("renders document processing metadata below the user message", () => {
    renderUserMessage({
      messageId: "message-3",
      metadataExtra: {
        documentProcessing: {
          status: "processing",
          files: [
            {
              id: "file-1",
              filename: "scan.pdf",
              mode: "ocr_pages",
              status: "processing"
            }
          ]
        }
      }
    })

    expect(screen.getByText("Processing documents")).toBeInTheDocument()
    expect(screen.getByText("scan.pdf")).toBeInTheDocument()
  })
})

// CM-10 (#3101): user turns must read apart from replies, not as a second
// card of the same colour and width.
describe("Playground user message turn styling", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    uiMode.value = "standard"
  })

  it("confirms a copy only after the user message reaches the clipboard", async () => {
    const error = vi.spyOn(message, "error")
    let finish!: () => void
    const writeText = vi.fn(() => new Promise<void>(resolve => { finish = resolve }))
    vi.stubGlobal("navigator", { clipboard: { writeText } })
    renderUserMessage({ isProcessing: false, messageView: "research" })
    const copy = screen.getByRole("button", { name: "copyToClipboard" })
    fireEvent.click(copy)
    expect(writeText).toHaveBeenCalledWith("Review this research plan.")
    expect(copy.querySelector(".lucide-check")).toBeNull()
    expect(announce).not.toHaveBeenCalled()
    await act(async () => finish())
    expect(copy.querySelector(".lucide-check")).toBeInTheDocument()
    expect(announce).toHaveBeenCalledWith("Copied")

    writeText.mockRejectedValueOnce(new Error("private"))
    fireEvent.click(copy)
    const feedback = "Couldn't copy. Check clipboard permissions and try again."
    await waitFor(() => expect(announce).toHaveBeenLastCalledWith(feedback, "assertive"))
    expect(error).toHaveBeenCalledWith(feedback)
    expect(copy.querySelector(".lucide-check")).toBeNull()
    message.destroy()
  })

  const bubble = () =>
    screen.getByText("Review this research plan.").closest(".message-bubble") as HTMLElement

  it("tints the user bubble with the primary colour", () => {
    renderUserMessage({ messageId: "message-4" })

    expect(bubble().style.backgroundImage).toContain("--color-primary")
  })

  it("caps the user bubble at three quarters of the row in casual mode", () => {
    uiMode.value = "casual"
    renderUserMessage({ messageId: "message-5" })

    expect(bubble().className).toMatch(/(^|\s)sm:max-w-\[75%\](\s|$)/)
  })

  it("keeps the wider bubble in Pro mode", () => {
    uiMode.value = "pro"
    renderUserMessage({ messageId: "message-6" })

    expect(bubble().className).not.toContain("max-w-[75%]")
  })
})

it("retains the question and names an unavailable attachment after image failure", () => {
  renderUserMessage({ images: ["http://chat.test/missing.png"], messageId: "missing-attachment" })
  fireEvent.error(screen.getByRole("img", { name: "Uploaded Image" }))
  expect(screen.getByRole("status")).toHaveTextContent("Image unavailable. Attach this image again before continuing.")
  expect(screen.getByText("Review this research plan.")).toBeVisible()
})

it("keeps an active user edit mounted when the message view changes", async () => {
  const props = {
    message: "Review this research plan.", isBot: false, name: "You",
    ariaLabel: "User message 1 of 1",
    currentMessageIndex: 0, totalMessages: 1, onRegenerate: vi.fn(),
    onEditFormSubmit: vi.fn(), isProcessing: false, isStreaming: false, messageId: "retained-edit"
  }
  const { rerender } = render(<PlaygroundUserMessageBubble {...props} messageView="transcript" />)
  fireEvent.click(screen.getByRole("button", { name: "More actions" }))
  fireEvent.click(await screen.findByRole("button", { name: "edit" }))
  const form = screen.getByTestId("edit-message-form")
  rerender(<PlaygroundUserMessageBubble {...props} messageView="conversation" />)
  expect(screen.getByTestId("edit-message-form")).toBe(form)
  rerender(<PlaygroundUserMessageBubble {...props} messageView="research" />)
  expect(screen.getByTestId("edit-message-form")).toBe(form)
})

describe.each([
  { messageView: undefined, width: "max-w-[calc(100%-1.75rem)]", shape: "rounded-3xl" },
  { messageView: "conversation" as const, width: "max-w-[calc(100%-1.75rem)]", shape: "rounded-3xl" },
  { messageView: "transcript" as const, width: "w-full", shape: "rounded-xl" },
  { messageView: "research" as const, width: "w-full", shape: "rounded-xl" }
])("user message width in $messageView", ({ messageView, width, shape }) => {
  it.each([false, true])("preserves the content width and wrapping with editMode=%s", (editMode) => {
    const { container } = renderUserMessage({ messageView, editMode })
    expect(container.querySelector(".message-bubble")).toHaveClass(
      "prose", "max-w-none", "dark:prose-invert", "break-words", width, shape
    )
  })

  // The Casual 75% cap is for bubbles; aligned views and edit forms span the row.
  it("caps only a read-only bubble at 75%", () => {
    const { container: reading } = renderUserMessage({ messageView, editMode: false })
    const capped = shape === "rounded-3xl"
    expect(reading.querySelector(".message-bubble")?.className.includes("sm:max-w-[75%]")).toBe(capped)
    const { container: editing } = renderUserMessage({ messageView, editMode: true })
    expect(editing.querySelector(".message-bubble")?.className).not.toContain("sm:max-w-[75%]")
  })
})
