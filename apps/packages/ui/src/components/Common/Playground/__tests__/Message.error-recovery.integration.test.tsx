import { SidePanelBody } from "@/components/Sidepanel/Chat/body"
import { PlaygroundChat } from "@/components/Option/Playground/PlaygroundChat"
// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { PlaygroundMessage } from "../Message"
import { ChatReplyAnnouncerProvider } from "../ChatReplyAnnouncer"
import { IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE } from "@/utils/image-generation-chat"
import { createSaveMessageOnError } from "@/hooks/utils/messageHelpers"
import { formatToMessage } from "@/db/dexie/helpers"
import { readFileSync } from "node:fs"
import path from "node:path"
import ts from "typescript"
import { normalizeChatRole } from "@/utils/normalize-chat-role"
import { normalizeMessageMetadataExtra } from "@/utils/dynamic-ui"

const saveMessageMock = vi.hoisted(() => vi.fn(async (_payload: Record<string, unknown>) => undefined))
const storedPreferences = vi.hoisted(() => new Map<string, unknown>())
const detachedPresentation = vi.hoisted(() => ({ token: null as ({ originalReply?: { id?: string; message: string; isBot: boolean } }) | null, busy: false }))
const automaticActions = vi.hoisted(() => ({ speak: vi.fn(), copy: vi.fn(), skill: vi.fn(), skillsEnabled: false }))
const setReplyTargetMock = vi.hoisted(() => vi.fn())

afterEach(() => { detachedPresentation.token = null; detachedPresentation.busy = false; automaticActions.skillsEnabled = false; storedPreferences.clear() })

const decodeChatErrorPayloadMock = vi.hoisted(() => vi.fn(() => null))
const updateChatModelSettingMock = vi.hoisted(() => vi.fn())
const antdMessageApi = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
  warning: vi.fn(),
  info: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | ({ defaultValue?: string } & Record<string, unknown>), options?: Record<string, unknown>) => {
      const template = typeof fallback === "string" ? fallback : fallback?.defaultValue || key
      const values = typeof fallback === "object" ? fallback : options
      if (!values) return template
      return template.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
        const value = values[token]
        return value == null ? "" : String(value)
      })
    }
  })
}))

vi.mock("antd", () => {
  const ModalMock = ({
    open,
    children
  }: {
    open?: boolean
    children?: React.ReactNode
  }) => (open ? <div>{children}</div> : null)

  return {
    App: {
      useApp: () => ({ message: antdMessageApi })
    },
    Tag: ({ children }: { children: React.ReactNode }) => <span>{children}</span>,
    Image: ({ src, alt }: { src?: string; alt?: string }) => (
      <img src={src || ""} alt={alt || ""} />
    ),
    Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
    Collapse: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    Avatar: ({ src, alt }: { src?: string; alt?: string }) => (
      <img src={src || ""} alt={alt || ""} />
    ),
    Modal: Object.assign(ModalMock, {
      confirm: vi.fn()
    }),
    message: antdMessageApi
  }
})

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, defaultValue: unknown) => [storedPreferences.has(key) ? storedPreferences.get(key) : defaultValue, vi.fn()]
}))

vi.mock("@/components/Common/Markdown", () => ({
  default: ({ message, nestHeadings }: { message: string; nestHeadings?: boolean }) => (
    <div data-testid="mock-markdown" data-nest-headings={nestHeadings}>{message}</div>
  )
}))

vi.mock("@/components/Sidepanel/Chat/FeedbackModal", () => ({
  FeedbackModal: () => null
}))

vi.mock("@/components/Sidepanel/Chat/SourceFeedback", () => ({
  SourceFeedback: () => null
}))

vi.mock("@/components/Sidepanel/Chat/ToolCallBlock", () => ({
  ToolCallBlock: () => null
}))

vi.mock("../MessageActionsBar", () => ({
  MessageActionsBar: ({ onDelete, onReply, canReply, onCopy, onToggleTts }: {
    onCopy: () => void
    onToggleTts: () => void
    onDelete?: () => void
    onReply: () => void
    canReply: boolean
  }) => (
    <div data-testid="message-actions">
      <button onClick={onCopy}>Copy turn</button>
      <button onClick={onToggleTts}>Read turn</button>
      {onDelete && <button onClick={onDelete}>Delete message</button>}
      {canReply && <button onClick={onReply}>Reply to message</button>}
    </div>
  )
}))

vi.mock("../ReasoningBlock", () => ({
  ReasoningBlock: ({ content }: { content: string }) => <div>{content}</div>
}))

vi.mock("../DiscoSkillAnnotation", () => ({
  DiscoSkillAnnotation: () => null
}))

vi.mock("@/hooks/useTTS", () => ({
  useTTS: () => ({
    cancel: vi.fn(),
    isSpeaking: false,
    speak: automaticActions.speak
  })
}))

vi.mock("@/hooks/useFeedback", () => ({
  useFeedback: () => ({
    thumb: null,
    detail: "",
    sourceFeedback: {},
    canSubmit: false,
    isSubmitting: false,
    showThanks: false,
    submitThumb: vi.fn(),
    submitDetail: vi.fn(),
    submitSourceThumb: vi.fn()
  })
}))

const implicitFeedback = vi.hoisted(() => ({
  available: false,
  hook: vi.fn((_options: { enabled?: boolean }) => ({
    trackCopy: vi.fn(),
    trackSourcesExpanded: vi.fn(),
    trackSourceClick: vi.fn(),
    trackCitationUsed: vi.fn(),
    trackDwellTime: vi.fn()
  }))
}))

vi.mock("@/hooks/useImplicitFeedback", () => ({
  useImplicitFeedback: (options: { enabled?: boolean }) =>
    implicitFeedback.hook(options)
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: {
      hasFeedbackExplicit: false,
      hasFeedbackImplicit: implicitFeedback.available
    }
  })
}))

vi.mock("@/hooks/useTldwAudioStatus", () => ({
  useTldwAudioStatus: () => ({
    healthState: "ready",
    voicesAvailable: true
  })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    saveChatKnowledge: vi.fn(async () => undefined),
    createChatCompletion: vi.fn(async () => ({}))
  }
}))

vi.mock("@/store/ui-mode", () => ({
  useUiModeStore: (selector: (state: { mode: string }) => unknown) =>
    selector({ mode: "pro" })
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: Object.assign((
    selector: (state: {
      setReplyTarget: (...args: unknown[]) => void
      ragPinnedResults: unknown[]
      detachedHistoryResponse: object | null
      setMessages: (...args: unknown[]) => void
    }) => unknown
  ) =>
    selector({
      setReplyTarget: setReplyTargetMock,
      ragPinnedResults: [],
      detachedHistoryResponse: detachedPresentation.token,
      setMessages: vi.fn()
    }), { getState: () => ({ streaming: detachedPresentation.busy, isProcessing: detachedPresentation.busy }) })
}))

vi.mock("@/store/model", () => ({
  useStoreChatModelSettings: (
    selector: (state: { apiProvider: string | null; updateSetting: (...args: unknown[]) => void }) => unknown
  ) =>
    selector({
      apiProvider: "openai",
      updateSetting: updateChatModelSettingMock
    })
}))

vi.mock("@/store", () => ({
  useStoreMessage: (selector: (state: { selectedModel: string }) => unknown) =>
    selector({
      selectedModel: "gpt-4o-mini"
    })
}))

vi.mock("@/hooks/useDiscoSkills", () => ({
  useDiscoSkills: () => ({
    enabled: automaticActions.skillsEnabled,
    stats: null,
    triggerProbabilityBase: 0,
    persistComments: false
  })
}))

vi.mock("@/utils/chat-error-message", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/utils/chat-error-message")>(),
  decodeChatErrorPayload: decodeChatErrorPayloadMock
}))

vi.mock("@/utils/feedback", () => ({
  getSourceFeedbackKey: () => "feedback-key"
}))

vi.mock("@/utils/clipboard", () => ({
  copyToClipboard: automaticActions.copy
}))

vi.mock("@/utils/chat-style", () => ({
  buildChatTextClass: () => ""
}))

vi.mock("@/utils/text-highlight", () => ({
  highlightText: (value: string) => value
}))

vi.mock("@/db/dexie/models", () => ({
  removeModelSuffix: (value: string) => value
}))

vi.mock("@/utils/color", () => ({
  tagColors: {}
}))

vi.mock("@/utils/disco-skill-check", () => ({
  attemptSkillTrigger: automaticActions.skill,
  buildSkillPrompt: vi.fn(() => ""),
  createSkillComment: vi.fn(() => null)
}))

vi.mock("@/utils/character-mood", () => ({
  detectCharacterMood: () => ({ label: null }),
  normalizeCharacterMoodLabel: (value: unknown) => value,
  resolveCharacterBaseAvatarUrl: () => "",
  resolveCharacterMoodImageUrl: () => ""
}))

vi.mock("@/db/dexie/helpers", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/db/dexie/helpers")>(),
  generateID: () => crypto.randomUUID(),
  saveMessage: saveMessageMock,
  updateLastUsedModel: vi.fn(async () => undefined),
  updateLastUsedPrompt: vi.fn(async () => undefined),
  updateMessageDiscoSkillComment: vi.fn(async () => undefined)
}))

vi.mock("@/db/dexie/chat-persistence-transaction", () => ({
  runChatPersistenceTransaction: async (_signal: AbortSignal, operation: () => Promise<unknown>) => operation()
}))

vi.mock("../message-layout", () => ({
  resolveAvatarColumnAlignment: () => "",
  resolveMessageRenderSide: () => "left"
}))

vi.mock("../playground-message-shortcuts", () => ({
  resolvePlaygroundMessageShortcutAction: () => null
}))

vi.mock("../quick-message-actions", () => ({
  buildQuickMessageActionPrompt: vi.fn(() => "prompt")
}))

const baseProps: React.ComponentProps<typeof PlaygroundMessage> = {
  message: "Sample assistant output",
  isBot: true,
  role: "assistant",
  name: "Assistant",
  currentMessageIndex: 0,
  totalMessages: 1,
  onRegenerate: vi.fn(),
  onContinue: vi.fn(),
  onEditFormSubmit: vi.fn(),
  isProcessing: false,
  isStreaming: false,
  conversationInstanceId: "conversation-1"
}

describe("PlaygroundMessage transcript outline (N23)", () => {
  it.each(["web-chat", "extension-sidepanel"] as const)(
    "exposes one level-two heading per turn on %s",
    async (dynamicUISurface) => {
      const sent = new Date(2026, 10, 29, 20, 48)
      const time = sent.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
      render(
        <div role="log" aria-label="Chat messages">
          <PlaygroundMessage {...baseProps} dynamicUISurface={dynamicUISurface}
            isBot={false} name="User" role="user" message="Explain the outline." createdAt={sent.getTime()} />
          <PlaygroundMessage {...baseProps} dynamicUISurface={dynamicUISurface}
            modelName="custom_openai_api:mock-gpt-4o" message="# Reply summary" />
          <PlaygroundMessage {...baseProps} dynamicUISurface={dynamicUISurface}
            isBot={false} role="system" message="System instructions" />
        </div>
      )

      const log = within(screen.getByRole("log", { name: "Chat messages" }))
      const headings = log.getAllByRole("heading", { level: 2 })
      expect(headings.map((heading) => heading.textContent)).toEqual([
        `You, ${time}`, "Reply from mock-gpt-4o", "System prompt"
      ])
      expect(await log.findByTestId("mock-markdown")).toHaveAttribute("data-nest-headings", "true")
    }
  )

  it("also identifies a user turn in the flat message layout", () => {
    storedPreferences.set("userChatBubble", false)
    render(<PlaygroundMessage {...baseProps} dynamicUISurface="web-chat" isBot={false} role="user" />)

    expect(screen.getByRole("heading", { name: "You", level: 2 })).toBeInTheDocument()
    const question = screen.getByRole("article", { name: "User message 1 of 1" })
    expect(question).toHaveAttribute("tabindex", "-1")
    question.focus()
    expect(question).toHaveFocus()
  })

  it("nests headings in user bubbles when rendering user Markdown", async () => {
    storedPreferences.set("chatShowCharacterPortraits", false)
    storedPreferences.set("useMarkdownForUserMessage", true)
    render(
      <PlaygroundMessage {...baseProps} dynamicUISurface="web-chat"
        isBot={false} role="user" message="## My plan" />
    )

    expect(await screen.findByTestId("mock-markdown")).toHaveAttribute("data-nest-headings", "true")
  })

  it("keeps transcript headings out of embedded messages", () => {
    render(<PlaygroundMessage {...baseProps} dynamicUISurface="artifact" />)

    expect(screen.queryByRole("heading", { level: 2 })).toBeNull()
  })
})

describe("PlaygroundMessage pending reply (G19)", () => {
  it("offers Stop on the reply placeholder before the request starts streaming", () => {
    const onStopStreaming = vi.fn()
    const view = render(
      <PlaygroundMessage {...baseProps} message="▋" isPending onStopStreaming={onStopStreaming} />
    )
    fireEvent.click(screen.getByTestId("chat-message-stop-streaming"))
    expect(onStopStreaming).toHaveBeenCalledOnce()
    view.rerender(<PlaygroundMessage {...baseProps} message="▋" onStopStreaming={onStopStreaming} />)
    expect(screen.queryByTestId("chat-message-stop-streaming")).toBeNull()
  })
})

describe("PlaygroundMessage implicit feedback in temporary mode", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    implicitFeedback.available = true
  })

  afterEach(() => {
    implicitFeedback.available = false
  })

  it.each([
    [true, false],
    [false, true]
  ])("temporaryChat=%s leaves passive feedback enabled=%s on a saved chat", (temporaryChat, enabled) => {
    render(
      <PlaygroundMessage
        {...baseProps}
        serverChatId="chat-1"
        serverMessageId="message-1"
        temporaryChat={temporaryChat}
      />
    )
    expect(implicitFeedback.hook).toHaveBeenLastCalledWith(
      expect.objectContaining({ enabled })
    )
  })
})

describe("PlaygroundMessage error recovery integration", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    decodeChatErrorPayloadMock.mockReturnValue(null)
  })

  it.each(["isStreaming", "isProcessing"] as const)("keeps the last saved reply passive during detached %s", async activeFlag => {
    detachedPresentation.token = {}
    const view = render(<PlaygroundMessage {...baseProps} {...{ [activeFlag]: true }} onStopStreaming={vi.fn()} />)
    expect(screen.getByTestId("chat-message")).not.toHaveAttribute("aria-busy")
    expect(screen.queryByTestId("chat-message-stop-streaming")).not.toBeInTheDocument()
    expect(screen.queryByTestId("playground-streaming-plain-text")).not.toBeInTheDocument()
    expect(await screen.findByTestId("mock-markdown")).toHaveTextContent("Sample assistant output")
    expect(screen.queryByText(/Generating response|Processing\.\.\./)).not.toBeInTheDocument()
    // The source row also stays passive if the timeline remounts while the request is held.
    view.unmount()
    const remounted = render(<PlaygroundMessage {...baseProps} {...{ [activeFlag]: true }} />)
    remounted.rerender(<PlaygroundMessage {...baseProps} />)
    detachedPresentation.token = null
    remounted.rerender(<PlaygroundMessage {...baseProps} />)
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
  })

  // AX-11: the transcript log reads the reply; its completion is announced
  // once from the transcript's announcer, outside the log, not by a live
  // region inside the message.
  it("announces a finished reply once through the transcript announcer, outside the log (AX-11)", () => {
    const Transcript = ({ streaming }: { streaming: boolean }) => (
      <ChatReplyAnnouncerProvider>
        <div role="log" aria-label="Chat messages">
          <PlaygroundMessage {...baseProps} message="**Done** here" messageId="reply-1" isStreaming={streaming} />
        </div>
      </ChatReplyAnnouncerProvider>
    )
    const view = render(<Transcript streaming />)
    const announcer = screen.getByTestId("chat-reply-announcer")
    expect(announcer).toHaveAttribute("aria-live", "polite")
    expect(announcer).toBeEmptyDOMElement()
    view.rerender(<Transcript streaming={false} />)
    const log = screen.getByRole("log", { name: "Chat messages" })
    expect(log).not.toContainElement(announcer)
    expect(announcer.textContent).toBe("Response complete")
    // The reply's text is on the page once: in the log, not copied into the announcer.
    expect(announcer).not.toHaveTextContent("Done")
    expect(log.querySelectorAll("[aria-live]")).toHaveLength(0)
    view.rerender(<Transcript streaming={false} />)
    expect(announcer.textContent).toBe("Response complete")
  })

  const TranscriptReply = ({ streaming, message, variant = 0, serverChatId }: {
    streaming: boolean
    message: string
    variant?: number
    serverChatId?: string
  }) => (
    <ChatReplyAnnouncerProvider>
      <div role="log" aria-label="Chat messages">
        <PlaygroundMessage
          {...baseProps}
          message={message}
          messageId="reply-1"
          activeVariantIndex={variant}
          serverChatId={serverChatId}
          isStreaming={streaming}
        />
      </div>
    </ChatReplyAnnouncerProvider>
  )

  it.each(["isStreaming", "isProcessing"] as const)("does not replay an existing reply when %s ends before a new turn", flag => {
    const show = (busy: boolean, message = "Previous reply") => (
      <ChatReplyAnnouncerProvider>
        <PlaygroundMessage {...baseProps} messageId="existing" message={message} {...{ [flag]: busy }} />
      </ChatReplyAnnouncerProvider>
    )
    const view = render(show(false))
    const announcer = screen.getByTestId("chat-reply-announcer")
    view.rerender(show(true))
    view.rerender(show(false))
    expect(announcer).toBeEmptyDOMElement()

    view.rerender(show(true))
    view.rerender(show(false, "Previous reply, continued"))
    expect(announcer).toHaveTextContent("Response complete")
  })

  it("distinguishes unchanged image history from a newly generated image", () => {
    const show = (busy: boolean, image: string) => (
      <PlaygroundMessage {...baseProps} message="" images={[image]} isStreaming={busy} />
    )
    const view = render(show(false, "first.png"))
    view.rerender(show(true, "first.png"))
    view.rerender(show(false, "first.png"))
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
    view.rerender(show(true, "first.png"))
    view.rerender(show(false, "second.png"))
    expect(screen.getByText("Response complete")).toBeInTheDocument()
  })

  it("announces a new variant even when its text matches the saved answer", () => {
    const view = render(<TranscriptReply streaming={false} message="Same answer" />)
    view.rerender(<TranscriptReply streaming message="▋" variant={1} />)
    view.rerender(<TranscriptReply streaming={false} message="Same answer" variant={1} />)
    expect(screen.getByTestId("chat-reply-announcer")).toHaveTextContent("Response complete")
  })

  it("only announces a fresh tool call when preparation leaves the reply text unchanged", () => {
    const show = (busy: boolean, id: string) => (
      <PlaygroundMessage {...baseProps} message="" isProcessing={busy}
        toolCalls={[{ id, type: "function", function: { name: "lookup" } }]} />
    )
    const view = render(show(false, "old"))
    view.rerender(show(true, "old"))
    view.rerender(show(false, "old"))
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
    view.rerender(show(true, "old"))
    view.rerender(show(false, "new"))
    expect(screen.getByText("Response complete")).toBeInTheDocument()
  })

  it("announces a settled generation without replaying a reconciled reply or a saved variant", () => {
    const view = render(<TranscriptReply streaming message="Draft" />)
    const announcer = screen.getByTestId("chat-reply-announcer")
    view.rerender(<TranscriptReply streaming={false} message="Draft" />)
    expect(announcer.textContent).toBe("Response complete")
    view.rerender(<TranscriptReply streaming={false} message="Draft, as saved" />)
    expect(announcer.textContent).toBe("Response complete")
    view.rerender(<TranscriptReply streaming={false} message="An older take" variant={1} />)
    expect(announcer.textContent).toBe("Response complete")

    view.rerender(<TranscriptReply streaming message="" variant={1} />)
    view.rerender(<TranscriptReply streaming={false} message="A regenerated take" variant={1} />)
    expect(announcer.textContent).not.toBe("Response complete")
    expect(announcer.textContent?.trim()).toBe("Response complete")
  })

  it.each([true, false])("keeps a restored reply silent after cancelling regeneration (restored while streaming: %s)", restoredWhileStreaming => {
    const view = render(<TranscriptReply streaming message="▋" variant={2} />)
    const announcer = screen.getByTestId("chat-reply-announcer")
    if (restoredWhileStreaming) {
      view.rerender(<TranscriptReply streaming message="Saved answer" variant={1} />)
    }
    view.rerender(<TranscriptReply streaming={false} message="Saved answer" variant={1} />)
    expect(announcer).toBeEmptyDOMElement()

    view.rerender(<TranscriptReply streaming message="▋" variant={2} />)
    view.rerender(<TranscriptReply streaming={false} message="New answer" variant={2} />)
    expect(announcer.textContent).toBe("Response complete")
  })

  it("announces a continuation that finishes on the same reply and variant", () => {
    const view = render(<TranscriptReply streaming message="First part" />)
    view.rerender(<TranscriptReply streaming={false} message="First part" />)
    const announcer = screen.getByTestId("chat-reply-announcer")
    const firstAnnouncement = announcer.textContent
    expect(firstAnnouncement).toBe("Response complete")

    view.rerender(<TranscriptReply streaming message="First part, continuing" />)
    expect(announcer.textContent).toBe(firstAnnouncement)
    view.rerender(<TranscriptReply streaming={false} message="First part and the rest" />)
    const secondAnnouncement = announcer.textContent
    expect(secondAnnouncement?.trim()).toBe("Response complete")
    expect(secondAnnouncement).not.toBe(firstAnnouncement)

    view.rerender(<TranscriptReply streaming={false} message="First part and the rest, as saved" />)
    expect(announcer.textContent).toBe(secondAnnouncement)
  })

  it("does not announce a generation after the conversation changes", () => {
    const view = render(<TranscriptReply streaming message="Original reply" serverChatId="old-chat" />)
    view.rerender(<TranscriptReply streaming message="Saved reply" serverChatId="new-chat" />)
    view.rerender(<TranscriptReply streaming={false} message="Saved reply" serverChatId="new-chat" />)
    const announcer = screen.getByTestId("chat-reply-announcer")
    expect(announcer).toBeEmptyDOMElement()

    view.rerender(<TranscriptReply streaming message="A reply in this chat" serverChatId="new-chat" />)
    view.rerender(<TranscriptReply streaming={false} message="A reply in this chat" serverChatId="new-chat" />)
    expect(announcer).toHaveTextContent("Response complete")
  })

  it("clears a previous response announcement when a detached request begins", () => {
    const view = render(<PlaygroundMessage {...baseProps} isStreaming />)
    view.rerender(<PlaygroundMessage {...baseProps} />)
    expect(screen.getByText("Response complete")).toBeInTheDocument()
    detachedPresentation.token = {}
    view.rerender(<PlaygroundMessage {...baseProps} isProcessing />)
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
    view.rerender(<PlaygroundMessage {...baseProps} />)
    detachedPresentation.token = null
    view.rerender(<PlaygroundMessage {...baseProps} />)
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
  })

  it("keeps a saved empty reply notice during detached generation", () => {
    detachedPresentation.token = {}
    render(<PlaygroundMessage {...baseProps} message="" metadataExtra={{ generation_status: "complete" }} isStreaming isProcessing />)
    expect(screen.getByText("No response text was returned.")).toBeInTheDocument()
    expect(screen.queryByText("Generating...")).not.toBeInTheDocument()
    expect(screen.queryByText("Generating response...")).not.toBeInTheDocument()
  })

  it("keeps a reasoning-only reply warning during detached generation", () => {
    detachedPresentation.token = {}
    render(<PlaygroundMessage {...baseProps} message="<think>Only reasoning</think>" isStreaming isProcessing />)
    expect(screen.getByRole("status")).toHaveTextContent("Interrupted")
    expect(screen.queryByText("Generating response...")).not.toBeInTheDocument()
  })

  it.each([
    ["empty", "   ", undefined],
    ["cursor only", "▋", undefined],
    ["retrieval failure", "Check the server connection.", "selected_source_retrieval_failed"],
    ["no evidence", "Try different sources.", "selected_source_evidence_not_found"]
  ] as const)("withholds the completion cue for %s and announces the next answer", (_, message, reason) => {
    const row = (active: boolean, next = false) => (
      <ChatReplyAnnouncerProvider>
        <PlaygroundMessage
          {...baseProps}
          messageId={next ? "next" : "first"}
          message={active ? "" : next ? "A real answer" : message}
          isProcessing={active}
          generationInfo={!active && !next && reason ? { mode: "rag", grounded: false, reason } : undefined}
        />
      </ChatReplyAnnouncerProvider>
    )
    const view = render(row(true))
    const announcer = screen.getByTestId("chat-reply-announcer")
    view.rerender(row(false))
    expect(announcer).toBeEmptyDOMElement()
    if (!reason) expect(screen.getByRole("status")).toHaveTextContent("No response text was returned.")
    view.rerender(row(true, true))
    view.rerender(row(false, true))
    expect(announcer.textContent).toBe("Response complete")
  })

  it("withholds standalone completion for an empty stream but keeps image-only completion", () => {
    const view = render(<PlaygroundMessage {...baseProps} message="" isStreaming />)
    view.rerender(<PlaygroundMessage {...baseProps} message="" />)
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
    view.rerender(<PlaygroundMessage {...baseProps} message="" isStreaming />)
    view.rerender(<PlaygroundMessage {...baseProps} message="" images={["data:image/png;base64,AA=="]} />)
    expect(screen.getByText("Response complete")).toBeInTheDocument()
  })

  it.each(["isStreaming", "isProcessing"] as const)("announces successful completion after %s ends", activeFlag => {
    const view = render(<PlaygroundMessage {...baseProps} {...{ [activeFlag]: true }} />)
    view.rerender(<PlaygroundMessage {...baseProps} />)
    expect(screen.getByText("Response complete")).toHaveAttribute("aria-live", "polite")
  })

  it.each(["isStreaming", "isProcessing"] as const)("announces the error without successful completion after %s fails", activeFlag => {
    const view = render(<PlaygroundMessage {...baseProps} {...{ [activeFlag]: true }} />)
    decodeChatErrorPayloadMock.mockReturnValue({
      summary: "Image support is not confirmed for this model.",
      hint: "Choose a model that supports images.",
      detail: ""
    })
    view.rerender(<PlaygroundMessage {...baseProps} message="failed response" />)
    expect(screen.getByRole("alert")).toHaveTextContent("Image support is not confirmed")
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
  })

  it("removes a pending completion announcement when the message becomes an error", () => {
    const view = render(<PlaygroundMessage {...baseProps} isStreaming />)
    view.rerender(<PlaygroundMessage {...baseProps} />)
    expect(screen.getByText("Response complete")).toBeInTheDocument()
    decodeChatErrorPayloadMock.mockReturnValue({
      summary: "Transport failed",
      hint: "Retry the request.",
      detail: ""
    })
    view.rerender(<PlaygroundMessage {...baseProps} message="failed response" />)
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
  })

  it.each([
    ["<think>private trace</think># **Answer**\n- [x] Read [[Plan|the plan]]", "Answer Read the plan"],
    ["<think>private trace</think>", "Message"],
    ["<reasoning>unfinished", "Message"]
  ])("uses only visible assistant text in a reply target for %j", (message, preview) => {
    render(<PlaygroundMessage {...baseProps} messageId="original-turn" message={message} />)
    fireEvent.click(screen.getByRole("button", { name: "Reply to message" }))
    expect(setReplyTargetMock).toHaveBeenCalledWith({
      id: "original-turn", name: "Assistant", isBot: true, preview
    })
  })

  it.each([
    ["Video unavailable.", "Try again.", "Video unavailable.\nTry again."],
    ["", "", "Could not complete the chat request."]
  ])("keeps technical details out of Chat actions for %j", async (summary, hint, expected) => {
    const detail = "unsupported_file_type /api/v1/files/create"
    decodeChatErrorPayloadMock.mockReturnValue({ summary, hint, detail })
    render(<PlaygroundMessage {...baseProps} messageId="failed-turn" message="__tldw_error__:encoded" />)
    fireEvent.click(screen.getByRole("button", { name: "Reply to message" }))
    expect(setReplyTargetMock).toHaveBeenCalledWith(expect.objectContaining({
      preview: expected.replace("\n", " ")
    }))
    fireEvent.click(screen.getByRole("button", { name: "Copy turn" }))
    await waitFor(() => expect(automaticActions.copy).toHaveBeenCalledWith(expect.objectContaining({ text: expected })))
    fireEvent.click(screen.getByRole("button", { name: "Read turn" }))
    expect(automaticActions.speak).toHaveBeenCalledWith(expect.objectContaining({ utterance: expected }))
  })

  it("keeps technical details keyboard accessible outside the error announcement", () => {
    const detail = "provider_code /api/v1/files"
    decodeChatErrorPayloadMock.mockReturnValue({ summary: "Request failed.", hint: "Retry.", detail })
    const view = render(<PlaygroundMessage {...baseProps} message="failure" />)
    const button = screen.getByRole("button", { name: "Show technical details" })
    expect(button).toHaveAttribute("aria-expanded", "false")
    fireEvent.click(button)
    const content = screen.getByText(detail)
    expect(content).toHaveAttribute("tabindex", "0")
    expect(button).toHaveAttribute("aria-expanded", "true")
    expect(button).toHaveAttribute("aria-controls", content.id)
    expect(screen.getByRole("alert")).not.toHaveTextContent(detail)
    fireEvent.click(button)
    expect(screen.queryByText(detail)).toBeNull()
    fireEvent.click(button)
    decodeChatErrorPayloadMock.mockReturnValue({ summary: "New error.", hint: "", detail: "next_detail" })
    view.rerender(<PlaygroundMessage {...baseProps} message="next failure" />)
    expect(screen.queryByText("next_detail")).toBeNull()
  })

  it("keeps the scope code in technical details when making a reply preview", async () => {
    const { buildFriendlyErrorMessage, decodeChatErrorPayload } =
      await vi.importActual<typeof import("@/utils/chat-error-message")>("@/utils/chat-error-message")
    const message = buildFriendlyErrorMessage("request_config_scope_changed")
    const payload = decodeChatErrorPayload(message)!
    decodeChatErrorPayloadMock.mockReturnValue(payload)
    render(<PlaygroundMessage {...baseProps} message={message} messageId="failed-chat-turn" />)

    expect(screen.queryByText("request_config_scope_changed")).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Reply to message" }))
    expect(setReplyTargetMock).toHaveBeenCalledWith(expect.objectContaining({
      preview: `${payload.summary} ${payload.hint}`
    }))

    fireEvent.click(screen.getByRole("button", { name: "Show technical details" }))
    expect(screen.getByText("request_config_scope_changed")).toBeVisible()
  })

  it.each(["isStreaming", "isProcessing"] as const)("does not resurrect completion when a failed response restarts %s", activeFlag => {
    const view = render(<PlaygroundMessage {...baseProps} {...{ [activeFlag]: true }} />)
    decodeChatErrorPayloadMock.mockReturnValue({
      summary: "Request failed",
      hint: "Retry the request.",
      detail: ""
    })
    view.rerender(<PlaygroundMessage {...baseProps} message="failed response" />)
    decodeChatErrorPayloadMock.mockReturnValue(null)
    view.rerender(<PlaygroundMessage {...baseProps} message="Retrying" {...{ [activeFlag]: true }} />)
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
  })

  it.each(["<think>Only reasoning</think>", "<think>Only reasoning"])("offers recovery for a settled restored reasoning-only row: %s", async message => {
    const retry = vi.fn()
    render(<PlaygroundMessage {...baseProps} message={message} onRegenerate={retry} />)
    expect(screen.getByText(/No final answer/)).toBeInTheDocument()
    expect(screen.getByText("Only reasoning")).toBeInTheDocument()
    await userEvent.click(screen.getByRole("button", { name: /Retry/ }))
    expect(retry).toHaveBeenCalledOnce()
  })

  it.each([
    { message: "<think>Working", isStreaming: true },
    { message: "<think>Working</think>Final answer" },
    { message: "<think>Working</think>", role: "user" as const, isBot: false },
    { message: "<think>Working</think>", toolCalls: [{ id: "tool", type: "function" as const, function: { name: "lookup", arguments: "{}" } }] }
  ])("does not label active or usable output as missing final: %j", overrides => {
    render(<PlaygroundMessage {...baseProps} {...overrides} />)
    expect(screen.queryByText(/No final answer/)).not.toBeInTheDocument()
  })
  it("restores an interrupted assistant without marking its saved user interrupted", async () => {
    const saveError = createSaveMessageOnError(false, [], vi.fn(), vi.fn())
    await saveError({
      e: Object.assign(new Error("Connection dropped"), { name: "AbortError" }),
      historyId: "history-1", image: "", selectedModel: "model-1",
      userMessage: "Original question", botMessage: "Partial answer",
      userMessageId: "user-1", assistantMessageId: "assistant-1",
      isRegenerating: false,
      scopeSignal: new AbortController().signal,
      generationInfo: {
        tldw_user_message_id: "durable-user-1",
        interrupted: true,
        partialResponseSaved: true,
        streamTransportInterrupted: true,
        streamTransportInterruptionReason: "Connection dropped"
      }
    })
    const restored = formatToMessage(saveMessageMock.mock.calls.map(([row], index) => ({
      ...row, createdAt: index, id: String(row.id)
    })) as unknown as Parameters<typeof formatToMessage>[0])
    for (const message of restored) {
      render(<PlaygroundMessage {...baseProps}
        message={message.message} isBot={message.isBot} role={message.role}
        generationInfo={message.generationInfo} />)
    }
    expect(screen.getByText("Original question")).toBeInTheDocument()
    expect(screen.getAllByText("Generation was interrupted. Any text received is kept.")).toHaveLength(1)
    expect(restored.find((message) => !message.isBot)?.generationInfo).toEqual({
      tldw_user_message_id: "durable-user-1"
    })
  })

  it.each(["error", "empty", "interrupted"])(
    "uses explicit workspace recovery instead of global actions for %s responses",
    async (kind) => {
      const user = userEvent.setup()
      const retry = vi.fn()
      const switchModel = vi.fn()
      const fallback = vi.fn()
      const openGlobalSettings = vi.fn()
      window.addEventListener("tldw:open-model-settings", openGlobalSettings)
      if (kind === "error") {
        decodeChatErrorPayloadMock.mockReturnValue({ summary: "Request failed" })
      }
      try {
        render(
          <PlaygroundMessage
            {...baseProps}
            message={kind === "empty" ? "" : "Partial answer"}
            generationInfo={kind === "interrupted" ? { interrupted: true } : undefined}
            recoveryActions={[
              { id: "retry", label: "Retry same model", onClick: retry },
              { id: "switch", label: "Switch model", onClick: switchModel },
              {
                id: "fallback",
                label: "Try provider fallback",
                onClick: fallback,
                disabled: true,
                disabledReason: "Provider fallback is unavailable in this workspace."
              }
            ]}
          />
        )
        const retryButton = screen.getByRole("button", { name: "Retry same model" })
        expect(retryButton).toHaveClass("rounded-lg", "text-control", "min-h-11")
        retryButton.focus()
        await user.keyboard("{Enter}")
        await user.click(screen.getByRole("button", { name: "Switch model" }))
        const fallbackButton = screen.getByRole("button", { name: "Try provider fallback" })
        expect(fallbackButton).toBeDisabled()
        expect(fallbackButton).toHaveAccessibleDescription(
          "Provider fallback is unavailable in this workspace."
        )
        await user.click(fallbackButton)
        expect(retry).toHaveBeenCalledTimes(1)
        expect(switchModel).toHaveBeenCalledTimes(1)
        expect(fallback).not.toHaveBeenCalled()
        expect(baseProps.onRegenerate).not.toHaveBeenCalled()
        expect(openGlobalSettings).not.toHaveBeenCalled()
        expect(updateChatModelSettingMock).not.toHaveBeenCalled()
        expect(screen.queryByRole("button", { name: "Continue from partial" })).not.toBeInTheDocument()
      } finally {
        window.removeEventListener("tldw:open-model-settings", openGlobalSettings)
      }
    }
  )

  it("wires retry/switch/fallback/continue actions for explicit provider errors", async () => {
    const user = userEvent.setup()
    const onRegenerate = vi.fn()
    const onContinue = vi.fn()
    const settingsEventSpy = vi.fn()
    window.addEventListener(
      "tldw:open-model-settings",
      settingsEventSpy as EventListener
    )

    decodeChatErrorPayloadMock.mockReturnValue({
      summary: "Provider request failed",
      hint: "Try another provider",
      detail: "Rate limited"
    })

    render(
      <PlaygroundMessage
        {...baseProps}
        onRegenerate={onRegenerate}
        onContinue={onContinue}
      />
    )

    expect(screen.getByRole("alert")).toHaveTextContent("Provider request failed")

    await user.click(screen.getByRole("button", { name: "Retry same model" }))
    expect(onRegenerate).toHaveBeenCalledTimes(1)

    await user.click(screen.getByRole("button", { name: "Switch model" }))
    expect(settingsEventSpy).toHaveBeenCalledTimes(1)

    await user.click(screen.getByRole("button", { name: "Try provider fallback" }))
    expect(updateChatModelSettingMock).toHaveBeenCalledWith("apiProvider", undefined)
    expect(antdMessageApi.info).toHaveBeenCalledWith(
      "Provider override cleared. Retrying with fallback routing."
    )
    expect(onRegenerate).toHaveBeenCalledTimes(2)

    await user.click(screen.getByRole("button", { name: "Continue from partial" }))
    expect(onContinue).toHaveBeenCalledTimes(1)

    window.removeEventListener(
      "tldw:open-model-settings",
      settingsEventSpy as EventListener
    )
  })

  it("renders interruption recovery status/actions for partial non-error responses", async () => {
    const user = userEvent.setup()
    const onRegenerate = vi.fn()
    const onContinue = vi.fn()

    render(
      <PlaygroundMessage
        {...baseProps}
        onRegenerate={onRegenerate}
        onContinue={onContinue}
        generationInfo={{
          interrupted: true,
          interruptionReason: "Stream ended early"
        }}
      />
    )

    const status = screen.getByRole("status")
    expect(status).toHaveTextContent("Generation was interrupted")
    expect(status).toHaveTextContent("Stream ended early")

    await user.click(screen.getByRole("button", { name: "Retry same model" }))
    expect(onRegenerate).toHaveBeenCalledTimes(1)

    await user.click(screen.getByRole("button", { name: "Continue from partial" }))
    expect(onContinue).toHaveBeenCalledTimes(1)
  })

  it.each([
    ["voice_chat_disconnected", "Voice chat disconnected."],
    ["voice_chat_tts_error", "Could not play the voice reply."],
    ["voice_chat_error", "Voice chat stopped."]
  ])("shows readable recovery for a saved partial voice reply (%s)", (reason, description) => {
    render(<PlaygroundMessage {...baseProps} generationInfo={{ interrupted: true, interruptionReason: reason }} />)

    const status = screen.getByRole("status")
    expect(status).toHaveTextContent(description)
    expect(status).not.toHaveTextContent(reason)
  })

  it("CM-03 marks a reply cut off at the output limit and offers Continue and Retry", async () => {
    const user = userEvent.setup()
    const onRegenerate = vi.fn()
    const onContinue = vi.fn()

    render(
      <PlaygroundMessage
        {...baseProps}
        onRegenerate={onRegenerate}
        onContinue={onContinue}
        generationInfo={{ finish_reason: "length" }}
      />
    )

    const status = screen.getByRole("status", { name: "Output limit reached" })
    expect(status).toHaveTextContent("this reply may be cut off")
    expect(screen.queryByRole("button", { name: "Try provider fallback" })).not.toBeInTheDocument()

    await user.click(within(status).getByRole("button", { name: "Continue from partial" }))
    expect(onContinue).toHaveBeenCalledTimes(1)
    await user.click(within(status).getByRole("button", { name: "Retry same model" }))
    expect(onRegenerate).toHaveBeenCalledTimes(1)
  })

  it("CM-03 keeps the output-limit marker on an older reply but offers its actions only on the last one", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        currentMessageIndex={0}
        totalMessages={3}
        generationInfo={{ finish_reason: "length" }}
      />
    )

    expect(screen.getByRole("status", { name: "Output limit reached" })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Continue from partial" })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Retry same model" })).not.toBeInTheDocument()
  })

  it("CM-03 disables Continue and Retry with the reason when the reply cannot be regenerated", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        regenerateDisabledReason="This saved reply can't be regenerated here."
        generationInfo={{ finish_reason: "length" }}
      />
    )

    const status = screen.getByRole("status", { name: "Output limit reached" })
    expect(within(status).getByRole("button", { name: "Retry same model" })).toBeDisabled()
    expect(within(status).getByRole("button", { name: "Continue from partial" })).toBeDisabled()
  })

  it.each([
    ["an output-limited", { generationInfo: { finish_reason: "length" } }],
    ["an interrupted", { generationInfo: { interrupted: true } }]
  ])("CM-01 gives Continue on %s reply its own disabled reason, not Regenerate's", (_label, props) => {
    const regenerateReason = "This saved reply can't be regenerated here."
    const onContinue = vi.fn()
    const view = render(
      <PlaygroundMessage {...baseProps} {...props} onContinue={onContinue} regenerateDisabledReason={regenerateReason} continueDisabledReason={null} />
    )
    expect(screen.getByRole("button", { name: "Retry same model" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Continue from partial" })).toBeEnabled()
    fireEvent.click(screen.getByRole("button", { name: "Continue from partial" }))
    expect(onContinue).toHaveBeenCalledTimes(1)
    const continueReason = "This saved reply can't be continued here."
    view.rerender(
      <PlaygroundMessage {...baseProps} {...props} regenerateDisabledReason={null} continueDisabledReason={continueReason} />
    )
    expect(screen.getByRole("button", { name: "Continue from partial" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Continue from partial" })).toHaveAttribute("title", continueReason)
    expect(screen.getByRole("button", { name: "Retry same model" })).toBeEnabled()
  })

  it.each([
    ["a complete reply", { isBot: true, generationInfo: { finish_reason: "stop" } }],
    ["a user message", { isBot: false, role: "user" as const, generationInfo: { finish_reason: "length" } }],
    ["a saved reply with its own status", { generationInfo: { finish_reason: "length" }, metadataExtra: { generation_status: "complete" } }]
  ])("CM-03 does not mark %s as cut off", (_label, props) => {
    render(<PlaygroundMessage {...baseProps} {...props} />)
    expect(screen.queryByText("Output limit reached")).not.toBeInTheDocument()
  })

  it.each([
    ["length", "Output limit reached"],
    ["interrupted", "Interrupted"]
  ])("CM-03 offers Continue and Retry on a saved %s reply whose actions run on the server", async (status, label) => {
    const user = userEvent.setup()
    const onRegenerate = vi.fn()
    const onContinue = vi.fn()

    render(
      <PlaygroundMessage
        {...baseProps}
        onRegenerate={onRegenerate}
        onContinue={onContinue}
        savedStatusActions
        metadataExtra={{ generation_status: status }}
      />
    )

    const notice = screen.getByRole("status", { name: label })
    expect(notice).toHaveTextContent("The saved content is kept.")
    await user.click(within(notice).getByRole("button", { name: "Continue from partial" }))
    expect(onContinue).toHaveBeenCalledTimes(1)
    await user.click(within(notice).getByRole("button", { name: "Retry same model" }))
    expect(onRegenerate).toHaveBeenCalledTimes(1)
  })

  it.each([
    ["stopped", "Stopped", { metadataExtra: { generation_status: "stopped" } }],
    ["failed", "Generation failed", { metadataExtra: { generation_status: "error" } }],
    ["older", "Output limit reached", { metadataExtra: { generation_status: "length" }, currentMessageIndex: 0, totalMessages: 3 }],
    ["busy", "Output limit reached", { metadataExtra: { generation_status: "length" }, isProcessing: true }]
  ])("CM-03 keeps a %s saved reply's status passive", (_label, statusLabel, props) => {
    render(<PlaygroundMessage {...baseProps} savedStatusActions {...props} />)
    expect(screen.getByRole("status", { name: statusLabel })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Retry same model" })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Continue from partial" })).not.toBeInTheDocument()
  })

  it.each(["length", "interrupted"] as const)(
    "keeps a saved %s reply passive when the workspace explicitly suppresses recovery",
    (status) => {
      render(
        <PlaygroundMessage
          {...baseProps}
          savedStatusActions
          metadataExtra={{ generation_status: status }}
          recoveryActions={[]}
        />
      )
      expect(screen.getByRole("status")).toHaveTextContent("The saved content is kept.")
      for (const name of ["Retry same model", "Switch model", "Continue from partial"])
        expect(screen.queryByRole("button", { name })).not.toBeInTheDocument()
    }
  )

  it("renders recovery for completed assistant turns with no visible text", async () => {
    const user = userEvent.setup()
    const onRegenerate = vi.fn()
    const settingsEventSpy = vi.fn()
    window.addEventListener(
      "tldw:open-model-settings",
      settingsEventSpy as EventListener
    )
    try {
      render(
        <PlaygroundMessage
          {...baseProps}
          message=""
          onRegenerate={onRegenerate}
        />
      )

      const status = screen.getByRole("status", {
        name: "No response text was returned."
      })
      expect(status).toHaveTextContent("No response text was returned.")
      expect(status).toHaveTextContent(
        "The request completed, but the assistant did not return visible content."
      )

      await user.click(screen.getByRole("button", { name: "Retry same model" }))
      expect(onRegenerate).toHaveBeenCalledTimes(1)

      await user.click(screen.getByRole("button", { name: "Switch model" }))
      expect(settingsEventSpy).toHaveBeenCalledTimes(1)

      await user.click(screen.getByRole("button", { name: "Try provider fallback" }))
      expect(updateChatModelSettingMock).toHaveBeenCalledWith("apiProvider", undefined)
      expect(onRegenerate).toHaveBeenCalledTimes(2)
    } finally {
      window.removeEventListener(
        "tldw:open-model-settings",
        settingsEventSpy as EventListener
      )
    }
  })

  it("renders a compact partial-save marker when stream transport drops after partial output", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        generationInfo={{
          streamTransportInterrupted: true,
          partialResponseSaved: true,
          streamTransportInterruptionReason:
            "Could not establish connection. Receiving end does not exist."
        }}
      />
    )

    expect(
      screen.getByText("Connection dropped. Partial response saved.")
    ).toBeInTheDocument()
  })

  it("renders an image artifact event card with prompt and runtime metadata", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        message=""
        message_type={IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE}
        images={["data:image/png;base64,AAAA"]}
        generationInfo={{
          image_generation: {
            request: {
              prompt: "portrait of Lana smiling at golden hour",
              backend: "comfyui",
              width: 1024,
              height: 1024,
              format: "png",
              steps: 28,
              cfgScale: 6.5,
              sampler: "Euler a"
            },
            source: "generate-modal",
            refine: {
              model: "gpt-4o-mini",
              latencyMs: 842,
              diffStats: {
                baselineSegments: 4,
                candidateSegments: 5,
                sharedSegments: 3,
                overlapRatio: 0.6,
                addedCount: 2,
                removedCount: 1
              }
            },
            sync: {
              mode: "on",
              policy: "inherit",
              status: "synced"
            }
          }
        }}
      />
    )

    expect(screen.getByTestId("playground-image-event-card")).toBeInTheDocument()
    expect(screen.getByTestId("playground-image-event-prompt")).toHaveTextContent(
      "portrait of Lana smiling at golden hour"
    )
    expect(screen.getByText("Backend: comfyui")).toBeInTheDocument()
    expect(screen.getByText("Size: 1024x1024")).toBeInTheDocument()
    expect(screen.getByText("Steps: 28")).toBeInTheDocument()
    expect(screen.getByText("CFG: 6.5")).toBeInTheDocument()
    expect(screen.getByText("Generate menu")).toBeInTheDocument()
    expect(screen.getByText("Mirrored to server")).toBeInTheDocument()
    expect(
      screen.getByText("Refined with gpt-4o-mini (842 ms)")
    ).toBeInTheDocument()
  })

  it("does not render image artifact event metadata when generation payload is absent", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        message="regular assistant reply"
        message_type={IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE}
        generationInfo={{}}
      />
    )

    expect(
      screen.queryByTestId("playground-image-event-card")
    ).not.toBeInTheDocument()
  })

  it("renders image variant controls and compare preview for grouped image events", async () => {
    const user = userEvent.setup()
    const onSelectImageVariant = vi.fn()
    const onKeepImageVariant = vi.fn()
    const onDeleteImageVariant = vi.fn()
    const onDeleteAllImageVariants = vi.fn()

    render(
      <PlaygroundMessage
        {...baseProps}
        message=""
        messageId="image-assistant"
        message_type={IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE}
        images={["data:image/png;base64,BBBB"]}
        variants={[
          {
            id: "variant-1",
            message: "",
            images: ["data:image/png;base64,AAAA"]
          },
          {
            id: "variant-2",
            message: "",
            images: ["data:image/png;base64,BBBB"]
          }
        ]}
        activeVariantIndex={1}
        generationInfo={{
          image_generation: {
            request: {
              prompt: "portrait of Lana smiling at golden hour",
              backend: "comfyui"
            },
            source: "generate-modal"
          }
        }}
        onSelectImageVariant={onSelectImageVariant}
        onKeepImageVariant={onKeepImageVariant}
        onDeleteImageVariant={onDeleteImageVariant}
        onDeleteAllImageVariants={onDeleteAllImageVariants}
      />
    )

    expect(screen.getByTestId("playground-image-variant-strip")).toBeInTheDocument()

    await user.click(screen.getByTestId("playground-image-variant-select-0"))
    expect(onSelectImageVariant).toHaveBeenCalledWith({
      messageId: "image-assistant",
      variantIndex: 0
    })

    const keep = screen.getByTestId("playground-image-variant-keep-active")
    expect(keep).toHaveClass("text-primary", "focus-visible:ring-focus")
    await user.click(keep)
    expect(onKeepImageVariant).toHaveBeenCalledWith({
      messageId: "image-assistant",
      variantIndex: 1
    })

    await user.click(screen.getByTestId("playground-image-variant-delete-0"))
    expect(onDeleteImageVariant).toHaveBeenCalledWith({
      messageId: "image-assistant",
      variantIndex: 0
    })

    const compare = screen.getByTestId("playground-image-variant-compare-0")
    expect(compare).toHaveClass("text-control", "min-h-7")
    expect(compare).toHaveAttribute("aria-expanded", "false")
    await user.click(compare)
    expect(compare).toHaveAttribute("aria-expanded", "true")
    expect(screen.getByText("Active")).toHaveClass("text-label", "uppercase")
    expect(
      screen.getByTestId("playground-image-variant-compare-preview")
    ).toBeInTheDocument()

    await user.click(screen.getByTestId("playground-image-variant-delete-all"))
    expect(onDeleteAllImageVariants).toHaveBeenCalledWith({
      messageId: "image-assistant"
    })
  })
})


it('opens a user editor from timeline navigation when portrait cards own rendering', () => {
  render(<PlaygroundMessage {...baseProps} isBot={false} role="user" messageId="timeline-user" message="Selected user row" />)
  act(() => window.dispatchEvent(new CustomEvent('tldw:edit-message', { detail: { messageId: 'timeline-user' } })))
  expect(screen.getByRole('textbox')).toBeInTheDocument()
})

for (const initialPortraits of [true, false]) {
  it.each(["save", "cancel"])(
    `keeps the active editor and draft while portrait preference changes from ${initialPortraits} until %s`,
    async (action) => {
      const user = userEvent.setup()
      storedPreferences.set("chatShowCharacterPortraits", initialPortraits)
      const submit = vi.fn()
      const props = {
        ...baseProps,
        isBot: false,
        role: "user" as const,
        messageId: "stable-user",
        message: "Original row",
        onEditFormSubmit: submit
      }
      const view = render(<PlaygroundMessage {...props} />)
      act(() =>
        window.dispatchEvent(
          new CustomEvent("tldw:edit-message", {
            detail: { messageId: "stable-user" }
          })
        )
      )
      const editor = screen.getByRole("textbox")
      await user.clear(editor)
      await user.type(editor, "Retained authored draft")
      storedPreferences.set("chatShowCharacterPortraits", !initialPortraits)
      view.rerender(<PlaygroundMessage {...props} />)
      expect(screen.getByRole("textbox")).toBe(editor)
      expect(editor).toHaveValue("Retained authored draft")
      await user.click(
        screen.getByRole("button", { name: action })
      )
      if (action === "save")
        expect(submit).toHaveBeenCalledWith(
          "Retained authored draft",
          false,
          expect.any(Function),
          expect.any(Function)
        )
      else expect(submit).not.toHaveBeenCalled()
      expect(screen.queryByRole("textbox")).not.toBeInTheDocument()
      expect(screen.getByTestId("chat-message").tagName).toBe(
        initialPortraits ? "DIV" : "ARTICLE"
      )
      storedPreferences.clear()
    }
  )
}

it.each([true, false])(
  "keeps a same-text replacement target after an old edit acknowledges, portraits=%s",
  async (portraits) => {
    const user = userEvent.setup()
    storedPreferences.set("chatShowCharacterPortraits", portraits)
    storedPreferences.set("userChatBubble", true)
    let acknowledge!: (result: unknown) => void
    const persisted = new Promise<unknown>((resolve) => {
      acknowledge = resolve
    })
    void persisted.catch(() => undefined)
    const submit = vi.fn(() => persisted)
    const props = {
      ...baseProps,
      isBot: false,
      role: "user" as const,
      messageId: "target-A",
      message: "Same message",
      onEditFormSubmit: submit
    }
    try {
      const view = render(<PlaygroundMessage {...props} />)
      act(() =>
        window.dispatchEvent(
          new CustomEvent("tldw:edit-message", {
            detail: { messageId: "target-A" }
          })
        )
      )
      await user.clear(screen.getByRole("textbox"))
      await user.type(screen.getByRole("textbox"), "Older authored draft")
      fireEvent.click(screen.getByRole("button", { name: "save" }))
      expect(submit).toHaveBeenCalledExactlyOnceWith("Older authored draft", false, expect.any(Function), expect.any(Function))
      expect(screen.getByRole("textbox")).toHaveValue("Older authored draft")

      view.rerender(<PlaygroundMessage {...props} messageId="target-B" />)
      expect(screen.getByRole("textbox")).toHaveValue("Same message")
      await user.clear(screen.getByRole("textbox"))
      await user.type(screen.getByRole("textbox"), "Replacement draft")
      await act(async () => acknowledge({ status: "submitted" }))
      expect(screen.getByRole("textbox")).toHaveValue("Replacement draft")
    } finally {
      await act(async () => {
        acknowledge({ status: "submitted" })
        await persisted
      })
      storedPreferences.clear()
    }
  }
)

// Keep the real parent, timeline, message and edit form together for reconciliation.
const parentChat = vi.hoisted(() => ({
  messages: [] as Array<{
    id: string
    message: string
    name: string
    isBot: boolean
    role: string
    metadataExtra?: React.ComponentProps<typeof PlaygroundMessage>["metadataExtra"]
  }>,
  historyId: "identity-chat",
  editMessage: vi.fn()
}))
vi.mock("@/hooks/useMessage", () => ({
  useMessage: () => ({
    ...parentChat,
    temporaryChat: false,
    streaming: false,
    isProcessing: false,
    setMessages: vi.fn(),
    regenerateLastMessage: vi.fn()
  })
}))
vi.mock("@/store/webui", () => ({ useWebUI: () => ({ ttsEnabled: false }) }))
vi.mock("@tanstack/react-virtual", () => ({
  useVirtualizer: (options: {
    count: number
    getItemKey?: (index: number) => unknown
  }) => ({
    getVirtualItems: () =>
      Array.from({ length: options.count }, (_, index) => ({
        index,
        key: options.getItemKey?.(index) ?? index,
        start: index * 120
      })),
    getTotalSize: () => options.count * 120,
    measureElement: () => {},
    getOffsetForIndex: () => [0, "center"],
    scrollToOffset: vi.fn()
  })
}))
vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => ({
    ...parentChat,
    compareMode: false,
    compareFeatureEnabled: false,
    streaming: false,
    isProcessing: false,
    setMessages: vi.fn(),
    onSubmit: vi.fn()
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
vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [null]
}))
vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => antdMessageApi
}))
vi.mock("@/hooks/chat/useDynamicUIActionBridge", () => ({
  useDynamicUIActionBridge: () => vi.fn()
}))

it.each([false, true])(
  "real parent preserves a moving editor through removal/reorder, bubble=%s",
  async (bubble) => {
    storedPreferences.set("chatShowCharacterPortraits", !bubble)
    storedPreferences.set("userChatBubble", true)
    parentChat.historyId = "identity-chat"
    const row = (id: string) => ({
      id,
      message: `Original ${id}`,
      name: "You",
      isBot: false,
      role: "user"
    })
    parentChat.messages = [row("before"), row("retained"), row("after")]
    const submitted: Array<{ id: string; value: string; send: boolean }> = []
    parentChat.editMessage
      .mockReset()
      .mockImplementation((index, value, _isUser, send) => {
        submitted.push({ id: parentChat.messages[index].id, value, send })
      })
    const view = render(<PlaygroundChat />)
    const user = userEvent.setup()
    act(() =>
      window.dispatchEvent(
        new CustomEvent("tldw:edit-message", {
          detail: { messageId: "retained" }
        })
      )
    )
    const editor = screen.getByRole("textbox")
    const form = editor.closest("form")
    await user.clear(editor)
    await user.type(editor, "retained unsaved draft")
    parentChat.messages = parentChat.messages.slice(1)
    view.rerender(<PlaygroundChat />)
    expect(screen.getByRole("textbox")).toBe(editor)
    expect(editor.closest("form")).toBe(form)
    expect(editor).toHaveValue("retained unsaved draft")
    parentChat.messages = [...parentChat.messages].reverse()
    view.rerender(<PlaygroundChat />)
    expect(screen.getByRole("textbox")).toBe(editor)
    await user.click(screen.getByRole("button", { name: "save" }))
    expect(submitted).toEqual([
      { id: "retained", value: "retained unsaved draft", send: false }
    ])
    act(() =>
      window.dispatchEvent(
        new CustomEvent("tldw:edit-message", {
          detail: { messageId: "retained" }
        })
      )
    )
    const cancelEditor = screen.getByRole("textbox")
    await user.clear(cancelEditor)
    await user.type(cancelEditor, "cancel draft")
    parentChat.messages = [...parentChat.messages].reverse()
    view.rerender(<PlaygroundChat />)
    expect(screen.getByRole("textbox")).toBe(cancelEditor)
    await user.click(
      screen.getByRole("button", { name: "cancel" })
    )
    expect(submitted).toHaveLength(1)
    expect(screen.queryByRole("textbox")).toBeNull()
    act(() =>
      window.dispatchEvent(
        new CustomEvent("tldw:edit-message", {
          detail: { messageId: "retained" }
        })
      )
    )
    await user.type(screen.getByRole("textbox"), " private old owner")
    parentChat.historyId = "replacement-owner"
    view.rerender(<PlaygroundChat />)
    expect(screen.queryByRole("textbox")).toBeNull()
    storedPreferences.clear()
  }
)


it.each([false, true])(
  "real parent returns its held Save outcome and keeps a rejected draft, bubble=%s",
  async (bubble) => {
    storedPreferences.set("chatShowCharacterPortraits", !bubble)
    storedPreferences.set("userChatBubble", true)
    parentChat.historyId = "ack-chat"
    parentChat.messages = [
      {
        id: "ack-user",
        message: "Original row",
        name: "You",
        isBot: false,
        role: "user"
      }
    ]
    let reject!: (error: unknown) => void
    const held = new Promise<unknown>((_accept, refuse) => {
      reject = refuse
    })
    void held.catch(() => {})
    parentChat.editMessage.mockReset().mockReturnValue(held)
    render(<PlaygroundChat />)
    act(() =>
      window.dispatchEvent(
        new CustomEvent("tldw:edit-message", {
          detail: { messageId: "ack-user" }
        })
      )
    )
    const editor = screen.getByRole('textbox')
    fireEvent.change(editor, { target: { value: "Exact preserved edit  \n" } })
    fireEvent.click(screen.getByRole("button", { name: "save" }))
    try {
      expect(screen.queryByRole("textbox")).toBe(editor)
      expect(editor).toHaveValue("Exact preserved edit  \n")
    } finally {
      await act(async () => {
        reject(new Error("Current edit refused"))
        await held.catch(() => {})
      })
    }
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Your edited text is kept"
      )
    )
    expect(screen.getByRole("textbox")).toHaveValue("Exact preserved edit  \n")
    expect(parentChat.messages[0].message).toBe("Original row")
    parentChat.editMessage.mockResolvedValue({ status: "submitted" })
    fireEvent.click(screen.getByRole("button", { name: "save" }))
    await waitFor(() => expect(screen.queryByRole("textbox")).toBeNull())
    expect(parentChat.editMessage).toHaveBeenLastCalledWith(
      0,
      "Exact preserved edit  \n",
      true,
      false,
      expect.any(Function),
      expect.any(Function)
    )
    storedPreferences.clear()
  }
)

it.each([false, true])(
  "replacing a same-text message retires its old editor acknowledgement, bubble=%s",
  async (bubble) => {
    storedPreferences.set("chatShowCharacterPortraits", !bubble)
    storedPreferences.set("userChatBubble", true)
    let release!: (result: unknown) => void
    const held = new Promise<unknown>((resolve) => {
      release = resolve
    })
    const closeProps = {
      ...baseProps,
      isBot: false,
      role: "user" as const,
      message: "Same original text",
      messageId: "first",
      onEditFormSubmit: () => held
    }
    const view = render(<PlaygroundMessage {...closeProps} />)
    act(() =>
      window.dispatchEvent(
        new CustomEvent("tldw:edit-message", { detail: { messageId: "first" } })
      )
    )
    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "First edited text" }
    })
    fireEvent.click(screen.getByRole("button", { name: "save" }))
    view.rerender(<PlaygroundMessage {...closeProps} messageId="second" />)
    act(() =>
      window.dispatchEvent(
        new CustomEvent("tldw:edit-message", {
          detail: { messageId: "second" }
        })
      )
    )
    expect(screen.getByRole("textbox")).toHaveValue("Same original text")
    await act(async () => {
      release({ status: "submitted" })
      await held
    })
    expect(screen.getByRole("textbox")).toHaveValue("Same original text")
    fireEvent.change(screen.getByRole("textbox"), {
      target: { value: "Second edited text" }
    })
    expect(screen.getByRole("textbox")).toHaveValue("Second edited text")
    storedPreferences.clear()
  }
)

it("the compact body returns its held Save outcome and retains a rejected draft", async () => {
  storedPreferences.set("chatShowCharacterPortraits", true)
  parentChat.historyId = "compact-ack-chat"
  parentChat.messages = [
    {
      id: "compact-ack-user",
      message: "Original compact row",
      name: "You",
      isBot: false,
      role: "user"
    }
  ]
  let reject!: (error: unknown) => void
  const held = new Promise<unknown>((_accept, refuse) => {
    reject = refuse
  })
  void held.catch(() => {})
  parentChat.editMessage.mockReset().mockReturnValue(held)
  render(<SidePanelBody />)
  act(() =>
    window.dispatchEvent(
      new CustomEvent("tldw:edit-message", {
        detail: { messageId: "compact-ack-user" }
      })
    )
  )
  const editor = screen.getByRole("textbox")
  fireEvent.change(editor, { target: { value: "Exact compact edit  \n" } })
  fireEvent.click(screen.getByRole("button", { name: "save" }))
  try {
    expect(screen.queryByRole("textbox")).toBe(editor)
    expect(editor).toHaveValue("Exact compact edit  \n")
  } finally {
    await act(async () => {
      reject(new Error("Compact edit refused"))
      await held.catch(() => {})
    })
  }
  expect(screen.getByRole("alert")).toHaveTextContent(
    "Your edited text is kept"
  )
  expect(screen.getByRole("textbox")).toHaveValue("Exact compact edit  \n")
  expect(parentChat.messages[0].message).toBe("Original compact row")
  storedPreferences.clear()
})


describe("PlaygroundMessage recorded response presentation", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    decodeChatErrorPayloadMock.mockReturnValue(null)
  })

  it("moves transcript focus to the reply named with its recorded model", () => {
    parentChat.messages = [
      { id: "question", message: "A question", name: "You", isBot: false, role: "user" },
      {
        id: "reply",
        message: "A recorded reply",
        name: "Assistant",
        isBot: true,
        role: "assistant",
        metadataExtra: { model_id: "custom_openai_api:recorded-model" }
      }
    ]
    render(<PlaygroundChat />)

    const transcript = screen.getByRole("log", { name: "Chat messages" })
    transcript.focus()
    fireEvent.keyDown(transcript, { altKey: true, key: "ArrowUp" })

    expect(within(transcript).getByRole("article", {
      name: "Assistant message 2 of 2, model recorded-model"
    })).toHaveFocus()
  })

  it.each(["web-chat", "extension-sidepanel", "workspace"] as const)(
    "names the focused reply with its role, position and recorded model on %s",
    (dynamicUISurface) => {
      render(
        <PlaygroundMessage
          {...baseProps}
          dynamicUISurface={dynamicUISurface}
          currentMessageIndex={3}
          totalMessages={16}
          name="Iris"
          modelName="Iris"
          generationInfo={{ model: "older-model", resolved_model: "older-resolved-model" }}
          metadataExtra={{ model_id: "custom_openai_api:recorded-model", generation_status: "complete" }}
        />
      )

      const reply = screen.getByRole("article", {
        name: "Assistant message 4 of 16, model recorded-model"
      })
      reply.focus()
      expect(reply).toHaveFocus()
    }
  )

  it.each([
    { model: "requested", resolved_model: "tldw:actual" },
    { model_name: "auto", routing: { resolvedModel: "tldw:actual" } },
    { model: "requested", resolvedModel: "", routing: { resolved_model: "tldw:actual" } }
  ])("announces the routed reply model instead of the request: %j", generationInfo => {
    render(<PlaygroundMessage {...baseProps} generationInfo={generationInfo} />)
    expect(screen.getByRole("article")).toHaveAccessibleName("Assistant message 1 of 1, model actual")
    expect(screen.getByTestId("message-model-badge")).toHaveTextContent(/^actual$/)
    expect(screen.getByTestId("message-model-badge")).toHaveAttribute("title", "actual")
    expect(screen.getByTestId("message-fallback-audit")).toHaveTextContent("Using: actual")
  })

  it("keeps the recorded model and stale route provider separate", () => {
    render(<PlaygroundMessage {...baseProps}
      metadataExtra={{ model_id: "tldw:qwen:7b" }}
      generationInfo={{ model: "older", resolved_provider: "old-provider" }}
    />)
    expect(screen.getByTestId("message-model-badge")).toHaveTextContent(/^qwen:7b$/)
    expect(screen.getByTestId("message-fallback-audit")).toHaveTextContent(/^Using: qwen:7b$/)
  })

  it("includes the model saved by older routing metadata in the reply label", () => {
    render(
      <PlaygroundMessage {...baseProps} generationInfo={{ routing: { resolved_model: "tldw:legacy-model" } }} />
    )

    expect(screen.getByRole("article", {
      name: "Assistant message 1 of 1, model legacy-model"
    })).toBeInTheDocument()
  })

  it.each([
    {},
    { generationInfo: { model: "tldw:auto" } },
    { metadataExtra: { model_id: "tldw:unknown" } }
  ])(
    "keeps the reply label to role and position when no actual model is recorded: %j",
    (provenance) => {
      render(<PlaygroundMessage {...baseProps} {...provenance} name="Iris" modelName="Iris" />)

      expect(screen.getByRole("article", { name: "Assistant message 1 of 1" })).toBeInTheDocument()
    }
  )

  it("keeps the model out of system message labels", () => {
    render(<PlaygroundMessage {...baseProps} role="system" generationInfo={{ model: "reply-model" }} />)

    expect(screen.getByRole("article", { name: "System message 1 of 1" })).toBeInTheDocument()
  })

  it("shows the saved response model and usage instead of current or legacy values", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        generationInfo={{
          model: "legacy-model",
          usage: { total_tokens: 99 },
          cost_usd: 99
        }}
        metadataExtra={{
          model_id: "saved-model",
          provider: "saved-provider",
          generation_status: "complete",
          finish_reason: "stop",
          usage: { prompt_tokens: 11, completion_tokens: 2, total_tokens: 13 }
        }}
      />
    )
    expect(screen.getByTestId("message-model-badge")).toHaveTextContent(
      "saved-model"
    )
    expect(screen.getByTestId("message-model-badge")).toHaveAttribute(
      "title",
      "saved-provider · saved-model"
    )
    expect(screen.getByText(/13.*tok/)).toBeInTheDocument()
    expect(screen.queryByText(/99.*tok/)).not.toBeInTheDocument()
    expect(screen.queryByText(/\$99/)).not.toBeInTheDocument()
  })

  it("does not pair a recorded provider with an unrecorded legacy model or cost", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        generationInfo={{
          model: "legacy-model",
          usage: { total_tokens: 99 },
          cost_usd: 99
        }}
        metadataExtra={{
          generation_status: "complete",
          provider: "saved-provider"
        }}
      />
    )
    expect(screen.getByTestId("message-model-badge")).toHaveAttribute(
      "title",
      "legacy-model"
    )
    expect(
      screen.queryByText(/saved-provider.*legacy-model|\$99/)
    ).not.toBeInTheDocument()
  })

  it.each([{ model_id: "saved-model" }, { provider: "saved-provider" }])(
    "does not attach unrecorded legacy usage to recorded provenance %o",
    (metadata) => {
      render(
        <PlaygroundMessage
          {...baseProps}
          generationInfo={{
            model: "legacy-model",
            usage: { total_tokens: 99 }
          }}
          metadataExtra={{ generation_status: "complete", ...metadata }}
        />
      )
      expect(screen.queryByText(/99.*tok/)).not.toBeInTheDocument()
    }
  )

  it.each([
    ["interrupted", "Interrupted"],
    ["stopped", "Stopped"],
    ["length", "Output limit reached"],
    ["error", "Generation failed"]
  ])(
    "shows saved %s status without granting local recovery actions",
    (status, label) => {
      render(
        <PlaygroundMessage
          {...baseProps}
          metadataExtra={{
            generation_status: status,
            model_id: "saved-model",
            interrupted: true,
            stopped: true,
            canRetry: true,
            local_history: { generationInfo: { interrupted: true } }
          }}
        />
      )
      expect(screen.getByRole("status")).toHaveTextContent(label)
      expect(
        screen.queryByRole("button", { name: "Retry same model" })
      ).not.toBeInTheDocument()
      expect(
        screen.queryByRole("button", { name: "Continue from partial" })
      ).not.toBeInTheDocument()
    }
  )

  it.each(["", "<think>Unfinished reasoning</think>"])(
    "keeps a recorded partial passive with content %s",
    (message) => {
      render(
        <PlaygroundMessage
          {...baseProps}
          message={message}
          metadataExtra={{ generation_status: "interrupted" }}
        />
      )
      expect(screen.getByRole("status")).toHaveTextContent("Interrupted")
      expect(
        screen.queryByRole("button", { name: "Retry same model" })
      ).not.toBeInTheDocument()
    }
  )

  it("does not announce successful completion when the saved stream ended partially", () => {
    const view = render(<PlaygroundMessage {...baseProps} isStreaming />)
    view.rerender(
      <PlaygroundMessage
        {...baseProps}
        metadataExtra={{ generation_status: "stopped" }}
      />
    )
    expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
    expect(screen.getByRole("status")).toHaveTextContent("Stopped")
  })

  it("keeps recorded zero usage instead of falling back to old usage", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        generationInfo={{ usage: { total_tokens: 99 } }}
        metadataExtra={{
          generation_status: "complete",
          usage: { total_tokens: 0 }
        }}
      />
    )
    expect(screen.getByText("0 tokens")).toBeInTheDocument()
    expect(screen.queryByText(/99.*tok/)).not.toBeInTheDocument()
  })

  it.each([
    [{ total_tokens: 13 }, "13 tokens"],
    [{ prompt_tokens: 11 }, "11 prompt"]
  ])("shows only reported saved usage fields %o", (usage, label) => {
    render(
      <PlaygroundMessage
        {...baseProps}
        generationInfo={{
          usage: { prompt_tokens: 99, completion_tokens: 99, total_tokens: 198 }
        }}
        metadataExtra={{ generation_status: "complete", usage }}
      />
    )
    expect(screen.getByText(label as string)).toBeInTheDocument()
    expect(
      screen.queryByText(/0 completion|99 prompt|198 tokens/)
    ).not.toBeInTheDocument()
  })

  it.each([
    { isProcessing: true, isStreaming: false },
    { isProcessing: false, isStreaming: true }
  ])("keeps saved status passive while another turn is busy %o", (busy) => {
    const savedProps = {
      ...baseProps,
      currentMessageIndex: 0,
      totalMessages: 3,
      generationInfo: { interrupted: true, stopped: true },
      metadataExtra: { generation_status: "stopped" }
    }
    const view = render(<PlaygroundMessage {...savedProps} />)
    view.rerender(<PlaygroundMessage {...savedProps} {...busy} />)
    expect(screen.getByRole("status")).toHaveTextContent("Stopped")
    expect(
      screen.queryByRole("button", { name: "Retry same model" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Continue from partial" })
    ).not.toBeInTheDocument()
  })

  it("does not attribute a saved stop to the current user", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        metadataExtra={{ generation_status: "stopped" }}
      />
    )
    expect(screen.getByRole("status")).toHaveTextContent(
      "This reply was stopped. The saved content is kept."
    )
    expect(
      screen.queryByText(
        "You stopped this reply. What it wrote so far is kept."
      )
    ).not.toBeInTheDocument()
  })

  it.each(["Saved answer", "", "<think>Reasoning only</think>"])(
    "keeps a recorded complete response from inheriting private recovery with content %s",
    (message) => {
      render(
        <PlaygroundMessage
          {...baseProps}
          message={message}
          generationInfo={{ interrupted: true, stopped: true }}
          metadataExtra={{ generation_status: "complete" }}
        />
      )
      expect(screen.queryByText("Interrupted")).not.toBeInTheDocument()
      expect(screen.queryByText("Stopped")).not.toBeInTheDocument()
      expect(
        screen.queryByRole("button", { name: "Retry same model" })
      ).not.toBeInTheDocument()
    }
  )

  it("keeps typed image-event presentation separate from text-generation metadata", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        message_type={IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE}
        generationInfo={{ model: "image-model" }}
        metadataExtra={{
          model_id: "text-model",
          generation_status: "interrupted"
        }}
      />
    )
    expect(screen.getByTestId("message-model-badge")).toHaveTextContent(
      "image-model"
    )
    expect(screen.queryByText("Interrupted")).not.toBeInTheDocument()
  })
})

it("reads recorded response provenance after the real server fallback mapper", async () => {
  decodeChatErrorPayloadMock.mockReturnValue(null)
  const { mapServerChatMessagesToPlaygroundMessages } = await vi.importActual<
    typeof import("@/hooks/chat/useServerChatLoader")
  >("@/hooks/chat/useServerChatLoader")
  const [message] = mapServerChatMessagesToPlaygroundMessages({
    assistantName: "Mira",
    characterId: "4",
    serverMessages: [
      {
        id: "recorded-reply",
        role: "assistant",
        content: "Saved partial response.",
        created_at: "2026-10-07T12:00:00Z",
        metadata_extra: {
          generation_status: "length",
          model_id: "saved-model",
          provider: "openai"
        }
      }
    ]
  })
  render(<PlaygroundMessage {...baseProps} {...message} />)
  expect(screen.getByTestId("message-model-badge")).toHaveTextContent(
    "saved-model"
  )
  expect(screen.getByRole("status")).toHaveTextContent("Output limit reached")
  expect(
    screen.queryByRole("button", { name: "Retry same model" })
  ).not.toBeInTheDocument()
})

it("reads captured native metadata without importing private local recovery fields", async () => {
  decodeChatErrorPayloadMock.mockReturnValue(null)
  const { formatSelectedHistory } =
    await vi.importActual<typeof import("@/db/dexie/helpers")>(
      "@/db/dexie/helpers"
    )
  const nodes = [
    { id: "u", revision: "1", role: "user", parent_id: null, settled: true },
    { id: "a", revision: "1", role: "assistant", parent_id: "u", settled: true }
  ]
  const capture: import("@/types/history-selection").HistorySelectionCaptureV1 =
    {
      status: "captured",
      purpose: "send",
      storage_context_digest: "storage",
      rows: nodes,
      snapshot: {
        version: 1,
        owner_key: "native-owner",
        conversation_id: "chat",
        nodes,
        fences: { conversation: "c", history: "h", settings: "s" },
        source_digest: "source",
        storage_context_digest: "storage",
        interpretation_status: { kind: "parent_graph_v1" }
      },
      view: {
        view_session_id: "view",
        owner_key: "native-owner",
        conversation_id: "chat",
        interpretation: { kind: "parent_graph_v1" },
        cursor: { kind: "after_message", message_id: "a" },
        selection_revision: 1
      },
      selected_content: [
        { id: "u", revision: "1", message: "Question", images: [] },
        {
          id: "a",
          revision: "1",
          message: "Saved partial.",
          images: [],
          extra_metadata: {
            generation_status: "interrupted",
            model_id: "saved-model",
            provider: "openai",
            local_history: {
              generationInfo: { interrupted: true, stopped: true },
              modelId: "private-model"
            }
          }
        }
      ]
    }
  const before = structuredClone(capture)
  const message = formatSelectedHistory(capture).messages[1]
  render(<PlaygroundMessage {...baseProps} {...message} />)
  expect(screen.getByTestId("message-model-badge")).toHaveTextContent(
    "saved-model"
  )
  expect(screen.getByRole("status")).toHaveTextContent("Interrupted")
  expect(
    screen.queryByRole("button", { name: "Retry same model" })
  ).not.toBeInTheDocument()
  expect(capture).toEqual(before)
})

it("reads recorded response metadata after the actual compact server mapper", () => {
  decodeChatErrorPayloadMock.mockReturnValue(null)
  // Execute the private mapper source, with its real normalization dependencies.
  // Existing mounted compact suites qualify loading/tab ownership separately.
  const route = ts.createSourceFile(
    "sidepanel-chat.tsx",
    readFileSync(
      path.resolve(__dirname, "../../../../routes/sidepanel-chat.tsx"),
      "utf8"
    ),
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX
  )
  const names = ["normalizeServerChatMessageId", "mapServerChatMessages"]
  const declarations = route.statements
    .filter(ts.isVariableStatement)
    .filter((statement) =>
      statement.declarationList.declarations.some((declaration) =>
        names.includes(declaration.name.getText(route))
      )
    )
  expect(declarations).toHaveLength(2)
  const compiled = ts.transpileModule(
    declarations.map((declaration) => declaration.getText(route)).join("\n") +
      "\nreturn mapServerChatMessages",
    { compilerOptions: { target: ts.ScriptTarget.ES2022 } }
  ).outputText
  const map = new Function(
    "normalizeChatRole",
    "normalizeMessageMetadataExtra",
    compiled
  )(normalizeChatRole, normalizeMessageMetadataExtra)
  const source = [
    {
      id: "compact-reply",
      role: "assistant",
      content: "Saved compact partial.",
      created_at: "2026-10-07T12:00:00Z",
      metadata_extra: {
        model_id: "compact-model",
        provider: "openai",
        generation_status: "stopped"
      }
    }
  ]
  const before = structuredClone(source)
  const result = map(source)
  render(<PlaygroundMessage {...baseProps} {...result.mappedMessages[0]} />)
  expect(screen.getByTestId("message-model-badge")).toHaveTextContent(
    "compact-model"
  )
  expect(screen.getByRole("status")).toHaveTextContent("Stopped")
  expect(
    screen.queryByRole("button", { name: "Retry same model" })
  ).not.toBeInTheDocument()
  expect(result.history).toEqual([
    { role: "assistant", content: "Saved compact partial." }
  ])
  expect(source).toEqual(before)
})


describe("saved reply recovery during detached work", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })
  it.each(["", "<think>Only reasoning</think>"])(
    "keeps the old notice without mutating recovery actions for %s",
    (text) => {
      detachedPresentation.token = {}
      render(
        <PlaygroundMessage
          {...baseProps}
          message={text}
          isStreaming
          isProcessing
        />
      )
      expect(
        screen.queryByRole("button", { name: "Retry same model" })
      ).not.toBeInTheDocument()
      expect(
        screen.queryByRole("button", { name: "Try provider fallback" })
      ).not.toBeInTheDocument()
      expect(
        screen.queryByRole("button", { name: "Switch model" })
      ).not.toBeInTheDocument()
      expect(updateChatModelSettingMock).not.toHaveBeenCalled()
    }
  )

  it("a retained provider fallback cannot mutate or retry before the new busy render", () => {
    const onRegenerate = vi.fn()
    const view = render(
      <PlaygroundMessage
        {...baseProps}
        message="<think>Only reasoning</think>"
        onRegenerate={onRegenerate}
      />
    )
    const action = screen.getByRole("button", { name: "Try provider fallback" })
    detachedPresentation.token = {}
    detachedPresentation.busy = true
    fireEvent.click(action)
    expect(updateChatModelSettingMock).not.toHaveBeenCalled()
    expect(onRegenerate).not.toHaveBeenCalled()
    view.rerender(
      <PlaygroundMessage
        {...baseProps}
        message="<think>Only reasoning</think>"
        onRegenerate={onRegenerate}
        isStreaming
      />
    )
    expect(
      screen.queryByRole("button", { name: "Try provider fallback" })
    ).not.toBeInTheDocument()
  })

  it("a non-followed detached reply never replays automatic actions on its unchanged source", async () => {
    storedPreferences.set("autoCopyResponseToClipboard", true)
    storedPreferences.set("isTTSAutoPlayEnabled", true)
    automaticActions.skillsEnabled = true
    detachedPresentation.token = {
      originalReply: { message: baseProps.message, isBot: true }
    }
    const view = render(
      <PlaygroundMessage {...baseProps} isTTSEnabled isStreaming isProcessing />
    )
    view.rerender(<PlaygroundMessage {...baseProps} isTTSEnabled />)
    detachedPresentation.token = null
    view.rerender(<PlaygroundMessage {...baseProps} isTTSEnabled />)
    await act(async () => {
      await Promise.resolve()
    })
    expect(automaticActions.copy).not.toHaveBeenCalled()
    expect(automaticActions.speak).not.toHaveBeenCalled()
    expect(automaticActions.skill).not.toHaveBeenCalled()
  })
})


it("a newly installed edited reply can run automatic actions once", async () => {
  vi.clearAllMocks()
  storedPreferences.set("autoCopyResponseToClipboard", true)
  storedPreferences.set("isTTSAutoPlayEnabled", true)
  automaticActions.skillsEnabled = true
  detachedPresentation.token = {
    originalReply: { id: "source", message: baseProps.message, isBot: true }
  }
  const view = render(
    <PlaygroundMessage
      {...baseProps}
      messageId="source"
      isTTSEnabled
      isStreaming
      isProcessing
    />
  )
  view.rerender(
    <PlaygroundMessage
      {...baseProps}
      messageId="new-result"
      message="Edited answer"
      isTTSEnabled
    />
  )
  detachedPresentation.token = null
  view.rerender(
    <PlaygroundMessage
      {...baseProps}
      messageId="new-result"
      message="Edited answer"
      isTTSEnabled
    />
  )
  await waitFor(() => {
    expect(automaticActions.copy).toHaveBeenCalledOnce()
    expect(automaticActions.speak).toHaveBeenCalledOnce()
    expect(automaticActions.skill).toHaveBeenCalledOnce()
  })
})


it.each([true, false, undefined])(
  "awaited Delete confirmation publishes success only for an accepted outcome (%s)",
  async (outcome) => {
    vi.clearAllMocks()
    const { Modal } = await import("antd")
    let release!: (value: boolean | undefined) => void
    const remove = vi.fn(
      () =>
        new Promise<boolean | undefined>((resolve) => {
          release = resolve
        })
    )
    render(<PlaygroundMessage {...baseProps} onDeleteMessage={remove} />)
    fireEvent.click(screen.getByRole("button", { name: "Delete message" }))
    const confirmation = vi.mocked(Modal.confirm).mock.calls.at(-1)![0]
    let pending!: Promise<unknown>
    act(() => {
      pending = confirmation.onOk!() as Promise<unknown>
    })
    expect(remove).toHaveBeenCalledOnce()
    expect(antdMessageApi.success).not.toHaveBeenCalled()
    await act(async () => {
      release(outcome)
      await pending
    })
    expect(antdMessageApi.success).toHaveBeenCalledTimes(
      outcome === false ? 0 : 1
    )
  }
)

it("Delete failure uses recovery copy and never announces success", async () => {
  vi.clearAllMocks()
  const { Modal } = await import("antd")
  render(
    <PlaygroundMessage
      {...baseProps}
      onDeleteMessage={async () => {
        throw new Error("message_has_descendants")
      }}
    />
  )
  fireEvent.click(screen.getByRole("button", { name: "Delete message" }))
  const confirmation = vi.mocked(Modal.confirm).mock.calls.at(-1)![0]
  await act(async () => {
    await confirmation.onOk!()
  })
  expect(antdMessageApi.success).not.toHaveBeenCalled()
  expect(antdMessageApi.error).toHaveBeenCalledWith(
    expect.stringMatching(/replies.*first/i)
  )
})


describe("preserved reply before recovery", () => {
  it.each(["interrupted", "empty", "provider error"] as const)("unsupported persona disables %s generation recovery before provider settings writes", state => {
    if (state === "provider error") decodeChatErrorPayloadMock.mockReturnValue({ summary: "Provider failed" })
    const onRegenerate = vi.fn(), onContinue = vi.fn()
    const reason = "Use a persona prompt overlay or choose a character for tracked chat."
    const props = { ...baseProps, onRegenerate, onContinue,
      message: state === "empty" ? "" : baseProps.message,
      generationInfo: state === "interrupted" ? { interrupted: true } : undefined }
    const view = render(<PlaygroundMessage {...props} regenerateDisabledReason={reason} />)
    for (const label of ["Retry same model", "Try provider fallback", ...(state !== "empty" ? ["Continue from partial"] : [])]) {
      const action = screen.getByRole("button", { name: label })
      expect(action).toBeDisabled()
      expect(action).toHaveAttribute("title", reason)
      fireEvent.click(action)
    }
    expect(screen.getByRole("button", { name: "Switch model" })).toBeEnabled()
    expect(updateChatModelSettingMock).not.toHaveBeenCalled()
    expect(onRegenerate).not.toHaveBeenCalled()
    expect(onContinue).not.toHaveBeenCalled()
    view.rerender(<PlaygroundMessage {...props} />)
    fireEvent.click(screen.getByRole("button", { name: "Try provider fallback" }))
    expect(updateChatModelSettingMock).toHaveBeenCalledWith("apiProvider", undefined)
    expect(onRegenerate).toHaveBeenCalledOnce()
  })

  beforeEach(() => {
    vi.clearAllMocks()
    decodeChatErrorPayloadMock.mockReturnValue(null)
  })
  afterEach(() => {
    parentChat.messages = []
    parentChat.historyId = "identity-chat"
  })
  const cases: Array<{
    name: string
    props: Partial<React.ComponentProps<typeof PlaygroundMessage>>
  }> = [
    {
      name: "local deliberate stop",
      props: { generationInfo: { interrupted: true, stopped: true } }
    },
    {
      name: "local interruption",
      props: {
        generationInfo: {
          interrupted: true,
          interruptionReason: "Stream ended early"
        }
      }
    },
    {
      name: "saved stopped reply",
      props: { metadataExtra: { generation_status: "stopped" } }
    },
    {
      name: "saved interrupted reply",
      props: { metadataExtra: { generation_status: "interrupted" } }
    },
    {
      name: "saved transport partial",
      props: {
        generationInfo: {
          streamTransportInterrupted: true,
          partialResponseSaved: true
        }
      }
    }
  ]
  it.each(
    cases.flatMap(({ name, props }) =>
      (["isStreaming", "isProcessing"] as const).map((activeFlag) => ({
        name,
        props,
        activeFlag
      }))
    )
  )(
    "$name announces its partial outcome after $activeFlag instead of completion",
    ({ props, activeFlag }) => {
      const view = render(
        <PlaygroundMessage {...baseProps} {...{ [activeFlag]: true }} />
      )
      view.rerender(<PlaygroundMessage {...baseProps} {...props} />)
      expect(screen.getByRole("status")).toHaveAttribute("aria-live", "polite")
      expect(screen.queryByText("Response complete")).not.toBeInTheDocument()
    }
  )
  it("announces recorded completion over stale transient partial flags", () => {
    const view = render(<PlaygroundMessage {...baseProps} isStreaming />)
    view.rerender(
      <PlaygroundMessage
        {...baseProps}
        metadataExtra={{ generation_status: "complete" }}
        generationInfo={{
          interrupted: true,
          stopped: true,
          streamTransportInterrupted: true,
          partialResponseSaved: true
        }}
      />
    )
    expect(screen.getByText("Response complete")).toHaveAttribute(
      "aria-live",
      "polite"
    )
    expect(screen.queryByText("Stopped")).not.toBeInTheDocument()
  })
  it.each(cases)(
    "$name keeps prose, reasoning and the received image before the notice",
    async ({ props }) => {
      render(
        <PlaygroundMessage
          {...baseProps}
          message="<think>Kept reasoning</think>Kept partial answer"
          images={["data:image/png;base64,AAAA"]}
          {...props}
        />
      )
      const answer = await screen.findByText("Kept partial answer"),
        reason = screen.getByText("Kept reasoning"),
        image = screen.getByRole("img", { name: "Uploaded Image" }),
        notice = screen.getByRole("status")
      for (const content of [answer, reason, image])
        expect(
          content.compareDocumentPosition(notice) &
            Node.DOCUMENT_POSITION_FOLLOWING
        ).toBeTruthy()
    }
  )
  it.each(["full", "compact"] as const)(
    "the real %s parent keeps a stopped reply before recovery without provider fallback",
    async (surface) => {
      const reply = {
        id: "kept-reply",
        message: "Kept parent answer",
        name: "Assistant",
        isBot: true,
        role: "assistant",
        generationInfo: { interrupted: true, stopped: true }
      }
      parentChat.messages = [reply]
      render(surface === "full" ? <PlaygroundChat /> : <SidePanelBody />)
      const content = await screen.findByText(reply.message),
        notice = screen.getByRole("status")
      expect(
        content.compareDocumentPosition(notice) &
          Node.DOCUMENT_POSITION_FOLLOWING
      ).toBeTruthy()
      expect(
        screen.queryByRole("button", { name: "Try provider fallback" })
      ).toBeNull()
      expect(updateChatModelSettingMock).not.toHaveBeenCalled()
    }
  )
  it("a deliberate stop offers each real recovery action once and never mutates routing by itself", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        generationInfo={{ interrupted: true, stopped: true }}
      />
    )
    expect(
      screen.queryByRole("button", { name: "Try provider fallback" })
    ).toBeNull()
    const notice = screen.getByRole("status")
    for (const label of [
      "Retry same model",
      "Switch model",
      "Continue from partial"
    ]) {
      expect(screen.getByRole("button", { name: label })).toBeInTheDocument()
      expect(notice.textContent!.split(label)).toHaveLength(2)
    }
    expect(notice).not.toHaveTextContent("Recommended next actions")
    expect(updateChatModelSettingMock).not.toHaveBeenCalled()
    expect(baseProps.onRegenerate).not.toHaveBeenCalled()
  })
  it.each(["interrupted", "empty", "provider error"] as const)(
    "$0 offers provider fallback but lists actual %s actions once",
    (state) => {
      if (state === "provider error")
        decodeChatErrorPayloadMock.mockReturnValue({
          summary: "Provider failed"
        })
      render(
        <PlaygroundMessage
          {...baseProps}
          message={state === "empty" ? "" : baseProps.message}
          generationInfo={
            state === "interrupted" ? { interrupted: true } : undefined
          }
        />
      )
      expect(
        screen.getByRole("button", { name: "Try provider fallback" })
      ).toBeInTheDocument()
      const notice = screen.getByRole(
        state === "provider error" ? "alert" : "status"
      )
      expect(notice).not.toHaveTextContent("Recommended next actions")
      expect(notice.textContent!.split("Try provider fallback")).toHaveLength(2)
      if (state === "interrupted")
        expect(notice).not.toHaveTextContent(
          "You can retry, switch model, or continue"
        )
      expect(updateChatModelSettingMock).not.toHaveBeenCalled()
    }
  )
  it("reasoning-only recovery states the missing answer without promising absent Continue or repeating Retry", async () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        message="<think>Kept reasoning</think>"
        onContinue={undefined}
        generationInfo={{
          interruptionReason:
            "No final answer was generated. Retry or continue to request an answer."
        }}
      />
    )
    await screen.findByText("Kept reasoning")
    expect(screen.getByRole("status")).toHaveTextContent(
      "No final answer was generated."
    )
    expect(screen.getByRole("status")).not.toHaveTextContent(
      "Retry or continue to request an answer"
    )
    expect(
      screen.queryByRole("button", { name: "Continue from partial" })
    ).toBeNull()
  })
})

// CM-10 (#3101): a reply reloaded from the server is named after the model
// that wrote it rather than "Assistant", and user turns are tinted apart
// from replies.
describe("PlaygroundMessage turn identity", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    decodeChatErrorPayloadMock.mockReturnValue(null)
  })

  const primaryTinted = (container: HTMLElement) =>
    Array.from(container.querySelectorAll<HTMLElement>("[style]")).filter(
      (element) => element.style.backgroundImage.includes("--color-primary")
    )

  it("names a reloaded reply after its saved model instead of 'Assistant'", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        metadataExtra={{ model_id: "saved-model", generation_status: "complete" }}
      />
    )

    expect(screen.queryByText("Assistant")).not.toBeInTheDocument()
    expect(screen.getAllByText("saved-model").length).toBeGreaterThan(0)
  })

  it("keeps a named assistant (character or persona) over the saved model", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        name="Ada"
        modelName="Ada"
        metadataExtra={{ model_id: "saved-model", generation_status: "complete" }}
      />
    )

    expect(screen.getByText("Ada")).toBeInTheDocument()
  })

  it("tints a flat user card but not the reply card", () => {
    storedPreferences.set("userChatBubble", false)
    const user = render(
      <PlaygroundMessage
        {...baseProps}
        isBot={false}
        role="user"
        name="You"
        message="User question"
      />
    )
    expect(primaryTinted(user.container)).toHaveLength(1)
    user.unmount()

    const reply = render(<PlaygroundMessage {...baseProps} />)
    expect(primaryTinted(reply.container)).toHaveLength(0)
  })
})

it("keeps nested reasoning tail out of the rendered final answer", async () => {
  render(
    <PlaygroundMessage
      {...baseProps}
      message="<think>outer <think>inner</think> tail</think>FINAL"
    />,
  );
  expect((await screen.findByTestId("mock-markdown")).textContent).toBe(
    "FINAL",
  );
});


it("keeps orphan reasoning closing markup out of the rendered final answer", async () => {
  render(
    <PlaygroundMessage
      {...baseProps}
      message="<think>brief check</think>FINAL</think>"
    />,
  );
  expect((await screen.findByTestId("mock-markdown")).textContent).toBe(
    "FINAL",
  );
});

it("offers honest recovery for only orphan reasoning markup", () => {
  render(<PlaygroundMessage {...baseProps} message="</think>" />);
  expect(screen.getByText(/No final answer/)).toBeInTheDocument();
});

it("moves transcript focus between the named user bubble and assistant article", () => {
  storedPreferences.set("userChatBubble", true)
  storedPreferences.set("chatShowCharacterPortraits", false)
  const previousMessages = parentChat.messages
  parentChat.messages = [
    { id: "reading-question", message: "Where should we start?", name: "You", isBot: false, role: "user" },
    { id: "reading-answer", message: "Start with a summary.", name: "Assistant", isBot: true, role: "assistant" }
  ]

  try {
    render(<SidePanelBody />)
    const transcript = screen.getByRole("log", { name: "Chat messages" })
    transcript.focus()
    fireEvent.keyDown(transcript, { key: "ArrowDown", altKey: true })

    const question = within(transcript).getByRole("article", { name: "User message 1 of 2" })
    expect(question).toHaveFocus()
    expect(question).toHaveAttribute("tabindex", "-1")
    expect(question).toHaveAttribute("data-transcript-message")

    fireEvent.keyDown(question, { key: "ArrowDown", altKey: true })
    const answer = within(transcript).getByRole("article", { name: /^Assistant message 2 of 2/ })
    expect(answer).toHaveFocus()
    expect(answer).toHaveAttribute("data-transcript-message")

    fireEvent.keyDown(answer, { key: "ArrowUp", altKey: true })
    expect(question).toHaveFocus()
  } finally {
    parentChat.messages = previousMessages
  }
})
