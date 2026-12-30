// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { PlaygroundMessage } from "../Message"
import { mapServerChatMessagesToPlaygroundMessages } from "@/hooks/chat/useServerChatLoader"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

const uiModeState = vi.hoisted(() => ({ mode: "pro" }))
const knowledgeCapabilities = vi.hoisted(() => ({ enabled: false, actions: vi.fn() }))
const storageOverrides = vi.hoisted(() => new Map<string, unknown>())
const detectCharacterMoodMock = vi.hoisted(() =>
  vi.fn(() => ({ label: "neutral", confidence: 0.5, topic: null }))
)
const resolveCharacterMoodImageUrlMock = vi.hoisted(() =>
  vi.fn((_character: unknown, _moodLabel: unknown) => "")
)
const initializeMock = vi.hoisted(() => vi.fn(async () => undefined))
const saveChatKnowledgeMock = vi.hoisted(() => vi.fn(async () => undefined))
const createNoteMock = vi.hoisted(() => vi.fn(async () => ({ id: "reply-note" })))
const staticMessageMock = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
  warning: vi.fn()
}))
const contextMessageMock = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
  warning: vi.fn(),
  info: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string, options?: Record<string, unknown>) => {
      const template = fallback || key
      if (!options) return template
      return template.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
        const value = options[token]
        return value == null ? "" : String(value)
      })
    }
  })
}))

vi.mock("antd", () => ({
  Tag: ({ children }: { children: React.ReactNode }) => <span>{children}</span>,
  Image: ({ src, alt }: { src?: string; alt?: string }) => (
    <img src={src || ""} alt={alt || ""} />
  ),
  Tooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  Collapse: ({
    activeKey,
    items
  }: {
    activeKey: string[]
    items: { key: string; children: React.ReactNode }[]
  }) => <>{items.find(({ key }) => activeKey.includes(key))?.children}</>,
  Avatar: ({ src, alt }: { src?: string; alt?: string }) => (
    <img src={src || ""} alt={alt || ""} />
  ),
  Modal: ({
    open,
    children,
    onOk,
    onCancel,
    okText,
    okButtonProps
  }: {
    open?: boolean
    children: React.ReactNode
    onOk?: () => void
    onCancel?: () => void
    okText?: string
    okButtonProps?: { disabled?: boolean }
  }) => (open ? <div role="dialog">{children}
    {onOk && <button onClick={onOk} disabled={okButtonProps?.disabled}>{okText || "OK"}</button>}
    {onCancel && <button onClick={onCancel}>Cancel</button>}
  </div> : null),
  App: {
    useApp: () => ({ message: contextMessageMock })
  },
  message: staticMessageMock
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, defaultValue: unknown) => [
    storageOverrides.has(key) ? storageOverrides.get(key) : defaultValue,
    vi.fn()
  ]
}))

vi.mock("@/hooks/useChatMoodBadgePreference", () => ({
  useChatMoodBadgePreference: () => [
    storageOverrides.has("chatShowMoodBadge")
      ? Boolean(storageOverrides.get("chatShowMoodBadge"))
      : false,
    vi.fn(),
    { isLoading: false, setRenderValue: vi.fn() }
  ]
}))

vi.mock("@/components/Common/Markdown", () => ({
  default: ({ message }: { message: string }) => (
    <div data-testid="mock-markdown">{message}</div>
  )
}))

vi.mock("../ActionInfo", () => ({
  LoadingStatus: () => null
}))

vi.mock("../EditMessageForm", () => ({
  EditMessageForm: () => <div data-testid="edit-form" />
}))

vi.mock("../PlaygroundUserMessage", () => ({
  PlaygroundUserMessageBubble: ({ message }: { message: string }) => (
    <div>{message}</div>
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
  MessageActionsBar: ({
    onSaveKnowledge, ...props
  }: {
    onSaveKnowledge?: (makeFlashcard: boolean) => void
    canSaveToNotes?: boolean
    canSaveToFlashcards?: boolean
  }) => { knowledgeCapabilities.actions(props); return (
    <div data-testid="message-actions">
      <button type="button" onClick={() => onSaveKnowledge?.(false)}>
        Save to Notes
      </button>
      <button type="button" onClick={() => onSaveKnowledge?.(true)}>
        Save to Flashcards
      </button>
    </div>
  ) }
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
    speak: vi.fn()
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

vi.mock("@/hooks/useImplicitFeedback", () => ({
  useImplicitFeedback: () => ({
    trackCopy: vi.fn(),
    trackSourcesExpanded: vi.fn(),
    trackSourceClick: vi.fn(),
    trackCitationUsed: vi.fn(),
    trackDwellTime: vi.fn()
  })
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: {
      hasChatKnowledgeSave: knowledgeCapabilities.enabled,
      hasNotes: knowledgeCapabilities.enabled,
      hasFlashcards: knowledgeCapabilities.enabled,
      hasFeedbackExplicit: false,
      hasFeedbackImplicit: false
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
    initialize: initializeMock,
    saveChatKnowledge: saveChatKnowledgeMock,
    createNote: createNoteMock,
    createChatCompletion: vi.fn(async () => ({}))
  }
}))

vi.mock("@/store/ui-mode", () => ({
  useUiModeStore: (selector: (state: { mode: string }) => unknown) =>
    selector(uiModeState)
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (
    selector: (state: {
      setReplyTarget: (...args: unknown[]) => void
      ragPinnedResults: unknown[]
      setMessages: (...args: unknown[]) => void
    }) => unknown
  ) =>
    selector({
      setReplyTarget: vi.fn(),
      ragPinnedResults: [],
      setMessages: vi.fn()
    })
}))

vi.mock("@/store/model", () => ({
  useStoreChatModelSettings: (
    selector: (state: { apiProvider: string | null; updateSetting: (...args: unknown[]) => void }) => unknown
  ) =>
    selector({
      apiProvider: null,
      updateSetting: vi.fn()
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
    enabled: false,
    stats: null,
    triggerProbabilityBase: 0,
    persistComments: false
  })
}))

vi.mock("@/utils/chat-error-message", () => ({
  decodeChatErrorPayload: () => null
}))

vi.mock("@/utils/feedback", () => ({
  getSourceFeedbackKey: () => "feedback-key"
}))

vi.mock("@/utils/clipboard", () => ({
  copyToClipboard: vi.fn(async () => undefined)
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
  attemptSkillTrigger: vi.fn(),
  buildSkillPrompt: vi.fn(() => ""),
  createSkillComment: vi.fn(() => null)
}))

vi.mock("@/utils/character-mood", () => ({
  detectCharacterMood: detectCharacterMoodMock,
  normalizeCharacterMoodLabel: (value: unknown) =>
    value === "neutral" ? "neutral" : null,
  resolveCharacterBaseAvatarUrl: () => "",
  resolveCharacterMoodImageUrl: resolveCharacterMoodImageUrlMock
}))

vi.mock("@/db/dexie/helpers", () => ({
  updateMessageDiscoSkillComment: vi.fn(async () => undefined)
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
  onEditFormSubmit: vi.fn(),
  isProcessing: false,
  isStreaming: false,
  conversationInstanceId: "conversation-1"
}

describe("PlaygroundMessage routing fallback integration", () => {
  beforeEach(() => {
    uiModeState.mode = "pro"
    knowledgeCapabilities.enabled = false
    knowledgeCapabilities.actions.mockClear()
    storageOverrides.clear()
    initializeMock.mockClear()
    saveChatKnowledgeMock.mockClear()
    createNoteMock.mockClear()
    staticMessageMock.success.mockClear()
    staticMessageMock.error.mockClear()
    contextMessageMock.success.mockClear()
    contextMessageMock.error.mockClear()
    resolveCharacterMoodImageUrlMock.mockReset()
    resolveCharacterMoodImageUrlMock.mockReturnValue("")
    detectCharacterMoodMock.mockReset()
    detectCharacterMoodMock.mockReturnValue({
      label: "neutral",
      confidence: 0.5,
      topic: null
    })
  })

  it("shows available usage in Research without replacing the message on view change", () => {
    uiModeState.mode = "standard"
    const props = { ...baseProps, generationInfo: { usage: { prompt_tokens: 20, completion_tokens: 10 } } }
    const { rerender } = render(<PlaygroundMessage {...props} messageView="research" />)
    const row = screen.getByTestId("chat-message")
    expect(screen.getByText(/20 prompt/)).toHaveTextContent("30 tokens")
    rerender(<PlaygroundMessage {...props} messageView="transcript" />)
    expect(screen.queryByText(/20 prompt/)).toBeNull()
    expect(screen.getByTestId("chat-message")).toBe(row)
  })

  it("uses the shared caption scale for citation guidance and actions", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        messageView="research"
        sources={[{ name: "Project notes" }]}
      />
    )

    const guidance = screen.getByText(/^Inspect source rationale/).parentElement
    expect(guidance).toHaveClass("text-caption")
    expect(guidance).toContainElement(
      screen.getByRole("button", { name: "Ask with these sources" })
    )
    expect(guidance).toContainElement(
      screen.getByRole("button", { name: "Open Search & Context" })
    )
  })

  it.each(["transcript", "research"] as const)("preserves the saved user avatar in %s with portraits and bubbles disabled", (messageView) => {
    storageOverrides.set("chatShowCharacterPortraits", false)
    storageOverrides.set("userChatBubble", false)
    storageOverrides.set("chatUserPersonaImage", "https://assets.test/persona.png")
    render(<PlaygroundMessage {...baseProps} isBot={false} role="user" name="You" messageView={messageView} />)
    expect(screen.getByAltText("You")).toHaveAttribute("src", "https://assets.test/persona.png")
  })

  it("renders fallback routing audit metadata when generation info includes routing details", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        generationInfo={{
          routing_policy: "auto-fallback",
          requested_provider: "openai",
          requested_model: "gpt-4o-mini",
          resolved_provider: "anthropic",
          resolved_model: "claude-3-5-sonnet",
          routing_attempts: 2,
          fallback_reason: "Rate limited upstream"
        }}
      />
    )

    const audit = screen.getByTestId("message-fallback-audit")
    expect(audit).toHaveTextContent("Using: anthropic/claude-3-5-sonnet")
    expect(audit).toHaveTextContent("(fallback)")
    expect(audit).toHaveTextContent("2 attempts")
    expect(audit).toHaveTextContent("Rate limited upstream")
  })

  it("does not render fallback audit metadata when routing details are absent", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        generationInfo={{
          usage: {
            prompt_tokens: 20,
            completion_tokens: 10
          }
        }}
      />
    )

    expect(screen.queryByTestId("message-fallback-audit")).toBeNull()
  })

  // Stage 4, Task 21: only /chat asks for answer notes; the side panel renders the same Message without them.
  it("shows no answer notes unless asked", () => {
    const sources = [
      { mode: "web_search", name: "Alpha", url: "https://alpha.example" },
      { mode: "web_search", name: "Beta", url: "https://beta.example" }
    ]
    const view = render(
      <PlaygroundMessage {...baseProps} sources={sources as never} metadataExtra={{ webSearchRan: true }} />
    )
    expect(screen.queryByText("Searched the web · 2 results")).toBeNull()
    view.unmount()
    render(
      <PlaygroundMessage {...baseProps} sources={sources as never} metadataExtra={{ webSearchRan: true }} showAnswerNotes />
    )
    expect(screen.getByText("Searched the web · 2 results")).toBeVisible()
  })

  it("hides mood badge when chat mood visibility is disabled", () => {
    storageOverrides.set("chatShowMoodBadge", false)

    render(<PlaygroundMessage {...baseProps} />)

    expect(screen.queryByTestId("message-mood-indicator")).toBeNull()
  })

  it("hides mood badge by default", () => {
    render(<PlaygroundMessage {...baseProps} />)

    expect(screen.queryByTestId("message-mood-indicator")).toBeNull()
  })

  it("shows mood badge when chat mood visibility is enabled", () => {
    storageOverrides.set("chatShowMoodBadge", true)

    render(<PlaygroundMessage {...baseProps} />)

    const moodBadge = screen.getByTestId("message-mood-indicator")
    expect(moodBadge).toHaveTextContent("Mood: neutral")
  })

  it("skips mood inference when the visual tool returned no state", () => {
    storageOverrides.set("chatShowMoodBadge", true)
    render(<PlaygroundMessage {...baseProps} visualToolActive />)
    expect(detectCharacterMoodMock).not.toHaveBeenCalled()
    expect(screen.queryByTestId("message-mood-indicator")).toBeNull()
  })

  it("formats hyphenated mood labels in the badge", () => {
    storageOverrides.set("chatShowMoodBadge", true)

    render(
      <PlaygroundMessage
        {...baseProps}
        moodLabel="Thinking Hard"
      />
    )

    expect(screen.getByTestId("message-mood-indicator")).toHaveTextContent(
      "Mood: thinking hard"
    )
  })

  it("defaults mood confidence to off for non-character chats", () => {
    storageOverrides.set("chatShowMoodBadge", true)

    render(
      <PlaygroundMessage
        {...baseProps}
        moodLabel="neutral"
        moodConfidence={0.73}
      />
    )

    const moodBadge = screen.getByTestId("message-mood-indicator")
    expect(moodBadge).toHaveTextContent("Mood: neutral")
    expect(moodBadge).not.toHaveTextContent("(73%)")
  })

  it("shows mood confidence when enabled", () => {
    storageOverrides.set("chatShowMoodBadge", true)
    storageOverrides.set("chatShowMoodConfidence", true)

    render(
      <PlaygroundMessage
        {...baseProps}
        moodLabel="neutral"
        moodConfidence={0.73}
      />
    )

    const moodBadge = screen.getByTestId("message-mood-indicator")
    expect(moodBadge).toHaveTextContent("Mood: neutral (73%)")
  })

  it("hides mood confidence when disabled", () => {
    storageOverrides.set("chatShowMoodBadge", true)
    storageOverrides.set("chatShowMoodConfidence", false)

    render(
      <PlaygroundMessage
        {...baseProps}
        moodLabel="neutral"
        moodConfidence={0.73}
      />
    )

    const moodBadge = screen.getByTestId("message-mood-indicator")
    expect(moodBadge).toHaveTextContent("Mood: neutral")
    expect(moodBadge).not.toHaveTextContent("(73%)")
  })

  it("renders lightweight plain text while active assistant stream is running", () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        isStreaming
        message={"streaming response▋"}
      />
    )

    expect(
      screen.getByTestId("playground-streaming-plain-text")
    ).toHaveTextContent("streaming response▋")
    expect(screen.queryByTestId("mock-markdown")).toBeNull()
  })

  it("renders markdown when stream is not active", async () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        isStreaming={false}
        isProcessing={false}
        message={"final response"}
      />
    )

    expect(await screen.findByTestId("mock-markdown")).toHaveTextContent(
      "final response"
    )
    expect(screen.queryByTestId("playground-streaming-plain-text")).toBeNull()
  })

  it("renders a custom explicit emote portrait for character messages", () => {
    const smugPortrait = "data:image/png;base64,c211Zw=="
    resolveCharacterMoodImageUrlMock.mockImplementation((_character, mood) =>
      mood === "smug" ? smugPortrait : ""
    )

    render(
      <PlaygroundMessage
        {...baseProps}
        moodLabel="smug"
        characterIdentityEnabled
        characterIdentity={
          {
            id: 42,
            name: "Ashley",
            extensions: {
              tldw: {
                mood_images: {
                  smug: smugPortrait
                }
              }
            }
          } as any
        }
        speakerCharacterId={42}
      />
    )

    expect(resolveCharacterMoodImageUrlMock).toHaveBeenCalledWith(
      expect.anything(),
      "smug"
    )
    expect(detectCharacterMoodMock).not.toHaveBeenCalled()
    expect(screen.getByAltText("Ashley")).toHaveAttribute("src", smugPortrait)
  })

  it("passes workspace scope when saving chat knowledge", async () => {
    render(
      <PlaygroundMessage
        {...baseProps}
        serverChatId="workspace-chat-1"
        serverMessageId="message-1"
        scope={{ type: "workspace", workspaceId: "ws-1" }}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Save to Notes" }))

    await waitFor(() =>
      expect(tldwClient.saveChatKnowledge).toHaveBeenCalledWith(
        {
          conversation_id: "workspace-chat-1",
          message_id: "message-1",
          snippet: "Sample assistant output",
          make_flashcard: false
        },
        {
          scope: { type: "workspace", workspaceId: "ws-1" }
        }
      )
    )
    expect(contextMessageMock.success).toHaveBeenCalledWith("Saved to Notes")
    expect(staticMessageMock.success).not.toHaveBeenCalled()
  })

  it("offers saved knowledge actions for a canonical linked reply with a qualified local row ID", async () => {
    knowledgeCapabilities.enabled = true
    const [mapped] = mapServerChatMessagesToPlaygroundMessages({
      serverMessages: [{ id: "canonical-answer", role: "assistant", content: "Cedar opens at 08:30.", created_at: "2026-09-15T10:00:00Z", version: 1 }],
      assistantName: "Cedar", characterId: 4
    })
    render(<PlaygroundMessage {...baseProps} message={mapped.message} messageId="history-A:server:canonical-answer" serverMessageId={mapped.serverMessageId} serverChatId="cedar" temporaryChat={false} />)
    expect(knowledgeCapabilities.actions).toHaveBeenLastCalledWith(expect.objectContaining({ canSaveToNotes: true, canSaveToFlashcards: true }))
    fireEvent.click(screen.getByRole("button", { name: "Save to Notes" }))
    await waitFor(() => expect(saveChatKnowledgeMock).toHaveBeenCalledWith(expect.objectContaining({ conversation_id: "cedar", message_id: "canonical-answer" }), undefined))
  })

  it("saves only the visible answer to Notes", async () => {
    render(<PlaygroundMessage {...baseProps} serverChatId="chat-1" serverMessageId="message-1"
      message="<think>Private reasoning.</think>The garden has seven raised beds." />)
    fireEvent.click(screen.getByRole("button", { name: "Save to Notes" }))
    await waitFor(() => expect(saveChatKnowledgeMock).toHaveBeenCalledWith(expect.objectContaining({
      snippet: "The garden has seven raised beds."
    }), undefined))
  })

  it.each([
    [401, "Sign in again or check your API key in Settings."],
    [503, "Check Notes before trying again."]
  ])("gives plain Notes recovery for a saved reply when the request returns %i", async (status, hint) => {
    knowledgeCapabilities.enabled = true
    saveChatKnowledgeMock.mockRejectedValueOnce(Object.assign(new Error("Private note save details"), { status }))
    render(<PlaygroundMessage {...baseProps} serverChatId="chat-1" serverMessageId="message-1" />)
    fireEvent.click(screen.getByRole("button", { name: "Save to Notes" }))

    await waitFor(() => expect(contextMessageMock.error).toHaveBeenCalledExactlyOnceWith(
      `Could not confirm the save to Notes. ${hint}`
    ))
    expect(contextMessageMock.success).not.toHaveBeenCalled()
    expect(saveChatKnowledgeMock).toHaveBeenCalledOnce()
  })

  it("gives the scope-change recovery when a temporary Chat reply could not be saved as a note", async () => {
    knowledgeCapabilities.enabled = true
    createNoteMock.mockRejectedValueOnce(createServicePromptScopeChangedError("Private temporary note scope"))
    render(<PlaygroundMessage {...baseProps} temporaryChat />)
    fireEvent.click(screen.getByRole("button", { name: "Save to Notes" }))

    await waitFor(() => expect(contextMessageMock.error).toHaveBeenCalledExactlyOnceWith(
      "Could not confirm the save to Notes. The active server or account changed. Reopen the page and try again."
    ))
    expect(createNoteMock).toHaveBeenCalledOnce()
    expect(saveChatKnowledgeMock).not.toHaveBeenCalled()
  })

  it("keeps reviewed flashcard text and points to both destinations after a connection failure", async () => {
    knowledgeCapabilities.enabled = true
    saveChatKnowledgeMock.mockRejectedValueOnce(new TypeError("Failed to fetch"))
    render(<PlaygroundMessage {...baseProps} serverChatId="chat-1" serverMessageId="message-1"
      message="The garden has seven raised beds." />)
    fireEvent.click(screen.getByRole("button", { name: "Save to Flashcards" }))
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "How many beds?" } })
    fireEvent.click(screen.getByRole("button", { name: "Save flashcard" }))

    await waitFor(() => expect(contextMessageMock.error).toHaveBeenCalledExactlyOnceWith(
      "Could not confirm the save to Flashcards. Check Flashcards and Notes before trying again."
    ))
    expect(screen.getByLabelText("Question")).toHaveValue("How many beds?")
    expect(screen.getByLabelText("Answer")).toHaveValue("The garden has seven raised beds.")
    expect(contextMessageMock.success).not.toHaveBeenCalled()
    expect(saveChatKnowledgeMock).toHaveBeenCalledOnce()
  })

  it("requires a question and answer before saving a Chat flashcard", async () => {
    render(<PlaygroundMessage {...baseProps} serverChatId="chat-1" serverMessageId="message-1"
      message="<think>Private reasoning.</think>The garden has seven raised beds." />)
    fireEvent.click(screen.getByRole("button", { name: "Save to Flashcards" }))
    expect(await screen.findByRole("dialog")).toBeInTheDocument()
    expect(screen.getByLabelText("Answer")).toHaveValue("The garden has seven raised beds.")
    expect(screen.getByRole("button", { name: "Save flashcard" })).toBeDisabled()
    expect(saveChatKnowledgeMock).not.toHaveBeenCalled()
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "How many raised beds does the garden have?" } })
    fireEvent.click(screen.getByRole("button", { name: "Save flashcard" }))
    await waitFor(() => expect(saveChatKnowledgeMock).toHaveBeenCalledWith(expect.objectContaining({
      snippet: "The garden has seven raised beds.",
      flashcard_front: "How many raised beds does the garden have?",
      flashcard_back: "The garden has seven raised beds.",
      make_flashcard: true
    }), undefined))
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
  })

  it("does not save incomplete reasoning as an answer", async () => {
    render(<PlaygroundMessage {...baseProps} serverChatId="chat-1" serverMessageId="message-1"
      message="<think>Still reasoning" />)
    fireEvent.click(screen.getByRole("button", { name: "Save to Notes" }))
    expect(contextMessageMock.error).toHaveBeenCalledWith("Nothing to save yet.")
    expect(saveChatKnowledgeMock).not.toHaveBeenCalled()
  })

  it("preserves newer draft edits when an earlier save finishes", async () => {
    let finishSave!: () => void
    saveChatKnowledgeMock.mockImplementationOnce(() => new Promise<void>((resolve) => { finishSave = resolve }))
    render(<PlaygroundMessage {...baseProps} serverChatId="chat-1" serverMessageId="message-1"
      message="The garden has seven raised beds." />)
    fireEvent.click(screen.getByRole("button", { name: "Save to Flashcards" }))
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "How many beds?" } })
    fireEvent.click(screen.getByRole("button", { name: "Save flashcard" }))
    await waitFor(() => expect(saveChatKnowledgeMock).toHaveBeenCalledOnce())
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "How many raised beds are in the garden?" } })

    await act(async () => finishSave())

    expect(screen.getByLabelText("Question")).toHaveValue("How many raised beds are in the garden?")
    expect(saveChatKnowledgeMock).toHaveBeenCalledWith(expect.objectContaining({ flashcard_front: "How many beds?" }), undefined)
  })

  it("closes a draft when its source message changes instead of saving stale content", () => {
    const { rerender } = render(<PlaygroundMessage {...baseProps}
      serverChatId="chat-1" serverMessageId="message-1" />)
    fireEvent.click(screen.getByRole("button", { name: "Save to Flashcards" }))
    fireEvent.change(screen.getByLabelText("Question"), { target: { value: "Original question" } })
    rerender(<PlaygroundMessage {...baseProps} serverChatId="chat-2" serverMessageId="message-2"
      message="A different answer" />)
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
    expect(saveChatKnowledgeMock).not.toHaveBeenCalled()
  })
})
