// @vitest-environment jsdom
/**
 * CM-09 (#3101, G17): role-play steering belongs to character chats. A
 * character chat's last reply offers "Continue as user", "Impersonate user"
 * and "Force narrate" and keeps an armed intent; once the same Playground shows
 * a plain chat, the controls go away and any armed intent is dropped, because
 * every send applies it and the plain chat has no control to clear it.
 */
import React from "react"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { useStoreMessageOption } from "@/store/option"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { clearVisualIdentityResolverCaches } from "@/hooks/useVisualIdentityResolver"
import { createCharacterEmoteStream } from "@/hooks/chat/character-emote-stream"
import { PlaygroundChat } from "../PlaygroundChat"

const CHARACTER = {
  kind: "character",
  id: "5",
  name: "Robot",
  metadata: { selectionMode: "tracked" }
}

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
    selectedAssistant: null as unknown
  }
}))

// A saved role-play chat is a native saved history whose server chat has a character.
const savedHistory = vi.hoisted(() => ({ current: null as unknown }))
vi.mock("@/hooks/chat/useHistorySelection", async (original) => ({
  ...(await original<typeof import("@/hooks/chat/useHistorySelection")>()),
  useHistorySelectionContext: () => savedHistory.current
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

// The real overflow menu is covered by MessageActionsBar.overflow-groups; here
// only what the chat hands each reply matters.
vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: (props: {
    message: string
    moodLabel?: string
    visualAssetUrl?: string
    isBot: boolean
    onMessageSteeringModeChange?: unknown
    onMessageSteeringForceNarrateChange?: unknown
    onClearMessageSteering?: unknown
  }) => (
    <div
      data-testid="playground-message-mock"
      data-bot={String(props.isBot)}
      data-mood={props.moodLabel}
      data-portrait={props.visualAssetUrl}
      data-steering-offered={String(
        Boolean(
          props.onMessageSteeringModeChange &&
            props.onMessageSteeringForceNarrateChange &&
            props.onClearMessageSteering
        )
      )}>
      {props.message}
    </div>
  )
}))

const lastReply = () =>
  screen
    .getAllByTestId("playground-message-mock")
    .filter((card) => card.getAttribute("data-bot") === "true")
    .at(-1)!

const steering = () => {
  const state = useStoreMessageOption.getState()
  return {
    mode: state.messageSteeringMode,
    forceNarrate: state.messageSteeringForceNarrate
  }
}

describe("PlaygroundChat role-play steering scope", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    savedHistory.current = null
    useStoreMessageOption.setState({ serverChatId: null, serverChatCharacterId: null, serverChatAssistantKind: null })
    useStoreMessageOption.getState().clearMessageSteering()
    Object.assign(useMessageOptionState.value, {
      selectedAssistant: CHARACTER,
      serverChatId: null,
      serverChatCharacterId: null,
      compareMode: false,
      compareFeatureEnabled: false,
      messages: [
        { id: "u1", role: "user", isBot: false, name: "You", message: "Hello there" },
        { id: "a1", role: "assistant", isBot: true, name: "Robot", message: "Beep, hello." }
      ]
    })
  })

  it("shares the current character stage with the active portrait and keeps manual selection on settlement", async () => {
    clearVisualIdentityResolverCaches()
    const resolve = vi.spyOn(tldwClient, "resolveVisualIdentityBinding").mockImplementation(
      async ({ actor_id, expression_key }) => ({
        actor_kind: "character", actor_id, pack_id: 1, pack_version_id: 2,
        requested_expression_key: expression_key, expression_key, asset_id: 1,
        storage_relpath: null, fallback_reason: "requested", is_animated: false,
        content_type: "image/png", asset_url: "/art/" + expression_key, preview_url: null
      })
    )
    const model = useMessageOptionState.value
    const emotes = createCharacterEmoteStream()
    const parsed = emotes.sanitizeChunk({
      fullText: "Emote: happy\nHi", contentToSave: "", token: "Emote: happy\nHi"
    })
    Object.assign(model, { serverChatId: "robot", serverChatCharacterId: "5", streaming: true })
    Object.assign(model.messages[1], {
      message: parsed.fullText, moodLabel: emotes.events[0].state,
      metadataExtra: { emote_events: emotes.events }
    })
    try {
      const view = render(<PlaygroundChat />)
      expect(await screen.findByRole("img", { name: "Robot happy" })).toHaveAttribute("src", "/art/happy")
      expect(lastReply()).toHaveTextContent(/^Hi$/)
      expect(lastReply()).toHaveAttribute("data-mood", "happy")
      expect(lastReply()).toHaveAttribute("data-portrait", "/art/happy")
      // Availability replaces the tooltip-wrapped disabled button.
      const sad = () => screen.getByRole("button", { name: "Sad" })
      await waitFor(() => expect(sad()).toBeEnabled())
      fireEvent.click(sad())
      expect(await screen.findByRole("img", { name: "Robot sad" })).toBeInTheDocument()
      model.streaming = false
      model.messages = [model.messages[0], {
        ...model.messages[1], id: "saved", moodLabel: "excited",
        metadataExtra: { emote_events: [{ state: "excited", at_char: 0 }] }
      }]
      view.rerender(<PlaygroundChat />)
      await waitFor(() => expect(lastReply()).toHaveAttribute("data-portrait", "/art/sad"))
      expect(lastReply()).toHaveAttribute("data-mood", "excited")
      model.serverChatCharacterId = "someone-else"
      view.rerender(<PlaygroundChat />)
      expect(lastReply()).not.toHaveAttribute("data-portrait")
      expect(screen.queryByTestId("visual-identity-stage")).toBeNull()
    } finally {
      model.streaming = false
      resolve.mockRestore()
      clearVisualIdentityResolverCaches()
    }
  })

  it("offers steering on a character chat reply and keeps an armed intent", () => {
    render(<PlaygroundChat />)

    act(() => {
      useStoreMessageOption.getState().setMessageSteeringForceNarrate(true)
    })

    expect(lastReply()).toHaveAttribute("data-steering-offered", "true")
    expect(steering()).toEqual({ mode: "none", forceNarrate: true })
  })

  it("offers steering on a saved character chat once its character is known", () => {
    Object.assign(useMessageOptionState.value, {
      serverChatId: "chat-robot",
      serverChatCharacterId: "5"
    })

    render(<PlaygroundChat />)

    expect(lastReply()).toHaveAttribute("data-steering-offered", "true")
  })

  it("CM-01 does not offer steering in a saved role-play chat, which refuses steered sends", () => {
    Object.assign(useMessageOptionState.value, {
      serverChatId: "chat-robot",
      serverChatCharacterId: "5"
    })
    useStoreMessageOption.setState({
      serverChatId: "chat-robot",
      serverChatCharacterId: "5",
      serverChatAssistantKind: "character",
      temporaryChat: false
    })
    savedHistory.current = {
      getCurrent: () => ({ status: "ready", owner: { kind: "native", conversation_id: "chat-robot" } }),
      fence: () => () => true
    }

    render(<PlaygroundChat />)

    expect(lastReply()).toHaveAttribute("data-steering-offered", "false")
  })

  it("drops steering armed in a character chat when a plain chat opens", () => {
    const view = render(<PlaygroundChat />)
    act(() => {
      const state = useStoreMessageOption.getState()
      state.setMessageSteeringMode("impersonate_user")
      state.setMessageSteeringForceNarrate(true)
    })

    useMessageOptionState.value.selectedAssistant = null
    useMessageOptionState.value.messages = [
      { id: "u2", role: "user", isBot: false, name: "You", message: "Plain question" },
      { id: "a2", role: "assistant", isBot: true, name: "Assistant", message: "Plain answer" }
    ]
    view.rerender(<PlaygroundChat />)

    expect(lastReply()).toHaveAttribute("data-steering-offered", "false")
    expect(steering()).toEqual({ mode: "none", forceNarrate: false })
  })
})
