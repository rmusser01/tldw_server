import React from "react"
import { act, renderHook } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { Message } from "@/store/option"

const mocks = vi.hoisted(() => ({
  addChatMessageMock: vi.fn(),
  createChatMock: vi.fn(),
  detectCharacterMoodMock: vi.fn(),
  generateIDMock: vi.fn(),
  getModelNicknameByIDMock: vi.fn(),
  initializeMock: vi.fn(),
  persistCharacterCompletionMock: vi.fn(),
  resolveApiProviderForModelMock: vi.fn(),
  resolveExplicitProviderForSelectedModelMock: vi.fn(),
  streamCharacterChatCompletionMock: vi.fn(),
  consumeStreamingChunkMock: vi.fn()
}))

vi.mock("@/db/dexie/helpers", () => ({
  generateID: () => mocks.generateIDMock()
}))

vi.mock("@/db/dexie/nickname", () => ({
  getModelNicknameByID: (modelId: string) => mocks.getModelNicknameByIDMock(modelId)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    addChatMessage: (...args: unknown[]) => mocks.addChatMessageMock(...args),
    createChat: (...args: unknown[]) => mocks.createChatMock(...args),
    initialize: () => mocks.initializeMock(),
    persistCharacterCompletion: (...args: unknown[]) =>
      mocks.persistCharacterCompletionMock(...args),
    streamCharacterChatCompletion: (...args: unknown[]) =>
      mocks.streamCharacterChatCompletionMock(...args)
  }
}))

vi.mock("@/utils/character-mood", () => ({
  detectCharacterMood: (...args: unknown[]) => mocks.detectCharacterMoodMock(...args)
}))

vi.mock("@/utils/resolve-api-provider", () => ({
  resolveApiProviderForModel: (...args: unknown[]) =>
    mocks.resolveApiProviderForModelMock(...args),
  resolveExplicitProviderForSelectedModel: (...args: unknown[]) =>
    mocks.resolveExplicitProviderForSelectedModelMock(...args)
}))

vi.mock("@/utils/streaming-chunks", () => ({
  consumeStreamingChunk: (...args: unknown[]) => mocks.consumeStreamingChunkMock(...args)
}))

import { decodeChatErrorPayload } from "@/utils/chat-error-message"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

import {
  classifyCharacterChatFailureRecovery,
  createCharacterChatMode,
  formatCharacterChatFailureToast
} from "../useCharacterChatMode"

const createSetterBundle = () => ({
  setAbortController: vi.fn(),
  setHistory: vi.fn(),
  setHistoryId: vi.fn(),
  setIsProcessing: vi.fn(),
  setMessages: vi.fn(),
  setServerChatCharacterId: vi.fn(),
  setServerChatClusterId: vi.fn(),
  setServerChatExternalRef: vi.fn(),
  setServerChatId: vi.fn(),
  setServerChatMetaLoaded: vi.fn(),
  setServerChatSource: vi.fn(),
  setServerChatState: vi.fn(),
  setServerChatTitle: vi.fn(),
  setServerChatTopic: vi.fn(),
  setServerChatVersion: vi.fn(),
  setStreaming: vi.fn()
})

const translate = (
  key: string,
  fallbackOrOptions?: string | { defaultValue?: string; name?: string },
  options?: { name?: string }
) => {
  const value =
    typeof fallbackOrOptions === "string"
      ? fallbackOrOptions
      : fallbackOrOptions?.defaultValue || key
  const name =
    options?.name ||
    (typeof fallbackOrOptions === "object" ? fallbackOrOptions.name : undefined)
  return typeof name === "string" ? value.replace("{{name}}", name) : value
}

describe("createCharacterChatMode contract", () => {
  beforeEach(() => {
    vi.clearAllMocks()

    let id = 0
    mocks.generateIDMock.mockImplementation(() => {
      id += 1
      return `generated-${id}`
    })
    mocks.initializeMock.mockResolvedValue(null)
    mocks.getModelNicknameByIDMock.mockResolvedValue(null)
    mocks.resolveExplicitProviderForSelectedModelMock.mockReturnValue("openai")
    mocks.resolveApiProviderForModelMock.mockResolvedValue("openai")
    mocks.createChatMock.mockResolvedValue({
      id: "chat-77",
      title: "Mira session",
      character_id: 42,
      state: "in-progress",
      version: 3
    })
    mocks.addChatMessageMock.mockImplementation(async (_chatId, payload) => {
      const role = (payload as { role?: string })?.role
      return role === "user"
        ? { id: "msg-user-1", version: 1 }
        : { id: "msg-assistant-fallback", version: 2 }
    })
    mocks.persistCharacterCompletionMock.mockResolvedValue({
      assistant_message_id: "msg-assistant-1",
      version: 2
    })
    mocks.streamCharacterChatCompletionMock.mockImplementation(async function* () {
      yield { delta: "Pong" }
    })
    mocks.consumeStreamingChunkMock.mockImplementation((state, chunk) => {
      const token =
        typeof chunk === "string"
          ? chunk
          : String(
              (chunk as any)?.choices?.[0]?.delta?.content ??
                (chunk as { delta?: string; content?: string })?.delta ??
                (chunk as { content?: string })?.content ??
                ""
            )
      return {
        fullText: `${state.fullText}${token}`,
        contentToSave: `${state.contentToSave}${token}`,
        token,
        apiReasoning: state.apiReasoning
      }
    })
    mocks.detectCharacterMoodMock.mockReturnValue({
      label: "neutral",
      confidence: 0.2,
      topic: "reply"
    })
  })

  it("publishes reusable character Thinking progress before any answer or persistence", async () => {
    const accumulator = await vi.importActual<typeof import("@/utils/streaming-chunks")>("@/utils/streaming-chunks")
    mocks.consumeStreamingChunkMock.mockImplementation(accumulator.consumeStreamingChunk)
    const setters = createSetterBundle()
    let visible: Array<{ isBot: boolean; message: string }> = []
    setters.setMessages.mockImplementation(next => { visible = typeof next === "function" ? next(visible) : next })
    let release!: () => void, entered = false
    const held = new Promise<void>(resolve => { release = resolve })
    mocks.streamCharacterChatCompletionMock.mockImplementationOnce(async function* () {
      yield { choices: [{ delta: { reasoning_content: "Plan the reusable reply" } }] }
      entered = true
      await held
      yield { choices: [{ delta: { content: "Reusable answer" } }] }
    })
    const save = vi.fn(async () => "history-1")
    const mode = createCharacterChatMode({ ...setters, t: translate, notification: { error: vi.fn() },
      selectedCharacter: { id: 42, name: "Mira" }, temporaryChat: false, historyId: "history-1", serverChatId: "chat-77", serverChatCharacterId: 42,
      currentChatModelSettings: { apiProvider: "openai", setSystemPrompt: vi.fn() }, invalidateServerChatHistory: vi.fn(),
      greetingEnabled: false, greetingSelectionId: null, greetingsChecksum: null, useCharacterDefault: false,
      directedCharacterId: null, resolvedMessageSteeringPrompts: null, getEffectiveSelectedModel: () => "test-model",
      saveMessageOnSuccess: save, saveMessageOnError: vi.fn(), discardCurrentTurnOnAbortRef: { current: false }
    } as unknown as Parameters<typeof createCharacterChatMode>[0])
    const controller = new AbortController()
    const pending = mode({ message: "One question", image: "", isRegenerate: false, messages: [], history: [], signal: controller.signal,
      model: "test-model", controller, messageSteering: { continueAsUser: false, impersonateUser: false, forceNarrate: false }
    } as unknown as Parameters<typeof mode>[0])
    void pending.catch(() => {})
    try {
      await vi.waitFor(() => expect(entered).toBe(true))
      await vi.waitFor(() => expect(visible.find(row => row.isBot)?.message).toContain("<think>Plan the reusable reply"))
      expect(mocks.persistCharacterCompletionMock).not.toHaveBeenCalled()
      expect(save).not.toHaveBeenCalled()
      release()
      await pending
      expect(visible.find(row => row.isBot)?.message).toBe("<think>Plan the reusable reply</think>Reusable answer")
      expect(mocks.persistCharacterCompletionMock).toHaveBeenCalledOnce()
    } finally { release(); await pending.catch(() => {}) }
  })

  it("retains reusable character Thinking text and time when React applies a queued updater after flush", async () => {
    const accumulator = await vi.importActual<typeof import("@/utils/streaming-chunks")>("@/utils/streaming-chunks")
    mocks.consumeStreamingChunkMock.mockImplementation(accumulator.consumeStreamingChunk)
    vi.useFakeTimers()
    vi.setSystemTime(new Date("2026-10-10T12:00:00.000Z"))
    const view = renderHook(() => React.useState<Message[]>([]))
    const setters = createSetterBundle()
    const queued: Array<React.SetStateAction<Message[]>> = []
    let deferPublication = false
    // Keep the real React state consumer, but hold only stream updater delivery
    // until the scheduler callback has returned and cleared its buffers.
    setters.setMessages.mockImplementation(next => {
      if (deferPublication && typeof next === "function") {
        queued.push(next)
      } else {
        act(() => view.result.current[1](next))
      }
    })
    let reasoningConsumed!: () => void
    const reasoningEntered = new Promise<void>(resolve => { reasoningConsumed = resolve })
    let releaseAnswer!: () => void
    const answerGate = new Promise<void>(resolve => { releaseAnswer = resolve })
    let answerConsumed!: () => void
    const answerEntered = new Promise<void>(resolve => { answerConsumed = resolve })
    let releaseCompletion!: () => void
    const completionGate = new Promise<void>(resolve => { releaseCompletion = resolve })
    mocks.streamCharacterChatCompletionMock.mockImplementationOnce(async function* () {
      yield { choices: [{ delta: { reasoning_content: "Plan the queued reply" } }] }
      deferPublication = true
      reasoningConsumed()
      await answerGate
      yield { choices: [{ delta: { content: "Queued" } }] }
      yield { choices: [{ delta: { content: " answer" } }] }
      answerConsumed()
      await completionGate
    })
    const notification = { error: vi.fn() }
    const save = vi.fn(async () => "history-1")
    const mode = createCharacterChatMode({ ...setters, t: translate, notification,
      selectedCharacter: { id: 42, name: "Mira" }, temporaryChat: false, historyId: "history-1", serverChatId: "chat-77", serverChatCharacterId: 42,
      currentChatModelSettings: { apiProvider: "openai", setSystemPrompt: vi.fn() }, invalidateServerChatHistory: vi.fn(),
      greetingEnabled: false, greetingSelectionId: null, greetingsChecksum: null, useCharacterDefault: false,
      directedCharacterId: null, resolvedMessageSteeringPrompts: null, getEffectiveSelectedModel: () => "test-model",
      saveMessageOnSuccess: save, saveMessageOnError: vi.fn(), discardCurrentTurnOnAbortRef: { current: false }
    } as unknown as Parameters<typeof createCharacterChatMode>[0])
    const controller = new AbortController()
    const pending = mode({ message: "One question", image: "", isRegenerate: false, messages: [], history: [], signal: controller.signal,
      model: "test-model", controller, messageSteering: { continueAsUser: false, impersonateUser: false, forceNarrate: false }
    } as unknown as Parameters<typeof mode>[0])
    void pending.catch(() => {})
    const turnEndedBefore = (boundary: string) => pending.then(() => {
      throw new Error(`Character turn ended before ${boundary}`)
    })
    try {
      await Promise.race([reasoningEntered, turnEndedBefore("reasoning publication")])
      expect(view.result.current[0].find(row => !row.isBot)?.serverMessageId).toBe("msg-user-1")
      expect(view.result.current[0].find(row => row.isBot)?.message).toBe("▋")
      expect(controller.signal.aborted).toBe(false)
      expect(notification.error).not.toHaveBeenCalled()
      await act(async () => { await vi.advanceTimersByTimeAsync(25) })
      expect(queued).toHaveLength(1)
      const thinkingUpdater = queued.shift()!
      act(() => view.result.current[1](thinkingUpdater))
      expect(view.result.current[0].find(row => row.isBot)).toMatchObject({
        message: "<think>Plan the queued reply▋",
        reasoning_time_taken: 0
      })
      releaseAnswer()
      await Promise.race([answerEntered, turnEndedBefore("answer publication")])
      await act(async () => { await vi.advanceTimersByTimeAsync(80) })
      expect(queued).toHaveLength(1)
      const answerUpdater = queued.shift()!
      act(() => view.result.current[1](answerUpdater))
      expect(view.result.current[0].find(row => row.isBot)).toMatchObject({
        message: "<think>Plan the queued reply</think>Queued answer▋",
        reasoning_time_taken: 25
      })
      expect(mocks.persistCharacterCompletionMock).not.toHaveBeenCalled()
      expect(save).not.toHaveBeenCalled()
      expect(controller.signal.aborted).toBe(false)
    } finally {
      releaseAnswer()
      releaseCompletion()
      await pending.catch(() => {})
      view.unmount()
      vi.useRealTimers()
    }
  })

  it.each(["messages", "history", "saved-greeting", "new-chat"] as const)("preserves existing greeting provenance for %s", async kind => {
    const setters = createSetterBundle()
    const greeting = "Welcome from the Character default"
    const user = { id: "earlier-user", isBot: false, role: "user", message: "Earlier question", sources: [] }
    const savedGreeting = { id: "saved-greeting", isBot: true, role: "assistant", message: greeting, messageType: "character:greeting", sources: [] }
    const initial = kind === "new-chat" || kind === "history" ? [] : kind === "saved-greeting" ? [savedGreeting, user] : [user]
    let visible: typeof initial = initial
    setters.setMessages.mockImplementation(next => { visible = typeof next === "function" ? next(visible) : next })
    const save = vi.fn(async (_payload: { history: Array<{ content: string }> }) => "history-1")
    const mode = createCharacterChatMode({ ...setters, t: translate, notification: { error: vi.fn() },
      selectedCharacter: { id: 42, name: "Mira", greeting }, temporaryChat: false, historyId: "history-1",
      serverChatId: kind === "new-chat" ? null : "chat-77", serverChatCharacterId: 42,
      currentChatModelSettings: { apiProvider: "openai", setSystemPrompt: vi.fn() }, invalidateServerChatHistory: vi.fn(),
      greetingEnabled: true, greetingSelectionId: null, greetingsChecksum: null, useCharacterDefault: true,
      directedCharacterId: null, resolvedMessageSteeringPrompts: null, getEffectiveSelectedModel: () => "test-model",
      saveMessageOnSuccess: save, saveMessageOnError: vi.fn(), discardCurrentTurnOnAbortRef: { current: false }
    } as unknown as Parameters<typeof createCharacterChatMode>[0])
    const controller = new AbortController()
    await mode({ message: "Follow-up", image: "", isRegenerate: false, messages: initial,
      history: kind === "history" ? [{ role: "user", content: "Earlier question" }] : [],
      signal: controller.signal, model: "test-model", controller,
      messageSteering: { continueAsUser: false, impersonateUser: false, forceNarrate: false } } as unknown as Parameters<typeof mode>[0])
    const expected = kind === "saved-greeting" || kind === "new-chat" ? 1 : 0
    expect(visible.filter(row => "messageType" in row && row.messageType === "character:greeting")).toHaveLength(expected)
    expect(save).toHaveBeenCalled()
    const savedHistory = setters.setHistory.mock.calls.at(-1)?.[0] as Array<{ content: string }>
    expect(savedHistory.filter(row => row.content === greeting)).toHaveLength(expected)
  })

  it.each(["", "data:image/png;base64,aW1hZ2U="])("creates a character chat and preserves attachment %s", async image => {
    const setters = createSetterBundle()
    let messagesState: unknown[] = []
    setters.setMessages.mockImplementation((next) => {
      messagesState = typeof next === "function" ? next(messagesState) : next
    })
    const scope = { type: "workspace", workspaceId: "workspace-1" } as const
    const controller = new AbortController()
    const mode = createCharacterChatMode({
      ...setters,
      t: translate as any,
      notification: { error: vi.fn() },
      selectedCharacter: {
        id: 42,
        name: "Mira",
        avatar_url: "https://example.test/mira.png"
      } as any,
      temporaryChat: false,
      historyId: "history-1",
      serverChatId: null,
      serverChatCharacterId: null,
      serverChatState: "in-progress",
      serverChatTopic: "first-class-roleplay",
      serverChatClusterId: null,
      serverChatSource: null,
      serverChatExternalRef: null,
      currentChatModelSettings: {
        apiProvider: "openai",
        setSystemPrompt: vi.fn()
      },
      invalidateServerChatHistory: vi.fn(),
      greetingEnabled: false,
      greetingSelectionId: null,
      greetingsChecksum: null,
      useCharacterDefault: false,
      directedCharacterId: 88,
      resolvedMessageSteeringPrompts: null,
      getEffectiveSelectedModel: vi.fn(() => "tldw:test-model"),
      saveMessageOnSuccess: vi.fn(async () => "history-1"),
      saveMessageOnError: vi.fn(async () => "history-1"),
      discardCurrentTurnOnAbortRef: { current: false },
      scope
    } as any)

    await mode({
      message: "Hello Mira",
      image,
      isRegenerate: false,
      messages: [],
      history: [],
      signal: controller.signal,
      model: "tldw:test-model",
      controller,
      messageSteering: {
        continueAsUser: false,
        impersonateUser: false,
        forceNarrate: false
      }
    })

    expect((messagesState as Array<{ isBot: boolean; images?: string[] }>).find(row => !row.isBot)?.images).toEqual(image ? [image] : [])

    expect(mocks.createChatMock).toHaveBeenCalledWith(
      expect.objectContaining({
        character_id: 42,
        state: "in-progress",
        topic_label: "first-class-roleplay",
        source: "webui-character-chat",
        title: "Mira: Hello Mira"
      }),
      { scope }
    )
    expect(mocks.addChatMessageMock).toHaveBeenCalledWith(
      "chat-77",
      {
        role: "user",
        content: "Hello Mira",
        ...(image ? { image_base64: "aW1hZ2U=" } : {})
      },
      { scope }
    )
    expect(mocks.streamCharacterChatCompletionMock).toHaveBeenCalledWith(
      "chat-77",
      expect.objectContaining({
        include_character_context: true,
        model: "test-model",
        provider: "openai",
        save_to_db: true,
        directed_character_id: 88,
        continue_as_user: false,
        impersonate_user: false,
        force_narrate: false
      }),
      { signal: controller.signal, scope }
    )
    expect(mocks.persistCharacterCompletionMock).toHaveBeenCalledWith(
      "chat-77",
      expect.objectContaining({
        assistant_content: "Pong",
        assistant_message_id: "generated-1",
        speaker_character_id: 88,
        speaker_character_name: "Mira"
      }),
      { scope }
    )
    expect(setters.setServerChatId).toHaveBeenCalledWith("chat-77", { preserveTemporaryChat: false })
    expect(setters.setServerChatCharacterId).toHaveBeenCalledWith(42)
  })

  it("strips explicit streaming emote directives and persists emote events", async () => {
    const setters = createSetterBundle()
    let messagesState: any[] = []
    const messageSnapshots: any[][] = []
    const moodLabels: unknown[] = []
    setters.setMessages.mockImplementation((next) => {
      messagesState = typeof next === "function" ? next(messagesState) : next
      messageSnapshots.push(messagesState)
      const assistant = messagesState.find((message) => message?.isBot)
      moodLabels.push(assistant?.moodLabel)
    })
    mocks.streamCharacterChatCompletionMock.mockImplementationOnce(
      async function* () {
        yield "Em"
        yield "ote: smug\n"
        yield "Hello "
        yield "there.\n"
        yield "Emote: annoyed\n"
        yield "Fine."
      }
    )
    mocks.detectCharacterMoodMock.mockReturnValueOnce({
      label: "happy",
      confidence: 0.9,
      topic: "classifier"
    })
    const controller = new AbortController()
    const mode = createCharacterChatMode({
      ...setters,
      t: translate as any,
      notification: { error: vi.fn() },
      selectedCharacter: {
        id: 42,
        name: "Mira",
        avatar_url: "https://example.test/mira.png"
      } as any,
      temporaryChat: false,
      historyId: "history-1",
      serverChatId: null,
      serverChatCharacterId: null,
      serverChatState: "in-progress",
      serverChatTopic: null,
      serverChatClusterId: null,
      serverChatSource: null,
      serverChatExternalRef: null,
      currentChatModelSettings: {
        apiProvider: "openai",
        setSystemPrompt: vi.fn()
      },
      invalidateServerChatHistory: vi.fn(),
      greetingEnabled: false,
      greetingSelectionId: null,
      greetingsChecksum: null,
      useCharacterDefault: false,
      directedCharacterId: 88,
      resolvedMessageSteeringPrompts: null,
      getEffectiveSelectedModel: vi.fn(() => "tldw:test-model"),
      saveMessageOnSuccess: vi.fn(async () => "history-1"),
      saveMessageOnError: vi.fn(async () => "history-1"),
      discardCurrentTurnOnAbortRef: { current: false }
    } as any)

    await mode({
      message: "Test explicit emotes",
      image: "",
      isRegenerate: false,
      messages: [],
      history: [],
      signal: controller.signal,
      model: "tldw:test-model",
      controller,
      messageSteering: {
        continueAsUser: false,
        impersonateUser: false,
        forceNarrate: false
      }
    })

    const persistCall = mocks.persistCharacterCompletionMock.mock.calls.at(-1) as
      | unknown[]
      | undefined
    const persistPayload = persistCall?.[1] as
      | Record<string, unknown>
      | undefined
    expect(persistPayload).toMatchObject({
      assistant_content: "Hello there.\nFine.",
      mood_label: "annoyed",
      emote_events: [
        { state: "smug", at_char: 0 },
        { state: "annoyed", at_char: 13 }
      ]
    })
    expect(persistPayload).not.toHaveProperty("mood_confidence")
    expect(persistPayload).not.toHaveProperty("mood_topic")
    expect(mocks.detectCharacterMoodMock).not.toHaveBeenCalled()

    const renderedAssistantMessages = messageSnapshots
      .flatMap((snapshot) => snapshot.filter((message) => message?.isBot))
      .map((message) => String(message?.message ?? ""))
    expect(
      renderedAssistantMessages.some((message) => message.includes("Emote:"))
    ).toBe(false)
    expect(renderedAssistantMessages.at(-1)).toBe("Hello there.\nFine.")
    expect(moodLabels).toContain("smug")
    expect(moodLabels).toContain("annoyed")
  })

  it("preserves explicit emote metadata when recovering a failed stream", async () => {
    const setters = createSetterBundle()
    let messagesState: any[] = []
    const messageSnapshots: any[][] = []
    setters.setMessages.mockImplementation((next) => {
      messagesState = typeof next === "function" ? next(messagesState) : next
      messageSnapshots.push(messagesState)
    })
    mocks.streamCharacterChatCompletionMock.mockImplementationOnce(
      async function* () {
        yield "Em"
        yield "ote: smug\n"
        yield "Em"
        throw new Error("stream failed")
      }
    )
    const controller = new AbortController()
    const mode = createCharacterChatMode({
      ...setters,
      t: translate as any,
      notification: { error: vi.fn() },
      selectedCharacter: {
        id: 42,
        name: "Mira",
        avatar_url: "https://example.test/mira.png"
      } as any,
      temporaryChat: false,
      historyId: "history-1",
      serverChatId: null,
      serverChatCharacterId: null,
      serverChatState: "in-progress",
      serverChatTopic: null,
      serverChatClusterId: null,
      serverChatSource: null,
      serverChatExternalRef: null,
      currentChatModelSettings: {
        apiProvider: "openai",
        setSystemPrompt: vi.fn()
      },
      invalidateServerChatHistory: vi.fn(),
      greetingEnabled: false,
      greetingSelectionId: null,
      greetingsChecksum: null,
      useCharacterDefault: false,
      directedCharacterId: 88,
      resolvedMessageSteeringPrompts: null,
      getEffectiveSelectedModel: vi.fn(() => "tldw:test-model"),
      saveMessageOnSuccess: vi.fn(async () => "history-1"),
      saveMessageOnError: vi.fn(async () => "history-1"),
      discardCurrentTurnOnAbortRef: { current: false }
    } as any)

    await mode({
      message: "Recover explicit emote",
      image: "",
      isRegenerate: false,
      messages: [],
      history: [],
      signal: controller.signal,
      model: "tldw:test-model",
      controller,
      messageSteering: {
        continueAsUser: false,
        impersonateUser: false,
        forceNarrate: false
      }
    })

    const persistCall = mocks.persistCharacterCompletionMock.mock.calls.at(-1) as
      | unknown[]
      | undefined
    const persistPayload = persistCall?.[1] as
      | Record<string, unknown>
      | undefined
    expect(persistPayload).toMatchObject({
      assistant_content: "Em",
      mood_label: "smug",
      emote_events: [{ state: "smug", at_char: 0 }]
    })
    expect(persistPayload).not.toHaveProperty("mood_confidence")
    expect(persistPayload).not.toHaveProperty("mood_topic")
    expect(mocks.detectCharacterMoodMock).not.toHaveBeenCalled()

    const assistantMessages = messageSnapshots
      .flatMap((snapshot) => snapshot.filter((message) => message?.isBot))
      .map((message) => ({
        message: String(message?.message ?? ""),
        moodLabel: message?.moodLabel,
        metadataExtra: message?.metadataExtra
      }))
    expect(assistantMessages.some((entry) => entry.message.includes("Emote:"))).toBe(
      false
    )
    expect(assistantMessages).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          message: "Em",
          moodLabel: "smug",
          metadataExtra: expect.objectContaining({
            emote_events: [{ state: "smug", at_char: 0 }]
          })
        })
      ])
    )
  })

  it(
    "does not duplicate recovery persistence when saved-degraded includes emote metadata",
    async () => {
      const setters = createSetterBundle()
      let messagesState: any[] = []
      setters.setMessages.mockImplementation((next) => {
        messagesState =
          typeof next === "function" ? next(messagesState) : next
      })
      mocks.streamCharacterChatCompletionMock.mockImplementationOnce(
        async function* () {
          yield "Em"
          yield "ote: smug\n"
          yield "Em"
          throw new Error("stream failed")
        }
      )
      mocks.persistCharacterCompletionMock.mockRejectedValueOnce(
        Object.assign(new Error("saved degraded"), {
          status: 503,
          detail: {
            code: "persist_validation_degraded",
            saved: true,
            assistant_message_id: "assistant-degraded-1",
            version: 7
          }
        })
      )
      const controller = new AbortController()
      const mode = createCharacterChatMode({
        ...setters,
        t: translate as any,
        notification: { error: vi.fn() },
        selectedCharacter: {
          id: 42,
          name: "Mira",
          avatar_url: "https://example.test/mira.png"
        } as any,
        temporaryChat: false,
        historyId: "history-1",
        serverChatId: null,
        serverChatCharacterId: null,
        serverChatState: "in-progress",
        serverChatTopic: null,
        serverChatClusterId: null,
        serverChatSource: null,
        serverChatExternalRef: null,
        currentChatModelSettings: {
          apiProvider: "openai",
          setSystemPrompt: vi.fn()
        },
        invalidateServerChatHistory: vi.fn(),
        greetingEnabled: false,
        greetingSelectionId: null,
        greetingsChecksum: null,
        useCharacterDefault: false,
        directedCharacterId: 88,
        resolvedMessageSteeringPrompts: null,
        getEffectiveSelectedModel: vi.fn(() => "tldw:test-model"),
        saveMessageOnSuccess: vi.fn(async () => "history-1"),
        saveMessageOnError: vi.fn(async () => "history-1"),
        discardCurrentTurnOnAbortRef: { current: false }
      } as any)

      await mode({
        message: "Recover saved degraded emote",
        image: "",
        isRegenerate: false,
        messages: [],
        history: [],
        signal: controller.signal,
        model: "tldw:test-model",
        controller,
        messageSteering: {
          continueAsUser: false,
          impersonateUser: false,
          forceNarrate: false
        }
      })

      const assistantAddCalls = mocks.addChatMessageMock.mock.calls.filter(
        ([, payload]: [unknown, any]) => payload?.role === "assistant"
      )
      expect(assistantAddCalls).toHaveLength(0)
      expect(messagesState).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            isBot: true,
            serverMessageId: "assistant-degraded-1",
            serverMessageVersion: 7,
            moodLabel: "smug",
            metadataExtra: expect.objectContaining({
              emote_events: [{ state: "smug", at_char: 0 }]
            })
          })
        ])
      )
    }
  )

  it("sends emote metadata when normal persist falls back to addChatMessage", async () => {
    const setters = createSetterBundle()
    let messagesState: any[] = []
    setters.setMessages.mockImplementation((next) => {
      messagesState = typeof next === "function" ? next(messagesState) : next
    })
    mocks.streamCharacterChatCompletionMock.mockImplementationOnce(
      async function* () {
        yield "Em"
        yield "ote: smug\n"
        yield "Hello."
      }
    )
    mocks.persistCharacterCompletionMock.mockRejectedValueOnce(
      Object.assign(new Error("persist failed"), { status: 500 })
    )
    const consoleErrorSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => undefined)
    const controller = new AbortController()
    const mode = createCharacterChatMode({
      ...setters,
      t: translate as any,
      notification: { error: vi.fn() },
      selectedCharacter: {
        id: 42,
        name: "Mira",
        avatar_url: "https://example.test/mira.png"
      } as any,
      temporaryChat: false,
      historyId: "history-1",
      serverChatId: null,
      serverChatCharacterId: null,
      serverChatState: "in-progress",
      serverChatTopic: null,
      serverChatClusterId: null,
      serverChatSource: null,
      serverChatExternalRef: null,
      currentChatModelSettings: {
        apiProvider: "openai",
        setSystemPrompt: vi.fn()
      },
      invalidateServerChatHistory: vi.fn(),
      greetingEnabled: false,
      greetingSelectionId: null,
      greetingsChecksum: null,
      useCharacterDefault: false,
      directedCharacterId: 88,
      resolvedMessageSteeringPrompts: null,
      getEffectiveSelectedModel: vi.fn(() => "tldw:test-model"),
      saveMessageOnSuccess: vi.fn(async () => "history-1"),
      saveMessageOnError: vi.fn(async () => "history-1"),
      discardCurrentTurnOnAbortRef: { current: false }
    } as any)

    try {
      await mode({
        message: "Fallback explicit emote",
        image: "",
        isRegenerate: false,
        messages: [],
        history: [],
        signal: controller.signal,
        model: "tldw:test-model",
        controller,
        messageSteering: {
          continueAsUser: false,
          impersonateUser: false,
          forceNarrate: false
        }
      })
    } finally {
      consoleErrorSpy.mockRestore()
    }

    const assistantAddCall = mocks.addChatMessageMock.mock.calls.find(
      ([, payload]: [unknown, any]) => payload?.role === "assistant"
    )
    expect(assistantAddCall?.[1]).toMatchObject({
      role: "assistant",
      content: "Hello.",
      metadata_extra: expect.objectContaining({
        mood_label: "smug",
        mood_confidence: null,
        mood_topic: null,
        emote_events: [{ state: "smug", at_char: 0 }]
      })
    })
  })

  it("classifies structured provider setup failures without treating every 503 as configuration", () => {
    const providerSetupError = Object.assign(
      new Error("provider_not_configured: OpenAI API key is missing"),
      {
        status: 503,
        response: {
          data: {
            code: "provider_not_configured",
            detail: "OpenAI API key is missing"
          }
        }
      }
    )

    expect(classifyCharacterChatFailureRecovery(providerSetupError)).toMatchObject({
      kind: "provider_unconfigured",
      action: "open-model-settings"
    })

    const transient503 = Object.assign(new Error("Service unavailable"), {
      status: 503
    })

    expect(classifyCharacterChatFailureRecovery(transient503)).toMatchObject({
      kind: "transient",
      action: "retry"
    })
  })

  it("uses the shared scope guidance for a refused character reply", () => {
    const error = createServicePromptScopeChangedError("request_config_scope_changed")

    expect(formatCharacterChatFailureToast(error, translate as unknown as Parameters<typeof formatCharacterChatFailureToast>[1])).toEqual({
      message: "Error",
      description: "Could not complete the chat request. The active server or account changed. Reopen the page and try again."
    })
  })

  it.each([
    "provider_authentication_failed",
    "invalid_provider_credentials",
    "missing_provider_credentials",
    "provider_configuration_invalid"
  ])("offers model settings for canonical credential failure %s", code => {
    for (const error of [
      Object.assign(new Error("Safe provider failure"), { code }),
      Object.assign(new Error("Safe provider failure"), { status: 502, details: { detail: { error_code: code, message: "Safe provider failure" } } }),
      { response: { data: { detail: { error_code: code, message: "Safe provider failure" } } } }
    ]) {
      expect(classifyCharacterChatFailureRecovery(error)).toMatchObject({
        kind: "provider_unconfigured", action: "open-model-settings"
      })
    }
  })

  it.each([
    "provider_unavailable", "credential_store_unavailable", "provider_error"
  ])("keeps transient failure %s retryable", code => {
    const error = Object.assign(new Error("Service temporarily unavailable"), { code })
    expect(classifyCharacterChatFailureRecovery(error)).toMatchObject({
      kind: "transient", action: "retry"
    })
  })

  it("bounds and redacts persisted character chat failure details", () => {
    const largeProviderBody = [
      "provider_not_configured",
      "Bearer sk-secret-token-1234567890",
      "x".repeat(6000)
    ].join(" ")
    const providerSetupError = Object.assign(
      new Error("provider_not_configured: OpenAI API key is missing"),
      {
        status: 503,
        response: {
          data: {
            code: "provider_not_configured",
            body: largeProviderBody
          }
        }
      }
    )

    const recovery = classifyCharacterChatFailureRecovery(providerSetupError)

    expect(recovery.kind).toBe("provider_unconfigured")
    expect(recovery.detail.length).toBeLessThanOrEqual(3000)
    expect(recovery.detail).toContain("provider_not_configured")
    expect(recovery.detail).toContain("Bearer [redacted]")
    expect(recovery.detail).not.toContain("sk-secret-token-1234567890")
  })

  it("uses translated character chat recovery copy when a translator is supplied", () => {
    const providerSetupError = Object.assign(
      new Error("provider_not_configured"),
      {
        response: {
          data: {
            code: "provider_not_configured"
          }
        }
      }
    )
    const t = vi.fn((key: string, options?: { defaultValue?: string }) =>
      key.endsWith("providerUnconfigured.summary")
        ? "Translated provider setup summary"
        : options?.defaultValue ?? key
    )

    const recovery = classifyCharacterChatFailureRecovery(
      providerSetupError,
      t as any
    )

    expect(recovery.summary).toBe("Translated provider setup summary")
    expect(t).toHaveBeenCalledWith(
      "playground:characterChatFailure.providerUnconfigured.summary",
      expect.objectContaining({
        defaultValue: "Character chat model setup needs attention."
      })
    )
  })

  it.each([
    ["legacy", true],
    ["provider_authentication_failed", true],
    ["provider_configuration_invalid", false]
  ] as const)(
    "maps %s provider setup stream failures to model-settings recovery copy (saved=%s)", async (failureCode, saved) => {
    const { consumeStreamingChunk } = await vi.importActual<typeof import("@/utils/streaming-chunks")>("@/utils/streaming-chunks")
    mocks.consumeStreamingChunkMock.mockImplementation(consumeStreamingChunk)
    const setters = createSetterBundle()
    let messagesState: any[] = []
    setters.setMessages.mockImplementation((next) => {
      messagesState = typeof next === "function" ? next(messagesState) : next
    })
    const providerSetupError = Object.assign(
      new Error("provider_not_configured: OpenAI API key is missing"),
      {
        status: 503,
        response: {
          data: {
            code: "provider_not_configured",
            detail: "OpenAI API key is missing"
          }
        }
      }
    )
    mocks.streamCharacterChatCompletionMock.mockImplementation(async function* () {
      yield* []
      if (failureCode === "legacy") throw providerSetupError
      yield { error: { code: failureCode, type: failureCode, message: "Safe provider failure" } }
    })
    const saveMessageOnError = vi.fn(async () => saved ? "history-1" : null)
    const notification = { error: vi.fn() }
    const controller = new AbortController()
    const mode = createCharacterChatMode({
      ...setters,
      t: translate as any,
      notification,
      selectedCharacter: {
        id: 42,
        name: "Mira",
        avatar_url: "https://example.test/mira.png"
      } as any,
      temporaryChat: false,
      historyId: "history-1",
      serverChatId: null,
      serverChatCharacterId: null,
      serverChatState: "in-progress",
      serverChatTopic: "first-class-roleplay",
      serverChatClusterId: null,
      serverChatSource: null,
      serverChatExternalRef: null,
      currentChatModelSettings: {
        apiProvider: "openai",
        setSystemPrompt: vi.fn()
      },
      invalidateServerChatHistory: vi.fn(),
      greetingEnabled: false,
      greetingSelectionId: null,
      greetingsChecksum: null,
      useCharacterDefault: false,
      directedCharacterId: 88,
      resolvedMessageSteeringPrompts: null,
      getEffectiveSelectedModel: vi.fn(() => "tldw:gpt-4o"),
      saveMessageOnSuccess: vi.fn(async () => "history-1"),
      saveMessageOnError,
      discardCurrentTurnOnAbortRef: { current: false }
    } as any)

    await mode({
      message: "Hello Mira",
      image: "",
      isRegenerate: false,
      messages: [],
      history: [],
      signal: controller.signal,
      model: "tldw:gpt-4o",
      controller,
      messageSteering: {
        continueAsUser: false,
        impersonateUser: false,
        forceNarrate: false
      }
    })

    const assistantError = messagesState.find(
      (entry) => entry?.isBot && entry?.id === "generated-1"
    )
    const payload = decodeChatErrorPayload(String(assistantError?.message || ""))

    expect(payload).toMatchObject({
      summary: "Character chat model setup needs attention.",
      recoveryAction: "open-model-settings",
      recoveryLabel: "Open model settings"
    })
    expect(payload?.hint).toContain("Open model settings")
    expect(payload?.detail).toContain(failureCode === "legacy" ? "provider_not_configured" : failureCode)
    if (saved) {
      expect(notification.error).not.toHaveBeenCalled()
    } else {
      expect(notification.error).toHaveBeenCalledWith({
        message: "Character chat model setup needs attention.",
        description: "Open model settings to review the selected model and provider."
      })
    }
    expect(saveMessageOnError).toHaveBeenCalledWith(
      expect.objectContaining({
        botMessage: assistantError?.message,
        userMessage: "Hello Mira",
        selectedModel: "tldw:gpt-4o"
      })
    )
    expect(messagesState).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ isBot: false, message: "Hello Mira" }),
        expect.objectContaining({ isBot: true, id: "generated-1" })
      ])
    )
  })
})
