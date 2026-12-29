// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { SaveMessageData } from "@/types/chat-modes"

const mocks = vi.hoisted(() => ({
  pageAssistModel: vi.fn(),
  getModelNicknameByID: vi.fn(async (_modelId?: unknown) => null),
  saveMessageOnSuccess: vi.fn<(data: SaveMessageData) => Promise<string | null>>(async () => "history-1"),
  saveMessageOnError: vi.fn(async () => "history-1"),
  setMessages: vi.fn(),
  setHistory: vi.fn(),
  setIsProcessing: vi.fn(),
  setStreaming: vi.fn(),
  setAbortController: vi.fn(),
  setHistoryId: vi.fn()
}))

vi.mock("@/models", () => ({
  pageAssistModel: (...args: unknown[]) => mocks.pageAssistModel(...args)
}))

vi.mock("@/db/dexie/helpers", () => ({
  generateID: vi.fn(() => "generated-assistant-id")
}))

vi.mock("@/db/dexie/nickname", () => ({
  getModelNicknameByID: (modelId: unknown) =>
    mocks.getModelNicknameByID(modelId)
}))

vi.mock("@/utils/mcp-disclosure", () => ({
  applyMcpModuleDisclosureFromToolCalls: vi.fn()
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: {
    getState: () => ({
      setHistory: vi.fn()
    })
  }
}))

import { runChatPipeline, type ChatModeDefinition, type ChatModeParamsBase } from "../chatModePipeline"
import { decodeChatErrorPayload } from "@/utils/chat-error-message"
import type { Message } from "@/store/option"

describe("runChatPipeline conversation id handoff", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.setMessages.mockReset()
    mocks.pageAssistModel.mockResolvedValue({
      conversationId: "server-chat-1",
      saveToDb: true,
      stream: async function* () {
        yield "Search-backed answer"
      }
    })
  })

  it.each([
    ["closed", "<think>Only reasoning</think>", "<think>Only reasoning</think>"],
    ["unclosed", "<think>Only reasoning", "<think>Only reasoning"],
    ["structured", { choices: [{ delta: { reasoning_content: "Only reasoning" } }] }, "<think>Only reasoning"]
  ])("keeps %s reasoning and canonical acknowledgements in recoverable error persistence", async (_label, chunk, expectedText) => {
    mocks.pageAssistModel.mockResolvedValue({
      conversationId: "server-chat-1", saveToDb: true,
      userServerMessageId: "server-user", serverMessageId: "server-assistant",
      stream: async function* () { yield chunk }
    })
    let rows: Message[] = [
      { id: "local-user", isBot: false, name: "You", message: "Hello", sources: [] },
      { id: "generated-assistant-id", isBot: true, name: "Assistant", message: "", sources: [] }
    ]
    mocks.setMessages.mockImplementation(next => { rows = typeof next === "function" ? next(rows) : next })
    await runChatPipeline({
      id: "normal", setupMessages: () => ({ targetMessageId: "generated-assistant-id" }),
      preparePrompt: async () => ({ chatHistory: [], humanMessage: { role: "user", content: "Hello" }, sources: [] })
    }, "Hello", "", false, rows, [], new AbortController().signal, {
      selectedModel: "test", useOCR: false, userMessageId: "local-user",
      setMessages: mocks.setMessages, saveMessageOnSuccess: mocks.saveMessageOnSuccess,
      saveMessageOnError: mocks.saveMessageOnError, setHistory: mocks.setHistory,
      setIsProcessing: mocks.setIsProcessing, setStreaming: mocks.setStreaming,
      setAbortController: mocks.setAbortController, historyId: "history-1", setHistoryId: mocks.setHistoryId
    })
    expect(mocks.saveMessageOnSuccess).not.toHaveBeenCalled()
    expect(mocks.saveMessageOnError).toHaveBeenCalledWith(expect.objectContaining({
      botMessage: expectedText, userServerMessageId: "server-user", assistantServerMessageId: "server-assistant"
    }))
    expect(rows[1]).toMatchObject({ message: expectedText, generationInfo: { interrupted: true, interruptionReason: expect.stringContaining("final answer") } })
  })

  it("retains a partial answer and names the actual provider in the interruption notice", async () => {
    mocks.pageAssistModel.mockResolvedValue({
      apiProvider: "anthropic",
      stream: async function* () {
        yield "Partial answer"
        throw new Error("Stream completion failed", { cause: { code: "provider_rate_limited" } })
      }
    })
    let rows: Message[] = [
      { id: "local-user", isBot: false, name: "You", message: "Hello", sources: [] },
      { id: "generated-assistant-id", isBot: true, name: "Assistant", message: "", sources: [] }
    ]
    mocks.setMessages.mockImplementation(next => { rows = typeof next === "function" ? next(rows) : next })
    await runChatPipeline({
      id: "normal", setupMessages: () => ({ targetMessageId: "generated-assistant-id" }),
      preparePrompt: async () => ({ chatHistory: [], humanMessage: { role: "user", content: "Hello" }, sources: [] })
    }, "Hello", "", false, rows, [], new AbortController().signal, {
      selectedModel: "claude", useOCR: false, userMessageId: "local-user",
      setMessages: mocks.setMessages, saveMessageOnSuccess: mocks.saveMessageOnSuccess,
      saveMessageOnError: mocks.saveMessageOnError, setHistory: mocks.setHistory,
      setIsProcessing: mocks.setIsProcessing, setStreaming: mocks.setStreaming,
      setAbortController: mocks.setAbortController, historyId: "history-1", setHistoryId: mocks.setHistoryId
    })
    expect(rows[1]).toMatchObject({
      message: "Partial answer",
      generationInfo: { interrupted: true, failedProvider: "anthropic", interruptionReason: expect.stringContaining("quota for claude (Anthropic)") }
    })
    expect(mocks.saveMessageOnSuccess).not.toHaveBeenCalled()
  })

  it.each([
    { acknowledgement: "server-assistant-1", expected: "server-assistant-1" },
    { acknowledgement: undefined, expected: undefined }
  ])("exposes the saved assistant identity only when acknowledged ($acknowledgement)", async ({ acknowledgement, expected }) => {
    mocks.pageAssistModel.mockResolvedValue({
      conversationId: "server-chat-1",
      saveToDb: true,
      serverMessageId: acknowledgement,
      stream: async function* () { yield "Saved reply" }
    })
    let localMessages: Message[] = [{
      id: "generated-assistant-id", isBot: true, name: "Assistant", message: "", sources: []
    }]
    mocks.setMessages.mockImplementation((next: Message[] | ((prev: Message[]) => Message[])) => {
      localMessages = typeof next === "function" ? next(localMessages) : next
    })
    const mode: ChatModeDefinition<ChatModeParamsBase> = {
      id: "normal",
      setupMessages: () => ({ targetMessageId: "generated-assistant-id" }),
      preparePrompt: async () => ({
        chatHistory: [], humanMessage: { role: "user", content: "Hello" }, sources: []
      })
    }

    await runChatPipeline(mode, "Hello", "", false, localMessages, [], new AbortController().signal, {
      selectedModel: "openai/gpt-4.1-mini", useOCR: false,
      setMessages: mocks.setMessages, saveMessageOnSuccess: mocks.saveMessageOnSuccess,
      saveMessageOnError: mocks.saveMessageOnError, setHistory: mocks.setHistory,
      setIsProcessing: mocks.setIsProcessing, setStreaming: mocks.setStreaming,
      setAbortController: mocks.setAbortController, historyId: "history-1",
      setHistoryId: mocks.setHistoryId, conversationId: "server-chat-1"
    })

    expect(localMessages[0].message).toBe("Saved reply")
    expect(localMessages[0].serverMessageId).toBe(expected)
    expect(mocks.saveMessageOnSuccess.mock.calls[0]?.[0]?.assistantServerMessageId).toBe(expected)
  })

  it("retains the acknowledged user when a saved stream fails after persistence", async () => {
    mocks.pageAssistModel.mockResolvedValue({
      conversationId: "server-chat-1", saveToDb: true, userServerMessageId: "server-user",
      stream: async function* () { yield "Partial"; throw new Error("provider failed") }
    })
    let localMessages: Message[] = [
      { id: "local-user", isBot: false, name: "You", message: "Hello", sources: [] },
      { id: "generated-assistant-id", isBot: true, name: "Assistant", message: "", sources: [] }
    ]
    mocks.setMessages.mockImplementation(next => {
      localMessages = typeof next === "function" ? next(localMessages) : next
    })
    const mode: ChatModeDefinition<ChatModeParamsBase> = {
      id: "normal", setupMessages: () => ({ targetMessageId: "generated-assistant-id" }),
      preparePrompt: async () => ({ chatHistory: [], humanMessage: { role: "user", content: "Hello" }, sources: [] })
    }
    await runChatPipeline(mode, "Hello", "", false, localMessages, [], new AbortController().signal, {
      selectedModel: "test", useOCR: false, userMessageId: "local-user",
      setMessages: mocks.setMessages, saveMessageOnSuccess: mocks.saveMessageOnSuccess,
      saveMessageOnError: mocks.saveMessageOnError, setHistory: mocks.setHistory,
      setIsProcessing: mocks.setIsProcessing, setStreaming: mocks.setStreaming,
      setAbortController: mocks.setAbortController, historyId: "history-1", setHistoryId: mocks.setHistoryId
    })
    expect(localMessages[0]).toMatchObject({ id: "local-user", serverMessageId: "server-user" })
    expect(mocks.saveMessageOnError).toHaveBeenCalledWith(expect.objectContaining({ userMessageId: "local-user", userServerMessageId: "server-user" }))
    expect(mocks.saveMessageOnSuccess).not.toHaveBeenCalled()
  })

  it.each([
    { assistantAck: true, userAck: "server-user", alreadyPersisted: true },
    { assistantAck: true, userAck: undefined, alreadyPersisted: false },
    { assistantAck: false, userAck: "server-user", alreadyPersisted: false },
    { assistantAck: false, userAck: undefined, alreadyPersisted: false }
  ])("hands off independent saved-message acknowledgements (%j)", async ({ assistantAck, userAck, alreadyPersisted }) => {
    mocks.pageAssistModel.mockResolvedValue({
      conversationId: "server-chat-1",
      saveToDb: true,
      serverMessagesAlreadyPersisted: assistantAck,
      userServerMessageId: userAck,
      stream: async function* () {
        yield "Search-backed answer"
      }
    })
    const mode: ChatModeDefinition<any> = {
      id: "normal",
      setupMessages: () => ({
        targetMessageId: "generated-assistant-id"
      }),
      preparePrompt: async () => ({
        chatHistory: [{ role: "system", content: "system context" }],
        humanMessage: { role: "user", content: "Hello" },
        sources: []
      })
    }

    await runChatPipeline(
      mode,
      "Hello",
      "",
      false,
      [],
      [],
      new AbortController().signal,
      {
        selectedModel: "openai/gpt-4.1-mini",
        useOCR: false,
        toolChoice: "none",
        setMessages: mocks.setMessages,
        saveMessageOnSuccess: mocks.saveMessageOnSuccess,
        saveMessageOnError: mocks.saveMessageOnError,
        setHistory: mocks.setHistory,
        setIsProcessing: mocks.setIsProcessing,
        setStreaming: mocks.setStreaming,
        setAbortController: mocks.setAbortController,
        historyId: "history-1",
        setHistoryId: mocks.setHistoryId,
        conversationId: "server-chat-1"
      }
    )

    expect(mocks.pageAssistModel).toHaveBeenCalledWith(
      expect.objectContaining({
        model: "openai/gpt-4.1-mini",
        toolChoice: "none",
        conversationId: "server-chat-1"
      })
    )
    expect(mocks.saveMessageOnSuccess).toHaveBeenCalledWith(
      expect.objectContaining({
        conversationId: "server-chat-1",
        saveToDb: true,
        serverMessagesAlreadyPersisted: alreadyPersisted
      })
    )
  })

  it("treats empty model streams as failed recoverable assistant turns", async () => {
    mocks.pageAssistModel.mockResolvedValue({
      conversationId: "server-chat-1",
      saveToDb: true,
      stream: async function* () {}
    })
    let localMessages: any[] = [
      {
        id: "assistant-empty",
        isBot: true,
        name: "Assistant",
        message: "",
        sources: []
      }
    ]
    mocks.setMessages.mockImplementation((next: any[] | ((prev: any[]) => any[])) => {
      localMessages =
        typeof next === "function"
          ? next(localMessages)
          : next
    })

    const mode: ChatModeDefinition<any> = {
      id: "normal",
      setupMessages: () => ({
        targetMessageId: "assistant-empty"
      }),
      preparePrompt: async () => ({
        chatHistory: [{ role: "system", content: "system context" }],
        humanMessage: { role: "user", content: "Hello" },
        sources: []
      })
    }

    const result = await runChatPipeline(
      mode,
      "Hello",
      "",
      false,
      localMessages,
      [],
      new AbortController().signal,
      {
        selectedModel: "openai/gpt-4.1-mini",
        useOCR: false,
        toolChoice: "none",
        setMessages: mocks.setMessages,
        saveMessageOnSuccess: mocks.saveMessageOnSuccess,
        saveMessageOnError: mocks.saveMessageOnError,
        setHistory: mocks.setHistory,
        setIsProcessing: mocks.setIsProcessing,
        setStreaming: mocks.setStreaming,
        setAbortController: mocks.setAbortController,
        historyId: "history-1",
        setHistoryId: mocks.setHistoryId,
        conversationId: "server-chat-1"
      }
    )

    expect(result).toEqual({
      status: "failed",
      errorMessage: "No response text was returned."
    })
    expect(mocks.saveMessageOnSuccess).not.toHaveBeenCalled()
    expect(mocks.saveMessageOnError).toHaveBeenCalledTimes(1)
    expect(localMessages[0].message).toContain("__tldw_error__:")
    expect(decodeChatErrorPayload(localMessages[0].message)?.detail).toBe(
      "No response text was returned."
    )
    expect(localMessages[0].generationInfo).toMatchObject({
      interrupted: true,
      interruptionReason: "No response text was returned."
    })
  })
})
