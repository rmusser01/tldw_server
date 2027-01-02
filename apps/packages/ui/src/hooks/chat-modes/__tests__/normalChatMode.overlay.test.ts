import { beforeEach, describe, expect, it, vi } from "vitest"
import type { ChatHistory } from "@/store/option"
import { SystemMessage } from "@/types/messages"

const mocks = vi.hoisted(() => ({
  systemPromptForNonRagOption: vi.fn(async () => "Base system prompt"),
  getPromptById: vi.fn(async () => null),
  humanMessageFormatter: vi.fn(async () => ({ role: "user", content: "Hello" })),
  systemPromptFormatter: vi.fn(async ({ content }: { content: string }) =>
    new SystemMessage({ content })
  ),
  maybeInjectActorMessage: vi.fn(async (history: unknown[], actorSettings: unknown) =>
    actorSettings
      ? [...history, new SystemMessage({ content: "Actor scene injection" })]
      : history
  ),
  runChatPipeline: vi.fn()
}))

vi.mock("~/services/tldw-server", () => ({
  systemPromptForNonRagOption: mocks.systemPromptForNonRagOption,
  getWebSearchPrompt: vi.fn(async () => "Search wrapper\n{search_results}")
}))

vi.mock("@/db/dexie/helpers", () => ({
  getPromptById: mocks.getPromptById
}))

vi.mock("@/utils/human-message", () => ({
  humanMessageFormatter: mocks.humanMessageFormatter
}))

vi.mock("@/utils/system-message", () => ({
  systemPromptFormatter: mocks.systemPromptFormatter
}))

vi.mock("@/utils/actor", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/utils/actor")>()
  return {
    ...actual,
    maybeInjectActorMessage: mocks.maybeInjectActorMessage
  }
})

vi.mock("@/services/search", () => ({
  getSearchSettings: vi.fn(async () => ({
    searchProvider: "google",
    totalSearchResults: 1
  }))
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => null),
    webSearch: vi.fn(async () => ({
      web_search_results_dict: {
        results: [
          {
            title: "Source title",
            url: "https://example.com/source",
            snippet: "Search snippet"
          }
        ]
      }
    }))
  }
}))

vi.mock("./../chatModePipeline", () => ({
  runChatPipeline: mocks.runChatPipeline,
  getRequiredServicePrompt: (snapshot: any, id: string) => {
    const resolved = snapshot?.definitions?.[id]
    if (!resolved) throw new Error(`Service Prompt snapshot is missing ${id}.`)
    return resolved
  }
}))

import { normalChatMode } from "../normalChatMode"

const webSearchSnapshot = {
  scopeKey: "test-scope",
  requestScope: {
    config: {
      serverUrl: "https://example.test",
      authMode: "single-user" as const
    },
    userId: 1
  },
  capability: "supported" as const,
  scopeSignal: new AbortController().signal,
  scopeInvalidatedSignal: new AbortController().signal,
  release: vi.fn(),
  definitions: {
    "chat.web_search.answer": {
      definition: {
        id: "chat.web_search.answer",
        parts: [
          {
            key: "template",
            mode: "template" as const,
            required_variables: ["current_date_time", "search_results"]
          }
        ]
      },
      parts: {
        template: "Search wrapper at {current_date_time}\n{search_results}"
      },
      source: "packaged" as const,
      revision: null
    }
  }
}

describe("normalChatMode overlay prompt ordering", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.runChatPipeline.mockImplementation(
      async (mode, message, image, isRegenerate, messages, history, signal, params) =>
        mode.preparePrompt({
          ...params,
          message,
          image,
          isRegenerate,
          messages,
          history,
          signal,
          createdAt: 0,
          generateMessageId: "assistant-1",
          resolvedAssistantMessageId: "assistant-1",
          resolvedAssistantParentMessageId: "user-1",
          resolvedModelId: params.selectedModel,
          regenerateVariants: [],
          modelInfo: null
        })
    )
  })

  it.each([
    ["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg==", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg=="],
    ["data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD=", "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD="],
    ["legacy,raw-payload", "data:image/jpeg;base64,raw-payload"],
    ["raw-payload", "data:image/jpeg;base64,raw-payload"],
    ["", ""]
  ])("preserves supported data URL MIME and the raw JPEG fallback: %s", async (image, expected) => {
    mocks.runChatPipeline.mockResolvedValue({ status: "submitted" })
    await normalChatMode("Question", image, false, [], [], new AbortController().signal, { webSearch: false } as never)
    expect(mocks.runChatPipeline.mock.calls[0][2]).toBe(expected)
  })

  it("keeps base prompt first, overlay second, actor after overlay, and web search last", async () => {
    const prompt = (await normalChatMode(
      "Where should I go?",
      "",
      false,
      [],
      [],
      new AbortController().signal,
      {
        selectedModel: "gpt-test",
        useOCR: false,
        selectedSystemPrompt: "",
        currentChatModelSettings: {},
        overlaySystemPrompt: "Overlay snapshot prompt",
        actorSettings: { isEnabled: true } as never,
        webSearch: true,
        servicePromptSnapshot: webSearchSnapshot,
        setMessages: vi.fn(),
        saveMessageOnSuccess: vi.fn(async () => null),
        saveMessageOnError: vi.fn(async () => null),
        setHistory: vi.fn(),
        setIsProcessing: vi.fn(),
        setStreaming: vi.fn(),
        setAbortController: vi.fn(),
        historyId: null,
        setHistoryId: vi.fn()
      }
    )) as unknown as { chatHistory: SystemMessage[] }

    expect(prompt.chatHistory).toHaveLength(4)
    expect((prompt.chatHistory[0] as SystemMessage).content).toBe("Base system prompt")
    expect((prompt.chatHistory[1] as SystemMessage).content).toBe("Overlay snapshot prompt")
    expect((prompt.chatHistory[2] as SystemMessage).content).toBe("Actor scene injection")
    expect((prompt.chatHistory[3] as SystemMessage).content).toContain("Source title")
  })

  it("keeps generic systemPromptAppendix appended to the active base prompt", async () => {
    const prompt = (await normalChatMode(
      "Hello",
      "",
      false,
      [],
      [],
      new AbortController().signal,
      {
        selectedModel: "gpt-test",
        useOCR: false,
        selectedSystemPrompt: "",
        currentChatModelSettings: {},
        systemPromptAppendix: "Formatting guide suffix",
        setMessages: vi.fn(),
        saveMessageOnSuccess: vi.fn(async () => null),
        saveMessageOnError: vi.fn(async () => null),
        setHistory: vi.fn(),
        setIsProcessing: vi.fn(),
        setStreaming: vi.fn(),
        setAbortController: vi.fn(),
        historyId: null,
        setHistoryId: vi.fn()
      }
    )) as unknown as { chatHistory: SystemMessage[] }

    expect(prompt.chatHistory).toHaveLength(1)
    expect((prompt.chatHistory[0] as SystemMessage).content).toBe(
      "Base system prompt\n\nFormatting guide suffix"
    )
  })

  it.each([true, false])("keeps prior history out of server-owned request context only: %s", async serverOwned => {
    const history: ChatHistory = [
      { role: "user", content: "Prior question" },
      { role: "assistant", content: "Prior answer" }
    ]
    const prompt = await normalChatMode("Follow-up", "", false, [], history,
      new AbortController().signal, {
        selectedModel: "tldw:gemma", useOCR: false, selectedSystemPrompt: "",
        currentChatModelSettings: {}, historyId: null, setHistoryId: vi.fn(),
        historyForModel: history, historyTurn: { serverOwned } as never,
        setMessages: vi.fn(), saveMessageOnSuccess: vi.fn(), saveMessageOnError: vi.fn(),
        setHistory: vi.fn(), setIsProcessing: vi.fn(), setStreaming: vi.fn(),
        setAbortController: vi.fn()
      }) as unknown as { chatHistory: SystemMessage[] }
    expect(prompt.chatHistory).toHaveLength(serverOwned ? 1 : 3)
    expect(prompt.chatHistory[0].content).toBe("Base system prompt")
    expect(history).toEqual([
      { role: "user", content: "Prior question" },
      { role: "assistant", content: "Prior answer" }
    ])
  })

  it("does not classify a no-web-search manual stop as scope invalidation", async () => {
    const controller = new AbortController()
    mocks.runChatPipeline.mockImplementationOnce(async (...args: unknown[]) => {
      const params = args[7] as {
        discardCurrentTurnOnAbort?: () => boolean
      }
      controller.abort()
      expect(params.discardCurrentTurnOnAbort).toBeUndefined()
      return { status: "skipped", reason: "Request cancelled" }
    })

    await expect(normalChatMode(
      "Hello",
      "",
      false,
      [],
      [],
      controller.signal,
      {
        selectedModel: "gpt-test",
        useOCR: false,
        selectedSystemPrompt: "",
        currentChatModelSettings: {},
        webSearch: false,
        setMessages: vi.fn(),
        saveMessageOnSuccess: vi.fn(async () => null),
        saveMessageOnError: vi.fn(async () => null),
        setHistory: vi.fn(),
        setIsProcessing: vi.fn(),
        setStreaming: vi.fn(),
        setAbortController: vi.fn(),
        historyId: null,
        setHistoryId: vi.fn()
      }
    )).resolves.toEqual({ status: "skipped", reason: "Request cancelled" })
  })
})
