// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { WEB_SEARCH_FAILED_EVENT } from "@/utils/web-search-events"

const mocks = vi.hoisted(() => ({
  pageAssistModel: vi.fn(),
  saveMessageOnSuccess: vi.fn(async () => "history-1"),
  saveMessageOnError: vi.fn(async () => "history-1"),
  setMessages: vi.fn()
}))

vi.mock("@/models", () => ({
  pageAssistModel: (...args: unknown[]) => mocks.pageAssistModel(...args)
}))
vi.mock("~/services/tldw-server", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  systemPromptForNonRagOption: async () => ""
}))
vi.mock("@/db/dexie/helpers", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getPromptById: async () => undefined,
  generateID: vi.fn(() => "generated")
}))
vi.mock("@/db/dexie/nickname", () => ({ getModelNicknameByID: vi.fn(async () => null) }))
vi.mock("@/utils/mcp-disclosure", () => ({ applyMcpModuleDisclosureFromToolCalls: vi.fn() }))
vi.mock("@/services/search", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getSearchSettings: async () => ({ searchProvider: "duckduckgo", totalSearchResults: 3 })
}))

import { runChatPipeline, type ChatModeDefinition, type ChatModePrompt } from "../chatModePipeline"
import { normalChatModeDefinition } from "../normalChatMode"

// Each answer records what happened to its web search and interactive request (Stage 4, Task 20),
// so its notes can say so later. preparePrompt reports the search; the pipeline stores it.
const prepare = () =>
  normalChatModeDefinition.preparePrompt({
    message: "What changed this week?",
    image: "",
    history: [],
    selectedModel: "test-model",
    currentChatModelSettings: {},
    selectedSystemPrompt: "",
    webSearch: true,
    signal: new AbortController().signal,
    setIsProcessing: () => {},
    servicePromptSnapshot: { definitions: { "chat.web_search.answer": { template: "{results}" } } }
  } as never)

const modeReturning = (prompt: Partial<ChatModePrompt>): ChatModeDefinition<any> => ({
  id: "normal",
  buildUserMessage: (ctx) => ({ isBot: false, name: "You", message: ctx.message, sources: [], createdAt: ctx.createdAt, id: ctx.resolvedUserMessageId }),
  buildAssistantMessage: (ctx) => ({ isBot: true, name: "Assistant", message: "▋", sources: [], createdAt: ctx.createdAt, id: ctx.resolvedAssistantMessageId }),
  preparePrompt: async () => ({ chatHistory: [], humanMessage: { role: "user", content: "Q" }, sources: [], ...prompt })
})

const run = (mode: ChatModeDefinition<any>, overrides: Record<string, unknown> = {}) =>
  runChatPipeline(mode, "Q", "", false, [], [], new AbortController().signal, {
    selectedModel: "test-model",
    useOCR: false,
    setMessages: mocks.setMessages,
    saveMessageOnSuccess: mocks.saveMessageOnSuccess,
    saveMessageOnError: mocks.saveMessageOnError,
    setHistory: vi.fn(),
    setIsProcessing: vi.fn(),
    setStreaming: vi.fn(),
    setAbortController: vi.fn(),
    historyId: "history-1",
    setHistoryId: vi.fn(),
    userMessageId: "user-1",
    assistantMessageId: "assistant-1",
    ...overrides
  } as never)

const savedExtra = () =>
  ((mocks.saveMessageOnSuccess.mock.calls as unknown[][]).at(-1)?.[0] as { assistantMetadataExtra?: Record<string, unknown> })
    ?.assistantMetadataExtra

const answerExtra = () => {
  const update = mocks.setMessages.mock.calls
    .map(([updater]) => updater)
    .filter((updater) => typeof updater === "function")
    .at(-1) as (messages: any[]) => any[]
  return update([{ isBot: true, name: "Assistant", message: "▋", sources: [], id: "assistant-1" }])[0]?.metadataExtra
}

describe("answer notes metadata", () => {
  const announced = vi.fn()

  beforeEach(() => {
    vi.clearAllMocks()
    window.addEventListener(WEB_SEARCH_FAILED_EVENT, announced)
    vi.spyOn(tldwClient, "initialize").mockResolvedValue()
    vi.spyOn(console, "error").mockImplementation(() => {})
    mocks.pageAssistModel.mockResolvedValue({ saveToDb: false, stream: async function* () { yield "An answer." } })
  })

  afterEach(() => {
    window.removeEventListener(WEB_SEARCH_FAILED_EVENT, announced)
    announced.mockReset()
    vi.restoreAllMocks()
  })

  it("marks the answer when web search fails", async () => {
    vi.spyOn(tldwClient, "webSearch").mockRejectedValue(new Error("provider down"))
    const prompt = await prepare()
    expect(prompt).toMatchObject({ webSearchFailed: true })
    expect(prompt.webSearchRan).toBeFalsy()
    expect(announced).toHaveBeenCalledTimes(1)

    await run(modeReturning({ webSearchFailed: true }))
    expect(savedExtra()).toMatchObject({ webSearchFailed: true })
    expect(answerExtra()).toMatchObject({ webSearchFailed: true })
  })

  it("marks the answer when web search ran with no results", async () => {
    vi.spyOn(tldwClient, "webSearch").mockResolvedValue({ web_search_results_dict: { results: [] } } as never)
    const prompt = await prepare()
    expect(prompt).toMatchObject({ webSearchRan: true })
    expect(prompt.webSearchFailed).toBeFalsy()
    expect((prompt.sources ?? []).filter((source: any) => source?.mode === "web_search")).toHaveLength(0)
    expect(announced).not.toHaveBeenCalled()

    await run(modeReturning({ webSearchRan: true }))
    expect(savedExtra()).toMatchObject({ webSearchRan: true })
    expect(answerExtra()).toMatchObject({ webSearchRan: true })
  })

  it("marks the answer when an interactive view was asked for", async () => {
    await run(modeReturning({}), { dynamicUIRequest: { renderer: "openui" } })
    expect(savedExtra()).toMatchObject({ interactiveRequested: true })
    expect(answerExtra()).toMatchObject({ interactiveRequested: true })
  })

  it("leaves an ordinary answer unmarked", async () => {
    await run(modeReturning({}))
    expect(savedExtra()).toBeUndefined()
  })
})
