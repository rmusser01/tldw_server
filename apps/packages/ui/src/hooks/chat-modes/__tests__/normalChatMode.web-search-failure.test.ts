import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { normalChatModeDefinition } from "../normalChatMode"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { WEB_SEARCH_FAILED_EVENT } from "@/utils/web-search-events"

vi.mock("~/services/tldw-server", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  systemPromptForNonRagOption: async () => ""
}))
vi.mock("@/db/dexie/helpers", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getPromptById: async () => undefined
}))
vi.mock("@/services/search", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getSearchSettings: async () => ({ searchProvider: "duckduckgo", totalSearchResults: 3 })
}))

// A web search that fails must not look like one that ran: the composer
// listens for this event and tells the user the answer has no web results.
describe("normal chat web search failure", () => {
  const announced = vi.fn()

  const prepare = (signal: AbortSignal) =>
    normalChatModeDefinition.preparePrompt({
      message: "What changed this week?",
      image: "",
      history: [],
      selectedModel: "test-model",
      currentChatModelSettings: {},
      selectedSystemPrompt: "",
      webSearch: true,
      signal,
      setIsProcessing: () => {},
      servicePromptSnapshot: {
        definitions: { "chat.web_search.answer": { template: "{results}" } }
      }
    } as never)

  beforeEach(() => {
    window.addEventListener(WEB_SEARCH_FAILED_EVENT, announced)
    vi.spyOn(tldwClient, "initialize").mockResolvedValue()
    vi.spyOn(console, "error").mockImplementation(() => {})
  })

  afterEach(() => {
    window.removeEventListener(WEB_SEARCH_FAILED_EVENT, announced)
    announced.mockReset()
    vi.restoreAllMocks()
  })

  it("announces a failed web search", async () => {
    vi.spyOn(tldwClient, "webSearch").mockRejectedValue(new Error("provider down"))
    await prepare(new AbortController().signal)
    expect(announced).toHaveBeenCalledTimes(1)
  })

  it("does not announce an aborted web search", async () => {
    const stop = new AbortController()
    stop.abort()
    vi.spyOn(tldwClient, "webSearch").mockRejectedValue(
      new DOMException("Aborted", "AbortError")
    )
    await expect(prepare(stop.signal)).rejects.toBeDefined()
    expect(announced).not.toHaveBeenCalled()
  })
})
