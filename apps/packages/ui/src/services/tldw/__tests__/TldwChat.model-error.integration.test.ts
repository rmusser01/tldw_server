import i18n from "i18next"
import { getPrompt } from "@/services/application"
import { humanMessageFormatter } from "@/utils/human-message"
import { ChatTldw } from "@/models/ChatTldw"
import { WEB_CLIPPER_ANALYZE_MESSAGE_TYPE } from "@/services/web-clipper/analyze-handoff"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { chatRagMethods } from "../domains/chat-rag"
import { TldwChatService } from "../TldwChat"
import { createSafeStorage } from "@/utils/safe-storage"
import { buildAssistantErrorContent, decodeChatErrorPayload } from "@/utils/chat-error-message"

vi.mock("wxt/browser", () => ({ browser: { runtime: {} } }))
const storage = vi.hoisted(() => new Map<string, unknown>())
vi.mock("@/utils/safe-storage", () => ({
  createSafeStorage: () => ({
    get: async (key: string) => storage.get(key),
    set: async (key: string, value: unknown) => { storage.set(key, value) },
    remove: async (key: string) => { storage.delete(key) }
  })
}))
vi.mock("../TldwApiClient", () => ({
  tldwClient: {
    initialize: async () => {},
    getConfig: async () => null,
    streamChatCompletion: (...args: Parameters<typeof chatRagMethods.streamChatCompletion>) =>
      chatRagMethods.streamChatCompletion.apply({} as never, args)
  }
}))

describe("ordinary chat unavailable-model recovery through browser transport", () => {
  beforeEach(async () => {
    storage.clear()
    await i18n.init({ lng: "en", resources: {} })
    await createSafeStorage().set("tldwConfig", {
      serverUrl: "http://127.0.0.1:8000", authMode: "single-user",
      apiKey: "synthetic-test-key", credentialSource: "manual",
      apiKeyPersistence: "device", apiKeyServerOrigin: "http://127.0.0.1:8000"
    })
  })

  afterEach(() => { vi.unstubAllGlobals() })

  it.each([
    [502, "provider_authentication_failed", "The provider rejected the credentials for claude (Anthropic)."],
    [403, "invalid_provider_credentials", "The provider rejected the credentials for claude (Anthropic)."],
    [429, "provider_rate_limited", "The provider reached a rate limit or quota for claude (Anthropic)."],
  ] as const)("identifies %s %s through the ordinary HTTP transport", async (status, code, summary) => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(
      JSON.stringify({ detail: { error_code: code, message: "private-upstream-diagnostic" } }),
      { status, headers: { "content-type": "application/json" } }
    )))
    let error: unknown
    try {
      for await (const _ of new TldwChatService().streamMessage([{ role: "user", content: "Hello" }], {
        model: "claude", apiProvider: "anthropic"
      })) { /* consume the browser transport */ }
    } catch (caught) { error = caught }
    const bubble = decodeChatErrorPayload(buildAssistantErrorContent("", error, { modelLabel: "claude (Anthropic)" }))
    expect(bubble?.summary).toBe(summary)
    expect(bubble?.hint).toMatch(/provider/i)
    expect(JSON.stringify(bubble)).not.toMatch(/private-upstream-diagnostic|Health & diagnostics/)
  })

  it("keeps the partial answer and surfaces a provider limit from the terminal SSE frame", async () => {
    const events = [
      { choices: [{ delta: { content: "Partial answer" } }] },
      { error: { code: "provider_rate_limited", message: "private-upstream-diagnostic" } }
    ].map(event => "data: " + JSON.stringify(event) + "\n\n").join("")
    vi.stubGlobal("fetch", vi.fn(async () => new Response(events + "data: [DONE]\n\n", {
      headers: { "content-type": "text/event-stream" }
    })))
    let answer = ""
    let error: unknown
    try {
      for await (const token of new TldwChatService().streamMessage([{ role: "user", content: "Hello" }], {
        model: "claude", apiProvider: "anthropic"
      })) answer += token
    } catch (caught) { error = caught }
    expect(answer).toBe("Partial answer")
    expect(error).toBeInstanceOf(Error)
    const bubble = decodeChatErrorPayload(buildAssistantErrorContent("", error, { modelLabel: "claude (Anthropic)" }))
    expect(bubble?.summary).toBe("The provider reached a rate limit or quota for claude (Anthropic).")
    expect(JSON.stringify(bubble)).not.toContain("private-upstream-diagnostic")
  })

  it("sends the composed Clipper analysis through the real preset adapter and SSE transport", async () => {
    storage.set("copilotCustomPrompt", "An unrelated custom preset")
    const clip = "Analyze captured Vega page. Inspection: 24 November 2026."
    const requests: Record<string, unknown>[] = []
    vi.stubGlobal("fetch", vi.fn(async (_url: string, init: RequestInit) => {
      requests.push(JSON.parse(String(init.body)))
      return new Response('data: {"choices":[{"delta":{"content":"24 November 2026"}}]}\n\ndata: [DONE]\n\n', {
        status: 200, headers: { "content-type": "text/event-stream" }
      })
    }))
    const template = await getPrompt(WEB_CLIPPER_ANALYZE_MESSAGE_TYPE)
    const human = await humanMessageFormatter({
      content: [{ type: "text", text: template.replace("{text}", clip) }],
      model: "tldw:test-model", useOCR: false
    })
    const adapter = new ChatTldw({ model: "test-model", apiProvider: "llamacpp" })
    let answer = ""
    for await (const chunk of await adapter.stream([human])) answer += chunk
    expect(answer).toBe("24 November 2026")
    expect(requests).toMatchObject([{ model: "test-model", api_provider: "llamacpp", messages: [{ role: "user", content: clip }] }])
    expect(await getPrompt("custom")).toBe("An unrelated custom preset")
    expect(await getPrompt("unknown-action")).toBe("")
  })

  it("renders actionable HTTP400 guidance and preserves request identity when retried", async () => {
    // Keep service wrapping, direct HTTP error parsing, SSE parsing and the
    // assistant-error formatter real. Only the remote server is replaced.
    const requests: Array<{ url: string; body: Record<string, unknown> }> = []
    vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
      requests.push({ url: String(url), body: JSON.parse(String(init.body)) })
      if (requests.length === 1) return new Response(JSON.stringify({ detail: {
        error_code: "model_not_available",
        message: "Model 'missing-model' is not available for provider 'ollama'. Select one of the server-advertised models for this provider.",
        provider: "ollama", model: "missing-model"
      } }), { status: 400, headers: { "content-type": "application/json" } })
      return new Response('data: {"choices":[{"delta":{"content":"Recovered answer"}}]}\n\ndata: [DONE]\n\n', {
        status: 200, headers: { "content-type": "text/event-stream" }
      })
    }))
    const service = new TldwChatService()
    const messages = [{ role: "user" as const, content: "Exact user question" }]
    const options = { model: "missing-model", apiProvider: "ollama", conversationId: "saved-chat", clientMessageId: "same-user" }
    let error: unknown
    try {
      for await (const _token of service.streamMessage(messages, options)) { /* consume */ }
    } catch (caught) { error = caught }
    expect(error).toMatchObject({ message: "Stream completion failed", cause: { status: 400 } })
    expect(decodeChatErrorPayload(buildAssistantErrorContent("", error))).toMatchObject({
      summary: "The selected model is not available.",
      recoveryAction: "open-model-selector"
    })
    let answer = ""
    for await (const token of service.streamMessage(messages, { ...options, retryFailedTurn: true })) answer += token
    expect(answer).toBe("Recovered answer")
    expect(requests).toHaveLength(2)
    expect(requests[0].url).toBe("http://127.0.0.1:8000/api/v1/chat/completions")
    expect(requests[1].body).toEqual({
      ...requests[0].body,
      metadata: { tldw_client_message_id: "same-user", tldw_retry_failed_turn: true }
    })
    expect(requests[1].body.conversation_id).toBe("saved-chat")
  })

  it("makes an oversized-image HTTP413 actionable through the real wrapped stream error", async () => {
    const requests: Record<string, unknown>[] = []
    vi.stubGlobal("fetch", vi.fn(async (_url: string, init: RequestInit) => {
      requests.push(JSON.parse(String(init.body)))
      return new Response(JSON.stringify({ detail: "Image at index 1 in message 0 too large (maximum 3145728 bytes)." }), {
        status: 413, headers: { "content-type": "application/json" }
      })
    }))
    let error: unknown
    const content = [{ type: "text" as const, text: "Exact image question" },
      { type: "image_url" as const, image_url: { url: "data:image/png;base64,synthetic-unit-input" } }]
    try {
      for await (const _token of new TldwChatService().streamMessage([{ role: "user", content }], {
        model: "test-vision", apiProvider: "llama.cpp", clientMessageId: "one-image-question"
      })) { /* consume real service/parser; only remote response is replaced */ }
    } catch (caught) { error = caught }
    expect(error).toMatchObject({ message: "Stream completion failed", cause: { status: 413 } })
    expect(decodeChatErrorPayload(buildAssistantErrorContent("", error))).toMatchObject({
      summary: "Your message is too large.",
      hint: "Use a smaller image or shorten your message, then try again.",
      detail: "Image at index 1 in message 0 too large (maximum 3145728 bytes)."
    })
    expect(requests).toHaveLength(1)
    expect(requests[0].messages).toEqual([{ role: "user", content }])
  })

})
