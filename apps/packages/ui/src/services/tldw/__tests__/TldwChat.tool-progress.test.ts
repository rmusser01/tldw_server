import i18n from "i18next"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { chatRagMethods } from "../domains/chat-rag"
import { hasToolCallProgress, TldwChatService } from "../TldwChat"

vi.mock("wxt/browser", () => ({ browser: { runtime: {} } }))
const storage = vi.hoisted(() => new Map<string, unknown>())
vi.mock("@/utils/safe-storage", () => ({
  createSafeStorage: () => ({
    get: async (key: string) => storage.get(key),
    set: async (key: string, value: unknown) => {
      storage.set(key, value)
    },
    remove: async (key: string) => {
      storage.delete(key)
    }
  })
}))
vi.mock("../TldwApiClient", () => ({
  tldwClient: {
    initialize: async () => {},
    getConfig: async () => storage.get("tldwConfig"),
    streamChatCompletion: (
      ...args: Parameters<typeof chatRagMethods.streamChatCompletion>
    ) => chatRagMethods.streamChatCompletion.apply({} as never, args)
  }
}))

const messages = [{ role: "user" as const, content: "Find relevant feeds." }]
const options = { model: "local-model" }

const consume = async (service: TldwChatService, signal?: AbortSignal) => {
  let text = ""
  try {
    for await (const token of service.streamMessage(messages, {
      ...options,
      signal
    })) {
      text += token
    }
    return { text, error: undefined }
  } catch (error) {
    return { text, error }
  }
}

type ScheduledFrame = {
  atMs: number
  data: string
}

const serveScheduledStream = (frames: ScheduledFrame[], closeAtMs?: number) => {
  const encoder = new TextEncoder()
  const fetch = vi.fn(async (_url: string, init: RequestInit) => {
    const timers: ReturnType<typeof setTimeout>[] = []
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const cleanup = () => {
          for (const timer of timers) clearTimeout(timer)
          init.signal?.removeEventListener("abort", abort)
        }
        const abort = () => {
          cleanup()
          controller.error(new DOMException("Aborted", "AbortError"))
        }
        init.signal?.addEventListener("abort", abort, { once: true })

        for (const frame of frames) {
          timers.push(
            setTimeout(() => {
              controller.enqueue(encoder.encode(frame.data))
            }, frame.atMs)
          )
        }

        if (closeAtMs !== undefined) {
          timers.push(
            setTimeout(() => {
              controller.enqueue(encoder.encode("data: [DONE]\n\n"))
              cleanup()
              controller.close()
            }, closeAtMs)
          )
        }
      }
    })
    return new Response(stream, {
      status: 200,
      headers: { "content-type": "text/event-stream" }
    })
  })
  vi.stubGlobal("fetch", fetch)
  return fetch
}

describe("hasToolCallProgress", () => {
  it("returns false for non-objects, empty arrays, and chunks without tool progress", () => {
    expect(hasToolCallProgress(null)).toBe(false)
    expect(hasToolCallProgress(undefined)).toBe(false)
    expect(hasToolCallProgress("tool_calls")).toBe(false)
    expect(hasToolCallProgress([])).toBe(false)
    expect(hasToolCallProgress({})).toBe(false)
    expect(hasToolCallProgress({ tool_results: [] })).toBe(false)
    expect(hasToolCallProgress({ choices: [] })).toBe(false)
    expect(hasToolCallProgress({ choices: [{ delta: {} }] })).toBe(false)
    expect(hasToolCallProgress({ choices: [{ delta: { tool_calls: [] } }] })).toBe(
      false
    )
    expect(
      hasToolCallProgress({ choices: [{ message: { tool_calls: [] } }] })
    ).toBe(false)
    expect(
      hasToolCallProgress({ choices: [{ delta: { function_call: {} } }] })
    ).toBe(false)
    expect(
      hasToolCallProgress({
        choices: [{ delta: { function_call: { name: "", arguments: "" } } }]
      })
    ).toBe(false)
    expect(
      hasToolCallProgress({
        choices: [{ delta: { reasoning_content: "Thinking..." } }]
      })
    ).toBe(false)
  })

  it("returns true for delta.tool_calls, message.tool_calls, delta.function_call, and root tool_results", () => {
    expect(
      hasToolCallProgress({
        choices: [{ delta: { tool_calls: [{ id: "call_1" }] } }]
      })
    ).toBe(true)
    expect(
      hasToolCallProgress({
        choices: [{ message: { tool_calls: [{ id: "call_2" }] } }]
      })
    ).toBe(true)
    expect(
      hasToolCallProgress({
        choices: [{ delta: { function_call: { name: "search" } } }]
      })
    ).toBe(true)
    expect(
      hasToolCallProgress({
        choices: [{ delta: { function_call: { arguments: "{\"q\":" } } }]
      })
    ).toBe(true)
    expect(
      hasToolCallProgress({
        tool_results: [{ tool_call_id: "call_1", content: "{}" }]
      })
    ).toBe(true)
  })
})

describe("TldwChatService tool-call stream progress timers", () => {
  beforeEach(async () => {
    vi.useFakeTimers()
    await i18n.init({ lng: "en", resources: {} })
    storage.clear()
    storage.set("tldwConfig", {
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user",
      apiKey: "synthetic-test-key",
      credentialSource: "manual",
      apiKeyPersistence: "device",
      apiKeyServerOrigin: "http://127.0.0.1:8000",
      chatStartupTimeoutMs: 2_000,
      chatStreamIdleTimeoutMs: 1_500
    })
  })

  afterEach(() => {
    vi.clearAllTimers()
    vi.useRealTimers()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it("clears startup timer on delta.tool_calls and resets idle timer on tool_results", async () => {
    const fetch = serveScheduledStream(
      [
        {
          atMs: 1_000,
          data: 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"watchlists.preview","arguments":"{}"}}]}}]}\n\n'
        },
        {
          atMs: 2_200,
          data: 'data: {"tool_results":[{"tool_call_id":"call_1","name":"watchlists.preview","content":"ok"}]}\n\n'
        },
        {
          atMs: 3_400,
          data: 'data: {"choices":[{"delta":{"content":"Found 2 feeds."}}]}\n\n'
        }
      ],
      3_500
    )

    const result = consume(new TldwChatService())
    await vi.advanceTimersByTimeAsync(3_500)
    expect(await result).toEqual({ text: "Found 2 feeds.", error: undefined })
    expect(fetch).toHaveBeenCalledOnce()
  })

  it("clears startup timer on choices[0].message.tool_calls and delta.function_call", async () => {
    serveScheduledStream(
      [
        {
          atMs: 1_200,
          data: 'data: {"choices":[{"message":{"tool_calls":[{"id":"call_m1"}]}}]}\n\n'
        },
        {
          atMs: 2_400,
          data: 'data: {"choices":[{"delta":{"function_call":{"arguments":"{\\"url\\":\\"https://example.com\\"}"}}}]}\n\n'
        },
        {
          atMs: 3_200,
          data: 'data: {"choices":[{"delta":{"content":"Done"}}]}\n\n'
        }
      ],
      3_300
    )

    const result = consume(new TldwChatService())
    await vi.advanceTimersByTimeAsync(3_300)
    expect(await result).toEqual({ text: "Done", error: undefined })
  })

  it("transitions from tool-call progress to idle timeout if stream subsequently stalls", async () => {
    const fetch = serveScheduledStream([
      {
        atMs: 500,
        data: 'data: {"choices":[{"delta":{"tool_calls":[{"id":"call_1"}]}}]}\n\n'
      }
    ])

    const result = consume(new TldwChatService())
    await vi.advanceTimersByTimeAsync(1_999)
    expect(fetch.mock.calls[0][1].signal?.aborted).toBe(false)
    await vi.advanceTimersByTimeAsync(1)
    expect((await result).error).toMatchObject({
      name: "ChatStreamTimeoutError",
      phase: "idle",
      timeoutMs: 1_500
    })
  })

  it("still triggers startup timeout for empty metadata and empty tool_calls/tool_results chunks", async () => {
    const fetch = serveScheduledStream([
      {
        atMs: 300,
        data: 'data: {"event":"tldw_metadata","conversation_id":"c1"}\n\n'
      },
      {
        atMs: 600,
        data: 'data: {"choices":[{"delta":{"tool_calls":[]}}]}\n\n'
      },
      {
        atMs: 900,
        data: 'data: {"tool_results":[]}\n\n'
      }
    ])

    const result = consume(new TldwChatService())
    await vi.advanceTimersByTimeAsync(1_999)
    expect(fetch.mock.calls[0][1].signal?.aborted).toBe(false)
    await vi.advanceTimersByTimeAsync(1)
    expect((await result).error).toMatchObject({
      name: "ChatStreamTimeoutError",
      phase: "startup",
      timeoutMs: 2_000
    })
  })
})
