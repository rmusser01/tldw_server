import { act, renderHook } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { useQuickChatStore } from "@/store/quick-chat"
const calls = vi.hoisted(() => ({ stream: vi.fn(), rag: vi.fn() }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { initialize: vi.fn(), ragSearch: calls.rag }
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, options: { defaultValue: string }) => options.defaultValue })
}))
vi.mock("@plasmohq/storage/hook", () => ({ useStorage: (_key: string, value: unknown) => [value] }))
vi.mock("@/hooks/chat/useSelectedModel", () => ({ useSelectedModel: () => ({ selectedModel: "plain-model" }) }))
vi.mock("@/services/tldw/TldwChat", () => ({ TldwChatService: class {
  streamMessage = (...args: unknown[]) => calls.stream(...args)
  cancelStream() {}
} }))
import { useQuickChat } from "../useQuickChat"
beforeEach(() => {
  useQuickChatStore.getState().clearMessages()
  calls.stream.mockReset()
})
describe("QuickChat text stream contract", () => {
  it("ignores old model frames after a new request starts", async () => {
    let stale!: (frame: unknown) => void
    calls.stream.mockImplementationOnce(async function* (_history, _options, observe) {
      stale = observe
      yield "First"
    }).mockImplementationOnce(async function* () {
      yield "Second"
      stale({ resolved_model: "wrong-turn" })
    })
    const { result } = renderHook(() => useQuickChat())
    await act(async () => { await result.current.sendMessage("One") })
    await act(async () => { await result.current.sendMessage("Two") })
    expect(result.current.messages.at(-1)).toMatchObject({ model: "plain-model", content: "Second" })
  })

  it("retains late routing metadata over the requested model and later generic frames", async () => {
    calls.stream.mockImplementationOnce(async function* (_history, _options, observe) {
      yield "Answer"
      observe?.({ routing: { resolved_model: "tldw:actual" } })
      observe?.({ model: "plain-model" })
    })
    const { result } = renderHook(() => useQuickChat())
    await act(async () => { await result.current.sendMessage("Question") })
    expect(result.current.messages.at(-1)).toMatchObject({ model: "tldw:actual", content: "Answer" })
    expect(result.current.messages[0].model).toBeUndefined()
  })

  it("keeps the responding model on a partial reply", async () => {
    calls.stream.mockImplementationOnce(async function* (_history, _options, observe) {
      observe?.({ model: "another-model" })
      yield "Partial"
      observe?.({ model: "unknown" })
      throw new Error("interrupted")
    })
    const { result } = renderHook(() => useQuickChat())
    await act(async () => { await result.current.sendMessage("Question") })
    expect(result.current.messages.at(-1)).toMatchObject({
      model: "another-model", content: "Partial", failure: expect.any(String)
    })
  })

  it("preserves interrupted text but keeps the failed exchange out of later prompts", async () => {
    calls.stream.mockImplementationOnce(async function* () {
      yield "Partial reply"
      throw Object.assign(new Error("private diagnostic"), { status: 429 })
    }).mockImplementationOnce(async function* () { yield "Complete" })
    const { result } = renderHook(() => useQuickChat())
    await act(async () => { await result.current.sendMessage("First") })
    expect(result.current.messages.at(-1)).toMatchObject({
      model: "plain-model",
      content: "Partial reply",
      failure: "Could not complete the chat request. Wait a moment and try again."
    })
    await act(async () => { await result.current.sendMessage("Second") })
    expect(calls.stream.mock.calls[1][0]).toEqual([{ role: "user", content: "Second" }])
  })

  it("keeps Browse Guides available as fallback advice for unknown docs errors", async () => {
    calls.rag.mockRejectedValueOnce(new Error("private diagnostic"))
    const { result } = renderHook(() => useQuickChat())
    await act(async () => { await result.current.sendMessage("Docs", { mode: "docs_rag" }) })
    expect(result.current.messages.at(-1)?.failure).toBe(
      "Could not search the documentation. Try again or switch to Browse Guides."
    )
  })

  it("uses shared account recovery for documentation failures", async () => {
    calls.rag.mockRejectedValueOnce({ status: 412, code: "request_config_scope_changed", message: "private diagnostic" })
    const { result } = renderHook(() => useQuickChat())
    await act(async () => { await result.current.sendMessage("Docs", { mode: "docs_rag" }) })
    expect(result.current.messages.at(-1)).toMatchObject({
      model: null,
      content: "",
      failure: "Could not search the documentation. The active server or account changed. Reopen the page and try again."
    })
    expect(result.current.isStreaming).toBe(false)
  })

  it("keeps ordinary token order and completes the plain QuickChat message", async () => {
    calls.stream.mockImplementation(async function* () { yield "Plain "; yield "answer" })
    const { result } = renderHook(() => useQuickChat())
    await act(async () => { await result.current.sendMessage("Question") })
    expect(useQuickChatStore.getState().messages.map(message => message.content)).toEqual(["Question", "Plain answer"])
    expect(useQuickChatStore.getState().isStreaming).toBe(false)
    expect(calls.stream.mock.calls[0][1]).toEqual({ model: "plain-model", stream: true })
  })
  it("does not render nontext stream observations as object strings", async () => {
    calls.stream.mockImplementation(async function* () {
      yield "Plain "
      yield { tldw_history_admission_v1: { version: 1 } }
      yield "answer"
    })
    const { result } = renderHook(() => useQuickChat())
    await act(async () => { await result.current.sendMessage("Question") })
    expect(useQuickChatStore.getState().messages.at(-1)?.content).toBe("Plain answer")
  })
})
