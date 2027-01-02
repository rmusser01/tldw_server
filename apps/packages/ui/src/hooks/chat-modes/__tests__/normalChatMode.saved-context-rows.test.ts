import { describe, expect, it, vi } from "vitest"
import type { NativeCompletionCapabilityV1 } from "@/types/history-selection"
import { encodeChatErrorPayload } from "@/utils/chat-error-message"
import { normalChatModeDefinition } from "../normalChatMode"

vi.mock("~/services/tldw-server", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  systemPromptForNonRagOption: async () => "Current instructions"
}))
vi.mock("@/db/dexie/helpers", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getPromptById: async () => undefined
}))

const savedSystem = { role: "system", content: "Saved instructions" }
const savedError = {
  role: "assistant",
  content: encodeChatErrorPayload({ summary: "Failed", hint: "Retry", detail: "Timeout" })
}
const savedRows = { saved_context_rows_supported: true } as const
const reasoning = { reasoning_history_supported: true } as const

function prepare(
  rows: { role: string; content: string }[],
  flags: Partial<NativeCompletionCapabilityV1>,
  options: { clientManagedContext?: boolean; messageForModel?: string } = {}
) {
  return normalChatModeDefinition.preparePrompt({
    message: "Current question",
    messageForModel: options.messageForModel,
    image: "",
    history: [{ role: "user", content: "Prior question" }, ...rows],
    selectedModel: "test-model",
    selectedSystemPrompt: "",
    currentChatModelSettings: {},
    historyTurn: {
      clientManagedContext: options.clientManagedContext,
      capture: {
        status: "captured",
        native_completion_v1: {
          policy: "selected_history_v1",
          storage_context_digest: "storage",
          supported: true,
          ...flags
        }
      }
    }
  } as never)
}

describe("normal chat saved context negotiation", () => {
  it.each([savedSystem, savedError])(
    "leaves the saved $role row on the server only with explicit support",
    async row => {
      const legacy = await prepare([row], reasoning)
      expect(legacy.nativeCurrentInput).toBeUndefined()

      const native = await prepare([row], savedRows)
      expect(native.nativeCurrentInput?.map(message => message.content)).toEqual([
        "Current instructions"
      ])
      expect(native.humanMessage?.content).toBe("Current question")
    }
  )

  it("requires reasoning support independently", async () => {
    const rows = [savedSystem, { role: "assistant", content: "<think>plan</think>Answer" }]
    expect((await prepare(rows, savedRows)).nativeCurrentInput).toBeUndefined()
    expect((await prepare(rows, { ...savedRows, ...reasoning })).nativeCurrentInput).toHaveLength(1)
  })

  it("does not override an unsupported native completion", async () => {
    const prompt = await prepare([savedSystem], { ...savedRows, supported: false })
    expect(prompt.nativeCurrentInput).toBeUndefined()
  })

  it.each([{ clientManagedContext: true }, { messageForModel: "Rewritten question" }])(
    "keeps client context and rewritten input client-managed: %j",
    async options => {
      const prompt = await prepare([savedError], savedRows, options)
      expect(prompt.nativeCurrentInput).toBeUndefined()
    }
  )
})
