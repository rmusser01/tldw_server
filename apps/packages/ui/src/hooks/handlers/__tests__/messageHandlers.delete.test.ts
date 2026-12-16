import { expect, it, vi } from "vitest"
import { createNativeDeleteMessage } from "../messageHandlers"

vi.mock("@/services/chat-history-selection", () => ({
  assertHistoryConversationTarget: vi.fn(),
  deleteNativeHistoryMessage: async () => ({ message_id: "saved" })
}))
vi.mock("i18next", () => ({
  default: { t: (_key: string, fallback: string) => fallback }
}))

it("reports a confirmed deletion even when refreshing the conversation throws", async () => {
  const warning = vi.fn()
  const messages = [{ id: "saved", message: "Question", name: "You", isBot: false, sources: [] }]
  type Options = Parameters<typeof createNativeDeleteMessage>[0]
  const remove = createNativeDeleteMessage({
    messages,
    getMessages: () => messages,
    historyId: null,
    historySelection: {
      getCurrent: () => ({
        status: "ready", owner: { kind: "native" }, capture: { status: "captured" }
      }),
      getSignal: () => new AbortController().signal,
      fence: () => () => true,
      refreshDeletedMessage: vi.fn().mockRejectedValue(new Error("private refresh detail"))
    } as unknown as Options["historySelection"],
    captureSourceFence: () => () => true,
    notification: { warning } as unknown as Options["notification"],
    invalidateServerChatHistory: vi.fn()
  })
  await expect(remove(0)).resolves.toBe(false)
  expect(warning).toHaveBeenCalledExactlyOnceWith({
    message: "Deleted",
    description: expect.stringMatching(/^The message was deleted, but .*could not be refreshed/)
  })
})
