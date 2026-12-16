import { act, renderHook } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import {
  memory,
  settings,
  seedLocalFork
} from "@/hooks/chat/__tests__/local-history-fixture"
vi.mock("@/db/dexie/schema", async () => ({
  db: (await import("@/hooks/chat/__tests__/local-history-fixture")).memory
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {} }))
vi.mock("@/utils/safe-storage", async () => {
  const { settings } = await import(
    "@/hooks/chat/__tests__/local-history-fixture"
  )
  return {
    createSafeStorage: (options: any) => ({
      hasPersistentBackend: true,
      get: async (key: string) => settings.get((options?.area ?? "sync") + key),
      set: async (key: string, value: any) => {
        settings.set((options?.area ?? "sync") + key, value)
      }
    })
  }
})
import { useHistorySelection } from "@/hooks/chat/useHistorySelection"
import { createSelectedForkAction } from "@/hooks/chat/chat-action-utils"
import { createBranchMessage } from "../messageHandlers"
beforeEach(async () => {
  settings.clear()
  await seedLocalFork(false)
})
it("navigation while the real child load waits preserves commit without adopting or cleaning the new view", async () => {
  const controller = renderHook(() => useHistorySelection())
  await act(async () => {
    await controller.result.current.loadConversation({ historyId: "history-1" })
  })
  const originalGet = memory.chatHistories.get
  let release!: () => void
  let held = false
  vi.spyOn(memory.chatHistories, "get").mockImplementation(async (id: any) => {
    if (id !== "history-1" && !held) {
      held = true
      await new Promise<void>((resolve) => {
        release = resolve
      })
    }
    return originalGet(id)
  })
  const options = {
    historyId: "history-1",
    historySelection: controller.result.current,
    captureViewFence: controller.result.current.fence,
    setHistory: vi.fn(),
    setMessages: vi.fn(),
    setHistoryId: vi.fn(),
    notification: { error: vi.fn() } as any,
    onOpened: vi.fn()
  }
  let result: any
  await act(async () => {
    const pending = createSelectedForkAction(
      controller.result.current,
      createBranchMessage(options),
      "history-1"
    )("a1")
    await vi.waitFor(() => expect(held).toBe(true))
    await controller.result.current.loadConversation({ historyId: "history-1" })
    release()
    result = await pending
  })
  expect(result.state).toBe("committed")
  expect(controller.result.current.getCurrent().owner).toMatchObject({
    conversation_id: "history-1"
  })
  expect(options.setMessages).not.toHaveBeenCalled()
  expect(options.setHistoryId).not.toHaveBeenCalled()
  expect(options.onOpened).not.toHaveBeenCalled()
})
it.each([false, true])("copy without opening keeps the selected view and answer (compare=%s)", async (compare) => {
  if (compare) await seedLocalFork(true)
  const controller = renderHook(() => useHistorySelection())
  await act(async () => {
    await controller.result.current.loadConversation({ historyId: "history-1" })
  })
  const setHistoryId = vi.fn()
  const result = await createSelectedForkAction(
    controller.result.current,
    createBranchMessage({
      historyId: "history-1",
      captureViewFence: controller.result.current.fence,
      setHistory: vi.fn(),
      setMessages: vi.fn(),
      setHistoryId,
      notification: { error: vi.fn() } as any
    }),
    "history-1"
  )("a1", compare ? { model_id: "A", cluster_id: "c1" } : undefined)
  expect(result.state).toBe("committed")
  if (result.state !== "committed") throw new Error("Expected a committed child")
  const child = await memory.messages.where("history_id").equals(result.child_id).toArray()
  expect(child.map((row: { content: string }) => row.content)).toEqual(["question", "selected answer"])
  expect(controller.result.current.getCurrent().owner).toMatchObject({
    conversation_id: "history-1"
  })
  expect(setHistoryId).not.toHaveBeenCalled()
})

it.each([
  ["rejected", "raw_exception_123", "Could not create a branch", "Reopen this chat and try again."],
  ["blocked", "request_config_scope_changed", "Could not create a branch", "The active server or account changed. Reopen the page and try again."],
  ["blocked", "native_comparison_fork_unsupported", "Could not create a branch", "This server does not support branching from compared answers."],
  ["partial", "response_lost", "Could not confirm the new branch", "Check History before creating another branch."],
  ["unknown", "internal_error", "Could not confirm the new branch", "Check History before creating another branch."]
] as const)("keeps %s branch details out of notices (%s)", async (state, code, message, description) => {
  const controller = renderHook(() => useHistorySelection())
  await act(async () => {
    await controller.result.current.loadConversation({ historyId: "history-1" })
  })
  const notification = { error: vi.fn() }
  const result = await createSelectedForkAction(
    controller.result.current,
    async ({ operation_id, owner_key }) => ({ operation_id, owner_key, state, code }),
    "history-1",
    notification
  )("a1")
  expect(result).toMatchObject({ state, code })
  expect(notification.error).toHaveBeenCalledExactlyOnceWith({ message, description })
})
