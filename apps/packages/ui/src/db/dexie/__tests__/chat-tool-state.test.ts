import { beforeEach, describe, expect, it, vi } from "vitest"
import type { MemoryDexie } from "@/components/Option/Playground/__tests__/harness/memory-dexie"
import type { ChatToolStateRecord } from "../types"

const memory = vi.hoisted(() => ({ db: null as unknown }))

vi.mock("@/db/dexie/schema", async () => {
  const { createMemoryDexie } = await import(
    "@/components/Option/Playground/__tests__/harness/memory-dexie"
  )
  memory.db = memory.db ?? createMemoryDexie()
  return { db: memory.db }
})

import { pageAssistDatabase } from "../chat"
import { copyChatToolState, getChatToolState, saveChatToolState } from "../helpers"
import { removeServerChatMirror } from "../server-chat-mirror"

const db = () => memory.db as MemoryDexie

const record = (history_id: string, overrides: Partial<ChatToolStateRecord> = {}): ChatToolStateRecord => ({
  history_id,
  webSearch: true,
  toolChoice: "auto",
  instructions: { systemPrompt: "Be brief", templateId: null, selectedSystemPrompt: null },
  style: { temperature: 0.2, topP: 0.8 },
  updatedAt: 1,
  ...overrides
})

const addHistory = async (id: string, extra: Record<string, unknown> = {}) => {
  await db().chatHistories.put({ id, title: id, is_rag: false, createdAt: 1, ...extra } as never)
}

describe("chat tool state table", () => {
  beforeEach(async () => {
    await db().chatHistories.clear()
    await db().messages.clear()
    await db().chatToolStates.clear()
  })

  it("saves and reads a chat's tool state by history id", async () => {
    await saveChatToolState(record("h1"))
    expect(await getChatToolState("h1")).toEqual(record("h1"))
    expect(await getChatToolState("missing")).toBeUndefined()
  })

  it("deletes a chat's tool state with the chat", async () => {
    await addHistory("h1")
    await saveChatToolState(record("h1"))
    await pageAssistDatabase.deleteChatHistory("h1")
    expect(await getChatToolState("h1")).toBeUndefined()
  })

  it("deletes a chat's tool state when the chat is removed", async () => {
    await addHistory("h1")
    await saveChatToolState(record("h1"))
    await pageAssistDatabase.removeChatHistory("h1")
    expect(await getChatToolState("h1")).toBeUndefined()
  })

  it("deletes every chat's tool state with all chats", async () => {
    await addHistory("h1")
    await addHistory("h2")
    await saveChatToolState(record("h1"))
    await saveChatToolState(record("h2"))
    await pageAssistDatabase.deleteAllChatHistory()
    expect(await getChatToolState("h1")).toBeUndefined()
    expect(await getChatToolState("h2")).toBeUndefined()
  })

  it("deletes the tool state of matching chats only", async () => {
    await addHistory("h1")
    await addHistory("h2")
    await saveChatToolState(record("h1"))
    await saveChatToolState(record("h2"))
    await pageAssistDatabase.deleteMatchingChatHistories((history) => history.id === "h1")
    expect(await getChatToolState("h1")).toBeUndefined()
    expect(await getChatToolState("h2")).toEqual(record("h2"))
  })

  it("deletes a server chat mirror's tool state with the mirror", async () => {
    await addHistory("h6", { server_chat_id: "c1", server_scope_key: "owner-1" })
    await saveChatToolState(record("h6"))
    await removeServerChatMirror({ chatId: "c1", ownerKey: "owner-1" })
    expect(await getChatToolState("h6")).toBeUndefined()
  })

  it("copies a chat's tool state to another chat", async () => {
    await saveChatToolState(record("h1"))
    await copyChatToolState("h1", "h2")
    const copy = await getChatToolState("h2")
    expect(copy).toMatchObject({ ...record("h1"), history_id: "h2", updatedAt: expect.any(Number) })
    expect(await getChatToolState("h1")).toEqual(record("h1"))
  })

  it("copies nothing when the source chat has no tool state", async () => {
    await copyChatToolState("h1", "h2")
    expect(await getChatToolState("h2")).toBeUndefined()
  })
})
