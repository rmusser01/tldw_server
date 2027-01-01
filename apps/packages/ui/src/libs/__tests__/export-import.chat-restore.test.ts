import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { MemoryDexie } from "@/components/Option/Playground/__tests__/harness/memory-dexie"

/**
 * TASK-15626: Settings > Data > Import Data restores chats through one
 * enclosing Dexie transaction (`importPageAssistData`), inside which
 * `importChatHistoryV2` opens its own nested transaction. Dexie rejects a
 * nested transaction that names a table its parent does not hold
 * ("Table X not included in parent transaction."), before any row is read
 * or written and whatever the row count.
 *
 * jsdom has no IndexedDB and the repo ships no fake-indexeddb, so the real
 * import, token-index and search code runs on the in-memory Dexie stand-in,
 * which enforces Dexie's parent-scope rule.
 */
const memory = vi.hoisted(() => ({ db: null as unknown }))

vi.mock("@/db/dexie/schema", async () => {
  const { createMemoryDexie } = await import(
    "@/components/Option/Playground/__tests__/harness/memory-dexie"
  )
  memory.db = createMemoryDexie()
  return { db: memory.db }
})
// Only the deprecated pre-Dexie restore imports from the legacy barrel.
vi.mock("@/db", () => ({ importChatHistory: vi.fn(), importPrompts: vi.fn() }))
vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: async () => ({ ownerId: "local-owner" }),
  clearRecipePersistenceScoped: vi.fn()
}))

import { exportPageAssistData, importPageAssistData } from "../export-import"
import { PageAssistDatabase, pageAssistDatabase } from "@/db/dexie/chat"

const db = () => memory.db as MemoryDexie
const BASE_TS = 1_700_000_000_000

/** Same shape as e2e/local-chat-import.spec.ts. */
const chatBackup = (historyId: string, messages: Array<Record<string, unknown>>) => ({
  history: {
    id: historyId,
    title: "Local import transaction regression",
    is_rag: false,
    createdAt: BASE_TS,
    message_source: "web-ui"
  },
  messages
})

const message = (historyId: string, index: number, content: string) => ({
  id: `${historyId}-m${index}`,
  history_id: historyId,
  name: index % 2 === 0 ? "You" : "Assistant",
  role: index % 2 === 0 ? "user" : "assistant",
  content,
  createdAt: BASE_TS + index,
  parent_message_id: index === 0 ? null : `${historyId}-m${index - 1}`
})

/** 60 user/assistant pairs; assistant turns are multi-paragraph markdown. */
const longChat = (historyId: string) =>
  chatBackup(
    historyId,
    Array.from({ length: 120 }, (_, index) =>
      message(
        historyId,
        index,
        index % 2 === 0
          ? `Question ${index / 2}: how does step ${index / 2} work?`
          : [
              `## Step ${(index - 1) / 2}`,
              "",
              "Here is a **detailed** answer with a list:",
              "",
              "- first point",
              "- second point",
              "",
              index === 117 ? "The zephyrine detail appears only here." : "A closing paragraph."
            ].join("\n")
      )
    )
  )

const importFile = (data: unknown) =>
  importPageAssistData(
    new File([JSON.stringify(data)], "backup.json", { type: "application/json" })
  )

const sessionFiles = (sessionId: string, retrievalEnabled = true) => ({
  sessionId,
  retrievalEnabled,
  createdAt: BASE_TS,
  files: [{
    id: `${sessionId}-file`, filename: "notes.txt", type: "text/plain", content: "My notes",
    size: 8, uploadedAt: BASE_TS, processed: true
  }]
})

function captureDownload() {
  const create = vi.fn((_blob: Blob) => "blob:backup")
  vi.stubGlobal("URL", class extends URL {
    static createObjectURL = create
    static revokeObjectURL = vi.fn()
  })
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {})
  return create
}

describe("Import Data restores local chats in one transaction", () => {
  beforeEach(() => db().resetAll())
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it("downloads an empty chat collection when there are no histories", async () => {
    const download = captureDownload()
    await exportPageAssistData()
    const archive = JSON.parse(await download.mock.calls[0][0].text())
    expect(archive.chat).toEqual([])
  })

  it("round-trips attachments and retrieval choices and merges a repeated import", async () => {
    const download = captureDownload()
    const first = chatBackup("first", [message("first", 0, "Question")])
    const second = chatBackup("second", [message("second", 0, "Another question")])
    await importFile({ chat: [first, second] })
    const firstFiles = sessionFiles("first")
    const secondFiles = sessionFiles("second", false)
    await db().sessionFiles.bulkPut([firstFiles, secondFiles, sessionFiles("orphan")])
    await exportPageAssistData()
    const archive = JSON.parse(await download.mock.calls[0][0].text())

    db().resetAll()
    await importFile(archive)
    await importFile(archive)
    expect(await db().sessionFiles.get("first")).toEqual(firstFiles)
    expect(await db().sessionFiles.get("second")).toEqual(secondFiles)
    expect(await db().sessionFiles.count()).toBe(2)
    expect(await db().messages.count()).toBe(2)
  })

  it.each(["messages", "attachments"] as const)(
    "refuses a partial download when reading %s fails and recovers on retry", async (read) => {
      const download = captureDownload()
      await importFile({ chat: [longChat("first"), chatBackup("second", [message("second", 0, "Hello")])] })
      if (read === "messages") {
        vi.spyOn(PageAssistDatabase.prototype, "getChatHistory").mockRejectedValueOnce(new Error("Read failed"))
      } else {
        vi.spyOn(db().sessionFiles, "bulkGet").mockRejectedValueOnce(new Error("Read failed"))
      }
      await expect(exportPageAssistData()).rejects.toThrow("Read failed")
      expect(download).not.toHaveBeenCalled()
      await exportPageAssistData()
      const archive = JSON.parse(await download.mock.calls[0][0].text())
      expect(archive.chat.map(row => [row.history.id, row.messages.length]).sort()).toEqual([
        ["first", 120], ["second", 1]
      ])
    }
  )

  it("rejects attachment records naming a different conversation and rolls back the restore", async () => {
    const old = sessionFiles("unrelated")
    await db().sessionFiles.put(old)
    const chat = { ...chatBackup("first", [message("first", 0, "Question")]), sessionFiles: old }
    await expect(importFile({ chat: [chat] })).rejects.toThrow(/attachment/i)
    expect(await db().chatHistories.count()).toBe(0)
    expect(await db().sessionFiles.get("unrelated")).toEqual(old)
  })

  it("imports the one-message backup the e2e spec uses", async () => {
    await importFile({
      chat: [
        chatBackup("short", [
          message("short", 0, "Local import input; no answer generated.")
        ])
      ]
    })

    expect(await db().chatHistories.get("short")).toBeTruthy()
    expect(await db().messages.where("history_id").equals("short").count()).toBe(1)
  })

  it("imports a 120-message chat and indexes it for content search", async () => {
    await importFile({ chat: [longChat("long")] })

    expect(await db().messages.where("history_id").equals("long").count()).toBe(120)
    const found = await pageAssistDatabase.fullTextSearchChatHistories("zephyrine")
    expect(found.map((history) => history.id)).toEqual(["long"])
  })

  it("rolls back indexed chats when a later section of the backup fails", async () => {
    // Prompts import after chats are written and indexed; a prompt without an
    // id fails there, so only the enclosing transaction can undo the chats.
    const backup = { chat: [{ ...longChat("long"), sessionFiles: sessionFiles("long") }], prompts: [{ title: "no id", content: "x" }] }

    await expect(importFile(backup)).rejects.toThrow(/DataError/)

    expect({
      histories: await db().chatHistories.count(),
      messages: await db().messages.count(),
      tokens: await db().searchTokens.count(),
      files: await db().sessionFiles.count()
    }).toEqual({ histories: 0, messages: 0, tokens: 0, files: 0 })
  })
})
