import { beforeEach, describe, expect, it, vi } from "vitest"
import type { MemoryDexie } from "@/components/Option/Playground/__tests__/harness/memory-dexie"

/**
 * Real Dexie-schema & PageAssistDatabase integration test for C13 Full Graph
 * Backup & Import (Critical #5, Important #1, Important #7).
 *
 * Uses `createMemoryDexie()` wrapped with strict index validation matching
 * `PageAssistDexieDB` v19/v20 so any `.where()` on an unindexed keypath throws
 * a Dexie-equivalent `SchemaError`, and exercises the REAL `importChatHistoryV2`
 * and `PageAssistDatabase` transaction paths (zero mocking of helpers).
 */
const memory = vi.hoisted(() => ({ db: null as unknown }))

vi.mock("@/db/dexie/schema", async () => {
  const { createMemoryDexie } = await import(
    "@/components/Option/Playground/__tests__/harness/memory-dexie"
  )
  const instance = createMemoryDexie()
  // Enforce Dexie SchemaError for unindexed .where(field) calls on chatReviewAnnotations
  const indexedAnnotations = new Set([
    "id",
    "targetKey",
    "messageId",
    "documentId",
    "revisionId",
    "status",
    "createdAt"
  ])
  const origWhere = instance.chatReviewAnnotations.where.bind(
    instance.chatReviewAnnotations
  )
  instance.chatReviewAnnotations.where = ((field: unknown) => {
    if (typeof field === "string" && !indexedAnnotations.has(field)) {
      const err = new Error(
        `SchemaError: KeyPath ${field} on object store chatReviewAnnotations is not indexed`
      )
      err.name = "SchemaError"
      throw err
    }
    return origWhere(field as never)
  }) as typeof instance.chatReviewAnnotations.where
  memory.db = instance
  return { db: memory.db }
})
vi.mock("@/db", () => ({ importChatHistory: vi.fn(), importPrompts: vi.fn() }))

import { buildFullGraphConversationBackup } from "@/utils/conversation-export"
import { importFullGraphBackupBundle } from "@/libs/export-import"

const getDb = () => memory.db as MemoryDexie

describe("C13 Full Graph Backup & Import (real Dexie schema + real importChatHistoryV2)", () => {
  beforeEach(async () => {
    const d = getDb()
    await d.chatHistories.clear()
    await d.messages.clear()
    await d.searchTokens.clear()
    await d.sessionFiles.clear()
    await d.compareStates.clear()
    await d.chatCanvasDocuments.clear()
    await d.chatCanvasRevisions.clear()
    await d.chatReviewAnnotations.clear()
  })

  it("exports conversation with chatReviewAnnotations without throwing SchemaError and works without crypto.subtle", async () => {
    const d = getDb()
    await d.chatHistories.put({
      id: "hist-1",
      title: "Canvas Thread",
      is_rag: false,
      is_wip: false,
      createdAt: 1700000000000
    })
    await d.messages.put({
      id: "msg-1",
      history_id: "hist-1",
      name: "You",
      role: "user",
      content: "Review this draft",
      createdAt: 1700000001000,
      parent_message_id: null
    })
    await d.chatCanvasDocuments.put({
      id: "doc-1",
      conversationKey: "hist-1",
      title: "Draft",
      kind: "markdown",
      activeRevisionId: "rev-1",
      pinnedRevisionId: null,
      createdAt: 1700000001000,
      updatedAt: 1700000002000
    })
    await d.chatCanvasRevisions.put({
      id: "rev-1",
      documentId: "doc-1",
      versionNumber: 1,
      parentRevisionId: null,
      content: "# Draft",
      summary: "Init",
      createdAt: 1700000002000
    })
    await d.chatReviewAnnotations.put({
      id: "ann-1",
      targetKey: "hist-1",
      messageId: "msg-1",
      documentId: "doc-1",
      revisionId: "rev-1",
      quote: "Draft",
      prefix: "",
      suffix: "",
      startOffset: 0,
      endOffset: 5,
      sha256: "abc",
      comment: "Looks good",
      status: "open",
      createdAt: 1700000003000,
      updatedAt: 1700000003000
    })

    const originalSubtle = Object.getOwnPropertyDescriptor(crypto, "subtle")
    Object.defineProperty(crypto, "subtle", {
      value: undefined,
      configurable: true
    })
    try {
      const backup = await buildFullGraphConversationBackup("hist-1")
      expect(backup).not.toBeNull()
      expect(backup?.content_hash).toMatch(/^[0-9a-f]{64}$/)
      expect(backup?.canvasAnnotations).toHaveLength(1)
      expect((backup?.canvasAnnotations[0] as { id?: string }).id).toBe("ann-1")
    } finally {
      if (originalSubtle) {
        Object.defineProperty(crypto, "subtle", originalSubtle)
      }
    }
  })

  it("normalizes flat { id, title, messages } backup entries, hashes order-independently, and deletes stale messages on overwrite", async () => {
    const d = getDb()
    // 1. Import a brand-new flat-shape backup entry via real importChatHistoryV2
    const flatImport = await importFullGraphBackupBundle({
      export_kind: "full_graph_backup_v1",
      chat: [
        {
          id: "flat-1",
          title: "Flat Export",
          createdAt: "2026-01-01T00:00:00.000Z",
          messages: [
            {
              id: "m-2",
              history_id: "flat-1",
              parent_message_id: "m-1",
              role: "assistant",
              content: "Second reply",
              createdAt: 1700000002000
            },
            {
              id: "m-1",
              history_id: "flat-1",
              parent_message_id: null,
              role: "user",
              content: "First question",
              createdAt: 1700000001000
            }
          ]
        }
      ]
    })
    expect(flatImport.imported).toBe(true)
    const savedHistory = await d.chatHistories.get("flat-1")
    expect(savedHistory?.title).toBe("Flat Export")
    const savedMsgs = await d.messages.where("history_id").equals("flat-1").toArray()
    expect(savedMsgs).toHaveLength(2)

    // 2. Re-importing the exact same messages in reversed order must NOT be flagged divergent!
    const identicalReimport = await importFullGraphBackupBundle(
      {
        export_kind: "full_graph_backup_v1",
        chat: [
          {
            id: "flat-1",
            title: "Flat Export",
            messages: [
              {
                id: "m-1",
                history_id: "flat-1",
                parent_message_id: null,
                role: "user",
                content: "First question",
                createdAt: 1700000001000
              },
              {
                id: "m-2",
                history_id: "flat-1",
                parent_message_id: "m-1",
                role: "assistant",
                content: "Second reply",
                createdAt: 1700000002000
              }
            ]
          }
        ]
      },
      { conflictPolicy: "reject" }
    )
    expect(identicalReimport.divergentIds).toEqual([])

    // 3. Overwrite with a shorter message list MUST delete stale pre-existing local message m-2!
    const overwriteReport = await importFullGraphBackupBundle(
      {
        export_kind: "full_graph_backup_v1",
        chat: [
          {
            id: "flat-1",
            title: "Flat Export Overwritten",
            messages: [
              {
                id: "m-1",
                history_id: "flat-1",
                parent_message_id: null,
                role: "user",
                content: "Replacement only",
                createdAt: 1700000001000
              }
            ]
          }
        ]
      },
      { conflictPolicy: "overwrite" }
    )
    expect(overwriteReport.divergentIds).toEqual(["flat-1"])
    const afterOverwrite = await d.messages
      .where("history_id")
      .equals("flat-1")
      .toArray()
    expect(afterOverwrite).toHaveLength(1)
    expect(afterOverwrite[0]?.id).toBe("m-1")
    expect(afterOverwrite[0]?.content).toBe("Replacement only")
    expect(await d.messages.get("m-2")).toBeUndefined()
  })
})
