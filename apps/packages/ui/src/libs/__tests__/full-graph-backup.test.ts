import { beforeEach, describe, expect, it, vi } from "vitest"

const mockState = vi.hoisted(() => ({
  histories: new Map<string, Record<string, unknown>>(),
  messages: [] as Record<string, unknown>[],
  sessionFiles: [] as Record<string, unknown>[],
  compareStates: new Map<string, Record<string, unknown>>(),
  chatToolStates: new Map<string, Record<string, unknown>>(),
  canvasDocuments: [] as Record<string, unknown>[],
  canvasRevisions: [] as Record<string, unknown>[],
  canvasAnnotations: [] as Record<string, unknown>[],
  importedChatCalls: [] as unknown[][]
}))

vi.mock("@/db", () => ({ importChatHistory: vi.fn(), importPrompts: vi.fn() }))
vi.mock("@/services/prompt-local-owner", () => ({
  capturePromptOwnerScope: async () => ({
    ownerId: "alice",
    assertCurrent: () => {},
    release: () => {}
  })
}))
vi.mock("@/db/dexie/helpers", () => ({
  exportChatHistory: async () =>
    Array.from(mockState.histories.values()).map((h) => ({
      ...h,
      messages: mockState.messages.filter((m) => m.history_id === h.id)
    })),
  exportPrompts: async () => [],
  exportModels: async () => [],
  exportNicknames: async () => [],
  exportOAIConfigs: async () => [],
  importChatHistoryV2: async (entries: unknown[]) => {
    mockState.importedChatCalls.push(entries)
  },
  importModelsV2: async () => {},
  importNicknamesV2: async () => {},
  importPromptsV2: async () => {}
}))
vi.mock("@/db/dexie/schema", () => ({
  db: {
    transaction: async (_mode: unknown, _tables: unknown, run: () => Promise<void>) =>
      run(),
    chatHistories: {
      get: async (id: string) => mockState.histories.get(id)
    },
    messages: {
      where: () => ({
        equals: (id: string) => ({
          toArray: async () =>
            mockState.messages.filter((m) => m.history_id === id)
        })
      })
    },
    sessionFiles: {
      toArray: async () => mockState.sessionFiles,
      bulkPut: async (rows: Record<string, unknown>[]) => {
        mockState.sessionFiles.push(...rows)
      },
      where: () => ({
        equals: (id: string) => ({
          toArray: async () =>
            mockState.sessionFiles.filter((f) => f.sessionId === id)
        })
      })
    },
    compareStates: {
      toArray: async () => Array.from(mockState.compareStates.values()),
      get: async (id: string) => mockState.compareStates.get(id),
      bulkPut: async (rows: Record<string, unknown>[]) => {
        for (const r of rows) {
          mockState.compareStates.set(String(r.history_id), r)
        }
      }
    },
    chatToolStates: {
      toArray: async () => Array.from(mockState.chatToolStates.values()),
      bulkPut: async (rows: Record<string, unknown>[]) => {
        for (const r of rows) {
          mockState.chatToolStates.set(String(r.history_id), r)
        }
      }
    },
    chatCanvasDocuments: {
      toArray: async () => mockState.canvasDocuments,
      bulkPut: async (rows: Record<string, unknown>[]) => {
        mockState.canvasDocuments.push(...rows)
      },
      where: () => ({
        equals: (id: string) => ({
          toArray: async () =>
            mockState.canvasDocuments.filter((d) => d.conversationKey === id)
        })
      })
    },
    chatCanvasRevisions: {
      toArray: async () => mockState.canvasRevisions,
      bulkPut: async (rows: Record<string, unknown>[]) => {
        mockState.canvasRevisions.push(...rows)
      }
    },
    chatReviewAnnotations: {
      toArray: async () => mockState.canvasAnnotations,
      bulkPut: async (rows: Record<string, unknown>[]) => {
        mockState.canvasAnnotations.push(...rows)
      },
      where: () => ({
        equals: (id: string) => ({
          toArray: async () =>
            mockState.canvasAnnotations.filter((a) => a.conversationKey === id)
        })
      })
    }
  }
}))

import { buildFullGraphConversationBackup } from "@/utils/conversation-export"
import {
  buildFullGraphBackupBundle,
  importFullGraphBackupBundle
} from "@/libs/export-import"

describe("C13 Full Graph Backup & Declared-Fidelity Import", () => {
  beforeEach(() => {
    mockState.histories.clear()
    mockState.messages = []
    mockState.sessionFiles = []
    mockState.compareStates.clear()
    mockState.chatToolStates.clear()
    mockState.canvasDocuments = []
    mockState.canvasRevisions = []
    mockState.canvasAnnotations = []
    mockState.importedChatCalls = []
  })

  it("exports full conversation graph, lineage, Canvas sidecars, and strips provider_continuation_v1", async () => {
    mockState.histories.set("h1", {
      id: "h1",
      title: "Branch Child",
      root_id: "root-0",
      parent_conversation_id: "root-0",
      forked_from_message_id: "m0",
      createdAt: 1700000000000
    })
    mockState.messages.push({
      id: "m1",
      history_id: "h1",
      parent_message_id: "m0",
      role: "assistant",
      content: "Analyzed.",
      createdAt: 1700000001000,
      metadataExtra: {
        retained_thinking_v1: {
          blocks: [{ type: "thinking", text: "Check proof" }],
          signature_intact: true
        },
        provider_continuation_v1: {
          provider: "openai",
          response_id: "resp_strip_me",
          run_scoped: true
        }
      }
    })
    mockState.canvasDocuments.push({
      id: "doc-1",
      conversationKey: "h1",
      title: "Spec"
    })
    mockState.canvasRevisions.push({ id: "rev-1", documentId: "doc-1" })

    const backup = await buildFullGraphConversationBackup("h1")
    expect(backup?.export_kind).toBe("full_graph_backup_v1")
    expect(backup?.parent_conversation_id).toBe("root-0")
    expect(backup?.canvasDocuments).toHaveLength(1)
    expect(backup?.canvasRevisions).toHaveLength(1)
    expect(backup?.fidelity_manifest.stripped_domains).toContain(
      "provider_continuation_v1"
    )
    expect(backup?.messages[0]?.metadataExtra?.retained_thinking_v1).toBeDefined()
    expect(
      backup?.messages[0]?.metadataExtra?.provider_continuation_v1
    ).toBeUndefined()
  })

  it("detects divergent canonical IDs on bundle import and preserves both copies by default", async () => {
    mockState.histories.set("h1", { id: "h1", title: "Local Thread" })
    mockState.messages.push({
      id: "m1",
      history_id: "h1",
      role: "user",
      content: "Local version"
    })

    const bundle = await buildFullGraphBackupBundle("alice")
    expect(bundle.fidelity_manifest.export_kind).toBe("full_graph_backup_v1")

    const report = await importFullGraphBackupBundle(
      {
        export_kind: "full_graph_backup_v1",
        fidelity_manifest: { lossy_fields: ["external_blob"] },
        unknownFutureSection: [1, 2, 3],
        chat: [
          {
            id: "h1",
            title: "Local Thread",
            messages: [
              { id: "m1", history_id: "h1", role: "user", content: "Remote edit" }
            ]
          }
        ],
        canvasDocuments: [{ id: "doc-2", conversationKey: "h1" }]
      },
      { conflictPolicy: "duplicate_rename" }
    )

    expect(report.divergentIds).toEqual(["h1"])
    expect(Object.keys(report.renamedIds)).toEqual(["h1"])
    expect(report.warnings.some((w) => w.includes("Unsupported backup domains"))).toBe(true)
    expect(report.warnings.some((w) => w.includes("lossy fields"))).toBe(true)
    expect(mockState.canvasDocuments).toHaveLength(1)
    expect(mockState.canvasDocuments[0]?.conversationKey).toBe(report.renamedIds.h1)
  })

  it("handles exportChatHistory { history, messages } shape, remaps duplicate message graphs, and excludes cross-owner sidecars", async () => {
    mockState.histories.set("h1", { id: "h1", title: "Local Thread" })
    mockState.messages.push(
      { id: "m1", history_id: "h1", parent_message_id: null, role: "user", content: "Original" },
      { id: "m2", history_id: "h1", parent_message_id: "m1", role: "assistant", content: "Reply" }
    )
    // Add both alice's sidecar and bob's leftover sidecar from another account
    mockState.canvasDocuments.push(
      { id: "doc-alice", ownerId: "alice", conversationKey: "h1", title: "Alice Doc" },
      { id: "doc-bob", ownerId: "bob", conversationKey: "h1", title: "Bob Secret Doc" },
      { id: "doc-other-conv", ownerId: "alice", conversationKey: "other", title: "Other" }
    )

    const bundle = await buildFullGraphBackupBundle("alice")
    expect(bundle.canvasDocuments).toHaveLength(1)
    expect((bundle.canvasDocuments[0] as Record<string, unknown>).id).toBe("doc-alice")

    // Re-import wrapped { history, messages } shape with divergent edit -> remaps BOTH msg ids and parent_message_id!
    const report = await importFullGraphBackupBundle(
      {
        export_kind: "full_graph_backup_v1",
        chat: [
          {
            history: { id: "h1", title: "Local Thread" },
            messages: [
              { id: "m1", history_id: "h1", parent_message_id: null, role: "user", content: "Divergent" },
              { id: "m2", history_id: "h1", parent_message_id: "m1", role: "assistant", content: "Divergent Reply" }
            ]
          }
        ]
      },
      { conflictPolicy: "duplicate_rename" }
    )
    expect(report.divergentIds).toEqual(["h1"])
    const importedEntry = mockState.importedChatCalls[0]?.[0] as {
      history: { id: string }
      messages: Array<{ id: string; parent_message_id: string | null; history_id: string }>
    }
    expect(importedEntry.history.id).toBe(report.renamedIds.h1)
    expect(importedEntry.messages[0].id).not.toBe("m1")
    expect(importedEntry.messages[1].parent_message_id).toBe(importedEntry.messages[0].id)
    expect(importedEntry.messages[1].history_id).toBe(report.renamedIds.h1)
  })

  it("exports and imports chat tool states", async () => {
    mockState.histories.set("h1", { id: "h1", title: "Local Thread" })
    mockState.messages.push({ id: "m1", history_id: "h1", role: "user", content: "Local" })
    const toolState = {
      history_id: "h1",
      webSearch: true,
      toolChoice: "auto",
      instructions: { systemPrompt: "Be brief", templateId: null, selectedSystemPrompt: null },
      style: { temperature: 0.2 },
      updatedAt: 1
    }
    mockState.chatToolStates.set("h1", toolState)
    mockState.chatToolStates.set("other", { ...toolState, history_id: "other" })

    const bundle = await buildFullGraphBackupBundle("alice")
    expect(bundle.chatToolStates).toEqual([toolState])
    expect(bundle.fidelity_manifest.included_domains).toContain("chatToolStates")

    const report = await importFullGraphBackupBundle(
      {
        export_kind: "full_graph_backup_v1",
        chat: [{ id: "h1", title: "Local Thread", messages: [{ id: "m1", history_id: "h1", role: "user", content: "Remote" }] }],
        chatToolStates: [toolState]
      },
      { conflictPolicy: "duplicate_rename" }
    )
    expect(report.warnings.some((w) => w.includes("Unsupported backup domains"))).toBe(false)
    expect(mockState.chatToolStates.get(report.renamedIds.h1)).toMatchObject({
      ...toolState,
      history_id: report.renamedIds.h1
    })
  })
})
