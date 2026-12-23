// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest"
import {
  CHAT_ATTENTION_LOCAL_STORAGE_KEY,
  projectAttentionQueue,
  useChatAttentionStore
} from "../chat-attention"

describe("Horizon 1.3: Chat Attention Projection, Local-Only Manual Unread & Archive Store", () => {
  beforeEach(() => {
    window.localStorage.clear()
    useChatAttentionStore.getState().resetAllForTests()
  })

  it("projects items in strict priority order: needs_approval > blocked_failed > running > unseen_result > manual_unread", () => {
    const queue = projectAttentionQueue({
      ownerKey: "user-1",
      acpSessions: [
        {
          sessionId: "acp-run",
          title: "Running agent",
          state: "running",
          updatedAt: "2026-12-04T12:00:00Z"
        },
        {
          sessionId: "acp-approve",
          title: "Needs approval agent",
          state: "waiting_permission",
          updatedAt: "2026-12-04T11:00:00Z"
        },
        {
          sessionId: "acp-err",
          title: "Failed agent",
          state: "error",
          updatedAt: "2026-12-04T10:00:00Z"
        }
      ],
      failedServerChatIds: [{ chatId: "srv-fail", title: "Save failed chat" }],
      unseenResults: [
        {
          chatId: "srv-unseen",
          source: "server",
          title: "Finished background reply",
          completedAt: 1733350000000
        }
      ],
      manualUnread: [
        {
          chatId: "srv-unread",
          source: "server",
          title: "Follow up later",
          markedAt: 1733350000000,
          capturedRevision: 3
        },
        // Duplicate chatId also in failedServerChatIds must deduplicate to higher priority
        {
          chatId: "srv-fail",
          source: "server",
          title: "Save failed chat",
          markedAt: 1733350000000,
          capturedRevision: 2
        }
      ]
    })

    expect(queue.map((item) => item.kind)).toEqual([
      "needs_approval",
      "blocked_failed",
      "blocked_failed",
      "running",
      "unseen_result",
      "manual_unread"
    ])
    expect(queue.filter((item) => item.id === "srv-fail")).toHaveLength(1)
    expect(queue.find((item) => item.id === "srv-fail")?.kind).toBe(
      "blocked_failed"
    )
  })

  it("persists manual unread strictly to localStorage (excluded from Sync v2) and clears only its captured revision on deliberate visit", () => {
    const store = useChatAttentionStore.getState()
    store.markManualUnread("owner-a", {
      chatId: "chat-42",
      source: "server",
      title: "Architecture review",
      capturedRevision: 5
    })

    expect(useChatAttentionStore.getState().isManualUnread("owner-a", "chat-42")).toBe(true)
    // Persisted locally in window.localStorage
    const raw = window.localStorage.getItem(CHAT_ATTENTION_LOCAL_STORAGE_KEY)
    expect(raw).toBeTruthy()
    expect(raw).toContain("chat-42")

    // Visiting an older stale revision (4 < 5) must NOT clear the newer unread mark
    useChatAttentionStore.getState().clearManualUnreadOnDeliberateVisit("owner-a", "chat-42", 4)
    expect(useChatAttentionStore.getState().isManualUnread("owner-a", "chat-42")).toBe(true)

    // Deliberate painted visit at captured revision (5) clears it
    useChatAttentionStore.getState().clearManualUnreadOnDeliberateVisit("owner-a", "chat-42", 5)
    expect(useChatAttentionStore.getState().isManualUnread("owner-a", "chat-42")).toBe(false)
  })

  it("tracks owner-scoped archive/unarchive state distinct from trash", () => {
    const store = useChatAttentionStore.getState()
    store.archiveChat("owner-a", "chat-99")
    expect(useChatAttentionStore.getState().isChatArchived("owner-a", "chat-99")).toBe(true)
    expect(useChatAttentionStore.getState().isChatArchived("owner-b", "chat-99")).toBe(false)

    useChatAttentionStore.getState().unarchiveChat("owner-a", "chat-99")
    expect(useChatAttentionStore.getState().isChatArchived("owner-a", "chat-99")).toBe(false)
  })
})
