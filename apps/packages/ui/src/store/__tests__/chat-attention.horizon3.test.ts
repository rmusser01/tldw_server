import { describe, expect, it } from "vitest"
import {
  projectAttentionQueue,
  resolveAttentionRoute,
} from "../chat-attention"

describe("chat-attention Horizon 3 multi-run & fleet projection", () => {
  it("ranks needs_approval & ask_user above blocked_failed, running, unseen_result, and manual_unread across parent and fleet children", () => {
    const items = projectAttentionQueue({
      ownerKey: "user-1",
      agentRuns: [
        {
          sessionId: "acp-running",
          conversationId: "conv-run",
          title: "Refactor worker",
          state: "running",
          updatedAt: 5000,
        },
        {
          sessionId: "acp-child-ask",
          conversationId: "conv-parent",
          title: "SQL migration subagent",
          state: "waiting_ask_user",
          pendingAskUserCount: 1,
          updatedAt: 4500,
          isFleetChild: true,
          parentSessionId: "acp-parent",
        },
        {
          sessionId: "acp-approve",
          conversationId: "conv-app",
          title: "Deploy script",
          state: "waiting_permission",
          pendingPermissionsCount: 1,
          updatedAt: 4800,
        },
        {
          sessionId: "acp-failed",
          conversationId: "conv-fail",
          title: "Build task",
          state: "error",
          updatedAt: 6000,
        },
      ],
      unseenResults: [
        {
          chatId: "conv-unseen",
          source: "server",
          title: "Finished summary",
          completedAt: 7000,
        },
      ],
      manualUnread: [
        {
          chatId: "conv-unread",
          source: "server",
          title: "Follow up later",
          markedAt: 8000,
          capturedRevision: 1,
        },
      ],
    })

    expect(items.map((i) => `${i.id}:${i.kind}`)).toEqual([
      "acp-approve:needs_approval",
      "acp-child-ask:ask_user",
      "acp-failed:blocked_failed",
      "acp-running:running",
      "conv-unseen:unseen_result",
      "conv-unread:manual_unread",
    ])

    // Subagent ask_user row carries "Needs input" label and routes straight into /chat?chat=...&session=...
    const askItem = items.find((i) => i.id === "acp-child-ask")!
    expect(askItem.label).toBe("Needs input")
    expect(askItem.title).toContain("(subagent)")
    expect(resolveAttentionRoute(askItem)).toBe(
      "/chat?chat=conv-parent&session=acp-child-ask"
    )

    // Unbound agent session routes cleanly to /chat?session=...
    expect(
      resolveAttentionRoute({
        id: "acp-standalone",
        targetKind: "acp",
        kind: "running",
        priority: 2,
        title: "Standalone",
        label: "Running",
        updatedAt: 1000,
        sessionId: "acp-standalone",
      })
    ).toBe("/chat?session=acp-standalone")
  })
})
