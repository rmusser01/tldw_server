import { afterEach, describe, expect, it } from "vitest"

import { useACPSessionsStore } from "@/store/acp-sessions"

const resetStore = () => {
  useACPSessionsStore.getState().reset()
}

describe("ACP sessions store", () => {
  afterEach(() => {
    resetStore()
  })

  it("preserves tenancy metadata when replacing a local session with a server session", () => {
    const state = useACPSessionsStore.getState()
    const localId = state.createSession({
      cwd: "/workspace/repo",
      name: "Workspace Session",
      personaId: "persona-1",
      workspaceId: "workspace-1",
      workspaceGroupId: "group-1",
      scopeSnapshotId: "scope-1",
    })

    state.replaceSessionId(localId, "server-session-1")

    const session = useACPSessionsStore.getState().getSession("server-session-1")
    expect(session?.personaId).toBe("persona-1")
    expect(session?.workspaceId).toBe("workspace-1")
    expect(session?.workspaceGroupId).toBe("group-1")
    expect(session?.scopeSnapshotId).toBe("scope-1")
    expect(session?.backendStatus).toBe("active")
  })

  it("hydrates fork lineage and tenancy fields from server session payloads", () => {
    const state = useACPSessionsStore.getState()

    state.upsertSessionsFromServerList([
      {
        session_id: "fork-session-1",
        user_id: 1,
        agent_type: "codex",
        name: "Forked Session",
        status: "active",
        created_at: "2024-01-01T00:00:00.000Z",
        last_activity_at: "2024-01-01T00:01:00.000Z",
        message_count: 2,
        usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
        tags: [],
        has_websocket: false,
        persona_id: "persona-1",
        workspace_id: "workspace-1",
        workspace_group_id: "group-1",
        scope_snapshot_id: "scope-1",
        forked_from: "root-session",
        policy_snapshot_version: "resolved-v1",
        policy_snapshot_fingerprint: "snapshot-123",
        policy_snapshot_refreshed_at: "2026-03-14T12:00:00+00:00",
        policy_summary: { allowed_tool_count: 2, approval_mode: "require_approval" },
        policy_provenance_summary: { source_kinds: ["capability_mapping"] },
        policy_refresh_error: null,
      },
    ])

    state.applySessionDetail({
      session_id: "fork-session-1",
      user_id: 1,
      agent_type: "codex",
      name: "Forked Session",
      status: "active",
      created_at: "2024-01-01T00:00:00.000Z",
      last_activity_at: "2024-01-01T00:01:00.000Z",
      message_count: 2,
      usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
      tags: [],
      has_websocket: false,
      persona_id: "persona-1",
      workspace_id: "workspace-1",
      workspace_group_id: "group-1",
      scope_snapshot_id: "scope-1",
      forked_from: "root-session",
      policy_snapshot_version: "resolved-v1",
      policy_snapshot_fingerprint: "snapshot-123",
      policy_snapshot_refreshed_at: "2026-03-14T12:00:00+00:00",
      policy_summary: { allowed_tool_count: 2, approval_mode: "require_approval" },
      policy_provenance_summary: { source_kinds: ["capability_mapping"] },
      policy_refresh_error: null,
      fork_lineage: ["root-session"],
      messages: [],
      cwd: "/workspace/repo",
    })

    const session = useACPSessionsStore.getState().getSession("fork-session-1")
    expect(session?.forkParentSessionId).toBe("root-session")
    expect(session?.personaId).toBe("persona-1")
    expect(session?.workspaceId).toBe("workspace-1")
    expect(session?.workspaceGroupId).toBe("group-1")
    expect(session?.scopeSnapshotId).toBe("scope-1")
    expect(session?.policySnapshotVersion).toBe("resolved-v1")
    expect(session?.policySnapshotFingerprint).toBe("snapshot-123")
    expect(session?.policySummary?.approval_mode).toBe("require_approval")
    expect(session?.policyProvenanceSummary?.source_kinds).toEqual(["capability_mapping"])
  })

  it("hydrates sanitized macro-origin metadata and invalidates expired linked caches", () => {
    const state = useACPSessionsStore.getState()
    state.applySessionDetail({
      session_id: "linked-1",
      user_id: 1,
      agent_type: "codex",
      name: "Macro Branch",
      status: "active",
      created_at: "2026-09-27T00:00:00.000Z",
      last_activity_at: "2026-09-27T00:01:00.000Z",
      message_count: 2,
      usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
      tags: [],
      has_websocket: false,
      linked_run_id: "run-9",
      linked_branch_id: "branch-9",
      linked_generation: 2,
      linked_root_session_id: "linked-root-9",
      linked_history_status: "saved",
      has_macro_origin: true,
      fork_lineage: ["linked-root-9"],
      messages: [
        { role: "user", content: "Private saved prompt" },
        { role: "assistant", content: "Private saved reply" },
      ],
      cwd: "/workspace/repo",
    })

    const hydrated = useACPSessionsStore.getState().getSession("linked-1")
    expect(hydrated?.linkedRunId).toBe("run-9")
    expect(hydrated?.linkedBranchId).toBe("branch-9")
    expect(hydrated?.linkedGeneration).toBe(2)
    expect(hydrated?.linkedRootSessionId).toBe("linked-root-9")
    expect(hydrated?.linkedHistoryStatus).toBe("saved")
    expect(hydrated?.hasMacroOrigin).toBe(true)
    expect(hydrated?.updates.length).toBeGreaterThan(0)

    state.applySessionDetail({
      session_id: "linked-1",
      user_id: 1,
      agent_type: "codex",
      name: "Macro Branch",
      status: "closed",
      created_at: "2026-09-27T00:00:00.000Z",
      last_activity_at: "2026-09-27T00:01:00.000Z",
      message_count: 2,
      usage: { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3 },
      tags: [],
      has_websocket: false,
      linked_run_id: "run-9",
      linked_branch_id: "branch-9",
      linked_generation: 2,
      linked_root_session_id: "linked-root-9",
      linked_history_status: "expired",
      has_macro_origin: true,
      fork_lineage: ["linked-root-9"],
      messages: [{ role: "user", content: "Must not hydrate" }],
      cwd: "/workspace/repo",
    })

    const expired = useACPSessionsStore.getState().getSession("linked-1")
    expect(expired?.linkedHistoryStatus).toBe("expired")
    expect(expired?.updates).toEqual([])
    expect(expired?.messageCount).toBe(0)
    expect(expired?.backendStatus).toBe("closed")

    const partialize = useACPSessionsStore.persist.getOptions().partialize!
    const persisted = partialize(useACPSessionsStore.getState())
    expect(persisted.sessions["linked-1"].updates).toEqual([])
  })

  it("exposes invalidateExpiredSessionCache and strips expired transcript from partialize", () => {
    const state = useACPSessionsStore.getState()
    state.applySessionDetail({
      session_id: "linked-2",
      user_id: 1,
      agent_type: "codex",
      name: "Linked 2",
      status: "active",
      created_at: "2026-09-27T00:00:00.000Z",
      message_count: 1,
      usage: { prompt_tokens: 1, completion_tokens: 0, total_tokens: 1 },
      tags: [],
      has_websocket: true,
      has_macro_origin: true,
      linked_history_status: "saved",
      fork_lineage: [],
      messages: [{ role: "user", content: "Cached secret message" }],
      cwd: "/workspace/repo",
    })

    state.invalidateExpiredSessionCache("linked-2")
    const session = useACPSessionsStore.getState().getSession("linked-2")
    expect(session?.linkedHistoryStatus).toBe("expired")
    expect(session?.updates).toEqual([])
    expect(session?.runtimeAvailable).toBe(false)
    expect(session?.backendStatus).toBe("closed")

    // Defense in depth: even if updates were somehow injected, partialize drops them.
    useACPSessionsStore.setState((s) => ({
      sessions: {
        ...s.sessions,
        "linked-2": {
          ...s.sessions["linked-2"],
          updates: [{ timestamp: new Date(), type: "user_text", data: { text: "stale" } }],
        },
      },
    }))
    const persisted = useACPSessionsStore.persist.getOptions().partialize!(
      useACPSessionsStore.getState()
    )
    expect(persisted.sessions["linked-2"].updates).toEqual([])
  })

  it("keeps expired state monotonic across list, detail, usage, addUpdate, and absent-session invalidation", () => {
    const state = useACPSessionsStore.getState()
    // Deep link to an expired session not yet present in the store.
    state.invalidateExpiredSessionCache("linked-absent")
    expect(useACPSessionsStore.getState().getSession("linked-absent")?.linkedHistoryStatus).toBe("expired")

    // Subsequent stale list/detail/usage/addUpdate must never resurrect transcript or saved status.
    state.upsertSessionsFromServerList([
      {
        session_id: "linked-absent",
        user_id: 1,
        agent_type: "custom",
        name: "Stale Server Row",
        status: "active",
        created_at: "2026-09-27T00:00:00.000Z",
        last_activity_at: "2026-09-27T00:01:00.000Z",
        message_count: 5,
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        tags: [],
        has_websocket: true,
        runtime_available: true,
        has_macro_origin: true,
        linked_history_status: "saved",
      },
    ])
    state.applySessionDetail({
      session_id: "linked-absent",
      user_id: 1,
      agent_type: "custom",
      name: "Stale Detail",
      status: "active",
      created_at: "2026-09-27T00:00:00.000Z",
      message_count: 5,
      usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      tags: [],
      has_websocket: true,
      has_macro_origin: true,
      linked_history_status: "saved",
      fork_lineage: [],
      messages: [{ role: "assistant", content: "Must stay blocked" }],
      cwd: "/tmp",
    })
    state.applySessionUsage({
      session_id: "linked-absent",
      user_id: 1,
      agent_type: "custom",
      usage: { prompt_tokens: 2, completion_tokens: 2, total_tokens: 4 },
      message_count: 7,
      created_at: "2026-09-27T00:00:00.000Z",
    })
    state.addUpdate("linked-absent", {
      type: "assistant_text",
      data: { text: "Late stream leak" },
    })

    const session = useACPSessionsStore.getState().getSession("linked-absent")
    expect(session?.linkedHistoryStatus).toBe("expired")
    expect(session?.messageCount).toBe(0)
    expect(session?.updates).toEqual([])
    expect(session?.runtimeAvailable).toBe(false)
    expect(session?.backendStatus).toBe("closed")
  })
})
