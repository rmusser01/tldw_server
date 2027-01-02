import React from "react"
import userEvent from "@testing-library/user-event"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const store = vi.hoisted(() => ({
  consent: new Map<string, Record<string, unknown>>(),
  outbox: new Map<string, Record<string, unknown>>(),
  conflicts: new Map<string, Record<string, unknown>>(),
  manifests: new Map<string, Record<string, unknown>>(),
  histories: new Map<string, Record<string, unknown>>(),
  messages: new Map<string, Record<string, unknown>>(),
  searchTokens: [] as Array<{ token: string; history_id: string }>,
  connectionConfig: {
    serverUrl: "https://sync.example.com",
    authMode: "multi-user",
    accessToken: "",
    apiKey: "",
    orgId: 1
  }
}))

vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    loading: false,
    config: store.connectionConfig
  })
}))

vi.mock("@/db/dexie/schema", () => ({
  db: {
    transaction: async (_mode: unknown, _tables: unknown, run: () => Promise<void>) =>
      run(),
    chatHistories: {
      get: async (id: string) => store.histories.get(id),
      put: async (row: Record<string, unknown>) => {
        store.histories.set(String(row.id), row)
      },
      delete: async (id: string) => {
        store.histories.delete(id)
      }
    },
    messages: {
      get: async (id: string) => store.messages.get(id),
      put: async (row: Record<string, unknown>) => {
        store.messages.set(String(row.id), row)
      },
      delete: async (id: string) => {
        store.messages.delete(id)
      },
      where: (field: string) => ({
        equals: (val: unknown) => ({
          toArray: async () =>
            Array.from(store.messages.values()).filter((r) => r[field] === val),
          delete: async () => {
            let count = 0
            for (const [k, v] of Array.from(store.messages.entries())) {
              if (v[field] === val) {
                store.messages.delete(k)
                count += 1
              }
            }
            return count
          }
        })
      })
    },
    searchTokens: {
      filter: (predicate: (row: { token: string; history_id: string }) => boolean) => ({
        delete: async () => {
          const before = store.searchTokens.length
          store.searchTokens = store.searchTokens.filter((row) => !predicate(row))
          return before - store.searchTokens.length
        }
      })
    },
    syncConsentState: {
      get: async (key: string) => store.consent.get(key),
      put: async (row: Record<string, unknown>) => {
        store.consent.set(String(row.scopeKey), row)
      }
    },
    syncOutbox: {
      put: async (row: Record<string, unknown>) => {
        store.outbox.set(String(row.clientEnvelopeId), row)
      },
      where: (field: string) => ({
        equals: (val: unknown) => ({
          toArray: async () =>
            Array.from(store.outbox.values()).filter((r) => r[field] === val)
        })
      })
    },
    syncConflicts: {
      get: async (id: string) => store.conflicts.get(id),
      put: async (row: Record<string, unknown>) => {
        store.conflicts.set(String(row.conflictId), row)
      },
      toArray: async () => Array.from(store.conflicts.values()),
      where: (field: string) => ({
        equals: (val: unknown) => ({
          toArray: async () =>
            Array.from(store.conflicts.values()).filter((r) => r[field] === val)
        })
      })
    },
    syncAttachmentManifests: {
      get: async (id: string) => store.manifests.get(id),
      put: async (row: Record<string, unknown>) => {
        store.manifests.set(String(row.manifestId), row)
      }
    }
  }
}))

import { tldwClient } from "@/services/tldw/TldwApiClient"
import { ConnectedSyncConflictDrawer } from "@/components/Option/Playground/SyncConflictDrawer"
import { ChatSyncV2Client } from "../client"

const enableSyncFor = (scopeKey: string, consentRevision = 1) => {
  store.consent.set(scopeKey, {
    scopeKey,
    consentRevision,
    syncEnabled: true,
    detachedEpochs: {},
    lastCursorByDataset: {},
    updatedAt: Date.now()
  })
}

describe("Sync v2 H4 Browser Client Engine (F04, F06, F07)", () => {
  beforeEach(() => {
    store.consent.clear()
    store.outbox.clear()
    store.conflicts.clear()
    store.manifests.clear()
    store.histories.clear()
    store.messages.clear()
    store.searchTokens = []
    vi.restoreAllMocks()
  })

  it("defaults fresh local consent to syncEnabled=false and fences enqueue/flush/pull/manifests until opted in", async () => {
    const client = new ChatSyncV2Client({ scopeKey: "u-fresh", deviceId: "dev-1" })
    const consent = await client.getLocalConsent()
    expect(consent.syncEnabled).toBe(false)

    expect(
      await client.enqueueMutation({
        datasetId: "ds-1",
        domain: "chat.message",
        objectId: "m1",
        operation: "append",
        payload: { content: "Blocked before opt-in" }
      })
    ).toBeNull()
    expect((await client.flushOutbox("ds-1")).fencedOut).toBe(true)
    expect((await client.pullDataset("ds-1")).fencedOut).toBe(true)
    await expect(
      client.stageAttachmentManifest({
        datasetId: "ds-1",
        manifestId: "man-blocked",
        conversationId: "conv-1",
        requiredBlobs: []
      })
    ).rejects.toThrow("sync_consent_fenced")
    expect(
      await client.markManifestBlobStaged("ds-1", "man-blocked", "sha256:x")
    ).toBeNull()
  })

  it("fences out held in-flight push responses, aborts all active controllers, and preserves other accounts' outboxes (F04)", async () => {
    enableSyncFor("u1", 1)
    enableSyncFor("u2", 1)
    const clientA = new ChatSyncV2Client({ scopeKey: "u1", deviceId: "dev-a" })
    const clientB = new ChatSyncV2Client({ scopeKey: "u2", deviceId: "dev-b" })

    await clientA.enqueueMutation({
      datasetId: "ds-1",
      domain: "chat.message",
      objectId: "m1",
      operation: "edit",
      baseRevision: 1,
      payload: {
        content: "Updated offline",
        extra_metadata: {
          provider_continuation_v1: {
            provider: "openai",
            response_id: "resp_1",
            run_scoped: true
          }
        }
      },
      clientEnvelopeId: "env-1"
    })
    await clientB.enqueueMutation({
      datasetId: "ds-1",
      domain: "chat.message",
      objectId: "m2",
      operation: "edit",
      baseRevision: 1,
      payload: { content: "Account B offline edit" },
      clientEnvelopeId: "env-b1"
    })
    // provider_continuation_v1 must be stripped at enqueue
    expect(
      (store.outbox.get("env-1")?.payload as Record<string, unknown>)?.extra_metadata
    ).toBeUndefined()
    expect(store.outbox.get("env-1")?.scopeKey).toBe("u1")
    expect(store.outbox.get("env-b1")?.scopeKey).toBe("u2")

    let resolvePush!: (val: unknown) => void
    let resolvePull!: (val: unknown) => void
    const capturedSignals: AbortSignal[] = []
    const reqSpy = vi.spyOn(tldwClient, "request").mockImplementation((init) => {
      const req = init as { path?: string; abortSignal?: AbortSignal }
      if (req.abortSignal) capturedSignals.push(req.abortSignal)
      if (req.path === "/api/v1/sync/v2/chat/push") {
        return new Promise((r) => {
          resolvePush = r
        }) as never
      }
      if (req.path?.startsWith("/api/v1/sync/v2/chat/pull")) {
        return new Promise((r) => {
          resolvePull = r
        }) as never
      }
      return Promise.resolve({
        consent_revision: 2,
        sync_enabled: false,
        detached_epochs: { "ds-1": 2 }
      }) as never
    })

    const flushPromise = clientA.flushOutbox("ds-1")
    const pullPromise = clientA.pullDataset("ds-1")
    await waitFor(() => expect(capturedSignals.length).toBe(2))

    // User A disables & detaches mid-flight -> aborts BOTH push & pull controllers!
    await clientA.updateConsent({ syncEnabled: false, detachDatasetId: "ds-1" })
    expect(capturedSignals.every((sig) => sig.aborted)).toBe(true)
    expect(store.outbox.get("env-1")?.status).toBe("discarded_detached")
    // Account B's pending outbox MUST remain untouched!
    expect(store.outbox.get("env-b1")?.status).toBe("pending")

    resolvePush({
      consent_revision: 1,
      accepted: [{ client_envelope_id: "env-1", object_id: "m1", server_cursor: 1, object_revision: 2 }],
      conflicts: [],
      next_cursor: 1
    })
    resolvePull({ envelopes: [], held_manifest_ids: [], next_cursor: 0 })
    const [flushOutcome, pullOutcome] = await Promise.all([flushPromise, pullPromise])
    expect(flushOutcome.fencedOut).toBe(true)
    expect(pullOutcome.fencedOut).toBe(true)
    expect(store.outbox.get("env-1")?.status).toBe("discarded_detached")
    expect(store.consent.get("u1")?.syncEnabled).toBe(false)
    expect(reqSpy).toHaveBeenCalled()
  })

  it("records scoped CAS conflicts, sends device_id on push/pull/manifests/resolve, and isolates conflict resolution across scopes (F06/F07)", async () => {
    enableSyncFor("u1", 1)
    enableSyncFor("u2", 1)
    const client = new ChatSyncV2Client({ scopeKey: "u1", deviceId: "dev-web" })
    const otherClient = new ChatSyncV2Client({ scopeKey: "u2", deviceId: "dev-u2" })

    await client.enqueueMutation({
      datasetId: "ds-1",
      domain: "chat.message",
      objectId: "m1",
      operation: "edit",
      baseRevision: 1,
      payload: { content: "Local branch edit" },
      clientEnvelopeId: "env-c1"
    })

    const reqSpy = vi
      .spyOn(tldwClient, "request")
      .mockResolvedValueOnce({
        consent_revision: 1,
        accepted: [],
        conflicts: [
          {
            conflict_id: "conf-1",
            client_envelope_id: "env-c1",
            domain: "chat.message",
            object_id: "m1",
            server_revision: 2,
            local_payload: { content: "Local branch edit" },
            remote_payload: { content: "Server edit" }
          }
        ],
        next_cursor: 5
      })
      .mockResolvedValueOnce({
        conflict_id: "conf-1",
        status: "resolved",
        created_duplicate_id: "m1-dup"
      })
      .mockResolvedValueOnce({ manifest_id: "man-1", state: "staging" })
      .mockResolvedValueOnce({
        manifest_id: "man-1",
        state: "ready",
        staged_blobs: ["sha256:abc"]
      })

    const flush = await client.flushOutbox("ds-1")
    expect(flush.conflictCount).toBe(1)
    expect(store.conflicts.get("conf-1")?.scopeKey).toBe("u1")
    expect(store.conflicts.get("conf-1")?.status).toBe("unresolved")

    // Another account cannot resolve u1's conflict!
    await expect(
      otherClient.resolveConflict("conf-1", "overwrite")
    ).rejects.toThrow("Sync conflict not found")

    const res = await client.resolveConflict("conf-1", "duplicate_rename")
    expect(res.createdDuplicateId).toBe("m1-dup")
    expect(store.conflicts.get("conf-1")?.status).toBe("resolved")
    expect(reqSpy.mock.calls[1]?.[0]).toEqual(
      expect.objectContaining({
        path: "/api/v1/sync/v2/chat/conflicts/conf-1/resolve",
        body: expect.objectContaining({ device_id: "dev-web" })
      })
    )

    const stagedManifest = await client.stageAttachmentManifest({
      datasetId: "ds-1",
      manifestId: "man-1",
      conversationId: "conv-1",
      requiredBlobs: [
        { blob_hash: "sha256:abc", size_bytes: 64, mime_type: "image/png", role: "message_image" }
      ]
    })
    expect(stagedManifest.state).toBe("staging")
    expect(stagedManifest.scopeKey).toBe("u1")
    expect(reqSpy.mock.calls[2]?.[0]).toEqual(
      expect.objectContaining({
        path: "/api/v1/sync/v2/chat/manifests",
        body: expect.objectContaining({ device_id: "dev-web" })
      })
    )

    const readyManifest = await client.markManifestBlobStaged(
      "ds-1",
      "man-1",
      "sha256:abc"
    )
    expect(readyManifest?.state).toBe("ready")
    expect(reqSpy.mock.calls[3]?.[0]).toEqual(
      expect.objectContaining({
        path: "/api/v1/sync/v2/chat/manifests/man-1/stage-blob",
        body: expect.objectContaining({ device_id: "dev-web" })
      })
    )
  })

  it("materializes pulled remote conversations with owner keys, passes device_id, and cascades tombstones to child messages and searchTokens", async () => {
    enableSyncFor("u1", 1)
    const client = new ChatSyncV2Client({ scopeKey: "u1", deviceId: "dev-web" })
    const reqSpy = vi
      .spyOn(tldwClient, "request")
      .mockResolvedValueOnce({
        envelopes: [
          {
            server_cursor: 10,
            client_envelope_id: "e-conv-1",
            domain: "chat.conversation",
            object_id: "conv-remote-1",
            operation: "upsert",
            object_revision: 1,
            content_hash: "h1",
            payload: { title: "Remote Synced Chat" }
          },
          {
            server_cursor: 11,
            client_envelope_id: "e-msg-1",
            domain: "chat.message",
            object_id: "msg-remote-1",
            operation: "append",
            object_revision: 1,
            content_hash: "h2",
            payload: {
              conversation_id: "conv-remote-1",
              role: "assistant",
              content: "Hello from other device!"
            }
          }
        ],
        held_manifest_ids: [],
        next_cursor: 11
      })
      .mockResolvedValueOnce({
        envelopes: [
          {
            server_cursor: 12,
            client_envelope_id: "e-conv-del",
            domain: "chat.conversation",
            object_id: "conv-remote-1",
            operation: "tombstone",
            object_revision: 2,
            content_hash: "h3",
            payload: {}
          }
        ],
        held_manifest_ids: [],
        next_cursor: 12
      })

    const pulled = await client.pullDataset("ds-1")
    expect(pulled.fencedOut).toBe(false)
    expect(pulled.appliedCount).toBe(2)
    expect(reqSpy.mock.calls[0]?.[0]).toEqual(
      expect.objectContaining({
        path: expect.stringContaining("device_id=dev-web"),
        abortSignal: expect.any(AbortSignal)
      })
    )
    expect(store.histories.get("conv-remote-1")).toMatchObject({
      title: "Remote Synced Chat",
      local_owner_key: "u1",
      server_scope_key: "u1"
    })
    expect(store.messages.get("msg-remote-1")?.content).toBe(
      "Hello from other device!"
    )

    store.searchTokens.push({ token: "hello", history_id: "conv-remote-1" })
    const tombstonePull = await client.pullDataset("ds-1")
    expect(tombstonePull.appliedCount).toBe(1)
    expect(store.histories.get("conv-remote-1")).toBeUndefined()
    expect(store.messages.get("msg-remote-1")).toBeUndefined()
    expect(store.searchTokens).toEqual([])
  })

  it("ConnectedSyncConflictDrawer isolates conflicts by scopeKey, handles resolution errors visibly, and closes on Escape/backdrop", async () => {
    store.conflicts.set("c-alice", {
      conflictId: "c-alice",
      scopeKey: "scope-alice",
      datasetId: "ds-1",
      domain: "chat.message",
      objectId: "m-alice",
      clientEnvelopeId: "env-a",
      serverRevision: 2,
      localPayload: { content: "Alice secret local text" },
      remotePayload: { content: "Alice remote text" },
      status: "unresolved",
      createdAt: Date.now()
    })
    store.conflicts.set("c-bob", {
      conflictId: "c-bob",
      scopeKey: "scope-bob",
      datasetId: "ds-1",
      domain: "chat.message",
      objectId: "m-bob",
      clientEnvelopeId: "env-b",
      serverRevision: 3,
      localPayload: { content: "Bob private conflict" },
      remotePayload: { content: "Bob remote" },
      status: "unresolved",
      createdAt: Date.now()
    })

    const { rerender } = render(
      React.createElement(ConnectedSyncConflictDrawer, {
        scopeKey: "scope-alice"
      })
    )
    await waitFor(() => {
      expect(screen.getByTestId("sync-conflicts-trigger")).toBeTruthy()
    })
    fireEvent.click(screen.getByTestId("sync-conflicts-trigger"))

    const user = userEvent.setup()
    const close = screen.getByRole("button", { name: "Close" })
    const keepServer = screen.getByRole("button", { name: "Keep Server" })
    expect(document.activeElement).toBe(close)
    await user.tab({ shift: true })
    expect(document.activeElement).toBe(keepServer)
    await user.tab()
    expect(document.activeElement).toBe(close)
    const dialog = screen.getByRole("dialog")
    expect(dialog.getAttribute("aria-modal")).toBe("true")
    expect(screen.getByText("Alice secret local text")).toBeTruthy()
    expect(screen.queryByText("Bob private conflict")).toBeNull()

    // Failing resolveConflict displays a visible error alert (no unhandled rejection)
    vi.spyOn(tldwClient, "request").mockRejectedValueOnce(
      Object.assign(new Error("private device id"), { status: 403, detail: { code: "device_revoked" } })
    )
    fireEvent.click(screen.getByRole("button", { name: "Use Mine" }))
    await waitFor(() => {
      expect(screen.getByRole("alert").textContent).toContain("This device no longer has permission to sync.")
      expect(screen.getByRole("alert").textContent).not.toContain("private device id")
    })

    // Escape closes the drawer
    fireEvent(dialog, new Event("cancel", { cancelable: true }))
    expect(screen.queryByRole("dialog")).toBeNull()

    expect(document.activeElement).toBe(screen.getByTestId("sync-conflicts-trigger"))

    // Reopen and verify backdrop click dismisses it
    fireEvent.click(screen.getByTestId("sync-conflicts-trigger"))
    expect(screen.getByRole("dialog")).toBeTruthy()
    fireEvent.click(screen.getByTestId("sync-conflict-backdrop"))
    expect(screen.queryByRole("dialog")).toBeNull()

    let rejectResolution!: (error: Error) => void
    const delayed = new Promise<never>((_, reject) => { rejectResolution = reject })
    const resolve = vi.spyOn(ChatSyncV2Client.prototype, "resolveConflict").mockReturnValueOnce(delayed)
    fireEvent.click(screen.getByTestId("sync-conflicts-trigger"))
    await user.click(screen.getByRole("button", { name: "Keep Both" }))
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close" }))
    await user.tab()
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Close" }))
    expect(resolve).toHaveBeenCalledWith("c-alice", "duplicate_rename")

    // Account switch resets local state and shows only Bob's conflict
    rerender(
      React.createElement(ConnectedSyncConflictDrawer, {
        scopeKey: "scope-bob"
      })
    )
    await waitFor(() => {
      expect(screen.getByTestId("sync-conflicts-trigger")).toBeTruthy()
    })
    fireEvent.click(screen.getByTestId("sync-conflicts-trigger"))
    expect(screen.getByText("Bob private conflict")).toBeTruthy()
    expect(screen.queryByText("Alice secret local text")).toBeNull()
    await act(async () => { rejectResolution(new Error("late error")) })
    expect(screen.queryByRole("alert")).toBeNull()
  })
})
