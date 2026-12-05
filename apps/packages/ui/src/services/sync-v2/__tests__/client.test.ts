import { beforeEach, describe, expect, it, vi } from "vitest"

const store = vi.hoisted(() => ({
  consent: new Map<string, Record<string, unknown>>(),
  outbox: new Map<string, Record<string, unknown>>(),
  conflicts: new Map<string, Record<string, unknown>>(),
  manifests: new Map<string, Record<string, unknown>>()
}))

vi.mock("@/db/dexie/schema", () => ({
  db: {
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
      }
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
import { ChatSyncV2Client } from "../client"

describe("Sync v2 H4 Browser Client Engine (F04, F06, F07)", () => {
  beforeEach(() => {
    store.consent.clear()
    store.outbox.clear()
    store.conflicts.clear()
    store.manifests.clear()
    vi.restoreAllMocks()
  })

  it("fences out held in-flight push responses when user disables/detaches mid-flight (F04)", async () => {
    const client = new ChatSyncV2Client({ scopeKey: "u1", deviceId: "dev-web" })
    await client.enqueueMutation({
      datasetId: "ds-1",
      domain: "chat.message",
      objectId: "m1",
      operation: "edit",
      baseRevision: 1,
      payload: { content: "Updated offline", extra_metadata: { provider_continuation_v1: { provider: "openai", response_id: "resp_1", run_scoped: true } } },
      clientEnvelopeId: "env-1"
    })
    // provider_continuation_v1 must be stripped at enqueue
    expect(
      (store.outbox.get("env-1")?.payload as Record<string, unknown>)?.extra_metadata
    ).toBeUndefined()

    let resolvePush!: (val: unknown) => void
    const reqSpy = vi.spyOn(tldwClient, "request").mockImplementation((init) => {
      if ((init as { path?: string })?.path === "/api/v1/sync/v2/chat/push") {
        return new Promise((r) => {
          resolvePush = r
        }) as never
      }
      return Promise.resolve({
        consent_revision: 2,
        sync_enabled: false,
        detached_epochs: { "ds-1": 2 }
      }) as never
    })

    const flushPromise = client.flushOutbox("ds-1")
    // User disables & detaches mid-flight!
    await client.updateConsent({ syncEnabled: false, detachDatasetId: "ds-1" })
    expect(store.outbox.get("env-1")?.status).toBe("discarded_detached")

    // Held push response finally arrives -> MUST be fenced out, cannot mark acked or re-enable!
    resolvePush({
      consent_revision: 1,
      accepted: [{ client_envelope_id: "env-1", object_id: "m1", server_cursor: 1, object_revision: 2 }],
      conflicts: [],
      next_cursor: 1
    })
    const outcome = await flushPromise
    expect(outcome.fencedOut).toBe(true)
    expect(store.outbox.get("env-1")?.status).toBe("discarded_detached")
    expect(store.consent.get("u1")?.syncEnabled).toBe(false)
    expect(reqSpy).toHaveBeenCalled()
  })

  it("records CAS conflicts on push, resolves via duplicate_rename, and stages attachment manifests (F06/F07)", async () => {
    const client = new ChatSyncV2Client({ scopeKey: "u1", deviceId: "dev-web" })
    await client.enqueueMutation({
      datasetId: "ds-1",
      domain: "chat.message",
      objectId: "m1",
      operation: "edit",
      baseRevision: 1,
      payload: { content: "Local branch edit" },
      clientEnvelopeId: "env-c1"
    })

    vi.spyOn(tldwClient, "request")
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
    expect(store.conflicts.get("conf-1")?.status).toBe("unresolved")

    const res = await client.resolveConflict("conf-1", "duplicate_rename")
    expect(res.createdDuplicateId).toBe("m1-dup")
    expect(store.conflicts.get("conf-1")?.status).toBe("resolved")

    const stagedManifest = await client.stageAttachmentManifest({
      datasetId: "ds-1",
      manifestId: "man-1",
      conversationId: "conv-1",
      requiredBlobs: [
        { blob_hash: "sha256:abc", size_bytes: 64, mime_type: "image/png", role: "message_image" }
      ]
    })
    expect(stagedManifest.state).toBe("staging")

    const readyManifest = await client.markManifestBlobStaged(
      "ds-1",
      "man-1",
      "sha256:abc"
    )
    expect(readyManifest?.state).toBe("ready")
  })
})
