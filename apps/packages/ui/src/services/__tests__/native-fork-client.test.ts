import { beforeEach, describe, expect, it, vi } from "vitest"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import {
  buildSignedNativeForkRequest,
  captureAtomicNativeFork,
  computeNativeForkRequestDigest,
  executeAtomicNativeFork,
  fetchNativeForkCapabilities,
  promoteTemporaryForkToRoot,
  resolveAtomicNativeFork,
  type NativeForkCaptureV1
} from "../native-fork-client"

describe("ADR-050 H2 native-fork-client (B01-B03)", () => {
  beforeEach(() => {
    vi.restoreAllMocks()
  })

  const sampleCapture: NativeForkCaptureV1 = {
    protocol: "native_atomic_v1",
    projection_version: "native-fork-v1",
    owner_key: "owner-abc",
    scope: { kind: "global" },
    source_conversation_id: "conv-1",
    input: {
      kind: "normal",
      selection: {
        owner_key: "owner-abc",
        conversation_id: "conv-1",
        purpose: "fork",
        interpretation: { kind: "parent_graph_v1" },
        cursor: { kind: "message", message_id: "m2" },
        selection_revision: "1",
        messages: [
          { id: "m1", revision: "r1" },
          { id: "m2", revision: "r2" }
        ],
        selection_digest: "b".repeat(64)
      }
    },
    retained_context_digest: "c".repeat(64),
    asset_manifest: [],
    fidelity: "strict",
    required_effects: [],
    reasons: []
  }

  it("computes deterministic 64-hex SHA-256 request digest matching backend tuple", async () => {
    const req = await buildSignedNativeForkRequest(sampleCapture, {
      childTitle: "Branch A",
      operationId: "11111111-1111-4111-8111-111111111111"
    })
    expect(req.request_digest).toMatch(/^[0-9a-f]{64}$/)
    const { request_digest: _ignoredDigest, ...unsignedReq } = req
    const recomputed = await computeNativeForkRequestDigest(unsignedReq)
    expect(recomputed).toBe(req.request_digest)
  })

  it("handles capabilities, capture, atomic execute, burned 410 receipt, resolve, and temporary promotion", async () => {
    const reqMock = vi.spyOn(tldwClient, "request")
    reqMock.mockResolvedValueOnce({
      protocol: "native_atomic_v1",
      projection_version: "native-fork-v1",
      owner_key: "owner-abc",
      rich_assets: true,
      character_snapshot: true,
      fork_of_fork: true,
      temporary_fork_promotion: true,
      supported_fidelities: ["strict", "allow_unavailable"]
    })
    const caps = await fetchNativeForkCapabilities()
    expect(caps?.protocol).toBe("native_atomic_v1")

    reqMock.mockResolvedValueOnce(sampleCapture)
    const captured = await captureAtomicNativeFork({
      view_session_id: "v1",
      owner_key: "owner-abc",
      conversation_id: "conv-1",
      interpretation: { kind: "parent_graph_v1" },
      cursor: { kind: "after_message", message_id: "m2" },
      selection_revision: 1
    })
    expect(captured.source_conversation_id).toBe("conv-1")

    const signed = await buildSignedNativeForkRequest(captured, {
      childTitle: "Branch A",
      operationId: "11111111-1111-4111-8111-111111111111"
    })

    // HTTP 410 Gone returns canonical burned receipt state instead of throwing/duplicating
    const goneErr = Object.assign(new Error("Gone"), { status: 410 })
    reqMock.mockRejectedValueOnce(goneErr)
    const gone = await executeAtomicNativeFork(signed)
    expect(gone).toEqual({ state: "gone", child_conversation_id: null })

    // Resolve lookup returns committed child
    reqMock.mockResolvedValueOnce({
      state: "committed",
      child_conversation_id: "child-99"
    })
    const resolved = await resolveAtomicNativeFork(signed)
    expect(resolved.child_conversation_id).toBe("child-99")

    // Temporary fork promotion
    reqMock.mockResolvedValueOnce({
      conversation_id: "child-99",
      root_id: "child-99",
      title: "Saved Root",
      temporary: false,
      promoted_to_independent_root: true
    })
    const promoted = await promoteTemporaryForkToRoot("child-99", {
      title: "Saved Root"
    })
    expect(promoted.promoted_to_independent_root).toBe(true)
  })
})
