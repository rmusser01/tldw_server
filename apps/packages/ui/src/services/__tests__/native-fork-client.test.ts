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

  it("computes SHA-256 request digest even when crypto.subtle is unavailable (HTTP LAN origin) and passes abortSignal", async () => {
    const originalSubtle = Object.getOwnPropertyDescriptor(crypto, "subtle")
    Object.defineProperty(crypto, "subtle", {
      value: undefined,
      configurable: true
    })
    try {
      const signed = await buildSignedNativeForkRequest(sampleCapture, {
        childTitle: "LAN Branch",
        operationId: "22222222-2222-4222-8222-222222222222"
      })
      expect(signed.request_digest).toMatch(/^[0-9a-f]{64}$/)
    } finally {
      if (originalSubtle) {
        Object.defineProperty(crypto, "subtle", originalSubtle)
      }
    }

    const controller = new AbortController()
    const reqMock = vi.spyOn(tldwClient, "request").mockResolvedValueOnce({
      protocol: "native_atomic_v1"
    } as never)
    await fetchNativeForkCapabilities(controller.signal)
    expect(reqMock).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/chat/native-forks/capabilities",
        abortSignal: controller.signal
      })
    )
  })

  it("wires rich server chat forks through captureAtomicNativeFork -> executeAtomicNativeFork -> resolveAtomicNativeFork without throwing native_fork_context_unsupported", async () => {
    const { createSelectedForkAction } = await import(
      "@/hooks/chat/chat-action-utils"
    )
    const { createBranchMessage } = await import(
      "@/hooks/handlers/messageHandlers"
    )
    const forkOps = await import("@/db/dexie/fork-operations")
    vi.spyOn(forkOps, "prepareForkOperation").mockImplementation(
      async (request, context) =>
        ({
          owner_key: request.owner_key,
          operation_id: request.operation_id,
          conversation_id: request.input.selection.conversation_id,
          context,
          source_key: "src",
          active_intent: "intent-1",
          request,
          state: "prepared"
        }) as never
    )
    vi.spyOn(forkOps, "claimForkOperation").mockImplementation(
      async (operation) => ({ operation, token: "claim-1" }) as never
    )
    vi.spyOn(forkOps, "recordForkCandidate").mockResolvedValue(undefined as never)
    vi.spyOn(forkOps, "finishForkOperation").mockResolvedValue(undefined as never)

    const reqMock = vi.spyOn(tldwClient, "request")
    // 1. captureAtomicNativeFork
    reqMock.mockResolvedValueOnce(sampleCapture)
    // 2. executeAtomicNativeFork throws a transient 503 error -> triggers resolveAtomicNativeFork recovery!
    reqMock.mockRejectedValueOnce(
      Object.assign(new Error("Service unavailable"), { status: 503 })
    )
    // 3. resolveAtomicNativeFork returns committed child
    reqMock.mockResolvedValueOnce({
      state: "committed",
      child_conversation_id: "rich-child-42",
      receipt: {
        operation_id: "op-1",
        owner_key: "owner-abc",
        protocol: "native_atomic_v1",
        projection_version: "native-fork-v1",
        operation_kind: "native_fork_v1",
        state: "committed",
        child_id: "rich-child-42",
        message_map: { m1: "cm1", m2: "cm2" }
      }
    })

    const richOrigin = {
      status: "ready" as const,
      owner: {
        kind: "native" as const,
        conversation_id: "conv-1",
        owner_key: "owner-abc",
        request_scope: {} as never,
        scope: { type: "global" as const },
        validate_lease: () => true
      },
      view: {
        view_session_id: "v1",
        owner_key: "owner-abc",
        conversation_id: "conv-1",
        interpretation: { kind: "parent_graph_v1" as const },
        cursor: { kind: "after_message" as const, message_id: "m2" },
        selection_revision: 1
      },
      capture: {
        status: "captured" as const,
        snapshot: {
          native_fork_context: {
            policy: "plain_v1" as const,
            storage_context_digest: "d",
            supported: false // Rich server chat (character / docs / assets)!
          },
          fences: { conversation: "f1", history: "f2", settings: "f3" }
        }
      }
    }

    const controller = {
      getCurrent: () => richOrigin,
      fence: () => () => true,
      refreshForkOperations: vi.fn()
    } as never

    const notification = {
      error: vi.fn(),
      info: vi.fn(),
      warning: vi.fn(),
      success: vi.fn()
    } as never

    const handler = createBranchMessage({
      historyId: null,
      serverChatId: "conv-1",
      chatTitle: "Rich Character Chat",
      historySelection: controller,
      captureViewFence: () => () => true,
      setHistory: vi.fn(),
      setMessages: vi.fn(),
      setHistoryId: vi.fn(),
      notification
    })

    const forkAction = createSelectedForkAction(
      controller,
      handler,
      null,
      notification,
      {
        nativeForkCapabilities: {
          protocol: "native_atomic_v1",
          projection_version: "native-fork-v1",
          owner_key: "owner-abc",
          rich_assets: true,
          character_snapshot: true,
          fork_of_fork: true,
          temporary_fork_promotion: true,
          supported_fidelities: ["strict", "allow_unavailable"]
        }
      }
    )

    const result = await forkAction("m2")
    expect(result.state).toBe("committed")
    if (result.state !== "committed") throw new Error("Expected committed fork")
    expect(result.child_id).toBe("rich-child-42")
    expect(result.message_map).toEqual({ m1: "cm1", m2: "cm2" })
    expect(reqMock).toHaveBeenCalledWith(
      expect.objectContaining({
        path: expect.stringContaining("/api/v1/chat/native-forks/capture")
      })
    )
    expect(reqMock).toHaveBeenCalledWith(
      expect.objectContaining({
        path: "/api/v1/chat/native-forks"
      })
    )
    expect(reqMock).toHaveBeenCalledWith(
      expect.objectContaining({
        path: expect.stringMatching(/\/api\/v1\/chat\/native-forks\/.+\/resolve$/)
      })
    )
  })
})
