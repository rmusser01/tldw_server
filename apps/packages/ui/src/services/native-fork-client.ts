import { sha256 } from "@noble/hashes/sha2.js"
import { bytesToHex, utf8ToBytes } from "@noble/hashes/utils.js"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { ChatScope } from "@/types/chat-scope"
import type { HistoryViewSelectionV1 } from "@/types/history-selection"

export type NativeForkScopeV1 =
  | { kind: "global" }
  | { kind: "workspace"; workspace_id: string }

export const toNativeForkScope = (scope?: ChatScope | null): NativeForkScopeV1 =>
  scope?.type === "workspace"
    ? { kind: "workspace", workspace_id: scope.workspaceId }
    : { kind: "global" }

export type NativeAssetManifestEntryV1 = {
  reference_id: string
  reference_revision: string
  asset_id: string
  revision: string
  representation:
    | "embedded_image_v1"
    | "document_original_v1"
    | "document_text_v1"
    | "generated_image_revision_v1"
    | "unavailable_v1"
  role:
    | "message_image"
    | "document_context"
    | "generated_image"
    | "reference_image"
  context_enabled: boolean
  hash: string | null
  fidelity_disposition: "retained" | "unavailable"
}

export type NativeForkCapabilitiesV1 = {
  protocol: "native_atomic_v1"
  projection_version: "native-fork-v1"
  owner_key: string
  rich_assets: boolean
  character_snapshot: boolean
  fork_of_fork: boolean
  temporary_fork_promotion: boolean
  /** False while Sync refuses saved alternatives. Older servers omit it. */
  character_alternatives?: boolean
  supported_fidelities: Array<"strict" | "allow_unavailable">
}

export type NativeForkCaptureV1 = {
  protocol: "native_atomic_v1"
  projection_version: "native-fork-v1"
  owner_key: string
  scope: NativeForkScopeV1
  source_conversation_id: string
  input: {
    kind: "normal"
    selection: {
      owner_key: string
      conversation_id: string
      purpose: "fork"
      interpretation: { kind: string; projection_id?: string | null }
      cursor: { kind: string; message_id?: string | null }
      selection_revision: string
      messages: Array<{ id: string; revision: string }>
      selection_digest: string
      [key: string]: unknown
    }
  }
  retained_context_digest: string
  asset_manifest: NativeAssetManifestEntryV1[]
  fidelity: "strict" | "allow_unavailable"
  required_effects: string[]
  reasons: string[]
}

export type NativeForkRequestV1 = Omit<
  NativeForkCaptureV1,
  "required_effects" | "reasons"
> & {
  operation_id: string
  child_title: string
  request_digest: string
}

export type NativeForkOperationResultV1 = {
  state: "committed" | "preparing" | "pending" | "gone" | "not_recorded"
  child_conversation_id: string | null
  receipt?: {
    operation_id: string
    owner_key: string
    protocol: "native_atomic_v1"
    projection_version: "native-fork-v1"
    operation_kind: "native_fork_v1"
    state: "committed"
    child_id: string
    message_map: Record<string, string>
  }
}

export const buildNativeForkRequestTuple = (
  request: Omit<NativeForkRequestV1, "request_digest">
): unknown[] => {
  const selection = request.input.selection
  return [
    "tldw-native-fork",
    1,
    request.operation_id,
    request.owner_key,
    [
      request.scope.kind,
      request.scope.kind === "workspace" ? request.scope.workspace_id : null
    ],
    request.source_conversation_id,
    request.projection_version,
    [
      selection.interpretation.kind,
      selection.interpretation.projection_id ?? null
    ],
    [selection.cursor.kind, selection.cursor.message_id ?? null],
    selection.messages.map((member) => [member.id, member.revision]),
    request.retained_context_digest,
    request.asset_manifest.map((asset) => [
      asset.reference_id,
      asset.reference_revision,
      asset.asset_id,
      asset.revision,
      asset.representation,
      asset.role,
      asset.context_enabled,
      asset.hash,
      asset.fidelity_disposition
    ]),
    request.fidelity,
    request.child_title
  ]
}

export const computeNativeForkRequestDigest = async (
  request: Omit<NativeForkRequestV1, "request_digest">
): Promise<string> => {
  const serialized = JSON.stringify(buildNativeForkRequestTuple(request))
  return bytesToHex(sha256(utf8ToBytes(serialized)))
}

const generateUuidV4 = (): string => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID().toLowerCase()
  }
  const bytes = new Uint8Array(16)
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    crypto.getRandomValues(bytes)
  } else {
    for (let i = 0; i < 16; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256)
    }
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`
}

export const fetchNativeForkCapabilities = async (
  signal?: AbortSignal
): Promise<NativeForkCapabilitiesV1 | null> => {
  try {
    const res = await tldwClient.request<NativeForkCapabilitiesV1>({
      path: "/api/v1/chat/native-forks/capabilities",
      method: "GET",
      abortSignal: signal
    })
    if (res?.protocol === "native_atomic_v1") return res
    return null
  } catch {
    return null
  }
}

export const captureAtomicNativeFork = async (
  view: HistoryViewSelectionV1 & { conversation_id: string },
  options?: {
    fidelity?: "strict" | "allow_unavailable"
    scope?: NativeForkScopeV1
    signal?: AbortSignal
  }
): Promise<NativeForkCaptureV1> => {
  const scope = options?.scope ?? { kind: "global" }
  const params = new URLSearchParams({ scope_type: scope.kind })
  if (scope.kind === "workspace") {
    params.set("workspace_id", scope.workspace_id)
  }
  return tldwClient.request<NativeForkCaptureV1>({
    path: `/api/v1/chat/native-forks/capture?${params.toString()}`,
    method: "POST",
    body: {
      view,
      fidelity: options?.fidelity ?? "strict"
    },
    abortSignal: options?.signal
  })
}

export const buildSignedNativeForkRequest = async (
  capture: NativeForkCaptureV1,
  options: { childTitle: string; operationId?: string }
): Promise<NativeForkRequestV1> => {
  const { required_effects: _e, reasons: _r, ...skeleton } = capture
  const unsigned: Omit<NativeForkRequestV1, "request_digest"> = {
    ...skeleton,
    operation_id: (options.operationId ?? generateUuidV4()).toLowerCase(),
    child_title: options.childTitle.trim().slice(0, 200) || "Forked conversation"
  }
  const request_digest = await computeNativeForkRequestDigest(unsigned)
  return { ...unsigned, request_digest }
}

export const executeAtomicNativeFork = async (
  request: NativeForkRequestV1,
  options?: { temporary?: boolean; signal?: AbortSignal }
): Promise<NativeForkOperationResultV1> => {
  try {
    return await tldwClient.request<NativeForkOperationResultV1>({
      path: "/api/v1/chat/native-forks",
      method: "POST",
      body: {
        request,
        temporary: Boolean(options?.temporary)
      },
      abortSignal: options?.signal
    })
  } catch (error) {
    // Burned receipt (HTTP 410 Gone) returns canonical gone state instead of creating duplicates.
    const status =
      typeof (error as { status?: number })?.status === "number"
        ? (error as { status: number }).status
        : undefined
    if (status === 410) {
      return { state: "gone", child_conversation_id: null }
    }
    throw error
  }
}

export const resolveAtomicNativeFork = async (
  request: Pick<
    NativeForkRequestV1,
    "operation_id" | "owner_key" | "scope" | "request_digest"
  >,
  signal?: AbortSignal
): Promise<NativeForkOperationResultV1> => {
  return tldwClient.request<NativeForkOperationResultV1>({
    path: `/api/v1/chat/native-forks/${encodeURIComponent(request.operation_id)}/resolve`,
    method: "POST",
    body: {
      protocol: "native_atomic_v1",
      projection_version: "native-fork-v1",
      owner_key: request.owner_key,
      scope: request.scope,
      request_digest: request.request_digest
    },
    abortSignal: signal
  })
}

export const updateNativeForkAssetContext = async (
  conversationId: string,
  referenceId: string,
  contextEnabled: boolean,
  options?: { scope?: NativeForkScopeV1; signal?: AbortSignal }
): Promise<{
  conversation_id: string
  reference_id: string
  context_enabled: boolean
}> => {
  const scope = options?.scope ?? { kind: "global" }
  return tldwClient.request({
    path: `/api/v1/chat/native-forks/${encodeURIComponent(conversationId)}/assets/${encodeURIComponent(referenceId)}`,
    method: "PATCH",
    body: {
      context_enabled: contextEnabled,
      scope_type: scope.kind,
      ...(scope.kind === "workspace"
        ? { workspace_id: scope.workspace_id }
        : {})
    },
    abortSignal: options?.signal
  })
}

export const promoteTemporaryForkToRoot = async (
  conversationId: string,
  options?: { title?: string; scope?: NativeForkScopeV1; signal?: AbortSignal }
): Promise<{
  conversation_id: string
  root_id: string
  title: string
  temporary: boolean
  promoted_to_independent_root: boolean
}> => {
  const scope = options?.scope ?? { kind: "global" }
  return tldwClient.request({
    path: `/api/v1/chat/native-forks/${encodeURIComponent(conversationId)}/promote-root`,
    method: "POST",
    body: {
      ...(options?.title ? { title: options.title } : {}),
      scope_type: scope.kind,
      ...(scope.kind === "workspace"
        ? { workspace_id: scope.workspace_id }
        : {})
    },
    abortSignal: options?.signal
  })
}
