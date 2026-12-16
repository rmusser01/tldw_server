import { sha256 } from "@noble/hashes/sha2.js"
import { bytesToHex, utf8ToBytes } from "@noble/hashes/utils.js"
import type { HistorySelectionReference } from "@/hooks/chat/useHistorySelection"
import type {
  CompareHistorySelectionV1, HistoryEditTargetV1, HistoryCursorV1, HistoryNodeV1, HistoryResolutionV1,
  HistorySelectedContentV1, HistorySelectionSnapshotV1, HistorySelectionV1, HistoryViewSelectionV1
} from "@/types/history-selection"

export class HistorySelectionError extends Error {
  constructor(readonly code: string) {
    super(code)
    this.name = "HistorySelectionError"
  }
}

/** Only a scoped address crosses the extension full-page URL. */
export type HistorySelectionHandoff = HistorySelectionReference & {
  owner_kind: "local" | "native"
}

export const parseHistorySelectionHandoff = (
  search: string
): HistorySelectionHandoff | null => {
  const value = new URLSearchParams(search.replace(/^.*\?/, "")).get(
    "historySelection"
  )
  if (!value) return null
  let parsed: unknown
  try {
    parsed = JSON.parse(value)
  } catch {
    throw new Error("invalid_history_reference")
  }
  const keys = [
    "profile_id",
    "client_session_id",
    "owner_key",
    "conversation_id",
    "owner_kind"
  ]
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed))
    throw new Error("invalid_history_reference")
  const fields = parsed as Record<string, unknown>
  if (
    Object.keys(fields).some(
      (key) => !keys.includes(key) && key !== "pending_confirmation_reference"
    ) ||
    keys.some((key) => typeof fields[key] !== "string" || !fields[key]) ||
    (fields.owner_kind !== "local" && fields.owner_kind !== "native")
  )
    throw new Error("invalid_history_reference")
  const pointer = (parsed as HistorySelectionReference)
    .pending_confirmation_reference
  if (
    pointer !== undefined &&
    (!pointer ||
      typeof pointer !== "object" ||
      Array.isArray(pointer) ||
      Object.keys(pointer).length !== 3 ||
      ["client_session_id", "view_session_id", "projection_id"].some(
        (key) => typeof pointer[key] !== "string" || !pointer[key]
      ))
  )
    throw new Error("invalid_history_reference")
  return parsed as HistorySelectionHandoff
}

/** Owner keys minted by this client's local H1 authority (db/dexie/history-selection.ts). */
export const LOCAL_HISTORY_OWNER_KEY_PREFIX = "local-history-v1:"
/** Any other owner key belongs to a server (native) conversation, whose node ids are its message ids. */
export const isLocalHistoryOwnerKey = (ownerKey: string): boolean =>
  ownerKey.startsWith(LOCAL_HISTORY_OWNER_KEY_PREFIX)

const indexNodes = (nodes: readonly HistoryNodeV1[], validateGraph = false): Map<string, HistoryNodeV1> => {
  const byId = new Map<string, HistoryNodeV1>()
  let conversationId: string | undefined
  for (const node of nodes) {
    if (!node.id || byId.has(node.id)) throw new HistorySelectionError("duplicate_message_id")
    if (node.conversation_id) {
      if (conversationId && conversationId !== node.conversation_id) throw new HistorySelectionError("cross_conversation_parent")
      conversationId = node.conversation_id
    }
    byId.set(node.id, node)
  }
  if (validateGraph) {
    const resolved = new Set<string>()
    for (const node of nodes) {
      const walking = new Set<string>()
      let current: HistoryNodeV1 | undefined = node
      while (current && !resolved.has(current.id)) {
        if (walking.has(current.id)) throw new HistorySelectionError("cyclic_ancestry")
        walking.add(current.id)
        if (current.parent_id === null) break
        const parent: HistoryNodeV1 | undefined = byId.get(current.parent_id)
        if (!parent) throw new HistorySelectionError("missing_parent")
        if (current.conversation_id && parent.conversation_id !== current.conversation_id) {
          throw new HistorySelectionError("cross_conversation_parent")
        }
        current = parent
      }
      for (const id of walking) resolved.add(id)
    }
  }
  return byId
}

/**
 * The conversation's latest leaf: the last node, in owner order, that no other
 * node replies to. A view opened without a bookmark starts here.
 */
export const latestHistoryTipId = (
  nodes: readonly Pick<HistoryNodeV1, "id" | "parent_id">[]
): string | null => {
  const parents = new Set(nodes.map((node) => node.parent_id))
  for (let index = nodes.length - 1; index >= 0; index--) {
    if (!parents.has(nodes[index].id)) return nodes[index].id
  }
  return null
}

/**
 * Resolve the latest leaf descendant of `nodeId` in owner order (descending
 * through the subtree so switching sibling branches loads the full branch
 * continuation instead of truncating descendants). Returns `nodeId` when it
 * already has no children.
 */
export const latestDescendantLeafId = (
  nodes: readonly Pick<HistoryNodeV1, "id" | "parent_id">[],
  nodeId: string
): string => {
  const childrenByParent = new Map<string, string[]>()
  for (const node of nodes) {
    if (!node.parent_id) continue
    const list = childrenByParent.get(node.parent_id)
    if (list) list.push(node.id)
    else childrenByParent.set(node.parent_id, [node.id])
  }
  const visited = new Set<string>([nodeId])
  const stack: string[] = [nodeId]
  const reachable = new Set<string>([nodeId])
  while (stack.length > 0) {
    const current = stack.pop()!
    const children = childrenByParent.get(current) || []
    for (const childId of children) {
      if (visited.has(childId)) continue
      visited.add(childId)
      reachable.add(childId)
      stack.push(childId)
    }
  }
  for (let index = nodes.length - 1; index >= 0; index--) {
    const candidate = nodes[index]
    if (!reachable.has(candidate.id)) continue
    if ((childrenByParent.get(candidate.id)?.length ?? 0) === 0) {
      return candidate.id
    }
  }
  return nodeId
}

/**
 * Determine whether the active history cursor is viewing a branch or rewind
 * point earlier than the conversation's latest settled tip.
 */
export const isViewingNonLatestHistoryTip = (
  nodes: readonly Pick<HistoryNodeV1, "id" | "parent_id">[],
  cursor: HistoryCursorV1 | null | undefined
): { isNonLatest: boolean; latestTipId: string | null } => {
  const latestTipId = latestHistoryTipId(nodes)
  if (!latestTipId || !cursor) {
    return { isNonLatest: false, latestTipId }
  }
  if (cursor.kind === "after_message" && cursor.message_id === latestTipId) {
    return { isNonLatest: false, latestTipId }
  }
  return { isNonLatest: true, latestTipId }
}

/** Resolve only explicit parent IDs. Source order, content and timestamps have no authority. */
export const resolveParentPath = (
  nodes: readonly HistoryNodeV1[], cursor: HistoryCursorV1
): readonly HistoryNodeV1[] => {
  const byId = indexNodes(nodes, true)
  if (cursor.kind === "empty") return []
  const selected = byId.get(cursor.message_id)
  if (!selected) throw new HistorySelectionError("missing_cursor")
  const path: HistoryNodeV1[] = []
  const visited = new Set<string>()
  let current: HistoryNodeV1 | undefined = selected
  while (current) {
    if (visited.has(current.id)) throw new HistorySelectionError("cyclic_ancestry")
    visited.add(current.id)
    path.push(current)
    if (current.parent_id === null) break
    const parent: HistoryNodeV1 | undefined = byId.get(current.parent_id)
    if (!parent) throw new HistorySelectionError("missing_parent")
    if (current.conversation_id && parent.conversation_id !== current.conversation_id) {
      throw new HistorySelectionError("cross_conversation_parent")
    }
    current = parent
  }
  path.reverse()
  return cursor.kind === "before_message" ? path.slice(0, -1) : path
}

/** A reviewed legacy order is immutable; original rows and parent edges remain intact. */
export const resolveLegacyProjection = (
  nodes: readonly HistoryNodeV1[], orderedPathIds: readonly string[], cursor: HistoryCursorV1, projectionId?: string
): readonly HistoryNodeV1[] => {
  const byId = indexNodes(nodes)
  const seen = new Set<string>()
  const path = orderedPathIds.map(id => {
    if (seen.has(id)) throw new HistorySelectionError("duplicate_projection_member")
    seen.add(id)
    const row = byId.get(id)
    if (!row) throw new HistorySelectionError("missing_projection_member")
    return row
  })
  if (cursor.kind === "empty") return []
  const at = orderedPathIds.indexOf(cursor.message_id)
  if (at >= 0) return path.slice(0, at + (cursor.kind === "after_message" ? 1 : 0))
  if (!byId.has(cursor.message_id) || !projectionId) throw new HistorySelectionError("missing_cursor")
  const descendants: HistoryNodeV1[] = []
  const visited = new Set<string>()
  let currentId: string | null = cursor.message_id
  while (currentId !== null && !seen.has(currentId)) {
    if (visited.has(currentId)) throw new HistorySelectionError("cyclic_ancestry")
    visited.add(currentId)
    const row = byId.get(currentId)
    if (!row) throw new HistorySelectionError("missing_parent")
    if (row.legacy_projection_id !== projectionId) throw new HistorySelectionError("interpretation_mismatch")
    descendants.push(row)
    currentId = row.parent_id
  }
  const base = currentId === null ? [] : path.slice(0, orderedPathIds.indexOf(currentId) + 1)
  const resolved = [...base, ...descendants.reverse()]
  return cursor.kind === "after_message" ? resolved : resolved.slice(0, -1)
}

/** Bind a separately loaded content payload to the exact captured path. */
const freezeHistoryMetadata = <T>(value: T): T => {
  if (value && typeof value === "object") {
    Object.values(value).forEach(freezeHistoryMetadata)
    Object.freeze(value)
  }
  return value
}

export const bindSelectedHistoryContent = (
  rows: readonly HistoryNodeV1[], content: readonly HistorySelectedContentV1[]
): readonly HistorySelectedContentV1[] => {
  if (rows.length !== content.length || new Set(rows.map(row => row.id)).size !== rows.length ||
      rows.some((row, index) => row.id !== content[index]?.id || row.revision !== content[index]?.revision)) {
    throw new HistorySelectionError("selected_content_mismatch")
  }
  return Object.freeze(content.map(item => Object.freeze({
    id: item.id,
    revision: item.revision,
    message: item.message,
    images: Object.freeze([...item.images]),
    ...(item.tool_calls !== undefined ? { tool_calls: freezeHistoryMetadata(structuredClone(item.tool_calls)) } : {}),
    ...(item.extra_metadata !== undefined ? { extra_metadata: freezeHistoryMetadata(structuredClone(item.extra_metadata)) } : {})
  })))
}

/** The nine-member tuple is the only normal-selection digest input. */
export const canonicalSelectionTuple = (selection: HistorySelectionV1): readonly unknown[] => [
  1,
  selection.owner_key,
  selection.conversation_id,
  [selection.interpretation.kind, selection.interpretation.kind === "legacy_linear_v1" ? selection.interpretation.projection_id : null],
  [selection.cursor.kind, selection.cursor.kind === "empty" ? null : selection.cursor.message_id],
  selection.purpose,
  selection.messages.map(({ id, revision }) => [id, revision]),
  selection.storage_context_digest,
  selection.request_context_digest
]

export const canonicalSelectionJson = (selection: HistorySelectionV1): string => JSON.stringify(canonicalSelectionTuple(selection))
export const selectionDigest = (selection: HistorySelectionV1): string => bytesToHex(sha256(utf8ToBytes(canonicalSelectionJson(selection))))

/** Comparison uses semantic source order, independent of stored cross-model parent edges. */
export const resolveComparisonProjection = (
  nodes: readonly HistoryNodeV1[], modelId: string, boundaryId: string
): readonly HistoryNodeV1[] => {
  indexNodes(nodes)
  const boundary = nodes.find(node => node.id === boundaryId)
  if (!boundary || !boundary.comparison || (!boundary.comparison.common && boundary.comparison.model_id !== modelId)) {
    throw new HistorySelectionError("invalid_comparison_boundary")
  }
  const end = nodes.indexOf(boundary)
  return nodes.slice(0, end + 1).filter(node => node.comparison?.common || node.comparison?.model_id === modelId)
}

export const canonicalComparisonTuple = (selection: CompareHistorySelectionV1): readonly unknown[] => [
  1, "comparison", selection.owner_key, selection.conversation_id, selection.model_id, selection.cluster_id,
  [selection.cursor.kind, selection.cursor.kind === "empty" ? null : selection.cursor.message_id],
  selection.messages.map(({ id, revision }) => [id, revision]),
  selection.storage_context_digest, selection.request_context_digest
]
export const canonicalComparisonJson = (selection: CompareHistorySelectionV1): string => JSON.stringify(canonicalComparisonTuple(selection))
export const comparisonDigest = (selection: CompareHistorySelectionV1): string => bytesToHex(sha256(utf8ToBytes(canonicalComparisonJson(selection))))

export const resolveHistorySelection = (
  snapshot: HistorySelectionSnapshotV1, view: HistoryViewSelectionV1, purpose: "send" | "fork", requestContextDigest: string
): HistoryResolutionV1 => {
  if (snapshot.version !== 1) return { status: "unsupported_history_capability", code: "unsupported_version" }
  if (snapshot.owner_key !== view.owner_key || snapshot.conversation_id !== view.conversation_id) {
    return { status: "invalid_history", code: "owner_conversation_mismatch" }
  }
  const status = snapshot.interpretation_status
  if (status.kind === "legacy_review_required") return { status: "legacy_review_required", code: "legacy_review_required" }
  if (status.kind !== view.interpretation.kind ||
      (status.kind === "legacy_linear_v1" && view.interpretation.kind === "legacy_linear_v1" && status.projection_id !== view.interpretation.projection_id)) {
    return { status: "stale_selection", code: "interpretation_mismatch" }
  }
  try {
    if (snapshot.nodes.some(node => node.conversation_id && node.conversation_id !== snapshot.conversation_id)) {
      throw new HistorySelectionError("cross_conversation_parent")
    }
    const rows = status.kind === "parent_graph_v1"
      ? resolveParentPath(snapshot.nodes, view.cursor)
      : resolveLegacyProjection(snapshot.nodes, status.ordered_path_ids, view.cursor, status.projection_id)
    if (rows.some(row => !row.settled)) throw new HistorySelectionError("unsettled_message")
    const selection: HistorySelectionV1 = {
      version: 1, owner_key: snapshot.owner_key, conversation_id: snapshot.conversation_id,
      interpretation: view.interpretation, cursor: view.cursor, selection_revision: view.selection_revision,
      purpose, messages: rows.map(({ id, revision }) => ({ id, revision })), fences: snapshot.fences,
      storage_context_digest: snapshot.storage_context_digest, request_context_digest: requestContextDigest, selection_digest: ""
    }
    return { status: "ready", rows, selection: { ...selection, selection_digest: selectionDigest(selection) } }
  } catch (error) {
    if (!(error instanceof HistorySelectionError)) throw error
    return { status: error.code === "missing_cursor" ? "stale_selection" : "invalid_history", code: error.code }
  }
}

/**
 * Transports wrap the server's response (TldwChat throws "Stream completion
 * failed" with the HTTP error as its `cause`), so a refusal is read through
 * wrappers. The walk stops at the first error with an HTTP status: that is the
 * response this request got, and anything below it is not evidence about it.
 */
const someErrorInCauseChain = (
  error: unknown,
  matches: (value: unknown) => boolean
): boolean => {
  let current = error
  for (let depth = 0; depth < 8 && current && typeof current === "object"; depth++) {
    if (matches(current)) return true
    if (typeof (current as { status?: unknown }).status === "number") return false
    current = (current as { cause?: unknown }).cause
  }
  return false
}

const isBranchRejectionResponse = (
  error: unknown,
  selection: { conversation_id: string; messages: readonly { id: string }[] }
): boolean => {
  const response = error as {
    status?: unknown
    details?: { detail?: unknown }
  } | null
  const value = response?.details?.detail
  if (
    response?.status !== 409 ||
    !value ||
    typeof value !== "object" ||
    Array.isArray(value)
  )
    return false
  const detail = value as Record<string, unknown>
  return (
    detail.status === "stale_selection" &&
    detail.code === "history_branch_changed" &&
    detail.conversation_id === selection.conversation_id &&
    detail.parent_message_id === (selection.messages.at(-1)?.id ?? null) &&
    Array.isArray(detail.leaf_ids) &&
    detail.leaf_ids.length > 0 &&
    detail.leaf_ids.every((id) => typeof id === "string" && id.length > 0) &&
    new Set(detail.leaf_ids).size === detail.leaf_ids.length &&
    typeof detail.history_version === "number" &&
    Number.isSafeInteger(detail.history_version) &&
    detail.history_version >= 0
  )
}

const isEditRejectionResponse = (
  error: unknown,
  selection: Pick<
    HistorySelectionV1,
    "conversation_id" | "cursor" | "selection_digest"
  >,
  target: HistoryEditTargetV1
): boolean => {
  const response = error as {
    status?: unknown
    details?: { detail?: unknown }
    detail?: unknown
  } | null
  if (
    response?.status !== 409 ||
    target.version !== 1 ||
    !target.message_id ||
    !target.message_revision ||
    !selection.conversation_id ||
    !selection.selection_digest ||
    selection.cursor.kind !== "before_message" ||
    selection.cursor.message_id !== target.message_id
  )
    return false
  const nested = response.details?.detail
  const direct = response.detail
  const matches = (value: unknown) => {
    if (!value || typeof value !== "object" || Array.isArray(value))
      return false
    const detail = value as Record<string, unknown>
    return (
      detail.status === "stale_selection" &&
      detail.code === "history_edit_target_changed" &&
      detail.conversation_id === selection.conversation_id &&
      detail.message_id === target.message_id &&
      detail.message_revision === target.message_revision &&
      detail.selection_digest === selection.selection_digest
    )
  }
  return (
    (nested !== undefined || direct !== undefined) &&
    (nested === undefined || matches(nested)) &&
    (direct === undefined || matches(direct))
  )
}

/** Only this exact scoped leaf-check response proves that input was not admitted. */
export const isDefinitiveNativeBranchRejection = (
  error: unknown,
  selection: { conversation_id: string; messages: readonly { id: string }[] }
): boolean =>
  someErrorInCauseChain(error, (value) => isBranchRejectionResponse(value, selection))

/** Only the original excluded-target refusal proves a protected Edit was not admitted. */
export const isDefinitiveNativeEditRejection = (
  error: unknown,
  selection: Pick<
    HistorySelectionV1,
    "conversation_id" | "cursor" | "selection_digest"
  >,
  target: HistoryEditTargetV1
): boolean =>
  someErrorInCauseChain(error, (value) => isEditRejectionResponse(value, selection, target))
