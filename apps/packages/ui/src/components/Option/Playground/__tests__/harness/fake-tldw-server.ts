/**
 * In-memory fake of the tldw HTTP API for Playground integration tests.
 *
 * It is installed as `globalThis.fetch`, so the real tldwClient, bgRequest and
 * bgStream code paths run unchanged and every request the UI makes is recorded
 * with its method, path, query and JSON body.
 */
import { protectedEditRequestSchema } from "@/services/__tests__/history-edit-fixture"
import type { HistoryAdmissionV1 } from "@/types/history-selection"
import { resolveHistorySelection, selectionDigest } from "@/utils/history-selection"
import { isDeepStrictEqual } from "node:util"

export const FAKE_SERVER_URL = "http://tldw.test"
export const FAKE_API_KEY = "harness-api-key"
export const FAKE_PROVIDER = "custom-openai-api"
export const FAKE_MODEL = "local-uat-chat"
/** The model id the Playground stores for the one configured provider. */
export const FAKE_SELECTED_MODEL = `${FAKE_PROVIDER}:${FAKE_MODEL}`

/** A parsed JSON request body. The fake reads arbitrary client payloads defensively. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- request bodies are schemaless JSON
export type JsonBody = Record<string, any>
type HistoryCanonical = Pick<typeof import("@/db/dexie/history-selection"), "canonicalHistoryJson" | "historyDigest">

export type RecordedRequest = {
  method: string
  path: string
  query: Record<string, string>
  /** Parsed JSON body; a non-JSON text body is recorded as `{ raw }`. */
  body: JsonBody | undefined
}

export type FakeChatMessage = {
  id: string
  role: "user" | "assistant" | "system"
  content: string
  parent_message_id?: string | null
  created_at: string
  version: number
  /** Generation metadata the server records with a reply it settles (D7), e.g. `generation_status`. */
  metadata_extra?: Record<string, unknown>
  existing_selection_intent?: JsonBody
}

export type FakeChat = {
  id: string
  title: string
  created_at: string
  last_modified: string
  version: number
  state: string
  source?: string | null
  messages: FakeChatMessage[]
}

/** One configured LLM provider and its chat models, in catalog order. */
export type FakeProvider = {
  name: string
  displayName?: string
  models: string[]
  /** The server's provider health report entry (/llm/providers `health`). */
  health?: Record<string, unknown>
  /** False lists the provider in the catalog without setting it up (default true). */
  configured?: boolean
}

/** The provider catalog served by /llm/providers and /llm/models/metadata. */
export type FakeCatalog = {
  providers: FakeProvider[]
  defaultProvider: string
}

const DEFAULT_CATALOG: FakeCatalog = {
  providers: [{ name: FAKE_PROVIDER, displayName: "Custom OpenAI API", models: [FAKE_MODEL] }],
  defaultProvider: FAKE_PROVIDER
}

/** How the next chat completion answers; defaults to an immediate reply. */
export type CompletionPlan = {
  reply?: string
  /** Delay before the first streamed token (ms, uses timers so fake timers apply). */
  firstTokenDelayMs?: number
  /** Resolve the response only when this promise settles. */
  gate?: Promise<void>
  status?: number
  errorBody?: unknown
  /**
   * Stream the reply as these content deltas instead of one chunk. With
   * `pauseAfterChunks`, the stream stops after that many deltas until `resume`
   * settles (or the client aborts), which models a reply still being written.
   */
  chunks?: string[]
  pauseAfterChunks?: number
  resume?: Promise<void>
  /**
   * How the stream ends: finish normally (default), drop the connection after
   * resuming, or close the body after the deltas with no final chunk and no
   * `[DONE]` (a connection that ended mid-reply, CM-03).
   */
  end?: "finish" | "drop" | "eof"
  /** The final chunk's `finish_reason` (default "stop"); "length" models a cut-off reply. */
  finishReason?: string
}

/** A request the fake server holds until the test answers it (see `holdRequest`). */
export type RequestHold = {
  /** Settles when the held request reaches the server. */
  arrived: Promise<void>
  /** Let the held request through to its normal handler. */
  release: () => void
  /** Answer the held request with this error instead of handling it. */
  fail: (status?: number, body?: unknown) => void
}

type Deferred = { promise: Promise<void>; resolve: () => void }
export const deferred = (): Deferred => {
  let resolve!: () => void
  const promise = new Promise<void>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" }
  })

/** Wait for `gate`, rejecting with an AbortError if the client aborts first. */
const waitUnlessAborted = (gate: Promise<void>, signal?: AbortSignal | null) =>
  new Promise<void>((resolve, reject) => {
    const abort = () => reject(new DOMException("The operation was aborted.", "AbortError"))
    if (signal?.aborted) return abort()
    signal?.addEventListener("abort", abort, { once: true })
    gate.then(resolve, reject)
  })

const sleep = (ms: number, signal?: AbortSignal | null) =>
  new Promise<void>((resolve, reject) => {
    const timer = setTimeout(resolve, ms)
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer)
        reject(new DOMException("The operation was aborted.", "AbortError"))
      },
      { once: true }
    )
  })

const readBody = async (
  input: RequestInfo | URL,
  init?: RequestInit
): Promise<JsonBody | undefined> => {
  const raw =
    init?.body ?? (input instanceof Request ? await input.clone().text() : undefined)
  if (raw == null) return undefined
  if (typeof raw !== "string") return { raw: "[non-text body]" }
  try {
    const parsed: unknown = JSON.parse(raw)
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as JsonBody)
      : { raw: parsed }
  } catch {
    return { raw }
  }
}

const nowIso = () => new Date().toISOString()

/** Optional capability probes the UI tolerates as unsupported (404). */
const OPTIONAL_UNSUPPORTED = new Set([
  "/api/v1/users/me/profile",
  "/api/v1/prompts/capabilities",
  "/api/v1/ingestion-sources/capabilities",
  "/api/v1/rag/health",
  "/api/v1/audio/voices",
  "/api/v1/audio/voices/catalog"
])

/** Minimal OpenAPI document advertising the chat surface the real server exposes. */
const OPENAPI_SPEC = {
  openapi: "3.1.0",
  info: { title: "tldw harness", version: "harness" },
  paths: {
    "/api/v1/chat/completions": {
      post: {
        requestBody: {
          content: {
            "application/json": {
              schema: {
                type: "object",
                properties: {
                  model: { type: "string" },
                  messages: { type: "array" },
                  stream: { type: "boolean" },
                  save_to_db: { type: "boolean" },
                  conversation_id: { type: "string" },
                  ...protectedEditRequestSchema().properties
                }
              }
            }
          }
        }
      }
    },
    "/api/v1/chats/": { get: {}, post: {} },
    "/api/v1/chats/{chat_id}": { get: {}, put: {}, delete: {} },
    "/api/v1/chats/{chat_id}/messages": { get: {}, post: {
      requestBody: { content: { "application/json": { schema: protectedEditRequestSchema() } } }
    } },
    "/api/v1/chats/{chat_id}/settings": { get: {}, put: {} },
    "/api/v1/chat/conversations/{conversation_id}/history/selection": { post: {} },
    "/api/v1/llm/providers": { get: {} },
    "/api/v1/llm/models/metadata": { get: {} },
    "/api/v1/health": { get: {} }
  }
}

export const createFakeTldwServer = ({
  catalog = DEFAULT_CATALOG,
  nativeCompletion = false,
  existingInputInstructions = true,
  chatCommands = [],
  notes = []
}: {
  catalog?: FakeCatalog
  /**
   * What `GET /api/v1/chat/commands` lists. The real server lists none until
   * chat commands are enabled, and only the ones the user may run.
   */
  chatCommands?: Array<{ name: string; description: string }>
  /** What the notes list, search and by-id reads return (`GET /api/v1/notes/…`). */
  notes?: Array<{ id: number; title: string; content: string }>
  /**
   * Advertise `native_completion_v1` on send captures, like the real server
   * without Sync v2, so a saved chat's turns are settled by the server (D7).
   * Such a server also answers a saved question through
   * `tldw_history_server_existing_input_v1` (B02).
   */
  nativeCompletion?: boolean
  /**
   * With `nativeCompletion`, advertise that an existing-input Retry may carry
   * system-only instructions (decision 22). False models an older server.
   */
  existingInputInstructions?: boolean
} = {}) => {
  const requests: RecordedRequest[] = []
  const unhandled: RecordedRequest[] = []
  const chats = new Map<string, FakeChat>()
  const inputAdmissions = new Map<string, HistoryAdmissionV1>()
  const completionPlans: CompletionPlan[] = []
  const holds: Array<{
    method: string
    path: string | RegExp
    skip: number
    arrived: Deferred
    answered: Deferred
    failure?: Response
  }> = []
  let defaultReply = "Harness reply"
  let chatSequence = 0
  let messageSequence = 0

  const nextChatId = () => {
    chatSequence += 1
    return `server-chat-${chatSequence}`
  }
  const nextMessageId = () => {
    messageSequence += 1
    return `server-message-${messageSequence}`
  }

  const chatSummary = (chat: FakeChat) => ({
    id: chat.id,
    // The real ChatSessionResponse always carries its scope ("global" by
    // default); the server-chat loader refuses a chat whose scope is missing.
    scope_type: "global",
    workspace_id: null,
    title: chat.title,
    created_at: chat.created_at,
    last_modified: chat.last_modified,
    updated_at: chat.last_modified,
    version: chat.version,
    state: chat.state,
    source: chat.source ?? null,
    character_id: null,
    assistant_kind: null,
    assistant_id: null,
    message_count: chat.messages.length
  })

  const messageRow = (message: FakeChatMessage) => ({
    id: message.id,
    role: message.role,
    sender: message.role,
    content: message.content,
    created_at: message.created_at,
    version: message.version,
    parent_message_id: message.parent_message_id ?? null,
    ...(message.metadata_extra ? { metadata_extra: message.metadata_extra } : {})
  })

  const appendMessage = (
    chat: FakeChat,
    message: Omit<FakeChatMessage, "id" | "created_at" | "version"> & { id?: string }
  ) => {
    const row: FakeChatMessage = {
      ...message,
      id: String(message.id ?? nextMessageId()),
      created_at: nowIso(),
      version: 1
    }
    chat.messages.push(row)
    chat.version += 1
    chat.last_modified = row.created_at
    return row
  }

  const createChat = (title: string, extra: Partial<FakeChat> = {}) => {
    const stamp = nowIso()
    const chat: FakeChat = {
      id: nextChatId(),
      title,
      created_at: stamp,
      last_modified: stamp,
      version: 1,
      state: "in-progress",
      source: null,
      messages: [],
      ...extra
    }
    chats.set(chat.id, chat)
    return chat
  }

  const validateHistoryEdit = (body: JsonBody | undefined, chat: FakeChat | undefined, operation: "completion" | "append", { canonicalHistoryJson, historyDigest }: HistoryCanonical) => {
    if (chat && chats.get(chat.id) !== chat) throw new Error("stale_selection")
    const edit = body?.tldw_history_edit_v1
    if (edit == null) return
    const selection = body!.tldw_history_selection_v1
    if (typeof edit !== "object" || Array.isArray(edit) || edit.version !== 1 ||
        typeof edit.message_id !== "string" || !edit.message_id.length ||
        typeof edit.message_revision !== "string" || !edit.message_revision.length ||
        Object.keys(edit).length !== 3 || !["version", "message_id", "message_revision"].every(key => Object.hasOwn(edit, key)) ||
        body!.tldw_history_branch !== true || selection?.version !== 1 || selection.purpose !== "send" ||
        selection.interpretation?.kind !== "parent_graph_v1" || selection.cursor?.kind !== "before_message" ||
        selection.cursor.message_id !== edit.message_id || Object.keys(selection.cursor).length !== 2 ||
        !Array.isArray(selection.messages) || selection.messages.some((row: JsonBody) => !row || typeof row.id !== "string" || !row.id.length || typeof row.revision !== "string" || !row.revision.length) ||
        (operation === "completion" ? body!.save_to_db !== true || !Array.isArray(body!.messages) || body!.messages.at(-1)?.role !== "user" : body!.role !== "user"))
      throw new Error("invalid_history_edit")
    const target = chat?.messages.find(row => row.id === edit.message_id)
    // Like HistoryEditTargetChangedError: every echo identifies the original request.
    if (!chat || target?.role !== "user" || String(target.version) !== edit.message_revision)
      throw Object.assign(new Error("history_edit_target_changed"), { details: {
        conversation_id: chat?.id ?? String(body!.conversation_id ?? ""), message_id: edit.message_id,
        message_revision: edit.message_revision, selection_digest: selection.selection_digest } })
    const captured = captureSelection(chat, { purpose: "send", view: selection })
    if (selection.owner_key !== captured.view.owner_key || selection.conversation_id !== chat.id ||
        captured.status !== "captured" ||
        canonicalHistoryJson(selection.messages) !== canonicalHistoryJson(captured.rows.map(row => ({ id: row.id, revision: row.revision }))) ||
        selection.storage_context_digest !== captured.snapshot.storage_context_digest || selectionDigest(selection) !== selection.selection_digest)
      throw new Error("stale_selection")
    if (operation === "completion") {
      const { tldw_history_selection_v1: _selection, tldw_history_branch: _branch, tldw_history_edit_v1: _edit, ...context } = body!
      if (historyDigest(context) !== selection.request_context_digest) throw new Error("stale_selection")
    }
  }
  const admitEditedCompletion = (body: JsonBody | undefined, canonical: HistoryCanonical, chat: FakeChat | undefined) => {
    if (body?.tldw_history_edit_v1 == null) return null
    // Check and append synchronously, before consuming a provider plan or awaiting its gate.
    validateHistoryEdit(body, chat, "completion", canonical)
    const selection = body.tldw_history_selection_v1
    const lastUser = body.messages.at(-1)
    const user = appendMessage(chat!, { role: "user", content: typeof lastUser.content === "string" ? lastUser.content : JSON.stringify(lastUser.content),
      parent_message_id: selection.messages.at(-1)?.id ?? null })
    const admission: HistoryAdmissionV1 = { version: 1, owner_key: selection.owner_key, conversation_id: chat!.id,
      input_message_id: user.id, input_message_revision: String(user.version), selection_digest: selection.selection_digest,
      messages: structuredClone(selection.messages), originating_selection_revision: selection.selection_revision }
    inputAdmissions.set(user.id, admission)
    return { chat: chat!, user, admission }
  }
  // The server's 409 shape for a refused history admission: {status, code, ...details}.
  const editRefusal = (error: unknown) => json({ detail: { status: "stale_selection",
    code: error instanceof Error ? error.message : "invalid_history_edit",
    ...(error as { details?: Record<string, unknown> } | null)?.details } }, 409)
  /**
   * Like `_require_history_tip`: a new input that must extend the latest message
   * (`tldw_history_branch: false`) is refused when its selection's last message,
   * or the root for an empty selection, already has a live child. Nothing is
   * written and no provider work is consumed.
   */
  const branchTipRefusal = (body: JsonBody | undefined) => {
    const selection = body?.tldw_history_selection_v1
    const chat = body?.conversation_id ? chats.get(String(body.conversation_id)) : undefined
    if (!chat || !selection || body!.tldw_history_branch !== false || body!.tldw_history_edit_v1 != null ||
        body!.metadata?.tldw_regenerate_from_message_id !== undefined || body!.metadata?.tldw_continue_from_message_id !== undefined)
      return null
    const tip: string | null = selection.messages?.at(-1)?.id ?? null
    const children = new Map<string | null, string[]>()
    chat.messages.forEach((row, index) => {
      const parent = parentIdOf(chat, row, index)
      children.set(parent, [...(children.get(parent) ?? []), row.id])
    })
    const leaves = new Set<string>()
    const pending = [...(children.get(tip) ?? [])]
    while (pending.length) {
      const id = pending.pop()!
      const below = children.get(id)
      if (below?.length) pending.push(...below)
      else leaves.add(id)
    }
    if (!leaves.size) return null
    return json({ detail: { status: "stale_selection", code: "history_branch_changed", conversation_id: chat.id,
      parent_message_id: tip, leaf_ids: chat.messages.filter(row => leaves.has(row.id)).map(row => row.id),
      history_version: chat.messages.length } }, 409)
  }

  /**
   * `save_to_db: true` on /chat/completions persists the turn server side, into
   * `conversation_id` or a new conversation, like the real endpoint.
   */
  const persistCompletionTurn = (body: JsonBody | undefined, reply: string, edited: ReturnType<typeof admitEditedCompletion>, { canonicalHistoryJson, historyDigest }: HistoryCanonical, finishReason?: string) => {
    if (body?.save_to_db !== true) return null
    const existing = body.conversation_id ? chats.get(String(body.conversation_id)) : undefined
    const selection = body.tldw_history_selection_v1
    // Native Continue (CM-01) reuses the saved admission exactly like Regenerate,
    // and saves the original reply plus the continuation as the new alternative.
    const continueId = body.metadata?.tldw_continue_from_message_id
    const regenerateId = continueId !== undefined && body.metadata?.tldw_regenerate_from_message_id === undefined
      ? continueId : body.metadata?.tldw_regenerate_from_message_id
    const code = continueId !== undefined ? "unsupported_history_continuation" : "unsupported_history_regeneration"
    // Like the server, a refusal says whether the request or the saved question was refused.
    const refusal = (reason: "request" | "question") => Object.assign(new Error(code), { reason })
    let prefix = ""
    let chat: FakeChat, user: FakeChatMessage, admission: HistoryAdmissionV1 | undefined
    const existingInput = body.tldw_history_server_existing_input_v1
    if (existingInput !== undefined) {
      // B02 + decision 22: answer the saved question without admitting it again.
      // Only system instructions may come along; they are never saved.
      const question = existing?.messages.find(row => row.id === existingInput?.messages?.at(-1)?.id)
      const captured = existing && captureSelection(existing, { purpose: "send", view: existingInput })
      const { tldw_history_server_existing_input_v1: _existing, ...context } = body
      if (!nativeCompletion || !existing || selection !== undefined || body.stream !== true ||
          !Array.isArray(body.messages) || body.messages.some((row: JsonBody) => row?.role !== "system") ||
          (body.messages.length && !existingInputInstructions) ||
          existingInput?.version !== 1 || existingInput.purpose !== "send" ||
          existingInput.owner_key !== "harness-native-owner" || existingInput.conversation_id !== existing.id ||
          existingInput.cursor?.kind !== "after_message" || existingInput.cursor.message_id !== question?.id ||
          question?.role !== "user" || String(question.version) !== existingInput.messages.at(-1)?.revision ||
          existing.messages.some(row => row.role === "assistant" && row.parent_message_id === question.id) ||
          captured?.status !== "captured" ||
          canonicalHistoryJson(existingInput.messages) !== canonicalHistoryJson(captured.rows.map(row => ({ id: row.id, revision: row.revision }))) ||
          selectionDigest(existingInput) !== existingInput.selection_digest || historyDigest(context) !== existingInput.request_context_digest)
        throw Object.assign(new Error("unsupported_history_existing_input"), { existingInput: true })
      chat = existing
      user = question
    } else if (edited) {
      chat = edited.chat
      admission = edited.admission
      user = chat.messages.find(row => row.id === admission!.input_message_id)!
      if (chats.get(chat.id) !== chat || user?.role !== "user" || String(user.version) !== admission.input_message_revision)
        throw new Error("stale_admission")
    } else if (regenerateId !== undefined) {
      if (!existing || typeof regenerateId !== "string" || body.tldw_history_branch !== true ||
          selection?.version !== 1 || selection.purpose !== "send" || selection.interpretation?.kind !== "parent_graph_v1" ||
          selection.cursor?.kind !== "after_message" || selection.cursor.message_id !== regenerateId ||
          (continueId !== undefined && body.metadata?.tldw_regenerate_from_message_id !== undefined))
        throw refusal("request")
      chat = existing
      const target = chat.messages.find(row => row.id === regenerateId)
      const input = chat.messages.find(row => row.id === target?.parent_message_id)
      const captured = captureSelection(chat, { purpose: "send", view: selection })
      const { tldw_history_selection_v1: _selection, tldw_history_branch: _branch, ...context } = body
      admission = input && inputAdmissions.get(input.id)
      if (target?.role !== "assistant" || input?.role !== "user" || !admission ||
          admission.owner_key !== selection.owner_key || admission.conversation_id !== chat.id ||
          admission.input_message_revision !== String(input.version) || captured.status !== "captured" ||
          captured.rows.at(-1)?.id !== target.id || captured.rows.at(-2)?.id !== input.id ||
          canonicalHistoryJson(selection.messages) !== canonicalHistoryJson(captured.rows.map(row => ({ id: row.id, revision: row.revision }))) ||
          selectionDigest(selection) !== selection.selection_digest || historyDigest(context) !== selection.request_context_digest ||
          canonicalHistoryJson(body.messages.filter((row: JsonBody) => row.role === "user")) !==
            canonicalHistoryJson([{ role: "user", content: input.content }]))
        throw refusal("question")
      user = input
      if (continueId !== undefined) prefix = target.content
    } else {
      chat = existing ?? createChat("Chat", { source: "chat-completions" })
      const lastUser = [...(body.messages ?? [])].reverse().find((m: JsonBody) => m?.role === "user")
      user = appendMessage(chat, {
        role: "user", content: typeof lastUser?.content === "string" ? lastUser.content : JSON.stringify(lastUser?.content ?? ""),
        parent_message_id: selection ? (selection.messages.at(-1)?.id ?? null) : (chat.messages.at(-1)?.id ?? null)
      })
      if (selection) {
        admission = { version: 1, owner_key: selection.owner_key, conversation_id: chat.id, input_message_id: user.id,
          input_message_revision: String(user.version), selection_digest: selection.selection_digest,
          messages: structuredClone(selection.messages), originating_selection_revision: selection.selection_revision }
        inputAdmissions.set(user.id, admission)
      }
    }
    // Like the server, the reply is saved when the provider finishes (`settle`), so a
    // Stop before any text leaves only the question. It records the requested model,
    // and a reply cut off at the output limit is saved with that status.
    const generation = { ...(typeof body.model === "string" ? { model_id: body.model } : {}),
      ...(finishReason === "length" ? { generation_status: "length", finish_reason: "length" } : {}) }
    let assistantId: string | undefined
    const settle = () => assistantId ??= appendMessage(chat, { role: "assistant", content: prefix + reply,
      parent_message_id: user.id, ...(Object.keys(generation).length ? { metadata_extra: generation } : {}) }).id
    return { conversationId: chat.id, settle, admission }
  }

  /**
   * A row's parent as the capture reports it. A stored null parent is a root
   * (e.g. a question reasked from the start); only rows that never recorded a
   * parent read as linear.
   */
  const parentIdOf = (chat: FakeChat, message: FakeChatMessage, index: number) =>
    message.parent_message_id !== undefined
      ? message.parent_message_id
      : index
        ? chat.messages[index - 1].id
        : null

  /** Emulates the native history-selection capture with the client's own resolver. */
  const captureSelection = (chat: FakeChat, request: JsonBody, advertiseNativeCompletion = false, advertiseInstructions = false) => {
    const ownerKey = "harness-native-owner"
    const view = { ...request.view, owner_key: ownerKey }
    const nodes = chat.messages.map((message, index) => ({
      id: message.id,
      revision: String(message.version),
      role: message.role,
      parent_id: parentIdOf(chat, message, index),
      settled: true,
      preview: message.content.slice(0, 120)
    }))
    const snapshot = {
      version: 1 as const,
      owner_key: ownerKey,
      conversation_id: chat.id,
      fences: { conversation: String(chat.version), history: String(chat.messages.length), settings: "1" },
      nodes,
      source_digest: `source-${chat.messages.length}`,
      storage_context_digest: "storage",
      interpretation_status: { kind: "parent_graph_v1" as const }
    }
    const acknowledgement = request.required_capability === "tldw_history_existing_input_v1" ||
      (nativeCompletion && request.required_capability === "tldw_history_server_existing_input_v1")
      ? { acknowledged_capability: request.required_capability }
      : {}
    const resolved = resolveHistorySelection(snapshot as never, view, request.purpose, "")
    if (resolved.status !== "ready") {
      return { status: resolved.status, code: resolved.code, snapshot, view, ...acknowledgement }
    }
    const text = new Map(chat.messages.map((message) => [message.id, message.content]))
    const extra = new Map(chat.messages.map((message) => [message.id, message.metadata_extra]))
    // Like the real server (validate_history_admission): a capture that names
    // an accepted input returns proof when that input was admitted as the
    // selected question, so a saved question can be retried without resending it.
    const accepted = request.accepted_input_admission as HistoryAdmissionV1 | undefined
    const question = resolved.rows.at(-1) as { id: string; revision: string; role: string } | undefined
    const recorded = question ? inputAdmissions.get(question.id) : undefined
    const validatedAdmission =
      accepted && question?.role === "user" && recorded &&
      recorded.input_message_id === accepted.input_message_id
        ? { validated_admission: { admission: accepted, input_revision: question.revision } }
        : {}
    return {
      status: "captured",
      ...validatedAdmission,
      ...(advertiseNativeCompletion && request.purpose === "send"
        ? { native_completion_v1: { policy: "selected_history_v1", supported: true, storage_context_digest: "storage",
            ...(advertiseInstructions ? { existing_input_system_messages_supported: true } : {}) } }
        : {}),
      snapshot,
      view,
      rows: resolved.rows,
      purpose: request.purpose,
      storage_context_digest: "storage",
      ...acknowledgement,
      selected_content: resolved.rows.map((row: { id: string; revision: string }) => ({
        id: row.id,
        revision: row.revision,
        message: text.get(row.id) ?? "",
        images: [],
        ...(extra.get(row.id) ? { extra_metadata: extra.get(row.id) } : {})
      }))
    }
  }

  const completionResponse = async (body: JsonBody | undefined, signal?: AbortSignal | null) => {
    const originalEditChat = body?.tldw_history_edit_v1 == null ? undefined : chats.get(String(body.conversation_id))
    const canonical = await import("@/db/dexie/history-selection")
    let edited: ReturnType<typeof admitEditedCompletion>
    try { edited = admitEditedCompletion(body, canonical, originalEditChat) }
    catch (error) { return editRefusal(error) }
    const staleTip = branchTipRefusal(body)
    if (staleTip) return staleTip
    const plan = completionPlans.shift() ?? {}
    if (plan.gate) await plan.gate
    if (plan.status && plan.status >= 400) {
      return json(plan.errorBody ?? { detail: "Provider failed" }, plan.status)
    }
    const reply = plan.chunks ? plan.chunks.join("") : (plan.reply ?? defaultReply)
    const model = body?.model ?? FAKE_MODEL
    let persisted: Awaited<ReturnType<typeof persistCompletionTurn>>
    try { persisted = persistCompletionTurn(body, reply, edited, canonical, plan.finishReason) }
    catch (error) {
      // Matches the server: a saved-reply refusal is an unsupported history capability.
      if ((error as { existingInput?: boolean }).existingInput)
        return json({ detail: { status: "stale_selection", code: (error as Error).message } }, 409)
      return edited ? editRefusal(error) : json({ detail: { status: "unsupported_history_capability",
        code: body?.metadata?.tldw_continue_from_message_id !== undefined
          ? "unsupported_history_continuation" : "unsupported_history_regeneration",
        ...((error as { reason?: string }).reason ? { reason: (error as { reason?: string }).reason } : {}) } }, 409)
    }
    if (!body?.stream) {
      return json({
        ...(persisted ? { tldw_conversation_id: persisted.conversationId, tldw_message_id: persisted.settle(),
          ...(persisted.admission ? { tldw_history_admission_v1: persisted.admission } : {}) } : {}),
        id: "chatcmpl-harness",
        object: "chat.completion",
        model,
        choices: [
          { index: 0, finish_reason: "stop", message: { role: "assistant", content: reply } }
        ],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 }
      })
    }
    const encoder = new TextEncoder()
    const chunk = (payload: unknown) => encoder.encode(`data: ${JSON.stringify(payload)}\n\n`)
    const stream = new ReadableStream<Uint8Array>({
      async start(controller) {
        try {
          if (plan.firstTokenDelayMs) await sleep(plan.firstTokenDelayMs, signal)
          if (persisted?.admission) controller.enqueue(chunk({ tldw_history_admission_v1: persisted.admission }))
          const deltas = plan.chunks ?? [reply]
          const pause = async () => {
            // An unresolved `resume` models a page that never hears back.
            await waitUnlessAborted(plan.resume ?? new Promise<void>(() => {}), signal)
            if (plan.end === "drop") throw new TypeError("network error")
          }
          for (const [index, content] of deltas.entries()) {
            if (index === plan.pauseAfterChunks) await pause()
            controller.enqueue(
              chunk({
                id: "chatcmpl-harness",
                object: "chat.completion.chunk",
                model,
                choices: [
                  {
                    index: 0,
                    delta: index === 0 ? { role: "assistant", content } : { content },
                    finish_reason: null
                  }
                ]
              })
            )
          }
          if (plan.pauseAfterChunks === deltas.length) await pause()
          if (plan.end === "eof") {
            controller.close()
            return
          }
          controller.enqueue(
            chunk({
              id: "chatcmpl-harness",
              object: "chat.completion.chunk",
              model,
              ...(persisted ? { tldw_conversation_id: persisted.conversationId, tldw_message_id: persisted.settle(),
                ...(persisted.admission ? { tldw_user_message_id: persisted.admission.input_message_id } : {}) } : {}),
              choices: [{ index: 0, delta: {}, finish_reason: plan.finishReason ?? "stop" }]
            })
          )
          controller.enqueue(encoder.encode("data: [DONE]\n\n"))
          controller.close()
        } catch (error) {
          controller.error(error)
        }
      }
    })
    return new Response(stream, {
      status: 200,
      headers: { "content-type": "text/event-stream" }
    })
  }

  const route = async (request: RecordedRequest, signal?: AbortSignal | null): Promise<Response> => {
    const { method, path, body } = request
    const holdIndex = holds.findIndex(
      (hold) => hold.method === method && (typeof hold.path === "string" ? hold.path === path : hold.path.test(path))
    )
    if (holdIndex >= 0 && holds[holdIndex].skip > 0) holds[holdIndex].skip -= 1
    else if (holdIndex >= 0) {
      const [hold] = holds.splice(holdIndex, 1)
      hold.arrived.resolve()
      await waitUnlessAborted(hold.answered.promise, signal)
      if (hold.failure) return hold.failure
    }
    if (OPTIONAL_UNSUPPORTED.has(path)) {
      return json({ detail: "Not supported by the harness server" }, 404)
    }
    // A server seeded with notes advertises Notes, as the real one does.
    if (path === "/openapi.json")
      return json(notes.length ? { ...OPENAPI_SPEC, paths: { ...OPENAPI_SPEC.paths, "/api/v1/notes/": { get: {}, post: {} } } } : OPENAPI_SPEC)
    if (path === "/api/v1/config/docs-info") {
      return json({ capabilities: {}, supported_features: {}, ffmpeg_available: false })
    }
    if (path === "/api/v1/config/providers") {
      return json({
        providers: catalog.providers.map((provider) => ({
          name: provider.name,
          configured: provider.configured !== false,
          requires_api_key: false
        })),
        any_configured: true
      })
    }
    if (path === "/api/v1/health" || path.startsWith("/api/v1/health/")) {
      return json({ status: "healthy", ok: true })
    }
    if (path === "/api/v1/chat/native-forks/capabilities" && method === "GET") {
      return json({
        protocol: "native_atomic_v1",
        projection_version: "native-fork-v1",
        owner_key: "harness-native-owner",
        rich_assets: true,
        character_snapshot: true,
        fork_of_fork: true,
        temporary_fork_promotion: true,
        supported_fidelities: ["strict", "allow_unavailable"]
      })
    }
    if (path === "/api/v1/chat/commands" && method === "GET") {
      return json({ commands: chatCommands })
    }
    if ((path === "/api/v1/notes/" || path === "/api/v1/notes/search/") && method === "GET") {
      return json({ items: notes })
    }
    const noteById = method === "GET" ? path.match(/^\/api\/v1\/notes\/(\d+)$/) : null
    if (noteById) {
      const note = notes.find((item) => String(item.id) === noteById[1])
      return note ? json(note) : json({ detail: "Note not found" }, 404)
    }
    if (path === "/api/v1/llm/providers") {
      return json({
        providers: catalog.providers.map((provider) => ({
          name: provider.name,
          display_name: provider.displayName ?? provider.name,
          type: "openai-compatible",
          is_configured: provider.configured !== false,
          configured: provider.configured !== false,
          default_model: provider.models[0],
          ...(provider.health ? { health: provider.health } : {}),
          models: provider.models,
          models_info: provider.models.map((model) => ({
            id: model,
            name: model,
            type: "chat",
            capabilities: ["chat"]
          }))
        })),
        default_provider: catalog.defaultProvider,
        total_configured: catalog.providers.filter((provider) => provider.configured !== false).length
      })
    }
    if (path === "/api/v1/llm/models/metadata" || path === "/api/v1/llm/models") {
      const models = catalog.providers.flatMap((provider) =>
        provider.models.map((model) => ({
          id: model,
          name: model,
          provider: provider.name,
          type: "chat",
          modalities: { input: ["text"], output: ["text"] },
          capabilities: ["chat", "streaming"],
          context_window: 8192,
          is_configured: provider.configured !== false,
          provider_is_configured: provider.configured !== false,
          catalog_only: provider.configured === false
        }))
      )
      return json({ models, total: models.length })
    }
    const rawMessage = path.match(/^\/api\/v1\/messages\/([^/]+)$/)
    if (rawMessage && method === "GET") {
      const id = decodeURIComponent(rawMessage[1])
      const chat = [...chats.values()].find(value => value.messages.some(row => row.id === id))
      const row = chat?.messages.find(value => value.id === id)
      return row && chat ? json({ ...messageRow(row), conversation_id: chat.id, has_image: false }) : json({ detail: "Message not found" }, 404)
    }
    if (path === "/api/v1/chat/completions" && method === "POST") {
      return completionResponse(body, signal)
    }
    const capture = path.match(/^\/api\/v1\/chat\/conversations\/([^/]+)\/history\/selection$/)
    if (capture && method === "POST") {
      const chat = chats.get(decodeURIComponent(capture[1]))
      // An older server, or one without server-settled turns, refuses B02's capability.
      if (body?.required_capability && body.required_capability !== "tldw_history_existing_input_v1" &&
          !(nativeCompletion && body.required_capability === "tldw_history_server_existing_input_v1"))
        return json({ detail: "Unsupported required capability" }, 422)
      return chat
        ? json(captureSelection(chat, body ?? {}, nativeCompletion && request.query.include_native_completion === "true",
          existingInputInstructions && request.query.include_existing_input_system_messages_support === "true"))
        : json({ detail: "Chat not found" }, 404)
    }
    if ((path === "/api/v1/chats/" || path === "/api/v1/chats") && method === "GET") {
      const list = [...chats.values()].map(chatSummary)
      return json({ chats: list, total: list.length })
    }
    if ((path === "/api/v1/chats/" || path === "/api/v1/chats") && method === "POST") {
      const chat = createChat(String(body?.title ?? "Untitled"), {
        ...(body?.id !== undefined ? { id: body.id } : {}),
        state: String(body?.state ?? "in-progress"),
        source: body?.source ?? null
      })
      return json(chatSummary(chat), 201)
    }
    const messages = path.match(/^\/api\/v1\/chats\/([^/]+)\/messages$/)
    if (messages) {
      const chat = chats.get(decodeURIComponent(messages[1]))
      if (!chat) return json({ detail: "Chat not found" }, 404)
      if (method === "GET") return json({ messages: chat.messages.map(messageRow) })
      if (method === "POST") {
        const canonical = await import("@/db/dexie/history-selection")
        try {
          validateHistoryEdit(body, chat, "append", canonical)
          if (body?.tldw_history_edit_v1 && body.id && chat.messages.some(row => row.id === body.id)) throw new Error("invalid_history_edit")
        } catch (error) { return editRefusal(error) }
        const selection = body?.tldw_history_selection_v1
        const admission = body?.tldw_history_admission_v1
        const existingSelection = body?.tldw_history_existing_input_v1
        if (existingSelection) {
          const question = existingSelection.messages?.at(-1)
          const savedQuestion = chat.messages.find((row) => row.id === question?.id)
          const intent = structuredClone(body)
          const prior = chat.messages.find((row) => row.id === body?.id)
          if (prior) return isDeepStrictEqual(prior.existing_selection_intent, intent) &&
            savedQuestion?.role === "user" &&
            String(savedQuestion.version) === question?.revision &&
            prior.role === "assistant" && prior.parent_message_id === question?.id &&
            prior.content === body?.content && prior.version === 1
            ? json(messageRow(prior), 201)
            : json({ detail: { status: "stale_selection", code: "message_id_conflict" } }, 409)
          const fresh = captureSelection(chat, {
            purpose: "send",
            view: {
              view_session_id: "settlement", owner_key: existingSelection.owner_key,
              conversation_id: chat.id, interpretation: existingSelection.interpretation,
              cursor: existingSelection.cursor, selection_revision: existingSelection.selection_revision
            }
          })
          const resolved = fresh.status === "captured"
            ? resolveHistorySelection(fresh.snapshot as never, fresh.view, "send", existingSelection.request_context_digest)
            : null
          if (!body?.id || body?.role !== "assistant" ||
              existingSelection.owner_key !== "harness-native-owner" ||
              existingSelection.conversation_id !== chat.id || existingSelection.purpose !== "send" ||
              existingSelection.cursor?.kind !== "after_message" ||
              existingSelection.cursor?.message_id !== question?.id ||
              !savedQuestion || savedQuestion.role !== "user" ||
              body.parent_message_id !== undefined && body.parent_message_id !== question?.id ||
              resolved?.status !== "ready" ||
              resolved.selection.selection_digest !== existingSelection.selection_digest)
            return json({ detail: { status: "stale_selection", code: "invalid_selection" } }, 409)
          const reply = appendMessage(chat, {
            id: body.id, role: "assistant", content: String(body.content ?? ""),
            parent_message_id: question.id, existing_selection_intent: intent
          })
          return json(messageRow(reply), 201)
        }
        // Like append_selected_history_input: the input follows the last
        // selected message, whatever the cursor kind.
        const parent = selection
          ? (selection.messages?.at(-1)?.id ?? null)
          : admission
            ? admission.input_message_id
            : (body?.parent_message_id ?? chat.messages.at(-1)?.id ?? null)
        const message = appendMessage(chat, {
          id: body?.id,
          role: body?.role ?? "user",
          content: String(body?.content ?? ""),
          parent_message_id: parent
        })
        if (selection) {
          const accepted: HistoryAdmissionV1 = {
            version: 1, owner_key: selection.owner_key, conversation_id: chat.id, input_message_id: message.id,
            input_message_revision: String(message.version), selection_digest: selection.selection_digest,
            messages: structuredClone(selection.messages), originating_selection_revision: selection.selection_revision
          }
          inputAdmissions.set(message.id, accepted)
          return json({ ...messageRow(message), tldw_history_admission_v1: accepted }, 201)
        }
        return json(messageRow(message), 201)
      }
    }
    if (/^\/api\/v1\/chats\/[^/]+\/research-runs$/.test(path) && method === "GET") {
      return json({ runs: [] })
    }
    const settings = path.match(/^\/api\/v1\/chats\/([^/]+)\/settings$/)
    if (settings) {
      return json({ conversation_id: decodeURIComponent(settings[1]), settings: {}, version: 1 })
    }
    const chatPath = path.match(/^\/api\/v1\/chats\/([^/]+)\/?$/)
    if (chatPath) {
      const chat = chats.get(decodeURIComponent(chatPath[1]))
      if (!chat) return json({ detail: "Chat not found" }, 404)
      if (method === "GET") return json(chatSummary(chat))
      if (method === "PUT" || method === "PATCH") {
        Object.assign(chat, { title: body?.title ?? chat.title, state: body?.state ?? chat.state })
        chat.version += 1
        return json(chatSummary(chat))
      }
      if (method === "DELETE") {
        chats.delete(chat.id)
        return new Response(null, { status: 204 })
      }
    }
    unhandled.push(request)
    return json({ detail: `Harness: no handler for ${method} ${path}` }, 404)
  }

  const fetchImpl = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(
      typeof input === "string" ? input : input instanceof URL ? input.href : input.url,
      FAKE_SERVER_URL
    )
    const method = String(init?.method ?? (input instanceof Request ? input.method : "GET")).toUpperCase()
    const request: RecordedRequest = {
      method,
      path: url.pathname,
      query: Object.fromEntries(url.searchParams.entries()),
      body: await readBody(input, init)
    }
    requests.push(request)
    if (init?.signal?.aborted) throw new DOMException("The operation was aborted.", "AbortError")
    return route(request, init?.signal)
  }

  return {
    url: FAKE_SERVER_URL,
    requests,
    unhandled,
    chats,
    fetch: fetchImpl,
    /** Every POST /api/v1/chat/completions body, in order. */
    completionRequests: () =>
      requests.filter((r) => r.method === "POST" && r.path === "/api/v1/chat/completions"),
    /** Requests matching a method and a path (string or pattern). */
    find: (method: string, path: string | RegExp) =>
      requests.filter(
        (r) => r.method === method && (typeof path === "string" ? r.path === path : path.test(r.path))
      ),
    setDefaultReply: (reply: string) => {
      defaultReply = reply
    },
    /** Queue the behaviour of the next chat completion. */
    planCompletion: (plan: CompletionPlan) => {
      completionPlans.push(plan)
    },
    /**
     * Hold the next request matching a method and a path (string or pattern),
     * after letting `skip` matching requests through, until the test releases
     * or fails it. The client can still abort the held request.
     */
    holdRequest: (method: string, path: string | RegExp, { skip = 0 }: { skip?: number } = {}): RequestHold => {
      const hold: (typeof holds)[number] = { method, path, skip, arrived: deferred(), answered: deferred() }
      holds.push(hold)
      return {
        arrived: hold.arrived.promise,
        release: () => hold.answered.resolve(),
        fail: (status = 500, failureBody: unknown = { detail: "Harness: held request failed" }) => {
          hold.failure = json(failureBody, status)
          hold.answered.resolve()
        }
      }
    },
    /** Seed a saved server conversation (user/assistant turns in order). */
    seedChat: (seed: { id: string; title: string; turns: Array<{ role: "user" | "assistant"; content: string }> }) => {
      const stamp = nowIso()
      const chat: FakeChat = {
        id: seed.id,
        title: seed.title,
        created_at: stamp,
        last_modified: stamp,
        version: 1,
        state: "in-progress",
        source: null,
        messages: []
      }
      seed.turns.forEach((turn, index) => {
        chat.messages.push({
          id: `${seed.id}-m${index + 1}`,
          role: turn.role,
          content: turn.content,
          parent_message_id: index ? `${seed.id}-m${index}` : null,
          created_at: new Date(Date.parse(stamp) + index * 1000).toISOString(),
          version: 1
        })
      })
      chats.set(chat.id, chat)
      return chat
    }
  }
}

export type FakeTldwServer = ReturnType<typeof createFakeTldwServer>
