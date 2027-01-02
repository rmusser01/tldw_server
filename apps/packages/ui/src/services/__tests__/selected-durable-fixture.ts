const bounds = { sources: 20, excerpt_scalars: 8000, excerpt_utf8_bytes: 32000, aggregate_excerpt_scalars: 64000,
  name_utf8_bytes: 1000, metadata_text_utf8_bytes: 1000, chunk_id_utf8_bytes: 512, compact_label_utf8_bytes: 128,
  media_id_utf8_bytes: 512, paired_character_ranges: true, chunk_index_within_total: true,
  url_utf8_bytes: 2048, result_canonical_utf8_bytes: 262144, distinct_excerpts: true }
const marker = { version: 1, history: "h1_single_input_v1", result: "rag_source_v1", request_digest: "history_context_wire_v1",
  recovery_read: "protected_live_v1", inference_guarantee: "multiple_results_possible" }
const recoveryMarker = { version: 1, projection: "protected_live_v1" }
type Schema = {
  [key: string]: unknown
  properties?: Record<string, Schema>
  required?: string[]
  additionalProperties?: boolean
  items?: Schema
  maximum?: number
  maxLength?: number
  maxItems?: number
}
const ref = (name: string) => ({ $ref: `#/components/schemas/${name}` })
const str = { type: "string" }
const literal = (value: string | number) => ({ type: typeof value === "number" ? "integer" : "string", const: value })
const integer = { type: "integer", minimum: 0, maximum: Number.MAX_SAFE_INTEGER }
const hex = { type: "string", pattern: "^[0-9a-f]{64}$", minLength: 64, maxLength: 64 }
const strict = (properties: Record<string, Schema>, required = Object.keys(properties)) => ({ type: "object", additionalProperties: false, properties, required })
const reference = { version: literal(1), owner_key: str, conversation_id: str, input_message_id: str,
  input_message_revision: str, selection_digest: str }
const nullable = (schema: Schema) => ({ anyOf: [schema, { type: "null" }] })
const spec = () => {
  const schemas: Record<string, Schema> = {
    Revision: strict({ id: str, revision: str }),
    Fences: strict({ conversation: str, history: str, settings: str }),
    Parent: strict({ kind: literal("parent_graph_v1") }),
    Legacy: strict({ kind: literal("legacy_linear_v1"), projection_id: str }),
    Empty: strict({ kind: literal("empty") }),
    Before: strict({ kind: literal("before_message"), message_id: str }),
    After: strict({ kind: literal("after_message"), message_id: str }),
    Selection: strict({ version: literal(1), owner_key: str, conversation_id: str,
      interpretation: { oneOf: [ref("Parent"), ref("Legacy")] }, cursor: { oneOf: [ref("Empty"), ref("Before"), ref("After")] },
      purpose: { type: "string", enum: ["send", "fork"] }, messages: { type: "array", items: ref("Revision") },
      selection_revision: { type: "integer", minimum: 0 }, fences: ref("Fences"), storage_context_digest: str,
      request_context_digest: str, selection_digest: str }),
    Reference: strict(reference),
    Admission: strict({ ...reference, messages: { type: "array", items: ref("Revision") },
      originating_selection_revision: { type: "integer", minimum: 0 } }),
    Selected: strict({ version: literal(1), kind: literal("selection"), selection: ref("Selection") }),
    Admitted: strict({ version: literal(1), kind: literal("admission"), admission: ref("Reference"), request_context_digest: hex }),
    Lines: strict({ from: integer, to: integer }), Loc: strict({ lines: ref("Lines") }),
    Metadata: strict({ source: str, title: str, chunk_id: str, retrieval_strategy: str, source_type: str,
      selection_reason: str, score: { anyOf: [{ type: "integer" }, { type: "number" }] }, page: integer, loc: ref("Loc"),
      media_id: str, author: str, chunk_index: integer, total_chunks: { ...integer, minimum: 1 },
      start_char: integer, end_char: integer, chunk_start: integer, chunk_end: integer }, []),
    Source: strict({ name: str, type: str, mode: literal("rag"), url: str, pageContent: { ...str, maxLength: 8000 }, metadata: ref("Metadata") }),
    Payload: { ...strict({ version: literal(1), sources: { type: "array", maxItems: 20, items: ref("Source") } }), "x-tldw-source-bounds": bounds },
    Result: strict({ version: literal(1), sources: { type: "array", maxItems: 20, items: ref("Source") },
      result_message_id: { type: "string", format: "uuid" }, result_message_revision: literal("1"),
      admission: ref("Reference"), request_context_digest: hex }),
    Workspace: strict({ scope_type: literal("workspace"), workspace_id: { ...str, minLength: 1 } }),
    Global: strict({ scope_type: literal("global"), workspace_id: { type: "null" } }),
    InputVerified: strict({ version: literal(1), status: literal("input_verified"),
      scope: { oneOf: [ref("Workspace"), ref("Global")] }, admission: ref("Admission") }),
    ResultVerified: strict({ version: literal(1), status: literal("result_verified"),
      scope: { oneOf: [ref("Workspace"), ref("Global")] }, result: ref("Result") }),
    Unverified: strict({ version: literal(1), status: literal("unverified"),
      code: { type: "string", enum: ["no_protected_binding", "live_state_mismatch", "unsupported_projection"] } }),
    Turn: strict({ user_message_id: { type: "string", format: "uuid" }, history_v1: nullable({ oneOf: [ref("Selected"), ref("Admitted")] }),
      result_v1: nullable(ref("Payload")) }, ["user_message_id"]),
    Request: { type: "object", properties: { tldw_turn: nullable(ref("Turn")) } },
    Message: { type: "object", properties: { tldw_history_recovery_v1: nullable({ oneOf: [ref("InputVerified"), ref("ResultVerified"), ref("Unverified")] }) } },
    Pagination: { type: "object", properties: { mode: { ...literal("offset"), default: "offset" },
      limit: { type: "integer", minimum: 1 }, offset: { type: "integer", minimum: 0 },
      total: nullable({ type: "integer", minimum: 0 }), has_more: { type: "boolean" },
      next_offset: nullable({ type: "integer", minimum: 0 }) }, required: ["limit", "offset", "has_more"] },
    MessageList: { type: "object", properties: { messages: { type: "array", items: ref("Message") },
      total: { type: "integer" }, limit: { type: "integer" }, offset: { type: "integer" }, pagination: ref("Pagination"),
      has_more: nullable({ type: "boolean" }), next_offset: nullable({ type: "integer", minimum: 0 }) },
      required: ["messages", "total", "limit", "offset", "pagination"] }
  }
  const query = (name: string, schema: Schema) => ({ name, in: "query", schema })
  const params = [query("scope_type", { type: "string", enum: ["global", "workspace"] }), query("workspace_id", nullable(str)),
    query("include_history_recovery_v1", { type: "boolean", default: false })]
  return { components: { schemas }, paths: {
    "/api/v1/chat/completions": { post: { "x-tldw-selected-durable-turn": marker,
      requestBody: { content: { "application/json": { schema: ref("Request") } } } } },
    "/api/v1/messages/{message_id}": { get: { "x-tldw-history-recovery-read": recoveryMarker, parameters: params,
      responses: { "200": { content: { "application/json": { schema: ref("Message") } } } } } },
    "/api/v1/chats/{chat_id}/messages": { get: { "x-tldw-history-recovery-read": recoveryMarker,
      parameters: [...params, query("limit", { type: "integer", default: 50, minimum: 1, maximum: 200 }),
        query("offset", { type: "integer", default: 0, minimum: 0 }),
        ...["format_for_completions", "include_character_context", "include_deleted", "render_placeholders"].map(name =>
          query(name, { type: "boolean", default: name === "render_placeholders" }))],
      responses: { "200": { content: { "application/json": { schema: ref("MessageList") as Schema } } } } } }
  } }
}

export { bounds, integer, literal, marker, nullable, ref, type Schema, spec, str, strict }
