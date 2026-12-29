import { beforeEach, describe, expect, it, vi } from "vitest"
import * as capabilities from "../tldw/server-capabilities"
const calls = vi.hoisted(() => ({ request: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: (...args: unknown[]) => calls.request(...args) }))
import { bounds, literal, marker, nullable, ref, type Schema, spec, str } from "./selected-durable-fixture"
const scope = { config: { serverUrl: "https://pinned.example", authMode: "single-user" as const, apiKey: "private" }, userId: 7 }
beforeEach(() => {
  calls.request.mockReset()
  expect(capabilities.getSelectedDurableTurnSupport, "strict pinned capability feature is missing").toBeTypeOf("function")
})
describe("selected durable capability contract", () => {
  it("accepts only the coherent reachable strict contract and pins the request", async () => {
    calls.request.mockResolvedValue(spec())
    const controller = new AbortController()
    expect(await capabilities.getSelectedDurableTurnSupport(scope, controller.signal)).toBe(true)
    expect(calls.request).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ path: "/openapi.json", method: "GET",
      abortSignal: controller.signal, headers: { "X-TLDW-Expected-User-ID": "7" }, servicePromptConfig: expect.objectContaining({ expectedUserId: 7 }) }))
  })
  it("accepts the actual native nullable scope query representation on both protected reads", async () => {
    const value = spec()
    for (const path of ["/api/v1/messages/{message_id}", "/api/v1/chats/{chat_id}/messages"] as const) {
      value.paths[path].get.parameters.find(parameter => parameter.name === "scope_type").schema =
        nullable({ type: "string", enum: ["global", "workspace"] })
    }
    calls.request.mockResolvedValue(value)
    expect(await capabilities.getSelectedDurableTurnSupport(scope)).toBe(true)
  })
  it.each([
    { anyOf: [{ type: "string", enum: ["global", "workspace", "other"] }, { type: "null" }] },
    { anyOf: [{ type: "string", enum: ["global", "workspace"] }, { type: "integer" }, { type: "null" }] }
  ])("rejects widened nullable scope query branches %#", async schema => {
    const value = spec()
    value.paths["/api/v1/messages/{message_id}"].get.parameters.find(parameter => parameter.name === "scope_type").schema = schema
    calls.request.mockResolvedValue(value)
    expect(await capabilities.getSelectedDurableTurnSupport(scope)).toBe(false)
  })
  it.each([
    ["missing response", (value: ReturnType<typeof spec>) => { delete (value.paths["/api/v1/chats/{chat_id}/messages"].get as Schema).responses }],
    ["string response", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.responses["200"].content["application/json"].schema = str }],
    ["loose response union", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.responses["200"].content["application/json"].schema = { anyOf: [ref("MessageList"), str] } }],
    ["unreachable wrapper", (value: ReturnType<typeof spec>) => { delete value.components.schemas.MessageList }],
    ["wrong messages shape", (value: ReturnType<typeof spec>) => { value.components.schemas.MessageList.properties.messages = str }],
    ["non-recovery message items", (value: ReturnType<typeof spec>) => { value.components.schemas.MessageList.properties.messages.items = { type: "object", properties: {} } }],
    ["missing response pagination", (value: ReturnType<typeof spec>) => { delete value.components.schemas.MessageList.properties.pagination }],
    ["optional messages", (value: ReturnType<typeof spec>) => { value.components.schemas.MessageList.required = ["total", "limit", "offset", "pagination"] }],
    ["wrong response offset", (value: ReturnType<typeof spec>) => { value.components.schemas.MessageList.properties.offset = str }],
    ["wrong pagination mode", (value: ReturnType<typeof spec>) => { value.components.schemas.Pagination.properties.mode = literal("cursor") }],
    ["missing limit", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters = value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.filter(parameter => parameter.name !== "limit") }],
    ["widened limit", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.find(parameter => parameter.name === "limit").schema = { type: "integer", default: 50, minimum: -1, maximum: 1000000000 } }],
    ["missing limit maximum", (value: ReturnType<typeof spec>) => { delete value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.find(parameter => parameter.name === "limit").schema.maximum }],
    ["wrong limit default", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.find(parameter => parameter.name === "limit").schema.default = 200 }],
    ["missing offset", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters = value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.filter(parameter => parameter.name !== "offset") }],
    ["negative offset", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.find(parameter => parameter.name === "offset").schema.minimum = -1 }],
    ["wrong offset type", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.find(parameter => parameter.name === "offset").schema.type = "number" }],
    ["wrong exact-read flag type", (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.find(parameter => parameter.name === "render_placeholders").schema.type = "string" }]
  ] as const)("rejects incoherent standard list evidence: %s", async (_name, mutate) => {
    const value = spec()
    mutate(value)
    calls.request.mockResolvedValue(value)
    expect(await capabilities.getSelectedDurableTurnSupport(scope)).toBe(false)
  })
  it.each([
    (value: ReturnType<typeof spec>) => { delete (value.paths["/api/v1/chat/completions"].post as Schema)["x-tldw-selected-durable-turn"] },
    (value: ReturnType<typeof spec>) => { (value.paths["/api/v1/chat/completions"].post as Schema)["x-tldw-selected-durable-turn"] = { ...marker, version: 2 } },
    (value: ReturnType<typeof spec>) => { (value.paths["/api/v1/chat/completions"].post as Schema)["x-tldw-selected-durable-turn"] = { ...marker, extra: true } },
    (value: ReturnType<typeof spec>) => { delete (value.paths["/api/v1/messages/{message_id}"].get as Schema)["x-tldw-history-recovery-read"] },
    (value: ReturnType<typeof spec>) => { delete (value.paths["/api/v1/chats/{chat_id}/messages"].get as Schema)["x-tldw-history-recovery-read"] },
    (value: ReturnType<typeof spec>) => { value.paths["/api/v1/messages/{message_id}"].get.parameters = [] },
    (value: ReturnType<typeof spec>) => { value.paths["/api/v1/chats/{chat_id}/messages"].get.parameters.pop() },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Request.properties = {} },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Message.properties = {} },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Turn.additionalProperties = true },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Source.additionalProperties = true },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Source.required.pop() },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Metadata.properties.api_key = str },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Metadata.properties.source = nullable(str) },
    (value: ReturnType<typeof spec>) => { delete value.components.schemas.Metadata.properties.media_id },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Metadata.properties.author = nullable(str) },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Metadata.properties.start_char = str },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Metadata.properties.total_chunks.minimum = 0 },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Payload["x-tldw-source-bounds"] = { ...bounds, paired_character_ranges: false } },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Lines.properties.from.maximum = Number.MAX_SAFE_INTEGER + 1 },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Payload.properties.sources = {} },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Payload.properties.sources.maxItems = 21 },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Source.properties.pageContent.maxLength = 1001 },
    (value: ReturnType<typeof spec>) => { delete value.components.schemas.Payload["x-tldw-source-bounds"] },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Payload["x-tldw-source-bounds"] = { ...bounds, distinct_excerpts: false } },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Result.properties.admission = {} },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Result.properties.result_message_revision = str },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Result.properties.request_context_digest = str },
    (value: ReturnType<typeof spec>) => { value.components.schemas.InputVerified.additionalProperties = true },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Global.required = ["scope_type"] },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Admission.properties.messages.items = {} },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Selection.properties.interpretation = { oneOf: [ref("Parent"), ref("Parent")] } },
    (value: ReturnType<typeof spec>) => { value.components.schemas.Selection.properties.cursor = { oneOf: [ref("Empty"), ref("Empty"), ref("Empty")] } },
    (value: ReturnType<typeof spec>) => { value.components.schemas.InputVerified.properties.scope = { oneOf: [ref("Workspace"), ref("Workspace")] } }
  ])("rejects missing, widened or unreachable contract evidence %#", async mutate => {
    const value = structuredClone(spec())
    mutate(value)
    calls.request.mockResolvedValue(value)
    expect(await capabilities.getSelectedDurableTurnSupport(scope)).toBe(false)
  })
  it("does not reuse cached authority between serving nodes", async () => {
    calls.request.mockResolvedValueOnce(spec()).mockResolvedValueOnce({ paths: {} })
    expect(await capabilities.getSelectedDurableTurnSupport(scope)).toBe(true)
    expect(await capabilities.getSelectedDurableTurnSupport(scope)).toBe(false)
    expect(calls.request).toHaveBeenCalledTimes(2)
  })
  it("fails closed on discovery failure without fallback", async () => {
    calls.request.mockRejectedValue(new Error("offline"))
    await expect(capabilities.getSelectedDurableTurnSupport(scope)).rejects.toThrow("offline")
  })
  it("checks cancellation before and after pinned discovery", async () => {
    const controller = new AbortController()
    controller.abort()
    await expect(capabilities.getSelectedDurableTurnSupport(scope, controller.signal)).rejects.toThrow()
    expect(calls.request).not.toHaveBeenCalled()
    const later = new AbortController()
    calls.request.mockImplementation(async () => { later.abort(); return spec() })
    await expect(capabilities.getSelectedDurableTurnSupport(scope, later.signal)).rejects.toThrow()
  })
})
