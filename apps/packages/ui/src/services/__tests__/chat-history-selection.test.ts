import Dexie from "dexie"
import { beforeEach, describe, expect, it, vi } from "vitest"
const calls = vi.hoisted(() => ({
  capture: vi.fn(),
  spec: vi.fn(),
  create: vi.fn(),
  getSettings: vi.fn(),
  detail: vi.fn(),
  updateSettings: vi.fn(),
  confirm: vi.fn(),
  append: vi.fn(),
  pending: vi.fn(),
  ack: vi.fn(),
  reject: vi.fn(),
  dispatched: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getOpenAPISpec: calls.spec,
    createChat: calls.create,
    getChat: calls.detail,
    getChatSettings: calls.getSettings,
    updateChatSettings: calls.updateSettings,
    captureHistorySelection: calls.capture,
    confirmHistoryProjection: calls.confirm,
    addChatMessage: calls.append
  }
}))
vi.mock("@/db/dexie/history-selection", async (importOriginal) => ({
  ...(await importOriginal<any>()),
  savePendingHistoryConfirmation: calls.pending,
  acknowledgeHistoryConfirmation: calls.ack,
  rejectPendingHistoryConfirmation: calls.reject,
  markPendingHistoryConfirmationDispatched: calls.dispatched
}))
vi.mock("@/db/dexie/helpers", () => ({ generateID: () => "new-id" }))
import * as service from "../chat-history-selection"
import { db } from "@/db/dexie/schema"
import type { HistorySelectionCaptureV1 } from "@/types/history-selection"
import { selectionDigest } from "@/utils/history-selection"
const owner = () => ({
  kind: "native" as const,
  conversation_id: "chat",
  request_scope: {
    config: {
      serverUrl: "https://server.test",
      authMode: "multi-user" as const
    },
    userId: "alice"
  },
  validate_lease: () => true
})
const view = {
  owner_key: "native-key",
  conversation_id: "chat",
  view_session_id: "view",
  cursor: { kind: "empty" as const },
  interpretation: { kind: "parent_graph_v1" as const },
  selection_revision: 1
}
const capture = () => ({
  status: "captured",
  snapshot: {
    version: 1,
    owner_key: "native-key",
    conversation_id: "chat",
    fences: { conversation: "1", history: "1", settings: "1" },
    nodes: [],
    source_digest: "source",
    interpretation_status: { kind: "parent_graph_v1" },
    storage_context_digest: "storage"
  },
  rows: [],
  selected_content: [],
  view,
  purpose: "send",
  storage_context_digest: "storage"
})
beforeEach(() => {
  vi.clearAllMocks()
  calls.spec.mockReset().mockResolvedValue(null)
  calls.pending.mockResolvedValue("view")
  calls.capture.mockResolvedValue(capture())
})

it.each(["capture", "confirm", "admit", "settle"] as const)(
  "rechecks an account-local owner lease when a held %s transaction starts",
  async (operation) => {
    let current = true
    const local = {
      kind: "local" as const,
      profile_id: "profile",
      owner_key: view.owner_key,
      conversation_id: view.conversation_id,
      validate_lease: () => current
    }
    const read = vi.spyOn(db.userSettings, "get").mockRejectedValue(new Error("private_read_started"))
    // Use the real local transaction callback; only pause its storage boundary.
    vi.spyOn(db, "transaction").mockImplementationOnce((_mode, _tables, run) => Dexie.Promise.resolve().then(async () => {
      current = false
      if (typeof run !== "function") throw new Error("Expected transaction scope fixture")
      return Reflect.apply(run, undefined, [{ abort() {} }])
    }))
    const scope = { profile_id: "profile", client_session_id: "session" }
    const intent = {
      version: 1 as const,
      projection_id: "projection",
      owner_key: view.owner_key,
      conversation_id: view.conversation_id,
      source_digest: "source",
      fences: { conversation: "1", history: "1", settings: "1" },
      source_members: [],
      ordered_path_ids: [],
      cursor: view.cursor,
      selection_revision: view.selection_revision
    }
    const input = { id: "input", history_id: "chat", role: "user", name: "User", content: "Input", createdAt: 1 }
    const selection = service.finalizeHistorySelection(
      local,
      capture() as HistorySelectionCaptureV1,
      service.prepareHistoryContext({}, () => true),
      view
    )
    const admission = {
      version: 1 as const,
      owner_key: view.owner_key,
      conversation_id: view.conversation_id,
      input_message_id: "input",
      input_message_revision: "1",
      selection_digest: "selection"
    }
    const pending = operation === "capture"
      ? service.captureHistorySnapshot(local, view, "send")
      : operation === "confirm"
        ? service.confirmLegacyHistoryProjection(local, scope, intent, view)
        : operation === "admit"
          ? service.appendSelectedUser(local, selection, input)
          : service.settleAcceptedAssistant(local, admission, { ...input, role: "assistant" })
    await expect(pending).rejects.toMatchObject({ code: "request_config_scope_changed" })
    expect(read).not.toHaveBeenCalled()
  }
)
describe("native completion capture capability", () => {
  it("accepts explicit saved context row support on a send capture", async () => {
    calls.capture.mockResolvedValue({
      ...capture(),
      native_completion_v1: {
        policy: "selected_history_v1",
        supported: true,
        saved_context_rows_supported: true,
        storage_context_digest: "storage"
      }
    })
    const result = await service.captureHistorySnapshot(owner(), view, "send")
    if (result.status !== "captured") throw Error(result.status)
    expect(result.native_completion_v1?.saved_context_rows_supported).toBe(true)
  })
  it.each([true, false, undefined])(
    "preserves original owner capability %s without writes",
    async (supported) => {
      const native = owner()
      const response = capture()
      calls.capture.mockResolvedValue(
        supported === undefined
          ? response
          : {
              ...response,
              native_completion_v1: {
                policy: "selected_history_v1",
                supported,
                storage_context_digest: "storage"
              }
            }
      )
      const result = await service.captureHistorySnapshot(native, view, "send")
      if (result.status !== "captured") throw Error(result.status)
      expect(result.native_completion_v1?.supported).toBe(supported)
      expect(calls.capture).toHaveBeenCalledWith(
        "chat",
        { view, purpose: "send" },
        expect.objectContaining({
          includeNativeCompletion: true,
          requestScope: native.request_scope
        })
      )
      expect(calls.append).not.toHaveBeenCalled()
    }
  )
  it.each([
    "wrong-policy",
    "coerced",
    "coerced-saved-context",
    "foreign-context",
    "extra",
    "null",
    "foreign-owner",
    "foreign-view"
  ])("rejects %s capability before writes", async (kind) => {
    const capability: Record<string, unknown> = {
      policy: "selected_history_v1",
      supported: true,
      storage_context_digest: "storage"
    }
    const response = {
      ...capture(),
      native_completion_v1: capability as unknown
    }
    if (kind === "wrong-policy") capability.policy = "future_v2"
    if (kind === "coerced") capability.supported = "true"
    if (kind === "coerced-saved-context") capability.saved_context_rows_supported = "true"
    if (kind === "foreign-context") capability.storage_context_digest = "other"
    if (kind === "extra") capability.owner_override = "foreign"
    if (kind === "null") response.native_completion_v1 = null
    if (kind === "foreign-owner") response.snapshot.owner_key = "foreign"
    if (kind === "foreign-view")
      response.view = { ...view, selection_revision: 2 }
    calls.capture.mockResolvedValue(response)
    await expect(
      service.captureHistorySnapshot(owner(), view, "send")
    ).rejects.toThrow()
    expect(calls.append).not.toHaveBeenCalled()
  })
  it("does not request completion eligibility for a fork capture", async () => {
    calls.capture.mockResolvedValue({ ...capture(), purpose: "fork" })
    await service.captureHistorySnapshot(owner(), view, "fork")
    expect(
      calls.capture.mock.calls[0][2].includeNativeCompletion
    ).toBeUndefined()
  })
  it("rejects an unsolicited completion capability on a fork", async () => {
    calls.capture.mockResolvedValue({
      ...capture(),
      purpose: "fork",
      native_completion_v1: {
        policy: "selected_history_v1",
        supported: true,
        storage_context_digest: "storage"
      }
    })
    await expect(
      service.captureHistorySnapshot(owner(), view, "fork")
    ).rejects.toThrow()
  })
})

describe("history owner service", () => {
  it("requires an explicit scoped Regenerate acknowledgement after an ordinary capture", async () => {
    const native = owner()
    await service.captureHistorySnapshot(native, view, "send")
    calls.capture.mockResolvedValueOnce(capture())
    await expect(service.captureHistorySnapshot(
      native, view, "send", undefined, "tldw_history_existing_input_v1"
    )).rejects.toMatchObject({ code: "unsupported_history_capability" })
    expect(calls.capture.mock.calls[1][1]).toEqual({
      view,
      purpose: "send",
      required_capability: "tldw_history_existing_input_v1"
    })
    expect(calls.capture.mock.calls[1][2]).toMatchObject({ requestScope: native.request_scope })
    expect(calls.append).not.toHaveBeenCalled()
  })

  it("refuses old-server and wrong Regenerate acknowledgements, then probes a reopened owner", async () => {
    const native = owner()
    calls.capture.mockRejectedValueOnce({ status: 422 })
    await expect(service.captureHistorySnapshot(
      native, view, "send", undefined, "tldw_history_existing_input_v1"
    )).rejects.toMatchObject({ code: "unsupported_history_capability" })
    calls.capture.mockResolvedValueOnce({
      ...capture(), acknowledged_capability: "different_capability"
    })
    await expect(service.captureHistorySnapshot(
      native, view, "send", undefined, "tldw_history_existing_input_v1"
    )).rejects.toMatchObject({ code: "unsupported_history_capability" })
    calls.capture.mockResolvedValueOnce({
      ...capture(), acknowledged_capability: "tldw_history_existing_input_v1"
    })
    expect((await service.captureHistorySnapshot(
      native, view, "send", undefined, "tldw_history_existing_input_v1"
    )).status).toBe("captured")
    const reopened = owner()
    calls.capture.mockResolvedValueOnce(capture())
    await expect(service.captureHistorySnapshot(
      reopened, view, "send", undefined, "tldw_history_existing_input_v1"
    )).rejects.toMatchObject({ code: "unsupported_history_capability" })
  })

  it("accepts a bound non-ready opt-in response without claiming a captured path", async () => {
    const response = capture() as Record<string, unknown>
    delete response.rows
    delete response.selected_content
    delete response.purpose
    delete response.storage_context_digest
    response.status = "legacy_review_required"
    response.code = "legacy_review_required"
    response.acknowledged_capability = "tldw_history_existing_input_v1"
    calls.capture.mockResolvedValueOnce(response)
    const result = await service.captureHistorySnapshot(
      owner(), view, "send", undefined, "tldw_history_existing_input_v1"
    )
    expect(result.status).toBe("legacy_review_required")
    expect(calls.append).not.toHaveBeenCalled()
  })

  it("settles only through the same owner that acknowledged Regenerate", async () => {
    const native = owner()
    const chosen = {
      version: 1, owner_key: view.owner_key, conversation_id: view.conversation_id,
      interpretation: view.interpretation,
      cursor: { kind: "after_message", message_id: "question" },
      selection_revision: 1, purpose: "send",
      messages: [{ id: "question", revision: "question-revision" }],
      fences: capture().snapshot.fences,
      storage_context_digest: "storage", request_context_digest: "prepared"
    } as unknown as Omit<Parameters<typeof service.settleSelectedExistingInput>[1], "selection_digest"> & { selection_digest: string }
    chosen.selection_digest = selectionDigest(chosen)
    const reply: Parameters<typeof service.settleSelectedExistingInput>[2] = {
      id: "alternative", history_id: "chat", role: "assistant",
      name: "Assistant", content: "new answer", createdAt: 1,
      parent_message_id: "question"
    }
    await service.captureHistorySnapshot(native, view, "send")
    await expect(service.settleSelectedExistingInput(native, chosen, reply))
      .rejects.toMatchObject({ code: "unsupported_history_capability" })
    expect(calls.append).not.toHaveBeenCalled()
    calls.capture.mockResolvedValueOnce({
      ...capture(), acknowledged_capability: "tldw_history_existing_input_v1"
    })
    await service.captureHistorySnapshot(native, view, "send", undefined,
      "tldw_history_existing_input_v1")
    calls.append.mockResolvedValueOnce({ id: "alternative" })
    await expect(service.settleSelectedExistingInput(native, chosen, reply))
      .resolves.toHaveProperty("id", "alternative")
    expect(calls.append).toHaveBeenCalledWith("chat", {
      id: "alternative", role: "assistant", content: "new answer",
      parent_message_id: "question", tldw_history_existing_input_v1: chosen
    }, expect.objectContaining({ requestScope: native.request_scope }))
    await expect(service.settleSelectedExistingInput(owner(), chosen, reply))
      .rejects.toMatchObject({ code: "unsupported_history_capability" })
    expect(calls.append).toHaveBeenCalledTimes(1)

    const reopened = owner()
    calls.capture.mockResolvedValueOnce({
      status: "legacy_review_required", code: "legacy_review_required",
      acknowledged_capability: "tldw_history_existing_input_v1",
      snapshot: { ...capture().snapshot, interpretation_status: { kind: "legacy_review_required" } },
      view
    })
    const probe = await service.captureHistorySnapshot(
      reopened, view, "send", undefined, "tldw_history_existing_input_v1"
    )
    expect(probe.status).toBe("legacy_review_required")
    calls.append.mockResolvedValueOnce({ id: "alternative" })
    await expect(service.settleSelectedExistingInput(reopened, chosen, reply))
      .resolves.toHaveProperty("id", "alternative")
    expect(calls.append.mock.calls[1][1].tldw_history_existing_input_v1).toEqual(chosen)
  })

  it("returns capture before composition and freezes the exact explicit payload", async () => {
    const native = owner()
    const captured = await service.captureHistorySnapshot(native, view, "send")
    if (captured.status !== "captured") throw Error(captured.status)
    const payload = { messages: [{ content: "new input" }], model: "chosen" }
    const prepared = service.prepareHistoryContext(payload, () => true)
    payload.messages[0].content = "mutated"
    const finalized = service.finalizeHistorySelection(
      native,
      captured,
      prepared,
      view
    )
    expect((prepared.payload as any).messages[0].content).toBe("new input")
    expect(Object.isFrozen(prepared.payload)).toBe(true)
    expect(finalized.selection_digest).toBe(selectionDigest(finalized))
    expect(calls.append).not.toHaveBeenCalled()
  })
  it.each(["old", "content", "owner", "view", "rows"])(
    "rejects malformed/mismatched %s responses",
    async (kind) => {
      const response: any = capture()
      if (kind === "old") response.snapshot.version = 0
      if (kind === "content")
        response.selected_content = [
          { id: "invented", revision: "x", message: "x", images: [] }
        ]
      if (kind === "owner") response.snapshot.owner_key = "different"
      if (kind === "view") response.view = { ...view, selection_revision: 3 }
      if (kind === "rows") response.rows = [{ id: "invented", revision: "x" }]
      calls.capture.mockResolvedValue(response)
      await expect(
        service.captureHistorySnapshot(owner(), view, "send")
      ).rejects.toThrow()
      expect(calls.append).not.toHaveBeenCalled()
    }
  )
  it.each(["captured", "legacy_review_required"])(
    "checks lease after %s response",
    async (status) => {
      const native = owner()
      let current = true
      native.validate_lease = () => current
      const response: any = capture()
      if (status !== "captured") {
        delete response.rows
        delete response.selected_content
        delete response.purpose
        delete response.storage_context_digest
        response.status = status
        response.code = status
      }
      calls.capture.mockImplementation(async () => {
        current = false
        return response
      })
      await expect(
        service.captureHistorySnapshot(native, view, "send")
      ).rejects.toMatchObject({ code: "request_config_scope_changed" })
    }
  )
  it("rejects navigation and changed prepared payload before finalization", async () => {
    const native = owner()
    const captured = await service.captureHistorySnapshot(native, view, "send")
    if (captured.status !== "captured") throw Error(captured.status)
    const prepared = service.prepareHistoryContext(
      { model: "chosen" },
      () => true
    )
    expect(() =>
      service.finalizeHistorySelection(native, captured, prepared, {
        ...view,
        selection_revision: 2
      })
    ).toThrow("stale_selection")
    expect(() =>
      service.finalizeHistorySelection(
        native,
        captured,
        { ...prepared, payload: { model: "other" } },
        view
      )
    ).toThrow("request_context_mismatch")
  })
  it("requires capability handshake and rejects loss of multiple images before append", async () => {
    const native = owner()
    const message = {
      id: "u",
      history_id: "chat",
      role: "user",
      name: "You",
      content: "new",
      images: ["data:image/png;base64,YQ==", "data:image/png;base64,Yg=="],
      createdAt: 1
    }
    await expect(
      service.appendSelectedUser(native, {} as any, message)
    ).rejects.toMatchObject({ code: "unsupported_history_capability" })
    const captured = await service.captureHistorySnapshot(native, view, "send")
    if (captured.status !== "captured") throw Error(captured.status)
    const selected = service.finalizeHistorySelection(
      native,
      captured,
      service.prepareHistoryContext({ model: "m" }, () => true),
      view
    )
    await expect(
      service.appendSelectedUser(native, selected, message)
    ).rejects.toMatchObject({ code: "unsupported_message_payload" })
    expect(calls.append).not.toHaveBeenCalled()
  })
  it("preserves opaque native input revision and sends only an admission reference for settlement", async () => {
    const native = owner()
    const captured = await service.captureHistorySnapshot(native, view, "send")
    if (captured.status !== "captured") throw Error(captured.status)
    const selected = service.finalizeHistorySelection(
      native,
      captured,
      service.prepareHistoryContext({ model: "m" }, () => true),
      view
    )
    const admission = {
      version: 1,
      owner_key: view.owner_key,
      conversation_id: "chat",
      input_message_id: "u",
      input_message_revision: "native-row-version-1",
      selection_digest: selected.selection_digest,
      messages: [],
      originating_selection_revision: 1
    }
    calls.append.mockResolvedValueOnce({
      id: "u",
      tldw_history_admission_v1: admission
    })
    const accepted = await service.appendSelectedUser(native, selected, {
      id: "u",
      history_id: "chat",
      role: "user",
      name: "You",
      content: "hello",
      createdAt: 1
    })
    calls.append.mockResolvedValueOnce({ id: "reply" })
    await service.settleAcceptedAssistant(native, accepted, {
      id: "reply",
      history_id: "chat",
      role: "assistant",
      name: "Assistant",
      content: "answer",
      createdAt: 1
    })
    expect(calls.append.mock.calls[1][1].tldw_history_admission_v1).toEqual({
      version: 1,
      owner_key: view.owner_key,
      conversation_id: "chat",
      input_message_id: "u",
      input_message_revision: "native-row-version-1",
      selection_digest: selected.selection_digest
    })
  })
  it("persists pending projection before dispatch and bookmark only after acknowledgement", async () => {
    const native = owner()
    await service.captureHistorySnapshot(native, view, "send")
    const confirmation = {
      version: 1 as const,
      owner_key: "native-key",
      conversation_id: "chat",
      projection_id: "p",
      source_digest: "source",
      fences: capture().snapshot.fences,
      source_members: [],
      ordered_path_ids: [],
      cursor: view.cursor,
      selection_revision: 1
    }
    calls.confirm.mockImplementation(async () => {
      expect(calls.pending).toHaveBeenCalled()
      expect(calls.ack).not.toHaveBeenCalled()
      return {
        ...confirmation,
        projection_digest: "digest",
        created_at: "date"
      }
    })
    await service.confirmLegacyHistoryProjection(
      native,
      { profile_id: "profile", client_session_id: "session" },
      confirmation,
      view
    )
    expect(calls.ack).toHaveBeenCalledOnce()
  })
})

describe("lossless native message capability", () => {
  it("does not invent an ignored generic metadata field", () => {
    expect(() =>
      service.nativeHistoryMessagePayload({
        id: "u",
        history_id: "chat",
        role: "user",
        name: "You",
        content: "hello",
        createdAt: 1,
        metadataExtra: { tool_call_id: "tool" }
      })
    ).toThrow("unsupported_message_payload")
  })
  it("represents image-only input without an invalid empty content string", () => {
    expect(
      service.nativeHistoryMessagePayload({
        id: "u",
        history_id: "chat",
        role: "user",
        name: "You",
        content: "",
        images: [
          "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aJp0AAAAASUVORK5CYII="
        ],
        createdAt: 1
      })
    ).not.toHaveProperty("content")
  })
  it("rejects empty input before owner append", () => {
    expect(() =>
      service.nativeHistoryMessagePayload({
        id: "u",
        history_id: "chat",
        role: "user",
        name: "You",
        content: "",
        createdAt: 1
      })
    ).toThrow("unsupported_message_payload")
  })
})

it("temporary/unavailable owners cannot bootstrap storage or dispatch", async () => {
  await expect(
    service.captureHistorySnapshot(
      { kind: "unavailable", code: "temporary_owner_unavailable" },
      view,
      "send"
    )
  ).rejects.toMatchObject({ code: "temporary_owner_unavailable" })
  expect(calls.capture).not.toHaveBeenCalled()
  expect(calls.pending).not.toHaveBeenCalled()
  expect(calls.append).not.toHaveBeenCalled()
})

it("rejects unsupported image bytes and a declared MIME that would change at persistence", () => {
  const base = {
    id: "u",
    history_id: "chat",
    role: "user",
    name: "You",
    content: "image",
    createdAt: 1
  }
  expect(() =>
    service.nativeHistoryMessagePayload({
      ...base,
      images: ["data:image/png;base64,YQ=="]
    })
  ).toThrow("unsupported_message_payload")
  const png =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aJp0AAAAASUVORK5CYII="
  expect(() =>
    service.nativeHistoryMessagePayload({
      ...base,
      images: [`data:image/jpeg;base64,${png}`]
    })
  ).toThrow("unsupported_message_payload")
  expect(
    service.nativeHistoryMessagePayload({
      ...base,
      images: [`data:image/png;base64,${png}`]
    })
  ).toHaveProperty("image_base64", `data:image/png;base64,${png}`)
})

it("retains the accepted native intent if the mutable caller row changes during append", async () => {
  const native = owner()
  const captured = await service.captureHistorySnapshot(native, view, "send")
  if (captured.status !== "captured") throw Error(captured.status)
  const chosen = service.finalizeHistorySelection(
    native,
    captured,
    service.prepareHistoryContext({ model: "m" }, () => true),
    view
  )
  const input = {
    id: "u",
    history_id: "chat",
    role: "user",
    name: "You",
    content: "hello",
    createdAt: 1
  }
  const admission = {
    version: 1 as const,
    owner_key: view.owner_key,
    conversation_id: "chat",
    input_message_id: "u",
    input_message_revision: "1",
    selection_digest: chosen.selection_digest,
    messages: [],
    originating_selection_revision: 1
  }
  calls.append.mockImplementation(async () => {
    input.id = "changed"
    return { id: "u", tldw_history_admission_v1: admission }
  })
  await expect(
    service.appendSelectedUser(native, chosen, input)
  ).resolves.toEqual(admission)
})

it("does not settle through a bound owner that has not proved the versioned endpoint", async () => {
  const native = { ...owner(), owner_key: "native-key" }
  const reference = {
    version: 1 as const,
    owner_key: "native-key",
    conversation_id: "chat",
    input_message_id: "u",
    input_message_revision: "1",
    selection_digest: "digest"
  }
  calls.append.mockResolvedValue({ id: "reply" })
  await expect(
    service.settleAcceptedAssistant(native, reference, {
      id: "reply",
      history_id: "chat",
      role: "assistant",
      name: "Assistant",
      content: "reply",
      createdAt: 1
    })
  ).rejects.toMatchObject({ code: "unsupported_history_capability" })
  expect(calls.append).not.toHaveBeenCalled()
})

it("normalizes singular images and empty placeholders before generic native preflight", () => {
  const image =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aJp0AAAAASUVORK5CYII="
  expect(
    service.nativeHistoryMessagePayload({
      id: "u",
      history_id: "chat",
      role: "user",
      name: "You",
      content: "hello",
      createdAt: 1,
      image,
      images: [""]
    })
  ).toHaveProperty("image_base64", image)
})

it("retains a proved capability across later non-ready source drift but does not bootstrap writes from failure alone", async () => {
  const native = owner()
  await service.captureHistorySnapshot(native, view, "send")
  calls.capture.mockResolvedValue({
    status: "stale_selection",
    code: "stale_projection",
    snapshot: capture().snapshot,
    view
  })
  expect(
    (await service.captureHistorySnapshot(native, view, "send")).status
  ).toBe("stale_selection")
  const reference = {
    version: 1 as const,
    owner_key: "native-key",
    conversation_id: "chat",
    input_message_id: "u",
    input_message_revision: "1",
    selection_digest: "digest"
  }
  const result = {
    id: "reply",
    history_id: "chat",
    role: "assistant",
    name: "Assistant",
    content: "reply",
    createdAt: 1
  }
  calls.append.mockResolvedValue({ id: "reply" })
  await expect(
    service.settleAcceptedAssistant(native, reference, result)
  ).resolves.toHaveProperty("id", "reply")
  const reopened = owner()
  await service.captureHistorySnapshot(reopened, view, "send")
  await expect(
    service.settleAcceptedAssistant(reopened, reference, result)
  ).rejects.toMatchObject({ code: "unsupported_history_capability" })
  expect(calls.append).toHaveBeenCalledTimes(1)
})

it.each([
  { messageType: "tool" },
  { reasoning_time_taken: 0 },
  { reasoning_time_taken: 12 },
  { modelName: "model" },
  { modelImage: "https://image.test/model.png" }
])(
  "rejects metadata the generic native route cannot retain: %j",
  (metadata) => {
    expect(() =>
      service.nativeHistoryMessagePayload({
        id: "reply",
        history_id: "chat",
        name: "Assistant",
        role: "assistant",
        content: "Reply",
        createdAt: 1,
        ...metadata
      })
    ).toThrow("unsupported_message_payload")
  }
)
it("clears pending when the lease expires after persistence but before dispatch", async () => {
  const native = owner()
  await service.captureHistorySnapshot(native, view, "send")
  calls.pending.mockImplementationOnce(async () => {
    native.validate_lease = () => false
    return "view"
  })
  const intent = {
    version: 1 as const,
    owner_key: view.owner_key,
    conversation_id: "chat",
    projection_id: "p",
    source_digest: "source",
    fences: capture().snapshot.fences,
    source_members: [],
    ordered_path_ids: [],
    cursor: view.cursor,
    selection_revision: 1
  }
  await expect(
    service.confirmLegacyHistoryProjection(
      native,
      { profile_id: "profile", client_session_id: "session" },
      intent,
      view
    )
  ).rejects.toMatchObject({ code: "request_config_scope_changed" })
  expect(calls.confirm).not.toHaveBeenCalled()
  expect(calls.reject).toHaveBeenCalledWith(
    { profile_id: "profile", client_session_id: "session" },
    view,
    intent,
    { onlyIfUndispatched: true }
  )
})

it.each(["lease", "parse", "ack"])(
  "retains pending when post-dispatch %s validation fails",
  async (failure) => {
    const native = owner()
    await service.captureHistorySnapshot(native, view, "send")
    const intent = {
      version: 1 as const,
      owner_key: view.owner_key,
      conversation_id: "chat",
      projection_id: "p",
      source_digest: "source",
      fences: capture().snapshot.fences,
      source_members: [],
      ordered_path_ids: [],
      cursor: view.cursor,
      selection_revision: 1
    }
    calls.confirm.mockImplementationOnce(async () => {
      if (failure === "lease") native.validate_lease = () => false
      return failure === "parse"
        ? {}
        : { ...intent, projection_digest: "digest", created_at: "now" }
    })
    if (failure === "ack")
      calls.ack.mockRejectedValueOnce(new Error("storage failed"))
    await expect(
      service.confirmLegacyHistoryProjection(
        native,
        { profile_id: "profile", client_session_id: "session" },
        intent,
        view
      )
    ).rejects.toThrow()
    expect(calls.confirm).toHaveBeenCalledOnce()
    expect(calls.reject).not.toHaveBeenCalled()
  }
)
it("normalizes absent empty display defaults on the generic native route", () => {
  expect(
    service.nativeHistoryMessagePayload({
      id: "reply",
      history_id: "chat",
      name: "Assistant",
      role: "assistant",
      content: "Reply",
      createdAt: 1,
      messageType: "",
      modelName: "",
      modelImage: ""
    })
  ).toEqual({ id: "reply", role: "assistant", content: "Reply" })
})

const plainCapture = () => ({...capture(), purpose: "fork", snapshot: {...capture().snapshot,
  native_fork_context: {policy: "plain_v1", supported: true, storage_context_digest: "storage"}}})
const nativeRequest = async (native = owner()) => {
  calls.capture.mockResolvedValue(plainCapture())
  const input = await service.captureNativeForkSelection(native, view)
  const value = {operation_id: "fork-op", owner_key: "native-key", destination_owner_key: "native-key", input}
  const {historyDigest} = await import("@/db/dexie/history-selection")
  return {native, request: {...value, request_digest: historyDigest(value)}}
}
it.each([undefined, {policy: "plain_v1", supported: false, storage_context_digest: "storage"},
  {policy: "plain_v1", supported: true, storage_context_digest: "other"}])("requires affirmative same-context native fork proof %j", async proof => {
  calls.capture.mockResolvedValue({...plainCapture(), snapshot: {...capture().snapshot, native_fork_context: proof}})
  await expect(service.captureNativeForkSelection(owner(), view)).rejects.toThrow("native_fork_context_unsupported")
})
it("revalidates frozen native selection before dispatch and passes original lease/workspace", async () => {
  const native = {...owner(), scope: {type: "workspace" as const, workspaceId: "original"}}
  const {request} = await nativeRequest(native)
  const prepared = await service.prepareNativeFork(native, request)
  calls.create.mockResolvedValue({id: "child"})
  const candidate = vi.fn()
  expect(await service.commitNativeFork(prepared, candidate)).toEqual({state: "legacy_completed", operation_id: "fork-op", owner_key: "native-key", child_id: "child"})
  expect(calls.create).toHaveBeenCalledWith(expect.objectContaining({character_id: null, assistant_kind: null, assistant_id: null, persona_memory_mode: null}),
    expect.objectContaining({requestScope: native.request_scope, scope: native.scope}))
  expect(candidate).toHaveBeenCalledWith("child")
  await expect(service.commitNativeFork(prepared, candidate)).rejects.toThrow("fork_preparation_consumed")
})
it("creates a native branch that names its parent chat and the message it starts from (CM-12)", async () => {
  const native = owner()
  const rows = [
    {id: "u", revision: "1", parent_id: null, role: "user", settled: true},
    {id: "a", revision: "1", parent_id: "u", role: "assistant", settled: true}
  ]
  const selectedView = {...view, cursor: {kind: "after_message" as const, message_id: "a"}}
  calls.capture.mockResolvedValue({...plainCapture(), rows,
    selected_content: [{id: "u", revision: "1", message: "Question", images: []}, {id: "a", revision: "1", message: "Answer", images: []}],
    snapshot: {...plainCapture().snapshot, nodes: rows}, view: selectedView})
  const input = await service.captureNativeForkSelection(native, selectedView)
  const value = {operation_id: "lineage-op", owner_key: "native-key", destination_owner_key: "native-key", input}
  const {historyDigest} = await import("@/db/dexie/history-selection")
  const prepared = await service.prepareNativeFork(native, {...value, request_digest: historyDigest(value)})
  calls.create.mockResolvedValue({id: "child"})
  calls.append
    .mockResolvedValueOnce({id: "child-u", conversation_id: "child", parent_message_id: null, sender: "user"})
    .mockResolvedValueOnce({id: "child-a", conversation_id: "child", parent_message_id: "child-u", sender: "assistant"})
  expect(await service.commitNativeFork(prepared, vi.fn(), {title: "Trip plan — branch at message 2"}))
    .toMatchObject({state: "legacy_completed", child_id: "child"})
  expect(calls.create).toHaveBeenCalledWith(expect.objectContaining({
    title: "Trip plan — branch at message 2",
    parent_conversation_id: "chat",
    forked_from_message_id: "a",
    character_id: null
  }), expect.anything())
})
it("rejects changed context before any native write", async () => {
  const {native, request} = await nativeRequest()
  calls.capture.mockResolvedValue({...plainCapture(), snapshot: {...plainCapture().snapshot, fences: {conversation: "changed", history: "1", settings: "1"}}})
  await expect(service.prepareNativeFork(native, request)).rejects.toThrow("stale_selection")
  expect(calls.create).not.toHaveBeenCalled()
})
it.each(["response lost", "AbortError"])("uncertain native create never dispatches another copy (%s)", async reason => {
  const {native, request} = await nativeRequest()
  const prepared = await service.prepareNativeFork(native, request)
  calls.create.mockRejectedValue(new Error(reason))
  expect(await service.commitNativeFork(prepared, vi.fn())).toMatchObject({state: "unknown", owner_key: "native-key", operation_id: "fork-op"})
  expect(calls.create).toHaveBeenCalledTimes(1)
  expect(calls.append).not.toHaveBeenCalled()
})
it("records candidate before copying and uses only acknowledged child IDs as parents", async () => {
  const native = owner()
  const rows = [{id: "u", revision: "1", parent_id: null, role: "user", settled: true},
    {id: "a", revision: "1", parent_id: "u", role: "assistant", settled: true}]
  const selectedView = {...view, cursor: {kind: "after_message" as const, message_id: "a"}}
  calls.capture.mockResolvedValue({...plainCapture(), rows, selected_content: rows.map(row => ({id: row.id, revision: row.revision, message: "  exact  ", images: []})),
    snapshot: {...plainCapture().snapshot, nodes: rows}, view: selectedView})
  const input = await service.captureNativeForkSelection(native, selectedView)
  const value = {operation_id: "fork-op", owner_key: "native-key", destination_owner_key: "native-key", input}
  const {historyDigest} = await import("@/db/dexie/history-selection")
  const prepared = await service.prepareNativeFork(native, {...value, request_digest: historyDigest(value)})
  calls.create.mockResolvedValue({id: "child"})
  const candidate = vi.fn()
  calls.append.mockImplementationOnce(async (_cid, payload) => {
    expect(candidate).toHaveBeenCalledWith("child")
    expect(payload).toMatchObject({content: "  exact  ", parent_message_id: null})
    return {id: "child-u", conversation_id: "child", parent_message_id: null, sender: "user"}
  }).mockRejectedValueOnce(new Error("second row lost"))
  expect(await service.commitNativeFork(prepared, candidate)).toMatchObject({state: "partial", candidate_child_id: "child"})
  expect(calls.append.mock.calls[1][1]).toMatchObject({content: "  exact  ", parent_message_id: "child-u"})
  expect(calls.create).toHaveBeenCalledTimes(1)
})
it("fork child settings read/update retain scoped owner and validate response without any browser cache", async () => {
  const native = {...owner(), scope: {type: "workspace" as const, workspaceId: "original"}}
  await service.captureHistorySnapshot(native, view, "send")
  calls.getSettings.mockResolvedValue({conversation_id: "chat", settings: {authorNote: "current server settings"}})
  expect(await service.readNativeForkSettings(native)).toMatchObject({authorNote: "current server settings"})
  const patch = {authorNote: "explicit edit"}
  calls.updateSettings.mockResolvedValue({conversation_id: "chat", settings: patch})
  expect(await service.updateNativeForkSettings(native, patch)).toMatchObject(patch)
  expect(calls.updateSettings).toHaveBeenCalledWith("chat", patch, expect.objectContaining({requestScope: native.request_scope, scope: native.scope}))
  calls.getSettings.mockResolvedValue({conversation_id: "other", settings: patch})
  await expect(service.readNativeForkSettings(native)).rejects.toThrow("fork_settings_owner_mismatch")
})
it("scope loss while fork settings read is held discards its result", async () => {
  let valid = true
  const native = {...owner(), validate_lease: () => valid}
  await service.captureHistorySnapshot(native, view, "send")
  let resolve!: (value: any) => void
  calls.getSettings.mockImplementation(() => new Promise(done => {resolve = done}))
  const pending = service.readNativeForkSettings(native)
  await vi.waitFor(() => expect(calls.getSettings).toHaveBeenCalledTimes(1))
  valid = false
  resolve({conversation_id: "chat", settings: {authorNote: "stale"}})
  await expect(pending).rejects.toThrow("request_config_scope_changed")
})
it("abort during pending creation retains a late acknowledged candidate and sends no rows", async () => {
  const {native, request} = await nativeRequest()
  const abort = new AbortController()
  const prepared = await service.prepareNativeFork(native, request, {signal: abort.signal})
  let resolve!: (child: any) => void
  calls.create.mockImplementation(() => new Promise(done => {resolve = done}))
  const candidate = vi.fn()
  const pending = service.commitNativeFork(prepared, candidate)
  await vi.waitFor(() => expect(calls.create).toHaveBeenCalledTimes(1))
  abort.abort()
  resolve({id: "late-child"})
  expect(await pending).toMatchObject({state: "partial", candidate_child_id: "late-child"})
  expect(candidate).toHaveBeenCalledWith("late-child")
  expect(calls.create).toHaveBeenCalledTimes(1)
  expect(calls.append).not.toHaveBeenCalled()
})
it("invalidated owner before native dispatch rejects without creating a child", async () => {
  let valid = true
  const {native, request} = await nativeRequest({...owner(), validate_lease: () => valid})
  const prepared = await service.prepareNativeFork(native, request)
  valid = false
  expect(await service.commitNativeFork(prepared, vi.fn())).toMatchObject({state: "rejected", code: "request_config_scope_changed"})
  expect(calls.create).not.toHaveBeenCalled()
})
it.each(["", "   "])("rejects unrepresentable blank row %j before first write", async text => {
  const row = {id: "u", revision: "1", parent_id: null, role: "user", settled: true}
  const selectedView = {...view, cursor: {kind: "after_message" as const, message_id: "u"}}
  calls.capture.mockResolvedValue({...plainCapture(), rows: [row], selected_content: [{id: "u", revision: "1", message: text, images: []}],
    snapshot: {...plainCapture().snapshot, nodes: [row]}, view: selectedView})
  await expect(service.captureNativeForkSelection(owner(), selectedView)).rejects.toThrow("unsupported_message_payload")
  expect(calls.create).not.toHaveBeenCalled()
})
it("prepared native dispatch retains original scoped authorization and workspace objects", async () => {
  const native = {...owner(), scope: {type: "workspace" as const, workspaceId: "original"}}
  const {request} = await nativeRequest(native)
  const prepared = await service.prepareNativeFork(native, request)
  native.scope.workspaceId = "ambient-change"
  native.request_scope.config.serverUrl = "https://other.test"
  calls.create.mockResolvedValue({id: "child"})
  expect(await service.commitNativeFork(prepared, vi.fn())).toMatchObject({state: "legacy_completed"})
  expect(calls.create.mock.calls[0][1]).toMatchObject({scope: {type: "workspace", workspaceId: "original"}, requestScope: {config: {serverUrl: "https://server.test"}}})
})

it.each(["image", "wrong-parent", "wrong-conversation", "wrong-role"])("validates the image-only native row and acknowledgement (%s)", async mode => {
  const native = owner()
  const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aJp0AAAAASUVORK5CYII="
  const row = {id: "u", revision: "1", parent_id: null, role: "user", settled: true}
  const selectedView = {...view, cursor: {kind: "after_message" as const, message_id: "u"}}
  calls.capture.mockResolvedValue({...plainCapture(), rows: [row], selected_content: [{id: "u", revision: "1", message: "", images: [image]}], snapshot: {...plainCapture().snapshot, nodes: [row]}, view: selectedView})
  const input = await service.captureNativeForkSelection(native, selectedView)
  const value = {operation_id: "image-op", owner_key: "native-key", destination_owner_key: "native-key", input}
  const {historyDigest} = await import("@/db/dexie/history-selection")
  const prepared = await service.prepareNativeFork(native, {...value, request_digest: historyDigest(value)})
  calls.create.mockResolvedValue({id: "child"})
  calls.append.mockResolvedValue({id: "child-u", conversation_id: mode === "wrong-conversation" ? "elsewhere" : "child", parent_message_id: mode === "wrong-parent" ? "source-u" : null, sender: mode === "wrong-role" ? "assistant" : "user"})
  expect(await service.commitNativeFork(prepared, vi.fn())).toMatchObject({state: mode === "image" ? "legacy_completed" : "partial"})
  expect(calls.append).toHaveBeenCalledWith("child", expect.objectContaining({content: "", image_base64: image, parent_message_id: null}), expect.anything())
  expect(calls.create).toHaveBeenCalledTimes(1)
})

it("verified legacy ownership permits scoped settings without granting captured-selection authority", async () => {
  const native = owner()
  const original = capture()
  calls.capture.mockResolvedValue({status: "legacy_review_required", code: "legacy_review_required", snapshot: {...original.snapshot, interpretation_status: {kind: "legacy_review_required"}}, view: original.view})
  expect((await service.captureHistorySnapshot(native, view, "send")).status).toBe("legacy_review_required")
  calls.getSettings.mockResolvedValue({conversation_id: "chat", settings: {authorNote: "legacy settings"}})
  calls.updateSettings.mockResolvedValue({conversation_id: "chat", settings: {authorNote: "edited"}})
  expect(await service.readNativeForkSettings(native)).toMatchObject({authorNote: "legacy settings"})
  expect(await service.updateNativeForkSettings(native, {authorNote: "edited"})).toMatchObject({authorNote: "edited"})
  expect(calls.updateSettings).toHaveBeenCalledWith("chat", {authorNote: "edited"}, expect.objectContaining({requestScope: native.request_scope}))
  await expect(service.captureNativeForkSelection(native, view)).rejects.toThrow("legacy_review_required")
  expect(calls.create).not.toHaveBeenCalled()
  await expect(service.readNativeForkSettings(owner())).rejects.toThrow("unsupported_history_capability")
})


it.each([
  { metadata: [{ id: "tool", revision: "1", kind: "tool" }] },
  { assets: [{ id: "file", revision: "1", kind: "document" }] },
  { comparison: { cluster_id: "compare", model_id: "m", common: false } }
])("edit-resend refuses unsupported canonical target state %j", (extra) => {
  const origin = {
    ...view,
    cursor: { kind: "after_message" as const, message_id: "answer" }
  }
  const captured = {
    ...capture(),
    snapshot: {
      ...capture().snapshot,
      nodes: [
        {
          id: "original",
          revision: "target-revision",
          parent_id: null,
          role: "user",
          settled: true,
          ...extra
        }
      ]
    }
  } as HistorySelectionCaptureV1
  expect(() =>
    service.nativeEditResendView(owner(), origin, captured, {
      owner_key: view.owner_key,
      conversation_id: "chat",
      message_id: "original",
      message_revision: "target-revision",
      isCurrent: () => true,
      isOriginCurrent: () => true
    })
  ).toThrow("unsupported_message_payload")
})

it("native edit captures a detached before-user view while leaving the original view immutable", () => {
  const origin = {...view, cursor: {kind: "after_message" as const, message_id: "a"}}
  const captured = {
    ...capture(),
    snapshot: {
      ...capture().snapshot,
      nodes: [
        {
          id: "u",
          revision: "u1",
          role: "user",
          parent_id: null,
          settled: true
        }
      ]
    }
  } as HistorySelectionCaptureV1
  const intent = {
    owner_key: view.owner_key,
    conversation_id: "chat",
    message_id: "u",
    message_revision: "u1",
    isCurrent: () => true,
    isOriginCurrent: () => true
  }
  const before = structuredClone(origin)
  expect(
    service.nativeEditResendView(owner(), origin, captured, intent)
  ).toEqual({
    ...origin,
    cursor: { kind: "before_message", message_id: "u" },
    selection_revision: 2
  })
  expect(origin).toEqual(before)
})

it.each([
  "changed revision",
  "duplicate target",
  "unsettled",
  "wrong role",
  "owner",
  "editor",
  "origin",
  "overflow"
])("native edit refuses %s before branch admission", (reason) => {
  const origin = {
    ...view,
    ...(reason === "overflow"
      ? { selection_revision: Number.MAX_SAFE_INTEGER }
      : {})
  }
  const target = {
    id: "u",
    revision: reason === "changed revision" ? "u2" : "u1",
    parent_id: null,
    role: reason === "wrong role" ? "assistant" : "user",
    settled: reason !== "unsettled"
  }
  const captured = {
    ...capture(),
    snapshot: {
      ...capture().snapshot,
      nodes: reason === "duplicate target" ? [target, target] : [target]
    }
  } as HistorySelectionCaptureV1
  const intent = {
    owner_key: reason === "owner" ? "foreign" : view.owner_key,
    conversation_id: "chat",
    message_id: "u",
    message_revision: "u1",
    isCurrent: () => reason !== "editor",
    isOriginCurrent: () => reason !== "origin"
  }
  expect(() =>
    service.nativeEditResendView(owner(), origin, captured, intent)
  ).toThrow()
  expect(calls.append).not.toHaveBeenCalled()
})

it.each([false, true])(
  "native append includes the explicit branch flag only for an action (explicit=%s)",
  async (explicit) => {
    const native = owner()
    const captured = await service.captureHistorySnapshot(native, view, "send")
    if (captured.status !== "captured") throw new Error(captured.code)
    const selected = service.finalizeHistorySelection(
      native,
      captured,
      service.prepareHistoryContext({ model: "test" }, () => true),
      view
    )
    calls.append.mockResolvedValueOnce({
      id: "u",
      tldw_history_admission_v1: {
        version: 1,
        owner_key: view.owner_key,
        conversation_id: "chat",
        input_message_id: "u",
        input_message_revision: "u1",
        selection_digest: selected.selection_digest,
        messages: selected.messages,
        originating_selection_revision: 1
      }
    })
    await service.appendSelectedUser(
      native,
      selected,
      {
        id: "u",
        history_id: "chat",
        role: "user",
        name: "You",
        content: "Edited",
        createdAt: 1
      },
      explicit ? { historyBranch: true } : undefined
    )
    const body = calls.append.mock.calls[0][1]
    if (explicit) expect(body.tldw_history_branch).toBe(true)
    else expect(body).not.toHaveProperty("tldw_history_branch")
  }
)
it.each(["valid", "missing", "receipt", "revision", "unsolicited"] as const)(
  "native retry capture requires the exact read-only receipt proof (%s)", async variant => {
    const admission = { version: 1 as const, owner_key: view.owner_key, conversation_id: view.conversation_id,
      input_message_id: "question", input_message_revision: "1", selection_digest: "original-admission" }
    const chosen = { ...view, cursor: { kind: "after_message" as const, message_id: "question" } }
    const question = { id: "question", revision: "sha256:complete-input-state", role: "user", parent_id: null, settled: true }
    const proof = { admission: { ...admission }, input_revision: question.revision }
    if (variant === "receipt") proof.admission.selection_digest = "other-admission"
    if (variant === "revision") proof.input_revision = "other-capture"
    calls.capture.mockResolvedValueOnce({ ...capture(), view: chosen,
      rows: [question], selected_content: [{ id: question.id, revision: question.revision, message: "Original question", images: [] }],
      snapshot: { ...capture().snapshot, nodes: [question] },
      ...(variant !== "missing" ? { validated_admission: proof } : {}) })
    const result = service.captureHistorySnapshot(owner(), chosen, "send", undefined, undefined,
      variant === "unsolicited" ? undefined : admission)
    if (variant === "valid") {
      expect((await result).status).toBe("captured")
      expect(calls.capture.mock.calls[0][1].accepted_input_admission).toEqual(admission)
      expect(calls.append).not.toHaveBeenCalled()
    } else await expect(result).rejects.toMatchObject({ code: "invalid_admission_capture" })
  }
)


it("native user payload accepts only a matching structural sender role", () => {
  expect(
    service.nativeHistoryMessagePayload({
      id: "u",
      history_id: "chat",
      role: "user",
      name: "You",
      content: "Original",
      createdAt: 0,
      metadataExtra: { sender_role: "user" }
    })
  ).toEqual({ id: "u", role: "user", content: "Original" })
})

it.each([
  { sender_role: "assistant" },
  { sender_role: "user", note: "must retain" },
  { note: "must retain" }
])(
  "native user payload refuses substantive or inconsistent metadata %j",
  (metadataExtra) => {
    expect(() =>
      service.nativeHistoryMessagePayload({
        id: "u",
        history_id: "chat",
        role: "user",
        name: "You",
        content: "Original",
        createdAt: 0,
        metadataExtra
      })
    ).toThrow("unsupported_message_payload")
  }
)

it("detached native edit rechecks structural metadata against the original canonical capture", () => {
  const origin = {
    ...view,
    cursor: { kind: "after_message" as const, message_id: "a" }
  }
  const user = {
    id: "u",
    revision: "u1",
    role: "user",
    parent_id: null,
    settled: true,
    metadata: [{ id: "u", revision: "m1", kind: "message_metadata" }],
    assets: [],
    comparison: null
  }
  const source = {
    ...capture(),
    view: origin,
    snapshot: { ...capture().snapshot, nodes: [user] },
    rows: [user],
    selected_content: [
      {
        id: "u",
        revision: "u1",
        message: "Original",
        images: [],
        tool_calls: null,
        extra_metadata: { sender_role: "user" }
      }
    ]
  } as HistorySelectionCaptureV1
  const fresh = { ...source, rows: [], selected_content: [] }
  const intent = {
    owner_key: view.owner_key,
    conversation_id: "chat",
    message_id: "u",
    message_revision: "u1",
    isCurrent: () => true,
    isOriginCurrent: () => true
  }
  expect(
    service.nativeEditResendView(owner(), origin, source, intent)
  ).toMatchObject({ cursor: { kind: "before_message", message_id: "u" } })
  expect(
    service.nativeEditResendView(owner(), origin, fresh, intent, source)
  ).toMatchObject({ cursor: { kind: "before_message", message_id: "u" } })
  for (const invalid of [
    { ...source, selected_content: [] },
    { ...source, snapshot: { ...source.snapshot, owner_key: "other" } },
    {
      ...source,
      selected_content: [
        {
          ...source.selected_content[0],
          extra_metadata: { sender_role: "user", note: "must retain" }
        }
      ]
    },
    {
      ...source,
      selected_content: [{ ...source.selected_content[0], revision: "changed" }]
    },
    {
      ...source,
      selected_content: [
        { ...source.selected_content[0], tool_calls: [{ id: "tool" }] }
      ]
    },
    {
      ...source,
      snapshot: {
        ...source.snapshot,
        nodes: [
          {
            ...user,
            metadata: [{ id: "u", revision: "other", kind: "message_metadata" }]
          }
        ]
      }
    }
  ])
    expect(() =>
      service.nativeEditResendView(
        owner(),
        origin,
        fresh,
        intent,
        invalid as HistorySelectionCaptureV1
      )
    ).toThrow("unsupported_message_payload")
})


describe("qualified native history version reads", () => {
  it("binds the deployed detail version to the captured original scoped owner", async () => {
    const native = {
      ...owner(),
      scope: { type: "workspace" as const, workspaceId: "original" }
    }
    calls.detail
      .mockReset()
      .mockResolvedValue({ id: "chat", history_version: 3 })
    await service.captureHistorySnapshot(native, view, "send")
    expect(await service.readNativeHistoryVersion(native)).toBe(3)
    expect(calls.detail).toHaveBeenCalledWith(
      "chat",
      expect.objectContaining({
        requireHistoryVersion: true,
        scope: native.scope,
        requestScope: native.request_scope
      })
    )
  })
  it("never uses route presence in place of a captured native owner", async () => {
    const native = owner()
    calls.detail.mockReset()
    await expect(service.readNativeHistoryVersion(native)).rejects.toThrow(
      "unsupported_history_capability"
    )
    expect(calls.detail).not.toHaveBeenCalled()
  })
  it("a held detail cannot survive an account lease change", async () => {
    let current = true,
      release!: () => void
    const native = { ...owner(), validate_lease: () => current },
      held = new Promise<void>((resolve) => {
        release = resolve
      })
    await service.captureHistorySnapshot(native, view, "send")
    calls.detail.mockReset().mockImplementation(async () => {
      await held
      return { id: "chat", history_version: 3 }
    })
    const pending = service.readNativeHistoryVersion(native)
    current = false
    release()
    await expect(pending).rejects.toThrow("request_config_scope_changed")
  })
})

const strictAdmissionSpec = (operation: "messages" | "completion") => ({
  paths: {
    [operation === "messages"
      ? "/api/v1/chats/{chat_id}/messages"
      : "/api/v1/chat/completions"]: {
      post: {
        requestBody: {
          content: {
            "application/json": {
              schema: {
                properties: { tldw_history_branch: { type: "boolean" } }
              }
            }
          }
        }
      }
    }
  }
})

it.each(["messages", "completion"] as const)(
  "uses only the captured %s operation contract before holding an older-server empty parent",
  async (operation) => {
    const native = owner()
    const response = capture()
    response.snapshot.nodes = [
      {
        id: "root",
        revision: "1",
        parent_id: null,
        role: "user",
        settled: true
      }
    ] as never
    calls.capture.mockResolvedValue(response)
    const result = await service.captureHistorySnapshot(native, view, "send")
    if (result.status !== "captured") throw Error(result.status)
    const check = service.nativeHistoryNeedsBranchChoice
    const signal = new AbortController().signal
    expect(
      await check(native, result, operation, {
        signal,
        validate_lease: () => true
      })
    ).toBe(true)
    expect(calls.spec).toHaveBeenCalledWith(
      expect.objectContaining({ requestScope: native.request_scope, signal })
    )
    calls.spec.mockResolvedValue(
      strictAdmissionSpec(operation === "messages" ? "completion" : "messages")
    )
    expect(await check(native, result, operation)).toBe(true)
    calls.spec.mockResolvedValue(strictAdmissionSpec(operation))
    expect(await check(native, result, operation)).toBe(false)
    expect(calls.append).not.toHaveBeenCalled()
  }
)

it("retires held deployed contract reads before they can authorize an older-server send", async () => {
  const native = owner()
  const result = await service.captureHistorySnapshot(native, view, "send")
  if (result.status !== "captured") throw Error(result.status)
  let current = true
  calls.spec.mockImplementation(async () => {
    current = false
    return strictAdmissionSpec("messages")
  })
  const check = service.nativeHistoryNeedsBranchChoice
  await expect(
    check(native, result, "messages", { validate_lease: () => current })
  ).rejects.toMatchObject({ code: "request_config_scope_changed" })
  expect(calls.append).not.toHaveBeenCalled()
})

it.each(["current leaf", "sibling answer", "live child"])(
  "older-server continuation treats %s according to the captured parent graph",
  async (scenario) => {
    const native = owner()
    const root = {
      id: "root",
      revision: "1",
      parent_id: null,
      role: "user",
      settled: true
    }
    const answer = {
      id: "answer",
      revision: "1",
      parent_id: "root",
      role: "assistant",
      settled: true
    }
    const rows = [root, answer]
    const nodes =
      scenario === "sibling answer"
        ? [...rows, { ...answer, id: "sibling" }]
        : scenario === "live child"
          ? [...rows, { ...root, id: "child", parent_id: "answer" }]
          : rows
    const selectedView = {
      ...view,
      cursor: { kind: "after_message" as const, message_id: "answer" }
    }
    const response = {
      ...capture(),
      view: selectedView,
      rows,
      selected_content: rows.map((row) => ({
        id: row.id,
        revision: row.revision,
        message: row.id,
        images: []
      })),
      snapshot: { ...capture().snapshot, nodes }
    }
    calls.capture.mockResolvedValue(response)
    const result = await service.captureHistorySnapshot(
      native,
      selectedView,
      "send"
    )
    if (result.status !== "captured") throw Error(result.status)
    expect(
      await service.nativeHistoryNeedsBranchChoice(native, result, "messages")
    ).toBe(scenario === "live child")
    expect(calls.append).not.toHaveBeenCalled()
  }
)

it.each([false, true])(
  "older-server reviewed linear selection respects projected continuation=%s",
  async (continued) => {
    const native = owner()
    const projection = "reviewed"
    const nodes = ["root", "answer", ...(continued ? ["next"] : [])].map(
      (id, index) => ({
        id,
        revision: "1",
        parent_id: null,
        role: index % 2 ? "assistant" : "user",
        settled: true,
        legacy_projection_id: projection
      })
    )
    const selectedView = {
      ...view,
      interpretation: {
        kind: "legacy_linear_v1" as const,
        projection_id: projection
      },
      cursor: { kind: "after_message" as const, message_id: "answer" }
    }
    const rows = nodes.slice(0, 2)
    calls.capture.mockResolvedValue({
      ...capture(),
      view: selectedView,
      rows,
      selected_content: rows.map((row) => ({
        id: row.id,
        revision: row.revision,
        message: row.id,
        images: []
      })),
      snapshot: {
        ...capture().snapshot,
        nodes,
        interpretation_status: {
          kind: "legacy_linear_v1",
          projection_id: projection,
          ordered_path_ids: nodes.map((node) => node.id)
        }
      }
    })
    const result = await service.captureHistorySnapshot(
      native,
      selectedView,
      "send"
    )
    if (result.status !== "captured") throw Error(result.status)
    expect(
      await service.nativeHistoryNeedsBranchChoice(native, result, "messages")
    ).toBe(continued)
    expect(calls.append).not.toHaveBeenCalled()
  }
)

it("refuses local document files for a qualified native settlement before any server write", async () => {
  const native = owner()
  await service.captureHistorySnapshot(native, view, "send")
  const reference = {
    version: 1 as const, owner_key: "native-key", conversation_id: "chat",
    input_message_id: "u", input_message_revision: "1", selection_digest: "digest"
  }
  const result = {
    id: "file-reply", history_id: "chat", role: "assistant", name: "Assistant",
    content: "Original answer", createdAt: 1
  }
  const file = {
    id: "file", filename: "file.txt", type: "text/plain", content: "Original file",
    size: 13, uploadedAt: 1, processed: true
  }
  await expect(service.settleAcceptedAssistant(native, reference, result, undefined, [file]))
    .rejects.toMatchObject({ code: "unsupported_history_message_assets" })
  expect(calls.append).not.toHaveBeenCalled()
  calls.append.mockResolvedValueOnce({ id: result.id })
  await expect(service.settleAcceptedAssistant(native, reference, result, undefined, []))
    .resolves.toEqual({ id: result.id })
  expect(calls.append).toHaveBeenCalledOnce()
})


it.each(["messages", "completion"] as const)(
  "requires protected %s discovery on the captured owner, without an older fallback",
  async (operation) => {
    const { protectedEditRequestSchema } = await import(
      "./history-edit-fixture"
    )
    const native = owner(),
      signal = new AbortController().signal
    const result = await service.captureHistorySnapshot(native, view, "send")
    if (result.status !== "captured") throw new Error(result.status)
    const spec = strictAdmissionSpec(operation)
    Object.assign(
      spec.paths[Object.keys(spec.paths)[0]].post.requestBody.content[
        "application/json"
      ].schema,
      protectedEditRequestSchema()
    )
    calls.spec.mockResolvedValue(spec)
    await service.requireNativeHistoryEditAdmission(native, result, operation, {
      signal
    })
    expect(calls.spec).toHaveBeenCalledExactlyOnceWith({
      requestScope: native.request_scope,
      scope: undefined,
      signal
    })
    calls.spec.mockRejectedValueOnce(new Error("discovery unavailable"))
    await expect(
      service.requireNativeHistoryEditAdmission(native, result, operation)
    ).rejects.toThrow("native_history_edit_unsupported")
    expect(calls.append).not.toHaveBeenCalled()
  }
)
it("retired protected discovery never adopts a capable server as new authority", async () => {
  const { protectedEditRequestSchema } = await import("./history-edit-fixture")
  let current = true,
    release!: () => void
  const native = { ...owner(), validate_lease: () => current }
  const result = await service.captureHistorySnapshot(native, view, "send")
  if (result.status !== "captured") throw new Error(result.status)
  const spec = strictAdmissionSpec("messages")
  Object.assign(
    spec.paths[Object.keys(spec.paths)[0]].post.requestBody.content[
      "application/json"
    ].schema,
    protectedEditRequestSchema()
  )
  const held = new Promise<void>((resolve) => {
    release = resolve
  })
  calls.spec.mockImplementationOnce(async () => {
    await held
    return spec
  })
  const pending = service.requireNativeHistoryEditAdmission(
    native,
    result,
    "messages"
  )
  current = false
  release()
  await expect(pending).rejects.toThrow("request_config_scope_changed")
  expect(calls.append).not.toHaveBeenCalled()
})
it("B02 server completion capability does not grant client alternative-answer writes", async () => {
  const native = owner()
  calls.capture.mockResolvedValue({...capture(), acknowledged_capability: "tldw_history_server_existing_input_v1"})
  await service.captureHistorySnapshot(native, view, "send", undefined, "tldw_history_server_existing_input_v1")
  const chosen = {version: 1, owner_key: view.owner_key, conversation_id: view.conversation_id,
    interpretation: view.interpretation, cursor: {kind: "after_message", message_id: "question"},
    selection_revision: 1, purpose: "send", messages: [{id: "question", revision: "question-revision"}],
    fences: capture().snapshot.fences, storage_context_digest: "storage", request_context_digest: "prepared", selection_digest: ""} as any
  chosen.selection_digest = selectionDigest(chosen)
  await expect(service.settleSelectedExistingInput(native, chosen,
    {id: "answer", history_id: "chat", role: "assistant", name: "Assistant", content: "answer", createdAt: 1}))
    .rejects.toMatchObject({code: "unsupported_history_capability"})
  expect(calls.append).not.toHaveBeenCalled()
})
