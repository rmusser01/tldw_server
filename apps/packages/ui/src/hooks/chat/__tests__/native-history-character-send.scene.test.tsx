import "./native-plasmo-storage-fixture"
// @vitest-environment jsdom
import { mountEmoteSurfaces, visualScope } from "./mounted-emote-surfaces"
import { subscribeCharacterVisualHost } from "@/services/character-visual-state"
import { permitVisualStates } from "@/services/visual-state-permission"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { protectedEditRequestSchema } from "@/services/__tests__/history-edit-fixture"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { TFunction } from "i18next"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { createDefaultActorSettings } from "@/types/actor"
import { saveActorSettingsForChat } from "@/services/actor-settings"
import {
  captureCurrentActorSceneTarget,
  captureActorSceneSend
} from "../actor-scene-source"
import { sendNativeHistoryCharacter } from "../native-history-character-send"
import {
  useHistorySelection,
  type HistorySelectionController
} from "../useHistorySelection"
import { captureChatDraftLoad } from "../chat-draft-transition"
import { formatSelectedHistory } from "@/db/dexie/helpers"
import { resolveHistorySelection } from "@/utils/history-selection"
import { loadHistoryTurnRecoveries } from "@/db/dexie/history-selection"
import type {
  HistorySelectionSnapshotV1,
  HistoryViewSelectionV1
} from "@/types/history-selection"
import type { ServicePromptSnapshot } from "@/services/service-prompts"
import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

const io = vi.hoisted(() => ({
  library: vi.fn(),
  player: vi.fn(),
  snapshot: vi.fn(),
  getMessage: vi.fn(),
  create: vi.fn(),
  bareSettings: vi.fn(),
  capture: vi.fn(),
  settings: vi.fn(),
  stream: vi.fn(),
  spec: vi.fn()
}))
vi.mock("@/services/player-personas", () => ({ readPlayerLibrary: io.library }))
vi.mock("@/services/player-draft-pin", () => ({ resolveDraftPlayer: io.player }))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: io.snapshot
}))
vi.mock("@/services/actor-settings", async (original) => ({
  ...(await original<typeof import("@/services/actor-settings")>()),
  getActorSettingsForChat: io.bareSettings
}))
vi.mock("@/services/tldw/TldwApiClient", async (original) => ({
  ...(await original<typeof import("@/services/tldw/TldwApiClient")>()),
  tldwClient: {
    getMessage: io.getMessage,
    createChat: io.create,
    captureHistorySelection: io.capture,
    getChatSettings: io.settings,
    streamChatCompletion: io.stream,
    getOpenAPISpec: io.spec
  }
}))

vi.mock("@/db/dexie/schema", async () => ({
  db: (await import("./local-history-fixture")).memory
}))

const requestScope = {
  config: {
    serverUrl: "https://native-scene-command.example",
    authMode: "single-user" as const
  },
  userId: 1
}
const snapshot = (scope: ServicePromptSnapshot["requestScope"] = requestScope): ServicePromptSnapshot => ({
  requestScope: scope,
  definitions: {},
  capability: "unchecked",
  scopeKey: "native-scene-command",
  scopeSignal: new AbortController().signal,
  scopeInvalidatedSignal: new AbortController().signal,
  release: vi.fn()
})
const t = ((key: string) => key) as TFunction
const prepare = async (enabled = false, accountIsCurrent = () => true) => {
  const controller = {
    getCurrent: () => ({ status: "idle", owner: null, view: null }),
    fence: () => () => true,
    draftAccount: { requestScope, isCurrent: accountIsCurrent },
    loadConversation: vi.fn()
  } as unknown as HistorySelectionController
  const target = captureCurrentActorSceneTarget(controller)!
  expect(
    await saveActorSettingsForChat({
      target,
      historyId: null,
      serverChatId: null,
      expectedRecord: null,
      settings: {
        ...createDefaultActorSettings(),
        isEnabled: enabled,
        notes: "Original native command scene"
      }
    })
  ).toBe(true)
  const actorSceneSend = await captureActorSceneSend(controller)!.read()
  return { controller, actorSceneSend }
}
const dispatch = ({
  controller,
  actorSceneSend
}: Awaited<ReturnType<typeof prepare>>, overrides: Partial<Parameters<typeof sendNativeHistoryCharacter>[0]> = {}) =>
  sendNativeHistoryCharacter({
    controller,
    actorSceneSend,
    surface: "playground",
    originIsCurrent: () => true,
    signal: new AbortController().signal,
    temporary: false,
    characterId: "12",
    model: "openai:fixture-model",
    settings: { apiProvider: "openai" },
    message: "Original native input",
    image: "",
    t,
    setServerChatId: vi.fn(),
    setMessages: vi.fn(),
    releaseActivity: vi.fn(),
    ...overrides
  } as Parameters<typeof sendNativeHistoryCharacter>[0])

beforeEach(() => {
  vi.clearAllMocks()
  localStorage.clear()
  Object.defineProperty(navigator, "locks", {
    configurable: true,
    value: {
      request: async (_key: string, work: () => Promise<unknown>) => work()
    }
  })
  useStoreMessageOption.getState().startNewChatDraft()
  const session = usePlaygroundSessionStore.getState()
  session.completeServerChatSelection(session.serverChatSelectionIntent)
  useStoreMessageOption.setState({ historyId: null, serverChatId: null })
  io.library.mockResolvedValue({})
  io.player.mockReturnValue(null)
  io.bareSettings.mockResolvedValue(createDefaultActorSettings())
  io.create.mockRejectedValue(new Error("fixture stops before creation"))
  io.snapshot.mockResolvedValue(snapshot())
})

it.each(["new draft", "server navigation"])("retires held native prompt preparation after %s", async (transition) => {
  const prepared = await prepare()
  let release!: (value: ServicePromptSnapshot) => void
  io.snapshot.mockReturnValueOnce(
    new Promise((resolve) => {
      release = resolve
    })
  )
  const result = dispatch(prepared).catch((error) => error)
  await vi.waitFor(() => expect(io.snapshot).toHaveBeenCalledOnce())
  if (transition === "new draft") useStoreMessageOption.getState().startNewChatDraft()
  else usePlaygroundSessionStore.getState().requestServerChatSelection("different-chat")
  release(snapshot())
  expect(await result).toMatchObject({
    message: transition === "new draft" ? "actor_settings_scope_changed" : "stale_selection"
  })
  expect(io.snapshot).toHaveBeenCalledWith(
    [],
    expect.objectContaining({ requestScope })
  )
  expect(io.bareSettings).not.toHaveBeenCalled()
  expect(io.create).not.toHaveBeenCalled()
})

it("refuses enabled client Actor context from the frozen scene before native creation", async () => {
  const result = await dispatch(await prepare(true)).catch((error) => error)
  expect(result).toMatchObject({
    message: "native_history_actor_context_unsupported"
  })
  expect(io.snapshot).not.toHaveBeenCalled()
  expect(io.create).not.toHaveBeenCalled()
  expect(io.bareSettings).not.toHaveBeenCalled()
})

it("refuses a native snapshot for another account before creation", async () => {
  const otherAccount = snapshot({ ...requestScope, userId: 2 })
  io.snapshot.mockResolvedValueOnce(otherAccount)
  const result = await dispatch(await prepare()).catch((error) => error)
  expect(isRequestConfigScopeChangedError(result)).toBe(true)
  expect(io.create).not.toHaveBeenCalled()
  expect(otherAccount.release).toHaveBeenCalledOnce()
})

describe("player on fresh tracked character creation", () => {
  const player = { id: "p-1", name: "Rin {{char}}", description: "A shipwright" }
  const pin = { profile: { ...player, portrait: "data:private" }, source: "chat" }
  const greeting = { greetingStrategy: "default" as const, rawText: "Hi {{user}}" }

  it.each(["message", "greeting", "popup"])("uses the scoped player without the portrait on %s startup", async entry => {
    const prepared = await prepare()
    const ownerHash = chatDraftOwnerKey(requestScope)
    const address = useStoreMessageOption.getState().chatDraftAddress!
    io.player.mockReturnValue(pin)
    const options = entry === "greeting" ? {
      message: "", greetingSeed: { ...greeting, playerPreview: player }
    } : entry === "popup" ? {
      privateDraft: { handle: { ownerHash, address }, requestScope, isCurrent: () => true }
    } : {}
    await expect(dispatch(prepared, options)).rejects.toMatchObject({ code: "chat_creation_unconfirmed" })
    expect(io.library).toHaveBeenCalledWith(ownerHash)
    expect(io.player).toHaveBeenCalledWith({}, ownerHash, "12", address)
    expect(io.create.mock.calls[0][0].player_persona).toStrictEqual(player)
    expect(JSON.stringify(io.create.mock.calls[0])).not.toContain("data:private")
    if (entry === "greeting") {
      expect(io.create.mock.calls[0][1]).toMatchObject({ seedFirstMessage: true, greetingStrategy: "default" })
    }
    io.player.mockReturnValue(null)
    await expect(dispatch(prepared)).rejects.toMatchObject({ code: "chat_creation_unconfirmed" })
    expect(io.create).toHaveBeenCalledOnce()
  })

  it("omits the optional creation field without a default", async () => {
    await expect(dispatch(await prepare())).rejects.toMatchObject({ code: "chat_creation_unconfirmed" })
    expect(io.create.mock.calls[0][0]).not.toHaveProperty("player_persona")
  })

  it("does not consult a personal library for workspace creation", async () => {
    const scope = { type: "workspace" as const, workspaceId: "workspace-a" }
    const address = useStoreMessageOption.getState().chatDraftAddress!
    if (address.kind !== "fresh") throw new Error("Expected fresh workspace draft")
    useStoreMessageOption.setState({ chatDraftAddress: { ...address, scope } })
    io.player.mockReturnValue(pin)
    await expect(dispatch(await prepare(), { scope })).rejects.toMatchObject({ code: "chat_creation_unconfirmed" })
    expect(io.create.mock.calls[0][0]).not.toHaveProperty("player_persona")
    expect(io.library).not.toHaveBeenCalled()
  })

  it("refuses a different player from the one shown on the greeting", async () => {
    io.player.mockReturnValue(pin)
    await expect(dispatch(await prepare(), {
      message: "", greetingSeed: { ...greeting, playerPreview: null }
    })).rejects.toThrow("native_history_player_changed")
    expect(io.create).not.toHaveBeenCalled()
  })

  it("keeps the draft before dispatch when the library is unavailable", async () => {
    io.library.mockRejectedValueOnce(new Error("storage error"))
    await expect(dispatch(await prepare())).rejects.toThrow("native_history_player_unavailable")
    expect(io.create).not.toHaveBeenCalled()
  })

  it.each(["draft", "account"])("does not dispatch a late player read after switching %s", async boundary => {
    let release!: () => void
    io.library.mockReturnValueOnce(new Promise<void>(done => { release = done }))
    let accountCurrent = true
    io.player.mockReturnValue(pin)
    const result = dispatch(await prepare(false, () => accountCurrent)).catch(error => error)
    await vi.waitFor(() => expect(io.library).toHaveBeenCalledOnce())
    if (boundary === "account") accountCurrent = false
    else useStoreMessageOption.getState().startNewChatDraft()
    release()
    expect(await result).toMatchObject({ message: "stale_selection" })
    expect(io.create).not.toHaveBeenCalled()
  })
})

// Real H1/parser/store/scene/journal; capture and provider I/O use declared
// canonical rows. The transaction fixture is not an IndexedDB/API acceptance test.
describe("native admitted reasoning progress", () => {
  const mountAdmitted = async (
    detached = false,
    emote?: "snapshot" | "foreign" | "fresh" | "interrupted" | "partial" | "edited" | "missing-terminal" | "plain",
    scope: ServicePromptSnapshot["requestScope"] = requestScope,
    visual?: "conflict" | "missing" | "legacy"
  ) => {
    const { memory } = await import("./local-history-fixture")
    for (const table of Object.values(memory)) if (table?.rows) table.rows.clear()
    sessionStorage.clear()
    await memory.userSettings.put({ id: "main", history_profile_id: "profile" })
    const chatId = "native-reasoning-chat"
    const ownerKey = "native-reasoning-owner"
    const auth = new AbortController()
    const response = new AbortController()
    const canonical = [
      {
        id: "old-user",
        revision: "1",
        parent_id: null,
        role: "user",
        settled: true,
        text: "Original question"
      },
      {
        id: "old-assistant",
        revision: "1",
        parent_id: "old-user",
        role: "assistant",
        settled: true,
        text: "Original answer"
      }
    ]
    io.capture.mockImplementation(async (_id, request) => {
      const state: HistorySelectionSnapshotV1 = {
        version: 1,
        owner_key: ownerKey,
        conversation_id: chatId,
        fences: {
          conversation: "1",
          history: String(canonical.length),
          settings: "1"
        },
        nodes: canonical.map(({ text: _text, ...node }) => node),
        source_digest: "source",
        storage_context_digest: "storage",
        interpretation_status: { kind: "parent_graph_v1" }
      }
      const view: HistoryViewSelectionV1 = {
        ...request.view,
        owner_key: ownerKey
      }
      const resolved = resolveHistorySelection(state, view, request.purpose, "")
      if (resolved.status !== "ready") throw new Error(resolved.code)
      return {
        status: "captured",
        snapshot: state,
        view,
        rows: resolved.rows,
        purpose: request.purpose,
        selected_content: resolved.rows.map((row) => ({
          id: row.id,
          revision: row.revision,
          message: canonical.find((source) => source.id === row.id)!.text,
          ...(emote && emote !== "plain" && row.id === "new-assistant" ? {
            extra_metadata: {
              generation_status: emote === "partial" ? "interrupted" : "complete",
              mood_label: visual ? "joyful" : "sad-smile",
              emote_events: [{ state: visual ? "joyful" : "sad-smile", at_char: 0 }]
            }
          } : {}),
          images: []
        })),
        storage_context_digest: "storage"
      }
    })
    io.settings.mockResolvedValue({ conversation_id: chatId, settings: {} })
    io.spec.mockResolvedValue({
      paths: {
        "/api/v1/chat/completions": {
          post: {
            requestBody: {
              content: {
                "application/json": {
                  schema: {
                    ...protectedEditRequestSchema()
                  }
                }
              }
            }
          }
        }
      }
    })
    io.snapshot.mockImplementation(async (_ids, options) => ({
      ...snapshot(scope),
      scopeSignal: options.signal,
      scopeInvalidatedSignal: auth.signal
    }))
    const selection = renderHook(() =>
      useHistorySelection({
        onCapture: (capture) =>
          useStoreMessageOption.setState(formatSelectedHistory(capture))
      })
    )
    const owner = {
      kind: "native" as const,
      owner_key: ownerKey,
      conversation_id: chatId,
      request_scope: scope,
      scope: { type: "global" as const },
      validate_lease: () => !auth.signal.aborted
    }
    await act(async () => {
      expect(await selection.result.current.open(owner, null)).toBe(true)
    })
    const controller: HistorySelectionController = {
      ...selection.result.current,
      draftAccount: {
        requestScope: scope,
        isCurrent: owner.validate_lease,
        retryVerification: vi.fn()
      }
    }
    const origin = controller.getCurrent()
    expect(origin.status).toBe("ready")
    if (origin.capture?.status !== "captured") throw new Error("Missing native Scene capture")
    expect(origin.capture.rows.map((row) => row.id)).toEqual([
      "old-user",
      "old-assistant"
    ])
    const bind = captureChatDraftLoad("switch")
    expect(bind({ owner: origin.owner!, view: origin.view! })).toBe(true)
    useStoreMessageOption.setState({
      historyId: null,
      serverChatId: chatId,
      temporaryChat: false
    })
    const target = captureCurrentActorSceneTarget(controller)!
    expect(
      await saveActorSettingsForChat({
        historyId: null,
        serverChatId: chatId,
        target,
        expectedRecord: null,
        settings: {
          ...createDefaultActorSettings(),
          isEnabled: false,
          notes: "Qualified native reasoning scene"
        }
      })
    ).toBe(true)
    const actorSceneSend = await captureActorSceneSend(controller)!.read()
    const originalRows = structuredClone(
      useStoreMessageOption.getState().messages
    )
    const originalCapture = controller.getCurrent().capture
    const follow = vi.spyOn(controller, "followResult")
    let release!: () => void,
      entered = false,
      editorCurrent = true
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    io.stream.mockImplementation(async function* (request, options) {
      const attempt_id = JSON.parse(options.visualOffer ?? "{}").attempt_id
      const selection = request.tldw_history_selection_v1
      const repeat = request.metadata?.tldw_regenerate_from_message_id || request.metadata?.tldw_continue_from_message_id
      const inputId = repeat ? "old-user" : "new-user"
      if (!repeat) canonical.push({
        id: "new-user",
        revision: "1",
        parent_id: selection.messages.at(-1)?.id ?? null,
        role: "user",
        settled: true,
        text: detached ? "Edited question" : "Next question"
      })
      yield {
        tldw_history_admission_v1: {
          version: 1,
          owner_key: ownerKey,
          conversation_id: chatId,
          input_message_id: inputId,
          input_message_revision: "1",
          selection_digest: selection.selection_digest,
          messages: repeat ? [] : selection.messages,
          originating_selection_revision: selection.selection_revision
        }
      }
      if (visual && visual !== "legacy") yield { tldw_visual_mode_v1: { attempt_id, mode: "tool" } }
      if (emote) {
        yield { choices: [{ delta: { content: "Emo" } }] }
        yield { choices: [{ delta: { content: visual ? "te: joyful\nHello " : "te: sad smile\nHello " } }] }
        if (visual === "conflict") {
          yield { tldw_visual_state_v1: { attempt_id, call_id: "call_1", state: "curious" } }
          yield { tldw_visual_state_v1: { attempt_id, call_id: "call_1", state: "joyful" } }
        }
      } else {
        yield { choices: [{ delta: { reasoning_content: "Plan the reply" } }] }
      }
      entered = true
      await held
      yield { choices: [{ delta: { content: "Answer" } }] }
      canonical.push({
        id: "new-assistant",
        revision: "1",
        parent_id: inputId,
        role: "assistant",
        settled: true,
        text: emote === "edited" ? "Changed answer" : emote ? "Hello Answer" : "<think>Plan the reply</think>Answer"
      })
      const receipt = { tldw_message_id: "new-assistant", tldw_conversation_id: chatId }
      yield receipt
      if (emote && emote !== "missing-terminal")
        yield { ...receipt, success: emote !== "partial" }
      if (emote === "interrupted") throw new Error("transport interrupted")
    })
    const params: Parameters<typeof sendNativeHistoryCharacter>[0] = {
      controller,
      actorSceneSend,
      surface: "playground",
      originIsCurrent: controller.fence(),
      sourceIsCurrent: actorSceneSend.isCurrent,
      signal: response.signal,
      temporary: false,
      serverChatId: chatId,
      characterId: emote === "plain" ? undefined
        : emote === "snapshot" ? "snapshot:native-reasoning-chat"
        : emote === "foreign" ? "snapshot:other" : "12",
      model: "openai:fixture-model",
      settings: { apiProvider: "openai" },
      message: detached ? "Edited question" : "Next question",
      image: "",
      t,
      ...(detached
        ? {
            historyEditResend: {
              owner_key: ownerKey,
              conversation_id: chatId,
              message_id: "old-user",
              message_revision: "1",
              isCurrent: () => editorCurrent,
              isOriginCurrent: () => true
            }
          }
        : {}),
      setServerChatId: useStoreMessageOption.getState().setServerChatId,
      setMessages: useStoreMessageOption.getState().setMessages,
      releaseActivity: vi.fn()
    }
    return {
      controller,
      selection,
      origin,
      originalRows,
      originalCapture,
      params,
      response,
      auth,
      follow,
      release,
      entered: () => entered,
      retireEditor: () => {
        editorCurrent = false
      },
      journal: () =>
        loadHistoryTurnRecoveries(origin.bookmarkScope!, origin.view!)
    }
  }

  it.each(["regenerate", "continue", "plain"] as const)("handles %s recovery according to the saved actor without replaying a cue", async (action) => {
    const mounted = await mountAdmitted(false, "fresh")
    mounted.follow.mockResolvedValueOnce(false)
    const chat = "native-reasoning-chat"
    const previous = useStoreMessageOption.getState()
    useStoreMessageOption.setState({
      serverChatAssistantKind: action === "plain" ? null : "character",
      serverChatCharacterId: action === "plain" ? null : "12"
    })
    io.getMessage.mockResolvedValueOnce({
      id: "old-user", conversation_id: chat, version: 1, parent_message_id: null,
      sender: "user", content: "Original question", has_image: false
    })
    const present = vi.fn()
    const remove = subscribeCharacterVisualHost({
      ownerKey: chatDraftOwnerKey(requestScope), conversationId: chat, characterId: "12",
      accepts: () => true, present, clear: vi.fn()
    })
    const pending = sendNativeHistoryCharacter({
      ...mounted.params,
      message: "Original question",
      characterId: undefined, // Saved actions do not carry a live card.
      historyRegenerate: {
        owner_key: "native-reasoning-owner", conversation_id: chat,
        input_message_id: "old-user", input_message_revision: "1",
        message_id: "old-assistant", message_revision: "1",
        action: action === "continue" ? "continue" : undefined,
        isCurrent: () => true, isOriginCurrent: () => true
      }
    })
    try {
      await waitFor(() => expect(mounted.entered()).toBe(true))
      // Detached actions keep the selected reply visible until the follow succeeds.
      expect(useStoreMessageOption.getState().messages.at(-1)?.message).toBe("Original answer")
      mounted.release()
      await act(async () => { await pending })
      expect(mounted.follow).toHaveBeenCalledOnce()
      expect(present).not.toHaveBeenCalled()
      expect((await mounted.journal())[0]?.turn.result_text).toBe(
        action === "plain" ? "Emote: sad smile\nHello Answer" : "Hello Answer"
      )
    } finally {
      mounted.release()
      remove()
      mounted.selection.unmount()
      useStoreMessageOption.setState({
        serverChatAssistantKind: previous.serverChatAssistantKind,
        serverChatCharacterId: previous.serverChatCharacterId
      })
    }
  })

  it.each(["fresh", "plain", "snapshot", "foreign"] as const)("streams only admitted %s text through the character parser", async (mode) => {
    const mounted = await mountAdmitted(false, mode)
    const pending = sendNativeHistoryCharacter(mounted.params)
    try {
      await waitFor(() => expect(mounted.entered()).toBe(true))
      const row = useStoreMessageOption.getState().messages.at(-1)
      if (mode === "plain" || mode === "foreign") {
        expect(row?.message).toBe("Emote: sad smile\nHello ")
        expect(row?.moodLabel).toBeUndefined()
      } else {
        expect(row).toMatchObject({
          message: "Hello ",
          moodLabel: "sad-smile",
          metadataExtra: { emote_events: [{ state: "sad-smile", at_char: 0 }] }
        })
        const payload = io.stream.mock.calls[0][0]
        if (mode === "snapshot") expect(payload).not.toHaveProperty("character_id")
        else expect(payload.character_id).toBe(mounted.params.characterId)
      }
    } finally {
      mounted.release()
      await act(async () => { await pending })
      mounted.selection.unmount()
    }
  })

  it.each(["fresh", "snapshot", "interrupted", "partial", "edited", "missing-terminal"] as const)(
    "releases a matching Buddy cue only for successful native settlement (%s)", async (mode) => {
      const owner = mode === "fresh" ? visualScope : requestScope
      const mounted = await mountAdmitted(false, mode, owner)
      const surfaces = mode === "fresh" ? await mountEmoteSurfaces("native-reasoning-chat", "sad-smile") : null
      const present = vi.fn()
      const unsubscribe = subscribeCharacterVisualHost({
        ownerKey: chatDraftOwnerKey(owner),
        conversationId: "native-reasoning-chat",
        characterId: mode === "snapshot" ? "snapshot:native-reasoning-chat" : "12",
        accepts: () => true,
        present,
        clear: vi.fn()
      })
      try {
        const pending = sendNativeHistoryCharacter(mounted.params)
        await waitFor(() => expect(mounted.entered()).toBe(true))
        expect(present).not.toHaveBeenCalled()
        mounted.release()
        await act(async () => { await pending })
        expect(mounted.follow).toHaveBeenCalledOnce()
        expect(useStoreMessageOption.getState().messages.at(-1)?.moodLabel).toBe("sad-smile")
        if (mode === "fresh" || mode === "snapshot") {
          expect(present).toHaveBeenCalledExactlyOnceWith("sad-smile", expect.any(Function))
          await surfaces?.expectResult("Hello Answer", "sad-smile")
          expect(present.mock.calls[0][1]()).toBe(true)
          mounted.auth.abort()
          expect(present.mock.calls[0][1]()).toBe(false)
        } else {
          expect(present).not.toHaveBeenCalled()
        }
      } finally {
        mounted.release()
        surfaces?.unmount()
        unsubscribe()
        mounted.selection.unmount()
      }
    }
  )

  it.each(["revoke", "replace", "handoff"])(
    "stops native Roleplay dispatch if sharing changes before send (%s)", async (change) => {
      const mounted = await mountAdmitted(false, "fresh", visualScope)
      const previous = useStoreMessageOption.getState()
      useStoreMessageOption.setState({
        serverChatAssistantKind: "character", serverChatCharacterId: "12"
      })
      const grant = () => permitVisualStates({
        ownerKey: chatDraftOwnerKey(visualScope), conversationId: "native-reasoning-chat",
        characterId: "12", isCurrent: () => true
      }, ["curious"], "gpt-4o-mini")
      let revoke = grant()
      let resume!: () => void
      const held = new Promise<void>((resolve) => { resume = resolve })
      let sent = false
      if (change === "handoff") {
        io.stream.mockImplementationOnce(async function* (_payload, options) {
          await held
          options.onDispatch?.()
          sent = true
          yield {}
        })
      } else io.settings.mockImplementationOnce(async () => {
        await held
        return { conversation_id: "native-reasoning-chat", settings: {} }
      })
      const pending = sendNativeHistoryCharacter({ ...mounted.params, model: "openai:gpt-4o-mini" })
        .catch(error => error)
      try {
        await waitFor(() => expect(change === "handoff" ? io.stream : io.settings).toHaveBeenCalledOnce())
        revoke()
        if (change === "replace") revoke = grant()
        mounted.release()
        resume()
        const result = await pending
        expect(sent).toBe(false)
        if (change !== "handoff") expect(io.stream).not.toHaveBeenCalled()
        expect(result).toMatchObject({ message: "stale_selection" })
        expect(await mounted.journal()).toHaveLength(0)
        expect(useStoreMessageOption.getState().messages).toEqual(mounted.originalRows)
        expect(mounted.params.releaseActivity).toHaveBeenCalledOnce()
      } finally {
        resume()
        mounted.release()
        revoke()
        mounted.selection.unmount()
        useStoreMessageOption.setState({
          serverChatAssistantKind: previous.serverChatAssistantKind,
          serverChatCharacterId: previous.serverChatCharacterId
        })
      }
    }
  )

  it.each(["conflict", "missing", "legacy"] as const)(
    "keeps tool cues separate from cleaned saved portrait history (%s)", async (mode) => {
      const mounted = await mountAdmitted(false, "fresh", visualScope, mode)
      const surfaces = await mountEmoteSurfaces("native-reasoning-chat", "curious")
      const present = vi.fn()
      const unsubscribe = subscribeCharacterVisualHost({
        ownerKey: chatDraftOwnerKey(visualScope),
        conversationId: "native-reasoning-chat",
        characterId: "12",
        shareableStates: () => ["curious", "joyful"],
        accepts: () => true,
        present,
        clear: vi.fn()
      })
      const revoke = permitVisualStates({
        ownerKey: chatDraftOwnerKey(visualScope), conversationId: "native-reasoning-chat",
        characterId: "12", isCurrent: () => true
      }, ["curious", "joyful"], "gpt-4o-mini")
      const pending = sendNativeHistoryCharacter({ ...mounted.params, model: "openai:gpt-4o-mini" })
      try {
        await waitFor(() => expect(mounted.entered()).toBe(true))
        const [body, options] = io.stream.mock.calls[0]
        expect(options.visualOffer).toBeDefined()
        expect(JSON.parse(options.visualOffer)).toMatchObject({
          version: 1, surface: "playground", states: expect.arrayContaining(["curious", "joyful"])
        })
        expect(JSON.stringify(body)).not.toContain("curious")
        const draft = useStoreMessageOption.getState().messages.at(-1)
        expect(draft?.message).toBe("Hello ")
        const live = mode === "legacy" ? "joyful" : mode === "conflict" ? "curious" : null
        await surfaces.expectLive(live)
        expect(present).not.toHaveBeenCalled()
        mounted.release()
        await act(async () => { await pending })
        expect(useStoreMessageOption.getState().messages.at(-1)).toMatchObject({
          moodLabel: "joyful", message: "Hello Answer"
        })
        if (live) expect(present).toHaveBeenCalledExactlyOnceWith(live, expect.any(Function))
        else expect(present).not.toHaveBeenCalled()
        if (mode === "conflict") await surfaces.expectResult("Hello Answer", "joyful")
      } finally {
        mounted.release()
        await act(async () => { await pending })
        revoke()
        surfaces.unmount()
        unsubscribe()
        mounted.selection.unmount()
      }
    }
  )

  it.each(["interrupted", "partial", "edited", "missing-terminal", "revoked", "unfollowed"] as const)(
    "drops an admitted visual tool cue on unsafe settlement (%s)", async (condition) => {
      const mounted = await mountAdmitted(false,
        condition === "revoked" || condition === "unfollowed" ? "fresh" : condition, requestScope, "conflict")
      if (condition === "unfollowed") mounted.follow.mockResolvedValueOnce(false)
      const target = {
        ownerKey: chatDraftOwnerKey(requestScope), conversationId: "native-reasoning-chat", characterId: "12"
      }
      const present = vi.fn()
      const unsubscribe = subscribeCharacterVisualHost({
        ...target, shareableStates: () => ["curious"], accepts: () => true, present, clear: vi.fn()
      })
      const revoke = permitVisualStates({ ...target, isCurrent: () => true }, ["curious"], "gpt-4o-mini")
      const pending = sendNativeHistoryCharacter({ ...mounted.params, model: "openai:gpt-4o-mini" })
      try {
        await waitFor(() => expect(mounted.entered()).toBe(true))
        expect(useStoreMessageOption.getState().messages.at(-1)?.liveVisualState).toBe("curious")
        if (condition === "revoked") {
          revoke()
          expect(useStoreMessageOption.getState().messages.at(-1)?.liveVisualState).toBeNull()
        }
        mounted.release()
        await act(async () => { await pending })
        expect(present).not.toHaveBeenCalled()
      } finally {
        mounted.release()
        revoke()
        unsubscribe()
        mounted.selection.unmount()
      }
    }
  )

  it.each(["sidepanel", "workspace", "branch", "changed-model", "snapshot-source"] as const)(
    "does not send an offer outside its approved native stream (%s)", async (condition) => {
      const mounted = await mountAdmitted(false, condition === "snapshot-source" ? "snapshot" : "fresh")
      const target = {
        ownerKey: chatDraftOwnerKey(requestScope), conversationId: "native-reasoning-chat", characterId: "12"
      }
      const unsubscribe = subscribeCharacterVisualHost({
        ...target, shareableStates: () => ["curious"], accepts: () => true, present: vi.fn(), clear: vi.fn()
      })
      const revoke = permitVisualStates({ ...target, isCurrent: () => true }, ["curious"], "gpt-4o-mini")
      if (condition === "branch") vi.spyOn(mounted.controller, "takeBranchIntent").mockReturnValue(true)
      const pending = sendNativeHistoryCharacter({
        ...mounted.params,
        surface: condition === "sidepanel" ? "sidepanel" : "playground",
        model: condition === "changed-model" ? "openai:gpt-4o" : "openai:gpt-4o-mini",
        scope: condition === "workspace" ? { type: "workspace", workspaceId: "work" } : undefined
      })
      try {
        await waitFor(() => expect(mounted.entered()).toBe(true))
        expect(io.stream.mock.calls[0][1]).not.toHaveProperty("visualOffer")
      } finally {
        mounted.release()
        await act(async () => { await pending })
        revoke()
        unsubscribe()
        mounted.selection.unmount()
      }
    }
  )

  it("publishes held Thinking progress after actual admission without claiming a saved assistant", async () => {
    const mounted = await mountAdmitted()
    const pending = sendNativeHistoryCharacter(mounted.params)
    void pending.catch(() => {})
    try {
      await waitFor(() => expect(mounted.entered()).toBe(true))
      expect(io.stream).toHaveBeenCalledOnce()
      expect(io.library).not.toHaveBeenCalled()
      expect(mounted.params.actorSceneSend!.isCurrent()).toBe(true)
      expect(mounted.controller.getCurrent().capture).toBe(
        mounted.originalCapture
      )
      expect((await mounted.journal()).map((entry) => entry.turn)).toEqual([
        expect.objectContaining({
          state: "accepted_unsent",
          input_id: "new-user"
        })
      ])
      expect((await mounted.journal())[0].turn.assistant_id).toBeUndefined()
      expect(mounted.follow).not.toHaveBeenCalled()
      expect(useStoreMessageOption.getState().messages.at(-1)?.message).toBe(
        "<think>Plan the reply"
      )
      expect(useStoreMessageOption.getState().messages.slice(0, 2)).toEqual(
        mounted.originalRows
      )
      await act(async () => {
        mounted.release()
        await pending
      })
      expect(mounted.follow).toHaveBeenCalledOnce()
      expect(useStoreMessageOption.getState().messages.at(-1)?.message).toBe(
        "<think>Plan the reply</think>Answer"
      )
    } finally {
      mounted.release()
      await pending.catch(() => {})
      mounted.selection.unmount()
    }
  })

  it.each(["Stop", "account"] as const)(
    "keeps reasoning-only %s recovery without inventing settlement",
    async (boundary) => {
      const mounted = await mountAdmitted()
      const pending = sendNativeHistoryCharacter(mounted.params)
      void pending.catch(() => {})
      try {
        await waitFor(() => expect(mounted.entered()).toBe(true))
        expect(io.stream).toHaveBeenCalledOnce()
        expect((await mounted.journal())[0].turn).toMatchObject({
          state: "accepted_unsent",
          input_id: "new-user"
        })
        if (boundary === "Stop") mounted.response.abort()
        else mounted.auth.abort()
        mounted.release()
        await pending.catch(() => {})
        const entries = await mounted.journal()
        expect(entries).toHaveLength(1)
        expect(entries[0].turn).toMatchObject({
          state: "generated_unsaved",
          input_id: "new-user",
          result_text: "<think>Plan the reply"
        })
        expect(entries[0].turn.assistant_id).toBeUndefined()
        expect(entries[0].turn.settled_message_id).toBeUndefined()
        expect(mounted.follow).not.toHaveBeenCalled()
      } finally {
        mounted.release()
        await pending.catch(() => {})
        mounted.selection.unmount()
      }
    }
  )

  it("keeps New's replacement rows while an admitted reasoning-only response settles", async () => {
    const mounted = await mountAdmitted()
    const pending = sendNativeHistoryCharacter(mounted.params)
    void pending.catch(() => {})
    try {
      await waitFor(() => expect(mounted.entered()).toBe(true))
      const replacement = [
        {
          id: "replacement",
          name: "You",
          isBot: false,
          message: "Keep my new draft",
          sources: []
        }
      ]
      act(() => {
        useStoreMessageOption.getState().startNewChatDraft()
        useStoreMessageOption.setState({ messages: replacement })
      })
      await act(async () => {
        mounted.release()
        await pending
      })
      expect(useStoreMessageOption.getState().messages).toEqual(replacement)
      expect(mounted.follow).not.toHaveBeenCalled()
    } finally {
      mounted.release()
      await pending.catch(() => {})
      mounted.selection.unmount()
    }
  })

  it("keeps detached original cards and complete recovery when the editor cannot follow", async () => {
    const mounted = await mountAdmitted(true)
    const pending = sendNativeHistoryCharacter(mounted.params)
    void pending.catch(() => {})
    try {
      await waitFor(() => expect(mounted.entered()).toBe(true))
      expect(useStoreMessageOption.getState().messages).toEqual(
        mounted.originalRows
      )
      expect(mounted.follow).not.toHaveBeenCalled()
      mounted.retireEditor()
      await act(async () => {
        mounted.release()
        await pending
      })
      expect(useStoreMessageOption.getState().messages).toEqual(
        mounted.originalRows
      )
      const entries = await mounted.journal()
      expect(entries[0].turn).toMatchObject({
        action: "edit_resend",
        state: "generated_unsaved",
        outcome: "complete",
        settled_message_id: "new-assistant",
        result_text: "<think>Plan the reply</think>Answer"
      })
      expect(mounted.follow).not.toHaveBeenCalled()
    } finally {
      mounted.release()
      await pending.catch(() => {})
      mounted.selection.unmount()
    }
  })
  it("refuses protected Character Edit on an older primary contract before journal or POST", async () => {
    const mounted = await mountAdmitted(true)
    io.spec.mockResolvedValue({
      paths: {
        "/api/v1/chat/completions": {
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
    io.stream.mockImplementation(() => {
      throw new Error("unguarded old-server Edit POST")
    })
    try {
      await expect(sendNativeHistoryCharacter(mounted.params)).rejects.toThrow(
        "native_history_edit_unsupported"
      )
      expect(io.stream).not.toHaveBeenCalled()
      expect(await mounted.journal()).toEqual([])
      expect(useStoreMessageOption.getState().messages).toEqual(
        mounted.originalRows
      )
    } finally {
      mounted.release()
      mounted.selection.unmount()
    }
  })
  it("sends the original excluded Character user precondition and retains exact typed refusal", async () => {
    const mounted = await mountAdmitted(true)
    io.stream.mockImplementation(function* (request) {
      const selection = request.tldw_history_selection_v1
      yield* []
      throw Object.assign(new Error("changed target"), {
        status: 409,
        details: {
          detail: {
            status: "stale_selection",
            code: "history_edit_target_changed",
            conversation_id: selection.conversation_id,
            message_id: "old-user",
            message_revision: "1",
            selection_digest: selection.selection_digest
          }
        }
      })
    })
    try {
      await expect(sendNativeHistoryCharacter(mounted.params)).rejects.toThrow(
        "native_history_edit_target_changed"
      )
      expect(io.stream.mock.calls[0][0].tldw_history_edit_v1).toEqual({
        version: 1,
        message_id: "old-user",
        message_revision: "1"
      })
      expect((await mounted.journal())[0]?.turn).toMatchObject({
        state: "refused",
        input_text: "Edited question",
        result_text: "",
        action: "edit_resend"
      })
      expect(useStoreMessageOption.getState().messages).toEqual(
        mounted.originalRows
      )
      expect(mounted.follow).not.toHaveBeenCalled()
    } finally {
      mounted.release()
      mounted.selection.unmount()
    }
  })

})
