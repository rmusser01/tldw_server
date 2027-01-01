import React from "react"
import { MemoryRouter } from "react-router-dom"
import { useSelectServerChat } from "@/hooks/chat/useSelectServerChat"
import { resolveHistorySelection } from "@/utils/history-selection"
import { hasCurrentServerChatSelection } from "@/store/playground-session"
import type { ServerChatMessage } from "@/services/tldw/TldwApiClient"
import type { HistorySelectionSnapshotV1 } from "@/types/history-selection"
// @vitest-environment jsdom
import { act, fireEvent, render, renderHook, screen } from "@testing-library/react"
import { t as translate, type TFunction } from "i18next"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => {
  const store = {
    messages: [],
    historyId: "history-a" as string | null,
    serverChatId: "chat-a" as string | null,
    serverChatTitle: "Chat A" as string | null,
    serverChatCharacterId: null as string | number | null,
    serverChatAssistantKind: "character" as "character" | "persona" | null,
    serverChatAssistantId: null as string | null,
    serverChatPersonaMemoryMode: null as "read_only" | "read_write" | null,
    serverChatMetaLoaded: true,
    temporaryChat: false,
    setServerChatId: vi.fn(),
    setServerChatLoadState: vi.fn(),
    setServerChatLoadError: vi.fn(),
    setServerChatTitle: vi.fn(),
    setServerChatCharacterId: vi.fn(),
    setServerChatAssistantKind: vi.fn(),
    setServerChatAssistantId: vi.fn(),
    setServerChatPersonaMemoryMode: vi.fn(),
    setServerChatState: vi.fn(),
    setServerChatVersion: vi.fn(),
    setServerChatTopic: vi.fn(),
    setServerChatClusterId: vi.fn(),
    setServerChatSource: vi.fn(),
    setServerChatExternalRef: vi.fn(),
    setServerChatMetaLoaded: vi.fn()
  }

  return {
    store,
    selection: null as any,
    renderedMessages: [] as any[],
    streaming: false,
    processing: false,
    getChat: vi.fn(),
    getCharacter: vi.fn(),
    getHistoriesWithMetadata: vi.fn(),
    initialize: vi.fn(),
    ensureConfigForRequest: vi.fn(),
    listChatMessages: vi.fn(),
    saveMessage: vi.fn(),
    reconcileServerChatMirror: vi.fn(),
    setHistory: vi.fn(),
    setIsLoading: vi.fn(),
    setMessages: vi.fn(),
    setSelectedAssistant: vi.fn(),
    syncChatSettingsForServerChat: vi.fn(),
    updatePageTitle: vi.fn(),
    ensureLocalProfileId: vi.fn(async () => "profile"),
    saveHistoryBookmark: vi.fn(async () => {}),
    captureHistorySnapshot: vi.fn(),
    linkServerChatMirror: vi.fn()
  }
})

vi.mock("@/hooks/chat/useHistorySelection", async importOriginal => ({...(await importOriginal<typeof import("@/hooks/chat/useHistorySelection")>()), useHistorySelectionContext: () => mocks.selection }))
vi.mock("@/db/dexie/history-selection", () => ({ensureLocalProfileId: mocks.ensureLocalProfileId, loadHistoryBookmark: async () => null, saveHistoryBookmark: mocks.saveHistoryBookmark, loadHistoryTurnRecoveries: async () => []}))
vi.mock("@/db/dexie/fork-operations", () => ({findForkCandidate: async () => null, loadForkOperations: async () => []}))
vi.mock("@/services/chat-history-selection", () => ({captureHistorySnapshot: mocks.captureHistorySnapshot.mockImplementation(async (owner: any, view: any) => ({status: "legacy_review_required", code: "legacy_review_required", view, snapshot: {version: 1, owner_key: owner.owner_key, conversation_id: owner.conversation_id, nodes: [], source_digest: "source", storage_context_digest: "storage", fences: {}, interpretation_status: {kind: "legacy_review_required"}}}))}))
import {useHistorySelection} from "@/hooks/chat/useHistorySelection"
import {usePlaygroundSessionStore} from "@/store/playground-session"
import { createServerChatSlice } from "@/store/option/slices/server-chat-slice"
import type { State } from "@/store/option/types"

vi.mock("@/hooks/chat/useChatBaseState", () => ({
  useChatBaseState: () => ({
    messages: mocks.renderedMessages,
    streaming: mocks.streaming,
    isProcessing: mocks.processing,
    setHistory: mocks.setHistory,
    setMessages: mocks.setMessages,
    setIsLoading: mocks.setIsLoading,
    setHistoryId: (id: string | null) => { mocks.store.historyId = id },
    setIsProcessing: vi.fn(), setStreaming: vi.fn(), setIsEmbedding: vi.fn()
  })
}))

vi.mock("@/store/option", async importOriginal => {
  const actual = await importOriginal<typeof import("@/store/option")>()
  const getState = () => ({
    ...actual.useStoreMessageOption.getState(),
    ...mocks.store,
    streaming: mocks.streaming,
    isProcessing: mocks.processing
  })
  return {
    useStoreMessageOption: Object.assign(
      (selector: (state: ReturnType<typeof getState>) => unknown) => selector(getState()),
      { getState, subscribe: actual.useStoreMessageOption.subscribe }
    )
  }
})

let selectionRevision = 0
vi.mock("@/hooks/useSelectedAssistant", () => ({ getSelectedAssistantOperationRevision: () => selectionRevision, waitForSelectedAssistantCommit: async () => undefined,
  useSelectedAssistant: () => [null, (...args: unknown[]) => { selectionRevision++; return mocks.setSelectedAssistant(...args) }]
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getChat: mocks.getChat,
    initialize: mocks.initialize,
    ensureConfigForRequest: mocks.ensureConfigForRequest,
    listChatMessages: mocks.listChatMessages,
    getCharacter: mocks.getCharacter
  }
}))

vi.mock("@/db/dexie/helpers", async importOriginal => ({
  ...await importOriginal<typeof import("@/db/dexie/helpers")>(),
  getHistoriesWithMetadata: mocks.getHistoriesWithMetadata,
  saveMessage: mocks.saveMessage
}))
vi.mock("@/db/dexie/server-chat-mirror", async importOriginal => ({
  ...await importOriginal<typeof import("@/db/dexie/server-chat-mirror")>(),
  reconcileServerChatMirror: mocks.reconcileServerChatMirror,
  linkServerChatMirror: mocks.linkServerChatMirror
}))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => ({ config: { serverUrl: "http://server", authMode: "multi-user" }, userId: "A" }),
  subscribeToServicePromptConfigChanges: () => () => {},
  loadServicePromptSnapshot: async (_ids: unknown, { signal }: { signal: AbortSignal }) => ({
    scopeKey: "scope-A", scopeSignal: signal, scopeInvalidatedSignal: signal,
    requestScope: { config: { serverUrl: "http://server", authMode: "multi-user" }, userId: "A" }, release: vi.fn()
  })
}))

vi.mock("@/services/chat-settings", () => ({
  syncChatSettingsForServerChat: mocks.syncChatSettingsForServerChat
}))

vi.mock("@/utils/update-page-title", () => ({
  updatePageTitle: mocks.updatePageTitle
}))

import { mapServerChatMessagesToPlaygroundMessages, useServerChatLoader } from "@/hooks/chat/useServerChatLoader"
import { reconcileServerChatMessages } from "@/db/dexie/server-chat-mirror"

const deferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, reject, resolve }
}

describe("useServerChatLoader scoped local history", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    mocks.selection = null
    mocks.renderedMessages = []
    mocks.store.setServerChatId.mockReset()
    mocks.streaming = false
    mocks.processing = false
    mocks.getCharacter.mockResolvedValue(null)
    mocks.store.serverChatAssistantKind = "character"
    mocks.store.serverChatCharacterId = null
    mocks.store.serverChatId = "chat-a"
    mocks.store.serverChatTitle = "Chat A"
    mocks.store.serverChatMetaLoaded = true
    mocks.store.temporaryChat = false
    mocks.reconcileServerChatMirror.mockResolvedValue({ localIds: new Map(), rows: [] })
    mocks.initialize.mockResolvedValue(undefined)
    mocks.ensureConfigForRequest.mockResolvedValue({ serverUrl: "http://server", authMode: "multi-user", accessToken: `test.${btoa(JSON.stringify({ sub: "A" }))}.signature` })
    mocks.listChatMessages.mockResolvedValue([])
    mocks.getHistoriesWithMetadata.mockResolvedValue(
      new Map([["history-a", { messageCount: 1 }]])
    )
    mocks.syncChatSettingsForServerChat.mockResolvedValue(null)
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it.each([401, 403, 404])("removes cached private messages and title when the canonical read returns %s", async status => {
    mocks.listChatMessages.mockRejectedValue(Object.assign(new Error(`HTTP ${status}`), { status }))
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((_key: string) => "Error") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(mocks.setMessages).toHaveBeenCalledWith([])
    expect(mocks.setHistory).toHaveBeenCalledWith([])
    expect(mocks.store.setServerChatTitle).toHaveBeenCalledWith(null)
  })

  it.each([401, 403, 404])("finishes loading and clears the selected server identifier after HTTP %s", async status => {
    mocks.store.setServerChatId.mockImplementationOnce((id) => { mocks.store.serverChatId = id })
    mocks.listChatMessages.mockRejectedValue(Object.assign(new Error(`HTTP ${status}`), { status }))
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((_key: string) => "Error") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(mocks.store.serverChatId).toBeNull()
    expect(mocks.setIsLoading).toHaveBeenLastCalledWith(false)
  })

  it.each([401, 403])("does not clear a newer chat selection after a stale HTTP %s rejection", async status => {
    const response = deferred<ServerChatMessage[]>()
    mocks.listChatMessages.mockReturnValue(response.promise)
    mocks.store.setServerChatId.mockImplementationOnce(id => { mocks.store.serverChatId = id })
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((_key: string) => "Error") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    mocks.store.serverChatId = "chat-b"
    await act(async () => { response.reject(Object.assign(new Error("Access denied"), { status })) })
    expect(mocks.store.serverChatId).toBe("chat-b")
    expect(mocks.setMessages).not.toHaveBeenCalled()
    expect(mocks.setHistory).not.toHaveBeenCalled()
    expect(mocks.store.setServerChatTitle).not.toHaveBeenCalled()
  })

  it.each([401, 403])("ignores HTTP %s from an invalidated principal", async status => {
    const response = deferred<ServerChatMessage[]>()
    mocks.listChatMessages.mockReturnValue(response.promise)
    mocks.store.setServerChatId.mockImplementationOnce(id => { mocks.store.serverChatId = id })
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((_key: string) => "Error") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    mocks.ensureConfigForRequest.mockResolvedValue({ serverUrl: "http://server", authMode: "multi-user", accessToken: `test.${btoa(JSON.stringify({ sub: "B" }))}.signature` })
    await act(async () => {
      window.dispatchEvent(new CustomEvent("tldw:config-updated"))
      await Promise.resolve()
      await Promise.resolve()
    })
    await act(async () => { response.reject(Object.assign(new Error("Access denied"), { status })) })
    expect(mocks.store.serverChatId).toBe("chat-a")
    expect(mocks.setMessages).not.toHaveBeenCalled()
    expect(mocks.setHistory).not.toHaveBeenCalled()
    expect(mocks.store.setServerChatTitle).not.toHaveBeenCalled()
  })

  it.each(["normal", "persona", "character"] as const)("keeps canonical raw reads limited to %s presentation", async kind => {
    mocks.store.serverChatAssistantKind = kind === "normal" ? null : kind
    mocks.store.serverChatCharacterId = kind === "character" ? 4 : null
    mocks.listChatMessages.mockImplementation(async (_id, params) => [{ id: "user", role: "user", content: params.render_placeholders === "false" ? "Ask {{char}}" : "Ask Cedar", version: 1 }])
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"), notification: { error: vi.fn() }, t: ((_key: string) => "Cedar") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(mocks.listChatMessages.mock.calls[0][1].render_placeholders).toBe(kind === "character" ? "true" : "false")
    expect(mocks.setMessages.mock.calls[0][0][0].message).toBe(kind === "character" ? "Ask Cedar" : "Ask {{char}}")
  })

  it.each(["", "Question with an image"])("preserves an unacknowledged attachment when the actual mapper lacks image bytes: %s", content => {
    const local = { id: "local-image", role: "user" as const, isBot: false, name: "You", message: content,
      images: ["data:image/png;base64,aW1hZ2U="], sources: [] }
    // The existing standard listing/client shape carries no attachment bytes.
    const mapped = mapServerChatMessagesToPlaygroundMessages({
      serverMessages: [{ id: "canonical-image", role: "user", content: content || "<Image attachment x1>",
        created_at: "2026-09-16T00:00:00Z", version: 1, metadata_extra: { client_message_id: local.id } }],
      assistantName: "Assistant", characterId: null
    })
    const merged = reconcileServerChatMessages([local], mapped)
    expect(merged.find(row => row.id === local.id)).toEqual(local)
    expect(merged.find(row => row.id === local.id)?.serverMessageId).toBeUndefined()
    expect(merged.find(row => row.serverMessageId === "canonical-image")?.id).not.toBe(local.id)
  })

  it("shows a legacy branched chat's newest path, without its older alternative replies (CM-N2)", async () => {
    mocks.store.serverChatAssistantKind = null
    const at = (second: number) => `2026-11-01T00:00:0${second}Z`
    mocks.listChatMessages.mockResolvedValue([
      { id: "u1", role: "user", content: "Question", version: 1, created_at: at(0), parent_message_id: null },
      { id: "a1", role: "assistant", content: "First answer", version: 1, created_at: at(1), parent_message_id: "u1" },
      { id: "a1b", role: "assistant", content: "Regenerated answer", version: 1, created_at: at(2), parent_message_id: "u1" },
      { id: "u2", role: "user", content: "Follow-up", version: 1, created_at: at(3), parent_message_id: null }
    ])
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"), notification: { error: vi.fn() }, t: ((_key: string) => "Assistant") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(mocks.setMessages.mock.calls[0][0].map((row: { serverMessageId?: string }) => row.serverMessageId))
      .toEqual(["u1", "a1b", "u2"])
    expect(mocks.setHistory.mock.calls[0][0].map((row: { content: string }) => row.content))
      .toEqual(["Question", "Regenerated answer", "Follow-up"])
  })

  it("reconciles a nonempty local mirror using acknowledged server identity", async () => {
    mocks.listChatMessages.mockResolvedValue([{ id: "answer", role: "assistant", content: "08:30", version: 2 }])
    const ensureServerChatHistoryId = vi.fn().mockResolvedValue("history-a")
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId, notification: { error: vi.fn() }, t: ((_key: string) => "Cedar") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(mocks.reconcileServerChatMirror).toHaveBeenCalledWith(expect.objectContaining({ historyId: "history-a", chatId: "chat-a", messages: [expect.objectContaining({ serverMessageId: "answer", serverMessageVersion: 2 })] }))
    expect(ensureServerChatHistoryId.mock.calls[0][3]).toMatchObject({ requestScope: { userId: "A" } })
  })

  it("keeps the owning workspace scope when reconciling local history settings", async () => {
    const scope = { type: "workspace" as const, workspaceId: "workspace-a" }
    const ensureServerChatHistoryId = vi.fn().mockResolvedValue("history-a")
    renderHook(() => useServerChatLoader({ scope, ensureServerChatHistoryId,
      notification: { error: vi.fn() }, t: ((_key: string) => "Assistant") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(mocks.syncChatSettingsForServerChat).toHaveBeenCalledWith({
      historyId: "history-a", serverChatId: "chat-a", scope, allowScratchFallback: false,
      requestScope: { config: { serverUrl: "http://server", authMode: "multi-user" }, userId: "A" },
      signal: mocks.listChatMessages.mock.calls[0][2].signal,
      validate_lease: expect.any(Function)
    })
  })

  it.each(["invalidated", "different-owner", "valid-rotation"])("revalidates canonical %s while an owned response is held", async kind => {
    const response = deferred<ServerChatMessage[]>()
    mocks.listChatMessages.mockReturnValue(response.promise)
    const ensureServerChatHistoryId = vi.fn().mockResolvedValue("history-a")
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId, notification: { error: vi.fn() }, t: ((_key: string) => "Cedar") as unknown as TFunction }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    const signal = mocks.listChatMessages.mock.calls[0][2].signal as AbortSignal
    mocks.ensureConfigForRequest.mockResolvedValue({ serverUrl: "http://server", authMode: "multi-user", accessToken: kind === "invalidated" ? undefined : `new.${btoa(JSON.stringify({ sub: kind === "different-owner" ? "B" : "A" }))}.signature` })
    await act(async () => {
      window.dispatchEvent(new CustomEvent("tldw:config-updated", { detail: { refreshSessionInvalidated: true } }))
      await Promise.resolve(); await Promise.resolve()
    })
    expect(signal.aborted).toBe(kind !== "valid-rotation")
    response.resolve([{ id: "late", role: "assistant", content: "Owned reply", version: 1, created_at: "2026-09-23T00:00:00Z" }])
    await act(async () => { await Promise.resolve(); await Promise.resolve() })
    expect(mocks.reconcileServerChatMirror).toHaveBeenCalledTimes(kind === "valid-rotation" ? 1 : 0)
  })

  it("keeps an active streamed row and skips completed snapshot writes", async () => {
    mocks.streaming = true
    mocks.listChatMessages.mockResolvedValue([{ id: "old", role: "assistant", content: "Server snapshot", version: 1 }])
    const ensureServerChatHistoryId = vi.fn()
    renderHook(() => useServerChatLoader({ ensureServerChatHistoryId, notification: { error: vi.fn() }, t: translate }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(mocks.setMessages).not.toHaveBeenCalled()
    expect(ensureServerChatHistoryId).not.toHaveBeenCalled()
    expect(mocks.reconcileServerChatMirror).not.toHaveBeenCalled()
  })

  it("does not apply a late Cedar profile after the current selection changes to Robot", async () => {
    const profile = deferred<{ id: number; name: string }>()
    const rows = deferred<ServerChatMessage[]>()
    mocks.store.serverChatCharacterId = 4
    mocks.getCharacter.mockReturnValueOnce(profile.promise).mockResolvedValue({ id: 5, name: "Robot" })
    mocks.listChatMessages.mockReturnValueOnce(rows.promise).mockResolvedValue([])
    const ensureServerChatHistoryId = vi.fn().mockResolvedValue("history")
    const { rerender } = renderHook(() => useServerChatLoader({ ensureServerChatHistoryId, notification: { error: vi.fn() }, t: translate }))
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    expect(mocks.getCharacter.mock.calls[0][1]).toMatchObject({ requestScope: { userId: "A" } })
    const oldSignal = mocks.getCharacter.mock.calls[0][1].signal as AbortSignal
    mocks.store.serverChatId = "chat-b"
    mocks.store.serverChatCharacterId = 5
    rerender()
    await act(async () => {
      profile.resolve({ id: 4, name: "Cedar" })
      rows.resolve([])
      await vi.advanceTimersByTimeAsync(200)
    })
    expect(oldSignal.aborted).toBe(true)
    expect(mocks.setSelectedAssistant.mock.calls.some(([selection]) => selection?.id === "4")).toBe(false)
    expect(mocks.setSelectedAssistant.mock.calls.some(([selection]) => selection?.id === "5")).toBe(true)
  })
  it("does not let a passive global consumer clear an active workspace chat", async () => {
    const scope = { type: "workspace", workspaceId: "workspace-a" } as const
    const options = {
      ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    mocks.listChatMessages.mockImplementation(async (_id, _params, request) => {
      if (request.scope?.type !== "workspace") {
        throw Object.assign(new Error("Chat not found"), { status: 404 })
      }
      return []
    })
    renderHook(() => {
      useServerChatLoader({ ...options, enabled: false })
      useServerChatLoader({ ...options, scope, enabled: true })
    })

    await act(() => vi.advanceTimersByTimeAsync(250))

    expect(mocks.store.setServerChatId).not.toHaveBeenCalled()
    expect(mocks.listChatMessages).toHaveBeenCalledExactlyOnceWith(
      "chat-a",
      expect.any(Object),
      expect.objectContaining({ scope })
    )
    expect(mocks.store.setServerChatLoadState).toHaveBeenCalledWith("loaded")
  })

  it.each([false, true])("rehydrates a same-chat restoration only when metadata was reset: %s", async reset => {
    const options = {
      ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const { rerender } = renderHook(() => useServerChatLoader(options))
    await act(() => vi.advanceTimersByTimeAsync(250))
    mocks.renderedMessages = [{ id: "saved", message: "Verified history" }]
    mocks.listChatMessages.mockClear()
    mocks.store.setServerChatLoadState.mockClear()
    if (reset) {
      const slice = createServerChatSlice(update => {
        Object.assign(mocks.store, typeof update === "function" ? update(mocks.store as unknown as State) : update)
      }, () => mocks.store as unknown as State)
      slice.setServerChatId(null)
      slice.setServerChatId("chat-a")
      expect(mocks.store).toMatchObject({ serverChatLoadState: "loading", serverChatMetaLoaded: false })
      mocks.getChat.mockResolvedValue({ id: "chat-a", scope_type: "global" })
    }
    rerender()
    await act(() => vi.advanceTimersByTimeAsync(250))
    expect(mocks.listChatMessages).toHaveBeenCalledTimes(reset ? 1 : 0)
    if (reset) expect(mocks.store.setServerChatLoadState).toHaveBeenLastCalledWith("loaded")
  })

  it("ignores an in-flight missing-chat response after loading is disabled", async () => {
    const response = deferred<never>()
    mocks.listChatMessages.mockReturnValue(response.promise)
    const options = {
      ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const { rerender } = renderHook(
      ({ enabled }) => useServerChatLoader({ ...options, enabled }),
      { initialProps: { enabled: true } }
    )
    await act(() => vi.advanceTimersByTimeAsync(250))
    const signal = mocks.listChatMessages.mock.calls[0][2].signal

    rerender({ enabled: false })
    await act(async () => {
      response.reject(Object.assign(new Error("Chat not found"), { status: 404 }))
    })

    expect(signal.aborted).toBe(true)
    expect(mocks.store.setServerChatId).not.toHaveBeenCalled()
    expect(options.notification.error).not.toHaveBeenCalled()
  })

  it("does not load history when required scope metadata is unavailable", async () => {
    mocks.store.serverChatMetaLoaded = false
    mocks.getChat.mockRejectedValueOnce(Object.assign(new Error("Metadata unavailable"), { status: 503 }))
    renderHook(() => useServerChatLoader({
      ensureServerChatHistoryId: vi.fn(),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }))

    await act(() => vi.advanceTimersByTimeAsync(250))

    expect(mocks.getChat).toHaveBeenCalledOnce()
    expect(mocks.listChatMessages).not.toHaveBeenCalled()
    expect(mocks.setMessages).not.toHaveBeenCalled()
    expect(mocks.store.setServerChatLoadState).toHaveBeenLastCalledWith("failed")
    expect(mocks.setIsLoading).toHaveBeenLastCalledWith(false)
  })

  it.each([404, 403, "scope mismatch"] as const)("clears busy after a real native controller rejects %s", async rejection => {
    let busy = false
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.store.serverChatMetaLoaded = false
    mocks.getChat.mockImplementation(async () => {
      if (typeof rejection === "number") {
        throw Object.assign(new Error(`HTTP ${rejection}`), { status: rejection })
      }
      return { id: "chat-a", scope_type: "workspace", workspace_id: "foreign" }
    })
    const options = {
      ensureServerChatHistoryId: vi.fn(),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const mounted = renderHook(() => {
      const control = useHistorySelection()
      mocks.selection = control
      useServerChatLoader(options)
      return control
    })
    await act(async () => {
      await mounted.result.current.open({
        kind: "native", owner_key: "owner", conversation_id: "chat-a",
        validate_lease: () => true
      } as Parameters<typeof mounted.result.current.open>[0])
    })

    await act(() => vi.advanceTimersByTimeAsync(250))

    expect(mounted.result.current.getCurrent().owner).toEqual({
      kind: "unavailable",
      code: rejection === 404 ? "server_chat_not_found"
        : rejection === 403 ? "server_chat_access_denied" : "server_chat_scope_mismatch"
    })
    expect(mocks.store.serverChatId).toBe("chat-a")
    expect(busy).toBe(false)
    mounted.unmount()
  })

  it.each([
    ["disable", "chat-a"], ["disable", "chat-b"],
    ["unmount", "chat-a"], ["unmount", "chat-b"]
  ] as const)("does not let old-loader %s clear replacement %s's busy state", async (cleanup, replacementId) => {
    let busy = false
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.store.serverChatMetaLoaded = false
    const firstResponse = deferred<never>()
    const replacementResponse = deferred<{ id: string; scope_type: string }>()
    mocks.getChat.mockReset().mockReturnValueOnce(firstResponse.promise)
      .mockReturnValueOnce(replacementResponse.promise)
    const options = {
      ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const first = renderHook(
      ({ enabled }) => useServerChatLoader({ ...options, enabled }),
      { initialProps: { enabled: true } }
    )
    await act(() => vi.advanceTimersByTimeAsync(250))
    mocks.store.serverChatId = replacementId
    const replacement = renderHook(() => useServerChatLoader(options))
    await act(() => vi.advanceTimersByTimeAsync(250))
    expect(busy).toBe(true)

    if (cleanup === "disable") first.rerender({ enabled: false })
    else first.unmount()
    expect(busy).toBe(true)
    await act(async () => {
      firstResponse.reject(new DOMException("Aborted", "AbortError"))
    })
    expect(busy).toBe(true)

    await act(async () => {
      replacementResponse.resolve({ id: replacementId, scope_type: "global" })
    })
    expect(busy).toBe(false)
    first.unmount()
    replacement.unmount()
  })

  it("clears its own busy state on unmount without waiting for an aborted read", async () => {
    let busy = false
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.store.serverChatMetaLoaded = false
    const response = deferred<never>()
    mocks.getChat.mockReturnValue(response.promise)
    const mounted = renderHook(() => useServerChatLoader({
      ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }))
    await act(() => vi.advanceTimersByTimeAsync(250))
    expect(busy).toBe(true)

    mounted.unmount()
    expect(busy).toBe(false)
    await act(async () => { response.reject(new DOMException("Aborted", "AbortError")) })
  })

  it.each(["chat-a", "chat-b"])("keeps pending selection %s busy when the old request settles before debounce", async replacementId => {
    let busy = false
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.store.serverChatMetaLoaded = false
    const firstResponse = deferred<never>()
    const replacementResponse = deferred<{ id: string; scope_type: string }>()
    mocks.getChat.mockReturnValueOnce(firstResponse.promise)
      .mockReturnValueOnce(replacementResponse.promise)
    const mounted = renderHook(() => useServerChatLoader({
      ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }))
    try {
      await act(() => vi.advanceTimersByTimeAsync(250))
      act(() => {
        mocks.store.serverChatId = replacementId
        mocks.setIsLoading(true)
        usePlaygroundSessionStore.getState().requestServerChatSelection(replacementId)
      })
      await act(async () => {
        firstResponse.reject(new DOMException("Aborted", "AbortError"))
      })
      expect(mocks.getChat).toHaveBeenCalledTimes(1)
      expect(busy).toBe(true)
      await act(() => vi.advanceTimersByTimeAsync(200))
      await act(async () => {
        replacementResponse.resolve({ id: replacementId, scope_type: "global" })
      })
      expect(busy).toBe(false)
    } finally {
      mounted.unmount()
      usePlaygroundSessionStore.getState().clearSession()
      mocks.getChat.mockReset()
    }
  })

  it("releases interrupted busy when the replacement returns before claiming loading", async () => {
    let busy = false
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.store.serverChatMetaLoaded = false
    const response = deferred<never>()
    mocks.getChat.mockReset().mockReturnValue(response.promise)
    const options = {
      ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const mounted = renderHook(() => useServerChatLoader(options))
    try {
      await act(() => vi.advanceTimersByTimeAsync(200))
      expect(busy).toBe(true)
      act(() => {
        mocks.store.serverChatId = "chat-b"
        mocks.selection = { fence: () => () => true, canAutomaticallyLoad: () => false }
        usePlaygroundSessionStore.getState().requestServerChatSelection("chat-c")
      })
      await act(async () => { response.reject(new DOMException("Aborted", "AbortError")) })
      expect(busy).toBe(true)
      await act(() => vi.advanceTimersByTimeAsync(200))
      expect(busy).toBe(false)
      expect(mocks.getChat).toHaveBeenCalledTimes(1)
      expect(mocks.listChatMessages).not.toHaveBeenCalled()
    } finally {
      mounted.unmount()
      usePlaygroundSessionStore.getState().clearSession()
      mocks.getChat.mockReset()
    }
  })

  it.each([
    ["unmount", false], ["unmount", true],
    ["disable", false], ["disable", true]
  ] as const)("releases interrupted busy on %s before replacement debounce (old settled: %s)", async (cleanup, settled) => {
    let busy = false
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.store.serverChatMetaLoaded = false
    const response = deferred<never>()
    mocks.getChat.mockReset().mockReturnValue(response.promise)
    const options = {
      ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const mounted = renderHook(
      ({ enabled }) => useServerChatLoader({ ...options, enabled }),
      { initialProps: { enabled: true } }
    )
    try {
      await act(() => vi.advanceTimersByTimeAsync(200))
      expect(busy).toBe(true)
      act(() => {
        mocks.store.serverChatId = "chat-b"
        usePlaygroundSessionStore.getState().requestServerChatSelection("chat-b")
      })
      if (settled) {
        await act(async () => { response.reject(new DOMException("Aborted", "AbortError")) })
      }
      expect(busy).toBe(true)
      if (cleanup === "unmount") mounted.unmount()
      else mounted.rerender({ enabled: false })
      expect(busy).toBe(false)
      await act(async () => {
        if (!settled) response.reject(new DOMException("Aborted", "AbortError"))
        await vi.advanceTimersByTimeAsync(200)
      })
      expect(busy).toBe(false)
      expect(mocks.getChat).toHaveBeenCalledTimes(1)
    } finally {
      mounted.unmount()
      usePlaygroundSessionStore.getState().clearSession()
      mocks.getChat.mockReset()
    }
  })

  it.each([
    ["settle", "streaming"], ["settle", "processing"],
    ["unmount", "streaming"], ["unmount", "processing"],
    ["disable", "streaming"], ["disable", "processing"]
  ] as const)("does not clear live send/stream loading during loader %s (activity: %s)", async (cleanup, activity) => {
    let busy = false
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.store.serverChatMetaLoaded = false
    const response = deferred<never>()
    mocks.getChat.mockReset().mockReturnValue(response.promise)
    const options = {
      ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const mounted = renderHook(
      ({ enabled }) => useServerChatLoader({ ...options, enabled }),
      { initialProps: { enabled: true } }
    )
    try {
      await act(() => vi.advanceTimersByTimeAsync(200))
      expect(busy).toBe(true)
      // Store writes from a send are synchronous; React may not have rerendered yet.
      if (activity === "streaming") mocks.streaming = true
      else mocks.processing = true
      mocks.setIsLoading.mockClear()
      if (cleanup === "settle") {
        await act(async () => { response.reject(new DOMException("Aborted", "AbortError")) })
      } else if (cleanup === "unmount") mounted.unmount()
      else mounted.rerender({ enabled: false })
      expect(busy).toBe(true)
      expect(mocks.setIsLoading).not.toHaveBeenCalledWith(false)
    } finally {
      mounted.unmount()
      await act(async () => { response.reject(new DOMException("Aborted", "AbortError")) })
      mocks.streaming = false
      mocks.processing = false
      mocks.getChat.mockReset()
    }
  })

  it("finishes busy when deliberate selection qualification rejects before message loading", async () => {
    let busy = true
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    const qualification = deferred<boolean>()
    mocks.selection = {
      fence: () => () => true,
      loadConversation: () => qualification.promise,
      canAutomaticallyLoad: () => false
    }
    usePlaygroundSessionStore.getState().requestServerChatSelection("chat-a")
    const mounted = renderHook(() => useServerChatLoader({
      ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }))
    try {
      await act(() => vi.advanceTimersByTimeAsync(200))
      expect(busy).toBe(true)
      await act(async () => { qualification.resolve(false) })
      expect(busy).toBe(false)
      expect(mocks.getChat).not.toHaveBeenCalled()
      expect(mocks.listChatMessages).not.toHaveBeenCalled()
    } finally {
      mounted.unmount()
      usePlaygroundSessionStore.getState().clearSession()
      mocks.getChat.mockReset()
    }
  })

  it("releases its busy state when the session resets during a deliberate load", async () => {
    let busy = false
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.store.serverChatMetaLoaded = false
    const response = deferred<{ id: string; scope_type: string }>()
    mocks.getChat.mockReset().mockReturnValue(response.promise)
    usePlaygroundSessionStore.getState().requestServerChatSelection("chat-a")
    const mounted = renderHook(() => useServerChatLoader({
      ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }))
    try {
      await act(() => vi.advanceTimersByTimeAsync(200))
      expect(busy).toBe(true)
      act(() => { usePlaygroundSessionStore.getState().clearSession() })
      await act(async () => { response.resolve({ id: "chat-a", scope_type: "global" }) })
      expect(busy).toBe(false)
    } finally {
      mounted.unmount()
      usePlaygroundSessionStore.getState().clearSession()
      mocks.getChat.mockReset()
    }
  })

  it("leaves shared busy state alone when automatic loading is not qualified", async () => {
    let busy = true
    mocks.setIsLoading.mockImplementation(value => { busy = value })
    mocks.selection = {
      fence: () => () => true,
      canAutomaticallyLoad: () => false
    }
    const mounted = renderHook(() => useServerChatLoader({
      ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }))
    try {
      await act(() => vi.advanceTimersByTimeAsync(200))
      expect(busy).toBe(true)
      expect(mocks.listChatMessages).not.toHaveBeenCalled()
    } finally {
      mounted.unmount()
    }
  })

  it("keeps a replacement load busy when a disabled metadata request settles", async () => {
    mocks.store.serverChatMetaLoaded = false
    const firstResponse = deferred<never>()
    const replacementResponse = deferred<never>()
    mocks.getChat
      .mockReturnValueOnce(firstResponse.promise)
      .mockReturnValueOnce(replacementResponse.promise)
    const options = {
      ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const { rerender, unmount } = renderHook(
      ({ enabled }) => useServerChatLoader({ ...options, enabled }),
      { initialProps: { enabled: true } }
    )
    await act(() => vi.advanceTimersByTimeAsync(250))
    rerender({ enabled: false })
    expect(mocks.setIsLoading).toHaveBeenLastCalledWith(false)

    rerender({ enabled: true })
    await act(() => vi.advanceTimersByTimeAsync(250))
    expect(mocks.getChat).toHaveBeenCalledTimes(2)
    mocks.setIsLoading.mockClear()
    await act(async () => {
      firstResponse.reject(new DOMException("Aborted", "AbortError"))
    })

    expect(mocks.setIsLoading).not.toHaveBeenCalledWith(false)
    unmount()
    await act(async () => {
      replacementResponse.reject(new DOMException("Aborted", "AbortError"))
    })
  })

  it("does not clear a new surface's loading state after the old surface unmounts", async () => {
    mocks.store.serverChatMetaLoaded = false
    const firstResponse = deferred<never>()
    const replacementResponse = deferred<never>()
    mocks.getChat
      .mockReturnValueOnce(firstResponse.promise)
      .mockReturnValueOnce(replacementResponse.promise)
    const options = {
      ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as unknown as TFunction
    }
    const oldSurface = renderHook(() => useServerChatLoader(options))
    await act(() => vi.advanceTimersByTimeAsync(250))
    oldSurface.unmount()
    const newSurface = renderHook(() => useServerChatLoader(options))
    await act(() => vi.advanceTimersByTimeAsync(250))
    expect(mocks.getChat).toHaveBeenCalledTimes(2)
    mocks.setIsLoading.mockClear()

    await act(async () => {
      firstResponse.reject(new DOMException("Aborted", "AbortError"))
    })

    expect(mocks.setIsLoading).not.toHaveBeenCalledWith(false)
    newSurface.unmount()
    await act(async () => {
      replacementResponse.reject(new DOMException("Aborted", "AbortError"))
    })
  })

  it("does not publish a superseded load after history linking is aborted", async () => {
    const historyLink = deferred<string | null>()
    const ensureServerChatHistoryId = vi.fn(
      (_chatId: string, _title?: string, signal?: AbortSignal) => {
        if (signal) {
          signal.addEventListener(
            "abort",
            () => {
              const error = Object.assign(new Error("Request scope changed"), {
                status: 412,
                details: {
                  detail: { code: "request_config_scope_changed" }
                }
              })
              historyLink.reject(error)
            },
            { once: true }
          )
        }
        return historyLink.promise
      }
    )
    const notification = { error: vi.fn() }
    const { rerender } = renderHook(() =>
      useServerChatLoader({
        ensureServerChatHistoryId,
        notification,
        t: ((_key: string, options?: { defaultValue?: string }) =>
          options?.defaultValue ?? "Error") as unknown as unknown as TFunction
      })
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
    await vi.waitFor(() =>
      expect(ensureServerChatHistoryId).toHaveBeenCalledTimes(1)
    )

    mocks.store.serverChatId = "chat-b"
    rerender()
    historyLink.resolve("history-a")
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })

    expect(mocks.updatePageTitle).not.toHaveBeenCalled()
    expect(mocks.store.setServerChatLoadState).not.toHaveBeenCalledWith(
      "loaded"
    )
    expect(notification.error).not.toHaveBeenCalled()
  })
  it("does not overwrite the visible selected path when a delayed display load follows an explicit choice", async () => {
    let epoch = 0
    const list = deferred<any[]>()
    mocks.listChatMessages.mockReturnValue(list.promise)
    mocks.selection = { fence: () => { const captured = epoch; return () => captured === epoch }, getCurrent: () => ({ owner: { kind: "native", conversation_id: "chat-a" }, capture: { status: "captured" } }) }
    function Surface() {
      const [rows, setRows] = React.useState<any[]>([])
      mocks.renderedMessages = rows
      mocks.setMessages.mockImplementation(setRows)
      useServerChatLoader({ ensureServerChatHistoryId: async () => "mirror", notification: { error: vi.fn() }, t: ((key: string) => key) as any })
      return <><button onClick={() => { epoch++; setRows([{ id: "selected-a", message: "Selected answer A" }]) }}>Choose A</button><output>{rows.map(row => row.id + ":" + row.message).join("/")}</output></>
    }
    render(<Surface />)
    await act(async () => { await vi.advanceTimersByTimeAsync(200) })
    fireEvent.click(screen.getByText("Choose A"))
    await act(async () => { list.resolve([{ id: "latest-b", role: "assistant", content: "Wrong latest B", timestamp: "2026-01-01" }]); await vi.runOnlyPendingTimersAsync() })
    expect(screen.getByRole("status").textContent).toBe("selected-a:Selected answer A")
  })

  it.each(["found", "missing", "rejected"] as const)(
    "canonical loader %s catalog leaves another plain draft plain",
    async (outcome) => {
      const { resolveEffectiveAssistantState } =
        await import("@/hooks/chat/effective-assistant-state")
      const { preserveAssistantSelectionMode } =
        await import("@/types/assistant-selection")
      let sharedSelection: Parameters<
        typeof resolveEffectiveAssistantState
      >[0]["draftSelection"] = null
      mocks.setSelectedAssistant.mockImplementation(async (next) => {
        sharedSelection = preserveAssistantSelectionMode(next, sharedSelection)
      })
      mocks.store.serverChatCharacterId = 42
      mocks.store.serverChatAssistantId = "42"
      if (outcome === "found")
        mocks.getCharacter.mockResolvedValue({ id: 42, name: "Saved card" })
      if (outcome === "missing") mocks.getCharacter.mockResolvedValue(null)
      if (outcome === "rejected")
        mocks.getCharacter.mockRejectedValue(new Error("catalog unavailable"))
      const view = renderHook(() =>
        useServerChatLoader({
          ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
          notification: { error: vi.fn() },
          t: translate
        })
      )
      try {
        await act(async () => {
          await vi.advanceTimersByTimeAsync(200)
        })
        expect(mocks.getCharacter).toHaveBeenCalled()
        expect(mocks.setSelectedAssistant).toHaveBeenCalled()
        expect(
          resolveEffectiveAssistantState({
            tracked: {
              assistantKind: "character",
              assistantId: "42",
              characterId: 42
            },
            draftSelection: sharedSelection
          }).mode
        ).toBe("tracked_character")
        expect(
          resolveEffectiveAssistantState({
            tracked: {
              assistantKind: null,
              assistantId: null,
              characterId: null
            },
            draftSelection: sharedSelection
          }).mode
        ).toBe("plain")
      } finally {
        view.unmount()
      }
    }
  )

  it.each(["tracked", "overlay"] as const)(
    "successful same-ID catalog refresh preserves primary explicit %s draft intent",
    async (mode) => {
      const { resolveEffectiveAssistantState } =
        await import("@/hooks/chat/effective-assistant-state")
      const { preserveAssistantSelectionMode } =
        await import("@/types/assistant-selection")
      let sharedSelection: Parameters<
        typeof resolveEffectiveAssistantState
      >[0]["draftSelection"] = {
        kind: "character",
        id: "42",
        name: "Explicitly picked card",
        metadata: { selectionMode: mode }
      }
      mocks.setSelectedAssistant.mockImplementation(async (next) => {
        sharedSelection = preserveAssistantSelectionMode(next, sharedSelection)
      })
      mocks.store.serverChatCharacterId = 42
      mocks.store.serverChatAssistantId = "42"
      mocks.getCharacter.mockResolvedValue({
        id: 42,
        name: "Latest card metadata"
      })
      const view = renderHook(() =>
        useServerChatLoader({
          ensureServerChatHistoryId: vi.fn().mockResolvedValue("history-a"),
          notification: { error: vi.fn() },
          t: translate
        })
      )
      try {
        await act(async () => {
          await vi.advanceTimersByTimeAsync(200)
        })
        expect(mocks.getCharacter).toHaveBeenCalled()
        expect(mocks.setSelectedAssistant).toHaveBeenCalled()
        expect(
          resolveEffectiveAssistantState({
            tracked: {
              assistantKind: null,
              assistantId: null,
              characterId: null
            },
            draftSelection: sharedSelection
          }).mode
        ).toBe(mode === "tracked" ? "tracked_character" : "overlay")
      } finally {
        view.unmount()
      }
    }
  )

})

it("keeps an ancestor toolbar loader from fetching or overwriting the selected surface", async () => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  mocks.selection = null
  mocks.renderedMessages = [{ id: "chosen", message: "Chosen answer", isBot: true }]
  const ensureServerChatHistoryId = vi.fn()
  renderHook(() => useServerChatLoader({
    ensureServerChatHistoryId,
    notification: { error: vi.fn() },
    t: ((key: string) => key) as unknown as TFunction,
    enabled: false
  }))
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(mocks.listChatMessages).not.toHaveBeenCalled()
  expect(mocks.setMessages).not.toHaveBeenCalled()
  expect(mocks.setHistory).not.toHaveBeenCalled()
  expect(ensureServerChatHistoryId).not.toHaveBeenCalled()
  vi.useRealTimers()
})
it("holds native fork owner qualification before any ambient settings import and uses scoped metadata", async () => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  const held = deferred<boolean>()
  let ready = false
  mocks.store.serverChatId = "child"
  mocks.store.serverChatAssistantKind = null
  mocks.store.serverChatCharacterId = null
  mocks.store.serverChatMetaLoaded = true
  mocks.selection = {fence: () => () => true, settingsMode: () => ready ? "fork" : "pending",
    loadConversation: vi.fn(() => held.promise), getCurrent: () => ({owner: {kind: "native", conversation_id: "child", validate_lease: () => true},
      capture: {status: "captured"}, forkSettings: {authorNote: "server only"}})}
  renderHook(() => useServerChatLoader({ensureServerChatHistoryId: vi.fn(), notification: {error: vi.fn()}, t: ((key: string) => key) as any}))
  await act(async () => {await vi.advanceTimersByTimeAsync(300)})
  expect(mocks.syncChatSettingsForServerChat).not.toHaveBeenCalled()
  expect(mocks.initialize).not.toHaveBeenCalled()
  expect(mocks.listChatMessages).not.toHaveBeenCalled()
  await act(async () => {ready = true; held.resolve(true); await vi.runOnlyPendingTimersAsync()})
  expect(mocks.syncChatSettingsForServerChat).not.toHaveBeenCalled()
  expect(mocks.initialize).not.toHaveBeenCalled()
  expect(mocks.listChatMessages).not.toHaveBeenCalled()
  vi.useRealTimers()
})

it.each(["legacy_review_required", "unsupported_history_capability"])("a qualified read-only %s capture still loads the chat", async (status) => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  const capture = mocks.captureHistorySnapshot.getMockImplementation()!
  mocks.captureHistorySnapshot.mockImplementationOnce(async (...args) => ({
    ...await capture(...args), status, code: status
  }))
  mocks.store.serverChatId = "legacy"
  mocks.store.serverChatAssistantKind = null
  mocks.store.serverChatCharacterId = null
  mocks.store.serverChatMetaLoaded = true
  mocks.store.temporaryChat = false
  mocks.renderedMessages = []
  mocks.initialize.mockResolvedValue(undefined)
  mocks.listChatMessages.mockResolvedValue([])
  mocks.syncChatSettingsForServerChat.mockResolvedValue(null)
  const mounted = renderHook(() => {
    const controller = useHistorySelection()
    mocks.selection = controller
    useServerChatLoader({
      ensureServerChatHistoryId: vi.fn(),
      notification: { error: vi.fn() },
      t: ((key: string) => key) as any
    })
    return controller
  })
  await act(async () => {
    await mounted.result.current.open({
      kind: "native",
      owner_key: "owner",
      conversation_id: "legacy",
      validate_lease: () => true
    } as any)
  })
  await act(async () => {
    await vi.advanceTimersByTimeAsync(300)
  })
  expect(mounted.result.current.status).toBe(status)
  expect(mocks.syncChatSettingsForServerChat).toHaveBeenCalledWith({
    historyId: null,
    serverChatId: "legacy",
    scope: undefined,
    allowScratchFallback: false,
    requestScope: {
      config: { serverUrl: "http://server", authMode: "multi-user" },
      userId: "A"
    },
    signal: expect.any(AbortSignal),
    validate_lease: expect.any(Function)
  })
  expect(mocks.listChatMessages).toHaveBeenCalledOnce()
  mounted.unmount()
  vi.useRealTimers()
})

it.each(['scope', 'metadata missing', 'messages missing', 'late scope'] as const)('invalidates only the matching H1 owner after %s rejection', async scenario => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  mocks.store.serverChatId = 'rejected'
  mocks.store.serverChatMetaLoaded = scenario === 'messages missing'
  mocks.store.serverChatAssistantKind = null
  mocks.store.serverChatCharacterId = null
  mocks.store.temporaryChat = false
  mocks.renderedMessages = []
  mocks.initialize.mockResolvedValue(undefined)
  mocks.syncChatSettingsForServerChat.mockResolvedValue(null)
  const response = deferred<any>()
  mocks.getChat.mockImplementation(() => scenario === 'late scope' ? response.promise : scenario === 'metadata missing' ? Promise.reject(Object.assign(new Error('not found'), {status: 404})) : Promise.resolve({id: 'rejected', scope_type: 'workspace', workspace_id: 'foreign'}))
  mocks.listChatMessages.mockImplementation(() => scenario === 'messages missing' ? Promise.reject(Object.assign(new Error('not found'), {status: 404})) : Promise.resolve([]))
  const notification = {error: vi.fn()}
  const mounted = renderHook(() => {
    const control = useHistorySelection()
    mocks.selection = control
    useServerChatLoader({ensureServerChatHistoryId: vi.fn(), notification, t: ((key: string) => key) as any})
    return control
  })
  await act(async () => { await mounted.result.current.open({kind: 'native', owner_key: 'owner', conversation_id: 'rejected', validate_lease: () => true} as any) })
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  if (scenario === 'late scope') {
    await act(async () => { await mounted.result.current.open({kind: 'native', owner_key: 'owner', conversation_id: 'later', validate_lease: () => true} as any); response.resolve({id: 'rejected', scope_type: 'workspace', workspace_id: 'foreign'}) })
    expect(mounted.result.current.getCurrent().owner).toMatchObject({kind: 'native', conversation_id: 'later'})
    expect(mocks.store.setServerChatLoadState).not.toHaveBeenCalledWith('failed')
  } else {
    expect(mounted.result.current.getCurrent().owner).toEqual({kind: 'unavailable', code: scenario === 'scope' ? 'server_chat_scope_mismatch' : 'server_chat_not_found'})
    expect(mocks.store.setServerChatLoadState).toHaveBeenCalledWith('failed')
  }
  expect(mocks.store.setServerChatId).not.toHaveBeenCalledWith(null)
  mounted.unmount()
  vi.useRealTimers()
})


it("does not automatically reacquire an invalidated native owner or hydrate its settings", async () => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  mocks.store.serverChatId = "child"
  mocks.store.serverChatMetaLoaded = true
  const loadConversation = vi.fn(async () => true)
  mocks.selection = {
    fence: () => () => true, settingsMode: () => "pending",
    canAutomaticallyLoad: () => false, loadConversation,
    getCurrent: () => ({ error: "request_config_scope_changed", owner: {
      kind: "native", conversation_id: "child", validate_lease: () => false,
    } }),
  }
  renderHook(() => useServerChatLoader({ ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((key: string) => key) as any }))
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(loadConversation).not.toHaveBeenCalled()
  expect(mocks.syncChatSettingsForServerChat).not.toHaveBeenCalled()
  expect(mocks.listChatMessages).not.toHaveBeenCalled()
  expect(mocks.setMessages).not.toHaveBeenCalled()
  vi.useRealTimers()
})

it.each(["child", "another-chat"])("reopens deliberately selected %s once after owner invalidation", async chatId => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  usePlaygroundSessionStore.getState().clearSession()
  mocks.store.serverChatId = chatId
  mocks.store.serverChatMetaLoaded = true
  mocks.renderedMessages = []
  mocks.listChatMessages.mockResolvedValue([])
  let valid = false
  const loadConversation = vi.fn(async () => { valid = true; return true })
  mocks.selection = {
    fence: () => () => valid,
    settingsMode: () => valid ? "normal" : "pending",
    canAutomaticallyLoad: () => valid, loadConversation,
    getCurrent: () => ({ capture: valid ? { status: "legacy_review_required" } : null, owner: { kind: "native", conversation_id: chatId, validate_lease: () => valid } }),
  }
  const notification = { error: vi.fn() }
  const ensureServerChatHistoryId = vi.fn()
  const t = ((key: string) => key) as any
  const mounted = renderHook(() => useServerChatLoader({ ensureServerChatHistoryId, notification, t }))
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(loadConversation).not.toHaveBeenCalled()
  await act(async () => {
    usePlaygroundSessionStore.getState().requestServerChatSelection(chatId)
  })
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(loadConversation).toHaveBeenCalledExactlyOnceWith({ serverChatId: chatId, scope: undefined, temporary: mocks.store.temporaryChat, isCurrent: expect.any(Function) }, null, expect.any(Function))
  expect(mocks.listChatMessages).toHaveBeenCalled()
  valid = false
  mounted.rerender()
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(loadConversation).toHaveBeenCalledTimes(1)
  mounted.unmount()
  usePlaygroundSessionStore.getState().clearSession()
  vi.useRealTimers()
})

it("discards deliberate reopen intent when account state clears before the load starts", async () => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  mocks.store.serverChatId = "child"
  const loadConversation = vi.fn(async () => true)
  mocks.selection = { fence: () => () => false, canAutomaticallyLoad: () => false, loadConversation }
  const mounted = renderHook(() => useServerChatLoader({ ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((key: string) => key) as any }))
  await act(async () => { usePlaygroundSessionStore.getState().requestServerChatSelection("child") })
  await act(async () => { usePlaygroundSessionStore.getState().clearSession() })
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(loadConversation).not.toHaveBeenCalled()
  mounted.unmount()
  vi.useRealTimers()
})

it.each([
  [false, null],
  [true, null],
  [false, "5"]
])("TASK-13389 temporary mode reads a saved server chat with zero durable writes (prior temporary owner: %s, character: %s)", async (prior, characterId) => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  mocks.store.serverChatId = "saved"
  mocks.store.serverChatAssistantKind = characterId ? "character" : null
  mocks.store.serverChatCharacterId = characterId
  mocks.store.serverChatMetaLoaded = true
  mocks.store.temporaryChat = true
  mocks.renderedMessages = []
  mocks.initialize.mockResolvedValue(undefined)
  mocks.syncChatSettingsForServerChat.mockResolvedValue(null)
  mocks.listChatMessages.mockResolvedValue([{id: "answer", role: "assistant", content: "Saved answer", version: 1}])
  const ensureServerChatHistoryId = vi.fn()
  const mounted = renderHook(() => {
    const control = useHistorySelection()
    mocks.selection = control
    useServerChatLoader({ensureServerChatHistoryId, notification: {error: vi.fn()}, t: ((key: string) => key) as any})
    return control
  })
  if (prior) await act(async () => { await mounted.result.current.loadConversation({temporary: true}) })
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(mocks.setMessages).toHaveBeenCalledWith([expect.objectContaining({message: "Saved answer", serverMessageId: "answer"})])
  expect(mocks.store.setServerChatLoadState).toHaveBeenLastCalledWith("loaded")
  expect(mocks.store.setServerChatLoadState).not.toHaveBeenCalledWith("failed")
  // The owner stays unsupported, so sends/edits keep refusing local durability.
  expect(mounted.result.current.getCurrent().owner).toEqual({kind: "unavailable", code: "temporary_history_unavailable"})
  expect(mocks.ensureLocalProfileId).not.toHaveBeenCalled()
  expect(mocks.saveHistoryBookmark).not.toHaveBeenCalled()
  expect(mocks.captureHistorySnapshot).not.toHaveBeenCalled()
  expect(ensureServerChatHistoryId).not.toHaveBeenCalled()
  expect(mocks.reconcileServerChatMirror).not.toHaveBeenCalled()
  expect(mocks.linkServerChatMirror).not.toHaveBeenCalled()
  expect(mocks.syncChatSettingsForServerChat).not.toHaveBeenCalled()
  // The selected assistant is persisted to extension storage, so a temporary read leaves it alone.
  expect(mocks.setSelectedAssistant).not.toHaveBeenCalled()
  mounted.unmount()
  vi.useRealTimers()
})

it("reads saved history through the actual Temporary selector without granting ownership", async () => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  const actual = await vi.importActual<typeof import("@/store/option")>("@/store/option")
  actual.useStoreMessageOption.getState().startNewChatDraft(true)
  const draft = actual.useStoreMessageOption.getState().chatDraftAddress
  mocks.store.serverChatId = null
  mocks.store.temporaryChat = true
  mocks.store.serverChatMetaLoaded = true
  mocks.store.setServerChatId.mockImplementation(id => { mocks.store.serverChatId = id })
  mocks.listChatMessages.mockResolvedValue([{ id: "answer", role: "assistant", content: "Saved answer", version: 1 }])
  const mounted = renderHook(() => {
    const control = useHistorySelection()
    mocks.selection = control
    useServerChatLoader({ ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((key: string) => key) as TFunction })
    return { control, select: useSelectServerChat() }
  }, { wrapper: ({ children }) => <MemoryRouter>{children}</MemoryRouter> })
  act(() => mounted.result.current.select({ id: "saved", title: "Saved", created_at: "2026-01-01T00:00:00Z" }))
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(mocks.setMessages).toHaveBeenCalledWith([expect.objectContaining({ message: "Saved answer" })])
  expect(mocks.store.setServerChatLoadState).toHaveBeenLastCalledWith("loaded")
  expect(mounted.result.current.control.getCurrent().owner).toEqual({ kind: "unavailable", code: "temporary_history_unavailable" })
  expect(actual.useStoreMessageOption.getState().chatDraftAddress).toBe(draft)
  expect(mocks.saveHistoryBookmark).not.toHaveBeenCalled()
  expect(mocks.reconcileServerChatMirror).not.toHaveBeenCalled()
  expect(mocks.linkServerChatMirror).not.toHaveBeenCalled()
  mounted.unmount()
  mocks.store.setServerChatId.mockReset()
  usePlaygroundSessionStore.getState().clearSession()
  vi.useRealTimers()
})

it("TASK-13389 temporary read of a missing saved chat reports failure instead of hanging", async () => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  mocks.store.serverChatId = "gone"
  mocks.store.serverChatAssistantKind = null
  mocks.store.serverChatCharacterId = null
  mocks.store.serverChatMetaLoaded = true
  mocks.store.temporaryChat = true
  mocks.renderedMessages = []
  mocks.initialize.mockResolvedValue(undefined)
  mocks.listChatMessages.mockRejectedValue(Object.assign(new Error("not found"), {status: 404}))
  const mounted = renderHook(() => {
    const control = useHistorySelection()
    mocks.selection = control
    useServerChatLoader({ensureServerChatHistoryId: vi.fn(), notification: {error: vi.fn()}, t: ((key: string) => key) as any})
  })
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(mocks.store.setServerChatLoadState).toHaveBeenLastCalledWith("failed")
  expect(mocks.store.setServerChatLoadError).toHaveBeenLastCalledWith(
    "server_chat_not_found",
    "common:requestError.checkChatAvailability"
  )
  expect(mocks.ensureLocalProfileId).not.toHaveBeenCalled()
  mounted.unmount()
  vi.useRealTimers()
})

it("reloads canonical metadata after a successful deliberate selection unmounts and remounts", async () => {
  vi.useFakeTimers()
  vi.clearAllMocks()
  usePlaygroundSessionStore.getState().clearSession()
  const actual = await vi.importActual<typeof import("@/store/option")>("@/store/option")
  actual.useStoreMessageOption.getState().startNewChatDraft(false)
  mocks.store.serverChatId = null
  mocks.store.temporaryChat = false
  mocks.store.serverChatMetaLoaded = false
  mocks.store.serverChatAssistantKind = null
  mocks.store.serverChatCharacterId = null
  mocks.store.setServerChatId.mockImplementation(id => { mocks.store.serverChatId = id })
  mocks.initialize.mockResolvedValue(undefined)
  mocks.listChatMessages.mockResolvedValue([])
  mocks.syncChatSettingsForServerChat.mockResolvedValue(null)
  mocks.getChat.mockResolvedValue({ id: "B", title: "Before departure", scope_type: "global", version: 1 })
  mocks.captureHistorySnapshot.mockImplementation(async (owner, incoming) => {
    const view = { ...incoming, owner_key: "native-B" }
    const snapshot: HistorySelectionSnapshotV1 = {
      version: 1, owner_key: "native-B", conversation_id: owner.conversation_id,
      nodes: [], source_digest: "source", storage_context_digest: "storage",
      fences: { conversation: "1", history: "1", settings: "1" },
      interpretation_status: { kind: "parent_graph_v1" }
    }
    const result = resolveHistorySelection(snapshot, view, "send", "")
    if (result.status !== "ready") return { ...result, view, snapshot }
    return { status: "captured", view, snapshot, rows: result.rows, selected_content: [], storage_context_digest: "storage", purpose: "send" }
  })
  const options = { ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((key: string) => key) as TFunction }
  const mount = () => renderHook(() => {
    const control = useHistorySelection()
    mocks.selection = control
    useServerChatLoader(options)
    return { control, select: useSelectServerChat() }
  }, { wrapper: MemoryRouter })
  let mounted = mount()
  act(() => mounted.result.current.select({ id: "B", title: "B", created_at: "2026-01-01T00:00:00Z" }))
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(mocks.store.setServerChatTitle).toHaveBeenCalledWith("Before departure")
  const address = actual.useStoreMessageOption.getState().chatDraftAddress
  expect(address).toMatchObject({ kind: "native", id: "B" })
  mounted.unmount()
  mocks.store.setServerChatTitle.mockClear()
  mocks.getChat.mockResolvedValue({ id: "B", title: "Changed while away", scope_type: "global", version: 2 })
  mounted = mount()
  await act(async () => { await vi.advanceTimersByTimeAsync(300) })
  expect(mocks.store.setServerChatTitle).toHaveBeenCalledWith("Changed while away")
  expect(hasCurrentServerChatSelection("B")).toBe(false)
  expect(actual.useStoreMessageOption.getState().chatDraftAddress).toEqual(address)
  mounted.unmount()
  mocks.store.setServerChatId.mockReset()
  usePlaygroundSessionStore.getState().clearSession()
  vi.useRealTimers()
})

it("does not automatically retry a missing saved chat after its first history capture", async () => {
  vi.useFakeTimers()
  const previousCapture = mocks.captureHistorySnapshot.getMockImplementation()
  const previousStore = { ...mocks.store }
  vi.clearAllMocks()
  usePlaygroundSessionStore.getState().clearSession()
  Object.assign(mocks.store, {
    serverChatId: "trashed-chat",
    serverChatMetaLoaded: false,
    temporaryChat: false
  })
  mocks.captureHistorySnapshot.mockRejectedValue(Object.assign(new Error("Chat not found"), { status: 404 }))
  const select = () => usePlaygroundSessionStore.getState().requestServerChatSelection("trashed-chat", () => false)
  select()
  const mounted = renderHook(() => {
    const control = useHistorySelection()
    mocks.selection = control
    useServerChatLoader({ ensureServerChatHistoryId: vi.fn(), notification: { error: vi.fn() }, t: ((key: string) => key) as TFunction })
  })
  try {
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    expect(mocks.captureHistorySnapshot).toHaveBeenCalledTimes(1)

    mounted.rerender()
    await act(async () => { await vi.advanceTimersByTimeAsync(900) })
    expect(mocks.captureHistorySnapshot).toHaveBeenCalledTimes(1)

    act(select)
    await act(async () => { await vi.advanceTimersByTimeAsync(300) })
    expect(mocks.captureHistorySnapshot).toHaveBeenCalledTimes(2)
  } finally {
    mounted.unmount()
    mocks.selection = null
    Object.assign(mocks.store, previousStore)
    mocks.captureHistorySnapshot.mockReset()
    if (previousCapture) mocks.captureHistorySnapshot.mockImplementation(previousCapture)
    usePlaygroundSessionStore.getState().clearSession()
    vi.useRealTimers()
  }
})
