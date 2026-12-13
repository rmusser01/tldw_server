// @vitest-environment jsdom
import { act, renderHook, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  selection: null as any,
  getSessionFiles: vi.fn(),
  scopeSignal: new AbortController(),
  loadSnapshot: vi.fn(),
  assistantLoading: false,
  getConfig: vi.fn(),
  getFullChatData: vi.fn(),
  getPromptById: vi.fn(),
  setSystemPrompt: vi.fn(),
  setSelectedAssistant: vi.fn(),
  resolveOwner: vi.fn(),
  readAssistant: vi.fn()
}))
vi.mock("@/services/service-prompts", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/services/service-prompts")>(),
  resolveServicePromptScope: () => mocks.resolveOwner(),
  loadServicePromptSnapshot: (...args: unknown[]) => mocks.loadSnapshot(...args)
}))

vi.mock("@/hooks/chat/useHistorySelection", () => ({ useHistorySelectionContext: () => mocks.selection }))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getConfig: mocks.getConfig
  }
}))

vi.mock("@/db/dexie/helpers", () => ({
  formatToChatHistory: vi.fn(() => []),
  formatToMessage: vi.fn(() => []),
  getFullChatData: (...args: unknown[]) => mocks.getFullChatData(...args),
  getSessionFiles: (...args: unknown[]) => mocks.getSessionFiles(...args),
  getPromptById: (...args: unknown[]) => mocks.getPromptById(...args)
}))

vi.mock("@/store/model", () => ({
  useStoreChatModelSettings: () => ({
    setSystemPrompt: mocks.setSystemPrompt
  })
}))

vi.mock("@/services/chat-surface-scope", () => ({
  buildChatSurfaceScopeKeyFromConfig: () => "global"
}))

vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => ({
    serverUrl: "http://127.0.0.1:8000",
    lastConfigUpdatedAt: 0
  })
}))

vi.mock("@/hooks/useSelectedAssistant", () => ({
  useSelectedAssistant: () => [null, mocks.setSelectedAssistant, { isLoading: mocks.assistantLoading, readSelection: mocks.readAssistant }]
}))

import { usePlaygroundSessionPersistence } from "../usePlaygroundSessionPersistence"
import { useSelectServerChat } from "../chat/useSelectServerChat"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { chatDraftOwnerKey } from "@/hooks/useChatDraftOwner"
import type { ServerChatSummary } from "@/services/tldw/TldwApiClient"
import { buildQueuedRequest } from "@/utils/chat-request-queue"

describe("usePlaygroundSessionPersistence", () => {
  beforeEach(() => {
    mocks.scopeSignal = new AbortController()
    mocks.assistantLoading = false
    mocks.resolveOwner.mockReset().mockResolvedValue({ config: { serverUrl: "http://chat.test", authMode: "multi-user" }, userId: "bob", clientPrincipalVerified: true, scopeKey: "global" })
    mocks.readAssistant.mockReset().mockResolvedValue(null)
    localStorage.clear()
    mocks.selection = null
    mocks.getSessionFiles.mockResolvedValue([])
    vi.clearAllMocks()
    mocks.loadSnapshot.mockReset().mockImplementation(async () => ({
      requestScope: { config: { serverUrl: "http://chat.test", authMode: "multi-user" }, userId: "bob" },
      scopeSignal: mocks.scopeSignal.signal, scopeInvalidatedSignal: mocks.scopeSignal.signal,
      release: vi.fn()
    }))
    mocks.getConfig.mockResolvedValue(null)
    mocks.getFullChatData.mockResolvedValue(null)
    mocks.setSelectedAssistant.mockReset()
    useStoreMessageOption.setState({
      chatDraftAddress: null,
      chatDraftRevision: 0,
      chatDraftTransition: null,
      history: [],
      messages: [],
      historyId: null,
      serverChatId: null,
      serverChatTitle: null,
      serverChatAssistantKind: null,
      serverChatAssistantId: null,
      serverChatCharacterId: null,
      serverChatPersonaMemoryMode: null,
      serverChatMetaLoaded: false,
      chatMode: "normal",
      webSearch: false,
      compareMode: false,
      compareSelectedModels: [],
      fileRetrievalEnabled: false,
      ragMediaIds: null,
      ragSearchMode: "hybrid",
      ragTopK: null,
      ragEnableGeneration: true,
      ragEnableCitations: true,
      queuedMessages: [],
      temporaryChat: false
    })
    usePlaygroundSessionStore.getState().clearSession()
  })

  it.each(["immediate", "debounced", "departure"])("does not repin A when its held %s save completes after a new draft", async path => {
    const ownerHash = chatDraftOwnerKey(await mocks.resolveOwner())
    useStoreMessageOption.setState({ serverChatId: "A", ...(path === "immediate" ? {
      serverChatAssistantKind: "character", serverChatAssistantId: "7", serverChatCharacterId: "7"
    } : {}) })
    let release!: (value: unknown) => void
    if (path === "immediate") mocks.readAssistant.mockImplementation(() => new Promise(resolve => { release = resolve }))
    const view = renderHook(() => usePlaygroundSessionPersistence())
    await waitFor(() => expect(view.result.current.sessionScopeReady).toBe(true))
    if (path === "immediate") await waitFor(() => expect(mocks.readAssistant).toHaveBeenCalled())
    else {
      await waitFor(() => expect(usePlaygroundSessionStore.getState().serverChatId).toBe("A"))
      mocks.getConfig.mockImplementation(() => new Promise(resolve => { release = resolve }))
      if (path === "departure") view.unmount()
      await waitFor(() => expect(release).toBeTypeOf("function"), { timeout: 2500 })
    }
    let address = useStoreMessageOption.getState().chatDraftAddress
    act(() => {
      const state = useStoreMessageOption.getState()
      state.setServerChatId(null)
      state.setHistoryId(null)
      state.startNewChatDraft()
      address = useStoreMessageOption.getState().chatDraftAddress
      // A later mounted view publishes its validated locator without cancelling this old save.
      usePlaygroundSessionStore.getState().saveSession({ historyId: null, serverChatId: null,
        chatDraftHandle: { address: address!, ownerHash }, scopeKey: "global" })
    })
    await act(async () => { release(path === "immediate" ? { kind: "character", id: "7", name: "A character", metadata: { selectionMode: "tracked" } } : null); await Promise.resolve() })
    expect(usePlaygroundSessionStore.getState().serverChatId).toBeNull()
    expect(useStoreMessageOption.getState().chatDraftAddress).toBe(address)
    if (path !== "departure") view.unmount()
  })

  it.each(["immediate", "debounced"])("does not resurrect consumed queued work in the same chat after held %s save", async path => {
    useStoreMessageOption.setState({ serverChatId: "A", serverChatAssistantKind: "character", serverChatAssistantId: "7", serverChatCharacterId: "7" })
    useStoreMessageOption.getState().setQueuedMessages([buildQueuedRequest({ id: "old-queue", clientRequestId: "old-request", message: "Already consumed" })])
    let release!: (value: unknown) => void
    if (path === "immediate") mocks.readAssistant.mockImplementation(() => new Promise(resolve => { release = resolve }))
    const view = renderHook(() => usePlaygroundSessionPersistence())
    await waitFor(() => expect(view.result.current.sessionScopeReady).toBe(true))
    if (path === "immediate") await waitFor(() => expect(release).toBeTypeOf("function"))
    else {
      await waitFor(() => expect(usePlaygroundSessionStore.getState().serverChatId).toBe("A"))
      mocks.getConfig.mockImplementation(() => new Promise(resolve => { release = resolve }))
      await waitFor(() => expect(release).toBeTypeOf("function"), { timeout: 2500 })
    }
    act(() => {
      useStoreMessageOption.getState().setQueuedMessages([])
      useStoreMessageOption.getState().setWebSearch(true)
      usePlaygroundSessionStore.getState().saveSession({ serverChatId: "A", queuedMessages: [], webSearch: true })
    })
    await act(async () => { release(null); await Promise.resolve() })
    expect(usePlaygroundSessionStore.getState().queuedMessages).toEqual([])
    expect(usePlaygroundSessionStore.getState().webSearch).toBe(true)
    view.unmount()
  })

  it.each(["transcript", "New", "account"])(
    "does not resurrect a held Temporary save after %s",
    async (boundary) => {
      act(() => {
        const state = useStoreMessageOption.getState()
        state.setTemporaryChat(true)
        state.startNewChatDraft(true)
        state.setHistoryId("temp")
        state.setHistory([{ role: "assistant", content: "INITIAL TEMP" }])
        state.setMessages([
          { isBot: true, name: "Assistant", message: "INITIAL TEMP", sources: [] }
        ])
      })
      const view = renderHook(() => usePlaygroundSessionPersistence())
      await waitFor(() =>
        expect(
          usePlaygroundSessionStore.getState().temporaryTranscript?.messages[0]
            ?.message
        ).toBe("INITIAL TEMP")
      )
      let release!: (value: null) => void
      mocks.getConfig.mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            release = resolve
          })
      )
      act(() => {
        useStoreMessageOption
          .getState()
          .setHistory([{ role: "assistant", content: "OLD HELD TEMP" }])
        useStoreMessageOption.getState().setMessages([
          {
            isBot: true,
            name: "Assistant",
            message: "OLD HELD TEMP",
            sources: []
          }
        ])
      })
      await waitFor(() => expect(release).toBeTypeOf("function"), {
        timeout: 2500
      })
      act(() => {
        const state = useStoreMessageOption.getState()
        if (boundary === "transcript") {
          state.setHistory([{ role: "assistant", content: "LATEST TEMP" }])
          state.setMessages([
            {
              isBot: true,
              name: "Assistant",
              message: "LATEST TEMP",
              sources: []
            }
          ])
        } else if (boundary === "New") {
          state.setTemporaryChat(false)
          state.startNewChatDraft(false)
          state.setHistoryId(null)
          state.setHistory([])
          state.setMessages([])
          usePlaygroundSessionStore.getState().clearSession()
        } else {
          mocks.scopeSignal.abort()
          window.dispatchEvent(
            new CustomEvent("tldw:auth-principal-changed", {
              detail: { kind: "logout" }
            })
          )
        }
      })
      act(() => window.dispatchEvent(new Event("pagehide")))
      await act(async () => {
        release(null)
        await Promise.resolve()
      })
      expect(
        usePlaygroundSessionStore.getState().temporaryTranscript?.messages[0]
          ?.message ?? null
      ).toBe(boundary === "transcript" ? "LATEST TEMP" : null)
      view.unmount()
    }
  )

  it("preserves a saved selection and queue when identity verification is unavailable, then retries", async () => {
    const saved = { historyId: "bob-history", serverChatId: "bob-chat", scopeKey: "global",
      queuedMessages: [buildQueuedRequest({ id: "queued-bob", clientRequestId: "request-bob", message: "Private queued question" })] }
    usePlaygroundSessionStore.getState().saveSession(saved)
    mocks.loadSnapshot.mockRejectedValueOnce(new TypeError("Failed to fetch"))
    mocks.getFullChatData.mockResolvedValue({ historyInfo: {
      id: saved.historyId, server_chat_id: saved.serverChatId,
      server_scope_key: '["http://chat.test","multi-user","manual",null,"bob",null]'
    }, messages: [] })
    const view = renderHook(() => usePlaygroundSessionPersistence())
    await waitFor(() => expect(view.result.current.sessionScopeReady).toBe(true))
    await act(async () => { expect(await view.result.current.restoreSession()).toBe("cancelled") })
    expect(usePlaygroundSessionStore.getState()).toMatchObject(saved)
    expect(useStoreMessageOption.getState()).toMatchObject({ historyId: null, messages: [], queuedMessages: [] })
    await act(async () => { expect(await view.result.current.restoreSession()).toBe("restored") })
    expect(useStoreMessageOption.getState()).toMatchObject({ historyId: saved.historyId, serverChatId: saved.serverChatId })
    view.unmount()
  })

  it("does not clear a replacement session when an old identity lookup rejects", async () => {
    let reject!: (error: Error) => void
    mocks.loadSnapshot.mockImplementationOnce(() => new Promise((_, rejectPromise) => { reject = rejectPromise }))
    usePlaygroundSessionStore.getState().saveSession({ historyId: "old-history", serverChatId: "old-chat", scopeKey: "global" })
    const view = renderHook(() => usePlaygroundSessionPersistence())
    await waitFor(() => expect(view.result.current.sessionScopeReady).toBe(true))
    let pending!: ReturnType<typeof view.result.current.restoreSession>
    act(() => { pending = view.result.current.restoreSession() })
    await waitFor(() => expect(mocks.loadSnapshot).toHaveBeenCalled())
    act(() => {
      usePlaygroundSessionStore.getState().cancelPendingRestore()
      usePlaygroundSessionStore.getState().saveSession({ historyId: "new-history", serverChatId: "new-chat", scopeKey: "global" })
    })
    await act(async () => { reject(new TypeError("Failed to fetch")); expect(await pending).toBe("cancelled") })
    expect(usePlaygroundSessionStore.getState()).toMatchObject({ historyId: "new-history", serverChatId: "new-chat" })
    view.unmount()
  })

  it.each(['["http://chat.test","multi-user","manual",null,"alice",null]', undefined])("does not trust a saved selection pointing to a foreign or unowned cache (%s)", async owner => {
    mocks.getFullChatData.mockResolvedValue({ historyInfo: {
      id: "alice-history", title: "ALICE PRIVATE TITLE", server_chat_id: "alice-chat",
      server_scope_key: owner, last_used_prompt: { prompt_content: "ALICE SECRET PROMPT" }
    }, messages: [{ role: "user", content: "ALICE PRIVATE TRANSCRIPT" }] })
    usePlaygroundSessionStore.getState().saveSession({ historyId: "alice-history", serverChatId: "alice-chat", scopeKey: "global" })
    const view = renderHook(() => usePlaygroundSessionPersistence())
    await waitFor(() => expect(view.result.current.sessionScopeReady).toBe(true))
    await act(async () => { await view.result.current.restoreSession() })
    expect(useStoreMessageOption.getState()).toMatchObject({ historyId: null, serverChatId: null, serverChatTitle: null, messages: [], history: [] })
    expect(mocks.setSystemPrompt).not.toHaveBeenCalled()
    view.unmount()
  })

  it("waits for the assistant account before restoring a saved conversation", async () => {
    mocks.assistantLoading = true
    const legacySession = {
      historyId: null, serverChatId: "saved-chat", serverChatTitle: "Saved",
      chatMode: "normal" as const, scopeKey: "global"
    }
    usePlaygroundSessionStore.getState().saveSession(legacySession)
    const view = renderHook(() => usePlaygroundSessionPersistence())
    await act(async () => { await Promise.resolve() })
    expect(view.result.current.sessionScopeReady).toBe(false)
    await expect(view.result.current.restoreSession()).resolves.toBe("cancelled")
    expect(useStoreMessageOption.getState().serverChatId).toBeNull()
    mocks.assistantLoading = false
    view.rerender()
    await waitFor(() => expect(view.result.current.sessionScopeReady).toBe(true))
    await act(async () => { await expect(view.result.current.restoreSession()).resolves.toBe("restored") })
    expect(useStoreMessageOption.getState().serverChatId).toBe("saved-chat")
  })

  it("does not stamp a pending private session save with the next account on unmount", async () => {
    useStoreMessageOption.setState({ serverChatId: "alice-private-chat", serverChatTitle: "Alice title" })
    const view = renderHook(() => usePlaygroundSessionPersistence())
    await waitFor(() => expect(view.result.current.sessionScopeReady).toBe(true))
    let resolveConfig!: (config: null) => void
    mocks.getConfig.mockImplementation(() => new Promise(resolve => { resolveConfig = resolve }))
    view.unmount()
    act(() => window.dispatchEvent(new CustomEvent("tldw:auth-principal-changed", { detail: { kind: "logout" } })))
    await act(async () => { resolveConfig(null) })
    expect(usePlaygroundSessionStore.getState().serverChatId).toBeNull()
  })

  it("restores a persisted server-backed character chat even without local Dexie history", async () => {
    useStoreMessageOption.setState({
      historyId: "stale-local-history",
      history: [{ role: "user", content: "stale local message" }],
      messages: [
        {
          isBot: false,
          name: "User",
          role: "user",
          message: "stale local message",
          sources: []
        }
      ]
    })
    usePlaygroundSessionStore.getState().saveSession({
      historyId: null,
      serverChatId: "character-chat-42",
      trackedAssistantSelection: {
        kind: "character",
        id: "char-42",
        name: "Captain Redwood",
        metadata: {
          selectionMode: "tracked"
        }
      },
      trackedAssistantKind: "character",
      trackedAssistantId: "char-42",
      trackedCharacterId: "char-42",
      trackedAssistantDisplayName: "Captain Redwood",
      trackedAssistantAvatarUrl: null,
      serverChatPersonaMemoryMode: null,
      scopeKey: "global",
      chatMode: "normal",
      webSearch: false,
      compareMode: false,
      compareSelectedModels: [],
      ragMediaIds: null,
      ragSearchMode: "hybrid",
      ragTopK: null,
      ragEnableGeneration: true,
      ragEnableCitations: true,
      queuedMessages: []
    })

    const { result } = renderHook(() => usePlaygroundSessionPersistence())

    await waitFor(() => {
      expect(result.current.sessionScopeReady).toBe(true)
    })

    await expect(result.current.restoreSession()).resolves.toBe("restored")

    await waitFor(() => {
      expect(useStoreMessageOption.getState().serverChatId).toBe(
        "character-chat-42"
      )
      expect(useStoreMessageOption.getState().serverChatAssistantKind).toBe(
        "character"
      )
      expect(useStoreMessageOption.getState().serverChatCharacterId).toBe(
        "char-42"
      )
      expect(useStoreMessageOption.getState().serverChatMetaLoaded).toBe(false)
      expect(mocks.setSelectedAssistant).toHaveBeenCalledWith(
        {
          kind: "character",
          id: "char-42",
          name: "Captain Redwood",
          metadata: {}
        },
        expect.objectContaining({ isCurrent: expect.any(Function) })
      )
    })
    expect(useStoreMessageOption.getState().historyId).toBeNull()
    expect(useStoreMessageOption.getState().history).toEqual([])
    expect(useStoreMessageOption.getState().messages).toEqual([])
    expect(mocks.getFullChatData).not.toHaveBeenCalled()
  })

  it.each([
    { cachedServerId: "persona-chat-7", expectedTitle: "Tracked persona chat" },
    { cachedServerId: "different-chat", expectedTitle: null }
  ])("restores matching cached title while leaving server metadata pending ($cachedServerId)", async ({ cachedServerId, expectedTitle }) => {
    mocks.getFullChatData.mockResolvedValue({
      historyInfo: {
        server_scope_key: '["http://chat.test","multi-user","manual",null,"bob",null]',
        title: "Tracked persona chat",
        server_chat_id: cachedServerId
      },
      messages: [
        {
          id: "message-1",
          role: "user",
          content: "hello"
        }
      ]
    })

    usePlaygroundSessionStore.getState().saveSession({
      historyId: "local-history-7",
      serverChatId: "persona-chat-7",
      trackedAssistantSelection: {
        kind: "persona",
        id: "persona-7",
        name: "Garden Helper",
        metadata: {
          selectionMode: "tracked"
        }
      },
      trackedAssistantKind: "persona",
      trackedAssistantId: "persona-7",
      trackedCharacterId: null,
      trackedAssistantDisplayName: "Garden Helper",
      trackedAssistantAvatarUrl: null,
      serverChatPersonaMemoryMode: "read_only",
      scopeKey: "global",
      chatMode: "normal",
      webSearch: false,
      compareMode: false,
      compareSelectedModels: [],
      ragMediaIds: null,
      ragSearchMode: "hybrid",
      ragTopK: null,
      ragEnableGeneration: true,
      ragEnableCitations: true,
      queuedMessages: []
    })

    const { result } = renderHook(() => usePlaygroundSessionPersistence())

    await waitFor(() => {
      expect(result.current.sessionScopeReady).toBe(true)
    })

    await expect(result.current.restoreSession()).resolves.toBe("restored")

    await waitFor(() => {
      expect(useStoreMessageOption.getState().historyId).toBe("local-history-7")
      expect(useStoreMessageOption.getState().serverChatId).toBe("persona-chat-7")
      expect(useStoreMessageOption.getState().serverChatAssistantKind).toBe(
        "persona"
      )
      expect(useStoreMessageOption.getState().serverChatAssistantId).toBe(
        "persona-7"
      )
      expect(useStoreMessageOption.getState().serverChatPersonaMemoryMode).toBe(
        "read_only"
      )
      expect(useStoreMessageOption.getState().serverChatTitle).toBe(expectedTitle)
      expect(useStoreMessageOption.getState().serverChatMetaLoaded).toBe(false)
    })
  })

  it("preserves canonical metadata loaded while cached assistant persistence is pending", async () => {
    let releaseAssistantWrite: () => void = () => undefined
    mocks.setSelectedAssistant.mockReturnValue(
      new Promise<void>((resolve) => {
        releaseAssistantWrite = resolve
      })
    )
    usePlaygroundSessionStore.getState().saveSession({
      historyId: null,
      serverChatId: "restored-chat",
      trackedAssistantSelection: {
        kind: "character",
        id: "5",
        name: "Cached character",
        metadata: { selectionMode: "tracked" }
      },
      trackedAssistantKind: "character",
      trackedAssistantId: "5",
      trackedCharacterId: "5",
      scopeKey: "global",
      queuedMessages: []
    })
    const { result } = renderHook(() => usePlaygroundSessionPersistence())
    await waitFor(() => expect(result.current.sessionScopeReady).toBe(true))
    let restoring: ReturnType<typeof result.current.restoreSession> | undefined
    act(() => {
      restoring = result.current.restoreSession()
    })
    await waitFor(() => expect(mocks.setSelectedAssistant).toHaveBeenCalled())

    // A canonical server response may finish before the cached storage write.
    await act(async () => {
      const state = useStoreMessageOption.getState()
      state.setServerChatTitle("Canonical title")
      state.setServerChatCharacterId("6")
      state.setServerChatAssistantId("6")
      state.setServerChatMetaLoaded(true)
      releaseAssistantWrite()
      await expect(restoring).resolves.toBe("restored")
    })
    const state = useStoreMessageOption.getState()
    expect({
      title: state.serverChatTitle,
      assistantId: state.serverChatAssistantId,
      metaLoaded: state.serverChatMetaLoaded
    }).toEqual({
      title: "Canonical title",
      assistantId: "6",
      metaLoaded: true
    })
  })

  it("keeps an explicitly opened chat when startup restore begins after its loader completes", async () => {
    const session = usePlaygroundSessionStore.getState()
    session.saveSession({ serverChatId: "previous-chat", scopeKey: "global" })
    const { result } = renderHook(
      () => ({ persistence: usePlaygroundSessionPersistence(), select: useSelectServerChat() }),
      { wrapper: MemoryRouter }
    )
    await waitFor(() => expect(result.current.persistence.sessionScopeReady).toBe(true))

    await act(async () => {
      result.current.select({ id: "selected-chat", title: "Selected from Chats" } as ServerChatSummary)
      const intent = usePlaygroundSessionStore.getState().serverChatSelectionIntent
      expect(intent?.onLoaded?.({
        owner: { kind: "native", conversation_id: "selected-chat", validate_lease: () => true,
          request_scope: { config: { serverUrl: "http://chat.test", authMode: "multi-user" }, userId: "bob" } },
        view: { owner_key: "native-bob", conversation_id: "selected-chat", view_session_id: "view",
          interpretation: { kind: "parent_graph_v1" }, cursor: { kind: "empty" }, selection_revision: 1 }
      })).toBe(true)
      session.completeServerChatSelection(intent)
      expect(usePlaygroundSessionStore.getState().serverChatSelectionIntent).toBeNull()
      await expect(result.current.persistence.restoreSession()).resolves.toBe("cancelled")
    })
    expect(useStoreMessageOption.getState().serverChatId).toBe("selected-chat")
    expect(useStoreMessageOption.getState().serverChatTitle).toBe("Selected from Chats")
  })

  it("does not overwrite a server chat selected while session restore is in flight", async () => {
    let resolveChatData: (value: {
      historyInfo: Record<string, never>
      messages: Array<{ id: string; role: string; content: string }>
    }) => void = () => undefined
    const deferredChatData = new Promise<{
      historyInfo: Record<string, never>
      messages: Array<{ id: string; role: string; content: string }>
    }>((resolve) => {
      resolveChatData = resolve
    })
    mocks.getFullChatData.mockReturnValue(deferredChatData)
    usePlaygroundSessionStore.getState().saveSession({
      historyId: "persisted-history",
      serverChatId: "persisted-chat",
      scopeKey: "global",
      chatMode: "rag",
      ragMediaIds: [42],
      fileRetrievalEnabled: true,
      queuedMessages: []
    })

    const { result } = renderHook(
      () => ({
        persistence: usePlaygroundSessionPersistence(),
        selectServerChat: useSelectServerChat()
      }),
      { wrapper: MemoryRouter }
    )

    await waitFor(() => {
      expect(result.current.persistence.sessionScopeReady).toBe(true)
    })

    let restorePromise:
      | ReturnType<typeof result.current.persistence.restoreSession>
      | undefined
    act(() => {
      restorePromise = result.current.persistence.restoreSession()
    })
    await waitFor(() => {
      expect(mocks.getFullChatData).toHaveBeenCalledWith("persisted-history")
    })

    act(() => {
      result.current.selectServerChat({
        id: "selected-chat",
        title: "Selected from Chats",
        version: 1,
        state: "active",
        topic_label: null,
        cluster_id: null,
        source: "webui",
        external_ref: null
      } as ServerChatSummary)
    })
    await act(async () => {
      resolveChatData({
        historyInfo: {},
        messages: [
          { id: "persisted-message", role: "user", content: "stale" }
        ]
      })
      await expect(restorePromise).resolves.toBe("cancelled")
    })

    expect(useStoreMessageOption.getState().serverChatId).toBe("selected-chat")
    expect(useStoreMessageOption.getState().historyId).toBeNull()
    expect(useStoreMessageOption.getState().serverChatTitle).toBe("Selected from Chats")
    expect(useStoreMessageOption.getState().ragMediaIds).toBeNull()
    expect(useStoreMessageOption.getState().fileRetrievalEnabled).toBe(false)
  })

  it("reports cancellation when a server chat is selected during assistant persistence", async () => {
    let releaseAssistantWrite = () => undefined
    mocks.setSelectedAssistant.mockReturnValue(
      new Promise<void>((resolve) => {
        releaseAssistantWrite = resolve
      })
    )
    usePlaygroundSessionStore.getState().saveSession({
      historyId: null,
      serverChatId: "persisted-chat",
      trackedAssistantSelection: {
        kind: "persona",
        id: "persisted-persona",
        name: "Persisted Persona",
        metadata: { selectionMode: "tracked" }
      },
      trackedAssistantKind: "persona",
      trackedAssistantId: "persisted-persona",
      scopeKey: "global",
      queuedMessages: []
    })
    const { result } = renderHook(
      () => ({
        persistence: usePlaygroundSessionPersistence(),
        selectServerChat: useSelectServerChat()
      }),
      { wrapper: MemoryRouter }
    )
    await waitFor(() => {
      expect(result.current.persistence.sessionScopeReady).toBe(true)
    })

    let restorePromise:
      | ReturnType<typeof result.current.persistence.restoreSession>
      | undefined
    act(() => {
      restorePromise = result.current.persistence.restoreSession()
    })
    await waitFor(() => {
      expect(mocks.setSelectedAssistant).toHaveBeenCalledWith(
        expect.objectContaining({ id: "persisted-persona" }),
        expect.objectContaining({ isCurrent: expect.any(Function) })
      )
    })

    act(() => {
      result.current.selectServerChat({
        id: "explicit-chat",
        title: "Explicit chat",
        version: 1,
        state: "active",
        topic_label: null,
        cluster_id: null,
        source: "webui",
        external_ref: null
      } as ServerChatSummary)
      releaseAssistantWrite()
    })

    await expect(restorePromise).resolves.toBe("cancelled")
    expect(useStoreMessageOption.getState().serverChatId).toBe("explicit-chat")
    expect(useStoreMessageOption.getState().serverChatTitle).toBe("Explicit chat")
  })

  it("keeps the richer tracked persona snapshot when autosave only has generic metadata", async () => {
    usePlaygroundSessionStore.getState().saveSession({
      historyId: null,
      serverChatId: "persona-chat-9",
      trackedAssistantSelection: {
        kind: "persona",
        id: "persona-9",
        name: "Garden Helper",
        metadata: {
          selectionMode: "tracked"
        }
      },
      trackedAssistantKind: "persona",
      trackedAssistantId: "persona-9",
      trackedCharacterId: null,
      trackedAssistantDisplayName: "Garden Helper",
      trackedAssistantAvatarUrl: null,
      serverChatPersonaMemoryMode: "read_only",
      scopeKey: "global",
      chatMode: "normal",
      webSearch: false,
      compareMode: false,
      compareSelectedModels: [],
      ragMediaIds: null,
      ragSearchMode: "hybrid",
      ragTopK: null,
      ragEnableGeneration: true,
      ragEnableCitations: true,
      queuedMessages: []
    })

    const { result, rerender } = renderHook(() =>
      usePlaygroundSessionPersistence()
    )

    await waitFor(() => {
      expect(result.current.sessionScopeReady).toBe(true)
    })

    await expect(result.current.restoreSession()).resolves.toBe("restored")

    useStoreMessageOption.setState({
      historyId: "local-history-9",
      serverChatId: "persona-chat-9",
      serverChatAssistantKind: "persona",
      serverChatAssistantId: "persona-9",
      serverChatCharacterId: null,
      serverChatPersonaMemoryMode: "read_only",
      serverChatMetaLoaded: true
    })
    rerender()

    await waitFor(() => {
      const state = usePlaygroundSessionStore.getState()
      expect(state.historyId).toBe("local-history-9")
      expect(state.trackedAssistantKind).toBe("persona")
      expect(state.trackedAssistantId).toBe("persona-9")
      expect(state.trackedAssistantDisplayName).toBe("Garden Helper")
      expect(state.trackedAssistantSelection).toEqual(
        expect.objectContaining({
          kind: "persona",
          id: "persona-9",
          name: "Garden Helper",
          metadata: expect.objectContaining({
            selectionMode: "tracked"
          })
        })
      )
    })
  })

  it("allows immediate session persistence after an empty restore attempt", async () => {
    const { result } = renderHook(() => usePlaygroundSessionPersistence())

    await waitFor(() => {
      expect(result.current.sessionScopeReady).toBe(true)
    })

    await expect(result.current.restoreSession()).resolves.toBe("not-restored")

    useStoreMessageOption.setState({
      historyId: "local-history-new",
      serverChatId: "persona-chat-new",
      serverChatAssistantKind: "persona",
      serverChatAssistantId: "persona-new",
      serverChatCharacterId: null,
      serverChatPersonaMemoryMode: "read_only",
      serverChatMetaLoaded: true
    })

    await waitFor(
      () => {
        const state = usePlaygroundSessionStore.getState()
        expect(state.historyId).toBe("local-history-new")
        expect(state.serverChatId).toBe("persona-chat-new")
        expect(state.trackedAssistantKind).toBe("persona")
        expect(state.trackedAssistantId).toBe("persona-new")
      },
      { timeout: 250 }
    )
  })

  it("allows immediate session persistence when no restore attempt is needed", async () => {
    const { result } = renderHook(() => usePlaygroundSessionPersistence())

    await waitFor(() => {
      expect(result.current.sessionScopeReady).toBe(true)
      expect(result.current.hasPersistedSession).toBe(false)
    })

    useStoreMessageOption.setState({
      historyId: "local-history-fresh",
      serverChatId: "character-chat-fresh",
      serverChatAssistantKind: "character",
      serverChatAssistantId: "character-fresh",
      serverChatCharacterId: "character-fresh",
      serverChatPersonaMemoryMode: null,
      serverChatMetaLoaded: true
    })

    await waitFor(
      () => {
        const state = usePlaygroundSessionStore.getState()
        expect(state.historyId).toBe("local-history-fresh")
        expect(state.serverChatId).toBe("character-chat-fresh")
        expect(state.trackedAssistantKind).toBe("character")
        expect(state.trackedAssistantId).toBe("character-fresh")
      },
      { timeout: 250 }
    )
  })

  it("clears stale tracked state when restoring a plain server-backed session", async () => {
    useStoreMessageOption.setState({
      serverChatAssistantKind: "character",
      serverChatAssistantId: "stale-character",
      serverChatCharacterId: "stale-character",
      serverChatPersonaMemoryMode: "read_only",
      serverChatMetaLoaded: true
    })
    usePlaygroundSessionStore.getState().saveSession({
      historyId: null,
      serverChatId: "plain-chat-11",
      trackedAssistantSelection: null,
      trackedAssistantKind: null,
      trackedAssistantId: null,
      trackedCharacterId: null,
      trackedAssistantDisplayName: null,
      trackedAssistantAvatarUrl: null,
      serverChatPersonaMemoryMode: null,
      scopeKey: "global",
      chatMode: "normal",
      webSearch: false,
      compareMode: false,
      compareSelectedModels: [],
      ragMediaIds: null,
      ragSearchMode: "hybrid",
      ragTopK: null,
      ragEnableGeneration: true,
      ragEnableCitations: true,
      queuedMessages: []
    })

    const { result } = renderHook(() => usePlaygroundSessionPersistence())

    await waitFor(() => {
      expect(result.current.sessionScopeReady).toBe(true)
    })

    await expect(result.current.restoreSession()).resolves.toBe("restored")

    await waitFor(() => {
      const optionState = useStoreMessageOption.getState()
      expect(optionState.serverChatId).toBe("plain-chat-11")
      expect(optionState.serverChatAssistantKind).toBeNull()
      expect(optionState.serverChatAssistantId).toBeNull()
      expect(optionState.serverChatCharacterId).toBeNull()
      expect(optionState.serverChatPersonaMemoryMode).toBeNull()
      expect(optionState.serverChatMetaLoaded).toBe(false)
    })
  })
  it.each([
    { kind: "character" as const, snapshot: true },
    { kind: "character" as const, snapshot: false },
    { kind: "persona" as const, snapshot: true },
    { kind: "persona" as const, snapshot: false }
  ])(
    "restoring $kind (saved selection $snapshot) leaves another plain draft plain",
    async ({ kind, snapshot }) => {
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
      usePlaygroundSessionStore.getState().saveSession({
        historyId: null,
        serverChatId: "secondary-canonical-chat",
        trackedAssistantKind: kind,
        trackedAssistantId: "42",
        trackedCharacterId: kind === "character" ? "42" : null,
        trackedAssistantDisplayName: "Saved assistant",
        trackedAssistantAvatarUrl: null,
        trackedAssistantSelection: snapshot
          ? {
              kind,
              id: "42",
              name: "Saved assistant",
              metadata: { selectionMode: "tracked" }
            }
          : null,
        scopeKey: "global",
        chatMode: "normal",
        queuedMessages: []
      })
      const view = renderHook(() => usePlaygroundSessionPersistence())
      try {
        await waitFor(() =>
          expect(view.result.current.sessionScopeReady).toBe(true)
        )
        await act(async () => {
          expect(await view.result.current.restoreSession()).toBe("restored")
        })
        const secondary = useStoreMessageOption.getState()
        expect(secondary.serverChatId).toBe("secondary-canonical-chat")
        expect(
          resolveEffectiveAssistantState({
            tracked: {
              assistantKind: secondary.serverChatAssistantKind,
              assistantId: secondary.serverChatAssistantId,
              characterId: secondary.serverChatCharacterId
            },
            draftSelection: sharedSelection
          }).mode
        ).toBe(kind === "character" ? "tracked_character" : "tracked_persona")
        // The other tab owns an empty new chat; only the shared preference travels there.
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
  it("an explicit tracked draft picker still selects Character mode", async () => {
    const { resolveEffectiveAssistantState } =
      await import("@/hooks/chat/effective-assistant-state")
    expect(
      resolveEffectiveAssistantState({
        tracked: { assistantKind: null, assistantId: null, characterId: null },
        draftSelection: {
          kind: "character",
          id: "42",
          name: "Picked card",
          metadata: { selectionMode: "tracked" }
        }
      }).mode
    ).toBe("tracked_character")
  })

})

it("restores tab A's selected conversation even after the shared record was replaced by B", async () => {
  useStoreMessageOption.setState({ messages: [], history: [], historyId: null, serverChatId: null, temporaryChat: false })
  usePlaygroundSessionStore.getState().saveSession({ historyId: "chat-B", scopeKey: "global", historySelectionReference: { profile_id: "p", client_session_id: "B", owner_key: "owner-B", conversation_id: "chat-B" }, queuedMessages: [{ promptText: "B queue" } as any], trackedAssistantId: "B assistant", trackedAssistantKind: "character" })
  mocks.getFullChatData.mockResolvedValue({ historyInfo: { id: "chat-A", last_used_prompt: { prompt_content: "A prompt" } }, messages: [{ id: "a-selected" }] })
  const reference = { owner_kind: "local", profile_id: "p", client_session_id: "A", owner_key: "owner-A", conversation_id: "chat-A" }
  mocks.selection = {
    beginLoad: () => {}, fence: () => () => true, getStoredReference: () => reference, getReference: () => reference,
    getCurrent: () => ({ capture: { status: "captured" } }),
    loadConversation: async () => { useStoreMessageOption.getState().setMessages([{ id: "a-selected", isBot: true, name: "Assistant", message: "A selected answer", sources: [] }]); return true }
  }
  const { result } = renderHook(() => usePlaygroundSessionPersistence())
  await waitFor(() => expect(result.current.sessionScopeReady).toBe(true))
  await act(async () => { await result.current.restoreSession() })
  const restored = useStoreMessageOption.getState()
  expect(restored.historyId).toBe("chat-A")
  expect(restored.messages.map(row => [row.id, row.message])).toEqual([["a-selected", "A selected answer"]])
  expect(restored.queuedMessages).toEqual([])
  expect(restored.serverChatAssistantId).toBeNull()
  // Chat A's own instructions come from useChatToolState; the restore writes no prompt, B's or A's.
  expect(mocks.setSystemPrompt).not.toHaveBeenCalled()
})

it("preserves the selected native capture when restoring without a local mirror", async () => {
  useStoreMessageOption.setState({ messages: [], history: [], historyId: null, serverChatId: null, temporaryChat: false })
  usePlaygroundSessionStore.getState().clearSession()
  usePlaygroundSessionStore.getState().saveSession({ serverChatId: "native-A", scopeKey: "global", compareMode: true, compareSelectedModels: ["native session model"] })
  mocks.selection = {
    beginLoad: () => {}, fence: () => () => true, getStoredReference: () => null, getReference: () => null,
    getCurrent: () => ({ capture: { status: "captured" } }),
    loadConversation: async () => { useStoreMessageOption.getState().setMessages([{ id: "chosen", isBot: true, name: "Assistant", message: "Selected native answer", sources: [] }]); return true }
  }
  const { result } = renderHook(() => usePlaygroundSessionPersistence())
  await waitFor(() => expect(result.current.sessionScopeReady).toBe(true))
  await act(async () => { await result.current.restoreSession() })
  expect(useStoreMessageOption.getState().messages.map(row => row.message)).toEqual(["Selected native answer"])
  expect(useStoreMessageOption.getState()).toMatchObject({ compareMode: true, compareSelectedModels: ["native session model"] })
})
