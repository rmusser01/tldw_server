// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router-dom"

import { useClearChat } from "../useClearChat"
import { RouteLeaveActions, type LeaveActions } from "@/context/route-leave-actions"
import { HistorySelectionProvider } from "../useHistorySelection"
import { useWorkspaceChatCheckpoint } from "../useWorkspaceChatCheckpoint"
import { useStoreMessageOption } from "@/store/option"
import { CHAT_LEVEL_SETTING_KEYS, useStoreChatModelSettings } from "@/store/model"
import { useWorkspaceStore } from "@/store/workspace"
import { serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import { resolveHistorySelection } from "@/utils/history-selection"
import type { HistorySelectionSnapshotV1, HistoryViewSelectionV1 } from "@/types/history-selection"
import {
  SETTINGS_NAVIGATION_REQUEST_EVENT,
  type SettingsNavigationRequestDetail
} from "@/utils/settings-return"

const navigateMock = vi.hoisted(() => vi.fn())
const destroyAllMock = vi.hoisted(() => vi.fn())
const cleanupOverlaysMock = vi.hoisted(() => vi.fn())
const updatePageTitleMock = vi.hoisted(() => vi.fn())
const focusTextAreaMock = vi.hoisted(() => vi.fn())
const resetModelSettingsMock = vi.hoisted(() => vi.fn())
const modelFixture = vi.hoisted(() => ({ real: false }))
const clearSessionMock = vi.hoisted(() => vi.fn())
const optionStoreSetStateMock = vi.hoisted(() => vi.fn())
const integration = vi.hoisted(() => ({ active: false, bookmarks: new Map<string, unknown>(), capture: vi.fn() }))
const historySelectionResetMock = vi.hoisted(() => vi.fn())
const historySelectionContextMock = vi.hoisted(() => vi.fn())

const baseState = vi.hoisted(() => ({
  setMessages: vi.fn(),
  setHistory: vi.fn(),
  setHistoryId: vi.fn(),
  setIsFirstMessage: vi.fn(),
  setIsLoading: vi.fn(),
  setIsProcessing: vi.fn(),
  setStreaming: vi.fn()
}))

const optionState = vi.hoisted(() => ({
  temporaryChat: false,
  messages: [] as unknown[],
  history: [] as unknown[],
  serverChatId: "saved" as string | null,
  historyId: "local" as string | null,
  chatDraftAddress: null,
  chatDraftRevision: 1,
  startNewChatDraft: vi.fn(),
  setServerChatId: vi.fn(),
  setServerChatVersion: vi.fn(),
  setContextFiles: vi.fn(),
  setDocumentContext: vi.fn(),
  setUploadedFiles: vi.fn(),
  setFileRetrievalEnabled: vi.fn(),
  setActionInfo: vi.fn(),
  setRagMediaIds: vi.fn(),
  setRagSearchMode: vi.fn(),
  setRagTopK: vi.fn(),
  setRagEnableGeneration: vi.fn(),
  setRagEnableCitations: vi.fn(),
  setRagSources: vi.fn(),
  clearQueuedMessages: vi.fn(),
  setCompareMode: vi.fn(),
  setCompareSelectedModels: vi.fn(),
  clearReplyTarget: vi.fn(),
  setWebSearch: vi.fn(),
  setToolChoice: vi.fn(),
  setSelectedSystemPrompt: vi.fn()
}))

vi.mock("react-router-dom", async (importActual) => {
  const actual = await importActual<typeof import("react-router-dom")>()
  return { ...actual, useNavigate: () => {
    const navigate = actual.useNavigate()
    return (...args: Parameters<typeof navigate>) => {
      navigateMock(...args)
      return navigate(...args)
    }
  } }
})

vi.mock("antd", () => ({
  Modal: { destroyAll: destroyAllMock }
}))

const storageFixture = vi.hoisted(() => ({ defaultInternetSearchOn: false }))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string) => [key === "defaultInternetSearchOn" ? storageFixture.defaultInternetSearchOn : false]
}))

vi.mock("@/hooks/chat/useChatBaseState", () => ({
  useChatBaseState: (store: { getState?: () => unknown }) =>
    integration.active && store.getState ? store.getState() : baseState
}))

vi.mock("@/hooks/chat/useHistorySelection", async (importActual) => {
  const actual = await importActual<typeof import("@/hooks/chat/useHistorySelection")>()
  return { ...actual, useHistorySelectionContext: () => {
    const controller = actual.useHistorySelectionContext()
    return integration.active ? controller : historySelectionContextMock()
  } }
})

vi.mock("@/hooks/utils/messageHelpers", () => ({
  focusTextArea: focusTextAreaMock
}))

vi.mock("@/store/option", async (importActual) => {
  const actual = await importActual<typeof import("@/store/option")>()
  const useStoreMessageOption = Object.assign(
    (selector?: (state: ReturnType<typeof actual.useStoreMessageOption.getState>) => unknown, equality?: (a: unknown, b: unknown) => boolean) => {
      const selected = actual.useStoreMessageOption(selector, equality)
      return integration.active ? selected : selector?.(optionState as unknown as ReturnType<typeof actual.useStoreMessageOption.getState>)
    },
    {
      setState: (...args: Parameters<typeof actual.useStoreMessageOption.setState>) => integration.active
        ? actual.useStoreMessageOption.setState(...args) : optionStoreSetStateMock(...args),
      getState: () => integration.active ? actual.useStoreMessageOption.getState() : { ...optionState }
    }
  )
  return { useStoreMessageOption }
})

vi.mock("@/store", () => ({
  useStoreMessage: vi.fn()
}))

vi.mock("@/store/playground-session", async (importActual) => {
  const actual = await importActual<typeof import("@/store/playground-session")>()
  return { usePlaygroundSessionStore: {
    getState: () => integration.active ? actual.usePlaygroundSessionStore.getState() : { clearSession: clearSessionMock, restoreRevision: 0 }
  } }
})

vi.mock('@/store/model', async (original) => {
  const actual = await original<typeof import('@/store/model')>();
  return {
    ...actual,
    useStoreChatModelSettings: Object.assign(
      () =>
        modelFixture.real ? actual.useStoreChatModelSettings() : { reset: resetModelSettingsMock },
      { getState: actual.useStoreChatModelSettings.getState }
    ),
  };
});

vi.mock("@/utils/cleanup-ant-overlays", () => ({
  cleanupAntOverlays: cleanupOverlaysMock
}))

vi.mock("@/utils/update-page-title", () => ({
  updatePageTitle: updatePageTitleMock
}))

const bookmarkKey = (scope: { profile_id: string; client_session_id: string }, owner: { owner_key: string; conversation_id: string }) =>
  JSON.stringify([scope.profile_id, scope.client_session_id, owner.owner_key, owner.conversation_id])
vi.mock("@/db/dexie/history-selection", () => ({
  ensureLocalProfileId: async () => "profile",
  loadHistoryBookmark: async (scope: Parameters<typeof bookmarkKey>[0], owner: Parameters<typeof bookmarkKey>[1]) => integration.bookmarks.get(bookmarkKey(scope, owner)) ?? null,
  saveHistoryBookmark: async (scope: Parameters<typeof bookmarkKey>[0], view: Parameters<typeof bookmarkKey>[1]) => integration.bookmarks.set(bookmarkKey(scope, view), { ...scope, view }),
  loadHistoryTurnRecoveries: async () => [], dismissHistoryTurnRecovery: async () => {}, saveHistoryTurnRecovery: async () => {}
}))
vi.mock("@/db/dexie/fork-operations", () => ({ findForkCandidate: async () => null, loadForkOperations: async () => [], allowNewForkOperation: async () => {} }))
vi.mock("@/db/dexie/chat", () => ({ PageAssistDatabase: class { getHistoryInfo = async () => null } }))
vi.mock("@/services/chat-history-selection", () => ({
  captureHistorySnapshot: (...args: unknown[]) => integration.capture(...args),
  readNativeForkSettings: async () => null, updateNativeForkSettings: async () => null, confirmLegacyHistoryProjection: async () => {}
}))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => scope(), subscribeToServicePromptConfigChanges: () => () => {}
}))
const scope = () => ({
  config: { serverUrl: "http://owner.test", authMode: "multi-user" as const, authSource: "manual" as const },
  userId: 1, scopeKey: "account-1", clientPrincipalVerified: true
})
const oldKey = "workspace-A::reference-A"
function seedExistingCheckpoint() {
  const reference = { profile_id: "profile", client_session_id: "saved-view", owner_key: "native-owner", conversation_id: "saved" }
  useWorkspaceStore.getState().saveWorkspaceChatSession(oldKey, {
    messages: [{ id: "untrusted-cache", name: "Assistant", isBot: true, message: "UNTRUSTED CACHE", sources: [] }],
    history: [{ role: "assistant", content: "UNTRUSTED CACHE" }], historyId: null, serverChatId: "saved",
    checkpoint: { version: 1, ownerKey: serverChatMirrorOwnerKey({ requestScope: scope() }),
      workspaceId: "workspace-A", referenceId: "reference-A", historySelectionReference: reference, draft: "Old workspace draft" }
  })
  integration.bookmarks.set(bookmarkKey(reference, reference), { ...reference, view: {
    ...reference, view_session_id: "saved-view", selection_revision: 1,
    interpretation: { kind: "parent_graph_v1" }, cursor: { kind: "after_message", message_id: "verified-native" }
  } })
}
function RouterWrapper({ children }: { children: React.ReactNode }) {
  return <MemoryRouter initialEntries={[window.location.pathname]}>{children}</MemoryRouter>
}
const renderClearChat = () => renderHook(() => useClearChat(), { wrapper: RouterWrapper })
function CheckpointSurface() {
  const clear = useClearChat()
  const workspaceId = useWorkspaceStore(state => state.workspaceId)
  const hydrated = useWorkspaceStore(state => state.storeHydrated)
  const chat = useStoreMessageOption()
  const [draft, setDraft] = React.useState("")
  const checkpoint = useWorkspaceChatCheckpoint({ workspaceId, workspaceReady: hydrated, draft, setDraft,
    chat: { ...chat, stopStreamingRequest: () => {} } })
  return <>
    <button onClick={() => clear()}>New Chat command</button>
    <input aria-label="Workspace draft" value={draft} onChange={event => checkpoint.setDraft(event.target.value)} />
    <output aria-label="Workspace transcript">{chat.messages.map(row => row.message).join(" / ")}</output>
    <output aria-label="Restoring checkpoint">{String(checkpoint.restoring)}</output>
  </>
}
function RouteHarness({ origin }: { origin: string }) {
  const navigate = useNavigate()
  const location = useLocation()
  React.useLayoutEffect(() => { window.history.replaceState({}, "", location.pathname) }, [location.pathname])
  return <Routes>
    <Route path={origin} element={<HistorySelectionProvider key={origin} onCapture={result => {
      const chat = useStoreMessageOption.getState()
      chat.setMessages(result.selected_content.map(row => ({ id: row.id, name: "Assistant", isBot: true, message: row.message, sources: [] })))
      chat.setHistory(result.selected_content.map(row => ({ role: "assistant", content: row.message })))
    }}><CheckpointSurface /></HistorySelectionProvider>} />
    <Route path="/chat" element={<button onClick={() => navigate(origin)}>Return to workspace</button>} />
  </Routes>
}

describe("useClearChat settings navigation", () => {
  beforeEach(async () => {
    vi.clearAllMocks()
    navigateMock.mockReset()
    integration.active = true
    useStoreMessageOption.setState({ messages: [], history: [], historyId: null, serverChatId: null,
      temporaryChat: false, streaming: false, isProcessing: false, isLoading: false })
    const { usePlaygroundSessionStore } = await vi.importActual<typeof import("@/store/playground-session")>("@/store/playground-session")
    usePlaygroundSessionStore.getState().clearSession()
    integration.active = false
    integration.bookmarks.clear()
    integration.capture.mockReset().mockImplementation((owner: { conversation_id: string }, view: HistoryViewSelectionV1) => {
      const snapshot: HistorySelectionSnapshotV1 = {
        version: 1, owner_key: "native-owner", conversation_id: owner.conversation_id, source_digest: "source", storage_context_digest: "storage",
        fences: { conversation: "1", history: "1", settings: "1" }, interpretation_status: { kind: "parent_graph_v1" },
        nodes: [{ id: "verified-native", revision: "1", parent_id: null, role: "assistant", settled: true, preview: "Verified native conversation" }]
      }
      const bound = { ...view, owner_key: snapshot.owner_key }
      const selected = resolveHistorySelection(snapshot, bound, "send", "")
      return { status: "captured", snapshot, view: bound, rows: selected.status === "ready" ? selected.rows : [],
        selected_content: [{ id: "verified-native", revision: "1", message: "Verified native conversation", images: [] }], purpose: "send", storage_context_digest: "storage" }
    })
    localStorage.setItem("tldw:feature-rollout:workspace_indexeddb_offload_v1:enabled", "0")
    useWorkspaceStore.setState({ workspaceId: "workspace-A", workspaceChatReferenceId: "reference-A", storeHydrated: true, workspaceChatSessions: {} })
    modelFixture.real = false;
    useStoreChatModelSettings.getState().reset();
    Object.assign(optionState, {
      temporaryChat: false,
      messages: [],
      history: [],
      serverChatId: 'saved',
      historyId: 'local',
      chatDraftAddress: null,
      chatDraftRevision: 1,
    });
    vi.spyOn(window, 'confirm').mockReturnValue(false);
    historySelectionContextMock.mockReturnValue({ reset: historySelectionResetMock });
    window.history.replaceState({}, '', '/settings/prompt');
  });

  afterEach(() => vi.restoreAllMocks())

  it('keeps the live provider with a retained model and clears old conversation settings', () => {
    modelFixture.real = true;
    useStoreChatModelSettings
      .getState()
      .updateSettings({
        apiProvider: 'custom',
        systemPrompt: 'Old instructions',
        extraHeaders: 'old headers',
        extraBody: 'old body',
        temperature: 0.2,
      });
    const { result } = renderClearChat();
    const originalNew = result.current;
    act(() => {
      useStoreChatModelSettings.getState().setApiProvider('anthropic');
    });
    act(() => expect(originalNew()).toBe(true));
    expect(useStoreChatModelSettings.getState()).toMatchObject({
      apiProvider: 'anthropic',
      globalSettings: { apiProvider: 'anthropic' },
      systemPrompt: undefined,
      extraHeaders: undefined,
      extraBody: undefined,
      temperature: undefined,
    });
    act(() => {
      useStoreChatModelSettings.getState().setActiveSettingsScope('anthropic:shared');
    });
    expect(useStoreChatModelSettings.getState().apiProvider).toBe('anthropic');
  });

  it.each([undefined, ''])('keeps Default provider %s when starting a new chat', (provider) => {
    modelFixture.real = true;
    useStoreChatModelSettings
      .getState()
      .updateSettings({ apiProvider: provider, systemPrompt: 'Old instructions' });
    const { result } = renderClearChat();
    act(() => expect(result.current()).toBe(true));
    expect(useStoreChatModelSettings.getState().apiProvider).toBe(provider);
    expect(useStoreChatModelSettings.getState().systemPrompt).toBeUndefined();
  });

  it('preserves the exact settings when New is refused', () => {
    modelFixture.real = true;
    useStoreChatModelSettings
      .getState()
      .updateSettings({ apiProvider: 'custom', systemPrompt: 'Keep original instructions' });
    const before = useStoreChatModelSettings.getState();
    window.addEventListener(SETTINGS_NAVIGATION_REQUEST_EVENT, (event) => event.preventDefault(), {
      once: true,
    });
    const { result } = renderClearChat();
    act(() => expect(result.current()).toBe(false));
    expect(useStoreChatModelSettings.getState()).toBe(before);
  });

  it.each([true, false])("defers reset until Notes approves and the chat is still current (%s)", current => {
    window.history.replaceState({}, "", "/notes")
    const actions: LeaveActions = {
      guarding: true, pending: null, settling: false
    }
    const { result } = renderHook(() => useClearChat(), {
      wrapper: ({ children }) => (
        <RouterWrapper>
          <RouteLeaveActions.Provider value={{ current: actions }}>{children}</RouteLeaveActions.Provider>
        </RouterWrapper>
      )
    })
    act(() => expect(result.current()).toBe(true))
    expect(navigateMock).toHaveBeenCalledWith("/chat")
    expect(optionState.startNewChatDraft).not.toHaveBeenCalled()
    expect(baseState.setMessages).not.toHaveBeenCalled()
    if (!current) optionState.serverChatId = "another-chat"
    act(() => expect(actions.pending?.commit()).toBe(current))
    expect(optionState.startNewChatDraft).toHaveBeenCalledTimes(current ? 1 : 0)
    expect(navigateMock).toHaveBeenCalledTimes(1)
  })

  it("does nothing when the mounted settings editor declines navigation", () => {
    const declineNavigation = vi.fn((event: Event) => event.preventDefault())
    window.addEventListener(
      SETTINGS_NAVIGATION_REQUEST_EVENT,
      declineNavigation,
      { once: true }
    )
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })

    let accepted: boolean | undefined
    act(() => { accepted = result.current() })
    expect(accepted).toBe(false)

    expect(declineNavigation).toHaveBeenCalledOnce()
    expect((declineNavigation.mock.calls[0][0] as CustomEvent<
      SettingsNavigationRequestDetail
    >).detail).toEqual({ destination: "/chat" })
    expect(navigateMock).not.toHaveBeenCalled()
    expect(destroyAllMock).not.toHaveBeenCalled()
    expect(cleanupOverlaysMock).not.toHaveBeenCalled()
    expect(baseState.setMessages).not.toHaveBeenCalled()
    expect(optionState.setServerChatId).not.toHaveBeenCalled()
    expect(optionState.startNewChatDraft).not.toHaveBeenCalled()
    expect(resetModelSettingsMock).not.toHaveBeenCalled()
    expect(updatePageTitleMock).not.toHaveBeenCalled()
    expect(focusTextAreaMock).not.toHaveBeenCalled()
    expect(clearSessionMock).not.toHaveBeenCalled()
    expect(historySelectionResetMock).not.toHaveBeenCalled()
  })

  it("navigates and resets once when navigation is allowed", () => {
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })

    act(() => expect(result.current()).toBe(true))

    expect(navigateMock).toHaveBeenCalledOnce()
    expect(navigateMock).toHaveBeenCalledWith("/chat")
    expect(destroyAllMock).toHaveBeenCalledOnce()
    expect(cleanupOverlaysMock).toHaveBeenCalledOnce()
    expect(optionState.setServerChatId).toHaveBeenCalledOnce()
    expect(optionState.startNewChatDraft).toHaveBeenCalledOnce()
    expect(resetModelSettingsMock).toHaveBeenCalledOnce()
    expect(updatePageTitleMock).toHaveBeenCalledOnce()
    expect(focusTextAreaMock).toHaveBeenCalledOnce()
    expect(clearSessionMock).toHaveBeenCalledOnce()
    expect(useWorkspaceStore.getState().workspaceChatReferenceId).toBe("reference-A")
    expect(historySelectionResetMock).toHaveBeenCalledOnce()
    expect(historySelectionResetMock.mock.invocationCallOrder[0]).toBeLessThan(
      navigateMock.mock.invocationCallOrder[0]
    )
  })

  it.each(["/chat-workspace", "/research-workspace"])("real New Chat from %s cannot resurrect the old qualified checkpoint on return", async origin => {
    integration.active = true
    seedExistingCheckpoint()
    render(<MemoryRouter initialEntries={[origin]}><RouteHarness origin={origin} /></MemoryRouter>)
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Workspace draft" })).toHaveValue("Old workspace draft"))
    expect(screen.getByLabelText("Workspace transcript")).toHaveTextContent("Verified native conversation")
    fireEvent.change(screen.getByRole("textbox", { name: "Workspace draft" }), { target: { value: "Outgoing edited draft" } })
    const outgoing = structuredClone(useWorkspaceStore.getState().workspaceChatSessions[oldKey])
    const captureCount = integration.capture.mock.calls.length
    fireEvent.click(screen.getByRole("button", { name: "New Chat command" }))
    expect(window.location.pathname).toBe("/chat")
    expect(useStoreMessageOption.getState().serverChatId).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Return to workspace" }))
    await waitFor(() => expect(screen.getByLabelText("Restoring checkpoint")).toHaveTextContent("false"))
    expect(screen.getByRole("textbox", { name: "Workspace draft" })).toHaveValue("")
    expect(screen.getByLabelText("Workspace transcript")).toHaveTextContent(/^$/)
    const workspace = useWorkspaceStore.getState()
    expect(workspace.workspaceChatReferenceId).not.toBe("reference-A")
    expect(workspace.workspaceChatSessions[oldKey]).toEqual(outgoing)
    expect(useStoreMessageOption.getState().historyId).toBeNull()
    expect(useStoreMessageOption.getState().serverChatId).toBeNull()
    expect(integration.capture).toHaveBeenCalledTimes(captureCount)
  })

  it.each(["/chat-workspace", "/research-workspace"])("declined New Chat from %s preserves its reference and session", origin => {
    seedExistingCheckpoint()
    const before = structuredClone(useWorkspaceStore.getState().workspaceChatSessions[oldKey])
    window.history.replaceState({}, "", origin)
    window.addEventListener(SETTINGS_NAVIGATION_REQUEST_EVENT, event => event.preventDefault(), { once: true })
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(false))
    expect(useWorkspaceStore.getState().workspaceChatReferenceId).toBe("reference-A")
    expect(useWorkspaceStore.getState().workspaceChatSessions[oldKey]).toEqual(before)
    expect(navigateMock).not.toHaveBeenCalled()
    expect(baseState.setMessages).not.toHaveBeenCalled()
  })

  it.each(["/chat", "/knowledge", "/chat-workspace-other", "/research-workspace/shared"])("New Chat from %s retains the unrelated workspace reference and generic destination", origin => {
    window.history.replaceState({}, "", origin)
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(true))
    expect(navigateMock).toHaveBeenCalledWith("/chat")
    expect(useWorkspaceStore.getState().workspaceChatReferenceId).toBe("reference-A")
  })

  it("keeps the existing sidepanel New Chat destination", () => {
    window.history.replaceState({}, "", "/sidepanel.html")
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(true))
    expect(navigateMock).toHaveBeenCalledWith("/")
    expect(useWorkspaceStore.getState().workspaceChatReferenceId).toBe("reference-A")
  })

  it.each(["workspace", "reference"])("an accepted navigation that replaces the %s does not rotate the incoming reference", changed => {
    window.history.replaceState({}, "", "/chat-workspace")
    navigateMock.mockImplementationOnce(() => useWorkspaceStore.setState({
      workspaceId: changed === "workspace" ? "workspace-B" : "workspace-A", workspaceChatReferenceId: "reference-B"
    }))
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(true))
    expect(useWorkspaceStore.getState().workspaceChatReferenceId).toBe("reference-B")
  })

  it.each(["workspace", "reference"])("does not invent an existing %s for an uninitialized workspace", missing => {
    window.history.replaceState({}, "", "/research-workspace")
    useWorkspaceStore.setState({ workspaceId: missing === "workspace" ? "" : "workspace-A", workspaceChatReferenceId: missing === "reference" ? "" : "reference-A" })
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(true))
    expect(useWorkspaceStore.getState().workspaceChatReferenceId).toBe(missing === "reference" ? "" : "reference-A")
  })

  // Decision [4] review: an attached note belongs to a message in the old chat.
  it("drops attached notes but keeps other pins on New chat", () => {
    const notePin = { id: "note:7", type: "note", title: "Rebase notes", snippet: "Use rebase." }
    const searchPin = { id: "rag-1", title: "Doc", snippet: "A result." }
    ;(optionState as Record<string, unknown>).ragPinnedResults = [notePin, searchPin]
    try {
      const { result } = renderClearChat()
      act(() => expect(result.current()).toBe(true))
      expect(optionStoreSetStateMock).toHaveBeenCalledWith(
        expect.objectContaining({ ragPinnedResults: [searchPin] })
      )
    } finally {
      delete (optionState as Record<string, unknown>).ragPinnedResults
    }
  })

  it("still clears standalone surfaces without a history selection provider", () => {
    historySelectionContextMock.mockReturnValue(null)
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })

    act(() => expect(result.current()).toBe(true))

    expect(navigateMock).toHaveBeenCalledWith("/chat")
    expect(clearSessionMock).toHaveBeenCalledOnce()
    expect(historySelectionResetMock).not.toHaveBeenCalled()
  })
  const temporarySource = () => {
    Object.assign(optionState, {
      temporaryChat: true, serverChatId: null, historyId: "temp",
      messages: [{ id: "temporary-q", message: "Keep this exact question", images: ["data:image/png;base64,aA=="] }],
      history: [{ role: "user", content: "Keep this exact question" }]
    })
  }

  it.each(["both", "display", "history"])("keeps populated Temporary %s content and every reset side effect on Cancel", kind => {
    temporarySource()
    if (kind === "display") optionState.history = []
    if (kind === "history") optionState.messages = []
    const before = { ...optionState }
    const { result } = renderClearChat()
    act(() => expect(result.current()).toBe(false))
    expect(optionState).toEqual(before)
    expect(window.confirm).toHaveBeenCalledOnce()
    expect(navigateMock).not.toHaveBeenCalled()
    expect(historySelectionResetMock).not.toHaveBeenCalled()
    expect(optionState.startNewChatDraft).not.toHaveBeenCalled()
    expect(baseState.setMessages).not.toHaveBeenCalled()
    expect(clearSessionMock).not.toHaveBeenCalled()
    expect(destroyAllMock).not.toHaveBeenCalled()
    expect(updatePageTitleMock).not.toHaveBeenCalled()
  })

  it("does not ask a Temporary question after the settings editor refuses", () => {
    temporarySource()
    window.addEventListener(SETTINGS_NAVIGATION_REQUEST_EVENT, event => event.preventDefault(), { once: true })
    const { result } = renderClearChat()
    act(() => expect(result.current()).toBe(false))
    expect(window.confirm).not.toHaveBeenCalled()
    expect(optionState.startNewChatDraft).not.toHaveBeenCalled()
  })

  it("discards once when the Temporary choice is accepted", () => {
    temporarySource()
    vi.mocked(window.confirm).mockReturnValue(true)
    const { result } = renderClearChat()
    act(() => expect(result.current()).toBe(true))
    expect(window.confirm).toHaveBeenCalledOnce()
    expect(navigateMock).toHaveBeenCalledOnce()
    expect(optionState.startNewChatDraft).toHaveBeenCalledOnce()
    expect(historySelectionResetMock).toHaveBeenCalledOnce()
    expect(clearSessionMock).toHaveBeenCalledOnce()
  })

  it.each([false, true])("skips the question for an empty chat (Temporary=%s)", temporaryChat => {
    Object.assign(optionState, { temporaryChat, historyId: null, serverChatId: null })
    const { result } = renderClearChat()
    act(() => expect(result.current()).toBe(true))
    expect(window.confirm).not.toHaveBeenCalled()
  })

  it("does not clear a replacement conversation admitted while the browser question is open", () => {
    temporarySource()
    vi.mocked(window.confirm).mockImplementation(() => {
      optionState.chatDraftRevision++
      optionState.messages = [{ message: "Replacement conversation" }]
      return true
    })
    const { result } = renderClearChat()
    act(() => expect(result.current()).toBe(false))
    expect(optionState.messages).toEqual([{ message: "Replacement conversation" }])
    expect(optionState.startNewChatDraft).not.toHaveBeenCalled()
    expect(historySelectionResetMock).not.toHaveBeenCalled()
  })

  it("a React click event does not count as prior discard consent", () => {
    temporarySource()
    const { result } = renderClearChat()
    act(() => expect(result.current({ nativeEvent: new MouseEvent("click") } as React.MouseEvent)).toBe(false))
    expect(window.confirm).toHaveBeenCalledOnce()
    expect(optionState.startNewChatDraft).not.toHaveBeenCalled()
  })

  it("does not repeat an explicitly acknowledged all-data discard", () => {
    temporarySource()
    const { result } = renderClearChat()
    act(() => expect(result.current({ discardTemporaryConfirmed: true })).toBe(true))
    expect(window.confirm).not.toHaveBeenCalled()
    expect(optionState.startNewChatDraft).toHaveBeenCalledOnce()
  })

  it("keeps the same-ID replacement history view when the questioned H1 selection retires", () => {
    temporarySource()
    let current = true
    historySelectionContextMock.mockReturnValue({ reset: historySelectionResetMock, fence: () => () => current })
    vi.mocked(window.confirm).mockImplementation(() => { current = false; return true })
    const { result } = renderClearChat()
    act(() => expect(result.current()).toBe(false))
    expect(historySelectionResetMock).not.toHaveBeenCalled()
    expect(optionState.startNewChatDraft).not.toHaveBeenCalled()
  })

})

describe("useClearChat new chat defaults", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    storageFixture.defaultInternetSearchOn = false
    useStoreChatModelSettings.getState().setChatLevelKeys([])
    useStoreChatModelSettings.getState().reset()
    Object.assign(optionState, { temporaryChat: false, messages: [], history: [], serverChatId: null, historyId: "local" })
    historySelectionContextMock.mockReturnValue({ reset: historySelectionResetMock })
    window.history.replaceState({}, "", "/chat")
  })
  afterEach(() => {
    useStoreChatModelSettings.getState().setChatLevelKeys([])
    vi.restoreAllMocks()
  })

  it("starts a new chat with web search from the Settings default", () => {
    useStoreChatModelSettings.getState().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(true))
    expect(optionState.setWebSearch).toHaveBeenLastCalledWith(false)
  })

  it("starts a new chat with web search on when the Settings default is on", () => {
    storageFixture.defaultInternetSearchOn = true
    useStoreChatModelSettings.getState().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(true))
    expect(optionState.setWebSearch).toHaveBeenLastCalledWith(true)
  })

  it("starts a new chat with model tools off and default instructions", () => {
    useStoreChatModelSettings.getState().setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS)
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(true))
    expect(optionState.setToolChoice).toHaveBeenCalledWith("none")
    expect(optionState.setSelectedSystemPrompt).toHaveBeenCalledWith(null)
  })

  it("leaves the side panel's New chat as it was", () => {
    const { result } = renderHook(() => useClearChat(), { wrapper: RouterWrapper })
    act(() => expect(result.current()).toBe(true))
    expect(optionState.setToolChoice).not.toHaveBeenCalled()
    expect(optionState.setSelectedSystemPrompt).not.toHaveBeenCalled()
    expect(optionState.setWebSearch).not.toHaveBeenCalled()
  })
})
