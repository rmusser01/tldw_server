// @vitest-environment jsdom
import { setTestViewportWidth } from "@/test-utils/viewportWidth";
import React from "react";
import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { notification } from "antd";
import * as selection from "../TranscriptSelectionPill";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { CurrentChatModelSettings } from "@/components/Common/Settings/CurrentChatModelSettings";
import { useStoreChatModelSettings } from "@/store/model";
import { useActorStore } from "@/store/actor";
import { usePlaygroundSessionStore } from "@/store/playground-session";
import { useStoreMessageOption } from "@/store/option";
import { captureChatDraftSource } from "@/hooks/chat/chat-draft-transition";
import { useChatSettingsRecord } from "@/hooks/chat/useChatSettingsRecord";

import { Playground } from "../Playground";
import { resolveEffectiveAssistantState } from "@/hooks/chat/effective-assistant-state";
import type { AssistantSelection } from "@/types/assistant-selection";
import { PlaygroundCockpitShell } from "../PlaygroundCockpitShell";
import { getPromptById } from "@/db/dexie/helpers";
import { useMcpToolsStore } from "@/store/mcp-tools";
import {
  OPEN_ASSISTANT_SELECT_EVENT,
  OPEN_MCP_SETTINGS_EVENT,
  SET_TEMPORARY_CHAT_EVENT,
  TOGGLE_WEB_SEARCH_EVENT,
} from "../playground-cockpit-actions";

const forkSettings = vi.hoisted(() => ({
  controller: null as any,
  mode: "ordinary",
  current: true,
  fence: () => () => forkSettings.current,
  update: vi.fn<(...args: any[]) => Promise<any>>(async () => ({}))
}))
vi.mock("@/hooks/chat/useHistorySelection", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/hooks/chat/useHistorySelection")>()
  return {
    ...actual,
    useHistorySelectionContext: () => {
      const controller = actual.useHistorySelectionContext()
      const override = forkSettings.controller;
      const mode = forkSettings.mode;
      return React.useMemo(() => override ? { ...controller, ...override } : {
        ...controller,
        settingsMode: () => forkSettings.mode,
        updateForkSettings: forkSettings.update,
        fence: forkSettings.fence
      }, [controller, override, mode]);
    }
  }
})

vi.mock("@/db/dexie/history-selection", () => ({ensureLocalProfileId: async () => "profile", loadHistoryBookmark: async () => null, saveHistoryBookmark: async () => {}, loadHistoryTurnRecoveries: async () => []}))
vi.mock("@/db/dexie/fork-operations", () => ({findForkCandidate: async () => null, loadForkOperations: async () => []}))
vi.mock("@/services/chat-history-selection", () => ({captureHistorySnapshot: async (owner: any, view: any) => ({status: "legacy_review_required", code: "legacy_review_required", view, snapshot: {version: 1, owner_key: owner.owner_key, conversation_id: owner.conversation_id, nodes: [], source_digest: "source", storage_context_digest: "storage", fences: {}, interpretation_status: {kind: "legacy_review_required"}}})}))
import {useHistorySelection, useHistorySelectionContext} from "@/hooks/chat/useHistorySelection"

const messageOptionState = vi.hoisted(() => ({
  value: {
    messages: [
      { id: "message-1", role: "user", content: "Hello" },
      { id: "message-2", role: "assistant", content: "Hi" },
    ],
    history: [],
    uploadedFiles: [],
    removeUploadedFile: vi.fn(),
    historyId: "history-1" as string | null,
    serverChatId: "chat-1" as string | null,
    serverChatTitle: "Research session" as string | null,
    serverChatLoadState: "loaded" as "idle" | "loading" | "loaded" | "failed",
    serverChatLoadError: null as string | null,
    serverChatLoadRecovery: null as string | null,
    serverChatState: "active" as string | null,
    serverChatTopic: "Research" as string | null,
    serverChatSource: "webui" as string | null,
    serverChatCharacterId: null as string | number | null,
    setServerChatCharacterId: vi.fn(),
    serverChatAssistantKind: null as "character" | "persona" | null,
    setServerChatAssistantKind: vi.fn(),
    serverChatAssistantId: null as string | number | null,
    setServerChatAssistantId: vi.fn(),
    serverChatMetaLoaded: true,
    setServerChatMetaLoaded: vi.fn(),
    isLoading: false,
    setHistoryId: vi.fn(),
    setHistory: vi.fn(),
    setMessages: vi.fn(),
    selectedSystemPrompt: "" as string | null,
    setSelectedSystemPrompt: vi.fn(),
    selectedQuickPrompt: null as string | null,
    setSelectedQuickPrompt: vi.fn(),
    selectedModel: "openai:gpt-4.1-mini" as string | null,
    selectedModelRevision: 0,
    chatDraftAddress: null as import("@/utils/chat-draft-address").ChatDraftAddress | null,
    chatDraftRevision: 0,
    setSelectedModel: vi.fn(),
    setServerChatId: vi.fn(),
    contextFiles: [{ id: "file-1", name: "brief.pdf" }],
    setContextFiles: vi.fn(),
    createChatBranch: vi.fn(),
    streaming: true,
    isSearchingInternet: false,
    selectedCharacter: { id: "character-1", name: "Mira Vale" },
    setSelectedCharacter: vi.fn(),
    selectedAssistant: {
      kind: "character",
      id: "character-1",
      name: "Mira Vale",
    } as AssistantSelection | null,
    serverChatPersonaMemoryMode: null as "read_only" | "read_write" | null,
    setServerChatPersonaMemoryMode: vi.fn(),
    setSelectedAssistant: vi.fn(),
    compareMode: false,
    compareFeatureEnabled: false,
    temporaryChat: true,
    webSearch: true,
    toolChoice: "auto" as const,
    setToolChoice: vi.fn(),
    selectedKnowledge: [{ id: "knowledge-1", title: "Research notes" }],
    ragMediaIds: [101, 202],
    setSelectedKnowledge: vi.fn(),
    setRagMediaIds: vi.fn(),
    stopStreamingRequest: vi.fn(),
    regenerateLastMessage: vi.fn(),
  },
}));

const sessionPersistenceState = vi.hoisted(() => ({
  value: {
    restoreSession: vi.fn(async () => false),
    clearPersistedSession: vi.fn(),
    sessionScopeReady: true,
    hasPersistedSession: false,
    persistedHistoryId: null as string | null,
    persistedServerChatId: null as string | null,
  },
}));

const storageState = vi.hoisted(() => ({
  values: new Map<string, unknown>(),
}));

const layoutShellOverrideState = vi.hoisted(() => ({
  overrides: [] as unknown[],
}));

const modelSettingsState = vi.hoisted(() => ({
  useRealStore: false,
  value: {
    systemPrompt: "",
    setSystemPrompt: vi.fn(),
    setChatLevelKeys: vi.fn(),
    temperature: 0.7 as number | undefined,
    topP: 0.9 as number | undefined,
    topK: undefined as number | undefined,
    numCtx: 8192 as number | undefined,
    numPredict: undefined as number | undefined,
    reasoningEffort: undefined as string | undefined,
    apiProvider: "openai" as string | undefined,
    activeSettingsScope: "openai:gpt-4.1-mini" as string | undefined,
    scopedSettingsByModelKey: {
      "openai:gpt-4.1-mini": { numCtx: 8192 },
    } as Record<string, Record<string, unknown>>,
  },
}));

const chatSettingsState = vi.hoisted(() => ({
  syncChatSettingsForServerChat: vi.fn(async (_params: unknown) => null),
  applyChatSettingsPatch: vi.fn(async (_params: unknown) => null),
}));

const serverChatHistoryState = vi.hoisted(() => ({
  value: [
    {
      id: "tracked-character-chat",
      title: "Mira field notes",
      assistant_kind: "character",
      character_id: "character-1",
      created_at: "2026-05-22T12:00:00.000Z",
      updated_at: "2026-05-22T12:15:00.000Z",
    },
    {
      id: "plain-chat",
      title: "Plain chat",
      assistant_kind: null,
      character_id: null,
      created_at: "2026-05-21T12:00:00.000Z",
      updated_at: "2026-05-21T12:15:00.000Z",
    },
  ],
}));

const connectionState = vi.hoisted(() => ({ isConnected: true, phase: "connected" }));

vi.mock("@/hooks/useConnectionState", async (original) => {
  const actual = await original<typeof import("@/hooks/useConnectionState")>()
  return {
    ...actual,
    useConnectionState: (select?: (state: typeof connectionState) => unknown) =>
      select ? select(connectionState) : connectionState
  }
})

const tldwServerState = vi.hoisted(() => ({
  fetchChatModels: vi.fn(async (): Promise<any[]> => [
    {
      model: "openai:gpt-4.1-mini",
      provider: "openai",
      is_configured: true,
      provider_is_configured: true,
    },
  ]),
}));

const tldwClientState = vi.hoisted(() => ({
  saveChatKnowledge: vi.fn(),
  createNote: vi.fn(),
  initialize: vi.fn(async () => null),
  getProvidersStatus: vi.fn(async () => ({
    providers: [
      {
        name: "openai",
        configured: true,
        requires_api_key: true,
      },
    ],
    any_configured: true,
  })),
  getResearchBundle: vi.fn(async () => ({})),
}));

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string },
      interpolationOptions?: Record<string, unknown>,
    ) => {
      const defaultValue =
        typeof defaultValueOrOptions === "string"
          ? defaultValueOrOptions
          : defaultValueOrOptions?.defaultValue || key;
      const values =
        typeof defaultValueOrOptions === "object" && defaultValueOrOptions
          ? defaultValueOrOptions
          : interpolationOptions;

      return defaultValue.replace(/\{\{(\w+)\}\}/g, (_match, token) =>
        values?.[token] == null ? `{{${token}}}` : String(values[token]),
      );
    },
  }),
}));

// Keep Playground's actual scope effect and the actual settings dialog. The
// composer surface is reduced to its open/close lifecycle for this integration.
const SettingsDialogCaller = () => {
  const [open, setOpen] = React.useState(false);
  return (
    <>
      <button onClick={() => setOpen(true)}>Current Chat Model Settings</button>
      {open && <CurrentChatModelSettings open={open} setOpen={setOpen} />}
    </>
  );
};
vi.mock("@/components/Option/Playground/PlaygroundForm", () => ({
  PlaygroundForm: () =>
    modelSettingsState.useRealStore ? (
      <SettingsDialogCaller />
    ) : (
      <div data-testid="playground-form" />
    ),
}));

vi.mock("@/services/model-settings", () => ({
  getAllModelSettings: async () => ({ temperature: 0.7 }),
}));
vi.mock("@/services/ocr", () => ({ getOCRLanguage: async () => null }));
vi.mock("@/services/actor-settings", async importOriginal => ({
  ...await importOriginal<typeof import("@/services/actor-settings")>(),
  getActorSceneForChat: async ({ target }) => ({
    target, originalRecord: null, settings: (await import("@/types/actor")).createDefaultActorSettings(), origin: "default", profileUnavailable: false
  }),
  saveActorSettingsForChat: vi.fn(async ({ settings }) => settings),
}));
vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [null, vi.fn(), { isLoading: false }],
}));
vi.mock("@/hooks/useSelectedAssistant", () => ({
  useSelectedAssistant: () => [null],
}));
vi.mock("@/hooks/chat/useChatSettingsRecord", () => ({
  useChatSettingsRecord: ({ historyId, serverChatId }: { historyId: string | null; serverChatId: string | null }) => {
    const controller = useHistorySelectionContext();
    const mode = controller!.settingsMode(serverChatId);
    const target = React.useMemo(() => ({ historyId, serverChatId }), [historyId, serverChatId]);
    const rendered = useStoreMessageOption.getState();
    const session = usePlaygroundSessionStore.getState();
    const source = React.useMemo(() => {
      const fence = controller!.fence();
      return captureChatDraftSource(() => fence() && controller!.settingsMode(serverChatId) === mode);
    }, [controller, mode, serverChatId, rendered.historyId, rendered.serverChatId, rendered.chatDraftAddress, rendered.chatDraftRevision,
      session.restoreRevision, session.sourceSelectionRevision]);
    const updateSettings = React.useCallback(async (patch: unknown) => {
      if (!source.isCurrent() || mode === "pending") throw new Error("chat_settings_owner_unavailable");
      const result = mode === "fork"
        ? await controller!.updateForkSettings(patch as any)
        : await chatSettingsState.applyChatSettingsPatch({ ...target, patch });
      if (!source.isCurrent()) throw new Error("chat_settings_owner_unavailable");
      return result;
    }, [controller, mode, target, source]);
    return { settings: null, updateSettings, target, chatKey: null };
  },
}));
vi.mock("@/components/Common/Settings/tabs", async () => ({
  ConversationTab: (
    await import("@/components/Common/Settings/tabs/ConversationTab")
  ).ConversationTab,
  ModelBasicsTab: () => null,
  ActorTab: () => null,
  AdvancedParamsTab: () => null,
}));
vi.mock("@/components/Common/Settings/PromptAssemblyPreview", () => ({
  PromptAssemblyPreview: () => null,
}));
vi.mock("@/components/Common/Settings/LorebookDebugPanel", () => ({
  LorebookDebugPanel: () => null,
}));
vi.mock("@/components/Common/Settings/LlamaCppAdvancedControls", () => ({
  LlamaCppAdvancedControls: () => null,
}));

vi.mock("@/components/Option/Playground/PlaygroundChat", () => ({
  PlaygroundChat: ({ messageView }: { messageView?: string }) => <div data-testid="playground-chat" data-message-view={messageView} />,
}));

vi.mock("@/components/Layouts/Layout", () => ({
  default: ({ children }: { children: React.ReactNode }) => children,
  useOptionLayoutShellOverrides: (overrides: unknown) => {
    layoutShellOverrideState.overrides.push(overrides);
  },
}));

vi.mock("@/components/Sidepanel/Chat/ArtifactsPanel", () => ({
  ArtifactsPanel: () => null,
}));

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => ({
    ...messageOptionState.value,
    effectiveAssistantState: resolveEffectiveAssistantState({
      tracked: {
        assistantKind: messageOptionState.value.serverChatAssistantKind,
        assistantId: messageOptionState.value.serverChatAssistantId,
        characterId: messageOptionState.value.serverChatCharacterId,
      },
      draftSelection: messageOptionState.value.selectedAssistant,
    }),
  }),
}));

vi.mock("@/hooks/usePlaygroundSessionPersistence", () => ({
  usePlaygroundSessionPersistence: () => sessionPersistenceState.value,
}));

vi.mock("@/hooks/playground-session-restore", () => ({
  shouldRestorePersistedPlaygroundSession: () => false,
}));

vi.mock("@/services/app", () => ({
  webUIResumeLastChat: vi.fn(async () => false),
}));

vi.mock("@/services/chat-settings", async importOriginal => ({
  ...await importOriginal<typeof import("@/services/chat-settings")>(),
  applyChatSettingsPatch: (params: unknown) =>
    chatSettingsState.applyChatSettingsPatch(params),
  syncChatSettingsForServerChat: (params: unknown) =>
    chatSettingsState.syncChatSettingsForServerChat(params),
}));

vi.mock("@/services/tldw-server", async (original) => ({
  ...await original<typeof import("@/services/tldw-server")>(),
  fetchChatModels: tldwServerState.fetchChatModels,
}));

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: tldwClientState,
}));

vi.mock("@/db/dexie/helpers", () => ({
  formatToChatHistory: vi.fn(),
  formatToMessage: vi.fn(),
  getHistoryByServerChatId: vi.fn(async () => null),
  getPromptById: vi.fn(async () => null),
  getRecentChatFromWebUI: vi.fn(async () => null),
}));

// Per-chat tool state has its own tests; these mocked stores don't subscribe.
const toolReadFailed = vi.hoisted(() => vi.fn(() => false))
vi.mock("@/hooks/chat/useChatToolState", () => ({ useChatToolState: toolReadFailed }))
vi.mock("@/store/model", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/store/model")>();
  const useSettings = Object.assign(
    (...args: Parameters<typeof actual.useStoreChatModelSettings>) =>
      modelSettingsState.useRealStore
        ? actual.useStoreChatModelSettings(...args)
        : modelSettingsState.value,
    actual.useStoreChatModelSettings,
    { getState: () => modelSettingsState.useRealStore ? actual.useStoreChatModelSettings.getState() : modelSettingsState.value },
  );
  return { ...actual, useStoreChatModelSettings: useSettings };
});

vi.mock("@/hooks/useSmartScroll", () => ({
  useSmartScroll: () => ({
    containerRef: { current: null },
    isAutoScrollToBottom: true,
    autoScrollToBottom: vi.fn(),
  }),
}));

vi.mock("@/services/settings/ui-settings", () => ({
  CHAT_BACKGROUND_IMAGE_SETTING: "chatBackgroundImage",
  CHAT_WINDOW_OPACITY_SETTING: "chatWindowOpacity",
  CHAT_MESSAGE_OPACITY_SETTING: "chatMessageOpacity",
  CHAT_MESSAGE_VIEW_SETTING: "chatMessageView",
  CHAT_CHARACTER_IMAGE_OPACITY_SETTING: "chatCharacterImageOpacity",
  resolveOpacityAlpha: (value: unknown, fallback = 35) =>
    typeof value === "number" && Number.isFinite(value)
      ? value / 100
      : fallback / 100,
  THEME_SETTING: {
    key: "theme",
    defaultValue: "dark"
  },
  HEADER_SHORTCUT_IDS: [],
  SIDEBAR_SHORTCUT_IDS: [],
}));

vi.mock("../Knowledge/utils/unsupported-types", () => ({
  otherUnsupportedTypes: [],
}));

// The selected option/action fixture remains an I/O boundary; synchronous
// route guards and render selectors must read the same current selection.
vi.mock("@/store/option", () => {
  const getState = () => ({
    ...messageOptionState.value,
    compareParentByHistory: {} as Record<string, never>,
  });
  const useOptions = (
    selector?: (state: ReturnType<typeof getState>) => unknown,
  ) => (typeof selector === "function" ? selector(getState()) : getState());
  return { useStoreMessageOption: Object.assign(useOptions, { getState }) };
});

vi.mock("@/store/artifacts", () => ({
  useArtifactsStore: (
    selector: (state: {
      isOpen: boolean;
      active: null;
      isPinned: boolean;
      history: never[];
      unreadCount: number;
      setOpen: ReturnType<typeof vi.fn>;
      closeArtifact: ReturnType<typeof vi.fn>;
      markRead: ReturnType<typeof vi.fn>;
    }) => unknown,
  ) =>
    selector({
      isOpen: false,
      active: null,
      isPinned: false,
      history: [],
      unreadCount: 0,
      setOpen: vi.fn(),
      closeArtifact: vi.fn(),
      markRead: vi.fn(),
    }),
}));

vi.mock("@/hooks/useSetting", () => ({
  useSetting: (setting: string) => {
    const [value, setValue] = React.useState(storageState.values.get("chatMessageView") ?? "transcript");
    if (setting === "chatMessageView") return [value, (next: unknown) => { storageState.values.set(setting, next); setValue(next); }];
    if (setting === "chatWindowOpacity") return [35];
    if (setting === "chatMessageOpacity") return [60];
    if (setting === "chatCharacterImageOpacity") return [100];
    return [""];
  },
}));
vi.mock("@/components/Common/Playground/MessageViewSelect", () => ({
  MessageViewSelect: ({ value, onChange }: { value: string; onChange: (value: string) => void }) => (
    <select aria-label="Message view" value={value} onChange={event => onChange(event.target.value)}>
      <option value="transcript">Transcript</option><option value="conversation">Conversation</option><option value="research">Research</option>
    </select>
  )
}));

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, defaultValue: unknown) => {
    const [value, setValue] = React.useState(
      storageState.values.has(key)
        ? storageState.values.get(key)
        : defaultValue,
    );
    const setStoredValue = (nextValue: unknown) => {
      const resolvedValue =
        typeof nextValue === "function"
          ? (nextValue as (previous: unknown) => unknown)(value)
          : nextValue;
      storageState.values.set(key, resolvedValue);
      setValue(resolvedValue);
    };
    return [value, setStoredValue];
  },
}));

const mediaState = vi.hoisted(() => ({ mobile: false }));
vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => mediaState.mobile,
  useDesktop: () => !mediaState.mobile,
}));

// The phone focus bar's New chat and title read the app's shared chat state;
// the bar's own wiring is what these tests check (CO-01).
const focusBarState = vi.hoisted(() => ({
  title: "",
  startSavedChat: vi.fn(() => true),
}));
vi.mock("@/hooks/useActiveChatTitle", () => ({
  useActiveChatTitle: () => ({ title: focusBarState.title }),
}));
vi.mock("@/hooks/chat/useStartSavedChat", () => ({
  useStartSavedChat: () => focusBarState.startSavedChat,
}));
// The real chat list is the shell's; the focus bar only has to open it and
// close it when a chat is picked.
vi.mock("@/components/Common/ChatSidebar", () => ({
  ChatSidebar: ({ onConversationSelected }: { onConversationSelected?: () => void }) => (
    <div data-testid="focus-chat-list-stub">
      <button type="button" onClick={() => onConversationSelected?.()}>Pick a chat</button>
    </div>
  ),
}));

vi.mock("@/hooks/useLoadLocalConversation", () => ({
  useLoadLocalConversation: () => vi.fn(async () => {}),
}));

vi.mock("@/hooks/useServerChatHistory", () => ({
  useServerChatHistory: () => ({
    data: serverChatHistoryState.value,
    total: serverChatHistoryState.value.length,
    isLoading: false,
    sidebarRefreshState: "ready",
    hasUsableData: true,
    isShowingStaleData: false,
  }),
}));

vi.mock("../playground-shortcuts", () => ({
  resolvePlaygroundShortcutAction: () => null,
}));

vi.mock("@/hooks/useCharacterGreeting", () => ({
  useCharacterGreeting: () => undefined,
}));

vi.mock("react-router-dom", async () => {
  const actual =
    await vi.importActual<typeof import("react-router-dom")>(
      "react-router-dom",
    );
  return {
    ...actual,
    useNavigate: () => vi.fn(),
    useLocation: () => ({
      pathname: window.location.pathname || "/chat",
      search: window.location.search || "",
      hash: window.location.hash || "",
      state: null,
      key: "test-location",
    }),
  };
});

// Mount the deployed shared catalog hook against a real query client. The
// global no-provider fallback represents unknown discovery and never runs IO.
let queryClient: QueryClient;
const renderPlayground = () => render(<Playground />, {
  wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>,
});
afterEach(() => { cleanup(); queryClient.clear(); });

setTestViewportWidth(1536);

describe("Playground cockpit controls", () => {
  beforeEach(() => {
    Object.assign(connectionState, { isConnected: true, phase: "connected" });
    queryClient = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
    useStoreChatModelSettings.setState(useStoreChatModelSettings.getInitialState(), true);
    useActorStore.getState().reset();
    usePlaygroundSessionStore.getState().clearSession();
    forkSettings.controller = null; forkSettings.mode = "ordinary"; forkSettings.current = true; forkSettings.update.mockReset(); forkSettings.update.mockResolvedValue({});
    modelSettingsState.useRealStore = false;
    messageOptionState.value.chatDraftAddress = null;
    messageOptionState.value.chatDraftRevision = 0;
    storageState.values.clear();
    storageState.values.set("playgroundChatContextRailVisible", true);
    storageState.values.set("playgroundChatRuntimeRailVisible", true);
    layoutShellOverrideState.overrides = [];
    mediaState.mobile = false;
    focusBarState.title = "";
    focusBarState.startSavedChat.mockClear();
    modelSettingsState.value.systemPrompt = "";
    modelSettingsState.value.setSystemPrompt = vi.fn();
    modelSettingsState.value.temperature = 0.7;
    modelSettingsState.value.topP = 0.9;
    modelSettingsState.value.topK = undefined;
    modelSettingsState.value.numCtx = 8192;
    modelSettingsState.value.numPredict = undefined;
    modelSettingsState.value.reasoningEffort = undefined;
    modelSettingsState.value.apiProvider = "openai";
    modelSettingsState.value.activeSettingsScope = "openai:gpt-4.1-mini";
    modelSettingsState.value.scopedSettingsByModelKey = {
      "openai:gpt-4.1-mini": { numCtx: 8192 },
    };
    messageOptionState.value.messages = [
      { id: "message-1", role: "user", content: "Hello" },
      { id: "message-2", role: "assistant", content: "Hi" },
    ];
    messageOptionState.value.historyId = "history-1";
    messageOptionState.value.serverChatId = "chat-1";
    messageOptionState.value.serverChatTitle = "Research session";
    messageOptionState.value.serverChatLoadState = "loaded";
    messageOptionState.value.serverChatLoadError = null;
    messageOptionState.value.serverChatLoadRecovery = null;
    messageOptionState.value.serverChatState = "active";
    messageOptionState.value.serverChatTopic = "Research";
    messageOptionState.value.serverChatSource = "webui";
    messageOptionState.value.serverChatCharacterId = null;
    messageOptionState.value.setServerChatCharacterId = vi.fn();
    messageOptionState.value.serverChatAssistantKind = null;
    messageOptionState.value.setServerChatAssistantKind = vi.fn();
    messageOptionState.value.serverChatAssistantId = null;
    messageOptionState.value.setServerChatAssistantId = vi.fn();
    messageOptionState.value.serverChatMetaLoaded = true;
    messageOptionState.value.setServerChatMetaLoaded = vi.fn();
    messageOptionState.value.setServerChatId = vi.fn();
    messageOptionState.value.setHistoryId = vi.fn();
    messageOptionState.value.setHistory = vi.fn();
    messageOptionState.value.setMessages = vi.fn();
    messageOptionState.value.streaming = true;
    messageOptionState.value.isSearchingInternet = false;
    messageOptionState.value.selectedSystemPrompt = "";
    messageOptionState.value.setSelectedSystemPrompt = vi.fn();
    messageOptionState.value.selectedQuickPrompt = null;
    messageOptionState.value.setSelectedQuickPrompt = vi.fn();
    messageOptionState.value.selectedModel = "openai:gpt-4.1-mini";
    messageOptionState.value.selectedCharacter = {
      id: "character-1",
      name: "Mira Vale",
    };
    messageOptionState.value.selectedAssistant = {
      kind: "character",
      id: "character-1",
      name: "Mira Vale",
      metadata: { selectionMode: "tracked" },
    };
    messageOptionState.value.serverChatPersonaMemoryMode = null;
    messageOptionState.value.setServerChatPersonaMemoryMode = vi.fn();
    messageOptionState.value.temporaryChat = true;
    messageOptionState.value.webSearch = true;
    messageOptionState.value.toolChoice = "auto";
    messageOptionState.value.setToolChoice = vi.fn();
    messageOptionState.value.contextFiles = [{ id: "file-1", name: "brief.pdf" }];
    messageOptionState.value.setContextFiles = vi.fn();
    messageOptionState.value.selectedKnowledge = [
      { id: "knowledge-1", title: "Research notes" },
    ];
    messageOptionState.value.setSelectedKnowledge = vi.fn();
    messageOptionState.value.ragMediaIds = [101, 202];
    messageOptionState.value.setRagMediaIds = vi.fn();
    messageOptionState.value.stopStreamingRequest = vi.fn();
    messageOptionState.value.regenerateLastMessage = vi.fn();
    messageOptionState.value.setSelectedAssistant = vi.fn(async (value, options) => {
      if (options?.isCurrent?.() === false) return false;
      messageOptionState.value.setSelectedCharacter(value);
      return true;
    });
    messageOptionState.value.setSelectedCharacter = vi.fn();
    sessionPersistenceState.value.clearPersistedSession = vi.fn();
    chatSettingsState.syncChatSettingsForServerChat.mockClear();
    chatSettingsState.applyChatSettingsPatch.mockClear();
    tldwServerState.fetchChatModels.mockReset();
    tldwServerState.fetchChatModels.mockResolvedValue([
      {
        model: "openai:gpt-4.1-mini",
        provider: "openai",
        is_configured: true,
        provider_is_configured: true,
      },
    ]);
    tldwClientState.initialize.mockClear();
    tldwClientState.getProvidersStatus.mockReset();
    tldwClientState.getProvidersStatus.mockResolvedValue({
      providers: [
        {
          name: "openai",
          configured: true,
          requires_api_key: true,
        },
      ],
      any_configured: true,
    });
    tldwClientState.getResearchBundle.mockClear();
    useMcpToolsStore.setState({
      healthState: "healthy",
      toolsLoading: false,
      discoveredTools: [{ name: "search" } as never],
      chatTools: [{ name: "search" } as never],
      toolCounts: {
        discovered: 4,
        executable: 3,
        disabled: 1,
        colliding: 0,
        chatEnabled: 2,
      },
    });
  });

  it.each([true, false])("explains an uncertain excerpt save (server message %s)", async server => {
    const error = vi.spyOn(notification, "error").mockImplementation(() => {});
    const save = server ? tldwClientState.saveChatKnowledge : tldwClientState.createNote;
    save.mockRejectedValueOnce(new Error("private save detail"));
    const pill = vi.spyOn(selection, "TranscriptSelectionPill").mockImplementation(({ onSaveToNote }) => (
      <button onClick={() => void onSaveToNote({
        excerpt: "An excerpt", messageId: "local", serverMessageId: server ? "remote" : null,
        role: "assistant", surroundingText: ""
      })}>Save excerpt</button>
    ));
    try {
      renderPlayground();
      fireEvent.click(await screen.findByRole("button", { name: "Save excerpt" }));
      await waitFor(() => expect(error).toHaveBeenCalledWith(expect.objectContaining({
        description: "Could not confirm the save to Notes. Check Notes before trying again."
      })));
      expect(save).toHaveBeenCalledOnce();
    } finally {
      pill.mockRestore();
      error.mockRestore();
      save.mockClear();
    }
  });

  it.each(["different-chat", "same-id-new-draft"])("refuses a retained settings callback after %s retirement", async retirement => {
    messageOptionState.value.historyId = "original-local";
    messageOptionState.value.serverChatId = "original-chat";
    forkSettings.controller = { settingsMode: () => "ordinary", fence: forkSettings.fence };
    const { result } = renderHook(() => useChatSettingsRecord({ historyId: "original-local", serverChatId: "original-chat" }));
    const retained = result.current.updateSettings;
    if (retirement === "different-chat") {
      messageOptionState.value.historyId = "new-local";
      messageOptionState.value.serverChatId = "new-chat";
    } else messageOptionState.value.chatDraftRevision++;
    await expect(retained({ assistantOverlay: null })).rejects.toThrow("chat_settings_owner_unavailable");
    expect(chatSettingsState.applyChatSettingsPatch).not.toHaveBeenCalled();
    expect(forkSettings.update).not.toHaveBeenCalled();
    expect(messageOptionState.value.setSelectedAssistant).not.toHaveBeenCalled();
  });

  it("carries a Prompts handoff through Strict Mode and drops it on account change", async () => {
    modelSettingsState.useRealStore = true
    messageOptionState.value.historyId = null
    messageOptionState.value.serverChatId = null
    messageOptionState.value.messages = []
    const store = useStoreChatModelSettings.getState
    store().setActiveSettingsScope("openai:a")
    store().setChatDraftPrompt("Explicit draft")
    const view = render(
      <React.StrictMode>
        <QueryClientProvider client={queryClient}><Playground /></QueryClientProvider>
      </React.StrictMode>
    )
    await waitFor(() => expect(store().systemPrompt).toBe("Explicit draft"))
    act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    expect(store().systemPrompt).toBeUndefined()
    view.unmount()
    expect(store().pendingChatPrompt).toBeUndefined()
  })

  it("warns beside the composer when stored chat instructions could not be read", () => {
    toolReadFailed.mockReturnValue(true)
    try {
      renderPlayground()
      expect(screen.getByText(/could not load this chat.s instructions/i)).toHaveAttribute("role", "alert")
    } finally {
      toolReadFailed.mockReturnValue(false)
    }
  })

  it("keeps a freshly entered prompt through the real Playground scope effect and dialog remount without an explicit provider", async () => {
    modelSettingsState.useRealStore = true;
    useStoreChatModelSettings.getState().reset();
    const selectedModel =
      "tldw:../../../Working/Language_Models/gemma-4-26B-A4B/gemma-4-26B-A4B-it-ultra-uncensored-heretic-Q4_K_M.gguf";
    messageOptionState.value.selectedModel = selectedModel;
    messageOptionState.value.selectedCharacter = null;
    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.messages = [];
    messageOptionState.value.historyId = null;
    messageOptionState.value.serverChatId = null;
    messageOptionState.value.chatDraftAddress = { kind: "fresh", id: "settings-draft", scope: { type: "global" }, temporary: false };
    forkSettings.controller = {
      settingsMode: () => "ordinary", fence: forkSettings.fence,
      getCurrent: () => ({ status: "idle", owner: null, view: null }),
      getSignal: () => undefined,
      draftAccount: {
        requestScope: { config: { serverUrl: "https://settings.test", authMode: "single-user" }, userId: 1 },
        isCurrent: () => forkSettings.current
      }
    };
    messageOptionState.value.streaming = false;
    tldwServerState.fetchChatModels.mockResolvedValue([
      { model: selectedModel, provider: "llama.cpp" },
    ]);
    render(
      <QueryClientProvider client={queryClient}>
        <Playground />
      </QueryClientProvider>,
    );
    await waitFor(() =>
      expect(useStoreChatModelSettings.getState().activeSettingsScope).toBe(
        selectedModel,
      ),
    );
    expect(useStoreChatModelSettings.getState().apiProvider).toBeUndefined();
    const settingsButton = screen.getByRole("button", {
      name: "Current Chat Model Settings",
    });
    fireEvent.click(settingsButton);
    fireEvent.click(
      await screen.findByRole("tab", { name: "Conversation" }),
    );
    const instruction =
      "UAT367 NATIVE ORBIT742. Describe visible image contents accurately in one short sentence.";
    fireEvent.change(
      await screen.findByPlaceholderText("Enter System Prompt"),
      { target: { value: instruction } },
    );
    fireEvent.click(
      within(screen.getByRole("dialog")).getByRole("button", { name: /^save$/i }),
    );
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument(),
    );
    expect(useStoreChatModelSettings.getState().systemPrompt).toBe(instruction);
    fireEvent.click(settingsButton);
    fireEvent.click(
      await screen.findByRole("tab", { name: "Conversation" }),
    );
    expect(
      await screen.findByPlaceholderText("Enter System Prompt"),
    ).toHaveValue(instruction);
  }, 15_000);

  it("surfaces existing context and runtime state in cockpit rails", async () => {
    messageOptionState.value.selectedQuickPrompt = "Draft a concise summary";
    modelSettingsState.value.systemPrompt = "Be curious.";
    const openKnowledgePanel = vi.fn();
    const openModelSettings = vi.fn();
    const openActorSettings = vi.fn();
    const openAssistantSelect = vi.fn();
    const openMcpSettings = vi.fn();
    const toggleWebSearch = vi.fn();
    const setTemporaryChat = vi.fn();
    window.addEventListener("tldw:open-knowledge-panel", openKnowledgePanel);
    window.addEventListener("tldw:open-model-settings", openModelSettings);
    window.addEventListener("tldw:open-actor-settings", openActorSettings);
    window.addEventListener(OPEN_ASSISTANT_SELECT_EVENT, openAssistantSelect);
    window.addEventListener(OPEN_MCP_SETTINGS_EVENT, openMcpSettings);
    window.addEventListener(TOGGLE_WEB_SEARCH_EVENT, toggleWebSearch);
    window.addEventListener(SET_TEMPORARY_CHAT_EVENT, setTemporaryChat);

    try {
      renderPlayground();

      const leftRail = await screen.findByTestId("playground-cockpit-left-rail");
      const contextRail = within(leftRail).getByTestId("playground-context-rail");
      const compositionPreview = within(contextRail).getByRole("region", {
        name: "Next message composition",
      });
      fireEvent.click(within(compositionPreview).getByRole("button", { name: "Expand Request preview" }));
      expect(within(compositionPreview).getByText("Inline system prompt selected")).toBeInTheDocument();
      expect(within(compositionPreview).getByText("Mira Vale")).toBeInTheDocument();
      // The model reads "model (Provider)", not the raw route (CC-06).
      expect(
        within(compositionPreview).getAllByText("gpt-4.1-mini (OpenAI)").length,
      ).toBeGreaterThan(0);
      expect(within(compositionPreview).getAllByText("MCP tools").length).toBeGreaterThan(0);
      expect(
        within(compositionPreview).getByText("Scope: gpt-4.1-mini (OpenAI)"),
      ).toBeInTheDocument();
      expect(within(contextRail).getByText("1 file")).toBeInTheDocument();
      expect(
        within(contextRail).getByText("1 knowledge item"),
      ).toBeInTheDocument();
      expect(within(contextRail).getByText("2 media items")).toBeInTheDocument();
      expect(
        screen.queryByRole("status", { name: "Chat status" }),
      ).not.toBeInTheDocument();
      expect(within(contextRail).getByText("Temporary chat")).toBeInTheDocument();
      expect(within(contextRail).getByText("History linked")).toBeInTheDocument();
      expect(
        within(contextRail).getAllByText("Prompt", { exact: true })[0],
      ).toBeInTheDocument();
      expect(
        within(contextRail).queryByText("Quick prompt"),
      ).not.toBeInTheDocument();
      expect(
        within(contextRail).queryByText("Draft a concise summary"),
      ).not.toBeInTheDocument();
      fireEvent.click(
        within(contextRail).getByRole("button", { name: "Clear instructions" }),
      );
      expect(messageOptionState.value.setSelectedQuickPrompt).toHaveBeenCalledWith(
        null,
      );
      expect(messageOptionState.value.setSelectedSystemPrompt).toHaveBeenCalledWith(
        "",
      );
      expect(
        contextRail.querySelector("[data-cockpit-prompt-select-trigger]"),
      ).toHaveFocus();
      expect(messageOptionState.value.setContextFiles).not.toHaveBeenCalled();
      expect(within(contextRail).queryByText("1 file(s)")).toBeNull();
      fireEvent.click(
        within(contextRail).getByRole("button", { name: "Clear files" }),
      );
      fireEvent.click(
        within(contextRail).getByRole("button", { name: "Clear knowledge" }),
      );
      fireEvent.click(
        within(contextRail).getByRole("button", {
          name: "Clear media items",
        }),
      );
      expect(messageOptionState.value.setContextFiles).toHaveBeenCalledWith([]);
      expect(messageOptionState.value.setSelectedKnowledge).toHaveBeenCalledWith(
        null,
      );
      expect(messageOptionState.value.setRagMediaIds).toHaveBeenCalledWith(null);
      // Web search is toggled in the Tools tray (CC-08); the rail lists it as
      // a source while it is on, with a way to turn it off.
      expect(
        within(contextRail).queryByRole("button", { name: "Web search" }),
      ).toBeNull();
      fireEvent.click(
        within(contextRail).getByRole("button", { name: "Disable web search" }),
      );
      expect(toggleWebSearch).toHaveBeenCalledTimes(1);

      fireEvent.click(
        within(contextRail).getByRole("button", {
          name: "Add sources from Search & Context",
        }),
      );
      expect(openKnowledgePanel).toHaveBeenCalledTimes(1);
      fireEvent.click(
        within(contextRail).getByRole("button", {
          name: /save conversation/i,
        }),
      );
      expect(setTemporaryChat).toHaveBeenCalledTimes(1);
      expect(
        (setTemporaryChat.mock.calls[0]?.[0] as CustomEvent<{ next: boolean }>)
          .detail,
      ).toEqual({ next: false });

      const rightRail = screen.getByTestId("playground-cockpit-right-rail");
      const runtimeInspector = within(rightRail).getByTestId(
        "playground-runtime-inspector",
      );
      expect(within(runtimeInspector).getByText("Streaming")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("Provider")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("OpenAI")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("Model")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("gpt-4.1-mini")).toBeInTheDocument();
      // The raw route stays available to screen readers (CC-06).
      expect(
        within(runtimeInspector).getByText("Route openai:gpt-4.1-mini"),
      ).toBeInTheDocument();
      fireEvent.click(within(runtimeInspector).getByText("Default settings"));
      expect(within(runtimeInspector).getByText("Temperature")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("0.7")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("Default settings")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("Context")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("8192")).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("Override")).toBeInTheDocument();
      fireEvent.click(
        within(runtimeInspector).getByRole("button", {
          name: "Stop generation",
        }),
      );
      expect(messageOptionState.value.stopStreamingRequest).toHaveBeenCalledTimes(
        1,
      );
      expect(
        within(runtimeInspector).getByRole("button", {
          name: "Regenerate last response",
        }),
      ).toBeDisabled();
      expect(
        within(runtimeInspector).getByText(
          "Wait for the current turn to finish before regenerating.",
        ),
      ).toBeInTheDocument();
      expect(within(runtimeInspector).getByText("2 messages")).toBeInTheDocument();
      expect(within(contextRail).getAllByText("Mira Vale")[0]).toBeInTheDocument();
      const mcpCounts = within(runtimeInspector).getByLabelText(
        "MCP tool state counts",
      );
      expect(within(mcpCounts).getByText("Discovered")).toBeInTheDocument();
      expect(
        within(mcpCounts).getByText("Discovered").nextElementSibling,
      ).toHaveTextContent("4");
      expect(within(mcpCounts).getByText("Executable")).toBeInTheDocument();
      expect(
        within(mcpCounts).getByText("Executable").nextElementSibling,
      ).toHaveTextContent("3");
      expect(within(mcpCounts).getByText("Chat-enabled")).toBeInTheDocument();
      expect(
        within(mcpCounts).getByText("Chat-enabled").nextElementSibling,
      ).toHaveTextContent("2");
      expect(within(mcpCounts).getByText("User-disabled")).toBeInTheDocument();
      expect(
        within(mcpCounts).getByText("User-disabled").nextElementSibling,
      ).toHaveTextContent("1");
      expect(within(mcpCounts).getByText("Unavailable")).toBeInTheDocument();
      expect(
        within(mcpCounts).getByText("Unavailable").nextElementSibling,
      ).toHaveTextContent("1");

      fireEvent.click(
        within(runtimeInspector).getByRole("button", {
          name: /open model settings/i,
        }),
      );
      fireEvent.click(
        within(contextRail).getByRole("button", {
          name: /select character or persona/i,
        }),
      );
      fireEvent.click(
        within(runtimeInspector).getByRole("button", {
          name: "MCP tool choice Required",
        }),
      );
      fireEvent.click(
        within(runtimeInspector).getByRole("button", {
          name: "Configure MCP tools",
        }),
      );

      expect(openModelSettings).toHaveBeenCalledTimes(1);
      expect(
        (openModelSettings.mock.calls[0]?.[0] as CustomEvent<{
          returnFocusSelector: string;
          settingsScope: string;
        }>).detail,
      ).toEqual({
        returnFocusSelector: "[data-cockpit-model-settings-trigger]",
        settingsScope: "openai:gpt-4.1-mini",
      });
      expect(openAssistantSelect).toHaveBeenCalledTimes(1);
      expect(openActorSettings).not.toHaveBeenCalled();
      expect(messageOptionState.value.setToolChoice).toHaveBeenCalledWith(
        "required",
      );
      expect(openMcpSettings).toHaveBeenCalledTimes(1);
      expect(
        (openMcpSettings.mock.calls[0]?.[0] as CustomEvent<{
          returnFocusSelector: string;
        }>).detail,
      ).toEqual({
        returnFocusSelector: "[data-cockpit-mcp-settings-trigger]",
      });
    } finally {
      window.removeEventListener("tldw:open-knowledge-panel", openKnowledgePanel);
      window.removeEventListener("tldw:open-model-settings", openModelSettings);
      window.removeEventListener("tldw:open-actor-settings", openActorSettings);
      window.removeEventListener(OPEN_ASSISTANT_SELECT_EVENT, openAssistantSelect);
      window.removeEventListener(OPEN_MCP_SETTINGS_EVENT, openMcpSettings);
      window.removeEventListener(TOGGLE_WEB_SEARCH_EVENT, toggleWebSearch);
      window.removeEventListener(SET_TEMPORARY_CHAT_EVENT, setTemporaryChat);
    }
  }, 15000);

  it("surfaces active web search state in the cockpit context rail", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.isSearchingInternet = true;
    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.selectedCharacter = null;

    renderPlayground();

    const contextRail = within(
      await screen.findByTestId("playground-cockpit-left-rail"),
    ).getByTestId("playground-context-rail");
    expect(within(contextRail).getByText("Web search")).toBeInTheDocument();
    // Web search stays on for the chat, so the rail must not say "next message".
    expect(
      within(contextRail).getByText("On for this chat."),
    ).toBeInTheDocument();
    expect(
      within(contextRail).getByRole("button", { name: "Disable web search" }),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("status", { name: "Chat status" }),
    ).not.toBeInTheDocument();
  });

  it("logs selected prompt lookup failures while keeping the prompt unavailable state visible", async () => {
    const promptLookupWarning = vi
      .spyOn(console, "warn")
      .mockImplementation(() => undefined);
    vi.mocked(getPromptById).mockRejectedValueOnce(
      new Error("prompt cache unavailable"),
    );
    messageOptionState.value.selectedSystemPrompt = "prompt-missing";

    try {
      renderPlayground();

      const contextRail = within(
        await screen.findByTestId("playground-cockpit-left-rail"),
      ).getByTestId("playground-context-rail");

      await waitFor(() => {
        expect(promptLookupWarning).toHaveBeenCalledWith(
          "[Playground] Failed to resolve selected system prompt",
          expect.objectContaining({
            promptId: "prompt-missing",
            error: expect.any(Error),
          }),
        );
      });
      expect(
        within(contextRail).getAllByText("Prompt details unavailable").length,
      ).toBeGreaterThan(0);
    } finally {
      promptLookupWarning.mockRestore();
    }
  });

  it("keeps prompt and assistant instructions beside sources and removes one knowledge item at a time", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedQuickPrompt = "Draft a concise summary";
    modelSettingsState.value.systemPrompt = "Be curious.";
    messageOptionState.value.selectedKnowledge = [
      { id: "knowledge-1", title: "Research notes" },
      { id: "knowledge-2", title: "Protocol notes" },
    ];

    renderPlayground();

    const contextRail = within(
      await screen.findByTestId("playground-cockpit-left-rail"),
    ).getByTestId("playground-context-rail");
    const sourceList = within(contextRail).getByRole("list", {
      name: "Context sources",
    });

    const promptSource = within(contextRail).getByRole("region", { name: "Instructions" });
    expect(within(promptSource).getByText("Custom prompt")).toBeInTheDocument();
    expect(within(promptSource).getByText("Inline system prompt selected")).toBeInTheDocument();
    const assistantSource = within(promptSource).getByRole("region", { name: "Assistant" });
    expect(within(assistantSource).getByText("Mira Vale")).toBeInTheDocument();
    expect(within(assistantSource).getByText("Character")).toBeInTheDocument();
    expect(within(sourceList).queryByText("Mira Vale")).toBeNull();
    expect(within(sourceList).queryByText("Quick prompt")).toBeNull();

    const protocolSource = within(sourceList).getByText("Protocol notes").closest("li");
    expect(protocolSource).not.toBeNull();
    fireEvent.click(
      within(protocolSource as HTMLElement).getByRole("button", {
        name: "Remove Protocol notes",
      }),
    );
    expect(messageOptionState.value.setSelectedKnowledge).toHaveBeenCalledWith([
      { id: "knowledge-1", title: "Research notes" },
    ]);

    fireEvent.click(
      within(promptSource as HTMLElement).getByRole("button", {
        name: "Clear instructions",
      }),
    );
    expect(messageOptionState.value.setSelectedQuickPrompt).toHaveBeenCalledWith(
      null,
    );
    expect(messageOptionState.value.setSelectedSystemPrompt).toHaveBeenCalledWith(
      "",
    );
    expect(messageOptionState.value.setContextFiles).not.toHaveBeenCalled();

    fireEvent.click(
      within(assistantSource as HTMLElement).getByRole("button", {
        name: "Clear assistant",
      }),
    );
    await waitFor(() => {
      expect(messageOptionState.value.setSelectedAssistant).toHaveBeenCalledWith(null, expect.objectContaining({ isCurrent: expect.any(Function) }));
      expect(messageOptionState.value.setSelectedCharacter).toHaveBeenCalledWith(
        null,
      );
    });
  });

  it("shows server session title and recoverable load errors in the context rail", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.temporaryChat = false;
    messageOptionState.value.historyId = null;
    messageOptionState.value.serverChatId = "chat-2";
    messageOptionState.value.serverChatTitle = "Archived investigation";
    messageOptionState.value.serverChatLoadState = "failed";
    messageOptionState.value.serverChatLoadError = "GET /api/v1/chats/chat-2/messages";
    messageOptionState.value.serverChatLoadRecovery = "Check whether the chat is still in History.";

    renderPlayground();

    const contextRail = within(
      await screen.findByTestId("playground-cockpit-left-rail"),
    ).getByTestId("playground-context-rail");

    expect(within(contextRail).getByText("Server chat")).toBeInTheDocument();
    expect(
      within(contextRail).getByText("Archived investigation"),
    ).toBeInTheDocument();
    expect(within(contextRail).getByText("Load failed")).toBeInTheDocument();
    expect(
      within(contextRail).getByText("Check whether the chat is still in History."),
    ).toBeInTheDocument();
    expect(contextRail).not.toHaveTextContent("/api/v1/chats");
    expect(within(contextRail).queryByText("No saved history yet")).toBeNull();
  });

  it("surfaces unavailable MCP without enabling cockpit-only tool choice", async () => {
    useMcpToolsStore.setState({
      healthState: "unavailable",
      toolsLoading: false,
      discoveredTools: [],
      chatTools: [],
    });
    const openMcpSettings = vi.fn();
    window.addEventListener(OPEN_MCP_SETTINGS_EVENT, openMcpSettings);

    try {
      renderPlayground();

      const runtimeInspector = within(
        await screen.findByTestId("playground-cockpit-right-rail"),
      ).getByTestId("playground-runtime-inspector");

      expect(
        within(runtimeInspector).getByText("MCP unavailable"),
      ).toBeInTheDocument();
      expect(
        within(runtimeInspector).getByText("MCP tools unavailable"),
      ).toBeInTheDocument();
      expect(
        within(runtimeInspector).queryByRole("button", {
          name: "MCP tool choice Auto",
        }),
      ).toBeNull();

      fireEvent.click(
        within(runtimeInspector).getByRole("button", {
          name: "Configure MCP tools",
        }),
      );

      expect(messageOptionState.value.setToolChoice).not.toHaveBeenCalled();
      expect(openMcpSettings).toHaveBeenCalledTimes(1);
    } finally {
      window.removeEventListener(OPEN_MCP_SETTINGS_EVENT, openMcpSettings);
    }
  });

  it("passes persona memory mode through to the cockpit assistant summary", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = {
      kind: "persona",
      id: "persona-1",
      name: "Research Persona",
      metadata: { selectionMode: "tracked" },
    };
    messageOptionState.value.selectedCharacter = {
      id: "legacy-character",
      name: "Legacy Character",
    };
    messageOptionState.value.serverChatPersonaMemoryMode = "read_write";

    renderPlayground();

    const assistant = within(
      await screen.findByTestId("playground-cockpit-left-rail"),
    ).getByRole("region", { name: "Assistant" });
    expect(
      within(assistant).getByText("Research Persona"),
    ).toBeInTheDocument();
    expect(
      within(assistant).getByText("Persona selected - memory read/write"),
    ).toBeInTheDocument();
    expect(
      within(assistant).queryByRole("button", {
        name: "Open Scene Director",
      }),
    ).toBeNull();
    expect(
      within(assistant).getByText(
        "Scene Director is available for character-backed chats.",
      ),
    ).toBeInTheDocument();
  });

  it("opens the assistant selector on the character tab for character mode", async () => {
    const openAssistantSelect = vi.fn();
    window.addEventListener(OPEN_ASSISTANT_SELECT_EVENT, openAssistantSelect);

    try {
      renderPlayground();

      const assistant = within(
        await screen.findByTestId("playground-cockpit-left-rail"),
      ).getByRole("region", { name: "Assistant" });

      fireEvent.click(
        within(assistant).getByRole("button", {
          name: /select character or persona/i,
        }),
      );

      expect(openAssistantSelect).toHaveBeenCalledTimes(1);
      expect(
        (openAssistantSelect.mock.calls[0]?.[0] as CustomEvent).detail,
      ).toEqual(
        expect.objectContaining({
          tab: "character",
          applyAs: "tracked",
          source: "playground-cockpit",
          returnFocusSelector: "[data-cockpit-assistant-select-trigger]",
        }),
      );
    } finally {
      window.removeEventListener(OPEN_ASSISTANT_SELECT_EVENT, openAssistantSelect);
    }
  });

  it("opens the assistant selector on the persona tab for persona mode", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = {
      kind: "persona",
      id: "persona-1",
      name: "Research Persona",
      metadata: { selectionMode: "tracked" },
    };
    messageOptionState.value.selectedCharacter = {
      id: "legacy-character",
      name: "Legacy Character",
    };
    const openAssistantSelect = vi.fn();
    window.addEventListener(OPEN_ASSISTANT_SELECT_EVENT, openAssistantSelect);

    try {
      renderPlayground();

      const assistant = within(
        await screen.findByTestId("playground-cockpit-left-rail"),
      ).getByRole("region", { name: "Assistant" });

      fireEvent.click(
        within(assistant).getByRole("button", {
          name: /select character or persona/i,
        }),
      );

      expect(openAssistantSelect).toHaveBeenCalledTimes(1);
      expect(
        (openAssistantSelect.mock.calls[0]?.[0] as CustomEvent).detail,
      ).toEqual(
        expect.objectContaining({
          tab: "persona",
          applyAs: "tracked",
          source: "playground-cockpit",
          returnFocusSelector: "[data-cockpit-assistant-select-trigger]",
        }),
      );
    } finally {
      window.removeEventListener(OPEN_ASSISTANT_SELECT_EVENT, openAssistantSelect);
    }
  });

  it("opens the assistant selector on characters when no assistant is selected", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.selectedCharacter = null;
    const openAssistantSelect = vi.fn();
    window.addEventListener(OPEN_ASSISTANT_SELECT_EVENT, openAssistantSelect);

    try {
      renderPlayground();

      const assistant = within(
        await screen.findByTestId("playground-cockpit-left-rail"),
      ).getByRole("region", { name: "Assistant" });

      fireEvent.click(
        within(assistant).getByRole("button", {
          name: /select character or persona/i,
        }),
      );

      expect(
        (openAssistantSelect.mock.calls[0]?.[0] as CustomEvent).detail,
      ).toEqual(
        expect.objectContaining({
          tab: "character",
          applyAs: "tracked",
          returnFocusSelector: "[data-cockpit-assistant-select-trigger]",
        }),
      );
    } finally {
      window.removeEventListener(OPEN_ASSISTANT_SELECT_EVENT, openAssistantSelect);
    }
  });

  it("clears canonical assistant state and the legacy character mirror from the context rail", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = {
      kind: "persona",
      id: "persona-1",
      name: "Research Persona",
      metadata: { selectionMode: "tracked" },
    };
    messageOptionState.value.selectedCharacter = {
      id: "legacy-character",
      name: "Legacy Character",
    };

    const { rerender } = renderPlayground();

    const assistant = within(
      await screen.findByTestId("playground-cockpit-left-rail"),
    ).getByRole("region", { name: "Assistant" });
    expect(within(assistant).getByText("Research Persona")).toBeInTheDocument();
    expect(within(assistant).queryByText("Legacy Character")).toBeNull();

    const clearButton = within(assistant).getByRole("button", {
      name: "Clear assistant",
    });
    clearButton.focus();
    fireEvent.click(clearButton);

    expect(document.activeElement).toBe(clearButton);
    await waitFor(() => {
      expect(messageOptionState.value.setSelectedAssistant).toHaveBeenCalledWith(null, expect.objectContaining({ isCurrent: expect.any(Function) }));
      expect(messageOptionState.value.setSelectedCharacter).toHaveBeenCalledWith(
        null,
      );
    });

    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.selectedCharacter = null;
    rerender(<Playground />);
    const updatedAssistant = within(
      screen.getByTestId("playground-cockpit-left-rail"),
    ).getByRole("region", { name: "Assistant" });
    expect(
      within(updatedAssistant).getAllByText("No assistant selected")
        .length,
    ).toBeGreaterThan(0);
    expect(within(updatedAssistant).queryByText("Legacy Character")).toBeNull();
    await waitFor(() => {
      expect(document.activeElement).toHaveAttribute("data-cockpit-assistant-select-trigger");
      expect(document.activeElement?.closest("[hidden]")).toBeNull();
    });
  });

  it("clears tracked server-chat assistant metadata from the context rail", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = {
      kind: "character",
      id: "character-1",
      name: "Mira Vale",
    };
    messageOptionState.value.selectedCharacter = {
      id: "character-1",
      name: "Mira Vale",
    };
    messageOptionState.value.serverChatId = "tracked-character-chat";
    messageOptionState.value.serverChatCharacterId = "character-1";
    messageOptionState.value.serverChatAssistantKind = "character";
    messageOptionState.value.serverChatAssistantId = "character-1";
    messageOptionState.value.serverChatPersonaMemoryMode = null;
    messageOptionState.value.serverChatMetaLoaded = true;

    renderPlayground();

    const assistant = within(
      await screen.findByTestId("playground-cockpit-left-rail"),
    ).getByRole("region", { name: "Assistant" });
    fireEvent.click(
      within(assistant).getByRole("button", {
        name: "Clear assistant",
      }),
    );

    await waitFor(() => {
      expect(messageOptionState.value.setSelectedAssistant).toHaveBeenCalledWith(null, expect.objectContaining({ isCurrent: expect.any(Function) }));
      expect(messageOptionState.value.setSelectedCharacter).toHaveBeenCalledWith(
        null,
      );
      expect(messageOptionState.value.setServerChatCharacterId).toHaveBeenCalledWith(
        null,
      );
      expect(
        messageOptionState.value.setServerChatAssistantKind,
      ).toHaveBeenCalledWith(null);
      expect(messageOptionState.value.setServerChatAssistantId).toHaveBeenCalledWith(
        null,
      );
      expect(
        messageOptionState.value.setServerChatPersonaMemoryMode,
      ).toHaveBeenCalledWith(null);
      expect(messageOptionState.value.setServerChatMetaLoaded).toHaveBeenCalledWith(
        false,
      );
      expect(messageOptionState.value.setServerChatId).toHaveBeenCalledWith(null);
      expect(sessionPersistenceState.value.clearPersistedSession).toHaveBeenCalled();
    });
  });

  it("clears persisted assistant overlay settings when returning to plain chat", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.historyId = "history-overlay";
    messageOptionState.value.serverChatId = "overlay-chat";
    messageOptionState.value.selectedAssistant = {
      kind: "persona",
      id: "persona-overlay",
      name: "Overlay Persona",
      metadata: {
        selectionMode: "overlay",
      },
    } as any;
    messageOptionState.value.selectedCharacter = null;

    renderPlayground();

    const assistant = within(
      await screen.findByTestId("playground-cockpit-left-rail"),
    ).getByRole("region", { name: "Assistant" });
    fireEvent.click(
      within(assistant).getByRole("button", {
        name: "Clear assistant",
      }),
    );

    await waitFor(() => {
      expect(chatSettingsState.applyChatSettingsPatch).toHaveBeenCalledWith({
        historyId: "history-overlay",
        serverChatId: "overlay-chat",
        patch: {
          assistantOverlay: null,
        },
      });
    });
    expect(messageOptionState.value.setSelectedAssistant).toHaveBeenCalledWith(null, expect.objectContaining({ isCurrent: expect.any(Function) }));
    expect(messageOptionState.value.setSelectedCharacter).toHaveBeenCalledWith(null);
  });

  it.each(["success", "scope-change", "failed", "pending"])("clears a copied child's overlay only through its current scoped settings action: %s", async outcome => {
    forkSettings.mode = outcome === "pending" ? "pending" : "fork";
    messageOptionState.value.streaming = false;
    messageOptionState.value.historyId = null;
    messageOptionState.value.serverChatId = "fork-child";
    messageOptionState.value.selectedAssistant = {kind: "persona", id: "overlay", name: "Overlay", metadata: {selectionMode: "overlay"}} as any;
    messageOptionState.value.selectedCharacter = null;
    let finish!: () => void;
    forkSettings.update.mockImplementation(() => new Promise((resolve, reject) => { finish = () => outcome === "failed" ? reject(new Error("lost response")) : resolve({}); }));
    renderPlayground();
    const inspector = within(await screen.findByTestId("playground-cockpit-left-rail")).getByRole("region", { name: "Assistant" });
    fireEvent.click(within(inspector).getByRole("button", {name: "Clear assistant"}));
    if (outcome !== "pending") {
      await waitFor(() => expect(forkSettings.update).toHaveBeenCalledWith({assistantOverlay: null}));
      expect(messageOptionState.value.setServerChatId).not.toHaveBeenCalled();
      if (outcome === "scope-change") forkSettings.current = false;
      await act(async () => finish());
    } else await act(async () => {});
    expect(chatSettingsState.applyChatSettingsPatch).not.toHaveBeenCalled();
    if (outcome === "success") expect(messageOptionState.value.setServerChatId).toHaveBeenCalledWith(null);
    else {
      expect(messageOptionState.value.setServerChatId).not.toHaveBeenCalled();
      expect(messageOptionState.value.setSelectedAssistant).not.toHaveBeenCalled();
      expect(sessionPersistenceState.value.clearPersistedSession).not.toHaveBeenCalled();
    }
  });

  it("clears an ordinary legacy chat assistant through the real qualified controller before ancestry review", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.historyId = null;
    messageOptionState.value.serverChatId = "legacy";
    messageOptionState.value.selectedAssistant = {kind: "persona", id: "overlay", name: "Overlay", metadata: {selectionMode: "overlay"}} as any;
    messageOptionState.value.selectedCharacter = null;
    const actual = renderHook(() => useHistorySelection());
    await act(async () => {await actual.result.current.open({kind: "native", owner_key: "owner", conversation_id: "legacy", validate_lease: () => true} as any)});
    forkSettings.controller = actual.result.current;
    renderPlayground();
    const inspector = within(await screen.findByTestId("playground-cockpit-left-rail")).getByRole("region", { name: "Assistant" });
    fireEvent.click(within(inspector).getByRole("button", {name: "Clear assistant"}));
    await waitFor(() => expect(messageOptionState.value.setServerChatId).toHaveBeenCalledWith(null));
    expect(chatSettingsState.applyChatSettingsPatch).toHaveBeenCalledWith({historyId: null, serverChatId: "legacy", patch: {assistantOverlay: null}});
    expect(actual.result.current.status).toBe("legacy_review_required");
  });

  it("reveals the existing conversation shell for an explicit Find event in Focus", async () => {
    storageState.values.set("playgroundChatLayoutMode", "focus")
    const originalMessages = structuredClone(messageOptionState.value.messages)
    renderPlayground()
    expect(await screen.findByTestId("playground-cockpit-shell")).toHaveAttribute(
      "data-mode",
      "focus"
    )
    act(() => window.dispatchEvent(new Event("tldw:open-chat-sidebar")))
    await waitFor(() =>
      expect(screen.getByTestId("playground-cockpit-shell")).toHaveAttribute(
        "data-mode",
        "cockpit"
      )
    )
    expect(layoutShellOverrideState.overrides.at(-1)).toBeNull()
    expect(messageOptionState.value.messages).toEqual(originalMessages)
    expect(messageOptionState.value.setServerChatId).not.toHaveBeenCalled()
    expect(messageOptionState.value.setHistoryId).not.toHaveBeenCalled()
  })

  // CO-01: the phone Focus layout provides navigation in its top bar.
  it("gives phone Focus a top bar with the chat list, title, New chat and Exit focus (CO-01)", async () => {
    mediaState.mobile = true;
    storageState.values.set("playgroundChatLayoutMode", "focus");
    messageOptionState.value.temporaryChat = false;
    focusBarState.title = "Trip plans";
    renderPlayground();
    expect(await screen.findByTestId("playground-cockpit-shell")).toHaveAttribute("data-mode", "focus");
    const bar = screen.getByTestId("playground-focus-bar");
    expect(within(bar).getByRole("heading", { name: "Trip plans" })).toHaveClass("text-body");

    fireEvent.click(within(bar).getByRole("button", { name: "New saved chat" }));
    expect(focusBarState.startSavedChat).toHaveBeenCalledTimes(1);

    // CO-N1: Exit focus sits in the bar, not floating over the messages.
    const exitFocus = within(bar).getByRole("button", { name: "Exit focus" });
    expect(exitFocus).toHaveAttribute("data-testid", "playground-chat-layout-mode-trigger");
    expect(exitFocus).toHaveClass("text-caption", "min-h-11", "min-w-11");
    expect(screen.getAllByTestId("playground-chat-layout-mode-trigger")).toHaveLength(1);
    expect(exitFocus.className).not.toMatch(/\bfixed\b/);
    // Like the other layout triggers, it reports Focus as pressed; the
    // character-chat journey reads aria-pressed to decide whether to exit.
    expect(exitFocus).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(exitFocus);
    await waitFor(() =>
      expect(screen.getByTestId("playground-cockpit-shell")).toHaveAttribute("data-mode", "cockpit")
    );
  });

  // CO-01 review: ☰ opens the chat list over Focus without leaving it, so
  // picking a chat (or closing the list) keeps the phone in Focus.
  it("opens the chat list from the phone Focus bar without leaving Focus (CO-01)", async () => {
    mediaState.mobile = true;
    storageState.values.set("playgroundChatLayoutMode", "focus");
    messageOptionState.value.temporaryChat = false;
    const shellOpen = vi.fn();
    window.addEventListener("tldw:open-chat-sidebar", shellOpen);
    try {
      renderPlayground();
      const bar = await screen.findByTestId("playground-focus-bar");
      const menu = within(bar).getByRole("button", { name: "Open chat list" });
      expect(menu).toHaveAttribute("aria-expanded", "false");
      fireEvent.click(menu);

      const list = await screen.findByTestId("focus-chat-list-stub");
      expect(menu).toHaveAttribute("aria-expanded", "true");
      expect(shellOpen).not.toHaveBeenCalled();
      expect(screen.getByTestId("playground-cockpit-shell")).toHaveAttribute("data-mode", "focus");
      expect(storageState.values.get("playgroundChatLayoutMode")).toBe("focus");

      fireEvent.click(within(list).getByRole("button", { name: "Pick a chat" }));
      await waitFor(() => expect(menu).toHaveAttribute("aria-expanded", "false"));
      expect(screen.getByTestId("playground-cockpit-shell")).toHaveAttribute("data-mode", "focus");
      expect(storageState.values.get("playgroundChatLayoutMode")).toBe("focus");
      expect(layoutShellOverrideState.overrides.at(-1)).toEqual({ hideHeader: true, hideSidebar: true });
    } finally {
      window.removeEventListener("tldw:open-chat-sidebar", shellOpen);
    }
  });

  it.each([
    [false, "New Chat"],
    [true, "Temporary chat (on this device)"],
  ])("names an untitled chat in the phone Focus bar (temporary: %s) (CO-01)", async (temporary, name) => {
    mediaState.mobile = true;
    storageState.values.set("playgroundChatLayoutMode", "focus");
    messageOptionState.value.temporaryChat = temporary;
    renderPlayground();
    const bar = await screen.findByTestId("playground-focus-bar");
    expect(within(bar).getByRole("heading", { name })).toBeInTheDocument();
  });

  // CO-N1: where the floating pill stays (wider screens), the transcript
  // starts below it instead of under it.
  it("keeps the Exit focus pill on wide screens and pads the transcript below it (CO-N1)", async () => {
    storageState.values.set("playgroundChatLayoutMode", "focus");
    renderPlayground();
    expect(await screen.findByTestId("playground-cockpit-shell")).toHaveAttribute("data-mode", "focus");
    expect(screen.queryByTestId("playground-focus-bar")).toBeNull();
    expect(screen.getByTestId("playground-chat-layout-mode-trigger").className).toMatch(/\bfixed\b/);
    const scroller = screen.getByTestId("playground-chat").closest(".overflow-y-auto") as HTMLElement;
    expect(scroller.className).toMatch(/\bpt-14\b/);
    expect(scroller.className).toMatch(/\bscroll-pt-14\b/);

    fireEvent.click(screen.getByTestId("playground-chat-layout-mode-trigger"));
    await waitFor(() =>
      expect(screen.getByTestId("playground-cockpit-shell")).toHaveAttribute("data-mode", "cockpit")
    );
    const cockpitScroller = screen.getByTestId("playground-chat").closest(".overflow-y-auto") as HTMLElement;
    expect(cockpitScroller.className).not.toMatch(/\bpt-14\b/);
  });

  it("does not render cockpit control rails in focus mode", async () => {
    storageState.values.set("playgroundChatLayoutMode", "focus");

    renderPlayground();

    expect(
      await screen.findByTestId("playground-cockpit-shell"),
    ).toHaveAttribute("data-mode", "focus");
    expect(screen.queryByTestId("playground-context-rail")).toBeNull();
    expect(screen.queryByTestId("playground-runtime-inspector")).toBeNull();
    expect(
      screen.queryByRole("region", { name: "Next message composition" }),
    ).toBeNull();
    await waitFor(() => {
      expect(layoutShellOverrideState.overrides).toContainEqual({
        hideHeader: true,
        hideSidebar: true,
      });
    });
    expect(
      screen.getByTestId("playground-chat-layout-mode-trigger"),
    ).toHaveAccessibleName("Exit focus");
    expect(
      screen.queryByTestId("playground-shortcuts-help-trigger"),
    ).toBeNull();
    const exitFocus = screen.getByTestId("playground-chat-layout-mode-trigger");
    expect(exitFocus).toHaveTextContent("Exit focus");
    expect(screen.getByTestId("playground-chat")).toBeInTheDocument();
    expect(screen.getByTestId("playground-form")).toBeInTheDocument();

    fireEvent.click(exitFocus);

    await waitFor(() => {
      expect(storageState.values.get("playgroundChatLayoutMode")).toBe(
        "cockpit",
      );
      expect(
        layoutShellOverrideState.overrides[
          layoutShellOverrideState.overrides.length - 1
        ],
      ).toBeNull();
    });
  });

  it("wires ready-state runtime regenerate to the shared chat handler", async () => {
    messageOptionState.value.streaming = false;

    renderPlayground();

    const runtimeInspector = within(
      await screen.findByTestId("playground-cockpit-right-rail"),
    ).getByTestId("playground-runtime-inspector");
    expect(
      within(runtimeInspector).getByRole("button", {
        name: "Stop generation",
      }),
    ).toBeDisabled();
    expect(within(runtimeInspector).getByText("No turn is running.")).toBeInTheDocument();

    fireEvent.click(
      within(runtimeInspector).getByRole("button", {
        name: "Regenerate last response",
      }),
    );

    expect(messageOptionState.value.regenerateLastMessage).toHaveBeenCalledTimes(
      1,
    );
  });

  it("disables cockpit regenerate when a saved conversation's reply cannot be regenerated", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.temporaryChat = false;
    const selection = renderHook(() => useHistorySelection());
    await act(async () => {
      await selection.result.current.open({
        kind: "native",
        owner_key: "owner",
        conversation_id: "chat-1",
        validate_lease: () => true,
      } as any);
    });
    forkSettings.controller = selection.result.current;

    renderPlayground();

    const inspector = within(
      await screen.findByTestId("playground-cockpit-right-rail"),
    ).getByTestId("playground-runtime-inspector");
    expect(
      within(inspector).getByRole("button", { name: "Regenerate last response" }),
    ).toBeDisabled();
    // CM-01: only a saved reply the server cannot regenerate disables it, with a plain reason.
    expect(within(inspector).getByText(/can't be regenerated here.*New Branch/i)).toBeInTheDocument();
    expect(messageOptionState.value.regenerateLastMessage).not.toHaveBeenCalled();
  });

  it("requires connection before model setup even before a health event arrives", async () => {
    Object.assign(connectionState, { isConnected: false, phase: "unconfigured" });
    messageOptionState.value.selectedAssistant = { kind: "character", id: "character-1", name: "Mira Vale", metadata: { selectionMode: "tracked" } };
    messageOptionState.value.selectedModel = null;
    messageOptionState.value.serverChatId = null;
    messageOptionState.value.historyId = null;
    messageOptionState.value.streaming = false;
    const setup = vi.fn((event: Event) => event.preventDefault());
    const modelSettings = vi.fn();
    window.addEventListener("tldw:settings-navigation-request", setup);
    window.addEventListener("tldw:open-model-settings", modelSettings);
    try {
      renderPlayground();
      const panel = await screen.findByTestId("character-chat-readiness-panel");
      fireEvent.click(within(panel).getByRole("button", { name: "Open server settings" }));
      expect(setup).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ detail: { destination: "/settings/tldw" } }));
      expect(modelSettings).not.toHaveBeenCalled();
    } finally {
      window.removeEventListener("tldw:settings-navigation-request", setup);
      window.removeEventListener("tldw:open-model-settings", modelSettings);
    }
  });

  it("reflects degraded server readiness in the cockpit runtime rail", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.selectedCharacter = null;

    renderPlayground();

    await screen.findByTestId("playground-cockpit-shell");
    act(() => {
      window.dispatchEvent(
        new CustomEvent("tldw:server-readiness-state", {
          detail: { state: "degraded", degradedChecks: ["chacha_notes"] },
        }),
      );
    });

    const runtimeInspector = within(
      screen.getByTestId("playground-cockpit-right-rail"),
    ).getByTestId("playground-runtime-inspector");
    expect(
      await within(runtimeInspector).findByText("Degraded"),
    ).toBeInTheDocument();
    expect(
      within(runtimeInspector).getByText("Degraded: chacha_notes"),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("status", { name: "Chat status" }),
    ).not.toBeInTheDocument();
  });

  it("keeps streaming primary when degraded readiness is warning-only", async () => {
    messageOptionState.value.streaming = true;
    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.selectedCharacter = null;

    renderPlayground();

    await screen.findByTestId("playground-cockpit-shell");
    act(() => {
      window.dispatchEvent(
        new CustomEvent("tldw:server-readiness-state", {
          detail: { state: "degraded", degradedChecks: ["embeddings"] },
        }),
      );
    });

    const runtimeInspector = within(
      screen.getByTestId("playground-cockpit-right-rail"),
    ).getByTestId("playground-runtime-inspector");
    expect(within(runtimeInspector).getByText("Streaming")).toBeInTheDocument();

    expect(
      screen.queryByRole("status", { name: "Chat status" }),
    ).not.toBeInTheDocument();
  });

  it("surfaces blocked server readiness as chat-critical unavailable state", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.selectedCharacter = null;

    renderPlayground();

    await screen.findByTestId("playground-cockpit-shell");
    act(() => {
      window.dispatchEvent(
        new CustomEvent("tldw:server-readiness-state", {
          detail: { state: "blocked", degradedChecks: ["chat"] },
        }),
      );
    });

    const runtimeInspector = within(
      screen.getByTestId("playground-cockpit-right-rail"),
    ).getByTestId("playground-runtime-inspector");
    expect(within(runtimeInspector).getByText("Error")).toBeInTheDocument();
    expect(
      within(runtimeInspector).getByText(
        "Server is unavailable. Check the server connection before sending.",
      ),
    ).toBeInTheDocument();

    expect(
      screen.queryByRole("status", { name: "Chat status" }),
    ).not.toBeInTheDocument();
  });

  it("keeps provider setup blocking consistent across empty-state and cockpit rails", async () => {
    messageOptionState.value.messages = [];
    messageOptionState.value.historyId = null;
    messageOptionState.value.serverChatId = null;
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.selectedCharacter = null;
    messageOptionState.value.selectedModel = "tldw:gpt-4o";
    modelSettingsState.value.apiProvider = undefined;
    modelSettingsState.value.activeSettingsScope = "tldw:gpt-4o";
    tldwServerState.fetchChatModels.mockResolvedValue([
      {
        id: "gpt-4o",
        model: "tldw:gpt-4o",
        name: "GPT-4o",
        provider: "openai",
        type: "chat",
        is_configured: false,
        provider_is_configured: false,
      },
    ]);
    tldwClientState.getProvidersStatus.mockResolvedValue({
      providers: [
        {
          name: "openai",
          configured: false,
          requires_api_key: true,
        },
      ],
      any_configured: false,
    });

    renderPlayground();

    const leftRail = await screen.findByTestId("playground-cockpit-left-rail");
    expect(leftRail).toBeInTheDocument();
    expect(screen.getByTestId("playground-chat")).toBeInTheDocument();
    const rightRail = await screen.findByTestId(
      "playground-cockpit-right-rail",
    );

    const runtimeInspector = within(rightRail).getByTestId(
      "playground-runtime-inspector",
    );

    await waitFor(() => {
      expect(within(runtimeInspector).getByText("Error")).toBeInTheDocument();
    });
    expect(runtimeInspector).toHaveTextContent("Provider setup needed");
    expect(tldwServerState.fetchChatModels).toHaveBeenCalledWith({
      requireFresh: true,
    });
    expect(
      within(leftRail).getByRole("button", { name: "Expand Instructions" }),
    ).toHaveAttribute("aria-expanded", "false");
    expect(
      within(leftRail).getByRole("region", { name: "Assistant", hidden: true }).closest('[aria-hidden="true"]'),
    ).not.toBeNull();

    expect(
      screen.queryByRole("status", { name: "Chat status" }),
    ).not.toBeInTheDocument();
  });

  it("keeps the cockpit visibly degraded when readiness details are empty", async () => {
    messageOptionState.value.streaming = false;
    messageOptionState.value.selectedAssistant = null;
    messageOptionState.value.selectedCharacter = null;

    renderPlayground();

    await screen.findByTestId("playground-cockpit-shell");
    act(() => {
      window.dispatchEvent(
        new CustomEvent("tldw:server-readiness-state", {
          detail: { state: "degraded", degradedChecks: [] },
        }),
      );
    });

    const runtimeInspector = within(
      screen.getByTestId("playground-cockpit-right-rail"),
    ).getByTestId("playground-runtime-inspector");
    expect(
      await within(runtimeInspector).findByText("Degraded"),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("status", { name: "Chat status" }),
    ).not.toBeInTheDocument();
  });

  it("exposes actual mobile disclosure state while close preserves desktop preferences and the draft", () => {
    const onLeftRailVisibleChange = vi.fn();
    const onRightRailVisibleChange = vi.fn();
    render(
      <PlaygroundCockpitShell
        mode="cockpit"
        onLeftRailVisibleChange={onLeftRailVisibleChange}
        onRightRailVisibleChange={onRightRailVisibleChange}
        leftRail={<div>Context panel</div>}
        rightRail={<div>Runtime panel</div>}
      >
        <textarea aria-label="Mobile message" defaultValue="Retained message" />
      </PlaygroundCockpitShell>,
    );

    const mobileRails = screen.getByTestId("playground-cockpit-mobile-rails");
    const rails = within(mobileRails);
    const context = rails.getByRole("button", { name: "Context" });
    const runtime = rails.getByRole("button", { name: "Runtime" });
    const draft = screen.getByRole("textbox", { name: "Mobile message" });
    expect(rails.getAllByRole("button")).toHaveLength(3);
    expect(context).toHaveAttribute("aria-expanded", "true");
    expect(runtime).toHaveAttribute("aria-expanded", "false");
    for (const button of [context, runtime]) {
      const panel = document.getElementById(
        button.getAttribute("aria-controls") ?? "",
      );
      expect(panel).toHaveAttribute("aria-labelledby", button.id);
      expect(button).not.toHaveAttribute("aria-pressed");
    }
    expect(rails.getByRole("region", { name: "Context" })).toBeVisible();

    fireEvent.click(rails.getByRole("button", { name: "Close Context panel" }));
    expect(context).toHaveFocus();
    expect(mobileRails).toHaveAttribute("data-mobile-panel", "none");
    expect(context).toHaveAttribute("aria-expanded", "false");
    expect(runtime).toHaveAttribute("aria-expanded", "false");
    expect(rails.queryAllByRole("region")).toHaveLength(0);

    fireEvent.click(runtime);
    expect(rails.getByRole("region", { name: "Runtime" })).toBeVisible();
    expect(runtime).toHaveAttribute("aria-expanded", "true");
    fireEvent.click(runtime);
    expect(mobileRails).toHaveAttribute("data-mobile-panel", "none");
    expect(runtime).toHaveAttribute("aria-expanded", "false");
    expect(onLeftRailVisibleChange).not.toHaveBeenCalled();
    expect(onRightRailVisibleChange).not.toHaveBeenCalled();
    expect(
      screen.getByRole("complementary", { name: "Chat cockpit context" }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("complementary", { name: "Chat cockpit runtime" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Mobile message" })).toBe(draft);
    expect(draft).toHaveValue("Retained message");
  });
  it("changes the saved message view while retaining the chat and composer", () => {
    renderPlayground();
    const form = screen.getByTestId("playground-form");
    const replaced = messageOptionState.value.setMessages.mock.calls.length;
    const select = screen.getByRole("combobox", { name: "Message view" });
    expect(select).toHaveValue("transcript");
    fireEvent.change(select, { target: { value: "research" } });
    expect(storageState.values.get("chatMessageView")).toBe("research");
    expect(select).toHaveValue("research");
    expect(screen.getByTestId("playground-form")).toBe(form);
    expect(messageOptionState.value.setMessages).toHaveBeenCalledTimes(replaced);
  });
  it("keeps conversation view actions together while theme belongs to the header menu", async () => {
    renderPlayground();
    const view = await screen.findByRole("group", {name: "Conversation view"});
    expect(within(view).getByRole("button", {name: "Enter focus chat"})).toBeInTheDocument();
    expect(within(view).getByRole("button", {name: "Show keyboard shortcuts"})).toBeInTheDocument();
    expect(screen.queryByTestId("chat-header-theme-toggle")).toBeNull();
  });


});
