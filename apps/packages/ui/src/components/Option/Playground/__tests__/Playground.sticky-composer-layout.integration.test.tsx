// @vitest-environment jsdom
import { setTestViewportWidth } from "@/test-utils/viewportWidth";
import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render as renderComponent, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { Playground } from "../Playground";
import { resolveEffectiveAssistantState } from "@/hooks/chat/effective-assistant-state";

const messageOptionState = vi.hoisted(() => ({
  value: {
    messages: [],
    history: [],
    historyId: "history-1",
    serverChatId: "chat-1",
    isLoading: false,
    setHistoryId: vi.fn(),
    setHistory: vi.fn(),
    setMessages: vi.fn(),
    setSelectedSystemPrompt: vi.fn(),
    setSelectedModel: vi.fn(),
    setServerChatId: vi.fn(),
    setContextFiles: vi.fn(),
    createChatBranch: vi.fn(),
    streaming: false,
    selectedCharacter: null,
    setSelectedCharacter: vi.fn(),
    compareMode: false,
    compareFeatureEnabled: false,
  },
}));

const sessionPersistenceState = vi.hoisted(() => ({
  value: {
    restoreSession: vi.fn(async () => false),
    sessionScopeReady: true,
    hasPersistedSession: false,
    persistedHistoryId: null as string | null,
    persistedServerChatId: null as string | null,
  },
}));

const smartScrollState = vi.hoisted(() => ({
  value: {
    containerRef: {
      current: null,
    } as React.MutableRefObject<HTMLDivElement | null>,
    isAutoScrollToBottom: true,
    autoScrollToBottom: vi.fn(),
  },
}));

const artifactsState = vi.hoisted(() => ({
  value: {
    isOpen: false,
    active: null,
    isPinned: false,
    history: [],
    unreadCount: 0,
    setOpen: vi.fn(),
    closeArtifact: vi.fn(),
    markRead: vi.fn(),
  },
}));

const storeOptionState = vi.hoisted(() => ({
  value: {
    compareParentByHistory: {} as Record<
      string,
      { parentHistoryId: string; clusterId?: string }
    >,
    setSelectedQuickPrompt: vi.fn(),
  },
}));

const storageState = vi.hoisted(() => ({
  value: {
    stickyChatInput: true,
    chatLayoutMode: "cockpit",
    cockpitContextRailVisible: true,
    cockpitRuntimeRailVisible: true,
  },
}));

type ChatSettingsSyncParams = {
  historyId: string | null;
  serverChatId: string | null;
};

type ChatSettingsPatchParams = ChatSettingsSyncParams & {
  patch: Record<string, unknown>;
};

const chatSettingsState = vi.hoisted(() => ({
  syncChatSettingsForServerChat: vi.fn(
    async (_params: ChatSettingsSyncParams): Promise<unknown> => null,
  ),
  applyChatSettingsPatch: vi.fn(
    async (_params: ChatSettingsPatchParams): Promise<unknown> => null,
  ),
}));

const researchClientMocks = vi.hoisted(() => ({
  initialize: vi.fn().mockResolvedValue(undefined),
  getResearchBundle: vi.fn().mockResolvedValue(null),
}));

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValue?: string) => defaultValue || key,
  }),
}));

vi.mock("@/components/Option/Playground/PlaygroundForm", () => ({
  PlaygroundForm: ({ forceWideMode = false }: { forceWideMode?: boolean }) => (
    <div
      data-testid="playground-form"
      data-force-wide-mode={String(forceWideMode)}
    >
      Mock composer
    </div>
  ),
}));

vi.mock("@/components/Option/Playground/PlaygroundChat", () => ({
  PlaygroundChat: () => <div data-testid="playground-chat" />,
}));

vi.mock("@/components/Sidepanel/Chat/ArtifactsPanel", () => ({
  ArtifactsPanel: () => null,
}));

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => ({
    ...messageOptionState.value,
    effectiveAssistantState: resolveEffectiveAssistantState({})
  })
}))

vi.mock("@/hooks/usePlaygroundSessionPersistence", () => ({
  usePlaygroundSessionPersistence: () => sessionPersistenceState.value,
}));

vi.mock("@/hooks/playground-session-restore", () => ({
  shouldRestorePersistedPlaygroundSession: () => false,
}));

vi.mock("@/services/app", () => ({
  webUIResumeLastChat: vi.fn(async () => false),
}));

vi.mock("@/db/dexie/helpers", () => ({
  formatToChatHistory: vi.fn(),
  formatToMessage: vi.fn(),
  getHistoryByServerChatId: vi.fn(async () => null),
  getPromptById: vi.fn(async () => null),
  getRecentChatFromWebUI: vi.fn(async () => null),
}));

// Per-chat tool state has its own tests; these mocked stores don't subscribe.
vi.mock("@/hooks/chat/useChatToolState", () => ({ useChatToolState: () => undefined }))
vi.mock("@/store/model", () => ({
  CHAT_LEVEL_SETTING_KEYS: [],
  useStoreChatModelSettings: () => ({ setSystemPrompt: vi.fn(), setChatLevelKeys: vi.fn() }),
}));

vi.mock("@/hooks/useSmartScroll", () => ({
  useSmartScroll: () => smartScrollState.value,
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

vi.mock("@/store/option", () => {
  const getState = () => ({
    ...messageOptionState.value,
    ...storeOptionState.value
  })
  const useOptions = (
    selector?: (state: ReturnType<typeof getState>) => unknown
  ) => (typeof selector === "function" ? selector(getState()) : getState())
  return { useStoreMessageOption: Object.assign(useOptions, { getState }) }
})

vi.mock("@/store/artifacts", () => ({
  useArtifactsStore: (
    selector: (state: typeof artifactsState.value) => unknown,
  ) => selector(artifactsState.value),
}));

vi.mock("@/hooks/useSetting", () => ({
  useSetting: (setting: string) => {
    if (setting === "chatMessageView") return ["transcript", vi.fn()]
    if (setting === "chatWindowOpacity") return [35];
    if (setting === "chatMessageOpacity") return [60];
    if (setting === "chatCharacterImageOpacity") return [100];
    return [""];
  },
}));

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, defaultValue: unknown) => {
    if (key === "stickyChatInput") {
      return [storageState.value.stickyChatInput];
    }
    if (key === "playgroundChatLayoutMode") {
      return [storageState.value.chatLayoutMode];
    }
    if (key === "playgroundChatContextRailVisible") {
      return [storageState.value.cockpitContextRailVisible];
    }
    if (key === "playgroundChatRuntimeRailVisible") {
      return [storageState.value.cockpitRuntimeRailVisible];
    }
    return [defaultValue];
  },
}));

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => false,
  useDesktop: () => true,
}));

vi.mock("@/services/chat-settings", async () => {
  const actual = await vi.importActual<
    typeof import("@/services/chat-settings")
  >("@/services/chat-settings");
  return {
    ...actual,
    syncChatSettingsForServerChat: (params: ChatSettingsSyncParams) =>
      chatSettingsState.syncChatSettingsForServerChat(params),
    applyChatSettingsPatch: (params: ChatSettingsPatchParams) =>
      chatSettingsState.applyChatSettingsPatch(params),
  };
});

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: researchClientMocks,
}));

vi.mock("@/hooks/useLoadLocalConversation", () => ({
  useLoadLocalConversation: () => vi.fn(async () => {}),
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

const findCenteredWidthContract = (
  root: HTMLElement,
): HTMLElement | undefined =>
  Array.from(root.querySelectorAll<HTMLElement>("div")).find(
    (node) =>
      typeof node.className === "string" &&
      node.className.includes("max-w-[64rem]"),
  );

let queryClient: QueryClient
beforeEach(() => { queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } }) })
afterEach(() => queryClient.clear())
const render = (ui: React.ReactElement) => renderComponent(ui, {
  wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
})

setTestViewportWidth(1536);

describe("Playground sticky composer layout integration", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    storageState.value.stickyChatInput = true;
    storageState.value.chatLayoutMode = "cockpit";
    storageState.value.cockpitContextRailVisible = true;
    storageState.value.cockpitRuntimeRailVisible = true;
    storeOptionState.value.setSelectedQuickPrompt = vi.fn();
  });

  it("renders a separate transcript region and persistent composer dock when sticky chat input is enabled", () => {
    render(<Playground />);

    const transcript = screen.getByTestId("playground-chat-transcript");
    const dock = screen.getByTestId("playground-chat-composer-dock");

    expect(screen.getByTestId("playground-chat-shell")).toBeInTheDocument();
    expect(transcript).toBeInTheDocument();
    expect(dock).toBeInTheDocument();
    expect(dock.className).toContain("sticky");
    expect(dock.className).toContain("bottom-0");
    expect(
      transcript.compareDocumentPosition(dock) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    // The composer keeps the centred width itself (it is not forced wide).
    expect(screen.getByTestId("playground-form")).toHaveAttribute(
      "data-force-wide-mode",
      "false",
    );
  });

  // CO-03 (#3113): a bordered "Composer" pill above the composer looked like
  // a control, did nothing and cost about 26px of transcript.
  it("does not label the composer dock with a decorative Composer pill", () => {
    render(<Playground />);

    const dock = screen.getByTestId("playground-chat-composer-dock");
    expect(within(dock).queryByText("Composer", { exact: true })).toBeNull();
  });

  it("removes centered chat width constraints when cockpit rails are collapsed", () => {
    storageState.value.cockpitContextRailVisible = false;
    storageState.value.cockpitRuntimeRailVisible = false;

    render(<Playground />);

    const transcript = screen.getByTestId("playground-chat-transcript");
    const dock = screen.getByTestId("playground-chat-composer-dock");

    expect(findCenteredWidthContract(transcript)).toBeUndefined();
    expect(findCenteredWidthContract(dock)).toBeUndefined();
    expect(screen.getByTestId("playground-form")).toHaveAttribute(
      "data-force-wide-mode",
      "true",
    );
  });

  it("keeps the legacy non-docked composer branch when sticky chat input is disabled", () => {
    storageState.value.stickyChatInput = false;

    render(<Playground />);

    expect(
      screen.queryByTestId("playground-chat-composer-dock"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("playground-form")).toBeInTheDocument();
  });
});

vi.mock("@/services/tldw-server", async original => ({
  ...await original<typeof import("@/services/tldw-server")>(),
  fetchChatModels: async () => []
}))
