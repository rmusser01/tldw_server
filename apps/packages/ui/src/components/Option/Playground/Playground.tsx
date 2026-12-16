import { useWorkspaceSearchInput } from "@/hooks/useWorkspaceSearchInput";
import { isComposerComposing } from "@/hooks/useComposerCombobox";
import { useConnectionState } from "@/hooks/useConnectionState";
import { requestSettingsNavigation } from "@/utils/settings-return";
import { ConnectionPhase } from "@/types/connection";
import { isSavedRoleplayConversation } from "@/hooks/chat/roleplay-resume-source"
import { useExplicitStopFocus } from "@/hooks/useExplicitStopFocus"
import { useChatHistoryFreshness } from "@/hooks/chat/useChatHistoryFreshness";
import { useChatSettingsRecord } from "@/hooks/chat/useChatSettingsRecord";
import { savedReplyActionAvailability, savedReplyRegenerateUnavailableReason } from "@/hooks/chat/saved-reply-actions";
import { resolveModelSelectorSelection } from "@/hooks/playground/modelSelectorUtils";
import { HistorySelectionProvider, useHistorySelectionContext, parseHistorySelectionHandoff } from "@/hooks/chat/useHistorySelection";
import { isViewingNonLatestHistoryTip } from "@/utils/history-selection";
import { captureChatDraftLoad, captureChatDraftSource } from "@/hooks/chat/chat-draft-transition";
import { HistorySelectionReview } from "@/components/Common/Playground/HistorySelectionReview";
import { formatSelectedHistory } from "@/db/dexie/helpers";
import { loadServicePromptSnapshot } from "@/services/service-prompts";
import React from "react";
import { useLayoutUiStore } from "@/store/layout-ui";
import { PlaygroundForm, type ApplyCharacterRoute } from "./PlaygroundForm";
import { PlaygroundChat } from "./PlaygroundChat";
import { MessageViewSelect } from "@/components/Common/Playground/MessageViewSelect";
import type { ChatTimelineNavigation } from "./VirtualChatTimeline";
import { PlaygroundFocusBar } from "./PlaygroundFocusBar";
import { ChatReplyAnnouncerProvider } from "@/components/Common/Playground/ChatReplyAnnouncer";
import {
  PlaygroundCockpitShell,
  type PlaygroundCockpitMode,
} from "./PlaygroundCockpitShell";
import {
  PlaygroundWorkbenchSlot,
  type PlaygroundWorkbenchTab,
  type PlaygroundWorkbenchWidth,
} from "./PlaygroundWorkbenchSlot";
import {
  ConnectedChangesPanel,
  ConnectedFleetPanel,
  ConnectedTerminalPanel,
  ConnectedWorkspaceBindingBar,
  useAgentWorkbenchRouteSync,
} from "./PlaygroundAgentWorkbenchPanels";
import { useAgentWorkbenchStore } from "@/store/agent-workbench";
import {
  PlaygroundConversationInspector,
  type InspectorContextCapacity,
} from "./PlaygroundConversationInspector";
import { PlaygroundInspectorContextAddons } from "./PlaygroundInspectorContextAddons";
import { CompactionPreviewModal } from "./CompactionPreviewModal";
import { PlaygroundReviewAnnotationsContainer } from "./PlaygroundReviewAnnotationsContainer";
import { ConnectedSyncConflictDrawer } from "./SyncConflictDrawer";
import type { ChatCompactionBoundary } from "@/types/chat-session-settings";
import {
  TranscriptSelectionPill,
  type TranscriptSelectionPayload,
} from "./TranscriptSelectionPill";
import { PlaygroundSelectionSideChat } from "./PlaygroundSelectionSideChat";
import { describeChatReplySaveError } from "@/utils/server-error-message";
import { useAntdNotification } from "@/hooks/useAntdNotification";
import { PlaygroundAssistantContext } from "./PlaygroundAssistantContext";
import {
  PlaygroundContextRail,
  type PlaygroundContextSource,
  type PlaygroundPromptSummary,
} from "./PlaygroundContextRail";
import {
  PlaygroundRuntimeInspector,
  runtimeSettingSource,
  type RuntimeSettingSummary,
  type RuntimeToolChoice,
} from "./PlaygroundRuntimeInspector";
import type { PlaygroundSendBlocker } from "./PlaygroundSendControl";
import {
  CharacterChatReadinessPanel,
  type MissingCharacterRecovery,
} from "./CharacterChatReadinessPanel";
import { CharacterChatSessionsPanel } from "./CharacterChatSessionsPanel";
import {
  buildCockpitAssistantSummary,
  buildCockpitMcpSummary,
  buildCockpitPromptSummary,
  buildCockpitProviderRouteSummary,
  buildCockpitSessionSummary,
} from "./playground-cockpit-summaries";
import {
  openActorSettings,
  openAssistantSelector,
  openMcpSettings,
  openModelSettings,
  openModelSelector,
  openInstructions,
  openSearchAndContext,
  setTemporaryChatFromCockpit,
  toggleWebSearchFromCockpit,
} from "./playground-cockpit-actions";
import {
  getCockpitMessageCount,
} from "./playground-cockpit-state";
import { buildPlaygroundCompositionPreviewSummary } from "./playground-composition-preview";
import { ChatErrorBoundary } from "@/components/Common/Playground/ChatErrorBoundary";
import { hasVisibleAssistantResponse } from "@/components/Common/Playground/message-visibility";
import { useOptionLayoutShellOverrides } from "@/components/Layouts/Layout";
import { useMessageOption } from "@/hooks/useMessageOption";
import { effectiveAssistantStateToSelection } from "@/hooks/chat/effective-assistant-state";
import { usePlaygroundSessionPersistence } from "@/hooks/usePlaygroundSessionPersistence";
import { shouldRestorePersistedPlaygroundSession } from "@/hooks/playground-session-restore";
import { webUIResumeLastChat } from "@/services/app";
import {
  formatToChatHistory,
  formatToMessage,
  getHistoryByServerChatId,
  getPromptById,
  getRecentChatFromWebUI,
} from "@/db/dexie/helpers";
import {
  CHAT_LEVEL_SETTING_KEYS,
  type ChatModelSettings,
  useStoreChatModelSettings,
} from "@/store/model";
import { hasCurrentServerChatSelection, usePlaygroundSessionStore } from "@/store/playground-session";
import { useServerChatRouteSync } from "@/hooks/chat/useServerChatRouteSync";
import { settleHistoryHandoff } from "@/hooks/chat/server-chat-route";
import { useServerChatSaveStatus } from "@/hooks/chat/useServerChatSaveStatus";
import { useConversationContextComposition } from "@/hooks/chat/useConversationContextComposition";
import { resolveChatPersistenceKind } from "@/utils/chat-persistence-status";
import { isFireFoxPrivateMode } from "@/utils/is-private-mode";
import { getDesignSystemState } from "@/design-system";
import { useSmartScroll } from "@/hooks/useSmartScroll";
import { ScrollToLatestButton } from "@/components/Common/ScrollToLatestButton";
import { useComposerDockHeight } from "@/hooks/useComposerDockHeight";
import {
  Keyboard,
  Maximize2,
  MessageSquareQuote,
  Minimize2,
  PanelRight,
  PanelRightOpen,
  Search,
  X,
} from "lucide-react";
import {
  CHAT_BACKGROUND_IMAGE_SETTING,
  CHAT_CHARACTER_IMAGE_OPACITY_SETTING,
  CHAT_MESSAGE_OPACITY_SETTING,
  CHAT_MESSAGE_VIEW_SETTING,
  CHAT_WINDOW_OPACITY_SETTING,
  resolveOpacityAlpha,
} from "@/services/settings/ui-settings";
import { usePlaygroundDropTarget } from "./hooks/usePlaygroundDropTarget";
import { useTranslation } from "react-i18next";
import { useStoreMessageOption, type Message } from "@/store/option";
import { useChatToolState } from "@/hooks/chat/useChatToolState";
import { useArtifactsStore } from "@/store/artifacts";
import { DEGRADED_STATE_LABEL, READY_STATE_LABEL } from "@/design-system";
import { useSetting } from "@/hooks/useSetting";
import { useStorage } from "@plasmohq/storage/hook";
import { DEFAULT_CHAT_SETTINGS } from "@/types/chat-settings";
import { useMcpToolsStore } from "@/store/mcp-tools";
import { useDesktop, useMobile } from "@/hooks/useMediaQuery";
import { useLoadLocalConversation, restoreReadableLocalComparison } from "@/hooks/useLoadLocalConversation";
import { tldwClient } from "@/services/tldw/TldwApiClient";
import {
  resolvePlaygroundShortcutAction,
} from "./playground-shortcuts";
import {
  EDIT_MESSAGE_EVENT,
  OPEN_HISTORY_EVENT,
  TIMELINE_ACTION_EVENT,
  type OpenHistoryDetail,
  type TimelineActionDetail,
} from "@/utils/timeline-actions";
import {
  syncChatSettingsForServerChat,
} from "@/services/chat-settings";
import { useChatModelCatalog } from "@/hooks/useChatModelCatalog";
import {
  buildResearchFollowUpPrompt,
  clearAttachedResearchContext,
  deriveAttachedResearchContext,
  fromPersistedDeepResearchAttachment,
  pinAttachedResearchContext,
  resetAttachedResearchContext,
  restorePinnedResearchContext,
  setAttachedResearchContextActive,
  toPersistedDeepResearchAttachment,
  unpinAttachedResearchContext,
  type AttachedResearchContext,
  type ResearchFollowUpTarget,
} from "./research-chat-context";
import {
  collectThreadSearchMatches,
  getWrappedMatchIndex,
  revealThreadSearchMark,
  threadSearchHighlightQuery,
} from "./playground-thread-search";
import { focusComposer } from "@/hooks/useComposerFocus";
import { formatShortcut, getPlatformModifier } from "@/hooks/useKeyboardShortcuts";
import {
  RESEARCH_RETURN_RUN_ID_PARAM,
  SETTINGS_HISTORY_ID_PARAM,
  SETTINGS_SERVER_CHAT_ID_PARAM,
} from "@/utils/settings-return";
import {
  decodeSidepanelChatWebUiHandoff,
  SIDEPANEL_CHAT_WEBUI_HANDOFF_PARAM,
} from "@/services/tldw/sidepanel-chat-webui-handoff";
import { hasSidepanelChatHandoffInHref } from "@/services/sidepanel-chat-handoff";
import { useChatSurfaceCoordinatorStore } from "@/store/chat-surface-coordinator";
import { useLocation, useNavigate } from "react-router-dom";
import {
  resolveComposerBottomOffsetPx,
  type ComposerDockLayoutMetrics,
} from "./mobile-composer-layout";
import { buildPersonaGardenRoute } from "@/utils/persona-garden-route";
import { scheduleFocusFirstVisibleElement } from "@/utils/focus-return";
import { smoothScrollBehavior } from "@/utils/reduced-motion";
import {
  CHARACTER_CHAT_MODE_INTENT_EVENT,
  CHAT_ROUTE_REPLACEMENT_EVENT,
  type ChatRouteReplacementDetail,
  getCharacterChatRouteIntent,
} from "@/utils/character-chat-mode-intent";
import {
  buildChatModelUsability,
  buildCharacterChatReadiness,
  buildCharacterChatSendReadiness,
  getCharacterChatReadinessCopy,
  getMatchingCharacterChatModelUsabilityCopy,
  type CharacterChatReadinessAction,
} from "@/utils/chat-model-availability";
import type { Character } from "@/types/character";
import { useKeepInterruptedHistoryTurns } from "@/hooks/chat/useKeepInterruptedHistoryTurns";
import { getAssistantSelectionMode } from "@/types/assistant-selection";
import { isEditableTarget } from "@/utils/editable-target"
import { useFocusReturn } from "./hooks/useFocusReturn";
import { useKeepFocusedComposerControlInView } from "./composer-dock-scroll";

const readSidepanelChatWebUiHandoffFromLocation = () => {
  if (typeof window === "undefined") return null;
  const params = new URLSearchParams(window.location.search);
  const hashParams = new URLSearchParams(
    window.location.hash.startsWith("#")
      ? window.location.hash.slice(1)
      : window.location.hash,
  );
  return decodeSidepanelChatWebUiHandoff(
    hashParams.get(SIDEPANEL_CHAT_WEBUI_HANDOFF_PARAM) ??
      params.get(SIDEPANEL_CHAT_WEBUI_HANDOFF_PARAM),
  );
};

const extractHashSearch = (hash: string | null | undefined): string => {
  const value = hash?.startsWith("#") ? hash.slice(1) : (hash ?? "");
  if (!value) return "";
  if (value.startsWith("?")) return value;
  const queryIndex = value.indexOf("?");
  return queryIndex >= 0 ? value.slice(queryIndex) : "";
};

const getCharacterChatRouteIntentFromLocation = (
  locationSearch: string,
  locationHash: string,
  retiredAmbientCharacterIntent: React.MutableRefObject<boolean>,
) => {
  const candidates = [locationSearch, extractHashSearch(locationHash)];
  const ambientCandidates =
    typeof window === "undefined" || retiredAmbientCharacterIntent.current
      ? []
      : [window.location.search, extractHashSearch(window.location.hash)];
  // Literal copies carry no authority for character or conversation IDs. Raw
  // fragments are checked only for copy presence, never as character commands.
  const copyCandidates = [
    ...candidates,
    ...ambientCandidates,
    locationHash.replace(/^#/, ""),
    typeof window === "undefined" || retiredAmbientCharacterIntent.current
      ? ""
      : window.location.hash.replace(/^#/, ""),
  ];
  if (
    copyCandidates.some((candidate) =>
      new URLSearchParams(candidate).has(SIDEPANEL_CHAT_WEBUI_HANDOFF_PARAM),
    )
  ) {
    retiredAmbientCharacterIntent.current = true;
    return null;
  }
  // HashRouter can clean its own copy query while an old outer search remains.
  // That ambient command stays retired; later explicit router links still work.
  if (!retiredAmbientCharacterIntent.current)
    candidates.push(...ambientCandidates);

  for (const candidate of candidates) {
    const intent = getCharacterChatRouteIntent(candidate);
    if (intent) return intent;
  }

  return null;
};

const updateCharacterChatRouteSearch = (
  search: string,
  characterId: string | null,
  chatId: string | null = null,
): string => {
  const normalizedSearch = search.startsWith("?") ? search.slice(1) : search;
  const params = new URLSearchParams(normalizedSearch);
  params.set("mode", "character");
  params.delete("chatId");
  params.delete("chat_id");
  params.delete("serverChatId");
  params.delete("server_chat_id");
  if (chatId) params.set("chatId", chatId);

  if (characterId) {
    params.set("characterId", characterId);
  } else {
    params.delete("characterId");
    params.delete("character_id");
  }

  const nextSearch = params.toString();
  return nextSearch ? `?${nextSearch}` : "";
};

const updateCharacterChatRouteHash = (
  hash: string,
  characterId: string | null,
  chatId: string | null = null,
): string => {
  const prefix = hash.startsWith("#") ? "#" : "";
  const value = prefix ? hash.slice(1) : hash;
  const queryIndex = value.indexOf("?");
  const hashPath = queryIndex >= 0 ? value.slice(0, queryIndex) : value;
  const hashSearch = queryIndex >= 0 ? value.slice(queryIndex) : "";
  return `${prefix}${hashPath}${updateCharacterChatRouteSearch(
    hashSearch,
    characterId,
    chatId,
  )}`;
};




const getAssistantMessageRouteLabel = (
  message: Message | null,
): string | null => {
  const routeCandidates = [message?.modelId, message?.modelName, message?.name];

  for (const candidate of routeCandidates) {
    const value = typeof candidate === "string" ? candidate.trim() : "";
    if (value.includes(":")) {
      return value;
    }
  }

  return null;
};

const toText = (value: unknown): string =>
  typeof value === "string" ? value : String(value);

const isPlaygroundContextSource = (
  item: PlaygroundContextSource | null,
): item is PlaygroundContextSource => Boolean(item);

const UNAVAILABLE_DESIGN_STATE_LABEL =
  getDesignSystemState("unavailable").label;

const LazyArtifactsPanel = React.lazy(() =>
  import("@/components/Sidepanel/Chat/ArtifactsPanel").then((module) => ({
    default: module.ArtifactsPanel,
  })),
);

const renderArtifactsPanel = () => (
  <React.Suspense
    fallback={
      <div className="flex h-full items-center justify-center text-sm text-text-muted">
        Loading artifacts...
      </div>
    }
  >
    <LazyArtifactsPanel />
  </React.Suspense>
);

const SERVER_READINESS_STATE_EVENT = "tldw:server-readiness-state";
const CHAT_WORKFLOW_MODE_STORAGE_KEY = "playgroundChatWorkflowMode";
type PlaygroundChatWorkflowMode = "standard" | "character";
type ServerReadinessState = "ready" | "degraded" | "blocked" | null;
const COCKPIT_ASSISTANT_SELECT_TRIGGER_SELECTOR =
  "[data-cockpit-assistant-select-trigger]";
const COCKPIT_PROMPT_SELECT_TRIGGER_SELECTOR =
  "[data-cockpit-prompt-select-trigger]";
const COCKPIT_MODEL_SETTINGS_TRIGGER_SELECTOR =
  "[data-cockpit-model-settings-trigger]";
const COCKPIT_MCP_SETTINGS_TRIGGER_SELECTOR =
  "[data-cockpit-mcp-settings-trigger]";

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value);

const getRecordString = (value: unknown, keys: string[]): string | null => {
  if (!isRecord(value)) return null;
  for (const key of keys) {
    const fieldValue = value[key];
    if (typeof fieldValue === "string" && fieldValue.trim().length > 0) {
      return fieldValue.trim();
    }
    if (
      (typeof fieldValue === "number" || typeof fieldValue === "bigint") &&
      String(fieldValue).trim().length > 0
    ) {
      return String(fieldValue);
    }
  }
  return null;
};

const normalizeChatWorkflowMode = (
  value: unknown,
): PlaygroundChatWorkflowMode =>
  value === "character" ? "character" : "standard";

export const Playground = () => {
  return (
    <HistorySelectionProvider
      storageKey="tldw-h1-playground-reference"
      onCapture={(capture) => {
        const display = formatSelectedHistory(capture);
        useStoreMessageOption.setState({ history: display.history, messages: display.messages });
      }}>
      <PlaygroundContent />
    </HistorySelectionProvider>
  );
};

const PlaygroundContent = () => {
  const historySelection = useHistorySelectionContext()!;
  useChatHistoryFreshness(historySelection);
  const researchDraftRevision = useStoreMessageOption(state => state.chatDraftRevision);
  const renderedResearchFence = React.useMemo(() => historySelection.fence(), [historySelection]);
  const followUpMountedRef = React.useRef(false);
  const followUpAttemptRef = React.useRef<object | null>(null);
  React.useLayoutEffect(() => {
    followUpMountedRef.current = true;
    return () => { followUpMountedRef.current = false; followUpAttemptRef.current = null; };
  }, []);
  const artifactsTriggerRef = React.useRef<HTMLButtonElement>(null);
  const pendingArtifactsPanelFocusRef = React.useRef(false);
  const threadSearchInputRef = React.useRef<HTMLInputElement>(null);
  const { ref: composerDockRef, height: composerDockHeight } =
    useComposerDockHeight()
  const composerDockScrollRef = React.useRef<HTMLDivElement>(null);
  useKeepFocusedComposerControlInView(composerDockScrollRef, composerDockHeight);

  const researchAttachmentIntentRef = React.useRef(0);
  const [attachedResearchContext, setAttachedResearchContext] =
    React.useState<AttachedResearchContext | null>(null);
  const [attachedResearchContextBaseline, setAttachedResearchContextBaseline] =
    React.useState<AttachedResearchContext | null>(null);
  const [attachedResearchContextPinned, setAttachedResearchContextPinned] =
    React.useState<AttachedResearchContext | null>(null);
  const [attachedResearchContextHistory, setAttachedResearchContextHistory] =
    React.useState<AttachedResearchContext[]>([]);
  const [pendingReturnedResearchRunId, setPendingReturnedResearchRunId] =
    React.useState<string | null>(null);
  const [dismissedReturnedResearchRunId, setDismissedReturnedResearchRunId] =
    React.useState<string | null>(null);
  const [serverDegradedChecks, setServerDegradedChecks] = React.useState<
    string[]
  >([]);
  const [serverReadinessState, setServerReadinessState] =
    React.useState<ServerReadinessState>(null);
  const [routeCharacterRecovery, setRouteCharacterRecovery] =
    React.useState<MissingCharacterRecovery | null>(null);
  const [pendingRouteCharacter, setPendingRouteCharacter] = React.useState<string | null>(null);
  const [routeCharacterRetryToken, setRouteCharacterRetryToken] =
    React.useState(0);
  const [applyCharacterRoute, setApplyCharacterRoute] = React.useState<ApplyCharacterRoute | null>(null);
  const onCharacterRouteApplyReady = React.useCallback((apply: ApplyCharacterRoute | null) => {
    setApplyCharacterRoute(() => apply);
  }, []);
  const { catalogConnectionReady } = useConnectionState((s) => ({
    catalogConnectionReady: s.isConnected && s.phase === ConnectionPhase.CONNECTED,
  }));
  const { data: readinessChatModels, isFetching: chatModelsFetching, isError: chatModelsError, refetch: refreshCharacterChatModels } = useChatModelCatalog(catalogConnectionReady);
  const [composerKeyboardInsetPx, setComposerKeyboardInsetPx] =
    React.useState(0)

  const [messageView, setMessageView] = useSetting(CHAT_MESSAGE_VIEW_SETTING);
  const [composerHasDraft, setComposerHasDraft] = React.useState(false);
  const { t } = useTranslation(["playground", "common"]);
  const navigate = useNavigate();
  const [chatBackgroundImage] = useSetting(CHAT_BACKGROUND_IMAGE_SETTING);
  const [chatWindowOpacity] = useSetting(CHAT_WINDOW_OPACITY_SETTING);
  const [chatMessageOpacity] = useSetting(CHAT_MESSAGE_OPACITY_SETTING);
  const [chatCharacterImageOpacity] = useSetting(
    CHAT_CHARACTER_IMAGE_OPACITY_SETTING,
  );
  const chatWindowOpacityAlpha = resolveOpacityAlpha(
    chatWindowOpacity,
    CHAT_WINDOW_OPACITY_SETTING.defaultValue,
  );
  const chatMessageOpacityAlpha = resolveOpacityAlpha(
    chatMessageOpacity,
    CHAT_MESSAGE_OPACITY_SETTING.defaultValue,
  );
  const chatCharacterImageOpacityAlpha = resolveOpacityAlpha(
    chatCharacterImageOpacity,
    CHAT_CHARACTER_IMAGE_OPACITY_SETTING.defaultValue,
  );
  const [stickyChatInput] = useStorage(
    "stickyChatInput",
    DEFAULT_CHAT_SETTINGS.stickyChatInput,
  );
  const isMobileViewport = useMobile();
  const isDesktopViewport = useDesktop();
  const [isCompactDesktopViewport, setIsCompactDesktopViewport] =
    React.useState(() =>
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(min-width: 1024px) and (max-width: 1439px)")
            .matches
        : false,
    );
  React.useEffect(() => {
    if (
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return;
    }
    const mq = window.matchMedia("(min-width: 1024px) and (max-width: 1439px)");
    setIsCompactDesktopViewport(mq.matches);
    const onChange = (event: MediaQueryListEvent) => {
      setIsCompactDesktopViewport(event.matches);
    };
    if (mq.addEventListener) {
      mq.addEventListener("change", onChange);
      return () => mq.removeEventListener("change", onChange);
    }
    mq.addListener(onChange);
    return () => mq.removeListener(onChange);
  }, []);
  const isWideDesktopViewport = isDesktopViewport && !isCompactDesktopViewport;
  const location = useLocation();
  // The address names the open saved chat: /chat?chat=<id> (XP-05).
  useServerChatRouteSync();
  const [retiredRouteLocation, setRetiredRouteLocation] = React.useState<string | null>(null);
  const retiredRouteLocationRef = React.useRef<string | null>(null);
  const routeLocationKey = [location.pathname, location.search, location.hash, location.key].join(
    '|'
  );
  const routeLocationKeyRef = React.useRef(routeLocationKey);
  routeLocationKeyRef.current = routeLocationKey;
  const retiredAmbientCharacterIntentRef = React.useRef(false);
  const rawRouteCharacterIntent = React.useMemo(
    () =>
      getCharacterChatRouteIntentFromLocation(
        location.search ?? '',
        location.hash ?? '',
        retiredAmbientCharacterIntentRef
      ),
    [location.hash, location.key, location.search]
  );
  const routeCharacterIntent =
    retiredRouteLocation === routeLocationKey ? null : rawRouteCharacterIntent;
  React.useEffect(() => {
    if (retiredRouteLocationRef.current !== routeLocationKey) {
      retiredRouteLocationRef.current = null;
      setRetiredRouteLocation(null);
    }
  }, [routeLocationKey]);
  const routeCharacterIntentSignature = React.useMemo(() => {
    if (!routeCharacterIntent) return null;
    return [routeCharacterIntent.chatId ?? '', routeCharacterIntent.characterId ?? ''].join('|');
  }, [routeCharacterIntent?.chatId, routeCharacterIntent?.characterId]);
  const routeCharacterIntentChatId = routeCharacterIntent?.chatId ?? null;
  const routeCharacterIntentId = routeCharacterIntent?.characterId ?? null;
  const routeRequestsCharacterMode = Boolean(routeCharacterIntent);
  const defaultChatLayoutMode: PlaygroundCockpitMode = "cockpit";
  const [chatWorkflowMode, setChatWorkflowMode] =
    useStorage<PlaygroundChatWorkflowMode>(
      CHAT_WORKFLOW_MODE_STORAGE_KEY,
      "standard",
    );

  const [characterModeIntentActive, setCharacterModeIntentActive] =
    React.useState(false);
  const [chatLayoutMode, setChatLayoutMode] = useStorage<PlaygroundCockpitMode>(
    "playgroundChatLayoutMode",
    defaultChatLayoutMode,
  );
  // Default the cockpit rails collapsed for users without a saved preference, so
  // the first-run view leads with the composer rather than dense context/runtime
  // panels. Restoring a rail persists the choice; returning users who already set
  // a preference are unaffected.
  const [cockpitContextRailVisible, setCockpitContextRailVisible] =
    useStorage<boolean>("playgroundChatContextRailVisible", false);
  const [cockpitRuntimeRailVisible, setCockpitRuntimeRailVisible] =
    useStorage<boolean>("playgroundChatRuntimeRailVisible", false);
  const [mobileCockpitPanel, setMobileCockpitPanel] = useStorage<
    "context" | "runtime" | null
  >("playgroundChatMobileCockpitPanel", null);
  const [workbenchTab, setWorkbenchTab] =
    useStorage<PlaygroundWorkbenchTab | null>("playgroundWorkbenchTab", null);
  const [workbenchWidth, setWorkbenchWidth] =
    useStorage<PlaygroundWorkbenchWidth>("playgroundWorkbenchWidth", "standard");
  const chatRegionId = React.useId();
  const inspectTriggerRef = React.useRef<HTMLButtonElement | null>(null);
  const sideChatTriggerRef = React.useRef<HTMLButtonElement | null>(null);
  const [sideChatSeed, setSideChatSeed] =
    React.useState<TranscriptSelectionPayload | null>(null);
  const [annotationSeed, setAnnotationSeed] =
    React.useState<TranscriptSelectionPayload | null>(null);
  const [annotationsDrawerOpen, setAnnotationsDrawerOpen] =
    React.useState(false);
  const hasActiveSideChat = Boolean(sideChatSeed);
  const notificationApi = useAntdNotification();
  const {
    messages,
    history,
    historyId,
    serverChatId,
    serverChatMetaLoaded,
    serverChatCharacterId,
    serverChatAssistantKind,
    serverChatTitle,
    serverChatLoadState,
    serverChatLoadRecovery,
    serverChatState,
    serverChatTopic,
    serverChatSource,
    isLoading,
    selectedModel,
    setHistoryId,
    setHistory,
    setMessages,
    selectedQuickPrompt,
    setSelectedQuickPrompt,
    selectedSystemPrompt,
    setSelectedSystemPrompt,
    setSelectedModel,
    setServerChatId,
    contextFiles,
    setContextFiles,
    createChatBranch,
    streaming,
    isProcessing,
    isSearchingInternet,
    selectedCharacter,
    assistantSelectionMeta,
    compareMode,
    compareFeatureEnabled,
    temporaryChat,
    webSearch,
    toolChoice,
    setToolChoice,
    selectedKnowledge,
    setSelectedKnowledge,
    ragMediaIds,
    setRagMediaIds,
    stopStreamingRequest,
    regenerateLastMessage,
    getRecoveryRetryContext,
    retryRecoveredHistoryTurn,
    getSavedQuestionReview,
    retrySavedQuestion,
    effectiveAssistantState,
    selectedAssistant,
    setSelectedAssistant,
    serverChatPersonaMemoryMode,
    setServerChatCharacterId,
    setServerChatAssistantKind,
    setServerChatAssistantId,
    setServerChatPersonaMemoryMode,
    setServerChatMetaLoaded,
  } = useMessageOption({
    // Do not reload the prior conversation while preparing a fresh card command.
    hydrateServerChat: !routeCharacterIntentId || Boolean(routeCharacterIntentChatId),
  });
  const stopStreamingFromUi = useExplicitStopFocus(stopStreamingRequest)
  // CS-04 (#3104): replies that ended early or finished off-screen stay in
  // the transcript; the review panel leaves out the ones shown or handled.
  const hideKeptHistoryTurn = useKeepInterruptedHistoryTurns({
    selection: historySelection,
    messages,
    setMessages,
  });
  // Reloading or closing the page ends a reply that is still being written.
  // What arrived is kept (marked Interrupted), but warn first. Leaving /chat
  // inside the app does not end the reply: it finishes and is kept.
  const replyInFlight = streaming || isProcessing;
  React.useEffect(() => {
    if (!replyInFlight || typeof window === "undefined") return;
    const warnBeforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", warnBeforeUnload);
    return () => window.removeEventListener("beforeunload", warnBeforeUnload);
  }, [replyInFlight]);
  const {
    systemPrompt,
    setSystemPrompt,
    temperature,
    topP,
    topK,
    numCtx,
    numPredict,
    reasoningEffort,
    seed,
    minP,
    repeatPenalty,
    repeatLastN,
    tfsZ,
    keepAlive,
    historyMessageLimit,
    jsonMode,
    thinking,
    extraBody,
    apiProvider,
    activeSettingsScope,
    setActiveSettingsScope,
    scopedSettingsByModelKey,
    globalSettings,
    chatLevelKeys,
    pendingChatPrompt,
    setChatLevelKeys,
  } = useStoreChatModelSettings();
  // The same mount can replay layout effects under Strict Mode.
  const initialChatPrompt = React.useRef(pendingChatPrompt);
  // Claim ownership before any shared prompt persistence effect can hydrate.
  React.useLayoutEffect(() => {
    // In /chat, Instructions and Style belong to the chat; the side panel keeps them per model.
    setChatLevelKeys(CHAT_LEVEL_SETTING_KEYS, initialChatPrompt.current);
    queueMicrotask(() => { initialChatPrompt.current = undefined; });
    return () => setChatLevelKeys([]);
  }, [setChatLevelKeys]);
  // The one owner of each chat's web search, model tools, instructions and style.
  const chatToolReadFailed = useChatToolState();
  const [selectedSystemPromptRecord, setSelectedSystemPromptRecord] =
    React.useState<{ id?: string; title?: string; name?: string } | null>(null);
  const [selectedSystemPromptStatus, setSelectedSystemPromptStatus] =
    React.useState<"idle" | "loading" | "loaded" | "unavailable">("idle");
  const mcpHealthState = useMcpToolsStore((state) => state.healthState);
  const mcpToolsLoading = useMcpToolsStore((state) => state.toolsLoading);
  const discoveredMcpToolCount = useMcpToolsStore(
    (state) => state.discoveredTools.length,
  );
  const chatMcpToolCount = useMcpToolsStore((state) => state.chatTools.length);
  const mcpToolCounts = useMcpToolsStore((state) => state.toolCounts);

  React.useEffect(() => {
    let cancelled = false;
    const promptId = String(selectedSystemPrompt || "").trim();
    if (!promptId) {
      setSelectedSystemPromptRecord(null);
      setSelectedSystemPromptStatus("idle");
      return;
    }

    setSelectedSystemPromptStatus("loading");
    void getPromptById(promptId)
      .then((prompt) => {
        if (cancelled) return;
        setSelectedSystemPromptRecord(
          prompt
            ? {
                id: String(prompt.id || promptId),
                title:
                  typeof prompt.title === "string" ? prompt.title : undefined,
                name: typeof prompt.name === "string" ? prompt.name : undefined,
              }
            : null,
        );
        setSelectedSystemPromptStatus(prompt ? "loaded" : "unavailable");
      })
      .catch((error) => {
        if (cancelled) return;
        console.warn("[Playground] Failed to resolve selected system prompt", {
          promptId,
          error,
        });
        setSelectedSystemPromptRecord(null);
        setSelectedSystemPromptStatus("unavailable");
      });

    return () => {
      cancelled = true;
    };
  }, [selectedSystemPrompt]);
  const composerBottomOffsetPx = stickyChatInput
    ? resolveComposerBottomOffsetPx({
        occupiedHeightPx: composerDockHeight,
        keyboardInsetPx: composerKeyboardInsetPx
      })
    : 0
  const handleComposerLayoutChange = React.useCallback(
    (metrics: ComposerDockLayoutMetrics) => {
      setComposerKeyboardInsetPx(metrics.keyboardInsetPx)
    },
    []
  )

  const handleComposerDraftPresenceChange = React.useCallback(
    (hasDraft: boolean) => {
      setComposerHasDraft(hasDraft);
    },
    [],
  );
  const {
    containerRef,
    isAutoScrollToBottom,
    autoScrollToBottom,
    pauseAutoScroll,
    hasUnseenMessages,
  } = useSmartScroll(messages, streaming, 120, {
    bottomOffsetPx: composerBottomOffsetPx,
  });

  const { dragging, droppedFiles, dropFeedback, dropHandlers, onDropComplete } = usePlaygroundDropTarget(t);
  const [threadSearchOpen, setThreadSearchOpen] = React.useState(false);
  const {
    rememberFocus: rememberThreadSearchOpener,
    restoreFocus: restoreThreadSearchOpener,
  } = useFocusReturn(focusComposer);
  const closeThreadSearch = React.useCallback(() => {
    setThreadSearchOpen(false);
    restoreThreadSearchOpener();
  }, [restoreThreadSearchOpener]);
  const [threadSearchQuery, setThreadSearchQuery] = React.useState("");
  const [debouncedSearchQuery, setDebouncedSearchQuery] = React.useState("");
  const [threadSearchActiveIndex, setThreadSearchActiveIndex] =
    React.useState(0);
  const threadSearchInput = useWorkspaceSearchInput(threadSearchQuery, (query) => {
    setThreadSearchQuery(query);
    setThreadSearchActiveIndex(0);
  });
  const [playgroundReady, setPlaygroundReady] = React.useState(false);
  const initializePlaygroundRef = React.useRef(false);
  const initializePlaygroundCallbackRef = React.useRef<
    (signal: AbortSignal) => Promise<void>
  >(async () => {});
  const settingsReturnAppliedRef = React.useRef(false);
  const routeCharacterIntentAppliedRef = React.useRef<string | null>(null);
  const routeCharacterIntentInFlightRef = React.useRef<string | null>(null);
  const routeCharacterIntentRequestRef = React.useRef(0);
  const routeCharacterIntentSignatureRef = React.useRef<string | null>(null);
  const translationRef = React.useRef(t);
  const previousThreadRef = React.useRef<string | null>(null);
  const initialConversationRef = React.useRef({
    sourceSelectionRevision: usePlaygroundSessionStore.getState().sourceSelectionRevision,
    historyId: historyId ?? null,
    serverChatId: serverChatId ?? null,
    messagesLength: messages.length,
    historyLength: history.length,
  });
  const stableHistoryId = historyId && historyId !== "temp" ? historyId : null;
  const {
    settings: ordinarySettings,
    updateSettings: updateOrdinarySettings,
    target: ordinarySettingsTarget,
  } = useChatSettingsRecord({ historyId: stableHistoryId, serverChatId });
  const [compactionModalOpen, setCompactionModalOpen] = React.useState(false);
  const [localCompactionBoundary, setLocalCompactionBoundary] =
    React.useState<ChatCompactionBoundary | null>(null);
  const activeCompactionBoundary =
    localCompactionBoundary ?? ordinarySettings?.compactionBoundary ?? null;
  React.useEffect(() => {
    setLocalCompactionBoundary(null);
  }, [stableHistoryId, serverChatId]);
  const { settingsMode: historySettingsMode, forkSettings: historyForkSettings } = historySelection;
  const showStarterDeck =
    messages.length === 0 &&
    history.length === 0 &&
    !stableHistoryId &&
    !serverChatId &&
    !composerHasDraft;
  React.useEffect(() => () => { routeCharacterIntentRequestRef.current++; }, []);
  const {
    restoreSession,
    clearPersistedSession,
    sessionScopeReady,
    hasPersistedSession,
    hasPersistedDraftHandle,
    hasPersistedFreshDraft,
    persistedHistoryId,
    persistedServerChatId,
  } = usePlaygroundSessionPersistence();
  const settingsReturnContext = React.useMemo(() => {
    if (typeof window === "undefined") {
      return {
        historyId: null as string | null,
        serverChatId: null as string | null,
        researchReturnRunId: null as string | null,
        sidepanelHandoff: null,
      };
    }
    const params = new URLSearchParams(window.location.search);
    const historyId = params.get(SETTINGS_HISTORY_ID_PARAM)?.trim() || null;
    const returnServerChatId =
      params.get(SETTINGS_SERVER_CHAT_ID_PARAM)?.trim() || null;
    const researchReturnRunId =
      params.get(RESEARCH_RETURN_RUN_ID_PARAM)?.trim() || null;
    // An extension copy (`?handoff=<id>`) opens in a new chat, not the last session (XP-09).
    const sidepanelHandoff = readSidepanelChatWebUiHandoffFromLocation() ??
      (hasSidepanelChatHandoffInHref(window.location.href) ? "extension-copy" : null);
    return {
      historyId,
      serverChatId: returnServerChatId,
      researchReturnRunId,
      sidepanelHandoff,
    };
  }, []);
  const returnHistoryIdFromSettings = settingsReturnContext.historyId;
  const returnServerChatIdFromSettings = settingsReturnContext.serverChatId;
  const returnResearchRunIdFromSettings =
    settingsReturnContext.researchReturnRunId;
  const sidepanelChatHandoff = settingsReturnContext.sidepanelHandoff;
  const shouldRestorePersistedSessionOnInit =
    shouldRestorePersistedPlaygroundSession({
      hasPersistedSession,
      hasPersistedDraftHandle,
      persistedHistoryId,
      persistedServerChatId,
      initialHistoryId: initialConversationRef.current.historyId,
      initialServerChatId: initialConversationRef.current.serverChatId,
      initialMessagesLength: initialConversationRef.current.messagesLength,
      initialHistoryLength: initialConversationRef.current.historyLength,
      currentHistoryId: historyId ?? null,
      currentServerChatId: serverChatId ?? null,
      currentMessagesLength: messages.length,
      currentHistoryLength: history.length,
    });
  const normalizedChatWorkflowMode =
    normalizeChatWorkflowMode(chatWorkflowMode);
  const selectedAssistantMode = React.useMemo(
    () => getAssistantSelectionMode(selectedAssistant),
    [selectedAssistant],
  );
  const hasTrackedCharacterSelection =
    selectedAssistant?.kind === "character" && selectedAssistantMode === "tracked";
  const activeCharacterSelection = React.useMemo<Character | null>(() => {
    const ownsSavedCharacter = (id: string | number) => Boolean(
      serverChatId && serverChatMetaLoaded && serverChatAssistantKind !== "persona" &&
      serverChatCharacterId != null && String(serverChatCharacterId) === String(id)
    );
    if (
      selectedAssistant?.kind === "character" &&
      (selectedAssistantMode === "tracked" || ownsSavedCharacter(selectedAssistant.id))
    ) {
      return {
        id: selectedAssistant.id,
        name: selectedAssistant.name,
        avatar_url: selectedAssistant.avatar_url ?? null,
        system_prompt: selectedAssistant.system_prompt ?? null,
        greeting: selectedAssistant.greeting ?? null,
        slug: selectedAssistant.slug ?? null,
        extensions: selectedAssistant.extensions ?? null,
      };
    }
    if (!selectedAssistant && selectedCharacter?.id != null && ownsSavedCharacter(selectedCharacter.id)) {
      return selectedCharacter;
    }
    return null;
  }, [selectedAssistant, selectedAssistantMode, selectedCharacter, serverChatId, serverChatMetaLoaded, serverChatAssistantKind, serverChatCharacterId]);
  // An owned saved conversation determines its workflow; the preference is for
  // new chats. Keep explicit new Character entries and unresolved loads intact.
  const hasResolvedSavedChatWorkflow = Boolean(
    sessionScopeReady && serverChatId && serverChatMetaLoaded &&
    (!routeRequestsCharacterMode || routeCharacterIntentChatId === serverChatId)
  );
  const characterWorkflowActive = hasResolvedSavedChatWorkflow
    ? serverChatAssistantKind === "character" ||
      (serverChatAssistantKind !== "persona" && serverChatCharacterId != null)
    : routeRequestsCharacterMode ||
      characterModeIntentActive ||
      normalizedChatWorkflowMode === "character" ||
      hasTrackedCharacterSelection;
  const activeCharacterModeLabel = activeCharacterSelection?.name ?? null;
  const selectedTrackedCharacterId = React.useMemo(() => {
    return activeCharacterSelection?.id != null
      ? String(activeCharacterSelection.id)
      : null;
  }, [activeCharacterSelection?.id]);
  const setRouteContext = useChatSurfaceCoordinatorStore(
    (state) => state.setRouteContext,
  );
  const normalizedChatLayoutMode: PlaygroundCockpitMode =
    chatLayoutMode === "focus" || chatLayoutMode === "cockpit"
      ? chatLayoutMode
      : defaultChatLayoutMode;
  const focusModeActive = normalizedChatLayoutMode === "focus";
  useOptionLayoutShellOverrides(
    focusModeActive
      ? {
          hideHeader: true,
          hideSidebar: true,
        }
      : null,
  );
  const normalizedCockpitContextRailVisible =
    cockpitContextRailVisible !== false;
  const normalizedCockpitRuntimeRailVisible =
    cockpitRuntimeRailVisible !== false;
  const mobileCockpitComposerConstrained =
    isMobileViewport && !focusModeActive;
  const cockpitRailCollapsedWideContent =
    !focusModeActive &&
    (!normalizedCockpitContextRailVisible ||
      !normalizedCockpitRuntimeRailVisible);
  const chatContentWidthClassName = cockpitRailCollapsedWideContent
    ? "max-w-none"
    : "max-w-[64rem]";
  const handleChatLayoutModeChange = React.useCallback(
    (mode: PlaygroundCockpitMode) => {
      void setChatLayoutMode(mode);
    },
    [setChatLayoutMode],
  );
  React.useEffect(() => {
    if (!focusModeActive) return
    const revealConversations = () => handleChatLayoutModeChange("cockpit")
    window.addEventListener("tldw:open-chat-sidebar", revealConversations)
    return () =>
      window.removeEventListener("tldw:open-chat-sidebar", revealConversations)
  }, [focusModeActive, handleChatLayoutModeChange])
  const nextChatLayoutMode: PlaygroundCockpitMode =
    focusModeActive ? "cockpit" : "focus";
  const chatLayoutToggleLabel =
    focusModeActive
      ? toText(t("playground:cockpit.showPanels", "Show chat panels"))
      : toText(t("playground:cockpit.enterFocus", "Enter focus chat"));
  const chatLayoutToggleText =
    focusModeActive
      ? toText(t("playground:cockpit.cockpit", "Panels"))
      : toText(t("playground:cockpit.focus", "Focus"));
  const exitFocusLabel = toText(
    t("playground:cockpit.exitFocus", "Exit focus"),
  );
  // Phones get Exit focus in the focus bar (CO-01). Wider screens keep the
  // floating pill, and the transcript starts below it (CO-N1).
  const exitFocusPillVisible = focusModeActive && !isMobileViewport;

  React.useEffect(() => {
    setRouteContext({ routeId: "chat", surface: "webui" });
  }, [setRouteContext]);

  React.useEffect(() => {
    translationRef.current = t;
  }, [t]);

  React.useEffect(() => {
    if (typeof window === "undefined") return;
    const handleCharacterModeIntent = () => {
      setCharacterModeIntentActive(true);
      void setChatWorkflowMode("character");
    };
    const handleStarterSelected = (event: Event) => {
      const detail = (event as CustomEvent<{ mode?: unknown }>).detail;
      const mode = String(detail?.mode || "")
        .trim()
        .toLowerCase();
      if (mode === "character") {
        setCharacterModeIntentActive(true);
        void setChatWorkflowMode("character");
        return;
      }
      if (mode) {
        setCharacterModeIntentActive(false);
        void setChatWorkflowMode("standard");
      }
    };
    window.addEventListener(
      CHARACTER_CHAT_MODE_INTENT_EVENT,
      handleCharacterModeIntent as EventListener,
    );
    window.addEventListener(
      "tldw:playground-starter-selected",
      handleStarterSelected as EventListener,
    );
    return () => {
      window.removeEventListener(
        CHARACTER_CHAT_MODE_INTENT_EVENT,
        handleCharacterModeIntent as EventListener,
      );
      window.removeEventListener(
        "tldw:playground-starter-selected",
        handleStarterSelected as EventListener,
      );
    };
  }, [setChatWorkflowMode]);

  React.useEffect(() => {
    const handleReplacement = (event: Event) => {
      const detail = (event as CustomEvent<ChatRouteReplacementDetail>).detail;
      const current = useStoreMessageOption.getState();
      const session = usePlaygroundSessionStore.getState();
      if (!detail || detail.href !== window.location.href ||
        detail.serverChatId !== current.serverChatId ||
        detail.historyId !== current.historyId ||
        detail.restoreRevision !== session.restoreRevision) return;
      if (detail.characterId === undefined) {
        // New chat and Clear (useClearChat, from the header, sidebar "+",
        // Ctrl+Shift+U or the composer) start a clean conversation: release the
        // previous one's history selection and persisted session (CS-01, #3106).
        clearPersistedSession();
        setCharacterModeIntentActive(false);
        void setChatWorkflowMode("standard");
      }
      if (!rawRouteCharacterIntent ||
        (rawRouteCharacterIntent.chatId && rawRouteCharacterIntent.chatId !== detail.serverChatId &&
          retiredRouteLocationRef.current !== routeLocationKey)) return;
      retiredRouteLocationRef.current = routeLocationKey;
      setRetiredRouteLocation(routeLocationKey);
      routeCharacterIntentRequestRef.current += 1;
      routeCharacterIntentInFlightRef.current = null;
      routeCharacterIntentAppliedRef.current = null;
      setRouteCharacterRecovery(null);
      session.cancelPendingRestore();
      if (detail.onRestoreCancelled && !detail.onRestoreCancelled(
        usePlaygroundSessionStore.getState().restoreRevision,
      )) return;
      if (detail.characterId === undefined) return;
      const replaceSearch = (search: string) => {
        const next = updateCharacterChatRouteSearch(
          search,
          detail.nextChatId ? detail.characterId ?? null : null,
          detail.nextChatId ?? null,
        );
        if (detail.characterId != null) return next;
        const params = new URLSearchParams(next);
        params.delete("mode");
        return params.size ? "?" + params.toString() : "";
      };
      const searchIntent = getCharacterChatRouteIntent(location.search ?? "");
      const hash = location.hash ?? "";
      const queryIndex = hash.indexOf("?");
      navigate({
        pathname: location.pathname,
        search: searchIntent ? replaceSearch(location.search ?? "") : location.search,
        hash: searchIntent ? hash : hash.slice(0, queryIndex < 0 ? hash.length : queryIndex) + replaceSearch(extractHashSearch(hash)),
      }, { replace: true });
    };
    window.addEventListener(CHAT_ROUTE_REPLACEMENT_EVENT, handleReplacement);
    return () => window.removeEventListener(CHAT_ROUTE_REPLACEMENT_EVENT, handleReplacement);
  }, [clearPersistedSession, location.hash, location.pathname, location.search, navigate, rawRouteCharacterIntent, routeLocationKey, setChatWorkflowMode]);

  React.useEffect(() => {
    if (!routeRequestsCharacterMode) return;
    setCharacterModeIntentActive(true);
    void setChatWorkflowMode("character");
  }, [routeRequestsCharacterMode, setChatWorkflowMode]);

  React.useEffect(() => {
    if (routeCharacterIntentSignatureRef.current === routeCharacterIntentSignature) {
      return;
    }
    routeCharacterIntentSignatureRef.current = routeCharacterIntentSignature;
    routeCharacterIntentAppliedRef.current = null;
    routeCharacterIntentInFlightRef.current = null;
    routeCharacterIntentRequestRef.current += 1;
    setRouteCharacterRecovery(null);
    setPendingRouteCharacter(null);
  }, [routeCharacterIntentSignature]);

  React.useEffect(() => {
    if (retiredRouteLocationRef.current === routeLocationKey) return;
    if (!routeCharacterIntentChatId) return;
    if (serverChatId === routeCharacterIntentChatId && hasCurrentServerChatSelection(routeCharacterIntentChatId)) return;
    usePlaygroundSessionStore.getState().cancelPendingRestore();
    const acceptDraft = captureChatDraftLoad("switch", () => retiredRouteLocationRef.current !== routeLocationKey);
    usePlaygroundSessionStore.getState().requestServerChatSelection(routeCharacterIntentChatId, acceptDraft);
    setServerChatId(routeCharacterIntentChatId);
    routeCharacterIntentAppliedRef.current = null;
    routeCharacterIntentInFlightRef.current = null;
    setRouteCharacterRecovery(null);
  }, [routeLocationKey, routeCharacterIntentChatId, serverChatId, setServerChatId]);

  React.useEffect(() => {
    routeCharacterIntentAppliedRef.current = null;
    routeCharacterIntentInFlightRef.current = null;
    routeCharacterIntentRequestRef.current += 1;
    setPendingRouteCharacter(null);
  }, [assistantSelectionMeta?.assistantKey]);

  React.useEffect(() => {
    if (retiredRouteLocationRef.current === routeLocationKey || !applyCharacterRoute) return;
    if (
      assistantSelectionMeta?.isLoading ||
      !catalogConnectionReady ||
      chatModelsFetching ||
      !routeCharacterIntentId ||
      routeCharacterIntentChatId
    )
      return;
    if (
      routeCharacterIntentAppliedRef.current === routeCharacterIntentId ||
      routeCharacterIntentInFlightRef.current === routeCharacterIntentId ||
      routeCharacterRecovery
    )
      return;
    const requestId = ++routeCharacterIntentRequestRef.current;
    routeCharacterIntentInFlightRef.current = routeCharacterIntentId;
    setPendingRouteCharacter(routeCharacterIntentId);
    const ownerIsCurrent = assistantSelectionMeta?.isCurrent ?? (() => true);
    const sourceHref = window.location.href;
    const isCurrent = () =>
      ownerIsCurrent() &&
      routeCharacterIntentRequestRef.current === requestId &&
      window.location.href === sourceHref &&
      routeLocationKeyRef.current === routeLocationKey &&
      retiredRouteLocationRef.current !== routeLocationKey;
    const consumeIntent = () => {
      const search = location.search || window.location.search;
      const hash = location.hash || window.location.hash;
      const hasSearchIntent = Boolean(getCharacterChatRouteIntent(search));
      const consumeSearch = (query: string) => updateCharacterChatRouteSearch(query, null);
      const hashQuery = hash.indexOf('?');
      navigate(
        {
          pathname: location.pathname,
          search: hasSearchIntent ? consumeSearch(search) : search,
          hash: hasSearchIntent
            ? hash
            : hash.slice(0, hashQuery < 0 ? hash.length : hashQuery) +
              consumeSearch(extractHashSearch(hash)),
        },
        { replace: true }
      );
    };
    void applyCharacterRoute(routeCharacterIntentId, isCurrent)
      .then((outcome) => {
        if (!isCurrent()) return;
        if (outcome === 'applied') {
          routeCharacterIntentAppliedRef.current = routeCharacterIntentId;
          setRouteCharacterRecovery(null);
          // A fresh URL is a command; consume it so reload restores the accepted draft.
          consumeIntent();
        } else
          setRouteCharacterRecovery({
            id: routeCharacterIntentId,
            reason: outcome === 'failed' || outcome === 'retired' ? 'setup-failed' : outcome,
          });
      })
      .catch(() => {
        if (isCurrent())
          setRouteCharacterRecovery({ id: routeCharacterIntentId, reason: 'load-error' });
      })
      .finally(() => {
        if (routeCharacterIntentRequestRef.current === requestId) {
          routeCharacterIntentInFlightRef.current = null;
          setPendingRouteCharacter(null);
        }
      });
  }, [
    applyCharacterRoute,
    assistantSelectionMeta?.isCurrent,
    assistantSelectionMeta?.isLoading,
    catalogConnectionReady,
    chatModelsFetching,
    location.hash,
    location.pathname,
    location.search,
    navigate,
    routeCharacterIntentChatId,
    routeCharacterIntentId,
    routeCharacterIntentSignature,
    routeCharacterRecovery,
    routeCharacterRetryToken,
    routeLocationKey,
  ]);

  React.useEffect(() => {
    if (!routeCharacterIntentId) {
      routeCharacterIntentAppliedRef.current = null;
      routeCharacterIntentInFlightRef.current = null;
      setRouteCharacterRecovery(null);
    }
  }, [routeCharacterIntentId]);


  React.useEffect(() => {
    if (retiredRouteLocationRef.current === routeLocationKey) return;
    if (!routeRequestsCharacterMode) return;
    if (routeCharacterIntentInFlightRef.current) return;

    const nextCharacterId = selectedTrackedCharacterId;
    // A creation URL is a command. Once its owned saved target is confirmed,
    // replace it with that target so reloading cannot execute the command again.
    const savedRouteChatId =
      sessionScopeReady && serverChatMetaLoaded && serverChatId &&
      persistedServerChatId === serverChatId &&
      String(serverChatCharacterId ?? "") === nextCharacterId
        ? String(serverChatId)
        : null;
    // A consumed unsaved entry stays consumed; only a qualified saved target can add an ID again.
    if (!routeCharacterIntentId && !routeCharacterIntentChatId && !savedRouteChatId) return;
    const routeCharacterApplied =
      routeCharacterIntentId != null &&
      routeCharacterIntentAppliedRef.current === routeCharacterIntentId;

    if (routeCharacterIntentId != null && !routeCharacterApplied) return;
    if (!nextCharacterId && !routeCharacterIntentId && !routeCharacterIntentChatId) {
      return;
    }
    if (!nextCharacterId && !routeCharacterApplied) return;
    if (
      nextCharacterId &&
      !routeCharacterIntentChatId &&
      routeCharacterIntentId === nextCharacterId &&
      !savedRouteChatId
    ) {
      return;
    }
    if (!nextCharacterId && !routeCharacterIntentId) return;

    const currentSearch =
      location.search ||
      (typeof window !== "undefined" ? window.location.search : "");
    const currentHash =
      location.hash ||
      (typeof window !== "undefined" ? window.location.hash : "");
    const searchIntent = getCharacterChatRouteIntent(currentSearch);
    const hashSearch = extractHashSearch(currentHash);
    const hashIntent = getCharacterChatRouteIntent(hashSearch);
    const pathname =
      location.pathname ||
      (typeof window !== "undefined" ? window.location.pathname : "/chat") ||
      "/chat";
    const nextRoute = searchIntent
      ? {
          pathname,
          search: updateCharacterChatRouteSearch(
            currentSearch,
            nextCharacterId,
            savedRouteChatId,
          ),
          hash: currentHash,
        }
      : hashIntent
        ? {
            pathname,
            search: currentSearch,
            hash: updateCharacterChatRouteHash(
              currentHash, nextCharacterId, savedRouteChatId,
            ),
          }
        : null;

    if (!nextRoute) return;

    if (nextCharacterId) {
      routeCharacterIntentAppliedRef.current = nextCharacterId;
      routeCharacterIntentInFlightRef.current = null;
    }
    navigate(nextRoute, { replace: true });
  }, [
    location.hash,
    location.pathname,
    location.search,
    navigate,
    routeLocationKey,
    routeCharacterIntentChatId,
    routeCharacterIntentId,
    routeRequestsCharacterMode,
    selectedTrackedCharacterId,
    sessionScopeReady,
    persistedServerChatId,
    serverChatId,
    serverChatMetaLoaded,
    serverChatCharacterId,
  ]);

  React.useEffect(() => {
    const handleReadinessState = (event: Event) => {
      const detail = (
        event as CustomEvent<{
          state?: string;
          degradedChecks?: unknown;
        }>
      ).detail;
      const nextState =
        detail?.state === "ready" ||
        detail?.state === "degraded" ||
        detail?.state === "blocked"
          ? detail.state
          : null;
      setServerReadinessState(nextState);
      if (nextState !== "degraded") {
        setServerDegradedChecks([]);
        return;
      }
      const checks = Array.isArray(detail.degradedChecks)
        ? detail.degradedChecks
            .map((check) => (typeof check === "string" ? check.trim() : ""))
            .filter((check) => check.length > 0)
        : [];
      setServerDegradedChecks(checks);
    };

    window.addEventListener(SERVER_READINESS_STATE_EVENT, handleReadinessState);
    return () => {
      window.removeEventListener(
        SERVER_READINESS_STATE_EVENT,
        handleReadinessState,
      );
    };
  }, []);

  // Debounce search query to avoid running collectThreadSearchMatches on every keystroke
  React.useEffect(() => {
    const timer = setTimeout(
      () => setDebouncedSearchQuery(threadSearchQuery),
      200,
    );
    return () => clearTimeout(timer);
  }, [threadSearchQuery]);

  React.useEffect(() => {
    return () => {
      pendingTimelineActionRef.current = null;
    };
  }, []);

  React.useEffect(() => {
    const currentThreadKey = `${serverChatId ?? ""}::${historyId ?? ""}`;
    if (
      previousThreadRef.current !== null &&
      previousThreadRef.current !== currentThreadKey
    ) {
      setAttachedResearchContext(null);
      setAttachedResearchContextBaseline(null);
      setAttachedResearchContextPinned(null);
      setAttachedResearchContextHistory([]);
      setSideChatSeed(null);
    }
    previousThreadRef.current = currentThreadKey;
  }, [historyId, serverChatId]);

  const persistAttachedResearchContext = React.useCallback(
    async (
      context: AttachedResearchContext | null,
      pinned: AttachedResearchContext | null,
      history: AttachedResearchContext[],
    ) => {
      const settingsMode = historySelection.settingsMode(serverChatId);
      if (!serverChatId || settingsMode === "pending" || (!stableHistoryId && settingsMode !== "fork")) return;
      try {
        const patch = {deepResearchAttachment: context ? toPersistedDeepResearchAttachment(context) : null,
          deepResearchPinnedAttachment: pinned ? toPersistedDeepResearchAttachment(pinned) : null,
          deepResearchAttachmentHistory: history.map(entry => toPersistedDeepResearchAttachment(entry, entry.attached_at))};
        if (settingsMode === "fork") {await historySelection.updateForkSettings(patch); return;}
        await updateOrdinarySettings(patch);
      } catch {
        // Attachment persistence is best-effort and should never block chat use.
      }
    },
    [serverChatId, stableHistoryId, historySelection, updateOrdinarySettings],
  );

  React.useEffect(() => {
    if (!playgroundReady || !serverChatId || historySettingsMode(serverChatId) === "pending") {
      return;
    }
    let cancelled = false;
    const threadKey = `${serverChatId}::${stableHistoryId ?? ""}`;
    const attachmentRevision = researchAttachmentIntentRef.current;
    const source = captureChatDraftSource(() => !cancelled &&
      researchAttachmentIntentRef.current === attachmentRevision && renderedResearchFence());

    const restorePersistedAttachment = async () => {
      try {
        const settings = historySettingsMode(serverChatId) === "fork"
          ? historyForkSettings
          : await syncChatSettingsForServerChat({ ...ordinarySettingsTarget, validate_lease: source.isCurrent });
        if (!source.isCurrent() || cancelled || previousThreadRef.current !== threadKey) {
          return;
        }
        const restoredAttachment = settings?.deepResearchAttachment
          ? fromPersistedDeepResearchAttachment(settings.deepResearchAttachment)
          : null;
        const restoredPinnedAttachment = settings?.deepResearchPinnedAttachment
          ? fromPersistedDeepResearchAttachment(
              settings.deepResearchPinnedAttachment,
            )
          : null;
        const restoredHistory = Array.isArray(
          settings?.deepResearchAttachmentHistory,
        )
          ? settings.deepResearchAttachmentHistory.map(
              fromPersistedDeepResearchAttachment,
            )
          : [];
        const hasExplicitAttachmentField =
          settings != null &&
          Object.prototype.hasOwnProperty.call(settings, "deepResearchAttachment");
        const restoredActive = hasExplicitAttachmentField
          ? restoredAttachment
          : restoredPinnedAttachment;
        setAttachedResearchContext((current) => current ?? restoredActive);
        setAttachedResearchContextBaseline(
          (current) => current ?? restoredActive,
        );
        setAttachedResearchContextPinned(
          (current) => current ?? restoredPinnedAttachment,
        );
        setAttachedResearchContextHistory((current) =>
          current.length > 0 ? current : restoredHistory,
        );
      } catch {
        // Silent, non-blocking auxiliary restore.
      }
    };

    void restorePersistedAttachment();

    return () => {
      cancelled = true;
    };
  }, [playgroundReady, serverChatId, stableHistoryId, historySelection.status, historySelection.forkCandidate, historyForkSettings, historySettingsMode, renderedResearchFence, ordinarySettingsTarget]);

  const handleAttachResearchContext = React.useCallback(
    (context: AttachedResearchContext) => {
      researchAttachmentIntentRef.current++;
      const nextState = setAttachedResearchContextActive({
        active: attachedResearchContext,
        baseline: attachedResearchContextBaseline,
        pinned: attachedResearchContextPinned,
        history: attachedResearchContextHistory,
        nextActive: context,
      });
      setAttachedResearchContext(nextState.active);
      setAttachedResearchContextBaseline(nextState.baseline);
      setAttachedResearchContextPinned(nextState.pinned);
      setAttachedResearchContextHistory(nextState.history);
      void persistAttachedResearchContext(
        nextState.active,
        nextState.pinned,
        nextState.history,
      );
    },
    [
      attachedResearchContext,
      attachedResearchContextBaseline,
      attachedResearchContextPinned,
      attachedResearchContextHistory,
      persistAttachedResearchContext,
    ],
  );

  const handlePrepareResearchFollowUp = React.useCallback(
    async (target: ResearchFollowUpTarget) => {
      const { owner, view } = historySelection.getCurrent();
      const threadKey = `${serverChatId ?? ""}::${historyId ?? ""}`;
      const attempt = {};
      followUpAttemptRef.current = attempt;
      let attachmentRevision = researchAttachmentIntentRef.current;
      const source = captureChatDraftSource(() => {
        const live = historySelection.getCurrent();
        return followUpMountedRef.current &&
          followUpAttemptRef.current === attempt &&
          researchAttachmentIntentRef.current === attachmentRevision &&
          renderedResearchFence() &&
          useStoreMessageOption.getState().chatDraftRevision === researchDraftRevision &&
          routeLocationKeyRef.current === routeLocationKey &&
          previousThreadRef.current === threadKey &&
          view === historySelection.view &&
          owner === historySelection.owner &&
          live.view === view &&
          live.owner === owner &&
          owner?.kind !== "unavailable" &&
          owner?.validate_lease?.() !== false &&
          historySelection.settingsMode(serverChatId) !== "pending";
      });
      if (!source.isQuickPromptCurrent()) return;
      attachmentRevision = ++researchAttachmentIntentRef.current;
      if (attachedResearchContext?.run_id !== target.run_id) {
        try {
          await tldwClient.initialize().catch(() => null);
          if (!source.isQuickPromptCurrent()) return;
          const bundle = await tldwClient.getResearchBundle(target.run_id);
          if (!source.isQuickPromptCurrent()) return;
          handleAttachResearchContext(
            deriveAttachedResearchContext(bundle, target.run_id, target.query),
          );
          // Accept only this synchronous attachment publication, never a newer intent.
          attachmentRevision++;
        } catch {
          // Keep prompt preparation available even if bundle reload fails.
        }
      }

      if (source.isQuickPromptCurrent()) setSelectedQuickPrompt(buildResearchFollowUpPrompt(target.query));
    },
    [
      attachedResearchContext?.run_id,
      handleAttachResearchContext,
      renderedResearchFence,
      researchDraftRevision,
      routeLocationKey,
      setSelectedQuickPrompt,
      historySelection,
      serverChatId,
      historyId,
    ],
  );

  const handleApplyAttachedResearchContext = React.useCallback(
    (context: AttachedResearchContext) => {
      researchAttachmentIntentRef.current++;
      setAttachedResearchContext(context);
      void persistAttachedResearchContext(
        context,
        attachedResearchContextPinned,
        attachedResearchContextHistory,
      );
    },
    [
      attachedResearchContextHistory,
      attachedResearchContextPinned,
      persistAttachedResearchContext,
    ],
  );

  const handleResetAttachedResearchContext = React.useCallback(() => {
    researchAttachmentIntentRef.current++;
    const resetContext = resetAttachedResearchContext(
      attachedResearchContextBaseline,
    );
    setAttachedResearchContext(resetContext);
    void persistAttachedResearchContext(
      resetContext,
      attachedResearchContextPinned,
      attachedResearchContextHistory,
    );
  }, [
    attachedResearchContextBaseline,
    attachedResearchContextHistory,
    attachedResearchContextPinned,
    persistAttachedResearchContext,
  ]);

  const handleRemoveAttachedResearchContext = React.useCallback(() => {
    researchAttachmentIntentRef.current++;
    const cleared = clearAttachedResearchContext({
      active: attachedResearchContext,
      baseline: attachedResearchContextBaseline,
      pinned: attachedResearchContextPinned,
      history: attachedResearchContextHistory,
    });
    setAttachedResearchContext(cleared.active);
    setAttachedResearchContextBaseline(cleared.baseline);
    setAttachedResearchContextPinned(cleared.pinned);
    setAttachedResearchContextHistory(cleared.history);
    void persistAttachedResearchContext(
      cleared.active,
      cleared.pinned,
      cleared.history,
    );
  }, [
    attachedResearchContext,
    attachedResearchContextBaseline,
    attachedResearchContextPinned,
    attachedResearchContextHistory,
    persistAttachedResearchContext,
  ]);

  const handleSelectAttachedResearchContextHistory = React.useCallback(
    (context: AttachedResearchContext) => {
      researchAttachmentIntentRef.current++;
      const nextState = setAttachedResearchContextActive({
        active: attachedResearchContext,
        baseline: attachedResearchContextBaseline,
        pinned: attachedResearchContextPinned,
        history: attachedResearchContextHistory,
        nextActive: context,
      });
      setAttachedResearchContext(nextState.active);
      setAttachedResearchContextBaseline(nextState.baseline);
      setAttachedResearchContextPinned(nextState.pinned);
      setAttachedResearchContextHistory(nextState.history);
      void persistAttachedResearchContext(
        nextState.active,
        nextState.pinned,
        nextState.history,
      );
    },
    [
      attachedResearchContext,
      attachedResearchContextBaseline,
      attachedResearchContextPinned,
      attachedResearchContextHistory,
      persistAttachedResearchContext,
    ],
  );

  const handlePinAttachedResearchContext = React.useCallback(() => {
    researchAttachmentIntentRef.current++;
    const nextState = pinAttachedResearchContext({
      active: attachedResearchContext,
      baseline: attachedResearchContextBaseline,
      pinned: attachedResearchContextPinned,
      history: attachedResearchContextHistory,
    });
    setAttachedResearchContext(nextState.active);
    setAttachedResearchContextBaseline(nextState.baseline);
    setAttachedResearchContextPinned(nextState.pinned);
    setAttachedResearchContextHistory(nextState.history);
    void persistAttachedResearchContext(
      nextState.active,
      nextState.pinned,
      nextState.history,
    );
  }, [
    attachedResearchContext,
    attachedResearchContextBaseline,
    attachedResearchContextPinned,
    attachedResearchContextHistory,
    persistAttachedResearchContext,
  ]);

  const handlePinAttachedResearchContextHistory = React.useCallback(
    (context: AttachedResearchContext) => {
      researchAttachmentIntentRef.current++;
      const nextState = pinAttachedResearchContext({
        active: attachedResearchContext,
        baseline: attachedResearchContextBaseline,
        pinned: attachedResearchContextPinned,
        history: attachedResearchContextHistory,
        nextPinned: context,
      });
      setAttachedResearchContext(nextState.active);
      setAttachedResearchContextBaseline(nextState.baseline);
      setAttachedResearchContextPinned(nextState.pinned);
      setAttachedResearchContextHistory(nextState.history);
      void persistAttachedResearchContext(
        nextState.active,
        nextState.pinned,
        nextState.history,
      );
    },
    [
      attachedResearchContext,
      attachedResearchContextBaseline,
      attachedResearchContextPinned,
      attachedResearchContextHistory,
      persistAttachedResearchContext,
    ],
  );

  const handleUnpinAttachedResearchContext = React.useCallback(() => {
    researchAttachmentIntentRef.current++;
    const nextState = unpinAttachedResearchContext({
      active: attachedResearchContext,
      baseline: attachedResearchContextBaseline,
      pinned: attachedResearchContextPinned,
      history: attachedResearchContextHistory,
    });
    setAttachedResearchContext(nextState.active);
    setAttachedResearchContextBaseline(nextState.baseline);
    setAttachedResearchContextPinned(nextState.pinned);
    setAttachedResearchContextHistory(nextState.history);
    void persistAttachedResearchContext(
      nextState.active,
      nextState.pinned,
      nextState.history,
    );
  }, [
    attachedResearchContext,
    attachedResearchContextBaseline,
    attachedResearchContextPinned,
    attachedResearchContextHistory,
    persistAttachedResearchContext,
  ]);

  const handleRestorePinnedResearchContext = React.useCallback(() => {
    researchAttachmentIntentRef.current++;
    const nextState = restorePinnedResearchContext({
      active: attachedResearchContext,
      baseline: attachedResearchContextBaseline,
      pinned: attachedResearchContextPinned,
      history: attachedResearchContextHistory,
    });
    setAttachedResearchContext(nextState.active);
    setAttachedResearchContextBaseline(nextState.baseline);
    setAttachedResearchContextPinned(nextState.pinned);
    setAttachedResearchContextHistory(nextState.history);
    void persistAttachedResearchContext(
      nextState.active,
      nextState.pinned,
      nextState.history,
    );
  }, [
    attachedResearchContext,
    attachedResearchContextBaseline,
    attachedResearchContextPinned,
    attachedResearchContextHistory,
    persistAttachedResearchContext,
  ]);

  const initializePlayground = React.useCallback(async (signal: AbortSignal) => {
    if (signal.aborted) return;
    // Explicit character entry prepares a fresh target; old automatic bookmarks have no authority here.
    if (routeCharacterIntentId && !routeCharacterIntentChatId) return;
    let handoff;
    let handoffInHash = false;
    let storedHistoryReference;
    try {
      handoff = parseHistorySelectionHandoff(location.search || "");
      if (!handoff) {
        handoff = parseHistorySelectionHandoff(extractHashSearch(location.hash).split("#")[0]);
        handoffInHash = Boolean(handoff);
      }
    }
    catch { await historySelection.open({ kind: "unavailable", code: "invalid_history_reference" }); return; }
    // An invalidated lease (e.g. after an account change) stops AUTOMATIC restores
    // only. A historySelection link is deliberate, as useServerChatLoader treats
    // deliberate selections, and this runs once per mount, so gating it here would
    // drop the link for as long as the page stays open (TASK-13390). The stored
    // reference is only read past the gate: a blocked automatic restore stays silent
    // rather than surfacing a malformed stored reference as an error.
    if (!handoff && historySelection.canAutomaticallyLoad?.() === false) return;
    try { storedHistoryReference = historySelection.getStoredReference(); }
    catch {
      if (!hasPersistedFreshDraft) {
        await historySelection.open({ kind: "unavailable", code: "invalid_history_reference" });
        return;
      }
    }
    if (handoff) {
      usePlaygroundSessionStore.getState().cancelPendingRestore();
      const acceptDraft = captureChatDraftLoad("switch", () => !signal.aborted);
      let draftAccepted = false;
      const loaded = await historySelection.loadConversation(handoff.owner_kind === "local" ? { historyId: handoff.conversation_id, isCurrent: acceptDraft.isCurrent } : { serverChatId: handoff.conversation_id, isCurrent: acceptDraft.isCurrent }, handoff, receipt => { draftAccepted = acceptDraft(receipt); });
      const selected = historySelection.getCurrent();
      if (loaded && !draftAccepted && selected.owner && selected.owner.kind !== "unavailable" && selected.owner.kind === handoff.owner_kind && selected.owner.conversation_id === handoff.conversation_id && selected.view) draftAccepted = acceptDraft({ owner: selected.owner, view: selected.view });
      if (loaded && draftAccepted && acceptDraft.isCurrent() && !signal.aborted && historySelection.getCurrent().capture) {
        setHistoryId(handoff.owner_kind === "local" ? handoff.conversation_id : null);
        setServerChatId(handoff.owner_kind === "native" ? handoff.conversation_id : null);
        const handoffCurrent = historySelection.fence();
        await restoreReadableLocalComparison(historySelection, (display) => {
          useStoreMessageOption.setState({ history: display.history, messages: display.messages });
        });

        if (signal.aborted || !handoffCurrent()) return;
        // The frozen address initializes this writer once. Reload then uses its
        // own saved address, including the original pending-confirmation pointer.
        const url = new URL(window.location.href);
        const initialSearch = handoffInHash ? location.hash : location.search;
        const initialValue = new URLSearchParams(
          (initialSearch || "").replace(/^.*\?/, "").split("#")[0],
        ).get("historySelection");
        // HashRouter exposes its hash query as location.search. Locate the
        // matching parameter in the browser URL rather than assuming the same slot.
        const consumeFromHash = url.searchParams.get("historySelection") !== initialValue;
        const hashQueryStart = url.hash.indexOf("?");
        const currentSearch = consumeFromHash
          ? url.hash.slice(hashQueryStart + 1)
          : url.search;
        const fragmentStart = currentSearch.indexOf("#");
        const trailingFragment = fragmentStart < 0 ? "" : currentSearch.slice(fragmentStart);
        const params = new URLSearchParams(
          fragmentStart < 0 ? currentSearch : currentSearch.slice(0, fragmentStart),
        );
        // Preserve a different handoff received while this owner was loading.
        if (params.get("historySelection") === initialValue) {
          params.delete("historySelection");
          const query = params.toString();
          if (consumeFromHash) {
            url.hash = url.hash.slice(0, hashQueryStart) + (query ? `?${query}` : "") + trailingFragment;
          } else {
            url.search = query;
          }
          window.history.replaceState(window.history.state, "", `${url.pathname}${url.search}${url.hash}`);
        }
      }
      return;
    }
    if (routeCharacterIntentChatId) {
      if (serverChatId !== routeCharacterIntentChatId) {
        setServerChatId(routeCharacterIntentChatId);
      }
      return;
    }
    if (routeCharacterIntentId) {
      return;
    }
    if (
      returnHistoryIdFromSettings ||
      returnServerChatIdFromSettings ||
      returnResearchRunIdFromSettings
    ) {
      usePlaygroundSessionStore.getState().cancelPendingRestore();
      if (
        returnServerChatIdFromSettings &&
        returnServerChatIdFromSettings !== serverChatId
      ) {
        setServerChatId(returnServerChatIdFromSettings);
      }
      return;
    }
    if (sidepanelChatHandoff) {
      usePlaygroundSessionStore.getState().cancelPendingRestore();
      return;
    }

    if (hasCurrentServerChatSelection(useStoreMessageOption.getState().serverChatId) ||
      usePlaygroundSessionStore.getState().sourceSelectionRevision !== initialConversationRef.current.sourceSelectionRevision) return;

    // 1. Try session persistence first (restores exact state from nav-away)
    if (storedHistoryReference || shouldRestorePersistedSessionOnInit) {
      const restoreOutcome = await restoreSession();
      if (restoreOutcome !== "not-restored") return;
    }
    if (routeCharacterIntentId) {
      return;
    }
    if (readSidepanelChatWebUiHandoffFromLocation()) {
      return;
    }

    // 2. Fall back to existing webUIResumeLastChat behavior
    const revision = usePlaygroundSessionStore.getState().restoreRevision;
    const isCurrent = () => !signal.aborted &&
      usePlaygroundSessionStore.getState().restoreRevision === revision &&
      usePlaygroundSessionStore.getState().sourceSelectionRevision === initialConversationRef.current.sourceSelectionRevision;
    const isEnabled = await webUIResumeLastChat();
    if (!isEnabled || !isCurrent()) return;

    if (messages.length === 0 && history.length === 0) {
      const snapshot = await loadServicePromptSnapshot([], { signal }).catch(() => null);
      if (!snapshot) return;
      try {
        let selectionCurrent = () => true;
        const scopeCurrent = () => isCurrent() && !snapshot.scopeSignal.aborted && !snapshot.scopeInvalidatedSignal.aborted;
        const canPublish = () => scopeCurrent() && selectionCurrent();
        if (!canPublish()) return;
        const recentChat = await getRecentChatFromWebUI(snapshot);
        if (recentChat && canPublish()) {
          const acceptDraft = captureChatDraftLoad("switch", scopeCurrent);
          let draftAccepted = false;
          const loaded = await historySelection.loadConversation({ historyId: recentChat.history.id, isCurrent: acceptDraft.isCurrent }, null, receipt => { draftAccepted = acceptDraft(receipt); });
          selectionCurrent = historySelection.fence();
          const selected = historySelection.getCurrent();
          if (loaded && !draftAccepted && selected.owner && selected.owner.kind !== "unavailable" && selected.view &&
            selected.owner.conversation_id === (recentChat.history.server_chat_id || recentChat.history.id)) draftAccepted = acceptDraft({ owner: selected.owner, view: selected.view });
          if (!loaded || !draftAccepted || !acceptDraft.isCurrent() || !canPublish() || selected.owner?.kind === "unavailable") return;
          setHistoryId(recentChat.history.id, { preserveServerChatId: selected.owner?.kind === "native" });
          setServerChatId(selected.owner?.kind === "native" ? selected.owner.conversation_id : null);
          if (historySelection.getCurrent().capture?.status !== "captured") {
            setHistory(formatToChatHistory(recentChat.messages));
            setMessages(formatToMessage(recentChat.messages));
          }

        }
      } finally {
        snapshot.release();
      }
    }
  }, [
    history.length,
    messages.length,
    restoreSession,
    routeCharacterIntentChatId,
    routeCharacterIntentId,
    returnHistoryIdFromSettings,
    returnResearchRunIdFromSettings,
    returnServerChatIdFromSettings,
    serverChatId,
    sidepanelChatHandoff,
    setHistory,
    setHistoryId,
    setMessages,
    setServerChatId,
    setSelectedSystemPrompt,
    setSystemPrompt,
    shouldRestorePersistedSessionOnInit,
    hasPersistedFreshDraft,
  ]);

  React.useEffect(() => {
    initializePlaygroundCallbackRef.current = initializePlayground;
  }, [initializePlayground]);

  React.useEffect(() => {
    if (!sessionScopeReady) {
      return;
    }
    if (initializePlaygroundRef.current) {
      return;
    }
    initializePlaygroundRef.current = true;
    let cancelled = false;
    const controller = new AbortController();
    const run = async () => {
      // Invoke through a ref so identity churn of the initialization
      // callback (caused by state updates during startup) cannot re-run
      // this one-shot effect and cancel readiness before init resolves.
      await initializePlaygroundCallbackRef.current(controller.signal);
      if (!cancelled) {
        // A handoff link the page arrived with is now loaded or failed (#3119).
        settleHistoryHandoff();
        setPlaygroundReady(true);
      }
    };
    void run();
    return () => {
      cancelled = true;
      controller.abort();
      // Unlatch on teardown: a StrictMode replay or a session-scope change
      // cancels this run's readiness update, so the replacement effect must
      // be allowed to initialize again - otherwise playgroundReady can stay
      // false forever.
      initializePlaygroundRef.current = false;
    };
  }, [sessionScopeReady]);



  const setLocalHistoryId = React.useCallback(
    (id: string) => setHistoryId(id, { preserveServerChatId: false }),
    [setHistoryId],
  );
  const setLocalSelectedSystemPrompt = React.useCallback(
    (id: string | null) => {
      if (id) setSelectedSystemPrompt(id);
    },
    [setSelectedSystemPrompt],
  );
  const loadLocalConversation = useLoadLocalConversation(
    {
      setServerChatId,
      setHistoryId: setLocalHistoryId,
      setHistory,
      setMessages,
      setSelectedModel,
      setSelectedSystemPrompt: setLocalSelectedSystemPrompt,
      setSystemPrompt,
      setContextFiles,
    },
    {
      t,
      errorLogPrefix: t(
        "playground:errors.loadLocalHistoryPrefix",
        "Failed to load local chat history",
      ),
      errorDefaultMessage: t(
        "playground:errors.loadLocalHistoryDefault",
        "Something went wrong while loading local chat history.",
      ),
    },
  );

  React.useEffect(() => {
    if (!playgroundReady || settingsReturnAppliedRef.current) return;
    if (
      !returnHistoryIdFromSettings &&
      !returnServerChatIdFromSettings &&
      !returnResearchRunIdFromSettings
    ) {
      return;
    }

    let cancelled = false;

    const restoreFromSettingsReturnTarget = async () => {
      if (
        returnHistoryIdFromSettings &&
        returnHistoryIdFromSettings !== historyId
      ) {
        if (await loadLocalConversation(returnHistoryIdFromSettings) === false) return;
      } else if (
        !returnHistoryIdFromSettings &&
        returnServerChatIdFromSettings &&
        returnServerChatIdFromSettings !== serverChatId
      ) {
        const existingHistory = await getHistoryByServerChatId(
          returnServerChatIdFromSettings,
        );
        const fallbackHistoryId =
          existingHistory?.id && existingHistory.id.trim().length > 0
            ? existingHistory.id
            : null;
        if (fallbackHistoryId) {
          if (await loadLocalConversation(fallbackHistoryId) === false) return;
        }
      }

      if (cancelled) return;

      if (
        returnServerChatIdFromSettings &&
        returnServerChatIdFromSettings !== serverChatId
      ) {
        setServerChatId(returnServerChatIdFromSettings);
      }

      if (
        returnResearchRunIdFromSettings &&
        returnResearchRunIdFromSettings !== dismissedReturnedResearchRunId
      ) {
        setPendingReturnedResearchRunId(returnResearchRunIdFromSettings);
      }

      settingsReturnAppliedRef.current = true;
      if (typeof window !== "undefined") {
        const url = new URL(window.location.href);
        url.searchParams.delete(SETTINGS_HISTORY_ID_PARAM);
        url.searchParams.delete(SETTINGS_SERVER_CHAT_ID_PARAM);
        url.searchParams.delete(RESEARCH_RETURN_RUN_ID_PARAM);
        const nextQuery = url.searchParams.toString();
        const nextPath = `${url.pathname}${nextQuery ? `?${nextQuery}` : ""}${url.hash}`;
        window.history.replaceState(window.history.state, "", nextPath);
      }
    };

    void restoreFromSettingsReturnTarget();

    return () => {
      cancelled = true;
    };
  }, [
    historyId,
    loadLocalConversation,
    playgroundReady,
    returnHistoryIdFromSettings,
    returnResearchRunIdFromSettings,
    returnServerChatIdFromSettings,
    serverChatId,
    setServerChatId,
    dismissedReturnedResearchRunId,
  ]);

  const pendingTimelineActionRef = React.useRef<TimelineActionDetail | null>(
    null,
  );
  const threadSearchMatches = React.useMemo(
    () => collectThreadSearchMatches(messages, debouncedSearchQuery),
    [messages, debouncedSearchQuery],
  );
  const threadSearchMatchSet = React.useMemo(
    () => new Set(threadSearchMatches),
    [threadSearchMatches],
  );
  const threadSearchActiveMessageIndex =
    threadSearchMatches.length > 0
      ? threadSearchMatches[
          Math.max(
            0,
            Math.min(threadSearchActiveIndex, threadSearchMatches.length - 1),
          )
        ]
      : null;

  const findMessageIndex = React.useCallback(
    (messageId: string) =>
      messages.findIndex(
        (message) =>
          message.id === messageId || message.serverMessageId === messageId,
      ),
    [messages],
  );

  const chatTimelineRef = React.useRef<ChatTimelineNavigation | null>(null);
  const scrollToMessage = React.useCallback(
    async (messageId: string) => {
      const current = historySelection.fence();
      const index = findMessageIndex(messageId);
      if (index < 0) return false;
      pauseAutoScroll();
      if (chatTimelineRef.current && !await chatTimelineRef.current.reveal(index)) return false;
      const container = containerRef.current;
      if (!current() || !container) return false;
      const target = container.querySelector<HTMLElement>(
        `[data-message-id="${messageId}"], [data-server-message-id="${messageId}"]`,
      );
      if (!target) return false;
      target.scrollIntoView({ block: "center", behavior: messages.length > 100 ? "auto" : smoothScrollBehavior() });
      return true;
    },
    [containerRef, findMessageIndex, historySelection, messages.length, pauseAutoScroll],
  );
  const scrollToMessageIndex = React.useCallback(
    async (index: number) => {
      const current = historySelection.fence();
      if (index < 0 || index >= messages.length) return false;
      pauseAutoScroll();
      if (chatTimelineRef.current && !await chatTimelineRef.current.reveal(index)) return false;
      const container = containerRef.current;
      if (!current() || !container) return false;
      const target = container.querySelector<HTMLElement>(
        `[data-testid="chat-message"][data-index="${index}"]`,
      );
      if (!target) return false;
      target.scrollIntoView({ block: "center", behavior: messages.length > 100 ? "auto" : smoothScrollBehavior() });
      return true;
    },
    [containerRef, historySelection, messages.length, pauseAutoScroll],
  );

  const dispatchEditMessage = React.useCallback((messageId: string) => {
    if (typeof window === "undefined") return;
    window.dispatchEvent(
      new CustomEvent(EDIT_MESSAGE_EVENT, { detail: { messageId } }),
    );
  }, []);

  const performTimelineAction = React.useCallback(
    (detail: TimelineActionDetail) => {
      if (!detail?.historyId) return true;
      if (detail.historyId !== historyId) return false;

      if (detail.action === "branch") {
        if (!detail.messageId) return true;
        if (messages.length === 0) return false;
        const index = findMessageIndex(detail.messageId);
        if (index < 0) return true;
        void createChatBranch(detail.messageId);
        return true;
      }

      if (!detail.messageId) return true;

      const current = historySelection.fence();
      void scrollToMessage(detail.messageId).then(scrolled => {
        if (current() && scrolled && detail.action === "edit") dispatchEditMessage(detail.messageId!);
      });
      return true;
    },
    [
      createChatBranch,
      dispatchEditMessage,
      findMessageIndex,
      historyId,
      historySelection,
      messages.length,
      scrollToMessage,
    ],
  );

  const enqueueTimelineAction = React.useCallback(
    (detail: TimelineActionDetail) => {
      if (!detail?.historyId) return;
      if (detail.historyId !== historyId) {
        pendingTimelineActionRef.current = detail;
        void loadLocalConversation(detail.historyId);
        return;
      }

      const handled = performTimelineAction(detail);
      if (!handled) {
        pendingTimelineActionRef.current = detail;
      }
    },
    [historyId, loadLocalConversation, performTimelineAction],
  );

  React.useEffect(() => {
    const pending = pendingTimelineActionRef.current;
    if (!pending) return;
    const handled = performTimelineAction(pending);
    if (handled) {
      pendingTimelineActionRef.current = null;
    }
  }, [historyId, messages, performTimelineAction]);

  React.useEffect(() => {
    if (typeof window === "undefined") return;

    const handleTimelineActionEvent = (event: Event) => {
      const detail = (event as CustomEvent<TimelineActionDetail>).detail;
      if (!detail?.historyId) return;
      enqueueTimelineAction(detail);
    };

    const handleOpenHistoryEvent = (event: Event) => {
      const detail = (event as CustomEvent<OpenHistoryDetail>).detail;
      if (!detail?.historyId) return;
      enqueueTimelineAction({
        action: "go",
        historyId: detail.historyId,
        messageId: detail.messageId,
      });
    };
    const handleScrollToLatestEvent = () => {
      autoScrollToBottom();
    };

    window.addEventListener(TIMELINE_ACTION_EVENT, handleTimelineActionEvent);
    window.addEventListener(OPEN_HISTORY_EVENT, handleOpenHistoryEvent);
    window.addEventListener("tldw:scroll-to-latest", handleScrollToLatestEvent);
    return () => {
      window.removeEventListener(
        TIMELINE_ACTION_EVENT,
        handleTimelineActionEvent,
      );
      window.removeEventListener(OPEN_HISTORY_EVENT, handleOpenHistoryEvent);
      window.removeEventListener(
        "tldw:scroll-to-latest",
        handleScrollToLatestEvent,
      );
    };
  }, [autoScrollToBottom, enqueueTimelineAction]);

  const compareParentByHistory = useStoreMessageOption(
    (state) => state.compareParentByHistory,
  );
  const artifactsOpen = useArtifactsStore((state) => state.isOpen);
  const activeArtifact = useArtifactsStore((state) => state.active);
  const artifactsPinned = useArtifactsStore((state) => state.isPinned);
  const artifactHistory = useArtifactsStore((state) => state.history);
  const artifactUnreadCount = useArtifactsStore((state) => state.unreadCount);
  const setArtifactsOpen = useArtifactsStore((state) => state.setOpen);
  const closeArtifacts = useArtifactsStore((state) => state.closeArtifact);
  const markArtifactsRead = useArtifactsStore((state) => state.markRead);
  const hydrateCanvasFromDexie = useArtifactsStore(
    (state) => state.hydrateConversationFromDexie
  );
  React.useEffect(() => {
    const convKey = serverChatId || historyId || "default";
    void hydrateCanvasFromDexie?.(convKey);
  }, [historyId, hydrateCanvasFromDexie, serverChatId]);

  const chatSidebarCollapsed = useLayoutUiStore(
    (state) => state.chatSidebarCollapsed,
  );
  const prevChatSidebarCollapsedRef = React.useRef(chatSidebarCollapsed);

  const handleLeftRailVisibleChange = React.useCallback(
    (visible: boolean) => {
      void setCockpitContextRailVisible(visible);
      if (visible && isDesktopViewport && !isWideDesktopViewport) {
        void setCockpitRuntimeRailVisible(false);
        if (artifactsOpen) {
          closeArtifacts();
        }
        useLayoutUiStore.getState().setChatSidebarCollapsed(true);
      }
    },
    [
      artifactsOpen,
      closeArtifacts,
      isDesktopViewport,
      isWideDesktopViewport,
      setCockpitContextRailVisible,
      setCockpitRuntimeRailVisible,
    ],
  );

  const handleRightRailVisibleChange = React.useCallback(
    (visible: boolean) => {
      void setCockpitRuntimeRailVisible(visible);
      if (visible && isDesktopViewport) {
        if (artifactsOpen) {
          closeArtifacts();
        }
        if (!isWideDesktopViewport) {
          void setCockpitContextRailVisible(false);
          useLayoutUiStore.getState().setChatSidebarCollapsed(true);
        }
      }
    },
    [
      artifactsOpen,
      closeArtifacts,
      isDesktopViewport,
      isWideDesktopViewport,
      setCockpitContextRailVisible,
      setCockpitRuntimeRailVisible,
    ],
  );

  const normalizedWorkbenchTab: PlaygroundWorkbenchTab | null =
    workbenchTab === "inspect" ||
    workbenchTab === "canvas" ||
    workbenchTab === "side-chat" ||
    workbenchTab === "changes" ||
    workbenchTab === "terminal" ||
    workbenchTab === "fleet"
      ? workbenchTab
      : null;

  const agentModeEnabled = useAgentWorkbenchStore((s) => s.agentModeEnabled);
  const agentActiveSessionId = useAgentWorkbenchStore((s) => s.activeSessionId);
  const agentActiveWorkspaceId = useAgentWorkbenchStore((s) => s.activeWorkspaceId);
  const agentActiveScratchId = useAgentWorkbenchStore((s) => s.activeScratchId);
  const agentChangesCount = useAgentWorkbenchStore(
    (s) => Object.keys(s.turnDiffsByAttemptId).length
  );
  const agentRunningTerminalCount = useAgentWorkbenchStore(
    (s) => Object.values(s.terminalsById).filter((t) => t.running).length
  );
  const agentRunningFleetCount = useAgentWorkbenchStore((s) =>
    Object.values(s.fleetByParentSessionId)
      .flat()
      .filter((c) => c.status === "running").length
  );
  const hasAgentWorkbench = Boolean(
    agentModeEnabled ||
      agentActiveSessionId ||
      agentActiveWorkspaceId ||
      agentActiveScratchId ||
      agentChangesCount > 0 ||
      agentRunningTerminalCount > 0 ||
      agentRunningFleetCount > 0
  );

  const handleWorkbenchTabChange = React.useCallback(
    (nextTab: PlaygroundWorkbenchTab | null) => {
      void setWorkbenchTab(nextTab);
      if (nextTab === "canvas") {
        if (activeArtifact && !artifactsOpen) {
          setArtifactsOpen(true);
        }
        markArtifactsRead();
      } else if (artifactsOpen) {
        closeArtifacts();
      }
      if (nextTab !== null && isDesktopViewport) {
        if (normalizedCockpitContextRailVisible) {
          void setCockpitContextRailVisible(false);
        }
        if (normalizedCockpitRuntimeRailVisible) {
          void setCockpitRuntimeRailVisible(false);
        }
        if (!isWideDesktopViewport) {
          useLayoutUiStore.getState().setChatSidebarCollapsed(true);
        }
      }
    },
    [
      activeArtifact,
      artifactsOpen,
      closeArtifacts,
      isDesktopViewport,
      isWideDesktopViewport,
      markArtifactsRead,
      normalizedCockpitContextRailVisible,
      normalizedCockpitRuntimeRailVisible,
      setArtifactsOpen,
      setCockpitContextRailVisible,
      setCockpitRuntimeRailVisible,
      setWorkbenchTab,
    ],
  );

  useAgentWorkbenchRouteSync(handleWorkbenchTabChange);

  const handleWorkbenchReturnFocus = React.useCallback(
    (closingTab: PlaygroundWorkbenchTab) => {
      requestAnimationFrame(() => {
        if (closingTab === "canvas") {
          artifactsTriggerRef.current?.focus();
        } else if (closingTab === "side-chat") {
          sideChatTriggerRef.current?.focus();
        } else {
          inspectTriggerRef.current?.focus();
        }
      });
    },
    [],
  );

  React.useEffect(() => {
    if (artifactsOpen && normalizedWorkbenchTab !== "canvas") {
      void setWorkbenchTab("canvas");
    } else if (!artifactsOpen && normalizedWorkbenchTab === "canvas") {
      void setWorkbenchTab(null);
    }
  }, [artifactsOpen, normalizedWorkbenchTab, setWorkbenchTab]);

  React.useEffect(() => {
    const wasCollapsed = prevChatSidebarCollapsedRef.current;
    prevChatSidebarCollapsedRef.current = chatSidebarCollapsed;
    if (!isDesktopViewport || isWideDesktopViewport) return;

    if (wasCollapsed && !chatSidebarCollapsed) {
      if (normalizedCockpitContextRailVisible) {
        void setCockpitContextRailVisible(false);
      }
      if (normalizedCockpitRuntimeRailVisible) {
        void setCockpitRuntimeRailVisible(false);
      }
      if (normalizedWorkbenchTab !== null) {
        void setWorkbenchTab(null);
      }
      if (artifactsOpen) {
        closeArtifacts();
      }
      return;
    }

    if (
      normalizedCockpitContextRailVisible &&
      normalizedCockpitRuntimeRailVisible
    ) {
      void setCockpitRuntimeRailVisible(false);
    }
    if (
      !chatSidebarCollapsed &&
      (normalizedCockpitContextRailVisible ||
        normalizedCockpitRuntimeRailVisible ||
        normalizedWorkbenchTab !== null)
    ) {
      useLayoutUiStore.getState().setChatSidebarCollapsed(true);
    }
  }, [
    artifactsOpen,
    chatSidebarCollapsed,
    closeArtifacts,
    isDesktopViewport,
    isWideDesktopViewport,
    normalizedCockpitContextRailVisible,
    normalizedCockpitRuntimeRailVisible,
    normalizedWorkbenchTab,
    setCockpitContextRailVisible,
    setCockpitRuntimeRailVisible,
    setWorkbenchTab,
  ]);

  React.useEffect(() => {
    if (!artifactsOpen || !isDesktopViewport) return;
    if (normalizedCockpitRuntimeRailVisible) {
      void setCockpitRuntimeRailVisible(false);
    }
    if (!isWideDesktopViewport) {
      if (normalizedCockpitContextRailVisible) {
        void setCockpitContextRailVisible(false);
      }
      useLayoutUiStore.getState().setChatSidebarCollapsed(true);
    }
  }, [
    artifactsOpen,
    isDesktopViewport,
    isWideDesktopViewport,
    normalizedCockpitContextRailVisible,
    normalizedCockpitRuntimeRailVisible,
    setCockpitContextRailVisible,
    setCockpitRuntimeRailVisible,
  ]);

  const parentMeta =
    historyId && compareParentByHistory
      ? compareParentByHistory[historyId]
      : undefined;
  const branchDepth = React.useMemo(() => {
    if (!historyId || !compareParentByHistory) return 0;
    let depth = 0;
    let cursor = historyId;
    const seen = new Set<string>();
    while (cursor && !seen.has(cursor)) {
      seen.add(cursor);
      const meta = compareParentByHistory[cursor];
      if (!meta?.parentHistoryId) break;
      depth += 1;
      cursor = meta.parentHistoryId;
    }
    return depth;
  }, [compareParentByHistory, historyId]);
  const branchForkPointLabel = React.useMemo(() => {
    if (!parentMeta?.parentHistoryId) return null;
    if (parentMeta.clusterId) {
      return toText(
        t("playground:branching.forkPointCluster", "Fork point: {{cluster}}", {
          cluster: parentMeta.clusterId,
        } as any),
      );
    }
    return toText(
      t("playground:branching.forkPointParent", "Fork point: {{historyId}}", {
        historyId: parentMeta.parentHistoryId,
      } as any),
    );
  }, [parentMeta?.clusterId, parentMeta?.parentHistoryId, t]);
  const branchDepthLabel = React.useMemo(() => {
    if (branchDepth <= 0) return null;
    return toText(
      t("playground:branching.depth", "Depth {{depth}}", {
        depth: branchDepth,
      } as any),
    );
  }, [branchDepth, t]);
  const compareActive = compareFeatureEnabled && compareMode;
  const compactFeatureNoticeVisible =
    isMobileViewport && (compareActive || Boolean(parentMeta?.parentHistoryId));
  const artifactPinnedCount = activeArtifact && artifactsPinned ? 1 : 0;
  const artifactHistoryCount = artifactHistory.length;
  const artifactBadgeLabel = artifactsOpen
    ? toText(t("playground:regions.artifactsOpen", "Artifacts panel open"))
    : activeArtifact
      ? toText(t("playground:regions.artifactsAvailable", "Artifacts ready"))
      : toText(
          t("playground:regions.artifactsClosed", "Artifacts panel closed"),
        );
  const closeArtifactsWithFocusReturn = React.useCallback(() => {
    closeArtifacts();
    requestAnimationFrame(() => {
      artifactsTriggerRef.current?.focus();
    });
  }, [closeArtifacts]);

  React.useEffect(() => {
    if (!artifactsOpen || !pendingArtifactsPanelFocusRef.current) return;
    pendingArtifactsPanelFocusRef.current = false;
    const focusPanelClose = () => {
      const closeButton = document.querySelector<HTMLButtonElement>(
        '[data-testid="artifacts-panel-close"]',
      );
      if (closeButton) {
        closeButton.focus();
        return true;
      }
      return false;
    };
    window.requestAnimationFrame(() => {
      if (focusPanelClose()) return;
      window.setTimeout(() => {
        if (!focusPanelClose()) {
          artifactsTriggerRef.current?.focus();
        }
      }, 0);
    });
  }, [artifactsOpen]);

  // Opening remembers where the user was so closing can hand focus back
  // (AX-09); re-opening from the search field keeps the original opener.
  const openThreadSearch = React.useCallback(() => {
    if (document.activeElement !== threadSearchInputRef.current) {
      rememberThreadSearchOpener();
    }
    setThreadSearchOpen(true);
    requestAnimationFrame(() => {
      threadSearchInputRef.current?.focus();
      threadSearchInputRef.current?.select();
    });
  }, [rememberThreadSearchOpener]);

  React.useEffect(() => {
    if (typeof window === "undefined") return;

    const handleShortcut = (event: KeyboardEvent) => {
      if (event.defaultPrevented || isComposerComposing(event)) return;
      const editableTarget = isEditableTarget(event.target);
      const targetElement =
        event.target instanceof Element ? event.target : document.activeElement;
      const insideModal = Boolean(
        targetElement?.closest('[role="dialog"], [aria-modal="true"]'),
      );
      if (
        (event.metaKey || event.ctrlKey) &&
        !event.altKey &&
        !event.shiftKey &&
        event.key.toLowerCase() === "f"
      ) {
        if (
          insideModal ||
          (editableTarget && event.target !== threadSearchInputRef.current)
        ) {
          return;
        }
        event.preventDefault();
        openThreadSearch();
        return;
      }
      if (
        (event.metaKey || event.ctrlKey) &&
        !event.altKey &&
        !event.shiftKey &&
        event.key.toLowerCase() === "i"
      ) {
        if (insideModal || editableTarget) {
          return;
        }
        event.preventDefault();
        handleWorkbenchTabChange(
          normalizedWorkbenchTab === "inspect" ? null : "inspect",
        );
        return;
      }
      if (
        (event.metaKey || event.ctrlKey) &&
        !event.altKey &&
        !event.shiftKey &&
        event.key === "."
      ) {
        if (insideModal || editableTarget) {
          return;
        }
        if (!activeArtifact && normalizedWorkbenchTab !== "canvas") {
          return;
        }
        event.preventDefault();
        handleWorkbenchTabChange(
          normalizedWorkbenchTab === "canvas" ? null : "canvas",
        );
        return;
      }
      if (threadSearchOpen && event.key === "Escape") {
        event.preventDefault();
        closeThreadSearch();
        return;
      }

      const action = resolvePlaygroundShortcutAction(event, {
        compareAvailable: compareFeatureEnabled,
      });
      if (!action) return;
      if (editableTarget) return;
      event.preventDefault();

      if (action === "toggle_artifacts") {
        if (artifactsOpen) {
          closeArtifacts();
          return;
        }
        if (!activeArtifact) return;
        setArtifactsOpen(true);
        markArtifactsRead();
        return;
      }

      if (action === "toggle_compare") {
        window.dispatchEvent(new CustomEvent("tldw:toggle-compare-mode"));
        return;
      }

      if (action === "toggle_modes") {
        window.dispatchEvent(new CustomEvent("tldw:toggle-mode-launcher"));
      }
    };

    window.addEventListener("keydown", handleShortcut);
    return () => {
      window.removeEventListener("keydown", handleShortcut);
    };
  }, [
    activeArtifact,
    artifactsOpen,
    closeArtifacts,
    compareFeatureEnabled,
    closeThreadSearch,
    handleWorkbenchTabChange,
    markArtifactsRead,
    normalizedWorkbenchTab,
    openThreadSearch,
    setArtifactsOpen,
    threadSearchOpen,
  ]);

  React.useEffect(() => {
    if (typeof window === "undefined") return;
    const handleFocusArtifactsTrigger = () => {
      artifactsTriggerRef.current?.focus();
    };
    window.addEventListener(
      "tldw:focus-artifacts-trigger",
      handleFocusArtifactsTrigger,
    );
    return () => {
      window.removeEventListener(
        "tldw:focus-artifacts-trigger",
        handleFocusArtifactsTrigger,
      );
    };
  }, []);

  const scrollToThreadSearchMatch = React.useCallback(
    async (messageIndex: number) => {
      if (!(await scrollToMessageIndex(messageIndex))) return;
      revealThreadSearchMark(
        containerRef.current,
        messageIndex,
        messages.length > 100 ? "auto" : smoothScrollBehavior(),
      );
    },
    [containerRef, messages.length, scrollToMessageIndex],
  );

  React.useEffect(() => {
    if (!threadSearchOpen) return;
    if (threadSearchMatches.length === 0) {
      setThreadSearchActiveIndex(0);
      return;
    }
    setThreadSearchActiveIndex((previous) => {
      const bounded =
        previous >= 0 && previous < threadSearchMatches.length ? previous : 0;
      const messageIndex = threadSearchMatches[bounded];
      if (typeof messageIndex === "number") {
        requestAnimationFrame(() => {
          void scrollToThreadSearchMatch(messageIndex);
        });
      }
      return bounded;
    });
  }, [scrollToThreadSearchMatch, threadSearchMatches, threadSearchOpen]);

  const stepThreadSearchMatch = React.useCallback(
    (direction: 1 | -1) => {
      if (threadSearchMatches.length === 0) return;
      setThreadSearchActiveIndex((previous) => {
        const next = getWrappedMatchIndex(
          previous,
          threadSearchMatches.length,
          direction,
        );
        const messageIndex = threadSearchMatches[next];
        if (typeof messageIndex === "number") {
          requestAnimationFrame(() => {
            void scrollToThreadSearchMatch(messageIndex);
          });
        }
        return next;
      });
    },
    [scrollToThreadSearchMatch, threadSearchMatches],
  );

  const contextFileCount = Array.isArray(contextFiles)
    ? contextFiles.length
    : 0;
  const selectedKnowledgeCount = Array.isArray(selectedKnowledge)
    ? selectedKnowledge.length
    : selectedKnowledge
      ? 1
      : 0;
  const ragMediaIdCount = Array.isArray(ragMediaIds) ? ragMediaIds.length : 0;
  const trimmedSystemPrompt = String(systemPrompt || "").trim();
  const hasPromptContext = Boolean(
    selectedSystemPrompt || trimmedSystemPrompt.length > 0,
  );
  const promptSummary: PlaygroundPromptSummary = buildCockpitPromptSummary({
    selectedSystemPrompt,
    selectedSystemPromptRecord,
    selectedSystemPromptStatus,
    selectedQuickPrompt,
    systemPrompt,
    copy: {
      customPromptLabel: toText(
        t("playground:cockpit.customPrompt", "Custom prompt"),
      ),
      inlineSystemPromptSelectedDetail: toText(
        t(
          "playground:cockpit.inlineSystemPromptSelected",
          "Inline system prompt selected",
        ),
      ),
      loadingPromptDetail: toText(
        t(
          "playground:cockpit.loadingPromptDetails",
          "Loading prompt details...",
        ),
      ),
      noPromptContextDetail: toText(
        t(
          "playground:cockpit.noAdditionalSystemPrompt",
          "No additional system prompt selected.",
        ),
      ),
      noPromptSelectedLabel: toText(
        t("playground:cockpit.noPromptSelected", "No prompt selected"),
      ),
      selectedPromptUnavailableDetail: toText(
        t(
          "playground:cockpit.promptDetailsUnavailable",
          "Prompt details unavailable",
        ),
      ),
      selectedPromptDetail: toText(
        t("playground:cockpit.systemPrompt", "System prompt"),
      ),
      systemPromptLabel: toText(
        t("playground:cockpit.systemPrompt", "System prompt"),
      ),
    },
  });
  const clearPromptContextFromCockpit = React.useCallback(() => {
    setSelectedQuickPrompt(null);
    setSelectedSystemPrompt("");
    setSystemPrompt("");
  }, [setSelectedQuickPrompt, setSelectedSystemPrompt, setSystemPrompt]);
  const openInstructionsFromCockpit = React.useCallback(() => {
    openInstructions({
      returnFocusSelector: COCKPIT_PROMPT_SELECT_TRIGGER_SELECTOR,
    });
  }, []);
  const cockpitAssistantSelectTab =
    selectedAssistant?.kind === "persona" ? "persona" : "character";
  const openAssistantSelectorFromCockpit = React.useCallback(() => {
    openAssistantSelector({
      tab: cockpitAssistantSelectTab,
      applyAs: "tracked",
      returnFocusSelector: COCKPIT_ASSISTANT_SELECT_TRIGGER_SELECTOR,
    });
  }, [cockpitAssistantSelectTab]);
  const clearAssistantFromCockpit = React.useCallback(async () => {
    const settingsMode = historySelection.settingsMode(serverChatId);
    if (settingsMode === "pending") return;
    const source = captureChatDraftSource(() => renderedResearchFence());
    const current = source.isCurrent;
    try {
      // Acknowledge the captured original target before intentional detach resets its identity.
      await updateOrdinarySettings({ assistantOverlay: null });
    } catch {
      return;
    }
    if (!current()) return;
    if (!await setSelectedAssistant(null, { isCurrent: current }) || !current()) return;
    // Character selection derives from the same acknowledged assistant store.
    // The accepted own reset and identity publication are synchronous.
    clearPersistedSession();
    setServerChatCharacterId(null);
    setServerChatAssistantKind(null);
    setServerChatAssistantId(null);
    setServerChatPersonaMemoryMode(null);
    setServerChatMetaLoaded(false);
    setServerChatId(null);
    setCharacterModeIntentActive(false);
    void setChatWorkflowMode("standard");
    scheduleFocusFirstVisibleElement(COCKPIT_ASSISTANT_SELECT_TRIGGER_SELECTOR);
  }, [
    historySelection,
    updateOrdinarySettings,
    renderedResearchFence,
    clearPersistedSession,
    serverChatId,
    setChatWorkflowMode,
    setSelectedAssistant,
    setServerChatId,
    setServerChatAssistantId,
    setServerChatAssistantKind,
    setServerChatCharacterId,
    setServerChatMetaLoaded,
    setServerChatPersonaMemoryMode,
  ]);
  const inspectAssistantFromCockpit = React.useCallback(() => {
    if (selectedAssistant?.kind === "persona") {
      navigate(
        buildPersonaGardenRoute({
          personaId: selectedAssistant.id,
          tab: "profiles",
        }),
      );
      return;
    }
    if (selectedAssistant?.kind === "character" || selectedCharacter) {
      navigate("/settings/characters");
    }
  }, [navigate, selectedAssistant, selectedCharacter]);
  const cockpitAssistantSummary = buildCockpitAssistantSummary({
    selectedAssistant: effectiveAssistantStateToSelection(effectiveAssistantState),
    selectedCharacter: null,
    personaMemoryMode: serverChatPersonaMemoryMode,
    copy: {
      assistantFallbackName: toText(
        t("playground:cockpit.assistantFallback", "Assistant"),
      ),
      characterSelected: toText(
        t("playground:cockpit.characterSelected", "Character selected"),
      ),
      legacyCharacterFallbackName: (id) =>
        toText(
          t("playground:cockpit.characterFallbackById", `Character ${id}`, {
            id,
          }),
        ),
      memoryReadOnly: toText(
        t("playground:cockpit.personaMemoryReadOnly", "memory read-only"),
      ),
      memoryReadWrite: toText(
        t("playground:cockpit.personaMemoryReadWrite", "memory read/write"),
      ),
      noAssistantSelected: toText(
        t("playground:cockpit.noAssistantSelected", "No assistant selected"),
      ),
      noAssistantAttachedToNextMessage: toText(
        t(
          "playground:cockpit.noAssistantAttachedToNextMessage",
          "No assistant attached to next message",
        ),
      ),
      personaFallbackName: toText(
        t("playground:cockpit.personaFallback", "Persona"),
      ),
      personaSelected: toText(
        t("playground:cockpit.personaSelected", "Persona selected"),
      ),
      personaSelectedWithMemoryMode: (memoryMode) =>
        toText(
          t(
            "playground:cockpit.personaSelectedWithMemoryMode",
            `Persona selected - ${memoryMode}`,
            { memoryMode },
          ),
        ),
    },
  });
  const latestAssistantMessage = React.useMemo(() => {
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      const message = messages[index];
      if (message?.role === "assistant" || message?.isBot) {
        return message;
      }
    }
    return null;
  }, [messages]);
  // CM-01: a saved chat can regenerate its saved reply through the server;
  // only a reply the server cannot regenerate disables the rail control.
  const savedReplyRegenerateBlock = savedReplyActionAvailability({
    historySelection,
    messages,
    temporaryChat,
  }).regenerate;
  const selectedHistoryBlocksRegeneration = savedReplyRegenerateBlock !== null;
  const canRegenerateLastResponse =
    Boolean(latestAssistantMessage) && !selectedHistoryBlocksRegeneration;
  const emptyAssistantResponse = React.useMemo(() => {
    if (!latestAssistantMessage || streaming || isProcessing) return false;
    return !hasVisibleAssistantResponse(latestAssistantMessage);
  }, [isProcessing, latestAssistantMessage, streaming]);
  const emptyAssistantResponseRouteLabel = React.useMemo(() => {
    if (!emptyAssistantResponse) return null;
    return getAssistantMessageRouteLabel(latestAssistantMessage);
  }, [emptyAssistantResponse, latestAssistantMessage]);
  const runtimeStatusDetail =
    serverReadinessState === "blocked"
      ? toText(
          t(
            "playground:cockpit.blockedServerHealth",
            "Server is unavailable. Check the server connection before sending.",
          ),
        )
      : serverReadinessState === "degraded"
        ? serverDegradedChecks.length > 0
          ? `${toText(
              t("playground:cockpit.degraded", DEGRADED_STATE_LABEL),
            )}: ${serverDegradedChecks.join(", ")}`
          : toText(
              t(
                "playground:cockpit.degradedServerHealth",
                "Server health is degraded",
              ),
            )
        : null;
  const hasChatContext = Boolean(
    attachedResearchContext ||
    webSearch ||
    contextFileCount > 0 ||
    selectedKnowledgeCount > 0 ||
    ragMediaIdCount > 0 ||
    hasPromptContext ||
    cockpitAssistantSummary.mode !== "none",
  );
  const serverChatSaveStatus = useServerChatSaveStatus(serverChatId);
  const chatPersistenceKind = resolveChatPersistenceKind({
    temporaryChat,
    serverChatId,
    serverSaveStatus: serverChatSaveStatus,
    serverChatNotLoaded:
      serverChatLoadState === "failed" && messages.length === 0,
  });
  const sessionSummary = buildCockpitSessionSummary({
    temporaryChat,
    serverChatId,
    historyId,
    serverChatTitle,
    serverChatLoadState,
    serverChatLoadRecovery,
    serverChatState,
    serverChatTopic,
    serverChatSource,
    persistenceKind: chatPersistenceKind,
    copy: {
      failedDetail: toText(
        t(
          "playground:cockpit.sessionLoadFailedDetail",
          "Failed to load conversation",
        ),
      ),
      failedStatusLabel: toText(
        t("playground:cockpit.sessionLoadFailed", "Load failed"),
      ),
      historyLinkedDetail: toText(
        t("playground:cockpit.historyLinked", "History linked"),
      ),
      idleStatusLabel: toText(t("playground:cockpit.idle", "Idle")),
      loadingDetail: toText(
        t("playground:cockpit.sessionLoading", "Loading conversation"),
      ),
      loadingStatusLabel: toText(
        t("playground:cockpit.sessionLoading", "Loading conversation"),
      ),
      localChatLabel: toText(
        t("playground:cockpit.sessionLocal", "Local chat"),
      ),
      localHistoryStatusLabel: toText(
        t("playground:cockpit.localHistory", "Local history"),
      ),
      noSavedHistoryDetail: toText(
        t("playground:cockpit.noSavedHistory", "No saved history yet"),
      ),
      readyDetail: toText(
        t("playground:cockpit.sessionReadyDetail", "Conversation ready"),
      ),
      readyStatusLabel: toText(
        t("playground:cockpit.sessionReady", READY_STATE_LABEL),
      ),
      serverChatLabel: toText(
        t("playground:cockpit.sessionServer", "Server chat"),
      ),
      temporaryChatLabel: toText(
        t("playground:cockpit.sessionTemporary", "Temporary chat"),
      ),
      temporaryDetail: toText(t("playground:cockpit.notSaved", "Not saved")),
      temporaryStatusLabel: toText(
        t("playground:cockpit.localOnly", "Local only"),
      ),
    },
  });
  const sessionLabel = sessionSummary.label;
  const contextSummary: string[] = [];
  const providerRouteSummary = buildCockpitProviderRouteSummary({
    selectedProvider: apiProvider,
    selectedModel,
  });
  const standardChatModelUsability = React.useMemo(
    () =>
      buildChatModelUsability({
        isServerConnected: catalogConnectionReady && serverReadinessState !== "blocked",
        selectedModel,
        explicitProvider: apiProvider,
        availableModels: readinessChatModels,
        modelsLoading: chatModelsFetching,
        modelsError: chatModelsError,
        serverDegraded: serverReadinessState === "degraded",
        allowDegradedSend: true,
      }),
    [
      selectedModel,
      apiProvider,
      readinessChatModels,
      chatModelsFetching,
      chatModelsError,
      serverReadinessState,
      catalogConnectionReady,
    ],
  );
  const savedRoleplayConversation = isSavedRoleplayConversation(historySelection);
  const savedRoleplaySource = historySelection.getCurrent();
  const savedRoleplaySendBlocked = savedRoleplaySource.status !== "ready" ||
    savedRoleplaySource.capture?.status !== "captured" || !savedRoleplaySource.bookmarkScope ||
    savedRoleplaySource.owner?.kind !== "native" || !savedRoleplaySource.owner.validate_lease();
  const characterChatReadiness = React.useMemo(
    () =>
      savedRoleplayConversation
        ? buildCharacterChatSendReadiness({
            isServerConnected: catalogConnectionReady && serverReadinessState !== "blocked",
            isSendBlocked: savedRoleplaySendBlocked || Boolean(streaming || isProcessing || isLoading),
          })
        : buildCharacterChatReadiness({
        isServerConnected: catalogConnectionReady && serverReadinessState !== "blocked",
        selectedCharacter: activeCharacterSelection,
        requireExplicitProvider: true,
        selectedModel,
        explicitProvider: apiProvider,
        availableModels: readinessChatModels,
        modelsLoading: chatModelsFetching,
        modelsError: chatModelsError,
        serverDegraded: serverReadinessState === "degraded",
        allowDegradedSend: true,
        isSendBlocked: Boolean(streaming || isProcessing || isLoading),
      }),
    [
      savedRoleplayConversation,
      savedRoleplaySendBlocked,
      isLoading,
      isProcessing,
      selectedModel,
      apiProvider,
      readinessChatModels,
      chatModelsFetching,
      chatModelsError,
      activeCharacterSelection,
      serverReadinessState,
      catalogConnectionReady,
      streaming,
    ],
  );
  const characterChatBlocked =
    characterWorkflowActive && characterChatReadiness.status === "blocked";
  const characterChatModelUnavailable =
    characterChatBlocked &&
    characterChatReadiness.missingRequirement === "chat-model";
  const characterChatReadinessCopy = React.useMemo(
    () =>
      characterChatBlocked
        ? getCharacterChatReadinessCopy(characterChatReadiness, t, {
            characterName: activeCharacterModeLabel,
          })
        : null,
    [activeCharacterModeLabel, characterChatBlocked, characterChatReadiness, t],
  );
  const activeCharacterChatModelUsability = characterWorkflowActive && !savedRoleplayConversation
    ? standardChatModelUsability
    : null;
  const activeChatModelUsability = savedRoleplayConversation ? null : standardChatModelUsability;
  const characterChatModelUsabilityMessage =
    getMatchingCharacterChatModelUsabilityCopy({
      modelUsability: activeCharacterChatModelUsability,
      readiness: characterChatReadiness,
      readinessTitle: characterChatReadinessCopy?.title ?? null,
    });
  const activeChatModelSelectorLabel = React.useMemo(() => {
    if (characterWorkflowActive && characterChatReadiness.reason === "explicit-model-provider-required") {
      return toText(t("playground:composer.chooseModelAndProvider", "Choose model and provider"));
    }
    if (
      !activeChatModelUsability ||
      activeChatModelUsability.status === "ready" ||
      (activeChatModelUsability.status === "degraded" &&
        activeChatModelUsability.canSend)
    ) {
      return null;
    }

    switch (activeChatModelUsability.status) {
      case "discovery_failed":
        return toText(t("playground:composer.modelsDiscoveryFailed", "Could not check chat models"));
      case "loading":
        return toText(
          t(
            "playground:composer.modelUsabilityChecking",
            "Checking model readiness",
          ),
        );
      case "no_server":
        return toText(
          t("playground:composer.modelUsabilityServer", "Server unavailable"),
        );
      case "no_selection":
        return toText(
          t("playground:composer.modelUsabilityChoose", "Choose model"),
        );
      case "no_models":
        return toText(
          t(
            "playground:composer.modelUsabilityNoModels",
            "No chat models configured",
          ),
        );
      case "selected_missing":
        return toText(
          t(
            "playground:composer.modelUsabilityUnavailable",
            "Model unavailable",
          ),
        );
      case "provider_unconfigured":
        return toText(
          t(
            "playground:composer.modelUsabilityProviderSetup",
            "Provider setup needed",
          ),
        );
      case "model_unavailable":
        return toText(
          t("playground:composer.modelUsabilityNotCallable", "Not callable"),
        );
      case "degraded":
        return toText(
          t("playground:composer.modelUsabilityBlocked", "Model blocked"),
        );
      default:
        return null;
    }
  }, [activeChatModelUsability, characterWorkflowActive, characterChatReadiness.reason, t]);
  const activeChatModelUsabilityMessage =
    characterChatModelUsabilityMessage ?? activeChatModelSelectorLabel;
  const activeChatModelSelectorTitle = activeChatModelSelectorLabel
    ? activeChatModelUsabilityMessage ?? activeChatModelSelectorLabel
    : null;
  const activeChatModelUsabilityBlocks = Boolean(
    activeChatModelUsability &&
      activeChatModelUsability.status !== "ready" &&
      !activeChatModelUsability.canSend,
  );
  const setupRecoveryMode =
    messages.length === 0 &&
    !stableHistoryId &&
    !serverChatId &&
    !streaming &&
    !isProcessing &&
    activeChatModelUsabilityBlocks &&
    (activeChatModelUsability?.status === "no_models" ||
      activeChatModelUsability?.status === "provider_unconfigured");
  const selectedModelSettingsScope = React.useMemo(
    () => resolveModelSelectorSelection(readinessChatModels, selectedModel, apiProvider, { scope: activeSettingsScope, providerOverride: activeSettingsScope ? scopedSettingsByModelKey?.[activeSettingsScope]?.apiProvider : undefined }).settingsScope,
    [readinessChatModels, selectedModel, apiProvider, activeSettingsScope, scopedSettingsByModelKey],
  );
  React.useEffect(() => {
    if (typeof setActiveSettingsScope === "function") {
      setActiveSettingsScope(selectedModelSettingsScope);
    }
  }, [selectedModelSettingsScope, setActiveSettingsScope]);
  const contextFileItems = Array.isArray(contextFiles) ? contextFiles : [];
  const selectedKnowledgeItems = Array.isArray(selectedKnowledge)
    ? selectedKnowledge
    : selectedKnowledge
      ? [selectedKnowledge]
      : [];
  const ragMediaItems = Array.isArray(ragMediaIds) ? ragMediaIds : [];
  const removeContextFileAt = React.useCallback(
    (index: number) => {
      setContextFiles(
        contextFileItems.filter((_, itemIndex) => itemIndex !== index),
      );
    },
    [contextFileItems, setContextFiles],
  );
  const removeRagMediaAt = React.useCallback(
    (index: number) => {
      const nextIds = ragMediaItems.filter(
        (_, itemIndex) => itemIndex !== index,
      );
      setRagMediaIds(nextIds.length > 0 ? nextIds : null);
    },
    [ragMediaItems, setRagMediaIds],
  );
  const removeSelectedKnowledgeAt = React.useCallback(
    (index: number) => {
      const nextItems = selectedKnowledgeItems.filter(
        (_, itemIndex) => itemIndex !== index,
      );
      const nextValue = Array.isArray(selectedKnowledge)
        ? nextItems.length > 0
          ? nextItems
          : null
        : nextItems[0] || null;
      (setSelectedKnowledge as (value: unknown) => void)(nextValue);
    },
    [selectedKnowledge, selectedKnowledgeItems, setSelectedKnowledge],
  );
  const contextSources = (
    [
      webSearch
        ? {
            id: "web-search",
            kind: "web" as const,
            label: toText(t("playground:cockpit.web", "Web")),
            title: toText(t("playground:cockpit.webSearch", "Web search")),
            detail: toText(
              t(
                "playground:cockpit.webSearchPlanned",
                "On for this chat.",
              ),
            ),
            state: "active" as const,
            onRemove: toggleWebSearchFromCockpit,
            removeLabel: toText(
              t("playground:cockpit.disableWebSearch", "Disable web search"),
            ),
          }
        : null,
      hasPromptContext
        ? {
            id: `prompt-${promptSummary.state}`,
            kind: "prompt" as const,
            label: toText(t("playground:cockpit.prompt", "Instructions")),
            title: promptSummary.label,
            detail: promptSummary.detail,
            state: "active" as const,
            onOpen: openInstructionsFromCockpit,
            onRemove: clearPromptContextFromCockpit,
            openLabel: toText(
              t("playground:cockpit.selectPrompt", "Edit instructions"),
            ),
            removeLabel: toText(
              t(
                "playground:cockpit.clearPromptContext",
                "Clear prompt context",
              ),
            ),
          }
        : null,
      cockpitAssistantSummary.mode !== "none" && cockpitAssistantSummary.name
        ? {
            id: `assistant-${cockpitAssistantSummary.mode}-${cockpitAssistantSummary.name}`,
            kind: "assistant" as const,
            label:
              cockpitAssistantSummary.mode === "persona"
                ? toText(t("playground:cockpit.persona", "Persona"))
                : toText(t("playground:cockpit.character", "Character")),
            title: cockpitAssistantSummary.name,
            detail: cockpitAssistantSummary.detail,
            state: "active" as const,
            onOpen: openAssistantSelectorFromCockpit,
            onRemove: clearAssistantFromCockpit,
            openLabel: toText(
              t(
                "playground:cockpit.selectCharacterPersona",
                "Select character or persona",
              ),
            ),
            removeLabel: toText(
              t("playground:cockpit.clearAssistant", "Clear assistant"),
            ),
          }
        : null,
      attachedResearchContext
        ? {
            id: `research-${attachedResearchContext.run_id || "active"}`,
            kind: "research" as const,
            label: toText(t("playground:cockpit.research", "Research")),
            title:
              attachedResearchContext.query ||
              attachedResearchContext.question ||
              toText(
                t("playground:cockpit.researchContext", "Research context"),
              ),
            detail: attachedResearchContext.run_id
              ? toText(
                  t("playground:cockpit.researchRun", "Run {{runId}}", {
                    runId: attachedResearchContext.run_id,
                  }),
                )
              : null,
            state: "active" as const,
            onOpen: () => openSearchAndContext({ tab: "context" }),
            onRemove: handleRemoveAttachedResearchContext,
            removeLabel: toText(
              t(
                "playground:cockpit.clearResearchContext",
                "Clear research context",
              ),
            ),
          }
        : null,
      ...contextFileItems.map((file, index) => {
        const title =
          getRecordString(file, ["name", "filename", "title", "id"]) ||
          toText(
            t("playground:cockpit.fileFallback", "File {{index}}", {
              index: index + 1,
            }),
          );
        return {
          id: `file-${getRecordString(file, ["id"]) || index}`,
          kind: "file" as const,
          label: toText(t("playground:cockpit.file", "File")),
          title,
          detail: toText(
            t(
              "playground:cockpit.selectedForNextMessage",
              "Selected for the next message",
            ),
          ),
          state: "active" as const,
          onRemove: () => removeContextFileAt(index),
          removeLabel: toText(
            t("playground:cockpit.removeFileSource", `Remove ${title}`, {
              title,
            }),
          ),
        };
      }),
      ...selectedKnowledgeItems.map((knowledge, index) => {
        const title =
          getRecordString(knowledge, ["title", "name", "id"]) ||
          toText(
            t("playground:cockpit.knowledgeFallback", "Knowledge {{index}}", {
              index: index + 1,
            }),
          );
        return {
          id: `knowledge-${getRecordString(knowledge, ["id"]) || index}`,
          kind: "knowledge" as const,
          label: toText(t("playground:cockpit.knowledge", "Knowledge")),
          title,
          detail: toText(
            t(
              "playground:cockpit.selectedForNextMessage",
              "Selected for the next message",
            ),
          ),
          state: "active" as const,
          onOpen: () => openSearchAndContext({ tab: "context" }),
          onRemove: () => removeSelectedKnowledgeAt(index),
          openLabel: toText(
            t("playground:cockpit.openKnowledgeSource", `Open ${title}`, {
              title,
            }),
          ),
          removeLabel: toText(
            t("playground:cockpit.removeKnowledgeSource", `Remove ${title}`, {
              title,
            }),
          ),
        };
      }),
      ...ragMediaItems.map((mediaId, index) => ({
        id: `media-${mediaId}`,
        kind: "media" as const,
        label: toText(t("playground:cockpit.media", "Media")),
        title: toText(
          t("playground:cockpit.mediaScopeLabel", "Media item {{id}}", {
            id: mediaId,
          }),
        ),
        detail: toText(
          t(
            "playground:cockpit.selectedForNextMessage",
            "Selected for the next message",
          ),
        ),
        state: "active" as const,
        onOpen: () => openSearchAndContext({ tab: "context" }),
        onRemove: () => removeRagMediaAt(index),
        openLabel: toText(
          t("playground:cockpit.openMediaSource", "Open media item"),
        ),
        removeLabel: toText(
          t("playground:cockpit.removeMediaSource", "Remove media item"),
        ),
      })),
    ] satisfies Array<PlaygroundContextSource | null>
  ).filter(isPlaygroundContextSource);
  const getRuntimeSettingSource = (key: keyof ChatModelSettings) =>
    runtimeSettingSource(key, { activeSettingsScope, scopedSettingsByModelKey, chatLevelKeys, globalSettings });
  const runtimeSettingSummaryItems: Array<RuntimeSettingSummary | null> = [
    typeof temperature === "number"
      ? {
          label: toText(t("playground:cockpit.temperature", "Temperature")),
          value: String(temperature),
          source: getRuntimeSettingSource("temperature"),
        }
      : null,
    typeof topP === "number"
      ? {
          label: toText(t("playground:cockpit.topP", "Top P")),
          value: String(topP),
          source: getRuntimeSettingSource("topP"),
        }
      : null,
    typeof topK === "number"
      ? {
          label: toText(t("playground:cockpit.topK", "Top K")),
          value: String(topK),
          source: getRuntimeSettingSource("topK"),
        }
      : null,
    typeof numCtx === "number"
      ? {
          label: toText(t("playground:cockpit.contextWindow", "Context")),
          value: String(numCtx),
          source: getRuntimeSettingSource("numCtx"),
        }
      : null,
    typeof numPredict === "number"
      ? {
          label: toText(t("playground:cockpit.maxTokens", "Max tokens")),
          value: String(numPredict),
          source: getRuntimeSettingSource("numPredict"),
        }
      : null,
    typeof reasoningEffort === "string" && reasoningEffort.length > 0
      ? {
          label: toText(t("playground:cockpit.reasoning", "Reasoning")),
          value: reasoningEffort,
          source: getRuntimeSettingSource("reasoningEffort"),
        }
      : null,
    typeof seed === "number"
      ? {
          label: toText(t("playground:cockpit.seed", "Seed")),
          value: String(seed),
          source: getRuntimeSettingSource("seed"),
        }
      : null,
    typeof minP === "number"
      ? {
          label: toText(t("playground:cockpit.minP", "Min P")),
          value: String(minP),
          source: getRuntimeSettingSource("minP"),
        }
      : null,
    typeof repeatPenalty === "number"
      ? {
          label: toText(t("playground:cockpit.repeatPenalty", "Repeat penalty")),
          value: String(repeatPenalty),
          source: getRuntimeSettingSource("repeatPenalty"),
        }
      : null,
    typeof repeatLastN === "number"
      ? {
          label: toText(t("playground:cockpit.repeatLastN", "Repeat window")),
          value: String(repeatLastN),
          source: getRuntimeSettingSource("repeatLastN"),
        }
      : null,
    typeof tfsZ === "number"
      ? {
          label: toText(t("playground:cockpit.tfsZ", "TFS Z")),
          value: String(tfsZ),
          source: getRuntimeSettingSource("tfsZ"),
        }
      : null,
    typeof keepAlive === "string" && keepAlive.trim().length > 0
      ? {
          label: toText(t("playground:cockpit.keepAlive", "Keep alive")),
          value: keepAlive.trim(),
          source: getRuntimeSettingSource("keepAlive"),
        }
      : null,
    typeof historyMessageLimit === "number"
      ? {
          label: toText(
            t("playground:cockpit.historyMessageLimit", "History limit"),
          ),
          value: String(historyMessageLimit),
          source: getRuntimeSettingSource("historyMessageLimit"),
        }
      : null,
    jsonMode
      ? {
          label: toText(t("playground:cockpit.jsonMode", "JSON mode")),
          value: toText(t("common:on", "On")),
          source: getRuntimeSettingSource("jsonMode"),
        }
      : null,
    thinking !== undefined
      ? {
          label: toText(t("playground:cockpit.thinking", "Thinking")),
          value: thinking ? toText(t("common:on", "On")) : toText(t("common:off", "Off")),
          source: getRuntimeSettingSource("thinking"),
        }
      : null,
    typeof extraBody === "string" && extraBody.trim().length > 0
      ? {
          label: toText(t("playground:cockpit.extraBody", "Extra body")),
          value: toText(t("playground:cockpit.configured", "Configured")),
          source: getRuntimeSettingSource("extraBody"),
        }
      : null,
  ];
  const runtimeSettingSummaries: RuntimeSettingSummary[] =
    runtimeSettingSummaryItems.filter((item): item is RuntimeSettingSummary =>
      Boolean(item),
    );
  const cockpitToolSummary = buildCockpitMcpSummary({
    hasMcp: mcpHealthState !== "unavailable",
    healthState: mcpHealthState,
    toolsLoading: mcpToolsLoading,
    discoveredCount: discoveredMcpToolCount,
    chatToolCount: chatMcpToolCount,
    toolCounts: mcpToolCounts,
    copy: {
      availableDetail: (chatToolCount, discoveredCount) => {
        const chatToolsLabel =
          chatToolCount === 1
            ? toText(
                t(
                  "playground:cockpit.mcpChatToolsAvailableOne",
                  "1 chat tool available",
                ),
              )
            : toText(
                t(
                  "playground:cockpit.mcpChatToolsAvailableMany",
                  `${chatToolCount} chat tools available`,
                  { count: chatToolCount },
                ),
              );
        if (discoveredCount <= chatToolCount) return chatToolsLabel;
        const discoveredSuffix = toText(
          t(
            "playground:cockpit.mcpDiscoveredSuffix",
            ` (${discoveredCount} discovered)`,
            { count: discoveredCount },
          ),
        );
        return `${chatToolsLabel}${discoveredSuffix}`;
      },
      chatEnabledLabel: toText(
        t("playground:cockpit.mcpChatEnabledLabel", "Chat-enabled"),
      ),
      discoveredLabel: toText(
        t("playground:cockpit.mcpDiscoveredLabel", "Discovered"),
      ),
      emptyDetail: toText(
        t("playground:composer.mcpToolsEmpty", "No model tools available"),
      ),
      executableLabel: toText(
        t("playground:cockpit.mcpExecutableLabel", "Executable"),
      ),
      loadingDetail: toText(
        t("playground:composer.mcpToolsLoading", "Loading tools..."),
      ),
      nameConflictsLabel: toText(
        t("playground:cockpit.mcpNameConflictsLabel", "Name conflicts"),
      ),
      offlineDetail: toText(
        t("playground:composer.mcpToolsUnhealthy", "Model tools are offline"),
      ),
      toolsLabel: toText(t("playground:cockpit.mcpTools", "Model tools")),
      unavailableDetail: toText(
        t("playground:composer.mcpToolsUnavailable", "Model tools unavailable"),
      ),
      unavailableLabel: toText(
        t("playground:composer.mcpUnavailable", "Tools unavailable"),
      ),
      unavailableToolsLabel: toText(
        t(
          "playground:cockpit.mcpUnavailableToolsLabel",
          UNAVAILABLE_DESIGN_STATE_LABEL,
        ),
      ),
      userDisabledLabel: toText(
        t("playground:cockpit.mcpUserDisabledLabel", "User-disabled"),
      ),
    },
  });
  const activeConversationContextSettings =
    (historySettingsMode(serverChatId) === "fork"
      ? historyForkSettings
      : ordinarySettings) ?? null;
  const activeWorldBookIds = React.useMemo(
    () =>
      Array.isArray(
        activeConversationContextSettings?.conversationContext?.world_book_ids,
      )
        ? activeConversationContextSettings.conversationContext.world_book_ids
        : [],
    [activeConversationContextSettings],
  );
  const activeDictionaryIds = React.useMemo(() => {
    const fromContext =
      activeConversationContextSettings?.conversationContext
        ?.chat_dictionary_ids;
    const topLevel = activeConversationContextSettings?.chat_dictionary_ids;
    const combined = [
      ...(Array.isArray(fromContext) ? fromContext : []),
      ...(Array.isArray(topLevel) ? topLevel : []),
    ];
    return Array.from(new Set(combined));
  }, [activeConversationContextSettings]);
  const conversationContextComposition = useConversationContextComposition({
    draftMessage: "",
    selection: {
      chatId: serverChatId ?? undefined,
      characterId: activeCharacterSelection?.id ?? null,
      worldBookIds: activeWorldBookIds,
      dictionaryIds: activeDictionaryIds,
      providerId: providerRouteSummary.selectedProvider ?? undefined,
      modelId: providerRouteSummary.selectedModel ?? undefined,
    },
    enabled:
      Boolean(providerRouteSummary.selectedModel) &&
      !isSavedRoleplayConversation(historySelection),
    debounceMs: 250,
  });
  const compositionPreviewSummary = buildPlaygroundCompositionPreviewSummary({
    promptSummary,
    assistantSummary: cockpitAssistantSummary,
    providerRoute: providerRouteSummary,
    settingSummaries: runtimeSettingSummaries,
    contextSources,
    toolSummary: cockpitToolSummary,
    compositionStatus: conversationContextComposition.status,
    composition: conversationContextComposition.composition,
    modelUsabilityStatus: activeChatModelUsability?.status ?? null,
    modelUsabilityCanSend: activeChatModelUsability?.canSend ?? null,
    modelUsabilityDetail: activeChatModelUsabilityMessage,
    modelUnavailable: characterChatModelUnavailable,
    modelUnavailableDetail: characterChatModelUnavailable
      ? characterChatReadinessCopy?.title ?? null
      : null,
  });
  const openModelSettingsFromCockpit = React.useCallback(() => {
    if (typeof setActiveSettingsScope === "function") {
      setActiveSettingsScope(selectedModelSettingsScope);
    }
    openModelSettings({
      returnFocusSelector: COCKPIT_MODEL_SETTINGS_TRIGGER_SELECTOR,
      settingsScope: selectedModelSettingsScope,
    });
  }, [selectedModelSettingsScope, setActiveSettingsScope]);
  const openServerSettingsFromCockpit = React.useCallback(() => {
    if (requestSettingsNavigation("/settings/tldw")) navigate("/settings/tldw");
  }, [navigate]);
  const openCharacterSelectorFromReadiness = React.useCallback(() => {
    openAssistantSelector({
      tab: "character",
      applyAs: "tracked",
      returnFocusSelector: COCKPIT_ASSISTANT_SELECT_TRIGGER_SELECTOR,
    });
  }, []);
  const retryRouteCharacterRecovery = React.useCallback(() => {
    if (!routeCharacterRecovery) return;
    routeCharacterIntentAppliedRef.current = null;
    routeCharacterIntentInFlightRef.current = null;
    setRouteCharacterRecovery(null);
    setRouteCharacterRetryToken((previous) => previous + 1);
  }, [routeCharacterRecovery]);
  const handleCharacterChatReadinessAction = React.useCallback(
    (action: CharacterChatReadinessAction) => {
      if (action === "choose-character") {
        openCharacterSelectorFromReadiness();
        return;
      }
      if (action === "open-model-settings") {
        if (characterChatReadiness.reason === "explicit-model-provider-required") {
          openModelSelector({ returnFocusSelector: "[data-testid='model-selector']" });
          return;
        }
        openModelSettingsFromCockpit();
        return;
      }
      if (action === "open-server-settings") {
        openServerSettingsFromCockpit();
        return;
      }
      if (action === "retry") {
        void refreshCharacterChatModels();
      }
    },
    [
      openCharacterSelectorFromReadiness,
      characterChatReadiness.reason,
      openModelSettingsFromCockpit,
      refreshCharacterChatModels,
      openServerSettingsFromCockpit,
    ],
  );
  const routeCharacterLoading = Boolean(
    routeCharacterIntentId && !routeCharacterIntentChatId &&
    (pendingRouteCharacter === routeCharacterIntentId ||
      (!routeCharacterRecovery && routeCharacterIntentAppliedRef.current !== routeCharacterIntentId))
  );
  const characterChatSendBlocker = React.useMemo<PlaygroundSendBlocker | null>(
    () => {
      if (characterWorkflowActive && routeCharacterLoading) {
        return {
          active: true,
          disabled: true,
          title: toText(t("playground:characterChatReadiness.loadingDraftRetained", "Loading character. Your draft is retained.")),
          actionLabel: toText(t("playground:characterChatReadiness.loadingCharacter", "Loading character")),
          onAction: () => {},
        };
      }
      if (characterWorkflowActive && routeCharacterRecovery &&
          routeCharacterRecovery.id === routeCharacterIntentId && !routeCharacterIntentChatId) {
        return {
          active: true,
          title: toText(t("playground:characterChatReadiness.reloadDraftRetained", "Reload the selected character before sending. Your draft is retained.")),
          actionLabel: toText(t("playground:characterChatReadiness.retryCharacter", "Retry character")),
          onAction: retryRouteCharacterRecovery,
        };
      }
      return       routeCharacterIntentId && !routeCharacterIntentChatId && routeCharacterIntentAppliedRef.current !== routeCharacterIntentId
        ? { active: true, title: t("playground:characterChatReadiness.routeSetupPending", "Finish character setup before sending."),
          actionLabel: t("playground:characterChatReadiness.character.action", "Choose character"), onAction: openCharacterSelectorFromReadiness }
        : !isSavedRoleplayConversation(historySelection) && characterWorkflowActive &&
      characterChatReadiness.status === "blocked" &&
      characterChatReadiness.missingRequirement === "chat-model" &&
      characterChatReadinessCopy
        ? {
            active: true,
            title: characterChatReadinessCopy.title,
            actionLabel: characterChatReadinessCopy.actionLabel,
            onAction: () =>
              handleCharacterChatReadinessAction(
                characterChatReadiness.recommendedAction ??
                  "open-model-settings",
              ),
          }
        : null;
    },
    [historySelection, characterChatReadiness, characterChatReadinessCopy, characterWorkflowActive, handleCharacterChatReadinessAction, openCharacterSelectorFromReadiness, routeCharacterIntentChatId, routeCharacterIntentId, t, routeCharacterLoading, routeCharacterRecovery, retryRouteCharacterRecovery],
  );
  const openMcpSettingsFromCockpit = React.useCallback(() => {
    openMcpSettings({
      returnFocusSelector: COCKPIT_MCP_SETTINGS_TRIGGER_SELECTOR,
    });
  }, []);
  const statusContextSummary = [
    hasPromptContext ? promptSummary.label : null,
    webSearch
      ? toText(t("playground:cockpit.webSearchOn", "Web search on"))
      : null,
    contextFileCount > 0
      ? contextFileCount === 1
        ? toText(t("playground:cockpit.contextFilesCountOne", "1 file"))
        : toText(
            t(
              "playground:cockpit.contextFilesCountMany",
              `${contextFileCount} files`,
              { count: contextFileCount },
            ),
          )
      : null,
    selectedKnowledgeCount > 0
      ? selectedKnowledgeCount === 1
        ? toText(
            t(
              "playground:cockpit.contextKnowledgeCountOne",
              "1 knowledge item",
            ),
          )
        : toText(
            t(
              "playground:cockpit.contextKnowledgeCountMany",
              `${selectedKnowledgeCount} knowledge items`,
              { count: selectedKnowledgeCount },
            ),
          )
      : null,
    ragMediaIdCount > 0
      ? ragMediaIdCount === 1
        ? toText(t("playground:cockpit.contextMediaCountOne", "1 media item"))
        : toText(
            t(
              "playground:cockpit.contextMediaCountMany",
              `${ragMediaIdCount} media items`,
              { count: ragMediaIdCount },
            ),
          )
      : null,
  ].filter((item): item is string => Boolean(item));
  const cockpitMessageCount = getCockpitMessageCount(messages, history);
  const characterSessionsPanel = characterWorkflowActive ? (
    <CharacterChatSessionsPanel
      activeCharacterId={activeCharacterSelection?.id ?? null}
      activeCharacterName={activeCharacterModeLabel}
      activeServerChatId={serverChatId}
    />
  ) : null;
  const cockpitLeftRail = (
    <PlaygroundContextRail
      hasContext={hasChatContext}
      contextSummary={contextSummary}
      contextSources={contextSources}
      sessionLabel={sessionLabel}
      sessionTitle={sessionSummary.title}
      sessionStatus={sessionSummary.status}
      sessionStatusLabel={sessionSummary.statusLabel}
      sessionDetail={sessionSummary.detail}
      sessionError={sessionSummary.error}
      historyLinked={Boolean(historyId)}
      temporaryChat={temporaryChat}
      temporaryChatLocked={(temporaryChat && history.length > 0) || isFireFoxPrivateMode}
      temporaryChatLockedReason={
        isFireFoxPrivateMode
          ? toText(
              t(
                "playground:composer.privateModeLocked",
                "Temporary chat stays on in private browsing.",
              ),
            )
          : temporaryChat && history.length > 0
            ? toText(
                t(
                  "playground:composer.privateChatLockedBody",
                  "Start a new chat to switch back to saved history.",
                ),
              )
            : null
      }
      onToggleTemporaryChat={setTemporaryChatFromCockpit}
      contextCounts={{
        files: contextFileCount,
        knowledge: selectedKnowledgeCount,
        media: ragMediaIdCount,
        research: attachedResearchContext ? 1 : 0,
      }}
      promptSummary={promptSummary}
      promptSelectControl={
        <button
          type="button"
          className="inline-flex min-h-11 sm:min-h-8 sm:[@media(pointer:coarse)]:min-h-11 items-center rounded-lg border border-border bg-surface2 px-2.5 py-1 text-xs font-medium text-text hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          data-cockpit-prompt-select-trigger
          aria-label={toText(
            t("playground:cockpit.selectPrompt", "Edit instructions"),
          )}
          onClick={openInstructionsFromCockpit}
        >
          {toText(t("playground:cockpit.selectPrompt", "Edit instructions"))}
        </button>
      }
      assistantControl={
        <PlaygroundAssistantContext
          assistantSummary={cockpitAssistantSummary}
          onOpenAssistantSelect={openAssistantSelectorFromCockpit}
          onClearAssistant={clearAssistantFromCockpit}
          onInspectAssistant={inspectAssistantFromCockpit}
          onOpenSceneDirector={openActorSettings}
        />
      }
      characterSessionsPanel={characterSessionsPanel}
      onClearPrompt={clearPromptContextFromCockpit}
      onOpenSearchContext={() => openSearchAndContext({ tab: "search" })}
      onClearFiles={() => setContextFiles([])}
      onClearKnowledge={() => setSelectedKnowledge(null)}
      onClearMedia={() => setRagMediaIds(null)}
      onClearResearch={handleRemoveAttachedResearchContext}
      compositionPreviewSummary={compositionPreviewSummary}
      setupRecoveryMode={setupRecoveryMode}
    />
  );
  const cockpitRightRail = (
    <PlaygroundRuntimeInspector
      streaming={streaming}
      selectedProvider={providerRouteSummary.selectedProvider}
      selectedModel={providerRouteSummary.selectedModel}
      providerRouteLabel={providerRouteSummary.providerRouteLabel}
      modelUsabilityStatus={activeChatModelUsability?.status ?? null}
      modelUsabilityCanSend={activeChatModelUsability?.canSend ?? null}
      modelUsabilityDetail={activeChatModelUsabilityMessage}
      runtimeStatus={
        serverReadinessState === "blocked"
          ? "error"
          : streaming
            ? "streaming"
            : activeChatModelUsability?.status === "loading"
              ? "loading"
            : activeChatModelUsabilityBlocks
              ? "error"
              : serverReadinessState === "degraded"
                ? "degraded"
                : "ready"
      }
      runtimeStatusDetail={
        serverReadinessState === "blocked"
          ? runtimeStatusDetail
          : activeChatModelUsabilityBlocks
            ? activeChatModelUsabilityMessage ?? runtimeStatusDetail
            : characterChatReadinessCopy?.title ?? runtimeStatusDetail
      }
      onOpenModelSettings={openModelSettingsFromCockpit}
      messageCount={cockpitMessageCount}
      threadSearchOpen={threadSearchOpen}
      canStopStreaming={streaming}
      onStopStreaming={stopStreamingFromUi}
      canRegenerate={canRegenerateLastResponse}
      onRegenerate={() => regenerateLastMessage()}
      regenerateUnavailableReason={
        selectedHistoryBlocksRegeneration && latestAssistantMessage
          ? savedReplyRegenerateUnavailableReason(
              savedReplyRegenerateBlock,
              (key, fallback) => toText(t(key, fallback)),
            )
          : null
      }
      emptyAssistantResponse={emptyAssistantResponse}
      emptyAssistantResponseRouteLabel={emptyAssistantResponseRouteLabel}
      settingSummaries={runtimeSettingSummaries}
      toolChoice={toolChoice as RuntimeToolChoice}
      onToolChoiceChange={(nextChoice) => setToolChoice(nextChoice)}
      onOpenMcpSettings={openMcpSettingsFromCockpit}
      toolSummary={cockpitToolSummary}
      setupRecoveryMode={setupRecoveryMode}
    />
  );
  const nonLatestBranchState = React.useMemo(() => {
    if (historySelection?.capture?.status !== "captured") {
      return { isNonLatest: false, latestTipId: null as string | null };
    }
    return isViewingNonLatestHistoryTip(
      historySelection.capture.snapshot.nodes,
      historySelection.capture.view.cursor,
    );
  }, [historySelection?.capture]);

  const handleSaveSelectionToNote = React.useCallback(
    async (payload: TranscriptSelectionPayload) => {
      try {
        await tldwClient.initialize().catch(() => null);
        if (serverChatId && payload.serverMessageId) {
          await tldwClient.saveChatKnowledge({
            conversation_id: serverChatId,
            message_id: payload.serverMessageId,
            snippet: payload.excerpt,
          });
        } else {
          const titleSnippet = payload.excerpt.replace(/\s+/g, " ").trim();
          const title =
            titleSnippet.length > 64
              ? `${titleSnippet.slice(0, 61)}…`
              : titleSnippet ||
                toText(t("playground:selection.noteTitle", "Chat excerpt"));
          await tldwClient.createNote(payload.excerpt, {
            title,
            conversation_id: serverChatId ?? stableHistoryId ?? undefined,
            message_id: payload.messageId ?? undefined,
            metadata: {
              conversation_id: serverChatId ?? stableHistoryId ?? null,
              message_id: payload.messageId ?? null,
              revision:
                historySelection?.capture?.status === "captured"
                  ? historySelection.capture.snapshot.fences.history
                  : null,
              excerpt: payload.excerpt,
            },
          });
        }
        notificationApi.success?.({
          message: toText(t("playground:selection.savedNoteTitle", "Saved to Notes")),
          description: toText(
            t(
              "playground:selection.savedNoteDescription",
              "The selected excerpt was saved with conversation provenance.",
            ),
          ),
        });
      } catch (error) {
        notificationApi.error({
          message: toText(t("common:error.label", "Error")),
          description: describeChatReplySaveError(error, t, "notes"),
        });
      }
    },
    [
      historySelection?.capture,
      notificationApi,
      serverChatId,
      stableHistoryId,
      t,
    ],
  );

  const handleAskSideChat = React.useCallback(
    (payload: TranscriptSelectionPayload) => {
      setSideChatSeed(payload);
      handleWorkbenchTabChange("side-chat");
    },
    [handleWorkbenchTabChange],
  );

  const handleDiscardSideChat = React.useCallback(() => {
    setSideChatSeed(null);
    if (normalizedWorkbenchTab === "side-chat") {
      handleWorkbenchTabChange(null);
    }
  }, [handleWorkbenchTabChange, normalizedWorkbenchTab]);

  const inspectorContextCapacity = React.useMemo<InspectorContextCapacity>(() => {
    const systemPromptChars =
      typeof systemPrompt === "string" ? systemPrompt.trim().length : 0;
    const messageChars = (messages || []).reduce(
      (sum, msg) => sum + String(msg?.message || "").length,
      0,
    );
    const estimatedConversationTokens = Math.ceil(
      (systemPromptChars + messageChars) / 4,
    );
    if (typeof numCtx === "number" && Number.isFinite(numCtx) && numCtx > 0) {
      return {
        maxTokens: numCtx,
        source: "num_ctx_override",
        estimatedConversationTokens,
      };
    }
    const modelId = String(selectedModel || "").trim();
    const matchedModel = Array.isArray(readinessChatModels)
      ? (readinessChatModels as any[]).find(
          (item) =>
            String(item?.model || item?.id || item?.name || "").trim() ===
            modelId,
        )
      : null;
    const rawMetaLength =
      matchedModel?.context_length ??
      matchedModel?.contextLength ??
      matchedModel?.details?.context_length ??
      matchedModel?.details?.contextLength;
    const numericMetaLength =
      typeof rawMetaLength === "number" &&
      Number.isFinite(rawMetaLength) &&
      rawMetaLength > 0
        ? rawMetaLength
        : null;
    if (numericMetaLength) {
      return {
        maxTokens: numericMetaLength,
        source: "model_metadata",
        estimatedConversationTokens,
      };
    }
    return {
      maxTokens: 32768,
      source: "fallback_32k",
      estimatedConversationTokens,
    };
  }, [messages, numCtx, readinessChatModels, selectedModel, systemPrompt]);

  return (
    <div
      {...dropHandlers}
      data-is-dragging={dragging}
      className="relative flex h-full min-h-0 w-full flex-col items-center bg-bg text-text data-[is-dragging=true]:bg-surface2"
      style={{
        "--chat-message-opacity": String(chatMessageOpacityAlpha),
        "--chat-character-image-opacity": String(
          chatCharacterImageOpacityAlpha,
        ),
        ...(chatBackgroundImage
          ? {
              backgroundImage: `url(${chatBackgroundImage})`,
              backgroundSize: "cover",
              backgroundPosition: "center",
              backgroundRepeat: "no-repeat",
            }
          : {}),
      } as React.CSSProperties}
    >
      {/* Keep themed background images visible while preserving text contrast. */}
      {chatBackgroundImage && (
        <div
          className="pointer-events-none absolute inset-0 backdrop-blur-[1px]"
          style={{
            backgroundColor: `rgb(var(--color-bg) / ${chatWindowOpacityAlpha})`,
          }}
        />
      )}

      {dragging && (
        <div className="pointer-events-none absolute inset-0 z-30 flex flex-col items-center justify-center">
          <div className="rounded-2xl border border-dashed border-border bg-elevated px-6 py-4 text-center text-sm font-medium text-text shadow-card">
            {t(
              "playground:drop.hint",
              "Drop files to attach them to your message",
            )}
          </div>
        </div>
      )}

      {dropFeedback && (
        <div className="pointer-events-none absolute top-4 left-0 right-0 z-30 flex justify-center px-4">
          <div
            role="status"
            aria-live="polite"
            className={`max-w-lg rounded-full px-4 py-2 text-sm shadow-lg backdrop-blur-sm ${
              dropFeedback.type === "warning"
                  ? "border border-warn bg-warn/10 text-warn"
                  : "border border-border bg-elevated text-text"
            }`}
          >
            {dropFeedback.message}
          </div>
        </div>
      )}

      {exitFocusPillVisible && (
        <button
          type="button"
          data-testid="playground-chat-layout-mode-trigger"
          aria-label={exitFocusLabel}
          aria-pressed={focusModeActive}
          title={exitFocusLabel}
          onClick={() => handleChatLayoutModeChange("cockpit")}
          className="fixed right-3 top-3 z-50 inline-flex min-h-11 sm:min-h-10 sm:[@media(pointer:coarse)]:min-h-11 items-center gap-2 rounded-lg border border-border bg-surface/95 px-3 py-1.5 text-xs font-semibold text-text shadow-lg backdrop-blur transition hover:bg-surface2 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus sm:right-4 sm:top-4"
        >
          <Minimize2 className="h-3.5 w-3.5" aria-hidden="true" />
          <span>{exitFocusLabel}</span>
        </button>
      )}

      <div className="relative z-10 flex h-full min-h-0 w-full">
        <PlaygroundCockpitShell
          chatRegionId={chatRegionId}
          workbenchOpen={normalizedWorkbenchTab !== null}
          mode={normalizedChatLayoutMode}
          activeSurface={isDesktopViewport ? "desktop" : "mobile"}
          themedBackdrop={Boolean(chatBackgroundImage)}
          leftRailVisible={normalizedCockpitContextRailVisible}
          rightRailVisible={normalizedCockpitRuntimeRailVisible}
          onLeftRailVisibleChange={handleLeftRailVisibleChange}
          onRightRailVisibleChange={handleRightRailVisibleChange}
          mobilePanel={mobileCockpitPanel}
          onMobilePanelChange={setMobileCockpitPanel}
          leftRail={cockpitLeftRail}
          rightRail={cockpitRightRail}
          overlayBottomInset={composerDockHeight}
          hideEdgeRestoreTabs={
            !normalizedCockpitContextRailVisible &&
            !normalizedCockpitRuntimeRailVisible
          }
          hideMobileRailBar={
            !normalizedCockpitContextRailVisible &&
            !normalizedCockpitRuntimeRailVisible &&
            !mobileCockpitPanel
          }
        >
          <div
            data-testid="playground-chat-shell"
            className="flex h-full min-h-0 min-w-0 flex-1 flex-col"
          >
            {focusModeActive && isMobileViewport && (
              <PlaygroundFocusBar
                exitFocusLabel={exitFocusLabel}
                onExitFocus={() => handleChatLayoutModeChange("cockpit")}
              />
            )}
            {!focusModeActive && parentMeta?.parentHistoryId && (
              <div className="flex w-full justify-center px-5 pt-2">
                <div className="inline-flex flex-wrap items-center justify-center gap-2">
                  <button
                    type="button"
                    className="inline-flex min-h-8 items-center gap-2 rounded-lg border border-primary bg-surface2 px-3 py-1 text-control [@media(pointer:coarse)]:min-h-11 font-medium text-primaryStrong hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    title={t(
                      "playground:composer.compareBreadcrumb",
                      "Back to comparison chat",
                    )}
                    onClick={() => {
                      window.dispatchEvent(
                        new CustomEvent("tldw:open-history", {
                          detail: { historyId: parentMeta.parentHistoryId },
                        }),
                      );
                    }}
                  >
                    <span aria-hidden="true">←</span>
                    <span>
                      {t(
                        "playground:composer.compareBreadcrumb",
                        "Back to comparison chat",
                      )}
                    </span>
                  </button>
                  {branchForkPointLabel && (
                    <span
                      data-testid="playground-branch-fork-point"
                      className="inline-flex items-center rounded-full border border-border bg-surface2 px-2 py-0.5 text-caption text-text-muted"
                    >
                      {branchForkPointLabel}
                    </span>
                  )}
                  {branchDepthLabel && (
                    <span
                      data-testid="playground-branch-depth"
                      className="inline-flex items-center rounded-full border border-border bg-surface2 px-2 py-0.5 text-caption text-text-muted"
                    >
                      {branchDepthLabel}
                    </span>
                  )}
                </div>
              </div>
            )}
            {!focusModeActive && (
              <div className="border-b border-border/60 px-2 py-1 sm:px-4 [@media(max-height:320px)]:py-0">
              <div
                role="group"
                aria-label={toText(t("playground:regions.viewToolbar", "Chat view"))}
                className={`mx-auto flex min-h-11 w-full ${chatContentWidthClassName} flex-wrap items-center justify-between gap-2 text-caption text-text-muted`}
              >
                <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                  <MessageViewSelect value={messageView} onChange={setMessageView} />
                  <span
                    data-testid="playground-active-chat-mode"
                    className={`hidden max-w-full shrink-0 whitespace-nowrap items-center rounded-full border px-2 py-0.5 font-medium xl:inline-flex ${
                      characterWorkflowActive
                        ? "border-primary/40 bg-primary/10 text-primaryStrong"
                        : "border-transparent text-text-muted"
                    }`}
                  >
                    {characterWorkflowActive
                      ? toText(
                          t(
                            "playground:characterChat.modeLabel",
                            "Character Chat",
                          ),
                        )
                      : toText(
                          t("playground:regions.standardChat", "Standard chat"),
                        )}
                    {characterWorkflowActive && activeCharacterModeLabel ? (
                      <span className="ml-1 max-w-[14rem] truncate text-text">
                        {activeCharacterModeLabel}
                      </span>
                    ) : null}
                  </span>
                  {nonLatestBranchState.isNonLatest &&
                    nonLatestBranchState.latestTipId && (
                      <span
                        data-testid="playground-non-latest-branch-pill"
                        className="inline-flex max-w-full flex-wrap items-center gap-1.5 rounded-lg border border-border bg-surface2 px-2 py-0.5 text-caption text-text-muted"
                      >
                        <span>
                          {t(
                            "playground:branch.earlierBranch",
                            "Viewing earlier branch",
                          )}
                        </span>
                        <button
                          type="button"
                          data-testid="playground-return-to-latest-branch"
                          onClick={() => {
                            if (!nonLatestBranchState.latestTipId) return;
                            void historySelection.choose({
                              kind: "after_message",
                              message_id: nonLatestBranchState.latestTipId,
                            });
                          }}
                          className="min-h-7 rounded-lg text-control font-medium text-primaryStrong underline hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus [@media(pointer:coarse)]:min-h-11"
                        >
                          {t(
                            "playground:branch.returnToLatest",
                            "Return to latest",
                          )}
                        </button>
                      </span>
                    )}
                </div>
                <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    data-testid="playground-chat-layout-mode-trigger"
                    aria-label={chatLayoutToggleLabel}
                    aria-pressed={focusModeActive}
                    onClick={() => handleChatLayoutModeChange(nextChatLayoutMode)}
                    title={chatLayoutToggleLabel}
                    className="inline-flex min-h-11 min-w-11 items-center justify-center gap-1.5 rounded-lg px-2 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    <Maximize2 className="h-3 w-3" aria-hidden="true" />
                    <span className="hidden sm:inline">
                      {chatLayoutToggleText}
                    </span>
                  </button>
                  <button
                    type="button"
                    data-testid="playground-thread-search-trigger"
                    onClick={threadSearchOpen ? closeThreadSearch : openThreadSearch}
                    aria-label={t("playground:search.open", "Search this chat") as string}
                    aria-expanded={threadSearchOpen}
                    title={
                      t("playground:search.openWithShortcut", "Search this chat ({{shortcut}})", {
                        shortcut: formatShortcut({ key: "f", modifiers: [getPlatformModifier()] }),
                      } as any) as string
                    }
                    className="inline-flex min-h-11 min-w-11 items-center justify-center rounded-lg px-2 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    <Search className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    data-testid="playground-shortcuts-help-trigger"
                    onClick={() => window.dispatchEvent(new CustomEvent("tldw:open-shortcuts-modal"))}
                    aria-label={t("common:shortcuts.showKeyboardShortcuts", "Show keyboard shortcuts")}
                    title={
                      t(
                        "playground:shortcuts.openKeyboardHelp",
                        "Open keyboard shortcuts (?)",
                      ) as string
                    }
                    className="inline-flex min-h-11 min-w-11 items-center justify-center rounded-lg px-2 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    <Keyboard className="h-3.5 w-3.5" aria-hidden="true" />
                    <span className="sr-only">
                      {t("common:shortcuts.showKeyboardShortcuts", "Show keyboard shortcuts")}
                    </span>
                  </button>
                  <button
                    ref={inspectTriggerRef}
                    type="button"
                    data-testid="playground-workbench-inspect-trigger"
                    aria-pressed={normalizedWorkbenchTab === "inspect"}
                    onClick={() =>
                      handleWorkbenchTabChange(
                        normalizedWorkbenchTab === "inspect" ? null : "inspect",
                      )
                    }
                    title={
                      t("playground:workbench.inspectShortcut", "Inspect conversation ({{shortcut}})", {
                        shortcut: formatShortcut({ key: "i", modifiers: [getPlatformModifier()] }),
                      } as any) as string
                    }
                    className={`inline-flex min-h-11 min-w-11 items-center justify-center gap-1.5 rounded-lg px-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                      normalizedWorkbenchTab === "inspect"
                        ? "bg-surface2 text-text font-medium"
                        : "text-text-muted hover:bg-surface2 hover:text-text"
                    }`}
                  >
                    <PanelRight className="h-3.5 w-3.5" aria-hidden="true" />
                    <span className="hidden sm:inline">
                      {t("playground:workbench.inspect", "Inspect")}
                    </span>
                    {(serverReadinessState === "blocked" ||
                      serverReadinessState === "degraded" ||
                      activeChatModelUsabilityBlocks) && (
                      <span
                        aria-hidden="true"
                        className={`h-1.5 w-1.5 rounded-full ${
                          serverReadinessState === "degraded"
                            ? "bg-warn"
                            : "bg-danger"
                        }`}
                      />
                    )}
                  </button>
                  {(hasActiveSideChat || normalizedWorkbenchTab === "side-chat") && (
                    <button
                      ref={sideChatTriggerRef}
                      type="button"
                      data-testid="playground-workbench-sidechat-trigger"
                      aria-pressed={normalizedWorkbenchTab === "side-chat"}
                      onClick={() =>
                        handleWorkbenchTabChange(
                          normalizedWorkbenchTab === "side-chat"
                            ? null
                            : "side-chat",
                        )
                      }
                      title={t("playground:workbench.sideChat", "Side-Chat") as string}
                      className={`inline-flex min-h-11 min-w-11 items-center justify-center gap-1.5 rounded-lg px-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                        normalizedWorkbenchTab === "side-chat"
                          ? "bg-surface2 text-text font-medium"
                          : "text-text-muted hover:bg-surface2 hover:text-text"
                      }`}
                    >
                      <MessageSquareQuote className="h-3.5 w-3.5" aria-hidden="true" />
                      <span className="hidden sm:inline">
                        {t("playground:workbench.sideChat", "Side-Chat")}
                      </span>
                    </button>
                  )}
                  <button
                    ref={artifactsTriggerRef}
                    type="button"
                    data-testid="playground-artifacts-trigger"
                    disabled={!activeArtifact && !artifactsOpen}
                    onClick={() => {
                      if (artifactsOpen || normalizedWorkbenchTab === "canvas") {
                        handleWorkbenchTabChange(null);
                        return;
                      }
                      if (!activeArtifact) {
                        return;
                      }
                      handleWorkbenchTabChange("canvas");
                    }}
                    aria-pressed={artifactsOpen || normalizedWorkbenchTab === "canvas"}
                    title={!activeArtifact && !artifactsOpen
                      ? toText(t("playground:regions.noArtifactsYet", "No artifacts yet"))
                      : artifactBadgeLabel as string}
                    className={`${
                      !activeArtifact && !artifactsOpen
                        ? "hidden sm:inline-flex"
                        : "inline-flex"
                    } min-h-11 max-w-full flex-wrap items-center gap-1.5 rounded-lg px-2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                      !activeArtifact && !artifactsOpen
                        ? "cursor-not-allowed text-text-muted opacity-55"
                        : "text-text-muted hover:bg-surface2 hover:text-text"
                    }`}
                  >
                    <PanelRightOpen className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{t("playground:regions.artifactsShort", "Artifacts")}</span>
                    {artifactUnreadCount > 0 && (
                      <span
                        data-testid="playground-artifacts-unread"
                        className="rounded-full bg-primary px-1.5 py-0.5 text-caption font-semibold text-primary-foreground"
                      >
                        {toText(
                          t(
                            "playground:regions.artifactsNew",
                            "New {{count}}",
                            {
                              count: artifactUnreadCount,
                            } as any,
                          ),
                        )}
                      </span>
                    )}
                    {artifactPinnedCount > 0 && (
                      <span
                        data-testid="playground-artifacts-pinned"
                        className="rounded-full border border-border bg-surface px-1.5 py-0.5 text-caption font-medium text-text-subtle"
                      >
                        {toText(
                          t(
                            "playground:regions.artifactsPinned",
                            "Pinned {{count}}",
                            {
                              count: artifactPinnedCount,
                            } as any,
                          ),
                        )}
                      </span>
                    )}
                    {artifactHistoryCount > 0 && (
                      <span
                        data-testid="playground-artifacts-count"
                        className="rounded-full border border-border bg-surface px-1.5 py-0.5 text-caption text-text-subtle"
                      >
                        {toText(
                          t(
                            "playground:regions.artifactsCount",
                            "{{count}} total",
                            {
                              count: artifactHistoryCount,
                            } as any,
                          ),
                        )}
                      </span>
                    )}
                  </button>
                </div>
              </div>
              {threadSearchOpen && (
                <div
                  className={`mx-auto mt-1 flex w-full ${chatContentWidthClassName} flex-wrap items-center gap-2 rounded-md border border-border bg-surface2 px-2 py-1`}
                >
                  <div className="relative min-w-0 flex-1 basis-[200px]">
                    <Search
                      className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-text-subtle"
                      aria-hidden="true"
                    />
                    <input
                      ref={threadSearchInputRef}
                      {...threadSearchInput}
                      aria-label={t(
                        "playground:search.placeholder",
                        "Search messages in this chat",
                      ) as string}
                      onKeyDown={(event) => {
                        if (event.key === "Enter") {
                          event.preventDefault();
                          stepThreadSearchMatch(event.shiftKey ? -1 : 1);
                        }
                      }}
                      placeholder={t(
                        "playground:search.placeholder",
                        "Search messages in this chat",
                      )}
                      className="min-h-11 w-full rounded-lg border border-border bg-surface pl-7 pr-2 text-control text-text placeholder:text-text-subtle focus:outline-none focus-visible:ring-2 focus-visible:ring-focus sm:h-8 sm:min-h-8"
                    />
                  </div>
                  <span
                    className="rounded-full border border-border bg-surface px-2 py-0.5 text-caption text-text-subtle"
                    aria-live="polite"
                  >
                    {threadSearchMatches.length > 0
                      ? toText(
                          t(
                            "playground:search.matchCount",
                            "{{current}} / {{total}}",
                            {
                              current: Math.min(
                                threadSearchActiveIndex + 1,
                                threadSearchMatches.length,
                              ),
                              total: threadSearchMatches.length,
                            } as any,
                          ),
                        )
                      : toText(t("playground:search.noMatches", "No matches"))}
                  </span>
                  <button
                    type="button"
                    onClick={() => stepThreadSearchMatch(-1)}
                    disabled={threadSearchMatches.length === 0}
                    className={`min-h-11 rounded-lg border px-2.5 py-0.5 text-control font-medium sm:min-h-7 sm:px-2 [@media(pointer:coarse)]:min-h-11 ${
                      threadSearchMatches.length === 0
                        ? "cursor-not-allowed border-border bg-surface text-text-subtle opacity-60"
                        : "border-border bg-surface text-text hover:bg-surface2"
                    }`}
                  >
                    {t("common:previous", "Previous")}
                  </button>
                  <button
                    type="button"
                    onClick={() => stepThreadSearchMatch(1)}
                    disabled={threadSearchMatches.length === 0}
                    className={`min-h-11 rounded-lg border px-2.5 py-0.5 text-control font-medium sm:min-h-7 sm:px-2 [@media(pointer:coarse)]:min-h-11 ${
                      threadSearchMatches.length === 0
                        ? "cursor-not-allowed border-border bg-surface text-text-subtle opacity-60"
                        : "border-border bg-surface text-text hover:bg-surface2"
                    }`}
                  >
                    {t("common:next", "Next")}
                  </button>
                  <button
                    type="button"
                    onClick={closeThreadSearch}
                    title={t("common:close", "Close") as string}
                    className="inline-flex min-h-11 items-center rounded-lg border border-border bg-surface px-2.5 py-0.5 text-control font-medium text-text hover:bg-surface2 sm:min-h-7 sm:px-2 [@media(pointer:coarse)]:min-h-11"
                  >
                    <X className="mr-1 h-3 w-3" aria-hidden="true" />
                    {t("common:close", "Close")}
                  </button>
                </div>
              )}
              {compactFeatureNoticeVisible && (
                <div
                  data-testid="playground-mobile-parity-notice"
                  className={`mx-auto mt-1 w-full ${chatContentWidthClassName} rounded-md border border-warn/30 bg-warn/10 px-2 py-1 text-caption text-warn`}
                >
                  {t(
                    "playground:regions.compactFeatureNotice",
                    "Limited on this device: compare and branch workflows use compact controls. Use full-chat opens from model cards for detailed review.",
                  )}
                </div>
              )}
              {characterWorkflowActive ? (
                <CharacterChatReadinessPanel
                  readiness={characterChatReadiness}
                  characterName={activeCharacterModeLabel}
                  missingCharacter={routeCharacterRecovery}
                  onAction={handleCharacterChatReadinessAction}
                  onChooseCharacter={openCharacterSelectorFromReadiness}
                  onRetryMissingCharacter={retryRouteCharacterRecovery}
                />
              ) : null}
            </div>
            )}
            {/* The message log is inside PlaygroundChat (AX-11); the announcer says when a reply finished. */}
            <ChatReplyAnnouncerProvider>
              <div
                ref={containerRef}
                data-testid={
                  stickyChatInput ? "playground-chat-transcript" : undefined
                }
                className={`custom-scrollbar flex-1 min-h-[20%] w-full overflow-x-hidden overflow-y-auto px-2 sm:px-4 [@media(max-height:500px)]:min-h-[min(42dvh,max(100px,45%))] ${
                  exitFocusPillVisible ? "pt-14 scroll-pt-14" : ""
                }`}
              >
                <div className={`mx-auto w-full ${chatContentWidthClassName} pb-6`}>
                  <ChatErrorBoundary>
                    <HistorySelectionReview selection={historySelection} hideRecovery={hideKeptHistoryTurn} getRetryContext={getRecoveryRetryContext} onRetryRecovery={retryRecoveredHistoryTurn} getSavedQuestionReview={!compareActive ? getSavedQuestionReview : undefined} onRetrySavedQuestion={!compareActive ? retrySavedQuestion : undefined} onBind={() => void historySelection.bindUnavailableConversation()} />
                    <PlaygroundChat
                      messageView={messageView}
                      scrollParentRef={containerRef}
                      navigationRef={chatTimelineRef}
                      onNavigateTranscript={pauseAutoScroll}
                      showStarterDeck={showStarterDeck}
                      searchQuery={threadSearchHighlightQuery(threadSearchOpen, threadSearchQuery)}
                      matchedMessageIndices={threadSearchMatchSet}
                      activeSearchMessageIndex={threadSearchActiveMessageIndex}
                      onAttachResearchContext={handleAttachResearchContext}
                      onPrepareResearchFollowUp={handlePrepareResearchFollowUp}
                      returnedResearchRunId={pendingReturnedResearchRunId}
                      compactionBoundary={activeCompactionBoundary}
                      onClearCompactionBoundary={() => {
                        setLocalCompactionBoundary(null);
                        void updateOrdinarySettings({ compactionBoundary: null }).catch(
                          () => undefined
                        );
                      }}
                      onDismissReturnedResearchRun={() => {
                        if (!pendingReturnedResearchRunId) {
                          return;
                        }
                        setDismissedReturnedResearchRunId(
                          pendingReturnedResearchRunId,
                        );
                        setPendingReturnedResearchRunId(null);
                      }}
                    />
                  </ChatErrorBoundary>
                </div>
              </div>
              <TranscriptSelectionPill
                containerRef={containerRef}
                disabled={focusModeActive}
                onSaveToNote={handleSaveSelectionToNote}
                onAskSideChat={handleAskSideChat}
                onAnnotate={(payload) => {
                  setAnnotationSeed(payload);
                  setAnnotationsDrawerOpen(true);
                }}
              />
            </ChatReplyAnnouncerProvider>
            <div
              ref={composerDockRef}
              data-testid={
                stickyChatInput
                  ? "playground-chat-composer-dock"
                  : "playground-chat-composer-region"
              }
              className={`relative flex max-h-[60%] min-h-0 w-full shrink flex-col [@media(max-height:500px)]:min-h-[4.5rem] [@media(max-height:320px)]:!min-h-[3.75rem] ${
                stickyChatInput
                  ? "sticky bottom-0 z-20 border-t border-border bg-surface/95 backdrop-blur"
                  : ""
              }`}
            >
              {!isAutoScrollToBottom && messages.length > 0 && (
                <ScrollToLatestButton
                  onClick={() => autoScrollToBottom()}
                  replyInProgress={streaming}
                  hasUnseenMessages={hasUnseenMessages}
                  className="absolute -top-12 right-4"
                />
              )}
              <div
                ref={composerDockScrollRef}
                className="min-h-0 overflow-y-auto overscroll-contain"
              >
                {chatToolReadFailed && (
                  <div role="alert" className="px-4 py-2 text-sm text-text">
                    {t("playground:chatToolsReadFailed", {
                      defaultValue: "Chat could not load this chat’s instructions and tool settings. Check them before sending. Changes won’t be saved until you reopen the chat.",
                    })}
                  </div>
                )}
                <PlaygroundForm
                  connectionSetupInTimeline={showStarterDeck && !characterWorkflowActive}
                  onCharacterRouteApplyReady={onCharacterRouteApplyReady}
                  droppedFiles={droppedFiles}
                  onDroppedFilesProcessed={onDropComplete}
                  stickyDockEnabled={stickyChatInput}
                  mobileCockpitModeActive={mobileCockpitComposerConstrained}
                  forceWideMode={cockpitRailCollapsedWideContent}
                  onComposerLayoutChange={
                    stickyChatInput ? handleComposerLayoutChange : undefined
                  }
                  attachedResearchContext={attachedResearchContext}
                  attachedResearchContextBaseline={attachedResearchContextBaseline}
                  attachedResearchContextPinned={attachedResearchContextPinned}
                  attachedResearchContextHistory={attachedResearchContextHistory}
                  onApplyAttachedResearchContext={handleApplyAttachedResearchContext}
                  onResetAttachedResearchContext={handleResetAttachedResearchContext}
                  onRemoveAttachedResearchContext={handleRemoveAttachedResearchContext}
                  onPinAttachedResearchContext={handlePinAttachedResearchContext}
                  onPinAttachedResearchContextHistory={
                    handlePinAttachedResearchContextHistory
                  }
                  onUnpinAttachedResearchContext={handleUnpinAttachedResearchContext}
                  onRestorePinnedResearchContext={handleRestorePinnedResearchContext}
                  onPrepareResearchFollowUp={handlePrepareResearchFollowUp}
                  onSelectAttachedResearchContextHistory={
                    handleSelectAttachedResearchContextHistory
                  }
                  onDraftPresenceChange={handleComposerDraftPresenceChange}
                  characterWorkflowActive={characterWorkflowActive}
                  characterChatSendBlocker={characterChatSendBlocker}
                  characterChatModelUsability={activeChatModelUsability}
                  characterChatModelUsabilityLabel={activeChatModelSelectorLabel}
                  characterChatModelUsabilityTitle={activeChatModelSelectorTitle}
                />
              </div>
            </div>
          </div>
        </PlaygroundCockpitShell>
        {!focusModeActive && (
          <PlaygroundWorkbenchSlot
            chatRegionId={chatRegionId}
            activeTab={normalizedWorkbenchTab}
            onTabChange={handleWorkbenchTabChange}
            widthMode={workbenchWidth === "wide" ? "wide" : "standard"}
            onWidthModeChange={(nextWidth) => void setWorkbenchWidth(nextWidth)}
            isDesktopViewport={isDesktopViewport}
            hasCanvas={Boolean(activeArtifact) || artifactHistoryCount > 0}
            hasSideChat={hasActiveSideChat}
            hasAgentWorkbench={hasAgentWorkbench}
            changesCount={agentChangesCount}
            runningTerminalCount={agentRunningTerminalCount}
            runningFleetCount={agentRunningFleetCount}
            inspectAttentionDot={
              serverReadinessState === "blocked" ||
              serverReadinessState === "degraded" ||
              activeChatModelUsabilityBlocks
            }
            canvasUnreadCount={artifactUnreadCount}
            onReturnFocus={handleWorkbenchReturnFocus}
            inspectContent={
              <PlaygroundConversationInspector
                contextContent={cockpitLeftRail}
                personalContextContent={
                  <div className="space-y-3">
                    {hasAgentWorkbench ? (
                      <ConnectedWorkspaceBindingBar
                        sessionKey={serverChatId || stableHistoryId || "chat-session"}
                      />
                    ) : null}
                    <PlaygroundInspectorContextAddons
                      active={normalizedWorkbenchTab === "inspect"}
                      onApplyStagedMediaIds={(mediaIds) => {
                        if (mediaIds.length > 0) {
                          setRagMediaIds(
                            Array.from(new Set([...(ragMediaIds || []), ...mediaIds]))
                          );
                        }
                      }}
                    />
                  </div>
                }
                runtimeContent={cockpitRightRail}
                messages={messages as any}
                selectedModel={selectedModel}
                selectedProvider={apiProvider}
                contextCapacity={inspectorContextCapacity}
                canPromoteTemporaryChat={
                  Boolean(temporaryChat) &&
                  !serverChatId &&
                  messages.length > 0
                }
                onPromoteTemporaryChat={() => {
                  window.dispatchEvent(
                    new CustomEvent("tldw:save-temporary-chat"),
                  );
                }}
                canCompactConversation={messages.length >= 2}
                onOpenCompactionPreview={() => setCompactionModalOpen(true)}
              />
            }
            canvasContent={renderArtifactsPanel()}
            sideChatContent={
              <PlaygroundSelectionSideChat
                seed={sideChatSeed}
                selectedModel={selectedModel}
                onSaveTurnToNote={handleSaveSelectionToNote}
                onDiscard={handleDiscardSideChat}
              />
            }
            changesContent={<ConnectedChangesPanel />}
            terminalContent={<ConnectedTerminalPanel />}
            fleetContent={<ConnectedFleetPanel />}
          />
        )}
      </div>
      <PlaygroundReviewAnnotationsContainer
        open={annotationsDrawerOpen}
        seed={annotationSeed}
        conversationKey={serverChatId || stableHistoryId || "active"}
        messages={messages}
        onClose={() => setAnnotationsDrawerOpen(false)}
      />
      <ConnectedSyncConflictDrawer />
      <CompactionPreviewModal
        open={compactionModalOpen}
        messages={messages as any}
        availableModels={selectedModel ? [selectedModel] : []}
        defaultAuxiliaryModel={ordinarySettings?.auxiliaryCompactionModel ?? null}
        initialSummary={activeCompactionBoundary?.summaryText}
        onClose={() => setCompactionModalOpen(false)}
        onApply={(payload) => {
          const nextBoundary: ChatCompactionBoundary = {
            boundaryMessageId: payload.boundaryMessageId,
            archivedCount: payload.archivedCount,
            summaryText: payload.summaryText,
            auxiliaryModel: payload.auxiliaryModel,
            createdAt: payload.createdAt,
          };
          setLocalCompactionBoundary(nextBoundary);
          void updateOrdinarySettings({
            compactionBoundary: nextBoundary,
            auxiliaryCompactionModel: payload.auxiliaryModel,
          }).catch(() => undefined);
          setCompactionModalOpen(false);
        }}
      />
    </div>
  );
};
