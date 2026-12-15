import React from 'react';
import { useHistorySelectionContext } from '@/hooks/chat/useHistorySelection';
import { useQueryClient } from '@tanstack/react-query';
import { invalidateServerChatHistory as refreshServerChatHistory } from '@/services/query-client';
import { useStoreMessageOption } from '~/store/option';
import { useShallow } from 'zustand/react/shallow';
import { useTranslation } from 'react-i18next';
import { usePageAssist } from '@/context';
import { useWebUI } from '@/store/webui';
import { useStorage } from '@plasmohq/storage/hook';
import { useStoreChatModelSettings } from '@/store/model';
import { formatFileSize } from '@/utils/format';
import { useAntdNotification } from './useAntdNotification';
import { useChatBaseState } from '@/hooks/chat/useChatBaseState';
import { useSelectServerChat } from '@/hooks/chat/useSelectServerChat';
import { useServerChatHistoryId } from '@/hooks/chat/useServerChatHistoryId';
import { serverChatMirrorOwnerKey } from '@/db/dexie/server-chat-mirror';
import { useServerChatLoader } from '@/hooks/chat/useServerChatLoader';
import { useClearChat } from '@/hooks/chat/useClearChat';
import { useCompareMode } from '@/hooks/chat/useCompareMode';
import { useChatActions } from '@/hooks/chat/useChatActions';
import { useSelectedModel } from '@/hooks/chat/useSelectedModel';
import { usePromptPersistence } from '@/hooks/chat/usePromptPersistence';
import { useRagSettings } from '@/hooks/chat/useRagSettings';
import { useFileUpload } from '@/hooks/chat/useFileUpload';
import { useChatSettingsRecord } from '@/hooks/chat/useChatSettingsRecord';
import { resolveEffectiveAssistantState } from '@/hooks/chat/effective-assistant-state';
import { useSelectedAssistant } from '@/hooks/useSelectedAssistant';
import type { AssistantSelection } from '@/types/assistant-selection';
import type { Character } from '@/types/character';
import {
  assistantSelectionToCharacter,
  characterToAssistantSelection,
  getAssistantSelectionMode,
} from "@/types/assistant-selection";
import { useSetting } from "@/hooks/useSetting";
import { CONTEXT_FILE_SIZE_MB_SETTING } from "@/services/settings/ui-settings";
import {
  DEFAULT_MESSAGE_STEERING_PROMPTS,
  MESSAGE_STEERING_PROMPTS_STORAGE_KEY,
} from "@/utils/message-steering";
import type { MessageSteeringPromptTemplates } from "@/types/message-steering";
import { useChatLoopState } from "@/services/chat-loop/hooks";
import { subscribeChatLoopEvents } from "@/services/chat-loop/bridge";
import type { ChatScope } from "@/types/chat-scope";

type PersonaMemoryMode = "read_only" | "read_write";

type UseMessageOptionOptions = {
  capturePrivateScene?: Parameters<typeof useChatActions>[0]["capturePrivateScene"];
  /** Only the chat surface owns hydration; toolbars and settings are passive. */
  hydrateServerChat?: boolean;
  historyDocumentId?: string;
  documentBrowserOnly?: boolean;
  onDocumentHistorySaved?: (historyId: string) => Promise<void>;
  forceCompareEnabled?: boolean;
  scope?: ChatScope;
  inheritedAssistant?: AssistantSelection | null;
  inheritedPersonaMemoryMode?: PersonaMemoryMode | null;
  visualIdentityManualExpressionOverride?: string | null;
  setVisualIdentityManualExpressionOverride?: (expressionKey: string) => void;
};

const normalizePersonaMemoryMode = (
  value: unknown,
): PersonaMemoryMode | null => {
  return value === "read_only" || value === "read_write" ? value : null;
};

const assistantSelectionsMatch = (
  left: AssistantSelection | null,
  right: AssistantSelection | null,
): boolean => {
  if (left === right) return true;
  if (!left || !right) return false;
  return (
    left.kind === right.kind &&
    left.id === right.id &&
    left.name === right.name &&
    (left.avatar_url ?? null) === (right.avatar_url ?? null) &&
    (left.system_prompt ?? null) === (right.system_prompt ?? null) &&
    left.metadata?.selectionMode === right.metadata?.selectionMode &&
    left.metadata?.source === right.metadata?.source &&
    left.metadata?.personaMemoryMode === right.metadata?.personaMemoryMode
  );
};

export const useMessageOption = (
  opts: UseMessageOptionOptions = {},
) => {
  const historySelection = useHistorySelectionContext();
  // Controllers come from Context (for aborting streaming requests)
  const {
    controller: abortController,
    setController: setAbortController,
    getController: getAbortController,
  } = usePageAssist();

  const {
    messages,
    setMessages,
    history,
    setHistory,
    streaming,
    setStreaming,
    isFirstMessage,
    setIsFirstMessage,
    historyId,
    setHistoryId,
    isLoading,
    setIsLoading,
    isProcessing,
    setIsProcessing,
    chatMode,
    setChatMode,
    isEmbedding,
    setIsEmbedding,
    selectedQuickPrompt,
    setSelectedQuickPrompt,
    selectedSystemPrompt,
    setSelectedSystemPrompt,
    useOCR,
    setUseOCR,
  } = useChatBaseState(useStoreMessageOption);

  // Grouped shallow selectors: each group only re-renders this hook's host
  // when one of its own fields changes (e.g. a streaming messages flush must
  // not churn the settings/config subscriptions, and vice versa).
  const {
    webSearch,
    setWebSearch,
    toolChoice,
    setToolChoice,
    isSearchingInternet,
    setIsSearchingInternet,
    temporaryChat,
    setTemporaryChat,
    fileRetrievalEnabled,
    setFileRetrievalEnabled,
    actionInfo,
    setActionInfo,
    replyTarget,
    clearReplyTarget,
  } = useStoreMessageOption(
    useShallow((state) => ({
      webSearch: state.webSearch,
      setWebSearch: state.setWebSearch,
      toolChoice: state.toolChoice,
      setToolChoice: state.setToolChoice,
      isSearchingInternet: state.isSearchingInternet,
      setIsSearchingInternet: state.setIsSearchingInternet,
      temporaryChat: state.temporaryChat,
      setTemporaryChat: state.setTemporaryChat,
      fileRetrievalEnabled: state.fileRetrievalEnabled,
      setFileRetrievalEnabled: state.setFileRetrievalEnabled,
      actionInfo: state.actionInfo,
      setActionInfo: state.setActionInfo,
      replyTarget: state.replyTarget,
      clearReplyTarget: state.clearReplyTarget,
    })),
  );

  const {
    queuedMessages: storeQueuedMessages,
    addQueuedMessage: storeAddQueuedMessage,
    setQueuedMessages: storeSetQueuedMessages,
    clearQueuedMessages: storeClearQueuedMessages,
  } = useStoreMessageOption(
    useShallow((state) => ({
      queuedMessages: state.queuedMessages,
      addQueuedMessage: state.addQueuedMessage,
      setQueuedMessages: state.setQueuedMessages,
      clearQueuedMessages: state.clearQueuedMessages,
    })),
  );

  const {
    selectedKnowledge,
    setSelectedKnowledge,
    documentContext,
    setDocumentContext,
    uploadedFiles,
    setUploadedFiles,
    contextFiles,
    setContextFiles,
  } = useStoreMessageOption(
    useShallow((state) => ({
      selectedKnowledge: state.selectedKnowledge,
      setSelectedKnowledge: state.setSelectedKnowledge,
      documentContext: state.documentContext,
      setDocumentContext: state.setDocumentContext,
      uploadedFiles: state.uploadedFiles,
      setUploadedFiles: state.setUploadedFiles,
      contextFiles: state.contextFiles,
      setContextFiles: state.setContextFiles,
    })),
  );

  const {
    ragMediaIds,
    setRagMediaIds,
    ragSearchMode,
    setRagSearchMode,
    ragTopK,
    setRagTopK,
    ragEnableGeneration,
    setRagEnableGeneration,
    ragEnableCitations,
    setRagEnableCitations,
    ragSources,
    setRagSources,
    ragAdvancedOptions,
    setRagAdvancedOptions,
    ragPinnedResults,
    setRagPinnedResults,
  } = useStoreMessageOption(
    useShallow((state) => ({
      ragMediaIds: state.ragMediaIds,
      setRagMediaIds: state.setRagMediaIds,
      ragSearchMode: state.ragSearchMode,
      setRagSearchMode: state.setRagSearchMode,
      ragTopK: state.ragTopK,
      setRagTopK: state.setRagTopK,
      ragEnableGeneration: state.ragEnableGeneration,
      setRagEnableGeneration: state.setRagEnableGeneration,
      ragEnableCitations: state.ragEnableCitations,
      setRagEnableCitations: state.setRagEnableCitations,
      ragSources: state.ragSources,
      setRagSources: state.setRagSources,
      ragAdvancedOptions: state.ragAdvancedOptions,
      setRagAdvancedOptions: state.setRagAdvancedOptions,
      ragPinnedResults: state.ragPinnedResults,
      setRagPinnedResults: state.setRagPinnedResults,
    })),
  );

  const {
    serverChatId,
    setServerChatId,
    serverChatTitle,
    setServerChatTitle,
    serverChatCharacterId,
    setServerChatCharacterId,
    serverChatAssistantKind,
    setServerChatAssistantKind,
    serverChatAssistantId,
    setServerChatAssistantId,
    serverChatPersonaMemoryMode,
    setServerChatPersonaMemoryMode,
    serverChatMetaLoaded,
    setServerChatMetaLoaded,
    serverChatLoadState,
    setServerChatLoadState,
    serverChatLoadError,
    serverChatLoadRecovery,
    setServerChatLoadError,
    serverChatState,
    setServerChatState,
    serverChatVersion,
    setServerChatVersion,
    serverChatTopic,
    setServerChatTopic,
    serverChatClusterId,
    setServerChatClusterId,
    serverChatSource,
    setServerChatSource,
    serverChatExternalRef,
    setServerChatExternalRef,
  } = useStoreMessageOption(
    useShallow((state) => ({
      serverChatId: state.serverChatId,
      setServerChatId: state.setServerChatId,
      serverChatTitle: state.serverChatTitle,
      setServerChatTitle: state.setServerChatTitle,
      serverChatCharacterId: state.serverChatCharacterId,
      setServerChatCharacterId: state.setServerChatCharacterId,
      serverChatAssistantKind: state.serverChatAssistantKind,
      setServerChatAssistantKind: state.setServerChatAssistantKind,
      serverChatAssistantId: state.serverChatAssistantId,
      setServerChatAssistantId: state.setServerChatAssistantId,
      serverChatPersonaMemoryMode: state.serverChatPersonaMemoryMode,
      setServerChatPersonaMemoryMode: state.setServerChatPersonaMemoryMode,
      serverChatMetaLoaded: state.serverChatMetaLoaded,
      setServerChatMetaLoaded: state.setServerChatMetaLoaded,
      serverChatLoadState: state.serverChatLoadState,
      setServerChatLoadState: state.setServerChatLoadState,
      serverChatLoadError: state.serverChatLoadError,
      serverChatLoadRecovery: state.serverChatLoadRecovery,
      setServerChatLoadError: state.setServerChatLoadError,
      serverChatState: state.serverChatState,
      setServerChatState: state.setServerChatState,
      serverChatVersion: state.serverChatVersion,
      setServerChatVersion: state.setServerChatVersion,
      serverChatTopic: state.serverChatTopic,
      setServerChatTopic: state.setServerChatTopic,
      serverChatClusterId: state.serverChatClusterId,
      setServerChatClusterId: state.setServerChatClusterId,
      serverChatSource: state.serverChatSource,
      setServerChatSource: state.setServerChatSource,
      serverChatExternalRef: state.serverChatExternalRef,
      setServerChatExternalRef: state.setServerChatExternalRef,
    })),
  );

  const {
    messageSteeringMode,
    setMessageSteeringMode,
    messageSteeringForceNarrate,
    setMessageSteeringForceNarrate,
    clearMessageSteering,
  } = useStoreMessageOption(
    useShallow((state) => ({
      messageSteeringMode: state.messageSteeringMode,
      setMessageSteeringMode: state.setMessageSteeringMode,
      messageSteeringForceNarrate: state.messageSteeringForceNarrate,
      setMessageSteeringForceNarrate: state.setMessageSteeringForceNarrate,
      clearMessageSteering: state.clearMessageSteering,
    })),
  );

  const {
    compareMode,
    setCompareMode,
    compareFeatureEnabled,
    compareFeatureReady,
    setCompareFeatureEnabled,
    compareSelectedModels,
    setCompareSelectedModels,
    compareSelectionByCluster,
    setCompareSelectionForCluster,
    compareActiveModelsByCluster,
    setCompareActiveModelsForCluster,
    compareParentByHistory,
    setCompareParentForHistory,
    compareCanonicalByCluster,
    setCompareCanonicalForCluster,
    compareContinuationModeByCluster,
    setCompareContinuationModeForCluster,
    compareSplitChats,
    setCompareSplitChat,
    compareMaxModels,
    setCompareMaxModels,
    compareModeActive,
    markCompareHistoryCreated,
  } = useCompareMode({ historyId, forceEnabled: opts.forceCompareEnabled });

  const currentChatModelSettings = useStoreChatModelSettings();
  const {
    selectedModel,
    setSelectedModel,
    beginSelectedModelSave,
    retrySelectedModelSave,
    selectedModelSaveFailed,
    selectedModelIsLoading
  } = useSelectedModel()
  const [selectedAssistant, setSelectedAssistant, assistantSelectionMeta] = useSelectedAssistant(null);
  const selectedCharacter = React.useMemo(
    () => assistantSelectionToCharacter<Character>(selectedAssistant),
    [selectedAssistant],
  );
  const selectedCharacterMode = getAssistantSelectionMode(selectedAssistant);
  const setSelectedCharacter = React.useCallback(async (next: Character | null) => {
    const selection = characterToAssistantSelection(
      next as (Character & Record<string, unknown>) | null,
    );
    if (selection && selectedCharacterMode && !getAssistantSelectionMode(selection)) {
      selection.metadata = { ...selection.metadata, selectionMode: selectedCharacterMode };
    }
    await setSelectedAssistant(selection);
  }, [selectedCharacterMode, setSelectedAssistant]);
  const [defaultInternetSearchOn] = useStorage(
    "defaultInternetSearchOn",
    false,
  );
  const [speechToTextLanguage, setSpeechToTextLanguage] = useStorage(
    "speechToTextLanguage",
    "en-US",
  );
  const [messageSteeringPrompts] = useStorage<MessageSteeringPromptTemplates>(
    MESSAGE_STEERING_PROMPTS_STORAGE_KEY,
    DEFAULT_MESSAGE_STEERING_PROMPTS,
  );
  const {
    state: chatLoopState,
    dispatch: dispatchChatLoopEvent,
    reset: resetChatLoopState,
  } = useChatLoopState();

  const { ttsEnabled } = useWebUI();

  const { t } = useTranslation("option");
  const [contextFileMaxSizeMb] = useSetting(CONTEXT_FILE_SIZE_MB_SETTING);
  const maxContextFileSizeBytes = React.useMemo(
    () => contextFileMaxSizeMb * 1024 * 1024,
    [contextFileMaxSizeMb],
  );
  const maxContextFileSizeLabel = React.useMemo(
    () => formatFileSize(maxContextFileSizeBytes),
    [maxContextFileSizeBytes],
  );
  const queryClient = useQueryClient();
  const invalidateServerChatHistory = React.useCallback(
    (isCurrent?: () => boolean) => refreshServerChatHistory(queryClient, isCurrent),
    [queryClient]
  );
  const notification = useAntdNotification();

  const textareaRef = React.useRef<HTMLTextAreaElement>(null);
  const selectServerChat = useSelectServerChat();
  const { ensureServerChatHistoryId } = useServerChatHistoryId({
    serverChatId,
    historyId,
    setHistoryId,
    temporaryChat,
    scope: opts.scope,
    t,
  });

  useServerChatLoader({
    enabled: opts.hydrateServerChat === true,
    ensureServerChatHistoryId,
    notification,
    t,
    scope: opts.scope,
  });
  const { settings: chatSettings } = useChatSettingsRecord({
    historyId,
    serverChatId,
  });
  const [
    inheritedAssistantSnapshot,
    setInheritedAssistantSnapshot,
  ] = React.useState<AssistantSelection | null>(null);
  const canCaptureInheritedAssistant =
    !selectedAssistant &&
    opts.inheritedAssistant?.kind === "persona" &&
    opts.inheritedAssistant.id != null &&
    !serverChatId &&
    !serverChatAssistantKind &&
    !serverChatAssistantId &&
    !serverChatCharacterId &&
    messages.length === 0 &&
    history.length === 0;

  const inheritedAssistantCandidate =
    canCaptureInheritedAssistant && opts.inheritedAssistant?.kind === "persona"
      ? opts.inheritedAssistant
      : null;

  React.useEffect(() => {
    if (selectedAssistant) {
      setInheritedAssistantSnapshot((current) => (current === null ? current : null));
      return;
    }
    if (!inheritedAssistantCandidate) return;
    setInheritedAssistantSnapshot((current) =>
      assistantSelectionsMatch(current, inheritedAssistantCandidate)
        ? current
        : inheritedAssistantCandidate,
    );
  }, [inheritedAssistantCandidate, selectedAssistant]);

  const assistantDraftSelection =
    selectedAssistant ?? inheritedAssistantSnapshot ?? inheritedAssistantCandidate;
  const canonicalAssistantId =
    serverChatAssistantKind === "character"
      ? serverChatCharacterId
      : serverChatAssistantKind === "persona"
        ? serverChatAssistantId
        : null;
  const canonicalAssistantKey =
    serverChatId && canonicalAssistantId != null
      ? JSON.stringify([
          serverChatId,
          serverChatAssistantKind,
          String(canonicalAssistantId),
        ])
      : null;
  const retainedAssistant = React.useRef<{
    key: string;
    selection: AssistantSelection;
    isCurrent: () => boolean;
  } | null>(null);
  // A saved conversation keeps its own card when another tab changes the
  // shared picker. The captured lease also rejects logout-and-back transitions.
  if (
    !canonicalAssistantKey ||
    !assistantSelectionMeta?.isCurrent?.() ||
    (retainedAssistant.current &&
      (retainedAssistant.current.key !== canonicalAssistantKey ||
        !retainedAssistant.current.isCurrent()))
  ) {
    retainedAssistant.current = null;
  }
  const isPlaceholderCard = selectedAssistant?.kind === "character" &&
    selectedAssistant.name.trim().toLowerCase() === "assistant" &&
    !selectedAssistant.avatar_url && !selectedAssistant.system_prompt &&
    !selectedAssistant.greeting && !Object.keys(selectedAssistant.extensions ?? {}).length;
  if (
    canonicalAssistantKey &&
    assistantSelectionMeta?.isCurrent?.() &&
    selectedAssistant?.kind === serverChatAssistantKind &&
    String(selectedAssistant.id) === String(canonicalAssistantId) &&
    (!isPlaceholderCard || !retainedAssistant.current)
  ) {
    retainedAssistant.current = {
      key: canonicalAssistantKey,
      selection: selectedAssistant,
      isCurrent: assistantSelectionMeta.isCurrent,
    };
  }
  const canonicalAssistant = retainedAssistant.current?.selection ?? null;
  const effectiveAssistantState = React.useMemo(
    () =>
      resolveEffectiveAssistantState({
        tracked: {
          assistantKind: serverChatAssistantKind,
          assistantId: serverChatAssistantId,
          characterId: serverChatCharacterId,
          displayName: canonicalAssistant?.name,
          avatarUrl: canonicalAssistant?.avatar_url,
          systemPromptSnapshot: canonicalAssistant?.system_prompt,
        },
        settings: chatSettings ?? null,
        draftSelection: assistantDraftSelection,
      }),
    [
      assistantDraftSelection,
      chatSettings,
      canonicalAssistant,
      serverChatAssistantId,
      serverChatAssistantKind,
      serverChatCharacterId,
    ],
  );
  const inheritedPersonaMemoryMode = React.useMemo(
    () =>
      normalizePersonaMemoryMode(opts.inheritedPersonaMemoryMode) ??
      normalizePersonaMemoryMode(
        opts.inheritedAssistant?.metadata?.personaMemoryMode,
      ),
    [
      opts.inheritedAssistant?.metadata?.personaMemoryMode,
      opts.inheritedPersonaMemoryMode,
    ],
  );
  const inheritedAssistant =
    !selectedAssistant &&
    (inheritedAssistantSnapshot ?? inheritedAssistantCandidate)?.kind === "persona" &&
    (inheritedAssistantSnapshot ?? inheritedAssistantCandidate)?.id != null
      ? inheritedAssistantSnapshot ?? inheritedAssistantCandidate
      : null;
  const effectiveSelectedAssistant = React.useMemo<AssistantSelection | null>(() => {
    if (effectiveAssistantState.mode === "plain") {
      return inheritedAssistant ?? selectedAssistant;
    }

    const matchesDraftSelection =
      selectedAssistant?.kind === effectiveAssistantState.kind &&
      selectedAssistant.id === effectiveAssistantState.id;
    const draftMetadata = canonicalAssistant ?? (matchesDraftSelection ? selectedAssistant : null);

    return {
      ...draftMetadata,
      kind: effectiveAssistantState.kind!,
      id: effectiveAssistantState.id!,
      name:
        effectiveAssistantState.displayName ??
        draftMetadata?.name ??
        (effectiveAssistantState.kind === "persona" ? "Persona" : "Assistant"),
      avatar_url: effectiveAssistantState.avatarUrl ?? draftMetadata?.avatar_url ?? null,
      system_prompt:
        effectiveAssistantState.systemPromptSnapshot ??
        draftMetadata?.system_prompt ??
        null,
    };
  }, [effectiveAssistantState, inheritedAssistant, selectedAssistant, canonicalAssistant]);
  const selectedAssistantSource =
    inheritedAssistant &&
    effectiveSelectedAssistant?.kind === inheritedAssistant.kind &&
    effectiveSelectedAssistant.id === inheritedAssistant.id
      ? "workspace"
      : effectiveSelectedAssistant
        ? "explicit"
        : "none";

  React.useEffect(() => {
    if (!serverChatId || temporaryChat) return;
    const current = historySelection?.getCurrent();
    if (!current?.settingsQualified || current.owner?.kind !== "native" || current.owner.conversation_id !== serverChatId || !current.owner.validate_lease()) return;
    const controller = new AbortController();
    void ensureServerChatHistoryId(serverChatId, serverChatTitle || undefined, controller.signal, {
      ownerKey: serverChatMirrorOwnerKey({ requestScope: current.owner.request_scope }),
      validateLease: current.owner.validate_lease,
      scope: current.owner.scope,
    }).catch(error => {
      if (!controller.signal.aborted) console.error("Failed to bind selected server chat mirror", error);
    });
    return () => controller.abort();
  }, [ensureServerChatHistoryId, historySelection, serverChatId, serverChatTitle, temporaryChat]);

  usePromptPersistence({
    selectedSystemPrompt,
    setSelectedSystemPrompt,
  });

  useRagSettings({
    historyId,
    serverChatId,
    messagesLength: messages.length,
    setRagSearchMode,
    setRagTopK,
    setRagEnableGeneration,
    setRagEnableCitations,
    setRagSources,
    setRagAdvancedOptions,
  });

  const { handleFileUpload, removeUploadedFile, clearUploadedFiles } =
    useFileUpload({
      maxContextFileSizeBytes,
      maxContextFileSizeLabel,
      notification,
      t,
      uploadedFiles,
      setUploadedFiles,
      contextFiles,
      setContextFiles,
    });

  const handleSetFileRetrievalEnabled = async (enabled: boolean) => {
    setFileRetrievalEnabled(enabled);
  };

  const clearChat = useClearChat({ textareaRef });
  React.useEffect(
    () => subscribeChatLoopEvents(dispatchChatLoopEvent),
    [dispatchChatLoopEvent],
  );
  const {
    onSubmit: submitChat,
    sendPerModelReply,
    regenerateLastMessage,
    getRecoveryRetryContext,
    retryRecoveredHistoryTurn,
    getSavedQuestionReview,
    retrySavedQuestion,
    stopStreamingRequest,
    editMessage,
    deleteMessage,
    toggleMessagePinned,
    createChatBranch,
    createCompareBranch,
  } = useChatActions({
    t,
    notification,
    abortController,
    setAbortController,
    getAbortController,
    messages,
    setMessages,
    history,
    setHistory,
    historyId,
    setHistoryId,
    temporaryChat,
    selectedModel,
    useOCR,
    selectedSystemPrompt,
    selectedKnowledge,
    toolChoice,
    webSearch,
    currentChatModelSettings,
    setIsSearchingInternet,
    setIsProcessing,
    setStreaming,
    setActionInfo,
    fileRetrievalEnabled,
    ragMediaIds,
    ragSearchMode,
    ragTopK,
    ragEnableGeneration,
    ragEnableCitations,
    ragSources,
    ragAdvancedOptions,
    serverChatId,
    serverChatTitle,
    serverChatCharacterId,
    serverChatAssistantKind,
    serverChatAssistantId,
    serverChatPersonaMemoryMode,
    serverChatMetaLoaded,
    serverChatState,
    serverChatTopic,
    serverChatClusterId,
    serverChatSource,
    serverChatExternalRef,
    setServerChatId,
    setServerChatTitle,
    setServerChatCharacterId,
    setServerChatAssistantKind,
    setServerChatAssistantId,
    setServerChatPersonaMemoryMode,
    setServerChatMetaLoaded,
    setServerChatState,
    setServerChatVersion,
    setServerChatTopic,
    setServerChatClusterId,
    setServerChatSource,
    setServerChatExternalRef,
    ensureServerChatHistoryId,
    contextFiles,
    setContextFiles,
    documentContext,
    setDocumentContext,
    uploadedFiles,
    compareModeActive: !opts.historyDocumentId && compareModeActive,
    compareSelectedModels,
    compareMaxModels,
    compareFeatureEnabled,
    markCompareHistoryCreated,
    messageSteeringPrompts,
    messageSteeringMode,
    messageSteeringForceNarrate,
    clearMessageSteering,
    replyTarget,
    clearReplyTarget,
    setSelectedQuickPrompt,
    setSelectedSystemPrompt,
    invalidateServerChatHistory,
    selectedCharacter,
    selectedAssistant: effectiveSelectedAssistant,
    inheritedAssistant,
    inheritedPersonaMemoryMode,
    scope: opts.scope,
    capturePrivateScene: opts.capturePrivateScene,
    historyDocumentId: opts.historyDocumentId,
    documentBrowserOnly: opts.documentBrowserOnly,
    onDocumentHistorySaved: opts.onDocumentHistorySaved,
    visualIdentityManualExpressionOverride:
      opts.visualIdentityManualExpressionOverride,
    setVisualIdentityManualExpressionOverride:
      opts.setVisualIdentityManualExpressionOverride,
  });
  const onSubmit = React.useCallback(
    async (...args: Parameters<typeof submitChat>) => {
      resetChatLoopState();
      return submitChat(...args);
    },
    [resetChatLoopState, submitChat],
  );

  return {
    editMessage,
    deleteMessage,
    toggleMessagePinned,
    messages,
    setMessages,
    onSubmit,
    setStreaming,
    streaming,
    setHistory,
    historyId,
    setHistoryId,
    selectServerChat,
    setIsFirstMessage,
    isLoading,
    setIsLoading,
    isProcessing,
    setIsProcessing,
    stopStreamingRequest,
    clearChat,
    selectedModel,
    selectedModelIsLoading,
    setSelectedModel,
    beginSelectedModelSave,
    retrySelectedModelSave,
    selectedModelSaveFailed,
    chatMode,
    setChatMode,
    isEmbedding,
    setIsEmbedding,
    speechToTextLanguage,
    setSpeechToTextLanguage,
    regenerateLastMessage,
    getRecoveryRetryContext,
    retryRecoveredHistoryTurn,
    getSavedQuestionReview,
    retrySavedQuestion,
    webSearch,
    setWebSearch,
    toolChoice,
    setToolChoice,
    isSearchingInternet,
    setIsSearchingInternet,
    selectedQuickPrompt,
    setSelectedQuickPrompt,
    selectedSystemPrompt,
    setSelectedSystemPrompt,
    messageSteeringMode,
    setMessageSteeringMode,
    messageSteeringForceNarrate,
    setMessageSteeringForceNarrate,
    clearMessageSteering,
    textareaRef,
    selectedKnowledge,
    setSelectedKnowledge,
    ttsEnabled,
    temporaryChat,
    setTemporaryChat,
    useOCR,
    setUseOCR,
    defaultInternetSearchOn,
    history,
    uploadedFiles,
    contextFiles,
    fileRetrievalEnabled,
    setFileRetrievalEnabled: handleSetFileRetrievalEnabled,
    handleFileUpload,
    removeUploadedFile,
    clearUploadedFiles,
    actionInfo,
    setActionInfo,
    setContextFiles,
    createChatBranch,
    queuedMessages: storeQueuedMessages,
    addQueuedMessage: storeAddQueuedMessage,
    setQueuedMessages: storeSetQueuedMessages,
    clearQueuedMessages: storeClearQueuedMessages,
    serverChatId,
    setServerChatId,
    serverChatTitle,
    setServerChatTitle,
    serverChatCharacterId,
    setServerChatCharacterId,
    serverChatAssistantKind,
    setServerChatAssistantKind,
    serverChatAssistantId,
    setServerChatAssistantId,
    serverChatPersonaMemoryMode,
    setServerChatPersonaMemoryMode,
    serverChatMetaLoaded,
    setServerChatMetaLoaded,
    serverChatLoadState,
    setServerChatLoadState,
    serverChatLoadError,
    serverChatLoadRecovery,
    setServerChatLoadError,
    serverChatState,
    setServerChatState,
    serverChatVersion,
    setServerChatVersion,
    serverChatTopic,
    setServerChatTopic,
    serverChatClusterId,
    setServerChatClusterId,
    serverChatSource,
    setServerChatSource,
    serverChatExternalRef,
    setServerChatExternalRef,
    chatLoopState,
    ragMediaIds,
    setRagMediaIds,
    ragSearchMode,
    setRagSearchMode,
    ragTopK,
    setRagTopK,
    ragEnableGeneration,
    setRagEnableGeneration,
    ragEnableCitations,
    setRagEnableCitations,
    ragSources,
    setRagSources,
    ragPinnedResults,
    setRagPinnedResults,
    documentContext,
    compareMode,
    setCompareMode,
    compareFeatureEnabled,
    compareFeatureReady,
    setCompareFeatureEnabled,
    compareSelectedModels,
    setCompareSelectedModels,
    compareSelectionByCluster,
    setCompareSelectionForCluster,
    compareActiveModelsByCluster,
    setCompareActiveModelsForCluster,
    sendPerModelReply,
    createCompareBranch,
    compareParentByHistory,
    setCompareParentForHistory,
    compareCanonicalByCluster,
    setCompareCanonicalForCluster,
    compareContinuationModeByCluster,
    setCompareContinuationModeForCluster,
    compareSplitChats,
    setCompareSplitChat,
    compareMaxModels,
    setCompareMaxModels,
    selectedCharacter,
    setSelectedCharacter,
    assistantSelectionMeta,
    effectiveAssistantState,
    selectedAssistant: effectiveSelectedAssistant,
    selectedAssistantSource,
    setSelectedAssistant,
    replyTarget,
    clearReplyTarget,
  };
};
