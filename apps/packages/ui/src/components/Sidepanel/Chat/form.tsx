import { useModelPickerOpenRequests } from "./useModelPickerOpenRequests"
import { useSidepanelOpenFullPage } from "./hooks/useSidepanelOpenFullPage"
import { composerShortcutHint } from "@/components/Option/Playground/composer-shortcut-hint"
import { isSavedRoleplayConversation } from "@/hooks/chat/roleplay-resume-source"
import { captureChatDispatchSource } from "@/hooks/chat/chat-dispatch-source"
import { resolveModelSelectorSelection, type ModelSelectorDescriptor } from "@/hooks/playground/modelSelectorUtils"
import { captureActorSceneSend, type ActorSceneSend } from "@/hooks/chat/actor-scene-source"
import { useChatModelCatalog } from "@/hooks/useChatModelCatalog"
import { getSelectedAssistantOperationRevision } from "@/hooks/useSelectedAssistant"
import { isProtectedTrackedPersonaUnavailable, type AssistantSelection } from "@/types/assistant-selection"
import { validateNativeCharacterConfiguration, nativeCharacterPreflightMessage } from "@/hooks/chat/native-character-preflight"
import { createDefaultActorSettings } from "@/types/actor"
import { loadServicePromptSnapshot } from "@/services/service-prompts"
import { useMcpToolsStore } from "@/store/mcp-tools"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { resolveMessageSteering } from "@/utils/message-steering"
import { requestSettingsNavigation } from "@/utils/settings-return"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { ChatGreetingPicker } from "@/components/Common/ChatGreetingPicker"
import { useCharacterGreetingStart } from "@/hooks/useCharacterGreetingStart"
import { characterToAssistantSelection, getAssistantSelectionMode } from "@/types/assistant-selection"
import { usePersistenceMode } from "@/hooks/playground/usePersistenceMode"
import { ChatDraftRecovery, type RestoreChatDraft } from "@/components/Chat/composer/ChatDraftRecovery"
import { useDefaultCharacterSelection } from "@/hooks/useDefaultCharacterSelection"
import { useMutation } from "@tanstack/react-query";
import React from "react"
import useDynamicTextareaSize from "~/hooks/useDynamicTextareaSize"
import { useMessage } from "~/hooks/useMessage"
import {
  Checkbox,
  Dropdown,
  Input,
  InputNumber,
  Modal,
  Popover,
  Radio,
  Select,
  Space,
  Switch,
  Tooltip,
  message
} from "antd"
import { SidepanelPersistenceSwitch } from "./SidepanelPersistenceSwitch"
import { useWebUI } from "~/store/webui"
import { defaultEmbeddingModelForRag } from "~/services/tldw-server"
import {
  ImageIcon,
  MicIcon,
  StopCircleIcon,
  X,
  CornerUpLeft,
  EyeIcon,
  EyeOffIcon,
  Gauge,
  Search,
  FileText,
  Globe,
  Headphones,
  Settings2,
  UserCircle2
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { QuickPromptInsertionReview } from "@/components/Chat/composer/QuickPromptInsertionReview"
import { useTldwStt } from "@/hooks/useTldwStt"
import { useMicStream } from "@/hooks/useMicStream"
import type { DictationModePreference } from "@/hooks/useDictationStrategy"
import { BsIncognito } from "react-icons/bs"
import { handleChatInputKeyDown } from "@/utils/key-down"
import { getIsSimpleInternetSearch } from "@/services/search"
import { useStorage } from "@plasmohq/storage/hook"
import { useSttSettings } from "@/hooks/useSttSettings"
import { useVoiceChatSettings } from "@/hooks/useVoiceChatSettings"
import { useVoiceChatStream } from "@/hooks/useVoiceChatStream"
import { useVoiceChatMessages } from "@/hooks/useVoiceChatMessages"
import { useComposerEvents } from "@/hooks/useComposerEvents"
import { appendDictationTranscript } from "@/components/Chat/composer/utils"
import { useTemporaryChatToggle } from "@/hooks/useTemporaryChatToggle"
import { useSelectedCharacter } from "@/hooks/useSelectedCharacter"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import {
  buildChatSurfaceScopeKeyFromConfig,
  derivePromptAssistAuthorizationRevision
} from "@/services/chat-surface-scope"
import { useComposerVoiceChat } from "@/components/Chat/composer/hooks/useComposerVoiceChat"
import {
  COMPOSER_CONSTANTS,
  SPACING,
  STORAGE_KEYS,
  getComposerGap
} from "@/config/ui-constants"
import { isFireFoxPrivateMode } from "@/utils/is-private-mode"
import { useFocusShortcuts } from "@/hooks/keyboard"
import { isFirefoxTarget } from "@/config/platform"
import { useComposerText } from "@/components/Chat/composer/hooks/useComposerText"
import { useComposerSubmit } from "@/components/Chat/composer/hooks/useComposerSubmit"
import { useComposerAttachments } from "@/components/Chat/composer/hooks/useComposerAttachments"
import { useSlashCommands, type SlashCommandItem } from "@/hooks/useSlashCommands"
import { useTabMentions, type TabInfo } from "~/hooks/useTabMentions"
import { useDeferredComposerInput } from "@/hooks/playground"
import { SidepanelKnowledgeSheet } from "./SidepanelKnowledgeSheet"
import { ChatQueuePanel } from "@/components/Common/ChatQueuePanel"
import { ModelSelect, type ModelSelectHandle } from "@/components/Common/ModelSelect"
import { useSidepanelStartupModel } from "./hooks/useSidepanelStartupModel"
import { ConnectionStatusIndicator } from "@/components/Sidepanel/Chat/ConnectionStatusIndicator"
import { ControlRow } from "@/components/Sidepanel/Chat/ControlRow"
import { SidepanelComposerControlArea } from "@/components/Sidepanel/Chat/SidepanelComposerControlArea"
import {
  SidepanelResponseStatus,
  resolveSidepanelPrimaryAction
} from "@/components/Sidepanel/Chat/sidepanel-response-status"
import { PromptAssistComposerAction } from "@/components/Chat/composer/PromptAssistComposerAction"
import { ContextChips } from "@/components/Sidepanel/Chat/ContextChips"
import { SlashCommandMenu } from "@/components/Sidepanel/Chat/SlashCommandMenu"
import { MentionsMenu, type MentionMenuItem } from "@/components/Sidepanel/Chat/MentionsMenu"
import { useComposerCombobox } from "@/hooks/useComposerCombobox"
import {
  shouldEnableOptionalResource,
  useChatSurfaceCoordinatorStore
} from "@/store/chat-surface-coordinator"
import { SidepanelRuntimeChip } from "./SidepanelRuntimeChip"
import { CurrentChatModelSettings } from "@/components/Common/Settings/CurrentChatModelSettings"
import { ActorPopout } from "@/components/Common/Settings/ActorPopout"
import { DocumentGeneratorDrawer } from "@/components/Common/Playground/DocumentGeneratorDrawer"
import { DocumentProcessingChoices } from "@/components/Option/Playground/DocumentProcessingChoices"
import { QuickIngestWizardModal as QuickIngestModal } from "@/components/Common/QuickIngestWizardModal"
import {
  useConnectionState,
  useConnectionUxState
} from "@/hooks/useConnectionState"
import { ConnectionPhase } from "@/types/connection"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import { useTldwAudioStatus } from "@/hooks/useTldwAudioStatus"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import {
  normalizeVoiceConversationRuntimeError,
  isVoiceConversationAuthReady,
  resolveVoiceConversationAvailability,
  resolveVoiceConversationTtsConfig,
  shouldProbeVoiceConversationAudioHealth
} from "@/services/tldw/voice-conversation"
import { getProviderDisplayName } from "@/utils/provider-registry"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import { useSetting } from "@/hooks/useSetting"
import { useFocusComposerOnConnect } from "@/hooks/useComposerFocus"
import { useExplicitStopFocus } from "@/hooks/useExplicitStopFocus"
import { useQuickIngestStore } from "@/store/quick-ingest"
import { useQuickIngestSessionStore } from "@/store/quick-ingest-session"
import {
  createQuickIngestSessionSeedFromOpenDetail,
  type QuickIngestOpenDetail
} from "@/utils/quick-ingest-open"
import { useUiModeStore } from "@/store/ui-mode"
import { useStoreMessageOption } from "@/store/option"
import {
  chatDraftAddressKey,
  conversationDraftKey,
  freshChatDraftAddress
} from "@/utils/chat-draft-address"
import { useStoreChatModelSettings } from "@/store/model"
import { shallow } from "zustand/shallow"
import { Button } from "@/components/Common/Button"
import { generateID } from "@/db/dexie/helpers"
import type {
  DocumentProcessingMode,
  UploadedFile
} from "@/db/dexie/types"
import type { ChatDocuments } from "@/models/ChatTypes"
import { formatFileSize } from "@/utils/format"
import { formatPinnedResults } from "@/utils/rag-format"
import { createRenderPerfTracker } from "@/utils/perf/render-profiler"
import { useComposerQueue } from "@/components/Chat/composer/hooks/useComposerQueue"
import { useConversationContextComposition } from "@/hooks/chat/useConversationContextComposition"
import { useChatSettingsRecord } from "@/hooks/chat/useChatSettingsRecord"
import { resolveEffectiveAssistantState } from "@/hooks/chat/effective-assistant-state"
import {
  buildChatModelUsability,
  buildAvailableChatModelIds,
  findUnavailableChatModel,
  normalizeChatModelId
} from "@/utils/chat-model-availability"
import { createSafeStorage } from "@/utils/safe-storage"
import {
  describeAttachmentCheckError,
  describeChatRequestError,
  describeVoiceConversationError,
  describeVoiceConversationWarning
} from "@/utils/server-error-message"
import {
  isFreshChatState,
  resolveCharacterSelectionId,
  shouldApplyDefaultCharacter,
  shouldResetDefaultCharacterBootstrap
} from "@/utils/default-character-preference"
import { CONTEXT_FILE_SIZE_MB_SETTING } from "@/services/settings/ui-settings"
import {
  ChatComposer,
  useComposerVariantPreference,
} from "@/components/Chat/composer/ChatComposer"
import { useComposerEnabledPreference } from "@/components/Chat/composer/hooks/useComposerEnabledPreference"
import { browser } from "wxt/browser"
import type { Character } from "@/types/character"
import { QueuedRequestBlockedError, type QueuedRequest } from "@/utils/chat-request-queue"
import { AudioSourcePicker } from "@/components/Common/AudioSourcePicker"
import { CharacterControlsSheet } from "@/components/Sidepanel/Chat/CharacterControlsSheet"
import { getSidepanelOverlayResumeMarkerKey } from "@/utils/sidepanel-overlay-resume"
import type { SidepanelChatWebUiHandoffOverrides } from "@/services/tldw/sidepanel-chat-webui-handoff"
import { readVisiblePageContextForHandoff } from "./sidepanel-chat-handoff-context"
import { isChatWithPageActive } from "./page-chat-mode"
import {
  DEFAULT_DOCUMENT_PROCESSING_MODE,
  documentProcessingSelectionKey,
  normalizeDocumentPreflightResponse,
  prepareChatDocumentAttachmentsForSend,
  withDefaultDocumentDecision
} from "@/services/chat-document-processing"
import { documentProcessingRecoveryHint, documentProcessingStatusLabel } from "@/components/Common/Playground/document-processing-labels"
import {
  isChatSubmitSuccess,
  normalizeChatSubmitResult, shouldRestoreDraftAfterSubmit,
  throwIfChatSubmitUnsuccessful
} from "@/hooks/chat/chat-action-utils"

export type SidepanelWebUiOpenSource = {
  draft: string
  state: ReturnType<typeof useStoreMessageOption.getState>
  isCurrent: () => boolean
  /** The configured WebUI ("Open in WebUI"); otherwise the opener resolves one. */
  webUiUrl?: string
}
/** What the header shows for the composer's "Open in full page". */
export type SidepanelFullPageInfo = { description?: string; notReadyReason?: string | null }

type Props = {
  dropedFile: File | undefined;
  inputRef?: React.RefObject<HTMLTextAreaElement>;
  draftKey?: string;
  keyboardShortcutsEnabled?: boolean;
  onComposerReady?: () => void;
  onRecoverDraft?: RestoreChatDraft;
  onFindConversations?: () => void;
  onOpenChatInWebUi?: (
    overrides: SidepanelChatWebUiHandoffOverrides | undefined,
    source: SidepanelWebUiOpenSource
  ) => Promise<boolean | void> | boolean | void
  onWebUiOpenReady?: (action: (() => Promise<boolean>) | null, info?: SidepanelFullPageInfo) => void
}



type SidepanelQueuedSourceContext = {
  documents?: ChatDocuments
  imageBackendOverride?: string
  isImageCommand?: boolean
}

type SidepanelRequestOverrides = Record<string, unknown> | undefined

export const SidepanelForm = ({
  dropedFile,
  inputRef,
  draftKey,
  keyboardShortcutsEnabled = true,
  onComposerReady,
  onRecoverDraft,
  onFindConversations,
  onOpenChatInWebUi,
  onWebUiOpenReady
}: Props) => {
  const localTextareaRef = React.useRef<HTMLTextAreaElement>(null)
  const textareaRef = inputRef ?? localTextareaRef
  const contextFileInputRef = React.useRef<HTMLInputElement>(null)
  const { sendWhenEnter, setSendWhenEnter } = useWebUI()
  const setOptionalPanelVisible = useChatSurfaceCoordinatorStore(
    (state) => state.setPanelVisible
  )
  const markOptionalPanelEngaged = useChatSurfaceCoordinatorStore(
    (state) => state.markPanelEngaged
  )
  const audioHealthEnabled = useChatSurfaceCoordinatorStore((state) =>
    shouldEnableOptionalResource(state, "audio-health")
  )
  const [typing, setTyping] = React.useState<boolean>(false)
  const [characterControlsOpen, setCharacterControlsOpen] =
    React.useState(false)
  const { t } = useTranslation(["playground", "common", "option", "sidepanel"])
  const notification = useAntdNotification()
  const [chatWithWebsiteEmbedding] = useStorage(
    "chatWithWebsiteEmbedding",
    false
  )
  const [imageBackendDefault] = useStorage("imageBackendDefault", "")
  const [storedCharacter, setStoredCharacter, characterMeta] =
    useSelectedCharacter<Character | null>(null)
  const [defaultCharacter, setDefaultCharacter, defaultCharacterMeta] = useDefaultCharacterSelection()
  const defaultCharacterPreference = defaultCharacterMeta.preference
  const [contextFileMaxSizeMb] = useSetting(CONTEXT_FILE_SIZE_MB_SETTING)
  const maxContextFileSizeBytes = React.useMemo(
    () => contextFileMaxSizeMb * 1024 * 1024,
    [contextFileMaxSizeMb]
  )
  const maxContextFileSizeLabel = React.useMemo(
    () => formatFileSize(maxContextFileSizeBytes),
    [maxContextFileSizeBytes]
  )
  const imageBackendDefaultTrimmed = React.useMemo(
    () => (imageBackendDefault || "").trim(),
    [imageBackendDefault]
  )
  const { phase, isConnected, serverUrl } = useConnectionState()
  const isConnectionReady = isConnected && phase === ConnectionPhase.CONNECTED
  const connectionReadyRef = React.useRef(isConnectionReady)
  const connectionGenerationRef = React.useRef(0)
  React.useLayoutEffect(() => {
    if (connectionReadyRef.current && !isConnectionReady) connectionGenerationRef.current += 1
    connectionReadyRef.current = isConnectionReady
  }, [isConnectionReady])
  const { data: chatModels, isFetching: chatModelsLoading } = useChatModelCatalog(isConnectionReady)
  useSidepanelStartupModel({ enabled: isConnectionReady, models: chatModels })
  // Opens the model picker (the chip in Casual and v5, else the Pro control row) when a send is blocked by the model (XS-02).
  const modelPickerRef = React.useRef<ModelSelectHandle>(null)
  useModelPickerOpenRequests(modelPickerRef) // the history review's "Switch model" (CC-02)
  const voiceChatModelOptions = React.useMemo(() => {
    const options = [
      {
        value: "",
        label: t("playground:voiceChat.useChatModel", "Use chat model")
      }
    ]
    for (const model of chatModels || []) {
      const providerLabel = getProviderDisplayName(model.provider || "")
      const modelLabel = model.nickname || model.model || model.name
      const label = providerLabel
        ? `${providerLabel} - ${modelLabel}`
        : modelLabel
      options.push({
        value: model.model || model.name,
        label
      })
    }
    return options
  }, [chatModels, t])
  const availableChatModelIds = React.useMemo(
    () => buildAvailableChatModelIds(chatModels),
    [chatModels]
  )
  // STT settings consolidated into a single hook
  const sttSettings = useSttSettings()
  const {
    voiceChatEnabled,
    setVoiceChatEnabled,
    voiceChatModel,
    setVoiceChatModel,
    voiceChatPauseMs,
    setVoiceChatPauseMs,
    voiceChatTriggerPhrases,
    setVoiceChatTriggerPhrases,
    voiceChatAutoResume,
    setVoiceChatAutoResume,
    voiceChatBargeIn,
    setVoiceChatBargeIn,
    voiceChatTtsMode,
    setVoiceChatTtsMode
  } = useVoiceChatSettings()
  const voiceChatMessages = useVoiceChatMessages()
  const { config: canonicalConnectionConfig, loading: canonicalConnectionLoading } =
    useCanonicalConnectionConfig()
  const promptAssistBackendKey = React.useMemo(
    () =>
      canonicalConnectionLoading || !canonicalConnectionConfig
        ? null
        : buildChatSurfaceScopeKeyFromConfig(canonicalConnectionConfig),
    [canonicalConnectionConfig, canonicalConnectionLoading]
  )
  const promptAssistAuthorizationRevision = React.useMemo(
    () =>
      canonicalConnectionLoading || !canonicalConnectionConfig
        ? null
        : derivePromptAssistAuthorizationRevision(canonicalConnectionConfig),
    [canonicalConnectionConfig, canonicalConnectionLoading]
  )
  const [ttsProvider] = useStorage("ttsProvider", "browser")
  const [tldwTtsModel] = useStorage("tldwTtsModel", "kokoro")
  const [tldwTtsVoice] = useStorage("tldwTtsVoice", "af_heart")
  const [tldwTtsSpeed] = useStorage("tldwTtsSpeed", 1)
  const [tldwTtsResponseFormat] = useStorage("tldwTtsResponseFormat", "mp3")
  const [openAITTSModel] = useStorage("openAITTSModel", "tts-1")
  const [openAITTSVoice] = useStorage("openAITTSVoice", "alloy")
  const [elevenLabsModel] = useStorage("elevenLabsModel", "")
  const [elevenLabsVoiceId] = useStorage("elevenLabsVoiceId", "")
  const [speechPlaybackSpeed] = useStorage("speechPlaybackSpeed", 1)
  const [voiceChatTriggerInput, setVoiceChatTriggerInput] = React.useState(
    voiceChatTriggerPhrases.join(", ")
  )
  React.useEffect(() => {
    setVoiceChatTriggerInput(voiceChatTriggerPhrases.join(", "))
  }, [voiceChatTriggerPhrases])
  const queuedQuickIngestCount = useQuickIngestStore((s) => s.queuedCount)
  const quickIngestHadFailure = useQuickIngestStore((s) => s.hadRecentFailure)
  const uiMode = useUiModeStore((state) => state.mode)
  const isProMode = uiMode === "pro"
  const { replyTarget, clearReplyTarget, ragPinnedResults } = useStoreMessageOption(
    (state) => ({
      replyTarget: state.replyTarget,
      clearReplyTarget: state.clearReplyTarget,
      ragPinnedResults: state.ragPinnedResults
    }),
    shallow
  )
  const composerPadding = SPACING.COMPOSER_PADDING
  const composerGap = getComposerGap(isProMode)
  const cardPadding = SPACING.CARD_PADDING
  const textareaMaxHeight = isProMode
    ? COMPOSER_CONSTANTS.TEXTAREA_MAX_HEIGHT_PRO
    : COMPOSER_CONSTANTS.TEXTAREA_MAX_HEIGHT_CASUAL
  const textareaMinHeight = isProMode
    ? COMPOSER_CONSTANTS.TEXTAREA_MIN_HEIGHT_PRO
    : COMPOSER_CONSTANTS.TEXTAREA_MIN_HEIGHT_CASUAL
  const storageKey = draftKey || STORAGE_KEYS.SIDEPANEL_CHAT_DRAFT
  const draftAddress = useStoreMessageOption(state => state.chatDraftAddress)
  const sourceDraftRevision = useStoreMessageOption(state => state.chatDraftRevision)
  const draftTransition = useStoreMessageOption(state => state.chatDraftTransition)
  React.useLayoutEffect(() => {
    if (!useStoreMessageOption.getState().chatDraftAddress) useStoreMessageOption.getState().startNewChatDraft()
  }, [draftAddress])
  // Shared primitive: form state + draft persistence.
  // See apps/packages/ui/src/components/Chat/composer/hooks/useComposerText.ts.
  // Sidepanel keeps its existing local `textAreaFocus` below for legacy flows.
  // Prompt assist alone uses the shared helper's mobile keyboard guard.
  const {
    form,
    messageRevision,
    promptAssistMutation,
    beginPromptAssistReset,
    restorePromptAssistAttempt,
    markPromptAssistAttemptSaved,
    promptAssistSavedAttemptId,
    textAreaFocus: promptAssistReturnFocus,
    draftSaved,
    draftReady,
    draftOwnerVerificationState,
    retryDraftOwnerVerification,
    draftOwnerKey,
    isDraftOwnerCurrent,
    captureCompletionGuard,
    captureDraftOwnership,
    captureStopGuard,
    retainCurrentDraft,
    clearDraft,
    creationRecovery,
    reviewCreatedChat,
    copyCreationText,
    listRetainedDrafts,
    copyRetainedDraft
  } = useComposerText({
    draftKey: draftAddress ? conversationDraftKey(storageKey, draftAddress) : storageKey,
    draftAddress: draftAddress ?? undefined,
    recoverySurface: "tldw:sidepanelChatDraft",
    recoverySurfaceTabs: true,
    draftEnabled: draftAddress !== null,
    tabScopedDraft: true,
    bindFromDraftKey: draftAddress && draftTransition?.kind === "bind" && draftTransition.sourceAddress &&
      draftTransition.destinationKey === chatDraftAddressKey(draftAddress)
      ? conversationDraftKey(storageKey, draftTransition.sourceAddress) : undefined,
    textareaRef,
    isProMode
  })

  // Experimental Primer composer wire-up — opt in via ?nextgenComposer=1
  // query param OR the Settings "Enable new composer" toggle. Mirrors
  // the Playground integration: when ON, renders <ChatComposer> via the
  // shared message + submitForm pipeline.
  //
  // URL flag is mount-static; the toggle uses the live-syncing hook so
  // cross-tab flips update this surface without a reload.
  const [urlFlagEnabled] = React.useState(() => {
    if (typeof window === "undefined") return false
    try {
      const params = new URLSearchParams(window.location.search)
      return params.get("nextgenComposer") === "1"
    } catch {
      return false
    }
  })
  const [toggleEnabled] = useComposerEnabledPreference()
  const nextgenComposerEnabled = urlFlagEnabled || toggleEnabled
  const [nextgenComposerVariant] = useComposerVariantPreference()
  const isNextgenV5Composer =
    nextgenComposerEnabled && nextgenComposerVariant === "v5"
  const composerCardClass = isNextgenV5Composer
    ? "relative flex min-h-0 w-full min-w-0 max-w-[64rem] flex-col rounded-[22px] duration-100"
    : `relative flex min-h-0 w-full min-w-0 max-w-[64rem] flex-col rounded-3xl border border-border/80 bg-surface/95 shadow-card backdrop-blur-lg duration-100 ${cardPadding}`
  const { deferredInput: deferredComposerInput } = useDeferredComposerInput(
    form.values.message || ""
  )
  const renderPerfTrackerRef = React.useRef(
    createRenderPerfTracker({
      enabled: Boolean((globalThis as any).__TLDW_CHAT_PERF__)
    })
  )
  const onComposerRenderProfile = React.useCallback<React.ProfilerOnRenderCallback>(
    (id, phase, actualDuration, baseDuration, startTime, commitTime) => {
      renderPerfTrackerRef.current.onRender(
        String(id),
        phase,
        actualDuration,
        baseDuration,
        startTime,
        commitTime
      )
    },
    []
  )
  const wrapComposerProfile = React.useCallback(
    (id: string, node: React.ReactNode): React.ReactNode => {
      if (!renderPerfTrackerRef.current.isEnabled()) {
        return node
      }
      return (
        <React.Profiler id={id} onRender={onComposerRenderProfile}>
          {node}
        </React.Profiler>
      )
    },
    [onComposerRenderProfile]
  )
  React.useEffect(() => {
    const tracker = renderPerfTrackerRef.current
    if (!tracker.isEnabled() || typeof window === "undefined") {
      return
    }
    ;(window as any).__TLDW_SIDEPANEL_CHAT_RENDER_PERF_SNAPSHOT__ = () =>
      tracker.snapshot()
    ;(window as any).__TLDW_SIDEPANEL_CHAT_RENDER_PERF_SUMMARY__ = () =>
      tracker.summarize()
    ;(window as any).__TLDW_SIDEPANEL_CHAT_RENDER_PERF_CLEAR__ = () =>
      tracker.clear()
    return () => {
      delete (window as any).__TLDW_SIDEPANEL_CHAT_RENDER_PERF_SNAPSHOT__
      delete (window as any).__TLDW_SIDEPANEL_CHAT_RENDER_PERF_SUMMARY__
      delete (window as any).__TLDW_SIDEPANEL_CHAT_RENDER_PERF_CLEAR__
    }
  }, [])
  const messageInputProps = form.getInputProps("message")
  const [knowledgeMentionActive, setKnowledgeMentionState] = React.useState(false)
  const knowledgeMentionRevision = React.useRef(0)
  const setKnowledgeMentionActive = React.useCallback((active: boolean) => {
    knowledgeMentionRevision.current++
    setKnowledgeMentionState(active)
  }, [])
  const [knowledgePanelOpen, setKnowledgePanelOpen] = React.useState(false)
  const imageValueRef = React.useRef(form.values.image)
  React.useEffect(() => {
    imageValueRef.current = form.values.image
  }, [form.values.image])
  const [contextFiles, setContextFiles] = React.useState<UploadedFile[]>([])
  const currentDocumentSelectionKey =
    documentProcessingSelectionKey(contextFiles)
  const currentDocumentSelectionKeyRef = React.useRef(
    currentDocumentSelectionKey
  )
  const sidepanelDocumentPreparationRef = React.useRef<{
    controller: AbortController
    selectionKey: string
    isCurrent: () => boolean
  } | null>(null)
  currentDocumentSelectionKeyRef.current = currentDocumentSelectionKey
  React.useEffect(() => {
    const active = sidepanelDocumentPreparationRef.current
    if (active && (active.selectionKey !== currentDocumentSelectionKey || !isConnectionReady || !active.isCurrent())) {
      active.controller.abort()
      if (sidepanelDocumentPreparationRef.current === active) sidepanelDocumentPreparationRef.current = null
    }
  }, [currentDocumentSelectionKey, isConnectionReady, sourceDraftRevision])
  React.useEffect(
    () => () => sidepanelDocumentPreparationRef.current?.controller.abort(),
    []
  )
  const documentWebUiHandoffRef = React.useRef<AbortController | null>(null)
  React.useLayoutEffect(() => () => documentWebUiHandoffRef.current?.abort(), [])
  const [mentionActiveIndex, setMentionActiveIndex] = React.useState(0)
  const [dictationAutoFallbackEnabled] = useStorage(
    "dictation_auto_fallback",
    false
  )
  const [dictationModeOverride] = useStorage<DictationModePreference | null>(
    "dictationModeOverride",
    null
  )
  // Voice/dictation orchestration is wired below via `useComposerVoiceChat`,
  // after `canUseServerStt` and `speechToTextLanguage` are computed.

  const {
    tabMentionsEnabled,
    mentionPosition,
    filteredTabs,
    availableTabs,
    selectedDocuments,
    handleTextChange,
    insertMention,
    closeMentions,
    addDocument,
    removeDocument,
    clearSelectedDocuments,
    clearSubmittedDocuments,
    reloadTabs,
    handleMentionsOpen
  } = useTabMentions(textareaRef, { includeActive: true })

  const hasWarnedPrivateMode = React.useRef(false)

  // Warn Firefox private mode users on mount that data won't persist
  React.useEffect(() => {
    if (!isFireFoxPrivateMode || hasWarnedPrivateMode.current) return
    hasWarnedPrivateMode.current = true
    notification.warning({
      message: t(
        "sidepanel:errors.privateModeTitle",
        "tldw Assistant can't save data"
      ),
      description: t(
        "sidepanel:errors.privateModeDescription",
        "Firefox Private Mode does not support saving chat history. Your conversations won't be saved."
      ),
      duration: 6
    })
  }, [isFireFoxPrivateMode, notification, t])

  // tldw WS STT
  const {
    connect: sttConnect,
    sendAudio,
    close: sttClose,
    connected: sttConnected,
    lastError: sttError
  } = useTldwStt()
  const {
    start: micStart,
    stop: micStop,
    active: micActive
  } = useMicStream((chunk) => {
    try {
      sendAudio(chunk)
    } catch {}
  })
  const [wsSttActive, setWsSttActive] = React.useState(false)
  const [ingestOpen, setIngestOpen] = React.useState(false)
  const [autoProcessQueuedIngest, setAutoProcessQueuedIngest] =
    React.useState(false)
  const {
    quickIngestSession,
    createDraftQuickIngestSession,
    upsertQuickIngestSession,
    showQuickIngestSession,
    hideQuickIngestSession
  } = useQuickIngestSessionStore(
    (state) => ({
      quickIngestSession: state.session,
      createDraftQuickIngestSession: state.createDraftSession,
      upsertQuickIngestSession: state.upsertSession,
      showQuickIngestSession: state.showSession,
      hideQuickIngestSession: state.hideSession
    }),
    shallow
  )
  const shouldRenderQuickIngest = ingestOpen || Boolean(quickIngestSession)
  const quickIngestBtnRef = React.useRef<HTMLButtonElement>(null)
  const { uxState } = useConnectionUxState()
  const { capabilities, loading: capsLoading } = useServerCapabilities()
  const hasServerVoiceChat =
    isConnectionReady &&
    !capsLoading &&
    Boolean(capabilities?.hasVoiceChat ?? capabilities?.hasAudio)
  const hasServerStt =
    isConnectionReady &&
    !capsLoading &&
    Boolean(capabilities?.hasStt ?? capabilities?.hasAudio)
  const shouldProbeAudioHealth = React.useMemo(
    () =>
      shouldProbeVoiceConversationAudioHealth({
        isConnectionReady,
        hasServerVoiceChat,
        hasServerStt,
        optionalAudioHealthEnabled: audioHealthEnabled
      }),
    [
      audioHealthEnabled,
      hasServerStt,
      hasServerVoiceChat,
      isConnectionReady
    ]
  )
  const {
    healthState: audioHealthState,
    sttHealthState,
    hasVoiceConversationTransport
  } = useTldwAudioStatus({
    enabled: shouldProbeAudioHealth,
    ttsProvider,
    tldwTtsModel
  })
  const canUseServerAudio =
    hasServerVoiceChat && audioHealthState !== "unhealthy"
  const canUseServerStt = hasServerStt && sttHealthState !== "unhealthy"
  // `hasVoiceInputControls` is computed below, after `useComposerVoiceChat`
  // exposes `browserSupportsSpeechRecognition`.
  const voiceConversationTtsConfig = React.useMemo(
    () =>
      resolveVoiceConversationTtsConfig({
        ttsProvider,
        tldwTtsModel,
        tldwTtsVoice,
        tldwTtsSpeed,
        tldwTtsResponseFormat,
        openAITTSModel,
        openAITTSVoice,
        elevenLabsModel,
        elevenLabsVoiceId,
        speechPlaybackSpeed,
        voiceChatTtsMode
      }),
    [
      elevenLabsModel,
      elevenLabsVoiceId,
      openAITTSModel,
      openAITTSVoice,
      speechPlaybackSpeed,
      tldwTtsModel,
      tldwTtsResponseFormat,
      tldwTtsSpeed,
      tldwTtsVoice,
      ttsProvider,
      voiceChatTtsMode
    ]
  )
  const voiceConversationAvailability = React.useMemo(
    () =>
      resolveVoiceConversationAvailability({
        isConnectionReady: isConnectionReady && !canonicalConnectionLoading,
        hasVoiceConversationTransport,
        authReady: isVoiceConversationAuthReady({
          serverUrl: canonicalConnectionConfig?.serverUrl,
          authMode: canonicalConnectionConfig?.authMode,
          authSource: canonicalConnectionConfig?.authSource,
          apiKey: canonicalConnectionConfig?.apiKey,
          accessToken: canonicalConnectionConfig?.accessToken
        }),
        sttHealthState,
        ttsHealthState: audioHealthState,
        selectedModel: String(voiceChatModel || "").trim(),
        allowBackendDefaultModel: true,
        ttsConfigReady: voiceConversationTtsConfig.ok
      }),
    [
      audioHealthState,
      canonicalConnectionConfig?.apiKey,
      canonicalConnectionConfig?.authMode,
      canonicalConnectionConfig?.authSource,
      canonicalConnectionConfig?.accessToken,
      canonicalConnectionConfig?.serverUrl,
      canonicalConnectionLoading,
      hasVoiceConversationTransport,
      isConnectionReady,
      sttHealthState,
      voiceChatModel,
      voiceConversationTtsConfig.ok
    ]
  )
  const voiceChatAvailable = voiceConversationAvailability.available

  const voiceChat = useVoiceChatStream({
    active: voiceChatEnabled && voiceChatAvailable,
    onTranscript: (text) => {
      voiceChatMessages.beginTurn(text)
    },
    onAssistantDelta: (delta) => {
      voiceChatMessages.appendAssistantDelta(delta)
    },
    onAssistantMessage: (text) => {
      void voiceChatMessages.finalizeAssistant(text)
    },
    onError: (msg, cause) => {
      const runtimeError = normalizeVoiceConversationRuntimeError(msg)
      notification.error({
        message: t("playground:voiceChat.errorTitle", "Voice chat error"),
        description: describeVoiceConversationError(runtimeError, cause, t)
      })
      void voiceChatMessages.failTurn(runtimeError.reason)
      setVoiceChatEnabled(false)
    },
    onWarning: (warningType) => {
      notification.warning({
        message: t("playground:voiceChat.warningTitle", "Voice chat warning"),
        description: describeVoiceConversationWarning(warningType, t)
      })
    }
  })

  React.useEffect(() => {
    setOptionalPanelVisible("audio-health", voiceChatEnabled)
    if (voiceChatEnabled) {
      markOptionalPanelEngaged("audio-health")
    }

    return () => {
      setOptionalPanelVisible("audio-health", false)
    }
  }, [markOptionalPanelEngaged, setOptionalPanelVisible, voiceChatEnabled])

  const [debouncedPlaceholder, setDebouncedPlaceholder] = React.useState<string>(
    `${t("playground:composer.calmPlaceholder", "Write a message…")} (${composerShortcutHint(t, false)})`
  )
  const placeholderTimeoutRef = React.useRef<ReturnType<typeof setTimeout> | null>(null)
  const {
    onSubmit: submitMessageAction,
    effectiveAssistantState: messageAssistantState,
    setSelectedAssistant,
    selectedModel,
    setSelectedModel,
    chatMode,
    stopStreamingRequest,
    streaming,
    isProcessing,
    setChatMode,
    webSearch,
    setWebSearch,
    selectedQuickPrompt,
    setSelectedQuickPrompt,
    selectedSystemPrompt,
    setSelectedSystemPrompt,
    speechToTextLanguage,
    useOCR,
    setUseOCR,
    defaultInternetSearchOn,
    defaultChatWithWebsite,
    temporaryChat,
    setTemporaryChat,
    toolChoice,
    setToolChoice,
    historyId,
    history,
    chatLoopState = {
      status: "idle",
      pendingApprovals: [],
      inflightToolCallIds: []
    },
    messages,
    clearChat,
    queuedMessages,
    setQueuedMessages,
    serverChatId,
    conversationMetadata
  } = useMessage()
  const stopStreamingFromUi = useExplicitStopFocus(
    stopStreamingRequest,
    captureStopGuard
  )
  const greetingSubmitGateRef = React.useRef<() => boolean>(() => false)
  const personaSubmitDisabledReasonRef = React.useRef<string | null>(null)
  const getSubmitDisabledReason = React.useCallback(() => personaSubmitDisabledReasonRef.current ??
    (greetingSubmitGateRef.current() ? t("sidepanel:greetingPicker.startingHelp", "Saving the character’s opening. Your message has not been sent.") : null), [t])
  const onSubmit = React.useCallback((input: Parameters<typeof submitMessageAction>[0]) => {
    const reason = getSubmitDisabledReason()
    return reason ? Promise.resolve({ status: "skipped" as const, reason }) : submitMessageAction(input)
  }, [getSubmitDisabledReason, submitMessageAction])
  const { captureQueuedDispatchGuard } = conversationMetadata
  const currentChatApiProvider = useStoreChatModelSettings(
    (state) => state.apiProvider
  )
  const serverChatAssistantKind = useStoreMessageOption(
    (state) => state.serverChatAssistantKind
  )
  const serverChatAssistantId = useStoreMessageOption(
    (state) => state.serverChatAssistantId
  )
  const serverChatCharacterId = useStoreMessageOption(
    (state) => state.serverChatCharacterId
  )
  const { settings: conversationContextSettings, updateSettings } =
    useChatSettingsRecord({
      historyId,
      serverChatId
    })
  const effectiveAssistantState = React.useMemo(
    () => messageAssistantState ??
      resolveEffectiveAssistantState({
        tracked: {
          assistantKind: serverChatAssistantKind,
          assistantId: serverChatAssistantId,
          characterId: serverChatCharacterId
        },
        settings: conversationContextSettings ?? null
      }),
    [
      messageAssistantState,
      conversationContextSettings,
      serverChatAssistantId,
      serverChatAssistantKind,
      serverChatCharacterId
    ]
  )
  const sidepanelOverlayResumeStorageRef = React.useRef(
    createSafeStorage({ area: "local" })
  )
  const overlayResumeMarkerKey = React.useMemo(
    () => getSidepanelOverlayResumeMarkerKey(storageKey),
    [storageKey]
  )


  React.useEffect(() => {
    if (!overlayResumeMarkerKey) return

    const storage = sidepanelOverlayResumeStorageRef.current
    const syncOverlayResumeMarker = async () => {
      try {
        if (effectiveAssistantState.mode === "overlay") {
          await storage.set(overlayResumeMarkerKey, {
            updatedAt: new Date().toISOString()
          })
          return
        }
        await storage.remove(overlayResumeMarkerKey)
      } catch {
        // no-op
      }
    }

    void syncOverlayResumeMarker()
  }, [effectiveAssistantState.mode, overlayResumeMarkerKey])

  const hasImage = form.values.image.length > 0
  const replyLabel = replyTarget
    ? [
        t("common:replyingTo", "Replying to"),
        replyTarget.name ? `${replyTarget.name}:` : null,
        replyTarget.preview
      ]
        .filter(Boolean)
        .join(" ")
    : ""
  const pageContextActive = chatMode === "rag" && chatWithWebsiteEmbedding

  const greetingHistorySelection = useHistorySelectionContext()
  const personaHistoryUnavailable = isProtectedTrackedPersonaUnavailable(Boolean(greetingHistorySelection),
    effectiveAssistantState.mode === "tracked_persona" ? "persona" : null, "tracked")
  const personaSubmitDisabledReason = personaHistoryUnavailable
    ? t("option:assistant.trackedPersonaUnavailable", "Tracked persona chat is unavailable here. Use a persona prompt overlay in a regular chat, or choose a character for tracked chat.") : null
  personaSubmitDisabledReasonRef.current = personaSubmitDisabledReason
  const getHandoffInputRevision = form.getRevision
  const handoffInputRevision = getHandoffInputRevision()
  const handoffSourceKey = JSON.stringify([draftOwnerKey, historyId, serverChatId, draftAddress, sourceDraftRevision, handoffInputRevision])
  const handoffSelectionIsCurrent = React.useMemo(() => greetingHistorySelection?.fence() ?? (() => true), [greetingHistorySelection])
  const captureHandoffGuard = React.useCallback((includeInput = true) => {
    const expected = { chatDraftAddress: draftAddress, chatDraftRevision: sourceDraftRevision, historyId, serverChatId }
    return () => {
      const current = useStoreMessageOption.getState()
      return isDraftOwnerCurrent() && handoffSelectionIsCurrent() && (!includeInput || getHandoffInputRevision() === handoffInputRevision) &&
        current.chatDraftAddress === expected.chatDraftAddress && current.chatDraftRevision === expected.chatDraftRevision &&
        current.historyId === expected.historyId && current.serverChatId === expected.serverChatId
    }
  }, [handoffSelectionIsCurrent, isDraftOwnerCurrent, getHandoffInputRevision, handoffInputRevision, draftAddress, sourceDraftRevision, historyId, serverChatId])
  const openChatInWebUiWithDocumentHandoff = React.useCallback(async (webUiUrl?: string) => {
    if (!draftReady || !onOpenChatInWebUi) return false
    const sourceIsCurrent = captureHandoffGuard()
    if (!sourceIsCurrent() || currentDocumentSelectionKeyRef.current !== currentDocumentSelectionKey) return false
    documentWebUiHandoffRef.current?.abort()
    const controller = new AbortController()
    documentWebUiHandoffRef.current = controller
    const state = useStoreMessageOption.getState()
    const current = () => !controller.signal.aborted && documentWebUiHandoffRef.current === controller && sourceIsCurrent() &&
      currentDocumentSelectionKeyRef.current === currentDocumentSelectionKey
    const source: SidepanelWebUiOpenSource = { draft: form.getValues().message, state, isCurrent: current, webUiUrl }
    try {
      if (contextFiles.length === 0) {
        const opened = await onOpenChatInWebUi(undefined, source)
        return opened !== false && current()
      }
      const draft = await tldwClient.createDocumentUploadDraft({
        payload: { source: "sidepanel-chat-document-upload", files: contextFiles }
      })
      if (!current()) return false
      const opened = await onOpenChatInWebUi({ chatDocumentDraftId: draft.draft_id }, source)
      return opened !== false && current()
    } catch (error) {
      if (!current()) return false
      if (contextFiles.length === 0) throw error
      console.error("[Sidepanel] Failed to create document handoff draft:", error)
      notification.error({
        message: t("sidepanel:composer.documentHandoffFailedTitle", "Could not open documents in chat"),
        description: t("sidepanel:composer.documentHandoffFailedDescription", "Try again, or remove the files and open chat without them.")
      })
      return false
    }
  }, [draftReady, captureHandoffGuard, currentDocumentSelectionKey, contextFiles, form, notification, onOpenChatInWebUi, t])
  React.useLayoutEffect(() => () => onWebUiOpenReady?.(null), [onWebUiOpenReady])
  const trackedSelectionPendingRef = React.useRef<{
    isCurrent: () => boolean
  } | null>(null)
  React.useLayoutEffect(() => {
    trackedSelectionPendingRef.current = null
  }, [characterControlsOpen])
  const trackedSelectionViewRef = React.useRef({
    open: characterControlsOpen,
    ready: draftReady && isConnectionReady,
    streaming,
    model: selectedModel,
    models: chatModels,
    chatMode,
    documents: selectedDocuments,
    files: contextFiles,
    pageContext: pageContextActive,
    messageRevision,
    message: form.values.message,
    image: form.values.image
  })
  React.useLayoutEffect(() => {
    trackedSelectionViewRef.current = {
      open: characterControlsOpen,
      ready: draftReady && isConnectionReady,
      streaming,
      model: selectedModel,
      models: chatModels,
      chatMode,
      documents: selectedDocuments,
      files: contextFiles,
      pageContext: pageContextActive,
      messageRevision,
      message: form.values.message,
      image: form.values.image
    }
  }, [
    characterControlsOpen,
    draftReady,
    isConnectionReady,
    streaming,
    selectedModel,
    chatModels,
    chatMode,
    selectedDocuments,
    contextFiles,
    pageContextActive,
    messageRevision,
    form.values.message,
    form.values.image
  ])
  const handleTrackedAssistantSelection = React.useCallback(
    async (
      selection: AssistantSelection,
      callerIsCurrent?: () => boolean
    ): Promise<boolean> => {
      if (trackedSelectionPendingRef.current?.isCurrent()) return false
      const attempt = {
        isCurrent: () =>
          callerIsCurrent?.() !== false && characterMeta.isCurrent()
      }
      trackedSelectionPendingRef.current = attempt
      const source = useStoreMessageOption.getState()
      const session = usePlaygroundSessionStore.getState()
      const settings = useStoreChatModelSettings.getState()
      const tools = useMcpToolsStore.getState()
      const historyIsCurrent = greetingHistorySelection?.fence() ?? (() => true)
      const connectionGeneration = connectionGenerationRef.current
      const composerRevision = form.getRevision()
      const assistantRevision = getSelectedAssistantOperationRevision()
      let writingIdentity = false
      const readInputs = () => {
        const view = trackedSelectionViewRef.current
        const chat = useStoreMessageOption.getState()
        return [
          view.open,
          view.ready,
          view.streaming,
          view.model,
          view.models,
          view.chatMode,
          view.documents,
          view.files,
          view.pageContext,
          view.messageRevision,
          view.message,
          view.image,
          chat.selectedModel,
          chat.selectedModelRevision,
          chat.toolChoice,
          chat.history,
          chat.messages,
          chat.temporaryChat,
          chat.webSearch,
          chat.selectedSystemPrompt,
          chat.replyTarget,
          chat.messageSteeringMode,
          chat.messageSteeringForceNarrate,
          chat.messageSteeringRevision,
          chat.isProcessing,
          chat.streaming
        ]
      }
      const inputs = readInputs()
      let snapshot:
        | Awaited<ReturnType<typeof loadServicePromptSnapshot>>
        | undefined
      const isCurrent = () => {
        const chat = useStoreMessageOption.getState()
        const activeSession = usePlaygroundSessionStore.getState()
        return (
          trackedSelectionPendingRef.current === attempt &&
          callerIsCurrent?.() !== false &&
          characterMeta.isCurrent() &&
          historyIsCurrent() &&
          form.getRevision() === composerRevision &&
          (getSelectedAssistantOperationRevision() === assistantRevision ||
            (writingIdentity &&
              getSelectedAssistantOperationRevision() ===
                assistantRevision + 1)) &&
          connectionGenerationRef.current === connectionGeneration &&
          chat.chatDraftAddress === source.chatDraftAddress &&
          chat.chatDraftRevision === source.chatDraftRevision &&
          chat.historyId === source.historyId &&
          chat.serverChatId === source.serverChatId &&
          activeSession.restoreRevision === session.restoreRevision &&
          activeSession.sourceSelectionRevision ===
            session.sourceSelectionRevision &&
          useStoreChatModelSettings.getState() === settings &&
          useMcpToolsStore.getState() === tools &&
          !snapshot?.scopeSignal.aborted &&
          !snapshot?.scopeInvalidatedSignal.aborted &&
          readInputs().every((value, index) => value === inputs[index])
        )
      }
      attempt.isCurrent = isCurrent
      try {
        const view = trackedSelectionViewRef.current
        if (
          !view.open ||
          !view.ready ||
          view.streaming ||
          source.isProcessing ||
          source.streaming ||
          !isCurrent()
        )
          return false
        if (selection.kind === "persona" && greetingHistorySelection)
          throw new Error("native_history_persona_unsupported")
        if (selection.kind === "character") {
          const actor = createDefaultActorSettings()
          if (!isCurrent()) return false
          const steering = resolveMessageSteering({
            mode: source.messageSteeringMode,
            forceNarrate: source.messageSteeringForceNarrate
          })
          const prepared = validateNativeCharacterConfiguration({
            temporary:
              Boolean(
                source.temporaryChat &&
                  (source.history.length || source.messages.length)
              ) || source.historyId === "temp",
            image: view.image,
            model: view.model || "",
            currentModel: view.model,
            settings,
            toolChoice: source.toolChoice,
            clientToolCount: tools.tools.length,
            actorEnabled: actor?.isEnabled,
            unsupportedContext: Boolean(
              view.chatMode !== "normal" ||
                view.documents.length ||
                view.files.length ||
                view.pageContext ||
                source.webSearch ||
                source.selectedSystemPrompt ||
                source.replyTarget ||
                steering.continueAsUser ||
                steering.impersonateUser ||
                steering.forceNarrate
            )
          })
          if (
            !buildChatModelUsability({
              selectedModel: `${prepared.provider}:${prepared.model}`,
              availableModels: view.models,
              modelsLoading: !view.models,
              isServerConnected: true
            }).canSend
          )
            throw new Error("native_history_model_unavailable")
        }
        snapshot = await loadServicePromptSnapshot([])
        if (!isCurrent()) return false
        if (!(await retainCurrentDraft()))
          throw new Error("native_history_draft_not_retained")
        if (!isCurrent() || !requestSettingsNavigation("/") || !isCurrent())
          return false
        writingIdentity = true
        if (
          !(await setSelectedAssistant(selection, { isCurrent })) ||
          !isCurrent()
        )
          return false
        // The accepted transition reuses the full form's targeted reset. Response
        // settings and the source overlay record stay owned by their existing scopes.
        const address = freshChatDraftAddress(false)
        const revision = source.chatDraftRevision + 1
        if (
          !source.setChatDraftAddress(address, {
            sourceAddress: source.chatDraftAddress,
            expectedRevision: source.chatDraftRevision
          })
        )
          return false
        let historyId = source.historyId
        let serverChatId = source.serverChatId
        let restoreRevision = session.restoreRevision
        let selectionIsCurrent = () => true
        const destinationIsCurrent = () => {
          const current = useStoreMessageOption.getState()
          const activeSession = usePlaygroundSessionStore.getState()
          return (
            trackedSelectionPendingRef.current === attempt &&
            characterMeta.isCurrent() &&
            selectionIsCurrent() &&
            form.getRevision() === composerRevision &&
            connectionGenerationRef.current === connectionGeneration &&
            (getSelectedAssistantOperationRevision() === assistantRevision ||
              getSelectedAssistantOperationRevision() ===
                assistantRevision + 1) &&
            current.selectedModel === source.selectedModel &&
            current.selectedModelRevision === source.selectedModelRevision &&
            current.toolChoice === source.toolChoice &&
            current.chatDraftAddress === address &&
            current.chatDraftRevision === revision &&
            current.historyId === historyId &&
            current.serverChatId === serverChatId &&
            activeSession.restoreRevision === restoreRevision &&
            activeSession.sourceSelectionRevision ===
              session.sourceSelectionRevision &&
            useStoreChatModelSettings.getState() === settings &&
            useMcpToolsStore.getState() === tools &&
            !snapshot?.scopeSignal.aborted &&
            !snapshot?.scopeInvalidatedSignal.aborted
          )
        }
        if (!destinationIsCurrent()) return false
        restoreRevision++
        usePlaygroundSessionStore.getState().clearSession()
        if (!destinationIsCurrent()) return false
        greetingHistorySelection?.reset()
        if (!destinationIsCurrent()) return false
        selectionIsCurrent = greetingHistorySelection?.fence() ?? (() => true)
        historyId = null
        source.setHistoryId(null)
        if (!destinationIsCurrent()) return false
        serverChatId = null
        source.setServerChatId(null)
        if (!destinationIsCurrent()) return false
        for (const publish of [
          () => source.setHistory([]),
          () => source.setMessages([]),
          () => source.setIsFirstMessage(true),
          () => source.setIsLoading(false),
          () => source.setIsProcessing(false),
          () => source.setStreaming(false),
          () => source.clearReplyTarget(),
          () => source.setServerChatAssistantKind(selection.kind),
          () => source.setServerChatAssistantId(selection.id),
          () =>
            source.setServerChatCharacterId(
              selection.kind === "character" ? selection.id : null
            ),
          () => source.setServerChatMetaLoaded(false)
        ]) {
          if (!destinationIsCurrent()) return false
          publish()
        }
        return destinationIsCurrent()
      } catch (error) {
        if (isCurrent())
          notification.error({
            message: t("common:error", "Error"),
            description:
              error instanceof Error &&
              error.message === "native_history_persona_unsupported"
                ? t(
                    "playground:characterRail.nativePersonaUnavailable",
                    "Saved persona chats cannot start in this view. Use an overlay personality instead; your current chat and draft are still here."
                  )
                : nativeCharacterPreflightMessage(error, t) ??
                  t(
                    "playground:characterRail.selectionError",
                    "The assistant could not be selected. Your current chat and draft are still here; try choosing again."
                  )
          })
        return false
      } finally {
        snapshot?.release()
        if (trackedSelectionPendingRef.current === attempt)
          trackedSelectionPendingRef.current = null
      }
    },
    [
      characterMeta,
      form,
      greetingHistorySelection,
      notification,
      retainCurrentDraft,
      setSelectedAssistant,
      t
    ]
  )
  const getVisiblePageContextForHandoff = React.useCallback(
    () => readVisiblePageContextForHandoff(
      selectedDocuments,
      pageContextActive,
      () => browser.tabs.query({ active: true, currentWindow: true })
    ),
    [pageContextActive, selectedDocuments]
  )
  const contextChips = [
    ...(replyTarget && isProMode
      ? [
          {
            id: "reply",
            label: replyLabel,
            icon: <CornerUpLeft className="h-3 w-3 text-text-subtle" />,
            onRemove: clearReplyTarget,
            removeLabel: t("common:clearReply", "Clear reply target")
          }
        ]
      : []),
    ...(isChatWithPageActive(chatMode)
      ? [
          {
            id: "page-context",
            label: t("sidepanel:composer.pageContext", "Current page"),
            icon: <Globe className="h-3 w-3 text-text-subtle" />,
            onRemove: () => setChatMode("normal"),
            removeLabel: t(
              "sidepanel:composer.removePageContext",
              "Remove page context"
            )
          }
        ]
      : []),
    ...selectedDocuments.map((doc) => ({
      id: `tab-${doc.id}`,
      label: doc.title,
      icon: <Globe className="h-3 w-3 text-text-subtle" />,
      onRemove: () => removeDocument(doc.id),
      removeLabel: t("sidepanel:composer.removeDocument", "Remove page")
    })),
    ...(knowledgeMentionActive
      ? [
          {
            id: "knowledge",
            label: t("sidepanel:composer.knowledgeContext", "Knowledge base"),
            icon: <Search className="h-3 w-3 text-text-subtle" />,
            onRemove: () => {
              setKnowledgeMentionActive(false)
              window.dispatchEvent(new CustomEvent("tldw:toggle-rag"))
            },
            removeLabel: t(
              "sidepanel:composer.removeKnowledge",
              "Remove knowledge context"
            )
          }
        ]
      : []),
    ...contextFiles.map((file) => ({
      id: `file-${file.id}`,
      label: file.filename,
      icon: <FileText className="h-3 w-3 text-text-subtle" />,
      onRemove: () =>
        setContextFiles((prev) => prev.filter((item) => item.id !== file.id)),
      removeLabel: t("sidepanel:composer.removeFile", "Remove file")
    })),
    ...(hasImage
      ? [
          {
            id: "image",
            label: form.values.imageFilename || t("playground:actions.upload", "Attach image"),
            previewSrc: form.values.image,
            onRemove: () => {
              form.setFieldValue("image", "")
            },
            removeLabel: t(
              "sidepanel:composer.removeImage",
              "Remove uploaded image"
            )
          }
        ]
      : [])
  ]

  const sendButtonTitle = !isConnectionReady
    ? (t(
        "playground:composer.connectToSend",
        "Connect to your tldw server to start chatting."
      ) as string)
    : sendWhenEnter
      ? (t("playground:sendWhenEnter") as string)
      : undefined

  // Sidepanel is image-only — images are read to base64 and written to the
  // form; non-images trigger a toast. The shared primitive centralizes
  // the decision tree (unsupported-type check, image vs non-image branch,
  // base64 encoding); we supply Sidepanel-specific toast callbacks.
  const attachmentHandler = useComposerAttachments({
    chatMode: "normal",
    captureImageOwnership: () => captureDraftOwnership().isImageCurrent,
    setImageField: (base64) => form.setFieldValue("image", base64),
    onImageAccepted: (file) => {
      form.setFieldValue("imageFilename", file.name)
      message.success({
        content: t("sidepanel:composer.imageUploaded", {
          defaultValue: "Image added: {{name}}",
          name:
            file.name.length > 20
              ? `${file.name.slice(0, 17)}...`
              : file.name
        }),
        duration: 2
      })
    },
    onNonImageRejected: () => {
      message.error({
        content: t(
          "sidepanel:composer.imageTypeError",
          "Please select an image file"
        ),
        duration: 3
      })
    },
    onImageReadError: () => {
      message.error({
        content: t(
          "sidepanel:composer.imageUploadError",
          "This image could not be opened. Choose a valid image file."
        ),
        duration: 3
      })
    },
  })
  const onInputChange = attachmentHandler.onInputChange
  const openUploadDialog = attachmentHandler.handleDocumentUpload
  const textAreaFocus = React.useCallback(() => {
    if (textareaRef.current) {
      textareaRef.current.focus()
    }
  }, [])

  // When sidepanel connection transitions to CONNECTED, focus the composer
  useFocusComposerOnConnect(phase)

  // Voice/dictation orchestration — delegates the full browser+server STT
  // pipeline (source preferences, capture plan, strategy, diagnostics,
  // toggle handler, transcript streaming) to the shared composer primitive.
  // Sidepanel writes transcripts straight into the message field; it does
  // not auto-submit on dictation end.
  const {
    isListening,
    browserSupportsSpeechRecognition,
    isServerDictating,
    stopServerDictation,
    dictationAudioSourcePreference,
    setDictationAudioSourcePreference,
    dictationResolvedSourceKind: resolvedDictationSourceKind,
    audioInputDevices,
    speechAvailable,
    speechUsesServer,
    stopListening,
    handleDictationToggle
  } = useComposerVoiceChat({
    surface: "sidepanel",
    canUseServerStt,
    speechToTextLanguage,
    sttSettings,
    dictationModeOverride,
    dictationAutoFallbackEnabled: Boolean(dictationAutoFallbackEnabled),
    onTranscript: (text) => {
      const nextMessage = appendDictationTranscript(form.values.message, text)
      form.setFieldValue("message", nextMessage)
    }
  })
  const hasVoiceInputControls =
    browserSupportsSpeechRecognition || hasServerStt || hasServerVoiceChat

  // Composer window events hook
  const handleOpenQuickIngest = React.useCallback((detail?: QuickIngestOpenDetail) => {
    const seed = createQuickIngestSessionSeedFromOpenDetail(detail)
    setAutoProcessQueuedIngest(false)
    if (quickIngestSession) {
      if (seed) {
        upsertQuickIngestSession(seed)
      }
      showQuickIngestSession()
    } else {
      createDraftQuickIngestSession(seed ?? undefined)
    }
    setIngestOpen(true)
    requestAnimationFrame(() => {
      quickIngestBtnRef.current?.focus()
    })
  }, [
    createDraftQuickIngestSession,
    quickIngestSession,
    showQuickIngestSession,
    upsertQuickIngestSession
  ])

  const {
    openActorSettings,
    setOpenActorSettings,
    openModelSettings,
    setOpenModelSettings,
    modelSettingsPresent,
    completeModelSettingsClose,
    documentGeneratorOpen,
    setDocumentGeneratorOpen,
    documentGeneratorSeed,
    setDocumentGeneratorSeed
  } = useComposerEvents({
    serverChatId,
    onFocusComposer: textAreaFocus,
    onOpenQuickIngest: handleOpenQuickIngest
  })

  // Temporary chat toggle hook
  const { handleToggleTemporaryChat } = useTemporaryChatToggle({
    temporaryChat,
    setTemporaryChat,
    messagesLength: messages.length,
    clearChat
  })
  const temporaryChatLocked = temporaryChat && messages.length > 0
  const {
    persistenceTooltip,
    persistenceControlLabel,
    persistencePillLabel: temporaryChatToggleLabel
  } = usePersistenceMode({ temporaryChat, serverChatId })

  // Character selection state
  const storedCharacterId = React.useMemo(
    () => resolveCharacterSelectionId(storedCharacter),
    [storedCharacter]
  )
  const localDefaultCharacterId = React.useMemo(
    () => resolveCharacterSelectionId(defaultCharacter),
    [defaultCharacter]
  )
  const serverDefaultCharacterId = defaultCharacterPreference?.defaultCharacterId
  const effectiveDefaultCharacter = React.useMemo<Character | null>(() => {
    if (typeof serverDefaultCharacterId === "undefined") {
      return defaultCharacter
    }
    if (!serverDefaultCharacterId) {
      return null
    }
    if (
      localDefaultCharacterId === serverDefaultCharacterId &&
      defaultCharacter
    ) {
      return defaultCharacter
    }
    return { id: serverDefaultCharacterId } as Character
  }, [
    defaultCharacter,
    localDefaultCharacterId,
    serverDefaultCharacterId
  ])
  const effectiveDefaultCharacterId = React.useMemo(
    () => resolveCharacterSelectionId(effectiveDefaultCharacter),
    [effectiveDefaultCharacter]
  )
  const isFreshChat = React.useMemo(
    () => isFreshChatState(serverChatId, messages.length),
    [messages.length, serverChatId]
  )
  const defaultCharacterBootstrapAppliedRef = React.useRef(false)
  const previousFreshChatRef = React.useRef(isFreshChat)
  const [selectedCharacterId, setSelectedCharacterId] = React.useState<
    string | null
  >(storedCharacterId)
  // XP-09: the one "Open in full page" action; the header runs it through onWebUiOpenReady.
  const fullPage = useSidepanelOpenFullPage({ draftReady, draftText: form.values.message, handoffSourceKey, captureHandoffGuard,
    hasVisiblePageContext: pageContextActive || selectedDocuments.length > 0, getVisiblePageContext: getVisiblePageContextForHandoff,
    selectedCharacterId, openInWebUi: onOpenChatInWebUi ? openChatInWebUiWithDocumentHandoff : undefined, hasConversation: Boolean(historyId || serverChatId) && !temporaryChat,
    hasAttachments: contextFiles.length > 0 || Boolean(form.values.image), draftOwnerState: draftOwnerVerificationState })
  React.useLayoutEffect(() => { onWebUiOpenReady?.(draftReady ? fullPage.open : null, { description: fullPage.description, notReadyReason: fullPage.disabledReason }) },
    [draftReady, fullPage.open, fullPage.description, fullPage.disabledReason, onWebUiOpenReady])

  React.useEffect(() => {
    setSelectedCharacterId((prev) =>
      prev === storedCharacterId ? prev : storedCharacterId
    )
  }, [storedCharacterId])

  React.useEffect(() => {
    if (typeof serverDefaultCharacterId === "undefined") return

    if (!serverDefaultCharacterId) {
      if (localDefaultCharacterId) {
        void setDefaultCharacter(null)
      }
      return
    }

    if (localDefaultCharacterId === serverDefaultCharacterId) return
    void setDefaultCharacter({ id: serverDefaultCharacterId } as Character)
  }, [
    localDefaultCharacterId,
    serverDefaultCharacterId,
    setDefaultCharacter
  ])

  React.useEffect(() => {
    defaultCharacterBootstrapAppliedRef.current = false
  }, [effectiveDefaultCharacterId])

  React.useEffect(() => {
    if (
      shouldResetDefaultCharacterBootstrap(
        previousFreshChatRef.current,
        isFreshChat
      )
    ) {
      defaultCharacterBootstrapAppliedRef.current = false
    }
    previousFreshChatRef.current = isFreshChat
  }, [isFreshChat])

  React.useEffect(() => {
    if (characterMeta?.isLoading || defaultCharacterMeta.isLoading || !effectiveDefaultCharacter || !effectiveDefaultCharacterId) return
    if (
      !shouldApplyDefaultCharacter({
        defaultCharacterId: effectiveDefaultCharacterId,
        selectedCharacterId: storedCharacterId,
        isFreshChat,
        hasAppliedInSession: defaultCharacterBootstrapAppliedRef.current
      })
    ) {
      return
    }

    defaultCharacterBootstrapAppliedRef.current = true
    void setStoredCharacter(effectiveDefaultCharacter)
  }, [
    characterMeta?.isLoading,
    defaultCharacterMeta.isLoading,
    effectiveDefaultCharacter,
    effectiveDefaultCharacterId,
    isFreshChat,
    setStoredCharacter,
    storedCharacterId
  ])

  const conversationContextComposition = useConversationContextComposition({
    draftMessage: form.values.message,
    selection: {
      chatId: serverChatId ?? undefined,
      characterId: selectedCharacterId,
      worldBookIds: [],
      dictionaryIds: []
    },
    settings: conversationContextSettings,
    enabled: !isSavedRoleplayConversation(greetingHistorySelection),
    debounceMs: 250,
    updateSettings
  })

  const {
    filteredSlashCommands,
    showSlashMenu,
    slashActiveIndex,
    setSlashActiveIndex,
    applySlashCommand,
    handleSlashCommandSelect
  } = useSlashCommands({
    chatMode,
    webSearch,
    setChatMode,
    setWebSearch,
    onOpenModelSettings: () => setOpenModelSettings(true),
    inputValue: form.values.message,
    setInputValue: (value) => form.setFieldValue("message", value)
  })

  const handleSlashCommandPick = React.useCallback(
    (command: SlashCommandItem) => {
      handleSlashCommandSelect(command)
      requestAnimationFrame(() => textareaRef.current?.focus())
    },
    [handleSlashCommandSelect, textareaRef]
  )

  const removeMentionToken = React.useCallback(() => {
    if (!mentionPosition || !textareaRef.current) return
    const current = form.values.message || ""
    const before = current.substring(0, mentionPosition.start)
    const after = current.substring(mentionPosition.end)
    const nextValue = before + after
    form.setFieldValue("message", nextValue)
    requestAnimationFrame(() => {
      textareaRef.current?.focus()
      textareaRef.current?.setSelectionRange(
        mentionPosition.start,
        mentionPosition.start
      )
    })
    closeMentions()
  }, [closeMentions, form, mentionPosition, textareaRef])

  const handleCurrentPageMention = React.useCallback(async () => {
    try {
      const tabs = await browser.tabs.query({
        active: true,
        currentWindow: true
      })
      const activeTab = tabs.find((tab) => tab.id && tab.title && tab.url)
      if (!activeTab) {
        console.error("[Sidepanel] No active tab found for page mention.")
        return
      }
      const tabInfo: TabInfo = {
        id: activeTab.id!,
        title: activeTab.title!,
        url: activeTab.url!,
        favIconUrl: activeTab.favIconUrl
      }
      addDocument(tabInfo)
    } catch (error) {
      console.error("[Sidepanel] Failed to fetch active tab for mention:", error)
    } finally {
      removeMentionToken()
    }
  }, [addDocument, removeMentionToken])

  const handleKnowledgeMention = React.useCallback(() => {
    setKnowledgeMentionActive(true)
    window.dispatchEvent(new CustomEvent("tldw:toggle-rag"))
    removeMentionToken()
  }, [removeMentionToken, setKnowledgeMentionActive])

  const handleFileMention = React.useCallback(() => {
    contextFileInputRef.current?.click()
    removeMentionToken()
  }, [removeMentionToken])

  const handleContextFileChange = React.useCallback(
    async (event: React.ChangeEvent<HTMLInputElement>) => {
      const files = Array.from(event.target.files || [])
      if (files.length === 0) return
      const oversized = files.find(
        (file) => file.size > maxContextFileSizeBytes
      )
      if (oversized) {
        notification.error({
          message: t("option:upload.fileTooLargeTitle", "File Too Large"),
          description: t(
            "option:upload.fileTooLargeDescription",
            {
              defaultValue: "File size must be less than {{size}}",
              size: maxContextFileSizeLabel
            }
          )
        })
        event.target.value = ""
        return
      }
      try {
        const { processFileUpload } = await import("~/utils/file-processor")
        const nextFiles: UploadedFile[] = []
        const failedFiles: string[] = []
        for (const file of files) {
          try {
            const source = await processFileUpload(file)
            const content =
              source && typeof (source as any).content === "string"
                ? (source as any).content
                : null
            if (!content) {
              failedFiles.push(file.name)
              continue
            }
            nextFiles.push({
              ...withDefaultDocumentDecision({
                id: generateID(),
                filename: file.name,
                type: file.type,
                content,
                size: file.size,
                uploadedAt: Date.now(),
                processed: false
              }),
              processingStatus: "pending"
            })
          } catch {
            failedFiles.push(file.name)
          }
        }
        if (nextFiles.length > 0) {
          setContextFiles((prev) => [...prev, ...nextFiles])
          void (async () => {
            for (let index = 0; index < nextFiles.length; index += 50) {
              const batch = nextFiles.slice(index, index + 50)
              const batchFileIds = new Set(batch.map((file) => file.id))
              try {
                const response = await tldwClient.preflightDocumentUpload({
                  files: batch.map((file) => ({
                    client_id: file.id,
                    filename: file.filename,
                    mime_type: file.type || null,
                    size_bytes: file.size
                  }))
                })
                setContextFiles((prev) =>
                  normalizeDocumentPreflightResponse(response, prev)
                )
              } catch (error) {
                const processingBlockedReason = describeAttachmentCheckError(error, t)
                setContextFiles((prev) =>
                  prev.map((file) =>
                    batchFileIds.has(file.id)
                      ? {
                          ...file,
                          processingStatus: "blocked",
                          processingBlockedReason
                        }
                      : file
                  )
                )
              }
            }
          })()
          notification.success({
            message: t("sidepanel:composer.filesAdded", {
              defaultValue: "{{count}} file(s) added to context",
              count: nextFiles.length
            })
          })
        }
        if (failedFiles.length > 0) {
          notification.warning({
            message: t("sidepanel:composer.someFilesFailed", {
              defaultValue: "Failed to process: {{files}}",
              files: failedFiles.join(", ")
            })
          })
        }
      } catch {
        notification.error({
          message: t("sidepanel:composer.fileAddError", "Failed to add file"),
          description: t("sidepanel:composer.fileReadRetry", "Choose the file again to retry.")
        })
      } finally {
        event.target.value = ""
      }
    },
    [
      maxContextFileSizeBytes,
      maxContextFileSizeLabel,
      notification,
      setContextFiles,
      t
    ]
  )

  const mentionQuery = (mentionPosition?.query || "").toLowerCase()
  const staticMentionItems = React.useMemo<MentionMenuItem[]>(
    () => [
      {
        id: "mention-current-page",
        label: t("sidepanel:composer.mentionCurrentPage", "Current page"),
        description: t(
          "sidepanel:composer.mentionCurrentPageDesc",
          "Use the active tab as context"
        ),
        icon: <Globe className="size-3.5" />,
        kind: "page"
      },
      {
        id: "mention-knowledge",
        label: t("sidepanel:composer.mentionKnowledge", "Knowledge base"),
        description: t(
          "sidepanel:composer.mentionKnowledgeDesc",
          "Search your knowledge base"
        ),
        icon: <Search className="size-3.5" />,
        kind: "knowledge"
      },
      {
        id: "mention-file",
        label: t("sidepanel:composer.mentionFile", "File"),
        description: t(
          "sidepanel:composer.mentionFileDesc",
          "Attach a file as context"
        ),
        icon: <FileText className="size-3.5" />,
        kind: "file"
      }
    ],
    [t]
  )

  const mentionItems = React.useMemo<MentionMenuItem[]>(() => {
    if (!tabMentionsEnabled) return []
    const filteredStatic =
      mentionQuery.length === 0
        ? staticMentionItems
        : staticMentionItems.filter((item) =>
            item.label.toLowerCase().includes(mentionQuery)
          )
    const tabItems: MentionMenuItem[] = filteredTabs.map((tab) => ({
      id: `tab-${tab.id}`,
      label: tab.title,
      description: tab.url,
      icon: <Globe className="size-3.5" />,
      kind: "tab",
      payload: tab
    }))
    return [...filteredStatic, ...tabItems]
  }, [filteredTabs, mentionQuery, staticMentionItems, tabMentionsEnabled])

  const showMentionMenu = Boolean(mentionPosition) && tabMentionsEnabled
  // The textarea points into whichever suggestion menu shows (AX-12).
  const slashCombobox = useComposerCombobox({ open: showSlashMenu, count: filteredSlashCommands.length, activeIndex: slashActiveIndex })
  const mentionCombobox = useComposerCombobox({ open: showMentionMenu, count: mentionItems.length, activeIndex: mentionActiveIndex })

  React.useEffect(() => {
    if (!showMentionMenu) {
      setMentionActiveIndex(0)
      return
    }
    setMentionActiveIndex((prev) => {
      if (mentionItems.length === 0) return 0
      return Math.min(prev, mentionItems.length - 1)
    })
  }, [mentionItems.length, showMentionMenu])

  React.useEffect(() => {
    if (!showMentionMenu) return
    let cancelled = false
    void handleMentionsOpen().catch((error) => {
      if (cancelled) return
      console.error("Failed to open mentions menu:", error)
    })
    return () => {
      cancelled = true
    }
  }, [handleMentionsOpen, showMentionMenu])

  const handleMentionSelect = React.useCallback(
    (item: MentionMenuItem) => {
      if (item.kind === "tab" && item.payload) {
        const tab = item.payload as TabInfo
        const alreadySelected = selectedDocuments.some((doc) => doc.id === tab.id)
        if (alreadySelected) {
          removeMentionToken()
          return
        }
        insertMention(tab, form.values.message, (value) =>
          form.setFieldValue("message", value)
        )
        return
      }
      if (item.kind === "page") {
        void handleCurrentPageMention()
        return
      }
      if (item.kind === "knowledge") {
        handleKnowledgeMention()
        return
      }
      if (item.kind === "file") {
        handleFileMention()
      }
    },
    [
      form,
      handleCurrentPageMention,
      handleFileMention,
      handleKnowledgeMention,
      insertMention,
      removeMentionToken,
      selectedDocuments
    ]
  )


  const handlePaste = (e: React.ClipboardEvent) => {
    if (e.clipboardData.files.length > 0) {
      const file = e.clipboardData.files[0]
      // Only handle image files from paste
      if (file.type.startsWith("image/")) {
        e.preventDefault()
        onInputChange(file)
      }
    }
  }

  useFocusShortcuts(textareaRef, keyboardShortcutsEnabled);
  React.useEffect(() => {
    if (draftReady && keyboardShortcutsEnabled) onComposerReady?.();
  }, [draftReady, keyboardShortcutsEnabled, onComposerReady]);

  const contextKeyFor = (mode = chatMode, searchEnabled = webSearch) =>
    JSON.stringify([
      selectedModel,
      mode,
      searchEnabled,
      selectedSystemPrompt,
      toolChoice,
      useOCR,
      temporaryChat,
      selectedCharacterId,
      conversationContextSettings,
      selectedDocuments.map((doc) => [doc.id, doc.title, doc.url]),
      currentDocumentSelectionKey,
      ragPinnedResults,
      replyTarget,
      chatWithWebsiteEmbedding,
      imageBackendDefaultTrimmed,
    ]);
  const contextKey = contextKeyFor();
  const contextRevisionRef = React.useRef({ key: contextKey, revision: 0 });
  React.useLayoutEffect(() => {
    if (contextRevisionRef.current.key !== contextKey) {
      contextRevisionRef.current = {
        key: contextKey,
        revision: contextRevisionRef.current.revision + 1,
      };
    }
  }, [contextKey]);

  const ensureEmbeddingModelAvailable = async (
    isCurrent: () => boolean,
    mode: string,
    searchEnabled: boolean,
  ): Promise<boolean> => {
    // Fast path: no RAG or web search enabled
    if (mode !== "rag" && !searchEnabled) {
      return true;
    }

    let defaultEM: string | null | undefined;

    // When chatting with the current page via embeddings, require a default embedding model
    if (mode === "rag" && chatWithWebsiteEmbedding) {
      defaultEM = await defaultEmbeddingModelForRag();
      if (!isCurrent()) return false;
      if (!defaultEM) {
        form.setFieldError("message", t("formError.noEmbeddingModel"));
        return false;
      }
    }

    // When web search is enabled and not in simple-search mode, also require an embedding model
    if (searchEnabled) {
      if (typeof defaultEM === "undefined") {
        defaultEM = await defaultEmbeddingModelForRag();
        if (!isCurrent()) return false;
      }
      const simpleSearch = await getIsSimpleInternetSearch();
      if (!isCurrent()) return false;
      if (!defaultEM && !simpleSearch) {
        form.setFieldError("message", t("formError.noEmbeddingModel"));
        return false;
      }
    }

    return true;
  };

  const buildPinnedMessage = React.useCallback(
    (message: string, options?: { ignorePinnedResults?: boolean }) => {
      if (options?.ignorePinnedResults) return message
      if (!ragPinnedResults || ragPinnedResults.length === 0) return message
      const pinnedText = formatPinnedResults(ragPinnedResults, "markdown")
      return message ? `${message}\n\n${pinnedText}` : pinnedText
    },
    [ragPinnedResults]
  )

  const parseImageSlashCommand = React.useCallback(
    (text: string) => {
      const trimmed = text.trim()
      if (!trimmed.toLowerCase().startsWith("/generate-image")) return null
      const remainder = trimmed.slice("/generate-image".length)
      const colonMatch = remainder.match(
        /^\s*:\s*([^\s]+)(?:\s+([\s\S]*))?$/i
      )
      if (colonMatch) {
        const provider = colonMatch[1]?.trim() || ""
        const prompt = (colonMatch[2] || "").trim()
        const missingProvider = provider.length === 0
        return {
          provider,
          prompt,
          invalid: missingProvider,
          missingProvider
        }
      }

      const prompt = remainder.trim()
      if (imageBackendDefaultTrimmed) {
        return {
          provider: imageBackendDefaultTrimmed,
          prompt,
          invalid: false,
          missingProvider: false
        }
      }

      return {
        provider: "",
        prompt,
        invalid: true,
        missingProvider: true
      }
    },
    [imageBackendDefaultTrimmed]
  )

  const resolveSubmissionIntent = React.useCallback(
    (rawMessage: string, options?: { ignorePinnedResults?: boolean }) => {
      const imageCommand = parseImageSlashCommand(rawMessage)
      if (imageCommand) {
        return {
          handled: true,
          message: imageCommand.prompt,
          imageBackendOverride: imageCommand.provider,
          isImageCommand: true,
          invalidImageCommand: imageCommand.invalid,
          imageCommandMissingProvider: Boolean(imageCommand.missingProvider),
          combinedMessage: imageCommand.prompt
        }
      }
      const slashResult = applySlashCommand(rawMessage)
      if (slashResult.handled) {
        form.setFieldValue("message", slashResult.message)
      }
      const nextMessage = slashResult.handled
        ? slashResult.message
        : rawMessage
      const combinedMessage = buildPinnedMessage(nextMessage, options)
      return {
        handled: slashResult.handled,
        message: nextMessage,
        imageBackendOverride: undefined,
        isImageCommand: false,
        invalidImageCommand: false,
        imageCommandMissingProvider: false,
        combinedMessage
      }
    },
    [applySlashCommand, buildPinnedMessage, form, parseImageSlashCommand]
  )

  async function sendCurrentFormMessage(
    rawMessage: string,
    image: string,
    options?: { ignorePinnedResults?: boolean }
  ): Promise<void> {
    if (!connectionReadyRef.current) return
    const activePreparation = sidepanelDocumentPreparationRef.current
    if (activePreparation) {
      if (activePreparation.isCurrent()) return
      activePreparation.controller.abort()
      if (sidepanelDocumentPreparationRef.current === activePreparation) sidepanelDocumentPreparationRef.current = null
    }
    const connectionGeneration = connectionGenerationRef.current
    const submittedKnowledgeMentionRevision = knowledgeMentionRevision.current
    const draftOwnership = captureDraftOwnership()
    const contextRevision = contextRevisionRef.current.revision
    let ownSlashKey: string | null = null
    const contextIsCurrent = () => draftOwnership.isCurrent() &&
      (contextRevisionRef.current.revision === contextRevision ||
        (ownSlashKey !== null && contextRevisionRef.current.revision === contextRevision + 1 &&
          contextRevisionRef.current.key === ownSlashKey))
    if (!contextIsCurrent()) return
    const intent = resolveSubmissionIntent(rawMessage, options)
    const effective = useStoreMessageOption.getState()
    if (intent.handled) ownSlashKey = contextKeyFor(effective.chatMode, effective.webSearch)
    if (intent.invalidImageCommand) {
      notification.error({
        message: t("error", { defaultValue: "Error" }),
        description: intent.imageCommandMissingProvider
          ? t(
              "sidepanel:composer.imageProviderMissing",
              "Name the image provider: /generate-image:<provider> <prompt>."
            )
          : t(
              "imageCommand.invalidUsage",
              "Use /generate-image:<provider> <prompt>."
            )
      })
      return
    }
    const savedRoleplay = isSavedRoleplayConversation(greetingHistorySelection)
    if (!intent.isImageCommand && !savedRoleplay && !draftOwnership.normalizeMessage(intent.message)) return
    const trimmed = savedRoleplay ? intent.message : intent.combinedMessage.trim()
    if (
      !intent.isImageCommand &&
      trimmed.length === 0 &&
      image.length === 0 &&
      selectedDocuments.length === 0 &&
      contextFiles.length === 0
    ) {
      return
    }
    if (intent.isImageCommand && trimmed.length === 0) {
      notification.error({
        message: t("error", { defaultValue: "Error" }),
        description: t(
          "imageCommand.missingPrompt",
          "Image prompt is required."
        )
      })
      return
    }
    const completionIsCurrent = captureCompletionGuard()
    const inputRevision = form.getRevision()
    const dispatchIsCurrent = savedRoleplay
      ? () => true
      : captureChatDispatchSource({
          selectedModel: selectedModel ?? "",
          selectionSource: { model: "global", toolChoice: "global" }
        })
    const preparationIsCurrent = () => contextIsCurrent() && connectionReadyRef.current && connectionGenerationRef.current === connectionGeneration && completionIsCurrent() && form.getRevision() === inputRevision && dispatchIsCurrent() &&
      (!documentPreparation || (!documentPreparation.controller.signal.aborted && currentDocumentSelectionKeyRef.current === documentPreparation.selectionKey))
    if (
      savedRoleplay &&
      !intent.isImageCommand &&
      (intent.combinedMessage !== intent.message ||
        image ||
        selectedDocuments.length ||
        contextFiles.length ||
        chatMode !== "normal" ||
        webSearch ||
        selectedSystemPrompt ||
        toolChoice === "required" ||
        pageContextActive)
    ) {
      form.setFieldError(
        "message",
        t(
          "playground:composer.roleplayResumeContext",
          "This conversation uses its saved roleplay setup. Start a new chat to add extra context, tools or another mode. Your message is kept."
        )
      )
      return
    }
    const sceneCapture =
      intent.isImageCommand || savedRoleplay
        ? null
        : captureActorSceneSend(
            greetingHistorySelection,
            () => completionIsCurrent() && dispatchIsCurrent()
          )
    let actorSceneSend: ActorSceneSend | undefined
    let documentPreparation: {
      controller: AbortController
      selectionKey: string
      isCurrent: () => boolean
    } | null = null
    documentPreparation = {
      controller: new AbortController(),
      selectionKey: currentDocumentSelectionKeyRef.current,
      isCurrent: () => preparationIsCurrent() && sceneCapture?.isCurrent() !== false
    }
    sidepanelDocumentPreparationRef.current = documentPreparation
    try {
      if (!intent.isImageCommand) {
        try {
          if (!savedRoleplay) {
            if (!sceneCapture) throw new Error("actor_settings_unavailable")
            actorSceneSend = await sceneCapture.read()
          }
        } catch (error) {
          if (preparationIsCurrent() && sceneCapture?.isCurrent() !== false) notification.error({ message: t("error", { defaultValue: "Error" }),
            description: nativeCharacterPreflightMessage(error, t) ?? t("playground:composer.sceneLoadError", "Scene settings could not be loaded. Existing chat setup was left unchanged.") })
          return
        }
      }
      if (!preparationIsCurrent() || actorSceneSend?.isCurrent() === false) return
      await stopListening()
      if (!preparationIsCurrent() || actorSceneSend?.isCurrent() === false) return
      if (
        !intent.isImageCommand &&
        !isSavedRoleplayConversation(greetingHistorySelection)
      ) {
        const normalizedSelectedModel = normalizeChatModelId(selectedModel)
        if (!normalizedSelectedModel) {
          form.setFieldError("message", t("formError.noModel"))
          modelPickerRef.current?.openAndFocus()
          return
        }
        const unavailableModel = findUnavailableChatModel(
          [normalizedSelectedModel],
          availableChatModelIds,
          true
        )
        if (unavailableModel) {
          form.setFieldError(
            "message",
            t(
              "playground:composer.validationModelUnavailableInline",
              "Selected model is not available on this server. Refresh models or choose a different model."
            )
          )
          modelPickerRef.current?.openAndFocus()
          return
        }
      }
      if (!intent.isImageCommand && !savedRoleplay) {
        const hasEmbedding = await ensureEmbeddingModelAvailable(preparationIsCurrent, effective.chatMode, effective.webSearch)
        if (!preparationIsCurrent() || actorSceneSend?.isCurrent() === false) return
        if (!hasEmbedding) {
          return
        }
      }
      const contextSend = intent.isImageCommand || savedRoleplay
        ? null
        : await conversationContextComposition.composeForSend({
            message: trimmed,
            history
          })
      if (!preparationIsCurrent() || actorSceneSend?.isCurrent() === false) return
      let documentUploadedFiles = contextFiles
      let documentRequestOverrides: SidepanelRequestOverrides =
        contextSend?.requestOverrides

      if (!intent.isImageCommand && contextFiles.length > 0) {
        if (!documentPreparation) return
        let preparedDocumentAttachments
        try {
          preparedDocumentAttachments =
            await prepareChatDocumentAttachmentsForSend({
              files: contextFiles,
              historyId: historyId ?? undefined,
              sessionId: serverChatId ?? undefined,
              signal: documentPreparation.controller.signal
            })
        } catch (error) {
          if (
            documentPreparation.controller.signal.aborted ||
            (error instanceof Error && error.name === "AbortError")
          ) {
            return
          }
          throw error
        }
        if (
          !preparationIsCurrent() || actorSceneSend?.isCurrent() === false ||
          documentPreparation.controller.signal.aborted ||
          currentDocumentSelectionKeyRef.current !==
            documentPreparation.selectionKey
        ) {
          return
        }
      const firstBlockedOrFailed =
        preparedDocumentAttachments.blockedFiles[0] ||
        preparedDocumentAttachments.failedFiles[0]

      if (firstBlockedOrFailed || !preparedDocumentAttachments.requestOverrides) {
        const updatedFiles = [
          ...preparedDocumentAttachments.blockedFiles,
          ...preparedDocumentAttachments.failedFiles
        ]
        if (updatedFiles.length > 0) {
          setContextFiles((prev) =>
            prev.map(
              (file) => updatedFiles.find((updated) => updated.id === file.id) || file
            )
          )
        }
        notification.error({
          message: documentProcessingStatusLabel("blocked", t),
          description: documentProcessingRecoveryHint(
            firstBlockedOrFailed?.processingRecoveryActions ?? preparedDocumentAttachments.recoveryActions,
            t,
            preparedDocumentAttachments.turnMetadata.status
          )
        })
        return
      }

      const {
        documentProcessing,
        userMetadataExtra,
        ...preparedRequestOverrides
      } = preparedDocumentAttachments.requestOverrides as Record<string, unknown>
      const baseRequestOverrides =
        (contextSend?.requestOverrides ?? {}) as Record<string, unknown>
      const baseUserMetadataExtra =
        baseRequestOverrides.userMetadataExtra &&
        typeof baseRequestOverrides.userMetadataExtra === "object" &&
        !Array.isArray(baseRequestOverrides.userMetadataExtra)
          ? (baseRequestOverrides.userMetadataExtra as Record<string, unknown>)
          : {}
      const preparedUserMetadataExtra =
        userMetadataExtra &&
        typeof userMetadataExtra === "object" &&
        !Array.isArray(userMetadataExtra)
          ? (userMetadataExtra as Record<string, unknown>)
          : {}
      documentRequestOverrides = {
        ...baseRequestOverrides,
        ...preparedRequestOverrides,
        userMetadataExtra: {
          ...baseUserMetadataExtra,
          ...preparedUserMetadataExtra,
          documentProcessing:
            documentProcessing ?? preparedDocumentAttachments.turnMetadata
        }
      }
      documentUploadedFiles = Array.isArray(
        preparedRequestOverrides.uploadedFiles
      )
        ? (preparedRequestOverrides.uploadedFiles as UploadedFile[])
        : preparedDocumentAttachments.contextFiles
      }

      if (!preparationIsCurrent() || actorSceneSend?.isCurrent() === false) return
      if (sidepanelDocumentPreparationRef.current === documentPreparation) sidepanelDocumentPreparationRef.current = null
      let promptAssistAttemptId: number | null = null
      await submitDispatch(
      {
        actorSceneSend,
        image: intent.isImageCommand ? "" : image,
        message: trimmed,
        docs: intent.isImageCommand
          ? []
          : selectedDocuments.map((doc) => ({
              type: "tab",
              tabId: doc.id,
              title: doc.title,
              url: doc.url,
              favIconUrl: doc.favIconUrl
            })),
        uploadedFiles: intent.isImageCommand ? [] : documentUploadedFiles,
        imageBackendOverride: intent.isImageCommand
          ? intent.imageBackendOverride
          : undefined,
        requestOverrides: documentRequestOverrides
      },
      {
        beforeSend: () => {
          promptAssistAttemptId = beginPromptAssistReset()
          textAreaFocus()
        },
        afterSend: (result) => {
          if (promptAssistAttemptId === null) return
          const outcome = normalizeChatSubmitResult(result)
          if (isChatSubmitSuccess(outcome)) {
            markPromptAssistAttemptSaved(promptAssistAttemptId, result !== undefined)
            // Legacy void outcomes can include a swallowed failure.
            if (result !== undefined) clearDraft(promptAssistAttemptId)
            if (!intent.isImageCommand) {
              clearSubmittedDocuments(selectedDocuments)
              setContextFiles(current => current === contextFiles ? [] : current)
              if (knowledgeMentionRevision.current === submittedKnowledgeMentionRevision) setKnowledgeMentionActive(false)
            }
          } else if (outcome.status === "skipped" && outcome.questionKept && draftOwnership.isOwnerCurrent()) {
            markPromptAssistAttemptSaved(promptAssistAttemptId, true)
            clearDraft(promptAssistAttemptId)
          } else if (shouldRestoreDraftAfterSubmit(outcome)) {
            restorePromptAssistAttempt(promptAssistAttemptId, outcome.status === "failed" ? outcome.restoreDraftIsCurrent : undefined)
          }
        },
        onSendError: () => {
          if (promptAssistAttemptId !== null) restorePromptAssistAttempt(promptAssistAttemptId)
        }
      }
      )
    } finally {
      if (
        documentPreparation &&
        sidepanelDocumentPreparationRef.current === documentPreparation
      ) {
        sidepanelDocumentPreparationRef.current = null
      }
    }
  }
  const sendCurrentFormMessageRef = React.useRef(sendCurrentFormMessage)
  React.useEffect(() => {
    sendCurrentFormMessageRef.current = sendCurrentFormMessage
  }, [sendCurrentFormMessage])

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (showMentionMenu) {
      if (e.key === "ArrowDown" && mentionItems.length > 0) {
        e.preventDefault()
        setMentionActiveIndex((prev) =>
          prev + 1 >= mentionItems.length ? 0 : prev + 1
        )
        return
      }
      if (e.key === "ArrowUp" && mentionItems.length > 0) {
        e.preventDefault()
        setMentionActiveIndex((prev) =>
          prev <= 0 ? mentionItems.length - 1 : prev - 1
        )
        return
      }
      if (
        (e.key === "Enter" || (e.key === "Tab" && !e.shiftKey)) &&
        mentionItems.length > 0
      ) {
        e.preventDefault()
        const item = mentionItems[mentionActiveIndex]
        if (item) {
          handleMentionSelect(item)
        }
        return
      }
      if (e.key === "Escape") {
        e.preventDefault()
        closeMentions()
        return
      }
    }
    if (showSlashMenu) {
      if (e.key === "ArrowDown" && filteredSlashCommands.length > 0) {
        e.preventDefault()
        setSlashActiveIndex((prev) =>
          prev + 1 >= filteredSlashCommands.length ? 0 : prev + 1
        )
        return
      }
      if (e.key === "ArrowUp" && filteredSlashCommands.length > 0) {
        e.preventDefault()
        setSlashActiveIndex((prev) =>
          prev <= 0 ? filteredSlashCommands.length - 1 : prev - 1
        )
        return
      }
      if (
        (e.key === "Enter" || (e.key === "Tab" && !e.shiftKey)) &&
        filteredSlashCommands.length > 0
      ) {
        e.preventDefault()
        const command = filteredSlashCommands[slashActiveIndex]
        if (command) {
          handleSlashCommandPick(command)
        }
        return
      }
      if (e.key === "Escape") {
        e.preventDefault()
        form.setFieldValue(
          "message",
          form.values.message.replace(/^\s*\//, "")
        )
        return
      }
    }
    if (!isConnectionReady) {
      if (handleChatInputKeyDown({ e, sendWhenEnter, typing, isSending: false })) e.preventDefault()
      return
    }
    if (e.key === "Process" || e.key === "229") return
    if (
      handleChatInputKeyDown({
        e,
        sendWhenEnter,
        typing,
        isSending: false
      })
    ) {
      e.preventDefault()
      void submitForm()
    }
  }

  const openSettings = React.useCallback(() => {
    try {
      if (typeof chrome !== "undefined" && chrome.runtime?.openOptionsPage) {
        chrome.runtime.openOptionsPage()
        return
      }
    } catch {}
    window.open("/options.html#/", "_blank")
  }, [])

  const openDiagnostics = React.useCallback(() => {
    window.open("/options.html#/settings/health", "_blank")
  }, [])

  const handleOpenModelSettings = React.useCallback(() => {
    setOpenModelSettings(true)
  }, [setOpenModelSettings])

  const handleWebSearchToggle = React.useCallback(() => {
    setWebSearch(!webSearch)
  }, [setWebSearch, webSearch])

  const handleKnowledgeInsert = React.useCallback(
    (text: string) => {
      const current = textareaRef.current?.value || ""
      const next = current ? `${current}\n\n${text}` : text
      form.setFieldValue("message", next)
      textareaRef.current?.focus()
    },
    [form.setFieldValue, textareaRef]
  )

  async function handleKnowledgeAsk(
    text: string,
    options?: { ignorePinnedResults?: boolean }
  ) {
    const trimmed = text.trim()
    if (!trimmed) return
    form.setFieldValue("message", text)
    await submitCurrentRequest(trimmed, "", options)
  }
  const handleKnowledgePanelOpenChange = React.useCallback(
    (nextOpen: boolean) => {
      setKnowledgePanelOpen(nextOpen)
    },
    []
  )
  const handleKnowledgeAddFile = React.useCallback(() => {
    contextFileInputRef.current?.click()
  }, [])
  const handleKnowledgeRemoveFile = React.useCallback((fileId: string) => {
    setContextFiles((prev) => prev.filter((item) => item.id !== fileId))
  }, [])
  const handleKnowledgeClearFiles = React.useCallback(() => {
    setContextFiles([])
  }, [])

  // Dictation toggle + transcript streaming + pending-start handling are
  // owned by `useComposerVoiceChat` (see top of component); nothing extra to
  // wire here. `handleDictationToggle` and `stopListening` are destructured
  // above for the controls below to consume.

  const voiceChatStatusLabel = React.useMemo(() => {
    switch (voiceChat.state) {
      case "connecting":
        return t("playground:voiceChat.statusConnecting", "Connecting")
      case "listening":
        return t("playground:voiceChat.statusListening", "Listening")
      case "thinking":
        return t("playground:voiceChat.statusThinking", "Thinking")
      case "speaking":
        return t("playground:voiceChat.statusSpeaking", "Speaking")
      case "error":
        return t("playground:voiceChat.statusError", "Error")
      default:
        return t("playground:voiceChat.statusIdle", "Voice chat")
    }
  }, [t, voiceChat.state])

  const voiceChatToneClass = React.useMemo(() => {
    if (voiceChat.state === "error") {
      return "border-danger text-danger"
    }
    if (voiceChatEnabled && voiceChat.state !== "idle") {
      return "border-primary text-primaryStrong"
    }
    return "border-border text-text-muted"
  }, [voiceChat.state, voiceChatEnabled])

  const voiceChatUnavailableMessage = React.useMemo(() => {
    const fallback = t(
      "playground:voiceChat.unavailableBody",
      "Connect to a tldw server with audio chat streaming enabled."
    )
    return voiceConversationAvailability.message
      ? t(voiceConversationAvailability.message, fallback)
      : fallback
  }, [t, voiceConversationAvailability.message])

  const handleVoiceChatToggle = React.useCallback(() => {
    if (!voiceChatAvailable) {
      notification.error({
        message: t("playground:voiceChat.unavailableTitle", "Voice chat unavailable"),
        description: voiceChatUnavailableMessage
      })
      return
    }
    if (!voiceChatEnabled) {
      if (isListening) stopListening()
      if (isServerDictating) stopServerDictation()
    }
    if (voiceChatEnabled) {
      voiceChatMessages.abandonTurn()
    }
    setVoiceChatEnabled(!voiceChatEnabled)
  }, [
    voiceChatAvailable,
    voiceChatEnabled,
    isListening,
    isServerDictating,
    notification,
    setVoiceChatEnabled,
    stopListening,
    stopServerDictation,
    t,
    voiceChatMessages,
    voiceChatUnavailableMessage
  ])

  const handleLiveCaptionsToggle = React.useCallback(async () => {
    if (wsSttActive) {
      try {
        micStop()
      } catch {}
      try {
        sttClose()
      } catch {}
      setWsSttActive(false)
    } else {
      try {
        sttConnect()
        await micStart()
        setWsSttActive(true)
      } catch (e: any) {
        notification.error({
          message: t(
            "playground:actions.streamErrorTitle",
            "Live captions unavailable"
          ),
          description:
            e?.message ||
            t(
              "playground:actions.streamMicError",
              "Unable to start live captions. Check microphone permissions and server health, then try again."
            )
        })
        try {
          micStop()
        } catch {}
        try {
          sttClose()
        } catch {}
        setWsSttActive(false)
      }
    }
  }, [micStart, micStop, notification, sttClose, sttConnect, t, wsSttActive])

  const voiceChatSettingsContent = (
    <div className="flex w-64 flex-col gap-2 text-xs">
      <div className="text-[11px] font-semibold uppercase tracking-wide text-text-muted">
        {t("playground:voiceChat.settingsTitle", "Voice chat settings")}
      </div>
      <div className="flex flex-col gap-1">
        <span className="text-[11px] text-text-muted">
          {t("playground:voiceChat.modelLabel", "Voice model")}
        </span>
        <Select
          size="small"
          value={voiceChatModel || ""}
          options={voiceChatModelOptions}
          onChange={(value) => setVoiceChatModel(value)}
        />
      </div>
      <div className="flex flex-col gap-1">
        <span className="text-[11px] text-text-muted">
          {t("playground:voiceChat.pauseLabel", "Auto-send pause (ms)")}
        </span>
        <InputNumber
          size="small"
          min={200}
          max={5000}
          value={voiceChatPauseMs}
          onChange={(value) =>
            setVoiceChatPauseMs(typeof value === "number" ? value : 900)
          }
        />
      </div>
      <div className="flex flex-col gap-1">
        <span className="text-[11px] text-text-muted">
          {t("playground:voiceChat.triggerLabel", "Trigger phrases")}
        </span>
        <Input
          size="small"
          placeholder={t(
            "playground:voiceChat.triggerPlaceholder",
            "e.g. send it, over"
          )}
          value={voiceChatTriggerInput}
          onChange={(e) => {
            const value = e.target.value
            setVoiceChatTriggerInput(value)
            const parsed = value
              .split(",")
              .map((entry) => entry.trim())
              .filter(Boolean)
            setVoiceChatTriggerPhrases(parsed)
          }}
        />
      </div>
      <div className="flex flex-col gap-1">
        <span className="text-[11px] text-text-muted">
          {t("playground:voiceChat.ttsModeLabel", "TTS mode")}
        </span>
        <Radio.Group
          size="small"
          optionType="button"
          value={voiceChatTtsMode}
          onChange={(e) => setVoiceChatTtsMode(e.target.value)}
        >
          <Radio.Button value="stream">
            {t("playground:voiceChat.ttsModeStream", "Stream")}
          </Radio.Button>
          <Radio.Button value="full">
            {t("playground:voiceChat.ttsModeFull", "Full")}
          </Radio.Button>
        </Radio.Group>
      </div>
      <div className="flex flex-col gap-1">
        <span className="text-[11px] text-text-muted">
          {t("playground:voiceChat.sourceLabel", "Input source")}
        </span>
        <AudioSourcePicker
          ariaLabel={t(
            "playground:voiceChat.sourcePickerLabel",
            "Dictation input source"
          )}
          devices={audioInputDevices}
          requestedSourceKind={dictationAudioSourcePreference.sourceKind}
          resolvedSourceKind={resolvedDictationSourceKind}
          requestedDeviceId={dictationAudioSourcePreference.deviceId}
          lastKnownLabel={dictationAudioSourcePreference.lastKnownLabel}
          onChange={(nextValue) =>
            setDictationAudioSourcePreference({
              featureGroup: "dictation",
              sourceKind: nextValue.sourceKind,
              deviceId: nextValue.deviceId ?? null,
              lastKnownLabel: nextValue.lastKnownLabel ?? null
            })
          }
        />
      </div>
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] text-text-muted">
          {t("playground:voiceChat.autoResume", "Auto resume")}
        </span>
        <Switch
          size="small"
          checked={voiceChatAutoResume}
          onChange={(checked) => setVoiceChatAutoResume(checked)}
        />
      </div>
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] text-text-muted">
          {t("playground:voiceChat.bargeIn", "Barge-in")}
        </span>
        <Switch
          size="small"
          checked={voiceChatBargeIn}
          onChange={(checked) => setVoiceChatBargeIn(checked)}
        />
      </div>
    </div>
  )

  const handleVisionToggle = React.useCallback(() => {
    setChatMode(chatMode === "vision" ? "normal" : "vision")
  }, [chatMode, setChatMode])

  const handleRagToggle = React.useCallback(() => {
    window.dispatchEvent(new CustomEvent("tldw:toggle-rag"))
  }, [])

  const handleQuickIngestOpen = React.useCallback((detail?: QuickIngestOpenDetail) => {
    const seed = createQuickIngestSessionSeedFromOpenDetail(detail)
    setAutoProcessQueuedIngest(false)
    if (quickIngestSession) {
      if (seed) {
        upsertQuickIngestSession(seed)
      }
      showQuickIngestSession()
    } else {
      createDraftQuickIngestSession(seed ?? undefined)
    }
    setIngestOpen(true)
  }, [
    createDraftQuickIngestSession,
    quickIngestSession,
    showQuickIngestSession,
    upsertQuickIngestSession
  ])

  const handleProcessQueuedIngest = React.useCallback(() => {
    if (!isConnectionReady) return

    // Snapshot the current queue size; if it has been cleared between
    // render and click, we still open the modal but skip auto-processing.
    if (queuedQuickIngestCount <= 0) {
      setAutoProcessQueuedIngest(false)
      if (quickIngestSession) {
        showQuickIngestSession()
      } else {
        createDraftQuickIngestSession()
      }
      setIngestOpen(true)
      return
    }

    setAutoProcessQueuedIngest(true)
    if (quickIngestSession) {
      showQuickIngestSession()
    } else {
      createDraftQuickIngestSession()
    }
    setIngestOpen(true)
  }, [
    createDraftQuickIngestSession,
    isConnectionReady,
    queuedQuickIngestCount,
    quickIngestSession,
    showQuickIngestSession
  ])

  React.useEffect(() => {
    if (!sttError) return
    notification.error({
      message: t(
        "playground:actions.streamErrorTitle",
        "Live captions unavailable"
      ),
      description: sttError
    })
    try {
      micStop()
    } catch {}
    try {
      sttClose()
    } catch {}
    setWsSttActive(false)
  }, [micStop, setWsSttActive, sttClose, sttError, t])

  React.useEffect(() => {
    if (dropedFile) {
      onInputChange(dropedFile)
    }
  }, [dropedFile])

  const attachTextarea = useDynamicTextareaSize(
    textareaRef,
    form.values.message,
    textareaMaxHeight
  )

  // Browser-dictation transcript streaming is handled by `useComposerVoiceChat`
  // via its `onTranscript` callback above; no local effect needed here.

  const { starting: greetingStarting, isPreparing: isGreetingPreparing, start: startCharacterGreeting } = useCharacterGreetingStart({
    form, retainCurrentDraft, submit: submitMessageAction, controller: greetingHistorySelection, focusComposer: () => textareaRef.current?.focus(),
    ready: draftReady, isConnectionReady, busy: streaming,
    readContext: () => [isConnectionReady, chatModels, JSON.stringify(storedCharacter), chatMode, selectedDocuments, contextFiles, pageContextActive],
    preflight: () => {
      if (!isConnectionReady) throw new Error("native_history_server_unavailable")
      if (!buildChatModelUsability({ selectedModel, availableModels: chatModels,
        modelsLoading: !chatModels, isServerConnected: isConnectionReady }).canSend)
        throw new Error("native_history_model_unavailable")
      if (chatMode !== "normal" || selectedDocuments.length || contextFiles.length || pageContextActive)
        throw new Error("native_history_explicit_context_unsupported")
    }
  })
  greetingSubmitGateRef.current = isGreetingPreparing
  const { mutateAsync: sendMessage, isPending: isMutationPending } = useMutation({
    mutationFn: onSubmit,
    onMutate: () => ({ canFocus: captureCompletionGuard(true) }),
    onSuccess: (_data, _variables, context) => {
      if (context?.canFocus()) textAreaFocus()
    },
    onError: (_error, _variables, context) => {
      if (context?.canFocus()) textAreaFocus()
    }
  })

  const isSending = isMutationPending || streaming || isProcessing

  // Shared composer dispatch. Wraps sendMessage with before/after hooks so
  // Sidepanel's "reset + focus before, clear attachments after" pattern
  // mirrors Playground's. See Chat/composer/hooks/useComposerSubmit.ts.
  const { dispatch: submitDispatch } = useComposerSubmit({ sendMessage, captureCompletionGuard })

  const buildQueuedDocuments = React.useCallback(
    (): ChatDocuments =>
      selectedDocuments.map((doc) => ({
        type: "tab",
        tabId: doc.id,
        title: doc.title,
        url: doc.url,
        favIconUrl: doc.favIconUrl
      })),
    [selectedDocuments]
  )

  const buildQueuedRequestSnapshot = React.useCallback(
    () => ({
      selectedModel,
      chatMode,
      webSearch,
      compareMode: false,
      compareSelectedModels: [],
      selectedSystemPrompt,
      selectedQuickPrompt,
      toolChoice,
      useOCR
    }),
    [
      chatMode,
      selectedModel,
      selectedQuickPrompt,
      selectedSystemPrompt,
      toolChoice,
      useOCR,
      webSearch
    ]
  )

  const isQueuedDispatchBlockedByComposerState = React.useMemo(
    () => contextFiles.length > 0,
    [contextFiles.length]
  )

  const validateQueuedRequest = React.useCallback(
    (item: QueuedRequest) => {
      const reason = getSubmitDisabledReason()
      if (reason) return reason
      if (isQueuedDispatchBlockedByComposerState) {
        return t(
          "playground:composer.queue.currentDraftAttachmentConflict",
          "Clear the current draft attachments/context before sending queued requests."
        )
      }

      const sourceContext = (item.sourceContext ??
        null) as SidepanelQueuedSourceContext | null

      if (sourceContext?.isImageCommand && item.promptText.trim().length === 0) {
        return t(
          "imageCommand.missingPrompt",
          "Image prompt is required."
        )
      }

      if (
        !sourceContext?.isImageCommand &&
        !isSavedRoleplayConversation(greetingHistorySelection)
      ) {
        const normalizedSelectedModel = normalizeChatModelId(
          item.snapshot.selectedModel
        )
        if (!normalizedSelectedModel) {
          return t("formError.noModel")
        }
        const unavailableModel = findUnavailableChatModel(
          [normalizedSelectedModel],
          availableChatModelIds,
          true
        )
        if (unavailableModel) {
          return t(
            "playground:composer.validationModelUnavailableInline",
            "Selected model is not available on this server. Refresh models or choose a different model."
          )
        }
      }

      return null
    },
    [availableChatModelIds, getSubmitDisabledReason, greetingHistorySelection, isQueuedDispatchBlockedByComposerState, t]
  )

  const sendQueuedRequest = React.useCallback(
    async (item: QueuedRequest, assertDispatchReady: () => void) => {
      assertDispatchReady()
      const assertQueuedDispatchCurrent = captureQueuedDispatchGuard(item.conversationId)
      const validationError = validateQueuedRequest(item)
      if (validationError) {
        form.setFieldError("message", validationError)
        throw new QueuedRequestBlockedError(validationError)
      }

      const sourceContext = (item.sourceContext ?? null) as SidepanelQueuedSourceContext | null
      let sceneCapture: ReturnType<typeof captureActorSceneSend> = null
      let dispatchIsCurrent: (() => boolean) | null = null
      const assertPreparationCurrent = () => {
        assertQueuedDispatchCurrent()
        assertDispatchReady()
        if (dispatchIsCurrent?.() === false || sceneCapture?.isCurrent() === false) throw new QueuedRequestBlockedError(t(
          "playground:composer.queueChatChanged", "This chat or setup changed. Review the queued request before running it again."
        ))
      }
      if (
        isSavedRoleplayConversation(greetingHistorySelection) &&
        !sourceContext?.isImageCommand
      ) {
        if (
          item.image ||
          sourceContext?.documents?.length ||
          item.snapshot.chatMode !== "normal" ||
          item.snapshot.webSearch ||
          item.snapshot.selectedSystemPrompt ||
          item.snapshot.toolChoice === "required"
        )
          throw new QueuedRequestBlockedError(
            t(
              "playground:composer.roleplayResumeContext",
              "This conversation uses its saved roleplay setup. Start a new chat to add extra context, tools or another mode. Your message is kept."
            )
          )
        assertPreparationCurrent()
        const result = await sendMessage({
          message: item.promptText,
          image: "",
          docs: []
        })
        throwIfChatSubmitUnsuccessful(result)
        return
      }

      const modelSettings = useStoreChatModelSettings.getState()
      const queuedModelSelection = resolveModelSelectorSelection((chatModels ?? []) as ModelSelectorDescriptor[], item.snapshot.selectedModel, modelSettings.apiProvider, {
        scope: modelSettings.activeSettingsScope,
        providerOverride: modelSettings.activeSettingsScope ? modelSettings.scopedSettingsByModelKey[modelSettings.activeSettingsScope]?.apiProvider : undefined
      })
      setSelectedModel(item.snapshot.selectedModel)
      assertPreparationCurrent()
      modelSettings.setActiveSettingsScope(queuedModelSelection.settingsScope ?? null)
      assertPreparationCurrent()
      if (useStoreChatModelSettings.getState().activeSettingsScope !== (queuedModelSelection.settingsScope ?? undefined)) throw new QueuedRequestBlockedError(t(
        "playground:composer.queueChatChanged", "This chat or setup changed. Review the queued request before running it again."
      ))
      dispatchIsCurrent = captureChatDispatchSource({
        selectedModel: item.snapshot.selectedModel ?? "",
        toolChoice: item.snapshot.toolChoice === "auto" || item.snapshot.toolChoice === "required" || item.snapshot.toolChoice === "none" ? item.snapshot.toolChoice : undefined,
        selectionSource: { model: "explicit", toolChoice: "explicit" }
      })

      const savedRoleplay = isSavedRoleplayConversation(greetingHistorySelection)
      sceneCapture =
        sourceContext?.isImageCommand || savedRoleplay
          ? null
          : captureActorSceneSend(
              greetingHistorySelection,
              () =>
                assertQueuedDispatchCurrent.isSourceCurrent() &&
                dispatchIsCurrent?.() !== false
            )
      if (!sourceContext?.isImageCommand && !savedRoleplay && !sceneCapture)
        throw new Error("actor_settings_unavailable")
      const actorSceneSend = sceneCapture ? await sceneCapture.read() : undefined
      assertPreparationCurrent()
      await stopListening()
      assertPreparationCurrent()
      stopServerDictation()

      setChatMode(item.snapshot.chatMode)
      assertPreparationCurrent()
      setWebSearch(item.snapshot.webSearch)
      assertPreparationCurrent()
      setSelectedSystemPrompt(item.snapshot.selectedSystemPrompt ?? "")
      assertPreparationCurrent()
      if (
        item.snapshot.toolChoice === "auto" ||
        item.snapshot.toolChoice === "required" ||
        item.snapshot.toolChoice === "none"
      ) {
        setToolChoice(item.snapshot.toolChoice)
        assertPreparationCurrent()
      }
      setUseOCR(item.snapshot.useOCR)
      assertPreparationCurrent()

      const documents = Array.isArray(sourceContext?.documents)
        ? sourceContext.documents
        : []

      assertPreparationCurrent()
      const result = await sendMessage({
        actorSceneSend,
        assertQueuedDispatchCurrent,
        image: sourceContext?.isImageCommand ? "" : item.image,
        message: item.promptText,
        docs: sourceContext?.isImageCommand ? [] : documents,
        requestOverrides: {
          chatMode: item.snapshot.chatMode,
          selectedModel: item.snapshot.selectedModel,
          selectedSystemPrompt: item.snapshot.selectedSystemPrompt,
          toolChoice:
            item.snapshot.toolChoice === "auto" ||
            item.snapshot.toolChoice === "required" ||
            item.snapshot.toolChoice === "none"
              ? item.snapshot.toolChoice
              : undefined,
          useOCR: item.snapshot.useOCR,
          webSearch: item.snapshot.webSearch
        },
        imageBackendOverride: sourceContext?.isImageCommand
          ? sourceContext.imageBackendOverride
          : undefined
      })
      throwIfChatSubmitUnsuccessful(result)
    },
    [
      captureQueuedDispatchGuard,
      chatModels,
      greetingHistorySelection,
      form,
      sendMessage,
      setChatMode,
      setSelectedModel,
      setSelectedSystemPrompt,
      setToolChoice,
      setUseOCR,
      setWebSearch,
      stopListening,
      stopServerDictation,
      t,
      validateQueuedRequest
    ]
  )

  const resolveQueueConversationId = React.useCallback(
    () => historyId ?? serverChatId ?? null,
    [historyId, serverChatId]
  )

  const handleQueueEnqueueBlocked = React.useCallback(() => {
    notification.warning({
      message: t(
        "playground:composer.queue.attachmentsNeedManualRepairTitle",
        "Queue needs a simpler draft"
      ),
      description: t(
        "playground:composer.queue.attachmentsNeedManualRepairBody",
        "Queued requests currently support text, images, and selected tabs. Clear attached files/context before queueing this draft."
      )
    })
  }, [notification, t])

  const handleQueueEnqueueSuccess = React.useCallback(
    (isStreamingAtEnqueue: boolean) => {
      const promptAssistAttemptId = beginPromptAssistReset()
      markPromptAssistAttemptSaved(promptAssistAttemptId)
      clearDraft()
      clearSelectedDocuments()
      setContextFiles([])
      setKnowledgeMentionActive(false)
      textAreaFocus()
      notification.info({
        message: t("playground:composer.queue.requestQueued", "Request queued"),
        description: isStreamingAtEnqueue
          ? t(
              "playground:composer.queue.requestQueuedWhileBusy",
              "We'll run it after the current response finishes."
            )
          : t(
              "playground:composer.queue.requestQueuedWhileOffline",
              "We'll send it when your tldw server reconnects."
            )
      })
    },
    [
      beginPromptAssistReset,
      clearDraft,
      clearSelectedDocuments,
      markPromptAssistAttemptSaved,
      notification,
      setContextFiles,
      setKnowledgeMentionActive,
      t,
      textAreaFocus
    ]
  )

  const queuedCompletionIsCurrent = React.useMemo(captureCompletionGuard, [captureCompletionGuard])
  const sidepanelQueueCancelReasonText =
    isSending && serverChatId
      ? t(
          "playground:composer.queue.cancelAndRunDisabled",
          "Cancel current & run now is not available for server-backed turns yet."
        )
      : null

  const describeDispatchError = React.useCallback((error: unknown) => describeChatRequestError(error, t), [t])
  const queue = useComposerQueue({
    isConnectionReady: isConnectionReady && conversationMetadata.isReady,
    isStreaming: isSending,
    queuedMessages,
    setQueuedMessages,
    sendQueuedRequest,
    describeDispatchError,
    canCommitDispatchResult: () => queuedCompletionIsCurrent() && conversationMetadata.isQueuedCompletionCurrent(),
    stopStreamingRequest,
    resolveConversationId: resolveQueueConversationId,
    buildQueuedDocuments,
    buildQueuedRequestSnapshot,
    isQueuedDispatchBlocked: isQueuedDispatchBlockedByComposerState,
    onEnqueueBlocked: handleQueueEnqueueBlocked,
    onEnqueueSuccess: handleQueueEnqueueSuccess,
    cancelCurrentAndRunDisabledReasonText: sidepanelQueueCancelReasonText
  })

  const queuedRequestActions = queue.queuedRequestActions
  const cancelCurrentAndRunDisabledReason =
    queue.cancelCurrentAndRunDisabledReason
  const handleRunQueuedRequest = (...args: Parameters<typeof queue.handleRunQueuedRequest>) => {
    if (getSubmitDisabledReason()) return
    return queue.handleRunQueuedRequest(...args)
  }
  const handleRunNextQueuedRequest = () => {
    if (getSubmitDisabledReason()) return
    return queue.handleRunNextQueuedRequest()
  }
  const queueMetadataStatus = conversationMetadata.isReady
    ? null
    : conversationMetadata.failed
      ? t("playground:composer.queue.conversationLoadFailed", "Conversation details could not be loaded. Retry before sending queued requests.")
      : t("playground:composer.queue.conversationLoading", "Waiting for conversation details before sending queued requests.")

  const queueSubmission = React.useCallback(
    ({
      promptText,
      image,
      intent
    }: {
      promptText: string
      image: string
      intent: ReturnType<typeof resolveSubmissionIntent>
    }) => {
      const documents = buildQueuedDocuments()
      return queue.enqueue({
        promptText,
        image: intent.isImageCommand ? "" : image,
        attachments: documents,
        sourceContext: {
          documents,
          imageBackendOverride: intent.isImageCommand
            ? intent.imageBackendOverride
            : undefined,
          isImageCommand: intent.isImageCommand
        },
        blockedReason: isQueuedDispatchBlockedByComposerState
          ? "draft-attachments-conflict"
          : null
      })
    },
    [
      buildQueuedDocuments,
      isQueuedDispatchBlockedByComposerState,
      queue
    ]
  )

  const submitCurrentRequest = React.useCallback(
    async (
      rawMessage: string,
      image: string,
      options?: { ignorePinnedResults?: boolean }
    ) => {
      if (getSubmitDisabledReason()) return
      if (!connectionReadyRef.current) {
        notification.info({ message: t("playground:composer.connectionRequired", "Connect to your tldw server before sending. Your draft has not been queued.") })
        return
      }
      const connectionGeneration = connectionGenerationRef.current
      const intent = resolveSubmissionIntent(rawMessage, options)
      if (intent.invalidImageCommand) {
        notification.error({
          message: t("error", { defaultValue: "Error" }),
          description: intent.imageCommandMissingProvider
            ? t(
                "sidepanel:composer.imageProviderMissing",
                "Name the image provider: /generate-image:<provider> <prompt>."
              )
            : t(
                "imageCommand.invalidUsage",
                "Use /generate-image:<provider> <prompt>."
              )
        })
        return
      }

      if (!draftReady) {
        notification.info({ message: t("playground:composer.draftLoading", "Your draft is still loading. Try again in a moment.") })
        return
      }
      const savedRoleplay = isSavedRoleplayConversation(greetingHistorySelection)
      if (
        savedRoleplay &&
        !intent.isImageCommand &&
        (intent.combinedMessage !== intent.message ||
          image ||
          selectedDocuments.length ||
          contextFiles.length)
      ) {
        form.setFieldError(
          "message",
          t(
            "playground:composer.roleplayResumeContext",
            "This conversation uses its saved roleplay setup. Start a new chat to add extra context, tools or another mode. Your message is kept."
          )
        )
        return
      }
      const trimmed = savedRoleplay ? intent.message : intent.combinedMessage.trim()
      if (
        !intent.isImageCommand &&
        trimmed.length === 0 &&
        image.length === 0 &&
        selectedDocuments.length === 0 &&
        contextFiles.length === 0
      ) {
        return
      }

      if (intent.isImageCommand && trimmed.length === 0) {
        notification.error({
          message: t("error", { defaultValue: "Error" }),
          description: t(
            "imageCommand.missingPrompt",
            "Image prompt is required."
          )
        })
        return
      }

      if (
        !intent.isImageCommand &&
        !isSavedRoleplayConversation(greetingHistorySelection)
      ) {
        const normalizedSelectedModel = normalizeChatModelId(selectedModel)
        if (!normalizedSelectedModel) {
          form.setFieldError("message", t("formError.noModel"))
          modelPickerRef.current?.openAndFocus()
          return
        }
        const unavailableModel = findUnavailableChatModel(
          [normalizedSelectedModel],
          availableChatModelIds,
          true
        )
        if (unavailableModel) {
          form.setFieldError(
            "message",
            t(
              "playground:composer.validationModelUnavailableInline",
              "Selected model is not available on this server. Refresh models or choose a different model."
            )
          )
          modelPickerRef.current?.openAndFocus()
          return
        }
      }

      const shouldQueueInsteadOfSend = isSending
      if (shouldQueueInsteadOfSend) {
        await stopListening()
        if (!connectionReadyRef.current || connectionGenerationRef.current !== connectionGeneration) return
        stopServerDictation()
        queueSubmission({
          promptText: trimmed,
          image,
          intent
        })
        return
      }

      await sendCurrentFormMessageRef.current(rawMessage, image, options)
    },
    [
      availableChatModelIds,
      contextFiles.length,
      draftReady,
      getSubmitDisabledReason,
      greetingHistorySelection,
      form,
      isSending,
      notification,
      queueSubmission,
      resolveSubmissionIntent,
      selectedDocuments.length,
      selectedModel,
      stopListening,
      stopServerDictation,
      t
    ]
  )

  const submitForm = React.useCallback(
    (options?: { ignorePinnedResults?: boolean }) => {
      form.onSubmit(async (value) => {
        await submitCurrentRequest(value.message, value.image, options)
      })()
    },
    [form, submitCurrentRequest]
  )

  const primaryAction = resolveSidepanelPrimaryAction({
    isSending,
    isConnectionReady,
    sendTitle: sendButtonTitle,
    disabledReason: personaSubmitDisabledReason,
    t: (key, fallback, options) => String(t(key, fallback, options))
  })
  const shouldQueuePrimaryAction = primaryAction.queuesAfterReply
  const primaryActionLabel = primaryAction.label
  const primaryActionTitle = primaryAction.title
  const primaryActionAriaLabel = primaryAction.ariaLabel
  const v5DocumentProcessingFacet = React.useMemo(() => {
    if (contextFiles.length === 0) return null

    const modes = contextFiles.map(
      (file) => file.processingMode ?? DEFAULT_DOCUMENT_PROCESSING_MODE
    )
    const firstMode = modes[0]
    const singleMode = modes.every((mode) => mode === firstMode)
      ? firstMode
      : null
    const modeLabels: Record<DocumentProcessingMode, string> = {
      add_to_chat: String(
        t("playground:documentProcessing.addToChat", "Add to chat")
      ),
      ocr_pages: String(
        t("playground:documentProcessing.ocrPages", "OCR pages")
      ),
      ingest_to_library: String(
        t("playground:documentProcessing.ingestFacet", "Ingest")
      )
    }
    const modeLabel = singleMode
      ? modeLabels[singleMode]
      : String(t("playground:documentProcessing.mixedModes", "Mixed"))
    const fileCountLabel =
      contextFiles.length === 1
        ? String(t("playground:documentProcessing.oneFile", "1 file"))
        : String(
            t("playground:documentProcessing.fileCount", "{{count}} files", {
              count: contextFiles.length
            })
          )

    return {
      fileCountLabel,
      modeLabel,
      ariaLabel: String(
        t(
          "playground:documentProcessing.v5FacetAria",
          "{{count}} document attachments, handling mode {{mode}}",
          {
            count: contextFiles.length,
            mode: modeLabel
          }
        )
      )
    }
  }, [contextFiles, t])

  React.useEffect(() => {
    const handleDrop = (e: DragEvent) => {
      e.preventDefault()
      if (e.dataTransfer?.items) {
        for (let i = 0; i < e.dataTransfer.items.length; i++) {
          if (e.dataTransfer.items[i].type === "text/plain") {
            e.dataTransfer.items[i].getAsString((text) => {
              form.setFieldValue("message", text)
            })
          }
        }
      }
    }
    const handleDragOver = (e: DragEvent) => {
      e.preventDefault()
    }
    const el = textareaRef.current
    if (el) {
      el.addEventListener("drop", handleDrop)
      el.addEventListener("dragover", handleDragOver)
    }

    if (defaultInternetSearchOn) {
      setWebSearch(true)
    }

    if (defaultChatWithWebsite) {
      setChatMode("rag")
    }

    return () => {
      if (el) {
        el.removeEventListener("drop", handleDrop)
        el.removeEventListener("dragover", handleDragOver)
      }
    }
  }, [])

  React.useEffect(() => {
    if (defaultInternetSearchOn) {
      setWebSearch(true)
    }
  }, [defaultInternetSearchOn])

  React.useEffect(() => {
    const handler = (
      event: CustomEvent<{ message?: string; append?: boolean; ifEmptyOnly?: boolean }>
    ) => {
      const incoming = String(event.detail?.message || "").trim()
      if (!incoming) return
      const current = String(form.values.message || "")
      if (event.detail?.ifEmptyOnly && current.trim().length > 0) return
      const nextMessage =
        event.detail?.append && current.trim().length > 0
          ? `${current}\n\n${incoming}`
          : incoming
      form.setFieldValue("message", nextMessage)
      requestAnimationFrame(() => textareaRef.current?.focus())
    }
    window.addEventListener(
      "tldw:set-composer-message",
      handler as EventListener
    )
    return () => {
      window.removeEventListener(
        "tldw:set-composer-message",
        handler as EventListener
      )
    }
  }, [form, form.values.message, textareaRef])

  // A newly raised error must survive until the draft or model changes.
  React.useEffect(() => {
    form.clearFieldError("message")
  }, [form.values.message, selectedModel, form.clearFieldError])

  // Debounce placeholder changes to prevent flashing on flaky connections
  React.useEffect(() => {
    const targetPlaceholder = isConnectionReady
      ? `${t("playground:composer.calmPlaceholder", "Write a message…")} (${composerShortcutHint(t, false)})`
      : uxState === "testing"
        ? t(
            "sidepanel:composer.connectingPlaceholder",
            "Connecting..."
          )
        : t(
            "sidepanel:composer.disconnectedPlaceholder",
            "Not connected — open Settings to connect"
          )

    // Clear any existing timeout
    if (placeholderTimeoutRef.current) {
      clearTimeout(placeholderTimeoutRef.current)
    }

    // Debounce by ~400ms to avoid flashing while keeping the UI responsive
    placeholderTimeoutRef.current = setTimeout(() => {
      setDebouncedPlaceholder(targetPlaceholder)
    }, 400)

    return () => {
      if (placeholderTimeoutRef.current) {
        clearTimeout(placeholderTimeoutRef.current)
        placeholderTimeoutRef.current = null
      }
    }
  }, [isConnectionReady, uxState, t])

  return (
    <React.Profiler id="sidepanel-form-root" onRender={onComposerRenderProfile}>
      <div
        className={`flex min-h-0 w-full min-w-0 flex-col items-center ${composerPadding}`}>
      <div className="flex w-full justify-end"><ChatDraftRecovery creationRecovery={creationRecovery} onReviewCreatedChat={reviewCreatedChat} onCopyCreationText={copyCreationText} onFindConversations={onFindConversations} listDrafts={listRetainedDrafts} copyDraft={copyRetainedDraft} onRestore={onRecoverDraft} disabled={!draftReady} draftOwnerVerificationState={draftOwnerVerificationState} retryDraftOwnerVerification={retryDraftOwnerVerification} /></div>
      <QuickPromptInsertionReview form={form} ready={draftReady}
        destinationKey={JSON.stringify([draftOwnerKey, historyId, serverChatId, draftAddress, sourceDraftRevision])}
        captureGuard={() => captureHandoffGuard(false)} textareaRef={textareaRef}
        setMessageValue={(value) => form.setFieldValue("message", value)} />
      <ChatGreetingPicker selectedCharacter={storedCharacter} selectedCharacterMode={getAssistantSelectionMode(characterToAssistantSelection(storedCharacter))}
        messages={messages} historyId={historyId} serverChatId={serverChatId}
        ready={draftReady && !characterMeta?.isLoading && !temporaryChat && greetingHistorySelection?.getCurrent().status === "idle" && !greetingHistorySelection.getCurrent().owner}
        scope={draftAddress?.kind === "fresh" ? draftAddress.scope : undefined}
        viewKey={String(useStoreMessageOption.getState().chatDraftRevision)}
        disabled={isSending || streaming || greetingStarting}
        blockedReason={creationRecovery.unavailable || (creationRecovery.active && !["prepared", "settled"].includes(creationRecovery.active.state)) ? t("sidepanel:greetingPicker.reviewCreation", "Review the previous save in Recover drafts before saving another opening.") : null}
          inputRevision={form.getRevision()} onStartGreeting={startCharacterGreeting} onStartWithMessage={() => textareaRef.current?.focus()} className="mb-3" />
      <div
        className={`relative z-10 flex min-h-0 w-full min-w-0 flex-col items-center justify-center ${composerGap} text-body`}>
        <div className="relative flex min-h-0 w-full min-w-0 flex-row justify-center gap-2">
          <div
            className={composerCardClass}>
            <div className="flex min-h-0 flex-col">
              <div className="flex min-h-0">
                <form
                  data-prompt-assist-collision-surface
                  onSubmit={(event) => {
                    event.preventDefault()
                    void submitForm()
                  }}
                  className="min-h-0 min-w-0 flex-1 flex flex-col items-center"
                >
                  <input
                    id="file-upload"
                    name="file-upload"
                    type="file"
                    className="sr-only"
                    ref={attachmentHandler.fileInputRef}
                    accept="image/*"
                    multiple={false}
                    tabIndex={-1}
                    aria-hidden="true"
                    aria-label={t("playground:actions.attachImage", "Attach image") as string}
                    onChange={attachmentHandler.onFileInputChange}
                  />
                  <input
                    id="context-file-upload"
                    name="context-file-upload"
                    type="file"
                    className="sr-only"
                    ref={contextFileInputRef}
                    multiple
                    tabIndex={-1}
                    aria-hidden="true"
                    aria-label={t("playground:actions.attachDocument", "Attach document") as string}
                    onChange={handleContextFileChange}
                  />
                  <div
                    className={`flex min-h-0 w-full min-w-0 flex-col px-1 ${
                      !isConnectionReady
                        ? "rounded-md border border-dashed border-warn bg-warn/10"
                        : ""
                    }`}>
                    <div data-sidepanel-dock-optional className="min-h-0 w-full overflow-y-auto overscroll-contain">{/* XS-15: optional rows scroll here; the textarea and Send below never do. */}
                    {/* XS-15: model parameters as one Runtime chip (Pro mode only) */}
                    {wrapComposerProfile(
                      "sidepanel-model-params-panel",
                      <SidepanelRuntimeChip
                        onOpenFullSettings={handleOpenModelSettings}
                        selectedModel={selectedModel}
                      />
                    )}
                    {/* Connection status indicator when disconnected */}
                    {wrapComposerProfile(
                      "sidepanel-connection-status",
                      <ConnectionStatusIndicator
                        isConnectionReady={isConnectionReady}
                        uxState={uxState}
                        onOpenSettings={openSettings}
                      />
                    )}
                    {/* XS-15: Search & Context opens as an overlay sheet */}
                    {isProMode && (
                      wrapComposerProfile(
                        "sidepanel-knowledge-panel",
                        <SidepanelKnowledgeSheet
                          onInsert={handleKnowledgeInsert}
                          onAsk={handleKnowledgeAsk}
                          open={knowledgePanelOpen}
                          onOpenChange={handleKnowledgePanelOpenChange}
                          currentMessage={knowledgePanelOpen ? deferredComposerInput : ""}
                          showAttachedContext
                          attachedTabs={selectedDocuments}
                          availableTabs={availableTabs}
                          attachedFiles={contextFiles}
                          onAddTab={addDocument}
                          onRemoveTab={removeDocument}
                          onClearTabs={clearSelectedDocuments}
                          onRefreshTabs={reloadTabs}
                          onAddFile={handleKnowledgeAddFile}
                          onRemoveFile={handleKnowledgeRemoveFile}
                          onClearFiles={handleKnowledgeClearFiles}
                        />
                      )
                    )}
                    {/* Queued messages banner - shown above input area */}
                    {queuedMessages.length > 0 && queueMetadataStatus && (
                      <div role="status" className="px-2 py-1 text-xs text-text-subtle">
                        {queueMetadataStatus}
                        {conversationMetadata.failed && (
                          <button type="button" className="ml-2 underline" disabled={!isConnectionReady}
                            onClick={conversationMetadata.retryMetadata}>
                            {t("playground:composer.queue.retryConversation", "Retry conversation details")}
                          </button>
                        )}
                      </div>
                    )}
                    {wrapComposerProfile(
                      "sidepanel-queued-banner",
                      <ChatQueuePanel
                        queue={queuedMessages}
                        isConnectionReady={isConnectionReady}
                        isStreaming={isSending || greetingStarting}
                        onRunNext={handleRunNextQueuedRequest}
                        onRunNow={handleRunQueuedRequest}
                        onDelete={queuedRequestActions.remove}
                        onMove={queuedRequestActions.move}
                        onUpdate={queuedRequestActions.update}
                        onClearAll={queuedRequestActions.clear}
                        onOpenDiagnostics={openDiagnostics}
                        forceRunDisabledReason={cancelCurrentAndRunDisabledReason}
                        dispatchDisabledReason={getSubmitDisabledReason() ?? queueMetadataStatus}
                      />
                    )}
                    {contextChips.length > 0 && (
                      <div className="px-2 pb-2">
                        <div className="mb-1 text-[10px] font-semibold uppercase tracking-[0.2em] text-text-subtle">
                          {t("playground:composer.contextLabel", "Context")}
                        </div>
                        {wrapComposerProfile(
                          "sidepanel-context-chips",
                          <ContextChips
                            items={contextChips}
                            ariaLabel={t("playground:composer.contextLabel", "Context:")}
                            className="flex flex-wrap items-center gap-2"
                          />
                        )}
                      </div>
                    )}
                    {contextFiles.length > 0
                      ? wrapComposerProfile(
                          "sidepanel-document-processing-choices",
                          <DocumentProcessingChoices
                            files={contextFiles}
                            onChangeFiles={setContextFiles}
                          />
                        )
                      : null}
                    </div>
                    {(() => {
                      const composerTextareaShellNode = (
                        <div className="relative min-w-0">
                      {wrapComposerProfile(
                        "sidepanel-textarea-shell",
                        <div className="relative min-w-0 rounded-2xl border border-border/70 bg-surface/80 px-1 py-1.5 transition focus-within:border-focus/60 focus-within:ring-2 focus-within:ring-focus/30">
                          <SlashCommandMenu
                            open={showSlashMenu}
                            commands={filteredSlashCommands}
                            activeIndex={slashActiveIndex}
                            onActiveIndexChange={setSlashActiveIndex}
                            onSelect={handleSlashCommandPick}
                            emptyLabel={t("common:commandPalette.noResults", "No results found")}
                            className="relative mx-3 mb-2"
                            listboxId={slashCombobox.listboxId}
                          />
                          <MentionsMenu
                            open={showMentionMenu}
                            items={mentionItems}
                            activeIndex={mentionActiveIndex}
                            onActiveIndexChange={setMentionActiveIndex}
                            onSelect={handleMentionSelect}
                            emptyLabel={t("sidepanel:composer.noMentions", "No matches found")}
                            className="relative mx-3 mb-2"
                            listboxId={mentionCombobox.listboxId}
                          />
                          <textarea
                            id="textarea-message"
                            onKeyDown={(e) => handleKeyDown(e)}
                            ref={attachTextarea}
                            data-testid="chat-input"
                            className="w-full resize-none border-0 bg-transparent px-3 py-2 text-body text-text placeholder:text-text-muted/80 focus-within:outline-none focus:ring-0 focus-visible:ring-0 ring-0 dark:ring-0"
                            aria-label={t("sidepanel:composer.messageAriaLabel", "Message input")}
                            {...(showMentionMenu ? mentionCombobox : slashCombobox).inputProps}
                            onPaste={handlePaste}
                            rows={1}
                            style={{ minHeight: `${textareaMinHeight}px` }}
                            tabIndex={0}
                            onCompositionStart={() => {
                              if (!isFirefoxTarget) {
                                setTyping(true)
                              }
                            }}
                            onCompositionEnd={() => {
                              if (!isFirefoxTarget) {
                                setTyping(false)
                              }
                            }}
                            placeholder={debouncedPlaceholder || `${t("playground:composer.calmPlaceholder", "Write a message…")} (${composerShortcutHint(t, false)})`}
                            {...messageInputProps}
                            onChange={(event) => {
                              messageInputProps.onChange(event)
                              if (tabMentionsEnabled && textareaRef.current) {
                                handleTextChange(
                                  event.target.value,
                                  textareaRef.current.selectionStart || 0
                                )
                              }
                            }}
                            onSelect={() => {
                              if (tabMentionsEnabled && textareaRef.current) {
                                handleTextChange(
                                  textareaRef.current.value,
                                  textareaRef.current.selectionStart || 0
                                )
                              }
                            }}
                          />
                        </div>
                      )}
                      {/* Draft saved indicator */}
                      {draftSaved && (
                        <span
                          className="absolute bottom-1 right-2 text-label text-text-muted transition-opacity pointer-events-none"
                          role="status"
                          aria-live="polite"
                        >
                          {t("sidepanel:composer.draftSaved", "Draft saved")}
                        </span>
                      )}
                        </div>
                      )

                      const composerResponseStatusNode = (
                        <SidepanelResponseStatus
                          isSending={isSending}
                          messages={messages}
                          selectedModel={selectedModel}
                          models={chatModels}
                          className="px-2 py-1"
                        />
                      )

                      const composerInlineMessagesNode = (
                        <>
                          {personaSubmitDisabledReason && <p role="status" className="px-2 py-1 text-sm text-text-muted">{personaSubmitDisabledReason}</p>}
                          {isConnectionReady && (!isProMode || isNextgenV5Composer) && <ModelSelect
                            ref={modelPickerRef}
                            iconClassName="size-4"
                            showSelectedName
                          />}
                          {form.errors.message && (
                            <div
                              role="alert"
                              aria-live="assertive"
                              aria-atomic="true"
                              className="flex items-center justify-between gap-2 px-2 py-1 text-xs text-danger animate-shake"
                            >
                              <div className="flex items-center gap-2">
                                <svg className="h-3.5 w-3.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
                                  <path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7 4a1 1 0 11-2 0 1 1 0 012 0zm-1-9a1 1 0 00-1 1v4a1 1 0 102 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                                </svg>
                                <span>{form.errors.message}</span>
                              </div>
                              <button
                                type="button"
                                onClick={() => form.clearFieldError("message")}
                                className="flex-shrink-0 text-danger hover:text-danger"
                                aria-label={t("common:dismiss", "Dismiss")}
                                title={t("common:dismiss", "Dismiss")}
                              >
                                <X className="h-3 w-3" />
                              </button>
                            </div>
                          )}
                          {!form.errors.message && isConnectionReady && !streaming && isProMode && (
                            <div className="px-2 py-1 text-label text-text-subtle">
                              {!selectedModel ? (
                                <span className="flex items-center gap-1">
                                  <svg className="h-3 w-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                                  </svg>
                                  {t("sidepanel:composer.hints.selectModel", "Select a model above to start chatting")}
                                </span>
                              ) : form.values.message.trim().length === 0 && form.values.image.length === 0 ? (
                                <span>
                                  {sendWhenEnter
                                    ? t("sidepanel:composer.hints.typeAndEnter", "Type a message and press Enter to send")
                                    : t("sidepanel:composer.hints.typeAndClick", "Type a message and click Send")}
                                </span>
                              ) : null}
                            </div>
                          )}
                        </>
                      )

                      const promptAssistAction = (
                        <PromptAssistComposerAction
                          form={form}
                          messageRevision={messageRevision}
                          promptAssistMutation={promptAssistMutation}
                          promptAssistSavedAttemptId={promptAssistSavedAttemptId}
                          modelSelection={selectedModel?.trim()
                            ? {
                                selected_model: selectedModel,
                                provider_hint:
                                  currentChatApiProvider ?? undefined
                              }
                            : null}
                          promptAssistContextKey={serverChatId
                            ? `server:${serverChatId}`
                            : historyId
                              ? `local:${historyId}`
                              : "local:sidepanel-draft"}
                          promptAssistBackendKey={promptAssistBackendKey}
                          promptAssistAuthorizationRevision={
                            promptAssistAuthorizationRevision
                          }
                          sending={isSending || streaming}
                          surfaceOpen
                          narrow
                          onSelectModel={() => setOpenModelSettings(true)}
                          onReturnFocus={promptAssistReturnFocus}
                        />
                      )

                      const composerControlAreaNode = (
                        <div className="mt-2 flex min-w-0 flex-col gap-2">
                      <Tooltip title={persistenceTooltip}>
                        <SidepanelPersistenceSwitch
                          checked={!temporaryChat}
                          disabled={temporaryChatLocked || isFireFoxPrivateMode}
                          onChange={(checked) =>
                            handleToggleTemporaryChat(!checked)
                          }
                          ariaLabel={persistenceControlLabel}
                          label={temporaryChatToggleLabel}
                        />
                      </Tooltip>
                      <div className="flex w-full min-w-0 flex-row flex-wrap items-center justify-between gap-1.5">
                      {isProMode ? (
                        <>
                          {/* Control Row - contains Prompt, Model, RAG, and More tools */}
                          {wrapComposerProfile(
                            "sidepanel-control-row",
                            <ControlRow
                              selectedModel={selectedModel}
                              currentProvider={currentChatApiProvider}
                              selectedSystemPrompt={selectedSystemPrompt}
                              setSelectedSystemPrompt={setSelectedSystemPrompt}
                              setSelectedQuickPrompt={setSelectedQuickPrompt}
                              selectedCharacterId={selectedCharacterId}
                              setSelectedCharacterId={setSelectedCharacterId}
                              serverChatId={serverChatId}
                              promptAssistContextKey={
                                serverChatId
                                  ? `server:${serverChatId}`
                                  : historyId
                                    ? `local:${historyId}`
                                    : "local:sidepanel-draft"
                              }
                              promptAssistBackendKey={promptAssistBackendKey}
                              promptAssistAuthorizationRevision={
                                promptAssistAuthorizationRevision
                              }
                              conversationContextComposition={
                                conversationContextComposition.composition
                              }
                              conversationContextStatus={
                                conversationContextComposition.status
                              }
                              conversationContextSaveSelection={
                                conversationContextComposition.saveSelection
                              }
                              webSearch={webSearch}
                              setWebSearch={setWebSearch}
                              chatMode={chatMode}
                              setChatMode={setChatMode}
                              onImageUpload={onInputChange}
                              onToggleRag={handleRagToggle}
                              isConnected={isConnectionReady}
                              toolChoice={toolChoice}
                              setToolChoice={setToolChoice}
                              chatLoopStatus={chatLoopState.status}
                              pendingApprovalsCount={chatLoopState.pendingApprovals.length}
                              runningToolCount={chatLoopState.inflightToolCallIds.length}
                              fullPage={fullPage}
                              modelPickerRef={modelPickerRef}
                            />
                          )}
                          <div className="flex min-w-0 flex-wrap items-center justify-end gap-2">
                            <div
                              role="group"
                              aria-label={t(
                                "playground:composer.actions",
                                "Send options"
                              )}
                              className="flex min-w-0 flex-wrap items-center gap-2">
                              {/* L15: gap-2 provides visual separation */}
                              <>
                                  <>
                                    <Tooltip
                                      title={t("playground:actions.upload", "Attach image")}
                                    >
                                      <button
                                        type="button"
                                        onClick={openUploadDialog}
                                        data-testid="chat-upload-image-inline"
                                        className="inline-flex min-h-8 min-w-8 [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11 items-center justify-center rounded-md border border-border bg-surface text-text-muted transition-colors hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                                        aria-label={t(
                                          "playground:actions.upload",
                                          "Attach image"
                                        )}
                                        title={t(
                                          "playground:actions.upload",
                                          "Attach image"
                                        )}
                                      >
                                        <ImageIcon className="h-4 w-4" />
                                      </button>
                                    </Tooltip>
                                    <div className="flex items-center gap-1">
                                      <Tooltip
                                        title={
                                          voiceChatAvailable
                                            ? voiceChatStatusLabel
                                            : voiceChatUnavailableMessage
                                        }
                                      >
                                        <button
                                          type="button"
                                          onClick={handleVoiceChatToggle}
                                          disabled={!voiceChatAvailable || isSending}
                                          className={`rounded-md border p-1 transition hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50 ${voiceChatToneClass}`}
                                          aria-label={voiceChatStatusLabel}
                                        >
                                          <Headphones className="h-4 w-4" />
                                        </button>
                                      </Tooltip>
                                      <Popover content={voiceChatSettingsContent} trigger="click">
                                        <button
                                          type="button"
                                          className="rounded-md border border-border p-1 text-text-muted hover:bg-surface2 hover:text-text"
                                          aria-label={t(
                                            "playground:voiceChat.settingsButton",
                                            "Voice chat settings"
                                          )}
                                        >
                                          <Settings2 className="h-3.5 w-3.5" />
                                        </button>
                                      </Popover>
                                    </div>
                                    {hasVoiceInputControls && (
                                      <Tooltip
                                        title={
                                          !speechAvailable
                                            ? t(
                                                "playground:actions.speechUnavailableBody",
                                                "Connect to a tldw server that exposes the audio transcriptions API to use dictation."
                                              )
                                            : speechUsesServer
                                              ? t(
                                                  "playground:tooltip.speechToTextServer",
                                                  "Dictation via your tldw server"
                                                )
                                              : t(
                                                  "playground:tooltip.speechToTextBrowser",
                                                  "Dictation via browser speech recognition"
                                                )
                                        }
                                      >
                                        <button
                                          type="button"
                                          onClick={handleDictationToggle}
                                          disabled={!speechAvailable || voiceChatEnabled}
                                          className={`rounded-md border border-border p-1 text-text-muted hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-50 ${
                                            speechAvailable &&
                                            ((speechUsesServer && isServerDictating) ||
                                              (!speechUsesServer && isListening))
                                              ? "border-primary text-primaryStrong"
                                              : ""
                                          }`}
                                          aria-label={
                                            !speechAvailable
                                              ? (t(
                                                  "playground:actions.speechUnavailableTitle",
                                                  "Dictation unavailable"
                                                ) as string)
                                              : speechUsesServer
                                                ? (isServerDictating
                                                    ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                    : (t("playground:actions.speechStart", "Start dictation") as string))
                                                : (isListening
                                                    ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                    : (t("playground:actions.speechStart", "Start dictation") as string))
                                          }
                                          title={
                                            !speechAvailable
                                              ? (t(
                                                  "playground:actions.speechUnavailableTitle",
                                                  "Dictation unavailable"
                                                ) as string)
                                              : speechUsesServer
                                                ? (isServerDictating
                                                    ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                    : (t("playground:actions.speechStart", "Start dictation") as string))
                                                : (isListening
                                                    ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                    : (t("playground:actions.speechStart", "Start dictation") as string))
                                          }
                                        >
                                          <MicIcon className="h-4 w-4" />
                                        </button>
                                      </Tooltip>
                                    )}
                                    <Tooltip
                                      title={t(
                                        "playground:characterRail.title",
                                        "Character controls"
                                      )}
                                    >
                                      <button
                                        type="button"
                                        data-testid="chat-character-controls-trigger"
                                        onClick={() =>
                                          setCharacterControlsOpen(true)
                                        }
                                        className="inline-flex h-8 w-8 [@media(pointer:coarse)]:h-11 [@media(pointer:coarse)]:w-11 items-center justify-center rounded-md border border-border bg-surface text-text-muted transition-colors hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                                        aria-label={t(
                                          "playground:characterRail.title",
                                          "Character controls"
                                        )}
                                      >
                                        <UserCircle2 className="h-4 w-4" />
                                      </button>
                                    </Tooltip>
                                  </>
                                {primaryAction.showStop && (
                                  <Tooltip title={t("tooltip.stopStreaming")}>
                                    <button
                                      type="button"
                                      onClick={stopStreamingFromUi}
                                      data-testid="chat-stop-streaming"
                                      className="rounded-md border border-border p-1 text-text-muted hover:bg-surface2 hover:text-text"
                                      title={t(
                                        "playground:composer.stopStreaming",
                                        "Stop streaming response"
                                      )}
                                    >
                                      <StopCircleIcon className="h-5 w-5" />
                                      <span className="sr-only">
                                        {t(
                                          "playground:composer.stopStreaming",
                                          "Stop streaming response"
                                        )}
                                      </span>
                                    </button>
                                  </Tooltip>
                                )}
                                <SidepanelComposerControlArea
                                  promptAssistAction={promptAssistAction}>
                                  <Space.Compact>
                                  <button
                                    aria-label={primaryActionAriaLabel}
                                    disabled={!isConnectionReady || Boolean(personaSubmitDisabledReason)}
                                    data-testid="chat-send"
                                    title={primaryActionTitle}
                                    type={shouldQueuePrimaryAction ? "button" : "submit"}
                                    onClick={
                                      shouldQueuePrimaryAction
                                        ? () => {
                                            void submitForm()
                                          }
                                        : undefined
                                    }
                                    className="inline-flex min-h-8 [@media(pointer:coarse)]:min-h-11 items-center gap-2 rounded-l-md border border-border bg-surface px-3 text-sm text-text transition-colors hover:bg-surface2"
                                  >
                                    {!shouldQueuePrimaryAction && sendWhenEnter ? (
                                      <svg
                                        xmlns="http://www.w3.org/2000/svg"
                                        fill="none"
                                        stroke="currentColor"
                                        strokeLinecap="round"
                                        strokeLinejoin="round"
                                        strokeWidth="2"
                                        className="h-4 w-4"
                                        viewBox="0 0 24 24"
                                      >
                                        <path d="M9 10L4 15 9 20"></path>
                                        <path d="M20 4v7a4 4 0 01-4 4H4"></path>
                                      </svg>
                                    ) : null}
                                    {primaryActionLabel}
                                  </button>
                                  <Dropdown
                                    trigger={["click"]}
                                    menu={{
                                      items: [
                                        {
                                          key: "send-section",
                                          type: "group",
                                          label: t(
                                            "playground:composer.actions",
                                            "Send options"
                                          ),
                                          children: [
                                            {
                                              key: 1,
                                              label: (
                                                <Checkbox
                                                  checked={sendWhenEnter}
                                                  onChange={(e) =>
                                                    setSendWhenEnter(e.target.checked)
                                                  }>
                                                  {t("sendWhenEnter")}
                                                </Checkbox>
                                              )
                                            }
                                          ]
                                        },
                                        {
                                          type: "divider",
                                          key: "divider-1"
                                        },
                                        {
                                          key: "context-section",
                                          type: "group",
                                          label: t(
                                            "playground:composer.coreTools",
                                            "Conversation options"
                                          ),
                                          children: [
                                            {
                                              key: 2,
                                              label: (
                                                <Checkbox
                                                  checked={chatMode === "rag"}
                                                  onChange={(e) => {
                                                    setChatMode(
                                                      e.target.checked
                                                        ? "rag"
                                                        : "normal"
                                                    )
                                                  }}>
                                                  {t("common:chatWithCurrentPage")}
                                                </Checkbox>
                                              )
                                            },
                                            {
                                              key: 3,
                                              label: (
                                                <Checkbox
                                                  checked={useOCR}
                                                  onChange={(e) =>
                                                    setUseOCR(e.target.checked)
                                                  }>
                                                  {t("useOCR")}
                                                </Checkbox>
                                              )
                                            }
                                          ]
                                        }
                                      ]
                                    }}
                                  >
                                    <button
                                      type="button"
                                      aria-label={
                                        t(
                                          "playground:composer.sendOptions",
                                          "Open message delivery options"
                                        ) as string
                                      }
                                      title={
                                        t(
                                          "playground:composer.sendOptions",
                                          "Open message delivery options"
                                        ) as string
                                      }
                                      className="inline-flex min-h-8 [@media(pointer:coarse)]:min-h-11 items-center rounded-r-md border border-l-0 border-border bg-surface px-2 text-text transition-colors hover:bg-surface2"
                                    >
                                      <svg
                                        xmlns="http://www.w3.org/2000/svg"
                                        fill="none"
                                        viewBox="0 0 24 24"
                                        strokeWidth={1.5}
                                        stroke="currentColor"
                                        className="w-4 h-4"
                                      >
                                        <path
                                          strokeLinecap="round"
                                          strokeLinejoin="round"
                                          d="m19.5 8.25-7.5 7.5-7.5-7.5"
                                        />
                                      </svg>
                                    </button>
                                  </Dropdown>
                                  </Space.Compact>
                                </SidepanelComposerControlArea>
                                <Tooltip
                                  title={
                                    t("common:currentChatModelSettings") as string
                                  }>
                                  <button
                                    type="button"
                                    onClick={() => setOpenModelSettings(true)}
                                    className={`rounded-md p-1 text-text-muted hover:bg-surface2 hover:text-text ${
                                      streaming ? "border border-border" : ""
                                    }`}
                                    title={t(
                                      "playground:composer.openModelSettings",
                                      "Open current chat settings"
                                    )}
                                  >
                                    <Gauge className="h-5 w-5" />
                                    <span className="sr-only">
                                      {t(
                                        "playground:composer.openModelSettings",
                                        "Open current chat settings"
                                      )}
                                    </span>
                                  </button>
                                </Tooltip>
                              </>
                            </div>
                          </div>
                        </>
                      ) : (
                        <>
                          <div className="flex flex-wrap items-end gap-2">
                            <div className="flex flex-col items-center gap-1">
                              <Tooltip
                                title={t("playground:actions.upload", "Attach image")}
                              >
                                <button
                                  type="button"
                                  onClick={openUploadDialog}
                                  className="h-11 w-11 min-h-[44px] min-w-[44px] rounded-full border border-border p-0 text-text-muted hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                                  aria-label={t(
                                    "playground:actions.upload",
                                    "Attach image"
                                  )}
                                  title={t(
                                    "playground:actions.upload",
                                    "Attach image"
                                  )}
                                >
                                  <ImageIcon className="h-4 w-4" />
                                </button>
                              </Tooltip>
                              <span className="text-[10px] font-medium leading-none text-text-subtle">
                                {t("playground:actions.uploadShort", "Image")}
                              </span>
                            </div>
                            {hasVoiceInputControls && (
                              <div className="flex flex-wrap items-end gap-1.5">
                                <div className="flex flex-col items-center gap-1">
                                  <Tooltip
                                    title={
                                      voiceChatAvailable
                                        ? voiceChatStatusLabel
                                        : voiceChatUnavailableMessage
                                    }
                                  >
                                    <button
                                      type="button"
                                      onClick={handleVoiceChatToggle}
                                      disabled={!voiceChatAvailable || isSending}
                                      className={`h-11 w-11 min-h-[44px] min-w-[44px] rounded-full border p-0 transition hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50 ${voiceChatToneClass}`}
                                      aria-label={voiceChatStatusLabel}
                                    >
                                      <Headphones className="h-4 w-4" />
                                    </button>
                                  </Tooltip>
                                  <span className="text-[10px] font-medium leading-none text-text-subtle">
                                    {t("playground:voiceChat.toggleShort", "Voice")}
                                  </span>
                                </div>
                                <div className="flex flex-col items-center gap-1">
                                  <Popover content={voiceChatSettingsContent} trigger="click">
                                    <button
                                      type="button"
                                      className="h-11 w-11 min-h-[44px] min-w-[44px] rounded-full border border-border p-0 text-text-muted hover:bg-surface2"
                                      aria-label={t(
                                        "playground:voiceChat.settingsButton",
                                        "Voice chat settings"
                                      )}
                                    >
                                      <Settings2 className="h-3.5 w-3.5" />
                                    </button>
                                  </Popover>
                                  <span className="text-[10px] font-medium leading-none text-text-subtle">
                                    {t("playground:voiceChat.settingsShort", "Config")}
                                  </span>
                                </div>
                                <div className="flex flex-col items-center gap-1">
                                  <Tooltip
                                    title={
                                      !speechAvailable
                                        ? t(
                                            "playground:actions.speechUnavailableBody",
                                            "Connect to a tldw server that exposes the audio transcriptions API to use dictation."
                                          )
                                        : speechUsesServer
                                          ? t(
                                              "playground:tooltip.speechToTextServer",
                                              "Dictation via your tldw server"
                                            )
                                          : t(
                                              "playground:tooltip.speechToTextBrowser",
                                              "Dictation via browser speech recognition"
                                            )
                                    }
                                  >
                                    <button
                                      type="button"
                                      onClick={handleDictationToggle}
                                      disabled={!speechAvailable || voiceChatEnabled}
                                      className={`h-11 w-11 min-h-[44px] min-w-[44px] rounded-full border border-border p-0 text-text-muted hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50 ${
                                        speechAvailable &&
                                        ((speechUsesServer && isServerDictating) ||
                                          (!speechUsesServer && isListening))
                                          ? "border-primary text-primaryStrong"
                                          : ""
                                      }`}
                                      aria-label={
                                        !speechAvailable
                                          ? (t(
                                              "playground:actions.speechUnavailableTitle",
                                              "Dictation unavailable"
                                            ) as string)
                                          : speechUsesServer
                                            ? (isServerDictating
                                                ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                : (t("playground:actions.speechStart", "Start dictation") as string))
                                            : (isListening
                                                ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                : (t("playground:actions.speechStart", "Start dictation") as string))
                                      }
                                      title={
                                        !speechAvailable
                                          ? (t(
                                              "playground:actions.speechUnavailableTitle",
                                              "Dictation unavailable"
                                            ) as string)
                                          : speechUsesServer
                                            ? (isServerDictating
                                                ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                : (t("playground:actions.speechStart", "Start dictation") as string))
                                            : (isListening
                                                ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                : (t("playground:actions.speechStart", "Start dictation") as string))
                                      }
                                    >
                                      <MicIcon className="h-4 w-4" />
                                    </button>
                                  </Tooltip>
                                  <span className="text-[10px] font-medium leading-none text-text-subtle">
                                    {t("playground:actions.speechShort", "Dictate")}
                                  </span>
                                </div>
                                <div className="flex flex-col items-center gap-1">
                                  <Tooltip
                                    title={t(
                                      "playground:characterRail.title",
                                      "Character controls"
                                    )}
                                  >
                                    <button
                                      type="button"
                                      data-testid="chat-character-controls-trigger"
                                      onClick={() =>
                                        setCharacterControlsOpen(true)
                                      }
                                      className="h-11 w-11 min-h-[44px] min-w-[44px] rounded-full border border-border p-0 text-text-muted transition-colors hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                                      aria-label={t(
                                        "playground:characterRail.title",
                                        "Character controls"
                                      )}
                                    >
                                      <UserCircle2 className="h-4 w-4" />
                                    </button>
                                  </Tooltip>
                                  <span className="text-[10px] font-medium leading-none text-text-subtle">
                                    {t("playground:characterRail.shortLabel", "Character")}
                                  </span>
                                </div>
                              </div>
                            )}
                          </div>
                          <div className="flex items-end gap-2">
                            {primaryAction.showStop && (
                              <div className="flex flex-col items-center gap-1">
                                <Tooltip title={t("tooltip.stopStreaming")}>
                                  <button
                                    type="button"
                                    onClick={stopStreamingFromUi}
                                    data-testid="chat-stop-streaming"
                                    className="h-11 w-11 min-h-[44px] min-w-[44px] rounded-full border border-border p-0 text-text-muted hover:bg-surface2 hover:text-text"
                                    aria-label={t(
                                      "playground:composer.stopStreaming",
                                      "Stop streaming response"
                                    )}
                                    title={t(
                                      "playground:composer.stopStreaming",
                                      "Stop streaming response"
                                    )}
                                  >
                                    <StopCircleIcon className="h-4 w-4" />
                                  </button>
                                </Tooltip>
                                <span className="text-[10px] font-medium leading-none text-text-subtle">
                                  {t("playground:composer.stopShort", "Stop")}
                                </span>
                              </div>
                            )}
                            <SidepanelComposerControlArea
                              promptAssistAction={promptAssistAction}>
                            <Button
                              type={shouldQueuePrimaryAction ? "button" : "submit"}
                              onClick={
                                shouldQueuePrimaryAction
                                  ? () => {
                                      void submitForm()
                                    }
                                  : undefined
                              }
                              variant="primary"
                              size="sm"
                              ariaLabel={primaryActionAriaLabel}
                              disabled={!isConnectionReady || Boolean(personaSubmitDisabledReason)}
                              title={primaryActionTitle}
                              className="min-h-[44px] rounded-full px-4 text-[11px] font-semibold uppercase tracking-[0.12em]"
                            >
                              {primaryActionLabel}
                            </Button>
                            </SidepanelComposerControlArea>
                          </div>
                        </>
                      )}
                        </div>
                        </div>
                      )

                      if (nextgenComposerEnabled) {
                        const sharedNoticesSlot = (
                          <>
                            {composerInlineMessagesNode}
                            {composerResponseStatusNode}
                          </>
                        )

                        // Compact brief for V3 in the sidepanel — same idea
                        // as Playground's, trimmed to the data Sidepanel
                        // actually has (no character picker, no source list
                        // beyond chat-with-page mode). Click handlers route
                        // to the same actions the legacy controls expose.
                        const briefSections = [
                          {
                            id: "sidepanel-brief",
                            label: "Brief",
                            fields: [
                              {
                                id: "model",
                                fieldKey: "mdl",
                                value: selectedModel || "—",
                                active: Boolean(selectedModel),
                                onClick: () => setOpenModelSettings(true),
                                "aria-label": selectedModel
                                  ? `Change model (current: ${selectedModel})`
                                  : "Pick a model",
                              },
                              {
                                id: "mode",
                                fieldKey: "mod",
                                value: chatMode,
                                active: chatMode !== "normal",
                                onClick: () =>
                                  setChatMode(
                                    chatMode === "rag" ? "normal" : "rag"
                                  ),
                                "aria-label":
                                  chatMode === "rag"
                                    ? "Switch to normal chat mode"
                                    : "Switch to chat-with-page (RAG) mode",
                              },
                              {
                                id: "web",
                                fieldKey: "web",
                                value: webSearch ? "on" : "off",
                                active: webSearch,
                                onClick: () => setWebSearch(!webSearch),
                                "aria-label": webSearch
                                  ? "Turn web search off"
                                  : "Turn web search on",
                              },
                            ],
                          },
                        ]
                        const handleV5PaletteTrigger = () => {
                          const current = form.values.message
                          form.setFieldValue(
                            "message",
                            current.endsWith("/") ? current : `${current}/`
                          )
                          textareaRef.current?.focus()
                        }
                        const v5ComposerFacets = [
                          {
                            id: "model",
                            fieldKey: "Model",
                            value: selectedModel || "Pick",
                            active: Boolean(selectedModel),
                            onClick: handleOpenModelSettings,
                            "aria-label": selectedModel
                              ? `Change model (current: ${selectedModel})`
                              : "Pick a model",
                          },
                          {
                            id: "mode",
                            fieldKey: "Mode",
                            value: chatMode === "rag" ? "RAG" : "Chat",
                            active: chatMode !== "normal",
                            onClick: () =>
                              setChatMode(chatMode === "rag" ? "normal" : "rag"),
                            "aria-label":
                              chatMode === "rag"
                                ? "Switch to normal chat mode"
                                : "Switch to chat-with-page (RAG) mode",
                          },
                          {
                            id: "web",
                            fieldKey: "Web",
                            value: webSearch ? "On" : "Off",
                            active: webSearch,
                            onClick: handleWebSearchToggle,
                            "aria-label": webSearch
                              ? "Turn web search off"
                              : "Turn web search on",
                          },
                          ...(v5DocumentProcessingFacet
                            ? [
                                {
                                  id: "docs",
                                  fieldKey: "Files",
                                  value: v5DocumentProcessingFacet.fileCountLabel,
                                  active: true,
                                  "aria-label": v5DocumentProcessingFacet.ariaLabel,
                                },
                                {
                                  id: "doc-mode",
                                  fieldKey: "Doc",
                                  value: v5DocumentProcessingFacet.modeLabel,
                                  active: true,
                                  "aria-label": v5DocumentProcessingFacet.ariaLabel,
                                },
                              ]
                            : []),
                        ]
                        const v5ActionButtonClass =
                          "inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-full border border-border bg-surface text-text-muted transition-colors hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus disabled:cursor-not-allowed disabled:opacity-50"
                        const v5InlineSlot = (
                          <>
                              <>
                                <Tooltip
                                  title={t(
                                    "playground:actions.attachDocument",
                                    "Attach document"
                                  )}
                                >
                                  <button
                                    type="button"
                                    onClick={handleKnowledgeAddFile}
                                    data-testid="chat-attach-document-inline"
                                    className={v5ActionButtonClass}
                                    aria-label={t(
                                      "playground:actions.attachDocument",
                                      "Attach document"
                                    )}
                                    title={t(
                                      "playground:actions.attachDocument",
                                      "Attach document"
                                    )}
                                  >
                                    <FileText className="h-4 w-4" />
                                  </button>
                                </Tooltip>
                                <Tooltip
                                  title={t(
                                    "common:commandPalette.open",
                                    "Search commands"
                                  )}
                                >
                                  <button
                                    type="button"
                                    onClick={handleV5PaletteTrigger}
                                    className={`${v5ActionButtonClass} font-mono text-sm text-primary`}
                                    aria-label={t(
                                      "common:commandPalette.open",
                                      "Search commands"
                                    )}
                                  >
                                    /
                                  </button>
                                </Tooltip>
                                <Tooltip
                                  title={
                                    t("common:currentChatModelSettings") as string
                                  }
                                >
                                  <button
                                    type="button"
                                    onClick={handleOpenModelSettings}
                                    className={v5ActionButtonClass}
                                    aria-label={t(
                                      "playground:composer.openModelSettings",
                                      "Open current chat settings"
                                    )}
                                    title={t(
                                      "playground:composer.openModelSettings",
                                      "Open current chat settings"
                                    )}
                                  >
                                    <Gauge className="h-4 w-4" />
                                  </button>
                                </Tooltip>
                                {hasVoiceInputControls && (
                                  <>
                                    <Tooltip
                                      title={
                                        voiceChatAvailable
                                          ? voiceChatStatusLabel
                                          : voiceChatUnavailableMessage
                                      }
                                    >
                                      <button
                                        type="button"
                                        onClick={handleVoiceChatToggle}
                                        disabled={!voiceChatAvailable || isSending}
                                        className={`${v5ActionButtonClass} ${voiceChatToneClass}`}
                                        aria-label={voiceChatStatusLabel}
                                      >
                                        <Headphones className="h-4 w-4" />
                                      </button>
                                    </Tooltip>
                                    <Tooltip
                                      title={
                                        !speechAvailable
                                          ? t(
                                              "playground:actions.speechUnavailableBody",
                                              "Connect to a tldw server that exposes the audio transcriptions API to use dictation."
                                            )
                                          : speechUsesServer
                                            ? t(
                                                "playground:tooltip.speechToTextServer",
                                                "Dictation via your tldw server"
                                              )
                                            : t(
                                                "playground:tooltip.speechToTextBrowser",
                                                "Dictation via browser speech recognition"
                                              )
                                      }
                                    >
                                      <button
                                        type="button"
                                        onClick={handleDictationToggle}
                                        disabled={!speechAvailable || voiceChatEnabled}
                                        className={`${v5ActionButtonClass} ${
                                          speechAvailable &&
                                          ((speechUsesServer && isServerDictating) ||
                                            (!speechUsesServer && isListening))
                                            ? "border-primary text-primaryStrong"
                                            : ""
                                        }`}
                                        aria-label={
                                          !speechAvailable
                                            ? (t(
                                                "playground:actions.speechUnavailableTitle",
                                                "Dictation unavailable"
                                              ) as string)
                                            : speechUsesServer
                                              ? (isServerDictating
                                                  ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                  : (t("playground:actions.speechStart", "Start dictation") as string))
                                              : (isListening
                                                  ? (t("playground:actions.speechStop", "Stop dictation") as string)
                                                  : (t("playground:actions.speechStart", "Start dictation") as string))
                                        }
                                      >
                                        <MicIcon className="h-4 w-4" />
                                      </button>
                                    </Tooltip>
                                  </>
                                )}
                                <Tooltip
                                  title={t(
                                    "playground:characterRail.title",
                                    "Character controls"
                                  )}
                                >
                                  <button
                                    type="button"
                                    data-testid="chat-character-controls-trigger"
                                    onClick={() => setCharacterControlsOpen(true)}
                                    className={v5ActionButtonClass}
                                    aria-label={t(
                                      "playground:characterRail.title",
                                      "Character controls"
                                    )}
                                  >
                                    <UserCircle2 className="h-4 w-4" />
                                  </button>
                                </Tooltip>
                              </>
                            {primaryAction.showStop && (
                              <Tooltip title={t("tooltip.stopStreaming")}>
                                <button
                                  type="button"
                                  onClick={stopStreamingFromUi}
                                  data-testid="chat-stop-streaming"
                                  className={v5ActionButtonClass}
                                  aria-label={t(
                                    "playground:composer.stopStreaming",
                                    "Stop streaming response"
                                  )}
                                  title={t(
                                    "playground:composer.stopStreaming",
                                    "Stop streaming response"
                                  )}
                                >
                                  <StopCircleIcon className="h-4 w-4" />
                                </button>
                              </Tooltip>
                            )}
                          </>
                        )
                        const v5SendSlot = (
                          <SidepanelComposerControlArea
                            promptAssistAction={promptAssistAction}>
                          <Button
                            type={shouldQueuePrimaryAction ? "button" : "submit"}
                            onClick={
                              shouldQueuePrimaryAction
                                ? () => {
                                    void submitForm()
                                  }
                                : undefined
                            }
                            variant="primary"
                            size="sm"
                            shape="pill"
                            ariaLabel={primaryActionAriaLabel}
                            disabled={!isConnectionReady || Boolean(personaSubmitDisabledReason)}
                            title={primaryActionTitle}
                            data-testid="chat-send"
                            className="min-h-10 whitespace-nowrap px-3 text-[11px] font-semibold uppercase tracking-[0.08em]"
                          >
                            {primaryActionLabel}
                          </Button>
                          </SidepanelComposerControlArea>
                        )

                        const variantNode =
                          nextgenComposerVariant === "v5" ? (
                            <ChatComposer
                              variant="v5"
                              message={form.values.message}
                              onMessageChange={(value) =>
                                form.setFieldValue("message", value)
                              }
                              onSend={() => void submitForm()}
                              sending={isSending}
                              stopStreaming={stopStreamingFromUi}
                              density="compact"
                              onPaletteTrigger={handleV5PaletteTrigger}
                              textareaSlot={composerTextareaShellNode}
                              facets={v5ComposerFacets}
                              inlineSlot={v5InlineSlot}
                              sendSlot={v5SendSlot}
                              noticesSlot={sharedNoticesSlot}
                            />
                          ) : nextgenComposerVariant === "v3" ? (
                            <ChatComposer
                              variant="v3"
                              message={form.values.message}
                              onMessageChange={(value) =>
                                form.setFieldValue("message", value)
                              }
                              onSend={() => void submitForm()}
                              sending={isSending}
                              stopStreaming={stopStreamingFromUi}
                              briefSections={briefSections}
                              textareaSlot={composerTextareaShellNode}
                              bottomBarSlot={composerControlAreaNode}
                              noticesSlot={sharedNoticesSlot}
                            />
                          ) : (
                            <ChatComposer
                              variant="v1"
                              message={form.values.message}
                              onMessageChange={(value) =>
                                form.setFieldValue("message", value)
                              }
                              onSend={() => void submitForm()}
                              sending={isSending}
                              stopStreaming={stopStreamingFromUi}
                              density="compact"
                              textareaSlot={composerTextareaShellNode}
                              bottomBarSlot={composerControlAreaNode}
                              noticesSlot={sharedNoticesSlot}
                            />
                          )

                        return (
                          <div data-testid="nextgen-composer-wrapper" data-sidepanel-dock-essential className="w-full shrink-0">
                            {variantNode}
                          </div>
                        )
                      }

                      return (
                        <div data-sidepanel-dock-essential className="w-full shrink-0">
                          {composerTextareaShellNode}
                          {composerInlineMessagesNode}
                          {composerResponseStatusNode}
                          {composerControlAreaNode}
                        </div>
                      )
                    })()}
                  </div>
                </form>
              </div>
            </div>
          </div>
        </div>
      </div>
      {/* Mount heavy overlays only when open to avoid keystroke-time rerenders. */}
      {modelSettingsPresent && (
        <CurrentChatModelSettings
          open={openModelSettings}
          setOpen={setOpenModelSettings}
          afterClose={completeModelSettingsClose}
          isOCREnabled={useOCR}
        />
      )}
      {openActorSettings && (
        <ActorPopout open={openActorSettings} setOpen={setOpenActorSettings} />
      )}
      <Modal
        open={characterControlsOpen}
        onCancel={() => setCharacterControlsOpen(false)}
        footer={null}
        title={t("playground:characterRail.title", "Character controls")}
        centered
      >
        {characterControlsOpen && <CharacterControlsSheet
          onTrackedSelection={handleTrackedAssistantSelection}
          trackedSelectionLoading={Boolean(greetingHistorySelection && isConnectionReady && chatModelsLoading)}
          onRequestClose={() => setCharacterControlsOpen(false)}
        />}
      </Modal>
      {documentGeneratorOpen && (
        <DocumentGeneratorDrawer
          open={documentGeneratorOpen}
          onClose={() => {
            setDocumentGeneratorOpen(false)
            setDocumentGeneratorSeed({})
          }}
          conversationId={
            documentGeneratorSeed?.conversationId ?? serverChatId ?? null
          }
          defaultModel={selectedModel || null}
          seedMessage={documentGeneratorSeed?.message ?? null}
          seedMessageId={documentGeneratorSeed?.messageId ?? null}
        />
      )}
        {shouldRenderQuickIngest && (
          <QuickIngestModal
            open={ingestOpen}
            autoProcessQueued={autoProcessQueuedIngest}
            onClose={() => {
              hideQuickIngestSession()
              setIngestOpen(false)
              setAutoProcessQueuedIngest(false)
              requestAnimationFrame(() => quickIngestBtnRef.current?.focus())
            }}
          />
        )}
      </div>
    </React.Profiler>
  )
}
