import type { ChatMessageView } from "@/services/settings/ui-settings"
import { useExplicitStopFocus } from "@/hooks/useExplicitStopFocus"
import { EMPTY_CHAT_MODELS, useChatModelCatalog } from "@/hooks/useChatModelCatalog"
import { resolveCharacterMessageType } from "@/utils/character-greetings"
import { getAssistantSelectionMode, isProtectedTrackedPersonaUnavailable } from "@/types/assistant-selection"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { latestDescendantLeafId } from "@/utils/history-selection"
import React from "react"
import { VirtualChatTimeline, type ChatTimelineNavigation } from "./VirtualChatTimeline"
import { buildChatTimelineBlocks, resolveTimelineMessageType } from "./chat-timeline-blocks"
import { useCharacterChatSteeringScope } from "./hooks/useCharacterChatSteeringScope"
import { useQuery } from "@tanstack/react-query"
import { Link } from "react-router-dom"
import { useMessageOption } from "@/hooks/useMessageOption"
import { useDynamicUIActionBridge } from "@/hooks/chat/useDynamicUIActionBridge"
import { assistantSelectionToCharacter } from "@/types/assistant-selection"
import { GuidedRewriteDialog } from "./GuidedRewriteDialog"
import { captureRewrite, rewriteTargets, type RewriteTarget } from "@/services/guided-rewrite"
import { parseProviderQualifiedModelSelection, isAutoModelId } from "@/utils/resolve-api-provider"
import { useStoreChatModelSettings } from "@/store/model"
import { PlaygroundEmpty } from "./PlaygroundEmpty"
import { ServerChatLoadFailurePanel } from "./ServerChatLoadFailurePanel"
import {
  PlaygroundMessage,
  type MessageResearchActions
} from "@/components/Common/Playground/Message"
import { useStorage } from "@plasmohq/storage/hook"
import { useTranslation } from "react-i18next"
import { generateID, updateMessageMedia } from "@/db/dexie/helpers"
import { clearChatModelsCache } from "@/services/tldw-server";
import { useIsConnected } from "@/hooks/useConnectionState"
import { tldwClient, type ChatLinkedResearchRun } from "@/services/tldw/TldwApiClient"
import { fetchNativeForkCapabilities } from "@/services/native-fork-client"
import { NoProviderBanner } from "@/components/Common/NoProviderBanner"
import { applyVariantToMessage } from "@/utils/message-variants"
import {
  buildAvailableChatModelIds,
  buildCharacterChatReadiness,
  CHARACTER_CHAT_MODEL_SETTINGS_PATH,
  getCharacterChatReadinessCopy,
  mergeChatProviderStatusIntoModels
} from "@/utils/chat-model-availability"
import {
  getChatLinkedResearchActionPolicy,
  getChatLinkedResearchRefetchInterval,
  getChatReturnedResearchBannerState,
} from "./research-run-status"
import type { Character } from "@/types/character"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import {
  deriveAttachedResearchContext,
  isDeepResearchCompletionMetadata,
  type AttachedResearchContext,
  type ResearchFollowUpTarget
} from "./research-chat-context"
import {
  IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE,
  IMAGE_GENERATION_USER_MESSAGE_TYPE,
  isImageGenerationMessageType,
  normalizeImageGenerationVariantBundle,
  type ImageGenerationRequestSnapshot
} from "@/utils/image-generation-chat"
import { ExpressionPicker } from "@/components/Common/VisualIdentity/ExpressionPicker"
import { VisualIdentityStage } from "@/components/Common/VisualIdentity/VisualIdentityStage"
import {
  useVisualIdentityExpressionAvailability,
  useVisualIdentityResolver
} from "@/hooks/useVisualIdentityResolver"
import { normalizeVisualIdentityExpressionKey, VISUAL_IDENTITY_EXPRESSION_OPTIONS } from "@/utils/visual-identity-expressions"
import { savedReplyActionAvailability, savedReplyRegenerateUnavailableReason, savedReplyStatusOffersActions } from "@/hooks/chat/saved-reply-actions"
import { variantBranchCursor } from "@/utils/newest-leaf-path"
import { isReplyRequestPending } from "@/hooks/chat/pending-reply"
import { usePageAssist } from "@/context"
import { isSavedRoleplayConversation } from "@/hooks/chat/roleplay-resume-source"
import { useTldwAudioStatus } from "@/hooks/useTldwAudioStatus"
import { DEFAULT_TTS_PROVIDER } from "@/services/tts"
import {
  MacroRunDetailDrawer,
  PlaygroundMessageMacroAddon
} from "./PlaygroundMessageMacroAddon"
import { CompactionBoundaryRule } from "./CompactionBoundaryRule"
import type { ChatCompactionBoundary } from "@/types/chat-session-settings"

type TimelineBlock =
  | { kind: "single"; index: number }
  | {
      kind: "compare"
      userIndex: number
      assistantIndices: number[]
      clusterId: string
    }
  | { kind: "compaction-boundary"; boundary: ChatCompactionBoundary }

type TimelineMessageShape = {
  id?: string
  serverMessageId?: string | number | null
  messageType?: string
  message_type?: string
  clusterId?: string
}

const CharacterReactionSettings = React.lazy(() =>
  import("@/components/Common/PersonaBuddy/CharacterReactionSettings")
)

const LazyPlaygroundCompareCluster = React.lazy(() =>
  import("./PlaygroundCompareCluster").then((module) => ({
    default: module.PlaygroundCompareCluster
  }))
)
const LazyResearchRunStatusStack = React.lazy(() =>
  import("./ResearchRunStatusStack").then((module) => ({
    default: module.ResearchRunStatusStack
  }))
)


type PlaygroundChatProps = {
  messageView?: ChatMessageView
  scrollParentRef?: React.RefObject<HTMLDivElement>
  navigationRef?: React.MutableRefObject<ChatTimelineNavigation | null>
  onNavigateTranscript?: () => void
  showStarterDeck?: boolean
  searchQuery?: string
  matchedMessageIndices?: Set<number>
  activeSearchMessageIndex?: number | null
  onAttachResearchContext?: (context: AttachedResearchContext) => void
  onPrepareResearchFollowUp?: (target: ResearchFollowUpTarget) => void
  returnedResearchRunId?: string | null
  onDismissReturnedResearchRun?: () => void
  onDynamicUIAction?: (payload: unknown) => void
  compactionBoundary?: ChatCompactionBoundary | null
  onClearCompactionBoundary?: () => void
}

const isTranscriptTurn = (block: TimelineBlock) => block.kind !== "compaction-boundary"

const buildBlocks = (
  messages: TimelineMessageShape[],
  compactionBoundary?: ChatCompactionBoundary | null
): TimelineBlock[] => {
  const baseBlocks = buildChatTimelineBlocks(messages as any, "chat") as TimelineBlock[]
  const targetBoundaryId = compactionBoundary?.boundaryMessageId?.trim() || null
  if (!compactionBoundary || !targetBoundaryId) return baseBlocks
  const blocks: TimelineBlock[] = []
  let insertedBoundary = false
  for (const block of baseBlocks) {
    blocks.push(block)
    if (insertedBoundary) continue
    const indices =
      block.kind === "single"
        ? [block.index]
        : block.kind === "compare"
          ? [block.userIndex, ...block.assistantIndices]
          : []
    const matched = indices.some((i) => {
      const candidate = messages[i]
      if (!candidate) return false
      return (
        candidate.id === targetBoundaryId ||
        (candidate.serverMessageId != null &&
          String(candidate.serverMessageId) === targetBoundaryId)
      )
    })
    if (matched) {
      insertedBoundary = true
      blocks.push({ kind: "compaction-boundary", boundary: compactionBoundary })
    }
  }
  return blocks
}
const EMPTY_IMAGES: string[] = []

export const PlaygroundChat = ({
  messageView,
  scrollParentRef,
  navigationRef,
  onNavigateTranscript,
  showStarterDeck = true,
  searchQuery,
  matchedMessageIndices,
  activeSearchMessageIndex = null,
  onAttachResearchContext,
  onPrepareResearchFollowUp,
  returnedResearchRunId = null,
  onDismissReturnedResearchRun,
  onDynamicUIAction,
  compactionBoundary = null,
  onClearCompactionBoundary
}: PlaygroundChatProps) => {
  const historySelection = useHistorySelectionContext()
  const { t } = useTranslation(["playground", "common"])
  const notification = useAntdNotification()
  const [
    visualManualExpressionKey,
    setVisualManualExpressionKey
  ] = React.useState<string | null>(null)
  const [activeMacroDetailRunId, setActiveMacroDetailRunId] = React.useState<
    string | null
  >(null)
  const {
    messages,
    setMessages,
    streaming,
    isProcessing,
    regenerateLastMessage,
    isSearchingInternet,
    editMessage,
    deleteMessage,
    toggleMessagePinned,
    ttsEnabled,
    onSubmit,
    actionInfo,
    messageSteeringMode,
    setMessageSteeringMode,
    messageSteeringForceNarrate,
    setMessageSteeringForceNarrate,
    clearMessageSteering,
    createChatBranch,
    createCompareBranch,
    temporaryChat,
    serverChatId,
    serverChatCharacterId,
    serverChatAssistantId,
    serverChatAssistantKind,
    serverChatLoadState,
    serverChatLoadError,
    serverChatLoadRecovery,
    stopStreamingRequest,
    isEmbedding,
    compareMode,
    compareFeatureEnabled,
    compareSelectionByCluster,
    setCompareSelectionForCluster,
    compareActiveModelsByCluster,
    setCompareActiveModelsForCluster,
    setCompareSelectedModels,
    historyId,
    selectedModel,
    setSelectedModel,
    setCompareMode,
    sendPerModelReply,
    compareCanonicalByCluster,
    setCompareCanonicalForCluster,
    compareContinuationModeByCluster,
    setCompareContinuationModeForCluster,
    setCompareParentForHistory,
    compareSplitChats,
    setCompareSplitChat,
    compareMaxModels,
    selectedAssistant: resolvedAssistantSelection,
    effectiveAssistantState,
    webSearch,
    chatMode
  } = useMessageOption({
    visualIdentityManualExpressionOverride: visualManualExpressionKey,
    setVisualIdentityManualExpressionOverride: setVisualManualExpressionKey
  })
  const reactionActorId = serverChatAssistantKind === "character"
    ? serverChatAssistantId ?? serverChatCharacterId
    : serverChatAssistantKind == null ? serverChatCharacterId : null
  const regenerateDisabledReason = isProtectedTrackedPersonaUnavailable(
    Boolean(historySelection), effectiveAssistantState?.kind,
    effectiveAssistantState?.mode === "overlay" ? "overlay" : "tracked"
  ) ? t("option:assistant.trackedPersonaUnavailable", "Tracked persona chat is unavailable here. Use a persona prompt overlay in a regular chat, or choose a character for tracked chat.") : null
  // Regenerate reuses the original request, which can't search the web (call 14): say so while web search is on.
  const webSearchRegenerateBlocked = webSearch
    ? t("playground:answerNotes.regenerateBlocked", "Turn web search off to regenerate. Regenerating can't search the web.")
    : null
  // CM-01: a saved reply the server cannot regenerate or continue says so up front.
  const savedReplyActions = savedReplyActionAvailability({ historySelection, messages, temporaryChat })
  const savedStatusActions = savedReplyStatusOffersActions(historySelection, messages)
  // G19: the reply bubble a request is filling offers Stop before streaming starts.
  const { controller: requestController } = usePageAssist()
  const requestPending = isReplyRequestPending(requestController, messages)
  const stopStreamingFromUi = useExplicitStopFocus(stopStreamingRequest)
  const confirmSensitiveValues = React.useCallback(async () => {
    if (typeof window === "undefined" || typeof window.confirm !== "function") {
      return false
    }
    return window.confirm(
      t(
        "playground:dynamicUI.confirmSensitiveValues",
        "This OpenUI action includes fields that look like credentials or secrets. Submit it anyway?"
      ) as string
    )
  }, [t])
  const bridgedDynamicUIAction = useDynamicUIActionBridge({
    messages,
    onSubmit,
    confirmSensitiveValues
  })
  const resolvedDynamicUIAction = onDynamicUIAction ?? bridgedDynamicUIAction
  const [openReasoning] = useStorage("openReasoning", false)
  const [ttsProvider] = useStorage("ttsProvider", DEFAULT_TTS_PROVIDER)
  // One audio status for all rows: a row-level hook gave every row its own
  // polling audio-health observers.
  const { healthState: audioHealthState, voicesAvailable: audioVoicesAvailable } = useTldwAudioStatus({
    enabled: messages.length > 0,
    requireVoices: ttsProvider === "tldw"
  })
  const rowAudioStatus = React.useMemo(
    () => ({ healthState: audioHealthState, voicesAvailable: audioVoicesAvailable }),
    [audioHealthState, audioVoicesAvailable]
  )
  const selectedAssistant = effectiveAssistantState?.mode === "plain"
    ? null
    : resolvedAssistantSelection
  const selectedCharacter = React.useMemo(
    () => assistantSelectionToCharacter<Character>(selectedAssistant),
    [selectedAssistant]
  )
  const isConnected = useIsConnected()
  const { data: chatModels = EMPTY_CHAT_MODELS, isSuccess: chatModelsFetched, isError: chatModelsFailed, catalogGeneration, refetch: refetchChatModels } = useChatModelCatalog(isConnected)
  const {
    data: providersStatus,
    refetch: refetchProvidersStatus,
  } = useQuery({
    queryKey: ["playground:providersStatus", catalogGeneration],
    queryFn: async () => {
      await tldwClient.initialize().catch(() => null)
      return await tldwClient.getProvidersStatus()
    },
    enabled: isConnected,
    staleTime: 60_000,
    retry: false,
  })
  const noProvidersConfigured =
    providersStatus != null && providersStatus.any_configured === false
  const readinessChatModels = React.useMemo(
    () =>
      mergeChatProviderStatusIntoModels(
        (chatModels ?? []) as any[],
        providersStatus
      ) as any[],
    [chatModels, providersStatus]
  )
  const hasUsableChatModels =
    chatModelsFetched &&
    buildAvailableChatModelIds(readinessChatModels).size > 0
  const selectedCharacterName =
    selectedCharacter?.name ||
    (selectedCharacter as any)?.title ||
    (selectedCharacter as any)?.slug ||
    null
  const characterChatNoModelCopy = React.useMemo(() => {
    if (!selectedCharacter) return null
    const readiness = buildCharacterChatReadiness({
      isServerConnected: isConnected,
      selectedCharacter,
      selectedModel: null,
      availableModels: readinessChatModels
    })
    return getCharacterChatReadinessCopy(readiness, t, {
      characterName: selectedCharacterName
    })
  }, [
    isConnected,
    readinessChatModels,
    selectedCharacter,
    selectedCharacterName,
    t
  ])
  const compareModeActive = compareFeatureEnabled && compareMode
  const stableHistoryId =
    temporaryChat || historyId === "temp" ? null : historyId
  const researchActionScopeRef = React.useRef({ serverChatId, historyId, temporaryChat })
  researchActionScopeRef.current = { serverChatId, historyId, temporaryChat }
  const isResearchActionCurrent = React.useCallback(() => {
    const scope = researchActionScopeRef.current
    if (scope.serverChatId !== serverChatId || scope.historyId !== historyId || scope.temporaryChat !== temporaryChat) return false
    if (!historySelection) return true
    const current = historySelection.getCurrent()
    const owner = current.owner
    return Boolean(
      current.view && current.view === historySelection.view &&
      owner && owner === historySelection.owner && owner.kind !== "unavailable" &&
      current.view.conversation_id === (serverChatId ?? stableHistoryId) &&
      owner.conversation_id === current.view.conversation_id &&
      owner.validate_lease?.() !== false
    )
  }, [historySelection, serverChatId, historyId, stableHistoryId, temporaryChat])
  const researchActionsEnabled = isResearchActionCurrent()
  const linkedResearchRunsEnabled = Boolean(serverChatId) && !temporaryChat &&
    (!historySelection || (
      historySelection.view?.conversation_id === serverChatId &&
      historySelection.owner?.kind === "native" &&
      historySelection.owner.conversation_id === serverChatId &&
      historySelection.owner.validate_lease()
    ))
  const [conversationInstanceId, setConversationInstanceId] = React.useState(
    () => generateID()
  )
  const previousMessageCount = React.useRef(messages.length)
  // Consecutive linked-research failures, counted from the query state in
  // refetchInterval: reading dataUpdatedAt/errorUpdatedAt in render made every
  // poll re-render this component and all its rows, even with unchanged runs.
  const linkedResearchFailures = React.useRef({ errorUpdatedAt: 0, count: 0 })

  const linkedResearchRunsQuery = useQuery({
    queryKey: ["playground:chat-linked-research-runs", serverChatId, historySelection?.view?.owner_key ?? null],
    queryFn: async () => {
      if (!serverChatId) {
        return { runs: [] as ChatLinkedResearchRun[] }
      }
      await tldwClient.initialize().catch(() => null)
      return await tldwClient.listChatResearchRuns(serverChatId)
    },
    enabled: linkedResearchRunsEnabled,
    retry: false,
    refetchInterval: (query) => {
      const { data, status, errorUpdatedAt } = query.state
      const failures = linkedResearchFailures.current
      if (!linkedResearchRunsEnabled) {
        // Switched off: reset, and treat the error the query keeps as seen so
        // switching back on does not count it again.
        failures.errorUpdatedAt = errorUpdatedAt
        failures.count = 0
        return false
      }
      if (status === "success") {
        failures.count = 0
      } else if (status === "error" && errorUpdatedAt !== failures.errorUpdatedAt) {
        failures.errorUpdatedAt = errorUpdatedAt
        failures.count += 1
      }
      const runs = Array.isArray(data?.runs) ? data.runs : []
      return getChatLinkedResearchRefetchInterval(runs, failures.count)
    }
  })

  React.useEffect(() => {
    const hasStableId = Boolean(serverChatId || stableHistoryId)
    if (
      !hasStableId &&
      messages.length === 0 &&
      previousMessageCount.current > 0
    ) {
      setConversationInstanceId(generateID())
    }
    previousMessageCount.current = messages.length
  }, [messages.length, serverChatId, stableHistoryId])

  const blocks = React.useMemo(
    () => buildBlocks(messages, compactionBoundary),
    [compactionBoundary, messages]
  )
  const messageBlocks = React.useMemo(() => {
    const indices = new Map<number, number>()
    blocks.forEach((block, index) => {
      if (block.kind === "compaction-boundary") return
      for (const messageIndex of block.kind === "single" ? [block.index] : [block.userIndex, ...block.assistantIndices]) indices.set(messageIndex, index)
    })
    return indices
  }, [blocks])
  const blockKey = React.useCallback((index: number) => {
    const block = blocks[index]
    if (block.kind === "compaction-boundary") {
      return `compaction:${block.boundary.boundaryMessageId}`
    }
    return block.kind === "compare" ? "compare:" + block.clusterId : "message:" + (messages[block.index].id ?? messages[block.index].serverMessageId ?? block.index)
  }, [blocks, messages])
  const linkedResearchRuns = React.useMemo(() => {
    if (!linkedResearchRunsEnabled) {
      return []
    }
    return Array.isArray(linkedResearchRunsQuery.data?.runs)
      ? linkedResearchRunsQuery.data.runs
      : []
  }, [linkedResearchRunsEnabled, linkedResearchRunsQuery.data?.runs])
  const returnedResearchRun = React.useMemo(
    () =>
      returnedResearchRunId
        ? linkedResearchRuns.find((run) => run.run_id === returnedResearchRunId) ?? null
        : null,
    [linkedResearchRuns, returnedResearchRunId]
  )
  const returnedResearchActionPolicy = React.useMemo(
    () =>
      returnedResearchRun
        ? getChatLinkedResearchActionPolicy(returnedResearchRun)
        : null,
    [returnedResearchRun]
  )
  const returnedResearchBannerState = React.useMemo(
    () =>
      returnedResearchRun
        ? getChatReturnedResearchBannerState({
            run: returnedResearchRun,
            explicitReturn: true
          })
        : null,
    [returnedResearchRun]
  )
  const attachingResearchRunIdsRef = React.useRef<Set<string>>(new Set())
  const handleAttachResearchRun = React.useCallback(
    async (runId: string, query: string) => {
      if (!onAttachResearchContext || !isResearchActionCurrent()) {
        return
      }
      if (attachingResearchRunIdsRef.current.has(runId)) {
        return
      }
      const selectionCurrent = historySelection?.fence() ?? (() => true)
      const canAttach = () => selectionCurrent() && isResearchActionCurrent()
      attachingResearchRunIdsRef.current.add(runId)
      try {
        await tldwClient.initialize().catch(() => null)
        if (!canAttach()) return
        const bundle = await tldwClient.getResearchBundle(runId)
        if (!canAttach()) return
        onAttachResearchContext(
          deriveAttachedResearchContext(bundle, runId, query)
        )
      } catch (error) {
        if (!canAttach()) return
        const detail =
          error instanceof Error && error.message.trim()
            ? error.message
            : t(
                "playground:research.attachFailedDetail",
                "Could not load the research bundle. Try again."
              )
        notification.error({
          message: t(
            "playground:research.attachFailed",
            "Couldn't attach research context"
          ),
          description: detail
        })
      } finally {
        attachingResearchRunIdsRef.current.delete(runId)
      }
    },
    [historySelection, isResearchActionCurrent, notification, onAttachResearchContext, t]
  )
  const handleResearchFollowUp = React.useCallback(
    (target: ResearchFollowUpTarget) => {
      if (isResearchActionCurrent()) onPrepareResearchFollowUp?.(target)
    },
    [isResearchActionCurrent, onPrepareResearchFollowUp]
  )
  const getMessageResearchHandoffState = React.useCallback(
    (metadataExtra?: Record<string, unknown>) => {
      const completion = isDeepResearchCompletionMetadata(
        metadataExtra?.deep_research_completion
      )
        ? metadataExtra.deep_research_completion
        : null
      if (!completion) {
        return null
      }
      const currentRun = linkedResearchRuns.find(
        (run) => run.run_id === completion.run_id
      ) ?? null
      const actionPolicy =
        currentRun !== null
          ? getChatLinkedResearchActionPolicy(currentRun)
          : null
      return {
        completion,
        actionPolicy,
        reviewReason: actionPolicy?.needsReview ? actionPolicy.reasonLabel : null,
        reviewHref: actionPolicy?.needsReview ? actionPolicy.researchHref : null
      }
    },
    [linkedResearchRuns]
  )
  const buildMessageResearchActions = React.useCallback(
    (metadataExtra?: Record<string, unknown>): MessageResearchActions | undefined => {
      if (!researchActionsEnabled) return undefined
      const handoff = getMessageResearchHandoffState(metadataExtra)
      if (!handoff) {
        return undefined
      }
      const canUseInChat = handoff.actionPolicy?.canUseInChat !== false
      const canFollowUp =
        handoff.actionPolicy?.canFollowUp !== false &&
        Boolean(onPrepareResearchFollowUp)
      return {
        reasonLabel: handoff.reviewReason ?? undefined,
        primaryLink: handoff.reviewHref
          ? {
              href: handoff.reviewHref,
              label: "Review in Research"
            }
          : undefined,
        onUseInChat: canUseInChat
          ? () => {
              void handleAttachResearchRun(
                handoff.completion.run_id,
                handoff.completion.query
              )
            }
          : undefined,
        onFollowUp: canFollowUp
          ? () => {
              handleResearchFollowUp({
                run_id: handoff.completion.run_id,
                query: handoff.completion.query
              })
            }
          : undefined
      }
    },
    [researchActionsEnabled, getMessageResearchHandoffState, handleAttachResearchRun, handleResearchFollowUp, onPrepareResearchFollowUp]
  )
  // Reuse row actions only while metadata, live policy and callbacks are current.
  const researchActionsCacheRef = React.useRef(
    new Map<
      string,
      {
        metadataExtra: Record<string, unknown> | undefined
        builder: typeof buildMessageResearchActions
        actions: MessageResearchActions | undefined
      }
    >()
  )
  const getRowResearchActions = React.useCallback(
    (
      messageId: string | undefined,
      metadataExtra: Record<string, unknown> | undefined
    ) => {
      const cache = researchActionsCacheRef.current
      const key = messageId ?? ""
      const cached = cache.get(key)
      if (
        cached &&
        cached.metadataExtra === metadataExtra &&
        cached.builder === buildMessageResearchActions
      ) {
        return cached.actions
      }
      const actions = buildMessageResearchActions(metadataExtra)
      cache.set(key, {
        metadataExtra,
        builder: buildMessageResearchActions,
        actions
      })
      return actions
    },
    [buildMessageResearchActions]
  )
  const showSelectedServerChatLoadFailure =
    messages.length === 0 &&
    Boolean(serverChatId) &&
    serverChatLoadState === "failed"
  const showNoProvidersNotice =
    isConnected &&
    noProvidersConfigured &&
    chatModelsFetched &&
    !hasUsableChatModels
  const showNoModelsNotice =
    isConnected &&
    !noProvidersConfigured &&
    chatModelsFetched &&
    !hasUsableChatModels
  const showSetupRecoveryNotice = showNoProvidersNotice || showNoModelsNotice
  const showEmptyStarterRegion =
    messages.length === 0 &&
    serverChatLoadState !== "loading" &&
    (showStarterDeck || showSetupRecoveryNotice)
  const normalizedSearchQuery =
    typeof searchQuery === "string" ? searchQuery.trim() : ""
  const resolveSearchMatch = React.useCallback(
    (messageIndex: number): "active" | "match" | null => {
      if (!normalizedSearchQuery) return null
      if (!matchedMessageIndices?.has(messageIndex)) return null
      return activeSearchMessageIndex === messageIndex ? "active" : "match"
    },
    [activeSearchMessageIndex, matchedMessageIndices, normalizedSearchQuery]
  )
  const runContinue = React.useCallback(() => {
    void onSubmit({
      image: "",
      message: "",
      isContinue: true
    })
  }, [onSubmit])
  const runSteeredContinue = React.useCallback(
    (mode: "continue_as_user" | "impersonate_user") => {
      void onSubmit({
        image: "",
        message: "",
        isContinue: true,
        messageSteeringOverride: {
          mode,
          forceNarrate: messageSteeringForceNarrate
        },
        continueOutputTarget:
          mode === "impersonate_user" ? "composer_input" : "chat"
      })
    },
    [messageSteeringForceNarrate, onSubmit]
  )
  const handleRegenerateGeneratedImage = React.useCallback(
    async (payload: {
      messageId?: string
      request: ImageGenerationRequestSnapshot | null
    }) => {
      const request = payload.request
      if (!request?.prompt || !request?.backend) {
        notification.warning({
          message: t("warning", { defaultValue: "Warning" }),
          description: t(
            "playground:imageGeneration.regenUnavailable",
            "Original image prompt metadata is unavailable for regeneration."
          )
        })
        return
      }
      const regenerateFromMessage =
        payload.messageId && payload.messageId.length > 0
          ? messages.find((entry) => entry.id === payload.messageId)
          : undefined
      const nextMessages =
        regenerateFromMessage?.id && messages.length > 0
          ? messages.filter((entry) => entry.id !== regenerateFromMessage.id)
          : messages

      if (regenerateFromMessage?.id) {
        setMessages(nextMessages)
      }

      await onSubmit({
        message: request.prompt,
        image: "",
        docs: [],
        isRegenerate: Boolean(regenerateFromMessage),
        regenerateFromMessage,
        messages: nextMessages,
        imageBackendOverride: request.backend,
        userMessageType: IMAGE_GENERATION_USER_MESSAGE_TYPE,
        assistantMessageType: IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE,
        imageGenerationRequest: request,
        imageGenerationSource: "message-regen"
      })
    },
    [messages, notification, onSubmit, setMessages, t]
  )
  const normalizeImageVariantState = React.useCallback(
    (
      entry: any,
      variants: any[],
      activeVariantIndex: number,
      options?: {
        hasVisibleVariant?: boolean
        generationInfo?: unknown
      }
    ) => {
      const normalized = normalizeImageGenerationVariantBundle({
        messageId: entry.id,
        messageGenerationInfo:
          options?.generationInfo !== undefined
            ? options.generationInfo
            : entry.generationInfo,
        variants,
        activeVariantIndex,
        fallbackCreatedAt: Date.now(),
        hasVisibleVariant: options?.hasVisibleVariant ?? true
      })

      if (variants.length === 0) {
        return {
          ...entry,
          variants: [],
          activeVariantIndex: normalized.activeVariantIndex,
          generationInfo: normalized.generationInfo ?? entry.generationInfo
        }
      }

      const activeVariant = normalized.variants[normalized.activeVariantIndex]
      if (!activeVariant) {
        return {
          ...entry,
          variants: normalized.variants,
          activeVariantIndex: normalized.activeVariantIndex,
          generationInfo: normalized.generationInfo ?? entry.generationInfo
        }
      }

      return applyVariantToMessage(
        {
          ...entry,
          variants: normalized.variants,
          activeVariantIndex: normalized.activeVariantIndex,
          generationInfo: normalized.generationInfo ?? entry.generationInfo
        },
        activeVariant,
        normalized.activeVariantIndex
      )
    },
    []
  )
  const handleDeleteGeneratedImage = React.useCallback(
    (payload: { messageId?: string; imageIndex: number }) => {
      if (!payload.messageId) return
      let nextImages: string[] | null = null
      let nextGenerationInfo: unknown = undefined
      setMessages((prev) =>
        prev.map((entry) => {
          if (entry.id !== payload.messageId) return entry
          const variants = Array.isArray(entry.variants) ? entry.variants : []
          if (
            variants.length > 0 &&
            typeof entry.activeVariantIndex === "number"
          ) {
            const activeVariantIndex = Math.max(
              0,
              Math.min(entry.activeVariantIndex, variants.length - 1)
            )
            const currentVariant = variants[activeVariantIndex]
            const currentVariantImages = Array.isArray(currentVariant?.images)
              ? currentVariant.images
              : []
            const remainingVariantImages = currentVariantImages.filter(
              (_, idx) => idx !== payload.imageIndex
            )

            if (remainingVariantImages.length > 0) {
              const nextVariants = [...variants]
              nextVariants[activeVariantIndex] = {
                ...currentVariant,
                images: remainingVariantImages
              }
              const updatedEntry = normalizeImageVariantState(
                {
                  ...entry,
                  variants: nextVariants,
                  activeVariantIndex
                },
                nextVariants,
                activeVariantIndex
              )
              nextImages = Array.isArray(updatedEntry.images)
                ? updatedEntry.images
                : []
              nextGenerationInfo = updatedEntry.generationInfo
              return updatedEntry
            }

            const nextVariants = variants.filter(
              (_, idx) => idx !== activeVariantIndex
            )
            if (nextVariants.length > 0) {
              const nextActiveIndex = Math.max(
                0,
                Math.min(activeVariantIndex, nextVariants.length - 1)
              )
              const updatedEntry = normalizeImageVariantState(
                {
                  ...entry,
                  variants: nextVariants,
                  activeVariantIndex: nextActiveIndex
                },
                nextVariants,
                nextActiveIndex
              )
              nextImages = Array.isArray(updatedEntry.images)
                ? updatedEntry.images
                : []
              nextGenerationInfo = updatedEntry.generationInfo
              return updatedEntry
            }

            nextImages = []
            const updatedEntry = normalizeImageVariantState(
              {
                ...entry,
                images: [],
                variants: [],
                activeVariantIndex: 0
              },
              [],
              0,
              { hasVisibleVariant: false }
            )
            nextGenerationInfo = updatedEntry.generationInfo
            return updatedEntry
          }
          const current = Array.isArray(entry.images) ? entry.images : []
          const remainingImages = current.filter((_, idx) => idx !== payload.imageIndex)
          const updatedEntry = normalizeImageVariantState(
            {
              ...entry,
              images: remainingImages
            },
            [],
            0,
            { hasVisibleVariant: remainingImages.length > 0 }
          )
          nextImages = Array.isArray(updatedEntry.images)
            ? updatedEntry.images
            : remainingImages
          nextGenerationInfo = updatedEntry.generationInfo
          return updatedEntry
        })
      )
      if (nextImages !== null && stableHistoryId) {
        const updates: { images?: string[]; generationInfo?: any } = {
          images: nextImages
        }
        if (nextGenerationInfo !== undefined) {
          updates.generationInfo = nextGenerationInfo
        }
        void updateMessageMedia(payload.messageId, updates).catch(() => null)
      }
    },
    [normalizeImageVariantState, setMessages, stableHistoryId]
  )
  const handleSelectGeneratedImageVariant = React.useCallback(
    (payload: { messageId?: string; variantIndex: number }) => {
      if (!payload.messageId) return
      let nextImages: string[] | null = null
      let nextGenerationInfo: unknown = undefined
      setMessages((prev) =>
        prev.map((entry) => {
          if (entry.id !== payload.messageId) return entry
          const variants = Array.isArray(entry.variants) ? entry.variants : []
          if (variants.length === 0) return entry
          if (
            payload.variantIndex < 0 ||
            payload.variantIndex >= variants.length
          ) {
            return entry
          }
          const updatedEntry = normalizeImageVariantState(
            {
              ...entry,
              variants,
              activeVariantIndex: payload.variantIndex
            },
            variants,
            payload.variantIndex
          )
          nextImages = Array.isArray(updatedEntry.images)
            ? updatedEntry.images
            : []
          nextGenerationInfo = updatedEntry.generationInfo
          return updatedEntry
        })
      )
      if (nextImages !== null && stableHistoryId) {
        const updates: { images?: string[]; generationInfo?: any } = {
          images: nextImages
        }
        if (nextGenerationInfo !== undefined) {
          updates.generationInfo = nextGenerationInfo
        }
        void updateMessageMedia(payload.messageId, updates).catch(() => null)
      }
    },
    [normalizeImageVariantState, setMessages, stableHistoryId]
  )
  const handleKeepGeneratedImageVariant = React.useCallback(
    (payload: { messageId?: string; variantIndex: number }) => {
      if (!payload.messageId) return
      let nextImages: string[] | null = null
      let nextGenerationInfo: unknown = undefined
      setMessages((prev) =>
        prev.map((entry) => {
          if (entry.id !== payload.messageId) return entry
          const variants = Array.isArray(entry.variants) ? entry.variants : []
          if (variants.length === 0) return entry
          const targetIndex = Math.max(
            0,
            Math.min(payload.variantIndex, variants.length - 1)
          )
          const targetVariant = variants[targetIndex]
          const nextVariants = [
            ...variants.filter((_, idx) => idx !== targetIndex),
            targetVariant
          ]
          const nextActiveIndex = nextVariants.length - 1
          const updatedEntry = normalizeImageVariantState(
            {
              ...entry,
              variants: nextVariants,
              activeVariantIndex: nextActiveIndex
            },
            nextVariants,
            nextActiveIndex
          )
          nextImages = Array.isArray(updatedEntry.images)
            ? updatedEntry.images
            : []
          nextGenerationInfo = updatedEntry.generationInfo
          return updatedEntry
        })
      )
      if (nextImages !== null && stableHistoryId) {
        const updates: { images?: string[]; generationInfo?: any } = {
          images: nextImages
        }
        if (nextGenerationInfo !== undefined) {
          updates.generationInfo = nextGenerationInfo
        }
        void updateMessageMedia(payload.messageId, updates).catch(() => null)
      }
    },
    [normalizeImageVariantState, setMessages, stableHistoryId]
  )
  const handleDeleteGeneratedImageVariant = React.useCallback(
    (payload: { messageId?: string; variantIndex: number }) => {
      if (!payload.messageId) return
      let nextImages: string[] | null = null
      let nextGenerationInfo: unknown = undefined
      setMessages((prev) =>
        prev.map((entry) => {
          if (entry.id !== payload.messageId) return entry
          const variants = Array.isArray(entry.variants) ? entry.variants : []
          if (variants.length === 0) return entry
          if (
            payload.variantIndex < 0 ||
            payload.variantIndex >= variants.length
          ) {
            return entry
          }
          const nextVariants = variants.filter(
            (_, idx) => idx !== payload.variantIndex
          )
          if (nextVariants.length === 0) {
            nextImages = []
            const updatedEntry = normalizeImageVariantState(
              {
                ...entry,
                images: [],
                variants: [],
                activeVariantIndex: 0
              },
              [],
              0,
              { hasVisibleVariant: false }
            )
            nextGenerationInfo = updatedEntry.generationInfo
            return updatedEntry
          }
          const nextActiveIndex = Math.max(
            0,
            Math.min(payload.variantIndex, nextVariants.length - 1)
          )
          const updatedEntry = normalizeImageVariantState(
            {
              ...entry,
              variants: nextVariants,
              activeVariantIndex: nextActiveIndex
            },
            nextVariants,
            nextActiveIndex
          )
          nextImages = Array.isArray(updatedEntry.images)
            ? updatedEntry.images
            : []
          nextGenerationInfo = updatedEntry.generationInfo
          return updatedEntry
        })
      )
      if (nextImages !== null && stableHistoryId) {
        const updates: { images?: string[]; generationInfo?: any } = {
          images: nextImages
        }
        if (nextGenerationInfo !== undefined) {
          updates.generationInfo = nextGenerationInfo
        }
        void updateMessageMedia(payload.messageId, updates).catch(() => null)
      }
    },
    [normalizeImageVariantState, setMessages, stableHistoryId]
  )
  const handleDeleteAllGeneratedImageVariants = React.useCallback(
    (payload: { messageId?: string }) => {
      if (!payload.messageId) return
      let nextGenerationInfo: unknown = undefined
      setMessages((prev) =>
        prev.map((entry) =>
          entry.id === payload.messageId
            ? (() => {
                const updatedEntry = normalizeImageVariantState(
                  {
                    ...entry,
                    images: [],
                    variants: [],
                    activeVariantIndex: 0
                  },
                  [],
                  0,
                  { hasVisibleVariant: false }
                )
                nextGenerationInfo = updatedEntry.generationInfo
                return updatedEntry
              })()
            : entry
        )
      )
      if (stableHistoryId) {
        const updates: { images?: string[]; generationInfo?: any } = {
          images: []
        }
        if (nextGenerationInfo !== undefined) {
          updates.generationInfo = nextGenerationInfo
        }
        void updateMessageMedia(payload.messageId, updates).catch(() => null)
      }
    },
    [normalizeImageVariantState, setMessages, stableHistoryId]
  )
  const characterIdentityEnabled = React.useMemo(() => {
    if (!selectedCharacter?.id) return false
    if (compareModeActive) return false
    if (serverChatId) {
      if (serverChatCharacterId == null) return false
      return String(serverChatCharacterId) === String(selectedCharacter.id)
    }
    return true
  }, [
    compareModeActive,
    selectedCharacter?.id,
    serverChatCharacterId,
    serverChatId
  ])
  // A saved role-play chat refuses steered sends (sendSavedRoleplay), so steering
  // is offered, and kept armed, only where it can run (CM-01).
  const messageSteeringEnabled = characterIdentityEnabled && !isSavedRoleplayConversation(historySelection)
  useCharacterChatSteeringScope(messageSteeringEnabled)
  const latestAssistantMood = React.useMemo(() => {
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      const message = messages[index]
      if (message?.isBot && message.liveVisualState !== undefined) return message.liveVisualState
      if (message?.isBot && typeof message.moodLabel === "string") {
        const mood = message.moodLabel.trim()
        if (mood) return mood
      }
    }
    return null
  }, [messages])
  const visualStageActor = React.useMemo(() => {
    if (characterIdentityEnabled && selectedCharacter?.id != null) {
      return {
        kind: "character" as const,
        id: selectedCharacter.id,
        name: selectedCharacterName || "Character"
      }
    }
    if (selectedAssistant?.kind === "persona" && selectedAssistant.id != null) {
      return {
        kind: "persona" as const,
        id: selectedAssistant.id,
        name: selectedAssistant.name || "Persona"
      }
    }
    return null
  }, [
    characterIdentityEnabled,
    selectedAssistant,
    selectedCharacter?.id,
    selectedCharacterName
  ])
  React.useEffect(() => {
    setVisualManualExpressionKey(null)
  }, [visualStageActor?.kind, visualStageActor?.id])

  const stageExpressionKey =
    visualManualExpressionKey || latestAssistantMood || "neutral"
  const visualIdentityResolution = useVisualIdentityResolver({
    actorKind: visualStageActor?.kind ?? null,
    actorId: visualStageActor?.id ?? null,
    expressionKey: stageExpressionKey,
    manualOverrideExpressionKey: visualManualExpressionKey,
    moodExpressionKey: latestAssistantMood,
    enabled: Boolean(visualStageActor)
  })
  // The resolver can still hold the previous actor or expression while a
  // request is pending. Never lend that image to a newly admitted reply.
  const resolvedStage = visualIdentityResolution.resolution
  const currentPortrait =
    characterIdentityEnabled && resolvedStage?.actor_kind === "character" &&
    String(resolvedStage.actor_id) === String(selectedCharacter?.id) &&
    normalizeVisualIdentityExpressionKey(resolvedStage.requested_expression_key) ===
      normalizeVisualIdentityExpressionKey(stageExpressionKey)
      ? resolvedStage
      : null
  const visualExpressionKeys = React.useMemo(
    () => VISUAL_IDENTITY_EXPRESSION_OPTIONS.map((option) => option.key),
    []
  )
  const visualExpressionAvailability = useVisualIdentityExpressionAvailability({
    actorKind: visualStageActor?.kind ?? null,
    actorId: visualStageActor?.id ?? null,
    expressions: visualExpressionKeys,
    enabled: Boolean(
      visualStageActor && visualIdentityResolution.resolution?.pack_id != null
    )
  })
  const expressionPickerEntries = React.useMemo(() => {
    const activeExpression =
      visualIdentityResolution.resolution?.expression_key || stageExpressionKey
    return VISUAL_IDENTITY_EXPRESSION_OPTIONS.map((option) => ({
      ...option,
      hasAsset:
        option.key === activeExpression ||
        Boolean(visualExpressionAvailability.availability[option.key])
    }))
  }, [
    stageExpressionKey,
    visualExpressionAvailability.availability,
    visualIdentityResolution.resolution?.expression_key
  ])
  const shouldShowVisualIdentityControls = Boolean(
    visualStageActor && visualIdentityResolution.resolution?.asset_url &&
    (messages.length > 0 || historyId || serverChatId || getAssistantSelectionMode(selectedAssistant) !== "tracked")
  )
  const resolveMessageType = React.useCallback(
    (message: any, index: number) => resolveCharacterMessageType(message, index, Boolean(serverChatId && characterIdentityEnabled)),
    [serverChatId, characterIdentityEnabled]
  )
  // Previous user message per index, precomputed in one forward pass per
  // `messages` identity so row rendering is O(1) per row instead of an O(n)
  // backward scan per row (WP-05).
  const previousUserMessageByIndex = React.useMemo(() => {
    const map = new Map<number, (typeof messages)[number] | null>()
    let previous: (typeof messages)[number] | null = null
    for (let i = 0; i < messages.length; i++) {
      map.set(i, previous)
      const candidate = messages[i]
      if (
        candidate &&
        !candidate.isBot &&
        !isImageGenerationMessageType(resolveTimelineMessageType(candidate))
      ) {
        previous = candidate
      }
    }
    return map
  }, [messages])
  // O(1) lookup over the precomputed map; kept as a function for the
  // compare-cluster child API (per-block lookups in PlaygroundCompareCluster).
  const getPreviousUserMessage = React.useCallback(
    (index: number) => previousUserMessageByIndex.get(index) ?? null,
    [previousUserMessageByIndex]
  )
  const modelMetaById = React.useMemo(() => {
    const map = new Map<string, { label: string; provider: string }>()
    const models = (chatModels as any[]) || []
    models.forEach((model) => {
      if (!model?.model) {
        return
      }
      map.set(model.model, {
        label: model.nickname || model.model,
        provider: String(model.provider || "custom").toLowerCase()
      })
    })
    return map
  }, [chatModels])
  const getTokenCount = React.useCallback((generationInfo?: any) => {
    if (!generationInfo || typeof generationInfo !== "object") {
      return null
    }
    const toNumber = (value: unknown) =>
      typeof value === "number" && Number.isFinite(value) ? value : null
    const usage = (generationInfo as any)?.usage
    const prompt =
      toNumber(generationInfo.prompt_eval_count) ??
      toNumber(generationInfo.prompt_tokens) ??
      toNumber(generationInfo.input_tokens) ??
      toNumber(usage?.prompt_tokens) ??
      toNumber(usage?.input_tokens)
    const completion =
      toNumber(generationInfo.eval_count) ??
      toNumber(generationInfo.completion_tokens) ??
      toNumber(generationInfo.output_tokens) ??
      toNumber(usage?.completion_tokens) ??
      toNumber(usage?.output_tokens)
    const total =
      toNumber(generationInfo.total_tokens) ??
      toNumber(generationInfo.total_token_count) ??
      toNumber(usage?.total_tokens)
    const resolvedTotal =
      total ?? (prompt != null && completion != null ? prompt + completion : null)
    if (resolvedTotal == null) {
      return null
    }
    return Math.round(resolvedTotal)
  }, [])

  const handleVariantSwipe = React.useCallback(
    (messageId: string | undefined, direction: "prev" | "next") => {
      if (!messageId) return
      if (historySelection) {
        const message = messages.find(row => row.id === messageId)
        const variants = message?.variants || []
        const currentIndex = message?.activeVariantIndex ?? variants.length - 1
        const candidate = variants[currentIndex + (direction === "prev" ? -1 : 1)]
        // CM-N2 / H1.4: show the rest of that alternative's branch, not just the reply.
        if (candidate?.id) {
          const targetId =
            historySelection.capture?.status === "captured"
              ? latestDescendantLeafId(
                  historySelection.capture.snapshot.nodes,
                  candidate.id
                )
              : candidate.id
          void historySelection.choose(variantBranchCursor(historySelection, targetId))
        }
        return
      }
      setMessages((prev) =>
        prev.map((msg) => {
          if (msg.id !== messageId) return msg
          const variants = msg.variants ?? []
          if (variants.length < 2) return msg
          const currentIndex =
            typeof msg.activeVariantIndex === "number"
              ? msg.activeVariantIndex
              : variants.length - 1
          const nextIndex =
            direction === "prev" ? currentIndex - 1 : currentIndex + 1
          if (nextIndex < 0 || nextIndex >= variants.length) return msg
          return applyVariantToMessage(msg, variants[nextIndex], nextIndex)
        })
      )
    },
    [historySelection, messages, setMessages]
  )

  const handleRewindToHere = React.useCallback(
    (message: (typeof messages)[number]) => {
      if (!message?.id || message.isBot || streaming || isProcessing) return
      if (historySelection?.status === "ready") {
        void historySelection.choose({
          kind: "before_message",
          message_id: message.id
        })
      }
      if (typeof window !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("tldw:set-composer-message", {
            detail: {
              message: message.message || "",
              images: Array.isArray(message.images) ? message.images : [],
              documents: Array.isArray(message.documents)
                ? message.documents
                : [],
              focus: true
            }
          })
        )
      }
    },
    [historySelection, isProcessing, streaming]
  )

  const { data: nativeForkCapabilities } = useQuery({
    queryKey: ["native-fork-capabilities", serverChatId],
    queryFn: ({ signal }) => fetchNativeForkCapabilities(signal),
    enabled: Boolean(isConnected && serverChatId && !temporaryChat),
    staleTime: 60_000,
    retry: false
  })

  // ADR-050 H2: allow native server Fork when either H2 native_atomic_v1 capabilities
  // are advertised or the captured H1 snapshot certifies native_fork_context.supported.
  const canNativeServerFork =
    !temporaryChat &&
    (!serverChatId ||
      nativeForkCapabilities?.protocol === "native_atomic_v1" ||
      (historySelection?.capture?.status === "captured" &&
        historySelection.capture.snapshot.native_fork_context?.supported ===
          true))

  const createChatBranchWithCapabilities = React.useCallback(
    (
      messageId: string,
      comparison?: { model_id: string; cluster_id: string | null },
      onOpened?: (childId: string) => void
    ) => {
      if (nativeForkCapabilities) {
        return createChatBranch(
          messageId,
          comparison,
          onOpened,
          nativeForkCapabilities
        )
      }
      if (onOpened !== undefined) {
        return createChatBranch(messageId, comparison, onOpened)
      }
      if (comparison !== undefined) {
        return createChatBranch(messageId, comparison)
      }
      return createChatBranch(messageId)
    },
    [createChatBranch, nativeForkCapabilities]
  )

  // Stable row callbacks, ported from the side panel's TASK-13521 pattern
  // (Sidepanel/Chat/body.tsx). These actions are re-created every render, so
  // rows get wrappers that keep one identity and call the latest committed
  // render's action at call time with the same arguments, returning its
  // result. Otherwise
  // PlaygroundMessage's strict memo never holds and every re-render here
  // re-renders every row.
  const [rewrite, setRewrite] = React.useState<RewriteTarget | null>(null)
  const rewriteIds = React.useMemo(() =>
    !streaming && !isProcessing && !requestPending && !temporaryChat && !compareMode &&
      nativeForkCapabilities?.character_alternatives !== false &&
      historySelection?.owner?.kind === "native" && isSavedRoleplayConversation(historySelection)
      ? rewriteTargets(historySelection) : new Set<string>(),
    [historySelection, streaming, isProcessing, requestPending, temporaryChat, compareMode, nativeForkCapabilities]
  )
  React.useEffect(() => {
    if (rewrite && !rewrite.stillHere()) setRewrite(null)
  }, [historySelection, rewrite])

  const rowActions = {
    openRewrite(id: string) {
      if (!historySelection || !rewriteIds.has(id)) return
      const parsed = parseProviderQualifiedModelSelection(selectedModel)
      const model = parsed.modelId.replace(/^tldw:/, "").trim()
      const providers = new Set(
        chatModels
          .filter(entry => entry.model === model || entry.model === selectedModel)
          .map(entry => entry.provider)
          .filter((value): value is string => typeof value === "string" && Boolean(value.trim()))
      )
      const preferred = useStoreChatModelSettings.getState().apiProvider
      const provider = parsed.provider || (providers.size === 1
        ? [...providers][0]
        : preferred && (!providers.size || providers.has(preferred)) ? preferred : undefined)
      if (!model || isAutoModelId(model) || typeof provider !== "string" || !provider) {
        notification.warning({ message: t("playground:guidedRewrite.chooseSpecificModel", "Select a specific chat model and provider before rewriting.") })
        return
      }
      try {
        setRewrite(captureRewrite(historySelection, id, { model, provider }))
      } catch {
        notification.warning({ message: t("playground:guidedRewrite.replyChanged", "The selected reply changed. Open it again to start a rewrite.") })
      }
    },
    editMessage,
    deleteMessage,
    toggleMessagePinned,
    createChatBranch: createChatBranchWithCapabilities,
    handleRewindToHere,
    handleVariantSwipe,
    regenerateLastMessage,
    stopStreaming: stopStreamingFromUi,
    runContinue,
    runSteeredContinue,
    regenerateImage: handleRegenerateGeneratedImage,
    dynamicUIAction: resolvedDynamicUIAction,
    submit: onSubmit
  }
  const latestRowActions = React.useRef(rowActions)
  // Updated when a render commits, before any event can run, so a click never
  // reaches the actions of a render that did not commit.
  React.useLayoutEffect(() => {
    latestRowActions.current = rowActions
  })
  const rowCallbacks = React.useMemo(() => ({
    regenerate: (...args: Parameters<typeof regenerateLastMessage>) =>
      latestRowActions.current.regenerateLastMessage(...args),
    // The focus-handoff Stop, never the raw request abort (TASK-13570).
    stopStreaming: (...args: Parameters<typeof stopStreamingFromUi>) =>
      latestRowActions.current.stopStreaming(...args),
    continueReply: () => latestRowActions.current.runContinue(),
    steeredContinue: (...args: Parameters<typeof runSteeredContinue>) =>
      latestRowActions.current.runSteeredContinue(...args),
    regenerateImage: (payload: Parameters<typeof handleRegenerateGeneratedImage>[0]) => {
      void latestRowActions.current.regenerateImage(payload)
    },
    dynamicUIAction: (payload: unknown) => latestRowActions.current.dynamicUIAction(payload)
  }), [])
  // Per-row handlers, interned by row index and rebuilt only when what they
  // capture changes, so each acts on the row exactly as it was rendered.
  // Keyed by index, the cache never outgrows the longest chat shown.
  const rowHandlerCache = React.useRef(new Map<string, { deps: unknown[]; handler: unknown }>())
  const internRowHandler = <T,>(key: string, deps: unknown[], create: () => T): T => {
    const cached = rowHandlerCache.current.get(key)
    if (cached && cached.deps.every((dep, i) => Object.is(dep, deps[i]))) return cached.handler as T
    const handler = create()
    rowHandlerCache.current.set(key, { deps, handler })
    return handler
  }
  // Delete is callable and carries a `current` getter. PlaygroundMessage reads
  // `.current` when its confirmation opens, so the confirmed delete runs the
  // action that was live then, not one adopted later (TASK-13570); its
  // result reaches the row either way.
  const createRowDeleteSource = (index: number) => {
    const resolve = () => {
      const deleteNow = latestRowActions.current.deleteMessage
      return () => deleteNow(index)
    }
    return Object.defineProperty(() => resolve()(), "current", { get: resolve })
  }

  return (
    <>
      {rewrite && <GuidedRewriteDialog target={rewrite} onClose={() => setRewrite(null)} />}
      <div className="relative flex w-full flex-col items-center pt-1 pb-4 sm:pt-8">
        {showSelectedServerChatLoadFailure ? (
          <ServerChatLoadFailurePanel
            serverChatId={serverChatId as string}
            technicalDetail={serverChatLoadError}
            recovery={serverChatLoadRecovery}
          />
        ) : showEmptyStarterRegion && (
          <div className="mt-1 w-full sm:mt-4">
            {chatModelsFailed && (
              <div role="alert" className="mx-auto mb-2 max-w-xl rounded-xl border border-amber-500/30 bg-amber-500/5 px-3 py-2 text-center text-sm text-text sm:mb-4 sm:px-5 sm:py-4">
                <p>{t("playground:composer.modelsDiscoveryFailed", "Could not check chat models")}</p>
                <button type="button" className="underline" onClick={() => { void refetchChatModels() }}>
                  {t("playground:characterChatReadiness.model.retryAction", "Try again")}
                </button>
              </div>
            )}
            {showNoProvidersNotice && (
              <NoProviderBanner
                className="mb-4"
                onRefresh={() => {
                  clearChatModelsCache()
                  void refetchChatModels()
                  void refetchProvidersStatus()
                }}
              />
            )}
            {showNoModelsNotice && (
              <div className="mx-auto mb-4 max-w-xl rounded-xl border border-amber-500/30 bg-amber-500/5 px-5 py-4 text-center text-sm text-text">
                <p className="font-medium">
                  {characterChatNoModelCopy
                    ? characterChatNoModelCopy.title
                    : t("playground:noModelsAvailable", "No AI models available")}
                </p>
                <p className="mt-1 text-xs text-text-muted">
                  {characterChatNoModelCopy
                    ? characterChatNoModelCopy.description
                    : t("playground:addApiKeyInstructions", "Add an LLM provider API key in your server settings and restart, then")}{" "}
                  {characterChatNoModelCopy && (
                    <>
                      <Link
                        to={CHARACTER_CHAT_MODEL_SETTINGS_PATH}
                        className="underline hover:text-text"
                      >
                        {characterChatNoModelCopy.actionLabel}
                      </Link>{" "}
                      {t("common:or", "or")}{" "}
                    </>
                  )}
                  <button
                    type="button"
                    className="underline hover:text-text"
                    onClick={() => { clearChatModelsCache(); void refetchChatModels() }}
                  >
                    {t("playground:refreshModels", "refresh models")}
                  </button>.
                </p>
              </div>
            )}
            {showStarterDeck && !showSetupRecoveryNotice && !(selectedCharacter && getAssistantSelectionMode(selectedAssistant) === "tracked" && !historyId && !serverChatId) && <PlaygroundEmpty />}
          </div>
        )}
        {historySelection?.owner?.kind === "native" &&
          serverChatId && reactionActorId != null && !temporaryChat && !compareModeActive && (
            <React.Suspense fallback={null}>
              <CharacterReactionSettings
                conversationId={serverChatId}
                characterId={String(reactionActorId)}
              />
            </React.Suspense>
          )}
        {shouldShowVisualIdentityControls && visualStageActor ? (
          <div className="mb-4 w-full max-w-5xl px-4">
            <VisualIdentityStage
              actorName={visualStageActor.name}
              resolution={visualIdentityResolution.resolution}
              className="rounded-md"
            />
            <div className="mt-2 flex justify-center">
              <ExpressionPicker
                value={
                  visualIdentityResolution.resolution?.expression_key ||
                  stageExpressionKey
                }
                expressions={expressionPickerEntries}
                onChange={setVisualManualExpressionKey}
              />
            </div>
          </div>
        ) : null}
        {returnedResearchRun &&
        returnedResearchActionPolicy &&
        returnedResearchBannerState ? (
          <section
            className="mb-4 w-full max-w-5xl px-4"
            data-testid="returned-research-banner"
          >
            <div className="rounded-2xl border border-primary/20 bg-primary/5 px-4 py-3 shadow-sm">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <div className="text-xs font-semibold uppercase tracking-[0.2em] text-text-subtle">
                    {t("playground:research.returnedBanner.label", "Returned from Research")}
                  </div>
                  <div className="mt-1 truncate text-sm font-medium text-text">
                    {returnedResearchRun.query}
                  </div>
                  {returnedResearchBannerState.supportingText ? (
                    <div className="mt-1 text-xs text-text-subtle">
                      {returnedResearchBannerState.supportingText}
                    </div>
                  ) : null}
                  {!returnedResearchBannerState.supportingText &&
                  returnedResearchActionPolicy.reasonLabel ? (
                    <div className="mt-1 text-xs text-text-subtle">
                      {returnedResearchActionPolicy.reasonLabel}
                    </div>
                  ) : null}
                </div>
                <div className="flex shrink-0 items-center gap-3">
                  {returnedResearchBannerState.mode === "completed" &&
                  returnedResearchActionPolicy.canUseInChat ? (
                    <button
                      type="button"
                      className="text-sm font-medium text-text hover:text-primary"
                      onClick={() => {
                        void handleAttachResearchRun(
                          returnedResearchRun.run_id,
                          returnedResearchRun.query
                        )
                      }}
                    >
                      {t("playground:research.useInChat", "Use in Chat")}
                    </button>
                  ) : null}
                  {returnedResearchBannerState.mode === "review_cleared" ? (
                    <button
                      type="button"
                      className="text-sm font-medium text-text hover:text-primary"
                      onClick={() => {
                        void handleAttachResearchRun(
                          returnedResearchRun.run_id,
                          returnedResearchRun.query
                        )
                      }}
                    >
                      {t(
                        "playground:research.continueReviewed",
                        "Continue with reviewed research"
                      )}
                    </button>
                  ) : null}
                  {returnedResearchBannerState.mode === "completed" &&
                  returnedResearchActionPolicy.canFollowUp &&
                  onPrepareResearchFollowUp ? (
                    <button
                      type="button"
                      className="text-sm font-medium text-text hover:text-primary"
                      onClick={() =>
                        handleResearchFollowUp({
                          run_id: returnedResearchRun.run_id,
                          query: returnedResearchRun.query
                        })
                      }
                    >
                      {t("playground:research.followUp", "Follow up")}
                    </button>
                  ) : null}
                  <a
                    className="text-sm font-medium text-primary hover:underline"
                    href={returnedResearchActionPolicy.researchHref}
                  >
                    {returnedResearchBannerState.mode === "review_cleared"
                      ? t("playground:research.openInResearch", "Open in Research")
                      : returnedResearchActionPolicy.primaryActionLabel}
                  </a>
                  <button
                    type="button"
                    className="text-sm font-medium text-text-subtle hover:text-text"
                    onClick={() => onDismissReturnedResearchRun?.()}
                  >
                    {t("common:dismiss", "Dismiss")}
                  </button>
                </div>
              </div>
            </div>
          </section>
        ) : null}
        <React.Suspense fallback={null}>
          <LazyResearchRunStatusStack
            runs={linkedResearchRuns}
            onUseInChat={(run) => {
              void handleAttachResearchRun(run.run_id, run.query)
            }}
            onFollowUp={onPrepareResearchFollowUp ? handleResearchFollowUp : undefined}
          />
        </React.Suspense>
        <VirtualChatTimeline key={`${historySelection?.view?.owner_key ?? ""}:${historySelection?.view?.conversation_id ?? historyId ?? ""}`} blocks={blocks} getKey={blockKey} messageBlocks={messageBlocks} scrollParentRef={scrollParentRef} navigationRef={navigationRef} log={{
          label: t("playground:aria.chatTranscript", "Chat messages"),
          busy: streaming || requestPending,
          formatTurnLabel: (position, total) => t("playground:aria.chatTurnPosition", "Chat item {{current}} of {{total}}", {
            current: position,
            total
          }),
          isTurn: isTranscriptTurn,
          onNavigate: onNavigateTranscript
        }} renderBlock={(block, blockIndex) => {
          if (block.kind === "compaction-boundary") {
            return (
              <CompactionBoundaryRule
                archivedCount={block.boundary.archivedCount}
                summaryText={block.boundary.summaryText}
                auxiliaryModel={block.boundary.auxiliaryModel}
                createdAt={block.boundary.createdAt}
                onClear={onClearCompactionBoundary}
              />
            )
          }
          if (block.kind === "single") {
            const message = messages[block.index]
            const rowIndex = block.index
            const rowId = message.id
            const rewriteId = message.serverMessageId == null ? rowId : String(message.serverMessageId)
            const rowIsBot = message.isBot
            const emotePortrait =
              rowIsBot && rowIndex === messages.length - 1 && !message.visualAssetUrl &&
              (message.liveVisualState !== undefined ||
                (message.moodLabel && Array.isArray(message.metadataExtra?.emote_events)))
                ? currentPortrait
                : null
            const previousUserMessage = previousUserMessageByIndex.get(block.index) ?? null
            const resolvedMessageType = resolveMessageType(message, block.index)
            const isImageGenerationAssistantEvent =
              resolvedMessageType === IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE
            return (
              <>
              <PlaygroundMessage
                messageView={messageView}
                isBot={message.isBot}
                message={message.message}
                name={message.name}
                role={message.role}
                images={message.images || EMPTY_IMAGES}
                currentMessageIndex={block.index}
                totalMessages={messages.length}
                onRegenerate={rowCallbacks.regenerate}
                regenerateDisabledReason={regenerateDisabledReason ?? webSearchRegenerateBlocked ?? savedReplyRegenerateUnavailableReason(savedReplyActions.regenerate, t)}
                continueDisabledReason={regenerateDisabledReason}
                savedStatusActions={savedStatusActions}
                onRegenerateImage={rowCallbacks.regenerateImage}
                onDeleteImage={handleDeleteGeneratedImage}
                onSelectImageVariant={handleSelectGeneratedImageVariant}
                onKeepImageVariant={handleKeepGeneratedImageVariant}
                onDeleteImageVariant={handleDeleteGeneratedImageVariant}
                onDeleteAllImageVariants={handleDeleteAllGeneratedImageVariants}
                isProcessing={isProcessing}
                isSearchingInternet={isSearchingInternet}
                sources={message.sources}
                showAnswerNotes
                onRetryWithWebSearch={
                  // Retry with search (call 14): the last answer whose search failed asks its question again,
                  // image included, as a new message. Answers only from sources can't search, so no retry there.
                  rowIsBot &&
                  chatMode !== "rag" &&
                  block.index === messages.length - 1 &&
                  message.metadataExtra?.webSearchFailed === true &&
                  previousUserMessage?.message
                    ? internRowHandler(
                        `retry-web:${rowIndex}`,
                        [previousUserMessage.message, previousUserMessage.images?.[0] ?? ""],
                        () => () => {
                          void latestRowActions.current.submit({
                            message: previousUserMessage.message,
                            image: previousUserMessage.images?.[0] ?? "",
                            requestOverrides: { webSearch: true }
                          })
                        }
                      )
                    : undefined
                }
                onEditFormSubmit={internRowHandler(`edit:${rowIndex}`, [rowIsBot], () =>
                  (value: string, isSend: boolean, editIsCurrent?: () => boolean, editOriginIsCurrent?: () => boolean) =>
                    latestRowActions.current.editMessage(
                      rowIndex,
                      value,
                      !rowIsBot,
                      isSend,
                      editIsCurrent,
                      editOriginIsCurrent
                    )
                )}
                onDeleteMessage={internRowHandler(`delete:${rowIndex}`, [], () => createRowDeleteSource(rowIndex))}
                onTogglePinned={internRowHandler(`pin:${rowIndex}`, [], () => () => {
                  void latestRowActions.current.toggleMessagePinned(rowIndex)
                })}
                onGuidedRewrite={rewriteId && rowIsBot && rewriteIds.has(rewriteId)
                  ? internRowHandler(`guided-rewrite:${rowIndex}`, [rewriteId], () => () =>
                      latestRowActions.current.openRewrite(rewriteId))
                  : undefined}
                onNewBranch={
                  canNativeServerFork
                    ? internRowHandler(`branch:${rowIndex}`, [rowId], () => () => {
                        void latestRowActions.current.createChatBranch(rowId ?? "")
                      })
                    : undefined
                }
                onRewindToHere={
                  !message.isBot &&
                  Boolean(message.id) &&
                  !streaming &&
                  !isProcessing &&
                  historySelection?.status === "ready"
                    ? internRowHandler(`rewind:${rowIndex}`, [message], () => () => {
                        latestRowActions.current.handleRewindToHere(message)
                      })
                    : undefined
                }
                isTTSEnabled={ttsEnabled}
                audioStatus={rowAudioStatus}
                generationInfo={message?.generationInfo}
                toolCalls={message?.toolCalls}
                toolResults={message?.toolResults}
                isStreaming={streaming && block.index === messages.length - 1}
                isPending={requestPending && block.index === messages.length - 1}
                reasoningTimeTaken={message?.reasoning_time_taken}
                openReasoning={openReasoning}
                modelImage={message?.modelImage}
                modelName={message?.modelName}
                createdAt={message?.createdAt}
                temporaryChat={temporaryChat}
                onStopStreaming={rowCallbacks.stopStreaming}
                onContinue={savedReplyActions.continue ? undefined : rowCallbacks.continueReply}
                onRunSteeredContinue={messageSteeringEnabled ? rowCallbacks.steeredContinue : undefined}
                documents={message?.documents}
                actionInfo={actionInfo}
                serverChatId={serverChatId}
                savedChatFiles={message.savedChatFiles}
                serverMessageId={message.serverMessageId}
                messageId={message.id}
                pinned={Boolean(message.pinned)}
                metadataExtra={message.metadataExtra}
                dynamicUISurface="web-chat"
                onDynamicUIAction={rowCallbacks.dynamicUIAction}
                researchActions={getRowResearchActions(message.id, message.metadataExtra)}
                discoSkillComment={message.discoSkillComment}
                historyId={stableHistoryId ?? undefined}
                conversationInstanceId={conversationInstanceId}
                feedbackQuery={previousUserMessage?.message ?? null}
                isEmbedding={isEmbedding}
                characterIdentity={selectedCharacter}
                characterIdentityEnabled={characterIdentityEnabled}
                speakerCharacterId={message.speakerCharacterId ?? null}
                speakerCharacterName={message.speakerCharacterName}
                visualToolActive={message.liveVisualState !== undefined}
                moodLabel={message.liveVisualState === undefined ? message.moodLabel ?? null : message.liveVisualState}
                moodConfidence={message.moodConfidence ?? null}
                moodTopic={message.moodTopic ?? null}
                visualActorKind={message.visualActorKind ?? null}
                visualActorId={message.visualActorId ?? null}
                visualPackId={message.visualPackId ?? null}
                visualPackVersionId={message.visualPackVersionId ?? null}
                visualExpressionKey={message.visualExpressionKey ?? null}
                visualAssetId={message.visualAssetId ?? null}
                visualAssetUrl={message.visualAssetUrl ?? emotePortrait?.asset_url ?? null}
                visualPreviewUrl={message.visualPreviewUrl ?? emotePortrait?.preview_url ?? null}
                visualFallbackReason={message.visualFallbackReason ?? null}
                visualIsAnimated={message.visualIsAnimated ?? emotePortrait?.is_animated ?? null}
                searchQuery={normalizedSearchQuery || undefined}
                searchMatch={resolveSearchMatch(block.index)}
                message_type={resolvedMessageType}
                variants={message.variants}
                activeVariantIndex={message.activeVariantIndex}
                onSwipePrev={historySelection && (!historySelection.view || historySelection.status === "loading") ? undefined : internRowHandler(`swipe-prev:${rowIndex}`, [rowId], () => () => latestRowActions.current.handleVariantSwipe(rowId, "prev"))}
                onSwipeNext={historySelection && (!historySelection.view || historySelection.status === "loading") ? undefined : internRowHandler(`swipe-next:${rowIndex}`, [rowId], () => () => latestRowActions.current.handleVariantSwipe(rowId, "next"))}
                messageSteeringMode={messageSteeringMode}
                onMessageSteeringModeChange={messageSteeringEnabled ? setMessageSteeringMode : undefined}
                messageSteeringForceNarrate={messageSteeringForceNarrate}
                onMessageSteeringForceNarrateChange={messageSteeringEnabled ? setMessageSteeringForceNarrate : undefined}
                onClearMessageSteering={messageSteeringEnabled ? clearMessageSteering : undefined}
                hideEditAndRegenerate={isImageGenerationAssistantEvent}
                hideContinue={isImageGenerationAssistantEvent}
              />
              {message.metadataExtra ? (
                <PlaygroundMessageMacroAddon
                  metadataExtra={message.metadataExtra}
                  onOpenDetail={setActiveMacroDetailRunId}
                />
              ) : null}
              </>
            )
          }

          return (
            <React.Suspense
              key={`c-${block.clusterId}`}
              fallback={
                <div className="w-full max-w-5xl md:px-4 mb-4">
                  <div className="rounded-md border border-border bg-surface p-3 text-sm text-text-muted shadow-sm">
                    {t(
                      "playground:composer.compareLoading",
                      "Loading comparison…"
                    )}
                  </div>
                </div>
              }>
              <LazyPlaygroundCompareCluster
                messageView={messageView}
                block={block}
                blockIndex={blockIndex}
                messages={messages}
                openReasoning={openReasoning}
                isProcessing={isProcessing}
                isSearchingInternet={isSearchingInternet}
                ttsEnabled={ttsEnabled}
                streaming={streaming}
                temporaryChat={temporaryChat}
                serverChatId={serverChatId}
                actionInfo={actionInfo}
                isEmbedding={isEmbedding}
                selectedCharacter={selectedCharacter}
                characterIdentityEnabled={characterIdentityEnabled}
                messageSteeringEnabled={messageSteeringEnabled}
                normalizedSearchQuery={normalizedSearchQuery}
                historyId={historyId}
                stableHistoryId={stableHistoryId}
                conversationInstanceId={conversationInstanceId}
                messageSteeringMode={messageSteeringMode}
                messageSteeringForceNarrate={messageSteeringForceNarrate}
                compareFeatureEnabled={compareFeatureEnabled}
                compareModeActive={compareModeActive}
                compareSelectionByCluster={compareSelectionByCluster}
                compareActiveModelsByCluster={compareActiveModelsByCluster}
                compareCanonicalByCluster={compareCanonicalByCluster}
                compareContinuationModeByCluster={compareContinuationModeByCluster}
                compareSplitChats={compareSplitChats}
                compareMaxModels={compareMaxModels}
                dynamicUISurface="web-chat"
                onDynamicUIAction={resolvedDynamicUIAction}
                modelMetaById={modelMetaById}
                getTokenCount={getTokenCount}
                getPreviousUserMessage={getPreviousUserMessage}
                resolveSearchMatch={resolveSearchMatch}
                resolveMessageType={resolveMessageType}
                regenerateLastMessage={regenerateLastMessage}
                handleRegenerateGeneratedImage={handleRegenerateGeneratedImage}
                handleDeleteGeneratedImage={handleDeleteGeneratedImage}
                handleSelectGeneratedImageVariant={handleSelectGeneratedImageVariant}
                handleKeepGeneratedImageVariant={handleKeepGeneratedImageVariant}
                handleDeleteGeneratedImageVariant={handleDeleteGeneratedImageVariant}
                handleDeleteAllGeneratedImageVariants={handleDeleteAllGeneratedImageVariants}
                editMessage={editMessage}
                deleteMessage={deleteMessage}
                toggleMessagePinned={toggleMessagePinned}
                createChatBranch={createChatBranchWithCapabilities}
                canNativeServerFork={canNativeServerFork}
                stopStreamingRequest={stopStreamingFromUi}
                runContinue={savedReplyActions.continue ? undefined : runContinue}
                runSteeredContinue={runSteeredContinue}
                buildMessageResearchActions={buildMessageResearchActions}
                handleVariantSwipe={handleVariantSwipe}
                setMessageSteeringMode={setMessageSteeringMode}
                setMessageSteeringForceNarrate={setMessageSteeringForceNarrate}
                clearMessageSteering={clearMessageSteering}
                setCompareSelectionForCluster={setCompareSelectionForCluster}
                setCompareActiveModelsForCluster={setCompareActiveModelsForCluster}
                setCompareSelectedModels={setCompareSelectedModels}
                setSelectedModel={setSelectedModel}
                setCompareMode={setCompareMode}
                sendPerModelReply={sendPerModelReply}
                setCompareCanonicalForCluster={setCompareCanonicalForCluster}
                setCompareContinuationModeForCluster={
                  setCompareContinuationModeForCluster
                }
                setCompareParentForHistory={setCompareParentForHistory}
                setCompareSplitChat={setCompareSplitChat}
                createCompareBranch={createCompareBranch}
              />
            </React.Suspense>
          )
        }} />
      </div>
      <MacroRunDetailDrawer
        runId={activeMacroDetailRunId}
        open={Boolean(activeMacroDetailRunId)}
        onClose={() => setActiveMacroDetailRunId(null)}
      />
    </>
  )
}
