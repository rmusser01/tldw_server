import { borderRadius } from "@/styles/tokens/borders"
import { SavedChatFiles } from "./SavedChatFiles"
import type { ChatMessageView } from "@/services/settings/ui-settings"
import { getMessageDeleteFeedback } from "@/utils/message-delete-feedback"
import { replaceUserDisplayNamePlaceholders } from "@/utils/chat-display-name"
import { describeChatReplySaveError, formatChatInterruptionReason } from "@/utils/server-error-message"
import { ChatAttachmentImage } from "./ChatAttachmentImage"
import { canSaveAnswerAsNote, saveAnswerAsNote } from "./chat-answer-note"
import { savedAnswerNoteToast } from "./saved-answer-note-toast"
import React, { useEffect, useState, useRef } from "react"
import { App, Tag, Tooltip, Collapse, Avatar, Modal } from "antd"
import { LoadingStatus } from "./ActionInfo"
import {
  AlertTriangle,
  CheckCircle2,
  RotateCcw,
  Smile,
  StopCircle as StopCircleIcon,
  Trash2
} from "lucide-react"
import { EditMessageForm } from "./EditMessageForm"
import { useTranslation } from "react-i18next"
import { useTTS, type TtsClipMeta } from "@/hooks/useTTS"
import { useChatMoodBadgePreference } from "@/hooks/useChatMoodBadgePreference"
import { tagColors } from "@/utils/color"
import { removeModelSuffix } from "@/db/dexie/models"
import { formatChatMessageAuthorName } from "@/utils/chat-model-label"
import { isAutoModelId } from "@/utils/resolve-api-provider"
import {
  parseReasoning, isReasoningStarted, isReasoningOnlyResponse, MISSING_FINAL_ANSWER_MESSAGE
} from "@/libs/reasoning"
import {
  decodeChatErrorPayload,
  type ChatErrorPayload
} from "@/utils/chat-error-message"
import { formatChatErrorActionText } from "@/utils/chat-error-copy"
import { useStorage } from "@plasmohq/storage/hook"
import { PlaygroundUserMessageBubble } from "./PlaygroundUserMessage"
import { MARKDOWN_BASE_CLASSES, resolveAssistantDisplayName, USER_TURN_TINT_STYLE } from "./turn-presentation"
import { DocumentProcessingTurn } from "./DocumentProcessingTurn"
import { ChatProviderEndpoint } from "./ChatProviderEndpoint"
import { copyToClipboard } from "@/utils/clipboard"
import { useCopyFeedback } from "@/components/Common/useCopyFeedback"
import { ChatDocuments } from "@/models/ChatTypes"
import { buildChatTextClass } from "@/utils/chat-style"
import { highlightText } from "@/utils/text-highlight"
import { FeedbackModal } from "@/components/Sidepanel/Chat/FeedbackModal"
import { SourceFeedback } from "@/components/Sidepanel/Chat/SourceFeedback"
import { ToolCallBlock } from "@/components/Sidepanel/Chat/ToolCallBlock"
import type { ToolCall, ToolCallResult } from "@/types/tool-calls"
import { MessageActionsBar } from "./MessageActionsBar"
import { ReasoningBlock } from "./ReasoningBlock"
import { useFeedback } from "@/hooks/useFeedback"
import { useImplicitFeedback } from "@/hooks/useImplicitFeedback"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import { useTldwAudioStatus } from "@/hooks/useTldwAudioStatus"
import { useAnnouncingMessage } from "@/hooks/useAntdMessage"
import { getSourceFeedbackKey } from "@/utils/feedback"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { ChatScope } from "@/types/chat-scope"
import { useUiModeStore } from "@/store/ui-mode"
import { useChatDeveloperTools } from "@/hooks/useChatDeveloperTools"
import { useStoreMessageOption } from "@/store/option"
import type { MessageVariant } from "@/store/option"
import type { MessageMetadataExtra } from "@/store/option/types"
import { useStoreChatModelSettings } from "@/store/model"
import { EDIT_MESSAGE_EVENT } from "@/utils/timeline-actions"
import type { Character } from "@/types/character"
import { useDiscoSkills } from "@/hooks/useDiscoSkills"
import { DiscoSkillAnnotation } from "./DiscoSkillAnnotation"
import type { DiscoSkillComment } from "@/types/disco-skills"
import {
  attemptSkillTrigger,
  buildSkillPrompt,
  createSkillComment
} from "@/utils/disco-skill-check"
import {
  detectCharacterMood,
  resolveCharacterBaseAvatarUrl,
  resolveCharacterMoodImageUrl
} from "@/utils/character-mood"
import { normalizeCharacterEmoteState } from "@/utils/character-emotes"
import { useStoreMessage } from "@/store"
import { updateMessageDiscoSkillComment } from "@/db/dexie/helpers"
import type { MessageSteeringMode } from "@/types/message-steering"
import {
  resolveAvatarColumnAlignment,
  resolveMessageRenderSide
} from "./message-layout"
import { DynamicMessageRenderer } from "@/components/Common/DynamicUI/DynamicMessageRenderer"
import { DynamicUISourceFallback } from "@/components/Common/DynamicUI/DynamicUISourceFallback"
import { normalizeDynamicUIEnvelope } from "@/utils/dynamic-ui"
import { formatCost } from "@/utils/model-pricing"
import { isOutputLimitedReply } from "@/utils/output-limit-reply"
import { incompleteReplyRecoveryActions } from "./incomplete-reply-actions"
import {
  resolveMessageCostUsd,
  resolveMessageUsage,
  resolveSavedGenerationMetadata
} from "./message-usage"
import { resolvePlaygroundMessageShortcutAction } from "./playground-message-shortcuts"
import {
  buildQuickMessageActionPrompt,
  type QuickMessageAction
} from "./quick-message-actions"
import { resolveFallbackAudit } from "./routing-fallback-audit"
import {
  IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE,
  isImageGenerationMessageType,
  resolveImageGenerationMetadata,
  type ImageGenerationRequestSnapshot
} from "@/utils/image-generation-chat"
import { hasVisibleAssistantResponse } from "./message-visibility"
import { isDeepResearchCompletionMetadata } from "@/components/Option/Playground/research-chat-context"
import {
  DEFAULT_TTS_PROVIDER
} from "@/services/tts"
import type { DynamicUISurface } from "@/types/dynamic-ui"
import { useChatReplyAnnouncer, useChatReplyCompletion } from "./ChatReplyAnnouncer"
import { DEFAULT_CHAT_SETTINGS } from "@/types/chat-settings"
import { AnswerNotes } from "./AnswerNotes"
import { VisualIdentityImage } from "@/components/Common/VisualIdentity/VisualIdentityImage"
import {
  CHAT_CHARACTER_IMAGE_OPACITY_ALPHA,
  CHAT_MESSAGE_OPACITY_ALPHA
} from "@/services/settings/chat-opacity-css-vars"

const variantActionClass =
  "min-h-7 max-w-full rounded-lg border [@media(pointer:coarse)]:min-h-11 text-control"

const warningActionClass =
  "min-h-11 rounded-lg border border-warn/40 bg-surface px-2 py-1 text-control font-medium text-warn transition hover:bg-warn/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus xl:min-h-8"

const Markdown = React.lazy(() => import("../../Common/Markdown"))
const MarkdownHeadingScope = React.lazy(() =>
  import("../../Common/Markdown").then(module => ({
    default: module.MarkdownHeadingScope
  }))
)

export type MessageRecoveryAction = {
  id: string
  label: string
  onClick: () => void
  disabled?: boolean
  disabledReason?: string | null
}

const RecoveryActionButton = ({ action, className }: {
  action: MessageRecoveryAction
  className: string
}) => {
  const reasonId = React.useId()
  return (
    <span className="inline-flex max-w-full flex-col items-start gap-1">
      <button
        type="button"
        onClick={action.onClick}
        disabled={action.disabled || Boolean(action.disabledReason)}
        title={action.disabledReason || undefined}
        aria-describedby={action.disabledReason ? reasonId : undefined}
        className={`${className} disabled:cursor-not-allowed disabled:opacity-60`}
      >
        {action.label}
      </button>
      {action.disabledReason && (
        <span id={reasonId} className="text-xs text-text-muted">{action.disabledReason}</span>
      )}
    </span>
  )
}

const savedPartialStatusCopy = {
  interrupted: [
    "interruptedLabel",
    "Interrupted",
    "savedInterruptedSummary",
    "This reply ended early. The saved content is kept."
  ],
  stopped: [
    "stoppedLabel",
    "Stopped",
    "savedStoppedSummary",
    "This reply was stopped. The saved content is kept."
  ],
  length: [
    "lengthLabel",
    "Output limit reached",
    "lengthSummary",
    "This reply reached the model's output limit. The saved content is kept."
  ],
  lengthLive: [
    "lengthLabel",
    "Output limit reached",
    "lengthLiveSummary",
    "The model reached its output limit, so this reply may be cut off."
  ],
  error: [
    "generationFailedLabel",
    "Generation failed",
    "generationFailedSummary",
    "The saved record reports a generation failure. Any saved content is kept."
  ]
} as const

const ErrorBubble: React.FC<{
  payload: ChatErrorPayload
  toggleLabels: { show: string; hide: string }
  recoveryActions?: MessageRecoveryAction[]
}> = ({ payload, toggleLabels, recoveryActions = [] }) => {
  const [showDetails, setShowDetails] = React.useState(false)

  return (
    <div
      role="alert"
      aria-live="assertive"
      data-chat-error-bubble=""
      className="rounded-md border border-danger/30 bg-danger/10 p-3 text-sm text-text">
      <p className="font-semibold">{payload.summary}</p>
      {payload.hint && (
        <p className="mt-1 text-xs text-text">
          {payload.hint}
        </p>
      )}
      {payload.provider && <ChatProviderEndpoint provider={payload.provider} />}
      {payload.detail && (
        <button
          type="button"
          onClick={() => setShowDetails((prev) => !prev)}
          title={showDetails ? toggleLabels.hide : toggleLabels.show}
          className="mt-2 min-h-11 rounded-lg text-control font-medium text-text underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus xl:min-h-8">
          {showDetails ? toggleLabels.hide : toggleLabels.show}
        </button>
      )}
      {showDetails && payload.detail && (
        <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap rounded bg-danger/10 p-2 text-xs text-text">
          {payload.detail}
        </pre>
      )}
      {recoveryActions.length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          {recoveryActions.map((action) => (
            <RecoveryActionButton
              key={action.id}
              action={action}
              className="min-h-11 rounded-lg border border-danger/40 bg-surface px-2 py-1 text-control font-medium text-text transition hover:bg-danger/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus xl:min-h-8"
            />
          ))}
        </div>
      )}
    </div>
  )
}

const EmptyAssistantResponseNotice: React.FC<{
  summary: string
  detail: string
  recoveryActions: MessageRecoveryAction[]
}> = ({ summary, detail, recoveryActions }) => (
  <div
    role="status"
    aria-live="polite"
    aria-label={summary}
    className="rounded-md border border-warn/30 bg-warn/10 p-3 text-sm text-warn">
    <p className="font-semibold">{summary}</p>
    <p className="mt-1 text-xs text-warn">{detail}</p>
    {recoveryActions.length > 0 && (
      <div className="mt-2 flex flex-wrap items-center gap-1.5">
        {recoveryActions.map((action) => (
          <RecoveryActionButton
            key={action.id}
            action={action}
            className={warningActionClass}
          />
        ))}
      </div>
    )}
  </div>
)

type Props = {
  messageView?: ChatMessageView
  message: string
  message_type?: string
  hideCopy?: boolean
  botAvatar?: JSX.Element
  userAvatar?: JSX.Element
  isBot: boolean
  name: string
  role?: "user" | "assistant" | "system"
  images?: string[]
  currentMessageIndex: number
  totalMessages: number
  onRegenerate: () => void
  // Omit to retain the main Chat recovery behavior; [] suppresses recovery.
  recoveryActions?: MessageRecoveryAction[]
  regenerateDisabledReason?: string | null
  /**
   * Why Continue can't run on this reply (CM-01). A surface whose one reason
   * covers every generation (for example an unavailable persona) can omit it;
   * Continue then uses `regenerateDisabledReason`.
   */
  continueDisabledReason?: string | null
  /**
   * This reply's Continue and Retry run on the server's saved reply (D7), so its
   * recorded output-limit or interrupted status may offer them (CM-03).
   */
  savedStatusActions?: boolean
  onEditFormSubmit: (
    value: string,
    isSend: boolean,
    isCurrent?: () => boolean,
    isOriginCurrent?: () => boolean
  ) => unknown
  isProcessing: boolean
  webSearch?: Record<string, unknown>
  isSearchingInternet?: boolean
  sources?: any[]
  hideEditAndRegenerate?: boolean
  hideContinue?: boolean
  hideSourceActions?: boolean
  onSourceClick?: (source: any) => void
  isTTSEnabled?: boolean
  /**
   * Audio status from the parent's one useTldwAudioStatus call. Without it the
   * row runs its own, which polls the audio health endpoints once per row.
   */
  audioStatus?: Pick<ReturnType<typeof useTldwAudioStatus>, "healthState" | "voicesAvailable">
  generationInfo?: any
  isStreaming: boolean
  /**
   * A request for this reply is in flight but not streaming yet (for example
   * while the server admits the message). The reply bubble offers Stop then too.
   */
  isPending?: boolean
  reasoningTimeTaken?: number
  openReasoning?: boolean
  modelImage?: string
  modelName?: string
  onContinue?: () => void
  onRunSteeredContinue?: (
    mode: Exclude<MessageSteeringMode, "none">
  ) => void
  documents?: ChatDocuments
  actionInfo?: string | null
  onNewBranch?: () => void
  onRewindToHere?: () => void
  temporaryChat?: boolean
  onStopStreaming?: () => void
  savedChatFiles?: import("@/services/saved-chat-files").SavedChatFileSet
  serverChatId?: string | null
  serverMessageId?: string | null
  messageId?: string
  feedbackQuery?: string | null
  searchQuery?: string
  searchMatch?: "active" | "match" | null
  isEmbedding?: boolean
  createdAt?: number | string
  variants?: MessageVariant[]
  activeVariantIndex?: number
  onSwipePrev?: () => void
  onSwipeNext?: () => void
  // Compare/multi-model metadata (optional)
  compareSelectable?: boolean
  compareSelected?: boolean
  onToggleCompareSelect?: () => void
  compareError?: boolean
  compareErrorModelLabel?: string
  onCompareRetry?: () => void
  compareChosen?: boolean
  // Tool/function calls (optional)
  toolCalls?: ToolCall[]
  toolResults?: ToolCallResult[]
  discoSkillComment?: DiscoSkillComment | null
  historyId?: string
  conversationInstanceId: string
  onDeleteMessage?:
    | (() => void | boolean | Promise<void | boolean>)
    | { readonly current: () => void | boolean | Promise<void | boolean> }
  suppressDeleteSuccessToast?: boolean
  onSaveToWorkspaceNotes?: (payload: {
    message: string
    isBot: boolean
    name: string
    messageId?: string
    createdAt?: number | string
  }) => void
  onTogglePinned?: () => void
  pinned?: boolean
  characterIdentity?: Character | null
  characterIdentityEnabled?: boolean
  speakerCharacterId?: number | null
  speakerCharacterName?: string
  visualToolActive?: boolean
  moodLabel?: string | null
  moodConfidence?: number | null
  moodTopic?: string | null
  visualActorKind?: "character" | "persona" | null
  visualActorId?: number | string | null
  visualPackId?: number | null
  visualPackVersionId?: number | null
  visualExpressionKey?: string | null
  visualAssetId?: number | null
  visualAssetUrl?: string | null
  visualFallbackReason?: string | null
  visualIsAnimated?: boolean | null
  visualPreviewUrl?: string | null
  messageSteeringMode?: MessageSteeringMode
  onMessageSteeringModeChange?: (mode: MessageSteeringMode) => void
  messageSteeringForceNarrate?: boolean
  onMessageSteeringForceNarrateChange?: (enabled: boolean) => void
  onClearMessageSteering?: () => void
  metadataExtra?: MessageMetadataExtra
  /** /chat shows what happened to the answer's web search and interactive request; the side panel doesn't. */
  showAnswerNotes?: boolean
  /** Offered on the last answer whose web search failed: asks its question again with web search on. */
  onRetryWithWebSearch?: () => void
  dynamicUISurface?: DynamicUISurface
  headingOffset?: number
  onDynamicUIAction?: (payload: unknown) => void
  researchActions?: MessageResearchActions
  onRegenerateImage?: (payload: {
    messageId?: string
    imageIndex: number
    imageUrl: string
    request: ImageGenerationRequestSnapshot | null
  }) => void | Promise<void>
  onDeleteImage?: (payload: {
    messageId?: string
    imageIndex: number
    imageUrl: string
  }) => void
  onSelectImageVariant?: (payload: {
    messageId?: string
    variantIndex: number
  }) => void
  onKeepImageVariant?: (payload: {
    messageId?: string
    variantIndex: number
  }) => void
  onDeleteImageVariant?: (payload: {
    messageId?: string
    variantIndex: number
  }) => void
  onDeleteAllImageVariants?: (payload: {
    messageId?: string
  }) => void
  scope?: ChatScope
}

export type MessageResearchActions = {
  reasonLabel?: string
  primaryLink?: {
    href: string
    label: string
  }
  onUseInChat?: () => void
  onFollowUp?: () => void
}

/**
 * Structural comparison for `researchActions`: render sites rebuild this
 * object per render (PlaygroundChat memoizes it, PlaygroundCompareCluster
 * builds it inline). Callback identity must also match so updated handlers
 * reach the rendered controls.
 */
const isEquivalentResearchActions = (
  prev: MessageResearchActions | undefined,
  next: MessageResearchActions | undefined
): boolean => {
  if (prev === next) return true
  if (!prev || !next) return false
  return (
    prev.reasonLabel === next.reasonLabel &&
    prev.primaryLink?.href === next.primaryLink?.href &&
    prev.primaryLink?.label === next.primaryLink?.label &&
    prev.onUseInChat === next.onUseInChat &&
    prev.onFollowUp === next.onFollowUp
  )
}

/**
 * Memo comparator for PlaygroundMessage rows.
 *
 * Default shallow equality plus one tolerance: `researchActions` is compared
 * structurally (see isEquivalentResearchActions). Every other prop — message
 * text, streaming/processing flags, identity fields, callbacks — must be
 * referentially equal, so a streaming flush that only replaces the streaming
 * row's entry re-renders exactly that row. Render sites must therefore pass
 * stable callbacks and per-row derived objects (see PlaygroundChat.tsx and
 * Sidepanel/Chat/body.tsx).
 */
const arePlaygroundMessagePropsEqual = (prev: Props, next: Props): boolean => {
  const prevKeys = Object.keys(prev)
  const nextKeys = Object.keys(next)
  if (prevKeys.length !== nextKeys.length) return false
  for (const key of prevKeys) {
    const prevValue = prev[key as keyof Props]
    const nextValue = next[key as keyof Props]
    if (Object.is(prevValue, nextValue)) continue
    if (
      key === "researchActions" &&
      isEquivalentResearchActions(
        prevValue as MessageResearchActions | undefined,
        nextValue as MessageResearchActions | undefined
      )
    ) {
      continue
    }
    return false
  }
  return true
}

const PlaygroundMessageImpl = (props: Props) => {
  const [sourcesExpanded, setSourcesExpanded] = useState<boolean | null>(null)
  const articleRef = useRef<HTMLElement | null>(null)
  const [editPresentation, setEditPresentation] = React.useState<"flat" | "bubble" | null>(null)
  const [reasoningEditIndex, setReasoningEditIndex] = React.useState<number | null>(null)
  const editMode = editPresentation !== null
  const [checkWideMode] = useStorage("checkWideMode", false)
  const [isUserChatBubble] = useStorage("userChatBubble", true)
  const [autoCopyResponseToClipboard] = useStorage(
    "autoCopyResponseToClipboard",
    false
  )
  const [autoPlayTTS] = useStorage("isTTSAutoPlayEnabled", false)
  const [copyAsFormattedText] = useStorage("copyAsFormattedText", false)
  const [userTextColor] = useStorage("chatUserTextColor", "default")
  const [assistantTextColor] = useStorage("chatAssistantTextColor", "default")
  const [userTextFont] = useStorage("chatUserTextFont", "default")
  const [assistantTextFont] = useStorage("chatAssistantTextFont", "default")
  const [userTextSize] = useStorage("chatUserTextSize", "md")
  const [assistantTextSize] = useStorage("chatAssistantTextSize", "md")
  const [userDisplayName] = useStorage("chatUserDisplayName", "")
  const [showCharacterPortraits] = useStorage("chatShowCharacterPortraits", true)
  const [showMoodBadge] = useChatMoodBadgePreference()
  const moodConfidenceDefault =
    Boolean(props.characterIdentityEnabled) && Boolean(props.characterIdentity?.id)
  const [showMoodConfidence] = useStorage(
    "chatShowMoodConfidence",
    moodConfidenceDefault
  )
  const [userPersonaImage] = useStorage("chatUserPersonaImage", "")
  const [renderMermaidDiagrams] = useStorage(
    "renderMermaidDiagrams",
    DEFAULT_CHAT_SETTINGS.renderMermaidDiagrams
  )
  const [ttsProvider] = useStorage("ttsProvider", DEFAULT_TTS_PROVIDER)
  const { t } = useTranslation(["common", "playground"])
  const { message: appMessage } = App.useApp()
  const messageApi = useAnnouncingMessage(appMessage)
  const { capabilities } = useServerCapabilities()
  const uiMode = useUiModeStore((state) => state.mode)
  const [developerToolsEnabled] = useChatDeveloperTools()
  const isWebChat = props.messageView !== undefined
  const isProMode = isWebChat ? developerToolsEnabled : uiMode === "pro"
  const setReplyTarget = useStoreMessageOption((state) => state.setReplyTarget)
  const ragPinnedResults = useStoreMessageOption((state) => state.ragPinnedResults)
  const apiProviderOverride = useStoreChatModelSettings(
    (state) => state.apiProvider
  )
  const updateChatModelSetting = useStoreChatModelSettings(
    (state) => state.updateSetting
  )
  const { cancel, isSpeaking, speak } = useTTS()
  const ownAudioStatus = useTldwAudioStatus({
    enabled: props.audioStatus === undefined,
    requireVoices: ttsProvider === "tldw"
  })
  const { healthState: audioHealthState, voicesAvailable } =
    props.audioStatus ?? ownAudioStatus
  const [isFeedbackOpen, setIsFeedbackOpen] = React.useState(false)
  const [isAvatarPreviewOpen, setIsAvatarPreviewOpen] = React.useState(false)
  const [compareVariantIndex, setCompareVariantIndex] = React.useState<
    number | null
  >(null)
  const [savingKnowledge, setSavingKnowledge] = React.useState<
    "note" | "flashcard" | null
  >(null)
  const [flashcardDraft, setFlashcardDraft] = React.useState<{
    front: string
    back: string
    sourceKey: string
  } | null>(null)
  const responseDwellSentKeyRef = useRef<string | null>(null)

  // Disco Skills state
  const {
    enabled: discoSkillsEnabled,
    stats: discoSkillsStats,
    triggerProbabilityBase: discoTriggerProbability,
    persistComments: discoPersistComments
  } = useDiscoSkills()
  const setMessages = useStoreMessageOption((state) => state.setMessages)
  const persistedSkillComment = discoPersistComments
    ? props.discoSkillComment ?? null
    : null
  const [skillComment, setSkillComment] = useState<DiscoSkillComment | null>(
    persistedSkillComment
  )
  const [isGeneratingSkillComment, setIsGeneratingSkillComment] = useState(false)
  const skillCommentGeneratedRef = useRef(false)
  const previousMessageRef = useRef<string | null>(null)
  const previousMessageIdRef = useRef<string | null>(null)
  const selectedModel = useStoreMessage((state) => state.selectedModel)

  const isLastMessage: boolean =
    props.currentMessageIndex === props.totalMessages - 1

  const detachedResponse = useStoreMessageOption(
    (state) => state.detachedHistoryResponse
  )
  const responseRecoveryBusy = props.isStreaming || props.isProcessing
  const recoveryBusyRef = useRef(responseRecoveryBusy)
  recoveryBusyRef.current = responseRecoveryBusy
  const continueDisabledReason =
    props.continueDisabledReason === undefined ? props.regenerateDisabledReason : props.continueDisabledReason
  const recoveryReasons = {
    retry: props.regenerateDisabledReason,
    continue: continueDisabledReason
  }
  const recoveryReasonsRef = useRef(recoveryReasons)
  recoveryReasonsRef.current = recoveryReasons
  const detachedReplyRef = useRef<{ id?: string; message: string } | null>(null)
  const detachedReplyId = props.messageId ?? props.serverMessageId
  const originalReply = detachedResponse?.originalReply
  if (
    originalReply &&
    originalReply.isBot === props.isBot &&
    originalReply.message === props.message &&
    (originalReply.id ? originalReply.id === detachedReplyId : isLastMessage)
  ) {
    detachedReplyRef.current = { id: detachedReplyId, message: props.message }
  }
  const unchangedDetachedReply =
    detachedReplyRef.current?.id === detachedReplyId &&
    detachedReplyRef.current?.message === props.message
  const responseStreaming = props.isStreaming && !detachedResponse
  const responseProcessing = props.isProcessing && !detachedResponse
  const responsePending = Boolean(props.isPending) && !detachedResponse

  const errorPayload = decodeChatErrorPayload(props.message)
  const errorFriendlyText = errorPayload ? formatChatErrorActionText(errorPayload) : null
  const savedGeneration = React.useMemo(
    () =>
      props.isBot &&
      props.role !== "system" &&
      !isImageGenerationMessageType(props.message_type)
        ? resolveSavedGenerationMetadata(props.metadataExtra)
        : null,
    [props.isBot, props.role, props.message_type, props.metadataExtra]
  )
  const hasSavedGenerationStatus = Boolean(savedGeneration?.status)
  const savedPartialStatus =
    savedGeneration?.status !== "complete" ? savedGeneration?.status : undefined
  // CM-03: a reply the model cut off at its output limit, before any saved status.
  const liveOutputLimited =
    !hasSavedGenerationStatus && props.isBot && props.role !== "system" &&
    !isImageGenerationMessageType(props.message_type) && isOutputLimitedReply(props.generationInfo)
  const recordedIncomplete = props.savedStatusActions === true &&
    (savedPartialStatus === "length" || savedPartialStatus === "interrupted")
  const savedUsage = savedGeneration?.usage
  const savedPartialCopy = savedPartialStatus
    ? savedPartialStatusCopy[savedPartialStatus]
    : liveOutputLimited ? savedPartialStatusCopy.lengthLive : null
  const resolvedResponseModel = React.useMemo(() => {
    if (savedGeneration?.model) return savedGeneration.model
    const info = props.generationInfo as Record<string, unknown> | undefined
    if (!info) return null
    const raw =
      info.model ??
      info.model_name ??
      info.resolved_model ??
      info.resolvedModel ??
      (info.routing as Record<string, unknown> | undefined)?.resolved_model ??
      (info.routing as Record<string, unknown> | undefined)?.model
    if (typeof raw !== "string" || raw.trim().length === 0) return null
    return removeModelSuffix(
      raw.trim().replace(/accounts\/[^/]+\/models\//g, "")
    )
  }, [props.generationInfo, savedGeneration])
  const messageUsage = React.useMemo(
    () => resolveMessageUsage(props.generationInfo),
    [props.generationInfo]
  )
  const messageCostUsd = React.useMemo(
    () =>
      savedGeneration?.model ||
      savedGeneration?.provider ||
      savedGeneration?.usage
        ? null
        : resolveMessageCostUsd(props.generationInfo),
    [props.generationInfo, savedGeneration]
  )
  const showUsageMetadata =
    (isProMode || props.messageView === "research") &&
    props.isBot &&
    (Boolean(savedUsage) ||
      (!savedGeneration?.model &&
        !savedGeneration?.provider &&
        messageUsage.totalTokens > 0))
  const missingFinalAnswer =
    !hasSavedGenerationStatus &&
    props.isBot &&
    props.role !== "system" &&
    !responseStreaming &&
    !responseProcessing &&
    !props.toolCalls?.length &&
    !props.images?.length &&
    !isImageGenerationMessageType(props.message_type) &&
    isReasoningOnlyResponse(props.message || "")
  const interruptedGeneration =
    !hasSavedGenerationStatus &&
    (missingFinalAnswer ||
      Boolean(
        (props.generationInfo as Record<string, unknown> | undefined)
          ?.interrupted
      ))

  // The user stopped this reply on purpose; label it "Stopped", not
  // "Interrupted" (CS-04, #3104).
  const stoppedGeneration =
    interruptedGeneration &&
    Boolean((props.generationInfo as Record<string, unknown> | undefined)?.stopped)
  const interruptionReason = React.useMemo(() => {
    const raw = (props.generationInfo as Record<string, unknown> | undefined)
      ?.interruptionReason
    if (
      typeof raw !== "string" ||
      raw.trim().length === 0 ||
      (missingFinalAnswer && raw.trim() === MISSING_FINAL_ANSWER_MESSAGE)
    ) {
      return missingFinalAnswer
        ? t(
            "playground:errorRecovery.missingFinalSummary",
            "No final answer was generated."
          )
        : null
    }
    return formatChatInterruptionReason(raw.trim(), t)
  }, [props.generationInfo, missingFinalAnswer, t])

  const streamTransportInterrupted = Boolean(
    (props.generationInfo as Record<string, unknown> | undefined)
      ?.streamTransportInterrupted
  )
  const partialResponseSaved = Boolean(
    (props.generationInfo as Record<string, unknown> | undefined)
      ?.partialResponseSaved
  )
  const streamTransportInterruptionReason = React.useMemo(() => {
    const raw = (props.generationInfo as Record<string, unknown> | undefined)
      ?.streamTransportInterruptionReason
    if (typeof raw !== "string" || raw.trim().length === 0) return null
    return raw.trim()
  }, [props.generationInfo])
  const showPartialSaveMarker =
    !hasSavedGenerationStatus &&
    streamTransportInterrupted &&
    partialResponseSaved &&
    !interruptedGeneration &&
    !errorPayload
  // A reply that finished cleanly is announced once. In a transcript with an
  // announcer (/chat, side panel), "Response complete" comes from outside the
  // log; elsewhere the message keeps its own (AX-11).
  const replyAnnouncer = useChatReplyAnnouncer()
  const observedReplyId = props.isBot && isLastMessage && !detachedResponse
    ? JSON.stringify([
        props.conversationInstanceId,
        props.serverChatId ?? props.historyId,
        props.messageId ?? props.serverMessageId ?? props.currentMessageIndex
      ])
    : null
  const completionKey = useChatReplyCompletion({
    replyId: observedReplyId,
    variant: props.activeVariantIndex ?? 0,
    generating: responseStreaming || responseProcessing,
    successful: !interruptedGeneration && !showPartialSaveMarker && !savedPartialCopy && !errorPayload
  })
  useEffect(() => {
    if (completionKey) replyAnnouncer?.announceComplete(completionKey)
  }, [completionKey, replyAnnouncer])
  const hasVisibleAssistantResponseContent = hasVisibleAssistantResponse({
    message: props.message,
    message_type: props.message_type,
    images: props.images,
    toolCalls: props.toolCalls
  })
  const messageTimestamp = React.useMemo(() => {
    const info = props.generationInfo as
      | { created_at?: string | number; createdAt?: string | number; timestamp?: string | number }
      | undefined
    const raw =
      props.createdAt ??
      info?.created_at ??
      info?.createdAt ??
      info?.timestamp
    if (!raw) return null
    const date =
      typeof raw === "number"
        ? new Date(raw)
        : new Date(Date.parse(String(raw)))
    if (Number.isNaN(date.getTime())) return null
    return date.toLocaleTimeString([], {
      hour: "numeric",
      minute: "2-digit"
    })
  }, [props.createdAt, props.generationInfo])
  // Search highlighting (WP-09): memoized so re-renders caused by unrelated
  // prop changes (streaming flags, toggles, action metadata) do not re-run
  // the regex split for unchanged message + query pairs.
  const highlightedMessage = React.useMemo(
    () =>
      props.searchQuery
        ? highlightText(props.message, props.searchQuery)
        : props.message,
    [props.message, props.searchQuery]
  )
  const fallbackAudit = React.useMemo(
    () => resolveFallbackAudit(props.generationInfo),
    [props.generationInfo]
  )
  const fallbackAuditPolicyLabel = React.useMemo(() => {
    if (!fallbackAudit) return null
    if (fallbackAudit.policy === "auto") {
      return t("playground:routing.policyAuto", "Auto fallback")
    }
    if (fallbackAudit.policy === "pinned") {
      return t("playground:routing.policyPinned", "Provider pinned")
    }
    return t("playground:routing.policyGeneric", "Routing")
  }, [fallbackAudit, t])
  const fallbackAuditPathLabel = React.useMemo(() => {
    if (!fallbackAudit) return null
    if (
      fallbackAudit.fallbackApplied &&
      fallbackAudit.requestedTarget &&
      fallbackAudit.resolvedTarget
    ) {
      return `${fallbackAudit.requestedTarget} → ${fallbackAudit.resolvedTarget}`
    }
    return fallbackAudit.resolvedTarget || fallbackAudit.requestedTarget
  }, [fallbackAudit])
  const imageGenerationMetadata = React.useMemo(
    () => resolveImageGenerationMetadata(props.generationInfo),
    [props.generationInfo]
  )
  const canRegenerateImage =
    props.isBot &&
    Boolean(props.onRegenerateImage) &&
    Boolean(imageGenerationMetadata?.request)
  const showInlineImageActions = canRegenerateImage || Boolean(props.onDeleteImage)
  const researchActions = props.researchActions
  const showUseInChat = Boolean(researchActions?.onUseInChat)
  const showFollowUp = Boolean(researchActions?.onFollowUp)
  const isImageGenerationAssistantEvent =
    props.isBot &&
    Boolean(imageGenerationMetadata?.request) &&
    (!props.message_type ||
      props.message_type === IMAGE_GENERATION_ASSISTANT_MESSAGE_TYPE)
  const imageGenerationEventSummary = React.useMemo(() => {
    if (!imageGenerationMetadata?.request) return null

    const request = imageGenerationMetadata.request
    const chips: string[] = [
      String(
        t("playground:imageGeneration.eventBackend", "Backend: {{value}}", {
          value: request.backend
        } as any)
      )
    ]

    if (request.model) {
      chips.push(
        String(
          t("playground:imageGeneration.eventModel", "Model: {{value}}", {
            value: request.model
          } as any)
        )
      )
    }
    if (typeof request.width === "number" && typeof request.height === "number") {
      chips.push(
        String(
          t("playground:imageGeneration.eventSize", "Size: {{width}}x{{height}}", {
            width: request.width,
            height: request.height
          } as any)
        )
      )
    }
    if (request.format) {
      chips.push(
        String(
          t("playground:imageGeneration.eventFormat", "Format: {{value}}", {
            value: request.format.toUpperCase()
          } as any)
        )
      )
    }
    if (typeof request.steps === "number") {
      chips.push(
        String(
          t("playground:imageGeneration.eventSteps", "Steps: {{value}}", {
            value: request.steps
          } as any)
        )
      )
    }
    if (typeof request.cfgScale === "number") {
      chips.push(
        String(
          t("playground:imageGeneration.eventCfg", "CFG: {{value}}", {
            value: request.cfgScale
          } as any)
        )
      )
    }
    if (typeof request.seed === "number") {
      chips.push(
        String(
          t("playground:imageGeneration.eventSeed", "Seed: {{value}}", {
            value: request.seed
          } as any)
        )
      )
    }
    if (request.sampler) {
      chips.push(
        String(
          t("playground:imageGeneration.eventSampler", "Sampler: {{value}}", {
            value: request.sampler
          } as any)
        )
      )
    }

    const sourceLabel =
      imageGenerationMetadata.source === "slash-command"
        ? String(
            t("playground:imageGeneration.eventSourceSlash", "Slash command")
          )
        : imageGenerationMetadata.source === "message-regen"
          ? String(
              t("playground:imageGeneration.eventSourceRegen", "Regenerated")
            )
          : imageGenerationMetadata.source === "generate-modal"
            ? String(
                t("playground:imageGeneration.eventSourceModal", "Generate menu")
              )
            : null

    const refineLabel = imageGenerationMetadata.refine
      ? String(
          t(
            "playground:imageGeneration.eventRefined",
            "Refined with {{model}} ({{ms}} ms)",
            {
              model: imageGenerationMetadata.refine.model,
              ms: imageGenerationMetadata.refine.latencyMs
            } as any
          )
        )
      : null
    const syncLabel = imageGenerationMetadata.sync
      ? imageGenerationMetadata.sync.mode === "off"
        ? String(t("playground:imageGeneration.eventSyncOff", "Local only"))
        : imageGenerationMetadata.sync.status === "synced"
          ? String(
              t("playground:imageGeneration.eventSyncOn", "Mirrored to server")
            )
          : imageGenerationMetadata.sync.status === "failed"
            ? String(
                t("playground:imageGeneration.eventSyncFailed", "Mirror failed")
              )
            : String(
                t("playground:imageGeneration.eventSyncPending", "Mirroring...")
              )
      : null
    const syncStatus = imageGenerationMetadata.sync?.status ?? null

    return {
      prompt: request.prompt,
      chips,
      sourceLabel,
      refineLabel,
      syncLabel,
      syncStatus
    }
  }, [imageGenerationMetadata, t])
  const variantCount = props.variants?.length ?? 0
  const resolvedVariantIndex = (() => {
    const fallback =
      typeof props.activeVariantIndex === "number"
        ? props.activeVariantIndex
        : variantCount > 0
          ? variantCount - 1
          : 0
    if (variantCount <= 0) return 0
    return Math.max(0, Math.min(fallback, variantCount - 1))
  })()
  const imageVariantEntries = React.useMemo(() => {
    const variants = Array.isArray(props.variants) ? props.variants : []
    if (variants.length === 0) {
      const baseImages = Array.isArray(props.images)
        ? props.images.filter((image) => typeof image === "string" && image.length > 0)
        : []
      if (baseImages.length === 0) return []
      return [
        {
          index: 0,
          preview: baseImages[0],
          images: baseImages
        }
      ]
    }
    return variants
      .map((variant, index) => {
        const images = Array.isArray(variant?.images)
          ? variant.images.filter((image) => typeof image === "string" && image.length > 0)
          : []
        if (images.length === 0) return null
        return {
          index,
          preview: images[0],
          images
        }
      })
      .filter((entry): entry is { index: number; preview: string; images: string[] } =>
        Boolean(entry)
      )
  }, [props.images, props.variants])
  const activeVariantPreview = React.useMemo(() => {
    if (imageVariantEntries.length === 0) return null
    return (
      imageVariantEntries.find((entry) => entry.index === resolvedVariantIndex) ||
      imageVariantEntries[0]
    )
  }, [imageVariantEntries, resolvedVariantIndex])
  const compareVariantPreview = React.useMemo(() => {
    if (compareVariantIndex == null) return null
    return (
      imageVariantEntries.find((entry) => entry.index === compareVariantIndex) || null
    )
  }, [compareVariantIndex, imageVariantEntries])
  React.useEffect(() => {
    if (compareVariantIndex == null) return
    const compareStillValid = imageVariantEntries.some(
      (entry) => entry.index === compareVariantIndex
    )
    if (!compareStillValid || compareVariantIndex === resolvedVariantIndex) {
      setCompareVariantIndex(null)
    }
  }, [compareVariantIndex, imageVariantEntries, resolvedVariantIndex])
  const showVariantPager = variantCount > 1
  const canSwipePrev =
    showVariantPager && Boolean(props.onSwipePrev) && resolvedVariantIndex > 0
  const canSwipeNext =
    showVariantPager &&
    Boolean(props.onSwipeNext) &&
    resolvedVariantIndex < variantCount - 1
  const hasMessageKeyboardShortcuts =
    (canSwipePrev || canSwipeNext) ||
    Boolean(props.onNewBranch) ||
    Boolean(props.isBot && props.onRegenerate && !props.hideEditAndRegenerate)
  const handleMessageShortcut = React.useCallback(
    (event: React.KeyboardEvent<HTMLElement>) => {
      const action = resolvePlaygroundMessageShortcutAction(event.nativeEvent)
      if (!action) return

      if (action === "variant_prev") {
        if (!canSwipePrev || !props.onSwipePrev) return
        event.preventDefault()
        props.onSwipePrev()
        articleRef.current?.focus()
        return
      }
      if (action === "variant_next") {
        if (!canSwipeNext || !props.onSwipeNext) return
        event.preventDefault()
        props.onSwipeNext()
        articleRef.current?.focus()
        return
      }
      if (action === "new_branch") {
        if (!props.onNewBranch) return
        event.preventDefault()
        props.onNewBranch()
        articleRef.current?.focus()
        return
      }
      if (action === "regenerate") {
        if (!props.isBot || !props.onRegenerate || props.hideEditAndRegenerate || props.regenerateDisabledReason) return
        event.preventDefault()
        props.onRegenerate()
        articleRef.current?.focus()
      }
    },
    [
      canSwipeNext,
      canSwipePrev,
      props.isBot,
      props.onNewBranch,
      props.onRegenerate,
      props.hideEditAndRegenerate,
      props.regenerateDisabledReason,
      props.onSwipeNext,
      props.onSwipePrev
    ]
  )
  const resolvedRole = props.role ?? (props.isBot ? "assistant" : "user")
  const isSystemMessage = resolvedRole === "system"
  const prefersUserBubble = isUserChatBubble && !props.isBot && !isSystemMessage && !showCharacterPortraits
  // Keep the active form mounted while presentation preferences hydrate/change.
  // Identity, role and action authority continue to come from current props.
  const renderUserBubble = !props.isBot && !isSystemMessage &&
    (editPresentation === null ? prefersUserBubble : editPresentation === "bubble")
  const setEditMode = React.useCallback((editing: boolean) => {
    setEditPresentation(current => editing
      ? current ?? (prefersUserBubble ? "bubble" : "flat")
      : null)
  }, [prefersUserBubble])
  const speakerMatchesCharacterIdentity =
    props.speakerCharacterId == null ||
    !props.characterIdentity?.id ||
    String(props.speakerCharacterId) === String(props.characterIdentity.id)
  const shouldUseCharacterIdentity =
    props.isBot &&
    Boolean(props.characterIdentityEnabled) &&
    Boolean(props.characterIdentity?.id) &&
    speakerMatchesCharacterIdentity
  const explicitMoodLabel = normalizeCharacterEmoteState(props.moodLabel)
  const inferredMoodLabel = React.useMemo(() => {
    if (props.visualToolActive || explicitMoodLabel || !props.isBot || isSystemMessage) return null
    return detectCharacterMood({ assistantText: props.message }).label
  }, [explicitMoodLabel, isSystemMessage, props.isBot, props.message, props.visualToolActive])
  const resolvedMoodLabel = explicitMoodLabel || inferredMoodLabel
  const moodBadgeLabel = React.useMemo(() => {
    if (!resolvedMoodLabel) return null
    const normalizedMood = resolvedMoodLabel.replace(/[_-]+/g, " ")
    if (
      showMoodConfidence &&
      typeof props.moodConfidence === "number" &&
      Number.isFinite(props.moodConfidence)
    ) {
      const percent = Math.max(0, Math.min(100, Math.round(props.moodConfidence * 100)))
      return t("playground:message.moodLabelConfidence", "Mood: {{mood}} ({{confidence}}%)", {
        mood: normalizedMood,
        confidence: percent
      })
    }
    return t("playground:message.moodLabel", "Mood: {{mood}}", {
      mood: normalizedMood
    })
  }, [props.moodConfidence, resolvedMoodLabel, showMoodConfidence, t])
  const baseCharacterAvatar = resolveCharacterBaseAvatarUrl(
    props.characterIdentity
  )
  const visualCharacterAvatar =
    shouldUseCharacterIdentity && typeof props.visualAssetUrl === "string"
      ? props.visualAssetUrl.trim()
      : ""
  const moodCharacterAvatar = shouldUseCharacterIdentity
    ? resolveCharacterMoodImageUrl(props.characterIdentity, resolvedMoodLabel)
    : ""
  const characterAvatar =
    visualCharacterAvatar || moodCharacterAvatar || baseCharacterAvatar
  const isUsingVisualCharacterAvatar = Boolean(visualCharacterAvatar)
  const resolvedModelImage =
    shouldUseCharacterIdentity && characterAvatar
      ? characterAvatar
      : props.modelImage
  const resolvedModelName =
    shouldUseCharacterIdentity && props.characterIdentity?.name
      ? props.characterIdentity.name
      : resolveAssistantDisplayName(props.modelName || props.name, savedGeneration?.model)
  const resolvedUserPersonaImage = React.useMemo(() => {
    const raw =
      typeof userPersonaImage === "string" ? userPersonaImage.trim() : ""
    if (!raw) return ""
    if (
      raw.startsWith("data:image/") ||
      raw.startsWith("http://") ||
      raw.startsWith("https://")
    ) {
      return raw
    }
    return ""
  }, [userPersonaImage])
  const portraitImage = isSystemMessage
    ? ""
    : props.isBot
      ? resolvedModelImage || ""
      : resolvedUserPersonaImage
  const messageRenderSide = resolveMessageRenderSide({
    isBot: props.isBot,
    isSystemMessage
  })
  const portraitSide: "left" | "right" = messageRenderSide
  const shouldShowPortrait =
    Boolean(showCharacterPortraits) && Boolean(portraitImage)
  const shouldShowAvatarColumn = !shouldShowPortrait &&
    (!props.messageView || props.messageView === "conversation" || shouldUseCharacterIdentity || Boolean(props.botAvatar) || Boolean(props.userAvatar) || (!props.isBot && Boolean(resolvedUserPersonaImage)))
  const avatarColumnAlignmentClass = resolveAvatarColumnAlignment(
    messageRenderSide
  )
  const userAvatarNode = props.userAvatar ? (
    props.userAvatar
  ) : resolvedUserPersonaImage ? (
    <Avatar
      src={resolvedUserPersonaImage}
      alt={userDisplayName.trim() || t("common:you", "You")}
      className="size-8"
    />
  ) : null
  const shouldPreviewAvatar =
    shouldUseCharacterIdentity && Boolean(characterAvatar)
  const ttsClipMeta = React.useMemo<TtsClipMeta>(
    () => ({
      historyId: props.historyId ?? null,
      serverChatId: props.serverChatId ?? null,
      messageId: props.messageId ?? null,
      serverMessageId: props.serverMessageId ?? null,
      role: resolvedRole,
      source: "chat"
    }),
    [
      props.historyId,
      props.serverChatId,
      props.messageId,
      props.serverMessageId,
      resolvedRole
    ]
  )

  const messageKey = React.useMemo(() => {
    if (props.serverMessageId) return `srv:${props.serverMessageId}`
    if (props.messageId) return `local:${props.messageId}`
    // Always include conversation context to prevent key collisions across chats
    const conversationScope =
      props.serverChatId || props.historyId || props.conversationInstanceId
    return `${conversationScope}:${props.currentMessageIndex}`
  }, [
    props.conversationInstanceId,
    props.currentMessageIndex,
    props.historyId,
    props.messageId,
    props.serverChatId,
    props.serverMessageId
  ])

  useEffect(() => {
    if (reasoningEditIndex !== null && !parseReasoning(props.message)[reasoningEditIndex]?.range) {
      setReasoningEditIndex(null)
    }
  }, [props.message, reasoningEditIndex])

  useEffect(() => {
    if (typeof window === "undefined") return

    const handleEditMessage = (event: Event) => {
      const detail = (event as CustomEvent<{ messageId?: string }>).detail
      if (!detail?.messageId) return
      if (props.isBot) return
      const matches =
        detail.messageId === props.messageId ||
        detail.messageId === props.serverMessageId
      if (matches) {
        setEditMode(true)
      }
    }

    window.addEventListener(EDIT_MESSAGE_EVENT, handleEditMessage)
    return () => {
      window.removeEventListener(EDIT_MESSAGE_EVENT, handleEditMessage)
    }
  }, [setEditMode, props.isBot, props.messageId, props.serverMessageId])

  const {
    thumb,
    detail,
    sourceFeedback,
    canSubmit,
    isSubmitting: isFeedbackSubmitting,
    showThanks,
    submitThumb,
    submitDetail,
    submitSourceThumb
  } = useFeedback({
    messageKey,
    conversationId: props.serverChatId ?? null,
    messageId: props.serverMessageId ?? null,
    query: props.feedbackQuery ?? null
  })

  const feedbackExplicitAvailable = Boolean(capabilities?.hasFeedbackExplicit)
  const feedbackImplicitAvailable = Boolean(capabilities?.hasFeedbackImplicit)
  const canSaveKnowledge =
    Boolean(capabilities?.hasChatKnowledgeSave) &&
    Boolean(capabilities?.hasNotes || capabilities?.hasFlashcards) &&
    Boolean(props.serverChatId) &&
    Boolean(props.serverMessageId) &&
    !props.temporaryChat &&
    !errorPayload
  // XP-01: without a saved server message, Save to Notes makes a plain tagged note.
  const canSaveAnswerNote = !canSaveKnowledge && canSaveAnswerAsNote({ hasNotes: Boolean(capabilities?.hasNotes),
    isBot: props.isBot, text: errorFriendlyText || props.message, errored: Boolean(errorPayload), scope: props.scope })
  const canSaveToNotes = (canSaveKnowledge && Boolean(capabilities?.hasNotes)) || canSaveAnswerNote
  // Shown disabled, with why, where the server has no Notes (XP-01 review).
  const saveToNotesUnavailableReason = capabilities && !capabilities.hasNotes && canSaveAnswerAsNote({ hasNotes: true, isBot: props.isBot,
    text: errorFriendlyText || props.message, errored: Boolean(errorPayload), scope: props.scope }) ? t("saveToNotesUnavailable", "Notes isn't available on this server.") : null
  const canSaveToFlashcards =
    canSaveKnowledge && Boolean(capabilities?.hasFlashcards)
  const canSaveToWorkspaceNotes =
    Boolean(props.onSaveToWorkspaceNotes) &&
    Boolean((errorFriendlyText || props.message || "").trim()) &&
    !errorPayload
  const canGenerateDocument =
    Boolean(capabilities?.hasChatDocuments) &&
    Boolean(props.serverChatId) &&
    props.isBot &&
    !errorPayload
  const replyId = props.messageId ?? props.serverMessageId ?? null
  const canReply =
    (isWebChat || isProMode) &&
    Boolean(replyId) &&
    !props.compareSelectable &&
    !props.message_type?.startsWith("compare")

  const buildReplyPreview = React.useCallback(
    (value: string) => {
      const collapsed = value.replace(/\s+/g, " ").trim()
      if (!collapsed) {
        return t("common:replyTargetFallback", "Message")
      }
      if (collapsed.length > 140) {
        return `${collapsed.slice(0, 137)}...`
      }
      return collapsed
    },
    [t]
  )

  const {
    trackCopy,
    trackSourcesExpanded,
    trackSourceClick,
    trackCitationUsed,
    trackDwellTime
  } =
    useImplicitFeedback({
      conversationId: props.serverChatId ?? null,
      messageId: props.serverMessageId ?? null,
      query: props.feedbackQuery ?? null,
      sources: props.sources ?? [],
      // Temporary mode reads saved chats without passive server writes.
      enabled: feedbackImplicitAvailable && !props.temporaryChat
    })

  useEffect(() => {
    const dwellMessageKey = props.serverMessageId ?? null
    if (!dwellMessageKey) return
    if (!props.isBot || !isLastMessage) return
    if (props.isStreaming || props.isProcessing) return
    if (!feedbackImplicitAvailable) return
    if (responseDwellSentKeyRef.current === dwellMessageKey) return

    const timeout = window.setTimeout(() => {
      trackDwellTime(3000)
      responseDwellSentKeyRef.current = dwellMessageKey
    }, 3000)

    return () => {
      window.clearTimeout(timeout)
    }
  }, [
    feedbackImplicitAvailable,
    isLastMessage,
    props.isBot,
    props.isProcessing,
    props.isStreaming,
    props.serverMessageId,
    trackDwellTime
  ])

  const handleReply = React.useCallback(() => {
    if (!replyId) return
    setReplyTarget({
      id: replyId,
      preview: buildReplyPreview(errorFriendlyText || props.message),
      name: props.name,
      isBot: props.isBot
    })
  }, [
    replyId,
    setReplyTarget,
    buildReplyPreview,
    errorFriendlyText,
    props.message,
    props.name,
    props.isBot
  ])

  const copyText = errorFriendlyText || props.message
  const copySource = React.useMemo(
    () => ({ messageKey, copyText, copyAsFormattedText }),
    [messageKey, copyText, copyAsFormattedText]
  )
  const copyFeedback = useCopyFeedback(2000, copySource)
  const runCopy = copyFeedback.run
  const handleCopy = React.useCallback(async () => {
    const copied = await runCopy(() => copyToClipboard({
      text: copyText,
      formatted: copyAsFormattedText
    }))
    if (copied) trackCopy()
  }, [copyAsFormattedText, copyText, runCopy, trackCopy])

  const handleGenerateDocument = React.useCallback(() => {
    if (!props.serverChatId || typeof window === "undefined") return
    window.dispatchEvent(
      new CustomEvent("tldw:open-document-generator", {
        detail: {
          conversationId: props.serverChatId,
          message: errorFriendlyText || props.message,
          messageId: props.serverMessageId
        }
      })
    )
  }, [errorFriendlyText, props.message, props.serverChatId, props.serverMessageId])

  const knowledgeSnippet = React.useMemo(
    () => parseReasoning(errorFriendlyText || props.message || "")
      .filter((part) => part.type === "text")
      .map((part) => part.content)
      .join("\n\n")
      .trim(),
    [errorFriendlyText, props.message]
  )
  const knowledgeSourceKey = JSON.stringify([
    props.serverChatId, props.serverMessageId, props.scope, knowledgeSnippet
  ])
  React.useEffect(() => { setFlashcardDraft(null) }, [knowledgeSourceKey])

  const handleSaveToWorkspaceNotes = React.useCallback(() => {
    const snippet = knowledgeSnippet
    if (!snippet || !props.onSaveToWorkspaceNotes) return
    props.onSaveToWorkspaceNotes({
      message: snippet,
      isBot: props.isBot,
      name: props.name,
      messageId: props.messageId || props.serverMessageId || undefined,
      createdAt:
        typeof props.createdAt === "number" || typeof props.createdAt === "string"
          ? props.createdAt
          : undefined
    })
  }, [
    knowledgeSnippet,
    props.createdAt,
    props.isBot,
    props.message,
    props.messageId,
    props.name,
    props.onSaveToWorkspaceNotes,
    props.serverMessageId
  ])

  const handleSaveKnowledge = async (
    makeFlashcard: boolean,
    reviewedCard?: NonNullable<typeof flashcardDraft>
  ) => {
    const reportSaveFailure = (error: unknown) => {
      messageApi.error(describeChatReplySaveError(
        error,
        (key, { defaultValue }) => t(key, defaultValue),
        makeFlashcard ? "flashcards" : "notes"
      ))
    }
    const snippet = knowledgeSnippet
    if (!snippet) {
      messageApi.error(t("saveToNotesEmpty", "Nothing to save yet."))
      return
    }
    if (!makeFlashcard && canSaveAnswerNote) {
      setSavingKnowledge("note")
      await saveAnswerAsNote({ answer: snippet, question: props.feedbackQuery, temporaryChat: Boolean(props.temporaryChat), modelName: props.modelName, t })
        .then((created) => messageApi.success(savedAnswerNoteToast(t, created)))
        .catch(reportSaveFailure)
        .finally(() => setSavingKnowledge(null))
      return
    }
    if (!props.serverChatId || !props.serverMessageId) return
    if (makeFlashcard && !reviewedCard) {
      setFlashcardDraft({ front: "", back: snippet, sourceKey: knowledgeSourceKey })
      return
    }
    if (makeFlashcard && (
      reviewedCard?.sourceKey !== knowledgeSourceKey ||
      !reviewedCard?.front.trim() || !reviewedCard?.back.trim()
    )) return
    setSavingKnowledge(makeFlashcard ? "flashcard" : "note")
    try {
      await tldwClient.initialize().catch(() => null)
      const savedKnowledge = await tldwClient.saveChatKnowledge(
        {
          conversation_id: props.serverChatId,
          message_id: props.serverMessageId,
          snippet,
          make_flashcard: makeFlashcard,
          ...(reviewedCard ? {
            flashcard_front: reviewedCard.front.trim(),
            flashcard_back: reviewedCard.back.trim()
          } : {})
        },
        props.scope ? { scope: props.scope } : undefined
      )
      if (!makeFlashcard) {
        const savedNoteId =
          savedKnowledge && typeof savedKnowledge === "object"
            ? (savedKnowledge as { note_id?: string | number; id?: string | number }).note_id ??
              (savedKnowledge as { note_id?: string | number; id?: string | number }).id
            : undefined
        if (savedNoteId != null && String(savedNoteId).trim().length > 0) {
          messageApi.success(
            savedAnswerNoteToast(t, { id: String(savedNoteId) })
          )
        } else {
          messageApi.success(t("savedToNotes", "Saved to Notes"))
        }
      } else {
        messageApi.success(t("savedToFlashcards", "Saved to Flashcards"))
      }
      setFlashcardDraft((draft) => draft === reviewedCard ? null : draft)
    } catch (error) {
      reportSaveFailure(error)
    } finally {
      setSavingKnowledge(null)
    }
  }

  const autoCopyToClipboard = async () => {
    if (
      !unchangedDetachedReply &&
      autoCopyResponseToClipboard &&
      props.isBot &&
      isLastMessage &&
      !props.isStreaming &&
      !props.isProcessing &&
      props.message.trim().length > 0 &&
      !errorPayload &&
      !ttsActionDisabled
    ) {
      const copied = await runCopy(() => copyToClipboard({
        text: props.message,
        formatted: copyAsFormattedText
      }))
      if (copied) trackCopy()
    }
  }

  useEffect(() => {
    autoCopyToClipboard()
  }, [
    unchangedDetachedReply,
    autoCopyResponseToClipboard,
    props.isBot,
    props.currentMessageIndex,
    props.totalMessages,
    props.isStreaming,
    props.isProcessing,
    props.message
  ])

  const userTextClass = React.useMemo(
    () => buildChatTextClass(userTextColor, userTextFont, userTextSize),
    [userTextColor, userTextFont, userTextSize]
  )

  const assistantTextClass = React.useMemo(
    () =>
      buildChatTextClass(
        assistantTextColor,
        assistantTextFont,
        assistantTextSize
      ),
    [assistantTextColor, assistantTextFont, assistantTextSize]
  )

  const chatTextClass = props.isBot ? assistantTextClass : userTextClass
  const renderGreetingMarkdown =
    props.isBot &&
    (props.message_type === "character:greeting" ||
      props.message_type === "greeting")
  const shouldRenderStreamingPlainText =
    props.isBot &&
    isLastMessage &&
    responseStreaming &&
    !errorPayload &&
    !renderGreetingMarkdown
  const isActiveStreamingMessage = responseStreaming && isLastMessage
  const enableAssistantMermaidDiagrams =
    props.isBot &&
    !isSystemMessage &&
    renderMermaidDiagrams !== false &&
    !isActiveStreamingMessage
  const mermaidArtifactBaseContextId =
    props.messageId ||
    props.serverMessageId ||
    `${props.conversationInstanceId || "local"}-message-${props.currentMessageIndex}`
  const dynamicUIEnvelope = normalizeDynamicUIEnvelope(
    props.metadataExtra?.dynamic_ui
  )
  const resolvedDynamicUISurface = props.dynamicUISurface ?? "artifact"

  const shouldShowLoadingStatus =
    !detachedResponse &&
    props.isBot &&
    isLastMessage &&
    (responseProcessing ||
      responseStreaming ||
      props.isSearchingInternet ||
      props.actionInfo ||
      props.isEmbedding)

  const isActiveResponse =
    props.isBot &&
    isLastMessage &&
    (responseStreaming || responseProcessing || responsePending)
  const feedbackDisabled =
    !canSubmit ||
    Boolean(errorPayload) ||
    !feedbackExplicitAvailable ||
    isActiveResponse
  const showFeedbackControls =
    resolvedRole !== "user" && Boolean(props.serverMessageId)
  const feedbackDisabledReason =
    !canSubmit || Boolean(errorPayload) || !feedbackExplicitAvailable
      ? t(
          "playground:feedback.unavailable",
          "Feedback is unavailable for this message."
        )
      : t(
          "playground:feedback.disabled",
          "Feedback is available after the response finishes."
        )

  const tldwTtsSelected = ttsProvider === "tldw"
  const ttsBlockedByHealth =
    tldwTtsSelected &&
    (audioHealthState === "unhealthy" || audioHealthState === "unavailable")
  const ttsBlockedByVoices = tldwTtsSelected && voicesAvailable === false
  const ttsActionDisabled = ttsBlockedByHealth || ttsBlockedByVoices
  const ttsDisabledReason = ttsBlockedByHealth
    ? audioHealthState === "unavailable"
      ? t(
          "playground:tts.tldwStatusOffline",
          "Audio API not detected; check your tldw server version."
        )
      : t(
          "playground:tts.chatDisabledUnhealthy",
          "Audio service is unhealthy. Check Settings → Health."
        )
    : ttsBlockedByVoices
      ? t(
          "playground:tts.chatDisabledNoVoices",
          "No TTS voices are available on the server."
        )
      : null

  const handleToggleTts = React.useCallback(() => {
    if (ttsActionDisabled) return
    if (isSpeaking) {
      cancel()
      return
    }
    speak({
      utterance: errorFriendlyText || props.message,
      saveClip: props.isBot,
      clipMeta: props.isBot ? ttsClipMeta : undefined
    })
  }, [
    ttsActionDisabled,
    isSpeaking,
    cancel,
    speak,
    errorFriendlyText,
    props.message,
    props.isBot,
    ttsClipMeta
  ])

  const handleDelete = React.useCallback(() => {
    const rawDeleteSource = props.onDeleteMessage
    if (!rawDeleteSource) return

    // Resolve the widened union ONCE into a plain callable. Ref-like
    // delete sources (memoized rows, e.g. SidePanelBody, whose interned
    // source is a function carrying a `current` getter) are resolved HERE,
    // at confirmation-open time, so the pending onOk keeps acting on the
    // exact deleteMessage instance and row captured when the dialog
    // opened, even if later renders replace either the source or the
    // target. Plain per-render closure props are used as-is. Presence of
    // `current` — not typeof — is the discriminator: the interned source
    // is itself callable (direct calls live-dispatch per dev's
    // pending-outcome contract) and must still resolve through `.current`
    // here.
    const deleteFn =
      "current" in rawDeleteSource
        ? rawDeleteSource.current
        : rawDeleteSource

    Modal.confirm({
      title: t("common:confirmTitle", "Please confirm"),
      content: t("common:deleteMessageConfirm", "Delete this message?"),
      okText: t("common:delete", "Delete"),
      cancelText: t("common:cancel", "Cancel"),
      okButtonProps: { danger: true },
      onOk: async () => {
        try {
          const accepted = await deleteFn()
          if (accepted !== false && !props.suppressDeleteSuccessToast) {
            messageApi.success(t("common:deleted", "Deleted"))
          }
        } catch (err) {
          console.error("Failed to delete message:", err)
          const copy = getMessageDeleteFeedback(err instanceof Error && err.cause ? err.cause : err)
          messageApi.error(t(`common:${copy.key}`, copy.fallback))
        }
      }
    })
  }, [props.onDeleteMessage, props.suppressDeleteSuccessToast, t])
  const handleOpenModelSettings = React.useCallback(() => {
    if (typeof window === "undefined") return
    window.dispatchEvent(new CustomEvent("tldw:open-model-settings"))
  }, [])
  const handleOpenKnowledgePanel = React.useCallback(() => {
    if (typeof window === "undefined") return
    window.dispatchEvent(
      new CustomEvent("tldw:open-knowledge-panel", {
        detail: { tab: "search" }
      })
    )
  }, [])
  const pinnedSourceKeySet = React.useMemo(() => {
    const set = new Set<string>()
    for (const entry of ragPinnedResults || []) {
      const parts = [
        entry?.url,
        entry?.source,
        entry?.title
      ]
        .map((value) =>
          typeof value === "string" ? value.trim().toLowerCase() : ""
        )
        .filter((value) => value.length > 0)
      for (const value of parts) {
        set.add(value)
      }
    }
    return set
  }, [ragPinnedResults])
  const resolveSourcePinnedState = React.useCallback(
    (source: any): "active" | "inactive" | null => {
      if (!pinnedSourceKeySet.size) return null
      const sourceKeys = [
        source?.url,
        source?.name,
        source?.metadata?.source,
        source?.metadata?.title
      ]
        .map((value) =>
          typeof value === "string" ? value.trim().toLowerCase() : ""
        )
        .filter((value) => value.length > 0)
      if (sourceKeys.length === 0) return "inactive"
      const matches = sourceKeys.some((value) => pinnedSourceKeySet.has(value))
      return matches ? "active" : "inactive"
    },
    [pinnedSourceKeySet]
  )
  const buildSourceReference = React.useCallback(
    (source: any, index: number): string => {
      const sourceLabel =
        source?.name ||
        source?.metadata?.title ||
        source?.metadata?.source ||
        source?.url ||
        t("common:sourceLabel", "Source")
      return `[${index + 1}] ${String(sourceLabel).trim()}`
    },
    [t]
  )
  const buildFollowUpPrompt = React.useCallback(
    (sources: any[]) => {
      const references = sources
        .map((source, index) => buildSourceReference(source, index))
        .join("\n")
      return [
        t(
          "playground:sources.askWithTemplateHeader",
          "Use these sources in your next answer:"
        ),
        references,
        "",
        t(
          "playground:sources.askWithTemplateQuestion",
          "Question:"
        )
      ]
        .filter(Boolean)
        .join("\n")
    },
    [buildSourceReference, t]
  )
  const handleAskWithSources = React.useCallback(
    (sources: any[]) => {
      if (typeof window === "undefined" || !Array.isArray(sources) || sources.length === 0) {
        return
      }
      const prompt = buildFollowUpPrompt(sources)
      window.dispatchEvent(
        new CustomEvent("tldw:set-composer-message", {
          detail: { message: prompt }
        })
      )
      window.dispatchEvent(new CustomEvent("tldw:open-knowledge-panel", {
        detail: { tab: "search" }
      }))
      window.dispatchEvent(new CustomEvent("tldw:focus-composer"))
    },
    [buildFollowUpPrompt]
  )
  const handleQuickMessageAction = React.useCallback(
    (action: QuickMessageAction) => {
      if (typeof window === "undefined") return
      const content = (errorFriendlyText || props.message || "").trim()
      if (!content) return

      const lineage =
        props.serverMessageId ||
        props.messageId ||
        `index:${props.currentMessageIndex + 1}`
      const sourceReferences = (props.sources || []).map((source, index) =>
        buildSourceReference(source, index)
      )
      const prompt = buildQuickMessageActionPrompt({
        action,
        message: content,
        lineage,
        sourceReferences
      })

      window.dispatchEvent(
        new CustomEvent("tldw:set-composer-message", {
          detail: { message: prompt }
        })
      )
      window.dispatchEvent(new CustomEvent("tldw:focus-composer"))
    },
    [
      buildSourceReference,
      errorFriendlyText,
      props.currentMessageIndex,
      props.message,
      props.messageId,
      props.serverMessageId,
      props.sources
    ]
  )
  const runResponseRecovery = React.useCallback((action: () => void, kind?: "retry" | "continue") => {
    const current = useStoreMessageOption.getState()
    if ((kind && recoveryReasonsRef.current[kind]) || recoveryBusyRef.current || current.streaming || current.isProcessing) return
    action()
  }, [])
  const explicitRecoveryActions = React.useMemo(
    () => props.recoveryActions?.map(action => ({
      ...action,
      onClick: () => runResponseRecovery(action.onClick)
    })),
    [props.recoveryActions, runResponseRecovery]
  )
  const handleEnableProviderFallback = React.useCallback(() => {
    runResponseRecovery(() => {
      updateChatModelSetting("apiProvider", undefined)
      messageApi.info(
        apiProviderOverride
          ? t(
              "playground:errorRecovery.fallbackClearedProvider",
              "Provider override cleared. Retrying with fallback routing."
            )
          : t(
              "playground:errorRecovery.fallbackRetrying",
              "Retrying with provider fallback policy."
            )
      )
      props.onRegenerate()
    }, "retry")
  }, [apiProviderOverride, props.onRegenerate, t, updateChatModelSetting, runResponseRecovery])
  const errorRecoveryActions = React.useMemo(() => {
    if (!errorPayload || responseRecoveryBusy) return []
    if (explicitRecoveryActions !== undefined) return explicitRecoveryActions
    const actions: MessageRecoveryAction[] = [
      {
        id: "retry",
        label: t(
          "playground:errorRecovery.retrySameModel",
          "Retry same model"
        ),
        disabledReason: props.regenerateDisabledReason,
        onClick: () => runResponseRecovery(props.onRegenerate, "retry")
      },
      {
        id: "switch",
        label: t(
          "playground:errorRecovery.switchModel",
          "Switch model"
        ),
        onClick: () => runResponseRecovery(handleOpenModelSettings)
      },
      {
        id: "fallback",
        label: t(
          "playground:errorRecovery.tryProviderFallback",
          "Try provider fallback"
        ),
        disabledReason: props.regenerateDisabledReason,
        onClick: handleEnableProviderFallback
      }
    ]
    if (props.onContinue && !props.hideContinue) {
      actions.push({
        id: "continue",
        label: t(
          "playground:errorRecovery.continueFromPartial",
          "Continue from partial"
        ),
        disabledReason: continueDisabledReason,
        onClick: () => runResponseRecovery(() => props.onContinue?.(), "continue")
      })
    }
    if (errorPayload.upgradeUrl) {
      actions.unshift({
        id: "upgrade",
        label: t(
          "playground:errorRecovery.upgradePlan",
          "Upgrade plan"
        ),
        onClick: async () => {
          let url = errorPayload.upgradeUrl!
          // Resolve relative upgrade URLs against the configured server origin
          // so they don't resolve against the extension origin in Plasmo.
          if (url.startsWith("/")) {
            try {
              const cfg = await tldwClient.getConfig()
              const base = String(cfg?.serverUrl || "").replace(/\/$/, "")
              if (base) {
                url = `${base}${url}`
              }
            } catch {
              // best-effort; fall through with relative URL
            }
          }
          window.open(url, "_blank", "noopener")
        }
      })
    }
    return actions
  }, [
    errorPayload,
    explicitRecoveryActions,
    responseRecoveryBusy,
    runResponseRecovery,
    handleEnableProviderFallback,
    handleOpenModelSettings,
    props.hideContinue,
    props.onContinue,
    props.onRegenerate,
    props.regenerateDisabledReason,
    continueDisabledReason,
    t
  ])
  const interruptionRecoveryActions = React.useMemo(() => {
    if (!interruptedGeneration || errorPayload || responseRecoveryBusy) return []
    if (explicitRecoveryActions !== undefined) return explicitRecoveryActions
    const actions: MessageRecoveryAction[] = [
      {
        id: "retry",
        label: t("playground:errorRecovery.retrySameModel", "Retry same model"),
        disabledReason: props.regenerateDisabledReason,
        onClick: () => runResponseRecovery(props.onRegenerate, "retry")
      },
      {
        id: "switch",
        label: t("playground:errorRecovery.switchModel", "Switch model"),
        onClick: () => runResponseRecovery(handleOpenModelSettings)
      }
    ]
    if (!stoppedGeneration) {
      actions.push({
        id: "fallback",
        label: t(
          "playground:errorRecovery.tryProviderFallback",
          "Try provider fallback"
        ),
        disabledReason: props.regenerateDisabledReason,
        onClick: handleEnableProviderFallback
      })
    }
    if (props.onContinue && !props.hideContinue) {
      actions.push({
        id: "continue",
        label: t(
          "playground:errorRecovery.continueFromPartial",
          "Continue from partial"
        ),
        disabledReason: continueDisabledReason,
        onClick: () => runResponseRecovery(() => props.onContinue?.(), "continue")
      })
    }
    return actions
  }, [
    errorPayload,
    explicitRecoveryActions,
    responseRecoveryBusy,
    runResponseRecovery,
    handleEnableProviderFallback,
    handleOpenModelSettings,
    interruptedGeneration,
    stoppedGeneration,
    props.hideContinue,
    props.onContinue,
    props.onRegenerate,
    props.regenerateDisabledReason,
    continueDisabledReason,
    t
  ])

  const outputLimitRecoveryActions = React.useMemo(
    () =>
      (!liveOutputLimited && !recordedIncomplete) || !isLastMessage || errorPayload || responseRecoveryBusy
        ? []
        : explicitRecoveryActions ?? incompleteReplyRecoveryActions({
            t: (key, fallback) => t(key, fallback) as string,
            disabledReason: props.regenerateDisabledReason,
            continueDisabledReason,
            onRetry: () => runResponseRecovery(props.onRegenerate, "retry"),
            onSwitchModel: () => runResponseRecovery(handleOpenModelSettings),
            onContinue: props.onContinue && !props.hideContinue
              ? () => runResponseRecovery(() => props.onContinue?.(), "continue") : undefined
          }),
    [liveOutputLimited, recordedIncomplete, isLastMessage, errorPayload, responseRecoveryBusy, explicitRecoveryActions, runResponseRecovery,
      handleOpenModelSettings, props.hideContinue, props.onContinue, props.onRegenerate,
      props.regenerateDisabledReason, continueDisabledReason, t]
  )

  const emptyResponseRecoveryActions = React.useMemo(
    () => responseRecoveryBusy ? [] : explicitRecoveryActions ?? [
      {
        id: "retry",
        label: t(
          "playground:errorRecovery.retrySameModel",
          "Retry same model"
        ),
        disabledReason: props.regenerateDisabledReason,
        onClick: () => runResponseRecovery(props.onRegenerate, "retry")
      },
      {
        id: "switch",
        label: t(
          "playground:errorRecovery.switchModel",
          "Switch model"
        ),
        onClick: () => runResponseRecovery(handleOpenModelSettings)
      },
      {
        id: "fallback",
        label: t(
          "playground:errorRecovery.tryProviderFallback",
          "Try provider fallback"
        ),
        disabledReason: props.regenerateDisabledReason,
        onClick: handleEnableProviderFallback
      }
    ],
    [
      responseRecoveryBusy,
      explicitRecoveryActions,
      runResponseRecovery,
      handleEnableProviderFallback,
      handleOpenModelSettings,
      props.onRegenerate,
      props.regenerateDisabledReason,
      t
    ]
  )

  const actionRowVisibility = isProMode || props.messageView === "research" || (props.isBot && isLastMessage)
    ? "flex"
    : "flex opacity-0 transition-opacity group-hover:opacity-100 group-focus-within:opacity-100 [@media(hover:none)]:opacity-100"
  const showInlineActions = !props.isProcessing && !editMode && reasoningEditIndex === null
  const canEditReasoning = showInlineActions && !props.hideEditAndRegenerate && !responseStreaming
  const showEmptyAssistantResponse =
    props.isBot &&
    !isSystemMessage &&
    !responseStreaming &&
    !responseProcessing &&
    !errorPayload &&
    !interruptedGeneration &&
    !showPartialSaveMarker &&
    !savedPartialCopy &&
    !isImageGenerationAssistantEvent &&
    !hasVisibleAssistantResponseContent

  const handleThumbUp = React.useCallback(() => {
    void submitThumb("up")
  }, [submitThumb])

  const handleThumbDown = React.useCallback(() => {
    setIsFeedbackOpen(true)
    void submitThumb("down")
  }, [submitThumb])

  const handleOpenDetails = React.useCallback(() => {
    setIsFeedbackOpen(true)
  }, [])

  useEffect(() => {
    if (
      !unchangedDetachedReply &&
      autoPlayTTS &&
      props.isTTSEnabled &&
      props.isBot &&
      isLastMessage &&
      !props.isStreaming &&
      !props.isProcessing &&
      props.message.trim().length > 0 &&
      !errorPayload
    ) {
      let messageToSpeak = props.message

      speak({
        utterance: messageToSpeak,
        saveClip: true,
        clipMeta: ttsClipMeta
      })
    }
  }, [
    unchangedDetachedReply,
    autoPlayTTS,
    props.isTTSEnabled,
    props.isBot,
    props.currentMessageIndex,
    props.totalMessages,
    props.isStreaming,
    props.isProcessing,
    props.message,
    errorPayload,
    ttsActionDisabled,
    ttsClipMeta
  ])

  useEffect(() => {
    if (!discoPersistComments) return
    if (persistedSkillComment) {
      setSkillComment(persistedSkillComment)
      skillCommentGeneratedRef.current = true
    }
  }, [discoPersistComments, persistedSkillComment])

  useEffect(() => {
    const currentMessageId = props.messageId ?? null
    const messageIdChanged =
      previousMessageIdRef.current !== null &&
      previousMessageIdRef.current !== currentMessageId
    const messageChanged =
      previousMessageRef.current !== null &&
      previousMessageRef.current !== props.message
    if (messageIdChanged || messageChanged) {
      skillCommentGeneratedRef.current = false
      setSkillComment(null)
      if (discoPersistComments && props.messageId) {
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === props.messageId
              ? { ...msg, discoSkillComment: undefined }
              : msg
          )
        )
        void updateMessageDiscoSkillComment(props.messageId, null).catch(
          () => null
        )
      }
    }
    previousMessageRef.current = props.message
    previousMessageIdRef.current = currentMessageId
  }, [
    props.message,
    props.messageId,
    props.activeVariantIndex,
    discoPersistComments,
    setMessages
  ])

  // Disco Skills comment generation effect
  useEffect(() => {
    // Only trigger for bot messages that are complete
    if (
      unchangedDetachedReply ||
      !discoSkillsEnabled ||
      !props.isBot ||
      !isLastMessage ||
      props.isStreaming ||
      props.isProcessing ||
      !props.message?.trim() ||
      errorPayload ||
      (discoPersistComments && persistedSkillComment) ||
      skillCommentGeneratedRef.current ||
      isGeneratingSkillComment ||
      skillComment
    ) {
      return
    }

    // Check if a skill should trigger
    const triggerResult = attemptSkillTrigger(
      props.message,
      discoSkillsStats,
      discoTriggerProbability
    )

    if (!triggerResult) {
      skillCommentGeneratedRef.current = true
      return
    }

    const { skill, passed } = triggerResult

    // Prevent re-generation
    skillCommentGeneratedRef.current = true
    setIsGeneratingSkillComment(true)

    // Generate the skill comment via LLM
    const generateComment = async () => {
      try {
        const model = selectedModel || "gpt-4o-mini"
        const prompt = buildSkillPrompt(skill, props.message, passed)

        await tldwClient.initialize().catch(() => null)
        const response = await tldwClient.createChatCompletion({
          model,
          messages: [
            {
              role: "system",
              content:
                "You are a skill voice from Disco Elysium. Stay in character. Be concise (1-3 sentences max). Do not use quotation marks."
            },
            { role: "user", content: prompt }
          ],
          temperature: 0.9,
          max_tokens: 150
        })

        const data = await response.json()
        const commentText =
          data?.choices?.[0]?.message?.content?.trim() ||
          data?.content?.trim() ||
          ""

        if (commentText) {
          const comment = createSkillComment(
            skill,
            commentText,
            passed,
            props.messageId
          )
          setSkillComment(comment)
          if (discoPersistComments && props.messageId) {
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === props.messageId
                  ? { ...msg, discoSkillComment: comment }
                  : msg
              )
            )
            void updateMessageDiscoSkillComment(props.messageId, comment).catch(
              () => null
            )
          }
        }
      } catch (err) {
        console.error("Failed to generate disco skill comment:", err)
      } finally {
        setIsGeneratingSkillComment(false)
      }
    }

    generateComment()
  }, [
    unchangedDetachedReply,
    discoSkillsEnabled,
    discoSkillsStats,
    discoTriggerProbability,
    props.isBot,
    isLastMessage,
    props.isStreaming,
    props.isProcessing,
    props.message,
    props.messageId,
    errorPayload,
    selectedModel,
    isGeneratingSkillComment,
    discoPersistComments,
    persistedSkillComment,
    skillComment,
    setMessages
  ])

  const compareLabel = t("playground:composer.compareTag", "Compare")
  const compareSelectedLabel = t(
    "playground:composer.compareSelectedTag",
    "Compared"
  )
  const compareErrorLabel = t("playground:composer.error.label", "Error")
  const systemLabel = t("playground:systemPrompt", "System prompt")
  const messageRole = isSystemMessage
    ? "system"
    : props.isBot
      ? "assistant"
      : "user"
  const messageRoleLabel =
    messageRole === "system"
      ? t("message.role.system", "System")
      : messageRole === "assistant"
        ? t("message.role.assistant", "Assistant")
        : t("message.role.user", "User")
  const messageAriaLabel = t("message.ariaLabel", {
    defaultValue: "{{role}} message {{current}} of {{total}}",
    role: messageRoleLabel,
    current: props.currentMessageIndex + 1,
    total: props.totalMessages
  }) as string
  const useTranscriptHeadings =
    props.dynamicUISurface === "web-chat" || props.dynamicUISurface === "extension-sidepanel" ||
    props.dynamicUISurface === "workspace"
  const messageAuthor = props.isBot
    ? formatChatMessageAuthorName(resolvedModelName || props.name)
    : userDisplayName.trim() || t("common:you", "You")
  const TurnHeading = props.headingOffset ? "h3" : "h2"
  let transcriptHeading: string | undefined
  if (useTranscriptHeadings) {
    const speaker = isSystemMessage
      ? systemLabel
      : props.isBot
        ? t("playground:aria.replyFrom", "Reply from {{speaker}}", {
            speaker: messageAuthor || messageRoleLabel
          })
        : messageAuthor
    transcriptHeading = messageTimestamp
      ? t("playground:aria.turnWithTime", "{{speaker}}, {{time}}", {
          speaker,
          time: messageTimestamp
        })
      : speaker
  }

  const hasLocalAttachments =
    !props.isBot &&
    !props.serverChatId &&
    (Boolean(props.images?.some((img) => img.length > 0)) ||
      Boolean(props.documents && props.documents.length > 0))
  const editSaveDisabledReason =
    props.temporaryChat && !props.historyId && !props.serverChatId
      ? (t(
          "common:editMessage.temporary",
          "Temporary chats do not persist message edits. Copy your text or turn on History to edit saved messages."
        ) as string)
      : null
  const editSaveAndSubmitDisabledReason =
    editSaveDisabledReason ??
    (hasLocalAttachments
      ? (t(
          "common:editMessage.localAttachmentsResendUnsupported",
          "Save & Submit is unavailable for local messages with attachments. Use Save or send a new message."
        ) as string)
      : null)

  if (renderUserBubble) {
    return (
      <PlaygroundUserMessageBubble
        key={messageKey}
        {...props}
        saveDisabledReason={editSaveDisabledReason}
        saveAndSubmitDisabledReason={editSaveAndSubmitDisabledReason}
        savedOriginals={<SavedChatFiles chatId={props.serverChatId} messageId={props.serverMessageId} supplied={props.savedChatFiles} scope={props.scope}/>}
        transcriptHeading={transcriptHeading}
        editMode={editMode}
        onEditModeChange={setEditMode}
        role={resolvedRole}
        ariaLabel={messageAriaLabel}
        onDelete={props.onDeleteMessage ? handleDelete : undefined}
        variants={props.variants}
        activeVariantIndex={resolvedVariantIndex}
        onSwipePrev={props.onSwipePrev}
        onSwipeNext={props.onSwipeNext}
        onRewindToHere={props.onRewindToHere}
      />
    )
  }

  const hasSources = props.isBot && Boolean(props?.sources?.length)
  const messageSpacing = isWebChat
    ? `gap-2 px-4 pt-3 ${hasSources ? "pb-4" : "pb-2.5"}`
    : isProMode
      ? `gap-2 px-4 pt-3 ${hasSources ? "pb-4" : "pb-2.5"}`
      : `gap-1.5 px-3 pt-2 ${hasSources ? "pb-3" : "pb-2"}`
  const messageCardClass = isSystemMessage
    ? props.messageView
      ? `flex max-w-full flex-col rounded-xl border border-dashed border-warn/30 bg-warn/10 ${messageSpacing}`
      : `flex max-w-[calc(100%-1.75rem)] flex-col rounded-2xl border border-dashed border-warn/30 bg-warn/10 shadow-sm ${messageSpacing}`
    : props.messageView === "transcript"
      ? props.isBot
        ? "flex max-w-full flex-col gap-3 py-2 text-text"
        : "flex max-w-full flex-col gap-2 rounded-xl border border-border px-4 py-3"
      : props.messageView === "research"
        ? "flex max-w-full flex-col gap-2 border-b border-border/70 pb-4 pt-2"
        : props.messageView === "conversation"
          ? `flex ${props.isBot ? "max-w-full" : "max-w-[85%] self-end"} flex-col rounded-2xl border border-border ${messageSpacing}`
          : props.isBot
            ? `flex max-w-[calc(100%-1.75rem)] flex-col rounded-2xl border border-border/50 shadow-sm border-l-2 border-l-primary/20 ${messageSpacing}`
            : `flex max-w-[calc(100%-1.75rem)] flex-col rounded-2xl border border-border/50 shadow-sm ${messageSpacing}`
  const messageCardStyle = isSystemMessage || props.messageView === "research" || (props.messageView === "transcript" && props.isBot)
    ? undefined
    : ({
        backgroundColor: `rgb(var(${
          props.isBot ? "--color-surface" : "--color-surface2"
        }) / ${CHAT_MESSAGE_OPACITY_ALPHA})`,
        ...(props.isBot ? null : USER_TURN_TINT_STYLE)
      } as React.CSSProperties)
  const chatCharacterImageOpacityStyle = {
    opacity: CHAT_CHARACTER_IMAGE_OPACITY_ALPHA
  } as React.CSSProperties
  const portraitPanel = shouldShowPortrait ? (
    <button
      type="button"
      onClick={() => setIsAvatarPreviewOpen(true)}
      className="relative hidden h-40 w-28 shrink-0 overflow-hidden rounded-lg border border-border/60 bg-surface/30 shadow-sm transition hover:brightness-110 focus:outline-none focus:ring-2 focus:ring-focus sm:block md:h-52 md:w-36"
      aria-label={t("playground:previewCharacterAvatar", {
        defaultValue: "Preview character avatar"
      }) as string}
    >
      <VisualIdentityImage
        assetUrl={portraitImage}
        previewUrl={isUsingVisualCharacterAvatar ? props.visualPreviewUrl : null}
        isAnimated={isUsingVisualCharacterAvatar && Boolean(props.visualIsAnimated)}
        alt={
          props.isBot
            ? resolvedModelName || props.name
            : userDisplayName.trim() || t("common:you", "You")
        }
        className="h-full w-full object-cover"
        loading="lazy"
        style={chatCharacterImageOpacityStyle}
      />
      <span className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/35 via-transparent to-transparent" />
    </button>
  ) : null
  const avatarColumn = shouldShowAvatarColumn ? (
    <div className={`w-8 flex flex-col relative ${avatarColumnAlignmentClass}`}>
      {props.isBot ? (
        !resolvedModelImage ? (
          <div className="relative h-7 w-7 p-1 rounded-sm text-white flex items-center justify-center  text-opacity-100">
            <div className="absolute h-8 w-8 rounded-full bg-gradient-to-r from-green-300 to-purple-400"></div>
          </div>
        ) : shouldPreviewAvatar ? (
          <button
            type="button"
            onClick={() => setIsAvatarPreviewOpen(true)}
            className={`${borderRadius.full} focus:outline-none focus:ring-2 focus:ring-focus`}
            aria-label={t("playground:previewCharacterAvatar", {
              defaultValue: "Preview character avatar"
            }) as string}
          >
            <Avatar
              src={resolvedModelImage}
              alt={resolvedModelName || props.name}
              className="size-8"
              style={chatCharacterImageOpacityStyle}
            />
          </button>
        ) : (
          <Avatar
            src={resolvedModelImage}
            alt={resolvedModelName || props.name}
            className="size-8"
            style={chatCharacterImageOpacityStyle}
          />
        )
      ) : isSystemMessage ? (
        <div className="relative h-7 w-7 p-1 rounded-sm text-warn flex items-center justify-center text-opacity-100">
          <div className="absolute h-8 w-8 rounded-full border border-warn/40 bg-warn/10"></div>
        </div>
      ) : !userAvatarNode ? (
        <div className="relative h-7 w-7 p-1 rounded-sm text-white flex items-center justify-center  text-opacity-100">
          <div className="absolute h-8 w-8 rounded-full from-primary/60 to-primary bg-gradient-to-r"></div>
        </div>
      ) : (
        userAvatarNode
      )}
    </div>
  ) : null
  const replyModelLabel = messageRole === "assistant"
    ? formatChatMessageAuthorName(resolvedResponseModel)
    : ""
  const articleAriaLabel = replyModelLabel &&
    replyModelLabel.toLowerCase() !== "unknown" &&
    !isAutoModelId(replyModelLabel)
    ? t("playground:replyModelAriaLabel", "{{message}}, model {{model}}", {
        message: messageAriaLabel,
        model: replyModelLabel
      })
    : messageAriaLabel

  return (
    <article
      ref={articleRef}
      data-testid="chat-message"
      data-message-view={props.messageView}
      data-role={messageRole}
      data-message-type={props.message_type}
      data-index={props.currentMessageIndex}
      data-message-id={props.messageId}
      data-server-message-id={props.serverMessageId}
      data-search-match={props.searchMatch || undefined}
      aria-label={articleAriaLabel}
      aria-busy={responseStreaming && props.isBot && isLastMessage ? true : undefined}
      data-transcript-message={useTranscriptHeadings ? "" : undefined}
      tabIndex={hasMessageKeyboardShortcuts ? 0 : useTranscriptHeadings ? -1 : undefined}
      onKeyDown={hasMessageKeyboardShortcuts ? handleMessageShortcut : undefined}
      className={`group relative flex w-full max-w-5xl flex-col items-end justify-center text-text ${
        props.messageView === "transcript"
          ? "pb-6 px-2 md:px-4"
          : props.messageView === "research"
            ? "pb-3 md:px-5"
            : props.messageView === "conversation"
              ? "pb-2.5 md:px-4"
              : isProMode
                ? "pb-3 md:px-5"
                : "pb-2 md:px-4"
      } ${props.messageView ? "[&_[data-source-feedback]]:flex-wrap [&_[data-source-feedback]_button]:min-h-11 [&_[data-source-feedback]_button]:min-w-11 [&_[data-source-feedback]_button]:text-xs [&_[data-source-feedback]_summary]:min-h-11" : ""} ${checkWideMode ? "max-w-none" : ""} ${
        props.searchMatch === "active"
          ? "rounded-lg ring-2 ring-primary/60 ring-offset-2 ring-offset-bg"
          : props.searchMatch === "match"
            ? "rounded-lg ring-1 ring-primary/35 ring-offset-1 ring-offset-bg"
            : ""
      }`}>
      {transcriptHeading && <TurnHeading className="sr-only">{transcriptHeading}</TurnHeading>}
      <SavedChatFiles chatId={props.serverChatId} messageId={props.serverMessageId} supplied={props.savedChatFiles} scope={props.scope}/>
      {/* "Generating..." indicator while streaming on the latest assistant message */}
      {isActiveResponse && !props.message && (
        <div className="flex self-start items-center gap-2 px-4 py-2 text-xs text-text-muted">
          <span className="inline-flex gap-0.5">
            <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-text-muted [animation-delay:0ms]" />
            <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-text-muted [animation-delay:150ms]" />
            <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-text-muted [animation-delay:300ms]" />
          </span>
          {t("playground:status.generating", "Generating...")}
        </div>
      )}
      {/* Inline stop button while streaming on the latest assistant message */}
      {isActiveResponse && props.onStopStreaming && (
        <div className="absolute right-2 top-0 z-10">
          <Tooltip title={t("playground:tooltip.stopStreaming") as string}>
            <button
              type="button"
              onClick={props.onStopStreaming}
              data-testid="chat-message-stop-streaming"
              title={t("playground:composer.stopStreaming") as string}
              className="rounded-lg border border-border bg-surface/70 p-1 text-text backdrop-blur hover:bg-surface">
              <StopCircleIcon className="w-5 h-5" />
              <span className="sr-only">{t("playground:composer.stopStreaming")}</span>
            </button>
          </Tooltip>
        </div>
      )}
      {/* <div className="text-base md:max-w-2xl lg:max-w-xl xl:max-w-3xl flex lg:px-0 m-auto w-full"> */}
      <div
        className={`flex flex-row m-auto w-full ${
          isWebChat
            ? props.messageView === "research"
              ? "gap-4 md:gap-6 my-2"
              : "gap-3 md:gap-4 my-1.5"
            : isProMode
              ? "gap-4 md:gap-6 my-2"
              : "gap-3 md:gap-4 my-1.5"
        }`}>
        {portraitSide === "left" ? portraitPanel : null}
        {portraitSide === "left" ? avatarColumn : null}
        <div className={`flex min-w-0 flex-1 flex-col gap-2 ${props.messageView === "transcript" && !checkWideMode ? "max-w-[72ch]" : ""}`}>
          <div className={messageCardClass} style={messageCardStyle}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                {isSystemMessage ? (
                  <span className="inline-flex items-center rounded-full border border-warn/40 bg-warn/10 px-2 py-0.5 text-xs font-medium text-warn">
                    {systemLabel}
                  </span>
                ) : (
                  <span className="text-caption font-semibold text-text">
                    {messageAuthor}
                  </span>
                )}
                {messageTimestamp && (
                  <span className="text-xs text-text-muted">
                    • {messageTimestamp}
                  </span>
                )}
                {props.isBot && !isSystemMessage && resolvedResponseModel && (
                  <span
                    data-testid="message-model-badge"
                    className="inline-flex items-center rounded-full border border-border bg-surface2 px-1.5 py-0.5 text-caption font-medium text-text-muted"
                    title={
                      savedGeneration?.provider && savedGeneration?.model
                        ? `${savedGeneration.provider} · ${resolvedResponseModel}`
                        : resolvedResponseModel
                    }>
                    {resolvedResponseModel}
                  </span>
                )}
                {props.isBot && !isSystemMessage && showMoodBadge && moodBadgeLabel && (
                  <span
                    data-testid="message-mood-indicator"
                    className="inline-flex items-center gap-1 rounded-full border border-accent/40 bg-accent/10 px-2 py-0.5 text-xs font-medium text-accent"
                  >
                    <Smile className="h-3 w-3" aria-hidden="true" />
                    <span>{moodBadgeLabel}</span>
                  </span>
                )}
                {props?.message_type && (
                  <Tag
                    className="!m-0"
                    color={tagColors[props?.message_type] || "default"}>
                    {t(`copilot.${props?.message_type}`)}
                  </Tag>
                )}
                {props.isBot && props.message_type === "compare:reply" && (
                  <div className="flex items-center gap-2">
                    {props.compareSelectable && props.onToggleCompareSelect ? (
                      <button
                        type="button"
                        onClick={props.onToggleCompareSelect}
                        aria-label={
                          props.compareSelected
                            ? compareSelectedLabel
                            : compareLabel
                        }
                        aria-pressed={props.compareSelected}
                        title={
                          props.compareSelected
                            ? compareSelectedLabel
                            : compareLabel
                        }
                        className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium border transition ${
                          props.compareSelected
                            ? "bg-primary text-primary-foreground border-primary"
                            : "bg-primary/10 text-primary border-primary/30"
                        }`}
                      >
                        {props.compareSelected && (
                          <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                        )}
                        {props.compareSelected
                          ? compareSelectedLabel
                          : compareLabel}
                      </button>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full bg-primary/10 px-2 py-1 text-xs font-medium text-primary">
                        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                        {compareLabel}
                      </span>
                    )}
                    {props.compareError && (
                      <div
                        aria-label={compareErrorLabel}
                        className="flex flex-wrap items-center gap-2 rounded-lg border border-danger/30 bg-danger/5 [overflow-wrap:anywhere] px-3 py-2">
                        <AlertTriangle className="h-4 w-4 flex-shrink-0 text-danger" aria-hidden="true" />
                        <div className="min-w-0 flex-1">
                          <p className="text-xs font-medium text-danger">
                            {t("playground:compareErrorTitle", "Response failed")}
                          </p>
                          {props.compareErrorModelLabel && (
                            <p className="text-caption text-text-muted">
                              {props.compareErrorModelLabel}
                            </p>
                          )}
                        </div>
                        {props.onCompareRetry && (
                          <button
                            type="button"
                            onClick={props.onCompareRetry}
                            className={`${variantActionClass} border-danger/30 px-2 py-0.5 text-danger hover:bg-danger/10`}
                          >
                            {t("playground:compareRetry", "Retry")}
                          </button>
                        )}
                      </div>
                    )}
                    {props.compareChosen && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-success/10 px-2 py-1 text-xs font-medium text-success">
                        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                        {t(
                          "playground:composer.compareChosenLabel",
                          "Chosen"
                        )}
                      </span>
                    )}
                  </div>
                )}
              </div>
            </div>

          {/* Unified loading status indicator */}
          {shouldShowLoadingStatus && (
            <LoadingStatus
              isProcessing={responseProcessing}
              isStreaming={responseStreaming}
              isSearchingInternet={props.isSearchingInternet}
              isEmbedding={props.isEmbedding}
              actionInfo={props.actionInfo}
              modelLabel={
                props.isBot
                  ? formatChatMessageAuthorName(resolvedModelName || props?.name)
                  : undefined
              }
              replyStarted={props.message.replace(/▋$/, "").trim().length > 0}
            />
          )}
          {showUsageMetadata && (
            <div className="text-xs text-text-muted tabular-nums">
              {savedUsage ? (
                [
                  savedUsage.prompt_tokens === undefined
                    ? null
                    : `${savedUsage.prompt_tokens} ${t("playground:tokens.prompt", "prompt")}`,
                  savedUsage.completion_tokens === undefined
                    ? null
                    : `${savedUsage.completion_tokens} ${t("playground:tokens.completion", "completion")}`,
                  savedUsage.total_tokens === undefined
                    ? null
                    : `${savedUsage.total_tokens} ${t("playground:tokens.total", "tokens")}`
                ]
                  .filter(Boolean)
                  .join(" · ")
              ) : (
                <>
                  {messageUsage.promptTokens}{" "}
                  {t("playground:tokens.prompt", "prompt")} +{" "}
                  {messageUsage.completionTokens}{" "}
                  {t("playground:tokens.completion", "completion")} ={" "}
                  {messageUsage.totalTokens} {t("playground:tokens.total", "tokens")}
                </>
              )}
              {messageCostUsd != null && <> • {formatCost(messageCostUsd)}</>}
            </div>
          )}
          {props.isBot && !isSystemMessage && fallbackAudit && (
            <Tooltip
              title={
                fallbackAudit.fallbackApplied && fallbackAudit.requestedTarget && fallbackAudit.resolvedTarget
                  ? String(t("playground:routing.fallbackTooltip",
                      "Requested: {{requested}}. Fell back to: {{resolved}}",
                      {
                        requested: fallbackAudit.requestedTarget,
                        resolved: fallbackAudit.resolvedTarget
                      } as any)
                    )
                  : undefined
              }
            >
              <div
                data-testid="message-fallback-audit"
                className="text-caption text-text-muted"
              >
                {fallbackAudit.resolvedTarget && (
                  <span>
                    {String(t("playground:routing.using", "Using: {{target}}", {
                      target: fallbackAudit.resolvedTarget
                    } as any))}
                  </span>
                )}
                {!fallbackAudit.resolvedTarget && fallbackAuditPolicyLabel}
                {!fallbackAudit.resolvedTarget && fallbackAuditPathLabel ? ` • ${fallbackAuditPathLabel}` : ""}
                {fallbackAudit.fallbackApplied && fallbackAudit.resolvedTarget && (
                  <span className="ml-1 text-warn">
                    ({t("playground:routing.fellBack", "fallback")})
                  </span>
                )}
                {typeof fallbackAudit.attempts === "number" &&
                fallbackAudit.attempts > 1
                  ? ` • ${t("playground:routing.attempts", "{{count}} attempts", {
                      count: fallbackAudit.attempts
                    } as any)}`
                  : ""}
                {fallbackAudit.reason ? ` • ${fallbackAudit.reason}` : ""}
              </div>
            </Tooltip>
          )}
          {isImageGenerationAssistantEvent && imageGenerationEventSummary && (
            <div
              data-testid="playground-image-event-card"
              className="min-w-0 rounded-lg border border-primary/25 bg-primary/5 px-3 py-2 text-caption text-text [overflow-wrap:anywhere]"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-primaryStrong">
                  {t(
                    "playground:imageGeneration.eventTitle",
                    "Image artifact event"
                  )}
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  {imageGenerationEventSummary.sourceLabel && (
                    <span className="rounded-full border border-primary/30 bg-surface px-2 py-0.5 text-caption text-primaryStrong">
                      {imageGenerationEventSummary.sourceLabel}
                    </span>
                  )}
                  {imageGenerationEventSummary.syncLabel && (
                    <span
                      className={`rounded-full border px-2 py-0.5 text-caption ${
                        imageGenerationEventSummary.syncStatus === "failed"
                          ? "border-danger/40 bg-danger/10 text-danger"
                          : imageGenerationEventSummary.syncStatus === "synced"
                            ? "border-success/40 bg-success/10 text-success"
                            : "border-primary/30 bg-surface text-primaryStrong"
                      }`}
                    >
                      {imageGenerationEventSummary.syncLabel}
                    </span>
                  )}
                </div>
              </div>
              <p
                data-testid="playground-image-event-prompt"
                className="mt-2 whitespace-pre-wrap text-sm text-text"
              >
                {imageGenerationEventSummary.prompt}
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {imageGenerationEventSummary.chips.map((chip, index) => (
                  <span
                    key={`img-event-chip-${index}-${chip}`}
                    className="rounded-full border border-border/70 bg-surface px-2 py-0.5 text-caption text-text-muted"
                  >
                    {chip}
                  </span>
                ))}
              </div>
              {imageGenerationEventSummary.refineLabel && (
                <div className="mt-2 text-caption text-text-muted">
                  {imageGenerationEventSummary.refineLabel}
                </div>
              )}
              {imageVariantEntries.length > 1 && (
                <div
                  data-testid="playground-image-variant-strip"
                  className="mt-3 rounded-md border border-border/70 bg-surface/50 p-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-caption">
                    <span className="font-medium text-text-muted">
                      {String(
                        t(
                          "playground:imageGeneration.eventVariants",
                          "Variants {{current}}/{{total}}",
                          {
                            current: resolvedVariantIndex + 1,
                            total: imageVariantEntries.length
                          } as any
                        )
                      )}
                    </span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {props.onKeepImageVariant && (
                        <button
                          type="button"
                          data-testid="playground-image-variant-keep-active"
                          className={`${variantActionClass} border-primary bg-surface px-2 py-0.5 font-medium text-primary hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-surface`}
                          onClick={() =>
                            props.onKeepImageVariant?.({
                              messageId: props.messageId,
                              variantIndex: resolvedVariantIndex
                            })
                          }
                        >
                          {t(
                            "playground:imageGeneration.keepActiveVariant",
                            "Keep active"
                          )}
                        </button>
                      )}
                      {props.onDeleteAllImageVariants && (
                        <button
                          type="button"
                          data-testid="playground-image-variant-delete-all"
                          className={`${variantActionClass} border-danger/35 bg-danger/10 px-2 py-0.5 font-medium text-danger hover:bg-danger/15`}
                          onClick={() =>
                            props.onDeleteAllImageVariants?.({
                              messageId: props.messageId
                            })
                          }
                        >
                          {t("playground:imageGeneration.deleteAllVariants", "Delete all")}
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="mt-2 flex flex-wrap items-start gap-2">
                    {imageVariantEntries.map((entry) => {
                      const isActive = entry.index === resolvedVariantIndex
                      const isCompared = compareVariantIndex === entry.index
                      return (
                        <div
                          key={`image-variant-${entry.index}`}
                          className={`max-w-full rounded-lg border p-1 ${
                            isActive
                              ? "border-primary/60 bg-primary/10"
                              : "border-border/70 bg-surface"
                          }`}
                        >
                          <button
                            type="button"
                            data-testid={`playground-image-variant-select-${entry.index}`}
                            aria-pressed={isActive}
                            className="flex flex-col items-center gap-1"
                            onClick={() =>
                              props.onSelectImageVariant?.({
                                messageId: props.messageId,
                                variantIndex: entry.index
                              })
                            }
                          >
                            <img
                              src={entry.preview}
                              alt={t(
                                "playground:imageGeneration.variantPreview",
                                "Variant {{index}} preview",
                                { index: entry.index + 1 } as any
                              ) as string}
                              className="h-12 w-12 rounded object-cover"
                              loading="lazy"
                            />
                            <span className="text-caption text-text-muted">
                              {String(
                                t("playground:imageGeneration.variantLabel", "V{{index}}", {
                                  index: entry.index + 1
                                } as any)
                              )}
                            </span>
                          </button>
                          <div className="mt-1 flex flex-wrap items-center justify-center gap-1">
                            {!isActive && (
                              <button
                                type="button"
                                data-testid={`playground-image-variant-compare-${entry.index}`}
                                aria-expanded={isCompared}
                                className={`${variantActionClass} border-border px-1.5 py-0.5 text-text-muted hover:bg-surface2`}
                                onClick={() =>
                                  setCompareVariantIndex((prev) =>
                                    prev === entry.index ? null : entry.index
                                  )
                                }
                              >
                                {isCompared
                                  ? t(
                                      "playground:imageGeneration.hideCompareVariant",
                                      "Hide compare"
                                    )
                                  : t(
                                      "playground:imageGeneration.compareVariant",
                                      "Compare"
                                    )}
                              </button>
                            )}
                            {props.onDeleteImageVariant && (
                              <button
                                type="button"
                                data-testid={`playground-image-variant-delete-${entry.index}`}
                                className={`${variantActionClass} border-danger/35 px-1.5 py-0.5 text-danger hover:bg-danger/10`}
                                onClick={() =>
                                  props.onDeleteImageVariant?.({
                                    messageId: props.messageId,
                                    variantIndex: entry.index
                                  })
                                }
                              >
                                {t("common:delete", "Delete")}
                              </button>
                            )}
                          </div>
                        </div>
                      )
                    })}
                  </div>

                  {activeVariantPreview && compareVariantPreview && (
                    <div
                      data-testid="playground-image-variant-compare-preview"
                      className="mt-2 grid gap-2 sm:grid-cols-2"
                    >
                      <div className="rounded border border-border/70 bg-surface p-2">
                        <p className="mb-1 text-label font-medium uppercase tracking-wide text-text-muted">
                          {t("playground:imageGeneration.activeVariant", "Active")}
                        </p>
                        <img
                          src={activeVariantPreview.preview}
                          alt={t(
                            "playground:imageGeneration.activeVariant",
                            "Active"
                          ) as string}
                          className="h-28 w-full rounded object-cover"
                          loading="lazy"
                        />
                      </div>
                      <div className="rounded border border-border/70 bg-surface p-2">
                        <p className="mb-1 text-label font-medium uppercase tracking-wide text-text-muted">
                          {t("playground:imageGeneration.compareVariant", "Compare")}
                        </p>
                        <img
                          src={compareVariantPreview.preview}
                          alt={t(
                            "playground:imageGeneration.compareVariant",
                            "Compare"
                          ) as string}
                          className="h-28 w-full rounded object-cover"
                          loading="lazy"
                        />
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
          <div
            className="flex flex-grow flex-col"
            data-message-body={!editMode ? "true" : undefined}
            data-message-id={props.messageId}
            data-server-message-id={props.serverMessageId ?? undefined}
            data-message-role={resolvedRole}
          >
            {!editMode ? (
              props.isBot ? (
                errorPayload ? (
                  <ErrorBubble
                    payload={errorPayload}
                    toggleLabels={{
                      show: t(
                        "error.showDetails",
                        "Show technical details"
                      ) as string,
                      hide: t(
                        "error.hideDetails",
                        "Hide technical details"
                      ) as string
                    }}
                    recoveryActions={errorRecoveryActions}
                  />
                ) : shouldRenderStreamingPlainText && !isReasoningStarted(props.message) ? (
                  <p
                    data-testid="playground-streaming-plain-text"
                    className={`text-text-muted whitespace-pre-wrap ${assistantTextClass}`}
                  >
                    {props.message}
                  </p>
                ) : !responseStreaming && dynamicUIEnvelope ? (
                  props.messageId ? (
                    <DynamicMessageRenderer
                      envelope={dynamicUIEnvelope}
                      sourceMessageId={props.messageId}
                      sourceText={dynamicUIEnvelope.source}
                      surface={resolvedDynamicUISurface}
                      onAction={props.onDynamicUIAction}
                    />
                  ) : (
                    <DynamicUISourceFallback
                      source={dynamicUIEnvelope.source}
                      surface={resolvedDynamicUISurface}
                      error="Dynamic UI actions require a saved assistant message id."
                    />
                  )
                ) : showEmptyAssistantResponse ? (
                  <EmptyAssistantResponseNotice
                    summary={
                      t(
                        "playground:errorRecovery.emptyResponseSummary",
                        "No response text was returned."
                      ) as string
                    }
                    detail={
                      t(
                        "playground:errorRecovery.emptyResponseDetail",
                        "The request completed, but the assistant did not return visible content."
                      ) as string
                    }
                    recoveryActions={hasSavedGenerationStatus ? [] : emptyResponseRecoveryActions}
                  />
                ) : renderGreetingMarkdown ? (
                  <React.Suspense
                    fallback={
                      <p
                        className={`text-text-muted ${assistantTextClass}`}>
                        {t("loading.content")}
                      </p>
                    }>
                    <Markdown
                      message={replaceUserDisplayNamePlaceholders(props.message, userDisplayName, shouldUseCharacterIdentity ? props.characterIdentity?.name ?? "" : "")}
                      nestHeadings={useTranscriptHeadings}
                      className={`${MARKDOWN_BASE_CLASSES} ${assistantTextClass}`}
                      searchQuery={props.searchQuery}
                      headingOffset={props.headingOffset}
                      variant="compact"
                      artifactContextId={`${mermaidArtifactBaseContextId}-greeting`}
                      enableMermaidArtifactActions={enableAssistantMermaidDiagrams}
                      enableMermaidDiagrams={enableAssistantMermaidDiagrams}
                    />
                  </React.Suspense>
                ) : (
                  <>
                    {parseReasoning(props.message).map((e, i) => {
                      if (e.type === "reasoning") {
                        const reasoning = (
                          <ReasoningBlock
                            key={`reasoning-${i}`}
                            content={e.content}
                            nestHeadings={useTranscriptHeadings}
                            isStreaming={responseStreaming}
                            reasoningRunning={e.reasoning_running}
                            openReasoning={props.openReasoning}
                            reasoningTimeTaken={props.reasoningTimeTaken}
                            assistantTextClass={assistantTextClass}
                            markdownBaseClasses={MARKDOWN_BASE_CLASSES}
                            searchQuery={props.searchQuery}
                            t={t}
                            enableMermaidDiagrams={enableAssistantMermaidDiagrams}
                            onEdit={e.range && canEditReasoning
                              ? () => setReasoningEditIndex(i)
                              : undefined}
                            editor={e.range && reasoningEditIndex === i ? (
                              <EditMessageForm
                                key={messageKey}
                                value={props.message}
                                reasoningRange={e.range}
                                onSumbit={props.onEditFormSubmit}
                                onClose={() => setReasoningEditIndex(null)}
                                isBot
                              />
                            ) : undefined}
                          />
                        )
                        return props.headingOffset ? (
                          <React.Suspense key={`reasoning-${i}`} fallback={<p>{t("reasoning.loading")}</p>}>
                            <MarkdownHeadingScope value={props.headingOffset}>
                              {reasoning}
                            </MarkdownHeadingScope>
                          </React.Suspense>
                        ) : reasoning
                      }

                      if (shouldRenderStreamingPlainText) {
                        return (
                          <p
                            key={`message-${i}`}
                            data-testid="playground-streaming-plain-text"
                            className={`text-text-muted whitespace-pre-wrap ${assistantTextClass}`}
                          >
                            {e.content}
                          </p>
                        )
                      }

                      return (
                        <React.Suspense
                          key={`message-${i}`}
                          fallback={
                            <p
                              className={`text-text-muted ${assistantTextClass}`}>
                              {t("loading.content")}
                            </p>
                          }>
                          <Markdown
                            message={e.content}
                            nestHeadings={useTranscriptHeadings}
                            className={`${MARKDOWN_BASE_CLASSES} ${assistantTextClass}`}
                            searchQuery={props.searchQuery}
                            headingOffset={props.headingOffset}
                            codeBlockVariant="github"
                            artifactContextId={`${mermaidArtifactBaseContextId}-segment-${i}`}
                            enableMermaidArtifactActions={enableAssistantMermaidDiagrams}
                            enableMermaidDiagrams={enableAssistantMermaidDiagrams}
                          />
                        </React.Suspense>
                      )
                    })}
                  </>
                )
              ) : (
                <p
                  className={`prose max-w-none dark:prose-invert whitespace-pre-line prose-p:leading-relaxed prose-pre:p-0 dark:prose-dark ${chatTextClass} ${
                    props.message_type &&
                    "italic text-text-muted"
                  }
                  `}>
                  {highlightedMessage}
                </p>
              )
            ) : (
              <EditMessageForm
                key={messageKey}
                value={props.message}
                onSumbit={props.onEditFormSubmit}
                onClose={() => setEditMode(false)}
                isBot={props.isBot}
                saveDisabledReason={editSaveDisabledReason}
                saveAndSubmitDisabledReason={editSaveAndSubmitDisabledReason}
              />
            )}
          </div>
          {!props.isBot && !editMode && props.metadataExtra?.documentProcessing && (
            <DocumentProcessingTurn
              metadata={props.metadataExtra.documentProcessing}
            />
          )}
          {/* images if available */}
          {props.images &&
            props.images.filter((img) => img.length > 0).length > 0 && (
              <div className="mt-2 flex flex-wrap gap-3">
                {props.images
                  .filter((image) => image.length > 0)
                  .map((image, index) => (
                    <div key={index} className="group relative">
                      <ChatAttachmentImage
                        src={image}
                        className="rounded-md relative"
                      />
                      {showInlineImageActions && (
                        <div className="pointer-events-none absolute right-2 top-2 flex items-center gap-1 rounded-full border border-border/70 bg-surface/90 px-1 py-1 opacity-0 shadow-sm transition group-hover:opacity-100 group-focus-within:opacity-100">
                          {canRegenerateImage && (
                            <button
                              type="button"
                              className="pointer-events-auto inline-flex h-7 w-7 items-center justify-center rounded-lg text-text-muted transition hover:bg-surface2 hover:text-text"
                              aria-label={t(
                                "playground:imageGeneration.regenerateImage",
                                "Regenerate image"
                              ) as string}
                              title={t(
                                "playground:imageGeneration.regenerateImage",
                                "Regenerate image"
                              ) as string}
                              onClick={() => {
                                void props.onRegenerateImage?.({
                                  messageId: props.messageId,
                                  imageIndex: index,
                                  imageUrl: image,
                                  request: imageGenerationMetadata?.request ?? null
                                })
                              }}
                            >
                              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                            </button>
                          )}
                          {props.onDeleteImage && (
                            <button
                              type="button"
                              className="pointer-events-auto inline-flex h-7 w-7 items-center justify-center rounded-lg text-text-muted transition hover:bg-danger/10 hover:text-danger"
                              aria-label={t(
                                "playground:imageGeneration.deleteImage",
                                "Delete image"
                              ) as string}
                              title={t(
                                "playground:imageGeneration.deleteImage",
                                "Delete image"
                              ) as string}
                              onClick={() => {
                                props.onDeleteImage?.({
                                  messageId: props.messageId,
                                  imageIndex: index,
                                  imageUrl: image
                                })
                              }}
                            >
                              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                  ))}
              </div>
            )}

          {savedPartialCopy && !errorPayload && (
            <EmptyAssistantResponseNotice
              summary={
                t(
                  `playground:errorRecovery.${savedPartialCopy[0]}`,
                  savedPartialCopy[1]
                ) as string
              }
              detail={
                t(
                  `playground:errorRecovery.${savedPartialCopy[2]}`,
                  savedPartialCopy[3]
                ) as string
              }
              recoveryActions={outputLimitRecoveryActions}
            />
          )}
          {showPartialSaveMarker && (
            <div
              role="status"
              aria-live="polite"
              title={streamTransportInterruptionReason || undefined}
              className="inline-flex items-center rounded-md border border-border/60 bg-surface px-2 py-1 text-caption font-medium text-text-muted">
              {t(
                "playground:errorRecovery.partialSavedMarker",
                "Connection dropped. Partial response saved."
              )}
            </div>
          )}
          {interruptedGeneration && !errorPayload && (
            <div
              role="status"
              aria-live="polite"
              className="rounded-md border border-warn/30 bg-warn/10 p-2 text-xs text-warn">
              <p className="font-medium">
                <span
                  data-interruption-label
                  className="mr-1.5 inline-flex items-center rounded border border-warn/40 px-1.5 py-0.5 text-caption font-semibold">
                  {stoppedGeneration
                    ? t("playground:errorRecovery.stoppedLabel", "Stopped")
                    : t("playground:errorRecovery.interruptedLabel", "Interrupted")}
                </span>
                {stoppedGeneration
                  ? t(
                      "playground:errorRecovery.stoppedSummary",
                      "You stopped this reply. What it wrote so far is kept."
                    )
                  : t(
                      "playground:errorRecovery.interruptedSummary",
                      "Generation was interrupted. Any text received is kept."
                    )}
              </p>
              {interruptionReason && !stoppedGeneration && (
                <p className="mt-1 opacity-90">{interruptionReason}</p>
              )}
              {!stoppedGeneration && typeof props.generationInfo?.failedProvider === "string" && (
                <ChatProviderEndpoint provider={props.generationInfo.failedProvider} />
              )}
              {interruptionRecoveryActions.length > 0 && (
                <div className="mt-2 flex flex-wrap items-center gap-1.5">
                  {interruptionRecoveryActions.map((action) => (
                    <RecoveryActionButton
                      key={action.id}
                      action={action}
                      className={warningActionClass}
                    />
                  ))}
                </div>
              )}
            </div>
          )}
          {(showUseInChat || showFollowUp || researchActions?.primaryLink) && (
            <div className="mt-3 flex">
              <div className="flex items-center gap-2">
                {researchActions?.reasonLabel && (
                  <span className="text-sm text-text-subtle">
                    {researchActions.reasonLabel}
                  </span>
                )}
                {researchActions?.primaryLink && (
                  <a
                    href={researchActions.primaryLink.href}
                    className="rounded-full border border-border/70 bg-surface px-3 py-1 text-sm font-medium text-primary transition hover:border-primary/50 hover:text-primary"
                  >
                    {researchActions.primaryLink.label}
                  </a>
                )}
                {showUseInChat && (
                  <button
                    type="button"
                    className="rounded-lg border border-border/70 bg-surface px-3 py-1 text-sm font-medium text-text transition hover:border-primary/50 hover:text-primary"
                    onClick={researchActions?.onUseInChat}
                  >
                    Use in Chat
                  </button>
                )}
                {showFollowUp && (
                  <button
                    type="button"
                    className="rounded-lg border border-border/70 bg-surface px-3 py-1 text-sm font-medium text-text transition hover:border-primary/50 hover:text-primary"
                    onClick={researchActions?.onFollowUp}
                  >
                    Follow up
                  </button>
                )}
              </div>
            </div>
          )}

          {showInlineActions && (
            <MessageActionsBar
              messageView={props.messageView}
              t={t}
              isProMode={
                isWebChat
                  ? props.messageView === "research" || developerToolsEnabled
                  : isProMode
              }
              isBot={props.isBot}
              showVariantPager={showVariantPager}
              resolvedVariantIndex={resolvedVariantIndex}
              variantCount={variantCount}
              canSwipePrev={canSwipePrev}
              canSwipeNext={canSwipeNext}
              onSwipePrev={props.onSwipePrev}
              onSwipeNext={props.onSwipeNext}
              actionRowVisibility={actionRowVisibility}
              isTtsEnabled={props.isTTSEnabled}
              ttsDisabledReason={ttsDisabledReason}
              ttsActionDisabled={ttsActionDisabled}
              isSpeaking={isSpeaking}
              onToggleTts={handleToggleTts}
              hideCopy={props.hideCopy}
              copyPressed={copyFeedback.copied}
              copyFailed={copyFeedback.failed}
              copyAttempt={copyFeedback.attempt}
              onCopy={handleCopy}
              canReply={canReply}
              onReply={handleReply}
              canSaveToWorkspaceNotes={canSaveToWorkspaceNotes}
              onSaveToWorkspaceNotes={handleSaveToWorkspaceNotes}
              canSaveToNotes={canSaveToNotes}
              saveToNotesUnavailableReason={saveToNotesUnavailableReason}
              canSaveToFlashcards={canSaveToFlashcards}
              canGenerateDocument={canGenerateDocument}
              onGenerateDocument={handleGenerateDocument}
              onSaveKnowledge={handleSaveKnowledge}
              savingKnowledge={savingKnowledge}
              generationInfo={props.generationInfo}
              isLastMessage={isLastMessage}
              hideEditAndRegenerate={props.hideEditAndRegenerate}
              onRegenerate={props.onRegenerate}
              regenerateDisabledReason={props.regenerateDisabledReason}
              onNewBranch={props.onNewBranch}
              temporaryChat={props.temporaryChat}
              hideContinue={props.hideContinue}
              onContinue={props.onContinue}
              onRunSteeredContinue={props.onRunSteeredContinue}
              messageSteeringMode={props.messageSteeringMode}
              onMessageSteeringModeChange={props.onMessageSteeringModeChange}
              messageSteeringForceNarrate={props.messageSteeringForceNarrate}
              onMessageSteeringForceNarrateChange={
                props.onMessageSteeringForceNarrateChange
              }
              onClearMessageSteering={props.onClearMessageSteering}
              onEdit={() => setEditMode(true)}
              editMode={editMode}
              showFeedbackControls={showFeedbackControls}
              feedbackSelected={thumb}
              feedbackDisabled={feedbackDisabled}
              feedbackDisabledReason={feedbackDisabledReason}
              isFeedbackSubmitting={isFeedbackSubmitting}
              showThanks={showThanks}
              onThumbUp={handleThumbUp}
              onThumbDown={handleThumbDown}
              onOpenDetails={handleOpenDetails}
              onDelete={props.onDeleteMessage ? handleDelete : undefined}
              canPin={Boolean(props.serverMessageId)}
              isPinned={Boolean(props.pinned)}
              onTogglePinned={props.onTogglePinned}
              onQuickMessageAction={
                props.isBot ? handleQuickMessageAction : undefined
              }
            />
          )}

          {/* uploaded documents if available */}
          {/* {props.documents && props.documents.length > 0 && (
            <div className="mt-3">
              <div className="flex flex-wrap gap-2">
                {props.documents.map((doc, index) => (
                  <div
                    key={index}
                    className="inline-flex items-center gap-2 px-3 py-2 bg-primary/10 text-primary rounded-lg text-sm border border-primary/30">
                    <FileIcon className="h-4 w-4" />
                    <div className="flex flex-col">
                      <span className="font-medium">{doc.filename || "Unknown file"}</span>
                      {doc.fileSize && (
                        <span className="text-xs opacity-70">
                          {(doc.fileSize / 1024).toFixed(1)} KB
                          {doc.processed !== undefined && (
                            <span className="ml-2">
                              {doc.processed ? "✓ Processed" : "⚠ Processing..."}
                            </span>
                          )}
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )} */}

          {/* Tool calls (for assistant messages with function calls) */}
          {props.isBot && props.toolCalls && props.toolCalls.length > 0 && (
            <ToolCallBlock
              toolCalls={props.toolCalls}
              results={props.toolResults}
            />
          )}

          {/* Disco Skills annotation */}
          {props.isBot && skillComment && (
            <DiscoSkillAnnotation
              comment={skillComment}
              onDismiss={() => setSkillComment(null)}
            />
          )}

          {props.isBot && props.showAnswerNotes && (
            <div className={props.messageView ? "order-10" : undefined}>
              <AnswerNotes
                sources={props.sources}
                metadataExtra={props.metadataExtra}
                onShowSources={() => {
                  setSourcesExpanded(true)
                  requestAnimationFrame(() =>
                    articleRef.current
                      ?.querySelector<HTMLElement>('[data-testid="message-sources"]')
                      ?.scrollIntoView?.({ block: "nearest" })
                  )
                }}
                onRetryWithWebSearch={props.onRetryWithWebSearch}
              />
            </div>
          )}

          {props.isBot && props?.sources && props?.sources.length > 0 && (
            <Collapse
              className={props.messageView ? "order-10 mt-2" : "mt-6"}
              data-testid="message-sources"
              activeKey={(sourcesExpanded ?? props.messageView === "research") ? ["1"] : []}
              ghost
              onChange={(activeKey) => {
                const opened = Array.isArray(activeKey)
                  ? activeKey.length > 0
                  : Boolean(activeKey)
                setSourcesExpanded(opened)
                if (opened) {
                  trackSourcesExpanded()
                }
              }}
              items={[
                {
                  key: "1",
                  label: (
                    <div className="italic text-text-muted">
                      {props.messageView
                        ? t("playground:messageViews.sourcesCount", props.sources.length === 1 ? "{{count}} source" : "{{count}} sources", { count: props.sources.length })
                        : t("citations")}
                    </div>
                  ),
                  children: (
                    <div className="mb-3 flex flex-col gap-2">
                      {!props.hideSourceActions && (
                        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-surface2 px-2 py-1 text-caption text-text-muted">
                          <span>
                            {t(
                              "playground:sources.citationWorkflowHint",
                              "Inspect source rationale, then seed a follow-up from selected citations."
                            )}
                          </span>
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() => handleAskWithSources(props.sources || [])}
                              className="rounded-lg border border-border bg-surface px-2 py-0.5 font-medium text-text-subtle hover:bg-surface2 hover:text-text"
                            >
                              {t(
                                "playground:sources.askWithSources",
                                "Ask with these sources"
                              )}
                            </button>
                            <button
                              type="button"
                              onClick={handleOpenKnowledgePanel}
                              className="rounded-lg border border-border bg-surface px-2 py-0.5 font-medium text-text-subtle hover:bg-surface2 hover:text-text"
                            >
                              {t(
                                "playground:sources.openKnowledgePanel",
                                "Open Search & Context"
                              )}
                            </button>
                          </div>
                        </div>
                      )}
                      {props?.sources?.map((source, index) => {
                        const sourceKey = getSourceFeedbackKey(source, index)
                        const selected =
                          sourceFeedback?.[sourceKey]?.thumb ?? null
                        const pinnedState = resolveSourcePinnedState(source)
                        return (
                          <SourceFeedback
                            key={sourceKey}
                            source={source}
                            sourceKey={sourceKey}
                            sourceIndex={index}
                            pinnedState={pinnedState}
                            selected={selected}
                            disabled={feedbackDisabled || isFeedbackSubmitting}
                            onRate={(key, payload, thumb) =>
                              submitSourceThumb({
                                sourceKey: key,
                                source: payload,
                                thumb
                              })
                            }
                            onAskWithSource={props.hideSourceActions
                              ? undefined
                              : (payload) => handleAskWithSources([payload])
                            }
                            onOpenKnowledgePanel={props.hideSourceActions
                              ? undefined
                              : handleOpenKnowledgePanel
                            }
                            onSourceClick={props.onSourceClick}
                            onTrackClick={trackSourceClick}
                            onTrackCitation={trackCitationUsed}
                            onTrackDwell={(
                              sourcePayload,
                              dwellMs,
                              sourceIndex
                            ) =>
                              trackDwellTime(dwellMs, sourcePayload, sourceIndex)
                            }
                          />
                        )
                      })}
                    </div>
                  )
                }
              ]}
            />
          )}
          </div>
        </div>
        {portraitSide === "right" ? avatarColumn : null}
        {portraitSide === "right" ? portraitPanel : null}
      </div>
      {isAvatarPreviewOpen && portraitImage && (
        <Modal
          open
          onCancel={() => setIsAvatarPreviewOpen(false)}
          footer={null}
          centered
        >
          <VisualIdentityImage
            assetUrl={portraitImage}
            previewUrl={isUsingVisualCharacterAvatar ? props.visualPreviewUrl : null}
            isAnimated={isUsingVisualCharacterAvatar && Boolean(props.visualIsAnimated)}
            alt={
              props.isBot
                ? resolvedModelName || props.name
                : userDisplayName.trim() || t("common:you", "You")
            }
            className="w-full"
          />
        </Modal>
      )}
      <Modal
        open={flashcardDraft !== null && flashcardDraft.sourceKey === knowledgeSourceKey}
        title={t("reviewFlashcard", "Review flashcard")}
        okText={t("saveFlashcard", "Save flashcard")}
        confirmLoading={savingKnowledge === "flashcard"}
        okButtonProps={{ disabled: !flashcardDraft?.front.trim() || !flashcardDraft?.back.trim() }}
        onCancel={() => setFlashcardDraft(null)}
        onOk={() => { if (flashcardDraft) void handleSaveKnowledge(true, flashcardDraft) }}
      >
        <div className="flex flex-col gap-3">
          <label className="flex flex-col gap-1">
            {t("flashcardQuestion", "Question")}
            <textarea
              className="rounded border border-border bg-surface p-2 text-text"
              value={flashcardDraft?.front ?? ""}
              onChange={(event) => setFlashcardDraft((draft) => draft && ({ ...draft, front: event.target.value }))}
              rows={3}
            />
          </label>
          <label className="flex flex-col gap-1">
            {t("flashcardAnswer", "Answer")}
            <textarea
              className="rounded border border-border bg-surface p-2 text-text"
              value={flashcardDraft?.back ?? ""}
              onChange={(event) => setFlashcardDraft((draft) => draft && ({ ...draft, back: event.target.value }))}
              rows={5}
            />
          </label>
        </div>
      </Modal>
      {/* </div> */}
      {showFeedbackControls && (
        <FeedbackModal
          open={isFeedbackOpen}
          onClose={() => setIsFeedbackOpen(false)}
          onSubmit={submitDetail}
          isSubmitting={isFeedbackSubmitting}
          initialRating={detail?.rating ?? null}
          initialIssues={detail?.issues ?? []}
          initialNotes={detail?.notes ?? ""}
        />
      )}
      {completionKey && !replyAnnouncer && (
        <span aria-live="polite" className="sr-only">
          {t("playground:message.responseComplete", {
            defaultValue: "Response complete"
          })}
        </span>
      )}
    </article>
  )
}

/**
 * Memoized message row. Completed rows only re-render when their own props
 * change (message content/identity, streaming flags, toggles, callbacks);
 * see arePlaygroundMessagePropsEqual for the exact contract.
 */
export const PlaygroundMessage = React.memo(
  PlaygroundMessageImpl,
  arePlaygroundMessagePropsEqual
)
