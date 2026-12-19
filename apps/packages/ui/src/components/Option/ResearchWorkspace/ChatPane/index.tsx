import { useResearchActorScene } from "./useResearchActorScene"
import { ClaimVerificationPanel } from "../ClaimVerificationPanel"
import { CLAIM_VERIFICATION_KEY, CLAIM_VERIFICATION_IMPORTED_KEY } from "@/utils/claim-verification"
import { projectWorkspaceRagSources } from "@/utils/workspace-rag-sources"
import { isChatSubmitSuccess } from "@/hooks/chat/chat-action-utils"
import { saveResearchWorkspaceChatReference, sha256Text } from "@/store/workspace-migration"
import { appendCapturedNoteProvenance } from "@/utils/knowledge-note-provenance"
import { smoothScrollBehavior } from "@/utils/reduced-motion"
import { loadServicePromptSnapshot } from "@/services/service-prompts"
import {
  assertWebCaptureHeadCurrent,
  WebCaptureNotCurrentError
} from "@/utils/research-web-capture"
import type { ScopedRequestOptions } from "@/services/tldw/TldwApiClient"
import React from "react"
import { serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import { useTranslation } from "react-i18next"
import {
  AlertCircle,
  FileText,
  ArrowUp,
  Layers,
  Square,
  Trash2,
  RotateCcw,
  SlidersHorizontal,
  Loader2,
  Share2,
  Plus,
  BookOpen,
  Users,
  Briefcase,
  WifiOff,
  Microscope,
  ShieldCheck
} from "lucide-react"
import { EvidenceDrawer, type EvidenceCitationTarget } from "../EvidenceDrawer"
import { Modal, Tag, Tooltip, Input, Slider, Switch, Button, message } from "antd"
import type { InputRef } from "antd"
import { useVirtualizer } from "@tanstack/react-virtual"
import {
  DEGRADED_STATE_LABEL,
  getDesignSystemState
} from "@/design-system"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { buildWorkspaceChatSessionKey } from "@/store/workspace-chat-session-key"
import {
  isWorkspaceSourcePartiallyQueryable,
  isWorkspaceSourceSelectable
} from "@/store/workspace-source-status"
import { useWorkspaceStore } from "@/store/workspace"
import { useStoreMessageOption } from "@/store/option"
import type { Message } from "@/store/option"
import { generateID } from "@/db/dexie/helpers"
import {
  buildRetrievalDiagnostics,
  extractCitationMediaId,
  isRecord,
  normalizeConfidenceScore,
  normalizeText,
  toFiniteNumber,
  toPositiveInt,
  type RetrievalDiagnostics
} from "./retrieval-diagnostics"
import { resolveSourceContentText } from "../source-content-text"
import type { WorkspaceCapabilitiesResponse } from "@/services/tldw/domains/workspace-api"
import { useMessageOption } from "@/hooks/useMessageOption"
import { useWorkspaceChatCheckpoint } from "@/hooks/chat/useWorkspaceChatCheckpoint"
import { useSmartScroll } from "@/hooks/useSmartScroll"
import { ScrollToLatestButton } from "@/components/Common/ScrollToLatestButton"
import { useMobile } from "@/hooks/useMediaQuery"
import { useModelSelector } from "@/hooks/playground"
import { useConnectionStore } from "@/store/connection"
import { ConnectionPhase, deriveConnectionUxState } from "@/types/connection"
import { DEFAULT_RAG_SETTINGS } from "@/services/rag/unified-rag"
import { fetchChatModels } from "@/services/tldw-server"
import { formatCost } from "@/utils/model-pricing"
import { resolveStartupSelectedModel } from "@/utils/model-startup-selection"
import { trackResearchWorkspaceTelemetry } from "@/utils/research-workspace-telemetry"
import type { WorkspaceSource, WorkspaceSourceType } from "@/types/workspace"
import type { ChatScope } from "@/types/chat-scope"
import type { HistoryTurnRecovery } from "@/db/dexie/types"
import {
  applyVariantToMessage,
  normalizeMessageVariants
} from "@/utils/message-variants"
import { buildConversationShareUrl } from "@/components/Layouts/chat-share-links"
import { PlaygroundMessage } from "@/components/Common/Playground/Message"
import { buildDocumentPagePath } from "@/routes/route-paths"
import { HistorySelectionReview } from "@/components/Common/Playground/HistorySelectionReview"
import { useLocation, useNavigate } from "react-router-dom"
import { SafeRouterLink as Link } from "../SafeRouterLink"
import { EmptyState } from "@/components/ui/feedback/EmptyState"
import { ChatModelSelectorDropdown } from "@/components/Option/Playground/ChatModelSelectorDropdown"
import {
  WORKSPACE_SOURCE_DRAG_TYPE,
  parseWorkspaceSourceDragPayload
} from "../drag-source"
import {
  WORKSPACE_TEMPLATE_PRESETS,
  type WorkspaceTemplatePreset
} from "../workspace-header.utils"
import {
  WORKSPACE_UNDO_WINDOW_MS,
  scheduleWorkspaceUndoAction,
  undoWorkspaceAction
} from "../undo-manager"
import { getWorkspaceChatSourcesExplainer } from "../source-location-copy"
import { getWorkspaceChatSearchMessageId } from "../workspace-global-search"
import { WorkspaceCapabilityRemediation } from "../WorkspaceCapabilityRemediation"
import {
  getCapability,
  getCapabilityCopy,
  type ResearchWorkspaceCapabilitiesResponse
} from "../research-workspace-capabilities"
import { renderWorkspaceMessageActionContent } from "../workspace-message-content"
import type { WorkspaceAgentTaskPrefill } from "../WorkspaceAgentTaskHandoffModal"
import { WORKSPACE_TASK_SOURCE_CONTEXT_LIMIT } from "../workspace-task-prefill"

const { TextArea } = Input
const VISIBLE_SOURCE_TAG_COUNT = 5

// Stage 3 (WP-04): windowed transcript rendering. Below this row count the
// transcript keeps plain flow layout (matching the web Playground's
// VirtualChatTimeline enable gate); above it only the visible window plus
// overscan mounts.
const CHAT_VIRTUALIZATION_MIN_MESSAGES = 100

// Stable row identity for messages that reach the transcript without id or
// serverMessageId (older persisted sessions): the fallback is keyed by
// message object identity, so a given object resolves to one id for its
// lifetime. Replaces the former index-templated React-key fallback (WP-04),
// which re-keyed every row after any splice and defeated reconciliation.
const transientMessageIdFallbacks = new WeakMap<object, string>()
const stableMessageId = (
  message: Pick<Message, "id" | "serverMessageId">
): string => {
  const direct = message.id?.trim()
  if (direct) return direct
  const server = message.serverMessageId?.trim()
  if (server) return `server:${server}`
  let fallback = transientMessageIdFallbacks.get(message)
  if (!fallback) {
    fallback = `transient:${generateID()}`
    transientMessageIdFallbacks.set(message, fallback)
  }
  return fallback
}

type ChatModePreference = "normal" | "rag"
type ChatResponseStyle = "balanced" | "explain" | "source_first"
type ChatResponseLength = "standard" | "brief" | "detailed"
type ChatPaneContentWidthMode = "comfortable" | "expanded" | "full"
const CHAT_RESPONSE_STYLE_OPTIONS: Array<{
  value: ChatResponseStyle
  label: string
  instruction: string | null
}> = [
  { value: "balanced", label: "Balanced", instruction: null },
  {
    value: "explain",
    label: "Explain",
    instruction: "When answering, explain the answer clearly for a reader who is learning the topic."
  },
  {
    value: "source_first",
    label: "Source-first",
    instruction: "When answering, lead with what the selected sources support and call out uncertainty."
  }
]

const CHAT_RESPONSE_LENGTH_OPTIONS: Array<{
  value: ChatResponseLength
  label: string
  instruction: string | null
}> = [
  { value: "standard", label: "Standard", instruction: null },
  { value: "brief", label: "Brief", instruction: "Keep the answer brief." },
  { value: "detailed", label: "Detailed", instruction: "Give a detailed answer with useful structure." }
]

const LOREBOOK_ACTIVITY_PAGE_SIZE = 8
const LOREBOOK_ACTIVITY_EXPORT_PAGE_SIZE = 200
const WORKSPACE_TASK_TEXT_PREVIEW_LIMIT = 600
const RETRY_BURST_WINDOW_MS = 30_000
const RETRY_BURST_THRESHOLD = 3
const DUPLICATE_SUBMISSION_WINDOW_MS = 12_000
const EMPTY_STRING_ARRAY: string[] = []
type ChatComposerModel = Awaited<ReturnType<typeof fetchChatModels>>[number]
type SourceFolderSelectionRecord = {
  id: string
  parentFolderId?: string | null
}
type SourceFolderMembershipRecord = {
  sourceId: string
  folderId: string
}

const truncateWorkspaceTaskText = (
  value: string | null | undefined,
  maxLength = WORKSPACE_TASK_TEXT_PREVIEW_LIMIT
): string => {
  if (!value) return ""
  const trimmed = value.trim()
  if (trimmed.length <= maxLength) return trimmed
  return `${trimmed.slice(0, maxLength - 3).trimEnd()}...`
}

const getChatWorkspaceSourceStatus = (
  source: WorkspaceSource,
  statusGuardrailsEnabled = true
) => {
  if (!statusGuardrailsEnabled) return source.status || "ready"
  return source.status || "processing"
}

const collectSelectedFolderSourceIds = (
  selectedFolderIds: string[],
  sourceFolders: SourceFolderSelectionRecord[],
  sourceFolderMemberships: SourceFolderMembershipRecord[]
): Set<string> => {
  const selectedSourceIds = new Set<string>()
  if (selectedFolderIds.length === 0) return selectedSourceIds

  const childFolderIdsByParent = new Map<string, string[]>()
  for (const folder of sourceFolders) {
    const parentFolderId = folder.parentFolderId
    if (!parentFolderId || parentFolderId === folder.id) continue
    let children = childFolderIdsByParent.get(parentFolderId)
    if (!children) {
      children = []
      childFolderIdsByParent.set(parentFolderId, children)
    }
    children.push(folder.id)
  }

  const sourceIdsByFolder = new Map<string, string[]>()
  for (const membership of sourceFolderMemberships) {
    let sourceIds = sourceIdsByFolder.get(membership.folderId)
    if (!sourceIds) {
      sourceIds = []
      sourceIdsByFolder.set(membership.folderId, sourceIds)
    }
    sourceIds.push(membership.sourceId)
  }

  const visitedFolderIds = new Set<string>()
  const visitFolder = (folderId: string) => {
    if (visitedFolderIds.has(folderId)) return
    visitedFolderIds.add(folderId)
    for (const sourceId of sourceIdsByFolder.get(folderId) || []) {
      selectedSourceIds.add(sourceId)
    }
    for (const childFolderId of childFolderIdsByParent.get(folderId) || []) {
      visitFolder(childFolderId)
    }
  }

  for (const folderId of selectedFolderIds) {
    visitFolder(folderId)
  }

  return selectedSourceIds
}

const useSelectedSourceScopeSources = (): WorkspaceSource[] => {
  const selectedSourceIds = useWorkspaceStore((s) => s.selectedSourceIds)
  const selectedSourceFolderIds =
    useWorkspaceStore((s) => s.selectedSourceFolderIds) ?? EMPTY_STRING_ARRAY
  const sources = useWorkspaceStore((s) => s.sources)
  const sourceFolders = useWorkspaceStore((s) => s.sourceFolders) ?? []
  const sourceFolderMemberships =
    useWorkspaceStore((s) => s.sourceFolderMemberships) ?? []
  const getSelectedSources = useWorkspaceStore((s) => s.getSelectedSources)
  const getEffectiveSelectedSources = useWorkspaceStore(
    (s) => s.getEffectiveSelectedSources
  )

  return React.useMemo(() => {
    if (
      selectedSourceIds.length === 0 &&
      selectedSourceFolderIds.length === 0
    ) {
      return []
    }

    const selectedIdSet = new Set(selectedSourceIds)
    for (const sourceId of collectSelectedFolderSourceIds(
      selectedSourceFolderIds,
      sourceFolders,
      sourceFolderMemberships
    )) {
      selectedIdSet.add(sourceId)
    }

    const scopedSources = sources.filter((source) => selectedIdSet.has(source.id))
    if (scopedSources.length > 0) return scopedSources

    if (typeof getEffectiveSelectedSources === "function") {
      const effectiveSources = getEffectiveSelectedSources()
      if (effectiveSources.length > 0) return effectiveSources
    }

    return getSelectedSources()
  }, [
    getEffectiveSelectedSources,
    getSelectedSources,
    selectedSourceFolderIds,
    selectedSourceIds,
    sourceFolderMemberships,
    sourceFolders,
    sources
  ])
}

const isQueryableWorkspaceSource = (
  source: WorkspaceSource,
  statusGuardrailsEnabled = true
): boolean =>
  statusGuardrailsEnabled
    ? isWorkspaceSourceSelectable(source)
    : getChatWorkspaceSourceStatus(source, statusGuardrailsEnabled) === "ready"

const getSourceStatusLabel = (
  source: WorkspaceSource,
  statusGuardrailsEnabled = true
): string => {
  if (statusGuardrailsEnabled && isWorkspaceSourcePartiallyQueryable(source)) {
    return "Text searchable"
  }
  const status = getChatWorkspaceSourceStatus(source, statusGuardrailsEnabled)
  if (status === "processing") return "Processing"
  if (status === "error") return "Failed"
  return "Queryable"
}

const getSourceTagColor = (
  source: WorkspaceSource,
  statusGuardrailsEnabled = true
): string => {
  if (statusGuardrailsEnabled && isWorkspaceSourcePartiallyQueryable(source)) {
    return "gold"
  }
  const status = getChatWorkspaceSourceStatus(source, statusGuardrailsEnabled)
  if (status === "processing") return "gold"
  if (status === "error") return "red"
  return "blue"
}

const findSourceIdFromCitation = (
  citation: unknown,
  sources: WorkspaceSource[]
): string | null => {
  if (!isRecord(citation)) return null

  const citationMediaId = extractCitationMediaId(citation)
  if (citationMediaId !== null) {
    return sources.find((source) => source.mediaId === citationMediaId)?.id ?? null
  }

  const metadata = isRecord(citation.metadata) ? citation.metadata : null
  const citationUrl = normalizeText(citation.url || metadata?.url)
  if (citationUrl) {
    const byUrl = sources.find(
      (source) => normalizeText(source.url) === citationUrl
    )
    if (byUrl) return byUrl.id
  }

  const candidateLabels = new Set(
    [
      citation.name,
      citation.title,
      citation.source,
      metadata?.source,
      metadata?.title
    ]
      .map(normalizeText)
      .filter(Boolean)
  )

  if (candidateLabels.size === 0) {
    return null
  }

  for (const source of sources) {
    const normalizedTitle = normalizeText(source.title)
    if (!normalizedTitle) continue
    if (candidateLabels.has(normalizedTitle)) {
      return source.id
    }
  }

  for (const source of sources) {
    const normalizedTitle = normalizeText(source.title)
    if (!normalizedTitle) continue
    for (const label of candidateLabels) {
      if (label.includes(normalizedTitle) || normalizedTitle.includes(label)) {
        return source.id
      }
    }
  }

  return null
}

/**
 * ChatContextIndicator - Shows sources as horizontally scrollable tags
 */
const ChatContextIndicator: React.FC<{
  selectedSources: WorkspaceSource[]
  statusGuardrailsEnabled: boolean
}> = ({ selectedSources, statusGuardrailsEnabled }) => {
  const { t } = useTranslation(["playground"])
  const [showAllSources, setShowAllSources] = React.useState(false)
  if (selectedSources.length === 0) return null

  const hiddenSourceCount = Math.max(
    0,
    selectedSources.length - VISIBLE_SOURCE_TAG_COUNT
  )
  const visibleSources = showAllSources
    ? selectedSources
    : selectedSources.slice(0, VISIBLE_SOURCE_TAG_COUNT)

  return (
    <div className="min-w-0">
      <div className="flex items-center gap-2">
        <span className="shrink-0 text-xs font-medium text-text-muted">
          <FileText className="mr-1 inline h-3 w-3" />
          {t("playground:chat.usingSourcesLabel", "Sources:")}
        </span>
        {/* Horizontally scrollable source tags */}
        <div className="custom-scrollbar flex min-w-0 flex-1 gap-1.5 overflow-x-auto pb-0.5">
          {visibleSources.map((source) => (
            <Tooltip key={source.id} title={source.title}>
              <Tag
                color={getSourceTagColor(source, statusGuardrailsEnabled)}
                className="shrink-0 cursor-default !m-0 max-w-[150px] truncate"
              >
                <span>{source.title}</span>
                {!isQueryableWorkspaceSource(source, statusGuardrailsEnabled) && (
                  <span className="ml-1 opacity-80">
                    {getSourceStatusLabel(source, statusGuardrailsEnabled)}
                  </span>
                )}
              </Tag>
            </Tooltip>
          ))}
          {hiddenSourceCount > 0 && !showAllSources && (
            <button
              type="button"
              onClick={() => setShowAllSources(true)}
              className="shrink-0 rounded-full border border-primary/40 bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary transition hover:bg-primary/15"
              aria-label={t("playground:chat.showMoreSources", "Show more sources")}
            >
              +{hiddenSourceCount}{" "}
              {t("playground:chat.moreSources", "more")}
            </button>
          )}
          {hiddenSourceCount > 0 && showAllSources && (
            <button
              type="button"
              onClick={() => setShowAllSources(false)}
              className="shrink-0 rounded-full border border-border bg-surface2 px-2 py-0.5 text-xs font-medium text-text-muted transition hover:bg-surface"
              aria-label={t("playground:chat.showFewerSources", "Show fewer sources")}
            >
              {t("playground:chat.showLess", "Show less")}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

const RetrievalDiagnosticsPanel: React.FC<{
  diagnostics: RetrievalDiagnostics
}> = ({ diagnostics }) => {
  const { t } = useTranslation(["playground"])
  const tokenCostTelemetryTrackedRef = React.useRef(false)
  const hasFaithfulnessVerification = diagnostics.faithfulnessScore !== null
  const displayLevel = hasFaithfulnessVerification
    ? diagnostics.confidenceLevel
    : diagnostics.retrievalMatchLevel ?? "unknown"
  const confidenceStyles =
    displayLevel === "high"
      ? "text-success"
      : displayLevel === "medium"
        ? "text-warn"
        : displayLevel === "low"
          ? "text-error"
          : "text-text-muted"
  const confidenceText =
    displayLevel === "high"
      ? t("playground:chat.confidenceHigh", "High")
      : displayLevel === "medium"
        ? t("playground:chat.confidenceMedium", "Medium")
        : displayLevel === "low"
          ? t("playground:chat.confidenceLow", "Low")
          : t("playground:chat.confidenceUnknown", "Unknown")
  const displayedSources = diagnostics.sourceLabels.slice(0, 3)
  const hiddenSourceCount = Math.max(0, diagnostics.sourceLabels.length - 3)
  const normalizedFaithfulnessScore = normalizeConfidenceScore(
    diagnostics.faithfulnessScore
  )

  React.useEffect(() => {
    if (tokenCostTelemetryTrackedRef.current) return
    if (diagnostics.totalTokens === null && diagnostics.costUsd === null) return
    tokenCostTelemetryTrackedRef.current = true
    void trackResearchWorkspaceTelemetry({
      type: "token_cost_rendered",
      has_tokens: diagnostics.totalTokens !== null,
      has_cost: diagnostics.costUsd !== null
    })
  }, [diagnostics.costUsd, diagnostics.totalTokens])

  return (
    <details
      className="rounded-md border border-border bg-surface2/40 px-3 py-2 text-xs text-text-muted"
      onToggle={(event) => {
        void trackResearchWorkspaceTelemetry({
          type: "diagnostics_toggled",
          expanded: event.currentTarget.open
        })
      }}
    >
      <summary className="cursor-pointer font-medium text-text-subtle">
        {t("playground:chat.retrievalInfo", "Retrieval info")}
      </summary>
      <div className="mt-2 space-y-1">
        {diagnostics.chunkCount !== null && (
          <p>
            {t("playground:chat.retrievalChunks", "Chunks retrieved")}:{" "}
            <span className="font-medium text-text">{diagnostics.chunkCount}</span>
          </p>
        )}
        {diagnostics.sourceCount !== null && (
          <p>
            {t("playground:chat.retrievalSources", "Sources used")}:{" "}
            <span className="font-medium text-text">{diagnostics.sourceCount}</span>
          </p>
        )}
        {displayedSources.length > 0 && (
          <p>
            {t("playground:chat.retrievalSourceList", "Source list")}:{" "}
            <span className="font-medium text-text">
              {displayedSources.join(", ")}
              {hiddenSourceCount > 0 ? ` +${hiddenSourceCount} more` : ""}
            </span>
          </p>
        )}
        {diagnostics.averageRelevanceScore !== null && (
          <p>
            {t("playground:chat.retrievalAverageScore", "Avg relevance score")}:{" "}
            <span className="font-medium text-text">
              {diagnostics.averageRelevanceScore.toFixed(3)}
            </span>
          </p>
        )}
        {diagnostics.totalTokens !== null && (
          <p>
            {t("playground:chat.retrievalTokens", "Tokens")}:{" "}
            <span className="font-medium text-text">
              {diagnostics.promptTokens ?? 0}{" "}
              {t("playground:tokens.prompt", "prompt")} +{" "}
              {diagnostics.completionTokens ?? 0}{" "}
              {t("playground:tokens.completion", "completion")} ={" "}
              {diagnostics.totalTokens}{" "}
              {t("playground:tokens.total", "tokens")}
            </span>
          </p>
        )}
        {diagnostics.costUsd !== null && (
          <p>
            {t("playground:chat.retrievalCost", "Cost")}:{" "}
            <span className="font-medium text-text">
              {formatCost(diagnostics.costUsd)}
            </span>
          </p>
        )}
        {diagnostics.faithfulnessScore !== null && (
          <p>
            {t("playground:chat.retrievalFaithfulnessScore", "Faithfulness score")}:{" "}
            <span className="font-medium text-text">
              {(normalizedFaithfulnessScore ?? diagnostics.faithfulnessScore).toFixed(
                3
              )}
            </span>
          </p>
        )}
        {hasFaithfulnessVerification ? (
          <p>
            {t("playground:chat.retrievalFaithfulnessLevel", "Claim faithfulness")}:{" "}
            <span className={`font-medium ${confidenceStyles}`}>{confidenceText}</span>
          </p>
        ) : (
          <p>
            {t("playground:chat.retrievalMatchLabel", "Retrieval match")}:{" "}
            <span className={`font-medium ${confidenceStyles}`}>{confidenceText}</span>
            <span className="text-text-subtle">
              {" · "}
              {t("playground:chat.claimCheckNotRun", "Claim check: Not run")}
            </span>
          </p>
        )}
      </div>
    </details>
  )
}

/**
 * WorkspaceChatEmpty - Empty state for the workspace chat
 */
const TEMPLATE_ICONS: Record<string, React.ElementType> = {
  literature_review: BookOpen,
  interview_analysis: Users,
  product_brief: Briefcase
}

const WorkspaceChatEmpty: React.FC<{
  usesSelectedSources: boolean
  hasSelectedSources: boolean
  totalSourceCount: number
  selectedSourceTypes: WorkspaceSourceType[]
  isMobile: boolean
  onExamplePromptSelect: (prompt: string) => void
  onAddSource: () => void
  onCreateFromTemplate: (template: WorkspaceTemplatePreset) => void
}> = ({
  usesSelectedSources,
  hasSelectedSources,
  totalSourceCount,
  selectedSourceTypes,
  isMobile,
  onExamplePromptSelect,
  onAddSource,
  onCreateFromTemplate
}) => {
  const { t } = useTranslation(["playground"])
  const sourceTypeSet = React.useMemo(
    () => new Set(selectedSourceTypes),
    [selectedSourceTypes]
  )
  const isEmptyNotebook = totalSourceCount === 0 && !hasSelectedSources

  const examples = React.useMemo(() => {
    if (!usesSelectedSources) {
      return [
        t(
          "playground:chat.exampleGeneral1",
          "Help me frame a research question on this topic"
        ),
        t(
          "playground:chat.exampleGeneral2",
          "Give me a quick overview before I add sources"
        ),
        t(
          "playground:chat.exampleGeneral3",
          "What should I look for in high-quality sources?"
        )
      ]
    }

    const adaptiveExamples: string[] = []
    if (sourceTypeSet.has("video")) {
      adaptiveExamples.push(
        t(
          "playground:chat.exampleVideo",
          "What was discussed around minute 12?"
        )
      )
    }
    if (sourceTypeSet.has("audio")) {
      adaptiveExamples.push(
        t(
          "playground:chat.exampleAudio",
          "List key takeaways and speaker viewpoints from this audio"
        )
      )
    }
    if (
      sourceTypeSet.has("pdf") ||
      sourceTypeSet.has("document") ||
      sourceTypeSet.has("text")
    ) {
      adaptiveExamples.push(
        t(
          "playground:chat.exampleDocument",
          "Summarize chapter 3 and cite the strongest supporting passages"
        )
      )
    }
    if (sourceTypeSet.has("website")) {
      adaptiveExamples.push(
        t(
          "playground:chat.exampleWebsite",
          "Extract the main claims and supporting evidence from these pages"
        )
      )
    }

    const fallbackExamples = [
      t("playground:chat.example1", "Summarize the key points from these sources"),
      t("playground:chat.example2", "What are the main arguments presented?"),
      t("playground:chat.example3", "Compare and contrast the different perspectives")
    ]

    return [...new Set([...adaptiveExamples, ...fallbackExamples])].slice(0, 3)
  }, [usesSelectedSources, sourceTypeSet, t])

  const promptButton = (example: string, index: number) => (
    <button
      key={example}
      type="button"
      data-testid={`workspace-chat-empty-prompt-chip-${index}`}
      onClick={() => onExamplePromptSelect(example)}
      className="block rounded-md bg-surface2 px-3 py-2 text-left text-xs font-medium text-text hover:bg-primary/10 hover:text-primary"
    >
      {example}
    </button>
  )

  return (
    <EmptyState
      variant="inline"
      className="mx-0 max-w-lg px-1 text-left"
      title={
        isEmptyNotebook
          ? t("playground:chat.emptyTitle", "Start your research")
          : t("playground:chat.emptyQuestionTitle", "What would you like to find out?")
      }
      description={
        isEmptyNotebook
          ? t("playground:chat.emptyNotebookHint", "Add a source for grounded answers, or start with a general question.")
          : usesSelectedSources
            ? t("playground:chat.emptySelectedHint", "Ask a question about the selected sources.")
            : hasSelectedSources
              ? t("playground:chat.emptyGeneralHint", "Ask a general question.")
              : t("playground:chat.emptyUnselectedHint", "Select a source for grounded answers, or start with a general question.")
      }
    >
      {isEmptyNotebook ? (
        <button
          type="button"
          data-testid="workspace-chat-add-source-button"
          onClick={onAddSource}
          className="inline-flex items-center gap-1.5 rounded-md bg-primary/10 px-3 py-2 text-sm font-medium text-primary hover:bg-primary/20"
        >
          <Plus className="h-4 w-4" />
          {t("playground:chat.addFirstSource", "Add your first source")}
        </button>
      ) : promptButton(examples[0], 0)}
      <details className="text-xs text-text-muted" data-testid="workspace-chat-empty-guidance">
        <summary className="w-fit cursor-pointer rounded py-1">
          {t("playground:chat.moreWaysToStart", "More ways to start")}
        </summary>
        <div className="mt-2 space-y-2">
          {examples.map((example, index) =>
            isEmptyNotebook || index > 0 ? promptButton(example, index) : null
          )}
          {isEmptyNotebook && (
            <>
              <p data-testid="workspace-chat-sources-explainer">
                {t("playground:chat.sourcesExplainer", getWorkspaceChatSourcesExplainer(isMobile))}
              </p>
              <p>{t("playground:chat.templateHint", "Or start from a template")}</p>
              <div className="flex flex-wrap gap-2">
                {WORKSPACE_TEMPLATE_PRESETS.map((template) => {
                  const Icon = TEMPLATE_ICONS[template.id] || FileText
                  return (
                    <button
                      key={template.id}
                      type="button"
                      data-testid={`workspace-template-card-${template.id}`}
                      onClick={() => onCreateFromTemplate(template)}
                      className="inline-flex items-center gap-1.5 rounded-md border border-border px-2 py-1.5 text-text hover:bg-surface2"
                    >
                      <Icon className="h-3.5 w-3.5" />
                      {template.label}
                    </button>
                  )
                })}
              </div>
            </>
          )}
          <Link to="/knowledge" className="inline-block rounded py-1 text-primary hover:underline">
            {t("playground:chat.knowledgeHintLink", "Try Knowledge QA →")}
          </Link>
        </div>
      </details>
    </EmptyState>
  )
}

type WorkspaceComposer = {
  getDraft: () => string
  seed: (prompt: string) => void
}

/**
 * SimpleChatInput - A simple chat input component with slash command autocomplete (UX-006)
 */
const SimpleChatInput = React.forwardRef<WorkspaceComposer, {
  onSubmit: (message: string) => unknown | Promise<unknown>
  onStop: () => void
  isLoading: boolean
  isPreparingContext?: boolean
  isChatUnavailable?: boolean
  isChatUnavailableReason?: "connection" | "capability"
  chatUnavailableMessage?: string | null
  isSendBlocked?: boolean
  sendBlockedMessage?: string | null
  sendBlockedAriaLabel?: string | null
  composerTools: React.ReactNode
  modelRecovery: React.ReactNode
  placeholder?: string
  onDraftChange?: (value: string, origin?: "edit" | "submit") => void
  getSubmitLease?: () => () => boolean
  draft?: string
  slashCommands?: Array<{ name: string; description: string }>
}>(function SimpleChatInput({
  onSubmit,
  onStop,
  isLoading,
  isPreparingContext = false,
  isChatUnavailable = false,
  isChatUnavailableReason = "connection",
  chatUnavailableMessage,
  isSendBlocked = false,
  sendBlockedMessage,
  sendBlockedAriaLabel,
  composerTools,
  modelRecovery,
  placeholder,
  onDraftChange,
  getSubmitLease,
  draft,
  slashCommands = []
}, ref) {
  const { t } = useTranslation(["playground", "common"])
  const [localValue, setValue] = React.useState("")
  const value = draft ?? localValue
  const [showSlashMenu, setShowSlashMenu] = React.useState(false)
  const [slashMenuIndex, setSlashMenuIndex] = React.useState(0)
  const inputRef = React.useRef<InputRef>(null)
  const valueRef = React.useRef("")
  React.useLayoutEffect(() => {
    valueRef.current = value
  })
  const updateValue = React.useCallback(
    (nextValue: string, origin: "edit" | "submit" = "edit") => {
      valueRef.current = nextValue
      setValue(nextValue)
      onDraftChange?.(nextValue, origin)
    },
    [onDraftChange]
  )

  React.useImperativeHandle(ref, () => ({
    getDraft: () => valueRef.current,
    seed: (prompt: string) => {
      updateValue(prompt)
      inputRef.current?.focus({ cursor: "end" })
    }
  }), [updateValue])

  // Slash command filtering
  const filteredSlashCommands = React.useMemo(() => {
    if (!value.startsWith("/") || value.includes(" ")) return []
    const query = value.slice(1).toLowerCase()
    return slashCommands.filter((cmd) =>
      cmd.name.toLowerCase().startsWith(query)
    )
  }, [value, slashCommands])

  React.useEffect(() => {
    setShowSlashMenu(filteredSlashCommands.length > 0 && value.startsWith("/") && !value.includes(" "))
    setSlashMenuIndex(0)
  }, [filteredSlashCommands.length, value])

  const selectSlashCommand = (cmd: { name: string }) => {
    updateValue(`/${cmd.name} `)
    setShowSlashMenu(false)
  }

  const shouldClearSubmittedDraft = (result: unknown): boolean => {
    if (result === false) return false
    if (result && typeof result === "object" && "status" in result) {
      return (result as { status?: unknown }).status === "submitted"
    }
    return true
  }

  const handleSubmit = async (e?: React.FormEvent) => {
    e?.preventDefault()
    const submittedValue = value
    const trimmed = submittedValue.trim()
    if (
      !trimmed ||
      isLoading ||
      isPreparingContext ||
      isChatUnavailable ||
      isSendBlocked
    ) {
      return
    }
    const isCurrent = getSubmitLease?.() ?? (() => true)
    if (!isCurrent()) return
    updateValue("", "submit")
    setShowSlashMenu(false)
    try {
      const result = await onSubmit(trimmed)
      if (isCurrent() && !shouldClearSubmittedDraft(result) && valueRef.current === "") {
        updateValue(submittedValue, "submit")
      }
    } catch (error) {
      if (isCurrent() && valueRef.current === "") {
        updateValue(submittedValue, "submit")
      }
      throw error
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Slash command menu navigation
    if (showSlashMenu && filteredSlashCommands.length > 0) {
      if (e.key === "ArrowDown") {
        e.preventDefault()
        setSlashMenuIndex((prev) => Math.min(prev + 1, filteredSlashCommands.length - 1))
        return
      }
      if (e.key === "ArrowUp") {
        e.preventDefault()
        setSlashMenuIndex((prev) => Math.max(prev - 1, 0))
        return
      }
      if (e.key === "Tab" || (e.key === "Enter" && !e.shiftKey)) {
        e.preventDefault()
        selectSlashCommand(filteredSlashCommands[slashMenuIndex])
        return
      }
      if (e.key === "Escape") {
        e.preventDefault()
        setShowSlashMenu(false)
        return
      }
    }

    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault()
      void handleSubmit()
      return
    }

    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault()
      void handleSubmit()
    }
  }

  return (
    <div className="rounded-xl border border-border bg-surface p-2 focus-within:border-primary">
      {isChatUnavailable && (
        <div className="px-3 py-2 text-xs text-warning bg-warning/10 border-b border-warning/20 flex flex-wrap items-center gap-2 rounded-t-md">
          <WifiOff className="h-3.5 w-3.5 shrink-0" />
          <span>
            {chatUnavailableMessage ||
              t(
                "playground:chat.disconnectedWarning",
                "Can't reach the server. Check your connection or server status."
              )}
          </span>
          {modelRecovery}
        </div>
      )}
      {!isChatUnavailable && isSendBlocked && sendBlockedMessage && (
        <div className="px-3 py-2 text-xs text-warning bg-warning/10 border-b border-warning/20 flex flex-wrap items-center gap-2 rounded-t-md">
          <AlertCircle className="h-3.5 w-3.5 shrink-0" />
          <span>{sendBlockedMessage}</span>
          {modelRecovery}
        </div>
      )}
      <form onSubmit={handleSubmit} className="space-y-1">
        <div className="relative flex-1">
          {/* Slash command autocomplete dropdown (UX-006) */}
          {showSlashMenu && filteredSlashCommands.length > 0 && (
            <div
              role="listbox"
              className="absolute bottom-full left-0 z-20 mb-1 max-h-48 w-full overflow-y-auto rounded-lg border border-border bg-surface shadow-lg"
            >
              {filteredSlashCommands.map((cmd, idx) => (
                <button
                  key={cmd.name}
                  type="button"
                  role="option"
                  aria-selected={idx === slashMenuIndex}
                  onClick={() => selectSlashCommand(cmd)}
                  className={`flex w-full items-start gap-2 px-3 py-2 text-left text-sm transition ${
                    idx === slashMenuIndex
                      ? "bg-primary/10 text-text"
                      : "text-text-muted hover:bg-surface2"
                  }`}
                >
                  <span className="shrink-0 font-mono text-xs text-primary">/{cmd.name}</span>
                  {cmd.description && (
                    <span className="truncate text-xs text-text-muted">
                      {cmd.description}
                    </span>
                  )}
                </button>
              ))}
            </div>
          )}
          <TextArea
            ref={inputRef}
            aria-label={t("playground:chat.messageInputLabel", "Chat message")}
            value={value}
            onChange={(e) => updateValue(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              isChatUnavailable
                ? isChatUnavailableReason === "capability"
                  ? t(
                      "playground:chat.inputPlaceholderUnavailable",
                      "Chat unavailable..."
                    )
                  : t("playground:chat.inputPlaceholderDisconnected", "Server disconnected...")
                : placeholder || t("playground:chat.inputPlaceholder", "Type / for commands or a message...")
            }
            autoSize={{ minRows: 1, maxRows: 6 }}
            disabled={isLoading || isPreparingContext || isChatUnavailable}
            variant="borderless"
            className="text-sm !text-text placeholder:!text-text-muted"
          />
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {composerTools}
          {isLoading ? (
            <button
              type="button"
              onClick={onStop}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg [@media(hover:none)]:min-h-11 [@media(hover:none)]:min-w-11 bg-error text-white transition hover:bg-error/90"
              aria-label={t("common:stop", "Stop")}
              title={t("common:stop", "Stop") as string}
            >
              <Square className="h-4 w-4 fill-current" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={
                !value.trim() ||
                isPreparingContext ||
                isChatUnavailable ||
                isSendBlocked
              }
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg [@media(hover:none)]:min-h-11 [@media(hover:none)]:min-w-11 bg-primary text-white transition hover:bg-primaryStrong disabled:cursor-not-allowed disabled:opacity-50"
              aria-label={
                isChatUnavailable
                  ? isChatUnavailableReason === "capability"
                    ? t("playground:chat.chatUnavailable", "Chat unavailable")
                    : t("playground:chat.serverDisconnected", "Server disconnected")
                  : isPreparingContext
                  ? t(
                      "playground:chat.preparingSourceContext",
                      "Preparing source context"
                    )
                  : isSendBlocked
                  ? sendBlockedAriaLabel || sendBlockedMessage || t("common:send", "Send")
                  : t("common:send", "Send")
              }
            >
              {isPreparingContext ? (
                <Loader2 className="h-5 w-5 animate-spin" />
              ) : (
                <ArrowUp className="h-5 w-5" />
              )}
            </button>
          )}
        </div>
      </form>
    </div>
  )
})

// Generate a stable conversation instance ID for the workspace
const WORKSPACE_CONVERSATION_ID = "research-workspace-conversation"
const WORKSPACE_DISCUSS_EVENT = "research-workspace:discuss-artifact"
const WORKSPACE_SOURCE_CONTEXT_WARNING_KEY =
  "research-workspace:source-context-warning"

type WorkspaceDiscussArtifactDetail = {
  artifactId: string
  artifactType: string
  title: string
  content: string
}

type TemporarySourceScope = {
  sourceId: string
  sourceTitle: string
  previousSelectedSourceIds: string[]
  previousSelectedSourceFolderIds: string[]
  previousPreferredChatMode: ChatModePreference | null
}

type WorkspaceGroundingMode = "fast" | "strict"

type InlineClaimCheckResult = {
  status: "verifying" | "done" | "error"
  supported: number
  refuted: number
  unverified: number
  claims: Array<{ text: string; status: string; rationale?: string }>
  error?: string
}

const GROUNDING_MODE_STORAGE_PREFIX = "tldw:research-workspace:grounding-mode:v1:"

const resolveDefaultGroundingMode = (
  workspaceName: string | null | undefined,
  workspaceTag: string | null | undefined
): WorkspaceGroundingMode => {
  const combined = `${workspaceName || ""} ${workspaceTag || ""}`
  return /literature[\s_-]?review/i.test(combined) ? "strict" : "fast"
}

const buildCapturedMessageTitle = (
  isBot: boolean,
  text: string,
  assistantPrefix: string,
  userPrefix: string
): string => {
  const prefix = isBot ? assistantPrefix : userPrefix
  const collapsed = text.replace(/\s+/g, " ").trim()
  if (!collapsed) return prefix
  const excerpt = collapsed.length > 56 ? `${collapsed.slice(0, 56)}...` : collapsed
  return `${prefix}: ${excerpt}`
}

/**
 * ChatPane - Middle pane for RAG-powered conversation
 */
interface ChatPaneProps {
  provenanceEnabled?: boolean
  statusGuardrailsEnabled?: boolean
  contentWidthMode?: ChatPaneContentWidthMode
  researchWorkspaceCapabilities?: ResearchWorkspaceCapabilitiesResponse
  workspaceCapabilities?: WorkspaceCapabilitiesResponse | null
  researchWorkspaceCapabilitiesStale?: boolean
  onRefreshResearchWorkspaceCapabilities?: () => Promise<ResearchWorkspaceCapabilitiesResponse>
  onStartWorkspaceTask?: (prefill: WorkspaceAgentTaskPrefill) => void
  onOpenNoteDraft?: () => void
  onOpenCitationSource?: (sourceId: string, excerpt?: string) => void
  onRequestChat?: () => void
}

export const ChatPane: React.FC<ChatPaneProps> = ({
  provenanceEnabled = true,
  statusGuardrailsEnabled = true,
  researchWorkspaceCapabilities,
  workspaceCapabilities = null,
  researchWorkspaceCapabilitiesStale = false,
  onRefreshResearchWorkspaceCapabilities,
  onStartWorkspaceTask,
  onOpenNoteDraft,
  onOpenCitationSource,
  onRequestChat
}) => {
  const { t } = useTranslation(["playground", "common"])
  const translate = React.useCallback(
    (
      key: string,
      defaultValueOrOptions?: unknown,
      options?: unknown
    ): string =>
      t(
        key,
        defaultValueOrOptions as never,
        options as never
      ) as unknown as string,
    [t]
  )
  const isMobile = useMobile()
  const navigate = useNavigate()
  const location = useLocation()
  const [messageApi, messageContextHolder] = message.useMessage()

  // Workspace store
  const selectedSourceIds = useWorkspaceStore((s) => s.selectedSourceIds)
  const selectedSourceFolderIds =
    useWorkspaceStore((s) => s.selectedSourceFolderIds) ?? EMPTY_STRING_ARRAY
  const sources = useWorkspaceStore((s) => s.sources)
  const setSelectedSourceIds = useWorkspaceStore((s) => s.setSelectedSourceIds)
  const focusSourceById = useWorkspaceStore((s) => s.focusSourceById)
  const focusSourceByMediaId = useWorkspaceStore((s) => s.focusSourceByMediaId)
  const captureToCurrentNote = useWorkspaceStore((s) => s.captureToCurrentNote)
  const noteDraftIsDirty = useWorkspaceStore((s) => s.currentNote.isDirty)
  const notesCaptureReadOnly = useWorkspaceStore((s) =>
    Boolean(s.serverWorkspace || s.currentNote?.serverWorkspaceId)
  )
  const workspaceId = useWorkspaceStore((s) => s.workspaceId)
  const storeHydrated = useWorkspaceStore((s) => s.storeHydrated)
  const workspaceChatReferenceId = useWorkspaceStore(
    (s) => s.workspaceChatReferenceId
  )
  const chatFocusTarget = useWorkspaceStore((s) => s.chatFocusTarget)
  const clearChatFocusTarget = useWorkspaceStore((s) => s.clearChatFocusTarget)
  const openAddSourceModal = useWorkspaceStore((s) => s.openAddSourceModal)
  const openAddSourcesModal = React.useCallback(() => {
    openAddSourceModal("upload")
  }, [openAddSourceModal])
  const createNewWorkspace = useWorkspaceStore((s) => s.createNewWorkspace)
  const setCurrentNote = useWorkspaceStore((s) => s.setCurrentNote)
  const switchWorkspace = useWorkspaceStore((s) => s.switchWorkspace)
  const saveWorkspaceChatSession = useWorkspaceStore((s) => s.saveWorkspaceChatSession)
  const getWorkspaceChatSession = useWorkspaceStore((s) => s.getWorkspaceChatSession)

  // Model settings for model badge (UX-009)
  const chatScope = React.useMemo<ChatScope | undefined>(
    () =>
      workspaceId
        ? {
            type: "workspace",
            workspaceId
          }
        : undefined,
    [workspaceId]
  )

  const { capturePrivateScene, captureChatReferenceOwner } = useResearchActorScene(workspaceId, workspaceChatReferenceId)

  // Message option hook
  const chat = useMessageOption({
    scope: chatScope,
    hydrateServerChat: Boolean(workspaceId),
    capturePrivateScene
  })
  const {
    selectedModel,
    setSelectedModel,
    messages,
    setMessages,
    history,
    setHistory,
    streaming,
    setStreaming,
    isProcessing,
    setIsProcessing,
    onSubmit,
    stopStreamingRequest,
    regenerateLastMessage,
    createChatBranch,
    deleteMessage,
    editMessage,
    historyId,
    setHistoryId,
    serverChatId,
    setServerChatId,
    selectedModelIsLoading
  } = chat

  // RAG state from store
  const setRagMediaIds = useStoreMessageOption((s) => s.setRagMediaIds)
  const setChatMode = useStoreMessageOption((s) => s.setChatMode)
  const setFileRetrievalEnabled = useStoreMessageOption(
    (s) => s.setFileRetrievalEnabled
  )
  const ragTopK = useStoreMessageOption((s) => s.ragTopK)
  const setRagTopK = useStoreMessageOption((s) => s.setRagTopK)
  const ragAdvancedOptions = useStoreMessageOption((s) => s.ragAdvancedOptions)
  const setRagAdvancedOptions = useStoreMessageOption(
    (s) => s.setRagAdvancedOptions
  )
  const checkConnectionOnce = useConnectionStore((s) => s.checkOnce)
  const connectionState = useConnectionStore((s) => s.state)
  const navigateTo = React.useCallback((path: string) => {
    if (typeof window === "undefined") return
    window.history.pushState({}, "", path)
    const event =
      typeof PopStateEvent === "function"
        ? new PopStateEvent("popstate")
        : new Event("popstate")
    window.dispatchEvent(event)
  }, [])
  const [preferredChatMode, setPreferredChatMode] = React.useState<
    ChatModePreference | null
  >(null)
  const [responseSettingsOpen, setResponseSettingsOpen] = React.useState(false)
  const [responseStyle, setResponseStyle] =
    React.useState<ChatResponseStyle>("balanced")
  const [responseLength, setResponseLength] =
    React.useState<ChatResponseLength>("standard")
  const [dropZoneActive, setDropZoneActive] = React.useState(false)
  const [composerDraft, setComposerDraftState] = React.useState("")
  const pendingReprepareUUID = React.useRef<string | null>(null)
  const composerRef = React.useRef<WorkspaceComposer>(null)
  const [highlightedChatMessageId, setHighlightedChatMessageId] = React.useState<
    string | null
  >(null)
  const [showAdvancedRagSettings, setShowAdvancedRagSettings] = React.useState(
    false
  )
  const [temporarySourceScope, setTemporarySourceScope] =
    React.useState<TemporarySourceScope | null>(null)
  const [submitError, setSubmitError] = React.useState<string | null>(null)
  const [includeFullSourceContents, setIncludeFullSourceContents] =
    React.useState(false)
  const [sourceContextNotice, setSourceContextNotice] = React.useState<string | null>(null)
  const [preparingSourceContext, setPreparingSourceContext] =
    React.useState(false)
  const [sharingConversation, setSharingConversation] = React.useState(false)
  const [slashCommands, setSlashCommands] = React.useState<
    Array<{ name: string; description: string }>
  >([])
  const [composerModels, setComposerModels] =
    React.useState<ChatComposerModel[]>([])
  const [startupModelsLoading, setStartupModelsLoading] = React.useState(true)
  const [menuModelsLoading, setMenuModelsLoading] = React.useState(false)
  const [reconnectModelsLoading, setReconnectModelsLoading] = React.useState(false)
  const slashCommandsFetchedRef = React.useRef(false)
  const modelsFetchedRef = React.useRef(false)
  const chatMessageItemRefs = React.useRef<Record<string, HTMLDivElement | null>>(
    {}
  )
  const previousSelectedSourcesRef = React.useRef<string[]>(selectedSourceIds)
  const selectedSourceIdsRef = React.useRef<string[]>(selectedSourceIds)
  const effectiveSelectedSourceIdsRef = React.useRef<string[]>([])
  const temporarySourceScopeRef = React.useRef<TemporarySourceScope | null>(null)
  const suppressSourceContextWarningRef = React.useRef(false)
  const selectedSourcesInitializedRef = React.useRef(false)
  const retryAttemptTimestampsRef = React.useRef<number[]>([])
  const lastRetryBurstSignalRef = React.useRef(0)
  const duplicateSubmissionTrackerRef = React.useRef<{
    signature: string
    count: number
    lastAttemptAt: number
  }>({
    signature: "",
    count: 0,
    lastAttemptAt: 0
  })
  const workspaceSessionId = React.useMemo(
    () =>
      buildWorkspaceChatSessionKey(
        workspaceId || WORKSPACE_CONVERSATION_ID,
        workspaceChatReferenceId || workspaceId || WORKSPACE_CONVERSATION_ID
      ),
    [workspaceChatReferenceId, workspaceId]
  )
  const [noteCaptureSessionId, setNoteCaptureSessionId] = React.useState<string | null>(null)
  const checkpoint = useWorkspaceChatCheckpoint({
    workspaceId, workspaceReady: Boolean(storeHydrated && workspaceId),
    draft: composerDraft, setDraft: setComposerDraftState, chat,
    replaceRouteSearch: search => navigate({ pathname: location.pathname, search, hash: location.hash }, { replace: true, flushSync: true })
  })
  const { controller: checkpointController, setDraft: setCheckpointDraft } = checkpoint
  const recoveryReference = checkpoint.controller?.getReference()
  const reprepareRecovery = React.useCallback((turn: HistoryTurnRecovery) => {
    const current = checkpointController?.getCurrent()
    const reference = checkpointController?.getReference()
    if (turn.persistence !== "server" || !turn.logical_user_message_id ||
      !/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(turn.logical_user_message_id) ||
      current?.status !== "ready" || current.owner?.kind !== "native" || !current.owner.validate_lease() ||
      reference?.owner_key !== turn.owner_key || reference.conversation_id !== turn.conversation_id ||
      turn.conversation_id !== serverChatId || chat.temporaryChat) return
    pendingReprepareUUID.current = turn.logical_user_message_id
    setCheckpointDraft(turn.input_text)
  }, [checkpointController, setCheckpointDraft, serverChatId, chat.temporaryChat])
  const setComposerDraft = React.useCallback((value: string, origin: "edit" | "submit" = "edit") => {
    if (origin === "edit") pendingReprepareUUID.current = null
    setCheckpointDraft(value)
  }, [setCheckpointDraft])

  const captureNativeReferenceOwner = React.useCallback(() => {
    const owner = captureChatReferenceOwner()
    const current = checkpointController?.getCurrent()
    if (!owner?.isCurrent() || !checkpoint.fence()() || !serverChatId ||
      current?.status !== "ready" || current.owner?.kind !== "native" ||
      !current.owner.request_scope || !current.owner.validate_lease() ||
      serverChatMirrorOwnerKey({ requestScope: current.owner.request_scope }) !== owner.serverScopeKey ||
      current.owner.conversation_id !== serverChatId ||
      checkpointController?.getReference()?.conversation_id !== serverChatId) return
    return owner
  }, [captureChatReferenceOwner, checkpoint.fence, checkpointController, serverChatId])

  const saveOwnedChatSession = React.useCallback(
    (
      owner: NonNullable<ReturnType<typeof captureChatReferenceOwner>>,
      session: Parameters<typeof saveWorkspaceChatSession>[1],
      clear = false
    ) => {
      if (!owner.isCurrent()) return
      try {
        const captured = { ...owner, clear }
        if (checkpoint.active) {
          // The canonical checkpoint owns rows and draft; the route reads only a location hint.
          if (!workspaceId || !workspaceChatReferenceId) return
          saveResearchWorkspaceChatReference(workspaceId, workspaceChatReferenceId, session.serverChatId, captured)
        } else {
          if (getWorkspaceChatSession(workspaceSessionId)?.checkpoint) return
          saveWorkspaceChatSession(workspaceSessionId, session, captured)
        }
        messageApi.destroy("research-chat-reference-save")
      } catch {
        messageApi.error({
          key: "research-chat-reference-save",
          duration: 0,
          content: t(
            "playground:chat.referenceSaveFailed",
            "Your answer is retained in this session, but its saved chat could not be remembered for reload. Free browser storage before leaving this page."
          )
        })
      }
    },
    [
      checkpoint.active,
      getWorkspaceChatSession,
      messageApi,
      saveWorkspaceChatSession,
      t,
      workspaceId,
      workspaceChatReferenceId,
      workspaceSessionId
    ]
  )

  // Smart scroll for chat messages
  const {
    containerRef,
    isAutoScrollToBottom,
    autoScrollToBottom,
    hasUnseenMessages
  } = useSmartScroll(messages, streaming, 120)

  // Stage 3 (WP-04): windowed transcript rendering. Copies the proven
  // Sidepanel/Chat/body.tsx useVirtualizer wiring (overscan 3,
  // measureElement, stable getItemKey) onto the smart-scroll container, gated
  // by the same >100-row threshold the web Playground's VirtualChatTimeline
  // uses so short conversations keep plain flow layout. Stream
  // stick-to-bottom behavior is preserved by useSmartScroll above (its
  // messages-effect pins the container to the bottom during streaming, which
  // slides the virtual window to the end index where the streaming row
  // mounts).
  const chatVirtualizationEnabled =
    messages.length > CHAT_VIRTUALIZATION_MIN_MESSAGES
  const chatRowVirtualizer = useVirtualizer({
    count: messages.length,
    enabled: chatVirtualizationEnabled,
    getScrollElement: () => containerRef.current,
    getItemKey: (index) => stableMessageId(messages[index]),
    estimateSize: () => 120,
    overscan: 3,
    measureElement: (el) => el?.getBoundingClientRect().height || 120
  })
  const chatVirtualRows = chatVirtualizationEnabled
    ? chatRowVirtualizer.getVirtualItems()
    : null
  // Flow-layout rows for the non-virtualized path share the virtual row
  // shape so the transcript body below has a single render loop.
  const chatRenderRows: Array<{
    index: number
    key: React.Key
    start: number
  }> =
    chatVirtualRows ??
    messages.map((message, index) => ({
      index,
      key: stableMessageId(message),
      start: 0
    }))

  // Per-message retrieval diagnostics cache (WP-04): buildRetrievalDiagnostics
  // walks every source object per bot row. Memoizing by message id and
  // sources/generationInfo identity keeps streaming flushes (which replace
  // only the last message object, Stage 1) from recomputing diagnostics for
  // every older bot row. Cleared when the workspace session changes (see the
  // conversationInstanceId effect below).
  const retrievalDiagnosticsCacheRef = React.useRef(
    new Map<
      string,
      {
        sources: unknown
        generationInfo: unknown
        diagnostics: RetrievalDiagnostics | null
      }
    >()
  )
  const getRowRetrievalDiagnostics = React.useCallback((message: Message) => {
    if (!message.isBot) return null
    const key = stableMessageId(message)
    const cached = retrievalDiagnosticsCacheRef.current.get(key)
    if (
      cached &&
      cached.sources === message.sources &&
      cached.generationInfo === message.generationInfo
    ) {
      return cached.diagnostics
    }
    const diagnostics = buildRetrievalDiagnostics(
      message.sources,
      message.generationInfo
    )
    retrievalDiagnosticsCacheRef.current.set(key, {
      sources: message.sources,
      generationInfo: message.generationInfo,
      diagnostics
    })
    return diagnostics
  }, [])

  const sourceScopeSources = useSelectedSourceScopeSources()
  const queryableSelectedSources = React.useMemo(
    () =>
      sourceScopeSources.filter((source) =>
        isQueryableWorkspaceSource(source, statusGuardrailsEnabled)
      ),
    [sourceScopeSources, statusGuardrailsEnabled]
  )
  const effectiveSelectedSourceIds = React.useMemo(
    () => queryableSelectedSources.map((source) => source.id),
    [queryableSelectedSources]
  )
  const effectiveSelectedMediaIds = React.useMemo(
    () => queryableSelectedSources.map((source) => source.mediaId),
    [queryableSelectedSources]
  )
  const hasMessages = messages.length > 0
  const hasSelectedSources = sourceScopeSources.length > 0
  const hasQueryableSelectedSources = queryableSelectedSources.length > 0
  const nonQueryableSelectedSourceCount = Math.max(
    0,
    sourceScopeSources.length - queryableSelectedSources.length
  )
  const selectedBlockingProcessingSourceCount = React.useMemo(
    () =>
      sourceScopeSources.filter(
        (source) =>
          source.status === "processing" &&
          !isQueryableWorkspaceSource(source, statusGuardrailsEnabled)
      ).length,
    [sourceScopeSources, statusGuardrailsEnabled]
  )
  const selectedFailedSourceCount = React.useMemo(
    () =>
      sourceScopeSources.filter(
        (source) =>
          (source.status === "error" ||
            source.statusDetails?.lifecycleState === "failed") &&
          !isQueryableWorkspaceSource(source, statusGuardrailsEnabled)
      ).length,
    [sourceScopeSources, statusGuardrailsEnabled]
  )
  const buildChatWorkspaceTaskPrefill = React.useCallback((): WorkspaceAgentTaskPrefill => {
    const sourceContextSources = sourceScopeSources.slice(
      0,
      WORKSPACE_TASK_SOURCE_CONTEXT_LIMIT
    )
    const selectedSourceIdsForTask = sourceContextSources.map((source) => source.id)
    const selectedSourceTitles = sourceContextSources.map(
      (source) => source.title || source.id
    )
    const latestUserMessage =
      [...messages]
        .reverse()
        .find(
          (entry) =>
            !entry.isBot &&
            typeof entry.message === "string" &&
            entry.message.trim()
        )?.message || ""
    const draftInstructionText = composerRef.current?.getDraft().trim() || ""
    const taskInstructionText = draftInstructionText || latestUserMessage
    const latestUserMessagePreview = truncateWorkspaceTaskText(taskInstructionText)
    const usingDraftText = draftInstructionText.length > 0
    const descriptionLines = [
      t(
        "playground:chat.workspaceTaskDescriptionIntro",
        "Workspace task from chat."
      ),
      "",
      selectedSourceTitles.length > 0
        ? t("playground:chat.workspaceTaskSelectedSources", "Selected sources:")
        : t("playground:chat.workspaceTaskNoSources", "No selected sources."),
      ...selectedSourceTitles.map((title) => `- ${title}`),
      ...(latestUserMessagePreview
        ? [
            "",
            t(
              usingDraftText
                ? "playground:chat.workspaceTaskDraftInstructions"
                : "playground:chat.workspaceTaskLatestUserMessage",
              usingDraftText ? "Draft instructions:" : "Latest user message:"
            ),
            latestUserMessagePreview
          ]
        : []),
      "",
      t(
        "playground:chat.workspaceTaskApprovalNote",
        "Use existing approvals for tool, code, file, or sandbox actions."
      )
    ]

    return {
      title: t(
        "playground:chat.workspaceTaskTitle",
        "Investigate chat thread"
      ),
      description: descriptionLines.join("\n"),
      metadata: {
        entrypoint: "chat",
        workspaceId: workspaceId || null,
        selectedSourceIds: selectedSourceIdsForTask,
        selectedSourceTitles,
        selectedSourceCount: sourceScopeSources.length,
        messageCount: messages.length,
        latestUserMessagePreview: latestUserMessagePreview || null
      }
    }
  }, [messages, sourceScopeSources, t, workspaceId])

  const handleStartWorkspaceTask = React.useCallback(() => {
    onStartWorkspaceTask?.(buildChatWorkspaceTaskPrefill())
  }, [buildChatWorkspaceTaskPrefill, onStartWorkspaceTask])
  const sourceQueryabilityMessage =
    hasSelectedSources && !hasQueryableSelectedSources
      ? selectedBlockingProcessingSourceCount > 0 &&
        selectedFailedSourceCount === 0
        ? selectedBlockingProcessingSourceCount === 1
          ? t(
              "playground:chat.selectedSourceStillIndexing",
              "1 selected source is still indexing. Grounded mode will enable when extraction and indexing finish."
            )
          : t(
              "playground:chat.selectedSourcesStillIndexing",
              "{{count}} selected sources are still indexing. Grounded mode will enable when extraction and indexing finish.",
              { count: selectedBlockingProcessingSourceCount }
            )
        : selectedFailedSourceCount > 0 &&
          selectedBlockingProcessingSourceCount === 0
          ? selectedFailedSourceCount === 1
            ? t(
                "playground:chat.selectedSourceFailed",
                "1 selected source failed. Retry it from Sources or select another queryable source."
              )
            : t(
                "playground:chat.selectedSourcesFailed",
                "{{count}} selected sources failed. Retry them from Sources or select another queryable source.",
                { count: selectedFailedSourceCount }
              )
          : selectedBlockingProcessingSourceCount > 0 &&
            selectedFailedSourceCount > 0
            ? t(
                "playground:chat.selectedSourcesMixedUnavailable",
                "Selected sources are still indexing or failed. Grounded mode needs at least one queryable selected source."
              )
            : t(
                "playground:chat.selectedSourcesNotQueryable",
                "Selected sources are not queryable yet. You can keep chatting generally while extraction and indexing finish."
              )
      : hasQueryableSelectedSources && nonQueryableSelectedSourceCount > 0
        ? queryableSelectedSources.length === 1 &&
          nonQueryableSelectedSourceCount === 1
          ? t(
              "playground:chat.partialQueryableSourcesOneOne",
              "Grounded chat will use 1 queryable source. 1 selected source is still processing or failed."
            )
          : t(
              "playground:chat.partialQueryableSources",
              "Grounded chat will use {{queryableSelectedSourceCount}} queryable source(s). {{nonQueryableSelectedSourceCount}} selected source(s) are still processing or failed.",
              {
                queryableSelectedSourceCount: queryableSelectedSources.length,
                nonQueryableSelectedSourceCount
              }
            )
        : null

  const handleCreateFromTemplate = React.useCallback(
    (template: WorkspaceTemplatePreset) => {
      createNewWorkspace(template.workspaceName)
      setCurrentNote({
        id: undefined,
        title: template.noteTitle,
        content: template.noteContent,
        keywords: [...template.keywords],
        version: undefined,
        isDirty: true
      })
    },
    [createNewWorkspace, setCurrentNote]
  )

  const normalizedRagAdvancedOptions = React.useMemo(() => {
    return isRecord(ragAdvancedOptions) ? ragAdvancedOptions : {}
  }, [ragAdvancedOptions])
  const resolvedTopK = React.useMemo(() => {
    const value =
      typeof ragTopK === "number" && Number.isFinite(ragTopK)
        ? ragTopK
        : DEFAULT_RAG_SETTINGS.top_k
    return Math.max(1, Math.min(50, Math.round(value)))
  }, [ragTopK])
  const similarityThreshold = React.useMemo(() => {
    const raw = normalizedRagAdvancedOptions.min_score
    const value =
      typeof raw === "number" && Number.isFinite(raw)
        ? raw
        : DEFAULT_RAG_SETTINGS.min_score
    return Math.max(0, Math.min(1, value))
  }, [normalizedRagAdvancedOptions.min_score])
  const rerankingEnabled = React.useMemo(() => {
    const raw = normalizedRagAdvancedOptions.enable_reranking
    return typeof raw === "boolean"
      ? raw
      : DEFAULT_RAG_SETTINGS.enable_reranking
  }, [normalizedRagAdvancedOptions.enable_reranking])
  const requestedChatMode: ChatModePreference =
    preferredChatMode ?? (hasQueryableSelectedSources ? "rag" : "normal")
  const effectiveChatMode: ChatModePreference =
    hasQueryableSelectedSources && requestedChatMode === "rag" ? "rag" : "normal"
  const preparedSourceScope = JSON.stringify(
    queryableSelectedSources.map(({ id, mediaId, title }) => [id, mediaId, title])
  )

  React.useEffect(() => {
    pendingReprepareUUID.current = null
  }, [
    workspaceId, checkpoint.referenceId, recoveryReference?.owner_key,
    recoveryReference?.conversation_id, serverChatId, chat.temporaryChat,
    selectedModel, effectiveChatMode, preparedSourceScope, responseStyle,
    responseLength, includeFullSourceContents, ragTopK, ragAdvancedOptions
  ])

  React.useEffect(() => {
    if (hasQueryableSelectedSources || !includeFullSourceContents) return
    setIncludeFullSourceContents(false)
  }, [hasQueryableSelectedSources, includeFullSourceContents])

  const updateRagAdvancedOptions = React.useCallback(
    (patch: Record<string, unknown>) => {
      setRagAdvancedOptions({
        ...normalizedRagAdvancedOptions,
        ...patch
      })
    },
    [normalizedRagAdvancedOptions, setRagAdvancedOptions]
  )

  const handleTopKChange = (value: number | number[]) => {
    const raw = Array.isArray(value) ? value[0] : value
    if (typeof raw !== "number" || !Number.isFinite(raw)) return
    const nextTopK = Math.max(1, Math.min(50, Math.round(raw)))
    setRagTopK(nextTopK)
    updateRagAdvancedOptions({ top_k: nextTopK })
  }

  const handleSimilarityThresholdChange = (value: number | number[]) => {
    const raw = Array.isArray(value) ? value[0] : value
    if (typeof raw !== "number" || !Number.isFinite(raw)) return
    const nextThreshold = Math.max(0, Math.min(1, raw))
    updateRagAdvancedOptions({ min_score: Number(nextThreshold.toFixed(2)) })
  }

  const handleRerankingToggle = (checked: boolean) => {
    updateRagAdvancedOptions({ enable_reranking: checked })
  }

  const handleSwitchMessageVariant = React.useCallback(
    (messageIndex: number, direction: "prev" | "next") => {
      setMessages((previousMessages) => {
        if (!Array.isArray(previousMessages)) return previousMessages
        const targetMessage = previousMessages[messageIndex] as Message | undefined
        if (!targetMessage || !targetMessage.isBot) return previousMessages

        const variants = normalizeMessageVariants(targetMessage)
        if (variants.length <= 1) return previousMessages

        const resolvedIndex =
          typeof targetMessage.activeVariantIndex === "number"
            ? Math.max(
                0,
                Math.min(targetMessage.activeVariantIndex, variants.length - 1)
              )
            : variants.length - 1
        const nextIndex =
          direction === "prev"
            ? Math.max(0, resolvedIndex - 1)
            : Math.min(variants.length - 1, resolvedIndex + 1)
        if (nextIndex === resolvedIndex) {
          return previousMessages
        }

        const nextVariant = variants[nextIndex]
        if (!nextVariant) return previousMessages

        const nextMessages = [...previousMessages]
        nextMessages[messageIndex] = applyVariantToMessage(
          {
            ...targetMessage,
            variants
          },
          nextVariant,
          nextIndex
        )
        return nextMessages
      })
    },
    [setMessages]
  )

  const handleCreateChatBranch = React.useCallback(
    (message: Message) => {
      if (!message.id) return
      if (message.messageType?.startsWith("compare:")) {
        const modelId = message.modelId || message.modelName
        if (!modelId || !message.clusterId) return
        void createChatBranch(message.id, {model_id: modelId, cluster_id: message.clusterId})
        return
      }
      void createChatBranch(message.id)
    },
    [createChatBranch]
  )

  React.useEffect(() => {
    if (!hasQueryableSelectedSources && showAdvancedRagSettings) {
      setShowAdvancedRagSettings(false)
    }
  }, [hasQueryableSelectedSources, showAdvancedRagSettings])

  React.useEffect(() => {
    let isMounted = true
    void fetchChatModels({ returnEmpty: true })
      .then((models) => {
        if (!isMounted) return
        setComposerModels(Array.isArray(models) ? models : [])
      })
      .catch(() => {
        if (!isMounted) return
        setComposerModels([])
      })
      .finally(() => {
        if (isMounted) setStartupModelsLoading(false)
      })

    return () => {
      isMounted = false
    }
  }, [])

  React.useEffect(() => {
    selectedSourceIdsRef.current = selectedSourceIds
  }, [selectedSourceIds])

  React.useEffect(() => {
    effectiveSelectedSourceIdsRef.current = effectiveSelectedSourceIds
  }, [effectiveSelectedSourceIds])

  React.useEffect(() => {
    temporarySourceScopeRef.current = temporarySourceScope
  }, [temporarySourceScope])

  React.useEffect(() => {
    if (!temporarySourceScope) return
    if (selectedSourceIds.includes(temporarySourceScope.sourceId)) return
    setTemporarySourceScope(null)
  }, [selectedSourceIds, temporarySourceScope])

  const applyScopedSelection = React.useCallback(
    (nextSelectedSourceIds: string[]) => {
      suppressSourceContextWarningRef.current = true
      setSelectedSourceIds(nextSelectedSourceIds)
    },
    [setSelectedSourceIds]
  )

  const restoreTemporaryScope = React.useCallback(
    (reason: "manual" | "auto", explicitScope?: TemporarySourceScope) => {
      const activeScope = explicitScope ?? temporarySourceScopeRef.current
      if (!activeScope) return

      applyScopedSelection(activeScope.previousSelectedSourceIds)
      if (typeof useWorkspaceStore.setState === "function") {
        useWorkspaceStore.setState({
          selectedSourceFolderIds: activeScope.previousSelectedSourceFolderIds
        })
      }
      setPreferredChatMode(activeScope.previousPreferredChatMode)
      setTemporarySourceScope(null)

      if (reason === "manual") {
        messageApi.info({
          duration: 3,
          content: t(
            "playground:chat.dragScopedRestored",
            "Restored your previous source selection."
          )
        })
      }
    },
    [applyScopedSelection, messageApi, t]
  )

  React.useEffect(() => {
    if (!selectedSourcesInitializedRef.current) {
      previousSelectedSourcesRef.current = effectiveSelectedSourceIds
      selectedSourcesInitializedRef.current = true
      return
    }

    if (suppressSourceContextWarningRef.current) {
      suppressSourceContextWarningRef.current = false
      previousSelectedSourcesRef.current = effectiveSelectedSourceIds
      return
    }

    const previous = previousSelectedSourcesRef.current
    const removedSourceCount = previous.filter(
      (sourceId) => !effectiveSelectedSourceIds.includes(sourceId)
    ).length

    if (removedSourceCount > 0 && hasMessages) {
      messageApi.info({
        key: WORKSPACE_SOURCE_CONTEXT_WARNING_KEY,
        duration: 4,
        content: t(
          "playground:chat.sourceContextChangedWarning",
          "Source context changed. Previous answers may reference sources no longer selected."
        )
      })
    }

    previousSelectedSourcesRef.current = effectiveSelectedSourceIds
  }, [effectiveSelectedSourceIds, hasMessages, messageApi, t])

  // Sync selected sources + user mode preference with RAG context
  React.useEffect(() => {
    const mediaIds = effectiveSelectedMediaIds
    const hasScopedMediaIds = mediaIds.length > 0
    const autoMode: ChatModePreference = hasScopedMediaIds ? "rag" : "normal"
    const resolvedMode = preferredChatMode ?? autoMode
    const nextMode: ChatModePreference =
      hasScopedMediaIds && resolvedMode === "rag" ? "rag" : "normal"

    if (nextMode === "rag") {
      setRagMediaIds(mediaIds)
      setChatMode("rag")
      setFileRetrievalEnabled(true)
    } else {
      setRagMediaIds(null)
      setChatMode("normal")
      setFileRetrievalEnabled(false)
    }
  }, [
    effectiveSelectedMediaIds,
    preferredChatMode,
    setChatMode,
    setFileRetrievalEnabled,
    setRagMediaIds
  ])

  const skipLegacySave = React.useRef(false)
  React.useLayoutEffect(() => {
    setSubmitError(null)
    if (checkpoint.active || !workspaceId || storeHydrated === false) return
    // The first render after a switch still carries the outgoing chat's rows.
    skipLegacySave.current = true
    const nextSession = getWorkspaceChatSession(workspaceSessionId)
    const legacySession = nextSession?.checkpoint ? null : nextSession
    setMessages(legacySession?.messages ?? [])
    setHistory(legacySession?.history ?? [])
    setHistoryId(legacySession?.historyId ?? null, { preserveServerChatId: true })
    setServerChatId(legacySession?.serverChatId ?? null)
    setStreaming(false)
    setIsProcessing(false)
  }, [
    checkpoint.active,
    getWorkspaceChatSession,
    setHistory,
    setHistoryId,
    setIsProcessing,
    setMessages,
    setServerChatId,
    setStreaming,
    storeHydrated,
    workspaceId,
    workspaceSessionId
  ])

  React.useLayoutEffect(() => {
    if (chat.temporaryChat || !workspaceId || storeHydrated === false) return
    if (skipLegacySave.current) {
      skipLegacySave.current = false
      return
    }
    const owner = checkpoint.active ? captureNativeReferenceOwner() : captureChatReferenceOwner()
    if (owner) saveOwnedChatSession(owner, { messages, history, historyId, serverChatId })
  }, [
    captureChatReferenceOwner, captureNativeReferenceOwner, chat.temporaryChat, checkpoint.active, history, historyId,
    messages, saveOwnedChatSession, serverChatId, storeHydrated, workspaceId, workspaceSessionId
  ])

  // Chat search focus targets may point at a row outside the virtualized
  // window (WP-04): scroll its index into range first. The range change
  // re-mounts the row and re-runs this effect (chatFocusTargetInRange flips),
  // which then reveals and highlights the mounted element as before.
  const chatFocusTargetIndex = React.useMemo(() => {
    const messageId = chatFocusTarget?.messageId
    if (!messageId) return -1
    return messages.findIndex(
      (message, index) =>
        getWorkspaceChatSearchMessageId(message, index) === messageId
    )
  }, [chatFocusTarget?.messageId, messages])
  const chatFocusTargetInRange =
    !chatVirtualizationEnabled ||
    (chatVirtualRows?.some((row) => row.index === chatFocusTargetIndex) ??
      false)

  React.useEffect(() => {
    const targetMessageId = chatFocusTarget?.messageId
    if (!targetMessageId) return

    if (chatFocusTargetIndex >= 0 && !chatFocusTargetInRange) {
      chatRowVirtualizer.scrollToIndex(chatFocusTargetIndex, {
        align: "center"
      })
      return
    }

    const targetElement = chatMessageItemRefs.current[targetMessageId]
    if (!targetElement) {
      clearChatFocusTarget()
      return
    }

    const revealTimer = window.setTimeout(() => {
      targetElement.scrollIntoView({ behavior: smoothScrollBehavior(), block: "nearest" })
      setHighlightedChatMessageId(targetMessageId)
      clearChatFocusTarget()
    }, 0)
    const highlightTimer = window.setTimeout(() => {
      setHighlightedChatMessageId((current) =>
        current === targetMessageId ? null : current
      )
    }, 1800)

    return () => {
      window.clearTimeout(revealTimer)
      window.clearTimeout(highlightTimer)
    }
  }, [
    chatFocusTarget,
    chatFocusTargetIndex,
    chatFocusTargetInRange,
    chatRowVirtualizer,
    clearChatFocusTarget
  ])

  const captureRequests = React.useRef(new Set<AbortController>())
  React.useEffect(
    () => () => {
      for (const controller of captureRequests.current) controller.abort()
      captureRequests.current.clear()
    },
    [workspaceId, workspaceChatReferenceId]
  )

  const withCurrentCaptureHeads = async (
    action: (
      options?: ScopedRequestOptions,
      assertCurrent?: () => void,
      controller?: AbortController
    ) => Promise<boolean>
  ): Promise<boolean> => {
    const viewIsCurrent = checkpoint.controller?.fence() ?? (() => true)
    const captures = queryableSelectedSources.filter((source) => source.webCapture)
    if (!captures.length) return action()
    const controller = new AbortController()
    captureRequests.current.add(controller)
    let scope: Awaited<ReturnType<typeof loadServicePromptSnapshot>> | undefined
    const initial = useWorkspaceStore.getState()
    const effectiveSelection = (
      state: ReturnType<typeof useWorkspaceStore.getState>
    ) => {
      const ids = new Set([
        ...state.selectedSourceIds,
        ...collectSelectedFolderSourceIds(
          state.selectedSourceFolderIds ?? [],
          state.sourceFolders ?? [],
          state.sourceFolderMemberships ?? []
        )
      ])
      return JSON.stringify(
        state.sources
          .filter((source) => ids.has(source.id) && isQueryableWorkspaceSource(source, statusGuardrailsEnabled))
          .map((source) => source.id)
      )
    }
    const initialEffectiveSelection = effectiveSelection(initial)
    const retire = () => controller.abort()
    const selection = JSON.stringify([
      initial.selectedSourceIds,
      initial.selectedSourceFolderIds
    ])
    const assertCurrent = () => {
      const current = useWorkspaceStore.getState()
      if (
        controller.signal.aborted ||
        scope?.scopeSignal.aborted ||
        scope?.scopeInvalidatedSignal.aborted ||
        effectiveSelection(current) !== initialEffectiveSelection ||
        current.workspaceId !== workspaceId ||
        current.workspaceChatReferenceId !== initial.workspaceChatReferenceId ||
        JSON.stringify([
          current.selectedSourceIds,
          current.selectedSourceFolderIds
        ]) !== selection ||
        captures.some(
          (source) =>
            !current.sources.some(
              (item) =>
                item.id === source.id &&
                item.mediaId === source.mediaId &&
                item.webCapture === source.webCapture
            )
        )
      )
        throw new Error(
          "Research source selection or account changed. Retry your question."
        )
    }
    const stop = useWorkspaceStore.subscribe(() => {
      try {
        assertCurrent()
      } catch {
        controller.abort()
      }
    })
    try {
      scope = await loadServicePromptSnapshot([], { signal: controller.signal })
      scope.scopeSignal.addEventListener("abort", retire, { once: true })
      assertCurrent()
      const options = {
        requestScope: scope.requestScope,
        signal: scope.scopeSignal
      }
      for (const source of captures) {
        await assertWebCaptureHeadCurrent(source, workspaceId!, options)
        assertCurrent()
      }
      if (!viewIsCurrent()) return false
      return await action(options, assertCurrent, controller)
    } catch (reason) {
      if (reason instanceof WebCaptureNotCurrentError) {
        try {
          assertCurrent()
        } catch {
          return false
        }
        const source = captures.find((item) => item.id === reason.sourceId)
        if (source) {
          // Publish while current, before the error setter retires selection.
          setSubmitError("Snapshot changed outside refresh")
          useWorkspaceStore
            .getState()
            .setSourceStatusById(
              source.id,
              "error",
              "Snapshot changed outside refresh",
              undefined,
              { statusReason: "capture_head_changed", retryEligible: false }
            )
          return false
        }
      }
      if (!controller.signal.aborted)
        setSubmitError(
          reason instanceof Error
            ? reason.message
            : "Snapshot changed outside refresh"
        )
      return false
    } finally {
      scope?.scopeSignal.removeEventListener("abort", retire)
      scope?.release()
      stop()
      captureRequests.current.delete(controller)
    }
  }

  const buildFullSourceContextPrompt = React.useCallback(
    async (
      message: string,
      responsePresetInstruction?: string | null,
      options?: ScopedRequestOptions,
      assertCurrent: () => void = () => {}
    ): Promise<{ message: string; focusedRetrieval?: boolean }> => {
      setSourceContextNotice(null)
      const messageWithResponsePreset = responsePresetInstruction
        ? `${responsePresetInstruction}\n\nUser question: ${message}`
        : message

      if (!includeFullSourceContents || queryableSelectedSources.length === 0) {
        return { message: messageWithResponsePreset }
      }

      setPreparingSourceContext(true)

      try {
        const detailResults = await Promise.allSettled(
          queryableSelectedSources.map(async (source) => {
            if (source.webCapture) {
              if (!options) throw new Error("Capture scope unavailable")
              await assertWebCaptureHeadCurrent(source, workspaceId!, options)
              assertCurrent()
              const version = await tldwClient.getMediaDocumentVersion(
                source.mediaId,
                source.webCapture.versionNumber,
                options
              )
              assertCurrent()
              if (
                version.uuid !== source.webCapture.versionUuid ||
                version.version_number !== source.webCapture.versionNumber ||
                typeof version.content !== "string"
              )
                throw new WebCaptureNotCurrentError(
                  "Snapshot changed outside refresh",
                  source.id
                )
              const digest = await sha256Text(version.content)
              assertCurrent()
              if (digest !== source.webCapture.contentSha256)
                throw new WebCaptureNotCurrentError(
                  "Snapshot changed outside refresh",
                  source.id
                )
              return { source, fullText: version.content }
            }
            // WP-45: reuse already-ingested source text from the workspace
            // store; only misses hit the network.
            const resolvedContent = await resolveSourceContentText(
              source.mediaId,
              options
            )
            assertCurrent()
            return {
              source,
              fullText: resolvedContent.text
            }
          })
        )

        assertCurrent()
        const captureFailure = detailResults.find(
          (result, index) =>
            result.status === "rejected" &&
            queryableSelectedSources[index].webCapture
        )
        if (captureFailure?.status === "rejected") throw captureFailure.reason
        const resolvedSourceContexts: Array<{
          source: WorkspaceSource
          fullText: string
        }> = []
        let skippedSourceCount = 0

        for (const detailResult of detailResults) {
          if (detailResult.status !== "fulfilled") {
            skippedSourceCount += 1
            continue
          }

          if (!detailResult.value.fullText) {
            skippedSourceCount += 1
            continue
          }

          resolvedSourceContexts.push(detailResult.value)
        }

        if (resolvedSourceContexts.length === 0) {
          messageApi.warning(
            t(
              "playground:chat.fullSourceContextUnavailable",
              "Couldn't load full source contents; sending your question without inline source text."
            )
          )
          return { message: messageWithResponsePreset }
        }

        if (skippedSourceCount > 0) {
          messageApi.info(
            t(
              "playground:chat.partialSourceContextLoaded",
              "Loaded full content for {{loaded}} source(s); {{skipped}} source(s) had no extracted text yet.",
              {
                loaded: resolvedSourceContexts.length,
                skipped: skippedSourceCount
              }
            )
          )
        }

        if (resolvedSourceContexts.reduce((total, item) => total + item.fullText.length, 0) > 18000) {
          setSourceContextNotice(t(
            "playground:chat.longSourceUsesRetrieval",
            "This source is too long for one answer. Searching relevant passages; use Studio chapter summaries to cover the whole document."
          ))
          return { message: messageWithResponsePreset, focusedRetrieval: true }
        }

        const fullSourceBlock = resolvedSourceContexts
          .map(({ source, fullText }) => {
            const sourceHeader = `Source ${source.mediaId}: ${source.title}`
            return `<<SOURCE START: ${sourceHeader}>>\n${fullText}\n<<SOURCE END: ${sourceHeader}>>`
          })
          .join("\n\n")

        return { message: [
          t(
            "playground:chat.fullSourceContextInstruction",
            "Use the complete source contents below when answering the user question."
          ),
          t(
            "playground:chat.fullSourceContextCitationInstruction",
            "When relevant, cite source titles directly."
          ),
          ...(responsePresetInstruction ? [responsePresetInstruction] : []),
          "",
          fullSourceBlock,
          "",
          `${t("playground:chat.fullSourceContextQuestionLabel", "User question")}: ${message}`
        ].join("\n") }
      } catch (reason) {
        assertCurrent()
        if (queryableSelectedSources.some((source) => source.webCapture))
          throw reason
        messageApi.warning(
          t(
            "playground:chat.fullSourceContextFailed",
            "Failed to fetch full source contents; sending your question without inline source text."
          )
        )
        return { message: messageWithResponsePreset }
      } finally {
        setPreparingSourceContext(false)
      }
    },
    [
      includeFullSourceContents,
      messageApi,
      queryableSelectedSources,
      t,
      workspaceId
    ]
  )

  const buildResponsePresetInstruction = React.useCallback(() => {
    const instructions = [
      CHAT_RESPONSE_STYLE_OPTIONS.find((option) => option.value === responseStyle)
        ?.instruction,
      CHAT_RESPONSE_LENGTH_OPTIONS.find((option) => option.value === responseLength)
        ?.instruction
    ].filter((value): value is string => Boolean(value))

    if (instructions.length === 0) return null
    return `Response preference: ${instructions.join(" ")}`
  }, [responseLength, responseStyle])

  const handleSubmit = async (message: string): Promise<boolean> => {
    if (preparingSourceContext || selectedModelIsLoading) return false
    const durableCheckpoint = checkpoint.active && !chat.temporaryChat
    if (durableCheckpoint && (!storeHydrated || !workspaceId || !workspaceChatReferenceId || checkpoint.restoring)) return false
    const isCurrent = checkpoint.fence()
    const viewIsCurrent = checkpoint.controller?.fence() ?? (() => true)
    const reprepareUUID = pendingReprepareUUID.current
    const reference = checkpointController?.getReference()
    const recovery = reprepareUUID ? checkpointController?.recoveries.find(({ turn }) =>
      turn.persistence === "server" && turn.logical_user_message_id === reprepareUUID &&
      turn.owner_key === reference?.owner_key && turn.conversation_id === serverChatId)?.turn : undefined
    const submissionOwner = captureChatReferenceOwner()
    if (
      typeof selectedModel !== "string" ||
      selectedModel.trim().length === 0
    ) {
      messageApi.warning(
        t(
          "playground:chat.selectModelBeforeSending",
          "Select a chat model before sending."
        )
      )
      return false
    }

    let actionChatCapability = chatCapability
    if (
      statusGuardrailsEnabled &&
      onRefreshResearchWorkspaceCapabilities &&
      (researchWorkspaceCapabilitiesStale || !actionChatCapability)
    ) {
      try {
        actionChatCapability = getCapability(
          await onRefreshResearchWorkspaceCapabilities(),
          "chat"
        )
      } catch {
        // Keep the existing snapshot; connection errors are handled by submit.
      }
    }
    if (!isCurrent() || !viewIsCurrent()) return false

    if (statusGuardrailsEnabled && actionChatCapability?.mode === "block") {
      const capabilityMessage = getCapabilityCopy(actionChatCapability, "Chat")
      if (capabilityMessage) {
        messageApi.warning(capabilityMessage)
      }
      return false
    }

    const normalizedMessage = message.trim().replace(/\s+/g, " ").toLowerCase()
    const sourceScopeSignature = [...effectiveSelectedSourceIdsRef.current]
      .sort((a, b) => a.localeCompare(b))
      .join(",")
    const submissionSignature = `${effectiveChatMode}|${sourceScopeSignature}|${normalizedMessage}`
    const now = Date.now()
    const duplicateState = duplicateSubmissionTrackerRef.current
    const isDuplicateAttempt =
      duplicateState.signature === submissionSignature &&
      now - duplicateState.lastAttemptAt <= DUPLICATE_SUBMISSION_WINDOW_MS

    if (isDuplicateAttempt) {
      const nextCount = duplicateState.count + 1
      duplicateSubmissionTrackerRef.current = {
        signature: submissionSignature,
        count: nextCount,
        lastAttemptAt: now
      }
      if (statusGuardrailsEnabled && nextCount === 2) {
        void trackResearchWorkspaceTelemetry({
          type: "confusion_duplicate_submission",
          workspace_id: workspaceSessionId || null,
          duplicate_count: nextCount,
          window_ms: DUPLICATE_SUBMISSION_WINDOW_MS,
          source_scope_count: effectiveSelectedSourceIdsRef.current.length,
          message_length: normalizedMessage.length
        })
      }
    } else {
      duplicateSubmissionTrackerRef.current = {
        signature: submissionSignature,
        count: 1,
        lastAttemptAt: now
      }
    }

    setSubmitError(null)
    return withCurrentCaptureHeads(
      async (options, assertCurrent = () => {}, controller) => {
        try {
          const tldwTurn = durableCheckpoint
            ? { user_message_id: reprepareUUID ?? crypto.randomUUID() }
            : undefined
          const responsePresetInstruction = buildResponsePresetInstruction()
          // Recovery input already contains its response preset and source context.
          const preparedMessage = recovery?.input_text === message
            ? { message, focusedRetrieval: false }
            : await buildFullSourceContextPrompt(
                message,
                responsePresetInstruction,
                options,
                assertCurrent
              )
          if (!isCurrent() || !viewIsCurrent()) return false
          if (tldwTurn && reprepareUUID && recovery?.input_text !== preparedMessage.message) {
            tldwTurn.user_message_id = crypto.randomUUID()
            if (pendingReprepareUUID.current === reprepareUUID) pendingReprepareUUID.current = null
          }
          if (options) {
            for (const source of queryableSelectedSources.filter(
              (item) => item.webCapture
            )) {
              await assertWebCaptureHeadCurrent(source, workspaceId!, options)
              assertCurrent()
            }
          }
          assertCurrent()
          if (!isCurrent() || !viewIsCurrent()) return false
          const submitResult = await onSubmit({
            message: preparedMessage.message,
            ragQuery: message,
            image: "",
            ...(preparedMessage.focusedRetrieval || tldwTurn ? {
              requestOverrides: {
                ...(preparedMessage.focusedRetrieval ? {
                  fileRetrievalEnabled: true,
                  ragMediaIds: queryableSelectedSources.map(source => source.mediaId)
                } : {}),
                ...(tldwTurn ? { tldwTurn } : {})
              }
            } : {}),
            ...(controller ? { controller, assertCurrent } : {})
          })
          if (!isCurrent()) return false
          if (
            submitResult &&
            typeof submitResult === "object" &&
            "status" in submitResult &&
            (submitResult as { status?: unknown }).status !== "submitted"
          ) {
            if (submitResult.status === "skipped" && submissionOwner?.isCurrent()) {
              if ("discardedMessageIds" in submitResult && Array.isArray(submitResult.discardedMessageIds)) {
                const discarded = new Set(submitResult.discardedMessageIds.filter((id): id is string => typeof id === "string"))
                setMessages(previous => previous.filter(row => !discarded.has(row.id)))
              }
              setSourceContextNotice(t(
                "playground:chat.preparationChanged",
                "Your sources or chat changed before answering. Review your selection and send the question again."
              ))
            }
            return false
          }
          pendingReprepareUUID.current = null
          const activeScope = temporarySourceScopeRef.current
          if (activeScope) {
            const selectedIds = selectedSourceIdsRef.current
            const isStillScopedToDroppedSource =
              selectedIds.length === 1 &&
              selectedIds[0] === activeScope.sourceId
            if (isStillScopedToDroppedSource) {
              restoreTemporaryScope("auto", activeScope)
            }
          }
          return true
        } catch (reason) {
          if (!isCurrent()) return false
          if (options) throw reason
          setSubmitError(
            t(
              "playground:chat.connectionError",
              "Unable to reach server. Please check your connection and retry."
            )
          )
          return false
        }
      }
    )
  }

  React.useEffect(() => {
    if (typeof window === "undefined") return

    const onDiscussArtifact = (event: Event) => {
      const customEvent = event as CustomEvent<WorkspaceDiscussArtifactDetail>
      const detail = customEvent.detail
      if (!detail || typeof detail.content !== "string") return

      const trimmedContent = detail.content.trim()
      if (!trimmedContent) return
      onRequestChat?.()
      const excerpt =
        trimmedContent.length > 6000
          ? `${trimmedContent.slice(0, 6000)}\n\n[truncated]`
          : trimmedContent

      const prompt = [
        `I generated this ${detail.artifactType.replaceAll("_", " ")} in Studio:`,
        `Title: ${detail.title}`,
        "",
        excerpt,
        "",
        "Please review it, identify gaps, and suggest concrete improvements."
      ].join("\n")

      void handleSubmit(prompt)
    }

    window.addEventListener(WORKSPACE_DISCUSS_EVENT, onDiscussArtifact)
    return () => {
      window.removeEventListener(WORKSPACE_DISCUSS_EVENT, onDiscussArtifact)
    }
  }, [handleSubmit, onRequestChat])

  const handleDropZoneDragOver = React.useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      const hasWorkspaceSource =
        event.dataTransfer.types.includes(WORKSPACE_SOURCE_DRAG_TYPE) ||
        Boolean(event.dataTransfer.getData(WORKSPACE_SOURCE_DRAG_TYPE))
      if (!hasWorkspaceSource) return
      event.preventDefault()
      event.dataTransfer.dropEffect = "copy"
      if (!dropZoneActive) {
        setDropZoneActive(true)
      }
    },
    [dropZoneActive]
  )

  const handleDropZoneDragLeave = React.useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      const nextTarget = event.relatedTarget as Node | null
      if (nextTarget && event.currentTarget.contains(nextTarget)) {
        return
      }
      setDropZoneActive(false)
    },
    []
  )

  const handleDropZoneDrop = React.useCallback(
    (event: React.DragEvent<HTMLDivElement>) => {
      event.preventDefault()
      setDropZoneActive(false)

      const payload = parseWorkspaceSourceDragPayload(
        event.dataTransfer.getData(WORKSPACE_SOURCE_DRAG_TYPE)
      )
      if (!payload) return

      setTemporarySourceScope({
        sourceId: payload.sourceId,
        sourceTitle: payload.title,
        previousSelectedSourceIds: [...selectedSourceIdsRef.current],
        previousSelectedSourceFolderIds: [...selectedSourceFolderIds],
        previousPreferredChatMode: preferredChatMode
      })
      // ADR-145: Clear folder selections so dropped-source scoping is truly isolated.
      if (typeof useWorkspaceStore.setState === "function") {
        useWorkspaceStore.setState({ selectedSourceFolderIds: [] })
      }
      applyScopedSelection([payload.sourceId])
      setPreferredChatMode("rag")
      // Seed a prompt only when composer is empty; never clobber an in-progress draft.
      if (!composerRef.current?.getDraft().trim()) {
        composerRef.current?.seed(
          t(
            "playground:chat.dragScopedPromptTemplate",
            'Using "{{title}}", summarize the key findings with citations.',
            { title: payload.title }
          ).replace("{{title}}", payload.title)
        )
      }

      messageApi.info({
        duration: 3,
        content: t(
          "playground:chat.dragScopedInfo",
          'Scoped chat context to "{{title}}" (existing draft preserved).',
          { title: payload.title }
        ).replace("{{title}}", payload.title)
      })
    },
    [applyScopedSelection, messageApi, preferredChatMode, t]
  )

  const handleClearChat = () => {
    if (!hasMessages) return
    const nativeClear = checkpointController?.getCurrent().owner?.kind === "native" && !chat.temporaryChat
    const owner = nativeClear ? captureNativeReferenceOwner() : captureChatReferenceOwner()
    const checkpointIsCurrent = checkpoint.fence()
    const selectionIsCurrent = checkpointController?.fence()
    const isCurrent = () =>
      (checkpoint.active ? checkpointIsCurrent() : Boolean(owner?.isCurrent())) &&
      (selectionIsCurrent?.() ?? true)
    if (!isCurrent()) return

    Modal.confirm({
      title: t("playground:chat.clearTitle", "Clear chat?"),
      content: t(
        "playground:chat.clearMessage",
        "This will remove all messages in this workspace chat."
      ),
      okText: t("common:clear", "Clear"),
      cancelText: t("common:cancel", "Cancel"),
      onOk: () => {
        if (!isCurrent()) return
        const restoreNative = nativeClear ? checkpoint.clearChat() : null
        if (nativeClear && !restoreNative) return
        const previousMessages = [...messages]
        const previousHistory = [...history]
        const previousHistoryId = historyId
        const previousServerChatId = serverChatId

        const undoHandle = scheduleWorkspaceUndoAction({
          apply: () => {
            if (restoreNative) {
              setSubmitError(null)
              if (owner) saveOwnedChatSession(owner, { messages: [], history: [], historyId: null, serverChatId: null }, true)
              return
            }
            if (!isCurrent()) return
            setMessages([])
            setHistory([])
            setHistoryId(null, { preserveServerChatId: true })
            setServerChatId(null)
            setStreaming(false)
            setIsProcessing(false)
            setSubmitError(null)
            if (!checkpoint.active && owner && !chat.temporaryChat) {
              saveOwnedChatSession(owner, { messages: [], history: [], historyId: null, serverChatId: null }, true)
            }
          },
          undo: () => {
            if (restoreNative) {
              void restoreNative().then(restored => {
                if (restored === true) messageApi.success(t("playground:chat.restored", "Chat restored"))
                else if (restored === "failed") messageApi.error(t("playground:chat.restoreFailed", "Chat could not be restored."))
              })
              return
            }
            if (!isCurrent()) return
            setMessages(previousMessages)
            setHistory(previousHistory)
            setHistoryId(previousHistoryId, { preserveServerChatId: true })
            setServerChatId(previousServerChatId)
            setStreaming(false)
            setIsProcessing(false)
            setSubmitError(null)
            if (!checkpoint.active && owner && !chat.temporaryChat) {
              saveOwnedChatSession(owner, {
                messages: previousMessages,
                history: previousHistory,
                historyId: previousHistoryId,
                serverChatId: previousServerChatId
              })
            }
          }
        })

        const undoMessageKey = `workspace-chat-clear-undo-${undoHandle.id}`
        const maybeOpen = (
          messageApi as { open?: (config: unknown) => void }
        ).open
        const clearContent = t("playground:chat.cleared", "Chat cleared.")
        const messageConfig = {
          key: undoMessageKey,
          type: "warning",
          duration: WORKSPACE_UNDO_WINDOW_MS / 1000,
          content: renderWorkspaceMessageActionContent(
            clearContent,
            <Button
              size="small"
              type="link"
              onClick={() => {
                if ((restoreNative || isCurrent()) && undoWorkspaceAction(undoHandle.id) && !restoreNative) {
                  messageApi.success(
                    t("playground:chat.restored", "Chat restored")
                  )
                }
                messageApi.destroy(undoMessageKey)
              }}
            >
              {t("common:undo.action", "Undo")}
            </Button>
          )
        }
        if (typeof maybeOpen === "function") {
          maybeOpen(messageConfig)
        } else {
          const maybeWarning = (
            messageApi as { warning?: (content: string) => void }
          ).warning
          if (typeof maybeWarning === "function") {
            maybeWarning(clearContent)
          }
        }
      }
    })
  }

  const handleDeleteMessageWithUndo = React.useCallback(
    async (messageIndex: number) => {
      if (!Number.isInteger(messageIndex) || messageIndex < 0) return
      const owner = captureChatReferenceOwner()
      const checkpointIsCurrent = checkpoint.fence()
      const selectionIsCurrent = checkpointController?.fence()
      const isCurrent = () =>
        checkpoint.active ? checkpointIsCurrent() : Boolean(owner?.isCurrent())
      if (!isCurrent() || selectionIsCurrent?.() === false) return false
      const previousMessages = [...messages]
      const previousHistory = [...history]
      const previousHistoryId = historyId
      const previousServerChatId = serverChatId
      if (!previousMessages[messageIndex]) return

      const accepted = await deleteMessage(messageIndex)
      if (accepted === false || !isCurrent()) return false
      // A canonical server tombstone cannot be undone by restoring browser rows.
      if (previousServerChatId) return true
      if (selectionIsCurrent?.() === false) return false

      const undoHandle = scheduleWorkspaceUndoAction({
        apply: () => {},
        undo: () => {
          if (!isCurrent() || selectionIsCurrent?.() === false) return
          setMessages(previousMessages)
          setHistory(previousHistory)
          setHistoryId(previousHistoryId, { preserveServerChatId: true })
          setServerChatId(previousServerChatId)
          setStreaming(false)
          setIsProcessing(false)
          setSubmitError(null)
        }
      })

      const undoMessageKey = `workspace-message-delete-undo-${undoHandle.id}`
      const maybeOpen = (
        messageApi as { open?: (config: unknown) => void }
      ).open
      const deleteContent = t(
        "playground:chat.messageDeleted",
        "Message deleted."
      )
      const messageConfig = {
        key: undoMessageKey,
        type: "warning",
        duration: WORKSPACE_UNDO_WINDOW_MS / 1000,
        content: renderWorkspaceMessageActionContent(
          deleteContent,
          <Button
            size="small"
            type="link"
            onClick={() => {
              if (isCurrent() && selectionIsCurrent?.() !== false && undoWorkspaceAction(undoHandle.id)) {
                messageApi.success(
                  t("playground:chat.messageRestored", "Message restored")
                )
              }
              messageApi.destroy(undoMessageKey)
            }}
          >
            {t("common:undo.action", "Undo")}
          </Button>
        )
      }
      if (typeof maybeOpen === "function") {
        maybeOpen(messageConfig)
      } else {
        const maybeWarning = (
          messageApi as { warning?: (content: string) => void }
        ).warning
        if (typeof maybeWarning === "function") {
          maybeWarning(deleteContent)
        }
      }
    },
    [
      captureChatReferenceOwner,
      checkpoint.active,
      checkpoint.fence,
      checkpointController,
      deleteMessage,
      history,
      historyId,
      messageApi,
      messages,
      serverChatId,
      setHistory,
      setHistoryId,
      setIsProcessing,
      setMessages,
      setServerChatId,
      setStreaming,
      t
    ]
  )

  const handleStopStreaming = React.useCallback(() => {
    void trackResearchWorkspaceTelemetry({
      type: "operation_cancelled",
      workspace_id: workspaceSessionId || null,
      operation: "chat_stream"
    })
    stopStreamingRequest()
  }, [stopStreamingRequest, workspaceSessionId])

  const handleRetryConnection = async () => {
    const now = Date.now()
    const recentRetryAttempts = retryAttemptTimestampsRef.current.filter(
      (timestamp) => now - timestamp <= RETRY_BURST_WINDOW_MS
    )
    recentRetryAttempts.push(now)
    retryAttemptTimestampsRef.current = recentRetryAttempts

    if (
      statusGuardrailsEnabled &&
      recentRetryAttempts.length >= RETRY_BURST_THRESHOLD &&
      now - lastRetryBurstSignalRef.current > RETRY_BURST_WINDOW_MS
    ) {
      lastRetryBurstSignalRef.current = now
      void trackResearchWorkspaceTelemetry({
        type: "confusion_retry_burst",
        workspace_id: workspaceSessionId || null,
        retry_count: recentRetryAttempts.length,
        window_ms: RETRY_BURST_WINDOW_MS
      })
    }

    setSubmitError(null)
    await checkConnectionOnce()
    setReconnectModelsLoading(true)
    try {
      const models = await fetchChatModels({
        returnEmpty: true,
        forceRefresh: true
      })
      setComposerModels(models)
    } catch {
      setComposerModels([])
    } finally {
      setReconnectModelsLoading(false)
    }
  }

  const workspaceNameForGrounding = useWorkspaceStore((s) => s.workspaceName)
  const workspaceTagForGrounding = useWorkspaceStore((s) => s.workspaceTag)
  const [groundingMode, setGroundingModeState] = React.useState<WorkspaceGroundingMode>(() => {
    const fallback = resolveDefaultGroundingMode(
      workspaceNameForGrounding,
      workspaceTagForGrounding
    )
    if (typeof window === "undefined") return fallback
    try {
      const saved = window.localStorage.getItem(
        `${GROUNDING_MODE_STORAGE_PREFIX}${workspaceId || "local"}`
      )
      if (saved === "strict" || saved === "fast") return saved
    } catch {
      // ignore storage errors
    }
    return fallback
  })

  const ragAdvancedOptionsRef = React.useRef(ragAdvancedOptions)
  ragAdvancedOptionsRef.current = ragAdvancedOptions

  const syncGroundingRagOptions = React.useCallback(
    (nextMode: WorkspaceGroundingMode) => {
      if (typeof setRagAdvancedOptions !== "function") return
      const isStrict = nextMode === "strict"
      const currentRaw = ragAdvancedOptionsRef.current
      const current = isRecord(currentRaw) ? currentRaw : {}
      const expectedNumeric = isStrict ? "academic" : "standard"
      if (
        current.enable_claims === isStrict &&
        current.strict_extractive === isStrict &&
        current.doc_only_verification === isStrict &&
        current.numeric_precision_mode === expectedNumeric
      ) {
        return
      }
      setRagAdvancedOptions({
        ...current,
        enable_claims: isStrict,
        strict_extractive: isStrict,
        doc_only_verification: isStrict,
        numeric_precision_mode: expectedNumeric
      } as Record<string, unknown>)
    },
    [setRagAdvancedOptions]
  )

  React.useEffect(() => {
    const fallback = resolveDefaultGroundingMode(
      workspaceNameForGrounding,
      workspaceTagForGrounding
    )
    let resolved: WorkspaceGroundingMode = fallback
    if (typeof window !== "undefined") {
      try {
        const saved = window.localStorage.getItem(
          `${GROUNDING_MODE_STORAGE_PREFIX}${workspaceId || "local"}`
        )
        if (saved === "strict" || saved === "fast") {
          resolved = saved
        }
      } catch {
        // ignore storage errors
      }
    }
    setGroundingModeState(resolved)
    syncGroundingRagOptions(resolved)
  }, [
    syncGroundingRagOptions,
    workspaceId,
    workspaceNameForGrounding,
    workspaceTagForGrounding
  ])

  const setGroundingMode = React.useCallback(
    (nextMode: WorkspaceGroundingMode) => {
      setGroundingModeState(nextMode)
      try {
        window.localStorage.setItem(
          `${GROUNDING_MODE_STORAGE_PREFIX}${workspaceId || "local"}`,
          nextMode
        )
      } catch {
        // ignore storage errors
      }
      syncGroundingRagOptions(nextMode)
    },
    [syncGroundingRagOptions, workspaceId]
  )

  const [evidenceDrawerOpen, setEvidenceDrawerOpen] = React.useState(false)
  const [evidenceDrawerTarget, setEvidenceDrawerTarget] =
    React.useState<EvidenceCitationTarget | null>(null)
  const [inlineClaimChecks, setInlineClaimChecks] = React.useState<
    Record<string, InlineClaimCheckResult>
  >({})

  const handleVerifyAnswerClaims = React.useCallback(
    async (messageKey: string, answerText: string, questionText: string) => {
      if (!answerText.trim() || queryableSelectedSources.length === 0) return
      setInlineClaimChecks((prev) => ({
        ...prev,
        [messageKey]: {
          status: "verifying",
          supported: 0,
          refuted: 0,
          unverified: 0,
          claims: []
        }
      }))
      try {
        const mediaIds = queryableSelectedSources.map((s) => s.mediaId)
        const response = await tldwClient.ragSearch(questionText || answerText.slice(0, 240), {
          sources: ["media_db"],
          include_media_ids: mediaIds,
          enable_claims: true,
          doc_only_verification: true,
          numeric_precision_mode: "academic",
          enable_generation: false,
          answer_override: answerText
        } as Record<string, unknown>)
        const metadata = isRecord((response as any)?.metadata)
          ? ((response as any).metadata as Record<string, unknown>)
          : {}
        const verificationReport = isRecord((response as any)?.verification_report)
          ? ((response as any).verification_report as Record<string, unknown>)
          : isRecord(metadata.verification_report)
            ? (metadata.verification_report as Record<string, unknown>)
            : null
        const rawClaims = Array.isArray((response as any)?.claims)
          ? (response as any).claims
          : Array.isArray(metadata.claims)
            ? metadata.claims
            : Array.isArray(verificationReport?.claims)
              ? verificationReport.claims
              : []
        const claimsPayload = rawClaims as Array<Record<string, unknown>>
        const summary = ((response as any)?.claim_summary ||
          (response as any)?.claims_summary ||
          (response as any)?.factuality ||
          metadata.factuality ||
          verificationReport ||
          (response as any)?.summary ||
          {}) as Record<string, unknown>
        const normalizedClaims = claimsPayload.map((item) => ({
          text: String(item.claim_text || item.text || item.claim || ""),
          status: String(item.status || item.label || "unverified").toLowerCase(),
          rationale: typeof item.rationale === "string" ? item.rationale : undefined
        }))
        const supported =
          typeof summary.supported === "number"
            ? summary.supported
            : typeof summary.verified_count === "number"
              ? summary.verified_count
              : normalizedClaims.filter((c) => c.status === "verified" || c.status === "supported").length
        const refuted =
          typeof summary.refuted === "number"
            ? summary.refuted
            : typeof summary.refuted_count === "number"
              ? summary.refuted_count
              : normalizedClaims.filter((c) =>
                  ["refuted", "numerical_error", "misquoted", "hallucination"].includes(c.status)
                ).length
        const unverified =
          typeof summary.nei === "number"
            ? summary.nei
            : typeof summary.unverified_count === "number"
              ? summary.unverified_count
              : Math.max(0, normalizedClaims.length - supported - refuted)
        const totalChecked = normalizedClaims.length + supported + refuted + unverified
        if (totalChecked === 0) {
          setInlineClaimChecks((prev) => ({
            ...prev,
            [messageKey]: {
              status: "error",
              supported: 0,
              refuted: 0,
              unverified: 0,
              claims: [],
              error: t(
                "playground:chat.claimVerifyNoClaims",
                "No verifiable claims were returned for this answer."
              )
            }
          }))
          return
        }
        setInlineClaimChecks((prev) => ({
          ...prev,
          [messageKey]: {
            status: "done",
            supported,
            refuted,
            unverified,
            claims: normalizedClaims
          }
        }))
      } catch (error) {
        setInlineClaimChecks((prev) => ({
          ...prev,
          [messageKey]: {
            status: "error",
            supported: 0,
            refuted: 0,
            unverified: 0,
            claims: [],
            error:
              error instanceof Error
                ? error.message
                : t("playground:chat.claimVerifyFailed", "Claim verification failed.")
          }
        }))
      }
    },
    [queryableSelectedSources, t]
  )

  const handleCitationSourceClick = React.useCallback(
    (citation: unknown) => {
      if (!provenanceEnabled) return
      const citationRecord = isRecord(citation) ? citation : {}
      const meta = isRecord(citationRecord.metadata) ? citationRecord.metadata : {}
      const citationMediaId = extractCitationMediaId(citation)
      const matchedSourceId = findSourceIdFromCitation(citation, sources)
      const matchedSource =
        (citationMediaId !== null
          ? sources.find((s) => s.mediaId === citationMediaId)
          : undefined) ||
        (matchedSourceId
          ? sources.find((s) => s.id === matchedSourceId)
          : undefined) ||
        null

      const chunkIndex = toPositiveInt(
        citationRecord.chunk_index ?? meta.chunk_index ?? meta.chunkIndex
      )
      const pageNumber = toPositiveInt(
        citationRecord.page_number ?? citationRecord.page ?? meta.page ?? meta.page_number
      )
      const displayText = (value: unknown) =>
        typeof value === "string" ? value.trim() : ""
      const excerpt =
        displayText(
          citationRecord.pageContent ??
            citationRecord.snippet ??
            citationRecord.content ??
            citationRecord.text ??
            meta.excerpt
        ) || null
      const title =
        matchedSource?.title ||
        displayText(citationRecord.title ?? meta.title ?? citationRecord.name) ||
        t("playground:evidence.citedSourceFallback", "Cited source")

      void trackResearchWorkspaceTelemetry({
        type: "citation_provenance_opened",
        workspace_id: workspaceSessionId || null,
        has_media_id: citationMediaId !== null
      })
      const type = matchedSource?.type || citationRecord.type || meta.type || meta.media_type
      // Page links in a PDF disclosure already handle navigation.
      if (type === "pdf" && buildDocumentPagePath(citationMediaId, pageNumber)) return

      // ADR-145: Open slide-over Evidence Drawer at exact cited passage/chunk,
      // and simultaneously highlight the source row in SourcesPane when present.
      if (matchedSourceId && citationMediaId !== null) {
        if (!focusSourceByMediaId(citationMediaId) && matchedSourceId) {
          focusSourceById(matchedSourceId)
        }
      } else if (matchedSourceId) {
        focusSourceById(matchedSourceId)
      }
      if (matchedSourceId && onOpenCitationSource) {
        onOpenCitationSource(matchedSourceId, excerpt ?? undefined)
        return
      }
      setEvidenceDrawerTarget({
        mediaId: citationMediaId ?? matchedSource?.mediaId ?? null,
        sourceId: matchedSource?.id ?? matchedSourceId ?? null,
        title,
        excerpt,
        chunkIndex: chunkIndex !== null ? chunkIndex - 1 : null,
        pageNumber,
        timestamp: displayText(meta.timestamp ?? meta.start_time) || null,
        url: matchedSource?.url || displayText(citationRecord.url ?? meta.url) || null
      })
      setEvidenceDrawerOpen(true)
    },
    [
      focusSourceById,
      focusSourceByMediaId,
      onOpenCitationSource,
      provenanceEnabled,
      sources,
      t,
      workspaceSessionId
    ]
  )

  // ADR-145: Roleplay Lorebook Activity diagnostics are excluded from Research Workspace chat.

  const handleSaveMessageToNotes = React.useCallback(
    (msg: {
      serverMessageId?: string;
      isBot: boolean;
      message: string;
      name?: string;
      sources?: unknown[];
    }) => {
      const destination = useWorkspaceStore.getState()
      if (destination.serverWorkspace || destination.currentNote?.serverWorkspaceId) {
        messageApi.warning(t("playground:studio.serverNotesReadOnly", "Server notes are view-only"))
        return
      }
      const snippet = String(msg.message || "").trim()
      if (!snippet) return
      try {
        const citedMediaIds = new Set(
          (msg.sources || []).map(extractCitationMediaId),
        );
        const citedCaptures = sources.filter(
          (source) => source.webCapture && citedMediaIds.has(source.mediaId),
        );
        const capturedMediaIds = new Set(
          citedCaptures.map((source) => source.mediaId),
        );
        const citedPlainSources = (msg.sources || []).filter(
          (source) => !capturedMediaIds.has(extractCitationMediaId(source)),
        );
        const plainProvenance = citedPlainSources.length
          ? projectWorkspaceRagSources(citedPlainSources)
          : null;
        if (citedPlainSources.length && !plainProvenance)
          throw new Error("Source history is invalid or too large to save");
        const provenance = appendCapturedNoteProvenance(
          destination.currentNote,
          citedCaptures,
          plainProvenance?.sources || [],
        );
        const messageId = msg.serverMessageId?.trim();
        captureToCurrentNote({
          ...(workspaceId && serverChatId && messageId ? { messageRef: { workspaceId, messageId } } : {}),
          ...(provenance ? { provenance } : {}),
          title: buildCapturedMessageTitle(
            msg.isBot,
            snippet,
            t("playground:chat.savedAssistantPrefix", "Assistant"),
            t("playground:chat.savedUserPrefix", "User"),
          ),
          content: snippet,
          mode: "append",
        });
        setNoteCaptureSessionId(workspaceSessionId);
      } catch {
        messageApi.error(
          t(
            "option:researchWorkspace.sourceHistorySaveError",
            "Source history is invalid or too large to save. Your Note has not changed.",
          ),
        );
      }
    },
    [captureToCurrentNote, messageApi, sources, t, workspaceSessionId, workspaceId, serverChatId],
  );

  // Share conversation handler (UX-044)
  const handleShareConversation = React.useCallback(async () => {
    if (!serverChatId || sharingConversation) return
    setSharingConversation(true)
    try {
      const result = await tldwClient.createConversationShareLink(
        serverChatId,
        {
          label: "Workspace share"
        },
        chatScope ? { scope: chatScope } : undefined
      )
      const shareUrl = buildConversationShareUrl(window.location.origin, {
        share_path: result?.share_path ?? null,
        token: result?.token ?? null
      })
      if (shareUrl) {
        await navigator.clipboard.writeText(String(shareUrl))
        messageApi.success(
          t("playground:chat.shareUrlCopied", "Share link copied to clipboard")
        )
      } else {
        messageApi.info(
          t("playground:chat.shareLinkCreated", "Share link created")
        )
      }
    } catch {
      messageApi.error(
        t("playground:chat.shareError", "Failed to create share link")
      )
    } finally {
      setSharingConversation(false)
    }
  }, [chatScope, serverChatId, sharingConversation, messageApi, t])

  // Fetch slash commands once (UX-006)
  React.useEffect(() => {
    if (slashCommandsFetchedRef.current) return
    slashCommandsFetchedRef.current = true
    if (typeof tldwClient.listChatCommands !== "function") return
    try {
      tldwClient.listChatCommands().then((data: unknown) => {
        const record = isRecord(data) ? data : {}
        const commands = Array.isArray(data)
          ? data
          : Array.isArray(record.commands)
            ? record.commands
            : []
        setSlashCommands(
          commands
            .filter(
              (cmd: unknown): cmd is { name: string; description: string } =>
                isRecord(cmd) && typeof cmd.name === "string"
            )
            .map((cmd: { name: string; description?: string }) => ({
              name: String(cmd.name),
              description: String(cmd.description || "")
            }))
        )
      }).catch(() => {
        // Slash commands unavailable - silently degrade
      })
    } catch {
      // Slash commands unavailable - silently degrade
    }
  }, [])

  const handleModelSelect = React.useCallback(
    (model: string) => {
      if (typeof setSelectedModel !== "function") return
      setSelectedModel(model)
    },
    [setSelectedModel]
  )
  const {
    modelDropdownOpen,
    setModelDropdownOpen,
    modelSearchQuery,
    setModelSearchQuery,
    modelSortMode,
    setModelSortMode,
    resolvedProviderKey,
    apiModelLabel,
    modelSelectorWarning,
    favoriteModels,
    favoriteModelsIsLoading,
    modelDropdownMenuItems
  } = useModelSelector({
    composerModels,
    selectedModel,
    setSelectedModel: handleModelSelect,
    navigate: navigateTo,
    modelsLoading: startupModelsLoading || menuModelsLoading || reconnectModelsLoading
  })

  React.useEffect(() => {
    if (!modelDropdownOpen || composerModels.length > 0) return

    let isMounted = true
    setMenuModelsLoading(true)
    void fetchChatModels({ returnEmpty: true, forceRefresh: true })
      .then((models) => {
        if (!isMounted) return
        setComposerModels(Array.isArray(models) ? models : [])
      })
      .catch(() => {
        if (!isMounted) return
        setComposerModels([])
      })
      .finally(() => {
        if (isMounted) setMenuModelsLoading(false)
      })

    return () => {
      isMounted = false
      setMenuModelsLoading(false)
    }
  }, [composerModels.length, modelDropdownOpen])

  React.useEffect(() => {
    const nextModel = resolveStartupSelectedModel({
      currentModel: selectedModel,
      models: composerModels,
      preferredModelIds: favoriteModels,
      isCurrentModelHydrating: selectedModelIsLoading,
      arePreferencesHydrating: favoriteModelsIsLoading
    })
    if (nextModel && typeof setSelectedModel === "function") {
      setSelectedModel(nextModel)
    }
  }, [
    composerModels,
    favoriteModels,
    favoriteModelsIsLoading,
    selectedModel,
    selectedModelIsLoading,
    setSelectedModel
  ])

  const connectionUxState = React.useMemo(
    () => deriveConnectionUxState(connectionState),
    [connectionState]
  )
  const isConnectionReady = connectionState.phase === ConnectionPhase.CONNECTED
  const connectionStatusLabel = React.useMemo(() => {
    if (!isConnectionReady) {
      return t("playground:composer.providerStatusOffline", "Offline")
    }
    if (connectionUxState === "connected_degraded") {
      return t(
        "playground:composer.providerStatusDegraded",
        getDesignSystemState("degraded")?.label ?? DEGRADED_STATE_LABEL
      )
    }
    return t("playground:composer.serverStatusConnected", "Server connected")
  }, [connectionUxState, isConnectionReady, t])
  const connectionStatusWarning =
    !isConnectionReady || connectionUxState === "connected_degraded"

  // Conversation instance ID (use workspace ID or fallback)
  const conversationInstanceId = workspaceSessionId
  // The per-message diagnostics cache is conversation-scoped: clear it when
  // the workspace session changes so ids from a previous conversation cannot
  // pin stale entries.
  React.useEffect(() => {
    retrievalDiagnosticsCacheRef.current.clear()
  }, [conversationInstanceId])
  const hasConnectionFailure =
    connectionState.phase === ConnectionPhase.ERROR &&
    !connectionState.isChecking
  const chatCapability = researchWorkspaceCapabilities
    ? getCapability(researchWorkspaceCapabilities, "chat")
    : null
  const chatCapabilityMessage = statusGuardrailsEnabled
    ? chatCapability
      ? getCapabilityCopy(chatCapability, "Chat")
      : null
    : null
  const isChatCapabilityRefreshable =
    statusGuardrailsEnabled &&
    researchWorkspaceCapabilitiesStale &&
    Boolean(onRefreshResearchWorkspaceCapabilities)
  const isChatCapabilityBlocked =
    statusGuardrailsEnabled &&
    chatCapability?.mode === "block" &&
    !isChatCapabilityRefreshable
  const isChatCapabilityWarn =
    statusGuardrailsEnabled && chatCapability?.mode === "warn"
  const isConnectionUnavailable =
    statusGuardrailsEnabled &&
    (submitError !== null || hasConnectionFailure)
  const isChatUnavailable =
    isConnectionUnavailable || isChatCapabilityBlocked
  const isModelSelectionMissing =
    typeof selectedModel !== "string" || selectedModel.trim().length === 0
  const isSendBlocked = !isChatUnavailable && (
    isModelSelectionMissing || selectedModelIsLoading || checkpoint.restoring ||
    (checkpoint.active && !chat.temporaryChat && (!storeHydrated || !workspaceId || !workspaceChatReferenceId))
  )
  const sendBlockedMessage = isModelSelectionMissing
    ? t(
        "playground:chat.selectModelBeforeSending",
        "Select a chat model before sending."
      )
    : null
  const ragModeDisabledMessage =
    isChatCapabilityBlocked && chatCapabilityMessage
      ? chatCapabilityMessage
      : !hasQueryableSelectedSources
        ? sourceQueryabilityMessage ||
          t(
            "playground:chat.ragModeRequiresSources",
            "Select a source to enable grounded mode."
          )
        : isModelSelectionMissing
          ? t(
              "playground:chat.selectModelBeforeGroundedMode",
              "Select a chat model to enable grounded mode."
            )
          : null
  const showConnectionBanner = isConnectionUnavailable
  const connectionDescription =
    submitError ||
    connectionState.lastError ||
    t(
      "playground:chat.connectionErrorGeneric",
      "Unable to reach server. Please retry."
    )
  const responseSettingsLabel = t("playground:composer.groups.responseSettings", "Response settings")
  const usesSelectedSources = effectiveChatMode === "rag" || (includeFullSourceContents && hasQueryableSelectedSources)
  const sourceCount = sourceScopeSources.length
  const scopeLabel = effectiveChatMode === "rag"
    ? t("playground:chat.sourcesSelected", {
        count: sourceCount,
        defaultValue: sourceCount === 1 ? "1 source selected" : `${sourceCount} sources selected`
      })
    : t("playground:chat.generalMode", "General chat")
  const modelSelector = (
    <ChatModelSelectorDropdown
      apiModelLabel={apiModelLabel}
      connectionStatusLabel={connectionStatusLabel}
      connectionStatusWarning={connectionStatusWarning}
      modelDropdownMenuItems={modelDropdownMenuItems}
      modelDropdownOpen={modelDropdownOpen}
      modelSearchQuery={modelSearchQuery}
      modelSelectorWarning={modelSelectorWarning}
      modelSortMode={modelSortMode}
      placement="topLeft"
      resolvedProviderKey={resolvedProviderKey}
      selectedModel={selectedModel}
      setModelDropdownOpen={setModelDropdownOpen}
      setModelSearchQuery={setModelSearchQuery}
      setModelSortMode={setModelSortMode}
    />
  )
  const contentMaxWidthClass = "max-w-none"

  return (
    <div className="flex h-full w-full min-h-0 flex-1 flex-col">
      {messageContextHolder}

      <header className="flex min-h-12 shrink-0 items-center gap-1.5 border-b border-border bg-surface px-4 py-1.5">
        <h2 className="mr-auto text-sm font-semibold text-text">{t("playground:chat.title", "Chat")}</h2>
              {hasQueryableSelectedSources && (
                <div
                  role="group"
                  aria-label={t("playground:chat.groundingModeAria", "Verification strictness")}
                  data-testid="workspace-grounding-mode-toggle"
                  className="inline-flex items-center rounded-full border border-border/70 bg-surface/80 p-0.5"
                >
                  <button
                    type="button"
                    aria-pressed={groundingMode === "fast"}
                    onClick={() => setGroundingMode("fast")}
                    className={`rounded-full px-2 py-0.5 text-[11px] font-medium transition ${
                      groundingMode === "fast"
                        ? "bg-surface2 text-text"
                        : "text-text-muted hover:text-text"
                    }`}
                  >
                    {t("playground:chat.groundingFast", "Fast grounded")}
                  </button>
                  <button
                    type="button"
                    aria-pressed={groundingMode === "strict"}
                    onClick={() => setGroundingMode("strict")}
                    className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium transition ${
                      groundingMode === "strict"
                        ? "bg-primary/15 text-primary"
                        : "text-text-muted hover:text-text"
                    }`}
                  >
                    <ShieldCheck className="h-3 w-3" aria-hidden="true" />
                    {t("playground:chat.groundingStrict", "Strict (claim-checked)")}
                  </button>
                </div>
              )}
              {workspaceId && (
                <Tooltip
                  title={t(
                    "playground:chat.launchDeepResearchTooltip",
                    "Launch a phased Deep Research run linked to this workspace"
                  )}
                >
                  <Link
                    to={`/research?from=research-workspace&source_workspace_id=${encodeURIComponent(workspaceId)}`}
                    data-testid="chat-launch-deep-research"
                    className="inline-flex items-center gap-1 rounded-full border border-border/70 bg-surface/80 px-2 py-1 text-xs text-text-muted transition hover:bg-surface2 hover:text-primary"
                  >
                    <Microscope className="h-3.5 w-3.5" aria-hidden="true" />
                    <span className="hidden xl:inline">
                      {t("playground:chat.deepResearchShort", "Deep Research")}
                    </span>
                  </Link>
                </Tooltip>
              )}
        {onStartWorkspaceTask && (
          <Tooltip
            title={t(
              "playground:chat.startWorkspaceTask",
              "Start workspace task"
            )}
          >
            <button
              type="button"
              onClick={handleStartWorkspaceTask}
              className="inline-flex items-center justify-center rounded p-1.5 text-text-muted [@media(hover:none)]:min-h-11 [@media(hover:none)]:min-w-11 transition hover:bg-surface2 hover:text-text"
              aria-label={t(
                "playground:chat.startWorkspaceTask",
                "Start workspace task"
              )}
              title={t(
                "playground:chat.startWorkspaceTask",
                "Start workspace task"
              ) as string}
            >
              <Briefcase className="h-4 w-4" />
            </button>
          </Tooltip>
        )}
        {serverChatId && hasMessages && (
          <Tooltip
            title={t("playground:chat.shareConversation", "Share conversation")}
          >
            <button
              type="button"
              onClick={handleShareConversation}
              disabled={sharingConversation}
              className="inline-flex items-center justify-center rounded p-1.5 text-text-muted [@media(hover:none)]:min-h-11 [@media(hover:none)]:min-w-11 transition hover:bg-surface2 hover:text-text disabled:opacity-50"
              aria-label={t("playground:chat.shareConversation", "Share conversation")}
            >
              {sharingConversation ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Share2 className="h-4 w-4" />
              )}
            </button>
          </Tooltip>
        )}
        {hasMessages && (
          <button
            type="button"
            onClick={handleClearChat}
            className="inline-flex items-center justify-center rounded p-1.5 text-text-muted [@media(hover:none)]:min-h-11 [@media(hover:none)]:min-w-11 transition hover:bg-surface2 hover:text-text"
            aria-label={t("playground:chat.clearChat", "Clear chat")}
            title={t("playground:chat.clearChat", "Clear chat") as string}
          >
            <Trash2 className="h-4 w-4" />
          </button>
        )}
      </header>

      {showConnectionBanner && (
        <div className="border-b border-error/30 bg-error/5 px-4 py-2">
          <div className={`mx-auto flex w-full ${contentMaxWidthClass} items-center justify-between gap-3`}>
            <div className="flex min-w-0 items-center gap-2 text-sm text-error">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span className="truncate">
                {submitError === "Snapshot changed outside refresh"
                  ? t(
                      "playground:sources.snapshotChanged",
                      "Snapshot changed outside refresh",
                    )
                  : `${t(
                      "playground:chat.connectionBanner",
                      "Unable to reach server",
                    )}: ${connectionDescription}`}
              </span>
            </div>
            <button
              type="button"
              onClick={() => {
                void handleRetryConnection()
              }}
              className="shrink-0 rounded border border-error/40 bg-surface px-2 py-1 text-xs font-medium text-error transition hover:bg-error/10"
            >
              <RotateCcw className="mr-1 inline h-3.5 w-3.5" />
              {t("common:retry", "Retry")}
            </button>
          </div>
        </div>
      )}

      <div className="relative flex min-h-0 flex-1 flex-col">
        <div
          ref={containerRef}
          role="log"
          aria-live="polite"
          aria-relevant="additions"
          aria-label={t("playground:aria.chatTranscript", "Chat messages")}
          className="custom-scrollbar flex-1 min-h-0 overflow-x-hidden overflow-y-auto px-4"
        >
          <div className={`mx-auto flex min-h-full w-full ${contentMaxWidthClass} flex-col pb-6`}>
            {checkpoint.controller ? (
              <HistorySelectionReview
                selection={checkpoint.controller}
                onReprepareRecovery={reprepareRecovery}
                onOpenModelSettings={() => navigate("/settings/tldw")}
              />
            ) : null}
            {hasMessages ? (
              <div className="py-4">
                <div
                  style={
                    chatVirtualRows
                      ? {
                          height: chatRowVirtualizer.getTotalSize(),
                          width: "100%",
                          position: "relative"
                        }
                      : undefined
                  }
                >
                {chatRenderRows.map((virtualRow) => {
                  const idx = virtualRow.index
                  const msg = messages[idx]
                  const diagnostics = msg.isBot
                    ? getRowRetrievalDiagnostics(msg)
                    : null
                  const chatSearchMessageId = getWorkspaceChatSearchMessageId(
                    msg,
                    idx
                  )
                  const isHighlighted =
                    highlightedChatMessageId === chatSearchMessageId

                  return (
                    <div
                      key={virtualRow.key}
                      ref={
                        chatVirtualRows
                          ? chatRowVirtualizer.measureElement
                          : undefined
                      }
                      data-index={idx}
                      style={
                        chatVirtualRows
                          ? {
                              position: "absolute",
                              top: 0,
                              left: 0,
                              transform: `translateY(${virtualRow.start}px)`,
                              width: "100%"
                            }
                          : undefined
                      }
                      className="pb-4"
                    >
                      <div
                        data-chat-message-id={chatSearchMessageId}
                        ref={(element) => {
                          chatMessageItemRefs.current[chatSearchMessageId] = element
                        }}
                        className={`space-y-2 rounded-md transition ${
                          isHighlighted ? "ring-2 ring-primary/40 bg-primary/5 p-1.5" : ""
                        }`}
                      >
                      <PlaygroundMessage
                        isBot={msg.isBot}
                        role={msg.role}
                        message={msg.message}
                        name={msg.name}
                        images={msg.images}
                        generationInfo={msg.generationInfo}
                        sources={msg.sources}
                        toolCalls={msg.toolCalls}
                        toolResults={msg.toolResults}
                        reasoningTimeTaken={msg.reasoning_time_taken}
                        currentMessageIndex={idx}
                        totalMessages={messages.length}
                        isProcessing={isProcessing}
                        isStreaming={streaming && idx === messages.length - 1}
                        conversationInstanceId={conversationInstanceId}
                        historyId={historyId || undefined}
                        serverChatId={serverChatId}
                        serverMessageId={msg.serverMessageId}
                        scope={chatScope}
                        messageId={msg.id}
                        createdAt={msg.createdAt}
                        onNewBranch={
                          msg.isBot ? () => handleCreateChatBranch(msg) : undefined
                        }
                        modelName={msg.modelName}
                        modelImage={msg.modelImage}
                        onSourceClick={
                          provenanceEnabled ? handleCitationSourceClick : undefined
                        }
                        onSaveToWorkspaceNotes={notesCaptureReadOnly ? undefined : (capture) =>
                          handleSaveMessageToNotes({
                            serverMessageId: msg.serverMessageId,
                            isBot: msg.isBot,
                            message: capture.message,
                            name: msg.name,
                            sources: msg.sources
                          })
                        }
                        onRegenerate={
                          msg.isBot && idx === messages.length - 1
                            ? () =>
                                void withCurrentCaptureHeads(
                                  async (_options, assertCurrent, controller) => {
                                    assertCurrent?.()
                                    await regenerateLastMessage({
                                      controller,
                                      assertCurrent
                                    })
                                    return true
                                  }
                                )
                            : undefined
                        }
                        onDeleteMessage={() => handleDeleteMessageWithUndo(idx)}
                        suppressDeleteSuccessToast
                        onEditFormSubmit={(
                          value: string,
                          isSend: boolean,
                          editIsCurrent?: () => boolean,
                          editOriginIsCurrent?: () => boolean
                        ) => {
                          if (isSend)
                            return withCurrentCaptureHeads(
                              async (_options, assertCurrent) => {
                                assertCurrent?.()
                                return isChatSubmitSuccess(
                                  await editMessage(
                                    idx,
                                    value,
                                    !msg.isBot,
                                    isSend,
                                    editIsCurrent,
                                    editOriginIsCurrent
                                  )
                                )
                              }
                            )
                          return editMessage(
                            idx,
                            value,
                            !msg.isBot,
                            isSend,
                            editIsCurrent,
                            editOriginIsCurrent
                          )
                        }}
                        hideEditAndRegenerate={!msg.isBot && idx !== messages.length - 1}
                        hideContinue={true}
                        temporaryChat={false}
                      />
                      {msg.isBot && msg.message.trim() && (msg.sources?.length || msg.metadataExtra?.[CLAIM_VERIFICATION_KEY]) && <div className="px-2">
                        <ClaimVerificationPanel text={msg.message} report={msg.metadataExtra?.[CLAIM_VERIFICATION_KEY]}
                          checking={isProcessing && idx === messages.length - 1 && msg.metadataExtra?.claim_verification_pending === true}
                          imported={msg.metadataExtra?.[CLAIM_VERIFICATION_IMPORTED_KEY] === true} />
                      </div>}
                      {msg.isBot && provenanceEnabled && (
                        <div className="space-y-1.5 px-2">
                          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                            <div className="flex flex-wrap items-center gap-1.5">
                              {(() => {
                                const check = inlineClaimChecks[chatSearchMessageId]
                                if (check?.status === "done") {
                                  return (
                                    <span
                                      data-testid={`chat-claim-verified-badge-${idx}`}
                                      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                                        check.refuted > 0
                                          ? "bg-danger/10 text-danger"
                                          : check.supported > 0
                                            ? "bg-success/10 text-success"
                                            : "bg-warn/10 text-warn"
                                      }`}
                                    >
                                      <ShieldCheck className="h-3 w-3" aria-hidden="true" />
                                      {t("playground:chat.claimCheckSummary", {
                                        defaultValue:
                                          "Claim-checked: {{supported}} supported · {{refuted}} refuted · {{unverified}} unverified",
                                        supported: check.supported,
                                        refuted: check.refuted,
                                        unverified: check.unverified
                                      })}
                                    </span>
                                  )
                                }
                                if (diagnostics?.claimsVerified === true) {
                                  return (
                                    <span className="inline-flex items-center gap-1 rounded-full bg-success/10 px-2 py-0.5 text-[11px] font-medium text-success">
                                      <ShieldCheck className="h-3 w-3" aria-hidden="true" />
                                      {t("playground:chat.claimCheckedStatus", "Claim-checked")}
                                    </span>
                                  )
                                }
                                return (
                                  <span className="rounded-full bg-surface2 px-2 py-0.5 text-[11px] text-text-muted">
                                    {groundingMode === "strict"
                                      ? t("playground:chat.strictGroundingDraft", "Strict mode · awaiting claim check")
                                      : t("playground:chat.fastGroundedLabel", "Fast grounded (unverified)")}
                                  </span>
                                )
                              })()}
                            </div>
                            {hasQueryableSelectedSources && !streaming && (
                              <button
                                type="button"
                                data-testid={`chat-verify-claims-btn-${idx}`}
                                disabled={inlineClaimChecks[chatSearchMessageId]?.status === "verifying"}
                                onClick={() => {
                                  const prevUserMsg = idx > 0 ? messages[idx - 1]?.message || "" : ""
                                  void handleVerifyAnswerClaims(
                                    chatSearchMessageId,
                                    msg.message || "",
                                    prevUserMsg
                                  )
                                }}
                                className="inline-flex items-center gap-1 rounded border border-border bg-surface px-2 py-0.5 text-[11px] font-medium text-text hover:bg-surface2 disabled:opacity-50"
                              >
                                <ShieldCheck className="h-3 w-3 text-primary" aria-hidden="true" />
                                {inlineClaimChecks[chatSearchMessageId]?.status === "verifying"
                                  ? t("playground:chat.verifyingClaims", "Verifying...")
                                  : t("playground:chat.verifyClaimsAction", "Verify claims")}
                              </button>
                            )}
                          </div>
                          {inlineClaimChecks[chatSearchMessageId]?.status === "error" && (
                            <p className="text-[11px] text-error">
                              {inlineClaimChecks[chatSearchMessageId]?.error}
                            </p>
                          )}
                          {inlineClaimChecks[chatSearchMessageId]?.status === "done" &&
                            inlineClaimChecks[chatSearchMessageId].claims.length > 0 && (
                              <details className="rounded border border-border bg-surface2/40 px-2.5 py-1.5 text-xs">
                                <summary className="cursor-pointer font-medium text-text-muted">
                                  {t("playground:chat.inspectVerifiedClaims", "Inspect {{count}} checked claims", {
                                    count: inlineClaimChecks[chatSearchMessageId].claims.length
                                  })}
                                </summary>
                                <ul className="mt-1.5 space-y-1">
                                  {inlineClaimChecks[chatSearchMessageId].claims.map((claimRow, cIdx) => (
                                    <li
                                      key={`${claimRow.text.slice(0, 24)}-${cIdx}`}
                                      className="flex items-start justify-between gap-2 rounded bg-surface px-2 py-1"
                                    >
                                      <span className="text-text">{claimRow.text}</span>
                                      <span className="shrink-0 rounded bg-surface2 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-text-muted">
                                        {claimRow.status}
                                      </span>
                                    </li>
                                  ))}
                                </ul>
                              </details>
                            )}
                          {diagnostics && <RetrievalDiagnosticsPanel diagnostics={diagnostics} />}
                        </div>
                      )}
                      </div>
                    </div>
                  )
                })}
                </div>
              </div>
            ) : (
              <div className="flex flex-1 flex-col justify-center">
                <WorkspaceChatEmpty
                  usesSelectedSources={usesSelectedSources}
                  hasSelectedSources={hasSelectedSources}
                  totalSourceCount={sources.length}
                  selectedSourceTypes={queryableSelectedSources.map(
                    (source) => source.type
                  )}
                  isMobile={isMobile}
                  onExamplePromptSelect={(prompt) => composerRef.current?.seed(prompt)}
                  onAddSource={openAddSourcesModal}
                  onCreateFromTemplate={handleCreateFromTemplate}
                />
              </div>
            )}
          </div>
        </div>

        {!isAutoScrollToBottom && hasMessages && (
          <ScrollToLatestButton
            onClick={() => autoScrollToBottom()}
            replyInProgress={streaming}
            hasUnseenMessages={hasUnseenMessages}
            className="absolute bottom-24 right-4"
          />
        )}
      </div>

      <div
        data-testid="chat-drop-zone"
        data-drop-active={dropZoneActive ? "true" : "false"}
        onDragOver={handleDropZoneDragOver}
        onDrop={handleDropZoneDrop}
        onDragLeave={handleDropZoneDragLeave}
        className={`sticky bottom-0 z-20 shrink-0 bg-surface transition-colors ${
          dropZoneActive ? "bg-primary/5" : ""
        }`}
      >
        <div className="mx-auto w-full px-3 pb-[calc(env(safe-area-inset-bottom)+0.75rem)] pt-2 sm:px-4">
          {dropZoneActive && (
            <div className="mb-2 rounded-md border border-primary/40 bg-primary/10 px-3 py-2 text-xs text-primary">
              {t(
                "playground:chat.dropZoneHint",
                "Drop source to scope chat and start a source-specific question."
              )}
            </div>
          )}
          {temporarySourceScope && (
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-md border border-primary/30 bg-primary/5 px-3 py-2 text-xs">
              <p className="text-text">
                {t(
                  "playground:chat.dragScopedTemporary",
                  'Temporarily scoped to "{{title}}".',
                  { title: temporarySourceScope.sourceTitle }
                ).replace("{{title}}", temporarySourceScope.sourceTitle)}
              </p>
              <button
                type="button"
                onClick={() => restoreTemporaryScope("manual")}
                className="rounded border border-border bg-surface px-2 py-1 text-text-muted transition hover:text-text"
              >
                {t(
                  "playground:chat.restorePreviousSelection",
                  "Restore previous selection"
                )}
              </button>
            </div>
          )}
          {sourceContextNotice && <p role="status" className="mb-2 text-xs text-text-muted">{sourceContextNotice}</p>}
          {sourceQueryabilityMessage && (
            <p className="mb-2 text-xs text-text-muted">
              {sourceQueryabilityMessage}
            </p>
          )}
          {hasQueryableSelectedSources && effectiveChatMode === "normal" && (
            <p className="mb-2 text-xs text-warn">
              {includeFullSourceContents
                ? t("playground:chat.generalModeWithFullSourcesHint", "Full source text is included. Retrieval is off.")
                : t(
                    "playground:chat.generalModeWithSourcesHint",
                    "General chat mode is active. Selected sources will not be used unless RAG mode is enabled."
                  )}
            </p>
          )}
          {preparingSourceContext && (
            <p className="mb-2 flex items-center gap-1.5 text-xs text-text-muted">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              {t("playground:chat.preparingSourceContext", "Preparing source context")}
            </p>
          )}
          {isChatCapabilityWarn && chatCapabilityMessage && (
            <div
              data-testid="workspace-chat-capability-status"
              className="mb-2 rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-xs text-warning"
            >
              {chatCapabilityMessage}
            </div>
          )}
          {statusGuardrailsEnabled && (
            <WorkspaceCapabilityRemediation capabilities={workspaceCapabilities} />
          )}
          {noteCaptureSessionId === workspaceSessionId && noteDraftIsDirty && (
            <div role="status" className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-text">
              <span>{t("playground:chat.noteDraftCaptured", "Added to the current note draft. Not saved yet.")}</span>
              {onOpenNoteDraft && <button type="button" onClick={onOpenNoteDraft} className="min-h-11 rounded border border-border px-3 font-medium hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus">{t("playground:chat.openNoteDraft", "Open draft")}</button>}
            </div>
          )}
          <SimpleChatInput
            key={workspaceSessionId}
            ref={composerRef}
            draft={checkpoint.active ? composerDraft : undefined}
            onDraftChange={checkpoint.active ? setComposerDraft : undefined}
            getSubmitLease={checkpoint.fence}
            composerTools={
              <>
                <span aria-live="polite" className="mr-auto inline-flex min-w-0 items-center gap-1.5 px-2 text-xs text-text-muted">
                  <Layers aria-hidden className="h-3.5 w-3.5 shrink-0" />
                  <span>{scopeLabel}</span>
                </span>
                <button
                  type="button"
                  aria-label={responseSettingsLabel}
                  title={responseSettingsLabel}
                  aria-haspopup="dialog"
                  onClick={() => setResponseSettingsOpen(true)}
                  className="flex h-9 w-9 items-center justify-center rounded-lg text-text-muted [@media(hover:none)]:min-h-11 [@media(hover:none)]:min-w-11 hover:bg-surface2 hover:text-text"
                >
                  <SlidersHorizontal className="h-4 w-4" />
                </button>
              </>
            }
            modelRecovery={
              isChatCapabilityBlocked && !isConnectionUnavailable && chatCapability?.reason_code === "provider_unavailable" ? (
                <Link to="/settings/tldw" className="font-medium text-primary underline">
                  {t("playground:composer.openModelSettings", "Open model settings")}
                </Link>
              ) : isSendBlocked && !responseSettingsOpen ? modelSelector : null
            }
            onSubmit={handleSubmit}
            onStop={handleStopStreaming}
            isLoading={streaming}
            isPreparingContext={preparingSourceContext}
            isChatUnavailable={isChatUnavailable}
            isChatUnavailableReason={
              isChatCapabilityBlocked && !isConnectionUnavailable
                ? "capability"
                : "connection"
            }
            chatUnavailableMessage={
              isChatCapabilityBlocked && !isConnectionUnavailable
                ? chatCapabilityMessage
                : null
            }
            isSendBlocked={isSendBlocked}
            sendBlockedMessage={sendBlockedMessage}
            sendBlockedAriaLabel={
              isModelSelectionMissing
                ? t(
                    "playground:chat.selectModelAction",
                    "Select a chat model"
                  )
                : null
            }
            slashCommands={slashCommands}
            placeholder={
              usesSelectedSources
                ? t(
                    "playground:chat.inputPlaceholderWithSources",
                    "Ask about your sources..."
                  )
                : t(
                    "playground:chat.inputPlaceholder",
                    "Type a message..."
                  )
            }
          />
        </div>
      </div>
      <Modal
        title={responseSettingsLabel}
        open={responseSettingsOpen}
        onCancel={() => setResponseSettingsOpen(false)}
        destroyOnHidden
        width={440}
        styles={{ body: { maxHeight: "60dvh", overflowY: "auto" } }}
        footer={
          <Button onClick={() => setResponseSettingsOpen(false)}>
            {t("common:done", "Done")}
          </Button>
        }
      >
        <div className="space-y-4 py-1">
          {responseSettingsOpen && (provenanceEnabled || isModelSelectionMissing) && modelSelector}
          <div className="flex flex-wrap items-center gap-1">
            <button
              type="button"
              onClick={() => setPreferredChatMode("normal")}
              className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
                effectiveChatMode === "normal"
                  ? "bg-primary text-white"
                  : "text-text-muted hover:text-text"
              }`}
              aria-pressed={effectiveChatMode === "normal"}
            >
              {t("playground:chat.generalMode", "General chat")}
            </button>
            <Tooltip
              title={ragModeDisabledMessage || undefined}
            >
              <button
                type="button"
                disabled={Boolean(ragModeDisabledMessage)}
                onClick={() => setPreferredChatMode("rag")}
                className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition ${
                  effectiveChatMode === "rag"
                    ? "bg-primary text-white"
                    : "text-text-muted hover:text-text"
                } disabled:cursor-not-allowed disabled:opacity-50`}
                aria-pressed={effectiveChatMode === "rag"}
              >
                {t("playground:chat.ragMode", "RAG mode")}
              </button>
            </Tooltip>
            {preferredChatMode !== null && (
              <button
                type="button"
                onClick={() => setPreferredChatMode(null)}
                className="text-xs text-text-muted transition hover:text-text hover:underline"
              >
                {t("playground:chat.modeAuto", "Auto")}
              </button>
            )}
          </div>
          <label className="flex items-center justify-between gap-2 text-sm text-text">
            <span>{t("playground:chat.responseStyleCompactLabel", "Style")}</span>
            <select
              aria-label={t("playground:chat.responseStyleAria", "Response style")}
              value={responseStyle}
              onChange={(event) =>
                setResponseStyle(event.target.value as ChatResponseStyle)
              }
              className="rounded border border-border bg-surface px-2 py-1.5 text-sm text-text"
            >
              {CHAT_RESPONSE_STYLE_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          <label className="flex items-center justify-between gap-2 text-sm text-text">
            <span>{t("playground:chat.responseLengthCompactLabel", "Length")}</span>
            <select
              aria-label={t("playground:chat.responseLengthAria", "Answer length")}
              value={responseLength}
              onChange={(event) =>
                setResponseLength(event.target.value as ChatResponseLength)
              }
              className="rounded border border-border bg-surface px-2 py-1.5 text-sm text-text"
            >
              {CHAT_RESPONSE_LENGTH_OPTIONS.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </label>
          {hasQueryableSelectedSources && (
            <label
              className="flex items-center justify-between gap-2 text-sm text-text"
              title={
                t(
                  "playground:chat.includeFullSourcesHint",
                  "Inject complete extracted source text with your question (helpful for synopsis-style prompts)."
                ) as string
              }
            >
              <span className="whitespace-nowrap">
                {t(
                  "playground:chat.includeFullSourcesCompactLabel",
                  "Full source text"
                )}
              </span>
              <Switch
                size="small"
                checked={includeFullSourceContents}
                onChange={setIncludeFullSourceContents}
                aria-label={t(
                  "playground:chat.includeFullSourcesAria",
                  "Include full source contents"
                )}
              />
            </label>
          )}
          {hasQueryableSelectedSources && (
            <button
              type="button"
              onClick={() =>
                setShowAdvancedRagSettings((current) => !current)
              }
              className="inline-flex items-center gap-1 rounded-full border border-border/70 bg-surface/80 px-2 py-1 text-xs text-text-muted transition hover:bg-surface2 hover:text-text"
              aria-expanded={showAdvancedRagSettings}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {t(
                "playground:chat.advancedRagSettings",
                "Advanced RAG settings"
              )}
            </button>
          )}
          <ChatContextIndicator
            selectedSources={sourceScopeSources}
            statusGuardrailsEnabled={statusGuardrailsEnabled}
          />
          {hasQueryableSelectedSources && showAdvancedRagSettings && (
            <div className="mb-2 rounded-lg border border-border/70 bg-surface2/40 p-3">
              <div className="space-y-3">
                <div>
                  <div className="mb-1 flex items-center justify-between text-xs text-text-muted">
                    <span>{t("playground:chat.ragTopK", "Top K")}</span>
                    <span className="font-medium text-text">{resolvedTopK}</span>
                  </div>
                  <Slider
                    ariaLabelForHandle={t("playground:chat.ragTopK", "Top K")}
                    min={1}
                    max={50}
                    step={1}
                    value={resolvedTopK}
                    onChange={handleTopKChange}
                  />
                </div>
                <div>
                  <div className="mb-1 flex items-center justify-between text-xs text-text-muted">
                    <span>
                      {t(
                        "playground:chat.ragSimilarityThreshold",
                        "Similarity threshold"
                      )}
                    </span>
                    <span className="font-medium text-text">
                      {similarityThreshold.toFixed(2)}
                    </span>
                  </div>
                  <Slider
                    ariaLabelForHandle={t(
                      "playground:chat.ragSimilarityThreshold",
                      "Similarity threshold"
                    )}
                    min={0}
                    max={1}
                    step={0.01}
                    value={similarityThreshold}
                    onChange={handleSimilarityThresholdChange}
                  />
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-xs text-text-muted">
                    {t("playground:chat.ragReranking", "Enable reranking")}
                  </span>
                  <Switch
                    size="small"
                    checked={rerankingEnabled}
                    onChange={handleRerankingToggle}
                    aria-label={t("playground:chat.ragReranking", "Enable reranking")}
                  />
                </div>
              </div>
            </div>
          )}
          <p className="text-xs text-text-muted">
            {t("playground:chat.inputKeyboardHint", "Enter or Cmd/Ctrl+Enter to send, Shift+Enter for new line")}
          </p>
        </div>
      </Modal>
      <EvidenceDrawer
        open={evidenceDrawerOpen}
        target={evidenceDrawerTarget}
        workspaceId={workspaceId}
        workspaceTag={workspaceTagForGrounding}
        matchedSource={
          evidenceDrawerTarget?.sourceId
            ? sources.find((s) => s.id === evidenceDrawerTarget.sourceId) ?? null
            : evidenceDrawerTarget?.mediaId
              ? sources.find((s) => s.mediaId === evidenceDrawerTarget.mediaId) ?? null
              : null
        }
        onClose={() => setEvidenceDrawerOpen(false)}
        onLocateInSources={(target) => {
          if (target.mediaId != null && focusSourceByMediaId(target.mediaId)) {
            setEvidenceDrawerOpen(false)
            return
          }
          if (target.sourceId) {
            focusSourceById(target.sourceId)
            setEvidenceDrawerOpen(false)
          }
        }}
      />
    </div>
  )
}

export default ChatPane
