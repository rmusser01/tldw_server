import { materializeWorkspaceOutputs } from "@/services/workspace-artifact-catalog"
import { SectionScopePicker } from "./SectionScopePicker"
import { ArtifactRunIdentity, LongDocumentWaitingGuidance } from "./ArtifactRunIdentity"
import { getSectionAnalysis, CurrentSectionAnalysisArtifactViewer } from "./SectionAnalysisArtifactViewer"
import { getSectionArtifactErrorMessage } from "@/utils/section-artifact-status"
import { hasUnfinishedSectionChecks } from "@/utils/claim-verification"
import type { ResearchWorkspaceSectionSelection } from "@/services/tldw/domains/workspace-api"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { speakBrowserUtterance } from "@/services/browser-speech"
import React, { Suspense, useState, useEffect, useRef } from "react"
import { useTranslation } from "react-i18next"
import { SafeRouterLink as Link } from "../SafeRouterLink"
import {
  Headphones,
  Video,
  Image,
  FileText,
  GitBranch,
  FileSpreadsheet,
  Layers,
  HelpCircle,
  Scale,
  Calendar,
  Presentation,
  Table as TableIconLucide,
  Loader2,
  CheckCircle,
  XCircle,
  Eye,
  History,
  Download,
  RefreshCw,
  Square,
  MessageCircle,
  Microscope,
  StickyNote,
  Plus,
  Briefcase,
  Pencil,
  Trash2,
  ChevronDown,
  ChevronUp,
  Settings2,
  PanelRightClose,
  ExternalLink,
  ShieldCheck
} from "lucide-react"
import {
  Button,
  Empty,
  Tooltip,
  Input,
  Modal,
  message,
  Slider,
  Select,
  Dropdown,
  Switch
} from "antd"
import { useMobile } from "@/hooks/useMediaQuery"
import { persistWorkspaceArtifact, persistWorkspaceArtifactReview, hasCanonicalArtifactWorkspace, WORKSPACE_ARTIFACT_SAVE_TIMEOUT_MS } from "@/services/workspace-artifact-persistence"
import { canEditStudioProject } from "@/services/workspace-artifact-project"
import { loadServicePromptSnapshot, type ServicePromptSnapshot } from "@/services/service-prompts"
import { canViewStudioHistory, getStoredWorkspaceFileRef, hasWorkspaceArtifactOrigin, sameWorkspaceArtifactPayload, workspaceArtifactDraftPayload } from "@/store/workspace-artifact-codec"
import { hasResearchWorkspaceMigrationTombstone, useWorkspaceStore } from "@/store/workspace"
import type { AudioTtsProvider } from "@/types/workspace"
import { OUTPUT_TYPES } from "@/types/workspace"
import type {
  ArtifactType,
  GeneratedArtifact,
  WorkspaceSource,
  WorkspaceSourceFolder,
  WorkspaceSourceFolderMembership
} from "@/types/workspace"
import type { WorkProductTemplateId } from "@/workspace-templates/types"
import {
  DEFAULT_WORK_PRODUCT_TEMPLATE_ID,
  getWorkProductTemplate
} from "@/workspace-templates/work-product-templates"
import { useStoreMessageOption } from "@/store/option"
import { useStoreChatModelSettings } from "@/store/model"
import {
  normalizeApiProviderKey,
  parseProviderQualifiedModelSelection
} from "@/utils/resolve-api-provider"
import { getWorkspaceStudioNoSourcesHint } from "../source-location-copy"
import { WorkProductTemplateChooser } from "./WorkProductTemplateChooser"
import {
  hasTraceableArtifactMetadata,
  TraceableArtifactDetail,
  TraceableArtifactSummary
} from "./TraceableArtifactDetail"
import {
  useArtifactGeneration,
  useAudioTtsSettings,
  useQuizParsing,
  useArtifactExport,
  useStudioDerivedState,
} from "./hooks"
import {
  estimateGenerationSeconds,
  encodeSlidesVisualStyleValue,
  type ArtifactGenerationOptions,
} from "./hooks/useArtifactGeneration"
import {
  STUDIO_DEFAULT_RAG_TOP_K,
  STUDIO_DEFAULT_RAG_MIN_SCORE,
  STUDIO_DEFAULT_ENABLE_RERANKING,
  STUDIO_DEFAULT_MAX_TOKENS,
  STUDIO_DEFAULT_SUMMARY_INSTRUCTION,
  OUTPUT_VIRTUALIZATION_THRESHOLD,
  OUTPUT_VIRTUAL_ROW_HEIGHT,
  OUTPUT_VIRTUAL_OVERSCAN
} from "./hooks/useStudioDerivedState"
import {
  TTS_PROVIDERS,
  AUDIO_FORMATS,
} from "./hooks/useAudioTtsSettings"
import {
  getResponsiveArtifactModalProps,
  SLIDES_EXPORT_FORMATS,
} from "./hooks/useArtifactExport"
import {
  getArtifactCapabilityId,
  getCapability,
  getCapabilityCopy,
  type ResearchWorkspaceCapabilityId,
  type ResearchWorkspaceCapabilityMode,
  type ResearchWorkspaceCapabilitiesResponse
} from "../research-workspace-capabilities"
import { buildLiteratureDeepResearchLaunchPath } from "./literature-deep-research-launch"
import { findProposalDeepResearchVerificationArtifact } from "./proposal-deep-research-verification"
import type { WorkspaceAgentTaskPrefill } from "../WorkspaceAgentTaskHandoffModal"
import { WORKSPACE_TASK_SOURCE_CONTEXT_LIMIT } from "../workspace-task-prefill"

// Re-export for external consumers
export { estimateGenerationSeconds, estimateGenerationTokens, estimateGenerationCostUsd } from "./hooks/useArtifactGeneration"

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

// Icon mapping for artifact types
const StoredMediaArtifactViewer = React.lazy(() => import("./StoredAudioArtifactViewer"))
const StudioProjectEditor = React.lazy(() => import("./StudioProjectEditor"))
const StudioHistoryDialog = React.lazy(() => import("./StudioHistoryDialog"))

const ARTIFACT_TYPE_ICONS: Record<ArtifactType, React.ElementType> = {
  audio_overview: Headphones,
  video_overview: Video,
  infographic: Image,
  summary: FileText,
  mindmap: GitBranch,
  report: FileSpreadsheet,
  compare_sources: Scale,
  flashcards: Layers,
  quiz: HelpCircle,
  timeline: Calendar,
  slides: Presentation,
  data_table: TableIconLucide
}

// Output type button configuration
const OUTPUT_BUTTONS: {
  type: ArtifactType
  label: string
  description: string
  icon: React.ElementType
}[] = [
  {
    type: "audio_overview",
    label: "Audio Summary",
    description:
      OUTPUT_TYPES.find((config) => config.type === "audio_overview")
        ?.description || "Generate a spoken summary of your sources",
    icon: Headphones
  },
  {
    type: "video_overview",
    label: "Video Overview",
    description:
      OUTPUT_TYPES.find((config) => config.type === "video_overview")
        ?.description || "Generate a narrated slideshow video from your sources",
    icon: Video
  },
  {
    type: "infographic",
    label: "Infographic",
    description:
      OUTPUT_TYPES.find((config) => config.type === "infographic")
        ?.description || "Generate an infographic image from your sources",
    icon: Image
  },
  {
    type: "summary",
    label: "Summary",
    description:
      OUTPUT_TYPES.find((config) => config.type === "summary")?.description ||
      "Create a concise summary of key points",
    icon: FileText
  },
  {
    type: "mindmap",
    label: "Mind Map",
    description:
      OUTPUT_TYPES.find((config) => config.type === "mindmap")?.description ||
      "Visualize concepts and relationships",
    icon: GitBranch
  },
  {
    type: "report",
    label: "Report",
    description:
      OUTPUT_TYPES.find((config) => config.type === "report")?.description ||
      "Generate a detailed report document",
    icon: FileSpreadsheet
  },
  {
    type: "compare_sources",
    label: "Compare Sources",
    description:
      OUTPUT_TYPES.find((config) => config.type === "compare_sources")
        ?.description ||
      "Compare claims, evidence, and disagreements across selected sources",
    icon: Scale
  },
  {
    type: "flashcards",
    label: "Flashcards",
    description:
      OUTPUT_TYPES.find((config) => config.type === "flashcards")?.description ||
      "Create study flashcards for review",
    icon: Layers
  },
  {
    type: "quiz",
    label: "Quiz",
    description:
      OUTPUT_TYPES.find((config) => config.type === "quiz")?.description ||
      "Generate a quiz to test understanding",
    icon: HelpCircle
  },
  {
    type: "timeline",
    label: "Timeline",
    description:
      OUTPUT_TYPES.find((config) => config.type === "timeline")?.description ||
      "Create a chronological timeline",
    icon: Calendar
  },
  {
    type: "slides",
    label: "Slides",
    description:
      OUTPUT_TYPES.find((config) => config.type === "slides")?.description ||
      "Generate presentation slides",
    icon: Presentation
  },
  {
    type: "data_table",
    label: "Data Table",
    description:
      OUTPUT_TYPES.find((config) => config.type === "data_table")
        ?.description || "Extract structured data into a table",
    icon: TableIconLucide
  }
]

const OUTPUT_GROUPS: Array<{
  id: string
  label: string
  types: ArtifactType[]
}> = [
  {
    id: "notebook-basics",
    label: "Notebook basics",
    types: [
      "summary",
      "audio_overview",
      "video_overview",
      "infographic",
      "mindmap",
      "flashcards",
      "quiz"
    ]
  },
  {
    id: "reports-and-tables",
    label: "Reports and tables",
    types: ["report", "slides", "data_table"]
  },
  {
    id: "evidence-analysis",
    label: "Evidence analysis",
    types: ["compare_sources", "timeline"]
  }
]
const WORKSPACE_TASK_ARTIFACT_CONTEXT_LIMIT = 5

// Primary output types shown by default; remaining are collapsed behind an expander
const PRIMARY_OUTPUT_TYPES = new Set<ArtifactType>([
  "summary",
  "audio_overview",
  "video_overview",
  "infographic",
  "mindmap",
  "flashcards",
  "quiz"
])

const DEFAULT_CLAIMS_VERIFICATION_PROVIDER_VALUE = "__default__"

const getStudioWorkspaceSourceStatus = (source: WorkspaceSource) =>
  source.status || "ready"

const hasStudioUsableExtractedText = (source: WorkspaceSource) => {
  const readiness = source.readiness
  return Boolean(
    readiness?.text_extracted &&
      (readiness.fts_ready || readiness.citation_ready)
  )
}

const isStudioWorkspaceSourceUsable = (source: WorkspaceSource) => {
  const status = getStudioWorkspaceSourceStatus(source)
  if (status === "ready") return true
  if (status !== "processing") return false
  return hasStudioUsableExtractedText(source)
}

const normalizeStudioChatModelId = (value: unknown): string => {
  if (typeof value !== "string") return ""
  const trimmed = value.trim()
  const modelId = trimmed.toLowerCase().startsWith("tldw:")
    ? trimmed.slice(5).trim()
    : trimmed
  return parseProviderQualifiedModelSelection(modelId).modelId
}

const buildSelectedModelUnavailableMessage = (
  model: {
    readinessMessage?: string
    readinessReasonCode?: string
    availability?: string
  } | null,
  selectedModelValue: string
) => {
  const readinessMessage =
    typeof model?.readinessMessage === "string"
      ? model.readinessMessage.trim()
      : ""
  if (readinessMessage) return readinessMessage

  const reasonCode =
    typeof model?.readinessReasonCode === "string"
      ? model.readinessReasonCode.trim().toLowerCase()
      : ""
  if (reasonCode === "egress_blocked") {
    return "The selected Studio model is blocked by the server egress policy. Update the allowed endpoint or choose another configured model."
  }
  if (reasonCode === "missing_credentials") {
    return "The selected Studio model needs provider credentials before Studio can generate outputs."
  }
  if (reasonCode === "endpoint_unreachable") {
    return "The selected Studio model endpoint could not be reached. Start the local provider or choose another configured model."
  }
  if (reasonCode === "unsupported_chat_provider") {
    return "The selected Studio model uses a provider that is not available for chat generation."
  }

  const availability =
    typeof model?.availability === "string" ? model.availability.trim() : ""
  return availability
    ? `The selected Studio model (${selectedModelValue}) is ${availability}. Choose another configured model before generating outputs.`
    : null
}

const isStudioTextReadyProcessingSource = (source: WorkspaceSource) =>
  getStudioWorkspaceSourceStatus(source) === "processing" &&
  hasStudioUsableExtractedText(source)

const getStudioEffectiveSelectedSources = (input: {
  sources: WorkspaceSource[]
  selectedSourceIds: string[]
  selectedSourceFolderIds: string[]
  sourceFolders: WorkspaceSourceFolder[]
  sourceFolderMemberships: WorkspaceSourceFolderMembership[]
}): WorkspaceSource[] => {
  const {
    sources,
    selectedSourceIds,
    selectedSourceFolderIds,
    sourceFolders,
    sourceFolderMemberships
  } = input
  const selectedIds = new Set(selectedSourceIds)
  if (selectedSourceFolderIds.length > 0) {
    const childrenByParentId = new Map<string | null, string[]>()
    for (const folder of sourceFolders) {
      const siblings = childrenByParentId.get(folder.parentFolderId) || []
      siblings.push(folder.id)
      childrenByParentId.set(folder.parentFolderId, siblings)
    }

    const sourceIdsByFolderId = new Map<string, string[]>()
    for (const membership of sourceFolderMemberships) {
      const sourceIds = sourceIdsByFolderId.get(membership.folderId) || []
      sourceIds.push(membership.sourceId)
      sourceIdsByFolderId.set(membership.folderId, sourceIds)
    }

    const visitedFolderIds = new Set<string>()
    const visitFolder = (folderId: string) => {
      if (visitedFolderIds.has(folderId)) return
      visitedFolderIds.add(folderId)
      for (const sourceId of sourceIdsByFolderId.get(folderId) || []) {
        selectedIds.add(sourceId)
      }
      for (const childFolderId of childrenByParentId.get(folderId) || []) {
        visitFolder(childFolderId)
      }
    }

    for (const folderId of selectedSourceFolderIds) {
      visitFolder(folderId)
    }
  }

  return sources.filter((source) => selectedIds.has(source.id))
}

const buildSelectedSourceReadinessNotice = (input: {
  readyCount: number
  textReadyProcessingCount: number
  blockingProcessingCount: number
  errorCount: number
}): { title: string; description: string; blocking: boolean } | null => {
  const {
    readyCount,
    textReadyProcessingCount,
    blockingProcessingCount,
    errorCount
  } = input
  const usableCount = readyCount + textReadyProcessingCount
  if (
    textReadyProcessingCount === 0 &&
    blockingProcessingCount === 0 &&
    errorCount === 0
  ) {
    return null
  }

  const blocking = usableCount === 0
  if (blocking && blockingProcessingCount > 0 && errorCount === 0) {
    return {
      title: "Selected sources are still indexing",
      description:
        blockingProcessingCount === 1
          ? "1 selected source is still indexing. Studio outputs will enable when extraction and indexing finish."
          : `${blockingProcessingCount} selected sources are still indexing. Studio outputs will enable when extraction and indexing finish.`,
      blocking
    }
  }

  if (blocking && errorCount > 0 && blockingProcessingCount === 0) {
    return {
      title: "Selected sources need attention",
      description:
        errorCount === 1
          ? "1 selected source failed ingestion. Retry it from Sources or select another ready source."
          : `${errorCount} selected sources failed ingestion. Retry them from Sources or select another ready source.`,
      blocking
    }
  }

  if (blocking) {
    return {
      title: "Selected sources are not ready",
      description: `${blockingProcessingCount} selected source${
        blockingProcessingCount === 1 ? "" : "s"
      } still indexing and ${errorCount} selected source${
        errorCount === 1 ? "" : "s"
      } failed. Studio outputs need at least one source with extracted text.`,
      blocking
    }
  }

  if (
    textReadyProcessingCount > 0 &&
    blockingProcessingCount === 0 &&
    errorCount === 0 &&
    readyCount === 0
  ) {
    return {
      title: "Source text is ready",
      description:
        textReadyProcessingCount === 1
          ? "Studio can use the extracted text. Some search features are not ready."
          : "Studio can use the selected sources' extracted text. Some search features are not ready.",
      blocking
    }
  }

  if (blockingProcessingCount > 0 && errorCount > 0) {
    return {
      title: "Some selected sources are not ready",
      description: `${blockingProcessingCount} selected source${
        blockingProcessingCount === 1 ? "" : "s"
      } still indexing and ${errorCount} selected source${
        errorCount === 1 ? "" : "s"
      } failed. Studio will use the ${usableCount} source${
        usableCount === 1 ? "" : "s"
      } with extracted text for now.`,
      blocking
    }
  }

  if (textReadyProcessingCount > 0 && errorCount > 0) {
    return {
      title: "Some selected sources are not ready",
      description: `${errorCount} selected source${
        errorCount === 1 ? "" : "s"
      } failed. Studio can use extracted text from ${usableCount} selected source${
        usableCount === 1 ? "" : "s"
      } for now.`,
      blocking
    }
  }

  if (blockingProcessingCount > 0) {
    return {
      title: "Some selected sources are still indexing",
      description:
        blockingProcessingCount === 1
          ? `1 selected source is still indexing. Studio will use the ${usableCount} source${
              usableCount === 1 ? "" : "s"
            } with extracted text for now.`
          : `${blockingProcessingCount} selected sources are still indexing. Studio will use the ${usableCount} source${
              usableCount === 1 ? "" : "s"
            } with extracted text for now.`,
      blocking
    }
  }

  if (textReadyProcessingCount > 0) {
    return {
      title: "Indexing is still running",
      description:
        textReadyProcessingCount === 1
          ? "Studio can use extracted text from 1 selected source while indexing continues."
          : `Studio can use extracted text from ${textReadyProcessingCount} selected sources while indexing continues.`,
      blocking
    }
  }

  return {
    title: "Some selected sources failed",
    description:
      errorCount === 1
        ? `1 selected source failed. Studio will use the ${usableCount} source${
            usableCount === 1 ? "" : "s"
          } with extracted text for now.`
        : `${errorCount} selected sources failed. Studio will use the ${usableCount} source${
            usableCount === 1 ? "" : "s"
          } with extracted text for now.`,
    blocking
  }
}

// Status icons for artifacts
const STATUS_ICONS: Record<
  GeneratedArtifact["status"],
  { icon: React.ElementType; className: string }
> = {
  pending: { icon: Loader2, className: "text-text-muted animate-spin" },
  generating: { icon: Loader2, className: "text-primary animate-spin" },
  completed: { icon: CheckCircle, className: "text-success" },
  failed: { icon: XCircle, className: "text-error" }
}

function SavedOutputCard({ artifact, onOpen }: { artifact: GeneratedArtifact; onOpen: (detail: GeneratedArtifact) => void }) {
  const { t } = useTranslation("playground")
  const [loading, setLoading] = React.useState(false)
  const [error, setError] = React.useState("")
  const pending = React.useRef<AbortController | null>(null)
  React.useEffect(() => () => pending.current?.abort(), [])
  const open = async () => {
    if (pending.current || !artifact.detailDeferred) return
    const controller = new AbortController()
    pending.current = controller
    setLoading(true)
    setError("")
    try {
      const detail = await materializeWorkspaceOutputs(artifact.detailDeferred.workspaceId, artifact, controller.signal)
      if (detail) onOpen(detail)
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : "Could not open the saved output.")
    } finally {
      pending.current = null
      setLoading(false)
    }
  }
  return <div data-testid={`studio-artifact-card-${artifact.id}`} className="rounded border border-border p-3">
    <div className="font-medium">{artifact.title}</div>
    <ArtifactRunIdentity artifact={artifact} />
    <div className="text-xs text-text-muted">
      v{artifact.version}
      {artifact.reviewStatus && ` · ${artifact.reviewStatus.replace(/_/g, " ")}`}
      {artifact.status === "failed" && " · Incomplete"}
    </div>
    <button type="button" className="mt-2 text-sm text-primary" disabled={loading} onClick={open}>
      {loading ? t("studio.loadingOutputViewer", "Loading output viewer...") : t("common:view", "View")}
    </button>
    {error && <p role="alert" className="text-sm text-error">{error}</p>}
  </div>
}

const MindMapArtifactViewer = React.lazy(() =>
  import("./ArtifactModalContent").then((module) => ({
    default: module.MindMapArtifactViewer
  }))
)

const DataTableArtifactViewer = React.lazy(() =>
  import("./ArtifactModalContent").then((module) => ({
    default: module.DataTableArtifactViewer
  }))
)

const VideoOverviewArtifactViewer = React.lazy(() =>
  import("./ArtifactModalContent").then((module) => ({
    default: module.VideoOverviewArtifactViewer
  }))
)

const InfographicArtifactViewer = React.lazy(() =>
  import("./ArtifactModalContent").then((module) => ({
    default: module.InfographicArtifactViewer
  }))
)

const FlashcardArtifactEditor = React.lazy(() =>
  import("./ArtifactModalContent").then((module) => ({
    default: module.FlashcardArtifactEditor
  }))
)

const QuizArtifactEditor = React.lazy(() =>
  import("./ArtifactModalContent").then((module) => ({
    default: module.QuizArtifactEditor
  }))
)

const ProposalDeepResearchVerificationViewer = React.lazy(() =>
  import("./ArtifactModalContent").then((module) => ({
    default: module.ProposalDeepResearchVerificationViewer
  }))
)

const QuickNotesSection = React.lazy(() =>
  import("./QuickNotesSection").then((module) => ({
    default: module.QuickNotesSection
  }))
)

const renderArtifactModalContent = (
  node: React.ReactNode,
  loadingLabel: string
) => (
  <Suspense
    fallback={
      <div className="flex min-h-[200px] items-center justify-center text-sm text-text-muted">
        {loadingLabel}
      </div>
    }
  >
    {node}
  </Suspense>
)

type BrowserSpeechArtifactViewerProps = {
  content: string
  playbackRate?: number
}

const BrowserSpeechArtifactViewer: React.FC<BrowserSpeechArtifactViewerProps> = ({
  content,
  playbackRate = 1
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [speechState, setSpeechState] = useState<
    "idle" | "speaking" | "paused" | "unavailable"
  >(
    typeof window === "undefined" || !("speechSynthesis" in window)
      ? "unavailable"
      : "idle"
  )
  const utteranceRef = useRef<SpeechSynthesisUtterance | null>(null)

  useEffect(() => {
    return () => {
      if (
        typeof window !== "undefined" &&
        "speechSynthesis" in window &&
        utteranceRef.current
      ) {
        window.speechSynthesis.cancel()
      }
      utteranceRef.current = null
    }
  }, [])

  const handlePlay = () => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setSpeechState("unavailable")
      return
    }

    const synthesis = window.speechSynthesis
    if (speechState === "paused" && synthesis.paused) {
      synthesis.resume()
      setSpeechState("speaking")
      return
    }

    synthesis.cancel()
    const utterance = new SpeechSynthesisUtterance(content)
    utterance.rate = Number.isFinite(playbackRate) && playbackRate > 0 ? playbackRate : 1
    utterance.onstart = () => setSpeechState("speaking")
    utterance.onpause = () => setSpeechState("paused")
    utterance.onresume = () => setSpeechState("speaking")
    utterance.onend = () => setSpeechState("idle")
    utterance.onerror = () => setSpeechState("idle")
    utteranceRef.current = utterance
    speakBrowserUtterance(synthesis, utterance)
    setSpeechState("speaking")
  }

  const handlePauseToggle = () => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setSpeechState("unavailable")
      return
    }

    const synthesis = window.speechSynthesis
    if (synthesis.paused) {
      synthesis.resume()
      setSpeechState("speaking")
      return
    }

    if (synthesis.speaking) {
      synthesis.pause()
      setSpeechState("paused")
    }
  }

  const handleStop = () => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setSpeechState("unavailable")
      return
    }

    window.speechSynthesis.cancel()
    utteranceRef.current = null
    setSpeechState("idle")
  }

  const statusText =
    speechState === "speaking"
      ? t("playground:studio.browserAudioSpeaking", "Speaking in your browser.")
      : speechState === "paused"
        ? t("playground:studio.browserAudioPaused", "Browser speech is paused.")
        : speechState === "unavailable"
          ? t(
              "playground:studio.browserAudioUnavailable",
              "Browser speech playback is unavailable in this environment."
            )
          : t(
              "playground:studio.browserAudioReady",
              "Use your browser to play this audio summary."
            )

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <Button type="primary" onClick={handlePlay}>
          {speechState === "paused"
            ? t("common:resume", "Resume")
            : t("common:play", "Play")}
        </Button>
        <Button
          onClick={handlePauseToggle}
          disabled={speechState !== "speaking" && speechState !== "paused"}
        >
          {speechState === "paused"
            ? t("common:resume", "Resume")
            : t("common:pause", "Pause")}
        </Button>
        <Button onClick={handleStop} disabled={speechState === "idle"}>
          {t("common:stop", "Stop")}
        </Button>
      </div>
      <p className="text-sm text-text-muted">{statusText}</p>
      <div className="max-h-64 overflow-y-auto whitespace-pre-wrap rounded bg-surface2 p-3 text-sm">
        {content}
      </div>
    </div>
  )
}

const getArtifactOutboundToolLink = (
  artifact: GeneratedArtifact
): { label: string; to: string } | null => {
  const data = (artifact.data || {}) as Record<string, unknown>
  switch (artifact.type) {
    case "flashcards": {
      const deckId = data.deckId ?? data.deck_id
      return {
        label: "Study in Flashcards",
        to: deckId
          ? `/flashcards?tab=review&deck_id=${encodeURIComponent(String(deckId))}&include_workspace_items=1`
          : "/flashcards?tab=review&include_workspace_items=1"
      }
    }
    case "quiz":
      return { label: "Open in Quiz", to: "/quiz" }
    case "slides": {
      const presentationId = data.presentationId ?? data.presentation_id
      return {
        label: "Open in Presentation Studio",
        to: presentationId
          ? `/presentation-studio?presentationId=${encodeURIComponent(String(presentationId))}`
          : "/presentation-studio"
      }
    }
    case "audio_overview":
      return { label: "Open in Audio Studio", to: "/audio-studio" }
    case "data_table":
      return { label: "Open in Data Tables", to: "/data-tables" }
    default:
      return null
  }
}

const isArtifactClaimChecked = (artifact: GeneratedArtifact): boolean => {
  const data = (artifact.data || {}) as Record<string, unknown>
  return Boolean(
    data.claimVerification ||
      data.claim_verification ||
      artifact.producerMetadata?.claimsVerificationVerdict ||
      artifact.producerMetadata?.claimsVerificationProvider
  )
}

const renderQuickNotesSection = (
  serverWorkspaceId?: string | null,
  noteWriteWorkspaceId?: string | null
) => (
  <Suspense
    fallback={
      <div className="flex min-h-[220px] flex-1 items-center justify-center border-t border-border px-4 py-3 text-sm text-text-muted">
        Loading notes...
      </div>
    }
  >
    <QuickNotesSection serverWorkspaceId={serverWorkspaceId} noteWriteWorkspaceId={noteWriteWorkspaceId} />
  </Suspense>
)

// ─────────────────────────────────────────────────────────────────────────────
// Component
// ─────────────────────────────────────────────────────────────────────────────

interface StudioPaneProps {
  serverWorkspaceId?: string | null
  noteWriteWorkspaceId?: string | null
  /** Callback to hide/collapse the pane */
  onHide?: () => void
  /** Callback to focus or open the workspace Sources pane/tab */
  onRequestSources?: () => void
  /** Backend-owned Research Workspace capability health contract */
  researchWorkspaceCapabilities?: ResearchWorkspaceCapabilitiesResponse
  /** Refresh capability health before expensive generation actions */
  onRefreshResearchWorkspaceCapabilities?: () => Promise<ResearchWorkspaceCapabilitiesResponse>
  /** Open the shared governed workspace agent-task handoff. */
  onStartWorkspaceTask?: (prefill: WorkspaceAgentTaskPrefill) => void
}

/**
 * StudioPane - Right pane for generating outputs
 */
export const StudioPane: React.FC<StudioPaneProps> = ({
  serverWorkspaceId, noteWriteWorkspaceId,
  onHide,
  onRequestSources,
  researchWorkspaceCapabilities,
  onRefreshResearchWorkspaceCapabilities,
  onStartWorkspaceTask
}) => {
  const { t } = useTranslation(["playground", "common"])
  const isMobile = useMobile()
  const [messageApi, contextHolder] = message.useMessage()
  const [artifactModal, artifactModalContextHolder] = Modal.useModal()

  // Store state
  const selectedSourceIds = useWorkspaceStore((s) => s.selectedSourceIds)
  const selectedSourceFolderIds = useWorkspaceStore(
    (s) => s.selectedSourceFolderIds
  ) || []
  const workspaceSources = useWorkspaceStore((s) => s.sources) || []
  const sourceFolders = useWorkspaceStore((s) => s.sourceFolders) || []
  const sourceFolderMemberships = useWorkspaceStore(
    (s) => s.sourceFolderMemberships
  ) || []
  const generatedArtifacts = useWorkspaceStore((s) => s.generatedArtifacts) || []
  const isGeneratingOutput = useWorkspaceStore((s) => s.isGeneratingOutput)
  const generatingOutputType = useWorkspaceStore((s) => s.generatingOutputType)
  const workspaceId = useWorkspaceStore((s) => s.workspaceId)
  const entryLifetime = useRef({ mounted: false, epoch: 0 })
  useEffect(() => {
    const lifetime = entryLifetime.current
    lifetime.mounted = true
    lifetime.epoch += 1
    return () => {
      lifetime.mounted = false
      lifetime.epoch += 1
    }
  }, [workspaceId])
  const workspaceName = useWorkspaceStore((s) => s.workspaceName)
  const workspaceTag = useWorkspaceStore((s) => s.workspaceTag)
  const studyMaterialsPolicy = useWorkspaceStore((s) => s.studyMaterialsPolicy)
  const audioSettings = useWorkspaceStore((s) => s.audioSettings)
  const noteFocusTarget = useWorkspaceStore((s) => s.noteFocusTarget)

  // Store actions
  const addArtifact = useWorkspaceStore((s) => s.addArtifact)
  const updateArtifactStatus = useWorkspaceStore((s) => s.updateArtifactStatus)
  const removeArtifact = useWorkspaceStore((s) => s.removeArtifact)
  const restoreArtifact = useWorkspaceStore((s) => s.restoreArtifact)
  const setIsGeneratingOutput = useWorkspaceStore((s) => s.setIsGeneratingOutput)
  const setAudioSettings = useWorkspaceStore((s) => s.setAudioSettings)
  const captureToCurrentNote = useWorkspaceStore((s) => s.captureToCurrentNote)

  // Workspace chat/store options
  const selectedModel = useStoreMessageOption((s) => s.selectedModel)
  const setSelectedModel = useStoreMessageOption((s) => s.setSelectedModel)
  const ragSearchMode = useStoreMessageOption((s) => s.ragSearchMode)
  const setRagSearchMode = useStoreMessageOption((s) => s.setRagSearchMode)
  const ragTopK = useStoreMessageOption((s) => s.ragTopK)
  const setRagTopK = useStoreMessageOption((s) => s.setRagTopK)
  const ragEnableCitations = useStoreMessageOption((s) => s.ragEnableCitations)
  const setRagEnableCitations = useStoreMessageOption((s) => s.setRagEnableCitations)
  const ragAdvancedOptions = useStoreMessageOption((s) => s.ragAdvancedOptions)
  const setRagAdvancedOptions = useStoreMessageOption((s) => s.setRagAdvancedOptions)

  const apiProvider = useStoreChatModelSettings((s) => s.apiProvider)
  const temperature = useStoreChatModelSettings((s) => s.temperature)
  const topP = useStoreChatModelSettings((s) => s.topP)
  const numPredict = useStoreChatModelSettings((s) => s.numPredict)
  const setApiProvider = useStoreChatModelSettings((s) => s.setApiProvider)
  const setTemperature = useStoreChatModelSettings((s) => s.setTemperature)
  const setTopP = useStoreChatModelSettings((s) => s.setTopP)
  const setNumPredict = useStoreChatModelSettings((s) => s.setNumPredict)
  const updateModelSetting = useStoreChatModelSettings((s) => s.updateSetting)

  // Local UI state
  const [slidesVisualStyleValue, setSlidesVisualStyleValue] = useState("")
  const [selectedWorkProductTemplateId, setSelectedWorkProductTemplateId] =
    useState<WorkProductTemplateId>(DEFAULT_WORK_PRODUCT_TEMPLATE_ID)
  const [selectedFlashcardDeck, setSelectedFlashcardDeck] = useState<"auto" | number>("auto")
  const [claimsVerificationProvider, setClaimsVerificationProvider] = useState(
    DEFAULT_CLAIMS_VERIFICATION_PROVIDER_VALUE
  )
  const [claimsVerificationModel, setClaimsVerificationModel] = useState<
    string | undefined
  >(undefined)
  const [activeOutputType, setActiveOutputType] = useState<ArtifactType | null>(null)
  const [moreOutputsExpanded, setMoreOutputsExpanded] = useState(false)
  const [generationElapsedSeconds, setGenerationElapsedSeconds] = useState(0)

  // Collapsible sections
  const [studioOptionsExpanded, setStudioOptionsExpanded] = useState(false)
  const [studioExpanded, setStudioExpanded] = useState(false)
  const [outputsExpanded, setOutputsExpanded] = useState(true)
  const outputListContainerRef = useRef<HTMLDivElement | null>(null)
  const [outputListScrollTop, setOutputListScrollTop] = useState(0)
  const [outputListViewportHeight, setOutputListViewportHeight] = useState(320)

  // ── Derived values ──

  const effectiveSelectedSources = React.useMemo(
    () =>
      getStudioEffectiveSelectedSources({
        sources: workspaceSources,
        selectedSourceIds,
        selectedSourceFolderIds,
        sourceFolders,
        sourceFolderMemberships
      }),
    [
      sourceFolderMemberships,
      sourceFolders,
      selectedSourceFolderIds,
      selectedSourceIds,
      workspaceSources
    ]
  )
  const usableSelectedSources = React.useMemo(
    () =>
      effectiveSelectedSources.filter(
        (source) => isStudioWorkspaceSourceUsable(source)
      ),
    [effectiveSelectedSources]
  )
  const selectedMediaIds = React.useMemo(
    () => usableSelectedSources.map((source) => source.mediaId),
    [usableSelectedSources]
  )
  const selectedSources = usableSelectedSources.filter((source) =>
    selectedMediaIds.includes(source.mediaId)
  )
  const hasSelectedSources = selectedMediaIds.length > 0
  const hasSelectedSourceIntent = effectiveSelectedSources.length > 0
  const selectedMediaCount = selectedMediaIds.length
  const selectedReadySourceCount = effectiveSelectedSources.filter(
    (source) => getStudioWorkspaceSourceStatus(source) === "ready"
  ).length
  const selectedTextReadyProcessingSourceCount = effectiveSelectedSources.filter(
    isStudioTextReadyProcessingSource
  ).length
  const selectedBlockingProcessingSourceCount = effectiveSelectedSources.filter(
    (source) =>
      getStudioWorkspaceSourceStatus(source) === "processing" &&
      !isStudioTextReadyProcessingSource(source)
  ).length
  const selectedErrorSourceCount = effectiveSelectedSources.filter(
    (source) => getStudioWorkspaceSourceStatus(source) === "error"
  ).length
  const selectedSourceReadinessNotice = buildSelectedSourceReadinessNotice({
    readyCount: selectedReadySourceCount,
    textReadyProcessingCount: selectedTextReadyProcessingSourceCount,
    blockingProcessingCount: selectedBlockingProcessingSourceCount,
    errorCount: selectedErrorSourceCount
  })
  const buildStudioWorkspaceTaskPrefill = React.useCallback((): WorkspaceAgentTaskPrefill => {
    const sourceContextSources = (effectiveSelectedSources || []).slice(
      0,
      WORKSPACE_TASK_SOURCE_CONTEXT_LIMIT
    )
    const selectedSourceTitles = sourceContextSources.map(
      (source) => source.title || source.id
    )
    const contextArtifacts = (generatedArtifacts || []).slice(
      0,
      WORKSPACE_TASK_ARTIFACT_CONTEXT_LIMIT
    )
    const artifactTitles = contextArtifacts.map(
      (artifact) => artifact.title || artifact.id
    )
    const descriptionLines = [
      t(
        "playground:studio.workspaceTaskDescriptionIntro",
        "Workspace task from Studio."
      ),
      "",
      selectedSourceTitles.length > 0
        ? t("playground:studio.workspaceTaskSelectedSources", "Selected sources:")
        : t("playground:studio.workspaceTaskNoSources", "No selected sources."),
      ...selectedSourceTitles.map((title) => `- ${title}`),
      ...(contextArtifacts.length > 0
        ? [
            "",
            t(
              "playground:studio.workspaceTaskGeneratedArtifacts",
              "Generated outputs:"
            ),
            ...contextArtifacts.map(
              (artifact) => `- ${artifact.title || artifact.id} (${artifact.status})`
            )
          ]
        : []),
      "",
      t(
        "playground:studio.workspaceTaskSaveBackNote",
        "Save completed results back through Studio outputs or notes when appropriate."
      )
    ]

    return {
      title: t("playground:studio.workspaceTaskTitle", "Continue Studio work"),
      description: descriptionLines.join("\n"),
      metadata: {
        entrypoint: "studio",
        workspaceId: workspaceId || null,
        workspaceTag: workspaceTag || null,
        selectedSourceIds: sourceContextSources.map((source) => source.id),
        selectedSourceTitles,
        selectedSourceCount: effectiveSelectedSources.length,
        artifactIds: contextArtifacts.map((artifact) => artifact.id),
        artifactTitles
      }
    }
  }, [effectiveSelectedSources, generatedArtifacts, t, workspaceId, workspaceTag])
  const handleStartWorkspaceTask = React.useCallback(() => {
    onStartWorkspaceTask?.(buildStudioWorkspaceTaskPrefill())
  }, [buildStudioWorkspaceTaskPrefill, onStartWorkspaceTask])
  const selectedModelValue =
    typeof selectedModel === "string" ? selectedModel.trim() : ""
  const hasSelectedModelValue = selectedModelValue.length > 0
  const selectedModelCatalogKey = normalizeStudioChatModelId(selectedModelValue)
  const selectedModelSelection = parseProviderQualifiedModelSelection(selectedModelValue)
  const baseModelPrerequisiteMessage = hasSelectedModelValue
    ? null
    : t(
        "playground:studio.selectModelFirst",
        "Select a chat model before generating Studio outputs."
      )
  const sourcePrerequisiteMessage =
    selectedSourceReadinessNotice?.blocking
      ? selectedSourceReadinessNotice.description
      : null
  const normalizedApiProvider =
    typeof apiProvider === "string" && apiProvider.trim().length > 0
      ? apiProvider.trim().toLowerCase()
      : "__auto__"

  const studioDerived = useStudioDerivedState({
    ragTopK,
    ragAdvancedOptions,
    temperature,
    topP,
    numPredict,
    provider: selectedModelSelection.provider || normalizedApiProvider,
    setRagTopK,
    setRagAdvancedOptions,
    setTemperature,
    setTopP,
    generatedArtifacts,
    outputListScrollTop,
    outputListViewportHeight
  })
  const {
    normalizedRagAdvancedOptions,
    resolvedSummaryInstruction,
    resolvedStudioTopK,
    studioSimilarityThreshold,
    studioRerankingEnabled,
    resolvedTemperature,
    resolvedTopP,
    resolvedNumPredict,
    patchRagAdvancedOptions,
    handleStudioTopKChange,
    handleStudioSimilarityThresholdChange,
    handleStudioTemperatureChange,
    handleStudioTopPChange,
    useVirtualizedOutputs,
    visibleArtifacts,
    virtualOutputTopPadding,
    virtualOutputBottomPadding
  } = studioDerived

  const contextualAudioSettingsVisible =
    activeOutputType === "audio_overview" ||
    activeOutputType === "video_overview" ||
    generatingOutputType === "audio_overview" ||
    generatingOutputType === "video_overview"
  const studioControlSize = isMobile ? "large" : "small"
  const summaryUsesDirectSourceGeneration =
    activeOutputType === "summary" || generatingOutputType === "summary"
  const mobileSliderClassName = isMobile
    ? "[&_.ant-slider-rail]:!h-2 [&_.ant-slider-track]:!h-2 [&_.ant-slider-handle]:!h-5 [&_.ant-slider-handle]:!w-5"
    : undefined
  const claimsVerificationProviderForRequest =
    claimsVerificationProvider === DEFAULT_CLAIMS_VERIFICATION_PROVIDER_VALUE
      ? undefined
      : claimsVerificationProvider
  const claimsVerificationModelForRequest =
    typeof claimsVerificationModel === "string" &&
    claimsVerificationModel.trim().length > 0
      ? claimsVerificationModel.trim()
      : undefined

  // ── Hooks ──

  const [sectionScopeOpen, setSectionScopeOpen] = React.useState(false)
  const [sectionSelections, setSectionSelections] = React.useState<ResearchWorkspaceSectionSelection[]>([])
  const selectedSections = React.useMemo(() => sectionSelections.filter(section =>
    selectedSources.some(source => source.id === section.source_id)), [sectionSelections, selectedSources])
  const changeSectionSelection = React.useCallback((sourceId: string, sections: ResearchWorkspaceSectionSelection[]) => {
    setSectionSelections(previous => [...previous.filter(section => section.source_id !== sourceId), ...sections])
  }, [])

  const artifactGeneration = useArtifactGeneration({
    selectedSections,
    messageApi,
    selectedMediaIds,
    selectedSources,
    selectedMediaCount,
    hasSelectedSources,
    audioSettings,
    workspaceTag,
    outputButtons: OUTPUT_BUTTONS,
    generatedArtifacts,
    isGeneratingOutput,
    generatingOutputType,
    addArtifact,
    updateArtifactStatus,
    setIsGeneratingOutput,
    selectedModel,
    normalizedApiProvider,
    claimsVerificationProvider: claimsVerificationProviderForRequest,
    claimsVerificationModel: claimsVerificationModelForRequest,
    resolvedTemperature,
    resolvedTopP,
    resolvedNumPredict,
    resolvedSummaryInstruction,
    slidesVisualStyleValue,
    selectedFlashcardDeck,
    workspaceId,
    workspaceName,
    studyMaterialsPolicy,
    ragAdvancedOptions: normalizedRagAdvancedOptions,
    t,
  })

  const {
    generationPhase,
    sectionProgress,
    chatModels: _chatModels,
    loadingChatModels,
    selectedUnavailableModel,
    recentOutputTypes: _recentOutputTypes,
    slidesVisualStyles: _slidesVisualStyles,
    slidesVisualStylesLoading,
    slidesVisualStyleValueLocal: _slidesVisualStyleValueLocal,
    setSlidesVisualStyleValueLocal: _setSlidesVisualStyleValueLocal,
    availableDecks,
    loadingDecks,
    providerOptions,
    modelOptions,
    selectedSlidesVisualStyle,
    groupedSlidesVisualStyles,
    etaSeconds,
    cumulativeUsage,
    handleGenerateOutput,
    handleCancelGeneration,
    unsavedArtifact,
    isSavingArtifact,
    handleRetryArtifactSave,
    loadFlashcardDecks,
  } = artifactGeneration

  const generatingSectionOutput = isGeneratingOutput &&
    ["summary", "report", "compare_sources"].includes(generatingOutputType || "") &&
    (selectedSections.length > 0 || Boolean(sectionProgress) || generatedArtifacts.some(artifact =>
      artifact.status === "generating" && artifact.type === generatingOutputType &&
      artifact.producerMetadata?.origin === "research_workspace_output_job"));

  const claimsVerificationModelOptions = React.useMemo(() => {
    if (!claimsVerificationProviderForRequest) {
      return []
    }
    const options = _chatModels
      .filter((model) => {
        const provider = String(
          model.chatProvider || model.provider || ""
        ).trim().toLowerCase()
        return provider === claimsVerificationProviderForRequest
      })
      .map((model) => ({
        value: model.id,
        label: model.name || model.id
      }))
    if (
      claimsVerificationModelForRequest &&
      !options.some((option) => option.value === claimsVerificationModelForRequest)
    ) {
      options.push({
        value: claimsVerificationModelForRequest,
        label: claimsVerificationModelForRequest
      })
    }
    return options
  }, [
    _chatModels,
    claimsVerificationModelForRequest,
    claimsVerificationProviderForRequest
  ])
  const claimsVerificationNotice = claimsVerificationProviderForRequest
    ? t("playground:studio.claimsVerificationOverrideNotice", {
        provider: claimsVerificationProviderForRequest,
        model: claimsVerificationModelForRequest || "provider default",
        defaultValue:
          "Claims verification override active: {{provider}} / {{model}} will verify grounded outputs instead of the generation model."
      })
    : t(
        "playground:studio.claimsVerificationDefaultNotice",
        "Claims verification uses the Studio generation model unless you choose a verifier or the server config sets one."
      )

  const selectedModelMatchesChatCatalog =
    selectedModelCatalogKey.length > 0 &&
    _chatModels.some((model) => {
      if (
        typeof model.id !== "string" ||
        normalizeStudioChatModelId(model.id) !== selectedModelCatalogKey
      )
        return false
      if (!selectedModelSelection.provider) return true
      const catalogProvider =
        model.chatProvider ||
        parseProviderQualifiedModelSelection(model.id).provider ||
        model.provider
      return (
        normalizeApiProviderKey(catalogProvider) ===
        selectedModelSelection.provider
      )
    })
  const selectedModelIsStaleTldw =
    selectedModelValue.toLowerCase().startsWith("tldw:") &&
    !selectedModelMatchesChatCatalog
  const selectedModelLooksCatalogBacked =
    selectedModelValue.includes("/") ||
    selectedModelValue.toLowerCase().startsWith("tldw:") ||
    selectedModelSelection.isProviderQualified
  const unavailableSelectedModelMessage =
    hasSelectedModelValue && !selectedModelMatchesChatCatalog
      ? buildSelectedModelUnavailableMessage(
          selectedUnavailableModel,
          selectedModelValue
        )
      : null
  const staleTldwModelMessage = selectedModelIsStaleTldw && !unavailableSelectedModelMessage
    ? t(
        "playground:studio.staleTldwModel",
        "The selected Studio model is no longer available. Choose a configured model in Studio Options before generating outputs."
      )
    : null
  const catalogMissingModelMessage =
    !loadingChatModels &&
    hasSelectedModelValue &&
    selectedModelLooksCatalogBacked &&
    !selectedModelMatchesChatCatalog &&
    !unavailableSelectedModelMessage &&
    !staleTldwModelMessage
      ? "The selected Studio model is not available in the current chat model catalog. Choose another configured model before generating outputs."
      : null
  const hasSelectedModel =
    hasSelectedModelValue &&
    !selectedModelIsStaleTldw &&
    !unavailableSelectedModelMessage &&
    !catalogMissingModelMessage
  const modelPrerequisiteMessage =
    baseModelPrerequisiteMessage ||
    unavailableSelectedModelMessage ||
    staleTldwModelMessage ||
    catalogMissingModelMessage
  const generationPrerequisiteMessage =
    sourcePrerequisiteMessage || modelPrerequisiteMessage

  // Sync local slides style value with hook's local default when empty
  useEffect(() => {
    if (!slidesVisualStyleValue && _slidesVisualStyleValueLocal) {
      setSlidesVisualStyleValue(_slidesVisualStyleValueLocal)
    }
  }, [slidesVisualStyleValue, _slidesVisualStyleValueLocal])

  // Reset flashcard deck selection if the deck no longer exists
  useEffect(() => {
    if (
      selectedFlashcardDeck !== "auto" &&
      availableDecks.length > 0 &&
      !availableDecks.some((deck) => deck.id === selectedFlashcardDeck)
    ) {
      setSelectedFlashcardDeck("auto")
    }
  }, [availableDecks, selectedFlashcardDeck])

  // Elapsed-time counter while generating an artifact
  useEffect(() => {
    if (!isGeneratingOutput) {
      setGenerationElapsedSeconds(0)
      return
    }
    setGenerationElapsedSeconds(0)
    const id = setInterval(() => {
      setGenerationElapsedSeconds((prev) => prev + 1)
    }, 1000)
    return () => clearInterval(id)
  }, [isGeneratingOutput])

  const audioTts = useAudioTtsSettings({
    audioSettings,
    setAudioSettings,
    messageApi,
    t,
  })

  const {
    showTtsSettings,
    setShowTtsSettings,
    loadingVoices,
    previewingVoice,
    explicitBackendSupported,
    backendOptions,
    getVoiceOptions,
    getModelOptions: getTtsModelOptions,
    handleBackendChange,
    handlePreviewVoice,
  } = audioTts

  const showAudioSettingsPanel = showTtsSettings || contextualAudioSettingsVisible

  const getOutputCapability = React.useCallback(
    (
      type: ArtifactType,
      payload: ResearchWorkspaceCapabilitiesResponse | undefined =
        researchWorkspaceCapabilities
    ) => {
      if (!payload) return null
      return getCapability(payload, getArtifactCapabilityId(type))
    },
    [researchWorkspaceCapabilities]
  )

  const getOutputCapabilityCopy = React.useCallback(
    (
      type: ArtifactType,
      label: string,
      payload: ResearchWorkspaceCapabilitiesResponse | undefined =
        researchWorkspaceCapabilities
    ) => {
      const capability = getOutputCapability(type, payload)
      return capability ? getCapabilityCopy(capability, label) : null
    },
    [getOutputCapability, researchWorkspaceCapabilities]
  )

  const handleCapabilityAwareGenerateOutput = React.useCallback(
    async (type: ArtifactType, options?: ArtifactGenerationOptions) => {
      const button = OUTPUT_BUTTONS.find((entry) => entry.type === type)
      const label = button?.label ?? type.replace(/_/g, " ")
      const savedSectionRetry = options?.mode === "replace" && generatedArtifacts.some(artifact =>
        artifact.id === options.targetArtifactId && artifact.workspaceArtifactId &&
        ["summary", "report", "compare_sources"].includes(artifact.type) &&
        artifact.producerMetadata?.origin === "research_workspace_output_job" &&
        Array.isArray(artifact.producerMetadata?.source_ids) && artifact.producerMetadata.source_ids.length > 0)
      if (generationPrerequisiteMessage && !savedSectionRetry) {
        messageApi.warning(generationPrerequisiteMessage)
        return
      }
      let retired = false
      const clickEpoch = entryLifetime.current.epoch
      const clickWorkspace = useWorkspaceStore.getState().workspaceId
      const stopWatching = watchChatAccountChanges((invalidated) => {
        if (invalidated) retired = true
      })
      const isCurrentClick = () => !retired && entryLifetime.current.mounted &&
        entryLifetime.current.epoch === clickEpoch &&
        useWorkspaceStore.getState().workspaceId === clickWorkspace
      try {
        let capabilityPayload = researchWorkspaceCapabilities

        if (onRefreshResearchWorkspaceCapabilities) {
          try {
            capabilityPayload = await onRefreshResearchWorkspaceCapabilities()
          } catch {
            capabilityPayload = researchWorkspaceCapabilities
          }
        }

        if (!isCurrentClick()) return
        const refreshedCapability = getOutputCapability(type, capabilityPayload)
        if (refreshedCapability?.mode === "block") {
          messageApi.warning(
            getCapabilityCopy(refreshedCapability, label) ||
              t(
                "playground:studio.outputUnavailable",
                "{{label}} is unavailable while required services are offline.",
                { label }
              )
          )
          return
        }

        if (type === "audio_overview" || type === "video_overview") {
          setShowTtsSettings(true)
        }
        if (!isCurrentClick()) return
        await handleGenerateOutput(type, options)
      } finally { stopWatching() }
    },
    [
      generationPrerequisiteMessage,
      generatedArtifacts,
      getOutputCapability,
      handleGenerateOutput,
      messageApi,
      onRefreshResearchWorkspaceCapabilities,
      researchWorkspaceCapabilities,
      setShowTtsSettings,
      t
    ]
  )

  const quizParsing = useQuizParsing()

  const {
    getArtifactFlashcards,
    formatFlashcardsContent,
    getArtifactQuizQuestions,
    formatQuizQuestionsContent: formatQuizContent,
  } = quizParsing

  const artifactExport = useArtifactExport({
    workspaceId,
    messageApi,
    isMobile,
    generatedArtifacts,
    removeArtifact,
    restoreArtifact,
    captureToCurrentNote,
    t,
  })

  const {
    handleDeleteArtifact,
    handleDiscussArtifact,
    handleSaveArtifactToNotes,
    handleDownloadArtifact,
    handleSlidesDownload,
    handleIconButtonKeyDown,
  } = artifactExport

  // ── Side effects ──

  const [studioSectionTab, setStudioSectionTab] = useState<"outputs" | "notes">("outputs")
  const [outputFilterQuery, setOutputFilterQuery] = useState("")

  useEffect(() => {
    if (!noteFocusTarget) return
    setStudioSectionTab("notes")
  }, [noteFocusTarget])

  useEffect(() => {
    const container = outputListContainerRef.current
    if (!container) return

    const syncViewportHeight = () => {
      setOutputListViewportHeight(container.clientHeight || 320)
    }

    syncViewportHeight()

    if (typeof ResizeObserver === "undefined") {
      return
    }

    const observer = new ResizeObserver(() => {
      syncViewportHeight()
    })
    observer.observe(container)

    return () => {
      observer.disconnect()
    }
  }, [outputsExpanded])

  useEffect(() => {
    if (!useVirtualizedOutputs) {
      setOutputListScrollTop(0)
      return
    }

    const container = outputListContainerRef.current
    if (!container) return

    const maxScrollTop = Math.max(
      0,
      generatedArtifacts.length * OUTPUT_VIRTUAL_ROW_HEIGHT - outputListViewportHeight
    )

    if (container.scrollTop > maxScrollTop) {
      container.scrollTop = maxScrollTop
      setOutputListScrollTop(maxScrollTop)
    }
  }, [generatedArtifacts.length, outputListViewportHeight, useVirtualizedOutputs])

  const openEditors = useRef(new Set<() => void>())
  const [outputEditor, setOutputEditor] = useState<{
    mode: "project" | "history"
    workspaceId: string
    artifact: GeneratedArtifact | null
    isCurrent: () => boolean
    onClose: () => void
  } | null>(null)
  useEffect(() => () => {
    for (const close of [...openEditors.current]) close()
  }, [workspaceId])

  const createEditorGuard = () => {
    let open = true
    let destroy = () => {}
    const retire = () => {
      open = false
      stopWatching()
      openEditors.current.delete(close)
    }
    const close = () => { retire(); destroy() }
    const stopWatching = watchChatAccountChanges(invalidated => {
      if (invalidated) close()
    })
    return {
      isCurrent: () => open && useWorkspaceStore.getState().workspaceId === workspaceId,
      close,
      afterClose: retire,
      attach: (modal: { destroy: () => void }) => {
        destroy = () => modal.destroy()
        if (open) openEditors.current.add(close)
        else destroy()
      },
    }
  }

  const openOutputEditor = (mode: "project" | "history", artifact: GeneratedArtifact | null) => {
    if (!workspaceId || outputEditor) return
    const guard = createEditorGuard()
    setOutputEditor({ mode, workspaceId, artifact, isCurrent: guard.isCurrent, onClose: guard.close })
    // React can batch a switch away and back into one render.
    const stopWorkspace = useWorkspaceStore.subscribe(() => {
      if (!guard.isCurrent()) guard.close()
    })
    guard.attach({ destroy: () => {
      stopWorkspace()
      setOutputEditor(null)
    } })
  }

  const saveEditedArtifact = async (
    artifact: GeneratedArtifact, patch: Partial<GeneratedArtifact>, editorIsCurrent: () => boolean
  ) => {
    const controller = new AbortController()
    const deadline = performance.now() + WORKSPACE_ARTIFACT_SAVE_TIMEOUT_MS
    const timeout = setTimeout(() => controller.abort(), WORKSPACE_ARTIFACT_SAVE_TIMEOUT_MS)
    const stopWatching = watchChatAccountChanges(invalidated => {
      if (invalidated) controller.abort()
    })
    let scope: ServicePromptSnapshot | undefined
    const isCurrent = () => {
      if (!editorIsCurrent() || controller.signal.aborted || scope?.scopeInvalidatedSignal.aborted)
        return false
      const current = useWorkspaceStore.getState().generatedArtifacts.find(entry => entry.id === artifact.id)
      return Boolean(current &&
        (!scope || hasWorkspaceArtifactOrigin(current, scope.scopeKey, workspaceId!)) &&
        sameWorkspaceArtifactPayload(workspaceArtifactDraftPayload(current), workspaceArtifactDraftPayload(artifact)))
    }
    try {
      let saved = { ...artifact, ...patch }
      if (workspaceId && (artifact.workspaceArtifactId ||
          hasResearchWorkspaceMigrationTombstone(workspaceId) || hasCanonicalArtifactWorkspace(workspaceId))) {
        scope = await loadServicePromptSnapshot([], { signal: controller.signal })
        if (!isCurrent() || !hasWorkspaceArtifactOrigin(artifact, scope.scopeKey, workspaceId))
          throw new Error("Reopen this output in the current account before saving.")
        saved = await persistWorkspaceArtifact(saved, {
          workspaceId, scope, isCurrent, deadline,
          updateOnly: artifact.workspaceArtifactId ? "content" : undefined,
        })
      }
      if (!isCurrent()) throw new DOMException("The editor or workspace changed.", "AbortError")
      updateArtifactStatus(saved.id, saved.status, saved)
    } finally {
      clearTimeout(timeout)
      stopWatching()
      scope?.release()
    }
  }

  const saveArtifactReview = async (
    artifact: GeneratedArtifact,
    patch: Pick<GeneratedArtifact, "reviewStatus" | "reviewMetadata">,
    editorIsCurrent: () => boolean
  ): Promise<GeneratedArtifact> => {
    const controller = new AbortController()
    const deadline = performance.now() + WORKSPACE_ARTIFACT_SAVE_TIMEOUT_MS
    const timeout = setTimeout(() => controller.abort(), WORKSPACE_ARTIFACT_SAVE_TIMEOUT_MS)
    const stopWatching = watchChatAccountChanges(invalidated => { if (invalidated) controller.abort() })
    let scope: ServicePromptSnapshot | undefined
    const originalPayload = workspaceArtifactDraftPayload(artifact)
    const isCurrent = () => {
      const current = useWorkspaceStore.getState().generatedArtifacts.find(entry => entry.id === artifact.id)
      return Boolean(editorIsCurrent() && !controller.signal.aborted && !scope?.scopeInvalidatedSignal.aborted &&
        artifact.status !== "generating" && current && current.status !== "generating" &&
        sameWorkspaceArtifactPayload(workspaceArtifactDraftPayload(current), originalPayload))
    }
    try {
      if (!workspaceId || !isCurrent()) throw new Error("The output or workspace changed. Your review draft is retained.")
      scope = await loadServicePromptSnapshot([], { signal: controller.signal })
      const saved = await persistWorkspaceArtifactReview(artifact, patch, { workspaceId, scope, isCurrent, deadline })
      if (!isCurrent()) throw new DOMException("The editor or workspace changed.", "AbortError")
      updateArtifactStatus(saved.id, saved.status, saved)
      return saved
    } finally {
      clearTimeout(timeout)
      stopWatching()
      scope?.release()
    }
  }

  // ── View artifact handler ──

  const openArtifactViewer = (
    config: Parameters<typeof artifactModal.info>[0],
    viewer = createEditorGuard()
  ) => {
    try {
      const modal = artifactModal.info({ ...config, afterClose: viewer.afterClose })
      viewer.attach(modal)
    } catch (error) {
      viewer.afterClose()
      throw error
    }
  }

  const handleViewArtifact = (artifact: GeneratedArtifact) => {
    const responsiveModalProps = (desktopWidth: number) =>
      getResponsiveArtifactModalProps(isMobile, desktopWidth)

    const syncedMedia = artifact.versionMetadata?.studioFile !== undefined &&
      ["audio_overview", "video_overview", "infographic"].includes(artifact.type)
    if (syncedMedia || (artifact.type === "audio_overview" && artifact.audioFormat !== "browser" &&
        (!artifact.audioUrl || artifact.exportRefs?.some(ref => ref.sourceType === "storage_file")))) {
      const viewer = createEditorGuard()
      try {
        const modal = artifactModal.info({
          title: artifact.title,
          content: renderArtifactModalContent(
            <StoredMediaArtifactViewer artifact={artifact} workspaceId={workspaceId ?? ""} isCurrent={viewer.isCurrent} />,
            t("playground:studio.loadingOutputViewer", "Loading output viewer...")
          ),
          ...responsiveModalProps(artifact.type === "audio_overview" ? 560 : 960),
          afterClose: viewer.afterClose,
        })
        viewer.attach(modal)
      } catch (error) {
        viewer.afterClose()
        throw error
      }
      return
    }

    const handleReviewStateUpdate = (nextState: Parameters<NonNullable<React.ComponentProps<typeof TraceableArtifactDetail>["onReviewStateChange"]>>[0]) => {
      updateArtifactStatus(artifact.id, artifact.status, { reviewStatus: nextState })
    }
    const withProvenanceDisclosure = (primaryView: React.ReactNode) => (
      <div className="space-y-4">
        {primaryView}
        <details className="rounded-lg border border-border bg-surface2/30 p-3">
          <summary className="cursor-pointer text-xs font-semibold uppercase tracking-wide text-text-muted">
            {t(
              "playground:studio.claimsAndProvenance",
              "Claims verification, review state & provenance"
            )}
          </summary>
          <div className="mt-3">
            <TraceableArtifactDetail
              artifact={artifact}
              onReviewStateChange={handleReviewStateUpdate}
            />
          </div>
        </details>
      </div>
    )

    if (artifact.type === "audio_overview" && artifact.audioUrl) {
      openArtifactViewer({
        title: artifact.title,
        content: withProvenanceDisclosure(
          <div className="flex flex-col gap-4">
            <audio
              controls
              className="w-full"
              src={artifact.audioUrl}
            >
              Your browser does not support the audio element.
            </audio>
            {artifact.content && (
              <details className="mt-2">
                <summary className="cursor-pointer text-sm text-text-muted">
                  View Script
                </summary>
                <div className="mt-2 max-h-48 overflow-y-auto whitespace-pre-wrap rounded bg-surface2 p-2 text-sm">
                  {artifact.content}
                </div>
              </details>
            )}
          </div>
        ),
        ...responsiveModalProps(620)
      })
      return
    }

    if (
      artifact.type === "audio_overview" &&
      artifact.audioFormat === "browser" &&
      artifact.content
    ) {
      openArtifactViewer({
        title: artifact.title,
        content: withProvenanceDisclosure(
          <BrowserSpeechArtifactViewer
            content={artifact.content}
            playbackRate={audioSettings.speed}
          />
        ),
        ...responsiveModalProps(620)
      })
      return
    }

    if (artifact.type === "mindmap" && artifact.content) {
      openArtifactViewer({
        title: artifact.title,
        content: withProvenanceDisclosure(
          renderArtifactModalContent(
            <MindMapArtifactViewer content={artifact.content} />,
            t("playground:studio.loadingOutputViewer", "Loading output viewer...")
          )
        ),
        ...responsiveModalProps(960),
        footer: null,
        icon: null
      })
      return
    }

    if (artifact.type === "data_table" && artifact.content) {
      openArtifactViewer({
        title: artifact.title,
        content: withProvenanceDisclosure(
          renderArtifactModalContent(
            <DataTableArtifactViewer title={artifact.title} content={artifact.content} />,
            t("playground:studio.loadingOutputViewer", "Loading output viewer...")
          )
        ),
        ...responsiveModalProps(980),
        footer: null,
        icon: null
      })
      return
    }

    if (artifact.type === "video_overview") {
      openArtifactViewer({
        title: artifact.title,
        content: withProvenanceDisclosure(
          renderArtifactModalContent(
            <VideoOverviewArtifactViewer artifact={artifact} />,
            t("playground:studio.loadingOutputViewer", "Loading output viewer...")
          )
        ),
        ...responsiveModalProps(960),
        footer: null,
        icon: null
      })
      return
    }

    if (artifact.type === "infographic") {
      openArtifactViewer({
        title: artifact.title,
        content: withProvenanceDisclosure(
          renderArtifactModalContent(
            <InfographicArtifactViewer artifact={artifact} />,
            t("playground:studio.loadingOutputViewer", "Loading output viewer...")
          )
        ),
        ...responsiveModalProps(960),
        footer: null,
        icon: null
      })
      return
    }

    if (artifact.type === "flashcards") {
      const initialCards = getArtifactFlashcards(artifact)
      const editor = createEditorGuard()
      const modal = artifactModal.info({
        afterClose: editor.afterClose,
        title: artifact.title,
        content: withProvenanceDisclosure(
          renderArtifactModalContent(
            <FlashcardArtifactEditor
              cards={initialCards}
              onSave={async (cards) => {
                const nextContent = formatFlashcardsContent(cards)
                await saveEditedArtifact(artifact, {
                  content: nextContent,
                  data: {
                    ...(artifact.data || {}),
                    flashcards: cards
                  }
                }, editor.isCurrent)
                messageApi.success(
                  t(
                    "playground:studio.flashcardsSaved",
                    "Flashcards updated"
                  )
                )
                modal.destroy()
              }}
            />,
            t("playground:studio.loadingOutputViewer", "Loading output viewer...")
          )
        ),
        ...responsiveModalProps(820),
        footer: null,
        icon: null
      })
      editor.attach(modal)
      return
    }

    if (artifact.type === "quiz") {
      const initialQuestions = getArtifactQuizQuestions(artifact)
      const editor = createEditorGuard()
      const modal = artifactModal.info({
        afterClose: editor.afterClose,
        title: artifact.title,
        content: withProvenanceDisclosure(
          renderArtifactModalContent(
            <QuizArtifactEditor
              questions={initialQuestions}
              onSave={async (questions) => {
                const nextContent = formatQuizContent(
                  questions,
                  artifact.title
                )
                await saveEditedArtifact(artifact, {
                  content: nextContent,
                  data: {
                    ...(artifact.data || {}),
                    questions
                  }
                }, editor.isCurrent)
                messageApi.success(
                  t("playground:studio.quizSaved", "Quiz updated")
                )
                modal.destroy()
              }}
            />,
            t("playground:studio.loadingOutputViewer", "Loading output viewer...")
          )
        ),
        ...responsiveModalProps(860),
        footer: null,
        icon: null
      })
      editor.attach(modal)
      return
    }

    const proposalVerificationArtifact =
      findProposalDeepResearchVerificationArtifact(artifact, generatedArtifacts)
    if (artifact.content && proposalVerificationArtifact) {
      openArtifactViewer({
        title: artifact.title,
        content: withProvenanceDisclosure(
          renderArtifactModalContent(
            <ProposalDeepResearchVerificationViewer
              proposalArtifact={artifact}
              verificationArtifact={proposalVerificationArtifact}
            />,
            t(
              "playground:studio.loadingProposalVerificationViewer",
              "Loading proposal verification..."
            )
          )
        ),
        ...responsiveModalProps(980),
        footer: null
      })
      return
    }

    const sectionAnalysis = getSectionAnalysis(artifact)
    if (sectionAnalysis) {
      const editor = createEditorGuard()
      const modal = artifactModal.info({
        title: <span className="text-text">{artifact.title}</span>,
        afterClose: editor.afterClose,
        content: <CurrentSectionAnalysisArtifactViewer artifactId={artifact.id} workspaceId={workspaceId}
          isCurrent={editor.isCurrent} onSaveReview={(original, patch) => saveArtifactReview(original, patch, editor.isCurrent)} />,
        ...responsiveModalProps(960)
      })
      editor.attach(modal)
      return
    }

    if (artifact.content || hasTraceableArtifactMetadata(artifact)) {
      let deck: { name: string, format: string } | undefined
      if (artifact.type === "slides" && artifact.versionMetadata?.studioFile !== undefined) {
        try {
          const ref = getStoredWorkspaceFileRef(artifact)
          if ("name" in ref) deck = ref
        } catch {
          messageApi.error(t("common:downloadError", "Download failed"))
        }
      }
      const viewer = createEditorGuard()
      const previewSlides = deck?.format === "json"
      openArtifactViewer({
        title: artifact.title,
        content: (
          <div className="max-h-[70vh] space-y-4 overflow-y-auto">
            {previewSlides && renderArtifactModalContent(
              <StoredMediaArtifactViewer artifact={artifact} workspaceId={workspaceId ?? ""} isCurrent={viewer.isCurrent} />,
              t("playground:studio.loadingOutputViewer", "Loading output viewer...")
            )}
            {deck && (
              <Button onClick={() => handleDownloadArtifact(artifact)}>
                {t("common:download", "Download")} {deck.name}
              </Button>
            )}
            {hasTraceableArtifactMetadata(artifact) && (
              <TraceableArtifactDetail artifact={artifact} onReviewStateChange={handleReviewStateUpdate} />
            )}
            {!previewSlides && artifact.content && (
              <div className="whitespace-pre-wrap rounded border border-border bg-surface p-3 text-sm text-text">
                {artifact.content}
              </div>
            )}
          </div>
        ),
        ...responsiveModalProps(760)
      }, viewer)
    }
  }

  // ── Render ──

  return (
    <div
      role="region"
      aria-label={t("playground:studio.panelLabel", "Studio panel")}
      className="flex h-full min-h-0 flex-col overflow-hidden"
    >
      {contextHolder}
      {artifactModalContextHolder}
      {outputEditor?.mode === "history" && outputEditor.workspaceId === workspaceId && (
        <Suspense fallback={<p role="status">{t("playground:studio.loadingHistory", "Loading version history…")}</p>}>
          <StudioHistoryDialog
            {...outputEditor}
            isMobile={isMobile}
            onSaved={() => messageApi.success(t("playground:studio.outputRestored", "Version restored"))}
          />
        </Suspense>
      )}
      {outputEditor?.mode === "project" && outputEditor.workspaceId === workspaceId && (
        <Suspense fallback={<p role="status">{t("playground:studio.openingProject", "Opening presentation…")}</p>}>
          <StudioProjectEditor
            {...outputEditor}
            isMobile={isMobile}
            onSaved={() => {
              setOutputsExpanded(true)
              messageApi.success(t("playground:studio.presentationSaved", "Presentation saved"))
            }}
          />
        </Suspense>
      )}

      {/* Header */}
      <div className="flex shrink-0 items-center justify-between border-b border-border px-3 py-2.5">
        <div className="min-w-0">
          <h2 className="text-sm font-semibold text-text">
            {t("playground:studio.title", "Studio")}
          </h2>
        </div>
        <div className="flex items-center gap-1">
          <div
            role="tablist"
            aria-label={t("playground:studio.sectionTabs", "Studio sections")}
            className="mr-1 inline-flex rounded-md border border-border bg-surface2/60 p-0.5 text-xs"
          >
            <button
              type="button"
              role="tab"
              data-testid="studio-tab-outputs"
              aria-selected={studioSectionTab === "outputs"}
              onClick={() => setStudioSectionTab("outputs")}
              className={`rounded px-2 py-0.5 font-medium transition ${
                studioSectionTab === "outputs"
                  ? "bg-surface text-text shadow-sm"
                  : "text-text-muted hover:text-text"
              }`}
            >
              {t("playground:studio.outputsTab", "Outputs")}
              {generatedArtifacts.length > 0 ? ` (${generatedArtifacts.length})` : ""}
            </button>
            <button
              type="button"
              role="tab"
              data-testid="studio-tab-notes"
              aria-selected={studioSectionTab === "notes"}
              onClick={() => {
                setStudioSectionTab("notes")
              }}
              className={`rounded px-2 py-0.5 font-medium transition ${
                studioSectionTab === "notes"
                  ? "bg-surface text-text shadow-sm"
                  : "text-text-muted hover:text-text"
              }`}
            >
              {t("playground:studio.notesTab", "Notes")}
            </button>
          </div>
          <Tooltip
            title={t(
              "playground:studio.startWorkspaceTask",
              "Start workspace task"
            )}
          >
            <button
              type="button"
              onClick={handleStartWorkspaceTask}
              disabled={!onStartWorkspaceTask}
              className="flex h-9 w-9 items-center justify-center rounded text-text-muted transition hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-50"
              aria-label={t(
                "playground:studio.startWorkspaceTask",
                "Start workspace task"
              )}
            >
              <Briefcase className="h-4 w-4" />
            </button>
          </Tooltip>
          {onHide && (
            <Tooltip title={t("playground:workspace.hideStudio", "Hide studio")}>
              <button
                type="button"
                onClick={onHide}
                className="hidden h-9 w-9 items-center justify-center rounded text-text-muted transition hover:bg-surface2 hover:text-text lg:flex"
                aria-label={t("playground:workspace.hideStudio", "Hide studio")}
              >
                <PanelRightClose className="h-4 w-4" />
              </button>
            </Tooltip>
          )}
        </div>
      </div>

      {/* Outputs Tab Panel */}
      <div
        role="tabpanel"
        hidden={studioSectionTab !== "outputs"}
        className="custom-scrollbar flex min-h-0 flex-1 flex-col overflow-y-auto"
      >
      {/* Studio Options Section - Collapsible */}
      <div className="border-b border-border">
        <button
          type="button"
          onClick={() => setStudioOptionsExpanded(!studioOptionsExpanded)}
          aria-expanded={studioOptionsExpanded}
          aria-controls="studio-options-section"
          className="flex w-full items-center justify-between px-4 py-3 text-left transition hover:bg-surface2/50"
        >
          <h3 className="text-xs font-semibold uppercase text-text-muted">
            {t("playground:studio.studioOptions", "Studio Options")}
          </h3>
          {studioOptionsExpanded ? (
            <ChevronUp className="h-4 w-4 text-text-muted" />
          ) : (
            <ChevronDown className="h-4 w-4 text-text-muted" />
          )}
        </button>
        <div
          id="studio-options-section"
          hidden={!studioOptionsExpanded}
          className="px-4 pb-4"
        >
          <div
            data-testid="studio-options-accordion"
            className="space-y-4 rounded border border-border bg-surface2/30 p-3"
          >
            <section aria-label={t("playground:studio.modelRuntime", "Model Runtime")}>
              <h4 className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-text-muted">
                {t("playground:studio.modelRuntime", "Model Runtime")}
              </h4>
              <div className="space-y-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-text-muted">
                    {t("playground:studio.apiProvider", "API Provider")}
                  </label>
                  <Select
                    aria-label={t("playground:studio.apiProvider", "API Provider")}
                    size={studioControlSize}
                    className="w-full"
                    value={normalizedApiProvider}
                    onChange={(value) => {
                      if (value === "__auto__") {
                        updateModelSetting("apiProvider", undefined)
                        return
                      }
                      setApiProvider(String(value))
                    }}
                    options={[
                      {
                        value: "__auto__",
                        label: t(
                          "playground:studio.apiProviderAuto",
                          "Auto (from selected model)"
                        )
                      },
                      ...providerOptions
                    ]}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-text-muted">
                    {t("playground:studio.modelSelection", "Model")}
                  </label>
                  <Select
                    aria-label={t("playground:studio.modelSelection", "Model")}
                    size={studioControlSize}
                    className="w-full"
                    value={selectedModel ?? undefined}
                    onChange={(value) => setSelectedModel(String(value))}
                    options={modelOptions}
                    loading={loadingChatModels}
                    placeholder={t(
                      "playground:studio.modelSelectionPlaceholder",
                      "Select a model"
                    )}
                  />
                </div>
                <div className="grid gap-2 sm:grid-cols-2">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-text-muted">
                      {t(
                        "playground:studio.claimsVerifierProvider",
                        "Claims verifier provider"
                      )}
                    </label>
                    <Select
                      aria-label={t(
                        "playground:studio.claimsVerifierProvider",
                        "Claims verifier provider"
                      )}
                      size={studioControlSize}
                      className="w-full"
                      value={claimsVerificationProvider}
                      onChange={(value) => {
                        setClaimsVerificationProvider(String(value))
                        setClaimsVerificationModel(undefined)
                      }}
                      options={[
                        {
                          value: DEFAULT_CLAIMS_VERIFICATION_PROVIDER_VALUE,
                          label: t(
                            "playground:studio.claimsVerifierDefaultProvider",
                            "Default"
                          )
                        },
                        ...providerOptions
                      ]}
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs font-medium text-text-muted">
                      {t(
                        "playground:studio.claimsVerifierModel",
                        "Claims verifier model"
                      )}
                    </label>
                    <Select
                      aria-label={t(
                        "playground:studio.claimsVerifierModel",
                        "Claims verifier model"
                      )}
                      size={studioControlSize}
                      className="w-full"
                      value={claimsVerificationModelForRequest}
                      disabled={!claimsVerificationProviderForRequest}
                      onChange={(value) => setClaimsVerificationModel(String(value))}
                      options={claimsVerificationModelOptions}
                      loading={loadingChatModels}
                      placeholder={t(
                        "playground:studio.claimsVerifierModelPlaceholder",
                        "Provider default"
                      )}
                    />
                  </div>
                </div>
                <p className="rounded border border-border bg-surface px-2 py-1 text-[11px] text-text-muted">
                  {claimsVerificationNotice}
                </p>
                <div>
                  <div className="mb-1 flex items-center justify-between text-xs text-text-muted">
                    <label className="font-medium">
                      {t("playground:studio.temperature", "Temperature")}
                    </label>
                    <span className="font-medium text-text">
                      {resolvedTemperature.toFixed(2)}
                    </span>
                  </div>
                  <Slider
                    ariaLabelForHandle={t(
                      "playground:studio.temperature",
                      "Temperature"
                    )}
                    min={0}
                    max={2}
                    step={0.01}
                    value={resolvedTemperature}
                    onChange={handleStudioTemperatureChange}
                  />
                </div>
                <div>
                  <div className="mb-1 flex items-center justify-between text-xs text-text-muted">
                    <label className="font-medium">
                      {t("playground:studio.topP", "Top P")}
                    </label>
                    <span className="font-medium text-text">
                      {resolvedTopP.toFixed(2)}
                    </span>
                  </div>
                  <Slider
                    ariaLabelForHandle={t("playground:studio.topP", "Top P")}
                    min={0}
                    max={1}
                    step={0.01}
                    value={resolvedTopP}
                    onChange={handleStudioTopPChange}
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-text-muted">
                    {t("playground:studio.maxTokens", "Max Tokens")}
                  </label>
                  <Input
                    aria-label={t("playground:studio.maxTokens", "Max Tokens")}
                    size={studioControlSize}
                    type="number"
                    min={1}
                    max={32768}
                    value={resolvedNumPredict}
                    onChange={(event) => {
                      const raw = event.target.value.trim()
                      if (!raw) {
                        setNumPredict(undefined)
                        return
                      }
                      const parsed = Number(raw)
                      if (!Number.isFinite(parsed)) return
                      setNumPredict(Math.max(1, Math.min(32768, Math.round(parsed))))
                    }}
                  />
                </div>
              </div>
            </section>
          </div>
        </div>
      </div>

      {/* Studio Section - Collapsible */}
      <div className="border-b border-border">
        <button
          type="button"
          onClick={() => setStudioExpanded(!studioExpanded)}
          disabled={!hasSelectedSourceIntent}
          aria-describedby={!hasSelectedSourceIntent ? "studio-source-readiness" : undefined}
          aria-expanded={studioExpanded && hasSelectedSourceIntent}
          aria-controls="studio-output-types-section"
          className="flex w-full items-center justify-between px-4 py-3 text-left transition hover:bg-surface2/50"
        >
          <h3 className="text-xs font-semibold uppercase text-text-muted">
            {t("playground:studio.createOutput", "Create output")}
          </h3>
          {studioExpanded ? (
            <ChevronUp className="h-4 w-4 text-text-muted" />
          ) : (
            <ChevronDown className="h-4 w-4 text-text-muted" />
          )}
        </button>
        {!hasSelectedSourceIntent && (
          <div className="mt-2 text-xs text-text-muted" data-testid="studio-source-readiness">
            <p id="studio-source-readiness">
              {t("playground:studio.selectSourcesHint", getWorkspaceStudioNoSourcesHint(isMobile))}
            </p>
            {onRequestSources && (
              <button
                type="button"
                className="py-1 font-medium text-primary hover:underline"
                onClick={onRequestSources}
              >
                {t("playground:studio.openSourcesCta", isMobile ? "Open Sources tab" : "Open Sources pane")}
              </button>
            )}
          </div>
        )}
        <div
          id="studio-output-types-section"
          hidden={!studioExpanded || !hasSelectedSourceIntent}
          className="px-4 pb-4"
        >
        {isGeneratingOutput && (
          <div className="mb-3 space-y-2">
            {/* Multi-phase progress indicator */}
            <div className="flex items-center gap-2">
              <Loader2 className="h-3.5 w-3.5 animate-spin text-primary" />
              <p className="text-xs font-medium text-text">
                {generationPhase === "preparing"
                  ? t("playground:studio.phasePreparing", "Preparing...")
                  : generationPhase === "retrieving"
                    ? t("playground:studio.phaseRetrieving", "Retrieving relevant content...")
                    : generationPhase === "finalizing"
                      ? t("playground:studio.phaseFinalizing", "Finalizing...")
                      : t(
                          "playground:studio.phaseGenerating",
                          "Generating {{type}}...",
                          {
                            type:
                              OUTPUT_BUTTONS.find(
                                (button) => button.type === generatingOutputType
                              )?.label || generatingOutputType || "output"
                          }
                        )}
                {generationElapsedSeconds > 0 && (
                  <span className="ml-1 text-text-muted">
                    ({generationElapsedSeconds}s)
                  </span>
                )}
              </p>
            </div>
            {/* Phase progress bar */}
            <div className="flex gap-1">
              {(["preparing", "retrieving", "generating", "finalizing"] as const).map((phase) => {
                const phaseOrder = ["preparing", "retrieving", "generating", "finalizing"]
                const currentIdx = generationPhase ? phaseOrder.indexOf(generationPhase) : -1
                const thisIdx = phaseOrder.indexOf(phase)
                const isComplete = thisIdx < currentIdx
                const isActive = thisIdx === currentIdx
                return (
                  <div
                    key={phase}
                    className={`h-1 flex-1 rounded-full transition-colors ${
                      isComplete
                        ? "bg-primary"
                        : isActive
                          ? "bg-primary/60 animate-pulse"
                          : "bg-border"
                    }`}
                  />
                )
              })}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              {generatingSectionOutput ? (
                <LongDocumentWaitingGuidance />
              ) : <>
              <p className="text-[11px] text-text-muted">
                {t(
                  "playground:studio.generatingWithEta",
                  "~{{seconds}}s for {{count}} source{{suffix}}",
                  {
                    seconds: etaSeconds ?? 15,
                    count: Math.max(1, selectedMediaCount),
                    suffix: Math.max(1, selectedMediaCount) === 1 ? "" : "s"
                  }
                )}
              </p>
              <p className="text-[10px] text-text-muted/70 mt-0.5">
                {t(
                  "playground:studio.generatingUsualDuration",
                  "Usually takes 10\u201330 seconds"
                )}
              </p>
              </>}
            </div>
            <Button
              size="small"
              danger
              icon={<Square className="h-3.5 w-3.5 fill-current" />}
              onClick={handleCancelGeneration}
              disabled={generationPhase === "finalizing"}
            >
              {t("common:cancel", "Cancel")}
            </Button>
            </div>
          </div>
        )}
        {unsavedArtifact && (
          <div role="alert" className="rounded border border-warning/40 bg-warning/10 p-3 text-sm">
            <p>{t("playground:studio.outputSaveFailed",
              "Output is generated but could not be saved. Retry saving without generating again.")}</p>
            <Button size="small" loading={isSavingArtifact} onClick={() => void handleRetryArtifactSave()}>
              {t("playground:studio.retrySaving", "Retry saving output")}
            </Button>
          </div>
        )}
        {selectedSources.length > 0 && <details onToggle={event => setSectionScopeOpen(event.currentTarget.open)} className="mb-3 rounded border border-border p-3">
          <summary className="cursor-pointer text-sm font-medium">Review sections for summaries and comparisons</summary>
          <p className="my-2 text-xs text-text-muted">Choose chapters or opposing contributions from the existing source outline. Selected sections set the scope for Summary, Report, Brief and Compare. With no section selection, Summary covers all selected source text.</p>
          <p className="mb-2 text-xs">{selectedSections.length} sections selected. Check boundaries in the preview before generating.</p>
          <LongDocumentWaitingGuidance />
          <div className="space-y-2">{sectionScopeOpen && selectedSources.map(source => <SectionScopePicker key={source.id} source={source}
            selections={selectedSections} onChange={changeSectionSelection} disabled={isGeneratingOutput} />)}</div>
        </details>}
        {sectionProgress && isGeneratingOutput && <p role="status" className="mb-2 text-sm">{sectionProgress}</p>}
        {(() => {
          const primaryButtons = OUTPUT_BUTTONS.filter((b) => PRIMARY_OUTPUT_TYPES.has(b.type))
          const secondaryButtons = OUTPUT_BUTTONS.filter((b) => !PRIMARY_OUTPUT_TYPES.has(b.type))

          const artifactStatusForType = (type: ArtifactType): "completed" | "failed" | null => {
            const match = generatedArtifacts.find((a) => a.type === type)
            if (!match) return null
            if (match.status === "completed") return "completed"
            if (match.status === "failed") return "failed"
            return null
          }

          const renderOutputButton = (type: ArtifactType) => {
            const button = OUTPUT_BUTTONS.find((entry) => entry.type === type)
            if (!button) return null
            const { label, icon: Icon, description } = button
            const isGenerating =
              isGeneratingOutput && generatingOutputType === type
            const requiresMultipleSources =
              type === "compare_sources" && (selectedSections.length ? selectedSections.length < 2 : selectedMediaCount < 2)
            const capability = getOutputCapability(type)
            const capabilityBlocked = capability?.mode === "block"
            const capabilityMessage = capability
              ? getCapabilityCopy(capability, label)
              : null
            const isDisabled =
              !hasSelectedSources ||
              !hasSelectedModel ||
              isGeneratingOutput ||
              requiresMultipleSources ||
              capabilityBlocked
            const artifactStatus = artifactStatusForType(type)
            const disabledMessage =
              !hasSelectedSources
                ? generationPrerequisiteMessage ||
                  t(
                    "playground:studio.selectSourcesFirst",
                    "Select sources first"
                  )
                : !hasSelectedModel && modelPrerequisiteMessage
                ? modelPrerequisiteMessage
                : null

            return (
              <Tooltip
                key={type}
                title={
                  disabledMessage
                    ? disabledMessage
                    : requiresMultipleSources
                    ? t(
                        "playground:studio.compareRequiresMultipleSourcesHint",
                        "Compare Sources requires at least two ready selected sources."
                      )
                    : capabilityBlocked && capabilityMessage
                    ? capabilityMessage
                    : description
                }
              >
                <button
                  type="button"
                  disabled={isDisabled}
                  aria-label={label}
                  onFocus={() => setActiveOutputType(type)}
                  onMouseEnter={() => setActiveOutputType(type)}
                  onClick={() => {
                    setActiveOutputType(type)
                    if (capabilityBlocked) return
                    void handleCapabilityAwareGenerateOutput(type)
                  }}
                  className={`relative flex flex-col items-center justify-center rounded-lg border p-3 transition-colors ${
                    isDisabled
                      ? "cursor-not-allowed border-border bg-surface2/50 text-text-muted"
                      : "border-border bg-surface hover:border-primary/50 hover:bg-primary/5"
                  }`}
                >
                  {isGenerating ? (
                    <Loader2 className="h-5 w-5 animate-spin text-primary" />
                  ) : (
                    <Icon className="h-5 w-5" />
                  )}
                  <span className="mt-1.5 flex flex-col items-center text-center">
                    <span className="text-xs font-medium">{label}</span>
                    <span className="text-[10px] leading-tight text-text-muted font-normal line-clamp-2 mt-0.5">
                      {description}
                    </span>
                  </span>
                  {artifactStatus === "completed" && (
                    <CheckCircle className="absolute right-1.5 top-1.5 h-3.5 w-3.5 text-success" />
                  )}
                  {artifactStatus === "failed" && (
                    <XCircle className="absolute right-1.5 top-1.5 h-3.5 w-3.5 text-error" />
                  )}
                </button>
              </Tooltip>
            )
          }

          const renderOutputGroup = (
            group: (typeof OUTPUT_GROUPS)[number],
            visibleTypes: Set<ArtifactType>
          ) => {
            const groupTypes = group.types.filter((type) => visibleTypes.has(type))
            if (groupTypes.length === 0) return null

            return (
              <section key={group.id} className="space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wide text-text-muted">
                  {group.label}
                </p>
                <div className="grid grid-cols-2 gap-2">
                  {groupTypes.map((type) => renderOutputButton(type))}
                </div>
              </section>
            )
          }

          const primaryVisibleTypes = new Set(
            primaryButtons.map((button) => button.type)
          )
          const secondaryVisibleTypes = new Set(
            secondaryButtons.map((button) => button.type)
          )
          const noticeTypes = [
            ...primaryButtons,
            ...(moreOutputsExpanded ? secondaryButtons : [])
          ]
          const capabilityNotices = generationPrerequisiteMessage
            ? []
            : noticeTypes
                .map((button) => ({
                  key: getArtifactCapabilityId(button.type),
                  message: getOutputCapabilityCopy(button.type, button.label),
                  mode: getOutputCapability(button.type)?.mode
                }))
                .filter(
                  (
                    item
                  ): item is {
                    key: ResearchWorkspaceCapabilityId
                    message: string
                    mode: Extract<ResearchWorkspaceCapabilityMode, "warn" | "block">
                  } =>
                    Boolean(item.message) &&
                    (item.mode === "warn" || item.mode === "block")
                )
                .filter(
                  (item, index, items) =>
                    items.findIndex((candidate) => candidate.key === item.key) === index
                )
                .sort((a, b) =>
                  a.mode === b.mode ? 0 : a.mode === "block" ? -1 : 1
                )

          return (
            <div className="space-y-2">
              {(selectedSourceReadinessNotice || modelPrerequisiteMessage) && (
                <div
                  data-testid="studio-prerequisite-warning"
                  className="space-y-1 rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-xs text-warning"
                >
                  {selectedSourceReadinessNotice && (
                    <div>
                      <p className="font-semibold">
                        {selectedSourceReadinessNotice.title}
                      </p>
                      <p>{selectedSourceReadinessNotice.description}</p>
                    </div>
                  )}
                  {modelPrerequisiteMessage && (
                    <p>{modelPrerequisiteMessage}</p>
                  )}
                </div>
              )}
              {capabilityNotices.length > 0 && (
                <div
                  data-testid="studio-capability-warning"
                  className="space-y-1 rounded-md border border-warning/30 bg-warning/10 px-3 py-2 text-xs text-warning"
                >
                  {capabilityNotices.slice(0, 3).map((notice) => (
                    <p key={notice.key}>{notice.message}</p>
                  ))}
                </div>
              )}
              <WorkProductTemplateChooser
                selectedTemplateId={selectedWorkProductTemplateId}
                selectedSourceCount={selectedMediaCount}
                disabled={Boolean(generationPrerequisiteMessage) || isGeneratingOutput}
                disabledReason={
                  generationPrerequisiteMessage ||
                  (isGeneratingOutput ? "Generating..." : undefined)
                }
                onSelectTemplate={(templateId) => {
                  const template = getWorkProductTemplate(templateId)
                  setSelectedWorkProductTemplateId(templateId)
                  if (
                    template.availability !== "actionable" ||
                    selectedMediaCount < template.minSelectedSources ||
                    isGeneratingOutput ||
                    generationPrerequisiteMessage
                  ) {
                    return
                  }
                  setActiveOutputType(template.outputArtifactType)
                  void handleCapabilityAwareGenerateOutput(template.outputArtifactType, {
                    templateId
                  })
                }}
              />

              <div className="pt-2">
                <p className="text-xs font-semibold uppercase tracking-wide text-text-muted">
                  {t("playground:studio.otherOutputs", "Other outputs")}
                </p>
              </div>

              <div className="space-y-3">
                {OUTPUT_GROUPS.map((group) =>
                  renderOutputGroup(group, primaryVisibleTypes)
                )}
              </div>

              {secondaryButtons.length > 0 && (
                <>
                  <button
                    type="button"
                    onClick={() => setMoreOutputsExpanded((prev) => !prev)}
                    className="mt-2 flex w-full items-center justify-center gap-1 rounded-md border border-border px-3 py-1.5 text-xs text-text-muted hover:bg-surface2 transition-colors"
                    aria-expanded={moreOutputsExpanded}
                  >
                    {moreOutputsExpanded
                      ? t("playground:studio.lessOutputs", "Show fewer")
                      : t("playground:studio.moreOutputs", { count: secondaryButtons.length, defaultValue: "More outputs ({{count}})" })}
                    <ChevronDown
                      className={`h-3.5 w-3.5 transition-transform ${moreOutputsExpanded ? "rotate-180" : ""}`}
                    />
                  </button>

                  {moreOutputsExpanded && (
                    <div className="mt-2 space-y-3">
                      {OUTPUT_GROUPS.map((group) =>
                        renderOutputGroup(group, secondaryVisibleTypes)
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          )
        })()}

        {hasSelectedSources && (
          <div className="contents">
            <div className="mt-4 rounded border border-border bg-surface2/30 p-3">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wide text-text-muted">
                {t("playground:studio.slidesSettings", "Slides Settings")}
              </p>
              <p className="mt-1 text-xs text-text-muted">
                {t(
                  "playground:studio.slidesStyleHint",
                  "Choose the presentation strategy used when generating Slides output."
                )}
              </p>
            </div>
          </div>
          <div className="mt-3 space-y-2">
            <label
              className="block text-xs font-medium text-text-muted"
              htmlFor="workspace-slides-visual-style"
            >
              {t("playground:studio.slidesVisualStyle", "Slides visual style")}
            </label>
            <select
              id="workspace-slides-visual-style"
              aria-label="Slides visual style"
              value={slidesVisualStyleValue}
              onChange={(event) => setSlidesVisualStyleValue(event.target.value)}
              disabled={slidesVisualStylesLoading}
              className="w-full rounded-md border border-border bg-surface px-3 py-2 text-sm text-text outline-none transition focus:border-primary/50 disabled:cursor-not-allowed disabled:opacity-70"
            >
              <option value="">
                {t(
                  "playground:studio.noSlidesVisualStyle",
                  "No visual style preset"
                )}
              </option>
              {groupedSlidesVisualStyles.builtin.length > 0 && (
                <optgroup label={t("playground:studio.builtinStyles", "Built-in styles")}>
                  {groupedSlidesVisualStyles.builtin.map((style) => (
                    <option
                      key={`${style.scope}:${style.id}`}
                      value={encodeSlidesVisualStyleValue(style.id, style.scope)}
                    >
                      {style.name}
                    </option>
                  ))}
                </optgroup>
              )}
              {groupedSlidesVisualStyles.user.length > 0 && (
                <optgroup label={t("playground:studio.customStyles", "Custom styles")}>
                  {groupedSlidesVisualStyles.user.map((style) => (
                    <option
                      key={`${style.scope}:${style.id}`}
                      value={encodeSlidesVisualStyleValue(style.id, style.scope)}
                    >
                      {style.name}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
            <p className="text-xs text-text-muted">
              {selectedSlidesVisualStyle?.description ||
                t(
                  "playground:studio.slidesStyleFallback",
                  "Slides fall back to the default presentation generator when no preset is selected."
                )}
            </p>
          </div>
            </div>

            {/* TTS Settings Panel */}
            <div className="mt-4">
          {!contextualAudioSettingsVisible && !showTtsSettings && (
            <p className="mb-2 rounded border border-border bg-surface2/30 px-3 py-2 text-xs text-text-muted">
              {t(
                "playground:studio.audioSettingsHint",
                "Select Audio Summary to configure TTS voice and speed."
              )}
            </p>
          )}
          <div
            data-testid="studio-audio-settings-accordion"
            className="overflow-hidden rounded border border-border bg-surface2/30"
          >
            <button
              type="button"
              onClick={() => setShowTtsSettings(!showTtsSettings)}
              aria-expanded={showAudioSettingsPanel}
              aria-controls="studio-audio-settings-panel"
              className={`flex w-full items-center justify-between px-3 py-2 text-xs text-text-muted transition-colors ${
                showAudioSettingsPanel
                  ? "border-b border-border bg-surface2/60"
                  : "bg-surface2/50 hover:bg-surface2"
              }`}
            >
              <span className="flex items-center gap-2">
                <Settings2 className="h-3.5 w-3.5" />
                {t("playground:studio.audioSettings", "Audio Settings")}
              </span>
              {showAudioSettingsPanel ? (
                <ChevronUp className="h-3.5 w-3.5" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" />
              )}
            </button>

            {showAudioSettingsPanel && (
              <div
                id="studio-audio-settings-panel"
                className={`p-3 ${
                  isMobile ? "space-y-4" : "space-y-3"
                }`}
              >
              {/* Provider */}
              <div>
                <label className="mb-1 block text-xs font-medium text-text-muted">
                  {t("playground:studio.ttsProvider", "TTS Provider")}
                </label>
                <Select
                  aria-label={t("playground:studio.ttsProvider", "TTS Provider")}
                  size={studioControlSize}
                  className="w-full"
                  value={audioSettings.provider}
                  onChange={(value) => setAudioSettings({ provider: value as AudioTtsProvider })}
                  options={TTS_PROVIDERS}
                />
              </div>

              {audioSettings.provider === "tldw" && explicitBackendSupported && (
                <div className="space-y-2">
                  <div>
                    <label className="mb-1 block text-xs font-medium text-text-muted">
                      {t("playground:studio.ttsBackend", "TTS Backend")}
                    </label>
                    <Select
                      aria-label={t(
                        "playground:studio.ttsBackend",
                        "TTS Backend"
                      )}
                      size={studioControlSize}
                      className="w-full"
                      value={audioSettings.backend || ""}
                      onChange={handleBackendChange}
                      options={backendOptions}
                    />
                  </div>
                  <label className="flex items-center justify-between gap-3 text-xs text-text-muted">
                    <span>
                      {t(
                        "playground:studio.allowConfiguredFallback",
                        "Allow configured fallback"
                      )}
                    </span>
                    <Switch
                      size="small"
                      aria-label={t(
                        "playground:studio.allowConfiguredFallback",
                        "Allow configured fallback"
                      )}
                      checked={audioSettings.allowFallback !== false}
                      onChange={(checked) =>
                        setAudioSettings({ allowFallback: checked })
                      }
                    />
                  </label>
                </div>
              )}

              {/* Model (for tldw and openai) */}
              {audioSettings.provider !== "browser" && (
                <div>
                  <label className="mb-1 block text-xs font-medium text-text-muted">
                    {t("playground:studio.ttsModel", "Model")}
                  </label>
                  <Select
                    aria-label={t("playground:studio.ttsModel", "Model")}
                    size={studioControlSize}
                    className="w-full"
                    value={audioSettings.model}
                    onChange={(value) => setAudioSettings({ model: value })}
                    options={getTtsModelOptions()}
                  />
                </div>
              )}

              {/* Voice */}
              {audioSettings.provider !== "browser" && (
                <div>
                  <label className="mb-1 block text-xs font-medium text-text-muted">
                    {t("playground:studio.ttsVoice", "Voice")}
                  </label>
                  <Select
                    aria-label={t("playground:studio.ttsVoice", "Voice")}
                    size={studioControlSize}
                    className="w-full"
                    value={audioSettings.voice}
                    onChange={(value) => setAudioSettings({ voice: value })}
                    options={getVoiceOptions()}
                    loading={loadingVoices}
                    showSearch
                    optionFilterProp="label"
                  />
                  <div className="mt-2 flex justify-end">
                    <Button
                      size={studioControlSize}
                      onClick={() => void handlePreviewVoice()}
                      loading={previewingVoice}
                    >
                      {t("playground:studio.previewVoice", "Preview")}
                    </Button>
                  </div>
                </div>
              )}

              {/* Speed */}
              <div>
                <label className="mb-1 block text-xs font-medium text-text-muted">
                  {t("playground:studio.ttsSpeed", "Speed")}: {audioSettings.speed.toFixed(1)}x
                </label>
                <Slider
                  ariaLabelForHandle={t("playground:studio.ttsSpeed", "Speed")}
                  data-testid="studio-tts-speed-slider"
                  className={mobileSliderClassName}
                  min={0.5}
                  max={2.0}
                  step={0.1}
                  value={audioSettings.speed}
                  onChange={(value) => setAudioSettings({ speed: value })}
                  tooltip={{ formatter: (v) => `${v}x` }}
                />
              </div>

              {/* Format */}
              <div>
                <label className="mb-1 block text-xs font-medium text-text-muted">
                  {t("playground:studio.ttsFormat", "Output Format")}
                </label>
                <Select
                  aria-label={t("playground:studio.ttsFormat", "Output Format")}
                  size={studioControlSize}
                  className="w-full"
                  value={audioSettings.format}
                  onChange={(value) => setAudioSettings({ format: value as any })}
                  options={AUDIO_FORMATS}
                />
              </div>
              </div>
            )}
          </div>
          {/* ADR-145: Flashcard Deck moved out of Audio Settings into its own contextual card */}
          <div
            data-testid="studio-flashcard-deck-settings"
            className="rounded-lg border border-border bg-surface/50 p-3"
          >
            <div className="mb-1.5 flex items-center justify-between gap-2">
              <label className="block text-xs font-medium text-text">
                {t("playground:studio.flashcardDeck", "Flashcard Deck")}
              </label>
              <div className="flex items-center gap-2">
                <Link
                  to={
                    selectedFlashcardDeck !== "auto"
                      ? `/flashcards?tab=review&deck_id=${encodeURIComponent(String(selectedFlashcardDeck))}&include_workspace_items=1`
                      : "/flashcards?tab=review&include_workspace_items=1"
                  }
                  className="text-[11px] font-medium text-primary hover:underline"
                >
                  {t("playground:studio.studyInFlashcards", "Study in Flashcards ↗")}
                </Link>
                <Button
                  size={studioControlSize}
                  onClick={() => void loadFlashcardDecks()}
                  loading={loadingDecks}
                >
                  {t("common:refresh", "Refresh")}
                </Button>
              </div>
            </div>
            <Select
              aria-label={t("playground:studio.flashcardDeck", "Flashcard Deck")}
              size={studioControlSize}
              className="w-full"
              value={selectedFlashcardDeck}
              onChange={(value) =>
                setSelectedFlashcardDeck(
                  value === "auto" ? "auto" : Number(value)
                )
              }
              options={[
                {
                  value: "auto",
                  label: t(
                    "playground:studio.flashcardDeckAuto",
                    "Auto (create new deck)"
                  )
                },
                ...availableDecks.map((deck) => ({
                  value: deck.id,
                  label: deck.name
                }))
              ]}
            />
          </div>
            </div>
          </div>
        )}
        </div>
      </div>

      {/* Generated Outputs Section - Collapsible */}
      <div className="border-b border-border">
        <button
          type="button"
          onClick={() => setOutputsExpanded(!outputsExpanded)}
          aria-expanded={outputsExpanded}
          aria-controls="studio-generated-outputs-section"
          className="flex w-full items-center justify-between px-4 py-3 text-left transition hover:bg-surface2/50"
        >
          <h3 className="text-xs font-semibold uppercase text-text-muted">
            {t("playground:studio.savedOutputs", "Saved outputs")}
            {generatedArtifacts.length > 0 && (
              <span className="ml-2 rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">
                {generatedArtifacts.length}
              </span>
            )}
          </h3>
          {outputsExpanded ? (
            <ChevronUp className="h-4 w-4 text-text-muted" />
          ) : (
            <ChevronDown className="h-4 w-4 text-text-muted" />
          )}
        </button>
        {outputsExpanded && workspaceId && hasCanonicalArtifactWorkspace(workspaceId) && (
          <div className="px-4 pb-2">
            <Button block icon={<Plus className="h-4 w-4" />} onClick={() => openOutputEditor("project", null)}>
              {t("playground:studio.newPresentation", "New presentation")}
            </Button>
          </div>
        )}
        <div
          id="studio-generated-outputs-section"
          ref={outputListContainerRef}
          hidden={!outputsExpanded}
          onScroll={
            useVirtualizedOutputs
              ? (event) => setOutputListScrollTop(event.currentTarget.scrollTop)
              : undefined
          }
          className={
            useVirtualizedOutputs
              ? "max-h-[60vh] overflow-y-auto px-4 pb-4"
              : "px-4 pb-4"
          }
          data-virtualized={useVirtualizedOutputs ? "true" : "false"}
          data-testid={
            useVirtualizedOutputs
              ? "generated-outputs-virtualized"
              : "generated-outputs-standard"
          }
        >
          {generatedArtifacts.length > 0 && (
            <div className="mb-2 space-y-1.5">
              {generatedArtifacts.length >= 4 && (
                <Input
                  size="small"
                  allowClear
                  aria-label={t("playground:studio.filterOutputs", "Filter generated outputs")}
                  placeholder={t("playground:studio.filterOutputsPlaceholder", "Filter outputs...")}
                  value={outputFilterQuery}
                  onChange={(event) => setOutputFilterQuery(event.target.value)}
                />
              )}
              <div className="rounded border border-border bg-surface/60 px-2.5 py-1.5 text-[11px] text-text-muted">
                {cumulativeUsage.includedArtifacts === 0
                  ? t("playground:studio.workspaceUsageUnavailable", "Workspace usage unavailable")
                  : t("playground:studio.usageSummary", "Estimated workspace usage: {{tokens}} tokens • ${{cost}}", {
                      tokens: Math.round(cumulativeUsage.tokens).toLocaleString(),
                      cost: cumulativeUsage.costUsd.toFixed(3)
                    })}
                {cumulativeUsage.includedArtifacts > 0 && cumulativeUsage.unmeasuredArtifacts > 0 && (
                  <> • {t("playground:studio.usageExcludesUnmeasured", "Excludes outputs with unavailable usage")}</>
                )}
              </div>
            </div>
          )}
          {generatedArtifacts.length === 0 ? (
            <Empty
              image={Empty.PRESENTED_IMAGE_SIMPLE}
              description={
                <span className="text-xs text-text-muted">
                  {t("playground:studio.noSavedOutputs", "No saved outputs yet.")}
                </span>
              }
            />
          ) : (
            <div
              className="space-y-2"
              style={
                useVirtualizedOutputs
                  ? {
                      paddingTop: virtualOutputTopPadding,
                      paddingBottom: virtualOutputBottomPadding
                    }
                  : undefined
              }
            >
              {(outputFilterQuery.trim()
                ? generatedArtifacts.filter((a) =>
                    `${a.title} ${a.type}`.toLowerCase().includes(outputFilterQuery.trim().toLowerCase())
                  )
                : visibleArtifacts
              ).map((artifact) => {
                if (artifact.detailDeferred) return <SavedOutputCard key={artifact.id} artifact={artifact} onOpen={handleViewArtifact} />
                const Icon = ARTIFACT_TYPE_ICONS[artifact.type] || FileText
                const sectionJob = ["summary", "report", "compare_sources"].includes(artifact.type) &&
                  artifact.producerMetadata?.origin === "research_workspace_output_job"
                const usageTokens = artifact.totalTokens ?? (sectionJob ? undefined : artifact.estimatedTokens)
                const usageCost = artifact.totalCostUsd ?? (sectionJob ? undefined : artifact.estimatedCostUsd)
                const StatusConfig = STATUS_ICONS[artifact.status]
                const StatusIcon = StatusConfig.icon
                const claimChecked = isArtifactClaimChecked(artifact)
                const outboundTool = getArtifactOutboundToolLink(artifact)
                const deepResearchLaunchHref =
                  buildLiteratureDeepResearchLaunchPath(artifact, {
                    workspaceId
                  })
                const statusDeleteLabel = artifact.status === "failed"
                  ? t("playground:studio.deleteFailedOutput", "Delete failed output")
                  : t("playground:studio.deleteOutput", "Delete output")
                const failedRetryLabel = t(
                  "playground:studio.retryFailedOutput",
                  "Retry"
                )
                const sectionAnalysis = getSectionAnalysis(artifact)
                const canRetryChecks = artifact.status === "completed" && sectionJob && Boolean(artifact.workspaceArtifactId) &&
                  hasUnfinishedSectionChecks(sectionAnalysis)
                const canViewCompletedChapters = artifact.status === "generating" &&
                  Boolean(sectionAnalysis?.sections.some(section => section.status === "completed" &&
                    typeof section.content === "string" && section.content.trim()))
                const canViewRetainedSections = canViewCompletedChapters || (artifact.status === "failed" &&
                  Boolean(artifact.content && sectionAnalysis))
                const artifactErrorMessage = getSectionArtifactErrorMessage(artifact)
                const viewLabel = canViewCompletedChapters
                  ? t("playground:studio.viewCompletedChapters", "View completed chapters") : t("common:view", "View")
                const viewAction = (canViewCompletedChapters || artifact.content || artifact.audioUrl || hasTraceableArtifactMetadata(artifact)) && (
                  <Tooltip title={viewLabel}>
                    <button
                      type="button"
                      onClick={() => handleViewArtifact(artifact)}
                      onKeyDown={handleIconButtonKeyDown}
                      className="rounded p-1 text-text-muted hover:bg-surface2 hover:text-text"
                      aria-label={viewLabel}
                    >
                      <Eye className="h-4 w-4" />
                    </button>
                  </Tooltip>
                )

                return (
                  <div
                    key={artifact.id}
                    data-testid={`studio-artifact-card-${artifact.id}`}
                    className="group rounded-lg border border-border bg-surface2/50 p-3"
                  >
                    <div className="flex items-start gap-2">
                      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded bg-surface text-text-muted">
                        <Icon className="h-4 w-4" />
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <p className="truncate text-sm font-medium text-text">
                            {artifact.title}
                          </p>
                          {artifact.version && artifact.version > 1 && (
                            <span className="shrink-0 rounded bg-surface px-1 py-0.5 text-[10px] font-medium text-text-muted">
                              v{artifact.version}
                            </span>
                          )}
                          {artifact.status === "completed" && (
                            <span
                              data-testid={`studio-artifact-verification-badge-${artifact.id}`}
                              className={`inline-flex shrink-0 items-center gap-0.5 rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                                claimChecked
                                  ? "bg-success/10 text-success"
                                  : "bg-surface text-text-muted"
                              }`}
                            >
                              {claimChecked ? (
                                <>
                                  <ShieldCheck className="h-2.5 w-2.5" aria-hidden="true" />
                                  {t("playground:studio.claimCheckedBadge", "Claim-checked")}
                                </>
                              ) : (
                                t("playground:studio.sourceDraftBadge", "Source draft")
                              )}
                            </span>
                          )}
                          {artifact.status === "failed" || (artifact.status === "generating" && sectionJob && artifact.producerMetadata?.job_id && !isGeneratingOutput) ? (
                            <>
                              <Tooltip title={artifact.status === "generating" ? "Check saved generation progress" : failedRetryLabel}>
                                <button
                                  type="button"
                                  disabled={(!hasSelectedSources && !artifact.producerMetadata?.job_id) || isGeneratingOutput}
                                  onClick={(event) => {
                                    event.stopPropagation()
                                    if ((!hasSelectedSources && !artifact.producerMetadata?.job_id) || isGeneratingOutput) return
                                    void handleCapabilityAwareGenerateOutput(artifact.type, {
                                      mode: "replace",
                                      targetArtifactId: artifact.id,
                                      reconnectOnly: artifact.status === "generating",
                                      templateId: artifact.templateId
                                    })
                                  }}
                                  onKeyDown={handleIconButtonKeyDown}
                                  className="rounded p-0.5 hover:bg-primary/10 disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:bg-transparent"
                                  aria-label={artifact.status === "generating" ? "Check saved generation progress" : failedRetryLabel}
                                  data-testid={`studio-artifact-retry-${artifact.id}`}
                                >
                                  <RefreshCw className="h-3.5 w-3.5 shrink-0 text-text-muted hover:text-primary" />
                                </button>
                              </Tooltip>
                              <Tooltip title={statusDeleteLabel}>
                                <button
                                  type="button"
                                  onClick={(event) => {
                                    event.stopPropagation()
                                    handleDeleteArtifact(artifact)
                                  }}
                                  onKeyDown={handleIconButtonKeyDown}
                                  className="rounded p-0.5 hover:bg-error/10"
                                  aria-label={statusDeleteLabel}
                                >
                                  <StatusIcon
                                    className={`h-4 w-4 shrink-0 ${StatusConfig.className}`}
                                  />
                                </button>
                              </Tooltip>
                            </>
                          ) : (
                            <StatusIcon
                              className={`h-4 w-4 shrink-0 ${StatusConfig.className}`}
                            />
                          )}
                        </div>
                        {sectionJob || getSectionAnalysis(artifact) ? <ArtifactRunIdentity artifact={artifact} /> : <p className="text-xs text-text-muted">
                          {artifact.createdAt.toLocaleString()}
                        </p>}
                        {(usageTokens !== undefined || usageCost !== undefined || sectionJob) && (
                          <p className="text-[11px] text-text-muted">
                            {usageTokens === undefined
                              ? t("playground:studio.tokenUsageUnavailable", "Token usage unavailable")
                              : `${artifact.totalTokens === undefined
                                ? t("playground:studio.estimatedTokens", "Estimated tokens")
                                : t("playground:studio.actualTokens", "Tokens")}: ${Math.round(usageTokens).toLocaleString()}`}
                            {" • "}
                            {usageCost === undefined
                              ? t("playground:studio.costUnavailable", "Cost unavailable")
                              : `${artifact.totalCostUsd === undefined
                                ? t("playground:studio.estimatedCost", "Estimated cost")
                                : t("playground:studio.actualCost", "Cost")}: $${usageCost.toFixed(3)}`}
                          </p>
                        )}
                        {artifactErrorMessage && (
                          <p className="mt-1 text-xs text-error">
                            {artifactErrorMessage}
                          </p>
                        )}
                        {hasTraceableArtifactMetadata(artifact) && (
                          <TraceableArtifactSummary
                            artifact={artifact}
                            className="mt-2"
                          />
                        )}
                      </div>
                    </div>
                    {canViewRetainedSections && <div className="mt-2">{viewAction}</div>}
                    {artifact.status === "completed" && (
                      <div className="mt-2 space-y-1.5">
                        <div
                          data-testid={`studio-artifact-primary-actions-${artifact.id}`}
                          role="group"
                          aria-label={t(
                            "playground:studio.primaryActions",
                            "Primary output actions"
                          )}
                          className="flex flex-wrap items-center gap-1 rounded border border-border/70 bg-surface/70 px-1.5 py-1"
                        >
                          {viewAction}
                          {canRetryChecks && <button type="button"
                            disabled={isGeneratingOutput}
                            onClick={() => void handleCapabilityAwareGenerateOutput(artifact.type, { mode: "replace", targetArtifactId: artifact.id, retryCitationChecks: true })}
                            className="rounded px-2 py-1 text-xs text-primary hover:bg-surface2 disabled:opacity-50"
                            aria-label={t("playground:claims.retry", "Retry citation checks")}>
                            {t("playground:claims.retry", "Retry citation checks")}
                          </button>}
                          {workspaceId && artifact.type === "slides" && canEditStudioProject(artifact) && (
                            <button
                              type="button"
                              onClick={() => openOutputEditor("project", artifact)}
                              onKeyDown={handleIconButtonKeyDown}
                              className="flex items-center gap-1 rounded p-1 text-xs font-medium text-primary hover:bg-surface2"
                            >
                              <Pencil className="h-4 w-4" />
                              {t("playground:studio.editPresentation", "Edit presentation")}
                            </button>
                          )}
                          {workspaceId && canViewStudioHistory(artifact) && (
                            <button
                              type="button"
                              onClick={() => openOutputEditor("history", artifact)}
                              onKeyDown={handleIconButtonKeyDown}
                              className="flex items-center gap-1 rounded p-1 text-xs font-medium text-primary hover:bg-surface2"
                            >
                              <History className="h-4 w-4" />
                              {t("playground:studio.outputHistory", "Version history")}
                            </button>
                          )}
                          {(artifact.type === "flashcards" || artifact.type === "quiz") && (
                            <Tooltip title={t("common:edit", "Edit")}>
                              <button
                                type="button"
                                onClick={() => handleViewArtifact(artifact)}
                                onKeyDown={handleIconButtonKeyDown}
                                className="rounded p-1 text-text-muted hover:bg-surface2 hover:text-text"
                                aria-label={t("common:edit", "Edit")}
                                data-testid={`studio-artifact-edit-${artifact.id}`}
                              >
                                <Pencil className="h-4 w-4" />
                              </button>
                            </Tooltip>
                          )}
                          <Tooltip title={t("common:download", "Download")}>
                            <button
                              type="button"
                              onClick={() =>
                                artifact.type === "slides" && artifact.presentationId
                                  ? handleSlidesDownload(artifact)
                                  : handleDownloadArtifact(artifact)
                              }
                              onKeyDown={handleIconButtonKeyDown}
                              className="rounded p-1 text-text-muted hover:bg-surface2 hover:text-text"
                              aria-label={t("common:download", "Download")}
                            >
                              <Download className="h-4 w-4" />
                            </button>
                          </Tooltip>
                        </div>
                        <div
                          data-testid={`studio-artifact-secondary-actions-${artifact.id}`}
                          role="group"
                          aria-label={t(
                            "playground:studio.secondaryActions",
                            "Secondary output actions"
                          )}
                          className="flex flex-wrap items-center gap-1 rounded border border-border/60 bg-surface2/50 px-1.5 py-1"
                        >
                          <Dropdown
                            trigger={["click"]}
                            menu={{
                              items: [
                                ...(["video_overview", "infographic"].includes(artifact.type) ? [] : [{
                                  key: "replace",
                                  label: t(
                                    "playground:studio.regenerateReplace",
                                    "Replace existing"
                                  )
                                }]),
                                {
                                  key: "new_version",
                                  label: t(
                                    "playground:studio.regenerateNewVersion",
                                    "Create new version"
                                  )
                                }
                              ],
                              onClick: ({ key }) => {
                                const mode =
                                  key === "replace" ? "replace" : "new_version"
                                void handleCapabilityAwareGenerateOutput(artifact.type, {
                                  mode,
                                  regenerateCompleted: mode === "replace" && artifact.status === "completed",
                                  targetArtifactId: artifact.id,
                                  templateId: artifact.templateId
                                })
                              }
                            }}
                          >
                            <Tooltip
                              title={t(
                                "playground:studio.regenerateOptions",
                                "Regenerate options"
                              )}
                            >
                              <button
                                type="button"
                                onKeyDown={handleIconButtonKeyDown}
                                className="rounded p-1 text-text-muted hover:bg-surface hover:text-text"
                                aria-label={t(
                                  "playground:studio.regenerateOptions",
                                  "Regenerate options"
                                )}
                              >
                                <RefreshCw className="h-4 w-4" />
                              </button>
                            </Tooltip>
                          </Dropdown>
                          <Tooltip
                            title={t(
                              "playground:studio.discussAction",
                              "Discuss in chat"
                            )}
                          >
                            <button
                              type="button"
                              onClick={() => handleDiscussArtifact(artifact)}
                              onKeyDown={handleIconButtonKeyDown}
                              className="rounded p-1 text-text-muted hover:bg-surface hover:text-text"
                              aria-label={t(
                                "playground:studio.discussAction",
                                "Discuss in chat"
                              )}
                            >
                              <MessageCircle className="h-4 w-4" />
                            </button>
                          </Tooltip>
                          {outboundTool && (
                            <Tooltip title={outboundTool.label}>
                              <Link
                                to={outboundTool.to}
                                data-testid={`studio-artifact-open-tool-${artifact.id}`}
                                className="rounded p-1 text-text-muted hover:bg-surface hover:text-primary"
                                aria-label={`${outboundTool.label}: ${artifact.title}`}
                              >
                                <ExternalLink className="h-4 w-4" aria-hidden="true" />
                              </Link>
                            </Tooltip>
                          )}
                          {deepResearchLaunchHref && (
                            <Tooltip
                              title={t(
                                "playground:studio.launchDeepResearch",
                              "Launch Deep Research"
                              )}
                            >
                              <Link
                                to={deepResearchLaunchHref}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="rounded p-1 text-text-muted hover:bg-surface hover:text-text"
                                aria-label={t(
                                  "playground:studio.launchDeepResearch",
                                  "Launch Deep Research"
                                )}
                                data-testid={`studio-artifact-deep-research-${artifact.id}`}
                              >
                                <Microscope className="h-4 w-4" />
                              </Link>
                            </Tooltip>
                          )}
                          {artifact.content && (
                            <Dropdown
                              trigger={["click"]}
                              menu={{
                                items: [
                                  {
                                    key: "append",
                                    label: t(
                                      "playground:studio.saveToNotesAppend",
                                      "Append to notes"
                                    )
                                  },
                                  {
                                    key: "replace",
                                    label: t(
                                      "playground:studio.saveToNotesReplace",
                                      "Replace note draft"
                                    )
                                  }
                                ],
                                onClick: ({ key }) => {
                                  handleSaveArtifactToNotes(
                                    artifact,
                                    key === "replace" ? "replace" : "append"
                                  )
                                }
                              }}
                            >
                              <Tooltip
                                title={t(
                                  "playground:studio.saveToNotesAction",
                                  "Save to notes"
                                )}
                              >
                                <button
                                  type="button"
                                  onKeyDown={handleIconButtonKeyDown}
                                  className="rounded p-1 text-text-muted hover:bg-surface hover:text-text"
                                  aria-label={t(
                                    "playground:studio.saveToNotesAction",
                                    "Save to notes"
                                  )}
                                >
                                  <StickyNote className="h-4 w-4" />
                                </button>
                              </Tooltip>
                            </Dropdown>
                          )}
                          <Tooltip title={t("common:delete", "Delete")}>
                            <button
                              type="button"
                              onClick={() => handleDeleteArtifact(artifact)}
                              onKeyDown={handleIconButtonKeyDown}
                              className="rounded p-1 text-text-muted hover:bg-error/10 hover:text-error"
                              aria-label={t("common:delete", "Delete")}
                            >
                              <Trash2 className="h-4 w-4" />
                            </button>
                          </Tooltip>
                        </div>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}
          </div>
      </div>
      </div>

      {/* Notes Tab Panel — dedicated full-height scroll area (ADR-145) */}
      <div
        role="tabpanel"
        hidden={studioSectionTab !== "notes"}
        className="flex min-h-0 flex-1 flex-col overflow-hidden"
      >
        {studioSectionTab === "notes" ? renderQuickNotesSection(serverWorkspaceId, noteWriteWorkspaceId) : null}
      </div>
    </div>
  )
}

export default StudioPane
