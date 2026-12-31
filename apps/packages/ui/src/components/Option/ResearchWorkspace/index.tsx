import { researchQuickNotesPath, researchQuickNoteTagBase, type ResearchQuickNoteLinkFields } from "@/services/research-quick-notes"
import { requestScopeFields, servicePromptAuthorityKey } from "@/services/tldw/domains/service-prompts"
import { knowledgeNoteHead, retainKnowledgeNoteProvenance } from "@/utils/knowledge-note-provenance"
import type { SourceLayoutWitness } from "./source-layout";
import { bindWorkspaceArtifactOrigin, hasWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec";
import { loadServicePromptSnapshot, type ServicePromptSnapshot } from "@/services/service-prompts";
import { persistWorkspaceArtifact, hasCanonicalArtifactWorkspace } from "@/services/workspace-artifact-persistence";
import { hasResearchWorkspaceMigrationTombstone } from "@/store/workspace";
import { watchChatAccountChanges } from "@/services/chat-account-boundary";
import { useStartTutorial } from "@/hooks/useStartTutorial"
import { useResearchWebCapture } from "@/utils/use-research-web-capture"
import { WebArticleCaptureModal } from "./SourcesPane/WebArticleCaptureModal"
import React, { Suspense, useEffect } from "react"
import { useTranslation } from "react-i18next"
import { Drawer, Modal, Input, Empty, Skeleton, Button, message } from "antd"
import type { InputRef } from "antd"
import {
  AlertTriangle,
  FileText,
  MessageSquare,
  PanelLeftOpen,
  PanelRightOpen,
  Sparkles,
  Search,
  Command
} from "lucide-react"
import {
  createWorkspaceStorage,
  flushWorkspacePersistence,
  hasRetainedWorkspaceContent,
  useWorkspaceStore
} from "@/store/workspace"
import {
  WORKSPACE_CONFLICT_NOTICE_THROTTLE_MS,
  WORKSPACE_STORAGE_CHANNEL_NAME,
  WORKSPACE_STORAGE_KEY,
  WORKSPACE_STORAGE_QUOTA_EVENT,
  WORKSPACE_STORAGE_SPLIT_KEY_PREFIX,
  collectResearchWorkspaceLegacyLocalStorageKeys,
  isWorkspaceBroadcastSyncEnabled,
  isWorkspaceBroadcastUpdateMessage,
  markFreshWorkspaceInitializationForRuntime,
  shouldSurfaceWorkspaceConflictNotice,
  wasWorkspaceFreshlyInitializedInRuntime,
  type WorkspaceStorageQuotaEventDetail
} from "@/store/workspace-events"
import {
  getResearchWorkspaceMigrationEligibility,
  runResearchWorkspaceMigration,
  type ResearchWorkspaceIndexedDbStoreRef,
  type ResearchWorkspaceMigrationRunResult,
  type ResearchWorkspaceMigrationRunInput,
} from "@/store/workspace-migration";
import {
  RESEARCH_WORKSPACE_INDEXEDDB_ARTIFACT_STORE,
  RESEARCH_WORKSPACE_INDEXEDDB_CHAT_STORE,
  RESEARCH_WORKSPACE_INDEXEDDB_NAME
} from "@/store/research-workspace-legacy-storage-inventory"
import { useMobile } from "@/hooks/useMediaQuery"
import { tldwClient, type ScopedRequestOptions } from "@/services/tldw/TldwApiClient"
import { resolveBrowserRequestTransport, normalizeHttpBase } from "@/services/tldw/recipe-request-snapshot"
import { isCookieSessionBrowserTransport } from "@/services/tldw/browser-networking"
import { isRequestConfigScopeChangedError } from "@/services/tldw/request-scope-change"
import { bgRequest } from "@/services/background-proxy"
import type { AllowedPath } from "@/services/tldw/openapi-guard"
import type {
  WorkspaceCapabilitiesResponse,
  WorkspaceSourceStatusApiResponse,
  WorkspaceSourceStatusListResponse
} from "@/services/tldw/domains/workspace-api"
import type { GeneratedArtifact, VectorIndexCommand, WorkspaceSource } from "@/types/workspace"
import { isWorkspaceSourceActive, isWorkspaceSourceIndexDelayed } from "@/store/workspace-source-status"
import {
  matchWorkspaceSourceStatuses,
  normalizeWorkspaceSourceStatus,
  selectedWorkspaceVectorSummary
} from "@/services/workspace-context/normalizers"
import { useResearchWorkspacePrefill } from "@/utils/use-research-workspace-prefill"
import { FEATURE_FLAGS, useFeatureFlag } from "@/hooks/useFeatureFlags"
import { trackResearchWorkspaceTelemetry } from "@/utils/research-workspace-telemetry"
import { WorkspaceHeader } from "./WorkspaceHeader"
import { WorkspaceBanner } from "./WorkspaceBanner"
import { WorkspaceStatusBar } from "./WorkspaceStatusBar"
import { ChatPane, type WorkspaceDiscussArtifactDetail } from "./ChatPane"
import { WorkspaceShortcutsModal } from "./WorkspaceShortcutsModal"
import {
  TransferSourcesModal,
  type TransferSourcesModalLaunchRequest
} from "./TransferSourcesModal"
import { useSourceListViewState } from "./use-source-list-view-state"
import { startWorkspaceStatusPoll } from "./workspace-status-poll-scheduler"
import { useSourceSavedViews } from "./SourcesPane/use-source-saved-views"
import {
  SourceViewOverlayHost,
  type SourceViewOverlayRequest
} from "./SourcesPane/SourceViewControls"
import {
  filterSources as applyAdvancedSourceFilters,
  sortSources as applySourceSort
} from "./SourcesPane/source-list-view"
import {
  PaneResizer,
  DEFAULT_LEFT_WIDTH,
  DEFAULT_RIGHT_WIDTH
} from "./PaneResizer"
import {
  WORKSPACE_UNDO_WINDOW_MS,
  scheduleWorkspaceUndoAction,
  undoWorkspaceAction,
  undoLatestWorkspaceAction
} from "./undo-manager"
import { renderWorkspaceMessageActionContent } from "./workspace-message-content"
import {
  buildWorkspaceGlobalSearchResults,
  type WorkspaceGlobalSearchNoteDocument,
  type WorkspaceGlobalSearchResult
} from "./workspace-global-search"
import {
  getResearchWorkspaceDeepResearchReturnContext,
  getResearchWorkspaceSearchFromLocation,
  getResearchWorkspaceTabFromSearch,
  isResearchWorkspaceDeepResearchReturnForWorkspace,
  parseResearchWorkspaceTab,
  RESEARCH_WORKSPACE_DEFAULT_TAB,
  readResearchWorkspaceLastMobileTab,
  writeResearchWorkspaceLastMobileTab,
  type ResearchWorkspaceDeepResearchReturnContext,
  type ResearchWorkspaceTab
} from "./research-workspace-route-state"
import {
  buildUnknownResearchWorkspaceCapabilities,
  isResearchWorkspaceCapabilitiesStale,
  normalizeResearchWorkspaceCapabilities,
  type ResearchWorkspaceCapabilitiesResponse
} from "./research-workspace-capabilities"
import {
  collectDescendantSourceIds,
  createWorkspaceOrganizationIndex
} from "@/store/workspace-organization"
import {
  buildResearchWorkspaceServerSourceSignature,
  matchesHydratedWorkspaceBaseline,
  acknowledgeWorkspaceRename,
  isWorkspaceRename,
  type RenameWitness,
  reconcileResearchWorkspaceServerState
} from "./workspace-server-reconcile"
import {
  DeepResearchBundleImportError,
  buildDeepResearchBundleArtifactPayload,
  extractDeepResearchDiscoveredSources
} from "./deep-research-bundle-import"
import {
  clearPendingWebClipAgentTaskRequest,
  readPendingWebClipAgentTaskRequest,
  type PendingWebClipAgentTaskRequest
} from "@/services/web-clipper/agent-task-handoff"
import type { WorkspaceAgentTaskPrefill } from "./WorkspaceAgentTaskHandoffModal"
import { isEditableTarget } from "@/utils/editable-target"
import { restoreMigratedResearchWorkspace } from "./workspace-server-restore"

const SourcesPane = React.lazy(() =>
  import("./SourcesPane").then((module) => ({ default: module.SourcesPane }))
)

const StudioPane = React.lazy(() =>
  import("./StudioPane").then((module) => ({ default: module.StudioPane }))
)

const WORKSPACE_SWITCH_TRANSITION_MS = 420
const WORKSPACE_SOURCE_STATUS_POLL_INTERVAL_MS = 5000
const WORKSPACE_NOTE_SEARCH_LIMIT = 75
const WORKSPACE_STORAGE_PAYLOAD_BUDGET_DEFAULT_MB = 5
const WORKSPACE_STORAGE_PAYLOAD_BUDGET_VITE_ENV =
  "VITE_WORKSPACE_STORAGE_PAYLOAD_BUDGET_MB"
const WORKSPACE_STORAGE_PAYLOAD_BUDGET_NEXT_ENV =
  "NEXT_PUBLIC_WORKSPACE_STORAGE_PAYLOAD_BUDGET_MB"
const WORKSPACE_STORAGE_USAGE_REFRESH_DELAY_MS = 120
const WEB_CLIP_AGENT_TASK_ROUTE_FLAG = "agent_task_handoff"
const ACCOUNT_STORAGE_USAGE_REFRESH_DELAY_MS = 1400
const WORKSPACE_ONBOARDING_DISMISSED_STORAGE_KEY =
  "tldw:research-workspace:onboarding-dismissed:v1"
const WORKSPACE_REFRESH_LOOP_TRACE_SESSION_KEY =
  "tldw:research-workspace:refresh-loop-trace:v1"
const WORKSPACE_REFRESH_LOOP_PENDING_SIGNAL_SESSION_KEY =
  "tldw:research-workspace:refresh-loop-pending:v1"
const WORKSPACE_REFRESH_LOOP_WINDOW_MS = 45_000
const WORKSPACE_REFRESH_LOOP_THRESHOLD = 3
const WORKSPACE_CONFLICT_TRACKED_FIELDS = [
  "workspaceName",
  "workspaceBanner",
  "sources",
  "selectedSourceIds",
  "generatedArtifacts",
  "currentNote",
  "workspaceChatSessions",
  "audioSettings"
] as const
const WORKSPACE_CONFLICT_FIELD_LABELS: Record<string, string> = {
  workspaceName: "workspace name",
  workspaceBanner: "workspace banner",
  sources: "sources",
  selectedSourceIds: "source selection",
  generatedArtifacts: "generated outputs",
  currentNote: "quick note",
  workspaceChatSessions: "chat history",
  audioSettings: "audio settings"
}
const WORKSPACE_CHAT_OFFLOAD_POINTER_KIND = "workspace_chat_session_v1"
const WORKSPACE_ARTIFACT_OFFLOAD_POINTER_KIND = "workspace_artifact_payload_v1"

type DeepResearchBundleImportState = {
  contextKey: string
  status: "importing" | "imported" | "failed"
  message?: string
}

const buildDeepResearchBundleImportContextKey = (
  context: ResearchWorkspaceDeepResearchReturnContext
): string =>
  [
    context.sourceWorkspaceId,
    context.sourceArtifactId ?? "",
    context.researchRunId
  ].join(":")

const buildWebClipAgentTaskPrefill = (
  request: PendingWebClipAgentTaskRequest
): WorkspaceAgentTaskPrefill => ({
  title: `Review captured page: ${request.pageTitle || request.pageUrl}`,
  description: [
    `Captured page: ${request.pageTitle || request.pageUrl}`,
    `URL: ${request.pageUrl}`,
    `Clip ID: ${request.clipId}`,
    `Note ID: ${request.noteId}`,
    `Workspace note ID: ${request.workspaceNoteId}`,
    request.hasScreenshot ? "Screenshot attached to captured note: yes" : "",
    ...(request.extractPreview
      ? ["", "Captured excerpt:", request.extractPreview]
      : [])
  ]
    .filter((line) => line !== "")
    .join("\n")
})

const jsonValueContainsOffloadPointer = (
  value: unknown,
  offloadType: string
): boolean => {
  if (Array.isArray(value)) {
    return value.some((item) => jsonValueContainsOffloadPointer(item, offloadType))
  }
  if (typeof value !== "object" || value === null) return false

  const record = value as Record<string, unknown>
  if (record.offloadType === offloadType) return true
  return Object.values(record).some((item) =>
    jsonValueContainsOffloadPointer(item, offloadType)
  )
}

const collectResearchWorkspaceLegacyIndexedDbStores = (
  localStorageKeys: string[]
): ResearchWorkspaceIndexedDbStoreRef[] => {
  if (typeof window === "undefined") return []
  let hasChatStorePointer = false
  let hasArtifactStorePointer = false

  for (const key of localStorageKeys) {
    let parsedPayload: unknown
    try {
      const payload = window.localStorage.getItem(key)
      if (!payload) continue
      parsedPayload = JSON.parse(payload)
    } catch {
      continue
    }

    hasChatStorePointer =
      hasChatStorePointer ||
      jsonValueContainsOffloadPointer(
        parsedPayload,
        WORKSPACE_CHAT_OFFLOAD_POINTER_KIND
      )
    hasArtifactStorePointer =
      hasArtifactStorePointer ||
      jsonValueContainsOffloadPointer(
        parsedPayload,
        WORKSPACE_ARTIFACT_OFFLOAD_POINTER_KIND
      )
  }

  const stores: ResearchWorkspaceIndexedDbStoreRef[] = []
  if (hasChatStorePointer) {
    stores.push({
      databaseName: RESEARCH_WORKSPACE_INDEXEDDB_NAME,
      storeName: RESEARCH_WORKSPACE_INDEXEDDB_CHAT_STORE
    })
  }
  if (hasArtifactStorePointer) {
    stores.push({
      databaseName: RESEARCH_WORKSPACE_INDEXEDDB_NAME,
      storeName: RESEARCH_WORKSPACE_INDEXEDDB_ARTIFACT_STORE
    })
  }
  return stores
}

const normalizeVectorProcessingStatus = (
  value: unknown
): "completed" | "pending" | "failed" | null => {
  if (typeof value === "number" && Number.isFinite(value)) {
    if (value >= 1) return "completed"
    if (value < 0) return "failed"
    return "pending"
  }
  if (typeof value !== "string") {
    return null
  }
  const lowered = value.trim().toLowerCase()
  if (!lowered) return null
  if (["1", "true", "complete", "completed", "done", "success"].includes(lowered)) {
    return "completed"
  }
  if (["-1", "false", "failed", "error"].includes(lowered)) {
    return "failed"
  }
  if (["0", "pending", "queued", "in_progress", "in-progress"].includes(lowered)) {
    return "pending"
  }
  return null
}

type WorkspaceTabKey = ResearchWorkspaceTab

type WorkspaceNoteKeywordLike =
  | string
  | {
      keyword?: string
      keyword_text?: string
      text?: string
      name?: string
    }

type WorkspaceNoteSearchItem = ResearchQuickNoteLinkFields & {
  id?: string | number
  title?: string
  content?: string
  version?: number
  keywords?: WorkspaceNoteKeywordLike[]
  keywords_json?: string
  metadata?: {
    keywords?: WorkspaceNoteKeywordLike[]
  }
}

type WorkspaceNotesSearchResponse =
  | WorkspaceNoteSearchItem[]
  | {
      notes?: WorkspaceNoteSearchItem[]
      results?: WorkspaceNoteSearchItem[]
      items?: WorkspaceNoteSearchItem[]
    }

type SearchableWorkspaceNote = WorkspaceGlobalSearchNoteDocument & {
  workspaceTagBase?: ReturnType<typeof researchQuickNoteTagBase>
  readScope?: { authority: string; signal: AbortSignal }
}

type WorkspaceStorageUsageState = {
  usedBytes: number
  quotaBytes: number
  originUsedBytes: number | null
  originQuotaBytes: number | null
  accountUsedBytes: number | null
  accountQuotaBytes: number | null
}

type WorkspaceRestoreRailButtonProps = {
  side: "left" | "right"
  label: string
  panelId: string
  testId: string
  onClick: () => void
}

const WorkspaceRestoreRailButton: React.FC<WorkspaceRestoreRailButtonProps> = ({
  side,
  label,
  panelId,
  testId,
  onClick
}) => {
  const Icon = side === "left" ? PanelLeftOpen : PanelRightOpen

  return (
    <button
      type="button"
      data-testid={testId}
      aria-label={label}
      aria-controls={panelId}
      aria-expanded={false}
      title={label}
      onClick={onClick}
      className="sticky top-2 z-20 hidden min-h-[14rem] w-11 shrink-0 self-stretch flex-col items-center justify-center gap-3 rounded-xl border border-border/80 bg-surface/95 px-0 py-3 text-sm font-medium text-text shadow-card transition hover:bg-surface2 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 focus-visible:ring-offset-bg lg:flex"
    >
      <Icon className="h-5 w-5 shrink-0" aria-hidden="true" />
      <span className="hidden text-xs font-medium text-muted xl:block xl:rotate-180 xl:[writing-mode:vertical-rl]">
        {label}
      </span>
    </button>
  )
}

const parseNoteKeyword = (
  keyword: WorkspaceNoteKeywordLike | null | undefined
): string | null => {
  if (!keyword) return null
  if (typeof keyword === "string") {
    const trimmed = keyword.trim()
    return trimmed.length > 0 ? trimmed : null
  }

  const value =
    keyword.keyword ??
    keyword.keyword_text ??
    keyword.text ??
    keyword.name ??
    null

  if (typeof value !== "string") return null
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : null
}

const normalizeNoteKeywords = (keywords: string[]): string[] => {
  const seen = new Set<string>()
  const normalized: string[] = []

  for (const keyword of keywords) {
    const trimmed = keyword.trim()
    if (!trimmed) continue
    const dedupe = trimmed.toLowerCase()
    if (seen.has(dedupe)) continue
    seen.add(dedupe)
    normalized.push(trimmed)
  }

  return normalized
}

const extractNoteKeywords = (
  note: WorkspaceNoteSearchItem | null | undefined
): string[] => {
  if (!note) return []
  let canonicalKeywords: unknown = []
  if (typeof note.keywords_json === "string") {
    try {
      canonicalKeywords = JSON.parse(note.keywords_json)
    } catch {
      // Invalid keyword metadata must not prevent opening the note content.
    }
  }
  const raw = Array.isArray(note.metadata?.keywords)
    ? note.metadata?.keywords
    : Array.isArray(note.keywords)
      ? note.keywords
      : Array.isArray(canonicalKeywords)
        ? canonicalKeywords
        : []

  return normalizeNoteKeywords(
    raw
      .map((keyword) => parseNoteKeyword(keyword))
      .filter((keyword): keyword is string => Boolean(keyword))
  )
}

const pickNotesArray = (
  response: WorkspaceNotesSearchResponse
): WorkspaceNoteSearchItem[] => {
  if (Array.isArray(response)) return response
  if (Array.isArray(response.notes)) return response.notes
  if (Array.isArray(response.results)) return response.results
  if (Array.isArray(response.items)) return response.items
  return []
}

const buildWorkspaceNotesSearchPath = (workspaceTag: string): AllowedPath => {
  const params = new URLSearchParams()
  params.append("tokens", workspaceTag)
  params.set("limit", String(WORKSPACE_NOTE_SEARCH_LIMIT))
  params.set("include_keywords", "true")
  return `/api/v1/notes/search/?${params.toString()}` as AllowedPath
}

const buildWorkspaceNotePath = (noteId: string | number): AllowedPath =>
  `/api/v1/notes/${encodeURIComponent(String(noteId))}` as AllowedPath

const VisitedPane: React.FC<React.PropsWithChildren<{ visible: boolean }>> = ({
  visible,
  children
}) => {
  const [visited, setVisited] = React.useState(visible)
  React.useEffect(() => {
    if (visible) setVisited(true)
  }, [visible])
  return visible || visited ? <>{children}</> : null
}

const isDesktopLayout = (): boolean => {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return true
  }
  return window.matchMedia("(min-width: 1024px)").matches
}

const estimateUtf8ByteLength = (value: string): number => {
  if (typeof TextEncoder !== "undefined") {
    return new TextEncoder().encode(value).length
  }
  return unescape(encodeURIComponent(value)).length
}

const parseStorageBudgetCandidateMb = (
  candidate: unknown
): number | null => {
  if (typeof candidate === "number" && Number.isFinite(candidate) && candidate > 0) {
    return candidate
  }
  if (typeof candidate !== "string") return null
  const parsed = Number(candidate.trim())
  if (!Number.isFinite(parsed) || parsed <= 0) return null
  return parsed
}

const resolveWorkspacePayloadBudgetBytes = (): number => {
  const viteEnv = (import.meta as unknown as { env?: Record<string, unknown> }).env
  const viteBudgetMb = parseStorageBudgetCandidateMb(
    viteEnv?.[WORKSPACE_STORAGE_PAYLOAD_BUDGET_VITE_ENV]
  )
  if (viteBudgetMb != null) {
    return Math.round(viteBudgetMb * 1024 * 1024)
  }

  const nextProcess =
    typeof globalThis !== "undefined"
      ? (globalThis as { process?: { env?: Record<string, string | undefined> } })
          .process
      : undefined
  const nextBudgetMb = parseStorageBudgetCandidateMb(
    nextProcess?.env?.[WORKSPACE_STORAGE_PAYLOAD_BUDGET_NEXT_ENV]
  )
  if (nextBudgetMb != null) {
    return Math.round(nextBudgetMb * 1024 * 1024)
  }

  return WORKSPACE_STORAGE_PAYLOAD_BUDGET_DEFAULT_MB * 1024 * 1024
}

const isWorkspacePersistenceStorageKey = (key: string): boolean =>
  key === WORKSPACE_STORAGE_KEY || key.startsWith(WORKSPACE_STORAGE_SPLIT_KEY_PREFIX)

const estimateWorkspacePersistedPayloadBytes = (
  storage: Storage
): number => {
  let totalBytes = 0
  for (let index = 0; index < storage.length; index += 1) {
    const key = storage.key(index)
    if (!key || !isWorkspacePersistenceStorageKey(key)) continue
    const value = storage.getItem(key)
    if (value == null) continue
    totalBytes += estimateUtf8ByteLength(key)
    totalBytes += estimateUtf8ByteLength(value)
  }
  return totalBytes
}

const WORKSPACE_STORAGE_PAYLOAD_BUDGET_BYTES =
  resolveWorkspacePayloadBudgetBytes()

const sanitizeRefreshLoopTimestamps = (
  candidate: unknown
): number[] => {
  if (!Array.isArray(candidate)) return []
  return candidate
    .filter((value): value is number => typeof value === "number" && Number.isFinite(value))
    .sort((a, b) => a - b)
    .slice(-20)
}

const recordWorkspaceRefreshLoopAttempt = (): {
  count: number
  windowMs: number
} | null => {
  if (typeof window === "undefined") return null
  const now = Date.now()
  try {
    const raw = window.sessionStorage.getItem(WORKSPACE_REFRESH_LOOP_TRACE_SESSION_KEY)
    const parsed = raw ? JSON.parse(raw) : null
    const previousTimestamps = sanitizeRefreshLoopTimestamps(parsed?.timestamps)
    const windowedTimestamps = previousTimestamps.filter(
      (timestamp) => now - timestamp <= WORKSPACE_REFRESH_LOOP_WINDOW_MS
    )
    windowedTimestamps.push(now)
    window.sessionStorage.setItem(
      WORKSPACE_REFRESH_LOOP_TRACE_SESSION_KEY,
      JSON.stringify({ timestamps: windowedTimestamps })
    )
    return {
      count: windowedTimestamps.length,
      windowMs: WORKSPACE_REFRESH_LOOP_WINDOW_MS
    }
  } catch {
    return null
  }
}

const persistWorkspaceRefreshLoopSignal = (signal: {
  count: number
  windowMs: number
}) => {
  if (typeof window === "undefined") return
  try {
    window.sessionStorage.setItem(
      WORKSPACE_REFRESH_LOOP_PENDING_SIGNAL_SESSION_KEY,
      JSON.stringify({
        count: signal.count,
        windowMs: signal.windowMs,
        detectedAt: Date.now()
      })
    )
  } catch {
    // Ignore session storage errors.
  }
}

const consumeWorkspaceRefreshLoopSignal = (): {
  count: number
  windowMs: number
} | null => {
  if (typeof window === "undefined") return null
  try {
    const raw = window.sessionStorage.getItem(
      WORKSPACE_REFRESH_LOOP_PENDING_SIGNAL_SESSION_KEY
    )
    if (!raw) return null
    window.sessionStorage.removeItem(WORKSPACE_REFRESH_LOOP_PENDING_SIGNAL_SESSION_KEY)
    const parsed = JSON.parse(raw) as { count?: unknown; windowMs?: unknown }
    if (
      typeof parsed?.count !== "number" ||
      !Number.isFinite(parsed.count) ||
      parsed.count < 1
    ) {
      return null
    }
    const windowMs =
      typeof parsed.windowMs === "number" && Number.isFinite(parsed.windowMs)
        ? parsed.windowMs
        : WORKSPACE_REFRESH_LOOP_WINDOW_MS
    return {
      count: parsed.count,
      windowMs
    }
  } catch {
    return null
  }
}

const parsePersistedWorkspaceState = (
  serializedValue: string | null | undefined
): Record<string, unknown> | null => {
  if (typeof serializedValue !== "string" || serializedValue.length === 0) {
    return null
  }

  try {
    const parsed = JSON.parse(serializedValue)
    if (!parsed || typeof parsed !== "object") {
      return null
    }

    const candidateState =
      "state" in parsed &&
      parsed.state &&
      typeof parsed.state === "object"
        ? parsed.state
        : parsed

    if (!candidateState || typeof candidateState !== "object") {
      return null
    }

    const baseState = candidateState as Record<string, unknown>
    const workspaceId =
      typeof baseState.workspaceId === "string" ? baseState.workspaceId : null
    const snapshotsCandidate = baseState.workspaceSnapshots
    const snapshots =
      snapshotsCandidate && typeof snapshotsCandidate === "object"
        ? (snapshotsCandidate as Record<string, unknown>)
        : null
    const activeSnapshot =
      workspaceId && snapshots && snapshots[workspaceId] && typeof snapshots[workspaceId] === "object"
        ? (snapshots[workspaceId] as Record<string, unknown>)
        : null

    if (!activeSnapshot) {
      return baseState
    }

    return {
      ...baseState,
      workspaceName:
        baseState.workspaceName ?? activeSnapshot.workspaceName ?? null,
      workspaceBanner:
        baseState.workspaceBanner ?? activeSnapshot.workspaceBanner ?? null,
      sources: baseState.sources ?? activeSnapshot.sources ?? null,
      selectedSourceIds:
        baseState.selectedSourceIds ?? activeSnapshot.selectedSourceIds ?? null,
      generatedArtifacts:
        baseState.generatedArtifacts ?? activeSnapshot.generatedArtifacts ?? null,
      currentNote: baseState.currentNote ?? activeSnapshot.currentNote ?? null,
      audioSettings: baseState.audioSettings ?? activeSnapshot.audioSettings ?? null
    }
  } catch {
    return null
  }
}

const deriveWorkspaceConflictFieldDiff = (
  oldValue: string | null | undefined,
  newValue: string | null | undefined
): string[] => {
  const previousState = parsePersistedWorkspaceState(oldValue)
  const nextState = parsePersistedWorkspaceState(newValue)
  if (!previousState || !nextState) {
    return []
  }

  return WORKSPACE_CONFLICT_TRACKED_FIELDS.filter((field) => {
    try {
      return (
        JSON.stringify(previousState[field]) !== JSON.stringify(nextState[field])
      )
    } catch {
      return previousState[field] !== nextState[field]
    }
  })
    .map((field) => WORKSPACE_CONFLICT_FIELD_LABELS[field] || field)
    .slice(0, 3)
}

const isMediaLikelyReadyForRag = (detail: unknown): boolean => {
  if (!detail || typeof detail !== "object") {
    return false
  }

  const candidate = detail as Record<string, unknown>
  const content = candidate.content as Record<string, unknown> | undefined
  const processing = candidate.processing as Record<string, unknown> | undefined
  const vectorStatusCandidates = [
    candidate.vector_processing,
    candidate.vector_processing_status,
    processing?.vector_processing,
    processing?.vector_processing_status
  ]
  let sawIncompleteVectorStatus = false

  for (const statusCandidate of vectorStatusCandidates) {
    const normalizedStatus = normalizeVectorProcessingStatus(statusCandidate)
    if (normalizedStatus === "completed") {
      return true
    }
    if (normalizedStatus === "pending" || normalizedStatus === "failed") {
      sawIncompleteVectorStatus = true
    }
  }

  if (sawIncompleteVectorStatus) {
    return false
  }

  const contentText =
    typeof content?.text === "string" ? content.text.trim() : ""
  if (contentText.length > 0) {
    return true
  }

  const analysis =
    typeof processing?.analysis === "string" ? processing.analysis.trim() : ""
  if (analysis.length > 0) {
    return true
  }

  const safeMetadata = processing?.safe_metadata
  if (
    safeMetadata &&
    typeof safeMetadata === "object" &&
    Object.keys(safeMetadata as Record<string, unknown>).length > 0
  ) {
    return true
  }

  return false
}

const isTransientSourceStatusError = (
  error: unknown
): { transient: boolean; message: string } => {
  const status = (error as { status?: number } | null)?.status
  const message =
    error instanceof Error ? error.message : String(error ?? "Unknown error")
  const transient =
    status === 0 ||
    status === 404 ||
    status === 408 ||
    status === 429 ||
    status === 502 ||
    status === 503 ||
    status === 504 ||
    /network|timeout|abort/i.test(message)

  return { transient, message }
}

const describeWorkspaceStatusProjectionError = (error: unknown): string => {
  if (error instanceof Error && error.message.trim().length > 0) {
    return error.message
  }
  return "Status API unavailable"
}

const ResearchWorkspaceSkeleton: React.FC<{ isMobile: boolean }> = ({
  isMobile
}) => {
  const prefersReducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  const animateSkeleton = !prefersReducedMotion
  return (
    <div
      data-testid="research-workspace-skeleton"
      className="flex h-full min-h-0 w-full min-w-0 flex-1 flex-col bg-bg px-3 py-3"
    >
      <div className="border-b border-border pb-3">
        <Skeleton.Input active={animateSkeleton} size="small" className="w-[220px] max-w-full" />
      </div>
      {isMobile ? (
        <div className="flex min-h-0 flex-1 flex-col gap-3 pt-3">
          <div className="grid grid-cols-3 gap-2">
            <Skeleton.Button active={animateSkeleton} size="small" block />
            <Skeleton.Button active={animateSkeleton} size="small" block />
            <Skeleton.Button active={animateSkeleton} size="small" block />
          </div>
          <Skeleton active={animateSkeleton} paragraph={{ rows: 8 }} title={false} />
        </div>
      ) : (
        <div className="grid min-h-0 flex-1 grid-cols-1 gap-3 pt-3 lg:grid-cols-[280px_1fr_320px]">
          <Skeleton active={animateSkeleton} paragraph={{ rows: 9 }} title={false} />
          <Skeleton active={animateSkeleton} paragraph={{ rows: 10 }} title={false} />
          <Skeleton active={animateSkeleton} paragraph={{ rows: 8 }} title={false} />
        </div>
      )}
    </div>
  )
}

const WorkspacePaneFallback: React.FC<{ testId: string }> = ({ testId }) => (
  <div
    data-testid={testId}
    className="flex h-full min-h-0 flex-col gap-3 bg-transparent px-3 py-3"
  >
    <div className="h-8 rounded-md bg-surface2/80" />
    <div className="flex-1 rounded-lg border border-border/70 bg-surface2/60" />
  </div>
)

type ResearchWorkspaceErrorBoundaryState = {
  hasError: boolean
  errorMessage: string | null
  showDetails: boolean
}

class ResearchWorkspaceErrorBoundary extends React.Component<
  React.PropsWithChildren,
  ResearchWorkspaceErrorBoundaryState
> {
  state: ResearchWorkspaceErrorBoundaryState = {
    hasError: false,
    errorMessage: null,
    showDetails: false
  }

  static getDerivedStateFromError(
    error: unknown
  ): Partial<ResearchWorkspaceErrorBoundaryState> {
    const message =
      error instanceof Error
        ? error.message
        : typeof error === "string"
          ? error
          : "Unknown error"
    return { hasError: true, errorMessage: message }
  }

  componentDidCatch(error: unknown): void {
    // Surface in console for debugging while showing a recoverable fallback UI.
    console.error("ResearchWorkspace render error", error)
  }

  handleReload = () => {
    if (typeof window !== "undefined") {
      window.location.reload()
    }
  }

  handleExportData = () => {
    try {
      const state = useWorkspaceStore.getState()
      const blob = new Blob([JSON.stringify(state)], { type: "application/json" })
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement("a")
      anchor.href = url
      anchor.download = `workspace-recovery-${Date.now()}.json`
      anchor.click()
      URL.revokeObjectURL(url)
    } catch {
      // Silently fail — user can still reload.
    }
  }

  handleClearCache = () => {
    try {
      useWorkspaceStore.persist.clearStorage()
    } catch {
      // Ignore — reload will still work.
    }
    this.handleReload()
  }

  handleSwitchWorkspace = () => {
    try {
      // Use the Zustand store API directly to clear the workspace ID.
      // This avoids coupling to the internal shape of the persisted state.
      useWorkspaceStore.setState({ workspaceId: null })
    } catch {
      // Ignore — reload will still work.
    }
    this.handleReload()
  }

  render() {
    if (!this.state.hasError) {
      return this.props.children
    }

    const truncatedError = this.state.errorMessage
      ? this.state.errorMessage.length > 200
        ? `${this.state.errorMessage.slice(0, 200)}...`
        : this.state.errorMessage
      : null

    return (
      <div className="flex h-full min-h-0 w-full min-w-0 flex-1 items-center justify-center p-6">
        <div className="w-full max-w-md rounded-lg border border-border bg-surface p-5 text-center shadow-card">
          <h2 className="text-base font-semibold text-text">
            Something went wrong
          </h2>
          <p className="mt-2 text-sm text-text-muted">
            The workspace hit an unexpected error. You can try the options below
            to recover.
          </p>

          {truncatedError && (
            <div className="mt-3">
              <button
                type="button"
                onClick={() =>
                  this.setState((prev) => ({
                    showDetails: !prev.showDetails
                  }))
                }
                className="text-xs text-text-subtle underline hover:text-text-muted"
                data-testid="workspace-error-details-toggle"
              >
                {this.state.showDetails ? "Hide details" : "Show details"}
              </button>
              {this.state.showDetails && (
                <pre
                  className="mt-1 max-h-24 overflow-auto rounded bg-surface2 p-2 text-left text-[11px] text-text-muted"
                  data-testid="workspace-error-details"
                >
                  {truncatedError}
                </pre>
              )}
            </div>
          )}

          <div className="mt-4 flex flex-col gap-2">
            <button
              type="button"
              onClick={this.handleReload}
              className="w-full rounded bg-primary px-3 py-1.5 text-sm font-medium text-white transition hover:opacity-90"
              data-testid="workspace-reload-button"
            >
              Reload workspace
            </button>
            <button
              type="button"
              onClick={this.handleExportData}
              className="w-full rounded border border-border px-3 py-1.5 text-sm font-medium text-text transition hover:bg-surface2"
              data-testid="workspace-export-recovery-button"
            >
              Export workspace data
            </button>
            <button
              type="button"
              onClick={this.handleClearCache}
              className="w-full rounded border border-border px-3 py-1.5 text-sm font-medium text-text transition hover:bg-surface2"
              data-testid="workspace-clear-cache-button"
            >
              Clear workspace cache
            </button>
            <button
              type="button"
              onClick={this.handleSwitchWorkspace}
              className="w-full rounded border border-border px-3 py-1.5 text-sm font-medium text-text transition hover:bg-surface2"
              data-testid="workspace-switch-from-error-button"
            >
              Switch to different workspace
            </button>
          </div>
        </div>
      </div>
    )
  }
}

/**
 * ResearchWorkspace - NotebookLM-style three-pane research interface
 *
 * Layout at different breakpoints:
 * - lg+ (1024px+): Full three-pane layout
 * - md (768-1023px): Chat main, Sources/Studio as slide-out drawers
 * - sm (<768px): Bottom tab navigation between panes
 *
 * Features:
 * - Sources Pane (left): Add and manage research sources
 * - Chat Pane (middle): RAG-powered conversation with selected sources
 * - Studio Pane (right): Generate outputs (summaries, quizzes, flashcards, etc.)
 */
const ResearchWorkspaceBody: React.FC = () => {
  const { t } = useTranslation(["playground", "option", "common"])
  const isMobile = useMobile()
  const [messageApi, messageContextHolder] = message.useMessage()
  const [provenanceFlagEnabled] = useFeatureFlag(
    FEATURE_FLAGS.RESEARCH_WORKSPACE_PROVENANCE_V1
  )
  const [statusGuardrailsFlagEnabled] = useFeatureFlag(
    FEATURE_FLAGS.RESEARCH_WORKSPACE_STATUS_GUARDRAILS_V1
  )
  const provenanceEnabled = provenanceFlagEnabled !== false
  const statusGuardrailsEnabled = statusGuardrailsFlagEnabled !== false
  const [researchWorkspaceCapabilities, setResearchWorkspaceCapabilities] =
    React.useState<ResearchWorkspaceCapabilitiesResponse>(() =>
      buildUnknownResearchWorkspaceCapabilities("capabilities_not_loaded")
    )
  const [
    researchWorkspaceCapabilitiesFetchedAt,
    setResearchWorkspaceCapabilitiesFetchedAt
  ] = React.useState<number | null>(null)
  const [agentTaskHandoffOpenSignal, setAgentTaskHandoffOpenSignal] =
    React.useState(0)
  const [agentTaskPrefill, setAgentTaskPrefill] =
    React.useState<WorkspaceAgentTaskPrefill | null>(null)
  const lastAppliedWebClipHandoffIdRef = React.useRef<string | null>(null)
  const currentResearchWorkspaceSearch =
    typeof window === "undefined"
      ? ""
      : getResearchWorkspaceSearchFromLocation(window.location)

  const [citationPreviewRequest, setCitationPreviewRequest] =
    React.useState<{
      workspaceId: string
      scopeKey: string | undefined
      preview: { sourceId: string; excerpt?: string }
    } | null>(null)
  // Mobile drawer state
  const [leftDrawerOpen, setLeftDrawerOpen] = React.useState(false)
  const [rightDrawerOpen, setRightDrawerOpen] = React.useState(false)

  const initialRouteSearchRef = React.useRef(
    getResearchWorkspaceSearchFromLocation(
      typeof window === "undefined" ? null : window.location
    )
  )
  const initialRouteTabRef = React.useRef<WorkspaceTabKey | null>(
    getResearchWorkspaceTabFromSearch(initialRouteSearchRef.current)
  )
  const initialStoredMobileTabRef = React.useRef<WorkspaceTabKey | null>(
    initialRouteTabRef.current ? null : readResearchWorkspaceLastMobileTab()
  )
  const initialRouteTabAppliedRef = React.useRef(false)
  const initialDeepResearchReturnContextRef =
    React.useRef(
      getResearchWorkspaceDeepResearchReturnContext(initialRouteSearchRef.current)
    )
  const deepResearchReturnAppliedRef = React.useRef(false)

  // Mobile tab state
  const [activeTab, setActiveTab] = React.useState<WorkspaceTabKey>(
    () =>
      initialRouteTabRef.current ??
      initialStoredMobileTabRef.current ??
      RESEARCH_WORKSPACE_DEFAULT_TAB
  )
  const setActiveMobileTab = React.useCallback(
    (tab: WorkspaceTabKey) => {
      setActiveTab(tab)
      writeResearchWorkspaceLastMobileTab(tab)
    },
    []
  )

  // Global search state
  const [globalSearchOpen, setGlobalSearchOpen] = React.useState(false)
  const [globalSearchQuery, setGlobalSearchQuery] = React.useState("")
  const [activeSearchResultIndex, setActiveSearchResultIndex] = React.useState(0)
  const [transferSourcesRequest, setTransferSourcesRequest] =
    React.useState<TransferSourcesModalLaunchRequest | null>(null)
  const [workspaceSearchNotes, setWorkspaceSearchNotes] = React.useState<
    SearchableWorkspaceNote[]
  >([])
  const globalSearchInputRef = React.useRef<InputRef | null>(null)

  // Workspace switch transition cue state
  const [showWorkspaceTransitionCue, setShowWorkspaceTransitionCue] =
    React.useState(false)
  const previousWorkspaceIdRef = React.useRef<string | null>(null)
  const workspaceTransitionTimerRef = React.useRef<number | null>(null)
  const [showStorageQuotaWarning, setShowStorageQuotaWarning] =
    React.useState(false)
  const [storageHighUsageDismissed, setStorageHighUsageDismissed] =
    React.useState(false)
  const [showCrossTabSyncWarning, setShowCrossTabSyncWarning] =
    React.useState(false)
  const [crossTabChangedFields, setCrossTabChangedFields] = React.useState<
    string[]
  >([])
  const [workspaceStorageUsage, setWorkspaceStorageUsage] =
    React.useState<WorkspaceStorageUsageState>({
    usedBytes: 0,
    quotaBytes: WORKSPACE_STORAGE_PAYLOAD_BUDGET_BYTES,
    originUsedBytes: null,
    originQuotaBytes: null,
    accountUsedBytes: null,
    accountQuotaBytes: null
  })
  const [workspaceSourceStatus, setWorkspaceSourceStatus] = React.useState<{
    view: object
    summary: WorkspaceSourceStatusListResponse["summary"]
    matches: ReturnType<typeof matchWorkspaceSourceStatuses>
    selectionExplicit?: boolean
    userId?: string | number | null
    changedSources?: Set<string>
  } | null>(null)
  const [workspaceCapabilities, setWorkspaceCapabilities] =
    React.useState<WorkspaceCapabilitiesResponse | null>(null)
  const [workspaceSourceReconcileVersion, setWorkspaceSourceReconcileVersion] =
    React.useState(0)
  const [, setWorkspaceStatusProjectionLoading] = React.useState(false)
  const [workspaceStatusProjectionError, setWorkspaceStatusProjectionError] =
    React.useState<string | null>(null)
  const [workspaceMigrationResult, setWorkspaceMigrationResult] =
    React.useState<ResearchWorkspaceMigrationRunResult | null>(null)
  const [workspaceMigrationLoading, setWorkspaceMigrationLoading] =
    React.useState(false)
  const [workspaceMigrationDetailsOpen, setWorkspaceMigrationDetailsOpen] =
    React.useState(false)
  const [workspaceMigrationRetryNonce, setWorkspaceMigrationRetryNonce] =
    React.useState(0)
  const [
    workspaceStatusProjectionReadyVersion,
    setWorkspaceStatusProjectionReadyVersion
  ] = React.useState(0)
  const storageUsagePercent = React.useMemo(() => {
    if (
      workspaceStorageUsage.quotaBytes <= 0 ||
      !Number.isFinite(workspaceStorageUsage.usedBytes) ||
      !Number.isFinite(workspaceStorageUsage.quotaBytes)
    ) {
      return 0
    }
    return Math.round(
      (workspaceStorageUsage.usedBytes / workspaceStorageUsage.quotaBytes) * 100
    )
  }, [workspaceStorageUsage.usedBytes, workspaceStorageUsage.quotaBytes])

  const showStorageHighUsageWarning =
    statusGuardrailsEnabled &&
    !storageHighUsageDismissed &&
    !showStorageQuotaWarning &&
    storageUsagePercent >= 80

  const lastCrossTabSyncWarningRef = React.useRef(0)
  const workspaceMigrationSignatureRef = React.useRef<string | null>(null)
  const initialWorkspaceMigrationLocalStorageKeysRef = React.useRef<
    string[] | null
  >(null)
  if (
    typeof window !== "undefined" &&
    initialWorkspaceMigrationLocalStorageKeysRef.current === null
  ) {
    initialWorkspaceMigrationLocalStorageKeysRef.current =
      collectResearchWorkspaceLegacyLocalStorageKeys()
  }
  const retryWorkspaceMigration = React.useCallback(() => {
    workspaceMigrationSignatureRef.current = null
    setWorkspaceMigrationResult(null)
    setWorkspaceMigrationLoading(false)
    setWorkspaceMigrationRetryNonce((value) => value + 1)
  }, [])
  const onboardingInitializedRef = React.useRef(false)
  const [showTutorialPrompt, setShowTutorialPrompt] = React.useState(false)
  const [showShortcutsModal, setShowShortcutsModal] = React.useState(false)
  const startTutorial = useStartTutorial()

  // Workspace store
  const workspaceId = useWorkspaceStore((s) => s.workspaceId)
  const webCapture = useResearchWebCapture(workspaceId)
  const activeWorkspaceOrigin = useWorkspaceStore((s) => s.activeWorkspaceOrigin)
  const ownedWorkspaceBundle = useWorkspaceStore((s) => s.ownedWorkspaceBundle)
  const ownedWorkspaceAttempt = useWorkspaceStore((s) => s.ownedWorkspaceAttempt)
  const isOwnedWorkspace = activeWorkspaceOrigin?.kind === "server-owned"
  const serverWorkspace = useWorkspaceStore((s) => s.serverWorkspace)
  const workspaceScopeKey = serverWorkspace?.scopeKey
  // A local workspace names no account; every other view binds one request scope.
  const isAccountBound = isOwnedWorkspace || !!serverWorkspace
  const workspaceViewKey = JSON.stringify([
    workspaceId,
    workspaceScopeKey,
    activeWorkspaceOrigin?.kind || "legacy-local",
    isOwnedWorkspace ? activeWorkspaceOrigin.scope.serverBase : null,
    isOwnedWorkspace ? activeWorkspaceOrigin.scope.principalId : null,
    isOwnedWorkspace ? activeWorkspaceOrigin.scope.organizationId : null
  ])
  // Distinguish same-ID account changes and A -> B -> A transitions.
  const workspaceView = React.useMemo(
    () => ({ key: workspaceViewKey, attempt: ownedWorkspaceAttempt }),
    [workspaceViewKey, ownedWorkspaceAttempt]
  )
  const currentWorkspaceViewRef = React.useRef(workspaceView)
  currentWorkspaceViewRef.current = workspaceView
  const retiredStatusView = React.useRef<typeof workspaceView | null>(null)
  const statusConnection = React.useRef<{
    controller: AbortController
    options?: ScopedRequestOptions
    release?: () => void
  } | null>(null)
  const workspaceName = useWorkspaceStore((s) => s.workspaceName) || ""
  const [discussion, setDiscussion] = React.useState<{
    workspaceId: typeof workspaceId
    scopeKey: typeof workspaceScopeKey
    detail: WorkspaceDiscussArtifactDetail
  } | null>(null)
  const activeCitationPreviewRequest =
    citationPreviewRequest &&
    citationPreviewRequest.workspaceId === workspaceId &&
    citationPreviewRequest.scopeKey === workspaceScopeKey
      ? citationPreviewRequest.preview
      : null
  const retireStatusView = React.useCallback(() => {
    if (currentWorkspaceViewRef.current !== workspaceView || retiredStatusView.current === workspaceView) return
    retiredStatusView.current = workspaceView
    workspaceStatusRequestSeqRef.current += 1
    workspaceStatusProjectionRef.current = { workspaceId: null, fallbackReady: false }
    statusConnection.current?.release?.()
    statusConnection.current?.controller.abort()
    setCitationPreviewRequest(null)
    setWorkspaceSourceStatus(null)
    setWorkspaceCapabilities(null)
    setWorkspaceStatusProjectionLoading(false)
  }, [workspaceView])
  React.useLayoutEffect(() => {
    setCitationPreviewRequest(null)
    setDiscussion(null)
    setWorkspaceSourceStatus(null)
    statusConnection.current = { controller: new AbortController() }
    const unwatch = watchChatAccountChanges((invalidated) => {
      if (invalidated) retireStatusView()
    })
    return () => {
      unwatch()
      statusConnection.current?.release?.()
      statusConnection.current?.controller.abort()
      statusConnection.current = null
    }
  }, [retireStatusView])
  const studyMaterialsPolicy = useWorkspaceStore((s) => s.studyMaterialsPolicy)
  const activeDeepResearchReturnContext =
    isResearchWorkspaceDeepResearchReturnForWorkspace(
      initialDeepResearchReturnContextRef.current,
      workspaceId
    )
      ? initialDeepResearchReturnContextRef.current
      : null
  const workspaceBanner = useWorkspaceStore((s) => s.workspaceBanner) || {
    title: "",
    subtitle: "",
    image: null
  }
  const initializeWorkspace = useWorkspaceStore((s) => s.initializeWorkspace)
  const installServerWorkspace = useWorkspaceStore((s) => s.installServerWorkspace)
  const [workspaceRestoreError, setWorkspaceRestoreError] = React.useState(false)
  const [workspaceRestoreAttempt, setWorkspaceRestoreAttempt] = React.useState(0)
  const createNewWorkspace = useWorkspaceStore((s) => s.createNewWorkspace)
  const startSeparateWorkspace = React.useCallback(() => {
    const retained = useWorkspaceStore.getState()
    if (retained.workspaceId || (!hasRetainedWorkspaceContent(retained) && !retained.workspaceChatReferenceId)) {
      createNewWorkspace()
      return
    }
    Modal.confirm({
      title: t("playground:workspace.discardRetainedTitle", "Discard retained workspace content?"),
      content: t("playground:workspace.discardRetainedContent", "Starting a separate workspace will discard this local content."),
      okText: t("playground:workspace.discardAndStart", "Discard and start new"),
      cancelText: t("common:cancel", "Cancel"),
      onOk: () => {
        if (useWorkspaceStore.getState() === retained) createNewWorkspace()
      }
    })
  }, [createNewWorkspace, t])
  const workspaceTag = useWorkspaceStore((s) => s.workspaceTag)
  const clearCurrentNote = useWorkspaceStore((s) => s.clearCurrentNote)
  const setCurrentNote = useWorkspaceStore((s) => s.setCurrentNote)
  const loadNote = useWorkspaceStore((s) => s.loadNote)
  const duplicateWorkspace = useWorkspaceStore((s) => s.duplicateWorkspace)
  const switchWorkspace = useWorkspaceStore((s) => s.switchWorkspace)
  const selectedSourceIds = useWorkspaceStore((s) => s.selectedSourceIds)
  const selectedSourceFolderIds = useWorkspaceStore(
    (s) => s.selectedSourceFolderIds
  )
  const generatedArtifacts = useWorkspaceStore((s) => s.generatedArtifacts)
  const addArtifact = useWorkspaceStore((s) => s.addArtifact)
  const leftPaneCollapsed = useWorkspaceStore((s) => s.leftPaneCollapsed)
  const rightPaneCollapsed = useWorkspaceStore((s) => s.rightPaneCollapsed)
  const setLeftPaneCollapsed = useWorkspaceStore((s) => s.setLeftPaneCollapsed)
  const setRightPaneCollapsed = useWorkspaceStore((s) => s.setRightPaneCollapsed)
  const sources = useWorkspaceStore((s) => s.sources)
  const sourceFolders = useWorkspaceStore((s) => s.sourceFolders)
  const sourceFolderMemberships = useWorkspaceStore(
    (s) => s.sourceFolderMemberships
  )
  const activeFolderId = useWorkspaceStore((s) => s.activeFolderId)
  const sourceSearchQuery = useWorkspaceStore((s) => s.sourceSearchQuery)
  const isGeneratingOutput = useWorkspaceStore((s) => s.isGeneratingOutput)
  const generatingOutputType = useWorkspaceStore((s) => s.generatingOutputType)
  const currentNote = useWorkspaceStore((s) => s.currentNote)
  const workspaceChatSessions = useWorkspaceStore((s) => s.workspaceChatSessions)
  const addSourceModalOpen = useWorkspaceStore(s => s.addSourceModalOpen)
  const focusSourceById = useWorkspaceStore((s) => s.focusSourceById)
  const focusChatMessageById = useWorkspaceStore((s) => s.focusChatMessageById)
  const focusWorkspaceNote = useWorkspaceStore((s) => s.focusWorkspaceNote)
  const setSourceStatusById = useWorkspaceStore(
    (s) => s.setSourceStatusById
  )
  const storeHydrated = useWorkspaceStore((s) => s.storeHydrated)
  const isStoreHydrated = storeHydrated !== false
  const sourceStatusFailureRef = React.useRef(new Map<string, { mediaId: number; count: number }>())
  const workspaceStatusRequestSeqRef = React.useRef(0)
  const workspaceStatusInFlightRef = React.useRef(false)
  const sourceLayoutWitness = React.useRef<SourceLayoutWitness | null>(null)
  const renameState = React.useRef<{
    pending: string | null
    witness?: RenameWitness
  }>({ pending: null })
  React.useLayoutEffect(() => {
    renameState.current = { pending: null }
    if (!isStoreHydrated || !workspaceId) return
    const metadata = serverWorkspace?.metadata
    if (serverWorkspace && metadata?.id === workspaceId) {
      renameState.current.witness = {
        workspaceId, scopeKey: serverWorkspace.scopeKey, name: metadata.name, version: metadata.version
      }
    }
    return useWorkspaceStore.subscribe((next, previous) => {
      if (next.workspaceId === workspaceId && next.serverWorkspace === serverWorkspace &&
          isWorkspaceRename(previous, next)) {
        renameState.current.pending = next.workspaceName
      }
    })
  }, [isStoreHydrated, workspaceId, serverWorkspace])
  const workspaceServerReconcileRequestSeqRef = React.useRef(0)
  const workspaceServerReconcileSignatureRef = React.useRef<string | null>(null)
  const workspaceServerReconcileQueueRef = React.useRef(new Map<string, Promise<void>>())
  const invalidatedWorkspaceBaselinesRef = React.useRef(new Set<string>())
  const [serverWorkspaceIdentity, setServerWorkspaceIdentity] =
    React.useState<string | null>(null)
  const linkedQuickNotesWorkspaceId =
    workspaceId && serverWorkspaceIdentity === workspaceId &&
    workspaceCapabilities?.workspace_id === workspaceId && workspaceCapabilities.versioned_quick_note_unlink
      ? workspaceId : null
  const ownedWorkspaceReady =
    isOwnedWorkspace &&
    storeHydrated === true &&
    ownedWorkspaceBundle?.workspace.id === workspaceId &&
    !ownedWorkspaceAttempt
  const workspaceServerReady = isOwnedWorkspace
    ? ownedWorkspaceReady
    : workspaceId != null && serverWorkspaceIdentity === workspaceId
  const isMountedRef = React.useRef(false)
  const deepResearchBundleImportRequestSeqRef = React.useRef(0)
  const [deepResearchBundleImportState, setDeepResearchBundleImportState] =
    React.useState<DeepResearchBundleImportState | null>(null)
  const [stageDeepResearchSources, setStageDeepResearchSources] =
    React.useState(true)
  const activeDeepResearchReturnKey = activeDeepResearchReturnContext
    ? buildDeepResearchBundleImportContextKey(activeDeepResearchReturnContext)
    : null
  const activeDeepResearchBundleImportState =
    deepResearchBundleImportState?.contextKey === activeDeepResearchReturnKey
      ? deepResearchBundleImportState
      : null
  const workspaceStatusProjectionRef = React.useRef<{
    workspaceId: string | null
    fallbackReady: boolean
    matches?: ReturnType<typeof matchWorkspaceSourceStatuses>
    unconfirmed?: Set<string>
  }>({
    workspaceId: null,
    fallbackReady: false
  })
  const lastStatusViewSignatureRef = React.useRef<string | null>(null)
  const {
    sourceListViewState,
    patchSourceListViewState,
    applySourceListViewState,
    resetAdvancedSourceFilters
  } = useSourceListViewState()
  const sourceSavedViewsController = useSourceSavedViews(
    workspaceId,
    workspaceServerReady,
    sourceListViewState,
    applySourceListViewState,
    workspaceView
  )
  const [sourceViewOverlayRequest, setSourceViewOverlayRequest] =
    React.useState<SourceViewOverlayRequest | null>(null)
  const organizationIndex = React.useMemo(
    () =>
      createWorkspaceOrganizationIndex({
        sources,
        sourceFolders: sourceFolders || [],
        sourceFolderMemberships: sourceFolderMemberships || []
      }),
    [sourceFolderMemberships, sourceFolders, sources]
  )
  const workspaceServerSourceSignature = React.useMemo(
    () => buildResearchWorkspaceServerSourceSignature(sources),
    [sources]
  )
  const workspaceServerSelectedSourceSignature = React.useMemo(
    () => (selectedSourceIds || []).join("|"),
    [selectedSourceIds]
  )
  const workspaceServerSourcesRef = React.useRef(sources)
  React.useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
      deepResearchBundleImportRequestSeqRef.current += 1
    }
  }, [])

  React.useEffect(() => {
    workspaceServerSourcesRef.current = sources
  }, [sources])

  const canReconcileWorkspaceServer =
    typeof tldwClient.upsertWorkspace === "function" &&
    typeof tldwClient.getWorkspaceSources === "function" &&
    typeof tldwClient.addWorkspaceSource === "function"

  React.useLayoutEffect(() => {
    workspaceServerReconcileRequestSeqRef.current += 1
    workspaceServerReconcileSignatureRef.current = null
    sourceStatusFailureRef.current.clear()
    workspaceStatusProjectionRef.current = { workspaceId: null, fallbackReady: false }
    setServerWorkspaceIdentity(null)
    sourceLayoutWitness.current = null
  }, [workspaceView, workspaceScopeKey])

  React.useEffect(() => {
    if (isOwnedWorkspace || !isStoreHydrated || !workspaceId) return

    if (!canReconcileWorkspaceServer) {
      if (statusGuardrailsEnabled) {
        setWorkspaceStatusProjectionError("Workspace server sync unavailable")
        setWorkspaceStatusProjectionLoading(false)
      }
      return
    }

    const activeWorkspaceId = workspaceId
    const restored = Boolean(serverWorkspace) || hasCanonicalArtifactWorkspace(activeWorkspaceId)
    const edit = renameState.current
    const renaming = restored && edit.pending === workspaceName
    const reconcileSignature = [
      activeWorkspaceId,
      workspaceName,
      studyMaterialsPolicy,
      workspaceServerSourceSignature,
      workspaceServerSelectedSourceSignature
    ].join("::")
    const queueMap = workspaceServerReconcileQueueRef.current
    const priorWrite = queueMap.get(activeWorkspaceId)
    if (!renaming && !priorWrite && !invalidatedWorkspaceBaselinesRef.current.has(activeWorkspaceId) &&
      matchesHydratedWorkspaceBaseline({
      workspaceId: activeWorkspaceId, workspaceName, studyMaterialsPolicy,
      sourceSignature: workspaceServerSourceSignature,
      selectedSourceSignature: workspaceServerSelectedSourceSignature, baseline: serverWorkspace
    })) {
      // Baseline hydration skipped the read that normally witnesses the first layout edit.
      if (serverWorkspace && typeof tldwClient.applyWorkspaceSourceLayout === "function") {
        const local = workspaceServerSourcesRef.current.map(({ id, mediaId }) => ({ id, mediaId }))
        const selected = new Set(selectedSourceIds)
        sourceLayoutWitness.current = {
          workspaceId: activeWorkspaceId,
          scopeKey: serverWorkspace.scopeKey,
          local,
          selected: [...selectedSourceIds],
          native: local.map(({ id, mediaId }) => ({ id, media_id: mediaId, selected: selected.has(id) }))
        }
      }
      workspaceServerReconcileSignatureRef.current = reconcileSignature
      setServerWorkspaceIdentity(activeWorkspaceId)
      return
    }
    if (!renaming && workspaceServerReconcileSignatureRef.current === reconcileSignature) {
      setServerWorkspaceIdentity(activeWorkspaceId)
      return
    }

    let cancelled = false
    const requestSeq = ++workspaceServerReconcileRequestSeqRef.current
    workspaceServerReconcileSignatureRef.current = null
    if (statusGuardrailsEnabled) {
      setWorkspaceStatusProjectionLoading(true)
      setWorkspaceStatusProjectionError(null)
    }

    const sourcesToReconcile = workspaceServerSourcesRef.current
    const pending = (priorWrite ?? Promise.resolve())
      .then(async () => {
        if (cancelled || requestSeq !== workspaceServerReconcileRequestSeqRef.current) {
          return
        }
        const scope = typeof tldwClient.applyWorkspaceSourceLayout === "function"
          ? await loadServicePromptSnapshot([]) : null
        try {
          if (cancelled || requestSeq !== workspaceServerReconcileRequestSeqRef.current) return
          if (restored && !scope) throw new Error("Cannot verify workspace account.")
          if (scope && ((serverWorkspace && serverWorkspace.scopeKey !== scope.scopeKey) ||
              (hasCanonicalArtifactWorkspace(activeWorkspaceId) && !hasCanonicalArtifactWorkspace(activeWorkspaceId, scope.scopeKey)))) {
            throw new Error("The workspace account changed. Reopen the workspace.")
          }
          // The hydrated baseline stays stale even after the write leaves the queue.
          invalidatedWorkspaceBaselinesRef.current.add(activeWorkspaceId)
          const rename = renaming ? edit.witness : undefined
          if (renaming && !rename) throw new Error("Missing workspace version.")
          const reconcileResult = await reconcileResearchWorkspaceServerState({
            rename,
            isCurrentRename: () => !cancelled && requestSeq === workspaceServerReconcileRequestSeqRef.current &&
              useWorkspaceStore.getState().workspaceId === activeWorkspaceId &&
              useWorkspaceStore.getState().workspaceName === workspaceName &&
              useWorkspaceStore.getState().serverWorkspace === serverWorkspace,
            layout: scope ? {
              scopeKey: scope.scopeKey,
              options: { requestScope: scope.requestScope, signal: AbortSignal.any([scope.scopeSignal, scope.scopeInvalidatedSignal]) },
              restored: restored || hasCanonicalArtifactWorkspace(activeWorkspaceId, scope.scopeKey),
              previous: sourceLayoutWitness.current,
              remember: witness => {
                if (useWorkspaceStore.getState().workspaceId === activeWorkspaceId && !scope.scopeInvalidatedSignal.aborted)
                  sourceLayoutWitness.current = witness
              }
            } : undefined,
            client: tldwClient,
            workspaceId: activeWorkspaceId,
            workspaceName,
            studyMaterialsPolicy,
            sources: sourcesToReconcile,
            selectedSourceIds,
            isCurrent: () =>
              !cancelled &&
              currentWorkspaceViewRef.current === workspaceView &&
              requestSeq === workspaceServerReconcileRequestSeqRef.current,
            onWorkspaceReady: workspace => {
              // Advance only on our own acknowledgement, never rebase an edit
              // onto a newer version returned by an unrelated source read.
              if (scope && restored && !scope.scopeInvalidatedSignal.aborted &&
                  workspace.id === activeWorkspaceId && (rename ||
                    (!edit.witness && workspace.name === workspaceName))) {
                if (rename && serverWorkspace && workspace.version > rename.version) {
                  const update = acknowledgeWorkspaceRename(
                    useWorkspaceStore.getState(), serverWorkspace, rename, workspace
                  )
                  if (!update) throw new Error("Workspace changed during rename.")
                  useWorkspaceStore.setState(update)
                }
                edit.witness = {
                  workspaceId: activeWorkspaceId, scopeKey: scope.scopeKey,
                  version: workspace.version, name: workspace.name
                }
                if (rename && edit.pending === workspaceName) edit.pending = null
              }
              if (
                !cancelled &&
                requestSeq === workspaceServerReconcileRequestSeqRef.current
              ) {
                setServerWorkspaceIdentity(activeWorkspaceId)
              }
            }
          })
          if (
            cancelled ||
            requestSeq !== workspaceServerReconcileRequestSeqRef.current
          ) {
            return
          }
          if (reconcileResult.errors.length === 0 && reconcileResult.workspaceReady) {
            workspaceServerReconcileSignatureRef.current = reconcileSignature
            // The initial context can arrive before source rows and selection are saved.
            if (
              statusGuardrailsEnabled &&
              (reconcileResult.sourceSelectionChanged || priorWrite !== undefined)
            ) {
              setWorkspaceSourceReconcileVersion((version) => version + 1)
            }
            return
          }
          if (scope && reconcileResult.errors.length) {
            message.warning(renaming && !reconcileResult.workspaceReady
              ? "Workspace rename could not be saved. Reopen the workspace and check your changes."
              : "Workspace sources could not be saved. Reopen the workspace and check your changes.")
          }
          if (statusGuardrailsEnabled) {
            setWorkspaceStatusProjectionError("Workspace server sync unavailable")
            if (!reconcileResult.workspaceReady) {
              setWorkspaceStatusProjectionLoading(false)
            }
          }
        } finally {
          scope?.release()
        }
      })
      .catch(() => {
        if (renaming && !cancelled && requestSeq === workspaceServerReconcileRequestSeqRef.current)
          message.warning("Workspace rename could not be saved. Reopen the workspace and check your changes.")
        if (
          !cancelled &&
          requestSeq === workspaceServerReconcileRequestSeqRef.current &&
          statusGuardrailsEnabled
        ) {
          setWorkspaceStatusProjectionError("Workspace server sync unavailable")
          setWorkspaceStatusProjectionLoading(false)
        }
      })
    queueMap.set(activeWorkspaceId, pending)
    void pending.finally(() => {
      if (queueMap.get(activeWorkspaceId) === pending) {
        queueMap.delete(activeWorkspaceId)
      }
    })

    return () => {
      cancelled = true
      workspaceServerReconcileRequestSeqRef.current += 1
    }
  }, [
    canReconcileWorkspaceServer,
    isOwnedWorkspace,
    workspaceView,
    isStoreHydrated,
    selectedSourceIds,
    statusGuardrailsEnabled,
    workspaceId,
    workspaceName,
    serverWorkspace,
    studyMaterialsPolicy,
    workspaceServerSelectedSourceSignature,
    workspaceServerSourceSignature
  ])
  const activeFolderSourceIds = React.useMemo(
    () =>
      activeFolderId
        ? new Set(collectDescendantSourceIds(organizationIndex, activeFolderId))
        : null,
    [activeFolderId, organizationIndex]
  )
  const searchedSources = React.useMemo(() => {
    const scopedSources = activeFolderSourceIds
      ? sources.filter((source) => activeFolderSourceIds.has(source.id))
      : sources
    if (!sourceSearchQuery?.trim()) return scopedSources
    const query = sourceSearchQuery.toLowerCase()
    return scopedSources.filter((source) =>
      source.title.toLowerCase().includes(query)
    )
  }, [activeFolderSourceIds, sourceSearchQuery, sources])
  const filteredSources = React.useMemo(
    () =>
      applySourceSort(
        applyAdvancedSourceFilters(searchedSources, sourceListViewState),
        sourceListViewState.sort
      ),
    [searchedSources, sourceListViewState]
  )
  const effectiveSelectedSourceEntries = React.useMemo(() => {
    const selectedSourceIdSet = new Set(selectedSourceIds || [])
    const selectedFolderIdSet = new Set(selectedSourceFolderIds || [])
    const effectiveSelectedIds = new Set<string>()

    for (const source of sources) {
      if (selectedSourceIdSet.has(source.id)) {
        effectiveSelectedIds.add(source.id)
      }
    }

    for (const folderId of selectedFolderIdSet) {
      for (const sourceId of collectDescendantSourceIds(organizationIndex, folderId)) {
        effectiveSelectedIds.add(sourceId)
      }
    }

    return sources.filter((source) => effectiveSelectedIds.has(source.id))
  }, [
    organizationIndex,
    selectedSourceFolderIds,
    selectedSourceIds,
    sources
  ])
  // Once a user clears a selection, an old implicit-all response must not restore it.
  const selectedInView = React.useRef<typeof workspaceView | null>(null)
  React.useLayoutEffect(() => {
    if (selectedSourceIds.length || selectedSourceFolderIds?.length) selectedInView.current = workspaceView
  }, [selectedSourceIds, selectedSourceFolderIds, workspaceView])
  const vectorSearch = React.useMemo(() => {
    if (workspaceSourceStatus?.view !== workspaceView) return undefined
    const explicit = workspaceSourceStatus.selectionExplicit ??
      ownedWorkspaceBundle?.workspace.source_selection_explicit ??
      serverWorkspace?.metadata.source_selection_explicit ??
      (workspaceSourceStatus.summary?.vector_search?.selected === 0)
    const implicitAll = !explicit && !selectedSourceIds.length && !selectedSourceFolderIds?.length &&
      selectedInView.current !== workspaceView
    const selection = implicitAll ? sources : effectiveSelectedSourceEntries
    const missing = new Set(selectedSourceIds)
    for (const source of selection) missing.delete(source.id)
    const summary = selectedWorkspaceVectorSummary(
      workspaceSourceStatus.summary?.vector_search,
      workspaceSourceStatus.matches,
      selection,
      !missing.size && !selection.some(source => workspaceSourceStatus.changedSources?.has(source.id))
    )
    if (!summary || !missing.size) return summary
    return { ...summary, selected: summary.selected + missing.size, availability: "unsupported" as const }
  }, [workspaceSourceStatus, ownedWorkspaceBundle, serverWorkspace, effectiveSelectedSourceEntries,
    workspaceView, sources, selectedSourceIds, selectedSourceFolderIds])
  const readyEffectiveSelectedSourceEntries = React.useMemo(
    () =>
      effectiveSelectedSourceEntries.filter((source) =>
        organizationIndex.readySourceIds.has(source.id)
      ),
    [effectiveSelectedSourceEntries, organizationIndex.readySourceIds]
  )
  const readyEffectiveSelectedSourceIdSet = React.useMemo(
    () => new Set(readyEffectiveSelectedSourceEntries.map((source) => source.id)),
    [readyEffectiveSelectedSourceEntries]
  )
  const visibleReadySelectedCount = React.useMemo(
    () =>
      filteredSources.filter((source) =>
        readyEffectiveSelectedSourceIdSet.has(source.id)
      ).length,
    [filteredSources, readyEffectiveSelectedSourceIdSet]
  )
  const hiddenSelectedCount = Math.max(
    0,
    readyEffectiveSelectedSourceEntries.length - visibleReadySelectedCount
  )
  const ineligibleSelectedCount = Math.max(
    0,
    effectiveSelectedSourceEntries.length -
      readyEffectiveSelectedSourceEntries.length
  )

  const PANE_WIDTHS_STORAGE_KEY = "tldw:research-workspace:pane-widths:v1"
  const [leftPaneWidth, setLeftPaneWidthState] = React.useState<number>(() => {
    if (typeof window === "undefined") return DEFAULT_LEFT_WIDTH
    try {
      const saved = JSON.parse(window.localStorage.getItem(PANE_WIDTHS_STORAGE_KEY) || "{}")
      if (typeof saved?.left === "number" && Number.isFinite(saved.left)) {
        return Math.max(220, Math.min(440, Math.round(saved.left)))
      }
    } catch {
      // ignore invalid stored widths
    }
    return DEFAULT_LEFT_WIDTH
  })
  const [rightPaneWidth, setRightPaneWidthState] = React.useState<number>(() => {
    if (typeof window === "undefined") return DEFAULT_RIGHT_WIDTH
    try {
      const saved = JSON.parse(window.localStorage.getItem(PANE_WIDTHS_STORAGE_KEY) || "{}")
      if (typeof saved?.right === "number" && Number.isFinite(saved.right)) {
        return Math.max(260, Math.min(480, Math.round(saved.right)))
      }
    } catch {
      // ignore invalid stored widths
    }
    return DEFAULT_RIGHT_WIDTH
  })
  const setLeftPaneWidth = React.useCallback((next: number) => {
    const viewportWidth = typeof window !== "undefined" ? window.innerWidth : 1440
    const maxSafe = Math.max(220, Math.min(440, viewportWidth - rightPaneWidth - 380))
    const clamped = Math.max(220, Math.min(maxSafe, Math.round(next)))
    setLeftPaneWidthState(clamped)
    try {
      const existing = JSON.parse(window.localStorage.getItem(PANE_WIDTHS_STORAGE_KEY) || "{}")
      window.localStorage.setItem(PANE_WIDTHS_STORAGE_KEY, JSON.stringify({ ...existing, left: clamped }))
    } catch {
      // ignore persistence errors
    }
  }, [rightPaneWidth])
  const setRightPaneWidth = React.useCallback((next: number) => {
    const viewportWidth = typeof window !== "undefined" ? window.innerWidth : 1440
    const maxSafe = Math.max(260, Math.min(480, viewportWidth - leftPaneWidth - 380))
    const clamped = Math.max(260, Math.min(maxSafe, Math.round(next)))
    setRightPaneWidthState(clamped)
    try {
      const existing = JSON.parse(window.localStorage.getItem(PANE_WIDTHS_STORAGE_KEY) || "{}")
      window.localStorage.setItem(PANE_WIDTHS_STORAGE_KEY, JSON.stringify({ ...existing, right: clamped }))
    } catch {
      // ignore persistence errors
    }
  }, [leftPaneWidth])

  const leftPaneOpen = !leftPaneCollapsed
  const rightPaneOpen = !rightPaneCollapsed
  const desktopChatContentWidthMode: "comfortable" | "expanded" | "full" =
    leftPaneOpen && rightPaneOpen
      ? "comfortable"
      : leftPaneOpen || rightPaneOpen
        ? "expanded"
        : "full"

  const workspaceChatMessages = React.useMemo(
    () =>
      !isOwnedWorkspace && workspaceId
        ? workspaceChatSessions[workspaceId]?.messages || []
        : [],
    [isOwnedWorkspace, workspaceChatSessions, workspaceId]
  )
  const activeWorkspaceSearchNotes = React.useMemo(
    () =>
      isOwnedWorkspace
        ? (ownedWorkspaceReady ? ownedWorkspaceBundle?.notes || [] : []).map(
            (note) => ({
              id: note.id,
              title: note.title,
              content: note.content,
              keywords: extractNoteKeywords(note),
              isDraft: false
            })
          )
        : workspaceSearchNotes,
    [
      isOwnedWorkspace,
      ownedWorkspaceReady,
      ownedWorkspaceBundle,
      workspaceSearchNotes
    ]
  )

  const globalSearchResults = React.useMemo(
    () =>
      buildWorkspaceGlobalSearchResults({
        query: globalSearchQuery,
        sources,
        chatMessages: workspaceChatMessages,
        currentNote,
        workspaceNotes: activeWorkspaceSearchNotes
      }),
    [
      currentNote,
      globalSearchQuery,
      sources,
      workspaceChatMessages,
      activeWorkspaceSearchNotes
    ]
  )

  const processingSources = React.useMemo(
    () => sources.filter(isWorkspaceSourceActive),
    [sources]
  )
  // WP-42: the consolidated poller reads the latest ticks and processing set
  // through refs so neither restarting itself nor re-rendering the workspace
  // disturbs the polling effect.
  const workspaceStatusTickRef = React.useRef<((force?: boolean) =>
    Promise<ReturnType<typeof matchWorkspaceSourceStatuses> | undefined>) | null>(null)
  const processingSourceTickRef = React.useRef<(() => void) | null>(null)
  const processingSourcesRef = React.useRef(processingSources)
  React.useEffect(() => {
    processingSourcesRef.current = processingSources
  }, [processingSources])
  // WP-42 follow-up: an in-flight migration is workspace activity too — the
  // status projection should keep refreshing while the migration promise is
  // pending (stage3 pins this; idle workspaces with the migration already
  // settled still poll zero).
  const workspaceMigrationLoadingRef = React.useRef(workspaceMigrationLoading)
  React.useEffect(() => {
    workspaceMigrationLoadingRef.current = workspaceMigrationLoading
  }, [workspaceMigrationLoading])
  const activeWorkspaceOperations = React.useMemo(() => {
    const operations: string[] = []

    if (processingSources.length > 0) {
      operations.push(
        `${t("playground:workspace.activityProcessing", "Processing")} ${
          processingSources.length
        } ${t("playground:workspace.activitySource", "source")}${
          processingSources.length === 1 ? "" : "s"
        }`
      )
    }

    if (isGeneratingOutput) {
      const rawType =
        typeof generatingOutputType === "string" ? generatingOutputType.trim() : ""
      const readableType =
        rawType.length > 0
          ? rawType.replace(/_/g, " ")
          : t("playground:workspace.activityOutput", "output")
      operations.push(
        `${t("playground:workspace.activityGenerating", "Generating")} ${readableType}`
      )
    }

    return operations
  }, [generatingOutputType, isGeneratingOutput, processingSources.length, t])

  const workspaceContextStatus = React.useMemo(() => {
    if (!workspaceStatusProjectionError) return null
    return {
      label: t("playground:workspace.workspaceDegraded", "Workspace degraded"),
      detail: workspaceStatusProjectionError,
      severity: "warning" as const
    }
  }, [t, workspaceStatusProjectionError])

  const workspaceMigrationStatusMessages = React.useMemo(() => {
    if (!statusGuardrailsEnabled) return []
    if (workspaceMigrationLoading) {
      return ["Checking local workspace data"]
    }
    if (!workspaceMigrationResult) return []

    if (workspaceMigrationResult.status === "finalized_not_delete_eligible") {
      return [
        "Legacy workspace data found",
        "Server receipt saved",
        "Local data retained",
        "Automatic local cleanup is disabled"
      ]
    }

    if (workspaceMigrationResult.status === "blocked") {
      return [
        "Legacy workspace data found",
        ...(workspaceMigrationResult.serverMigration
          ? ["Server receipt saved"]
          : []),
        "Local data retained",
        "Automatic local cleanup is disabled"
      ]
    }

    if (workspaceMigrationResult.status === "failed") {
      return [
        "Legacy workspace data found",
        workspaceMigrationResult.deletedSurfaceIds.length > 0
          ? "Migration failed after local deletion began"
          : "Migration failed before local deletion",
        workspaceMigrationResult.message
      ]
    }

    if (workspaceMigrationResult.status === "deleted") {
      return ["Legacy workspace data moved"]
    }

    return []
  }, [
    statusGuardrailsEnabled,
    workspaceMigrationLoading,
    workspaceMigrationResult
  ])

  const workspaceMigrationStatusAction = React.useMemo(() => {
    if (
      !statusGuardrailsEnabled ||
      !workspaceMigrationResult ||
      workspaceMigrationStatusMessages.length === 0
    ) {
      return undefined
    }
    return {
      label: t("playground:workspace.details", "Details"),
      ariaLabel: t(
        "playground:workspace.reviewMigrationRecoveryDetails",
        "Review migration recovery details"
      ),
      onClick: () => setWorkspaceMigrationDetailsOpen(true)
    }
  }, [
    statusGuardrailsEnabled,
    t,
    workspaceMigrationResult,
    workspaceMigrationStatusMessages.length
  ])

  useEffect(() => {
    if (!statusGuardrailsEnabled) {
      lastStatusViewSignatureRef.current = null
      return
    }
    if (activeWorkspaceOperations.length === 0) {
      lastStatusViewSignatureRef.current = null
      return
    }

    const signature = activeWorkspaceOperations.join("|")
    if (lastStatusViewSignatureRef.current === signature) {
      return
    }
    lastStatusViewSignatureRef.current = signature

    void trackResearchWorkspaceTelemetry({
      type: "status_viewed",
      workspace_id: workspaceId || null,
      operations_count: activeWorkspaceOperations.length,
      status: signature
    })
  }, [activeWorkspaceOperations, statusGuardrailsEnabled, workspaceId])

  const workspaceMigrationReady =
    workspaceStatusProjectionRef.current.workspaceId ===
      workspaceId &&
    workspaceStatusProjectionRef.current.fallbackReady;

  useEffect(() => {
    if (isOwnedWorkspace || !statusGuardrailsEnabled) {
      workspaceMigrationSignatureRef.current = null
      setWorkspaceMigrationLoading(false)
      setWorkspaceMigrationResult(null)
      return
    }
    if (!isStoreHydrated || !workspaceId || !workspaceMigrationReady) return
    if (typeof window === "undefined") return

    if (
      getResearchWorkspaceMigrationEligibility(workspaceId, serverWorkspace) !==
        "legacy" ||
      wasWorkspaceFreshlyInitializedInRuntime(workspaceId)
    ) {
      workspaceMigrationSignatureRef.current = null
      setWorkspaceMigrationLoading(false)
      setWorkspaceMigrationResult(null)
      return
    }

    const discoveredLocalStorageKeys =
      initialWorkspaceMigrationLocalStorageKeysRef.current ??
      collectResearchWorkspaceLegacyLocalStorageKeys()
    const discoveredIndexedDbStores =
      collectResearchWorkspaceLegacyIndexedDbStores(discoveredLocalStorageKeys)
    const hasLegacyContent = discoveredLocalStorageKeys.some(
      (key) =>
        key === WORKSPACE_STORAGE_KEY ||
        key.startsWith(WORKSPACE_STORAGE_SPLIT_KEY_PREFIX)
    )

    if (!hasLegacyContent) {
      workspaceMigrationSignatureRef.current = null
      setWorkspaceMigrationLoading(false)
      setWorkspaceMigrationResult(null)
      return
    }

    const indexedDbSignature = discoveredIndexedDbStores
      .map((store) => `${store.databaseName}:${store.storeName}`)
      .sort()
      .join("|")
    const signature = [
      workspaceId,
      discoveredLocalStorageKeys.join("|"),
      indexedDbSignature,
      workspaceMigrationRetryNonce.toString()
    ].join("::")
    if (workspaceMigrationSignatureRef.current === signature) return;
    workspaceMigrationSignatureRef.current = signature

    let mounted = true;
    let retired = false;
    const isCurrent = () =>
      mounted &&
      !retired &&
      useWorkspaceStore.getState().workspaceId === workspaceId;
    const retire = () => {
      if (!mounted || retired) return;
      retired = true;
      if (workspaceMigrationSignatureRef.current === signature)
        workspaceMigrationSignatureRef.current = null;
      setWorkspaceMigrationLoading(false);
      setWorkspaceMigrationResult(null);
    };
    const releaseAccount = watchChatAccountChanges((invalidated) => {
      if (invalidated) retire();
    });
    const migrationInput = {
      targetWorkspaceId: workspaceId,
      targetWorkspaceName: workspaceName || "Research Workspace",
      serverWorkspace,
      isCurrent,
      getCurrentWorkspace: () => {
        const current = useWorkspaceStore.getState();
        return { workspaceId: current.workspaceId, serverWorkspace: current.serverWorkspace };
      },
      subscribeToWorkspaceChanges: (listener) => useWorkspaceStore.subscribe(listener),
      discoveredLocalStorageKeys,
      discoveredIndexedDbStores,
      readLocalStorageValue: async (key) => window.localStorage.getItem(key),
      api: {
        createWorkspaceMigration: tldwClient.createWorkspaceMigration,
        putWorkspaceMigrationChunk: tldwClient.putWorkspaceMigrationChunk,
        finalizeWorkspaceMigration: tldwClient.finalizeWorkspaceMigration,
        getWorkspaceMigration: tldwClient.getWorkspaceMigration,
      },
    } satisfies ResearchWorkspaceMigrationRunInput;
    const releaseWorkspace = useWorkspaceStore.subscribe(() => {
      const current = migrationInput.getCurrentWorkspace();
      if (current.workspaceId !== workspaceId ||
          getResearchWorkspaceMigrationEligibility(workspaceId, current.serverWorkspace) !== "legacy") retire();
    });
    setWorkspaceMigrationLoading(true);
    const migrationPromise = (async () => {
      // Capture after initial source hydration and its queued durable writes settle.
      await flushWorkspacePersistence();
      if (!isCurrent()) return null;
      const currentKeys = [
        ...new Set([
          ...discoveredLocalStorageKeys,
          ...collectResearchWorkspaceLegacyLocalStorageKeys(),
        ]),
      ].sort();
      const currentStores =
        collectResearchWorkspaceLegacyIndexedDbStores(currentKeys);
      for (const store of discoveredIndexedDbStores) {
        if (
          !currentStores.some(
            (current) =>
              current.databaseName === store.databaseName &&
              current.storeName === store.storeName,
          )
        )
          currentStores.push(store);
      }
      return runResearchWorkspaceMigration({
        ...migrationInput,
        discoveredLocalStorageKeys: currentKeys,
        discoveredIndexedDbStores: currentStores,
      });
    })();

    void migrationPromise
      .then((result) => {
        if (!isCurrent() || !result) return;
        setWorkspaceMigrationResult(result)
      })
      .catch((error) => {
        if (!isCurrent()) return;
        setWorkspaceMigrationResult({
          status: "failed",
          migrationId: null,
          manifestHash: null,
          serverMigration: null,
          localDeletionEligibility: null,
          deletedSurfaceIds: [],
          message:
            "Research Workspace migration stopped. Review local data before retrying cleanup.",
          error,
        });
      })
      .finally(() => {
        releaseAccount();
        releaseWorkspace();
        if (mounted && !retired) {
          setWorkspaceMigrationLoading(false);
        }
      })

    return () => {
      mounted = false;
      retired = true;
      releaseAccount();
      releaseWorkspace();
      if (workspaceMigrationSignatureRef.current === signature)
        workspaceMigrationSignatureRef.current = null;
    }
  }, [
    isOwnedWorkspace,
    workspaceView,
    isStoreHydrated,
    serverWorkspace,
    statusGuardrailsEnabled,
    workspaceId,
    workspaceMigrationRetryNonce,
    workspaceMigrationReady,
    workspaceName
  ])

  const vectorRefreshFailure = t("playground:sources.vectorAction.reload",
    "Could not refresh the index status. Reload the workspace before trying again.")
  const projectSource = React.useCallback((local: WorkspaceSource, source: WorkspaceSourceStatusApiResponse) => {
    // A status projection cannot validate an immutable capture pin.
    const reason = local.statusDetails?.statusReason
    if (local.status === "error" && (reason === "capture_unavailable" ||
      (local.webCapture && reason === "capture_head_changed"))) return
    const projected = normalizeWorkspaceSourceStatus(source)
    setSourceStatusById(local.id, projected.status, projected.statusMessage,
      projected.readiness, projected.statusDetails)
  }, [setSourceStatusById])

  useEffect(() => {
    if (!statusGuardrailsEnabled) {
      workspaceStatusRequestSeqRef.current += 1
      workspaceStatusInFlightRef.current = false
      workspaceStatusProjectionRef.current = {
        workspaceId: null,
        fallbackReady: false
      }
      setWorkspaceSourceStatus(null)
      setWorkspaceCapabilities(null)
      setWorkspaceStatusProjectionError(null)
      setWorkspaceStatusProjectionLoading(false)
      return
    }
    if (
      !isStoreHydrated ||
      !workspaceId ||
      !workspaceServerReady
    ) {
      workspaceStatusRequestSeqRef.current += 1
      workspaceStatusInFlightRef.current = false
      workspaceStatusProjectionRef.current = {
        workspaceId: null,
        fallbackReady: false
      }
      setWorkspaceSourceStatus(null)
      setWorkspaceCapabilities(null)
      setWorkspaceStatusProjectionError(null)
      setWorkspaceStatusProjectionLoading(false)
      return
    }
    const hasWorkspaceContextApi =
      typeof tldwClient.getWorkspaceContext === "function"
    const hasLegacyWorkspaceStatusApis =
      typeof tldwClient.getWorkspaceSourcesStatus === "function" &&
      typeof tldwClient.getWorkspaceCapabilities === "function"
    if (!hasWorkspaceContextApi && !hasLegacyWorkspaceStatusApis) {
      workspaceStatusRequestSeqRef.current += 1
      workspaceStatusInFlightRef.current = false
      workspaceStatusProjectionRef.current = {
        workspaceId,
        fallbackReady: true
      }
      setWorkspaceStatusProjectionReadyVersion((version) => version + 1)
      setWorkspaceSourceStatus(null)
      setWorkspaceCapabilities(null)
      setWorkspaceStatusProjectionError("Status API unavailable")
      setWorkspaceStatusProjectionLoading(false)
      return
    }

    let cancelled = false
    const activeWorkspaceId = workspaceId
    if (
      workspaceStatusProjectionRef.current.workspaceId !==
      activeWorkspaceId
    ) {
      workspaceStatusProjectionRef.current = {
        workspaceId: activeWorkspaceId,
        fallbackReady: false
      }
    }
    workspaceStatusRequestSeqRef.current += 1
    workspaceStatusInFlightRef.current = false
    setWorkspaceCapabilities(null)
    setWorkspaceStatusProjectionError(null)
    setWorkspaceStatusProjectionLoading(true)

    const applySourceStatusProjection = (
      sourceStatus: WorkspaceSourceStatusListResponse,
      statusProjectionErrors: string[],
      selectionExplicit?: boolean
    ) => {
      if (sourceStatus.workspace_id === activeWorkspaceId) {
        const current = useWorkspaceStore.getState()
        if (current.workspaceId !== activeWorkspaceId) return
        const matches = matchWorkspaceSourceStatuses(
          sourceStatus, current.sources, !isOwnedWorkspace && !current.serverWorkspace
        )
        setWorkspaceSourceStatus({
          view: workspaceView, summary: sourceStatus.summary, matches, selectionExplicit,
          userId: statusConnection.current?.options?.requestScope?.userId
        })
        for (const local of current.sources) {
          const source = matches.get(local.id)
          if (source) projectSource(local, source)
        }
        workspaceStatusProjectionRef.current = {
          workspaceId: activeWorkspaceId,
          fallbackReady: true,
          matches
        }
        setWorkspaceStatusProjectionReadyVersion((version) => version + 1)
        return matches
      }
      statusProjectionErrors.push("Source status response did not match active workspace")
    }

    const refreshWorkspaceStatusProjection = async (force = false) => {
      if (cancelled || currentWorkspaceViewRef.current !== workspaceView || retiredStatusView.current === workspaceView) return
      if (!force && workspaceStatusInFlightRef.current) return
      workspaceStatusInFlightRef.current = true
      const requestSeq = ++workspaceStatusRequestSeqRef.current
      setWorkspaceStatusProjectionLoading(true)
      try {
        const statusProjectionErrors: string[] = []
        let refreshed: ReturnType<typeof matchWorkspaceSourceStatuses> | undefined
        // Bind once per view, not once per poll or recovery attempt.
        const connection = statusConnection.current
        if (!connection || connection.controller.signal.aborted) return
        if (isAccountBound && !connection.options) {
          const snapshot = await loadServicePromptSnapshot([], { signal: connection.controller.signal })
          if (cancelled || connection.controller.signal.aborted || requestSeq !== workspaceStatusRequestSeqRef.current) {
            snapshot.release()
            return
          }
          const { config, userId } = snapshot.requestScope
          let principal = userId
          // The installed scope key names the server, organization and account that opened the workspace.
          let ownsView = snapshot.scopeKey === workspaceScopeKey
          if (activeWorkspaceOrigin?.kind === "server-owned") {
            const owner = activeWorkspaceOrigin.scope
            const transport = resolveBrowserRequestTransport({ config, path: "/" })
            const serverBase = transport.kind === "same-origin" ? window.location.origin : normalizeHttpBase(config.serverUrl)
            const cookieSession = isCookieSessionBrowserTransport({
              ...config, transportMode: transport.mode, transportKind: transport.kind, pageOrigin: window.location.origin
            })
            const organizationId = cookieSession || config.orgId == null ? null : String(config.orgId)
            // Single-user snapshots identify the credential, not the profile ID verified at opening.
            principal = userId === null && config.authMode === "single-user" ? owner.principalId : userId
            ownsView = String(principal) === owner.principalId && serverBase === owner.serverBase &&
              organizationId === (owner.organizationId ?? null)
          }
          if (snapshot.scopeInvalidatedSignal.aborted || snapshot.scopeSignal.aborted || (isOwnedWorkspace && !ownsView)) {
            snapshot.release()
            retireStatusView()
            return
          }
          if (ownsView) {
            connection.options = { requestScope: { config, userId: principal }, signal: snapshot.scopeSignal }
            snapshot.scopeInvalidatedSignal.addEventListener("abort", retireStatusView)
            connection.release = () => {
              snapshot.scopeInvalidatedSignal.removeEventListener("abort", retireStatusView)
              snapshot.release()
            }
          } else {
            // A changed address or API key outdates the stored key for good. Keep plain status;
            // without a request scope this view has no user and can never send a command.
            snapshot.release()
            connection.options = {}
          }
        }
        const args: [string, ScopedRequestOptions?] = connection.options?.requestScope
          ? [activeWorkspaceId, connection.options] : [activeWorkspaceId]
        if (hasWorkspaceContextApi) {
          const workspaceContext = await tldwClient.getWorkspaceContext(...args)
          if (
            cancelled ||
            currentWorkspaceViewRef.current !== workspaceView ||
            requestSeq !== workspaceStatusRequestSeqRef.current
          ) {
            return
          }
          if (workspaceContext.workspace_id === activeWorkspaceId) {
            refreshed = applySourceStatusProjection(
              {
                workspace_id: workspaceContext.workspace_id,
                sources: workspaceContext.sources?.items || [],
                summary:
                  workspaceContext.sources?.summary || {
                    total: 0,
                    selected: 0,
                    queryable: 0,
                    partially_queryable: 0,
                    processing: 0,
                    failed: 0,
                    missing: 0
                  }
              },
              statusProjectionErrors,
              workspaceContext.workspace?.source_selection_explicit
            )
            if (workspaceContext.capabilities?.workspace_id === activeWorkspaceId) {
              setWorkspaceCapabilities(workspaceContext.capabilities)
            } else {
              statusProjectionErrors.push(
                "Capabilities response did not match active workspace"
              )
            }
            for (const partialError of workspaceContext.partial_errors || []) {
              if (partialError?.message) {
                statusProjectionErrors.push(partialError.message)
              }
            }
          } else {
            statusProjectionErrors.push("Workspace context response did not match active workspace")
          }
          setWorkspaceStatusProjectionError(
            statusProjectionErrors.length > 0 ? statusProjectionErrors.join("; ") : null
          )
          return refreshed
        }

        const [sourceStatusResult, capabilitiesResult] = await Promise.allSettled([
          tldwClient.getWorkspaceSourcesStatus(...args),
          tldwClient.getWorkspaceCapabilities(...args)
        ])
        if (
          cancelled ||
          currentWorkspaceViewRef.current !== workspaceView ||
          requestSeq !== workspaceStatusRequestSeqRef.current
        ) {
          return
        }

        if ([sourceStatusResult, capabilitiesResult].some(result =>
          result.status === "rejected" && isRequestConfigScopeChangedError(result.reason))) {
          retireStatusView()
          return
        }
        if (sourceStatusResult.status === "fulfilled") {
          const sourceStatus = sourceStatusResult.value
          refreshed = applySourceStatusProjection(sourceStatus, statusProjectionErrors)
        } else {
          if (
            workspaceStatusProjectionRef.current.workspaceId ===
            activeWorkspaceId
          ) {
            workspaceStatusProjectionRef.current = {
              ...workspaceStatusProjectionRef.current,
              fallbackReady: true
            }
            setWorkspaceStatusProjectionReadyVersion((version) => version + 1)
          }
          statusProjectionErrors.push(force ? vectorRefreshFailure : describeWorkspaceStatusProjectionError(sourceStatusResult.reason))
        }

        if (capabilitiesResult.status === "fulfilled") {
          const capabilities = capabilitiesResult.value
          if (capabilities.workspace_id === activeWorkspaceId) {
            setWorkspaceCapabilities(capabilities)
          } else {
            statusProjectionErrors.push("Capabilities response did not match active workspace")
          }
        } else {
          statusProjectionErrors.push(force ? vectorRefreshFailure : describeWorkspaceStatusProjectionError(capabilitiesResult.reason))
        }

        setWorkspaceStatusProjectionError(
          statusProjectionErrors.length > 0 ? statusProjectionErrors.join("; ") : null
        )
        return refreshed
      } catch (error) {
        if (
          cancelled ||
          currentWorkspaceViewRef.current !== workspaceView ||
          requestSeq !== workspaceStatusRequestSeqRef.current
        ) {
          return
        }
        if (isRequestConfigScopeChangedError(error)) {
          retireStatusView()
          return
        }
        setWorkspaceStatusProjectionError(force ? vectorRefreshFailure : describeWorkspaceStatusProjectionError(error))
      } finally {
        if (
          !cancelled &&
          currentWorkspaceViewRef.current === workspaceView &&
          requestSeq === workspaceStatusRequestSeqRef.current
        ) {
          setWorkspaceStatusProjectionLoading(false)
          workspaceStatusInFlightRef.current = false
        }
      }
    }

    void refreshWorkspaceStatusProjection()
    // WP-42: no private interval here — the consolidated scheduler below
    // drives this tick while sources are processing and the page is visible.
    workspaceStatusTickRef.current = refreshWorkspaceStatusProjection
    const resume = () => {
      if (document.visibilityState !== "hidden") void refreshWorkspaceStatusProjection()
    }
    if (isAccountBound) {
      document.addEventListener("visibilitychange", resume)
      window.addEventListener("online", resume)
    }
    return () => {
      document.removeEventListener("visibilitychange", resume)
      window.removeEventListener("online", resume)
      cancelled = true
      workspaceStatusRequestSeqRef.current += 1
      workspaceStatusInFlightRef.current = false
      workspaceStatusTickRef.current = null
    }
  }, [
    isStoreHydrated,
    isOwnedWorkspace,
    isAccountBound,
    workspaceScopeKey,
    workspaceServerReady,
    workspaceView,
    activeWorkspaceOrigin,
    retireStatusView,
    projectSource,
    vectorRefreshFailure,
    statusGuardrailsEnabled,
    selectedSourceIds,
    workspaceId,
    workspaceName,
    workspaceSourceReconcileVersion,
    workspaceServerSelectedSourceSignature,
    workspaceServerSourceSignature
  ])

  const pendingVectorCommands = React.useRef(new Map<string, typeof workspaceView>())
  const vectorCommands = React.useMemo(() => {
    if (!statusGuardrailsEnabled || !workspaceServerReady || !workspaceId ||
      workspaceSourceStatus?.view !== workspaceView ||
      typeof tldwClient.submitWorkspaceVectorCommand !== "function") return
    // Only a bound view has a user; null means the scope could not verify one.
    if (workspaceSourceStatus.userId == null) return
    const expectedUserId = String(workspaceSourceStatus.userId)

    const currentSource = (source: WorkspaceSource) => {
      const state = useWorkspaceStore.getState()
      if (!isMountedRef.current || currentWorkspaceViewRef.current !== workspaceView ||
        retiredStatusView.current === workspaceView || state.workspaceId !== workspaceId ||
        state.activeWorkspaceOrigin !== activeWorkspaceOrigin || state.ownedWorkspaceAttempt ||
        (isOwnedWorkspace ? state.ownedWorkspaceBundle?.workspace.id !== workspaceId
          : state.serverWorkspace?.scopeKey !== workspaceScopeKey)) return
      return state.sources.find(item => item.id === source.id && item.mediaId === source.mediaId)
    }
    const isCurrent = (source: WorkspaceSource) => {
      // React can commit the store's new source before this page's own state. The ref moves with
      // the store, so an open dialog is not torn down, and its result lost, in between.
      const row = workspaceStatusProjectionRef.current.matches?.get(source.id)
      return row?.id === source.id && row.media_id === source.mediaId && !!row.vector_index &&
        row.vector_index.offer_revision === source.statusDetails?.vectorIndex?.offer_revision
    }
    const submit = async (source: WorkspaceSource, command: VectorIndexCommand) => {
      const { id, mediaId } = source
      const offer = workspaceStatusProjectionRef.current.matches?.get(id)
      const options = statusConnection.current?.options
      const pending = pendingVectorCommands.current
      if (!currentSource(source) || !options?.requestScope || options.signal?.aborted ||
        workspaceStatusProjectionRef.current.unconfirmed?.has(id) ||
        offer?.id !== id || offer.media_id !== mediaId ||
        offer.vector_index?.action !== command.action || offer.vector_index.offer_revision !== command.offer_revision ||
        pending.get(id) === workspaceView) throw new Error("refresh_failed")

      // Fence reads started before admission, including a poll already in flight.
      pending.set(id, workspaceView)
      workspaceStatusRequestSeqRef.current += 1
      workspaceStatusInFlightRef.current = false
      try {
        const { source: row } = await tldwClient.submitWorkspaceVectorCommand(
          workspaceId, id, command, expectedUserId, options
        )
        const local = currentSource(source)
        if (!local || row.workspace_id !== workspaceId || row.id !== id || row.media_id !== mediaId) {
          throw new Error("refresh_failed")
        }
        const projection = workspaceStatusProjectionRef.current
        const matches = new Map(projection.matches)
        matches.set(id, row)
        workspaceStatusProjectionRef.current = { ...projection, matches }
        setWorkspaceSourceStatus(previous => previous?.view === workspaceView ? {
          ...previous, matches, changedSources: new Set(previous.changedSources).add(id)
        } : previous)
        projectSource(local, row)
        void workspaceStatusTickRef.current?.(true)
      } catch (error) {
        if (isRequestConfigScopeChangedError(error)) {
          retireStatusView()
          throw new Error("refresh_failed")
        }
        // A lost response may have admitted work. Only a fresh, exact read permits replay.
        if (!currentSource(source)) throw new Error("refresh_failed")
        const refreshed = await workspaceStatusTickRef.current?.(true)
        const row = refreshed?.get(id)
        if (!currentSource(source)) throw new Error("refresh_failed")
        if (row?.media_id !== mediaId || !row.vector_index) {
          // An ended session admits nothing and also fails this read, so nothing is left uncertain.
          if ((error as { status?: number } | null)?.status === 401) throw error
          // Closing details must not bypass the failed-refresh guard.
          const projection = workspaceStatusProjectionRef.current
          projection.unconfirmed ??= new Set()
          projection.unconfirmed.add(id)
          throw new Error("refresh_failed")
        }
        throw error
      } finally {
        if (pending.get(id) === workspaceView) pending.delete(id)
      }
    }
    const cancel = async (source: WorkspaceSource) => {
      const { id, mediaId } = source
      const job = workspaceStatusProjectionRef.current.matches?.get(id)?.job
      const options = statusConnection.current?.options
      const pending = pendingVectorCommands.current
      if (!currentSource(source) || !options?.requestScope || options.signal?.aborted ||
        job?.id == null || job.job_type !== "workspace_source_reindex" ||
        pending.get(id) === workspaceView) throw new Error("refresh_failed")

      pending.set(id, workspaceView)
      workspaceStatusRequestSeqRef.current += 1
      workspaceStatusInFlightRef.current = false
      try {
        let failure: unknown
        try {
          await tldwClient.cancelWorkspaceVectorJob(job.id, options)
        } catch (error) {
          if (isRequestConfigScopeChangedError(error)) {
            retireStatusView()
            throw new Error("refresh_failed")
          }
          failure = error
        }
        const refreshed = await workspaceStatusTickRef.current?.(true)
        const row = refreshed?.get(id)
        if (!currentSource(source) || row?.media_id !== mediaId) throw new Error("refresh_failed")
        // The server names only unfinished jobs, so a lost reply is harmless once this one is gone.
        if (failure && row.job?.id === job.id) throw failure
      } finally {
        if (pending.get(id) === workspaceView) pending.delete(id)
      }
    }
    return { scopeKey: workspaceView.key, isCurrent, submit, cancel }
  }, [activeWorkspaceOrigin, isOwnedWorkspace, projectSource, retireStatusView, statusGuardrailsEnabled,
    workspaceId, workspaceScopeKey, workspaceServerReady, workspaceSourceStatus, workspaceView])

  const vectorAccountUnverified = statusGuardrailsEnabled && workspaceServerReady &&
    workspaceSourceStatus?.view === workspaceView && workspaceSourceStatus.userId == null

  const refreshWorkspaceStorageUsage = React.useCallback(async () => {
    if (typeof window === "undefined") return
    try {
      const usedBytes = estimateWorkspacePersistedPayloadBytes(window.localStorage)
      let originUsedBytes: number | null = null
      let originQuotaBytes: number | null = null
      if (
        typeof navigator !== "undefined" &&
        navigator.storage &&
        typeof navigator.storage.estimate === "function"
      ) {
        try {
          const estimate = await navigator.storage.estimate()
          const usage = estimate?.usage
          const quota = estimate?.quota
          if (typeof usage === "number" && Number.isFinite(usage) && usage >= 0) {
            originUsedBytes = usage
          }
          if (typeof quota === "number" && Number.isFinite(quota) && quota > 0) {
            originQuotaBytes = quota
          }
        } catch {
          // Ignore storage estimate failures.
        }
      }
      setWorkspaceStorageUsage((previousState) => ({
        ...previousState,
        usedBytes,
        quotaBytes: WORKSPACE_STORAGE_PAYLOAD_BUDGET_BYTES,
        originUsedBytes,
        originQuotaBytes
      }))
    } catch {
      // Ignore storage read errors.
    }
  }, [])

  const refreshAccountStorageUsage = React.useCallback(async () => {
    if (typeof tldwClient.getCurrentUserStorageQuota !== "function") return
    try {
      const response = await tldwClient.getCurrentUserStorageQuota()
      const usedMb = Number(response?.storage_used_mb)
      const rawQuota = response?.storage_quota_mb
      const quotaMb = typeof rawQuota === "number" ? rawQuota : null
      const accountUsedBytes =
        Number.isFinite(usedMb) && usedMb >= 0 ? usedMb * 1024 * 1024 : null
      const accountQuotaBytes =
        quotaMb !== null && Number.isFinite(quotaMb) && quotaMb >= 0
          ? quotaMb * 1024 * 1024
          : null
      setWorkspaceStorageUsage((previousState) => ({
        ...previousState,
        accountUsedBytes,
        accountQuotaBytes
      }))
    } catch {
      if (typeof tldwClient.getCurrentUserProfile !== "function") return
      try {
        const profile = await tldwClient.getCurrentUserProfile({
          sections: "quotas"
        })
        const quotas = (profile as { quotas?: Record<string, unknown> } | null)?.quotas
        const usedMb = Number(quotas?.storage_used_mb)
        const rawQuota = quotas?.storage_quota_mb
        const quotaMb = typeof rawQuota === "number" ? rawQuota : null
        const accountUsedBytes =
          Number.isFinite(usedMb) && usedMb >= 0 ? usedMb * 1024 * 1024 : null
        const accountQuotaBytes =
          quotaMb !== null && Number.isFinite(quotaMb) && quotaMb >= 0
            ? quotaMb * 1024 * 1024
            : null
        setWorkspaceStorageUsage((previousState) => ({
          ...previousState,
          accountUsedBytes,
          accountQuotaBytes
        }))
      } catch {
        // Ignore account storage fetch failures and keep existing values.
      }
    }
  }, [])

  const refreshResearchWorkspaceCapabilities = React.useCallback(async () => {
    try {
      const raw = await tldwClient.getResearchWorkspaceCapabilities()
      const normalized = normalizeResearchWorkspaceCapabilities(raw)
      setResearchWorkspaceCapabilities(normalized)
      setResearchWorkspaceCapabilitiesFetchedAt(Date.now())
      return normalized
    } catch {
      const fallback = buildUnknownResearchWorkspaceCapabilities(
        "capability_fetch_failed"
      )
      setResearchWorkspaceCapabilities(fallback)
      setResearchWorkspaceCapabilitiesFetchedAt(Date.now())
      return fallback
    }
  }, [])

  const refreshResearchWorkspaceCapabilitiesIfStale = React.useCallback(async () => {
    if (
      !isResearchWorkspaceCapabilitiesStale(
        researchWorkspaceCapabilities,
        researchWorkspaceCapabilitiesFetchedAt
      )
    ) {
      return researchWorkspaceCapabilities
    }
    return refreshResearchWorkspaceCapabilities()
  }, [
    refreshResearchWorkspaceCapabilities,
    researchWorkspaceCapabilities,
    researchWorkspaceCapabilitiesFetchedAt
  ])

  const closeGlobalSearch = React.useCallback(() => {
    setGlobalSearchOpen(false)
    setGlobalSearchQuery("")
    setActiveSearchResultIndex(0)
  }, [])

  const openGlobalSearch = React.useCallback(() => {
    setGlobalSearchOpen(true)
  }, [])

  const openTransferSourcesModal = React.useCallback(
    (request: TransferSourcesModalLaunchRequest) => {
      setTransferSourcesRequest(request)
    },
    []
  )

  const closeTransferSourcesModal = React.useCallback(() => {
    setTransferSourcesRequest(null)
  }, [])

  const dismissOnboardingOverlay = React.useCallback(() => {
    if (typeof window === "undefined") return

    void Promise.resolve(
      createWorkspaceStorage().setItem(
        WORKSPACE_ONBOARDING_DISMISSED_STORAGE_KEY,
        "1"
      )
    ).catch(() => {
      // Ignore storage errors.
    })
  }, [])

  const handleStartWorkspaceTour = React.useCallback(() => {
    if (!startTutorial("research-workspace-basics")) return
    dismissOnboardingOverlay()
    setShowTutorialPrompt(false)
    messageApi.info(
      t(
        "playground:workspace.tourStartedStatus",
        "Tour started. Follow the highlighted steps."
      )
    )
  }, [dismissOnboardingOverlay, messageApi, startTutorial, t])

  useEffect(() => {
    if (isOwnedWorkspace) return
    const normalizedWorkspaceTag =
      typeof workspaceTag === "string" ? workspaceTag.trim() : ""

    if (!normalizedWorkspaceTag) {
      setWorkspaceSearchNotes([])
      return
    }

    const controller = new AbortController()
    const loadWorkspaceSearchNotes = async () => {
      let scope: ServicePromptSnapshot | undefined
      try {
        if (linkedQuickNotesWorkspaceId) scope = await loadServicePromptSnapshot([], { signal: controller.signal })
        const response = await bgRequest<WorkspaceNotesSearchResponse>({
          ...(scope ? { ...requestScopeFields(scope.requestScope), abortSignal: scope.scopeSignal } : {}),
          path: linkedQuickNotesWorkspaceId
            ? researchQuickNotesPath(linkedQuickNotesWorkspaceId, normalizedWorkspaceTag, WORKSPACE_NOTE_SEARCH_LIMIT)
            : buildWorkspaceNotesSearchPath(normalizedWorkspaceTag),
          method: "GET"
        })
        if (currentWorkspaceViewRef.current !== workspaceView || controller.signal.aborted || scope?.scopeInvalidatedSignal.aborted) return

        const noteById = new Map<string | number, SearchableWorkspaceNote>()
        const readScope = scope && { authority: servicePromptAuthorityKey(scope.requestScope), signal: controller.signal }
        for (const note of pickNotesArray(response)) {
          if (
            !(typeof note.id === "string" && note.id.trim()) &&
            !(typeof note.id === "number" && Number.isFinite(note.id))
          ) {
            continue
          }
          const workspaceTagBase = linkedQuickNotesWorkspaceId
            ? researchQuickNoteTagBase(linkedQuickNotesWorkspaceId, note, readScope?.authority) : undefined
          noteById.set(note.id, {
            id: note.id,
            title: note.title || "",
            content: note.content || "",
            keywords: workspaceTagBase?.tags ?? extractNoteKeywords(note),
            workspaceTagBase,
            readScope,
            isDraft: false
          })
        }

        setWorkspaceSearchNotes(Array.from(noteById.values()))
      } catch {
        if (!controller.signal.aborted) {
          setWorkspaceSearchNotes([])
        }
      } finally {
        scope?.release()
      }
    }

    const refresh = (event: Event) => {
      if ((event as CustomEvent<string>).detail === workspaceId) void loadWorkspaceSearchNotes()
    }
    window.addEventListener("research-quick-notes-changed", refresh)
    void loadWorkspaceSearchNotes()

    return () => {
      window.removeEventListener("research-quick-notes-changed", refresh)
      controller.abort()
    }
  }, [isOwnedWorkspace, workspaceView, workspaceId, workspaceTag, linkedQuickNotesWorkspaceId])

  const hydrateAndFocusNote = React.useCallback(
    async (result: WorkspaceGlobalSearchResult) => {
      if (
        !isMountedRef.current ||
        currentWorkspaceViewRef.current !== workspaceView
      ) return
      if (isOwnedWorkspace) {
        if (!ownedWorkspaceReady) return
        if (result.noteId != null && currentNote?.id !== result.noteId) {
          const note = ownedWorkspaceBundle?.notes.find(
            (entry) => entry.id === result.noteId
          )
          if (!note) return
          loadNote({
            id: note.id,
            title: note.title,
            content: note.content,
            keywords: extractNoteKeywords(note),
            version: note.version
          })
        }
        focusWorkspaceNote(result.noteField || "content")
        return
      }
      if (
        result.noteId != null &&
        (typeof result.noteId === "string" || Number.isFinite(result.noteId)) &&
        currentNote?.id !== result.noteId
      ) {
        const listed = workspaceSearchNotes.find(item => item.id === result.noteId)
        let scope: ServicePromptSnapshot | undefined
        try {
          if (listed?.readScope) {
            scope = await loadServicePromptSnapshot([], { signal: listed.readScope.signal })
            if (servicePromptAuthorityKey(scope.requestScope) !== listed.readScope.authority) return
          }
          const note = await bgRequest<WorkspaceNoteSearchItem>({
            ...(scope ? { ...requestScopeFields(scope.requestScope), abortSignal: scope.scopeSignal } : {}),
            path: buildWorkspaceNotePath(result.noteId),
            method: "GET"
          })
          if (currentWorkspaceViewRef.current !== workspaceView || !isMountedRef.current || scope?.scopeInvalidatedSignal.aborted ||
              useWorkspaceStore.getState().workspaceId !== workspaceId || String(note.id) !== String(result.noteId)) return
          const workspaceTagBase = listed?.workspaceTagBase
          loadNote({
            id: result.noteId,
            title: note.title || "",
            content: retainKnowledgeNoteProvenance(note.content || "", note),
            ...knowledgeNoteHead(note),
            keywords: workspaceTagBase?.tags ?? extractNoteKeywords(note),
            workspaceTagBase,
            version:
              typeof note.version === "number" && Number.isFinite(note.version)
                ? note.version
                : undefined
          })
        } catch {
          // Keep focus behavior even when loading the target note fails.
        } finally {
          scope?.release()
        }
      }

      if (
        isMountedRef.current &&
        currentWorkspaceViewRef.current === workspaceView
      ) {
        focusWorkspaceNote(result.noteField || "content")
      }
    },
    [
      currentNote?.id,
      focusWorkspaceNote,
      loadNote,
      isOwnedWorkspace,
      ownedWorkspaceReady,
      ownedWorkspaceBundle,
      workspaceId,
      workspaceSearchNotes,
      workspaceView
    ]
  )

  const focusWorkspacePane = React.useCallback(
    (pane: WorkspaceTabKey) => {
      if (pane === "sources") {
        if (isMobile) {
          setActiveMobileTab("sources")
        } else if (isDesktopLayout()) {
          setLeftPaneCollapsed(false)
        } else {
          setLeftDrawerOpen(true)
        }

        window.setTimeout(() => {
          const panel = document.getElementById("workspace-sources-panel")
          const firstFocusable = panel?.querySelector<HTMLElement>(
            "button, input, textarea, [tabindex]:not([tabindex='-1'])"
          )
          firstFocusable?.focus()
        }, 0)
        return
      }

      if (pane === "studio") {
        if (isMobile) {
          setActiveMobileTab("studio")
        } else if (isDesktopLayout()) {
          setRightPaneCollapsed(false)
        } else {
          setRightDrawerOpen(true)
        }

        window.setTimeout(() => {
          const panel = document.getElementById("workspace-studio-panel")
          const firstFocusable = panel?.querySelector<HTMLElement>(
            "button, input, textarea, [tabindex]:not([tabindex='-1'])"
          )
          firstFocusable?.focus()
        }, 0)
        return
      }

      setLeftDrawerOpen(false)
      setRightDrawerOpen(false)
      if (isMobile) {
        setActiveMobileTab("chat")
      }
      window.setTimeout(() => {
        const chatInput = document.querySelector<HTMLElement>(
          "#workspace-main-content textarea"
        )
        if (chatInput) {
          chatInput.focus()
          return
        }
        const main = document.getElementById("workspace-main-content")
        const firstFocusable = main?.querySelector<HTMLElement>(
          "button, input, textarea, [tabindex]:not([tabindex='-1'])"
        )
        firstFocusable?.focus()
      }, 0)
    },
    [isMobile, setActiveMobileTab, setLeftPaneCollapsed, setRightPaneCollapsed]
  )

  React.useEffect(() => {
    // Studio may be the first mobile tab, before Chat has mounted.
    const discuss = (event: Event) => {
      const { detail } = event as CustomEvent<WorkspaceDiscussArtifactDetail>
      if (!detail || typeof detail.content !== "string" || !detail.content.trim() ||
        typeof detail.artifactType !== "string" || typeof detail.title !== "string") return
      setDiscussion({ workspaceId, scopeKey: workspaceScopeKey, detail })
      focusWorkspacePane("chat")
    }
    window.addEventListener("research-workspace:discuss-artifact", discuss)
    return () => window.removeEventListener("research-workspace:discuss-artifact", discuss)
  }, [focusWorkspacePane, workspaceId, workspaceScopeKey])

  React.useEffect(() => {
    if (initialRouteTabAppliedRef.current) return
    initialRouteTabAppliedRef.current = true

    const initialRouteTab = initialRouteTabRef.current
    if (!initialRouteTab || initialRouteTab === "chat") return

    focusWorkspacePane(initialRouteTab)
  }, [focusWorkspacePane])

  React.useEffect(() => {
    if (deepResearchReturnAppliedRef.current) return
    if (!activeDeepResearchReturnContext) return

    deepResearchReturnAppliedRef.current = true
    focusWorkspacePane("studio")
  }, [activeDeepResearchReturnContext, focusWorkspacePane])

  React.useEffect(() => {
    if (typeof window === "undefined") return

    const params = new URLSearchParams(currentResearchWorkspaceSearch)
    if (params.get(WEB_CLIP_AGENT_TASK_ROUTE_FLAG) !== "web_clip") return
    const routeWorkspaceId = params.get("workspace")?.trim() || null
    const routeHandoffId = params.get("handoff_id")?.trim() || null

    let cancelled = false
    void readPendingWebClipAgentTaskRequest().then((request) => {
      if (cancelled) return
      if (!request) return
      if (routeHandoffId && request.id !== routeHandoffId) return
      if (lastAppliedWebClipHandoffIdRef.current === request.id) return
      if (request.workspaceId !== workspaceId) {
        if (routeWorkspaceId === request.workspaceId) {
          switchWorkspace(routeWorkspaceId)
        }
        return
      }

      lastAppliedWebClipHandoffIdRef.current = request.id
      setAgentTaskPrefill(buildWebClipAgentTaskPrefill(request))
      void clearPendingWebClipAgentTaskRequest()
      setAgentTaskHandoffOpenSignal((current) => current + 1)
    })

    return () => {
      cancelled = true
    }
  }, [currentResearchWorkspaceSearch, switchWorkspace, workspaceId])

  const openWorkspaceAgentTask = React.useCallback(
    (prefill: WorkspaceAgentTaskPrefill) => {
      setAgentTaskPrefill(prefill)
      setAgentTaskHandoffOpenSignal((current) => current + 1)
    },
    []
  )

  const handleImportDeepResearchBundle = React.useCallback(async () => {
    if (!activeDeepResearchReturnContext || !activeDeepResearchReturnKey) return

    const importRequestId = deepResearchBundleImportRequestSeqRef.current + 1
    deepResearchBundleImportRequestSeqRef.current = importRequestId
    const returnContext = activeDeepResearchReturnContext
    const returnContextKey = activeDeepResearchReturnKey
    const originWorkspaceId = returnContext.sourceWorkspaceId
    const controller = new AbortController()
    const deadline = performance.now() + 15000
    let timedOut = false
    let accountRetired = false
    let scope: ServicePromptSnapshot | undefined
    const ownsImport = () => !accountRetired && isMountedRef.current &&
      deepResearchBundleImportRequestSeqRef.current === importRequestId &&
      useWorkspaceStore.getState().workspaceId === originWorkspaceId
    const timeoutMessage = "Import could not finish within 15 seconds. Retry importing the bundle."
    const timeout = setTimeout(() => {
      timedOut = true
      controller.abort()
      scope?.release()
      if (ownsImport()) setDeepResearchBundleImportState({
        contextKey: returnContextKey, status: "failed", message: timeoutMessage,
      })
    }, 15000)
    const releaseAccount = watchChatAccountChanges((changed) => {
      if (!changed) return
      const wasCurrent = ownsImport()
      accountRetired = true
      controller.abort()
      if (wasCurrent) setDeepResearchBundleImportState({
        contextKey: returnContextKey, status: "failed",
        message: "The account or server changed. Reopen this bundle in the current account.",
      })
    })
    const canContinueImport = () => {
      if (!ownsImport()) return false
      if (timedOut || performance.now() >= deadline) {
        timedOut = true
        controller.abort()
        throw new DOMException(timeoutMessage, "TimeoutError")
      }
      return !controller.signal.aborted
    }

    setDeepResearchBundleImportState({
      contextKey: returnContextKey,
      status: "importing"
    })

    try {
      if ((hasResearchWorkspaceMigrationTombstone(originWorkspaceId) || hasCanonicalArtifactWorkspace(originWorkspaceId)))
        scope = await loadServicePromptSnapshot([], { signal: controller.signal })
      if (!canContinueImport()) return
      const bundle = scope
        ? await tldwClient.getResearchBundle(returnContext.researchRunId, {
          requestScope: scope.requestScope, signal: controller.signal,
          timeoutMs: Math.max(1, Math.ceil(deadline - performance.now())),
        })
        : await tldwClient.getResearchBundle(returnContext.researchRunId)
      if (!canContinueImport()) return

      if (!scope && (hasResearchWorkspaceMigrationTombstone(originWorkspaceId) || hasCanonicalArtifactWorkspace(originWorkspaceId)))
        scope = await loadServicePromptSnapshot([], { signal: controller.signal })
      if (!canContinueImport()) return
      const currentArtifacts = useWorkspaceStore.getState().generatedArtifacts
      const sourceArtifact = returnContext.sourceArtifactId
        ? (currentArtifacts.find(
            (artifact: GeneratedArtifact) =>
              artifact.id === returnContext.sourceArtifactId &&
              (!scope || hasWorkspaceArtifactOrigin(artifact, scope.scopeKey, originWorkspaceId))
          ) ?? null)
        : null
      const artifactPayload = buildDeepResearchBundleArtifactPayload({
        bundle,
        returnContext: scope && !sourceArtifact
          ? { sourceWorkspaceId: originWorkspaceId, researchRunId: returnContext.researchRunId,
              sourceArtifactId: null, sourceArtifactTemplate: null, sourceArtifactTitle: null }
          : returnContext,
        sourceArtifact
      })
      const importedDeepResearchData = artifactPayload.data?.deepResearch as
        | { selectedImportedSources?: unknown }
        | undefined
      const selectedImportedSourceCount = Array.isArray(
        importedDeepResearchData?.selectedImportedSources
      )
        ? importedDeepResearchData.selectedImportedSources.length
        : 0

      if (!canContinueImport()) return
      const retainedDraft = scope ? currentArtifacts.find((artifact) =>
        hasWorkspaceArtifactOrigin(artifact, scope!.scopeKey, originWorkspaceId) &&
        artifact.producerMetadata?.producerType === "deep_research_bundle_import" &&
        artifact.producerMetadata.runId === returnContext.researchRunId) : undefined
      const draft = retainedDraft ?? addArtifact(artifactPayload)
      const isCurrentDraft = () => canContinueImport() &&
        useWorkspaceStore.getState().generatedArtifacts.find((artifact) => artifact.id === draft.id) === draft
      if (!scope && (draft.workspaceArtifactId || (hasResearchWorkspaceMigrationTombstone(originWorkspaceId) || hasCanonicalArtifactWorkspace(originWorkspaceId))))
        scope = await loadServicePromptSnapshot([], { signal: controller.signal })
      if (scope) {
        if (!retainedDraft) bindWorkspaceArtifactOrigin(draft, scope.scopeKey, originWorkspaceId)
        const saved = await persistWorkspaceArtifact(draft, {
          workspaceId: originWorkspaceId, scope, isCurrent: isCurrentDraft, deadline,
        })
        if (!isCurrentDraft()) return
        useWorkspaceStore.getState().updateArtifactStatus(draft.id, draft.status, saved)
      }
      await flushWorkspacePersistence()
      if (!canContinueImport()) return

      let stagedSourceCount = 0
      if (stageDeepResearchSources) {
        const discovered = extractDeepResearchDiscoveredSources(bundle)
        const existingSources = useWorkspaceStore.getState().sources || []
        const existingMediaIds = new Set(existingSources.map((s) => s.mediaId))
        const existingUrls = new Set(
          existingSources.map((s) => s.url).filter((u): u is string => Boolean(u))
        )
        const addWorkspaceSource = useWorkspaceStore.getState().addSource
        const urlCandidates: Array<{ title: string; url: string }> = []

        for (const entry of discovered) {
          if (entry.mediaId && !existingMediaIds.has(entry.mediaId)) {
            addWorkspaceSource({
              mediaId: entry.mediaId,
              title: entry.title,
              type: entry.url ? "website" : "document",
              status: "ready",
              ...(entry.url ? { url: entry.url } : {})
            })
            existingMediaIds.add(entry.mediaId)
            stagedSourceCount += 1
          } else if (entry.url && !existingUrls.has(entry.url) && urlCandidates.length < 15) {
            existingUrls.add(entry.url)
            urlCandidates.push({ title: entry.title, url: entry.url })
          }
        }

        // Best-effort ingestion for newly discovered external URLs without blocking artifact import
        if (urlCandidates.length > 0 && typeof tldwClient.addMedia === "function") {
          for (const candidate of urlCandidates) {
            if (!ownsImport()) break
            try {
              const ingestRes = await tldwClient.addMedia(candidate.url, {
                perform_chunking: "true",
                generate_embeddings: "true",
                embedding_dispatch_mode: "background"
              })
              const rawRes = ingestRes as Record<string, unknown> | null
              const resultObj =
                (Array.isArray(rawRes?.results) ? rawRes?.results[0] : rawRes) as
                  | Record<string, unknown>
                  | null
              const newMediaId = Number(resultObj?.db_id ?? resultObj?.media_id ?? resultObj?.id)
              if (Number.isFinite(newMediaId) && newMediaId > 0 && !existingMediaIds.has(newMediaId)) {
                addWorkspaceSource({
                  mediaId: Math.trunc(newMediaId),
                  title: candidate.title,
                  type: "website",
                  status: "processing",
                  url: candidate.url
                })
                existingMediaIds.add(Math.trunc(newMediaId))
                stagedSourceCount += 1
              }
            } catch {
              // Ignore individual URL staging failure so the report bundle remains imported
            }
          }
        }
      }

      if (!canContinueImport()) return
      setDeepResearchBundleImportState({
        contextKey: returnContextKey,
        status: "imported",
        message:
          stagedSourceCount > 0
            ? t(
                "playground:studio.deepResearchBundleImportedAndStaged",
                "Bundle imported · {{count}} sources staged into Sources",
                { count: stagedSourceCount }
              )
            : selectedImportedSourceCount > 0
              ? t(
                  "playground:studio.deepResearchBundleImportedWithSources",
                  "Bundle imported · {{count}} selected sources",
                  { count: selectedImportedSourceCount }
                )
              : t(
                  "playground:studio.deepResearchBundleImported",
                  "Bundle imported"
                )
      })
      focusWorkspacePane("studio")
    } catch (error) {
      if (!ownsImport()) return
      const message = timedOut
        ? timeoutMessage
        : error instanceof DeepResearchBundleImportError || error instanceof Error
          ? error.message
          : t(
              "playground:studio.deepResearchBundleImportFailed",
              "Deep Research bundle could not be imported."
            )
      setDeepResearchBundleImportState({
        contextKey: returnContextKey,
        status: "failed",
        message
      })
    } finally {
      clearTimeout(timeout)
      scope?.release()
      releaseAccount()
      controller.abort()
    }
  }, [
    activeDeepResearchReturnContext,
    activeDeepResearchReturnKey,
    addArtifact,
    focusWorkspacePane,
    stageDeepResearchSources,
    t
  ])

  const handleOpenSplitWorkspace = React.useCallback(() => {
    if (readyEffectiveSelectedSourceEntries.length === 0) {
      focusWorkspacePane("sources")
      messageApi.info(
        t(
          "playground:workspace.splitNoSelection",
          "Select at least one source before splitting this workspace."
        )
      )
      return
    }

    openTransferSourcesModal({
      entryPoint: "header",
      selectedSourceIds: effectiveSelectedSourceEntries.map((source) => source.id),
      eligibleSelectedSourceIds: readyEffectiveSelectedSourceEntries.map(
        (source) => source.id
      ),
      totalSelectedCount: effectiveSelectedSourceEntries.length,
      hiddenSelectedCount,
      ineligibleSelectedCount
    })
  }, [
    effectiveSelectedSourceEntries,
    focusWorkspacePane,
    hiddenSelectedCount,
    ineligibleSelectedCount,
    messageApi,
    openTransferSourcesModal,
    readyEffectiveSelectedSourceEntries,
    t
  ])

  const focusNewNoteTitle = React.useCallback(() => {
    focusWorkspacePane("studio")
    window.setTimeout(() => {
      focusWorkspaceNote("title")
    }, 0)
  }, [focusWorkspaceNote, focusWorkspacePane])

  const startNewNoteWithUndo = React.useCallback(() => {
    const previousNote = {
      ...currentNote,
      keywords: [...currentNote.keywords]
    }
    const undoHandle = scheduleWorkspaceUndoAction({
      apply: () => {
        clearCurrentNote()
        focusNewNoteTitle()
      },
      undo: () => {
        setCurrentNote(previousNote)
        focusNewNoteTitle()
      }
    })

    const undoMessageKey = `workspace-note-shortcut-undo-${undoHandle.id}`
    const maybeOpen = (messageApi as { open?: (config: unknown) => void }).open
    const clearContent = t("playground:studio.noteCleared", "Note cleared.")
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
            if (undoWorkspaceAction(undoHandle.id)) {
              messageApi.success(
                t("playground:studio.noteRestored", "Note restored")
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
  }, [clearCurrentNote, currentNote, focusNewNoteTitle, messageApi, setCurrentNote, t])

  const focusSearchResult = React.useCallback(
    (result: WorkspaceGlobalSearchResult) => {
      closeGlobalSearch()

      if (result.domain === "source" && result.sourceId) {
        if (isMobile) {
          setActiveMobileTab("sources")
        } else if (isDesktopLayout()) {
          setLeftPaneCollapsed(false)
        } else {
          setLeftDrawerOpen(true)
        }

        window.setTimeout(() => {
          focusSourceById(result.sourceId!)
        }, 0)
        return
      }

      if (result.domain === "chat" && result.chatMessageId) {
        if (isMobile) {
          setActiveMobileTab("chat")
        }
        window.setTimeout(() => {
          focusChatMessageById(result.chatMessageId!)
        }, 0)
        return
      }

      if (result.domain === "note") {
        if (isMobile) {
          setActiveMobileTab("studio")
        } else if (isDesktopLayout()) {
          setRightPaneCollapsed(false)
        } else {
          setRightDrawerOpen(true)
        }

        window.setTimeout(() => {
          void hydrateAndFocusNote(result)
        }, 0)
      }
    },
    [
      closeGlobalSearch,
      focusChatMessageById,
      focusSourceById,
      hydrateAndFocusNote,
      isMobile,
      setActiveMobileTab,
      setLeftPaneCollapsed,
      setRightPaneCollapsed
    ]
  )

  const handleSearchInputKeyDown = (
    event: React.KeyboardEvent<HTMLInputElement>
  ) => {
    if (event.key === "Escape") {
      event.preventDefault()
      event.stopPropagation()
      closeGlobalSearch()
      return
    }

    if (event.key === "ArrowDown") {
      event.preventDefault()
      if (globalSearchResults.length === 0) return
      setActiveSearchResultIndex((prev) =>
        prev + 1 >= globalSearchResults.length ? 0 : prev + 1
      )
      return
    }

    if (event.key === "ArrowUp") {
      event.preventDefault()
      if (globalSearchResults.length === 0) return
      setActiveSearchResultIndex((prev) =>
        prev - 1 < 0 ? globalSearchResults.length - 1 : prev - 1
      )
      return
    }

    if (event.key === "Enter") {
      event.preventDefault()
      const selectedResult = globalSearchResults[activeSearchResultIndex]
      if (selectedResult) {
        focusSearchResult(selectedResult)
      }
    }
  }

  // Initialize workspace on mount if not already initialized — use ref to keep dep stable
  const initRef = React.useRef(initializeWorkspace)
  initRef.current = initializeWorkspace
  useEffect(() => {
    if (isOwnedWorkspace || !isStoreHydrated) return
    if (workspaceId) return

    let cancelled = false
    const restoration = new AbortController()
    const origin = useWorkspaceStore.getState().workspaceId
    let lastWorkspaceId = origin
    const stopWorkspace = useWorkspaceStore.subscribe(() => {
      const nextWorkspaceId = useWorkspaceStore.getState().workspaceId
      if (nextWorkspaceId !== lastWorkspaceId) restoration.abort()
      lastWorkspaceId = nextWorkspaceId
    })
    const current = () => !cancelled && !restoration.signal.aborted &&
      currentWorkspaceViewRef.current === workspaceView &&
      useWorkspaceStore.getState().storeHydrated !== false &&
      useWorkspaceStore.getState().workspaceId === origin
    void Promise.resolve().then(async () => {
      if (current() && !origin) {
        setWorkspaceRestoreError(false)
        try {
          const restored = await restoreMigratedResearchWorkspace({
            signal: restoration.signal,
            apply: (workspace, scopeKey) => {
              if (!current()) return false
              stopWorkspace()
              return installServerWorkspace(workspace, { scopeKey, expectedWorkspaceId: origin })
            }
          })
          if (restored || !current() || useWorkspaceStore.getState().workspaceId) return
        } catch {
          if (current()) setWorkspaceRestoreError(true)
          return
        }
        const retained = useWorkspaceStore.getState()
        if (hasRetainedWorkspaceContent(retained) || retained.workspaceChatReferenceId) {
          setWorkspaceRestoreError(true)
          return
        }
        const initialStorageKeys =
          initialWorkspaceMigrationLocalStorageKeysRef.current ?? []
        const hadWorkspaceContentBeforeInitialization = initialStorageKeys.some(
          (key) =>
            key === WORKSPACE_STORAGE_KEY ||
            key.startsWith(WORKSPACE_STORAGE_SPLIT_KEY_PREFIX)
        )
        if (!hadWorkspaceContentBeforeInitialization) {
          stopWorkspace()
          const initializedWorkspaceId = initRef.current()
          markFreshWorkspaceInitializationForRuntime(initializedWorkspaceId)
          return
        }
        stopWorkspace()
        initRef.current()
      }
    })

    return () => {
      cancelled = true
      restoration.abort()
      stopWorkspace()
    }
  }, [isOwnedWorkspace, workspaceView, isStoreHydrated, workspaceId, installServerWorkspace, workspaceRestoreAttempt])

  useEffect(() => {
    if (!statusGuardrailsEnabled) return
    if (!isStoreHydrated) return
    const pendingRefreshLoop = consumeWorkspaceRefreshLoopSignal()
    if (!pendingRefreshLoop) return
    void trackResearchWorkspaceTelemetry({
      type: "confusion_refresh_loop",
      workspace_id: workspaceId || null,
      refresh_count: pendingRefreshLoop.count,
      window_ms: pendingRefreshLoop.windowMs
    })
  }, [isStoreHydrated, statusGuardrailsEnabled, workspaceId])

  useEffect(() => {
    void refreshWorkspaceStorageUsage()
  }, [refreshWorkspaceStorageUsage])

  useEffect(() => {
    void refreshAccountStorageUsage()
  }, [refreshAccountStorageUsage])

  useEffect(() => {
    if (!isStoreHydrated) return
    void refreshResearchWorkspaceCapabilities()
  }, [isStoreHydrated, refreshResearchWorkspaceCapabilities])

  useEffect(() => {
    if (typeof window === "undefined") return
    const timer = window.setTimeout(() => {
      void refreshWorkspaceStorageUsage()
    }, WORKSPACE_STORAGE_USAGE_REFRESH_DELAY_MS)
    return () => {
      window.clearTimeout(timer)
    }
  }, [
    currentNote.content,
    currentNote.keywords.length,
    currentNote.title,
    generatedArtifacts.length,
    refreshWorkspaceStorageUsage,
    selectedSourceIds.length,
    sources.length,
    workspaceChatMessages.length,
    workspaceId
  ])

  useEffect(() => {
    if (typeof window === "undefined") return
    const timer = window.setTimeout(() => {
      void refreshAccountStorageUsage()
    }, ACCOUNT_STORAGE_USAGE_REFRESH_DELAY_MS)
    return () => {
      window.clearTimeout(timer)
    }
  }, [
    generatedArtifacts.length,
    refreshAccountStorageUsage,
    sources.length,
    workspaceId
  ])

  const knowledgeImport = useResearchWorkspacePrefill(
    isOwnedWorkspace ? null : workspaceId,
    !isOwnedWorkspace && isStoreHydrated &&
      (!canReconcileWorkspaceServer || serverWorkspaceIdentity === workspaceId),
    !isOwnedWorkspace && workspaceId !== null && serverWorkspaceIdentity === workspaceId,
  )

  useEffect(() => {
    if (!isStoreHydrated) return
    if (!workspaceId) return
    if (onboardingInitializedRef.current) return

    onboardingInitializedRef.current = true

    if (typeof window === "undefined") return
    let isActive = true

    void Promise.resolve(
      createWorkspaceStorage().getItem(
        WORKSPACE_ONBOARDING_DISMISSED_STORAGE_KEY
      )
    )
      .then((dismissed) => {
        if (isActive && dismissed !== "1") {
          setShowTutorialPrompt(true)
        }
      })
      .catch(() => {
        // Ignore storage errors.
      })

    return () => {
      isActive = false
    }
  }, [isStoreHydrated, workspaceId])

  useEffect(() => {
    if (typeof window === "undefined") return

    const handleKeyboardShortcut = (event: KeyboardEvent) => {
      // The recovery modal must retain focus and the unsaved owned activation.
      if (
        isOwnedWorkspace &&
        Array.from(
          document.querySelectorAll<HTMLElement>(
            "[data-workspace-blocking-recovery]"
          )
        ).some(
          (element) => element.dataset.workspaceBlockingRecovery === workspaceId
        )
      )
        return

      const key = event.key.toLowerCase()
      const code = event.code
      const hasPrimaryModifier = event.metaKey || event.ctrlKey
      const editableTarget = isEditableTarget(event.target)

      // Allow Cmd/Ctrl+K workspace search even when focus is inside chat/note inputs.
      if (!event.altKey && hasPrimaryModifier && !event.shiftKey && key === "k") {
        event.preventDefault()
        openGlobalSearch()
        return
      }

      if (editableTarget) {
        return
      }

      if (event.altKey && !hasPrimaryModifier && !event.shiftKey && key === "k") {
        event.preventDefault()
        openGlobalSearch()
        return
      }

      if (hasPrimaryModifier && key === "z" && !event.shiftKey) {
        event.preventDefault()
        undoLatestWorkspaceAction()
        return
      }

      // Non-colliding Alt+Shift+1/2/3 pane focus (matches by event.code for macOS Option safety).
      if (event.altKey && event.shiftKey && !hasPrimaryModifier) {
        if (code === "Digit1" || key === "1" || key === "!") {
          event.preventDefault()
          focusWorkspacePane("sources")
          return
        }
        if (code === "Digit2" || key === "2" || key === "@") {
          event.preventDefault()
          focusWorkspacePane("chat")
          return
        }
        if (code === "Digit3" || key === "3" || key === "#") {
          event.preventDefault()
          focusWorkspacePane("studio")
          return
        }
      }

      if (event.altKey && !hasPrimaryModifier && event.shiftKey && (code === "KeyN" || key === "n")) {
        event.preventDefault()
        startSeparateWorkspace()
        return
      }

      if (event.altKey && !hasPrimaryModifier && !event.shiftKey && (code === "KeyN" || key === "n")) {
        event.preventDefault()
        const hasNoteContent =
          currentNote.title.trim().length > 0 ||
          currentNote.content.trim().length > 0 ||
          currentNote.keywords.length > 0

        const startNewNote = (withUndo: boolean) => {
          if (withUndo) {
            startNewNoteWithUndo()
            return
          }
          clearCurrentNote()
          focusNewNoteTitle()
        }

        if (currentNote.isDirty || hasNoteContent) {
          Modal.confirm({
            title: t("playground:studio.newNoteTitle", "Start a new note?"),
            content: t(
              "playground:studio.newNoteMessage",
              "This clears your current note draft."
            ),
            okText: t("playground:studio.newNote", "New note"),
            cancelText: t("common:cancel", "Cancel"),
            onOk: () => startNewNote(true)
          })
          return
        }

        startNewNote(false)
        return
      }

      if (event.key === "Escape" && globalSearchOpen) {
        event.preventDefault()
        closeGlobalSearch()
        return
      }

      if (
        event.key === "?" &&
        !hasPrimaryModifier &&
        !event.altKey
      ) {
        event.preventDefault()
        setShowShortcutsModal(true)
      }
    }

    window.addEventListener("keydown", handleKeyboardShortcut)
    return () => {
      window.removeEventListener("keydown", handleKeyboardShortcut)
    }
  }, [
    clearCurrentNote,
    closeGlobalSearch,
    startSeparateWorkspace,
    currentNote.content,
    currentNote.isDirty,
    currentNote.keywords.length,
    currentNote.title,
    focusNewNoteTitle,
    focusWorkspaceNote,
    focusWorkspacePane,
    isOwnedWorkspace,
    workspaceId,
    openGlobalSearch,
    startNewNoteWithUndo,
    t
  ])

  useEffect(() => {
    if (!statusGuardrailsEnabled) return
    if (typeof window === "undefined") return

    const handleQuotaExceeded = (event: Event) => {
      const customEvent = event as CustomEvent<WorkspaceStorageQuotaEventDetail>
      if (customEvent.detail?.key !== WORKSPACE_STORAGE_KEY) return
      setShowStorageQuotaWarning(true)
      void refreshWorkspaceStorageUsage()
      void trackResearchWorkspaceTelemetry({
        type: "quota_warning_seen",
        workspace_id: workspaceId || null,
        reason:
          typeof customEvent.detail?.reason === "string"
            ? customEvent.detail.reason
            : null
      })
    }

    window.addEventListener(
      WORKSPACE_STORAGE_QUOTA_EVENT,
      handleQuotaExceeded as EventListener
    )
    return () => {
      window.removeEventListener(
        WORKSPACE_STORAGE_QUOTA_EVENT,
        handleQuotaExceeded as EventListener
      )
    }
  }, [refreshWorkspaceStorageUsage, statusGuardrailsEnabled, workspaceId])

  const surfaceCrossTabSyncWarning = React.useCallback(
    (oldValue?: string | null, newValue?: string | null) => {
      if (!statusGuardrailsEnabled) return
      const now = Date.now()
      const changedFields = deriveWorkspaceConflictFieldDiff(oldValue, newValue)
      const shouldShow = shouldSurfaceWorkspaceConflictNotice(
        lastCrossTabSyncWarningRef.current,
        now,
        WORKSPACE_CONFLICT_NOTICE_THROTTLE_MS
      )
      if (!shouldShow) {
        // If BroadcastChannel already surfaced the banner without old/new values,
        // still enrich changedFields when the storage event arrives immediately after.
        if (changedFields.length > 0) {
          setCrossTabChangedFields(changedFields)
        }
        return
      }

      lastCrossTabSyncWarningRef.current = now
      setCrossTabChangedFields(changedFields)
      void trackResearchWorkspaceTelemetry({
        type: "conflict_modal_opened",
        workspace_id: workspaceId || null,
        changed_fields_count: changedFields.length
      })
      setShowCrossTabSyncWarning(true)
    },
    [statusGuardrailsEnabled, workspaceId]
  )

  useEffect(() => {
    if (!statusGuardrailsEnabled) return
    if (typeof window === "undefined") return

    const handleStorageEvent = (event: StorageEvent) => {
      if (event.key !== WORKSPACE_STORAGE_KEY) return
      if (event.newValue === event.oldValue) return
      if (event.storageArea && event.storageArea !== window.localStorage) return
      void refreshWorkspaceStorageUsage()
      surfaceCrossTabSyncWarning(event.oldValue, event.newValue)
    }

    window.addEventListener("storage", handleStorageEvent)
    return () => {
      window.removeEventListener("storage", handleStorageEvent)
    }
  }, [
    refreshWorkspaceStorageUsage,
    statusGuardrailsEnabled,
    surfaceCrossTabSyncWarning
  ])

  useEffect(() => {
    if (!statusGuardrailsEnabled) return
    if (typeof window === "undefined") return
    if (!isWorkspaceBroadcastSyncEnabled()) return
    if (typeof BroadcastChannel === "undefined") return

    const channel = new BroadcastChannel(WORKSPACE_STORAGE_CHANNEL_NAME)
    const handleBroadcastUpdate = (event: MessageEvent<unknown>) => {
      if (!isWorkspaceBroadcastUpdateMessage(event.data)) return
      if (event.data.key !== WORKSPACE_STORAGE_KEY) return
      void refreshWorkspaceStorageUsage()
      surfaceCrossTabSyncWarning()
    }

    channel.addEventListener("message", handleBroadcastUpdate)
    return () => {
      channel.removeEventListener("message", handleBroadcastUpdate)
      channel.close()
    }
  }, [
    refreshWorkspaceStorageUsage,
    statusGuardrailsEnabled,
    surfaceCrossTabSyncWarning
  ])

  useEffect(() => {
    setActiveSearchResultIndex(0)
  }, [globalSearchOpen, globalSearchQuery, globalSearchResults.length])

  useEffect(() => {
    if (!workspaceId) return

    const previousWorkspaceId = previousWorkspaceIdRef.current
    previousWorkspaceIdRef.current = workspaceId

    if (!previousWorkspaceId || previousWorkspaceId === workspaceId) {
      return
    }

    setShowWorkspaceTransitionCue(true)
    if (workspaceTransitionTimerRef.current !== null) {
      window.clearTimeout(workspaceTransitionTimerRef.current)
    }
    workspaceTransitionTimerRef.current = window.setTimeout(() => {
      setShowWorkspaceTransitionCue(false)
      workspaceTransitionTimerRef.current = null
    }, WORKSPACE_SWITCH_TRANSITION_MS)
  }, [workspaceId])

  useEffect(() => {
    // Owned workspaces use the canonical status projection, even when degraded.
    if (isOwnedWorkspace) return
    if (!statusGuardrailsEnabled) return
    if (!isStoreHydrated) return
    if (processingSources.length === 0) return

    let cancelled = false

    const pollStatuses = async () => {
      const isCurrent = () => !cancelled && currentWorkspaceViewRef.current === workspaceView &&
        retiredStatusView.current !== workspaceView
      if (!isCurrent()) return
      void trackResearchWorkspaceTelemetry({
        type: "source_status_polled",
        workspace_id: workspaceId || null,
        processing_count: processingSources.length
      })
      await Promise.all(
        processingSources.map(async ({ id, mediaId }) => {
          const projectionLacksSource = () => {
            const projection = workspaceStatusProjectionRef.current
            return projection.workspaceId !== workspaceId ||
              (projection.fallbackReady && projection.matches?.get(id)?.media_id !== mediaId)
          }
          // The detail read carries the full text, so skip it when its answer would be discarded.
          if (!projectionLacksSource()) return

          const canApplyFallback = () => {
            return isCurrent() && projectionLacksSource() &&
              useWorkspaceStore.getState().sources.some(source =>
                source.id === id && source.mediaId === mediaId && isWorkspaceSourceActive(source))
          }
          try {
            const detail = await tldwClient.getMediaDetails(mediaId, {
              include_content: true,
              include_versions: false,
              include_version_content: false,
              suppressBackendUnavailableEvent: true
            })
            if (!canApplyFallback()) return

            if (isMediaLikelyReadyForRag(detail)) {
              setSourceStatusById(id, "ready")
              sourceStatusFailureRef.current.delete(id)
              void trackResearchWorkspaceTelemetry({
                type: "source_status_ready",
                workspace_id: workspaceId || null,
                media_id: mediaId
              })
            }
          } catch (error) {
            if (!canApplyFallback()) return

            const previous = sourceStatusFailureRef.current.get(id)
            const nextFailureCount = previous?.mediaId === mediaId ? previous.count + 1 : 1
            sourceStatusFailureRef.current.set(id, { mediaId, count: nextFailureCount })

            const { transient, message } = isTransientSourceStatusError(error)
            if (!transient && nextFailureCount >= 2) {
              setSourceStatusById(id, "error", message)
              sourceStatusFailureRef.current.delete(id)
            }
          }
        })
      )
    }

    void pollStatuses()
    // WP-42: the readiness tick joins the projection tick in the single
    // consolidated scheduler below.
    processingSourceTickRef.current = () => void pollStatuses()
    return () => {
      cancelled = true
      processingSourceTickRef.current = null
    }
  }, [
    isOwnedWorkspace,
    workspaceView,
    isStoreHydrated,
    processingSources,
    setSourceStatusById,
    statusGuardrailsEnabled,
    workspaceStatusProjectionReadyVersion,
    workspaceId
  ])

  useEffect(() => {
    // WP-42: one poller replaces the two independent 5 s intervals. It only
    // ticks while sources are processing (both tick refs are null otherwise)
    // and skips hidden pages, catching up once when shown again.
    const poll = startWorkspaceStatusPoll({
      intervalMs: WORKSPACE_SOURCE_STATUS_POLL_INTERVAL_MS,
      shouldPoll: () =>
        processingSourcesRef.current.length > 0 ||
        workspaceMigrationLoadingRef.current,
      // Running work, ordinary ingest and migrations keep the pace, so their end shows at once.
      statusKey: () => workspaceMigrationLoadingRef.current ||
        !processingSourcesRef.current.every(isWorkspaceSourceIndexDelayed)
        ? undefined
        : JSON.stringify(processingSourcesRef.current.map(
          ({ id, mediaId, status, statusMessage, statusDetails: details }) => [
            id, mediaId, status, statusMessage, details?.lifecycleState, details?.statusReason,
            details?.progressPercent, details?.progressMessage, details?.job?.id, details?.job?.status,
            details?.job?.progressPercent, details?.vectorIndex?.availability,
            details?.vectorIndex?.activity, details?.vectorIndex?.reason
          ])),
      poll: () => {
        workspaceStatusTickRef.current?.()
        processingSourceTickRef.current?.()
      }
    })
    return () => poll.stop()
  }, [])

  useEffect(() => {
    return () => {
      if (workspaceTransitionTimerRef.current !== null) {
        window.clearTimeout(workspaceTransitionTimerRef.current)
      }
    }
  }, [])

  const handleToggleLeftPane = () => {
    if (isMobile || !isDesktopLayout()) {
      setLeftDrawerOpen((open) => !open)
    } else {
      setLeftPaneCollapsed(leftPaneOpen)
    }
  }

  const handleToggleRightPane = () => {
    if (isMobile || !isDesktopLayout()) {
      setRightDrawerOpen((open) => !open)
    } else {
      setRightPaneCollapsed(rightPaneOpen)
    }
  }

  const handleRestoreLeftPane = () => {
    setLeftPaneCollapsed(false)
    window.setTimeout(() => {
      focusWorkspacePane("sources")
    }, 0)
  }

  const handleRestoreRightPane = () => {
    setRightPaneCollapsed(false)
    window.setTimeout(() => {
      focusWorkspacePane("studio")
    }, 0)
  }

  const handleReloadWorkspaceFromSyncWarning = () => {
    if (statusGuardrailsEnabled) {
      const refreshAttempt = recordWorkspaceRefreshLoopAttempt()
      if (
        refreshAttempt &&
        refreshAttempt.count >= WORKSPACE_REFRESH_LOOP_THRESHOLD
      ) {
        persistWorkspaceRefreshLoopSignal(refreshAttempt)
      }
    }
    if (typeof window !== "undefined") {
      try {
        window.location.reload()
      } catch (error) {
        try {
          window.sessionStorage.removeItem(
            WORKSPACE_REFRESH_LOOP_PENDING_SIGNAL_SESSION_KEY
          )
        } catch {
          // Ignore session storage cleanup errors.
        }
        console.warn("Workspace reload unavailable", error)
      }
    }
  }

  const handleDismissCrossTabSyncWarning = () => {
    setShowCrossTabSyncWarning(false)
    setCrossTabChangedFields([])
  }

  const handleForkWorkspaceFromSyncWarning = () => {
    duplicateWorkspace(workspaceId)
    handleDismissCrossTabSyncWarning()
  }

  const getSearchDomainLabel = (domain: WorkspaceGlobalSearchResult["domain"]) => {
    switch (domain) {
      case "source":
        return t("playground:search.sources", "Sources")
      case "chat":
        return t("playground:search.chat", "Chat")
      case "note":
        return t("playground:search.notes", "Notes")
      default:
        return domain
    }
  }

  // Mobile tab items with badges
  const mobileTabItems = [
    {
      key: "sources",
      label: (
        <span className="flex items-center gap-1.5">
          <FileText className="h-4 w-4" />
          <span>{t("playground:sources.title", "Sources")}</span>
          {selectedSourceIds.length > 0 && (
            <span className="ml-1 rounded-full border border-border bg-surface2 px-1.5 py-0.5 text-xs text-text">
              {selectedSourceIds.length}
            </span>
          )}
        </span>
      ),
      children: renderSourcesPane()
    },
    {
      key: "chat",
      label: (
        <span className="flex items-center gap-1.5">
          <MessageSquare className="h-4 w-4" />
          <span>{t("playground:chat.title", "Chat")}</span>
        </span>
      ),
      children: (
        <ChatPane
          discussion={discussion && discussion.workspaceId === workspaceId && discussion.scopeKey === workspaceScopeKey
            ? discussion.detail : null}
          onDiscussionConsumed={() => setDiscussion(null)}
          provenanceEnabled={provenanceEnabled}
          statusGuardrailsEnabled={statusGuardrailsEnabled}
          contentWidthMode={isMobile ? "full" : desktopChatContentWidthMode}
          onOpenCitationSource={(sourceId, excerpt) => {
            const current = useWorkspaceStore.getState()
            if (!workspaceId || current.workspaceId !== workspaceId ||
              current.serverWorkspace?.scopeKey !== workspaceScopeKey) return
            focusWorkspacePane("sources")
            setCitationPreviewRequest({
              workspaceId,
              scopeKey: workspaceScopeKey,
              preview: { sourceId, excerpt }
            })
          }}
          researchWorkspaceCapabilities={researchWorkspaceCapabilities}
          workspaceCapabilities={workspaceCapabilities}
          researchWorkspaceCapabilitiesStale={isResearchWorkspaceCapabilitiesStale(
            researchWorkspaceCapabilities,
            researchWorkspaceCapabilitiesFetchedAt
          )}
          onRefreshResearchWorkspaceCapabilities={
            refreshResearchWorkspaceCapabilitiesIfStale
          }
          onStartWorkspaceTask={openWorkspaceAgentTask}
        />
      )
    },
    {
      key: "studio",
      label: (
        <span className="flex items-center gap-1.5">
          <Sparkles className="h-4 w-4" />
          <span>{t("playground:studio.title", "Studio")}</span>
          {generatedArtifacts.length > 0 && (
            <span className="ml-1 rounded-full border border-border bg-surface2 px-1.5 py-0.5 text-xs text-text">
              {generatedArtifacts.length}
            </span>
          )}
        </span>
      ),
      children: renderStudioPane()
    }
  ]

  function renderSourcesPane(options?: { onHide?: () => void }) {
    return (
      <Suspense
        fallback={<WorkspacePaneFallback testId="workspace-sources-pane" />}
      >
        <SourcesPane
          vectorCommands={vectorCommands}
          vectorAccountUnverified={vectorAccountUnverified}
          onCaptureArticle={webCapture.open}
          citationPreviewRequest={activeCitationPreviewRequest}
          onCitationPreviewOpened={() => setCitationPreviewRequest((current) =>
            current === citationPreviewRequest ? null : current
          )}
          onHide={options?.onHide}
          onOpenTransferSources={openTransferSourcesModal}
          sourceListViewState={sourceListViewState}
          onPatchSourceListViewState={patchSourceListViewState}
          onApplySourceListViewState={applySourceListViewState}
          onResetAdvancedSourceFilters={resetAdvancedSourceFilters}
          sourceSavedViewsController={sourceSavedViewsController}
          onOpenSourceViewOverlay={setSourceViewOverlayRequest}
          statusGuardrailsEnabled={statusGuardrailsEnabled}
          statusProjectionError={workspaceStatusProjectionError}
          researchWorkspaceCapabilities={researchWorkspaceCapabilities}
        />
      </Suspense>
    )
  }

  function renderStudioPane(options?: { onHide?: () => void }) {
    return (
      <Suspense
        fallback={<WorkspacePaneFallback testId="workspace-studio-pane" />}
      >
        <StudioPane
          serverWorkspaceId={linkedQuickNotesWorkspaceId}
          noteWriteWorkspaceId={serverWorkspaceIdentity === workspaceId ? workspaceId : null}
          onHide={options?.onHide}
          onRequestSources={() => focusWorkspacePane("sources")}
          researchWorkspaceCapabilities={researchWorkspaceCapabilities}
          onRefreshResearchWorkspaceCapabilities={
            refreshResearchWorkspaceCapabilitiesIfStale
          }
          onStartWorkspaceTask={openWorkspaceAgentTask}
        />
      </Suspense>
    )
  }

  if (!isStoreHydrated || (!workspaceId && !workspaceRestoreError)) {
    return <ResearchWorkspaceSkeleton isMobile={isMobile} />
  }

  if (!workspaceId && workspaceRestoreError) {
    return <div role="alert" className="m-4 rounded-lg border border-warning/30 p-4">
      <p>{t("playground:workspace.restoreFailed", "Unable to restore your Research Workspace. Check your connection and retry.")}</p>
      <Button className="mt-2" onClick={() => setWorkspaceRestoreAttempt(attempt => attempt + 1)}>
        {t("common:retry", "Retry")}
      </Button>
      <Button className="ml-2 mt-2" onClick={startSeparateWorkspace}>
        {t("playground:workspace.startNewAfterRestoreFailure", "Start new workspace")}
      </Button>
      <p className="mt-2 text-sm text-text-muted">
        {t("playground:workspace.restoreRecoveryChoices", "You can retry restoring your saved workspace or start a separate workspace.")}
      </p>
    </div>
  }

  const tutorialPromptBanner = showTutorialPrompt ? (
    <div className="mx-4 mt-2 flex flex-col gap-3 rounded-lg border border-primary/20 bg-primary/5 px-4 py-3 text-sm md:flex-row md:items-center md:justify-between">
      <div className="min-w-0">
        <p className="font-semibold text-text">
          {t("playground:workspace.firstUseTitle", "Research Workspace")}
        </p>
        <p className="text-xs text-text-muted">
          {t(
            "playground:workspace.firstUseDescription",
            "Collect sources, ask questions, and turn findings into reusable outputs."
          )}
        </p>
      </div>
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => focusWorkspacePane("sources")}
          className="rounded-md border border-primary/40 bg-primary/10 px-3 py-1 text-xs font-medium text-primary hover:bg-primary/20 transition-colors"
        >
          {t("playground:workspace.firstUseAddSources", "Add sources")}
        </button>
        <button
          type="button"
          onClick={handleStartWorkspaceTour}
          className="rounded-md bg-primary px-3 py-1 text-xs font-medium text-white hover:bg-primaryStrong transition-colors"
        >
          {t("playground:workspace.startTour", "Start tour")}
        </button>
        <button
          type="button"
          onClick={() => {
            dismissOnboardingOverlay()
            setShowTutorialPrompt(false)
          }}
          className="rounded-md border border-border px-3 py-1 text-xs text-text-muted hover:bg-surface2 transition-colors"
        >
          {t("common:dismiss", "Dismiss")}
        </button>
      </div>
    </div>
  ) : null
  const deepResearchReturnSourceLabel =
    activeDeepResearchReturnContext?.sourceArtifactTitle ||
    activeDeepResearchReturnContext?.sourceArtifactId ||
    activeDeepResearchReturnContext?.sourceArtifactTemplate ||
    t("playground:studio.deepResearchReturnFallbackSource", "source artifact")
  const deepResearchReturnBanner = activeDeepResearchReturnContext ? (
    <div
      data-testid="workspace-deep-research-return-handoff"
      className="mx-3 mt-2 flex flex-wrap items-center justify-between gap-2 rounded border border-primary/30 bg-primary/10 px-3 py-2.5 text-sm text-text"
      role="status"
      aria-live="polite"
    >
      <span className="min-w-0">
        <span className="font-medium">
          {t(
            "playground:studio.deepResearchReturnReady",
            "Deep Research return ready"
          )}
        </span>
        <span className="mx-1 text-text-subtle">|</span>
        <span className="text-text-muted">
          {t("playground:studio.sourceArtifactLabel", "Source artifact")}:
        </span>{" "}
        <span className="font-medium">{deepResearchReturnSourceLabel}</span>
        <span className="mx-1 text-text-subtle">|</span>
        <span className="text-text-muted">
          {t("playground:studio.deepResearchRunLabel", "Run")}:
        </span>{" "}
        <span className="font-mono text-xs">
          {activeDeepResearchReturnContext.researchRunId}
        </span>
        {activeDeepResearchBundleImportState ? (
          <>
            <span className="mx-1 text-text-subtle">|</span>
            <span
              className={
                activeDeepResearchBundleImportState.status === "failed"
                  ? "text-danger"
                  : "text-text-muted"
              }
            >
              {activeDeepResearchBundleImportState.status === "failed"
                ? t(
                    "playground:studio.deepResearchBundleImportFailedInline",
                    "Bundle could not be imported"
                  )
                : activeDeepResearchBundleImportState.message ||
                  t(
                    "playground:studio.deepResearchBundleImporting",
                    "Importing bundle"
                  )}
              {activeDeepResearchBundleImportState.status === "failed" &&
              activeDeepResearchBundleImportState.message
                ? `: ${activeDeepResearchBundleImportState.message}`
                : ""}
            </span>
          </>
        ) : null}
      </span>
      <div className="flex flex-wrap items-center gap-2">
        <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-text-muted">
          <input
            type="checkbox"
            checked={stageDeepResearchSources}
            onChange={(event) => setStageDeepResearchSources(event.target.checked)}
            disabled={
              activeDeepResearchBundleImportState?.status === "importing" ||
              activeDeepResearchBundleImportState?.status === "imported"
            }
          />
          <span>
            {t(
              "playground:studio.stageDiscoveredSources",
              "Stage discovered sources"
            )}
          </span>
        </label>
        <button
          type="button"
          className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-60"
          disabled={
            activeDeepResearchBundleImportState?.status === "importing" ||
            activeDeepResearchBundleImportState?.status === "imported"
          }
          onClick={handleImportDeepResearchBundle}
        >
          {activeDeepResearchBundleImportState?.status === "importing"
            ? t("playground:studio.importingBundle", "Importing")
            : activeDeepResearchBundleImportState?.status === "imported"
              ? t("playground:studio.bundleImported", "Imported")
              : t("playground:studio.importBundle", "Import bundle")}
        </button>
        <button
          type="button"
          className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-surface2"
          onClick={() => focusWorkspacePane("studio")}
        >
          {t("playground:studio.openStudio", "Open Studio")}
        </button>
      </div>
    </div>
  ) : null

  const focusSkipTarget = (
    event: React.MouseEvent<HTMLAnchorElement>,
    pane: WorkspaceTabKey
  ) => {
    event.preventDefault()
    focusWorkspacePane(pane)
  }

  const migrationUnknownSurfaces =
    workspaceMigrationResult?.localDeletionEligibility?.unknownSurfaces ?? []
  const migrationRetainedSurfaces =
    workspaceMigrationResult?.localDeletionEligibility?.retainedLocalSurfaces ?? []
  const migrationDeletedSurfaces = workspaceMigrationResult?.deletedSurfaceIds ?? []
  const migrationCanRetry =
    Boolean(workspaceMigrationResult) &&
    workspaceMigrationResult?.status !== "deleted"
  const renderMigrationSurfaceList = (
    items: unknown[],
    emptyLabel: string
  ) => {
    if (items.length === 0) {
      return <span className="text-text-subtle">{emptyLabel}</span>
    }
    return (
      <ul className="space-y-1">
        {items.map((item, index) => {
          const label =
            typeof item === "string"
              ? item
              : item && typeof item === "object"
                ? String(
                    (item as { key?: unknown; id?: unknown; storeName?: unknown }).key ??
                      (item as { id?: unknown }).id ??
                      (item as { storeName?: unknown }).storeName ??
                      `surface-${index + 1}`
                  )
                : `surface-${index + 1}`
          return (
            <li key={`${label}-${index}`} className="truncate">
              {label}
            </li>
          )
        })}
      </ul>
    )
  }

  // ADR-145: Max-1-active-banner priority slot so stacked banners never crush
  // the Chat transcript on 1024×768, 900×768, or mobile viewports.
  const hasKnowledgeImportBanner =
    knowledgeImport.attached > 0 ||
    knowledgeImport.failed > 0 ||
    knowledgeImport.importing ||
    Boolean(knowledgeImport.error)
  const knowledgeImportBanner = hasKnowledgeImportBanner ? (
    <div
      role="status"
      className="border-b border-border bg-surface px-3 py-2 text-sm"
    >
      <p>
        {t("playground:workspace.knowledgeImportCounts", {
          defaultValue:
            "Knowledge evidence: {{attached}} attached · {{pending}} pending · {{failed}} failed",
          attached: knowledgeImport.attached,
          pending: knowledgeImport.pending,
          failed: knowledgeImport.failed
        })}
      </p>
      <p className="text-xs text-text-muted">
        {t("playground:workspace.excerptSnapshotNotice", {
          defaultValue:
            "Notes use full versioned snapshots; web results use retrieved excerpts. These copies do not update automatically. Original references, excerpts, and answer qualifications are in the imported note."
        })}
      </p>
      {knowledgeImport.error && <p role="alert">{knowledgeImport.error}</p>}
      {(knowledgeImport.failed > 0 || knowledgeImport.error) && (
        <Button
          size="small"
          disabled={knowledgeImport.importing}
          onClick={() => void knowledgeImport.retry()}
        >
          {t("playground:workspace.retryKnowledgeImports", {
            defaultValue: "Retry unfinished imports"
          })}
        </Button>
      )}
    </div>
  ) : null

  const crossTabSyncBanner =
    statusGuardrailsEnabled && showCrossTabSyncWarning ? (
      <div className="border-b border-border bg-surface px-3 py-2">
        <div
          data-testid="workspace-storage-sync-banner"
          className="flex flex-wrap items-center justify-between gap-2 rounded border border-primary/40 bg-primary/10 px-3 py-2 text-sm text-text"
          role="alert"
          aria-live="assertive"
        >
          <div className="space-y-0.5">
            <span className="font-medium">
              {t(
                "playground:workspace.externalUpdate",
                "This workspace changed in another tab."
              )}
            </span>
            {crossTabChangedFields.length > 0 && (
              <p className="text-xs text-text-muted">
                {t(
                  "playground:workspace.externalUpdateChangedFields",
                  "Changed fields: {{fields}}",
                  {
                    fields: crossTabChangedFields.join(", ")
                  }
                )}
              </p>
            )}
            <p className="text-xs text-text-muted">
              {t(
                "playground:workspace.externalUpdateRecommendation",
                "Recommended: Reload to get the latest version."
              )}
            </p>
            <p className="text-xs text-text-muted">
              {t(
                "playground:workspace.externalUpdateAlternatives",
                "Keep this version ignores the update. Save as new workspace copies your current state."
              )}
            </p>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              className="rounded border border-primary/40 bg-primary px-2 py-1 text-xs font-medium text-white hover:opacity-90"
              onClick={handleReloadWorkspaceFromSyncWarning}
              title={t("playground:workspace.useLatestTooltip", "Discard your changes in this tab and load the version from the other tab")}
            >
              {t("playground:workspace.useLatest", "Reload from other tab")}
            </button>
            <button
              type="button"
              className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-surface2"
              onClick={handleForkWorkspaceFromSyncWarning}
              title={t("playground:workspace.forkCopyTooltip", "Duplicate your current state into a brand-new workspace")}
            >
              {t("playground:workspace.forkCopy", "Save as new workspace")}
            </button>
            <button
              type="button"
              className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-surface2"
              onClick={handleDismissCrossTabSyncWarning}
              title={t("playground:workspace.keepMineTooltip", "Dismiss this notification and keep working with your current version")}
            >
              {t("playground:workspace.keepMine", "Keep this version")}
            </button>
          </div>
        </div>
      </div>
    ) : null

  const storageQuotaBanner =
    statusGuardrailsEnabled && showStorageQuotaWarning ? (
      <div className="border-b border-border bg-surface px-3 py-2">
        <div
          data-testid="workspace-storage-quota-banner"
          className="flex flex-wrap items-center justify-between gap-2 rounded border border-warning/40 bg-warning/10 px-3 py-2 text-sm text-text"
          role="status"
          aria-live="polite"
        >
          <span>
            {t(
              "playground:workspace.storageQuotaExceeded",
              "Workspace data is too large to save locally. Delete older outputs or sources to reduce size."
            )}
          </span>
          <button
            type="button"
            className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-surface2"
            onClick={() => setShowStorageQuotaWarning(false)}
          >
            {t("common:dismiss", "Dismiss")}
          </button>
        </div>
      </div>
    ) : null

  const storageHighUsageBanner =
    statusGuardrailsEnabled && showStorageHighUsageWarning ? (
      <div className="border-b border-border bg-surface px-3 py-2">
        <div
          data-testid="workspace-storage-high-usage-banner"
          className="flex flex-wrap items-center justify-between gap-2 rounded border border-warning/40 bg-warning/10 px-3 py-2 text-sm text-text"
          role="status"
          aria-live="polite"
        >
          <span className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-warning" />
            <span>
              {t(
                "playground:workspace.storageHighUsage",
                "Offline cache is {{percent}}% full. Consider archiving unused workspaces to free browser space.",
                { percent: storageUsagePercent }
              )}
            </span>
          </span>
          <button
            type="button"
            className="rounded border border-border px-2 py-1 text-xs font-medium hover:bg-surface2"
            onClick={() => setStorageHighUsageDismissed(true)}
          >
            {t("common:dismiss", "Dismiss")}
          </button>
        </div>
      </div>
    ) : null

  const prioritizedBannerSlot =
    crossTabSyncBanner ??
    storageQuotaBanner ??
    knowledgeImportBanner ??
    deepResearchReturnBanner ??
    storageHighUsageBanner ??
    tutorialPromptBanner

  const showSources = isMobile ? activeTab === "sources" : leftPaneOpen
  const showStudio = isMobile ? activeTab === "studio" : rightPaneOpen
  const showChat = !isMobile || activeTab === "chat"
  const mobileTabOrder: WorkspaceTabKey[] = ["sources", "chat", "studio"]
  const activeMobileTabIndex = Math.max(0, mobileTabOrder.indexOf(activeTab))

  return (
    <div
      data-testid="research-workspace-root"
      className="relative flex h-full min-h-0 w-full min-w-0 flex-1 flex-col overflow-hidden bg-[radial-gradient(circle_at_top_left,var(--surface-2),var(--bg)_45%)] text-text"
    >
      {messageContextHolder}
      <WebArticleCaptureModal capture={webCapture} />
      <a
        href="#workspace-main-content"
        onClick={(event) => focusSkipTarget(event, "chat")}
        className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-2 focus:z-[60] focus:rounded focus:bg-surface focus:px-3 focus:py-1.5 focus:text-sm focus:shadow-card"
      >
        {t("playground:workspace.skipToMain", "Skip to chat content")}
      </a>
      <a
        href="#workspace-sources-panel"
        onClick={(event) => focusSkipTarget(event, "sources")}
        className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-12 focus:z-[60] focus:rounded focus:bg-surface focus:px-3 focus:py-1.5 focus:text-sm focus:shadow-card"
      >
        {t("playground:workspace.skipToSources", "Skip to sources panel")}
      </a>
      <a
        href="#workspace-studio-panel"
        onClick={(event) => focusSkipTarget(event, "studio")}
        className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-[5.5rem] focus:z-[60] focus:rounded focus:bg-surface focus:px-3 focus:py-1.5 focus:text-sm focus:shadow-card"
      >
        {t("playground:workspace.skipToStudio", "Skip to studio panel")}
      </a>

      <WorkspaceHeader
        hideToggles={isMobile}
        leftPaneOpen={leftPaneOpen}
        rightPaneOpen={rightPaneOpen}
        leftDrawerOpen={leftDrawerOpen}
        rightDrawerOpen={rightDrawerOpen}
        sourcesCount={selectedSourceIds.length}
        outputsCount={generatedArtifacts.length}
        onToggleLeftPane={handleToggleLeftPane}
        onToggleRightPane={handleToggleRightPane}
        onOpenSearch={openGlobalSearch}
        onOpenShortcuts={() => setShowShortcutsModal(true)}
        onOpenSplitWorkspace={handleOpenSplitWorkspace}
        storageUsedBytes={workspaceStorageUsage.usedBytes}
        storageQuotaBytes={workspaceStorageUsage.quotaBytes}
        provenanceEnabled={provenanceEnabled}
        statusGuardrailsEnabled={statusGuardrailsEnabled}
        serverContextRefreshVersion={workspaceStatusProjectionReadyVersion}
        agentTaskHandoffOpenSignal={agentTaskHandoffOpenSignal}
        agentTaskPrefill={agentTaskPrefill}
      />

      <WorkspaceBanner
        banner={workspaceBanner}
        workspaceName={workspaceName}
        isMobile={isMobile}
      />
      {prioritizedBannerSlot}

      <div className={isMobile ? "flex min-h-0 flex-1" : "flex min-h-0 flex-1 gap-2 p-2"}>
        {!isMobile && !leftPaneOpen && (
          <WorkspaceRestoreRailButton
            side="left"
            label={t("playground:workspace.showSources", "Show sources")}
            panelId="workspace-sources-panel"
            testId="workspace-restore-sources"
            onClick={handleRestoreLeftPane}
          />
        )}

        <aside
          id="workspace-sources-panel"
          role={isMobile ? "tabpanel" : "complementary"}
          aria-labelledby={isMobile ? "workspace-mobile-tab-sources" : undefined}
          aria-label={isMobile ? undefined : t("playground:workspace.sourcesPanel", "Sources panel")}
          tabIndex={-1}
          hidden={!showSources}
          className={!showSources ? "hidden" : isMobile
            ? "flex min-h-0 flex-1 flex-col overflow-hidden"
            : "hidden min-h-0 shrink-0 overflow-hidden rounded-xl border border-border/80 bg-surface/90 shadow-card lg:flex lg:flex-col"}
          style={isMobile ? undefined : { width: leftPaneWidth }}
        >
          <VisitedPane visible={showSources || addSourceModalOpen}>
            {!leftDrawerOpen && renderSourcesPane(isMobile ? undefined : {
              onHide: () => setLeftPaneCollapsed(true)
            })}
          </VisitedPane>
        </aside>
        {!isMobile && leftPaneOpen && (
            <PaneResizer
              pane="left"
              width={leftPaneWidth}
              onResize={setLeftPaneWidth}
              onReset={() => setLeftPaneWidth(DEFAULT_LEFT_WIDTH)}
            />
        )}
        <Drawer
          title={
            <span className="flex items-center gap-2">
              <FileText className="h-4 w-4" />
              {t("playground:sources.title", "Sources")}
            </span>
          }
          placement="left"
          onClose={() => setLeftDrawerOpen(false)}
          open={leftDrawerOpen}
          mask={true}
          className="lg:hidden"
          styles={{ wrapper: { width: 320 }, body: { padding: 0 } }}
        >
          {leftDrawerOpen && renderSourcesPane()}
        </Drawer>

        <section
          id="workspace-main-content"
          role={isMobile ? "tabpanel" : "region"}
          aria-label={isMobile ? undefined : t("playground:chat.title", "Research chat")}
          aria-labelledby={isMobile ? "workspace-mobile-tab-chat" : undefined}
          tabIndex={-1}
          hidden={!showChat}
          className={!showChat ? "hidden" : isMobile
            ? "flex min-h-0 flex-1 flex-col overflow-hidden"
            : "flex min-w-0 flex-1 overflow-hidden rounded-xl border border-border/80 bg-surface/90 shadow-card"}
        >
          <VisitedPane visible={showChat}>{mobileTabItems[1].children}</VisitedPane>
        </section>
        {!isMobile && !rightPaneOpen && (
          <WorkspaceRestoreRailButton
            side="right"
            label={t("playground:workspace.showStudio", "Show studio")}
            panelId="workspace-studio-panel"
            testId="workspace-restore-studio"
            onClick={handleRestoreRightPane}
          />
        )}

        {!isMobile && rightPaneOpen && (
            <PaneResizer
              pane="right"
              width={rightPaneWidth}
              onResize={setRightPaneWidth}
              onReset={() => setRightPaneWidth(DEFAULT_RIGHT_WIDTH)}
            />
        )}
        <aside
          id="workspace-studio-panel"
          role={isMobile ? "tabpanel" : "complementary"}
          aria-labelledby={isMobile ? "workspace-mobile-tab-studio" : undefined}
          aria-label={isMobile ? undefined : t("playground:workspace.studioPanel", "Studio panel")}
          tabIndex={-1}
          hidden={!showStudio}
          className={!showStudio ? "hidden" : isMobile
            ? "flex min-h-0 flex-1 flex-col overflow-hidden"
            : "hidden min-h-0 shrink-0 overflow-hidden rounded-xl border border-border/80 bg-surface/90 shadow-card lg:flex lg:flex-col"}
          style={isMobile ? undefined : { width: rightPaneWidth }}
        >
          <VisitedPane visible={showStudio}>
            {!rightDrawerOpen && renderStudioPane(isMobile ? undefined : {
              onHide: () => setRightPaneCollapsed(true)
            })}
          </VisitedPane>
        </aside>
        <Drawer
          title={
            <span className="flex items-center gap-2">
              <Sparkles className="h-4 w-4" />
              {t("playground:studio.title", "Studio")}
            </span>
          }
          placement="right"
          onClose={() => setRightDrawerOpen(false)}
          open={rightDrawerOpen}
          mask={true}
          className="lg:hidden"
          styles={{ wrapper: { width: 360 }, body: { padding: 0 } }}
        >
          {rightDrawerOpen && renderStudioPane()}
        </Drawer>
      </div>

      {isMobile ? (
        <nav
          role="tablist"
          aria-label={t("playground:workspace.mobilePanesLabel", "Workspace panes")}
          data-testid="workspace-mobile-tabs"
          data-active-key={activeTab}
          className="grid h-12 shrink-0 grid-cols-3 border-t border-border bg-surface"
        >
          {mobileTabItems.map((tabItem, index) => {
            const tabKey = tabItem.key as WorkspaceTabKey
            const isSelected = activeTab === tabKey
            return (
              <button
                key={tabKey}
                id={`workspace-mobile-tab-${tabKey}`}
                type="button"
                role="tab"
                aria-selected={isSelected}
                aria-controls={
                  tabKey === "sources"
                    ? "workspace-sources-panel"
                    : tabKey === "studio"
                      ? "workspace-studio-panel"
                      : "workspace-main-content"
                }
                tabIndex={isSelected ? 0 : -1}
                onClick={() => setActiveMobileTab(tabKey)}
                onKeyDown={(event) => {
                  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return
                  event.preventDefault()
                  const delta = event.key === "ArrowRight" ? 1 : -1
                  const nextIndex =
                    (activeMobileTabIndex + delta + mobileTabOrder.length) %
                    mobileTabOrder.length
                  const nextKey = mobileTabOrder[nextIndex]
                  setActiveMobileTab(nextKey)
                  document.getElementById(`workspace-mobile-tab-${nextKey}`)?.focus()
                }}
                className={`flex min-h-12 items-center justify-center border-t-2 px-2 text-xs font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus ${
                  isSelected
                    ? "border-primary bg-primary/5 text-primary"
                    : "border-transparent text-text-muted hover:text-text"
                }`}
              >
                <span data-testid={`tab-label-${tabKey}`}>{tabItem.label}</span>
              </button>
            )
          })}
        </nav>
      ) : (
        <WorkspaceStatusBar
          storageUsedBytes={workspaceStorageUsage.usedBytes}
          storageQuotaBytes={workspaceStorageUsage.quotaBytes}
          activeOperations={activeWorkspaceOperations}
          vectorSearch={vectorSearch}
          statusMessages={workspaceMigrationStatusMessages}
          statusAction={workspaceMigrationStatusAction}
          statusGuardrailsEnabled={statusGuardrailsEnabled}
          workspaceContextStatus={workspaceContextStatus}
        />
      )}

      <Modal
        title={
          <span className="flex items-center gap-2 text-base">
            <Search className="h-4 w-4" />
            {t("playground:search.title", "Search workspace")}
          </span>
        }
        open={globalSearchOpen}
        onCancel={closeGlobalSearch}
        footer={null}
        width={680}
        destroyOnHidden
        afterOpenChange={(open) => {
          if (!open) return
          window.setTimeout(() => {
            globalSearchInputRef.current?.focus()
          }, 0)
        }}
      >
        <div className="space-y-3">
          <Input
            ref={globalSearchInputRef}
            role="combobox"
            aria-expanded={globalSearchResults.length > 0}
            aria-controls="workspace-global-search-listbox"
            aria-activedescendant={
              globalSearchResults[activeSearchResultIndex]
                ? `workspace-search-option-${globalSearchResults[activeSearchResultIndex].id}`
                : undefined
            }
            aria-label={t("playground:search.workspaceLabel", "Search workspace")}
            value={globalSearchQuery}
            onChange={(event) => setGlobalSearchQuery(event.target.value)}
            onKeyDown={handleSearchInputKeyDown}
            placeholder={t(
              "playground:search.placeholder",
              "Search sources, chat, and notes..."
            )}
            prefix={<Search className="h-4 w-4 text-text-muted" />}
            suffix={
              <span className="hidden items-center gap-0.5 text-xs text-text-muted sm:flex">
                <Command className="h-3 w-3" />K
              </span>
            }
          />
          <p className="text-xs text-text-muted mt-0.5">
            {t(
              "playground:search.prefixHint",
              "Tip: Type source: chat: or note: to filter by category"
            )}
          </p>
          <div className="flex items-center gap-1.5">
            <span className="text-xs text-text-subtle">
              {t("playground:search.filterBy", "Filter:")}
            </span>
            {(["source", "chat", "note"] as const).map((domain) => {
              const isActive = globalSearchQuery.trim().toLowerCase().startsWith(`${domain}:`)
              return (
                <button
                  key={domain}
                  type="button"
                  data-testid={`search-filter-chip-${domain}`}
                  onClick={() => {
                    if (isActive) {
                      // Remove prefix
                      setGlobalSearchQuery(
                        globalSearchQuery.replace(new RegExp(`^${domain}:\\s*`, "i"), "")
                      )
                    } else {
                      // Remove any existing prefix and add new one
                      const stripped = globalSearchQuery.replace(/^\w+:\s*/, "")
                      setGlobalSearchQuery(`${domain}: ${stripped}`)
                    }
                    globalSearchInputRef.current?.focus()
                  }}
                  className={`rounded-full px-2 py-0.5 text-[11px] font-medium transition ${
                    isActive
                      ? "bg-primary/15 text-primary"
                      : "bg-surface2 text-text-muted hover:bg-surface2/80 hover:text-text"
                  }`}
                >
                  {getSearchDomainLabel(domain)}
                </button>
              )
            })}
          </div>

          <div
            id="workspace-global-search-listbox"
            role="listbox"
            aria-label={t("playground:search.resultsLabel", "Workspace search results")}
            className="custom-scrollbar max-h-[360px] space-y-1 overflow-y-auto rounded-lg border border-border p-1"
          >
            {globalSearchResults.length === 0 ? (
              <Empty
                image={Empty.PRESENTED_IMAGE_SIMPLE}
                description={
                  <span className="text-text-muted">
                    {globalSearchQuery.trim()
                      ? t(
                          "playground:search.noResults",
                          "No matching sources, messages, or notes."
                        )
                      : t(
                          "playground:search.empty",
                          "Start typing to search this workspace."
                        )}
                  </span>
                }
              >
                {!globalSearchQuery.trim() && (
                  <div className="mt-1 space-y-1 text-xs text-text-subtle">
                    <p>{t("playground:search.exampleTitle", "Quick category filters:")}</p>
                    <div className="flex flex-wrap justify-center gap-1.5">
                      {(
                        [
                          { prefix: "source: ", label: t("playground:search.filterSources", "Filter sources (source:)") },
                          { prefix: "chat: ", label: t("playground:search.filterChat", "Filter chat (chat:)") },
                          { prefix: "note: ", label: t("playground:search.filterNotes", "Filter notes (note:)") }
                        ] as const
                      ).map((hint) => (
                        <button
                          key={hint.prefix}
                          type="button"
                          className="rounded-full border border-border bg-surface2 px-2.5 py-1 text-xs text-text hover:bg-surface"
                          onClick={() => {
                            setGlobalSearchQuery(hint.prefix)
                            globalSearchInputRef.current?.focus()
                          }}
                        >
                          {hint.label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </Empty>
            ) : (
              globalSearchResults.map((result, index) => {
                const isActive = index === activeSearchResultIndex
                return (
                  <button
                    key={result.id}
                    id={`workspace-search-option-${result.id}`}
                    role="option"
                    type="button"
                    onClick={() => focusSearchResult(result)}
                    className={`w-full rounded-md border px-3 py-2 text-left transition ${
                      isActive
                        ? "border-primary/40 bg-primary/10"
                        : "border-border hover:bg-surface2"
                    }`}
                    aria-selected={isActive}
                  >
                    <div className="mb-0.5 flex items-center justify-between gap-2">
                      <span className="truncate text-sm font-medium text-text">
                        {result.title}
                      </span>
                      <span className="shrink-0 text-[11px] font-medium uppercase tracking-wide text-text-muted">
                        {getSearchDomainLabel(result.domain)}
                      </span>
                    </div>
                    <p className="truncate text-xs text-text-muted">{result.subtitle}</p>
                    {result.snippet && (
                      <p className="mt-1 line-clamp-2 text-xs text-text-subtle">
                        {result.snippet}
                      </p>
                    )}
                  </button>
                )
              })
            )}
          </div>
        </div>
      </Modal>

      <Modal
        title={t(
          "playground:workspace.migrationRecoveryDetails",
          "Migration recovery details"
        )}
        open={workspaceMigrationDetailsOpen}
        onCancel={() => setWorkspaceMigrationDetailsOpen(false)}
        destroyOnHidden
        footer={[
          <Button key="close" onClick={() => setWorkspaceMigrationDetailsOpen(false)}>
            {t("common:close", "Close")}
          </Button>,
          ...(migrationCanRetry
            ? [
                <Button
                  key="retry"
                  type="primary"
                  onClick={() => {
                    setWorkspaceMigrationDetailsOpen(false)
                    retryWorkspaceMigration()
                  }}
                >
                  {t(
                    "playground:workspace.retryMigrationCheck",
                    "Retry migration check"
                  )}
                </Button>
              ]
            : [])
        ]}
      >
        {workspaceMigrationResult ? (
          <div
            data-testid="workspace-migration-recovery-details"
            className="space-y-4 text-sm text-text"
          >
            <p className="text-text-muted">{workspaceMigrationResult.message}</p>
            <dl className="grid grid-cols-[minmax(120px,0.42fr)_1fr] gap-x-3 gap-y-2">
              <dt className="text-text-muted">
                {t("playground:workspace.migrationResult", "Result")}
              </dt>
              <dd>{workspaceMigrationResult.status}</dd>
              <dt className="text-text-muted">
                {t("playground:workspace.migrationId", "Migration ID")}
              </dt>
              <dd className="break-all">
                {workspaceMigrationResult.migrationId ||
                  t("playground:workspace.notAvailable", "Not available")}
              </dd>
              <dt className="text-text-muted">
                {t("playground:workspace.manifestHash", "Manifest hash")}
              </dt>
              <dd className="break-all">
                {workspaceMigrationResult.manifestHash ||
                  t("playground:workspace.notAvailable", "Not available")}
              </dd>
              <dt className="text-text-muted">
                {t("playground:workspace.serverReceipt", "Server receipt")}
              </dt>
              <dd>
                {workspaceMigrationResult.serverMigration
                  ? t(
                      "playground:workspace.serverReceiptSaved",
                      "Server receipt saved"
                    )
                  : t("playground:workspace.noServerReceipt", "No server receipt")}
              </dd>
              <dt className="text-text-muted">
                {t("playground:workspace.serverStatus", "Server status")}
              </dt>
              <dd>
                {workspaceMigrationResult.serverMigration?.status ||
                  t("playground:workspace.noServerReceipt", "No server receipt")}
              </dd>
              <dt className="text-text-muted">
                {t(
                  "playground:workspace.clientDeletionEligible",
                  "Client deletion eligible"
                )}
              </dt>
              <dd>
                {workspaceMigrationResult.localDeletionEligibility?.eligible ||
                workspaceMigrationResult.status === "deleted"
                  ? t("common:yes", "Yes")
                  : t("common:no", "No")}
              </dd>
            </dl>

            <div className="grid gap-3 md:grid-cols-3">
              <section className="rounded-md border border-border p-3">
                <h3 className="mb-2 text-xs font-semibold uppercase text-text-muted">
                  {t("playground:workspace.deletedSurfaces", "Deleted surfaces")}
                </h3>
                {renderMigrationSurfaceList(
                  migrationDeletedSurfaces,
                  t(
                    "playground:workspace.noLocalContentDeleted",
                    "No local content deleted"
                  )
                )}
              </section>
              <section className="rounded-md border border-border p-3">
                <h3 className="mb-2 text-xs font-semibold uppercase text-text-muted">
                  {t(
                    "playground:workspace.retainedLocalSurfaces",
                    "Retained local surfaces"
                  )}
                </h3>
                {renderMigrationSurfaceList(
                  migrationRetainedSurfaces,
                  t(
                    "playground:workspace.noRetainedKnownSurfaces",
                    "No retained known surfaces"
                  )
                )}
              </section>
              <section className="rounded-md border border-border p-3">
                <h3 className="mb-2 text-xs font-semibold uppercase text-text-muted">
                  {t(
                    "playground:workspace.unknownLocalSurfaces",
                    "Unknown local surfaces"
                  )}
                </h3>
                {renderMigrationSurfaceList(
                  migrationUnknownSurfaces,
                  t("playground:workspace.noUnknownSurfaces", "No unknown surfaces")
                )}
              </section>
            </div>
          </div>
        ) : (
          <p className="text-sm text-text-muted">
            {t(
              "playground:workspace.noMigrationDetails",
              "No migration recovery details are available for this workspace."
            )}
          </p>
        )}
      </Modal>

      <TransferSourcesModal
        open={transferSourcesRequest !== null}
        request={transferSourcesRequest}
        onCancel={closeTransferSourcesModal}
      />

      <SourceViewOverlayHost
        controller={sourceSavedViewsController}
        request={sourceViewOverlayRequest}
        onRequestHandled={() => setSourceViewOverlayRequest(null)}
      />

      <WorkspaceShortcutsModal
        open={showShortcutsModal}
        onClose={() => setShowShortcutsModal(false)}
        includeShowShortcutsShortcut
      />

      {showWorkspaceTransitionCue && (
        <div
          data-testid="workspace-switch-transition"
          className="pointer-events-none absolute inset-0 z-50 flex items-center justify-center bg-bg/60 backdrop-blur-[1px]"
        >
          <div className="rounded-md border border-border bg-surface px-4 py-2 text-sm text-text shadow-card">
            <span className="mr-2 inline-block h-3.5 w-3.5 animate-spin rounded-full border border-primary border-t-transparent align-[-2px] motion-reduce:animate-none" />
            {t("playground:workspace.switching", "Switching workspace...")}
          </div>
        </div>
      )}
    </div>
  )
}

export const ResearchWorkspace: React.FC = () => (
  <ResearchWorkspaceErrorBoundary>
    <ResearchWorkspaceBody />
  </ResearchWorkspaceErrorBoundary>
)

export default ResearchWorkspace
