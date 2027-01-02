import { servicePromptAuthorityKey } from "@/services/tldw/domains/service-prompts";
import {
  createNotesGraphAuthorityScope,
  useNotesGraphAuthorityScope,
} from "@/components/Notes/hooks/useNotesGraphAuthorityScope";
/**
 * KnowledgeQAProvider - Context provider for Knowledge QA state management
 */

import React, {
  createContext,
  useContext,
  useReducer,
  useCallback,
  useMemo,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react"
import { useTranslation } from "react-i18next"
import { serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import { removeLocalCopyOfServerChat } from "@/components/Sidepanel/Chat/tab-conversation-actions"
import { useInRouterContext, useLocation } from "react-router-dom"
import { parseKnowledgeScope } from "@/utils/knowledge-scope-handoff"
import { smoothScrollBehavior } from "@/utils/reduced-motion"
import { useStorage } from "@plasmohq/storage/hook"
import type {
  KnowledgeQAState,
  KnowledgeQAActions,
  KnowledgeQAContextValue,
  RagResult,
  RagContextData,
  SearchHistoryItem,
  KnowledgeQAMessage,
  KnowledgeQAThread,
  CitationRef,
  KnowledgeAnswerTrustState,
  KnowledgeTrustMetadata,
  KnowledgeTrustReasonCode,
  EvidenceOrigin,
  SearchRuntimeDetails,
  KnowledgeSourceStatus,
  KnowledgeSourceHealthState,
  QueryStage,
  ScopeSnapshot,
  PinnedSourceFilters,
  ThreadHydrationResult,
  ExtensionKnowledgeFailureState,
} from "./types"
import {
  DEFAULT_RAG_SETTINGS,
  applyRagPreset,
  buildRagSearchRequest,
  type RagSearchMode,
  type RagSettings,
  type RagPresetName,
} from "@/services/rag/unified-rag"
import { createKnowledgeQaClient } from "./knowledgeQaClient"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { KNOWLEDGE_QA_KEYWORD } from "./constants"
import { trackKnowledgeQaSearchMetric } from "@/utils/knowledge-qa-search-metrics"
import { createStreamingUpdateScheduler } from "@/utils/streaming-update-scheduler"
import { getKnowledgeQaHistoryStorageKey, getKnowledgeQaStorageScopeKey, persistKnowledgeQaHistory } from "./historyStorage"
import { useKnowledgeQAAuthority } from "./hooks/useKnowledgeQAAuthority"
import { isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import {
  getKnowledgeQaSearchErrorLogCode,
  mapKnowledgeQaSearchErrorMessage,
} from "./errorMessages"
import { truncateAnswerPreview } from "./historyUtils"
import {
  EMPTY_SOURCE_HEALTH_STATE,
  normalizeKnowledgeSourceHealth,
} from "./sourceHealth"
import {
  isKnowledgeAnswerTrustState,
  normalizeKnowledgeAnswerTrust,
} from "./trustState"
import { validateKnowledgeResultScope } from "./scopeValidation"
import {
  RagTerminalStreamError,
  mayReplayNonStream,
  parseRagTerminalEvent,
  type RagTerminalEvent,
} from "@/services/rag/stream-contract"
import {
  getEvidenceOrigin,
  getMeasuredRelevance,
  getOriginalResultIndex,
  hasLowMeasuredRelevance,
  getResultChunkId,
  getResultEvidenceText,
  getResultSourceId,
  getResultSourceStatus,
  getResultUnavailableReason,
} from "./sourceListUtils"

const LOCAL_THREAD_PREFIX = "local-"
const DEFAULT_CHARACTER_NAME = "Helpful AI Assistant"
const RAG_QUERY_MAX_LENGTH = 20000
const VALID_WEB_FALLBACK_MERGE_STRATEGIES = ["prepend", "append", "interleave"] as const
const VALID_RAG_SEARCH_MODES: ReadonlyArray<RagSearchMode> = ["fts", "vector", "hybrid"]

function isValidWebFallbackMergeStrategy(
  value: string
): value is RagSettings["web_fallback_merge_strategy"] {
  return VALID_WEB_FALLBACK_MERGE_STRATEGIES.includes(
    value as RagSettings["web_fallback_merge_strategy"]
  )
}

function isValidRagSearchMode(value: string): value is RagSearchMode {
  return VALID_RAG_SEARCH_MODES.includes(value as RagSearchMode)
}

type CreateThreadOptions = {
  parentConversationId?: string
  forkedFromMessageId?: string
  shouldActivate?: () => boolean
  cleanupRemoteIfSkipped?: boolean
}
const KNOWLEDGE_QA_SETTINGS_OVERRIDES: Partial<RagSettings> = {
  enable_web_fallback: true,
  parent_context_size: 100,
  agentic_time_budget_sec: 30,
  agentic_max_redundancy: 1,
}

// Initial state
const initialState: KnowledgeQAState = {
  query: "",
  resultQuery: null,
  isSearching: false,
  hasSearched: false,
  results: [],
  answer: null,
  citations: [],
  answerTrustState: "unknown_trust",
  answerTrustReasonCodes: [],
  answerEvidenceOrigin: null,
  extensionFailureState: null,
  completedGenerationEnabled: null,
  searchDetails: null,
  error: null,
  queryWarning: null,

  currentThreadId: null,
  isLocalOnlyThread: false,
  messages: [],
  threads: [],

  preset: "balanced",
  settings: { ...DEFAULT_RAG_SETTINGS, ...KNOWLEDGE_QA_SETTINGS_OVERRIDES },
  expertMode: false,

  searchHistory: [],
  historySidebarOpen: false,

  settingsPanelOpen: false,
  focusedSourceIndex: null,
  evidenceRailOpen: false,
  evidenceRailTab: "sources",
  queryStage: "idle",
  lastSearchScope: null,
  pinnedSourceFilters: {
    mediaIds: [],
    noteIds: [],
  },
  sourceHealth: EMPTY_SOURCE_HEALTH_STATE,
}

const isLocalThreadId = (id: string | null | undefined) =>
  Boolean(id && id.startsWith(LOCAL_THREAD_PREFIX))

type ResultsPayload = {
  clarificationRequired?: boolean
  query: string | null
  scope: ScopeSnapshot | null
  completedGenerationEnabled?: boolean | null
  results: RagResult[]
  answer: string | null
  citations: CitationRef[]
  answerTrustState: KnowledgeAnswerTrustState
  answerTrustReasonCodes?: KnowledgeTrustReasonCode[]
  answerEvidenceOrigin?: EvidenceOrigin | null
}

function sliceMessagesForBranch(
  messages: KnowledgeQAMessage[],
  fromUserMessageId: string
): KnowledgeQAMessage[] {
  if (!fromUserMessageId) return []
  const userIndex = messages.findIndex(
    (message) => message.id === fromUserMessageId && message.role === "user"
  )
  if (userIndex < 0) return []

  let branchEndExclusive = messages.length
  for (let index = userIndex + 1; index < messages.length; index += 1) {
    if (messages[index].role === "user") {
      branchEndExclusive = index
      break
    }
  }

  return messages.slice(0, branchEndExclusive)
}

// Action types
type Action =
  | { type: "SET_QUERY"; payload: string }
  | { type: "SET_QUERY_WARNING"; payload: string | null }
  | { type: "SET_SEARCHING"; payload: boolean }
  | { type: "SET_RESULTS"; payload: ResultsPayload }
  | { type: "SET_PARTIAL_RESULTS"; payload: ResultsPayload & { scope: ScopeSnapshot } }
  | { type: "SET_EXTENSION_FAILURE_STATE"; payload: ExtensionKnowledgeFailureState | null }
  | { type: "MARK_SYNC_FAILED" }
  | {
      type: "MARK_SYNC_SUCCEEDED"
      payload: {
        answerTrustState: KnowledgeAnswerTrustState
        answerTrustReasonCodes: KnowledgeTrustReasonCode[]
        answerEvidenceOrigin: EvidenceOrigin | null
      }
    }
  | { type: "SET_SEARCH_DETAILS"; payload: SearchRuntimeDetails | null }
  | { type: "SET_ERROR"; payload: string | null }
  | { type: "CANCEL_SEARCH" }
  | { type: "CLEAR_RESULTS" }
  | { type: "SET_THREAD_ID"; payload: string | null }
  | { type: "SET_LOCAL_ONLY_THREAD"; payload: boolean }
  | { type: "SET_MESSAGES"; payload: KnowledgeQAMessage[] }
  | { type: "ADD_MESSAGE"; payload: KnowledgeQAMessage }
  | { type: "SET_THREADS"; payload: KnowledgeQAThread[] }
  | { type: "ADD_THREAD"; payload: KnowledgeQAThread }
  | { type: "SET_PRESET"; payload: RagPresetName }
  | {
      type: "HYDRATE_DEFAULTS"
      payload: { preset: RagPresetName; settings: RagSettings }
    }
  | { type: "SET_SETTINGS"; payload: RagSettings }
  | { type: "UPDATE_SETTING"; payload: { key: keyof RagSettings; value: unknown } }
  | { type: "TOGGLE_EXPERT_MODE" }
  | { type: "SET_SEARCH_HISTORY"; payload: SearchHistoryItem[] }
  | { type: "ADD_HISTORY_ITEM"; payload: SearchHistoryItem }
  | { type: "UPDATE_HISTORY_ITEM"; payload: { id: string; patch: Partial<SearchHistoryItem> } }
  | { type: "REMOVE_HISTORY_ITEM"; payload: string }
  | { type: "TOGGLE_HISTORY_PIN"; payload: string }
  | { type: "SET_SETTINGS_PANEL_OPEN"; payload: boolean }
  | { type: "SET_HISTORY_SIDEBAR_OPEN"; payload: boolean }
  | { type: "SET_FOCUSED_SOURCE"; payload: number | null }
  | { type: "SET_EVIDENCE_RAIL_OPEN"; payload: boolean }
  | { type: "SET_EVIDENCE_RAIL_TAB"; payload: "sources" | "details" }
  | { type: "SET_QUERY_STAGE"; payload: QueryStage }
  | { type: "SET_PINNED_SOURCE_FILTERS"; payload: PinnedSourceFilters }
  | { type: "SET_SOURCE_HEALTH_LOADING" }
  | { type: "SET_SOURCE_HEALTH"; payload: KnowledgeSourceHealthState }
  | { type: "SET_SOURCE_HEALTH_ERROR"; payload: string }
  | {
      type: "HYDRATE_RESTORED_SCOPE"
      payload: {
        preset?: RagPresetName
        settingsSnapshot?: Partial<RagSettings> | null
      }
    }

// Reducer
function reducer(state: KnowledgeQAState, action: Action): KnowledgeQAState {
  switch (action.type) {
    case "SET_QUERY":
      return { ...state, query: action.payload, queryWarning: null }
    case "SET_QUERY_WARNING":
      return { ...state, queryWarning: action.payload }
    case "SET_SEARCHING":
      return {
        ...state,
        isSearching: action.payload,
        error: action.payload ? null : state.error,
      }
    case "SET_RESULTS":
      return {
        ...state,
        results: action.payload.results,
        resultQuery: action.payload.query,
        lastSearchScope: action.payload.scope,
        completedGenerationEnabled: action.payload.completedGenerationEnabled ?? null,
        answer: action.payload.answer,
        citations: action.payload.citations,
        answerTrustState: action.payload.answerTrustState,
        answerTrustReasonCodes: action.payload.answerTrustReasonCodes ?? [],
        answerEvidenceOrigin: action.payload.answerEvidenceOrigin ?? null,
        extensionFailureState:
          action.payload.answerTrustState === "unsynced_local_result"
            ? "search_succeeded_sync_failed"
            : null,
        hasSearched: true,
        isSearching: false,
        queryStage: action.payload.clarificationRequired ? "clarification" : "complete",
      }
    case "SET_PARTIAL_RESULTS":
      return {
        ...state,
        results: action.payload.results,
        resultQuery: action.payload.query,
        lastSearchScope: action.payload.scope,
        answer: action.payload.answer,
        citations: action.payload.citations,
        answerTrustState: action.payload.answerTrustState,
        answerTrustReasonCodes: action.payload.answerTrustReasonCodes ?? [],
        answerEvidenceOrigin: action.payload.answerEvidenceOrigin ?? null,
        extensionFailureState:
          action.payload.answerTrustState === "unsynced_local_result"
            ? "search_succeeded_sync_failed"
            : state.extensionFailureState,
        hasSearched: true,
        isSearching: true,
      }
    case "SET_EXTENSION_FAILURE_STATE":
      return { ...state, extensionFailureState: action.payload }
    case "MARK_SYNC_FAILED":
      return {
        ...state,
        isLocalOnlyThread: true,
        answerTrustState: "unsynced_local_result",
        answerTrustReasonCodes: [],
        answerEvidenceOrigin: null,
        extensionFailureState: "search_succeeded_sync_failed",
      }
    case "MARK_SYNC_SUCCEEDED":
      return {
        ...state,
        isLocalOnlyThread: false,
        answerTrustState: action.payload.answerTrustState,
        answerTrustReasonCodes: action.payload.answerTrustReasonCodes,
        answerEvidenceOrigin: action.payload.answerEvidenceOrigin,
        extensionFailureState: null,
      }
    case "SET_SEARCH_DETAILS":
      return { ...state, searchDetails: action.payload }
    case "SET_ERROR":
      return {
        ...state,
        error: action.payload,
        answerTrustState: action.payload ? "failed_search" : state.answerTrustState,
        answerTrustReasonCodes: action.payload ? [] : state.answerTrustReasonCodes,
        answerEvidenceOrigin: action.payload ? null : state.answerEvidenceOrigin,
        extensionFailureState: action.payload ? "search_failed" : null,
        hasSearched: action.payload !== null || state.hasSearched,
        isSearching: false,
        queryStage: action.payload ? "error" : "idle",
      }
    case "CANCEL_SEARCH":
      return {
        ...state,
        error: null,
        hasSearched: true,
        isSearching: false,
        queryStage: "cancelled",
        answerTrustState:
          state.answerTrustState === "failed_search" ? "unknown_trust" : state.answerTrustState,
        extensionFailureState:
          state.extensionFailureState === "search_failed" ? null : state.extensionFailureState,
      }
    case "CLEAR_RESULTS":
      return {
        ...state,
        resultQuery: null,
        lastSearchScope: null,
        results: [],
        completedGenerationEnabled: null,
        answer: null,
        citations: [],
        answerTrustState: "unknown_trust",
        answerTrustReasonCodes: [],
        answerEvidenceOrigin: null,
        extensionFailureState: null,
        searchDetails: null,
        error: null,
        queryWarning: null,
        hasSearched: false,
        isSearching: false,
        queryStage: "idle",
        pinnedSourceFilters: {
          mediaIds: [],
          noteIds: [],
        },
      }
    case "SET_THREAD_ID":
      return { ...state, currentThreadId: action.payload }
    case "SET_LOCAL_ONLY_THREAD":
      return { ...state, isLocalOnlyThread: action.payload }
    case "SET_MESSAGES":
      return { ...state, messages: action.payload }
    case "ADD_MESSAGE":
      return { ...state, messages: [...state.messages, action.payload] }
    case "SET_THREADS":
      return { ...state, threads: action.payload }
    case "ADD_THREAD":
      return { ...state, threads: [action.payload, ...state.threads] }
    case "SET_PRESET": {
      const presetSettings =
        action.payload === "custom"
          ? state.settings
          : applyRagPreset(action.payload as Exclude<RagPresetName, "custom">)
      return {
        ...state,
        preset: action.payload,
        settings:
          action.payload === "custom"
            ? state.settings
            : {
                ...presetSettings,
                ...KNOWLEDGE_QA_SETTINGS_OVERRIDES,
                sources: state.settings.sources,
                include_media_ids: state.settings.include_media_ids,
                include_note_ids: state.settings.include_note_ids,
                collection_id: state.settings.collection_id,
                keyword_filter: state.settings.keyword_filter,
                generation_provider: state.settings.generation_provider,
                generation_model: state.settings.generation_model,
                enable_web_fallback: state.settings.enable_web_fallback,
              },
      }
    }
    case "HYDRATE_DEFAULTS":
      return {
        ...state,
        preset: action.payload.preset,
        settings: action.payload.settings,
      }
    case "SET_SETTINGS":
      return { ...state, settings: action.payload, preset: "custom" }
    case "UPDATE_SETTING":
      return {
        ...state,
        settings: { ...state.settings, [action.payload.key]: action.payload.value },
        preset: "custom",
      }
    case "TOGGLE_EXPERT_MODE":
      return { ...state, expertMode: !state.expertMode }
    case "SET_SEARCH_HISTORY":
      return { ...state, searchHistory: action.payload }
    case "ADD_HISTORY_ITEM":
      return { ...state, searchHistory: [action.payload, ...state.searchHistory.slice(0, 99)] }
    case "UPDATE_HISTORY_ITEM":
      return {
        ...state,
        searchHistory: state.searchHistory.map((item) =>
          item.id === action.payload.id
            ? { ...item, ...action.payload.patch }
            : item
        ),
      }
    case "REMOVE_HISTORY_ITEM":
      return { ...state, searchHistory: state.searchHistory.filter((h) => h.id !== action.payload) }
    case "TOGGLE_HISTORY_PIN":
      return {
        ...state,
        searchHistory: state.searchHistory.map((item) =>
          item.id === action.payload
            ? { ...item, pinned: !item.pinned }
            : item
        ),
      }
    case "SET_SETTINGS_PANEL_OPEN":
      return { ...state, settingsPanelOpen: action.payload }
    case "SET_HISTORY_SIDEBAR_OPEN":
      return { ...state, historySidebarOpen: action.payload }
    case "SET_FOCUSED_SOURCE":
      return { ...state, focusedSourceIndex: action.payload }
    case "SET_EVIDENCE_RAIL_OPEN":
      return { ...state, evidenceRailOpen: action.payload }
    case "SET_EVIDENCE_RAIL_TAB":
      return { ...state, evidenceRailTab: action.payload }
    case "SET_QUERY_STAGE":
      return { ...state, queryStage: action.payload }
    case "SET_PINNED_SOURCE_FILTERS":
      return { ...state, pinnedSourceFilters: action.payload }
    case "SET_SOURCE_HEALTH_LOADING":
      return {
        ...state,
        sourceHealth: {
          ...state.sourceHealth,
          loading: true,
          error: null,
        },
      }
    case "SET_SOURCE_HEALTH":
      return { ...state, sourceHealth: action.payload }
    case "SET_SOURCE_HEALTH_ERROR":
      return {
        ...state,
        sourceHealth: {
          ...state.sourceHealth,
          loading: false,
          error: action.payload,
        },
      }
    case "HYDRATE_RESTORED_SCOPE": {
      const { nextPreset, nextSettings } = resolveHydratedScopeState(
        state.preset,
        state.settings,
        action.payload
      )
      return {
        ...state,
        preset: nextPreset,
        settings: nextSettings,
      }
    }
    default:
      return state
  }
}

// Context
const KnowledgeQAContext = createContext<KnowledgeQAContextValue | null>(null)

// Parse citation indices from generated answer [1], [2], etc.
function parseCitations(answer: string, results: RagResult[], useOriginalIndexes = false): CitationRef[] {
  const citationMatches = answer.match(/\[(\d+)\]/g) || []
  const indices = citationMatches
    .map((m) => parseInt(m.replace(/[\[\]]/g, ""), 10))
    .filter((i) => i >= 1)

  const uniqueIndices = [...new Set(indices)]
  return uniqueIndices.flatMap((index) => {
    const matches = useOriginalIndexes
      ? results.filter((result, position) => getOriginalResultIndex(result, position) + 1 === index)
      : results.slice(index - 1, index)
    if (matches.length !== 1) return []
    const [result] = matches
    return [{ index, documentId: result.id || `doc_${index}`, excerpt: result.content || result.text }]
  })
}

function normalizeAnswerText(value: unknown): string | null {
  if (typeof value !== "string") return null
  return value.trim().length > 0 ? value : null
}

function normalizeMessageRole(role: unknown): KnowledgeQAMessage["role"] {
  const normalized = String(role ?? "").toLowerCase()
  if (normalized === "assistant" || normalized === "user" || normalized === "system") {
    return normalized
  }
  return "system"
}

function normalizeMessagesWithContext(
  payload: unknown,
  threadId: string
): KnowledgeQAMessage[] {
  if (!Array.isArray(payload)) return []

  return payload
    .map((entry, index) => {
      if (!entry || typeof entry !== "object") return null
      const candidate = entry as Record<string, unknown>
      const idRaw = candidate.id
      const id =
        typeof idRaw === "string" && idRaw.length > 0
          ? idRaw
          : `thread-message-${index + 1}`
      const content =
        typeof candidate.content === "string"
          ? candidate.content
          : String(candidate.content ?? "")
      const timestampCandidate = [
        candidate.timestamp,
        candidate.created_at,
        candidate.createdAt,
        candidate.updated_at,
      ].find((value) => typeof value === "string" && value.length > 0)
      const ragContextRaw = candidate.ragContext ?? candidate.rag_context

      return {
        id,
        conversationId: threadId,
        role: normalizeMessageRole(candidate.role ?? candidate.sender),
        content,
        timestamp:
          typeof timestampCandidate === "string"
            ? timestampCandidate
            : new Date().toISOString(),
        ragContext:
          ragContextRaw && typeof ragContextRaw === "object"
            ? (ragContextRaw as RagContextData)
            : undefined,
      } as KnowledgeQAMessage
    })
    .filter((message): message is KnowledgeQAMessage => message != null)
}

function mapRagContextDocumentsToResults(
  retrievedDocuments: unknown
): RagResult[] {
  if (!Array.isArray(retrievedDocuments)) return []

  return retrievedDocuments.map((document, index) => {
    const doc = document as Record<string, unknown>
    const metadata =
      doc?.metadata && typeof doc.metadata === "object" && !Array.isArray(doc.metadata)
        ? (doc.metadata as Record<string, unknown>)
        : {}
    const sourceId =
      typeof doc?.source_id === "string"
        ? doc.source_id
        : typeof metadata.source_id === "string"
          ? metadata.source_id
          : undefined
    const chunkId =
      typeof doc?.chunk_id === "string"
        ? doc.chunk_id
        : typeof metadata.chunk_id === "string"
          ? metadata.chunk_id
          : undefined
    const evidenceOrigin =
      typeof doc?.evidence_origin === "string"
        ? doc.evidence_origin
        : typeof metadata.evidence_origin === "string"
          ? metadata.evidence_origin
          : undefined
    const sourceStatus =
      typeof doc?.source_status === "string"
        ? doc.source_status
        : typeof metadata.source_status === "string"
          ? metadata.source_status
          : undefined
    const unavailableReason =
      typeof doc?.unavailable_reason === "string"
        ? doc.unavailable_reason
        : typeof metadata.unavailable_reason === "string"
          ? metadata.unavailable_reason
          : undefined
    return {
      id:
        typeof doc?.id === "string" && doc.id.length > 0
          ? doc.id
          : `doc-${index + 1}`,
      sourceId,
      chunkId,
      evidenceOrigin,
      sourceStatus,
      unavailableReason,
      score: typeof doc?.score === "number" ? doc.score : undefined,
      score_kind: doc?.score_kind === "relevance_probability" ? "relevance_probability" : "ranking",
      content:
        typeof doc?.excerpt === "string"
          ? doc.excerpt
          : typeof doc?.content === "string"
            ? doc.content
            : undefined,
      text:
        typeof doc?.excerpt === "string"
          ? doc.excerpt
          : typeof doc?.text === "string"
            ? doc.text
            : undefined,
      metadata: {
        ...metadata,
        title:
          typeof doc?.title === "string" ? doc.title : `Source ${index + 1}`,
        source:
          typeof doc?.source === "string"
            ? doc.source
            : typeof doc?.source_type === "string"
              ? doc.source_type
              : undefined,
        source_id: sourceId,
        source_type:
          typeof doc?.source_type === "string" ? doc.source_type : undefined,
        chunk_id: chunkId,
        evidence_origin: evidenceOrigin,
        source_status: sourceStatus,
        unavailable_reason: unavailableReason,
        url: typeof doc?.url === "string" ? doc.url : undefined,
        page_number:
          typeof doc?.page_number === "number" ? doc.page_number : undefined,
        page_spans: Array.isArray(doc?.page_spans) ? doc.page_spans : metadata.page_spans,
        start_char: typeof doc?.start_char === "number" ? doc.start_char : metadata.start_char,
        end_char: typeof doc?.end_char === "number" ? doc.end_char : metadata.end_char,
      },
    } as RagResult
  })
}

function buildHistorySourceStatusFromResults(
  results: RagResult[]
): Record<string, KnowledgeSourceStatus> | undefined {
  const sourceStatus: Record<string, KnowledgeSourceStatus> = {}
  results.forEach((result) => {
    const sourceType = result.sourceType || result.metadata?.source_type || "unknown"
    const status = getResultSourceStatus(result) ?? "searched"
    const existing = sourceStatus[sourceType]
    if (existing) {
      existing.count += 1
      if (existing.status === "searched" && status !== "searched") {
        existing.status = status
      }
      return
    }
    sourceStatus[sourceType] = { status, count: 1 }
  })
  return Object.keys(sourceStatus).length > 0 ? sourceStatus : undefined
}

function deriveThreadHydrationState(messages: KnowledgeQAMessage[]): {
  clarificationRequired?: boolean
  query: string | null
  answer: string | null
  results: RagResult[]
  citations: CitationRef[]
  answerTrustState: KnowledgeAnswerTrustState
  answerTrustReasonCodes: KnowledgeTrustReasonCode[]
  answerEvidenceOrigin: EvidenceOrigin | null
  answerPreview?: string
  sourcesCount: number
  settingsSnapshot?: Partial<RagSettings> | null
  sourceStatus?: Record<string, KnowledgeSourceStatus>
} | null {
  if (messages.length === 0) return null

  const latestUserMessage = [...messages]
    .reverse()
    .find((message) => message.role === "user")
  const assistantMessages = messages.filter((message) => message.role === "assistant")
  const latestAssistantWithContext = [...assistantMessages]
    .reverse()
    .find((message) => message.ragContext)
  const latestAssistantMessage =
    latestAssistantWithContext || assistantMessages[assistantMessages.length - 1]

  if (!latestAssistantMessage) {
    return {
      query: latestUserMessage?.content || null,
      answer: null,
      results: [],
      citations: [],
      answerTrustState: "unknown_trust",
      answerTrustReasonCodes: [],
      answerEvidenceOrigin: null,
      sourcesCount: 0,
      settingsSnapshot: null,
    }
  }

  const ragContext = latestAssistantMessage.ragContext
  const results = mapRagContextDocumentsToResults(ragContext?.retrieved_documents)
  const answer =
    normalizeAnswerText(ragContext?.generated_answer) ??
    normalizeAnswerText(latestAssistantMessage.content)
  const citations = answer ? parseCitations(answer, results, true) : []
  const storedTrustState = isKnowledgeAnswerTrustState(ragContext?.trust_state)
    ? ragContext.trust_state
    : null
  const storedReasonCodes = Array.isArray(ragContext?.trust_reason_codes)
    ? ragContext.trust_reason_codes.filter(
        (value): value is KnowledgeTrustReasonCode => typeof value === "string"
      )
    : []
  const storedEvidenceOrigin =
    ragContext?.trust_evidence_origin === "local_library" ||
    ragContext?.trust_evidence_origin === "web_fallback" ||
    ragContext?.trust_evidence_origin === "mixed" ||
    ragContext?.trust_evidence_origin === "unknown_origin"
      ? ragContext.trust_evidence_origin
      : null
  const normalizedTrust = normalizeKnowledgeAnswerTrust({
    answer,
    results,
    citations,
    backendTrust:
      storedTrustState != null
        ? {
            state: storedTrustState,
            reasonCodes: storedReasonCodes,
            evidenceOrigin: storedEvidenceOrigin ?? "unknown_origin",
          }
        : null,
    hasRequiredMetadata: false,
  })
  const queryFromContext =
    typeof ragContext?.search_query === "string" &&
    ragContext.search_query.trim().length > 0
      ? ragContext.search_query
      : null
  const answeredUserMessage = messages
    .slice(0, messages.indexOf(latestAssistantMessage))
    .reverse()
    .find((message) => message.role === "user")
  const query = queryFromContext || answeredUserMessage?.content || null

  return {
    clarificationRequired: ragContext?.clarification_required === true,
    query,
    answer,
    results,
    citations,
    answerTrustState: normalizedTrust.state,
    answerTrustReasonCodes: normalizedTrust.reasonCodes,
    answerEvidenceOrigin:
      normalizedTrust.evidenceOrigin === "unknown_origin"
        ? storedEvidenceOrigin
        : normalizedTrust.evidenceOrigin,
    answerPreview: truncateAnswerPreview(answer),
    sourcesCount: results.length,
    settingsSnapshot: normalizeRestorableSettingsSnapshot(ragContext?.settings_snapshot),
    sourceStatus: buildHistorySourceStatusFromResults(results),
  }
}

function extractRagResponse(response: any): {
  results: RagResult[]
  answer: string | null
  expandedQueries: string[]
  metadata: Record<string, unknown>
} {
  const results: RagResult[] =
    response?.results || response?.documents || response?.docs || []
  const answer =
    normalizeAnswerText(response?.generated_answer) ??
    normalizeAnswerText(response?.answer) ??
    normalizeAnswerText(response?.response)
  const expandedQueries = Array.isArray(response?.expanded_queries)
    ? response.expanded_queries.filter(
        (value: unknown): value is string =>
          typeof value === "string" && value.trim().length > 0
      )
    : []
  const metadata =
    response?.metadata && typeof response.metadata === "object"
      ? ({ ...(response.metadata as Record<string, unknown>) } as Record<string, unknown>)
      : {}
  if (response?.faithfulness && typeof response.faithfulness === "object" && !metadata.faithfulness) {
    metadata.faithfulness = response.faithfulness
  }
  if (
    response?.verification_report &&
    typeof response.verification_report === "object" &&
    !metadata.verification_report
  ) {
    metadata.verification_report = response.verification_report
  }
  if (
    response?.retrieval_metrics &&
    typeof response.retrieval_metrics === "object" &&
    !metadata.retrieval_metrics
  ) {
    metadata.retrieval_metrics = response.retrieval_metrics
  }
  if (typeof response?.feedback_id === "string" && !metadata.feedback_id) {
    metadata.feedback_id = response.feedback_id
  }
  return { results, answer, expandedQueries, metadata }
}

function extractKnowledgeTrustMetadata(
  metadata: Record<string, unknown>
): KnowledgeTrustMetadata | null {
  const rawTrust = metadata.knowledge_trust
  return rawTrust && typeof rawTrust === "object" && !Array.isArray(rawTrust)
    ? (rawTrust as KnowledgeTrustMetadata)
    : null
}

function mapStreamingContextsToResults(contexts: any[]): RagResult[] {
  return mapRagContextDocumentsToResults(
    contexts.map((context, index) => ({
      ...context,
      id:
        typeof context?.id === "string" && context.id.length > 0
          ? context.id
          : `stream-source-${index + 1}`,
      title:
        typeof context?.title === "string" && context.title.length > 0
          ? context.title
          : `Source ${index + 1}`,
    }))
  )
}

function getSecurityFilterWarning(outcome: unknown): string | null {
  if (!outcome || typeof outcome !== "object") return null
  const { excluded_count, retained_count } = outcome as Record<string, unknown>
  if (
    typeof excluded_count !== "number" ||
    !Number.isInteger(excluded_count) ||
    excluded_count <= 0 ||
    typeof retained_count !== "number" ||
    !Number.isInteger(retained_count) ||
    retained_count < 0
  ) return null
  return retained_count === 0
    ? "Security settings excluded all retrieved sources. Review Knowledge QA's security settings with your server operator."
    : "Some retrieved sources were excluded by security settings. Only the remaining sources are shown."
}

function calculateAverageRelevance(results: RagResult[]): number | null {
  const numericScores = results
    .map(getMeasuredRelevance)
    .filter((score): score is number => typeof score === "number")
  if (numericScores.length === 0) return null
  const sum = numericScores.reduce((acc, value) => acc + value, 0)
  return sum / numericScores.length
}

function hasWeakEvidence(results: RagResult[], threshold: number | undefined): boolean {
  const normalizedThreshold =
    typeof threshold === "number" && Number.isFinite(threshold) ? threshold : 0.3
  return hasLowMeasuredRelevance(results, normalizedThreshold)
}

function normalizeMetric(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isFinite(value)) return null
  return value
}

function extractTokenAndCostDetails(metadata: Record<string, unknown>): {
  tokensUsed: number | null
  estimatedCostUsd: number | null
} {
  const estimatedCostRaw = metadata?.estimated_cost
  const estimatedCostUsd =
    typeof estimatedCostRaw === "number"
      ? estimatedCostRaw
      : estimatedCostRaw &&
          typeof estimatedCostRaw === "object" &&
          typeof (estimatedCostRaw as Record<string, unknown>).total === "number"
        ? ((estimatedCostRaw as Record<string, unknown>).total as number)
        : null

  const tokenCandidates: unknown[] = [
    metadata?.tokens_used,
    metadata?.total_tokens,
    metadata?.token_count,
    metadata?.usage &&
    typeof metadata.usage === "object"
      ? (metadata.usage as Record<string, unknown>).total_tokens
      : undefined,
    estimatedCostRaw &&
    typeof estimatedCostRaw === "object"
      ? (estimatedCostRaw as Record<string, unknown>).input_tokens
      : undefined,
    estimatedCostRaw &&
    typeof estimatedCostRaw === "object"
      ? (estimatedCostRaw as Record<string, unknown>).output_tokens
      : undefined,
  ]

  const directTokenValue = tokenCandidates.find(
    (value) => typeof value === "number" && Number.isFinite(value)
  ) as number | undefined
  const estimatedCostTokens =
    estimatedCostRaw && typeof estimatedCostRaw === "object"
      ? (((estimatedCostRaw as Record<string, unknown>).input_tokens as number | undefined) ?? 0) +
        (((estimatedCostRaw as Record<string, unknown>).output_tokens as number | undefined) ?? 0)
      : null

  return {
    tokensUsed:
      typeof directTokenValue === "number"
        ? directTokenValue
        : typeof estimatedCostTokens === "number" && Number.isFinite(estimatedCostTokens) && estimatedCostTokens > 0
          ? estimatedCostTokens
          : null,
    estimatedCostUsd:
      typeof estimatedCostUsd === "number" && Number.isFinite(estimatedCostUsd)
        ? estimatedCostUsd
        : null,
  }
}

function normalizeIntegerMetric(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) {
    return Math.max(0, Math.round(value))
  }
  if (typeof value === "string" && value.trim().length > 0) {
    const parsed = Number.parseFloat(value)
    if (Number.isFinite(parsed)) {
      return Math.max(0, Math.round(parsed))
    }
  }
  return null
}

function normalizeProbabilityMetric(value: unknown): number | null {
  let numericValue: number | null = null
  if (typeof value === "number" && Number.isFinite(value)) {
    numericValue = value
  } else if (typeof value === "string" && value.trim().length > 0) {
    const parsed = Number.parseFloat(value)
    if (Number.isFinite(parsed)) {
      numericValue = parsed
    }
  }

  if (numericValue == null) return null

  const normalized = numericValue > 1 && numericValue <= 100
    ? numericValue / 100
    : numericValue
  return Math.max(0, Math.min(1, normalized))
}

function extractFaithfulnessDetails(metadata: Record<string, unknown>): {
  faithfulnessScore: number | null
  totalClaims: number | null
  supportedClaims: number | null
  unsupportedClaims: number | null
} {
  const faithfulness =
    metadata?.faithfulness && typeof metadata.faithfulness === "object"
      ? (metadata.faithfulness as Record<string, unknown>)
      : null

  const scoreCandidate =
    typeof faithfulness?.faithfulness_score === "number" ||
    typeof faithfulness?.faithfulness_score === "string"
      ? faithfulness.faithfulness_score
      : typeof faithfulness?.score === "number" ||
          typeof faithfulness?.score === "string"
        ? faithfulness.score
        : null
  const faithfulnessScore = normalizeProbabilityMetric(scoreCandidate)

  const totalClaims = normalizeIntegerMetric(
    faithfulness?.total_claims ?? faithfulness?.claims_total
  )
  const supportedClaims = normalizeIntegerMetric(
    faithfulness?.supported_claims ?? faithfulness?.supported_count
  )
  const unsupportedClaims = normalizeIntegerMetric(
    faithfulness?.unsupported_claims ?? faithfulness?.unsupported_count
  )

  return {
    faithfulnessScore,
    totalClaims,
    supportedClaims,
    unsupportedClaims,
  }
}

function extractVerificationDetails(metadata: Record<string, unknown>): {
  verificationRate: number | null
  verificationCoverage: number | null
  totalClaims: number | null
  verifiedClaims: number | null
  reportAvailable: boolean
} {
  const verificationReport =
    metadata?.verification_report && typeof metadata.verification_report === "object"
      ? (metadata.verification_report as Record<string, unknown>)
      : null

  const verificationRateCandidate =
    typeof verificationReport?.verification_rate === "number" ||
    typeof verificationReport?.verification_rate === "string"
      ? verificationReport.verification_rate
      : typeof verificationReport?.precision === "number" ||
          typeof verificationReport?.precision === "string"
        ? verificationReport.precision
        : null
  const coverageCandidate =
    typeof verificationReport?.coverage === "number" ||
    typeof verificationReport?.coverage === "string"
      ? verificationReport.coverage
      : null
  const verificationRate = normalizeProbabilityMetric(verificationRateCandidate)
  const verificationCoverage = normalizeProbabilityMetric(coverageCandidate)

  const totalClaims = normalizeIntegerMetric(
    verificationReport?.total_claims ?? verificationReport?.claims_total
  )
  const verifiedClaims = normalizeIntegerMetric(
    verificationReport?.verified_count ?? verificationReport?.supported_count
  )

  return {
    verificationRate,
    verificationCoverage,
    totalClaims,
    verifiedClaims,
    reportAvailable:
      Boolean(verificationReport) &&
      Object.keys(verificationReport as Record<string, unknown>).length > 0,
  }
}

function normalizeAlsoConsideredCandidate(
  value: unknown,
  fallbackIndex: number
): {
  id: string
  title: string
  score: number | null
  reason: string | null
} | null {
  if (!value || typeof value !== "object") return null
  const candidate = value as Record<string, unknown>
  const idRaw = candidate.id ?? candidate.doc_id ?? candidate.document_id
  const id =
    typeof idRaw === "string" && idRaw.trim().length > 0
      ? idRaw.trim()
      : `candidate-${fallbackIndex + 1}`
  const titleRaw =
    candidate.title ?? candidate.name ?? candidate.source ?? candidate.document_title
  const title =
    typeof titleRaw === "string" && titleRaw.trim().length > 0
      ? titleRaw.trim()
      : `Candidate ${fallbackIndex + 1}`
  const score =
    normalizeMetric(candidate.score ?? candidate.relevance)
  const reasonRaw = candidate.reason ?? candidate.exclusion_reason
  const reason =
    typeof reasonRaw === "string" && reasonRaw.trim().length > 0
      ? reasonRaw.trim()
      : null
  return { id, title, score, reason }
}

function extractCandidateTransparency(
  metadata: Record<string, unknown>,
  returnedCount: number
): {
  candidatesConsidered: number | null
  candidatesRejected: number | null
  alsoConsidered: Array<{
    id: string
    title: string
    score: number | null
    reason: string | null
  }>
} {
  const documentGrading =
    metadata?.document_grading && typeof metadata.document_grading === "object"
      ? (metadata.document_grading as Record<string, unknown>)
      : null
  const retrievalMetrics =
    metadata?.retrieval_metrics && typeof metadata.retrieval_metrics === "object"
      ? (metadata.retrieval_metrics as Record<string, unknown>)
      : null

  const candidatesConsidered = (
    [
      metadata?.candidates_considered,
      metadata?.candidate_count,
      metadata?.total_candidates,
      metadata?.documents_retrieved,
      documentGrading?.total_graded,
      retrievalMetrics?.candidates_considered,
      retrievalMetrics?.total_candidates,
      retrievalMetrics?.documents_retrieved,
      retrievalMetrics?.documents_considered,
      retrievalMetrics?.chunks_considered,
    ] as unknown[]
  )
    .map((value) => normalizeIntegerMetric(value))
    .find((value): value is number => value != null) ?? null

  const removedByGrading = normalizeIntegerMetric(documentGrading?.removed_count)
  const computedRejected =
    typeof candidatesConsidered === "number" && candidatesConsidered >= returnedCount
      ? candidatesConsidered - returnedCount
      : removedByGrading
  const candidatesRejected =
    typeof computedRejected === "number" && Number.isFinite(computedRejected)
      ? Math.max(0, computedRejected)
      : null

  const rawAlsoConsidered =
    (Array.isArray(metadata?.also_considered)
      ? metadata.also_considered
      : Array.isArray(metadata?.candidates_below_threshold)
        ? metadata.candidates_below_threshold
        : Array.isArray(metadata?.excluded_candidates)
          ? metadata.excluded_candidates
          : Array.isArray(retrievalMetrics?.also_considered)
            ? retrievalMetrics?.also_considered
            : Array.isArray(retrievalMetrics?.excluded_candidates)
              ? retrievalMetrics?.excluded_candidates
          : []) as unknown[]
  const alsoConsidered = rawAlsoConsidered
    .map((candidate, index) => normalizeAlsoConsideredCandidate(candidate, index))
    .filter(
      (
        candidate
      ): candidate is {
        id: string
        title: string
        score: number | null
        reason: string | null
      } => candidate != null
    )

  const derivedCandidatesConsidered =
    candidatesConsidered != null
      ? candidatesConsidered
      : alsoConsidered.length > 0
        ? returnedCount + alsoConsidered.length
        : null

  return {
    candidatesConsidered: derivedCandidatesConsidered,
    candidatesRejected:
      derivedCandidatesConsidered != null && derivedCandidatesConsidered >= returnedCount
        ? derivedCandidatesConsidered - returnedCount
        : candidatesRejected,
    alsoConsidered,
  }
}

function extractRetrievalCoverage(
  metadata: Record<string, unknown>,
  returnedCount: number
): {
  retrievalLatencyMs: number | null
  documentsConsidered: number | null
  chunksConsidered: number | null
  documentsReturned: number
} {
  const retrievalMetrics =
    metadata?.retrieval_metrics && typeof metadata.retrieval_metrics === "object"
      ? (metadata.retrieval_metrics as Record<string, unknown>)
      : null

  const retrievalLatencyMs = (
    [
      retrievalMetrics?.retrieval_latency_ms,
      retrievalMetrics?.latency_ms,
      retrievalMetrics?.retrieval_ms,
      metadata?.retrieval_latency_ms,
      metadata?.latency_ms,
      metadata?.retrieval_ms,
    ] as unknown[]
  )
    .map((value) => normalizeIntegerMetric(value))
    .find((value): value is number => value != null) ?? null

  const documentsConsidered = (
    [
      retrievalMetrics?.documents_considered,
      retrievalMetrics?.documents_retrieved,
      retrievalMetrics?.total_candidates,
      metadata?.documents_considered,
      metadata?.documents_retrieved,
      metadata?.candidate_count,
      metadata?.candidates_considered,
      metadata?.total_candidates,
    ] as unknown[]
  )
    .map((value) => normalizeIntegerMetric(value))
    .find((value): value is number => value != null) ?? null

  const chunksConsidered = (
    [
      retrievalMetrics?.chunks_considered,
      retrievalMetrics?.chunks_scanned,
      retrievalMetrics?.total_chunks_scanned,
      retrievalMetrics?.chunks_examined,
      metadata?.chunks_considered,
      metadata?.chunks_scanned,
      metadata?.total_chunks_scanned,
      metadata?.chunks_examined,
    ] as unknown[]
  )
    .map((value) => normalizeIntegerMetric(value))
    .find((value): value is number => value != null) ?? null

  return {
    retrievalLatencyMs,
    documentsConsidered,
    chunksConsidered,
    documentsReturned: returnedCount,
  }
}

function normalizeSourceStatus(value: unknown): Record<string, KnowledgeSourceStatus> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return {}
  }

  const normalized: Record<string, KnowledgeSourceStatus> = {}
  for (const [sourceId, rawStatus] of Object.entries(value as Record<string, unknown>)) {
    if (!sourceId || !rawStatus || typeof rawStatus !== "object" || Array.isArray(rawStatus)) {
      continue
    }

    const record = rawStatus as Record<string, unknown>
    const status =
      typeof record.status === "string" && record.status.trim().length > 0
        ? record.status.trim()
        : "searched"
    const count = normalizeIntegerMetric(record.count) ?? 0
    const reason =
      typeof record.reason === "string" && record.reason.trim().length > 0
        ? record.reason.trim()
        : null

    normalized[sourceId] = reason
      ? { status, count, reason }
      : { status, count }
  }

  return normalized
}

function buildSearchDetailsFromResponse(
  response: {
    expandedQueries: string[]
    metadata: Record<string, unknown>
  },
  results: RagResult[],
  settings: RagSettings
): SearchRuntimeDetails {
  const webFallbackMetadata =
    response.metadata?.web_fallback &&
    typeof response.metadata.web_fallback === "object"
      ? (response.metadata.web_fallback as Record<string, unknown>)
      : null
  const whyTheseSourcesMetadata =
    response.metadata?.why_these_sources &&
    typeof response.metadata.why_these_sources === "object"
      ? (response.metadata.why_these_sources as Record<string, unknown>)
      : null
  const { tokensUsed, estimatedCostUsd } = extractTokenAndCostDetails(
    response.metadata
  )
  const faithfulness = extractFaithfulnessDetails(response.metadata)
  const verification = extractVerificationDetails(response.metadata)
  const candidateTransparency = extractCandidateTransparency(
    response.metadata,
    results.length
  )
  const retrievalCoverage = extractRetrievalCoverage(
    response.metadata,
    results.length
  )
  const sourceStatus = normalizeSourceStatus(response.metadata?.source_status)

  return {
    expandedQueries: response.expandedQueries,
    rerankingEnabled: Boolean(settings.enable_reranking),
    rerankingStrategy:
      typeof settings.reranking_strategy === "string"
        ? settings.reranking_strategy
        : "unknown",
    averageRelevance: calculateAverageRelevance(results),
    sourceStatus,
    webFallbackEnabled: Boolean(settings.enable_web_fallback),
    webFallbackTriggered:
      typeof webFallbackMetadata?.triggered === "boolean"
        ? webFallbackMetadata.triggered
        : false,
    webFallbackEngine:
      typeof webFallbackMetadata?.engine_used === "string"
        ? webFallbackMetadata.engine_used
        : null,
    tokensUsed,
    estimatedCostUsd,
    feedbackId:
      typeof response.metadata?.feedback_id === "string"
        ? response.metadata.feedback_id
        : null,
    whyTheseSources: whyTheseSourcesMetadata
      ? {
          topicality: normalizeMetric(whyTheseSourcesMetadata.topicality),
          diversity: normalizeMetric(whyTheseSourcesMetadata.diversity),
          freshness: normalizeMetric(whyTheseSourcesMetadata.freshness),
        }
      : null,
    faithfulnessScore: faithfulness.faithfulnessScore,
    faithfulnessTotalClaims: faithfulness.totalClaims,
    faithfulnessSupportedClaims: faithfulness.supportedClaims,
    faithfulnessUnsupportedClaims: faithfulness.unsupportedClaims,
    verificationRate: verification.verificationRate,
    verificationCoverage: verification.verificationCoverage,
    verificationTotalClaims: verification.totalClaims,
    verificationVerifiedClaims: verification.verifiedClaims,
    verificationReportAvailable: verification.reportAvailable,
    retrievalLatencyMs: retrievalCoverage.retrievalLatencyMs,
    documentsConsidered:
      retrievalCoverage.documentsConsidered ?? candidateTransparency.candidatesConsidered,
    chunksConsidered: retrievalCoverage.chunksConsidered,
    documentsReturned: retrievalCoverage.documentsReturned,
    candidatesConsidered: candidateTransparency.candidatesConsidered,
    candidatesReturned: results.length,
    candidatesRejected: candidateTransparency.candidatesRejected,
    alsoConsidered: candidateTransparency.alsoConsidered,
  }
}

function buildSearchDetailsFromStreaming(
  results: RagResult[],
  whyPayload: unknown,
  sourceStatusPayload: unknown,
  settings: RagSettings
): SearchRuntimeDetails {
  const why =
    whyPayload && typeof whyPayload === "object"
      ? (whyPayload as Record<string, unknown>)
      : null

  return {
    expandedQueries: [],
    rerankingEnabled: Boolean(settings.enable_reranking),
    rerankingStrategy:
      typeof settings.reranking_strategy === "string"
        ? settings.reranking_strategy
        : "unknown",
    averageRelevance: calculateAverageRelevance(results),
    sourceStatus: normalizeSourceStatus(sourceStatusPayload),
    webFallbackEnabled: Boolean(settings.enable_web_fallback),
    webFallbackTriggered: false,
    webFallbackEngine: null,
    tokensUsed: null,
    estimatedCostUsd: null,
    feedbackId: null,
    whyTheseSources: why
      ? {
          topicality: normalizeMetric(why.topicality),
          diversity: normalizeMetric(why.diversity),
          freshness: normalizeMetric(why.freshness),
        }
      : null,
    faithfulnessScore: null,
    faithfulnessTotalClaims: null,
    faithfulnessSupportedClaims: null,
    faithfulnessUnsupportedClaims: null,
    verificationRate: null,
    verificationCoverage: null,
    verificationTotalClaims: null,
    verificationVerifiedClaims: null,
    verificationReportAvailable: false,
    retrievalLatencyMs: null,
    documentsConsidered: null,
    chunksConsidered: null,
    documentsReturned: results.length,
    candidatesConsidered: null,
    candidatesReturned: results.length,
    candidatesRejected: null,
    alsoConsidered: [],
  }
}

function buildScopeSnapshot(
  preset: RagPresetName,
  settings: RagSettings
): ScopeSnapshot {
  return {
    preset,
    sources: [...settings.sources],
    webFallback: Boolean(settings.enable_web_fallback),
    keywordFilter: settings.keyword_filter,
    collectionId:
      typeof settings.collection_id === "number" &&
      Number.isInteger(settings.collection_id) &&
      settings.collection_id > 0
        ? settings.collection_id
        : null,
    includeMediaIds: Array.isArray(settings.include_media_ids)
      ? settings.include_media_ids
          .filter((value): value is number => typeof value === "number" && Number.isFinite(value))
          .map((value) => Math.round(value))
      : [],
    includeNoteIds: Array.isArray(settings.include_note_ids)
      ? settings.include_note_ids
          .filter((value): value is string => typeof value === "string" && value.trim().length > 0)
          .map((value) => value.trim())
      : [],
  }
}

function createRestorableSettingsSnapshot(settings: RagSettings): Partial<RagSettings> {
  return {
    sources: Array.isArray(settings.sources) ? [...settings.sources] : [],
    collection_id:
      typeof settings.collection_id === "number" &&
      Number.isInteger(settings.collection_id) &&
      settings.collection_id > 0
        ? settings.collection_id
        : undefined,
    include_media_ids: Array.isArray(settings.include_media_ids)
      ? settings.include_media_ids
          .filter((value): value is number => typeof value === "number" && Number.isFinite(value))
          .map((value) => Math.round(value))
      : [],
    include_note_ids: Array.isArray(settings.include_note_ids)
      ? settings.include_note_ids
          .filter((value): value is string => typeof value === "string" && value.trim().length > 0)
          .map((value) => value.trim())
      : [],
    top_k: typeof settings.top_k === "number" && Number.isFinite(settings.top_k)
      ? settings.top_k
      : undefined,
    enable_reranking:
      typeof settings.enable_reranking === "boolean" ? settings.enable_reranking : undefined,
    enable_citations:
      typeof settings.enable_citations === "boolean" ? settings.enable_citations : undefined,
    enable_generation:
      typeof settings.enable_generation === "boolean" ? settings.enable_generation : undefined,
    generation_provider:
      typeof settings.generation_provider === "string" ? settings.generation_provider : null,
    generation_model:
      typeof settings.generation_model === "string" ? settings.generation_model : null,
    enable_web_fallback:
      typeof settings.enable_web_fallback === "boolean" ? settings.enable_web_fallback : undefined,
    web_fallback_threshold:
      typeof settings.web_fallback_threshold === "number" &&
      Number.isFinite(settings.web_fallback_threshold)
        ? settings.web_fallback_threshold
        : undefined,
    web_search_engine:
      typeof settings.web_search_engine === "string" ? settings.web_search_engine : undefined,
    web_fallback_result_count:
      typeof settings.web_fallback_result_count === "number" &&
      Number.isFinite(settings.web_fallback_result_count)
        ? settings.web_fallback_result_count
        : undefined,
    web_fallback_merge_strategy:
      typeof settings.web_fallback_merge_strategy === "string"
        ? settings.web_fallback_merge_strategy
        : undefined,
    search_mode:
      typeof settings.search_mode === "string" ? settings.search_mode : undefined,
  }
}

function normalizeRestorableSettingsSnapshot(
  snapshot: unknown
): Partial<RagSettings> | null {
  if (!snapshot || typeof snapshot !== "object") return null

  const candidate = snapshot as Record<string, unknown>
  const normalized: Partial<RagSettings> = {}

  if (Array.isArray(candidate.sources)) {
    normalized.sources = candidate.sources.filter(
      (value): value is RagSettings["sources"][number] =>
        typeof value === "string" && value.trim().length > 0
    )
  }

  if (Array.isArray(candidate.include_media_ids)) {
    normalized.include_media_ids = candidate.include_media_ids
      .filter((value): value is number => typeof value === "number" && Number.isFinite(value))
      .map((value) => Math.round(value))
  }

  if (
    typeof candidate.collection_id === "number" &&
    Number.isInteger(candidate.collection_id) &&
    candidate.collection_id > 0
  ) {
    normalized.collection_id = candidate.collection_id
  }

  if (Array.isArray(candidate.include_note_ids)) {
    normalized.include_note_ids = candidate.include_note_ids
      .filter((value): value is string => typeof value === "string" && value.trim().length > 0)
      .map((value) => value.trim())
  }

  if (typeof candidate.top_k === "number" && Number.isFinite(candidate.top_k)) {
    normalized.top_k = candidate.top_k
  }
  if (typeof candidate.enable_reranking === "boolean") {
    normalized.enable_reranking = candidate.enable_reranking
  }
  if (typeof candidate.enable_citations === "boolean") {
    normalized.enable_citations = candidate.enable_citations
  }
  if (typeof candidate.enable_generation === "boolean") {
    normalized.enable_generation = candidate.enable_generation
  }
  if (candidate.generation_provider === null || typeof candidate.generation_provider === "string") {
    normalized.generation_provider = typeof candidate.generation_provider === "string" ? candidate.generation_provider : null
  }
  if (candidate.generation_model === null || typeof candidate.generation_model === "string") {
    normalized.generation_model = typeof candidate.generation_model === "string" ? candidate.generation_model : null
  }
  if (typeof candidate.enable_web_fallback === "boolean") {
    normalized.enable_web_fallback = candidate.enable_web_fallback
  }
  if (
    typeof candidate.web_fallback_threshold === "number" &&
    Number.isFinite(candidate.web_fallback_threshold)
  ) {
    normalized.web_fallback_threshold = candidate.web_fallback_threshold
  }
  if (typeof candidate.web_search_engine === "string") {
    normalized.web_search_engine = candidate.web_search_engine
  }
  if (
    typeof candidate.web_fallback_result_count === "number" &&
    Number.isFinite(candidate.web_fallback_result_count)
  ) {
    normalized.web_fallback_result_count = candidate.web_fallback_result_count
  }
  if (
    typeof candidate.web_fallback_merge_strategy === "string" &&
    isValidWebFallbackMergeStrategy(candidate.web_fallback_merge_strategy)
  ) {
    normalized.web_fallback_merge_strategy = candidate.web_fallback_merge_strategy
  }
  if (
    typeof candidate.search_mode === "string" &&
    isValidRagSearchMode(candidate.search_mode)
  ) {
    normalized.search_mode = candidate.search_mode
  }

  return Object.keys(normalized).length > 0 ? normalized : null
}

function resolveHydratedScopeState(
  currentPreset: RagPresetName,
  currentSettings: RagSettings,
  payload: {
    preset?: RagPresetName
    settingsSnapshot?: Partial<RagSettings> | null
  }
): { nextPreset: RagPresetName; nextSettings: RagSettings } {
  const nextPreset = payload.preset ?? currentPreset
  const presetSettings =
    payload.preset && payload.preset !== "custom"
      ? {
          ...applyRagPreset(payload.preset as Exclude<RagPresetName, "custom">),
          ...KNOWLEDGE_QA_SETTINGS_OVERRIDES,
          enable_web_fallback: currentSettings.enable_web_fallback,
        }
      : currentSettings
  const nextSettings = payload.settingsSnapshot
    ? {
        ...presetSettings,
        ...payload.settingsSnapshot,
      }
    : presetSettings

  return { nextPreset, nextSettings }
}

function extractHttpStatus(error: unknown): number | null {
  if (error && typeof error === "object") {
    const candidate = error as {
      status?: unknown
      response?: { status?: unknown }
      message?: unknown
    }
    if (typeof candidate.status === "number") {
      return candidate.status
    }
    if (typeof candidate.response?.status === "number") {
      return candidate.response.status
    }
    if (typeof candidate.message === "string") {
      const match = candidate.message.match(/\bHTTP\s+(\d{3})\b/i)
      return match ? Number(match[1]) : null
    }
  }

  if (error instanceof Error) {
    const match = error.message.match(/\bHTTP\s+(\d{3})\b/i)
    return match ? Number(match[1]) : null
  }

  return null
}

function classifyThreadHydrationFailure(error: unknown): ThreadHydrationResult {
  const status = extractHttpStatus(error)
  if (typeof status === "number" && status >= 400 && status < 500 && status !== 429) {
    return "terminal"
  }
  return false
}

function mergeNumberFilters(
  ...values: Array<Array<number | null | undefined> | undefined>
): number[] {
  const merged = new Set<number>()
  for (const group of values) {
    if (!Array.isArray(group)) continue
    for (const candidate of group) {
      if (typeof candidate !== "number" || !Number.isFinite(candidate)) continue
      merged.add(Math.round(candidate))
    }
  }
  return Array.from(merged)
}

function mergeStringFilters(
  ...values: Array<Array<string | null | undefined> | undefined>
): string[] {
  const merged = new Set<string>()
  for (const group of values) {
    if (!Array.isArray(group)) continue
    for (const candidate of group) {
      if (typeof candidate !== "string") continue
      const normalized = candidate.trim()
      if (!normalized) continue
      merged.add(normalized)
    }
  }
  return Array.from(merged)
}

// Provider component
export function KnowledgeQAProvider({ children }: { children: ReactNode }) {
  const authority = useKnowledgeQAAuthority()
  const inRouter = useInRouterContext()
  const handoffOwner = useRef<{ routeKey: string; scopeKey: string } | null>(
    null,
  )
  return inRouter ? (
    <RoutedKnowledgeQAProvider
      authority={authority}
      handoffOwner={handoffOwner}
    >
      {children}
    </RoutedKnowledgeQAProvider>
  ) : (
    <OwnedKnowledgeQAProvider key={authority.key} authority={authority}>
      {children}
    </OwnedKnowledgeQAProvider>
  )
}

function RoutedKnowledgeQAProvider({
  authority,
  handoffOwner,
  children,
}: {
  authority: ReturnType<typeof useKnowledgeQAAuthority>
  handoffOwner: React.MutableRefObject<{
    routeKey: string
    scopeKey: string
  } | null>
  children: ReactNode
}) {
  const location = useLocation()
  const scopeKey = authority.snapshot?.scopeKey
  const ownerChanged =
    handoffOwner.current?.routeKey === location.key &&
    scopeKey &&
    handoffOwner.current.scopeKey !== scopeKey
  useEffect(() => {
    if (scopeKey && parseKnowledgeScope(location.search) && !ownerChanged) {
      handoffOwner.current = { routeKey: location.key, scopeKey }
    }
  }, [location.key, location.search, ownerChanged, scopeKey, handoffOwner])
  return (
    <OwnedKnowledgeQAProvider
      key={authority.key}
      authority={authority}
      scopeSearch={ownerChanged ? "?media_ids=" : location.search}
      scopeArrivalKey={location.key}
    >
      {children}
    </OwnedKnowledgeQAProvider>
  )
}

function OwnedKnowledgeQAProvider({
  children,
  authority,
  scopeSearch = "",
  scopeArrivalKey = "",
}: {
  children: ReactNode
  authority: ReturnType<typeof useKnowledgeQAAuthority>
  scopeSearch?: string
  scopeArrivalKey?: string
}) {
  const { t } = useTranslation("common")
  const [state, rawDispatch] = useReducer(reducer, initialState)
  const mounted = useRef(true)
  const isCurrent = useCallback(() => mounted.current && authority.isCurrent(), [authority])
  const canStartPrivateOperation = useCallback(
    () => Boolean(authority.snapshot) && isCurrent(),
    [authority.snapshot, isCurrent]
  )
  const tldwClient = useMemo(() => createKnowledgeQaClient(authority.snapshot, isCurrent), [authority.snapshot, isCurrent])
  const queryIntentRevisionRef = useRef(0)
  const dispatch = useCallback(
    (action: Action) => {
      if (!isCurrent()) return
      if (action.type === "SET_QUERY") queryIntentRevisionRef.current += 1
      rawDispatch(action)
    },
    [isCurrent]
  )

  const historyStorageKey = authority.snapshot
    ? getKnowledgeQaHistoryStorageKey(authority.snapshot.requestScope) : null
  const verifiedNotesAuthorityScope = useNotesGraphAuthorityScope({
    config: authority.snapshot?.requestScope.config ?? null,
    loading: !authority.snapshot,
  });
  const expectedNotesAuthorityScope =
    authority.snapshot?.requestScope.userId != null
      ? createNotesGraphAuthorityScope(
          authority.snapshot.requestScope.config.serverUrl,
          authority.snapshot.requestScope.userId,
        )
      : verifiedNotesAuthorityScope;
  const notesAuthorityScope =
    verifiedNotesAuthorityScope === expectedNotesAuthorityScope
      ? verifiedNotesAuthorityScope
      : null;
  const notesAuthorityId =
    notesAuthorityScope && authority.snapshot
      ? servicePromptAuthorityKey(authority.snapshot.requestScope)
      : null;
  const storageScopeKey = authority.snapshot
    ? getKnowledgeQaStorageScopeKey(authority.snapshot.requestScope) : null
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])
  const [historyHydrated, setHistoryHydrated] = useState(false)
  const [storedPreset, , presetStorage] = useStorage<RagPresetName>("ragSearchPreset", "balanced")
  const [storedSettings, , settingsStorage] = useStorage<RagSettings>(
    "ragSearchSettingsV2",
    DEFAULT_RAG_SETTINGS
  )
  const [streamingFeatureFlag] = useStorage<boolean>("ff_knowledgeQaStreaming", true)
  const hydratedDefaultsRef = useRef<string | null>(null)
  const [defaultsHydrated, setDefaultsHydrated] = useState(false)
  const [scopeHandoffApplied, setScopeHandoffApplied] = useState<string | null>(null)
  const scopeHandoffPending =
    parseKnowledgeScope(scopeSearch) !== null &&
    scopeHandoffApplied !== `${scopeArrivalKey}:${scopeSearch}`
  const invalidScopeHandoffRef = useRef(false)
  const activeSearchAbortRef = useRef<AbortController | null>(null)
  const activeSearchRequestIdRef = useRef(0)
  const activeThreadHydrationRequestIdRef = useRef(0)
  const activeHistoryLoadRequestIdRef = useRef(0)
  const sourceHealthRequestIdRef = useRef(0)
  const historyMutationVersionRef = useRef(0)
  const focusedSourceTimeoutRef = useRef<number | null>(null)
  const persistenceWarningShownRef = useRef(false)
  const historyQuotaWarningShownRef = useRef(false)
  const rawMessage = useAntdMessage()
  const message = useMemo(() => ({ open: (...args: Parameters<typeof rawMessage.open>) => {
    if (isCurrent()) return rawMessage.open(...args)
  } }), [isCurrent, rawMessage])
  const streamingFeatureEnabled = streamingFeatureFlag !== false
  const defaultCharacterIdRef = useRef<number | null>(null)
  const defaultCharacterPromiseRef = useRef<Promise<number | null> | null>(null)

  useEffect(() => {
    if (
      presetStorage?.isLoading ||
      settingsStorage?.isLoading ||
      scopeHandoffApplied !== null
    )
      return
    if (state.currentThreadId || state.messages.length > 0) {
      hydratedDefaultsRef.current = null
      return
    }

    const normalizedSettings: RagSettings = {
      ...DEFAULT_RAG_SETTINGS,
      ...(storedSettings || {}),
      ...KNOWLEDGE_QA_SETTINGS_OVERRIDES,
      // These legacy settings have no owner. Restore private filters only from
      // this account's history snapshot or an explicit current selection.
      include_media_ids: [],
      include_note_ids: [],
      enable_web_fallback:
        typeof storedSettings?.enable_web_fallback === "boolean"
          ? storedSettings.enable_web_fallback
          : true,
    }
    const serialized = JSON.stringify({
      preset: storedPreset,
      settings: normalizedSettings,
    })
    if (serialized === hydratedDefaultsRef.current) {
      return
    }
    hydratedDefaultsRef.current = serialized
    setDefaultsHydrated(true)

    dispatch({
      type: "HYDRATE_DEFAULTS",
      payload: {
        preset: storedPreset,
        settings: normalizedSettings,
      },
    })
  }, [
    dispatch,
    presetStorage?.isLoading,
    settingsStorage?.isLoading,
    scopeHandoffApplied,
    state.currentThreadId,
    state.messages.length,
    storedPreset,
    storedSettings,
  ])

  useEffect(() => {
    const scope = parseKnowledgeScope(scopeSearch)
    if (
      !scope ||
      !defaultsHydrated ||
      presetStorage?.isLoading ||
      settingsStorage?.isLoading ||
      !canStartPrivateOperation()
    )
      return
    const arrival = `${scopeArrivalKey}:${scopeSearch}`
    if (scopeHandoffApplied === arrival) return
    setScopeHandoffApplied(arrival)
    invalidScopeHandoffRef.current = scope.invalid
    activeSearchAbortRef.current?.abort("clear")
    activeSearchAbortRef.current = null
    activeSearchRequestIdRef.current += 1
    activeThreadHydrationRequestIdRef.current += 1
    dispatch({ type: "CLEAR_RESULTS" })
    dispatch({ type: "SET_THREAD_ID", payload: null })
    dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: false })
    dispatch({ type: "SET_MESSAGES", payload: [] })
    dispatch({ type: "SET_QUERY", payload: "" })
    dispatch({
      type: "SET_SETTINGS",
      payload: {
        ...state.settings,
        sources: scope.invalid
          ? []
          : [
              ...(scope.mediaIds.length ? ["media_db" as const] : []),
              ...(scope.noteIds.length ? ["notes" as const] : [])
            ],
        include_media_ids: scope.mediaIds,
        include_note_ids: scope.noteIds,
        collection_id: null,
        keyword_filter: "",
        corpus: "",
        index_namespace: "",
      },
    })
    if (scope.invalid)
      dispatch({
        type: "SET_ERROR",
        payload:
          "This source selection is empty or invalid. Choose specific sources before asking.",
      })
  }, [
    canStartPrivateOperation,
    defaultsHydrated,
    dispatch,
    presetStorage?.isLoading,
    scopeArrivalKey,
    scopeHandoffApplied,
    scopeSearch,
    settingsStorage?.isLoading,
    state.settings,
  ])

  const resolveDefaultCharacterId = useCallback(async (): Promise<number | null> => {
    if (defaultCharacterIdRef.current != null) {
      return defaultCharacterIdRef.current
    }
    if (defaultCharacterPromiseRef.current) {
      return await defaultCharacterPromiseRef.current
    }

    const resolver = (async () => {
      try {
        await tldwClient.initialize()
        const searchResults = await tldwClient
          .searchCharacters(DEFAULT_CHARACTER_NAME, { limit: 5 })
          .catch((error) => {
            if (isRequestConfigScopeChangedError(error)) throw error
            return []
          })
        const match =
          searchResults.find(
            (c: any) =>
              typeof c?.name === "string" &&
              c.name.toLowerCase() === DEFAULT_CHARACTER_NAME.toLowerCase()
          ) || searchResults[0]
        if (match && typeof match.id === "number") {
          defaultCharacterIdRef.current = match.id
          return match.id
        }

        const listResults = await tldwClient.listCharacters({ limit: 10 }).catch((error) => {
          if (isRequestConfigScopeChangedError(error)) throw error
          return []
        })
        const fallback =
          listResults.find(
            (c: any) =>
              typeof c?.name === "string" &&
              c.name.toLowerCase() === DEFAULT_CHARACTER_NAME.toLowerCase()
          ) || listResults[0]
        if (fallback && typeof fallback.id === "number") {
          defaultCharacterIdRef.current = fallback.id
          return fallback.id
        }
      } catch (error) {
        if (isRequestConfigScopeChangedError(error)) throw error
        console.warn("Failed to resolve default character:", error)
      }
      return null
    })()

    defaultCharacterPromiseRef.current = resolver
    try {
      return await resolver
    } finally {
      defaultCharacterPromiseRef.current = null
    }
  }, [tldwClient])

  const tagConversationKeyword = useCallback(
    async (conversationId: string, version?: number | null): Promise<void> => {
      if (!conversationId || version == null) return
      try {
        const conversationResponse = await tldwClient.fetchWithAuth(
          `/api/v1/chat/conversations/${conversationId}`
        )
        const conversationData = await conversationResponse.json()
        const currentKeywords = Array.isArray(conversationData?.keywords)
          ? conversationData.keywords
          : Array.isArray(conversationData?.conversation?.keywords)
            ? conversationData.conversation.keywords
            : []
        const mergedKeywords: string[] = []
        const seenKeywords = new Set<string>()
        for (const keyword of [...currentKeywords, KNOWLEDGE_QA_KEYWORD]) {
          const normalized = String(keyword ?? "").trim()
          if (!normalized) continue
          const normalizedKey = normalized.toLowerCase()
          if (seenKeywords.has(normalizedKey)) continue
          seenKeywords.add(normalizedKey)
          mergedKeywords.push(normalized)
        }

        await tldwClient.fetchWithAuth(`/api/v1/chat/conversations/${conversationId}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            version,
            keywords: mergedKeywords,
          }),
        })
      } catch (error) {
        if (isRequestConfigScopeChangedError(error)) throw error
        console.warn("Failed to tag Knowledge QA conversation:", error)
      }
    },
    [tldwClient]
  )

  // Actions
  const setQuery = useCallback((query: string) => {
    dispatch({ type: "SET_QUERY", payload: query })
  }, [dispatch])

  const setExtensionFailureState = useCallback(
    (nextState: ExtensionKnowledgeFailureState | null) => {
      dispatch({ type: "SET_EXTENSION_FAILURE_STATE", payload: nextState })
    },
    [dispatch]
  )

  const createNewThread = useCallback(
    async (title?: string, options?: CreateThreadOptions): Promise<string | null> => {
      if (!canStartPrivateOperation() || scopeHandoffPending) return null
      const shouldActivate = options?.shouldActivate ?? (() => true)
      const cleanupRemoteIfSkipped = options?.cleanupRemoteIfSkipped ?? false
      try {
        const characterId = await resolveDefaultCharacterId()

        const resolvedTitle = title?.trim()
          ? title.trim()
          : `Knowledge QA - ${new Date().toLocaleDateString()}`

        // Create a new conversation via API
        const response = await tldwClient.createChat({
          ...(characterId != null ? { character_id: characterId } : {}),
          title: resolvedTitle,
          state: "in-progress",
          source: "knowledge_qa",
          ...(typeof options?.parentConversationId === "string" &&
          options.parentConversationId.trim().length > 0
            ? { parent_conversation_id: options.parentConversationId.trim() }
            : {}),
          ...(typeof options?.forkedFromMessageId === "string" &&
          options.forkedFromMessageId.trim().length > 0
            ? { forked_from_message_id: options.forkedFromMessageId.trim() }
            : {}),
        })

        const threadId = response?.id
        if (!threadId) {
          throw new Error("Chat creation returned no ID")
        }

        const version =
          typeof response?.version === "number" ? response.version : null
        if (version != null) {
          await tagConversationKeyword(String(threadId), version)
        } else {
          try {
            const current = await tldwClient.getChat(String(threadId))
            const currentVersion =
              typeof current?.version === "number" ? current.version : null
            if (currentVersion != null) {
              await tagConversationKeyword(String(threadId), currentVersion)
            }
          } catch (error) {
            if (isRequestConfigScopeChangedError(error)) throw error
            console.warn("Failed to fetch conversation version for tagging:", error)
          }
        }
        if (!shouldActivate()) {
          if (cleanupRemoteIfSkipped) {
            try {
              await tldwClient.deleteChat(String(threadId))
            } catch (cleanupError) {
              console.warn("Failed to delete skipped Knowledge QA conversation:", cleanupError)
            }
          }
          return threadId
        }
        const normalizedState: "in-progress" | "resolved" =
          response?.state === "resolved" ? "resolved" : "in-progress"
        const newThread: KnowledgeQAThread = {
          id: threadId,
          title: response?.title || resolvedTitle || "New Knowledge QA Thread",
          createdAt: new Date().toISOString(),
          lastModifiedAt: new Date().toISOString(),
          state: normalizedState,
          messageCount: 0,
          source: "knowledge_qa",
        }

        dispatch({ type: "ADD_THREAD", payload: newThread })
        dispatch({ type: "SET_THREAD_ID", payload: threadId })
        dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: false })
        dispatch({ type: "SET_MESSAGES", payload: [] })
        dispatch({
          type: "SET_PINNED_SOURCE_FILTERS",
          payload: { mediaIds: [], noteIds: [] },
        })

        return threadId
      } catch (error) {
        if (!isCurrent() || isRequestConfigScopeChangedError(error)) return null
        console.error("Failed to create thread:", error)
        // Return a local ID as fallback
        const localId = `${LOCAL_THREAD_PREFIX}${crypto.randomUUID()}`
        if (!shouldActivate()) {
          return localId
        }
        dispatch({ type: "SET_THREAD_ID", payload: localId })
        dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: true })
        dispatch({ type: "SET_MESSAGES", payload: [] })
        dispatch({
          type: "SET_PINNED_SOURCE_FILTERS",
          payload: { mediaIds: [], noteIds: [] },
        })
        return localId
      }
    },
    [canStartPrivateOperation, dispatch, isCurrent, resolveDefaultCharacterId, scopeHandoffPending, tagConversationKeyword, tldwClient]
  )

  const notifyPersistenceFailure = useCallback(() => {
    if (persistenceWarningShownRef.current) {
      return
    }
    persistenceWarningShownRef.current = true
    message.open({
      type: "warning",
      content: "Unable to save conversation. Results are available but may not persist.",
      duration: 4,
    })
  }, [message])

  const beginThreadHydrationRequest = useCallback(() => {
    const nextRequestId = activeThreadHydrationRequestIdRef.current + 1
    activeThreadHydrationRequestIdRef.current = nextRequestId
    return nextRequestId
  }, [])

  const beginHistoryLoadRequest = useCallback(() => {
    const nextRequestId = activeHistoryLoadRequestIdRef.current + 1
    activeHistoryLoadRequestIdRef.current = nextRequestId
    return {
      requestId: nextRequestId,
      mutationVersion: historyMutationVersionRef.current,
    }
  }, [])

  const markHistoryMutation = useCallback(() => {
    historyMutationVersionRef.current += 1
  }, [])

  const persistChatMessage = useCallback(
    async (
      threadId: string,
      role: "user" | "assistant" | "system",
      content: string,
      parentMessageId?: string | null
    ): Promise<{ id: string; timestamp?: string } | null> => {
      if (!threadId || isLocalThreadId(threadId)) return null
      try {
        const payload: Record<string, any> = { role, content }
        if (parentMessageId) {
          payload.parent_message_id = parentMessageId
        }
        const response = await tldwClient.addChatMessage(threadId, payload)
        const id = response?.id != null ? String(response.id) : null
        if (!id) return null
        return {
          id,
          timestamp: response?.created_at ? String(response.created_at) : undefined,
        }
      } catch (error) {
        if (isRequestConfigScopeChangedError(error)) throw error
        if (!isCurrent()) return null
        console.warn("Failed to persist chat message:", error)
        notifyPersistenceFailure()
        return null
      }
    },
    [isCurrent, notifyPersistenceFailure, tldwClient]
  )

  const persistRagContext = useCallback(
    async (messageId: string, context: RagContextData): Promise<boolean> => {
      try {
        const response = await tldwClient.fetchWithAuth(
          `/api/v1/chat/messages/${messageId}/rag-context`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              message_id: messageId,
              rag_context: context,
            }),
          }
        )
        if (!response.ok) {
          let errorDetails: string | unknown = ""
          try {
            errorDetails = await response.text()
          } catch (textError) {
            errorDetails = textError
          }
          console.error("Failed to persist RAG context:", {
            status: response.status,
            error: errorDetails,
          })
          return false
        }
        const result = await response.json()
        return result?.success ?? false
      } catch (error) {
        if (isRequestConfigScopeChangedError(error)) throw error
        // Metadata-only failure path: answers/sources remain usable even if context persistence fails.
        if (isCurrent()) console.error("Failed to persist RAG context:", error)
        return false
      }
    },
    [isCurrent, tldwClient]
  )

  const retrySync = useCallback(async (): Promise<boolean> => {
    if (!canStartPrivateOperation()) return false
    try {
      const messagesToSync = state.messages.filter(
        (candidate) =>
          candidate.role === "user" ||
          candidate.role === "assistant" ||
          candidate.role === "system"
      )
      if (messagesToSync.length === 0) {
        return false
      }

      let targetThreadId = state.currentThreadId
      if (!targetThreadId || isLocalThreadId(targetThreadId)) {
        const firstQuestion =
          messagesToSync.find((candidate) => candidate.role === "user")?.content ||
          state.resultQuery || state.query ||
          "Knowledge QA"
        targetThreadId = await createNewThread(firstQuestion)
        if (!targetThreadId) return false
      }

      if (!targetThreadId || isLocalThreadId(targetThreadId)) {
        dispatch({ type: "MARK_SYNC_FAILED" })
        return false
      }

      const postSyncTrust = normalizeKnowledgeAnswerTrust({
        answer: state.answer,
        results: state.results,
        citations: state.citations,
        hasRequiredMetadata: true,
        weakEvidence: hasWeakEvidence(
          state.results,
          state.settings.strip_min_relevance
        ),
      })
      const postSyncEvidenceOrigin =
        postSyncTrust.evidenceOrigin === "unknown_origin"
          ? undefined
          : postSyncTrust.evidenceOrigin
      const syncRagContextTrust = (ragContext: RagContextData): RagContextData => ({
        ...ragContext,
        trust_state: postSyncTrust.state,
        trust_reason_codes: postSyncTrust.reasonCodes,
        trust_evidence_origin: postSyncEvidenceOrigin,
        knowledge_trust: {
          ...(ragContext.knowledge_trust || {}),
          state: postSyncTrust.state,
          reasonCodes: postSyncTrust.reasonCodes,
          evidenceOrigin: postSyncTrust.evidenceOrigin,
        },
      })

      const syncedMessages: KnowledgeQAMessage[] = []
      // WP-48: rag-context writes depend only on their own message id, never
      // on parent chaining, so they are deferred off the sequential message
      // chain and settle in parallel once the chain completes. A server-side
      // whole-tail payload (note on TASK-13515) would replace both layers.
      const pendingRagContextWrites: Promise<boolean>[] = []
      let parentMessageId: string | null = null
      for (const messageToSync of messagesToSync) {
        const persisted = await persistChatMessage(
          targetThreadId,
          messageToSync.role,
          messageToSync.content,
          parentMessageId
        )
        if (!persisted?.id) {
          dispatch({ type: "MARK_SYNC_FAILED" })
          return false
        }
        parentMessageId = persisted.id

        const syncedRagContext =
          messageToSync.role === "assistant" && messageToSync.ragContext
            ? syncRagContextTrust(messageToSync.ragContext)
            : messageToSync.ragContext
        if (messageToSync.role === "assistant" && messageToSync.ragContext) {
          const ragContextWrite = persistRagContext(
            persisted.id,
            syncedRagContext as RagContextData
          )
          // Guard the early-exit paths above against unhandled rejections;
          // the awaited copy below preserves the failure semantics.
          ragContextWrite.catch(() => false)
          pendingRagContextWrites.push(ragContextWrite)
        }

        syncedMessages.push({
          ...messageToSync,
          id: persisted.id,
          conversationId: targetThreadId,
          timestamp: persisted.timestamp || messageToSync.timestamp,
          ragContext: syncedRagContext,
        })
      }

      const ragContextWriteResults = await Promise.all(pendingRagContextWrites)
      if (ragContextWriteResults.some((persisted) => !persisted)) {
        dispatch({ type: "MARK_SYNC_FAILED" })
        return false
      }

      dispatch({ type: "SET_THREAD_ID", payload: targetThreadId })
      dispatch({ type: "SET_MESSAGES", payload: syncedMessages })
      dispatch({
        type: "MARK_SYNC_SUCCEEDED",
        payload: {
          answerTrustState: postSyncTrust.state,
          answerTrustReasonCodes: postSyncTrust.reasonCodes,
          answerEvidenceOrigin:
            postSyncTrust.evidenceOrigin === "unknown_origin"
              ? null
              : postSyncTrust.evidenceOrigin,
        },
      })
      message.open({
        type: "success",
        content: "Conversation synced.",
        duration: 2,
      })
      return true
    } catch (error) {
      if (!isCurrent() || isRequestConfigScopeChangedError(error)) return false
      console.warn("Failed to retry Knowledge QA sync:", error)
      dispatch({ type: "MARK_SYNC_FAILED" })
      return false
    }
  }, [
    canStartPrivateOperation,
    createNewThread,
    dispatch,
    isCurrent,
    message,
    persistChatMessage,
    persistRagContext,
    state.answer,
    state.citations,
    state.currentThreadId,
    state.messages,
    state.query,
    state.resultQuery,
    state.results,
    state.settings.strip_min_relevance,
  ])

  const buildRagContext = useCallback(
    (
      question: string,
      results: RagResult[],
      answer: string | null,
      settings: RagSettings,
      answerTrustState: KnowledgeAnswerTrustState,
      answerTrustReasonCodes: KnowledgeTrustReasonCode[],
      answerEvidenceOrigin: EvidenceOrigin | null
    ): RagContextData => ({
      search_query: question,
      search_mode: settings.search_mode,
      settings_snapshot: createRestorableSettingsSnapshot(settings),
      retrieved_documents: results.map((r, index) => ({
        id: r.id,
        source_id: getResultSourceId(r) ?? undefined,
        source_type: r.sourceType || r.metadata?.source_type,
        title: r.metadata?.title,
        score: r.score,
        score_kind: r.score_kind,
        chunk_id: getResultChunkId(r) ?? undefined,
        excerpt: getResultEvidenceText(r) || undefined,
        evidence_origin: getEvidenceOrigin(r),
        source_status: getResultSourceStatus(r) ?? undefined,
        unavailable_reason: getResultUnavailableReason(r) ?? undefined,
        url: r.metadata?.url,
        page_number: r.metadata?.page_number,
        metadata: {
          original_result_index: getOriginalResultIndex(r, index),
          page_spans: r.metadata?.page_spans,
          start_char: r.metadata?.start_char,
          end_char: r.metadata?.end_char,
        },
      })),
      generated_answer: answer || undefined,
      trust_state: answerTrustState,
      trust_reason_codes: answerTrustReasonCodes,
      trust_evidence_origin: answerEvidenceOrigin ?? undefined,
      knowledge_trust: {
        state: answerTrustState,
        reasonCodes: answerTrustReasonCodes,
        evidenceOrigin: answerEvidenceOrigin ?? "unknown_origin",
      },
      timestamp: new Date().toISOString(),
    }),
    []
  )

  const runKnowledgeQuery = useCallback(
    async (
      question: string,
      addToHistory: boolean,
      settingsOverrides?: Partial<RagSettings>,
      queryPreset: RagPresetName = state.preset
    ) => {
      if (!canStartPrivateOperation()) return
      if (scopeHandoffPending) {
        dispatch({
          type: "SET_ERROR",
          payload: "Preparing this source selection. Please ask again once it is ready.",
        })
        return
      }
      if (invalidScopeHandoffRef.current) {
        dispatch({
          type: "SET_ERROR",
          payload:
            "This source selection is empty or invalid. Choose specific sources before asking.",
        })
        return
      }
      const trimmedQuery = question.trim()
      if (!trimmedQuery) return
      const queryWasTruncated = trimmedQuery.length > RAG_QUERY_MAX_LENGTH
      dispatch({
        type: "SET_QUERY_WARNING",
        payload: queryWasTruncated
          ? "Query exceeded 20,000 characters and was shortened before search."
          : null,
      })

      const searchStartedAt = Date.now()
      if (activeSearchAbortRef.current) {
        activeSearchAbortRef.current.abort("superseded")
      }
      beginThreadHydrationRequest()
      const abortController = new AbortController()
      const searchRequestId = activeSearchRequestIdRef.current + 1
      activeSearchRequestIdRef.current = searchRequestId
      activeSearchAbortRef.current = abortController
      const isStaleSearchRequest = () =>
        !isCurrent() ||
        abortController.signal.aborted ||
        activeSearchRequestIdRef.current !== searchRequestId ||
        activeSearchAbortRef.current !== abortController
      dispatch({ type: "SET_SEARCHING", payload: true })
      dispatch({ type: "SET_QUERY_STAGE", payload: "searching" })
      dispatch({ type: "SET_SEARCH_DETAILS", payload: null })
      const overrideSettings = settingsOverrides || {}
      const effectiveSettings: RagSettings = {
        ...state.settings,
        ...overrideSettings,
        include_media_ids: mergeNumberFilters(
          state.settings.include_media_ids,
          overrideSettings.include_media_ids,
          state.pinnedSourceFilters.mediaIds
        ),
        include_note_ids: mergeStringFilters(
          state.settings.include_note_ids,
          overrideSettings.include_note_ids,
          state.pinnedSourceFilters.noteIds
        ),
      }
      const resultScope = buildScopeSnapshot(queryPreset, effectiveSettings)
      const validateResultsForScope = (candidateResults: RagResult[]) =>
        validateKnowledgeResultScope({
          selectedSources: effectiveSettings.sources,
          selectedMediaIds: effectiveSettings.include_media_ids,
          selectedNoteIds: effectiveSettings.include_note_ids,
          webFallbackEnabled: Boolean(effectiveSettings.enable_web_fallback),
          results: candidateResults,
        })

      let threadId = state.currentThreadId
      try {
        if (!threadId) {
          threadId = await createNewThread(trimmedQuery, {
            shouldActivate: () => !isStaleSearchRequest(),
            cleanupRemoteIfSkipped: true,
          })
          if (isStaleSearchRequest()) {
            return
          }
          if (!threadId) {
            dispatch({ type: "CANCEL_SEARCH" })
            return
          }
        }
        let threadSyncFailed = Boolean(threadId && isLocalThreadId(threadId))
        const markThreadSyncFailed = () => {
          threadSyncFailed = true
          dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: true })
          dispatch({
            type: "SET_EXTENSION_FAILURE_STATE",
            payload: "search_succeeded_sync_failed",
          })
        }
        const isThreadSyncFailed = () =>
          threadSyncFailed || Boolean(threadId && isLocalThreadId(threadId))

        const userTimestamp = new Date().toISOString()
        const persistedUser = threadId
          ? await persistChatMessage(threadId, "user", trimmedQuery, null)
          : null
        if (isStaleSearchRequest()) {
          return
        }
        if (threadId && !isLocalThreadId(threadId) && !persistedUser) {
          markThreadSyncFailed()
        }
        const userMessageId = persistedUser?.id || crypto.randomUUID()

        if (threadId) {
          const userMessage: KnowledgeQAMessage = {
            id: userMessageId,
            conversationId: threadId,
            role: "user",
            content: trimmedQuery,
            timestamp: persistedUser?.timestamp || userTimestamp,
          }
          dispatch({ type: "ADD_MESSAGE", payload: userMessage })
        }

        const { options, timeoutMs } = buildRagSearchRequest({
          ...effectiveSettings,
          query: trimmedQuery,
          enable_web_fallback: effectiveSettings.enable_web_fallback,
        })
        // Only completed turns supply follow-up context. Failed/cancelled user
        // messages remain in history, but must not acquire a later retry's answer.
        const chatHistory: Array<{
          role: "user" | "assistant"
          content: string
        }> = []
        let previousQuestion: KnowledgeQAMessage | null = null
        for (const message of state.messages) {
          if (message.role === "user") previousQuestion = message
          else if (message.role === "assistant" && previousQuestion) {
            if (
              message.content?.trim() &&
              message.ragContext?.trust_state !== "failed_search"
            ) {
              chatHistory.push(
                { role: "user", content: previousQuestion.content },
                { role: "assistant", content: message.content },
              )
            }
            previousQuestion = null
          }
        }
        if (chatHistory.length > 0) options.chat_history = chatHistory

        const canAttemptStreaming =
          streamingFeatureEnabled &&
          effectiveSettings.enable_generation &&
          typeof (tldwClient as {
            ragSearchStream?: (
              query: string,
              options?: Record<string, unknown>
            ) => AsyncGenerator<any, void, unknown>
          }).ragSearchStream === "function"

        let results: RagResult[] = []
        let answer: string | null = null
        let usedStreaming = false
        let resolvedSearchDetails: SearchRuntimeDetails | null = null
        let backendTrust: KnowledgeTrustMetadata | null = null
        let clarificationRequired = false

        if (
          canAttemptStreaming &&
          typeof (tldwClient as {
            ragSearchStream?: (
              query: string,
              options?: Record<string, unknown>
            ) => AsyncGenerator<any, void, unknown>
          }).ragSearchStream === "function"
        ) {
          let streamResults: RagResult[] = []
          let streamAnswer = ""
          let observedStreamOutput = false
          let terminalEvent: RagTerminalEvent | null = null
          let streamWhyPayload: unknown = null
          let streamSourceStatusPayload: unknown = null
          let streamEnded = false
          const publishPartialResults = () => {
            const scopeValidation = validateResultsForScope(streamResults)
            const partialResults = scopeValidation.acceptedResults
            if (scopeValidation.violations.length > 0) {
              dispatch({
                type: "SET_QUERY_WARNING",
                payload: "Some returned sources were hidden because they were outside the selected source scope.",
              })
            }
            const partialAnswer = normalizeAnswerText(streamAnswer)
            const visibleCitationIndexes = new Set(
              partialResults.map((result, index) => getOriginalResultIndex(result, index) + 1)
            )
            const partialCitations = partialAnswer
              ? parseCitations(partialAnswer, streamResults).filter(citation =>
                  visibleCitationIndexes.has(citation.index)
                )
              : []
            const partialTrust = normalizeKnowledgeAnswerTrust({
              answer: partialAnswer,
              results: partialResults,
              citations: partialCitations,
              hasRequiredMetadata: true,
              syncFailed: isThreadSyncFailed(),
              weakEvidence: hasWeakEvidence(partialResults, effectiveSettings.strip_min_relevance),
            })
            dispatch({
              type: "SET_PARTIAL_RESULTS",
              payload: {
                query: trimmedQuery,
                scope: resultScope,
                results: partialResults,
                answer: partialAnswer,
                citations: partialCitations,
                answerTrustState: partialTrust.state,
                answerTrustReasonCodes: partialTrust.reasonCodes,
                answerEvidenceOrigin:
                  partialTrust.evidenceOrigin === "unknown_origin"
                    ? null
                    : partialTrust.evidenceOrigin,
              },
            })
          }
          const streamingUpdateScheduler = createStreamingUpdateScheduler<null>({
            shouldFlush: () => !streamEnded && !isStaleSearchRequest(),
            // Deltas use the same scope-validated publication path as contexts.
            apply: publishPartialResults,
          })
          abortController.signal.addEventListener("abort", streamingUpdateScheduler.cancel, { once: true })

          try {
            for await (const event of (tldwClient as {
              ragSearchStream: (
                query: string,
                options?: Record<string, unknown>
              ) => AsyncGenerator<any, void, unknown>
            }).ragSearchStream(trimmedQuery, {
              ...options,
              timeoutMs,
              signal: abortController.signal,
            })) {
              if (isStaleSearchRequest()) {
                streamingUpdateScheduler.cancel()
                return
              }
              if (terminalEvent) {
                throw new RagTerminalStreamError(
                  "Invalid RAG terminal stream event."
                )
              }
              const parsedTerminalEvent = parseRagTerminalEvent(event)
              if (parsedTerminalEvent) {
                if (
                  parsedTerminalEvent.output_emitted !== observedStreamOutput
                ) {
                  throw new RagTerminalStreamError(
                    "Invalid RAG terminal stream event."
                  )
                }
                terminalEvent = parsedTerminalEvent
                continue
              }
              const eventType = typeof event?.type === "string" ? event.type : ""

              if (eventType === "clarification" && event.required === true) {
                clarificationRequired = true
                dispatch({ type: "SET_QUERY_STAGE", payload: "clarification" })
                continue
              }

              if (eventType === "contexts" && Array.isArray(event?.contexts)) {
                dispatch({ type: "SET_QUERY_STAGE", payload: "ranking" })
                const securityWarning = getSecurityFilterWarning(event.security_filter)
                if (securityWarning) {
                  dispatch({ type: "SET_QUERY_WARNING", payload: securityWarning })
                }
                streamResults = mapStreamingContextsToResults(event.contexts)
                streamWhyPayload = event?.why
                streamSourceStatusPayload =
                  event?.source_status ?? event?.metadata?.source_status ?? null
                resolvedSearchDetails = buildSearchDetailsFromStreaming(
                  streamResults,
                  streamWhyPayload,
                  streamSourceStatusPayload,
                  effectiveSettings
                )
                dispatch({
                  type: "SET_SEARCH_DETAILS",
                  payload: resolvedSearchDetails,
                })
                publishPartialResults()
                continue
              }

              if (eventType === "delta") {
                dispatch({ type: "SET_QUERY_STAGE", payload: clarificationRequired ? "clarification" : "generating" })
                const deltaText =
                  typeof event?.text === "string" ? event.text : ""
                if (!deltaText) continue
                observedStreamOutput = true
                streamAnswer += deltaText
                streamingUpdateScheduler.schedule(null)
                continue
              }
            }

            // Land the final buffered partial state before terminal handling
            // so no streamed content is lost, then stop any trailing flush
            // from racing the terminal/error dispatches.
            streamingUpdateScheduler.flushNow()
            streamEnded = true

            if (!terminalEvent) {
              throw new RagTerminalStreamError(
                "Search stream ended before terminal completion."
              )
            }
            if (terminalEvent.type === "error") {
              throw new RagTerminalStreamError(
                terminalEvent.message,
                terminalEvent
              )
            }
            const normalizedStreamAnswer = normalizeAnswerText(streamAnswer)
            results = streamResults
            answer = normalizedStreamAnswer
            usedStreaming = true
            resolvedSearchDetails = buildSearchDetailsFromStreaming(
              streamResults,
              streamWhyPayload,
              streamSourceStatusPayload,
              effectiveSettings
            )
          } catch (streamError) {
            const streamMessage =
              streamError instanceof Error
                ? streamError.message
                : String(streamError ?? "")
            const isStreamAbort =
              abortController.signal.aborted ||
              (streamError as { name?: string } | null)?.name === "AbortError" ||
              /abort|cancel/i.test(streamMessage)
            if (isStreamAbort) {
              throw streamError
            }
            streamingUpdateScheduler.flushNow()
            streamEnded = true
            if (
              streamError instanceof RagTerminalStreamError &&
              streamError.event &&
              mayReplayNonStream(streamError.event)
            ) {
              console.warn(
                "Streaming is unavailable before provider dispatch; using standard search."
              )
            } else {
              throw streamError
            }
          } finally {
            streamEnded = true
            streamingUpdateScheduler.cancel()
            abortController.signal.removeEventListener("abort", streamingUpdateScheduler.cancel)
          }
        }

        if (!usedStreaming) {
          dispatch({ type: "SET_QUERY_STAGE", payload: "ranking" })
          const response = await tldwClient.ragSearch(trimmedQuery, {
            ...options,
            timeoutMs,
            signal: abortController.signal,
          })
          if (isStaleSearchRequest()) {
            return
          }
          const extracted = extractRagResponse(response)
          results = extracted.results
          answer = extracted.answer
          backendTrust = extractKnowledgeTrustMetadata(extracted.metadata)
          const clarification = extracted.metadata?.clarification
          clarificationRequired =
            typeof clarification === "object" && clarification !== null &&
            "required" in clarification && clarification.required === true
          if (answer) {
            dispatch({ type: "SET_QUERY_STAGE", payload: "generating" })
          }
          resolvedSearchDetails = buildSearchDetailsFromResponse(
            extracted,
            results,
            effectiveSettings
          )
          const securityWarning = getSecurityFilterWarning(extracted.metadata?.security_filter)
          if (securityWarning) {
            dispatch({ type: "SET_QUERY_WARNING", payload: securityWarning })
          }
        }

        if (isStaleSearchRequest()) {
          return
        }
        const originalResults = results
        const scopeValidation = validateResultsForScope(originalResults)
        if (scopeValidation.violations.length > 0) {
          console.warn("Knowledge QA returned out-of-scope sources:", {
            violations: scopeValidation.violations,
          })
          results = scopeValidation.acceptedResults
          dispatch({
            type: "SET_QUERY_WARNING",
            payload:
              "Some returned sources were hidden because they were outside the selected source scope.",
          })
        }

        // Parse citations from answer
        dispatch({ type: "SET_QUERY_STAGE", payload: clarificationRequired ? "clarification" : "verifying" })
        const visibleCitationIndexes = new Set(
          results.map((result, index) => getOriginalResultIndex(result, index) + 1)
        )
        const citations = answer
          ? parseCitations(answer, originalResults).filter((citation) =>
              visibleCitationIndexes.has(citation.index)
            )
          : []
        const answerTrust = normalizeKnowledgeAnswerTrust({
          answer,
          results,
          citations,
          backendTrust,
          hasRequiredMetadata: true,
          syncFailed: isThreadSyncFailed(),
          weakEvidence: hasWeakEvidence(results, effectiveSettings.strip_min_relevance),
        })
        const answerTrustState = answerTrust.state
        const answerTrustReasonCodes = answerTrust.reasonCodes
        const answerEvidenceOrigin =
          answerTrust.evidenceOrigin === "unknown_origin"
            ? null
            : answerTrust.evidenceOrigin

        dispatch({
          type: "SET_RESULTS",
          payload: {
            query: trimmedQuery,
            scope: resultScope,
            results,
            answer,
            citations,
            completedGenerationEnabled: effectiveSettings.enable_generation,
            clarificationRequired,
            answerTrustState,
            answerTrustReasonCodes,
            answerEvidenceOrigin,
          },
        })
        dispatch({ type: "SET_SEARCH_DETAILS", payload: resolvedSearchDetails })
        void trackKnowledgeQaSearchMetric({
          type: "search_complete",
          duration_ms: Date.now() - searchStartedAt,
          result_count: results.length,
          has_answer: Boolean(answer),
          used_streaming: usedStreaming,
        })

        let assistantMessageId: string | null = null
        const ragContext = buildRagContext(
          trimmedQuery,
          results,
          answer,
          effectiveSettings,
          answerTrustState,
          answerTrustReasonCodes,
          answerEvidenceOrigin
        )
        if (clarificationRequired) ragContext.clarification_required = true

        if (answer && threadId) {
          const persistedAssistant = await persistChatMessage(
            threadId,
            "assistant",
            answer,
            persistedUser?.id
          )
          if (isStaleSearchRequest()) {
            return
          }
          if (threadId && !isLocalThreadId(threadId) && !persistedAssistant?.id) {
            markThreadSyncFailed()
          }
          assistantMessageId = persistedAssistant?.id || crypto.randomUUID()
          const assistantMessage: KnowledgeQAMessage = {
            id: assistantMessageId,
            conversationId: threadId,
            role: "assistant",
            content: answer,
            timestamp: persistedAssistant?.timestamp || new Date().toISOString(),
            ragContext,
          }
          dispatch({ type: "ADD_MESSAGE", payload: assistantMessage })

          if (persistedAssistant?.id) {
            const persistedContext = await persistRagContext(
              persistedAssistant.id,
              ragContext
            )
            if (isStaleSearchRequest()) {
              return
            }
            if (!persistedContext) {
              markThreadSyncFailed()
            }
          }
        }

        if (isStaleSearchRequest()) {
          return
        }
        if (isThreadSyncFailed() && answerTrustState !== "unsynced_local_result") {
          dispatch({ type: "MARK_SYNC_FAILED" })
        }
        if (addToHistory) {
          const historyTrustState = isThreadSyncFailed()
            ? "unsynced_local_result"
            : answerTrustState
          const historyItem: SearchHistoryItem = {
            id: crypto.randomUUID(),
            query: trimmedQuery,
            timestamp: new Date().toISOString(),
            sourcesCount: results.length,
            hasAnswer: !!answer,
            answerPreview: truncateAnswerPreview(answer),
            preset: queryPreset,
            settingsSnapshot: createRestorableSettingsSnapshot(effectiveSettings),
            conversationId: threadId && !isLocalThreadId(threadId) ? threadId : undefined,
            messageId: assistantMessageId || undefined,
            keywords: [KNOWLEDGE_QA_KEYWORD],
            trustState: historyTrustState,
            trustReasonCodes: answerTrustReasonCodes,
            evidenceOrigin: answerEvidenceOrigin ?? undefined,
            sourceStatus:
              resolvedSearchDetails?.sourceStatus ??
              buildHistorySourceStatusFromResults(results),
            unsynced: historyTrustState === "unsynced_local_result",
            citationCount: citations.length,
          }
          markHistoryMutation()
          dispatch({ type: "ADD_HISTORY_ITEM", payload: historyItem })
        }
      } catch (error) {
        const rawErrorMessage =
          error instanceof Error
            ? error.message
            : typeof error === "string"
              ? error
              : ""
        const isAbortError =
          abortController.signal.aborted ||
          (error as { name?: string } | null)?.name === "AbortError" ||
          /abort|cancel/i.test(rawErrorMessage)

        if (isStaleSearchRequest()) {
          return
        }
        if (isRequestConfigScopeChangedError(error)) {
          dispatch({ type: "CANCEL_SEARCH" })
          return
        }
        if (isAbortError) {
          const abortReason = abortController.signal.reason
          if (abortReason === "clear" || abortReason === "superseded") {
            dispatch({ type: "SET_ERROR", payload: null })
            return
          }
          if (abortReason === "cancel") {
            dispatch({ type: "CANCEL_SEARCH" })
            return
          }
        }
        console.warn(
          "Search failed:",
          getKnowledgeQaSearchErrorLogCode(error)
        )
        const errorMessage = mapKnowledgeQaSearchErrorMessage(error, "Search failed")
        dispatch({
          type: "SET_ERROR",
          payload: errorMessage,
        })
        if (addToHistory) {
          const historyItem: SearchHistoryItem = {
            id: crypto.randomUUID(),
            query: trimmedQuery,
            timestamp: new Date().toISOString(),
            sourcesCount: 0,
            hasAnswer: false,
            preset: queryPreset,
            settingsSnapshot: createRestorableSettingsSnapshot(effectiveSettings),
            conversationId: threadId && !isLocalThreadId(threadId) ? threadId : undefined,
            keywords: [KNOWLEDGE_QA_KEYWORD],
            trustState: "failed_search",
            trustReasonCodes: [],
            unsynced: Boolean(threadId && isLocalThreadId(threadId)),
            citationCount: 0,
          }
          markHistoryMutation()
          dispatch({ type: "ADD_HISTORY_ITEM", payload: historyItem })
        }
      } finally {
        if (activeSearchAbortRef.current === abortController) {
          activeSearchAbortRef.current = null
        }
      }
    },
    [
      canStartPrivateOperation,
      scopeHandoffPending,
      dispatch,
      beginThreadHydrationRequest,
      state.settings,
      state.pinnedSourceFilters.mediaIds,
      state.pinnedSourceFilters.noteIds,
      state.currentThreadId,
      state.preset,
      state.messages,
      persistChatMessage,
      isCurrent,
      createNewThread,
      streamingFeatureEnabled,
      tldwClient,
      buildRagContext,
      persistRagContext,
      markHistoryMutation,
    ]
  )

  const cancelSearch = useCallback(() => {
    if (!state.isSearching || !activeSearchAbortRef.current) return

    const abortController = activeSearchAbortRef.current
    activeSearchRequestIdRef.current += 1
    activeSearchAbortRef.current = null
    abortController.abort("cancel")
    dispatch({ type: "CANCEL_SEARCH" })
    void trackKnowledgeQaSearchMetric({ type: "search_cancel" })
    message.open({
      type: "info",
      content: "Search cancelled.",
      duration: 2,
    })
  }, [dispatch, message, state.isSearching])

  const search = useCallback(async (queryOverride?: string) => {
    // SearchBar keeps the raw query in local state and syncs the reducer on a
    // 250ms debounce; on submit it passes its current text explicitly so the
    // request never waits on (or races) that sync (WP-08).
    const queryText =
      typeof queryOverride === "string" ? queryOverride : state.query
    const queryLength = queryText.trim().length
    if (queryLength > 0) {
      void trackKnowledgeQaSearchMetric({
        type: "search_submit",
        query_length: queryLength,
      })
    }
    await runKnowledgeQuery(queryText, true)
  }, [state.query, runKnowledgeQuery])

  const rerunWithTokenLimit = useCallback(
    async (tokenLimit: number) => {
      const normalized = Math.max(64, Math.min(8192, Math.round(tokenLimit)))
      await runKnowledgeQuery(state.resultQuery ?? state.query, false, {
        max_generation_tokens: normalized,
        enable_generation: true,
      })
    },
    [runKnowledgeQuery, state.query, state.resultQuery]
  )

  const clearResults = useCallback(() => {
    const hasClearableState =
      state.results.length > 0 ||
      Boolean(state.answer) ||
      state.messages.length > 0 ||
      Boolean(state.currentThreadId)
    if (hasClearableState) {
      void trackKnowledgeQaSearchMetric({ type: "search_clear_full" })
    }

    if (activeSearchAbortRef.current) {
      activeSearchAbortRef.current.abort("clear")
      activeSearchAbortRef.current = null
    }
    beginThreadHydrationRequest()
    dispatch({ type: "CLEAR_RESULTS" })
    dispatch({ type: "SET_THREAD_ID", payload: null })
    dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: false })
    dispatch({ type: "SET_MESSAGES", payload: [] })
  }, [
    beginThreadHydrationRequest,
    dispatch,
    state.answer,
    state.currentThreadId,
    state.messages.length,
    state.results.length,
  ])

  const startNewTopic = useCallback(async (): Promise<string | null> => {
    if (!canStartPrivateOperation()) return null
    clearResults()
    dispatch({ type: "SET_QUERY", payload: "" })
    const newTopicRequestId = beginThreadHydrationRequest()
    return await createNewThread(undefined, {
      shouldActivate: () =>
        activeThreadHydrationRequestIdRef.current === newTopicRequestId,
      cleanupRemoteIfSkipped: true,
    })
  }, [beginThreadHydrationRequest, canStartPrivateOperation, clearResults, createNewThread, dispatch])

  const selectThread = useCallback(async (threadId: string): Promise<ThreadHydrationResult> => {
    const threadHydrationRequestId = beginThreadHydrationRequest()
    const isStaleThreadHydrationRequest = () =>
      !isCurrent() ||
      activeThreadHydrationRequestIdRef.current !== threadHydrationRequestId

    if (activeSearchAbortRef.current) {
      activeSearchAbortRef.current.abort("superseded")
      activeSearchAbortRef.current = null
    }

    if (isLocalThreadId(threadId)) {
      dispatch({ type: "SET_THREAD_ID", payload: threadId })
      dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: true })
      dispatch({
        type: "SET_PINNED_SOURCE_FILTERS",
        payload: { mediaIds: [], noteIds: [] },
      })
      dispatch({ type: "SET_ERROR", payload: null })
      dispatch({ type: "SET_MESSAGES", payload: [] })
      dispatch({ type: "CLEAR_RESULTS" })
      return true
    }

    try {
      // Load messages with RAG context
      const response = await tldwClient.fetchWithAuth(
        `/api/v1/chat/conversations/${threadId}/messages-with-context?include_rag_context=true`
      )
      if (isStaleThreadHydrationRequest()) {
        return false
      }
      if (!response.ok) {
        throw Object.assign(new Error(`Failed to load thread (HTTP ${response.status})`), { status: response.status })
      }
      const rawMessages = await response.json()
      if (isStaleThreadHydrationRequest()) {
        return false
      }
      const messages = normalizeMessagesWithContext(rawMessages, threadId)
      dispatch({ type: "SET_THREAD_ID", payload: threadId })
      dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: false })
      dispatch({
        type: "SET_PINNED_SOURCE_FILTERS",
        payload: { mediaIds: [], noteIds: [] },
      })
      dispatch({ type: "SET_ERROR", payload: null })
      dispatch({ type: "SET_MESSAGES", payload: messages })

      const hydration = deriveThreadHydrationState(messages)
      const matchingHistoryItem = state.searchHistory.find(
        (item) => item.conversationId === threadId
      )
      const restoredScopePayload = {
        preset: matchingHistoryItem?.preset,
        settingsSnapshot:
          hydration?.settingsSnapshot ??
          normalizeRestorableSettingsSnapshot(matchingHistoryItem?.settingsSnapshot),
      }
      const restoredScope = resolveHydratedScopeState(state.preset, state.settings, restoredScopePayload)
      if (hydration?.query) {
        dispatch({ type: "SET_QUERY", payload: hydration.query })
      }
      if (hydration && (hydration.results.length > 0 || hydration.answer)) {
        dispatch({
          type: "SET_RESULTS",
          payload: {
            query: hydration.query,
            clarificationRequired: hydration.clarificationRequired,
            scope: buildScopeSnapshot(restoredScope.nextPreset, restoredScope.nextSettings),
            completedGenerationEnabled: hydration.settingsSnapshot?.enable_generation ?? null,
            results: hydration.results,
            answer: hydration.answer,
            citations: hydration.citations,
            answerTrustState: hydration.answerTrustState,
            answerTrustReasonCodes: hydration.answerTrustReasonCodes,
            answerEvidenceOrigin: hydration.answerEvidenceOrigin,
          },
        })
      } else {
        dispatch({ type: "CLEAR_RESULTS" })
      }

      dispatch({
        type: "HYDRATE_RESTORED_SCOPE",
        payload: restoredScopePayload,
      })
      if (matchingHistoryItem && hydration) {
        markHistoryMutation()
        dispatch({
          type: "UPDATE_HISTORY_ITEM",
          payload: {
            id: matchingHistoryItem.id,
            patch: {
              answerPreview: hydration.answerPreview,
              hasAnswer: Boolean(hydration.answer),
              sourcesCount: hydration.sourcesCount || matchingHistoryItem.sourcesCount,
              trustState: hydration.answerTrustState,
              trustReasonCodes: hydration.answerTrustReasonCodes,
              evidenceOrigin: hydration.answerEvidenceOrigin ?? undefined,
              sourceStatus: hydration.sourceStatus,
              unsynced: hydration.answerTrustState === "unsynced_local_result",
              citationCount: hydration.citations.length,
            },
          },
        })
      }
      return true
    } catch (error) {
      if (isStaleThreadHydrationRequest()) {
        return false
      }
      if ([403, 404].includes(Number((error as { status?: number })?.status))) {
        dispatch({ type: "CLEAR_RESULTS" })
        dispatch({ type: "SET_MESSAGES", payload: [] })
        dispatch({ type: "SET_THREAD_ID", payload: null })
      } else {
        console.warn("Failed to load thread messages:", error)
      }
      dispatch({ type: "SET_ERROR", payload: "Unable to load this conversation right now." })
      return classifyThreadHydrationFailure(error)
    }
  }, [
    beginThreadHydrationRequest,
    dispatch,
    isCurrent,
    markHistoryMutation,
    state.preset,
    state.settings,
    state.searchHistory,
    tldwClient,
  ])

  const selectSharedThread = useCallback(
    async (shareToken: string): Promise<ThreadHydrationResult> => {
      const threadHydrationRequestId = beginThreadHydrationRequest()
      const isStaleThreadHydrationRequest = () =>
        !isCurrent() ||
        activeThreadHydrationRequestIdRef.current !== threadHydrationRequestId
      const trimmedToken = shareToken.trim()
      if (!trimmedToken) {
        dispatch({ type: "SET_ERROR", payload: "Shared link is invalid." })
        return "terminal"
      }

      if (activeSearchAbortRef.current) {
        activeSearchAbortRef.current.abort("superseded")
        activeSearchAbortRef.current = null
      }

      try {
        const payload = await tldwClient.resolveConversationShareLink(trimmedToken)
        if (isStaleThreadHydrationRequest()) {
          return false
        }
        const conversationId =
          typeof payload?.conversation_id === "string" &&
          payload.conversation_id.trim().length > 0
            ? payload.conversation_id.trim()
            : `shared-${crypto.randomUUID()}`
        const rawMessages = Array.isArray(payload?.messages) ? payload.messages : []
        const messages = normalizeMessagesWithContext(rawMessages, conversationId)

        dispatch({ type: "SET_THREAD_ID", payload: null })
        dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: false })
        dispatch({ type: "SET_MESSAGES", payload: messages })
        dispatch({ type: "SET_SEARCH_DETAILS", payload: null })
        dispatch({
          type: "SET_PINNED_SOURCE_FILTERS",
          payload: { mediaIds: [], noteIds: [] },
        })
        dispatch({ type: "SET_ERROR", payload: null })

        const hydration = deriveThreadHydrationState(messages)
        const restoredScopePayload = { settingsSnapshot: hydration?.settingsSnapshot ?? null }
        const restoredScope = resolveHydratedScopeState(state.preset, state.settings, restoredScopePayload)
        if (hydration?.query) {
          dispatch({ type: "SET_QUERY", payload: hydration.query })
        }
        if (hydration && (hydration.results.length > 0 || hydration.answer)) {
          dispatch({
            type: "SET_RESULTS",
            payload: {
              query: hydration.query,
              clarificationRequired: hydration.clarificationRequired,
              scope: buildScopeSnapshot(restoredScope.nextPreset, restoredScope.nextSettings),
              completedGenerationEnabled: hydration.settingsSnapshot?.enable_generation ?? null,
              results: hydration.results,
              answer: hydration.answer,
              citations: hydration.citations,
              answerTrustState: hydration.answerTrustState,
              answerTrustReasonCodes: hydration.answerTrustReasonCodes,
              answerEvidenceOrigin: hydration.answerEvidenceOrigin,
            },
          })
        } else {
          dispatch({ type: "CLEAR_RESULTS" })
        }
        dispatch({
          type: "HYDRATE_RESTORED_SCOPE",
          payload: restoredScopePayload,
        })
        return true
      } catch (error) {
        if (isStaleThreadHydrationRequest()) {
          return false
        }
        console.error("Failed to load shared thread:", error)
        dispatch({ type: "SET_THREAD_ID", payload: null })
        dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: false })
        dispatch({ type: "SET_MESSAGES", payload: [] })
        dispatch({ type: "SET_SEARCH_DETAILS", payload: null })
        dispatch({
          type: "SET_PINNED_SOURCE_FILTERS",
          payload: { mediaIds: [], noteIds: [] },
        })
        dispatch({ type: "CLEAR_RESULTS" })
        dispatch({
          type: "SET_ERROR",
          payload: "Unable to open this shared conversation link.",
        })
        return classifyThreadHydrationFailure(error)
      }
    },
    [beginThreadHydrationRequest, dispatch, isCurrent, state.preset, state.settings, tldwClient]
  )

  const branchFromTurn = useCallback(
    async (messageId: string) => {
      if (!canStartPrivateOperation()) return
      const branchRequestId = beginThreadHydrationRequest()
      const isStaleBranchRequest = () =>
        !isCurrent() ||
        activeThreadHydrationRequestIdRef.current !== branchRequestId

      if (activeSearchAbortRef.current) {
        activeSearchAbortRef.current.abort("superseded")
        activeSearchAbortRef.current = null
      }

      const branchSeedMessages = sliceMessagesForBranch(state.messages, messageId)
      if (branchSeedMessages.length === 0) {
        message.open({
          type: "warning",
          content: "Unable to branch from that turn.",
          duration: 3,
        })
        return
      }

      const branchSourceQuestion =
        branchSeedMessages.find((entry) => entry.id === messageId)?.content?.trim() || ""
      const branchTitle =
        branchSourceQuestion.length > 0
          ? `Branch: ${branchSourceQuestion.slice(0, 64)}`
          : "Knowledge QA Branch"
      const parentConversationId =
        state.currentThreadId && !isLocalThreadId(state.currentThreadId)
          ? state.currentThreadId
          : undefined
      const cleanupStaleBranchThread = async (threadId: string) => {
        if (!threadId || isLocalThreadId(threadId)) {
          return
        }
        try {
          await tldwClient.deleteChat(threadId)
        } catch (cleanupError) {
          console.warn("Failed to delete stale branch conversation:", cleanupError)
        }
      }
      const branchThreadId = await createNewThread(branchTitle, {
        parentConversationId,
        forkedFromMessageId: messageId,
        shouldActivate: () => !isStaleBranchRequest(),
        cleanupRemoteIfSkipped: true,
      })
      if (!branchThreadId || isStaleBranchRequest()) {
        return
      }

      const branchedMessages: KnowledgeQAMessage[] = []
      let parentMessageId: string | null = null

      for (const sourceMessage of branchSeedMessages) {
        let persisted: Awaited<ReturnType<typeof persistChatMessage>>
        try {
          persisted = await persistChatMessage(
            branchThreadId,
            sourceMessage.role,
            sourceMessage.content,
            parentMessageId
          )
        } catch (error) {
          if (!isCurrent() || isRequestConfigScopeChangedError(error)) return
          throw error
        }
        if (isStaleBranchRequest()) {
          await cleanupStaleBranchThread(branchThreadId)
          return
        }
        const nextMessageId = persisted?.id || crypto.randomUUID()
        parentMessageId = persisted?.id || null

        const branchMessage: KnowledgeQAMessage = {
          ...sourceMessage,
          id: nextMessageId,
          conversationId: branchThreadId,
          timestamp: persisted?.timestamp || sourceMessage.timestamp,
        }
        branchedMessages.push(branchMessage)

        if (
          sourceMessage.role === "assistant" &&
          sourceMessage.ragContext &&
          persisted?.id
        ) {
          try {
            await persistRagContext(persisted.id, sourceMessage.ragContext)
          } catch (error) {
            if (!isCurrent() || isRequestConfigScopeChangedError(error)) return
            throw error
          }
          if (isStaleBranchRequest()) {
            await cleanupStaleBranchThread(branchThreadId)
            return
          }
        }
      }

      if (isStaleBranchRequest()) {
        await cleanupStaleBranchThread(branchThreadId)
        return
      }

      dispatch({ type: "SET_THREAD_ID", payload: branchThreadId })
      dispatch({ type: "SET_LOCAL_ONLY_THREAD", payload: isLocalThreadId(branchThreadId) })
      dispatch({ type: "SET_MESSAGES", payload: branchedMessages })
      dispatch({ type: "SET_SEARCH_DETAILS", payload: null })
      dispatch({
        type: "SET_PINNED_SOURCE_FILTERS",
        payload: { mediaIds: [], noteIds: [] },
      })

      const hydration = deriveThreadHydrationState(branchedMessages)
      const restoredScopePayload = { settingsSnapshot: hydration?.settingsSnapshot ?? null }
      const restoredScope = resolveHydratedScopeState(state.preset, state.settings, restoredScopePayload)
      if (hydration?.query) {
        dispatch({ type: "SET_QUERY", payload: hydration.query })
      }
      if (hydration && (hydration.results.length > 0 || hydration.answer)) {
        dispatch({
          type: "SET_RESULTS",
          payload: {
            query: hydration.query,
            clarificationRequired: hydration.clarificationRequired,
            scope: buildScopeSnapshot(restoredScope.nextPreset, restoredScope.nextSettings),
            completedGenerationEnabled: hydration.settingsSnapshot?.enable_generation ?? null,
            results: hydration.results,
            answer: hydration.answer,
            citations: hydration.citations,
            answerTrustState: isLocalThreadId(branchThreadId)
              ? "unsynced_local_result"
              : hydration.answerTrustState,
            answerTrustReasonCodes: isLocalThreadId(branchThreadId)
              ? []
              : hydration.answerTrustReasonCodes,
            answerEvidenceOrigin: hydration.answerEvidenceOrigin,
          },
        })
      } else {
        dispatch({ type: "CLEAR_RESULTS" })
      }

      dispatch({ type: "HYDRATE_RESTORED_SCOPE", payload: restoredScopePayload })

      message.open({
        type: "success",
        content: "Branch created from selected turn.",
        duration: 3,
      })
    },
    [
      beginThreadHydrationRequest,
      canStartPrivateOperation,
      createNewThread,
      dispatch,
      isCurrent,
      message,
      persistChatMessage,
      persistRagContext,
      state.currentThreadId,
      state.messages,
      state.preset,
      state.settings,
      tldwClient,
    ]
  )

  const askFollowUp = useCallback(
    async (question: string) => {
      await runKnowledgeQuery(question, false)
    },
    [runKnowledgeQuery]
  )

  const setPreset = useCallback((preset: RagPresetName) => {
    dispatch({ type: "SET_PRESET", payload: preset })
  }, [dispatch])

  const updateSetting = useCallback(
    <K extends keyof RagSettings>(key: K, value: RagSettings[K]) => {
      if (
        (key === "sources" ||
          key === "include_media_ids" ||
          key === "include_note_ids") &&
        Array.isArray(value) &&
        value.length > 0
      ) {
        invalidScopeHandoffRef.current = false
        dispatch({ type: "SET_ERROR", payload: null })
      }
      dispatch({ type: "UPDATE_SETTING", payload: { key, value } })
    },
    [dispatch],
  )

  const resetSettings = useCallback(() => {
    dispatch({ type: "SET_SETTINGS", payload: { ...DEFAULT_RAG_SETTINGS, ...KNOWLEDGE_QA_SETTINGS_OVERRIDES } })
    dispatch({ type: "SET_PRESET", payload: "balanced" })
  }, [dispatch])

  const toggleExpertMode = useCallback(() => {
    dispatch({ type: "TOGGLE_EXPERT_MODE" })
  }, [dispatch])

  const loadSearchHistory = useCallback(async () => {
    if (!historyStorageKey || !isCurrent()) return
    const { requestId, mutationVersion } = beginHistoryLoadRequest()
    // Load from local storage for now
    let storedItems: SearchHistoryItem[] = []
    try {
      const stored = localStorage.getItem(historyStorageKey)
      if (stored) {
        try {
          const parsed = JSON.parse(stored)
          storedItems = Array.isArray(parsed) ? parsed.slice(0, 100) : []
          dispatch({ type: "SET_SEARCH_HISTORY", payload: storedItems })
        } catch (error) {
          console.error("Failed to parse Knowledge QA local history:", error)
        }
      }
      // Best-effort: merge server conversation history for cross-session continuity
      try {
        const response = await tldwClient.fetchWithAuth(
          `/api/v1/chat/conversations?order_by=recency&limit=50&keywords=${encodeURIComponent(
            KNOWLEDGE_QA_KEYWORD
          )}`
        )
        if (response.ok) {
          const data = await response.json()
          if (
            activeHistoryLoadRequestIdRef.current !== requestId ||
            historyMutationVersionRef.current !== mutationVersion
          ) {
            return
          }
          const items: any[] = Array.isArray(data)
            ? data
            : data?.items || data?.conversations || data?.chats || data?.results || []
          const serverHistory: SearchHistoryItem[] = items
            .map((conv) => {
              const id =
                conv?.id ||
                conv?.conversation_id ||
                conv?.chat_id ||
                conv?.chatId
              if (!id) return null
              const keywords = Array.isArray(conv?.keywords) ? conv.keywords : []
              const hasKeyword = keywords.some(
                (kw: string) => String(kw).toLowerCase() === KNOWLEDGE_QA_KEYWORD.toLowerCase()
              )
              if (!hasKeyword) return null
              const title = typeof conv?.title === "string" ? conv.title : "Knowledge QA"
              const lastModified =
                conv?.last_modified ||
                conv?.lastModified ||
                conv?.last_modified_at ||
                conv?.lastModifiedAt ||
                conv?.created_at ||
                conv?.createdAt ||
                new Date().toISOString()
              const messageCount =
                typeof conv?.message_count === "number"
                  ? conv.message_count
                  : typeof conv?.messageCount === "number"
                    ? conv.messageCount
                    : 0
              return {
                id: String(id),
                query: title,
                timestamp: new Date(lastModified).toISOString(),
                sourcesCount: messageCount,
                hasAnswer: messageCount >= 2,
                conversationId: String(id),
                keywords,
              } as SearchHistoryItem
            })
            .filter(Boolean) as SearchHistoryItem[]

          if (serverHistory.length > 0) {
            const mergedMap = new Map<string, SearchHistoryItem>()
            for (const item of storedItems) {
              const itemKeywords = Array.isArray(item.keywords) ? item.keywords : []
              const hasKeyword = itemKeywords.some(
                (kw) => String(kw).toLowerCase() === KNOWLEDGE_QA_KEYWORD.toLowerCase()
              )
              if (!hasKeyword) continue
              const key = item.conversationId
                ? `conv:${item.conversationId}`
                : `query:${item.query}`
              mergedMap.set(key, item)
            }
            for (const item of serverHistory) {
              const key = item.conversationId
                ? `conv:${item.conversationId}`
                : `query:${item.query}`
              if (!mergedMap.has(key)) {
                mergedMap.set(key, item)
              }
            }
            const merged = Array.from(mergedMap.values()).sort(
              (a, b) =>
                new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime()
            )
            dispatch({ type: "SET_SEARCH_HISTORY", payload: merged.slice(0, 100) })
          }
        }
      } catch {
        // ignore server history fetch failures
      }
    } catch (error) {
      console.error("Failed to load search history:", error)
    } finally {
      if (isCurrent()) setHistoryHydrated(true)
    }
  }, [historyStorageKey, isCurrent, beginHistoryLoadRequest, dispatch, tldwClient])

  const restoreFromHistory = useCallback(
    async (item: SearchHistoryItem) => {
      if (!isCurrent()) return
      if (item.conversationId && !isLocalThreadId(item.conversationId)) {
        await selectThread(item.conversationId)
        return
      }
      const restoredQuery = item.query.trim()
      const restoredScopePayload = {
        preset: item.preset,
        settingsSnapshot: normalizeRestorableSettingsSnapshot(item.settingsSnapshot),
      }
      const restoredScope = resolveHydratedScopeState(
        state.preset,
        state.settings,
        restoredScopePayload
      )
      if (restoredQuery.length > 0) {
        dispatch({ type: "SET_QUERY", payload: restoredQuery })
      }
      if (item.conversationId) {
        if (isLocalThreadId(item.conversationId)) {
          dispatch({
            type: "HYDRATE_RESTORED_SCOPE",
            payload: restoredScopePayload,
          })
          if (restoredQuery.length > 0) {
            await runKnowledgeQuery(restoredQuery, false, restoredScope.nextSettings, restoredScope.nextPreset)
          }
          return
        }
      }

      dispatch({
        type: "HYDRATE_RESTORED_SCOPE",
        payload: restoredScopePayload,
      })
      if (restoredQuery.length > 0) {
        await runKnowledgeQuery(restoredQuery, false, restoredScope.nextSettings, restoredScope.nextPreset)
      }
    },
    [dispatch, isCurrent, runKnowledgeQuery, selectThread, state.preset, state.settings]
  )

  const toggleHistoryPin = useCallback((id: string) => {
    markHistoryMutation()
    dispatch({ type: "TOGGLE_HISTORY_PIN", payload: id })
  }, [dispatch, markHistoryMutation])

  const deleteHistoryViewRevision = activeThreadHydrationRequestIdRef.current
  const deleteHistoryItem = useCallback(
    async (id: string) => {
      const item = state.searchHistory.find((h) => h.id === id)
      const conversationId = item?.conversationId

      const queryRevision = queryIntentRevisionRef.current
      const completeDeletion = () => {
        if (!isCurrent()) return
        const deletedActiveThread =
          deleteHistoryViewRevision ===
            activeThreadHydrationRequestIdRef.current &&
          Boolean(state.currentThreadId) &&
          (conversationId === state.currentThreadId ||
            id === state.currentThreadId)
        if (deletedActiveThread) {
          clearResults()
          if (queryRevision === queryIntentRevisionRef.current) {
            dispatch({ type: "SET_QUERY", payload: "" })
          }
        }
        markHistoryMutation()
        dispatch({ type: "REMOVE_HISTORY_ITEM", payload: id })
      }
      const toastKey = `knowledge-qa-delete-${id}`
      const attemptServerDelete = async () => {
        try {
          await tldwClient.deleteChat(conversationId as string)
          if (!isCurrent() || !authority.snapshot) return false
          const removed = await removeLocalCopyOfServerChat(
            conversationId as string,
            serverChatMirrorOwnerKey(authority.snapshot),
            {
              scope: { type: "global" },
              signal: authority.snapshot.scopeSignal,
              validate_lease: isCurrent
            }
          )
          if (!isCurrent()) return false
          completeDeletion()
          message.open({
            key: toastKey,
            type: removed ? "success" : "warning",
            content: removed
              ? "Deleted from server history."
              : t(
                  "chatSidebar.deletedDeviceCopyRetained",
                  "Removed from server history. A cached copy remains on this device because it could not be removed."
                ),
            duration: 2.5
          })
          return true
        } catch (error) {
          if (!isCurrent()) return false
          console.warn("Failed to delete Knowledge QA conversation:", error)
          message.open({
            key: toastKey,
            type: "error",
            duration: 4,
            content: (
              <span className="inline-flex items-center gap-2">
                <span>Failed to delete server history.</span>
                <button
                  className="text-primary underline"
                  onClick={() => {
                    attemptServerDelete().catch(() => undefined)
                  }}>
                  Retry
                </button>
              </span>
            ),
            className: "max-w-sm"
          })
          return false
        }
      }

      if (conversationId && !isLocalThreadId(conversationId)) {
        const ok = await attemptServerDelete()
        if (!ok) {
          return
        }
      } else {
        completeDeletion()
        message.open({
          key: toastKey,
          type: "success",
          content: "Removed from local history.",
          duration: 2
        })
      }
    },
    [
      authority.snapshot,
      clearResults,
      deleteHistoryViewRevision,
      dispatch,
      isCurrent,
      markHistoryMutation,
      message,
      state.currentThreadId,
      state.searchHistory,
      t,
      tldwClient
    ]
  )

  const setSettingsPanelOpen = useCallback((open: boolean) => {
    dispatch({ type: "SET_SETTINGS_PANEL_OPEN", payload: open })
  }, [dispatch])

  const setHistorySidebarOpen = useCallback((open: boolean) => {
    dispatch({ type: "SET_HISTORY_SIDEBAR_OPEN", payload: open })
  }, [dispatch])

  const focusSource = useCallback((index: number | null) => {
    dispatch({ type: "SET_FOCUSED_SOURCE", payload: index })
  }, [dispatch])

  const setEvidenceRailOpen = useCallback((open: boolean) => {
    dispatch({ type: "SET_EVIDENCE_RAIL_OPEN", payload: open })
  }, [dispatch])

  const setEvidenceRailTab = useCallback((tab: "sources" | "details") => {
    dispatch({ type: "SET_EVIDENCE_RAIL_TAB", payload: tab })
  }, [dispatch])

  const setQueryStage = useCallback((stage: QueryStage) => {
    dispatch({ type: "SET_QUERY_STAGE", payload: stage })
  }, [dispatch])

  const setPinnedSourceFilters = useCallback((filters: PinnedSourceFilters) => {
    const normalized: PinnedSourceFilters = {
      mediaIds: mergeNumberFilters(filters.mediaIds),
      noteIds: mergeStringFilters(filters.noteIds),
    }
    dispatch({ type: "SET_PINNED_SOURCE_FILTERS", payload: normalized })
  }, [dispatch])

  const refreshSourceHealth = useCallback(async () => {
    const requestId = sourceHealthRequestIdRef.current + 1
    sourceHealthRequestIdRef.current = requestId
    dispatch({ type: "SET_SOURCE_HEALTH_LOADING" })
    try {
      const [payload, counts] = await Promise.all([
        tldwClient.ragSourceHealth(),
        Promise.allSettled([
          tldwClient.listMedia({
            page: 1,
            results_per_page: 1,
            include_keywords: false
          }),
          tldwClient.listNotes({ limit: 1, offset: 0 })
        ])
      ])
      const [media, notes] = counts
      if (sourceHealthRequestIdRef.current !== requestId) return
      dispatch({
        type: "SET_SOURCE_HEALTH",
        payload: {
          ...normalizeKnowledgeSourceHealth(payload, {
            media_db: media.status === "fulfilled" ? media.value : undefined,
            notes: notes.status === "fulfilled" ? notes.value : undefined
          }),
          personalContentError: counts.some(
            (count) => count.status === "rejected"
          )
            ? "Personal item counts could not be loaded. Check Media or Notes and refresh readiness."
            : null
        }
      })
    } catch {
      if (sourceHealthRequestIdRef.current !== requestId) return
      dispatch({
        type: "SET_SOURCE_HEALTH_ERROR",
        payload:
          "Source health could not be loaded. You can still search selected sources.",
      })
    }
  }, [dispatch, tldwClient])

  useEffect(() => {
    if (!authority.snapshot) return
    const complete = (event: Event) => {
      const detail = (event as CustomEvent<{ isCurrent?: () => boolean }>)
        .detail
      if (
        !isCurrent() ||
        (typeof detail?.isCurrent === "function" && !detail.isCurrent())
      )
        return
      void refreshSourceHealth()
    }
    window.addEventListener("tldw:quick-ingest-complete", complete)
    return () =>
      window.removeEventListener("tldw:quick-ingest-complete", complete)
  }, [authority.snapshot, isCurrent, refreshSourceHealth])

  // Initialize client and load safe pre-query source health once when ready.
  useEffect(() => {
    if (!authority.snapshot) return
    let cancelled = false

    tldwClient
      .initialize()
      .then(() => {
        if (!cancelled) {
          void refreshSourceHealth()
        }
      })
      .catch((error) => { if (isCurrent()) console.error(error) })

    return () => {
      cancelled = true
    }
  }, [authority.snapshot, isCurrent, refreshSourceHealth, tldwClient])

  const scrollToSource = useCallback((index: number) => {
    const element = document.getElementById(`source-card-${index}`)
    if (element) {
      element.scrollIntoView({ behavior: smoothScrollBehavior(), block: "center" })
      dispatch({ type: "SET_FOCUSED_SOURCE", payload: index })
    }
  }, [dispatch])

  const scrollToCitation = useCallback((citationIndex: number, occurrence = 1) => {
    if (!Number.isFinite(citationIndex) || citationIndex < 1) return
    const normalizedIndex = Math.floor(citationIndex)
    const normalizedOccurrence =
      Number.isFinite(occurrence) && occurrence >= 1 ? Math.floor(occurrence) : 1
    const selector = `[data-knowledge-citation-index="${normalizedIndex}"]`
    const occurrenceSelector = `${selector}[data-knowledge-citation-occurrence="${normalizedOccurrence}"]`
    const inlineCitationByOccurrence = document.querySelector(
      `#knowledge-answer-content ${occurrenceSelector}`
    ) as HTMLElement | null
    const inlineCitationElement = document.querySelector(
      `#knowledge-answer-content ${selector}`
    ) as HTMLElement | null
    const targetElement =
      inlineCitationByOccurrence ??
      inlineCitationElement ??
      (document.querySelector(selector) as HTMLElement | null)

    if (targetElement) {
      targetElement.scrollIntoView({ behavior: smoothScrollBehavior(), block: "center" })
      if (typeof targetElement.focus === "function") {
        targetElement.focus()
      }
    }
  }, [])

  // Save history to local storage when it changes
  useEffect(() => {
    if (!historyHydrated || !historyStorageKey || !isCurrent()) {
      return
    }
    if (state.searchHistory.length === 0) {
      try {
        localStorage.removeItem(historyStorageKey)
      } catch (error) {
        console.error("Failed to clear Knowledge QA history:", error)
      }
      return
    }

    try {
      const { storedHistory, wasTrimmed } = persistKnowledgeQaHistory(
        state.searchHistory,
        (serializedHistory) => {
          if (isCurrent()) localStorage.setItem(historyStorageKey, serializedHistory)
        }
      )

      if (wasTrimmed && storedHistory.length !== state.searchHistory.length) {
        markHistoryMutation()
        dispatch({ type: "SET_SEARCH_HISTORY", payload: storedHistory })
        if (!historyQuotaWarningShownRef.current) {
          historyQuotaWarningShownRef.current = true
          message.open({
            type: "warning",
            content: "History storage is full. Oldest searches were trimmed locally.",
            duration: 4,
          })
        }
      }
    } catch (error) {
      console.error("Failed to persist Knowledge QA history:", error)
    }
  }, [
    historyHydrated,
    historyStorageKey,
    isCurrent,
    dispatch,
    markHistoryMutation,
    message,
    state.searchHistory,
  ])

  // Load history on mount
  useEffect(() => {
    loadSearchHistory()
  }, [loadSearchHistory])

  // Auto-clear focused source highlight to prevent stale focus rings.
  useEffect(() => {
    if (typeof window === "undefined") return

    if (focusedSourceTimeoutRef.current != null) {
      window.clearTimeout(focusedSourceTimeoutRef.current)
      focusedSourceTimeoutRef.current = null
    }

    if (state.focusedSourceIndex == null) {
      return
    }

    focusedSourceTimeoutRef.current = window.setTimeout(() => {
      dispatch({ type: "SET_FOCUSED_SOURCE", payload: null })
      focusedSourceTimeoutRef.current = null
    }, 5000)

    return () => {
      if (focusedSourceTimeoutRef.current != null) {
        window.clearTimeout(focusedSourceTimeoutRef.current)
        focusedSourceTimeoutRef.current = null
      }
    }
  }, [dispatch, state.focusedSourceIndex])

  // Memoized context value
  const contextValue = useMemo<KnowledgeQAContextValue>(
    () => ({
      ...state,
      client: tldwClient,
      isAuthorityCurrent: isCurrent,
      storageScopeKey,
      notesAuthorityScope,
      notesAuthorityId,
      historyHydrated,
      setQuery,
      search,
      cancelSearch,
      clearResults,
      rerunWithTokenLimit,
      retrySync,
      setExtensionFailureState,
      createNewThread,
      startNewTopic,
      selectThread,
      selectSharedThread,
      askFollowUp,
      branchFromTurn,
      setPreset,
      updateSetting,
      resetSettings,
      toggleExpertMode,
      loadSearchHistory,
      restoreFromHistory,
      deleteHistoryItem,
      toggleHistoryPin,
      setSettingsPanelOpen,
      setHistorySidebarOpen,
      focusSource,
      setEvidenceRailOpen,
      setEvidenceRailTab,
      setQueryStage,
      setPinnedSourceFilters,
      refreshSourceHealth,
      persistRagContext,
      scrollToSource,
      scrollToCitation,
    }),
    [
      state,
      tldwClient,
      isCurrent,
      historyHydrated,
      storageScopeKey,
      notesAuthorityScope,
      notesAuthorityId,
      setQuery,
      search,
      cancelSearch,
      clearResults,
      rerunWithTokenLimit,
      retrySync,
      setExtensionFailureState,
      createNewThread,
      startNewTopic,
      selectThread,
      selectSharedThread,
      askFollowUp,
      branchFromTurn,
      setPreset,
      updateSetting,
      resetSettings,
      toggleExpertMode,
      loadSearchHistory,
      restoreFromHistory,
      deleteHistoryItem,
      toggleHistoryPin,
      setSettingsPanelOpen,
      setHistorySidebarOpen,
      focusSource,
      setEvidenceRailOpen,
      setEvidenceRailTab,
      setQueryStage,
      setPinnedSourceFilters,
      refreshSourceHealth,
      persistRagContext,
      scrollToSource,
      scrollToCitation,
    ],
  );

  return (
    <KnowledgeQAContext.Provider value={contextValue}>
      {children}
    </KnowledgeQAContext.Provider>
  )
}

// Hook to use the context
export function useKnowledgeQA(): KnowledgeQAContextValue {
  const context = useContext(KnowledgeQAContext)
  if (!context) {
    throw new Error("useKnowledgeQA must be used within a KnowledgeQAProvider")
  }
  return context
}
