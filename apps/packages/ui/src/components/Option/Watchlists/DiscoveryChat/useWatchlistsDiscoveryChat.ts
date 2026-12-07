import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useChatModelReadinessState } from "@/hooks/chat/useChatModelReadinessState"
import { useSelectedModel } from "@/hooks/chat/useSelectedModel"
import { getModelId, getModelProvider, resolveModelSelectorSelection } from "@/hooks/playground/modelSelectorUtils"
import { useChatModelCatalog } from "@/hooks/useChatModelCatalog"
import { useChatSettings } from "@/hooks/useChatSettings"
import {
  useInvalidateWatchlists,
  useWatchlistsAccountGeneration
} from "@/hooks/useWatchlistsQuery"
import {
  executeMcpTool,
  fetchMcpTools,
  unwrapMcpToolResult
} from "@/services/tldw/mcp"
import type { ChatMessage } from "@/services/tldw/TldwApiClient"
import { tldwChat } from "@/services/tldw/TldwChat"
import type { WatchlistDiscoveryHandoffPayload } from "@/services/tldw/watchlist-chat-handoff"
import {
  bulkCreateSources,
  createWatchlistSource,
  testWatchlistSourceDraft
} from "@/services/watchlists"
import { getWatchlistsAccountGeneration } from "@/services/watchlists-account-boundary"
import { useStoreChatModelSettings } from "@/store/model"
import type { SourceType, WatchlistSourceCreate } from "@/types/watchlists"
import { normalizeChatModelId } from "@/utils/chat-model-availability"
import type { ChatModelReadinessState } from "@/utils/chat-model-readiness"
import { extractTokenFromChunk } from "@/utils/extract-token-from-chunk"
import {
  normalizeApiProviderKey,
  parseProviderQualifiedModelSelection,
  resolveApiProviderForModel
} from "@/utils/resolve-api-provider"
import {
  buildDiscoverySystemPrompt,
  isMutatingWatchlistsTool,
  isReadOnlyDiscoveryTool,
  resolveDiscoveryToolset
} from "./discovery-prompt"
import { ToolCallDeltaAccumulator } from "./tool-call-accumulator"
import type {
  DiscoveryChatMessage,
  DiscoveryTargetWatchlist,
  DiscoveryToolActivity,
  DiscoveryToolCapabilities,
  DiscoveryToolset,
  VerifiedFeedCandidate
} from "./types"
import {
  extractVerifiedFeedsFromDraftPreview,
  extractVerifiedFeedsFromToolResult,
  mergeVerifiedFeedCandidates,
  normalizeFeedUrlForComparison,
  sanitizeHttpUrl
} from "./verified-feed-extractor"

export const MAX_DISCOVERY_ROUNDS = 6
export const MAX_READ_TOOL_CONCURRENCY = 3
export const MAX_PERSISTED_MESSAGES = 40
export const MAX_PERSISTED_BYTES = 200 * 1024

const DEFAULT_MAX_TOOL_CALLS_PER_TURN = 250
const STORAGE_KEY_PREFIX = "watchlists:discovery-chat:v1"

const EMPTY_TOOLSET: DiscoveryToolset = resolveDiscoveryToolset([])
const utf8Encoder = typeof TextEncoder !== "undefined" ? new TextEncoder() : null

export interface UseWatchlistsDiscoveryChatOptions {
  open: boolean
  targetWatchlist: DiscoveryTargetWatchlist | null
  existingSources: Array<{ url: string }>
  accountKey?: string
}

export interface UseWatchlistsDiscoveryChatResult {
  messages: DiscoveryChatMessage[]
  isStreaming: boolean
  error: string | null
  toolsLoading: boolean
  toolsLoaded: boolean
  capabilities: DiscoveryToolCapabilities
  modelReadiness: ChatModelReadinessState | null
  activeModel: string | null
  modelSupportsTools: boolean
  sendMessage: (text: string) => Promise<void>
  stopStreaming: () => void
  clearChat: () => void
  addVerifiedFeed: (
    candidate: VerifiedFeedCandidate,
    customName?: string
  ) => Promise<boolean>
  addAllVerifiedFeeds: (
    candidates: VerifiedFeedCandidate[],
    nameOverrides?: Record<string, string>
  ) => Promise<{ created: number; existing: number; failed: number }>
  testUrlInline: (
    url: string,
    messageId: string,
    sourceType?: SourceType
  ) => Promise<void>
  buildOpenInChatPayload: () => WatchlistDiscoveryHandoffPayload | null
}

type ToolsetCacheState = {
  generation: number | null
  loading: boolean
  loaded: boolean
  toolset: DiscoveryToolset
}

type PersistedSessionState = {
  storageKey: string
  messages: DiscoveryChatMessage[]
}

type PendingDefaultWatchlistMigration = {
  fromStorageKey: string
  accountGeneration: number
  messages: DiscoveryChatMessage[]
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const measureUtf8Bytes = (value: string): number =>
  utf8Encoder ? utf8Encoder.encode(value).length : value.length

const createMessageId = (): string => {
  if (
    typeof globalThis.crypto !== "undefined" &&
    typeof globalThis.crypto.randomUUID === "function"
  ) {
    return globalThis.crypto.randomUUID()
  }
  return `disc-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`
}

const buildStorageKey = (
  effectiveAccountKey: string,
  targetWatchlist: DiscoveryTargetWatchlist | null
): string =>
  `${STORAGE_KEY_PREFIX}:${effectiveAccountKey}:${targetWatchlist ? targetWatchlist.id : "all"}`

const buildTrackedUrlSet = (urls: Iterable<string>): Set<string> => {
  const set = new Set<string>()
  for (const rawUrl of urls) {
    if (typeof rawUrl !== "string") continue
    const trimmed = rawUrl.trim()
    if (!trimmed) continue
    set.add(normalizeFeedUrlForComparison(trimmed))
  }
  return set
}

const sanitizeCandidateForStorage = (
  candidate: VerifiedFeedCandidate
): VerifiedFeedCandidate => {
  const { adding: _adding, ...rest } = candidate
  return rest
}

const sanitizeToolActivitiesForStorage = (
  activities?: DiscoveryToolActivity[]
): DiscoveryToolActivity[] | undefined => {
  if (!Array.isArray(activities) || activities.length === 0) return undefined
  const completed = activities.filter(
    (activity) =>
      activity &&
      (activity.status === "success" || activity.status === "error")
  )
  return completed.length > 0 ? completed : undefined
}

const compactMessageForStorage = (
  message: DiscoveryChatMessage
): DiscoveryChatMessage => {
  const toolActivities = sanitizeToolActivitiesForStorage(message.toolActivities)
  const verifiedFeeds = Array.isArray(message.verifiedFeeds)
    ? message.verifiedFeeds.map(sanitizeCandidateForStorage)
    : undefined
  const discoveredFeeds = Array.isArray(message.discoveredFeeds)
    ? message.discoveredFeeds.filter(
        (url): url is string => typeof url === "string" && Boolean(sanitizeHttpUrl(url))
      )
    : undefined

  return {
    id: message.id,
    role: message.role,
    content: message.content,
    createdAt: message.createdAt,
    ...(toolActivities && toolActivities.length > 0 ? { toolActivities } : {}),
    ...(verifiedFeeds && verifiedFeeds.length > 0 ? { verifiedFeeds } : {}),
    ...(discoveredFeeds && discoveredFeeds.length > 0 ? { discoveredFeeds } : {}),
    ...(message.error ? { error: message.error } : {})
  }
}

const boundMessagesForStorage = (
  messages: DiscoveryChatMessage[]
): DiscoveryChatMessage[] => {
  const compact = messages
    .filter((msg) => msg && (msg.role === "user" || msg.role === "assistant"))
    .slice(-MAX_PERSISTED_MESSAGES)
    .map(compactMessageForStorage)

  while (
    compact.length > 1 &&
    measureUtf8Bytes(JSON.stringify(compact)) > MAX_PERSISTED_BYTES
  ) {
    compact.shift()
  }

  if (
    compact.length === 1 &&
    measureUtf8Bytes(JSON.stringify(compact)) > MAX_PERSISTED_BYTES
  ) {
    const single = { ...compact[0] }
    delete single.discoveredFeeds
    delete single.toolActivities
    compact[0] = single

    if (measureUtf8Bytes(JSON.stringify(compact)) > MAX_PERSISTED_BYTES) {
      delete single.verifiedFeeds
      compact[0] = single
    }

    while (
      compact[0].content.length > 0 &&
      measureUtf8Bytes(JSON.stringify(compact)) > MAX_PERSISTED_BYTES
    ) {
      const nextLen = Math.floor(compact[0].content.length * 0.75)
      compact[0] = { ...compact[0], content: compact[0].content.slice(0, nextLen) }
    }

    if (measureUtf8Bytes(JSON.stringify(compact)) > MAX_PERSISTED_BYTES) {
      return []
    }
  }

  return compact
}

const syncMessagesTrackedFlags = (
  messages: DiscoveryChatMessage[],
  trackedSet: Set<string>
): DiscoveryChatMessage[] => {
  let anyChanged = false
  const next = messages.map((msg) => {
    if (!Array.isArray(msg.verifiedFeeds) || msg.verifiedFeeds.length === 0) {
      return msg
    }
    let msgChanged = false
    const nextFeeds = msg.verifiedFeeds.map((candidate) => {
      const nextTracked = trackedSet.has(
        normalizeFeedUrlForComparison(candidate.resolvedUrl)
      )
      if (candidate.alreadyTracked === nextTracked) {
        return candidate
      }
      msgChanged = true
      return {
        ...candidate,
        alreadyTracked: nextTracked
      }
    })
    if (!msgChanged) return msg
    anyChanged = true
    return {
      ...msg,
      verifiedFeeds: nextFeeds
    }
  })

  return anyChanged ? next : messages
}

const patchCandidatesInMessages = (
  messages: DiscoveryChatMessage[],
  normalizedUrls: Set<string>,
  patch: Partial<
    Pick<VerifiedFeedCandidate, "adding" | "added" | "alreadyTracked">
  >
): DiscoveryChatMessage[] => {
  if (normalizedUrls.size === 0) return messages
  let anyChanged = false
  const next = messages.map((msg) => {
    if (!Array.isArray(msg.verifiedFeeds) || msg.verifiedFeeds.length === 0) {
      return msg
    }
    let msgChanged = false
    const nextFeeds = msg.verifiedFeeds.map((candidate) => {
      const normUrl = normalizeFeedUrlForComparison(candidate.resolvedUrl)
      if (!normalizedUrls.has(normUrl)) return candidate
      msgChanged = true
      return {
        ...candidate,
        ...patch
      }
    })
    if (!msgChanged) return msg
    anyChanged = true
    return {
      ...msg,
      verifiedFeeds: nextFeeds
    }
  })
  return anyChanged ? next : messages
}

const loadPersistedMessages = (
  storageKey: string,
  trackedSet: Set<string>
): DiscoveryChatMessage[] => {
  try {
    if (typeof window === "undefined" || !window.sessionStorage) {
      return []
    }
    const raw = window.sessionStorage.getItem(storageKey)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []

    const validMessages: DiscoveryChatMessage[] = []
    for (const entry of parsed) {
      if (!isRecord(entry)) continue
      if (entry.role !== "user" && entry.role !== "assistant") continue
      if (typeof entry.id !== "string" || typeof entry.content !== "string") continue
      const createdAt =
        typeof entry.createdAt === "number" && Number.isFinite(entry.createdAt)
          ? entry.createdAt
          : Date.now()
      validMessages.push(
        compactMessageForStorage({
          id: entry.id,
          role: entry.role,
          content: entry.content,
          createdAt,
          toolActivities: Array.isArray(entry.toolActivities)
            ? (entry.toolActivities as DiscoveryToolActivity[])
            : undefined,
          verifiedFeeds: Array.isArray(entry.verifiedFeeds)
            ? (entry.verifiedFeeds as VerifiedFeedCandidate[])
            : undefined,
          discoveredFeeds: Array.isArray(entry.discoveredFeeds)
            ? (entry.discoveredFeeds as string[])
            : undefined,
          error: typeof entry.error === "string" ? entry.error : null
        })
      )
    }

    return syncMessagesTrackedFlags(
      boundMessagesForStorage(validMessages),
      trackedSet
    )
  } catch {
    return []
  }
}

const persistMessagesToStorage = (
  storageKey: string,
  messages: DiscoveryChatMessage[]
): void => {
  try {
    if (typeof window === "undefined" || !window.sessionStorage) return
    if (messages.length === 0) return
    const bounded = boundMessagesForStorage(messages)
    if (bounded.length === 0) return
    window.sessionStorage.setItem(storageKey, JSON.stringify(bounded))
  } catch {
    // Private browsing or quota errors must fail silently.
  }
}

const removePersistedMessages = (storageKey: string): void => {
  try {
    if (typeof window === "undefined" || !window.sessionStorage) return
    window.sessionStorage.removeItem(storageKey)
  } catch {
    // Ignore storage removal failures.
  }
}

const findCatalogModelForSelection = (
  catalogModels: Array<Record<string, unknown>> | undefined,
  activeModel: string | null,
  storeApiProvider: string | undefined
): Record<string, unknown> | null => {
  if (
    !activeModel ||
    !Array.isArray(catalogModels) ||
    catalogModels.length === 0
  ) {
    return null
  }

  const selectorMatch = resolveModelSelectorSelection(
    catalogModels,
    activeModel,
    storeApiProvider
  )
  if (selectorMatch.model) {
    return selectorMatch.model
  }

  const parsed = parseProviderQualifiedModelSelection(activeModel)
  const targetModelId = normalizeChatModelId(parsed.modelId).toLowerCase()
  if (!targetModelId) return null

  const targetProvider = normalizeApiProviderKey(
    parsed.provider ?? storeApiProvider
  )

  const candidates = catalogModels.filter((candidate) => {
    const candidateId = getModelId(candidate).toLowerCase()
    const rawId = normalizeChatModelId(
      typeof candidate.id === "string" ? candidate.id : ""
    ).toLowerCase()
    const rawModel = normalizeChatModelId(
      typeof candidate.model === "string" ? candidate.model : ""
    ).toLowerCase()
    return (
      candidateId === targetModelId ||
      rawId === targetModelId ||
      rawModel === targetModelId
    )
  })
  if (candidates.length === 0) return null

  if (targetProvider) {
    return (
      candidates.find(
        (candidate) =>
          normalizeApiProviderKey(getModelProvider(candidate)) === targetProvider
      ) ?? null
    )
  }

  return candidates[0] ?? null
}

const computeModelSupportsTools = (
  matchedModel: Record<string, unknown> | null
): boolean => {
  if (!matchedModel) return true
  const details = isRecord(matchedModel.details) ? matchedModel.details : null
  const metadata = isRecord(matchedModel.metadata) ? matchedModel.metadata : null
  const rawCaps =
    details?.capabilities ?? matchedModel.capabilities ?? metadata?.capabilities

  if (!Array.isArray(rawCaps) || rawCaps.length === 0) {
    return true
  }

  return rawCaps.some(
    (cap) => typeof cap === "string" && cap.trim().toLowerCase() === "tools"
  )
}

const normalizeToolBudget = (rawBudget: unknown): number => {
  if (typeof rawBudget === "number" && Number.isFinite(rawBudget)) {
    return Math.max(1, Math.trunc(rawBudget))
  }
  if (typeof rawBudget === "string" && rawBudget.trim().length > 0) {
    const parsed = Number(rawBudget.trim())
    if (Number.isFinite(parsed)) {
      return Math.max(1, Math.trunc(parsed))
    }
  }
  return DEFAULT_MAX_TOOL_CALLS_PER_TURN
}

const isAbortError = (error: unknown): boolean => {
  if (error instanceof Error) {
    if (error.name === "AbortError") return true
    if (error.message.toLowerCase().includes("abort")) return true
  }
  return false
}

const runWithConcurrencyLimit = async <T,>(
  tasks: Array<() => Promise<T>>,
  maxConcurrent: number
): Promise<T[]> => {
  if (tasks.length === 0) return []
  const limit = Math.max(1, Math.trunc(maxConcurrent))
  const results = new Array<T>(tasks.length)
  let nextIndex = 0

  const worker = async () => {
    while (true) {
      const currentIndex = nextIndex
      if (currentIndex >= tasks.length) return
      nextIndex += 1
      results[currentIndex] = await tasks[currentIndex]()
    }
  }

  await Promise.all(
    Array.from({ length: Math.min(limit, tasks.length) }, () => worker())
  )
  return results
}

const mergeDiscoveredUrls = (
  existingDiscovered: string[],
  incomingDiscovered: string[],
  verifiedCandidates: VerifiedFeedCandidate[],
  promotedUrls: Iterable<string> = []
): string[] => {
  const excludedKeys = new Set<string>()
  for (const candidate of verifiedCandidates) {
    excludedKeys.add(normalizeFeedUrlForComparison(candidate.resolvedUrl))
  }
  for (const promoted of promotedUrls) {
    if (typeof promoted === "string" && promoted.trim()) {
      excludedKeys.add(normalizeFeedUrlForComparison(promoted))
    }
  }

  const seen = new Set<string>()
  const merged: string[] = []
  for (const list of [existingDiscovered, incomingDiscovered]) {
    for (const rawUrl of list) {
      const sanitized = sanitizeHttpUrl(rawUrl)
      if (!sanitized) continue
      const key = normalizeFeedUrlForComparison(sanitized)
      if (excludedKeys.has(key) || seen.has(key)) continue
      seen.add(key)
      merged.push(sanitized)
    }
  }
  return merged
}

const tryParseJsonValue = (raw: unknown): unknown => {
  if (typeof raw !== "string") return raw
  const trimmed = raw.trim()
  if (!trimmed) return raw
  try {
    return JSON.parse(trimmed)
  } catch {
    return raw
  }
}

const isMcpEnvelopeRecord = (value: Record<string, unknown>): boolean =>
  Array.isArray(value.content) ||
  ("result" in value && value.result !== undefined && value.result !== null)

const normalizeServerToolPayload = (candidatePayload: unknown): unknown => {
  const parsedInitial = tryParseJsonValue(candidatePayload)
  if (!isRecord(parsedInitial)) {
    return parsedInitial
  }
  const shouldUnwrap =
    typeof candidatePayload !== "string" || isMcpEnvelopeRecord(parsedInitial)
  if (!shouldUnwrap) {
    return parsedInitial
  }
  return tryParseJsonValue(unwrapMcpToolResult(parsedInitial))
}

const formatVerifiedFeedSummary = (count: number): string =>
  count === 1 ? "Verified 1 feed" : `Verified ${count} feeds`

const extractToolErrorText = (payload: unknown): string | null => {
  if (!isRecord(payload)) return null
  if (payload.ok === false || payload.isError === true) {
    if (typeof payload.error === "string" && payload.error.trim()) {
      return payload.error.trim()
    }
    if (typeof payload.message === "string" && payload.message.trim()) {
      return payload.message.trim()
    }
    return "Tool execution failed"
  }
  if (typeof payload.error === "string" && payload.error.trim()) {
    return payload.error.trim()
  }
  const diagnostics = isRecord(payload.diagnostics) ? payload.diagnostics : null
  if (typeof diagnostics?.fetch_error === "string" && diagnostics.fetch_error.trim()) {
    return diagnostics.fetch_error.trim()
  }
  return null
}

export const useWatchlistsDiscoveryChat = ({
  open,
  targetWatchlist,
  existingSources,
  accountKey
}: UseWatchlistsDiscoveryChatOptions): UseWatchlistsDiscoveryChatResult => {
  const accountGeneration = useWatchlistsAccountGeneration()
  const invalidateWatchlists = useInvalidateWatchlists()
  const { selectedModel } = useSelectedModel()
  const activeModel = typeof selectedModel === "string" && selectedModel.trim()
    ? selectedModel
    : null
  const storeApiProvider = useStoreChatModelSettings((s) => s.apiProvider)
  const { maxToolCallsPerTurn } = useChatSettings()
  const { data: catalogModels } = useChatModelCatalog(open)

  const effectiveAccountKey = useMemo(() => {
    if (typeof accountKey === "string" && accountKey.trim().length > 0) {
      return accountKey.trim()
    }
    return `gen-${accountGeneration}`
  }, [accountGeneration, accountKey])

  const storageKey = useMemo(
    () => buildStorageKey(effectiveAccountKey, targetWatchlist),
    [effectiveAccountKey, targetWatchlist]
  )

  const existingUrls = useMemo(
    () =>
      (Array.isArray(existingSources) ? existingSources : [])
        .map((source) => (typeof source?.url === "string" ? source.url.trim() : ""))
        .filter(Boolean),
    [existingSources]
  )

  const trackedUrlSet = useMemo(
    () => buildTrackedUrlSet(existingUrls),
    [existingUrls]
  )

  const matchedCatalogModel = useMemo(
    () =>
      findCatalogModelForSelection(
        catalogModels as Array<Record<string, unknown>> | undefined,
        activeModel,
        storeApiProvider
      ),
    [activeModel, catalogModels, storeApiProvider]
  )

  const modelSupportsTools = useMemo(
    () => computeModelSupportsTools(matchedCatalogModel),
    [matchedCatalogModel]
  )

  const parsedActiveSelection = useMemo(
    () => parseProviderQualifiedModelSelection(activeModel),
    [activeModel]
  )

  const modelReadiness = useChatModelReadinessState({
    model: matchedCatalogModel,
    provider: matchedCatalogModel
      ? getModelProvider(matchedCatalogModel)
      : (parsedActiveSelection.provider ?? storeApiProvider),
    modelId: matchedCatalogModel
      ? getModelId(matchedCatalogModel)
      : activeModel
        ? normalizeChatModelId(parsedActiveSelection.modelId)
        : null
  })

  const [sessionState, setSessionState] = useState<PersistedSessionState>(() => ({
    storageKey,
    messages: loadPersistedMessages(storageKey, trackedUrlSet)
  }))
  const [isStreaming, setIsStreaming] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [toolsetState, setToolsetState] = useState<ToolsetCacheState>({
    generation: null,
    loading: false,
    loaded: false,
    toolset: EMPTY_TOOLSET
  })

  const abortControllerRef = useRef<AbortController | null>(null)
  const isStreamingRef = useRef(false)
  const latestAccountGenerationRef = useRef(accountGeneration)
  const latestStorageKeyRef = useRef(storageKey)
  const existingUrlsRef = useRef(existingUrls)
  const trackedUrlSetRef = useRef(trackedUrlSet)
  const toolsetCacheByGenRef = useRef(new Map<number, DiscoveryToolset>())
  const inFlightToolsGenRef = useRef<number | null>(null)
  const pendingDefaultWatchlistMigrationRef =
    useRef<PendingDefaultWatchlistMigration | null>(null)
  const latestSessionStateRef = useRef(sessionState)

  latestAccountGenerationRef.current = accountGeneration
  latestStorageKeyRef.current = storageKey
  existingUrlsRef.current = existingUrls
  trackedUrlSetRef.current = trackedUrlSet
  isStreamingRef.current = isStreaming
  latestSessionStateRef.current = sessionState

  const abortActiveTurn = useCallback(() => {
    const controller = abortControllerRef.current
    abortControllerRef.current = null
    if (controller) {
      controller.abort()
    }
    isStreamingRef.current = false
    setIsStreaming(false)
  }, [])

  // Cleanly abort any active stream when scope (account or target watchlist) changes.
  useEffect(() => {
    if (sessionState.storageKey === storageKey) return
    abortActiveTurn()
    setError(null)

    const pending = pendingDefaultWatchlistMigrationRef.current
    pendingDefaultWatchlistMigrationRef.current = null

    const existingMessages = loadPersistedMessages(
      storageKey,
      trackedUrlSetRef.current
    )
    const canMigratePending =
      pending !== null &&
      pending.accountGeneration === accountGeneration &&
      pending.fromStorageKey === sessionState.storageKey &&
      pending.fromStorageKey.endsWith(":all") &&
      !storageKey.endsWith(":all") &&
      storageKey.startsWith(pending.fromStorageKey.slice(0, -3)) &&
      existingMessages.length === 0

    if (canMigratePending) {
      const migratedMessages = syncMessagesTrackedFlags(
        boundMessagesForStorage(pending.messages),
        trackedUrlSetRef.current
      )
      persistMessagesToStorage(storageKey, migratedMessages)
      removePersistedMessages(pending.fromStorageKey)
      setSessionState({
        storageKey,
        messages: migratedMessages
      })
      return
    }

    setSessionState({
      storageKey,
      messages: existingMessages
    })
  }, [abortActiveTurn, accountGeneration, sessionState.storageKey, storageKey])

  // Keep alreadyTracked flags synced whenever existingSources updates.
  useEffect(() => {
    setSessionState((prev) => {
      if (prev.storageKey !== storageKey) return prev
      const synced = syncMessagesTrackedFlags(prev.messages, trackedUrlSet)
      return synced === prev.messages ? prev : { ...prev, messages: synced }
    })
  }, [storageKey, trackedUrlSet])

  // Persist bounded compact history for the active scope only.
  useEffect(() => {
    if (sessionState.storageKey !== storageKey) return
    persistMessagesToStorage(storageKey, sessionState.messages)
    const pending = pendingDefaultWatchlistMigrationRef.current
    if (
      pending &&
      pending.fromStorageKey === storageKey &&
      pending.accountGeneration === accountGeneration
    ) {
      const hasAdding = sessionState.messages.some((msg) =>
        msg.verifiedFeeds?.some((candidate) => candidate.adding === true)
      )
      if (!hasAdding) {
        pendingDefaultWatchlistMigrationRef.current = {
          ...pending,
          messages: sessionState.messages
        }
      }
    }
  }, [accountGeneration, sessionState, storageKey])

  // Cleanup active stream on unmount.
  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort()
      abortControllerRef.current = null
    }
  }, [])

  // Dynamic MCP tool discovery cached per accountGeneration.
  useEffect(() => {
    const cached = toolsetCacheByGenRef.current.get(accountGeneration)
    if (cached) {
      setToolsetState((prev) =>
        prev.generation === accountGeneration &&
        prev.loaded &&
        !prev.loading &&
        prev.toolset === cached
          ? prev
          : {
              generation: accountGeneration,
              loading: false,
              loaded: true,
              toolset: cached
            }
      )
      return
    }

    if (!open) {
      setToolsetState((prev) =>
        prev.generation === accountGeneration && !prev.loading && !prev.loaded
          ? prev
          : {
              generation: accountGeneration,
              loading: false,
              loaded: false,
              toolset: EMPTY_TOOLSET
            }
      )
      return
    }

    if (inFlightToolsGenRef.current === accountGeneration) {
      return
    }

    let cancelled = false
    const fetchHookGeneration = accountGeneration
    const fetchBoundaryGeneration = getWatchlistsAccountGeneration()
    inFlightToolsGenRef.current = fetchHookGeneration

    setToolsetState({
      generation: fetchHookGeneration,
      loading: true,
      loaded: false,
      toolset: EMPTY_TOOLSET
    })

    void fetchMcpTools({
      module: ["watchlists", "web_search"],
      throwOnError: true
    })
      .then((rawTools) => {
        const resolved = resolveDiscoveryToolset(rawTools)
        const isStillCurrent =
          !cancelled &&
          latestAccountGenerationRef.current === fetchHookGeneration &&
          getWatchlistsAccountGeneration() === fetchBoundaryGeneration
        if (!isStillCurrent) return

        inFlightToolsGenRef.current = null
        if (Array.isArray(rawTools) && rawTools.length > 0) {
          toolsetCacheByGenRef.current.set(fetchHookGeneration, resolved)
        }
        setToolsetState({
          generation: fetchHookGeneration,
          loading: false,
          loaded: true,
          toolset: resolved
        })
      })
      .catch(() => {
        if (inFlightToolsGenRef.current === fetchHookGeneration) {
          inFlightToolsGenRef.current = null
        }
        if (
          cancelled ||
          latestAccountGenerationRef.current !== fetchHookGeneration ||
          getWatchlistsAccountGeneration() !== fetchBoundaryGeneration
        ) {
          return
        }
        setToolsetState({
          generation: fetchHookGeneration,
          loading: false,
          loaded: false,
          toolset: EMPTY_TOOLSET
        })
      })

    return () => {
      cancelled = true
      if (inFlightToolsGenRef.current === fetchHookGeneration) {
        inFlightToolsGenRef.current = null
      }
    }
  }, [accountGeneration, open])

  const effectiveToolsetState =
    toolsetState.generation === accountGeneration
      ? toolsetState
      : {
          generation: accountGeneration,
          loading: false,
          loaded: false,
          toolset: EMPTY_TOOLSET
        }

  const updateMessagesForScope = useCallback(
    (
      targetScopeKey: string,
      updater: (prev: DiscoveryChatMessage[]) => DiscoveryChatMessage[]
    ) => {
      setSessionState((prev) => {
        if (prev.storageKey !== targetScopeKey) return prev
        const nextMessages = updater(prev.messages)
        if (nextMessages === prev.messages) return prev
        return {
          ...prev,
          messages: nextMessages
        }
      })
    },
    []
  )

  const updateAssistantMessage = useCallback(
    (
      targetScopeKey: string,
      assistantMessageId: string,
      updater: (msg: DiscoveryChatMessage) => DiscoveryChatMessage
    ) => {
      updateMessagesForScope(targetScopeKey, (prev) => {
        let changed = false
        const next = prev.map((msg) => {
          if (msg.id !== assistantMessageId) return msg
          changed = true
          return updater(msg)
        })
        return changed ? next : prev
      })
    },
    [updateMessagesForScope]
  )

  const markCandidatesState = useCallback(
    (
      targetScopeKey: string,
      normalizedUrls: Set<string>,
      patch: Partial<Pick<VerifiedFeedCandidate, "adding" | "added" | "alreadyTracked">>
    ) => {
      if (normalizedUrls.size === 0) return
      updateMessagesForScope(targetScopeKey, (prev) =>
        patchCandidatesInMessages(prev, normalizedUrls, patch)
      )
    },
    [updateMessagesForScope]
  )

  const stageDefaultWatchlistMigration = useCallback(
    (
      opStorageKey: string,
      opAccountGeneration: number,
      addedUrls: Set<string>,
      clearedAddingUrls: Set<string> = addedUrls
    ) => {
      const existingPending = pendingDefaultWatchlistMigrationRef.current
      const baseMessages =
        existingPending &&
        existingPending.fromStorageKey === opStorageKey &&
        existingPending.accountGeneration === opAccountGeneration
          ? existingPending.messages
          : latestSessionStateRef.current.storageKey === opStorageKey
            ? latestSessionStateRef.current.messages
            : loadPersistedMessages(opStorageKey, trackedUrlSetRef.current)
      const withoutAdding = patchCandidatesInMessages(
        baseMessages,
        clearedAddingUrls,
        { adding: false }
      )
      const migratedMessages = patchCandidatesInMessages(
        withoutAdding,
        addedUrls,
        {
          adding: false,
          added: true,
          alreadyTracked: true
        }
      )
      if (migratedMessages.length === 0) return
      pendingDefaultWatchlistMigrationRef.current = {
        fromStorageKey: opStorageKey,
        accountGeneration: opAccountGeneration,
        messages: migratedMessages
      }
    },
    []
  )

  const stopStreaming = useCallback(() => {
    abortActiveTurn()
  }, [abortActiveTurn])

  const clearChat = useCallback(() => {
    abortActiveTurn()
    setError(null)
    if (
      pendingDefaultWatchlistMigrationRef.current?.fromStorageKey === storageKey
    ) {
      pendingDefaultWatchlistMigrationRef.current = null
    }
    removePersistedMessages(storageKey)
    setSessionState({
      storageKey,
      messages: []
    })
  }, [abortActiveTurn, storageKey])

  const sendMessage = useCallback(
    async (text: string) => {
      const trimmedText = typeof text === "string" ? text.trim() : ""
      if (!trimmedText || isStreamingRef.current || !activeModel) {
        return
      }

      const parsedModel = parseProviderQualifiedModelSelection(activeModel)
      const requestModelId = normalizeChatModelId(parsedModel.modelId)
      if (!requestModelId) {
        return
      }

      const turnAccountGeneration = accountGeneration
      const turnBoundaryGeneration = getWatchlistsAccountGeneration()
      const turnStorageKey = storageKey
      const turnTargetWatchlist = targetWatchlist
      const turnExistingUrls = existingUrlsRef.current
      const activeToolset = effectiveToolsetState.toolset
      const maxToolCallsBudget = normalizeToolBudget(maxToolCallsPerTurn)

      const controller = new AbortController()
      abortControllerRef.current = controller
      isStreamingRef.current = true
      setIsStreaming(true)
      setError(null)

      const isTurnActive = () =>
        !controller.signal.aborted &&
        abortControllerRef.current === controller &&
        latestAccountGenerationRef.current === turnAccountGeneration &&
        getWatchlistsAccountGeneration() === turnBoundaryGeneration &&
        latestStorageKeyRef.current === turnStorageKey

      const priorHistory: ChatMessage[] = (
        sessionState.storageKey === turnStorageKey ? sessionState.messages : []
      )
        .filter(
          (msg) =>
            (msg.role === "user" || msg.role === "assistant") &&
            msg.content.trim().length > 0
        )
        .map((msg) => ({
          role: msg.role,
          content: msg.content
        }))

      const systemPrompt = buildDiscoverySystemPrompt({
        targetWatchlist: turnTargetWatchlist,
        existingFeedUrls: turnExistingUrls,
        capabilities: activeToolset.capabilities,
        rawNameToChatName: activeToolset.rawNameToChatName
      })

      const inMemoryMessages: ChatMessage[] = [
        { role: "system", content: systemPrompt },
        ...priorHistory,
        { role: "user", content: trimmedText }
      ]

      const userMessage: DiscoveryChatMessage = {
        id: createMessageId(),
        role: "user",
        content: trimmedText,
        createdAt: Date.now()
      }
      const assistantMessageId = createMessageId()
      const assistantMessage: DiscoveryChatMessage = {
        id: assistantMessageId,
        role: "assistant",
        content: "",
        createdAt: Date.now()
      }

      updateMessagesForScope(turnStorageKey, (prev) => [
        ...prev,
        userMessage,
        assistantMessage
      ])

      let assistantText = ""
      let totalToolCallsExecuted = 0
      let lastRoundEndedWithToolCallsOnly = false
      const accumulatedActivities: DiscoveryToolActivity[] = []

      const syncActivities = () => {
        if (!isTurnActive()) return
        const snapshot = accumulatedActivities.map((activity) => ({ ...activity }))
        updateAssistantMessage(turnStorageKey, assistantMessageId, (msg) => ({
          ...msg,
          toolActivities: snapshot
        }))
      }

      const mergeExtractedFeeds = (
        verified: VerifiedFeedCandidate[],
        discovered: string[]
      ) => {
        if (!isTurnActive()) return
        if (verified.length === 0 && discovered.length === 0) return
        updateAssistantMessage(turnStorageKey, assistantMessageId, (msg) => {
          const nextVerified = mergeVerifiedFeedCandidates(
            msg.verifiedFeeds ?? [],
            verified,
            existingUrlsRef.current
          )
          const nextDiscovered = mergeDiscoveredUrls(
            msg.discoveredFeeds ?? [],
            discovered,
            nextVerified
          )
          return {
            ...msg,
            ...(nextVerified.length > 0 ? { verifiedFeeds: nextVerified } : {}),
            ...(nextDiscovered.length > 0
              ? { discoveredFeeds: nextDiscovered }
              : { discoveredFeeds: undefined })
          }
        })
      }

      try {
        const catalogProvider = matchedCatalogModel
          ? getModelProvider(matchedCatalogModel)
          : ""
        const apiProvider = await resolveApiProviderForModel({
          modelId: activeModel,
          explicitProvider: parsedModel.provider ?? storeApiProvider,
          providerHint:
            catalogProvider && catalogProvider !== "other"
              ? catalogProvider
              : parsedModel.provider
        })
        if (!isTurnActive()) return

        for (let round = 0; round < MAX_DISCOVERY_ROUNDS; round += 1) {
          if (!isTurnActive()) break

          const tools =
            modelSupportsTools && activeToolset.requestTools.length > 0
              ? activeToolset.requestTools
              : undefined

          const accumulator = new ToolCallDeltaAccumulator()
          const serverToolResults = new Map<string, Record<string, unknown>>()
          const onChunkTokens: string[] = []
          let roundText = ""
          let needsRoundTextSeparator =
            assistantText.length > 0 && !assistantText.endsWith("\n")

          const appendToken = (token: string) => {
            if (!isTurnActive() || !token) return
            if (needsRoundTextSeparator) {
              needsRoundTextSeparator = false
              if (!token.startsWith("\n")) {
                assistantText += "\n\n"
              }
            }
            roundText += token
            assistantText += token
            const nextContent = assistantText
            updateAssistantMessage(turnStorageKey, assistantMessageId, (msg) => ({
              ...msg,
              content: nextContent
            }))
          }

          const stream = tldwChat.streamMessage(
            inMemoryMessages,
            {
              model: requestModelId,
              apiProvider,
              saveToDb: false,
              tools,
              toolChoice: tools ? "auto" : undefined,
              maxToolCalls: maxToolCallsBudget,
              signal: controller.signal
            },
            (chunk) => {
              if (!isTurnActive()) return
              accumulator.feedChunk(chunk)
              if (
                isRecord(chunk) &&
                Array.isArray(chunk.tool_results)
              ) {
                for (const item of chunk.tool_results) {
                  if (!isRecord(item)) continue
                  const toolCallId =
                    typeof item.tool_call_id === "string"
                      ? item.tool_call_id.trim()
                      : ""
                  if (toolCallId) {
                    serverToolResults.set(toolCallId, item)
                  }
                }
              }
              const token = extractTokenFromChunk(chunk)
              if (token) {
                onChunkTokens.push(token)
                appendToken(token)
              }
            }
          )

          for await (const yieldedToken of stream) {
            if (!isTurnActive()) break
            if (typeof yieldedToken === "string" && yieldedToken.length > 0) {
              if (onChunkTokens.length > 0 && onChunkTokens[0] === yieldedToken) {
                onChunkTokens.shift()
              } else if (onChunkTokens.length === 0) {
                appendToken(yieldedToken)
              }
            }
          }

          if (!isTurnActive()) break

          const calls = accumulator.finalize()
          if (calls.length === 0) {
            lastRoundEndedWithToolCallsOnly = false
            break
          }

          lastRoundEndedWithToolCallsOnly = true

          const toolPayloadsByIndex = new Array<unknown>(calls.length)
          const readOnlyCalls: Array<{
            index: number
            call: (typeof calls)[number]
            rawName: string
            activity: DiscoveryToolActivity
          }> = []
          const mutatingCalls: Array<{
            index: number
            call: (typeof calls)[number]
            rawName: string
            activity: DiscoveryToolActivity
          }> = []
          let roundDidMutateWatchlists = false

          for (let index = 0; index < calls.length; index += 1) {
            const call = calls[index]
            const rawName = activeToolset.chatNameToRawName.get(call.chatName)
            const activity: DiscoveryToolActivity = {
              id: `${round}-${call.id}-${index}`,
              chatName: call.chatName,
              rawName: rawName ?? call.chatName,
              label: rawName ?? call.chatName,
              status: "running"
            }
            accumulatedActivities.push(activity)

            if (!rawName) {
              const errorText = `Tool "${call.chatName}" is not allowed in discovery chat.`
              activity.status = "error"
              activity.error = errorText
              toolPayloadsByIndex[index] = { ok: false, error: errorText }
              continue
            }

            if (call.parseError) {
              const errorText = `Invalid tool arguments: ${call.parseError}`
              activity.status = "error"
              activity.error = errorText
              toolPayloadsByIndex[index] = { ok: false, error: errorText }
              continue
            }

            if (totalToolCallsExecuted >= maxToolCallsBudget) {
              const limitMessage = "Tool call limit reached for this turn."
              activity.status = "error"
              activity.error = limitMessage
              toolPayloadsByIndex[index] = { ok: false, error: limitMessage }
              continue
            }

            totalToolCallsExecuted += 1

            const srv = serverToolResults.get(call.id)
            const canReuseServer =
              srv != null && (srv.ok === true || rawName === call.chatName)

            if (canReuseServer && srv) {
              if (srv.ok === true) {
                const candidatePayload =
                  srv.result !== undefined && srv.result !== null
                    ? srv.result
                    : typeof srv.content === "string"
                      ? srv.content
                      : Array.isArray(srv.content)
                        ? { content: srv.content }
                        : srv
                const parsedPayload = normalizeServerToolPayload(candidatePayload)
                toolPayloadsByIndex[index] = parsedPayload

                const serverErrorText = extractToolErrorText(parsedPayload)
                if (serverErrorText) {
                  activity.status = "error"
                  activity.error = serverErrorText
                } else {
                  activity.status = "success"
                }

                if (rawName === "watchlists.sources.test") {
                  const extracted = extractVerifiedFeedsFromToolResult(
                    parsedPayload,
                    existingUrlsRef.current
                  )
                  mergeExtractedFeeds(extracted.verified, extracted.discoveredFeeds)
                  if (!serverErrorText && extracted.verified.length > 0) {
                    activity.summary = formatVerifiedFeedSummary(
                      extracted.verified.length
                    )
                  }
                }
                if (isMutatingWatchlistsTool(rawName) && !serverErrorText) {
                  roundDidMutateWatchlists = true
                }
              } else {
                let errorText =
                  typeof srv.error === "string" && srv.error.trim().length > 0
                    ? srv.error.trim()
                    : ""
                if (!errorText) {
                  const candidatePayload =
                    srv.result !== undefined && srv.result !== null
                      ? srv.result
                      : typeof srv.content === "string"
                        ? srv.content
                        : Array.isArray(srv.content)
                          ? { content: srv.content }
                          : null
                  if (candidatePayload !== null) {
                    const parsedPayload =
                      normalizeServerToolPayload(candidatePayload)
                    errorText = extractToolErrorText(parsedPayload) ?? ""
                  }
                }
                if (!errorText) {
                  errorText = "Tool execution failed"
                }
                activity.status = "error"
                activity.error = errorText
                toolPayloadsByIndex[index] = { ok: false, error: errorText }
              }
              continue
            }

            const item = { index, call, rawName, activity }
            if (isReadOnlyDiscoveryTool(rawName)) {
              readOnlyCalls.push(item)
            } else {
              mutatingCalls.push(item)
            }
          }

          syncActivities()

          const executeClientCall = async (entry: {
            index: number
            call: (typeof calls)[number]
            rawName: string
            activity: DiscoveryToolActivity
          }) => {
            if (!isTurnActive()) return
            try {
              const rawResponse = await executeMcpTool({
                tool_name: entry.rawName,
                arguments: entry.call.parsedArguments ?? {}
              })
              if (!isTurnActive()) return

              const unwrapped = unwrapMcpToolResult(rawResponse)
              const normalizedPayload = tryParseJsonValue(unwrapped)
              toolPayloadsByIndex[entry.index] = normalizedPayload

              const toolErrorText = extractToolErrorText(normalizedPayload)
              if (entry.rawName === "watchlists.sources.test") {
                const extracted = extractVerifiedFeedsFromToolResult(
                  rawResponse,
                  existingUrlsRef.current
                )
                mergeExtractedFeeds(extracted.verified, extracted.discoveredFeeds)
                if (!toolErrorText && extracted.verified.length > 0) {
                  entry.activity.summary = formatVerifiedFeedSummary(
                    extracted.verified.length
                  )
                }
              }

              if (toolErrorText) {
                entry.activity.status = "error"
                entry.activity.error = toolErrorText
              } else {
                entry.activity.status = "success"
                if (isMutatingWatchlistsTool(entry.rawName)) {
                  roundDidMutateWatchlists = true
                }
              }
            } catch (toolError) {
              if (!isTurnActive()) return
              const errMsg =
                toolError instanceof Error && toolError.message
                  ? toolError.message
                  : "Tool execution failed"
              entry.activity.status = "error"
              entry.activity.error = errMsg
              toolPayloadsByIndex[entry.index] = { ok: false, error: errMsg }
            } finally {
              syncActivities()
            }
          }

          if (readOnlyCalls.length > 0 && isTurnActive()) {
            await runWithConcurrencyLimit(
              readOnlyCalls.map((entry) => () => executeClientCall(entry)),
              MAX_READ_TOOL_CONCURRENCY
            )
          }

          for (const entry of mutatingCalls) {
            if (!isTurnActive()) break
            await executeClientCall(entry)
          }

          if (!isTurnActive()) break

          if (roundDidMutateWatchlists) {
            void invalidateWatchlists()
          }

          inMemoryMessages.push({
            role: "assistant",
            content: roundText.length > 0 ? roundText : null,
            tool_calls: calls.map((call) => call.assistantToolCall)
          })

          for (let index = 0; index < calls.length; index += 1) {
            const call = calls[index]
            const payload = toolPayloadsByIndex[index]
            inMemoryMessages.push({
              role: "tool",
              tool_call_id: call.id,
              name: call.chatName,
              content: JSON.stringify(payload ?? {})
            })
          }
        }

        if (
          isTurnActive() &&
          lastRoundEndedWithToolCallsOnly &&
          assistantText.trim().length === 0
        ) {
          const fallbackNote =
            "Reached the maximum tool-calling steps for this turn. Review any verified feeds above or ask a follow-up question."
          assistantText = fallbackNote
          updateAssistantMessage(turnStorageKey, assistantMessageId, (msg) => ({
            ...msg,
            content: fallbackNote
          }))
        }
      } catch (err) {
        if (isAbortError(err) || !isTurnActive()) {
          return
        }
        const errMsg =
          err instanceof Error && err.message
            ? err.message
            : "Failed to complete discovery request."
        setError(errMsg)
        updateAssistantMessage(turnStorageKey, assistantMessageId, (msg) => ({
          ...msg,
          error: errMsg
        }))
      } finally {
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null
          isStreamingRef.current = false
          setIsStreaming(false)
        }
      }
    },
    [
      accountGeneration,
      activeModel,
      effectiveToolsetState.toolset,
      invalidateWatchlists,
      matchedCatalogModel,
      maxToolCallsPerTurn,
      modelSupportsTools,
      sessionState.messages,
      sessionState.storageKey,
      storageKey,
      storeApiProvider,
      targetWatchlist,
      updateAssistantMessage,
      updateMessagesForScope
    ]
  )

  const addVerifiedFeed = useCallback(
    async (
      candidate: VerifiedFeedCandidate,
      customName?: string
    ): Promise<boolean> => {
      const opAccountGeneration = accountGeneration
      const opBoundaryGeneration = getWatchlistsAccountGeneration()
      const opStorageKey = storageKey
      const normUrl = normalizeFeedUrlForComparison(candidate.resolvedUrl)
      const targetUrlSet = new Set([normUrl])

      setError(null)
      markCandidatesState(opStorageKey, targetUrlSet, { adding: true })

      try {
        const payload: WatchlistSourceCreate = {
          name: customName?.trim() || candidate.suggestedName,
          url: candidate.resolvedUrl,
          source_type: candidate.sourceType,
          active: true,
          ...(targetWatchlist ? { watchlist_id: targetWatchlist.id } : {})
        }

        await createWatchlistSource(payload)

        if (
          latestAccountGenerationRef.current === opAccountGeneration &&
          getWatchlistsAccountGeneration() === opBoundaryGeneration
        ) {
          markCandidatesState(opStorageKey, targetUrlSet, {
            adding: false,
            added: true,
            alreadyTracked: true
          })
          if (!targetWatchlist && latestStorageKeyRef.current === opStorageKey) {
            stageDefaultWatchlistMigration(
              opStorageKey,
              opAccountGeneration,
              targetUrlSet
            )
          }
          await invalidateWatchlists()
        }
        return true
      } catch (err) {
        markCandidatesState(opStorageKey, targetUrlSet, { adding: false })
        if (
          latestAccountGenerationRef.current === opAccountGeneration &&
          getWatchlistsAccountGeneration() === opBoundaryGeneration
        ) {
          setError(
            err instanceof Error && err.message
              ? err.message
              : "Failed to add feed to watchlist."
          )
        }
        return false
      }
    },
    [
      accountGeneration,
      invalidateWatchlists,
      markCandidatesState,
      stageDefaultWatchlistMigration,
      storageKey,
      targetWatchlist
    ]
  )

  const addAllVerifiedFeeds = useCallback(
    async (
      candidates: VerifiedFeedCandidate[],
      nameOverrides?: Record<string, string>
    ): Promise<{ created: number; existing: number; failed: number }> => {
      const opAccountGeneration = accountGeneration
      const opBoundaryGeneration = getWatchlistsAccountGeneration()
      const opStorageKey = storageKey

      let existingCount = 0
      const seenKeys = new Set<string>()
      const toCreate: VerifiedFeedCandidate[] = []

      for (const candidate of candidates) {
        if (candidate.alreadyTracked || candidate.added) {
          existingCount += 1
          continue
        }
        const normKey = normalizeFeedUrlForComparison(candidate.resolvedUrl)
        if (seenKeys.has(normKey)) {
          existingCount += 1
          continue
        }
        seenKeys.add(normKey)
        toCreate.push(candidate)
      }

      if (toCreate.length === 0) {
        return { created: 0, existing: existingCount, failed: 0 }
      }

      const targetUrlSet = new Set(
        toCreate.map((c) => normalizeFeedUrlForComparison(c.resolvedUrl))
      )
      setError(null)
      markCandidatesState(opStorageKey, targetUrlSet, { adding: true })

      const payloads: WatchlistSourceCreate[] = toCreate.map((candidate) => {
        const normKey = normalizeFeedUrlForComparison(candidate.resolvedUrl)
        const overrideName =
          nameOverrides?.[candidate.resolvedUrl]?.trim() ||
          nameOverrides?.[normKey]?.trim()
        return {
          name: overrideName || candidate.suggestedName,
          url: candidate.resolvedUrl,
          source_type: candidate.sourceType,
          active: true,
          ...(targetWatchlist ? { watchlist_id: targetWatchlist.id } : {})
        }
      })

      try {
        const response = await bulkCreateSources(payloads)

        let created = 0
        let serverExisting = 0
        let failed = 0
        const succeededUrls = new Set<string>()

        if (Array.isArray(response?.items) && response.items.length > 0) {
          for (const item of response.items) {
            const normUrl = normalizeFeedUrlForComparison(item.url)
            const status = String(item.status || "").toLowerCase()
            const errorText = String(item.error || "").toLowerCase()
            if (status === "created") {
              created += 1
              if (normUrl) succeededUrls.add(normUrl)
            } else if (
              status === "existing" ||
              status === "skipped" ||
              (status === "error" &&
                (errorText.includes("duplicate") || errorText.includes("exist")))
            ) {
              serverExisting += 1
              if (normUrl) succeededUrls.add(normUrl)
            } else {
              failed += 1
            }
          }
        } else {
          created = typeof response?.created === "number" ? response.created : 0
          failed =
            typeof response?.errors === "number"
              ? response.errors
              : Math.max(0, toCreate.length - created)
          if (created > 0 && failed === 0) {
            for (const url of targetUrlSet) succeededUrls.add(url)
          }
        }

        if (
          latestAccountGenerationRef.current === opAccountGeneration &&
          getWatchlistsAccountGeneration() === opBoundaryGeneration
        ) {
          markCandidatesState(opStorageKey, targetUrlSet, { adding: false })
          if (succeededUrls.size > 0) {
            markCandidatesState(opStorageKey, succeededUrls, {
              added: true,
              alreadyTracked: true
            })
            if (
              !targetWatchlist &&
              latestStorageKeyRef.current === opStorageKey
            ) {
              stageDefaultWatchlistMigration(
                opStorageKey,
                opAccountGeneration,
                succeededUrls,
                targetUrlSet
              )
            }
            await invalidateWatchlists()
          }
        }

        return {
          created,
          existing: existingCount + serverExisting,
          failed
        }
      } catch (err) {
        markCandidatesState(opStorageKey, targetUrlSet, { adding: false })
        if (
          latestAccountGenerationRef.current === opAccountGeneration &&
          getWatchlistsAccountGeneration() === opBoundaryGeneration
        ) {
          setError(
            err instanceof Error && err.message
              ? err.message
              : "Failed to add verified feeds."
          )
        }
        return {
          created: 0,
          existing: existingCount,
          failed: toCreate.length
        }
      }
    },
    [
      accountGeneration,
      invalidateWatchlists,
      markCandidatesState,
      stageDefaultWatchlistMigration,
      storageKey,
      targetWatchlist
    ]
  )

  const testUrlInline = useCallback(
    async (
      url: string,
      messageId: string,
      sourceType: SourceType = "rss"
    ): Promise<void> => {
      const sanitizedUrl = sanitizeHttpUrl(url)
      if (!sanitizedUrl) return

      const opAccountGeneration = accountGeneration
      const opBoundaryGeneration = getWatchlistsAccountGeneration()
      const opStorageKey = storageKey

      setError(null)

      try {
        const preview = await testWatchlistSourceDraft(
          { url: sanitizedUrl, source_type: sourceType },
          { limit: 10 }
        )
        if (
          latestAccountGenerationRef.current !== opAccountGeneration ||
          getWatchlistsAccountGeneration() !== opBoundaryGeneration ||
          latestStorageKeyRef.current !== opStorageKey
        ) {
          return
        }

        const fetchError =
          typeof preview?.diagnostics?.fetch_error === "string"
            ? preview.diagnostics.fetch_error.trim()
            : ""

        const extracted = extractVerifiedFeedsFromDraftPreview(
          sanitizedUrl,
          sourceType,
          preview,
          existingUrlsRef.current
        )

        if (
          extracted.verified.length === 0 &&
          extracted.discoveredFeeds.length === 0
        ) {
          setError(
            fetchError || "No readable feed items were found at that URL."
          )
          return
        }

        updateAssistantMessage(opStorageKey, messageId, (msg) => {
          const nextVerified = mergeVerifiedFeedCandidates(
            msg.verifiedFeeds ?? [],
            extracted.verified,
            existingUrlsRef.current
          )
          const promotedUrls =
            extracted.verified.length > 0 ? [sanitizedUrl] : []
          const nextDiscovered = mergeDiscoveredUrls(
            msg.discoveredFeeds ?? [],
            extracted.discoveredFeeds,
            nextVerified,
            promotedUrls
          )

          return {
            ...msg,
            ...(nextVerified.length > 0 ? { verifiedFeeds: nextVerified } : {}),
            discoveredFeeds: nextDiscovered.length > 0 ? nextDiscovered : undefined
          }
        })
      } catch (err) {
        if (
          latestAccountGenerationRef.current === opAccountGeneration &&
          getWatchlistsAccountGeneration() === opBoundaryGeneration
        ) {
          setError(
            err instanceof Error && err.message
              ? err.message
              : "Failed to test feed URL."
          )
        }
      }
    },
    [accountGeneration, storageKey, updateAssistantMessage]
  )

  const buildOpenInChatPayload =
    useCallback((): WatchlistDiscoveryHandoffPayload | null => {
      const currentMessages =
        sessionState.storageKey === storageKey ? sessionState.messages : []
      if (currentMessages.length === 0) return null

      const recentTurns = currentMessages
        .filter((msg) => msg.content.trim().length > 0)
        .slice(-8)
        .map((msg) => {
          const label = msg.role === "user" ? "User" : "Assistant"
          const clipped =
            msg.content.trim().length > 600
              ? `${msg.content.trim().slice(0, 600)}...`
              : msg.content.trim()
          return `${label}: ${clipped}`
        })

      const verifiedUrls: string[] = []
      const seenUrlKeys = new Set<string>()
      for (const msg of currentMessages) {
        for (const candidate of msg.verifiedFeeds ?? []) {
          const sanitized = sanitizeHttpUrl(candidate.resolvedUrl)
          if (!sanitized) continue
          const key = normalizeFeedUrlForComparison(sanitized)
          if (seenUrlKeys.has(key)) continue
          seenUrlKeys.add(key)
          verifiedUrls.push(sanitized)
        }
      }

      const scopeSummary = targetWatchlist
        ? `Continue Watchlists feed discovery for "${targetWatchlist.name}"${
            targetWatchlist.objective ? ` (${targetWatchlist.objective})` : ""
          }.`
        : "Continue Watchlists feed discovery across Watchlists."

      const customPrompt =
        recentTurns.length > 0
          ? `${scopeSummary}\n\nRecent discovery notes:\n${recentTurns.join("\n")}`
          : scopeSummary

      const sessionTitle = targetWatchlist
        ? `Feed discovery: ${targetWatchlist.name}`
        : "Watchlists feed discovery"

      return {
        kind: "discovery",
        customPrompt,
        sessionTitle,
        ...(targetWatchlist?.name ? { watchlistName: targetWatchlist.name } : {}),
        ...(verifiedUrls.length > 0 ? { verifiedUrls } : {})
      }
    }, [sessionState.messages, sessionState.storageKey, storageKey, targetWatchlist])

  const messages =
    sessionState.storageKey === storageKey ? sessionState.messages : []

  return {
    messages,
    isStreaming,
    error,
    toolsLoading: effectiveToolsetState.loading,
    toolsLoaded: effectiveToolsetState.loaded,
    capabilities: effectiveToolsetState.toolset.capabilities,
    modelReadiness,
    activeModel,
    modelSupportsTools,
    sendMessage,
    stopStreaming,
    clearChat,
    addVerifiedFeed,
    addAllVerifiedFeeds,
    testUrlInline,
    buildOpenInChatPayload
  }
}
