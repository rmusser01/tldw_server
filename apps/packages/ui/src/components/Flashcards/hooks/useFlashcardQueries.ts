import type { ServicePromptSnapshot } from "@/services/service-prompts"
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query"
import {
  listDecks,
  listFlashcards,
  listFlashcardTagSuggestions,
  listRecentFlashcardReviewSessions,
  endFlashcardReviewSession,
  createFlashcard,
  createFlashcardsBulk,
  updateFlashcardsBulk,
  createDeck,
  updateDeck,
  deleteDeck,
  listDeckShares,
  upsertDeckShare,
  deleteDeckShare,
  createFlashcardTemplate,
  deleteFlashcardTemplate,
  getFlashcardTemplate,
  updateFlashcard,
  deleteFlashcard,
  restoreFlashcard,
  updateFlashcardState,
  resetFlashcardScheduling,
  reviewFlashcard,
  undoLastFlashcardReview,
  getNextReviewCard,
  getFlashcardAssistant,
  listFlashcardTemplates,
  updateFlashcardTemplate,
  respondFlashcardAssistant,
  generateFlashcards,
  getFlashcard,
  importFlashcards,
  previewStructuredQaImport,
  importFlashcardsJson,
  importFlashcardsApkg,
  getFlashcardsAnalyticsSummary,
  exportFlashcards,
  exportFlashcardsFile,
  getFlashcardsImportLimits,
  type Deck,
  type DeckShareRole,
  type FlashcardsRequestOptions,
  type DeckCreateInput,
  type DeckUpdate,
  type Flashcard,
  type FlashcardReviewContext,
  type FlashcardStateAction,
  type FlashcardTemplateCreate,
  type FlashcardTemplateUpdate,
  type StudyAssistantContextResponse,
  type StudyAssistantRespondRequest,
  type FlashcardBulkUpdateItem,
  type FlashcardBulkUpdateResponse,
  type FlashcardCreate,
  type FlashcardPlanItem,
  type FlashcardUpdate
} from "@/services/flashcards"
import { useServerOnline } from "@/hooks/useServerOnline"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import { isTutorialResidueCard } from "../utils/review-card-hygiene"

export type DueStatus = "new" | "learning" | "due" | "suspended" | "all"

export interface DueCounts {
  due: number
  new: number
  learning: number
  total: number
}

export interface UseFlashcardQueriesOptions {
  enabled?: boolean
  refetchOnWindowFocus?: boolean
  includeWorkspaceItems?: boolean
  workspaceId?: string | null
}

export interface UseFlashcardDeckRecentCardsQueryOptions extends UseFlashcardQueriesOptions {
  limit?: number
}
export interface UseGlobalFlashcardTagSuggestionsQueryOptions {
  enabled?: boolean
  limit?: number
}

export interface UseRecentFlashcardReviewSessionsQueryOptions extends UseFlashcardQueriesOptions {
  limit?: number
  scopeKey?: string | null
  status?: string | null
}

export interface UseCramQueueQueryOptions extends UseFlashcardQueriesOptions {
  limit?: number
}

const invalidateFlashcardsQueries = (qc: ReturnType<typeof useQueryClient>) =>
  qc.invalidateQueries({
    predicate: (query) =>
      Array.isArray(query.queryKey) &&
      typeof query.queryKey[0] === "string" &&
      query.queryKey[0].startsWith("flashcards:")
  })

const reportFlashcardMutationError = (message: string, error: unknown) => {
  if (error instanceof Error && "status" in error &&
    typeof error.status === "number" && Number.isInteger(error.status) &&
    error.status >= 400 && error.status <= 599) {
    // HTTP failures are recoverable by the Flashcards UI. Next's Pages Router turns
    // console.error(message, Error) into a blocking runtime overlay.
    console.warn(message, error)
    return
  }
  console.error(message, error)
}

const getListTotal = (res: { total?: number | null; count?: number }) => (res.total ?? res.count ?? 0)
const STUDY_ASSISTANT_ACTIONS = ["explain", "mnemonic", "follow_up", "fact_check", "freeform"] as const

const buildWorkspaceVisibilityParams = (options?: UseFlashcardQueriesOptions) => ({
  workspace_id: options?.workspaceId ?? undefined,
  include_workspace_items: options?.includeWorkspaceItems ?? false
})

const deckMatchesVisibility = (deck: Deck, options?: UseFlashcardQueriesOptions): boolean => {
  const rawOptions = options as UseFlashcardQueriesOptions & {
    workspace_id?: string | null
    include_workspace_items?: boolean | null
  } | undefined
  const workspaceId = (rawOptions?.workspaceId ?? rawOptions?.workspace_id)?.trim() || null
  const includeWorkspaceItems =
    rawOptions?.includeWorkspaceItems ?? rawOptions?.include_workspace_items ?? false
  const deckWorkspaceId = deck.workspace_id?.trim() || null
  const isWorkspaceOwned = deckWorkspaceId != null

  if (workspaceId != null) {
    if (includeWorkspaceItems) {
      return !isWorkspaceOwned || deckWorkspaceId === workspaceId
    }
    return deckWorkspaceId === workspaceId
  }

  if (includeWorkspaceItems) {
    return true
  }

  return !isWorkspaceOwned
}

async function fetchDueCounts(
  deckId?: number | null,
  options?: UseFlashcardQueriesOptions
): Promise<DueCounts> {
  const visibilityParams = buildWorkspaceVisibilityParams(options)
  const [due, newCards, learning] = await Promise.all([
    listFlashcards({
      deck_id: deckId ?? undefined,
      due_status: "due",
      limit: 1,
      offset: 0,
      ...visibilityParams
    }),
    listFlashcards({
      deck_id: deckId ?? undefined,
      due_status: "new",
      limit: 1,
      offset: 0,
      ...visibilityParams
    }),
    listFlashcards({
      deck_id: deckId ?? undefined,
      due_status: "learning",
      limit: 1,
      offset: 0,
      ...visibilityParams
    })
  ])

  const dueTotal = getListTotal(due)
  const newTotal = getListTotal(newCards)
  const learningTotal = getListTotal(learning)
  return {
    due: dueTotal,
    new: newTotal,
    learning: learningTotal,
    total: dueTotal + newTotal + learningTotal
  }
}

/**
 * Hook for fetching flashcard decks
 */
export function useDecksQuery(options?: UseFlashcardQueriesOptions & { scope?: ServicePromptSnapshot | null }) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)

  const scoped = options?.scope !== undefined
  const scope = options?.scope
  const current = !scoped || Boolean(scope && !scope.scopeSignal.aborted)
  const query = useQuery<Deck[]>({
    queryKey: scoped ? ["flashcards:decks:scoped", scope?.scopeKey ?? null, visibilityParams] : ["flashcards:decks", visibilityParams],
    queryFn: async ({ signal }) => {
      if (!scoped) return listDecks(visibilityParams)
      if (!scope) throw new DOMException("The deck account is unresolved.", "AbortError")
      const combinedSignal = AbortSignal.any([signal, scope.scopeSignal])
      combinedSignal.throwIfAborted()
      const decks = await listDecks(visibilityParams, { requestScope: scope.requestScope, signal: combinedSignal })
      combinedSignal.throwIfAborted()
      return decks
    },
    enabled: current && (options?.enabled ?? flashcardsEnabled)
  })
  const data: Deck[] | undefined = current ? query.data : undefined
  return { ...query, data, isSuccess: current && query.isSuccess }
}

// GET /flashcards/decks returns up to 100 entries by default, without a total.
const DECK_PAGE_SIZE = 100

export function useReviewDeckCatalog(options: UseFlashcardQueriesOptions, deckId: number | null | undefined) {
  const catalog = useDecksQuery(options)
  const missingFromFirstPage = deckId != null && catalog.isFetchedAfterMount &&
    catalog.isSuccess && catalog.fetchStatus === "idle" && !catalog.isPlaceholderData &&
    catalog.data !== undefined && !catalog.data.some(deck => deck.id === deckId)
  const checkLaterPages = missingFromFirstPage && (catalog.data?.length ?? 0) >= DECK_PAGE_SIZE
  const visibility = buildWorkspaceVisibilityParams(options)
  const laterPages = useQuery({
    queryKey: ["flashcards:review-deck", visibility,
      checkLaterPages ? deckId : null, checkLaterPages ? catalog.dataUpdatedAt : null],
    enabled: checkLaterPages,
    queryFn: async ({ signal }) => {
      for (let offset = DECK_PAGE_SIZE; ; offset += DECK_PAGE_SIZE) {
        const page = await listDecks({ ...visibility, offset, limit: DECK_PAGE_SIZE, signal })
        signal.throwIfAborted()
        if (page.some(deck => deck.id === deckId)) return true
        if (page.length < DECK_PAGE_SIZE) return false
      }
    }
  })
  return {
    data: catalog.data,
    refetch: catalog.refetch,
    selectedDeckMissing: missingFromFirstPage && (
      !checkLaterPages || (laterPages.isSuccess && laterPages.fetchStatus === "idle" && laterPages.data === false)
    )
  }
}

/**
 * Hook for fetching next due card for review
 */
export function useReviewQuery(
  deckId: number | null | undefined,
  options?: UseFlashcardQueriesOptions & {
    scope?: ServicePromptSnapshot | null
  }
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)
  const scoped = options?.scope !== undefined
  const scope = options?.scope
  const current = !scoped || Boolean(scope && !scope.scopeSignal.aborted)
  const query = useQuery({
    queryKey: scoped
      ? [
          "flashcards:review:next:scoped",
          scope?.scopeKey ?? null,
          deckId,
          visibilityParams
        ]
      : ["flashcards:review:next", deckId, visibilityParams],
    queryFn: async ({ signal }): Promise<Flashcard | null> => {
      if (!scoped)
        return (
          (await getNextReviewCard(deckId ?? undefined, visibilityParams))
            .card ?? null
        )
      if (!scope)
        throw new DOMException(
          "The review account is unresolved.",
          "AbortError"
        )
      const combinedSignal = AbortSignal.any([signal, scope.scopeSignal])
      combinedSignal.throwIfAborted()
      const response = await getNextReviewCard(
        deckId ?? undefined,
        visibilityParams,
        { requestScope: scope.requestScope, signal: combinedSignal }
      )
      combinedSignal.throwIfAborted()
      return response.card ?? null
    },
    enabled: current && (options?.enabled ?? flashcardsEnabled),
    refetchOnWindowFocus: options?.refetchOnWindowFocus
  })
  return {
    ...query,
    data: current ? query.data : undefined,
    isSuccess: current && query.isSuccess
  }
}

export function useFlashcardAssistantQuery(
  cardUuid: string | null | undefined,
  options?: UseFlashcardQueriesOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()

  return useQuery({
    queryKey: ["flashcards:assistant", cardUuid ?? null],
    queryFn: ({ signal }) => getFlashcardAssistant(cardUuid!, { signal }),
    enabled: (options?.enabled ?? flashcardsEnabled) && !!cardUuid
  })
}

/**
 * Hook for fetching recent cards for a deck reference view.
 */
export function useFlashcardDeckRecentCardsQuery(
  deckId: number | null | undefined,
  options?: UseFlashcardDeckRecentCardsQueryOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)
  const limit = options?.limit ?? 6

  return useQuery({
    queryKey: ["flashcards:deck:recent", deckId ?? null, limit, visibilityParams],
    queryFn: async (): Promise<Flashcard[]> => {
      if (deckId == null) {
        return []
      }
      const response = await listFlashcards({
        deck_id: deckId,
        due_status: "all",
        limit,
        offset: 0,
        order_by: "created_at",
        ...visibilityParams
      })
      return response.items || []
    },
    enabled: (options?.enabled ?? flashcardsEnabled) && !!deckId
  })
}

/**
 * Hook for searching cards in a deck reference view.
 */
export function useFlashcardDeckSearchQuery(
  params: {
    deckId: number | null | undefined
    query: string
    limit?: number
  },
  options?: UseFlashcardQueriesOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)
  const trimmedQuery = params.query.trim()
  const limit = params.limit ?? 20

  return useQuery({
    queryKey: [
      "flashcards:deck:search",
      params.deckId ?? null,
      trimmedQuery,
      limit,
      visibilityParams
    ],
    queryFn: async (): Promise<Flashcard[]> => {
      if (params.deckId == null || trimmedQuery.length === 0) {
        return []
      }
      const response = await listFlashcards({
        deck_id: params.deckId,
        q: trimmedQuery,
        due_status: "all",
        limit,
        offset: 0,
        order_by: "created_at",
        ...visibilityParams
      })
      return response.items || []
    },
    enabled: (options?.enabled ?? flashcardsEnabled) && !!params.deckId && trimmedQuery.length > 0
  })
}

export function useRecentFlashcardReviewSessionsQuery(
  params: {
    deckId?: number | null
    scopeKey?: string | null
    status?: string | null
    limit?: number
  } = {},
  options?: UseRecentFlashcardReviewSessionsQueryOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const effectiveLimit = params.limit ?? options?.limit ?? 20

  return useQuery({
    queryKey: [
      "flashcards:review-sessions:recent",
      params.deckId ?? null,
      params.scopeKey ?? null,
      params.status ?? null,
      effectiveLimit
    ],
    queryFn: () =>
      listRecentFlashcardReviewSessions({
        deck_id: params.deckId ?? undefined,
        scope_key: params.scopeKey ?? undefined,
        status: params.status ?? undefined,
        limit: effectiveLimit
      }),
    enabled: options?.enabled ?? flashcardsEnabled,
    refetchOnWindowFocus: false
  })
}

export function useEndFlashcardReviewSessionMutation() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:review-sessions:end"],
    mutationFn: (params: number | { reviewSessionId: number; options?: FlashcardsRequestOptions }) =>
      typeof params === "number" ? endFlashcardReviewSession(params) : endFlashcardReviewSession(params.reviewSessionId, params.options),
    onSuccess: async (_result, params) => {
      if (typeof params !== "number" && params.options?.signal?.aborted) return
      await invalidateFlashcardsQueries(queryClient)
    }
  })
}

/**
 * Hook for fetching a cram-mode queue (cards regardless of due state), optionally filtered by tag.
 */
export function useCramQueueQuery(
  deckId: number | null | undefined,
  tag?: string | null,
  options?: UseCramQueueQueryOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const MAX_QUEUE_SIZE = 1000
  const PAGE_SIZE = 200
  const visibilityParams = buildWorkspaceVisibilityParams(options)
  const queueLimit =
    typeof options?.limit === "number" && Number.isFinite(options.limit)
      ? Math.max(1, Math.trunc(options.limit))
      : MAX_QUEUE_SIZE
  const pageSize = Math.min(PAGE_SIZE, queueLimit)
  const residueFetchBuffer = queueLimit <= 5 ? 50 : 10

  return useQuery({
    queryKey: [
      "flashcards:review:cram-queue",
      deckId ?? null,
      tag ?? null,
      visibilityParams,
      queueLimit
    ],
    queryFn: async (): Promise<Flashcard[]> => {
      const queue: Flashcard[] = []
      let offset = 0
      let fetchedCount = 0
      const maxFetchedCount = Math.min(MAX_QUEUE_SIZE, queueLimit + residueFetchBuffer)

      while (queue.length < queueLimit && fetchedCount < maxFetchedCount) {
        const remainingQueueSlots = queueLimit - queue.length
        const remainingFetchBudget = maxFetchedCount - fetchedCount
        const limit = Math.min(pageSize, remainingQueueSlots, remainingFetchBudget)
        const res = await listFlashcards({
          deck_id: deckId ?? undefined,
          tag: tag || undefined,
          due_status: "all",
          include_scheduler_preview: true,
          order_by: "due_at",
          limit,
          offset,
          ...visibilityParams
        })
        const items = res.items || []
        if (items.length === 0) break
        fetchedCount += items.length
        queue.push(...items.filter((card) => !isTutorialResidueCard(card)))
        if (items.length < limit) break
        offset += items.length
      }

      return queue.slice(0, queueLimit)
    },
    enabled: options?.enabled ?? flashcardsEnabled
  })
}

/**
 * Hook for fetching flashcard list with filters
 */
export interface ManageQueryParams {
  deckId?: number | null
  query?: string
  tag?: string
  tags?: string[]
  dueStatus?: DueStatus
  sortBy?: ManageSortBy
  page?: number
  pageSize?: number
}

export type ManageSortBy =
  | "due"
  | "created"
  | "ease"
  | "last_reviewed"
  | "front_alpha"

const parseTimestamp = (value?: string | null): number => {
  if (!value) return Number.POSITIVE_INFINITY
  const parsed = new Date(value).getTime()
  if (Number.isNaN(parsed)) return Number.POSITIVE_INFINITY
  return parsed
}

export const getManageServerOrderBy = (
  sortBy: ManageSortBy
): "due_at" | "created_at" => (sortBy === "created" ? "created_at" : "due_at")

export const applyManageClientSort = (
  items: Flashcard[],
  sortBy: ManageSortBy
): Flashcard[] => {
  const next = [...items]
  switch (sortBy) {
    case "created":
      return next.sort((a, b) => parseTimestamp(a.created_at) - parseTimestamp(b.created_at))
    case "ease":
      return next.sort((a, b) => a.ef - b.ef)
    case "last_reviewed":
      return next.sort((a, b) => {
        const left = a.last_reviewed_at
          ? new Date(a.last_reviewed_at).getTime()
          : null
        const right = b.last_reviewed_at
          ? new Date(b.last_reviewed_at).getTime()
          : null
        if (left === null && right === null) return 0
        if (left === null) return 1
        if (right === null) return -1
        if (left === right) return 0
        return right - left
      })
    case "front_alpha":
      return next.sort((a, b) =>
        (a.front || "").localeCompare(b.front || "", undefined, {
          sensitivity: "base"
        })
      )
    case "due":
    default:
      return next.sort((a, b) => parseTimestamp(a.due_at) - parseTimestamp(b.due_at))
  }
}

export const normalizeManageTags = (
  tags?: string[] | null,
  singleTag?: string | null
): string[] => {
  const seen = new Set<string>()
  const normalized: string[] = []
  const input = [...(tags || []), singleTag || ""]
  for (const raw of input) {
    const tag = String(raw || "").trim().toLowerCase()
    if (!tag || seen.has(tag)) continue
    seen.add(tag)
    normalized.push(tag)
  }
  return normalized
}

export const normalizeManageQuery = (query?: string | null): string | undefined => {
  const normalized = String(query ?? "").trim()
  return normalized || undefined
}

export const cardHasAllTags = (card: Flashcard, normalizedTags: string[]): boolean => {
  if (normalizedTags.length === 0) return true
  const cardTags = new Set((card.tags || []).map((tag) => String(tag || "").trim().toLowerCase()))
  return normalizedTags.every((tag) => cardTags.has(tag))
}

export function useManageQuery(params: ManageQueryParams, options?: UseFlashcardQueriesOptions) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)

  const {
    deckId,
    query,
    tag,
    tags,
    dueStatus = "all",
    sortBy = "due",
    page = 1,
    pageSize = 20
  } = params
  const normalizedQuery = normalizeManageQuery(query)
  const normalizedTags = normalizeManageTags(tags, tag)
  const primaryTag = normalizedTags[0]

  return useQuery({
    queryKey: [
      "flashcards:list",
      deckId,
      normalizedQuery ?? "",
      normalizedTags.join("|"),
      dueStatus,
      sortBy,
      page,
      pageSize,
      visibilityParams
    ],
    queryFn: async () => {
      if (normalizedTags.length > 1) {
        const bulk: Flashcard[] = []
        const PAGE_SCAN_SIZE = 500
        const MAX_SCAN = 10000
        let offset = 0

        while (offset < MAX_SCAN) {
          const chunk = await listFlashcards({
            deck_id: deckId ?? undefined,
            q: normalizedQuery,
            tag: primaryTag,
            due_status: dueStatus,
            limit: PAGE_SCAN_SIZE,
            offset,
            order_by: getManageServerOrderBy(sortBy),
            ...visibilityParams
          })
          const items = chunk.items || []
          if (items.length === 0) break
          bulk.push(...items.filter((card) => cardHasAllTags(card, normalizedTags)))
          if (items.length < PAGE_SCAN_SIZE) break
          offset += PAGE_SCAN_SIZE
        }

        const sorted = applyManageClientSort(bulk, sortBy)
        const start = (page - 1) * pageSize
        const pageItems = sorted.slice(start, start + pageSize)
        return {
          items: pageItems,
          count: pageItems.length,
          total: sorted.length
        }
      }

      const response = await listFlashcards({
        deck_id: deckId ?? undefined,
        q: normalizedQuery,
        tag: primaryTag,
        due_status: dueStatus,
        limit: pageSize,
        offset: (page - 1) * pageSize,
        order_by: getManageServerOrderBy(sortBy),
        ...visibilityParams
      })
      return {
        ...response,
        items: applyManageClientSort(response.items || [], sortBy)
      }
    },
    enabled: options?.enabled ?? flashcardsEnabled
  })
}

/**
 * Hook for fetching tag suggestions for autocomplete/multi-tag filter chips.
 */
export function useTagSuggestionsQuery(
  deckId?: number | null,
  options?: UseFlashcardQueriesOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)

  return useQuery({
    queryKey: ["flashcards:tags:suggestions", deckId ?? null, visibilityParams],
    queryFn: async () => {
      const PAGE_SCAN_SIZE = 500
      const MAX_SCAN = 10000
      const tagSet = new Set<string>()
      let offset = 0

      while (offset < MAX_SCAN) {
        const response = await listFlashcards({
          deck_id: deckId ?? undefined,
          due_status: "all",
          limit: PAGE_SCAN_SIZE,
          offset,
          order_by: "created_at",
          ...visibilityParams
        })
        const items = response.items || []
        if (items.length === 0) break
        for (const card of items) {
          for (const rawTag of card.tags || []) {
            const tag = String(rawTag || "").trim()
            if (!tag) continue
            tagSet.add(tag)
          }
        }
        if (items.length < PAGE_SCAN_SIZE) break
        offset += PAGE_SCAN_SIZE
      }

      return Array.from(tagSet).sort((left, right) =>
        left.localeCompare(right, undefined, { sensitivity: "base" })
      )
    },
    enabled: options?.enabled ?? flashcardsEnabled
  })
}

/**
 * Hook for fetching global flashcard tag suggestions for create/edit tag autocompletion.
 */
export function useGlobalFlashcardTagSuggestionsQuery(
  query: string | null | undefined,
  options?: UseGlobalFlashcardTagSuggestionsQueryOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const limit = options?.limit ?? 50
  const normalizedQuery = query?.trim() || undefined

  return useQuery({
    queryKey: ["flashcards:tags:suggestions:global", normalizedQuery ?? null, limit],
    queryFn: ({ signal }) =>
      listFlashcardTagSuggestions({
        q: normalizedQuery,
        limit,
        signal
      }),
    enabled: options?.enabled ?? flashcardsEnabled
  })
}

/**
 * Hook for fetching import limits
 */
export function useImportLimitsQuery(options?: UseFlashcardQueriesOptions) {
  const { flashcardsEnabled } = useFlashcardsEnabled()

  return useQuery({
    queryKey: ["flashcards:import:limits"],
    queryFn: getFlashcardsImportLimits,
    enabled: options?.enabled ?? flashcardsEnabled
  })
}

/**
 * Hook for fetching flashcard analytics summary
 */
export function useReviewAnalyticsSummaryQuery(
  deckId?: number | null,
  options?: UseFlashcardQueriesOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)

  return useQuery({
    queryKey: ["flashcards:analytics:summary", deckId ?? null, visibilityParams],
    queryFn: ({ signal }) =>
      getFlashcardsAnalyticsSummary({
        deck_id: deckId ?? undefined,
        ...visibilityParams,
        signal
      }),
    enabled: options?.enabled ?? flashcardsEnabled
  })
}

/**
 * Hook for creating a flashcard
 */
export function useCreateFlashcardMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:create"],
    mutationFn: ({
      requestOptions,
      ...payload
    }: FlashcardCreate & { requestOptions?: FlashcardsRequestOptions }) =>
      createFlashcard(payload, requestOptions),
    onSuccess: (_card, params) => {
      if (params.requestOptions?.signal?.aborted) return
      invalidateFlashcardsQueries(qc)
    },
    onError: (error, params) => {
      if (params.requestOptions?.signal?.aborted) return
      reportFlashcardMutationError("Failed to create flashcard:", error)
    }
  })
}

/**
 * Hook for creating multiple flashcards in a single batch.
 */
export function useCreateFlashcardsBulkMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:create:bulk"],
    mutationFn: (payload: FlashcardCreate[] | { cards: FlashcardCreate[]; requestOptions?: FlashcardsRequestOptions }) =>
      Array.isArray(payload) ? createFlashcardsBulk(payload) : createFlashcardsBulk(payload.cards, payload.requestOptions),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      console.error("Failed to bulk create flashcards:", error)
    }
  })
}

/**
 * Hook for creating a deck
 */
export function useCreateDeckMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:deck:create"],
    mutationFn: (params: {
      name: string
      description?: string
      parent_deck_id?: number | null
      review_prompt_side?: Deck["review_prompt_side"]
      scheduler_type?: Deck["scheduler_type"]
      scheduler_settings?: Deck["scheduler_settings"]
      requestOptions?: FlashcardsRequestOptions
    }) => {
      const input: DeckCreateInput = {
        name: params.name.trim()
      }
      const description = params.description?.trim()
      if (description) {
        input.description = description
      }
      if (params.parent_deck_id !== undefined) {
        input.parent_deck_id = params.parent_deck_id
      }
      if (params.review_prompt_side !== undefined) {
        input.review_prompt_side = params.review_prompt_side
      }
      if (params.scheduler_type !== undefined) {
        input.scheduler_type = params.scheduler_type
      }
      if (params.scheduler_settings !== undefined) {
        input.scheduler_settings = params.scheduler_settings
      }
      return createDeck(input, params.requestOptions)
    },
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      reportFlashcardMutationError("Failed to create deck:", error)
    }
  })
}

/**
 * Hook for updating a deck, including scheduler settings.
 */
export function useUpdateDeckMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:deck:update"],
    mutationFn: async (params: { deckId: number; update: DeckUpdate; requestOptions?: FlashcardsRequestOptions }) => {
      params.requestOptions?.signal?.throwIfAborted()
      const deck = params.requestOptions
        ? await updateDeck(params.deckId, params.update, params.requestOptions)
        : await updateDeck(params.deckId, params.update)
      params.requestOptions?.signal?.throwIfAborted()
      return deck
    },
    onSuccess: (deck, params) => {
      if (params.requestOptions?.requestScope) {
        invalidateFlashcardsQueries(qc)
        return
      }
      qc.getQueriesData<Deck[]>({ queryKey: ["flashcards:decks"] }).forEach(([queryKey, current]) => {
        if (!current) return
        const params = queryKey[1] as UseFlashcardQueriesOptions | undefined
        const nextItems = current
          .map((item) => (item.id === deck.id ? deck : item))
          .filter((item) => deckMatchesVisibility(item, params))

        qc.setQueryData(queryKey, nextItems)
      })
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      console.error("Failed to update flashcard deck:", error)
    }
  })
}

export function useFlashcardTemplatesQuery(
  options?: UseFlashcardQueriesOptions & {
    scope?: ServicePromptSnapshot | null
  }
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const scoped = options?.scope !== undefined
  const scope = options?.scope
  const current = !scoped || Boolean(scope && !scope.scopeSignal.aborted)
  const query = useQuery({
    queryKey: scoped
      ? ["flashcards:templates:scoped", scope?.scopeKey ?? null]
      : ["flashcards:templates"],
    queryFn: async ({ signal }) => {
      if (!scoped) return listFlashcardTemplates({})
      if (!scope)
        throw new DOMException(
          "The template account is unresolved.",
          "AbortError"
        )
      const combinedSignal = AbortSignal.any([signal, scope.scopeSignal])
      combinedSignal.throwIfAborted()
      const templates = await listFlashcardTemplates({
        requestScope: scope.requestScope,
        signal: combinedSignal
      })
      combinedSignal.throwIfAborted()
      return templates
    },
    enabled: current && (options?.enabled ?? flashcardsEnabled)
  })
  return {
    ...query,
    data: current ? query.data : undefined,
    isSuccess: current && query.isSuccess
  }
}

export function useFlashcardTemplateQuery(
  templateId: number | null | undefined,
  options?: UseFlashcardQueriesOptions
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()

  return useQuery({
    queryKey: ["flashcards:templates", templateId ?? null],
    queryFn: () => getFlashcardTemplate(templateId!),
    enabled: (options?.enabled ?? flashcardsEnabled) && templateId != null
  })
}

export function useCreateFlashcardTemplateMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:template:create"],
    mutationFn: (payload: FlashcardTemplateCreate) => createFlashcardTemplate(payload),
    onSuccess: async (template) => {
      qc.setQueryData(["flashcards:templates", template.id], template)
      await qc.invalidateQueries({ queryKey: ["flashcards:templates"] })
    },
    onError: (error) => {
      console.error("Failed to create flashcard template:", error)
    }
  })
}

export function useUpdateFlashcardTemplateMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:template:update"],
    mutationFn: (params: { templateId: number; update: FlashcardTemplateUpdate }) =>
      updateFlashcardTemplate(params.templateId, params.update),
    onSuccess: async (template) => {
      qc.setQueryData(["flashcards:templates", template.id], template)
      await qc.invalidateQueries({ queryKey: ["flashcards:templates"] })
    },
    onError: (error) => {
      console.error("Failed to update flashcard template:", error)
    }
  })
}

export function useDeleteFlashcardTemplateMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:template:delete"],
    mutationFn: (params: { templateId: number; expectedVersion: number }) =>
      deleteFlashcardTemplate(params.templateId, params.expectedVersion),
    onSuccess: async (_result, variables) => {
      qc.removeQueries({ queryKey: ["flashcards:templates", variables.templateId] })
      await qc.invalidateQueries({ queryKey: ["flashcards:templates"] })
    },
    onError: (error) => {
      console.error("Failed to delete flashcard template:", error)
    }
  })
}

/**
 * Hook for updating a flashcard
 */
export function useUpdateFlashcardMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:update"],
    mutationFn: (params: { uuid: string; update: FlashcardUpdate }) =>
      updateFlashcard(params.uuid, params.update),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      console.error("Failed to update flashcard:", error)
    }
  })
}

/**
 * Hook for updating multiple flashcards in one request without automatic global invalidation.
 */
export function useUpdateFlashcardsBulkMutation() {
  return useMutation<FlashcardBulkUpdateResponse, Error, FlashcardBulkUpdateItem[]>({
    mutationKey: ["flashcards:update:bulk"],
    mutationFn: (payload) => updateFlashcardsBulk(payload),
    onError: (error) => {
      console.error("Failed to bulk update flashcards:", error)
    }
  })
}

/**
 * Hook for deleting a flashcard
 */
export function useDeleteFlashcardMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:delete"],
    mutationFn: (params: { uuid: string; version: number }) =>
      deleteFlashcard(params.uuid, params.version),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      console.error("Failed to delete flashcard:", error)
    }
  })
}

/**
 * Hook for resetting flashcard scheduling metadata back to new-card defaults
 */
export function useResetFlashcardSchedulingMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:reset-scheduling"],
    mutationFn: (params: { uuid: string; expectedVersion: number }) =>
      resetFlashcardScheduling(params.uuid, {
        expected_version: params.expectedVersion
      }),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      console.error("Failed to reset flashcard scheduling:", error)
    }
  })
}

/**
 * Hook for submitting a review
 */
export function useReviewFlashcardMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:review"],
    mutationFn: (params: { cardUuid: string; rating: number; answerTimeMs?: number; reviewContext?: FlashcardReviewContext; reviewSessionId?: number; options?: FlashcardsRequestOptions }) =>
      reviewFlashcard({
        card_uuid: params.cardUuid,
        rating: params.rating,
        answer_time_ms: params.answerTimeMs,
        ...(params.reviewContext ? { review_context: params.reviewContext } : {}),
        ...(params.reviewSessionId != null ? { review_session_id: params.reviewSessionId } : {})
      }, params.options),
    onSuccess: (_result, params) => {
      if (params.options?.signal?.aborted) return
      invalidateFlashcardsQueries(qc)
    },
    onError: (error, params) => {
      if (params.options?.signal?.aborted) return
      reportFlashcardMutationError("Failed to submit flashcard review:", error)
    }
  })
}

export function useFlashcardAssistantRespondMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:assistant:respond"],
    mutationFn: (params: {
      cardUuid: string
      request: StudyAssistantRespondRequest
      signal?: AbortSignal
    }) => {
      const cached = qc.getQueryData<StudyAssistantContextResponse>([
        "flashcards:assistant",
        params.cardUuid
      ])
      const request = params.request.expected_thread_version != null
        ? params.request
        : cached?.thread?.version != null
          ? {
              ...params.request,
              expected_thread_version: cached.thread.version
            }
          : params.request

      return respondFlashcardAssistant(
        params.cardUuid,
        request,
        params.signal ? { signal: params.signal } : undefined
      )
    },
    onSuccess: (response, variables) => {
      qc.setQueryData<StudyAssistantContextResponse>(
        ["flashcards:assistant", variables.cardUuid],
        (current) => ({
          thread: response.thread,
          messages: current
            ? [...current.messages, response.user_message, response.assistant_message]
            : [response.user_message, response.assistant_message],
          context_snapshot: response.context_snapshot,
          available_actions: current?.available_actions ?? [...STUDY_ASSISTANT_ACTIONS]
        })
      )
    },
    onError: (error) => {
      reportFlashcardMutationError("Failed to respond with flashcard assistant:", error)
    }
  })
}

/**
 * Hook for generating flashcards from free text via LLM adapter.
 */
export function useGenerateFlashcardsMutation() {
  return useMutation({
    mutationKey: ["flashcards:generate"],
    mutationFn: (params: {
      text: string
      numCards?: number
      cardType?: "basic" | "basic_reverse" | "cloze"
      cardPlan?: FlashcardPlanItem[]
      difficulty?: "easy" | "medium" | "hard" | "mixed"
      focusTopics?: string[]
      provider?: string
      model?: string
      claimsVerificationProvider?: string
      claimsVerificationModel?: string
      requestOptions?: FlashcardsRequestOptions
    }) => {
      const hasCardPlan =
        Array.isArray(params.cardPlan) && params.cardPlan.length > 0
      return generateFlashcards(
        {
          text: params.text,
          num_cards: params.numCards,
          card_type: hasCardPlan ? undefined : params.cardType,
          card_plan: hasCardPlan ? params.cardPlan : undefined,
          difficulty: params.difficulty,
          focus_topics: params.focusTopics,
          provider: params.provider,
          model: params.model,
          claims_verification_provider: params.claimsVerificationProvider,
          claims_verification_model: params.claimsVerificationModel
        },
        params.requestOptions
      )
    },
    onError: (error, params) => {
      if (params.requestOptions?.signal?.aborted) return
      reportFlashcardMutationError("Failed to generate flashcards:", error)
    }
  })
}

export function useDeleteDeckMutation() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ["flashcards:decks:delete"],
    mutationFn: (params: { deckId: number; expectedVersion: number }) =>
      deleteDeck(params.deckId, params.expectedVersion),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      reportFlashcardMutationError("Failed to delete deck:", error)
    }
  })
}

export function useDeckSharesQuery(deckId: number | null | undefined, options?: { enabled?: boolean }) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  return useQuery({
    queryKey: ["flashcards:decks:shares", deckId ?? null],
    queryFn: () => (deckId != null ? listDeckShares(deckId) : Promise.resolve([])),
    enabled: (options?.enabled ?? true) && flashcardsEnabled && deckId != null
  })
}

export function useUpsertDeckShareMutation() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ["flashcards:decks:shares:upsert"],
    mutationFn: (params: { deckId: number; userId: number; role: DeckShareRole }) =>
      upsertDeckShare(params.deckId, params.userId, params.role),
    onSuccess: (_data, params) => {
      void qc.invalidateQueries({ queryKey: ["flashcards:decks:shares", params.deckId] })
    },
    onError: (error) => {
      reportFlashcardMutationError("Failed to share deck:", error)
    }
  })
}

export function useDeleteDeckShareMutation() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ["flashcards:decks:shares:delete"],
    mutationFn: (params: { deckId: number; userId: number }) =>
      deleteDeckShare(params.deckId, params.userId),
    onSuccess: (_data, params) => {
      void qc.invalidateQueries({ queryKey: ["flashcards:decks:shares", params.deckId] })
    },
    onError: (error) => {
      reportFlashcardMutationError("Failed to remove deck share:", error)
    }
  })
}

export function useUndoLastReviewMutation() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ["flashcards:review:undo"],
    mutationFn: (cardUuid: string) => undoLastFlashcardReview(cardUuid),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      reportFlashcardMutationError("Failed to undo last review:", error)
    }
  })
}

export function useFlashcardStateMutation() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ["flashcards:state"],
    mutationFn: (params: { uuid: string; action: FlashcardStateAction; expectedVersion?: number | null }) =>
      updateFlashcardState(params.uuid, params.action, params.expectedVersion),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      reportFlashcardMutationError("Failed to update flashcard state:", error)
    }
  })
}

export function useRestoreFlashcardMutation() {
  const qc = useQueryClient()
  return useMutation({
    mutationKey: ["flashcards:restore"],
    mutationFn: (params: { uuid: string; expectedVersion?: number | null }) =>
      restoreFlashcard(params.uuid, params.expectedVersion),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      reportFlashcardMutationError("Failed to restore flashcard:", error)
    }
  })
}

export function useTrashedFlashcardsQuery(
  params?: { deckId?: number | null; includeWorkspaceItems?: boolean; limit?: number; offset?: number },
  options?: { enabled?: boolean }
) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  return useQuery({
    queryKey: [
      "flashcards:trash",
      params?.deckId ?? null,
      params?.includeWorkspaceItems ?? true,
      params?.limit ?? 100,
      params?.offset ?? 0
    ],
    queryFn: () =>
      listFlashcards({
        deck_id: params?.deckId ?? undefined,
        include_workspace_items: params?.includeWorkspaceItems ?? true,
        only_deleted: true,
        limit: params?.limit ?? 100,
        offset: params?.offset ?? 0,
        order_by: "created_at"
      }),
    enabled: (options?.enabled ?? true) && flashcardsEnabled
  })
}

/**
 * Hook for importing flashcards
 */
export function useImportFlashcardsMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:import"],
    mutationFn: (params: { content: string; delimiter: string; hasHeader: boolean }) =>
      importFlashcards({
        content: params.content,
        delimiter: params.delimiter,
        has_header: params.hasHeader
      }),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      console.error("Failed to import flashcards:", error)
    }
  })
}

/**
 * Hook for previewing deterministic structured Q&A imports without saving.
 */
export function usePreviewStructuredQaImportMutation() {
  return useMutation({
    mutationKey: ["flashcards:import:structured:preview"],
    mutationFn: (params: {
      content: string
      maxLines?: number
      maxLineLength?: number
      maxFieldLength?: number
    }) =>
      previewStructuredQaImport(
        {
          content: params.content
        },
        {
          max_lines: params.maxLines,
          max_line_length: params.maxLineLength,
          max_field_length: params.maxFieldLength
        }
      ),
    onError: (error) => {
      console.error("Failed to preview structured Q&A import:", error)
    }
  })
}

/**
 * Hook for importing flashcards from JSON/JSONL content via upload endpoint.
 */
export function useImportFlashcardsJsonMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:import-json"],
    mutationFn: (params: { content: string; filename?: string }) =>
      importFlashcardsJson({
        content: params.content,
        filename: params.filename
      }),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      console.error("Failed to import JSON flashcards:", error)
    }
  })
}

/**
 * Hook for importing flashcards from APKG upload endpoint.
 */
export function useImportFlashcardsApkgMutation() {
  const qc = useQueryClient()

  return useMutation({
    mutationKey: ["flashcards:import-apkg"],
    mutationFn: (params: { bytes: Uint8Array; filename?: string }) =>
      importFlashcardsApkg({
        bytes: params.bytes,
        filename: params.filename
      }),
    onSuccess: () => {
      invalidateFlashcardsQueries(qc)
    },
    onError: (error) => {
      console.error("Failed to import APKG flashcards:", error)
    }
  })
}

/**
 * Helper to check if flashcards feature is available
 */
export function useFlashcardsEnabled() {
  const isOnline = useServerOnline()
  const { capabilities, loading: capsLoading } = useServerCapabilities()
  const flashcardsUnsupported = !capsLoading && !!capabilities && !capabilities.hasFlashcards

  return {
    isOnline,
    capsLoading,
    flashcardsUnsupported,
    flashcardsEnabled: isOnline && !flashcardsUnsupported
  }
}

/**
 * Stale window for due-count reads (WP-46). Until the server ships an
 * aggregate due-counts endpoint (tracked on TASK-13515), the per-deck N+1
 * fan-out runs at most once per minute instead of per observer mount.
 */
const DUE_COUNTS_STALE_TIME_MS = 60_000

/**
 * Hook for fetching due counts across statuses
 */
export function useDueCountsQuery(deckId?: number | null, options?: UseFlashcardQueriesOptions) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)

  return useQuery({
    queryKey: ["flashcards:due-counts", deckId, visibilityParams],
    queryFn: () => fetchDueCounts(deckId, options),
    enabled: options?.enabled ?? flashcardsEnabled,
    staleTime: DUE_COUNTS_STALE_TIME_MS
  })
}

/**
 * Hook for fetching due counts for all decks (for selector labels and overviews)
 */
export function useDeckDueCountsQuery(options?: UseFlashcardQueriesOptions) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)

  return useQuery({
    queryKey: ["flashcards:due-counts:by-deck", visibilityParams],
    queryFn: async () => {
      const decks = await listDecks(visibilityParams)
      const entries = await Promise.all(
        decks.map(async (deck) => [deck.id, await fetchDueCounts(deck.id, options)] as const)
      )
      return Object.fromEntries(entries) as Record<number, DueCounts>
    },
    enabled: options?.enabled ?? flashcardsEnabled,
    staleTime: DUE_COUNTS_STALE_TIME_MS
  })
}

/**
 * Hook to check if user has any flashcards
 */
export function useHasCardsQuery(options?: UseFlashcardQueriesOptions) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)

  return useQuery({
    queryKey: ["flashcards:has-cards", visibilityParams],
    queryFn: async () => {
      const res = await listFlashcards({
        limit: 1,
        offset: 0,
        ...visibilityParams
      })
      return (res.total ?? res.count ?? 0) > 0
    },
    enabled: options?.enabled ?? flashcardsEnabled
  })
}

/**
 * Hook to get the next due card info (for showing when the next review is due)
 */
export function useNextDueQuery(deckId?: number | null, options?: UseFlashcardQueriesOptions) {
  const { flashcardsEnabled } = useFlashcardsEnabled()
  const visibilityParams = buildWorkspaceVisibilityParams(options)

  return useQuery({
    queryKey: ["flashcards:next-due", deckId, visibilityParams],
    queryFn: async () => {
      const PAGE_SIZE = 200
      const MAX_PAGES = 10
      const oneHour = 60 * 60 * 1000
      const nowMs = Date.now()

      let offset = 0
      let pagesChecked = 0
      let scanned = 0
      let nextDueAt: string | null = null
      let nextDueMs = 0
      let cardsDue = 0

      while (true) {
        const res = await listFlashcards({
          deck_id: deckId ?? undefined,
          due_status: "all",
          order_by: "due_at",
          limit: PAGE_SIZE,
          offset,
          ...visibilityParams
        })
        const items = res.items || []
        if (items.length === 0) break
        pagesChecked += 1
        scanned += items.length

        for (const card of items) {
          if (!card.due_at) continue
          const dueMs = new Date(card.due_at).getTime()
          if (Number.isNaN(dueMs)) continue

          if (!nextDueAt) {
            if (dueMs > nowMs) {
              nextDueAt = card.due_at
              nextDueMs = dueMs
              cardsDue = 1
            }
            continue
          }

          if (dueMs <= nextDueMs + oneHour) {
            cardsDue += 1
          } else {
            return { nextDueAt, cardsDue, isCapped: false, scanned }
          }
        }

        if (pagesChecked >= MAX_PAGES) {
          return {
            nextDueAt,
            cardsDue,
            isCapped: true,
            scanned
          }
        }

        if (items.length < PAGE_SIZE) break
        offset += PAGE_SIZE
      }

      if (!nextDueAt) return null

      return {
        nextDueAt,
        cardsDue,
        isCapped: false,
        scanned
      }
    },
    enabled: options?.enabled ?? flashcardsEnabled
  })
}

// Re-export service functions that are used directly
export { getFlashcard, exportFlashcards, exportFlashcardsFile }
