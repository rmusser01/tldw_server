import { useState, useCallback, useEffect, useMemo, useRef, useId } from 'react'
import { useConnectionStore } from '@/store/connection'
import { useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query'
import { watchChatAccountChanges } from '@/services/chat-account-boundary'
import { bgRequest } from '@/services/background-proxy'
import { tldwClient } from '@/services/tldw/TldwApiClient'
import { MEDIA_EMBEDDINGS_SEARCH_PATH } from '@/services/tldw/media-paths'
import { classifyBackendUnreachableError } from '@/services/backend-unreachable'
import { useDebounce } from '@/hooks/useDebounce'
import {
  buildMediaSearchPayload,
  DEFAULT_MEDIA_SEARCH_FIELDS,
  hasDefaultMediaSearchFields,
  hasMediaSearchFilters,
  type MediaBoostFields,
  type MediaDateRange,
  type MediaSearchField,
  type MediaSearchMode,
  type MediaSortBy
} from '@/components/Review/mediaSearchRequest'
import {
  buildMetadataSearchPath,
  createMetadataSearchFilter,
  normalizeMetadataSearchFilters,
  type MetadataMatchMode,
  type MetadataSearchFilter,
  validateMetadataSearchFilters
} from '@/components/Review/mediaMetadataSearchRequest'
import {
  resolveKindsForTab
} from '@/components/Review/mediaKinds'
import {
  buildReviewNotesRequestPath,
  readNotesTotal
} from '@/components/Review/reviewNotesRequest'
import type { MediaResultItem } from '@/components/Media/types'
import { isMediaTypesCacheFresh } from '@/components/Review/mediaTypeCache'

const MEDIA_KEYWORD_ENDPOINT_RETRY_COOLDOWN_MS = 30_000
const EMPTY_MEDIA_RESULTS: MediaResultItem[] = []
const mediaTypeFacets = new WeakMap<QueryClient, {
  revision: number
  cachedAt: number
  types: string[]
}>()

async function getMediaTypeCacheRevision(): Promise<number | null> {
  try {
    return await tldwClient.getDomainCacheRevision()
  } catch {
    // A listing can still succeed when a reusable account scope is unavailable.
    return null
  }
}

export const deriveMediaMeta = (m: any): {
  type: string
  created_at?: string
  status?: any
  source?: string | null
  duration?: number | null
  author?: string | null
  published_at?: string | null
  transcription_model?: string | null
  word_count?: number | null
  page_count?: number | null
} => {
  const rawType = m?.type ?? m?.media_type ?? ''
  const type = typeof rawType === 'string' ? rawType.toLowerCase().trim() : ''
  const status =
    m?.status ??
    m?.ingest_status ??
    m?.ingestStatus ??
    m?.processing_state ??
    m?.processingStatus

  let source: string | null = null
  const rawSource =
    (m?.source as string | null | undefined) ??
    (m?.origin as string | null | undefined) ??
    (m?.provider as string | null | undefined)
  if (typeof rawSource === 'string' && rawSource.trim().length > 0) {
    source = rawSource.trim()
  } else if (m?.url) {
    try {
      const u = new URL(String(m.url))
      const host = u.hostname.replace(/^www\./i, '')
      if (/youtube\.com|youtu\.be/i.test(host)) {
        source = 'YouTube'
      } else if (/vimeo\.com/i.test(host)) {
        source = 'Vimeo'
      } else if (/soundcloud\.com/i.test(host)) {
        source = 'SoundCloud'
      } else {
        source = host
      }
    } catch {
      // ignore URL parse errors
    }
  }

  let duration: number | null = null
  const rawDuration =
    (m?.duration as number | string | null | undefined) ??
    (m?.media_duration as number | string | null | undefined) ??
    (m?.length_seconds as number | string | null | undefined) ??
    (m?.duration_seconds as number | string | null | undefined)
  if (typeof rawDuration === 'number') {
    duration = rawDuration
  } else if (typeof rawDuration === 'string') {
    const n = Number(rawDuration)
    if (!Number.isNaN(n)) {
      duration = n
    }
  }

  const rawAuthor =
    m?.author ??
    m?.authors ??
    m?.metadata?.author ??
    m?.metadata?.authors ??
    m?.safe_metadata?.author ??
    m?.safe_metadata?.authors ??
    m?.metadata?.creator ??
    m?.safe_metadata?.creator
  const author = typeof rawAuthor === 'string' && rawAuthor.trim().length > 0
    ? rawAuthor.trim()
    : Array.isArray(rawAuthor) && rawAuthor.length > 0
      ? rawAuthor.filter((a: any) => typeof a === 'string' && a.trim()).join(', ')
      : null

  const rawPublished =
    m?.published_at ??
    m?.publication_date ??
    m?.metadata?.publication_date ??
    m?.metadata?.published_at ??
    m?.metadata?.date ??
    m?.safe_metadata?.publication_date ??
    m?.safe_metadata?.published_at ??
    m?.safe_metadata?.date ??
    m?.metadata?.publish_date ??
    m?.safe_metadata?.publish_date
  const published_at = typeof rawPublished === 'string' && rawPublished.trim().length > 0
    ? rawPublished.trim()
    : null

  const rawTranscriptionModel =
    m?.transcription_model ??
    m?.metadata?.transcription_model ??
    m?.safe_metadata?.transcription_model ??
    m?.processing?.transcription_model
  const transcription_model = typeof rawTranscriptionModel === 'string' && rawTranscriptionModel.trim().length > 0
    ? rawTranscriptionModel.trim()
    : null

  const rawWordCount =
    m?.word_count ??
    m?.metadata?.word_count ??
    m?.safe_metadata?.word_count ??
    m?.content_length
  const word_count = typeof rawWordCount === 'number' && rawWordCount > 0 ? rawWordCount : null

  const rawPageCount =
    m?.metadata?.page_count ??
    m?.metadata?.num_pages ??
    m?.safe_metadata?.page_count ??
    m?.safe_metadata?.num_pages ??
    m?.page_count
  const page_count = typeof rawPageCount === 'number' && rawPageCount > 0 ? Math.trunc(rawPageCount) : null

  return {
    type,
    created_at: m?.created_at,
    status,
    source,
    duration,
    author,
    published_at,
    transcription_model,
    word_count,
    page_count
  }
}

export const extractKeywordsFromMedia = (m: any): string[] => {
  const possibleKeywordFields = [
    m?.metadata?.keywords,
    m?.keywords,
    m?.tags,
    m?.metadata?.tags,
    m?.processing?.keywords
  ]

  for (const field of possibleKeywordFields) {
    if (field && Array.isArray(field) && field.length > 0) {
      const keywords = field
        .map((k: any) => {
          if (typeof k === 'string') return k
          if (k && typeof k === 'object' && k.keyword) return k.keyword
          if (k && typeof k === 'object' && k.text) return k.text
          if (k && typeof k === 'object' && k.tag) return k.tag
          if (k && typeof k === 'object' && k.name) return k.name
          return null
        })
        .filter((k): k is string => k !== null && k.trim().length > 0)

      if (keywords.length > 0) return keywords
    }
  }
  return []
}

export const isMediaEndpointMissingError = (error: unknown): boolean => {
  const statusCode = getErrorStatusCode(error)
  if (statusCode !== 404 && statusCode !== 405 && statusCode !== 410) {
    return false
  }
  const message = error instanceof Error ? error.message : String(error || '')
  return /\/api\/v1\/media(?:\/|\?|$)/i.test(message)
}

export const getErrorStatusCode = (error: unknown): number | null => {
  if (!error || typeof error !== 'object') return null
  const candidate = error as Record<string, unknown>
  const rawStatus =
    candidate.status ??
    (candidate.response &&
    typeof candidate.response === 'object' &&
    (candidate.response as Record<string, unknown>).status != null
      ? (candidate.response as Record<string, unknown>).status
      : null) ??
    candidate.statusCode
  const parsed = Number(rawStatus)
  return Number.isFinite(parsed) ? parsed : null
}

/** Media callbacks retire synchronously at the existing connection authority boundary. */
export function useMediaRequestLifetime(onRetire?: () => void) {
  const retireRef = useRef(onRetire)
  retireRef.current = onRetire
  const lifetime = useRef(new AbortController())
  useEffect(() => {
    const controller = new AbortController()
    lifetime.current = controller
    const retire = () => {
      if (controller.signal.aborted) return
      controller.abort()
      retireRef.current?.()
    }
    const stopWatchingAccount = watchChatAccountChanges(invalidated => {
      if (invalidated) retire()
    })
    const unsubscribe = useConnectionStore.subscribe((next, previous) => {
      if (!next.state.isConnected || next.state.serverUrl !== previous.state.serverUrl) {
        retire()
      }
    })
    return () => { controller.abort(); unsubscribe(); stopWatchingAccount() }
  }, [])
  return lifetime
}

export interface UseMediaSearchDeps {
  t: (key: string, opts?: Record<string, any>) => string
  message: { error: (msg: string) => void; warning: (msg: string) => void }
  collectionId?: number | null
  initialState?: {
    query?: string
    searchMode?: MediaSearchMode
    mediaTypes?: string[]
    keywordTokens?: string[]
    excludeKeywordTokens?: string[]
    sortBy?: MediaSortBy
    dateRange?: MediaDateRange
    exactPhrase?: string
    searchFields?: MediaSearchField[]
    enableBoostFields?: boolean
    boostFields?: MediaBoostFields
    metadataFilters?: MetadataSearchFilter[]
    metadataMatchMode?: MetadataMatchMode
  }
}

// ponytail: fixed window for the type/Search/Enter burst; tie it to the
// debounce delay if that ever becomes configurable.
const SEARCH_BURST_MS = 2000

export function useMediaSearch(deps: UseMediaSearchDeps) {
  const { t, message, collectionId = null, initialState } = deps
  const lifetimeKey = useId()
  const queryClient = useQueryClient()
  useEffect(() => () => {
    queryClient.removeQueries({ queryKey: ['media-search', lifetimeKey] })
  }, [queryClient, lifetimeKey])
  const lifetime = useMediaRequestLifetime(() => {
    mediaTypeFacets.delete(queryClient)
    queryClient.removeQueries({ queryKey: ['media-search', lifetimeKey] })
    setAvailableMediaTypes([])
    setKeywordOptions([])
  })
  const scopedRequest = useCallback(async <T,>(init: Parameters<typeof bgRequest<T>>[0]): Promise<T> => {
    const signal = init.abortSignal
      ? AbortSignal.any([init.abortSignal, lifetime.current.signal])
      : lifetime.current.signal
    signal.throwIfAborted()
    const result = await bgRequest<T>({ ...init, abortSignal: signal })
    signal.throwIfAborted()
    return result
  }, [lifetime])

  const [searchMode, setSearchMode] = useState<MediaSearchMode>(
    () => initialState?.searchMode ?? 'full_text'
  )
  const [query, setQuery] = useState<string>(() => initialState?.query ?? '')
  const debouncedQuery = useDebounce(query, 300)
  const [kinds, setKinds] = useState<{ media: boolean; notes: boolean }>({
    media: true,
    notes: false
  })
  const [page, setPage] = useState<number>(1)
  const [pageSize, setPageSize] = useState<number>(20)
  const [mediaTypes, setMediaTypes] = useState<string[]>(
    () => initialState?.mediaTypes ?? []
  )
  const [availableMediaTypes, setAvailableMediaTypes] = useState<string[]>([])
  const [keywordTokens, setKeywordTokens] = useState<string[]>(
    () => initialState?.keywordTokens ?? []
  )
  const [excludeKeywordTokens, setExcludeKeywordTokens] = useState<string[]>(
    () => initialState?.excludeKeywordTokens ?? []
  )
  const [sortBy, setSortBy] = useState<MediaSortBy>(
    () => initialState?.sortBy ?? 'relevance'
  )
  const [dateRange, setDateRange] = useState<MediaDateRange>(
    () => initialState?.dateRange ?? { startDate: null, endDate: null }
  )
  const [exactPhrase, setExactPhrase] = useState<string>(
    () => initialState?.exactPhrase ?? ''
  )
  const [searchFields, setSearchFields] = useState<MediaSearchField[]>(
    () =>
      initialState?.searchFields && initialState.searchFields.length > 0
        ? initialState.searchFields
        : [...DEFAULT_MEDIA_SEARCH_FIELDS]
  )
  const [enableBoostFields, setEnableBoostFields] = useState(
    () => initialState?.enableBoostFields ?? false
  )
  const [boostFields, setBoostFields] = useState<MediaBoostFields>(
    () => initialState?.boostFields ?? { title: 2, content: 1 }
  )
  const [metadataFilters, setMetadataFilters] = useState<MetadataSearchFilter[]>(
    () =>
      initialState?.metadataFilters && initialState.metadataFilters.length > 0
        ? initialState.metadataFilters
        : [createMetadataSearchFilter()]
  )
  const [metadataMatchMode, setMetadataMatchMode] = useState<MetadataMatchMode>(
    () => initialState?.metadataMatchMode ?? 'all'
  )
  const [metadataValidationError, setMetadataValidationError] = useState<string | null>(
    null
  )
  const [keywordOptions, setKeywordOptions] = useState<string[]>([])
  const [keywordSourceMode, setKeywordSourceMode] = useState<'endpoint' | 'results'>('results')
  const [mediaApiUnavailable, setMediaApiUnavailable] = useState(false)
  const [searchCollapsed, setSearchCollapsed] = useState(false)

  const searchInputRef = useRef<HTMLInputElement | null>(null)
  const hasRunInitialSearch = useRef(false)
  const previousSearchCriteriaKeyRef = useRef<string | null>(null)
  const previousPageSizeRef = useRef<number>(pageSize)
  const keywordEndpointUnavailableRef = useRef(false)
  const keywordEndpointRetryAtRef = useRef(0)
  const keywordEndpointUnsupportedRef = useRef(false)
  const keywordEndpointInFlightRef = useRef<Promise<any[] | null> | null>(null)
  const mediaApiUnavailableNotifiedRef = useRef(false)

  const markMediaApiUnavailable = useCallback((error?: unknown) => {
    if (mediaApiUnavailableNotifiedRef.current) return
    if (error && !isMediaEndpointMissingError(error)) return
    mediaApiUnavailableNotifiedRef.current = true
    setMediaApiUnavailable(true)
    message.warning(
      t('review:mediaPage.mediaApiUnavailable', {
        defaultValue:
          'Media list/search endpoints are unavailable on this server. Media loading has been paused.'
      })
    )
  }, [message, t])

  const runSearch = useCallback(async ({ signal: querySignal }: { signal: AbortSignal }) => {
    const signal = AbortSignal.any([querySignal, lifetime.current.signal])
    signal.throwIfAborted()
    const request = <T,>(init: Parameters<typeof bgRequest<T>>[0]) => scopedRequest<T>({ ...init, abortSignal: signal })
    const hasTextQuery = query.trim().length > 0
    const hasQuery =
      hasTextQuery ||
      (searchMode === 'full_text' && exactPhrase.trim().length > 0)
    const hasMediaFilters = hasMediaSearchFilters({
      mediaTypes,
      includeKeywords: keywordTokens,
      excludeKeywords: excludeKeywordTokens,
      sortBy,
      dateRange,
      exactPhrase,
      fields: searchFields,
      boostFields: enableBoostFields ? boostFields : undefined
    })

    // Media and notes searches are independent requests; dispatch them
    // together (WP-43) instead of paying notes latency after media settles.
    const searchMedia = async () => {
      const rows: MediaResultItem[] = []
      let total = 0
      let failed = false
      if (kinds.media && !mediaApiUnavailable) {
        try {
          // Snapshot for O(1) membership checks in the row loops below; state
          // updates inside the loops are already deduped by their updaters.
          const availableMediaTypesSet = new Set(availableMediaTypes)
          if (searchMode === 'semantic' && hasTextQuery) {
            const requestedTopK = Math.min(100, Math.max(page * pageSize * 2, 20))
            const semanticBody: Record<string, unknown> = {
              query: query.trim(),
              top_k: requestedTopK
            }
            if (typeof collectionId === 'number' && Number.isFinite(collectionId) && collectionId > 0) {
              semanticBody.collection_id = Math.trunc(collectionId)
            }
            const semanticResp = await request<any>({
              path: MEDIA_EMBEDDINGS_SEARCH_PATH,
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: semanticBody
            })
            const rawMatches = Array.isArray(semanticResp?.results)
              ? semanticResp.results
              : Array.isArray(semanticResp?.matches)
                ? semanticResp.matches
                : []
            const seenMediaIds = new Set<string>()
            const dedupedRows: MediaResultItem[] = []
            for (const hit of rawMatches) {
              const meta = hit?.metadata && typeof hit.metadata === 'object' ? hit.metadata : {}
              const rawId = hit?.media_id ?? meta?.media_id ?? hit?.id
              if (rawId == null || String(rawId).trim().length === 0) continue
              const idStr = String(rawId).trim()
              if (seenMediaIds.has(idStr)) continue
              seenMediaIds.add(idStr)
              const score =
                typeof hit?.score === 'number'
                  ? hit.score
                  : typeof hit?.distance === 'number'
                    ? Math.max(0, 1 - hit.distance)
                    : null
              const snippetText = String(hit?.text || hit?.content || hit?.document || '').slice(0, 260)
              const scorePrefix = score != null ? `[${Math.round(score * 100)}% match] ` : ''
              dedupedRows.push({
                kind: 'media',
                id: Number.isFinite(Number(idStr)) ? Number(idStr) : idStr,
                title: String(meta?.title || hit?.title || `Media ${idStr}`),
                snippet: `${scorePrefix}${snippetText}`.trim(),
                keywords: extractKeywordsFromMedia(meta),
                meta: deriveMediaMeta({ ...meta, type: meta?.type || meta?.media_type || 'document' }),
                raw: { ...meta, ...hit }
              })
            }
            total = dedupedRows.length
            const pageStart = Math.max(0, (page - 1) * pageSize)
            rows.push(...dedupedRows.slice(pageStart, pageStart + pageSize))
          } else if (searchMode === 'metadata') {
            const normalizedFilters = normalizeMetadataSearchFilters(metadataFilters)
            const validationError = validateMetadataSearchFilters(normalizedFilters)
            if (validationError) {
              setMetadataValidationError(validationError)
            } else {
              setMetadataValidationError(null)
              const path = buildMetadataSearchPath({
                filters: normalizedFilters,
                matchMode: metadataMatchMode,
                page,
                perPage: pageSize,
                textQuery: query,
                mediaTypes,
                includeKeywords: keywordTokens,
                excludeKeywords: excludeKeywordTokens,
                dateRange,
                sortBy,
                collectionId
              })
              const metadataResp = await request<any>({
                path: path as any,
                method: 'GET' as any
              })
              const metadataRows = Array.isArray(metadataResp?.results)
                ? metadataResp.results
                : []

              const metadataKeys = [
                'doi',
                'pmid',
                'pmcid',
                'arxiv_id',
                's2_paper_id',
                'journal',
                'license'
              ]

              for (const row of metadataRows) {
                const id = row?.media_id ?? row?.id ?? row?.pk ?? row?.uuid
                const type =
                  typeof row?.type === 'string'
                    ? row.type.toLowerCase().trim()
                    : 'document'
                if (type && !availableMediaTypesSet.has(type)) {
                  setAvailableMediaTypes((prev) =>
                    prev.includes(type) ? prev : [...prev, type]
                  )
                }

                const safeMetadata =
                  row?.safe_metadata && typeof row.safe_metadata === 'object'
                    ? row.safe_metadata
                    : {}
                const snippet = metadataKeys
                  .map((key) => {
                    const value = safeMetadata?.[key]
                    if (value == null || String(value).trim().length === 0) {
                      return null
                    }
                    return `${key}: ${String(value)}`
                  })
                  .filter((value): value is string => Boolean(value))
                  .join(' • ')

                rows.push({
                  kind: 'media',
                  id,
                  title: row?.title || `Media ${id}`,
                  snippet,
                  keywords: [],
                  meta: {
                    type,
                    created_at: row?.created_at
                  },
                  raw: row
                })
              }

              total = Number(metadataResp?.pagination?.total || metadataRows.length || 0)
            }
          } else if (!hasQuery && !hasMediaFilters) {
            // Cache across visits only after the API client verifies the active account.
            const cached = mediaTypeFacets.get(queryClient)
            const owner = getMediaTypeCacheRevision()
            // The first listing can start immediately. Only reusing a previous visit needs to wait.
            const revision = cached ? await owner : null
            signal.throwIfAborted()
            const configSnapshot = revision === null ? undefined : tldwClient.getDomainCacheConfigSnapshot(revision)
            const fresh = revision !== null && cached?.revision === revision && isMediaTypesCacheFresh(cached.cachedAt)
            if (fresh) setAvailableMediaTypes(previous => previous.length ? previous : cached.types)
            const collectionQuery =
              typeof collectionId === 'number' && collectionId > 0
                ? `&collection_id=${encodeURIComponent(String(collectionId))}`
                : ''
            const listing = await request<any>({
              path: `/api/v1/media/?page=${page}&results_per_page=${pageSize}&include_keywords=true${fresh ? '' : '&include_media_types=true'}${collectionQuery}` as any,
              ...(configSnapshot ? { configSnapshot } : {}),
              method: 'GET' as any
            })
            const currentRevision = await owner
            signal.throwIfAborted()
            if (currentRevision !== null) tldwClient.assertDomainCacheRevision(currentRevision)
            const reportedTypes = Array.isArray(listing?.media_types)
              ? new Set<string>(listing.media_types
                  .filter((value: unknown) => typeof value === 'string' && value.trim())
                  .map((value: string) => value.trim().toLowerCase()))
              : null
            const items = Array.isArray(listing?.items) ? listing.items : []
            const pagination = listing?.pagination
            total = Number(pagination?.total_items || items.length || 0)
            for (const m of items) {
              const id = m?.id ?? m?.media_id ?? m?.pk ?? m?.uuid
              const meta = deriveMediaMeta(m)
              const type = meta.type
              if (type && reportedTypes) {
                reportedTypes.add(type)
              } else if (type && !availableMediaTypesSet.has(type)) {
                setAvailableMediaTypes((prev) =>
                  prev.includes(type) ? prev : [...prev, type]
                )
              }
              const keywords = extractKeywordsFromMedia(m)

              rows.push({
                kind: 'media',
                id,
                title: m?.title || m?.filename || `Media ${id}`,
                snippet: m?.snippet || m?.summary || '',
                keywords,
                meta: meta,
                raw: m
              })
            }
            if (reportedTypes) {
              const types = [...reportedTypes].sort()
              setAvailableMediaTypes(types)
              if (currentRevision !== null) {
                mediaTypeFacets.set(queryClient, { revision: currentRevision, types, cachedAt: Date.now() })
              }
            } else if (!items.length && pagination?.total_items === 0) {
              mediaTypeFacets.delete(queryClient)
              setAvailableMediaTypes([])
            }
          } else {
            const body = buildMediaSearchPayload({
              query,
              mediaTypes,
              includeKeywords: keywordTokens,
              excludeKeywords: excludeKeywordTokens,
              sortBy,
              dateRange,
              exactPhrase,
              fields: searchFields,
              boostFields: enableBoostFields ? boostFields : undefined,
              collectionId
            })
            const mediaResp = await request<any>({
              path: `/api/v1/media/search?page=${page}&results_per_page=${pageSize}&include_keywords=true` as any,
              method: 'POST' as any,
              headers: { 'Content-Type': 'application/json' },
              body
            })
            const items = Array.isArray(mediaResp?.items)
              ? mediaResp.items
              : Array.isArray(mediaResp?.results)
                ? mediaResp.results
                : []
            const pagination = mediaResp?.pagination
            total = Number(pagination?.total_items || items.length || 0)
            for (const m of items) {
              const id = m?.id ?? m?.media_id ?? m?.pk ?? m?.uuid
              const meta = deriveMediaMeta(m)
              const type = meta.type
              if (type && !availableMediaTypesSet.has(type)) {
                setAvailableMediaTypes((prev) =>
                  prev.includes(type) ? prev : [...prev, type]
                )
              }
              const keywords = extractKeywordsFromMedia(m)

              rows.push({
                kind: 'media',
                id,
                title: m?.title || m?.filename || `Media ${id}`,
                snippet: m?.snippet || m?.summary || '',
                keywords,
                meta: meta,
                raw: m
              })
            }
          }
        } catch (err) {
          if (signal.aborted) throw err
          if (isMediaEndpointMissingError(err)) {
            markMediaApiUnavailable(err)
          } else {
            if (classifyBackendUnreachableError(err).kind === 'backend_unreachable') {
              console.warn('Media search request failed.')
            } else {
              console.error('Media search error:', err)
            }
            failed = true
            message.error(t('review:mediaPage.searchError', { defaultValue: 'Failed to search media' }))
          }
        }
      }
      return { rows, total, failed }
    }

    const searchNotes = async () => {
      const rows: MediaResultItem[] = []
      let total = 0
      // Fetch notes if enabled
      if (kinds.notes && searchMode !== 'metadata') {
        try {
          const extractNoteKeywords = (note: any): string[] => {
            const possibleFields = [
              note?.metadata?.keywords,
              note?.keywords,
              note?.tags
            ]
            for (const field of possibleFields) {
              if (field && Array.isArray(field) && field.length > 0) {
                return field
                  .map((k: any) => {
                    if (typeof k === 'string') return k
                    if (k && typeof k === 'object' && k.keyword) return k.keyword
                    if (k && typeof k === 'object' && k.text) return k.text
                    return null
                  })
                  .filter((k): k is string => k !== null && k.trim().length > 0)
              }
            }
            return []
          }

          // One GET on the notes API's own contract: limit/offset paging, exact tag
          // tokens and pagination.total (#3149).
          const notesResp = await request<any>({
            path: buildReviewNotesRequestPath({ query, keywordTokens, page, pageSize, sortBy }),
            method: 'GET'
          })
          const items = Array.isArray(notesResp?.items) ? notesResp.items : []
          total = readNotesTotal(notesResp, items.length)

          for (const n of items) {
            const id = n?.id ?? n?.note_id ?? n?.pk ?? n?.uuid
            rows.push({
              kind: 'note',
              id,
              title: n?.title || `Note ${id}`,
              snippet: n?.content?.substring(0, 200) || '',
              keywords: extractNoteKeywords(n),
              meta: {
                type: 'note',
                source: n?.metadata?.conversation_id ? 'conversation' : null
              },
              raw: n
            })
          }
        } catch (err) {
          if (signal.aborted) throw err
          console.error('Notes search error:', err)
          message.error(t('review:mediaPage.notesSearchError', { defaultValue: 'Failed to search notes' }))
        }
      }
      return { rows, total }
    }

    // One search = one media + one notes request, both in flight together.
    // Row order keeps media results before notes results.
    const [media, notes] = await Promise.all([searchMedia(), searchNotes()])
    signal.throwIfAborted()
    return {
      results: [...media.rows, ...notes.rows],
      mediaTotal: media.total,
      notesTotal: notes.total,
      mediaFailed: media.failed
    }
  }, [
    searchMode,
    query,
    kinds,
    mediaTypes,
    keywordTokens,
    excludeKeywordTokens,
    sortBy,
    dateRange.startDate,
    dateRange.endDate,
    exactPhrase,
    searchFields,
    enableBoostFields,
    boostFields.title,
    boostFields.content,
    metadataMatchMode,
    lifetime,
    scopedRequest,
    queryClient,
    metadataFilters,
    mediaApiUnavailable,
    markMediaApiUnavailable,
    message,
    page,
    pageSize,
    collectionId,
    availableMediaTypes,
    t
  ])

  const searchQueryKey = [
      'media-search',
      lifetimeKey,
      query,
      kinds,
      mediaTypes,
      keywordTokens.join('|'),
      excludeKeywordTokens.join('|'),
      sortBy,
      dateRange.startDate,
      dateRange.endDate,
      exactPhrase,
      searchFields.join('|'),
      enableBoostFields,
      boostFields.title,
      boostFields.content,
      searchMode,
      metadataMatchMode,
      JSON.stringify(
        normalizeMetadataSearchFilters(metadataFilters).map(
          ({ field, op, value }) => ({ field, op, value }),
        ),
      ),
      collectionId,
      page,
      pageSize
    ]
  const { data: queryResults, refetch, isLoading, isFetching, isError } = useQuery({
    queryKey: searchQueryKey,
    queryFn: runSearch,
    enabled: false
  })
  const safeRefetch = useCallback(async (...args: Parameters<typeof refetch>) => {
    if (lifetime.current.signal.aborted) return
    mediaTypeFacets.delete(queryClient)
    const refreshed = await refetch(...args)
    // Navigation and undo consume the refreshed row list.
    return { ...refreshed, data: refreshed.data?.results }
  }, [lifetime, queryClient, refetch])
  // Search, Enter and the debounced criteria effect skip a request identical to
  // the last one they sent, made in this request lifetime, unless it failed: it
  // would return the same rows (2026-12-11 review F13). Search and Enter skip it
  // only within SEARCH_BURST_MS, so pressing Search later still refreshes.
  // A retired lifetime (account change, StrictMode remount) aborted that
  // request, so it re-runs. Explicit refreshes (ingest done, delete, undo) call
  // safeRefetch directly.
  const searchRequestKey = JSON.stringify(searchQueryKey)
  const searchRequestKeyRef = useRef(searchRequestKey)
  searchRequestKeyRef.current = searchRequestKey
  const lastSearchRequestRef = useRef<{ key: string | null; failed: boolean; lifetime: AbortController | null; at: number }>({
    key: null,
    failed: false,
    lifetime: null,
    at: 0
  })
  // Transport failures resolve to a page with mediaFailed instead of rejecting.
  lastSearchRequestRef.current.failed = !isFetching && (isError || Boolean(queryResults?.mediaFailed))
  const claimSearchRequest = useCallback((explicit = false): boolean => {
    const last = lastSearchRequestRef.current
    const current = lifetime.current
    if (
      last.key === searchRequestKeyRef.current &&
      !last.failed &&
      last.lifetime === current &&
      !current.signal.aborted &&
      !(explicit && Date.now() - last.at > SEARCH_BURST_MS)
    ) return false
    lastSearchRequestRef.current = { key: searchRequestKeyRef.current, failed: false, lifetime: current, at: Date.now() }
    return true
  }, [lifetime])
  const isCurrent = useCallback(() => !lifetime.current.signal.aborted, [lifetime])
  const refreshRef = useRef(safeRefetch)
  refreshRef.current = safeRefetch
  useEffect(() => {
    const complete = (event: Event) => {
      const detail = (event as CustomEvent<{ isCurrent?: () => boolean }>).detail
      if (!isCurrent() || (typeof detail?.isCurrent === 'function' && !detail.isCurrent())) return
      void refreshRef.current()
    }
    window.addEventListener('tldw:quick-ingest-complete', complete)
    return () => window.removeEventListener('tldw:quick-ingest-complete', complete)
  }, [isCurrent])
  const currentPage = lifetime.current.signal.aborted ? undefined : queryResults
  const results = currentPage?.results ?? EMPTY_MEDIA_RESULTS
  const mediaTotal = mediaApiUnavailable ? 0 : currentPage?.mediaTotal ?? 0
  const notesTotal = currentPage?.notesTotal ?? 0
  const combinedTotal = mediaTotal + notesTotal
  const searchFailed = Boolean(currentPage?.mediaFailed)

  const normalizedMetadataFilters = useMemo(
    () => normalizeMetadataSearchFilters(metadataFilters),
    [metadataFilters]
  )
  const searchCriteriaKey = useMemo(
    () =>
      JSON.stringify({
        debouncedQuery,
        kinds,
        searchMode,
        mediaTypes,
        keywordTokens,
        excludeKeywordTokens,
        sortBy,
        dateStart: dateRange.startDate,
        dateEnd: dateRange.endDate,
        exactPhrase: exactPhrase.trim(),
        searchFields,
        enableBoostFields,
        boostTitle: boostFields.title,
        boostContent: boostFields.content,
        metadataMatchMode,
        metadataFilters: normalizedMetadataFilters.map((filter) => ({
          field: filter.field,
          op: filter.op,
          value: filter.value
        })),
        collectionId
      }),
    [
      boostFields.content,
      boostFields.title,
      collectionId,
      dateRange.endDate,
      dateRange.startDate,
      debouncedQuery,
      enableBoostFields,
      exactPhrase,
      excludeKeywordTokens,
      keywordTokens,
      kinds,
      mediaTypes,
      metadataMatchMode,
      normalizedMetadataFilters,
      searchFields,
      searchMode,
      sortBy
    ]
  )

  const hasActiveFilters =
    mediaTypes.length > 0 ||
    keywordTokens.length > 0 ||
    excludeKeywordTokens.length > 0 ||
    Boolean(dateRange.startDate || dateRange.endDate) ||
    sortBy !== 'relevance' ||
    Boolean(exactPhrase.trim()) ||
    !hasDefaultMediaSearchFields(searchFields) ||
    enableBoostFields ||
    searchMode === 'metadata' ||
    searchMode === 'semantic' ||
    normalizedMetadataFilters.length > 0 ||
    Boolean(collectionId)

  const activeFilterCount = useMemo(() => {
    return (
      mediaTypes.length +
      keywordTokens.length +
      excludeKeywordTokens.length +
      Number(Boolean(dateRange.startDate || dateRange.endDate)) +
      Number(sortBy !== 'relevance') +
      Number(Boolean(exactPhrase.trim())) +
      Number(!hasDefaultMediaSearchFields(searchFields)) +
      Number(enableBoostFields) +
      Number(searchMode === 'metadata') +
      Number(normalizedMetadataFilters.length > 0)
    )
  }, [
    dateRange.endDate,
    dateRange.startDate,
    enableBoostFields,
    exactPhrase,
    excludeKeywordTokens.length,
    keywordTokens.length,
    mediaTypes.length,
    normalizedMetadataFilters.length,
    searchFields,
    searchMode,
    sortBy
  ])

  const resetAllFilters = useCallback(() => {
    setSearchMode('full_text')
    setMediaTypes([])
    setKeywordTokens([])
    setExcludeKeywordTokens([])
    setDateRange({ startDate: null, endDate: null })
    setSortBy('relevance')
    setExactPhrase('')
    setSearchFields([...DEFAULT_MEDIA_SEARCH_FIELDS])
    setEnableBoostFields(false)
    setBoostFields({ title: 2, content: 1 })
    setMetadataFilters([createMetadataSearchFilter()])
    setMetadataMatchMode('all')
    setMetadataValidationError(null)
    setPage(1)
  }, [])

  useEffect(() => {
    if (searchMode !== 'metadata') {
      setMetadataValidationError(null)
      return
    }
    setKinds((prev) => (prev.media && !prev.notes ? prev : { media: true, notes: false }))
  }, [searchMode])

  const activeTotalCount =
    kinds.media && kinds.notes
      ? combinedTotal
      : kinds.notes
        ? notesTotal
        : mediaTotal
  const totalPages = Math.ceil(activeTotalCount / pageSize)

  // Coordinate all search refetches
  useEffect(() => {
    const previousCriteriaKey = previousSearchCriteriaKeyRef.current
    const isInitialRun = previousCriteriaKey === null
    const criteriaChanged = !isInitialRun && previousCriteriaKey !== searchCriteriaKey
    const pageSizeChanged = previousPageSizeRef.current !== pageSize

    if (isInitialRun) {
      hasRunInitialSearch.current = true
      previousSearchCriteriaKeyRef.current = searchCriteriaKey
      previousPageSizeRef.current = pageSize
      if (claimSearchRequest()) refetch()
      return
    }

    if (criteriaChanged || pageSizeChanged) {
      previousSearchCriteriaKeyRef.current = searchCriteriaKey
      previousPageSizeRef.current = pageSize
      if (page !== 1) {
        setPage(1)
        return
      }
      if (claimSearchRequest()) refetch()
      return
    }

    if (claimSearchRequest()) refetch()
  }, [
    searchCriteriaKey,
    page,
    pageSize,
    refetch,
    claimSearchRequest
  ])


  // Load keyword suggestions (internal; the exported loadKeywordSuggestions
  // below debounces this per-keystroke entry point).
  const runLoadKeywordSuggestions = useCallback(async (searchText?: string) => {
    const signal = lifetime.current.signal
    if (signal.aborted) return
    const normalizeKeywords = (items: any[]): string[] => {
      const out = new Set<string>()
      for (const item of items) {
        const raw =
          typeof item === 'string'
            ? item
            : item?.keyword ?? item?.text ?? item?.tag ?? item?.name

        if (typeof raw !== 'string') continue
        const trimmed = raw.trim()
        if (!trimmed) continue
        if (searchText && !trimmed.toLowerCase().includes(searchText.toLowerCase())) {
          continue
        }
        out.add(trimmed)
      }
      return Array.from(out)
    }

    if (mediaApiUnavailable) {
      const keywordsFromResults = new Set<string>()
      for (const result of results) {
        if (!result.keywords) continue
        for (const kw of result.keywords) {
          if (!searchText || kw.toLowerCase().includes(searchText.toLowerCase())) {
            keywordsFromResults.add(kw)
          }
        }
      }
      setKeywordOptions(Array.from(keywordsFromResults))
      setKeywordSourceMode('results')
      return
    }

    const trimmedSearch = searchText?.trim()

    const applyKeywordResultsFallback = () => {
      const keywordsFromResults = new Set<string>()
      for (const result of results) {
        if (!result.keywords) continue
        for (const kw of result.keywords) {
          if (!searchText || kw.toLowerCase().includes(searchText.toLowerCase())) {
            keywordsFromResults.add(kw)
          }
        }
      }
      setKeywordOptions(Array.from(keywordsFromResults))
      setKeywordSourceMode('results')
    }

    if (!trimmedSearch) {
      applyKeywordResultsFallback()
      return
    }

    if (keywordEndpointUnsupportedRef.current) {
      applyKeywordResultsFallback()
      return
    }

    if (keywordEndpointInFlightRef.current) {
      try {
        const pendingItems = await keywordEndpointInFlightRef.current
        if (signal.aborted) return
        if (pendingItems) {
          setKeywordOptions(normalizeKeywords(pendingItems))
          setKeywordSourceMode('endpoint')
          return
        }
      } catch {
        if (signal.aborted) return
        applyKeywordResultsFallback()
        return
      }
    }

    const now = Date.now()
    if (
      !keywordEndpointUnavailableRef.current ||
      now >= keywordEndpointRetryAtRef.current
    ) {
      try {
        const endpointRequest = (async () => {
          const endpointPath = `/api/v1/media/keywords?query=${encodeURIComponent(trimmedSearch)}`
          const keywordResp = await scopedRequest<any>({
            path: endpointPath as any,
            method: 'GET' as any
          })
          const endpointItems = Array.isArray(keywordResp)
            ? keywordResp
            : Array.isArray(keywordResp?.keywords)
              ? keywordResp.keywords
              : Array.isArray(keywordResp?.items)
                ? keywordResp.items
                : null

          if (!endpointItems) {
            throw new Error('Unexpected keyword endpoint response')
          }

          return endpointItems
        })()
        keywordEndpointInFlightRef.current = endpointRequest
        const endpointItems = await endpointRequest
        if (signal.aborted) return

        setKeywordOptions(normalizeKeywords(endpointItems))
        setKeywordSourceMode('endpoint')
        keywordEndpointUnsupportedRef.current = false
        keywordEndpointUnavailableRef.current = false
        keywordEndpointRetryAtRef.current = 0
        return
      } catch (error) {
        if (signal.aborted) return
        if (isMediaEndpointMissingError(error)) {
          keywordEndpointUnsupportedRef.current = true
          keywordEndpointUnavailableRef.current = true
          keywordEndpointRetryAtRef.current = Number.POSITIVE_INFINITY
        } else {
          keywordEndpointUnavailableRef.current = true
          keywordEndpointRetryAtRef.current =
            Date.now() + MEDIA_KEYWORD_ENDPOINT_RETRY_COOLDOWN_MS
        }
      } finally {
        keywordEndpointInFlightRef.current = null
      }
    }

    applyKeywordResultsFallback()
  }, [mediaApiUnavailable, results, lifetime, scopedRequest])

  // Debounced entry point (PR #3210 review follow-up): the filter sidebar's
  // Select fires onSearch per keystroke, which used to hit
  // /api/v1/media/keywords on every key. Non-empty searches coalesce into one
  // request per 300ms window; superseded inputs are dropped before dispatch.
  const KEYWORD_SUGGESTION_DEBOUNCE_MS = 300
  const keywordSuggestionTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const keywordSuggestionSeqRef = useRef(0)
  useEffect(() => {
    return () => {
      if (keywordSuggestionTimerRef.current) {
        clearTimeout(keywordSuggestionTimerRef.current)
      }
    }
  }, [])
  const loadKeywordSuggestions = useCallback(
    (searchText?: string) => {
      const trimmed = typeof searchText === 'string' ? searchText.trim() : ''
      if (keywordSuggestionTimerRef.current) {
        clearTimeout(keywordSuggestionTimerRef.current)
        keywordSuggestionTimerRef.current = null
      }
      if (!trimmed) {
        // Empty input restores local options immediately (also the mount/
        // results-sync path), so it bypasses the debounce entirely.
        keywordSuggestionSeqRef.current += 1
        void runLoadKeywordSuggestions(searchText)
        return
      }
      const seq = ++keywordSuggestionSeqRef.current
      keywordSuggestionTimerRef.current = setTimeout(() => {
        keywordSuggestionTimerRef.current = null
        if (lifetime.current.signal.aborted) return
        if (seq !== keywordSuggestionSeqRef.current) return
        void runLoadKeywordSuggestions(searchText)
      }, KEYWORD_SUGGESTION_DEBOUNCE_MS)
    },
    [lifetime, runLoadKeywordSuggestions]
  )

  // Keep keyword suggestions in sync with results
  useEffect(() => {
    loadKeywordSuggestions()
  }, [loadKeywordSuggestions, results])

  const handleKindChange = useCallback((nextKind: 'media' | 'notes') => {
    if (searchMode === 'metadata' && nextKind === 'notes') {
      return
    }
    setKinds((prev) => resolveKindsForTab(prev, nextKind))
    setPage(1)
  }, [searchMode])

  const handleSearch = useCallback(() => {
    if (lifetime.current.signal.aborted) return
    setPage(1)
    if (claimSearchRequest(true)) void safeRefetch()
  }, [safeRefetch, lifetime, claimSearchRequest])

  return {
    // State
    searchMode, setSearchMode,
    query, setQuery,
    debouncedQuery,
    kinds, setKinds,
    page, setPage,
    pageSize, setPageSize,
    mediaTotal,
    notesTotal,
    combinedTotal,
    mediaTypes, setMediaTypes,
    availableMediaTypes,
    keywordTokens, setKeywordTokens,
    excludeKeywordTokens, setExcludeKeywordTokens,
    sortBy, setSortBy,
    dateRange, setDateRange,
    exactPhrase, setExactPhrase,
    searchFields, setSearchFields,
    enableBoostFields, setEnableBoostFields,
    boostFields, setBoostFields,
    metadataFilters, setMetadataFilters,
    metadataMatchMode, setMetadataMatchMode,
    metadataValidationError,
    keywordOptions,
    keywordSourceMode,
    mediaApiUnavailable,
    searchCollapsed, setSearchCollapsed,
    searchInputRef,
    hasRunInitialSearch,
    // Computed
    normalizedMetadataFilters,
    searchCriteriaKey,
    hasActiveFilters,
    activeFilterCount,
    activeTotalCount,
    totalPages,
    // Query results
    results,
    searchFailed,
    refetch: safeRefetch,
    isCurrent,
    isLoading,
    isFetching,
    // Callbacks
    markMediaApiUnavailable,
    resetAllFilters,
    loadKeywordSuggestions,
    handleKindChange,
    handleSearch,
  }
}
