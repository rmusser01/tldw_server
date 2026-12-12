import { useState, useCallback, useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { quickIngestAuthority, useQuickIngestAuthority } from '@/services/tldw/quick-ingest-authority'
import { requestScopeFields } from '@/services/tldw/domains/service-prompts'
import { mediaResultKey } from '@/components/Media/types'
import { useLocation, useNavigate } from 'react-router-dom'
import { useStorage } from '@plasmohq/storage/hook'
import { tldwClient } from '@/services/tldw/TldwApiClient'
import {
  MEDIA_COLLECTIONS_PATH,
  mediaCollectionItemPath,
  mediaCollectionItemsPath,
  mediaCollectionPath,
  mediaCollectionsListPath
} from '@/services/tldw/media-paths'
import { clearSetting, setSetting } from '@/services/settings/registry'
import { bgRequest } from '@/services/background-proxy'
import {
  LAST_MEDIA_ID_SETTING,
  MEDIA_REVIEW_SELECTION_SNAPSHOT_SETTING,
  MEDIA_REVIEW_SELECTION_SETTING
} from '@/services/settings/ui-settings'
import { downloadBlob } from '@/utils/download-blob'
import { useUndoNotification } from '@/hooks/useUndoNotification'
import type { MediaResultItem } from '@/components/Media/types'
import type { MediaLibraryStorageUsage } from '@/components/Media/MediaLibraryStatsPanel'
import { getErrorStatusCode, useMediaRequestLifetime } from './useMediaSearch'

const MEDIA_COLLECTIONS_STORAGE_KEY = 'media:collections:v1'
const READING_PROGRESS_MEDIA_ID_SEPARATOR = '\u001f'

const toNonNegativeFiniteNumber = (value: unknown): number | null => {
  if (typeof value === 'number' && Number.isFinite(value) && value >= 0) return value
  if (typeof value === 'string' && value.trim().length > 0) {
    const parsed = Number(value)
    if (Number.isFinite(parsed) && parsed >= 0) return parsed
  }
  return null
}

const DEFAULT_MEDIA_LIBRARY_STORAGE_USAGE: MediaLibraryStorageUsage = {
  loading: true,
  error: null,
  totalMb: null,
  quotaMb: null,
  usagePercentage: null,
  warning: null
}

const READING_PROGRESS_SUPPORTED_MEDIA_TYPES = new Set([
  'document',
  'docx',
  'ebook',
  'epub',
  'html',
  'markdown',
  'md',
  'pdf',
  'text'
])

const isReadingProgressEndpointUnavailableError = (error: unknown): boolean => {
  const statusCode = getErrorStatusCode(error)
  if (statusCode == null) return false
  return statusCode >= 500 || statusCode === 404 || statusCode === 405 || statusCode === 410
}

const supportsReadingProgressForResult = (item: MediaResultItem): boolean => {
  if (item.kind !== 'media') return false
  const rawType =
    item.meta?.type ??
    item.raw?.type ??
    item.raw?.media_type ??
    item.raw?.metadata?.type ??
    item.raw?.safe_metadata?.type
  if (typeof rawType !== 'string') return false
  return READING_PROGRESS_SUPPORTED_MEDIA_TYPES.has(rawType.trim().toLowerCase())
}

const areReadingProgressMapsEqual = (
  left: Map<string, number>,
  right: Map<string, number>
): boolean => {
  if (left.size !== right.size) return false
  for (const [key, value] of right) {
    if (left.get(key) !== value) return false
  }
  return true
}

export type MediaCollectionRecord = {
  id: string
  serverId?: number
  source?: 'server' | 'local'
  name: string
  description?: string
  itemIds: string[]
  serverItemIdsByMemberKey?: Record<string, number>
  createdAt: string
  updatedAt: string
}

const normalizeServerCollectionRecord = (raw: any): MediaCollectionRecord | null => {
  const numId = Number(raw?.id)
  if (!Number.isFinite(numId) || numId <= 0) return null
  const items = Array.isArray(raw?.items) ? raw.items : []
  const itemIds: string[] = []
  const serverItemIdsByMemberKey: Record<string, number> = {}
  for (const item of items) {
    const mediaId = item?.media_id ?? item?.mediaId
    const itemId = Number(item?.id)
    if (mediaId != null && String(mediaId).trim()) {
      const key = `media:${String(mediaId).trim()}`
      if (!itemIds.includes(key)) itemIds.push(key)
      if (Number.isFinite(itemId) && itemId > 0) {
        serverItemIdsByMemberKey[key] = Math.trunc(itemId)
      }
    }
  }
  return {
    id: String(Math.trunc(numId)),
    serverId: Math.trunc(numId),
    source: 'server',
    name: String(raw?.name || raw?.title || `Collection ${numId}`),
    description: typeof raw?.description === 'string' ? raw.description : '',
    itemIds,
    serverItemIdsByMemberKey,
    createdAt: String(raw?.created_at || raw?.createdAt || new Date().toISOString()),
    updatedAt: String(raw?.updated_at || raw?.updatedAt || new Date().toISOString())
  }
}

type OwnedMediaValues<T> = { ownerScope: string; values: T[] }

/** Never adopt unowned legacy values, or render the previous key while a new key hydrates. */
function useOwnedMediaValues<T>(key: string, ownerScope: string | null, isCurrent: () => boolean) {
  const [record, setRecord, meta] = useStorage<OwnedMediaValues<T> | null>(
    `${key}:owner:${ownerScope ?? 'unresolved'}`, null
  )
  const loading = meta?.isLoading
  const setRenderValue = meta?.setRenderValue
  const current = isCurrent()
  const values = useMemo(() => current && record?.ownerScope === ownerScope && Array.isArray(record.values) ? record.values : [],
    [current, record, ownerScope])
  const setValues = useCallback(async (next: React.SetStateAction<T[]>) => {
    if (!ownerScope || !isCurrent() || loading) return
    let previousRecord: OwnedMediaValues<T> | null = null
    let attempted: OwnedMediaValues<T> | null = null
    try {
      await setRecord(previous => {
        previousRecord = previous ?? null
        const values = previous?.ownerScope === ownerScope && Array.isArray(previous.values) ? previous.values : []
        attempted = { ownerScope, values: typeof next === 'function' ? next(values) : next }
        return attempted
      })
    } catch (error) {
      // Roll back only this failed optimistic write, never a newer write or owner.
      if (isCurrent()) setRenderValue?.(value => value === attempted ? previousRecord : value)
      throw error
    }
  }, [ownerScope, isCurrent, loading, setRenderValue, setRecord])
  return [values, setValues, loading !== true] as const
}

export interface MediaBulkTrashRecovery {
  mediaCount: number
  noteCount: number
  restoreNotes: () => Promise<number>
}

// Both recovery paths use the delete operation's captured request and deleted version.
const restoreDeletedNote = (request: (init: Parameters<typeof bgRequest>[0]) => Promise<unknown>, id: string, version: number) =>
  request({ path: `/api/v1/notes/${encodeURIComponent(id)}/restore?expected_version=${version}` as any, method: 'POST' as any })

const buildCollectionItemCreateBody = (
  mediaId: number,
  item?: MediaResultItem | null
): {
  source_url: string
  media_id: number
  status: 'completed'
  title?: string
} => {
  const truncatedId = Math.trunc(mediaId)
  const rawSource =
    (typeof item?.meta?.source === 'string' && item.meta.source.trim()) ||
    (typeof item?.raw?.url === 'string' && item.raw.url.trim()) ||
    ''
  const sourceUrl = rawSource || `media://${truncatedId}`
  const title = typeof item?.title === 'string' && item.title.trim() ? item.title.trim() : undefined
  return {
    source_url: sourceUrl,
    media_id: truncatedId,
    status: 'completed',
    ...(title ? { title } : {})
  }
}

export interface UseMediaSelectionDeps {
  ownerScope: string | null
  initialCollectionId?: string | null
  t: (key: string, opts?: Record<string, any>) => string
  message: {
    error: (msg: string) => void
    warning: (msg: string) => void
    success: (msg: string) => void
    info?: (msg: string) => void
  }
  displayResults: MediaResultItem[]
  selected: MediaResultItem | null
  setSelected: React.Dispatch<React.SetStateAction<MediaResultItem | null>>
  setSelectedContent: React.Dispatch<React.SetStateAction<string>>
  setSelectedDetail: React.Dispatch<React.SetStateAction<any>>
  setLastFetchedId: React.Dispatch<React.SetStateAction<string | number | null>>
  refetch: () => Promise<any>
}

export function useMediaSelection(deps: UseMediaSelectionDeps) {
  const {
    t, message, displayResults, ownerScope, initialCollectionId,
    selected, setSelected, setSelectedContent, setSelectedDetail, setLastFetchedId,
    refetch
  } = deps
  const navigate = useNavigate()
  const location = useLocation()
  // Compare is a view of this page: switching in place keeps the Inspector's
  // selection, which /media-multi (a separate route) would discard.
  const openCompareView = useCallback(() => {
    const params = new URLSearchParams(location.search)
    params.set('view', 'compare')
    navigate({ pathname: location.pathname, search: `?${params.toString()}` })
  }, [location.pathname, location.search, navigate])
  const authorityKey = useQuickIngestAuthority()
  const selectedMetadata = useRef(new Map<string, MediaResultItem>())
  const [, setMetadataRevision] = useState(0)
  const lastDisplayResults = useRef(displayResults)
  const authorityRef = useRef(authorityKey)
  authorityRef.current = authorityKey
  const { showUndoNotification } = useUndoNotification()

  const ownerRef = useRef(ownerScope)
  ownerRef.current = ownerScope
  const lifetime = useMediaRequestLifetime(() => {
    updateBulkSelectedIds([])
    selectedMetadata.current.clear()
    setBulkKeywordsDraft('')
    setCollectionDraftName('')
    setActiveCollectionId(null)
    setShowFavoritesOnly(false)
    setReadingProgressMap(new Map())
    setLibraryStorageUsage({ ...DEFAULT_MEDIA_LIBRARY_STORAGE_USAGE, loading: false })
  })
  const captureOperation = useCallback(() => {
    const localSignal = lifetime.current.signal
    let verified: ReturnType<typeof quickIngestAuthority.capture> | null = null
    try { verified = quickIngestAuthority.capture({ sessionBound: false }) } catch { /* Unverified authority disables actions. */ }
    const signal = verified?.signal ? AbortSignal.any([localSignal, verified.signal]) : localSignal
    const isCurrent = () => Boolean(verified?.authorityKey === authorityKey && verified?.isCurrent() && ownerScope && ownerRef.current === ownerScope && !signal.aborted)
    const request = async <T,>(init: Parameters<typeof bgRequest<T>>[0]): Promise<T> => {
      if (!isCurrent()) throw new DOMException('Media account changed', 'AbortError')
      const scoped = requestScopeFields(verified!.requestScope)
      const result = await bgRequest<T>({ ...init, ...scoped, headers: { ...init.headers, ...scoped.headers }, abortSignal: signal })
      if (!isCurrent()) throw new DOMException('Media account changed', 'AbortError')
      return result
    }
    return { signal, isCurrent, request, authorityKey: verified?.authorityKey }
  }, [authorityKey, lifetime, ownerScope])
  const isOwnerCurrent = useCallback(() => captureOperation().isCurrent(), [captureOperation])

  // Favorites
  const [favorites, setFavorites] = useOwnedMediaValues<string>('media:favorites', ownerScope, isOwnerCurrent)
  const [showFavoritesOnly, setShowFavoritesOnly] = useState(false)
  const favoritesSet = useMemo(() => new Set(favorites || []), [favorites])

  // Bulk selection
  const [bulkSelectionMode, setBulkSelectionMode] = useState(false)
  const [bulkSelectedIds, updateBulkSelectedIds] = useState<string[]>([])
  const setBulkSelectedIds = useCallback((value: React.SetStateAction<string[]>) => {
    if (!ownerScope || ownerRef.current !== ownerScope || !authorityKey || authorityRef.current !== authorityKey) return
    updateBulkSelectedIds(previous => {
      const next = typeof value === 'function' ? value(previous) : value
      return next.map(id => {
        const item = displayResults.find(row => mediaResultKey(row) === id) || displayResults.find(row => String(row.id) === id)
        if (item) { const key = mediaResultKey(item); if (!selectedMetadata.current.has(key)) selectedMetadata.current.set(key, item); return key }
        return id
      })
    })
  }, [authorityKey, displayResults, ownerScope])
  useLayoutEffect(() => {
    updateBulkSelectedIds(previous => previous.length ? [] : previous)
    selectedMetadata.current.clear()
    setBulkSelectionMode(false)
  }, [authorityKey, ownerScope])
  const [bulkKeywordsDraft, setBulkKeywordsDraft] = useState('')
  const [bulkExportFormat, setBulkExportFormat] = useState<'json' | 'markdown' | 'text'>(
    'json'
  )

  // Collections (server-backed primary with owned browser-local fallback & 1-click import)
  const [localMediaCollections, setLocalMediaCollections, collectionsReady] = useOwnedMediaValues<MediaCollectionRecord>(
    MEDIA_COLLECTIONS_STORAGE_KEY, ownerScope, isOwnerCurrent
  )
  const [serverMediaCollections, setServerMediaCollections] = useState<MediaCollectionRecord[] | null>(null)
  const [serverCollectionsLoaded, setServerCollectionsLoaded] = useState(false)
  const [serverCollectionsLoadFailed, setServerCollectionsLoadFailed] = useState(false)
  const [importingLocalCollections, setImportingLocalCollections] = useState(false)
  const collectionsSource: 'server' | 'local' = serverMediaCollections !== null ? 'server' : 'local'
  const mediaCollections = serverMediaCollections !== null ? serverMediaCollections : localMediaCollections
  const setMediaCollections = setLocalMediaCollections
  const legacyLocalCollections = useMemo(
    () => (collectionsSource === 'server' ? localMediaCollections : []),
    [collectionsSource, localMediaCollections]
  )
  const [activeCollectionId, setActiveCollectionId] = useState<string | null>(
    () => initialCollectionId ?? null
  )
  const [collectionDraftName, setCollectionDraftName] = useState('')
  const collectionAddPending = useRef(false)

  const refreshServerCollections = useCallback(async () => {
    if (typeof (tldwClient as any).listMediaCollections !== 'function') {
      setServerCollectionsLoadFailed(false)
      setServerCollectionsLoaded(true)
      return
    }
    const { request, isCurrent } = captureOperation()
    if (!isCurrent()) return
    const PAGE_SIZE = 100
    const MAX_COLLECTION_PAGES = 50
    try {
      const allNormalized: MediaCollectionRecord[] = []
      const seenIds = new Set<string>()
      for (let currentPage = 1; currentPage <= MAX_COLLECTION_PAGES; currentPage += 1) {
        if (!isCurrent()) return
        const response = await request<any>({
          path: mediaCollectionsListPath(currentPage, PAGE_SIZE),
          method: 'GET'
        })
        if (!isCurrent()) return
        const rawItems = Array.isArray(response)
          ? response
          : Array.isArray(response?.items)
            ? response.items
            : Array.isArray(response?.collections)
              ? response.collections
              : null
        if (!rawItems) {
          if (currentPage === 1) {
            setServerCollectionsLoadFailed(true)
            return
          }
          break
        }
        for (const row of rawItems) {
          const normalized = normalizeServerCollectionRecord(row)
          if (normalized && !seenIds.has(normalized.id)) {
            seenIds.add(normalized.id)
            allNormalized.push(normalized)
          }
        }
        if (Array.isArray(response) || rawItems.length === 0) {
          break
        }
        const reportedTotal = Number(response?.total ?? response?.pagination?.total)
        const reportedTotalPages = Number(response?.total_pages ?? response?.pagination?.total_pages)
        const reportedPageSize = Number(response?.size ?? response?.per_page ?? response?.pagination?.per_page ?? PAGE_SIZE)
        const reportedHasMore = response?.has_more ?? response?.pagination?.has_more
        if (reportedHasMore === false) {
          break
        }
        if (Number.isFinite(reportedTotalPages) && reportedTotalPages >= 0 && currentPage >= reportedTotalPages) {
          break
        }
        if (Number.isFinite(reportedTotal) && reportedTotal >= 0 && allNormalized.length >= reportedTotal) {
          break
        }
        if (
          reportedHasMore !== true &&
          !(Number.isFinite(reportedTotal) && allNormalized.length < reportedTotal) &&
          rawItems.length < (Number.isFinite(reportedPageSize) && reportedPageSize > 0 ? reportedPageSize : PAGE_SIZE)
        ) {
          break
        }
      }
      if (!isCurrent()) return
      setServerMediaCollections(allNormalized)
      setServerCollectionsLoadFailed(false)
      setServerCollectionsLoaded(true)
    } catch (error) {
      if (!isCurrent()) return
      const status = getErrorStatusCode(error)
      if (status === 404 || status === 405 || status === 501) {
        // Server collections endpoint unsupported in current environment; fall back to owned local collections.
        setServerCollectionsLoadFailed(false)
        setServerCollectionsLoaded(true)
      } else {
        // Transient failure: preserve any active ?collection= filter instead of clearing it.
        setServerCollectionsLoadFailed(true)
      }
    }
  }, [captureOperation])

  useEffect(() => {
    setServerMediaCollections(null)
    setServerCollectionsLoaded(false)
    setServerCollectionsLoadFailed(false)
    void refreshServerCollections()
  }, [refreshServerCollections, authorityKey, ownerScope])

  // Storage usage
  const [libraryStorageUsage, setLibraryStorageUsage] = useState<MediaLibraryStorageUsage>(
    DEFAULT_MEDIA_LIBRARY_STORAGE_USAGE
  )

  // Reading progress
  const [readingProgressMap, setReadingProgressMap] = useState<Map<string, number>>(new Map())
  const readingProgressUnavailableRef = useRef(false)
  const readingProgressMediaIdsKey = useMemo(() => {
    const mediaIds = displayResults
      .filter((r) => supportsReadingProgressForResult(r))
      .map((r) => String(r.id))
    return mediaIds.join(READING_PROGRESS_MEDIA_ID_SEPARATOR)
  }, [displayResults])
  const updateReadingProgressMap = useCallback((entries: Array<[string, number]>) => {
    const next = new Map(entries)
    setReadingProgressMap((prev) =>
      areReadingProgressMapsEqual(prev, next) ? prev : next
    )
  }, [])

  const toggleFavorite = useCallback((id: string) => {
    const idStr = String(id)
    setFavorites((prev: string[] | undefined) => {
      const currentFavorites = prev || []
      const set = new Set(currentFavorites)
      if (set.has(idStr)) {
        set.delete(idStr)
      } else {
        set.add(idStr)
      }
      return Array.from(set)
    })
  }, [setFavorites])

  const isFavorite = useCallback((id: string) => {
    return favoritesSet.has(String(id))
  }, [favoritesSet])

  const bulkSelectedIdSet = useMemo(
    () => new Set(bulkSelectedIds),
    [bulkSelectedIds]
  )
  useEffect(() => {
    for (const key of selectedMetadata.current.keys()) {
      if (!bulkSelectedIdSet.has(key)) selectedMetadata.current.delete(key)
    }
    const resultsChanged = lastDisplayResults.current !== displayResults
    lastDisplayResults.current = displayResults
    let refreshed = false
    for (const item of displayResults) {
      const key = mediaResultKey(item)
      if (resultsChanged && bulkSelectedIdSet.has(key) && selectedMetadata.current.get(key) !== item) {
        selectedMetadata.current.set(key, item)
        refreshed = true
      }
    }
    if (refreshed) setMetadataRevision(previous => previous + 1)
  }, [bulkSelectedIdSet, displayResults])
  const bulkSelectedItems = bulkSelectedIds
    .map(id => selectedMetadata.current.get(id) || displayResults.find(item => mediaResultKey(item) === id))
    .filter((item): item is MediaResultItem => Boolean(item))
  const bulkSelectedMediaItems = useMemo(
    () => bulkSelectedItems.filter((item) => item.kind === 'media'),
    [bulkSelectedItems]
  )
  const bulkSelectedNoteCount = bulkSelectedItems.length - bulkSelectedMediaItems.length

  const activeCollection = useMemo(
    () => mediaCollections.find((entry) => entry.id === activeCollectionId) || null,
    [activeCollectionId, mediaCollections]
  )
  const activeServerCollectionId = useMemo(() => {
    if (!activeCollection || activeCollection.source !== 'server') return null
    return typeof activeCollection.serverId === 'number' && activeCollection.serverId > 0
      ? activeCollection.serverId
      : null
  }, [activeCollection])

  useEffect(() => {
    if (bulkSelectionMode || bulkSelectedIds.length === 0) return
    setBulkSelectedIds([])
  }, [bulkSelectedIds.length, bulkSelectionMode, setBulkSelectedIds])

  useEffect(() => {
    if (!activeCollectionId) return
    if (!collectionsReady || !serverCollectionsLoaded || serverCollectionsLoadFailed) return
    const exists = mediaCollections.some((entry) => entry.id === activeCollectionId)
    if (!exists) {
      setActiveCollectionId(null)
    }
  }, [activeCollectionId, collectionsReady, mediaCollections, serverCollectionsLoaded, serverCollectionsLoadFailed])

  // Reading progress (batch-first with graceful per-item fallback)
  useEffect(() => {
    const { signal, isCurrent } = captureOperation()
    if (!isCurrent()) return
    if (readingProgressUnavailableRef.current) {
      updateReadingProgressMap([])
      return
    }
    const mediaIds = readingProgressMediaIdsKey === ''
      ? []
      : readingProgressMediaIdsKey.split(READING_PROGRESS_MEDIA_ID_SEPARATOR)
    if (mediaIds.length === 0) {
      updateReadingProgressMap([])
      return
    }
    const getReadingProgressBatch = (tldwClient as any).getReadingProgressBatch
    const getReadingProgress = (tldwClient as any).getReadingProgress
    if (typeof getReadingProgressBatch !== 'function' && typeof getReadingProgress !== 'function') {
      updateReadingProgressMap([])
      return
    }
    let cancelled = false
    const fetchProgress = async () => {
      if (typeof getReadingProgressBatch === 'function') {
        try {
          const batch = await getReadingProgressBatch.call(tldwClient, mediaIds, { signal })
          if (cancelled || !isCurrent()) return
          const batchMap =
            batch && typeof batch === 'object'
              ? (batch.progress && typeof batch.progress === 'object'
                  ? batch.progress
                  : batch.items && typeof batch.items === 'object'
                    ? batch.items
                    : null)
              : null
          if (batchMap) {
            const entries: Array<[string, number]> = []
            for (const mediaId of mediaIds) {
              const row = batchMap[mediaId] ?? batchMap[Number(mediaId)]
              if (row && row.has_progress !== false) {
                const pct = row.percent_complete
                if (typeof pct === 'number' && pct > 0) {
                  entries.push([mediaId, pct])
                }
              }
            }
            updateReadingProgressMap(entries)
            return
          }
        } catch (error) {
          if (cancelled || !isCurrent()) return
          const status = getErrorStatusCode(error)
          if (status != null && status >= 500) {
            readingProgressUnavailableRef.current = true
            updateReadingProgressMap([])
            return
          }
          // Fall through to legacy per-item endpoint if batch endpoint is absent/unmocked
        }
      }
      if (typeof getReadingProgress !== 'function') {
        updateReadingProgressMap([])
        return
      }
      const entries: Array<[string, number]> = []
      for (const mediaId of mediaIds) {
        if (cancelled || !isCurrent()) return
        try {
          const result = await getReadingProgress.call(tldwClient, mediaId, { signal })
          if (cancelled || !isCurrent()) return
          if (result?.has_progress !== false) {
            const pct = result?.percent_complete
            if (typeof pct === 'number' && pct > 0) {
              entries.push([mediaId, pct])
            }
          }
        } catch (error) {
          if (cancelled || !isCurrent()) return
          if (isReadingProgressEndpointUnavailableError(error)) {
            readingProgressUnavailableRef.current = true
            updateReadingProgressMap(entries)
            return
          }
        }
      }
      if (!cancelled && isCurrent()) {
        updateReadingProgressMap(entries)
      }
    }
    void fetchProgress()
    return () => { cancelled = true }
  }, [readingProgressMediaIdsKey, updateReadingProgressMap, captureOperation])

  // Storage usage
  const refreshLibraryStorageUsage = useCallback(async () => {
    const { request, isCurrent } = captureOperation()
    if (!isCurrent()) return
    setLibraryStorageUsage((prev) => ({
      ...prev,
      loading: true,
      error: null
    }))

    try {
      let response: any = null
      if (typeof (tldwClient as any).getCurrentUserStorageQuota === 'function') {
        try {
          response = await request({ path: '/api/v1/users/storage', method: 'GET' })
        } catch {
          if (!isCurrent()) return
          response = null
        }
      }
      if (
        response == null &&
        typeof (tldwClient as any).getCurrentUserProfile === 'function'
      ) {
        const profile = await request<{ quotas?: Record<string, unknown> }>({
          path: '/api/v1/users/me/profile?sections=quotas', method: 'GET'
        })
        const quotas = profile?.quotas ?? {}
        response = {
          storage_used_mb: quotas?.storage_used_mb,
          storage_quota_mb: quotas?.storage_quota_mb,
          usage_percentage: quotas?.usage_percentage
        }
      }
      if (!isCurrent()) return
      const totalMb = toNonNegativeFiniteNumber(
        response?.storage_used_mb ??
          response?.storageUsedMb ??
          response?.usage?.total_mb ??
          response?.usage?.totalMb
      )
      const quotaMb = toNonNegativeFiniteNumber(
        response?.storage_quota_mb ??
          response?.storageQuotaMb ??
          response?.quota_mb ??
          response?.quotaMb
      )
      const usagePercentage = toNonNegativeFiniteNumber(
        response?.usage_percentage ?? response?.usagePercentage
      )
      const warning =
        typeof response?.warning === 'string' && response.warning.trim().length > 0
          ? response.warning.trim()
          : null

      setLibraryStorageUsage({
        loading: false,
        error: null,
        totalMb,
        quotaMb,
        usagePercentage,
        warning
      })
    } catch {
      if (!isCurrent()) return
      setLibraryStorageUsage({
        loading: false,
        error: 'Unable to load storage usage.',
        totalMb: null,
        quotaMb: null,
        usagePercentage: null,
        warning: null
      })
    }
  }, [captureOperation])

  useEffect(() => {
    void refreshLibraryStorageUsage()
  }, [refreshLibraryStorageUsage])

  // Bulk action handlers
  const handleToggleBulkSelectionMode = useCallback(() => {
    setBulkSelectionMode((prev) => !prev)
    setBulkKeywordsDraft('')
  }, [])

  const toggleBulkItemSelection = useCallback((id: string | number) => {
    const item = displayResults.find(row => mediaResultKey(row) === String(id)) || displayResults.find(row => String(row.id) === String(id))
    if (!item) return
    const idStr = mediaResultKey(item)
    setBulkSelectedIds((prev) => {
      const next = new Set(prev)
      if (next.has(idStr)) {
        next.delete(idStr)
      } else {
        next.add(idStr)
      }
      return Array.from(next)
    })
  }, [displayResults, setBulkSelectedIds])

  const handleSelectAllVisibleItems = useCallback(() => {
    setBulkSelectedIds(previous => Array.from(new Set([...previous, ...displayResults.map(mediaResultKey)])))
  }, [displayResults, setBulkSelectedIds])

  const handleClearBulkSelection = useCallback(() => {
    setBulkSelectedIds([])
  }, [setBulkSelectedIds])

  const handleBulkKeywords = useCallback(async (mode: 'add' | 'remove') => {
    const { request, isCurrent } = captureOperation()
    if (!isCurrent()) return
    const requestedKeywords = bulkKeywordsDraft
      .split(',')
      .map((keyword) => keyword.trim())
      .filter((keyword, index, all) => keyword.length > 0 && all.indexOf(keyword) === index)

    if (requestedKeywords.length === 0) {
      message.warning(
        t('review:mediaPage.bulkAddKeywordsMissing', {
          defaultValue: 'Enter at least one keyword.'
        })
      )
      return
    }

    if (bulkSelectedMediaItems.length === 0) {
      message.warning(
        t('review:mediaPage.bulkAddKeywordsNoMedia', {
          defaultValue: 'Select at least one media item to tag.'
        })
      )
      return
    }

    let updatedCount = 0
    let failedCount = 0
    const updatedKeywordMap = new Map<string, string[]>()

    for (const item of bulkSelectedMediaItems) {
      if (!isCurrent()) return
      const currentItem = selectedMetadata.current.get(mediaResultKey(item)) || item
      try {
        const updated = await request<{ keywords: string[] }>({
          path: `/api/v1/media/${item.id}/keywords` as any,
          method: 'PATCH' as any,
          headers: { 'Content-Type': 'application/json' },
          body: { keywords: requestedKeywords, mode }
        })
        if (!Array.isArray(updated?.keywords) || !updated.keywords.every(keyword => typeof keyword === 'string')) {
          throw new Error('Invalid media keyword confirmation')
        }
        selectedMetadata.current.set(mediaResultKey(item), { ...currentItem, keywords: updated.keywords })
        setMetadataRevision(previous => previous + 1)
        updatedKeywordMap.set(String(item.id), updated.keywords)
        updatedCount += 1
      } catch {
        if (!isCurrent()) return
        failedCount += 1
      }
    }

    if (updatedKeywordMap.size > 0) {
      setSelected((prev) => {
        if (!prev || prev.kind !== 'media') return prev
        const nextKeywords = updatedKeywordMap.get(String(prev.id))
        if (!nextKeywords) return prev
        return { ...prev, keywords: nextKeywords }
      })
      await refetch()
      if (!isCurrent()) return
    }

    if (failedCount > 0) {
      message.warning(
        t('review:mediaPage.bulkAddKeywordsPartial', {
          defaultValue: 'Updated {{updated}} item(s), {{failed}} failed.',
          updated: updatedCount,
          failed: failedCount
        })
      )
    } else {
      message.success(
        t('review:mediaPage.bulkAddKeywordsSuccess', {
          defaultValue: 'Updated keywords for {{count}} item(s).',
          count: updatedCount
        })
      )
    }

    if (bulkSelectedNoteCount > 0) {
      message.warning(
        t('review:mediaPage.bulkAddKeywordsSkippedNotes', {
          defaultValue: 'Skipped {{count}} note item(s).',
          count: bulkSelectedNoteCount
        })
      )
    }
  }, [
    captureOperation,
    bulkKeywordsDraft,
    bulkSelectedMediaItems,
    bulkSelectedNoteCount,
    message,
    refetch,
    setSelected,
    t
  ])

  const handleBulkAddKeywords = useCallback(() => handleBulkKeywords('add'), [handleBulkKeywords])
  const handleBulkRemoveKeywords = useCallback(() => handleBulkKeywords('remove'), [handleBulkKeywords])

  const handleBulkDelete = useCallback(async (): Promise<MediaBulkTrashRecovery | void> => {
    const { request, isCurrent } = captureOperation()
    if (!isCurrent()) return
    if (bulkSelectedItems.length === 0) {
      message.warning(
        t('review:mediaPage.bulkDeleteNothingSelected', {
          defaultValue: 'Select items to delete.'
        })
      )
      return
    }

    const parseVersion = (value: unknown): number | null => {
      if (typeof value === 'number' && Number.isFinite(value)) return value
      if (typeof value === 'string') {
        const trimmed = value.trim()
        if (/^\d+$/.test(trimmed)) return Number.parseInt(trimmed, 10)
      }
      return null
    }

    let deletedCount = 0
    let failedCount = 0
    const deletedIdSet = new Set<string>()
    const deletedNoteVersions = new Map<string, number>()
    let deletedMediaCount = 0

    for (const item of bulkSelectedItems) {
      if (!isCurrent()) return
      try {
        if (item.kind === 'note') {
          const latest = await request<any>({
            path: `/api/v1/notes/${item.id}` as any,
            method: 'GET' as any
          })
          const expectedVersion =
            parseVersion(latest?.version) ?? parseVersion(latest?.metadata?.version)
          if (expectedVersion == null) {
            throw new Error('Missing expected version')
          }
          await request({
            path: `/api/v1/notes/${item.id}` as any,
            method: 'DELETE' as any,
            headers: { 'expected-version': String(expectedVersion) }
          })
          deletedNoteVersions.set(String(item.id), expectedVersion + 1)
        } else {
          await request({
            path: `/api/v1/media/${item.id}` as any,
            method: 'DELETE' as any
          })
        }
        if (item.kind === 'media') deletedMediaCount += 1
        deletedIdSet.add(mediaResultKey(item))
        deletedCount += 1
      } catch {
        if (!isCurrent()) return
        failedCount += 1
      }
    }

    if (deletedIdSet.size > 0) {
      setFavorites((prev: string[] | undefined) =>
        (prev || []).filter((favoriteId) => !deletedIdSet.has(`media:${favoriteId}`))
      )
      setSelected((prev) => {
        if (!prev) return prev
        if (!deletedIdSet.has(mediaResultKey(prev))) return prev
        return null
      })
      setBulkSelectedIds((prev) => prev.filter((id) => !deletedIdSet.has(id)))
      setSelectedContent('')
      setSelectedDetail(null)
      setLastFetchedId(null)
      await refetch()
      if (!isCurrent()) return
      void refreshLibraryStorageUsage()
    }

    let restoring = false
    const recovery: MediaBulkTrashRecovery = {
      mediaCount: deletedMediaCount,
      noteCount: deletedNoteVersions.size,
      restoreNotes: async () => {
        if (!isCurrent() || restoring) return deletedNoteVersions.size
        restoring = true
        try {
          for (const [id, version] of deletedNoteVersions) {
            if (!isCurrent()) return deletedNoteVersions.size
            try {
              await restoreDeletedNote(request, id, version)
              deletedNoteVersions.delete(id)
            } catch {
              if (!isCurrent()) return deletedNoteVersions.size
            }
          }
          await refetch()
          if (isCurrent() && deletedNoteVersions.size > 0) {
            message.warning(t('review:mediaPage.noteRestorePartial', {
              defaultValue: '{{count}} notes could not be restored. Try again.', count: deletedNoteVersions.size
            }))
          }
          return deletedNoteVersions.size
        } finally {
          restoring = false
        }
      }
    }

    if (failedCount > 0) {
      message.warning(
        t('review:mediaPage.bulkDeletePartial', {
          defaultValue: 'Moved {{deleted}} item(s) to trash, {{failed}} failed.',
          deleted: deletedCount,
          failed: failedCount
        })
      )
      return recovery
    }

    message.success(
      t('review:mediaPage.bulkDeleteSuccess', {
        defaultValue: 'Moved {{count}} item(s) to trash.',
        count: deletedCount
      })
    )
    return recovery
  }, [
    captureOperation,
    bulkSelectedItems,
    message,
    refetch,
    refreshLibraryStorageUsage,
    setFavorites,
    setLastFetchedId,
    setSelected,
    setSelectedContent,
    setSelectedDetail,
    setBulkSelectedIds,
    t
  ])

  const handleBulkExport = useCallback(() => {
    if (!isOwnerCurrent()) return
    if (bulkSelectedItems.length === 0) {
      message.warning(
        t('review:mediaPage.bulkExportNothingSelected', {
          defaultValue: 'Select items to export.'
        })
      )
      return
    }

    const exportPayload = {
      exported_at: new Date().toISOString(),
      items: bulkSelectedItems.map((item) => ({
        id: item.id,
        kind: item.kind,
        title: item.title || `${item.kind} ${item.id}`,
        snippet: item.snippet || '',
        keywords: Array.isArray(item.keywords) ? item.keywords : [],
        type: item.meta?.type || null,
        source: item.meta?.source || null
      }))
    }

    let fileContent = ''
    let extension = 'json'
    let mimeType = 'application/json'

    if (bulkExportFormat === 'markdown') {
      extension = 'md'
      mimeType = 'text/markdown'
      const lines: string[] = ['# Media Bulk Export', '']
      for (const item of exportPayload.items) {
        lines.push(`## ${item.title}`)
        lines.push(`- ID: ${item.id}`)
        lines.push(`- Kind: ${item.kind}`)
        if (item.type) lines.push(`- Type: ${item.type}`)
        if (item.source) lines.push(`- Source: ${item.source}`)
        if (item.keywords.length > 0) {
          lines.push(`- Keywords: ${item.keywords.join(', ')}`)
        }
        if (item.snippet) {
          lines.push('', item.snippet)
        }
        lines.push('')
      }
      fileContent = lines.join('\n')
    } else if (bulkExportFormat === 'text') {
      extension = 'txt'
      mimeType = 'text/plain'
      const lines: string[] = []
      for (const item of exportPayload.items) {
        lines.push(`${item.title} [${item.kind} #${item.id}]`)
        if (item.type) lines.push(`Type: ${item.type}`)
        if (item.source) lines.push(`Source: ${item.source}`)
        if (item.keywords.length > 0) lines.push(`Keywords: ${item.keywords.join(', ')}`)
        if (item.snippet) lines.push(`Snippet: ${item.snippet}`)
        lines.push('')
      }
      fileContent = lines.join('\n')
    } else {
      fileContent = JSON.stringify(exportPayload, null, 2)
    }

    const blob = new Blob([fileContent], { type: mimeType })
    downloadBlob(blob, `media-bulk-export-${Date.now()}.${extension}`)
    message.success(
      t('review:mediaPage.bulkExportReady', {
        defaultValue: 'Bulk export ready.'
      })
    )
  }, [bulkExportFormat, bulkSelectedItems, isOwnerCurrent, message, t])

  const saveCollections = useCallback(async (next: React.SetStateAction<MediaCollectionRecord[]>) => {
    if (!isOwnerCurrent() || !collectionsReady) return false
    try {
      await setMediaCollections(next)
      return isOwnerCurrent()
    } catch {
      if (isOwnerCurrent()) message.error(t('review:mediaPage.collectionSaveFailed', { defaultValue: 'Could not save collections. Please try again.' }))
      return false
    }
  }, [collectionsReady, isOwnerCurrent, message, setMediaCollections, t])

  const handleSaveCollection = useCallback(async (id: string | null, name: string, description: string) => {
    if (!isOwnerCurrent()) return null
    name = name.trim()
    description = description.trim()
    if (!name || name.length > 120 || description.length > 2000 ||
        mediaCollections.some(row => row.id !== id && row.name.toLowerCase() === name.toLowerCase()) ||
        (id && !mediaCollections.some(row => row.id === id))) {
      message.warning(t('review:mediaPage.collectionInvalidName', { defaultValue: 'Use a unique collection name (1–120 characters) and a description up to 2000 characters.' }))
      return null
    }
    if (collectionsSource === 'server') {
      const { request, isCurrent } = captureOperation()
      if (!isCurrent()) return null
      try {
        const saved = id
          ? await request<any>({
              path: mediaCollectionPath(id),
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: { name, description }
            })
          : await request<any>({
              path: MEDIA_COLLECTIONS_PATH,
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: { name, description, kind: 'media' }
            })
        if (!isCurrent()) return null
        const normalized = normalizeServerCollectionRecord(saved)
        if (!normalized) return null
        setServerMediaCollections((rows) => {
          const current = rows || []
          return id
            ? current.map((row) => (row.id === id ? { ...row, ...normalized, itemIds: row.itemIds, serverItemIdsByMemberKey: row.serverItemIdsByMemberKey } : row))
            : [...current, normalized]
        })
        setActiveCollectionId(normalized.id)
        return normalized.id
      } catch {
        if (isCurrent()) {
          message.error(t('review:mediaPage.collectionSaveFailed', { defaultValue: 'Could not save collections. Please try again.' }))
        }
        return null
      }
    }
    const now = new Date().toISOString()
    const collectionId = id || crypto.randomUUID()
    if (!await saveCollections(rows => id
      ? rows.map(row => row.id === id ? { ...row, name, description, updatedAt: now } : row)
      : [...rows, { id: collectionId, name, description, itemIds: [], createdAt: now, updatedAt: now }])) return null
    setActiveCollectionId(collectionId)
    return collectionId
  }, [captureOperation, collectionsSource, isOwnerCurrent, mediaCollections, message, saveCollections, t])

  const handleRemoveCollectionMember = useCallback(async (id: string, memberId: string) => {
    if (collectionsSource === 'server') {
      const { request, isCurrent } = captureOperation()
      if (!isCurrent()) return false
      const target = mediaCollections.find((row) => row.id === id)
      const serverItemId = target?.serverItemIdsByMemberKey?.[memberId]
      if (!serverItemId) {
        setServerMediaCollections((rows) =>
          (rows || []).map((row) =>
            row.id === id
              ? { ...row, itemIds: row.itemIds.filter((value) => value !== memberId) }
              : row
          )
        )
        return true
      }
      try {
        await request({
          path: mediaCollectionItemPath(id, serverItemId),
          method: 'DELETE'
        })
        if (!isCurrent()) return false
        setServerMediaCollections((rows) =>
          (rows || []).map((row) => {
            if (row.id !== id) return row
            const nextMap = { ...(row.serverItemIdsByMemberKey || {}) }
            delete nextMap[memberId]
            return {
              ...row,
              itemIds: row.itemIds.filter((value) => value !== memberId),
              serverItemIdsByMemberKey: nextMap,
              updatedAt: new Date().toISOString()
            }
          })
        )
        return true
      } catch {
        if (isCurrent()) {
          message.error(t('review:mediaPage.collectionSaveFailed', { defaultValue: 'Could not save collections. Please try again.' }))
        }
        return false
      }
    }
    return saveCollections(rows => rows.map(row => row.id === id
      ? { ...row, itemIds: row.itemIds.filter(value => value !== memberId), updatedAt: new Date().toISOString() } : row))
  }, [captureOperation, collectionsSource, mediaCollections, message, saveCollections, t])

  const handleDeleteCollection = useCallback(async (id: string) => {
    if (collectionsSource === 'server') {
      const { request, isCurrent } = captureOperation()
      if (!isCurrent()) return false
      try {
        await request({
          path: mediaCollectionPath(id),
          method: 'DELETE'
        })
        if (!isCurrent()) return false
        setServerMediaCollections((rows) => (rows || []).filter((row) => row.id !== id))
        if (activeCollectionId === id) setActiveCollectionId(null)
        return true
      } catch {
        if (isCurrent()) {
          message.error(t('review:mediaPage.collectionSaveFailed', { defaultValue: 'Could not save collections. Please try again.' }))
        }
        return false
      }
    }
    const saved = await saveCollections(rows => rows.filter(row => row.id !== id))
    if (saved && activeCollectionId === id) setActiveCollectionId(null)
    return saved
  }, [activeCollectionId, captureOperation, collectionsSource, message, saveCollections, t])

  const handleImportLocalCollectionsToServer = useCallback(async () => {
    if (collectionsSource !== 'server' || legacyLocalCollections.length === 0 || importingLocalCollections) {
      return 0
    }
    const { request, isCurrent } = captureOperation()
    if (!isCurrent()) return 0
    setImportingLocalCollections(true)
    let importedCount = 0
    let migratedMediaItemCount = 0
    let failedCollectionCount = 0
    let failedItemCount = 0
    let skippedNonMediaCount = 0
    const remainingLocalCollections: MediaCollectionRecord[] = []
    try {
      for (const localCol of legacyLocalCollections) {
        if (!isCurrent()) return importedCount
        const existing = (serverMediaCollections || []).find(
          (row) => row.name.toLowerCase() === localCol.name.toLowerCase()
        )
        const hasImportableMedia = localCol.itemIds.some((memberId) => {
          if (memberId.startsWith('note:')) return false
          const mediaId = Number(memberId.replace(/^media:/, ''))
          return Number.isFinite(mediaId) && mediaId > 0
        })
        if (!hasImportableMedia && localCol.itemIds.length > 0) {
          const noteMembers = localCol.itemIds.filter((memberId) => memberId.startsWith('note:'))
          if (noteMembers.length > 0) {
            skippedNonMediaCount += noteMembers.length
            remainingLocalCollections.push({
              ...localCol,
              itemIds: noteMembers
            })
            continue
          }
        }
        let targetId = existing?.id
        if (!targetId) {
          try {
            const created = await request<any>({
              path: MEDIA_COLLECTIONS_PATH,
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: {
                name: localCol.name,
                description: localCol.description || '',
                kind: 'media'
              }
            })
            if (!isCurrent()) return importedCount
            const normalized = normalizeServerCollectionRecord(created)
            targetId = normalized?.id
          } catch {
            if (!isCurrent()) return importedCount
            failedCollectionCount += 1
            remainingLocalCollections.push(localCol)
            continue
          }
        }
        if (!targetId) {
          failedCollectionCount += 1
          remainingLocalCollections.push(localCol)
          continue
        }
        const existingMembers = new Set(existing?.itemIds || [])
        const unmigratedMemberIds: string[] = []
        for (const memberId of localCol.itemIds) {
          if (!isCurrent()) return importedCount
          if (memberId.startsWith('note:')) {
            skippedNonMediaCount += 1
            unmigratedMemberIds.push(memberId)
            continue
          }
          const mediaId = Number(memberId.replace(/^media:/, ''))
          if (!Number.isFinite(mediaId) || mediaId <= 0) continue
          const canonicalKey = `media:${Math.trunc(mediaId)}`
          if (existingMembers.has(canonicalKey)) continue
          const knownItem =
            selectedMetadata.current.get(canonicalKey) ||
            displayResults.find((row) => mediaResultKey(row) === canonicalKey) ||
            null
          try {
            await request({
              path: mediaCollectionItemsPath(targetId),
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: buildCollectionItemCreateBody(mediaId, knownItem)
            })
            existingMembers.add(canonicalKey)
            migratedMediaItemCount += 1
          } catch (error) {
            if (!isCurrent()) return importedCount
            if (getErrorStatusCode(error) === 409) {
              existingMembers.add(canonicalKey)
              migratedMediaItemCount += 1
              continue
            }
            failedItemCount += 1
            unmigratedMemberIds.push(memberId)
          }
        }
        if (unmigratedMemberIds.length > 0) {
          remainingLocalCollections.push({
            ...localCol,
            itemIds: unmigratedMemberIds
          })
        } else {
          importedCount += 1
        }
      }
      if (!isCurrent()) return importedCount
      await setLocalMediaCollections(remainingLocalCollections)
      await refreshServerCollections()
      if (failedCollectionCount > 0 || failedItemCount > 0) {
        message.warning(
          t('review:mediaPage.collectionsImportPartial', {
            defaultValue:
              'Imported {{imported}} collection(s); {{failed}} item(s) could not be imported and were preserved locally.',
            imported: importedCount,
            failed: failedItemCount + failedCollectionCount
          })
        )
      } else if (skippedNonMediaCount > 0) {
        if (importedCount === 0 && migratedMediaItemCount === 0) {
          message.warning(
            t('review:mediaPage.collectionsImportNotesOnly', {
              defaultValue:
                'No media items were imported; {{skipped}} note item(s) cannot be stored in server media collections and were kept locally.',
              skipped: skippedNonMediaCount
            })
          )
        } else {
          const notify = message.info ?? message.warning
          notify(
            t('review:mediaPage.collectionsImportSkippedNotes', {
              defaultValue:
                'Imported {{imported}} collection(s) ({{items}} media item(s)); {{skipped}} note item(s) were kept locally.',
              imported: importedCount,
              items: migratedMediaItemCount,
              skipped: skippedNonMediaCount
            })
          )
        }
      } else {
        message.success(
          t('review:mediaPage.collectionsImported', {
            defaultValue: 'Imported {{count}} local collection(s) to server.',
            count: importedCount
          })
        )
      }
      return importedCount
    } catch {
      if (isCurrent()) {
        message.error(
          t('review:mediaPage.collectionsImportFailed', {
            defaultValue: 'Could not import all local collections. Please try again.'
          })
        )
      }
      return importedCount
    } finally {
      setImportingLocalCollections(false)
    }
  }, [
    captureOperation,
    collectionsSource,
    displayResults,
    importingLocalCollections,
    legacyLocalCollections,
    message,
    refreshServerCollections,
    serverMediaCollections,
    setLocalMediaCollections,
    t
  ])

  const checkCollectionMembers = useCallback(async (ids: string[]) => {
    const { request, isCurrent } = captureOperation()
    const result = await Promise.all(ids.map(async id => {
      if (!isCurrent()) return { id, available: false }
      const note = id.startsWith('note:')
      const sourceId = id.replace(/^(media|note):/, '')
      try {
        const detail = await request<{ is_deleted?: boolean; deleted?: boolean; deleted_at?: string | null; title?: string; source?: { title?: string } }>({ path: `/api/v1/${note ? 'notes' : 'media'}/${encodeURIComponent(sourceId)}` as `/${string}`, method: 'GET' })
        const available = !!detail && !detail.is_deleted && !detail.deleted && !detail.deleted_at
        return { id, available, ...(available && (detail.title || detail.source?.title) ? { title: String(detail.title || detail.source.title) } : {}) }
      } catch {
        return { id, available: false }
      }
    }))
    return isCurrent() ? result : null
  }, [captureOperation])

  const handleCheckCollection = useCallback(async (id: string) => {
    if (!isOwnerCurrent()) return null
    const row = mediaCollections.find(row => row.id === id)
    return row ? checkCollectionMembers(row.itemIds) : null
  }, [checkCollectionMembers, isOwnerCurrent, mediaCollections])

  const handleAddSelectionToCollection = useCallback(async () => {
    if (!isOwnerCurrent() || !collectionsReady || collectionAddPending.current) return
    collectionAddPending.current = true
    try {
    if (!bulkSelectedItems.length) {
      message.warning(t('review:mediaPage.collectionRequiresSelection', { defaultValue: 'Select at least one item first.' }))
      return
    }
    const name = collectionDraftName.trim() || activeCollection?.name || ''
    if (!name || name.length > 120) {
      message.warning(t('review:mediaPage.collectionNameRequired', { defaultValue: 'Enter a collection name (1–120 characters).' }))
      return
    }
    const existing = mediaCollections.find(row => row.name.toLowerCase() === name.toLowerCase())
    const checked = await checkCollectionMembers(bulkSelectedItems.map(mediaResultKey))
    if (!checked) return
    const selectedItemIds = checked.filter(row => row.available).map(row => row.id)
    const failed = checked.filter(row => !row.available).map(row => row.id)
    if (failed.length) message.warning(t('review:mediaPage.collectionPartialAdd', { defaultValue: 'Not added (unavailable or inaccessible): {{ids}}', ids: failed.join(', ') }))
    if (!selectedItemIds.length) return
    if (collectionsSource === 'server') {
      const { request, isCurrent } = captureOperation()
      if (!isCurrent()) return
      let targetId = existing?.id
      if (!targetId) {
        try {
          const created = await request<any>({
            path: MEDIA_COLLECTIONS_PATH,
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: { name, description: '', kind: 'media' }
          })
          if (!isCurrent()) return
          targetId = normalizeServerCollectionRecord(created)?.id
        } catch {
          if (isCurrent()) {
            message.error(
              t('review:mediaPage.collectionSaveFailed', {
                defaultValue: 'Could not save collections. Please try again.'
              })
            )
          }
          return
        }
      }
      if (!targetId) return
      const existingMembers = new Set(existing?.itemIds || [])
      const selectedByKey = new Map(
        bulkSelectedItems.map((item) => [mediaResultKey(item), item])
      )
      let addedCount = 0
      const failedMemberKeys: string[] = []
      for (const memberKey of selectedItemIds) {
        if (!isCurrent()) return
        if (memberKey.startsWith('note:')) continue
        const mediaId = Number(memberKey.replace(/^media:/, ''))
        if (!Number.isFinite(mediaId) || mediaId <= 0) continue
        const canonicalKey = `media:${Math.trunc(mediaId)}`
        if (existingMembers.has(canonicalKey)) {
          addedCount += 1
          continue
        }
        const item =
          selectedByKey.get(canonicalKey) ||
          selectedMetadata.current.get(canonicalKey) ||
          null
        try {
          await request({
            path: mediaCollectionItemsPath(targetId),
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: buildCollectionItemCreateBody(mediaId, item)
          })
          existingMembers.add(canonicalKey)
          addedCount += 1
        } catch (error) {
          if (!isCurrent()) return
          if (getErrorStatusCode(error) === 409) {
            existingMembers.add(canonicalKey)
            addedCount += 1
            continue
          }
          failedMemberKeys.push(memberKey)
        }
      }
      if (!isCurrent()) return
      if (addedCount > 0 || !existing) {
        await refreshServerCollections()
      }
      if (failedMemberKeys.length > 0 && addedCount === 0) {
        message.error(
          t('review:mediaPage.collectionSaveFailed', {
            defaultValue: 'Could not save collections. Please try again.'
          })
        )
        return
      }
      setActiveCollectionId(targetId)
      setCollectionDraftName('')
      if (failedMemberKeys.length > 0) {
        message.warning(
          t('review:mediaPage.collectionPartialAdd', {
            defaultValue: 'Not added (unavailable or inaccessible): {{ids}}',
            ids: failedMemberKeys.join(', ')
          })
        )
      } else {
        message.success(
          t('review:mediaPage.collectionSaved', {
            defaultValue: 'Saved selection to collection.'
          })
        )
      }
      return
    }
    const now = new Date().toISOString()
    let id = existing?.id || crypto.randomUUID()
    if (!await saveCollections(rows => {
      const destination = existing ? rows.find(row => row.id === existing.id)
        : rows.find(row => row.name.toLowerCase() === name.toLowerCase())
      if (existing && !destination) throw new Error('Collection was removed during member checks')
      if (destination) {
        id = destination.id
        return rows.map(row => row.id === id ? { ...row, itemIds: Array.from(new Set([...row.itemIds, ...selectedItemIds])), updatedAt: now } : row)
      }
      return [...rows, { id, name, description: '', itemIds: Array.from(new Set(selectedItemIds)), createdAt: now, updatedAt: now }]
    })) return
    setActiveCollectionId(id)
    setCollectionDraftName('')
    message.success(t('review:mediaPage.collectionSaved', { defaultValue: 'Saved selection to collection.' }))
    } finally { collectionAddPending.current = false }
  }, [activeCollection?.name, bulkSelectedItems, captureOperation, checkCollectionMembers, collectionDraftName, collectionsReady, collectionsSource, isOwnerCurrent, mediaCollections, message, refreshServerCollections, saveCollections, t])

  const handleBulkGenerateEmbeddings = useCallback(async () => {
    const { isCurrent } = captureOperation()
    if (!isCurrent()) return
    const mediaIds = bulkSelectedMediaItems
      .map((item) => Number(item.id))
      .filter((id) => Number.isFinite(id) && id > 0)
      .map((id) => Math.trunc(id))
    if (mediaIds.length === 0) {
      message.warning(
        t('review:mediaPage.bulkEmbedNoMedia', {
          defaultValue: 'Select at least one media item to generate embeddings.'
        })
      )
      return
    }
    try {
      const res = await tldwClient.batchGenerateMediaEmbeddings(mediaIds)
      if (!isCurrent()) return
      const submitted = res?.submitted ?? mediaIds.length
      message.success(
        t('review:mediaPage.bulkEmbedSuccess', {
          defaultValue: 'Queued embeddings for {{count}} item(s).',
          count: submitted
        })
      )
    } catch (err: any) {
      if (!isCurrent()) return
      message.error(
        err?.message ||
          t('review:mediaPage.bulkEmbedFailed', {
            defaultValue: 'Failed to queue embeddings.'
          })
      )
    }
  }, [bulkSelectedMediaItems, captureOperation, message, t])

  const handleBulkReprocess = useCallback(async () => {
    const { isCurrent } = captureOperation()
    if (!isCurrent()) return
    const mediaIds = bulkSelectedMediaItems
      .map((item) => Number(item.id))
      .filter((id) => Number.isFinite(id) && id > 0)
      .map((id) => Math.trunc(id))
    if (mediaIds.length === 0) {
      message.warning(
        t('review:mediaPage.bulkReprocessNoMedia', {
          defaultValue: 'Select at least one media item to reprocess.'
        })
      )
      return
    }
    let succeeded = 0
    let failed = 0
    for (const mediaId of mediaIds) {
      if (!isCurrent()) return
      try {
        await tldwClient.reprocessMedia(mediaId)
        succeeded += 1
      } catch {
        failed += 1
      }
    }
    if (!isCurrent()) return
    if (failed > 0) {
      message.warning(
        t('review:mediaPage.bulkReprocessPartial', {
          defaultValue: 'Reprocessed {{succeeded}} item(s), {{failed}} failed.',
          succeeded,
          failed
        })
      )
    } else {
      message.success(
        t('review:mediaPage.bulkReprocessSuccess', {
          defaultValue: 'Queued reprocessing for {{count}} item(s).',
          count: succeeded
        })
      )
    }
    void refetch()
  }, [bulkSelectedMediaItems, captureOperation, message, refetch, t])

  const handleOpenSelectionInMultiReview = useCallback(
    async (items = bulkSelectedMediaItems) => {
      const { isCurrent, authorityKey: capturedAuthority } = captureOperation()
      if (!isCurrent()) return
      if (items.length === 0) {
        message.warning(
          t("review:mediaPage.bulkOpenInMultiReviewNone", {
            defaultValue: "Select items to open in multi-review."
          })
        )
        return
      }
      const mediaIds = items
        .filter((item) => item.kind === "media")
        .map((item) => String(item.id))
      if (!mediaIds.length) return
      try {
        await setSetting(MEDIA_REVIEW_SELECTION_SNAPSHOT_SETTING, {
          version: 1,
          authorityKey: capturedAuthority!,
          selectedIds: mediaIds
        })
        if (!isCurrent()) return
        // The owned snapshot is authoritative; legacy mirrors are best-effort.
        await setSetting(MEDIA_REVIEW_SELECTION_SETTING, mediaIds).catch(() => {
          console.warn("Could not update a legacy Media review setting.")
        })
        if (!isCurrent()) return
        await setSetting(LAST_MEDIA_ID_SETTING, String(mediaIds[0])).catch(() => {
          console.warn("Could not update a legacy Media review setting.")
        })
        if (!isCurrent()) return
        openCompareView()
      } catch {
        if (!isCurrent()) return
        message.error(
          t("review:mediaPage.reviewSelectionSaveFailed", {
            defaultValue:
              "Could not save the selection for Review. Please try again."
          })
        )
      }
    },
    [bulkSelectedMediaItems, captureOperation, message, openCompareView, t]
  )

  const handleOpenCollectionInMultiReview = useCallback(async () => {
    const { isCurrent, authorityKey: capturedAuthority } = captureOperation()
    if (!isCurrent()) return
    if (!activeCollection || activeCollection.itemIds.length === 0) {
      message.warning(
        t("review:mediaPage.collectionEmpty", {
          defaultValue: "No items in this collection."
        })
      )
      return
    }
    const collectionIds = activeCollection.itemIds
      .filter((id) => !id.startsWith("note:"))
      .map((id) => id.replace(/^media:/, ""))
    if (!collectionIds.length) return
    try {
      await setSetting(MEDIA_REVIEW_SELECTION_SNAPSHOT_SETTING, {
        version: 1,
        authorityKey: capturedAuthority!,
        selectedIds: collectionIds
      })
      if (!isCurrent()) return
      // The owned snapshot is authoritative; legacy mirrors are best-effort.
      await setSetting(MEDIA_REVIEW_SELECTION_SETTING, collectionIds).catch(
        () => {
          console.warn("Could not update a legacy Media review setting.")
        }
      )
      if (!isCurrent()) return
      await setSetting(LAST_MEDIA_ID_SETTING, String(collectionIds[0])).catch(
        () => {
          console.warn("Could not update a legacy Media review setting.")
        }
      )
      if (!isCurrent()) return
      openCompareView()
    } catch {
      if (!isCurrent()) return
      message.error(
        t("review:mediaPage.reviewSelectionSaveFailed", {
          defaultValue:
            "Could not save the selection for Review. Please try again."
        })
      )
    }
  }, [activeCollection, captureOperation, message, openCompareView, t])

  const handleDeleteItem = useCallback(
    async (item: MediaResultItem, detail: any | null) => {
      const { request, isCurrent } = captureOperation()
      if (!isCurrent()) return
      const id = item.id
      const idStr = String(id)
      const wasFavorite = favoritesSet.has(idStr)
      const itemTitle =
        item.title ||
        `${t('review:mediaPage.media', { defaultValue: 'Media' })} ${idStr}`

      const parseVersionCandidate = (value: unknown): number | null => {
        if (typeof value === 'number' && Number.isFinite(value)) return value
        if (typeof value === 'string') {
          const trimmed = value.trim()
          if (/^\d+$/.test(trimmed)) return Number.parseInt(trimmed, 10)
        }
        return null
      }

      let deletedAtVersion: number | null = null

      try {
        if (item.kind === 'note') {
          let expectedVersion: number | null = null
          const versionCandidates = [
            detail?.version,
            detail?.metadata?.version,
            item.raw?.version,
            item.raw?.metadata?.version
          ]
          for (const candidate of versionCandidates) {
            const parsed = parseVersionCandidate(candidate)
            if (parsed != null) {
              expectedVersion = parsed
              break
            }
          }
          if (expectedVersion == null) {
            try {
              const latest = await request<any>({
                path: `/api/v1/notes/${id}` as any,
                method: 'GET' as any
              })
              expectedVersion =
                parseVersionCandidate(latest?.version) ??
                parseVersionCandidate(latest?.metadata?.version)
            } catch {
              throw new Error(
                t('review:mediaPage.noteDeleteNeedsReload', {
                  defaultValue: 'Unable to delete note. Reload and try again.'
                })
              )
            }
          }
          if (expectedVersion == null) {
            throw new Error(
              t('review:mediaPage.noteDeleteNeedsReload', {
                defaultValue: 'Unable to delete note. Reload and try again.'
              })
            )
          }
          await request({
            path: `/api/v1/notes/${id}` as any,
            method: 'DELETE' as any,
            headers: { 'expected-version': String(expectedVersion) }
          })
          deletedAtVersion = expectedVersion + 1
        } else {
          await request({
            path: `/api/v1/media/${id}` as any,
            method: 'DELETE' as any
          })
        }
      } catch (err) {
        if (!isCurrent()) return
        const status = err && typeof err === 'object' && 'status' in err
          ? (err as { status?: number }).status
          : undefined
        const msg = err && typeof err === 'object' && 'message' in err
          ? String((err as { message?: unknown }).message || '')
          : ''
        if (
          item.kind === 'note' &&
          (status === 409 ||
            msg.toLowerCase().includes('expected-version') ||
            msg.toLowerCase().includes('version'))
        ) {
          throw new Error(
            t('review:mediaPage.noteDeleteNeedsReload', {
              defaultValue: 'Unable to delete note. Reload and try again.'
            })
          )
        }
        throw err
      }

      setFavorites((prev: string[] | undefined) =>
        (prev || []).filter((fav) => fav !== idStr)
      )

      await clearSetting(LAST_MEDIA_ID_SETTING)
      if (!isCurrent()) return

      const remainingResults = displayResults.filter(
        (r) => mediaResultKey(r) !== mediaResultKey(item)
      )
      if (remainingResults.length > 0) {
        const currentIndex = displayResults.findIndex(
          (r) => mediaResultKey(r) === mediaResultKey(item)
        )
        const nextIndex =
          currentIndex >= 0
            ? Math.min(currentIndex, remainingResults.length - 1)
            : 0
        setSelected(remainingResults[nextIndex])
      } else {
        setSelected(null)
        setSelectedContent('')
        setSelectedDetail(null)
        setLastFetchedId(null)
      }

      void refetch()
      void refreshLibraryStorageUsage()

      showUndoNotification({
        title: t('review:mediaPage.itemMovedToTrash', {
          defaultValue: 'Moved to trash'
        }),
        description: t('review:mediaPage.itemMovedToTrashDesc', {
          defaultValue: '"{{title}}" moved to trash.',
          title: itemTitle
        }),
        onUndo: async () => {
          if (!isCurrent()) return
          if (item.kind === 'note') {
            if (deletedAtVersion != null) {
              await restoreDeletedNote(request, idStr, deletedAtVersion)
            }
          } else {
            await request({
              path: `/api/v1/media/${id}/restore` as any,
              method: 'POST' as any
            })
          }
          if (wasFavorite) {
            setFavorites((prev: string[] | undefined) => {
              const next = new Set(prev || [])
              next.add(idStr)
              return Array.from(next)
            })
          }
          const refreshed = await refetch()
          if (!isCurrent()) return
          void refreshLibraryStorageUsage()
          const restoredItem = refreshed.data?.find(
            (r: MediaResultItem) => String(r.id) === idStr
          )
          if (restoredItem) {
            setSelected((prev) => {
              const prevId = prev?.id != null ? String(prev.id) : null
              if (!prevId || prevId === idStr) return restoredItem
              return prev
            })
          }
        }
      })
    },
    [
      captureOperation,
      displayResults,
      favoritesSet,
      refetch,
      refreshLibraryStorageUsage,
      setFavorites,
      setLastFetchedId,
      setSelected,
      setSelectedContent,
      setSelectedDetail,
      showUndoNotification,
      t
    ]
  )

  return {
    // Favorites
    favorites, setFavorites,
    favoritesSet,
    showFavoritesOnly, setShowFavoritesOnly,
    toggleFavorite,
    isFavorite,
    // Bulk selection
    bulkSelectionMode, setBulkSelectionMode,
    bulkSelectedIds, setBulkSelectedIds,
    bulkKeywordsDraft, setBulkKeywordsDraft,
    bulkExportFormat, setBulkExportFormat,
    bulkSelectedIdSet,
    bulkSelectedItems,
    bulkSelectedMediaItems,
    bulkSelectedNoteCount,
    // Collections
    mediaCollections, setMediaCollections,
    collectionsSource,
    serverCollectionsLoaded,
    serverCollectionsLoadFailed,
    legacyLocalCollections,
    importingLocalCollections,
    activeCollectionId, setActiveCollectionId,
    activeServerCollectionId,
    collectionDraftName, setCollectionDraftName,
    activeCollection,
    refreshServerCollections,
    // Storage
    libraryStorageUsage,
    refreshLibraryStorageUsage,
    // Reading progress
    readingProgressMap,
    // Actions
    handleToggleBulkSelectionMode,
    toggleBulkItemSelection,
    handleSelectAllVisibleItems,
    handleClearBulkSelection,
    handleBulkAddKeywords,
    handleBulkRemoveKeywords,
    handleBulkDelete,
    handleBulkExport,
    handleBulkGenerateEmbeddings,
    handleBulkReprocess,
    handleAddSelectionToCollection,
    handleImportLocalCollectionsToServer,
    handleSaveCollection, handleRemoveCollectionMember, handleDeleteCollection, handleCheckCollection,
    handleOpenSelectionInMultiReview,
    handleOpenCollectionInMultiReview,
    handleDeleteItem,
  }
}
