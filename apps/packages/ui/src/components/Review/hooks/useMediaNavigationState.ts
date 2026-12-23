import { useState, useCallback, useEffect, useMemo, useRef, type SetStateAction } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { bgRequest } from '@/services/background-proxy'
import { tldwClient } from '@/services/tldw/TldwApiClient'
import { clearSetting, getSetting, setSetting } from '@/services/settings/registry'
import {
  LAST_MEDIA_ID_SETTING,
} from '@/services/settings/ui-settings'
import {
  buildMediaPermalinkSearch,
  getMediaPermalinkIdFromSearch,
  normalizeMediaPermalinkId
} from '@/components/Review/mediaPermalink'
import type { MediaResultItem } from '@/components/Media/types'
import {
  useMediaRequestLifetime,
  deriveMediaMeta,
  extractKeywordsFromMedia,
  getErrorStatusCode,
  isMediaEndpointMissingError
} from './useMediaSearch'
import { MEDIA_STALE_CHECK_INTERVAL_MS } from '@/components/Review/ViewMediaPage'
import { shouldReportMediaDetailFetchError } from '@/components/Review/mediaDetailError'
import { extractMediaDetailContent } from '@/utils/media-detail-content'

export interface UseMediaNavigationStateDeps {
  t: (key: string, opts?: Record<string, any>) => string
  message: {
    error: (msg: string) => void
    warning: (msg: string) => void
    success: (msg: string) => void
  }
  displayResults: MediaResultItem[]
  refetch: () => Promise<any>
}

export function useMediaNavigationState(deps: UseMediaNavigationStateDeps) {
  const { t, message, displayResults, refetch } = deps
  const navigate = useNavigate()
  const location = useLocation()

  const [selected, setSelectedState] = useState<MediaResultItem | null>(null)
  const selectionRef = useRef(selected)
  selectionRef.current = selected
  const publishSelected = useCallback((value: SetStateAction<MediaResultItem | null>) => {
    const next = typeof value === 'function' ? value(selectionRef.current) : value
    selectionRef.current = next
    setSelectedState(next)
  }, [])
  const lifetime = useMediaRequestLifetime(() => {
    detailGeneration.current += 1
    pendingDetailRequestRef.current = null
    publishSelected(null)
    setSelectedContent('')
    setSelectedDetail(null)
    setDetailLoading(false)
    setDetailFetchError(null)
    setStaleSelectionNotice(null)
    setLastFetchedId(null)
    setPendingInitialMediaId(null)
    setPendingInitialMediaIdSource(null)
  })
  const detailGeneration = useRef(0)
  const [pendingInitialMediaId, setPendingInitialMediaIdState] = useState<string | null>(null)
  // The pending id as last set, ahead of the render that carries it. A render
  // at a higher priority (React Query's store updates) can re-run the pending
  // effect with an id a settled request has already cleared (#4271).
  const pendingInitialMediaIdRef = useRef(pendingInitialMediaId)
  const setPendingInitialMediaId = useCallback((value: SetStateAction<string | null>) => {
    const next = typeof value === 'function' ? value(pendingInitialMediaIdRef.current) : value
    pendingInitialMediaIdRef.current = next
    setPendingInitialMediaIdState(next)
  }, [])
  const [pendingInitialMediaIdSource, setPendingInitialMediaIdSource] = useState<
    'url' | 'setting' | null
  >(null)
  const [selectedContent, setSelectedContent] = useState<string>('')
  const [selectedDetail, setSelectedDetail] = useState<any>(null)
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailFetchError, setDetailFetchError] = useState<{
    mediaId: string | number
    message: string
    source?: 'url' | 'setting' | null
  } | null>(null)
  const [staleSelectionNotice, setStaleSelectionNotice] = useState<string | null>(null)
  const [lastFetchedId, setLastFetchedId] = useState<string | number | null>(null)
  const pendingDetailRequestRef = useRef<{
    mediaId: string
    promise: Promise<any>
  } | null>(null)
  const restoredInitialSettingRef = useRef(false)
  const [hydratedPermalinkId, setHydratedPermalinkId] = useState<string | null>(null)

  const permalinkMediaId = useMemo(
    () => getMediaPermalinkIdFromSearch(location.search),
    [location.search]
  )

  const permalinkIdRef = useRef(permalinkMediaId)
  permalinkIdRef.current = permalinkMediaId

  const setSelected = useCallback((value: SetStateAction<MediaResultItem | null>) => {
    if (lifetime.current.signal.aborted) return
    const current = selectionRef.current
    const next = typeof value === 'function' ? value(current) : value
    const metadataUpdate = typeof value === 'function' && (next === current ||
      (next && current && next.kind === current.kind && String(next.id) === String(current.id)))
    const sameTarget = next && current && next.kind === current.kind && String(next.id) === String(current.id) &&
      (permalinkIdRef.current == null || (next.kind === 'media' && permalinkIdRef.current === String(next.id)))
    const alreadyPending = next?.kind === 'media' && pendingDetailRequestRef.current?.mediaId === String(next.id) &&
      permalinkIdRef.current === String(next.id)
    if (metadataUpdate || sameTarget || alreadyPending) {
      if (!alreadyPending) publishSelected(next)
      return
    }
    detailGeneration.current += 1
    pendingDetailRequestRef.current = null
    setPendingInitialMediaId(null)
    setPendingInitialMediaIdSource(null)
    setDetailFetchError(null)
    setDetailLoading(false)
    publishSelected(next)
  }, [lifetime, publishSelected])

  // Read hydration and pending selection from the same render, including during layout updates.
  const permalinkNeedsHydration =
    permalinkMediaId != null && hydratedPermalinkId !== permalinkMediaId

  const selectedIndex = displayResults.findIndex((r) => r.id === selected?.id)
  const hasPrevious = selectedIndex > 0
  const hasNext = selectedIndex >= 0 && selectedIndex < displayResults.length - 1

  const handlePrevious = useCallback(() => {
    if (hasPrevious) {
      setSelected(displayResults[selectedIndex - 1])
    }
  }, [displayResults, hasPrevious, selectedIndex, setSelected])

  const handleNext = useCallback(() => {
    if (hasNext) {
      setSelected(displayResults[selectedIndex + 1])
    }
  }, [displayResults, hasNext, selectedIndex, setSelected])

  const fetchSelectedDetails = useCallback(async (item: MediaResultItem, signal: AbortSignal) => {
    signal.throwIfAborted()
    if (item.kind === 'media') {
      return bgRequest<any>({
        path: `/api/v1/media/${item.id}` as any,
        abortSignal: signal,
        method: 'GET' as any
      })
    }
    if (item.kind === 'note') {
      return item.raw
    }
    return null
  }, [])

  const resolveDetailFetchErrorMessage = useCallback((error: unknown): string => {
    const statusCode = getErrorStatusCode(error)
    if (statusCode === 404) {
      return t('review:mediaPage.detailUnavailable', {
        defaultValue: 'This item is no longer available. It may have been deleted.'
      })
    }
    return t('review:mediaPage.detailFetchFailed', {
      defaultValue: 'Unable to load this item. Please try again.'
    })
  }, [t])

  const loadSelectedDetails = useCallback(async (item: MediaResultItem) => {
    const signal = lifetime.current.signal
    const generation = ++detailGeneration.current
    const isCurrent = () => !signal.aborted && generation === detailGeneration.current &&
      selectionRef.current?.kind === item.kind && String(selectionRef.current?.id) === String(item.id)
    if (!isCurrent()) return false
    setDetailLoading(true)
    setDetailFetchError(null)
    setSelectedContent('')
    setSelectedDetail(null)

    try {
      const detail = await fetchSelectedDetails(item, signal)
      if (!isCurrent()) return false
      const content = extractMediaDetailContent(detail)
      setSelectedContent(String(content || ''))
      setSelectedDetail(detail)
      setLastFetchedId(item.id)

      const keywords = extractKeywordsFromMedia(detail)
      if (keywords.length > 0 && (!item.keywords || item.keywords.length === 0)) {
        publishSelected((prev) => {
          if (!prev || prev.id !== item.id) return prev
          return { ...prev, keywords }
        })
      }

      return true
    } catch (error) {
      if (!isCurrent()) return false
      if (shouldReportMediaDetailFetchError(error)) {
        console.error('Error fetching media details:', error)
      }
      setSelectedContent('')
      setSelectedDetail(null)
      setDetailFetchError({
        mediaId: item.id,
        message: resolveDetailFetchErrorMessage(error)
      })
      return false
    } finally {
      if (isCurrent()) setDetailLoading(false)
    }
  }, [
    fetchSelectedDetails,
    lifetime,
    resolveDetailFetchErrorMessage,
    publishSelected
  ])
  const loadSelectedDetailsRef = useRef(loadSelectedDetails)

  useEffect(() => {
    loadSelectedDetailsRef.current = loadSelectedDetails
  }, [loadSelectedDetails])

  // Auto-clear stale selection notice
  useEffect(() => {
    if (!staleSelectionNotice) return
    const timer = window.setTimeout(() => {
      setStaleSelectionNotice(null)
    }, 8000)
    return () => {
      window.clearTimeout(timer)
    }
  }, [staleSelectionNotice])

  // Hydrate pending initial media from URL
  useEffect(() => {
    if (!permalinkMediaId) {
      setHydratedPermalinkId(null)
      return
    }
    if (hydratedPermalinkId === permalinkMediaId) return
    setHydratedPermalinkId(permalinkMediaId)
    if (selected?.kind === 'media' && String(selected.id) === permalinkMediaId) return
    detailGeneration.current += 1
    pendingDetailRequestRef.current = null
    setDetailFetchError(null)
    setPendingInitialMediaId(permalinkMediaId)
    setPendingInitialMediaIdSource('url')
    // Hydrate navigation changes once; clearing a deleted selection must not
    // reselect the same cached URL before permalink synchronization runs.
  }, [hydratedPermalinkId, permalinkMediaId, selected?.id, selected?.kind])

  // Hydrate pending initial media from settings
  useEffect(() => {
    if (restoredInitialSettingRef.current) return
    if (permalinkMediaId) {
      restoredInitialSettingRef.current = true
      return
    }
    if (selected?.kind === 'media' && selected?.id != null) return
    let cancelled = false
    ;(async () => {
      const lastMediaId = normalizeMediaPermalinkId(
        await getSetting(LAST_MEDIA_ID_SETTING)
      )
      if (cancelled) return
      restoredInitialSettingRef.current = true
      if (!lastMediaId) return
      setPendingInitialMediaId((prev) => prev ?? lastMediaId)
      setPendingInitialMediaIdSource((prev) => prev ?? 'setting')
    })()
    return () => {
      cancelled = true
    }
  }, [permalinkMediaId, selected?.id, selected?.kind])

  // Resolve pending initial media id
  useEffect(() => {
    if (!pendingInitialMediaId) return
    // Already settled or replaced; the render with that change is on its way.
    if (pendingInitialMediaIdRef.current !== pendingInitialMediaId) return

    const signal = lifetime.current.signal
    if (signal.aborted) return
    const pendingId = pendingInitialMediaId
    const pendingSource = pendingInitialMediaIdSource
    const matchingResult = displayResults.find(
      (item) => item.kind === 'media' && String(item.id) === pendingId
    )
    const pendingRequestMatches =
      pendingDetailRequestRef.current?.mediaId === pendingId
    if (matchingResult && !pendingRequestMatches) {
      pendingDetailRequestRef.current = null
      publishSelected(matchingResult)
      setPendingInitialMediaId(null)
      setPendingInitialMediaIdSource(null)
      if (pendingSource === 'setting') {
        void clearSetting(LAST_MEDIA_ID_SETTING)
      }
      return
    }

    let cancelled = false
    const generation = detailGeneration.current
    const isCurrent = () => !cancelled && !signal.aborted && generation === detailGeneration.current &&
      (pendingSource !== 'url' || permalinkIdRef.current === pendingId)
    setDetailLoading(true)
    setDetailFetchError(null)
    let pendingRequest = pendingDetailRequestRef.current
    if (!pendingRequest || pendingRequest.mediaId !== pendingId) {
      pendingRequest = {
        mediaId: pendingId,
        promise: bgRequest<any>({
          path: `/api/v1/media/${pendingId}` as any,
          abortSignal: signal,
          method: 'GET' as any
        })
      }
      pendingDetailRequestRef.current = pendingRequest
    }
    ;(async () => {
      try {
        const detail = await pendingRequest.promise
        if (!isCurrent()) return

        const resolvedId = detail?.id ?? detail?.media_id ?? pendingId
        const hydratedSelection: MediaResultItem = {
          kind: 'media',
          id: resolvedId,
          title:
            detail?.title ||
            detail?.source?.title ||
            matchingResult?.title ||
            detail?.filename ||
            `Media ${resolvedId}`,
          snippet: detail?.snippet || detail?.summary || '',
          keywords: extractKeywordsFromMedia(detail),
          meta: deriveMediaMeta(detail),
          raw: detail
        }

        // Publish the fetched marker first. In extension pages, async state
        // updates are not guaranteed to batch; selecting first can trigger the
        // normal selection loader and turn this into a duplicate conditional
        // GET whose bodyless 304 replaces the usable detail response.
        setLastFetchedId(resolvedId)
        publishSelected(hydratedSelection)
        setSelectedContent(String(extractMediaDetailContent(detail) || ''))
        setSelectedDetail(detail)
      } catch (error) {
        if (!isCurrent()) return
        setDetailFetchError({ mediaId: pendingId, message: resolveDetailFetchErrorMessage(error), source: pendingSource })
      } finally {
        if (isCurrent()) {
          setDetailLoading(false)
          if (pendingDetailRequestRef.current === pendingRequest) {
            pendingDetailRequestRef.current = null
          }
          setPendingInitialMediaId(null)
          setPendingInitialMediaIdSource(null)
          if (pendingSource === 'setting') {
            void clearSetting(LAST_MEDIA_ID_SETTING)
          }
        }
      }
    })()

    return () => {
      cancelled = true
    }
  }, [
    displayResults,
    pendingInitialMediaId,
    pendingInitialMediaIdSource,
    lifetime,
    resolveDetailFetchErrorMessage,
    publishSelected
  ])

  // Load selected item content
  useEffect(() => {
    const currentSelection = selected
    if (!currentSelection) {
      setSelectedContent('')
      setSelectedDetail(null)
      setLastFetchedId(null)
      setDetailFetchError(null)
      setDetailLoading(false)
      return
    }

    if (currentSelection.id === lastFetchedId) {
      return
    }

    void loadSelectedDetailsRef.current(currentSelection)
  }, [lastFetchedId, selected?.id])

  // Stale selection reconciliation
  useEffect(() => {
    if (!selected || selected.kind !== 'media') return
    if (detailLoading) return

    let cancelled = false
    let inFlight = false
    const selectedId = String(selected.id)
    const selectedValue = selected.id
    const signal = lifetime.current.signal
    const isCurrent = () => !signal.aborted &&
      selectionRef.current?.kind === 'media' && String(selectionRef.current.id) === selectedId

    const reconcileStaleSelection = async () => {
      if (inFlight || cancelled || !isCurrent()) return
      inFlight = true
      try {
        await bgRequest<any>({
          path: `/api/v1/media/${selectedId}` as any,
          abortSignal: signal,
          method: 'GET' as any
        })
      } catch (error) {
        const statusCode = getErrorStatusCode(error)
        if (statusCode !== 404 && statusCode !== 410) {
          return
        }
        if (!isCurrent()) return

        const staleMessage = t('review:mediaPage.staleSelectionRecovered', {
          defaultValue:
            'The selected item is no longer available. Your selection was updated.'
        })
        setStaleSelectionNotice(staleMessage)
        message.warning(staleMessage)

        const currentIndex = displayResults.findIndex(
          (item) => String(item.id) === selectedId
        )
        const refreshed = await refetch()
        if (!isCurrent()) return
        const refreshedResults = Array.isArray(refreshed?.data)
          ? (refreshed.data as MediaResultItem[])
          : []
        const remaining = refreshedResults.filter(
          (item) => String(item.id) !== selectedId
        )

        if (remaining.length > 0) {
          const nextIndex =
            currentIndex >= 0
              ? Math.min(currentIndex, remaining.length - 1)
              : 0
          const replacement = remaining[nextIndex]
          setLastFetchedId(null)
          publishSelected(replacement)
          setDetailFetchError({
            mediaId: selectedValue,
            message: t('review:mediaPage.detailUnavailable', {
              defaultValue: 'This item is no longer available. It may have been deleted.'
            })
          })
          return
        }

        publishSelected(null)
        setSelectedContent('')
        setSelectedDetail(null)
        setLastFetchedId(null)
        setDetailFetchError({
          mediaId: selectedValue,
          message: t('review:mediaPage.detailUnavailable', {
            defaultValue: 'This item is no longer available. It may have been deleted.'
          })
        })
      } finally {
        inFlight = false
      }
    }

    const interval = window.setInterval(() => {
      void reconcileStaleSelection()
    }, MEDIA_STALE_CHECK_INTERVAL_MS)

    return () => {
      cancelled = true
      window.clearInterval(interval)
    }
  }, [
    lifetime,
    detailLoading,
    displayResults,
    message,
    refetch,
    selected?.id,
    selected?.kind,
    t,
    publishSelected
  ])

  // Persist selected media permalink
  const selectedMediaPermalinkId =
    selected?.kind === 'media' && selected?.id != null ? String(selected.id) : null

  useEffect(() => {
    if (!selectedMediaPermalinkId) return
    void setSetting(LAST_MEDIA_ID_SETTING, selectedMediaPermalinkId)
  }, [selectedMediaPermalinkId])

  useEffect(() => {
    if (permalinkNeedsHydration) return
    if (detailFetchError && String(detailFetchError.mediaId) === permalinkMediaId) return
    if (
      pendingInitialMediaIdSource === 'url' &&
      pendingInitialMediaId
    ) {
      return
    }
    const nextSearch = buildMediaPermalinkSearch(
      location.search,
      selectedMediaPermalinkId
    )
    if (nextSearch === location.search) return
    // Opening a different item is a step the browser's Back button should undo;
    // adding or clearing the id is a canonical URL update and replaces in place.
    const switchesItem =
      permalinkMediaId != null &&
      selectedMediaPermalinkId != null &&
      permalinkMediaId !== selectedMediaPermalinkId
    navigate(
      {
        pathname: location.pathname,
        search: nextSearch,
        hash: location.hash
      },
      { replace: !switchesItem }
    )
  }, [
    location.hash,
    location.pathname,
    location.search,
    navigate,
    pendingInitialMediaId,
    pendingInitialMediaIdSource,
    permalinkNeedsHydration,
    permalinkMediaId,
    detailFetchError,
    selectedMediaPermalinkId
  ])

  const handleRetryDetailFetch = useCallback(() => {
    if (lifetime.current.signal.aborted) return
    if (detailFetchError?.source && (selected?.kind !== 'media' || String(selected.id) !== String(detailFetchError.mediaId))) {
      const failedId = String(detailFetchError.mediaId)
      if (detailFetchError.source === 'url' && permalinkIdRef.current !== failedId) return
      setPendingInitialMediaId(failedId)
      setPendingInitialMediaIdSource(detailFetchError.source)
      setDetailFetchError(null)
      return
    }
    if (selected) void loadSelectedDetails(selected)
  }, [detailFetchError, lifetime, loadSelectedDetails, selected])

  const handleRefreshMedia = useCallback(async (
    showNavigationPanel: boolean,
    refetchNavigation: () => void
  ) => {
    if (!selected) return
    const refreshed = await loadSelectedDetails(selected)
    if (refreshed && showNavigationPanel) {
      void refetchNavigation()
    }
  }, [loadSelectedDetails, selected])

  return {
    selected, setSelected,
    selectedContent, setSelectedContent,
    selectedDetail, setSelectedDetail,
    detailLoading,
    detailFetchError,
    staleSelectionNotice,
    lastFetchedId, setLastFetchedId,
    selectedIndex,
    hasPrevious,
    hasNext,
    handlePrevious,
    handleNext,
    loadSelectedDetails,
    handleRetryDetailFetch,
    handleRefreshMedia,
    selectedMediaPermalinkId,
    permalinkMediaId,
    pendingInitialMediaIdSource,
    pendingInitialMediaId,
  }
}
