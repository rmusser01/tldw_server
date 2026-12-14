import { MediaCollectionManager } from './MediaCollectionManager'
import { MediaKnowledgeActions } from "./MediaKnowledgeActions"
import FeatureEmptyState from '@/components/Common/FeatureEmptyState'
import FeatureHint from '@/components/Common/FeatureHint'
import { ContentViewer } from '@/components/Media/ContentViewer'
import { FilterChips } from '@/components/Media/FilterChips'
import { FilterPanel } from '@/components/Media/FilterPanel'
import { Pagination } from '@/components/Media/Pagination'
import { ResultsList } from '@/components/Media/ResultsList'
import { SearchBar } from '@/components/Media/SearchBar'
import { groupTranscriptSegments } from '@/components/Media/transcriptNavigationBlocks'
import { mediaResultKey } from '@/components/Media/types'
import type { MediaResultItem } from '@/components/Media/types'
import {
  buildMediaFilterSearch,
  hasMediaFilterParams,
  parseMediaFilterParams
} from "@/components/Review/mediaFilterParams"
import {
  DEFAULT_MEDIA_SEARCH_FIELDS,
  hasDefaultMediaSearchFields,
} from '@/components/Review/mediaSearchRequest'
import {
  createMetadataSearchFilter,
  normalizeMetadataSearchFilters
} from '@/components/Review/mediaMetadataSearchRequest'
import { buildKnowledgeMediaScopePath } from '@/utils/knowledge-scope-handoff'
import {
  buildKnowledgeQaWorkspacePrefill,
  queueResearchWorkspacePrefill
} from '@/utils/research-workspace-prefill'
import { useDemoMode } from '@/context/demo-mode'
import { useAntdMessage } from '@/hooks/useAntdMessage'
import {
  useConnectionActions,
  useConnectionUxState
} from '@/hooks/useConnectionState'
import { useFlashcardsGenerateTransfer, useStudyPackTransfer } from "@/hooks/useFlashcardsGenerateTransfer"
import { useHomeMilestoneScope } from '@/hooks/useHomeMilestoneScope'
import { useMediaCapabilities } from '@/hooks/useMediaCapabilities'
import {
  useMediaNavigation
} from '@/hooks/useMediaNavigation'
import { useMobile } from '@/hooks/useMediaQuery'
import { useServerCapabilities } from '@/hooks/useServerCapabilities'
import { useServerOnline } from '@/hooks/useServerOnline'
import { bgRequest } from '@/services/background-proxy'
import { watchChatAccountChanges } from '@/services/chat-account-boundary'
import {
  buildMediaChatHandoffRoute,
  createMediaChatHandoff,
  removeMediaChatHandoff
} from "@/services/tldw/media-chat-handoff"
import { useConnectionStore } from '@/store/connection'
import {
  getMediaNavigationResumeEntry,
  resolveMediaNavigationResumeSelection,
  saveMediaNavigationResumeSelection
} from '@/utils/media-navigation-resume'
import {
  type MediaNavigationFallbackKind,
  trackMediaNavigationTelemetry
} from "@/utils/media-navigation-telemetry"
import { normalizeRequestedMediaRenderMode } from '@/utils/media-render-mode'
import { stripMediaMetadata } from '@/utils/media-metadata-display'
import { requestQuickIngestOpen } from '@/utils/quick-ingest-open'
import {
  CheckSquare,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Square,
  Trash2
} from "lucide-react"
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useTranslation } from 'react-i18next'
import { useLocation, useNavigate } from 'react-router-dom'

import { useMediaKeyboardShortcuts } from './hooks/useMediaKeyboardShortcuts'
import { useMediaNavigationState } from './hooks/useMediaNavigationState'
import { useMediaSearch } from './hooks/useMediaSearch'
import { useMediaSelection } from './hooks/useMediaSelection'
import { useMediaViewPreferences } from './hooks/useMediaViewPreferences'
import { getMediaPermalinkIdFromSearch } from './mediaPermalink'

export const MEDIA_STALE_CHECK_INTERVAL_MS = 30_000

// Debounce for keyword-suggestion searches triggered by Select onSearch
// (per-keystroke network calls, TASK-13511).

const LazyJumpToNavigator = React.lazy(() =>
  import('@/components/Media/JumpToNavigator').then((module) => ({
    default: module.JumpToNavigator
  }))
)

const LazyKeyboardShortcutsOverlay = React.lazy(() =>
  import('@/components/Media/KeyboardShortcutsOverlay').then((module) => ({
    default: module.KeyboardShortcutsOverlay
  }))
)

const LazyMediaIngestJobsPanel = React.lazy(() =>
  import('@/components/Media/MediaIngestJobsPanel').then((module) => ({
    default: module.MediaIngestJobsPanel
  }))
)

const LazyMediaLibraryStatsPanel = React.lazy(() =>
  import('@/components/Media/MediaLibraryStatsPanel').then((module) => ({
    default: module.MediaLibraryStatsPanel
  }))
)

const LazyMediaBulkToolbar = React.lazy(() =>
  import('./MediaBulkToolbar').then((module) => ({
    default: module.MediaBulkToolbar
  }))
)

const LazyMediaSectionNavigator = React.lazy(() =>
  import('@/components/Media/MediaSectionNavigator').then((module) => ({
    default: module.MediaSectionNavigator
  }))
)

const LazyMediaReviewPage = React.lazy(() => import('./MediaReviewPage'))

// Module-stable stand-ins for ResultsList props (WP-11 / TASK-13521): inline
// noops and a fresh `new Set()` re-create row props on every render and defeat
// the memoized ResultRow, so every parent re-render re-rendered all rows.
const NOOP_ON_SELECT = () => {}
const EMPTY_SELECTED_IDS: Set<string> = new Set()

const ViewMediaPage: React.FC = () => {
  const { t } = useTranslation(['review', 'common', 'settings'])
  const navigate = useNavigate()
  const isOnline = useServerOnline()
  const { capabilities, loading: capsLoading } = useServerCapabilities()
  const { demoEnabled } = useDemoMode()
  const { uxState } = useConnectionUxState()
  const { checkOnce } = useConnectionActions()
  const [mediaAuthorityGeneration, setMediaAuthorityGeneration] = useState(0)
  useEffect(() => {
    const retire = () => setMediaAuthorityGeneration(value => value + 1)
    const stopWatchingAccount = watchChatAccountChanges(invalidated => {
      if (invalidated) retire()
    })
    const unsubscribe = useConnectionStore.subscribe((next, previous) => {
      if ((previous.state.isConnected && !next.state.isConnected) ||
        next.state.serverUrl !== previous.state.serverUrl) retire()
    })
    return () => { unsubscribe(); stopWatchingAccount() }
  }, [])

  // Check media support
  const mediaUnsupported = !capsLoading && capabilities && !capabilities.hasMedia

  if (!isOnline && uxState === "testing") {
    return (
      <div role="status" className="flex h-full items-center justify-center">
        {t('review:mediaEmpty.checkingConnection', { defaultValue: 'Checking connection…' })}
      </div>
    )
  }

  if (!isOnline) {
    if (uxState === 'error_auth' || uxState === 'configuring_auth') {
      return (
        <div className="flex h-full items-center justify-center">
          <FeatureEmptyState
            title={t('review:mediaEmpty.authTitle', {
              defaultValue: 'Add your credentials to use Media'
            })}
            description={t('review:mediaEmpty.authDescription', {
              defaultValue:
                'Your server is reachable, but Media needs valid credentials before it can load.'
            })}
            examples={[]}
            primaryActionLabel={t('settings:tldw.openSettings', {
              defaultValue: 'Open Settings'
            })}
            onPrimaryAction={() => navigate('/settings/tldw')}
          />
        </div>
      )
    }

    if (uxState === 'unconfigured' || uxState === 'configuring_url') {
      return (
        <div className="flex h-full items-center justify-center">
          <FeatureEmptyState
            title={t('review:mediaEmpty.setupTitle', {
              defaultValue: 'Finish setup to use Media'
            })}
            description={t('review:mediaEmpty.setupDescription', {
              defaultValue:
                'Finish the tldw server setup flow, then return here to browse your media.'
            })}
            examples={[]}
            primaryActionLabel={t('settings:tldw.finishSetup', {
              defaultValue: 'Finish Setup'
            })}
            onPrimaryAction={() => navigate('/')}
          />
        </div>
      )
    }

    if (uxState === 'error_unreachable') {
      return (
        <div className="flex h-full items-center justify-center">
          <FeatureEmptyState
            title={t('review:mediaEmpty.unreachableTitle', {
              defaultValue: "Can't reach your tldw server right now"
            })}
            description={t('review:mediaEmpty.unreachableDescription', {
              defaultValue:
                'Your server settings are saved, but Media cannot reach the tldw server right now.'
            })}
            examples={[]}
            primaryActionLabel={t('option:buttonRetry', {
              defaultValue: 'Retry connection'
            })}
            onPrimaryAction={() => {
              void checkOnce()
            }}
            secondaryActionLabel={t('settings:healthSummary.diagnostics', {
              defaultValue: 'Health & diagnostics'
            })}
            onSecondaryAction={() => navigate('/settings/health')}
          />
        </div>
      )
    }

    if (demoEnabled) {
      return (
        <div className="flex h-full items-center justify-center">
          <FeatureEmptyState
            title={t('review:mediaEmpty.offlineTitle', {
              defaultValue: 'Media API not available offline'
            })}
            description={t('review:mediaEmpty.offlineDescription', {
              defaultValue:
                'This feature requires connection to the tldw server. Please check your server connection.'
            })}
            examples={[]}
            primaryActionLabel={t('option:buttonRetry', {
              defaultValue: 'Retry connection'
            })}
            onPrimaryAction={() => {
              void checkOnce()
            }}
            secondaryActionLabel={t('settings:tldw.openSettings', {
              defaultValue: 'Open Settings'
            })}
            onSecondaryAction={() => navigate('/settings/tldw')}
          />
        </div>
      )
    }

    return (
      <div className="flex h-full items-center justify-center">
        <FeatureEmptyState
          title={t('review:mediaEmpty.offlineTitle', {
            defaultValue: 'Server offline'
          })}
          description={t('review:mediaEmpty.offlineDescription', {
            defaultValue: 'Please check your server connection.'
          })}
          examples={[]}
          primaryActionLabel={t('option:buttonRetry', {
            defaultValue: 'Retry connection'
          })}
          onPrimaryAction={() => {
            void checkOnce()
          }}
          secondaryActionLabel={t('settings:tldw.openSettings', {
            defaultValue: 'Open Settings'
          })}
          onSecondaryAction={() => navigate('/settings/tldw')}
        />
      </div>
    )
  }

  if (isOnline && mediaUnsupported) {
    return (
      <FeatureEmptyState
        title={
          <span className="inline-flex items-center gap-2">
            <span className="rounded-full bg-warn/10 px-2 py-0.5 text-[11px] font-medium text-warn">
              {t('review:mediaEmpty.featureUnavailableBadge', {
                defaultValue: 'Feature unavailable'
              })}
            </span>
            <span>
              {t('review:mediaEmpty.offlineTitle', {
                defaultValue: 'Media API not available on this server'
              })}
            </span>
          </span>
        }
        description={t('review:mediaEmpty.offlineDescription', {
          defaultValue:
            'This workspace depends on Media Review support in your tldw server. You can continue using chat, notes, and other tools while you upgrade to a version that includes Media.'
        })}
        examples={[
          t('review:mediaEmpty.offlineExample1', {
            defaultValue:
              'Open Diagnostics to confirm your server version and available APIs.'
          }),
          t('review:mediaEmpty.offlineExample2', {
            defaultValue: 'After upgrading, reload the extension and return to Media.'
          }),
          t('review:mediaEmpty.offlineTechnicalDetails', {
            defaultValue:
              'Technical details: this tldw server does not advertise the Media endpoints (for example, /api/v1/media and /api/v1/media/search).'
          })
        ]}
        primaryActionLabel={t('option:buttonRetry', {
          defaultValue: 'Retry connection'
        })}
        onPrimaryAction={() => {
          void checkOnce()
        }}
        secondaryActionLabel={t('settings:healthSummary.diagnostics', {
          defaultValue: 'Open Diagnostics'
        })}
        onSecondaryAction={() => navigate('/settings/health')}
      />
    )
  }

  return <MediaPageContent key={mediaAuthorityGeneration} />
}

const MediaPageContent: React.FC = () => {
  const ownerScope = useHomeMilestoneScope()
  const isMobile = useMobile()
  const location = useLocation()
  // A permalink opens straight on the item; otherwise phones start on Results.
  const [mobileTab, setMobileTab] = useState<1 | 2>(() =>
    getMediaPermalinkIdFromSearch(location.search) ? 2 : 1
  )
  const [collectionManagerOpen, setCollectionManagerOpen] = useState(false)
  const returnFocus = useRef<HTMLElement | null>(null)
  const backButton = useRef<HTMLButtonElement>(null)
  // Memoized so the ResultsList onSelect handler below can hold a stable
  // identity across re-renders (refs and setState are stable, so no deps).
  const showContent = useCallback(() => {
    returnFocus.current = document.activeElement as HTMLElement
    setMobileTab(2)
    requestAnimationFrame(() => backButton.current?.focus())
  }, [])
  const backToResults = () => {
    setMobileTab(1)
    requestAnimationFrame(() => returnFocus.current?.focus())
  }
  // Return to Results only when one signed-in owner replaces another; the scope
  // resolves from null after mount and must not undo a permalink's Content tab.
  const mobileTabOwnerRef = useRef(ownerScope)
  useEffect(() => {
    if (ownerScope == null) return
    const previousOwner = mobileTabOwnerRef.current
    mobileTabOwnerRef.current = ownerScope
    if (previousOwner != null && previousOwner !== ownerScope) setMobileTab(1)
  }, [ownerScope])
  const handoffOwnerRef = useRef(ownerScope)
  handoffOwnerRef.current = ownerScope
  const transferFlashcards = useFlashcardsGenerateTransfer()
  const transferStudyPack = useStudyPackTransfer()
  const { t } = useTranslation(['review', 'common'])
  const navigate = useNavigate()
  const mediaCapabilities = useMediaCapabilities()
  const deleteDisabledReason = mediaCapabilities.canDelete ? undefined : mediaCapabilities.loading
    ? 'Checking delete permission…'
    : 'Your account does not have permission to delete media.'
  const message = useAntdMessage()

  // Hydrate initial filter & view state from URL once before first query (prevents double-fetch)
  const initialUrlFilters = useMemo(
    () => parseMediaFilterParams(location.search),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  )
  const lastSyncedSearchRef = useRef<string>(location.search)
  const rehydratingFromUrlRef = useRef(false)
  const activeViewMode: 'inspector' | 'compare' =
    parseMediaFilterParams(location.search).view === 'compare' ? 'compare' : 'inspector'
  const setActiveViewMode = useCallback(
    (nextView: 'inspector' | 'compare') => {
      const nextSearch = buildMediaFilterSearch(location.search, {
        view: nextView
      })
      if (nextSearch === location.search) return
      lastSyncedSearchRef.current = nextSearch
      navigate(
        { pathname: location.pathname, search: nextSearch, hash: location.hash },
        { replace: false }
      )
    },
    [location.hash, location.pathname, location.search, navigate]
  )

  const [serverCollectionFilterId, setServerCollectionFilterId] = useState<number | null>(() => {
    const raw = initialUrlFilters.collection
    if (!raw) return null
    const parsed = Number(raw)
    return Number.isFinite(parsed) && parsed > 0 ? Math.trunc(parsed) : null
  })

  // --- Hooks ---
  const search = useMediaSearch({
    t,
    message,
    collectionId: serverCollectionFilterId,
    initialState: {
      query: initialUrlFilters.q,
      searchMode: initialUrlFilters.searchMode,
      mediaTypes: initialUrlFilters.types,
      keywordTokens: initialUrlFilters.keywords,
      excludeKeywordTokens: initialUrlFilters.excludeKeywords,
      sortBy: initialUrlFilters.sort,
      dateRange:
        initialUrlFilters.dateStart || initialUrlFilters.dateEnd
          ? {
              startDate: initialUrlFilters.dateStart || null,
              endDate: initialUrlFilters.dateEnd || null
            }
          : undefined,
      exactPhrase: initialUrlFilters.exactPhrase,
      searchFields: initialUrlFilters.fields,
      enableBoostFields: Boolean(
        initialUrlFilters.boostFields &&
          (initialUrlFilters.boostFields.title !== 2 ||
            initialUrlFilters.boostFields.content !== 1)
      ),
      boostFields: initialUrlFilters.boostFields,
      metadataFilters: initialUrlFilters.metadataFilters,
      metadataMatchMode: initialUrlFilters.metadataMatchMode
    }
  })
  const { isCurrent: isMediaCurrent } = search
  const viewPrefs = useMediaViewPreferences()

  // Compute display results (filtered by favorites/collections)
  const nav = useMediaNavigationState({
    t, message,
    displayResults: search.results,
    refetch: search.refetch
  })

  const selection = useMediaSelection({
    t, message, ownerScope,
    initialCollectionId: initialUrlFilters.collection || null,
    displayResults: search.results,
    selected: nav.selected,
    setSelected: nav.setSelected,
    setSelectedContent: nav.setSelectedContent,
    setSelectedDetail: nav.setSelectedDetail,
    setLastFetchedId: nav.setLastFetchedId,
    refetch: search.refetch,
    openCompareView: () => setActiveViewMode('compare')
  })

  useEffect(() => {
    if (!selection.serverCollectionsLoaded || selection.serverCollectionsLoadFailed) {
      const pendingId = selection.activeCollectionId
      if (pendingId) {
        const parsed = Number(pendingId)
        if (Number.isFinite(parsed) && parsed > 0) {
          setServerCollectionFilterId(Math.trunc(parsed))
        } else {
          setServerCollectionFilterId(null)
        }
      } else {
        setServerCollectionFilterId(null)
      }
      return
    }
    setServerCollectionFilterId(selection.activeServerCollectionId)
  }, [
    selection.activeCollectionId,
    selection.activeServerCollectionId,
    selection.serverCollectionsLoaded,
    selection.serverCollectionsLoadFailed
  ])

  // Compute display results with favorites and collection filtering
  const displayResults = useMemo(() => {
    let nextResults = search.results
    if (selection.showFavoritesOnly) {
      nextResults = nextResults.filter((item) => selection.favoritesSet.has(String(item.id)))
    }
    if (selection.activeCollectionId) {
      const collection = selection.mediaCollections.find(
        (entry) => entry.id === selection.activeCollectionId
      )
      if (!collection) {
        if (
          (!selection.serverCollectionsLoaded || selection.serverCollectionsLoadFailed) &&
          serverCollectionFilterId != null
        ) {
          return nextResults
        }
        return []
      }
      // Server-backed collections are filtered truthfully across all pages on the server.
      if (collection.source !== 'server') {
        const allowedIdSet = new Set(collection.itemIds.map((id) => String(id)))
        nextResults = nextResults.filter((item) => allowedIdSet.has(mediaResultKey(item)) || allowedIdSet.has(String(item.id)))
      }
    }
    return nextResults
  }, [
    selection.activeCollectionId,
    selection.favoritesSet,
    selection.mediaCollections,
    selection.serverCollectionsLoaded,
    search.results,
    selection.showFavoritesOnly,
    serverCollectionFilterId
  ])

  // Filtered navigation indices so Previous/Next & j/k always match visible displayResults
  const filteredSelectedIndex = useMemo(() => {
    if (!nav.selected) return -1
    const targetKey = mediaResultKey(nav.selected)
    return displayResults.findIndex((item) => mediaResultKey(item) === targetKey)
  }, [displayResults, nav.selected])
  const hasFilteredPrevious = filteredSelectedIndex > 0
  const hasFilteredNext =
    filteredSelectedIndex >= 0 && filteredSelectedIndex < displayResults.length - 1
  const handleFilteredPrevious = useCallback(() => {
    if (!hasFilteredPrevious) return
    nav.setSelected(displayResults[filteredSelectedIndex - 1])
  }, [displayResults, filteredSelectedIndex, hasFilteredPrevious, nav])
  const handleFilteredNext = useCallback(() => {
    if (!hasFilteredNext) return
    nav.setSelected(displayResults[filteredSelectedIndex + 1])
  }, [displayResults, filteredSelectedIndex, hasFilteredNext, nav])

  // Extended active filters (includes favorites/collection from selection)
  const hasActiveFilters = search.hasActiveFilters ||
    selection.showFavoritesOnly ||
    Boolean(selection.activeCollectionId)

  const activeFilterCount = useMemo(() => {
    return (
      search.activeFilterCount +
      Number(selection.showFavoritesOnly) +
      Number(Boolean(selection.activeCollectionId))
    )
  }, [search.activeFilterCount, selection.showFavoritesOnly, selection.activeCollectionId])

  const resetAllFilters = useCallback(() => {
    search.resetAllFilters()
    selection.setShowFavoritesOnly(false)
    selection.setActiveCollectionId(null)
  }, [search, selection])

  const handleSelectAllVisibleItems = useCallback(() => {
    selection.setBulkSelectedIds(previous => Array.from(new Set([...previous, ...displayResults.map(mediaResultKey)])))
  }, [displayResults, selection])

  // Stable ResultsList row props (WP-11 / TASK-13521): an inline handler here
  // defeated the memoized ResultRow on every parent re-render (search typing,
  // loading toggles). Depends only on the stable members of `selection`/`nav`
  // (the hook return objects themselves get fresh identities each render).
  const handleResultsSelect = useCallback((id: string | number) => {
    if (selection.bulkSelectionMode) {
      selection.toggleBulkItemSelection(id)
      return
    }
    const item = displayResults.find((r) => mediaResultKey(r) === String(id)) || displayResults.find((r) => r.id === id)
    if (item) { nav.setSelected(item); if (isMobile) showContent() }
  }, [
    selection.bulkSelectionMode,
    selection.toggleBulkItemSelection,
    displayResults,
    nav.setSelected,
    isMobile,
    showContent
  ])

  const hasJumpTo = displayResults.length > 5

  // Sidebar dimensions
  const sidebarDimensions = viewPrefs.computeSidebarDimensions(
    search.pageSize,
    nav.selectedContent
  )

  // Schedule content measurement on selection/content change
  useEffect(() => {
    viewPrefs.scheduleContentMeasure()
  }, [viewPrefs.scheduleContentMeasure, nav.selected?.id, nav.selectedContent.length])

  // Navigation panel logic
  const selectedMediaIdForNavigation =
    nav.selected?.kind === 'media' && nav.selected?.id != null ? nav.selected.id : null
  const navigationControlsEnabled =
    viewPrefs.mediaNavigationPanelEnabled && selectedMediaIdForNavigation != null
  const navigationEnabled = navigationControlsEnabled

  const {
    data: navigationData,
    isLoading: isNavigationLoading,
    error: navigationError,
    refetch: refetchNavigation
  } = useMediaNavigation(selectedMediaIdForNavigation, {
    enabled: navigationEnabled,
    includeGeneratedFallback: viewPrefs.includeGeneratedFallbackValue
  })
  const navigationNodes = useMemo(() => {
    const nodes = groupTranscriptSegments(navigationData?.nodes || [])
    const readingContent = stripMediaMetadata(nav.selectedContent)
    if (readingContent === nav.selectedContent) return nodes
    // API character ranges refer to the stored source, including its envelope.
    const prefixLength = nav.selectedContent.trimEnd().length - readingContent.length
    return nodes
      .filter(node => node.target_type !== 'char_range' || node.target_end == null || node.target_end > prefixLength)
      .map(node => node.target_type === 'char_range' ? {
        ...node,
        target_start: node.target_start == null ? null : Math.max(0, node.target_start - prefixLength),
        target_end: node.target_end == null ? null : Math.max(0, node.target_end - prefixLength)
      } : node)
  }, [nav.selectedContent, navigationData?.nodes])

  const [selectedNavigationNodeId, setSelectedNavigationNodeId] =
    useState<string | null>(null)
  const [navigationSelectionNonce, setNavigationSelectionNonce] = useState(0)
  const pendingSectionSelectionTelemetryRef = useRef<{
    nodeId: string
    startedAt: number
    source: 'user' | 'restore'
  } | null>(null)
  const lastTruncatedTelemetryKeyRef = useRef<string>('')
  const lastFallbackTelemetryKeyRef = useRef<string>('')

  const selectedNavigationNode = useMemo(
    () =>
      selectedNavigationNodeId
        ? navigationNodes.find((node) => node.id === selectedNavigationNodeId) || null
        : null,
    [navigationNodes, selectedNavigationNodeId]
  )
  const showNavigationPanel =
    navigationEnabled &&
    viewPrefs.navigationPanelVisibleValue &&
    (isNavigationLoading || Boolean(navigationError) || navigationNodes.length > 0)

  const effectiveContentFormat: null = null
  const selectedNavigationTarget = useMemo(() => {
    // Passive section highlighting must not seek over precise saved progress.
    // Only an explicit chapter action in this view requests a navigation target.
    if (!showNavigationPanel || !selectedNavigationNodeId || navigationSelectionNonce === 0) return null
    if (!selectedNavigationNode) return null
    return {
      target_type: selectedNavigationNode.target_type,
      target_start: selectedNavigationNode.target_start,
      target_end: selectedNavigationNode.target_end,
      target_href: selectedNavigationNode.target_href
    }
  }, [navigationSelectionNonce, selectedNavigationNode, selectedNavigationNodeId, showNavigationPanel])

  const navigationPageCountHint = useMemo(() => {
    const toPositiveInt = (value: unknown): number | null => {
      if (typeof value === 'number' && Number.isFinite(value)) {
        const parsed = Math.trunc(value)
        return parsed > 0 ? parsed : null
      }
      if (typeof value === 'string' && value.trim().length > 0) {
        const parsed = Number.parseInt(value, 10)
        return Number.isFinite(parsed) && parsed > 0 ? parsed : null
      }
      return null
    }

    const explicitCandidates = [
      nav.selectedDetail?.page_count,
      nav.selectedDetail?.pageCount,
      nav.selectedDetail?.num_pages,
      nav.selectedDetail?.numPages,
      nav.selectedDetail?.total_pages,
      nav.selectedDetail?.totalPages,
      nav.selectedDetail?.metadata?.page_count,
      nav.selectedDetail?.metadata?.num_pages,
      nav.selectedDetail?.metadata?.total_pages,
      nav.selected?.raw?.page_count,
      nav.selected?.raw?.num_pages,
      nav.selected?.raw?.total_pages
    ]
    for (const candidate of explicitCandidates) {
      const parsed = toPositiveInt(candidate)
      if (parsed != null) return parsed
    }

    let maxPage = 0
    for (const node of navigationNodes) {
      if (node.target_type !== 'page') continue
      if (typeof node.target_start !== 'number' || !Number.isFinite(node.target_start)) {
        continue
      }
      const parsed = Math.trunc(node.target_start)
      if (parsed > maxPage) maxPage = parsed
    }
    return maxPage > 0 ? maxPage : null
  }, [navigationNodes, nav.selected?.raw, nav.selectedDetail])

  const navigationStatusLabel = useMemo(() => {
    if (!navigationEnabled) return ''
    if (isNavigationLoading) {
      return t('review:mediaNavigation.loading', {
        defaultValue: 'Loading sections...'
      })
    }
    if (navigationError) {
      return t('review:mediaNavigation.error', {
        defaultValue: 'Section navigation unavailable'
      })
    }
    if (navigationNodes.length === 0) {
      return t('review:mediaNavigation.noStructure', {
        defaultValue: 'No section structure'
      })
    }
    const generatedNodeCount = navigationNodes.filter(
      (node) => node.source === 'generated'
    ).length
    if (generatedNodeCount === navigationNodes.length) {
      return t('review:mediaNavigation.generatedCount', {
        defaultValue: 'Generated sections: {{count}}',
        count: navigationNodes.length
      })
    }
    return t('review:mediaNavigation.sectionCount', {
      defaultValue: 'Sections: {{count}}',
      count: navigationNodes.length
    })
  }, [isNavigationLoading, navigationEnabled, navigationError, navigationNodes, t])

  const handleNavigationPanelVisibilityChange = useCallback(
    (nextVisible: boolean) => {
      void viewPrefs.setNavigationPanelVisible(nextVisible)
      if (!nextVisible) {
        pendingSectionSelectionTelemetryRef.current = null
      }
      void trackMediaNavigationTelemetry({
        type: 'media_navigation_rollout_control_changed',
        scope_key_hash: viewPrefs.navigationScopeKeyHash,
        media_id: selectedMediaIdForNavigation,
        control: 'panel_visible',
        enabled: nextVisible
      })
    },
    [viewPrefs, selectedMediaIdForNavigation]
  )

  const handleGeneratedFallbackToggle = useCallback(
    (nextEnabled: boolean) => {
      void viewPrefs.setIncludeGeneratedFallback(nextEnabled)
      lastFallbackTelemetryKeyRef.current = ''
      setSelectedNavigationNodeId(null)
      pendingSectionSelectionTelemetryRef.current = null
      void trackMediaNavigationTelemetry({
        type: 'media_navigation_rollout_control_changed',
        scope_key_hash: viewPrefs.navigationScopeKeyHash,
        media_id: selectedMediaIdForNavigation,
        control: 'include_generated_fallback',
        enabled: nextEnabled
      })
    },
    [viewPrefs, selectedMediaIdForNavigation]
  )

  const persistNavigationSelection = useCallback(
    async (node: {
      id: string
      path_label: string | null
      title: string
      level: number
    }) => {
      if (selectedMediaIdForNavigation == null) return
      const evictionStats = await saveMediaNavigationResumeSelection({
        scopeKey: viewPrefs.navigationScopeKey,
        mediaId: selectedMediaIdForNavigation,
        node,
        navigationVersion: navigationData?.navigation_version
      }).catch(() => null)
      if (!evictionStats) return

      if (evictionStats.evicted_lru_count > 0) {
        void trackMediaNavigationTelemetry({
          type: 'media_navigation_resume_state_evicted',
          scope_key_hash: viewPrefs.navigationScopeKeyHash,
          evicted_entry_count: evictionStats.evicted_lru_count,
          reason: 'lru'
        })
      }
      if (evictionStats.evicted_stale_count > 0) {
        void trackMediaNavigationTelemetry({
          type: 'media_navigation_resume_state_evicted',
          scope_key_hash: viewPrefs.navigationScopeKeyHash,
          evicted_entry_count: evictionStats.evicted_stale_count,
          reason: 'stale'
        })
      }
    },
    [
      navigationData?.navigation_version,
      viewPrefs.navigationScopeKey,
      viewPrefs.navigationScopeKeyHash,
      selectedMediaIdForNavigation
    ]
  )

  // Navigation telemetry effects
  useEffect(() => {
    if (!navigationData?.stats?.truncated) return
    if (selectedMediaIdForNavigation == null) return
    const telemetryKey = [
      selectedMediaIdForNavigation,
      navigationData.navigation_version || 'unknown',
      navigationData.stats.returned_node_count,
      navigationData.stats.node_count
    ].join(':')
    if (lastTruncatedTelemetryKeyRef.current === telemetryKey) return
    lastTruncatedTelemetryKeyRef.current = telemetryKey

    void trackMediaNavigationTelemetry({
      type: 'media_navigation_payload_truncated',
      scope_key_hash: viewPrefs.navigationScopeKeyHash,
      media_id: selectedMediaIdForNavigation,
      requested_max_nodes: null,
      returned_node_count: navigationData.stats.returned_node_count,
      node_count: navigationData.stats.node_count
    })
  }, [navigationData, viewPrefs.navigationScopeKeyHash, selectedMediaIdForNavigation])

  useEffect(() => {
    if (!navigationEnabled || selectedMediaIdForNavigation == null) return
    if (isNavigationLoading || navigationError || !navigationData) return

    let fallbackKind: MediaNavigationFallbackKind | null = null
    let source: string | null = null

    if (!navigationData.available || navigationNodes.length === 0) {
      fallbackKind = 'no_structure'
    } else {
      const hasGeneratedNodes = navigationNodes.some(
        (node) => node.source === 'generated'
      )
      if (hasGeneratedNodes) {
        fallbackKind = 'generated'
        source = 'generated'
      }
    }

    if (!fallbackKind) return

    const telemetryKey = [
      selectedMediaIdForNavigation,
      navigationData.navigation_version || 'unknown',
      fallbackKind,
      source || 'none',
      navigationNodes.length
    ].join(':')
    if (lastFallbackTelemetryKeyRef.current === telemetryKey) return
    lastFallbackTelemetryKeyRef.current = telemetryKey

    void trackMediaNavigationTelemetry({
      type: 'media_navigation_fallback_used',
      scope_key_hash: viewPrefs.navigationScopeKeyHash,
      media_id: selectedMediaIdForNavigation,
      fallback_kind: fallbackKind,
      source
    })
  }, [
    isNavigationLoading,
    navigationData,
    navigationEnabled,
    navigationError,
    navigationNodes,
    viewPrefs.navigationScopeKeyHash,
    selectedMediaIdForNavigation
  ])

  useEffect(() => {
    const pendingSelection = pendingSectionSelectionTelemetryRef.current
    if (!pendingSelection) return
    if (!showNavigationPanel || !selectedNavigationNodeId) return
    if (selectedMediaIdForNavigation == null) return
    if (pendingSelection.nodeId !== selectedNavigationNodeId) return

    const selectedNode = navigationNodes.find(
      (node) => node.id === selectedNavigationNodeId
    )
    if (!selectedNode) return

    pendingSectionSelectionTelemetryRef.current = null
    const latencyMs = Math.max(0, Date.now() - pendingSelection.startedAt)

    void trackMediaNavigationTelemetry({
      type: 'media_navigation_section_selected',
      media_id: selectedMediaIdForNavigation,
      node_id: selectedNode.id,
      depth: selectedNode.level || 0,
      latency_ms: latencyMs,
      source: pendingSelection.source
    })
  }, [
    navigationNodes,
    selectedMediaIdForNavigation,
    selectedNavigationNodeId,
    showNavigationPanel
  ])

  // Reset navigation selection on item change
  useEffect(() => {
    setSelectedNavigationNodeId(null)
    setNavigationSelectionNonce(0)
    pendingSectionSelectionTelemetryRef.current = null
  }, [nav.selected?.id, nav.selected?.kind])

  // Restore/auto-select navigation node
  useEffect(() => {
    if (!showNavigationPanel) return
    if (navigationNodes.length === 0) {
      setSelectedNavigationNodeId(null)
      pendingSectionSelectionTelemetryRef.current = null
      return
    }
    const hasCurrentSelection =
      !!selectedNavigationNodeId &&
      navigationNodes.some((node) => node.id === selectedNavigationNodeId)
    if (hasCurrentSelection || selectedMediaIdForNavigation == null) return

    let cancelled = false
    ;(async () => {
      const resumeEntry = await getMediaNavigationResumeEntry({
        scopeKey: viewPrefs.navigationScopeKey,
        mediaId: selectedMediaIdForNavigation
      }).catch(() => null)
      if (cancelled) return

      const resolvedSelection = resolveMediaNavigationResumeSelection({
        nodes: navigationNodes,
        navigationVersion: navigationData?.navigation_version,
        resumeEntry
      })

      const nextNodeId = resolvedSelection?.nodeId || navigationNodes[0]?.id || null
      if (!nextNodeId) {
        setSelectedNavigationNodeId(null)
        return
      }

      const nextNode =
        navigationNodes.find((node) => node.id === nextNodeId) || navigationNodes[0]
      if (!nextNode) return

      setSelectedNavigationNodeId(nextNode.id)
      void persistNavigationSelection(nextNode)

      if (resumeEntry && resolvedSelection) {
        pendingSectionSelectionTelemetryRef.current = {
          nodeId: nextNode.id,
          startedAt: Date.now(),
          source: 'restore'
        }
        void trackMediaNavigationTelemetry({
          type: 'media_navigation_resume_state_restored',
          scope_key_hash: viewPrefs.navigationScopeKeyHash,
          media_id: selectedMediaIdForNavigation,
          outcome: resolvedSelection.outcome
        })
      }
    })()

    return () => {
      cancelled = true
    }
  }, [
    navigationData?.navigation_version,
    navigationNodes,
    viewPrefs.navigationScopeKey,
    viewPrefs.navigationScopeKeyHash,
    persistNavigationSelection,
    selectedMediaIdForNavigation,
    selectedNavigationNodeId,
    showNavigationPanel
  ])

  // URL filter initialization for remaining selection/pagination fields
  const hasInitializedFromUrl = useRef(false)
  const suppressUrlSync = useRef(false)

  useEffect(() => {
    if (hasInitializedFromUrl.current) return
    hasInitializedFromUrl.current = true
    lastSyncedSearchRef.current = location.search
    if (!hasMediaFilterParams(location.search)) return
    const urlFilters = parseMediaFilterParams(location.search)
    suppressUrlSync.current = true
    if (urlFilters.page) search.setPage(urlFilters.page)
    if (urlFilters.pageSize) search.setPageSize(urlFilters.pageSize)
    if (urlFilters.collection) selection.setActiveCollectionId(urlFilters.collection)
    if (urlFilters.favoritesOnly) selection.setShowFavoritesOnly(true)
    requestAnimationFrame(() => { suppressUrlSync.current = false })
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Rehydrate filter & view state when URL changes externally (e.g. browser Back/Forward)
  useEffect(() => {
    if (!hasInitializedFromUrl.current) return
    if (location.search === lastSyncedSearchRef.current) return
    lastSyncedSearchRef.current = location.search
    rehydratingFromUrlRef.current = true
    const urlFilters = parseMediaFilterParams(location.search)
    search.setQuery(urlFilters.q ?? '')
    search.setSearchMode(urlFilters.searchMode ?? 'full_text')
    search.setMediaTypes(urlFilters.types ?? [])
    search.setKeywordTokens(urlFilters.keywords ?? [])
    search.setExcludeKeywordTokens(urlFilters.excludeKeywords ?? [])
    search.setSortBy(urlFilters.sort ?? 'relevance')
    search.setDateRange({
      startDate: urlFilters.dateStart ?? null,
      endDate: urlFilters.dateEnd ?? null
    })
    search.setExactPhrase(urlFilters.exactPhrase ?? '')
    search.setSearchFields(urlFilters.fields ?? [...DEFAULT_MEDIA_SEARCH_FIELDS])
    const hasCustomBoost = Boolean(
      urlFilters.boostFields &&
        (urlFilters.boostFields.title !== 2 || urlFilters.boostFields.content !== 1)
    )
    search.setEnableBoostFields(hasCustomBoost)
    search.setBoostFields(urlFilters.boostFields ?? { title: 2, content: 1 })
    search.setMetadataFilters(
      urlFilters.metadataFilters && urlFilters.metadataFilters.length > 0
        ? urlFilters.metadataFilters
        : [createMetadataSearchFilter()]
    )
    search.setMetadataMatchMode(urlFilters.metadataMatchMode ?? 'all')
    search.setPage(urlFilters.page ?? 1)
    search.setPageSize(urlFilters.pageSize ?? 20)
    selection.setActiveCollectionId(urlFilters.collection ?? null)
    selection.setShowFavoritesOnly(Boolean(urlFilters.favoritesOnly))
    queueMicrotask(() => {
      rehydratingFromUrlRef.current = false
    })
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.search])

  // Sync filter state to URL
  useEffect(() => {
    if (suppressUrlSync.current || rehydratingFromUrlRef.current) return
    if (location.search !== lastSyncedSearchRef.current) return
    if (!search.hasRunInitialSearch.current) return
    const nextSearch = buildMediaFilterSearch(location.search, {
      q: search.query || undefined,
      types: search.mediaTypes.length > 0 ? search.mediaTypes : undefined,
      keywords: search.keywordTokens.length > 0 ? search.keywordTokens : undefined,
      excludeKeywords: search.excludeKeywordTokens.length > 0 ? search.excludeKeywordTokens : undefined,
      sort: search.sortBy,
      dateStart: search.dateRange.startDate,
      dateEnd: search.dateRange.endDate,
      searchMode: search.searchMode,
      exactPhrase: search.exactPhrase || undefined,
      fields:
        search.searchFields.length > 0 && !hasDefaultMediaSearchFields(search.searchFields)
          ? search.searchFields
          : undefined,
      boostFields: search.enableBoostFields ? search.boostFields : undefined,
      metadataFilters:
        search.searchMode === 'metadata' ? search.metadataFilters : undefined,
      metadataMatchMode:
        search.searchMode === 'metadata' ? search.metadataMatchMode : undefined,
      collection: selection.activeCollectionId || undefined,
      favoritesOnly: selection.showFavoritesOnly || undefined,
      view: activeViewMode,
      page: search.page,
      pageSize: search.pageSize
    })
    if (nextSearch === location.search) return
    lastSyncedSearchRef.current = nextSearch
    navigate(
      { pathname: location.pathname, search: nextSearch, hash: location.hash },
      { replace: true }
    )
  }, [
    activeViewMode,
    search.boostFields,
    search.dateRange.endDate,
    search.dateRange.startDate,
    search.enableBoostFields,
    search.exactPhrase,
    search.excludeKeywordTokens,
    search.keywordTokens,
    location.hash,
    location.pathname,
    location.search,
    search.mediaTypes,
    search.metadataFilters,
    search.metadataMatchMode,
    navigate,
    search.page,
    search.pageSize,
    search.query,
    search.searchFields,
    search.searchMode,
    search.sortBy,
    selection.activeCollectionId,
    selection.showFavoritesOnly
  ])

  // Keyboard shortcuts
  const keyboard = useMediaKeyboardShortcuts({
    hasNext: hasFilteredNext,
    hasPrevious: hasFilteredPrevious,
    page: search.page,
    totalPages: search.totalPages,
    displayResults,
    selectedIndex: filteredSelectedIndex,
    searchCollapsed: search.searchCollapsed,
    setSearchCollapsed: search.setSearchCollapsed,
    sidebarCollapsed: viewPrefs.sidebarCollapsedValue,
    setSidebarCollapsed: (collapsed) => {
      void viewPrefs.setSidebarCollapsed(collapsed)
    },
    bulkSelectionMode: selection.bulkSelectionMode,
    onExitBulkSelectionMode: () => selection.setBulkSelectionMode(false),
    searchInputRef: search.searchInputRef,
    setSelected: nav.setSelected,
    setPage: search.setPage
  })

  const handleKeyPress = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      search.handleSearch()
    }
  }

  const handoffBoundaryRevision = React.useRef(0)
  React.useLayoutEffect(() => watchChatAccountChanges(invalidated => {
    if (invalidated) handoffBoundaryRevision.current += 1
  }), [])
  const handoffLifetime = useRef<AbortController | null>(null)
  React.useLayoutEffect(() => {
    const lifetime = new AbortController()
    handoffLifetime.current = lifetime
    return () => lifetime.abort()
  }, [ownerScope, nav.selected])
  const handoffSelectionRef = useRef(nav.selected)
  handoffSelectionRef.current = nav.selected
  const fullContentReady = Boolean(ownerScope && nav.selected && !nav.detailLoading && !nav.detailFetchError &&
    String(nav.lastFetchedId) === String(nav.selected.id) &&
    (nav.permalinkMediaId == null || nav.permalinkMediaId === String(nav.selected.id)) && nav.selectedContent.trim())
  const chatWithMediaDisabledReason = fullContentReady ? undefined : !ownerScope
    ? t('review:mediaPage.fullContentOwnerLoading', { defaultValue: 'Checking account…' }) : nav.detailLoading
    ? t('review:mediaPage.fullContentLoading', { defaultValue: 'Loading full content…' })
    : t('review:mediaPage.fullContentUnavailable', { defaultValue: 'Full content is not available for this item.' })

  // Chat/action handlers
  const handleChatWithMedia = useCallback(async () => {
    const boundaryRevision = handoffBoundaryRevision.current
    const lifetime = handoffLifetime.current
    if (!lifetime || lifetime.signal.aborted) return
    if (!nav.selected || !ownerScope || !fullContentReady || !isMediaCurrent()) return

    const title = nav.selected.title || String(nav.selected.id)
    const content = nav.selectedContent || ''

    try {
      const payload = {
        mediaId: String(nav.selected.id),
        title,
        content,
        mode: 'normal' as const,
        ownerScope
      }
      const token = await createMediaChatHandoff(payload)
      if (boundaryRevision !== handoffBoundaryRevision.current || lifetime.signal.aborted || !isMediaCurrent() || handoffOwnerRef.current !== ownerScope || handoffSelectionRef.current !== nav.selected) {
        await removeMediaChatHandoff(token)
        return
      }
      navigate(buildMediaChatHandoffRoute(token))
    } catch {
      message.error(t('review:reviewPage.chatPrepareFailed', 'Could not prepare this source for Chat. Please try again.'))
      return
    }
    if (!isMediaCurrent() || handoffOwnerRef.current !== ownerScope || handoffSelectionRef.current !== nav.selected) return
    message.success(
      t(
        'review:reviewPage.chatPrepared',
        'Prepared chat with this media in the composer.'
      )
    )
  }, [
    fullContentReady,
    ownerScope,
    isMediaCurrent,
    nav.selectedContent,
    message,
    navigate,
    nav.selected,
    t
  ])

  const handleChatAboutMedia = useCallback(async () => {
    const boundaryRevision = handoffBoundaryRevision.current
    const lifetime = handoffLifetime.current
    if (!lifetime || lifetime.signal.aborted) return
    if (!nav.selected || !ownerScope || !isMediaCurrent()) return

    const idNum = Number(nav.selected.id)
    if (!Number.isFinite(idNum)) {
      message.warning(
        t(
          'review:reviewPage.chatAboutMediaInvalidId',
          'This media item does not have a numeric id yet.'
        )
      )
      return
    }
    try {
      const payload = {
        mediaId: String(nav.selected.id),
        mode: 'rag_media' as const,
        ownerScope
      }
      const token = await createMediaChatHandoff(payload)
      if (boundaryRevision !== handoffBoundaryRevision.current || lifetime.signal.aborted || !isMediaCurrent() || handoffOwnerRef.current !== ownerScope || handoffSelectionRef.current !== nav.selected) {
        await removeMediaChatHandoff(token)
        return
      }
      navigate(buildMediaChatHandoffRoute(token))
    } catch {
      message.error(t('review:reviewPage.chatPrepareFailed', 'Could not prepare this source for Chat. Please try again.'))
      return
    }
    if (!isMediaCurrent() || handoffOwnerRef.current !== ownerScope || handoffSelectionRef.current !== nav.selected) return
    try {
      if (typeof window !== 'undefined') {
        window.dispatchEvent(new CustomEvent('tldw:focus-composer'))
      }
    } catch {
      // ignore
    }
    message.success(
      t(
        'review:reviewPage.chatAboutMediaRagSent',
        'Opened media-scoped RAG chat.'
      )
    )
  }, [nav.selected, ownerScope, isMediaCurrent, navigate, message, t])

  const handleGenerateFlashcardsFromMedia = useCallback(
    async (payload: {
      text: string
      sourceId?: string
      sourceTitle?: string
    }) => {
      const sourceText = String(payload.text || "")
      if (!sourceText.trim()) {
        message.warning(
          t("review:mediaPage.generateFlashcardsEmpty", {
            defaultValue: "No content available to generate flashcards."
          })
        )
        return
      }

      try {
        await transferFlashcards(() => ({
          text: sourceText,
          sourceType: "media",
          sourceId:
            payload.sourceId ||
            (nav.selected?.id != null ? String(nav.selected.id) : undefined),
          sourceTitle: payload.sourceTitle || nav.selected?.title || undefined
        }), { navigate })
      } catch (error) {
        if (!(error instanceof Error && error.name === "AbortError")) message.error(error instanceof Error ? error.message : "The transfer could not be opened. Reopen it from this source.")
      }
    },
    [message, navigate, nav.selected, t, transferFlashcards]
  )

  const handleCreateStudyPackFromMedia = useCallback(async () => {
    if (!ownerScope || !isMediaCurrent()) return
    const selectedMedia = nav.selected?.kind === "media" ? nav.selected : null
    const mediaTitle = selectedMedia?.title?.trim() || ""
    const mediaId = selectedMedia?.id

    if (!mediaTitle || mediaId == null) {
      message.warning(
        t("review:mediaPage.studyPackMissingSelection", {
          defaultValue: "Select media before creating a study pack."
        })
      )
      return
    }

    try {
      await transferStudyPack(() => {
        const currentSelection = handoffSelectionRef.current
        if (!isMediaCurrent() || handoffOwnerRef.current !== ownerScope ||
          currentSelection?.kind !== 'media' || String(currentSelection.id) !== String(mediaId)) {
          throw new Error("The source account or selection changed. Reopen this media before transferring.")
        }
        return {
          title: mediaTitle,
          sourceItems: [{ sourceType: "media", sourceId: String(mediaId), sourceTitle: mediaTitle }]
        }
      }, { navigate })
    } catch (error) {
      if (!(error instanceof Error && error.name === "AbortError")) message.error(error instanceof Error ? error.message : "The study pack transfer could not be opened. Your source is unchanged.")
    }
  }, [isMediaCurrent, message, nav.selected, navigate, ownerScope, t, transferStudyPack])

  const handleCreateNoteWithContent = useCallback(async (noteContent: string, title: string) => {
    try {
      const created = await bgRequest<any>({
        path: '/api/v1/notes/' as any,
        method: 'POST' as any,
        headers: { 'Content-Type': 'application/json' },
        body: {
          title: title,
          content: noteContent,
          keywords: nav.selected?.keywords || []
        }
      })
      const createdId = created?.id ?? created?.note_id ?? created?.data?.id
      message.success('Note created successfully')
      navigate(createdId != null ? `/notes?note=${encodeURIComponent(String(createdId))}` : '/notes')
    } catch (err) {
      console.error('Failed to create note:', err)
      message.error('Failed to create note')
    }
  }, [nav.selected, message, navigate])

  const handleAskSelectedKnowledge = useCallback(() => {
    if (!nav.selected || nav.selected.kind !== 'media' || !isMediaCurrent()) return
    const numId = Number(nav.selected.id)
    if (!Number.isSafeInteger(numId) || numId <= 0) return
    navigate(buildKnowledgeMediaScopePath([numId]))
  }, [isMediaCurrent, nav.selected, navigate])

  const handleResearchSelectedSource = useCallback(async () => {
    if (!nav.selected || nav.selected.kind !== 'media' || !ownerScope || !isMediaCurrent()) return
    const numId = Number(nav.selected.id)
    if (!Number.isSafeInteger(numId) || numId <= 0) return
    try {
      const payload = buildKnowledgeQaWorkspacePrefill({
        threadId: null,
        query: '',
        answer: null,
        citations: [],
        results: [
          {
            metadata: {
              media_id: numId,
              title: nav.selected.title || `Media ${numId}`,
              source_type: nav.selected.raw?.type ?? nav.selected.meta?.type ?? 'document'
            }
          }
        ]
      })
      await queueResearchWorkspacePrefill(payload, ownerScope)
      if (!isMediaCurrent()) return
      navigate('/research-workspace')
    } catch {
      if (isMediaCurrent()) {
        message.error(
          t('review:mediaPage.researchPrepareError', {
            defaultValue:
              'Could not prepare these sources for Research Workspace. Please try again.'
          })
        )
      }
    }
  }, [isMediaCurrent, message, nav.selected, navigate, ownerScope, t])

  const { handleOpenSelectionInMultiReview } = selection
  const handleOpenInMultiReview = useCallback(() => {
    if (!nav.selected || nav.selected.kind !== 'media') return
    void handleOpenSelectionInMultiReview([nav.selected])
  }, [nav.selected, handleOpenSelectionInMultiReview])

  const handleSendAnalysisToChat = useCallback(async (text: string) => {
    const boundaryRevision = handoffBoundaryRevision.current
    const lifetime = handoffLifetime.current
    if (!lifetime || lifetime.signal.aborted) return
    if (!ownerScope || !isMediaCurrent()) return
    if (!text.trim()) {
      message.warning(t('review:reviewPage.nothingToSend', 'Nothing to send'))
      return
    }
    try {
      const payload = {
        mediaId: nav.selected ? String(nav.selected.id) : undefined,
        title: nav.selected?.title || 'Analysis',
        content: `Please review this analysis and continue the discussion:\n\n${text}`,
        ownerScope,
        mode: 'normal' as const
      }
      const token = await createMediaChatHandoff(payload)
      if (boundaryRevision !== handoffBoundaryRevision.current || lifetime.signal.aborted || !isMediaCurrent() || handoffOwnerRef.current !== ownerScope || handoffSelectionRef.current !== nav.selected) {
        await removeMediaChatHandoff(token)
        return
      }
      navigate(buildMediaChatHandoffRoute(token))
    } catch {
      message.error(t('review:reviewPage.chatPrepareFailed', 'Could not prepare this source for Chat. Please try again.'))
      return
    }
    message.success(t('review:reviewPage.sentToChat', 'Sent to chat'))
  }, [nav.selected, ownerScope, isMediaCurrent, navigate, message, t])

  const handleRefreshMedia = useCallback(async () => {
    await nav.handleRefreshMedia(showNavigationPanel, () => {
      void refetchNavigation()
    })
  }, [nav, showNavigationPanel, refetchNavigation])

  // When the library is truly empty (no results, no search/filters active, not loading),
  // render a single-column centered onboarding view instead of the two-column split.
  // A failed load is not an empty library: show the error and Retry instead (review F3).
  const isEmptyLibrary =
    !search.searchFailed &&
    !selection.bulkSelectionMode &&
    selection.bulkSelectedItems.length === 0 &&
    search.activeTotalCount === 0 &&
    displayResults.length === 0 &&
    !search.availableMediaTypes?.length &&
    !nav.selected &&
    !nav.pendingInitialMediaId &&
    !getMediaPermalinkIdFromSearch(location.search) &&
    !hasActiveFilters &&
    !search.query?.trim() &&
    !search.isLoading &&
    !search.isFetching

  const trashNavigation = (
    <button
      type="button"
      onClick={() => navigate('/media-trash')}
      className="inline-flex h-7 items-center gap-1 rounded-md border border-border px-2 text-[11px] text-text-muted hover:bg-surface2 hover:text-text"
      aria-label={t('review:mediaPage.openTrash', { defaultValue: 'Trash' })}
      title={t('review:mediaPage.openTrash', { defaultValue: 'Trash' })}
    >
      <Trash2 className="h-3.5 w-3.5" />
      {t('review:mediaPage.openTrash', { defaultValue: 'Trash' })}
    </button>
  )

  const staleSelectionNotice = nav.staleSelectionNotice ? (
    <div
      className="mx-3 mt-3 rounded-md border border-border bg-surface2 px-3 py-2 text-sm text-text"
      data-testid="media-stale-selection-notice"
    >
      {nav.staleSelectionNotice}
    </div>
  ) : null

  const emptyLibraryView = (
      <div
        className="relative flex min-h-0 flex-1 overflow-auto bg-bg"
      >
        <div className="flex flex-1 items-center justify-center p-8">
          <div className="max-w-lg w-full">
            <h1 className="mb-3 px-4 text-center text-base font-semibold text-text">
              {t('review:mediaPage.mediaInspector', { defaultValue: 'Media Inspector' })}
            </h1>
            <div className="mb-3 flex flex-wrap justify-center gap-2">
              <button type="button" onClick={() => requestQuickIngestOpen({ source: 'manual' })} className="min-h-[44px] rounded-md border border-primary bg-primary px-3 text-sm font-medium text-primary-foreground hover:bg-primaryStrong">
                {t('review:mediaPage.addMedia', { defaultValue: 'Add media' })}
              </button>
              <button
                type="button"
                onClick={() => setCollectionManagerOpen(true)}
                className="rounded border border-border bg-surface px-2 py-1 text-xs text-text hover:bg-surface2"
              >
                {t('review:mediaPage.manageCollections', { defaultValue: 'Manage collections' })}
              </button>
              {trashNavigation}
            </div>
            {staleSelectionNotice}
            <React.Suspense fallback={null}>
              <LazyMediaIngestJobsPanel />
            </React.Suspense>
            <ResultsList
              results={displayResults}
              selectedId={null}
              onSelect={NOOP_ON_SELECT}
              totalCount={search.activeTotalCount}
              loadedCount={displayResults.length}
              isLoading={false}
              hasActiveFilters={false}
              searchQuery=""
              onClearSearch={() => {}}
              onClearFilters={() => {}}
              onOpenQuickIngest={(detail) => {
                requestQuickIngestOpen(detail)
              }}
              favorites={selection.favoritesSet}
              onToggleFavorite={selection.toggleFavorite}
              selectionMode={false}
              selectedIds={EMPTY_SELECTED_IDS}
              onToggleSelected={NOOP_ON_SELECT}
              readingProgress={selection.readingProgressMap}
              viewMode="standard"
              onViewModeChange={() => {}}
            />
          </div>
        </div>
      </div>
    )

  if (activeViewMode === 'compare') {
    return (
      <div className="flex min-h-0 flex-1 flex-col bg-bg" data-testid="media-compare-view">
        <div className="shrink-0 flex items-center justify-between gap-2 border-b border-border bg-surface px-4 py-2">
          <div className="flex items-center gap-2">
            <h1 className="m-0 text-sm font-semibold text-text">
              {t('review:mediaPage.compareModeTitle', { defaultValue: 'Compare & Batch Review' })}
            </h1>
          </div>
          <div
            className="inline-flex items-center rounded-md border border-border bg-surface2 p-0.5"
            role="group"
            aria-label={t('review:mediaPage.viewModeLabel', { defaultValue: 'Media workspace view' })}
            data-testid="media-view-mode-switch"
          >
            <button
              type="button"
              onClick={() => setActiveViewMode('inspector')}
              aria-pressed={false}
              className="rounded px-2.5 py-1 text-xs font-medium text-text-muted hover:text-text"
              data-testid="media-view-mode-inspector"
            >
              {t('review:mediaPage.inspectorMode', { defaultValue: 'Inspector' })}
            </button>
            <button
              type="button"
              onClick={() => setActiveViewMode('compare')}
              aria-pressed={true}
              className="rounded bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground"
              data-testid="media-view-mode-compare"
            >
              {t('review:mediaPage.compareMode', { defaultValue: 'Compare' })}
            </button>
          </div>
        </div>
        <div className="min-h-0 flex-1 overflow-hidden">
          <React.Suspense
            fallback={
              <div className="flex h-full items-center justify-center text-sm text-text-muted">
                {t('common:loading.title', { defaultValue: 'Loading...' })}
              </div>
            }
          >
            <LazyMediaReviewPage
              initialFilters={{
                query: search.query,
                types: search.mediaTypes,
                keywordTokens: search.keywordTokens,
                excludeKeywordTokens: search.excludeKeywordTokens,
                sortBy: search.sortBy,
                dateRange: search.dateRange,
                collectionId: serverCollectionFilterId,
                favoritesOnly: selection.showFavoritesOnly,
                favoriteIds: selection.favorites,
                page: search.page,
                pageSize: search.pageSize
              }}
            />
          </React.Suspense>
        </div>
      </div>
    )
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <MediaCollectionManager
        key={ownerScope || 'unverified'}
        selection={selection}
        open={collectionManagerOpen}
        onOpenChange={setCollectionManagerOpen}
        hideTrigger
      />
      {isEmptyLibrary && !nav.detailFetchError && !nav.detailLoading ? emptyLibraryView : (
    <div
      className="relative flex flex-col md:flex-row min-h-0 min-w-0 flex-1 overflow-hidden bg-bg"
    >
      <div className="md:hidden flex shrink-0 border-b border-border bg-surface">
        <button
          ref={backButton}
          type="button"
          onClick={backToResults}
          aria-pressed={mobileTab === 1}
          className={`flex-1 min-h-[44px] text-sm font-medium ${
            mobileTab === 1 ? 'border-b-2 border-primary text-primaryStrong' : 'text-text-muted'
          }`}
        >
          {t('review:mediaPage.resultsView', { defaultValue: 'Results' })}
        </button>
        <button
          type="button"
          onClick={showContent}
          aria-pressed={mobileTab === 2}
          className={`flex-1 min-h-[44px] text-sm font-medium ${
            mobileTab === 2 ? 'border-b-2 border-primary text-primaryStrong' : 'text-text-muted'
          }`}
        >
          {t('review:mediaPage.contentView', { defaultValue: 'Content' })}
        </button>
      </div>
      {/* Only the inner rail should scroll. A scrollable outer clip can move the sticky bulk toolbar out of view. */}
      <div
        data-testid="inspector-results-view"
        hidden={isMobile && mobileTab !== 1}
        className={`relative bg-surface border-r border-border flex flex-1 md:flex-none h-full min-h-0 min-w-0 flex-col transition-[width] duration-300 ease-in-out overflow-clip ${
          !isMobile && viewPrefs.sidebarCollapsedValue ? 'w-0' : 'w-full md:w-[22rem] lg:w-[25rem]'
        }`}
        style={{
          display: isMobile && mobileTab !== 1 ? 'none' : undefined
        }}
      >
        <div
          className="flex h-full min-h-0 flex-1 flex-col bg-surface overflow-y-auto"
          hidden={!isMobile && viewPrefs.sidebarCollapsedValue}
          aria-hidden={!isMobile && viewPrefs.sidebarCollapsedValue}>
          {selection.bulkSelectionMode ? (
            <>
              <div className="flex flex-wrap gap-2 border-b border-border p-2 shrink-0">
                <MediaKnowledgeActions
                  navigate={navigate}
                  key={selection.bulkSelectedMediaItems.map((item) => item.id).join(",")}
                  selection
                  items={selection.bulkSelectedMediaItems}
                  isCurrent={isMediaCurrent}
                />
              </div>
              <React.Suspense fallback={null}>
                <LazyMediaBulkToolbar
                deleteDisabledReason={selection.bulkSelectedMediaItems.length > 0 ? deleteDisabledReason : undefined}
                selection={{
                  ...selection,
                  handleSelectAllVisibleItems
                }}
                t={t}
                />
              </React.Suspense>
            </>
          ) : null}

          {/* Header */}
          <div className="shrink-0 border-b border-border/80 bg-surface px-4 py-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h1 className="m-0 text-text text-base font-semibold">
                {t('review:mediaPage.mediaInspector', { defaultValue: 'Media Inspector' })}
              </h1>
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className="text-[11px] font-medium tabular-nums text-text-muted"
                  aria-live="polite"
                  aria-atomic="true"
                >
                  <span aria-hidden="true">
                    {displayResults.length} / {search.activeTotalCount}
                  </span>
                  <span className="sr-only">
                    {t('review:mediaPage.resultsCountStatus', {
                      defaultValue: 'Showing {{shown}} of {{total}} items',
                      shown: displayResults.length,
                      total: search.activeTotalCount
                    })}
                  </span>
                </span>
                <button
                  type="button"
                  onClick={() => requestQuickIngestOpen({ source: 'manual' })}
                  className="inline-flex h-7 items-center rounded-md border border-primary bg-primary px-2 text-xs font-medium text-primary-foreground hover:bg-primaryStrong"
                >
                  {t('review:mediaPage.addMedia', { defaultValue: 'Add media' })}
                </button>
                {trashNavigation}
                <button
                  type="button"
                  onClick={selection.handleToggleBulkSelectionMode}
                  className={`inline-flex h-7 items-center gap-1 rounded-md border px-2 text-[11px] ${
                    selection.bulkSelectionMode
                      ? 'border-primary bg-primary/10 text-primaryStrong'
                      : 'border-border text-text-muted hover:bg-surface2 hover:text-text'
                  }`}
                  data-testid="media-bulk-mode-toggle"
                  aria-pressed={selection.bulkSelectionMode}
                >
                  {selection.bulkSelectionMode ? (
                    <CheckSquare className="h-3.5 w-3.5" />
                  ) : (
                    <Square className="h-3.5 w-3.5" />
                  )}
                  {t('review:mediaPage.bulkMode', { defaultValue: 'Bulk' })}
                </button>
              </div>
            </div>

            <div className="mt-2 flex items-center justify-between gap-2">
              <div
                className="inline-flex items-center rounded-md border border-border bg-surface2/70 p-0.5"
                role="group"
                aria-label={t('review:mediaPage.viewModeLabel', { defaultValue: 'Media workspace view' })}
                data-testid="media-view-mode-switch"
              >
                <button
                  type="button"
                  onClick={() => setActiveViewMode('inspector')}
                  aria-pressed={true}
                  className="rounded bg-primary px-2 py-0.5 text-[11px] font-medium text-primary-foreground"
                  data-testid="media-view-mode-inspector"
                >
                  {t('review:mediaPage.inspectorMode', { defaultValue: 'Inspector' })}
                </button>
                <button
                  type="button"
                  onClick={() => setActiveViewMode('compare')}
                  aria-pressed={false}
                  className="rounded px-2 py-0.5 text-[11px] font-medium text-text-muted hover:text-text"
                  data-testid="media-view-mode-compare"
                >
                  {t('review:mediaPage.compareMode', { defaultValue: 'Compare' })}
                </button>
              </div>
              <button
                type="button"
                onClick={() => setCollectionManagerOpen(true)}
                className="rounded border border-border bg-surface px-2 py-1 text-xs text-text hover:bg-surface2"
              >
                {t('review:mediaPage.manageCollections', { defaultValue: 'Manage collections' })}
              </button>
            </div>
          </div>

          <div className="shrink-0">
            <React.Suspense fallback={null}>
              <LazyMediaIngestJobsPanel />
            </React.Suspense>
          </div>

          {/* Controls: Find Media */}
          <div
            data-testid="inspector-filter-controls"
            className="shrink-0 border-b border-border/80">
            {/* Find Media */}
            <div className="bg-surface px-4 py-2.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="px-1 py-0.5 text-xs font-medium text-text">
                  {t('review:mediaPage.findMedia', { defaultValue: 'Find media' })}
                </span>
                <div className="flex items-center gap-1">
                  <button
                  type="button"
                  onClick={() => search.setSearchCollapsed((prev) => !prev)}
                  className="inline-flex h-7 w-7 items-center justify-center rounded-md text-text-muted hover:bg-surface2 hover:text-text"
                  aria-expanded={!search.searchCollapsed}
                  aria-controls="media-search-panel"
                  aria-label={
                    search.searchCollapsed
                      ? t('review:mediaPage.expandFindMediaPanel', { defaultValue: 'Expand find media panel' })
                      : t('review:mediaPage.collapseFindMediaPanel', { defaultValue: 'Collapse find media panel' })
                  }
                >
                    <ChevronDown
                  className={`w-4 h-4 transition-transform ${search.searchCollapsed ? '' : 'rotate-180'}`}
                />
                  </button>
                </div>
              </div>
              {!search.searchCollapsed && (
                <div
                id="media-search-panel"
                className="space-y-2 pb-0.5"
                onKeyDown={handleKeyPress}
              >
                  <SearchBar
                  value={search.query}
                  onChange={search.setQuery}
                  placeholder={
                    search.searchMode === 'metadata'
                      ? t('review:mediaPage.searchPlaceholderMetadata', {
                          defaultValue: 'Narrow metadata matches by title/content'
                        })
                      : undefined
                  }
                  inputRef={search.searchInputRef}
                  hasActiveFilters={hasActiveFilters}
                  onClearAll={resetAllFilters}
                />
                  {/* Metadata search needs a filter; typed text only narrows its
                      matches (2026-12-11 review F19). */}
                  {search.searchMode === 'metadata' &&
                    search.query.trim() &&
                    normalizeMetadataSearchFilters(search.metadataFilters).length === 0 && (
                      <p className="m-0 text-xs text-text-muted" data-testid="media-metadata-query-hint">
                        {t('review:mediaPage.metadataQueryNeedsFilter', {
                          defaultValue: 'Add a metadata filter to search. “{{query}}” then narrows the matches.',
                          query: search.query.trim()
                        })}
                      </p>
                    )}
                  <FilterChips
                  mediaTypes={search.mediaTypes}
                  keywords={search.keywordTokens}
                  excludedKeywords={search.excludeKeywordTokens}
                  showFavoritesOnly={selection.showFavoritesOnly}
                  activeCollectionName={selection.activeCollection?.name || null}
                  searchModeLabel={
                    search.searchMode === 'metadata'
                      ? t('review:mediaPage.searchModeMetadata', { defaultValue: 'Metadata' })
                      : search.searchMode === 'semantic'
                        ? t('review:mediaPage.searchModeSemantic', { defaultValue: 'Semantic' })
                        : null
                  }
                  dateRangeLabel={
                    search.dateRange.startDate || search.dateRange.endDate
                      ? `${search.dateRange.startDate || '…'} – ${search.dateRange.endDate || '…'}`
                      : null
                  }
                  exactPhrase={search.exactPhrase}
                  sortLabel={search.sortBy !== 'relevance' ? search.sortBy : null}
                  activeFilterCount={activeFilterCount}
                  onRemoveMediaType={(type) => {
                    search.setMediaTypes((prev) => prev.filter((t) => t !== type))
                    search.setPage(1)
                  }}
                  onRemoveKeyword={(keyword) => {
                    search.setKeywordTokens((prev) => prev.filter((k) => k !== keyword))
                    search.setPage(1)
                  }}
                  onRemoveExcludedKeyword={(keyword) => {
                    search.setExcludeKeywordTokens((prev) => prev.filter((k) => k !== keyword))
                    search.setPage(1)
                  }}
                  onToggleFavorites={() => {
                    selection.setShowFavoritesOnly(false)
                    search.setPage(1)
                  }}
                  onClearCollection={() => {
                    selection.setActiveCollectionId(null)
                    search.setPage(1)
                  }}
                  onResetSearchMode={() => {
                    search.setSearchMode('full_text')
                    search.setPage(1)
                  }}
                  onClearDateRange={() => {
                    search.setDateRange({ startDate: null, endDate: null })
                    search.setPage(1)
                  }}
                  onClearExactPhrase={() => {
                    search.setExactPhrase('')
                    search.setPage(1)
                  }}
                  onClearSort={() => {
                    search.setSortBy('relevance')
                    search.setPage(1)
                  }}
                  onClearAll={resetAllFilters}
                />
                  <button
                  type="button"
                  onClick={search.handleSearch}
                  data-testid="media-search-submit"
                  className="w-full rounded-lg bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground shadow-sm transition-colors hover:bg-primaryStrong"
                >
                    {t('review:mediaPage.search', { defaultValue: 'Search' })}
                  </button>
                  <a
                    href="#media-results-region"
                    onClick={(event) => {
                      event.preventDefault()
                      document.getElementById('media-results-region')?.focus()
                    }}
                    className="sr-only focus:not-sr-only focus:block focus:rounded focus:bg-surface focus:px-3 focus:py-1.5 focus:text-sm focus:text-text focus:shadow-card"
                  >
                    {t('review:mediaPage.skipToResults', { defaultValue: 'Skip to results' })}
                  </a>
                  <FilterPanel
                  searchMode={search.searchMode}
                  onSearchModeChange={(nextMode) => {
                    if (nextMode === search.searchMode) return
                    search.setSearchMode(nextMode)
                    if (nextMode === 'metadata') {
                      search.setKinds({ media: true, notes: false })
                    }
                    search.setPage(1)
                  }}
                  mediaTypes={search.availableMediaTypes}
                  selectedMediaTypes={search.mediaTypes}
                  onMediaTypesChange={search.setMediaTypes}
                  sortBy={search.sortBy}
                  onSortByChange={(nextSort) => {
                    search.setSortBy(nextSort)
                    search.setPage(1)
                  }}
                  dateRange={search.dateRange}
                  onDateRangeChange={(nextDateRange) => {
                    search.setDateRange(nextDateRange)
                    search.setPage(1)
                  }}
                  exactPhrase={search.exactPhrase}
                  onExactPhraseChange={(nextExactPhrase) => {
                    search.setExactPhrase(nextExactPhrase)
                    search.setPage(1)
                  }}
                  searchFields={search.searchFields}
                  onSearchFieldsChange={(nextFields) => {
                    search.setSearchFields(nextFields)
                    search.setPage(1)
                  }}
                  enableBoostFields={search.enableBoostFields}
                  onEnableBoostFieldsChange={(enabled) => {
                    search.setEnableBoostFields(enabled)
                    search.setPage(1)
                  }}
                  boostFields={search.boostFields}
                  onBoostFieldsChange={(nextBoostFields) => {
                    search.setBoostFields(nextBoostFields)
                    search.setPage(1)
                  }}
                  metadataFilters={search.metadataFilters}
                  onMetadataFiltersChange={(nextFilters) => {
                    search.setMetadataFilters(nextFilters)
                    search.setPage(1)
                  }}
                  metadataMatchMode={search.metadataMatchMode}
                  onMetadataMatchModeChange={(mode) => {
                    search.setMetadataMatchMode(mode)
                    search.setPage(1)
                  }}
                  metadataValidationError={search.metadataValidationError}
                  selectedKeywords={search.keywordTokens}
                  onKeywordsChange={(kws) => {
                    search.setKeywordTokens(kws)
                    search.setPage(1)
                  }}
                  selectedExcludedKeywords={search.excludeKeywordTokens}
                  onExcludedKeywordsChange={(kws) => {
                    search.setExcludeKeywordTokens(kws)
                    search.setPage(1)
                  }}
                  keywordOptions={search.keywordOptions}
                  keywordSourceMode={search.keywordSourceMode}
                  onKeywordSearch={search.loadKeywordSuggestions}
                  showFavoritesOnly={selection.showFavoritesOnly}
                  onShowFavoritesOnlyChange={(show) => {
                    selection.setShowFavoritesOnly(show)
                    search.setPage(1)
                  }}
                  favoritesCount={selection.favoritesSet.size}
                  activeFilterCount={activeFilterCount}
                  onClearAll={resetAllFilters}
                  collapsed={viewPrefs.filtersCollapsedValue}
                  onToggleCollapsed={() => void viewPrefs.setFiltersCollapsed(!viewPrefs.filtersCollapsedValue)}
                />
                  <div className="space-y-2 rounded-md border border-border/80 bg-surface2/60 px-2.5 py-2">
                    <div className="flex items-center gap-2">
                      <label
                      htmlFor="media-collection-filter"
                      className="text-[11px] font-medium text-text-muted"
                    >
                        {t('review:mediaPage.collectionFilterLabel', {
                        defaultValue: 'Collection'
                      })}
                      </label>
                      <select
                      id="media-collection-filter"
                      value={selection.activeCollectionId || ''}
                      onChange={(event) => {
                        const nextValue = event.target.value.trim()
                        selection.setActiveCollectionId(nextValue || null)
                        search.setPage(1)
                      }}
                      className="h-7 flex-1 rounded border border-border bg-surface px-2 text-[11px] text-text"
                      data-testid="media-collection-filter"
                    >
                        <option value="">
                          {t('review:mediaPage.collectionAll', {
                          defaultValue: 'All items'
                        })}
                        </option>
                        {selection.mediaCollections.map((collection) => (
                          <option key={collection.id} value={collection.id}>
                            {collection.name} ({collection.itemIds.length})
                          </option>
                        ))}
                      </select>
                    </div>
                    {selection.activeCollection ? (
                      <div className="flex items-center justify-between gap-2">
                        <p className="text-[11px] text-text-muted">
                          {t('review:mediaPage.collectionItemsVisible', {
                          defaultValue: '{{count}} item(s) in this collection.',
                          count: selection.activeCollection.itemIds.length
                        })}
                        </p>
                        <button
                        type="button"
                        onClick={() => {
                          void selection.handleOpenCollectionInMultiReview()
                        }}
                        className="rounded border border-border px-2 py-1 text-[11px] font-medium text-text hover:bg-surface"
                        data-testid="media-collection-open-multi"
                      >
                          {t('review:mediaPage.collectionOpenMultiReview', {
                          defaultValue: 'Open in Compare'
                        })}
                        </button>
                      </div>
                    ) : (
                      <p className="text-[11px] text-text-muted">
                        {t('review:mediaPage.collectionHint', {
                        defaultValue:
                          'Create collections from bulk selection to organize related items.'
                      })}
                      </p>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
          {/* end Controls wrapper */}

          <FeatureHint featureKey="media-inspector-batch" show={selection.bulkSelectionMode} title={t('review:mediaPage.batchHintTitle', { defaultValue: 'Review a batch' })} description={t('review:mediaPage.batchHintDescription', { defaultValue: 'Add media accepts multiple URLs or files. Select across pages, then open your saved Media selection to review it together.' })} />

          {/* Results + pagination flow (single scroller in left rail) */}
          <div
            className="flex flex-1 flex-col bg-surface overflow-hidden"
            style={{ minHeight: sidebarDimensions.sidebarResultsPanelMinHeightPx }}
          >
            <div
              id="media-results-region"
              role="region"
              aria-label={t('review:mediaPage.results', { defaultValue: 'Results' })}
              tabIndex={-1}
              className="min-h-0 flex-1 overflow-y-auto focus:outline-none"
            >
              <ResultsList
                results={displayResults}
                selectedId={nav.selected?.id || null}
                onSelect={handleResultsSelect}
                totalCount={search.activeTotalCount}
                loadedCount={displayResults.length}
                isLoading={search.isLoading || search.isFetching}
                showFirstIngestTutorial={isEmptyLibrary}
                hasActiveFilters={hasActiveFilters}
                loadError={search.searchFailed}
                onRetry={() => void search.refetch()}
                searchQuery={search.query}
                onClearSearch={() => {
                  search.setQuery('')
                }}
                onClearFilters={resetAllFilters}
                onOpenQuickIngest={(detail) => {
                  requestQuickIngestOpen(detail)
                }}
                favorites={selection.favoritesSet}
                onToggleFavorite={selection.toggleFavorite}
                selectionMode={selection.bulkSelectionMode}
                selectedIds={selection.bulkSelectedIdSet}
                onToggleSelected={selection.toggleBulkItemSelection}
                readingProgress={selection.readingProgressMap}
                viewMode={viewPrefs.resultsViewMode === 'compact' ? 'compact' : 'standard'}
                onViewModeChange={(mode) => void viewPrefs.setResultsViewMode(mode)}
              />
            </div>
            <div className="shrink-0 border-t border-border bg-surface">
              <Pagination
                currentPage={search.page}
                totalPages={search.totalPages}
                onPageChange={search.setPage}
                totalItems={search.activeTotalCount}
                itemsPerPage={search.pageSize}
                currentItemsCount={displayResults.length}
                pageSizeOptions={[20, 50, 100]}
                onItemsPerPageChange={(nextPageSize) => {
                  if (nextPageSize === search.pageSize) return
                  search.setPageSize(nextPageSize)
                  search.setPage(1)
                }}
              />
              {/* Keyboard shortcuts hint */}
              <div className="border-t border-border px-4 py-1.5 flex items-center justify-center">
                <button
                  type="button"
                  onClick={() => keyboard.setShortcutsOverlayOpen(true)}
                  className="inline-flex items-center gap-1.5 text-xs text-text-muted hover:text-text transition-colors"
                  title={t('review:shortcuts.pressForHelp', { defaultValue: 'Press ? for keyboard shortcuts' })}
                >
                  <kbd className="inline-flex items-center justify-center min-w-[18px] h-5 px-1 text-[10px] font-mono bg-surface2 border border-border rounded text-text-muted">
                    ?
                  </kbd>
                  <span>
                    {t('review:shortcuts.forKeyboardShortcuts', { defaultValue: 'for shortcuts' })}
                  </span>
                </button>
              </div>
            </div>
          </div>

          {hasJumpTo && (
            <div className="shrink-0 border-t border-border bg-surface px-4 py-2.5">
              <button
                type="button"
                onClick={() => viewPrefs.setJumpToCollapsed((prev) => !prev)}
                className="flex w-full items-center justify-between rounded-md px-1 py-1 text-sm font-medium text-text hover:bg-surface2/60"
                aria-expanded={!viewPrefs.jumpToCollapsed}
                aria-controls="media-jump-bottom-panel"
              >
                <span>
                  {t('review:mediaPage.jumpTo', { defaultValue: 'Jump to' })}
                </span>
                <ChevronDown
                  className={`w-4 h-4 transition-transform ${viewPrefs.jumpToCollapsed ? '' : 'rotate-180'}`}
                />
              </button>
              {!viewPrefs.jumpToCollapsed && (
                <div
                  id="media-jump-bottom-panel"
                  className="mt-2 overflow-y-auto pr-1"
                >
                  <React.Suspense fallback={null}>
                    <LazyJumpToNavigator
                      results={displayResults.map((r) => ({ id: r.id, title: r.title }))}
                      selectedId={nav.selected?.id || null}
                      onSelect={(id) => {
                        const item = displayResults.find((r) => r.id === id)
                        if (item) nav.setSelected(item)
                      }}
                      maxButtons={12}
                      showLabel={false}
                    />
                  </React.Suspense>
                </div>
              )}
            </div>
          )}

          <div
            className="shrink-0 border-t border-border bg-surface"
            data-testid="media-sidebar-bottom-utilities"
          >
            <button
              type="button"
              onClick={() => viewPrefs.setLibraryToolsCollapsed(!viewPrefs.libraryToolsCollapsedValue)}
              className="flex w-full items-center justify-between px-4 py-3 text-sm font-medium text-text hover:bg-surface2/40 hover:text-text"
              aria-expanded={!viewPrefs.libraryToolsCollapsedValue}
              aria-controls="media-library-tools-panel"
              data-testid="media-library-tools-toggle"
            >
              <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-text-muted">
                {t('review:mediaPage.libraryTools', { defaultValue: 'Library tools' })}
              </span>
              <ChevronDown
                className={`h-4 w-4 text-text-muted transition-transform ${
                  viewPrefs.libraryToolsCollapsedValue ? '' : 'rotate-180'
                }`}
              />
            </button>

            {!viewPrefs.libraryToolsCollapsedValue && (
              <div id="media-library-tools-panel">
                <React.Suspense fallback={null}>
                  <LazyMediaLibraryStatsPanel
                    results={displayResults}
                    totalCount={search.activeTotalCount}
                    storageUsage={selection.libraryStorageUsage}
                    defaultExpanded
                  />
                </React.Suspense>
              </div>
            )}
          </div>
          <div
            className="shrink-0 border-t border-border/50 bg-surface2/40"
            style={{ height: `${viewPrefs.MEDIA_SIDEBAR_END_BUFFER_PX}px` }}
            aria-hidden="true"
            data-testid="media-sidebar-end-buffer"
          />
        </div>
      </div>

      {/* Collapse Button */}
      <button
        onClick={() => viewPrefs.setSidebarCollapsed(!viewPrefs.sidebarCollapsedValue)}
        className={`hidden md:flex absolute inset-y-0 z-20 w-6 shrink-0 self-stretch bg-surface border-r border-border hover:bg-surface2 flex items-center justify-center group transition-colors md:relative md:inset-auto md:z-auto ${
          viewPrefs.sidebarCollapsedValue ? 'left-0' : 'left-[calc(100%-1.5rem)]'
        } md:left-auto`}
        aria-label={viewPrefs.sidebarCollapsedValue ? 'Expand sidebar' : 'Collapse sidebar'}
      >
        <div className="flex items-center justify-center w-full h-full">
          {viewPrefs.sidebarCollapsedValue ? (
            <ChevronRight className="w-4 h-4 text-text-subtle group-hover:text-text" />
          ) : (
            <ChevronLeft className="w-4 h-4 text-text-subtle group-hover:text-text" />
          )}
        </div>
      </button>

      {/* Main Content Area */}
      <div hidden={isMobile && mobileTab !== 2} style={{ display: isMobile && mobileTab !== 2 ? 'none' : undefined }} data-testid="inspector-content-view" className="flex-1 flex min-h-0 min-w-0 flex-col">
        <div className="flex-1 flex min-h-0 min-w-0 flex-col md:flex-row">
          {showNavigationPanel ? (
            <div className="flex flex-col border-b md:border-b-0 md:border-r border-border bg-surface md:w-64 shrink-0 min-h-0">
              <React.Suspense fallback={null}>
                <LazyMediaSectionNavigator
                  nodes={navigationNodes}
                  selectedNodeId={selectedNavigationNodeId}
                  loading={isNavigationLoading}
                  error={navigationError}
                  onRetry={() => {
                    void refetchNavigation()
                  }}
                  onSelectNode={(node) => {
                    setSelectedNavigationNodeId(node.id)
                    setNavigationSelectionNonce((prev) => prev + 1)
                    pendingSectionSelectionTelemetryRef.current = {
                      nodeId: node.id,
                      startedAt: Date.now(),
                      source: 'user'
                    }
                    void persistNavigationSelection(node)
                  }}
                />
              </React.Suspense>
              <div className="shrink-0 border-t border-border bg-surface2/50 px-3 py-2 flex flex-col gap-1 text-[11px] text-text-muted">
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={viewPrefs.includeGeneratedFallbackValue}
                    onChange={(event) =>
                      handleGeneratedFallbackToggle(event.target.checked)
                    }
                    className="h-3.5 w-3.5 rounded border-border bg-surface"
                  />
                  <span>
                    {t('review:mediaNavigation.generatedFallback', {
                      defaultValue: 'Allow generated fallback structure'
                    })}
                  </span>
                </label>
                {navigationStatusLabel ? (
                  <span className="text-[10px] text-text-subtle">{navigationStatusLabel}</span>
                ) : null}
              </div>
            </div>
          ) : null}

          <div className="flex-1 flex flex-col min-h-0 min-w-0">
            {staleSelectionNotice}
            {nav.detailFetchError ? (
              <div
                className="mx-3 mt-3 rounded-md border border-warn/30 bg-warn/10 px-3 py-2 text-sm text-warn"
                role="alert"
                data-testid="media-detail-fetch-error"
              >
                <p className="m-0">{nav.detailFetchError.message}</p>
                <button
                  type="button"
                  onClick={nav.handleRetryDetailFetch}
                  disabled={nav.detailLoading}
                  className="mt-2 inline-flex items-center rounded border border-warn/40 bg-surface px-2 py-1 text-xs text-warn hover:bg-surface2"
                  data-testid="media-detail-fetch-retry"
                >
                  {t('common:retry', { defaultValue: 'Retry' })}
                </button>
              </div>
            ) : null}
            <ContentViewer
              selectedMedia={nav.selected}
              content={nav.selectedContent}
              mediaDetail={nav.selectedDetail}
              contentDisplayMode={normalizeRequestedMediaRenderMode(
                viewPrefs.navigationDisplayMode,
                viewPrefs.mediaRichRenderingEnabled
              )}
              resolvedContentFormat={effectiveContentFormat}
              showContentDisplayModeSelector={viewPrefs.mediaDisplayModeSelectorEnabled}
              allowRichRendering={viewPrefs.mediaRichRenderingEnabled}
              onContentDisplayModeChange={(mode) => {
                viewPrefs.setNavigationDisplayMode(
                  normalizeRequestedMediaRenderMode(mode, viewPrefs.mediaRichRenderingEnabled)
                )
              }}
              isDetailLoading={nav.detailLoading}
              onPrevious={handleFilteredPrevious}
              onNext={handleFilteredNext}
              hasPrevious={hasFilteredPrevious}
              hasNext={hasFilteredNext}
              currentIndex={filteredSelectedIndex}
              totalResults={displayResults.length}
              isLibraryEmpty={isEmptyLibrary}
              onChatWithMedia={handleChatWithMedia}
              chatWithMediaDisabledReason={chatWithMediaDisabledReason}
              onChatAboutMedia={handleChatAboutMedia}
              onAskKnowledge={nav.selected?.kind === 'media' ? handleAskSelectedKnowledge : undefined}
              onOpenResearch={nav.selected?.kind === 'media' ? handleResearchSelectedSource : undefined}
              onCreateStudyPack={nav.selected?.kind === 'media' ? handleCreateStudyPackFromMedia : undefined}
              onOpenShortcuts={() => keyboard.setShortcutsOverlayOpen(true)}
              onNavigate={(path) => navigate(path)}
              sectionsNavigatorToggle={
                navigationEnabled
                  ? {
                      open: viewPrefs.navigationPanelVisibleValue,
                      onToggle: () =>
                        handleNavigationPanelVisibilityChange(
                          !viewPrefs.navigationPanelVisibleValue
                        )
                    }
                  : undefined
              }
              onGenerateFlashcardsFromContent={handleGenerateFlashcardsFromMedia}
              onRefreshMedia={handleRefreshMedia}
              onKeywordsUpdated={(mediaId, keywords) => {
                nav.setSelected(current => current && current.id === mediaId ? { ...current, keywords } : current)
                search.refetch()
              }}
              onDeleteItem={nav.selected?.kind === 'note' || mediaCapabilities.canDelete ? selection.handleDeleteItem : undefined}
              deleteDisabledReason={nav.selected?.kind === 'media' ? deleteDisabledReason : undefined}
              onCreateNoteWithContent={handleCreateNoteWithContent}
              onOpenInMultiReview={handleOpenInMultiReview}
              onSendAnalysisToChat={handleSendAnalysisToChat}
              contentRef={viewPrefs.contentRef}
              navigationTarget={selectedNavigationTarget}
              navigationNodeTitle={selectedNavigationNode?.title || null}
              navigationPageCountHint={navigationPageCountHint}
              navigationSelectionNonce={navigationSelectionNonce}
            />
          </div>
        </div>
      </div>

      {/* Keyboard Shortcuts Overlay */}
      <React.Suspense fallback={null}>
        <LazyKeyboardShortcutsOverlay
          open={keyboard.shortcutsOverlayOpen}
          onClose={() => keyboard.setShortcutsOverlayOpen(false)}
        />
      </React.Suspense>
    </div>
      )}
    </div>
  )
}

export default ViewMediaPage
