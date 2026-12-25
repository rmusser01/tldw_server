import { mediaResultKey } from './types'
import { memo, useCallback, useState, useMemo } from 'react'
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Circle,
  Clock,
  Code2,
  FileText,
  Globe,
  Headphones,
  List,
  Loader2,
  Mail,
  Rows3,
  Star,
  Upload,
  User,
  Video
} from 'lucide-react'
import { Tooltip, Button, Input } from 'antd'

const renderMediaTypeIcon = (type?: string) => {
  const normalized = String(type || '').toLowerCase().trim()
  if (normalized === 'video' || normalized === 'youtube' || normalized === 'mp4') {
    return <Video className="w-4 h-4 text-primary shrink-0" aria-hidden="true" />
  }
  if (normalized === 'audio' || normalized === 'podcast' || normalized === 'mp3' || normalized === 'wav') {
    return <Headphones className="w-4 h-4 text-accent shrink-0" aria-hidden="true" />
  }
  if (normalized === 'epub' || normalized === 'ebook' || normalized === 'book') {
    return <BookOpen className="w-4 h-4 text-warn shrink-0" aria-hidden="true" />
  }
  if (normalized === 'html' || normalized === 'web' || normalized === 'url' || normalized === 'article' || normalized === 'web_document') {
    return <Globe className="w-4 h-4 text-accent shrink-0" aria-hidden="true" />
  }
  if (normalized === 'email') {
    return <Mail className="w-4 h-4 text-text-muted shrink-0" aria-hidden="true" />
  }
  if (normalized === 'code') {
    return <Code2 className="w-4 h-4 text-text-muted shrink-0" aria-hidden="true" />
  }
  return <FileText className="w-4 h-4 text-text-subtle shrink-0" aria-hidden="true" />
}
import { useTranslation } from 'react-i18next'
import { formatRelativeTime } from '@/utils/dateFormatters'
import { highlightMatches } from '@/components/Media/highlightMatches'
import {
  buildInspectorTooltip,
  formatDuration,
  formatPublishedDate,
  normalizeProcessingStatus
} from './resultInspectorTooltip'
import {
  persistFirstIngestDismissed,
  readFirstIngestDismissed
} from '@/utils/ftux-storage'

export type ResultsViewMode = 'standard' | 'compact'

export interface Result {
  id: string | number
  title?: string
  kind: 'media' | 'note'
  snippet?: string
  keywords?: string[]
  meta?: {
    type?: string
    source?: string | null
    duration?: number | null
    status?: any
    created_at?: string
    author?: string | null
    published_at?: string | null
    transcription_model?: string | null
    word_count?: number | null
    page_count?: number | null
  }
}

interface ResultRowProps {
  result: Result
  isCompact: boolean
  searchQuery: string
  selectedId: string | number | null
  selectionMode: boolean
  selectedIds?: Set<string>
  favorites?: Set<string>
  readingProgress?: Map<string, number>
  onSelect: (id: string | number) => void
  onToggleSelected?: (id: string | number) => void
  onToggleFavorite?: (id: string) => void
}

/**
 * Memoized results row (WP-11): parent re-renders (counts, loading state,
 * quick-ingest typing) skip unchanged rows, and the inspector tooltip is
 * built inside the row's `useMemo` so it is recomputed only when this row's
 * inputs actually change.
 */
const ResultRow = memo(function ResultRow({
  result,
  isCompact,
  searchQuery,
  selectedId,
  selectionMode,
  selectedIds,
  favorites,
  readingProgress,
  onSelect,
  onToggleSelected,
  onToggleFavorite
}: ResultRowProps) {
  const { t } = useTranslation(['review'])
  const relativeDate = result.meta?.created_at
    ? formatRelativeTime(result.meta.created_at, t, { compact: true })
    : null
  const bulkSelected = selectedIds?.has(mediaResultKey(result)) === true
  const showSelectedStyle = selectionMode ? bulkSelected : selectedId === result.id
  const processingStatus = normalizeProcessingStatus(result.meta?.status)
  const progress = readingProgress?.get(String(result.id))
  const hasProgress = progress != null && progress > 0
  const isRead = progress != null && progress >= 95
  const inspectorTooltip = useMemo(
    () => buildInspectorTooltip(result, t, readingProgress),
    [result, t, readingProgress]
  )

  return (
    <div
      data-testid="media-result-row"
      className={`w-full ${isCompact ? 'py-2' : 'py-2.5'} px-3 flex items-start gap-2 transition-colors ${
        showSelectedStyle
          ? 'bg-primary/10 ring-1 ring-inset ring-primary/30'
          : 'hover:bg-surface2/80'
      }`}
    >
      {selectionMode && (
        <label className="flex min-h-[44px] min-w-[44px] md:min-h-0 md:min-w-0 items-center justify-center shrink-0">
          <input
            type="checkbox"
            checked={bulkSelected}
            onChange={() => onToggleSelected?.(mediaResultKey(result))}
            className="mt-0.5 h-4 w-4 rounded border-border bg-surface"
            aria-label={t('mediaPage.selectResultCheckbox', {
              defaultValue: 'Select {{title}}',
              title: result.title || `${result.kind} ${result.id}`
            })}
            data-testid={`results-select-${String(result.id)}`}
          />
        </label>
      )}
      <div className="mt-0.5 flex flex-col items-center gap-1 shrink-0">
        {renderMediaTypeIcon(result.meta?.type)}
        {!isCompact && onToggleFavorite && (
          <Tooltip title={favorites?.has(String(result.id)) ? t('mediaPage.unfavorite', 'Remove from favorites') : t('mediaPage.favorite', 'Add to favorites')}>
            <button
              type="button"
              onClick={() => onToggleFavorite(String(result.id))}
              className="inline-flex min-h-[36px] min-w-[36px] md:min-h-[26px] md:min-w-[26px] items-center justify-center p-1.5 hover:bg-surface2 rounded transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              aria-label={favorites?.has(String(result.id)) ? t('mediaPage.unfavorite', 'Remove from favorites') : t('mediaPage.favorite', 'Add to favorites')}
              aria-pressed={favorites?.has(String(result.id)) === true}
              title={favorites?.has(String(result.id)) ? t('mediaPage.unfavorite', 'Remove from favorites') : t('mediaPage.favorite', 'Add to favorites')}
            >
              <Star className={`w-3.5 h-3.5 ${
                favorites?.has(String(result.id))
                  ? 'text-warn fill-warn'
                  : 'text-text-subtle'
              }`} />
            </button>
          </Tooltip>
        )}
      </div>
      <Tooltip placement="right" title={inspectorTooltip}>
        <button
          type="button"
          onClick={() => {
            if (selectionMode && onToggleSelected) {
              onToggleSelected(mediaResultKey(result))
              return
            }
            onSelect(result.id)
          }}
          onKeyDown={(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault()
              if (selectionMode && onToggleSelected) {
                onToggleSelected(mediaResultKey(result))
                return
              }
              onSelect(result.id)
            }
          }}
          aria-label={t('mediaPage.selectResult', 'Select {{type}}: {{title}}', {
            type: result.kind,
            title: result.title || `${result.kind} ${result.id}`
          })}
          aria-current={!selectionMode && showSelectedStyle ? 'true' : undefined}
          className="flex-1 min-w-0 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-focus rounded cursor-pointer"
        >
            {/* Badge row: kind, type, processing status, date */}
            <div className="mb-0.5 flex items-center gap-1.5">
              <span className="inline-flex items-center rounded bg-primary/10 px-1.5 py-0.5 text-[10px] font-medium text-primaryStrong">
                {result.kind.toUpperCase()}
              </span>
              {result.meta?.type && (
                <span className="inline-flex items-center rounded bg-surface2 px-1.5 py-0.5 text-[10px] font-medium text-text capitalize">
                  {result.meta.type}
                </span>
              )}
              {/* Processing status indicator */}
              {processingStatus === 'processing' && (
                <Tooltip title={t('mediaPage.statusProcessing', 'Processing...')}>
                  <span className="inline-flex items-center">
                    <Clock className="w-3 h-3 text-primary animate-pulse" />
                  </span>
                </Tooltip>
              )}
              {processingStatus === 'failed' && (
                <Tooltip title={t('mediaPage.statusFailed', 'Processing failed')}>
                  <span className="inline-flex items-center">
                    <AlertCircle className="w-3 h-3 text-danger" />
                  </span>
                </Tooltip>
              )}
              {/* Duration for audio/video */}
              {result.meta?.duration != null && result.meta.duration > 0 && (
                <span className="inline-flex items-center rounded bg-surface2 px-1.5 py-0.5 text-[10px] font-medium text-text-muted">
                  {formatDuration(result.meta.duration)}
                </span>
              )}
              {/* Page count */}
              {!isCompact && result.meta?.page_count != null && (
                <span className="inline-flex items-center rounded bg-surface2 px-1.5 py-0.5 text-[10px] font-medium text-text-muted">
                  {t('mediaPage.pageCountBadge', '{{count}}pp', { count: result.meta.page_count })}
                </span>
              )}
              {/* Date: prefer publication date, fallback to ingestion date */}
              {result.meta?.published_at ? (
                <Tooltip title={relativeDate ? t('mediaPage.ingestedDateTooltip', 'Ingested {{date}}', { date: relativeDate }) : undefined}>
                  <span className="inline-flex items-center rounded bg-surface2 px-1.5 py-0.5 text-[10px] font-medium text-text-muted">
                    {formatPublishedDate(result.meta.published_at)}
                  </span>
                </Tooltip>
              ) : relativeDate ? (
                <span className="inline-flex items-center rounded bg-surface2 px-1.5 py-0.5 text-[10px] font-medium text-text-muted">
                  {relativeDate}
                </span>
              ) : null}
              {/* Reading progress indicator */}
              {isRead && (
                <Tooltip title={t('mediaPage.readComplete', 'Read')}>
                  <span className="inline-flex items-center">
                    <CheckCircle2 className="w-3 h-3 text-success" />
                  </span>
                </Tooltip>
              )}
              {hasProgress && !isRead && (
                <Tooltip title={t('mediaPage.readingProgressBadge', '{{percent}}% read', { percent: Math.round(progress) })}>
                  <span className="inline-flex items-center">
                    <Circle className="w-3 h-3 text-primary" strokeWidth={3} strokeDasharray={`${(progress / 100) * 9.42} 9.42`} />
                  </span>
                </Tooltip>
              )}
            </div>
            {/* Title */}
            <div className="truncate text-[13px] leading-5 text-text font-semibold">
              {result.title || `${result.kind} ${result.id}`}
            </div>
            {/* Author line */}
            {result.meta?.author && (
              <div className="mt-0.5 flex items-center gap-1">
                <User className="w-3 h-3 text-text-subtle shrink-0" />
                <span className="truncate text-[11px] text-text-muted">
                  {result.meta.author}
                </span>
              </div>
            )}
            {/* Snippet - hidden in compact mode */}
            {!isCompact && result.snippet && (
              <div className="mt-0.5 line-clamp-1 text-[11px] text-text-muted">
                {highlightMatches(result.snippet, searchQuery)}
              </div>
            )}
            {/* Keywords - hidden in compact mode */}
            {!isCompact && Array.isArray(result.keywords) && result.keywords.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1">
                {result.keywords.slice(0, 5).map((keyword, idx) => (
                  <span
                    key={idx}
                    className="inline-flex max-w-[120px] items-center rounded bg-surface2 px-2 py-0.5 text-[10px] font-medium text-text line-clamp-1"
                    title={keyword}
                  >
                    {keyword}
                  </span>
                ))}
                {result.keywords.length > 5 && (
                  <Tooltip
                    title={t('mediaPage.moreTags', '+{{count}} more tags', { count: result.keywords.length - 5 })}
                  >
                    <span className="inline-flex items-center px-2 py-0.5 text-[10px] font-medium text-text-muted">
                      +{result.keywords.length - 5}
                    </span>
                  </Tooltip>
                )}
              </div>
            )}
            {/* Source - hidden in compact mode */}
            {!isCompact && result.meta?.source && (
              <div className="mt-0.5 truncate text-[11px] text-text-subtle">
                {result.meta.source}
              </div>
            )}
        </button>
      </Tooltip>
    </div>
  )
})

interface ResultsListProps {
  results: Result[]
  selectedId: string | number | null
  onSelect: (id: string | number) => void
  totalCount: number
  loadedCount: number
  isLoading?: boolean
  showFirstIngestTutorial?: boolean
  hasActiveFilters?: boolean
  /** The last load failed; show a retryable error instead of empty-library guidance. */
  loadError?: boolean
  onRetry?: () => void
  searchQuery?: string
  onClearSearch?: () => void
  onClearFilters?: () => void
  onOpenQuickIngest?: (detail?: unknown) => void
  favorites?: Set<string>
  onToggleFavorite?: (id: string) => void
  selectionMode?: boolean
  selectedIds?: Set<string>
  onToggleSelected?: (id: string | number) => void
  readingProgress?: Map<string, number>
  viewMode?: ResultsViewMode
  onViewModeChange?: (mode: ResultsViewMode) => void
  stickyHeader?: boolean
}

export function ResultsList({
  results,
  selectedId,
  onSelect,
  totalCount,
  loadedCount,
  isLoading = false,
  showFirstIngestTutorial = true,
  hasActiveFilters = false,
  loadError = false,
  onRetry,
  searchQuery = '',
  onClearSearch,
  onClearFilters,
  onOpenQuickIngest,
  favorites,
  onToggleFavorite,
  selectionMode = false,
  selectedIds,
  onToggleSelected,
  readingProgress,
  viewMode = 'standard',
  onViewModeChange,
  stickyHeader = true
}: ResultsListProps) {
  const { t } = useTranslation(['review'])
  const hasSearchQuery = searchQuery.trim().length > 0
  const isCompact = viewMode === 'compact'

  const [tutorialDismissed, setTutorialDismissed] = useState(() => {
    return readFirstIngestDismissed()
  })
  const [ingestUrl, setIngestUrl] = useState('')

  const handleDismissTutorial = useCallback(() => {
    setTutorialDismissed(true)
    persistFirstIngestDismissed()
  }, [])

  const handleIngestClick = useCallback(() => {
    const trimmed = ingestUrl.trim()
    if (trimmed && onOpenQuickIngest) {
      onOpenQuickIngest({ source: "manual", url: trimmed })
    } else if (onOpenQuickIngest) {
      onOpenQuickIngest()
    }
  }, [ingestUrl, onOpenQuickIngest])

  return (
    <div data-testid="media-results-list">
      {/* Results Header */}
      <div
        className={`flex items-center justify-between border-b border-border px-4 py-2 ${
          stickyHeader
            ? 'sticky top-0 z-10 bg-surface2'
            : 'bg-surface'
        }`}
      >
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-text-muted">
            {t('mediaPage.results', 'Results')}
          </span>
          <span className="text-[11px] font-medium tabular-nums text-text">
            {loadedCount} / {totalCount}
          </span>
        </div>
        {onViewModeChange && (
          <div className="flex items-center gap-0.5">
            <Tooltip title={t('mediaPage.standardView', 'Comfortable list')}>
              <button
                type="button"
                onClick={() => onViewModeChange('standard')}
                className={`inline-flex min-h-[36px] min-w-[36px] md:min-h-[28px] md:min-w-[28px] items-center justify-center p-1 rounded transition-colors ${viewMode === 'standard' ? 'bg-primary/10 text-primaryStrong' : 'text-text-muted hover:text-text hover:bg-surface'}`}
                aria-label={t('mediaPage.standardView', 'Standard view')}
                aria-pressed={viewMode === 'standard'}
              >
                <Rows3 className="w-3.5 h-3.5" />
              </button>
            </Tooltip>
            <Tooltip title={t('mediaPage.compactView', 'Compact list')}>
              <button
                type="button"
                onClick={() => onViewModeChange('compact')}
                className={`inline-flex min-h-[36px] min-w-[36px] md:min-h-[28px] md:min-w-[28px] items-center justify-center p-1 rounded transition-colors ${viewMode === 'compact' ? 'bg-primary/10 text-primaryStrong' : 'text-text-muted hover:text-text hover:bg-surface'}`}
                aria-label={t('mediaPage.compactView', 'Compact view')}
                aria-pressed={viewMode === 'compact'}
              >
                <List className="w-3.5 h-3.5" />
              </button>
            </Tooltip>
          </div>
        )}
      </div>

      {/* Results List */}
      <div className="divide-y divide-border">
        {/* Skeleton loading */}
        {isLoading && results.length === 0 ? (
          <>
            {[1, 2, 3, 4, 5].map((i) => (
              <div key={i} className="px-4 py-2.5 animate-pulse">
                <div className="flex items-start gap-2.5">
                  <div className="w-4 h-4 bg-surface2 rounded mt-0.5" />
                  <div className="flex-1">
                    <div className="flex gap-1.5 mb-1">
                      <div className="w-12 h-4 bg-surface2 rounded" />
                      <div className="w-16 h-4 bg-surface2 rounded" />
                    </div>
                    <div className="w-3/4 h-4 bg-surface2 rounded mb-1" />
                    <div className="w-1/2 h-3 bg-surface2 rounded" />
                  </div>
                </div>
              </div>
            ))}
          </>
        ) : results.length === 0 && !isLoading && loadError ? (
          <div role="alert" className="px-4 py-6 text-center">
            <p className="text-text text-sm mb-2">
              {t('mediaPage.resultsLoadError', "Couldn't load media")}
            </p>
            <p className="text-xs text-text-muted mb-3">
              {t('mediaPage.resultsLoadErrorHint', 'Check that your tldw server is running, then try again.')}
            </p>
            {onRetry && (
              <Button size="small" onClick={onRetry}>
                {t('mediaPage.retry', 'Retry')}
              </Button>
            )}
          </div>
        ) : results.length === 0 && !isLoading ? (
          <div className="px-4 py-6 text-center">
            {hasActiveFilters ? (
              <>
                <p className="text-text-muted text-sm mb-2">
                  {t('mediaPage.noMatchingResults', 'No results match your filters')}
                </p>
                <p className="text-xs text-text-muted mb-3">
                  {t('mediaPage.noMatchingResultsHint', 'Try broadening your query or removing filters.')}
                </p>
                <div className="flex flex-wrap items-center justify-center gap-2">
                  {hasSearchQuery && onClearSearch && (
                    <Button size="small" onClick={onClearSearch}>
                      {t('mediaPage.clearSearch', 'Clear search')}
                    </Button>
                  )}
                  {onClearFilters && (
                    <Button size="small" onClick={onClearFilters}>
                      {t('mediaPage.clearFilters', 'Clear filters')}
                    </Button>
                  )}
                  {onOpenQuickIngest && (
                    <Button size="small" onClick={() => onOpenQuickIngest()}>
                      {t('mediaPage.openQuickIngest', 'Open Quick Ingest')}
                    </Button>
                  )}
                </div>
              </>
            ) : showFirstIngestTutorial && !hasSearchQuery && !tutorialDismissed && onOpenQuickIngest ? (
              <div data-testid="first-ingest-tutorial" className="px-4 py-8 flex flex-col items-center gap-3">
                <Upload className="w-8 h-8 text-primary" />
                <h2 className="text-base font-semibold text-text">
                  {t('mediaPage.ftuxTitle', 'Get started — ingest your first content')}
                </h2>
                <p className="text-xs text-text-muted max-w-sm">
                  {t('mediaPage.ftuxHint', 'Paste a YouTube URL, or use Quick Ingest to upload PDFs, audio, EPUB, and more.')}
                </p>
                <div className="flex items-center gap-2 w-full max-w-sm">
                  <Input
                    placeholder={t('mediaPage.ftuxUrlPlaceholder', 'Paste a YouTube URL...')}
                    value={ingestUrl}
                    onChange={(e) => setIngestUrl(e.target.value)}
                    onPressEnter={handleIngestClick}
                    size="middle"
                  />
                  <Button type="primary" onClick={handleIngestClick} aria-label={t('mediaPage.ftuxIngestButton', 'Ingest')}>
                    {t('mediaPage.ftuxIngestButton', 'Ingest')}
                  </Button>
                </div>
                <button
                  type="button"
                  onClick={handleDismissTutorial}
                  className="text-xs text-text-muted hover:text-text underline mt-1"
                >
                  {t('mediaPage.ftuxSkip', 'Skip for now')}
                </button>
              </div>
            ) : (
              <>
                <p className="text-text-muted text-sm mb-2">
                  {hasSearchQuery
                    ? t('mediaPage.noResultsForQuery', {
                        defaultValue: 'No results for “{{query}}”',
                        query: searchQuery.trim()
                      })
                    : t('mediaPage.noResults', 'No results found')}
                </p>
                <p className="text-xs text-text-muted mb-3">
                  {t('mediaPage.noResultsHint', 'Try broader terms, or ingest new content to search.')}
                </p>
                <div className="flex flex-wrap items-center justify-center gap-2">
                  {hasSearchQuery && onClearSearch && (
                    <Button size="small" onClick={onClearSearch}>
                      {t('mediaPage.clearSearch', 'Clear search')}
                    </Button>
                  )}
                  {onOpenQuickIngest && (
                    <Button size="small" onClick={() => onOpenQuickIngest()}>
                      {t('mediaPage.openQuickIngest', 'Open Quick Ingest')}
                    </Button>
                  )}
                </div>
              </>
            )}
          </div>
        ) : (
          results.map((result) => (
            <ResultRow
              key={mediaResultKey(result)}
              result={result}
              isCompact={isCompact}
              searchQuery={searchQuery}
              selectedId={selectedId}
              selectionMode={selectionMode}
              selectedIds={selectedIds}
              favorites={favorites}
              readingProgress={readingProgress}
              onSelect={onSelect}
              onToggleSelected={onToggleSelected}
              onToggleFavorite={onToggleFavorite}
            />
          ))
        )}
        {/* Loading indicator */}
        {isLoading && (
          <div className="px-4 py-3 text-center text-text-muted flex items-center justify-center gap-2">
            <Loader2 className="w-4 h-4 animate-spin" />
            <span className="text-sm">{t('mediaPage.loadingMore', 'Loading more results...')}</span>
          </div>
        )}
      </div>
    </div>
  )
}
