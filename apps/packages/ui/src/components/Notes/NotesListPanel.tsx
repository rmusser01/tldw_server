import { noteLabelsById, untitledNoteLabel } from './note-labels'
import { useWorkspaceListDensity } from "@/components/Common/WorkspaceListDensity"
import { stripKnowledgeNoteProvenance } from '@/utils/knowledge-note-provenance'
import { toPlainPreview } from '@/utils/plain-text-preview'
import { formatRelativeTime } from '@/utils/dateFormatters'
import React from 'react'
import { Button, Pagination, Spin, Tooltip } from 'antd'
import { Clock3 as ClockIcon, Copy as CopyIcon, Link2 as LinkIcon, MessageSquare as ChatIcon, Star as StarIcon, Tag as TagIcon } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { noteRowWikilink } from './wikilinks'
import { useCopyFeedback } from '@/components/Common/useCopyFeedback'
import { MenuButton } from '@/components/a11y/MenuButton'
import type { ServerCapabilities } from '@/services/tldw/server-capabilities'
import type { NoteListItem } from '@/components/Notes/types'
import { moveNotesListRowFocus } from './notes-list-keyboard'
import { NoteSearchSnippet } from './NoteSearchSnippet'

const LazyNotesListPanelEmptyStates = React.lazy(() => import('./NotesListPanelEmptyStates'))

const MAX_PREVIEW_LENGTH = 140
const RECENT_EDIT_WINDOW_MS = 24 * 60 * 60 * 1000
/** Row checkbox and pin targets: 28x28 px, 44x44 px on touch screens (WCAG 2.5.8, AX-16). */
const ROW_CONTROL_TARGET_CLASS =
  'inline-flex min-h-7 min-w-7 shrink-0 items-center justify-center [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11'

const RESULT_ACTION_CLASS =
  'max-w-full !h-auto min-h-7 !whitespace-normal !rounded-lg !text-control [@media(pointer:coarse)]:min-h-11'

/** The note's first line of plain text that is not its title (NL-04). */
const derivePreviewText = (content?: string | null, title?: string | null) =>
  toPlainPreview(stripKnowledgeNoteProvenance(String(content || '')), {
    skipLine: title,
    maxLength: MAX_PREVIEW_LENGTH
  })

/** A row's date, or null when the server sent none or an unreadable one. */
const parseRowDate = (value?: string | null): Date | null => {
  if (!value) return null
  const parsed = new Date(value)
  return Number.isNaN(parsed.getTime()) ? null : parsed
}

const wasEditedRecently = (updatedAt?: string | null) => {
  if (!updatedAt) return false
  const parsed = new Date(updatedAt)
  const timestamp = parsed.getTime()
  if (Number.isNaN(timestamp)) return false
  return Date.now() - timestamp <= RECENT_EDIT_WINDOW_MS
}

const SEARCH_TERM_PATTERN = /"([^"]+)"|(\S+)/g

const extractSearchTerms = (query?: string): string[] => {
  const text = String(query || '').trim()
  if (!text) return []
  const terms: string[] = []
  const seen = new Set<string>()
  for (const match of text.matchAll(SEARCH_TERM_PATTERN)) {
    const raw = (match[1] || match[2] || '').trim()
    if (!raw) continue
    const key = raw.toLowerCase()
    if (seen.has(key)) continue
    seen.add(key)
    terms.push(raw)
  }
  return terms.sort((a, b) => b.length - a.length)
}

const escapeRegExp = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

const renderHighlightedText = (text: string, terms: string[]) => {
  if (!text || terms.length === 0) return text
  const pattern = terms.map((term) => escapeRegExp(term)).join('|')
  if (!pattern) return text
  const regex = new RegExp(`(${pattern})`, 'ig')
  const parts = text.split(regex)
  return parts.map((part, index) => {
    const isMatch = terms.some((term) => term.toLowerCase() === part.toLowerCase())
    if (!isMatch) return <React.Fragment key={`text-${index}`}>{part}</React.Fragment>
    return (
      <mark
        key={`mark-${index}`}
        className="rounded-sm bg-primary/20 px-0.5 text-text"
      >
        {part}
      </mark>
    )
  })
}

type NotesListPanelProps = {
  listMode: 'active' | 'trash'
  searchQuery?: string
  conversationLabelById?: Record<string, string>
  bulkSelectedIds?: string[]
  pinnedNoteIds?: string[]
  isOnline: boolean
  isFetching: boolean
  /** The rows belong to the previous page or search while this one loads. */
  isPlaceholderData?: boolean
  /**
   * This list's query has returned at least once, possibly with no rows. Until
   * then the loading rows stand in for it; after that a refetch keeps what the
   * list shows, even the empty state.
   */
  listLoaded?: boolean
  hasError?: boolean
  errorMessage?: string | null
  demoEnabled: boolean
  capsLoading: boolean
  capabilities: ServerCapabilities | null
  notes: NoteListItem[] | undefined
  total: number
  page: number
  pageSize: number
  hasActiveFilters?: boolean
  isStaleResults?: boolean
  selectedId: string | number | null
  onSelectNote: (id: string | number) => void
  /** Enter on a row: open the note and move focus into the editor (AX-03). */
  onOpenNoteFromKeyboard?: (id: string | number) => void
  onToggleBulkSelection?: (id: string | number, checked: boolean, shiftKey: boolean) => void
  /** The header checkbox: select or clear every row on this page (NL-05). */
  onToggleSelectAllOnPage?: (checked: boolean) => void
  onTogglePinned?: (id: string | number) => void
  /** A row's "From chat" link: opens the chat the note was saved from (NL-04). */
  onOpenLinkedChat?: (conversationId: string) => void
  onChangePage: (page: number, pageSize: number) => void
  onCreateNote: () => void
  onResetEditor: () => void
  onRetry?: () => void
  onClearFilters?: () => void
  onOpenSettings: () => void
  onOpenHealth: () => void
  onRestoreNote: (id: string | number, version?: number) => void
  onPurgeNote?: (id: string | number, version?: number) => void
  /** A bulk action is running: row Restore waits for it (NL-05). */
  restoreDisabled?: boolean
  onExportAllMd: () => void
  onExportAllCsv: () => void
  onExportAllJson: () => void
  onImportNotes?: () => void
  onSyncFolder?: () => void
  importInProgress?: boolean
  syncFolderInProgress?: boolean
  exportProgress?: {
    format: 'md' | 'csv' | 'json'
    fetchedNotes: number
    fetchedPages: number
    failedBatches: number
    totalNotes?: number | null
  } | null
  onCancelExport?: () => void
}

const NotesListPanel: React.FC<NotesListPanelProps> = ({
  listMode,
  searchQuery,
  conversationLabelById = {},
  bulkSelectedIds = [],
  pinnedNoteIds = [],
  isOnline,
  isFetching,
  isPlaceholderData = false,
  listLoaded = false,
  hasError = false,
  errorMessage = null,
  demoEnabled,
  capsLoading,
  capabilities,
  notes,
  total,
  page,
  pageSize,
  hasActiveFilters = false,
  isStaleResults = false,
  selectedId,
  onSelectNote,
  onOpenNoteFromKeyboard,
  onToggleBulkSelection,
  onToggleSelectAllOnPage,
  onTogglePinned,
  onOpenLinkedChat,
  onChangePage,
  onCreateNote,
  onResetEditor,
  onRetry,
  onClearFilters,
  onOpenSettings,
  onOpenHealth,
  onRestoreNote,
  onPurgeNote,
  restoreDisabled = false,
  onExportAllMd,
  onExportAllCsv,
  onExportAllJson,
  onImportNotes,
  onSyncFolder,
  importInProgress = false,
  syncFolderInProgress = false,
  exportProgress = null,
  onCancelExport
}) => {
  const { t, i18n } = useTranslation(['option', 'settings', 'common'])
  const linkCopy = useCopyFeedback()
  // Dates read in the app's language, not the browser's (NL-04).
  const appLanguage = i18n?.language
  const untitled = untitledNoteLabel(t)
  const labels = React.useMemo(() => noteLabelsById(notes ?? [], untitled), [notes, untitled])
  const density = useWorkspaceListDensity()
  const isTrashView = listMode === 'trash'
  const hasNotes = Array.isArray(notes) && notes.length > 0
  // A refresh of the same list keeps its rows on screen so the scroll position
  // survives (NS-04). Rows held over from another page or search are not this
  // list's rows, so they give way to the loading state, as does a list that has
  // not loaded yet. A refresh of a loaded empty list keeps its empty state.
  const isRefreshingRows = isFetching && hasNotes && !isPlaceholderData
  const isLoadingRows = isFetching && !isRefreshingRows && (isPlaceholderData || !listLoaded)
  const hasListError = hasError
  const bulkSelectedIdSet = React.useMemo(
    () => new Set((bulkSelectedIds || []).map((id) => String(id))),
    [bulkSelectedIds]
  )
  const pinnedNoteIdSet = React.useMemo(
    () => new Set((pinnedNoteIds || []).map((id) => String(id))),
    [pinnedNoteIds]
  )
  const searchTerms = React.useMemo(() => extractSearchTerms(searchQuery), [searchQuery])
  // Previews depend only on the rows, not on focus, selection or pins.
  const previewTextById = React.useMemo(() => {
    const previews = new Map<string, string>()
    for (const note of notes ?? []) {
      if (note.content) previews.set(String(note.id), derivePreviewText(note.content, note.title))
    }
    return previews
  }, [notes])
  const selectedOnPage = hasNotes ? notes.filter((note) => bulkSelectedIdSet.has(String(note.id))).length : 0
  const allOnPageSelected = hasNotes && selectedOnPage === notes.length
  const showSelectAllOnPage = Boolean(onToggleSelectAllOnPage) && hasNotes
  const restoreLabel = t('option:notesSearch.restoreAction', { defaultValue: 'Restore' })
  const purgeLabel = t('option:notesSearch.deletePermanentlyAction', { defaultValue: 'Delete permanently' })
  const trashAction = React.useRef<{ button: HTMLElement; list: HTMLElement; index: number } | null>(null)
  const rememberTrashAction = (button: HTMLElement, index: number) => {
    const list = button.closest('aside')
    trashAction.current = list && document.activeElement === button ? { button, list, index } : null
  }
  React.useEffect(() => {
    const origin = trashAction.current
    if (!origin) return
    if (isTrashView && origin.button.isConnected) return
    trashAction.current = null
    const { list, index } = origin
    if (!isTrashView || document.activeElement !== document.body || !list.isConnected ||
        list.closest('[inert], [aria-hidden="true"]')) return
    // Repeating Enter must not act on another note after a row disappears.
    const choices = list.querySelectorAll<HTMLInputElement>('[data-notes-list] input[type="checkbox"]')
    const next = choices[Math.min(index, choices.length - 1)]
    if (next) next.focus()
    else list.focus()
  }, [isTrashView, notes])

  const listDomId = React.useId()
  const rowHintId = `${listDomId}-row-hint`
  // Roving tabindex (AX-03): the list is one Tab stop. It is the row the user
  // last focused, else the open note, else the first row.
  const [focusedRowId, setFocusedRowId] = React.useState<string | null>(null)
  React.useEffect(() => {
    setFocusedRowId(null)
  }, [selectedId])
  const tabStopRowId = React.useMemo(() => {
    if (!Array.isArray(notes) || notes.length === 0) return null
    const ids = notes.map((note) => String(note.id))
    if (focusedRowId != null && ids.includes(focusedRowId)) return focusedRowId
    if (selectedId != null && ids.includes(String(selectedId))) return String(selectedId)
    return ids[0]
  }, [focusedRowId, notes, selectedId])
  const startItem = hasNotes ? (page - 1) * pageSize + 1 : 0
  const endItem = hasNotes ? Math.min(startItem + notes.length - 1, total) : 0
  // Keep every keyboard target mounted. Larger pages can skip offscreen
  // layout and paint, reusing measured heights once a row has been seen.
  const rowRendering = hasNotes && notes.length > 20
    ? '[content-visibility:auto] [contain-intrinsic-block-size:auto_6rem]'
    : ''
  const isExporting = exportProgress != null
  const exportDisabled = !isOnline || !hasNotes || isTrashView || isExporting
  const importDisabled = !isOnline || isTrashView || importInProgress
  const canSyncFolder =
    isOnline &&
    !isTrashView &&
    !capsLoading &&
    Boolean(capabilities?.hasNotes) &&
    Boolean(capabilities?.hasIngestionSources) &&
    capabilities?.canCreateLocalDirectoryIngestionSource !== false
  const syncFolderDisabled = !canSyncFolder || syncFolderInProgress
  const syncFolderDisabledReason = (() => {
    if (syncFolderInProgress) {
      return t('option:notesSearch.syncFolderOpening', {
        defaultValue: 'Opening folder sync...'
      })
    }
    if (isTrashView) {
      return t('option:notesSearch.syncFolderTrashDisabled', {
        defaultValue: 'Switch to Notes view to sync folders'
      })
    }
    if (!isOnline) {
      return t('option:notesSearch.syncFolderOfflineDisabled', {
        defaultValue: 'Connect to sync folders'
      })
    }
    if (capsLoading) {
      return t('option:notesSearch.syncFolderChecking', {
        defaultValue: 'Checking folder sync availability'
      })
    }
    if (!capabilities?.hasNotes || !capabilities?.hasIngestionSources) {
      return t('option:notesSearch.syncFolderSourcesUnsupported', {
        defaultValue: 'Sources are not available on this server'
      })
    }
    if (capabilities?.canCreateLocalDirectoryIngestionSource === false) {
      return t('option:notesSearch.syncFolderEntitlementDisabled', {
        defaultValue: 'Ask an administrator to enable server folder sync for this account'
      })
    }
    return undefined
  })()

  const renderEmptyStateSurface = (
    variant: 'demo' | 'connect' | 'unsupported' | 'empty' | 'no-results' | 'error',
  ) => (
    <React.Suspense fallback={null}>
      <LazyNotesListPanelEmptyStates
        variant={variant}
        isTrashView={isTrashView}
        searchQuery={searchQuery}
        errorMessage={errorMessage}
        onOpenSettings={onOpenSettings}
        onOpenHealth={onOpenHealth}
        onCreateNote={onCreateNote}
        onResetEditor={onResetEditor}
        onClearFilters={onClearFilters}
        onRetry={onRetry}
      />
    </React.Suspense>
  )

  // NL-04: "3h ago" in the row, the full date in its tooltip.
  const renderRowDate = (value: string, parsed: Date, testId: string, id?: string) => (
    <Tooltip title={parsed.toLocaleString(appLanguage)}>
      <time
        id={id}
        dateTime={value}
        data-testid={testId}
        className="shrink-0 whitespace-nowrap text-caption text-text-muted"
      >
        {formatRelativeTime(value, t, { compact: true, locale: appLanguage })}
      </time>
    </Tooltip>
  )

  return (
    <div className="flex min-h-0 flex-col h-full">
      {/* Export header */}
      <div className="flex-shrink-0 px-4 py-2 border-b border-border bg-surface2">
        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 [overflow-wrap:anywhere]">
          <div className="flex items-center gap-2">
            {showSelectAllOnPage && (
              <label className={`${ROW_CONTROL_TARGET_CLASS} cursor-pointer`}>
                <input
                  type="checkbox"
                  className="rounded border-border bg-surface text-primary"
                  checked={allOnPageSelected}
                  ref={(element) => {
                    if (element) element.indeterminate = selectedOnPage > 0 && !allOnPageSelected
                  }}
                  aria-label={t('option:notesSearch.selectAllOnPageAria', {
                    defaultValue: 'Select all notes on this page'
                  })}
                  data-testid="notes-select-all-page"
                  onChange={(event) => onToggleSelectAllOnPage?.(event.target.checked)}
                />
              </label>
            )}
            <span className="text-xs uppercase tracking-[0.14em] text-text-muted">
              {isTrashView
                ? t('option:notesSearch.trashResultsLabel', { defaultValue: 'Trash' })
                : t('option:notesSearch.resultsLabel', { defaultValue: 'Results' })}
            </span>
          </div>
          {/* Import, folder sync and export do not apply to Trash (NL-15). */}
          {!isTrashView && (
            <div className="flex max-w-full flex-wrap items-center gap-1">
              <Tooltip
                title={
                  importDisabled
                    ? t('option:notesSearch.importDisabled', {
                        defaultValue: isOnline
                          ? 'Switch to Notes view to import'
                          : 'Connect to import notes'
                      })
                    : undefined
                }
              >
                <Button
                  size="small"
                  type="text"
                  className={RESULT_ACTION_CLASS}
                  disabled={importDisabled}
                  loading={importInProgress}
                  onClick={() => onImportNotes?.()}
                >
                  {t('option:notesSearch.importMenuTrigger', {
                    defaultValue: 'Import'
                  })}
                </Button>
              </Tooltip>
              <Tooltip title={syncFolderDisabled ? syncFolderDisabledReason : undefined}>
                <Button
                  size="small"
                  type="text"
                  className={RESULT_ACTION_CLASS}
                  disabled={syncFolderDisabled}
                  loading={syncFolderInProgress}
                  title={syncFolderDisabled ? syncFolderDisabledReason : undefined}
                  onClick={() => onSyncFolder?.()}
                >
                  {t('option:notesSearch.syncFolder', {
                    defaultValue: 'Sync folder'
                  })}
                </Button>
              </Tooltip>
              <Tooltip
                title={
                  exportDisabled
                    ? isExporting
                      ? t('option:notesSearch.exportProgressDisabled', {
                          defaultValue: 'Export in progress'
                        })
                      : t('option:notesSearch.exportDisabled', {
                          defaultValue: isOnline
                            ? 'No results to export'
                            : 'Connect to export notes'
                        })
                    : undefined
                }>
                <span className="inline-flex max-w-full">
                  <MenuButton
                    disabled={exportDisabled}
                    menu={{
                      items: [
                        {
                          key: 'md',
                          label: t('option:notesSearch.exportMdTooltip', {
                            defaultValue: 'Export matching notes as Markdown (.md)'
                          })
                        },
                        {
                          key: 'csv',
                          label: t('option:notesSearch.exportCsvTooltip', {
                            defaultValue: 'Export matching notes as CSV'
                          })
                        },
                        {
                          key: 'json',
                          label: t('option:notesSearch.exportJsonTooltip', {
                            defaultValue: 'Export matching notes as JSON'
                          })
                        }
                      ],
                      onClick: ({ key }) => {
                        if (exportDisabled) return
                        if (key === 'md') onExportAllMd()
                        if (key === 'csv') onExportAllCsv()
                        if (key === 'json') onExportAllJson()
                      }
                    }}>
                    {(triggerProps) => (
                      <Button
                        {...triggerProps}
                        size="small"
                        type="text"
                        className={`${RESULT_ACTION_CLASS} aria-disabled:cursor-not-allowed aria-disabled:opacity-50`}
                        disabled={exportDisabled && !isExporting}
                        aria-disabled={isExporting || undefined}
                      >
                        {t('option:notesSearch.exportMenuTrigger', {
                          defaultValue: 'Export'
                        })}
                      </Button>
                    )}
                  </MenuButton>
                </span>
              </Tooltip>
            </div>
          )}
        </div>
        {density.toggle}
        {exportProgress && (
          <div className="mt-2 flex flex-wrap items-center gap-2 text-caption text-text-muted">
            <div
              className="inline-flex items-center gap-2"
              role="status"
              aria-live="polite"
              data-testid="notes-export-progress"
            >
              <Spin size="small" />
              <span>
                {t('option:notesSearch.exportProgressLabel', {
                  defaultValue: 'Exporting {{format}}'
                })
                  .replace('{{format}}', exportProgress.format.toUpperCase())}
                {' '}
                {exportProgress.totalNotes != null && exportProgress.totalNotes > 0
                  ? t('option:notesSearch.exportProgressCountOfTotal', {
                      defaultValue: '{{count}} of {{total}} notes exported so far...',
                      count: exportProgress.fetchedNotes,
                      total: exportProgress.totalNotes
                    })
                      .replace('{{count}}', String(exportProgress.fetchedNotes))
                      .replace('{{total}}', String(exportProgress.totalNotes))
                  : t('option:notesSearch.exportProgressCount', {
                      defaultValue: '{{count}} notes exported so far...',
                      count: exportProgress.fetchedNotes
                    })
                      .replace('{{count}}', String(exportProgress.fetchedNotes))}
              </span>
              {exportProgress.failedBatches > 0 && (
                <span>
                  {` · ${t('option:notesSearch.exportProgressFailedBatches', {
                    defaultValue:
                      exportProgress.failedBatches === 1
                        ? '{{count}} batch failed; export may be partial'
                        : '{{count}} batches failed; export may be partial',
                    count: exportProgress.failedBatches
                  }).replace('{{count}}', String(exportProgress.failedBatches))}`}
                </span>
              )}
            </div>
            {onCancelExport && (
              <Button
                size="small"
                type="link"
                className="h-auto p-0 text-caption"
                onClick={onCancelExport}
                data-testid="notes-export-cancel"
              >
                {t('option:notesSearch.exportCancel', {
                  defaultValue: 'Cancel export'
                })}
              </Button>
            )}
          </div>
        )}
        <div aria-live="polite" aria-atomic="true" className="text-caption">
          {linkCopy.status !== 'idle' && (
            <span key={linkCopy.attempt} className={linkCopy.failed ? 'text-danger' : 'text-text'}>
              {linkCopy.failed
                ? t('option:notesSearch.noteLinkCopyFailed', { defaultValue: 'Could not copy the note link.' })
                : t('option:notesSearch.noteLinkCopied', { defaultValue: 'Note link copied' })}
            </span>
          )}
        </div>
        {hasListError && hasNotes && (
          <div
            className="mt-2 rounded border border-warn/30 bg-warn/10 px-3 py-2 text-xs text-text"
            role="status"
            aria-live="polite"
            data-testid="notes-stale-results-banner"
          >
            <div className="font-medium">
              {isStaleResults
                ? t('option:notesSearch.staleResultsTitle', {
                    defaultValue: 'Showing saved results'
                  })
                : t('option:notesSearch.refreshWarningTitle', {
                    defaultValue: 'Refresh failed'
                  })}
            </div>
            <div className="mt-0.5 text-text-muted">
              {t('option:notesSearch.staleResultsDescription', {
                defaultValue: 'Refresh failed. Retry to load the latest notes.'
              })}
            </div>
            {onRetry && (
              <Button
                size="small"
                type="link"
                className="mt-1 h-auto p-0 text-xs"
                onClick={onRetry}
              >
                {t('option:buttonRetry', 'Retry')}
              </Button>
            )}
          </div>
        )}
      </div>

      {/* Content area */}
      {/* With no rows to focus, the scrolling area itself is the Tab stop so
          keyboard users can scroll it (axe scrollable-region-focusable). */}
      <div
        className="min-h-0 flex-1 overflow-auto p-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus"
        data-testid="notes-results-scroll"
        {...(hasNotes
          ? {}
          : {
              tabIndex: 0,
              role: 'region',
              'aria-label': t('option:notesSearch.resultsRegionLabel', { defaultValue: 'Notes results' })
            })}
      >
      {isRefreshingRows && (
        <div className="sticky top-0 z-10 h-0" aria-hidden="true" data-testid="notes-list-refreshing">
          <div className="h-0.5 w-full animate-pulse rounded-full bg-primary/60" />
        </div>
      )}
      {isLoadingRows ? (
        <div role="status" aria-live="polite" data-testid="notes-list-loading">
          <div className="flex items-center gap-2 pb-2 text-xs text-text-muted">
            <Spin size="small" />
            <span>
              {t('option:notesSearch.loadingNotes', {
                defaultValue: 'Loading notes...'
              })}
            </span>
          </div>
          {/* Placeholder rows hold the list's shape while the first page loads (NL-16). */}
          <div className="divide-y divide-border" aria-hidden="true">
            {Array.from({ length: 5 }, (_, index) => (
              <div key={index} className="space-y-2 py-3" data-testid="notes-list-skeleton-row">
                <div className="h-3.5 w-2/3 animate-pulse rounded bg-surface2" />
                <div className="h-3 w-full animate-pulse rounded bg-surface2" />
                <div className="h-2.5 w-1/3 animate-pulse rounded bg-surface2" />
              </div>
            ))}
          </div>
        </div>
      ) : !isOnline && !demoEnabled && typeof navigator !== 'undefined' && navigator.onLine === false ? (
        // Loading the connection banner's chunk offline would unmount the cached graph.
        <div role="status" className="space-y-2 px-4 py-3 text-sm text-text">
          <p>{t('option:notesEmpty.connectTitle', 'Connect to use Notes')}</p>
          {onRetry && (
            <button type="button" className="min-h-11 underline" onClick={onRetry}>
              {t('option:buttonRetry', 'Retry')}
            </button>
          )}
        </div>
      ) : !isOnline ? (
        demoEnabled ? (
          renderEmptyStateSurface('demo')
        ) : (
          renderEmptyStateSurface('connect')
        )
      ) : !capsLoading && capabilities && !capabilities.hasNotes ? (
        renderEmptyStateSurface('unsupported')
      ) : hasListError && !hasNotes ? (
        renderEmptyStateSurface('error')
      ) : Array.isArray(notes) && notes.length > 0 ? (
        <>
          {!isTrashView && (
            <p id={rowHintId} className="sr-only">
              {t('option:notesSearch.listRowKeyboardHint', {
                defaultValue:
                  'Press Enter to open. Use the arrow keys to move between notes, X to select, P to pin, L to copy a note link, and C to open the chat a note came from.'
              })}
            </p>
          )}
          <div
            className="divide-y divide-border"
            role="list"
            data-notes-list
            aria-busy={isRefreshingRows || undefined}
            aria-label={t('option:notesSearch.notesListAriaLabel', {
              defaultValue: 'Notes'
            })}
          >
            {notes.map((item, index) => (
              (() => {
                const itemIdText = String(item.id)
                const noteTitle = labels.get(itemIdText) ?? untitled
                const isBulkSelected = bulkSelectedIdSet.has(itemIdText)
                const isSelectedNote =
                  selectedId != null && String(selectedId) === itemIdText
                const isPinned = pinnedNoteIdSet.has(itemIdText)
                const rowLink = isTrashView ? null : noteRowWikilink(itemIdText, item.title)
                const copyLabel = rowLink ? t('option:notesSearch.copyNoteLink', {
                  defaultValue: 'Copy note link for {{title}}',
                  title: noteTitle
                }).replace('{{title}}', () => noteTitle) : undefined
                const rowDomId = `${listDomId}-row-${itemIdText.replace(/[^a-z0-9_-]/gi, '_')}`
                const previewText = previewTextById.get(itemIdText) ?? ''
                const hasRowKeywords = Array.isArray(item.keywords) && item.keywords.length > 0
                const rowDate = parseRowDate(item.updated_at)
                const rowDateTestId = `notes-row-date-${itemIdText.replace(/[^a-z0-9_-]/gi, '_')}`
                const rowConversationId =
                  onOpenLinkedChat && item.conversation_id != null && String(item.conversation_id) !== ''
                    ? String(item.conversation_id)
                    : null
                const rowDescribedBy = [
                  previewText || item.snippet ? `${rowDomId}-preview` : null,
                  hasRowKeywords ? `${rowDomId}-tags` : null,
                  rowDate ? `${rowDomId}-date` : null,
                  rowConversationId ? `${rowDomId}-chat` : null,
                  rowHintId
                ]
                  .filter(Boolean)
                  .join(' ')
                return (
                  <div
                    key={itemIdText}
                    className={`w-full ${density.compact ? 'py-1' : 'py-2'} text-left transition-colors ${
                      isTrashView
                        ? isBulkSelected ? 'bg-surface2/70 px-4' : 'px-4'
                        : isSelectedNote
                          ? 'bg-primary/10 ring-1 ring-inset ring-primary/30 px-4'
                          : isBulkSelected
                            ? 'bg-surface2/70 px-4'
                            : 'px-4 hover:bg-surface2'
                    } ${rowRendering}`}
                    data-testid={isTrashView ? `notes-trash-row-${itemIdText}` : undefined}
                    role="listitem"
                    aria-posinset={startItem + index}
                    aria-setsize={total >= startItem + notes.length - 1 ? total : -1}
                  >
                {!isTrashView && (
                  <div className="flex items-start gap-2">
                    {/* The label is the 28px (44px on touch) hit area for the 16px checkbox (AX-16). */}
                    <label className={`${ROW_CONTROL_TARGET_CLASS} cursor-pointer`}>
                      <input
                        type="checkbox"
                        className="rounded border-border bg-surface text-primary"
                        checked={isBulkSelected}
                        aria-label={t('option:notesSearch.bulkSelectAria', {
                          defaultValue: 'Select note {{title}} for bulk actions',
                          title: noteTitle
                        })}
                        data-testid={`notes-select-checkbox-${itemIdText.replace(/[^a-z0-9_-]/gi, '_')}`}
                        tabIndex={-1}
                        onChange={() => {}}
                        onClick={(event) => {
                          event.stopPropagation()
                          onToggleBulkSelection?.(item.id, !isBulkSelected, event.shiftKey)
                        }}
                      />
                    </label>
                    <div className={`flex shrink-0 items-center gap-1 ${density.compact ? '' : 'flex-col'}`}>
                    <button
                      type="button"
                      aria-label={
                        isPinned
                          ? t('option:notesSearch.unpinNoteAria', {
                              defaultValue: 'Unpin note {{title}}',
                              title: noteTitle
                            })
                          : t('option:notesSearch.pinNoteAria', {
                              defaultValue: 'Pin note {{title}}',
                              title: noteTitle
                            })
                      }
                      className={`${ROW_CONTROL_TARGET_CLASS} rounded-lg text-text-muted hover:bg-surface2 hover:text-text`}
                      data-testid={`notes-pin-toggle-${itemIdText.replace(/[^a-z0-9_-]/gi, '_')}`}
                      tabIndex={-1}
                      onClick={(event) => {
                        event.stopPropagation()
                        onTogglePinned?.(item.id)
                      }}
                    >
                      <StarIcon
                        className={`h-4 w-4 ${isPinned ? 'fill-current text-warn' : ''}`}
                        aria-hidden="true"
                      />
                    </button>
                    {rowLink && (
                      <button
                        type="button"
                        aria-label={copyLabel}
                        title={copyLabel}
                        tabIndex={-1}
                        className={`${ROW_CONTROL_TARGET_CLASS} rounded-lg text-text-muted hover:bg-surface2 hover:text-text`}
                        onClick={() => { void linkCopy.copy(rowLink) }}
                      >
                        <CopyIcon className="h-4 w-4" aria-hidden="true" />
                      </button>
                    )}
                    </div>
                    <div className="min-w-0 flex-1">
                    <button
                      type="button"
                      aria-label={t('option:notesSearch.openNoteAria', {
                        defaultValue: 'Open note {{title}}',
                        title: noteTitle
                      }).replace('{{title}}', () => noteTitle)}
                      onClick={() => {
                        onSelectNote(item.id)
                      }}
                      className="w-full text-left"
                      aria-current={isSelectedNote ? "true" : undefined}
                      aria-describedby={rowDescribedBy}
                      aria-keyshortcuts={rowLink ? 'L' : undefined}
                      tabIndex={tabStopRowId === itemIdText ? 0 : -1}
                      data-testid={`notes-open-button-${itemIdText.replace(/[^a-z0-9_-]/gi, '_')}`}
                      data-notes-list-item
                      data-note-row-id={itemIdText}
                      onFocus={() => setFocusedRowId(itemIdText)}
                      onKeyDown={(e) => {
                        // Alt/Ctrl/Meta combinations belong to page shortcuts.
                        if (e.altKey || e.ctrlKey || e.metaKey) return
                        if (moveNotesListRowFocus(e)) return
                        if (e.key === 'Enter') {
                          e.preventDefault()
                          if (onOpenNoteFromKeyboard) onOpenNoteFromKeyboard(item.id)
                          else onSelectNote(item.id)
                          return
                        }
                        if ((e.key === ' ' || e.key === 'x' || e.key === 'X') && onToggleBulkSelection) {
                          e.preventDefault()
                          onToggleBulkSelection(item.id, !isBulkSelected, e.shiftKey)
                          return
                        }
                        if ((e.key === 'l' || e.key === 'L') && rowLink) {
                          e.preventDefault()
                          if (!e.repeat) void linkCopy.copy(rowLink)
                          return
                        }
                        if ((e.key === 'p' || e.key === 'P') && onTogglePinned) {
                          e.preventDefault()
                          onTogglePinned(item.id)
                          return
                        }
                        if ((e.key === 'c' || e.key === 'C') && rowConversationId && onOpenLinkedChat) {
                          e.preventDefault()
                          onOpenLinkedChat(rowConversationId)
                        }
                      }}
                      onKeyUp={(e) => {
                        // Buttons activate on Space keyup (Firefox does so even when
                        // keydown was cancelled); Space here selects, it does not open.
                        if (e.key === ' ' && onToggleBulkSelection && !e.altKey && !e.ctrlKey && !e.metaKey) {
                          e.preventDefault()
                        }
                      }}
                    >
                      <div className="w-full">
                        {(() => {
                          const hasKeywords = Array.isArray(item.keywords) && item.keywords.length > 0
                          const hasBacklink = Boolean(item.conversation_id)
                          const editedRecently = wasEditedRecently(item.updated_at)
                          return (
                            <div className="flex items-center gap-2">
                              <div className="min-w-0 flex-1 text-sm font-medium text-text truncate">
                                {renderHighlightedText(noteTitle, searchTerms)}
                              </div>
                              {(isPinned || hasKeywords || hasBacklink || editedRecently) && (
                                <div
                                  className="flex shrink-0 items-center gap-1 text-text-muted"
                                  data-testid={`notes-item-badges-${String(item.id)}`}
                                >
                                  {isPinned && (
                                    <Tooltip
                                      title={t('option:notesSearch.badgePinned', {
                                        defaultValue: 'Pinned note'
                                      })}
                                    >
                                      <StarIcon className="h-3.5 w-3.5 fill-current text-warn" aria-hidden="true" />
                                    </Tooltip>
                                  )}
                                  {hasKeywords && (
                                    <Tooltip
                                      title={t('option:notesSearch.badgeHasKeywords', {
                                        defaultValue: 'Has tags'
                                      })}
                                    >
                                      <TagIcon className="h-3.5 w-3.5" aria-hidden="true" />
                                    </Tooltip>
                                  )}
                                  {hasBacklink && (
                                    <Tooltip
                                      title={t('option:notesSearch.badgeHasBacklink', {
                                        defaultValue: 'Linked chat'
                                      })}
                                    >
                                      <LinkIcon className="h-3.5 w-3.5" aria-hidden="true" />
                                    </Tooltip>
                                  )}
                                  {editedRecently && (
                                    <Tooltip
                                      title={t('option:notesSearch.badgeEditedRecently', {
                                        defaultValue: 'Edited in last 24 hours'
                                      })}
                                    >
                                      <ClockIcon className="h-3.5 w-3.5" aria-hidden="true" />
                                    </Tooltip>
                                  )}
                                </div>
                              )}
                              {rowDate && item.updated_at
                                ? renderRowDate(item.updated_at, rowDate, rowDateTestId, `${rowDomId}-date`)
                                : null}
                            </div>
                          )
                        })()}
                        {item.snippet ? (
                          <NoteSearchSnippet id={`${rowDomId}-preview`} segments={item.snippet} />
                        ) : previewText && (
                          <div id={`${rowDomId}-preview`} className="mt-0.5 overflow-hidden text-ellipsis whitespace-pre text-xs text-text-muted">
                            {renderHighlightedText(
                              previewText,
                              searchTerms
                            )}
                          </div>
                        )}
                        {Array.isArray(item.keywords) && item.keywords.length > 0 && (
                          <div id={`${rowDomId}-tags`} className="mt-1 flex flex-wrap gap-1">
                            {item.keywords.slice(0, 5).map((keyword, idx) => (
                              <span
                                key={`${keyword}-${idx}`}
                                className="inline-flex items-center rounded bg-surface2 px-1.5 text-caption leading-5 text-text"
                              >
                                {keyword}
                              </span>
                            ))}
                            {item.keywords.length > 5 && (
                              <Tooltip
                                title={t('option:notesSearch.moreTagsTooltip', {
                                  defaultValue: '+{{count}} more tags',
                                  count: item.keywords.length - 5
                                })}
                              >
                                <span className="inline-flex items-center px-1.5 text-caption leading-5 text-text-muted">
                                  +{item.keywords.length - 5}
                                </span>
                              </Tooltip>
                            )}
                          </div>
                        )}
                      </div>
                    </button>
                    {rowConversationId && (() => {
                      // Outside the open-note button: a button may not hold another one.
                      const conversationId = rowConversationId
                      const conversationLabel = conversationLabelById[conversationId]
                      return (
                        <button
                          type="button"
                          id={`${rowDomId}-chat`}
                          className={`${ROW_CONTROL_TARGET_CLASS} mt-0.5 max-w-full gap-1 text-left text-caption text-primary hover:underline`}
                          title={t('option:notesSearch.fromChatTooltip', {
                            defaultValue: 'Open the chat this note was saved from'
                          })}
                          tabIndex={-1}
                          data-testid={`notes-from-chat-${itemIdText.replace(/[^a-z0-9_-]/gi, '_')}`}
                          onClick={(event) => {
                            event.stopPropagation()
                            onOpenLinkedChat?.(conversationId)
                          }}
                        >
                          <ChatIcon className="h-3 w-3 shrink-0" aria-hidden="true" />
                          <span className="truncate">
                            {t('option:notesSearch.fromChatLink', { defaultValue: 'From chat' })}
                            {conversationLabel ? (
                              <>
                                {t('option:notesSearch.fromChatTitleSeparator', { defaultValue: ': ' })}
                                <span className="font-medium">{conversationLabel}</span>
                              </>
                            ) : null}
                          </span>
                        </button>
                      )
                    })()}
                    </div>
                  </div>
                )}
                {isTrashView && (
                  <div className="flex items-start gap-2">
                  {/* Trash rows select for "Restore selected" (NL-05). */}
                  <label className={`${ROW_CONTROL_TARGET_CLASS} cursor-pointer`}>
                    <input
                      type="checkbox"
                      className="rounded border-border bg-surface text-primary"
                      checked={isBulkSelected}
                      aria-label={t('option:notesSearch.bulkSelectTrashAria', {
                        defaultValue: 'Select note {{title}} to restore',
                        title: noteTitle
                      })}
                      data-testid={`notes-select-checkbox-${itemIdText.replace(/[^a-z0-9_-]/gi, '_')}`}
                      onChange={() => {}}
                      onClick={(event) => {
                        event.stopPropagation()
                        onToggleBulkSelection?.(item.id, !isBulkSelected, event.shiftKey)
                      }}
                    />
                  </label>
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-medium text-text truncate">
                      {noteTitle}
                    </div>
                    {previewText && (
                      <div className="text-xs text-text-muted truncate mt-0.5">
                        {previewText}
                      </div>
                    )}
                    <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-1 text-xs text-text-muted">
                        {t('option:notesSearch.trashedAtLabel', {
                          defaultValue: 'Deleted'
                        })}
                        {rowDate && item.updated_at
                          ? renderRowDate(item.updated_at, rowDate, rowDateTestId)
                          : null}
                      </div>
                      <div className="flex min-w-0 max-w-full flex-wrap items-center gap-1.5">
                        {onPurgeNote && (
                          <Button
                            size="small"
                            type="text"
                            danger
                            disabled={restoreDisabled}
                            aria-label={purgeLabel + ' ' + noteTitle}
                            className={RESULT_ACTION_CLASS}
                            onClick={(event) => {
                              rememberTrashAction(event.currentTarget, index)
                              onPurgeNote(item.id, item.version)
                            }}
                            data-testid={`notes-trash-purge-${String(item.id)}`}
                          >
                            {purgeLabel}
                          </Button>
                        )}
                        <Button
                          size="small"
                          type="primary"
                          disabled={restoreDisabled}
                          aria-label={restoreLabel + ' ' + noteTitle}
                          className={RESULT_ACTION_CLASS}
                          onClick={(event) => {
                            rememberTrashAction(event.currentTarget, index)
                            onRestoreNote(item.id, item.version)
                          }}
                          data-testid={`notes-restore-${String(item.id)}`}
                        >
                          {restoreLabel}
                        </Button>
                      </div>
                    </div>
                  </div>
                  </div>
                )}
                  </div>
                )
              })()
            ))}
          </div>
        </>
      ) : hasActiveFilters ? (
        renderEmptyStateSurface('no-results')
      ) : (
        renderEmptyStateSurface('empty')
      )}
      </div>

      {/* Pagination Footer */}
      {hasNotes && (
        <div className="flex-shrink-0 px-4 py-3 border-t border-border bg-surface">
          {/* Wraps and shows fewer page buttons so the page-size picker stays inside the sidebar (R2-ORG-02). */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-text-muted">
            <div>
              {t('option:notesSearch.showingRange', {
                defaultValue: 'Showing {{start}}-{{end}} of {{total}}',
                start: startItem,
                end: endItem,
                total
              })}
            </div>
            <Pagination
              size="small"
              current={page}
              pageSize={pageSize}
              total={total}
              onChange={(p, ps) => {
                onChangePage(p, ps)
              }}
              showSizeChanger
              showLessItems
              pageSizeOptions={["20", "50", "100"]}
            />
          </div>
        </div>
      )}
    </div>
  )
}

export default NotesListPanel
