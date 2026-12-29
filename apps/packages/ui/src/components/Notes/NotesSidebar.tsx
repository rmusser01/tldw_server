import React from 'react'
import type { InputRef } from 'antd'
import { Input, Pagination, Typography, Select, Button, Tooltip, Popover, Spin } from 'antd'
import {
  Plus as PlusIcon,
  Search as SearchIcon,
  SlidersHorizontal as FilterSortIcon,
  X as CloseIcon,
} from 'lucide-react'
import { useTranslation } from 'react-i18next'
import NotesBulkActionsBar, { type NotesBulkRunControls } from './NotesBulkActionsBar'
import NotesTrashSearch from './NotesTrashSearch'
import type { NotesBulkSelectionControls } from './hooks/useNotesMatchingSelection'
import NotesListPanel from '@/components/Notes/NotesListPanel'
import NotesActionsMenu from '@/components/Notes/NotesActionsMenu'
import CollapsibleSection from '@/components/Notes/CollapsibleSection'
import NotesCollectionControls from '@/components/Notes/NotesCollectionControls'
import NotesTagFilterSelect from '@/components/Notes/NotesTagFilterSelect'
import NotesTagLimitNotice from '@/components/Notes/NotesTagLimitNotice'
import NotesViewControls, { buildNotesViewOptions } from '@/components/Notes/NotesViewControls'
import type { NotesTagMatch } from '@/components/Notes/hooks/useNotesListManagement'
import NotesListErrorMessage from '@/components/Notes/NotesListErrorMessage'
import NotesSectionHelpButton from '@/components/Notes/NotesSectionHelpButton'
import type { NoteListItem } from '@/components/Notes/notes-manager-types'
import type {
  NotesSortOption,
  NotesListViewMode,
  MoodboardSummary,
  NotebookFilterOption,
  ExportProgressState,
} from './notes-manager-types'
import { NOTES_LIST_REGION_ID } from './notes-manager-utils'
import { buildNotesSortOptions } from './notes-sort-options'
import { useHasContentBelow } from './hooks/useHasContentBelow'
import type { ServerCapabilities } from '@/services/tldw/server-capabilities'
import type { NotesRecentOpenedEntry } from '@/services/settings/ui-settings'
import {
  NOTES_SEARCH_INPUT_ATTR,
  useNotesOffCanvasList,
} from './hooks/useNotesOffCanvasList'
import { focusActiveNotesListRow, isImeComposing } from './notes-list-keyboard'
import { CAPTURED_NOTE_KEYWORD } from '@/services/note-capture'
import { NOTES_MAX_FILTER_TOKENS, limitNotesFilterTokens } from '@/services/notes-filter-tokens'

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface ActiveFilterSummary {
  countText: string
  detailsText: string
}

export interface NotesSidebarProps {
  // Layout
  isMobileViewport: boolean
  mobileSidebarOpen: boolean
  sidebarCollapsed: boolean

  // List state
  listMode: 'active' | 'trash'
  listViewMode: NotesListViewMode
  /** Inbox is a scope beside Notes and Trash; it persists across views (R2-ORG-01). */
  inboxScope?: boolean
  page: number
  pageSize: number
  total: number
  sortOption: NotesSortOption
  /** A text search is active, so the sort menu offers Best match (NL-07). */
  sortBestMatchAvailable?: boolean
  selectedId: string | number | null

  // Data
  visibleNotes: NoteListItem[]
  filteredCount: number
  timelineSections: Array<{
    key: string
    label: string
    notes: NoteListItem[]
  }>
  recentNotes: NotesRecentOpenedEntry[]
  pinnedNoteIds: string[]
  pinnedNoteIdSet: Set<string>

  // Filters
  queryInput: string
  hasActiveFilters: boolean
  activeFilterSummary: ActiveFilterSummary | null
  keywordTokens: string[]
  keywordOptions: string[]
  availableKeywords: string[]
  /** How several tag filters combine (NL-N1); the choice shows once two or more apply. */
  tagMatch?: NotesTagMatch
  tagMatchApplies?: boolean
  onTagMatchChange?: (match: NotesTagMatch) => void

  // Notebook
  notebookOptions: NotebookFilterOption[]
  selectedNotebookId: number | null
  selectedNotebook: NotebookFilterOption | null

  // Moodboard
  moodboards: MoodboardSummary[]
  selectedMoodboardId: number | null
  selectedMoodboard: MoodboardSummary | null
  isMoodboardsFetching: boolean
  moodboardListError: string | null
  retryMoodboards: () => void
  moodboardTotalPages: number
  moodboardCanGoPrev: boolean
  moodboardCanGoNext: boolean
  moodboardRangeStart: number
  moodboardRangeEnd: number

  // Bulk selection
  bulkSelectedIds: string[]

  // Search tips
  searchTipsContent: React.ReactNode

  // Search query (committed, for NotesListPanel)
  query: string

  // Fetching / online
  isFetching: boolean
  /** The rows belong to the previous page or search while this one loads. */
  isPlaceholderData?: boolean
  /** The list's query has returned at least once (see NotesListPanel). */
  listLoaded?: boolean
  hasListError?: boolean
  listErrorMessage?: string | null
  isStaleResults?: boolean
  isOnline: boolean
  demoEnabled: boolean
  capsLoading: boolean
  capabilities: ServerCapabilities | null

  // Offline drafts
  queuedOfflineDraftCount: number

  // NotesListPanel props
  conversationLabelById: Record<string, string>
  importSubmitting: boolean
  exportProgress: ExportProgressState | null
  cancelExport?: () => void

  // Callbacks - sidebar controls
  setMobileSidebarOpen: (open: boolean) => void
  setListViewMode: (mode: NotesListViewMode) => void
  setInboxScope?: (inbox: boolean) => void
  setPage: React.Dispatch<React.SetStateAction<number>>
  setPageSize: React.Dispatch<React.SetStateAction<number>>
  setSortOption: (option: NotesSortOption) => void
  setQueryInput: (value: string) => void
  searchInputRef?: React.Ref<InputRef>
  setSelectedMoodboardId: (id: number | null) => void
  setSelectedNotebookId: (id: number | null) => void
  setSearchTipsQuery: (query: string) => void
  retryList: () => void

  // Callbacks - actions
  handleNewNote: () => Promise<void>
  switchListMode: (mode: 'active' | 'trash') => void
  handleSelectNote: (id: string | number) => Promise<void>
  /** Enter on a list row: open the note and focus the editor (AX-03). */
  handleOpenNoteFromKeyboard?: (id: string | number) => Promise<void>
  handleClearFilters: () => void
  handleKeywordFilterSearch: (text: string) => void
  handleKeywordFilterChange: (vals: string[] | string) => void
  handleToggleBulkSelection: (id: string | number, checked: boolean, shiftKey: boolean) => void
  clearSearchQueryTimeout: () => void
  setQuery: (query: string) => void
  openKeywordPicker: () => void
  createNotebookFromCurrentKeywords: () => void
  removeSelectedNotebook: () => Promise<void>
  migrateSelectedNotebookToMoodboard?: () => Promise<void>
  createMoodboard: () => Promise<void>
  renameMoodboard: () => Promise<void>
  deleteMoodboard: () => Promise<void>
  addNoteToMoodboard: (noteId: string | number) => Promise<void>
  removeNoteFromMoodboard?: (noteId: string | number) => Promise<void>
  updateMoodboardRules?: (updates: {
    description?: string | null
    smartRule?: Record<string, unknown> | null
  }) => Promise<boolean>
  clearBulkSelection: () => void
  exportSelectedBulk: () => void
  addTagsToSelectedBulk: () => Promise<void>
  deleteSelectedBulk: () => Promise<void>
  /** Trash: restore the selected notes (NL-05). */
  restoreSelectedBulk?: () => Promise<unknown>
  /** The Move to Trash Undo offer, shown above the list while the list is visible (XP-17). */
  undoBanner?: React.ReactNode
  /** Trash search (NL-05). */
  trashQuery?: string
  setTrashQuery?: (query: string) => void
  /** Opens the chat a list row came from (NL-04). */
  openLinkedChat?: (conversationId: string) => void
  /** The running bulk action and its failures (NL-05). */
  bulkRun?: NotesBulkRunControls
  /** Select all on the page, or every matching note (NL-05). */
  bulkSelection?: NotesBulkSelectionControls
  toggleNotePinned: (id: string | number) => Promise<void>
  restoreNote: (id: string | number, version?: number) => Promise<void>
  purgeNote?: (id: string | number, version?: number) => Promise<void>
  emptyTrash?: () => Promise<void>
  exportAll: () => Promise<void>
  exportAllCSV: () => Promise<void>
  exportAllJSON: () => Promise<void>
  openImportPicker: () => void
  onSyncFolder: () => void
  resetEditor: () => void
  renderKeywordLabelWithFrequency: (
    keyword: string,
    options?: { includeCount?: boolean; testIdPrefix?: string }
  ) => React.ReactNode

  // Navigation
  onOpenSettings: () => void
  onOpenHealth: () => void
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

const NotesSidebar: React.FC<NotesSidebarProps> = ({
  undoBanner,
  // Layout
  isMobileViewport,
  mobileSidebarOpen,
  sidebarCollapsed,

  // List state
  listMode,
  listViewMode,
  inboxScope = false,
  page,
  pageSize,
  total,
  sortOption,
  sortBestMatchAvailable,
  selectedId,

  // Data
  visibleNotes,
  filteredCount,
  timelineSections,
  recentNotes,
  pinnedNoteIds,
  pinnedNoteIdSet,

  // Filters
  queryInput,
  hasActiveFilters,
  activeFilterSummary,
  keywordTokens,
  keywordOptions,
  availableKeywords,
  tagMatch = 'all',
  tagMatchApplies = false,
  onTagMatchChange,

  // Notebook
  notebookOptions,
  selectedNotebookId,
  selectedNotebook,

  // Moodboard
  moodboards,
  selectedMoodboardId,
  selectedMoodboard,
  isMoodboardsFetching,
  moodboardListError,
  retryMoodboards,
  moodboardTotalPages,
  moodboardCanGoPrev,
  moodboardCanGoNext,
  moodboardRangeStart,
  moodboardRangeEnd,

  // Bulk selection
  bulkSelectedIds,

  // Search tips
  searchTipsContent,

  // Search query (committed)
  query,

  // Fetching / online
  isFetching,
  isPlaceholderData = false,
  listLoaded = false,
  hasListError = false,
  listErrorMessage = null,
  isStaleResults = false,
  isOnline,
  demoEnabled,
  capsLoading,
  capabilities,

  // Offline drafts
  queuedOfflineDraftCount,

  // NotesListPanel props
  conversationLabelById,
  importSubmitting,
  exportProgress,
  cancelExport,

  // Callbacks - sidebar controls
  setMobileSidebarOpen,
  setListViewMode,
  setInboxScope,
  setPage,
  setPageSize,
  setSortOption,
  setQueryInput,
  searchInputRef,
  setSelectedMoodboardId,
  setSelectedNotebookId,
  setSearchTipsQuery,
  retryList,

  // Callbacks - actions
  handleNewNote,
  switchListMode,
  handleSelectNote,
  handleOpenNoteFromKeyboard,
  handleClearFilters,
  handleKeywordFilterSearch,
  handleKeywordFilterChange,
  handleToggleBulkSelection,
  clearSearchQueryTimeout,
  setQuery,
  openKeywordPicker,
  createNotebookFromCurrentKeywords,
  removeSelectedNotebook,
  migrateSelectedNotebookToMoodboard,
  createMoodboard,
  renameMoodboard,
  deleteMoodboard,
  addNoteToMoodboard,
  removeNoteFromMoodboard,
  updateMoodboardRules,
  clearBulkSelection,
  exportSelectedBulk,
  addTagsToSelectedBulk,
  deleteSelectedBulk,
  openLinkedChat,
  restoreSelectedBulk,
  trashQuery = '',
  setTrashQuery,
  bulkRun,
  bulkSelection,
  toggleNotePinned,
  restoreNote,
  purgeNote,
  emptyTrash,
  exportAll,
  exportAllCSV,
  exportAllJSON,
  openImportPicker,
  onSyncFolder,
  resetEditor,
  renderKeywordLabelWithFrequency,

  // Navigation
  onOpenSettings,
  onOpenHealth,
}) => {
  const { t } = useTranslation(['option', 'common'])
  const controlsRef = React.useRef<HTMLDivElement>(null)
  const { overflows: controlsOverflow, moreBelow: controlsHaveMoreBelow } = useHasContentBelow(controlsRef)
  const showMoreControls = React.useCallback(() => {
    const controls = controlsRef.current
    if (!controls) return
    controls.scrollTop += Math.max(1, Math.floor(controls.clientHeight * 0.8))
  }, [])
  const offCanvas = useNotesOffCanvasList({
    isMobileViewport,
    mobileSidebarOpen,
    sidebarCollapsed,
    setMobileSidebarOpen,
  })
  const renderHelpButton = React.useCallback(
    (label: string) => (
      <NotesSectionHelpButton label={label} />
    ),
    []
  )

  // The Filter & sort panel is closed until asked for, and remembers it (RN-NAV-01).
  const [filterSortOpen, setFilterSortOpen] = React.useState(() => {
    try {
      return localStorage.getItem('notes-filter-sort-open') === 'true'
    } catch {
      return false
    }
  })
  const toggleFilterSort = React.useCallback(() => {
    setFilterSortOpen((open) => {
      try {
        localStorage.setItem('notes-filter-sort-open', String(!open))
      } catch {
        /* ignore */
      }
      return !open
    })
  }, [])

  // Compute active filter count for badge
  const activeFilterCount =
    (inboxScope ? 1 : 0) +
    keywordTokens.length +
    (selectedNotebookId != null ? 1 : 0) +
    (queryInput.trim() ? 1 : 0)
  // The search takes at most 20 tags, counting Inbox and the saved filter (W7-4).
  const tagLimit = limitNotesFilterTokens({
    required: [
      ...(inboxScope && listMode === 'active' ? [CAPTURED_NOTE_KEYWORD] : []),
      ...(selectedNotebook?.keywords ?? [])
    ],
    picked: keywordTokens
  })
  // With no rows yet, "0 total" would be wrong while the first page loads (NL-16).
  // A refetch of a loaded empty list keeps its count.
  const isLoadingFirstRows = isFetching && filteredCount === 0 && (isPlaceholderData || !listLoaded)
  const rangeStart = filteredCount > 0 ? (page - 1) * pageSize + 1 : 0
  const rangeEnd = filteredCount > 0 ? Math.min(total, rangeStart + filteredCount - 1) : 0
  const headerCountLabel = hasListError
    ? t('option:notesSearch.headerRefreshFailed', {
        defaultValue: 'Refresh failed'
      })
    : isLoadingFirstRows
      ? t('option:notesSearch.headerLoading', {
          defaultValue: 'Loading…'
        })
    : hasActiveFilters
      ? total > filteredCount && filteredCount > 0
        ? t('option:notesSearch.headerCountRange', {
            defaultValue: '{{start}}–{{end}} of {{total}}',
            start: rangeStart,
            end: rangeEnd,
            total
          })
        : t('option:notesSearch.headerCount', {
            defaultValue: '{{visible}} of {{total}}',
            visible: filteredCount,
            total
          })
      : t('option:notesSearch.headerCountFallback', {
          defaultValue: '{{total}} total',
          total
        })

  const currentViewLabel =
    buildNotesViewOptions(t).find((option) => option.value === listViewMode)?.label ?? ''
  const switchViewMode = React.useCallback(
    (mode: NotesListViewMode) => {
      setListViewMode(mode)
      setPage(1)
      if (isMobileViewport && (mode === 'graph' || mode === 'tasks')) {
        setMobileSidebarOpen(false)
      }
    },
    [isMobileViewport, setListViewMode, setMobileSidebarOpen, setPage]
  )
  // Notes and Inbox are scopes for List, Timeline and Graph; from Collection or Tasks they return to List.
  const switchScope = (scope: 'notes' | 'inbox') => {
    const inbox = scope === 'inbox'
    if (listMode !== 'active') void switchListMode('active')
    if (listViewMode === 'moodboard' || listViewMode === 'tasks') switchViewMode('list')
    if (inbox === inboxScope && listMode === 'active') return
    setInboxScope?.(inbox)
    setPage(1)
  }

  const listErrorState = hasListError ? (
    <div
      className="rounded-md border border-danger/30 bg-danger/5 px-3 py-4 text-sm text-text"
      data-testid="notes-list-error-state"
      role="alert"
    >
      {(listMode !== 'active' || listViewMode !== 'moodboard') && (
        <div className="font-medium">
          {t('option:notesSearch.listErrorTitle', {
            defaultValue: 'Could not load notes'
          })}
        </div>
      )}
      <div className="mt-1 text-text-muted">
        <NotesListErrorMessage
          message={listErrorMessage}
          fallback={t('option:notesSearch.listErrorFallback', {
            defaultValue: 'The notes list is unavailable right now.'
          })}
        />
      </div>
      <Button size="small" className="mt-3" onClick={retryList}>
        {t('common:retry', { defaultValue: 'Retry' })}
      </Button>
    </div>
  ) : null

  return (
      <aside
        ref={offCanvas.asideRef}
        id={NOTES_LIST_REGION_ID}
        tabIndex={-1}
        role={offCanvas.isModal ? 'dialog' : 'region'}
        aria-modal={offCanvas.isModal || undefined}
        aria-hidden={offCanvas.hidden || undefined}
        aria-label={t('option:notesSearch.notesListRegionLabel', {
          defaultValue: 'Notes list'
        })}
        data-testid="notes-list-region"
        data-notes-list-dialog={offCanvas.isModal || undefined}
        onKeyDown={offCanvas.handleKeyDown}
        className={
          isMobileViewport
            ? `absolute left-0 top-0 z-40 h-full w-[min(92vw,420px)] max-w-full transform border-r border-border bg-surface shadow-xl transition-transform duration-300 ease-in-out motion-reduce:transition-none focus:outline-none focus:ring-2 focus:ring-focus ${
                mobileSidebarOpen ? 'translate-x-0' : '-translate-x-full'
              }`
            : `h-full min-h-0 flex-shrink-0 transition-all duration-300 ease-in-out motion-reduce:transition-none focus:outline-none focus:ring-2 focus:ring-focus ${
                sidebarCollapsed ? 'w-0 overflow-hidden' : 'w-[300px] lg:w-[340px] xl:w-[380px]'
              }`
        }
        style={isMobileViewport ? { minHeight: '100%', height: '100%' } : undefined}
      >
        <div
          className={`flex h-full flex-col overflow-hidden border border-border bg-surface ${
            isMobileViewport ? '' : 'rounded-lg'
          }`}
        >
          {/* Toolbar Section */}
          <div
            ref={controlsRef}
            // RN-NAV-01: tighter on desktop so the list below keeps 12 rows at 1440×900.
            className="min-h-0 flex-shrink overflow-y-auto border-b border-border p-4 md:py-3 bg-surface"
            style={{ maxHeight: '50%' }}
            data-testid="notes-sidebar-controls"
          >
            {/* ---- Always visible: Header row ---- */}
            <div className="flex items-center justify-between mb-3 md:mb-2">
              <div className="flex min-w-0 items-baseline">
                <div
                  className="text-xs uppercase tracking-[0.16em] text-text-muted"
                  data-testid="notes-sidebar-header-label"
                >
                  {listMode === 'trash'
                    ? t('option:notesSearch.trashHeaderLabel', { defaultValue: 'Trash' })
                    : inboxScope
                      ? t('option:notesSearch.inboxHeaderLabelWithView', {
                          defaultValue: 'Inbox · {{view}}',
                          view: currentViewLabel
                        })
                      : t('option:notesSearch.headerLabelWithView', {
                          // The header names the view (NL-12).
                          defaultValue: 'Notes · {{view}}',
                          view: currentViewLabel
                        })}
                </div>
                <span
                  className="ml-2 text-xs uppercase tracking-[0.16em] text-text-muted"
                  data-testid="notes-header-count"
                >
                  {headerCountLabel}
                </span>
              </div>
              <div className="flex items-center gap-1">
                <Tooltip
                  placement="bottom"
                  mouseEnterDelay={0.4}
                  styles={{ root: { pointerEvents: 'none' } }}
                  title={t('option:notesSearch.newTooltip', {
                    defaultValue: 'Create a new note'
                  })}
                >
                  <Button
                    type="text"
                    htmlType="button"
                    shape="circle"
                    onClick={(event) => {
                      event.stopPropagation()
                      void handleNewNote()
                    }}
                    className={`flex items-center justify-center ${isMobileViewport ? 'min-h-[44px] min-w-[44px]' : ''}`}
                    icon={(<PlusIcon className="w-4 h-4" />)}
                    aria-label={t('option:notesSearch.new', {
                      defaultValue: 'New note'
                    })}
                    data-testid="notes-new-note-button"
                  />
                </Tooltip>
                <NotesActionsMenu
                  isOnline={isOnline}
                  isTrashView={listMode === 'trash'}
                  hasNotes={visibleNotes.length > 0}
                  capsLoading={capsLoading}
                  capabilities={capabilities || null}
                  importInProgress={importSubmitting}
                  exportInProgress={exportProgress != null}
                  touchTargetClass={isMobileViewport ? 'min-h-[44px] min-w-[44px]' : ''}
                  onImportNotes={openImportPicker}
                  onSyncFolder={onSyncFolder}
                  onExportAllMd={() => {
                    void exportAll()
                  }}
                  onExportAllCsv={() => {
                    void exportAllCSV()
                  }}
                  onExportAllJson={() => {
                    void exportAllJSON()
                  }}
                />
                {isMobileViewport && (
                  <Button
                    type="text"
                    shape="circle"
                    onClick={(event) => {
                      event.stopPropagation()
                      setMobileSidebarOpen(false)
                    }}
                    className="flex min-h-[44px] min-w-[44px] items-center justify-center"
                    icon={(<CloseIcon className="w-4 h-4" aria-hidden="true" />)}
                    aria-label={t('option:notesSearch.closeMobileSidebar', {
                      defaultValue: 'Close notes list'
                    })}
                    data-testid="notes-mobile-sidebar-close"
                  />
                )}
              </div>
            </div>

            <div className="space-y-2">
              {/* ---- Search first: above Views, so it is the first control after the header (NL-04, NL-12) ---- */}
              {listMode === 'active' ? (
                <div className="space-y-2">
                  <div className="flex items-center gap-1">
                    <div className="w-full min-w-0">
                      <Input
                        allowClear
                        placeholder={t('option:notesSearch.placeholder', {
                          defaultValue: 'Search notes... (use quotes for exact match)'
                        })}
                        prefix={(<SearchIcon className="w-4 h-4 text-text-subtle" aria-hidden="true" />)}
                        value={queryInput}
                        aria-label={t('option:notesSearch.searchInputAriaLabel', {
                          defaultValue: 'Search notes'
                        })}
                        onChange={(e) => {
                          setQueryInput(e.target.value)
                        }}
                        onPressEnter={() => {
                          clearSearchQueryTimeout()
                          setQuery(queryInput)
                          setPage(1)
                        }}
                        onKeyDown={(event) => {
                          // ArrowDown moves to the results, as the list hint says (R2-ORG-05). An IME keeps its arrows.
                          if (event.key === 'ArrowDown' && !event.altKey && !event.ctrlKey && !event.metaKey && !event.shiftKey && !isImeComposing(event.nativeEvent)) {
                            if (focusActiveNotesListRow(offCanvas.asideRef.current)) event.preventDefault()
                            return
                          }
                          if (event.key !== 'Escape' || event.altKey || event.ctrlKey || event.metaKey) return
                          // First Escape clears the search; the next one moves to the results (AX-03).
                          if (queryInput.length > 0) {
                            event.preventDefault()
                            event.stopPropagation()
                            clearSearchQueryTimeout()
                            setQueryInput('')
                            setQuery('')
                            setPage(1)
                            return
                          }
                          // In the mobile dialog an empty-search Escape closes the list instead.
                          if (offCanvas.isModal) return
                          const aside = offCanvas.asideRef.current
                          if (focusActiveNotesListRow(aside)) event.preventDefault()
                        }}
                        ref={searchInputRef}
                        {...{ [NOTES_SEARCH_INPUT_ATTR]: '' }}
                      />
                    </div>
                    <Button
                      type="text"
                      htmlType="button"
                      onClick={toggleFilterSort}
                      className={`relative flex shrink-0 items-center justify-center ${isMobileViewport ? 'min-h-[44px] min-w-[44px]' : ''}`}
                      icon={(<FilterSortIcon className="w-4 h-4" aria-hidden="true" />)}
                      aria-label={t('option:notesSearch.filterSortToggle', {
                        defaultValue: 'Filter and sort'
                      })}
                      aria-expanded={filterSortOpen}
                      aria-controls="notes-filter-sort-panel"
                      // The aria-label hides the badge, so the count is the description.
                      aria-describedby={activeFilterCount > 0 ? 'notes-filter-sort-count' : undefined}
                      data-testid="notes-filter-sort-toggle"
                    >
                      {activeFilterCount > 0 && (
                        <span
                          className="ml-0.5 inline-flex items-center rounded-full bg-primary/10 px-1.5 py-0.5 text-caption font-medium text-primary"
                          data-testid="notes-filter-sort-badge"
                        >
                          {activeFilterCount}
                          <span id="notes-filter-sort-count" className="sr-only">
                            {t('option:notesSearch.filterSortActiveCount', {
                              defaultValue: 'Active filters: {{count}}',
                              count: activeFilterCount
                            })}
                          </span>
                        </span>
                      )}
                    </Button>
                  </div>
                  <div
                    id="notes-filter-sort-panel"
                    role="region"
                    aria-label={t('option:notesSearch.filterSortToggle', {
                      defaultValue: 'Filter and sort'
                    })}
                    hidden={!filterSortOpen}
                    className="space-y-2 rounded border border-border bg-surface2 p-2"
                    data-testid="notes-filter-sort-panel"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-caption text-text-muted">
                        {t('option:notesSearch.sortLabel', { defaultValue: 'Sort' })}
                      </span>
                      <Select
                        value={sortOption}
                        onChange={(value) => {
                          setSortOption(value as NotesSortOption)
                          setPage(1)
                        }}
                        className="min-w-0 flex-1"
                        size="small"
                        data-testid="notes-sort-select"
                        aria-label={t('option:notesSearch.sortAriaLabel', {
                          defaultValue: 'Sort notes'
                        })}
                        options={buildNotesSortOptions(t, {
                          bestMatchAvailable: Boolean(sortBestMatchAvailable)
                        })}
                      />
                    </div>
                    <CollapsibleSection
                      title={t('option:notesSearch.organizeSectionTitle', {
                        defaultValue: 'Saved filters'
                      })}
                      titleAccessory={
                        <Tooltip
                          title={t('option:notesSearch.organizeHelpTooltip', {
                            defaultValue: 'Saved filters group notes by tags. To group notes by hand, choose the Collection view.'
                          })}
                        >
                          {renderHelpButton(
                            t('option:notesSearch.organizeHelpLabel', {
                              defaultValue: 'Saved filters help'
                            })
                          )}
                        </Tooltip>
                      }
                      defaultOpen={false}
                      storageKey="organize"
                      testId="notes-section-organize"
                    >
                      {listMode === 'active' && (
                        <div className="space-y-1">
                          <div className="flex items-center gap-2">
                            <Select
                              className="min-w-0 flex-1"
                              size="small"
                              aria-label={t('option:notesSearch.notebookSelectAriaLabel', {
                                defaultValue: 'Saved filter'
                              })}
                              value={selectedNotebookId ?? undefined}
                              onChange={(value) => {
                                if (value == null) {
                                  setSelectedNotebookId(null)
                                  setPage(1)
                                  return
                                }
                                const parsed = Number(value)
                                if (!Number.isFinite(parsed)) {
                                  setSelectedNotebookId(null)
                                  return
                                }
                                setSelectedNotebookId(Math.floor(parsed))
                                setPage(1)
                              }}
                              allowClear
                              placeholder={t('option:notesSearch.notebookAllOption', {
                                defaultValue: 'All saved filters'
                              })}
                              options={notebookOptions.map((notebook) => ({
                                value: notebook.id,
                                label: `${notebook.name} (${notebook.keywords.length})`
                              }))}
                              data-testid="notes-notebook-select"
                            />
                            <Button
                              size="small"
                              onClick={createNotebookFromCurrentKeywords}
                              disabled={keywordTokens.length === 0}
                              data-testid="notes-save-notebook"
                            >
                              {t('option:notesSearch.notebookSaveAction', {
                                defaultValue: 'Save'
                              })}
                            </Button>
                            <Button
                              size="small"
                              danger
                              onClick={() => {
                                void removeSelectedNotebook()
                              }}
                              disabled={selectedNotebookId == null}
                              data-testid="notes-remove-notebook"
                            >
                              {t('option:notesSearch.notebookRemoveAction', {
                                defaultValue: 'Remove'
                              })}
                            </Button>
                          </div>
                          {selectedNotebook && migrateSelectedNotebookToMoodboard ? (
                            <Button
                              size="small"
                              type="link"
                              className="!h-auto !px-0 text-xs"
                              onClick={() => {
                                void migrateSelectedNotebookToMoodboard()
                              }}
                              data-testid="notes-notebook-migrate-collection"
                            >
                              {t('option:notesSearch.notebookMigrateToCollection', {
                                defaultValue: 'Convert to smart collection'
                              })}
                            </Button>
                          ) : null}
                          <Typography.Text
                            type="secondary"
                            className="block text-caption text-text-muted"
                            data-testid="notes-notebook-helper-text"
                          >
                            {selectedNotebook
                              ? selectedNotebook.keywords.length === 0
                                ? t('option:notesSearch.notebookHelperSelectedNoTags', {
                                    defaultValue: 'This saved filter has no tags, so it does not narrow the list.'
                                  })
                                : t('option:notesSearch.notebookHelperSelectedAllTags', {
                                    // A saved filter always matches all of its tags (decision 19).
                                    defaultValue: 'Shows notes that have all of its tags: {{tags}}.',
                                    tags: selectedNotebook.keywords.join(', ')
                                  })
                              : t('option:notesSearch.notebookHelperDefaultAllTags', {
                                  defaultValue:
                                    'Save the picked tags as a saved filter. A saved filter shows notes that have all of its tags.'
                                })}
                          </Typography.Text>
                          {selectedNotebook?.droppedKeywords?.length ? (
                            // An older filter trimmed to the search's 20 tags on load (W7-4).
                            <Typography.Text
                              type="secondary"
                              className="block text-caption text-text-muted"
                              data-testid="notes-notebook-trimmed-notice"
                            >
                              {t('option:notesSearch.notebookTrimmedNotice', {
                                defaultValue:
                                  'This saved filter had {{total}} tags. Notes search takes at most {{max}}, so it uses the first {{max}}. Left out: {{tags}}.',
                                total: selectedNotebook.keywords.length + selectedNotebook.droppedKeywords.length,
                                max: NOTES_MAX_FILTER_TOKENS,
                                tags: selectedNotebook.droppedKeywords.join(', ')
                              })}
                            </Typography.Text>
                          ) : null}
                        </div>
                      )}
                    </CollapsibleSection>
                    <div className="space-y-2" data-testid="notes-section-filters">
                      {/* Inbox is the one way to list captured notes (NL-12). */}
                      <div className="flex items-center justify-end gap-2">
                        <Popover
                          trigger="click"
                          content={searchTipsContent}
                          placement="bottomRight"
                          onOpenChange={(open) => {
                            if (!open) setSearchTipsQuery('')
                          }}
                          title={t('option:notesSearch.searchTipsTitle', {
                            defaultValue: 'Search tips'
                          })}
                        >
                          <Button
                            size="small"
                            type="link"
                            className="!px-0 text-xs"
                            data-testid="notes-search-tips-button"
                          >
                            {t('option:notesSearch.searchTipsAction', {
                              defaultValue: 'Search tips'
                            })}
                          </Button>
                        </Popover>
                      </div>
                      <div>
                        <NotesTagFilterSelect
                          value={keywordTokens}
                          options={keywordOptions}
                          renderOptionLabel={(keyword) =>
                            renderKeywordLabelWithFrequency(keyword, {
                              includeCount: true,
                              testIdPrefix: 'notes-keyword-filter-option-label'
                            })
                          }
                          onSearch={handleKeywordFilterSearch}
                          onChange={handleKeywordFilterChange}
                          maxCount={keywordTokens.length + tagLimit.room}
                        />
                        <NotesTagLimitNotice limit={tagLimit} />
                      </div>
                      {tagMatchApplies && onTagMatchChange ? (
                        <div
                          role="group"
                          aria-labelledby="notes-tag-match-label"
                          className="flex flex-wrap items-center gap-1 text-xs"
                          data-testid="notes-tag-match"
                        >
                          <span id="notes-tag-match-label" className="text-text-muted">
                            {t('option:notesSearch.tagMatchLabel', { defaultValue: 'Show notes with' })}
                          </span>
                          {([
                            ['all', t('option:notesSearch.tagMatchAll', { defaultValue: 'All these tags' })],
                            ['any', t('option:notesSearch.tagMatchAny', { defaultValue: 'Any of these tags' })]
                          ] as const).map(([value, label]) => (
                            <Button
                              key={value}
                              size="small"
                              type={tagMatch === value ? 'primary' : 'default'}
                              aria-pressed={tagMatch === value}
                              onClick={() => onTagMatchChange(value)}
                              className="text-xs"
                              data-testid={`notes-tag-match-${value}`}
                            >
                              {label}
                            </Button>
                          ))}
                        </div>
                      ) : null}
                      <div className="flex items-center justify-between gap-2">
                        <div className="inline-flex items-center gap-1">
                          <Button
                            size="small"
                            onClick={openKeywordPicker}
                            disabled={!isOnline}
                            className="text-xs"
                          >
                            {t('option:notesSearch.keywordsBrowse', {
                              defaultValue: 'Browse tags'
                            })}
                          </Button>
                          <Tooltip
                            title={t('option:notesSearch.tagsHelpTooltip', {
                              defaultValue: 'Tags help you organize and filter notes. Add tags in the editor, then filter here.'
                            })}
                          >
                            {renderHelpButton(
                              t('option:notesSearch.tagsHelpLabel', {
                                defaultValue: 'Tags help'
                              })
                            )}
                          </Tooltip>
                        </div>
                        {availableKeywords.length > 0 && (
                          <Typography.Text
                            type="secondary"
                            className="text-caption text-text-muted"
                          >
                            {t('option:notesSearch.keywordsBrowseCount', {
                              defaultValue: '{{count}} available',
                              count: availableKeywords.length
                            })}
                          </Typography.Text>
                        )}
                      </div>
                      <Typography.Text
                        type="secondary"
                        className="block text-caption text-text-muted"
                        data-testid="notes-in-note-search-guidance"
                      >
                        {t('option:notesSearch.inNoteSearchGuidance', {
                          defaultValue: 'For in-note search, use browser Ctrl/Cmd+F.'
                        })}
                      </Typography.Text>
                      {hasActiveFilters && (
                        <Button
                          size="small"
                          onClick={handleClearFilters}
                          className="w-full text-xs"
                          aria-label={t('option:notesSearch.clearAria', {
                            defaultValue: 'Clear active note filters'
                          })}
                        >
                          {t('option:notesSearch.clear', {
                            defaultValue: 'Clear search & filters'
                          })}
                        </Button>
                      )}
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-caption text-text-muted">
                        {t('option:notesSearch.notesPerPage', { defaultValue: 'Notes per page' })}
                      </span>
                      <Select
                        value={pageSize}
                        onChange={(size) => {
                          setPageSize(Number(size))
                          setPage(1)
                        }}
                        className="min-w-0 flex-1"
                        size="small"
                        data-testid="notes-page-size-select"
                        aria-label={t('option:notesSearch.notesPerPage', { defaultValue: 'Notes per page' })}
                        options={[20, 50, 100].map((size) => ({
                          value: size,
                          label: t('option:notesSearch.pageSizeValue', {
                            defaultValue: '{{size}} / page',
                            size
                          })
                        }))}
                      />
                    </div>
                  </div>
                  {activeFilterSummary && (
                    <div
                      className="rounded border border-border bg-surface2 px-2 py-1.5"
                      role="status"
                      aria-live="polite"
                      aria-label={t('option:notesSearch.activeFilterSummaryAria', {
                        defaultValue: 'Active filter summary'
                      })}
                      data-testid="notes-active-filter-summary"
                    >
                      <div className="text-caption font-medium text-text">
                        {hasListError
                          ? t('option:notesSearch.headerRefreshFailed', {
                              defaultValue: 'Refresh failed'
                            })
                          : activeFilterSummary.countText}
                      </div>
                      {activeFilterSummary.detailsText ? (
                        <div
                          className="mt-1 text-caption text-text-muted"
                          data-testid="notes-active-filter-summary-details"
                        >
                          {activeFilterSummary.detailsText}
                        </div>
                      ) : null}
                    </div>
                  )}
                </div>
              ) : setTrashQuery ? (
                <div className="space-y-2">
                  <NotesTrashSearch value={trashQuery} onSearch={setTrashQuery} />
                  {emptyTrash && total > 0 && (
                    <div className="flex justify-end">
                      <Button
                        size="small"
                        danger
                        disabled={!isOnline || bulkRun?.progress != null}
                        onClick={() => {
                          void emptyTrash()
                        }}
                        data-testid="notes-trash-empty-button"
                      >
                        {trashQuery
                          ? t('option:notesSearch.emptyTrashAction', { defaultValue: 'Empty Trash' })
                          : t('option:notesSearch.emptyTrashActionCount', {
                              defaultValue: 'Empty Trash ({{count}})',
                              count: total
                            })}
                      </Button>
                    </div>
                  )}
                </div>
              ) : null}
              {/* Notes or Trash, then the view: two choices, kept apart (NL-12). */}
              <NotesViewControls
                scope={listMode === 'trash' ? 'trash' : inboxScope ? 'inbox' : 'notes'}
                listViewMode={listViewMode}
                isMobileViewport={isMobileViewport}
                onScopeChange={(scope) => {
                  if (scope === 'trash') void switchListMode('trash')
                  else switchScope(scope)
                }}
                onViewModeChange={(mode) => {
                  // The Inbox filters List, Timeline and Graph only (R2-ORG-01).
                  if (inboxScope && (mode === 'moodboard' || mode === 'tasks')) setInboxScope?.(false)
                  switchViewMode(mode)
                }}
              />

              {listMode === 'active' ? (
                <>
                  {/* ---- Recent notes ---- */}
                  {recentNotes.length > 0 && (
                    <CollapsibleSection
                      title={t('option:notesSearch.recentNotesHeading', {
                        defaultValue: 'Recent notes'
                      })}
                      defaultOpen={false}
                      storageKey="recent"
                      testId="notes-section-recent"
                    >
                      <div className="space-y-1" data-testid="notes-recent-section">
                        {recentNotes.map((recent) => (
                          <button
                            key={recent.id}
                            type="button"
                            className="block w-full truncate rounded px-2 py-1 text-left text-xs text-text hover:bg-elevated"
                            onClick={() => {
                              void handleSelectNote(recent.id)
                            }}
                            data-testid={`notes-recent-item-${recent.id.replace(/[^a-z0-9_-]/gi, '_')}`}
                          >
                            {recent.title}
                          </button>
                        ))}
                      </div>
                    </CollapsibleSection>
                  )}
                </>
              ) : (
                <>
                  <Typography.Text
                    type="secondary"
                    className="text-caption text-text-muted block"
                  >
                    {t('option:notesSearch.trashHelpText', {
                      defaultValue: 'Restore notes from trash to edit them again.'
                    })}
                  </Typography.Text>
                </>
              )}
            </div>
          </div>
          {/* Below the controls, not over them, so it never covers one (NO-01, R2-ORG-02).
              The strip stays while the controls overflow, so the list does not jump when the cue goes. */}
          {controlsOverflow && (
            <div className="flex h-6 shrink-0 justify-center border-b border-border" data-testid="notes-sidebar-controls-more-slot">
              {controlsHaveMoreBelow && (
                // A pointer affordance: keyboard focus already scrolls the
                // controls, and this cue unmounts once they are shown.
                <Button
                  size="small"
                  type="link"
                  className="text-xs"
                  onClick={showMoreControls}
                  tabIndex={-1}
                  aria-hidden="true"
                  data-testid="notes-sidebar-controls-more"
                >
                  {t('option:notesSearch.controlsMoreBelow', {
                    defaultValue: 'More filters below'
                  })}
                </Button>
              )}
            </div>
          )}

          {undoBanner}

          {/* Notes List Section */}
          <div className="min-h-[240px] flex-1 overflow-y-auto" data-testid="notes-sidebar-results">
            {listMode === 'active' && listViewMode === 'timeline' ? (
              <div className="h-full overflow-y-auto px-3 py-3" data-testid="notes-timeline-view">
                {/* Heads the date groups' h3s in the outline (AX-14). */}
                <h2 className="sr-only">
                  {t('option:notesSearch.resultsLabel', { defaultValue: 'Results' })}
                </h2>
                {listErrorState || (isFetching && (
                  <div className="mb-3 inline-flex items-center gap-2 text-xs text-text-muted">
                    <Spin size="small" />
                    <span>
                      {t('option:notesSearch.timelineLoading', {
                        defaultValue: 'Loading notes...'
                      })}
                    </span>
                  </div>
                ))}
                {!listErrorState && timelineSections.length === 0 ? (
                  <div
                    className="rounded-md border border-dashed border-border bg-surface2 px-3 py-4 text-sm text-text-muted"
                    data-testid="notes-timeline-empty"
                  >
                    {t('option:notesSearch.timelineEmpty', {
                      defaultValue: 'No notes match the current filters.'
                    })}
                  </div>
                ) : !listErrorState ? (
                  <div className="space-y-4">
                    {timelineSections.map((section) => (
                      <section key={section.key} data-testid={`notes-timeline-group-${section.key}`}>
                        <h3 className="mb-2 text-label uppercase text-text-muted">
                          {section.label}
                        </h3>
                        <div className="space-y-2">
                          {section.notes.map((note) => {
                            const noteId = String(note.id)
                            const isSelected = selectedId != null && String(selectedId) === noteId
                            const updatedLabel = note.updated_at
                              ? new Date(note.updated_at).toLocaleString()
                              : t('option:notesSearch.timelineUnknownDate', {
                                  defaultValue: 'Unknown date'
                                })
                            return (
                              <button
                                key={noteId}
                                type="button"
                                onClick={() => {
                                  void handleSelectNote(note.id)
                                }}
                                data-testid={`notes-timeline-item-${noteId.replace(/[^a-z0-9_-]/gi, '_')}`}
                                className={`w-full rounded-md border px-3 py-2 text-left transition-colors ${
                                  isSelected
                                    ? 'border-primary bg-primary/10'
                                    : 'border-border bg-surface hover:bg-surface2'
                                }`}
                              >
                                <div className="flex items-center justify-between gap-2">
                                  <span className="truncate text-sm font-medium text-text">
                                    {String(note.title || `Note ${noteId}`)}
                                  </span>
                                  {pinnedNoteIdSet.has(noteId) && (
                                    <span className="text-caption uppercase tracking-[0.08em] text-primary">
                                      {t('option:notesSearch.timelinePinned', {
                                        defaultValue: 'Pinned'
                                      })}
                                    </span>
                                  )}
                                </div>
                                <div className="mt-1 text-caption text-text-muted">{updatedLabel}</div>
                              </button>
                            )
                          })}
                        </div>
                      </section>
                    ))}
                  </div>
                ) : null}
                {total > pageSize && (
                  <div className="mt-3 flex items-center justify-center border-t border-border pt-2" data-testid="notes-timeline-pagination">
                    <Pagination
                      size="small"
                      current={page}
                      pageSize={pageSize}
                      total={total}
                      showSizeChanger={false}
                      showLessItems
                      onChange={(nextPage) => setPage(nextPage)}
                    />
                  </div>
                )}
              </div>
            ) : listMode === 'active' && listViewMode === 'moodboard' ? (
              <div className="h-full overflow-y-auto px-3 py-3" data-testid="notes-moodboard-view">
                <NotesCollectionControls
                  moodboards={moodboards}
                  selectedMoodboardId={selectedMoodboardId}
                  selectedMoodboard={selectedMoodboard}
                  isMoodboardsFetching={isMoodboardsFetching}
                  moodboardListError={moodboardListError}
                  retryMoodboards={retryMoodboards}
                  openNoteId={selectedId}
                  openNoteInCollection={
                    selectedId != null &&
                    visibleNotes.some((note) => String(note.id) === String(selectedId))
                  }
                  availableKeywords={availableKeywords}
                  setSelectedMoodboardId={setSelectedMoodboardId}
                  setPage={setPage}
                  createMoodboard={createMoodboard}
                  renameMoodboard={renameMoodboard}
                  deleteMoodboard={deleteMoodboard}
                  addNoteToMoodboard={addNoteToMoodboard}
                  removeNoteFromMoodboard={removeNoteFromMoodboard}
                  updateMoodboardRules={updateMoodboardRules}
                />
                {listErrorState ? (
                  listErrorState
                ) : selectedMoodboard == null && (isMoodboardsFetching || moodboardListError) ? null : selectedMoodboard == null ? (
                  <div
                    className="space-y-3 rounded-md border border-dashed border-border bg-surface2 px-3 py-4 text-sm text-text-muted"
                    data-testid="notes-moodboard-empty-selection"
                  >
                    {moodboards.length > 0 ? (
                      <p>
                        {t('option:notesSearch.moodboardChoosePrompt', {
                          defaultValue: 'Choose a collection above to see its notes.'
                        })}
                      </p>
                    ) : (
                      <>
                        <p>
                          {t('option:notesSearch.moodboardFirstPrompt', {
                            defaultValue:
                              'A collection is a group of notes you pick by hand. Create one, then add notes to it.'
                          })}
                        </p>
                        <Button
                          type="primary"
                          size="small"
                          onClick={() => {
                            void createMoodboard()
                          }}
                          data-testid="notes-moodboard-empty-create"
                        >
                          {t('option:notesSearch.moodboardCreateAction', {
                            defaultValue: 'New collection'
                          })}
                        </Button>
                      </>
                    )}
                  </div>
                ) : isFetching && (isPlaceholderData || (visibleNotes.length === 0 && !listLoaded)) ? (
                  <div className="mb-3 inline-flex items-center gap-2 text-xs text-text-muted">
                    <Spin size="small" />
                    <span>
                      {t('option:notesSearch.moodboardLoading', {
                        defaultValue: 'Loading collection...'
                      })}
                    </span>
                  </div>
                ) : visibleNotes.length === 0 ? (
                  <div
                    className="rounded-md border border-dashed border-border bg-surface2 px-3 py-4 text-sm text-text-muted"
                    data-testid="notes-moodboard-empty"
                  >
                    <p>
                      {t('option:notesSearch.moodboardEmpty', {
                        defaultValue: 'No notes in this collection yet.'
                      })}
                    </p>
                    <p className="mt-1">
                      {t('option:notesSearch.moodboardEmptyHowToAdd', {
                        defaultValue: 'Open a note from the List view, then come back here and choose Add open note.'
                      })}
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="space-y-3">
                      {visibleNotes.map((note) => {
                        const noteId = String(note.id)
                        const isSelected = selectedId != null && String(selectedId) === noteId
                        const preview = String(note.content_preview || note.content || '').trim()
                        const membership = String(note.membership_source || 'manual')
                        const membershipLabel =
                          membership === 'both'
                            ? t('option:notesSearch.moodboardMembershipBoth', { defaultValue: 'Added + matches automatically' })
                            : membership === 'smart'
                              ? t('option:notesSearch.moodboardMembershipSmart', { defaultValue: 'Matches automatically' })
                              : t('option:notesSearch.moodboardMembershipManual', { defaultValue: 'Added' })
                        return (
                          <div
                            key={noteId}
                            className={`mb-3 w-full break-inside-avoid overflow-hidden rounded-lg border text-left transition-colors ${
                              isSelected
                                ? 'border-primary bg-primary/10'
                                : 'border-border bg-surface hover:bg-surface2'
                            }`}
                          >
                            <button
                              type="button"
                              data-testid={`notes-moodboard-card-${noteId.replace(/[^a-z0-9_-]/gi, '_')}`}
                              onClick={() => {
                                void handleSelectNote(note.id)
                              }}
                              className="block w-full text-left"
                            >
                              {note.cover_image_url ? (
                                <img
                                  src={note.cover_image_url}
                                  alt={String(note.title || `Note ${noteId}`)}
                                  className="h-32 w-full object-cover"
                                />
                              ) : (
                                <div className="flex h-20 w-full items-center justify-center bg-elevated text-xl font-semibold text-text-muted">
                                  {String(note.title || '').trim().slice(0, 1).toUpperCase() || '#'}
                                </div>
                              )}
                              <div className="space-y-2 p-3 pb-2">
                                <div className="line-clamp-2 text-sm font-medium text-text">
                                  {String(note.title || `Note ${noteId}`)}
                                </div>
                                {preview ? (
                                  <div className="line-clamp-4 text-xs text-text-muted">{preview}</div>
                                ) : null}
                              </div>
                            </button>
                            <div className="flex flex-wrap items-center justify-between gap-1.5 px-3 pb-3">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="rounded-full bg-elevated px-2 py-0.5 text-caption uppercase tracking-[0.04em] text-text-muted">
                                  {membershipLabel}
                                </span>
                                {(note.keywords || []).slice(0, 2).map((keyword) => (
                                  <span
                                    key={`${noteId}-${keyword}`}
                                    className="rounded-full border border-border px-2 py-0.5 text-caption text-text-muted"
                                  >
                                    {keyword}
                                  </span>
                                ))}
                              </div>
                              {removeNoteFromMoodboard && membership !== 'smart' ? (
                                <button
                                  type="button"
                                  className="min-h-6 rounded px-1.5 py-0.5 text-caption text-danger hover:bg-danger/10"
                                  data-testid={`notes-moodboard-remove-${noteId.replace(/[^a-z0-9_-]/gi, '_')}`}
                                  aria-label={t('option:notesSearch.moodboardRemoveNoteAria', {
                                    defaultValue: 'Remove {{title}} from collection',
                                    title: String(note.title || `Note ${noteId}`)
                                  })}
                                  onClick={() => {
                                    void removeNoteFromMoodboard(note.id)
                                  }}
                                >
                                  {t('option:notesSearch.moodboardRemoveAction', { defaultValue: 'Remove' })}
                                </button>
                              ) : null}
                            </div>
                          </div>
                        )
                      })}
                    </div>
                    <div
                      className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded border border-border bg-surface px-3 py-2"
                      data-testid="notes-moodboard-pagination"
                    >
                      <Typography.Text
                        type="secondary"
                        className="text-xs text-text-muted"
                        data-testid="notes-moodboard-page-summary"
                      >
                        {t('option:notesSearch.moodboardPageSummary', {
                          defaultValue: 'Showing {{start}}-{{end}} of {{total}}',
                          start: moodboardRangeStart,
                          end: moodboardRangeEnd,
                          total
                        })}
                      </Typography.Text>
                      <div className="flex items-center gap-2">
                        <Select
                          value={pageSize}
                          onChange={(value) => {
                            const parsed = Number(value)
                            if (!Number.isFinite(parsed) || parsed <= 0) return
                            setPageSize(Math.floor(parsed))
                            setPage(1)
                          }}
                          size="small"
                          data-testid="notes-moodboard-page-size"
                          aria-label={t('option:notesSearch.moodboardPageSizeAria', {
                            defaultValue: 'Collection page size'
                          })}
                          options={[10, 20, 50, 100].map((size) => ({
                            value: size,
                            label: t('option:notesSearch.pageSizeValue', {
                              defaultValue: '{{size}} / page',
                              size
                            })
                          }))}
                        />
                        <Button
                          size="small"
                          onClick={() => setPage((current) => Math.max(1, current - 1))}
                          disabled={!moodboardCanGoPrev}
                          data-testid="notes-moodboard-page-prev"
                        >
                          {t('option:notesSearch.pagePrev', {
                            defaultValue: 'Prev'
                          })}
                        </Button>
                        <Typography.Text
                          className="text-xs text-text"
                          data-testid="notes-moodboard-page-index"
                        >
                          {t('option:notesSearch.pageIndexLabel', {
                            defaultValue: 'Page {{page}} / {{pages}}',
                            page,
                            pages: moodboardTotalPages
                          })}
                        </Typography.Text>
                        <Button
                          size="small"
                          onClick={() => setPage((current) => Math.min(moodboardTotalPages, current + 1))}
                          disabled={!moodboardCanGoNext}
                          data-testid="notes-moodboard-page-next"
                        >
                          {t('option:notesSearch.pageNext', {
                            defaultValue: 'Next'
                          })}
                        </Button>
                      </div>
                    </div>
                  </>
                )}
              </div>
            ) : (
              <NotesListPanel
                listMode={listMode}
                searchQuery={listMode === 'trash' ? trashQuery : query}
                conversationLabelById={conversationLabelById}
                bulkSelectedIds={bulkSelectedIds}
                isOnline={isOnline}
                isFetching={isFetching}
                isPlaceholderData={isPlaceholderData}
                listLoaded={listLoaded}
                hasError={hasListError}
                errorMessage={listErrorMessage}
                isStaleResults={isStaleResults}
                demoEnabled={demoEnabled}
                capsLoading={capsLoading}
                capabilities={capabilities || null}
                notes={visibleNotes}
                total={total}
                page={page}
                pageSize={pageSize}
                hasActiveFilters={listMode === 'trash' ? trashQuery.length > 0 : hasActiveFilters}
                selectedId={selectedId}
                pinnedNoteIds={pinnedNoteIds}
                onSelectNote={(id) => {
                  void handleSelectNote(id)
                }}
                onOpenNoteFromKeyboard={(id) => {
                  void (handleOpenNoteFromKeyboard ?? handleSelectNote)(id)
                }}
                onToggleBulkSelection={handleToggleBulkSelection}
                onToggleSelectAllOnPage={bulkSelection?.onSelectAllOnPage}
                onTogglePinned={(id) => {
                  void toggleNotePinned(id)
                }}
                onOpenLinkedChat={openLinkedChat}
                onChangePage={(nextPage, nextPageSize) => {
                  const normalizedPageSize = Number(nextPageSize || pageSize)
                  const sizeChanged = normalizedPageSize !== pageSize
                  setPageSize(normalizedPageSize)
                  setPage(sizeChanged ? 1 : nextPage)
                }}
                onRetry={retryList}
                onClearFilters={listMode === 'trash' && setTrashQuery ? () => setTrashQuery('') : handleClearFilters}
                onCreateNote={() => {
                  void handleNewNote()
                }}
                onResetEditor={() => {
                  if (listMode === 'trash') {
                    void switchListMode('active')
                    return
                  }
                  resetEditor()
                }}
                onOpenSettings={onOpenSettings}
                onOpenHealth={onOpenHealth}
                restoreDisabled={bulkRun?.progress != null}
                onRestoreNote={(id, version) => {
                  void restoreNote(id, version)
                }}
                onPurgeNote={purgeNote ? (id, version) => {
                  void purgeNote(id, version)
                } : undefined}
                exportProgress={exportProgress}
                onCancelExport={cancelExport}
              />
            )}
          </div>

          {/* Offline draft sync indicator */}
          {queuedOfflineDraftCount > 0 && (
            <div
              className="flex-shrink-0 border-t border-border px-4 py-1.5"
              data-testid="notes-sidebar-offline-status"
            >
              <Typography.Text className="text-caption text-text-muted">
                {t('option:notesSearch.sidebarOfflineDrafts', {
                  defaultValue: '{{count}} draft(s) pending sync',
                  count: queuedOfflineDraftCount
                })}
              </Typography.Text>
            </div>
          )}

          {/* Sticky bulk actions bar at bottom */}
          <NotesBulkActionsBar
            listMode={listMode}
            selectedCount={bulkSelectedIds.length}
            isMobileViewport={isMobileViewport}
            run={bulkRun}
            selection={bulkSelection}
            onClearSelection={clearBulkSelection}
            onExport={exportSelectedBulk}
            onAddTags={() => {
              void addTagsToSelectedBulk()
            }}
            onDelete={() => {
              void deleteSelectedBulk()
            }}
            onRestore={restoreSelectedBulk ? () => { void restoreSelectedBulk() } : undefined}
          />
        </div>
      </aside>
  )
}

export default React.memo(NotesSidebar)
