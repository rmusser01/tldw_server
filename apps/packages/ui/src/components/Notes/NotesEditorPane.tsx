import { KnowledgeNoteHistory } from "./KnowledgeNoteHistory"
import React from 'react'
import { DocumentDiagnostics } from "./DocumentDiagnostics";
import {
  StructuredNoteSource,
  type StructuredNoteSourceHandle,
} from "./StructuredNoteSource";
import { useDocumentDiagnostics } from "./hooks/useDocumentDiagnostics";
import {
  createDocumentRequest,
  type DocumentRequest,
} from "@/services/document-editing/types";
import type { InputRef } from 'antd'
import { Input, Typography, Select, Button, Dropdown, Tooltip, Spin } from 'antd'
import {
  Sparkles as SparklesIcon,
  Bold as BoldIcon,
  Italic as ItalicIcon,
  Heading1 as HeadingIcon,
  List as ListIcon,
  ListOrdered as ListOrderedIcon,
  ListChecks as ListChecksIcon,
  Link2 as LinkIcon,
  Code2 as CodeIcon,
  Paperclip as PaperclipIcon
} from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { UNAVAILABLE_STATE_LABEL, getDesignSystemState } from '@/design-system'
import { EmptyState } from '@/components/ui/feedback/EmptyState'
import NotesEditorHeader from '@/components/Notes/NotesEditorHeader'
import NotesStudioView from '@/components/Notes/NotesStudioView'
import CollapsibleSection from '@/components/Notes/CollapsibleSection'
import TaskChecklistToggle from '@/components/Notes/TaskChecklistToggle'
import NotesSectionHelpButton from '@/components/Notes/NotesSectionHelpButton'
import { MetaText } from '@/components/Common/MetaText'
import type { TaskChecklistTogglePayload } from '@/components/Notes/TaskChecklistPreview'
import TaskActivityNotice from '@/components/Notes/TaskActivityNotice'
import type { ActiveWikilinkQuery, WikilinkCandidate } from '@/components/Notes/wikilinks'
import {
  MISSING_WIKILINK_PREVIEW_CLASSES,
  getActiveWikilinkQuery,
} from '@/components/Notes/wikilinks'
import { WikilinkSuggestionList } from '@/components/Notes/WikilinkSuggestionList'
import NotesConflictDiffModal from '@/components/Notes/NotesConflictDiffModal'
import NotesInspectorRail, { type NotesInspectorTab } from '@/components/Notes/NotesInspectorRail'
import { useComposerCombobox } from '@/hooks/useComposerCombobox'
import type {
  NoteTask,
  NoteTaskActivityEvent,
  NoteTaskReconciliationSummary,
} from '@/services/notes-tasks'
import type {
  SaveIndicatorState,
  NotesEditorMode,
  NotesInputMode,
  NotesAssistAction,
  NotesTocEntry,
  MonitoringNoticeState,
  OfflineDraftEntry,
  MarkdownToolbarAction,
} from './notes-manager-types'
import type { SingleNoteCopyMode, SingleNoteExportFormat } from './export-utils'
import type { NoteStudioState, NotesStudioDiagramType, NotesStudioPaperSize } from './notes-studio-types'
import type { NotesTitleSuggestStrategy } from '@/services/settings/ui-settings'
import type { NotesSaveIssue } from './hooks/useNotesEditorState'
import { notesEditorSupportHint } from './notes-editor-hints'
import { useConnectionsDisclosure, type ConnectionsMemory } from './notes-connections'
import {
  NOTES_EDITOR_REGION_ID,
  NOTES_LIST_REGION_ID,
  NOTES_SHORTCUTS_SUMMARY_ID,
  NOTES_WYSIWYG_INPUT_ENABLED,
  NOTE_TEMPLATES,
  normalizeNotesTitleStrategy,
  replaceEditableHtml,
  notesEditorMaxHeight,
  toSafeTestId,
} from './notes-manager-utils'
import { NOTES_TITLE_SUGGEST_STRATEGY_SETTING } from '@/services/settings/ui-settings'
import { setSetting } from '@/services/settings/registry'
import { RecoveryCallout } from '@/components/ui/state'

// Headings and lists need the typography styles to be visible: Tailwind's
// preflight resets <h2> to body text and removes list bullets. Matches the
// Markdown preview (MarkdownPreview size="sm").
const WYSIWYG_EDITOR_TYPOGRAPHY_CLASS =
  'prose prose-sm dark:prose-invert max-w-none break-words prose-p:leading-relaxed'

const LazyMarkdownPreview = React.lazy(() =>
  import('@/components/Common/MarkdownPreview').then((module) => ({
    default: module.MarkdownPreview,
  }))
)

const NOTES_SAVE_STATUS_MESSAGE_ID = 'notes-save-status-message'
const NOTES_EDITOR_CONTENT_HELP_ID = 'notes-editor-content-help'

const joinAriaIds = (...ids: Array<string | null | undefined>) =>
  ids.filter((id): id is string => Boolean(id)).join(' ') || undefined

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface NoteRelationsShape {
  sources: Array<{ id: string; label: string }>
  manualLinks: Array<{
    edgeId: string
    noteId: string
    title: string
    directed: boolean
    outgoing: boolean
    relationLabel?: string
    available?: boolean
    unavailableReason?: string | null
  }>
  related: Array<{
    id: string
    title: string
    relationLabel?: string
    available?: boolean
    unavailableReason?: string | null
  }>
  backlinks: Array<{
    id: string
    title: string
    relationLabel?: string
    available?: boolean
    unavailableReason?: string | null
  }>
}

export interface NotesEditorPaneProps {
  documentRequest?: DocumentRequest | null;
  contentLanguage?: string | null;
  markdownAllowed?: boolean;
  languagePersistence?: "portable" | "temporary" | "unavailable";
  onContentLanguageChange?: (language: string | null) => void;
  /** The Move to Trash Undo offer, shown here while the notes list is hidden (XP-17). */
  undoBanner?: React.ReactNode
  // Layout
  isMobileViewport: boolean
  setMobileSidebarOpen: (open: boolean) => void
  /** Whether the mobile notes list is open, for the Browse notes toggle. */
  mobileSidebarOpen?: boolean

  // Selection / identity
  selectedId: string | number | null
  /** No note open and nothing typed: the hint says how to start (NO-04). */
  showEmptyState: boolean
  title: string
  content: string
  editorDisabled: boolean
  saveUnavailableReason?: string | null
  isDirty: boolean
  isOnline: boolean
  /** The notes list cannot reach the server; edits fall back to this device (NL-16). */
  notesServerUnavailable?: boolean
  onRetryServerUnavailable?: () => void
  onReloadNote?: () => void
  onReconcileTasks?: () => void
  tasksReconciling?: boolean
  loadingDetail: boolean
  saving: boolean

  // Backlinks
  backlinkConversationId: string | null
  backlinkConversationLabel: string | null
  backlinkMessageId: string | null

  // Relations
  noteRelations: NoteRelationsShape
  noteNeighborsLoading: boolean
  noteNeighborsError: boolean
  noteNeighborsUnavailable?: boolean
  noteNeighborsState?: 'not_loaded' | 'loading' | 'success' | 'error'
  noteNeighborsRequestKey?: string
  onRequestNeighbors?: () => void
  /** Page-owned open/closed choice for Connections (NE-10). */
  connectionsMemory?: ConnectionsMemory
  onRetryNeighbors?: () => void
  /** Ask again after a 403, for example once an administrator grants access. */
  onRecheckNeighborsAccess?: () => void

  // Pinning
  selectedNotePinned: boolean

  // Editor state
  editorMode: NotesEditorMode
  editorInputMode: NotesInputMode
  openingLinkedChat: boolean
  editorKeywords: string[]
  keywordOptions: string[]
  saveIndicator: SaveIndicatorState
  /** The one save-problem surface: conflict, error, retrying or a newer server copy. */
  saveIssue: NotesSaveIssue | null
  /** Version, last save and server for the status pill's tooltip. */
  saveStatusDetail: string
  selectedLastSavedAt: string | null
  offlineStatusText: string | null
  currentOfflineDraft: OfflineDraftEntry | null
  monitoringNotice: MonitoringNoticeState | null
  monitoringNoticeClasses: string
  noteTasks: NoteTask[]
  taskReconciliation: NoteTaskReconciliationSummary | null
  taskActivityEvents: NoteTaskActivityEvent[]
  taskConflictNotice: string | null

  // Title suggestion
  titleSuggestionLoading: boolean
  canSwitchTitleStrategy: boolean
  effectiveTitleSuggestStrategy: NotesTitleSuggestStrategy
  titleStrategyOptions: Array<{ label: string; value: string }>
  studioBadgeLabel?: string | null
  showStudioMarkdownOnlyNotice?: boolean
  selectedStudioState?: NoteStudioState | null
  studioPaperSize?: NotesStudioPaperSize
  onStudioPaperSizeChange?: (paperSize: NotesStudioPaperSize) => void
  onRegenerateStudioView?: () => void
  studioRegenerating?: boolean
  onGenerateStudioDiagram?: (diagramType: NotesStudioDiagramType, sourceSectionIds: string[]) => void
  studioDiagramGenerating?: boolean

  // Title strategy state setter
  setTitleSuggestStrategy: (strategy: NotesTitleSuggestStrategy) => void

  // Manual links
  manualLinkTargetId: string | null
  setManualLinkTargetId: (id: string | null) => void
  manualLinkSaving: boolean
  manualLinkOptions: Array<{ value: string; label: string }>
  manualLinkDeletingEdgeId: string | null

  // Assist
  assistLoadingAction: NotesAssistAction | null
  canUndoAssist: boolean
  undoAssist: () => void

  // TOC
  shouldShowToc: boolean
  tocEntries: NotesTocEntry[]

  // Preview
  previewContent: string
  usesLargePreviewGuardrails: boolean
  largePreviewReady: boolean

  // WYSIWYG (uncontrolled editor, NE-01): the document is written into the DOM
  // only when the revision changes or the editor node mounts.
  wysiwygHtml: string
  wysiwygRevision: number

  // Wikilinks
  activeWikilinkQuery: ActiveWikilinkQuery | null
  wikilinkSuggestions: WikilinkCandidate[]
  wikilinkCandidates?: WikilinkCandidate[]
  wikilinkSuggestionDisplayCounts: Map<string, number>
  wikilinkSelectionIndex: number
  onCreateNoteFromWikilink?: (title: string) => void

  // Inspector & attachments
  attachmentsSlot?: React.ReactNode
  onOpenTasksWorkspace?: () => void
  onSearchManualLinks?: (query: string) => void
  canSearchMoreNotes?: boolean
  onGenerateQuiz?: () => void
  onChatAboutNote?: () => void

  // Metrics
  metricSummaryText: string
  sourceHistory?: unknown
  onRestoreSourceHistory?: () => void
  provenanceSummaryText: string
  queuedOfflineDraftCount: number

  // Refs
  titleInputRef: React.Ref<InputRef>
  contentTextareaRef: React.MutableRefObject<HTMLTextAreaElement | null>
  richEditorRef: React.RefObject<HTMLDivElement>
  attachmentInputRef: React.Ref<HTMLInputElement>

  // Setters used in inline handlers
  setTitle: (title: string) => void
  setIsDirty: (dirty: boolean) => void
  setSaveIndicator: (state: SaveIndicatorState) => void
  setMonitoringNotice: (notice: MonitoringNoticeState | null) => void
  toggleTaskCheckboxLocal: (payload: TaskChecklistTogglePayload) => void
  toggleTaskCheckboxStatus: (payload: TaskChecklistTogglePayload) => void
  dismissTaskActivity: (eventId: string) => Promise<void>
  dismissAllTaskActivity?: (eventIds: string[]) => Promise<void>
  inspectTaskActivity: () => void
  setEditorMode: (mode: NotesEditorMode) => void
  setEditorKeywords: (keywords: string[]) => void
  setEditorCursorIndex: (index: number | null) => void
  setShortcutHelpOpen: (open: boolean) => void

  // Callbacks
  markManualEdit: () => void
  suggestTitle: () => Promise<void>
  openLinkedConversation: () => Promise<void>
  openLinkedSource: (sourceId: string, sourceLabel: string) => void
  handleNewNote: (templateId?: string) => Promise<void>
  duplicateSelectedNote: () => Promise<void>
  toggleNotePinned: (id: string | number) => Promise<void>
  copySelected: (mode: SingleNoteCopyMode) => Promise<void>
  handleGenerateFlashcardsFromNote: () => void
  handleCreateStudyPackFromNote?: () => void
  handleOpenNotesStudio: () => void
  exportSelected: (format: SingleNoteExportFormat) => void
  saveNote: () => Promise<boolean>
  retrySave: () => Promise<boolean>
  keepMyVersion: () => Promise<boolean>
  takeTheirVersion: () => Promise<boolean>
  copyMyText: () => Promise<boolean>
  loadLatestVersion: () => Promise<boolean>
  saveAndStartNew: () => Promise<void>
  deleteNote: () => Promise<void>
  handleSelectNote: (id: string | number) => Promise<void>
  openGraphWorkspace: () => void
  createManualLink: () => Promise<void>
  removeManualLink: (edgeId: string) => Promise<void>
  debouncedLoadKeywordSuggestions: (text: string) => void
  renderKeywordLabelWithFrequency: (
    keyword: string,
    options: { includeCount: boolean; testIdPrefix: string }
  ) => React.ReactNode
  handleEditorInputModeChange: (mode: NotesInputMode) => void
  applyMarkdownToolbarAction: (action: MarkdownToolbarAction) => void
  captureToolbarSelection: () => void
  openAttachmentPicker: () => void
  handleAttachmentInputChange: (event: React.ChangeEvent<HTMLInputElement>) => void
  runAssistAction: (action: NotesAssistAction) => Promise<void>
  switchStudioNoticeToMarkdown: () => void
  dismissStudioMarkdownOnlyNotice: () => void
  handleTocJump: (entry: NotesTocEntry) => void
  handlePreviewLinkClick: (event: React.MouseEvent<HTMLDivElement>) => void
  handleWysiwygInput: (event: React.FormEvent<HTMLDivElement>) => void
  handleWysiwygKeyDown: (event: React.KeyboardEvent<HTMLDivElement>) => void
  handleWysiwygPaste: (event: React.ClipboardEvent<HTMLDivElement>) => void
  handleEditorChange: (event: React.ChangeEvent<HTMLTextAreaElement>) => void
  handleEditorKeyDown: (event: React.KeyboardEvent<HTMLTextAreaElement>) => void
  handleEditorSelectionUpdate: (
    event: React.SyntheticEvent<HTMLTextAreaElement>
  ) => void
  applyWikilinkSuggestion: (candidate: WikilinkCandidate) => void
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export const NotesEditorEmptyState: React.FC<{
  disabled: boolean
  onCreateNote: () => void
}> = ({ disabled, onCreateNote }) => {
  const { t } = useTranslation(['option', 'common'])
  return (
    <EmptyState
      variant="inline"
      size="lg"
      className="max-w-md px-8 py-12"
      data-testid="notes-editor-empty-state"
      title={t('option:notesSearch.editorEmptyTitle', {
        defaultValue: 'Select or create a note'
      })}
      description={t('option:notesSearch.editorEmptyDescription', {
        defaultValue: 'Choose a note from the list to start editing, or create a new one.'
      })}
    >
      <div className="space-y-6 pt-1">
        <Button
          type="primary"
          onClick={onCreateNote}
          disabled={disabled}
          data-testid="notes-editor-empty-create"
        >
          {t('option:notesSearch.editorEmptyCreateAction', {
            defaultValue: 'Create note'
          })}
        </Button>
        <p className="text-xs text-text-muted">
          {t('option:notesSearch.editorEmptyHint', {
            defaultValue: 'Tip: Type [[ in a note to link to another note.'
          })}
        </p>
      </div>
    </EmptyState>
  )
}

const NotesEditorPane: React.FC<NotesEditorPaneProps> = ({
  documentRequest = null,
  contentLanguage,
  markdownAllowed = true,
  languagePersistence = "portable",
  onContentLanguageChange,
  undoBanner,
  isMobileViewport,
  setMobileSidebarOpen,
  mobileSidebarOpen = false,
  selectedId,
  showEmptyState,
  title,
  content,
  editorDisabled,
  saveUnavailableReason = null,
  isDirty,
  notesServerUnavailable = false,
  onRetryServerUnavailable,
  onReloadNote,
  onReconcileTasks,
  tasksReconciling = false,
  isOnline,
  loadingDetail,
  saving,
  backlinkConversationId,
  backlinkConversationLabel,
  backlinkMessageId,
  noteRelations,
  noteNeighborsLoading,
  noteNeighborsError,
  noteNeighborsUnavailable = false,
  noteNeighborsState,
  noteNeighborsRequestKey,
  onRequestNeighbors,
  connectionsMemory,
  onRetryNeighbors,
  onRecheckNeighborsAccess,
  selectedNotePinned,
  editorMode,
  editorInputMode,
  openingLinkedChat,
  editorKeywords,
  keywordOptions,
  saveIndicator,
  saveIssue,
  saveStatusDetail,
  selectedLastSavedAt,
  offlineStatusText,
  currentOfflineDraft,
  monitoringNotice,
  monitoringNoticeClasses,
  noteTasks,
  taskReconciliation,
  taskActivityEvents,
  taskConflictNotice,
  titleSuggestionLoading,
  canSwitchTitleStrategy,
  effectiveTitleSuggestStrategy,
  titleStrategyOptions,
  studioBadgeLabel = null,
  showStudioMarkdownOnlyNotice = false,
  selectedStudioState = null,
  studioPaperSize = 'A4',
  onStudioPaperSizeChange = () => {},
  onRegenerateStudioView = () => {},
  studioRegenerating = false,
  onGenerateStudioDiagram,
  studioDiagramGenerating = false,
  setTitleSuggestStrategy,
  manualLinkTargetId,
  setManualLinkTargetId,
  manualLinkSaving,
  manualLinkOptions,
  manualLinkDeletingEdgeId,
  assistLoadingAction,
  canUndoAssist,
  undoAssist,
  shouldShowToc,
  tocEntries,
  previewContent,
  usesLargePreviewGuardrails,
  largePreviewReady,
  wysiwygHtml,
  wysiwygRevision,
  activeWikilinkQuery,
  wikilinkSuggestions,
  wikilinkCandidates = [],
  wikilinkSuggestionDisplayCounts,
  wikilinkSelectionIndex,
  onCreateNoteFromWikilink,
  attachmentsSlot,
  onOpenTasksWorkspace,
  onSearchManualLinks,
  canSearchMoreNotes = false,
  onGenerateQuiz,
  onChatAboutNote,
  metricSummaryText,
  provenanceSummaryText,
  onRestoreSourceHistory,
  sourceHistory,
  queuedOfflineDraftCount,
  titleInputRef,
  contentTextareaRef,
  richEditorRef,
  attachmentInputRef,
  setTitle,
  setIsDirty,
  setSaveIndicator,
  setMonitoringNotice,
  toggleTaskCheckboxLocal,
  toggleTaskCheckboxStatus,
  dismissTaskActivity,
  dismissAllTaskActivity,
  inspectTaskActivity,
  setEditorMode,
  setEditorKeywords,
  setEditorCursorIndex,
  setShortcutHelpOpen,
  markManualEdit,
  suggestTitle,
  openLinkedConversation,
  openLinkedSource,
  handleNewNote,
  duplicateSelectedNote,
  toggleNotePinned,
  copySelected,
  handleGenerateFlashcardsFromNote,
  handleCreateStudyPackFromNote,
  handleOpenNotesStudio,
  exportSelected,
  saveNote,
  retrySave,
  keepMyVersion,
  takeTheirVersion,
  copyMyText,
  loadLatestVersion,
  saveAndStartNew,
  deleteNote,
  handleSelectNote,
  openGraphWorkspace,
  createManualLink,
  removeManualLink,
  debouncedLoadKeywordSuggestions,
  renderKeywordLabelWithFrequency,
  handleEditorInputModeChange,
  applyMarkdownToolbarAction,
  captureToolbarSelection,
  openAttachmentPicker,
  handleAttachmentInputChange,
  runAssistAction,
  switchStudioNoticeToMarkdown,
  dismissStudioMarkdownOnlyNotice,
  handleTocJump,
  handlePreviewLinkClick,
  handleWysiwygInput,
  handleWysiwygKeyDown,
  handleWysiwygPaste,
  handleEditorChange,
  handleEditorKeyDown,
  handleEditorSelectionUpdate,
  applyWikilinkSuggestion,
}) => {
  const splitPreviewRef = React.useRef<HTMLDivElement>(null)
  const mirroredScrollRef = React.useRef<{
    node: HTMLElement
    top: number
  } | null>(null)
  const [viewportHeight, setViewportHeight] = React.useState(() =>
    typeof window === "undefined" ? 900 : window.innerHeight
  )
  const [pairedHeight, setPairedHeight] = React.useState<number | null>(null)
  const editorMaxHeight = notesEditorMaxHeight(
    viewportHeight,
    editorMode === "split"
  )
  React.useEffect(() => {
    const resize = () => setViewportHeight(window.innerHeight)
    window.addEventListener("resize", resize)
    return () => window.removeEventListener("resize", resize)
  }, [])
  React.useLayoutEffect(() => {
    mirroredScrollRef.current = null
    setPairedHeight(null)
    if (editorMode !== "split") return
    const editor =
      editorInputMode === "wysiwyg"
        ? richEditorRef.current
        : contentTextareaRef.current
    if (!editor) return
    const measure = () =>
      setPairedHeight(editor.getBoundingClientRect().height || null)
    measure()
    if (typeof ResizeObserver === "undefined") return
    const observer = new ResizeObserver(measure)
    observer.observe(editor)
    return () => observer.disconnect()
  }, [selectedId, editorMode, editorInputMode, contentTextareaRef, richEditorRef])
  const syncSplitScroll = (event: React.UIEvent<HTMLElement>) => {
    if (editorMode !== "split") return
    const source = event.currentTarget
    const mirrored = mirroredScrollRef.current
    mirroredScrollRef.current = null
    if (
      mirrored?.node === source &&
      Math.abs(mirrored.top - source.scrollTop) < 1
    )
      return
    const editor =
      editorInputMode === "wysiwyg"
        ? richEditorRef.current
        : contentTextareaRef.current
    const target =
      source === splitPreviewRef.current ? editor : splitPreviewRef.current
    if (!target) return
    const sourceRange = source.scrollHeight - source.clientHeight
    const targetRange = target.scrollHeight - target.clientHeight
    if (sourceRange <= 0 || targetRange <= 0) return
    const next =
      Math.max(0, Math.min(1, source.scrollTop / sourceRange)) * targetRange
    if (Math.abs(target.scrollTop - next) < 1) return
    target.scrollTop = next
    mirroredScrollRef.current = { node: target, top: target.scrollTop }
  }

  const { t } = useTranslation(['option', 'common'])
  const [conflictDiffOpen, setConflictDiffOpen] = React.useState(false)
  const [inspectorOpen, setInspectorOpen] = React.useState(true)
  const [inspectorTab, setInspectorTab] = React.useState<NotesInspectorTab>('all')
  const [richWikilinkQuery, setRichWikilinkQuery] = React.useState<ActiveWikilinkQuery | null>(null)
  const [richWikilinkDismissedKey, setRichWikilinkDismissedKey] = React.useState<string | null>(null)
  const [richWikilinkIndex, setRichWikilinkIndex] = React.useState(0)

  const detectRichWikilink = React.useCallback(() => {
    if (editorDisabled || editorInputMode !== 'wysiwyg') {
      setRichWikilinkQuery(null)
      return
    }
    const sel = window.getSelection?.()
    const anchorNode = sel?.anchorNode
    if (!sel || !anchorNode || anchorNode.nodeType !== Node.TEXT_NODE) {
      setRichWikilinkQuery(null)
      return
    }
    const container = richEditorRef.current
    if (!container || !container.contains(anchorNode)) {
      setRichWikilinkQuery(null)
      return
    }
    const text = anchorNode.textContent || ''
    const query = getActiveWikilinkQuery(text, sel.anchorOffset)
    setRichWikilinkQuery(query)
    if (!query) {
      setRichWikilinkDismissedKey(null)
    }
  }, [editorDisabled, editorInputMode, richEditorRef])

  const richWikilinkKey = richWikilinkQuery
    ? `${richWikilinkQuery.start}:${richWikilinkQuery.query}`
    : null
  const activeRichWikilink =
    richWikilinkQuery && richWikilinkDismissedKey !== richWikilinkKey ? richWikilinkQuery : null

  const richWikilinkSuggestions = React.useMemo(() => {
    if (!activeRichWikilink) return [] as WikilinkCandidate[]
    const q = activeRichWikilink.query.trim().toLowerCase()
    const currentId = selectedId != null ? String(selectedId) : null
    const pool = wikilinkCandidates.length > 0 ? wikilinkCandidates : wikilinkSuggestions
    const seen = new Set<string>()
    return pool
      .filter((candidate) => {
        if (!candidate.title) return false
        if (currentId && candidate.id === currentId) return false
        if (seen.has(candidate.id)) return false
        if (q && !candidate.title.toLowerCase().includes(q)) return false
        seen.add(candidate.id)
        return true
      })
      .slice(0, 8)
  }, [activeRichWikilink, selectedId, wikilinkCandidates, wikilinkSuggestions])

  const richWikilinkDisplayCounts = React.useMemo(() => {
    const counts = new Map<string, number>()
    for (const candidate of richWikilinkSuggestions) {
      const key = candidate.title.toLowerCase()
      counts.set(key, (counts.get(key) || 0) + 1)
    }
    return counts
  }, [richWikilinkSuggestions])

  React.useEffect(() => {
    setRichWikilinkIndex(0)
  }, [richWikilinkKey])

  const applyRichWikilinkSuggestion = React.useCallback(
    (candidate: WikilinkCandidate) => {
      if (!activeRichWikilink) return
      const sel = window.getSelection?.()
      const anchorNode = sel?.anchorNode
      const container = richEditorRef.current
      if (!sel || !anchorNode || anchorNode.nodeType !== Node.TEXT_NODE || !container?.contains(anchorNode)) {
        return
      }
      const text = anchorNode.textContent || ''
      const replacement = `[[${candidate.title}]]`
      const nextText =
        text.slice(0, activeRichWikilink.start) + replacement + text.slice(activeRichWikilink.end)
      anchorNode.textContent = nextText
      const nextOffset = activeRichWikilink.start + replacement.length
      const range = document.createRange()
      range.setStart(anchorNode, nextOffset)
      range.collapse(true)
      sel.removeAllRanges()
      sel.addRange(range)
      setRichWikilinkQuery(null)
      setRichWikilinkDismissedKey(null)
      handleWysiwygInput({ currentTarget: container } as React.FormEvent<HTMLDivElement>)
    },
    [activeRichWikilink, handleWysiwygInput, richEditorRef]
  )

  const handleRichEditorKeyDown = React.useCallback(
    (event: React.KeyboardEvent<HTMLDivElement>) => {
      if (activeRichWikilink && richWikilinkSuggestions.length > 0) {
        if (event.key === 'ArrowDown') {
          event.preventDefault()
          setRichWikilinkIndex((current) => (current + 1) % richWikilinkSuggestions.length)
          return
        }
        if (event.key === 'ArrowUp') {
          event.preventDefault()
          setRichWikilinkIndex((current) =>
            current === 0 ? richWikilinkSuggestions.length - 1 : current - 1
          )
          return
        }
        if (event.key === 'Enter' || event.key === 'Tab') {
          event.preventDefault()
          const picked =
            richWikilinkSuggestions[
              Math.max(0, Math.min(richWikilinkIndex, richWikilinkSuggestions.length - 1))
            ]
          if (picked) applyRichWikilinkSuggestion(picked)
          return
        }
        if (event.key === 'Escape') {
          event.preventDefault()
          if (richWikilinkKey) setRichWikilinkDismissedKey(richWikilinkKey)
          return
        }
      }
      handleWysiwygKeyDown(event)
    },
    [
      activeRichWikilink,
      applyRichWikilinkSuggestion,
      handleWysiwygKeyDown,
      richWikilinkIndex,
      richWikilinkKey,
      richWikilinkSuggestions,
    ]
  )

  const richWikilinkSuggestionsOpen =
    Boolean(activeRichWikilink) &&
    (richWikilinkSuggestions.length > 0 ||
      Boolean(onCreateNoteFromWikilink && activeRichWikilink?.query.trim()))

  // The note textarea points into its [[wikilink]] suggestions; it stays a textbox (AX-12).
  const wikilinkSuggestionsOpen =
    Boolean(activeWikilinkQuery) && wikilinkSuggestions.length > 0
  const wikilinkCombobox = useComposerCombobox({
    open: wikilinkSuggestionsOpen,
    count: wikilinkSuggestions.length,
    activeIndex: wikilinkSelectionIndex
  })
  const richWikilinkCombobox = useComposerCombobox({
    open: richWikilinkSuggestionsOpen,
    count: richWikilinkSuggestions.length,
    activeIndex: richWikilinkIndex
  })
  const unavailableStateLabel =
    getDesignSystemState('unavailable')?.label ?? UNAVAILABLE_STATE_LABEL
  const unavailableLabel = t('option:notesSearch.linkedNoteUnavailable', {
    defaultValue: unavailableStateLabel
  })
  const saveIssueRef = React.useRef<HTMLDivElement | null>(null)
  const saveStatusDescriptionId = saveIssue ? NOTES_SAVE_STATUS_MESSAGE_ID : null
  const contentDescribedBy = joinAriaIds(NOTES_EDITOR_CONTENT_HELP_ID, saveStatusDescriptionId)
  const nativeSource = React.useRef<StructuredNoteSourceHandle>(null);
  const sourceReadOnly = React.useRef<HTMLPreElement>(null);
  const [nativeReady, setNativeReady] = React.useState(false);
  const [composing, setComposing] = React.useState(false);
  const [visible, setVisible] = React.useState(
    () => document.visibilityState !== "hidden",
  );
  React.useEffect(() => {
    const changed = () => setVisible(document.visibilityState !== "hidden");
    document.addEventListener("visibilitychange", changed);
    return () => document.removeEventListener("visibilitychange", changed);
  }, []);
  const structured = ["yaml", "json", "jsonl"].includes(contentLanguage ?? "");
  const sourceSession = documentRequest
    ? JSON.stringify([
        documentRequest.key.authority_id,
        documentRequest.key.document_id,
        documentRequest.key.session_generation,
      ])
    : "";
  const active =
    visible &&
    !editorDisabled &&
    !loadingDetail &&
    !showEmptyState &&
    saveIssue?.kind !== "conflict" &&
    currentOfflineDraft?.syncState !== "conflict" &&
    editorMode !== "preview" &&
    (!structured || nativeReady);
  const admission = React.useRef({ token: "", generation: 0 });
  const admissionToken = JSON.stringify([sourceSession, active]);
  if (admission.current.token !== admissionToken) {
    admission.current = {
      token: admissionToken,
      generation: admission.current.generation + 1,
    };
  }
  const admissionGeneration = admission.current.generation;
  const request = React.useMemo(
    () =>
      documentRequest && active
        ? createDocumentRequest({
            ...documentRequest,
            key: {
              ...documentRequest.key,
              session_generation: admissionGeneration,
            },
          })
        : null,
    [documentRequest, active, admissionGeneration],
  );
  const currentRequest = React.useRef(request);
  currentRequest.current = request;
  const diagnostics = useDocumentDiagnostics(request, composing);
  const formatRefused = Boolean(
    diagnostics.result &&
    (!diagnostics.result.complete || !diagnostics.result.format_allowed),
  );
  const formatDocument = async () => {
    const captured = currentRequest.current;
    if (!captured || !nativeSource.current?.captureRequest(captured)) return;
    await diagnostics.format((result) => {
      const latest = currentRequest.current;
      return Boolean(
        latest &&
        nativeSource.current?.applyFormat(result, latest, active && !composing),
      );
    });
  };
  const sourceOnly = content.includes("\r") && !structured;
  const sourceFence = (
    <>
      <p role="status" className="text-xs text-text-muted">
        {t("option:notesDocument.sourceOnly", {
          defaultValue:
            "Source retained exactly. Body editing is unavailable for this representation; title and Save remain available.",
        })}
      </p>
      <pre
        ref={sourceReadOnly}
        role="textbox"
        tabIndex={0}
        aria-label={t("option:notesSearch.editorAriaLabel", {
          defaultValue: "Note content",
        })}
        aria-readonly="true"
        className="overflow-auto whitespace-pre-wrap break-words rounded border border-border bg-surface2 p-4 text-sm font-mono"
      >
        {content}
      </pre>
    </>
  );
  const nativeEditor = (
    <StructuredNoteSource
      ref={nativeSource}
      value={content}
      session={sourceSession}
      editable={
        !editorDisabled &&
        !loadingDetail &&
        saveIssue?.kind !== "conflict" &&
        currentOfflineDraft?.syncState !== "conflict"
      }
      onReady={setNativeReady}
      onCompositionChange={setComposing}
      onChange={(value, cursor) =>
        handleEditorChange({
          target: { value, selectionStart: cursor },
        } as React.ChangeEvent<HTMLTextAreaElement>)
      }
    />
  );

  // NE-01: React never owns the WYSIWYG editor's children (no
  // dangerouslySetInnerHTML), so re-renders caused by typing leave the DOM and
  // the caret alone. The document is written only into a newly mounted editor
  // node or when the hook publishes an external revision. No dependency array:
  // the editor can mount or remount on any render (mode, layout, loading).
  const appliedWysiwygRef = React.useRef<{ node: HTMLDivElement; revision: number } | null>(null)
  React.useLayoutEffect(() => {
    const node = richEditorRef.current
    if (!node) return
    for (const checkbox of node.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')) checkbox.disabled = editorDisabled
    const applied = appliedWysiwygRef.current
    if (applied && applied.node === node && applied.revision === wysiwygRevision) return
    replaceEditableHtml(node, wysiwygHtml)
    for (const checkbox of node.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')) checkbox.disabled = editorDisabled
    appliedWysiwygRef.current = { node, revision: wysiwygRevision }
  })
  const saveIssueKind = saveIssue?.kind ?? null

  // A new conflict or error after an explicit Save moves focus to its choices;
  // focus in the editor is never taken (NS-N2).
  React.useEffect(() => {
    if (saveIssueKind !== 'conflict' && saveIssueKind !== 'error') return
    const target = saveIssueRef.current
    if (!target) return
    const activeElement = document.activeElement
    const shouldMoveFocus =
      activeElement == null ||
      activeElement === document.body ||
      (activeElement instanceof HTMLElement &&
        Boolean(activeElement.closest('[data-testid="notes-header-actions"]')))
    if (!shouldMoveFocus) return
    window.requestAnimationFrame(() => {
      if (target.isConnected) target.focus()
    })
  }, [saveIssueKind])

  const renderHelpButton = React.useCallback(
    (label: string) => (
      <NotesSectionHelpButton label={label} />
    ),
    []
  )

  const renderMarkdownPreviewSurface = (
    testId: string,
  ) => (
    <div
      className={`w-full flex-1 text-sm p-4 rounded-lg border border-border bg-surface2 ${editorMode === 'split' ? 'overflow-visible' : 'overflow-auto'} ${MISSING_WIKILINK_PREVIEW_CLASSES}`}
      onClick={handlePreviewLinkClick}
      data-testid={testId}
    >
      {markdownAllowed ? (
        <React.Suspense fallback={null}>
          <LazyMarkdownPreview content={previewContent} size="sm" />
        </React.Suspense>
      ) : (
        <pre className="whitespace-pre-wrap break-words font-mono">
          {content}
        </pre>
      )}
    </div>
  )

  // NE-10: Related leaves out manual links (they have their own list), and
  // Connections stays open across notes.
  const relatedNotes = noteRelations.related
  const connectionsDisclosure = useConnectionsDisclosure(noteNeighborsRequestKey, onRequestNeighbors, connectionsMemory)

  const renderRelationMeta = (
    relationLabel?: string,
    unavailableReason?: string | null
  ) => (
    <span className="mt-0.5 flex flex-wrap items-center gap-1 text-[10px] leading-none">
      {relationLabel ? (
        <span className="rounded bg-elevated px-1.5 py-0.5 text-text-muted">
          {relationLabel}
        </span>
      ) : null}
      {unavailableReason ? (
        <span className="rounded border border-warn/40 bg-warn/10 px-1.5 py-0.5 text-warn">
          {unavailableReason}
        </span>
      ) : null}
    </span>
  )

  const renderTaskAwarePreviewSurface = (testId: string) => (
    <div
      ref={editorMode === 'split' ? splitPreviewRef : undefined}
      data-testid={editorMode === 'split' ? 'notes-split-preview-viewport' : undefined}
      onScroll={syncSplitScroll}
      style={editorMode === 'split' ? { height: pairedHeight || editorMaxHeight, maxHeight: editorMaxHeight } : undefined}
      className={`flex min-h-0 flex-col gap-3 ${editorMode === 'split' ? 'overflow-auto flex-none' : 'flex-1'}`}
    >
      {markdownAllowed && <TaskChecklistToggle
        content={content}
        tasks={noteTasks}
        isDirty={isDirty}
        disabled={editorDisabled}
        onToggleLocal={toggleTaskCheckboxLocal}
        onToggleTaskStatus={toggleTaskCheckboxStatus}
      />}
      {renderMarkdownPreviewSurface(testId)}
    </div>
  )

  const isBlankUnsavedDraft =
    selectedId == null &&
    !isDirty &&
    title.trim().length === 0 &&
    content.trim().length === 0 &&
    editorKeywords.length === 0
  const hideBlankDraftChrome = showEmptyState || isBlankUnsavedDraft
  const notesUnavailableTitle = t('option:notesSearch.serverUnavailableTitle', {
    defaultValue: 'Notes server unavailable'
  })
  const notesUnavailableMessage = t('option:notesSearch.serverUnavailableDescription', {
    defaultValue:
      'You can keep writing. Your edits are kept on this device and saved when the server is back.'
  })

  return (
    <section
      id={NOTES_EDITOR_REGION_ID}
      tabIndex={-1}
      role="region"
      aria-label={t('option:notesSearch.editorRegionLabel', {
        defaultValue: 'Note editor'
      })}
      aria-describedby={NOTES_SHORTCUTS_SUMMARY_ID}
      aria-busy={loadingDetail}
      data-testid="notes-editor-region"
      className={`flex-1 flex flex-col overflow-hidden rounded-lg border border-border bg-surface ${
        isMobileViewport ? 'ml-0' : 'ml-4'
      }`}
      aria-disabled={editorDisabled}
    >
      {undoBanner}
      {isMobileViewport && (
        <div className="border-b border-border px-4 py-2">
          <Button
            size="large"
            onClick={() => setMobileSidebarOpen(true)}
            aria-expanded={mobileSidebarOpen}
            aria-controls={NOTES_LIST_REGION_ID}
            data-testid="notes-mobile-open-list-button"
            className="min-h-[44px]"
          >
            {t('option:notesSearch.openMobileSidebar', {
              defaultValue: 'Browse notes'
            })}
          </Button>
        </div>
      )}
      <NotesEditorHeader
        title={title}
        selectedId={selectedId}
        backlinkConversationId={backlinkConversationId}
        backlinkConversationLabel={backlinkConversationLabel}
        backlinkMessageId={backlinkMessageId}
        sourceLinks={noteRelations.sources}
        editorDisabled={editorDisabled}
        saveUnavailableReason={saveUnavailableReason}
        openingLinkedChat={openingLinkedChat}
        editorMode={editorMode}
        hasContent={content.trim().length > 0}
        canSave={
          !editorDisabled &&
          !saveUnavailableReason &&
          !saving &&
          (title.trim().length > 0 || content.trim().length > 0)
        }
        canGenerateFlashcards={!editorDisabled && content.trim().length > 0}
        canOpenNotesStudio={
          markdownAllowed &&
          !editorDisabled &&
          selectedId != null &&
          content.trim().length > 0
        }
        canExport={Boolean(title || content)}
        canDuplicate={!editorDisabled && (title.trim().length > 0 || content.trim().length > 0)}
        canPin={!editorDisabled && selectedId != null}
        isPinned={selectedNotePinned}
        templateOptions={NOTE_TEMPLATES.map((template) => ({
          id: template.id,
          label: template.label
        }))}
        isSaving={saving}
        canDelete={!editorDisabled && isOnline && selectedId != null}
        isDirty={isDirty}
        saveIndicator={saveIndicator}
        hideSecondaryActions={hideBlankDraftChrome}
        lastSavedAt={selectedLastSavedAt}
        saveStatusDetail={saveStatusDetail}
        onOpenLinkedConversation={() => {
          void openLinkedConversation()
        }}
        onOpenSourceLink={(sourceId, sourceLabel) => {
          openLinkedSource(sourceId, sourceLabel)
        }}
        onApplyTemplate={(templateId) => {
          void handleNewNote(templateId)
        }}
        onDuplicate={() => {
          void duplicateSelectedNote()
        }}
        onTogglePin={() => {
          if (selectedId == null) return
          void toggleNotePinned(selectedId)
        }}
        onChangeEditorMode={(nextMode) => {
          setEditorMode(nextMode)
        }}
        onCopy={(mode) => {
          void copySelected(mode)
        }}
        canCreateStudyPack={!editorDisabled && selectedId != null && !isDirty && Boolean(title.trim())}
        onGenerateFlashcards={handleGenerateFlashcardsFromNote}
        onGenerateQuiz={onGenerateQuiz}
        onChatAboutNote={onChatAboutNote}
        onCreateStudyPack={handleCreateStudyPackFromNote}
        onOpenNotesStudio={handleOpenNotesStudio}
        onExport={(format) => {
          exportSelected(format)
        }}
        onSave={() => {
          void saveNote()
        }}
        onSaveAndNew={() => {
          void saveAndStartNew()
        }}
        onDelete={() => {
          void deleteNote()
        }}
        studioBadgeLabel={studioBadgeLabel}
        showInspectorToggle={!showEmptyState && (selectedId != null || shouldShowToc)}
        inspectorOpen={inspectorOpen}
        onToggleInspector={() => setInspectorOpen((prev) => !prev)}
      />
      <div className="flex-1 flex flex-col xl:flex-row gap-4 px-4 py-3 overflow-auto" data-testid="notes-editor-body">
        <div className="flex min-w-0 flex-1 flex-col">
        {/* Keep the live region mounted so updates are announced after an outage starts. */}
        <span
          className="sr-only"
          role="status"
          aria-live="polite"
          aria-atomic="true"
          data-testid="notes-server-unavailable-announcement"
        >
          {notesServerUnavailable ? `${notesUnavailableTitle}. ${notesUnavailableMessage}` : ''}
        </span>
        {notesServerUnavailable && (
          <RecoveryCallout
            state="degraded"
            className="mb-3 border-border p-3"
            data-testid="notes-server-unavailable-banner"
            title={notesUnavailableTitle}
            message={notesUnavailableMessage}
            primaryAction={
              onRetryServerUnavailable
                ? {
                    label: t('option:notesSearch.retryConnection', {
                      defaultValue: 'Retry connection'
                    }),
                    onClick: onRetryServerUnavailable
                  }
                : undefined
            }
          />
        )}
        {saveUnavailableReason ? (
          <div
            className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded border border-warn/50 bg-warn/10 px-3 py-2 text-xs text-warn"
            role="status"
            data-testid="notes-save-unavailable-callout"
          >
            <span>{saveUnavailableReason}</span>
          </div>
        ) : null}
        {showStudioMarkdownOnlyNotice ? (
          <div className="mb-3 flex items-center justify-between gap-3 rounded border border-warn/40 bg-warn/10 px-3 py-2 text-sm text-warn">
            <span>
              {t('option:notesSearch.notesStudioMarkdownOnlyNotice', {
                defaultValue: 'Notes Studio works from Markdown selections only.'
              })}
            </span>
            <div className="flex items-center gap-2">
              <Button size="small" onClick={switchStudioNoticeToMarkdown}>
                {t('option:notesSearch.notesStudioSwitchToMarkdown', {
                  defaultValue: 'Switch to Markdown'
                })}
              </Button>
              <Button size="small" type="text" onClick={dismissStudioMarkdownOnlyNotice}>
                {t('common:close', { defaultValue: 'Close' })}
              </Button>
            </div>
          </div>
        ) : null}
        {loadingDetail && (
          <div
            className="mb-3 inline-flex w-fit items-center gap-2 rounded border border-border bg-surface2 px-3 py-1.5 text-[12px] text-text-muted"
            role="status"
            aria-live="polite"
            data-testid="notes-editor-loading-detail"
          >
            <Spin size="small" />
            <span>
              {t('option:notesSearch.loadingDetail', {
                defaultValue: 'Loading note details...'
              })}
            </span>
          </div>
        )}
        {markdownAllowed && selectedStudioState && editorMode === 'preview' ? (
          <NotesStudioView
            note={selectedStudioState.note}
            studioDocument={selectedStudioState.studio_document}
            isStale={selectedStudioState.is_stale}
            staleReason={selectedStudioState.stale_reason}
            paperSize={studioPaperSize}
            onPaperSizeChange={onStudioPaperSizeChange}
            onRegenerate={onRegenerateStudioView}
            regenerating={studioRegenerating}
            onPrint={() => exportSelected('print')}
            onGenerateDiagram={onGenerateStudioDiagram}
            diagramGenerating={studioDiagramGenerating}
            onContinueEditingPlainNote={() => {
              handleEditorInputModeChange('markdown')
              setEditorMode('edit')
            }}
          />
        ) : (
          <>
        <div
          className="flex flex-wrap items-center gap-2"
          data-testid="notes-title-row"
        >
          <Input
            placeholder={t('option:notesSearch.titlePlaceholder', {
              defaultValue: 'Title'
            })}
            aria-label={t('option:notesSearch.titleInputAriaLabel', {
              defaultValue: 'Note title'
            })}
            aria-describedby={saveStatusDescriptionId || undefined}
            value={title}
            onChange={(e) => {
              setTitle(e.target.value)
              setIsDirty(true)
              setSaveIndicator('dirty')
              setMonitoringNotice(null)
              markManualEdit()
            }}
            disabled={editorDisabled}
            ref={titleInputRef}
            className="!min-w-full flex-1 bg-transparent hover:bg-surface2 focus:bg-surface2 transition-colors sm:!min-w-[18rem]"
            style={{
              flex: '1 1 0%'
            }}
          />
          {!hideBlankDraftChrome ? (
            <>
              <Tooltip
                title={t('option:notesSearch.generateTitleTooltip', {
                  defaultValue: 'Generate title from content'
                })}
              >
                <Button
                  size="small"
                  onClick={() => {
                    void suggestTitle()
                  }}
                  disabled={editorDisabled || !isOnline || content.trim().length === 0}
                  loading={titleSuggestionLoading}
                  icon={(<SparklesIcon className="w-4 h-4" />)}
                  aria-label={t('option:notesSearch.generateTitleTooltip', {
                    defaultValue: 'Generate title from content'
                  })}
                  data-testid="notes-generate-title-button"
                >
                  {t('option:notesSearch.generateTitleAction', {
                    defaultValue: 'Generate title'
                  })}
                </Button>
              </Tooltip>
              {canSwitchTitleStrategy ? (
                <Select
                  size="small"
                  className="min-w-[170px]"
                  value={effectiveTitleSuggestStrategy}
                  options={titleStrategyOptions}
                  onChange={(value) => {
                    const normalized = normalizeNotesTitleStrategy(value)
                    if (!normalized) return
                    setTitleSuggestStrategy(normalized)
                    void setSetting(NOTES_TITLE_SUGGEST_STRATEGY_SETTING, normalized)
                  }}
                  disabled={editorDisabled || !isOnline || titleSuggestionLoading}
                  aria-label={t('option:notesSearch.titleStrategyLabel', {
                    defaultValue: 'Title generation strategy'
                  })}
                  data-testid="notes-title-strategy-select"
                />
              ) : null}
            </>
          ) : null}
          <Tooltip
            title={t('option:notesSearch.shortcutHelpTooltip', {
              defaultValue: 'Keyboard shortcuts'
            })}
          >
            <Button
              size="small"
              type="text"
              onClick={() => setShortcutHelpOpen(true)}
              aria-label={t('option:notesSearch.shortcutHelpTooltip', {
                defaultValue: 'Keyboard shortcuts'
              })}
              data-testid="notes-shortcuts-help-button"
            >
              {t('option:notesSearch.shortcutHelpLabel', {
                defaultValue: 'Keyboard shortcuts'
              })}
            </Button>
          </Tooltip>
        </div>
        <div className="mt-3">
          <Select
            mode="tags"
            allowClear
            placeholder={t('option:notesSearch.keywordsEditorPlaceholder', {
              defaultValue: 'Tags'
            })}
            aria-label={t('option:notesSearch.keywordsEditorAriaLabel', {
              defaultValue: 'Note tags'
            })}
            aria-describedby={saveStatusDescriptionId || undefined}
            data-testid="notes-keywords-editor"
            className="w-full"
            value={editorKeywords}
            onSearch={(txt) => {
              if (isOnline) void debouncedLoadKeywordSuggestions(txt)
            }}
            onChange={(vals) => {
              setEditorKeywords(vals as string[])
              setIsDirty(true)
              setSaveIndicator('dirty')
              setMonitoringNotice(null)
              markManualEdit()
            }}
            options={keywordOptions.map((keyword) => ({
              label: renderKeywordLabelWithFrequency(keyword, {
                includeCount: true,
                testIdPrefix: 'notes-keyword-editor-option-label'
              }),
              value: keyword
            }))}
            disabled={editorDisabled}
          />
          {saveIssue && (
            <div
              key={saveIssue.kind}
              ref={saveIssueRef}
              className={`mt-2 flex flex-wrap items-center gap-2 rounded border px-2 py-2 text-[12px] ${
                saveIssue.kind === 'error'
                  ? 'border-danger/50 bg-danger/10 text-danger'
                  : 'border-warn/50 bg-warn/10 text-warn'
              }`}
              role={saveIssue.kind === 'conflict' || saveIssue.kind === 'error' ? 'alert' : 'status'}
              aria-label={t('option:notesSearch.saveStatusAriaLabel', {
                defaultValue: 'Note save status'
              })}
              tabIndex={-1}
              data-testid="notes-save-issue"
              data-kind={saveIssue.kind}
            >
              <span id={NOTES_SAVE_STATUS_MESSAGE_ID} className="min-w-0 flex-1 basis-60">
                {saveIssue.message}
              </span>
              {saveIssue.kind === 'conflict' ? (
                <>
                  {selectedId != null && (
                    <Button
                      size="small"
                      onClick={() => setConflictDiffOpen(true)}
                      disabled={editorDisabled}
                      data-testid="notes-conflict-compare"
                    >
                      {t('option:notesSearch.compareVersions', { defaultValue: 'Compare versions' })}
                    </Button>
                  )}
                  <Button
                    size="small"
                    danger
                    onClick={() => {
                      void keepMyVersion()
                    }}
                    loading={saveIssue.busy}
                    disabled={editorDisabled}
                    data-testid="notes-conflict-keep-mine"
                  >
                    {t('option:notesSearch.keepMyVersion', { defaultValue: 'Keep my version' })}
                  </Button>
                  <Button
                    size="small"
                    onClick={() => {
                      void takeTheirVersion()
                    }}
                    disabled={saveIssue.busy || editorDisabled}
                    data-testid="notes-conflict-take-theirs"
                  >
                    {t('option:notesSearch.useTheirVersion', { defaultValue: 'Use their version' })}
                  </Button>
                  <Button
                    size="small"
                    onClick={() => {
                      void copyMyText()
                    }}
                    data-testid="notes-conflict-copy-mine"
                  >
                    {t('option:notesSearch.copyMyText', { defaultValue: 'Copy my text' })}
                  </Button>
                </>
              ) : null}
              {saveIssue.kind === 'error' || saveIssue.kind === 'retrying' ? (
                <Button
                  size="small"
                  onClick={() => {
                    void retrySave()
                  }}
                  loading={saveIssue.busy}
                  disabled={editorDisabled}
                  data-testid="notes-save-issue-retry"
                >
                  {saveIssue.kind === 'retrying'
                    ? t('option:notesSearch.retryNow', { defaultValue: 'Retry now' })
                    : t('option:notesSearch.saveStatusRetry', { defaultValue: 'Retry' })}
                </Button>
              ) : null}
              {saveIssue.kind === 'error' ? (
                <Button
                  size="small"
                  onClick={() => {
                    void copyMyText()
                  }}
                  data-testid="notes-save-issue-copy"
                >
                  {t('option:notesSearch.copyMyText', { defaultValue: 'Copy my text' })}
                </Button>
              ) : null}
              {saveIssue.kind === 'remote-newer' ? (
                <Button
                  size="small"
                  onClick={() => {
                    void loadLatestVersion()
                  }}
                  disabled={editorDisabled}
                  data-testid="notes-stale-version-reload"
                >
                  {t('option:notesSearch.loadLatestVersion', {
                    defaultValue: 'Load latest version'
                  })}
                </Button>
              ) : null}
            </div>
          )}
          {offlineStatusText && (
            <Typography.Text
              type={currentOfflineDraft?.syncState === 'conflict' ? 'danger' : 'secondary'}
              className={`block text-[11px] mt-1 ${
                currentOfflineDraft?.syncState === 'conflict' ? 'text-danger' : 'text-text-muted'
              }`}
              data-testid="notes-offline-sync-status"
            >
              {offlineStatusText}
            </Typography.Text>
          )}
          {monitoringNotice && (
            <div
              className={`mt-2 rounded border px-2 py-2 text-[12px] ${monitoringNoticeClasses}`}
              role="alert"
              aria-live="polite"
              data-testid="notes-monitoring-alert"
            >
              <div className="font-medium">{monitoringNotice.title}</div>
              <div className="mt-1">{monitoringNotice.guidance}</div>
            </div>
          )}
          {taskConflictNotice && (
            <div
              className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded border border-warn/50 bg-warn/10 px-2 py-2 text-[12px] text-warn"
              role="alert"
              aria-live="polite"
              data-testid="notes-task-conflict-notice"
            >
              <span>{taskConflictNotice}</span>
              {onReloadNote ? (
                <Button size="small" onClick={onReloadNote} data-testid="notes-task-conflict-reload">
                  {t('option:notesSearch.reloadNote', { defaultValue: 'Reload note' })}
                </Button>
              ) : null}
            </div>
          )}
          {taskReconciliation?.status === 'incomplete' && (
            <div
              className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded border border-warn/50 bg-warn/10 px-2 py-2 text-[12px] text-warn"
              role="status"
              data-testid="notes-task-reconciliation-warning"
            >
              <span>
                {t('option:notesSearch.taskIncompleteReconciliationWarning', {
                  defaultValue: 'Some task updates are still reconciling.'
                })}
              </span>
              {onReconcileTasks ? (
                <Button
                  size="small"
                  loading={tasksReconciling}
                  onClick={onReconcileTasks}
                  data-testid="notes-task-reconcile-now"
                >
                  {t('option:notesSearch.taskReconcileNow', { defaultValue: 'Reconcile now' })}
                </Button>
              ) : null}
            </div>
          )}
          <TaskActivityNotice
            events={taskActivityEvents}
            noteTitle={title || null}
            testId="notes-task-activity-notice"
            onInspect={inspectTaskActivity}
            onDismiss={(eventId) => void dismissTaskActivity(eventId)}
            onDismissAll={dismissAllTaskActivity ? (eventIds) => void dismissAllTaskActivity(eventIds) : undefined}
          />
          {canUndoAssist && (
            <div className="mt-2">
              <Button
                size="small"
                onClick={undoAssist}
                className="text-xs"
                data-testid="notes-undo-assist"
              >
                {t('option:notesSearch.undoAssistAction', {
                  defaultValue: 'Undo AI change'
                })}
              </Button>
            </div>
          )}
        </div>
        {onContentLanguageChange && <DocumentDiagnostics language={contentLanguage} persistence={languagePersistence}
          languageDisabled={editorDisabled || loadingDetail || !documentRequest}
          disabled={!active || composing || !documentRequest} formatDisabled={!structured || !active || composing || !documentRequest || formatRefused}
          formatRefused={formatRefused} status={diagnostics.status} announce={diagnostics.announce} diagnostics={diagnostics.diagnostics} complete={diagnostics.result?.complete} truncated={diagnostics.result?.truncated} source={content}
          onLanguageChange={onContentLanguageChange} onCheck={diagnostics.checkNow} onFormat={() => void formatDocument()}
          onNavigate={(start, end) => {
            if (structured) nativeSource.current?.navigate(start, end)
            else {
              const textarea = typeof contentTextareaRef === 'object' ? contentTextareaRef?.current : null
              if (textarea) {textarea.focus(); textarea.setSelectionRange(start, end)}
              else sourceReadOnly.current?.focus()
            }
          }} />}
        {editorMode !== 'preview' && markdownAllowed && (
          <div
            role="toolbar"
            aria-label={t('option:notesSearch.formattingToolbarAria', {
              defaultValue: 'Note formatting and AI assist'
            })}
            className="mt-3 flex items-center gap-1 overflow-x-auto rounded-lg border border-border bg-surface2 p-2 sm:flex-wrap"
            onMouseDownCapture={captureToolbarSelection}
            onFocusCapture={captureToolbarSelection}
          >
            {NOTES_WYSIWYG_INPUT_ENABLED && (
              <div
                className="mr-2 inline-flex shrink-0 items-center gap-1 rounded-md border border-border bg-surface px-1 py-0.5"
                role="group"
                aria-label={t('option:notesSearch.inputModeGroup', {
                  defaultValue: 'Input mode'
                })}
                data-testid="notes-input-mode-toggle"
              >
                <Button
                  size="small"
                  type={editorInputMode === 'markdown' ? 'primary' : 'text'}
                  aria-pressed={editorInputMode === 'markdown'}
                  onClick={() => handleEditorInputModeChange('markdown')}
                  disabled={editorDisabled}
                  data-testid="notes-input-mode-markdown"
                >
                  {t('option:notesSearch.inputModeMarkdown', {
                    defaultValue: 'Markdown'
                  })}
                </Button>
                <Button
                  size="small"
                  type={editorInputMode === 'wysiwyg' ? 'primary' : 'text'}
                  aria-pressed={editorInputMode === 'wysiwyg'}
                  onClick={() => handleEditorInputModeChange('wysiwyg')}
                  disabled={editorDisabled}
                  data-testid="notes-input-mode-wysiwyg"
                >
                  {t('option:notesSearch.inputModeRich', {
                    defaultValue: 'Rich'
                  })}
                </Button>
              </div>
            )}
            <MetaText className="mr-1 uppercase tracking-[0.08em]">
              {t('option:notesSearch.formattingLabel', {
                defaultValue: 'Formatting'
              })}
            </MetaText>
            <Tooltip title={t('option:notesSearch.toolbarBoldTooltip', { defaultValue: 'Bold' })}>
              <Button
                size="small"
                type="text"
                icon={(<BoldIcon className="w-4 h-4" />)}
                onClick={() => applyMarkdownToolbarAction('bold')}
                disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarBoldTooltip', { defaultValue: 'Bold' })}
                data-testid="notes-toolbar-bold"
              />
            </Tooltip>
            <Tooltip title={t('option:notesSearch.toolbarItalicTooltip', { defaultValue: 'Italic' })}>
              <Button
                size="small"
                type="text"
                icon={(<ItalicIcon className="w-4 h-4" />)}
                onClick={() => applyMarkdownToolbarAction('italic')}
                disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarItalicTooltip', { defaultValue: 'Italic' })}
                data-testid="notes-toolbar-italic"
              />
            </Tooltip>
            <Dropdown trigger={['click']} disabled={editorDisabled} menu={{
              items: [1, 2, 3].map((level) => ({ key: `heading${level}`, label: t(`option:notesSearch.toolbarHeading${level}`, { defaultValue: `Heading ${level}` }) })),
              onClick: ({ key }) => {
                if (key === 'heading1' || key === 'heading2' || key === 'heading3') applyMarkdownToolbarAction(key)
              },
            }}>
              <Button
                size="small"
                type="text"
                icon={(<HeadingIcon className="w-4 h-4" />)}
                disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarHeadingTooltip', { defaultValue: 'Heading' })}
                data-testid="notes-toolbar-heading"
              />
            </Dropdown>
            <Tooltip title={t('option:notesSearch.toolbarListTooltip', { defaultValue: 'List' })}>
              <Button
                size="small"
                type="text"
                icon={(<ListIcon className="w-4 h-4" />)}
                onClick={() => applyMarkdownToolbarAction('list')}
                disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarListTooltip', { defaultValue: 'List' })}
                data-testid="notes-toolbar-list"
              />
            </Tooltip>
            <Tooltip title={t('option:notesSearch.toolbarNumberedTooltip', { defaultValue: 'Numbered list' })}>
              <Button size="small" type="text" icon={<ListOrderedIcon className="w-4 h-4" />}
                onClick={() => applyMarkdownToolbarAction('numbered')} disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarNumberedTooltip', { defaultValue: 'Numbered list' })}
                data-testid="notes-toolbar-numbered" />
            </Tooltip>
            <Tooltip title={t('option:notesSearch.toolbarChecklistTooltip', { defaultValue: 'Checklist' })}>
              <Button size="small" type="text" icon={<ListChecksIcon className="w-4 h-4" />}
                onClick={() => applyMarkdownToolbarAction('checklist')} disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarChecklistTooltip', { defaultValue: 'Checklist' })}
                data-testid="notes-toolbar-checklist" />
            </Tooltip>
            <Tooltip title={t('option:notesSearch.toolbarLinkTooltip', { defaultValue: 'Link' })}>
              <Button
                size="small"
                type="text"
                icon={(<LinkIcon className="w-4 h-4" />)}
                onClick={() => applyMarkdownToolbarAction('link')}
                disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarLinkTooltip', { defaultValue: 'Link' })}
                data-testid="notes-toolbar-link"
              />
            </Tooltip>
            <Tooltip title={t('option:notesSearch.toolbarAttachmentTooltip', { defaultValue: 'Attachment' })}>
              <Button
                size="small"
                type="text"
                icon={(<PaperclipIcon className="w-4 h-4" />)}
                onClick={openAttachmentPicker}
                disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarAttachmentTooltip', { defaultValue: 'Attachment' })}
                data-testid="notes-toolbar-attachment"
              />
            </Tooltip>
            <Tooltip title={t('option:notesSearch.toolbarCodeTooltip', { defaultValue: 'Code' })}>
              <Button
                size="small"
                type="text"
                icon={(<CodeIcon className="w-4 h-4" />)}
                onClick={() => applyMarkdownToolbarAction('code')}
                disabled={editorDisabled}
                aria-label={t('option:notesSearch.toolbarCodeTooltip', { defaultValue: 'Code' })}
                data-testid="notes-toolbar-code"
              />
            </Tooltip>
            {!hideBlankDraftChrome ? (
              <>
                <span className="mx-1 h-4 w-px shrink-0 bg-border" aria-hidden="true" />
                <MetaText className="mr-1 shrink-0 uppercase tracking-[0.08em]">
                  {t('option:notesSearch.assistLabel', {
                    defaultValue: 'Assist'
                  })}
                </MetaText>
                <Tooltip
                  title={t('option:notesSearch.assistSummarizeTooltip', {
                    defaultValue: 'Generate a concise summary draft'
                  })}
                >
                  <Button
                    size="small"
                    type="text"
                    icon={(<SparklesIcon className="w-4 h-4" />)}
                    onClick={() => {
                      void runAssistAction('summarize')
                    }}
                    disabled={editorDisabled || content.trim().length === 0}
                    loading={assistLoadingAction === 'summarize'}
                    data-testid="notes-assist-summarize"
                  >
                    {t('option:notesSearch.assistSummarizeAction', {
                      defaultValue: 'Summarize'
                    })}
                  </Button>
                </Tooltip>
                <Tooltip
                  title={t('option:notesSearch.assistExpandOutlineTooltip', {
                    defaultValue: 'Generate an expanded outline draft'
                  })}
                >
                  <Button
                    size="small"
                    type="text"
                    icon={(<SparklesIcon className="w-4 h-4" />)}
                    onClick={() => {
                      void runAssistAction('expand_outline')
                    }}
                    disabled={editorDisabled || content.trim().length === 0}
                    loading={assistLoadingAction === 'expand_outline'}
                    data-testid="notes-assist-expand-outline"
                  >
                    {t('option:notesSearch.assistExpandOutlineAction', {
                      defaultValue: 'Expand outline'
                    })}
                  </Button>
                </Tooltip>
                <Tooltip
                  title={t('option:notesSearch.assistSuggestKeywordsTooltip', {
                    defaultValue: 'Suggest tags from note content'
                  })}
                >
                  <Button
                    size="small"
                    type="text"
                    icon={(<SparklesIcon className="w-4 h-4" />)}
                    onClick={() => {
                      void runAssistAction('suggest_keywords')
                    }}
                    disabled={editorDisabled || content.trim().length === 0}
                    loading={assistLoadingAction === 'suggest_keywords'}
                    data-testid="notes-assist-suggest-keywords"
                  >
                    {t('option:notesSearch.assistSuggestKeywordsAction', {
                      defaultValue: 'Suggest tags'
                    })}
                  </Button>
                </Tooltip>
              </>
            ) : null}
            <input
              ref={attachmentInputRef}
              type="file"
              multiple
              className="hidden"
              onChange={handleAttachmentInputChange}
              data-testid="notes-attachment-input"
            />
          </div>
        )}
        <div className="mt-2 flex-1 min-h-0">
              {structured ? (
                <div className="flex h-full min-h-0 flex-col gap-3">
                  <div
                    className={
                      editorMode === "preview"
                        ? "hidden"
                        : "flex min-h-0 flex-1 flex-col"
                    }
                  >
                    {nativeEditor}
                  </div>
                  {editorMode !== "edit"
                    ? renderMarkdownPreviewSurface("notes-preview-surface")
                    : null}
                </div>
              ) : editorMode === "preview" ? (
                content.trim().length > 0 ? (
                  <div className="h-full flex flex-col">
                    <Typography.Text
                  type="secondary"
                  className="block text-[11px] mb-2 text-text-muted"
                >
                  {t('option:notesSearch.previewTitle', {
                    defaultValue: 'Preview (Markdown + LaTeX)'
                  })}
                </Typography.Text>
                {usesLargePreviewGuardrails && !largePreviewReady ? (
                  <div
                    className="w-full flex-1 rounded-lg border border-border bg-surface2 p-4"
                    role="status"
                    aria-live="polite"
                    data-testid="notes-large-preview-loading"
                  >
                    <div className="inline-flex items-center gap-2 text-sm text-text-muted">
                      <Spin size="small" />
                      <span>
                        {t('option:notesSearch.largePreviewLoadingLabel', {
                          defaultValue: 'Rendering preview for large note'
                        })}
                        {`: ${previewContent.length} chars`}
                      </span>
                    </div>
                  </div>
                ) : (
                  renderTaskAwarePreviewSurface('notes-preview-surface')
                )}
              </div>
            ) : (
              <Typography.Text
                type="secondary"
                className="block text-[11px] mt-1 text-text-muted"
              >
                {t('option:notesSearch.emptyPreview', {
                  defaultValue:
                    'Start typing to see a live preview of your note.'
                })}
              </Typography.Text>
            )
          ) : editorMode === 'split' ? (
            // Full height only side by side: stacked below lg, the editor and
            // preview keep their height and the body scrolls (NO-01 frame).
            <div
              className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-2"
              data-testid="notes-split-grid"
            >
              <div className="flex min-h-0 flex-col">
                <Typography.Text
                  type="secondary"
                  className="block text-[11px] mb-2 text-text-muted"
                >
                  {t('option:notesSearch.editModeLabel', {
                    defaultValue: 'Edit'
                  })}
                </Typography.Text>
                {sourceOnly ? sourceFence : markdownAllowed && editorInputMode === 'wysiwyg' ? (
                  <div className="relative flex min-h-0 flex-1 flex-col">
                    <div
                      ref={richEditorRef}
                      role="textbox"
                      aria-multiline="true"
                      contentEditable={!editorDisabled}
                      suppressContentEditableWarning
                      data-empty={content.trim().length === 0 ? 'true' : undefined}
                      data-placeholder={t('option:notesSearch.richEditorPlaceholder', {
                        defaultValue: 'Start writing your note...'
                      })}
                      className={`relative w-full min-h-[220px] flex-1 text-sm p-4 rounded-lg border border-border bg-surface2 text-text overflow-auto leading-relaxed focus:outline-none focus:ring-2 focus:ring-focus data-[empty=true]:before:content-[attr(data-placeholder)] data-[empty=true]:before:absolute data-[empty=true]:before:left-4 data-[empty=true]:before:top-4 data-[empty=true]:before:text-text-muted data-[empty=true]:before:pointer-events-none ${WYSIWYG_EDITOR_TYPOGRAPHY_CLASS}`}
                      onInput={(event) => {
                        handleWysiwygInput(event)
                        detectRichWikilink()
                      }}
                      onChange={(event) => {
                        handleWysiwygInput(event)
                        detectRichWikilink()
                      }}
                      onKeyDown={handleRichEditorKeyDown}
                      onKeyUp={detectRichWikilink}
                      onClick={detectRichWikilink}
                      onScroll={syncSplitScroll}
                      style={{ maxHeight: editorMaxHeight }}
                      onPaste={handleWysiwygPaste}
                      onBlur={() => {
                        setEditorCursorIndex(null)
                        setRichWikilinkQuery(null)
                      }}
                      aria-label={t('option:notesSearch.editorAriaLabel', {
                        defaultValue: 'Note content'
                      })}
                      aria-describedby={contentDescribedBy}
                      {...richWikilinkCombobox.inputProps}
                      data-testid="notes-wysiwyg-editor"
                    />
                    <WikilinkSuggestionList
                      open={richWikilinkSuggestionsOpen}
                      listboxId={richWikilinkCombobox.listboxId}
                      suggestions={richWikilinkSuggestions}
                      displayCounts={richWikilinkDisplayCounts}
                      selectionIndex={richWikilinkIndex}
                      onApply={applyRichWikilinkSuggestion}
                      activeQuery={activeRichWikilink?.query}
                      onCreateNote={onCreateNoteFromWikilink}
                    />
                  </div>
                ) : (
                  <div className="relative flex min-h-0 flex-1 flex-col">
                    <textarea
                      ref={contentTextareaRef}
                      className="w-full min-h-[220px] flex-1 text-sm p-4 rounded-lg border border-border bg-surface2 text-text resize-none leading-relaxed focus:outline-none focus:ring-2 focus:ring-focus"
                      value={content}
                      onChange={handleEditorChange}
                      onKeyDown={handleEditorKeyDown}
                      onScroll={syncSplitScroll}
                      onSelect={handleEditorSelectionUpdate}
                      onClick={handleEditorSelectionUpdate}
                      onKeyUp={handleEditorSelectionUpdate}
                      onFocus={handleEditorSelectionUpdate}
                      onBlur={() => setEditorCursorIndex(null)}
                      placeholder={t('option:notesSearch.editorPlaceholder', {
                        defaultValue: 'Write your note here... (Markdown supported)'
                      })}
                      readOnly={editorDisabled}
                      aria-label={t('option:notesSearch.editorAriaLabel', {
                        defaultValue: 'Note content'
                      })}
                      aria-describedby={contentDescribedBy}
                      {...wikilinkCombobox.inputProps}
                    />
                    <WikilinkSuggestionList
                      open={wikilinkSuggestionsOpen}
                      listboxId={wikilinkCombobox.listboxId}
                      suggestions={wikilinkSuggestions}
                      displayCounts={wikilinkSuggestionDisplayCounts}
                      selectionIndex={wikilinkSelectionIndex}
                      onApply={applyWikilinkSuggestion}
                      activeQuery={activeWikilinkQuery?.query}
                      onCreateNote={onCreateNoteFromWikilink}
                    />
                  </div>
                )}
                <MetaText
                  id={NOTES_EDITOR_CONTENT_HELP_ID}
                  className="block mt-1"
                >
                  {!markdownAllowed ? t('option:notesDocument.rawSource', { defaultValue: 'Exact source' }) : notesEditorSupportHint(t, editorInputMode, showEmptyState, editorDisabled)}
                </MetaText>
              </div>
              <div className="flex min-h-0 flex-col">
                {selectedStudioState ? (
                  <NotesStudioView
                    note={selectedStudioState.note}
                    studioDocument={selectedStudioState.studio_document}
                    isStale={selectedStudioState.is_stale}
                    staleReason={selectedStudioState.stale_reason}
                    paperSize={studioPaperSize}
                    onPaperSizeChange={onStudioPaperSizeChange}
                    onRegenerate={onRegenerateStudioView}
                    regenerating={studioRegenerating}
                    onPrint={() => exportSelected('print')}
                    onGenerateDiagram={onGenerateStudioDiagram}
                    diagramGenerating={studioDiagramGenerating}
                    onContinueEditingPlainNote={() => {
                      handleEditorInputModeChange('markdown')
                      setEditorMode('edit')
                    }}
                  />
                ) : content.trim().length > 0 ? (
                  <>
                    <Typography.Text
                      type="secondary"
                      className="block text-[11px] mb-2 text-text-muted"
                    >
                      {t('option:notesSearch.previewTitle', {
                        defaultValue: 'Preview (Markdown + LaTeX)'
                      })}
                    </Typography.Text>
                    {usesLargePreviewGuardrails && !largePreviewReady ? (
                      <div
                        className="w-full flex-1 rounded-lg border border-border bg-surface2 p-4"
                        role="status"
                        aria-live="polite"
                        data-testid="notes-large-preview-loading"
                      >
                        <div className="inline-flex items-center gap-2 text-sm text-text-muted">
                          <Spin size="small" />
                          <span>
                            {t('option:notesSearch.largePreviewLoadingLabel', {
                              defaultValue: 'Rendering preview for large note'
                            })}
                            {`: ${previewContent.length} chars`}
                          </span>
                        </div>
                      </div>
                    ) : (
                      renderTaskAwarePreviewSurface('notes-split-preview-surface')
                    )}
                  </>
                ) : (
                  <Typography.Text
                    type="secondary"
                    className="block text-[11px] mt-1 text-text-muted"
                  >
                    {t('option:notesSearch.emptyPreview', {
                      defaultValue:
                        'Start typing to see a live preview of your note.'
                    })}
                  </Typography.Text>
                )}
              </div>
            </div>
          ) : (
            <div className="flex h-full min-h-0 flex-col">
              {sourceOnly ? sourceFence : markdownAllowed && editorInputMode === 'wysiwyg' ? (
                <div className="relative flex min-h-0 flex-1 flex-col">
                  <div
                    ref={richEditorRef}
                    role="textbox"
                    aria-multiline="true"
                    contentEditable={!editorDisabled}
                    suppressContentEditableWarning
                    data-empty={content.trim().length === 0 ? 'true' : undefined}
                    data-placeholder={t('option:notesSearch.richEditorPlaceholder', {
                      defaultValue: 'Start writing your note...'
                    })}
                    className={`relative w-full min-h-[280px] flex-1 text-sm p-4 rounded-lg border border-border bg-surface2 text-text overflow-auto leading-relaxed focus:outline-none focus:ring-2 focus:ring-focus data-[empty=true]:before:content-[attr(data-placeholder)] data-[empty=true]:before:absolute data-[empty=true]:before:left-4 data-[empty=true]:before:top-4 data-[empty=true]:before:text-text-muted data-[empty=true]:before:pointer-events-none ${WYSIWYG_EDITOR_TYPOGRAPHY_CLASS}`}
                    onInput={(event) => {
                      handleWysiwygInput(event)
                      detectRichWikilink()
                    }}
                    onChange={(event) => {
                      handleWysiwygInput(event)
                      detectRichWikilink()
                    }}
                    onKeyDown={handleRichEditorKeyDown}
                    onKeyUp={detectRichWikilink}
                    onClick={detectRichWikilink}
                    style={{ maxHeight: editorMaxHeight }}
                    onPaste={handleWysiwygPaste}
                    onBlur={() => {
                      setEditorCursorIndex(null)
                      setRichWikilinkQuery(null)
                    }}
                    aria-label={t('option:notesSearch.editorAriaLabel', {
                      defaultValue: 'Note content'
                    })}
                    aria-describedby={contentDescribedBy}
                    {...richWikilinkCombobox.inputProps}
                    data-testid="notes-wysiwyg-editor"
                  />
                  <WikilinkSuggestionList
                    open={richWikilinkSuggestionsOpen}
                    listboxId={richWikilinkCombobox.listboxId}
                    suggestions={richWikilinkSuggestions}
                    displayCounts={richWikilinkDisplayCounts}
                    selectionIndex={richWikilinkIndex}
                    onApply={applyRichWikilinkSuggestion}
                    activeQuery={activeRichWikilink?.query}
                    onCreateNote={onCreateNoteFromWikilink}
                  />
                </div>
              ) : (
                <div className="relative flex min-h-0 flex-1 flex-col">
                  <textarea
                    ref={contentTextareaRef}
                    className="w-full min-h-[280px] flex-1 text-sm p-4 rounded-lg border border-border bg-surface2 text-text resize-none leading-relaxed focus:outline-none focus:ring-2 focus:ring-focus"
                    value={content}
                    onChange={handleEditorChange}
                    onKeyDown={handleEditorKeyDown}
                    onSelect={handleEditorSelectionUpdate}
                    onClick={handleEditorSelectionUpdate}
                    onKeyUp={handleEditorSelectionUpdate}
                    onFocus={handleEditorSelectionUpdate}
                    onBlur={() => setEditorCursorIndex(null)}
                    placeholder={t('option:notesSearch.editorPlaceholder', {
                      defaultValue: 'Write your note here... (Markdown supported)'
                    })}
                    readOnly={editorDisabled}
                    aria-label={t('option:notesSearch.editorAriaLabel', {
                      defaultValue: 'Note content'
                    })}
                    aria-describedby={contentDescribedBy}
                    {...wikilinkCombobox.inputProps}
                  />
                  <WikilinkSuggestionList
                    open={wikilinkSuggestionsOpen}
                    listboxId={wikilinkCombobox.listboxId}
                    suggestions={wikilinkSuggestions}
                    displayCounts={wikilinkSuggestionDisplayCounts}
                    selectionIndex={wikilinkSelectionIndex}
                    onApply={applyWikilinkSuggestion}
                    activeQuery={activeWikilinkQuery?.query}
                    onCreateNote={onCreateNoteFromWikilink}
                  />
                </div>
              )}
              <MetaText
                id={NOTES_EDITOR_CONTENT_HELP_ID}
                className="block mt-1"
              >
                {!markdownAllowed ? t('option:notesDocument.rawSource', { defaultValue: 'Exact source' }) : notesEditorSupportHint(t, editorInputMode, showEmptyState, editorDisabled)}
              </MetaText>
            </div>
          )}
        </div>
          </>
        )}
        <div className="mt-2 border-t border-border pt-2">
          <Typography.Text
            type="secondary"
            className="text-[11px] text-text-muted"
            data-testid="notes-editor-metrics"
          >
            {metricSummaryText}
          </Typography.Text>
          <Typography.Text
            type="secondary"
            className="block text-[11px] text-text-muted mt-1"
            data-testid="notes-editor-provenance"
          >
            {provenanceSummaryText}
          </Typography.Text>
          {queuedOfflineDraftCount > 0 && (
            <Typography.Text
              type="secondary"
              className="block text-[11px] text-text-muted mt-1"
              data-testid="notes-editor-offline-queue-meta"
            >
              {t('option:notesSearch.offlineQueueFooterMeta', {
                defaultValue: 'Queued offline drafts: {{count}}',
                count: queuedOfflineDraftCount
              })}
            </Typography.Text>
          )}
        </div>
        </div>
        <NotesInspectorRail
          open={inspectorOpen && !hideBlankDraftChrome && (selectedId != null || shouldShowToc)}
          activeTab={inspectorTab}
          onTabChange={setInspectorTab}
          onClose={() => setInspectorOpen(false)}
          hasOutline={shouldShowToc}
          hasLinks={selectedId != null}
          hasTasks={selectedId != null && (noteTasks.length > 0 || Boolean(onOpenTasksWorkspace))}
          hasFiles={selectedId != null && Boolean(attachmentsSlot)}
          hasSources={Boolean(sourceHistory || onRestoreSourceHistory)}
          outlineContent={
            shouldShowToc ? (
              <div className="rounded-lg border border-border bg-surface2 p-2">
                <CollapsibleSection
                  key={`${selectedId ?? 'draft'}-${tocEntries.length > 6}`}
                  headingLevel={3}
                  title={t('option:notesSearch.tocHeading', { defaultValue: 'Table of contents' })}
                  badge={tocEntries.length}
                  defaultOpen={tocEntries.length <= 6}
                  storageKey="toc"
                  testId="notes-toc-panel"
                >
                  <div className="mt-2 max-h-48 overflow-auto space-y-1">
                    {tocEntries.map((entry) => (
                      <button
                        key={`toc-${entry.id}-${entry.offset}`}
                        type="button"
                        className="block w-full rounded px-2 py-1 text-left text-xs text-text hover:bg-elevated"
                        style={{ paddingLeft: `${8 + (entry.level - 1) * 12}px` }}
                        onClick={() => handleTocJump(entry)}
                        data-testid={`notes-toc-item-${entry.id}`}
                      >
                        {entry.text}
                      </button>
                    ))}
                  </div>
                </CollapsibleSection>
              </div>
            ) : null
          }
          linksContent={
            selectedId != null ? (
              <CollapsibleSection
                key={noteNeighborsRequestKey}
                headingLevel={3}
                title={t('option:notesSearch.connectionsSectionTitle', {
                  defaultValue: 'Connections'
                })}
                titleAccessory={
                  <Tooltip
                    title={t('option:notesSearch.connectionsHelpTooltip', {
                      defaultValue: 'Links between this note and others — created by you, by [[ ]] note links, or automatically.'
                    })}
                  >
                    {renderHelpButton(
                      t('option:notesSearch.connectionsHelpLabel', {
                        defaultValue: 'Connections help'
                      })
                    )}
                  </Tooltip>
                }
                defaultOpen={!onRequestNeighbors || connectionsDisclosure.initiallyOpen}
                storageKey={onRequestNeighbors ? undefined : 'connections'}
                onOpenChange={connectionsDisclosure.onOpenChange}
                testId="notes-section-connections"
              >
                {noteNeighborsUnavailable ? (
                  <div>
                    <Typography.Text type="secondary" role="status">
                      {t('option:notesSearch.connectionsUnavailable', {
                        defaultValue: 'Note connections are unavailable for this account.'
                      })}
                    </Typography.Text>
                    {onRecheckNeighborsAccess && (
                      <Button size="small" type="link" onClick={onRecheckNeighborsAccess} data-testid="notes-connections-recheck">
                        {t('option:notesSearch.relatedNotesRetry', { defaultValue: 'Retry' })}
                      </Button>
                    )}
                  </div>
                ) : noteNeighborsLoading ? (
                  <Typography.Text type="secondary" role="status">
                    {t('option:notesSearch.connectionsLoading', {
                      defaultValue: 'Loading note connections...'
                    })}
                  </Typography.Text>
                ) : noteNeighborsState === 'not_loaded' ? (
                  <Typography.Text type="secondary" role="status">
                    {!isOnline
                      ? t('option:notesSearch.connectionsOffline', { defaultValue: 'Connect to the server to load note connections.' })
                      : t('option:notesSearch.connectionsNotLoaded', { defaultValue: 'Note connections have not been loaded.' })}
                  </Typography.Text>
                ) : noteNeighborsState === 'error' ? (
                  <div role="status" data-testid="notes-related-error">
                    <Typography.Text type="secondary">
                      {t('option:notesSearch.connectionsError', { defaultValue: 'Could not load note connections.' })}
                    </Typography.Text>
                    {onRetryNeighbors && (
                      <Button size="small" type="link" onClick={onRetryNeighbors} data-testid="notes-related-retry">
                        {t('option:notesSearch.relatedNotesRetry', { defaultValue: 'Retry' })}
                      </Button>
                    )}
                  </div>
                ) : (
                  <div className="space-y-3" data-testid="notes-graph-relation-panels">
                    <div className="rounded-lg border border-border bg-surface2 p-3">
                      <Typography.Text
                        className="text-[11px] uppercase tracking-[0.08em] text-text-muted"
                        data-testid="notes-related-heading"
                      >
                        {t('option:notesSearch.relatedNotesHeading', {
                          defaultValue: 'Related notes'
                        })}
                      </Typography.Text>
                      <Button
                        size="small"
                        className="mt-2"
                        onClick={openGraphWorkspace}
                        data-testid="notes-open-graph-view"
                      >
                        {t('option:notesSearch.graphOpenButton', {
                          defaultValue: 'Open graph view'
                        })}
                      </Button>
                      <div className="mt-2 flex items-center gap-2">
                        <Select
                          className="flex-1 min-w-0"
                          size="small"
                          value={manualLinkTargetId ?? undefined}
                          onChange={(value) => {
                            setManualLinkTargetId(value || null)
                          }}
                          onSearch={onSearchManualLinks}
                          disabled={
                            manualLinkSaving ||
                            editorDisabled ||
                            (manualLinkOptions.length === 0 && !canSearchMoreNotes)
                          }
                          placeholder={t('option:notesSearch.manualLinkTargetPlaceholder', {
                            defaultValue: 'Select a note to link'
                          })}
                          allowClear
                          showSearch
                          optionFilterProp="label"
                          options={manualLinkOptions.map((option) => ({
                            value: option.value,
                            label: option.label
                          }))}
                          data-testid="notes-manual-link-target-select"
                        />
                        <Button
                          size="small"
                          type="primary"
                          onClick={() => {
                            void createManualLink()
                          }}
                          disabled={!manualLinkTargetId || editorDisabled}
                          loading={manualLinkSaving}
                          data-testid="notes-manual-link-add"
                        >
                          {t('option:notesSearch.manualLinkAdd', {
                            defaultValue: 'Add link'
                          })}
                        </Button>
                      </div>
                      <Typography.Text
                        type="secondary"
                        className="block mt-2 text-[11px] text-text-muted"
                      >
                        {t('option:notesSearch.manualLinksHeading', {
                          defaultValue: 'Manual links'
                        })}
                      </Typography.Text>
                      {noteRelations.manualLinks.length === 0 ? (
                        <Typography.Text
                          type="secondary"
                          className="block mt-1 text-[12px] text-text-muted"
                          data-testid="notes-manual-links-empty"
                        >
                          {t('option:notesSearch.manualLinksEmpty', {
                            defaultValue: 'No manual links yet.'
                          })}
                        </Typography.Text>
                      ) : (
                        <div className="mt-1 flex flex-wrap gap-1.5" data-testid="notes-manual-links-list">
                          {noteRelations.manualLinks.map((link) => (
                            <div
                              key={link.edgeId}
                              className="inline-flex items-center gap-1 rounded border border-border bg-surface px-2 py-1"
                              data-testid={`notes-manual-link-${toSafeTestId(link.edgeId)}`}
                            >
                              <button
                                type="button"
                                aria-label={
                                  link.available === false
                                    ? `${link.title} ${link.unavailableReason || unavailableLabel}`
                                    : link.title
                                }
                                className={`flex flex-col items-start text-xs ${
                                  link.available === false
                                    ? 'cursor-not-allowed text-text-muted'
                                    : 'text-text hover:underline'
                                }`}
                                disabled={link.available === false}
                                onClick={() => {
                                  if (link.available === false) return
                                  void handleSelectNote(link.noteId)
                                }}
                              >
                                <span>{link.title}</span>
                                {renderRelationMeta(link.relationLabel, link.unavailableReason)}
                              </button>
                              <button
                                type="button"
                                className="text-xs text-danger hover:underline"
                                onClick={() => {
                                  void removeManualLink(link.edgeId)
                                }}
                                disabled={manualLinkDeletingEdgeId === link.edgeId}
                                aria-label={t('option:notesSearch.manualLinkRemoveAria', {
                                  defaultValue: `Remove manual link ${link.title}`
                                })}
                                data-testid={`notes-manual-link-remove-${toSafeTestId(link.edgeId)}`}
                              >
                                {manualLinkDeletingEdgeId === link.edgeId
                                  ? t('option:notesSearch.manualLinkRemoving', {
                                      defaultValue: 'Removing...'
                                    })
                                  : t('option:notesSearch.manualLinkRemove', {
                                      defaultValue: 'Remove'
                                    })}
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                      {noteNeighborsLoading ? (
                        <Typography.Text
                          type="secondary"
                          className="block mt-2 text-[12px] text-text-muted"
                        >
                          {t('option:notesSearch.relatedNotesLoading', {
                            defaultValue: 'Loading related notes...'
                          })}
                        </Typography.Text>
                      ) : noteNeighborsError ? (
                        <div className="mt-2" data-testid="notes-related-error">
                          <Typography.Text type="danger" className="text-[12px]">
                            {t('option:notesSearch.relatedNotesError', {
                              defaultValue: 'Could not load related notes.'
                            })}
                          </Typography.Text>
                          {onRetryNeighbors && (
                            <Button
                              size="small"
                              type="link"
                              className="ml-1 !px-0 text-[12px]"
                              onClick={onRetryNeighbors}
                              data-testid="notes-related-retry"
                            >
                              {t('option:notesSearch.relatedNotesRetry', {
                                defaultValue: 'Retry'
                              })}
                            </Button>
                          )}
                        </div>
                      ) : relatedNotes.length === 0 ? (noteRelations.manualLinks.length > 0 ? null : (
                        <Typography.Text
                          type="secondary"
                          className="block mt-2 text-[12px] text-text-muted"
                          data-testid="notes-related-empty"
                        >
                          {t('option:notesSearch.relatedNotesEmpty', {
                            defaultValue: 'No related notes yet.'
                          })}
                        </Typography.Text>
                      )) : (
                        <div className="mt-2 flex flex-wrap gap-1.5" data-testid="notes-related-list">
                          {relatedNotes.map((note) => (
                            <div
                              key={`related-${note.id}`}
                              className="rounded border border-border bg-surface"
                              data-testid={`notes-related-note-${toSafeTestId(note.id)}`}
                            >
                              <button
                                type="button"
                                aria-label={
                                  note.available === false
                                    ? `${note.title} ${note.unavailableReason || unavailableLabel}`
                                    : note.title
                                }
                                className={`flex min-w-[7rem] flex-col items-start px-2 py-1 text-left text-xs ${
                                  note.available === false
                                    ? 'cursor-not-allowed text-text-muted'
                                    : 'text-text hover:bg-elevated'
                                }`}
                                disabled={note.available === false}
                                onClick={() => {
                                  if (note.available === false) return
                                  void handleSelectNote(note.id)
                                }}
                              >
                                <span>{note.title}</span>
                                {renderRelationMeta(note.relationLabel, note.unavailableReason)}
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                    <div className="rounded-lg border border-border bg-surface2 p-3">
                      <Typography.Text
                        className="text-[11px] uppercase tracking-[0.08em] text-text-muted"
                        data-testid="notes-backlinks-heading"
                      >
                        {t('option:notesSearch.backlinksHeading', {
                          defaultValue: 'Backlinks'
                        })}
                      </Typography.Text>
                      {noteNeighborsLoading ? (
                        <Typography.Text
                          type="secondary"
                          className="block mt-2 text-[12px] text-text-muted"
                        >
                          {t('option:notesSearch.backlinksLoading', {
                            defaultValue: 'Loading backlinks...'
                          })}
                        </Typography.Text>
                      ) : noteNeighborsError ? (
                        <Typography.Text
                          type="danger"
                          className="block mt-2 text-[12px]"
                          data-testid="notes-backlinks-error"
                        >
                          {t('option:notesSearch.backlinksError', {
                            defaultValue: 'Could not load backlinks.'
                          })}
                        </Typography.Text>
                      ) : noteRelations.backlinks.length === 0 ? (
                        <Typography.Text
                          type="secondary"
                          className="block mt-2 text-[12px] text-text-muted"
                          data-testid="notes-backlinks-empty"
                        >
                          {t('option:notesSearch.backlinksEmpty', {
                            defaultValue: 'No backlinks yet.'
                          })}
                        </Typography.Text>
                      ) : (
                        <div className="mt-2 flex flex-wrap gap-1.5" data-testid="notes-backlinks-list">
                          {noteRelations.backlinks.map((note) => (
                            <div
                              key={`backlink-${note.id}`}
                              className="rounded border border-border bg-surface"
                              data-testid={`notes-backlink-note-${toSafeTestId(note.id)}`}
                            >
                              <button
                                type="button"
                                aria-label={
                                  note.available === false
                                    ? `${note.title} ${note.unavailableReason || unavailableLabel}`
                                    : note.title
                                }
                                className={`flex min-w-[7rem] flex-col items-start px-2 py-1 text-left text-xs ${
                                  note.available === false
                                    ? 'cursor-not-allowed text-text-muted'
                                    : 'text-text hover:bg-elevated'
                                }`}
                                disabled={note.available === false}
                                onClick={() => {
                                  if (note.available === false) return
                                  void handleSelectNote(note.id)
                                }}
                              >
                                <span>{note.title}</span>
                                {renderRelationMeta(note.relationLabel, note.unavailableReason)}
                              </button>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </CollapsibleSection>
            ) : null
          }
          tasksContent={
            selectedId != null && (noteTasks.length > 0 || onOpenTasksWorkspace) ? (
              <div className="rounded-lg border border-border bg-surface2 p-3" data-testid="notes-inspector-tasks">
                <div className="flex items-center justify-between gap-2">
                  <Typography.Text className="text-[11px] uppercase tracking-[0.08em] text-text-muted">
                    {t('option:notesSearch.inspectorTasksHeading', { defaultValue: 'Note tasks' })}
                  </Typography.Text>
                  <span className="text-[11px] text-text-muted">{noteTasks.length}</span>
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {onReconcileTasks && (
                    <Button
                      size="small"
                      loading={tasksReconciling}
                      onClick={onReconcileTasks}
                      data-testid="notes-inspector-reconcile-tasks"
                    >
                      {t('option:notesSearch.taskReconcileNow', { defaultValue: 'Reconcile now' })}
                    </Button>
                  )}
                  {onOpenTasksWorkspace && (
                    <Button
                      size="small"
                      onClick={onOpenTasksWorkspace}
                      data-testid="notes-inspector-open-tasks"
                    >
                      {t('option:notesSearch.openAllTasksAction', { defaultValue: 'Open all tasks' })}
                    </Button>
                  )}
                </div>
              </div>
            ) : null
          }
          filesContent={attachmentsSlot}
          sourcesContent={
            sourceHistory || onRestoreSourceHistory ? (
              <div className="rounded-lg border border-border bg-surface2 p-3" data-testid="notes-inspector-sources">
                <KnowledgeNoteHistory note={sourceHistory} />
                {onRestoreSourceHistory && (
                  <Button
                    size="small"
                    className="mt-2"
                    onClick={onRestoreSourceHistory}
                    disabled={saving || editorDisabled}
                  >
                    {t('option:notesSearch.restoreSourceHistory', { defaultValue: 'Restore retained source history' })}
                  </Button>
                )}
              </div>
            ) : null
          }
        />
      </div>
      <NotesConflictDiffModal
        open={conflictDiffOpen}
        noteId={selectedId}
        localTitle={title}
        localContent={content}
        busy={Boolean(saveIssue?.busy)}
        onClose={() => setConflictDiffOpen(false)}
        onKeepMine={() => {
          void keepMyVersion()
        }}
        onTakeTheirs={() => {
          void takeTheirVersion()
        }}
      />
    </section>
  )
}

export default React.memo(NotesEditorPane)
