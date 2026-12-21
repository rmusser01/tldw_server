import React from 'react'
import { flushSync } from 'react-dom'
import { Input, Typography, Button } from 'antd'
import type { InputRef } from 'antd'
import {
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'
import { uploadNoteAttachment } from '@/services/notes-attachments'
import { bgRequest } from '@/services/background-proxy'
import {
  deleteManualNoteLink,
  emptyNotesTrash as emptyNotesTrashApi,
  fetchGraphHubNoteId,
  purgeDeletedNote as purgeDeletedNoteApi,
  searchNotesByTitle
} from '@/services/notes-workspace'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useServerOnline } from '@/hooks/useServerOnline'
import { useDebounce } from '@/hooks/useDebounce'
import { useConfirmDanger, type ConfirmDangerOptions } from '@/components/Common/confirm-danger'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router-dom'
import { useDemoMode } from '@/context/demo-mode'
import { useServerCapabilities } from '@/hooks/useServerCapabilities'
import { tldwClient } from '@/services/tldw/TldwApiClient'
import { tldwAuth } from '@/services/tldw/TldwAuth'
import { useAntdMessage } from '@/hooks/useAntdMessage'
import { describeNotesAttachmentUploadFailures, describeUndoRequestError, formatServerRequestErrorToast, UndoOutcomeError } from '@/utils/server-error-message'
import { useAntdModal } from '@/hooks/useAntdModal'
import { useUndoNotification } from '@/hooks/useUndoNotification'
import { useStoreMessageOption, type Message as ChatMessage } from "@/store/option"
import { decodeChatErrorPayload } from "@/utils/chat-error-message"
import { useTutorialStore } from "@/store/tutorials"
import { UNAVAILABLE_STATE_LABEL, getDesignSystemState } from "@/design-system"
import { useSelectServerChat } from "@/hooks/chat/useSelectServerChat"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { captureChatDraftSource, confirmTemporaryChatDiscard } from "@/hooks/chat/chat-draft-transition"
import { requestSettingsNavigation } from "@/utils/settings-return"
import { useSelectedAssistant } from "@/hooks/useSelectedAssistant"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { loadServicePromptSnapshot, type ServicePromptSnapshot } from "@/services/service-prompts"
import { watchServerChatLoadAuthority } from "@/services/server-chat-load-authority"
import { fetchAllServerChatMessages, mapServerChatMessagesToPlaygroundMessages, resolveServerChatAssistantIdentity } from "@/hooks/chat/useServerChatLoader"
import { serverChatActivePath } from "@/utils/newest-leaf-path"
import NotesEditorPane from "@/components/Notes/NotesEditorPane"
import { NotesAttachmentDialog } from "@/components/Notes/NotesAttachmentDialog"
import { useNotesAttachments } from "@/components/Notes/hooks/useNotesAttachments"
import NotesGraphWorkspace, { type NotesGraphPersistedState } from "@/components/Notes/NotesGraphWorkspace"
import NotesTasksWorkspace from "@/components/Notes/NotesTasksWorkspace"
import NotesAttachmentsPanel from "@/components/Notes/NotesAttachmentsPanel"
import {
  draftTitleFromText,
  getPastedImageFiles,
  makeUploadPlaceholder,
  remapCaretAfterEdit,
  replacePlaceholder,
  replacePlaceholderInHtml,
  screenshotFileName
} from "@/components/Notes/notes-image-paste"
import NotesStudioCreateModal from "@/components/Notes/NotesStudioCreateModal"
import { promptBulkAddTags } from "@/components/Notes/NotesBulkAddTagsPrompt"
import NotesSidebar from "@/components/Notes/NotesSidebar"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { createNotesGraphAuthorityScope, useNotesGraphAuthorityScope } from "@/components/Notes/hooks/useNotesGraphAuthorityScope"
import { useNotesFormattingKeyDown } from "@/components/Notes/hooks/useNotesFormattingKeys"
import { useNotesSlashMenu } from "@/components/Notes/hooks/useNotesSlashMenu"
import { useNotesSelectionReport, type NotesSelectionListener } from "@/components/Notes/hooks/useNotesSelectionReport"
import {
  useNotesKeywords,
  useNotesListManagement,
  useNotesEditorState,
  useNotesExport,
  useNotesImport,
  useNotesWikilinks,
  useNotesWikilinkRename,
  type NoteRenamedEvent,
} from "@/components/Notes/hooks"
import type { NotesLeaveGuardState, NotesOwnedRequestOptions } from "@/components/Notes/hooks/useNotesEditorState"
import { deriveSingleUserApiKeyCredentialScope } from '@/services/chat-surface-scope'
import type { NoteListItem } from "@/components/Notes/notes-manager-types"
import { parseWikilinkHref } from "@/components/Notes/wikilinks"
import { clearSetting, getSetting } from "@/services/settings/registry"
import { useFlashcardsGenerateTransfer, useStudyPackTransfer } from "@/hooks/useFlashcardsGenerateTransfer"
import { FlashcardsHandoffError } from "@/services/tldw/flashcards-generate-handoff"
import { createServicePromptScopeChangedError, isRequestConfigScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { buildSourcesNewPath, DOCUMENT_WORKSPACE_PATH } from "@/routes/route-paths"
import { deriveNoteStudio, getNoteStudioState, regenerateNoteStudio, updateNoteStudioDiagrams } from "@/services/notes-studio"
import { reconcileNoteTasks } from "@/services/notes-tasks"
import { useMobile } from "@/hooks/useMediaQuery"
import {
  LAST_NOTE_ID_SETTING,
} from "@/services/settings/ui-settings"

import type {
  NotesAssistAction,
  MarkdownToolbarAction,
  NotesInputMode,
  NotesTocEntry,
  KeywordPickerSortMode,
} from './notes-manager-types'
import type {
  NoteStudioState,
  NotesStudioDiagramType,
  NotesStudioHandwritingMode,
  NotesStudioPaperSize,
  NotesStudioTemplateType,
} from './notes-studio-types'
import { getDefaultStudioPaperSizeFromLocale } from './export-utils'
import {
  normalizeConversationId,
  toConversationLabel,
  formatSourceNodeLabel,
  normalizeGraphNoteId,
  getNotesGraphEdgeLabel,
  parseSourceNodeId,
  NOTES_LIST_REGION_ID,
  NOTES_EDITOR_REGION_ID,
  NOTES_SHORTCUTS_SUMMARY_ID,
  NOTE_TEMPLATES,
  toNoteVersion,
  extractKeywords,
  normalizeTagList,
  mergeTagLists,
  tagSetsMatch,
  toKeywordSyncWarning,
  markdownToWysiwygHtml,
  richEditKeepsMarkdown,
  wysiwygHtmlToMarkdown,
  getEditableSelectionBlock,
  getEditableCaretOffset,
  setEditableCaretOffset,
  isHeadingElement,
  unwrapListsFromBlocks,
  formatMarkdownLines,
  makeEditableChecklist,
  removeEditableTaskControls,
  continueEditableChecklist,
  syncEditableCheckboxes,
  revealTextareaOffset,
  extractMarkdownHeadings,
  LARGE_NOTES_PAGINATION_THRESHOLD,
  TRASH_LOOKUP_PAGE_SIZE,
  TRASH_LOOKUP_MAX_PAGES,
  sortNotesByPinnedIds,
  promptModal,
  hasNotesGraphActiveNotes,
  resolveNotesGraphFocusNoteId,
  toAttachmentMarkdown,
} from './notes-manager-utils'
import { collectConversationIdsToResolve } from './notes-conversation-labels'
import { useNotesConversationLabels } from './hooks/useNotesConversationLabels'
import { useNotesBulkRun } from './hooks/useNotesBulkRun'
import { showNoteRestoredToast } from './notes-restore-toast'
import { isEditableTarget } from "@/utils/editable-target"
import { useConnectionsMemory } from './notes-connections'
import { useNotesKeyboardNavigation } from "@/components/Notes/hooks/useNotesKeyboardNavigation"
import { useRevealFirstSearchHit } from "@/components/Notes/hooks/useRevealFirstSearchHit"
import { revealNotesListAndFocusSearch } from "@/components/Notes/hooks/useNotesOffCanvasList"
import { focusActiveNotesListRow } from "@/components/Notes/notes-list-keyboard"
import { buildNotesTimelineSections } from "@/components/Notes/notes-timeline"
import { isNotesServerUnavailableError } from "@/components/Notes/notes-list-error"
import { buildMovedToTrashMessage, findNoteTitleForConfirm } from "@/components/Notes/notes-trash"
import { InlineUndoBanner, useInlineUndo } from "@/components/Common/InlineUndo"
import NotesTrashGuidance from "@/components/Notes/NotesTrashGuidance"
import { useLatchedFlag } from "./hooks/useLatchedFlag"

const LazyNotesManagerOverlays = React.lazy(() => import("./NotesManagerOverlays"))

// Display-only failure bubbles are not unsaved conversation work.
const hasUnsavedChatWork = (row: ChatMessage): boolean => {
  if (row.serverMessageId || row.messageType === "character:greeting" || row.messageType === "greeting") return false
  const hasImages = row.images?.some(image => Boolean(image?.trim()))
  if (hasImages) return true
  return Boolean(row.message?.trim() &&
    !(row.isBot && (!row.role || row.role === "assistant") && decodeChatErrorPayload(row.message)))
}

/** What bulk "Add tags" changed on one note, so Undo can put it back. */
type BulkTagUndoSnapshot = {
  noteId: string
  label: string
  previousTags: string[]
  appliedTags: string[]
  appliedVersion: number
}

type NotePath = `/api/v1/notes/${string}`

const notePath = (noteId: string): NotePath => `/api/v1/notes/${encodeURIComponent(noteId)}`

// The app routes a Preview link opens in-app: the path, then the end or ?, # or /.
const PREVIEW_APP_ROUTES = [DOCUMENT_WORKSPACE_PATH, '/notes']
const isPreviewAppRoute = (href: string) =>
  PREVIEW_APP_ROUTES.some((route) => href.startsWith(route) && /^(?:[/?#]|$)/.test(href.slice(route.length)))

const fetchNote = (noteId: string, ownedRequest: NotesOwnedRequestOptions) =>
  bgRequest<unknown>({ ...ownedRequest, path: notePath(noteId), method: 'GET' })

/**
 * Replace a note's tags, guarded by its version (the server returns 409 on mismatch).
 * PUT, not PATCH: owner-checked requests may only PUT a note, and only the PUT
 * route checks the expected user.
 */
const putNoteTags = (noteId: string, expectedVersion: number, tags: string[], ownedRequest: NotesOwnedRequestOptions) =>
  bgRequest<unknown>({
    ...ownedRequest,
    path: notePath(noteId),
    method: 'PUT',
    headers: {
      ...ownedRequest.headers,
      'Content-Type': 'application/json',
      'expected-version': String(expectedVersion)
    },
    body: { keywords: tags }
  })

/** Restore a trashed note, guarded by its deleted version. */
const postNoteRestore = (noteId: string, expectedVersion: number, ownedRequest: NotesOwnedRequestOptions) =>
  bgRequest<{ id?: string | number } | null>({
    ...ownedRequest,
    path: `${notePath(noteId)}/restore?expected_version=${encodeURIComponent(String(expectedVersion))}`,
    method: 'POST'
  })

const toBulkNoteLabel = (note: { id: string | number; title?: string }) =>
  String(note.title || '').trim() || `Note ${String(note.id)}`

const formatBulkNoteLabels = (labels: readonly string[]) => {
  const shown = labels.slice(0, 3).map((label) => `"${label}"`).join(', ')
  return labels.length > 3 ? `${shown} and ${labels.length - 3} more` : shown
}

const formatNoteCount = (count: number) => `${count} note${count === 1 ? '' : 's'}`

const formatTagSummary = (tags: readonly string[]) =>
  tags.length > 3 ? `${tags.slice(0, 3).join(', ')} +${tags.length - 3} more` : tags.join(', ')

const hasInlineKeywords = (note: unknown) => {
  const record = (note ?? {}) as { keywords?: unknown; metadata?: { keywords?: unknown } }
  return Array.isArray(record.keywords) || Array.isArray(record.metadata?.keywords)
}

type NotesManagerPageProps = {
  sourceNoteId?: string | null
  /**
   * Router-aware guard that holds in-app navigation while unsaved edits are
   * flushed (NS-01). The route supplies it (RouteLeaveGuard) so the page stays
   * independent of the router; without it only the unmount backstop applies.
   */
  LeaveGuard?: React.ComponentType<NotesLeaveGuardState>
  /** Told which note is open, so the route can keep its address in step (XP-05). */
  onNoteSelectionChange?: NotesSelectionListener
  /** Set once per navigation that asks for a new note (/notes?new=<value>, ⌘K "New note", XP-06). */
  newNoteRequestKey?: string | null
  /** The new-note request was handled; `started` is false when no draft was started. */
  onNewNoteRequestHandled?: (started: boolean) => void
  /** Deep-linked view mode from the route, e.g. /notes?view=tasks (ADR-142). */
  initialViewMode?: 'tasks' | null
  /** Keep the route's ?view= parameter synchronized with the Tasks scope. */
  onViewModeChange?: (viewMode: string) => void
}

const NotesManagerPage: React.FC<NotesManagerPageProps> = ({
  sourceNoteId = null,
  LeaveGuard,
  onNoteSelectionChange,
  newNoteRequestKey = null,
  onNewNoteRequestHandled,
  initialViewMode = null,
  onViewModeChange,
}) => {
  const transferFlashcards = useFlashcardsGenerateTransfer()
  const transferStudyPack = useStudyPackTransfer()
  const { t } = useTranslation(['option', 'common'])
  const isOnline = useServerOnline()
  const isMobileViewport = useMobile()
  const { demoEnabled } = useDemoMode()
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const { capabilities, loading: capsLoading } = useServerCapabilities()
  const {
    config: canonicalConnectionConfig,
    loading: canonicalConnectionLoading,
    authorityLoading: canonicalAuthorityLoading,
  } = useCanonicalConnectionConfig()
  const notesGraphAuthorityScope = useNotesGraphAuthorityScope({
    config: canonicalConnectionConfig,
    loading: canonicalAuthorityLoading ?? canonicalConnectionLoading,
    preserveScopeOnCookieResume: true,
  })
  const saveUnavailable = !notesGraphAuthorityScope || !canonicalConnectionConfig
  const message = useAntdMessage()
  const reportNotesRequestError = React.useCallback((error: unknown, key: string, defaultValue: string) => {
    const summary = t(key, { defaultValue })
    message.error(formatServerRequestErrorToast(error, summary, t))
  }, [message, t])
  const reportNotesTransferError = React.useCallback((error: unknown, key: string, summary: string) => {
    if (error instanceof Error && error.name === "AbortError") return
    if (error instanceof FlashcardsHandoffError) {
      message.error(error.message)
    } else {
      reportNotesRequestError(error, key, summary)
    }
  }, [message, reportNotesRequestError])
  const modal = useAntdModal()
  const { showUndoNotification } = useUndoNotification()
  const bulkRun = useNotesBulkRun(notesGraphAuthorityScope)
  // One inline Undo for single and bulk Move to Trash (XP-17, AX-06; #3101).
  const notesUndo = useInlineUndo()
  const showNotesUndo = notesUndo.show
  const dismissNotesUndo = notesUndo.dismiss
  const currentNotesUndo = notesUndo.current
  // The notes the shown bulk-delete offer puts back, so a Retry adds to it.
  const bulkDeleteUndoRef = React.useRef<{ key: string; notes: NoteListItem[] } | null>(null)
  // Another account's deleted notes are not this account's to restore.
  React.useEffect(() => {
    dismissNotesUndo()
  }, [dismissNotesUndo, notesGraphAuthorityScope])
  const rawConfirmDanger = useConfirmDanger()
  const confirmDanger = React.useCallback((options: ConfirmDangerOptions) => {
    useTutorialStore.getState().endTutorial()
    return rawConfirmDanger(options)
  }, [rawConfirmDanger])
  const selectServerChat = useSelectServerChat()
  const captureSelectionFence = useHistorySelectionContext()?.fence
  const [, setSelectedAssistant] = useSelectedAssistant()

  const capabilityDisabled = !capsLoading && capabilities && !capabilities.hasNotes
  const editorDisabled = Boolean(capabilityDisabled)

  const [mobileSidebarOpen, setMobileSidebarOpen] = React.useState(false)
  const [shortcutHelpOpen, setShortcutHelpOpen] = React.useState(false)
  const [sidebarCollapsed, setSidebarCollapsed] = React.useState(false)
  const desktopSidebarCollapsedRef = React.useRef(false)
  const wasMobileViewportRef = React.useRef(isMobileViewport)
  const searchInputRef = React.useRef<InputRef | null>(null)

  // ---- Notebook keyword tokens (needed before list hook) ----
  // We compute this after list hook provides selectedNotebook

  // ---- List hook ----
  // We need keywordTokens from keyword hook, but keyword hook needs listMode from list hook.
  // Solution: manage keywordTokens at this level.

  // Temporary: we need to break the circular dep by keeping keywordTokens here
  const [keywordTokensLocal, setKeywordTokensLocal] = React.useState<string[]>([])

  // Placeholder for notebookKeywordTokens (computed after list hook)
  const notebookKeywordTokensRef = React.useRef<string[]>([])

  // Refs for editor state setters needed by keyword hook (editor hook initialized later)
  const setIsDirtyRef = React.useRef<React.Dispatch<React.SetStateAction<boolean>>>(() => {})
  const setSaveIndicatorRef = React.useRef<(state: any) => void>(() => {})
  const setMonitoringNoticeRef = React.useRef<(notice: any) => void>(() => {})
  const markGeneratedEditRef = React.useRef<(action: NotesAssistAction) => void>(() => {})
  // The rename offer hook is initialized after the editor hook that reports renames.
  const noteRenamedRef = React.useRef<(event: NoteRenamedEvent) => void>(() => {})

  const list = useNotesListManagement({
    authorityScope: notesGraphAuthorityScope,
    isOnline,
    message,
    confirmDanger,
    queryClient,
    t,
    keywordTokens: keywordTokensLocal,
    setKeywordTokens: setKeywordTokensLocal,
    notebookKeywordTokens: notebookKeywordTokensRef.current,
  })

  // Compute notebook keyword tokens from list hook's selectedNotebook
  const notebookKeywordTokens = React.useMemo(
    () =>
      list.selectedNotebook == null
        ? []
        : list.selectedNotebook.keywords
            .map((keyword) => String(keyword || '').trim().toLowerCase())
            .filter((keyword) => keyword.length > 0),
    [list.selectedNotebook]
  )
  notebookKeywordTokensRef.current = notebookKeywordTokens

  // ---- Keyword hook ----
  const kw = useNotesKeywords({
    isOnline,
    listMode: list.listMode,
    message,
    confirmDanger,
    restoreFocusAfterOverlayClose: (target) => {
      if (!target) return
      window.requestAnimationFrame(() => {
        if (target.isConnected) target.focus()
      })
    },
    notebookKeywordTokens,
    queryClient,
    t,
    setPage: list.setPage,
    setIsDirty: (val) => setIsDirtyRef.current(val),
    setSaveIndicator: (val) => setSaveIndicatorRef.current(val),
    setMonitoringNotice: (val) => setMonitoringNoticeRef.current(val),
    markGeneratedEdit: (val) => markGeneratedEditRef.current(val),
  })

  // Sync keywordTokens between kw hook and local state
  React.useEffect(() => {
    setKeywordTokensLocal(kw.keywordTokens)
  }, [kw.keywordTokens])

  // ---- Editor hook (use actual deps now that list and kw are available) ----
  const ed = useNotesEditorState({
    connectionConfig: canonicalConnectionConfig,
    authorityScope: notesGraphAuthorityScope,
    isOnline,
    isMobileViewport,
    message,
    confirmDanger,
    queryClient,
    t,
    listMode: list.listMode,
    setListMode: list.setListMode,
    data: list.data,
    refetch: list.refetch,
    setPage: list.setPage,
    setQuery: list.setQuery,
    setQueryInput: list.setQueryInput,
    setKeywordTokens: kw.setKeywordTokens,
    setSelectedNotebookId: list.setSelectedNotebookId,
    setMobileSidebarOpen,
    editorKeywords: kw.editorKeywords,
    setEditorKeywords: kw.setEditorKeywords,
    knownKeywords: kw.allKeywords,
    keywordSuggestionReturnFocusRef: kw.keywordSuggestionReturnFocusRef,
    setKeywordSuggestionOptions: kw.setKeywordSuggestionOptions,
    setKeywordSuggestionSelection: kw.setKeywordSuggestionSelection,
    editorDisabled,
    onNoteRenamed: (event) => noteRenamedRef.current(event),
    // The draft stays queued and still syncs; it just doesn't replace what the address asked for.
    skipInitialDraftRestore: sourceNoteId != null || Boolean(newNoteRequestKey),
  })
  const [hasActiveDraft, setHasActiveDraft] = React.useState(false)
  // A draft in progress, even an empty one, is not replaced by the last opened note.
  useNotesSelectionReport(onNoteSelectionChange, { selectedId: ed.selectedId, title: ed.title, authorityScope: notesGraphAuthorityScope, hasDraft: ed.isDirty || hasActiveDraft })
  const [preparingDraft, setPreparingDraft] = React.useState(false)
  const preparingDraftRef = React.useRef<ReturnType<typeof ed.captureNoteMutation> | null>(null)
  const retireDraftTransition = React.useCallback(() => {
    preparingDraftRef.current = null
    setPreparingDraft(false)
  }, [])
  const resetEditorToEmptyState = React.useCallback(() => {
    retireDraftTransition()
    setHasActiveDraft(false)
    ed.resetEditor()
  }, [ed.resetEditor, retireDraftTransition])
  const selectedAuthorityEvidenceRef = React.useRef<{
    noteId: string
    authorityScope: string
  } | null>(null)
  const renderedSelectedIdRef = React.useRef<string | null>(null)
  const renderedSelectedId =
    ed.selectedId == null ? null : String(ed.selectedId)
  if (renderedSelectedIdRef.current !== renderedSelectedId) {
    renderedSelectedIdRef.current = renderedSelectedId
    selectedAuthorityEvidenceRef.current =
      renderedSelectedId && notesGraphAuthorityScope
        ? {
            noteId: renderedSelectedId,
            authorityScope: notesGraphAuthorityScope
          }
        : null
  }
  const authoritySelectedId =
    notesGraphAuthorityScope &&
    selectedAuthorityEvidenceRef.current?.authorityScope ===
      notesGraphAuthorityScope &&
    selectedAuthorityEvidenceRef.current.noteId === renderedSelectedId
      ? ed.selectedId
      : null
  const previousAuthorityScopeRef = React.useRef<string | null>(null)
  React.useLayoutEffect(() => {
    const previousAuthority = previousAuthorityScopeRef.current
    previousAuthorityScopeRef.current = notesGraphAuthorityScope
    if (!previousAuthority || previousAuthority === notesGraphAuthorityScope) {
      return
    }
    selectedAuthorityEvidenceRef.current = null
    resetEditorToEmptyState()
  }, [notesGraphAuthorityScope, resetEditorToEmptyState])
  React.useEffect(() => {
    const resetOnLogout = (event: Event) => {
      retireDraftTransition()
      if ((event as CustomEvent).detail?.kind !== 'logout') return
      selectedAuthorityEvidenceRef.current = null
      previousAuthorityScopeRef.current = null
      resetEditorToEmptyState()
    }
    const retireOnConfigChange = (event: Event) => {
      const detail = (event as CustomEvent<{ authorityChanged?: boolean; refreshSessionInvalidated?: boolean }>).detail
      if (detail?.authorityChanged !== false || detail.refreshSessionInvalidated) retireDraftTransition()
    }
    window.addEventListener('tldw:auth-principal-changed', resetOnLogout)
    window.addEventListener('tldw:config-updated', retireOnConfigChange)
    return () => {
      retireDraftTransition()
      window.removeEventListener('tldw:auth-principal-changed', resetOnLogout)
      window.removeEventListener('tldw:config-updated', retireOnConfigChange)
    }
  }, [resetEditorToEmptyState, retireDraftTransition])
  const startDraftSession = React.useCallback(() => {
    setHasActiveDraft(true)
    ed.resetEditor({ startNewDraft: true })
  }, [ed.resetEditor])
  const focusSearchInput = React.useCallback(() => {
    revealNotesListAndFocusSearch({ isMobileViewport, mobileSidebarOpen, sidebarCollapsed, setMobileSidebarOpen, setSidebarCollapsed, focusSearch: () => searchInputRef.current?.focus() })
  }, [isMobileViewport, mobileSidebarOpen, sidebarCollapsed])

  React.useEffect(() => {
    if (ed.selectedId != null) {
      setHasActiveDraft(false)
    }
  }, [ed.selectedId])

  const [notesStudioCreateOpen, setNotesStudioCreateOpen] = React.useState(false)
  const [notesStudioCreateLoading, setNotesStudioCreateLoading] = React.useState(false)
  const [notesStudioMarkdownOnlyNoticeOpen, setNotesStudioMarkdownOnlyNoticeOpen] = React.useState(false)
  const [notesStudioExcerptText, setNotesStudioExcerptText] = React.useState('')
  const [notesStudioSelectedExcerpt, setNotesStudioSelectedExcerpt] = React.useState('')
  const [notesStudioSourceScope, setNotesStudioSourceScope] = React.useState<'selection' | 'full'>('selection')
  const [notesStudioTemplateType, setNotesStudioTemplateType] =
    React.useState<NotesStudioTemplateType>('lined')
  const [notesStudioHandwritingMode, setNotesStudioHandwritingMode] =
    React.useState<NotesStudioHandwritingMode>('accented')
  const [selectedStudioState, setSelectedStudioState] = React.useState<NoteStudioState | null>(null)
  const [notesStudioRegenerating, setNotesStudioRegenerating] = React.useState(false)
  const [notesStudioDiagramGenerating, setNotesStudioDiagramGenerating] = React.useState(false)
  const [tasksReconciling, setTasksReconciling] = React.useState(false)
  const [manualLinkSearchQuery, setManualLinkSearchQuery] = React.useState('')
  const debouncedManualLinkSearchQuery = useDebounce(manualLinkSearchQuery.trim(), 200)
  const graphPersistedStateRef = React.useRef<NotesGraphPersistedState | null>(null)
  const defaultStudioPaperSize = React.useMemo(
    () => getDefaultStudioPaperSizeFromLocale(typeof navigator !== 'undefined' ? navigator.language : ''),
    []
  )
  const [selectedStudioPaperSize, setSelectedStudioPaperSize] =
    React.useState<NotesStudioPaperSize>(defaultStudioPaperSize)

  // Wire the keyword hook's cross-cutting refs now that editor is available
  setIsDirtyRef.current = ed.setIsDirty
  setSaveIndicatorRef.current = ed.setSaveIndicator
  setMonitoringNoticeRef.current = ed.setMonitoringNotice
  markGeneratedEditRef.current = ed.markGeneratedEdit

  // ---- Visible notes (applies pin sorting from editor on top of list data) ----
  const visibleNotes = React.useMemo(() => {
    if (!Array.isArray(list.data)) return []
    if (list.listMode !== 'active') return list.data
    if (list.listViewMode === 'moodboard') return list.data
    return sortNotesByPinnedIds(list.data, ed.pinnedNoteIdSet)
  }, [list.data, list.listMode, list.listViewMode, ed.pinnedNoteIdSet])

  const filteredCount = visibleNotes.length
  const listKeyboard = useNotesKeyboardNavigation({ visibleNotes, selectedId: ed.selectedId, selectNote: ed.handleSelectNote, richEditorRef: ed.richEditorRef, contentTextareaRef: ed.contentTextareaRef, editorRegionId: NOTES_EDITOR_REGION_ID, listMode: list.listMode })
  useRevealFirstSearchHit({ selectedId: ed.selectedId, content: ed.content, query: list.query, textareaRef: ed.contentTextareaRef, enabled: ed.editorInputMode !== 'wysiwyg' && ed.editorMode !== 'preview' })
  // With no note open, the Graph opens on the most-linked note; it waits for
  // that answer rather than focusing a fallback first (R2-LNK-04).
  const graphNeedsHub = Boolean(
    isOnline &&
    notesGraphAuthorityScope &&
    list.listMode === 'active' &&
    list.listViewMode === 'graph' &&
    !normalizeGraphNoteId(authoritySelectedId)
  )
  const graphHub = useQuery({
    queryKey: ['notes-graph-hub', notesGraphAuthorityScope],
    enabled: graphNeedsHub,
    retry: false,
    refetchOnWindowFocus: false,
    staleTime: 60_000,
    queryFn: fetchGraphHubNoteId
  })
  const graphHubSettled = !graphNeedsHub || graphHub.isFetched
  const graphInitialFocusNoteId = React.useMemo(
    () =>
      graphHubSettled
        ? resolveNotesGraphFocusNoteId(
            authoritySelectedId,
            ed.recentNotes,
            visibleNotes,
            graphNeedsHub ? graphHub.data ?? null : null
          )
        : null,
    [authoritySelectedId, ed.recentNotes, graphHub.data, graphHubSettled, graphNeedsHub, visibleNotes]
  )
  const hasActiveNotes =
    list.listMode === 'active' &&
    hasNotesGraphActiveNotes(authoritySelectedId, list.total, visibleNotes)
  const orderedVisibleNoteIds = React.useMemo(
    () => visibleNotes.map((note) => String(note.id)),
    [visibleNotes]
  )

  const selectedStudioSummaryNoteId = ed.selectedStudioSummary?.note_id ?? null
  const currentNoteStudioSummary =
    ed.selectedId != null &&
    selectedStudioSummaryNoteId != null &&
    String(selectedStudioSummaryNoteId) === String(ed.selectedId)
      ? ed.selectedStudioSummary
      : null

  React.useEffect(() => {
    if (ed.selectedId == null || !currentNoteStudioSummary?.note_id) {
      setSelectedStudioState(null)
      return
    }

    let cancelled = false
    void getNoteStudioState(String(ed.selectedId))
      .then((studioState) => {
        if (cancelled) return
        setSelectedStudioState(studioState)
        ed.setEditorMode('preview')
      })
      .catch(() => {
        if (cancelled) return
        setSelectedStudioState(null)
      })

    return () => {
      cancelled = true
    }
  }, [currentNoteStudioSummary?.note_id, ed.selectedId])

  const effectiveStudioState = React.useMemo(() => {
    if (!selectedStudioState || ed.selectedId == null) return null
    if (String(selectedStudioState.note.id) !== String(ed.selectedId)) {
      return null
    }
    if (String(ed.content || '') === String(selectedStudioState.note.content || '')) {
      return selectedStudioState
    }
    return {
      ...selectedStudioState,
      is_stale: true,
      stale_reason: selectedStudioState.stale_reason || 'companion_content_hash_mismatch'
    }
  }, [ed.content, ed.selectedId, selectedStudioState])

  React.useEffect(() => {
    setNotesStudioMarkdownOnlyNoticeOpen(false)
    setSelectedStudioPaperSize(defaultStudioPaperSize)
  }, [defaultStudioPaperSize, ed.selectedId])

  // ---- Note graph neighbors ----
  const noteNeighborsOwner = JSON.stringify([notesGraphAuthorityScope, authoritySelectedId])
  const noteNeighborsOwnerRef = React.useRef(noteNeighborsOwner)
  noteNeighborsOwnerRef.current = noteNeighborsOwner
  const [neighborsIntent, setNeighborsIntent] = React.useState({ owner: noteNeighborsOwner, requested: false })
  if (neighborsIntent.owner !== noteNeighborsOwner) {
    setNeighborsIntent({ owner: noteNeighborsOwner, requested: false })
  }
  const noteNeighborsRequested = neighborsIntent.owner === noteNeighborsOwner && neighborsIntent.requested
  // The route needs an account permission (notes graph read), so one 403 answers
  // for every note of the account: remember it per scope, not per note.
  const [neighborsDeniedScope, setNeighborsDeniedScope] = React.useState<string | null>(null)
  const neighborsDenied = notesGraphAuthorityScope != null && neighborsDeniedScope === notesGraphAuthorityScope
  const connectionsMemory = useConnectionsMemory()
  const {
    data: requestedNoteNeighborsData,
    error: noteNeighborsFailure,
    isLoading: noteNeighborsLoading,
    isError: noteNeighborsError,
    isSuccess: noteNeighborsSuccess,
    refetch: refetchNoteNeighbors
  } = useQuery({
    queryKey: [
      'note-graph-neighbors',
      notesGraphAuthorityScope,
      authoritySelectedId,
      ed.graphMutationTick
    ],
    enabled:
      isOnline &&
      noteNeighborsRequested &&
      !neighborsDenied &&
      notesGraphAuthorityScope != null &&
      authoritySelectedId != null,
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
    refetchOnMount: false,
    // Passing the signal lets React Query abort the request of a note the user left.
    queryFn: async ({ signal }) => {
      const noteId = encodeURIComponent(String(authoritySelectedId))
      const requestScope = notesGraphAuthorityScope
      try {
        const graph = await bgRequest<any>({
          path: `/api/v1/notes/${noteId}/neighbors?edge_types=manual,wikilink,backlink,source_membership&max_nodes=80&max_edges=200` as any,
          method: 'GET' as any,
          abortSignal: signal
        })
        return noteNeighborsOwnerRef.current === noteNeighborsOwner ? graph : null
      } catch (error) {
        if (!signal.aborted && Number((error as { status?: number } | null)?.status) === 403) {
          setNeighborsDeniedScope(requestScope)
        }
        throw error
      }
    }
  })
  // A denied account shows no graph, not even one cached before the 403 arrived.
  const noteNeighborsData =
    noteNeighborsRequested && noteNeighborsSuccess && !neighborsDenied ? requestedNoteNeighborsData : null
  const noteNeighborsUnavailable =
    neighborsDenied || Number((noteNeighborsFailure as { status?: number } | null)?.status) === 403
  // Only the user asks again: forgetting the denial re-enables the query, which then fetches once.
  const recheckNeighborsAccess = React.useCallback(() => {
    if (neighborsDenied) setNeighborsDeniedScope(null)
    else void refetchNoteNeighbors()
  }, [neighborsDenied, refetchNoteNeighbors])
  const noteNeighborsState = noteNeighborsError ? 'error'
    : noteNeighborsLoading ? 'loading'
    : noteNeighborsSuccess && noteNeighborsData != null ? 'success'
    : 'not_loaded'

  const unavailableStateLabel =
    getDesignSystemState('unavailable')?.label ?? UNAVAILABLE_STATE_LABEL

  const noteRelations = React.useMemo(() => {
    const selectedNormalized = normalizeGraphNoteId(ed.selectedId)
    const nodes = Array.isArray(noteNeighborsData?.nodes) ? noteNeighborsData.nodes : []
    const edges = Array.isArray(noteNeighborsData?.edges) ? noteNeighborsData.edges : []

    const noteNodeMap = new Map<
      string,
      { id: string; title: string; available: boolean; unavailableReason: string | null }
    >()
    const sourceNodeMap = new Map<string, { id: string; label: string }>()
    for (const node of nodes) {
      const nodeType = String(node?.type || '')
      if (!nodeType || nodeType === 'note') {
        const normalizedId = normalizeGraphNoteId(node?.id)
        if (!normalizedId) continue
        const deleted = Boolean(node?.deleted)
        noteNodeMap.set(normalizedId, {
          id: normalizedId,
          title: String(node?.label || node?.title || `Note ${normalizedId}`),
          available: !deleted,
          unavailableReason: deleted
            ? t('option:notesSearch.linkedNoteDeleted', { defaultValue: unavailableStateLabel })
            : null
        })
        continue
      }
      if (nodeType === 'source') {
        const sourceId = String(node?.id || '').trim()
        if (!sourceId) continue
        sourceNodeMap.set(sourceId, {
          id: sourceId,
          label: formatSourceNodeLabel(sourceId, String(node?.label || sourceId))
        })
      }
    }

    const sourceIds = new Set<string>()
    const relatedById = new Map<
      string,
      { id: string; title: string; relationLabel: string; available: boolean; unavailableReason: string | null }
    >()
    const backlinksById = new Map<
      string,
      { id: string; title: string; relationLabel: string; available: boolean; unavailableReason: string | null }
    >()
    const manualLinkByEdgeId = new Map<
      string,
      {
        edgeId: string
        noteId: string
        title: string
        directed: boolean
        outgoing: boolean
        relationLabel: string
        available: boolean
        unavailableReason: string | null
      }
    >()

    const buildNoteRelation = (id: string, relationLabel: string) => {
      const node = noteNodeMap.get(id)
      return {
        id,
        title: node?.title || t('option:notesSearch.unavailableLinkedNoteTitle', {
          defaultValue: 'Unavailable note'
        }),
        relationLabel,
        available: node?.available ?? false,
        unavailableReason: node?.unavailableReason || (
          node
            ? null
            : t('option:notesSearch.linkedNoteUnavailable', {
                defaultValue: unavailableStateLabel
              })
        )
      }
    }

    const upsertRelation = (
      map: Map<string, ReturnType<typeof buildNoteRelation>>,
      id: string,
      relationLabel: string
    ) => {
      if (!id || id === selectedNormalized) return
      const existing = map.get(id)
      if (existing) return
      map.set(id, buildNoteRelation(id, relationLabel))
    }

    for (const edge of edges) {
      const source = normalizeGraphNoteId(edge?.source)
      const target = normalizeGraphNoteId(edge?.target)
      if (!source || !target || source === target) continue

      const type = String(edge?.type || '').toLowerCase()
      const directed = Boolean(edge?.directed)
      if (type === 'source_membership') {
        if (source === selectedNormalized && sourceNodeMap.has(target)) {
          sourceIds.add(target)
        }
        if (target === selectedNormalized && sourceNodeMap.has(source)) {
          sourceIds.add(source)
        }
        continue
      }
      if (type === 'tag_membership') {
        continue
      }

      const touchesSelected = source === selectedNormalized || target === selectedNormalized
      if (!touchesSelected) continue
      const counterpartId = source === selectedNormalized ? target : source
      const relationLabel =
        type === 'wikilink' && target === selectedNormalized
          ? t('option:notesSearch.connectionLabelBacklink', { defaultValue: 'Backlink' })
          : type === 'backlink'
            ? t('option:notesSearch.connectionLabelBacklink', { defaultValue: 'Backlink' })
            : type === 'manual' && directed && target === selectedNormalized
              ? t('option:notesSearch.connectionLabelManualBacklink', { defaultValue: 'Manual backlink' })
              : getNotesGraphEdgeLabel(type)

      // Manual links have their own list (NE-10).
      if (type !== 'manual') upsertRelation(relatedById, counterpartId, relationLabel)

      if (type === 'wikilink' && target === selectedNormalized) {
        upsertRelation(
          backlinksById,
          source,
          t('option:notesSearch.connectionLabelBacklink', { defaultValue: 'Backlink' })
        )
      }
      if (type === 'backlink' && source === selectedNormalized) {
        upsertRelation(
          backlinksById,
          target,
          t('option:notesSearch.connectionLabelBacklink', { defaultValue: 'Backlink' })
        )
      }
      if (type === 'manual') {
        if (!counterpartId) continue
        const edgeId = String(edge?.id || '')
        if (!edgeId) continue
        const relation = buildNoteRelation(counterpartId, relationLabel)
        manualLinkByEdgeId.set(edgeId, {
          edgeId,
          noteId: counterpartId,
          title: relation.title,
          directed,
          outgoing: source === selectedNormalized,
          relationLabel: relation.relationLabel,
          available: relation.available,
          unavailableReason: relation.unavailableReason
        })
      }
    }

    const manualLinkIds = new Set(Array.from(manualLinkByEdgeId.values(), (link) => link.noteId))
    for (const normalizedId of noteNodeMap.keys()) {
      if (normalizedId !== selectedNormalized && !manualLinkIds.has(normalizedId)) {
        upsertRelation(
          relatedById,
          normalizedId,
          t('option:notesSearch.connectionLabelGraphNeighbor', { defaultValue: 'Graph neighbor' })
        )
      }
    }

    const toItems = (
      items: Map<string, ReturnType<typeof buildNoteRelation>>
    ) =>
      Array.from(items.values())
        .sort((a, b) => a.title.localeCompare(b.title))

    const sourceItems = Array.from(sourceIds)
      .map((id) => {
        const sourceNode = sourceNodeMap.get(id)
        if (!sourceNode) return null
        return {
          id: sourceNode.id,
          label: sourceNode.label
        }
      })
      .filter(
        (item): item is { id: string; label: string } => item != null
      )
      .sort((a, b) => a.label.localeCompare(b.label))

    return {
      related: toItems(relatedById),
      backlinks: toItems(backlinksById),
      manualLinks: Array.from(manualLinkByEdgeId.values()).sort((a, b) =>
        a.title.localeCompare(b.title)
      ),
      sources: sourceItems
    }
  }, [noteNeighborsData, ed.selectedId, t, unavailableStateLabel])

  const { data: serverManualLinkCandidates } = useQuery({
    queryKey: ['notes-manual-link-search', notesGraphAuthorityScope, debouncedManualLinkSearchQuery],
    enabled: Boolean(
      isOnline &&
      notesGraphAuthorityScope &&
      debouncedManualLinkSearchQuery.length > 0 &&
      ed.selectedId != null
    ),
    retry: false,
    refetchOnWindowFocus: false,
    staleTime: 30_000,
    queryFn: async () => {
      const rows = await searchNotesByTitle(debouncedManualLinkSearchQuery, 20)
      return rows
        .map((row) => ({
          id: normalizeGraphNoteId(row.id),
          title: row.title
        }))
        .filter((row): row is { id: string; title: string } => Boolean(row.id))
    }
  })

  const manualLinkOptions = React.useMemo(() => {
    const selectedNormalized = normalizeGraphNoteId(ed.selectedId)
    const seen = new Set<string>()
    const options: Array<{ value: string; label: string }> = []
    const append = (id: string, noteTitle: string) => {
      const normalized = normalizeGraphNoteId(id)
      if (!normalized || normalized === selectedNormalized) return
      if (seen.has(normalized)) return
      seen.add(normalized)
      options.push({
        value: normalized,
        label: noteTitle || `Note ${normalized}`
      })
    }
    if (Array.isArray(serverManualLinkCandidates)) {
      for (const item of serverManualLinkCandidates) {
        append(item.id, item.title || `Note ${item.id}`)
      }
    }
    if (Array.isArray(list.data)) {
      for (const item of list.data) {
        append(String(item.id), String(item.title || `Note ${item.id}`))
      }
    }
    for (const item of noteRelations.related) {
      if (item.unavailableReason != null) continue
      append(item.id, item.title)
    }
    for (const item of noteRelations.backlinks) {
      if (item.unavailableReason != null) continue
      append(item.id, item.title)
    }
    return options.sort((a, b) => a.label.localeCompare(b.label))
  }, [list.data, noteRelations.backlinks, noteRelations.related, ed.selectedId, serverManualLinkCandidates])

  // ---- Wikilinks hook ----
  const wikilinkCreateNoteLabel = React.useCallback(
    (linkTitle: string) =>
      t('option:notesSearch.wikilinkCreateNoteTooltip', {
        defaultValue: 'Create note "{{title}}"',
        title: linkTitle
      }),
    [t]
  )
  const wl = useNotesWikilinks({
    isOnline,
    authorityScope: notesGraphAuthorityScope,
    createNoteLabel: wikilinkCreateNoteLabel,
    selectedId: ed.selectedId,
    title: ed.title,
    content: ed.content,
    editorCursorIndex: ed.editorCursorIndex,
    setEditorCursorIndex: ed.setEditorCursorIndex,
    editorDisabled,
    editorMode: ed.editorMode,
    contentTextareaRef: ed.contentTextareaRef,
    resizeEditorTextarea: ed.resizeEditorTextarea,
    setContentDirty: ed.setContentDirty,
    data: list.data,
    noteRelations,
  })

  // ---- Offer to update [[Old title]] links after a rename (#3110) ----
  const wikilinkRename = useNotesWikilinkRename({
    isOnline,
    authorityScope: notesGraphAuthorityScope,
    connectionConfig: canonicalConnectionConfig,
    message,
    t,
    selectedId: ed.selectedId,
    isDirty: ed.isDirty,
    hasQueuedDraft: (noteId) => Boolean(ed.offlineDraftQueue[`note:${noteId}`]),
    reloadSelectedNote: () => (ed.selectedId == null ? undefined : ed.loadDetail(ed.selectedId)),
    onLinksChanged: () => {
      void list.refetch()
      ed.setGraphMutationTick((tick) => tick + 1)
    },
  })
  noteRenamedRef.current = (event) => {
    void wikilinkRename.handleNoteRenamed(event)
  }

  // ---- Export hook ----
  const exp = useNotesExport({
    message,
    confirmDanger,
    t,
    listMode: list.listMode,
    query: list.query,
    effectiveKeywordTokens: list.effectiveKeywordTokens,
    total: list.total,
    filteredCount: filteredCount,
    hasActiveFilters: list.hasActiveFilters,
    selectedBulkNotes: list.selectedBulkNotes,
    fetchFilteredNotesRaw: list.fetchFilteredNotesRaw,
    selectedId: ed.selectedId,
    title: ed.title,
    content: ed.content,
    originalMetadata: ed.originalMetadata,
    editorKeywords: kw.editorKeywords,
    selectedStudioState: effectiveStudioState,
    studioPaperSize: selectedStudioPaperSize,
  })

  // ---- Import hook ----
  const imp = useNotesImport({
    isOnline,
    message,
    t,
    listMode: list.listMode,
    refetch: list.refetch,
  })
  const hasDeferredOverlayOpen =
    kw.keywordSuggestionOptions.length > 0 ||
    kw.keywordPickerOpen ||
    kw.keywordManagerOpen ||
    kw.keywordRenameDraft != null ||
    kw.keywordMergeDraft != null ||
    imp.importModalOpen ||
    shortcutHelpOpen
  const deferredOverlaysMounted = useLatchedFlag(hasDeferredOverlayOpen)

  // ---- Remaining logic that stays in the component ----

  // Conversation label resolution (titles belong to the current account)
  const conversationIdsToResolve = React.useMemo(
    () => collectConversationIdsToResolve(visibleNotes, ed.backlinkConversationId),
    [ed.backlinkConversationId, visibleNotes]
  )
  const { conversationLabelById, rememberConversationLabel } = useNotesConversationLabels({
    authorityScope: notesGraphAuthorityScope ?? null,
    isOnline,
    conversationIds: conversationIdsToResolve
  })
  const backlinkConversationLabel = React.useMemo(() => {
    const id = normalizeConversationId(ed.backlinkConversationId)
    if (!id) return null
    return conversationLabelById[id] || null
  }, [ed.backlinkConversationId, conversationLabelById])

  // ---- Handlers remaining in component ----

  /** Start a new draft; resolves false when none was started (the user stayed, another was preparing). */
  const startNewNote = React.useCallback(async (templateId?: string): Promise<boolean> => {
    if (preparingDraftRef.current) return false
    const transition = ed.captureNoteMutation()
    preparingDraftRef.current = transition
    setPreparingDraft(true)
    try {
      const ok = await ed.confirmDiscardIfDirty()
      if (!ok || preparingDraftRef.current !== transition || !transition.isOwnerCurrent()) return false
      if (list.listMode !== 'active') list.setListMode('active')
      if (list.listViewMode === 'graph' || list.listViewMode === 'tasks') list.setListViewMode('list')
      if (isMobileViewport) setMobileSidebarOpen(false)
      startDraftSession()
      const template = NOTE_TEMPLATES.find((entry) => entry.id === templateId)
      if (template) {
        ed.setTitle(template.title)
        ed.setContent(template.content)
        ed.setIsDirty(true)
        ed.setSaveIndicator('dirty')
        message.success(`Applied template: ${template.label}`)
      }
      setTimeout(() => {
        ed.titleInputRef.current?.focus()
      }, 0)
      return true
    } finally {
      if (preparingDraftRef.current === transition) retireDraftTransition()
    }
  }, [
    ed.captureNoteMutation,
    retireDraftTransition,
    ed.confirmDiscardIfDirty,
    ed.setContent,
    ed.setIsDirty,
    ed.setSaveIndicator,
    ed.setTitle,
    ed.titleInputRef,
    isMobileViewport,
    list.listMode,
    list.listViewMode,
    list.setListMode,
    list.setListViewMode,
    message,
    startDraftSession
  ])
  const handleNewNote = React.useCallback(async (templateId?: string) => {
    await startNewNote(templateId)
  }, [startNewNote])

  const saveAndStartNew = React.useCallback(async () => {
    if (preparingDraftRef.current) return
    const transition = ed.captureNoteMutation()
    preparingDraftRef.current = transition
    setPreparingDraft(true)
    try {
      const saved = await ed.saveNote()
      if (!saved || preparingDraftRef.current !== transition || !transition.isOwnerCurrent()) return
      if (list.listMode !== 'active') list.setListMode('active')
      if (list.listViewMode === 'graph') list.setListViewMode('list')
      if (isMobileViewport) setMobileSidebarOpen(false)
      startDraftSession()
      window.setTimeout(() => {
        ed.titleInputRef.current?.focus()
      }, 0)
    } finally {
      if (preparingDraftRef.current === transition) retireDraftTransition()
    }
  }, [
    ed.captureNoteMutation,
    retireDraftTransition,
    ed.saveNote,
    ed.titleInputRef,
    isMobileViewport,
    list.listMode,
    list.setListMode,
    startDraftSession
  ])

  const handleCreateStudyPackFromNote = React.useCallback(async () => {
    const selectedNoteId = authoritySelectedId
    const evidence = selectedAuthorityEvidenceRef.current
    if (selectedNoteId == null) {
      message.warning(
        t('option:notesSearch.createStudyPackMissingSelection', {
          defaultValue: 'Select a note before creating a study pack.'
        })
      )
      return
    }

    if (ed.isDirty) {
      message.warning(
        t('option:notesSearch.createStudyPackDirty', {
          defaultValue: 'Save this note before creating a study pack.'
        })
      )
      return
    }

    const noteTitle = ed.title.trim()
    if (!noteTitle) {
      message.warning(
        t('option:notesSearch.createStudyPackEmpty', {
          defaultValue: 'Save and title this note before creating a study pack.'
        })
      )
      return
    }

    try {
      await transferStudyPack(async snapshot => {
        const user = await tldwAuth.getCurrentUser()
        snapshot.scopeSignal.throwIfAborted()
        if (selectedAuthorityEvidenceRef.current !== evidence) throw new DOMException("Source note changed", "AbortError")
        if (!user?.is_active || user.id == null || !evidence ||
            evidence.authorityScope !== createNotesGraphAuthorityScope(snapshot.requestScope.config.serverUrl, user.id)) {
          throw createServicePromptScopeChangedError()
        }
        return {
          title: noteTitle,
          sourceItems: [{ sourceType: 'note', sourceId: String(selectedNoteId), sourceTitle: noteTitle }]
        }
      }, { navigate })
    } catch (error) {
      reportNotesTransferError(error, "option:notesSearch.requestErrors.openStudyPack", "Could not open the study pack.")
    }
  }, [authoritySelectedId, ed.isDirty, ed.title, message, navigate, reportNotesTransferError, t, transferStudyPack])

  const duplicateSelectedNote = React.useCallback(async () => {
    if (editorDisabled) return
    const hasDraft = ed.title.trim().length > 0 || ed.content.trim().length > 0
    if (!hasDraft) {
      message.warning('Add a title or content before duplicating.')
      return
    }

    if (list.listMode !== 'active') list.setListMode('active')
    if (isMobileViewport) setMobileSidebarOpen(false)
    const baseTitle = ed.title.trim() || (ed.selectedId != null ? `Note ${ed.selectedId}` : 'Untitled note')
    const duplicateTitle = /\(copy\)$/i.test(baseTitle) ? baseTitle : `${baseTitle} (Copy)`
    const duplicateContent = ed.content
    const duplicateKeywords = [...kw.editorKeywords]

    startDraftSession()
    ed.setTitle(duplicateTitle)
    ed.setContent(duplicateContent)
    kw.setEditorKeywords(duplicateKeywords)
    ed.setIsDirty(true)
    ed.setSaveIndicator('dirty')
    message.success('Created duplicate draft. Save to keep it.')
    setTimeout(() => {
      ed.titleInputRef.current?.focus()
    }, 0)
  }, [
    ed.content,
    ed.selectedId,
    ed.setContent,
    ed.setIsDirty,
    ed.setSaveIndicator,
    ed.setTitle,
    ed.title,
    ed.titleInputRef,
    editorDisabled,
    isMobileViewport,
    kw.editorKeywords,
    kw.setEditorKeywords,
    list.listMode,
    list.setListMode,
    message,
    startDraftSession
  ])

  // Manual links
  const createManualLink = React.useCallback(async () => {
    if (ed.manualLinkSaving) return
    if (ed.selectedId == null || !ed.manualLinkTargetId) return
    const fromId = normalizeGraphNoteId(ed.selectedId)
    const toId = normalizeGraphNoteId(ed.manualLinkTargetId)
    if (!fromId || !toId) return
    if (fromId === toId) {
      message.warning('Cannot link a note to itself')
      return
    }
    ed.setManualLinkSaving(true)
    try {
      await bgRequest<any>({
        path: `/api/v1/notes/${encodeURIComponent(fromId)}/links` as any,
        method: 'POST' as any,
        headers: { 'Content-Type': 'application/json' },
        body: {
          to_note_id: toId,
          directed: false,
          weight: 1.0
        }
      })
      message.success('Manual link created')
      ed.setManualLinkTargetId(null)
      ed.setGraphMutationTick((current) => current + 1)
    } catch (error) {
      const response = error as { status?: unknown; response?: { status?: unknown } } | null
      const status = Number(response?.status ?? response?.response?.status)
      if (status === 409) {
        message.warning('Manual link already exists')
      } else {
        reportNotesRequestError(error, 'option:notesSearch.requestErrors.createManualLink', 'Could not create the manual link.')
      }
    } finally {
      ed.setManualLinkSaving(false)
    }
  }, [ed, message, reportNotesRequestError])

  const removeManualLink = React.useCallback(
    async (edgeId: string) => {
      if (!edgeId || ed.manualLinkDeletingEdgeId) return
      const ok = await confirmDanger({
        title: 'Remove link?',
        content: 'This removes the manual relationship between these notes.',
        okText: 'Remove',
        cancelText: 'Cancel'
      })
      if (!ok) return
      ed.setManualLinkDeletingEdgeId(edgeId)
      try {
        await deleteManualNoteLink(edgeId)
        message.success('Manual link removed')
        ed.setGraphMutationTick((current) => current + 1)
      } catch (error) {
        reportNotesRequestError(error, 'option:notesSearch.requestErrors.removeManualLink', 'Could not remove the manual link.')
      } finally {
        ed.setManualLinkDeletingEdgeId(null)
      }
    },
    [confirmDanger, ed, message, reportNotesRequestError]
  )

  // Mutations and their retained Undo callbacks belong to the original owner.
  const latestEditorRef = React.useRef(ed)
  latestEditorRef.current = ed
  const latestKeywordsRef = React.useRef(kw.editorKeywords)
  latestKeywordsRef.current = kw.editorKeywords
  const captureNoteMutation = ed.captureNoteMutation
  type MutationOwner = ReturnType<typeof ed.captureNoteMutation> & { refetch: typeof list.refetch }
  const beginNoteMutation = React.useCallback((original?: MutationOwner) => {
    if (original && !original.isOwnerCurrent()) {
      throw createServicePromptScopeChangedError('The note owner changed. Reopen the note and try again.')
    }
    const captured = captureNoteMutation()
    const config = original?.config ?? captured.config
    const scope = original?.scope ?? captured.scope
    const controller = new AbortController()
    const unregister = captured.register(controller)
    const isOwnerCurrent = () => captured.isOwnerCurrent() && (!original || original.isOwnerCurrent())
    const isCurrent = () => !controller.signal.aborted && isOwnerCurrent()
    const requireCurrent = () => {
      if (!isCurrent()) throw createServicePromptScopeChangedError('The note owner changed. Reopen the note and try again.')
    }
    return {
      ...captured, config, scope, isOwnerCurrent, isCurrent, requireCurrent,
      get editRevision() { return captured.editRevision },
      refetch: original?.refetch ?? list.refetch,
      requestOptions: async (): Promise<NotesOwnedRequestOptions> => {
        requireCurrent()
        if (!config || !scope) throw new Error('The note owner is unavailable.')
        const user = await tldwAuth.getCurrentUser()
        requireCurrent()
        if (!user?.is_active || user.id == null || createNotesGraphAuthorityScope(config.serverUrl, user.id) !== scope) {
          controller.abort()
          throw createServicePromptScopeChangedError('The note owner changed. Reopen the note and try again.')
        }
        return {
          servicePromptConfig: {
            serverUrl: config.serverUrl, authMode: config.authMode, authSource: config.authSource,
            orgId: config.orgId, expectedUserId: user.id,
            expectedSingleUserApiKeyScope: config.authMode === 'single-user'
              ? deriveSingleUserApiKeyCredentialScope('single-user', config.apiKey) : undefined,
          },
          headers: { 'X-TLDW-Expected-User-ID': String(user.id) },
          abortSignal: controller.signal,
        }
      },
      release: () => { controller.abort(); unregister() },
    }
  }, [captureNoteMutation, list.refetch])
  type NoteMutation = ReturnType<typeof beginNoteMutation>

  // Delete note
  // Reads Trash once for every note in `noteIds`; a note it does not find is left out.
  const lookupDeletedNoteVersions = React.useCallback(async (noteIds: readonly string[], operation: NoteMutation, ownedRequest: NotesOwnedRequestOptions) => {
    operation.requireCurrent()
    const versions = new Map<string, number>()
    const wanted = new Set(noteIds)
    if (list.listMode === 'trash' && Array.isArray(list.data)) {
      for (const note of list.data) {
        const id = String(note.id)
        if (wanted.has(id) && note.version != null) {
          versions.set(id, Number(note.version))
          wanted.delete(id)
        }
      }
    }
    try {
      let offset = 0
      let pagesChecked = 0
      while (wanted.size > 0 && pagesChecked < TRASH_LOOKUP_MAX_PAGES) {
        const res = await bgRequest<any>({
          ...ownedRequest,
          path: `/api/v1/notes/trash?limit=${TRASH_LOOKUP_PAGE_SIZE}&offset=${offset}` as any,
          method: 'GET' as any
        })
        operation.requireCurrent()
        const items = Array.isArray(res?.items) ? res.items : Array.isArray(res) ? res : []
        for (const item of items) {
          const id = String(item?.id)
          const version = wanted.has(id) ? toNoteVersion(item) : null
          if (version != null) {
            versions.set(id, version)
            wanted.delete(id)
          }
        }
        if (wanted.size === 0 || items.length === 0) break
        const paginationTotalRaw =
          res && typeof res === 'object' ? Number((res as any)?.pagination?.total_items) : NaN
        const hasPaginationTotal = Number.isFinite(paginationTotalRaw)
        offset += items.length
        pagesChecked += 1
        if (hasPaginationTotal && offset >= paginationTotalRaw) break
        if (items.length < TRASH_LOOKUP_PAGE_SIZE) break
      }
    } catch {
      operation.requireCurrent()
    }
    return versions
  }, [list.data, list.listMode])

  const lookupDeletedNoteVersion = React.useCallback(
    async (noteId: string, operation: NoteMutation, ownedRequest: NotesOwnedRequestOptions) =>
      (await lookupDeletedNoteVersions([noteId], operation, ownedRequest)).get(noteId) ?? null,
    [lookupDeletedNoteVersions]
  )

  const showDeleteUndo = React.useCallback(
    (noteId: string, original: MutationOwner, offerMessage: string, initiator?: Element | null) => {
      const restoredMessage = t('option:notesSearch.noteRestored', { defaultValue: 'Note restored' })
      const handleUndo = async (): Promise<boolean> => {
        if (!original.isOwnerCurrent()) return false
        const operation = beginNoteMutation(original)
        try {
          const ownedRequest = await operation.requestOptions()
          const resolvedVersion = await lookupDeletedNoteVersion(noteId, operation, ownedRequest)
          operation.requireCurrent()
          if (resolvedVersion == null) {
            message.warning('Undo unavailable. Open Trash to restore this note.')
            return false
          }
          await bgRequest<any>({
            ...ownedRequest,
            path: `/api/v1/notes/${encodeURIComponent(noteId)}/restore?expected_version=${encodeURIComponent(
              String(resolvedVersion)
            )}` as any,
            method: 'POST' as any
          })
          operation.requireCurrent()
          message.success(restoredMessage)
          list.setListMode('active')
          list.setPage(1)
          await operation.refetch()
          operation.requireCurrent()
          if (operation.isEditorCurrent()) {
            await latestEditorRef.current.loadDetail(noteId, ownedRequest, operation.editRevision)
          }
          return true
        } catch {
          if (operation.isCurrent()) message.warning('Undo failed. Open Trash to restore this note manually.')
          return false
        } finally { operation.release() }
      }

      showNotesUndo({
        key: noteId,
        message: offerMessage,
        // The toast reports completion even if the offer was dismissed mid-restore.
        restoredMessage: '',
        onUndo: handleUndo,
        initiator
      })
    },
    [beginNoteMutation, list, lookupDeletedNoteVersion, message, showNotesUndo, t]
  )

  const countInboundDeleteReferences = React.useCallback(async (noteId: string, operation: NoteMutation, ownedRequest: NotesOwnedRequestOptions) => {
    try {
      const encodedId = encodeURIComponent(noteId)
      const graph = await bgRequest<any>({
        ...ownedRequest,
        path: `/api/v1/notes/${encodedId}/neighbors?edge_types=manual,wikilink,backlink&max_nodes=120&max_edges=240` as any,
        method: 'GET' as any
      })
      operation.requireCurrent()
      const edges = Array.isArray(graph?.edges) ? graph.edges : []
      const inbound = new Set<string>()
      for (const edge of edges) {
        const source = normalizeGraphNoteId(edge?.source)
        const target = normalizeGraphNoteId(edge?.target)
        if (!source || !target || source === target) continue
        const type = String(edge?.type || '').toLowerCase()
        const directed = Boolean(edge?.directed)
        if (type === 'wikilink' && target === noteId) { inbound.add(source); continue }
        if (type === 'backlink' && source === noteId) { inbound.add(target); continue }
        if (type === 'manual' && directed && target === noteId) { inbound.add(source) }
      }
      return inbound.size
    } catch {
      operation.requireCurrent()
      return 0
    }
  }, [])

  const deleteNote = async (id?: string | number | null) => {
    const target = id ?? ed.selectedId
    if (target == null) { message.warning('No note selected'); return }
    if (bulkRun.isRunning) { notifyBulkRunBusy(); return }
    const targetId = String(target)
    const initiator = typeof document === 'undefined' ? null : document.activeElement
    const operation = beginNoteMutation()
    try {
      // Moving the open note to Trash doesn't ask first, so its unsaved edits
      // are saved first; when they can't be, the user decides (XP-17 review).
      let savedFirst = false
      if (ed.selectedId != null && String(ed.selectedId) === targetId) {
        const okToLeave = await ed.confirmDiscardIfDirty(() => {
          savedFirst = true
          operation.acceptSavedDraft()
        })
        if (!okToLeave || !operation.isCurrent()) return
      }
      const ownedRequest = await operation.requestOptions()
      const inboundReferenceCount = await countInboundDeleteReferences(targetId, operation, ownedRequest)
      operation.requireCurrent()
      const noteTitle = findNoteTitleForConfirm(targetId, { selectedId: ed.selectedId, selectedTitle: ed.title, rows: list.data })
      // A soft delete happens at once and offers Undo (XP-17; #3101 decision 8).
      let expectedVersion: number | null = null
      // A save just moved the version on; read it from the server below.
      if (!savedFirst && ed.selectedId != null && String(ed.selectedId) === targetId) {
        expectedVersion = ed.selectedVersion
      }
      if (!savedFirst && expectedVersion == null && Array.isArray(list.data)) {
        const match = list.data.find((note) => String(note.id) === targetId)
        if (typeof match?.version === 'number') expectedVersion = match.version
      }
      if (expectedVersion == null) {
        try {
          const detail = await fetchNote(targetId, ownedRequest)
          operation.requireCurrent()
          expectedVersion = toNoteVersion(detail)
        } catch (error) {
          if (operation.isCurrent()) {
            reportNotesRequestError(error, 'option:notesSearch.requestErrors.verifyNoteVersion', 'Could not check whether the note changed.')
          }
          return
        }
      }
      if (expectedVersion == null) {
        message.error('Missing version; reload and try again')
        return
      }
      await bgRequest<any>({
        ...ownedRequest,
        path: `/api/v1/notes/${target}?expected_version=${encodeURIComponent(
          String(expectedVersion)
        )}` as any,
        method: 'DELETE' as any,
        headers: { ...ownedRequest.headers, "expected-version": String(expectedVersion) }
      })
      operation.requireCurrent()
      latestEditorRef.current.removeRecentNotes([targetId])
      showDeleteUndo(targetId, operation, buildMovedToTrashMessage(t, { noteTitle, inboundReferenceCount }), initiator)
      if (operation.isEditorCurrent() && ed.selectedId != null && String(ed.selectedId) === targetId) resetEditorToEmptyState()
      await operation.refetch()
    } catch (error) {
      if (!operation.isCurrent()) return
      if (ed.isVersionConflictError(error)) {
        if (operation.isEditorCurrent()) ed.handleVersionConflict(target)
      } else {
        reportNotesRequestError(error, 'option:notesSearch.requestErrors.moveToTrash', 'Could not move the note to Trash.')
      }
    } finally { operation.release() }
  }

  const restoreNote = async (id: string | number, version?: number) => {
    if (bulkRun.isRunning) { notifyBulkRunBusy(); return }
    const target = String(id)
    let expectedVersion: number | null =
      typeof version === 'number' && Number.isFinite(version) ? version : null
    if (expectedVersion == null && Array.isArray(list.data)) {
      const match = list.data.find((note) => String(note.id) === target)
      if (typeof match?.version === 'number') expectedVersion = match.version
    }
    if (expectedVersion == null) {
      message.error('Missing version; reload trash and try again')
      return
    }
    const operation = beginNoteMutation()
    try {
      const ownedRequest = await operation.requestOptions()
      const restored = await postNoteRestore(target, expectedVersion, ownedRequest)
      operation.requireCurrent()
      dismissNotesUndo(target)
      // Stay in Trash so several notes can be restored in a row (NL-05).
      await operation.refetch()
      operation.requireCurrent()
      const restoredId = String(restored?.id || target)
      showNoteRestoredToast(message, {
        noteId: restoredId,
        label: t('option:notesSearch.noteRestored', { defaultValue: 'Note restored' }),
        openLabel: t('option:notesSearch.restoredOpenNote', { defaultValue: 'Open note' }),
        onOpen: () => { void openRestoredNote(restoredId, operation) }
      })
    } catch (error) {
      if (!operation.isCurrent()) return
      if (ed.isVersionConflictError(error)) {
        message.error('Restore conflict. Refresh trash and retry.')
      } else {
        reportNotesRequestError(error, 'option:notesSearch.requestErrors.restoreNote', 'Could not restore the note.')
      }
    } finally { operation.release() }
  }

  const purgeDeletedNote = async (id: string | number, version?: number) => {
    if (bulkRun.isRunning) { notifyBulkRunBusy(); return }
    const target = String(id)
    let expectedVersion: number | null =
      typeof version === 'number' && Number.isFinite(version) ? version : null
    if (expectedVersion == null && Array.isArray(list.data)) {
      const match = list.data.find((note) => String(note.id) === target)
      if (typeof match?.version === 'number') expectedVersion = match.version
    }
    if (expectedVersion == null) {
      message.error('Missing version; reload trash and try again')
      return
    }
    const ok = await confirmDanger({
      title: t('option:notesSearch.purgeNoteConfirmTitle', {
        defaultValue: 'Delete note permanently?'
      }),
      content: t('option:notesSearch.purgeNoteConfirmBody', {
        defaultValue:
          "This permanently deletes the note. Synced devices remove their copies too. This can't be undone."
      }),
      okText: t('option:notesSearch.deletePermanentlyAction', {
        defaultValue: 'Delete permanently'
      }),
      cancelText: t('common:cancel', { defaultValue: 'Cancel' }),
    })
    if (!ok) return
    const operation = beginNoteMutation()
    try {
      const ownedRequest = await operation.requestOptions()
      const res = await purgeDeletedNoteApi(target, expectedVersion, ownedRequest)
      operation.requireCurrent()
      dismissNotesUndo(target)
      await operation.refetch()
      operation.requireCurrent()
      message.success(
        res?.message ||
          t('option:notesSearch.purgeNoteSuccess', { defaultValue: 'Note permanently deleted.' })
      )
    } catch (error: any) {
      if (!operation.isCurrent()) return
      if (ed.isVersionConflictError(error)) {
        message.error('Permanent delete conflict. Refresh trash and retry.')
      } else {
        message.error(String(error?.message || 'Could not permanently delete note'))
      }
    } finally { operation.release() }
  }

  const emptyTrash = async () => {
    if (bulkRun.isRunning) { notifyBulkRunBusy(); return }
    const ok = await confirmDanger({
      title: t('option:notesSearch.emptyTrashConfirmTitle', {
        defaultValue: 'Empty Trash permanently?'
      }),
      // A Trash search narrows the list, not what Empty Trash deletes, so give a count only without one.
      content: list.trashQuery
        ? t('option:notesSearch.emptyTrashConfirmBody', {
            defaultValue:
              "Every note in Trash is permanently deleted. Synced devices remove their copies too. This can't be undone."
          })
        : t('option:notesSearch.emptyTrashConfirmBodyCount', {
            defaultValue:
              "All {{count}} notes in Trash are permanently deleted. Synced devices remove their copies too. This can't be undone.",
            defaultValue_one:
              "The note in Trash is permanently deleted. Synced devices remove their copies too. This can't be undone.",
            count: list.total
          }),
      okText: t('option:notesSearch.emptyTrashAction', {
        defaultValue: 'Empty Trash'
      }),
      cancelText: t('common:cancel', { defaultValue: 'Cancel' }),
    })
    if (!ok) return
    const operation = beginNoteMutation()
    try {
      const ownedRequest = await operation.requestOptions()
      const res = await emptyNotesTrashApi(ownedRequest)
      operation.requireCurrent()
      list.clearBulkSelection()
      await operation.refetch()
      operation.requireCurrent()
      message.success(
        res?.message ||
          t('option:notesSearch.emptyTrashSuccess', { defaultValue: 'Trash emptied.' })
      )
    } catch (error: any) {
      if (!operation.isCurrent()) return
      message.error(String(error?.message || 'Could not empty Trash'))
    } finally { operation.release() }
  }

  /** A single delete or restore waits for a running bulk action (NL-05). */
  const notifyBulkRunBusy = () => {
    message.info(t('option:notesSearch.bulkRunBusy', { defaultValue: 'Wait for the bulk action to finish.' }))
  }

  /** True when a note reads back as active: it already left Trash. */
  const isNoteActive = async (noteId: string, ownedRequest: NotesOwnedRequestOptions) => {
    try {
      const detail = await fetchNote(noteId, ownedRequest)
      return Boolean(detail) && (detail as { deleted?: unknown }).deleted !== true
    } catch {
      return false
    }
  }

  /** "Open note" in the restore toast: leave Trash and open the restored note. */
  const openRestoredNote = async (noteId: string, original: MutationOwner) => {
    if (!original.isOwnerCurrent()) return
    const editor = latestEditorRef.current
    await editor.switchListMode('active')
    if (!original.isOwnerCurrent()) return
    await latestEditorRef.current.handleSelectNote(noteId)
  }

  // Restores notes from Trash, and is the bulk delete's Undo (NL-05, XP-17).
  // Resolves how many notes came back, or null when no run started.
  const restoreSelectedBulk = React.useCallback(async (
    retryTargets?: NoteListItem[],
    { action = 'restore', original }: { action?: 'restore' | 'undoDelete'; original?: MutationOwner } = {}
  ): Promise<number | null> => {
    const targets = (retryTargets ?? list.selectedBulkNotes).slice()
    if (targets.length === 0) {
      message.info('No selected notes to restore')
      return null
    }
    if (original && !original.isOwnerCurrent()) return null
    const run = bulkRun.begin(action)
    if (!run) {
      if (action === 'undoDelete') {
        message.info(t('option:notesSearch.bulkRunBusy', { defaultValue: 'Wait for the bulk action to finish.' }))
      }
      return null
    }
    const failedNotes: NoteListItem[] = []
    const operation = beginNoteMutation(original)
    try {
      const ownedRequest = await operation.requestOptions()
      const restoredIds = new Set<string>()
      run.start(targets.length)
      const hasVersion = (note: NoteListItem) => typeof note.version === 'number' && Number.isFinite(note.version)
      // One Trash read for every note that needs its deleted version.
      const unknownIds = targets.filter((note) => !hasVersion(note)).map((note) => String(note.id))
      const deletedVersions = unknownIds.length > 0
        ? await lookupDeletedNoteVersions(unknownIds, operation, ownedRequest)
        : new Map<string, number>()
      for (const note of targets) {
        if (run.isCancelled()) break
        const noteId = String(note.id)
        try {
          operation.requireCurrent()
          const version = hasVersion(note) ? Number(note.version) : deletedVersions.get(noteId) ?? null
          if (version == null) {
            // Not in Trash: restored elsewhere already, or gone for good.
            if (await isNoteActive(noteId, ownedRequest)) restoredIds.add(noteId)
            else failedNotes.push(note)
            operation.requireCurrent()
            continue
          }
          await postNoteRestore(noteId, version, ownedRequest)
          operation.requireCurrent()
          restoredIds.add(noteId)
          dismissNotesUndo(noteId)
        } catch (error) {
          operation.requireCurrent()
          // Restored elsewhere (a single Restore, another tab): that is what the user wanted.
          if (await isNoteActive(noteId, ownedRequest)) {
            operation.requireCurrent()
            restoredIds.add(noteId)
            continue
          }
          operation.requireCurrent()
          // Retry keeps the version it had, unless that version was the problem.
          failedNotes.push(ed.isVersionConflictError(error) ? { ...note, version: undefined } : note)
        } finally {
          run.step()
        }
      }
      if (restoredIds.size > 0) {
        const count = restoredIds.size
        const restoredCopy = t('option:notesSearch.bulkRestoreSuccess', {
          count,
          defaultValue: count === 1 ? 'Restored {{count}} note' : 'Restored {{count}} notes'
        }).replace('{{count}}', String(count))
        if (action === 'undoDelete' && count < targets.length) {
          const total = targets.length
          const announcement = t('option:notesSearch.bulkRestorePartial', {
            restored: count,
            total,
            defaultValue: 'Restored {{restored}} of {{total}} notes.'
          }).replace('{{restored}}', String(count)).replace('{{total}}', String(total))
          message.success({ content: restoredCopy, announcement })
        } else {
          message.success(restoredCopy)
        }
        list.setBulkSelectedIds((current) => current.filter((id) => !restoredIds.has(id)))
        await operation.refetch()
        operation.requireCurrent()
      }
      if (failedNotes.length > 0) {
        const count = failedNotes.length
        message.warning(t('option:notesSearch.bulkRestoreFailed', {
          count,
          defaultValue: count === 1 ? '{{count}} selected note could not be restored' : '{{count}} selected notes could not be restored'
        }).replace('{{count}}', String(count)))
      }
      return restoredIds.size
    } catch (error) {
      if (operation.isCurrent()) {
        reportNotesRequestError(error, 'option:notesSearch.requestErrors.restoreNotes', 'Could not finish restoring the notes.')
      }
      return null
    } finally {
      operation.release()
      run.finish(failedNotes)
    }
  }, [beginNoteMutation, bulkRun, dismissNotesUndo, ed, list, lookupDeletedNoteVersions, message, reportNotesRequestError, t])

  // Bulk operations: one run at a time, with n/N progress and Retry for failures (NL-05).
  // Retry passes the failed notes back in and skips the confirm the user already gave.
  const deleteSelectedBulk = React.useCallback(async (retryTargets?: NoteListItem[]) => {
    const initiator = typeof document === 'undefined' ? null : document.activeElement
    const targets = (retryTargets ?? list.selectedBulkNotes).slice()
    if (targets.length === 0) {
      message.info('No selected notes to delete')
      return
    }
    const run = bulkRun.begin('delete')
    if (!run) return
    const failedNotes: NoteListItem[] = []
    const operation = beginNoteMutation()
    try {
      const okToLeave = await ed.confirmDiscardIfDirty(operation.acceptSavedDraft)
      if (!okToLeave || !operation.isCurrent() || !operation.isEditorCurrent()) return
      // Moving notes to Trash happens at once and offers Undo (XP-17; #3101 decision 8).
      const ownedRequest = await operation.requestOptions()

      let deleted = 0
      const deletedIds = new Set<string>()
      run.start(targets.length)

      for (const note of targets) {
        if (run.isCancelled()) break
        const noteId = String(note.id)
        try {
          operation.requireCurrent()
          const editor = latestEditorRef.current
          let expectedVersion = operation.isEditorCurrent() && editor.selectedId != null && String(editor.selectedId) === noteId
            ? editor.selectedVersion : null
          if (expectedVersion == null && typeof note.version === 'number' && Number.isFinite(note.version)) {
            expectedVersion = note.version
          }
          if (expectedVersion == null) {
            const detail = await fetchNote(noteId, ownedRequest)
            operation.requireCurrent()
            expectedVersion = toNoteVersion(detail)
          }
          if (expectedVersion == null) { failedNotes.push(note); continue }
          await bgRequest<any>({
            ...ownedRequest,
            path: `/api/v1/notes/${encodeURIComponent(noteId)}?expected_version=${encodeURIComponent(
              String(expectedVersion)
            )}` as any,
            method: 'DELETE' as any,
            headers: { ...ownedRequest.headers, 'expected-version': String(expectedVersion) }
          })
          operation.requireCurrent()
          deleted += 1
          deletedIds.add(noteId)
        } catch {
          operation.requireCurrent()
          // A retry reads the version again, in case a stale one caused the failure.
          failedNotes.push({ ...note, version: undefined })
        } finally {
          run.step()
        }
      }
      const failed = failedNotes.length

      if (deleted > 0) {
        // Undo puts every deleted note back, through the same bulk run as
        // Restore. A Retry that deletes more adds them to the offer on screen.
        const previous = bulkDeleteUndoRef.current
        const extending = retryTargets != null && previous != null && currentNotesUndo()?.key === previous.key
        const deletedNow = targets.filter((note) => deletedIds.has(String(note.id)))
        const offerNotes = extending
          ? [...previous.notes.filter((note) => !deletedIds.has(String(note.id))), ...deletedNow]
          : deletedNow
        const total = offerNotes.length
        const key = `bulk-delete:${offerNotes.map((note) => String(note.id)).join(',')}`
        bulkDeleteUndoRef.current = { key, notes: offerNotes }
        showNotesUndo({
          key,
          message: t('option:notesSearch.bulkMovedToTrash', {
            count: total,
            defaultValue: total === 1 ? 'Moved {{count}} note to Trash.' : 'Moved {{count}} notes to Trash.'
          }).replace('{{count}}', String(total)),
          initiator,
          restoredMessage: '',
          onUndo: async () => Boolean(await restoreSelectedBulk(
            offerNotes.map((note) => ({ ...note, version: undefined })),
            { action: 'undoDelete', original: operation }
          ))
        })
        const editor = latestEditorRef.current
        editor.removeRecentNotes(Array.from(deletedIds))
        if (operation.isEditorCurrent() && editor.selectedId != null && deletedIds.has(String(editor.selectedId))) {
          resetEditorToEmptyState()
        }
        list.setBulkSelectedIds((current) => current.filter((id) => !deletedIds.has(id)))
        await operation.refetch()
        operation.requireCurrent()
      }
      if (failed > 0) {
        message.warning(`${failed} selected note${failed === 1 ? '' : 's'} failed to delete`)
      }
    } catch (error) {
      if (operation.isCurrent()) {
        reportNotesRequestError(error, 'option:notesSearch.requestErrors.moveNotesToTrash', 'Could not finish moving the notes to Trash.')
      }
    } finally {
      operation.release()
      run.finish(failedNotes)
    }
  }, [beginNoteMutation, bulkRun, currentNotesUndo, ed, list, message, reportNotesRequestError, resetEditorToEmptyState, restoreSelectedBulk, showNotesUndo, t])

  const refreshAfterBulkTagChange = React.useCallback(async (noteIds: readonly string[], operation: NoteMutation, ownedRequest: NotesOwnedRequestOptions) => {
    operation.requireCurrent()
    const editorSnapshot = latestEditorRef.current.captureNoteMutation()
    await operation.refetch()
    operation.requireCurrent()
    const editor = latestEditorRef.current
    if (
      editor.selectedId != null &&
      !editor.isDirty && editorSnapshot.isEditorCurrent() &&
      noteIds.includes(String(editor.selectedId))
    ) {
      await editor.loadDetail(editor.selectedId, ownedRequest, editorSnapshot.editRevision)
      operation.requireCurrent()
    }
  }, [])

  const undoBulkTagAdd = React.useCallback(
    async (snapshots: readonly BulkTagUndoSnapshot[], original: MutationOwner) => {
      const operation = beginNoteMutation(original)
      try {
        const ownedRequest = await operation.requestOptions()
        const restoredIds: string[] = []
        const skipped: string[] = []
        const failed: Array<{ label: string; error: unknown }> = []
        for (const snapshot of snapshots) {
          operation.requireCurrent()
          const editor = latestEditorRef.current
          if (editor.isDirty && editor.selectedId != null && String(editor.selectedId) === snapshot.noteId) {
            // The open note's next save would re-apply the editor's tags.
            skipped.push(snapshot.label)
            continue
          }
          try {
            const current = await fetchNote(snapshot.noteId, ownedRequest)
            operation.requireCurrent()
            const currentEditor = latestEditorRef.current
            // Content and tag edits bump the version (#3157); the tag check also covers older servers.
            if (
              (currentEditor.isDirty && currentEditor.selectedId != null && String(currentEditor.selectedId) === snapshot.noteId) ||
              toNoteVersion(current) !== snapshot.appliedVersion ||
              !tagSetsMatch(extractKeywords(current), snapshot.appliedTags)
            ) {
              skipped.push(snapshot.label)
              continue
            }
            await putNoteTags(snapshot.noteId, snapshot.appliedVersion, snapshot.previousTags, ownedRequest)
            operation.requireCurrent()
            restoredIds.push(snapshot.noteId)
          } catch (error) {
            operation.requireCurrent()
            if (isRequestConfigScopeChangedError(error)) throw error
            if (latestEditorRef.current.isVersionConflictError(error)) skipped.push(snapshot.label)
            else failed.push({ label: snapshot.label, error })
          }
        }
        if (restoredIds.length > 0) await refreshAfterBulkTagChange(restoredIds, operation, ownedRequest)
        operation.requireCurrent()
        if (skipped.length > 0 || failed.length > 0) {
          const parts = [t('option:notesSearch.undoTagsRestored', {
            defaultValue: restoredIds.length === 1 ? 'Restored tags on {{count}} note.' : 'Restored tags on {{count}} notes.',
            count: restoredIds.length
          })]
          if (skipped.length > 0) {
            parts.push(t('option:notesSearch.undoTagsSkipped', {
              defaultValue: 'Skipped {{notes}} because they changed after the tags were added.',
              notes: formatBulkNoteLabels(skipped)
            }))
          }
          if (failed.length > 0) {
            const summary = t('option:notesSearch.undoTagsUnconfirmed', {
              defaultValue: 'Could not confirm the tag restore for {{notes}}.',
              notes: formatBulkNoteLabels(failed.map(({ label }) => label))
            })
            parts.push(describeUndoRequestError(failed.length === 1 ? failed[0].error : undefined, t, summary))
          }
          throw new UndoOutcomeError(parts.join(' '), restoredIds.length > 0)
        }
      } finally { operation.release() }
    },
    [beginNoteMutation, refreshAfterBulkTagChange, t]
  )

  const addTagsToSelectedBulk = React.useCallback(async (retry?: { notes: NoteListItem[]; tags: string[] }) => {
    const targets = (retry?.notes ?? list.selectedBulkNotes).slice()
    if (targets.length === 0) {
      message.info('No selected notes to update')
      return
    }
    const run = bulkRun.begin('addTags')
    if (!run) return
    const failedNotes: NoteListItem[] = []
    let additions: string[] = []
    const operation = beginNoteMutation()
    try {
      const okToLeave = await ed.confirmDiscardIfDirty(operation.acceptSavedDraft)
      if (!okToLeave || !operation.isCurrent() || !operation.isEditorCurrent()) return
      const picked = retry ? retry.tags : await promptBulkAddTags(modal, {
        noteCount: targets.length,
        suggestions: kw.availableKeywords,
        renderSuggestionLabel: (tag) =>
          kw.renderKeywordLabelWithFrequency(tag, {
            includeCount: true,
            testIdPrefix: 'notes-bulk-add-tags-option-label'
          }),
        t
      })
      if (picked == null || !operation.isCurrent()) return
      additions = normalizeTagList(picked)
      if (additions.length === 0) {
        message.warning('Choose at least one tag to add')
        return
      }

      const snapshots: BulkTagUndoSnapshot[] = []
      const alreadyTagged: string[] = []
      const conflicted: string[] = []
      const failed: string[] = []
      const partiallyTagged: string[] = []
      const ownedRequest = await operation.requestOptions()
      run.start(targets.length)
      for (const note of targets) {
        if (run.isCancelled()) break
        const noteId = String(note.id)
        const label = toBulkNoteLabel(note)
        try {
          operation.requireCurrent()
          // List rows can be stale (another tab may have changed the tags), so merge
          // with the server's current tags and version rather than the cached row.
          const current = await fetchNote(noteId, ownedRequest)
          operation.requireCurrent()
          const version = toNoteVersion(current)
          if (version == null) {
            failed.push(label)
            failedNotes.push(note)
            continue
          }
          const previousTags = normalizeTagList(extractKeywords(current))
          const nextTags = mergeTagLists(previousTags, additions)
          if (nextTags.length === previousTags.length) {
            alreadyTagged.push(label)
            continue
          }
          const updated = await putNoteTags(noteId, version, nextTags, ownedRequest)
          operation.requireCurrent()
          snapshots.push({
            noteId,
            label,
            previousTags,
            appliedTags: hasInlineKeywords(updated) ? normalizeTagList(extractKeywords(updated)) : nextTags,
            appliedVersion: toNoteVersion(updated) ?? version
          })
          if (toKeywordSyncWarning(updated)) partiallyTagged.push(label)
        } catch (error) {
          operation.requireCurrent()
          if (ed.isVersionConflictError(error)) conflicted.push(label)
          else failed.push(label)
          failedNotes.push(note)
        } finally {
          run.step()
        }
      }

      if (snapshots.length > 0) {
        await refreshAfterBulkTagChange(snapshots.map((snapshot) => snapshot.noteId), operation, ownedRequest)
        operation.requireCurrent()
        showUndoNotification({
          title: `Added ${formatTagSummary(additions)} to ${formatNoteCount(snapshots.length)}`,
          description: 'Existing tags were kept.',
          duration: 10,
          onUndo: () => undoBulkTagAdd(snapshots, operation)
        })
      }
      if (alreadyTagged.length > 0) {
        message.info(
          `${alreadyTagged.length} selected note${alreadyTagged.length === 1 ? '' : 's'} already had ${
            additions.length === 1 ? 'this tag' : 'these tags'
          }`
        )
      }
      const problems: string[] = []
      if (conflicted.length > 0) {
        problems.push(
          `Tags were not added to ${formatBulkNoteLabels(conflicted)}: changed on the server. Refresh and try again.`
        )
      }
      if (failed.length > 0) problems.push(`Could not add tags to ${formatBulkNoteLabels(failed)}.`)
      if (partiallyTagged.length > 0) {
        problems.push(`Some tags could not be attached to ${formatBulkNoteLabels(partiallyTagged)}.`)
      }
      if (problems.length > 0) message.warning(problems.join(' '))
    } catch (error) {
      if (operation.isCurrent()) {
        reportNotesRequestError(error, 'option:notesSearch.requestErrors.addTagsToNotes', 'Could not finish adding tags to the selected notes.')
      }
    } finally {
      operation.release()
      run.finish(failedNotes, additions)
    }
  }, [beginNoteMutation, bulkRun, ed, kw, list, message, modal, refreshAfterBulkTagChange, reportNotesRequestError, showUndoNotification, t, undoBulkTagAdd])

  const retryBulkFailures = () => {
    const failures = bulkRun.failures
    if (!failures || bulkRun.isRunning) return
    if (failures.action === 'delete') void deleteSelectedBulk(failures.notes)
    else if (failures.action === 'addTags') void addTagsToSelectedBulk({ notes: failures.notes, tags: failures.tags ?? [] })
    else void restoreSelectedBulk(failures.notes, { action: failures.action })
  }

  // Editor input handlers
  const handleEditorChange = React.useCallback(
    (event: React.ChangeEvent<HTMLTextAreaElement>) => {
      const nextContent = event.target.value
      ed.setContentDirty(nextContent)
      ed.setEditorCursorIndex(event.target.selectionStart ?? nextContent.length)
    },
    [ed]
  )

  const handleEditorSelectionUpdate = React.useCallback(
    (event: React.SyntheticEvent<HTMLTextAreaElement>) => {
      const target = event.currentTarget
      ed.setEditorCursorIndex(target.selectionStart ?? target.value.length)
    },
    [ed]
  )

  const toolbarRangeRef = React.useRef<Range | null>(null)
  React.useEffect(() => { toolbarRangeRef.current = null }, [ed.selectedId, ed.editorInputMode])
  const captureToolbarSelection = React.useCallback(() => {
    const selection = window.getSelection()
    const editor = ed.richEditorRef.current
    if (editor && selection?.rangeCount && editor.contains(selection.getRangeAt(0).commonAncestorContainer)) {
      toolbarRangeRef.current = selection.getRangeAt(0).cloneRange()
    }
  }, [ed.richEditorRef])

  const applyMarkdownToolbarAction = React.useCallback(
    (action: MarkdownToolbarAction) => {
      if (editorDisabled) return
      if (ed.editorInputMode === 'wysiwyg') {
        const richEditor = ed.richEditorRef.current
        if (!richEditor) return
        const savedRange = toolbarRangeRef.current
        if (savedRange && richEditor.contains(savedRange.commonAncestorContainer)) {
          richEditor.focus({ preventScroll: true })
          const selection = window.getSelection()
          selection?.removeAllRanges()
          selection?.addRange(savedRange)
        }
        toolbarRangeRef.current = null
        if (action === 'list' || action === 'numbered' || action.startsWith('heading')) removeEditableTaskControls(richEditor)
        const execute = (command: string, value?: string, options?: { focus?: boolean }) => {
          if (typeof document === 'undefined') return
          if (typeof document.execCommand !== 'function') return
          if (options?.focus !== false) {
            richEditor.focus({ preventScroll: true })
          }
          document.execCommand(command, false, value)
        }
        // The command edited the DOM in place: record it without replacing the
        // editor's nodes, so the caret and selection stay where they are (NE-01).
        const syncFromRichEditor = () => {
          syncEditableCheckboxes(richEditor)
          const nextHtml = richEditor.innerHTML
          ed.recordWysiwygEditorHtml(nextHtml)
          ed.setWysiwygSessionDirty(true)
          const nextMarkdown = wysiwygHtmlToMarkdown(nextHtml)
          ed.setContentDirty(nextMarkdown)
          ed.setEditorCursorIndex(nextMarkdown.length)
        }
        if (action === 'bold') execute('bold')
        else if (action === 'italic') execute('italic')
        else if (action === 'heading' || action === 'heading1' || action === 'heading2' || action === 'heading3') {
          // Toggle: a heading goes back to a paragraph. Leave a list first,
          // because formatBlock would wrap the whole list in the heading.
          const block = getEditableSelectionBlock(richEditor)
          if (action === 'heading' && isHeadingElement(block)) execute('formatBlock', '<p>')
          else {
            if (block?.tagName === 'LI') {
              execute(block.parentElement?.tagName === 'OL' ? 'insertOrderedList' : 'insertUnorderedList')
            }
            execute('formatBlock', action === 'heading' ? '<h2>' : `<h${action.slice(-1)}>`)
          }
        } else if (action === 'list' || action === 'numbered' || action === 'checklist') {
          const caretOffset = richEditor.ownerDocument.defaultView?.getSelection()
            ?.isCollapsed
            ? getEditableCaretOffset(richEditor)
            : null
          // A heading becomes a plain list item, not a list inside a heading.
          if (isHeadingElement(getEditableSelectionBlock(richEditor))) execute('formatBlock', '<p>')
          const block = getEditableSelectionBlock(richEditor)
          if (action !== 'checklist' || block?.tagName !== 'LI' || block.parentElement?.tagName !== 'UL') {
            execute(action === 'numbered' ? 'insertOrderedList' : 'insertUnorderedList')
          }
          unwrapListsFromBlocks(richEditor)
          if (caretOffset !== null && getEditableCaretOffset(richEditor) !== caretOffset) {
            setEditableCaretOffset(richEditor, caretOffset)
          }
          if (action === 'checklist') makeEditableChecklist(richEditor)
        } else if (action === 'link') {
          ;(async () => {
            const savedSelection =
              typeof window !== 'undefined'
                ? (() => {
                    const selection = window.getSelection()
                    if (!selection || selection.rangeCount === 0) return null
                    const currentRange = selection.getRangeAt(0)
                    return richEditor.contains(currentRange.commonAncestorContainer)
                      ? currentRange.cloneRange()
                      : null
                  })()
                : null
            const href = await promptModal({
              title: 'Insert link',
              defaultValue: 'https://',
              placeholder: 'https://example.com',
              okText: 'Insert',
            })
            const normalizedHref = String(href || '').trim()
            if (!normalizedHref) return
            richEditor.focus()
            if (savedSelection) {
              const selection = window.getSelection()
              selection?.removeAllRanges()
              selection?.addRange(savedSelection)
            }
            execute('createLink', normalizedHref, { focus: false })
            syncFromRichEditor()
          })()
          return
        } else if (action === 'code') execute('insertText', '`code`')

        syncFromRichEditor()
        return
      }
      const textarea = ed.contentTextareaRef.current
      if (!textarea) return
      textarea.focus()
      const start = textarea.selectionStart ?? 0
      const end = textarea.selectionEnd ?? start
      const selected = ed.content.slice(start, end)
      if (action === 'heading' || action === 'heading1' || action === 'heading2' || action === 'heading3' ||
        action === 'list' || action === 'numbered' || action === 'checklist') {
        const next = formatMarkdownLines(ed.content, start, end, action)
        ed.setContentDirty(next.content)
        window.requestAnimationFrame(() => {
          const active = ed.contentTextareaRef.current
          if (!active) return
          active.focus({ preventScroll: true })
          active.setSelectionRange(next.start, next.end)
          ed.setEditorCursorIndex(next.end)
          ed.resizeEditorTextarea()
        })
        return
      }
      let replacement = selected
      let nextSelectionStart = start
      let nextSelectionEnd = end
      if (action === 'bold') {
        const inner = selected || 'bold text'
        replacement = `**${inner}**`
        nextSelectionStart = start + 2
        nextSelectionEnd = nextSelectionStart + inner.length
      } else if (action === 'italic') {
        const inner = selected || 'italic text'
        replacement = `*${inner}*`
        nextSelectionStart = start + 1
        nextSelectionEnd = nextSelectionStart + inner.length
      } else if (action === 'code') {
        const inner = selected || 'code'
        replacement = `\`${inner}\``
        nextSelectionStart = start + 1
        nextSelectionEnd = nextSelectionStart + inner.length
      } else if (action === 'link') {
        const text = selected || 'link text'
        const url = 'https://'
        replacement = `[${text}](${url})`
        const urlStart = start + replacement.indexOf(url)
        nextSelectionStart = urlStart
        nextSelectionEnd = urlStart + url.length
      }
      const nextContent = `${ed.content.slice(0, start)}${replacement}${ed.content.slice(end)}`
      ed.setContentDirty(nextContent)
      window.requestAnimationFrame(() => {
        const activeTextarea = ed.contentTextareaRef.current
        if (!activeTextarea) return
        activeTextarea.focus()
        activeTextarea.setSelectionRange(nextSelectionStart, nextSelectionEnd)
        ed.setEditorCursorIndex(nextSelectionEnd)
        ed.resizeEditorTextarea()
      })
    },
    [ed, editorDisabled]
  )

  const editorInteractionDisabled = editorDisabled || ed.loadingSelection || preparingDraft
  /**
   * A new note has to be saved before it can take attachments. When that save
   * cannot run (account not verified yet, or offline), say why and refuse up
   * front instead of failing after the paste or file pick.
   */
  const refuseNewNoteAttachment = React.useCallback((): boolean => {
    if (ed.selectedIdRef.current != null) return false
    if (saveUnavailable) {
      message.warning(t('option:notesSearch.saveOwnerUnverified', {
        defaultValue: 'Saving is unavailable until your account is verified'
      }))
      return true
    }
    if (!isOnline || (typeof navigator !== 'undefined' && navigator.onLine === false)) {
      message.warning(t('option:notesSearch.attachmentNewNoteOffline', {
        defaultValue: 'Connect to the server to add images to a new note.'
      }))
      return true
    }
    return false
  }, [ed, isOnline, message, saveUnavailable, t])

  /**
   * A paste into an empty new note created the note, then every upload failed.
   * The server will not store an empty body, so move the note to Trash (where it
   * can still be restored): a failed paste leaves nothing behind. Judged by the
   * stored note, so one that has gained any text is 'kept'. Tried a few times,
   * since a save landing in between makes the delete a version conflict.
   */
  const trashNoteCreatedForUpload = React.useCallback(async (
    noteId: string,
    withoutPlaceholders: (text: string) => string,
    owner: ReturnType<typeof captureNoteMutation>
  ): Promise<'trashed' | 'kept' | 'failed'> => {
    for (let attempt = 0; attempt < 3; attempt += 1) {
      if (attempt > 0) await new Promise((resolve) => setTimeout(resolve, 400))
      if (!owner.isOwnerCurrent()) return 'failed'
      const operation = beginNoteMutation()
      try {
        const ownedRequest = await operation.requestOptions()
        const stored = await fetchNote(noteId, ownedRequest)
        const version = toNoteVersion(stored)
        if (withoutPlaceholders(String((stored as { content?: unknown })?.content ?? '')).trim()) return 'kept'
        if (version == null) continue
        operation.requireCurrent()
        await bgRequest<unknown>({
          ...ownedRequest,
          path: `${notePath(noteId)}?expected_version=${version}`,
          method: 'DELETE',
          headers: { ...ownedRequest.headers, 'expected-version': String(version) }
        })
        operation.requireCurrent()
        latestEditorRef.current.removeRecentNotes([noteId])
        void operation.refetch()
        return 'trashed'
      } catch (error) {
        console.warn('[NotesManagerPage] Could not move the note created for a failed paste to Trash:', error)
      } finally {
        operation.release()
      }
    }
    return 'failed'
  }, [beginNoteMutation])

  /** Swap an upload placeholder in a note that is no longer open in the editor. */
  const swapPlaceholderInStoredNote = React.useCallback(async (
    noteId: string,
    placeholder: string,
    replacement: string
  ): Promise<boolean> => {
    const operation = beginNoteMutation()
    try {
      const ownedRequest = await operation.requestOptions()
      const stored = await fetchNote(noteId, ownedRequest)
      const version = toNoteVersion(stored)
      const next = replacePlaceholder(String((stored as { content?: unknown })?.content ?? ''), placeholder, replacement)
      // The server refuses a blank body; trashNoteCreatedForUpload handles that note.
      if (version == null || !next?.trim()) return false
      operation.requireCurrent()
      await bgRequest<unknown>({
        ...ownedRequest,
        path: notePath(noteId),
        method: 'PUT',
        headers: { ...ownedRequest.headers, 'Content-Type': 'application/json', 'expected-version': String(version) },
        body: { content: next }
      })
      void operation.refetch()
      return true
    } catch (error) {
      console.warn('[NotesManagerPage] Could not update the note an image was uploaded to:', error)
      return false
    } finally {
      operation.release()
    }
  }, [beginNoteMutation])

  /**
   * Upload files to the current note and insert them at the cursor. A
   * placeholder goes in first and is swapped in the *latest* content after
   * each upload, so text typed meanwhile survives. A never-saved note is
   * saved first (with the placeholder, so it has content).
   */
  const insertAttachments = React.useCallback(
    async (files: File[], source: 'picker' | 'paste') => {
      if (editorDisabled || files.length === 0) return
      if (refuseNewNoteAttachment()) return
      // A note shows its text a moment before it can be edited. Wait for that,
      // or the image is uploaded with nowhere to go.
      const owner = captureNoteMutation()
      const openedId = ed.selectedIdRef.current
      for (let waited = 0; latestEditorRef.current.loadingSelection && waited < 5000; waited += 50) {
        await new Promise((resolve) => setTimeout(resolve, 50))
      }
      if (!owner.isSelectionCurrent()) return
      if (latestEditorRef.current.loadingSelection || ed.selectedIdRef.current !== openedId) {
        message.warning(t('option:notesSearch.attachmentNoteStillOpening', {
          defaultValue: 'The note was still opening, so the image was not added. Try again.'
        }))
        return
      }
      const wysiwyg = ed.editorInputMode === 'wysiwyg'
      // The mode can be switched during an upload.
      const inRichText = () => latestEditorRef.current.editorInputMode === 'wysiwyg'
      const placeholders = files.map(() => makeUploadPlaceholder())
      const block = placeholders.join('\n')
      const now = new Date()
      const uploadNames = files.map((file, index) =>
        source === 'paste' ? screenshotFileName(file, now, index) : file.name
      )

      // `html` is the rich text to show when it is known exactly: converting
      // from Markdown drops the space the user has just typed.
      const writeContent = (next: string, html?: string | null) => {
        ed.setContentDirty(next)
        if (inRichText()) {
          ed.replaceWysiwygHtml(html || markdownToWysiwygHtml(next))
          ed.setWysiwygSessionDirty(true)
        }
      }

      // Writing content from script moves the caret (to the end of a textarea;
      // to a stale text offset in the rich editor). Put it where the user's
      // typing left it, shifted past the swapped-in text.
      const writeContentKeepingCaret = (next: string, write = () => writeContent(next)) => {
        if (inRichText()) {
          const root = ed.richEditorRef.current
          const caret = root && document.activeElement === root ? getEditableCaretOffset(root) : null
          const beforeText = root?.textContent ?? ''
          flushSync(write)
          const rendered = ed.richEditorRef.current
          if (caret != null && rendered) {
            setEditableCaretOffset(rendered, remapCaretAfterEdit(beforeText, rendered.textContent ?? '', caret))
          }
          return
        }
        const latest = ed.contentRef.current
        const textarea = ed.contentTextareaRef.current
        const start = textarea?.selectionStart
        const end = textarea?.selectionEnd
        flushSync(write)
        const current = ed.contentTextareaRef.current
        if (!current || start == null || end == null) return
        const nextEnd = remapCaretAfterEdit(latest, next, end)
        current.setSelectionRange(remapCaretAfterEdit(latest, next, start), nextEnd)
        if (document.activeElement === current) ed.setEditorCursorIndex(nextEnd)
      }

      // In the rich editor, insert at the caret only when it holds one: after
      // the Attach dialog it may not, and focus() would put the caret at the
      // top. Without a caret the images go at the end, as before.
      const richEditor = ed.richEditorRef.current
      const target = wysiwyg
        ? (richEditor && getEditableCaretOffset(richEditor) != null ? richEditor : null)
        : ed.contentTextareaRef.current
      // flushSync: saveNote reads a render-time snapshot of the draft.
      flushSync(() => {
        if (target && typeof document.execCommand === 'function') {
          target.focus()
          // A pending attachment is an insertion. Replacing a selection now
          // would lose it if the upload fails or the note is saved meanwhile.
          if (target instanceof HTMLTextAreaElement) {
            target.setSelectionRange(target.selectionEnd, target.selectionEnd)
          } else {
            const selection = target.ownerDocument.defaultView?.getSelection()
            if (!selection?.rangeCount || !target.contains(selection.getRangeAt(0).endContainer)) return
            selection.collapseToEnd()
          }
          document.execCommand('insertText', false, block)
        }
      })
      // Checked one by one: in a contentEditable, Chromium turns each '\n' of
      // the block into a new paragraph, so the block itself never matches.
      const missing = placeholders.filter((placeholder) => !ed.contentRef.current.includes(placeholder))
      if (missing.length > 0) {
        const latest = ed.contentRef.current
        const missingBlock = missing.join('\n')
        const textarea = wysiwyg ? null : ed.contentTextareaRef.current
        if (textarea) {
          const end = textarea.selectionEnd ?? latest.length
          flushSync(() => writeContent(`${latest.slice(0, end)}${missingBlock}${latest.slice(end)}`))
          const cursor = end + missingBlock.length
          ed.contentTextareaRef.current?.setSelectionRange(cursor, cursor)
        } else {
          flushSync(() => writeContent(latest.trim().length > 0 ? `${latest}\n${missingBlock}` : missingBlock))
        }
      }

      const richTextWithout = (removed: string[]): string | null =>
        removed.reduce<string | null>(
          (html, placeholder) => (html == null ? null : replacePlaceholderInHtml(html, placeholder, '') ?? html),
          ed.richEditorRef.current?.innerHTML ?? null
        )
      const withoutPlaceholders = (text: string) =>
        placeholders.reduce((rest, placeholder) => replacePlaceholder(rest, placeholder, '') ?? rest, text)

      const titleBefore = ed.title
      let autoTitle: string | null = null
      // The title as the user has it now; one set below for them is undone.
      const userTitle = () => {
        const current = latestEditorRef.current.title
        return current === autoTitle ? titleBefore : current
      }
      // Leave the note (or failed create) behind for a fresh draft. The waits
      // before this are long enough to type in, so carry over what the editor
      // holds now, never what it held before the paste.
      const moveEditsToFreshDraft = () => {
        const title = userTitle()
        const keywords = [...latestKeywordsRef.current]
        const content = withoutPlaceholders(ed.contentRef.current)
        const html = richTextWithout(placeholders)
        writeContentKeepingCaret(content, () => {
          startDraftSession()
          ed.setTitle(title)
          kw.setEditorKeywords(keywords)
          if (content.trim()) writeContent(content, html)
          else if (title.trim() || keywords.length > 0) ed.setIsDirty(true)
        })
      }

      // In the editor while the note is open there, else in the stored note.
      // Leaving a note freezes the editor, then saves it, so allow for both.
      const swapPlaceholder = async (noteId: string, placeholder: string, replacement: string): Promise<boolean> => {
        for (let attempt = 0; attempt < 4; attempt += 1) {
          if (attempt > 0) await new Promise((resolve) => setTimeout(resolve, 400))
          if (!owner.isOwnerCurrent()) return false
          if (String(ed.selectedIdRef.current) === noteId) {
            const next = replacePlaceholder(ed.contentRef.current, placeholder, replacement)
            if (next == null) return false
            const html = replacePlaceholderInHtml(
              ed.richEditorRef.current?.innerHTML ?? '',
              placeholder,
              replacement && markdownToWysiwygHtml(replacement).replace(/^<p>([\s\S]*)<\/p>$/, '$1')
            )
            writeContentKeepingCaret(next, () => writeContent(next, html))
            if (!ed.contentRef.current.includes(placeholder)) return true
          } else if (await swapPlaceholderInStoredNote(noteId, placeholder, replacement)) {
            return true
          }
        }
        return false
      }

      let createdForUpload = false
      if (ed.selectedIdRef.current == null) {
        const draftText = withoutPlaceholders(ed.contentRef.current)
        if (!titleBefore.trim()) {
          // Otherwise the server names the note after the placeholder.
          const generated = draftTitleFromText(draftText) || uploadNames[0].replace(/\.[^.]+$/, '')
          autoTitle = generated
          flushSync(() => ed.setTitle(generated))
        }
        let saved = false
        try {
          saved = Boolean(await ed.saveNoteRef.current?.({ showSuccessMessage: false }))
        } catch {
          saved = false
        }
        if (!owner.isOwnerCurrent()) return
        if (!saved || ed.selectedIdRef.current == null) {
          if (!draftText.trim()) {
            // The failed create carries the placeholder and a later save may
            // replay it; a fresh draft never does.
            moveEditsToFreshDraft()
          } else {
            // A replayed create is followed by a save of this newer text.
            const title = userTitle()
            const content = withoutPlaceholders(ed.contentRef.current)
            const html = richTextWithout(placeholders)
            writeContentKeepingCaret(content, () => {
              ed.setTitle(title)
              writeContent(content, html)
            })
          }
          message.warning(t('option:notesSearch.attachmentSaveFirstWarning', {
            defaultValue: 'Save this note once before adding attachments.'
          }))
          return
        }
        createdForUpload = true
      }

      const noteId = String(ed.selectedIdRef.current)
      let inserted = 0
      let notInserted = 0
      let failed = 0
      const failures: unknown[] = []
      for (const [index, file] of files.entries()) {
        if (!owner.isOwnerCurrent()) return
        const placeholder = placeholders[index]
        let markdown = ''
        const operation = beginNoteMutation()
        try {
          const options = await operation.requestOptions()
          const upload = source === 'paste' ? new File([file], uploadNames[index], { type: file.type }) : file
          const link = await uploadNoteAttachment(noteId, upload, options)
          markdown = toAttachmentMarkdown(link.name, link.url, link.contentType)
        } catch (error) {
          failures.push(error)
        } finally {
          operation.release()
        }
        if (!owner.isOwnerCurrent()) return
        if (!markdown) failed += 1
        const swapped = await swapPlaceholder(noteId, placeholder, markdown)
        if (!owner.isOwnerCurrent()) return
        if (markdown) {
          if (swapped) inserted += 1
          else notInserted += 1
        }
      }

      if (createdForUpload && String(ed.selectedIdRef.current) === noteId && ed.contentRef.current.trim()) {
        // The auto-save stored the placeholder; store what the editor holds now
        // (the image links, or just the user's text if the uploads failed).
        try {
          await ed.saveNoteRef.current?.({ showSuccessMessage: false, trigger: 'auto' })
        } catch {
          // The note stays marked unsaved, as after any failed save.
        }
      } else if (createdForUpload && inserted + notInserted === 0) {
        // Nothing of the user's is in the note's body: put it in Trash and carry
        // on in a fresh draft.
        const outcome = await trashNoteCreatedForUpload(noteId, withoutPlaceholders, owner)
        if (!owner.isOwnerCurrent()) return
        if (outcome === 'trashed' && String(ed.selectedIdRef.current) === noteId) {
          moveEditsToFreshDraft()
        } else if (outcome === 'failed') {
          message.error(t('option:notesSearch.attachmentNoteNotTrashed', {
            defaultValue: 'The new note made for this image could not be moved to Trash. Delete it, or add text to keep it.'
          }))
        }
      }

      if (inserted + notInserted === 0) {
        message.error(describeNotesAttachmentUploadFailures(failures, t))
        return
      }
      if (notInserted > 0) {
        message.info(t('option:notesSearch.attachmentUploadedNotInserted', {
          defaultValue: "Uploaded {{count}} image(s) to this note's Attachments; the placeholder was removed so they were not inserted.",
          count: notInserted
        }))
      }
      if (failed > 0) {
        message.warning(t('option:notesSearch.attachmentUploadPartial', {
          defaultValue: 'Uploaded {{uploaded}} attachment(s); {{failed}} failed.',
          uploaded: inserted + notInserted, failed
        }))
      } else if (inserted > 0) {
        message.success(t('option:notesSearch.attachmentUploadSuccess', {
          defaultValue: 'Uploaded {{count}} attachment(s).', count: inserted
        }))
      }
    },
    [beginNoteMutation, captureNoteMutation, ed, editorDisabled, kw, message, refuseNewNoteAttachment, startDraftSession, swapPlaceholderInStoredNote, t, trashNoteCreatedForUpload]
  )

  const attachments = useNotesAttachments({
    editor: ed,
    authorityScope: notesGraphAuthorityScope,
    editorDisabled: editorInteractionDisabled,
    refuseNewNoteAttachment,
    insertDraftAttachments: insertAttachments,
    beginNoteMutation,
    message,
    t
  })

  const handleMarkdownPaste = React.useCallback(
    (event: React.ClipboardEvent<HTMLTextAreaElement>) => {
      if (editorDisabled) return
      const files = getPastedImageFiles(event.clipboardData)
      if (files.length === 0) return
      event.preventDefault()
      void insertAttachments(files, 'paste')
    },
    [editorDisabled, insertAttachments]
  )

  // WYSIWYG handlers
  const enterWysiwygMode = React.useCallback(() => {
    ed.markdownBeforeWysiwygRef.current = ed.content
    ed.replaceWysiwygHtml(markdownToWysiwygHtml(ed.content))
    ed.setWysiwygSessionDirty(false)
    ed.setEditorInputMode('wysiwyg')
    ed.setEditorCursorIndex(null)
  }, [ed])

  const exitWysiwygMode = React.useCallback(() => {
    const originalMarkdown = ed.markdownBeforeWysiwygRef.current
    if (!ed.wysiwygSessionDirty && originalMarkdown != null && originalMarkdown !== ed.content) {
      ed.setContent(originalMarkdown)
    }
    ed.markdownBeforeWysiwygRef.current = null
    ed.setEditorInputMode('markdown')
    ed.setWysiwygSessionDirty(false)
  }, [ed])

  // ADR-031: a Rich edit would rewrite a note the bridge can't round-trip (tables, code fences),
  // so such a note stays in Markdown, whether Rich was chosen for it or was on when it loaded.
  React.useEffect(() => {
    if (ed.editorInputMode !== 'wysiwyg' || ed.wysiwygSessionDirty) return
    if (richEditKeepsMarkdown(ed.content)) return
    exitWysiwygMode()
    message.info(t('option:notesSearch.richEditWouldRewrite', {
      defaultValue: 'This note stays in Markdown: Rich editing would change its tables, code blocks or line breaks.'
    }))
  }, [ed.content, ed.editorInputMode, ed.wysiwygSessionDirty, exitWysiwygMode, message, t])

  const handleEditorInputModeChange = React.useCallback(
    (nextMode: NotesInputMode) => {
      if (nextMode === ed.editorInputMode) return
      if (nextMode === 'wysiwyg') { enterWysiwygMode(); return }
      setNotesStudioMarkdownOnlyNoticeOpen(false)
      exitWysiwygMode()
      window.requestAnimationFrame(() => {
        const textarea = ed.contentTextareaRef.current
        if (!textarea) return
        textarea.focus()
        const cursor = Math.min(ed.content.length, textarea.selectionStart ?? ed.content.length)
        textarea.setSelectionRange(cursor, cursor)
        ed.setEditorCursorIndex(cursor)
      })
    },
    [ed, enterWysiwygMode, exitWysiwygMode]
  )

  // The user's own input never writes back into the editor: record the HTML
  // and update the Markdown, leaving the DOM (and the caret) alone (NE-01).
  const handleWysiwygInput = React.useCallback(
    (event: React.FormEvent<HTMLDivElement>) => {
      if (editorDisabled) return
      if (event.type === 'input' && event.target instanceof HTMLInputElement && event.target.type === 'checkbox') return
      syncEditableCheckboxes(event.currentTarget)
      const nextHtml = event.currentTarget.innerHTML
      ed.recordWysiwygEditorHtml(nextHtml)
      ed.setWysiwygSessionDirty(true)
      const nextMarkdown = wysiwygHtmlToMarkdown(nextHtml)
      ed.setContentDirty(nextMarkdown)
      ed.setEditorCursorIndex(nextMarkdown.length)
    },
    [ed, editorDisabled]
  )

  const handleWysiwygKeyDown = React.useCallback((event: React.KeyboardEvent<HTMLDivElement>) => {
    if (editorDisabled || event.nativeEvent.isComposing || event.key !== 'Enter' ||
      event.shiftKey || event.ctrlKey || event.altKey || event.metaKey) return
    if (!continueEditableChecklist(event.currentTarget)) return
    event.preventDefault()
    handleWysiwygInput(event)
  }, [editorDisabled, handleWysiwygInput])
  const applySlashEdit = React.useCallback((next: { content: string; cursor: number }) => {
    ed.setContentDirty(next.content)
    ed.setEditorCursorIndex(next.cursor)
    window.requestAnimationFrame(() => {
      const textarea = ed.contentTextareaRef.current
      if (!textarea) return
      textarea.focus()
      textarea.setSelectionRange(next.cursor, next.cursor)
      ed.resizeEditorTextarea()
    })
  }, [ed])
  const slash = useNotesSlashMenu({
    content: ed.content,
    cursorIndex: ed.editorCursorIndex,
    enabled: !editorDisabled && ed.editorInputMode === 'markdown' && ed.editorMode !== 'preview',
    applyEdit: applySlashEdit
  })
  const handleMarkdownEditorKeyDown = useNotesFormattingKeyDown((e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (!slash.handleKeyDown(e)) wl.handleEditorKeyDown(e)
  }, applyMarkdownToolbarAction)

  const handleWysiwygPaste = React.useCallback((event: React.ClipboardEvent<HTMLDivElement>) => {
    if (editorDisabled) return
    const imageFiles = getPastedImageFiles(event.clipboardData)
    if (imageFiles.length > 0) {
      event.preventDefault()
      void insertAttachments(imageFiles, 'paste')
      return
    }
    const plain = event.clipboardData.getData('text/plain')
    if (!plain) return
    event.preventDefault()
    if (typeof document !== 'undefined' && typeof document.execCommand === 'function') {
      document.execCommand('insertText', false, plain)
    }
  }, [editorDisabled, insertAttachments])

  // TOC jump
  const tocContextRef = React.useRef({ selectedId: ed.selectedId, inputMode: ed.editorInputMode })
  tocContextRef.current = { selectedId: ed.selectedId, inputMode: ed.editorInputMode }
  const handleTocJump = React.useCallback(
    (entry: NotesTocEntry) => {
      const context = tocContextRef.current
      const focusTarget = () => {
        if (tocContextRef.current.selectedId !== context.selectedId || tocContextRef.current.inputMode !== context.inputMode) return
        if (ed.editorInputMode === 'wysiwyg') {
          const richEditor = ed.richEditorRef.current
          if (!richEditor) return
          const headingIndex = extractMarkdownHeadings(ed.content).findIndex((heading) => heading.id === entry.id)
          const headingMatch = richEditor.querySelectorAll<HTMLElement>('h1,h2,h3,h4,h5,h6')[headingIndex]
          if (headingMatch) {
            richEditor.focus({ preventScroll: true })
            richEditor.scrollTop += headingMatch.getBoundingClientRect().top - richEditor.getBoundingClientRect().top - richEditor.clientHeight / 2
            const range = document.createRange()
            range.selectNodeContents(headingMatch)
            range.collapse(true)
            const selection = window.getSelection()
            selection?.removeAllRanges()
            selection?.addRange(range)
          }
          return
        }
        const textarea = ed.contentTextareaRef.current
        if (!textarea) return
        const cursor = Math.max(0, Math.min(entry.offset, ed.content.length))
        textarea.focus({ preventScroll: true })
        textarea.setSelectionRange(cursor, cursor)
        revealTextareaOffset(textarea, cursor)
        ed.setEditorCursorIndex(cursor)
      }
      if (ed.editorMode === 'preview') {
        ed.setEditorMode('split')
        window.requestAnimationFrame(focusTarget)
        return
      }
      window.requestAnimationFrame(focusTarget)
    },
    [ed]
  )

  // An unresolved [[Title]] link offers to create that note: start a draft
  // with the title filled in. Saving it resolves the link and adds the backlink.
  const handleCreateNoteFromWikilink = React.useCallback(
    async (linkTitle: string) => {
      if (editorDisabled) return
      const ok = await ed.confirmDiscardIfDirty()
      if (!ok) return
      if (list.listMode !== 'active') list.setListMode('active')
      if (list.listViewMode === 'graph') list.setListViewMode('list')
      if (isMobileViewport) setMobileSidebarOpen(false)
      startDraftSession()
      ed.setTitle(linkTitle)
      ed.setIsDirty(true)
      ed.setSaveIndicator('dirty')
      if (ed.editorMode === 'preview') ed.setEditorMode('edit')
      message.info(
        t('option:notesSearch.wikilinkCreateNoteStarted', {
          defaultValue: 'New note "{{title}}". Save it to complete the link.',
          title: linkTitle
        })
      )
      window.setTimeout(() => {
        ed.contentTextareaRef.current?.focus()
      }, 0)
    },
    [ed, editorDisabled, isMobileViewport, list, message, startDraftSession, t]
  )

  // Preview link click: open a resolved wikilink, or offer to create a missing note.
  // A plain click on an app route (an excerpt's source page) navigates in-app, which
  // also works under the extension's HashRouter; modified clicks keep browser behaviour.
  // Any other path, such as an attachment under /api/, keeps opening in a new tab.
  const handlePreviewLinkClick = React.useCallback(
    (event: React.MouseEvent<HTMLDivElement>) => {
      const target = event.target as HTMLElement | null
      if (!target) return
      const anchor = target.closest('a')
      if (!(anchor instanceof HTMLAnchorElement)) return
      const href = String(anchor.getAttribute('href') || '')
      const wikilink = parseWikilinkHref(href)
      if (!wikilink) {
        const plainClick = event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey
        if (plainClick && isPreviewAppRoute(href)) {
          event.preventDefault()
          navigate(href)
        }
        return
      }
      event.preventDefault()
      if (wikilink.kind === 'create') {
        void handleCreateNoteFromWikilink(wikilink.title)
        return
      }
      void ed.handleSelectNote(wikilink.noteId)
    },
    [ed, handleCreateNoteFromWikilink, navigate]
  )

  const closeNotesStudioCreateModal = React.useCallback(() => {
    setNotesStudioCreateOpen(false)
    setNotesStudioExcerptText('')
    setNotesStudioSelectedExcerpt('')
    setNotesStudioSourceScope('selection')
    setNotesStudioTemplateType('lined')
    setNotesStudioHandwritingMode('accented')
  }, [])

  const handleOpenNotesStudio = React.useCallback(() => {
    if (editorDisabled || ed.selectedId == null) return
    if (ed.isDirty) {
      message.warning(t('option:notesSearch.notesStudioSaveFirstWarning', {
        defaultValue: 'Save this note before opening Notes Studio.'
      }))
      return
    }
    let selectedExcerpt = ''
    if (ed.editorInputMode === 'markdown') {
      const textarea = ed.contentTextareaRef.current
      if (textarea) {
        const start = textarea.selectionStart ?? 0
        const end = textarea.selectionEnd ?? start
        selectedExcerpt = ed.content.slice(start, end)
      }
    } else if (typeof window !== 'undefined') {
      const domSelection = window.getSelection?.()?.toString() || ''
      if (domSelection.trim().length > 0) {
        selectedExcerpt = domSelection
      }
    }
    const fullContent = ed.content
    const hasSelection = selectedExcerpt.trim().length > 0
    if (!hasSelection && fullContent.trim().length === 0) {
      message.warning(t('option:notesSearch.notesStudioContentRequired', {
        defaultValue: 'Add note content before opening Notes Studio.'
      }))
      return
    }
    setNotesStudioMarkdownOnlyNoticeOpen(false)
    setNotesStudioSelectedExcerpt(hasSelection ? selectedExcerpt : '')
    setNotesStudioSourceScope(hasSelection ? 'selection' : 'full')
    setNotesStudioExcerptText(hasSelection ? selectedExcerpt : fullContent)
    setNotesStudioTemplateType('lined')
    setNotesStudioHandwritingMode('accented')
    setNotesStudioCreateOpen(true)
  }, [ed, editorDisabled, message, t])

  const handleNotesStudioScopeChange = React.useCallback(
    (scope: 'selection' | 'full') => {
      setNotesStudioSourceScope(scope)
      setNotesStudioExcerptText(scope === 'selection' && notesStudioSelectedExcerpt.trim() ? notesStudioSelectedExcerpt : ed.content)
    },
    [ed.content, notesStudioSelectedExcerpt]
  )

  const switchNotesStudioToMarkdown = React.useCallback(() => {
    setNotesStudioMarkdownOnlyNoticeOpen(false)
    handleEditorInputModeChange('markdown')
  }, [handleEditorInputModeChange])

  const handleCreateNotesStudio = React.useCallback(async () => {
    if (ed.selectedId == null || !notesStudioExcerptText.trim()) return
    setNotesStudioCreateLoading(true)
    let created = false
    const reportOpenFailure = () => message.warning(t('option:notesSearch.notesStudioCreatedOpenFailed', {
      defaultValue: 'The Notes Studio note was created. Open it from the notes list or reload Notes.'
    }))
    try {
      const studioState = await deriveNoteStudio({
        source_note_id: String(ed.selectedId),
        excerpt_text: notesStudioExcerptText,
        template_type: notesStudioTemplateType,
        handwriting_mode: notesStudioHandwritingMode,
      })
      created = true
      closeNotesStudioCreateModal()
      await list.refetch()
      const opened = await ed.handleSelectNote(studioState.note.id)
      if (!opened) {
        reportOpenFailure()
        return
      }
      setSelectedStudioState(studioState)
      ed.setEditorMode('preview')
    } catch (error) {
      if (created) reportOpenFailure()
      else reportNotesRequestError(error, 'option:notesSearch.notesStudioCreateError', 'Failed to create Notes Studio note.')
    } finally {
      setNotesStudioCreateLoading(false)
    }
  }, [
    closeNotesStudioCreateModal,
    ed,
    list,
    message,
    notesStudioExcerptText,
    notesStudioHandwritingMode,
    notesStudioTemplateType,
    reportNotesRequestError,
    t,
  ])

  const handleRegenerateStudioView = React.useCallback(async () => {
    if (ed.selectedId == null) return
    setNotesStudioRegenerating(true)
    try {
      const selectedNoteId = String(ed.selectedId)
      const refreshed = await regenerateNoteStudio(String(ed.selectedId), {
        current_markdown: String(ed.content || ''),
      })
      const detailReloaded = await ed.loadDetail(selectedNoteId)
      if (!detailReloaded) {
        ed.setTitle(String(refreshed.note.title || ''))
        ed.setContent(String(refreshed.note.content || ''))
        ed.replaceWysiwygHtml(markdownToWysiwygHtml(String(refreshed.note.content || '')))
        ed.setIsDirty(false)
      }
      setSelectedStudioState(refreshed)
      ed.setEditorMode('preview')
    } catch (error) {
      reportNotesRequestError(error, 'option:notesSearch.notesStudioRegenerateError', 'Failed to regenerate Notes Studio view.')
    } finally {
      setNotesStudioRegenerating(false)
    }
  }, [ed, reportNotesRequestError])

  const handleGenerateStudioDiagram = React.useCallback(
    async (diagramType: NotesStudioDiagramType, sourceSectionIds: string[]) => {
      if (ed.selectedId == null) return
      setNotesStudioDiagramGenerating(true)
      try {
        await updateNoteStudioDiagrams(String(ed.selectedId), {
          diagram_type: diagramType,
          source_section_ids: sourceSectionIds
        })
        const refreshed = await getNoteStudioState(String(ed.selectedId))
        setSelectedStudioState(refreshed)
        message.success(
          t('option:notesSearch.notesStudioDiagramUpdated', {
            defaultValue: 'Updated Studio diagram.'
          })
        )
      } catch (error: any) {
        message.error(
          error?.message ||
            t('option:notesSearch.notesStudioDiagramUpdateError', {
              defaultValue: 'Could not update Studio diagram.'
            })
        )
      } finally {
        setNotesStudioDiagramGenerating(false)
      }
    },
    [ed.selectedId, message, t]
  )

  const handleReconcileTasks = React.useCallback(async () => {
    if (ed.selectedId == null || tasksReconciling) return
    setTasksReconciling(true)
    try {
      await reconcileNoteTasks(ed.selectedId)
      await ed.loadDetail(ed.selectedId)
      message.success(
        t('option:notesSearch.taskReconciledSuccess', {
          defaultValue: 'Note tasks reconciled.'
        })
      )
    } catch (error: any) {
      message.error(
        error?.message ||
          t('option:notesSearch.taskReconcileError', {
            defaultValue: 'Could not reconcile note tasks.'
          })
      )
    } finally {
      setTasksReconciling(false)
    }
  }, [ed, message, t, tasksReconciling])

  const dismissAllTaskActivity = React.useCallback(
    async (eventIds: string[]) => {
      for (const eventId of eventIds) {
        await ed.dismissTaskActivity(eventId)
      }
    },
    [ed]
  )

  const handleChatAboutNote = React.useCallback(() => {
    const titlePart = ed.title.trim() ? `"${ed.title.trim()}"` : 'this note'
    const params = new URLSearchParams()
    if (ed.selectedId != null) params.set('noteId', String(ed.selectedId))
    params.set('prompt', `Let's discuss ${titlePart}:\n\n${ed.content.slice(0, 1500)}`)
    navigate(`/chat?${params.toString()}`)
  }, [ed.content, ed.selectedId, ed.title, navigate])

  // Insert an Ask answer, never replacing anything: at the Markdown caret, else at the end.
  // ponytail: the rich editor appends at the end; mapping its caret to Markdown is not worth it yet.
  const handleInsertAskAnswer = React.useCallback((markdown: string) => {
    if (editorDisabled) return
    const current = ed.contentRef.current
    const textarea = ed.editorInputMode === 'wysiwyg' ? null : ed.contentTextareaRef.current
    const at = textarea?.selectionEnd ?? current.length
    const before = current.slice(0, at)
    const after = current.slice(at)
    const lead = before.trim().length > 0 ? (before.endsWith('\n\n') ? '' : before.endsWith('\n') ? '\n' : '\n\n') : ''
    const next = `${before}${lead}${markdown}${after.length === 0 || after.startsWith('\n\n') ? '' : after.startsWith('\n') ? '\n' : '\n\n'}${after}`
    flushSync(() => {
      ed.setContentDirty(next)
      if (ed.editorInputMode === 'wysiwyg') {
        ed.replaceWysiwygHtml(markdownToWysiwygHtml(next))
        ed.setWysiwygSessionDirty(true)
      }
    })
  }, [ed, editorDisabled])

  const handleGenerateQuizFromNote = React.useCallback(() => {
    const params = new URLSearchParams()
    if (ed.selectedId != null) params.set('sourceId', String(ed.selectedId))
    params.set('sourceType', 'note')
    if (ed.title.trim()) params.set('sourceTitle', ed.title.trim())
    navigate(`/quiz?${params.toString()}`)
  }, [ed.selectedId, ed.title, navigate])

  // Flashcards
  const handleGenerateFlashcardsFromNote = React.useCallback(async () => {
    const sourceText = ed.content
    if (!sourceText.trim()) {
      message.warning(t("option:notesSearch.generateFlashcardsEmpty", {
        defaultValue: "Add note content before generating flashcards."
      }))
      return
    }
    try {
      await transferFlashcards(() => ({
        text: sourceText,
        sourceType: "note",
        sourceId: ed.selectedId != null ? String(ed.selectedId) : undefined,
        sourceTitle: ed.title || undefined,
        conversationId: ed.backlinkConversationId || undefined,
        messageId: ed.backlinkMessageId || undefined
      }), { navigate })
    } catch (error) {
      reportNotesTransferError(error, "option:notesSearch.requestErrors.openFlashcards", "Could not open Flashcards.")
    }
  }, [ed, message, navigate, reportNotesTransferError, t, transferFlashcards])

  // The source note and current authority own the entire handoff, including confirmation.
  const linkedChatSourceKey = JSON.stringify([notesGraphAuthorityScope, ed.selectedId, ed.backlinkConversationId, ed.title, ed.content])
  const linkedChatSourceRef = React.useRef(linkedChatSourceKey)
  linkedChatSourceRef.current = linkedChatSourceKey
  const linkedChatRequestRef = React.useRef<AbortController | null>(null)
  React.useEffect(() => () => { linkedChatRequestRef.current?.abort() }, [linkedChatSourceKey])

  // A list row's "From chat" link names its own chat (NL-04); the editor opens the open note's.
  const openLinkedConversation = async (rowConversationId?: string) => {
    const conversationId = rowConversationId ?? ed.backlinkConversationId
    if (!conversationId) {
      message.warning(t("option:notesSearch.noLinkedConversation", { defaultValue: "No linked conversation to open." }))
      return
    }
    const chatState = useStoreMessageOption.getState()
    if (chatState.streaming || chatState.isProcessing || chatState.messages.some(hasUnsavedChatWork)) {
      message.warning(t("option:notesSearch.finishChatBeforeOpening", { defaultValue: "Finish or save the current chat before opening the linked conversation." }))
      return
    }
    const source = captureChatDraftSource(captureSelectionFence?.())
    if (!requestSettingsNavigation("/chat") || !source.isCurrent()) return
    if (!confirmTemporaryChatDiscard(chatState) || !source.isCurrent()) return
    linkedChatRequestRef.current?.abort()
    const controller = new AbortController()
    linkedChatRequestRef.current = controller
    const sourceKey = linkedChatSourceKey
    const isCurrent = () => source.isCurrent() && !controller.signal.aborted && linkedChatRequestRef.current === controller && linkedChatSourceRef.current === sourceKey
    const stopWatchingChat = useStoreMessageOption.subscribe((current, previous) => {
      if (current.serverChatId !== previous.serverChatId || current.historyId !== previous.historyId ||
        current.streaming || current.isProcessing ||
        (current.messages !== previous.messages && current.messages.some(hasUnsavedChatWork))) controller.abort()
    })
    let snapshot: ServicePromptSnapshot | undefined
    let stopWatchingAuthority: (() => void) | undefined
    try {
      ed.setOpeningLinkedChat(true)
      snapshot = await loadServicePromptSnapshot([], { signal: controller.signal })
      snapshot.scopeInvalidatedSignal.addEventListener("abort", () => controller.abort(), { once: true })
      if (!isCurrent() || snapshot.scopeSignal.aborted) return
      stopWatchingAuthority = watchServerChatLoadAuthority(snapshot, controller)
      const okToLeave = await ed.confirmDiscardIfDirty()
      if (!okToLeave || !isCurrent()) return
      const options = { signal: snapshot.scopeSignal, requestScope: snapshot.requestScope }
      const chat = await tldwClient.getChat(conversationId, options)
      if (!isCurrent()) return
      const rows = await fetchAllServerChatMessages(params => tldwClient.listChatMessages(conversationId, { limit: params.limit, offset: params.offset, include_deleted: "false" }, options), { signal: snapshot.scopeSignal })
      if (!isCurrent()) return
      const identity = resolveServerChatAssistantIdentity(chat as unknown as Record<string, unknown>)
      const assistantId = identity.assistantId || (identity.characterId == null ? null : String(identity.characterId))
      const selection = identity.assistantKind && assistantId ? {
        kind: identity.assistantKind, id: assistantId, name: identity.assistantKind === "persona" ? "Persona" : "Assistant",
        metadata: { selectionMode: "tracked" }
      } : null
      // CM-N2: open the chat on its newest path, as the chat page shows it.
      const mappedMessages = mapServerChatMessagesToPlaygroundMessages({ serverMessages: serverChatActivePath(rows).messages, assistantName: selection?.name || "Assistant", characterId: identity.characterId })
      if (await setSelectedAssistant(selection, { isCurrent }) === false) return
      if (!isCurrent()) return
      stopWatchingChat()
      if (selectServerChat(chat, { discardTemporaryConfirmed: true, settingsNavigationConfirmed: true, temporaryChat: false }) === false) return
      usePlaygroundSessionStore.getState().saveSession({
        historyId: null, serverChatId: String(chat.id), scopeKey: snapshot.scopeKey,
        trackedAssistantSelection: selection, trackedAssistantKind: selection?.kind ?? null,
        trackedAssistantId: selection?.id ?? null,
        trackedCharacterId: identity.characterId == null ? null : String(identity.characterId),
        trackedAssistantDisplayName: selection?.name ?? null, trackedAssistantAvatarUrl: null,
        serverChatPersonaMemoryMode: identity.personaMemoryMode, queuedMessages: []
      })
      useStoreMessageOption.getState().setHistory(mappedMessages.map(row => ({ role: row.role, content: row.message })))
      useStoreMessageOption.getState().setMessages(mappedMessages)
      const resolvedLabel = toConversationLabel(chat)
      if (resolvedLabel) rememberConversationLabel(conversationId, resolvedLabel)
    } catch (error) {
      if (isCurrent()) reportNotesRequestError(error, "option:notesSearch.openConversationError", "Could not open the linked chat.")
    } finally {
      stopWatchingChat()
      stopWatchingAuthority?.()
      snapshot?.release()
      if (linkedChatRequestRef.current === controller) {
        linkedChatRequestRef.current = null
        ed.setOpeningLinkedChat(false)
      }
    }
  }

  const openLinkedSource = React.useCallback(
    (sourceId: string, sourceLabel: string) => {
      const parsed = parseSourceNodeId(sourceId)
      const externalRef = parsed?.externalRef || null
      if (externalRef && /^https?:\/\//i.test(externalRef)) {
        if (typeof window !== 'undefined') window.open(externalRef, '_blank', 'noopener,noreferrer')
        return
      }
      if (externalRef) { navigate(`/media?id=${encodeURIComponent(externalRef)}`); return }
      navigate('/media')
      message.info(t('option:notesSearch.sourceNavigationFallback', {
        defaultValue: 'Opened media library for source "{{label}}".', label: sourceLabel
      }))
    },
    [message, navigate, t]
  )

  const openGraphWorkspace = React.useCallback(() => {
    list.setListViewMode('graph')
    list.setPage(1)
  }, [list.setListViewMode, list.setPage])

  // Keyword picker handlers
  const handleKeywordPickerCancel = React.useCallback(() => {
    kw.setKeywordPickerOpen(false)
    ed.restoreFocusAfterOverlayClose(kw.keywordPickerReturnFocusRef.current)
  }, [ed, kw])

  const handleKeywordPickerApply = React.useCallback(() => {
    kw.setKeywordTokens(kw.keywordPickerSelection)
    kw.rememberRecentKeywords(kw.keywordPickerSelection)
    list.setPage(1)
    kw.setKeywordPickerOpen(false)
    ed.restoreFocusAfterOverlayClose(kw.keywordPickerReturnFocusRef.current)
  }, [ed, kw, list])

  const handleKeywordPickerQueryChange = React.useCallback((value: string) => { kw.setKeywordPickerQuery(value) }, [kw])
  const handleKeywordPickerSelectionChange = React.useCallback((vals: string[]) => { kw.setKeywordPickerSelection(vals) }, [kw])
  const handleKeywordPickerSortModeChange = React.useCallback((mode: KeywordPickerSortMode) => { kw.setKeywordPickerSortMode(mode) }, [kw])
  const handleToggleRecentKeyword = React.useCallback((keyword: string) => {
    kw.setKeywordPickerSelection((current) => current.includes(keyword) ? current.filter((entry) => entry !== keyword) : [...current, keyword])
  }, [kw])
  const handleKeywordPickerSelectAll = React.useCallback(() => { kw.setKeywordPickerSelection(kw.availableKeywords) }, [kw])
  const handleKeywordPickerClear = React.useCallback(() => { kw.setKeywordPickerSelection([]) }, [kw])

  // Active filter summary
  const activeFilterSummary = React.useMemo(() => {
    if (!list.hasActiveFilters || list.listMode !== 'active') return null
    const effectiveQuery = list.query.trim() || list.queryInput.trim()
    const details: string[] = []
    if (list.inboxScope) {
      details.push(
        `${t('option:notesSearch.summaryScopeLabel', { defaultValue: 'Scope' })}: ${t('option:notesSearch.viewModeInbox', { defaultValue: 'Inbox' })}`
      )
    }
    if (effectiveQuery) details.push(`${t('option:notesSearch.summaryQueryLabel', { defaultValue: 'Query' })}: "${effectiveQuery}"`)
    if (list.selectedNotebook != null) details.push(`${t('option:notesSearch.summaryNotebookLabel', { defaultValue: 'Saved filter' })}: ${list.selectedNotebook.name}`)
    if (kw.keywordTokens.length > 0) details.push(`${t('option:notesSearch.summaryKeywordsLabel', { defaultValue: 'Tags' })}: ${kw.keywordTokens.join(', ')}`)
    const countText = `${t('option:notesSearch.summaryShowing', { defaultValue: 'Showing' })} ${filteredCount} ${t('option:notesSearch.summaryOf', { defaultValue: 'of' })} ${list.total} ${t('option:notesSearch.summaryNotes', { defaultValue: 'notes' })}`
    return { countText, detailsText: details.join(' + ') }
  }, [kw.keywordTokens, list, t])

  const showLargeListPaginationHint =
    list.listMode === 'active' && list.listViewMode !== 'moodboard' && list.total >= LARGE_NOTES_PAGINATION_THRESHOLD
  const showEditorEmptyState =
    ed.selectedId == null &&
    !hasActiveDraft &&
    !ed.isDirty &&
    ed.title.trim().length === 0 &&
    ed.content.trim().length === 0 &&
    kw.editorKeywords.length === 0

  // Timeline sections
  const timelineSections = React.useMemo(() => {
    if (list.listMode !== 'active') return [] as Array<{ key: string; label: string; notes: NoteListItem[] }>
    return buildNotesTimelineSections(visibleNotes, { unknownLabel: t('option:notesSearch.timelineUnknownDate', { defaultValue: 'Unknown date' }) })
  }, [list.listMode, visibleNotes, t])

  // Search tips
  const searchableTips = React.useMemo(() => [
    { id: 'phrase', text: t('option:notesSearch.searchTipPhrase', { defaultValue: 'Use quotes for phrases, e.g. "project roadmap".' }) },
    { id: 'prefix', text: t('option:notesSearch.searchTipPrefix', { defaultValue: 'Use prefix terms (like analy*) for broader matches.' }) },
    { id: 'and', text: t('option:notesSearch.searchTipAnd', { defaultValue: 'Text query + selected tags are combined with AND.' }) },
    { id: 'in-note', text: t('option:notesSearch.searchTipInNote', { defaultValue: 'To find text inside the open note, use browser Ctrl/Cmd+F.' }) }
  ], [t])

  const filteredSearchTips = React.useMemo(() => {
    const queryLower = list.searchTipsQuery.trim().toLowerCase()
    if (!queryLower) return searchableTips
    return searchableTips.filter((tip) => tip.text.toLowerCase().includes(queryLower))
  }, [list.searchTipsQuery, searchableTips])

  const searchTipsContent = React.useMemo(
    () => (
      <div className="max-w-[300px] space-y-2 text-xs text-text">
        <Input size="small" allowClear placeholder={t('option:notesSearch.searchTipsFilterPlaceholder', { defaultValue: 'Filter tips...' })} value={list.searchTipsQuery} onChange={(event) => list.setSearchTipsQuery(event.target.value)} data-testid="notes-search-tips-filter" />
        <div className="space-y-1">
          {filteredSearchTips.length === 0 ? (
            <Typography.Text type="secondary" className="block text-[11px] text-text-muted" data-testid="notes-search-tips-empty">
              {t('option:notesSearch.searchTipsEmpty', { defaultValue: 'No matching tips.' })}
            </Typography.Text>
          ) : filteredSearchTips.map((tip) => (<div key={tip.id} data-testid={`notes-search-tip-${tip.id}`}>{tip.text}</div>))}
        </div>
      </div>
    ),
    [filteredSearchTips, list.searchTipsQuery, list.setSearchTipsQuery, t]
  )

  // Deep-link support
  const [pendingNoteId, setPendingNoteId] = React.useState<string | null>(null)
  const [sourceRetry, setSourceRetry] = React.useState(0)
  const [sourceResult, setSourceResult] = React.useState<{ id: string; scope: string | null; status: 'opened' | 'cancelled' | 'unavailable' } | null>(null)
  const openSourceNoteRef = React.useRef(ed.openSourceNote)
  openSourceNoteRef.current = ed.openSourceNote

  React.useEffect(() => {
    if (sourceNoteId == null || !isOnline || !notesGraphAuthorityScope) return
    const controller = new AbortController()
    const id = sourceNoteId.trim()
    setSourceResult(null)
    void (async () => {
      const status = await openSourceNoteRef.current(id, controller.signal)
      if (!controller.signal.aborted) setSourceResult({ id: sourceNoteId, scope: notesGraphAuthorityScope, status })
    })()
    return () => controller.abort()
  }, [sourceNoteId, isOnline, notesGraphAuthorityScope, sourceRetry])

  const sourceUnavailable = sourceResult?.id === sourceNoteId && sourceResult.scope === notesGraphAuthorityScope && sourceResult.status === 'unavailable' && ed.selectedId == null

  React.useEffect(() => {
    if (sourceNoteId != null) return
    let cancelled = false
    void (async () => {
      const lastNoteId = await getSetting(LAST_NOTE_ID_SETTING)
      if (!cancelled && lastNoteId) setPendingNoteId(lastNoteId)
    })()
    return () => { cancelled = true }
  }, [sourceNoteId])

  const openPendingNote = ed.handleSelectNote
  const canOpenPendingNote = sourceNoteId == null && !newNoteRequestKey && isOnline &&
    notesGraphAuthorityScope != null && list.listMode === 'active' && Array.isArray(list.data) &&
    ed.selectedId == null && !hasActiveDraft
  React.useEffect(() => {
    if (!canOpenPendingNote || !pendingNoteId) return
    // Consume the pending attempt before rendering the loading and error states.
    setPendingNoteId(null)
    void (async () => {
      if (await openPendingNote(pendingNoteId)) void clearSetting(LAST_NOTE_ID_SETTING)
    })()
  }, [canOpenPendingNote, openPendingNote, pendingNoteId])

  // ⌘K "New note" (XP-06) opens /notes?new=1: start one draft per request once
  // the Notes owner is known, then let the route drop the request.
  const handledNewNoteRequestRef = React.useRef<string | null>(null)
  const loadNewNoteRequestKeyRef = React.useRef<string | null>(newNoteRequestKey)
  React.useEffect(() => {
    if (!newNoteRequestKey) {
      // The route dropped the request. The web build keys locations by
      // address, so the next request may arrive with the same key.
      handledNewNoteRequestRef.current = null
      return
    }
    if (!notesGraphAuthorityScope || handledNewNoteRequestRef.current === newNoteRequestKey) return
    handledNewNoteRequestRef.current = newNoteRequestKey
    // The request in the address at load is handled once the owner is verified, which
    // can be after the user started on the blank draft. That draft is the note asked
    // for: starting another would save the text away or pull focus to the title
    // mid-sentence (R2-WRI-10). Later requests always start a fresh note, and a
    // restored offline draft is not dirty, so it does too.
    const isLoadRequest = newNoteRequestKey === loadNewNoteRequestKeyRef.current
    loadNewNoteRequestKeyRef.current = null
    const focused = document.activeElement
    const engaged =
      ed.isDirty || (focused != null && (focused === ed.contentTextareaRef.current || focused === ed.titleInputRef.current?.input))
    if (isLoadRequest && ed.selectedId == null && engaged) {
      onNewNoteRequestHandled?.(true)
      return
    }
    void startNewNote()
      .catch(() => false)
      .then((started) => onNewNoteRequestHandled?.(started))
  }, [
    ed.contentTextareaRef,
    ed.isDirty,
    ed.selectedId,
    ed.titleInputRef,
    newNoteRequestKey,
    notesGraphAuthorityScope,
    onNewNoteRequestHandled,
    startNewNote
  ])

  React.useEffect(() => {
    if (!isMobileViewport && !wasMobileViewportRef.current) {
      desktopSidebarCollapsedRef.current = sidebarCollapsed
    }
    wasMobileViewportRef.current = isMobileViewport
  }, [isMobileViewport, sidebarCollapsed])

  React.useEffect(() => {
    if (isMobileViewport) { setSidebarCollapsed(true); setMobileSidebarOpen(false); return }
    setMobileSidebarOpen(false)
    setSidebarCollapsed(desktopSidebarCollapsedRef.current)
  }, [isMobileViewport])

  // Keep /notes?view=tasks synchronized with the Tasks scope (ADR-142).
  const prevInitialViewModeRef = React.useRef<string | null | undefined>(initialViewMode)
  // Set while the route has asked for Tasks and the list has not switched yet, so the
  // stale view is not reported back and stripped from the address (R2-TSK-01).
  const routeTasksPendingRef = React.useRef(false)
  React.useEffect(() => {
    const prev = prevInitialViewModeRef.current
    prevInitialViewModeRef.current = initialViewMode
    if (initialViewMode === 'tasks' && list.listViewMode !== 'tasks') {
      if (list.listMode !== 'active') {
        void ed.switchListMode('active')
      }
      routeTasksPendingRef.current = true
      list.setListViewMode('tasks')
    } else if (prev === 'tasks' && initialViewMode == null && list.listViewMode === 'tasks') {
      list.setListViewMode('list')
    }
  }, [initialViewMode]) // eslint-disable-line react-hooks/exhaustive-deps

  React.useEffect(() => {
    if (routeTasksPendingRef.current) {
      if (list.listViewMode !== 'tasks') return
      routeTasksPendingRef.current = false
    }
    onViewModeChange?.(list.listMode === 'active' ? list.listViewMode : 'list')
  }, [list.listMode, list.listViewMode, onViewModeChange])

  // Global keyboard shortcuts
  React.useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return

      // ? — open shortcut help (only when not typing in an input)
      if (event.key === '?' && !event.metaKey && !event.ctrlKey && !event.altKey) {
        if (isEditableTarget(event.target)) return
        event.preventDefault()
        setShortcutHelpOpen(true)
        return
      }

      // Alt+N — create new note
      if (event.altKey && (event.key === 'n' || event.key === 'N') && !event.ctrlKey && !event.metaKey && !event.shiftKey) {
        if (isEditableTarget(event.target)) return
        event.preventDefault()
        void handleNewNote()
        return
      }

      // Alt+Shift+D - duplicate current note or draft
      if (event.altKey && event.shiftKey && !event.ctrlKey && !event.metaKey && (event.key === 'd' || event.key === 'D')) {
        if (isEditableTarget(event.target)) return
        event.preventDefault()
        void duplicateSelectedNote()
        return
      }

      // Ctrl/Cmd+K or Ctrl/Cmd+Shift+F — focus search
      if (
        ((event.ctrlKey || event.metaKey) && event.key === 'k' && !event.shiftKey && !event.altKey) ||
        ((event.ctrlKey || event.metaKey) && event.shiftKey && !event.altKey && (event.key === 'f' || event.key === 'F'))
      ) {
        if (isEditableTarget(event.target)) return
        event.preventDefault()
        focusSearchInput()
        return
      }

      // / — focus search (only when not typing in an input)
      if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey) {
        if (isEditableTarget(event.target)) return
        event.preventDefault()
        focusSearchInput()
        return
      }

      // Ctrl/Cmd+Shift+E/S/P — switch editor mode
      if ((event.ctrlKey || event.metaKey) && event.shiftKey && !event.altKey) {
        if (isEditableTarget(event.target)) return
        if (event.key === 'E' || event.key === 'e') {
          event.preventDefault()
          ed.setEditorMode('edit')
          return
        }
        if (event.key === 'S' || event.key === 's') {
          event.preventDefault()
          ed.setEditorMode('split')
          return
        }
        if (event.key === 'P' || event.key === 'p') {
          event.preventDefault()
          ed.setEditorMode('preview')
          return
        }
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [duplicateSelectedNote, ed.setEditorMode, focusSearchInput, handleNewNote])

  const clearSearchQueryTimeout = list.clearSearchQueryTimeout
  const keywordSearchTimeoutRef = kw.keywordSearchTimeoutRef
  const clearAutosaveTimeout = ed.clearAutosaveTimeout

  // Use stable cleanup handles so debounce timers survive normal re-renders.
  React.useEffect(() => {
    return () => {
      clearSearchQueryTimeout()
      if (keywordSearchTimeoutRef.current != null) clearTimeout(keywordSearchTimeoutRef.current)
      clearAutosaveTimeout()
    }
  }, [clearAutosaveTimeout, clearSearchQueryTimeout, keywordSearchTimeoutRef])

  const handleSkipLinkActivate = React.useCallback(
    (targetId: string) => (event: React.MouseEvent<HTMLAnchorElement>) => {
      event.preventDefault()
      const sidebarHidden = isMobileViewport ? !mobileSidebarOpen : sidebarCollapsed
      if (targetId === NOTES_LIST_REGION_ID && sidebarHidden) {
        if (isMobileViewport) setMobileSidebarOpen(true)
        else setSidebarCollapsed(false)
      }
      window.requestAnimationFrame(() => {
        const target = document.getElementById(targetId) as HTMLElement | null
        if (!target) return
        if (targetId !== NOTES_LIST_REGION_ID || !focusActiveNotesListRow(target)) target.focus()
        if (typeof window !== 'undefined') window.location.hash = targetId
      })
    },
    [isMobileViewport, mobileSidebarOpen, sidebarCollapsed]
  )

  // The Undo offer sits in the page flow, above the notes list where the
  // notes were, or above the editor while the list is hidden (XP-17 review).
  const notesListVisible = isMobileViewport ? mobileSidebarOpen : !sidebarCollapsed
  const notesUndoBanner = (
    <InlineUndoBanner
      undo={notesUndo}
      testId="notes-undo"
      className="mx-3 my-2 flex-shrink-0"
      onReturnFocus={() => {
        const list = document.getElementById(NOTES_LIST_REGION_ID)
        if (notesListVisible && list && !focusActiveNotesListRow(list)) list.focus()
        else if (!notesListVisible) document.getElementById(NOTES_EDITOR_REGION_ID)?.focus()
      }}
    />
  )

  return (
    <div className="relative flex h-full min-h-0 w-full flex-1 bg-bg p-2 sm:p-4" data-testid="notes-page-frame">
      <h1 className="sr-only">{t('option:notesSearch.headerLabel', { defaultValue: 'Notes' })}</h1>
      {LeaveGuard ? <LeaveGuard when={ed.leaveGuard.when} onLeave={ed.leaveGuard.onLeave} /> : null}
      <a href={`#${NOTES_LIST_REGION_ID}`} onClick={handleSkipLinkActivate(NOTES_LIST_REGION_ID)} className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded-md focus:border focus:border-border focus:bg-surface focus:px-3 focus:py-2 focus:text-sm focus:text-text focus:shadow">
        {t('option:notesSearch.skipToNotesList', { defaultValue: 'Skip to notes list' })}
      </a>
      <a href={`#${NOTES_EDITOR_REGION_ID}`} onClick={handleSkipLinkActivate(NOTES_EDITOR_REGION_ID)} className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-12 focus:z-50 focus:rounded-md focus:border focus:border-border focus:bg-surface focus:px-3 focus:py-2 focus:text-sm focus:text-text focus:shadow">
        {t('option:notesSearch.skipToEditor', { defaultValue: 'Skip to editor' })}
      </a>
      <p id={NOTES_SHORTCUTS_SUMMARY_ID} className="sr-only">
        {t('option:notesSearch.shortcutSummaryText', { defaultValue: 'Keyboard shortcuts: Ctrl or Command plus S to save, question mark to open keyboard shortcuts help, Escape to close dialogs.' })}
      </p>
      {isMobileViewport && mobileSidebarOpen && (
        <button type="button" aria-label={t('option:notesSearch.closeMobileSidebar', { defaultValue: 'Close notes list' })} data-testid="notes-mobile-sidebar-backdrop" tabIndex={-1} aria-hidden="true" className="absolute inset-0 z-30 bg-black/35" onClick={() => setMobileSidebarOpen(false)} />
      )}
      <NotesSidebar
        isMobileViewport={isMobileViewport}
        mobileSidebarOpen={mobileSidebarOpen}
        sidebarCollapsed={sidebarCollapsed}
        listMode={list.listMode}
        listViewMode={list.listViewMode}
        inboxScope={list.inboxScope}
        page={list.page}
        pageSize={list.pageSize}
        total={list.total}
        sortOption={list.sortOption}
        sortBestMatchAvailable={list.bestMatchAvailable}
        selectedId={ed.selectedId}
        visibleNotes={visibleNotes}
        filteredCount={filteredCount}
        timelineSections={timelineSections}
        recentNotes={ed.recentNotes}
        pinnedNoteIds={ed.pinnedNoteIds}
        pinnedNoteIdSet={ed.pinnedNoteIdSet}
        queryInput={list.queryInput}
        hasActiveFilters={list.hasActiveFilters}
        activeFilterSummary={activeFilterSummary}
        keywordTokens={kw.keywordTokens}
        keywordOptions={kw.keywordOptions}
        availableKeywords={kw.availableKeywords}
        tagMatch={list.tagMatch}
        tagMatchApplies={list.tagMatchApplies}
        onTagMatchChange={(match) => {
          list.setTagMatch(match)
          list.setPage(1)
        }}
        notebookOptions={list.notebookOptions}
        selectedNotebookId={list.selectedNotebookId}
        selectedNotebook={list.selectedNotebook}
        moodboards={list.moodboards}
        selectedMoodboardId={list.selectedMoodboardId}
        selectedMoodboard={list.selectedMoodboard}
        isMoodboardsFetching={list.isMoodboardsFetching}
        moodboardListError={list.moodboardListError}
        retryMoodboards={() => {
          void list.refetchMoodboards()
        }}
        moodboardTotalPages={list.moodboardTotalPages}
        moodboardCanGoPrev={list.moodboardCanGoPrev}
        moodboardCanGoNext={list.moodboardCanGoNext}
        moodboardRangeStart={list.moodboardRangeStart}
        moodboardRangeEnd={list.moodboardRangeEnd}
        bulkSelectedIds={list.bulkSelectedIds}
        searchTipsContent={searchTipsContent}
        query={list.query}
        isFetching={list.isFetching}
        isPlaceholderData={list.isPlaceholderData}
        listLoaded={Array.isArray(list.data)}
        hasListError={list.isError}
        listErrorMessage={list.listErrorMessage}
        isStaleResults={list.isError && Array.isArray(list.data) && list.data.length > 0}
        isOnline={isOnline}
        demoEnabled={demoEnabled}
        capsLoading={capsLoading}
        capabilities={capabilities || null}
        queuedOfflineDraftCount={ed.queuedOfflineDraftCount}
        showLargeListPaginationHint={showLargeListPaginationHint}
        conversationLabelById={conversationLabelById}
        importSubmitting={imp.importSubmitting}
        exportProgress={exp.exportProgress}
        cancelExport={exp.cancelExport}
        setMobileSidebarOpen={setMobileSidebarOpen}
        setListViewMode={list.setListViewMode}
        setInboxScope={list.setInboxScope}
        setPage={list.setPage}
        setPageSize={list.setPageSize}
        setSortOption={list.setSortOption}
        setQueryInput={list.setQueryInput}
        searchInputRef={searchInputRef}
        setSelectedMoodboardId={list.setSelectedMoodboardId}
        setSelectedNotebookId={list.setSelectedNotebookId}
        setSearchTipsQuery={list.setSearchTipsQuery}
        retryList={() => {
          void list.refetch()
        }}
        handleNewNote={handleNewNote}
        switchListMode={ed.switchListMode}
        handleSelectNote={async (id) => {
          await ed.handleSelectNote(id)
        }}
        handleOpenNoteFromKeyboard={listKeyboard.openNoteAndFocusEditor}
        handleClearFilters={list.handleClearFilters}
        handleKeywordFilterSearch={kw.handleKeywordFilterSearch}
        handleKeywordFilterChange={kw.handleKeywordFilterChange}
        handleToggleBulkSelection={(id, checked, shiftKey) => {
          list.handleToggleBulkSelection(id, checked, shiftKey, orderedVisibleNoteIds)
        }}
        clearSearchQueryTimeout={list.clearSearchQueryTimeout}
        setQuery={list.setQuery}
        openKeywordPicker={kw.openKeywordPicker}
        createNotebookFromCurrentKeywords={list.createNotebookFromCurrentKeywords}
        removeSelectedNotebook={list.removeSelectedNotebook}
        migrateSelectedNotebookToMoodboard={list.migrateSelectedNotebookToMoodboard}
        createMoodboard={list.createMoodboard}
        renameMoodboard={list.renameMoodboard}
        deleteMoodboard={list.deleteMoodboard}
        addNoteToMoodboard={list.addNoteToMoodboard}
        removeNoteFromMoodboard={list.removeNoteFromMoodboard}
        updateMoodboardRules={list.updateMoodboardRules}
        clearBulkSelection={list.clearBulkSelection}
        exportSelectedBulk={exp.exportSelectedBulk}
        addTagsToSelectedBulk={addTagsToSelectedBulk}
        deleteSelectedBulk={deleteSelectedBulk}
        toggleNotePinned={ed.toggleNotePinned}
        restoreNote={restoreNote}
        purgeNote={purgeDeletedNote}
        emptyTrash={emptyTrash}
        restoreSelectedBulk={restoreSelectedBulk}
        trashQuery={list.trashQuery}
        setTrashQuery={list.setTrashQuery}
        openLinkedChat={(conversationId) => { void openLinkedConversation(conversationId) }}
        bulkSelection={list.bulkSelectionControls}
        bulkRun={{
          progress: bulkRun.progress,
          failures: bulkRun.failures,
          onCancel: bulkRun.cancel,
          onRetryFailures: retryBulkFailures,
          onDismissFailures: bulkRun.dismissFailures
        }}
        exportAll={exp.exportAll}
        exportAllCSV={exp.exportAllCSV}
        exportAllJSON={exp.exportAllJSON}
        openImportPicker={imp.openImportPicker}
        onSyncFolder={() => navigate(buildSourcesNewPath({ preset: "notes-folder-sync" }))}
        resetEditor={resetEditorToEmptyState}
        renderKeywordLabelWithFrequency={kw.renderKeywordLabelWithFrequency}
        onOpenSettings={() => navigate('/settings/tldw')}
        onOpenHealth={() => navigate('/settings/health')}
        undoBanner={notesListVisible ? notesUndoBanner : undefined}
      />
      {!isMobileViewport && (
        <button
          onClick={() => setSidebarCollapsed(!sidebarCollapsed)}
          className="relative h-full w-6 bg-surface border-y border-r border-border hover:bg-surface2 flex items-center justify-center group transition-colors motion-reduce:transition-none rounded-r-lg"
          aria-label={sidebarCollapsed ? t('option:notesSearch.expandSidebar', { defaultValue: 'Expand notes sidebar' }) : t('option:notesSearch.collapseSidebar', { defaultValue: 'Collapse notes sidebar' })}
          aria-expanded={!sidebarCollapsed}
          aria-controls={NOTES_LIST_REGION_ID}
          data-testid="notes-desktop-sidebar-toggle"
        >
          <div className="flex items-center justify-center w-full h-full">
            {sidebarCollapsed ? <ChevronRight className="w-4 h-4 text-text-subtle group-hover:text-text" /> : <ChevronLeft className="w-4 h-4 text-text-subtle group-hover:text-text" />}
          </div>
        </button>
      )}
      {sourceUnavailable ? (
        <section className="flex min-w-0 flex-1 flex-col items-center justify-center gap-3 p-6 text-center" aria-label="Linked note unavailable">
          <div role="alert">This linked note is unavailable. It may have been deleted or may belong to another account.</div>
          <p>Choose a note from the list, or retry opening this source.</p>
          <Button onClick={() => setSourceRetry(value => value + 1)}>Retry source</Button>
          <Button onClick={() => { setSourceResult(null); void handleNewNote() }}>Create note</Button>
        </section>
      ) : list.listMode === 'active' && list.listViewMode === 'graph' ? (
        <NotesGraphWorkspace
          authorityScope={notesGraphAuthorityScope}
          isOnline={isOnline}
          initialFocusNoteId={graphInitialFocusNoteId}
          selectedNoteId={authoritySelectedId}
          hasActiveNotes={hasActiveNotes}
          isMobileViewport={isMobileViewport}
          onOpenSidebar={() => setMobileSidebarOpen(true)}
          onSelectNote={(noteId) => ed.handleSelectNote(noteId)}
          onCreateNote={() => {
            void handleNewNote()
          }}
          notePreview={ed.selectedId == null ? null : { noteId: String(ed.selectedId), title: ed.title, content: ed.content, loading: ed.loadingDetail }}
          onOpenInEditor={() => { list.setListViewMode('list'); listKeyboard.focusEditorSoon() }}
          tagOptions={kw.availableKeywords}
          persistedState={graphPersistedStateRef.current}
          onPersistState={(nextState) => {
            graphPersistedStateRef.current = nextState
          }}
        />
      ) : list.listMode === 'active' && list.listViewMode === 'tasks' ? (
        <NotesTasksWorkspace
          isOnline={isOnline}
          notes={visibleNotes}
          selectedNoteId={ed.selectedId}
          onSelectNote={(noteId) => {
            list.setListViewMode('list')
            return ed.handleSelectNote(noteId)
          }}
          onRefreshNotes={async (mutatedNoteId) => {
            await list.refetch()
            if (
              ed.selectedId != null &&
              !ed.isDirty &&
              (mutatedNoteId == null || String(mutatedNoteId) === String(ed.selectedId))
            ) {
              await ed.loadDetail(ed.selectedId)
            }
          }}
          onBackToNotes={() => {
            list.setListViewMode('list')
            listKeyboard.focusEditorSoon()
          }}
        />
      ) : list.listMode === 'trash' && showEditorEmptyState ? (
        <NotesTrashGuidance isMobileViewport={isMobileViewport} retentionDays={list.trashRetentionDays} onShowTrashList={() => setMobileSidebarOpen(true)} onBackToNotes={() => { void ed.switchListMode('active') }} />
      ) : (
      <NotesEditorPane
        undoBanner={notesListVisible ? undefined : notesUndoBanner}
        isMobileViewport={isMobileViewport}
        setMobileSidebarOpen={setMobileSidebarOpen}
        mobileSidebarOpen={mobileSidebarOpen}
        selectedId={ed.selectedId}
        showEmptyState={showEditorEmptyState}
        title={ed.title}
        content={ed.content}
        editorDisabled={editorInteractionDisabled}
        saveUnavailableReason={saveUnavailable
          ? t('option:notesSearch.saveOwnerUnverified', {
              defaultValue: 'Saving is unavailable until your account is verified'
            })
          : null}
        isDirty={ed.isDirty}
        isOnline={isOnline}
        notesServerUnavailable={list.isError && isNotesServerUnavailableError(list.error)}
        onRetryServerUnavailable={() => {
          void list.refetch()
        }}
        onReloadNote={() => {
          if (ed.selectedId != null) void ed.loadDetail(ed.selectedId)
        }}
        onReconcileTasks={() => {
          void handleReconcileTasks()
        }}
        tasksReconciling={tasksReconciling}
        loadingDetail={ed.loadingDetail}
        saving={ed.saving}
        backlinkConversationId={ed.backlinkConversationId}
        backlinkConversationLabel={backlinkConversationLabel}
        backlinkMessageId={ed.backlinkMessageId}
        noteRelations={noteRelations}
        noteNeighborsLoading={noteNeighborsLoading}
        noteNeighborsError={noteNeighborsError}
        noteNeighborsUnavailable={noteNeighborsUnavailable}
        noteNeighborsState={noteNeighborsState}
        noteNeighborsRequestKey={noteNeighborsOwner}
        onRequestNeighbors={() => setNeighborsIntent((current) => ({ ...current, requested: true }))}
        connectionsMemory={connectionsMemory}
        onRetryNeighbors={noteNeighborsUnavailable ? undefined : () => {
          void refetchNoteNeighbors()
        }}
        onRecheckNeighborsAccess={noteNeighborsUnavailable ? recheckNeighborsAccess : undefined}
        selectedNotePinned={ed.selectedNotePinned}
        editorMode={ed.editorMode}
        editorInputMode={ed.editorInputMode}
        openingLinkedChat={ed.openingLinkedChat}
        editorKeywords={kw.editorKeywords}
        keywordOptions={kw.keywordOptions}
        saveIndicator={ed.saveIndicator}
        announceSavedStatus={ed.announceSavedStatus}
        saveIssue={ed.saveIssue}
        saveStatusDetail={ed.saveStatusDetail}
        selectedLastSavedAt={ed.selectedLastSavedAt}
        offlineStatusText={ed.offlineStatusText}
        currentOfflineDraft={ed.currentOfflineDraft}
        monitoringNotice={ed.monitoringNotice}
        monitoringNoticeClasses={ed.monitoringNoticeClasses}
        noteTasks={ed.noteTasks}
        taskReconciliation={ed.taskReconciliation}
        taskActivityEvents={ed.taskActivityEvents}
        taskConflictNotice={ed.taskConflictNotice}
        titleSuggestionLoading={ed.titleSuggestionLoading}
        canSwitchTitleStrategy={ed.canSwitchTitleStrategy}
        effectiveTitleSuggestStrategy={ed.effectiveTitleSuggestStrategy}
        titleStrategyOptions={ed.titleStrategyOptions}
        studioBadgeLabel={effectiveStudioState || currentNoteStudioSummary ? t('option:notesSearch.notesStudioAction', {
          defaultValue: 'Notes Studio'
        }) : null}
        showStudioMarkdownOnlyNotice={notesStudioMarkdownOnlyNoticeOpen}
        selectedStudioState={effectiveStudioState}
        studioPaperSize={selectedStudioPaperSize}
        onStudioPaperSizeChange={setSelectedStudioPaperSize}
        onRegenerateStudioView={() => {
          void handleRegenerateStudioView()
        }}
        studioRegenerating={notesStudioRegenerating}
        onGenerateStudioDiagram={(diagramType, sourceSectionIds) => {
          void handleGenerateStudioDiagram(diagramType, sourceSectionIds)
        }}
        studioDiagramGenerating={notesStudioDiagramGenerating}
        setTitleSuggestStrategy={ed.setTitleSuggestStrategy}
        manualLinkTargetId={ed.manualLinkTargetId}
        setManualLinkTargetId={ed.setManualLinkTargetId}
        manualLinkSaving={ed.manualLinkSaving}
        manualLinkOptions={manualLinkOptions}
        manualLinkDeletingEdgeId={ed.manualLinkDeletingEdgeId}
        assistLoadingAction={ed.assistLoadingAction}
        canUndoAssist={ed.canUndoAssist}
        undoAssist={ed.undoAssist}
        shouldShowToc={wl.shouldShowToc}
        tocEntries={wl.tocEntries}
        previewContent={wl.previewContent}
        usesLargePreviewGuardrails={wl.usesLargePreviewGuardrails}
        largePreviewReady={wl.largePreviewReady}
        wysiwygHtml={ed.wysiwygHtml}
        wysiwygRevision={ed.wysiwygRevision}
        activeWikilinkQuery={wl.activeWikilinkQuery}
        wikilinkSuggestions={wl.wikilinkSuggestions}
        wikilinkCandidates={wl.wikilinkCandidates}
        wikilinkServerCandidates={wl.serverWikilinkCandidates}
        onRichWikilinkQueryChange={wl.setRichWikilinkQueryText}
        wikilinkSuggestionDisplayCounts={wl.wikilinkSuggestionDisplayCounts}
        wikilinkSelectionIndex={wl.wikilinkSelectionIndex}
        onCreateNoteFromWikilink={(noteTitle) => {
          void handleCreateNoteFromWikilink(noteTitle)
        }}
        onSearchManualLinks={setManualLinkSearchQuery}
        canSearchMoreNotes={list.total > 1}
        onChatAboutNote={handleChatAboutNote}
        onInsertAskAnswer={handleInsertAskAnswer}
        onOpenNote={(noteId) => { void ed.handleSelectNote(noteId) }}
        onGenerateQuiz={handleGenerateQuizFromNote}
        onOpenTasksWorkspace={() => {
          list.setListViewMode('tasks')
          list.setPage(1)
        }}
        attachmentsSlot={
          ed.selectedId != null ? (
            <NotesAttachmentsPanel
              noteId={ed.selectedId}
              isOnline={isOnline}
              disabled={editorInteractionDisabled}
              onUploadAttachment={attachments.openAttachmentPicker}
            />
          ) : null
        }
        metricSummaryText={ed.metricSummaryText}
        provenanceSummaryText={ed.provenanceSummaryText}
        sourceHistory={ed.originalMetadata}
        onRestoreSourceHistory={ed.originalMetadata?.knowledge_provenance_state === 'deleted'
          ? () => { void ed.saveNote({ restoreProvenance: true, showSuccessMessage: true }) } : undefined}
        queuedOfflineDraftCount={ed.queuedOfflineDraftCount}
        titleInputRef={ed.titleInputRef}
        contentTextareaRef={ed.contentTextareaRef}
        richEditorRef={ed.richEditorRef}
        attachmentInputRef={ed.attachmentInputRef}
        setTitle={ed.setTitle}
        setIsDirty={ed.setIsDirty}
        setSaveIndicator={ed.setSaveIndicator}
        setMonitoringNotice={ed.setMonitoringNotice}
        toggleTaskCheckboxLocal={ed.toggleTaskCheckboxLocal}
        toggleTaskCheckboxStatus={ed.toggleTaskCheckboxStatus}
        dismissTaskActivity={ed.dismissTaskActivity}
        dismissAllTaskActivity={dismissAllTaskActivity}
        inspectTaskActivity={ed.inspectTaskActivity}
        setEditorMode={ed.setEditorMode}
        setEditorKeywords={kw.setEditorKeywords}
        setEditorCursorIndex={ed.setEditorCursorIndex}
        setShortcutHelpOpen={setShortcutHelpOpen}
        markManualEdit={ed.markManualEdit}
        suggestTitle={ed.suggestTitle}
        openLinkedConversation={openLinkedConversation}
        openLinkedSource={openLinkedSource}
        handleNewNote={handleNewNote}
        duplicateSelectedNote={duplicateSelectedNote}
        toggleNotePinned={ed.toggleNotePinned}
        copySelected={exp.copySelected}
        handleGenerateFlashcardsFromNote={handleGenerateFlashcardsFromNote}
        handleCreateStudyPackFromNote={handleCreateStudyPackFromNote}
        handleOpenNotesStudio={handleOpenNotesStudio}
        exportSelected={exp.exportSelected}
        saveNote={ed.saveNote}
        retrySave={ed.retrySave}
        keepMyVersion={ed.keepMyVersion}
        takeTheirVersion={ed.takeTheirVersion}
        copyMyText={ed.copyMyText}
        loadLatestVersion={ed.loadLatestVersion}
        saveAndStartNew={saveAndStartNew}
        deleteNote={async () => {
          await deleteNote()
        }}
        handleSelectNote={async (id) => {
          await ed.handleSelectNote(id)
        }}
        recentNotes={ed.recentNotes}
        openGraphWorkspace={openGraphWorkspace}
        createManualLink={createManualLink}
        removeManualLink={removeManualLink}
        debouncedLoadKeywordSuggestions={kw.debouncedLoadKeywordSuggestions}
        renderKeywordLabelWithFrequency={kw.renderKeywordLabelWithFrequency}
        handleEditorInputModeChange={handleEditorInputModeChange}
        applyMarkdownToolbarAction={applyMarkdownToolbarAction}
        captureToolbarSelection={captureToolbarSelection}
        openAttachmentPicker={attachments.openAttachmentPicker}
        openUploadedAttachments={attachments.openUploadedAttachments}
        handleAttachmentInputChange={attachments.handleAttachmentInputChange}
        runAssistAction={ed.runAssistAction}
        switchStudioNoticeToMarkdown={switchNotesStudioToMarkdown}
        dismissStudioMarkdownOnlyNotice={() => setNotesStudioMarkdownOnlyNoticeOpen(false)}
        handleTocJump={handleTocJump}
        handlePreviewLinkClick={handlePreviewLinkClick}
        handleWysiwygInput={handleWysiwygInput}
        handleWysiwygKeyDown={handleWysiwygKeyDown}
        handleWysiwygPaste={handleWysiwygPaste}
        handleMarkdownPaste={handleMarkdownPaste}
        handleEditorChange={handleEditorChange}
        handleEditorKeyDown={handleMarkdownEditorKeyDown}
        handleEditorSelectionUpdate={handleEditorSelectionUpdate}
        applyWikilinkSuggestion={wl.applyWikilinkSuggestion}
        slashMenu={slash}
      />
      )}
      {attachments.attachmentDialog && <NotesAttachmentDialog {...attachments.attachmentDialog} />}
      <NotesStudioCreateModal
        open={notesStudioCreateOpen}
        excerptText={notesStudioExcerptText}
        templateType={notesStudioTemplateType}
        handwritingMode={notesStudioHandwritingMode}
        sourceScope={notesStudioSourceScope}
        hasSelection={notesStudioSelectedExcerpt.trim().length > 0}
        loading={notesStudioCreateLoading}
        onClose={closeNotesStudioCreateModal}
        onTemplateChange={setNotesStudioTemplateType}
        onHandwritingChange={setNotesStudioHandwritingMode}
        onSourceScopeChange={handleNotesStudioScopeChange}
        onExcerptChange={setNotesStudioExcerptText}
        onSubmit={() => {
          void handleCreateNotesStudio()
        }}
      />
      <input ref={imp.importInputRef} type="file" multiple accept=".json,.md,.markdown,.txt,application/json,text/markdown,text/plain" className="hidden" data-testid="notes-import-input" onChange={(event) => { void imp.handleImportInputChange(event) }} />
      {deferredOverlaysMounted && (
        <React.Suspense fallback={null}>
          <LazyNotesManagerOverlays
            kw={kw}
            imp={imp}
            isOnline={isOnline}
            shortcutHelpOpen={shortcutHelpOpen}
            setShortcutHelpOpen={setShortcutHelpOpen}
            handleKeywordPickerCancel={handleKeywordPickerCancel}
            handleKeywordPickerApply={handleKeywordPickerApply}
            handleKeywordPickerSortModeChange={handleKeywordPickerSortModeChange}
            handleToggleRecentKeyword={handleToggleRecentKeyword}
            handleKeywordPickerQueryChange={handleKeywordPickerQueryChange}
            handleKeywordPickerSelectionChange={handleKeywordPickerSelectionChange}
            handleKeywordPickerSelectAll={handleKeywordPickerSelectAll}
            handleKeywordPickerClear={handleKeywordPickerClear}
            t={t}
          />
        </React.Suspense>
      )}
    </div>
  )
}

export default NotesManagerPage
