import { isDefinitiveWriteRejection, isNotesProvenancePolicyUnavailable, NOTES_PROVENANCE_UNAVAILABLE_MESSAGE } from "@/services/tldw/api-error"
import {
  type KnowledgeNoteHead,
  knowledgeNoteHead,
  resolveKnowledgeNoteProvenance,
  knowledgeNoteWriteFields,
  retainKnowledgeNoteProvenance,
  stripKnowledgeNoteProvenance
} from '@/utils/knowledge-note-provenance'
import React from 'react'
import { decodeNotesLanguageCapability, NOTES_LANGUAGE_CAPABILITIES_PATH } from '@/services/note-language-capability'
import type { InputRef } from 'antd'
import { Button, Modal } from 'antd'
import type { MessageInstance } from 'antd/es/message/interface'
import type { QueryClient } from '@tanstack/react-query'
import { useQuery } from '@tanstack/react-query'
import { bgRequest, type BgRequestInit } from '@/services/background-proxy'
import { useCallerCapabilities } from '@/hooks/useCallerCapabilities'
import { tldwAuth } from '@/services/tldw/TldwAuth'
import type { ServicePromptTargetConfig, TldwConfig } from '@/services/tldw/TldwApiClient'
import { connectionAuthoritiesMatch, deriveSingleUserApiKeyCredentialScope } from '@/services/chat-surface-scope'
import {
  listNoteTasks,
  listTaskActivity,
  markTaskActivityRead,
  setNoteTaskStatus,
  type NoteTask,
  type NoteTaskActivityEvent,
  type NoteTaskReconciliationSummary,
} from '@/services/notes-tasks'
import { getSetting, setSetting, clearSetting } from '@/services/settings/registry'
import type { TaskChecklistTogglePayload } from '@/components/Notes/TaskChecklistPreview'
import { toggleChecklistItemMarker } from '@/components/Notes/task-markdown'
import {
  LAST_NOTE_ID_SETTING,
  NOTES_RECENT_OPENED_SETTING,
  NOTES_PINNED_IDS_SETTING,
  NOTES_TITLE_SUGGEST_STRATEGY_SETTING,
  type NotesRecentOpenedEntry,
  type NotesTitleSuggestStrategy,
} from '@/services/settings/ui-settings'
import type { ConfirmDangerOptions } from '@/components/Common/confirm-danger'
import type {
  SaveNoteOptions,
  SaveIndicatorState,
  SaveRecoveryNotice,
  NotesEditorMode,
  NotesInputMode,
  OfflineDraftEntry,
  OfflineDraftSyncResult,
  RemoteVersionInfo,
  NotesAssistAction,
  EditProvenanceState,
  MonitoringAlertSeverity,
  MonitoringNoticeState,
  MarkdownToolbarAction,
  NotesTitleSettingsResponse,
  KeywordSyncWarning,
} from '../notes-manager-types'
import {
  INITIAL_NOTE_SAVE_STATE,
  NOTE_SAVE_OWNER_ERROR_CODE,
  canStartNoteSave,
  classifyNoteSaveError,
  isRetryableNoteSaveFailure,
  nextAutosaveDelayMs,
  noteSaveIssueKind,
  toSaveIndicator,
  transitionNoteSave,
  type NoteSaveEvent,
  type NoteSaveFailure,
  type NoteSaveState,
  type NoteSaveTrigger,
} from '../notes-save-machine'
import {
  extractBacklink,
  extractKeywords,
  toNoteVersion,
  toNoteLastModified,
  toKeywordSyncWarning,
  NOTES_OFFLINE_DRAFT_QUEUE_STORAGE_KEY,
  NOTES_OFFLINE_NEW_DRAFT_KEY,
  isNotesNewDraftKey,
  isEditorSaveShortcutContext,
  normalizeOfflineDraftQueue,
  isCompleteNoteSourceAcknowledgement,
  isValidNoteLanguage,
  isSurfaceOfflineDraft,
  writeNotesEditorOfflineDraftQueue,
  NOTES_TITLE_STRATEGIES,
  normalizeNotesTitleStrategy,
  deriveAllowedTitleStrategies,
  markdownToWysiwygHtml,
  notesEditorMaxHeight,
  wysiwygHtmlToMarkdown,
  EMPTY_WYSIWYG_HTML,
  buildSummaryDraft,
  buildOutlineDraft,
  NOTE_ASSIST_STOP_WORDS,
  toAttachmentMarkdown,
} from '../notes-manager-utils'
import type { NoteStudioDocumentSummary } from '../notes-studio-types'
import { buildSingleNoteCopyText } from '../export-utils'
import { notesAuthoritySetting } from '../notes-authority-storage'
import { useNotesAuthorityState } from './useNotesAuthorityState'
import { createNotesGraphAuthorityScope } from './useNotesGraphAuthorityScope'
import type { NoteRenamedEvent } from './useNotesWikilinkRename'
import { useNotesListSaveRefresh } from './useNotesListSaveRefresh'
import { suggestNoteKeywords } from '../notes-keyword-suggestions'

type ConfirmDanger = (options: ConfirmDangerOptions) => Promise<boolean>
export type NotesOwnedRequestOptions = {
  servicePromptConfig: ServicePromptTargetConfig
  abortSignal: AbortSignal
  headers: Record<string, string>
}

export interface UseNotesEditorStateDeps {
  authorityScope?: string | null
  connectionConfig?: TldwConfig | null
  isOnline: boolean
  isMobileViewport: boolean
  message: MessageInstance
  confirmDanger: ConfirmDanger
  queryClient: QueryClient
  t: (key: string, opts?: Record<string, any>) => string
  /** From list hook */
  listMode: 'active' | 'trash'
  setListMode: React.Dispatch<React.SetStateAction<'active' | 'trash'>>
  data: any[] | undefined
  refetch: () => Promise<any>
  setPage: React.Dispatch<React.SetStateAction<number>>
  setQuery: React.Dispatch<React.SetStateAction<string>>
  setQueryInput: React.Dispatch<React.SetStateAction<string>>
  setKeywordTokens: React.Dispatch<React.SetStateAction<string[]>>
  setSelectedNotebookId: React.Dispatch<React.SetStateAction<number | null>>
  setMobileSidebarOpen: React.Dispatch<React.SetStateAction<boolean>>
  /** From keyword hook */
  editorKeywords: string[]
  setEditorKeywords: React.Dispatch<React.SetStateAction<string[]>>
  /** Every tag in use, so "Suggest tags" can prefer existing ones (NL-17). */
  knownKeywords?: string[]
  keywordSuggestionReturnFocusRef: React.MutableRefObject<HTMLElement | null>
  setKeywordSuggestionOptions: React.Dispatch<React.SetStateAction<string[]>>
  setKeywordSuggestionSelection: React.Dispatch<React.SetStateAction<string[]>>
  /** Capability */
  editorDisabled: boolean
  /** A blank draft opened by the page; omitted by existing hook consumers. */
  hasActiveDraft?: boolean
  /** Called after a save changed an existing note's title on the server. */
  onNoteRenamed?: (event: NoteRenamedEvent) => void
}

type NotesWriteResponse = KnowledgeNoteHead & {
  id?: string | number
  version?: number
  last_modified?: string
  content?: string
  content_language?: string | null
  title?: string
}

const noteResourcePath = (id: string | number) =>
  `/api/v1/notes/${encodeURIComponent(String(id))}` as const

const isCompleteRestoreAcknowledgement = (
  note: NotesWriteResponse | null,
  noteId: string | number | null | undefined,
  expectedVersion: number | null,
  expectedProvenanceVersion: unknown
): boolean => {
  const version = toNoteVersion(note)
  const provenanceVersion = note?.knowledge_provenance_version
  return noteId != null && typeof note?.content === 'string' &&
    isCompleteNoteSourceAcknowledgement(note, note.content, noteId) &&
    version != null && expectedVersion != null && version > expectedVersion &&
    note.knowledge_provenance_state === 'active' &&
    typeof provenanceVersion === 'number' && Number.isSafeInteger(provenanceVersion) &&
    typeof expectedProvenanceVersion === 'number' && provenanceVersion > expectedProvenanceVersion
}

const toNoteTitle = (note: unknown): string | null => {
  const value = note && typeof note === 'object' ? (note as { title?: unknown }).title : null
  return typeof value === 'string' ? value : null
}

const newOfflineDraftKey = () => {
  const id = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`
  return `${NOTES_OFFLINE_NEW_DRAFT_KEY}:${id}`
}

const offlineDraftKeyFor = (noteId: string | number | null | undefined, newDraftKey: string) =>
  noteId == null ? newDraftKey : `note:${String(noteId)}`

/** How often the offline queue retries once it owns a draft (NS-05). */
const NOTES_OFFLINE_QUEUE_RETRY_MS = 60_000

const browserReportsOffline = () =>
  typeof navigator !== 'undefined' && navigator.onLine === false

const ownerError = (message: string) =>
  Object.assign(new Error(message), { code: NOTE_SAVE_OWNER_ERROR_CODE })

/** The problem the editor's single save-issue surface shows (NS-03, NS-06). */
export type NotesSaveIssue = {
  kind: 'conflict' | 'error' | 'retrying' | 'remote-newer'
  message: string
  /** A save for this issue is in flight right now. */
  busy: boolean
}

/** What the route-level leave guard needs from the editor (NS-01). */
export type NotesLeaveGuardState = {
  /** Unsaved or in-flight edits exist. */
  when: boolean
  /** Flush them; resolve true to continue the navigation, false to stay. */
  onLeave: () => Promise<boolean>
}

/**
 * Copy text to the clipboard, reporting whether it worked. Call it before the
 * first `await` of a click handler: browsers only allow the write while the
 * click's user activation is still active.
 */
const writeClipboardText = async (text: string): Promise<boolean> => {
  try {
    if (typeof navigator === 'undefined' || typeof navigator.clipboard?.writeText !== 'function') {
      return false
    }
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    return false
  }
}

export function useNotesEditorState(deps: UseNotesEditorStateDeps) {
  const {
    authorityScope,
    connectionConfig,
    isOnline,
    isMobileViewport,
    message,
    confirmDanger,
    t,
    listMode,
    setListMode,
    refetch,
    setPage,
    setQuery,
    setQueryInput,
    setKeywordTokens,
    setSelectedNotebookId,
    setMobileSidebarOpen,
    editorKeywords,
    setEditorKeywords,
    keywordSuggestionReturnFocusRef,
    setKeywordSuggestionOptions,
    setKeywordSuggestionSelection,
    editorDisabled,
    hasActiveDraft = true,
  } = deps
  const syncSavedNoteToList = useNotesListSaveRefresh(deps.queryClient, refetch)
  const callerCapabilities = useCallerCapabilities()
  const callerCapabilitiesRef = React.useRef(callerCapabilities)
  callerCapabilitiesRef.current = callerCapabilities
  const onNoteRenamedRef = React.useRef(deps.onNoteRenamed)
  onNoteRenamedRef.current = deps.onNoteRenamed
  // The open note's title as the server last returned it, so a save can tell a rename from an edit.
  const savedTitleRef = React.useRef<{ noteId: string; title: string } | null>(null)
  /** A save landed for this owner: announce the rename when the note's saved title changed. */
  const announceSavedTitle = React.useCallback(
    (
      noteId: string | number,
      previousTitle: string | null,
      savedTitle: string | null,
      savedForScope: string | null | undefined
    ) => {
      const id = String(noteId)
      if (savedTitle != null && savedTitleRef.current?.noteId === id) {
        savedTitleRef.current = { noteId: id, title: savedTitle }
      }
      if (savedForScope && previousTitle && savedTitle && previousTitle !== savedTitle) {
        onNoteRenamedRef.current?.({
          noteId: id,
          oldTitle: previousTitle,
          newTitle: savedTitle,
          authorityScope: savedForScope
        })
      }
    },
    []
  )
  const authorityScopeRef = React.useRef(authorityScope)
  const connectionConfigRef = React.useRef(connectionConfig)
  const connectionEpochRef = React.useRef(0)
  const authorityEpochRef = React.useRef(0)
  const authorityRequestsRef = React.useRef(new Set<AbortController>())
  const noteSelectionEpochRef = React.useRef(0)
  const pendingSelectionEpochRef = React.useRef<number | null>(null)
  const [languageAuthorityEpoch, setLanguageAuthorityEpoch] = React.useState(0)
  const canonicalLanguageAbsentRef = React.useRef(false)
  const [temporaryLanguage, setTemporaryLanguageState] = React.useState<{
    authority: string | null | undefined;
    connectionEpoch: number;
    epoch: number;
    noteId: string | null;
    language: string | null;
  } | null>(null);
  const temporaryLanguageRef = React.useRef(temporaryLanguage);
  temporaryLanguageRef.current = temporaryLanguage;
  if (!connectionAuthoritiesMatch(connectionConfig, connectionConfigRef.current)) {
    connectionEpochRef.current += 1
    authorityEpochRef.current += 1
  }
  const connectionEpoch = connectionEpochRef.current
  connectionConfigRef.current = connectionConfig ? { ...connectionConfig } : connectionConfig
  if (authorityScopeRef.current !== authorityScope) authorityEpochRef.current += 1
  authorityScopeRef.current = authorityScope
  // Set below once the save machine exists; tells it an in-flight save was cut off.
  const settleCancelledSaveRef = React.useRef<() => void>(() => {})

  // ---- editor state ----
  const [selectedId, setSelectedId] = React.useState<string | number | null>(null)
  const selectedIdRef = React.useRef(selectedId)
  selectedIdRef.current = selectedId
  const [title, setTitle] = React.useState('')
  const [content, setContentState] = React.useState("");
  const [contentLanguage, setCanonicalLanguageState] = React.useState<
    string | null | undefined
  >(null
  );
  const canonicalLanguageRef = React.useRef(contentLanguage);
  canonicalLanguageRef.current = contentLanguage;
  const [implicitDefaultLanguage, setImplicitDefaultLanguage] = React.useState(true);
  const [loadingDetail, setLoadingDetailState] = useNotesAuthorityState(
    authorityScope,
    false,
  );
  const languageOwnerEpoch = authorityEpochRef.current;
  const languageCapability = useQuery({
    queryKey: [
      "notes-language-capability",
      authorityScope,
      connectionEpoch,
      languageAuthorityEpoch,
      languageOwnerEpoch,
    ],
    enabled: Boolean(
      isOnline &&
        authorityScope &&
        connectionConfig &&
        !editorDisabled &&
        (hasActiveDraft ||
          selectedId != null ||
          title.trim().length > 0 ||
          content.length > 0 ||
          editorKeywords.length > 0),
    ),
    retry: false,
    queryFn: async ({
      signal,
    }): Promise<"portable" | "unsupported" | "unavailable"> => {
      const epoch = authorityEpochRef.current;
      const captured = connectionConfig ? { ...connectionConfig } : null;
      if (!captured || !authorityScope) return "unavailable";
      const user = await tldwAuth.getCurrentUser();
      const current = () =>
        !signal.aborted &&
        epoch === authorityEpochRef.current &&
        authorityScopeRef.current === authorityScope &&
        connectionAuthoritiesMatch(captured, connectionConfigRef.current);
      if (
        !current() ||
        !user?.is_active ||
        user.id == null ||
        createNotesGraphAuthorityScope(captured.serverUrl, user.id) !==
          authorityScope
      )
        return "unavailable";
      try {
        const reply = await bgRequest<Record<string, unknown>>({
          path: NOTES_LANGUAGE_CAPABILITIES_PATH,
          method: "GET",
          abortSignal: signal,
          servicePromptConfig: {
            serverUrl: captured.serverUrl,
            authMode: captured.authMode,
            authSource: captured.authSource,
            orgId: captured.orgId,
            expectedUserId: user.id,
            expectedSingleUserApiKeyScope:
              captured.authMode === "single-user"
                ? deriveSingleUserApiKeyCredentialScope(
                    "single-user",
                    captured.apiKey,
                  )
                : undefined,
          },
          headers: { "X-TLDW-Expected-User-ID": String(user.id) },
        });
        if (!current()) return "unavailable";
        if (decodeNotesLanguageCapability(reply).available) return "portable";
        return reply?.content_language === false
          ? "unsupported"
          : "unavailable";
      } catch (error) {
        return current() && (error as { status?: number })?.status === 404
          ? "unsupported"
          : "unavailable";
      }
    },
  });
  const temporaryCurrent =
    temporaryLanguage &&
    temporaryLanguage.authority === authorityScope &&
    temporaryLanguage.connectionEpoch === connectionEpoch &&
    temporaryLanguage.epoch === languageOwnerEpoch &&
    temporaryLanguage.noteId ===
      (selectedId == null ? null : String(selectedId));
  const effectiveContentLanguage = temporaryCurrent
    ? temporaryLanguage.language
    : contentLanguage;
  const languageRevisionRef = React.useRef({
    language: effectiveContentLanguage,
    revision: 0,
  });
  if (languageRevisionRef.current.language !== effectiveContentLanguage) {
    languageRevisionRef.current = {
      language: effectiveContentLanguage,
      revision: languageRevisionRef.current.revision + 1,
    };
  }
  const temporaryEligible =
    languageCapability.data === "unsupported" &&
    (selectedId == null
      ? implicitDefaultLanguage && contentLanguage === null
      : canonicalLanguageAbsentRef.current && contentLanguage === undefined);
  const languagePersistence =
    temporaryCurrent || temporaryEligible
      ? ("temporary" as const)
      : languageCapability.data === "portable"
        ? ("portable" as const)
        : ("unavailable" as const);
  const markdownAllowed =
    (!loadingDetail || pendingSelectionEpochRef.current == null) &&
    effectiveContentLanguage !== undefined &&
    (effectiveContentLanguage === null ||
      effectiveContentLanguage === "markdown");
  const [saving, setSaving] = React.useState(false)
  const [saveRecoveryNotice, setSaveRecoveryNoticeState] = React.useState<SaveRecoveryNotice | null>(null)
  // ---- save state machine (NS-01, NS-03, NS-N2, NS-05, NS-06) ----
  // One source of truth for autosave, retries, conflicts, the offline hand-off
  // and the status pill. Async code reads the ref; renders read the state.
  const [saveState, setSaveStateValue] =
    useNotesAuthorityState<NoteSaveState>(authorityScope, INITIAL_NOTE_SAVE_STATE)
  const saveStateRef = React.useRef(saveState)
  saveStateRef.current = saveState
  const dispatchSave = React.useCallback((event: NoteSaveEvent) => {
    const current = saveStateRef.current
    const next = transitionNoteSave(current, event)
    // Skip equal states: callers mark dirty from effects, and a fresh object
    // per call would re-render (and re-run those effects) forever.
    if (
      next === current ||
      (next.status === current.status &&
        next.retryAttempt === current.retryAttempt &&
        next.failure === current.failure)
    ) {
      return
    }
    saveStateRef.current = next
    setSaveStateValue(next)
  }, [setSaveStateValue])
  const lastEditAtRef = React.useRef(0)
  const dirtySinceRef = React.useRef(0)
  const lastFailureAtRef = React.useRef(0)
  const [originalMetadata, setOriginalMetadataState] = React.useState<(Record<string, unknown> & KnowledgeNoteHead) | null>(null)
  const [selectedStudioSummary, setSelectedStudioSummary] =
    React.useState<NoteStudioDocumentSummary | null>(null)
  const [selectedVersion, setSelectedVersion] = React.useState<number | null>(null)
  // Saves read the base version from this ref so a save chained right after
  // another (the leave flush) never sends the version from a stale render.
  const selectedVersionRef = React.useRef(selectedVersion)
  selectedVersionRef.current = selectedVersion
  const assignSelectedVersion = React.useCallback((version: number | null) => {
    selectedVersionRef.current = version
    setSelectedVersion(version)
  }, [])
  const [selectedLastSavedAt, setSelectedLastSavedAt] = React.useState<string | null>(null)
  const [isDirty, setIsDirtyState] = React.useState(false)
  const isDirtyRef = React.useRef(isDirty)
  isDirtyRef.current = isDirty
  const dirtyRevisionRef = React.useRef(0)
  /** Set the unsaved-edits flag without counting it as a new edit. */
  const setDirtyFlag = React.useCallback((value: boolean) => {
    isDirtyRef.current = value
    setIsDirtyState(value)
  }, [])
  const setIsDirty = React.useCallback((value: React.SetStateAction<boolean>) => {
    if (value !== false) dirtyRevisionRef.current += 1
    const next = typeof value === 'function' ? value(isDirtyRef.current) : value
    if (next) {
      const now = Date.now()
      if (!isDirtyRef.current) dirtySinceRef.current = now
      lastEditAtRef.current = now
      dispatchSave({ type: 'edited' })
    }
    setDirtyFlag(next)
  }, [dispatchSave, setDirtyFlag])
  // Compatibility for callers that still pair setIsDirty(true) with
  // setSaveIndicator('dirty'); the pill itself is derived from the machine.
  const setSaveIndicator = React.useCallback((value: SaveIndicatorState) => {
    if (value === 'dirty') dispatchSave({ type: 'edited' })
    else if (value === 'idle') dispatchSave({ type: 'loaded', acknowledged: false })
  }, [dispatchSave])
  const saveIndicator = toSaveIndicator(saveState, isDirty)
  // An in-flight save cut off by an account change or unmount.
  const interruptedSaveRef = React.useRef(false)
  settleCancelledSaveRef.current = () => {
    if (saveStateRef.current.status !== 'saving') return
    interruptedSaveRef.current = true
    dispatchSave({ type: 'save-cancelled', hasPendingEdits: isDirtyRef.current })
  }
  const [backlinkConversationId, setBacklinkConversationId] = React.useState<string | null>(null)
  const [backlinkMessageId, setBacklinkMessageId] = React.useState<string | null>(null)
  const [remoteVersionInfo, setRemoteVersionInfo] = React.useState<RemoteVersionInfo | null>(null)
  const [editorMode, setEditorMode] = React.useState<NotesEditorMode>('edit')
  const [editorInputMode, setEditorInputModeState] = React.useState<NotesInputMode>('markdown')
  // The WYSIWYG contentEditable is uncontrolled (NE-01, #3102). `wysiwygHtml` is
  // the latest document, from external replacements and from the user's own
  // edits. The editor writes it into the DOM only when `wysiwygRevision` changes
  // (an external replacement) or when the editor node mounts, never on input.
  const [wysiwygHtml, setWysiwygHtmlState] = React.useState<string>(EMPTY_WYSIWYG_HTML)
  const [wysiwygRevision, setWysiwygRevision] = React.useState(0)
  /** Replace the WYSIWYG document for an external reason (load, reload, template, mode switch). */
  const replaceWysiwygHtml = React.useCallback((html: string) => {
    setWysiwygHtmlState(html)
    setWysiwygRevision((current) => current + 1)
  }, [])
  // The user's own WYSIWYG edits, counted. A space at the end of a line or an
  // empty new line leaves the Markdown as it was, yet it is an edit: it is part
  // of the edit snapshot below, so a reload that was already on its way (a new
  // note's first save) does not write the server copy over it (NE-01).
  const [wysiwygInputCount, setWysiwygInputCount] = React.useState(0)
  /** Record HTML the editor already shows (user input or an in-place command); the DOM is left alone. */
  const recordWysiwygEditorHtml = React.useCallback((html: string) => {
    setWysiwygHtmlState(html)
    setWysiwygInputCount((count) => count + 1)
  }, [])
  const [wysiwygSessionDirty, setWysiwygSessionDirty] = React.useState(false)
  const [editorCursorIndex, setEditorCursorIndex] = React.useState<number | null>(null)
  const [titleSuggestionLoading, setTitleSuggestionLoading] = React.useState(false)
  const [assistLoadingAction, setAssistLoadingAction] = React.useState<NotesAssistAction | null>(null)
  const [editProvenance, setEditProvenance] = React.useState<EditProvenanceState>({ mode: 'manual' })
  const [monitoringNotice, setMonitoringNotice] = useNotesAuthorityState<MonitoringNoticeState | null>(authorityScope, null)
  const [noteTasks, setNoteTasks] = React.useState<NoteTask[]>([])
  const [taskReconciliation, setTaskReconciliation] =
    React.useState<NoteTaskReconciliationSummary | null>(null)
  const [taskActivityEvents, setTaskActivityEvents] = React.useState<NoteTaskActivityEvent[]>([])
  const taskActivityEventsRef = React.useRef(taskActivityEvents)
  taskActivityEventsRef.current = taskActivityEvents
  const [taskConflictNotice, setTaskConflictNotice] = React.useState<string | null>(null)
  const [recentNotes, setRecentNotes] = useNotesAuthorityState<NotesRecentOpenedEntry[]>(authorityScope, [])
  const recentNotesRef = React.useRef<NotesRecentOpenedEntry[]>([])
  recentNotesRef.current = recentNotes
  const recentRevisionRef = React.useRef(0)
  const [pinnedNoteIds, setPinnedNoteIds] = useNotesAuthorityState<string[]>(authorityScope, [])
  const recentNotesSetting = React.useMemo(() => notesAuthoritySetting(NOTES_RECENT_OPENED_SETTING, authorityScope), [authorityScope])
  const pinnedNotesSetting = React.useMemo(() => notesAuthoritySetting(NOTES_PINNED_IDS_SETTING, authorityScope), [authorityScope])
  const [titleSuggestStrategy, setTitleSuggestStrategy] =
    React.useState<NotesTitleSuggestStrategy>('heuristic')
  const [graphMutationTick, setGraphMutationTick] = React.useState(0)
  const [manualLinkTargetId, setManualLinkTargetId] = React.useState<string | null>(null)
  const [manualLinkSaving, setManualLinkSaving] = React.useState(false)
  const [manualLinkDeletingEdgeId, setManualLinkDeletingEdgeId] = React.useState<string | null>(null)
  const [openingLinkedChat, setOpeningLinkedChat] = React.useState(false)

  // ---- offline draft state ----
  const [offlineDraftQueue, setScopedQueue] = useNotesAuthorityState<Record<string, OfflineDraftEntry>>(authorityScope, {})
  const [offlineDraftQueueHydrated, setOfflineDraftQueueHydrated] = useNotesAuthorityState(authorityScope, false)
  const offlineDraftStorageKey = authorityScope ? `${NOTES_OFFLINE_DRAFT_QUEUE_STORAGE_KEY}:${authorityScope}` : null
  const offlineDraftQueueRef = React.useRef(offlineDraftQueue)
  // Each verified owner generation receives a distinct setter, even when returning to an earlier account.
  const currentQueueSetterRef = React.useRef(setScopedQueue)
  if (currentQueueSetterRef.current !== setScopedQueue) {
    currentQueueSetterRef.current = setScopedQueue
    offlineDraftQueueRef.current = offlineDraftQueue
  }
  // The next replay can start before React renders the previous acknowledgement.
  const setOfflineDraftQueue = React.useCallback((update: React.SetStateAction<typeof offlineDraftQueue>) => {
    if (!authorityScope || currentQueueSetterRef.current !== setScopedQueue) return
    const next = typeof update === 'function' ? update(offlineDraftQueueRef.current) : update
    offlineDraftQueueRef.current = next
    setScopedQueue(next)
  }, [authorityScope, setScopedQueue])
  const offlineSyncInFlightRef = React.useRef<number | null>(null)
  const restoredInitialOfflineDraftRef = React.useRef(false)
  const newDraftKeyRef = React.useRef(NOTES_OFFLINE_NEW_DRAFT_KEY)

  // ---- refs ----
  const autosaveTimeoutRef = React.useRef<number | null>(null)
  const saveNoteRef = React.useRef<((opts?: SaveNoteOptions) => Promise<boolean>) | null>(null)
  const savingInFlightRef = React.useRef(false)
  const activeSaveRef = React.useRef<AbortController | null>(null)
  /** The save in flight, so a flush can wait for it before deciding. */
  const activeSavePromiseRef = React.useRef<Promise<boolean> | null>(null)
  /** Edit revision the user chose to discard (skip the unmount backstop). */
  const discardedRevisionRef = React.useRef<number | null>(null)
  const pendingWriteRef = React.useRef<{
    authority: number; selection: number; revision: number; previousTitle: string | null;
    request: BgRequestInit<`/${string}`, 'GET' | 'POST' | 'PUT'>;
  } | null>(null)
  const saveEpochRef = React.useRef(0)
  const titleInputRef = React.useRef<InputRef | null>(null)
  const contentTextareaRef = React.useRef<HTMLTextAreaElement | null>(null)
  const contentRef = React.useRef('')
  const richEditorRef = React.useRef<HTMLDivElement | null>(null)
  const attachmentInputRef = React.useRef<HTMLInputElement | null>(null)
  const markdownBeforeWysiwygRef = React.useRef<string | null>(null)
  contentRef.current = content
  const draftSnapshot = { title, content, contentLanguage, implicitDefaultLanguage, editorKeywords, originalMetadata, backlinkConversationId, backlinkMessageId, wysiwygInputCount }
  const editRevisionRef = React.useRef({ ...draftSnapshot, revision: 0 })
  const authoredDraftChanged = (Object.keys(draftSnapshot) as Array<keyof typeof draftSnapshot>).some(
    (key) => key !== "originalMetadata" && editRevisionRef.current[key] !== draftSnapshot[key]
  )
  editRevisionRef.current = {
    ...draftSnapshot,
    revision: editRevisionRef.current.revision + (authoredDraftChanged ? 1 : 0),
  }

  // A chained leave save reads the acknowledged head before React renders.
  // Head publication is not an authored edit and does not advance its revision.
  const setOriginalMetadata = React.useCallback((value: React.SetStateAction<typeof originalMetadata>) => {
    const next = typeof value === 'function' ? value(editRevisionRef.current.originalMetadata) : value
    editRevisionRef.current.originalMetadata = next
    setOriginalMetadataState(next)
  }, [])
  // Mutable admission uses this owner's canonical refs, including before React commits.
  const editorDisabledRef = React.useRef(editorDisabled);
  editorDisabledRef.current = editorDisabled;
  const loadingDetailRef = React.useRef(loadingDetail);
  const saveRecoveryNoticeRef = React.useRef(saveRecoveryNotice);
  const editorInputModeRef = React.useRef(editorInputMode);
  loadingDetailRef.current = loadingDetail;
  saveRecoveryNoticeRef.current = saveRecoveryNotice;
  editorInputModeRef.current = editorInputMode;
  const renderedMutation = dirtyRevisionRef.current;
  const renderedSession = noteSelectionEpochRef.current;
  const recordEffectiveLanguage = React.useCallback(
    (language: string | null | undefined) => {
      if (languageRevisionRef.current.language !== language) {
        languageRevisionRef.current = {
          language,
          revision: languageRevisionRef.current.revision + 1,
        };
      }
    },
    [],
  );
  const setContent = React.useCallback(
    (update: React.SetStateAction<string>) => {
      const next =
        typeof update === "function" ? update(contentRef.current) : update;
      if (next !== contentRef.current) {
        dirtyRevisionRef.current += 1;
      }
      contentRef.current = next;
      setContentState(next);
    },
    [],
  );
  const setEditorTitle = React.useCallback((value: React.SetStateAction<string>) => {
    if (pendingSelectionEpochRef.current == null || selectedIdRef.current == null) setTitle(value)
  }, [])
  const setEditorContent = React.useCallback((value: React.SetStateAction<string>) => {
    if (pendingSelectionEpochRef.current == null || selectedIdRef.current == null) setContent(value)
  }, [setContent])
  const setTemporaryLanguage = React.useCallback(
    (update: React.SetStateAction<typeof temporaryLanguage>) => {
      const next =
        typeof update === "function"
          ? update(temporaryLanguageRef.current)
          : update;
      if (next !== temporaryLanguageRef.current) dirtyRevisionRef.current += 1;
      temporaryLanguageRef.current = next;
      setTemporaryLanguageState(next);
      recordEffectiveLanguage(
        next ? next.language : canonicalLanguageRef.current,
      );
    },
    [recordEffectiveLanguage],
  );
  const setContentLanguageState = React.useCallback(
    (update: React.SetStateAction<string | null | undefined>) => {
      const previous = canonicalLanguageRef.current;
      const next = typeof update === "function" ? update(previous) : update;
      if (next !== previous) {
        dirtyRevisionRef.current += 1;
      }
      canonicalLanguageRef.current = next;
      setCanonicalLanguageState(next);
      recordEffectiveLanguage(
        temporaryLanguageRef.current
          ? temporaryLanguageRef.current.language
          : next,
      );
    },
    [recordEffectiveLanguage],
  );
  const setEditorInputMode = React.useCallback(
    (update: React.SetStateAction<NotesInputMode>) => {
      const next =
        typeof update === "function"
          ? update(editorInputModeRef.current)
          : update;
      if (next !== editorInputModeRef.current) dirtyRevisionRef.current += 1;
      editorInputModeRef.current = next;
      setEditorInputModeState(next);
    },
    [],
  );
  const setLoadingDetail = React.useCallback(
    (update: React.SetStateAction<boolean>) => {
      const next =
        typeof update === "function"
          ? update(loadingDetailRef.current)
          : update;
      loadingDetailRef.current = next;
      setLoadingDetailState(next);
    },
    [setLoadingDetailState],
  );
  const setSaveRecoveryNotice = React.useCallback(
    (update: React.SetStateAction<SaveRecoveryNotice | null>) => {
      const next =
        typeof update === "function"
          ? update(saveRecoveryNoticeRef.current)
          : update;
      if (
        (next?.kind === "conflict") !==
        (saveRecoveryNoticeRef.current?.kind === "conflict")
      )
        dirtyRevisionRef.current += 1;
      saveRecoveryNoticeRef.current = next;
      setSaveRecoveryNoticeState(next);
    },
    [],
  );

  React.useEffect(() => {
    const cancelRequests = () => {
      authorityEpochRef.current += 1;
      pendingSelectionEpochRef.current = null;
      activeSavePromiseRef.current = null;
      settleCancelledSaveRef.current();
      setLanguageAuthorityEpoch((value) => value + 1);
      setTemporaryLanguage(null);
      for (const controller of authorityRequestsRef.current) controller.abort();
      authorityRequestsRef.current.clear();
      activeSaveRef.current = null;
      savingInFlightRef.current = false;
      setSaving(false);
    };
    const configChanged = (event: Event) => {
      const detail = (
        event as CustomEvent<{
          authorityChanged?: boolean;
          refreshSessionInvalidated?: boolean;
        }>
      ).detail;
      if (
        detail?.authorityChanged !== false ||
        detail.refreshSessionInvalidated
      )
        cancelRequests();
    };
    window.addEventListener("tldw:config-updated", configChanged);
    window.addEventListener("tldw:auth-principal-changed", cancelRequests);
    return () => {
      cancelRequests();
      window.removeEventListener("tldw:config-updated", configChanged);
      window.removeEventListener("tldw:auth-principal-changed", cancelRequests);
    };
  }, [authorityScope, connectionEpoch, setTemporaryLanguage]);

  const setContentLanguage = React.useCallback(
    (language: string | null) => {
      if (!isValidNoteLanguage(language))
        throw new Error("Invalid note language");
      setContentLanguageState(language);
      if (
        editRevisionRef.current.contentLanguage !== language ||
        editRevisionRef.current.implicitDefaultLanguage
      ) {
        editRevisionRef.current = {
          ...editRevisionRef.current,
          contentLanguage: language,
          implicitDefaultLanguage: false,
          revision: editRevisionRef.current.revision + 1,
        };
      }
      setImplicitDefaultLanguage(false);
      setSaveIndicator("dirty");
      if (language !== contentLanguage || implicitDefaultLanguage)
        setIsDirty(true);
    },
    [
      contentLanguage,
      implicitDefaultLanguage,
      setIsDirty,
      setSaveIndicator,
      setContentLanguageState,
    ],
  );
  const selectContentLanguage = React.useCallback(
    (language: string | null) => {
      if (!isValidNoteLanguage(language))
        throw new Error("Invalid note language");
      if (temporaryEligible) {
        setTemporaryLanguage({
          authority: authorityScope,
          connectionEpoch,
          epoch: languageOwnerEpoch,
          noteId: selectedId == null ? null : String(selectedId),
          language,
        });
      } else if (languageCapability.data === "portable") {
        setTemporaryLanguage(null);
        setContentLanguage(language);
      }
    },
    [
      temporaryEligible,
      authorityScope,
      connectionEpoch,
      languageOwnerEpoch,
      selectedId,
      languageCapability.data,
      setContentLanguage,
      setTemporaryLanguage,
    ],
  );

  // ---- AI assist undo ----
  const contentBeforeAssistRef = React.useRef<string | null>(null)
  const assistUndoTimerRef = React.useRef<number | null>(null)
  const [canUndoAssist, setCanUndoAssist] = React.useState(false)

  const clearAssistUndoState = React.useCallback(() => {
    if (assistUndoTimerRef.current != null) {
      window.clearTimeout(assistUndoTimerRef.current)
      assistUndoTimerRef.current = null
    }
    contentBeforeAssistRef.current = null
    setCanUndoAssist(false)
  }, [])

  const pinnedNoteIdSet = React.useMemo(() => new Set(pinnedNoteIds), [pinnedNoteIds])

  const clearAutosaveTimeout = React.useCallback(() => {
    if (autosaveTimeoutRef.current != null) {
      window.clearTimeout(autosaveTimeoutRef.current)
      autosaveTimeoutRef.current = null
    }
  }, [])

  const markManualEdit = React.useCallback(() => {
    clearAssistUndoState();
    setSaveRecoveryNotice(null)
    setEditProvenance((current) => (current.mode === 'manual' ? current : { mode: 'manual' }))
  }, [clearAssistUndoState, setSaveRecoveryNotice]);

  const markGeneratedEdit = React.useCallback((action: NotesAssistAction) => {
    setEditProvenance({
      mode: 'generated',
      action,
      at: Date.now()
    })
    },
    [],
  );

  const restoreFocusAfterOverlayClose = React.useCallback((target: HTMLElement | null) => {
    if (!target) return
    window.requestAnimationFrame(() => {
      if (target.isConnected) {
        target.focus()
      }
    })
  }, [])

  // ---- offline draft helpers ----
  const currentOfflineDraftKey = offlineDraftKeyFor(selectedId, newDraftKeyRef.current)
  const currentOfflineDraftKeyRef = React.useRef(currentOfflineDraftKey);
  currentOfflineDraftKeyRef.current = currentOfflineDraftKey;

  // Reads the latest editor snapshot from refs, so the unmount and pagehide
  // backstops and a chained leave flush never persist a stale render.
  const buildCurrentOfflineDraft = React.useCallback(
    (
      overrides?: Partial<Pick<OfflineDraftEntry, 'syncState' | 'lastError' | 'updatedAt' | 'baseVersion'>>
    ): OfflineDraftEntry => {
      const nowIso = overrides?.updatedAt || new Date().toISOString()
      const noteId = selectedIdRef.current
      const snapshot = editRevisionRef.current
      const key = offlineDraftKeyFor(noteId, newDraftKeyRef.current)
      const pending = pendingWriteRef.current
      // Retain the exact operation as well as the immutable key/body during teardown.
      const request = pending?.authority === authorityEpochRef.current && pending.selection === noteSelectionEpochRef.current &&
        (pending.request.path === (noteId == null ? '/api/v1/notes/' : noteResourcePath(noteId)) ||
          (noteId != null && pending.request.path === `${noteResourcePath(noteId)}/provenance/restore`)) ? pending.request : null
      const pendingWrite = request ? {
        ...(request.path.endsWith('/provenance/restore') ? { operation: 'restore' as const } : {}),
        key: String(request.headers?.['Idempotency-Key']),
        body: request.body as Record<string, unknown>,
        expectedVersion: request.headers?.['expected-version'] != null ? Number(request.headers['expected-version']) : null,
        previousTitle: pending!.previousTitle
      } : offlineDraftQueueRef.current[key]?.pendingWrite
      return {
        draftVersion: 3,
        implicitDefaultLanguage: noteId == null && snapshot.implicitDefaultLanguage,
        revision: snapshot.revision,
        content_language: snapshot.contentLanguage,
        pendingWrite,
        key,
        noteId: noteId != null ? String(noteId) : null,
        baseVersion:
          overrides?.baseVersion !== undefined
            ? overrides.baseVersion
            : selectedVersionRef.current,
        title: snapshot.title,
        content: (snapshot.contentLanguage == null || snapshot.contentLanguage === "markdown" ? retainKnowledgeNoteProvenance(snapshot.content, snapshot.originalMetadata) : snapshot.content),
        keywords: [...snapshot.editorKeywords],
        metadata: snapshot.originalMetadata ? { ...snapshot.originalMetadata } : null,
        backlinkConversationId: snapshot.backlinkConversationId,
        backlinkMessageId: snapshot.backlinkMessageId,
        updatedAt: nowIso,
        syncState: overrides?.syncState || 'queued',
        lastError: overrides?.lastError ?? null
      }
    },
    []
  )

  const applyOfflineDraftToEditor = React.useCallback((draft: OfflineDraftEntry) => {
    setContentLanguageState(draft.content_language)
    canonicalLanguageAbsentRef.current = false
    setTemporaryLanguage(null)
    setImplicitDefaultLanguage(draft.implicitDefaultLanguage === true);
    editRevisionRef.current.revision = Math.max(editRevisionRef.current.revision, draft.revision ?? 0)
    if (draft.noteId == null) newDraftKeyRef.current = draft.key
    const title = String(draft.title || '')
    const content = draft.content_language == null || draft.content_language === 'markdown' ? stripKnowledgeNoteProvenance(String(draft.content || '')) : String(draft.content || '')
    const keywords = Array.isArray(draft.keywords) ? [...draft.keywords] : []
    setTitle(title)
    setContent(content)
    setEditorKeywords(keywords)
    const head = knowledgeNoteHead({ ...draft.metadata, content_language: draft.content_language }, draft.content)
    setOriginalMetadata({ ...(draft.metadata || {}), ...head, ...(head.knowledge_provenance || {}) })
    setBacklinkConversationId(draft.backlinkConversationId)
    setBacklinkMessageId(draft.backlinkMessageId)
    if (draft.baseVersion != null) {
      assignSelectedVersion(draft.baseVersion)
    }
    setSelectedLastSavedAt(draft.updatedAt)
    setDirtyFlag(false)
    // The draft lives on this device; the queue (not autosave) syncs it.
    dispatchSave({ type: 'draft-restored', conflict: draft.syncState === 'conflict' })
    setSaveRecoveryNotice(draft.content.length === 0 ? { kind: 'error', message: 'Draft kept locally; empty content cannot be saved to this server' } : null)
    setEditProvenance({ mode: 'manual' })
    setMonitoringNotice(null)
    setRemoteVersionInfo(null)
    setEditorCursorIndex(null)
    replaceWysiwygHtml(draft.content_language === null || draft.content_language === 'markdown' ? markdownToWysiwygHtml(draft.content) : '<p><br/></p>')
    setWysiwygSessionDirty(false)
    markdownBeforeWysiwygRef.current = String(draft.content || '')
    return { title, content, contentLanguage: draft.content_language, implicitDefaultLanguage: draft.implicitDefaultLanguage === true, editorKeywords: keywords,
      backlinkConversationId: draft.backlinkConversationId, backlinkMessageId: draft.backlinkMessageId }
  }, [assignSelectedVersion, dispatchSave, replaceWysiwygHtml, setContent, setContentLanguageState, setTemporaryLanguage, setSaveRecoveryNotice, setDirtyFlag, setEditorKeywords, setMonitoringNotice, setOriginalMetadata])

  const upsertOfflineDraft = React.useCallback(
    (
      overrides?: Partial<Pick<OfflineDraftEntry, 'syncState' | 'lastError' | 'updatedAt' | 'baseVersion'>>
    ) => {
      const nextDraft = buildCurrentOfflineDraft(overrides)
      setOfflineDraftQueue((current) => ({
        ...current,
        [nextDraft.key]: nextDraft
      }))
    },
    [buildCurrentOfflineDraft, setOfflineDraftQueue]
  )

  const persistOfflineDraft = React.useCallback(
    (
      overrides?: Partial<Pick<OfflineDraftEntry, 'syncState' | 'lastError' | 'updatedAt' | 'baseVersion'>>
    ) => {
      if (!authorityScope || authorityScopeRef.current !== authorityScope) return false
      if (!offlineDraftStorageKey || !offlineDraftQueueHydrated || typeof window === 'undefined') return false
      const nextDraft = buildCurrentOfflineDraft(overrides)
      const nextQueue = {
        ...offlineDraftQueueRef.current,
        [nextDraft.key]: nextDraft
      }
      try {
        writeNotesEditorOfflineDraftQueue(offlineDraftStorageKey, nextQueue)
      } catch {
        return false
      }
      setOfflineDraftQueue(nextQueue)
      return true
    },
    [
      authorityScope,
      buildCurrentOfflineDraft,
      offlineDraftQueueHydrated,
      offlineDraftStorageKey,
      setOfflineDraftQueue
    ]
  )

  const removeOfflineDraftByKey = React.useCallback((key: string) => {
    if (!offlineDraftStorageKey || authorityScopeRef.current !== authorityScope) return false
    const next = { ...offlineDraftQueueRef.current }
    delete next[key]
    try {
      writeNotesEditorOfflineDraftQueue(offlineDraftStorageKey, next)
    } catch { return false }
    offlineDraftQueueRef.current = next
    setOfflineDraftQueue(next)
    return true
  }, [authorityScope, offlineDraftStorageKey, setOfflineDraftQueue])

  /** Remove a queued draft before the next await (loadDetail re-applies queued drafts). */
  const dropOfflineDraftNow = React.useCallback((key: string) => {
    const current = offlineDraftQueueRef.current
    if (!current[key]) return
    const next = { ...current }
    delete next[key]
    setOfflineDraftQueue(next)
  }, [setOfflineDraftQueue])

  const queuedOfflineDraftCount = React.useMemo(() => {
    return Object.values(offlineDraftQueue).filter((draft) => {
      return (
        draft.syncState === 'queued' ||
        draft.syncState === 'syncing' ||
        draft.syncState === 'error' ||
        draft.syncState === 'conflict'
      )
    }).length
  }, [offlineDraftQueue])

  const currentOfflineDraft = offlineDraftQueue[currentOfflineDraftKey] || null

  // ---- content helpers ----
  const resizeEditorTextarea = React.useCallback(() => {
    const textarea = contentTextareaRef.current
    if (!textarea) return
    textarea.style.height = 'auto'
    const viewportHeight = typeof window !== 'undefined' ? window.innerHeight : 900
    const maxHeight = notesEditorMaxHeight(viewportHeight, editorMode === 'split')
    const minHeight = editorMode === 'split' ? 220 : 280
    const nextHeight = Math.min(Math.max(textarea.scrollHeight, minHeight), maxHeight)
    textarea.style.height = `${nextHeight}px`
    textarea.style.overflowY = textarea.scrollHeight > maxHeight ? 'auto' : 'hidden'
  }, [editorMode])

  const setContentDirty = React.useCallback(
    (
      nextContent: string,
      options?: {
        provenance?: 'manual' | NotesAssistAction
      }
    ) => {
      // Freeze an existing note during a switch; preserve edits to a new draft.
      if (pendingSelectionEpochRef.current != null && selectedIdRef.current != null) {
        return
      }
      contentRef.current = nextContent
      setContent(nextContent)
      if (editRevisionRef.current.content !== nextContent) {
        editRevisionRef.current = {
          ...editRevisionRef.current,
          content: nextContent,
          revision: editRevisionRef.current.revision + 1,
        };
      }
      setIsDirty(true)
      setMonitoringNotice(null)
      setTaskConflictNotice(null)
      if (options?.provenance && options.provenance !== 'manual') {
        markGeneratedEdit(options.provenance)
      } else {
        markManualEdit()
      }
    },
    [markGeneratedEdit, markManualEdit, setContent, setIsDirty, setMonitoringNotice]
  )

  const clearTaskState = React.useCallback(() => {
    setNoteTasks([])
    setTaskReconciliation(null)
    setTaskActivityEvents([])
    setTaskConflictNotice(null)
  }, [])

  // Page and checklist mutations share the editor's existing owner and draft lifetimes.
  const captureNoteMutation = React.useCallback(() => {
    const epoch = authorityEpochRef.current
    const scope = authorityScopeRef.current
    const config = connectionConfigRef.current ? { ...connectionConfigRef.current } : null
    let selection = noteSelectionEpochRef.current
    let revision = editRevisionRef.current.revision
    const dirtyRevision = dirtyRevisionRef.current
    const isOwnerCurrent = () => authorityEpochRef.current === epoch && authorityScopeRef.current === scope
    return {
      scope, config,
      get editRevision() { return revision },
      isOwnerCurrent,
      isEditorCurrent: () => isOwnerCurrent() && noteSelectionEpochRef.current === selection &&
        editRevisionRef.current.revision === revision && dirtyRevisionRef.current === dirtyRevision,
      acceptSavedDraft: () => {
        if (isOwnerCurrent() && dirtyRevisionRef.current === dirtyRevision) {
          selection = noteSelectionEpochRef.current
          revision = editRevisionRef.current.revision
        }
      },
      register: (controller: AbortController) => {
        authorityRequestsRef.current.add(controller)
        return () => { authorityRequestsRef.current.delete(controller) }
      },
    }
  }, [])

  const loadTaskActivityForNote = React.useCallback(async (
    noteId: string | number, ownedRequest: NotesOwnedRequestOptions, isCurrent: () => boolean
  ) => {
    try {
      if (!isCurrent()) return
      const response = await listTaskActivity({ note_id: noteId, limit: 50 }, ownedRequest)
      if (!isCurrent()) return
      const noteIdText = String(noteId)
      const events = Array.isArray(response.events)
        ? response.events.filter((event) => String(event.note_id || '') === noteIdText)
        : []
      setTaskActivityEvents(events)
    } catch {
      if (!isCurrent()) return
      setTaskActivityEvents([])
    }
  }, [])

  const refreshTaskStateForNote = React.useCallback(async (noteId: string | number, ownedRequest?: NotesOwnedRequestOptions) => {
    const selectedNote = selectedIdRef.current
    if (selectedNote == null || String(selectedNote) !== String(noteId)) return
    const operation = captureNoteMutation()
    const controller = ownedRequest ? undefined : new AbortController()
    const signal = ownedRequest?.abortSignal ?? controller!.signal
    const unregister = controller ? operation.register(controller) : undefined
    const isCurrent = () => !signal.aborted && operation.isEditorCurrent() &&
      String(selectedIdRef.current) === String(selectedNote)
    try {
      if (!isCurrent()) return
      if (!ownedRequest) {
        if (!operation.scope || !operation.config) return
        const user = await tldwAuth.getCurrentUser()
        if (!isCurrent() || !user?.is_active || user.id == null ||
            createNotesGraphAuthorityScope(operation.config.serverUrl, user.id) !== operation.scope) return
        ownedRequest = {
          servicePromptConfig: {
            serverUrl: operation.config.serverUrl, authMode: operation.config.authMode,
            authSource: operation.config.authSource, orgId: operation.config.orgId,
            expectedUserId: user.id,
            expectedSingleUserApiKeyScope: operation.config.authMode === 'single-user'
              ? deriveSingleUserApiKeyCredentialScope('single-user', operation.config.apiKey) : undefined
          },
          abortSignal: signal, headers: { 'X-TLDW-Expected-User-ID': String(user.id) }
        }
      }
      try {
        const response = await listNoteTasks(noteId, { limit: 500 }, ownedRequest)
        if (!isCurrent()) return
        setNoteTasks(Array.isArray(response.tasks) ? response.tasks : [])
        setTaskReconciliation(response.reconciliation ?? null)
      } catch {
        if (!isCurrent()) return
        setNoteTasks([])
        setTaskReconciliation(null)
      }
      await loadTaskActivityForNote(noteId, ownedRequest, isCurrent)
    } catch {
      // Failed ownership lookup cannot publish task or activity state.
    } finally {
      controller?.abort()
      unregister?.()
    }
  }, [captureNoteMutation, loadTaskActivityForNote])

  const toggleTaskCheckboxLocal = React.useCallback(
    (payload: TaskChecklistTogglePayload) => {
      const currentContent = contentRef.current
      const nextContent = toggleChecklistItemMarker(
        currentContent,
        payload.lineNumber,
        payload.nextStatus === 'done'
      )
      if (nextContent === currentContent) return
      setContentDirty(nextContent, { provenance: 'manual' })
    },
    [setContentDirty]
  )

  // ---- load/reset ----
  const updateRecentNotes = React.useCallback(
    (getNext: (current: NotesRecentOpenedEntry[]) => NotesRecentOpenedEntry[]) => {
      if (!recentNotesSetting || authorityScopeRef.current !== authorityScope) return
      const current = recentNotesRef.current
      const next = getNext(current)
      if (next === current) return
      recentNotesRef.current = next
      recentRevisionRef.current += 1
      setRecentNotes(next)
      void setSetting(recentNotesSetting, next).catch(() => {
        // Keep the in-memory recent list even if settings persistence fails.
      })
    },
    [authorityScope, recentNotesSetting, setRecentNotes]
  )

  const rememberRecentNote = React.useCallback((noteId: string | number, noteTitle: string) => {
    const normalizedId = String(noteId || '').trim()
    const normalizedTitle = String(noteTitle || '').trim()
    if (!normalizedId || !normalizedTitle) return
    updateRecentNotes((current) =>
      [
        { id: normalizedId, title: normalizedTitle },
        ...current.filter((entry) => entry.id !== normalizedId)
      ].slice(0, 5)
    )
  }, [updateRecentNotes])

  const removeRecentNotes = React.useCallback((noteIds: Array<string | number>) => {
    const removedIds = new Set(
      noteIds
        .map((noteId) => String(noteId || '').trim())
        .filter(Boolean)
    )
    if (removedIds.size === 0) return
    updateRecentNotes((current) => {
      const next = current.filter((entry) => !removedIds.has(String(entry.id)))
      if (next.length === current.length) return current
      return next
    })
  }, [updateRecentNotes])

  const loadDetail = React.useCallback(
    async (
      id: string | number,
      ownedRequest?: NotesOwnedRequestOptions,
      savedEditRevision?: number,
      accepted?: () => () => boolean,
    ): Promise<boolean> => {
      if (
        activeSaveRef.current &&
        ownedRequest?.abortSignal !== activeSaveRef.current.signal
      ) {
        activeSaveRef.current.abort();
        activeSaveRef.current = null;
        savingInFlightRef.current = false;
        setSaving(false);
      }
      const requestAuthorityScope = authorityScope;
      const requestEpoch = authorityEpochRef.current;
      const noteEpoch = ++noteSelectionEpochRef.current;
      pendingSelectionEpochRef.current = String(selectedIdRef.current) !== String(id) ? noteEpoch : null;
      const editRevision =
        savedEditRevision ?? editRevisionRef.current.revision;
      const mutation = dirtyRevisionRef.current;
      const isCurrent = () =>
        !ownedRequest?.abortSignal.aborted &&
        authorityEpochRef.current === requestEpoch &&
        authorityScopeRef.current === requestAuthorityScope &&
        noteSelectionEpochRef.current === noteEpoch;
      if (requestAuthorityScope === null) return false;
      clearAssistUndoState();
      setLoadingDetail(true);
      try {
        const d = await bgRequest<any>({
          ...ownedRequest,
          path: noteResourcePath(id) as any,
          method: "GET" as any,
        });
        if (
          !isCurrent() ||
          dirtyRevisionRef.current !== mutation ||
          editRevisionRef.current.revision !== editRevision
        )
          return false;
        const modePresent =
          d !== null &&
          typeof d === "object" &&
          Object.hasOwn(d, "content_language");
        const temporaryNote = temporaryLanguageRef.current;
        const sameNote =
          String(selectedId) === String(id) ||
          (temporaryNote?.noteId === String(id) &&
            temporaryNote.authority === authorityScope &&
            temporaryNote.connectionEpoch === connectionEpoch &&
            temporaryNote.epoch === authorityEpochRef.current);
        canonicalLanguageAbsentRef.current =
          !modePresent &&
          (!sameNote || editRevisionRef.current.contentLanguage === undefined);
        if (modePresent || !sameNote) setTemporaryLanguage(null);
        const loadedTitle = String(d?.title || `Note ${id}`);
        savedTitleRef.current = { noteId: String(id), title: String(d?.title || "") };
        selectedIdRef.current = id;
        setSelectedId(id);
        setImplicitDefaultLanguage(false);
        const documentTitle = String(d?.title || "");
        const documentContent = d?.content_language == null || d?.content_language === "markdown" ? stripKnowledgeNoteProvenance(String(d?.content || "")) : String(d?.content || "");
        const documentKeywords = extractKeywords(d);
        const documentLanguage = d?.content_language !== undefined ? d.content_language : String(selectedId) === String(id) ? editRevisionRef.current.contentLanguage : undefined;
        setTitle(documentTitle);
        setContent(documentContent);
        setContentLanguageState((previous) =>
          d?.content_language !== undefined
            ? d.content_language
            : String(selectedId) === String(id)
              ? previous
              : undefined,
        );
        setEditorKeywords(documentKeywords);
        assignSelectedVersion(toNoteVersion(d));
        setSelectedLastSavedAt(toNoteLastModified(d));
        const rawMeta = d && typeof d === "object" ? (d as any).metadata : null;
        const head = knowledgeNoteHead(d, String(d?.content || ''));
        setOriginalMetadata({ ...(rawMeta && typeof rawMeta === 'object' ? rawMeta : {}), ...head, ...(head.knowledge_provenance || {}) });
        const rawStudio = d && typeof d === "object" ? (d as any).studio : null;
        setSelectedStudioSummary(
          rawStudio && typeof rawStudio === "object"
            ? { ...(rawStudio as NoteStudioDocumentSummary) }
            : null,
        );
        const links = extractBacklink(d);
        setBacklinkConversationId(links.conversation_id);
        setBacklinkMessageId(links.message_id);
        setDirtyFlag(false);
        interruptedSaveRef.current = false;
        dispatchSave({type: 'loaded', acknowledged: isOnline && toNoteVersion(d) != null && Boolean(toNoteLastModified(d))});
        setSaveRecoveryNotice(null);
        setEditProvenance({ mode: "manual" });
        setMonitoringNotice(null);
        clearTaskState();
        setRemoteVersionInfo(null);
        setEditorCursorIndex(0);
        replaceWysiwygHtml(
          d?.content_language === null || d?.content_language === "markdown"
            ? markdownToWysiwygHtml(String(d?.content || ""))
            : "<p><br/></p>",
        );
        setWysiwygSessionDirty(false);
        markdownBeforeWysiwygRef.current = String(d?.content || "");
        rememberRecentNote(id, loadedTitle);
        let acceptedDocument = { title: documentTitle, content: documentContent, contentLanguage: documentLanguage, implicitDefaultLanguage: false, editorKeywords: documentKeywords, backlinkConversationId: links.conversation_id, backlinkMessageId: links.message_id };
        const queuedDraft = offlineDraftQueueRef.current[`note:${String(id)}`];
        if (queuedDraft) {
          acceptedDocument = applyOfflineDraftToEditor(
            queuedDraft.content_language === undefined &&
              queuedDraft.baseVersion != null &&
              queuedDraft.baseVersion === toNoteVersion(d) &&
              d?.content_language !== undefined
              ? { ...queuedDraft, content_language: d.content_language }
              : queuedDraft,
          );
        }
        // Publish the accepted document before task refresh captures its editor lifetime.
        const previous = editRevisionRef.current;
        const acceptedSnapshot = { ...acceptedDocument, originalMetadata: previous.originalMetadata, wysiwygInputCount: previous.wysiwygInputCount };
        const authoredDraftChanged = (Object.keys(acceptedSnapshot) as Array<keyof typeof acceptedSnapshot>).some((key) => key !== 'originalMetadata' && previous[key] !== acceptedSnapshot[key]);
        editRevisionRef.current = { ...acceptedSnapshot, revision: previous.revision + (authoredDraftChanged ? 1 : 0) };
        const applied = accepted?.();
        await refreshTaskStateForNote(id, ownedRequest);
        return isCurrent() && (!applied || applied());
      } catch {
        if (isCurrent()) message.error("Failed to load note");
        return false;
      } finally {
        if (pendingSelectionEpochRef.current === noteEpoch) pendingSelectionEpochRef.current = null;
        if (isCurrent()) setLoadingDetail(false);
      }
    },
    [authorityScope, clearAssistUndoState, setLoadingDetail, selectedId, connectionEpoch, setTemporaryLanguage, setContent, setContentLanguageState, setEditorKeywords, assignSelectedVersion, setOriginalMetadata, setDirtyFlag, dispatchSave, isOnline, setSaveRecoveryNotice, setMonitoringNotice, clearTaskState, replaceWysiwygHtml, rememberRecentNote, refreshTaskStateForNote, applyOfflineDraftToEditor, message],
  );

  const dismissTaskActivity = React.useCallback(async (eventId: string) => {
    const normalizedEventId = String(eventId || '').trim()
    const noteId = selectedIdRef.current
    const event = taskActivityEventsRef.current.find((item) => String(item.id) === normalizedEventId &&
      noteId != null && String(item.note_id) === String(noteId))
    if (!normalizedEventId || !event) return
    const operation = captureNoteMutation()
    const controller = new AbortController()
    const unregister = operation.register(controller)
    const isCurrent = () => !controller.signal.aborted && operation.isEditorCurrent() &&
      taskActivityEventsRef.current.includes(event)
    try {
      if (!operation.scope || !operation.config) return
      const user = await tldwAuth.getCurrentUser()
      if (!isCurrent() || !user?.is_active || user.id == null ||
          createNotesGraphAuthorityScope(operation.config.serverUrl, user.id) !== operation.scope) return
      const ownedRequest: NotesOwnedRequestOptions = {
        servicePromptConfig: {
          serverUrl: operation.config.serverUrl, authMode: operation.config.authMode,
          authSource: operation.config.authSource, orgId: operation.config.orgId,
          expectedUserId: user.id,
          expectedSingleUserApiKeyScope: operation.config.authMode === 'single-user'
            ? deriveSingleUserApiKeyCredentialScope('single-user', operation.config.apiKey) : undefined
        },
        abortSignal: controller.signal, headers: { 'X-TLDW-Expected-User-ID': String(user.id) }
      }
      await markTaskActivityRead(normalizedEventId, { dismissed: true }, ownedRequest)
      if (!isCurrent()) return
      setTaskActivityEvents((current) => operation.isEditorCurrent() ? current.filter((item) => item !== event) : current)
    } catch {
      // Keep the original notice until its dismissal is acknowledged.
    } finally {
      controller.abort()
      unregister()
    }
  }, [captureNoteMutation])

  const inspectTaskActivity = React.useCallback(() => {
    if (selectedId == null) return
    void refreshTaskStateForNote(selectedId)
  }, [refreshTaskStateForNote, selectedId])

  const resetEditor = React.useCallback((options?: { startNewDraft?: boolean; contentLanguage?: string | null; implicitDefaultLanguage?: boolean }) => {
    const languageState = options && Object.hasOwn(options, 'contentLanguage') ? options : undefined;
    const queue = offlineDraftQueueRef.current;
    const previous = queue[newDraftKeyRef.current];
    if (options?.startNewDraft && previous) {
      setOfflineDraftQueue({ ...queue, [previous.key]: { ...previous, editorClosed: true } });
    }
    newDraftKeyRef.current = newOfflineDraftKey();
    canonicalLanguageAbsentRef.current = false;
    setTemporaryLanguage(null);
    setLoadingDetail(false);
    setSaveRecoveryNotice(null);
    noteSelectionEpochRef.current += 1
    pendingSelectionEpochRef.current = null
    activeSaveRef.current?.abort()
    activeSaveRef.current = null
    activeSavePromiseRef.current = null
    savingInFlightRef.current = false
    setSaving(false)
    clearAssistUndoState()
    savedTitleRef.current = null
    selectedIdRef.current = null
    setSelectedId(null)
    setTitle('')
    setContent('')
    setContentLanguageState(languageState ? languageState.contentLanguage : null);
    setImplicitDefaultLanguage(languageState ? languageState.implicitDefaultLanguage && languageState.contentLanguage === null : true);
    setEditorKeywords([])
    setOriginalMetadata(null)
    setSelectedStudioSummary(null)
    assignSelectedVersion(null)
    setSelectedLastSavedAt(null)
    setBacklinkConversationId(null)
    setBacklinkMessageId(null)
    setDirtyFlag(false)
    interruptedSaveRef.current = false
    dispatchSave({ type: 'loaded', acknowledged: false })
    setEditProvenance({ mode: 'manual' })
    setMonitoringNotice(null)
    clearTaskState()
    setRemoteVersionInfo(null)
    setEditorCursorIndex(null)
    replaceWysiwygHtml(EMPTY_WYSIWYG_HTML)
    setWysiwygSessionDirty(false)
    markdownBeforeWysiwygRef.current = null
  }, [assignSelectedVersion, clearAssistUndoState, clearTaskState, dispatchSave, replaceWysiwygHtml, setContent, setContentLanguageState, setDirtyFlag, setEditorKeywords, setLoadingDetail, setMonitoringNotice, setOriginalMetadata, setOfflineDraftQueue, setSaveRecoveryNotice, setTemporaryLanguage])

  /** User-facing reason a save did not reach the server (NS-02, NS-03). */
  const describeSaveFailure = React.useCallback(
    (failure: NoteSaveFailure | null, keptOnDevice: boolean): string => {
      switch (failure?.kind) {
        case 'conflict':
          return t('option:notesSearch.saveConflictExplained', {
            defaultValue:
              'This note was changed in another tab or device. Your edits are still here: keep your version, use theirs, or copy your text.'
          })
        case 'validation':
          return [
            t('option:notesSearch.saveRejected', { defaultValue: 'The server did not accept this note.' }),
            failure.message
          ].filter(Boolean).join(' ')
        case 'auth':
          return t('option:notesSearch.saveNotAllowed', {
            defaultValue: 'You are signed out or no longer have access to this note. Sign in again, then retry.'
          })
        case 'missing':
          return t('option:notesSearch.saveNoteMissing', {
            defaultValue: 'This note no longer exists on the server. Copy your text to keep it.'
          })
        case 'server':
          return keptOnDevice
            ? t('option:notesSearch.saveServerErrorKept', {
                defaultValue: 'The server had a problem saving. A copy is kept on this device and saving will retry automatically.'
              })
            : t('option:notesSearch.saveServerError', {
                defaultValue: 'The server had a problem saving. Saving will retry automatically.'
              })
        case 'network':
          return keptOnDevice
            ? t('option:notesSearch.saveUnreachableKept', {
                defaultValue: 'Could not reach the server. A copy is kept on this device and saving will retry automatically.'
              })
            : t('option:notesSearch.saveUnreachable', {
                defaultValue: 'Could not reach the server. Saving will retry automatically.'
              })
        default:
          return t('option:notesSearch.saveErrorRecovery', {
            defaultValue: 'Save failed. Your edits are still in the editor.'
          })
      }
    },
    [t]
  )

  /** True when the offline queue holds exactly what the editor shows. */
  const isDraftKeptOnDevice = React.useCallback(() => {
    const snapshot = editRevisionRef.current
    const queued = offlineDraftQueueRef.current[offlineDraftKeyFor(selectedIdRef.current, newDraftKeyRef.current)]
    return Boolean(
      queued &&
        queued.syncState !== 'conflict' &&
        queued.title === snapshot.title &&
        // A queued draft carries the note's knowledge provenance marker; the editor does not.
        stripKnowledgeNoteProvenance(queued.content) === snapshot.content
    )
  }, [])

  /**
   * Let an in-flight save finish, then save what is still pending. The leave
   * flush keeps going while newer edits arrive; a note switch saves once and
   * lets the caller decide about edits typed meanwhile.
   */
  const settlePendingEdits = React.useCallback(
    async (trigger: 'switch' | 'leave'): Promise<'clean' | 'saved' | 'failed'> => {
      const operation = captureNoteMutation()
      clearAutosaveTimeout()
      let saved = false
      for (let round = 0; round < 4; round += 1) {
        if (!operation.isOwnerCurrent()) return 'failed'
        const inFlight = activeSavePromiseRef.current
        if (inFlight) {
          saved = (await inFlight.catch(() => false)) || saved
          if (!operation.isOwnerCurrent()) return 'failed'
          continue
        }
        if (!isDirtyRef.current) return saved ? 'saved' : 'clean'
        const snapshot = editRevisionRef.current
        if (!snapshot.title.trim() && !snapshot.content.trim()) return 'failed'
        if (!saveNoteRef.current || !canStartNoteSave(saveStateRef.current, trigger)) return 'failed'
        const ok = await saveNoteRef.current({ showSuccessMessage: false, trigger }).catch(() => false)
        if (!operation.isOwnerCurrent() || !ok) return 'failed'
        saved = true
        if (trigger === 'switch') return 'saved'
      }
      return isDirtyRef.current ? 'failed' : saved ? 'saved' : 'clean'
    },
    [captureNoteMutation, clearAutosaveTimeout]
  )

  const markEditsDiscarded = React.useCallback(() => {
    discardedRevisionRef.current = editRevisionRef.current.revision
    dropOfflineDraftNow(offlineDraftKeyFor(selectedIdRef.current, newDraftKeyRef.current))
  }, [dropOfflineDraftNow])

  /** Ask what to do with edits that could not be saved (cause-specific, NS-02/NS-03). */
  const askAboutUnsavedEdits = React.useCallback(
    (trigger: 'switch' | 'leave') =>
      new Promise<'saved' | 'continue' | 'discard' | 'stay'>((resolve) => {
        const operation = captureNoteMutation()
        const state = saveStateRef.current
        const keptOnDevice = isDraftKeptOnDevice()
        const title = t('option:notesSearch.unsavedEditsTitle', {
          defaultValue: 'Your latest edits are not saved'
        })
        const stayText = t('option:notesSearch.stayOnNote', { defaultValue: 'Stay on this note' })
        if (state.status === 'conflict') {
          Modal.confirm({
            title,
            content: describeSaveFailure({ kind: 'conflict', status: 409, message: '' }, false),
            okText: t('option:notesSearch.discardMyChanges', { defaultValue: 'Discard my changes' }),
            okButtonProps: { danger: true },
            cancelText: stayText,
            onOk: () => resolve('discard'),
            onCancel: () => resolve('stay')
          })
          return
        }
        if (keptOnDevice) {
          Modal.confirm({
            title,
            content: describeSaveFailure(state.failure, true),
            okText: t('option:notesSearch.continueSyncLater', { defaultValue: 'Continue, sync later' }),
            cancelText: stayText,
            onOk: () => resolve('continue'),
            onCancel: () => resolve('stay')
          })
          return
        }
        const modalRef = Modal.confirm({
          title,
          content: describeSaveFailure(state.failure, false),
          okText: t('option:notesSearch.retrySave', { defaultValue: 'Try saving again' }),
          cancelText: stayText,
          okButtonProps: { type: 'primary' },
          onOk: async () => {
            if (!operation.isOwnerCurrent()) { resolve('stay'); return }
            const saved = await (saveNoteRef.current?.({ showSuccessMessage: true, trigger }) ?? Promise.resolve(false))
              .catch(() => false)
            resolve(operation.isOwnerCurrent() && saved ? 'saved' : 'stay')
          },
          onCancel: () => resolve('stay'),
          footer: (_, { OkBtn, CancelBtn }) => (
            <>
              <CancelBtn />
              <Button
                danger
                onClick={() => {
                  modalRef.destroy()
                  resolve('discard')
                }}
              >
                {t('option:notesSearch.discardChanges', { defaultValue: 'Discard changes' })}
              </Button>
              <OkBtn />
            </>
          ),
        })
      }),
    [captureNoteMutation, describeSaveFailure, isDraftKeptOnDevice, t]
  )

  /**
   * Before the editor changes note or the page goes away: flush pending edits
   * and only ask when they could not be saved (NS-01).
   */
  const confirmDiscardIfDirty = React.useCallback(
    async (onSaved?: () => void, options?: { trigger?: 'switch' | 'leave' }) => {
      const trigger = options?.trigger ?? 'switch'
      const operation = captureNoteMutation()
      if (!isDirtyRef.current && !activeSavePromiseRef.current) return true
      if (!persistOfflineDraft({ syncState: 'queued' })) {
        setSaveRecoveryNotice({kind: 'error', message: 'Local draft storage failed. Stay here and retry Save.'})
        return false
      }
      const outcome = await settlePendingEdits(trigger)
      if (!operation.isOwnerCurrent()) return false
      if (outcome === 'clean') return true
      if (outcome === 'saved') {
        onSaved?.()
        return true
      }
      const snapshot = editRevisionRef.current
      if (!snapshot.title.trim() && !snapshot.content.trim()) {
        const ok = await confirmDanger({
          title: t('option:notesSearch.unsavedChangesTitle', { defaultValue: 'Save changes?' }),
          content: t('option:notesSearch.unsavedChangesContent', {
            defaultValue: 'Your changes could not be saved automatically. What would you like to do?'
          }),
          okText: t('option:notesSearch.discardChanges', { defaultValue: 'Discard changes' }),
          cancelText: t('common:cancel', { defaultValue: 'Cancel' })
        })
        if (!operation.isOwnerCurrent()) return false
        if (ok) markEditsDiscarded()
        return ok
      }
      const choice = await askAboutUnsavedEdits(trigger)
      if (!operation.isOwnerCurrent()) return false
      if (choice === 'saved') {
        onSaved?.()
        return true
      }
      if (choice === 'discard') markEditsDiscarded()
      return choice !== 'stay'
    },
    [askAboutUnsavedEdits, captureNoteMutation, confirmDanger, markEditsDiscarded, persistOfflineDraft, setSaveRecoveryNotice, settlePendingEdits, t]
  )
  const confirmDiscardIfDirtyRef = React.useRef(confirmDiscardIfDirty)
  confirmDiscardIfDirtyRef.current = confirmDiscardIfDirty

  const switchListMode = React.useCallback(
    async (nextMode: 'active' | 'trash') => {
      if (nextMode === listMode) return
      const ok = await confirmDiscardIfDirty()
      if (!ok) return
      resetEditor()
      setListMode(nextMode)
      setPage(1)
      if (nextMode === 'trash') {
        setQuery('')
        setQueryInput('')
        setKeywordTokens([])
        setSelectedNotebookId(null)
      }
    },
    [confirmDiscardIfDirty, listMode, resetEditor, setListMode, setPage, setQuery, setQueryInput, setKeywordTokens, setSelectedNotebookId]
  )

  const openSourceNote = React.useCallback(async (id: string, signal: AbortSignal): Promise<'opened' | 'cancelled' | 'unavailable'> => {
    const requestEpoch = authorityEpochRef.current
    const requestAuthorityScope = authorityScope
    const capturedConfig = connectionConfig ? { ...connectionConfig } : null
    let selectionEpoch = noteSelectionEpochRef.current
    let editRevision = editRevisionRef.current.revision
    let dirtyRevision = dirtyRevisionRef.current
    const controller = new AbortController()
    const abort = () => controller.abort()
    signal.addEventListener('abort', abort, { once: true })
    authorityRequestsRef.current.add(controller)
    const isCurrent = () => !signal.aborted && !controller.signal.aborted && authorityEpochRef.current === requestEpoch && authorityScopeRef.current === requestAuthorityScope
    try {
      const confirmed = await confirmDiscardIfDirty(() => {
        selectionEpoch = noteSelectionEpochRef.current
        dirtyRevision = dirtyRevisionRef.current
      })
      if (!confirmed || !isCurrent() || dirtyRevisionRef.current !== dirtyRevision || noteSelectionEpochRef.current !== selectionEpoch) return 'cancelled'
      if (!requestAuthorityScope || !capturedConfig) return 'unavailable'
      editRevision = editRevisionRef.current.revision
      if (!id || id.length > 200) {
        resetEditor()
        return 'unavailable'
      }
      const user = await tldwAuth.getCurrentUser()
      if (!isCurrent() || noteSelectionEpochRef.current !== selectionEpoch || editRevisionRef.current.revision !== editRevision) return 'cancelled'
      if (!user?.is_active || user.id == null || createNotesGraphAuthorityScope(capturedConfig.serverUrl, user.id) !== requestAuthorityScope) {
        resetEditor()
        return 'unavailable'
      }
      selectionEpoch += 1
      const opened = await loadDetail(id, {
        servicePromptConfig: {
          serverUrl: capturedConfig.serverUrl,
          authMode: capturedConfig.authMode,
          authSource: capturedConfig.authSource,
          orgId: capturedConfig.orgId,
          expectedUserId: user.id,
          expectedSingleUserApiKeyScope: capturedConfig.authMode === 'single-user'
            ? deriveSingleUserApiKeyCredentialScope('single-user', capturedConfig.apiKey) : undefined
        },
        headers: { 'X-TLDW-Expected-User-ID': String(user.id) },
        abortSignal: controller.signal
      })
      if (!isCurrent()) return 'cancelled'
      if (!opened) {
        if (noteSelectionEpochRef.current !== selectionEpoch || editRevisionRef.current.revision !== editRevision) return 'cancelled'
        resetEditor()
      }
      if (opened && isMobileViewport) setMobileSidebarOpen(false)
      return opened ? 'opened' : 'unavailable'
    } catch {
      if (isCurrent() && noteSelectionEpochRef.current === selectionEpoch && editRevisionRef.current.revision === editRevision) resetEditor()
      return isCurrent() ? 'unavailable' : 'cancelled'
    } finally {
      if (authorityEpochRef.current === requestEpoch && authorityScopeRef.current === requestAuthorityScope && noteSelectionEpochRef.current === selectionEpoch) setLoadingDetail(false)
      signal.removeEventListener('abort', abort)
      authorityRequestsRef.current.delete(controller)
    }
  }, [authorityScope, connectionConfig, confirmDiscardIfDirty, isMobileViewport, loadDetail, resetEditor, setLoadingDetail, setMobileSidebarOpen])

  const handleSelectNote = React.useCallback(
    async (id: string | number): Promise<boolean> => {
      const ok = await confirmDiscardIfDirty()
      if (!ok) return false
      const opened = await loadDetail(id)
      if (!opened) return false
      if (isMobileViewport) {
        setMobileSidebarOpen(false)
      }
      return true
    },
    [confirmDiscardIfDirty, isMobileViewport, loadDetail, setMobileSidebarOpen]
  )

  const captureMarkdownWriter = () => {
    // A stale event closure cannot start a writer after a synchronous mutation.
    if (
      dirtyRevisionRef.current !== renderedMutation ||
      noteSelectionEpochRef.current !== renderedSession
    )
      return null;
    const capture = (
      session: number,
      noteId: string | number | null,
      ownLoading = false,
    ) => {
      const source = contentRef.current;
      const mutation = dirtyRevisionRef.current;
      const language = languageRevisionRef.current.language;
      const languageRevision = languageRevisionRef.current.revision;
      const inputMode = editorInputModeRef.current;
      const scope = authorityScopeRef.current;
      const epoch = authorityEpochRef.current;
      const connection = connectionEpochRef.current;
      const isCurrent = () =>
        !editorDisabledRef.current &&
        (ownLoading || !loadingDetailRef.current) &&
        Boolean(scope) &&
        authorityScopeRef.current === scope &&
        authorityEpochRef.current === epoch &&
        connectionEpochRef.current === connection &&
        noteSelectionEpochRef.current === session &&
        dirtyRevisionRef.current === mutation &&
        contentRef.current === source &&
        languageRevisionRef.current.language === language &&
        languageRevisionRef.current.revision === languageRevision &&
        (language === null || language === "markdown") &&
        editorInputModeRef.current === inputMode &&
        saveStateRef.current.status !== 'conflict' &&
        saveRecoveryNoticeRef.current?.kind !== "conflict" &&
        offlineDraftQueueRef.current[`note:${String(noteId)}`]?.syncState !==
          "conflict";
      return { content: source, inputMode, isCurrent };
    };
    const initial = capture(renderedSession, selectedId);
    if (!initial.isCurrent()) return null;
    const epoch = authorityEpochRef.current;
    const scope = authorityScopeRef.current;
    const mutation = dirtyRevisionRef.current;
    const languageRevision = languageRevisionRef.current.revision;
    return {
      ...initial,
      reload: async (id: string | number, confirm = false) => {
        if (!initial.isCurrent()) return null;
        if (
          confirm &&
          (!(await confirmDiscardIfDirty()) || !initial.isCurrent())
        )
          return null;
        const expectedSession = noteSelectionEpochRef.current + 1;
        let applied: ReturnType<typeof capture> | null = null;
        const loaded = await loadDetail(id, undefined, undefined, () => {
          applied = capture(expectedSession, id, true);
          return applied.isCurrent;
        });
        // Exactly this load's issued token, never a rendered delta or an interval.
        const admission = applied ?? {
          ...initial,
          isCurrent: () =>
            noteSelectionEpochRef.current === expectedSession &&
            authorityEpochRef.current === epoch &&
            authorityScopeRef.current === scope &&
            dirtyRevisionRef.current === mutation &&
            contentRef.current === initial.content &&
            languageRevisionRef.current.revision === languageRevision &&
            (languageRevisionRef.current.language === null ||
              languageRevisionRef.current.language === "markdown") &&
            !editorDisabledRef.current &&
            saveStateRef.current.status !== 'conflict' &&
        saveRecoveryNoticeRef.current?.kind !== "conflict" &&
            offlineDraftQueueRef.current[`note:${String(id)}`]?.syncState !==
              "conflict",
        };
        return {
          loaded,
          isCurrent: () => !loadingDetailRef.current && admission.isCurrent(),
        };
      },
    };
  };

  const captureExport = () => {
    if (
      editorDisabledRef.current ||
      loadingDetailRef.current ||
      !authorityScope ||
      authorityScopeRef.current !== authorityScope ||
      authorityEpochRef.current !== languageOwnerEpoch ||
      connectionEpochRef.current !== connectionEpoch ||
      noteSelectionEpochRef.current !== renderedSession
    )
      return null;
    return {
      ...knowledgeNoteHead(
        { ...editRevisionRef.current.originalMetadata, content_language: canonicalLanguageRef.current },
        contentRef.current,
      ),
      id: selectedId,
      title,
      content: contentRef.current,
      content_language:
        selectedId == null &&
        editRevisionRef.current.implicitDefaultLanguage &&
        temporaryLanguageRef.current
          ? undefined
          : canonicalLanguageRef.current,
      keywords: editorKeywords,
    };
  };

  // ---- version conflict ----
  const isVersionConflictError = React.useCallback((error: any) => {
    if (!isDefinitiveWriteRejection(error)) return false
    const msg = String(error?.message || '')
    const lower = msg.toLowerCase()
    const status = error?.status ?? error?.response?.status
    return (
      status === 409 ||
      lower.includes('expected-version') ||
      lower.includes('expected_version') ||
      lower.includes('version mismatch')
    )
  }, [])

  /** Load the server copy; the local text goes to the clipboard first. */
  const takeTheirVersion = React.useCallback(async ({ copyCleanDraft = true }: { copyCleanDraft?: boolean } = {}): Promise<boolean> => {
    const noteId = selectedIdRef.current
    if (noteId == null) return false
    clearAutosaveTimeout()
    const hasLocalDraft = isDirtyRef.current || saveStateRef.current.status === 'conflict'
    const shouldCopy = copyCleanDraft || hasLocalDraft
    const local = editRevisionRef.current
    const requestEpoch = authorityEpochRef.current
    const requestAuthorityScope = authorityScope
    const capturedConfig = connectionConfig ? { ...connectionConfig } : null
    let selectionEpoch = noteSelectionEpochRef.current
    const controller = new AbortController()
    authorityRequestsRef.current.add(controller)
    const isCurrent = () => !controller.signal.aborted && authorityEpochRef.current === requestEpoch &&
      authorityScopeRef.current === requestAuthorityScope && noteSelectionEpochRef.current === selectionEpoch &&
      String(selectedIdRef.current) === String(noteId)
    const hasOriginalDraft = () => isCurrent() && editRevisionRef.current.revision === local.revision
    try {
      let copied = false
      if (shouldCopy) {
        // Must run before any other await (see writeClipboardText).
        copied = await writeClipboardText(
          buildSingleNoteCopyText(
            { id: noteId, title: local.title, content: local.content, keywords: local.editorKeywords },
            'markdown'
          )
        )
        if (!hasOriginalDraft()) return false
        if (!copied) {
          const ok = await confirmDanger({
            title: t('option:notesSearch.useTheirVersionTitle', { defaultValue: 'Use their version?' }),
            content: t('option:notesSearch.useTheirVersionNoCopy', {
              defaultValue: 'Your text could not be copied to the clipboard. Using their version discards your edits.'
            }),
            okText: t('option:notesSearch.useTheirVersion', { defaultValue: 'Use their version' }),
            cancelText: t('option:notesSearch.keepEditingAction', { defaultValue: 'Keep editing' })
          })
          if (!ok || !hasOriginalDraft()) return false
        }
      }
      if (!requestAuthorityScope || !capturedConfig) return false
      const user = await tldwAuth.getCurrentUser()
      if (!hasOriginalDraft() || !user?.is_active || user.id == null ||
          createNotesGraphAuthorityScope(capturedConfig.serverUrl, user.id) !== requestAuthorityScope) return false
      const ownedRequest: NotesOwnedRequestOptions = {
        servicePromptConfig: {
          serverUrl: capturedConfig.serverUrl,
          authMode: capturedConfig.authMode,
          authSource: capturedConfig.authSource,
          orgId: capturedConfig.orgId,
          expectedUserId: user.id,
          expectedSingleUserApiKeyScope: capturedConfig.authMode === 'single-user'
            ? deriveSingleUserApiKeyCredentialScope('single-user', capturedConfig.apiKey) : undefined
        },
        headers: { 'X-TLDW-Expected-User-ID': String(user.id) },
        abortSignal: controller.signal
      }
      dropOfflineDraftNow(offlineDraftKeyFor(noteId, newDraftKeyRef.current))
      selectionEpoch += 1
      const loaded = await loadDetail(noteId, ownedRequest, local.revision)
      if (!loaded || !isCurrent()) return false
      void refetch()
      if (shouldCopy) {
        message.info({
          content: copied
            ? t('option:notesSearch.reloadConflictCopied', {
                defaultValue: 'Loaded the latest version from the server. Your unsaved edits were copied to the clipboard.'
              })
            : t('option:notesSearch.loadedTheirVersion', { defaultValue: 'Loaded the latest version from the server.' }),
          duration: 8
        })
      }
      return true
    } catch {
      return false
    } finally {
      if (authorityEpochRef.current === requestEpoch && authorityScopeRef.current === requestAuthorityScope && noteSelectionEpochRef.current === selectionEpoch) setLoadingDetail(false)
      authorityRequestsRef.current.delete(controller)
    }
  }, [authorityScope, clearAutosaveTimeout, confirmDanger, connectionConfig, dropOfflineDraftNow, loadDetail, message, refetch, setLoadingDetail, t])

  const reloadSelectedNoteAfterConflict = takeTheirVersion

  // Compatibility entry point for conflict toasts and callers reloading another note.
  const reloadNotes = React.useCallback(async (noteId?: string | number | null) => {
    const currentId = selectedIdRef.current
    const target = noteId ?? currentId
    if (target != null && currentId != null && String(target) === String(currentId)) {
      await takeTheirVersion({ copyCleanDraft: false })
      return
    }
    const epoch = authorityEpochRef.current
    const scope = authorityScope
    const capturedRefetch = refetch
    if (!scope || authorityEpochRef.current !== epoch || authorityScopeRef.current !== scope) return
    // This captured list refresh already fences its owner's generation.
    await capturedRefetch()
  }, [authorityScope, refetch, takeTheirVersion])

  const handleVersionConflict = React.useCallback((noteId?: string | number | null) => {
    const epoch = authorityEpochRef.current
    const scope = authorityScopeRef.current
    const selection = noteSelectionEpochRef.current
    const selectedNoteId = selectedIdRef.current
    const reload = () => {
      if (authorityEpochRef.current !== epoch || authorityScopeRef.current !== scope ||
          noteSelectionEpochRef.current !== selection || String(selectedIdRef.current) !== String(selectedNoteId)) return
      void reloadNotes(noteId)
    }
    message.error({
      content: (
        <span
          className="inline-flex items-center gap-2"
          role="alert"
          aria-live="assertive"
          aria-atomic="true"
          tabIndex={0}
          onKeyDown={(event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault()
              reload()
            }
          }}
        >
          <span>This note changed on the server.</span>
          <Button
            type="link"
            size="small"
            onClick={reload}
            aria-label="Reload notes"
          >
            Reload notes
          </Button>
        </span>
      ),
      duration: 6
    })
  }, [message, reloadNotes])

  const toggleTaskCheckboxStatus = React.useCallback(
    async (payload: TaskChecklistTogglePayload) => {
      const task = payload.task
      if (!task || selectedId == null) {
        toggleTaskCheckboxLocal(payload)
        return
      }
      const expectedNoteVersion = selectedVersion ?? task.projection?.note_version ?? null
      if (expectedNoteVersion == null) {
        setTaskConflictNotice(
          t('option:notesSearch_taskConflictNotice', {
            defaultValue: 'Task changed on the server. Reload the note and try again.'
          })
        )
        return
      }

      const operation = captureNoteMutation()
      const controller = new AbortController()
      const unregister = operation.register(controller)
      const isCurrent = () => !controller.signal.aborted && operation.isEditorCurrent()
      try {
        if (!operation.scope || !operation.config) return
        const user = await tldwAuth.getCurrentUser()
        if (!isCurrent()) return
        if (!user?.is_active || user.id == null ||
            createNotesGraphAuthorityScope(operation.config.serverUrl, user.id) !== operation.scope) return
        const ownedRequest: NotesOwnedRequestOptions = {
          servicePromptConfig: {
            serverUrl: operation.config.serverUrl, authMode: operation.config.authMode,
            authSource: operation.config.authSource, orgId: operation.config.orgId,
            expectedUserId: user.id,
            expectedSingleUserApiKeyScope: operation.config.authMode === 'single-user'
              ? deriveSingleUserApiKeyCredentialScope('single-user', operation.config.apiKey) : undefined
          },
          abortSignal: controller.signal,
          headers: { 'X-TLDW-Expected-User-ID': String(user.id) }
        }
        await setNoteTaskStatus([
          {
            task_id: task.id,
            status: payload.nextStatus,
            expected_task_version: task.version,
            expected_note_version: expectedNoteVersion
          }
        ], ownedRequest)
        if (!isCurrent()) return
        setTaskConflictNotice(null)
        await loadDetail(selectedId, ownedRequest, operation.editRevision)
      } catch (error: any) {
        if (!isCurrent()) return
        setTaskConflictNotice(
          t('option:notesSearch_taskConflictNotice', {
            defaultValue: 'Task changed on the server. Reload the note and try again.'
          })
        )
        if (isVersionConflictError(error)) {
          handleVersionConflict(selectedId)
        } else {
          message.error(String(error?.message || '') || 'Task update failed')
        }
      } finally {
        controller.abort()
        unregister()
      }
    },
    [
      captureNoteMutation,
      handleVersionConflict,
      isVersionConflictError,
      loadDetail,
      message,
      selectedId,
      selectedVersion,
      t,
      toggleTaskCheckboxLocal
    ]
  )

  // ---- monitoring ----
  const loadMonitoringNoticeForSavedNote = React.useCallback(
    async (
      noteId: string | number,
      source: 'notes.create' | 'notes.update',
      saveStartedAtMs: number,
      context: {
        isCurrent: () => boolean
        ownerId: string | number
        request: NotesOwnedRequestOptions
        capability: ReturnType<typeof useCallerCapabilities>
      }
    ) => {
      const isCurrent = () => context.isCurrent() &&
        context.capability.refreshAfterForbidden === callerCapabilitiesRef.current.refreshAfterForbidden
      if (!isCurrent() || context.capability.monitoringAlerts !== 'allowed' ||
        String(context.capability.userId ?? '') !== String(context.ownerId)) return
      const controller = new AbortController()
      authorityRequestsRef.current.add(controller)
      try {
        const params = new URLSearchParams()
        params.set('user_id', String(context.ownerId))
        params.set('source', source)
        params.set('unread_only', 'true')
        params.set('limit', '50')
        const response = await bgRequest<any>({
          ...context.request,
          abortSignal: controller.signal,
          path: `/api/v1/monitoring/alerts?${params.toString()}` as any,
          method: 'GET' as any
        })
        if (!isCurrent() || controller.signal.aborted) return
        const items = Array.isArray(response?.items) ? response.items : []
        const noteIdText = String(noteId)
        const minCreatedAtMs = saveStartedAtMs - 5000
        const matchedAlert = items.find((item: any) => {
          if (String(item?.user_id ?? '') !== String(context.ownerId)) return false
          if (String(item?.source_id || '') !== noteIdText) return false
          const createdAtMs = Date.parse(String(item?.created_at || ''))
          if (Number.isFinite(createdAtMs) && createdAtMs < minCreatedAtMs) return false
          return true
        })
        if (!matchedAlert) return

        const severityRaw = String(matchedAlert?.rule_severity || 'info').toLowerCase()
        const severity: MonitoringAlertSeverity =
          severityRaw === 'critical'
            ? 'critical'
            : severityRaw === 'warning'
              ? 'warning'
              : 'info'

        const titleCopy =
          severity === 'critical'
            ? t('option:notesSearch.monitoringAlertCriticalTitle', {
                defaultValue: 'Sensitive-topic alert detected'
              })
            : severity === 'warning'
              ? t('option:notesSearch.monitoringAlertWarningTitle', {
                  defaultValue: 'Monitoring warning detected'
                })
              : t('option:notesSearch.monitoringAlertInfoTitle', {
                  defaultValue: 'Monitored topic detected'
                })

        const guidanceCopy = t('option:notesSearch.monitoringAlertGuidance', {
          defaultValue:
            'Review this note for sensitive material before sharing. You can edit and save again.'
        })

        setMonitoringNotice({
          severity,
          title: titleCopy,
          guidance: guidanceCopy
        })
      } catch (error) {
        if (isCurrent() && !controller.signal.aborted) {
          await context.capability.refreshAfterForbidden(error)
        }
      } finally {
        authorityRequestsRef.current.delete(controller)
      }
    },
    [t, setMonitoringNotice]
  )

  const showKeywordSyncWarning = React.useCallback(
    (warning: KeywordSyncWarning, action: 'created' | 'updated') => {
      if (warning.failedCount <= 0) return
      const keywordSuffix =
        warning.failedKeywords.length > 0 ? ` (${warning.failedKeywords.join(', ')})` : ''
      message.warning(
        `Note ${action}, but ${warning.failedCount} tag${
          warning.failedCount === 1 ? '' : 's'
        } failed to attach${keywordSuffix}.`
      )
    },
    [message]
  )

  // ---- save note ----
  // Every exit of a started save reports to the save machine: a 2xx is the
  // only way to "saved", 409 is a conflict, 400/401/404/422 are fatal and
  // network/5xx back off and keep a copy in the offline queue.
  const saveNote = React.useCallback(
    async ({
      showSuccessMessage = true,
      trigger = 'manual',
      restoreProvenance: requestedRestoreProvenance = false,
      expectedVersion: expectedVersionOverride
    }: SaveNoteOptions = {}) => {
      if (pendingSelectionEpochRef.current != null) return false
      if (savingInFlightRef.current) return false
      const machine = saveStateRef.current
      if (!canStartNoteSave(machine, trigger as NoteSaveTrigger)) {
        if (machine.status === 'conflict' && showSuccessMessage) {
          message.warning(
            t('option:notesSearch.saveConflictChooseFirst', {
              defaultValue: 'This note changed elsewhere. Keep your version, use theirs, or copy your text first.'
            })
          )
        }
        return false
      }
      // A chained leave flush must use the current identity and queued request.
      const noteId = selectedIdRef.current
      const draftKey = offlineDraftKeyFor(noteId, newDraftKeyRef.current)
      const queuedDraft = offlineDraftQueueRef.current[draftKey]
      if (offlineSyncInFlightRef.current != null && queuedDraft?.syncState === 'syncing') {
        // The offline queue is sending this note's draft right now; its result
        // re-arms autosave, and saving in parallel would race it into a 409.
        return false
      }
      const pending = pendingWriteRef.current
      const onlinePending = pending?.authority === authorityEpochRef.current &&
        pending.selection === noteSelectionEpochRef.current ? pending : null
      if (isOnline && !browserReportsOffline() && queuedDraft?.pendingWrite &&
          onlinePending?.request.headers?.['Idempotency-Key'] !== queuedDraft.pendingWrite.key) {
        // After remount the durable queue still owns the unresolved operation.
        // Settle it before a manual save or autosave may issue a fresh write.
        const epoch = authorityEpochRef.current
        if (!persistOfflineDraft({ syncState: 'queued', lastError: null })) return false
        setDirtyFlag(false)
        dispatchSave({ type: 'queued-offline' })
        const sync = await syncOfflineDraftQueueRef.current(queuedDraft.key)
        return Boolean(sync?.synced) && authorityEpochRef.current === epoch && noteSelectionEpochRef.current === sync?.selectionEpoch
      }
      const baseVersion = expectedVersionOverride ?? selectedVersionRef.current
      const snapshot = editRevisionRef.current
      const saveEpoch = ++saveEpochRef.current
      let savedEditRevision = snapshot.revision
      const hasNewerEdits = () => editRevisionRef.current.revision !== savedEditRevision
      const requestAuthorityScope = authorityScope
      const requestEpoch = authorityEpochRef.current
      let requestNoteEpoch = noteSelectionEpochRef.current
      const capturedConfig = connectionConfig ? { ...connectionConfig } : null
      const capability = callerCapabilitiesRef.current
      const pendingRestore = noteId != null &&
        onlinePending?.request.path === `${noteResourcePath(noteId)}/provenance/restore`
      // A retained write already owns this selection. Finish its receipt first.
      const restoreProvenance = onlinePending ? pendingRestore : requestedRestoreProvenance
      const isCurrent = () => saveEpochRef.current === saveEpoch && authorityEpochRef.current === requestEpoch &&
        authorityScopeRef.current === requestAuthorityScope && noteSelectionEpochRef.current === requestNoteEpoch
      if (!onlinePending && !restoreProvenance && noteId == null && snapshot.contentLanguage == null &&
          !isDirtyRef.current && !snapshot.content.trim() && !snapshot.title.trim()) {
        if (showSuccessMessage) {
          message.warning('Nothing to save');
        }
        return false
      }
      if (!onlinePending && !queuedDraft?.pendingWrite && !restoreProvenance && !snapshot.content.length) {
        const kept = persistOfflineDraft({ syncState: 'error', lastError: 'Empty content cannot be saved to this server.' })
        setSaveIndicator('error')
        setSaveRecoveryNotice({ kind: 'error', message: kept
          ? 'Draft kept locally; empty content cannot be saved to this server'
          : 'Local draft storage failed. Stay here and retry Save.' })
        return false
      }
      if ((!isOnline || browserReportsOffline()) && restoreProvenance) return false
      if (!isOnline || browserReportsOffline()) {
        const queuedAt = new Date().toISOString()
        const persisted = persistOfflineDraft({
          syncState: 'queued',
          lastError: null,
          updatedAt: queuedAt
        })
        if (!persisted || !isCurrent()) {
          if (isCurrent()) {
            const unavailableMessage = t('option:notesSearch.offlineSaveUnavailable', {
              defaultValue: 'Offline saving is unavailable until your account and local storage are confirmed. Your changes remain unsaved.'
            })
            lastFailureAtRef.current = Date.now()
            dispatchSave({
              type: 'save-failed',
              failure: { kind: 'network', status: null, message: unavailableMessage },
              queuedOffline: false,
              hasNewerEdits: false
            })
            if (showSuccessMessage) message.error(unavailableMessage)
          }
          return false
        }
        setDirtyFlag(false)
        dispatchSave({ type: 'queued-offline' })
        if (showSuccessMessage) {
          message.info(
            t('option:notesSearch.offlineSavedLocally', {
              defaultValue: 'Saved locally. Sync will resume when connection returns.'
            })
          )
        }
        return true
      }
      if (
        !onlinePending &&
        trigger !== 'keep-mine' &&
        noteId != null &&
        baseVersion != null &&
        remoteVersionInfo &&
        remoteVersionInfo.version > baseVersion
      ) {
        // Saving now would send a stale version: never ask from autosave
        // (NS-N2); the conflict panel offers the explicit choices (NS-03).
        dispatchSave({ type: 'remote-changed' })
        if (showSuccessMessage) {
          message.warning(
            t('option:notesSearch.saveConflictChooseFirst', {
              defaultValue: 'This note changed elsewhere. Keep your version, use theirs, or copy your text first.'
            })
          )
        }
        return false
      }
      // Durable recovery is a synchronous prerequisite, before reserving the
      // shared save promise. A refusal must remain manually retryable.
      if (!persistOfflineDraft({ syncState: 'queued' })) {
        const failureMessage = 'Local draft storage failed. Stay here and retry Save.'
        dispatchSave({
          type: 'save-failed',
          failure: {kind: 'validation', status: null, message: failureMessage},
          queuedOffline: false,
          hasNewerEdits: false,
        })
        setSaveRecoveryNotice({kind: 'error', message: failureMessage})
        return false
      }
      setSaveRecoveryNotice(null)
      let settled = false
      let resolveActiveSave!: (saved: boolean) => void
      const activeSave = new Promise<boolean>((resolve) => {
        resolveActiveSave = resolve
      })
      activeSavePromiseRef.current = activeSave
      savingInFlightRef.current = true
      interruptedSaveRef.current = false
      setSaving(true)
      dispatchSave({ type: 'save-started' })
      setMonitoringNotice(null)
      const saveStartedAtMs = Date.now()
      const controller = new AbortController()
      activeSaveRef.current = controller
      authorityRequestsRef.current.add(controller)
      const acknowledge = () => {
        const newer = hasNewerEdits()
        setDirtyFlag(newer)
        if (newer) dirtySinceRef.current = Date.now()
        setRemoteVersionInfo(null)
        dispatchSave({ type: 'save-succeeded', hasNewerEdits: newer })
        settled = true
      }
      let result = false
      let ownedSaveRequest: NotesOwnedRequestOptions | undefined
      try {
        if (!requestAuthorityScope || !capturedConfig) {
          throw ownerError('The authenticated note owner is unavailable. Reconnect and try again.')
        }
        const user = await tldwAuth.getCurrentUser()
        if (!isCurrent() || controller.signal.aborted) return false
        if (!user?.is_active || user.id == null ||
          createNotesGraphAuthorityScope(capturedConfig.serverUrl, user.id) !== requestAuthorityScope) {
          throw ownerError('The authenticated note owner changed. Reopen the note before saving.')
        }
        const ownedRequest: NotesOwnedRequestOptions = {
          servicePromptConfig: {
            serverUrl: capturedConfig.serverUrl,
            authMode: capturedConfig.authMode,
            authSource: capturedConfig.authSource,
            orgId: capturedConfig.orgId,
            expectedUserId: user.id,
            expectedSingleUserApiKeyScope: capturedConfig.authMode === 'single-user'
              ? deriveSingleUserApiKeyCredentialScope('single-user', capturedConfig.apiKey)
              : undefined
          },
          abortSignal: controller.signal,
          headers: { 'X-TLDW-Expected-User-ID': String(user.id) }
        }
        ownedSaveRequest = ownedRequest
        const request = async (
          init: BgRequestInit<`/${string}`, 'GET' | 'POST' | 'PUT'>,
          onResponse?: (response: NotesWriteResponse, submittedBody: unknown) => void
        ) => {
          if (!isCurrent()) throw new DOMException('Note selection changed', 'AbortError')
          if (init.method === 'POST' || init.method === 'PUT') {
            let pending = pendingWriteRef.current
            if (pending?.authority !== requestEpoch || pending.selection !== requestNoteEpoch || pending.request.path !== init.path) pending = null
            if (!pending) pending = {
              authority: requestEpoch, selection: requestNoteEpoch, revision: savedEditRevision,
              previousTitle: noteId != null && savedTitleRef.current?.noteId === String(noteId) ? savedTitleRef.current.title : null,
              request: JSON.parse(JSON.stringify({ ...init, headers: { ...init.headers, 'Idempotency-Key': crypto.randomUUID() } })),
            }
            pendingWriteRef.current = pending
            savedEditRevision = pending.revision
            init = pending.request
            if (offlineDraftQueueRef.current[draftKey]?.pendingWrite?.key !== init.headers?.['Idempotency-Key'] &&
                !persistOfflineDraft({ syncState: 'queued' })) {
              throw Object.assign(new Error('Local draft storage failed. Stay here and retry Save.'), { code: 'NOTES_RECOVERY_STORAGE' })
            }
          }
          const response = await bgRequest<NotesWriteResponse>({ ...init, ...ownedRequest, headers: { ...init.headers, ...ownedRequest.headers } })
          const submitted = init.body as Record<string, unknown> | undefined
          const restoresHistory = noteId != null && init.path === `${noteResourcePath(noteId)}/provenance/restore`
          const incompleteAck = restoresHistory
            ? !isCompleteRestoreAcknowledgement(response, noteId, Number(init.headers?.['expected-version']), submitted?.expected_provenance_version)
            : submitted && typeof submitted.content === 'string' &&
              (!isCompleteNoteSourceAcknowledgement(response, submitted.content, noteId) ||
                (Object.hasOwn(submitted, 'content_language') && response.content_language !== submitted.content_language))
          if (incompleteAck) {
            throw Object.assign(new Error('Incomplete source acknowledgement; draft kept locally.'), {code: 'NOTES_ACK_INCOMPLETE'})
          }
          onResponse?.(response, init.body)
          if (!isCurrent() || controller.signal.aborted) throw new DOMException('Note selection changed', 'AbortError')
          return response
        }
        const omitUntouchedDefault =
          selectedId == null && implicitDefaultLanguage && contentLanguage === null;
        const portableLanguage = contentLanguage !== undefined && !omitUntouchedDefault;
        const sendsLanguage = onlinePending
          ? Object.hasOwn(onlinePending.request.body ?? {}, 'content_language')
          : !restoreProvenance && portableLanguage
        if (sendsLanguage) {
          const support = await request({ path: NOTES_LANGUAGE_CAPABILITIES_PATH, method: 'GET' })
          if (!decodeNotesLanguageCapability(support).available) throw new Error('Portable language is unavailable; draft kept locally.')
        }
        const monitoringContext = { isCurrent, ownerId: user.id, request: ownedRequest, capability }
        const draftKey = offlineDraftKeyFor(noteId, newDraftKeyRef.current)
        const acknowledgeOfflineDraft = (
          savedNoteId: string | number,
          version: number | null,
          head: KnowledgeNoteHead,
          {
            acknowledgedLanguage,
            keepDraft = hasNewerEdits(),
          }: { acknowledgedLanguage?: string | null; keepDraft?: boolean } = {}
        ) => {
          if (!keepDraft) {
            if (!removeOfflineDraftByKey(draftKey)) throw new Error("Local recovery cleanup failed; draft kept.")
            pendingWriteRef.current = null
            return
          }
          const adoptCreatedMode = omitUntouchedDefault && editRevisionRef.current.implicitDefaultLanguage && editRevisionRef.current.contentLanguage === null
          if (adoptCreatedMode) { setContentLanguageState(acknowledgedLanguage); setImplicitDefaultLanguage(false) }
          const queued = offlineDraftQueueRef.current[draftKey]
          if (!queued) return
          const latest = editRevisionRef.current
          const next = { ...offlineDraftQueueRef.current }
          delete next[draftKey]
          const key = `note:${String(savedNoteId)}`
          next[key] = {
            ...queued, key, noteId: String(savedNoteId), baseVersion: version ?? queued.baseVersion, implicitDefaultLanguage: false,
            pendingWrite: undefined,
            content_language: adoptCreatedMode ? acknowledgedLanguage : latest.contentLanguage, revision: latest.revision, draftVersion: 3,
            title: latest.title, content: latest.content, keywords: [...latest.editorKeywords],
            metadata: { ...latest.originalMetadata, ...head }, backlinkConversationId: latest.backlinkConversationId,
            backlinkMessageId: latest.backlinkMessageId
          }
          if (!offlineDraftStorageKey) throw new Error('Local draft storage unavailable')
          writeNotesEditorOfflineDraftQueue(offlineDraftStorageKey, next)
          offlineDraftQueueRef.current = next
          setOfflineDraftQueue(next)
          pendingWriteRef.current = null
        }
        if (restoreProvenance) {
          if (noteId == null || baseVersion == null || snapshot.originalMetadata?.knowledge_provenance_state !== 'deleted' ||
              !Number.isSafeInteger(snapshot.originalMetadata.knowledge_provenance_version) || snapshot.originalMetadata.knowledge_provenance_version <= 0 ||
              !/^sha256:[a-f0-9]{64}$/.test(snapshot.originalMetadata.knowledge_provenance_hash || ''))
            throw new Error('Reload the removed source history before restoring it.')
          const restored = await request({ path: `${noteResourcePath(noteId)}/provenance/restore`, method: 'POST',
            headers: { 'Content-Type': 'application/json', 'expected-version': String(baseVersion) },
            body: { expected_provenance_version: snapshot.originalMetadata.knowledge_provenance_version, expected_provenance_hash: snapshot.originalMetadata.knowledge_provenance_hash },
          })
          const restoredVersion = toNoteVersion(restored)
          const restoredHead = knowledgeNoteHead(restored)
          // The operation restores history while the editor retains any unsaved text.
          const latestDraft = editRevisionRef.current
          const restoredContent = restored.content ?? ''
          const restoredLinks = extractBacklink(restored)
          const restoredSource = restored.content_language == null || restored.content_language === 'markdown'
            ? stripKnowledgeNoteProvenance(restoredContent)
            : restoredContent
          const queuedEdits = queuedDraft && (
            latestDraft.title !== (restored.title ?? '') ||
            latestDraft.content !== restoredSource ||
            latestDraft.contentLanguage !== restored.content_language ||
            JSON.stringify(latestDraft.editorKeywords) !== JSON.stringify(extractKeywords(restored)) ||
            latestDraft.backlinkConversationId !== restoredLinks.conversation_id ||
            latestDraft.backlinkMessageId !== restoredLinks.message_id
          )
          const keepDraft = Boolean(queuedEdits) || isDirtyRef.current || hasNewerEdits()
          acknowledgeOfflineDraft(noteId, restoredVersion, restoredHead, { keepDraft })
          assignSelectedVersion(Math.max(selectedVersionRef.current || 0, restoredVersion || 0))
          setOriginalMetadata(current => ({ ...current, ...restoredHead }))
          setDirtyFlag(keepDraft)
          dispatchSave({ type: 'save-succeeded', hasNewerEdits: keepDraft })
          settled = true
          result = true
          if (showSuccessMessage) message.success(t('option:notesSearch.sourceHistoryRestored', { defaultValue: 'Retained source history restored. Your edits are still in the editor.' }))
          return true
        }
        const metadata: Record<string, any> = {
          ...(snapshot.originalMetadata || {}),
          keywords: snapshot.editorKeywords
        }
        if (snapshot.backlinkConversationId) metadata.conversation_id = snapshot.backlinkConversationId
        if (snapshot.backlinkMessageId) metadata.message_id = snapshot.backlinkMessageId
        const payload: Record<string, any> = {
          title: snapshot.title || undefined,
          content: (snapshot.contentLanguage == null || snapshot.contentLanguage === "markdown" ? retainKnowledgeNoteProvenance(snapshot.content, snapshot.originalMetadata) : snapshot.content),
          ...knowledgeNoteWriteFields(snapshot.content, { ...snapshot.originalMetadata, content_language: snapshot.contentLanguage }, { create: noteId == null }),
          ...(portableLanguage ? { content_language: snapshot.contentLanguage } : {}),
          metadata,
          keywords: snapshot.editorKeywords
        }
        if (snapshot.backlinkConversationId) payload.conversation_id = snapshot.backlinkConversationId
        if (snapshot.backlinkMessageId) payload.message_id = snapshot.backlinkMessageId
        if (noteId == null) {
          if (!snapshot.title.trim()) {
            // Let the server name an untitled note from its content (NS-02).
            delete payload.title
            payload.auto_title = true
          }
          const created = await request({
            path: '/api/v1/notes/' as any,
            method: 'POST' as any,
            headers: { 'Content-Type': 'application/json' },
            body: payload
          })
          setOriginalMetadata(current => ({ ...current, ...knowledgeNoteHead(created) }))
          const createdKeywordWarning = toKeywordSyncWarning(created)
          const createdVersion = toNoteVersion(created)
          const createdLastSaved = toNoteLastModified(created)
          if (created?.id != null) {
            acknowledgeOfflineDraft(created.id, createdVersion, knowledgeNoteHead(created), { acknowledgedLanguage: created.content_language })
            savedTitleRef.current = { noteId: String(created.id), title: toNoteTitle(created) ?? snapshot.title }
            selectedIdRef.current = created.id
            setSelectedId(created.id)
          }
          if (createdVersion != null) assignSelectedVersion(createdVersion)
          if (createdLastSaved) setSelectedLastSavedAt(createdLastSaved)
          acknowledge()
          if (showSuccessMessage) {
            message.success('Note created')
          }
          if (createdKeywordWarning) {
            showKeywordSyncWarning(createdKeywordWarning, 'created')
          }
            if (omitUntouchedDefault && !Object.hasOwn(created, 'content_language')) {
              const temporary = temporaryLanguageRef.current
              if (temporary?.noteId === null && temporary.authority === requestAuthorityScope) {
                const migrated = {...temporary,noteId:String(created.id)}
                temporaryLanguageRef.current = migrated
                setTemporaryLanguage(migrated)
              }
            }
          result = true
          // The page is going away: the acknowledgement is all the user needs.
          if (trigger === 'leave') return true
          await refetch()
          if (!isCurrent()) return (result = false)
          if (created?.id != null) {
            if (!hasNewerEdits()) {
              requestNoteEpoch = noteSelectionEpochRef.current + 1
              const loaded = await loadDetail(created.id, ownedRequest, savedEditRevision)
              if (!isCurrent()) return (result = false)
              if (loaded && createdLastSaved) setSelectedLastSavedAt(createdLastSaved)
            }
            void loadMonitoringNoticeForSavedNote(created.id, 'notes.create', saveStartedAtMs, monitoringContext)
          }
          return true
        } else {
          const pendingUpdate = pendingWriteRef.current
          const replayingUpdate = pendingUpdate?.authority === requestEpoch && pendingUpdate.selection === requestNoteEpoch &&
            pendingUpdate.request.path === noteResourcePath(noteId) && pendingUpdate.request.method === 'PUT'
          let expectedVersion = baseVersion
          if (expectedVersion == null || (trigger === 'keep-mine' && !replayingUpdate)) {
            const latest = await request({
              path: noteResourcePath(noteId),
              method: 'GET'
            })
            expectedVersion = toNoteVersion(latest)
          }
          if (expectedVersion == null) {
            throw Object.assign(new Error('Missing version; reload and try again'), { status: 428 })
          }
          if (trigger === 'keep-mine' && !replayingUpdate && hasNewerEdits()) {
            throw new DOMException('Note edits changed', 'AbortError')
          }
          const previousSavedTitle = pendingUpdate?.authority === requestEpoch && pendingUpdate.selection === requestNoteEpoch &&
            pendingUpdate.request.path === noteResourcePath(noteId) ? pendingUpdate.previousTitle : (
            savedTitleRef.current?.noteId === String(noteId) ? savedTitleRef.current.title : null)
          const updated = await request(
            {
              path: noteResourcePath(noteId),
              method: 'PUT',
              headers: {
                'Content-Type': 'application/json',
                'expected-version': String(expectedVersion)
              },
              body: payload
            },
            // A rename is saved once the server answers, whatever the editor shows by then.
            // A blank title is not sent, so the server keeps the previous one.
            (saved, submittedBody) =>
              announceSavedTitle(
                noteId,
                previousSavedTitle,
                toNoteTitle(saved) ?? (String((submittedBody as { title?: string } | undefined)?.title || '').trim() || previousSavedTitle),
                requestAuthorityScope
              )
          )
          setOriginalMetadata(current => (updated.knowledge_provenance_version || 0) >= (current?.knowledge_provenance_version || 0) ? { ...current, ...knowledgeNoteHead(updated) } : current)
          const updatedKeywordWarning = toKeywordSyncWarning(updated)
          const updatedVersion = toNoteVersion(updated)
          const updatedLastSaved = toNoteLastModified(updated)
          // Record the acknowledged version before anything else can save.
          if (updatedVersion != null) assignSelectedVersion(updatedVersion)
          setSelectedLastSavedAt(updatedLastSaved || new Date().toISOString())
          acknowledgeOfflineDraft(noteId, updatedVersion, knowledgeNoteHead(updated))
          acknowledge()
          if (showSuccessMessage) {
            message.success('Note updated')
          }
          if (updatedKeywordWarning) {
            showKeywordSyncWarning(updatedKeywordWarning, 'updated')
          }
          result = true
          if (trigger === 'leave') return true
          // Update the row in place; the list refreshes in the background (NS-04).
          syncSavedNoteToList(noteId, updated, { title: snapshot.title, content: snapshot.content, keywords: snapshot.editorKeywords }, { authorityScope: requestAuthorityScope })
          if (updatedVersion == null) {
            try {
              const latest = await request({
                path: noteResourcePath(noteId),
                method: 'GET' as any
              })
              assignSelectedVersion(toNoteVersion(latest))
            } catch (err) {
              if (!isCurrent() || controller.signal.aborted) return (result = false)
              console.debug('[NotesManagerPage] Version refresh after save failed:', err)
            }
          }
          await refreshTaskStateForNote(noteId)
          if (!isCurrent()) return (result = false)
          void loadMonitoringNoticeForSavedNote(noteId, 'notes.update', saveStartedAtMs, monitoringContext)
          return true
        }
      } catch (e: any) {
        if (!isCurrent() || controller.signal.aborted) return (result = false)
        if (settled) {
          // The server already acknowledged; only the follow-up refresh failed.
          console.debug('[NotesManagerPage] Refresh after save failed:', e)
          return result
        }
        if (isDefinitiveWriteRejection(e)) pendingWriteRef.current = null
        const policyUnavailable = isNotesProvenancePolicyUnavailable(e)
        const failure: NoteSaveFailure | null = (e?.code === "NOTES_ACK_INCOMPLETE" || e?.code === "NOTES_RECOVERY_STORAGE") ? {kind: "validation", status: null, message: e.message} : policyUnavailable
          ? { kind: 'validation', status: Number(e?.status) || null, message: t('option:notesSearch.sourceHistoryUnavailable', { defaultValue: NOTES_PROVENANCE_UNAVAILABLE_MESSAGE }) }
          : classifyNoteSaveError(e)
        if (failure?.kind === 'conflict' && !isVersionConflictError(e)) failure.kind = 'server'
        if (isDefinitiveWriteRejection(e)) {
          const queued = offlineDraftQueueRef.current[draftKey]
          if (queued?.pendingWrite) {
            const next = { ...offlineDraftQueueRef.current, [draftKey]: { ...queued, pendingWrite: undefined } }
            setOfflineDraftQueue(next)
          }
        }
        if (failure?.kind === 'conflict') {
          pendingWriteRef.current = null
          const queued = offlineDraftQueueRef.current[draftKey]
          if (queued) {
            const next = { ...offlineDraftQueueRef.current, [draftKey]: { ...queued, pendingWrite: undefined, syncState: 'conflict' as const } }
            setOfflineDraftQueue(next)
          }
          if (noteId != null && ownedSaveRequest) {
            try {
              const current = await bgRequest<NotesWriteResponse & KnowledgeNoteHead>({ ...ownedSaveRequest, path: noteResourcePath(noteId), method: 'GET' })
              if (!isCurrent() || controller.signal.aborted) return (result = false)
              setOriginalMetadata(previous => ({ ...previous, ...knowledgeNoteHead(current) }))
              const remoteVersion = toNoteVersion(current)
              if (remoteVersion != null && baseVersion != null && remoteVersion > baseVersion) {
                setRemoteVersionInfo({ version: remoteVersion, lastModified: toNoteLastModified(current) })
              }
            } catch (error) {
              console.debug('[NotesManagerPage] History refresh after conflict failed:', error)
            }
          }
        }
        if (!failure) {
          dispatchSave({ type: 'save-cancelled', hasPendingEdits: isDirtyRef.current })
          settled = true
          return (result = false)
        }
        let queuedOffline = false
        if (isRetryableNoteSaveFailure(failure.kind)) {
          // Keep the edits on this device while the server is unreachable (NS-05).
          queuedOffline = persistOfflineDraft({ syncState: 'queued', lastError: failure.message })
          lastFailureAtRef.current = Date.now()
        }
        if (!isRetryableNoteSaveFailure(failure.kind)) persistOfflineDraft({syncState: failure.kind === 'conflict' ? 'conflict' : 'error', lastError: failure.message})
        dispatchSave({ type: 'save-failed', failure, queuedOffline, hasNewerEdits: hasNewerEdits() })
        settled = true
        if (showSuccessMessage && (!requestAuthorityScope || policyUnavailable)) {
          // Without a verified owner there is no save state to show the problem in.
          message.error(describeSaveFailure(failure, false))
        }
        // Out of automatic retries: the offline queue owns the draft now.
        if (saveStateRef.current.status === 'offline-queued') setDirtyFlag(false)
        return (result = false)
      } finally {
        authorityRequestsRef.current.delete(controller)
        if (activeSaveRef.current === controller) {
          activeSaveRef.current = null
          savingInFlightRef.current = false
          setSaving(false)
        }
        if (activeSavePromiseRef.current === activeSave) activeSavePromiseRef.current = null
        if (!settled && isCurrent() && saveStateRef.current.status === 'saving') {
          dispatchSave({ type: 'save-cancelled', hasPendingEdits: isDirtyRef.current })
        }
        resolveActiveSave(result)
      }
    },
    [isOnline, authorityScope, connectionConfig, remoteVersionInfo, dispatchSave, setMonitoringNotice, persistOfflineDraft, message, t, setDirtyFlag, setSaveIndicator, setSaveRecoveryNotice, selectedId, implicitDefaultLanguage, contentLanguage, offlineDraftStorageKey, setOfflineDraftQueue, removeOfflineDraftByKey, setContentLanguageState, assignSelectedVersion, setOriginalMetadata, refetch, showKeywordSyncWarning, setTemporaryLanguage, loadMonitoringNoticeForSavedNote, loadDetail, dropOfflineDraftNow, syncSavedNoteToList, refreshTaskStateForNote, announceSavedTitle, isVersionConflictError, describeSaveFailure],
  );

  // Keep ref in sync
  saveNoteRef.current = saveNote

  // ---- offline sync ----
  const syncOfflineDraftEntry = React.useCallback(
    async (draft: OfflineDraftEntry): Promise<OfflineDraftSyncResult> => {
      const requestScope = authorityScope
      const requestEpoch = authorityEpochRef.current
      const capturedConfig = connectionConfig ? { ...connectionConfig } : null
      const authorityChanged = () => !requestScope || authorityEpochRef.current !== requestEpoch || authorityScopeRef.current !== requestScope
      const cancelledResult: OfflineDraftSyncResult = { status: 'error', key: draft.key, message: 'Account changed during draft sync.' }
      if (authorityChanged()) return cancelledResult
      if (!draft.content.length && !draft.pendingWrite)
        return { status: 'error', key: draft.key, message: 'Draft kept locally; empty content cannot be saved to this server' }
      if (!capturedConfig) return cancelledResult
      const metadata: Record<string, any> = {
        ...(draft.metadata || {}),
        keywords: draft.keywords
      }
      if (draft.backlinkConversationId) metadata.conversation_id = draft.backlinkConversationId
      if (draft.backlinkMessageId) metadata.message_id = draft.backlinkMessageId
      const omitUntouchedDefault =
        !draft.noteId && draft.implicitDefaultLanguage === true && draft.content_language === null;
      const portableLanguage = draft.content_language !== undefined && !omitUntouchedDefault;
      const payload: Record<string, any> = {
        title: draft.title || undefined,
        content: (draft.content_language == null || draft.content_language === "markdown" ? retainKnowledgeNoteProvenance(draft.content, draft.metadata) : draft.content),
        ...knowledgeNoteWriteFields(draft.content, { ...draft.metadata, content_language: draft.content_language }, { create: !draft.noteId }),
        ...(portableLanguage ? { content_language: draft.content_language } : {}),
        metadata,
        keywords: draft.keywords
      }
      if (draft.backlinkConversationId) payload.conversation_id = draft.backlinkConversationId
      if (draft.backlinkMessageId) payload.message_id = draft.backlinkMessageId
      if (!draft.noteId && !String(draft.title || '').trim()) {
        // Let the server name an untitled note from its content (NS-02).
        delete payload.title
        payload.auto_title = true
      }

      const controller = new AbortController()
      authorityRequestsRef.current.add(controller)
      try {
        const user = await tldwAuth.getCurrentUser()
        if (
          authorityChanged() || controller.signal.aborted || !user?.is_active ||
          user.id == null || createNotesGraphAuthorityScope(capturedConfig.serverUrl, user.id) !== requestScope
        ) return cancelledResult
        // Reuse the guarded transport in both the browser and extension worker.
        // It checks every credential load and refresh against this verified owner.
        const servicePromptConfig: ServicePromptTargetConfig = {
          serverUrl: capturedConfig.serverUrl,
          authMode: capturedConfig.authMode,
          authSource: capturedConfig.authSource,
          orgId: capturedConfig.orgId,
          expectedUserId: user.id,
          expectedSingleUserApiKeyScope: capturedConfig.authMode === 'single-user'
            ? deriveSingleUserApiKeyCredentialScope('single-user', capturedConfig.apiKey)
            : undefined
        }
        const requestScopeOptions = { servicePromptConfig, abortSignal: controller.signal }
        const ownerHeader = { 'X-TLDW-Expected-User-ID': String(user.id) }
        let pending = draft.pendingWrite
        const sendsLanguage = pending ? Object.hasOwn(pending.body, 'content_language') : portableLanguage
        if (sendsLanguage) {
          const support = await bgRequest({ ...requestScopeOptions, headers: ownerHeader, path: NOTES_LANGUAGE_CAPABILITIES_PATH, method: 'GET' })
          if (authorityChanged() || !decodeNotesLanguageCapability(support).available) return { status: 'error', key: draft.key, message: 'Portable language is unavailable; draft kept locally.' }
        }
        if (!pending) {
          let expectedVersion: number | null = null
          let previousTitle: string | null = null
          if (draft.noteId) {
            const remote = await bgRequest<NotesWriteResponse>({ ...requestScopeOptions, headers: ownerHeader, path: noteResourcePath(draft.noteId), method: 'GET' })
            if (authorityChanged() || controller.signal.aborted) return cancelledResult
            previousTitle = toNoteTitle(remote)
            const remoteVersion = toNoteVersion(remote)
            if (draft.baseVersion != null && remoteVersion != null && remoteVersion > draft.baseVersion)
              return { status: 'conflict', key: draft.key, message: 'This note changed on the server. Your queued draft is retained.' }
            expectedVersion = draft.baseVersion ?? remoteVersion
            if (expectedVersion == null) return { status: 'error', key: draft.key, message: 'Missing expected version for queued sync.' }
            // Only backfill against the exact owned parent and independent head just read.
            delete payload.knowledge_provenance
            delete payload.expected_provenance_version
            Object.assign(payload, knowledgeNoteWriteFields(draft.content, { ...remote, content_language: draft.content_language }))
            payload.content = (draft.content_language == null || draft.content_language === "markdown" ? retainKnowledgeNoteProvenance(draft.content, remote) : draft.content)
          }
          pending = { key: crypto.randomUUID(), expectedVersion, previousTitle, body: JSON.parse(JSON.stringify(payload)) }
          const queue = { ...offlineDraftQueueRef.current, [draft.key]: { ...draft, pendingWrite: pending } }
          if (!offlineDraftStorageKey) return cancelledResult
          writeNotesEditorOfflineDraftQueue(offlineDraftStorageKey, queue)
          setOfflineDraftQueue(queue)
        }
        const saved = await bgRequest<NotesWriteResponse>({
          ...requestScopeOptions,
          path: pending.operation === 'restore' && draft.noteId ? `${noteResourcePath(draft.noteId)}/provenance/restore` : draft.noteId ? noteResourcePath(draft.noteId) : '/api/v1/notes/',
          method: pending.operation === 'restore' ? 'POST' : draft.noteId ? 'PUT' : 'POST',
          headers: { ...ownerHeader, 'Content-Type': 'application/json', 'Idempotency-Key': pending.key,
            ...(pending.expectedVersion != null ? { 'expected-version': String(pending.expectedVersion) } : {}),
          },
          body: pending.body,
        })
        // Restore carries only provenance preconditions. Its response is the
        // canonical parent, which may differ from newer local text.
        const incompleteAck = pending.operation === 'restore'
          ? !isCompleteRestoreAcknowledgement(saved, draft.noteId, pending.expectedVersion, pending.body.expected_provenance_version)
          : !isCompleteNoteSourceAcknowledgement(saved, String(pending.body.content), draft.noteId) ||
            (Object.hasOwn(pending.body, 'content_language') && saved.content_language !== pending.body.content_language)
        if (incompleteAck) throw new Error('Incomplete source acknowledgement; draft kept locally.')
        // Acknowledged queued renames belong to their captured owner, even after navigation.
        if (draft.noteId && pending.operation !== 'restore') announceSavedTitle(
          draft.noteId, pending.previousTitle ?? null,
          toNoteTitle(saved) ?? (String(pending.body.title || '').trim() || pending.previousTitle || null),
          requestScope
        )
        if (authorityChanged() || controller.signal.aborted) return cancelledResult
        const onlinePending = pendingWriteRef.current
        if (onlinePending?.authority === requestEpoch && onlinePending.request.headers?.['Idempotency-Key'] === pending.key) pendingWriteRef.current = null
        const savedId = String(saved?.id || draft.noteId || '').trim()
        if (!savedId) throw new Error('Queued save did not return its note identity.')
        return { status: 'synced', key: draft.key, noteId: savedId, version: toNoteVersion(saved), contentLanguage: saved.content_language, savedTitle: toNoteTitle(saved),
          lastSavedAt: toNoteLastModified(saved), head: knowledgeNoteHead(saved), submittedBody: pending.operation === 'restore'
            ? { title: toNoteTitle(saved) || '', content: saved.content || '', keywords: extractKeywords(saved) } : pending.body,
        }
      } catch (error: any) {
        if (authorityChanged() || controller.signal.aborted) return cancelledResult
        if (isVersionConflictError(error)) {
          return {
            status: 'conflict',
            key: draft.key,
            message: String(error?.message || 'Server version conflict while syncing queued draft.')
          }
        }
        return {
          status: 'error',
          key: draft.key,
          discardPendingWrite: isDefinitiveWriteRejection(error),
          message: isNotesProvenancePolicyUnavailable(error) ? NOTES_PROVENANCE_UNAVAILABLE_MESSAGE : String(error?.message || 'Queued sync failed.')
        }
      } finally {
        authorityRequestsRef.current.delete(controller)
      }
    },
    [announceSavedTitle, authorityScope, connectionConfig, isVersionConflictError, offlineDraftStorageKey, setOfflineDraftQueue]
  )

  const syncOfflineDraftQueue = React.useCallback(async (onlyKey?: string) => {
    if (!isOnline || browserReportsOffline()) return
    if (!authorityScope || !offlineDraftQueueHydrated) return
    const requestScope = authorityScope
    const requestEpoch = authorityEpochRef.current
    if (offlineSyncInFlightRef.current === requestEpoch) return
    // The editor's own save in flight already carries the open note's draft.
    const editorDraftKey = savingInFlightRef.current ? offlineDraftKeyFor(selectedIdRef.current, newDraftKeyRef.current) : null
    const queuedEntries = Object.values(offlineDraftQueueRef.current)
      .filter((entry) => entry.syncState !== 'conflict' &&
        (entry.syncState !== 'error' || entry.pendingWrite) &&
        (entry.content.length > 0 || entry.pendingWrite) &&
        entry.key !== editorDraftKey && (onlyKey == null || entry.key === onlyKey))
      .sort((a, b) => new Date(a.updatedAt).getTime() - new Date(b.updatedAt).getTime())
    if (queuedEntries.length === 0) return

    offlineSyncInFlightRef.current = requestEpoch
    let successfulSyncs = 0
    let acknowledgedSelectionEpoch: number | null = null
    try {
      for (const queuedEntry of queuedEntries) {
        if (authorityEpochRef.current !== requestEpoch || authorityScopeRef.current !== requestScope) return
        setOfflineDraftQueue((current) => {
          const existing = current[queuedEntry.key]
          if (!existing) return current
          return {
            ...current,
            [queuedEntry.key]: {
              ...existing,
              syncState: 'syncing',
              lastError: null
            }
          }
        })

        const latestEntry = offlineDraftQueueRef.current[queuedEntry.key] || queuedEntry
        const editorSelectionEpoch = noteSelectionEpochRef.current
        const editorNoteId = selectedIdRef.current
        const selectedDraftKey = offlineDraftKeyFor(editorNoteId, newDraftKeyRef.current)
        const editorEditRevision = editRevisionRef.current.revision
        const editorStillSelected = () => noteSelectionEpochRef.current === editorSelectionEpoch && selectedIdRef.current === editorNoteId
        const syncResult = await syncOfflineDraftEntry(latestEntry)
        if (authorityEpochRef.current !== requestEpoch || authorityScopeRef.current !== requestScope) return
        if (syncResult.status === 'synced' && syncResult.noteId) {
          const submitted = syncResult.submittedBody
          const ownsEditor = editorStillSelected() && syncResult.key === selectedDraftKey
          const latest = editRevisionRef.current
          const createdWithImplicitMode = latestEntry.noteId == null && latestEntry.implicitDefaultLanguage
          const adoptCreatedMode = ownsEditor && editorNoteId == null && createdWithImplicitMode &&
            latest.implicitDefaultLanguage && latest.contentLanguage === null
          const acknowledgedLanguage = adoptCreatedMode ? syncResult.contentLanguage : latest.contentLanguage
          const differs = (value: { title: string; content: string; keywords: string[]; content_language?: string | null }) => submitted && (
            value.title !== (submitted.title || '') ||
            (value.content_language == null || value.content_language === 'markdown'
              ? stripKnowledgeNoteProvenance(value.content) !== stripKnowledgeNoteProvenance(String(submitted.content || ''))
              : value.content !== submitted.content) ||
            value.content_language !== (Object.hasOwn(submitted, 'content_language') ? submitted.content_language : syncResult.contentLanguage) ||
            JSON.stringify(value.keywords) !== JSON.stringify(submitted.keywords || []))
          const current = offlineDraftQueueRef.current
          const queued = current[syncResult.key]
          const queuedWithAcknowledgedMode = queued && createdWithImplicitMode &&
            queued.implicitDefaultLanguage && queued.content_language === null
            ? { ...queued, content_language: syncResult.contentLanguage }
            : queued
          const newest = ownsEditor && latest.revision !== editorEditRevision
            ? { ...buildCurrentOfflineDraft(), content_language: acknowledgedLanguage }
            : queuedWithAcknowledgedMode
          const next = { ...current }
          delete next[syncResult.key]
          if (newest && differs(newest)) {
            const key = `note:${syncResult.noteId}`
            next[key] = { ...newest, key, noteId: syncResult.noteId, baseVersion: syncResult.version, implicitDefaultLanguage: false,
              metadata: { ...newest.metadata, ...syncResult.head }, pendingWrite: undefined, syncState: 'queued' }
          }
          try {
            if (!offlineDraftStorageKey) throw new Error('Local draft storage unavailable')
            writeNotesEditorOfflineDraftQueue(offlineDraftStorageKey, next)
          } catch {
            setSaveRecoveryNotice({kind: 'error', message: 'Local draft storage failed. Stay here and retry Save.'})
            continue
          }
          setOfflineDraftQueue(next)
          successfulSyncs += 1
          if (ownsEditor) {
            if (adoptCreatedMode) { setContentLanguageState(syncResult.contentLanguage); setImplicitDefaultLanguage(false) }
            const dirty = Boolean(next[`note:${syncResult.noteId}`]) || Boolean(differs({ title: latest.title, content: latest.content, keywords: latest.editorKeywords, content_language: acknowledgedLanguage }))
            savedTitleRef.current = { noteId: syncResult.noteId, title: syncResult.savedTitle ?? String(submitted?.title || '') }
            selectedIdRef.current = syncResult.noteId
            setSelectedId(syncResult.noteId)
            if (syncResult.version != null) assignSelectedVersion(Math.max(selectedVersionRef.current || 0, syncResult.version))
            setOriginalMetadata(current => ({ ...current, ...syncResult.head }))
            setSelectedLastSavedAt(syncResult.lastSavedAt || new Date().toISOString())
            setDirtyFlag(dirty)
            dispatchSave({ type: 'save-succeeded', hasNewerEdits: dirty })
            let loaded = false
            let readbackSelectionEpoch = editorSelectionEpoch
            if (editorNoteId == null && !dirty && editRevisionRef.current.revision === editorEditRevision) {
              dropOfflineDraftNow(syncResult.key)
              readbackSelectionEpoch = noteSelectionEpochRef.current + 1
              loaded = await loadDetail(syncResult.noteId, undefined, editorEditRevision)
            }
            if (authorityEpochRef.current === requestEpoch && authorityScopeRef.current === requestScope &&
                noteSelectionEpochRef.current === readbackSelectionEpoch && selectedIdRef.current === syncResult.noteId) {
              // Report the queue-owned readback transition, never a user navigation.
              acknowledgedSelectionEpoch = readbackSelectionEpoch
              if (!loaded) {
                rememberRecentNote(syncResult.noteId, savedTitleRef.current?.title || latest.title)
                void refreshTaskStateForNote(syncResult.noteId)
              }
            }
          }
          continue
        }

        if (syncResult.status === 'conflict') {
          setOfflineDraftQueue((current) => {
            const existing = current[syncResult.key]
            if (!existing) return current
            return {
              ...current,
              [syncResult.key]: {
                ...existing,
                syncState: 'conflict',
                pendingWrite: undefined,
                lastError: syncResult.message
              }
            }
          })
          if (editorStillSelected() && syncResult.key === selectedDraftKey) {
            dispatchSave({
              type: 'save-failed',
              failure: { kind: 'conflict', status: 409, message: syncResult.message },
              queuedOffline: true,
              hasNewerEdits: false
            })
          }
          continue
        }

        if (syncResult.status === 'error') {
          setOfflineDraftQueue((current) => {
            const existing = current[syncResult.key]
            if (!existing) return current
            return {
              ...current,
              [syncResult.key]: {
                ...existing,
                syncState: 'error',
                ...(syncResult.discardPendingWrite ? { pendingWrite: undefined } : {}),
                lastError: syncResult.message
              }
            }
          })
        }
      }
    } finally {
      if (offlineSyncInFlightRef.current === requestEpoch) offlineSyncInFlightRef.current = null
    }

    if (successfulSyncs > 0) {
      void refetch()
      message.success(
        t('option:notesSearch.offlineSyncCompleteToast', {
          defaultValue: 'Synced {{count}} queued offline draft(s).',
          count: successfulSyncs
        })
      )
    }
    return { synced: successfulSyncs > 0, selectionEpoch: acknowledgedSelectionEpoch }
  }, [isOnline, authorityScope, offlineDraftQueueHydrated, setOfflineDraftQueue, syncOfflineDraftEntry, buildCurrentOfflineDraft, offlineDraftStorageKey, setSaveRecoveryNotice, assignSelectedVersion, setOriginalMetadata, setDirtyFlag, dispatchSave, setContentLanguageState, dropOfflineDraftNow, loadDetail, rememberRecentNote, refreshTaskStateForNote, refetch, message, t])
  const syncOfflineDraftQueueRef = React.useRef(syncOfflineDraftQueue)
  syncOfflineDraftQueueRef.current = syncOfflineDraftQueue

  // ---- title suggestion ----
  const { data: scopedNotesTitleSettings } = useQuery({
    queryKey: ['notes-title-settings', authorityScope],
    enabled: isOnline && authorityScope !== null,
    staleTime: 5 * 60 * 1000,
    queryFn: async () => {
      const requestAuthorityScope = authorityScope
      try {
        // This policy endpoint is administrator-only; ordinary note editing and
        // heuristic title suggestions work without reading server admin settings.
        // The role is only a hint (the server enforces it), so it may come from
        // the principal the authority check verified moments earlier for the
        // same token (XP-16; extends decision 25).
        const user = await tldwAuth.getCurrentUser({ reuseRecentVerification: true })
        if (
          authorityScopeRef.current !== requestAuthorityScope ||
          !user?.is_active || user.role?.trim().toLowerCase() !== 'admin'
        ) {
          return null
        }
        const settings = await bgRequest<NotesTitleSettingsResponse>({
          path: '/api/v1/admin/notes/title-settings' as any,
          method: 'GET' as any
        })
        return authorityScopeRef.current === requestAuthorityScope ? settings : null
      } catch {
        return null
      }
    }
  })
  const notesTitleSettings = authorityScope === null ? null : scopedNotesTitleSettings

  const allowedTitleStrategies = React.useMemo(
    () => deriveAllowedTitleStrategies(notesTitleSettings),
    [notesTitleSettings]
  )

  const canSwitchTitleStrategy = allowedTitleStrategies.length > 1

  const effectiveTitleSuggestStrategy = React.useMemo<NotesTitleSuggestStrategy>(() => {
    const preferred = normalizeNotesTitleStrategy(titleSuggestStrategy)
    if (preferred && allowedTitleStrategies.includes(preferred)) {
      return preferred
    }
    const fromServer = normalizeNotesTitleStrategy(
      notesTitleSettings?.effective_strategy ?? notesTitleSettings?.default_strategy
    )
    if (fromServer && allowedTitleStrategies.includes(fromServer)) {
      return fromServer
    }
    return allowedTitleStrategies[0] ?? 'heuristic'
  }, [allowedTitleStrategies, notesTitleSettings, titleSuggestStrategy])

  const titleStrategyOptions = React.useMemo(() => {
    return allowedTitleStrategies.map((strategy) => {
      if (strategy === 'llm') {
        return {
          value: strategy,
          label: t('option:notesSearch.titleStrategyLlm', {
            defaultValue: 'AI-powered'
          })
        }
      }
      if (strategy === 'llm_fallback') {
        return {
          value: strategy,
          label: t('option:notesSearch.titleStrategyLlmFallback', {
            defaultValue: 'AI-powered with fallback'
          })
        }
      }
      return {
        value: strategy,
        label: t('option:notesSearch.titleStrategyHeuristic', {
          defaultValue: 'Quick (from content)'
        })
      }
    })
  }, [allowedTitleStrategies, t])

  const suggestTitle = React.useCallback(async () => {
    if (editorDisabled || titleSuggestionLoading) return
    const sourceContent = content.trim()
    if (!sourceContent) {
      message.warning(
        t('option:notesSearch.titleSuggestEmptyContent', {
          defaultValue: 'Write some note content before generating a title.'
        })
      )
      return
    }

    setTitleSuggestionLoading(true)
    try {
      const response = await bgRequest<any>({
        path: '/api/v1/notes/title/suggest' as any,
        method: 'POST' as any,
        headers: { 'Content-Type': 'application/json' },
        body: {
          content: sourceContent,
          title_strategy: effectiveTitleSuggestStrategy
        }
      })
      const suggested = String(response?.title || '').trim()
      if (!suggested) {
        message.warning(
          t('option:notesSearch.titleSuggestNoResult', {
            defaultValue: 'No title suggestion was returned.'
          })
        )
        return
      }
      const apply = await confirmDanger({
        title: t('option:notesSearch.titleSuggestApplyTitle', {
          defaultValue: 'Apply suggested title?'
        }),
        content: suggested,
        okText: t('option:notesSearch.titleSuggestApplyAction', {
          defaultValue: 'Apply'
        }),
        cancelText: t('option:notesSearch.titleSuggestKeepCurrentAction', {
          defaultValue: 'Keep current'
        })
      })
      if (!apply) return
      setTitle(suggested)
      setIsDirty(true)
      setMonitoringNotice(null)
    } catch (error: any) {
      message.error(String(error?.message || 'Could not generate title'))
    } finally {
      setTitleSuggestionLoading(false)
    }
  }, [confirmDanger, content, editorDisabled, effectiveTitleSuggestStrategy, setIsDirty, setMonitoringNotice, message, t, titleSuggestionLoading]);

  // ---- assist actions ----
  const runAssistAction = React.useCallback(
    async (action: NotesAssistAction) => {
      if (editorDisabled || assistLoadingAction) return
      const sourceContent = content.trim()
      if (!sourceContent) {
        message.warning(
          t('option:notesSearch.assistEmptyContentWarning', {
            defaultValue: 'Write some content before using assist actions.'
          })
        )
        return
      }

      setAssistLoadingAction(action)
      try {
        if (action === 'suggest_keywords') {
          const { suggestions: suggestedKeywords, preselected } = suggestNoteKeywords(sourceContent, editorKeywords, deps.knownKeywords)
          if (suggestedKeywords.length === 0) {
            message.warning(
              t('option:notesSearch.assistKeywordsNoResult', {
                defaultValue: 'No additional tag suggestions were found.'
              })
            )
            return
          }
          keywordSuggestionReturnFocusRef.current =
            document.activeElement instanceof HTMLElement ? document.activeElement : null
          setKeywordSuggestionOptions(suggestedKeywords)
          setKeywordSuggestionSelection(preselected)
          return
        }

        const generatedContent =
          action === 'summarize'
            ? buildSummaryDraft(sourceContent)
            : buildOutlineDraft(sourceContent)
        if (!generatedContent.trim()) {
          message.warning(
            t('option:notesSearch.assistNoResult', {
              defaultValue: 'No assist output was generated.'
            })
          )
          return
        }

        const apply = await confirmDanger({
          title:
            action === 'summarize'
              ? t('option:notesSearch.assistSummaryApplyTitle', {
                  defaultValue: 'Apply generated summary?'
                })
              : t('option:notesSearch.assistOutlineApplyTitle', {
                  defaultValue: 'Apply expanded outline?'
                }),
          content: generatedContent,
          okText: t('option:notesSearch.assistApplyAction', {
            defaultValue: 'Apply'
          }),
          cancelText: t('option:notesSearch.assistKeepCurrentAction', {
            defaultValue: 'Keep current'
          })
        })
        if (!apply) return
        // Store content before replacement so the user can undo the AI change
        contentBeforeAssistRef.current = sourceContent
        setCanUndoAssist(true)
        if (assistUndoTimerRef.current != null) window.clearTimeout(assistUndoTimerRef.current)
        assistUndoTimerRef.current = window.setTimeout(() => {
          contentBeforeAssistRef.current = null
          setCanUndoAssist(false)
          assistUndoTimerRef.current = null
        }, 30_000)
        setContentDirty(generatedContent, { provenance: action })
        message.success(
          action === 'summarize'
            ? t('option:notesSearch.assistSummaryApplied', {
                defaultValue: 'Applied generated summary.'
              })
            : t('option:notesSearch.assistOutlineApplied', {
                defaultValue: 'Applied expanded outline.'
              })
        )
      } catch (error: any) {
        message.error(String(error?.message || 'Assist action failed'))
      } finally {
        setAssistLoadingAction(null)
      }
    },
    [
      assistLoadingAction,
      confirmDanger,
      content,
      editorDisabled,
      editorKeywords,
      deps.knownKeywords,
      keywordSuggestionReturnFocusRef,
      message,
      setContentDirty,
      setKeywordSuggestionOptions,
      setKeywordSuggestionSelection,
      t
    ]
  )

  const undoAssist = React.useCallback(() => {
    if (contentBeforeAssistRef.current == null) return
    setContentDirty(contentBeforeAssistRef.current, { provenance: 'manual' })
    contentBeforeAssistRef.current = null
    setCanUndoAssist(false)
    if (assistUndoTimerRef.current != null) {
      window.clearTimeout(assistUndoTimerRef.current)
      assistUndoTimerRef.current = null
    }
    message.info(
      t('option:notesSearch.undoAssistApplied', {
        defaultValue: 'Reverted AI change.'
      })
    )
  }, [setContentDirty, message, t])

  // Clean up assist undo timer on unmount
  React.useEffect(() => {
    return () => {
      if (assistUndoTimerRef.current != null) window.clearTimeout(assistUndoTimerRef.current)
    }
  }, [])

  // ---- pinned notes ----
  const selectedNotePinned =
    selectedId != null && pinnedNoteIdSet.has(String(selectedId))

  const toggleNotePinned = React.useCallback(
    async (id: string | number) => {
      if (!pinnedNotesSetting) return
      const targetId = String(id || '').trim()
      if (!targetId) return
      const currentlyPinned = pinnedNoteIdSet.has(targetId)
      const nextPinnedIds = currentlyPinned
        ? pinnedNoteIds.filter((entry) => entry !== targetId)
        : [targetId, ...pinnedNoteIds.filter((entry) => entry !== targetId)].slice(0, 500)
      setPinnedNoteIds(nextPinnedIds)
      try {
        await setSetting(pinnedNotesSetting, nextPinnedIds)
      } catch {
        // Keep UI state even if persistence fails.
      }
      if (currentlyPinned) {
        message.info('Note unpinned')
      } else {
        message.success('Note pinned to top')
      }
    },
    [message, pinnedNoteIdSet, pinnedNoteIds, pinnedNotesSetting, setPinnedNoteIds]
  )

  // ---- effects ----

  // Ctrl+S save shortcut
  React.useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      const lowered = event.key.toLowerCase()
      const hasModifier = event.ctrlKey || event.metaKey
      if (!hasModifier || lowered !== 's' || event.altKey || event.shiftKey) return
      if (!isEditorSaveShortcutContext(event.target)) return
      event.preventDefault()
      if (editorDisabled) return
      void saveNote()
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [editorDisabled, saveNote])

  // Autosave: debounce (with a max wait) while dirty, back off after transient
  // failures, and never run during a conflict, a fatal error or while the
  // offline queue owns the draft (NS-N2). The machine decides; this only times.
  const offlineSyncStateForEditor = currentOfflineDraft?.syncState
  React.useEffect(() => {
    clearAutosaveTimeout()
    if (editorDisabled || saving) return
    if (!content.trim() && !title.trim()) return
    const delay = nextAutosaveDelayMs(saveState, {
      now: Date.now(),
      lastEditAt: lastEditAtRef.current,
      dirtySince: dirtySinceRef.current,
      lastFailureAt: lastFailureAtRef.current
    })
    if (delay == null) return
    autosaveTimeoutRef.current = window.setTimeout(() => {
      autosaveTimeoutRef.current = null
      void saveNoteRef.current?.({ showSuccessMessage: false, trigger: 'auto' })
    }, delay)
    return clearAutosaveTimeout
  }, [clearAutosaveTimeout, content, editorDisabled, isDirty, offlineSyncStateForEditor, saveState, saving, title])

  // A newer server version while local edits are pending is a conflict now,
  // not a modal at the next autosave (NS-N2, NS-03).
  React.useEffect(() => {
    if (!isDirty || remoteVersionInfo == null || selectedVersion == null) return
    if (saveState.status === 'saving' || saveState.status === 'conflict') return
    if (remoteVersionInfo.version <= selectedVersion) return
    dispatchSave({ type: 'remote-changed' })
  }, [dispatchSave, isDirty, remoteVersionInfo, saveState.status, selectedVersion])

  // beforeunload: a full reload or tab close while edits are unsaved or saving.
  React.useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => {
      if (!isDirtyRef.current && !savingInFlightRef.current) return
      e.preventDefault()
      e.returnValue = ''
    }
    window.addEventListener('beforeunload', handler)
    return () => window.removeEventListener('beforeunload', handler)
  }, [isDirty, saving])

  // Backstop for anything the leave guard did not hold (an account switch,
  // a layout teardown, the tab being closed after the beforeunload prompt):
  // keep unsaved edits in the offline queue so they come back (NS-01).
  const persistLeftoverDraftRef = React.useRef<() => void>(() => {})
  persistLeftoverDraftRef.current = () => {
    if (!isDirtyRef.current && !savingInFlightRef.current && !interruptedSaveRef.current) return
    if (discardedRevisionRef.current === editRevisionRef.current.revision) return
    const snapshot = editRevisionRef.current
    if (!snapshot.title.trim() && !snapshot.content.trim() && snapshot.contentLanguage == null) return
    persistOfflineDraft({
      syncState: saveStateRef.current.status === 'conflict' ? 'conflict' : 'queued',
      lastError: null
    })
  }
  React.useEffect(() => {
    const onPageHide = () => persistLeftoverDraftRef.current()
    window.addEventListener('pagehide', onPageHide)
    return () => {
      window.removeEventListener('pagehide', onPageHide)
      persistLeftoverDraftRef.current()
    }
  }, [])

  // Reset editor mode on note change. The WYSIWYG session flag is reset by the
  // paths that load a document (loadDetail, resetEditor, offline drafts), not
  // here: a new note's first save also changes selectedId, and clearing the
  // flag then would let exitWysiwygMode discard text typed during that save.
  React.useEffect(() => {
    setEditorMode('edit')
    setManualLinkTargetId(null)
    setRemoteVersionInfo(null)
    setEditorCursorIndex(null)
  }, [selectedId])

  // Wysiwyg sync
  React.useEffect(() => {
    if (!markdownAllowed || editorInputMode !== 'wysiwyg') return
    if (wysiwygSessionDirty) return
    replaceWysiwygHtml(markdownToWysiwygHtml(content))
  }, [content, markdownAllowed, editorInputMode, replaceWysiwygHtml, wysiwygSessionDirty])

  // Resize textarea
  React.useEffect(() => {
    resizeEditorTextarea()
  }, [content, editorInputMode, editorMode, resizeEditorTextarea])

  React.useEffect(() => {
    if (typeof window === 'undefined') return
    const onResize = () => resizeEditorTextarea()
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [resizeEditorTextarea])

  // Freshness check
  const checkSelectedNoteFreshness = React.useCallback(async () => {
    if (!isOnline || listMode !== 'active') return
    if (selectedId == null || selectedVersion == null) return
    if (saving) return
    const operation = captureNoteMutation()
    const controller = new AbortController()
    const unregister = operation.register(controller)
    const isCurrent = () => !controller.signal.aborted && operation.isEditorCurrent()
    try {
      if (!operation.scope || !operation.config || !isCurrent()) return
      const user = await tldwAuth.getCurrentUser()
      if (!isCurrent()) return
      if (!user?.is_active || user.id == null ||
          createNotesGraphAuthorityScope(operation.config.serverUrl, user.id) !== operation.scope) return
      const detail = await bgRequest<any>({
        path: noteResourcePath(selectedId) as any,
        method: 'GET' as any,
        servicePromptConfig: {
          serverUrl: operation.config.serverUrl, authMode: operation.config.authMode,
          authSource: operation.config.authSource, orgId: operation.config.orgId,
          expectedUserId: user.id,
          expectedSingleUserApiKeyScope: operation.config.authMode === 'single-user'
            ? deriveSingleUserApiKeyCredentialScope('single-user', operation.config.apiKey) : undefined
        },
        abortSignal: controller.signal,
        headers: { 'X-TLDW-Expected-User-ID': String(user.id) }
      })
      if (!isCurrent()) return
      const remoteVersion = toNoteVersion(detail)
      if (remoteVersion != null && remoteVersion > selectedVersion) {
        setRemoteVersionInfo({
          version: remoteVersion,
          lastModified: toNoteLastModified(detail)
        })
      } else {
        setRemoteVersionInfo(null)
      }
    } catch {
      // Ignore transient freshness-check failures.
    } finally {
      controller.abort()
      unregister()
    }
  }, [captureNoteMutation, isOnline, listMode, saving, selectedId, selectedVersion])

  React.useEffect(() => {
    if (listMode !== 'active') {
      setRemoteVersionInfo(null)
      return
    }
    if (selectedId == null || selectedVersion == null) return
    let cancelled = false
    const runCheck = async () => {
      if (cancelled) return
      await checkSelectedNoteFreshness()
    }
    const intervalId = window.setInterval(() => {
      void runCheck()
    }, 30_000)
    return () => {
      cancelled = true
      window.clearInterval(intervalId)
    }
  }, [checkSelectedNoteFreshness, listMode, selectedId, selectedVersion])

  // Offline draft persistence
  React.useEffect(() => {
    restoredInitialOfflineDraftRef.current = false
    newDraftKeyRef.current = newOfflineDraftKey()
    if (!offlineDraftStorageKey) return
    if (typeof window === 'undefined') {
      setOfflineDraftQueueHydrated(true)
      return
    }
    try {
      const raw = window.localStorage.getItem(offlineDraftStorageKey)
      if (!raw) {
        setOfflineDraftQueue({})
        return
      }
      const parsed = JSON.parse(raw)
      setOfflineDraftQueue(Object.fromEntries(Object.entries(normalizeOfflineDraftQueue(parsed)).filter(([key]) => !isSurfaceOfflineDraft(key))))
    } catch {
      setOfflineDraftQueue({})
    } finally {
      setOfflineDraftQueueHydrated(true)
    }
  }, [offlineDraftStorageKey, setOfflineDraftQueue, setOfflineDraftQueueHydrated])

  React.useEffect(() => {
    if (!offlineDraftQueueHydrated) return
    if (!offlineDraftStorageKey) return
    if (typeof window === 'undefined') return
    try {
      writeNotesEditorOfflineDraftQueue(offlineDraftStorageKey, offlineDraftQueue)
    } catch {
      // Ignore localStorage quota/transient persistence failures.
    }
  }, [offlineDraftQueue, offlineDraftQueueHydrated, offlineDraftStorageKey])

  React.useEffect(() => {
    if (!offlineDraftQueueHydrated) return
    if (restoredInitialOfflineDraftRef.current) return
    restoredInitialOfflineDraftRef.current = true
    if (selectedId != null) return
    if (title.trim().length > 0 || content.trim().length > 0 || editorKeywords.length > 0) return
    const draft = Object.values(offlineDraftQueue)
      .filter(entry => entry.noteId == null && !entry.editorClosed &&
        isNotesNewDraftKey(entry.key))
      .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))[0]
    if (draft) applyOfflineDraftToEditor(draft)
  }, [
    applyOfflineDraftToEditor,
    content,
    editorKeywords,
    offlineDraftQueue,
    offlineDraftQueueHydrated,
    selectedId,
    title
  ])

  // While offline, or while saves keep failing to reach the server, keep the
  // newest edits on this device instead of only in memory (NS-05).
  const serverUnreachable = !isOnline || saveState.retryAttempt > 0
  React.useEffect(() => {
    if (!offlineDraftQueueHydrated) return
    if (editorDisabled) return
    if (!isDirty) return
    if (selectedId == null && !content.trim() && !title.trim() && editorKeywords.length === 0) return
    const timeoutId = window.setTimeout(() => {
      const existing = offlineDraftQueueRef.current[currentOfflineDraftKey];
      const keepError =
        existing?.syncState === 'error' && existing.revision === editRevisionRef.current.revision;
      const persisted = persistOfflineDraft({
        syncState: existing?.syncState === 'conflict' ? 'conflict' : keepError ? 'error' : 'queued',
        lastError: existing?.lastError ?? null,
      });
      // An unresolved write belongs to the normal save handoff or a queue
      // wakeup. Starting a second retry here races the editor's autosave timer.
      if (persisted && existing?.syncState === 'error' && !keepError && !existing.pendingWrite)
        void syncOfflineDraftQueueRef.current()
    }, 250)
    return () => {
      window.clearTimeout(timeoutId)
    }
  }, [
    content,
    editorDisabled,
    editorKeywords,
    isDirty,
    offlineDraftQueueHydrated,
    serverUnreachable,
    title,
    persistOfflineDraft,
    currentOfflineDraftKey,
    selectedId
  ])

  // Sync once the queue is loaded and whenever the server comes back online.
  // Never re-run on callback identity: a draft that keeps failing would
  // otherwise resync on every render.
  React.useEffect(() => {
    if (!offlineDraftQueueHydrated) return
    if (!isOnline) return
    void syncOfflineDraftQueueRef.current()
  }, [authorityScope, isOnline, offlineDraftQueueHydrated])

  // Once the queue owns drafts, keep trying: when the browser reports it is
  // back online and on a slow timer (the 30 s health poll may never flip).
  const hasQueuedDrafts = queuedOfflineDraftCount > 0
  React.useEffect(() => {
    if (!offlineDraftQueueHydrated || !hasQueuedDrafts) return
    const retry = () => {
      void syncOfflineDraftQueueRef.current()
    }
    const intervalId = window.setInterval(retry, NOTES_OFFLINE_QUEUE_RETRY_MS)
    window.addEventListener('online', retry)
    return () => {
      window.clearInterval(intervalId)
      window.removeEventListener('online', retry)
    }
  }, [hasQueuedDrafts, offlineDraftQueueHydrated])

  // Persist title strategy and recent/pinned
  React.useEffect(() => {
    let cancelled = false
    void (async () => {
      const savedStrategy = await getSetting(NOTES_TITLE_SUGGEST_STRATEGY_SETTING)
      if (cancelled) return
      const normalized = normalizeNotesTitleStrategy(savedStrategy)
      if (!normalized) return
      setTitleSuggestStrategy(normalized)
    })()
    return () => {
      cancelled = true
    }
  }, [])

  React.useEffect(() => {
    let cancelled = false
    if (!recentNotesSetting) return
    const revision = recentRevisionRef.current
    void (async () => {
      const savedRecent = await getSetting(recentNotesSetting)
      if (cancelled || recentRevisionRef.current !== revision) return
      if (!Array.isArray(savedRecent)) return
      recentNotesRef.current = savedRecent
      setRecentNotes(savedRecent)
    })()
    return () => {
      cancelled = true
    }
  }, [recentNotesSetting, setRecentNotes])

  React.useEffect(() => {
    let cancelled = false
    if (!pinnedNotesSetting) return
    void (async () => {
      const savedPinned = await getSetting(pinnedNotesSetting)
      if (cancelled) return
      if (!Array.isArray(savedPinned)) return
      const normalized = savedPinned
        .map((entry) => String(entry || '').trim())
        .filter((entry) => entry.length > 0)
        .filter((entry, index, arr) => arr.indexOf(entry) === index)
        .slice(0, 500)
      setPinnedNoteIds(normalized)
    })()
    return () => {
      cancelled = true
    }
  }, [pinnedNotesSetting, setPinnedNoteIds])

  // Cleanup
  React.useEffect(() => {
    return () => {
      clearAutosaveTimeout()
    }
  }, [clearAutosaveTimeout])

  // ---- computed values ----
  const offlineStatusText = React.useMemo(() => {
    if (!offlineDraftQueueHydrated) return null
    if (!isOnline) {
      if (currentOfflineDraft) {
        return t('option:notesSearch.offlineDraftQueuedStatus', {
          defaultValue: 'Offline: changes stored locally and queued for sync.'
        })
      }
      return t('option:notesSearch.offlineEditingStatus', {
        defaultValue: 'Offline: local draft persistence is active.'
      })
    }
    if (!currentOfflineDraft && queuedOfflineDraftCount <= 0) return null
    if (currentOfflineDraft?.syncState === 'syncing') {
      return t('option:notesSearch.offlineSyncingStatus', {
        defaultValue: 'Syncing queued offline draft...'
      })
    }
    if (currentOfflineDraft?.syncState === 'conflict') {
      return t('option:notesSearch.offlineConflictStatus', {
        defaultValue:
          'Offline sync conflict: server has a newer version. Your local draft is still saved; copy it before reloading.'
      })
    }
    if (currentOfflineDraft?.syncState === 'error') {
      return t('option:notesSearch.offlineSyncErrorStatus', {
        defaultValue: 'Queued sync failed. Will retry automatically on reconnect.'
      })
    }
    if (currentOfflineDraft?.syncState === 'queued' && saveState.status === 'offline-queued') {
      return t('option:notesSearch.offlineSavedOnDeviceStatus', {
        defaultValue: 'Saved on this device. It will sync when the server is reachable.'
      })
    }
    if (queuedOfflineDraftCount > 0) {
      return t('option:notesSearch.offlineQueuedCountStatus', {
        defaultValue: '{{count}} offline draft(s) pending sync.',
        count: queuedOfflineDraftCount
      })
    }
    return null
  }, [currentOfflineDraft, isOnline, offlineDraftQueueHydrated, queuedOfflineDraftCount, saveState.status, t])

  // The one save-problem surface (NS-03): conflict, error, retrying, or a
  // newer server copy of a note without local edits. Offline is the pill plus
  // the offline status line.
  const remoteIsNewer =
    remoteVersionInfo != null && selectedVersion != null && remoteVersionInfo.version > selectedVersion
  const saveIssueKind = noteSaveIssueKind(saveState)
  const draftKeptOnDevice = currentOfflineDraft != null && currentOfflineDraft.syncState !== 'conflict'
  const saveIssue = React.useMemo<NotesSaveIssue | null>(() => {
    const busy = saveState.status === 'saving'
    if (saveRecoveryNotice) return { ...saveRecoveryNotice, busy }
    if (saveIssueKind === 'conflict') {
      const changedAt = remoteVersionInfo?.lastModified ? new Date(remoteVersionInfo.lastModified) : null
      const when = changedAt && !Number.isNaN(changedAt.getTime())
        ? ` ${t('option:notesSearch.saveConflictChangedAt', { defaultValue: 'Changed at' })} ${changedAt.toLocaleTimeString()}.`
        : ''
      return {
        kind: 'conflict',
        message: `${describeSaveFailure({ kind: 'conflict', status: 409, message: '' }, false)}${when}`,
        busy
      }
    }
    if (saveIssueKind === 'error') {
      return { kind: 'error', message: describeSaveFailure(saveState.failure, false), busy }
    }
    if (saveIssueKind === 'retrying') {
      return { kind: 'retrying', message: describeSaveFailure(saveState.failure, draftKeptOnDevice), busy }
    }
    if (saveIssueKind == null && remoteIsNewer && !isDirty) {
      return {
        kind: 'remote-newer',
        message: t('option:notesSearch.staleVersionWarning', {
          defaultValue: 'This note was updated elsewhere. Reload to see the latest version.'
        }),
        busy: false
      }
    }
    return null
  }, [
    describeSaveFailure,
    draftKeptOnDevice,
    isDirty,
    remoteIsNewer,
    remoteVersionInfo,
    saveIssueKind,
    saveRecoveryNotice,
    saveState.failure,
    saveState.status,
    t
  ])

  /** Pill tooltip: where the note is stored and which version (NS-06). */
  const serverHost = React.useMemo(() => {
    try {
      return connectionConfig?.serverUrl ? new URL(connectionConfig.serverUrl).host : null
    } catch {
      return null
    }
  }, [connectionConfig?.serverUrl])

  // ---- conflict choices (NS-03) ----
  const copyMyText = React.useCallback(async (): Promise<boolean> => {
    const local = editRevisionRef.current
    const copied = await writeClipboardText(
      buildSingleNoteCopyText(
        { id: selectedIdRef.current ?? 'draft', title: local.title, content: local.content, keywords: local.editorKeywords },
        'markdown'
      )
    )
    if (copied) {
      message.success(t('option:notesSearch.copiedMyText', { defaultValue: 'Copied your version to the clipboard.' }))
    } else {
      message.warning(
        t('option:notesSearch.reloadConflictCopyFailed', {
          defaultValue: 'Could not copy your unsaved edits to the clipboard.'
        })
      )
    }
    return copied
  }, [message, t])

  /** Explicit overwrite: save over the server's latest version, never a stale one. */
  const keepMyVersion = React.useCallback(async (): Promise<boolean> => {
    if (selectedIdRef.current == null || !saveNoteRef.current) return false
    clearAutosaveTimeout()
    return saveNoteRef.current({ showSuccessMessage: true, trigger: 'keep-mine' })
  }, [clearAutosaveTimeout])



  /** "Reload" for a newer server copy when there is nothing local to lose. */
  const loadLatestVersion = React.useCallback(async (): Promise<boolean> => {
    return takeTheirVersion({ copyCleanDraft: false })
  }, [takeTheirVersion])

  const retrySave = React.useCallback(
    () => saveNoteRef.current?.({ showSuccessMessage: true, trigger: 'retry' }) ?? Promise.resolve(false),
    []
  )

  // ---- leave guard (NS-01) ----
  const flushBeforeLeave = React.useCallback(
    () => confirmDiscardIfDirtyRef.current(undefined, { trigger: 'leave' }),
    []
  )
  const leaveGuard = React.useMemo<NotesLeaveGuardState>(
    () => ({ when: isDirty || saving, onLeave: flushBeforeLeave }),
    [flushBeforeLeave, isDirty, saving]
  )

  const editorMetrics = React.useMemo(() => {
    const chars = content.length
    const words = content.trim().length > 0 ? content.trim().split(/\s+/).filter(Boolean).length : 0
    const readingTimeMinutes = words === 0 ? 0 : Math.max(1, Math.ceil(words / 200))
    return { chars, words, readingTimeMinutes }
  }, [content])

  const metricSummaryText = React.useMemo(() => {
    const wordLabel = editorMetrics.words === 1 ? 'word' : 'words'
    const charLabel = editorMetrics.chars === 1 ? 'char' : 'chars'
    const readLabel = editorMetrics.readingTimeMinutes === 1 ? 'min read' : 'mins read'
    return `${editorMetrics.words} ${wordLabel} · ${editorMetrics.chars} ${charLabel} · ${editorMetrics.readingTimeMinutes} ${readLabel}`
  }, [editorMetrics])

  const revisionSummaryText = React.useMemo(() => {
    const versionText =
      selectedVersion != null
        ? `${t('option:notesSearch.versionMetadata', {
            defaultValue: 'Version'
          })} ${selectedVersion}`
        : t('option:notesSearch.versionMetadataPending', {
            defaultValue: 'Version pending'
          })

    const lastSavedText = selectedLastSavedAt
      ? `${t('option:notesSearch.lastSavedMetadata', {
          defaultValue: 'Last saved'
        })} ${new Date(selectedLastSavedAt).toLocaleString()}`
      : t('option:notesSearch.lastSavedMetadataPending', {
          defaultValue: 'Not saved yet'
        })

    return `${versionText} · ${lastSavedText}`
  }, [selectedLastSavedAt, selectedVersion, t])

  const saveStatusDetail = React.useMemo(() => {
    const where = serverHost
      ? `${t('option:notesSearch.storedOnServer', { defaultValue: 'Stored on' })} ${serverHost}`
      : null
    return [revisionSummaryText, where].filter(Boolean).join(' · ')
  }, [revisionSummaryText, serverHost, t])

  const provenanceSummaryText = React.useMemo(() => {
    const history = resolveKnowledgeNoteProvenance(originalMetadata)
    if (history.state === 'deleted') return t('option:notesSearch.sourceHistoryRemoved', { defaultValue: 'Source history was removed. Ordinary edits keep it removed.' })
    if (history.reconciliation) return t('option:notesSearch.sourceHistoryReconciled', { defaultValue: 'Retained source history differs from the portable copy. The retained history is used.' })
    if (
      history.provenance?.origin === 'knowledge_qa' ||
      history.provenance?.origin === 'reviewed_sources'
    ) {
      const originLabel =
        history.provenance.origin === 'reviewed_sources'
          ? t('option:notesSearch.provenanceReviewedSources', {
              defaultValue: 'Origin: Reviewed Sources',
            })
          : t('option:notesSearch.provenanceKnowledgeQa', {
              defaultValue: 'Origin: Knowledge QA',
            })
      return [
        originLabel,
        history.provenance.trust_state,
        history.provenance.evidence_origin,
        history.provenance.thread_id
          ? `Session: ${history.provenance.thread_id}`
          : null,
      ]
        .filter(Boolean)
        .join(' · ')
    }
    if (editProvenance.mode === 'manual') {
      if (backlinkConversationId) {
        return t('option:notesSearch.provenanceChat', { defaultValue: 'Origin: Saved from Chat' })
      }
      return t('option:notesSearch.editingManual', {
        defaultValue: 'Editing: Manual'
      })
    }
    const actionLabel =
      editProvenance.action === 'summarize'
        ? t('option:notesSearch.assistSummarizeAction', { defaultValue: 'Summarize' })
        : editProvenance.action === 'expand_outline'
          ? t('option:notesSearch.assistExpandOutlineAction', { defaultValue: 'Expand outline' })
          : t('option:notesSearch.assistSuggestKeywordsAction', { defaultValue: 'Suggest tags' })
    const generatedAt = new Date(editProvenance.at).toLocaleTimeString()
    const generatedPrefix = t('option:notesSearch.latestAssistPrefix', {
      defaultValue: 'Latest AI assist'
    })
    return `${generatedPrefix} (${actionLabel} at ${generatedAt})`
  }, [backlinkConversationId, editProvenance, originalMetadata, t])

  const monitoringNoticeClasses = React.useMemo(() => {
    if (!monitoringNotice) return ''
    if (monitoringNotice.severity === 'critical') {
      return 'border-danger/50 bg-danger/10 text-danger'
    }
    if (monitoringNotice.severity === 'warning') {
      return 'border-warn/50 bg-warn/10 text-warn'
    }
    return 'border-primary/40 bg-primary/10 text-primary'
  }, [monitoringNotice])

  return {
    // state
    selectedId, setSelectedId,
    title, setTitle: setEditorTitle,
    content, setContent: setEditorContent,
    loadingDetail,
    loadingSelection: loadingDetail && pendingSelectionEpochRef.current != null,
    saving,
    saveIndicator, setSaveIndicator,
    saveStatus: saveState.status,
    saveIssue,
    saveRecoveryNotice,
    saveStatusDetail,
    leaveGuard,
    originalMetadata,
    selectedStudioSummary,
    selectedVersion,
    selectedLastSavedAt,
    isDirty, setIsDirty,
    backlinkConversationId, setBacklinkConversationId,
    backlinkMessageId, setBacklinkMessageId,
    remoteVersionInfo,
    editorMode, setEditorMode,
    contentLanguage, setContentLanguage, markdownAllowed,
    effectiveContentLanguage,
    selectContentLanguage,
    languagePersistence,
    documentRevision: editRevisionRef.current.revision,
    documentLanguageRevision: languageRevisionRef.current.revision,
    documentSession: noteSelectionEpochRef.current,
    documentAuthorityEpoch: authorityEpochRef.current,
    implicitDefaultLanguage: selectedId == null && implicitDefaultLanguage,
    editorInputMode: markdownAllowed ? editorInputMode : 'markdown' as NotesInputMode, setEditorInputMode,
    wysiwygHtml, wysiwygRevision, replaceWysiwygHtml, recordWysiwygEditorHtml,
    wysiwygSessionDirty, setWysiwygSessionDirty,
    editorCursorIndex, setEditorCursorIndex,
    titleSuggestionLoading,
    assistLoadingAction,
    canUndoAssist,
    editProvenance,
    monitoringNotice, setMonitoringNotice,
    noteTasks,
    taskReconciliation,
    taskActivityEvents,
    taskConflictNotice,
    recentNotes,
    pinnedNoteIds, pinnedNoteIdSet,
    titleSuggestStrategy, setTitleSuggestStrategy,
    graphMutationTick, setGraphMutationTick,
    manualLinkTargetId, setManualLinkTargetId,
    manualLinkSaving, setManualLinkSaving,
    manualLinkDeletingEdgeId, setManualLinkDeletingEdgeId,
    openingLinkedChat, setOpeningLinkedChat,
    offlineDraftQueue,
    offlineDraftQueueHydrated,
    queuedOfflineDraftCount,
    currentOfflineDraft,
    // computed
    offlineStatusText,
    metricSummaryText,
    revisionSummaryText,
    provenanceSummaryText,
    monitoringNoticeClasses,
    selectedNotePinned,
    canSwitchTitleStrategy,
    effectiveTitleSuggestStrategy,
    titleStrategyOptions,
    // refs
    titleInputRef,
    contentTextareaRef,
    richEditorRef,
    attachmentInputRef,
    markdownBeforeWysiwygRef,
    saveNoteRef,
    // callbacks
    clearAutosaveTimeout,
    markManualEdit,
    markGeneratedEdit,
    restoreFocusAfterOverlayClose,
    setContentDirty,
    captureMarkdownWriter,
    captureExport,
    resizeEditorTextarea,
    loadDetail,
    refreshTaskStateForNote,
    toggleTaskCheckboxLocal,
    toggleTaskCheckboxStatus,
    dismissTaskActivity,
    inspectTaskActivity,
    resetEditor,
    removeRecentNotes,
    confirmDiscardIfDirty,
    switchListMode,
    handleSelectNote,
    openSourceNote,
    saveNote,
    reloadNotes,
    reloadSelectedNoteAfterConflict,
    keepMyVersion,
    takeTheirVersion,
    copyMyText,
    loadLatestVersion,
    retrySave,
    suggestTitle,
    runAssistAction,
    undoAssist,
    clearAssistUndoState,
    toggleNotePinned,
    isVersionConflictError,
    handleVersionConflict,
    captureNoteMutation,
  }
}
