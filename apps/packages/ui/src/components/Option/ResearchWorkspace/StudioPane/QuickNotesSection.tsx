import { researchQuickNotesPath, researchQuickNoteTagBase, researchQuickNoteUnlinkPath, type ResearchQuickNoteLinkFields } from "@/services/research-quick-notes"
import { canonicalWikilinkNoteId } from "@/components/Notes/wikilinks"
import { tldwAuth } from "@/services/tldw/TldwAuth"
import { createNotesGraphAuthorityScope } from "@/components/Notes/hooks/useNotesGraphAuthorityScope"
import {
  readSurfaceOfflineDraftQueue,
  checkpointQuickNotesOfflineDraft,
  quickNotesDraftMatchesWrite,
  isQuickNotesRetainedDraft,
  retainSurfaceOfflineDraft,
  retireSurfaceOfflineDraft,
  type OfflineDraftEntry
} from "@/components/Notes/notes-manager-utils"
import { isDefinitiveWriteRejection, isNotesProvenancePolicyUnavailable, NOTES_PROVENANCE_UNAVAILABLE_MESSAGE } from "@/services/tldw/api-error"
import { KnowledgeNoteHistory } from "@/components/Notes/KnowledgeNoteHistory"
import {
  knowledgeNoteHead,
  knowledgeNoteWriteFields,
  knowledgeNoteProvenanceMatches,
  reconcileCapturedNoteProvenance,
  resolveKnowledgeNoteProvenance,
  type KnowledgeNoteHead,
  retainKnowledgeNoteProvenance,
  stripKnowledgeNoteProvenance
} from "@/utils/knowledge-note-provenance"
import React, { useState, useCallback, useRef, useEffect, useMemo } from "react"
import { SafeRouterLink as Link } from "../SafeRouterLink"
import { useTranslation } from "react-i18next"
import { Input, Button, Modal, AutoComplete, message, Tag, Empty, Spin } from "antd"
import type { InputRef } from "antd"
import type { TextAreaRef } from "antd/es/input/TextArea"
import {
  Save,
  FolderOpen,
  X,
  Search,
  FileText,
  AlertCircle,
  Check,
  ChevronUp,
  Eye,
  PencilLine,
  Download,
  RefreshCw
} from "lucide-react"
import {
  flushWorkspacePersistence,
  hasResearchWorkspaceMigrationTombstone,
  useWorkspaceStore,
} from "@/store/workspace";
import { bgRequest } from "@/services/background-proxy"
import type { BgRequestInit } from "@/services/background-proxy"
import {
  loadServicePromptSnapshot,
  resolveServicePromptScope,
  type ServicePromptSnapshot
} from "@/services/service-prompts"
import {
  requestScopeFields,
  servicePromptAuthorityKey,
} from "@/services/tldw/domains/service-prompts";
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import type { AllowedPath } from "@/services/tldw/openapi-guard"
import { MarkdownPreview } from "@/components/Common/MarkdownPreview"
import { getNoteKeywords } from "@/services/note-keywords"
import {
  WORKSPACE_UNDO_WINDOW_MS,
  scheduleWorkspaceUndoAction,
  undoWorkspaceAction
} from "../undo-manager"
import { renderWorkspaceMessageActionContent } from "../workspace-message-content"
import { ownedNoteForEditor, useOwnedQuickNotes } from "./hooks/useOwnedQuickNotes"

const { TextArea } = Input

type NoteKeyword =
  | string
  | {
      keyword?: string
      keyword_text?: string
      text?: string
      name?: string
    }

interface NoteListItem extends KnowledgeNoteHead, ResearchQuickNoteLinkFields {
  workspace_note_id?: number | null
  membership_version?: number | null
  readAuthority?: string
  id: string | number
  title?: string
  content?: string
  keywords?: NoteKeyword[]
  metadata?: {
    keywords?: NoteKeyword[]
  }
  version?: number
  created_at?: string
  last_modified?: string
  workspace_tag?: string
  workspace_id?: string
  keywords_json?: string
}

interface NotesSearchResponse {
  notes?: NoteListItem[]
  results?: NoteListItem[]
  items?: NoteListItem[]
  total?: number
}

const DEFAULT_NOTES_LIMIT = 20
const WORKSPACE_NOTES_LIMIT = 8

const parseKeywordValue = (keyword: NoteKeyword | null | undefined): string | null => {
  if (!keyword) return null
  if (typeof keyword === "string") return keyword.trim() || null
  const value =
    keyword.keyword ??
    keyword.keyword_text ??
    keyword.text ??
    keyword.name ??
    null
  return typeof value === "string" && value.trim().length > 0 ? value.trim() : null
}

const normalizeKeywords = (keywords: string[]): string[] => {
  const seen = new Set<string>()
  const normalized: string[] = []

  for (const keyword of keywords) {
    const cleaned = keyword.trim()
    if (!cleaned) continue
    const dedupeKey = cleaned.toLowerCase()
    if (seen.has(dedupeKey)) continue
    seen.add(dedupeKey)
    normalized.push(cleaned)
  }

  return normalized
}

export const extractNoteKeywords = (note?: NoteListItem | null): string[] => {
  if (!note) return []
  if (typeof note.keywords_json === "string") {
    try {
      const keywords: unknown = JSON.parse(note.keywords_json)
      if (Array.isArray(keywords)) return normalizeKeywords(keywords.filter((item): item is string => typeof item === "string"))
    } catch { /* Malformed legacy metadata must not break the editor. */ }
  }
  const raw = Array.isArray(note.metadata?.keywords)
    ? note.metadata?.keywords
    : Array.isArray(note.keywords)
      ? note.keywords
      : []
  return normalizeKeywords(
    raw
      .map((keyword) => parseKeywordValue(keyword))
      .filter((value): value is string => Boolean(value))
  )
}

const isKeywordMatch = (keyword: string, target: string): boolean =>
  keyword.trim().toLowerCase() === target.trim().toLowerCase()

const stripWorkspaceTagFromKeywords = (
  keywords: string[],
  workspaceTag: string,
  workspaceId: string
): string[] =>
  keywords.filter((keyword) =>
    !isKeywordMatch(keyword, workspaceTag) &&
    !isKeywordMatch(keyword, `workspace:${workspaceId}`))

const buildPersistedKeywords = (
  keywords: string[],
  workspaceTag: string,
  workspaceId: string
): string[] => normalizeKeywords([
  ...keywords,
  workspaceTag,
  ...(workspaceId.trim() ? [`workspace:${workspaceId.trim()}`] : [])
])

export const isWorkspaceTaggedNote = (
  note: NoteListItem,
  workspaceTag: string
): boolean => {
  if (note.workspace_note_id != null) return true
  if (!workspaceTag.trim()) return false
  if (
    typeof note.workspace_tag === "string" &&
    isKeywordMatch(note.workspace_tag, workspaceTag)
  ) {
    return true
  }
  return extractNoteKeywords(note).some((keyword) =>
    isKeywordMatch(keyword, workspaceTag)
  )
}

const pickNotesArray = (
  response: NotesSearchResponse | NoteListItem[] | null | undefined
): NoteListItem[] => {
  if (!response) return []
  if (Array.isArray(response)) return response
  if (Array.isArray(response.notes)) return response.notes
  if (Array.isArray(response.results)) return response.results
  if (Array.isArray(response.items)) return response.items
  return []
}

const parseNoteTimestamp = (note: NoteListItem): number => {
  const candidate = note.last_modified || note.created_at
  if (!candidate) return 0
  const value = new Date(candidate).getTime()
  return Number.isNaN(value) ? 0 : value
}

export const prioritizeWorkspaceNotes = (
  notes: NoteListItem[],
  workspaceTag: string
): NoteListItem[] => {
  return [...notes].sort((a, b) => {
    const aWorkspace = isWorkspaceTaggedNote(a, workspaceTag) ? 1 : 0
    const bWorkspace = isWorkspaceTaggedNote(b, workspaceTag) ? 1 : 0
    if (aWorkspace !== bWorkspace) return bWorkspace - aWorkspace
    return parseNoteTimestamp(b) - parseNoteTimestamp(a)
  })
}

const normalizeNotesForDisplay = (
  notes: NoteListItem[],
  workspaceTag: string,
  workspaceId: string
): NoteListItem[] =>
  notes.map((note) => {
    const normalizedKeywords = extractNoteKeywords(note)
    return {
      ...note,
      keywords: stripWorkspaceTagFromKeywords(normalizedKeywords, workspaceTag, workspaceId)
    }
  })

const mergeUniqueNotes = (
  prioritized: NoteListItem[],
  fallback: NoteListItem[]
): NoteListItem[] => {
  const mergedMap = new Map<string | number, NoteListItem>()
  for (const note of [...prioritized, ...fallback]) {
    if (!mergedMap.has(note.id)) {
      mergedMap.set(note.id, note)
    }
  }
  return Array.from(mergedMap.values())
}

const buildSearchPath = ({
  query,
  workspaceToken,
  limit = DEFAULT_NOTES_LIMIT
}: {
  query?: string
  workspaceToken?: string
  limit?: number
}) => {
  const params = new URLSearchParams()
  if (query?.trim()) {
    params.set("query", query.trim())
  }
  if (workspaceToken?.trim()) {
    params.append("tokens", workspaceToken.trim())
  }
  params.set("limit", String(limit))
  params.set("include_keywords", "true")
  return `/api/v1/notes/search/?${params.toString()}` as AllowedPath
}

const buildListPath = (limit: number = DEFAULT_NOTES_LIMIT) =>
  // The notes API pages by limit/offset and ignores page/results_per_page (#3149).
  `/api/v1/notes/?limit=${limit}&offset=0&include_keywords=true` as AllowedPath

const getCurrentKeywordFragment = (value: string): string => {
  const segments = value.split(",")
  return segments[segments.length - 1]?.trim() || ""
}

const sanitizeFilename = (value: string): string => {
  const normalized = value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
  return normalized || "note"
}

const downloadTextFile = (
  content: string,
  filename: string,
  mimeType: string
): void => {
  const blob = new Blob([content], { type: mimeType })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement("a")
  anchor.href = url
  anchor.download = filename
  anchor.click()
  URL.revokeObjectURL(url)
}

export const rankKeywordSuggestions = (
  query: string,
  keywords: string[]
): string[] => {
  const normalizedQuery = query.trim().toLowerCase()
  if (!normalizedQuery) return []

  const deduped = normalizeKeywords(keywords)
  const startsWithMatches = deduped.filter((keyword) =>
    keyword.toLowerCase().startsWith(normalizedQuery)
  )
  const containsMatches = deduped.filter((keyword) => {
    const lower = keyword.toLowerCase()
    return !lower.startsWith(normalizedQuery) && lower.includes(normalizedQuery)
  })

  return [...startsWithMatches, ...containsMatches]
}

interface QuickNotesSectionProps {
  serverWorkspaceId?: string | null
  noteWriteWorkspaceId?: string | null
  /** Callback to collapse this section */
  onCollapse?: () => void
}

const editorMounts = new WeakMap<object, number>()
let nextEditorMount = 0

/**
 * QuickNotesSection - Enhanced notes editor with load/save functionality
 */
export const QuickNotesSection: React.FC<QuickNotesSectionProps> = (props) => {
  const origin = useWorkspaceStore((s) => s.activeWorkspaceOrigin)
  const workspaceId = useWorkspaceStore((s) => s.workspaceId)
  if (origin && !editorMounts.has(origin)) {
    editorMounts.set(origin, ++nextEditorMount)
  }
  const key = JSON.stringify([
    origin?.kind === "server-owned" ? origin.scope : "legacy",
    workspaceId,
    origin ? editorMounts.get(origin) : null
  ])
  return <QuickNotesEditor key={key} {...props} />
}

const QuickNotesEditor: React.FC<QuickNotesSectionProps> = ({ onCollapse, serverWorkspaceId, noteWriteWorkspaceId = serverWorkspaceId }) => {
  const { t } = useTranslation(["playground", "common"])
  const [messageApi, contextHolder] = message.useMessage()
  const owned = useOwnedQuickNotes()
  const isEditorCurrent = owned.isCurrent
  const messageApiRef = useRef(messageApi)
  messageApiRef.current = messageApi

  // Store state
  const currentNote = useWorkspaceStore((s) => s.currentNote)
  const workspaceTag = useWorkspaceStore((s) => s.workspaceTag)
  const activeWorkspaceId = useWorkspaceStore((s) => s.workspaceId)
  const serverWorkspace = useWorkspaceStore((s) => s.serverWorkspace)
  const notesReadOnly = Boolean(serverWorkspace || currentNote.serverWorkspaceId)
  const noteFocusTarget = useWorkspaceStore((s) => s.noteFocusTarget)

  // Store actions
  const updateNoteTitle = useWorkspaceStore((s) => s.updateNoteTitle)
  const updateNoteContent = useWorkspaceStore((s) => s.updateNoteContent)
  const updateNoteKeywords = useWorkspaceStore((s) => s.updateNoteKeywords)
  const setCurrentNote = useWorkspaceStore((s) => s.setCurrentNote)
  const clearCurrentNote = useWorkspaceStore((s) => s.clearCurrentNote)
  const loadNote = useWorkspaceStore((s) => s.loadNote)
  const clearNoteFocusTarget = useWorkspaceStore((s) => s.clearNoteFocusTarget)

  // Local state
  const [isSaving, setIsSaving] = useState(false)
  const conflictCleanupRef = useRef<(() => void) | null>(null)
  const saveControllerRef = useRef<AbortController | null>(null)
  const readControllerRef = useRef<AbortController | null>(null)
  const pendingSaveRef = useRef<{
    authorityScope: string;
    entry: OfflineDraftEntry;
    scopeKey: string;
    workspaceId: string | null;
    noteId: string | number | undefined;
    draft: typeof currentNote;
    path: AllowedPath;
    method: "POST" | "PUT";
    body: Record<string, unknown>;
    headers: Record<string, string>;
  } | null>(null);
  const draftBindingRef = useRef<{
    authorityScope: string;
    authorityId: string;
    key: string;
    pendingKey: string;
    workspaceId: string | null;
    workspaceTag: string;
    noteId: typeof currentNote.id;
    active: boolean;
    latest: typeof currentNote;
  } | null>(null);
  const [recoverableDrafts, setRecoverableDrafts] = useState<
    OfflineDraftEntry[]
  >([]);
  const [recoveryRevision, setRecoveryRevision] = useState(0);
  const draftSnapshot = (
    binding: NonNullable<typeof draftBindingRef.current>,
  ) =>
    binding.active
      ? {
          title: binding.latest.title,
          content: binding.latest.content,
          keywords: binding.latest.keywords,
          isDirty: binding.latest.isDirty,
          metadata: {
            ...knowledgeNoteHead(binding.latest),
            pendingMessageRefs: binding.latest.pendingMessageRefs,
            pendingKnowledgeProvenance:
              binding.latest.pendingKnowledgeProvenance,
            quickNotesAuthorityId: binding.authorityId,
            quickNotesWorkspaceId: binding.workspaceId,
            quickNotesWorkspaceTag: binding.workspaceTag,
          },
        }
      : null;
  const flushBoundDraft = useCallback(() => {
    const binding = draftBindingRef.current;
    if (!binding?.active) return Promise.resolve(null);
    return checkpointQuickNotesOfflineDraft(
      binding.authorityScope,
      binding.key,
      binding.pendingKey,
      () => draftSnapshot(binding),
    ).catch(() => {
      messageApiRef.current.error(
        "Could not retain the current local note draft on this device. Keep the editor open and retry after storage is available.",
      );
      return null;
    });
  }, []);
  useEffect(() => {
    const stop = useWorkspaceStore.subscribe((state) => {
      const binding = draftBindingRef.current;
      if (!binding?.active) return;
      if (
        state.serverWorkspace ||
        state.currentNote.serverWorkspaceId ||
        state.workspaceId !== binding.workspaceId ||
        state.workspaceTag !== binding.workspaceTag ||
        state.currentNote.id !== binding.noteId ||
        state.currentNote.pendingNoteWriteKey !== binding.key
      ) {
        binding.active = false;
        draftBindingRef.current = null;
        return;
      }
      binding.latest = state.currentNote;
      void flushBoundDraft();
    });
    const stopOwner = watchChatAccountChanges((invalidated) => {
      if (!invalidated) return;
      if (draftBindingRef.current) draftBindingRef.current.active = false;
      draftBindingRef.current = null;
      setRecoverableDrafts([]);
      setRecoveryRevision((value) => value + 1);
    });
    const flush = () => {
      void flushBoundDraft();
    };
    window.addEventListener("pagehide", flush);
    return () => {
      flush();
      stop();
      stopOwner();
      window.removeEventListener("pagehide", flush);
    };
  }, [flushBoundDraft]);

  // Reopening keeps the editor's exact row pointer, but not this component's binding.
  useEffect(() => {
    const expected = useWorkspaceStore.getState();
    const key = expected.currentNote.pendingNoteWriteKey;
    const prefix = `surface:quick-notes:${JSON.stringify([expected.workspaceId, expected.workspaceTag])}:`;
    if (owned.enabled || notesReadOnly || !key?.startsWith(prefix) || draftBindingRef.current?.active) return;
    const controller = new AbortController();
    const unchanged = () => {
      const state = useWorkspaceStore.getState();
      return (
        !state.serverWorkspace &&
        !state.currentNote.serverWorkspaceId &&
        state.workspaceId === expected.workspaceId &&
        state.workspaceTag === expected.workspaceTag &&
        state.currentNote.id === expected.currentNote.id &&
        state.currentNote.pendingNoteWriteKey === key
      );
    };
    const stopDraft = useWorkspaceStore.subscribe(() => {
      if (!unchanged()) controller.abort();
    });
    const stopOwner = watchChatAccountChanges((invalidated) => {
      if (invalidated) controller.abort();
    });
    void (async () => {
      const scope = await loadServicePromptSnapshot([], {
        signal: controller.signal,
      });
      try {
        const user =
          scope.requestScope.userId == null
            ? await tldwAuth.getCurrentUser()
            : null;
        const ownerId =
          scope.requestScope.userId ?? (user?.is_active ? user.id : null);
        if (ownerId == null) return;
        const authorityScope = createNotesGraphAuthorityScope(
          scope.requestScope.config.serverUrl,
          ownerId,
        );
        const authorityId = servicePromptAuthorityKey(scope.requestScope);
        const entry = (await readSurfaceOfflineDraftQueue(authorityScope))[key];
        if (
          controller.signal.aborted ||
          scope.scopeSignal.aborted ||
          scope.scopeInvalidatedSignal.aborted ||
          !unchanged() ||
          draftBindingRef.current?.active
        )
          return;
        if (
          !entry ||
          entry.metadata?.quickNotesAuthorityId !== authorityId ||
          entry.metadata.quickNotesWorkspaceId !== expected.workspaceId ||
          entry.metadata.quickNotesWorkspaceTag !== expected.workspaceTag ||
          (entry.pendingWrite
            ? entry.pendingWrite.authorityId !== authorityId
            : !isQuickNotesRetainedDraft(entry)) ||
          (expected.currentNote.id == null
            ? entry.noteId !== null
            : String(expected.currentNote.id) !==
              String(entry.noteId ?? entry.pendingWrite?.body.id)) ||
          (!entry.pendingWrite &&
            expected.currentNote.version !== entry.baseVersion)
        )
          return;
        draftBindingRef.current = {
          authorityScope,
          authorityId,
          key,
          pendingKey:
            entry.pendingWrite?.key ||
            entry.metadata.quickNotesAcceptedKey ||
            entry.metadata.quickNotesRejectedKey,
          workspaceId: expected.workspaceId,
          workspaceTag: expected.workspaceTag,
          noteId: expected.currentNote.id,
          active: true,
          latest: useWorkspaceStore.getState().currentNote,
        };
        await flushBoundDraft();
      } finally {
        scope.release();
      }
    })().catch(() => {
      if (!controller.signal.aborted)
        messageApiRef.current.error(
          "Could not read the current local note draft on this device.",
        );
    });
    return () => {
      controller.abort();
      stopDraft();
      stopOwner();
    };
  }, [flushBoundDraft, notesReadOnly, owned.enabled]);

  const blankDraft =
    !currentNote.id && !currentNote.title && !currentNote.content;
  const canonicalRecoveryNoteId =
    currentNote.id != null &&
    !currentNote.isDirty &&
    !currentNote.pendingNoteWriteKey
      ? String(currentNote.id)
      : null;
  useEffect(() => {
    if (
      owned.enabled ||
      notesReadOnly ||
      (!blankDraft && !canonicalRecoveryNoteId) ||
      !activeWorkspaceId ||
      !hasResearchWorkspaceMigrationTombstone(activeWorkspaceId)
    )
      return;
    const controller = new AbortController();
    const expectedNote = useWorkspaceStore.getState().currentNote;
    const stopDraft = useWorkspaceStore.subscribe((state) => {
      if (
        state.serverWorkspace ||
        state.currentNote.serverWorkspaceId ||
        state.currentNote !== expectedNote ||
        state.workspaceId !== activeWorkspaceId ||
        state.workspaceTag !== workspaceTag
      )
        controller.abort();
    });
    const stopOwner = watchChatAccountChanges((invalidated) => {
      if (invalidated) controller.abort();
    });
    void (async () => {
      const scope = await loadServicePromptSnapshot([], {
        signal: controller.signal,
      });
      try {
        const user =
          scope.requestScope.userId == null
            ? await tldwAuth.getCurrentUser()
            : null;
        const ownerId =
          scope.requestScope.userId ?? (user?.is_active ? user.id : null);
        if (ownerId == null) return;
        const authority = servicePromptAuthorityKey(scope.requestScope);
        const queue = await readSurfaceOfflineDraftQueue(
          createNotesGraphAuthorityScope(
            scope.requestScope.config.serverUrl,
            ownerId,
          ),
        );
        if (
          controller.signal.aborted ||
          scope.scopeSignal.aborted ||
          scope.scopeInvalidatedSignal.aborted
        )
          return;
        const prefix = `surface:quick-notes:${JSON.stringify([activeWorkspaceId, workspaceTag])}:`;
        setRecoverableDrafts(
          Object.values(queue).filter(
            (entry) =>
              entry.key.startsWith(prefix) &&
              ((blankDraft && entry.pendingWrite?.authorityId === authority) ||
                (isQuickNotesRetainedDraft(entry) &&
                  entry.metadata?.quickNotesAuthorityId === authority &&
                  entry.metadata.quickNotesDirty &&
                  (!canonicalRecoveryNoteId ||
                    entry.noteId === canonicalRecoveryNoteId))),
          ),
        );
      } finally {
        scope.release();
      }
    })().catch(() => {
      if (!controller.signal.aborted)
        messageApiRef.current.error(
          "Could not read retained local notes on this device.",
        );
    });
    return () => {
      controller.abort();
      stopOwner();
      stopDraft();
    };
  }, [
    activeWorkspaceId,
    workspaceTag,
    blankDraft,
    canonicalRecoveryNoteId,
    notesReadOnly,
    owned.enabled,
    recoveryRevision,
  ]);

  const [showSavedIndicator, setShowSavedIndicator] = useState(false)
  const savedIndicatorTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const [isLoadModalOpen, setIsLoadModalOpen] = useState(false)
  const [isSearching, setIsSearching] = useState(false)
  const [searchQuery, setSearchQuery] = useState("")
  const [legacyNotesList, setNotesList] = useState<NoteListItem[]>([])
  const [legacyWorkspaceNotes, setWorkspaceNotes] = useState<NoteListItem[]>([])
  const [isLoadingWorkspaceNotes, setIsLoadingWorkspaceNotes] = useState(false)
  const [editorMode, setEditorMode] = useState<"edit" | "preview">("edit")
  const [keywordsInput, setKeywordsInput] = useState("")
  const [legacyKeywordCatalog, setKeywordCatalog] = useState<string[]>([])
  const [keywordSuggestions, setKeywordSuggestions] = useState<string[]>([])
  const searchDebounceRef = useRef<NodeJS.Timeout | null>(null)
  const titleInputRef = useRef<InputRef | null>(null)
  const contentInputRef = useRef<TextAreaRef | null>(null)
  const canonicalNotes = useMemo(() => (owned.bundle?.notes || []).map(ownedNoteForEditor), [owned.bundle])
  const workspaceNotes = owned.enabled ? canonicalNotes : legacyWorkspaceNotes
  const notesList = owned.enabled
    ? canonicalNotes.filter((note) => [note.title, note.content, ...note.keywords].join(" ").toLowerCase().includes(searchQuery.trim().toLowerCase()))
    : legacyNotesList
  const keywordCatalog = useMemo(() => owned.enabled
    ? normalizeKeywords(canonicalNotes.flatMap((note) => note.keywords))
    : legacyKeywordCatalog, [owned.enabled, canonicalNotes, legacyKeywordCatalog])
  const latestFrame = useRef({ workspaceId: activeWorkspaceId, workspaceTag, serverWorkspace })
  const settlement = useRef({ mounted: true, generation: 0, request: 0, save: 0 })
  const listings = useRef({ search: 0, pinned: 0 })
  const [verifiedNotesScope, setVerifiedNotesScope] = useState<string | null>(null)
  const canonicalNotesReady = Boolean(serverWorkspace && verifiedNotesScope === serverWorkspace.scopeKey)
  const noteOwnerReady = !notesReadOnly || (canonicalNotesReady &&
    (!currentNote.serverWorkspaceId || (currentNote.serverWorkspaceId === activeWorkspaceId &&
      currentNote.serverScopeKey === verifiedNotesScope)))
  const retireFetchedNotes = useCallback(() => {
    if (searchDebounceRef.current) {
      clearTimeout(searchDebounceRef.current)
      searchDebounceRef.current = null
    }
    setNotesList([])
    setWorkspaceNotes([])
    setKeywordCatalog([])
    setKeywordSuggestions([])
    setSearchQuery("")
    setIsSearching(false)
    setIsLoadingWorkspaceNotes(false)
    setIsLoadModalOpen(false)
  }, [])
  React.useLayoutEffect(() => { latestFrame.current = { workspaceId: activeWorkspaceId, workspaceTag, serverWorkspace } })
  React.useLayoutEffect(() => {
    const lifecycle = settlement.current
    lifecycle.mounted = true
    const stopStore = useWorkspaceStore.subscribe?.((state, previous) => {
      if (state.workspaceId !== previous.workspaceId || state.workspaceTag !== previous.workspaceTag ||
          state.serverWorkspace?.scopeKey !== previous.serverWorkspace?.scopeKey) {
        settlement.current.generation++
        retireFetchedNotes()
      }
    })
    const stopAccount = watchChatAccountChanges(invalidated => {
      if (!invalidated) return
      settlement.current.generation++
      setVerifiedNotesScope(null)
      retireFetchedNotes()
    })
    return () => {
      lifecycle.mounted = false
      lifecycle.generation++
      stopStore?.()
      stopAccount()
    }
  }, [retireFetchedNotes])
  const captureWorkspaceSettlement = useCallback(() => {
    const frame = useWorkspaceStore.getState?.() || latestFrame.current
    const { generation } = settlement.current
    return () => {
      const latest = useWorkspaceStore.getState?.() || latestFrame.current
      return settlement.current.mounted && settlement.current.generation === generation &&
        latest.workspaceId === frame.workspaceId && latest.workspaceTag === frame.workspaceTag &&
        latest.serverWorkspace?.scopeKey === frame.serverWorkspace?.scopeKey
    }
  }, [])
  const noteOwnerCurrent = captureWorkspaceSettlement()
  useEffect(() => {
    setVerifiedNotesScope(null)
    if (!serverWorkspace) return
    const generation = settlement.current.generation
    const controller = new AbortController()
    void resolveServicePromptScope({ signal: controller.signal }).then(scope => {
      if (!controller.signal.aborted && generation === settlement.current.generation && scope.scopeKey === serverWorkspace.scopeKey) {
        setVerifiedNotesScope(scope.scopeKey)
      }
    }).catch(() => {})
    return () => { controller.abort() }
  }, [activeWorkspaceId, serverWorkspace])

  const clearSavedIndicatorTimer = useCallback(() => {
    if (savedIndicatorTimerRef.current) {
      clearTimeout(savedIndicatorTimerRef.current)
      savedIndicatorTimerRef.current = null
    }
  }, [])

  const hideSavedIndicator = useCallback(() => {
    clearSavedIndicatorTimer()
    setShowSavedIndicator(false)
  }, [clearSavedIndicatorTimer])

  const showSavedIndicatorTemporarily = useCallback(() => {
    hideSavedIndicator()
    setShowSavedIndicator(true)
    savedIndicatorTimerRef.current = setTimeout(() => {
      setShowSavedIndicator(false)
      savedIndicatorTimerRef.current = null
    }, 2000)
  }, [hideSavedIndicator])

  // Clean up saved indicator timer on unmount
  useEffect(() => {
    return () => {
      clearSavedIndicatorTimer()
      saveControllerRef.current?.abort()
      readControllerRef.current?.abort()
      conflictCleanupRef.current?.()
    }
  }, [clearSavedIndicatorTimer])

  useEffect(() => {
    if (!currentNote.isDirty) return
    hideSavedIndicator()
  }, [currentNote.isDirty, hideSavedIndicator])

  // Parse keywords from input
  const parseKeywords = (input: string): string[] =>
    normalizeKeywords(input.split(","))

  const updateKeywordSuggestions = useCallback(
    (value: string) => {
      const fragment = getCurrentKeywordFragment(value)
      if (!fragment) {
        setKeywordSuggestions([])
        return
      }

      const ranked = rankKeywordSuggestions(fragment, keywordCatalog)
      const filtered = !owned.enabled && workspaceTag.trim()
        ? ranked.filter((keyword) => !isKeywordMatch(keyword, workspaceTag))
        : ranked
      setKeywordSuggestions(filtered.slice(0, 8))
    },
    [keywordCatalog, workspaceTag, owned.enabled]
  )

  // Handle keywords input change
  const handleKeywordsChange = (value: string) => {
    if (notesReadOnly) return
    hideSavedIndicator()
    setKeywordsInput(value)
    updateNoteKeywords(parseKeywords(value))
    updateKeywordSuggestions(value)
  }

  const handleKeywordSelect = (selectedKeyword: string) => {
    if (notesReadOnly) return
    hideSavedIndicator()
    const segments = keywordsInput.split(",")
    if (segments.length === 0) {
      segments.push(selectedKeyword)
    } else {
      segments[segments.length - 1] = selectedKeyword
    }
    const joined = normalizeKeywords(segments).join(", ")
    const nextValue = joined ? `${joined}, ` : ""
    setKeywordsInput(nextValue)
    updateNoteKeywords(parseKeywords(nextValue))
    setKeywordSuggestions([])
  }

  // Track if keywords were just loaded from a note (to avoid sync loops)
  const lastLoadedNoteId = useRef<string | number | undefined>(undefined)
  const lastEditorSession = useRef<number | undefined>(undefined)

  // Sync keywords input when note is loaded or cleared
  useEffect(() => {
    // Only sync when the note ID changes (load or clear)
    if (currentNote.id !== lastLoadedNoteId.current || (owned.enabled && owned.editorSession !== lastEditorSession.current)) {
      lastLoadedNoteId.current = currentNote.id
      lastEditorSession.current = owned.editorSession
      if (currentNote.keywords.length > 0) {
        setKeywordsInput(currentNote.keywords.join(", "))
      } else {
        setKeywordsInput("")
      }
      setKeywordSuggestions([])
      hideSavedIndicator()
    }
  }, [currentNote.id, currentNote.keywords, hideSavedIndicator, owned.enabled, owned.editorSession])

  useEffect(() => {
    if (!noteFocusTarget) return
    if (noteFocusTarget.field === "content" && editorMode === "preview") {
      setEditorMode("edit")
      return
    }

    const timer = window.setTimeout(() => {
      if (noteFocusTarget.field === "title") {
        titleInputRef.current?.focus()
        titleInputRef.current?.input?.select()
      } else {
        const textArea = contentInputRef.current?.resizableTextArea?.textArea
        textArea?.focus()
      }
      clearNoteFocusTarget()
    }, 0)

    return () => {
      window.clearTimeout(timer)
    }
  }, [clearNoteFocusTarget, editorMode, noteFocusTarget])

  const serializeNoteForEditor = useCallback(
    (note: NoteListItem) => {
      const workspaceTagBase = researchQuickNoteTagBase(activeWorkspaceId, note, note.readAuthority)
      return {
        id: note.id,
        title: note.title || "",
        content: retainKnowledgeNoteProvenance(note.content || "", note),
        ...knowledgeNoteHead(note),
        keywords: note.workspace_id
          ? extractNoteKeywords(note)
          : workspaceTagBase?.tags ?? stripWorkspaceTagFromKeywords(extractNoteKeywords(note), workspaceTag, activeWorkspaceId),
        workspaceTagBase,
        version: note.version
      }
    },
    [workspaceTag, activeWorkspaceId]
  )

  // Search/list notes
  const searchNotes = useCallback(async (query?: string) => {
    if (owned.enabled || !isEditorCurrent()) return
    const request = ++listings.current.search
    const currentWorkspace = captureWorkspaceSettlement()
    const canCommit = () => isEditorCurrent() && currentWorkspace() && listings.current.search === request
    if (serverWorkspace) {
      setIsSearching(false)
      const queryText = query?.trim().toLowerCase() || ""
      setNotesList(canonicalNotesReady ? serverWorkspace.notes.filter(note =>
        !queryText || `${note.title}\n${note.content}`.toLowerCase().includes(queryText)) : [])
      return
    }
    setIsSearching(true)
    let scope: ServicePromptSnapshot | undefined
    try {
      const linked = serverWorkspaceId && serverWorkspaceId === activeWorkspaceId
      if (linked) scope = await loadServicePromptSnapshot([])
      if (!canCommit() || scope?.scopeInvalidatedSignal.aborted) return
      const request = scope ? { ...requestScopeFields(scope.requestScope), abortSignal: scope.scopeSignal } : {}
      const normalizedQuery = query?.trim() || ""
      const fallbackPath = normalizedQuery
        ? buildSearchPath({ query: normalizedQuery })
        : buildListPath(DEFAULT_NOTES_LIMIT)

      const fallbackResponse = await bgRequest<NotesSearchResponse | NoteListItem[]>({
        ...request,
        path: fallbackPath,
        method: "GET"
      })
      if (!canCommit() || scope?.scopeInvalidatedSignal.aborted) return
      const fallbackNotes = pickNotesArray(fallbackResponse)

      let mergedNotes = fallbackNotes
      if (workspaceTag.trim()) {
        try {
          const workspaceResponse = await bgRequest<NotesSearchResponse | NoteListItem[]>({
            ...request,
            path: linked
              ? researchQuickNotesPath(serverWorkspaceId, workspaceTag, DEFAULT_NOTES_LIMIT, normalizedQuery)
              : buildSearchPath({
              query: normalizedQuery || undefined,
              workspaceToken: workspaceTag,
              limit: DEFAULT_NOTES_LIMIT
            }),
            method: "GET"
          })
          if (!isEditorCurrent()) return
          const workspaceMatches = pickNotesArray(workspaceResponse)
          mergedNotes = mergeUniqueNotes(workspaceMatches, fallbackNotes)
        } catch {
          mergedNotes = fallbackNotes
        }
      }

      if (!canCommit() || scope?.scopeInvalidatedSignal.aborted || useWorkspaceStore.getState().workspaceId !== activeWorkspaceId) return
      const readAuthority = scope && servicePromptAuthorityKey(scope.requestScope)
      const prioritized = prioritizeWorkspaceNotes(mergedNotes.map(note => ({ ...note, readAuthority })), workspaceTag)
      setNotesList(normalizeNotesForDisplay(prioritized, workspaceTag, activeWorkspaceId))
    } catch {
      if (!canCommit()) return
      messageApi.error(
        t("playground:studio.loadNotesError", "Failed to load notes")
      )
      setNotesList([])
    } finally {
      scope?.release()
      if (canCommit()) setIsSearching(false)
    }
  }, [owned.enabled, isEditorCurrent, activeWorkspaceId, canonicalNotesReady, captureWorkspaceSettlement, messageApi, serverWorkspace, serverWorkspaceId, t, workspaceTag])

  const loadWorkspaceNotes = useCallback(
    async (operation?: {
      request: Pick<
        BgRequestInit,
        "servicePromptConfig" | "headers" | "abortSignal"
      >
      isCurrent: () => boolean
    }) => {
      if (owned.enabled || !isEditorCurrent() || (operation && !operation.isCurrent())) return
      const currentWorkspace = captureWorkspaceSettlement()
      const request = ++listings.current.pinned
      const canCommit = () =>
        isEditorCurrent() && currentWorkspace() && listings.current.pinned === request &&
        (operation?.isCurrent() ?? true)
      if (!canCommit()) return
      if (serverWorkspace) {
        setWorkspaceNotes(canonicalNotesReady ? serverWorkspace.notes : [])
        setIsLoadingWorkspaceNotes(false)
        return
      }
      if (!workspaceTag.trim()) {
        setWorkspaceNotes([])
        return
      }

      setIsLoadingWorkspaceNotes(true)
      let scope: ServicePromptSnapshot | undefined
      try {
        const linked = serverWorkspaceId && serverWorkspaceId === activeWorkspaceId
        if (linked) scope = await loadServicePromptSnapshot([])
        const current = () => canCommit() && !scope?.scopeInvalidatedSignal.aborted &&
          useWorkspaceStore.getState().workspaceId === activeWorkspaceId
        if (!current()) return
        const response = await bgRequest<NotesSearchResponse | NoteListItem[]>({
          ...(scope ? { ...requestScopeFields(scope.requestScope), abortSignal: scope.scopeSignal } : {}),
          ...operation?.request,
          path: linked ? researchQuickNotesPath(serverWorkspaceId, workspaceTag, WORKSPACE_NOTES_LIMIT) : buildSearchPath({
            workspaceToken: workspaceTag,
            limit: WORKSPACE_NOTES_LIMIT
          }),
          method: "GET"
        })
        if (!current()) return
        const authority = scope ? servicePromptAuthorityKey(scope.requestScope) : undefined
        const notes = pickNotesArray(response).map(note => ({ ...note, readAuthority: authority }))
        const prioritized = prioritizeWorkspaceNotes(notes, workspaceTag)
        setWorkspaceNotes(normalizeNotesForDisplay(prioritized, workspaceTag, activeWorkspaceId))
      } catch {
        if (canCommit()) setWorkspaceNotes([])
      } finally {
        scope?.release()
        if (canCommit()) setIsLoadingWorkspaceNotes(false)
      }
    },
    [owned.enabled, isEditorCurrent, activeWorkspaceId, canonicalNotesReady, captureWorkspaceSettlement, serverWorkspace, serverWorkspaceId, workspaceTag]
  )

  // Debounced search for typing
  const debouncedSearch = useCallback((query: string) => {
    if (searchDebounceRef.current) {
      clearTimeout(searchDebounceRef.current)
    }
    searchDebounceRef.current = setTimeout(() => {
      searchNotes(query)
    }, 300)
  }, [searchNotes])

  // Cleanup debounce timer on unmount
  useEffect(() => {
    return () => {
      if (searchDebounceRef.current) {
        clearTimeout(searchDebounceRef.current)
      }
    }
  }, [])

  useEffect(() => {
    loadWorkspaceNotes()
  }, [loadWorkspaceNotes])

  useEffect(() => {
    if (owned.enabled) return
    let isMounted = true
    const currentWorkspace = captureWorkspaceSettlement()
    if (serverWorkspace) {
      setKeywordCatalog([])
      return
    }

    const loadKeywordCatalog = async () => {
      try {
        const keywords = await getNoteKeywords(200)
        if (!isMounted || !currentWorkspace()) return
        const filtered = workspaceTag.trim()
          ? keywords.filter((keyword) => !isKeywordMatch(keyword, workspaceTag))
          : keywords
        setKeywordCatalog(normalizeKeywords(filtered))
      } catch {
        if (isMounted && currentWorkspace()) {
          setKeywordCatalog([])
        }
      }
    }

    loadKeywordCatalog()

    return () => {
      isMounted = false
    }
  }, [owned.enabled, captureWorkspaceSettlement, serverWorkspace, workspaceTag])

  // Open load modal and fetch notes
  const handleOpenLoadModal = () => {
    setIsLoadModalOpen(true)
    setSearchQuery("")
    searchNotes()
  }

  const beginCurrentNoteRead = useCallback(
    (expected: ReturnType<typeof useWorkspaceStore.getState>) => {
      readControllerRef.current?.abort();
      const controller = new AbortController();
      readControllerRef.current = controller;
      const currentWorkspace = captureWorkspaceSettlement();
      const unchanged = () => {
        const state = useWorkspaceStore.getState();
        return (
          currentWorkspace() &&
          state.serverWorkspace === expected.serverWorkspace &&
          state.currentNote === expected.currentNote &&
          state.workspaceId === expected.workspaceId &&
          state.workspaceTag === expected.workspaceTag
        );
      };
      const stopDraft = useWorkspaceStore.subscribe(() => {
        if (!unchanged()) controller.abort();
      });
      const stopOwner = watchChatAccountChanges((invalidated) => {
        if (invalidated) controller.abort();
      });
      controller.signal.addEventListener(
        "abort",
        () => {
          stopDraft();
          stopOwner();
        },
        { once: true },
      );
      return { controller, unchanged };
    },
    [captureWorkspaceSettlement],
  );

  const readCurrentNoteDetails = useCallback(
    async (
      id: string | number,
      expected: ReturnType<typeof useWorkspaceStore.getState>,
      apply: (note: NoteListItem) => void,
      intent = beginCurrentNoteRead(expected),
      expectedScopeKey?: string,
      readAuthority?: string,
    ) => {
      const { controller, unchanged } = intent;
      if (controller.signal.aborted || !unchanged() || expected.serverWorkspace || expected.currentNote.serverWorkspaceId) {
        controller.abort();
        return;
      }
      let scope: ServicePromptSnapshot | undefined;
      try {
        scope = await loadServicePromptSnapshot([], {
          signal: controller.signal,
        });
        if (controller.signal.aborted || scope.scopeSignal.aborted ||
            scope.scopeInvalidatedSignal.aborted || (expectedScopeKey != null && scope.scopeKey !== expectedScopeKey))
          return;
        if (readAuthority && readAuthority !== servicePromptAuthorityKey(scope.requestScope)) return;
        const note = await bgRequest<NoteListItem>({
          ...requestScopeFields(scope.requestScope),
          abortSignal: scope.scopeSignal,
          path: `/api/v1/notes/${encodeURIComponent(String(id))}` as AllowedPath,
          method: "GET",
        });
        if (
          !unchanged() ||
          controller.signal.aborted ||
          scope.scopeSignal.aborted ||
          scope.scopeInvalidatedSignal.aborted
        )
          return;
        if (String(note?.id) !== String(id)) throw new Error("The selected note identity could not be confirmed.");
        apply(note);
      } catch (error) {
        if (unchanged() && !controller.signal.aborted && !scope?.scopeSignal.aborted &&
            !scope?.scopeInvalidatedSignal.aborted) throw error;
      } finally {
        controller.abort();
        scope?.release();
      }
    },
    [beginCurrentNoteRead],
  );

  // Confirmation and its eventual GET both belong to the exact draft being replaced.
  const handleSelectNote = useCallback(
    (note: NoteListItem) => {
      if (!isEditorCurrent()) return
      if (owned.enabled) {
        if (!owned.isCurrent()) return
        const canonical = useWorkspaceStore.getState().ownedWorkspaceBundle?.notes.find((row) => row.id === note.id)
        if (!canonical) {
          messageApi.error(t("playground:studio.ownedNotes.noteMissing"))
          return
        }
        hideSavedIndicator()
        loadNote(ownedNoteForEditor(canonical))
        setIsLoadModalOpen(false)
        return
      }
      const expected = useWorkspaceStore.getState();
      const canonical = expected.serverWorkspace;
      if (canonical) {
        if (!canonicalNotesReady || canonical !== serverWorkspace || note.workspace_id !== expected.workspaceId) return;
      } else if (expected.currentNote.serverWorkspaceId) return;
      const intent = beginCurrentNoteRead(expected);
      const select = async () => {
        if (canonical) {
          if (intent.controller.signal.aborted || !intent.unchanged()) return;
          intent.controller.abort();
          hideSavedIndicator();
          setCurrentNote({ ...serializeNoteForEditor(note), isDirty: false,
            serverWorkspaceId: expected.workspaceId, serverScopeKey: canonical.scopeKey });
          setIsLoadModalOpen(false);
          return;
        }
        try {
          await readCurrentNoteDetails(
            note.id,
            expected,
            (fullNote) => {
              hideSavedIndicator();
              loadNote(serializeNoteForEditor({ ...fullNote, readAuthority: note.readAuthority, workspace_tags: note.workspace_tags, workspace_link_version: note.workspace_link_version }));
              setIsLoadModalOpen(false);
              messageApi.success(
                t("playground:studio.noteLoaded", "Note loaded"),
              );
            },
            intent,
            undefined,
            note.readAuthority,
          );
        } catch {
          messageApi.error(
            t("playground:studio.loadNoteError", "Failed to load note"),
          );
        }
      };
      if (expected.currentNote.isDirty)
        Modal.confirm({
          title: t("playground:studio.unsavedChanges", "Unsaved Changes"),
          content: "Replace the current unsaved draft with the saved note?",
          onOk: select,
          onCancel: () => intent.controller.abort(),
        });
      else void select();
    },
    [
      beginCurrentNoteRead,
      canonicalNotesReady,
      hideSavedIndicator,
      loadNote,
      owned,
      isEditorCurrent,
      messageApi,
      readCurrentNoteDetails,
      serializeNoteForEditor,
      serverWorkspace,
      setCurrentNote,
      t,
    ],
  );

  const handleReloadLatestAfterConflict = useCallback(async (scopeKey: string, isCurrent: () => boolean, release: () => void) => {
    if (!isCurrent()) return
    const expected = useWorkspaceStore.getState();
    if (!expected.currentNote.id || expected.serverWorkspace || expected.currentNote.serverWorkspaceId) return;
    const intent = beginCurrentNoteRead(expected);
    release()
    messageApi.destroy("workspace-note-version-conflict")
    const localDraft = {
      title: expected.currentNote.title.trim(),
      content: stripKnowledgeNoteProvenance(expected.currentNote.content).trim(),
      keywords: [...expected.currentNote.keywords],
    };

    try {
      await readCurrentNoteDetails(
        expected.currentNote.id,
        expected,
        (latest) => {
          const latestForEditor = serializeNoteForEditor(latest);
          const pendingKnowledgeProvenance = reconcileCapturedNoteProvenance(expected.currentNote, latestForEditor);
          const remoteContent = stripKnowledgeNoteProvenance(latestForEditor.content);
          const latestKeywords = normalizeKeywords(
            latestForEditor.keywords || [],
          );
          const mergedKeywords = normalizeKeywords([
            ...latestKeywords,
            ...localDraft.keywords,
          ]);

          const titleChanged =
            localDraft.title.length > 0 &&
            localDraft.title !== latestForEditor.title.trim();
          const contentChanged =
            localDraft.content.length > 0 &&
            localDraft.content !== remoteContent.trim();
          const keywordsChanged = localDraft.keywords.some(
            (keyword) =>
              !latestKeywords.some((existing) =>
                isKeywordMatch(existing, keyword),
              ),
          );

          const draftBlock = `## Local Draft (Unsaved)\n\n${localDraft.content}`;
          const mergedContent = contentChanged
            ? remoteContent.trim()
              ? `${remoteContent.trim()}\n\n---\n\n${draftBlock}`
              : draftBlock
            : latestForEditor.content;

          hideSavedIndicator();
          setCurrentNote({
            ...knowledgeNoteHead(latestForEditor),
            pendingKnowledgeProvenance,
            id: latestForEditor.id,
            title: titleChanged ? localDraft.title : latestForEditor.title,
            content: retainKnowledgeNoteProvenance(mergedContent, latestForEditor),
            keywords: mergedKeywords,
            version: latestForEditor.version,
            isDirty: titleChanged || contentChanged || keywordsChanged || !!pendingKnowledgeProvenance,
          });
          setKeywordsInput(mergedKeywords.join(", "));
          messageApi.success(
            t(
              "playground:studio.noteReloadedWithDraft",
              "Loaded latest note and preserved your unsaved draft.",
            ),
          );
        },
        intent,
        scopeKey,
      );
    } catch {
      if (!isEditorCurrent() || !intent.unchanged()) return
      messageApi.error(
        t(
          "playground:studio.reloadLatestFailed",
          "Failed to load the latest note version.",
        ),
      );
    }
  }, [
    hideSavedIndicator,
    isEditorCurrent,
    messageApi,
    readCurrentNoteDetails,
    beginCurrentNoteRead,
    serializeNoteForEditor,
    setCurrentNote,
    t,
  ]);

  // Save one captured draft under one owner through version lookup and write.
  const refreshOwnedNotes = async () => {
    if (!owned.isCurrent()) return
    setIsSearching(true)
    try {
      const notes = await owned.refresh()
      if (notes && owned.isCurrent()) setIsLoadModalOpen(true)
    } catch (error) {
      if (owned.isCurrent()) messageApi.error(error instanceof Error ? error.message : t("playground:studio.ownedNotes.refreshFailed"))
    } finally {
      if (owned.isCurrent()) setIsSearching(false)
    }
  }

  const showUncertainCreate = () => messageApi.open({
    type: "error",
    duration: 0,
    key: "owned-note-create-uncertain",
    content: renderWorkspaceMessageActionContent(
      t("playground:studio.ownedNotes.createUncertain"),
      <Button size="small" type="link" onClick={() => void refreshOwnedNotes()}>{t("playground:studio.ownedNotes.refresh")}</Button>
    )
  })

  const saveOwnedNote = async () => {
    if (!owned.isCurrent()) return
    const { currentNote: submitted, ownedNoteEditorSession: session } = useWorkspaceStore.getState()
    try {
      const result = await owned.save()
      if (!owned.isCurrent()) return
      if (result === "saved") {
        showSavedIndicatorTemporarily()
        messageApi.success(t("playground:studio.noteSaved", "Note saved"))
      } else if (result === "uncertain" && useWorkspaceStore.getState().ownedNoteEditorSession === session) {
        showUncertainCreate()
      }
    } catch (error) {
      if (!owned.isCurrent() || useWorkspaceStore.getState().ownedNoteEditorSession !== session) return
      const status = (error as { status?: number })?.status
      if (typeof submitted.id === "number" && status === 409) {
        const noteId = submitted.id
        messageApi.open({
          type: "error", duration: 8, key: "owned-note-version-conflict",
          content: renderWorkspaceMessageActionContent(
            t("playground:studio.ownedNotes.versionConflict"),
            <Button size="small" type="link" onClick={async () => {
              try {
                if (await owned.recover(noteId, session)) {
                  hideSavedIndicator()
                  messageApi.destroy("owned-note-version-conflict")
                }
              } catch (recoveryError) {
                if (owned.isCurrent()) messageApi.error(recoveryError instanceof Error ? recoveryError.message : t("playground:studio.ownedNotes.reloadFailed"))
              }
            }}>{t("playground:studio.ownedNotes.reloadLatest")}</Button>
          )
        })
      } else {
        messageApi.error(status === 412
          ? t("playground:studio.ownedNotes.accountChanged")
          : error instanceof Error ? error.message : t("playground:studio.ownedNotes.saveFailed"))
      }
    }
  }

  const handleSave = async (recovery?: { key: string; workspaceId: string | null; workspaceTag: string | null }) => {
    if (saveControllerRef.current && !saveControllerRef.current.signal.aborted)
      return
    const {
      currentNote: draft,
      workspaceId,
      workspaceTag: draftWorkspaceTag,
      serverWorkspace: capturedServerWorkspace
    } = useWorkspaceStore.getState()
    // Canonical mutations need an approved captured-owner transport; never fall back to /notes IDs.
    if (capturedServerWorkspace || draft.serverWorkspaceId) return
    if (
      recovery &&
      (recovery.workspaceId !== workspaceId ||
        recovery.workspaceTag !== draftWorkspaceTag)
    ) {
      messageApi.error(
        "Restore the previous Workspace before retrying its save.",
      );
      return;
    }
    if (!isEditorCurrent()) return
    if (!recovery && !draft.content.trim() && !draft.title.trim()) {
      messageApi.warning(
        t(
          "playground:studio.emptyNoteWarning",
          "Please add some content or a title",
        ),
      );
      return;
    }

    if (owned.enabled) {
      await saveOwnedNote()
      return
    }

    readControllerRef.current?.abort()
    conflictCleanupRef.current?.()
    conflictCleanupRef.current = null
    let retainForConflict = false
    const controller = new AbortController()
    saveControllerRef.current = controller
    const currentWorkspace = captureWorkspaceSettlement()
    const requestId = ++settlement.current.request
    const save = ++settlement.current.save
    let acknowledged = false;
    let rejectedOperationCleared = false;
    let attemptedOperation: typeof pendingSaveRef.current = null;
    let scope: ServicePromptSnapshot | undefined
    let noteId = draft.id
    const operationPrefix = `surface:quick-notes:${JSON.stringify([workspaceId, draftWorkspaceTag])}:`;
    let operationKey = draft.pendingNoteWriteKey?.startsWith(operationPrefix)
      ? draft.pendingNoteWriteKey
      : undefined;
    const hasCurrentIdentity = () => {
      const latest = useWorkspaceStore.getState()
      return (
        isEditorCurrent() &&
        latest.workspaceId === workspaceId &&
        latest.workspaceTag === draftWorkspaceTag &&
        !latest.serverWorkspace &&
        !latest.currentNote.serverWorkspaceId &&
        (!!recovery || latest.currentNote.id === noteId) &&
        (!!recovery ||
          !operationKey ||
          latest.currentNote.pendingNoteWriteKey === operationKey)
      );
    }
    const isCurrent = () =>
      currentWorkspace() &&
      settlement.current.request === requestId &&
      settlement.current.save === save &&
      !controller.signal.aborted &&
      !scope?.scopeSignal.aborted &&
      !scope?.scopeInvalidatedSignal.aborted &&
      hasCurrentIdentity()
    // Latch replacement/clear events, including a switch away and back.
    const stopWatchingNote = useWorkspaceStore.subscribe((state) => {
      const clearedNewDraft =
        !recovery &&
        noteId == null &&
        state.currentNote !== draft &&
        !state.currentNote.title &&
        !state.currentNote.content;
      if (!hasCurrentIdentity() || clearedNewDraft) { controller.abort(); pendingSaveRef.current = null }
    })
    const stopWatchingOwner = watchChatAccountChanges((invalidated) => {
      if (invalidated) { controller.abort(); pendingSaveRef.current = null }
    })
    const cleanup = () => {
      stopWatchingNote()
      stopWatchingOwner()
      controller.abort()
      scope?.release()
      if (conflictCleanupRef.current === cleanup) conflictCleanupRef.current = null
    }
    setIsSaving(true)
    try {
      scope = await loadServicePromptSnapshot([], { signal: controller.signal })
      if (!isCurrent()) return
      const user =
        scope.requestScope.userId == null
          ? await tldwAuth.getCurrentUser()
          : null;
      const ownerId =
        scope.requestScope.userId ?? (user?.is_active ? user.id : null);
      if (!isCurrent()) return;
      if (ownerId == null)
        throw new Error("Verify your account before saving a note.");
      const authorityScope = createNotesGraphAuthorityScope(
        scope.requestScope.config.serverUrl,
        ownerId,
      );
      const authorityId = servicePromptAuthorityKey(scope.requestScope);
      if (!recovery && draft.workspaceTagBase && (
        draft.workspaceTagBase.workspaceId !== workspaceId || draft.workspaceTagBase.authority !== authorityId ||
        serverWorkspaceId !== workspaceId || noteWriteWorkspaceId !== workspaceId
      )) {
        messageApi.error("Reopen the linked note in its original workspace and account before saving. Your draft has been kept.")
        return
      }
      const scopedFields = requestScopeFields(scope.requestScope)
      const request = { ...scopedFields, abortSignal: scope.scopeSignal }
      const persistedKeywords = buildPersistedKeywords(
        [
          ...draft.keywords,
          ...(resolveKnowledgeNoteProvenance(draft, draft.content).provenance?.research
            ? [
                `workspace:${resolveKnowledgeNoteProvenance(draft, draft.content).provenance!.research!.workspace_id}`
              ]
            : [])
        ],
        draftWorkspaceTag,
        workspaceId
      )
      const payload: Record<string, unknown> = {
        title: draft.title || "Untitled Note",
        content: retainKnowledgeNoteProvenance(draft.content, draft),
        ...knowledgeNoteWriteFields(draft.content, draft, {
          create: !draft.id,
          replacement: draft.pendingKnowledgeProvenance
        }),
        keywords: persistedKeywords.length > 0 ? persistedKeywords : undefined
      }
      if (payload.knowledge_provenance)
        payload.content = retainKnowledgeNoteProvenance(draft.content, {
          knowledge_provenance_state: "active",
          knowledge_provenance: payload.knowledge_provenance
        })
      if (draftWorkspaceTag) payload.workspace_tag = draftWorkspaceTag
      if (draft.pendingMessageRefs && (draft.pendingMessageRefs.workspaceId !== workspaceId ||
          noteWriteWorkspaceId !== workspaceId || serverWorkspaceId !== workspaceId)) {
        throw new Error("Reopen the original workspace before saving captured messages.")
      }
      if (workspaceId && noteWriteWorkspaceId === workspaceId) {
        if (serverWorkspaceId === workspaceId) delete payload.keywords
        payload.research_workspace_id = workspaceId
        payload.research_workspace_tags = normalizeKeywords(draft.keywords)
        if (draft.pendingMessageRefs) {
          payload.research_workspace_message_ids = draft.pendingMessageRefs.ids
        }
        if (draft.workspaceTagBase?.workspaceId === workspaceId) payload.expected_workspace_link_version = draft.workspaceTagBase.version
      }

      let pending = recovery ? null : pendingSaveRef.current;
      if (pending && (pending.scopeKey !== scope.scopeKey || pending.workspaceId !== workspaceId || pending.noteId !== draft.id)) pending = null
      const canonicalNoteId = canonicalWikilinkNoteId(
        typeof draft.id === "string" ? draft.id : null,
      );
      const migrationSuppressed =
        !!workspaceId && hasResearchWorkspaceMigrationTombstone(workspaceId);
      if (
        !pending &&
        (recovery || operationKey || canonicalNoteId || migrationSuppressed)
      ) {
        const queue = await readSurfaceOfflineDraftQueue(authorityScope);
        if (!isCurrent()) return;
        const workspaceEntries = Object.values(queue).filter(
          (entry) =>
            entry.key.startsWith(operationPrefix) && entry.pendingWrite,
        );
        const candidates = operationKey
          ? []
          : workspaceEntries.filter(
              (entry) =>
                canonicalNoteId &&
                canonicalWikilinkNoteId(entry.noteId) === canonicalNoteId,
            );
        if (
          candidates.length > 1 ||
          (recovery && workspaceEntries.length !== 1)
        )
          throw new Error(
            "Multiple or missing unresolved operations prevent a safe retry; no save was sent.",
          );
        if (recovery && !migrationSuppressed)
          throw new Error(
            "The previous save requires its durable Workspace binding before retrying.",
          );
        if (
          !recovery &&
          !operationKey &&
          !candidates.length &&
          migrationSuppressed &&
          workspaceEntries.length
        ) {
          if (workspaceEntries.length !== 1)
            throw new Error(
              "Multiple unresolved operations are retained for this Workspace; no save was sent.",
            );
          const retained = workspaceEntries[0];
          if (retained.pendingWrite?.authorityId !== authorityId)
            throw new Error(
              "The retained note operation belongs to a different service authority. Restore that connection before retrying.",
            );
          messageApi.open({
            type: "warning",
            key: "workspace-note-previous-save",
            duration: 0,
            content: (
              <div className="flex items-center gap-2">
                <span>
                  Previous save retained: {retained.title || "Untitled Note"}.
                  Resolve it before saving this draft.
                </span>
                <Button
                  size="small"
                  type="link"
                  onClick={() => {
                    messageApi.destroy("workspace-note-previous-save");
                    void handleSave({
                      key: retained.key,
                      workspaceId,
                      workspaceTag: draftWorkspaceTag,
                    });
                  }}
                >
                  Retry previous save
                </Button>
              </div>
            ),
          });
          return;
        }
        const entry = recovery
          ? queue[recovery.key]
          : operationKey
            ? queue[operationKey]
            : candidates[0];
        if (
          recovery &&
          (!entry ||
            !entry.key.startsWith(operationPrefix) ||
            !entry.pendingWrite)
        )
          throw new Error(
            "The previous save is no longer available in this Workspace; no save was sent.",
          );
        if (
          !operationKey &&
          !recovery &&
          entry?.pendingWrite &&
          entry.pendingWrite.body.id != null &&
          canonicalWikilinkNoteId(String(entry.pendingWrite.body.id)) !==
            canonicalNoteId
        )
          throw new Error(
            "The retained update does not match this canonical Note; no save was sent.",
          );
        if (
          entry?.pendingWrite &&
          entry.pendingWrite.authorityId !== authorityId
        )
          throw new Error(
            "The retained note operation belongs to a different service authority. Restore that connection before retrying.",
          );
        if (
          entry?.pendingWrite &&
          (recovery ||
            entry.noteId === (draft.id == null ? null : String(draft.id)) ||
            (entry.noteId == null && entry.pendingWrite.body.id === draft.id))
        ) {
          pending = {
            authorityScope,
            entry,
            scopeKey: scope.scopeKey,
            workspaceId,
            noteId: draft.id,
            draft: {
              ...entry.metadata,
              id: draft.id,
              title: entry.title,
              content: entry.content,
              keywords: entry.keywords,
              version: entry.baseVersion ?? undefined,
              isDirty: true,
            },
            path: entry.noteId
              ? (`/api/v1/notes/${encodeURIComponent(entry.noteId)}` as AllowedPath)
              : "/api/v1/notes/",
            method: entry.noteId ? "PUT" : "POST",
            body: entry.pendingWrite.body,
            headers: {
              "Content-Type": "application/json",
              "Idempotency-Key": entry.pendingWrite.key,
              ...(entry.pendingWrite.expectedVersion != null
                ? {
                    "expected-version": String(
                      entry.pendingWrite.expectedVersion,
                    ),
                  }
                : {}),
            },
          };
        }
      }
      if (!pending) {
        const path = draft.id ? `/api/v1/notes/${encodeURIComponent(String(draft.id))}` as AllowedPath : "/api/v1/notes/"
        let expectedVersion = draft.id ? draft.version : undefined;
        if (draft.id && expectedVersion == null) {
          const remote = await bgRequest<NoteListItem>({ ...request, path, method: "GET" })
          if (!isCurrent()) return
          if (String(remote?.id) !== String(draft.id)) throw new Error("The saved note identity could not be confirmed.")
          expectedVersion = remote.version
          // Source-bearing replacements must reconcile against the server head; metadata-only edits have no source list to rebase.
          const hasSources = draft.pendingKnowledgeProvenance?.sources?.length ||
            resolveKnowledgeNoteProvenance(draft).provenance?.sources?.length ||
            resolveKnowledgeNoteProvenance(remote).provenance?.sources?.length
          delete payload.knowledge_provenance
          delete payload.expected_provenance_version
          Object.assign(
            payload,
            knowledgeNoteWriteFields(draft.content, remote, {
              replacement: hasSources ? reconcileCapturedNoteProvenance(draft, remote) : draft.pendingKnowledgeProvenance
            })
          )
          payload.content = retainKnowledgeNoteProvenance(
            draft.content,
            payload.knowledge_provenance
              ? {
                  knowledge_provenance_state: "active",
                  knowledge_provenance: payload.knowledge_provenance
                }
              : remote
          )
        }
        if (draft.id && expectedVersion == null) throw new Error("Missing note version; reload before saving.")
        const queueKey =
          operationKey || `${operationPrefix}${crypto.randomUUID()}`;
        if (!draft.id) payload.id = crypto.randomUUID();
        const key = crypto.randomUUID();
        const body = JSON.parse(JSON.stringify(payload)) as Record<
          string,
          unknown
        >;
        const entry: OfflineDraftEntry = {
          key: queueKey,
          noteId: draft.id == null ? null : String(draft.id),
          baseVersion: expectedVersion ?? null,
          title: draft.title,
          content: draft.content,
          keywords: [...draft.keywords],
          metadata: {
            ...knowledgeNoteHead(draft),
            quickNotesAuthorityId: authorityId,
            quickNotesWorkspaceId: workspaceId,
            quickNotesWorkspaceTag: draftWorkspaceTag,
            pendingMessageRefs: draft.pendingMessageRefs,
            pendingKnowledgeProvenance: draft.pendingKnowledgeProvenance,
          },
          backlinkConversationId: null,
          backlinkMessageId: null,
          updatedAt: new Date().toISOString(),
          syncState: "queued",
          lastError: null,
          pendingWrite: {
            authorityId,
            key,
            body,
            expectedVersion: expectedVersion ?? null,
          },
        };
        pending = {
          authorityScope,
          entry,
          scopeKey: scope.scopeKey,
          workspaceId,
          noteId: draft.id,
          draft,
          path,
          method: draft.id ? "PUT" : "POST",
          body,
          headers: {
            "Content-Type": "application/json",
            "Idempotency-Key": key,
            ...(draft.id
              ? { "expected-version": String(expectedVersion) }
              : {}),
          },
        };
      }
      if (pending.entry.pendingWrite?.authorityId !== authorityId)
        throw new Error(
          "The retained note operation belongs to a different service authority. Restore that connection before retrying.",
        );
      if (!recovery) pendingSaveRef.current = pending;
      pending.entry.metadata = {
        ...pending.entry.metadata,
        quickNotesAuthorityId: authorityId,
        quickNotesWorkspaceId: workspaceId,
        quickNotesWorkspaceTag: draftWorkspaceTag,
      };
      await retainSurfaceOfflineDraft(authorityScope, pending.entry);
      if (!isCurrent()) return;
      if (!recovery) operationKey = pending.entry.key;
      if (
        !recovery &&
        useWorkspaceStore.getState().currentNote.pendingNoteWriteKey !==
          operationKey
      )
        setCurrentNote({
          ...useWorkspaceStore.getState().currentNote,
          pendingNoteWriteKey: operationKey,
        });
      if (!recovery) {
        draftBindingRef.current = {
          authorityScope,
          authorityId,
          key: pending.entry.key,
          pendingKey: pending.entry.pendingWrite!.key,
          workspaceId,
          workspaceTag: draftWorkspaceTag,
          noteId: useWorkspaceStore.getState().currentNote.id,
          active: true,
          latest: useWorkspaceStore.getState().currentNote,
        };
        if (!(await flushBoundDraft()))
          throw new Error("Could not retain the current note draft safely.");
        if (!isCurrent()) return;
      }
      const canonicalUpdateBound =
        canonicalNoteId &&
        canonicalWikilinkNoteId(pending.entry.noteId) === canonicalNoteId &&
        pending.method === "PUT" &&
        pending.path ===
          `/api/v1/notes/${encodeURIComponent(pending.entry.noteId!)}` &&
        (pending.body.id == null ||
          canonicalWikilinkNoteId(String(pending.body.id)) === canonicalNoteId);
      // Migration intentionally removes local Workspace snapshots. The owned immutable
      // operation remains recoverable only through the explicit previous-save action.
      if (!canonicalUpdateBound && !migrationSuppressed) {
        const persistence = useWorkspaceStore.persist.getOptions();
        await flushWorkspacePersistence();
        if (!isCurrent()) return;
        const persistedWorkspace = await persistence.storage?.getItem(
          persistence.name,
        );
        if (!isCurrent()) return;
        const persistedSnapshot = workspaceId
          ? persistedWorkspace?.state?.workspaceSnapshots?.[workspaceId]
          : undefined;
        if (
          persistedSnapshot?.workspaceTag !== draftWorkspaceTag ||
          persistedSnapshot.currentNote?.pendingNoteWriteKey !== operationKey
        )
          throw new Error(
            "Could not retain the note recovery pointer in this Workspace. Retry after storage is available.",
          );
      }
      attemptedOperation = pending;
      const saved = await bgRequest<NoteListItem>({ ...request, path: pending.path, method: pending.method, headers: { ...request.headers, ...pending.headers }, body: pending.body })
      if (!isCurrent()) return
      const sentMessages = pending.body.research_workspace_message_ids
      if (Array.isArray(sentMessages) && (
        saved.research_workspace_link?.workspace_id !== workspaceId ||
        !sentMessages.every((id) => saved.research_workspace_link?.message_ids?.includes(id))
      )) {
        throw new Error("The server did not confirm the message links. Retry the saved draft.")
      }
      if (pending.body.research_workspace_id) window.dispatchEvent(new CustomEvent("research-quick-notes-changed", { detail: workspaceId }))
      const latest = useWorkspaceStore.getState().currentNote
      if (pending.draft.pendingKnowledgeProvenance && pending.body.knowledge_provenance &&
          !knowledgeNoteProvenanceMatches(resolveKnowledgeNoteProvenance(saved).provenance, pending.body.knowledge_provenance)) {
        throw new Error("Capture source history was not confirmed; retry the saved draft.")
      }
      if (recovery) {
        acknowledged = true;
        const retained = await checkpointQuickNotesOfflineDraft(
          authorityScope,
          pending.entry.key,
          pending.entry.pendingWrite!.key,
          () => null,
          saved,
        );
        if (!isCurrent()) return;
        setRecoverableDrafts(retained?.metadata?.quickNotesDirty ? [retained] : []);
        pendingSaveRef.current = null;
        messageApi.open({
          type: "success",
          duration: 8,
          content: (
            <div className="flex items-center gap-2">
              <span>
                Previous note saved:{" "}
                {saved.title || pending.entry.title || "Untitled Note"}.
              </span>
              <Button size="small" type="link" onClick={handleOpenLoadModal}>
                Load saved note
              </Button>
            </div>
          ),
        });
        await loadWorkspaceNotes({ request, isCurrent });
        return;
      }
      // The acknowledgment may assign the first canonical ID to this draft.
      noteId = saved.id
      pending.noteId = saved.id;
      if (draftBindingRef.current) draftBindingRef.current.noteId = saved.id;
      const remaining = latest.pendingMessageRefs?.ids.filter(
        (id) => !Array.isArray(sentMessages) || !sentMessages.includes(id)
      )
      const unchanged = !remaining?.length && quickNotesDraftMatchesWrite(
        {
          ...latest,
          metadata: {
            ...knowledgeNoteHead(latest),
            quickNotesWorkspaceTag: draftWorkspaceTag,
            quickNotesWorkspaceId: workspaceId,
            pendingKnowledgeProvenance: latest.pendingKnowledgeProvenance,
          },
        },
        pending.body,
      );
      if (unchanged) {
        setCurrentNote({
          ...serializeNoteForEditor({
            ...saved,
            readAuthority: authorityId,
            keywords: saved.keywords || persistedKeywords,
          }),
          pendingNoteWriteKey: operationKey,
          isDirty: false,
        });
      } else {
        const acknowledgedHeadIsCurrent =
          (saved.knowledge_provenance_version || 0) >= (latest.knowledge_provenance_version || 0)
        const captureHistoryWasRebased = !knowledgeNoteProvenanceMatches(
          pending.draft.pendingKnowledgeProvenance,
          pending.body.knowledge_provenance
        )
        setCurrentNote({
          ...latest,
          pendingMessageRefs: remaining?.length && latest.pendingMessageRefs
            ? { ...latest.pendingMessageRefs, ids: remaining }
            : undefined,
          pendingNoteWriteKey: operationKey,
          ...(latest.pendingKnowledgeProvenance &&
          knowledgeNoteProvenanceMatches(
            latest.pendingKnowledgeProvenance,
            pending.body.knowledge_provenance,
          )
            ? { pendingKnowledgeProvenance: undefined }
            : acknowledgedHeadIsCurrent && captureHistoryWasRebased
              ? { pendingKnowledgeProvenance: reconcileCapturedNoteProvenance(latest, saved) }
              : {}),
          id: saved.id,
          version: Math.max(latest.version || 0, saved.version || 0),
          workspaceTagBase: (saved.version || 0) >= (latest.version || 0)
            ? serializeNoteForEditor({ ...saved, readAuthority: authorityId }).workspaceTagBase
            : latest.workspaceTagBase,
          ...(acknowledgedHeadIsCurrent ? knowledgeNoteHead(saved) : {}),
          isDirty: true
        });
      }
      acknowledged = true;
      // An accepted create still needs a recoverable canonical binding before
      // its immutable operation can be removed. Known UUID updates already
      // have that independent identity; migration never recreates snapshots.
      if (
        !migrationSuppressed &&
        !(
          canonicalUpdateBound &&
          canonicalWikilinkNoteId(String(saved.id)) === canonicalNoteId
        )
      ) {
        const persistence = useWorkspaceStore.persist.getOptions();
        // The accepted-identity write above was only BUFFERED by the coalescing
        // persist writer; this verification must observe it (read-your-writes),
        // so drain before reading. This gate still fails when the write cannot
        // land (quota) — the drain swallows quota errors, leaving storage
        // without the binding this check requires.
        await flushWorkspacePersistence();
        const persistedWorkspace = await persistence.storage?.getItem(
          persistence.name,
        );
        if (!isCurrent()) return;
        const persistedSnapshot = workspaceId
          ? persistedWorkspace?.state?.workspaceSnapshots?.[workspaceId]
          : undefined;
        if (
          saved.id == null ||
          persistedSnapshot?.workspaceTag !== draftWorkspaceTag ||
          String(persistedSnapshot.currentNote?.id) !== String(saved.id) ||
          persistedSnapshot.currentNote?.pendingNoteWriteKey !== pending.entry.key
        )
          throw new Error(
            "Could not retain the accepted note identity in this Workspace. Retry the same saved operation.",
          );
      }
      const binding = draftBindingRef.current;
      const checkpointed = await checkpointQuickNotesOfflineDraft(
        authorityScope,
        pending.entry.key,
        pending.entry.pendingWrite!.key,
        () => (binding ? draftSnapshot(binding) : null),
        saved,
      );
      if (!isCurrent()) return;
      // Migrated Workspaces keep the accepted identity in the owned draft, not a deleted snapshot.
      if (
        migrationSuppressed &&
        !canonicalUpdateBound &&
        (!isQuickNotesRetainedDraft(checkpointed ?? undefined) ||
          checkpointed?.key !== pending.entry.key ||
          checkpointed.noteId !== String(saved.id) ||
          checkpointed.baseVersion !== saved.version ||
          checkpointed.metadata?.quickNotesAcceptedKey !==
            pending.entry.pendingWrite!.key ||
          checkpointed.metadata?.quickNotesAuthorityId !== authorityId ||
          checkpointed.metadata?.quickNotesWorkspaceId !== workspaceId ||
          checkpointed.metadata?.quickNotesWorkspaceTag !== draftWorkspaceTag)
      )
        throw new Error(
          "Could not retain the accepted note checkpoint. Retry the same save.",
        );
      pendingSaveRef.current = null;
      const acknowledgedDraft = useWorkspaceStore.getState().currentNote;
      if (!acknowledgedDraft.isDirty) showSavedIndicatorTemporarily();
      messageApi.success(
        draft.id
          ? t("playground:studio.noteUpdated", "Note updated")
          : t("playground:studio.noteSaved", "Note saved")
      )
      await loadWorkspaceNotes({ request, isCurrent })
    } catch (error: any) {
      if (!isCurrent()) return
      if (isDefinitiveWriteRejection(error) && attemptedOperation) {
        const pending = attemptedOperation;
        try {
          await retireSurfaceOfflineDraft(
            pending.authorityScope,
            pending.entry.key,
            pending.entry.pendingWrite!.key,
          );
          rejectedOperationCleared = true;
          if (!isCurrent()) return;
          pendingSaveRef.current = null;
        } catch {
          messageApi.error(
            "Could not retire the rejected note operation on this device. Retry before changing the draft.",
          );
          return;
        }
      }
      if (recovery) {
        messageApi.error(
          isNotesProvenancePolicyUnavailable(error)
            ? t(
                "playground:studio.sourceHistoryUnavailable",
                NOTES_PROVENANCE_UNAVAILABLE_MESSAGE,
              )
            : rejectedOperationCleared
              ? "The previous save was rejected and its retained operation cleared. Save your current draft when ready."
              : "The previous save could not be confirmed. Retry the same previous save.",
        );
        return;
      }
      // A policy-blocked receipt remains uncertain and must retain its key/body.
      if (isNotesProvenancePolicyUnavailable(error)) {
        messageApi.error(t("playground:studio.sourceHistoryUnavailable", NOTES_PROVENANCE_UNAVAILABLE_MESSAGE))
      } else if (isDefinitiveWriteRejection(error) && (error?.message?.includes("version") || error?.status === 409)) {
        pendingSaveRef.current = null
        // Capture retries rebase pending source additions; an ordinary 409 never advances the content base.
        if (draft.id && scope && attemptedOperation?.body.knowledge_provenance &&
            attemptedOperation.draft.pendingKnowledgeProvenance) {
          try {
            const remote = await bgRequest<NoteListItem>({
              ...requestScopeFields(scope.requestScope), abortSignal: scope.scopeSignal,
              path: attemptedOperation.path, method: "GET"
            })
            if (!isCurrent()) return
            const latest = useWorkspaceStore.getState().currentNote
            if (String(remote?.id) === String(draft.id) && latest.pendingKnowledgeProvenance &&
                typeof remote.version === "number" && remote.version > (latest.version ?? 0) &&
                (remote.knowledge_provenance_version ?? 0) >= (latest.knowledge_provenance_version ?? 0)) {
              const pendingKnowledgeProvenance = reconcileCapturedNoteProvenance(latest, remote)
              setCurrentNote({ ...latest, ...knowledgeNoteHead(remote), pendingKnowledgeProvenance, version: remote.version, isDirty: true })
            }
          } catch { /* Keep the original draft if the owned refresh fails. */ }
        }
        if (!isCurrent()) return
        retainForConflict = true
        conflictCleanupRef.current = cleanup
        messageApi.open({
          type: "error",
          key: "workspace-note-version-conflict",
          duration: 8,
          onClose: () => {
            if (conflictCleanupRef.current === cleanup) cleanup()
          },
          content: (
            <div className="flex items-center gap-2">
              <span>
                {t(
                  "playground:studio.versionConflict",
                  "Note was modified elsewhere. Reload the latest version to merge your draft."
                )}
              </span>
              {draft.id && scope ? (
                <Button
                  size="small"
                  type="link"
                  onClick={() => {
                    void handleReloadLatestAfterConflict(scope!.scopeKey, isCurrent, cleanup)
                  }}
                >
                  {t("common:reload", "Reload latest")}
                </Button>
              ) : null}
            </div>
          )
        })
      } else {
        messageApi.error(
          acknowledged
            ? "Note saved, but its retry checkpoint could not be cleared. Retry the same save."
            : t("playground:studio.noteSaveError", "Failed to save note"),
        );
      }
    } finally {
      if (!retainForConflict) cleanup()
      if (saveControllerRef.current === controller) {
        saveControllerRef.current = null
        if (settlement.current.mounted && settlement.current.save === save) setIsSaving(false)
      }
    }
  }

  const handleResumeLocalDraft = (key: string) => {
    const expected = useWorkspaceStore.getState();
    if (expected.serverWorkspace || expected.currentNote.serverWorkspaceId) return;
    const { controller, unchanged } = beginCurrentNoteRead(expected);
    const resume = async () => {
      if (controller.signal.aborted || !unchanged()) {
        controller.abort();
        return;
      }
      let scope: ServicePromptSnapshot | undefined;
      try {
        scope = await loadServicePromptSnapshot([], {
          signal: controller.signal,
        });
        const user =
          scope.requestScope.userId == null
            ? await tldwAuth.getCurrentUser()
            : null;
        const ownerId =
          scope.requestScope.userId ?? (user?.is_active ? user.id : null);
        if (ownerId == null)
          throw new Error("Verify your account before resuming a note.");
        const authorityScope = createNotesGraphAuthorityScope(
          scope.requestScope.config.serverUrl,
          ownerId,
        );
        const authorityId = servicePromptAuthorityKey(scope.requestScope);
        const entry = (await readSurfaceOfflineDraftQueue(authorityScope))[key];
        if (
          controller.signal.aborted ||
          scope.scopeSignal.aborted ||
          scope.scopeInvalidatedSignal.aborted
        )
          return;
        if (
          !isQuickNotesRetainedDraft(entry) ||
          !entry.metadata?.quickNotesDirty ||
          (expected.currentNote.id != null &&
            entry.noteId !== String(expected.currentNote.id)) ||
          entry.metadata.quickNotesAuthorityId !== authorityId ||
          entry.metadata.quickNotesWorkspaceId !== expected.workspaceId ||
          entry.metadata.quickNotesWorkspaceTag !== expected.workspaceTag
        )
          throw new Error(
            "The retained local draft no longer matches this Workspace and service.",
          );
        if (draftBindingRef.current) draftBindingRef.current.active = false;
        draftBindingRef.current = null;
        controller.abort();
        const resumed = {
          ...knowledgeNoteHead(entry.metadata),
          id: entry.noteId!,
          title: entry.title,
          content: entry.content,
          keywords: [...entry.keywords],
          version: entry.baseVersion!,
          isDirty: true,
          pendingNoteWriteKey: key,
          pendingMessageRefs: entry.metadata.pendingMessageRefs,
          pendingKnowledgeProvenance: entry.metadata.pendingKnowledgeProvenance,
        };
        setCurrentNote(resumed);
        setKeywordsInput(resumed.keywords.join(", "));
        draftBindingRef.current = {
          authorityScope,
          authorityId,
          key,
          pendingKey:
            entry.metadata.quickNotesAcceptedKey ||
            entry.metadata.quickNotesRejectedKey,
          workspaceId: expected.workspaceId,
          workspaceTag: expected.workspaceTag,
          noteId: resumed.id,
          active: true,
          latest: resumed,
        };
        setRecoverableDrafts([]);
      } catch {
        if (!controller.signal.aborted)
          messageApi.error(
            "Could not resume the retained local draft. Restore its Workspace and service and retry.",
          );
      } finally {
        controller.abort();
        scope?.release();
      }
    };
    if (expected.currentNote.isDirty)
      Modal.confirm({
        title: t("playground:studio.unsavedChanges", "Unsaved Changes"),
        content:
          "Replace the current unsaved draft with the retained local draft?",
        onOk: resume,
        onCancel: () => controller.abort(),
      });
    else void resume();
  };

  // Handle clear
  const clearNoteWithUndo = () => {
    if (!isEditorCurrent()) return
    if (owned.enabled) {
      // A confirmation can outlive the draft it was opened for.
      if (!owned.isCurrent() || useWorkspaceStore.getState().currentNote !== currentNote) return
      const undo = owned.clear()
      if (!undo) return
      hideSavedIndicator()
      setKeywordsInput("")
      const key = `owned-note-clear-${owned.editorSession}`
      messageApi.open({
        key, type: "warning", duration: WORKSPACE_UNDO_WINDOW_MS / 1000,
        content: renderWorkspaceMessageActionContent(
          t("playground:studio.noteCleared", "Note cleared."),
          <Button size="small" type="link" onClick={() => {
            if (undo()) messageApi.success(t("playground:studio.noteRestored", "Note restored"))
            messageApi.destroy(key)
          }}>{t("common:undo", "Undo")}</Button>
        )
      })
      return
    }
    const previousNote = {
      ...currentNote,
      keywords: [...currentNote.keywords]
    }
    const previousKeywordsInput = keywordsInput
    const undoHandle = scheduleWorkspaceUndoAction({
      apply: () => {
        hideSavedIndicator()
        clearCurrentNote()
        setKeywordsInput("")
      },
      undo: () => {
        if (!isEditorCurrent()) return
        setCurrentNote(previousNote)
        setKeywordsInput(previousKeywordsInput)
      }
    })

    const undoMessageKey = `workspace-note-clear-undo-${undoHandle.id}`
    const maybeOpen = (messageApi as { open?: (config: unknown) => void }).open
    const clearContent = t(
      "playground:studio.noteCleared",
      "Note cleared."
    )
    const messageConfig = {
      key: undoMessageKey,
      type: "warning",
      duration: WORKSPACE_UNDO_WINDOW_MS / 1000,
      content: renderWorkspaceMessageActionContent(
        clearContent,
        <Button
          size="small"
          type="link"
          onClick={() => {
            if (!isEditorCurrent()) return
            if (undoWorkspaceAction(undoHandle.id)) {
              messageApi.success(
                t("playground:studio.noteRestored", "Note restored")
              )
            }
            messageApi.destroy(undoMessageKey)
          }}
        >
          {t("common:undo.action", "Undo")}
        </Button>
      )
    }
    if (typeof maybeOpen === "function") {
      maybeOpen(messageConfig)
    } else {
      const maybeWarning = (
        messageApi as { warning?: (content: string) => void }
      ).warning
      if (typeof maybeWarning === "function") {
        maybeWarning(clearContent)
      }
    }
  }

  const handleClear = () => {
    if (notesReadOnly) return
    if (currentNote.isDirty) {
      Modal.confirm({
        title: t("playground:studio.unsavedChanges", "Unsaved Changes"),
        content: t(
          "playground:studio.unsavedChangesWarning",
          "You have unsaved changes. Are you sure you want to clear?"
        ),
        onOk: () => {
          clearNoteWithUndo()
        }
      })
    } else {
      clearNoteWithUndo()
    }
  }

  const removeWorkspaceNote = (note: NoteListItem) => {
    if (!serverWorkspaceId || note.workspace_note_id == null || note.membership_version == null || !note.readAuthority) return
    const expectedId = serverWorkspaceId
    const current = () => !owned.enabled && !notesReadOnly && isEditorCurrent() &&
      noteOwnerCurrent() && useWorkspaceStore.getState().workspaceId === expectedId
    Modal.confirm({
      title: "Remove this note from the workspace?",
      content: "The note stays in your Notes library and in its other workspaces. Unsaved edits in this editor will stay as a separate draft.",
      okText: "Remove from workspace",
      onOk: async () => {
        if (!current()) return
        const scope = await loadServicePromptSnapshot([])
        try {
          if (!current() || scope.scopeInvalidatedSignal.aborted ||
              servicePromptAuthorityKey(scope.requestScope) !== note.readAuthority) return
          await bgRequest({
            ...requestScopeFields(scope.requestScope), abortSignal: scope.scopeSignal, method: "DELETE",
            path: researchQuickNoteUnlinkPath(expectedId, note.workspace_note_id, note.membership_version),
          })
          if (!current() || scope.scopeInvalidatedSignal.aborted) return
          const open = useWorkspaceStore.getState().currentNote
          if (open.id === note.id) {
            if (open.isDirty) {
              setCurrentNote({
                title: open.title, content: open.content, keywords: open.keywords,
                pendingKnowledgeProvenance: open.pendingKnowledgeProvenance ?? resolveKnowledgeNoteProvenance(open, open.content).provenance ?? undefined,
                isDirty: true,
              })
            } else {
              clearCurrentNote()
            }
          }
          await loadWorkspaceNotes()
          window.dispatchEvent(new CustomEvent("research-quick-notes-changed", { detail: expectedId }))
          messageApi.success("Note removed from workspace")
        } catch {
          if (current()) messageApi.error("Could not confirm removal. Reload the workspace notes before retrying.")
        } finally { scope.release() }
      },
    })
  }

  const handleExportNote = () => {
    if (!noteOwnerReady || !noteOwnerCurrent()) return
    const title = currentNote.title.trim() || t("playground:studio.untitledNote", "Untitled")
    if (!title && !currentNote.content.trim()) {
      messageApi.warning(
        t("playground:studio.emptyNoteWarning", "Please add some content or a title")
      )
      return
    }

    const keywordLine =
      currentNote.keywords.length > 0
        ? `Tags: ${currentNote.keywords.map((keyword) => `#${keyword.replace(/\s+/g, "-")}`).join(" ")}`
        : ""

    const sections = [`# ${title}`]
    if (keywordLine) sections.push(keywordLine)
    if (currentNote.content.trim()) sections.push(retainKnowledgeNoteProvenance(currentNote.content, currentNote))
    const markdown = `${sections.join("\n\n").trim()}\n`
    const filename = `${sanitizeFilename(title)}.md`

    downloadTextFile(markdown, filename, "text/markdown;charset=utf-8")
    messageApi.success(
      t("playground:studio.noteExported", "Note downloaded as Markdown")
    )
  }

  return (
    <div className="flex h-full flex-col border-t border-border p-4">
      {contextHolder}

      {/* Header */}
      <div className="mb-3 flex shrink-0 items-center justify-between">
        <h3 className="text-xs font-semibold uppercase text-text-muted">
          {t("playground:studio.quickNotes", "Quick Notes")}
          {noteOwnerReady && currentNote.id && (
            <span className="ml-2 font-normal normal-case text-primary">
              (ID: {currentNote.id})
            </span>
          )}
          {notesReadOnly && <span className="ml-2 font-normal normal-case">View only</span>}
        </h3>
        <div className="flex items-center gap-1">
          <Button
            type="text"
            size="small"
            icon={<FolderOpen className="h-3.5 w-3.5" />}
            onClick={handleOpenLoadModal}
            disabled={!noteOwnerReady}
            aria-label={t("playground:studio.loadNote", "Load note")}
            title={t("playground:studio.loadNote", "Load note")}
          />
          <Button
            type="text"
            size="small"
            icon={<Download className="h-3.5 w-3.5" />}
            onClick={handleExportNote}
            aria-label={t("playground:studio.exportNote", "Download .md")}
            title={t("playground:studio.exportNote", "Download .md")}
            disabled={!noteOwnerReady || (!currentNote.content.trim() && !currentNote.title.trim())}
          />
          <Button
            type="text"
            size="small"
            icon={<X className="h-3.5 w-3.5" />}
            onClick={handleClear}
            aria-label={t(
              "playground:studio.clearCurrentNote",
              "Clear current note"
            )}
            title={t(
              "playground:studio.clearCurrentNote",
              "Clear current note"
            )}
            disabled={notesReadOnly || (!currentNote.content && !currentNote.title && !currentNote.id)}
          />
          {onCollapse && (
            <Button
              type="text"
              size="small"
              icon={<ChevronUp className="h-3.5 w-3.5" />}
              onClick={onCollapse}
              aria-label={t("common:collapse", "Collapse")}
              title={t("common:collapse", "Collapse")}
            />
          )}
        </div>
      </div>

      {noteOwnerReady ? <>
      {(owned.enabled || workspaceTag) && (
        <div className="mb-3 shrink-0 rounded-md border border-border/80 bg-surface2/40 p-2">
          <div className="mb-2 flex items-center justify-between">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-text-muted">
              {t("playground:studio.workspaceNotes", "Workspace notes")}
            </p>
            <div className="flex items-center gap-2">
              <Link
                to="/notes"
                data-testid="quick-notes-open-in-notes"
                className="text-xs text-primary hover:underline"
              >
                {t("playground:studio.openInNotes", "Open in Notes ↗")}
              </Link>
              <button
                type="button"
                className="text-xs text-primary hover:underline"
                onClick={handleOpenLoadModal}
              >
                {t("playground:studio.viewAllNotes", "View all")}
              </button>
            </div>
          </div>
          {isLoadingWorkspaceNotes ? (
            <div className="flex items-center justify-center py-2">
              <Spin size="small" />
            </div>
          ) : workspaceNotes.length > 0 ? (
            <div
              data-testid="workspace-notes-list"
              className="custom-scrollbar flex gap-1 overflow-x-auto pb-1"
            >
              {workspaceNotes.map((note) => (
                <div key={note.id} className="flex shrink-0 items-center gap-1">
                <button
                  type="button"
                  onClick={() => handleSelectNote(note)}
                  aria-pressed={currentNote.id === note.id}
                  className={`shrink-0 rounded-md border px-2 py-1 text-xs transition ${
                    currentNote.id === note.id
                      ? "border-primary bg-primary/10 text-primary"
                      : "border-border text-text hover:border-primary/50 hover:bg-primary/5"
                  }`}
                >
                  {note.title || t("playground:studio.untitledNote", "Untitled")}
                </button>
                {note.workspace_note_id != null && note.readAuthority && (
                  <Button type="text" size="small" icon={<X className="h-3 w-3" />}
                    aria-label={`Remove ${note.title || "Untitled note"} from workspace`}
                    title="Remove from workspace" onClick={() => removeWorkspaceNote(note)} />
                )}
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-text-muted">
              {notesReadOnly ? t("playground:studio.noNotesYet", "No notes yet") : t(
                "playground:studio.noWorkspaceNotesYet",
                "No workspace notes yet. Save your first note to pin it here."
              )}
            </p>
          )}
        </div>
      )}

      {resolveKnowledgeNoteProvenance(currentNote, currentNote.content).state === "deleted" ? (
        <p role="status" className="mb-2 text-xs text-text-muted">{t("playground:studio.sourceHistoryRemoved", "Source history was removed. Ordinary edits keep it removed.")}</p>
      ) : resolveKnowledgeNoteProvenance(currentNote, currentNote.content).reconciliation ? (
        <p role="status" className="mb-2 text-xs text-text-muted">{t("playground:studio.sourceHistoryReconciled", "Retained source history differs from the portable copy. The retained history is used.")}</p>
      ) : resolveKnowledgeNoteProvenance(currentNote, currentNote.content).provenance ? (
        <p className="mb-2 text-xs text-text-muted">{t("playground:studio.sourceHistoryRetained", "Original source history is retained with this note.")}</p>
      ) : null}

      <KnowledgeNoteHistory note={currentNote} />

      {/* Title input */}
          <Input
        ref={titleInputRef}
        value={currentNote.title}
        readOnly={notesReadOnly}
        onChange={(e) => {
          if (notesReadOnly) return
          hideSavedIndicator()
          updateNoteTitle(e.target.value)
        }}
        aria-label={t("playground:studio.noteTitleLabel", "Note title")}
        placeholder={t("playground:studio.noteTitlePlaceholder", "Note title...")}
        size="small"
        className="mb-2 shrink-0"
      />

      {/* Keywords input */}
      <AutoComplete
        value={keywordsInput}
        disabled={notesReadOnly}
        onChange={handleKeywordsChange}
        onSelect={handleKeywordSelect}
        options={keywordSuggestions.map((keyword) => ({
          value: keyword,
          label: keyword
        }))}
        filterOption={false}
        className="mb-2 shrink-0"
      >
        <Input
          readOnly={notesReadOnly}
          aria-label={t("playground:studio.noteKeywordsLabel", "Note keywords")}
          placeholder={t(
            "playground:studio.noteKeywordsPlaceholder",
            "Keywords (comma-separated)..."
          )}
          size="small"
          prefix={
            <span className="text-xs text-text-muted">
              {t("playground:studio.tags", "Tags")}:
            </span>
          }
        />
      </AutoComplete>

      {/* Display keywords as tags - horizontally scrollable */}
      {currentNote.keywords.length > 0 && (
        <div className="custom-scrollbar mb-2 flex shrink-0 gap-1 overflow-x-auto pb-1">
          {currentNote.keywords.map((kw, idx) => (
            <Tag
              key={`${kw}-${idx}`}
              closable={!notesReadOnly}
              onClose={() => {
                if (notesReadOnly) return
                hideSavedIndicator()
                const newKeywords = currentNote.keywords.filter((_, i) => i !== idx)
                updateNoteKeywords(newKeywords)
                setKeywordsInput(newKeywords.join(", "))
              }}
              className="shrink-0 text-xs"
            >
              {kw}
            </Tag>
          ))}
        </div>
      )}

      <div className="mb-2 flex shrink-0 items-center justify-end gap-1">
        <Button
          size="small"
          type={editorMode === "edit" ? "primary" : "text"}
          icon={<PencilLine className="h-3.5 w-3.5" />}
          onClick={() => setEditorMode("edit")}
          disabled={notesReadOnly}
          aria-pressed={editorMode === "edit"}
        >
          {t("playground:studio.notesEditMode", "Edit")}
        </Button>
        <Button
          size="small"
          type={editorMode === "preview" ? "primary" : "text"}
          icon={<Eye className="h-3.5 w-3.5" />}
          onClick={() => setEditorMode("preview")}
          aria-pressed={editorMode === "preview"}
        >
          {t("playground:studio.notesPreviewMode", "Preview")}
        </Button>
      </div>

      {/* Content area - fills remaining space */}
      <div className="min-h-0 flex-1">
        {editorMode === "edit" ? (
          <TextArea
            ref={contentInputRef}
            value={stripKnowledgeNoteProvenance(currentNote.content)}
            readOnly={notesReadOnly}
            onChange={(e) => {
              if (notesReadOnly) return
              hideSavedIndicator()
              if (owned.enabled) {
                updateNoteContent(e.target.value)
                return
              }
              setCurrentNote({
                ...currentNote,
                ...knowledgeNoteHead(currentNote),
                content: e.target.value,
                isDirty: true
              })
            }}
            aria-label={t("playground:studio.noteContentLabel", "Note content")}
            placeholder={t(
              "playground:studio.notesPlaceholder",
              "Jot down notes, ideas, or observations..."
            )}
            className="h-full !resize-none text-sm [&_.ant-input]:!h-full"
            style={{ height: "100%", minHeight: "80px" }}
          />
        ) : (
          <div
            data-testid="quick-notes-markdown-preview"
            className="custom-scrollbar h-full overflow-y-auto rounded-md border border-border bg-surface2/40 p-3"
          >
            {currentNote.content.trim() ? (
              <MarkdownPreview
                content={stripKnowledgeNoteProvenance(currentNote.content)}
                size="sm"
              />
            ) : (
              <p className="text-xs text-text-muted">
                {t(
                  "playground:studio.notesPreviewEmpty",
                  notesReadOnly ? "Nothing to preview yet." : "Nothing to preview yet. Start writing in Edit mode."
                )}
              </p>
            )}
          </div>
        )}
      </div>

      {!notesReadOnly && recoverableDrafts
        .filter(
          (entry) =>
            entry.key.startsWith(
              `surface:quick-notes:${JSON.stringify([activeWorkspaceId, workspaceTag])}:`,
            ) &&
            (currentNote.id == null || entry.noteId === String(currentNote.id)),
        )
        .map((entry) => (
          <Button
            key={entry.key}
            size="small"
            disabled={isSaving}
            onClick={() => {
              if (entry.pendingWrite)
                void handleSave({
                  key: entry.key,
                  workspaceId: activeWorkspaceId,
                  workspaceTag,
                });
              else handleResumeLocalDraft(entry.key);
            }}
          >
            {entry.pendingWrite
              ? "Retry previous save"
              : "Resume local unsaved draft"}
          </Button>
        ))}

      {/* Save button */}
      {(currentNote.content.trim() || currentNote.title.trim() || currentNote.isDirty) && (
        <div className="mt-2 flex shrink-0 items-center justify-between">
          <div className="flex items-center gap-2">
            {currentNote.isDirty && !showSavedIndicator && (
              <span className="flex items-center gap-1 text-xs text-warning">
                <AlertCircle className="h-3 w-3" />
                {t("playground:studio.unsaved", "Unsaved")}
              </span>
            )}
            {showSavedIndicator && !currentNote.isDirty && (
              <span className="flex items-center gap-1 text-xs text-success" data-testid="quick-notes-saved-indicator">
                <Check className="h-3 w-3" />
                {t("playground:studio.saved", "Saved")}
              </span>
            )}
          </div>
          <Button
            size="small"
            type="primary"
            icon={<Save className="h-3.5 w-3.5" />}
            onClick={() => void handleSave()}
            loading={owned.enabled ? owned.saving : isSaving}
            disabled={notesReadOnly}
            title={notesReadOnly ? "Server notes are view-only" : undefined}
          >
            {currentNote.id
              ? t("playground:studio.updateNote", "Update")
              : t("playground:studio.saveNote", "Save")}
          </Button>
        </div>
      )}

      {/* Load Note Modal */}
      {isLoadModalOpen && <Modal
        title={
          <span className="flex items-center gap-2">
            <FolderOpen className="h-4 w-4" />
            {t("playground:studio.loadNoteTitle", "Load Note")}
          </span>
        }
        open={isLoadModalOpen}
        onCancel={() => setIsLoadModalOpen(false)}
        footer={null}
        width={500}
      >
        {owned.enabled && (
          <Button type="text" size="small" icon={<RefreshCw className="h-3.5 w-3.5" />}
            aria-label={t("playground:studio.ownedNotes.refresh")} title={t("playground:studio.ownedNotes.refresh")} loading={isSearching}
            onClick={() => void refreshOwnedNotes()} />
        )}
        {/* Search input */}
        <Input
          prefix={<Search className="h-4 w-4 text-text-muted" />}
          aria-label={t("playground:studio.searchNotesLabel", "Search notes")}
          placeholder={t("playground:studio.searchNotes", "Search notes...")}
          value={searchQuery}
          onChange={(e) => {
            const value = e.target.value
            setSearchQuery(value)
            // If cleared (empty), search immediately; otherwise debounce
            if (!value) {
              if (searchDebounceRef.current) {
                clearTimeout(searchDebounceRef.current)
              }
              searchNotes("")
            } else {
              debouncedSearch(value)
            }
          }}
          allowClear
          className="mb-4"
        />

        {/* Notes list */}
        <div className="max-h-80 overflow-y-auto">
          {isSearching ? (
            <div className="flex items-center justify-center py-8">
              <Spin />
            </div>
          ) : notesList.length === 0 ? (
            <Empty
              image={Empty.PRESENTED_IMAGE_SIMPLE}
              description={
                <span className="text-text-muted">
                  {searchQuery
                    ? t("playground:studio.noNotesFound", "No notes found")
                    : t("playground:studio.noNotesYet", "No notes yet")}
                </span>
              }
            />
          ) : (
            <div className="space-y-2">
              {notesList.map((note) => {
                const noteKeywords = extractNoteKeywords(note)
                const workspaceScoped = owned.enabled || isWorkspaceTaggedNote(note, workspaceTag)
                return (
                  <button
                    key={note.id}
                    type="button"
                    onClick={() => handleSelectNote(note)}
                    className="flex w-full items-start gap-3 rounded-lg border border-border p-3 text-left transition hover:border-primary/50 hover:bg-primary/5"
                  >
                    <FileText className="mt-0.5 h-4 w-4 shrink-0 text-text-muted" />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-sm font-medium text-text">
                        {note.title || "Untitled"}
                      </p>
                      <p className="line-clamp-2 text-xs text-text-muted">
                        {stripKnowledgeNoteProvenance(note.content || "").slice(0, 100) ||
                          "No content"}
                      </p>
                      <div className="mt-1 flex flex-wrap items-center gap-1">
                        {workspaceScoped && (
                          <Tag color="blue" className="text-xs">
                            {t("playground:studio.workspaceScoped", "Workspace")}
                          </Tag>
                        )}
                        {noteKeywords.slice(0, 3).map((kw, idx) => (
                          <Tag key={idx} className="text-xs">
                            {kw}
                          </Tag>
                        ))}
                        {noteKeywords.length > 3 && (
                          <span className="text-xs text-text-muted">
                            +{noteKeywords.length - 3}
                          </span>
                        )}
                      </div>
                    </div>
                  </button>
                )
              })}
            </div>
          )}
        </div>
      </Modal>}
      </> : <div role="status" className="text-sm text-text-muted">This note isn't available.</div>}
    </div>
  )
}

export default QuickNotesSection
