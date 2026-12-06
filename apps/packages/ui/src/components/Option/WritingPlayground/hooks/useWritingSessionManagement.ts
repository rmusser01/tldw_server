/**
 * Hook: useWritingSessionManagement
 *
 * Manages session CRUD, save/load, active session tracking, debounced auto-save,
 * version conflict handling, and session usage history.
 */

import React from "react"
import type { TFunction } from "i18next"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import type { JSONContent } from "@tiptap/react"
import {
  cloneWritingSession,
  createWritingSession,
  deleteWritingSession,
  getWritingSession,
  listWritingSessions,
  updateWritingSession,
  type WritingSessionListItem,
  type WritingSessionListResponse,
  type WritingSessionResponse
} from "@/services/writing-playground"
import {
  areSettingsEqual,
  cloneDefaultSettings,
  DEFAULT_SETTINGS,
  getChatModeFromPayload,
  getPromptFromPayload,
  getPromptRichFromPayload,
  getSettingsFromPayload,
  getTemplateNameFromPayload,
  getThemeNameFromPayload,
  isVersionConflictError,
  mergePendingPayloadIntoSession,
  normalizeStringArrayValue,
  SAVE_DEBOUNCE_MS,
  shouldClearPendingSessionSave,
  type PendingSave,
  type SessionUsageMap,
  type WritingSessionPayload,
  type WritingSessionSettings
} from "./utils"
import {
  getImportedSessionModelHint,
  getImportedSessionProviderHint
} from "../writing-session-import-utils"
import { formatLogitBiasValue } from "../writing-logit-bias-utils"
import {
  changeWritingDraft,
  flushWritingDrafts,
  isWritingSessionSaving,
  readWritingDrafts,
  rebaseWritingDraft,
  writingDraftSignal,
  WRITING_DRAFTS_KEY,
  type WritingSessionDrafts
} from "./writing-session-autosave"

export interface UseWritingSessionManagementDeps {
  isOnline: boolean
  hasWriting: boolean
  activeSessionId: string | null
  activeSessionName: string | null
  setActiveSessionId: (id: string | null) => void
  setActiveSessionName: (name: string | null) => void
  sessionUsageMap: SessionUsageMap | undefined
  setSessionUsageMap: (map: SessionUsageMap) => void
  selectedModel: string | undefined
  setSelectedModel: (model: string) => Promise<void> | void
  apiProviderOverride: string | undefined
  setApiProvider: (provider: string) => void
  isGenerating: boolean
  suspendEditorPromptSync?: boolean
  t: TFunction
}

type PromptSelection = { start: number; end: number }
type PromptUpdateOptions =
  | PromptSelection
  | {
      selection?: PromptSelection
      promptRich?: JSONContent | null
    }

const isPromptSelection = (
  options: PromptUpdateOptions | undefined
): options is PromptSelection =>
  Boolean(options) &&
  typeof (options as PromptSelection).start === "number" &&
  typeof (options as PromptSelection).end === "number"

const getPromptSelection = (
  options: PromptUpdateOptions | undefined
): PromptSelection | undefined => {
  if (!options) return undefined
  return isPromptSelection(options) ? options : options.selection
}

const getPromptRichOption = (
  options: PromptUpdateOptions | undefined
): JSONContent | null | undefined => {
  if (!options || isPromptSelection(options)) return undefined
  if (!Object.prototype.hasOwnProperty.call(options, "promptRich")) {
    return undefined
  }
  return options.promptRich ?? null
}

const serializePromptRich = (promptRich: JSONContent | null): string | null =>
  promptRich ? JSON.stringify(promptRich) : null

export function useWritingSessionManagement(deps: UseWritingSessionManagementDeps) {
  const {
    isOnline,
    hasWriting,
    activeSessionId,
    activeSessionName,
    setActiveSessionId,
    setActiveSessionName,
    sessionUsageMap,
    setSessionUsageMap,
    selectedModel,
    setSelectedModel,
    apiProviderOverride,
    setApiProvider,
    isGenerating,
    suspendEditorPromptSync = false
  } = deps

  const queryClient = useQueryClient()

  // --- Local UI state ---
  const [createModalOpen, setCreateModalOpen] = React.useState(false)
  const [newSessionName, setNewSessionName] = React.useState("")
  const [renameModalOpen, setRenameModalOpen] = React.useState(false)
  const [renameSessionName, setRenameSessionName] = React.useState("")
  const [renameTarget, setRenameTarget] =
    React.useState<WritingSessionListItem | null>(null)
  const [isDirty, setIsDirty] = React.useState(false)
  const [lastSavedAt, setLastSavedAt] = React.useState<number | null>(null)

  // --- Editor state that is session-coupled ---
  const [editorText, setEditorText] = React.useState("")
  const [settings, setSettings] =
    React.useState<WritingSessionSettings>(() => cloneDefaultSettings())
  const [stopStringsInput, setStopStringsInput] = React.useState("")
  const [bannedTokensInput, setBannedTokensInput] = React.useState("")
  const [drySequenceBreakersInput, setDrySequenceBreakersInput] = React.useState("")
  const [logitBiasInput, setLogitBiasInput] = React.useState("")
  const [logitBiasError, setLogitBiasError] = React.useState<string | null>(null)
  const [logitBiasTokenInput, setLogitBiasTokenInput] = React.useState("")
  const [logitBiasValueInput, setLogitBiasValueInput] = React.useState<number | null>(null)
  const [selectedTemplateName, setSelectedTemplateName] =
    React.useState<string | null>(null)
  const [selectedThemeName, setSelectedThemeName] =
    React.useState<string | null>(null)
  const [chatMode, setChatMode] = React.useState(false)

  // --- Refs ---
  const selectedSessionIdRef = React.useRef(activeSessionId)
  React.useLayoutEffect(() => {
    selectedSessionIdRef.current = activeSessionId
    return () => {
      selectedSessionIdRef.current = null
    }
  }, [activeSessionId])
  const saveTimerRef = React.useRef<ReturnType<typeof setTimeout> | null>(null)
  const savingSessionIdRef = React.useRef<string | null>(null)
  const sessionVersionRef = React.useRef<Record<string, number>>({})
  const sessionSchemaVersionRef = React.useRef<Record<string, number>>({})
  const lastLoadedSessionIdRef = React.useRef<string | null>(null)
  const lastSavedPromptRef = React.useRef<Record<string, string>>({})
  const lastSavedPromptRichRef = React.useRef<Record<string, string | null>>({})
  const lastSavedSettingsRef =
    React.useRef<Record<string, WritingSessionSettings>>({})
  const lastSavedTemplateNameRef = React.useRef<Record<string, string | null>>({})
  const lastSavedThemeNameRef = React.useRef<Record<string, string | null>>({})
  const lastSavedChatModeRef = React.useRef<Record<string, boolean>>({})
  const editorPromptRichRef = React.useRef<JSONContent | null>(null)
  const promptSyncSuspendedRef = React.useRef(suspendEditorPromptSync)

  // --- Queries ---
  const {
    data: sessionsData,
    isLoading: sessionsLoading,
    isFetching: sessionsFetching,
    error: sessionsError
  } = useQuery({
    queryKey: ["writing-sessions"],
    queryFn: () => listWritingSessions({ limit: 200 }),
    enabled: isOnline && hasWriting,
    staleTime: 30 * 1000
  })
  const sessions = sessionsData?.sessions ?? []

  const {
    data: activeSessionDetail,
    isLoading: activeSessionLoading,
    error: activeSessionError
  } = useQuery({
    queryKey: ["writing-session", activeSessionId],
    queryFn: ({ signal }) => getWritingSession(activeSessionId ?? "", signal),
    enabled: isOnline && hasWriting && Boolean(activeSessionId),
    staleTime: 30 * 1000
  })

  const { data: sessionDrafts } = useQuery<WritingSessionDrafts>({
    queryKey: WRITING_DRAFTS_KEY,
    enabled: false,
    gcTime: Infinity,
    structuralSharing: false
  })
  const activeDraft = activeSessionId ? sessionDrafts?.[activeSessionId] : undefined
  const failedSessionId = activeDraft?.error
    ? activeSessionId
    : Object.keys(sessionDrafts ?? {}).find((id) => sessionDrafts?.[id]?.error)
  const failedDraft = failedSessionId ? sessionDrafts?.[failedSessionId] : undefined
  const readDraft = React.useCallback(
    (id: string) => readWritingDrafts(queryClient)[id],
    [queryClient]
  )

  // --- Helpers ---
  const recordSavedSession = React.useCallback((session: WritingSessionResponse) => {
    const { id, payload } = session
    sessionVersionRef.current[id] = session.version
    sessionSchemaVersionRef.current[id] = session.schema_version
    lastSavedPromptRef.current[id] = getPromptFromPayload(payload)
    lastSavedPromptRichRef.current[id] = serializePromptRich(getPromptRichFromPayload(payload))
    lastSavedSettingsRef.current[id] = getSettingsFromPayload(payload)
    lastSavedTemplateNameRef.current[id] = getTemplateNameFromPayload(payload)
    lastSavedThemeNameRef.current[id] = getThemeNameFromPayload(payload)
    lastSavedChatModeRef.current[id] = getChatModeFromPayload(payload)
  }, [])

  const refreshSessionData = React.useCallback(() => {
    queryClient.invalidateQueries({ queryKey: ["writing-sessions"] })
    if (activeSessionId) {
      queryClient.invalidateQueries({
        queryKey: ["writing-session", activeSessionId]
      })
    }
  }, [activeSessionId, queryClient])

  const handleVersionConflict = React.useCallback(() => {
    refreshSessionData()
  }, [refreshSessionData])

  // --- Mutations ---
  const createSessionMutation = useMutation({
    mutationFn: (name: string) =>
      createWritingSession({
        name,
        payload: {
          prompt: "",
          settings: cloneDefaultSettings(),
          template_name: null,
          theme_name: null,
          chat_mode: false
        },
        schema_version: 1
      }),
    onSuccess: (session) => {
      queryClient.invalidateQueries({ queryKey: ["writing-sessions"] })
      setCreateModalOpen(false)
      setNewSessionName("")
      setActiveSessionId(session.id)
      setActiveSessionName(session.name)
      const nextUsage = {
        ...(sessionUsageMap || {}),
        [session.id]: { name: session.name, lastUsedAt: Date.now() }
      }
      setSessionUsageMap(nextUsage)
    }
  })

  const renameSessionMutation = useMutation({
    mutationFn: (payload: { session: WritingSessionListItem; name: string }) =>
      updateWritingSession(
        payload.session.id,
        { name: payload.name },
        payload.session.version
      ),
    onSuccess: (session, payload) => {
      queryClient.invalidateQueries({ queryKey: ["writing-sessions"] })
      setRenameModalOpen(false)
      setRenameTarget(null)
      setRenameSessionName("")
      if (activeSessionId === payload.session.id) {
        setActiveSessionName(session.name)
      }
      const nextUsage = { ...(sessionUsageMap || {}) }
      if (nextUsage[payload.session.id]) {
        nextUsage[payload.session.id] = {
          ...nextUsage[payload.session.id],
          name: session.name
        }
        setSessionUsageMap(nextUsage)
      }
    },
    onError: (err) => {
      if (isVersionConflictError(err)) {
        handleVersionConflict()
        setRenameModalOpen(false)
        setRenameTarget(null)
        setRenameSessionName("")
      }
    }
  })

  const deleteSessionMutation = useMutation({
    mutationFn: (payload: { session: WritingSessionListItem }) =>
      deleteWritingSession(payload.session.id, payload.session.version),
    onSuccess: (_data, payload) => {
      changeWritingDraft(queryClient, payload.session.id, () => undefined)
      queryClient.invalidateQueries({ queryKey: ["writing-sessions"] })
      if (activeSessionId === payload.session.id) {
        setActiveSessionId(null)
        setActiveSessionName(null)
      }
      const nextUsage = { ...(sessionUsageMap || {}) }
      if (nextUsage[payload.session.id]) {
        delete nextUsage[payload.session.id]
        setSessionUsageMap(nextUsage)
      }
    },
    onError: (err) => {
      if (isVersionConflictError(err)) {
        handleVersionConflict()
      }
    }
  })

  const cloneSessionMutation = useMutation({
    mutationFn: (payload: { session: WritingSessionListItem }) =>
      cloneWritingSession(payload.session.id),
    onSuccess: (session) => {
      queryClient.invalidateQueries({ queryKey: ["writing-sessions"] })
      setActiveSessionId(session.id)
      setActiveSessionName(session.name)
      const nextUsage = {
        ...(sessionUsageMap || {}),
        [session.id]: { name: session.name, lastUsedAt: Date.now() }
      }
      setSessionUsageMap(nextUsage)
    }
  })

  const saveSessionMutation = useMutation({
    networkMode: "always",
    mutationFn: (payload: PendingSave & { expectedVersion: number; schemaVersion?: number; signal?: AbortSignal }) =>
      updateWritingSession(
        payload.sessionId,
        {
          payload: payload.payload,
          schema_version:
            payload.schemaVersion ?? sessionSchemaVersionRef.current[payload.sessionId] ?? 1
        },
        payload.expectedVersion,
        payload.signal
      ),
    onMutate: ({ sessionId }) => {
      savingSessionIdRef.current = sessionId
    },
    onSuccess: (session, payload) => {
      if (payload.signal?.aborted) return
      if (savingSessionIdRef.current === session.id) {
        savingSessionIdRef.current = null
      }
      if (payload.signal && !readDraft(session.id)) return
      recordSavedSession(session)
      queryClient.setQueryData(
        ["writing-session", session.id],
        session
      )
      queryClient.setQueryData<WritingSessionListResponse | undefined>(
        ["writing-sessions"],
        (prev) => {
          if (!prev) return prev
          return {
            ...prev,
            sessions: prev.sessions.map((item) =>
              item.id === session.id
                ? {
                    ...item,
                    name: session.name,
                    last_modified: session.last_modified,
                    version: session.version
                  }
                : item
            )
          }
        }
      )
      changeWritingDraft(queryClient, session.id, (draft) => {
        if (!draft || draft.payload === payload.payload) return undefined
        return {
          ...draft,
          expectedVersion: session.version,
          schemaVersion: session.schema_version,
          basePayload: session.payload
        }
      })
      if (selectedSessionIdRef.current === session.id) {
        if (!readDraft(session.id)) {
          editorPromptRichRef.current = getPromptRichFromPayload(session.payload)
          setIsDirty(false)
        }
        // eslint-disable-next-line react-hooks/purity -- TASK-12116: record completion only after acknowledgement.
        setLastSavedAt(Date.now())
      }
    },
    onError: (err, { sessionId, signal }) => {
      if (signal?.aborted) return
      savingSessionIdRef.current = null
      const conflict = isVersionConflictError(err)
      changeWritingDraft(queryClient, sessionId, (draft) =>
        draft && { ...draft, error: conflict ? "conflict" : "request" }
      )
      if (conflict) {
        void queryClient.invalidateQueries({ queryKey: ["writing-session", sessionId] })
        void queryClient.invalidateQueries({ queryKey: ["writing-sessions"] })
      }
    }
  })

  // --- Save infrastructure ---
  const { mutateAsync: saveSession } = saveSessionMutation
  const flushNextSave = React.useCallback(() => {
    if (saveTimerRef.current) {
      clearTimeout(saveTimerRef.current)
      saveTimerRef.current = null
    }
    return flushWritingDrafts(queryClient, (sessionId, draft, signal) =>
      saveSession({
        sessionId,
        payload: draft.payload,
        expectedVersion: draft.expectedVersion,
        schemaVersion: draft.schemaVersion,
        signal
      })
    )
  }, [queryClient, saveSession])

  const scheduleSave = React.useCallback(
    (sessionId: string, payload: WritingSessionPayload) => {
      const saved = queryClient.getQueryData<WritingSessionResponse>(["writing-session", sessionId])
      if (!saved) return
      changeWritingDraft(queryClient, sessionId, (previous) => ({
        payload,
        basePayload: previous?.basePayload ?? saved.payload,
        expectedVersion: previous?.expectedVersion ?? saved.version,
        schemaVersion: previous?.schemaVersion ?? saved.schema_version,
        error: previous?.error === "conflict" ? "conflict" : undefined
      }))
      if (saveTimerRef.current) clearTimeout(saveTimerRef.current)
      saveTimerRef.current = setTimeout(flushNextSave, SAVE_DEBOUNCE_MS)
    },
    [queryClient, flushNextSave]
  )

  const clearPendingSave = React.useCallback((sessionId: string, reverted?: WritingSessionPayload) => {
    if (reverted && isWritingSessionSaving(queryClient, sessionId)) {
      scheduleSave(sessionId, reverted)
    } else {
      changeWritingDraft(queryClient, sessionId, () => undefined)
    }
  }, [queryClient, scheduleSave])

  const retrySessionSave = React.useCallback(async () => {
    if (!failedSessionId) return flushNextSave()
    const draft = readDraft(failedSessionId)
    if (!draft?.error) return flushNextSave()
    if (draft.error === "conflict") {
      try {
        const signal = writingDraftSignal(queryClient)
        const latest = await getWritingSession(failedSessionId, signal)
        const current = readDraft(failedSessionId)
        if (signal?.aborted || current?.error !== "conflict") return false
        queryClient.setQueryData(["writing-session", failedSessionId], latest)
        changeWritingDraft(queryClient, failedSessionId, () => ({
          payload: rebaseWritingDraft(current.basePayload, current.payload, latest.payload),
          basePayload: latest.payload,
          expectedVersion: latest.version,
          schemaVersion: latest.schema_version
        }))
      } catch {
        return false
      }
    } else {
      changeWritingDraft(queryClient, failedSessionId, (current) =>
        current && { ...current, error: undefined }
      )
    }
    return flushNextSave()
  }, [failedSessionId, queryClient, readDraft, flushNextSave])

  const computeDirty = React.useCallback(
    (
      sessionId: string,
      prompt: string,
      promptRich: JSONContent | null,
      nextSettings: WritingSessionSettings,
      templateName: string | null,
      themeName: string | null,
      nextChatMode: boolean
    ) => {
      const lastPrompt = lastSavedPromptRef.current[sessionId] ?? ""
      const lastPromptRich = lastSavedPromptRichRef.current[sessionId] ?? null
      const lastSettings =
        lastSavedSettingsRef.current[sessionId] ?? DEFAULT_SETTINGS
      const lastTemplate = lastSavedTemplateNameRef.current[sessionId] ?? null
      const lastTheme = lastSavedThemeNameRef.current[sessionId] ?? null
      const lastChatMode = lastSavedChatModeRef.current[sessionId] ?? false
      return (
        prompt !== lastPrompt ||
        serializePromptRich(promptRich) !== lastPromptRich ||
        !areSettingsEqual(nextSettings, lastSettings) ||
        templateName !== lastTemplate ||
        themeName !== lastTheme ||
        nextChatMode !== lastChatMode
      )
    },
    []
  )

  const resolveSessionPromptDraft = React.useCallback(
    (
      sessionId: string,
      payload: Record<string, unknown> | null | undefined
    ) => {
      const pendingPayload = readDraft(sessionId)?.payload
      if (!suspendEditorPromptSync && !pendingPayload) {
        return {
          prompt: editorText,
          promptRich: editorPromptRichRef.current
        }
      }
      const sessionPayload = pendingPayload ?? payload
      return {
        prompt: getPromptFromPayload(sessionPayload),
        promptRich: getPromptRichFromPayload(sessionPayload)
      }
    },
    [editorText, readDraft, suspendEditorPromptSync]
  )

  // --- Session select ---
  const sortedSessions = React.useMemo(() => {
    const usage = sessionUsageMap || {}
    return sessions
      .map((session, index) => ({
        session,
        index,
        lastUsedAt: usage[session.id]?.lastUsedAt ?? 0
      }))
      .sort((a, b) => {
        if (a.lastUsedAt !== b.lastUsedAt) {
          return b.lastUsedAt - a.lastUsedAt
        }
        return a.index - b.index
      })
  }, [sessions, sessionUsageMap])

  const handleSelectSession = React.useCallback(
    (session: WritingSessionListItem) => {
      if (isGenerating) return
      setActiveSessionId(session.id)
      setActiveSessionName(session.name)
      const nextUsage = {
        ...(sessionUsageMap || {}),
        [session.id]: { name: session.name, lastUsedAt: Date.now() }
      }
      setSessionUsageMap(nextUsage)
    },
    [
      isGenerating,
      setActiveSessionId,
      setActiveSessionName,
      sessionUsageMap,
      setSessionUsageMap
    ]
  )

  const openRenameModal = React.useCallback(
    (session: WritingSessionListItem) => {
      setRenameTarget(session)
      setRenameSessionName(session.name)
      setRenameModalOpen(true)
    },
    []
  )

  const activeSession = activeSessionId
    ? sessions.find((session) => session.id === activeSessionId)
    : null

  const canCreateSession = newSessionName.trim().length > 0
  const canRenameSession =
    renameSessionName.trim().length > 0 &&
    renameTarget != null &&
    renameSessionName.trim() !== renameTarget.name

  // --- Session data sync effects ---
  React.useEffect(() => {
    if (!activeSessionId) return
    const match = sessions.find((session) => session.id === activeSessionId)
    if (match && match.name !== activeSessionName) {
      setActiveSessionName(match.name)
    }
  }, [activeSessionId, activeSessionName, sessions, setActiveSessionName])

  React.useEffect(() => {
    if (!activeSessionId) return
    if (sessionsFetching) return
    const exists = sessions.some((session) => session.id === activeSessionId)
    if (!exists) {
      setActiveSessionId(null)
      setActiveSessionName(null)
    }
  }, [
    activeSessionId,
    sessions,
    sessionsFetching,
    setActiveSessionId,
    setActiveSessionName
  ])

  React.useEffect(() => {
    const wasPromptSyncSuspended = promptSyncSuspendedRef.current
    promptSyncSuspendedRef.current = suspendEditorPromptSync
    if (!activeSessionDetail) {
      if (lastLoadedSessionIdRef.current === null) {
        editorPromptRichRef.current = null
        return
      }
      setEditorText("")
      editorPromptRichRef.current = null
      setSettings(cloneDefaultSettings())
      setStopStringsInput("")
      setBannedTokensInput("")
      setDrySequenceBreakersInput("")
      setLogitBiasInput("")
      setLogitBiasError(null)
      setLogitBiasTokenInput("")
      setLogitBiasValueInput(null)
      setSelectedTemplateName(null)
      setSelectedThemeName(null)
      setChatMode(false)
      setIsDirty(false)
      lastLoadedSessionIdRef.current = null
      return
    }
    recordSavedSession(activeSessionDetail)
    const draft = readDraft(activeSessionDetail.id)
    const displayedPayload = draft?.payload ?? activeSessionDetail.payload
    const nextPrompt = getPromptFromPayload(displayedPayload)
    const nextPromptRich = getPromptRichFromPayload(displayedPayload)
    const nextSettings = getSettingsFromPayload(displayedPayload)
    const nextTemplateName = getTemplateNameFromPayload(displayedPayload)
    const nextThemeName = getThemeNameFromPayload(displayedPayload)
    const nextChatMode = getChatModeFromPayload(displayedPayload)
    const nextModelHint = getImportedSessionModelHint(activeSessionDetail.payload)
    const nextProviderHint = getImportedSessionProviderHint(
      activeSessionDetail.payload
    )
    const lastLoadedId = lastLoadedSessionIdRef.current
    if (activeSessionDetail.id !== lastLoadedId) {
      if (!suspendEditorPromptSync) {
        setEditorText(nextPrompt)
        editorPromptRichRef.current = nextPromptRich
      }
      setSettings(nextSettings)
      setStopStringsInput(nextSettings.stop.join("\n"))
      setBannedTokensInput(
        normalizeStringArrayValue(nextSettings.advanced_extra_body.banned_tokens).join("\n")
      )
      setDrySequenceBreakersInput(
        normalizeStringArrayValue(
          nextSettings.advanced_extra_body.dry_sequence_breakers
        ).join("\n")
      )
      setLogitBiasInput(
        formatLogitBiasValue(nextSettings.advanced_extra_body.logit_bias)
      )
      setLogitBiasError(null)
      setLogitBiasTokenInput("")
      setLogitBiasValueInput(null)
      setSelectedTemplateName(nextTemplateName)
      setSelectedThemeName(nextThemeName)
      setChatMode(nextChatMode)
      setIsDirty(Boolean(draft))
      setLastSavedAt(draft ? null : Date.now())
      if (nextModelHint && nextModelHint !== selectedModel) {
        void setSelectedModel(nextModelHint)
      }
      if (nextProviderHint && nextProviderHint !== apiProviderOverride) {
        setApiProvider(nextProviderHint)
      }
      lastLoadedSessionIdRef.current = activeSessionDetail.id
      return
    }
    if (wasPromptSyncSuspended && !suspendEditorPromptSync) {
      const sessionPromptPayload = displayedPayload
      const sessionPrompt = getPromptFromPayload(sessionPromptPayload)
      const sessionPromptRich = getPromptRichFromPayload(sessionPromptPayload)
      if (editorText !== sessionPrompt) {
        setEditorText(sessionPrompt)
      }
      editorPromptRichRef.current = sessionPromptRich
    }
    if (!draft && !(isDirty && isGenerating)) {
      if (isDirty) setIsDirty(false)
      if (!suspendEditorPromptSync && editorText !== nextPrompt) {
        setEditorText(nextPrompt)
      }
      if (!suspendEditorPromptSync) {
        editorPromptRichRef.current = nextPromptRich
      }
      if (!areSettingsEqual(settings, nextSettings)) {
        setSettings(nextSettings)
        setStopStringsInput(nextSettings.stop.join("\n"))
        setBannedTokensInput(
          normalizeStringArrayValue(
            nextSettings.advanced_extra_body.banned_tokens
          ).join("\n")
        )
        setDrySequenceBreakersInput(
          normalizeStringArrayValue(
            nextSettings.advanced_extra_body.dry_sequence_breakers
          ).join("\n")
        )
        setLogitBiasInput(
          formatLogitBiasValue(nextSettings.advanced_extra_body.logit_bias)
        )
        setLogitBiasError(null)
        setLogitBiasTokenInput("")
        setLogitBiasValueInput(null)
      }
      if (selectedTemplateName !== nextTemplateName) {
        setSelectedTemplateName(nextTemplateName)
      }
      if (selectedThemeName !== nextThemeName) {
        setSelectedThemeName(nextThemeName)
      }
      if (chatMode !== nextChatMode) {
        setChatMode(nextChatMode)
      }
      setLastSavedAt(Date.now())
    }
  }, [
    activeSessionDetail,
    activeDraft,
    readDraft,
    recordSavedSession,
    chatMode,
    editorText,
    isDirty,
    isGenerating,
    apiProviderOverride,
    selectedTemplateName,
    selectedThemeName,
    selectedModel,
    setApiProvider,
    setSelectedModel,
    suspendEditorPromptSync,
    settings
  ])

  React.useEffect(() => {
    return () => { void flushNextSave() }
  }, [flushNextSave])

  // --- Prompt/settings change helpers ---
  const applySessionPayloadPatch = React.useCallback(
    (patcher: (payload: WritingSessionPayload) => WritingSessionPayload) => {
      if (!activeSessionDetail) return
      const { prompt, promptRich } = resolveSessionPromptDraft(
        activeSessionDetail.id,
        activeSessionDetail.payload
      )
      const basePayload = mergePendingPayloadIntoSession(
        activeSessionDetail.payload,
        readDraft(activeSessionDetail.id)?.payload,
        prompt,
        settings,
        selectedTemplateName,
        selectedThemeName,
        chatMode,
        { promptRich }
      )
      const nextPayload = patcher(basePayload)
      setIsDirty(true)
      scheduleSave(activeSessionDetail.id, nextPayload)
    },
    [
      activeSessionDetail,
      chatMode,
      resolveSessionPromptDraft,
      readDraft,
      scheduleSave,
      selectedTemplateName,
      selectedThemeName,
      settings
    ]
  )

  const applyPromptValue = React.useCallback(
    (
      nextValue: string,
      options?: PromptUpdateOptions
    ) => {
      const selection = getPromptSelection(options)
      const promptRichOption = getPromptRichOption(options)
      const promptRich =
        promptRichOption === undefined ? editorPromptRichRef.current : promptRichOption
      setEditorText(nextValue)
      editorPromptRichRef.current = promptRich
      if (!activeSessionDetail) return selection
      const nextPayload = mergePendingPayloadIntoSession(
        activeSessionDetail.payload,
        readDraft(activeSessionDetail.id)?.payload,
        nextValue,
        settings,
        selectedTemplateName,
        selectedThemeName,
        chatMode,
        { promptRich }
      )
      const isDirtyNext = computeDirty(
        activeSessionDetail.id,
        nextValue,
        promptRich,
        settings,
        selectedTemplateName,
        selectedThemeName,
        chatMode
      )
      const shouldClearPendingSave = shouldClearPendingSessionSave(
        activeSessionDetail.payload,
        nextPayload,
        isDirtyNext
      )
      setIsDirty(!shouldClearPendingSave)
      if (shouldClearPendingSave) {
        clearPendingSave(activeSessionDetail.id, nextPayload)
      } else {
        scheduleSave(activeSessionDetail.id, nextPayload)
      }
      return selection
    },
    [
      activeSessionDetail,
      chatMode,
      clearPendingSave,
      computeDirty,
      readDraft,
      scheduleSave,
      selectedTemplateName,
      selectedThemeName,
      settings
    ]
  )

  const handleSettingsChange = React.useCallback(
    (
      nextSettings: WritingSessionSettings,
      nextStopInput?: string | null
    ) => {
      if (!activeSessionDetail) return
      setSettings(nextSettings)
      if (typeof nextStopInput === "string") {
        setStopStringsInput(nextStopInput)
      }
      const { prompt, promptRich } = resolveSessionPromptDraft(
        activeSessionDetail.id,
        activeSessionDetail.payload
      )
      const nextPayload = mergePendingPayloadIntoSession(
        activeSessionDetail.payload,
        readDraft(activeSessionDetail.id)?.payload,
        prompt,
        nextSettings,
        selectedTemplateName,
        selectedThemeName,
        chatMode,
        { promptRich }
      )
      const isDirtyNext = computeDirty(
        activeSessionDetail.id,
        prompt,
        promptRich,
        nextSettings,
        selectedTemplateName,
        selectedThemeName,
        chatMode
      )
      const shouldClearPendingSave = shouldClearPendingSessionSave(
        activeSessionDetail.payload,
        nextPayload,
        isDirtyNext
      )
      setIsDirty(!shouldClearPendingSave)
      if (shouldClearPendingSave) {
        clearPendingSave(activeSessionDetail.id, nextPayload)
        return
      }
      scheduleSave(activeSessionDetail.id, nextPayload)
    },
    [
      activeSessionDetail,
      chatMode,
      clearPendingSave,
      computeDirty,
      resolveSessionPromptDraft,
      readDraft,
      scheduleSave,
      selectedTemplateName,
      selectedThemeName
    ]
  )

  const updateSetting = React.useCallback(
    (partial: Partial<WritingSessionSettings>, nextStopInput?: string) => {
      const nextSettings = { ...settings, ...partial }
      handleSettingsChange(nextSettings, nextStopInput)
    },
    [handleSettingsChange, settings]
  )

  const handleTemplateChange = React.useCallback(
    (nextTemplateName: string | null) => {
      setSelectedTemplateName(nextTemplateName)
      if (!activeSessionDetail) return
      const { prompt, promptRich } = resolveSessionPromptDraft(
        activeSessionDetail.id,
        activeSessionDetail.payload
      )
      const nextPayload = mergePendingPayloadIntoSession(
        activeSessionDetail.payload,
        readDraft(activeSessionDetail.id)?.payload,
        prompt,
        settings,
        nextTemplateName,
        selectedThemeName,
        chatMode,
        { promptRich }
      )
      const isDirtyNext = computeDirty(
        activeSessionDetail.id,
        prompt,
        promptRich,
        settings,
        nextTemplateName,
        selectedThemeName,
        chatMode
      )
      const shouldClearPendingSave = shouldClearPendingSessionSave(
        activeSessionDetail.payload,
        nextPayload,
        isDirtyNext
      )
      setIsDirty(!shouldClearPendingSave)
      if (shouldClearPendingSave) {
        clearPendingSave(activeSessionDetail.id, nextPayload)
        return
      }
      scheduleSave(activeSessionDetail.id, nextPayload)
    },
    [
      activeSessionDetail,
      chatMode,
      clearPendingSave,
      computeDirty,
      resolveSessionPromptDraft,
      readDraft,
      scheduleSave,
      settings,
      selectedThemeName
    ]
  )

  const handleThemeChange = React.useCallback(
    (nextThemeName: string | null) => {
      setSelectedThemeName(nextThemeName)
      if (!activeSessionDetail) return
      const { prompt, promptRich } = resolveSessionPromptDraft(
        activeSessionDetail.id,
        activeSessionDetail.payload
      )
      const nextPayload = mergePendingPayloadIntoSession(
        activeSessionDetail.payload,
        readDraft(activeSessionDetail.id)?.payload,
        prompt,
        settings,
        selectedTemplateName,
        nextThemeName,
        chatMode,
        { promptRich }
      )
      const isDirtyNext = computeDirty(
        activeSessionDetail.id,
        prompt,
        promptRich,
        settings,
        selectedTemplateName,
        nextThemeName,
        chatMode
      )
      const shouldClearPendingSave = shouldClearPendingSessionSave(
        activeSessionDetail.payload,
        nextPayload,
        isDirtyNext
      )
      setIsDirty(!shouldClearPendingSave)
      if (shouldClearPendingSave) {
        clearPendingSave(activeSessionDetail.id, nextPayload)
        return
      }
      scheduleSave(activeSessionDetail.id, nextPayload)
    },
    [
      activeSessionDetail,
      chatMode,
      clearPendingSave,
      computeDirty,
      resolveSessionPromptDraft,
      readDraft,
      scheduleSave,
      selectedTemplateName,
      settings
    ]
  )

  const handleChatModeChange = React.useCallback(
    (nextChatMode: boolean) => {
      setChatMode(nextChatMode)
      if (!activeSessionDetail) return
      const { prompt, promptRich } = resolveSessionPromptDraft(
        activeSessionDetail.id,
        activeSessionDetail.payload
      )
      const nextPayload = mergePendingPayloadIntoSession(
        activeSessionDetail.payload,
        readDraft(activeSessionDetail.id)?.payload,
        prompt,
        settings,
        selectedTemplateName,
        selectedThemeName,
        nextChatMode,
        { promptRich }
      )
      const isDirtyNext = computeDirty(
        activeSessionDetail.id,
        prompt,
        promptRich,
        settings,
        selectedTemplateName,
        selectedThemeName,
        nextChatMode
      )
      const shouldClearPendingSave = shouldClearPendingSessionSave(
        activeSessionDetail.payload,
        nextPayload,
        isDirtyNext
      )
      setIsDirty(!shouldClearPendingSave)
      if (shouldClearPendingSave) {
        clearPendingSave(activeSessionDetail.id, nextPayload)
        return
      }
      scheduleSave(activeSessionDetail.id, nextPayload)
    },
    [
      activeSessionDetail,
      clearPendingSave,
      computeDirty,
      resolveSessionPromptDraft,
      readDraft,
      scheduleSave,
      selectedTemplateName,
      selectedThemeName,
      settings
    ]
  )

  return {
    // queries
    sessions,
    sessionsLoading,
    sessionsFetching,
    sessionsError,
    activeSessionDetail,
    activeSessionLoading,
    activeSessionError,
    activeSession,
    sortedSessions,
    // state
    createModalOpen, setCreateModalOpen,
    newSessionName, setNewSessionName,
    renameModalOpen, setRenameModalOpen,
    renameSessionName, setRenameSessionName,
    renameTarget, setRenameTarget,
    isDirty: isDirty || Boolean(activeDraft), setIsDirty,
    lastSavedAt, setLastSavedAt,
    editorText, setEditorText,
    settings, setSettings,
    stopStringsInput, setStopStringsInput,
    bannedTokensInput, setBannedTokensInput,
    drySequenceBreakersInput, setDrySequenceBreakersInput,
    logitBiasInput, setLogitBiasInput,
    logitBiasError, setLogitBiasError,
    logitBiasTokenInput, setLogitBiasTokenInput,
    logitBiasValueInput, setLogitBiasValueInput,
    selectedTemplateName, setSelectedTemplateName,
    selectedThemeName, setSelectedThemeName,
    chatMode, setChatMode,
    // mutations
    createSessionMutation,
    renameSessionMutation,
    deleteSessionMutation,
    cloneSessionMutation,
    saveSessionMutation,
    sessionSaveError: failedDraft?.error && {
      conflict: failedDraft.error === "conflict",
      sessionId: failedSessionId,
      sessionName: sessions.find((session) => session.id === failedSessionId)?.name ?? failedSessionId
    },
    retrySessionSave,
    hasPendingSessionSaves: Boolean(sessionDrafts && Object.keys(sessionDrafts).length),
    // refs
    savingSessionIdRef,
    sessionVersionRef,
    sessionSchemaVersionRef,
    // callbacks
    refreshSessionData,
    handleVersionConflict,
    handleSelectSession,
    openRenameModal,
    applyPromptValue,
    handleSettingsChange,
    updateSetting,
    handleTemplateChange,
    handleThemeChange,
    handleChatModeChange,
    applySessionPayloadPatch,
    scheduleSave,
    clearPendingSave,
    computeDirty,
    flushNextSave,
    // derived
    canCreateSession,
    canRenameSession
  }
}
