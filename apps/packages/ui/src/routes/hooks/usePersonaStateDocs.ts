import React from "react"
import { useBlocker, UNSAFE_DataRouterContext } from "react-router-dom"
import { useTranslation } from "react-i18next"

import { tldwClient } from "@/services/tldw/TldwApiClient"

import type {
  PersonaStateDocsResponse,
  PersonaStateHistoryEntry,
  PersonaStateHistoryResponse,
  UnsavedStateDiscardReason,
} from "../personaTypes"
import {
  _historyEntrySortEpoch,
  PERSONA_STATE_EDITOR_EXPANDED_PREF_KEY,
  PERSONA_STATE_HISTORY_ORDER_PREF_KEY,
  _readBoolPreference,
  _readHistoryOrderPreference,
  _confirmWithBrowserPrompt,
} from "../personaTypes"

// ── Types ──

export interface UsePersonaStateDocsDeps {
  /** Returns the effective persona id for state operations. */
  getTargetPersonaId: (override?: string) => string | null
  /** Append a notice to the live log. */
  appendLog: (kind: "user" | "assistant" | "tool" | "notice", text: string) => void
  /** Set the route-level error banner. */
  setError: React.Dispatch<React.SetStateAction<string | null>>
}

export interface UsePersonaStateDocsReturn {
  // ── Editor values ──
  soulMd: string
  setSoulMd: React.Dispatch<React.SetStateAction<string>>
  identityMd: string
  setIdentityMd: React.Dispatch<React.SetStateAction<string>>
  heartbeatMd: string
  setHeartbeatMd: React.Dispatch<React.SetStateAction<string>>
  savedSoulMd: string
  savedIdentityMd: string
  savedHeartbeatMd: string
  stateLastModified: string | null

  // ── Loading / saving flags ──
  personaStateLoading: boolean
  personaStateSaving: boolean
  personaStateHistoryLoading: boolean
  personaStateHistoryLoaded: boolean

  // ── History ──
  personaStateHistory: PersonaStateHistoryEntry[]
  setPersonaStateHistory: React.Dispatch<React.SetStateAction<PersonaStateHistoryEntry[]>>
  setPersonaStateHistoryLoaded: React.Dispatch<React.SetStateAction<boolean>>
  orderedPersonaStateHistory: PersonaStateHistoryEntry[]
  personaStateHistoryOrder: "newest" | "oldest"
  setPersonaStateHistoryOrder: React.Dispatch<React.SetStateAction<"newest" | "oldest">>
  restoringStateEntryId: string | null
  archivingStateEntryId: string | null

  // ── Editor expansion ──
  personaStateEditorExpanded: boolean
  setPersonaStateEditorExpanded: React.Dispatch<React.SetStateAction<boolean>>

  // ── Derived ──
  hasUnsavedPersonaStateChanges: boolean
  stateDirtyLabel: string
  stateEditorToggleLabel: string

  // ── Actions ──
  applyPersonaStatePayload: (payload: PersonaStateDocsResponse) => void
  loadPersonaStateDocs: (personaIdOverride?: string, options?: { silent?: boolean }) => Promise<boolean>
  loadPersonaStateHistory: (personaIdOverride?: string) => Promise<boolean>
  savePersonaStateDocs: () => Promise<boolean | undefined>
  restorePersonaStateHistoryEntry: (entryId: string) => Promise<boolean>
  archivePersonaStateHistoryEntry: (entryId: string) => Promise<boolean>
  revertPersonaStateDraft: () => void
  confirmDiscardUnsavedStateDrafts: (reason?: UnsavedStateDiscardReason) => boolean
}

// ── Idle route-blocker sentinel ──

const IDLE_ROUTE_BLOCKER: ReturnType<typeof useBlocker> = {
  state: "unblocked",
  proceed: undefined,
  reset: undefined,
} as ReturnType<typeof useBlocker>

const useCompatibleRouteBlocker = (
  when: boolean
): ReturnType<typeof useBlocker> => {
  const dataRouterContext = React.useContext(UNSAFE_DataRouterContext)
  if (!dataRouterContext) return IDLE_ROUTE_BLOCKER
  return useBlocker(when)
}

type StateDraft = { soulMd: string; identityMd: string; heartbeatMd: string }
type StateOperation = "load" | "history" | "save" | "restore" | "archive"
type StateRequests = {
  personaId: string | null
  pending: Partial<Record<StateOperation, AbortController>>
  latestDocument?: AbortController
}

// ── Hook ──

export function usePersonaStateDocs(
  deps: UsePersonaStateDocsDeps
): UsePersonaStateDocsReturn {
  const { getTargetPersonaId, appendLog, setError } = deps
  const { t } = useTranslation(["sidepanel", "common"])

  // ── Editor state ──
  const [soulMd, setSoulMd] = React.useState("")
  const [identityMd, setIdentityMd] = React.useState("")
  const [heartbeatMd, setHeartbeatMd] = React.useState("")
  const [savedSoulMd, setSavedSoulMd] = React.useState("")
  const [savedIdentityMd, setSavedIdentityMd] = React.useState("")
  const [savedHeartbeatMd, setSavedHeartbeatMd] = React.useState("")
  const [stateLastModified, setStateLastModified] = React.useState<string | null>(null)

  const draft = { soulMd, identityMd, heartbeatMd }
  const saved = { soulMd: savedSoulMd, identityMd: savedIdentityMd, heartbeatMd: savedHeartbeatMd }
  const editorRef = React.useRef({ draft, saved })
  editorRef.current = { draft, saved }
  const selectedPersonaId = getTargetPersonaId()
  const requestsRef = React.useRef<StateRequests | null>(null)

  // ── Loading / saving flags ──
  const [personaStateLoading, setPersonaStateLoading] = React.useState(false)
  const [personaStateSaving, setPersonaStateSaving] = React.useState(false)
  const [personaStateHistoryLoading, setPersonaStateHistoryLoading] = React.useState(false)
  const [personaStateHistoryLoaded, publishHistoryLoaded] = React.useState(false)
  const historyLoadedRef = React.useRef(false)
  const setPersonaStateHistoryLoaded = React.useCallback((update: React.SetStateAction<boolean>) => {
    // A save can settle before React renders a successful history load.
    const loaded = typeof update === "function" ? update(historyLoadedRef.current) : update
    historyLoadedRef.current = loaded
    publishHistoryLoaded(loaded)
  }, [])

  // ── History ──
  const [personaStateHistory, setPersonaStateHistory] = React.useState<
    PersonaStateHistoryEntry[]
  >([])
  const [personaStateHistoryOrder, setPersonaStateHistoryOrder] =
    React.useState<"newest" | "oldest">(_readHistoryOrderPreference)
  const [restoringStateEntryId, setRestoringStateEntryId] = React.useState<string | null>(null)
  const [archivingStateEntryId, setArchivingStateEntryId] = React.useState<string | null>(null)

  // ── Editor expansion ──
  const [personaStateEditorExpanded, setPersonaStateEditorExpanded] =
    React.useState(() =>
      _readBoolPreference(PERSONA_STATE_EDITOR_EXPANDED_PREF_KEY, true)
    )

  // ── Derived ──
  const hasUnsavedPersonaStateChanges =
    soulMd !== savedSoulMd ||
    identityMd !== savedIdentityMd ||
    heartbeatMd !== savedHeartbeatMd

  const stateDirtyLabel = hasUnsavedPersonaStateChanges
    ? t("sidepanel:persona.stateDirty", "unsaved")
    : t("sidepanel:persona.stateSaved", "saved")
  const stateEditorToggleLabel = personaStateEditorExpanded
    ? t("sidepanel:persona.stateEditorHide", "Hide editor")
    : t("sidepanel:persona.stateEditorShow", "Show editor")

  const orderedPersonaStateHistory = React.useMemo(() => {
    const sorted = [...personaStateHistory].sort(
      (left, right) => _historyEntrySortEpoch(left) - _historyEntrySortEpoch(right)
    )
    if (personaStateHistoryOrder === "newest") {
      sorted.reverse()
    }
    return sorted
  }, [personaStateHistory, personaStateHistoryOrder])

  // ── Unsaved-changes prompt ──

  const getUnsavedStateDiscardPrompt = React.useCallback(
    (reason: UnsavedStateDiscardReason): string => {
      switch (reason) {
        case "connect":
          return t(
            "sidepanel:persona.unsavedStateDiscardPromptConnect",
            "You have unsaved state-doc changes. Connect and discard local drafts?"
          )
        case "disconnect":
          return t(
            "sidepanel:persona.unsavedStateDiscardPromptDisconnect",
            "You have unsaved state-doc changes. Disconnect and discard local drafts?"
          )
        case "reload_state":
          return t(
            "sidepanel:persona.unsavedStateDiscardPromptReloadState",
            "You have unsaved state-doc changes. Load state and discard local drafts?"
          )
        case "persona_switch":
          return t(
            "sidepanel:persona.unsavedStateDiscardPromptPersonaSwitch",
            "You have unsaved state-doc changes. Switch persona and discard local drafts?"
          )
        case "session_switch":
          return t(
            "sidepanel:persona.unsavedStateDiscardPromptSessionSwitch",
            "You have unsaved state-doc changes. Switch session and discard local drafts?"
          )
        case "restore_state":
          return t(
            "sidepanel:persona.unsavedStateDiscardPromptRestoreState",
            "You have unsaved state-doc changes. Restore this state version and discard local drafts?"
          )
        case "archive_state":
          return t(
            "sidepanel:persona.unsavedStateDiscardPromptArchiveState",
            "You have unsaved state-doc changes. Archive this state version and discard local drafts?"
          )
        case "route_transition":
          return t(
            "sidepanel:persona.unsavedStateDiscardPromptRouteTransition",
            "You have unsaved state-doc changes. Leave this page and discard local drafts?"
          )
        case "before_unload":
          return t(
            "sidepanel:persona.unsavedStateBeforeUnloadPrompt",
            "You have unsaved state-doc changes. Leave this page without saving?"
          )
        case "generic":
        default:
          return t(
            "sidepanel:persona.unsavedStateDiscardPrompt",
            "You have unsaved state-doc changes. Discard local drafts?"
          )
      }
    },
    [t]
  )

  const confirmDiscardUnsavedStateDrafts = React.useCallback(
    (reason: UnsavedStateDiscardReason = "generic"): boolean => {
      if (
        soulMd === savedSoulMd &&
        identityMd === savedIdentityMd &&
        heartbeatMd === savedHeartbeatMd
      ) {
        return true
      }
      return _confirmWithBrowserPrompt(getUnsavedStateDiscardPrompt(reason))
    },
    [
      getUnsavedStateDiscardPrompt,
      heartbeatMd,
      identityMd,
      savedHeartbeatMd,
      savedIdentityMd,
      savedSoulMd,
      soulMd,
    ]
  )

  // ── Apply payload ──

  const applyPersonaStatePayload = React.useCallback(
    (payload: PersonaStateDocsResponse, original?: StateDraft) => {
      const nextSoulMd = String(payload?.soul_md ?? "")
      const nextIdentityMd = String(payload?.identity_md ?? "")
      const nextHeartbeatMd = String(payload?.heartbeat_md ?? "")
      // Accept server normalization for each unchanged field and keep typing that came later.
      setSoulMd(current => !original || current === original.soulMd ? nextSoulMd : current)
      setIdentityMd(current => !original || current === original.identityMd ? nextIdentityMd : current)
      setHeartbeatMd(current => !original || current === original.heartbeatMd ? nextHeartbeatMd : current)
      setSavedSoulMd(nextSoulMd)
      setSavedIdentityMd(nextIdentityMd)
      setSavedHeartbeatMd(nextHeartbeatMd)
      setStateLastModified(
        payload?.last_modified ? String(payload.last_modified) : null
      )
    },
    []
  )

  React.useLayoutEffect(() => {
    const owner: StateRequests = { personaId: selectedPersonaId, pending: {} }
    requestsRef.current = owner
    applyPersonaStatePayload({})
    setPersonaStateHistory([])
    setPersonaStateHistoryLoaded(false)
    setPersonaStateLoading(false)
    setPersonaStateHistoryLoading(false)
    setPersonaStateSaving(false)
    setRestoringStateEntryId(null)
    setArchivingStateEntryId(null)
    return () => {
      requestsRef.current = null
      for (const controller of Object.values(owner.pending)) controller.abort()
    }
  }, [applyPersonaStatePayload, selectedPersonaId, setPersonaStateHistoryLoaded])

  const startRequest = React.useCallback((personaId: string, kind: StateOperation) => {
    const owner = requestsRef.current
    if (!owner || owner.personaId !== personaId) return null
    // The server replaces these documents as one write. Let one mutation settle before another begins.
    if (kind !== "history" && (owner.pending.save || owner.pending.restore || owner.pending.archive)) return null
    const controller = new AbortController()
    if (kind === "history") {
      owner.pending.history?.abort()
    } else {
      owner.pending.load?.abort()
      owner.latestDocument = controller
    }
    owner.pending[kind] = controller
    const ownsOperation = () => requestsRef.current === owner && owner.pending[kind] === controller
    return {
      signal: controller.signal,
      current: () => ownsOperation() && (kind === "history" || owner.latestDocument === controller),
      finish: () => {
        if (!ownsOperation()) return false
        delete owner.pending[kind]
        return true
      },
    }
  }, [])

  // ── Load ──

  const loadPersonaStateDocs = React.useCallback(
    async (personaIdOverride?: string, options?: { silent?: boolean }) => {
      const personaId = getTargetPersonaId(personaIdOverride)
      if (!personaId) return false
      const silent = options?.silent === true
      if (!silent && !confirmDiscardUnsavedStateDrafts("reload_state")) {
        return false
      }
      const request = startRequest(personaId, "load")
      if (!request) return false
      const original = silent ? editorRef.current.saved : editorRef.current.draft
      setPersonaStateLoading(true)
      if (!silent) {
        setError(null)
      }
      try {
        const stateResp = await tldwClient.fetchWithAuth(
          `/api/v1/persona/profiles/${encodeURIComponent(personaId)}/state` as any,
          { method: "GET", signal: request.signal }
        )
        if (!stateResp.ok) {
          if (!silent) {
            throw new Error(stateResp.error || "Failed to load persona state docs")
          }
          return false
        }
        const statePayload = (await stateResp.json()) as PersonaStateDocsResponse
        if (!request.current()) return false
        applyPersonaStatePayload(statePayload, original)
        return true
      } catch (err: any) {
        if (request.current() && !silent) {
          setError(String(err?.message || "Failed to load persona state docs"))
        }
        return false
      } finally {
        if (request.finish()) setPersonaStateLoading(false)
      }
    },
    [applyPersonaStatePayload, confirmDiscardUnsavedStateDrafts, getTargetPersonaId, setError, startRequest]
  )

  // ── Load history ──

  const loadPersonaStateHistory = React.useCallback(
    async (personaIdOverride?: string) => {
      const personaId = getTargetPersonaId(personaIdOverride)
      if (!personaId) return false
      const request = startRequest(personaId, "history")
      if (!request) return false
      setPersonaStateHistoryLoading(true)
      setError(null)
      try {
        const historyResp = await tldwClient.fetchWithAuth(
          `/api/v1/persona/profiles/${encodeURIComponent(personaId)}/state/history?include_archived=true&limit=30` as any,
          { method: "GET", signal: request.signal }
        )
        if (!historyResp.ok) {
          throw new Error(historyResp.error || "Failed to load persona state history")
        }
        const historyPayload = (await historyResp.json()) as PersonaStateHistoryResponse
        if (!request.current()) return false
        const entries = Array.isArray(historyPayload?.entries)
          ? historyPayload.entries
          : []
        setPersonaStateHistory(entries)
        setPersonaStateHistoryLoaded(true)
        return true
      } catch (err: any) {
        if (request.current()) setError(String(err?.message || "Failed to load persona state history"))
        return false
      } finally {
        if (request.finish()) setPersonaStateHistoryLoading(false)
      }
    },
    [getTargetPersonaId, setError, setPersonaStateHistoryLoaded, startRequest]
  )

  // ── Save ──

  const savePersonaStateDocs = React.useCallback(async () => {
    const personaId = getTargetPersonaId()
    if (!personaId || personaStateSaving) return
    if (
      soulMd === savedSoulMd &&
      identityMd === savedIdentityMd &&
      heartbeatMd === savedHeartbeatMd
    ) {
      return true
    }
    const request = startRequest(personaId, "save")
    if (!request) return false
    const original = { soulMd, identityMd, heartbeatMd }
    setPersonaStateSaving(true)
    setError(null)
    try {
      const toNullable = (value: string): string | null =>
        String(value || "").trim().length > 0 ? value : null
      const saveResp = await tldwClient.fetchWithAuth(
        `/api/v1/persona/profiles/${encodeURIComponent(personaId)}/state` as any,
        {
          method: "PUT",
          signal: request.signal,
          body: {
            soul_md: toNullable(soulMd),
            identity_md: toNullable(identityMd),
            heartbeat_md: toNullable(heartbeatMd),
          },
        }
      )
      if (!saveResp.ok) {
        throw new Error(saveResp.error || "Failed to save persona state docs")
      }
      const savePayload = (await saveResp.json()) as PersonaStateDocsResponse
      if (!request.current()) return false
      applyPersonaStatePayload(savePayload, original)
      if (historyLoadedRef.current || requestsRef.current?.pending.history) {
        void loadPersonaStateHistory(personaId)
      }
      appendLog("notice", "Saved persona state docs")
      return true
    } catch (err: any) {
      if (request.current()) setError(String(err?.message || "Failed to save persona state docs"))
      return false
    } finally {
      if (request.finish()) setPersonaStateSaving(false)
    }
  }, [
    appendLog,
    applyPersonaStatePayload,
    heartbeatMd,
    identityMd,
    getTargetPersonaId,
    loadPersonaStateHistory,
    personaStateSaving,
    savedHeartbeatMd,
    savedIdentityMd,
    savedSoulMd,
    setError,
    soulMd,
    startRequest,
  ])

  // ── Restore or archive a history entry ──

  const changeHistoryEntry = React.useCallback(
    async (kind: "restore" | "archive", entryId: string) => {
      const personaId = getTargetPersonaId()
      const trimmedEntryId = String(entryId || "").trim()
      if (!personaId || !trimmedEntryId || personaStateSaving || restoringStateEntryId || archivingStateEntryId) return false
      if (!confirmDiscardUnsavedStateDrafts(kind === "restore" ? "restore_state" : "archive_state")) return false
      if (kind === "archive" && !_confirmWithBrowserPrompt(t(
        "sidepanel:persona.stateArchiveConfirm",
        "Archive this active state version? This removes it from current Persona state without deleting history."
      ))) return false

      const request = startRequest(personaId, kind)
      if (!request) return false
      const original = editorRef.current.draft
      const setPendingEntry = kind === "restore" ? setRestoringStateEntryId : setArchivingStateEntryId
      const failure = `Failed to ${kind} persona state version`
      setPendingEntry(trimmedEntryId)
      setError(null)
      try {
        const reply = await tldwClient.fetchWithAuth(
          `/api/v1/persona/profiles/${encodeURIComponent(personaId)}/state/${kind}` as any,
          { method: "POST", signal: request.signal, body: { entry_id: trimmedEntryId } }
        )
        if (!reply.ok) throw new Error(reply.error || failure)
        const payload = (await reply.json()) as PersonaStateDocsResponse
        if (!request.current()) return false
        applyPersonaStatePayload(payload, original)
        await loadPersonaStateHistory(personaId)
        if (!request.current()) return false
        appendLog("notice", kind === "restore" ? "Restored persona state version" : "Archived persona state version")
        return true
      } catch (err: any) {
        if (request.current()) setError(String(err?.message || failure))
        return false
      } finally {
        if (request.finish()) setPendingEntry(null)
      }
    },
    [
      appendLog, applyPersonaStatePayload, archivingStateEntryId, confirmDiscardUnsavedStateDrafts,
      getTargetPersonaId, loadPersonaStateHistory, personaStateSaving, restoringStateEntryId, setError,
      startRequest, t,
    ]
  )
  const restorePersonaStateHistoryEntry = React.useCallback(
    (entryId: string) => changeHistoryEntry("restore", entryId), [changeHistoryEntry]
  )
  const archivePersonaStateHistoryEntry = React.useCallback(
    (entryId: string) => changeHistoryEntry("archive", entryId), [changeHistoryEntry]
  )

  // ── Revert ──

  const revertPersonaStateDraft = React.useCallback(() => {
    setSoulMd(savedSoulMd)
    setIdentityMd(savedIdentityMd)
    setHeartbeatMd(savedHeartbeatMd)
  }, [savedHeartbeatMd, savedIdentityMd, savedSoulMd])

  // ── Route blocker ──

  const routeNavigationBlocker = useCompatibleRouteBlocker(
    hasUnsavedPersonaStateChanges
  )
  const routeNavigationBlockerRef = React.useRef(routeNavigationBlocker)
  const routeProceedTimerRef = React.useRef<number | null>(null)
  routeNavigationBlockerRef.current = routeNavigationBlocker

  const cancelRouteProceed = React.useCallback(() => {
    if (routeProceedTimerRef.current !== null) {
      window.clearTimeout(routeProceedTimerRef.current)
      routeProceedTimerRef.current = null
    }
  }, [])

  React.useEffect(() => {
    cancelRouteProceed()
    if (routeNavigationBlocker.state !== "blocked") return
    if (!confirmDiscardUnsavedStateDrafts("route_transition")) {
      try {
        routeNavigationBlocker.reset?.()
      } catch {
        // A stale router blocker is already safely unblocked.
      }
      return
    }
    const ownedBlocker = routeNavigationBlocker
    const timer = window.setTimeout(() => {
      if (routeProceedTimerRef.current !== timer) return
      routeProceedTimerRef.current = null
      if (
        routeNavigationBlockerRef.current !== ownedBlocker ||
        routeNavigationBlockerRef.current.state !== "blocked"
      ) return
      try {
        ownedBlocker.proceed?.()
      } catch {
        // Cleanup or a newer navigation already retired this blocker.
      }
    }, 0)
    routeProceedTimerRef.current = timer
    return cancelRouteProceed
  }, [cancelRouteProceed, confirmDiscardUnsavedStateDrafts, routeNavigationBlocker])

  React.useEffect(() => () => {
    cancelRouteProceed()
    const current = routeNavigationBlockerRef.current
    if (current.state === "blocked") {
      try {
        current.reset?.()
      } catch {
        // The owning router may already be disposed.
      }
    }
  }, [cancelRouteProceed])

  // ── beforeunload guard ──

  React.useEffect(() => {
    if (typeof window === "undefined" || !hasUnsavedPersonaStateChanges) return
    const promptMessage = getUnsavedStateDiscardPrompt("before_unload")
    const handleBeforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault()
      event.returnValue = promptMessage
      return promptMessage
    }
    window.addEventListener("beforeunload", handleBeforeUnload)
    return () => {
      window.removeEventListener("beforeunload", handleBeforeUnload)
    }
  }, [getUnsavedStateDiscardPrompt, hasUnsavedPersonaStateChanges])

  // ── Persist preferences ──

  React.useEffect(() => {
    if (typeof window === "undefined") return
    try {
      window.localStorage.setItem(
        PERSONA_STATE_EDITOR_EXPANDED_PREF_KEY,
        personaStateEditorExpanded ? "true" : "false"
      )
    } catch {
      // ignore storage access errors
    }
  }, [personaStateEditorExpanded])

  React.useEffect(() => {
    if (typeof window === "undefined") return
    try {
      window.localStorage.setItem(
        PERSONA_STATE_HISTORY_ORDER_PREF_KEY,
        personaStateHistoryOrder
      )
    } catch {
      // ignore storage access errors
    }
  }, [personaStateHistoryOrder])

  return {
    soulMd,
    setSoulMd,
    identityMd,
    setIdentityMd,
    heartbeatMd,
    setHeartbeatMd,
    savedSoulMd,
    savedIdentityMd,
    savedHeartbeatMd,
    stateLastModified,
    personaStateLoading,
    personaStateSaving,
    personaStateHistoryLoading,
    personaStateHistoryLoaded,
    personaStateHistory,
    setPersonaStateHistory,
    setPersonaStateHistoryLoaded,
    orderedPersonaStateHistory,
    personaStateHistoryOrder,
    setPersonaStateHistoryOrder,
    restoringStateEntryId,
    archivingStateEntryId,
    personaStateEditorExpanded,
    setPersonaStateEditorExpanded,
    hasUnsavedPersonaStateChanges,
    stateDirtyLabel,
    stateEditorToggleLabel,
    applyPersonaStatePayload,
    loadPersonaStateDocs,
    loadPersonaStateHistory,
    savePersonaStateDocs,
    restorePersonaStateHistoryEntry,
    archivePersonaStateHistoryEntry,
    revertPersonaStateDraft,
    confirmDiscardUnsavedStateDrafts,
  }
}
