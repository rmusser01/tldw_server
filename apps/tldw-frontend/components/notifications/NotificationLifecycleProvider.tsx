import React from "react"
import { Storage } from "@plasmohq/storage"
import { useConnectionState } from "@/hooks/useConnectionState"
import { ConnectionPhase } from "@/types/connection"

import {
  buildNotificationScopeKey,
  classifyNotificationError,
  reduceNotificationLifecycle,
  type NotificationLifecycleState
} from "@/services/notification-lifecycle"
import {
  getApiBearer,
  getApiKey,
  getEffectiveStoredTldwConfig,
  getSessionAccessToken
} from "@web/lib/authStorage"
import {
  REFRESH_ROTATION_KEY,
  REFRESH_SESSION_INVALIDATION_PREFIX
} from "@/services/tldw/single-user-credential"
import { getApiBaseUrl } from "@web/lib/api"
import {
  AUTH_CREDENTIALS_CHANGED_EVENT,
  type AuthCredentialsChangedDetail
} from "@web/lib/auth-events"
import {
  getUnreadCount,
  listNotifications,
  subscribeNotificationsStream,
  type NotificationStreamEvent
} from "@web/lib/api/notifications"

type ExposedNotificationState = Exclude<NotificationLifecycleState, "idle">
const MAX_BUFFERED_EVENTS = 256

export type SequencedNotificationEvent = {
  sequence: number
  event: NotificationStreamEvent
}

export type NotificationLifecycleContextValue = {
  connectionVerified: boolean
  scopeKey: string
  lifecycleEpoch: number
  state: ExposedNotificationState
  unreadCount: number
  updatedAt: number
  latestEvent: NotificationStreamEvent | null
  eventSequence: number
  events: SequencedNotificationEvent[]
  mutationError: unknown | null
  captureAuthority: () => () => boolean
  refreshUnreadCount: (optimisticDecrement?: boolean) => Promise<void>
  tryAgain: () => Promise<void>
  refreshPermissions: () => Promise<void>
  reportRequestError: (error: unknown) => void
  reportMutationError: (error: unknown) => void
}

type NotificationRuntimeSnapshot = Omit<
  NotificationLifecycleContextValue,
  "connectionVerified" | "captureAuthority" | "refreshUnreadCount" | "tryAgain" | "refreshPermissions" | "reportRequestError" | "reportMutationError"
>

type NotificationLifecycleProviderProps = {
  children: React.ReactNode
  enabled?: boolean
  pollIntervalMs?: number
  scopeKey?: string
}

const DEFAULT_POLL_INTERVAL_MS = 30_000
const NotificationLifecycleContext =
  React.createContext<NotificationLifecycleContextValue | null>(null)

const initialSnapshot = (scopeKey: string, lifecycleEpoch: number): NotificationRuntimeSnapshot => ({
  scopeKey,
  lifecycleEpoch,
  state: "connecting",
  unreadCount: 0,
  updatedAt: Date.now(),
  latestEvent: null,
  eventSequence: 0,
  events: [],
  mutationError: null
})

const notificationCursor = (event: NotificationStreamEvent): number => {
  const payload = event.payload as Record<string, unknown> | null
  const id = Number(event.id ?? payload?.notification_id ?? payload?.to_event_id ??
    payload?.latest_event_id ?? payload?.event_id ?? payload?.id)
  return Number.isSafeInteger(id) && id > 0 ? id : 0
}

// The stream sends an `event: heartbeat` on open and a `{"heartbeat": true}`
// data frame every 10 s. Neither is a notification; buffering one would change
// the context value and re-render every consumer.
const isHeartbeat = (event: NotificationStreamEvent): boolean =>
  event.event === "heartbeat" ||
  (event.event === "message" &&
    typeof event.payload === "object" && event.payload !== null &&
    (event.payload as Record<string, unknown>).heartbeat === true)

const readStoredOrgId = (): string | number | null => {
  const config = getEffectiveStoredTldwConfig()
  return typeof config?.orgId === "string" || typeof config?.orgId === "number"
    ? config.orgId
    : null
}

export const buildWebNotificationScopeKey = (): string => {
  const jwt = getSessionAccessToken()
  const bearer = jwt || getApiBearer()
  const apiKey = getApiKey()
  return buildNotificationScopeKey({
    serverUrl: getEffectiveStoredTldwConfig()?.serverUrl || getApiBaseUrl(),
    authMode: bearer ? "multi-user" : "single-user",
    orgId: readStoredOrgId(),
    userId: null,
    accessToken: bearer,
    apiKey
  })
}

const hasMissingConfiguredAuth = (): boolean => {
  const config = getEffectiveStoredTldwConfig()
  if (config?.authSource === "cookie-session") return false
  return (config?.authMode === "multi-user" && !getApiBearer()) ||
    (config?.authMode === "single-user" && !getApiKey())
}

export const useOptionalNotificationLifecycle = (): NotificationLifecycleContextValue | null =>
  React.useContext(NotificationLifecycleContext)

export const useNotificationLifecycle = (): NotificationLifecycleContextValue => {
  const value = useOptionalNotificationLifecycle()
  if (!value) {
    throw new Error("useNotificationLifecycle must be used within NotificationLifecycleProvider")
  }
  return value
}

export function NotificationLifecycleProvider({
  children,
  enabled = true,
  pollIntervalMs = DEFAULT_POLL_INTERVAL_MS,
  scopeKey: suppliedScopeKey
}: NotificationLifecycleProviderProps) {
  const connection = useConnectionState()
  const connectionVerified = connection.isConnected &&
    connection.phase === ConnectionPhase.CONNECTED &&
    connection.mode !== "demo" && !connection.offlineBypass
  // WP-41: the stored-config read backing this projection runs on auth-scope
  // changes, not on every render.
  const [missingConfiguredAuth, setMissingConfiguredAuth] = React.useState(
    hasMissingConfiguredAuth
  )
  const syncMissingConfiguredAuth = React.useCallback(() => {
    setMissingConfiguredAuth((current) => {
      const next = hasMissingConfiguredAuth()
      return current === next ? current : next
    })
  }, [])
  const unverifiedState: ExposedNotificationState = connection.errorKind === "unreachable"
    ? "degraded"
    : "auth-required"
  const [liveScopeKey, setLiveScopeKey] = React.useState(() =>
    suppliedScopeKey ?? buildWebNotificationScopeKey()
  )
  const scopeKey = suppliedScopeKey ?? liveScopeKey
  const [snapshot, setSnapshot] = React.useState<NotificationRuntimeSnapshot>(() =>
    initialSnapshot(scopeKey, 0)
  )
  const lifecycleEpochRef = React.useRef(0)
  const generationRef = React.useRef(0)
  const authorityRevisionRef = React.useRef(0)
  const streamOpenRef = React.useRef(false)
  const unreadCurrentRef = React.useRef(false)
  const cursorCurrentRef = React.useRef(false)
  const terminalGenerationRef = React.useRef<number | null>(null)
  const terminalStateRef = React.useRef<"auth-required" | "unavailable" | null>(null)
  const unsubscribeRef = React.useRef<(() => void) | null>(null)
  const pollTimerRef = React.useRef<ReturnType<typeof setInterval> | null>(null)
  const requestAbortRef = React.useRef<AbortController | null>(null)
  const refreshUnreadRef = React.useRef<NotificationLifecycleContextValue["refreshUnreadCount"] | null>(null)
  const refreshUnreadCount = React.useCallback((optimisticDecrement = false) =>
    refreshUnreadRef.current?.(optimisticDecrement) ?? Promise.resolve(), [])
  const effectSetupSeenRef = React.useRef(false)
  const documentRetiredRef = React.useRef(false)
  // WP-41: built once per mount (a plain useRef argument would re-evaluate
  // the stored-config read on every render).
  const observedCredentialsRef = React.useRef<{
    bearer: string | null
    apiKey: string | null
    scope: string
  } | null>(null)
  if (observedCredentialsRef.current === null) {
    observedCredentialsRef.current = {
      bearer: getSessionAccessToken() || getApiBearer(),
      apiKey: getApiKey(),
      scope: buildWebNotificationScopeKey()
    }
  }
  const captureAuthority = React.useCallback(() => {
    const revision = authorityRevisionRef.current
    return () => authorityRevisionRef.current === revision
  }, [])

  const stopWork = React.useCallback(() => {
    streamOpenRef.current = false
    refreshUnreadRef.current = null
    requestAbortRef.current?.abort()
    requestAbortRef.current = null
    if (pollTimerRef.current !== null) {
      clearInterval(pollTimerRef.current)
      pollTimerRef.current = null
    }
    const unsubscribe = unsubscribeRef.current
    unsubscribeRef.current = null
    unsubscribe?.()
  }, [])

  const updateCurrent = React.useCallback(
    (
      generation: number,
      update: (current: NotificationRuntimeSnapshot) => NotificationRuntimeSnapshot
    ) => {
      if (generation !== generationRef.current) return
      setSnapshot((current) =>
        generation === generationRef.current && current.scopeKey === scopeKey ? update(current) : current
      )
    },
    [scopeKey]
  )

  const applyFailure = React.useCallback(
    (error: unknown, generation: number): "idle" | "retry" | "terminal" => {
      const classification = classifyNotificationError(error)
      if (classification.kind === "idle") return "idle"
      if (classification.kind === "retry") {
        updateCurrent(generation, (current) => ({
          ...current,
          state: reduceNotificationLifecycle(current.state, { type: "retry" }) as ExposedNotificationState,
          updatedAt: Date.now()
        }))
        return "retry"
      }

      terminalGenerationRef.current = generation
      stopWork()
      const action = classification.kind === "auth-required" ? "auth-required" : "unavailable"
      terminalStateRef.current = action
      updateCurrent(generation, (current) => ({
        ...current,
        state: reduceNotificationLifecycle(current.state, {
          type: action
        }) as ExposedNotificationState,
        updatedAt: Date.now()
      }))
      return "terminal"
    },
    [stopWork, updateCurrent]
  )

  const startWork = React.useCallback(async (): Promise<void> => {
    const generation = ++generationRef.current
    const lifecycleEpoch = ++lifecycleEpochRef.current
    stopWork()
    unreadCurrentRef.current = false
    cursorCurrentRef.current = false
    terminalGenerationRef.current = null
    terminalStateRef.current = null
    const missingCredentials = hasMissingConfiguredAuth()
    setSnapshot({
      ...initialSnapshot(scopeKey, lifecycleEpoch),
      ...(missingCredentials
        ? { state: "auth-required" as const }
        : !connectionVerified ? { state: unverifiedState } : {})
    })
    if (!enabled || !connectionVerified || missingCredentials || documentRetiredRef.current ||
      (typeof document !== "undefined" && document.visibilityState === "hidden")) return
    const requestAbort = new AbortController()
    requestAbortRef.current = requestAbort

    const isCurrent = () => generation === generationRef.current && !requestAbort.signal.aborted
    const canBeActive = () =>
      streamOpenRef.current && unreadCurrentRef.current && cursorCurrentRef.current

    // The interval is a degraded fallback. A healthy stream only reads the
    // unread total when notifications or the user's inbox actions change it.
    const startPolling = () => {
      if (pollTimerRef.current !== null) return
      if (terminalGenerationRef.current === generation) return
      pollTimerRef.current = setInterval(() => void pollNotificationState(), pollIntervalMs)
    }
    const stopPolling = () => {
      if (pollTimerRef.current === null) return
      clearInterval(pollTimerRef.current)
      pollTimerRef.current = null
    }

    let unreadRevision = 0
    let unreadRequest: Promise<void> | undefined
    // Set once a count read sent after the stream cursor was taken succeeds.
    // Any row that count missed has a later ID, so the stream replays it.
    let countFollowsCursor = false
    const readCurrentCount = async () => {
      try {
        while (isCurrent()) {
          const revision = unreadRevision
          const sentAfterCursor = cursorCurrentRef.current
          try {
            const result = await getUnreadCount({ signal: requestAbort.signal })
            if (!isCurrent()) return
            if (revision !== unreadRevision) continue
            unreadCurrentRef.current = true
            if (sentAfterCursor) countFollowsCursor = true
            const unreadCount = Math.max(0, Number(result?.unread_count) || 0)
            const active = canBeActive()
            updateCurrent(generation, (current) => {
              const state = active && current.state === "degraded"
                ? reduceNotificationLifecycle(current.state, { type: "open" }) as ExposedNotificationState
                : current.state
              if (current.unreadCount === unreadCount && current.state === state) return current
              return { ...current, state, unreadCount, updatedAt: Date.now() }
            })
            if (active) stopPolling()
          } catch (error) {
            if (!isCurrent()) return
            if (revision !== unreadRevision && classifyNotificationError(error).kind === "retry") continue
            unreadCurrentRef.current = false
            if (applyFailure(error, generation) === "retry") startPolling()
          }
          return
        }
      } finally {
        unreadRequest = undefined
      }
    }
    const readUnread = () => unreadRequest ??= readCurrentCount()
    const refreshUnread = (optimisticDecrement = false) => {
      if (optimisticDecrement) {
        updateCurrent(generation, (current) => ({
          ...current, unreadCount: Math.max(0, current.unreadCount - 1), updatedAt: Date.now()
        }))
      }
      unreadRevision += 1
      // Deliveries in the same burst share a count request. If they arrive
      // during a read, the revision forces a fresh snapshot before publishing.
      return Promise.resolve().then(readUnread)
    }
    refreshUnreadRef.current = refreshUnread

    const openStream = (cursor: number) => {
      if (!isCurrent() || terminalGenerationRef.current === generation || unsubscribeRef.current) {
        return
      }
      let lastNotificationId = cursor
      let hadStreamAttempt = false
      let awaitingOpeningHeartbeat = false
      const unsubscribe = subscribeNotificationsStream({
        after: cursor,
        onOpen: () => {
          if (!isCurrent()) return
          awaitingOpeningHeartbeat = hadStreamAttempt || !countFollowsCursor || !unreadCurrentRef.current
          hadStreamAttempt = true
          streamOpenRef.current = true
          updateCurrent(generation, (current) => ({
            ...current,
            state: canBeActive()
              ? (reduceNotificationLifecycle(current.state, {
                  type: "open"
                }) as ExposedNotificationState)
              : current.state,
            updatedAt: Date.now()
          }))
          // WP-41: once the stream delivers and the bootstrap reads are in,
          // the unread poll is redundant; it only runs while degraded.
          if (canBeActive()) stopPolling()
        },
        onError: (error) => {
          if (!isCurrent()) return
          hadStreamAttempt = true
          streamOpenRef.current = false
          const outcome = applyFailure(error, generation)
          // WP-41: a degraded stream falls back to the poll cadence again.
          if (outcome !== "terminal") startPolling()
        },
        onEvent: (event) => {
          if (!isCurrent()) return
          if (isHeartbeat(event)) {
            // The initial count already follows the replay cursor. Confirm
            // after a reconnect or a failed count, not on routine keepalives.
            if (event.event === "heartbeat" && awaitingOpeningHeartbeat) {
              awaitingOpeningHeartbeat = false
              void refreshUnread()
            }
            return
          }
          const notification = event.event === "notification"
          const changesUnread = notification || event.event === "notifications_coalesced" ||
            event.event === "reset_required"
          const id = changesUnread ? notificationCursor(event) : 0
          if (id && id <= lastNotificationId && event.event !== "reset_required") return
          lastNotificationId = Math.max(lastNotificationId, id)
          updateCurrent(generation, (current) => {
            const sequence = current.eventSequence + 1
            return {
              ...current,
              latestEvent: event,
              eventSequence: sequence,
              events: [...current.events, { sequence, event }].slice(-MAX_BUFFERED_EVENTS),
              unreadCount: current.unreadCount + (notification && id ? 1 : 0),
              updatedAt: Date.now()
            }
          })
          // Individual and coalesced deliveries can include already-read rows.
          // Only the unread endpoint supplies the account's exact total.
          if (changesUnread) void refreshUnread()
        }
      })
      if (!isCurrent() || terminalGenerationRef.current === generation) {
        unsubscribe()
        return
      }
      unsubscribeRef.current = unsubscribe
    }

    let pollInFlight = false
    const pollNotificationState = async () => {
      if (pollInFlight) return
      pollInFlight = true
      try {
        let nextCursor: number | undefined
        if (isCurrent() && !cursorCurrentRef.current) {
          try {
            const latest = await listNotifications({
              limit: 1,
              offset: 0,
              include_archived: false,
              signal: requestAbort.signal
            })
            if (!isCurrent()) return
            nextCursor = latest.items.reduce(
              (maximum, item) => Math.max(maximum, Number(item.id) || 0),
              0
            )
            cursorCurrentRef.current = true
          } catch (error) {
            if (!isCurrent()) return
            if (applyFailure(error, generation) === "terminal") return
          }
        }
        if (!isCurrent()) return
        // A count started before the cursor could miss notifications that
        // won't be replayed. Invalidate any such in-flight manual refresh.
        if (nextCursor !== undefined) await refreshUnread()
        else await readUnread()
        if (isCurrent() && nextCursor !== undefined) {
          openStream(nextCursor)
        }
      } finally {
        pollInFlight = false
      }
    }

    await pollNotificationState()
    if (isCurrent() && !canBeActive()) {
      // WP-41: the poll only starts when the stream is not yet (or no longer)
      // delivering; onOpen or the next successful read clears it.
      startPolling()
    }
  }, [applyFailure, connectionVerified, enabled, pollIntervalMs, scopeKey, stopWork, unverifiedState, updateCurrent])

  React.useEffect(() => {
    let cancelled = false
    if (effectSetupSeenRef.current) {
      void startWork()
    } else {
      effectSetupSeenRef.current = true
      queueMicrotask(() => {
        if (!cancelled) void startWork()
      })
    }
    return () => {
      cancelled = true
      generationRef.current += 1
      stopWork()
    }
  }, [startWork, stopWork])

  React.useEffect(() => {
    if (typeof document === "undefined") return
    const onVisibilityChanged = () => {
      if (document.visibilityState === "hidden") {
        // Invalidate continuations before aborting their reads and stream.
        generationRef.current += 1
        stopWork()
      } else if (!terminalStateRef.current) {
        void startWork()
      }
    }
    const onPageHide = () => {
      documentRetiredRef.current = true
      generationRef.current += 1
      stopWork()
    }
    const onPageShow = () => {
      if (!documentRetiredRef.current) return
      documentRetiredRef.current = false
      if (!terminalStateRef.current) void startWork()
    }
    document.addEventListener("visibilitychange", onVisibilityChanged)
    window.addEventListener("pagehide", onPageHide)
    window.addEventListener("pageshow", onPageShow)
    return () => {
      document.removeEventListener("visibilitychange", onVisibilityChanged)
      window.removeEventListener("pagehide", onPageHide)
      window.removeEventListener("pageshow", onPageShow)
    }
  }, [startWork, stopWork])

  React.useEffect(() => {
    if (typeof window === "undefined") return

    const stopForRemovedCredentials = () => {
      authorityRevisionRef.current += 1
      generationRef.current += 1
      stopWork()
      terminalGenerationRef.current = generationRef.current
      terminalStateRef.current = "auth-required"
      unreadCurrentRef.current = false
      cursorCurrentRef.current = false
      setSnapshot({
        ...initialSnapshot(scopeKey, ++lifecycleEpochRef.current),
        state: "auth-required"
      })
    }
    const resetForChangedScope = (): boolean => {
      if (suppliedScopeKey !== undefined) return false
      const nextScopeKey = buildWebNotificationScopeKey()
      if (nextScopeKey !== observedCredentialsRef.current.scope) {
        authorityRevisionRef.current += 1
        observedCredentialsRef.current.scope = nextScopeKey
      }
      // Replace pending scope changes even when storage returns to the rendered scope.
      setLiveScopeKey(nextScopeKey)
      if (nextScopeKey === scopeKey) return false
      generationRef.current += 1
      stopWork()
      terminalGenerationRef.current = null
      terminalStateRef.current = null
      unreadCurrentRef.current = false
      cursorCurrentRef.current = false
      setSnapshot(initialSnapshot(nextScopeKey, ++lifecycleEpochRef.current))
      return true
    }
    const onCredentialsChanged = (event: Event) => {
      syncMissingConfiguredAuth()
      const detail = (event as CustomEvent<AuthCredentialsChangedDetail>).detail
      if (detail?.authenticated) {
        if (resetForChangedScope()) return
        if (terminalStateRef.current === "unavailable") return
        void startWork()
      } else {
        stopForRemovedCredentials()
      }
    }
    const onStorage = (event: StorageEvent) => {
      syncMissingConfiguredAuth()
      if (
        event.key === "tldwConfig" || event.key === REFRESH_ROTATION_KEY ||
        event.key?.startsWith(REFRESH_SESSION_INVALIDATION_PREFIX)
      ) {
        onConfigUpdated()
        return
      }
      if (event.key !== "access_token") return
      const config = getEffectiveStoredTldwConfig()
      if (config?.authMode === "multi-user" || config?.authMode === "single-user") return
      if (event.newValue) {
        if (resetForChangedScope()) return
        if (terminalStateRef.current === "unavailable") return
        void startWork()
      } else {
        stopForRemovedCredentials()
      }
    }
    const onConfigUpdated = () => {
      syncMissingConfiguredAuth()
      const next = {
        bearer: getSessionAccessToken() || getApiBearer(),
        apiKey: getApiKey(),
        scope: buildWebNotificationScopeKey()
      }
      const previous = observedCredentialsRef.current
      // Observe every authority transition synchronously, including A→B→A
      // events React may batch into one rendered scope. Same-owner refresh is valid.
      if (next.scope !== previous.scope) authorityRevisionRef.current += 1
      observedCredentialsRef.current = next
      if (hasMissingConfiguredAuth()) {
        stopForRemovedCredentials()
        return
      }
      if (resetForChangedScope()) return
      if (next.bearer === previous.bearer && next.apiKey === previous.apiKey &&
        next.scope === previous.scope) return
      if (terminalStateRef.current === "unavailable") return
      void startWork()
    }

    const storage = new Storage({ area: "local" })
    const unwatch = storage.watch({
      tldwConfig: onConfigUpdated,
      [REFRESH_ROTATION_KEY]: onConfigUpdated
    })

    window.addEventListener(AUTH_CREDENTIALS_CHANGED_EVENT, onCredentialsChanged)
    window.addEventListener("tldw:config-updated", onConfigUpdated)
    window.addEventListener("storage", onStorage)
    return () => {
      unwatch()
      window.removeEventListener(AUTH_CREDENTIALS_CHANGED_EVENT, onCredentialsChanged)
      window.removeEventListener("tldw:config-updated", onConfigUpdated)
      window.removeEventListener("storage", onStorage)
    }
  }, [scopeKey, startWork, stopWork, suppliedScopeKey, syncMissingConfiguredAuth])

  const reportRequestError = React.useCallback(
    (error: unknown) => {
      applyFailure(error, generationRef.current)
    },
    [applyFailure]
  )

  const reportMutationError = React.useCallback(
    (error: unknown) => {
      const generation = generationRef.current
      const result = applyFailure(error, generation)
      if (result === "idle") return
      updateCurrent(generation, (current) => ({
        ...current,
        mutationError: error,
        updatedAt: Date.now()
      }))
    },
    [applyFailure, updateCurrent]
  )

  const value = React.useMemo<NotificationLifecycleContextValue>(
    () => {
      const projected = !connectionVerified || missingConfiguredAuth
        ? { ...initialSnapshot(scopeKey, lifecycleEpochRef.current), state: missingConfiguredAuth ? "auth-required" as const : unverifiedState }
        : snapshot.scopeKey === scopeKey
          ? snapshot
          : initialSnapshot(scopeKey, lifecycleEpochRef.current)
      return {
        connectionVerified,
        scopeKey: projected.scopeKey,
        lifecycleEpoch: projected.lifecycleEpoch,
        state: projected.state,
        unreadCount: projected.unreadCount,
        updatedAt: projected.updatedAt,
        latestEvent: projected.latestEvent,
        eventSequence: projected.eventSequence,
        events: projected.events,
        mutationError: projected.mutationError,
        captureAuthority,
        refreshUnreadCount,
        tryAgain: startWork,
        refreshPermissions: startWork,
        reportRequestError,
        reportMutationError
      }
    },
    [captureAuthority, connectionVerified, missingConfiguredAuth, refreshUnreadCount, scopeKey, snapshot, reportMutationError, reportRequestError, startWork, unverifiedState]
  )

  return (
    <NotificationLifecycleContext.Provider value={value}>
      {children}
    </NotificationLifecycleContext.Provider>
  )
}
