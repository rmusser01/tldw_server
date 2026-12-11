import React from "react"
import { useCallerCapabilities } from "@/hooks/useCallerCapabilities"
import { callerCapabilityErrorStatus } from "@/services/caller-capabilities"
import { isServicePromptScopeUnresolvedError, loadServicePromptSnapshot, type ServicePromptSnapshot } from "@/services/service-prompts"
import { createSafeStorage } from "@/utils/safe-storage"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { buildChatSurfaceScopeKeyFromConfig } from "@/services/chat-surface-scope"

import {
  fetchPersonalizationProfile,
  type PersonalizationProfile,
  updatePersonalizationOptIn
} from "@/services/companion"
import {
  fetchCompanionHomeSnapshot,
  type CompanionHomeSnapshot,
  type CompanionHomeSurface
} from "@/services/companion-home"
import {
  listNotifications,
  type NotificationItem
} from "@/services/notifications"
import {
  listScheduledTaskResults,
  listScheduledTasks,
  type ScheduledTaskReadOptions,
  type ScheduledTaskResultResponse
} from "@/services/scheduled-tasks-control-plane"
import {
  DEFAULT_COMPANION_HOME_LAYOUT,
  DEFAULT_WEB_HOME_LAYOUT,
  loadCompanionHomeLayout,
  loadWebHomeLayout,
  resetWebHomeLayout,
  saveCompanionHomeLayout,
  saveWebHomeLayout,
  type CompanionHomeLayoutCard,
  type WebHomeZoneCard
} from "@/store/companion-home-layout"
import type { HomeRecentChatItem } from "./ContinueWorkingPanel"
import {
  buildScheduledTaskAutomationHomeItems,
  buildScheduledTaskAutomationHomeItemsFromNotifications,
  mapScheduledTaskApiResults,
  mergeScheduledTaskAutomationHomeItems,
  projectScheduledTaskResults,
  type ScheduledTaskAutomationHomeItem
} from "../ScheduledTasks/scheduled-task-results"

export const createEmptySnapshot = (
  surface: CompanionHomeSurface
): CompanionHomeSnapshot => ({
  surface,
  inbox: [],
  needsAttention: [],
  resumeWork: [],
  continueWorking: [],
  goalsFocus: [],
  recentActivity: [],
  readingQueue: [],
  degradedSources: ["workspace", "reading", "notes"],
  summary: {
    activityCount: 0,
    inboxCount: 0,
    needsAttentionCount: 0,
    resumeWorkCount: 0,
    continueWorkingCount: 0
  }
})

type UseCompanionHomeDataArgs = {
  surface: CompanionHomeSurface
  capsLoading: boolean
  hasPersonalization: boolean
  hasCompanion: boolean
  isConnected?: boolean
  onPersonalizationEnabled?: () => void
}

type UseCompanionHomeDataResult = {
  snapshot: CompanionHomeSnapshot | null
  profile: PersonalizationProfile | null
  profileLoaded: boolean
  loading: boolean
  error: string | null
  enablingCompanion: boolean
  refresh: () => void
  enableCompanion: () => Promise<void>
}

export const useCompanionHomeData = ({
  surface,
  capsLoading,
  hasPersonalization,
  hasCompanion,
  isConnected = true,
  onPersonalizationEnabled
}: UseCompanionHomeDataArgs): UseCompanionHomeDataResult => {
  const [snapshot, setSnapshot] = React.useState<CompanionHomeSnapshot | null>(null)
  const [profile, setProfile] = React.useState<PersonalizationProfile | null>(null)
  const [profileLoaded, setProfileLoaded] = React.useState(false)
  const [loading, setLoading] = React.useState(true)
  const [error, setError] = React.useState<string | null>(null)
  const [enablingCompanion, setEnablingCompanion] = React.useState(false)
  const [refreshToken, setRefreshToken] = React.useState(0)

  React.useEffect(() => {
    if (capsLoading) return

    let cancelled = false
    setLoading(true)
    setError(null)
    setProfileLoaded(false)

    if (!isConnected) {
      setSnapshot(createEmptySnapshot(surface))
      setProfile(null)
      setProfileLoaded(true)
      setLoading(false)
      return () => {
        cancelled = true
      }
    }

    const load = async () => {
      // Decision #5 (ADR-137): Reading, Notes, and Notifications load
      // regardless of Personalization opt-in. Companion derived features
      // (Reflections, Derived Goals, Knowledge Cards) are gated on
      // hasPersonalization && hasCompanion.
      const companionAvailable = hasPersonalization && hasCompanion
      const [snapshotResult, profileResult] = await Promise.allSettled([
        fetchCompanionHomeSnapshot(surface, { companionAvailable }),
        hasPersonalization ? fetchPersonalizationProfile() : Promise.resolve(null)
      ])

      if (cancelled) {
        return
      }

      if (snapshotResult.status === "fulfilled") {
        setSnapshot(snapshotResult.value)
      } else {
        setSnapshot(createEmptySnapshot(surface))
        setError("Home data is partially unavailable right now.")
      }

      if (!hasPersonalization) {
        setProfile(null)
        setProfileLoaded(true)
      } else if (profileResult.status === "fulfilled") {
        setProfile(profileResult.value)
        setProfileLoaded(true)
      } else {
        setProfile(null)
        setError((current) => current || "Companion setup status could not be loaded.")
      }

      setLoading(false)
    }

    void load()

    return () => {
      cancelled = true
    }
  }, [capsLoading, hasPersonalization, hasCompanion, isConnected, refreshToken, surface])

  const refresh = React.useCallback(() => {
    setRefreshToken((value) => value + 1)
  }, [])

  const enableCompanion = React.useCallback(async () => {
    if (!hasCompanion) {
      setError("Companion routes are unavailable on this server.")
      return
    }
    setEnablingCompanion(true)
    setError(null)
    try {
      const nextProfile = await updatePersonalizationOptIn(true)
      setProfile(nextProfile)
      onPersonalizationEnabled?.()
      refresh()
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Failed to enable companion personalization."
      )
    } finally {
      setEnablingCompanion(false)
    }
  }, [hasCompanion, onPersonalizationEnabled, refresh])

  return {
    snapshot,
    profile,
    profileLoaded,
    loading,
    error,
    enablingCompanion,
    refresh,
    enableCompanion
  }
}

type UseScheduledTaskHomeSignalsArgs = {
  enabled: boolean
}

type UseScheduledTaskHomeSignalsResult = {
  items: ScheduledTaskAutomationHomeItem[]
  notifications: NotificationItem[]
  loading: boolean
  partial: boolean
  error: string | null
  sourceStates: AutomationHomeSourceStates
  refresh: () => void
}

export type AutomationHomeSourceState = "ready" | "denied" | "unsupported" | "unknown" | "error"
export type AutomationHomeSourceStates = Record<"tasks" | "results" | "notifications", AutomationHomeSourceState>

const unknownAutomationSources: AutomationHomeSourceStates = {
  tasks: "unknown", results: "unknown", notifications: "unknown"
}

const automationFailureState = (error: unknown): AutomationHomeSourceState => {
  const status = callerCapabilityErrorStatus(error)
  if (status === 403) return "denied"
  if (status === 404 || status === 405 || status === 501) return "unsupported"
  if (status === 401 || status === 410 || status === 412) return "unknown"
  return "error"
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const isHomeVisibleScheduledTaskResult = (
  result: ScheduledTaskResultResponse
): boolean => {
  const visibility = result.visibility_destination
  if (!isRecord(visibility)) return true
  return visibility.home !== false
}

export const useScheduledTaskHomeSignals = ({
  enabled
}: UseScheduledTaskHomeSignalsArgs): UseScheduledTaskHomeSignalsResult => {
  const caller = useCallerCapabilities()
  // The callback carries discovery's authority generation, including A→B→A.
  const owner = caller.refreshAfterForbidden
  const refreshCaller = caller.refresh
  const [result, setResult] = React.useState<{
    owner: typeof owner
    items: ScheduledTaskAutomationHomeItem[]
    notifications: NotificationItem[]
    sourceStates: AutomationHomeSourceStates
    partial: boolean
    error: string | null
  } | null>(null)
  const controllerRef = React.useRef<AbortController | null>(null)
  const [refreshToken, setRefreshToken] = React.useState(0)

  React.useEffect(() => {
    const invalidate = () => {
      controllerRef.current?.abort()
      setResult(null)
    }
    const configChanged = (event: Event) => {
      const detail = (event as CustomEvent<{ authorityChanged?: boolean; refreshSessionInvalidated?: boolean }>).detail
      if (detail?.authorityChanged !== false || detail.refreshSessionInvalidated) invalidate()
    }
    const storage = createSafeStorage({ area: "local" })
    const watchers = { tldwConfig: invalidate, tldwCookieSessionConfig: invalidate, tldwRefreshRotation: invalidate }
    storage.watch(watchers)
    window.addEventListener("tldw:auth-credentials-changed", invalidate)
    window.addEventListener("tldw:auth-principal-changed", invalidate)
    window.addEventListener("tldw:config-updated", configChanged)
    return () => {
      controllerRef.current?.abort()
      storage.unwatch(watchers)
      window.removeEventListener("tldw:auth-credentials-changed", invalidate)
      window.removeEventListener("tldw:auth-principal-changed", invalidate)
      window.removeEventListener("tldw:config-updated", configChanged)
    }
  }, [])

  React.useEffect(() => {
    setResult(null)
    if (!enabled || caller.loading) return
    const controller = new AbortController()
    controllerRef.current = controller
    let lease: ServicePromptSnapshot | undefined
    const sourceStates: AutomationHomeSourceStates = {
      tasks: caller.scheduledTasks === "denied" ? "denied" : "unknown",
      results: caller.scheduledTasks === "denied" ? "denied" : "unknown",
      notifications: caller.notifications === "denied" ? "denied" : "unknown"
    }

    const load = async () => {
      let options: ScheduledTaskReadOptions
      try {
        if (Object.values(sourceStates).every(state => state === "denied")) {
          setResult({ owner, items: [], notifications: [], sourceStates, partial: true, error: null })
          return
        }
        lease = await loadServicePromptSnapshot([], { signal: controller.signal })
        controller.signal.throwIfAborted()
        const scope = lease.requestScope
        const currentConfig = await tldwClient.ensureConfigForRequest(true)
        controller.signal.throwIfAborted()
        const currentScopeKey = `${buildChatSurfaceScopeKeyFromConfig(currentConfig, { userId: caller.userId })}:${currentConfig.authSource ?? "manual"}`
        if ((caller.scopeKey !== null && caller.scopeKey !== currentScopeKey) ||
          (scope.userId !== null && caller.userId !== null && String(scope.userId) !== String(caller.userId))) {
          throw Object.assign(new Error("Automation account changed"), { status: 412 })
        }
        const expectedUserId = scope.userId ?? caller.userId
        options = {
          abortSignal: lease.scopeSignal,
          servicePromptConfig: { ...scope.config, expectedUserId },
          ...(expectedUserId !== null ? { headers: { "X-TLDW-Expected-User-ID": String(expectedUserId) } } : {}),
          suppressBackendUnavailableEvent: true,
          expectedStatuses: [401, 403, 404, 405, 410, 501]
        }
      } catch (error) {
        if (controller.signal.aborted) return
        // Failure to verify the owner says nothing about that owner's entitlement.
        const state = !isServicePromptScopeUnresolvedError(error) && automationFailureState(error) === "error" ? "error" : "unknown"
        for (const key of ["tasks", "results", "notifications"] as const) {
          if (sourceStates[key] !== "denied") sourceStates[key] = state
        }
        setResult({ owner, items: [], notifications: [], sourceStates, partial: true,
          error: state === "error" ? "Automation signals unavailable" : null })
        return
      }
      const [tasksResult, notificationsResult, resultsResult] = await Promise.allSettled([
        caller.scheduledTasks === "denied" ? Promise.resolve(null) : listScheduledTasks(options),
        caller.notifications === "denied" ? Promise.resolve(null) : listNotifications({ limit: 50 }, options),
        caller.scheduledTasks === "denied" ? Promise.resolve(null) : listScheduledTaskResults({ limit: 50, destination: "home" }, options)
      ])

      if (controller.signal.aborted || lease.scopeSignal.aborted) {
        return
      }
      const outcomes = { tasks: tasksResult, results: resultsResult, notifications: notificationsResult }
      for (const key of ["tasks", "results", "notifications"] as const) {
        const outcome = outcomes[key]
        if (sourceStates[key] !== "denied") {
          sourceStates[key] = outcome.status === "fulfilled" ? "ready" : automationFailureState(outcome.reason)
        }
      }

      const normalizedResultItems =
        resultsResult.status === "fulfilled" && resultsResult.value
          ? buildScheduledTaskAutomationHomeItems(
              mapScheduledTaskApiResults(
                resultsResult.value.items.filter(isHomeVisibleScheduledTaskResult),
                { capabilityMode: "normalized_results_read" }
              )
            )
          : []
      const projectedResults =
        tasksResult.status === "fulfilled" && tasksResult.value
          ? projectScheduledTaskResults(tasksResult.value?.items ?? [])
          : []
      const projectedItems =
        tasksResult.status === "fulfilled" && tasksResult.value
          ? buildScheduledTaskAutomationHomeItems(
              resultsResult.status === "fulfilled" && resultsResult.value
                ? projectedResults.filter((result) => result.owner !== "scheduled_tasks")
                : projectedResults
            )
          : []
      const notificationItems =
        notificationsResult.status === "fulfilled" && notificationsResult.value
          ? buildScheduledTaskAutomationHomeItemsFromNotifications(
              notificationsResult.value.items
            )
          : []
      const nextPartial =
        Object.values(sourceStates).some(state => state !== "ready") ||
        (tasksResult.status === "fulfilled" && Boolean(tasksResult.value?.partial))

      let nextError: string | null = null
      if (sourceStates.tasks === "error") {
        nextError =
          normalizedResultItems.length > 0 || notificationItems.length > 0
            ? "Some scheduled-task signals could not be loaded."
            : "Automation signals unavailable"
      } else if (sourceStates.notifications === "error") {
        nextError = "Recent automation notifications could not be loaded."
      } else if (sourceStates.results === "error") {
        nextError = "Scheduled-task results could not be loaded."
      } else if (tasksResult.status === "fulfilled" && tasksResult.value?.partial) {
        nextError = "Some scheduled-task sources are temporarily unavailable."
      }

      const rawNotifications =
        notificationsResult.status === "fulfilled" && notificationsResult.value
          ? (notificationsResult.value.items ?? []).filter(
              (item) => !item.dismissed_at
            )
          : []

      setResult({
        owner,
        sourceStates,
        partial: nextPartial,
        error: nextError,
        notifications: rawNotifications,
        items: mergeScheduledTaskAutomationHomeItems([
          normalizedResultItems,
          projectedItems,
          notificationItems
        ])
      })
    }

    void load().finally(() => {
      if (controller.signal.aborted) lease?.release()
    })

    return () => {
      controller.abort()
      lease?.release()
      if (controllerRef.current === controller) controllerRef.current = null
    }
  }, [enabled, refreshToken, caller.loading, caller.scheduledTasks, caller.notifications, caller.userId, caller.scopeKey, owner])

  const refresh = React.useCallback(() => {
    void refreshCaller()
    setRefreshToken((value) => value + 1)
  }, [refreshCaller])

  const current = enabled && !caller.loading && result?.owner === owner ? result : null
  return {
    items: current?.items ?? [],
    notifications: current?.notifications ?? [],
    loading: enabled && !current,
    partial: current?.partial ?? false,
    error: current?.error ?? null,
    sourceStates: current?.sourceStates ?? unknownAutomationSources,
    refresh
  }
}

type UseCompanionHomeLayoutResult = {
  layout: CompanionHomeLayoutCard[] | null
  updateLayout: (nextLayout: CompanionHomeLayoutCard[]) => void
}

export const useCompanionHomeLayout = (
  surface: CompanionHomeSurface
): UseCompanionHomeLayoutResult => {
  const [layout, setLayout] = React.useState<CompanionHomeLayoutCard[] | null>(null)
  const layoutLoadRequestRef = React.useRef(0)
  const layoutMutationVersionRef = React.useRef(0)

  React.useEffect(() => {
    let cancelled = false
    const requestId = layoutLoadRequestRef.current + 1
    const mutationVersionAtRequest = layoutMutationVersionRef.current

    layoutLoadRequestRef.current = requestId
    setLayout(null)

    const loadLayout = async () => {
      try {
        const nextLayout = await loadCompanionHomeLayout(surface)
        if (
          !cancelled &&
          layoutLoadRequestRef.current === requestId &&
          layoutMutationVersionRef.current === mutationVersionAtRequest
        ) {
          setLayout(nextLayout)
        }
      } catch {
        if (
          !cancelled &&
          layoutLoadRequestRef.current === requestId &&
          layoutMutationVersionRef.current === mutationVersionAtRequest
        ) {
          setLayout(DEFAULT_COMPANION_HOME_LAYOUT)
        }
      }
    }

    void loadLayout()

    return () => {
      cancelled = true
    }
  }, [surface])

  const updateLayout = React.useCallback(
    (nextLayout: CompanionHomeLayoutCard[]) => {
      layoutMutationVersionRef.current += 1
      setLayout(nextLayout)
      void saveCompanionHomeLayout(surface, nextLayout)
    },
    [surface]
  )

  return {
    layout,
    updateLayout
  }
}

type UseWebHomeLayoutResult = {
  layout: WebHomeZoneCard[] | null
  updateLayout: (nextLayout: WebHomeZoneCard[]) => void
  resetLayout: () => void
}

export const useWebHomeLayout = (
  scope?: string | null
): UseWebHomeLayoutResult => {
  const [layout, setLayout] = React.useState<WebHomeZoneCard[] | null>(null)
  const requestRef = React.useRef(0)
  const mutationVersionRef = React.useRef(0)

  React.useEffect(() => {
    let cancelled = false
    const requestId = requestRef.current + 1
    const versionAtRequest = mutationVersionRef.current
    requestRef.current = requestId
    setLayout(null)

    const load = async () => {
      try {
        const nextLayout = await loadWebHomeLayout(scope)
        if (
          !cancelled &&
          requestRef.current === requestId &&
          mutationVersionRef.current === versionAtRequest
        ) {
          setLayout(nextLayout)
        }
      } catch {
        if (
          !cancelled &&
          requestRef.current === requestId &&
          mutationVersionRef.current === versionAtRequest
        ) {
          setLayout(DEFAULT_WEB_HOME_LAYOUT)
        }
      }
    }

    void load()
    return () => {
      cancelled = true
    }
  }, [scope])

  const updateLayout = React.useCallback(
    (nextLayout: WebHomeZoneCard[]) => {
      mutationVersionRef.current += 1
      setLayout(nextLayout)
      void saveWebHomeLayout(nextLayout, scope)
    },
    [scope]
  )

  const resetLayout = React.useCallback(() => {
    mutationVersionRef.current += 1
    const defaults = DEFAULT_WEB_HOME_LAYOUT.map((card) => ({ ...card }))
    setLayout(defaults)
    void resetWebHomeLayout(scope)
  }, [scope])

  return {
    layout,
    updateLayout,
    resetLayout
  }
}

export const useHomeRecentChats = ({
  enabled
}: {
  enabled: boolean
}): {
  chats: HomeRecentChatItem[]
  refresh: () => void
} => {
  const [chats, setChats] = React.useState<HomeRecentChatItem[]>([])
  const [refreshToken, setRefreshToken] = React.useState(0)

  React.useEffect(() => {
    if (!enabled) {
      setChats([])
      return
    }
    if (typeof tldwClient.listChats !== "function") {
      setChats([])
      return
    }

    let cancelled = false
    const controller = new AbortController()

    const load = async () => {
      try {
        const result = await tldwClient.listChats(
          { limit: 6 },
          { signal: controller.signal }
        )
        if (cancelled) return
        const mapped = (Array.isArray(result) ? result : [])
          .filter((item) => item && item.id != null)
          .slice(0, 6)
          .map((item) => ({
            id: String(item.id),
            title: String(item.title || "Untitled chat"),
            updatedAt:
              (item as { updated_at?: string | null; last_modified?: string | null; created_at?: string | null }).updated_at ??
              (item as { last_modified?: string | null }).last_modified ??
              (item as { created_at?: string | null }).created_at ??
              null
          }))
        setChats(mapped)
      } catch {
        if (!cancelled) setChats([])
      }
    }

    void load()
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [enabled, refreshToken])

  const refresh = React.useCallback(() => {
    setRefreshToken((v) => v + 1)
  }, [])

  return { chats, refresh }
}
