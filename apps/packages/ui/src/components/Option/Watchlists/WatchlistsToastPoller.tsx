import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Button } from "antd"
import type { TFunction } from "i18next"
import type { useAntdNotification } from "@/hooks/useAntdNotification"
import { useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { fetchWatchlistRuns, triggerWatchlistRun } from "@/services/watchlists"
import * as notificationsService from "@/services/notifications"
import type { WatchlistContainer, WatchlistRun, WatchlistTab } from "@/types/watchlists"
import { trackWatchlistsOnboardingTelemetry } from "@/utils/watchlists-onboarding-telemetry"
import {
  buildRunStateNotificationKey,
  dedupeRunNotificationEvents,
  getRunFailureHint,
  groupRunNotificationEvents,
  resolveRunNotificationsPollPlan,
  resolveRunTransitionNotification,
  resolveStalledRunNotification,
  shouldNotifyNewTerminalRun
} from "./RunsTab/run-notifications"

const RUN_NOTIFICATIONS_POLL_MS = 15_000
const RUN_NOTIFICATIONS_PAGE_SIZE = 25
const RUN_NOTIFICATIONS_REDUCED_PAGE_SIZE = 10
const RUN_NOTIFICATIONS_MIN_POLL_MS = 100
const RUN_NOTIFICATIONS_BACKGROUND_POLL_MS = 60_000
const RUN_NOTIFICATIONS_RUNS_TAB_POLL_MS = 30_000
const RUN_STALLED_THRESHOLD_MS = 45 * 60_000
const SUCCESSFUL_RUN_STATUSES = new Set(["completed", "succeeded", "success", "done", "finished"])

const resolveRunNotificationsPollMs = (): number => {
  if (typeof window === "undefined") return RUN_NOTIFICATIONS_POLL_MS
  const override = Number(
    (window as { __TLDW_WATCHLISTS_RUN_NOTIFICATIONS_POLL_MS?: unknown })
      .__TLDW_WATCHLISTS_RUN_NOTIFICATIONS_POLL_MS
  )
  if (!Number.isFinite(override)) return RUN_NOTIFICATIONS_POLL_MS
  return Math.max(RUN_NOTIFICATIONS_MIN_POLL_MS, Math.floor(override))
}

const getSafeNotificationPreferencesFetcher = ():
  | (() => Promise<{ job_completed_enabled?: boolean; job_failed_enabled?: boolean }>)
  | null => {
  try {
    const fn = notificationsService.getNotificationPreferences
    return typeof fn === "function" ? fn : null
  } catch {
    return null
  }
}

export interface UseWatchlistsToastPollerOptions {
  t: TFunction
  isOnline: boolean
  activeTab: WatchlistTab
  runsPollingActive: boolean
  selectedWatchlist: WatchlistContainer | null
  selectedWatchlistId: number | null
  isCurrentAccount: () => boolean
  invalidate: (...scopes: Array<"runs" | "overview">) => Promise<void> | void
  notification: ReturnType<typeof useAntdNotification>
  navigateToTab: (tab: WatchlistTab) => void
  openRunDetail: (runId: number) => void
}

export const useWatchlistsToastPoller = ({
  t,
  isOnline,
  activeTab,
  runsPollingActive,
  selectedWatchlist,
  selectedWatchlistId,
  isCurrentAccount,
  invalidate,
  notification,
  navigateToTab,
  openRunDetail
}: UseWatchlistsToastPollerOptions): void => {
  const runStatusRef = useRef<Map<number, string>>(new Map())
  const notifiedRunStatesRef = useRef<Set<string>>(new Set())
  const initializedRunPollingRef = useRef(false)
  const lastNotificationReadRef = useRef(0)
  const runNotificationKeysRef = useRef(new Set<string>())
  const notificationRef = useRef(notification)
  useEffect(() => {
    notificationRef.current = notification
  }, [notification])
  const sessionStartedAtMsRef = useRef<number>(0)
  const [documentVisible, setDocumentVisible] = useState<boolean>(() => {
    if (typeof document === "undefined") return true
    return document.visibilityState !== "hidden"
  })

  useEffect(() => {
    if (typeof document === "undefined") return
    const handleVisibilityChange = () => {
      setDocumentVisible(document.visibilityState !== "hidden")
    }
    document.addEventListener("visibilitychange", handleVisibilityChange)
    return () => {
      document.removeEventListener("visibilitychange", handleVisibilityChange)
    }
  }, [])

  const openRunFromNotification = useCallback(
    (runId: number, key: string) => {
      if (!isCurrentAccount()) return
      notification.destroy(key)
      navigateToTab("runs")
      openRunDetail(runId)
    },
    [isCurrentAccount, navigateToTab, notification, openRunDetail]
  )

  const openRunsTabFromNotification = useCallback(
    (key: string) => {
      if (!isCurrentAccount()) return
      notification.destroy(key)
      navigateToTab("runs")
    },
    [isCurrentAccount, navigateToTab, notification]
  )

  useEffect(() => {
    const keys = runNotificationKeysRef.current
    return () => {
      for (const key of keys) notificationRef.current.destroy(key)
      keys.clear()
    }
  }, [])

  const runNotificationsPollPlan = useMemo(() => {
    const basePollMs = resolveRunNotificationsPollMs()
    return resolveRunNotificationsPollPlan({
      isOnline,
      activeTab,
      runsPollingActive,
      documentVisible,
      baseIntervalMs: basePollMs,
      minIntervalMs: RUN_NOTIFICATIONS_MIN_POLL_MS,
      defaultPageSize: RUN_NOTIFICATIONS_PAGE_SIZE,
      reducedPageSize: RUN_NOTIFICATIONS_REDUCED_PAGE_SIZE,
      backgroundIntervalMs: RUN_NOTIFICATIONS_BACKGROUND_POLL_MS,
      runsTabIntervalMs: RUN_NOTIFICATIONS_RUNS_TAB_POLL_MS
    })
  }, [activeTab, documentVisible, isOnline, runsPollingActive])

  const showRunNotification = useCallback(
    (run: WatchlistRun, kind: "completed" | "partial" | "failed", hint?: string | null) => {
      const key = `watchlists-run-${run.id}-${run.status}`
      const onOpenRun = () => openRunFromNotification(run.id, key)
      const messageText =
        kind === "failed"
          ? t("watchlists:notifications.runFailedTitle", "Run failed")
          : kind === "partial"
            ? t("watchlists:notifications.runPartialTitle", "Run finished with problems")
            : t("watchlists:notifications.runCompletedTitle", "Run completed")
      const descriptionText =
        kind === "failed"
          ? t("watchlists:notifications.runFailedDescription", "Run #{{id}} failed. {{hint}}", {
              id: run.id,
              hint: hint || getRunFailureHint(run.error_msg, t) || ""
            })
          : kind === "partial"
            ? t("watchlists:notifications.runPartialDescription", "Run #{{id}}: {{hint}}", {
                id: run.id,
                hint: hint || run.error_msg || ""
              })
            : t(
                "watchlists:notifications.runCompletedDescription",
                "Run #{{id}} completed successfully.",
                {
                  id: run.id
                }
              )

      const onRetryRun = async () => {
        if (!run.job_id || !isCurrentAccount()) return
        try {
          notification.destroy(key)
          await triggerWatchlistRun(run.job_id)
          if (!isCurrentAccount()) return
          void invalidate("runs", "overview")
          notification.success({
            message: t("watchlists:notifications.retryTriggered", "Retry started"),
            placement: "bottomRight",
            duration: 5
          })
        } catch {
          if (!isCurrentAccount()) return
          notification.error({
            message: t("watchlists:notifications.retryFailed", "Failed to retry run"),
            placement: "bottomRight",
            duration: 5
          })
        }
      }

      runNotificationKeysRef.current.add(key)
      notification[kind === "failed" ? "error" : kind === "partial" ? "warning" : "success"]({
        key,
        message: messageText,
        description: descriptionText,
        placement: "bottomRight",
        duration: kind === "failed" ? 0 : 8,
        onClick: onOpenRun,
        actions: (
          <div className="flex items-center gap-2">
            <Button
              size="small"
              type="link"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                onOpenRun()
              }}
            >
              {t("watchlists:notifications.viewRun", "View run")}
            </Button>
            {kind === "failed" && run.job_id && (
              <Button
                size="small"
                type="link"
                onClick={(event) => {
                  event.preventDefault()
                  event.stopPropagation()
                  void onRetryRun()
                }}
              >
                {t("watchlists:errors.retry", "Retry")}
              </Button>
            )}
          </div>
        )
      })
    },
    [invalidate, isCurrentAccount, notification, openRunFromNotification, t]
  )

  const showGroupedRunNotification = useCallback(
    (group: {
      kind: "completed" | "partial" | "failed" | "stalled"
      count: number
      deepLinkRunId: number
      hint: string | null
    }) => {
      const key = `watchlists-run-group-${group.kind}-${group.deepLinkRunId}-${group.count}`
      const onOpenPrimaryRun = () => openRunFromNotification(group.deepLinkRunId, key)
      const onOpenActivity = () => openRunsTabFromNotification(key)

      const mode: "success" | "warning" | "error" =
        group.kind === "failed"
          ? "error"
          : group.kind === "stalled" || group.kind === "partial"
            ? "warning"
            : "success"
      const messageText =
        group.kind === "failed"
          ? t("watchlists:notifications.runFailedGroupedTitle", "Multiple runs failed")
          : group.kind === "stalled"
            ? t("watchlists:notifications.runStalledTitle", "Run appears stalled")
            : group.kind === "partial"
              ? t("watchlists:notifications.runPartialGroupedTitle", "Runs finished with problems")
              : t("watchlists:notifications.runCompletedGroupedTitle", "Runs completed")
      const descriptionText =
        group.kind === "failed"
          ? t(
              "watchlists:notifications.runFailedGroupedDescription",
              "{{count}} runs failed. {{hint}}",
              {
                count: group.count,
                hint:
                  group.hint ||
                  t(
                    "watchlists:notifications.failureHints.unknownEmpty",
                    "Open run details to inspect logs and retry."
                  )
              }
            )
          : group.kind === "stalled"
            ? t(
                "watchlists:notifications.runStalledDescription",
                "{{count}} runs appear stalled. {{hint}}",
                {
                  count: group.count,
                  hint:
                    group.hint ||
                    t(
                      "watchlists:notifications.stalledHint",
                      "Open Activity to inspect logs, then cancel or retry."
                    )
                }
              )
            : group.kind === "partial"
              ? t(
                  "watchlists:notifications.runPartialGroupedDescription",
                  "{{count}} runs had feeds with problems.",
                  {
                    count: group.count
                  }
                )
              : t(
                  "watchlists:notifications.runCompletedGroupedDescription",
                  "{{count}} runs completed successfully.",
                  {
                    count: group.count
                  }
                )

      runNotificationKeysRef.current.add(key)
      notification[mode]({
        key,
        message: messageText,
        description: descriptionText,
        placement: "bottomRight",
        duration: mode === "success" ? 8 : 0,
        onClick: onOpenPrimaryRun,
        actions: (
          <div className="flex items-center gap-2">
            <Button
              size="small"
              type="link"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                onOpenPrimaryRun()
              }}
            >
              {t("watchlists:notifications.viewRun", "View run")}
            </Button>
            <Button
              size="small"
              type="link"
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                onOpenActivity()
              }}
            >
              {t("watchlists:notifications.openActivity", "Open Activity")}
            </Button>
          </div>
        )
      })
    },
    [notification, openRunFromNotification, openRunsTabFromNotification, t]
  )

  const notificationRunParams = {
    watchlist_id: selectedWatchlistId ?? undefined,
    page: 1,
    size: runNotificationsPollPlan.pageSize
  }
  const notificationsEnabled = runNotificationsPollPlan.enabled && selectedWatchlist != null
  const notificationPrefsQuery = useWatchlistsQuery(
    "notification-prefs",
    null,
    async () => {
      const fetcher = getSafeNotificationPreferencesFetcher()
      if (!fetcher) {
        return { job_completed_enabled: true, job_failed_enabled: true }
      }
      try {
        return await fetcher()
      } catch {
        return { job_completed_enabled: true, job_failed_enabled: true }
      }
    },
    { enabled: notificationsEnabled }
  )
  const allowCompletedToasts = notificationPrefsQuery.data?.job_completed_enabled !== false
  const allowFailedToasts = notificationPrefsQuery.data?.job_failed_enabled !== false

  const { data: notificationRuns, dataUpdatedAt: notificationRunsUpdatedAt } = useWatchlistsQuery(
    "runs",
    notificationRunParams,
    ({ signal }) => fetchWatchlistRuns(notificationRunParams, signal),
    {
      enabled: notificationsEnabled,
      refetchInterval: notificationsEnabled ? runNotificationsPollPlan.intervalMs : false,
      refetchIntervalInBackground: false
    }
  )

  useEffect(() => {
    runStatusRef.current.clear()
    notifiedRunStatesRef.current.clear()
    initializedRunPollingRef.current = false
    lastNotificationReadRef.current = 0
    sessionStartedAtMsRef.current = Date.now()
  }, [selectedWatchlistId])

  useEffect(() => {
    if (
      !notificationsEnabled ||
      !notificationRuns ||
      notificationRunsUpdatedAt === lastNotificationReadRef.current
    ) {
      return
    }
    lastNotificationReadRef.current = notificationRunsUpdatedAt
    const nextRuns = Array.isArray(notificationRuns.items) ? notificationRuns.items : []
    const firstSuccessfulRun = nextRuns.find((run) =>
      SUCCESSFUL_RUN_STATUSES.has(String(run.status || "").toLowerCase())
    )
    if (firstSuccessfulRun) {
      void trackWatchlistsOnboardingTelemetry({
        type: "first_run_succeeded",
        runId: firstSuccessfulRun.id
      })
    }
    const previousStatusMap = runStatusRef.current
    const nextStatusMap = new Map<number, string>()
    const initialized = initializedRunPollingRef.current
    const nowMs = Date.now()
    const runById = new Map<number, WatchlistRun>()
    const candidateEvents: Array<{
      eventKey: string
      kind: "completed" | "partial" | "failed" | "stalled"
      runId: number
      hint?: string | null
    }> = []

    nextRuns.forEach((run) => {
      runById.set(run.id, run)
      nextStatusMap.set(run.id, String(run.status || ""))
      const previousStatus = previousStatusMap.get(run.id)

      const transition = resolveRunTransitionNotification(previousStatus, run, t)
      if (initialized && transition) {
        candidateEvents.push({
          eventKey: buildRunStateNotificationKey(run.id, run.status),
          kind: transition.kind,
          runId: run.id,
          hint: transition.hint || null
        })
      }

      if (
        initialized &&
        !previousStatus &&
        shouldNotifyNewTerminalRun(run, sessionStartedAtMsRef.current)
      ) {
        const status = String(run.status || "").toLowerCase()
        const kind = status === "failed" || status === "partial" ? status : "completed"
        const hint =
          kind === "failed"
            ? getRunFailureHint(run.error_msg, t)
            : kind === "partial"
              ? run.error_msg || null
              : null
        candidateEvents.push({
          eventKey: buildRunStateNotificationKey(run.id, run.status),
          kind,
          runId: run.id,
          hint
        })
      }

      if (initialized) {
        const stalled = resolveStalledRunNotification(run, nowMs, RUN_STALLED_THRESHOLD_MS, t)
        if (stalled) {
          candidateEvents.push(stalled)
        }
      }
    })

    const freshEvents = dedupeRunNotificationEvents(candidateEvents, notifiedRunStatesRef.current)
    const groupedEvents = groupRunNotificationEvents(freshEvents).filter((group) => {
      if (group.kind === "completed") {
        return !runNotificationsPollPlan.suppressCompleted && allowCompletedToasts
      }
      return allowFailedToasts
    })

    groupedEvents.forEach((group) => {
      if (group.count === 1 && group.kind !== "stalled") {
        const run = runById.get(group.deepLinkRunId)
        if (!run) return
        const event = freshEvents.find((entry) => entry.eventKey === group.eventKeys[0])
        showRunNotification(run, group.kind, event?.hint || group.hint)
        return
      }
      showGroupedRunNotification(group)
    })

    runStatusRef.current = nextStatusMap
    initializedRunPollingRef.current = true
  }, [
    allowCompletedToasts,
    allowFailedToasts,
    notificationRuns,
    notificationRunsUpdatedAt,
    notificationsEnabled,
    runNotificationsPollPlan.suppressCompleted,
    showGroupedRunNotification,
    showRunNotification,
    t
  ])
}
