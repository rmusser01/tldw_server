import React from "react"
import {
  cancelNotificationSnooze,
  dismissNotification,
  markNotificationsRead,
  snoozeNotification,
  type NotificationItem
} from "@/services/notifications"
import {
  createScheduledTaskRun,
  updateScheduledTaskResultReview
} from "@/services/scheduled-tasks-control-plane"
import type { CompanionHomeItem } from "@/services/companion-home"
import type { ScheduledTaskAutomationHomeItem } from "../../ScheduledTasks/scheduled-task-results"

export type HomeTriageFilter = "all" | "urgent" | "automations" | "reflections"
export type HomeTriageKind =
  | "notification"
  | "automation"
  | "reflection"
  | "approval"
  | "attention"
export type HomeTriageSeverity = "error" | "warning" | "success" | "info"
export type SnoozePreset = "15m" | "1h" | "tomorrow"

export type HomeTriageItem = {
  id: string
  kind: HomeTriageKind
  title: string
  summary: string
  severity: HomeTriageSeverity
  sourceLabel: string
  statusLabel?: string | null
  timestamp: string | null
  href?: string
  unread: boolean
  snoozedUntil?: string | null
  personaId?: string | null
  notificationId?: number | null
  definitionId?: string | null
  resultId?: string | null
  canMarkRead: boolean
  canSnooze: boolean
  canDismiss: boolean
  canRetry: boolean
  canMarkReviewed: boolean
  canApprove: boolean
  dedupeKey: string
}

export type PendingUndoAction = {
  item: HomeTriageItem
  action: "dismiss" | "snooze"
  message: string
}

export type UseHomeTriageStreamArgs = {
  notifications: NotificationItem[]
  automationItems: ScheduledTaskAutomationHomeItem[]
  companionInbox: CompanionHomeItem[]
  needsAttention: CompanionHomeItem[]
  initialVisibleCount?: number
  undoTimeoutMs?: number
  onRefresh?: () => void
  onApprovalDecision?: (
    item: HomeTriageItem,
    decision: "approve" | "reject"
  ) => Promise<void> | void
}

const DEFAULT_VISIBLE_COUNT = 6
const DEFAULT_UNDO_TIMEOUT_MS = 5000

const SEVERITY_RANK: Record<HomeTriageSeverity, number> = {
  error: 0,
  warning: 1,
  success: 2,
  info: 3
}

const normalizeSafeInternalHref = (href?: string | null): string | undefined => {
  if (!href || typeof href !== "string") return undefined
  const trimmed = href.trim()
  if (!trimmed.startsWith("/") || trimmed.startsWith("//")) return undefined
  return trimmed
}

const resolveNotificationHref = (notification: NotificationItem): string => {
  const safeDirect = normalizeSafeInternalHref(notification.link_url)
  if (safeDirect) return safeDirect
  const linkType = String(notification.link_type || "").toLowerCase()
  const linkId = notification.link_id ? String(notification.link_id) : ""
  if (linkType === "scheduled_task_result" && linkId) {
    return `/scheduled-tasks?tab=results&result_id=${encodeURIComponent(linkId)}`
  }
  if (linkType === "scheduled_task_run" && linkId) {
    return `/scheduled-tasks?tab=results&run_id=${encodeURIComponent(linkId)}`
  }
  if (linkType === "reflection") {
    return linkId
      ? `/companion?section=reflections&id=${encodeURIComponent(linkId)}`
      : "/companion?section=reflections"
  }
  if (linkType === "knowledge" || linkType === "knowledge_card") {
    return linkId
      ? `/companion?section=knowledge&id=${encodeURIComponent(linkId)}`
      : "/companion?section=knowledge"
  }
  if (linkType === "goal") {
    return linkId
      ? `/companion?section=goals&id=${encodeURIComponent(linkId)}`
      : "/companion?section=goals"
  }
  return `/notifications?selected=${encodeURIComponent(String(notification.id))}`
}

const normalizeSeverity = (raw?: string | null): HomeTriageSeverity => {
  const lower = String(raw || "").toLowerCase()
  if (lower.includes("error") || lower.includes("danger") || lower.includes("critical")) {
    return "error"
  }
  if (lower.includes("warn") || lower.includes("blocked") || lower.includes("approval")) {
    return "warning"
  }
  if (lower.includes("success") || lower.includes("complete")) {
    return "success"
  }
  return "info"
}

const inferNotificationKind = (notification: NotificationItem): HomeTriageKind => {
  const kind = String(notification.kind || "").toLowerCase()
  const linkType = String(notification.link_type || "").toLowerCase()
  if (kind.includes("approval") || kind.includes("permission")) {
    return "approval"
  }
  if (
    kind.includes("reflection") ||
    kind.includes("nudge") ||
    kind.includes("companion") ||
    linkType === "reflection" ||
    linkType === "knowledge" ||
    linkType === "knowledge_card"
  ) {
    return "reflection"
  }
  if (
    kind.includes("job_") ||
    kind.includes("scheduled_task") ||
    kind.includes("automation") ||
    Boolean(notification.source_task_id) ||
    Boolean(notification.source_task_run_id) ||
    linkType === "scheduled_task_result" ||
    linkType === "scheduled_task_run"
  ) {
    return "automation"
  }
  return "notification"
}

const inferPersonaId = (notification: NotificationItem): string | null => {
  const linkType = String(notification.link_type || "").toLowerCase()
  if (linkType === "persona" && notification.link_id) {
    return String(notification.link_id)
  }
  if (
    String(notification.source_domain || "").toLowerCase() === "persona" &&
    notification.link_id
  ) {
    return String(notification.link_id)
  }
  return null
}

const parseTimeMs = (timestamp: string | null | undefined): number => {
  if (!timestamp) return 0
  const parsed = Date.parse(timestamp)
  return Number.isFinite(parsed) ? parsed : 0
}

export const computeSnoozeMinutes = (preset: SnoozePreset, now = new Date()): number => {
  if (preset === "15m") return 15
  if (preset === "1h") return 60
  const tomorrow = new Date(now)
  tomorrow.setDate(tomorrow.getDate() + 1)
  tomorrow.setHours(9, 0, 0, 0)
  const diffMinutes = Math.round((tomorrow.getTime() - now.getTime()) / 60_000)
  return Math.max(60, diffMinutes)
}

const isUrgentItem = (item: HomeTriageItem): boolean =>
  item.severity === "error" ||
  item.severity === "warning" ||
  item.kind === "approval" ||
  item.kind === "attention"

export function useHomeTriageStream({
  notifications,
  automationItems,
  companionInbox,
  needsAttention,
  initialVisibleCount = DEFAULT_VISIBLE_COUNT,
  undoTimeoutMs = DEFAULT_UNDO_TIMEOUT_MS,
  onRefresh,
  onApprovalDecision
}: UseHomeTriageStreamArgs) {
  const [filter, setFilter] = React.useState<HomeTriageFilter>("all")
  const [personaFilterId, setPersonaFilterId] = React.useState<string | null>(null)
  const [visibleLimit, setVisibleLimit] = React.useState(initialVisibleCount)
  const [readIds, setReadIds] = React.useState<ReadonlySet<string>>(() => new Set())
  const [removedIds, setRemovedIds] = React.useState<ReadonlySet<string>>(() => new Set())
  const [busyIds, setBusyIds] = React.useState<ReadonlySet<string>>(() => new Set())
  const [actionError, setActionError] = React.useState<string | null>(null)
  const [statusNotice, setStatusNotice] = React.useState<string | null>(null)
  const [pendingUndo, setPendingUndo] = React.useState<PendingUndoAction | null>(null)

  const pendingCommitRef = React.useRef<{
    itemId: string
    timerId: ReturnType<typeof setTimeout> | null
    commit: () => Promise<void>
  } | null>(null)

  const flushPendingCommit = React.useCallback(async () => {
    const current = pendingCommitRef.current
    if (!current) return
    pendingCommitRef.current = null
    if (current.timerId !== null) {
      clearTimeout(current.timerId)
    }
    setPendingUndo(null)
    await current.commit()
  }, [])

  React.useEffect(() => {
    return () => {
      const current = pendingCommitRef.current
      if (current) {
        pendingCommitRef.current = null
        if (current.timerId !== null) {
          clearTimeout(current.timerId)
        }
        void current.commit()
      }
    }
  }, [])

  const setItemBusy = React.useCallback((id: string, busy: boolean) => {
    setBusyIds((prev) => {
      const next = new Set(prev)
      if (busy) next.add(id)
      else next.delete(id)
      return next
    })
  }, [])

  // Merge notifications, automation signals, companion inbox, and needs-attention items without duplicates
  const allItems = React.useMemo<HomeTriageItem[]>(() => {
    const merged: HomeTriageItem[] = []
    const seenNotificationIds = new Set<number>()
    const seenDedupeKeys = new Set<string>()
    const seenEntityIds = new Set<string>()

    // 1. Scheduled task / automation signals first (richer retry/review metadata)
    for (const auto of automationItems) {
      const dedupeKey = `auto:${auto.dedupeKey}`
      if (seenDedupeKeys.has(dedupeKey)) continue
      seenDedupeKeys.add(dedupeKey)
      if (auto.notificationId != null) {
        seenNotificationIds.add(auto.notificationId)
      }
      const isFailure =
        auto.severity === "error" ||
        auto.statusLabel.toLowerCase().includes("attention") ||
        auto.statusLabel.toLowerCase().includes("fail")
      const definitionId =
        auto.taskId && !auto.taskId.startsWith("watchlist_job:") && !auto.taskId.startsWith("reminder_task:")
          ? auto.taskId
          : null

      merged.push({
        id: `automation:${auto.id}`,
        kind: "automation",
        title: auto.title,
        summary: auto.summary,
        severity: auto.severity,
        sourceLabel: auto.ownerLabel,
        statusLabel: auto.statusLabel,
        timestamp: auto.updatedAt,
        href: auto.href,
        unread: true,
        notificationId: auto.notificationId ?? null,
        definitionId,
        resultId: auto.resultId ?? null,
        canMarkRead: auto.notificationId != null,
        canSnooze: auto.notificationId != null,
        canDismiss: Boolean(auto.resultId || auto.notificationId != null),
        canRetry: Boolean((auto.retryAvailable || isFailure) && definitionId),
        canMarkReviewed: Boolean(auto.resultId && auto.reviewAvailable !== false),
        canApprove: false,
        dedupeKey
      })
    }

    // 2. Canonical notifications (non-dismissed, not currently snoozed in the future)
    const nowMs = Date.now()
    for (const notification of notifications) {
      if (notification.dismissed_at) continue
      if (seenNotificationIds.has(notification.id)) continue
      if (notification.snooze_until) {
        const snoozeMs = Date.parse(notification.snooze_until)
        if (Number.isFinite(snoozeMs) && snoozeMs > nowMs) continue
      }

      seenNotificationIds.add(notification.id)
      const dedupeKey = `notification:${notification.id}`
      seenDedupeKeys.add(dedupeKey)
      if (notification.link_id) {
        seenEntityIds.add(`${notification.link_type || "notification"}:${notification.link_id}`)
      }

      const kind = inferNotificationKind(notification)
      const severity =
        kind === "approval" ? "warning" : normalizeSeverity(notification.severity)
      const unread = !notification.read_at

      merged.push({
        id: dedupeKey,
        kind,
        title: notification.title || "Notification",
        summary: notification.message || "",
        severity,
        sourceLabel:
          kind === "approval"
            ? "Approval"
            : kind === "reflection"
              ? "Reflection"
              : kind === "automation"
                ? "Automation"
                : "Notifications",
        statusLabel: kind === "approval" ? "Action required" : unread ? "Unread" : null,
        timestamp: notification.created_at ?? null,
        href: resolveNotificationHref(notification),
        unread,
        snoozedUntil: notification.snooze_until ?? null,
        personaId: inferPersonaId(notification),
        notificationId: notification.id,
        definitionId: notification.source_task_id ?? null,
        resultId:
          notification.link_type === "scheduled_task_result"
            ? notification.link_id ?? null
            : null,
        canMarkRead: unread,
        canSnooze: true,
        canDismiss: true,
        canRetry: false,
        canMarkReviewed: false,
        canApprove: kind === "approval",
        dedupeKey
      })
    }

    // 3. Companion derived inbox (reflections, knowledge cards, proactive nudges)
    for (const item of companionInbox) {
      const numericId =
        typeof item.meta?.notificationId === "number"
          ? item.meta.notificationId
          : Number.isFinite(Number(item.entityId)) && item.entityType === "notification"
            ? Number(item.entityId)
            : null
      if (numericId != null && seenNotificationIds.has(numericId)) continue
      const entityKey = `${item.entityType}:${item.entityId}`
      if (seenEntityIds.has(entityKey)) continue
      seenEntityIds.add(entityKey)

      const dedupeKey = `companion:${item.id}`
      if (seenDedupeKeys.has(dedupeKey)) continue
      seenDedupeKeys.add(dedupeKey)

      const unread = !item.meta?.readAt
      const severity = normalizeSeverity(item.meta?.severity)
      merged.push({
        id: dedupeKey,
        kind: "reflection",
        title: item.title,
        summary: item.summary,
        severity,
        sourceLabel: "Companion",
        statusLabel: unread ? "New" : null,
        timestamp: item.updatedAt,
        href: item.href,
        unread,
        notificationId: numericId,
        canMarkRead: numericId != null && unread,
        canSnooze: numericId != null,
        canDismiss: numericId != null,
        canRetry: false,
        canMarkReviewed: false,
        canApprove: false,
        dedupeKey
      })
    }

    // 4. Needs-attention items (stale goals, overdue reading)
    for (const item of needsAttention) {
      const entityKey = `${item.entityType}:${item.entityId}`
      if (seenEntityIds.has(entityKey)) continue
      seenEntityIds.add(entityKey)

      const dedupeKey = `attention:${entityKey}`
      if (seenDedupeKeys.has(dedupeKey)) continue
      seenDedupeKeys.add(dedupeKey)

      merged.push({
        id: dedupeKey,
        kind: "attention",
        title: item.title,
        summary: item.summary,
        severity: "warning",
        sourceLabel: item.source === "goal" ? "Goals" : "Reading",
        statusLabel: item.meta?.isStale ? "Needs check-in" : "Attention",
        timestamp: item.updatedAt,
        href: item.href,
        unread: false,
        canMarkRead: false,
        canSnooze: false,
        canDismiss: false,
        canRetry: false,
        canMarkReviewed: false,
        canApprove: false,
        dedupeKey
      })
    }

    return merged
      .filter((item) => !removedIds.has(item.id))
      .map((item) => {
        if (!readIds.has(item.id)) return item
        return {
          ...item,
          unread: false,
          canMarkRead: false,
          statusLabel: item.statusLabel === "Unread" || item.statusLabel === "New" ? null : item.statusLabel
        }
      })
      .sort((a, b) => {
        const approvalDelta = (a.kind === "approval" ? 0 : 1) - (b.kind === "approval" ? 0 : 1)
        if (approvalDelta !== 0) return approvalDelta
        const sevDelta = SEVERITY_RANK[a.severity] - SEVERITY_RANK[b.severity]
        if (sevDelta !== 0) return sevDelta
        const unreadDelta = (a.unread ? 0 : 1) - (b.unread ? 0 : 1)
        if (unreadDelta !== 0) return unreadDelta
        return parseTimeMs(b.timestamp) - parseTimeMs(a.timestamp)
      })
  }, [automationItems, companionInbox, needsAttention, notifications, readIds, removedIds])

  const counts = React.useMemo(() => {
    let urgent = 0
    let automations = 0
    let reflections = 0
    let unread = 0
    for (const item of allItems) {
      if (isUrgentItem(item)) urgent += 1
      if (item.kind === "automation") automations += 1
      if (item.kind === "reflection") reflections += 1
      if (item.unread && item.canMarkRead) unread += 1
    }
    return {
      all: allItems.length,
      urgent,
      automations,
      reflections,
      unread
    }
  }, [allItems])

  const filteredItems = React.useMemo(() => {
    return allItems.filter((item) => {
      if (personaFilterId && item.personaId !== personaFilterId) {
        return false
      }
      if (filter === "urgent") return isUrgentItem(item)
      if (filter === "automations") return item.kind === "automation"
      if (filter === "reflections") return item.kind === "reflection"
      return true
    })
  }, [allItems, filter, personaFilterId])

  const visibleItems = React.useMemo(
    () => filteredItems.slice(0, visibleLimit),
    [filteredItems, visibleLimit]
  )

  const remainingCount = Math.max(0, filteredItems.length - visibleItems.length)

  const loadMore = React.useCallback(() => {
    setVisibleLimit((prev) => prev + initialVisibleCount)
  }, [initialVisibleCount])

  const handleSetFilter = React.useCallback(
    (next: HomeTriageFilter) => {
      setFilter(next)
      setVisibleLimit(initialVisibleCount)
    },
    [initialVisibleCount]
  )

  const markRead = React.useCallback(
    async (item: HomeTriageItem) => {
      if (item.notificationId == null) return
      setActionError(null)
      setReadIds((prev) => new Set(prev).add(item.id))
      setItemBusy(item.id, true)
      try {
        await markNotificationsRead([item.notificationId])
      } catch (err) {
        setReadIds((prev) => {
          const next = new Set(prev)
          next.delete(item.id)
          return next
        })
        setActionError(
          err instanceof Error ? err.message : "Could not mark notification as read."
        )
      } finally {
        setItemBusy(item.id, false)
      }
    },
    [setItemBusy]
  )

  const markAllRead = React.useCallback(async () => {
    const targets = filteredItems.filter(
      (item) => item.unread && item.notificationId != null
    )
    if (targets.length === 0) return
    const notificationIds = targets.map((item) => item.notificationId as number)
    const itemIds = targets.map((item) => item.id)

    setActionError(null)
    setReadIds((prev) => {
      const next = new Set(prev)
      itemIds.forEach((id) => next.add(id))
      return next
    })
    try {
      await markNotificationsRead(notificationIds)
      setStatusNotice(`Marked ${notificationIds.length} notifications as read.`)
    } catch (err) {
      setReadIds((prev) => {
        const next = new Set(prev)
        itemIds.forEach((id) => next.delete(id))
        return next
      })
      setActionError(
        err instanceof Error ? err.message : "Could not mark notifications as read."
      )
    }
  }, [filteredItems])

  const snooze = React.useCallback(
    async (item: HomeTriageItem, preset: SnoozePreset) => {
      if (item.notificationId == null) return
      await flushPendingCommit()
      setActionError(null)
      const minutes = computeSnoozeMinutes(preset)
      const presetLabel =
        preset === "15m" ? "15 minutes" : preset === "1h" ? "1 hour" : "tomorrow at 9:00 AM"

      setRemovedIds((prev) => new Set(prev).add(item.id))
      setItemBusy(item.id, true)
      try {
        await snoozeNotification(item.notificationId, minutes)
        setPendingUndo({
          item,
          action: "snooze",
          message: `Snoozed "${item.title}" for ${presetLabel}.`
        })
      } catch (err) {
        setRemovedIds((prev) => {
          const next = new Set(prev)
          next.delete(item.id)
          return next
        })
        setActionError(
          err instanceof Error ? err.message : "Could not snooze notification."
        )
      } finally {
        setItemBusy(item.id, false)
      }
    },
    [flushPendingCommit, setItemBusy]
  )

  const dismiss = React.useCallback(
    async (item: HomeTriageItem) => {
      if (!item.canDismiss) return
      await flushPendingCommit()
      setActionError(null)
      setRemovedIds((prev) => new Set(prev).add(item.id))

      const commit = async () => {
        try {
          if (item.notificationId != null) {
            await dismissNotification(item.notificationId)
          } else if (item.resultId) {
            await updateScheduledTaskResultReview(item.resultId, {
              review_state: "dismissed"
            })
          }
        } catch (err) {
          setRemovedIds((prev) => {
            const next = new Set(prev)
            next.delete(item.id)
            return next
          })
          setActionError(
            err instanceof Error ? err.message : "Could not dismiss item."
          )
        }
      }

      const timerId = setTimeout(() => {
        const current = pendingCommitRef.current
        if (current && current.itemId === item.id) {
          pendingCommitRef.current = null
          setPendingUndo(null)
          void current.commit()
        }
      }, undoTimeoutMs)

      pendingCommitRef.current = { itemId: item.id, timerId, commit }
      setPendingUndo({
        item,
        action: "dismiss",
        message: `Dismissed "${item.title}".`
      })
    },
    [flushPendingCommit, undoTimeoutMs]
  )

  const undoLastAction = React.useCallback(async () => {
    const current = pendingUndo
    if (!current) return

    if (current.action === "dismiss") {
      if (pendingCommitRef.current?.itemId === current.item.id) {
        if (pendingCommitRef.current.timerId !== null) {
          clearTimeout(pendingCommitRef.current.timerId)
        }
        pendingCommitRef.current = null
      }
      setRemovedIds((prev) => {
        const next = new Set(prev)
        next.delete(current.item.id)
        return next
      })
      setPendingUndo(null)
      return
    }

    if (current.action === "snooze" && current.item.notificationId != null) {
      setActionError(null)
      try {
        await cancelNotificationSnooze(current.item.notificationId)
        setRemovedIds((prev) => {
          const next = new Set(prev)
          next.delete(current.item.id)
          return next
        })
        setPendingUndo(null)
      } catch (err) {
        setActionError(
          err instanceof Error ? err.message : "Could not cancel snooze."
        )
      }
    }
  }, [pendingUndo])

  const retryAutomation = React.useCallback(
    async (item: HomeTriageItem) => {
      if (!item.definitionId) return
      setActionError(null)
      setItemBusy(item.id, true)
      try {
        await createScheduledTaskRun(item.definitionId)
        setStatusNotice(`Queued a retry run for "${item.title}".`)
        onRefresh?.()
      } catch (err) {
        setActionError(
          err instanceof Error ? err.message : "Could not queue a retry run."
        )
      } finally {
        setItemBusy(item.id, false)
      }
    },
    [onRefresh, setItemBusy]
  )

  const markAutomationReviewed = React.useCallback(
    async (item: HomeTriageItem) => {
      if (!item.resultId) return
      setActionError(null)
      setRemovedIds((prev) => new Set(prev).add(item.id))
      setItemBusy(item.id, true)
      try {
        await updateScheduledTaskResultReview(item.resultId, {
          review_state: "read"
        })
        setStatusNotice(`Marked "${item.title}" as reviewed.`)
      } catch (err) {
        setRemovedIds((prev) => {
          const next = new Set(prev)
          next.delete(item.id)
          return next
        })
        setActionError(
          err instanceof Error ? err.message : "Could not mark result as reviewed."
        )
      } finally {
        setItemBusy(item.id, false)
      }
    },
    [setItemBusy]
  )

  const resolveApproval = React.useCallback(
    async (item: HomeTriageItem, decision: "approve" | "reject") => {
      setActionError(null)
      setItemBusy(item.id, true)
      try {
        if (onApprovalDecision) {
          await onApprovalDecision(item, decision)
        } else if (item.notificationId != null) {
          await markNotificationsRead([item.notificationId])
          await dismissNotification(item.notificationId)
        }
        setRemovedIds((prev) => new Set(prev).add(item.id))
        setStatusNotice(
          decision === "approve"
            ? `Approved "${item.title}".`
            : `Rejected "${item.title}".`
        )
      } catch (err) {
        setActionError(
          err instanceof Error ? err.message : "Could not submit decision."
        )
      } finally {
        setItemBusy(item.id, false)
      }
    },
    [onApprovalDecision, setItemBusy]
  )

  return {
    filter,
    setFilter: handleSetFilter,
    personaFilterId,
    setPersonaFilterId,
    allItems,
    filteredItems,
    visibleItems,
    counts,
    hasMore: remainingCount > 0,
    remainingCount,
    loadMore,
    busyIds,
    actionError,
    clearActionError: () => setActionError(null),
    statusNotice,
    clearStatusNotice: () => setStatusNotice(null),
    pendingUndo,
    markRead,
    markAllRead,
    snooze,
    dismiss,
    undoLastAction,
    retryAutomation,
    markAutomationReviewed,
    resolveApproval
  }
}
