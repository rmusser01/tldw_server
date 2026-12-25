import type { ReadingItemSummary } from "@/types/collections"

import {
  fetchCompanionWorkspaceSnapshot,
  type CompanionActivityItem,
  type CompanionGoal,
  type CompanionNotification
} from "@/services/companion"
import { listNotifications } from "@/services/notifications"
import { tldwClient } from "@/services/tldw/TldwApiClient"

export type CompanionHomeSurface = "options" | "sidepanel"

export type CompanionHomeSource =
  | "canonical_inbox"
  | "goal"
  | "reading"
  | "note"
  | "scheduled_task"
  | "chat"

export type CompanionHomeEntityType =
  | "notification"
  | "goal"
  | "reading_item"
  | "note"
  | "scheduled_task_result"
  | "chat"

export type CompanionHomeDegradedSource = "workspace" | "reading" | "notes" | "notifications"

export type CompanionHomeItem = {
  id: string
  entityId: string
  entityType: CompanionHomeEntityType
  source: CompanionHomeSource
  title: string
  summary: string
  updatedAt: string | null
  href?: string
  /** Optional metadata for inline goal check-ins or notification triage. */
  meta?: {
    notificationId?: number
    severity?: string
    readAt?: string | null
    linkType?: string | null
    goalStatus?: string
    completedCount?: number
    targetCount?: number
    readingStatus?: string
    isStale?: boolean
  }
}

export type CompanionHomeSnapshot = {
  surface: CompanionHomeSurface
  inbox: CompanionHomeItem[]
  needsAttention: CompanionHomeItem[]
  resumeWork: CompanionHomeItem[]
  continueWorking: CompanionHomeItem[]
  goalsFocus: CompanionHomeItem[]
  recentActivity: CompanionHomeItem[]
  readingQueue: CompanionHomeItem[]
  degradedSources: CompanionHomeDegradedSource[]
  summary: {
    activityCount: number
    inboxCount: number
    needsAttentionCount: number
    resumeWorkCount: number
    continueWorkingCount: number
  }
}

type NormalizedNoteEntry = {
  id: string
  title: string
  summary: string
  updatedAt: string | null
  completed: boolean
}

const STALE_AGE_MS = 7 * 24 * 60 * 60 * 1000

const toNonEmptyString = (value: unknown): string | null => {
  if (typeof value !== "string") return null
  const trimmed = value.trim()
  return trimmed.length > 0 ? trimmed : null
}

const toTimestamp = (value: string | null | undefined): number | null => {
  if (!value) return null
  const next = Date.parse(value)
  return Number.isFinite(next) ? next : null
}

const isStale = (value: string | null | undefined): boolean => {
  const timestamp = toTimestamp(value)
  if (timestamp == null) return true
  return Date.now() - timestamp >= STALE_AGE_MS
}

const getGoalCounts = (goal: CompanionGoal): { completed?: number; target?: number } => {
  const completed = Number(goal.progress?.completed_count)
  const target =
    Number(goal.config?.target_count) ||
    Number(goal.progress?.target_count) ||
    Number(goal.progress?.target)
  return {
    completed: Number.isFinite(completed) ? completed : undefined,
    target: Number.isFinite(target) && target > 0 ? target : undefined
  }
}

const summarizeGoalProgress = (goal: CompanionGoal): string => {
  const { completed, target } = getGoalCounts(goal)

  if (completed !== undefined && target !== undefined) {
    return `${completed} / ${target} complete`
  }
  if (completed !== undefined) {
    return `${completed} completed`
  }
  return goal.description?.trim() || "Progress needs an explicit update."
}

const hasMeaningfulGoalProgress = (goal: CompanionGoal): boolean => {
  const progress = goal.progress || {}
  return Object.values(progress).some((value) => {
    if (typeof value === "number") {
      return Number.isFinite(value) && value > 0
    }
    if (typeof value === "string") {
      return value.trim().length > 0
    }
    if (typeof value === "boolean") {
      return value
    }
    return false
  })
}

const isOpenReadingItem = (item: ReadingItemSummary): boolean =>
  item.status === "saved" || item.status === "reading" || typeof item.status === "undefined"

const normalizeInboxEntityType = (
  notification: CompanionNotification
): CompanionHomeEntityType => {
  const linkType = String(notification.link_type || "").toLowerCase()
  if (linkType.includes("goal")) return "goal"
  if (linkType.includes("reading")) return "reading_item"
  if (linkType.includes("note") || linkType.includes("document")) return "note"
  return "notification"
}

const routeForEntityType = (
  surface: CompanionHomeSurface,
  entityType: CompanionHomeEntityType,
  entityId?: string | null,
  options?: { linkType?: string | null; notificationId?: number }
): string | undefined => {
  if (surface === "sidepanel") {
    if (entityType === "reading_item" || entityType === "note") {
      return undefined
    }
    return "/companion"
  }

  const normalizedId = typeof entityId === "string" ? entityId.trim() : ""
  const encodedId = normalizedId ? encodeURIComponent(normalizedId) : ""
  if (entityType === "reading_item") {
    return encodedId ? `/collections?item=${encodedId}` : "/collections"
  }
  if (entityType === "note") {
    return encodedId ? `/notes?note=${encodedId}` : "/notes"
  }
  if (entityType === "goal") {
    return encodedId ? `/companion?section=goals&id=${encodedId}` : "/companion?section=goals"
  }
  if (entityType === "chat") {
    return encodedId ? `/chat?serverChatId=${encodedId}` : "/chat"
  }
  const linkType = String(options?.linkType || "").toLowerCase()
  if (linkType.includes("reflection")) {
    return encodedId
      ? `/companion?section=reflections&id=${encodedId}`
      : "/companion?section=reflections"
  }
  if (linkType.includes("knowledge")) {
    return encodedId
      ? `/companion?section=knowledge&id=${encodedId}`
      : "/companion?section=knowledge"
  }
  const notifId = options?.notificationId != null ? encodeURIComponent(String(options.notificationId)) : encodedId
  return notifId ? `/notifications?selected=${notifId}` : "/notifications"
}

const buildInboxItem = (
  surface: CompanionHomeSurface,
  notification: CompanionNotification
): CompanionHomeItem => {
  const entityType = normalizeInboxEntityType(notification)
  const entityId = notification.link_id || String(notification.id)
  return {
    id: `inbox:${notification.id}`,
    entityId,
    entityType,
    source: "canonical_inbox",
    title: notification.title,
    summary: notification.message,
    updatedAt: notification.created_at || null,
    href: routeForEntityType(surface, entityType, entityId, {
      linkType: notification.link_type,
      notificationId: notification.id
    }),
    meta: {
      notificationId: notification.id,
      severity: notification.severity,
      readAt: notification.read_at ?? null,
      linkType: notification.link_type ?? null
    }
  }
}

const buildGoalItem = (
  surface: CompanionHomeSurface,
  goal: CompanionGoal
): CompanionHomeItem => {
  const { completed, target } = getGoalCounts(goal)
  return {
    id: `goal:${goal.id}`,
    entityId: goal.id,
    entityType: "goal",
    source: "goal",
    title: goal.title,
    summary: summarizeGoalProgress(goal),
    updatedAt: goal.updated_at || goal.created_at || null,
    href: routeForEntityType(surface, "goal", goal.id),
    meta: {
      goalStatus: goal.status,
      completedCount: completed,
      targetCount: target,
      isStale: !hasMeaningfulGoalProgress(goal) || isStale(goal.updated_at)
    }
  }
}

const buildReadingItem = (
  surface: CompanionHomeSurface,
  item: ReadingItemSummary
): CompanionHomeItem => ({
  id: `reading:${item.id}`,
  entityId: item.id,
  entityType: "reading_item",
  source: "reading",
  title: item.title,
  summary: item.summary || item.domain || item.url || "Saved for later reading.",
  updatedAt: item.updated_at || item.created_at || null,
  href: routeForEntityType(surface, "reading_item", item.id),
  meta: {
    readingStatus: item.status,
    isStale: item.status === "saved" && isStale(item.updated_at || item.created_at)
  }
})

const buildNoteItem = (
  surface: CompanionHomeSurface,
  note: NormalizedNoteEntry
): CompanionHomeItem => ({
  id: `note:${note.id}`,
  entityId: note.id,
  entityType: "note",
  source: "note",
  title: note.title,
  summary: note.summary,
  updatedAt: note.updatedAt,
  href: routeForEntityType(surface, "note", note.id),
  meta: {
    isStale: !note.completed && isStale(note.updatedAt)
  }
})

const normalizeActivityEntityType = (
  activity: CompanionActivityItem
): CompanionHomeEntityType => {
  const sourceType = String(activity.source_type || "").toLowerCase()
  if (sourceType.includes("goal")) return "goal"
  if (sourceType.includes("reading")) return "reading_item"
  if (sourceType.includes("note") || sourceType.includes("document")) return "note"
  return "notification"
}

const sourceForEntityType = (
  entityType: CompanionHomeEntityType
): CompanionHomeSource => {
  if (entityType === "goal") return "goal"
  if (entityType === "reading_item") return "reading"
  if (entityType === "note") return "note"
  return "canonical_inbox"
}

const titleCaseToken = (value: string): string =>
  value.length > 0 ? value[0].toUpperCase() + value.slice(1) : value

const humanizeActivityEvent = (value: string): string => {
  const normalized = toNonEmptyString(value)
  if (!normalized) return "Recent activity"
  return normalized
    .split(/[._-]/)
    .filter(Boolean)
    .map(titleCaseToken)
    .join(" ")
}

const buildActivityItem = (
  surface: CompanionHomeSurface,
  activity: CompanionActivityItem
): CompanionHomeItem => {
  const entityType = normalizeActivityEntityType(activity)
  const entityId = activity.source_id || activity.id
  const metadata =
    activity.metadata && typeof activity.metadata === "object" ? activity.metadata : {}

  return {
    id: `activity:${activity.id}`,
    entityId,
    entityType,
    source: sourceForEntityType(entityType),
    title:
      toNonEmptyString((metadata as Record<string, unknown>).title) ||
      toNonEmptyString((metadata as Record<string, unknown>).page_title) ||
      humanizeActivityEvent(activity.event_type),
    summary:
      toNonEmptyString((metadata as Record<string, unknown>).summary) ||
      toNonEmptyString((metadata as Record<string, unknown>).selection) ||
      toNonEmptyString((metadata as Record<string, unknown>).page_url) ||
      "Recent companion activity.",
    updatedAt: activity.created_at || null,
    href: routeForEntityType(surface, entityType, entityId, {
      linkType: activity.source_type
    })
  }
}

const collectAmbiguousInboxEntityIds = (items: CompanionHomeItem[]): Set<string> => {
  const entityTypesById = new Map<string, Set<CompanionHomeEntityType>>()

  items.forEach((item) => {
    const observedTypes =
      entityTypesById.get(item.entityId) ?? new Set<CompanionHomeEntityType>()
    observedTypes.add(item.entityType)
    entityTypesById.set(item.entityId, observedTypes)
  })

  return new Set(
    [...entityTypesById.entries()]
      .filter(([, observedTypes]) => observedTypes.size > 1)
      .map(([entityId]) => entityId)
  )
}

const buildEntityKeySet = (items: CompanionHomeItem[]): Set<string> => {
  const keys = new Set<string>()
  const ambiguousEntityIds = collectAmbiguousInboxEntityIds(items)

  items.forEach((item) => {
    keys.add(`${item.entityType}:${item.entityId}`)
    if (ambiguousEntityIds.has(item.entityId)) {
      keys.add(`any:${item.entityId}`)
    }
  })
  return keys
}

const shouldSuppressDerivedItem = (
  item: Pick<CompanionHomeItem, "entityId" | "entityType">,
  suppressedKeys: Set<string>
): boolean => {
  return (
    suppressedKeys.has(`${item.entityType}:${item.entityId}`) ||
    suppressedKeys.has(`any:${item.entityId}`)
  )
}

const dedupeItemsByEntity = (items: CompanionHomeItem[]): CompanionHomeItem[] => {
  const seen = new Set<string>()
  const out: CompanionHomeItem[] = []
  for (const item of items) {
    const key = `${item.entityType}:${item.entityId}`
    if (seen.has(key)) continue
    seen.add(key)
    out.push(item)
  }
  return out
}

const normalizeNoteEntries = (payload: unknown): NormalizedNoteEntry[] => {
  const rawItems = Array.isArray((payload as { items?: unknown[] } | null)?.items)
    ? ((payload as { items: unknown[] }).items)
    : Array.isArray(payload)
      ? payload
      : []

  return rawItems
    .map((item) => {
      if (!item || typeof item !== "object" || Array.isArray(item)) {
        return null
      }

      const record = item as Record<string, unknown>
      const id =
        toNonEmptyString(record.id) ||
        toNonEmptyString(record.note_id) ||
        toNonEmptyString(record.uuid)
      if (!id) return null

      const title =
        toNonEmptyString(record.title) ||
        toNonEmptyString(record.name) ||
        "Untitled note"
      const content =
        toNonEmptyString(record.summary) ||
        toNonEmptyString(record.content) ||
        toNonEmptyString(record.text) ||
        "Unfinished note."
      const status = String(record.status || "").toLowerCase()
      const completed =
        record.completed === true ||
        record.is_finished === true ||
        status === "complete" ||
        status === "completed" ||
        status === "done" ||
        status === "archived"
      const updatedAt =
        toNonEmptyString(record.updated_at) ||
        toNonEmptyString(record.modified_at) ||
        toNonEmptyString(record.last_modified_at) ||
        toNonEmptyString(record.created_at)

      return {
        id,
        title,
        summary: content,
        updatedAt,
        completed
      }
    })
    .filter((item): item is NormalizedNoteEntry => item !== null)
}

export const fetchCompanionHomeSnapshot = async (
  surface: CompanionHomeSurface,
  {
    companionAvailable = true,
    fetchStandaloneNotifications = false
  }: { companionAvailable?: boolean; fetchStandaloneNotifications?: boolean } = {}
): Promise<CompanionHomeSnapshot> => {
  const degradedSources: CompanionHomeDegradedSource[] = companionAvailable ? [] : ["workspace"]

  const [workspaceResult, readingResult, notesResult, standaloneNotificationsResult] =
    await Promise.allSettled([
      companionAvailable ? fetchCompanionWorkspaceSnapshot() : Promise.resolve(null),
      tldwClient.getReadingList({
        page: 1,
        size: 25,
        status: ["saved", "reading"]
      }),
      tldwClient.listNotes({
        page: 1,
        results_per_page: 25,
        include_keywords: false
      }),
      !companionAvailable && fetchStandaloneNotifications
        ? listNotifications({ limit: 50, offset: 0, include_archived: false })
        : Promise.resolve(null)
    ])

  const workspace =
    workspaceResult.status === "fulfilled"
      ? workspaceResult.value
      : (degradedSources.push("workspace"), null)
  const readingItems =
    readingResult.status === "fulfilled"
      ? readingResult.value.items
      : (degradedSources.push("reading"), [])
  const noteEntries =
    notesResult.status === "fulfilled"
      ? normalizeNoteEntries(notesResult.value)
      : (degradedSources.push("notes"), [])

  const rawNotifications: CompanionNotification[] = Array.isArray(workspace?.inbox)
    ? workspace.inbox
    : standaloneNotificationsResult.status === "fulfilled" &&
        Array.isArray(standaloneNotificationsResult.value?.items)
      ? standaloneNotificationsResult.value.items
      : []

  if (
    !companionAvailable &&
    fetchStandaloneNotifications &&
    standaloneNotificationsResult.status === "rejected"
  ) {
    degradedSources.push("notifications")
  }

  const inbox = rawNotifications.map((notification) => buildInboxItem(surface, notification))
  const inboxEntityKeys = buildEntityKeySet(inbox)

  const activeGoals = Array.isArray(workspace?.goals)
    ? workspace.goals.filter((goal) => goal.status === "active")
    : []
  const goalItems = activeGoals.map((goal) => buildGoalItem(surface, goal))
  const attentionGoals = goalItems.filter(
    (item) => Boolean(item.meta?.isStale) && !shouldSuppressDerivedItem(item, inboxEntityKeys)
  )

  const openReadingItems = readingItems.filter(isOpenReadingItem)
  const readingQueue = openReadingItems.map((item) => buildReadingItem(surface, item))
  const attentionReading = readingQueue.filter(
    (item) => Boolean(item.meta?.isStale) && !shouldSuppressDerivedItem(item, inboxEntityKeys)
  )

  const openNotes = noteEntries
    .filter((note) => !note.completed)
    .map((note) => buildNoteItem(surface, note))
  const attentionNotes = openNotes.filter(
    (item) => Boolean(item.meta?.isStale) && !shouldSuppressDerivedItem(item, inboxEntityKeys)
  )

  // Single-home deduplication: Needs Attention claims overdue/stale items first;
  // Resume Work holds remaining active threads without duplicating Inbox or Needs Attention.
  const needsAttention = dedupeItemsByEntity([
    ...attentionGoals,
    ...attentionReading,
    ...attentionNotes
  ])
  const attentionEntityKeys = buildEntityKeySet(needsAttention)

  const resumeWork = dedupeItemsByEntity(
    [...goalItems, ...readingQueue, ...openNotes].filter(
      (item) =>
        !shouldSuppressDerivedItem(item, inboxEntityKeys) &&
        !shouldSuppressDerivedItem(item, attentionEntityKeys)
    )
  )

  // Unified non-duplicative Continue Working pool for the WebUI Control Center.
  const continueWorking = dedupeItemsByEntity([
    ...goalItems,
    ...readingQueue,
    ...openNotes
  ]).sort((a, b) => {
    const aTime = toTimestamp(a.updatedAt) ?? 0
    const bTime = toTimestamp(b.updatedAt) ?? 0
    return bTime - aTime
  })

  const goalsFocus = goalItems
  const recentActivity = Array.isArray(workspace?.activity)
    ? workspace.activity.map((activity) => buildActivityItem(surface, activity))
    : []

  return {
    surface,
    inbox,
    needsAttention,
    resumeWork,
    continueWorking,
    goalsFocus,
    recentActivity,
    readingQueue,
    degradedSources,
    summary: {
      activityCount: workspace?.activityTotal ?? 0,
      inboxCount: inbox.length,
      needsAttentionCount: needsAttention.length,
      resumeWorkCount: resumeWork.length,
      continueWorkingCount: continueWorking.length
    }
  }
}
