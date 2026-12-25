import React from "react"
import { Link } from "react-router-dom"
import {
  BookOpen,
  CheckCircle2,
  MessageSquare,
  Plus,
  StickyNote,
  Target
} from "lucide-react"

import {
  setCompanionGoalStatus,
  updateCompanionGoal
} from "@/services/companion"
import type {
  CompanionHomeItem,
  CompanionHomeSnapshot
} from "@/services/companion-home"
import { formatRelativeHomeTimestamp } from "./utils/time"

export type ContinueWorkingTab = "all" | "chats" | "reading" | "notes" | "goals"

export type HomeRecentChatItem = {
  id: string
  title: string
  updatedAt: string | null
}

type ContinueWorkingPanelProps = {
  items: CompanionHomeItem[]
  goals: CompanionHomeItem[]
  readingItems: CompanionHomeItem[]
  recentChats: HomeRecentChatItem[]
  degradedSources: CompanionHomeSnapshot["degradedSources"]
  personalizationEnabled: boolean
  canEnablePersonalization: boolean
  enablingPersonalization?: boolean
  onEnablePersonalization?: () => void
  onGoalMutated?: () => void
  onRetry?: () => void
}

const TABS: Array<{ id: ContinueWorkingTab; label: string }> = [
  { id: "all", label: "All" },
  { id: "chats", label: "Chats" },
  { id: "reading", label: "Reading" },
  { id: "notes", label: "Notes" },
  { id: "goals", label: "Goals" }
]

const MAX_ROWS_PER_TAB = 6

type DisplayRow = {
  key: string
  entityId: string
  kind: "chat" | "reading" | "note" | "goal"
  title: string
  summary: string
  timestamp: string | null
  href: string
  progressCount?: number
  targetCount?: number
}

const kindIcon = (kind: DisplayRow["kind"]) => {
  if (kind === "chat") return MessageSquare
  if (kind === "reading") return BookOpen
  if (kind === "note") return StickyNote
  return Target
}

const kindLabel = (kind: DisplayRow["kind"]): string => {
  if (kind === "chat") return "Chat"
  if (kind === "reading") return "Reading"
  if (kind === "note") return "Note"
  return "Goal"
}

export function ContinueWorkingPanel({
  items,
  goals,
  readingItems,
  recentChats,
  degradedSources,
  personalizationEnabled,
  canEnablePersonalization,
  enablingPersonalization = false,
  onEnablePersonalization,
  onGoalMutated,
  onRetry
}: ContinueWorkingPanelProps) {
  const [activeTab, setActiveTab] = React.useState<ContinueWorkingTab>("all")
  const [busyGoalIds, setBusyGoalIds] = React.useState<ReadonlySet<string>>(() => new Set())
  const [completedGoalIds, setCompletedGoalIds] = React.useState<ReadonlySet<string>>(
    () => new Set()
  )
  const [progressOverrides, setProgressOverrides] = React.useState<Record<string, number>>({})
  const [mutationError, setMutationError] = React.useState<string | null>(null)

  const chatRows = React.useMemo<DisplayRow[]>(
    () =>
      recentChats.map((chat) => ({
        key: `chat:${chat.id}`,
        entityId: chat.id,
        kind: "chat",
        title: chat.title || "Untitled chat",
        summary: "Continue conversation",
        timestamp: chat.updatedAt,
        href: `/chat?serverChatId=${encodeURIComponent(chat.id)}`
      })),
    [recentChats]
  )

  const readingRows = React.useMemo<DisplayRow[]>(
    () =>
      readingItems.map((item) => ({
        key: `reading:${item.entityId}`,
        entityId: item.entityId,
        kind: "reading",
        title: item.title,
        summary: item.summary,
        timestamp: item.updatedAt,
        href: item.href || `/collections?item=${encodeURIComponent(item.entityId)}`
      })),
    [readingItems]
  )

  const noteRows = React.useMemo<DisplayRow[]>(
    () =>
      items
        .filter((item) => item.source === "note")
        .map((item) => ({
          key: `note:${item.entityId}`,
          entityId: item.entityId,
          kind: "note",
          title: item.title,
          summary: item.summary,
          timestamp: item.updatedAt,
          href: item.href || `/notes?note=${encodeURIComponent(item.entityId)}`
        })),
    [items]
  )

  const goalRows = React.useMemo<DisplayRow[]>(
    () =>
      goals
        .filter((goal) => !completedGoalIds.has(goal.entityId))
        .map((goal) => {
          const current =
            progressOverrides[goal.entityId] ?? goal.meta?.completedCount ?? 0
          const target = goal.meta?.targetCount
          const summary =
            target != null
              ? `${current} / ${target} complete`
              : goal.summary
          return {
            key: `goal:${goal.entityId}`,
            entityId: goal.entityId,
            kind: "goal" as const,
            title: goal.title,
            summary,
            timestamp: goal.updatedAt,
            href: goal.href || `/companion?section=goals&id=${encodeURIComponent(goal.entityId)}`,
            progressCount: current,
            targetCount: target
          }
        }),
    [completedGoalIds, goals, progressOverrides]
  )

  const allRows = React.useMemo<DisplayRow[]>(() => {
    const combined = [...chatRows, ...readingRows, ...noteRows, ...goalRows]
    const seen = new Set<string>()
    return combined
      .filter((row) => {
        if (seen.has(row.key)) return false
        seen.add(row.key)
        return true
      })
      .sort((a, b) => {
        const aTime = a.timestamp ? Date.parse(a.timestamp) : 0
        const bTime = b.timestamp ? Date.parse(b.timestamp) : 0
        return (Number.isFinite(bTime) ? bTime : 0) - (Number.isFinite(aTime) ? aTime : 0)
      })
  }, [chatRows, goalRows, noteRows, readingRows])

  const counts: Record<ContinueWorkingTab, number> = {
    all: allRows.length,
    chats: chatRows.length,
    reading: readingRows.length,
    notes: noteRows.length,
    goals: goalRows.length
  }

  const visibleRows = React.useMemo(() => {
    const source =
      activeTab === "chats"
        ? chatRows
        : activeTab === "reading"
          ? readingRows
          : activeTab === "notes"
            ? noteRows
            : activeTab === "goals"
              ? goalRows
              : allRows
    return source.slice(0, MAX_ROWS_PER_TAB)
  }, [activeTab, allRows, chatRows, goalRows, noteRows, readingRows])

  const handleGoalCheckIn = async (row: DisplayRow) => {
    const nextProgress = (row.progressCount ?? 0) + 1
    setMutationError(null)
    setBusyGoalIds((prev) => new Set(prev).add(row.entityId))
    setProgressOverrides((prev) => ({ ...prev, [row.entityId]: nextProgress }))
    try {
      await updateCompanionGoal(row.entityId, {
        progress: { completed_count: nextProgress }
      })
      onGoalMutated?.()
    } catch (err) {
      setProgressOverrides((prev) => {
        const copy = { ...prev }
        delete copy[row.entityId]
        return copy
      })
      setMutationError(
        err instanceof Error ? err.message : "Could not update goal progress."
      )
    } finally {
      setBusyGoalIds((prev) => {
        const next = new Set(prev)
        next.delete(row.entityId)
        return next
      })
    }
  }

  const handleGoalComplete = async (row: DisplayRow) => {
    setMutationError(null)
    setBusyGoalIds((prev) => new Set(prev).add(row.entityId))
    setCompletedGoalIds((prev) => new Set(prev).add(row.entityId))
    try {
      await setCompanionGoalStatus(row.entityId, "completed")
      onGoalMutated?.()
    } catch (err) {
      setCompletedGoalIds((prev) => {
        const next = new Set(prev)
        next.delete(row.entityId)
        return next
      })
      setMutationError(
        err instanceof Error ? err.message : "Could not mark goal completed."
      )
    } finally {
      setBusyGoalIds((prev) => {
        const next = new Set(prev)
        next.delete(row.entityId)
        return next
      })
    }
  }

  const showGoalsOptIn =
    activeTab === "goals" && !personalizationEnabled && goalRows.length === 0

  const isDegradedForTab =
    (activeTab === "reading" && degradedSources.includes("reading")) ||
    (activeTab === "notes" && degradedSources.includes("notes")) ||
    (activeTab === "goals" && personalizationEnabled && degradedSources.includes("workspace"))

  const footerLink =
    activeTab === "chats"
      ? { to: "/chat", label: "Open Chat workspace →" }
      : activeTab === "reading"
        ? { to: "/collections", label: "Open Reading Lists →" }
        : activeTab === "notes"
          ? { to: "/notes", label: "Open Notes →" }
          : activeTab === "goals"
            ? { to: "/companion?section=goals", label: "Open Companion Memory & Goals →" }
            : { to: "/companion?section=goals", label: "Companion Memory & Goals →" }

  return (
    <section
      className="flex min-w-0 flex-col gap-3 rounded-xl border border-border bg-surface p-4"
      data-testid="home-continue-working"
      aria-labelledby="home-continue-working-heading"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h2
            id="home-continue-working-heading"
            className="m-0 text-base font-semibold text-text"
          >
            Continue Working
          </h2>
          <span className="rounded-full border border-border bg-bg px-2 py-0.5 text-xs font-medium tabular-nums text-text-muted">
            {counts[activeTab]}
          </span>
        </div>
        <Link
          to={footerLink.to}
          className="text-xs font-medium text-primary no-underline hover:underline"
        >
          {footerLink.label}
        </Link>
      </div>

      {/* Category tabs */}
      <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="Continue Working categories">
        {TABS.map((tab) => {
          const isActive = activeTab === tab.id
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              data-testid={`continue-working-tab-${tab.id}`}
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                isActive
                  ? "bg-primaryStrong text-primary-strong-foreground"
                  : "border border-border bg-bg text-text-muted hover:bg-surface2 hover:text-text"
              }`}
            >
              <span>{tab.label}</span>
              <span
                className={`tabular-nums text-[11px] ${
                  isActive ? "text-primary-strong-foreground/85" : "text-text-subtle"
                }`}
              >
                {counts[tab.id]}
              </span>
            </button>
          )
        })}
      </div>

      {mutationError ? (
        <div role="alert" className="rounded-lg border border-danger/45 bg-danger/10 px-3 py-2 text-xs text-text">
          {mutationError}
        </div>
      ) : null}

      {isDegradedForTab && visibleRows.length === 0 ? (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-warn/35 bg-warn/10 px-3 py-2.5 text-xs">
          <span className="text-text-muted">
            This source is temporarily unavailable.
          </span>
          {onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="rounded-md border border-border bg-surface px-2.5 py-1 font-medium text-text hover:bg-surface2"
            >
              Retry
            </button>
          ) : null}
        </div>
      ) : showGoalsOptIn ? (
        <div
          className="rounded-lg border border-border bg-bg p-4"
          data-testid="continue-working-goals-opt-in"
        >
          <p className="m-0 text-sm font-medium text-text">
            Derived goals require Personalization
          </p>
          <p className="mb-0 mt-1 text-xs leading-5 text-text-muted">
            Enable Personalization to track goals, reflections, and knowledge cards in Companion Memory &amp; Goals. Your chats, reading queue, and notes remain available without it.
          </p>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {canEnablePersonalization && onEnablePersonalization ? (
              <button
                type="button"
                disabled={enablingPersonalization}
                onClick={onEnablePersonalization}
                className="rounded-md bg-primaryStrong px-3 py-1.5 text-xs font-medium text-primary-strong-foreground transition-opacity hover:opacity-95 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {enablingPersonalization ? "Enabling..." : "Enable Personalization"}
              </button>
            ) : null}
            <Link
              to="/companion?section=goals"
              className="rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text no-underline hover:bg-surface2"
            >
              Open Companion Memory &amp; Goals
            </Link>
          </div>
        </div>
      ) : visibleRows.length === 0 ? (
        <div className="rounded-lg border border-dashed border-border bg-bg px-4 py-5 text-center">
          <p className="m-0 text-xs text-text-muted">
            {activeTab === "chats"
              ? "No recent conversations yet. Start a new chat to build history."
              : activeTab === "reading"
                ? "Your reading list is clear."
                : activeTab === "notes"
                  ? "No recent notes yet."
                  : activeTab === "goals"
                    ? "No active goals yet. Create one in Companion Memory & Goals."
                    : "Start a chat, save an article to Reading, or capture a note to see active threads here."}
          </p>
        </div>
      ) : (
        <ul className="m-0 flex list-none flex-col gap-2 p-0" data-testid="continue-working-list">
          {visibleRows.map((row) => {
            const Icon = kindIcon(row.kind)
            const timeInfo = formatRelativeHomeTimestamp(row.timestamp)
            const busy = busyGoalIds.has(row.entityId)

            return (
              <li
                key={row.key}
                data-testid={`continue-working-row-${row.key}`}
                className="flex min-w-0 items-start justify-between gap-3 rounded-lg border border-border bg-bg px-3 py-2.5 transition-colors hover:border-primary/35"
              >
                <div className="flex min-w-0 flex-1 items-start gap-2.5">
                  <Icon
                    className="mt-0.5 size-4 shrink-0 text-text-muted"
                    aria-hidden="true"
                  />
                  <div className="min-w-0 flex-1">
                    <Link
                      to={row.href}
                      className="block min-w-0 break-words text-sm font-medium text-text [overflow-wrap:anywhere] line-clamp-2 no-underline hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      {row.title}
                    </Link>
                    <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-text-muted">
                      <span className="rounded border border-border bg-surface px-1.5 py-0.5 text-[11px]">
                        {kindLabel(row.kind)}
                      </span>
                      {row.summary ? (
                        <span className="min-w-0 truncate">{row.summary}</span>
                      ) : null}
                      {timeInfo ? (
                        <time
                          dateTime={timeInfo.dateTime}
                          title={timeInfo.title}
                          className="shrink-0 text-[11px] text-text-subtle"
                        >
                          {timeInfo.label}
                        </time>
                      ) : null}
                    </div>
                  </div>
                </div>

                {row.kind === "goal" ? (
                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleGoalCheckIn(row)}
                      aria-label={`Check in on ${row.title}`}
                      className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      <Plus className="size-3" aria-hidden="true" />
                      <span>+1</span>
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleGoalComplete(row)}
                      aria-label={`Mark ${row.title} done`}
                      className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-xs font-medium text-text-muted transition-colors hover:bg-surface2 hover:text-text disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      <CheckCircle2 className="size-3" aria-hidden="true" />
                      <span className="hidden sm:inline">Done</span>
                    </button>
                  </div>
                ) : null}
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
