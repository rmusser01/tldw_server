// @vitest-environment jsdom

import { act, renderHook } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  markNotificationsRead: vi.fn(),
  snoozeNotification: vi.fn(),
  cancelNotificationSnooze: vi.fn(),
  dismissNotification: vi.fn(),
  createScheduledTaskRun: vi.fn(),
  updateScheduledTaskResultReview: vi.fn()
}))

vi.mock("@/services/notifications", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/notifications")>()),
  markNotificationsRead: (...args: unknown[]) => mocks.markNotificationsRead(...args),
  snoozeNotification: (...args: unknown[]) => mocks.snoozeNotification(...args),
  cancelNotificationSnooze: (...args: unknown[]) => mocks.cancelNotificationSnooze(...args),
  dismissNotification: (...args: unknown[]) => mocks.dismissNotification(...args)
}))

vi.mock("@/services/scheduled-tasks-control-plane", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/scheduled-tasks-control-plane")>()),
  createScheduledTaskRun: (...args: unknown[]) => mocks.createScheduledTaskRun(...args),
  updateScheduledTaskResultReview: (...args: unknown[]) =>
    mocks.updateScheduledTaskResultReview(...args)
}))

import {
  computeSnoozeMinutes,
  useHomeTriageStream
} from "../hooks/useHomeTriageStream"

describe("useHomeTriageStream", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.markNotificationsRead.mockResolvedValue({ updated: 1 })
    mocks.snoozeNotification.mockResolvedValue({ task_id: "s1", run_at: "2030-01-01T12:00:00Z" })
    mocks.cancelNotificationSnooze.mockResolvedValue({ cancelled: true, deleted_tasks: 1 })
    mocks.dismissNotification.mockResolvedValue({ dismissed: true })
    mocks.createScheduledTaskRun.mockResolvedValue({ id: "run-99", status: "queued" })
    mocks.updateScheduledTaskResultReview.mockResolvedValue({ id: "res-1", review_state: "read" })
  })

  it("merges, prioritizes, deduplicates, and filters triage items cleanly", () => {
    const { result } = renderHook(() =>
      useHomeTriageStream({
        notifications: [
          {
            id: 10,
            kind: "reminder",
            title: "Read paper notes",
            message: "Due today",
            severity: "info",
            created_at: "2030-01-02T10:00:00Z"
          },
          {
            id: 11,
            kind: "approval_required",
            title: "Approve agent tool access",
            message: "MCP tool wants write permission",
            severity: "warning",
            created_at: "2030-01-02T09:00:00Z"
          },
          {
            id: 99,
            kind: "job_failed",
            title: "Duplicate automation notification",
            message: "Already represented by automationItems",
            severity: "error",
            created_at: "2030-01-02T08:00:00Z"
          }
        ],
        automationItems: [
          {
            id: "auto-1",
            title: "Nightly digest failed",
            summary: "Timeout reaching provider",
            statusLabel: "Needs attention",
            ownerLabel: "Scheduled Tasks",
            href: "/scheduled-tasks?tab=results&run_id=5",
            updatedAt: "2030-01-02T11:00:00Z",
            severity: "error",
            dedupeKey: "def-1:run-5",
            taskId: "def-1",
            resultId: "res-1",
            notificationId: 99,
            retryAvailable: true,
            reviewAvailable: true
          }
        ],
        companionInbox: [
          {
            id: "inbox-ref-1",
            entityId: "ref-1",
            entityType: "reflection",
            source: "canonical_inbox",
            title: "Weekly synthesis ready",
            summary: "3 themes clustered",
            updatedAt: "2030-01-02T07:00:00Z",
            href: "/companion?section=reflections&id=ref-1"
          }
        ],
        needsAttention: []
      })
    )

    // Notification #99 is deduplicated against automation item
    expect(result.current.counts.all).toBe(4)
    expect(result.current.counts.urgent).toBe(2)
    expect(result.current.counts.automations).toBe(1)
    expect(result.current.counts.reflections).toBe(1)

    // Approval comes first, then error automation
    expect(result.current.visibleItems[0].kind).toBe("approval")
    expect(result.current.visibleItems[1].kind).toBe("automation")

    act(() => {
      result.current.setFilter("automations")
    })
    expect(result.current.visibleItems).toHaveLength(1)
    expect(result.current.visibleItems[0].canRetry).toBe(true)
  })

  it("supports optimistic markRead, markAllRead, snooze + undo, dismiss + undo, and retry", async () => {
    vi.useFakeTimers()
    try {
      const onRefresh = vi.fn()
      const { result } = renderHook(() =>
        useHomeTriageStream({
          notifications: [
            {
              id: 21,
              kind: "reminder",
              title: "Check bookmarks",
              message: "3 unread links",
              severity: "info",
              created_at: "2030-01-02T10:00:00Z"
            },
            {
              id: 22,
              kind: "reminder",
              title: "Review summary",
              message: "Ready for review",
              severity: "info",
              created_at: "2030-01-02T09:00:00Z"
            }
          ],
          automationItems: [
            {
              id: "auto-fail",
              title: "Research watcher failed",
              summary: "Network error",
              statusLabel: "Needs attention",
              ownerLabel: "Scheduled Tasks",
              href: "/scheduled-tasks?tab=results",
              updatedAt: "2030-01-02T11:00:00Z",
              severity: "error",
              dedupeKey: "def-fail",
              taskId: "def-fail",
              retryAvailable: true
            }
          ],
          companionInbox: [],
          needsAttention: [],
          undoTimeoutMs: 5000,
          onRefresh
        })
      )

      // Retry automation
      const autoItem = result.current.visibleItems[0]
      await act(async () => {
        await result.current.retryAutomation(autoItem)
      })
      expect(mocks.createScheduledTaskRun).toHaveBeenCalledWith("def-fail")
      expect(onRefresh).toHaveBeenCalledTimes(1)

      // Mark read single notification
      const firstNotif = result.current.visibleItems[1]
      await act(async () => {
        await result.current.markRead(firstNotif)
      })
      expect(mocks.markNotificationsRead).toHaveBeenCalledWith([21])
      expect(result.current.visibleItems.find((i) => i.id === firstNotif.id)?.unread).toBe(false)

      // Dismiss with Undo (restores before timeout without calling API)
      const secondNotif = result.current.visibleItems.find((i) => i.notificationId === 22)!
      await act(async () => {
        await result.current.dismiss(secondNotif)
      })
      expect(result.current.visibleItems.find((i) => i.id === secondNotif.id)).toBeUndefined()
      expect(result.current.pendingUndo?.action).toBe("dismiss")

      await act(async () => {
        await result.current.undoLastAction()
      })
      expect(result.current.visibleItems.find((i) => i.id === secondNotif.id)).toBeDefined()
      expect(mocks.dismissNotification).not.toHaveBeenCalled()

      // Dismiss and let timer commit
      await act(async () => {
        await result.current.dismiss(secondNotif)
      })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5000)
      })
      expect(mocks.dismissNotification).toHaveBeenCalledWith(22)

      // Snooze + Undo cancels server snooze
      await act(async () => {
        await result.current.snooze(firstNotif, "1h")
      })
      expect(mocks.snoozeNotification).toHaveBeenCalledWith(21, 60)
      expect(result.current.pendingUndo?.action).toBe("snooze")

      await act(async () => {
        await result.current.undoLastAction()
      })
      expect(mocks.cancelNotificationSnooze).toHaveBeenCalledWith(21)
    } finally {
      vi.useRealTimers()
    }
  })

  it("computes tomorrow snooze preset to at least 60 minutes", () => {
    const minutes = computeSnoozeMinutes("tomorrow", new Date("2030-01-01T23:30:00"))
    expect(minutes).toBeGreaterThanOrEqual(60)
    expect(computeSnoozeMinutes("15m")).toBe(15)
    expect(computeSnoozeMinutes("1h")).toBe(60)
  })
})
