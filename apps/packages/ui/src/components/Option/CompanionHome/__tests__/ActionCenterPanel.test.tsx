// @vitest-environment jsdom

import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { describe, expect, it, vi } from "vitest"

import { ActionCenterPanel } from "../ActionCenterPanel"
import type { HomeTriageItem } from "../hooks/useHomeTriageStream"

const sampleItems: HomeTriageItem[] = [
  {
    id: "notif-1",
    kind: "approval",
    title: "Approve agent web access",
    summary: "Requested by Research Agent",
    severity: "warning",
    sourceLabel: "Approval",
    statusLabel: "Action required",
    timestamp: "2030-01-02T10:00:00Z",
    href: "/notifications?selected=1",
    unread: true,
    notificationId: 1,
    canMarkRead: true,
    canSnooze: true,
    canDismiss: true,
    canRetry: false,
    canMarkReviewed: false,
    canApprove: true,
    dedupeKey: "notification:1"
  },
  {
    id: "auto-1",
    kind: "automation",
    title: "Daily digest failed",
    summary: "Provider returned 503",
    severity: "error",
    sourceLabel: "Scheduled Tasks",
    statusLabel: "Needs attention",
    timestamp: "2030-01-02T09:00:00Z",
    href: "/scheduled-tasks?tab=results&run_id=9",
    unread: true,
    definitionId: "def-1",
    resultId: "res-1",
    canMarkRead: false,
    canSnooze: false,
    canDismiss: true,
    canRetry: true,
    canMarkReviewed: true,
    canApprove: false,
    dedupeKey: "auto:def-1"
  }
]

describe("ActionCenterPanel", () => {
  it("renders inline triage actions, snooze menu, undo bar, load more, and archive link", () => {
    const onMarkAllRead = vi.fn()
    const onMarkRead = vi.fn()
    const onSnooze = vi.fn()
    const onDismiss = vi.fn()
    const onRetryAutomation = vi.fn()
    const onMarkAutomationReviewed = vi.fn()
    const onResolveApproval = vi.fn()
    const onUndo = vi.fn()
    const onLoadMore = vi.fn()
    const onFilterChange = vi.fn()

    render(
      <MemoryRouter>
        <ActionCenterPanel
          items={sampleItems}
          filter="all"
          onFilterChange={onFilterChange}
          counts={{ all: 8, urgent: 2, automations: 1, reflections: 0, unread: 2 }}
          hasMore={true}
          remainingCount={6}
          onLoadMore={onLoadMore}
          busyIds={new Set()}
          pendingUndo={{
            item: sampleItems[0],
            action: "dismiss",
            message: 'Dismissed "Old alert".'
          }}
          onUndo={onUndo}
          onMarkRead={onMarkRead}
          onMarkAllRead={onMarkAllRead}
          onSnooze={onSnooze}
          onDismiss={onDismiss}
          onRetryAutomation={onRetryAutomation}
          onMarkAutomationReviewed={onMarkAutomationReviewed}
          onResolveApproval={onResolveApproval}
        />
      </MemoryRouter>
    )

    expect(screen.getByRole("heading", { name: "Action Center" })).toBeInTheDocument()
    expect(screen.getByRole("link", { name: /Open full Notifications archive/i })).toHaveAttribute(
      "href",
      "/notifications"
    )

    fireEvent.click(screen.getByTestId("action-center-mark-all-read"))
    expect(onMarkAllRead).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole("button", { name: "Approve" }))
    expect(onResolveApproval).toHaveBeenCalledWith(sampleItems[0], "approve")

    fireEvent.click(screen.getByRole("button", { name: "Retry run" }))
    expect(onRetryAutomation).toHaveBeenCalledWith(sampleItems[1])

    fireEvent.click(screen.getByRole("button", { name: "Mark reviewed" }))
    expect(onMarkAutomationReviewed).toHaveBeenCalledWith(sampleItems[1])

    fireEvent.click(screen.getByRole("button", { name: "Mark read" }))
    expect(onMarkRead).toHaveBeenCalledWith(sampleItems[0])

    fireEvent.click(screen.getByRole("button", { name: "Snooze" }))
    fireEvent.click(screen.getByRole("menuitem", { name: "1 hour" }))
    expect(onSnooze).toHaveBeenCalledWith(sampleItems[0], "1h")

    fireEvent.click(screen.getByTestId("action-center-undo-button"))
    expect(onUndo).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByTestId("action-center-load-more"))
    expect(onLoadMore).toHaveBeenCalledTimes(1)
  })

  it("shows a scoped Personalization opt-in prompt only on the Reflections tab when personalization is off", () => {
    const onEnable = vi.fn()
    render(
      <MemoryRouter>
        <ActionCenterPanel
          items={[]}
          filter="reflections"
          onFilterChange={vi.fn()}
          counts={{ all: 0, urgent: 0, automations: 0, reflections: 0, unread: 0 }}
          hasMore={false}
          remainingCount={0}
          onLoadMore={vi.fn()}
          busyIds={new Set()}
          onMarkRead={vi.fn()}
          onMarkAllRead={vi.fn()}
          onSnooze={vi.fn()}
          onDismiss={vi.fn()}
          onRetryAutomation={vi.fn()}
          onMarkAutomationReviewed={vi.fn()}
          onResolveApproval={vi.fn()}
          personalizationEnabled={false}
          canEnablePersonalization={true}
          onEnablePersonalization={onEnable}
        />
      </MemoryRouter>
    )

    expect(screen.getByTestId("action-center-reflections-opt-in")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Enable Personalization" }))
    expect(onEnable).toHaveBeenCalledTimes(1)
  })
})
