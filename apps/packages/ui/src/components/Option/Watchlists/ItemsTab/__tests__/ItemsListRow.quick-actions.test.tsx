// @vitest-environment jsdom

import React from "react"
import { describe, expect, it, vi } from "vitest"
import { fireEvent, render, screen } from "@testing-library/react"
import type { TFunction } from "i18next"
import type { ScrapedItem } from "@/types/watchlists"
import { ItemsListRow } from "../ItemsListRow"

const interpolate = (template: string, values?: Record<string, unknown>) => {
  if (!values) return template
  return template.replace(/\{\{(\w+)\}\}/g, (_match, token: string) => {
    const value = values[token]
    return value == null ? "" : String(value)
  })
}

const t = ((
  key: string,
  fallbackOrOptions?: string | { defaultValue?: string },
  maybeOptions?: Record<string, unknown>
) => {
  if (typeof fallbackOrOptions === "string") {
    return interpolate(fallbackOrOptions, maybeOptions)
  }
  if (fallbackOrOptions && typeof fallbackOrOptions === "object") {
    if (typeof fallbackOrOptions.defaultValue === "string") {
      return interpolate(fallbackOrOptions.defaultValue, maybeOptions)
    }
  }
  return key
}) as unknown as TFunction<["watchlists", "common"]>

const makeItem = (overrides: Partial<ScrapedItem> = {}): ScrapedItem => ({
  id: 101,
  run_id: 1,
  job_id: 1,
  source_id: 1,
  url: "https://example.com/security-advisory",
  title: "Critical Advisory",
  summary: "Patch available now",
  tags: ["security"],
  status: "ingested",
  reviewed: false,
  queued_for_briefing: false,
  created_at: "2026-12-28T10:00:00Z",
  published_at: "2026-12-28T10:00:00Z",
  ...overrides
})

const baseProps = {
  rowId: "watchlists-item-row-101",
  selected: false,
  checked: false,
  isStoryMember: false,
  isStoryCollapsed: false,
  sourceLabel: "Security Feed",
  description: "Patch available now",
  timestampLabel: "5m ago",
  descriptionRows: 2,
  alertSeverity: null,
  alertSummaryLabel: null,
  severityBadgeVariant: () => "secondary" as const,
  onToggleStoryCollapsed: vi.fn(),
  onMarkStoryRead: vi.fn(),
  onToggleSelected: vi.fn(),
  onOpenItem: vi.fn(),
  t
}

describe("ItemsListRow quick actions", () => {
  it("renders sibling quick-action buttons outside the row open button with hover/focus visibility", () => {
    const item = makeItem()
    const onQuickToggleRead = vi.fn()
    const onQuickDelete = vi.fn()

    render(
      <ItemsListRow
        {...baseProps}
        item={item}
        onQuickToggleRead={onQuickToggleRead}
        onQuickDelete={onQuickDelete}
      />
    )

    const row = screen.getByTestId("watchlists-item-row-101")
    const openButton = screen.getByRole("button", { name: "Open update: Critical Advisory" })
    const toggleButton = screen.getByTestId("watchlists-item-quick-toggle-read-101")
    const deleteButton = screen.getByTestId("watchlists-item-quick-delete-101")

    expect(row.className).toContain("group")
    expect(openButton.contains(toggleButton)).toBe(false)
    expect(openButton.contains(deleteButton)).toBe(false)
    expect(toggleButton.parentElement?.className).toContain("opacity-100")
    expect(toggleButton.parentElement?.className).toContain("[@media(hover:hover)]:opacity-0")
    expect(toggleButton.parentElement?.className).toContain(
      "[@media(hover:hover)]:group-hover:opacity-100"
    )
    expect(toggleButton.parentElement?.className).toContain(
      "[@media(hover:hover)]:group-focus-within:opacity-100"
    )
    expect(toggleButton.parentElement?.className).toContain("transition-opacity")
    expect(toggleButton).toHaveAttribute("aria-label", "Mark as read: Critical Advisory")
    expect(deleteButton).toHaveAttribute("aria-label", "Delete update: Critical Advisory")
  })

  it("invokes quick toggle read and quick delete without opening the item", () => {
    const item = makeItem()
    const onOpenItem = vi.fn()
    const onQuickToggleRead = vi.fn()
    const onQuickDelete = vi.fn()

    render(
      <ItemsListRow
        {...baseProps}
        item={item}
        onOpenItem={onOpenItem}
        onQuickToggleRead={onQuickToggleRead}
        onQuickDelete={onQuickDelete}
      />
    )

    fireEvent.click(screen.getByTestId("watchlists-item-quick-toggle-read-101"))
    expect(onQuickToggleRead).toHaveBeenCalledTimes(1)
    expect(onQuickToggleRead).toHaveBeenCalledWith(item)
    expect(onOpenItem).not.toHaveBeenCalled()

    fireEvent.click(screen.getByTestId("watchlists-item-quick-delete-101"))
    expect(onQuickDelete).toHaveBeenCalledTimes(1)
    expect(onQuickDelete).toHaveBeenCalledWith(item)
    expect(onOpenItem).not.toHaveBeenCalled()
  })

  it("uses Read and Mark as unread labels when item is already read", () => {
    const item = makeItem({ reviewed: true })

    render(
      <ItemsListRow
        {...baseProps}
        item={item}
        onQuickToggleRead={vi.fn()}
        onQuickDelete={vi.fn()}
      />
    )

    expect(screen.getByTestId("watchlists-item-row-review-state-101")).toHaveTextContent("Read")
    expect(screen.getByTestId("watchlists-item-quick-toggle-read-101")).toHaveAttribute(
      "aria-label",
      "Mark as unread: Critical Advisory"
    )
  })

  it("disables quick delete while deleting that item", () => {
    const item = makeItem()

    render(
      <ItemsListRow
        {...baseProps}
        item={item}
        deletingItemId={101}
        onQuickToggleRead={vi.fn()}
        onQuickDelete={vi.fn()}
      />
    )

    expect(screen.getByTestId("watchlists-item-quick-delete-101")).toBeDisabled()
  })

  it("omits quick actions when callbacks are not provided", () => {
    render(<ItemsListRow {...baseProps} item={makeItem()} />)

    expect(screen.queryByTestId("watchlists-item-quick-toggle-read-101")).not.toBeInTheDocument()
    expect(screen.queryByTestId("watchlists-item-quick-delete-101")).not.toBeInTheDocument()
  })
})
