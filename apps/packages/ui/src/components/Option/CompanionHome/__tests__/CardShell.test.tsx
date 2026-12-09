// @vitest-environment jsdom

import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"

import { CompanionHomeCardShell } from "../cards/CardShell"

describe("CompanionHomeCardShell", () => {
  it("uses the state subtitle and em-dash badge when an empty card has a state", () => {
    const onRetry = vi.fn()
    render(
      <MemoryRouter>
        <CompanionHomeCardShell
          title="Inbox Preview"
          items={[]}
          emptyLabel="Inbox is clear"
          emptyDescription="Authoritative companion notifications will show up here first."
          state={{
            label: "Setup required",
            description: "Connect Companion Home before inbox items can appear.",
            canRetry: true
          }}
          onRetry={onRetry}
        />
      </MemoryRouter>
    )

    expect(screen.queryByText("Nothing urgent right now.")).toBeNull()
    expect(screen.getAllByText("Setup required")).toHaveLength(2)
    expect(screen.getByText("—")).toBeInTheDocument()
    expect(
      screen.getByText("Connect Companion Home before inbox items can appear.")
    ).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it("wraps unbroken long titles and renders View all link when truncated", () => {
    const items = Array.from({ length: 6 }, (_, i) => ({
      id: `item-${i}`,
      entityId: `e-${i}`,
      entityType: "notification" as const,
      source: "canonical_inbox" as const,
      title:
        i === 0
          ? "Watchlist_Digest_Pipeline_Failure_On_VeryLongUnbrokenIdentifier_2026_12_04"
          : `Item ${i}`,
      summary: `Summary ${i}`,
      updatedAt: new Date(Date.now() - 5 * 60_000).toISOString(),
      href: `/notifications?selected=${i}`
    }))

    render(
      <MemoryRouter>
        <CompanionHomeCardShell
          title="Inbox Preview"
          items={items}
          emptyLabel="Empty"
          emptyDescription="None"
          viewAllHref="/notifications"
          viewAllLabel="Notifications"
          maxItems={4}
        />
      </MemoryRouter>
    )

    const longTitle = screen.getByText(
      "Watchlist_Digest_Pipeline_Failure_On_VeryLongUnbrokenIdentifier_2026_12_04"
    )
    expect(longTitle.className).toContain("min-w-0")
    expect(longTitle.className).toContain("break-words")
    expect(screen.getByRole("link", { name: /View all 6 in Notifications/i })).toHaveAttribute(
      "href",
      "/notifications"
    )
  })
})
