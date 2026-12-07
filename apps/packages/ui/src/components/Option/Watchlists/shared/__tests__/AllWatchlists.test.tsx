import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import type { WatchlistContainer } from "@/types/watchlists"
import { AllWatchlists } from "../AllWatchlists"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, options?: Record<string, unknown>) =>
      fallback.replace(/\{\{(\w+)\}\}/g, (_match, token) => String(options?.[token] ?? ""))
  })
}))
vi.mock("@/utils/dateFormatters", () => ({ formatRelativeTime: () => "in 3 hours" }))

const watchlist = (id: number, name: string, summary: Partial<NonNullable<WatchlistContainer["summary"]>> = {}) => ({
  id,
  name,
  domain: "general" as const,
  status: "active" as const,
  priority: "medium" as const,
  tags: [],
  created_at: "2026-01-01T00:00:00Z",
  summary: { unread: 0, feeds: 1, feed_problems: 0, monitors: 1, failing_monitors: 0, next_run_at: null, ...summary }
})

describe("AllWatchlists", () => {
  const lists = [
    watchlist(1, "Quiet"),
    watchlist(2, "Busy", { unread: 40, next_run_at: "2999-01-01T00:00:00Z" }),
    watchlist(3, "Broken", { unread: 1, feed_problems: 2, failing_monitors: 1 })
  ]

  it("puts the Watchlists that need the user first", () => {
    render(<AllWatchlists watchlists={lists} onOpen={vi.fn()} />)
    expect(screen.getAllByRole("heading", { level: 2 }).map((heading) => heading.textContent)).toEqual([
      "Broken",
      "Busy",
      "Quiet"
    ])
  })

  it("says what needs attention and when each runs next", () => {
    render(<AllWatchlists watchlists={lists} onOpen={vi.fn()} />)
    const card = (name: string) => screen.getByRole("heading", { name }).closest("li") as HTMLElement

    expect(card("Broken")).toHaveTextContent("Feeds with problems: 2")
    expect(card("Broken")).toHaveTextContent("Failing monitors: 1")
    expect(card("Busy")).toHaveTextContent("Next run in 3 hours")
    expect(card("Busy")).not.toHaveTextContent("problems")
    expect(card("Quiet")).toHaveTextContent("No scheduled run")
  })

  it("opens a Watchlist at its overview or its unread updates", () => {
    const onOpen = vi.fn()
    render(<AllWatchlists watchlists={lists} onOpen={onOpen} />)
    const card = screen.getByRole("heading", { name: "Broken" }).closest("li") as HTMLElement

    fireEvent.click(within(card).getByRole("button", { name: "Broken" }))
    expect(onOpen).toHaveBeenLastCalledWith(3, "overview")
    fireEvent.click(within(card).getByRole("button", { name: "1 unread" }))
    expect(onOpen).toHaveBeenLastCalledWith(3, "items")
    fireEvent.click(within(card).getByRole("button", { name: "Feeds with problems: 2" }))
    expect(onOpen).toHaveBeenLastCalledWith(3, "sources")
    fireEvent.click(within(card).getByRole("button", { name: "Failing monitors: 1" }))
    expect(onOpen).toHaveBeenLastCalledWith(3, "runs")
  })

  it("supports search, status filters, archived lookup, and Create Watchlist CTA", () => {
    const onFilterChange = vi.fn()
    const onCreateWatchlist = vi.fn()
    const archived = [{ ...watchlist(9, "Old Project"), status: "archived" as const }]
    render(
      <AllWatchlists
        watchlists={[
          ...lists,
          { ...watchlist(4, "Snoozed"), status: "paused" as const }
        ]}
        archivedWatchlists={archived}
        onOpen={vi.fn()}
        onFilterChange={onFilterChange}
        onCreateWatchlist={onCreateWatchlist}
      />
    )

    fireEvent.change(screen.getByTestId("watchlists-all-search"), { target: { value: "busy" } })
    expect(screen.getByRole("heading", { name: "Busy" })).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: "Quiet" })).not.toBeInTheDocument()

    fireEvent.change(screen.getByTestId("watchlists-all-search"), { target: { value: "" } })
    fireEvent.click(screen.getByTestId("watchlists-all-filter-attention"))
    expect(onFilterChange).toHaveBeenLastCalledWith("attention")
    expect(screen.getByRole("heading", { name: "Broken" })).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: "Quiet" })).not.toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-all-filter-archived"))
    expect(onFilterChange).toHaveBeenLastCalledWith("archived")
    expect(screen.getByRole("heading", { name: "Old Project" })).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("watchlists-all-create"))
    expect(onCreateWatchlist).toHaveBeenCalledTimes(1)
  })
})
