import React from "react"
import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import type { WatchlistContainer } from "@/types/watchlists"
import { WatchlistSwitcher } from "../WatchlistSwitcher"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, options?: Record<string, unknown>) =>
      fallback.replace(/\{\{(\w+)\}\}/g, (_match, token) => String(options?.[token] ?? ""))
  })
}))

const watchlist = (
  id: number,
  name: string,
  summary?: Partial<NonNullable<WatchlistContainer["summary"]>>
): WatchlistContainer => ({
  id,
  name,
  domain: "general",
  status: "active",
  priority: "medium",
  tags: [],
  created_at: "2026-01-01T00:00:00Z",
  summary: summary && {
    unread: 0, feeds: 0, feed_problems: 0, monitors: 0, failing_monitors: 0, next_run_at: null, ...summary
  }
})

const lists = [
  watchlist(1, "News", { unread: 12, feed_problems: 2, failing_monitors: 1 }),
  watchlist(2, "Security", { unread: 3 }),
  watchlist(3, "Old server")
]

const open = (props: Partial<React.ComponentProps<typeof WatchlistSwitcher>> = {}) => {
  const onSelect = vi.fn()
  const onOpen = vi.fn()
  render(<WatchlistSwitcher watchlists={lists} value={1} onSelect={onSelect} onOpen={onOpen} {...props} />)
  fireEvent.mouseDown(screen.getByRole("combobox", { name: "Watchlist" }))
  return { onSelect, onOpen }
}
const row = (name: string) => screen.getByText(name, { selector: "[data-watchlist-name]" }).parentElement as HTMLElement

describe("WatchlistSwitcher", () => {
  it("shows unread and problems for each Watchlist, and totals for all", () => {
    const { onOpen } = open()

    expect(within(row("News")).getByText("12 unread")).toBeInTheDocument()
    expect(within(row("News")).getByText("3 problems")).toBeInTheDocument()
    expect(within(row("Security")).getByText("3 unread")).toBeInTheDocument()
    expect(within(row("Security")).queryByText(/problem/)).not.toBeInTheDocument()
    expect(within(row("All watchlists")).getByText("15 unread")).toBeInTheDocument()
    expect(within(row("All watchlists")).getByText("3 problems")).toBeInTheDocument()
    expect(onOpen).toHaveBeenCalledTimes(1)
  })

  it("still lists a Watchlist whose counts are unknown", () => {
    open()
    expect(within(row("Old server")).queryByText(/unread/)).not.toBeInTheDocument()
  })

  it("selects a Watchlist or all of them", () => {
    const { onSelect } = open()
    fireEvent.click(row("Security"))
    expect(onSelect).toHaveBeenLastCalledWith(2)

    fireEvent.mouseDown(screen.getByRole("combobox", { name: "Watchlist" }))
    fireEvent.click(row("All watchlists"))
    expect(onSelect).toHaveBeenLastCalledWith("all")
  })

  it("does not offer all watchlists when there is only one", () => {
    open({ watchlists: [lists[0]] })
    expect(screen.queryByText("All watchlists")).not.toBeInTheDocument()
  })

  it("keeps All watchlists available on a one-row final page without reporting partial totals", () => {
    const { onSelect } = open({ watchlists: [lists[0]], hasOtherPages: true })
    const all = row("All watchlists")
    expect(within(all).queryByText(/unread|problems/)).not.toBeInTheDocument()
    expect(within(row("News")).getByText("12 unread")).toBeInTheDocument()
    fireEvent.click(all)
    expect(onSelect).toHaveBeenLastCalledWith("all")
  })

  it("displays an explicit Showing X of Y notice when more watchlists exist than are loaded", () => {
    open({ watchlists: lists, hasOtherPages: true, totalWatchlists: 120 })
    expect(screen.getByTestId("watchlists-switcher-truncation-notice")).toHaveTextContent(
      "Showing 3 of 120 watchlists"
    )
  })
})
