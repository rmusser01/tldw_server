import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { WatchlistSubViews } from "../WatchlistSubViews"

describe("WatchlistSubViews", () => {
  const views = [
    { key: "sources", label: "Feeds" },
    { key: "jobs", label: "Monitors", badge: <span>2</span> }
  ]

  it("shows every view of the tab and marks the open one", () => {
    render(<WatchlistSubViews label="Feeds and monitors" active="jobs" views={views} onSelect={vi.fn()} />)

    expect(screen.getByRole("group", { name: "Feeds and monitors" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /Monitors/ })).toHaveAttribute("aria-pressed", "true")
    expect(screen.getByRole("button", { name: "Feeds" })).toHaveAttribute("aria-pressed", "false")
  })

  it("switches views", () => {
    const onSelect = vi.fn()
    render(<WatchlistSubViews label="Feeds and monitors" active="sources" views={views} onSelect={onSelect} />)

    fireEvent.click(screen.getByRole("button", { name: /Monitors/ }))
    expect(onSelect).toHaveBeenCalledWith("jobs")
  })
})
