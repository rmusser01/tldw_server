import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import type { WatchlistSource } from "@/types/watchlists"
import type { RadarMonitor } from "@/types/research-radar"
import { AcademicHealthSummary, SourceHealthSummary } from "../SourceHealthSummary"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback: string, options?: Record<string, unknown>) =>
      fallback.replace(/\{\{(\w+)\}\}/g, (_match, token) => String(options?.[token] ?? ""))
  })
}))

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: (value: string) => `at ${value}`
}))

const source = (overrides: Partial<WatchlistSource> = {}): WatchlistSource => ({
  id: 7,
  name: "Dead blog",
  url: "https://dead.example/feed",
  source_type: "rss",
  active: true,
  tags: [],
  status: "ok",
  consec_errors: 0,
  last_scraped_at: "2026-11-29T10:00:00Z",
  last_success_at: "2026-11-29T10:00:00Z",
  defer_until: null,
  created_at: "2026-01-01T00:00:00Z",
  ...overrides
})

describe("SourceHealthSummary", () => {
  it("shows when a working feed last worked, without problem details", () => {
    render(<SourceHealthSummary source={source()} onResume={vi.fn()} />)

    expect(screen.getByText("Healthy")).toBeInTheDocument()
    expect(screen.getByText("Last successful check").nextElementSibling).toHaveTextContent("at 2026-11-29T10:00:00Z")
    expect(screen.queryByText("Failed checks in a row")).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Resume feed" })).not.toBeInTheDocument()
  })

  it("explains why a feed was paused and resumes it", () => {
    const onResume = vi.fn()
    const paused = source({
      active: false,
      status: "paused:404",
      consec_errors: 10,
      last_success_at: null,
      defer_until: "2999-01-01T00:00:00Z"
    })
    render(<SourceHealthSummary source={paused} onResume={onResume} />)

    expect(screen.getByText("Paused: Not found (404)")).toBeInTheDocument()
    expect(screen.getByText(/failed 10 checks in a row/)).toBeInTheDocument()
    expect(screen.getByText("Last successful check").nextElementSibling).toHaveTextContent("Never")
    // A paused feed has no next check.
    expect(screen.queryByText("Next check")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Resume feed" }))
    expect(onResume).toHaveBeenCalledWith(paused)
  })

  it("says when a failing feed is tried again", () => {
    render(
      <SourceHealthSummary
        source={source({ status: "error:503", consec_errors: 3, defer_until: "2999-01-01T00:00:00Z" })}
        onResume={vi.fn()}
      />
    )

    expect(screen.getByText("Server error (503)")).toBeInTheDocument()
    expect(screen.getByText("Failed checks in a row").nextElementSibling).toHaveTextContent("3")
    expect(screen.getByText("Next check").nextElementSibling).toHaveTextContent("at 2999-01-01T00:00:00Z")
  })

  it("does not offer Resume for a feed the user switched off", () => {
    render(<SourceHealthSummary source={source({ active: false, status: "error:404" })} onResume={vi.fn()} />)
    expect(screen.queryByRole("button", { name: "Resume feed" })).not.toBeInTheDocument()
  })
})

describe("AcademicHealthSummary", () => {
  it("asks for a manual check only when no catch-up is pending", () => {
    const monitor = (health: RadarMonitor["health"]) => ({
      status: "active",
      revision: 1,
      next_run_at: null,
      spec: { query: { providers: [] }, schedule: { local_time: "07:30", timezone: "UTC" } },
      health
    }) as unknown as RadarMonitor
    const missed = { slot: "2026-10-08", reason: "downtime" }
    const { rerender } = render(<AcademicHealthSummary monitor={monitor({ missed })} />)
    expect(screen.getByRole("alert")).toHaveTextContent("Missed check on 2026-10-08")

    rerender(<AcademicHealthSummary monitor={monitor({ missed, overdue: { slot: "2026-10-09", since: "x" } })} />)
    expect(screen.getByRole("alert")).toHaveTextContent("Overdue since 2026-10-09. Catch-up is pending.")
  })
})
