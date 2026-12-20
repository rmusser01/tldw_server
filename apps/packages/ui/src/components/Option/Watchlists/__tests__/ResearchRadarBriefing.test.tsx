// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useWatchlistsStore } from "@/store/watchlists"
import { render } from "../shared/__tests__/render-with-watchlists-query"
import { AcademicUpdates, AcademicBriefings, FrozenSelection } from "../ItemsTab/AcademicPaperCard"
import fixture from "./research-radar-setup"

const request = vi.hoisted(() => vi.fn<(req: { path: string; method: string }) => Promise<unknown>>())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("../shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

const observation = { id: "v1", provider: "openalex", url: "https://doi.org/10.1000/example",
  abstract: "Water use fell.", published_at: "2026-11-12", title: "Irrigation timing, revised",
  aliases: { doi: "10.1000/example" }, metadata: { journal: "Water Journal" } }
const paper = {
  id: "a", work_id: "w", monitor_id: "m1", title: "Irrigation timing", first_seen: "2026-12-20T07:00:00Z",
  reason: "maize", observation,
  card: { status: "ready", observation_id: "v1", provider: "local", model: "demo", prompt_version: "v2",
    claims: [{ field: "principal_finding", text: observation.abstract, excerpt: observation.abstract,
      start: 0, end: 15, evidence_version: "v1", locator: "abstract_inverted_index" }],
    suggestions: ["What about drought?"] }
}
const briefing = {
  id: "b", monitor_id: "m1", watchlist_id: 12, run_id: 3, status: "partial", delivery_status: "unknown",
  occurrence: { slot: "2026-12-20" }, omitted_count: 1, selected: [paper],
  providers: { openalex: { status: "complete" }, arxiv: { status: "rate_limited" } }
}
beforeEach(() => {
  request.mockReset().mockImplementation(async ({ path }) => {
    if (path.includes("/monitors?")) return fixture.monitors
    if (path.endsWith("/briefing")) return briefing
    if (path.includes("/cards?")) return { pending: 1, failed: 0, deferred: 0 }
    if (path.includes("/matches?")) return { items: [paper], pagination: { next_cursor: null } }
    return { ...paper, observations: [observation] }
  })
})
afterEach(cleanup)

describe("Academic papers alongside feeds", () => {
  it("opens the dated selection, discloses uncertain delivery and links to Updates", async () => {
    render(<><p>Feed item</p><AcademicBriefings watchlistId={12} /></>)
    await screen.findByText("Irrigation timing, revised")
    expect(screen.getByText("Feed item")).toBeTruthy()
    expect(screen.getByText(/Delivery uncertain/)).toBeTruthy()
    expect(screen.getByText(/Rate limited/)).toBeTruthy()
    expect(screen.getByRole("link", { name: /Irrigation timing, revised/ }).getAttribute("href")).toBe(observation.url)
    expect(screen.getByText(/Water Journal/)).toBeTruthy()
    expect(screen.getByText(/10.1000\/example/)).toBeTruthy()
    expect(screen.getByText(/Unknown.*Method/)).toBeTruthy()
    expect(screen.getByText(/What about drought/)).toBeTruthy()
    fireEvent.click(screen.getByRole("button", { name: /View all academic updates/i }))
    expect(useWatchlistsStore.getState().activeTab).toBe("items")
    expect(useWatchlistsStore.getState().selectedWatchlistId).toBe(12)
  })

  it("loads live evidence on request without silently replacing a report", async () => {
    render(<AcademicUpdates watchlistId={12} />)
    fireEvent.click(await screen.findByRole("button", { name: "Irrigation timing" }))
    await screen.findByText("Water use fell.")
    expect(screen.getByRole("link", { name: "Irrigation timing, revised" })).toBeTruthy()
    expect(screen.getByText(/abstract_inverted_index/)).toBeTruthy()
    expect(screen.getByText(/Live card/)).toBeTruthy()
  })

  it("suppresses a mismatched passage and unsafe link without refreshing a frozen card", async () => {
    const revised = { ...paper, observation: { ...observation, id: "v2", url: "javascript:void(0)" } }
    render(<FrozenSelection briefing={{ ...briefing, selected: [revised] }} />)
    expect(screen.queryByText("Water use fell.")).toBeNull()
    expect(screen.queryByRole("link")).toBeNull()
    expect(screen.getByText(/Evidence unavailable/)).toBeTruthy()
    expect(request).not.toHaveBeenCalled()
  })

  it("retries failed analysis only from Updates", async () => {
    let failed = true
    const fallback = request.getMockImplementation()!
    request.mockImplementation(async req => {
      if (req.method === "POST") { failed = false; return { status: "pending" } }
      if (req.path.endsWith("/matches/a") && failed) {
        return { ...paper, observations: [observation], card: { status: "failed", observation_id: "v1" } }
      }
      return fallback(req)
    })
    render(<AcademicUpdates watchlistId={12} />)
    fireEvent.click(await screen.findByRole("button", { name: "Irrigation timing" }))
    fireEvent.click(await screen.findByRole("button", { name: "Retry analysis" }))
    await waitFor(() => expect(screen.getByText("Water use fell.")).toBeTruthy())
    expect(request.mock.calls.filter(([r]) => r.method === "POST").map(([r]) => r.path))
      .toEqual(["/api/v1/watchlists/academic/matches/a/retry"])
  })
})
