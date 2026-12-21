// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { button, live, match, observationPath, request } from "./research-radar-paper"
import { AcademicTrends } from "../OutputsTab/AcademicTrends"
import { render } from "../shared/__tests__/render-with-watchlists-query"
import fixture from "./research-radar-setup"

const id = "a".repeat(32)
const topic = { ...fixture.monitors.items[0], id }
const route = `/api/v1/watchlists/academic/monitors/${id}/trends`
const comparison = {
  monitor_id: id, days: 7, minimum_sample: 5, relative_change: 0.4, excluded: 0, warnings: [],
  previous: { start: "2026-12-01", end: "2026-12-07", count: 5, corpus: 10, share: 0.5 },
  current: { start: "2026-12-08", end: "2026-12-14", count: 7, corpus: 10, share: 0.7 },
  incomplete_providers: [], papers: [{ match_id: match, observation_id: live, title: "Maize study", published_at: "2026-12-08" }],
  next_offset: null
}

function setup(enabled = true) {
  request.mockReset().mockResolvedValueOnce({
    items: [topic], settings: { trends_enabled: enabled }, pagination: {}
  })
  return render(<AcademicTrends watchlistId={12} />)
}

afterEach(cleanup)

describe("publication comparisons in Reports", () => {
  it("allows account assertions for this GET only", () => {
    expect(isServicePromptRequestPath(route + "?days=7&offset=0", "GET")).toBe(true)
    expect(isServicePromptRequestPath(route, "POST")).toBe(false)
    expect(isServicePromptRequestPath(route + "/other", "GET")).toBe(false)
  })

  it("hides the report on older or disabled servers", async () => {
    setup(false)
    await waitFor(() => expect(request).toHaveBeenCalledTimes(1))
    expect(screen.queryByText("Publication trends")).toBeNull()
  })

  it("loads only after opt-in and opens the retained version under the selected Watchlist", async () => {
    const view = setup()
    const open = await screen.findByRole("button", { name: "Publication trends" })
    expect(request).toHaveBeenCalledTimes(1)
    request.mockResolvedValueOnce(comparison)
    fireEvent.click(open)
    expect(await screen.findByText("+40%")).toBeVisible()
    expect(screen.getByText("70%")).toBeVisible()
    expect(request.mock.calls.at(-1)?.[0].path).toBe(route + "?days=7&offset=0")
    request.mockResolvedValueOnce({ id: live, record: { title: "Maize study", abstract: "Version one", url: "https://example.org/study" } })
    fireEvent.click(button("Maize study"))
    expect(await screen.findByText("Version one")).toBeVisible()
    expect(screen.getByRole("link", { name: "Open original paper" })).toHaveAttribute("href", "https://example.org/study")
    expect(request.mock.calls.at(-1)?.[0].path).toBe(observationPath(live))
    view.rerender(<AcademicTrends watchlistId={13} />)
    expect(screen.queryByText("Version one")).toBeNull()
    expect(screen.queryByText("+40%")).toBeNull()
  })

  it("never links to untrusted schemes or embedded credentials in the saved evidence", async () => {
    setup()
    const open = await screen.findByRole("button", { name: "Publication trends" })
    request.mockResolvedValueOnce(comparison)
    fireEvent.click(open)
    const paper = await screen.findByRole("button", { name: "Maize study" })
    request.mockResolvedValueOnce({ id: live, record: { abstract: "Local text", url: "https://user@invalid.example" } })
    fireEvent.click(paper)
    expect(await screen.findByText("Local text")).toBeVisible()
    expect(screen.queryByRole("link")).toBeNull()
  })

  it("discards a comparison still in flight when accounts change", async () => {
    setup()
    const open = await screen.findByRole("button", { name: "Publication trends" })
    let finish!: (value: unknown) => void
    request.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    fireEvent.click(open)
    await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
    const signal = request.mock.calls[1][0].abortSignal
    request.mockResolvedValueOnce(null)
    act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(signal?.aborted).toBe(true))
    await act(async () => { finish(comparison) })
    expect(screen.queryByText("Maize study")).toBeNull()
  })

  it("withholds unsupported changes, shows coverage and resets paging on period changes", async () => {
    setup()
    const open = await screen.findByRole("button", { name: "Publication trends" })
    request.mockResolvedValueOnce({
      ...comparison, warnings: ["coverage", "small_sample"], incomplete_providers: ["arxiv"], next_offset: 20
    })
    fireEvent.click(open)
    expect(await screen.findByText(/Incomplete coverage.*arXiv/)).toBeVisible()
    expect(screen.getByText(/at least 5 papers/i)).toBeVisible()
    expect(screen.queryByText("+40%")).toBeNull()
    request.mockResolvedValueOnce({ ...comparison, papers: [] })
    fireEvent.click(button("Next papers"))
    await waitFor(() => expect(request.mock.calls.at(-1)?.[0].path).toBe(route + "?days=7&offset=20"))
    request.mockRejectedValueOnce(new Error("private detail"))
    fireEvent.change(screen.getByLabelText("Days per period"), { target: { value: "30" } })
    expect(await screen.findByRole("alert")).toBeVisible()
    expect(request.mock.calls.at(-1)?.[0].path).toBe(route + "?days=30&offset=0")
    expect(screen.queryByText("private detail")).toBeNull()
  })
})
