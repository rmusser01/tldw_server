// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { button, match, posts, request, showPaper } from "./research-radar-paper"
import { render } from "../shared/__tests__/render-with-watchlists-query"
import { AcademicUpdates } from "../ItemsTab/AcademicPaperCard"
import fixture from "./research-radar-setup"

const root = "/api/v1/watchlists/academic/"
const rank = "Rank by relevance"
const reset = "Reset all feedback"
const enabled = { ranking_enabled: true }
const paper = { id: match, title: "Maize", first_seen: "2026-12-20", feedback: null }
const result = {
  watchlist_id: 12, workspace_id: null, status: "ranked", training_count: 5, held_out_count: 20,
  candidate_count: 1, workspace_count: 0, precision_at_10: 0.7, chronological_precision_at_10: 0.5,
  items: [{ ...paper, feedback_score: 0.83, workspace_score: null, novelty_score: 0.24, score: 0.73 }]
}

afterEach(() => { cleanup(); vi.restoreAllMocks() })

describe("Relevance in academic updates", () => {
  it("limits scoped routes to the three exact POST paths", () => {
    for (const name of ["feedback", "feedback/reset", "ranking"]) {
      expect(isServicePromptRequestPath(root + name, "POST")).toBe(true)
      expect(isServicePromptRequestPath(root + name, "GET")).toBe(false)
      for (const suffix of ["?test", "#test", "/", "/extra"]) {
        expect(isServicePromptRequestPath(root + name + suffix, "POST")).toBe(false)
      }
    }
  })

  it.each([true, false])("omits feedback on frozen or disabled lists (saved %s)", async saved => {
    await showPaper(saved, { ranking_enabled: saved })
    expect(screen.queryByText(rank)).toBeNull()
    expect(screen.queryByText("Relevant")).toBeNull()
    expect(screen.queryByText(reset)).toBeNull()
  })

  it("revises, clears and resets ratings with confirmation and fresh date pages", async () => {
    await showPaper(false, enabled)
    const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true)
    expect(posts()).toHaveLength(0)
    for (const [label, rating] of [["Relevant", "relevant"], ["Not relevant", "irrelevant"], ["Clear feedback", null], ["Relevant", "relevant"]] as const) {
      const body = { watchlist_id: 12, match_id: match, rating }
      request.mockResolvedValueOnce(body).mockResolvedValueOnce({ items: [{ ...paper, feedback: rating }], pagination: {} })
      fireEvent.click(button(label))
      await waitFor(() => {
        expect(button("Relevant")).toBeEnabled()
        expect(button("Relevant")).toHaveAttribute("aria-pressed", String(rating === "relevant"))
        expect(button("Not relevant")).toHaveAttribute("aria-pressed", String(rating === "irrelevant"))
      })
      expect(posts().at(-1)).toMatchObject({ path: root + "feedback", body })
    }
    fireEvent.click(button(reset))
    expect(confirm).toHaveBeenCalledWith(expect.stringMatching(/this Watchlist/))
    expect(posts()).toHaveLength(4)
    request.mockResolvedValueOnce({ watchlist_id: 12, cleared: 42 })
    fireEvent.click(button(reset))
    await screen.findByText(/Feedback cleared.*42/)
    expect(button("Relevant")).toHaveAttribute("aria-pressed", "false")
    expect(posts().at(-1)).toMatchObject({ path: root + "feedback/reset", body: { watchlist_id: 12, confirm: true } })
    for (const post of posts()) expect(post).toMatchObject({
      headers: { "X-TLDW-Expected-User-ID": "71" }, servicePromptConfig: { expectedUserId: 71 }
    })
    expect(screen.getByText("Live card")).toBeInTheDocument()
  })

  it("ranks only on request, explains the comparison and restores the date cursor and handoff", async () => {
    request.mockReset().mockImplementation(async ({ path }) => {
      if (path.includes("/monitors?")) return { ...fixture.monitors, settings: enabled }
      if (path.includes("/cards?")) return { pending: 0, failed: 0, deferred: 0 }
      if (path.includes("/matches?")) return path.includes("cursor=")
        ? { items: [{ ...paper, title: "Older", id: "e".repeat(64) }], pagination: {} }
        : { items: [paper], pagination: { next_cursor: "next" } }
      if (path.endsWith("/matches/" + match)) return {
        ...paper, observations: [{ id: "v1" }], card: { observation_id: "v1", status: "metadata" }
      }
      throw new Error("Unexpected request")
    })
    render(<AcademicUpdates watchlistId={12} />)
    fireEvent.click(await screen.findByRole("button", { name: "More papers" }))
    await screen.findByText("Older")
    expect(posts()).toHaveLength(0)
    expect(screen.getByText(/local title embeddings/)).toBeInTheDocument()
    request.mockResolvedValueOnce(result)
    fireEvent.click(button(rank))
    fireEvent.click(button(rank))
    await screen.findByText(/Precision at 10.*70%.*50%/)
    expect(posts()).toHaveLength(1)
    expect(posts()[0]).toMatchObject({
      path: root + "ranking", body: { watchlist_id: 12, confirm: true }, servicePromptConfig: { expectedUserId: 71 }
    })
    expect(screen.getByText(/Feedback match 83%.*Novelty 24%/)).toBeInTheDocument()
    expect(screen.queryByText("Previous papers")).toBeNull()
    fireEvent.click(button("Maize"))
    await screen.findByText("Live card")
    fireEvent.click(screen.getByRole("checkbox", { name: "Select Maize" }))
    fireEvent.click(button("Back to date order"))
    expect(button("Older")).toBeInTheDocument()
    expect(button("Add to Research Workspace")).toBeEnabled()
    expect(button("Previous papers")).toBeInTheDocument()
    expect(screen.queryByText(/Precision at 10/)).toBeNull()
  })

  it("uses an explicitly chosen research workspace and drops the ranking after feedback", async () => {
    await showPaper(false, enabled)
    request.mockResolvedValueOnce({ items: [
      { workspace_profile: "research", id: "a", name: "Active" },
      { workspace_profile: "research", id: "b", name: "Archived", archived: true },
      { workspace_profile: "general", id: "c", name: "Other" }
    ] })
    fireEvent.click(button("Choose a private Research Workspace"))
    const picker = await screen.findByRole("combobox", { name: "Private Research Workspace" })
    expect(screen.queryByText("Archived")).toBeNull()
    expect(screen.queryByText("Other")).toBeNull()
    fireEvent.change(picker, { target: { value: "a" } })
    expect(posts()).toHaveLength(0)
    request.mockResolvedValueOnce({ ...result, workspace_id: "a", workspace_count: 3,
      items: [{ ...result.items[0], workspace_score: 0.8 }] })
    fireEvent.click(button(rank))
    await screen.findByText(/Workspace match 80%/)
    expect(posts()[0].body).toEqual({ watchlist_id: 12, confirm: true, workspace_id: "a" })
    request.mockResolvedValueOnce({ watchlist_id: 12, match_id: match, rating: "irrelevant" })
    fireEvent.click(button("Not relevant"))
    await waitFor(() => expect(screen.queryByText(/Workspace match 80%/)).toBeNull())
    expect(screen.queryByText("Back to date order")).toBeNull()
    expect(posts()).toHaveLength(2)
  })

  it.each([
    ["insufficient", /more ratings/i], ["regressed", /less precise/i], ["unavailable", /ranking is unavailable/i],
    ["no_candidates", /no unrated/i]
  ] as const)("shows the date fallback for %s", async (status, message) => {
    await showPaper(false, enabled)
    request.mockResolvedValueOnce({ ...result, status, items: [], precision_at_10: status === "regressed" ? 0.3 : null })
    fireEvent.click(button(rank))
    await screen.findByText(message)
    expect(button("Maize")).toBeInTheDocument()
    expect(screen.queryByText("Back to date order")).toBeNull()
    if (status === "regressed") expect(screen.getByText(/Precision at 10.*30%.*50%/)).toBeInTheDocument()
  })

  it.each([{ watchlist_id: 13 }, { workspace_id: "other" }, { precision_at_10: 0.4 }, { held_out_count: 10 },
    { items: [{ ...result.items[0], feedback_allowed: false }] }, { items: [{ ...result.items[0], score: 5 }] }])("rejects mismatched or unsafe results %j", async changes => {
    await showPaper(false, enabled)
    request.mockResolvedValueOnce({ ...result, ...changes })
    fireEvent.click(button(rank))
    await screen.findByRole("alert")
    expect(screen.queryByText(/Feedback match/)).toBeNull()
    expect(screen.getByText("Live card")).toBeInTheDocument()
  })

  it("shows a successful ranking even when the date page failed, then restores its retry action", async () => {
    request.mockReset().mockImplementation(async ({ path }) => {
      if (path.includes("/monitors?")) return { ...fixture.monitors, settings: enabled }
      if (path.includes("/cards?")) return { pending: 0, failed: 0, deferred: 0 }
      throw new Error("Date page unavailable")
    })
    render(<AcademicUpdates watchlistId={12} />)
    await screen.findByRole("alert")
    request.mockResolvedValueOnce(result)
    fireEvent.click(button(rank))
    await screen.findByText(/Precision at 10/)
    expect(button("Maize")).toBeInTheDocument()
    expect(screen.queryByRole("alert")).toBeNull()
    fireEvent.click(button("Back to date order"))
    expect(button("Retry loading papers")).toBeEnabled()
    expect(screen.queryByText("Maize")).toBeNull()
  })

  it("keeps papers with unresolved identity conflicts visible without rating controls", async () => {
    request.mockReset().mockImplementation(async ({ path }) => {
      if (path.includes("/monitors?")) return { ...fixture.monitors, settings: enabled }
      if (path.includes("/cards?")) return { pending: 0, failed: 0, deferred: 0 }
      if (path.includes("/matches?")) return { items: [{ ...paper, feedback_allowed: false }], pagination: {} }
      throw new Error("Unexpected request")
    })
    render(<AcademicUpdates watchlistId={12} />)
    await screen.findByText("Maize")
    expect(screen.getByText(/identity conflict/i)).toBeInTheDocument()
    expect(screen.getByText(/20 most recently discovered rated papers/)).toBeInTheDocument()
    expect(screen.queryByText("Relevant")).toBeNull()
    expect(screen.queryByText("Not relevant")).toBeNull()
    expect(posts()).toHaveLength(0)
  })

  it("clears ranking and workspace choices when switching Watchlists", async () => {
    const original = fixture.monitors.items[0]
    const items = [original, { ...original, id: "m2", watchlist_id: 13 }]
    request.mockReset().mockImplementation(async ({ path }) => {
      if (path.includes("/monitors?")) return { ...fixture.monitors, items, settings: enabled }
      if (path.includes("/cards?")) return { pending: 0, failed: 0, deferred: 0 }
      if (path.includes("/matches?")) return { items: [paper], pagination: {} }
      throw new Error("Unexpected request")
    })
    render(<AcademicUpdates watchlistId={null} />)
    await screen.findByText("Maize")
    request.mockResolvedValueOnce({ items: [{ workspace_profile: "research", id: "a", name: "Field trials" }] })
    fireEvent.click(button("Choose a private Research Workspace"))
    await screen.findByText("Field trials")
    request.mockResolvedValueOnce(result)
    fireEvent.click(button(rank))
    await screen.findByText(/Precision at 10/)
    fireEvent.change(screen.getByRole("combobox", { name: "Academic search" }), { target: { value: "m2" } })
    await screen.findByText("Maize")
    expect(screen.queryByText(/Precision at 10/)).toBeNull()
    expect(screen.queryByText("Field trials")).toBeNull()
    expect(posts()).toHaveLength(1)
  })

  it("rejects mismatched write receipts without claiming success", async () => {
    await showPaper(false, enabled)
    request.mockResolvedValueOnce({ watchlist_id: 12, match_id: "other", rating: "relevant" })
    fireEvent.click(button("Relevant"))
    await screen.findByRole("alert")
    expect(button("Relevant")).toHaveAttribute("aria-pressed", "false")
    vi.spyOn(window, "confirm").mockReturnValue(true)
    request.mockResolvedValueOnce({ watchlist_id: 13, cleared: 42 })
    fireEvent.click(button(reset))
    await screen.findByRole("alert")
    expect(screen.queryByText(/Feedback cleared/)).toBeNull()
  })

  it("aborts a pending ranking when the account changes", async () => {
    await showPaper(false, enabled)
    let finish: (value: unknown) => void
    request.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    fireEvent.click(button(rank))
    await waitFor(() => expect(posts()).toHaveLength(1))
    act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(posts()[0].abortSignal?.aborted).toBe(true))
    await act(async () => { finish(result) })
    expect(screen.queryByText(/Feedback match/)).toBeNull()
  })
})
