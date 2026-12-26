// @vitest-environment jsdom
import React from "react"
import { MemoryRouter } from "react-router-dom"
import { act, cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { render } from "../shared/__tests__/render-with-watchlists-query"
import { AcademicBriefings, AcademicPaperCard, AcademicUpdates } from "../ItemsTab/AcademicPaperCard"
import fixture from "./research-radar-setup"

type Request = { path: string; method: string; body?: unknown; headers?: Record<string, string> }
const request = vi.hoisted(() => vi.fn<(req: Request) => Promise<unknown>>())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => ({ config: { authMode: "multi-user" }, userId: 71 })
}))
vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("../shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

const papers = ["Soil", "Water", "Sun", "Air", "Rain", "Wind"].map((title, index) => ({
  title, id: String(index), work_id: "w" + index, monitor_id: "m1", reason: "maize", first_seen: "2026-12-18",
  observation: { id: "v" + index, provider: "openalex", abstract: "🌱 Rain." },
  card: { status: "ready", observation_id: "v" + index, suggestions: [], claims: [{
    field: "method", text: "Rain.", excerpt: "Rain.", start: 2, end: 7, evidence_version: "v" + index, locator: "abstract"
  }] }
}))
const result = (index: number, status: string, reason?: string) => ({
  match_id: String(index), observation_id: "v" + index, status, reason,
  ...(["added", "existing", "processing"].includes(status) && { source_id: "s" + index, media_id: 30 + index })
})
const posts = () => request.mock.calls.map(([req]) => req).filter(r => r.method === "POST")
const checkbox = (name: string) => screen.getByRole("checkbox", { name })
const button = (name: string) => screen.getByRole("button", { name })
const open = async (titles: string[], frozen = false) => {
  render(<MemoryRouter>{frozen ? <AcademicBriefings watchlistId={12} /> : <AcademicUpdates watchlistId={12} />}</MemoryRouter>)
  await screen.findByRole("checkbox", { name: "Select " + titles[0] })
  titles.forEach(title => fireEvent.click(checkbox("Select " + title)))
  const trigger = button("Add to Research Workspace")
  await waitFor(() => expect(trigger).toBeEnabled())
  trigger.focus()
  fireEvent.click(trigger)
  await screen.findByRole("dialog")
  return trigger
}
const choose = async () => {
  await screen.findByRole("option", { name: "Field notes" })
  fireEvent.change(screen.getByLabelText("Destination workspace"), { target: { value: "ws1" } })
}
beforeEach(() => {
  request.mockReset().mockImplementation(async ({ path }) => {
    if (path.includes("/monitors?")) return fixture.monitors
    if (path.endsWith("/briefing")) return {
      id: "brief", watchlist_id: 12, providers: {}, occurrence: { slot: "2026-12-20" }, selected: papers
    }
    if (path.includes("/cards?")) return { pending: 0, failed: 0, deferred: 0 }
    if (path.includes("/matches?")) return {
      items: papers.map(({ id, title, first_seen }) => ({ id, title, first_seen })), pagination: { next_cursor: null }
    }
    if (path.includes("/matches/")) {
      const paper = papers[Number(path.split("/").at(-1))]
      return { ...paper, observations: [paper.observation] }
    }
    if (path === "/api/v1/workspaces/") {
      const workspace = { id: "ws1", name: "Field notes", workspace_profile: "research", archived: false, deleted: false }
      return { total: 3, items: [workspace, { ...workspace, id: "ws2", name: "Retired", archived: true },
        { ...workspace, id: "ws3", name: "Project", workspace_profile: "project" }] }
    }
    throw new Error("Unexpected request")
  })
})
afterEach(cleanup)

describe("Academic handoff", () => {
  it("presents ordered outcomes and retries only the failed selection with the same account and destination", async () => {
    await open(["Soil", "Water", "Sun", "Air", "Rain", "Wind"])
    expect(button("Confirm import")).toBeDisabled()
    await choose()
    expect(screen.queryByRole("option", { name: "Retired" })).toBeNull()
    expect(screen.queryByRole("option", { name: "Project" })).toBeNull()
    expect(posts()).toHaveLength(0)
    fireEvent.click(checkbox("Download eligible full text"))
    request.mockResolvedValueOnce({ outcomes: [
      result(0, "existing"), result(1, "restricted"), result(2, "failed"),
      result(3, "added"), result(4, "metadata_only"), result(5, "processing")
    ] })
    const confirm = button("Confirm import")
    fireEvent.click(confirm)
    fireEvent.click(confirm)
    const dialog = within(screen.getByRole("dialog"))
    await dialog.findByText("Added · Ready")
    for (const label of ["Existing · Ready", "Restricted", "Failed", "Metadata only", "Processing"]) {
      expect(dialog.getByText(label)).toBeInTheDocument()
    }
    expect(dialog.getByText(/Access or provider policy/)).toBeInTheDocument()
    expect(posts()).toHaveLength(1)
    expect(posts()[0]).toMatchObject({
      path: "/api/v1/watchlists/academic/handoff", headers: { "X-TLDW-Expected-User-ID": "71" },
      body: { workspace_id: "ws1", confirm_full_text: true }
    })
    expect(dialog.getByRole("link", { name: "Open Research Workspace" })).toHaveAttribute("href", "/research-workspace?workspace=ws1")
    expect(dialog.getAllByRole("button", { name: /^Retry / })).toHaveLength(1)
    request.mockResolvedValueOnce({ outcomes: [result(2, "added")] })
    fireEvent.click(button("Retry Sun"))
    await waitFor(() => expect(dialog.getAllByText("Added · Ready")).toHaveLength(2))
    expect(posts()[1].body).toEqual({
      workspace_id: "ws1", confirm_full_text: true, selections: [{ match_id: "2", observation_id: "v2" }]
    })
    fireEvent.click(button("Done"))
    expect(checkbox("Select Water")).toBeChecked()
    expect(checkbox("Select Soil")).not.toBeChecked()
  })

  it("preserves a frozen selection offline and requires explicit consent to retrieve missing full text", async () => {
    await open(["Water"], true)
    await choose()
    expect(checkbox("Download eligible full text")).not.toBeChecked()
    request.mockRejectedValueOnce(new TypeError("offline"))
    fireEvent.click(button("Confirm import"))
    expect(await screen.findByText(/Could not reach the server/)).toHaveFocus()
    expect(screen.getByRole("alert", { name: /Could not reach the server/ })).toHaveFocus()
    expect(screen.getByLabelText("Destination workspace")).toHaveValue("ws1")
    expect(posts()[0].body).toEqual({
      workspace_id: "ws1", confirm_full_text: false, selections: [{ match_id: "1", observation_id: "v1" }]
    })
    expect(request.mock.calls.some(([req]) => req.path.includes("/matches/"))).toBe(false)
    request.mockResolvedValueOnce({ outcomes: [result(1, "failed", "confirmation_required")] })
    fireEvent.click(button("Confirm import"))
    await screen.findByText(/Allow full-text retrieval/)
    expect(within(screen.getByRole("dialog")).getByRole("list")).toHaveFocus()
    expect(button("Retry Water")).toBeDisabled()
    fireEvent.click(checkbox("Download eligible full text"))
    request.mockResolvedValueOnce({ outcomes: [result(1, "added")] })
    fireEvent.click(button("Retry Water"))
    await screen.findByText("Added · Ready")
    expect(posts()[2].body).toMatchObject({ confirm_full_text: true })
  })

  it("restores focus after cancel and clears a pending selection on account switch", async () => {
    const trigger = await open(["Air"])
    await choose()
    fireEvent.click(button("Cancel"))
    await waitFor(() => expect(trigger).toHaveFocus())
    expect(checkbox("Select Air")).toBeChecked()
    fireEvent.click(trigger)
    await choose()
    act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(await screen.findByRole("checkbox", { name: "Select Air" })).not.toBeChecked()
    expect(posts()).toHaveLength(0)
  })

  it("pins the inspected observation and returns focus after clearing imported papers", async () => {
    render(<MemoryRouter><AcademicUpdates watchlistId={12} /></MemoryRouter>)
    fireEvent.click(await screen.findByRole("button", { name: "Water" }))
    await screen.findByText("Live card")
    const select = checkbox("Select Water")
    fireEvent.click(select)
    await waitFor(() => expect(button("Add to Research Workspace")).toBeEnabled())
    fireEvent.click(button("Add to Research Workspace"))
    await choose()
    expect(request.mock.calls.filter(([req]) => req.path.endsWith("/matches/1"))).toHaveLength(1)
    request.mockResolvedValueOnce({ outcomes: [result(1, "existing")] })
    fireEvent.click(button("Confirm import"))
    await screen.findByText("Existing · Ready")
    fireEvent.click(button("Done"))
    await waitFor(() => expect(select).toHaveFocus())
  })

  it("keeps the selection if destinations are offline or empty", async () => {
    render(<MemoryRouter><AcademicBriefings watchlistId={12} /></MemoryRouter>)
    fireEvent.click(await screen.findByRole("checkbox", { name: "Select Rain" }))
    request.mockRejectedValueOnce(new TypeError("offline"))
    fireEvent.click(button("Add to Research Workspace"))
    const retry = await screen.findByRole("button", { name: "Retry loading workspaces" })
    request.mockResolvedValueOnce({ items: [], total: 0 })
    fireEvent.click(retry)
    await screen.findByText(/Create a private Research Workspace/)
    expect(button("Confirm import")).toBeDisabled()
    fireEvent.click(button("Cancel"))
    expect(checkbox("Select Rain")).toBeChecked()
    expect(posts()).toHaveLength(0)
  })

  it("opens the original observation through the scoped API instead of an external link", async () => {
    await open(["Air"])
    await choose()
    const href = "/api/v1/watchlists/academic/matches/3/observations/v3"
    request.mockResolvedValueOnce({ outcomes: [{ ...result(3, "added"), observation_href: href }] })
    fireEvent.click(button("Confirm import"))
    const view = await screen.findByRole("button", { name: "View evidence for Air" })
    request.mockResolvedValueOnce({ id: "v3", record: { title: "Air", abstract: "Original source text." } })
    fireEvent.click(view)
    await screen.findByText("Original source text.")
    expect(request.mock.calls.at(-1)?.[0]).toMatchObject({
      path: href, method: "GET", headers: { "X-TLDW-Expected-User-ID": "71" }
    })
    fireEvent.click(view)
    expect(screen.queryByText("Original source text.")).toBeNull()
    request.mockRejectedValueOnce(Object.assign(new Error("revoked"), { status: 403 }))
    fireEvent.click(view)
    // Even before the new authorization decision, the old quote must stay hidden.
    expect(screen.queryByText("Original source text.")).toBeNull()
    expect(await screen.findByText("Evidence unavailable")).toHaveAttribute("role", "alert")
    expect(request.mock.calls.filter(([req]) => req.path === href)).toHaveLength(2)
    expect(view).toHaveAttribute("aria-expanded", "true")
  })

  it("keeps an in-progress import selected until the server confirms a source", async () => {
    await open(["Rain"])
    await choose()
    request.mockResolvedValueOnce({ outcomes: [{
      match_id: "4", observation_id: "v4", status: "processing", reason: "import_in_progress"
    }] })
    fireEvent.click(button("Confirm import"))
    await screen.findByText("Processing")
    expect(screen.queryByRole("link", { name: "Open Research Workspace" })).toBeNull()
    fireEvent.click(button("Done"))
    expect(checkbox("Select Rain")).toBeChecked()
  })

  it("directs a failed source job to Workspace recovery without repeating attachment", async () => {
    await open(["Rain"])
    await choose()
    request.mockResolvedValueOnce({ outcomes: [{
      ...result(4, "failed", "source_failed"), media_id: 34, source_id: "s4"
    }] })
    fireEvent.click(button("Confirm import"))
    await screen.findByText(/Retry processing in Research Workspace/)
    expect(screen.queryByRole("button", { name: "Retry Rain" })).toBeNull()
    expect(screen.getByRole("link", { name: "Open Research Workspace" })).toHaveAttribute("href", "/research-workspace?workspace=ws1")
    fireEvent.click(button("Done"))
    expect(checkbox("Select Rain")).not.toBeChecked()
  })

  it("explains a conflicting version and retries that observation separately", async () => {
    await open(["Water", "Sun"])
    await choose()
    request.mockResolvedValueOnce({ outcomes: [result(1, "added"), result(2, "failed", "version_conflict")] })
    fireEvent.click(button("Confirm import"))
    await screen.findByText(/Retry this version separately/)
    request.mockResolvedValueOnce({ outcomes: [result(2, "existing")] })
    fireEvent.click(button("Retry Sun"))
    await screen.findByText("Existing · Ready")
    expect(posts()[1].body).toMatchObject({ selections: [{ match_id: "2", observation_id: "v2" }] })
  })

  it.each([
    ["restricted", "media_changed", /edited or replaced since this paper was matched\. Add that copy from Media/, false],
    ["restricted", "multiple_copies", /more than one copy of this paper\. Add the one you want from Media/, false],
    ["failed", "media_in_trash", /in Trash\. Restore it from there, then try again/, true],
    ["failed", "lease_expired", /took too long\. Try again/, true]
  ])("explains %s with %s in the announced results instead of blaming access", async (status, reason, message, retry) => {
    await open(["Rain"])
    await choose()
    request.mockResolvedValueOnce({ outcomes: [result(4, status, reason)] })
    fireEvent.click(button("Confirm import"))
    expect((await screen.findByText(message)).closest("[aria-live]")).toHaveAttribute("aria-live", "polite")
    expect(screen.queryByText(/Access or provider policy/)).toBeNull()
    expect(screen.queryAllByRole("button", { name: "Retry Rain" })).toHaveLength(retry ? 1 : 0)
  })

  it("asks for download consent before importing a deleted copy again", async () => {
    await open(["Rain"])
    await choose()
    request.mockResolvedValueOnce({ outcomes: [result(4, "failed", "media_removed")] })
    fireEvent.click(button("Confirm import"))
    await screen.findByText(/saved copy was deleted\. Allow downloads to import it again/)
    expect(button("Retry Rain")).toBeDisabled()
    fireEvent.click(checkbox("Download eligible full text"))
    request.mockResolvedValueOnce({ outcomes: [result(4, "added")] })
    fireEvent.click(button("Retry Rain"))
    await screen.findByText("Added · Ready")
    expect(screen.queryByText(/saved copy was deleted/)).toBeNull()
    expect(posts()[1].body).toMatchObject({ confirm_full_text: true })
  })

  it("translates every reason for a refused copy", () => {
    const locales = import.meta.glob<{ default: { radarHandoff: Record<string, string> } }>(
      "../../../../assets/locale/*/watchlists.json", { eager: true })
    const keys = ["mediaChanged", "mediaRemoved", "mediaInTrash", "multipleCopies", "leaseExpired"]
    const copies = Object.values(locales).map(file => keys.map(key => file.default.radarHandoff[key]))
    expect(copies).toHaveLength(18)
    keys.forEach((_, index) => {
      expect(copies.every(copy => copy[index])).toBe(true)
      expect(new Set(copies.map(copy => copy[index])).size).toBe(18)
    })
  })

  it("keeps expired grants out of the success state", async () => {
    await open(["Rain"])
    await choose()
    request.mockRejectedValueOnce({ status: 403 })
    fireEvent.click(button("Confirm import"))
    await screen.findByText(/Access expired/)
    expect(screen.queryByRole("link", { name: "Open Research Workspace" })).toBeNull()
  })
})

describe("Evidence at selection", () => {
  it("highlights only verified Unicode offsets inside the abstract", async () => {
    render(<AcademicPaperCard paper={papers[0]} />)
    fireEvent.click(screen.getByText("Source abstract"))
    expect(await screen.findByText("Rain.", { selector: "mark" })).toBeInTheDocument()
  })

  it("rejects an end offset beyond the retained abstract", () => {
    const card = papers[0].card
    render(<AcademicPaperCard paper={{ ...papers[0], card: { ...card, claims: [{ ...card.claims[0], end: 9 }] } }} />)
    expect(screen.getByText("Evidence unavailable")).toBeInTheDocument()
  })
})
