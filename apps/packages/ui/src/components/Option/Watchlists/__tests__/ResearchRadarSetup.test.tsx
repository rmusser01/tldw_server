// @vitest-environment jsdom
import { AcademicMonitors } from "../JobsTab/AcademicMonitors"
import { WatchlistSetupWizard } from "../SetupWizard/WatchlistSetupWizard"
import React from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "../shared/__tests__/render-with-watchlists-query"
import { DiscoverPapersTab } from "../../ResearchWorkspace/SourcesPane/DiscoverPapersTab"
import fixture from "./research-radar-setup"

type Request = { path: string; method: string; body?: Record<string, unknown>; headers?: Record<string, string> }
const request = vi.hoisted(() => vi.fn<(req: Request) => Promise<unknown>>())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {} }))
vi.mock("@/services/research-discovery", () => ({
  fetchResearchDiscoverySources: async () => ({ ok: false })
}))
vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("../shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

const requests = (method: string) => request.mock.calls.map(([req]) => req).filter(r => r.method === method)
const button = (name: string) => screen.getByRole("button", { name })
const change = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
const discover = () => {
  render(<DiscoverPapersTab onAddSources={async () => {}} setError={vi.fn()} setProcessing={vi.fn()} />)
  change("Search academic papers", "maize")
}
const openSearch = async () => {
  discover()
  const trigger = await screen.findByRole("button", { name: "Watch this search" }, { timeout: 3000 })
  trigger.focus()
  fireEvent.click(trigger)
  await screen.findByText("Field research")
  change("Watchlist", "12")
  return trigger
}

beforeEach(() => {
  request.mockReset().mockImplementation(async ({ path, method }) => {
    if (path.includes("/academic/monitors")) {
      if (method === "GET") return fixture.monitors
      return fixture.monitors.items[0]
    }
    if (path.endsWith("/academic/preview")) return fixture.preview
    if (path.startsWith("/api/v1/watchlists?")) {
      return { items: [{ id: 12, name: "Field research", status: "active" }], total: 1 }
    }
    throw new Error("Unexpected endpoint")
  })
})
afterEach(cleanup)

describe("Research Radar setup", () => {
  it("hides the entry on a disabled server and makes no other monitoring requests", async () => {
    request.mockRejectedValue({ status: 404 })
    discover()
    await waitFor(() => expect(request).toHaveBeenCalledTimes(1))
    expect(screen.queryByText("Watch this search")).toBeNull()
    expect(requests("GET")[0].path).toContain("/academic/monitors")
  })

  it("requires explicit removal of incompatible sources, then previews and cancels without saving", async () => {
    const trigger = await openSearch()
    expect(screen.getByLabelText("Topic")).toHaveValue("maize")
    expect(screen.getByText(/semantic_scholar.*crossref/i)).toBeInTheDocument()
    expect(button("Preview search")).toBeDisabled()
    fireEvent.click(button("Remove unsupported sources"))
    change("ORCID", "0000-0002-1825-0097")
    expect(button("Preview search")).toBeDisabled()
    fireEvent.click(screen.getByLabelText("arXiv"))
    fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
    await screen.findByText("Irrigation timing")
    expect(button("Save monitor")).toBeDisabled()
    fireEvent.click(button("Cancel"))
    await waitFor(() => expect(trigger).toHaveFocus())
    expect(requests("POST").map(r => r.path)).toEqual(["/api/v1/watchlists/academic/preview"])
  })

  it("submits only the approved identity, target and schedule once on duplicate confirmation", async () => {
    await openSearch()
    fireEvent.click(button("Remove unsupported sources"))
    change("ORCID", "0000-0002-1825-0097")
    fireEvent.click(screen.getByLabelText("arXiv"))
    change("Time zone", "America/Denver")
    fireEvent.click(screen.getByLabelText(/test-model/))
    fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
    fireEvent.click(await screen.findByLabelText(/Researcher.*A123/))
    const save = button("Save monitor")
    fireEvent.click(save)
    fireEvent.click(save)
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(screen.getByText(/Monitor saved/)).toHaveAttribute("role", "status")
    expect(requests("POST")).toHaveLength(2)
    expect(requests("POST")[1].body).toEqual({
      ...fixture.monitors.items[0].spec,
      identity_token: "proof",
      confirmation_key: expect.any(String)
    })
  })
})

describe("Monitor management", () => {
  const openMonitors = async () => {
    render(<AcademicMonitors watchlistId={12} />)
    await screen.findByText("maize")
  }

  it("keeps incomplete coverage distinct from a quiet day and pauses with the shown revision", async () => {
    await openMonitors()
    expect(screen.getByText(/Overdue.*2026-12-20/)).toBeInTheDocument()
    expect(screen.getByText(/Rate limited/)).toBeInTheDocument()
    expect(screen.queryByText("No new papers")).toBeNull()
    fireEvent.click(button("Pause"))
    await waitFor(() => expect(requests("PATCH")[0]).toMatchObject({
      path: "/api/v1/watchlists/academic/monitors/m1",
      body: { revision: 3, paused: true }
    }))
  })

  it("keeps an offline edit, invalidates an old preview and rejects a stale revision without overwriting", async () => {
    await openMonitors()
    fireEvent.click(button("Edit"))
    change("Time zone", "Europe/Berlin")
    request.mockRejectedValueOnce(new TypeError("offline"))
    fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
    await screen.findByText(/Could not reach the server/)
    expect(screen.getByLabelText("Time zone")).toHaveValue("Europe/Berlin")
    fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
    await screen.findByText("Irrigation timing")
    change("Topic", "maize yield")
    expect(screen.queryByText("Irrigation timing")).toBeNull()
    request.mockResolvedValueOnce({ ...fixture.preview, query: { ...fixture.preview.query, text: "maize yield" } })
    fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
    fireEvent.click(await screen.findByLabelText(/Researcher.*A123/))
    request.mockRejectedValueOnce({ status: 409 })
    fireEvent.click(button("Save monitor"))
    await screen.findByText(/changed.*reopen/i)
    expect(requests("PATCH")[0].body).toMatchObject({ revision: 3, schedule: { timezone: "Europe/Berlin" } })
    expect(screen.getByLabelText("Topic")).toHaveValue("maize yield")
  })

  it("warns about partial previews and preserves the draft when access expires before save", async () => {
    await openSearch()
    fireEvent.click(button("Remove unsupported sources"))
    request.mockResolvedValueOnce({
      query: { text: "maize", providers: ["openalex", "arxiv"] },
      next_run_at: fixture.preview.next_run_at,
      providers: {
        openalex: { ...fixture.preview.providers.openalex, identities: {}, identity_token: undefined },
        arxiv: { status: "rate_limited", identities: {}, truncated: true, results: [] }
      }
    })
    fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
    await screen.findByText(/Partial coverage/)
    expect(screen.getByText(/Rate limited/)).toBeInTheDocument()
    request.mockRejectedValueOnce({ status: 403 })
    fireEvent.click(button("Save monitor"))
    await screen.findByText(/access/i)
    expect(screen.getByLabelText("Topic")).toHaveValue("maize")
    expect(requests("POST")[1].body?.query).toEqual({ text: "maize", providers: ["openalex", "arxiv"] })
  })
})

it("defers creating the Watchlist until the academic search is confirmed", async () => {
  const create = vi.fn().mockResolvedValue({ id: 12, name: "New list" })
  const complete = vi.fn()
  render(<WatchlistSetupWizard open onCancel={vi.fn()} onCreateWatchlist={create} onCreateSources={vi.fn()}
    onUpdateSource={vi.fn()} onCreateJob={vi.fn()} onUpdateJob={vi.fn()} onComplete={complete} />)
  change("Watchlist name", "New list")
  // Both setup entry points wait for the same asynchronous Radar capability query.
  fireEvent.click(await screen.findByRole("button", { name: "Watch academic papers" }, { timeout: 3000 }))
  change("Topic", "maize")
  fireEvent.click(screen.getByLabelText("arXiv"))
  change("ORCID", "0000-0002-1825-0097")
  fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
  fireEvent.click(await screen.findByLabelText(/Researcher.*A123/))
  expect(create).not.toHaveBeenCalled()
  fireEvent.click(button("Save monitor"))
  await waitFor(() => expect(complete).toHaveBeenCalledWith(expect.objectContaining({
    destination: "jobs", sourceIds: [], watchlist: { id: 12, name: "New list" }
  })))
  expect(requests("POST")[1].body).toMatchObject({ watchlist_id: 12 })
})

it("reuses the original manual check key after an uncertain response", async () => {
  render(<AcademicMonitors watchlistId={12} />)
  await screen.findByText("maize")
  request.mockRejectedValueOnce(new TypeError("offline"))
  fireEvent.click(button("Check now"))
  await screen.findByText(/Could not reach the server/)
  request.mockResolvedValueOnce({ id: 23, status: "succeeded" })
  fireEvent.click(button("Check now"))
  const [first, retry] = requests("POST")
  expect(first.path).toBe("/api/v1/watchlists/jobs/55/run")
  expect(first.headers?.["Idempotency-Key"]).toBeTruthy()
  expect(retry.headers).toEqual(first.headers)
  await waitFor(() => expect(screen.queryByText(/Updating monitor/)).toBeNull())
})

it("explains cancellation before deletion and requires a second confirmation for permanent purge", async () => {
  render(<AcademicMonitors watchlistId={12} />)
  await screen.findByText("maize")
  fireEvent.click(button("Delete monitor"))
  await screen.findByText(/cancel delivery of outstanding papers/)
  expect(requests("DELETE")).toHaveLength(0)
  const archived = { ...fixture.monitors.items[0], revision: 4, status: "deleted" }
  request.mockResolvedValueOnce(archived).mockResolvedValueOnce({ ...fixture.monitors, items: [archived] })
  fireEvent.click(within(screen.getByRole("tooltip")).getByRole("button", { name: "Delete monitor" }))
  await waitFor(() => expect(requests("DELETE")[0]?.path).toBe("/api/v1/watchlists/academic/monitors/m1?revision=3"))
  // Wait for the refetched revision before inspecting its enabled controls.
  await screen.findByText("Purge history", {}, { timeout: 3000 })
  await waitFor(() => expect(button("Purge history")).toBeEnabled())
  fireEvent.click(button("Purge history"))
  await screen.findByText(/Permanently remove/)
  expect(requests("POST")).toHaveLength(0)
  fireEvent.click(within(screen.getByRole("tooltip")).getByRole("button", { name: "Purge history" }))
  await waitFor(() => expect(requests("POST")[0]).toMatchObject({
    path: "/api/v1/watchlists/academic/monitors/m1/purge", body: { revision: 4, confirm: true }
  }))
})

it("preserves a zero daily model budget when changing the schedule", async () => {
  const existing = fixture.monitors.items[0]
  const spec = { ...existing.spec, limits: { ...existing.spec.limits, cards_per_day: 0 } }
  request.mockResolvedValueOnce({ ...fixture.monitors, items: [{ ...existing, spec }] })
  render(<AcademicMonitors watchlistId={12} />)
  fireEvent.click(await screen.findByRole("button", { name: "Edit" }))
  change("Time zone", "Europe/Berlin")
  expect(screen.getByLabelText(/Daily card budget/)).toHaveValue(0)
  fireEvent.click(button("Preview search"))
  fireEvent.click(await screen.findByLabelText(/Researcher.*A123/))
  fireEvent.click(button("Save monitor"))
  await waitFor(() => expect(requests("PATCH")[0].body?.limits).toMatchObject({ cards_per_day: 0 }))
})

it("waits for slow providers, which the server asks one after another", async () => {
  await openSearch()
  fireEvent.click(button("Remove unsupported sources"))
  fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
  await screen.findByText("Irrigation timing")
  expect(requests("POST")[0]).toMatchObject({ timeoutMs: 60000 })
})

it.each([[undefined, 20], [7, 7]])("keeps the daily card budget usable while no model is set up", async (saved, sent) => {
  const [item] = fixture.monitors.items
  const spec = { ...item.spec, limits: { ...item.spec.limits, cards_per_day: saved ?? 20 } }
  const fallback = request.getMockImplementation()!
  request.mockImplementation(async req => req.method === "GET" && req.path.includes("/academic/monitors")
    ? { ...fixture.monitors, items: saved == null ? [] : [{ ...item, spec }],
        settings: { ...fixture.monitors.settings, provider: "", model: "" } }
    : fallback(req))
  if (saved == null) {
    await openSearch()
    fireEvent.click(button("Remove unsupported sources"))
  } else {
    render(<AcademicMonitors watchlistId={12} />)
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }))
  }
  fireEvent.click(await screen.findByRole("button", { name: "Preview search" }))
  await screen.findByText("Irrigation timing")
  expect(requests("POST")[0].body).toMatchObject({ limits: { cards_per_day: sent } })
})

it("says when paper monitors cannot be loaded and offers a retry", async () => {
  request.mockRejectedValueOnce({ status: 503 })
  render(<AcademicMonitors />)
  await screen.findByText(/The server could not complete this/)
  fireEvent.click(button("Retry loading monitors"))
  await screen.findByText("maize")
  expect(screen.queryByText(/The server could not complete this/)).toBeNull()
})
