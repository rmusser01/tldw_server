// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { render } from "../shared/__tests__/render-with-watchlists-query"
import { AcademicBriefings, AcademicUpdates } from "../ItemsTab/AcademicPaperCard"
import fixture from "./research-radar-setup"

type Request = { path: string; method: string; body?: unknown; abortSignal?: AbortSignal }
const request = vi.hoisted(() => vi.fn<(req: Request) => Promise<unknown>>())
vi.mock("@/services/background-proxy", () => ({ bgRequest: request }))
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => ({ config: { authMode: "multi-user" }, userId: 71 })
}))
vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("../shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

const match = "a".repeat(64)
const live = "b".repeat(64)
const frozen = "c".repeat(64)
const pathFor = (id: string) => `/api/v1/watchlists/academic/matches/${match}/observations/${id}/explore`
const posts = () => request.mock.calls.map(([req]) => req).filter(r => r.method === "POST")
const button = (name: string) => screen.getByRole("button", { name })
const neighbor = {
  title: "Rain study", paper_id: "paper-2", primary_id: "doi:10.1234/rain", url: "https://doi.org/10.1234/rain", score: null
}
const result = {
  provider: "firecrawl", match_id: match, observation_id: live, seed_id: "doi:10.1234/maize",
  mode: "similar", status: "ok", items: [neighbor], pool_size: 1, truncated: false
}

async function show(saved = false, enabled = true) {
  const id = saved ? frozen : live
  const observation = { id, provider: "openalex", abstract: "Private abstract" }
  const paper = {
    id: match, title: "Maize", first_seen: "2026-12-20", reason: "Private saved search", observation,
    card: { status: "metadata", observation_id: id, claims: [], suggestions: [] }
  }
  request.mockReset().mockImplementation(async ({ path }) => {
    if (path.includes("/monitors?")) return {
      ...fixture.monitors, settings: { ...fixture.monitors.settings, exploration_enabled: enabled }
    }
    if (path.endsWith("/briefing")) return {
      id: "brief", watchlist_id: 12, providers: {}, occurrence: { slot: "2026-12-20" }, selected: [paper]
    }
    if (path.includes("/cards?")) return { pending: 0, failed: 0, deferred: 0 }
    if (path.includes("/matches?")) return { items: [paper], pagination: { next_cursor: null } }
    if (path === pathFor(id).replace("/explore", "")) return { id, record: observation }
    if (path.endsWith("/matches/" + match)) return { ...paper, observations: [observation] }
    throw new Error("Unexpected request")
  })
  render(saved ? <AcademicBriefings watchlistId={12} /> : <AcademicUpdates watchlistId={12} />)
  if (!saved) fireEvent.click(await screen.findByRole("button", { name: "Maize" }))
  await screen.findByText(saved ? "Saved at briefing time" : "Live card")
}

async function open(saved = false) {
  await show(saved)
  const trigger = button("Explore papers")
  trigger.focus()
  fireEvent.click(trigger)
  const intent = screen.getByRole("textbox", { name: "Research question" })
  expect(intent).toHaveValue("")
  expect(intent).toHaveAttribute("maxlength", "256")
  expect(intent).toHaveAccessibleDescription(/Firecrawl Research Index.*paper identifier.*question/)
  fireEvent.change(intent, { target: { value: "  " } })
  expect(button("Find papers")).toBeDisabled()
  fireEvent.change(intent, { target: { value: "  yield under drought  " } })
  return { trigger, intent, submit: button("Find papers") }
}

afterEach(cleanup)

describe("Research Radar exploration", () => {
  it("limits scoped exploration to the exact method and two canonical hashes", () => {
    expect(isServicePromptRequestPath(pathFor(live), "POST")).toBe(true)
    expect(isServicePromptRequestPath(pathFor(live), "GET")).toBe(false)
    for (const path of [pathFor(live.toUpperCase()), pathFor("f"), pathFor(live) + "/extra",
      pathFor(live).replace(match, "a"), pathFor(live) + "?extra=1", pathFor(live).replace("/explore", "")]) {
      expect(isServicePromptRequestPath(path, "POST")).toBe(false)
    }
  })

  it("leaves the paper readable when disabled", async () => {
    await show(false, false)
    expect(screen.queryByRole("button", { name: "Explore papers" })).toBeNull()
    expect(posts()).toHaveLength(0)
  })

  it("pins the frozen version, discloses inputs, and requires a new submit per direction", async () => {
    const { submit } = await open(true)
    const direction = screen.getByRole("combobox", { name: "Direction" })
    for (const [mode, label] of [["similar", "Similar papers"], ["citers", "Citing papers"], ["references", "References"]]) {
      const count = posts().length
      fireEvent.change(direction, { target: { value: mode } })
      expect(screen.queryByRole("link", { name: neighbor.title })).toBeNull()
      expect(posts()).toHaveLength(count)
      request.mockResolvedValueOnce({ ...result, observation_id: frozen, mode, truncated: true, pool_size: 30 })
      fireEvent.click(submit)
      fireEvent.click(submit)
      expect(await screen.findByRole("link", { name: neighbor.title })).toHaveAttribute("href", neighbor.url)
      expect(screen.getByRole("heading", { name: new RegExp(label + ".*doi:10.1234/maize") })).toBeInTheDocument()
      expect(screen.getByText(/Partial results/)).toBeInTheDocument()
      expect(posts()).toHaveLength(count + 1)
      expect(posts()[count]).toMatchObject({
        path: pathFor(frozen), headers: { "X-TLDW-Expected-User-ID": "71" }, servicePromptConfig: { expectedUserId: 71 }
      })
      expect(posts()[count].body).toEqual({ mode, intent: "yield under drought" })
    }
    const reviews = request.mock.calls.map(([req]) => req).filter(req => req.method === "GET" && req.path.includes("/matches"))
    expect(reviews).toHaveLength(3)
    for (const review of reviews) expect(review).toMatchObject({
      path: pathFor(frozen).replace("/explore", ""), headers: { "X-TLDW-Expected-User-ID": "71" },
      servicePromptConfig: { expectedUserId: 71 }
    })
  })

  it("cancels without sending and returns keyboard focus", async () => {
    const { trigger } = await open()
    fireEvent.click(button("Cancel"))
    await waitFor(() => expect(trigger).toHaveFocus())
    expect(posts()).toHaveLength(0)
  })

  it.each(["cancel", "account"])("discards an in-flight result after %s", async event => {
    const { submit } = await open()
    let finish: (value: unknown) => void
    request.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    fireEvent.click(submit)
    await waitFor(() => expect(posts()).toHaveLength(1))
    expect(posts()[0].path).toBe(pathFor(live))
    if (event === "cancel") fireEvent.click(button("Cancel"))
    else act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(posts()[0].abortSignal?.aborted).toBe(true))
    await act(async () => { finish(result) })
    expect(screen.queryByRole("dialog")).toBeNull()
    expect(screen.queryByText(neighbor.title)).toBeNull()
  })

  it.each([
    ["unsupported_seed", /supported identifier/],
    ["not_indexed", /has not indexed/],
    ["ok", /No papers found/]
  ] as const)("distinguishes %s with no suggestions", async (status, message) => {
    const { submit } = await open()
    request.mockResolvedValueOnce({ ...result, status, seed_id: status === "unsupported_seed" ? null : result.seed_id, items: [], pool_size: 0 })
    fireEvent.click(submit)
    expect(await screen.findByText(message)).toBeInTheDocument()
    expect(posts()).toHaveLength(1)
  })

  it.each([[true, 0], [false, 3], [true, 1]] as const)(
    "distinguishes partial coverage from a complete empty result (truncated %s, unlinked %s)", async (truncated, unlinked) => {
      const { submit } = await open()
      request.mockResolvedValueOnce({ ...result, items: [], truncated, unlinked_count: unlinked })
      fireEvent.click(submit)
      await screen.findByText(/Partial results/)
      expect(screen.queryByText(/No papers found/)).toBeNull()
      if (unlinked) expect(screen.getByText(new RegExp(unlinked + " .*supported identifier"))).toBeInTheDocument()
      else expect(screen.queryByText(/supported identifier/)).toBeNull()
    }
  )

  it("retains provider order, renders only publication links and flags missing identifiers", async () => {
    const { submit, intent } = await open()
    request.mockResolvedValueOnce({ ...result, pool_size: 7, items: [
      { ...neighbor, paper_id: "a", title: "Sun", primary_id: "pmid:42", url: "https://pubmed.ncbi.nlm.nih.gov/42/" },
      neighbor,
      { ...neighbor, paper_id: "b", title: "Unsafe", url: "https://doi.org@evil.example/" },
      { ...neighbor, paper_id: "d", title: "Wrong paper", url: "https://doi.org/10.1234/different" },
      { ...neighbor, paper_id: "e", title: "Soil", primary_id: "arxiv:2401.12345", url: "https://arxiv.org/abs/2401.12345" },
      { ...neighbor, paper_id: "f", title: "Air", primary_id: "pmcid:PMC123", url: "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/" },
      { ...neighbor, paper_id: "c", title: "Unknown", primary_id: "", url: "javascript:void(0)" }
    ] })
    fireEvent.click(submit)
    await screen.findByText("Rain study")
    expect(screen.getAllByRole("link").map(link => link.textContent)).toEqual(["Sun", "Rain study", "Soil", "Air"])
    expect(screen.getAllByText(/Publication link unavailable/)).toHaveLength(3)
    fireEvent.change(intent, { target: { value: "New question" } })
    expect(screen.queryByText("Rain study")).toBeNull()
    expect(posts()).toHaveLength(1)
  })

  it.each([[404, /Access expired/], [412, /Access expired/], [422, /Check your question/], [429, /Too many requests/], [502, /temporarily unavailable/],
    [503, /temporarily unavailable/], [504, /temporarily unavailable/]] as const)(
    "clears prior results on %s and retries only on explicit submit", async (status, message) => {
      const { submit } = await open()
      request.mockResolvedValueOnce(result)
      fireEvent.click(submit)
      await screen.findByText(neighbor.title)
      request.mockRejectedValueOnce({ status })
      fireEvent.click(submit)
      expect(await screen.findByRole("alert")).toHaveTextContent(message)
      expect(screen.queryByText(neighbor.title)).toBeNull()
      expect(posts()).toHaveLength(2)
      request.mockResolvedValueOnce(result)
      fireEvent.click(button("Try again"))
      await screen.findByText(neighbor.title)
      expect(posts()).toHaveLength(3)
    }
  )

  it("withholds suggestions if access is revoked during the lookup", async () => {
    const { submit } = await open()
    request.mockResolvedValueOnce(result).mockRejectedValueOnce({ status: 403 })
    fireEvent.click(submit)
    expect(await screen.findByRole("alert")).toHaveTextContent(/Access expired/)
    expect(screen.queryByText(neighbor.title)).toBeNull()
    expect(posts()).toHaveLength(1)
  })

  it("rejects an answer for a different version", async () => {
    const { submit } = await open()
    request.mockResolvedValueOnce({ ...result, observation_id: frozen })
    fireEvent.click(submit)
    await screen.findByRole("alert")
    expect(screen.queryByText(neighbor.title)).toBeNull()
  })
})
