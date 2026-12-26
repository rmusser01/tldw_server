// @vitest-environment jsdom
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { button, frozen, live, match, observationPath, posts, request, showPaper } from "./research-radar-paper"

const locator = { media_id: 42, version_number: 3, start: 2, end: 7, digest: "a".repeat(64) }
const passage = { rank: 1, locator, verified: true, excerpt: "Maize" }
const result = {
  match_id: match, observation_id: live, source: "local", status: "ok", verified_count: 1,
  retrieved_at: "2026-12-20T13:03:04Z", seed_id: "doi:10.1234/maize", paper_id: null,
  items: [passage], truncated: false
}
const noMatch = { ...result, status: "no_match", items: [], verified_count: 0 }
const question = "How many plots?"
const external = "Search Firecrawl"
const search = () => fireEvent.click(button("Search my Media"))

async function open(saved = false, enabled = true) {
  await showPaper(saved, { inspection_enabled: true, external_passages_enabled: enabled })
  const trigger = button("Inspect a passage")
  trigger.focus()
  fireEvent.click(trigger)
  const input = screen.getByRole("textbox", { name: "Research question" })
  expect(input).toHaveValue("")
  expect(input).toHaveAttribute("maxlength", "256")
  expect(input).toHaveAccessibleDescription(/stays on this server/)
  fireEvent.change(input, { target: { value: "  " } })
  expect(button("Search my Media")).toBeDisabled()
  fireEvent.change(input, { target: { value: "  " + question + "  " } })
  expect(screen.queryByRole("button", { name: external })).toBeNull()
  expect(posts()).toHaveLength(0)
  return { input, trigger }
}

afterEach(cleanup)

describe("Inspecting Radar passages", () => {
  it.each(["/inspect", "/inspect/resolve"])("restricts %s to scoped POST requests", suffix => {
    const path = observationPath(live) + suffix
    expect(isServicePromptRequestPath(path, "POST")).toBe(true)
    expect(isServicePromptRequestPath(path, "GET")).toBe(false)
    for (const bad of [path + "/extra", path + "?q=x", path.replace(match, "abc"), path.replace(live, live.toUpperCase())]) {
      expect(isServicePromptRequestPath(bad, "POST")).toBe(false)
    }
  })

  it("requires inspection support even with Firecrawl enabled", async () => {
    await showPaper(false, { external_passages_enabled: true })
    expect(screen.queryByRole("button", { name: "Inspect a passage" })).toBeNull()
  })

  it("uses the frozen observation, shows provenance and rechecks only the selected locator", async () => {
    const { trigger } = await open(true, false)
    const saved = { ...result, observation_id: frozen }
    request.mockResolvedValueOnce(saved)
    search()
    search()
    await screen.findByText(/Media 42 · Version 3 · Offsets 2–7/)
    expect(screen.getByText(/Verified passages.*1/)).toBeInTheDocument()
    expect(screen.getByRole("dialog").querySelector("time")).toHaveAttribute("datetime", result.retrieved_at)
    expect(screen.queryByRole("button", { name: external })).toBeNull()
    expect(posts()).toHaveLength(1)
    expect(posts()[0].body).toEqual({ source: "local", question })
    request.mockResolvedValueOnce(saved)
    fireEvent.click(button("Recheck passage 1"))
    await screen.findByText(/Passage rechecked/)
    expect(posts()[1].body).toEqual(locator)
    const path = observationPath(frozen)
    const review = request.mock.calls.map(([req]) => req).filter(req => req.path.startsWith(path))
    expect(review.map(row => row.path)).toEqual([path + "/inspect", path, path + "/inspect/resolve", path])
    for (const row of review) expect(row).toMatchObject({
      headers: { "X-TLDW-Expected-User-ID": "71" }, servicePromptConfig: { expectedUserId: 71 }
    })
    fireEvent.click(button("Done"))
    await waitFor(() => expect(trigger).toHaveFocus())
  })

  it.each(["no_match", "unavailable"])("requires explicit external consent after %s and resets on edit", async status => {
    const { input } = await open()
    request.mockResolvedValueOnce({ ...noMatch, status })
    search()
    await screen.findByText(/does not rule out a finding/)
    expect(posts()).toHaveLength(1)
    expect(button(external)).toHaveAccessibleDescription(/Firecrawl.*paper identifier.*question/)
    const excerpt = "![not an image](https://invalid.example)"
    request.mockResolvedValueOnce({ ...noMatch, source: "firecrawl", paper_id: "314", status: "ok",
      items: [{ rank: 1, excerpt, verified: false, locator: null }], truncated: true })
    fireEvent.click(button(external))
    await screen.findByText(excerpt)
    expect(screen.getByRole("dialog").querySelector("blockquote img")).toBeNull()
    expect(screen.getByText(/Firecrawl · Paper 314/)).toBeInTheDocument()
    expect(screen.getByText(/Unverified lead/)).toBeInTheDocument()
    expect(screen.getByText(/Verified passages.*0/)).toBeInTheDocument()
    expect(screen.getByText(/Partial results/)).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /Recheck passage/ })).toBeNull()
    expect(posts()[1].body).toEqual({ source: "firecrawl", question })
    fireEvent.change(input, { target: { value: "A new question" } })
    expect(screen.queryByText(excerpt)).toBeNull()
    expect(screen.queryByRole("button", { name: external })).toBeNull()
    expect(posts()).toHaveLength(2)
  })

  it("rejects a provider claiming a verified locator", async () => {
    await open()
    request.mockResolvedValueOnce(noMatch)
    search()
    const consent = await screen.findByRole("button", { name: external })
    request.mockResolvedValueOnce({ ...result, paper_id: "314", source: "firecrawl" })
    fireEvent.click(consent)
    await screen.findByRole("alert")
    expect(screen.getByRole("dialog").querySelector("blockquote")).toBeNull()
    expect(posts()).toHaveLength(2)
  })

  it("validates offsets by Unicode code point and discards a recheck that lost its source", async () => {
    await open()
    request.mockResolvedValueOnce({ ...result, items: [{ ...passage, excerpt: "🌽aize" }] })
    search()
    await screen.findByText("🌽aize")
    request.mockResolvedValueOnce({ ...noMatch, status: "unavailable" })
    fireEvent.click(button("Recheck passage 1"))
    await screen.findByText(/source or passage is unavailable/)
    expect(screen.queryByText("🌽aize")).toBeNull()
    expect(screen.queryByText(/Passage rechecked/)).toBeNull()
  })

  it.each(["cancel", "account"])("discards in-flight passages on %s", async event => {
    await open()
    let finish: (data: unknown) => void
    request.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    search()
    await waitFor(() => expect(posts()).toHaveLength(1))
    if (event === "cancel") fireEvent.click(button("Cancel"))
    else act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(posts()[0].abortSignal?.aborted).toBe(true))
    await act(async () => { finish(result) })
    expect(screen.queryByRole("dialog")).toBeNull()
  })

  it.each(["revocation", "replacement", "quote"])("removes the stale passage on %s at recheck", async kind => {
    await open()
    request.mockResolvedValueOnce(result)
    search()
    const recheck = await screen.findByRole("button", { name: "Recheck passage 1" })
    if (kind === "revocation") request.mockResolvedValueOnce(result).mockRejectedValueOnce({ status: 403 })
    else request.mockResolvedValueOnce({ ...result, items: [kind === "quote"
      ? { ...passage, excerpt: "Other" } : { ...passage, locator: { ...locator, version_number: 4 } }] })
    fireEvent.click(recheck)
    await screen.findByRole("alert")
    expect(screen.getByRole("dialog").querySelector("blockquote")).toBeNull()
    expect(screen.queryByRole("button", { name: external })).toBeNull()
  })

  it.each([{ match_id: live }, { observation_id: frozen }, { source: "firecrawl" },
    { items: [{ ...passage, locator: null }] }, { verified_count: 2 }])("rejects mismatched responses %j", async changes => {
    await open()
    request.mockResolvedValueOnce({ ...result, ...changes })
    search()
    await screen.findByRole("alert")
    expect(screen.getByRole("dialog").querySelector("blockquote")).toBeNull()
  })
})
