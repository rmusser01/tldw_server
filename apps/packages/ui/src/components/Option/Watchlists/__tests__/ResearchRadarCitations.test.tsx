// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { button, frozen, live, match, observationPath, posts, request, showPaper } from "./research-radar-paper"
import { render } from "../shared/__tests__/render-with-watchlists-query"
import { AcademicMonitors } from "../JobsTab/AcademicMonitors"
import fixture from "./research-radar-setup"

const path = (id: string) => observationPath(id) + "/citation-watch"
const options = { schedule: { local_time: "08:00", timezone: "UTC" }, initial_days: 7, works_per_run: 20 }
const preview = {
  ...options, match_id: match, observation_id: live, watchlist_id: 12, provider: "openalex",
  seed_id: "W123", direction: "citers", depth: 1, requests_per_run: 1, status: "more",
  truncated: true, results: [{ title: "New paper" }], next_run_at: "2026-12-21T08:00:00Z", preview_token: "proof"
}
const monitor = {
  ...fixture.monitors.items[0],
  spec: {
    ...fixture.monitors.items[0].spec, schedule: options.schedule, limits: options,
    query: { text: "Papers citing W123", providers: ["openalex"], cites: "W123" },
    citation: { openalex_id: "W123", match_id: match, observation_id: live, direction: "citers", depth: 1 }
  }
}
const action = "Watch citations"
const confirm = "Confirm citation watch"
const show = (saved = false) => showPaper(saved, { citations_enabled: true }, { openalex: "W123" })
const open = async (saved = false) => {
  await show(saved)
  const trigger = button(action)
  trigger.focus()
  fireEvent.click(trigger)
  expect(posts()).toHaveLength(0)
  expect(screen.queryByRole("button", { name: confirm })).toBeNull()
  return button("Preview citations")
}

afterEach(cleanup)

describe("Research Radar citation watches", () => {
  it("scopes only the two canonical POST paths", () => {
    for (const endpoint of [path(live), path(live) + "/preview"]) {
      expect(isServicePromptRequestPath(endpoint, "POST")).toBe(true)
      expect(isServicePromptRequestPath(endpoint, "GET")).toBe(false)
      for (const invalid of [endpoint + "?test", endpoint + "/more", endpoint.replace(live, "b"), endpoint.replace(match, "A".repeat(64))]) {
        expect(isServicePromptRequestPath(invalid, "POST")).toBe(false)
      }
    }
  })

  it("hides the entire feature when disabled", async () => {
    await showPaper(false, { citations_enabled: false }, { openalex: "W123" })
    expect(screen.queryByText(/citations/i)).toBeNull()
  })

  it.each([{}, { openalex: "W123abc" }, { openalex: "W" + "1".repeat(21) }, { doi: "10.1234/test" }])("requires a retained OpenAlex work ID %j", async aliases => {
    await showPaper(false, { citations_enabled: true }, aliases)
    expect(screen.queryByRole("button", { name: action })).toBeNull()
    expect(screen.getByText(/requires an OpenAlex work ID/)).toBeInTheDocument()
    expect(posts()).toHaveLength(0)
  })

  it.each([false, true])("reviews the precise observation and confirms a bounded watch once (saved %s)", async saved => {
    const submit = await open(saved)
    const id = saved ? frozen : live
    request.mockResolvedValueOnce({ ...preview, observation_id: id })
    fireEvent.click(submit)
    fireEvent.click(submit)
    await screen.findByText("New paper")
    const dialog = screen.getByRole("dialog")
    expect(dialog).toHaveTextContent(/OpenAlex.*W123/)
    expect(dialog).toHaveTextContent(/2 days/)
    expect(dialog).toHaveTextContent(/without alerts/)
    expect(dialog).toHaveTextContent(/Incomplete coverage/)
    expect(dialog).toHaveTextContent(/Next check.*UTC/)
    expect(posts()).toHaveLength(1)
    expect(posts()[0].path).toBe(path(id) + "/preview")
    expect(posts()[0].body).toEqual(options)
    expect(request.mock.calls.some(([req]) => req.method === "GET" && req.path === observationPath(id))).toBe(true)
    const save = button(confirm)
    request.mockResolvedValueOnce({ ...monitor, spec: { ...monitor.spec, citation: { ...monitor.spec.citation, observation_id: id } } })
    fireEvent.click(save)
    fireEvent.click(save)
    await screen.findByText(/Citation watch saved/)
    expect(posts()).toHaveLength(2)
    for (const post of posts()) expect(post).toMatchObject({
      headers: { "X-TLDW-Expected-User-ID": "71" }, servicePromptConfig: { expectedUserId: 71 }
    })
    expect(posts()[1].path).toBe(path(id))
    expect(posts()[1].body).toEqual({ ...options, confirm: true, preview_token: "proof" })
    await waitFor(() => expect(request.mock.calls.filter(([req]) => req.path.includes("/monitors?"))).toHaveLength(2))
    await waitFor(() => expect(button(action)).toHaveFocus())
  })

  it("bounds the inputs and drops confirmation on edits", async () => {
    const submit = await open()
    const days = screen.getByLabelText(/History in days/)
    const works = screen.getByLabelText(/Records per check/)
    for (const [input, max] of [[days, "31"], [works, "50"]] as const) {
      expect(input).toHaveAttribute("min", "1")
      expect(input).toHaveAttribute("max", max)
    }
    request.mockResolvedValueOnce({ ...preview, status: "complete", truncated: false })
    fireEvent.click(submit)
    await screen.findByRole("button", { name: confirm })
    fireEvent.change(works, { target: { value: "51" } })
    expect(screen.queryByText("New paper")).toBeNull()
    expect(screen.queryByRole("button", { name: confirm })).toBeNull()
    fireEvent.click(submit)
    expect(posts()).toHaveLength(1)
    fireEvent.change(works, { target: { value: "50" } })
    fireEvent.change(screen.getByLabelText("Time zone"), { target: { value: "Europe/Berlin" } })
    request.mockRejectedValueOnce({ status: 422 })
    fireEvent.click(submit)
    await screen.findByRole("alert")
    expect(posts()[1].body).toEqual({ ...options, works_per_run: 50, schedule: { timezone: "Europe/Berlin", local_time: "08:00" } })
  })

  it.each([{ observation_id: frozen }, { watchlist_id: 13 }, { seed_id: "W124" }, { works_per_run: 21 },
    { requests_per_run: 2 }, { status: "rate_limited" }, { preview_token: null }])("rejects invalid previews %j", async changes => {
    const submit = await open()
    request.mockResolvedValueOnce({ ...preview, ...changes })
    fireEvent.click(submit)
    await screen.findByRole("alert")
    expect(screen.queryByRole("button", { name: confirm })).toBeNull()
    expect(screen.queryByText("New paper")).toBeNull()
  })

  it("reports a quiet complete baseline without conflating it with an error", async () => {
    const submit = await open()
    request.mockResolvedValueOnce({ ...preview, status: "complete", truncated: false, results: [] })
    fireEvent.click(submit)
    await screen.findByText(/No citing papers found/)
    expect(button(confirm)).toBeEnabled()
  })

  it("checks access again before showing samples", async () => {
    const submit = await open()
    request.mockResolvedValueOnce(preview).mockRejectedValueOnce({ status: 403 })
    fireEvent.click(submit)
    expect(await screen.findByRole("alert")).toHaveTextContent(/Access expired/)
    expect(screen.queryByText("New paper")).toBeNull()
    expect(screen.queryByRole("button", { name: confirm })).toBeNull()
  })

  it.each([
    ["paused", /paused.*Resume.*Monitors/],
    ["deleted", /deleted.*Restore.*Monitors/],
    ["pending", /waiting.*schedule.*Monitors/]
  ] as const)("reports an existing %s watch on replay", async (status, message) => {
    const submit = await open()
    request.mockResolvedValueOnce(preview)
    fireEvent.click(submit)
    await screen.findByText("New paper")
    request.mockResolvedValueOnce({ ...monitor, status })
    fireEvent.click(button(confirm))
    expect(await screen.findByText(message)).toHaveAttribute("role", "status")
  })

  it("directs conflicting confirmations to existing watches", async () => {
    const submit = await open()
    request.mockResolvedValueOnce(preview)
    fireEvent.click(submit)
    await screen.findByText("New paper")
    request.mockRejectedValueOnce({ status: 409 })
    fireEvent.click(button(confirm))
    expect(await screen.findByRole("alert")).toHaveTextContent(/Monitors/)
  })

  it("requires another preview after a rejected confirmation", async () => {
    const submit = await open()
    request.mockResolvedValueOnce(preview)
    fireEvent.click(submit)
    await screen.findByText("New paper")
    request.mockRejectedValueOnce({ status: 412 })
    fireEvent.click(button(confirm))
    expect(await screen.findByRole("alert")).toHaveTextContent(/Access expired/)
    expect(screen.queryByText("New paper")).toBeNull()
    expect(screen.queryByRole("button", { name: confirm })).toBeNull()
    expect(posts()).toHaveLength(2)
  })

  it("aborts confirmation when the account changes", async () => {
    const submit = await open()
    request.mockResolvedValueOnce(preview)
    fireEvent.click(submit)
    await screen.findByText("New paper")
    let finish: (value: unknown) => void
    request.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    fireEvent.click(button(confirm))
    await waitFor(() => expect(posts()).toHaveLength(2))
    act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(posts()[1].abortSignal?.aborted).toBe(true))
    await act(async () => { finish(monitor) })
    expect(screen.queryByText(/Citation watch saved/)).toBeNull()
  })

  it.each(["cancel", "account"])("discards a pending preview on %s", async event => {
    const submit = await open()
    let finish: (value: unknown) => void
    request.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
    fireEvent.click(submit)
    await waitFor(() => expect(posts()).toHaveLength(1))
    if (event === "cancel") fireEvent.click(button("Cancel"))
    else act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    await waitFor(() => expect(posts()[0].abortSignal?.aborted).toBe(true))
    await act(async () => { finish(preview) })
    expect(screen.queryByRole("dialog")).toBeNull()
    expect(screen.queryByText("New paper")).toBeNull()
  })

  it("keeps lifecycle actions without opening the topic editor for citation watches", async () => {
    const health = { last_check: { ...monitor.health.last_check, providers: { openalex: {
      status: "seed_unavailable", count: 0, new_count: 0, skipped: 3
    } } } }
    request.mockReset().mockResolvedValue({ ...fixture.monitors, items: [{ ...monitor, health }] })
    render(<AcademicMonitors watchlistId={12} editId={monitor.id} closeEdit={vi.fn()} />)
    await screen.findByText("Papers citing W123")
    expect(screen.queryByRole("dialog")).toBeNull()
    expect(screen.queryByRole("button", { name: "Edit" })).toBeNull()
    expect(screen.getByText(/Original paper unavailable/)).toBeInTheDocument()
    expect(screen.getByText(/Unreadable records skipped: 3/)).toBeInTheDocument()
    expect(button("Pause")).toBeEnabled()
    expect(button("Delete monitor")).toBeEnabled()
  })
})
