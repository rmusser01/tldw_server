import React from "react"
import { act, configure, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, expect, it, vi } from "vitest"
import { rememberCanonicalArtifactWorkspace } from "@/services/workspace-artifact-persistence"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { useWorkspaceStore } from "@/store/workspace"
import type { WorkspaceSource } from "@/types/workspace"
import DisagreementExplorer from "../DisagreementExplorer"
import {
  comparisonId,
  current,
  groupId,
  outline,
  positionIds,
  preflight,
  question,
  titles,
  uuid
} from "./comparison-fixture"

const io = vi.hoisted(() => ({ request: vi.fn(), scope: vi.fn(), said: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({
  bgRequest: io.request,
  sanitizeResponseData: (data: unknown) => data
}))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: io.scope,
  resolveServicePromptScope: async () => ({ scopeKey: "scope" })
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback: string, params?: Record<string, unknown>) => {
      io.said(key)
      return fallback.replace(/{{(\w+)}}/g, (_, name) => String(params?.[name]))
    }
  })
}))

type Sent = { path: string; method: string; body?: Record<string, unknown>; servicePromptConfig?: unknown }
type Answer = unknown | ((sent: Sent) => unknown)

const root = "/api/v1/workspaces/w/comparisons"
const one = `${root}/${comparisonId}`
const summary = {
  comparison_id: comparisonId,
  revision: 3,
  state: "ready",
  question,
  source_count: 4,
  pending_operation_id: null as string | null
}
const sources = Object.entries(titles).map(
  ([id, title], i) => ({ id, title, type: "document", mediaId: i + 1, addedAt: new Date() }) as WorkspaceSource
)
const links = sources.map((source, i) => ({
  id: source.id,
  media_id: source.mediaId,
  source_type: "document",
  version: i + 1,
  selected: true
}))
const ready = {
  sources: links.map(({ id }) => ({ id, readiness: { fts_ready: true, vector_ready: false } }))
}
let answers: Record<string, Answer>
const requests = () => io.request.mock.calls.map(([sent]) => sent as Sent)
const sent = (method: string, path: string) => requests().filter((r) => r.method === method && r.path === path)
const refuse = (status?: number) => () => Promise.reject(Object.assign(new Error("refused"), { status }))

// Nothing here is hidden with CSS, and working that out for every element takes most of the time in jsdom.
configure({ defaultHidden: true })

beforeEach(() => {
  const signal = new AbortController().signal
  rememberCanonicalArtifactWorkspace("w", "scope")
  io.scope.mockReset().mockResolvedValue({
    scopeKey: "scope",
    requestScope: { config: { serverUrl: "https://owner.test" }, userId: "101" },
    scopeSignal: signal,
    scopeInvalidatedSignal: signal,
    release: vi.fn()
  })
  answers = {
    [`GET ${root}?offset=0`]: { comparisons: [summary], has_more: false },
    [`GET ${one}`]: current,
    [`POST ${root}/preflight`]: preflight,
    [`POST ${one}/edits`]: { event_id: uuid(31), revision: 4, run_id: current.run_id },
    "GET /api/v1/workspaces/w/sources": links,
    "GET /api/v1/workspaces/w/sources/status": ready,
    "POST /api/v1/workspaces/w/research-runs": { id: "rs_1" }
  }
  io.request.mockReset().mockImplementation(async (request: Sent) => {
    // Readiness is not on the list for account-scoped requests, so it must go out as a normal one. All others are scoped.
    const allowed = request.path.endsWith("/sources/status")
      ? !request.servicePromptConfig
      : !!request.servicePromptConfig && isServicePromptRequestPath(request.path, request.method)
    if (!allowed)
      throw new Error(`Blocked ${request.method} ${request.path}`)
    const answer = answers[`${request.method} ${request.path}`]
    if (answer === undefined) throw Object.assign(new Error("missing"), { status: 404 })
    return typeof answer === "function" ? answer(request) : answer
  })
  useWorkspaceStore.setState({
    workspaceId: "w",
    serverWorkspace: { scopeKey: "scope", id: "w" } as never,
    generatedArtifacts: [],
    sources,
    selectedSourceIds: sources.map((source) => source.id)
  })
})

const show = (props: Partial<React.ComponentProps<typeof DisagreementExplorer>> = {}) =>
  render(
    <MemoryRouter>
      <DisagreementExplorer workspaceId="w" scopeKey="scope" onClose={vi.fn()} {...props} />
    </MemoryRouter>
  )
// By visible text: working out the accessible name of every button takes seconds here. The browser workflow does that.
const asButton = { selector: "button" }
type Area = Pick<typeof screen, "getByText">
const button = (name: string, area: Area = screen) => area.getByText(name, asButton)
const click = (name: string, area?: Area) => {
  const target = button(name, area)
  target.focus()
  fireEvent.click(target)
  return target
}
const type = (name: string, value: string) => fireEvent.change(screen.getByLabelText(name), { target: { value } })
const choose = (name: string, value: string) => fireEvent.change(screen.getByLabelText(name), { target: { value } })
const openSaved = async () => {
  const shown = show()
  fireEvent.click(await screen.findByText(question))
  await screen.findByText(question, { selector: "h3" })
  return shown
}
const pair = (left: string, right: string) =>
  within(screen.getByRole("group", { name: `Report ${left} and Report ${right}` }))
const edits = () => sent("POST", `${one}/edits`).map((r) => r.body)

it("shows every source, the exact words and what is unknown, and only reads while doing so", async () => {
  await openSaved()
  const explorer = within(screen.getByRole("region", { name: "Compare evidence" }))
  expect(explorer.getByText("4 sources chosen: 4 searched, 0 skipped, 0 incomplete, 1 without a position")).toBeVisible()
  expect(explorer.getByText("No position found", { exact: true })).toBeVisible()
  expect(explorer.getByText(/independent of each other is unknown/)).toBeVisible()
  const card = within(screen.getByRole("article", { name: "Report B" }))
  expect(card.getByText("“Trainees completed 8% fewer tasks per hour remotely.”")).toBeVisible()
  expect(card.getByText("Characters 40–92")).toBeVisible()
  expect(card.getByText("Only 40 trainees took part.")).toBeVisible()
  expect(card.getByText("Definition: not stated in the source")).toBeVisible()
  expect(pair("A", "C").getByText("Direct conflict", { exact: true })).toBeVisible()
  expect(
    pair("A", "C").getByText("Neither source states: definition. Check that both findings mean the same thing.")
  ).toBeVisible()
  expect(
    pair("A", "C").getByText(
      "Worded differently, but the model took it to mean the same: setting. Compare both findings before you rely on this label."
    )
  ).toBeVisible()
  expect(pair("A", "B").queryByText(/^Worded differently/)).toBeNull()
  expect(pair("A", "B").getByText("Different population", { exact: true })).toBeVisible()
  expect(pair("A", "B").getByText("Unknown: definition")).toBeVisible()
  expect(pair("A", "B").getByText("Suggested by the check. Not reviewed.")).toBeVisible()
  expect(new Set(requests().map((r) => r.method))).toEqual(new Set(["GET"]))
})

it("refreshes in the background without disabling anything or losing the owner's place", async () => {
  await openSaved()
  let reply!: (view: unknown) => void
  answers[`GET ${one}`] = () => new Promise((resolve) => (reply = resolve))
  const note = button("Show history")
  note.focus()
  fireEvent(window, new Event("focus"))
  await waitFor(() => expect(sent("GET", one)).toHaveLength(2))
  expect(note).toBeEnabled()
  expect(note).toHaveFocus()
  await act(async () => reply(outline("stale")))
  expect(screen.getByText(/its findings are hidden/)).toBeVisible()
})

it("keeps a press made while the list is still loading", async () => {
  let reply!: (list: unknown) => void
  answers[`GET ${root}?offset=0`] = () => new Promise((resolve) => (reply = resolve))
  show()
  await waitFor(() => expect(requests()).toHaveLength(1))
  expect(screen.getByText("Loading…")).toBeVisible()
  click("New comparison")
  type("Question", question)
  click("Check sources")
  expect(sent("POST", `${root}/preflight`)).toHaveLength(0)
  await act(async () => reply({ comparisons: [summary], has_more: false }))
  expect(await screen.findByText(/^4 sources chosen: 4 can be compared/)).toBeVisible()
  expect(sent("POST", `${root}/preflight`)).toHaveLength(1)
})

it("shows each pair in the order of the sources, whatever order the server used", async () => {
  const relations = current.relations.map((r) => ({ ...r, position_ids: [...r.position_ids].reverse() }))
  answers[`GET ${one}`] = { ...current, relations }
  await openSaved()
  click("Change label", pair("A", "B"))
  choose("New label", "unresolved")
  type("Reason", "The groups overlap.")
  click("Save change")
  await waitFor(() => expect(edits()).toHaveLength(1))
  expect(edits()[0]?.edit).toMatchObject({ position_ids: relations[0].position_ids })
})

it("names skipped, cut and incomplete sources instead of hiding them", async () => {
  answers[`GET ${one}`] = {
    ...current,
    coverage: current.coverage.map((c) => (c.source_id === "d" ? { ...c, state: "duplicate" } : c)),
    searches: [
      { source_id: "a", state: "found", omitted: 0 },
      { source_id: "b", state: "found", omitted: 0 },
      { source_id: "c", state: "incomplete", omitted: 2 }
    ],
    skipped_pairs: 7
  }
  await openSaved()
  expect(
    screen.getByText("4 sources chosen: 3 searched, 1 skipped, 1 incomplete, 0 without a position")
  ).toBeVisible()
  expect(screen.getByText("Skipped: same document as another source")).toBeVisible()
  expect(screen.getByText("Search incomplete: 2 possible findings left out")).toBeVisible()
  expect(screen.getByText(/7 pairs were not compared/)).toBeVisible()
  expect(screen.queryByText("No position found")).toBeNull()
})

it("says when nothing can be compared and never calls that agreement", async () => {
  answers[`GET ${one}`] = {
    ...current,
    positions: [],
    relations: [],
    groups: [],
    searches: current.searches.map((s) => ({ ...s, state: "no_position" }))
  }
  await openSaved()
  expect(screen.getByText("No comparable positions in this selection.")).toBeVisible()
  expect(screen.queryByText(/agreement/i)).toBeNull()
})

it("keeps the full source count under source, period, method and classification filters", async () => {
  await openSaved()
  const total = "4 sources chosen: 4 searched, 0 skipped, 0 incomplete, 1 without a position"
  choose("Filter by result", "direct_conflict")
  expect(screen.getByText("Showing 2 of 3 findings and 1 of 3 pairs")).toBeVisible()
  expect(screen.getByRole("article", { name: "Report B" })).not.toBeVisible()
  expect(screen.getByRole("article", { name: "Report A" })).toBeVisible()
  expect(screen.getByLabelText("Report A and Report B")).not.toBeVisible()
  expect(screen.getByText(total)).toBeVisible()
  choose("Filter by result", "")
  choose("Filter by source", "b")
  expect(screen.getByText("Showing 1 of 3 findings and 2 of 3 pairs")).toBeVisible()
  choose("Filter by source", "")
  choose("Filter by period", "2025")
  choose("Filter by method", "randomized trial")
  expect(screen.getByText("Showing 3 of 3 findings and 3 of 3 pairs")).toBeVisible()
  expect(screen.getByText(total)).toBeVisible()
  expect(requests()).toHaveLength(2)
})

it("moves to the question when a change filters its own pair away", async () => {
  await openSaved()
  choose("Filter by result", "direct_conflict")
  click("Change label", pair("A", "C"))
  choose("New label", "unresolved")
  type("Reason", "The groups differ.")
  answers[`GET ${one}`] = {
    ...current,
    revision: 4,
    relations: current.relations.map((r) => (r.label === "direct_conflict" ? { ...r, label: "unresolved" } : r))
  }
  click("Save change")
  await waitFor(() => expect(edits()).toHaveLength(1))
  expect(await screen.findByText("Showing 0 of 3 findings and 0 of 3 pairs")).toBeVisible()
  await waitFor(() => expect(screen.getByText(question, { selector: "h3" })).toHaveFocus())
})

it("asks before it runs anything, then shows cost and omissions and follows the run", async () => {
  answers[`GET ${root}?offset=0`] = { comparisons: [], has_more: false }
  answers[`POST ${root}/preflight`] = {
    ...preflight,
    coverage: preflight.coverage.map((c) =>
      c.source_id === "d" ? { ...c, state: "empty" } : c.source_id === "c" ? { ...c, truncated: true } : c
    )
  }
  let operation = ""
  answers[`POST ${root}`] = ({ body }: Sent) => {
    operation = String(body?.operation_id)
    answers[`GET ${root}/operations/${operation}`] = {
      comparison_id: comparisonId,
      operation_id: operation,
      job_uuid: uuid(8),
      state: "installed"
    }
    return { comparison_id: comparisonId, operation_id: operation, job_uuid: uuid(8), state: "queued" }
  }
  show()
  fireEvent.click(await screen.findByText("New comparison", asButton))
  type("Question", question)
  type("Period", "2025")
  click("Check sources")
  expect(await screen.findByText("4 sources chosen: 3 can be compared, 1 skipped")).toBeVisible()
  expect(screen.getByText("Report D: no readable text")).toBeVisible()
  expect(screen.getByText("Report C: only the first part will be read")).toBeVisible()
  expect(screen.getByText(/4 model calls to read and at most 1,200 to check/)).toBeVisible()
  expect(screen.getByText(/compare by hand/)).toBeVisible()
  expect(sent("POST", root)).toHaveLength(0)
  click("Start comparison")
  expect(await screen.findByText("Comparing sources…")).toBeVisible()
  expect(sent("POST", root)).toHaveLength(1)
  expect(sent("POST", root)[0].body).toMatchObject({
    question,
    scope: { period: "2025" },
    source_ids: ["a", "b", "c", "d"],
    selection_fingerprint: preflight.selection_fingerprint
  })
  expect(await screen.findByText(question, { selector: "h3" }, { timeout: 4000 })).toBeVisible()
  expect(sent("GET", `${root}/operations/${operation}`)).toHaveLength(1)
})

it("cannot start with one usable source and drops a preview when the choice changes", async () => {
  answers[`POST ${root}/preflight`] = {
    ...preflight,
    can_run: false,
    coverage: [
      { source_id: "a", state: "usable", truncated: false },
      { source_id: "b", state: "unavailable", truncated: false }
    ]
  }
  show({ seed: { question: "Do they agree?", sourceIds: ["a", "b"] } })
  expect(await screen.findByLabelText("Question")).toHaveValue("Do they agree?")
  expect(screen.getByLabelText("Report A")).toBeChecked()
  expect(screen.getByLabelText("Report C")).not.toBeChecked()
  expect(requests().filter((r) => r.method !== "GET")).toHaveLength(0)
  click("Check sources")
  expect(await screen.findByText("Choose at least two different readable sources.")).toBeVisible()
  expect(button("Start comparison")).toBeDisabled()
  fireEvent.click(screen.getByLabelText("Report C"))
  expect(screen.queryByText("Start comparison", asButton)).toBeNull()
})

it("keeps the question when the server cannot start and blocks a start without a model", async () => {
  answers[`POST ${root}`] = refuse(503)
  const { unmount } = show({ seed: { question, sourceIds: [] } })
  await screen.findByLabelText("Question")
  click("Check sources")
  fireEvent.click(await screen.findByText("Start comparison", asButton))
  expect(await screen.findByText(/cannot start right now/)).toBeVisible()
  expect(screen.getByLabelText("Question")).toHaveValue(question)
  unmount()
  show({ seed: { question, sourceIds: [] }, modelAvailable: false })
  await screen.findByLabelText("Question")
  click("Check sources")
  expect(await screen.findByText(/No model is available/)).toBeVisible()
  expect(button("Start comparison")).toBeDisabled()
})

it("says before starting that this server may not run the comparison", async () => {
  show({ seed: { question, sourceIds: [] }, workerOff: true })
  await screen.findByLabelText("Question")
  click("Check sources")
  expect(await screen.findByText(/may stay queued/)).toBeVisible()
  expect(button("Start comparison")).toBeEnabled()
})

it("resumes a pending run from the list and cancels it", async () => {
  const run = { comparison_id: comparisonId, operation_id: uuid(5), job_uuid: uuid(8) }
  answers[`GET ${root}?offset=0`] = {
    comparisons: [{ ...summary, state: "pending", pending_operation_id: uuid(5) }],
    has_more: false
  }
  answers[`GET ${one}`] = outline("pending")
  answers[`GET ${root}/operations/${uuid(5)}`] = { ...run, state: "running" }
  answers[`DELETE ${root}/operations/${uuid(5)}`] = { ...run, state: "canceled" }
  await openSaved()
  expect(await screen.findByText("Comparing sources…")).toBeVisible()
  click("Stop comparison")
  expect(await screen.findByText(/The comparison was stopped/)).toBeVisible()
  expect(screen.queryByText("Comparing sources…")).toBeNull()
})

/** Start a comparison from an empty list. `check` answers every look at the run. */
async function startRun(check: Answer) {
  answers[`GET ${root}?offset=0`] = { comparisons: [], has_more: false }
  answers[`POST ${root}`] = ({ body }: Sent) => {
    const run = { comparison_id: comparisonId, operation_id: String(body?.operation_id), job_uuid: uuid(8) }
    answers[`GET ${root}/operations/${run.operation_id}`] = check
    answers[`DELETE ${root}/operations/${run.operation_id}`] = { ...run, state: "canceled" }
    return { ...run, state: "queued" }
  }
  show()
  await submitRun()
}
async function submitRun() {
  fireEvent.click(await screen.findByText("New comparison", asButton))
  type("Question", question)
  click("Check sources")
  fireEvent.click(await screen.findByText("Start comparison", asButton))
  await screen.findByText("Comparing sources…")
}

it("runs again after a stop instead of repeating the old answer", async () => {
  await startRun(() => new Promise(() => {}))
  click("Stop comparison")
  expect(await screen.findByText(/was stopped/)).toBeVisible()
  await submitRun()
  const [first, second] = sent("POST", root).map((r) => r.body?.operation_id)
  expect(second).toEqual(expect.any(String))
  expect(second).not.toBe(first)
})

it("keeps following a run when the server misses one check", async () => {
  let checks = 0
  await startRun((request: Sent) => {
    if (!checks++) return refuse(502)()
    return {
      comparison_id: comparisonId,
      operation_id: request.path.split("/").at(-1),
      job_uuid: uuid(8),
      state: "installed"
    }
  })
  expect(await screen.findByText(/did not answer/, undefined, { timeout: 4000 })).toBeVisible()
  expect(button("Stop comparison")).toBeEnabled()
  expect(screen.queryByText("No saved comparisons yet.")).toBeNull()
  expect(await screen.findByText(question, { selector: "h3" }, { timeout: 4000 })).toHaveFocus()
  expect(screen.queryByText(/did not answer/)).toBeNull()
  expect(screen.getByText("The comparison is ready.")).toBeVisible()
})

it("moves the focus to what it opens, and back to the list", async () => {
  await openSaved()
  expect(screen.getByText(question, { selector: "h3" })).toHaveFocus()
  click("All comparisons")
  await waitFor(() => expect(screen.getByText("Saved comparisons")).toHaveFocus())
})

it("records each correction with a reason, reloads and returns the focus", async () => {
  await openSaved()
  const relabel = click("Change label", pair("A", "B"))
  expect(button("Save change")).toBeDisabled()
  choose("New label", "unresolved")
  type("Reason", "  ")
  expect(button("Save change")).toBeDisabled()
  type("Reason", "The groups overlap.")
  answers[`GET ${one}`] = {
    ...current,
    revision: 4,
    undo_event_id: uuid(31),
    relations: current.relations.map((r, i) => (i ? r : { ...r, label: "unresolved" }))
  }
  click("Save change")
  expect(await pair("A", "B").findByText("Your label: Not settled. Suggested: Different context.")).toBeVisible()
  expect(edits()[0]).toEqual({
    expected_revision: 3,
    edit: {
      kind: "relabel",
      position_ids: [positionIds.a, positionIds.b],
      label: "unresolved",
      reason: "The groups overlap.",
      operation_id: expect.stringMatching(/^[0-9a-f-]{36}$/)
    }
  })
  expect(sent("GET", one)).toHaveLength(2)
  await waitFor(() => expect(relabel).toHaveFocus())
})

it("splits a group and merges it back without carrying over the earlier ticks", async () => {
  await openSaved()
  const group = within(screen.getByRole("group", { name: "Group 1" }))
  click("Split group", group)
  fireEvent.click(screen.getByLabelText(/Move Report B/))
  type("Reason", "Trainees differ.")
  answers[`GET ${one}`] = {
    ...current,
    revision: 4,
    groups: [
      { id: uuid(22), position_ids: [positionIds.a, positionIds.c], dismissed: false },
      { id: uuid(23), position_ids: [positionIds.b], dismissed: false }
    ]
  }
  click("Save change")
  expect(await screen.findByRole("group", { name: "Group 2" })).toBeVisible()
  expect(edits()[0]).toMatchObject({
    expected_revision: 3,
    edit: { kind: "split", group_id: groupId, parts: [[positionIds.a, positionIds.c], [positionIds.b]] }
  })

  click("Merge groups")
  for (const box of screen.getAllByLabelText(/^Merge Group/)) fireEvent.click(box)
  type("Reason", "Same question.")
  answers[`GET ${one}`] = { ...current, revision: 5, undo_event_id: uuid(32) }
  click("Save change")
  await waitFor(() => expect(screen.queryByRole("group", { name: "Group 2" })).toBeNull())
  expect(edits()[1]).toMatchObject({ edit: { kind: "merge", group_ids: [uuid(22), uuid(23)] } })
})

it("undoes the last change and dismisses a group", async () => {
  answers[`GET ${one}`] = { ...current, undo_event_id: uuid(32) }
  await openSaved()
  click("Undo last change")
  type("Reason", "Wrong button.")
  click("Save change")
  await waitFor(() => expect(edits()).toHaveLength(1))
  expect(edits()[0]).toMatchObject({ edit: { kind: "undo", event_id: uuid(32), reason: "Wrong button." } })

  await waitFor(() => expect(screen.queryByLabelText("Reason")).toBeNull())
  click("Dismiss group", within(screen.getByRole("group", { name: "Group 1" })))
  type("Reason", "Off topic.")
  answers[`GET ${one}`] = { ...current, revision: 7, groups: [{ ...current.groups[0], dismissed: true }] }
  click("Save change")
  expect(await screen.findByText("1 dismissed group")).toBeVisible()
  expect(edits()[1]).toMatchObject({ edit: { kind: "dismiss", group_id: groupId } })
  expect(screen.queryByRole("article", { name: "Report A" })).toBeNull()
})

it("asks for a fresh decision after someone else's change and keeps the typed reason", async () => {
  await openSaved()
  click("Dismiss group")
  type("Reason", "Off topic.")
  answers[`POST ${one}/edits`] = refuse(409)
  answers[`GET ${one}`] = { ...current, revision: 9 }
  click("Save change")
  expect(await screen.findByText(/Something changed/)).toBeVisible()
  expect(screen.queryByText("Save change", asButton)).toBeNull()
  expect(edits()).toHaveLength(1)
  click("Dismiss group")
  expect(screen.getByLabelText("Reason")).toHaveValue("Off topic.")
})

it("sends the same change again after an unclear failure and keeps refused text", async () => {
  await openSaved()
  click("Dismiss group")
  type("Reason", "Off topic.")
  answers[`POST ${one}/edits`] = refuse()
  click("Save change")
  expect(await screen.findByText(/could not be confirmed/)).toBeVisible()
  expect(screen.getByLabelText("Reason")).toHaveValue("Off topic.")
  answers[`POST ${one}/edits`] = refuse(422)
  click("Save change")
  expect(await screen.findByText(/was refused/)).toBeVisible()
  expect(screen.getByLabelText("Reason")).toHaveValue("Off topic.")
  const [first, second] = edits() as { edit: { operation_id: string } }[]
  expect(second.edit.operation_id).toBe(first.edit.operation_id)
})

it("saves the owner's own note, shows who wrote it and lets a blank one remove it", async () => {
  await openSaved()
  type("What would settle this?", "A study with both groups.")
  answers[`GET ${one}`] = { ...current, revision: 4, note: { text: "A study with both groups.", actor: "101" } }
  click("Save note")
  expect(await screen.findByText("Written by you")).toBeVisible()
  expect(edits()[0]).toMatchObject({ edit: { kind: "settlement_note", text: "A study with both groups." } })
  type("What would settle this?", "")
  answers[`GET ${one}`] = { ...current, revision: 5 }
  click("Save note")
  await waitFor(() => expect(screen.queryByText("Written by you")).toBeNull())
  expect(edits()[1]).toMatchObject({ expected_revision: 4, edit: { text: "" } })
})

it("shows a newer note before the owner's text replaces it", async () => {
  await openSaved()
  type("What would settle this?", "Mine")
  answers[`GET ${one}`] = { ...current, revision: 4, note: { text: "From another tab", actor: "101" } }
  fireEvent.focus(window)
  expect(await screen.findByText(/From another tab/)).toBeVisible()
  expect(screen.getByLabelText("What would settle this?")).toHaveValue("Mine")
})

it("keeps an edited research question when the note or the comparison changes", async () => {
  await openSaved()
  click("Preview research")
  type("Research question", "My own wording")
  type("What would settle this?", "A trial")
  answers[`GET ${one}`] = { ...current, revision: 4, note: { text: "A trial", actor: "101" } }
  click("Save note")
  expect(await screen.findByText("Written by you")).toBeVisible()
  expect(screen.getByLabelText("Research question")).toHaveValue("My own wording")
  const groups = [{ id: uuid(22), position_ids: Object.values(positionIds), dismissed: false }]
  answers[`GET ${one}`] = { ...current, revision: 5, groups }
  fireEvent.focus(window)
  await waitFor(() => expect(screen.queryByLabelText("Research question")).toBeNull())
  click("Preview research")
  expect(screen.getByLabelText("Research question")).toHaveValue("My own wording")
  click("Cancel")
  click("Preview research")
  expect(screen.getByLabelText<HTMLTextAreaElement>("Research question").value).toContain(question)
})

it("starts research once, from fresh sources, and only after the owner confirms the text", async () => {
  await openSaved()
  const preview = click("Preview research")
  const box = await screen.findByLabelText("Research question")
  const text = (box as HTMLTextAreaElement).value
  expect(text).toContain(question)
  expect(text).toContain("Report A: Experienced staff completed 13% more tasks per hour remotely.")
  expect(text).toContain("Report C: Experienced staff completed 4% fewer tasks per hour remotely.")
  expect(text).toContain("Not verified by a person")
  expect(box).toHaveFocus()
  click("Cancel")
  expect(preview).toHaveFocus()
  expect(requests().filter((r) => r.method !== "GET")).toHaveLength(0)

  click("Preview research")
  type("Research question", "What next?")
  click("Start research")
  click("Start research")
  const link = await screen.findByRole("link", { name: "Open the research run" })
  const target = new URL(link.getAttribute("href")!, "https://owner.test")
  expect(Object.fromEntries(target.searchParams)).toEqual({
    from: "research-workspace",
    run: "rs_1",
    source_workspace_id: "w"
  })
  const launches = sent("POST", "/api/v1/workspaces/w/research-runs")
  expect(launches).toHaveLength(1)
  expect(Object.keys(launches[0].body!).sort()).toEqual(["created_at", "launch_id", "query", "source_snapshot"])
  expect(launches[0].body).toMatchObject({ query: "What next?" })
  expect(JSON.stringify(launches[0].body)).not.toMatch(/approv/i)
  expect(screen.getByText(/This comparison stays as it is/)).toBeVisible()
  expect(screen.getByRole("article", { name: "Report A" })).toBeVisible()
})

it("does not start research from an older version of the comparison", async () => {
  await openSaved()
  click("Preview research")
  answers[`GET ${one}`] = {
    ...current,
    revision: 4,
    groups: [
      { id: uuid(22), position_ids: [positionIds.a], dismissed: false },
      { id: uuid(23), position_ids: [positionIds.b, positionIds.c], dismissed: false }
    ]
  }
  click("Start research")
  expect(await screen.findByText(/Something changed/)).toBeVisible()
  expect(screen.queryByText("Start research", asButton)).toBeNull()
  expect(sent("POST", "/api/v1/workspaces/w/research-runs")).toHaveLength(0)
})

it("hides the findings at once when a source leaves the workspace", async () => {
  await openSaved()
  click("Dismiss group")
  act(() => {
    // The store's setter returns a promise, which would leave this act() open.
    void useWorkspaceStore.setState({ sources: sources.slice(1), selectedSourceIds: ["b", "c", "d"] })
  })
  expect(screen.queryByRole("article")).toBeNull()
  // The server may still answer with the earlier selection until the workspace has synced.
  expect(await screen.findByText(/its findings are hidden/)).toBeVisible()
  expect(screen.queryByText(/13% more/)).toBeNull()
  expect(button("Compare again")).toBeEnabled()
})

it("keeps what the owner typed when an unrelated source changes", async () => {
  const other = { ...sources[0], id: "other", title: "Unrelated", mediaId: 99 }
  useWorkspaceStore.setState({ sources: [...sources, other] })
  await openSaved()
  type("What would settle this?", "My note")
  click("Change label", pair("A", "B"))
  type("Reason", "My reason")
  act(() => {
    void useWorkspaceStore.setState({ sources: [{ ...other, title: "Renamed" }, ...sources] })
  })
  await act(async () => {})
  expect(screen.getByLabelText("What would settle this?")).toHaveValue("My note")
  expect(screen.getByLabelText("Reason")).toHaveValue("My reason")
  expect(screen.getByRole("article", { name: "Report A" })).toBeVisible()
})

it("hides the findings at once when another document takes a source's place", async () => {
  await openSaved()
  answers[`GET ${one}`] = outline("stale")
  act(() => {
    void useWorkspaceStore.setState({ sources: [{ ...sources[0], mediaId: 77 }, ...sources.slice(1)] })
  })
  expect(screen.queryByRole("article")).toBeNull()
  await waitFor(() => expect(sent("GET", one)).toHaveLength(2))
  expect(await screen.findByText(/its findings are hidden/)).toBeVisible()
})

it("clears everything on an account switch and drops the late reply", async () => {
  await openSaved()
  type("What would settle this?", "Private thought")
  let finish!: (value: unknown) => void
  answers[`GET ${one}`] = () => new Promise((resolve) => (finish = resolve))
  fireEvent.focus(window)
  await waitFor(() => expect(sent("GET", one)).toHaveLength(2))
  fireEvent(window, new Event("tldw:auth-principal-changed"))
  expect(screen.queryByRole("article")).toBeNull()
  expect(screen.queryByDisplayValue("Private thought")).toBeNull()
  await act(async () => finish(current))
  expect(screen.queryByRole("article")).toBeNull()
  expect(screen.queryByText(question)).toBeNull()
  expect(screen.getByText(/Reopen this/)).toBeVisible()
})

it("starts afresh in another workspace and drops the late reply", async () => {
  const shown = await openSaved()
  type("What would settle this?", "Private thought")
  let finish!: (value: unknown) => void
  answers[`GET ${one}`] = () => new Promise((resolve) => (finish = resolve))
  fireEvent.focus(window)
  await waitFor(() => expect(sent("GET", one)).toHaveLength(2))
  answers["GET /api/v1/workspaces/w2/comparisons?offset=0"] = { comparisons: [], has_more: false }
  rememberCanonicalArtifactWorkspace("w2", "scope")
  act(() => {
    void useWorkspaceStore.setState({ workspaceId: "w2", serverWorkspace: { scopeKey: "scope", id: "w2" } as never })
  })
  shown.rerender(
    <MemoryRouter>
      <DisagreementExplorer workspaceId="w2" scopeKey="scope" onClose={vi.fn()} />
    </MemoryRouter>
  )
  expect(screen.queryByRole("article")).toBeNull()
  expect(screen.queryByDisplayValue("Private thought")).toBeNull()
  await act(async () => finish(current))
  await waitFor(() => expect(sent("GET", "/api/v1/workspaces/w2/comparisons?offset=0")).toHaveLength(1))
  fireEvent.focus(window)
  await waitFor(() => expect(sent("GET", "/api/v1/workspaces/w2/comparisons?offset=0")).toHaveLength(2))
  expect(screen.queryByRole("article")).toBeNull()
  expect(screen.queryByText(question)).toBeNull()
  // The comparison that was open belongs to the first workspace, so nothing asks the second one for it.
  expect(sent("GET", `/api/v1/workspaces/w2/comparisons/${comparisonId}`)).toHaveLength(0)
})

it("hides the findings when access is refused", async () => {
  await openSaved()
  answers[`GET ${one}`] = refuse(403)
  fireEvent.focus(window)
  expect(await screen.findByText(/unavailable/)).toBeVisible()
  expect(screen.queryByRole("article")).toBeNull()
})

it("runs again on the version on screen and erases only after a second confirmation", async () => {
  answers[`GET ${one}`] = outline("stale")
  await openSaved()
  click("Compare again")
  expect(screen.getByLabelText("Question")).toHaveValue(question)
  answers[`POST ${root}`] = ({ body }: Sent) => ({
    comparison_id: comparisonId,
    operation_id: body?.operation_id,
    job_uuid: null,
    state: "failed"
  })
  click("Check sources")
  fireEvent.click(await screen.findByText("Start comparison", asButton))
  expect(await screen.findByText(/The comparison did not finish/)).toBeVisible()
  expect(sent("POST", root)[0].body).toMatchObject({
    target: { comparison_id: comparisonId, expected_revision: 3 }
  })

  fireEvent.click(await screen.findByText(question))
  fireEvent.click(await screen.findByText("Delete comparison", asButton))
  expect(requests().filter((r) => r.method === "DELETE")).toHaveLength(0)
  answers[`GET ${root}?offset=0`] = { comparisons: [], has_more: false }
  const before = io.request.getMockImplementation()!
  io.request.mockImplementation(async (request: Sent) =>
    request.method === "DELETE" ? { comparison_id: comparisonId, state: "deleted" } : before(request)
  )
  click("Delete for good")
  expect(await screen.findByText("No saved comparisons yet.")).toBeVisible()
  expect(requests().find((r) => r.method === "DELETE")!.path).toMatch(
    new RegExp(`^${one}\\?expected_revision=3&operation_id=[0-9a-f-]{36}$`)
  )
})

it("can compare again after someone else's change", async () => {
  await openSaved()
  click("Compare again")
  type("Question", "A better question")
  click("Check sources")
  answers[`POST ${root}`] = refuse(409)
  answers[`GET ${one}`] = { ...current, revision: 9 }
  fireEvent.click(await screen.findByText("Start comparison", asButton))
  expect(await screen.findByText(/Something changed/)).toBeVisible()
  expect(screen.getByLabelText("Question")).toHaveValue("A better question")
  click("Check sources")
  fireEvent.click(await screen.findByText("Start comparison", asButton))
  await waitFor(() => expect(sent("POST", root)).toHaveLength(2))
  expect(sent("POST", root).map((r) => (r.body?.target as { expected_revision: number }).expected_revision)).toEqual([3, 9])
})

it("lists earlier changes with their reasons", async () => {
  answers[`GET ${one}/history?after=0`] = {
    events: [
      {
        event_id: uuid(31),
        revision: 2,
        kind: "relabel",
        target_event_id: null,
        actor: "101",
        created_at: "2026-12-22T10:00:00Z",
        reason: "Same staff.",
        edit: {}
      }
    ],
    has_more: false
  }
  await openSaved()
  click("Show history")
  expect(await screen.findByText("Same staff.")).toBeVisible()
  expect(screen.getByText(/Label changed/)).toBeVisible()
})

it("asks for the source from the place of the passage", async () => {
  const preview = vi.spyOn(tldwClient, "getWorkspaceSourcePreview").mockRejectedValue(new Error("none"))
  answers[`GET ${one}`] = {
    ...current,
    positions: current.positions.map((p) => ({
      ...p,
      passages: p.passages.map((q) => ({ ...q, start: q.start + 9960, end: q.end + 9960 }))
    }))
  }
  await openSaved()
  const card = within(screen.getByRole("article", { name: "Report B" }))
  fireEvent.click(card.getAllByLabelText("Open Report B")[0])
  await waitFor(() => expect(preview).toHaveBeenCalled())
  expect(preview.mock.calls[0].slice(0, 2)).toEqual(["w", "b"])
  expect(preview.mock.calls[0][2]).toEqual({ max_chars: 5400, chunk_limit: 0, start_char: 8200 })
})

it("retries a lost start with the same request, even after the result has arrived", async () => {
  await openSaved()
  click("Compare again")
  click("Check sources")
  answers[`POST ${root}`] = refuse()
  fireEvent.click(await screen.findByText("Start comparison", asButton))
  expect(await screen.findByText(/could not be confirmed/)).toBeVisible()
  answers[`GET ${one}`] = { ...current, revision: 4, run_id: uuid(3) }
  fireEvent.focus(window)
  await waitFor(() => expect(sent("GET", one)).toHaveLength(2))
  await waitFor(() => expect(button("Start comparison")).toBeEnabled())
  fireEvent.click(button("Start comparison"))
  await waitFor(() => expect(sent("POST", root)).toHaveLength(2))
  const [first, second] = sent("POST", root).map((r) => r.body)
  expect(second).toEqual(first)
})

it("keeps a refusal in view beside a form far down the page", async () => {
  await openSaved()
  expect(screen.getAllByRole("status")[0]).toHaveClass("sticky", "top-0")
})

it("drops a filter that no longer has anything to show", async () => {
  const [A, B, C] = [positionIds.a, positionIds.b, positionIds.c]
  const two = {
    ...current,
    positions: current.positions.map((p) =>
      p.source_id === "a" ? p : { ...p, scope: { ...p.scope, period: { ...p.scope.period, value: "2024" } } }
    ),
    groups: [
      { id: uuid(21), position_ids: [A], dismissed: false },
      { id: uuid(22), position_ids: [B, C], dismissed: false }
    ]
  }
  answers[`GET ${one}`] = two
  await openSaved()
  choose("Filter by period", "2024")
  expect(screen.getByText("Showing 2 of 3 findings and 1 of 3 pairs")).toBeVisible()
  answers[`GET ${one}`] = { ...two, revision: 4, groups: [two.groups[0], { ...two.groups[1], dismissed: true }] }
  fireEvent.focus(window)
  expect(await screen.findByText("1 dismissed group")).toBeVisible()
  expect(screen.getByLabelText("Filter by period")).toHaveValue("")
  expect(screen.getByText("Showing 1 of 1 findings and 0 of 0 pairs")).toBeVisible()
})

it("says how many sources fit when too many are chosen", async () => {
  const many = Array.from({ length: 101 }, (_, i) => ({ ...sources[0], id: "s" + i, title: "Paper " + i, mediaId: i + 1 }))
  useWorkspaceStore.setState({ sources: many, selectedSourceIds: many.map((source) => source.id) })
  show()
  fireEvent.click(await screen.findByText("New comparison", asButton))
  type("Question", question)
  expect(button("Check sources")).toBeDisabled()
  expect(screen.getByText("Choose at most 100 sources.")).toBeVisible()
  fireEvent.click(screen.getByLabelText("Paper 7"))
  expect(screen.queryByText("Choose at most 100 sources.")).toBeNull()
  expect(button("Check sources")).toBeEnabled()
})

it("never proposes a label of its own when the owner changes one", async () => {
  await openSaved()
  click("Change label", pair("A", "B"))
  type("Reason", "The groups overlap.")
  expect(screen.getByLabelText("New label")).toHaveValue("")
  expect(button("Save change")).toBeDisabled()
  choose("New label", "unresolved")
  expect(button("Save change")).toBeEnabled()
})

it("keeps the compared pairs a list", async () => {
  await openSaved()
  const group = screen.getByRole("group", { name: "Report A and Report B" })
  const item = group.closest("li")
  expect(item).not.toBeNull()
  expect(item).not.toHaveAttribute("role")
})

it("counts one in the singular", async () => {
  answers[`GET ${one}`] = {
    ...current,
    skipped_pairs: 1,
    searches: current.searches.map((search) => (search.source_id === "d" ? { ...search, state: "incomplete", omitted: 1 } : search))
  }
  await openSaved()
  expect(screen.getByText("Search incomplete: 1 possible finding left out")).toBeVisible()
  expect(screen.getByText("1 pair was not compared because of the limit.")).toBeVisible()
})

it("drafts the research question in the words of the screen", async () => {
  await openSaved()
  click("Preview research")
  const draft = (await screen.findByLabelText<HTMLTextAreaElement>("Research question")).value
  expect(draft).toContain("Direct conflict, unknown: definition. Not verified by a person.")
  expect(io.said).toHaveBeenCalledWith("playground:comparison.dimension.definition")
  for (const key of ["openPoints", "draftUnknown", "unverified"])
    expect(io.said).toHaveBeenCalledWith("playground:comparison." + key)
})
