import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { useWorkspaceStore } from "@/store/workspace"
import { bindWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec"
import type { GeneratedArtifact, WorkspaceSource } from "@/types/workspace"
import { ClaimLedger } from "../ClaimLedger"

const io = vi.hoisted(() => ({ request: vi.fn(), scope: vi.fn(), download: vi.fn() }))
vi.mock("@/utils/download-blob", () => ({ downloadBlob: io.download }))
vi.mock("@/services/background-proxy", () => ({
  bgRequest: io.request,
  sanitizeResponseData: (data: unknown) => data
}))
vi.mock("@/services/service-prompts", () => ({ loadServicePromptSnapshot: io.scope }))
const language = vi.hoisted(() => ({ value: undefined as string | undefined }))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    i18n: { language: language.value },
    t: (_key: string, fallback: string, params?: Record<string, unknown>) =>
      fallback.replace(/{{(\w+)}}/g, (_, key) => String(params?.[key]))
  })
}))

const path = "/api/v1/workspaces/w/artifacts/saved/ledger"
const version = "saved:v2"
const id = (i: number) => "11111111-1111-4111-8111-11111111111" + i
const head = { artifact_version_id: version, ledger_id: id(1), run_id: id(2), revision: 5 }
const time = "2026-12-17T10:00:00Z"
const rows = [1, 2].map((n) => ({
  occurrence_id: id(n + 2),
  unit_key: "data_table:row:" + n,
  unit_ordinal: n,
  action: "pending",
  review_version: 0,
  checked_at: time,
  machine_status: "verified",
  issues: [],
  evidence: n === 1 ? [{ source_id: "src", start: 3, end: 17, snippet: "Live statement" }] : []
}))
const current = { ...head, state: "current", expected_units: 2, checked_units: 2, occurrences: rows }
const stale = { ...head, state: "stale", occurrences: [] }
const sources: WorkspaceSource[] = [
  { id: "src", title: "Notebook", type: "document", mediaId: 7, addedAt: new Date() }
]
const table: GeneratedArtifact = {
  id: "local",
  status: "completed",
  title: "Output",
  type: "data_table",
  createdAt: new Date(),
  content: "| Rate |\n| --- |\n| 13% |\n| 13% |",
  workspaceArtifactId: "saved",
  workspaceArtifactVersion: 2,
  artifactVersionId: version,
  ownerId: "101",
  ownerScope: "user"
}
function open(changes: Partial<GeneratedArtifact> = {}, onCompare?: (seed: unknown) => void) {
  const artifact = bindWorkspaceArtifactOrigin({ ...table, ...changes }, "scope", "w")
  useWorkspaceStore.setState({
    workspaceId: "w",
    generatedArtifacts: [artifact],
    sources,
    selectedSourceIds: ["src"]
  })
  return render(
    <ClaimLedger
      workspaceId="w"
      scopeKey="scope"
      artifact={artifact}
      sources={sources}
      onCompare={onCompare}
      onJump={vi.fn()}
    />
  )
}
const row = (n: number) => within(screen.getAllByRole("listitem")[n - 1])
const click = (name: string) => fireEvent.click(screen.getByRole("button", { name }))
const sent = () => io.request.mock.calls.map(([request]) => request).filter((r) => r.method === "POST")

beforeEach(() => {
  language.value = undefined
  const signal = new AbortController().signal
  io.download.mockReset()
  io.scope.mockReset().mockResolvedValue({
    scopeKey: "scope",
    requestScope: { config: { serverUrl: "https://owner.test" }, userId: "101" },
    scopeSignal: signal,
    scopeInvalidatedSignal: signal,
    release: vi.fn()
  })
  io.request.mockReset().mockResolvedValue(current)
})

it("admits only the scoped ledger routes with their correct methods and preconditions", () => {
  const get = path + "?artifact_version_id=saved%3Av2"
  const history =
    path +
    "/" +
    id(3) +
    "/history?ledger_id=" +
    id(1) +
    "&run_id=" +
    id(2) +
    "&artifact_version_id=saved%3Av2&after=0"
  const poll = path + "/rechecks/" + id(5) + "?ledger_id=" + id(1)
  const sheet = `${path}/worksheet?artifact_version_id=saved%3Av2&format=csv&ledger_id=${id(1)}&run_id=${id(2)}&expected_ledger_revision=5`
  for (const bad of [
    sheet.replace("csv", "html"),
    sheet.replace("=5", "=-1"),
    sheet + "&reason=true",
    sheet.replace("/worksheet", "/worksheet/path"),
    sheet.replace("&format=csv", "")
  ]) {
    expect(isServicePromptRequestPath(bad, "GET")).toBe(false)
  }
  for (const url of [get, history, poll, sheet]) {
    expect(isServicePromptRequestPath(url, "GET")).toBe(true)
    expect(isServicePromptRequestPath(url, "POST")).toBe(false)
    expect(isServicePromptRequestPath(url + "&ledger_id=" + id(1), "GET")).toBe(false)
  }
  for (const url of [path, path + "/rechecks", path + "/" + id(3) + "/decisions"]) {
    expect(isServicePromptRequestPath(url, "POST")).toBe(true)
    expect(isServicePromptRequestPath(url, "GET")).toBe(false)
  }
  expect(isServicePromptRequestPath(get + "#fragment", "GET")).toBe(false)
  expect(isServicePromptRequestPath(path + "/bad/decisions", "POST")).toBe(false)
  expect(isServicePromptRequestPath(history.replace("after=0", "after=-1"), "GET")).toBe(false)
})

it("binds decisions to a checked occurrence even with duplicate wording and keeps machine findings", async () => {
  io.request
    .mockResolvedValueOnce(current)
    .mockResolvedValueOnce({ ...head, revision: 6, event_id: id(6) })
    .mockResolvedValue({
      ...current,
      revision: 6,
      occurrences: [{ ...rows[0], action: "approve", review_version: 1 }, rows[1]]
    })
  open()
  expect(await screen.findByText("Live statement")).toBeVisible()
  expect(io.request.mock.calls[0][0]).toMatchObject({
    path: path + "?artifact_version_id=saved%3Av2",
    method: "GET",
    headers: { "X-TLDW-Expected-User-ID": "101" }
  })
  expect(row(2).getByRole("button", { name: "Approve" })).toBeDisabled()
  fireEvent.click(row(1).getByRole("button", { name: "Approve" }))
  expect(await screen.findByText("Approved")).toBeVisible()
  expect(row(1).getByText("Supported")).toBeVisible()
  expect(sent()).toHaveLength(1)
  expect(sent()[0].path).toBe(path + "/" + id(3) + "/decisions")
  expect(sent()[0].body).toEqual({
    ledger_id: id(1),
    run_id: id(2),
    artifact_version_id: version,
    operation_id: expect.stringMatching(/^[a-f0-9-]{36}$/),
    expected_ledger_revision: 5,
    expected_review_version: 0,
    action: "approve"
  })
  expect(useWorkspaceStore.getState().generatedArtifacts[0].data).toBeUndefined()
})

it("offers a comparison only for a row that is still contested when it is read again", async () => {
  const compare = vi.fn()
  io.request.mockResolvedValue({
    ...current,
    occurrences: [{ ...rows[0], machine_status: "contested" }, rows[1]]
  })
  open({}, compare)
  const start = await screen.findByRole("button", { name: "Compare evidence" })
  fireEvent.click(start)
  await waitFor(() => expect(compare).toHaveBeenCalledTimes(1))
  expect(compare.mock.calls[0][0]).toEqual({
    question: "Do the sources agree on this? Rate: 13%",
    sourceIds: ["src"]
  })
  expect(io.request).toHaveBeenCalledTimes(2)
  expect(sent()).toHaveLength(0)

  io.request.mockResolvedValue(current)
  fireEvent.click(await screen.findByRole("button", { name: "Compare evidence" }))
  expect(await screen.findByText(/The ledger changed/)).toBeVisible()
  expect(compare).toHaveBeenCalledTimes(1)
  expect(screen.queryByRole("button", { name: "Compare evidence" })).toBeNull()
})

it("shows no comparison entry while the server has comparisons switched off", async () => {
  io.request.mockResolvedValue({
    ...current,
    occurrences: [{ ...rows[0], machine_status: "contested" }, rows[1]]
  })
  open()
  await screen.findByText("Live statement")
  expect(screen.queryByRole("button", { name: "Compare evidence" })).toBeNull()
})

it("refetches after a stale decision without replaying it or retaining evidence and reasons", async () => {
  io.request.mockResolvedValueOnce(current).mockRejectedValueOnce({ status: 409 }).mockResolvedValue(stale)
  open()
  await screen.findByText("Live statement")
  const reason = row(1).getByLabelText("Review reason")
  expect(row(1).getByRole("button", { name: "Flag" })).toBeDisabled()
  fireEvent.change(reason, { target: { value: "Please check" } })
  fireEvent.click(row(1).getByRole("button", { name: "Flag" }))
  expect(await screen.findByText(/Evidence changed or is unavailable/)).toBeVisible()
  expect(screen.queryByText("Live statement")).toBeNull()
  expect(screen.queryByDisplayValue("Please check")).toBeNull()
  expect(screen.queryByRole("button", { name: "Approve" })).toBeNull()
  expect(sent().map((r) => r.body.action)).toEqual(["flag"])
  expect(sent()[0].body.reason).toBe("Please check")
  expect(screen.getByRole("button", { name: "Recheck table" })).toBeEnabled()
})

it("hides stale approvals and rechecks all rows with the current head only after confirmation", async () => {
  io.request.mockResolvedValueOnce(stale).mockResolvedValueOnce({ state: "failed", run_id: null })
  open()
  expect(await screen.findByText(/Evidence changed or is unavailable/)).toBeVisible()
  click("Recheck table")
  expect(sent()).toHaveLength(0)
  click("Start recheck")
  await waitFor(() => expect(sent()).toHaveLength(1))
  expect(sent()[0].body).toMatchObject({ scope: "full", expected_ledger_revision: 5, run_id: id(2) })
})

it("targets only the selected occurrence and reuses the operation on an ambiguous submission failure", async () => {
  io.request
    .mockResolvedValueOnce(current)
    .mockRejectedValueOnce(new TypeError("offline"))
    .mockImplementationOnce(async (request) => ({
      state: "superseded",
      operation_id: request.body.operation_id,
      job_uuid: id(5),
      run_id: null
    }))
  open()
  await screen.findByText("Live statement")
  fireEvent.click(row(2).getByRole("button", { name: "Recheck row" }))
  click("Start recheck")
  fireEvent.click(await screen.findByRole("button", { name: "Retry request" }))
  expect(await screen.findByText(/superseded/i)).toBeVisible()
  expect(sent()).toHaveLength(2)
  expect(sent()[0].body).toMatchObject({ scope: "targeted", occurrence_ids: [id(4)] })
  expect(sent()[1].body).toEqual(sent()[0].body)
})

it("only shows inherited approvals with provenance and reads the original decision history", async () => {
  io.request
    .mockResolvedValueOnce({
      ...current,
      occurrences: [
        { ...rows[0], action: "approve", origin_run_id: id(7), origin_occurrence_id: id(8) },
        rows[1]
      ]
    })
    .mockResolvedValueOnce({
      events: [
        {
          event_id: id(9),
          action: "approve",
          reason: "Verified in notes",
          actor: "101",
          review_version: 1,
          decided_at: time
        }
      ]
    })
  open()
  await screen.findByText("Approved")
  fireEvent.click(screen.getByRole("button", { name: "Earlier history" }))
  expect(await screen.findByText("Verified in notes")).toBeVisible()
  expect(io.request.mock.calls[1][0].path).toBe(
    path +
      "/" +
      id(8) +
      "/history?ledger_id=" +
      id(1) +
      "&run_id=" +
      id(7) +
      "&artifact_version_id=saved%3Av2&after=0"
  )
  expect(row(1).getByRole("button", { name: "Reopen" })).toBeEnabled()
})

it("clears private passages on permission loss when the window regains focus", async () => {
  io.request.mockResolvedValueOnce(current).mockRejectedValueOnce({ status: 403 })
  open()
  await screen.findByText("Live statement")
  fireEvent.focus(window)
  await waitFor(() => expect(screen.queryByText("Live statement")).toBeNull())
  expect(await screen.findByText(/Owner review unavailable/)).toBeVisible()
  expect(screen.queryByRole("button", { name: "Recheck table" })).toBeNull()
})

it("ignores late responses after the visible native table is replaced", async () => {
  let finish!: (result: unknown) => void
  io.request.mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = resolve
      })
  )
  open()
  await waitFor(() => expect(io.request).toHaveBeenCalledTimes(1))
  await act(async () => {
    useWorkspaceStore.setState({ generatedArtifacts: [] })
    finish(current)
  })
  expect(screen.queryByText("Live statement")).toBeNull()
  expect(screen.queryByRole("button", { name: "Approve" })).toBeNull()
})

it.each([
  { ...current, artifact_version_id: "saved:v1" },
  { ...current, occurrences: [rows[0], rows[0]] },
  { ...current, occurrences: [{ ...rows[0], action: "approve" }, rows[1]] },
  { ...current, expected_units: 3 }
])("refuses a mismatched snapshot without showing its evidence", async (payload) => {
  io.request.mockResolvedValue(payload)
  open()
  expect(await screen.findByText(/Owner review unavailable/)).toBeVisible()
  expect(screen.queryByText("Live statement")).toBeNull()
  expect(screen.queryByRole("button", { name: "Approve" })).toBeNull()
})

it("keeps row review independent of whole-output review and requires reopening a rejected claim", async () => {
  const rejected = { ...rows[0], review_version: 1, action: "reject", machine_status: "refuted" }
  const prior = { ...current, occurrences: [rejected, rows[1]] }
  io.request
    .mockResolvedValueOnce(prior)
    .mockResolvedValueOnce({ ...head, revision: 6, event_id: id(8) })
    .mockResolvedValueOnce({
      ...prior,
      revision: 6,
      occurrences: [{ ...rejected, action: "pending", review_version: 2 }, rows[1]]
    })
    .mockResolvedValueOnce({ ...head, revision: 7, event_id: id(9) })
    .mockResolvedValue({ ...prior, revision: 7 })
  open({ reviewStatus: "accepted" })
  await screen.findByText("Rejected")
  expect(row(1).queryByRole("button", { name: "Approve" })).toBeNull()
  click("Reopen")
  await waitFor(() => expect(row(1).getByRole("button", { name: "Reject" })).toBeEnabled())
  expect(row(1).getByRole("button", { name: "Approve" })).toBeDisabled()
  fireEvent.click(row(1).getByRole("button", { name: "Reject" }))
  await screen.findByText("Rejected")
  expect(
    sent().map(({ body }) => [body.action, body.expected_ledger_revision, body.expected_review_version])
  ).toEqual([
    ["reopen", 5, 1],
    ["reject", 6, 2]
  ])
  expect(useWorkspaceStore.getState().generatedArtifacts[0].reviewStatus).toBe("accepted")
})

it("discards decisions and evidence immediately on an account switch", async () => {
  open()
  await screen.findByText("Live statement")
  fireEvent(window, new Event("tldw:auth-principal-changed"))
  expect(screen.queryByText("Live statement")).toBeNull()
  expect(screen.queryByRole("button", { name: "Approve" })).toBeNull()
  expect(screen.queryByRole("button", { name: "Refresh ledger" })).toBeNull()
  expect(await screen.findByText(/Reopen this table in the current workspace/)).toBeVisible()
  expect(io.request).toHaveBeenCalledTimes(1)
})

it("withdraws open evidence when a source is removed without waiting for a tab switch", async () => {
  // The server can still report the previous selection until workspace sync completes.
  io.request.mockResolvedValue(current)
  open()
  await screen.findByText("Live statement")
  await act(async () => {
    useWorkspaceStore.setState({ sources: [], selectedSourceIds: [] })
  })
  expect(screen.queryByText("Live statement")).toBeNull()
  expect(await screen.findByText(/Evidence changed or is unavailable/)).toBeVisible()
  expect(sent()).toHaveLength(0)
})

it.each([
  ["JSON", "json", "application/json"],
  ["CSV", "csv", "text/csv"],
  ["Markdown", "md", "text/markdown"]
])("downloads only server-projected %s for the pinned owner run", async (label, format, mime) => {
  io.request.mockResolvedValueOnce(current).mockResolvedValueOnce("β sheet")
  open()
  await screen.findByText("Live statement")
  click(`Download ${label} worksheet`)
  await waitFor(() => expect(io.download).toHaveBeenCalledTimes(1))
  const [blob, file] = io.download.mock.calls[0]
  expect(file).toBe("claim-worksheet." + format)
  expect(blob.type).toContain(mime)
  expect(blob.size).toBe(new Blob(["β sheet"]).size)
  const request = io.request.mock.calls[1][0]
  expect(request).toMatchObject({
    method: "GET",
    responseType: "text",
    headers: { "X-TLDW-Expected-User-ID": "101" }
  })
  const url = new URL(request.path, "https://owner.test")
  expect(url.pathname).toBe(path + "/worksheet")
  expect(Object.fromEntries(url.searchParams)).toEqual({
    format,
    artifact_version_id: version,
    run_id: id(2),
    ledger_id: id(1),
    expected_ledger_revision: "5"
  })
  expect(sent()).toHaveLength(0)
})

it.each([403, 409])("discards worksheet and clears passages on HTTP %s", async (status) => {
  io.request.mockResolvedValueOnce(current).mockRejectedValueOnce({ status }).mockResolvedValue(stale)
  open()
  await screen.findByText("Live statement")
  click("Download CSV worksheet")
  await screen.findByText(status === 409 ? /Evidence changed or is unavailable/ : /Owner review unavailable/)
  expect(screen.queryByText("Live statement")).toBeNull()
  expect(screen.queryByRole("button", { name: /Download .* worksheet/ })).toBeNull()
  expect(io.download).not.toHaveBeenCalled()
})

it("discards a late worksheet after switching away from the table", async () => {
  let finish!: (value: string) => void
  io.request.mockResolvedValueOnce(current).mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = resolve
      })
  )
  open()
  await screen.findByText("Live statement")
  click("Download Markdown worksheet")
  await waitFor(() => expect(io.request).toHaveBeenCalledTimes(2))
  expect(screen.getByRole("button", { name: "Download CSV worksheet" })).toBeDisabled()
  await act(async () => {
    useWorkspaceStore.setState({ generatedArtifacts: [] })
    finish("late worksheet")
  })
  expect(io.download).not.toHaveBeenCalled()
})

const reason = (n: number) => row(n).getByLabelText("Review reason")
const approved = {
  ...current,
  revision: 6,
  occurrences: [{ ...rows[0], action: "approve", review_version: 1 }, rows[1]]
}

it("reads again in the background without taking the list, a typed reason or the focus away", async () => {
  open()
  await screen.findByText("Live statement")
  const item = screen.getAllByRole("listitem")[1]
  reason(2).focus()
  fireEvent.change(reason(2), { target: { value: "Wrong year" } })
  let finish!: (value: unknown) => void
  io.request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)))
  fireEvent.focus(window)
  await waitFor(() => expect(io.request).toHaveBeenCalledTimes(2))
  expect(screen.getAllByRole("listitem")[1]).toBe(item)
  expect(row(1).getByRole("button", { name: "Approve" })).toBeEnabled()
  await act(async () => finish(current))
  expect(screen.getAllByRole("listitem")[1]).toBe(item)
  expect(reason(2)).toHaveValue("Wrong year")
  expect(reason(2)).toHaveFocus()
})

it("keeps a press made during a background read", async () => {
  open()
  await screen.findByText("Live statement")
  let finish!: (value: unknown) => void
  io.request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)))
  fireEvent.focus(window)
  await waitFor(() => expect(io.request).toHaveBeenCalledTimes(2))
  io.request.mockResolvedValueOnce({ ...head, revision: 6, event_id: id(6) }).mockResolvedValue(approved)
  fireEvent.click(row(1).getByRole("button", { name: "Approve" }))
  await act(async () => finish(current))
  expect(await screen.findByText("Approved")).toBeVisible()
  expect(sent()).toHaveLength(1)
})

it("closes the recheck question at once, so nothing can be sent after a later Cancel", async () => {
  open()
  await screen.findByText("Live statement")
  fireEvent.click(row(2).getByRole("button", { name: "Recheck row" }))
  let finish!: (value: unknown) => void
  io.request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)))
  fireEvent.focus(window)
  await waitFor(() => expect(io.request).toHaveBeenCalledTimes(2))
  io.request.mockResolvedValue({ state: "failed", run_id: null })
  fireEvent.click(screen.getByRole("button", { name: "Start recheck" }))
  expect(screen.queryByRole("button", { name: "Cancel" })).toBeNull()
  expect(sent()).toHaveLength(0)
  await act(async () => finish(current))
  await waitFor(() => expect(sent()).toHaveLength(1))
})

it("keeps the outcome of a recheck when the owner comes back to the window", async () => {
  open()
  await screen.findByText("Live statement")
  io.request
    .mockImplementationOnce(async (request) => ({
      state: "failed",
      operation_id: request.body.operation_id,
      job_uuid: id(5),
      run_id: null
    }))
    .mockResolvedValue(current)
  fireEvent.click(row(2).getByRole("button", { name: "Recheck row" }))
  fireEvent.click(screen.getByRole("button", { name: "Start recheck" }))
  expect(await screen.findByText(/^Recheck failed/)).toBeVisible()
  await waitFor(() => expect(screen.getByRole("button", { name: "Refresh ledger" })).toBeEnabled())
  const before = io.request.mock.calls.length
  fireEvent.focus(window)
  await waitFor(() => expect(io.request.mock.calls.length).toBeGreaterThan(before))
  await act(async () => {})
  expect(screen.getByText(/^Recheck failed/)).toBeVisible()
  // A message about a missing answer ends with the next answer.
  io.request.mockRejectedValueOnce({ status: 502 })
  fireEvent.focus(window)
  expect(await screen.findByText(/did not answer/)).toBeVisible()
  fireEvent.focus(window)
  await waitFor(() => expect(screen.queryByText(/did not answer/)).toBeNull())
})

it("moves the focus to the row's next control after a decision and keeps other reasons", async () => {
  io.request
    .mockResolvedValueOnce(current)
    .mockResolvedValueOnce({ ...head, revision: 6, event_id: id(6) })
    .mockResolvedValue(approved)
  open()
  await screen.findByText("Live statement")
  fireEvent.change(reason(1), { target: { value: "Matches the table" } })
  fireEvent.change(reason(2), { target: { value: "Check later" } })
  const approve = row(1).getByRole("button", { name: "Approve" })
  approve.focus()
  fireEvent.click(approve)
  await screen.findByText("Approved")
  await waitFor(() => expect(row(1).getByRole("button", { name: "Reopen" })).toHaveFocus())
  expect(reason(1)).toHaveValue("")
  expect(reason(2)).toHaveValue("Check later")
})

it("gives the focus back when a confirmation or a history is closed", async () => {
  open()
  await screen.findByText("Live statement")
  const press = (button: HTMLElement) => {
    button.focus()
    fireEvent.click(button)
  }
  press(row(2).getByRole("button", { name: "Recheck row" }))
  press(row(2).getByRole("button", { name: "Cancel" }))
  await waitFor(() => expect(row(2).getByRole("button", { name: "Recheck row" })).toHaveFocus())
  io.request.mockResolvedValueOnce({ events: [] })
  press(row(2).getByRole("button", { name: "Review history" }))
  press(await row(2).findByRole("button", { name: "Hide history" }))
  await waitFor(() => expect(row(2).getByRole("button", { name: "Review history" })).toHaveFocus())
})

it("ends an open confirmation when the ledger moved on, so nothing stays locked", async () => {
  open()
  await screen.findByText("Live statement")
  fireEvent.click(row(2).getByRole("button", { name: "Recheck row" }))
  fireEvent.focus(window)
  await waitFor(() => expect(io.request).toHaveBeenCalledTimes(2))
  expect(screen.getByRole("button", { name: "Start recheck" })).toBeVisible()
  io.request.mockResolvedValue(approved)
  fireEvent.focus(window)
  expect(await screen.findByText("Approved")).toBeVisible()
  expect(screen.queryByRole("button", { name: "Start recheck" })).toBeNull()
  expect(row(2).getByRole("button", { name: "Recheck row" })).toBeEnabled()
})

it("keeps the list when the server does not answer, but never an answer that does not fit", async () => {
  open()
  await screen.findByText("Live statement")
  io.request.mockRejectedValueOnce({ status: 502 })
  fireEvent.focus(window)
  expect(await screen.findByText(/did not answer/)).toBeVisible()
  expect(screen.getByText("Live statement")).toBeVisible()
  io.request.mockResolvedValueOnce({ ...current, artifact_version_id: "saved:v1" })
  fireEvent.focus(window)
  expect(await screen.findByText(/Owner review unavailable/)).toBeVisible()
  expect(screen.queryByText("Live statement")).toBeNull()
})

it("does not compare, or show, a passage whose source has just left the workspace", async () => {
  const compare = vi.fn()
  const contested = { ...current, occurrences: [{ ...rows[0], machine_status: "contested" }, rows[1]] }
  io.request.mockResolvedValue(contested)
  open({}, compare)
  const start = await screen.findByRole("button", { name: "Compare evidence" })
  let finish!: (value: unknown) => void
  io.request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)))
  fireEvent.click(start)
  await waitFor(() => expect(io.request).toHaveBeenCalledTimes(2))
  await act(async () => {
    useWorkspaceStore.setState({ sources: [], selectedSourceIds: [] })
    finish(contested)
  })
  expect(compare).not.toHaveBeenCalled()
  expect(screen.queryByText("Live statement")).toBeNull()
})

it("follows a long recheck to its end with the ledger on screen", async () => {
  vi.useFakeTimers()
  try {
    let polls = 0
    io.request.mockImplementation(async (request) => {
      const job = { operation_id: "", job_uuid: id(5), run_id: null as string | null, state: "running" }
      if (request.method === "POST") return { ...job, operation_id: (job.operation_id = request.body.operation_id) }
      if (!request.path.includes("/rechecks/")) return current
      const operation_id = request.path.split("/rechecks/")[1].split("?")[0]
      return ++polls < 90 ? { ...job, operation_id } : { ...job, operation_id, state: "installed", run_id: id(7) }
    })
    open()
    await act(async () => void (await vi.advanceTimersByTimeAsync(0)))
    click("Recheck table")
    click("Start recheck")
    await act(async () => void (await vi.advanceTimersByTimeAsync(400_000)))
    expect(polls).toBeGreaterThan(60)
    expect(polls).toBeLessThan(90)
    expect(screen.getByText(/Still checking/)).toBeVisible()
    expect(screen.getByText("Live statement")).toBeVisible()
    expect(screen.queryByRole("button", { name: "Retry request" })).toBeNull()
    await act(async () => void (await vi.advanceTimersByTimeAsync(600_000)))
    expect(screen.getByText(/Recheck installed/)).toBeVisible()
    expect(sent()).toHaveLength(1)
  } finally {
    vi.useRealTimers()
  }
})

it("says why this table cannot be checked", async () => {
  io.request.mockResolvedValueOnce({ ...stale, reason: "too_many_rows" })
  open()
  expect(await screen.findByText(/too many rows/i)).toBeVisible()
  io.request.mockRejectedValueOnce({ status: 422, details: { detail: "No.", code: "empty_source" } })
  io.request.mockResolvedValue({ ...stale, reason: "empty_source" })
  click("Recheck table")
  click("Start recheck")
  expect(await screen.findByText(/no readable text/i)).toBeVisible()
  expect(screen.queryByText(/too many rows/i)).toBeNull()
  io.request.mockResolvedValue({ ...stale, reason: "source_unavailable" })
  fireEvent.focus(window)
  expect(await screen.findByText(/no longer available/i)).toBeVisible()
})

it("writes dates in the language of the app", async () => {
  language.value = "de-DE"
  open()
  await screen.findByText("Live statement")
  expect(row(1).getByText("Checked " + new Date(time).toLocaleString("de-DE"))).toBeVisible()
})

it("takes the passages away at once when the server says a source is gone", async () => {
  open()
  expect(await screen.findByText("Live statement")).toBeVisible()
  io.request.mockRejectedValueOnce({ status: 422, details: { detail: "No.", code: "source_unavailable" } })
  let answer: (error: unknown) => void = () => undefined
  io.request.mockReturnValueOnce(new Promise((_, reject) => (answer = reject)))
  click("Recheck table")
  click("Start recheck")
  // Not while the next read is on its way, and not when it gets no answer.
  await waitFor(() => expect(screen.queryByText("Live statement")).toBeNull())
  answer({ status: 502 })
  expect(await screen.findByText(/did not answer/)).toBeVisible()
  expect(screen.queryByText("Live statement")).toBeNull()
})

it("keeps the reason for a table that was never checked when the window regains focus", async () => {
  const pending = { ...head, run_id: null, state: "pending", occurrences: [] }
  io.request.mockResolvedValueOnce(pending)
  open()
  await screen.findByRole("button", { name: "Recheck table" })
  io.request.mockRejectedValueOnce({ status: 422, details: { detail: "No.", code: "too_many_sources" } })
  io.request.mockResolvedValue(pending)
  click("Recheck table")
  click("Start recheck")
  expect(await screen.findByText(/more than 120/)).toBeVisible()
  const reads = io.request.mock.calls.length
  fireEvent.focus(window)
  await waitFor(() => expect(io.request.mock.calls.length).toBeGreaterThan(reads))
  await act(async () => undefined)
  expect(screen.getByText(/more than 120/)).toBeVisible()
})
