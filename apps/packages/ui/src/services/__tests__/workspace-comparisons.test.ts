import { beforeEach, expect, it, vi } from "vitest"
import {
  comparisonId,
  current,
  outline,
  positionIds,
  preflight,
  uuid
} from "@/components/Option/ResearchWorkspace/StudioPane/__tests__/comparison-fixture"
import { useWorkspaceStore } from "@/store/workspace"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { rememberCanonicalArtifactWorkspace } from "@/services/workspace-artifact-persistence"
import { comparisonClient } from "@/services/workspace-comparisons"

const io = vi.hoisted(() => ({ request: vi.fn(), scope: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({
  bgRequest: io.request,
  sanitizeResponseData: (data: unknown) => data
}))
vi.mock("@/services/service-prompts", () => ({ loadServicePromptSnapshot: io.scope }))

const root = "/api/v1/workspaces/w/comparisons"
const signal = new AbortController().signal
const client = comparisonClient("w", "scope")

beforeEach(() => {
  io.scope.mockReset().mockResolvedValue({
    scopeKey: "scope",
    requestScope: { config: { serverUrl: "https://owner.test" }, userId: "101" },
    scopeSignal: signal,
    scopeInvalidatedSignal: signal,
    release: vi.fn()
  })
  io.request.mockReset().mockResolvedValue(current)
  rememberCanonicalArtifactWorkspace("w", "scope")
  useWorkspaceStore.setState({
    workspaceId: "w",
    serverWorkspace: { scopeKey: "scope", id: "w" } as never
  })
})

it("admits only the comparison routes with their own methods and parameters", () => {
  const [one, run] = [`${root}/${comparisonId}`, `${root}/operations/${uuid(5)}`]
  const erase = `${one}?expected_revision=3&operation_id=${uuid(6)}`
  const allowed: [string, string][] = [
    ["GET", root],
    ["GET", `${root}?offset=50&limit=50`],
    ["POST", root],
    ["POST", `${root}/preflight`],
    ["GET", run],
    ["DELETE", run],
    ["GET", one],
    ["DELETE", erase],
    ["POST", `${one}/edits`],
    ["GET", `${one}/history`],
    ["GET", `${one}/history?after=2`],
    ["POST", "/api/v1/workspaces/w/research-runs"]
  ]
  for (const [method, path] of allowed) {
    expect(isServicePromptRequestPath(path, method), method + path).toBe(true)
    expect(isServicePromptRequestPath(path, "PUT"), "PUT" + path).toBe(false)
    expect(isServicePromptRequestPath(path + (path.includes("?") ? "&" : "?") + "owner=2", method)).toBe(false)
    expect(isServicePromptRequestPath(path.split("?")[0] + "/more", method)).toBe(false)
    expect(isServicePromptRequestPath(path + "#x", method)).toBe(false)
  }
  for (const [method, path] of [
    ["POST", one],
    ["DELETE", one],
    ["DELETE", erase + "&operation_id=" + uuid(7)],
    ["DELETE", erase.replace("=3", "=-3")],
    ["GET", `${root}/preflight`],
    ["GET", `${root}/not-an-id`],
    ["GET", `${one}/edits`],
    ["GET", `${one}/history?after=-1`],
    ["POST", `${root}/operations/${uuid(5)}`],
    ["GET", "/api/v1/workspaces/w/research-runs"],
    ["GET", "/api/v1/workspaces/w/sources/status"]
  ])
    expect(isServicePromptRequestPath(path, method), method + path).toBe(false)
})

it("reads one comparison for the pinned account only", async () => {
  const shown = await client.open(comparisonId, signal)
  expect(shown.state).toBe("current")
  expect(io.request.mock.calls[0][0]).toMatchObject({
    path: `${root}/${comparisonId}`,
    method: "GET",
    headers: { "X-TLDW-Expected-User-ID": "101" }
  })
  io.scope.mockResolvedValue({ ...(await io.scope()), scopeKey: "other" })
  await expect(client.open(comparisonId, signal)).rejects.toThrow()
  expect(io.request).toHaveBeenCalledTimes(1)
})

it("shows nothing when a finding, pair, group or quote does not add up", async () => {
  const [first, ...rest] = current.positions
  const quote = first.passages[0]
  for (const bad of [
    { ...current, comparison_id: uuid(9) },
    { ...current, positions: rest },
    { ...current, positions: [{ ...first, source_id: "z" }, ...rest] },
    { ...current, positions: [{ ...first, passages: [{ ...quote, source_id: "b" }] }, ...rest] },
    { ...current, positions: [{ ...first, passages: [{ ...quote, end: quote.end + 1 }] }, ...rest] },
    { ...current, coverage: current.coverage.slice(1) },
    { ...current, searches: current.searches.slice(1) },
    { ...current, groups: [{ ...current.groups[0], position_ids: [positionIds.a] }] },
    { ...current, relations: [{ ...current.relations[0], label: "certain" }] },
    { ...outline("stale"), state: "current" }
  ]) {
    io.request.mockResolvedValueOnce(bad)
    await expect(client.open(comparisonId, signal)).rejects.toThrow()
  }
  io.request.mockResolvedValueOnce({ ...outline("stale"), positions: current.positions })
  expect(await client.open(comparisonId, signal)).not.toHaveProperty("positions")
})

it("sends the previewed selection, question and only the scope the owner filled in", async () => {
  io.request.mockResolvedValueOnce(preflight)
  const checked = await client.preflight(["a", "b", "c", "d"], signal)
  io.request.mockResolvedValueOnce({ comparison_id: comparisonId, operation_id: uuid(5), job_uuid: null, state: "queued" })
  await client.submit(
    { question: " Why? ", scope: { period: " 2025 ", method: "  " }, sourceIds: ["a", "b", "c", "d"], target: null },
    checked.selection_fingerprint,
    uuid(5),
    signal
  )
  expect(io.request.mock.calls[1][0]).toMatchObject({
    path: root,
    method: "POST",
    body: {
      question: "Why?",
      scope: { period: "2025" },
      source_ids: ["a", "b", "c", "d"],
      selection_fingerprint: preflight.selection_fingerprint,
      operation_id: uuid(5)
    }
  })
  expect(io.request.mock.calls[1][0].body).not.toHaveProperty("target")
})

it("starts research from the sources as they are now, or not at all", async () => {
  const rows = ["a", "b"].map((id, i) => ({
    id,
    workspace_id: "w",
    media_id: i + 1,
    source_type: "pdf",
    version: i + 4,
    selected: true
  }))
  const ready = { sources: rows.map((row) => ({ id: row.id, readiness: { fts_ready: true, vector_ready: row.id === "a" } })) }
  const launch = { id: "l", query: "What next?", createdAt: "2026-12-22T10:00:00.000Z" }
  let links: object[] = rows
  io.request.mockImplementation(async ({ path }: { path: string }) =>
    path.endsWith("/status") ? ready : path.endsWith("/sources") ? links : { id: "rs_1" }
  )
  expect(await client.research(["a", "b"], launch, signal)).toBe("rs_1")
  expect(io.request.mock.calls[2][0]).toMatchObject({
    path: "/api/v1/workspaces/w/research-runs",
    method: "POST",
    body: {
      launch_id: "l",
      query: "What next?",
      created_at: launch.createdAt,
      source_snapshot: [
        { source_id: "a", catalog_item_id: "1", source_type: "pdf", association_version: 4, ready_modes: ["fts", "semantic", "hybrid"] },
        { source_id: "b", catalog_item_id: "2", source_type: "pdf", association_version: 5, ready_modes: ["fts"] }
      ]
    }
  })
  expect(io.request.mock.calls[2][0].body).not.toHaveProperty("initiating_output")
  links = [rows[0], { ...rows[1], selected: false }]
  await expect(client.research(["a", "b"], launch, signal)).rejects.toMatchObject({ status: 409 })
  expect(io.request).toHaveBeenCalledTimes(5)
})
