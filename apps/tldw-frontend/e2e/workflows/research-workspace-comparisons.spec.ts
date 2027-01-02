/**
 * Private evidence comparisons in Studio, on the four-source example from the design.
 * Every API call is answered here. Anything unexpected gets a 404 and fails the final request check.
 */
import { expect, test, type Page, type Request } from "@playwright/test"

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
} from "../../../packages/ui/src/components/Option/ResearchWorkspace/StudioPane/__tests__/comparison-fixture"
import { seedAuth } from "../utils/helpers"
import { ResearchWorkspacePage } from "../utils/page-objects"

const WORKSPACE = "comparison-e2e"
const ROOT = `/api/v1/workspaces/${WORKSPACE}`
const TIME = "2026-12-22T10:00:00Z"
const LAYOUTS = [
  ["desktop", { width: 1440, height: 900 }],
  ["mobile", { width: 360, height: 800 }]
] as const

type Reply = { json?: unknown; status?: number; wait?: Promise<void> }
type Handler = (request: Request) => Reply | undefined
type Change = {
  kind: string
  position_ids: string[]
  parts: string[][]
  group_id: string
  group_ids: string[]
  label: string
  text: string
}
type Api = {
  view: unknown
  capability: Record<string, unknown> | undefined
  handler: Handler
  artifacts: unknown[]
  seen: string[]
  edits: { expected_revision: number; edit: Change }[]
  submissions: { operation_id: string; selection_fingerprint: string }[]
  launches: { source_snapshot: unknown[] }[]
}

const sources = Object.entries(titles).map(([id, title], i) => ({
  id,
  title,
  workspace_id: WORKSPACE,
  source_type: "text",
  media_id: i + 1,
  selected: true,
  position: i,
  added_at: TIME,
  version: i + 1
}))
const DEPENDENCIES = ["source_browse", "llm", "jobs_worker"]
const READY = { status: "ready", mode: "allow", dependencies: DEPENDENCIES, reason_code: null }

async function serve(page: Page, changes: Partial<Api> = {}): Promise<Api> {
  const api: Api = {
    view: current,
    capability: READY,
    handler: () => undefined,
    artifacts: [],
    seen: [],
    edits: [],
    submissions: [],
    launches: [],
    ...changes
  }
  const answer: Handler = (request) => {
    const { pathname, searchParams } = new URL(request.url())
    const method = request.method()
    const body = () => request.postDataJSON()
    const custom = api.handler(request)
    if (custom) return custom
    if (pathname === "/api/v1/users/me/profile") return { json: { user: { id: 1, username: "owner" } } }
    if (pathname.startsWith("/api/v1/notes/search")) return { json: { notes: [] } }
    if (pathname === "/api/v1/research-workspace/capabilities")
      return {
        json: {
          status: "ready",
          ttl_seconds: 30,
          timestamp: TIME,
          capabilities: api.capability ? { evidence_comparison: api.capability } : {}
        }
      }
    if (pathname === ROOT && method === "GET")
      return {
        json: {
          id: WORKSPACE,
          name: "Comparison E2E",
          workspace_profile: "research",
          study_materials_policy: "workspace",
          version: 1,
          created_at: TIME
        }
      }
    if (pathname === ROOT + "/sources" && method === "GET") return { json: sources }
    if (pathname === ROOT + "/sources/status")
      return {
        json: {
          workspace_id: WORKSPACE,
          sources: sources.map((source) => ({
            ...source,
            state: "queryable",
            status_reason: "",
            readiness: {
              metadata_ready: true,
              text_extracted: true,
              fts_ready: true,
              vector_ready: false,
              citation_ready: true,
              summary_ready: false,
              tool_accessible: true
            }
          })),
          summary: {
            total: 4,
            selected: 4,
            queryable: 4,
            partially_queryable: 0,
            processing: 0,
            failed: 0,
            missing: 0
          }
        }
      }
    if (pathname === ROOT + "/notes") return { json: [] }
    if (pathname === ROOT + "/source-views") return { json: { items: [] } }
    if (pathname === ROOT + "/artifacts") return { json: api.artifacts }
    if (pathname === ROOT + "/research-runs" && method === "POST") {
      api.launches.push(body())
      return { json: { id: "rs_1" } }
    }
    if (!pathname.startsWith(ROOT + "/comparisons")) return undefined
    api.seen.push(`${method} ${pathname}`)
    const rest = pathname.slice((ROOT + "/comparisons").length)
    if (!rest && method === "GET") {
      expect(Object.fromEntries(searchParams)).toEqual({ offset: "0" })
      const { revision, state } = api.view as { revision: number; state: string }
      const saved = api.view
        ? [
            {
              comparison_id: comparisonId,
              revision,
              state: ["current", "outdated", "stale"].includes(state) ? "ready" : state,
              question,
              source_count: 4,
              pending_operation_id: null
            }
          ]
        : []
      return { json: { comparisons: saved, has_more: false } }
    }
    if (rest === "/preflight" && method === "POST") return { json: preflight }
    if (!rest && method === "POST") {
      api.submissions.push(body())
      return {
        status: 202,
        json: {
          comparison_id: comparisonId,
          operation_id: body().operation_id,
          job_uuid: uuid(8),
          state: "queued"
        }
      }
    }
    if (rest === `/${comparisonId}` && method === "GET") return { json: api.view }
    if (rest === `/${comparisonId}/edits` && method === "POST") {
      const before = api.view as typeof current
      expect(body().expected_revision).toBe(before.revision)
      api.edits.push(body())
      api.view = { ...before, revision: before.revision + 1, ...applied(body().edit, before) }
      return { json: { event_id: uuid(40), revision: before.revision + 1, run_id: current.run_id } }
    }
    return undefined
  }
  await page.route("**/api/v1/**", async (route) => {
    const reply = answer(route.request())
    if (reply?.wait) await reply.wait
    await route
      .fulfill({ status: reply?.status ?? (reply ? 200 : 404), json: reply?.json ?? { detail: "Not stubbed" } })
      .catch(() => undefined)
  })
  return api
}

/** Just enough of the server's corrections for these workflows. */
function applied(edit: Change, view: typeof current): Partial<typeof current> {
  if (edit.kind === "relabel")
    return {
      undo_event_id: uuid(40),
      relations: view.relations.map((relation) =>
        relation.position_ids.join() === edit.position_ids.join() ? { ...relation, label: edit.label } : relation
      )
    }
  if (edit.kind === "split")
    return {
      undo_event_id: uuid(40),
      groups: edit.parts.map((position_ids, i) => ({
        id: uuid(50 + i),
        position_ids,
        dismissed: false
      }))
    }
  if (edit.kind === "merge")
    return {
      undo_event_id: uuid(40),
      groups: [
        ...view.groups.filter((group) => !edit.group_ids.includes(group.id)),
        {
          id: uuid(60),
          position_ids: view.groups.flatMap((group) => (edit.group_ids.includes(group.id) ? group.position_ids : [])),
          dismissed: false
        }
      ]
    }
  if (edit.kind === "dismiss")
    return {
      undo_event_id: uuid(40),
      groups: view.groups.map((group) => (group.id === edit.group_id ? { ...group, dismissed: true } : group))
    }
  if (edit.kind === "settlement_note")
    return { note: edit.text.trim() ? { text: edit.text, actor: "1" } : null }
  if (edit.kind === "undo") return { groups: current.groups, undo_event_id: null }
  throw new Error("Unexpected edit " + edit.kind)
}

async function openStudio(page: Page) {
  await page.goto(`/research-workspace?workspace=${WORKSPACE}`)
  // On a phone the workspace opens on Chat at first, and on Studio after a reload.
  const studio = page.getByRole("tab", { name: /^Studio(?: \d+)?$/ })
  const create = page.getByRole("button", { name: "Create output", exact: true })
  await expect(studio.or(create).first()).toBeVisible()
  if (await studio.isVisible()) await studio.click()
  await create.press("Enter")
}
const region = (page: Page) => page.getByRole("region", { name: "Compare evidence" })
async function openSaved(page: Page) {
  await openStudio(page)
  await page.getByRole("button", { name: "Compare evidence" }).press("Enter")
  await region(page).getByRole("button", { name: question }).press("Enter")
  await expect(region(page).getByRole("heading", { name: question })).toBeFocused()
  return region(page)
}
async function expectNoOverflow(page: Page) {
  await expect
    .poll(() =>
      region(page).evaluate((element) => {
        const { left, right } = element.getBoundingClientRect()
        const page = document.documentElement
        return {
          inside: left >= -1 && right <= window.innerWidth + 1,
          section: element.scrollWidth - element.clientWidth <= 1,
          page: page.scrollWidth - page.clientWidth <= 1
        }
      })
    )
    .toEqual({ inside: true, section: true, page: true })
}

test.beforeEach(async ({ page }) => {
  test.setTimeout(180_000)
  page.setDefaultTimeout(30_000)
  await seedAuth(page)
})

for (const [layout, viewport] of LAYOUTS) {
  test(`reviews, corrects and reopens the four-source example with the keyboard on ${layout}`, async ({ page }) => {
    await page.setViewportSize(viewport)
    const api = await serve(page)
    let explorer = await openSaved(page)
    const { launches } = api
    await expect(
      explorer.getByText("4 sources chosen: 4 searched, 0 skipped, 0 incomplete, 1 without a position")
    ).toBeVisible()
    await expect(explorer.getByText("Different population", { exact: true }).first()).toBeVisible()
    await expect(explorer.getByText("Direct conflict", { exact: true }).first()).toBeVisible()
    await expect(explorer.getByText(/^Neither source states: definition\./)).toBeVisible()
    await expect(explorer.getByText(/took it to mean the same: setting\./)).toBeVisible()
    await expect(explorer.getByText("No position found", { exact: true })).toBeVisible()
    await expect(explorer.getByText("“Trainees completed 8% fewer tasks per hour remotely.”")).toBeVisible()
    await expectNoOverflow(page)

    await explorer.getByLabel("Filter by result").selectOption("direct_conflict")
    await expect(explorer.getByText("Showing 2 of 3 findings and 1 of 3 pairs")).toBeVisible()
    await expect(explorer.getByText(/^4 sources chosen/)).toBeVisible()
    await explorer.getByLabel("Filter by result").selectOption("")

    const pair = explorer.getByRole("group", { name: "Report A and Report B" })
    await pair.getByRole("button", { name: "Change label" }).press("Enter")
    await expect(pair.getByLabel("Reason")).toBeFocused()
    await expect(pair.getByRole("button", { name: "Save change" })).toBeDisabled()
    await pair.getByLabel("New label").selectOption("unresolved")
    await pair.getByLabel("Reason").fill("The groups overlap.")
    await pair.getByLabel("Reason").press("Enter")
    await expect(pair.getByText("Your label: Not settled. Suggested: Different context.")).toBeVisible()
    await expect(pair.getByRole("button", { name: "Change label" })).toBeFocused()

    await explorer.getByRole("button", { name: "Split group" }).press("Enter")
    await explorer.getByRole("checkbox", { name: /^Move Report B/ }).press("Space")
    await explorer.getByLabel("Reason").fill("Trainees differ.")
    await expectNoOverflow(page)
    await explorer.getByRole("button", { name: "Save change" }).press("Enter")
    await expect(explorer.getByRole("group", { name: "Group 2" })).toBeVisible()
    await explorer.getByLabel("What would settle this?").fill("A study with both groups.")
    await explorer.getByRole("button", { name: "Save note" }).press("Enter")
    await expect(explorer.getByText("Written by you")).toBeVisible()

    await page.reload()
    explorer = await openSaved(page)
    await expect(explorer.getByRole("group", { name: "Group 2" })).toBeVisible()
    await expect(explorer.getByText("Your label: Not settled. Suggested: Different context.")).toBeVisible()
    await expect(explorer.getByLabel("What would settle this?")).toHaveValue("A study with both groups.")
    await explorer.getByRole("button", { name: "Undo last change" }).press("Enter")
    await explorer.getByLabel("Reason").fill("Keep one group.")
    await explorer.getByLabel("Reason").press("Enter")
    await expect(explorer.getByRole("group", { name: "Group 2" })).toHaveCount(0)

    await explorer.getByRole("button", { name: "Preview research" }).press("Enter")
    await expect(page.getByLabel("Research question")).toBeFocused()
    await expectNoOverflow(page)
    await page.getByRole("button", { name: "Cancel" }).press("Enter")
    await expect(explorer.getByRole("button", { name: "Preview research" })).toBeFocused()
    expect(launches).toHaveLength(0)

    expect(api.edits.map(({ expected_revision, edit }) => [expected_revision, edit.kind])).toEqual([
      [3, "relabel"],
      [4, "split"],
      [5, "settlement_note"],
      [6, "undo"]
    ])
    expect(api.edits[1].edit).toMatchObject({
      group_id: groupId,
      parts: [[positionIds.a, positionIds.c], [positionIds.b]]
    })
    expect(api.submissions).toHaveLength(0)
    await page.keyboard.press("Escape")
    await expect(explorer).toHaveCount(0)
    await expect(page.getByRole("button", { name: "Compare evidence" })).toBeFocused()
  })

  test(`shows cost and skipped sources before a run and opens its result on ${layout}`, async ({ page }) => {
    await page.setViewportSize(viewport)
    let polls = 0
    const api = await serve(page, { view: undefined })
    api.handler = (request) => {
      const { pathname } = new URL(request.url())
      if (pathname.endsWith("/comparisons") && request.method() === "GET" && !api.view)
        return { json: { comparisons: [], has_more: false } }
      if (pathname.endsWith("/preflight"))
        return {
          json: {
            ...preflight,
            coverage: preflight.coverage.map((item) =>
              item.source_id === "d"
                ? { ...item, state: "empty" }
                : item.source_id === "c"
                  ? { ...item, truncated: true }
                  : item
            )
          }
        }
      const run = /\/comparisons\/operations\/(.+)$/.exec(pathname)
      if (!run) return undefined
      expect(run[1]).toBe(api.submissions[0].operation_id)
      if (++polls > 1) api.view = current
      return {
        json: {
          comparison_id: comparisonId,
          operation_id: run[1],
          job_uuid: uuid(8),
          state: polls > 1 ? "installed" : "running"
        }
      }
    }
    await openStudio(page)
    await page.getByRole("button", { name: "Compare evidence" }).click()
    const explorer = region(page)
    await explorer.getByRole("button", { name: "New comparison" }).click()
    await expect(explorer.getByLabel("Question")).toBeFocused()
    await explorer.getByLabel("Question").fill(question)
    await explorer.getByRole("button", { name: "Check sources" }).click()
    await expect(
      explorer.getByText("4 sources chosen: 3 can be compared, 1 skipped")
    ).toBeVisible()
    await expect(explorer.getByText("Report D: no readable text")).toBeVisible()
    await expect(explorer.getByText("Report C: only the first part will be read")).toBeVisible()
    await expect(explorer.getByText(/4 model calls to read and at most 1,200 to check/)).toBeVisible()
    await expectNoOverflow(page)
    expect(api.submissions).toHaveLength(0)
    await explorer.getByRole("button", { name: "Start comparison" }).click()
    await expect(explorer.getByRole("button", { name: "Stop comparison" })).toBeVisible()
    await expect(explorer.getByRole("heading", { name: question })).toBeVisible()
    expect(api.submissions).toHaveLength(1)
    expect(api.submissions[0].selection_fingerprint).toBe(preflight.selection_fingerprint)
  })
}

test.describe("on desktop", () => {
  test.beforeEach(({ page }) => page.setViewportSize(LAYOUTS[0][1]))

  test("starts one source-only research run, and none from an older version", async ({ page }) => {
    const api = await serve(page)
    const explorer = await openSaved(page)
    await explorer.getByRole("button", { name: "Preview research" }).click()
    const box = explorer.getByLabel("Research question")
    await expect(box).toHaveValue(/Report A: .*13% more[\s\S]*Report C: .*4% fewer/)
    // A grouping change made elsewhere after this version was opened.
    api.view = { ...current, revision: 4, groups: [{ ...current.groups[0], id: uuid(60) }] }
    await explorer.getByRole("button", { name: "Start research" }).click()
    await expect(explorer.getByText(/Something changed/)).toBeVisible()
    await expect(box).toHaveCount(0)
    expect(api.launches).toHaveLength(0)

    await explorer.getByRole("button", { name: "Preview research" }).click()
    await box.fill("What next?")
    await explorer.getByRole("button", { name: "Start research" }).dblclick()
    const link = explorer.getByRole("link", { name: "Open the research run" })
    await expect(link).toBeVisible()
    expect(await link.getAttribute("href")).not.toMatch(/tasks|Report|query/)
    expect(api.launches).toHaveLength(1)
    expect(Object.keys(api.launches[0]).sort()).toEqual(["created_at", "launch_id", "query", "source_snapshot"])
    expect(api.launches[0].source_snapshot).toHaveLength(4)
    await expect(explorer.getByRole("article", { name: "Report A" })).toBeVisible()
  })

  test("keeps a merge and a dismissal after a reload, and goes back to the list", async ({ page }) => {
    const api = await serve(page)
    let explorer = await openSaved(page)
    const save = async (reason: string) => {
      await explorer.getByLabel("Reason").fill(reason)
      await explorer.getByLabel("Reason").press("Enter")
    }
    await explorer.getByRole("button", { name: "Split group" }).press("Enter")
    await explorer.getByRole("checkbox", { name: /^Move Report B/ }).press("Space")
    await save("Trainees differ.")
    await expect(explorer.getByRole("group", { name: "Group 2" })).toBeVisible()
    await explorer.getByRole("button", { name: "Merge groups" }).press("Enter")
    for (const name of [/^Merge Group 1/, /^Merge Group 2/]) await explorer.getByRole("checkbox", { name }).press("Space")
    await save("Same question.")
    await expect(explorer.getByRole("group", { name: "Group 2" })).toHaveCount(0)
    await page.reload()
    explorer = await openSaved(page)
    await expect(explorer.getByRole("group", { name: "Group 1" })).toBeVisible()
    await expect(explorer.getByRole("group", { name: "Group 2" })).toHaveCount(0)

    await explorer.getByRole("button", { name: "Dismiss group" }).press("Enter")
    await save("Off topic.")
    await expect(explorer.getByText("1 dismissed group")).toBeVisible()
    await page.reload()
    explorer = await openSaved(page)
    await expect(explorer.getByText("1 dismissed group")).toBeVisible()
    await expect(explorer.getByRole("article")).toHaveCount(0)
    expect(api.edits.map(({ edit }) => edit.kind)).toEqual(["split", "merge", "dismiss"])
    await explorer.getByRole("button", { name: "All comparisons" }).press("Enter")
    await expect(explorer.getByRole("heading", { name: "Saved comparisons" })).toBeFocused()
  })

  test("refuses to start with one usable source or without a model", async ({ page }) => {
    const api = await serve(page, {
      capability: { ...READY, status: "unavailable", mode: "block", reason_code: "provider_unavailable" }
    })
    api.handler = (request) =>
      request.url().endsWith("/preflight")
        ? {
            json: {
              ...preflight,
              can_run: false,
              coverage: preflight.coverage.map((item, i) => (i ? { ...item, state: "unavailable" } : item))
            }
          }
        : undefined
    await openStudio(page)
    await page.getByRole("button", { name: "Compare evidence" }).click()
    const explorer = region(page)
    await explorer.getByRole("button", { name: "New comparison" }).click()
    await explorer.getByLabel("Question").fill(question)
    await explorer.getByRole("button", { name: "Check sources" }).click()
    await expect(explorer.getByText("Choose at least two different readable sources.")).toBeVisible()
    await expect(explorer.getByText(/No model is available/)).toBeVisible()
    await expect(explorer.getByText(/compare by hand/)).toBeVisible()
    await expect(explorer.getByRole("button", { name: "Start comparison" })).toBeDisabled()
    expect(api.submissions).toHaveLength(0)
  })

  test("hides the entry while the server has comparisons switched off", async ({ page }) => {
    const api = await serve(page, {
      capability: { ...READY, status: "unavailable", mode: "block", reason_code: "comparisons_disabled" }
    })
    await openStudio(page)
    await expect(page.getByRole("region", { name: "Work product templates" })).toBeVisible()
    await expect(page.getByRole("button", { name: "Compare evidence" })).toHaveCount(0)
    expect(api.seen).toEqual([])
  })

  test("shows a silent selection and hides findings when a read is refused", async ({ page }) => {
    const api = await serve(page, {
      view: {
        ...current,
        positions: [],
        relations: [],
        groups: [],
        searches: current.searches.map((search) => ({ ...search, state: "no_position" }))
      }
    })
    const explorer = await openSaved(page)
    await expect(explorer.getByText("No comparable positions in this selection.")).toBeVisible()
    await expect(explorer.getByText("No position found", { exact: true })).toHaveCount(4)
    api.view = current
    await page.evaluate(() => window.dispatchEvent(new Event("focus")))
    await expect(explorer.getByRole("article", { name: "Report A" })).toBeVisible()
    api.handler = (request) =>
      request.url().includes("/comparisons") ? { status: 403, json: { detail: "Forbidden" } } : undefined
    await page.evaluate(() => window.dispatchEvent(new Event("focus")))
    await expect(explorer.getByText("Comparisons are unavailable here right now.")).toBeVisible()
    await expect(explorer.getByRole("article")).toHaveCount(0)
    await expect(explorer.getByText(question)).toHaveCount(0)
  })

  test("drops a late reply that belongs to the previous account", async ({ page }) => {
    const api = await serve(page)
    const explorer = await openSaved(page)
    let release!: () => void
    const wait = new Promise<void>((resolve) => (release = resolve))
    api.handler = (request) =>
      request.url().endsWith("/" + comparisonId) ? { json: current, wait } : undefined
    const late = page.waitForRequest((request) => request.url().endsWith("/" + comparisonId))
    await page.evaluate(() => window.dispatchEvent(new Event("focus")))
    await late
    await page.evaluate(() => window.dispatchEvent(new Event("tldw:auth-principal-changed")))
    await expect(page.getByRole("article")).toHaveCount(0)
    release()
    await page.waitForTimeout(500)
    await expect(page.getByRole("article")).toHaveCount(0)
    await expect(explorer.getByText(question)).toHaveCount(0)
  })

  test("keeps a stale comparison's question but none of its findings", async ({ page }) => {
    await serve(page, { view: outline("stale") })
    const explorer = await openSaved(page)
    await expect(explorer.getByText(/its findings are hidden/)).toBeVisible()
    await expect(explorer.getByRole("article")).toHaveCount(0)
    await explorer.getByRole("button", { name: "Compare again" }).click()
    await expect(explorer.getByLabel("Question")).toHaveValue(question)
  })

  test("opens from a contested ledger row with an editable question and starts nothing", async ({ page }) => {
    const version = "native-table:v1"
    const api = await serve(page, {
      artifacts: [
        {
          workspace_id: WORKSPACE,
          id: "native-table",
          artifact_version_id: version,
          artifact_type: "data_table",
          version: 1,
          status: "completed",
          owner_scope: "user",
          review_state: "draft",
          title: "Measured outputs",
          content_type: "text/markdown",
          content: "| Output |\n| --- |\n| 13% |",
          created_at: TIME
        }
      ]
    })
    api.handler = (request) =>
      new URL(request.url()).pathname === ROOT + "/artifacts/native-table/ledger" && request.method() === "GET"
        ? {
            json: {
              artifact_version_id: version,
              ledger_id: uuid(70),
              run_id: uuid(71),
              revision: 1,
              state: "current",
              expected_units: 1,
              checked_units: 1,
              occurrences: [
                {
                  occurrence_id: uuid(72),
                  unit_key: "data_table:row:1",
                  unit_ordinal: 1,
                  machine_status: "contested",
                  checked_at: TIME,
                  review_version: 0,
                  action: "pending",
                  issues: [],
                  evidence: ["a", "c"].map((source_id) => ({ source_id, snippet: "Output", start: 0, end: 6 }))
                }
              ]
            }
          }
        : undefined
    await openStudio(page)
    const card = new ResearchWorkspacePage(page)
      .getStudioArtifactCards()
      .filter({ hasText: "Measured outputs" })
    await card.getByRole("button", { name: "View", exact: true }).click()
    await page.locator("summary").filter({ hasText: /claims verification/i }).click()
    const ledger = page.getByRole("region", { name: "Claim Ledger" })
    await ledger.getByRole("button", { name: "Compare evidence" }).click()
    const explorer = region(page)
    await expect(explorer.getByLabel("Question")).toHaveValue("Do the sources agree on this? Output: 13%")
    await expect(explorer.getByRole("checkbox", { name: "Report A" })).toBeChecked()
    await expect(explorer.getByRole("checkbox", { name: "Report B" })).not.toBeChecked()
    await explorer.getByLabel("Question").fill("Did output rise?")
    expect(api.submissions).toHaveLength(0)
    expect(api.seen.filter((entry) => !entry.startsWith("GET"))).toEqual([])
    await page.keyboard.press("Escape")
    await expect(explorer).toHaveCount(0)
    await expect(ledger.getByRole("button", { name: "Compare evidence" })).toBeFocused()
  })
})
