import { test, expect, type Locator, type Page } from "@playwright/test"
import { seedAuth, stubNotificationsApi } from "../utils/helpers"
import { isLocalE2eServerUrl } from "../utils/e2e-auth"
import { stubWatchlistsShell } from "./watchlists-shell"

// Set RADAR_E2E_URL to the local tests.Watchlists.radar_rehearsal server.
// Only unrelated shell calls and a pre-existing feed use browser fixtures.
const api = process.env.RADAR_E2E_URL || ""
const academic = "/api/v1/watchlists/academic"
const paper = "Radar rehearsal paper"
test.setTimeout(180_000)

async function tabTo(page: Page, control: Locator, dialog?: Locator, key = "Tab") {
  // Locator.press() focuses its target implicitly, hiding skipped controls.
  await expect(control).toBeVisible()
  for (let step = 0; step < 24; step++) {
    if (await control.evaluate(element => element === document.activeElement)) return
    await page.keyboard.press(key)
    if (dialog) await expect(dialog.locator(":focus")).toHaveCount(1)
  }
  await expect(control).toBeFocused()
}

async function shell(page: Page) {
  await seedAuth(page, { serverUrl: api || "http://127.0.0.1:18085", apiKey: "radar-user-1" })
  await stubNotificationsApi(page)
  await stubWatchlistsShell(page)
  const watchlist = { id: 1, name: "Morning papers", status: "active", domain: "news", tags: [] }
  const published = "2026-12-18T07:00:00Z"
  const feed = {
    id: 909, source_id: 100, run_id: 10, job_id: 11, url: "https://example.org/story", tags: ["news"],
    title: "Existing feed item", summary: "Field notes", content: "Archived article", reviewed: false,
    status: "ingested", queued_for_briefing: false, published_at: published, created_at: published
  }
  await page.route(/\/api\/v1\/watchlists(?:\/.*)?(?:\?.*)?$/, async route => {
    const path = new URL(route.request().url()).pathname.slice("/api/v1/watchlists".length)
    if (path.startsWith("/academic/")) return route.fallback()
    if (path === "/items/smart-counts") return route.fulfill({ json: { all: 1, today: 0, unread: 1, reviewed: 0, queued: 0 } })
    if (path === "/items/stories") return route.fulfill({ json: { stories: [] } })
    if (path === "/items/909") return route.fulfill({ json: feed })
    if (path === "/settings") return route.fulfill({ json: {} })
    if (path === "/briefings/latest") return route.fulfill({ contentType: "application/json", body: "null" })
    const items = path === "" ? [watchlist] : path === "/items" ? [feed] : []
    await route.fulfill({ json: { items, total: items.length, page: 1, size: 100 } })
  })
}

test("disabling Radar leaves pre-existing feeds readable", async ({ page }) => {
  await shell(page)
  const disabled = page.waitForResponse(response => response.url().includes(academic + "/monitors?"))
  await page.goto("/watchlists?tab=items", { waitUntil: "domcontentloaded" })
  expect((await disabled).status()).toBe(404)
  await expect(page.getByTestId("watchlists-item-reader")).toContainText("Archived article", { timeout: 45_000 })
  await expect(page.getByRole("heading", { name: "Academic updates" })).toHaveCount(0)
})

test("keyboard handoff preserves evidence and recovers a lost response once", async ({ page, request }) => {
  test.skip(!api, "Requires the local Research Radar rehearsal API")
  expect(isLocalE2eServerUrl(api)).toBe(true)
  await shell(page)
  const receipts: Array<{ status: string; source_id: string; match_id: string; observation_id: string }> = []
  await page.route(/\/api\/v1\/(?:watchlists\/academic\/.*|workspaces\/$)/, async route => {
    const url = new URL(route.request().url())
    const response = await route.fetch({ url: new URL(url.pathname + url.search, api).href })
    if (url.pathname === academic + "/handoff" && response.ok()) {
      const { outcomes } = await response.json()
      receipts.push(outcomes[0])
      if (receipts.length === 1) return route.abort("internetdisconnected")
    }
    await route.fulfill({ response })
  })

  await page.goto("/watchlists?tab=items", { waitUntil: "domcontentloaded" })
  const card = page.getByRole("button", { name: paper, exact: true })
  await expect(card).toBeVisible({ timeout: 90_000 })
  await card.press("Enter")
  await tabTo(page, page.getByText("Source abstract", { exact: true }))
  await page.keyboard.press("Enter")
  await expect(page.locator("details mark").first()).toBeVisible()
  await expect(page.locator("details[open]")).toContainText("Measured maize growth in 20 plots.")
  const select = page.getByRole("checkbox", { name: "Select " + paper })
  await tabTo(page, select, undefined, "Shift+Tab")
  await page.keyboard.press("Space")
  await expect(select).toBeChecked()
  const trigger = page.getByRole("button", { name: "Add to Research Workspace" })
  await tabTo(page, trigger)
  await page.keyboard.press("Enter")
  const dialog = page.getByRole("dialog", { name: "Add to Research Workspace" })
  await expect(dialog).toBeVisible()
  const workspace = dialog.getByRole("combobox", { name: "Destination workspace" })
  await expect(workspace.getByRole("option", { name: "Rehearsal" })).toBeAttached()
  await tabTo(page, workspace, dialog)
  await page.keyboard.press("Shift+Tab")
  await expect(dialog.locator(":focus")).toHaveCount(1)
  await page.keyboard.press("Escape")
  await expect(dialog).toBeHidden()
  await expect(trigger).toBeFocused()
  await expect(select).toBeChecked()
  expect(receipts).toHaveLength(0)
  await page.keyboard.press("Enter")
  await expect(workspace.getByRole("option", { name: "Rehearsal" })).toBeAttached()
  await tabTo(page, workspace, dialog)
  await page.keyboard.press("r")
  await expect(workspace).toHaveValue("ws-1")
  await page.keyboard.press("Tab")
  const permission = dialog.getByRole("checkbox", { name: "Download eligible full text" })
  await expect(permission).toBeFocused()
  await expect(permission).not.toBeChecked()
  const confirm = dialog.getByRole("button", { name: "Confirm import" })
  await tabTo(page, confirm, dialog)
  await page.keyboard.press("Enter")
  await expect(dialog.getByRole("alert", { name: /Could not reach the server/ })).toBeFocused()
  expect(receipts).toHaveLength(1)
  await expect(workspace).toHaveValue("ws-1")
  await expect(permission).not.toBeChecked()
  await tabTo(page, confirm, dialog)
  await page.keyboard.press("Enter")
  await expect(dialog.locator('[aria-live="polite"]')).toContainText("Existing · Ready")
  await expect(dialog.getByRole("list")).toBeFocused()
  const evidence = dialog.getByRole("button", { name: "View evidence for " + paper })
  await tabTo(page, evidence, dialog)
  await page.keyboard.press("Enter")
  await expect(evidence).toHaveAttribute("aria-expanded", "true")
  await expect(dialog.getByText("Measured maize growth in 20 plots.")).toBeVisible()
  const openWorkspace = dialog.getByRole("link", { name: "Open Research Workspace" })
  await expect(evidence).toBeFocused()
  await page.keyboard.press("Tab")
  await expect(openWorkspace).toBeFocused()
  await page.keyboard.press("Shift+Tab")
  await expect(evidence).toBeFocused()
  await page.keyboard.press("Enter")
  await expect(evidence).toHaveAttribute("aria-expanded", "false")
  await page.route("**/matches/*/observations/*", route => route.fulfill({ status: 403, json: {} }), { times: 1 })
  await page.keyboard.press("Enter")
  await expect(dialog.getByRole("alert")).toHaveText("Evidence unavailable")
  await expect(dialog).not.toContainText("Measured maize growth in 20 plots.")
  await expect(evidence).toBeFocused()
  await expect(openWorkspace).toHaveAttribute("href", "/research-workspace?workspace=ws-1")
  expect(receipts).toHaveLength(2)
  expect(receipts[0].source_id).toBeTruthy()
  expect(receipts[1]).toEqual(receipts[0])
  const done = dialog.getByRole("button", { name: "Done" })
  await tabTo(page, openWorkspace, dialog)
  await tabTo(page, done, dialog)
  await page.keyboard.press("Shift+Tab")
  await expect(openWorkspace).toBeFocused()
  await page.keyboard.press("Tab")
  await expect(done).toBeFocused()
  await page.keyboard.press("Enter")
  await expect(select).toBeFocused()
  await expect(select).not.toBeChecked()
  if (process.env.RADAR_E2E_SINGLE !== "1") {
    const response = await request.get(api + academic + "/matches/" + receipts[0].match_id, {
      headers: { "X-API-KEY": "radar-user-2" }
    })
    expect(response.status()).toBe(404)
    expect(await response.text()).not.toContain(paper)
    const denied = await request.post(api + academic + "/handoff", {
      headers: { "X-API-KEY": "radar-user-2" },
      data: {
        workspace_id: "ws-1", confirm_full_text: false,
        selections: [{ match_id: receipts[0].match_id, observation_id: receipts[0].observation_id }]
      }
    })
    expect(denied.status()).toBe(404)
    expect(await denied.text()).not.toContain(receipts[0].source_id)
  }
})

test("exploration sends one scoped question per direction and leaves the original card intact", async ({ page }) => {
  test.skip(!api, "Requires the local Research Radar rehearsal API")
  expect(isLocalE2eServerUrl(api)).toBe(true)
  await shell(page)
  const searches: unknown[] = []
  const reviewed: string[] = []
  const requested: string[] = []
  await page.route(/\/api\/v1\/watchlists\/academic\//, async route => {
    const url = new URL(route.request().url())
    if (url.pathname.endsWith("/explore")) {
      searches.push(route.request().postDataJSON())
      requested.push(url.pathname.slice(0, -"/explore".length))
    } else if (url.pathname.includes("/observations/") && route.request().method() === "GET") {
      reviewed.push(url.pathname)
    }
    const response = await route.fetch({ url: new URL(url.pathname + url.search, api).href })
    await route.fulfill({ response })
  })
  await page.goto("/watchlists?tab=items", { waitUntil: "domcontentloaded" })
  const card = page.getByRole("button", { name: paper, exact: true })
  await expect(card).toBeVisible({ timeout: 90_000 })
  await card.press("Enter")
  const trigger = page.getByRole("button", { name: "Explore papers" })
  await trigger.press("Enter")
  const dialog = page.getByRole("dialog", { name: "Explore papers" })
  const question = dialog.getByRole("textbox", { name: "Research question" })
  await expect(question).toBeFocused()
  await expect(dialog.getByText(/Firecrawl Research Index.*paper identifier.*question/)).toBeVisible()
  await expect(question).toHaveValue("")
  await question.press("Escape")
  await expect(trigger).toBeFocused()
  expect(searches).toHaveLength(0)
  await trigger.press("Enter")
  await expect(question).toBeFocused()
  const intent = "yield under drought"
  await question.fill(intent)
  const direction = dialog.getByRole("combobox", { name: "Direction" })
  const modes = ["similar", "citers", "references"]
  for (const [index, label] of ["Similar papers", "Citing papers", "References"].entries()) {
    if (index) await direction.press(label[0].toLowerCase())
    await expect(direction).toHaveValue(modes[index])
    const link = dialog.getByRole("link", { name: "Companion study" })
    await expect(link).toHaveCount(0)
    expect(searches).toHaveLength(index)
    await dialog.getByRole("button", { name: "Find papers" }).press("Enter")
    await expect(dialog.getByRole("heading", { name: label + " · doi:10.1234/rehearsal" })).toBeVisible()
    await expect(link).toHaveAttribute("href", "https://doi.org/10.1234/neighbor")
    await expect(link).toHaveAttribute("rel", "noopener noreferrer")
    expect(searches).toHaveLength(index + 1)
    expect(searches[index]).toEqual({ mode: modes[index], intent })
    expect(reviewed).toEqual(requested)
  }
  await dialog.getByRole("button", { name: "Done" }).press("Enter")
  await expect(trigger).toBeFocused()
  await expect(page.getByRole("checkbox", { name: "Select " + paper })).not.toBeChecked()
  await expect(page.getByText("Measured maize growth in 20 plots.", { exact: true })).toBeVisible()
})

test("inspection checks a local quote before a separate Firecrawl request", async ({ page }) => {
  test.skip(!api, "Requires the local Research Radar rehearsal API")
  expect(isLocalE2eServerUrl(api)).toBe(true)
  await shell(page)
  const operations: string[] = []
  const question = "plots"
  let locator: unknown
  await page.route(/\/api\/v1\/watchlists\/academic\//, async route => {
    const url = new URL(route.request().url())
    const response = await route.fetch({ url: new URL(url.pathname + url.search, api).href })
    if (url.pathname.endsWith("/inspect")) {
      const data = route.request().postDataJSON()
      operations.push(data.source)
      expect(data).toEqual({ source: data.source, question })
      if (data.source === "local") locator = (await response.json()).items[0].locator
    } else if (url.pathname.endsWith("/inspect/resolve")) {
      operations.push("resolve")
      expect(route.request().postDataJSON()).toEqual(locator)
    } else if (url.pathname.includes("/observations/")) operations.push("review")
    await route.fulfill({ response })
  })
  await page.goto("/watchlists?tab=items", { waitUntil: "domcontentloaded" })
  const card = page.getByRole("button", { name: paper, exact: true })
  await expect(card).toBeVisible({ timeout: 90_000 })
  await card.press("Enter")
  const trigger = page.getByRole("button", { name: "Inspect a passage" })
  await trigger.press("Enter")
  const dialog = page.getByRole("dialog", { name: "Inspect a passage" })
  const field = dialog.getByRole("textbox", { name: "Research question" })
  await expect(field).toBeFocused()
  await field.press("Escape")
  await expect(trigger).toBeFocused()
  await trigger.press("Enter")
  await expect(field).toBeFocused()
  await field.fill(question)
  const firecrawl = dialog.getByRole("button", { name: "Search Firecrawl" })
  await expect(firecrawl).toHaveCount(0)
  expect(operations).toEqual([])
  await field.press("Enter")
  await expect(dialog.locator("blockquote").first()).toContainText("Measured maize growth in 20 plots.")
  await expect(dialog).toContainText(/Media \d+ · Version \d+ · Offsets/)
  await expect(dialog).toContainText(/Verified passages.*1/)
  expect(operations).toEqual(["local", "review"])
  await dialog.getByRole("button", { name: "Recheck passage 1" }).press("Enter")
  await expect(dialog).toContainText("Passage rechecked")
  expect(operations).toEqual(["local", "review", "resolve", "review"])
  await expect(firecrawl).toHaveAccessibleDescription(/Firecrawl.*paper identifier.*question/)
  await firecrawl.press("Enter")
  await expect(dialog).toContainText("Firecrawl · Paper 314")
  await expect(dialog).toContainText("The trial included 20 plots.")
  await expect(dialog).toContainText("Unverified lead")
  await expect(dialog).toContainText(/Verified passages.*0/)
  await expect(dialog.getByRole("button", { name: /Recheck passage/ })).toHaveCount(0)
  expect(operations).toEqual(["local", "review", "resolve", "review", "firecrawl", "review"])
  await dialog.getByRole("button", { name: "Done" }).press("Enter")
  await expect(trigger).toBeFocused()
  await expect(page.getByText("Measured maize growth in 20 plots.", { exact: true })).toBeVisible()
})

test("a keyboard preview authorizes one separate citation watch for the reviewed paper", async ({ page }) => {
  test.skip(!api, "Requires the local Research Radar rehearsal API")
  expect(isLocalE2eServerUrl(api)).toBe(true)
  await shell(page)
  const posts: Array<{ path: string; data: unknown }> = []
  let proof: string | undefined
  await page.route(/\/api\/v1\/watchlists\/academic\//, async route => {
    const url = new URL(route.request().url())
    if (url.pathname.includes("/citation-watch")) {
      posts.push({ path: url.pathname, data: route.request().postDataJSON() })
    }
    const response = await route.fetch({ url: new URL(url.pathname + url.search, api).href })
    if (url.pathname.endsWith("/citation-watch/preview")) proof = (await response.json()).preview_token
    await route.fulfill({ response })
  })
  await page.goto("/watchlists?tab=items", { waitUntil: "domcontentloaded" })
  const card = page.getByRole("button", { name: paper, exact: true })
  await expect(card).toBeVisible({ timeout: 90_000 })
  await card.press("Enter")
  const trigger = page.getByRole("button", { name: "Watch citations" })
  await trigger.press("Enter")
  const dialog = page.getByRole("dialog", { name: "Watch citations" })
  const time = dialog.getByLabel("Daily check")
  await expect(time).toBeFocused()
  await time.press("Escape")
  await expect(trigger).toBeFocused()
  expect(posts).toHaveLength(0)
  await trigger.press("Enter")
  await expect(time).toBeFocused()
  await expect(dialog).toContainText(/OpenAlex.*W123/)
  const confirm = dialog.getByRole("button", { name: "Confirm citation watch" })
  await expect(confirm).toHaveCount(0)
  await dialog.getByRole("button", { name: "Preview citations" }).press("Enter")
  await expect(dialog.getByText("Citing trial")).toBeVisible()
  await expect(dialog).toContainText(/Next check.*UTC/)
  const options = { schedule: { local_time: "08:00", timezone: "UTC" }, initial_days: 7, works_per_run: 20 }
  expect(posts).toHaveLength(1)
  expect(posts[0].path).toMatch(/\/matches\/[a-f0-9]{64}\/observations\/[a-f0-9]{64}\/citation-watch\/preview$/)
  expect(posts[0].data).toEqual(options)
  expect(proof).toBeTruthy()
  await confirm.press("Enter")
  await expect(page.getByText(/Citation watch saved/)).toBeVisible()
  await expect(trigger).toBeFocused()
  expect(posts).toHaveLength(2)
  expect(posts[1]).toEqual({
    path: posts[0].path.slice(0, -"/preview".length),
    data: { ...options, preview_token: proof, confirm: true }
  })
  await page.goto("/watchlists?tab=jobs", { waitUntil: "domcontentloaded" })
  const row = page.getByRole("article").filter({ has: page.getByRole("heading", { name: "Papers citing W123" }) })
  await expect(row.getByRole("button", { name: "Pause" })).toBeVisible()
  await expect(row.getByRole("button", { name: "Edit" })).toHaveCount(0)
})

test("explicit ratings enable a local ranking check and reset only after confirmation", async ({ page }) => {
  test.skip(!api, "Requires the local Research Radar rehearsal API")
  expect(isLocalE2eServerUrl(api)).toBe(true)
  await shell(page)
  const posts: Array<{ path: string; body: unknown }> = []
  await page.route(/\/api\/v1\/(?:watchlists\/academic\/.*|workspaces\/$)/, async route => {
    const url = new URL(route.request().url())
    if (route.request().method() === "POST") posts.push({ path: url.pathname, body: route.request().postDataJSON() })
    const response = await route.fetch({ url: new URL(url.pathname + url.search, api).href })
    await route.fulfill({ response })
  })
  await page.goto("/watchlists?tab=items", { waitUntil: "domcontentloaded" })
  const card = page.getByRole("button", { name: paper, exact: true })
  await expect(card).toBeVisible({ timeout: 90_000 })
  const feedback = page.getByRole("group", { name: "Feedback for " + paper })
  const relevant = feedback.getByRole("button", { name: "Relevant", exact: true })
  await expect(relevant).toHaveAttribute("aria-pressed", "false")
  await relevant.press("Enter")
  await expect(relevant).toHaveAttribute("aria-pressed", "true")
  expect(posts).toEqual([{
    path: academic + "/feedback",
    body: { watchlist_id: 1, match_id: expect.stringMatching(/^[a-f0-9]{64}$/), rating: "relevant" }
  }])
  await page.getByRole("button", { name: "Choose a private Research Workspace" }).press("Enter")
  const picker = page.getByRole("combobox", { name: "Private Research Workspace" })
  await expect(picker.getByRole("option", { name: "Rehearsal" })).toBeAttached()
  await picker.press("r")
  await expect(picker).toHaveValue("ws-1")
  expect(posts).toHaveLength(1)
  await page.getByRole("button", { name: "Rank by relevance" }).press("Enter")
  await expect(page.getByText("More ratings needed. Showing papers by date.")).toBeVisible()
  await expect(page.getByText(/Training ratings 0 · Held out 1/)).toBeVisible()
  await expect(card).toBeVisible()
  expect(posts[1]).toEqual({ path: academic + "/ranking", body: { watchlist_id: 1, workspace_id: "ws-1", confirm: true } })
  const reset = page.getByRole("button", { name: "Reset all feedback" })
  page.once("dialog", dialog => dialog.dismiss())
  await reset.press("Enter")
  expect(posts).toHaveLength(2)
  await expect(relevant).toHaveAttribute("aria-pressed", "true")
  page.once("dialog", dialog => dialog.accept())
  await reset.press("Enter")
  await expect(page.getByText(/Feedback cleared.*1/)).toBeVisible()
  await expect(relevant).toHaveAttribute("aria-pressed", "false")
  expect(posts).toHaveLength(3)
  expect(posts[2]).toEqual({ path: academic + "/feedback/reset", body: { watchlist_id: 1, confirm: true } })
})

test("Reports explains missing publication coverage and opens a retained paper", async ({ page }) => {
  test.skip(!api, "Requires the local Research Radar rehearsal API")
  expect(isLocalE2eServerUrl(api)).toBe(true)
  await shell(page)
  const methods: string[] = []
  await page.route(/\/api\/v1\/watchlists\/academic\/.*/, async route => {
    const url = new URL(route.request().url())
    methods.push(route.request().method())
    const response = await route.fetch({ url: new URL(url.pathname + url.search, api).href })
    await route.fulfill({ response })
  })
  await page.goto("/watchlists?tab=outputs", { waitUntil: "domcontentloaded" })
  const trends = page.getByRole("button", { name: "Publication trends" })
  await expect(trends).toBeVisible({ timeout: 90_000 })
  await trends.press("Enter")
  await expect(page.getByText("Change withheld")).toBeVisible()
  await expect(page.getByText(/Incomplete coverage.*OpenAlex/)).toBeVisible()
  await page.getByLabel("Days per period").selectOption("30")
  await page.getByRole("button", { name: paper, exact: true }).press("Enter")
  await expect(page.getByText("Measured maize growth in 20 plots.")).toBeVisible()
  expect(methods.every(method => method === "GET")).toBe(true)
})
