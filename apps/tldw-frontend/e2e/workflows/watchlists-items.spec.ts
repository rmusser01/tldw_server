import type { Locator, Page, Route } from "@playwright/test"
import {
  test,
  expect,
  assertNoCriticalErrors
} from "../utils/fixtures"
import { stubWatchlistsShell } from "./watchlists-shell"
import { seedAuth, stubNotificationsApi, waitForConnection } from "../utils/helpers"

type MockScrapedItem = {
  uid: string
  reader_eligible: boolean
  reader_ready: boolean
  is_read: boolean
  id: number
  run_id: number
  job_id: number
  source_id: number
  media_id: number | null
  media_uuid: string | null
  url: string
  title: string
  summary: string
  content: string
  published_at: string
  tags: string[]
  status: "ingested" | "filtered"
  reviewed: boolean
  queued_for_briefing: boolean
  created_at: string
}

type MockWatchlistRun = {
  id: number
  job_id: number
  status: string
  started_at: string
  finished_at: string
}

type MockWatchlistOutput = {
  id: number
  run_id: number
  job_id: number
  type: string
  format: string
  title: string
  version: number
  expired: boolean
  metadata: Record<string, unknown>
  created_at: string
  expires_at: string | null
}

type CreateOutputPayload = {
  run_id: number
  item_ids?: number[]
}

const MOCK_SOURCES = [
  {
    id: 101,
    name: "BBC New",
    url: "https://feeds.bbci.co.uk/news/rss.xml",
    source_type: "rss",
    active: true,
    tags: ["news"],
    created_at: "2026-02-17T12:00:00Z",
    updated_at: "2026-02-17T12:00:00Z"
  },
  {
    id: 102,
    name: "cnBeta.COM",
    url: "https://www.cnbeta.com/rss.xml",
    source_type: "rss",
    active: true,
    tags: ["tech"],
    created_at: "2026-02-17T12:00:00Z",
    updated_at: "2026-02-17T12:00:00Z"
  }
]

const buildMockItems = (): MockScrapedItem[] => [
  {
    id: 9001,
    uid: "00000000-0000-4000-8000-000000009001",
    reader_eligible: true,
    reader_ready: true,
    is_read: true,
    run_id: 500,
    job_id: 300,
    source_id: 101,
    media_id: null,
    media_uuid: null,
    url: "https://example.com/article-woodland",
    title: "Woodland Creatures Waken from Branches and Twigs",
    summary: "A profile of modern sculpture and environmental art.",
    content:
      '<p>Woodland sculpture is seeing a revival this season.</p><p>Artists are building large installations from reclaimed branches.</p><img src="https://images.example.com/woodland.jpg" alt="woodland" />',
    published_at: "2026-01-27T10:12:00Z",
    tags: ["art", "news"],
    status: "ingested",
    reviewed: false,
    queued_for_briefing: false,
    created_at: "2026-01-27T10:12:00Z"
  },
  {
    id: 9002,
    uid: "00000000-0000-4000-8000-000000009002",
    reader_eligible: true,
    reader_ready: true,
    is_read: false,
    run_id: 500,
    job_id: 300,
    source_id: 102,
    media_id: null,
    media_uuid: null,
    url: "https://example.com/article-rtx",
    title: "RTX 5090D power draw reaches 1765W in stress test",
    summary: "Lab notes from a high-load benchmark run.",
    content:
      "<p>Benchmarking reports an extremely high sustained draw under synthetic load.</p>",
    published_at: "2026-01-27T09:54:00Z",
    tags: ["hardware"],
    status: "ingested",
    reviewed: true,
    queued_for_briefing: false,
    created_at: "2026-01-27T09:54:00Z"
  }
]

const jsonResponse = async (route: Route, payload: unknown) => {
  await route.fulfill({
    status: 200,
    contentType: "application/json",
    body: JSON.stringify(payload)
  })
}

const contrast = (target: Locator) => target.evaluate(element => {
  const luminance = (color: string) => {
    const canvas = document.createElement("canvas").getContext("2d")!
    canvas.fillStyle = color
    canvas.fillRect(0, 0, 1, 1)
    const [r, g, b] = Array.from(canvas.getImageData(0, 0, 1, 1).data, value => {
      const channel = value / 255
      return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4
    })
    return r * 0.2126 + g * 0.7152 + b * 0.0722
  }
  let parent: Element | null = element
  while (parent && getComputedStyle(parent).backgroundColor === "rgba(0, 0, 0, 0)") parent = parent.parentElement
  if (!parent) throw Error("No background")
  const fg = luminance(getComputedStyle(element).color)
  const bg = luminance(getComputedStyle(parent).backgroundColor)
  return (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05)
})

const setupWatchlistsItemsRoutes = async (page: Page, splitRuns = false, initial = buildMockItems()) => {
  let items = initial
  const runs: MockWatchlistRun[] = [
    {
      id: 500,
      job_id: 300,
      status: "completed",
      started_at: "2026-01-27T09:00:00Z",
      finished_at: "2026-01-27T09:10:00Z"
    }
  ]
  if (splitRuns) {
    items[1].run_id = 501
    runs.push({ ...runs[0], id: 501 })
  }
  const jobs = [
    {
      id: 300,
      name: "Morning Brief",
      active: true,
      created_at: "2026-01-27T08:00:00Z",
      updated_at: "2026-01-27T08:00:00Z"
    }
  ]
  let outputs: MockWatchlistOutput[] = []
  const counters = {
    patchCalls: 0,
    actions: [] as string[],
    outputCreates: [] as CreateOutputPayload[]
  }

  await page.route(/\/api\/v1\/watchlists\/sources(?:\?.*)?$/, async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue()
      return
    }

    const url = new URL(route.request().url())
    const q = (url.searchParams.get("q") || "").toLowerCase().trim()
    const filtered = q
      ? MOCK_SOURCES.filter(
          (source) =>
            source.name.toLowerCase().includes(q) ||
            source.url.toLowerCase().includes(q) ||
            source.tags.some((tag) => tag.toLowerCase().includes(q))
        )
      : MOCK_SOURCES

    await jsonResponse(route, {
      items: filtered,
      total: filtered.length,
      page: Number(url.searchParams.get("page") || "1"),
      size: Number(url.searchParams.get("size") || "200")
    })
  })

  await page.route(/\/api\/v1\/watchlists\/overview(?:\?.*)?$/, route => jsonResponse(route, {
    sources: { total: MOCK_SOURCES.length, healthy: MOCK_SOURCES.length },
    jobs: { total: jobs.length, active: jobs.length },
    items: { unread: items.filter(item => !item.is_read).length },
    alerts: { unread: 0 },
    runs: { total: runs.length, succeeded: runs.length },
    outputs: { total: outputs.length }
  }))

  const snapshots = new Map<string, { action: string; ids: string[] }>()
  await page.route("**/api/v1/watchlists/read-selections", async (route) => {
    const { action, ids } = route.request().postDataJSON()
    expect(ids.every((id: string) => items.some((item) => item.uid === id))).toBeTruthy()
    const selection_id = crypto.randomUUID()
    snapshots.set(selection_id, { action, ids })
    await jsonResponse(route, {
      selection_id, entry_count: ids.length, article_count: 0, skipped_count: 0, feeds: [],
      expires_at: new Date(Date.now() + 600000).toISOString()
    })
  })
  await page.route("**/api/v1/watchlists/read-actions", async (route) => {
    const { selection_id, action, operation_id } = route.request().postDataJSON()
    const snapshot = snapshots.get(selection_id)
    expect(operation_id).toBeTruthy()
    expect(snapshot?.action).toBe(action)
    counters.actions.push(action)
    for (const item of items) {
      if (!snapshot?.ids.includes(item.uid)) continue
      if (action === "read" || action === "read_and_review") item.is_read = true
      if (action === "unread") item.is_read = false
      if (action === "review" || action === "read_and_review") item.reviewed = true
      if (action === "unreview") item.reviewed = false
    }
    await jsonResponse(route, {
      changed: snapshot?.ids, unchanged: [], skipped: [], pending: [], failed: []
    })
  })

  await page.route(/\/api\/v1\/watchlists\/items\/\d+(?:\?.*)?$/, async (route) => {
    const method = route.request().method()
    const id = Number(route.request().url().split("/").pop()?.split("?")[0])
    const found = items.find((item) => item.id === id)

    if (!found) {
      await route.fulfill({
        status: 404,
        contentType: "application/json",
        body: JSON.stringify({ detail: "Not found" })
      })
      return
    }

    if (method === "PATCH") {
      counters.patchCalls += 1
      const updates = route.request().postDataJSON() as Partial<MockScrapedItem>
      const updated = {
        ...found,
        reviewed:
          typeof updates.reviewed === "boolean" ? updates.reviewed : found.reviewed,
        queued_for_briefing:
          typeof updates.queued_for_briefing === "boolean"
            ? updates.queued_for_briefing
            : found.queued_for_briefing
      }
      items = items.map((item) => (item.id === id ? updated : item))
      await jsonResponse(route, updated)
      return
    }

    if (method === "GET") {
      await jsonResponse(route, found)
      return
    }

    await route.continue()
  })

  await page.route(/\/api\/v1\/watchlists\/items\/smart-counts(?:\?.*)?$/, async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue()
      return
    }
    const url = new URL(route.request().url())
    const queueRunId = Number(url.searchParams.get("queue_run_id") || "0")
    const queued =
      queueRunId > 0
        ? items.filter((item) => item.queued_for_briefing && item.run_id === queueRunId).length
        : items.filter((item) => item.queued_for_briefing).length
    await jsonResponse(route, {
      all: items.length,
      today: 0,
      today_unread: 0,
      unread: items.filter((item) => !item.is_read).length,
      reviewed: items.filter((item) => item.reviewed).length,
      queued
    })
  })

  await page.route(/\/api\/v1\/watchlists\/items(?:\?.*)?$/, async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue()
      return
    }

    const url = new URL(route.request().url())
    const pageNum = Number(url.searchParams.get("page") || "1")
    const size = Number(url.searchParams.get("size") || "25")
    const sourceId = Number(url.searchParams.get("source_id") || "0")
    const runId = Number(url.searchParams.get("run_id") || "0")
    const isRead = url.searchParams.get("is_read")
    const reviewed = url.searchParams.get("reviewed")
    const status = url.searchParams.get("status")
    const queuedForBriefing = url.searchParams.get("queued_for_briefing")
    const since = url.searchParams.get("since")
    const query = (url.searchParams.get("q") || "").toLowerCase().trim()

    let filtered = [...items]

    if (sourceId > 0) {
      filtered = filtered.filter((item) => item.source_id === sourceId)
    }

    if (runId > 0) {
      filtered = filtered.filter((item) => item.run_id === runId)
    }

    if (status === "ingested" || status === "filtered") {
      filtered = filtered.filter((item) => item.status === status)
    }

    if (queuedForBriefing === "true") {
      filtered = filtered.filter((item) => item.queued_for_briefing)
    } else if (queuedForBriefing === "false") {
      filtered = filtered.filter((item) => !item.queued_for_briefing)
    }

    if (isRead !== null) filtered = filtered.filter((item) => item.is_read === (isRead === "true"))

    if (reviewed === "true") {
      filtered = filtered.filter((item) => item.reviewed)
    } else if (reviewed === "false") {
      filtered = filtered.filter((item) => !item.reviewed)
    }

    if (since) {
      const sinceMs = Date.parse(since)
      if (!Number.isNaN(sinceMs)) {
        filtered = filtered.filter((item) => {
          const publishedMs = Date.parse(item.published_at || item.created_at)
          const createdMs = Date.parse(item.created_at)
          return publishedMs >= sinceMs || createdMs >= sinceMs
        })
      }
    }

    if (query) {
      filtered = filtered.filter((item) => {
        const haystack = `${item.title} ${item.summary} ${item.content}`.toLowerCase()
        return haystack.includes(query)
      })
    }

    filtered.sort((a, b) => {
      if (url.searchParams.get("sort") === "unread_first" && a.is_read !== b.is_read) {
        return Number(a.is_read) - Number(b.is_read)
      }
      return Date.parse(b.published_at) - Date.parse(a.published_at)
    })

    const total = filtered.length
    const start = Math.max(0, (pageNum - 1) * size)
    const pagedItems = filtered.slice(start, start + size)

    await jsonResponse(route, {
      items: pagedItems,
      total,
      page: pageNum,
      size
    })
  })

  await page.route(/\/api\/v1\/watchlists\/runs(?:\?.*)?$/, async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue()
      return
    }
    const url = new URL(route.request().url())
    await jsonResponse(route, {
      items: runs,
      total: runs.length,
      page: Number(url.searchParams.get("page") || "1"),
      size: Number(url.searchParams.get("size") || "200")
    })
  })

  await page.route(/\/api\/v1\/watchlists\/jobs(?:\?.*)?$/, async (route) => {
    if (route.request().method() !== "GET") {
      await route.continue()
      return
    }
    const url = new URL(route.request().url())
    await jsonResponse(route, {
      items: jobs,
      total: jobs.length,
      page: Number(url.searchParams.get("page") || "1"),
      size: Number(url.searchParams.get("size") || "200")
    })
  })

  await page.route(/\/api\/v1\/watchlists\/outputs(?:\?.*)?$/, async (route) => {
    const method = route.request().method()
    if (method === "POST") {
      const payload = route.request().postDataJSON() as CreateOutputPayload
      counters.outputCreates.push(payload)
      const nextId = 8000 + counters.outputCreates.length
      const createdOutput: MockWatchlistOutput = {
        id: nextId,
        run_id: payload.run_id,
        job_id: 300,
        type: "briefing",
        format: "md",
        title: `Queued report #${nextId}`,
        version: 1,
        expired: false,
        metadata: { item_ids: payload.item_ids || [] },
        created_at: "2026-01-27T11:00:00Z",
        expires_at: null
      }
      outputs = [createdOutput, ...outputs]
      await jsonResponse(route, createdOutput)
      return
    }

    if (method === "GET") {
      const url = new URL(route.request().url())
      const runId = Number(url.searchParams.get("run_id") || "0")
      const filtered = runId > 0 ? outputs.filter((entry) => entry.run_id === runId) : outputs
      await jsonResponse(route, {
        items: filtered,
        total: filtered.length,
        page: Number(url.searchParams.get("page") || "1"),
        size: Number(url.searchParams.get("size") || "25")
      })
      return
    }

    await route.continue()
  })

  return counters
}

test.describe("Watchlists Items Reader", () => {
  test.beforeEach(async ({ page, serverInfo }) => {
    await seedAuth(page)
    if (!serverInfo.available) {
      await stubWatchlistsShell(page)
      await stubNotificationsApi(page)
    }
    // Keep the existing source reader usable when Smart Folders are disabled.
    await page.route("**/api/v1/watchlists/smart-folders/capabilities", route =>
      jsonResponse(route, { enabled: false, reader_ready: true }))
    const watchlist = { id: 42, name: "Reader demo", status: "active", domain: "news", tags: [] }
    await page.route(/\/api\/v1\/watchlists(?:\?.*)?$/, route =>
      jsonResponse(route, { items: [watchlist], total: 1, page: 1, size: 100 }))
    await page.route(/\/api\/v1\/watchlists\/(?:42\/(?:item-views|alerts|content-alert-rules)|templates|groups|tags)(?:\?.*)?$/, route =>
      jsonResponse(route, { items: [], total: 0, page: 1, size: 100 }))
    await page.route(/\/api\/v1\/watchlists\/items\/stories(?:\?.*)?$/, route => jsonResponse(route, { stories: [] }))
    await page.route("**/api/v1/watchlists/settings", route => jsonResponse(route, {}))
    await page.route(/\/api\/v1\/watchlists\/briefings\/latest(?:\?.*)?$/, route => jsonResponse(route, null))
  })

  test("uses most of the available horizontal space on large viewports", async ({
    authedPage,
    diagnostics
  }) => {
    await authedPage.setViewportSize({ width: 1800, height: 1100 })
    await setupWatchlistsItemsRoutes(authedPage)

    await authedPage.goto("/watchlists?watchlist=42")
    await waitForConnection(authedPage)

    await authedPage.getByRole("tab", { name: /^Updates\b/ }).click()
    const layout = authedPage.getByTestId("watchlists-items-layout")
    await expect(layout).toBeVisible()

    const layoutWidth = await layout.evaluate((node) =>
      Math.round(node.getBoundingClientRect().width)
    )
    expect(layoutWidth).toBeGreaterThan(1450)

    await expect(authedPage.getByTestId("watchlists-items-left-pane")).toBeVisible()
    await expect(authedPage.getByTestId("watchlists-items-list-pane")).toBeVisible()
    await expect(authedPage.getByTestId("watchlists-items-reader-pane")).toBeVisible()

    await assertNoCriticalErrors(diagnostics)
  })

  test("keeps reading and human review separate in the selected feed", async ({
    authedPage,
    diagnostics
  }) => {
    const counters = await setupWatchlistsItemsRoutes(authedPage)

    await authedPage.goto("/watchlists?watchlist=42")
    await waitForConnection(authedPage)

    await authedPage.getByRole("tab", { name: /^Updates\b/ }).click()

    const row1 = authedPage.getByTestId("watchlists-item-row-9001")
    await expect(row1).toBeVisible()

    const reader = authedPage.getByTestId("watchlists-item-reader")
    await expect(reader).toContainText("Woodland Creatures Waken from Branches and Twigs")
    await expect(reader).toContainText("Woodland sculpture is seeing a revival")

    await authedPage.getByTestId("watchlists-items-smart-feed-unread").click()
    await expect(row1).toHaveCount(0)
    await expect(authedPage.getByTestId("watchlists-item-row-9002")).toBeVisible()
    await authedPage.getByTestId("watchlists-items-smart-feed-needsReview").click()
    await expect(row1).toBeVisible()
    await expect(authedPage.getByTestId("watchlists-item-row-9002")).toHaveCount(0)
    await authedPage.getByTestId("watchlists-items-smart-feed-all").click()
    await expect(authedPage.getByTestId("watchlists-item-row-9002")).toBeVisible()
    await row1.getByRole("button", { name: /^Open update:/ }).click()
    const reviewButton = reader.getByRole("button", { name: "Mark reviewed", exact: true })
    await reviewButton.click()

    await expect(reader.getByRole("button", { name: "Remove review" })).toBeVisible()
    await expect(authedPage.getByTestId("watchlists-item-row-review-state-9001")).toHaveText("Read · Reviewed")
    expect(counters.patchCalls).toBe(0)
    expect(counters.actions).toEqual(["review"])

    await reader.getByRole("button", { name: "Mark read", exact: true }).click()
    await expect.poll(() => counters.actions).toEqual(["review", "read"])
    await reader.getByRole("button", { name: "Mark unread", exact: true }).click()
    await expect(authedPage.getByTestId("watchlists-item-row-review-state-9001")).toHaveText("Unread · Reviewed")
    expect(counters.actions).toEqual(["review", "read", "unread"])
    expect(counters.patchCalls).toBe(0)

    await authedPage.getByTestId("watchlists-item-row-9002").getByRole("button", { name: /^Open update:/ }).click()
    await expect(reader).toContainText("RTX 5090D power draw reaches 1765W in stress test")
    await expect(reader).toContainText("Benchmarking reports an extremely high sustained draw")

    await assertNoCriticalErrors(diagnostics)
  })

  test("mobile Reports requires a choice between twelve checks and two queued articles", async ({ authedPage: page }) => {
    await page.setViewportSize({ width: 390, height: 844 })
    await page.emulateMedia({ colorScheme: "dark" })
    const base = buildMockItems()[0]
    const items = Array.from({ length: 14 }, (_, i) => ({
      ...base, id: i + 1, uid: crypto.randomUUID(), title: "Article " + (i + 1), queued_for_briefing: i >= 12
    }))
    const counters = await setupWatchlistsItemsRoutes(page, false, items)
    await page.goto("/watchlists?tab=items&watchlist=42")
    await waitForConnection(page)
    for (const item of items.slice(0, 12)) await page.getByTestId("watchlists-item-select-" + item.id).check()
    await expect(page.getByTestId("watchlists-items-report-selected")).toBeInViewport()
    await page.getByTestId("watchlists-items-report-selected").click({ trial: true })
    await page.getByTestId("watchlists-constrained-nav-trigger").click()
    await page.getByTestId("watchlists-constrained-nav-drawer").getByRole("button", { name: /^Reports\b/ }).click()
    await page.getByRole("button", { name: "Create report", exact: true }).first().click()
    const builder = page.getByRole("dialog", { name: "Create report" })
    const generate = builder.getByRole("button", { name: /Proceed with warnings|Generate report/ })
    await expect(builder.getByRole("radio", { name: /2 queued/ })).toBeVisible()
    await expect(generate).toBeDisabled()
    await builder.getByRole("radio", { name: /2 queued/ }).check()
    await expect(builder.getByTestId("report-submit-scope")).toHaveText("2 queued updates")
    await expect(builder.getByRole("link", { name: "Article 13" })).toBeVisible()
    await builder.getByRole("radio", { name: /12 selected/ }).check()
    await expect(builder.getByTestId("report-submit-scope")).toHaveText("12 selected updates")
    await expect(builder.getByTestId("report-submit-scope")).toBeInViewport()
    const link = builder.getByRole("link", { name: "Article 1", exact: true })
    const linkRatio = await contrast(link)
    test.info().annotations.push({ type: "contrast", description: "Report link " + linkRatio.toFixed(2) })
    expect(linkRatio).toBeGreaterThanOrEqual(4.5)
    await generate.click()
    await expect.poll(() => counters.outputCreates.length).toBe(1)
    expect(counters.outputCreates[0].item_ids).toEqual(items.slice(0, 12).map(item => item.id))
  })

  test("mobile alerts keep trial guidance and the exact mode readable", async ({ authedPage: page }) => {
    await page.setViewportSize({ width: 390, height: 844 })
    await page.emulateMedia({ colorScheme: "dark", reducedMotion: "reduce" })
    await setupWatchlistsItemsRoutes(page)
    await page.goto("/watchlists?tab=alerts&watchlist=42")
    await waitForConnection(page)
    await page.getByRole("button", { name: "Create rule" }).click()
    const form = page.getByTestId("watchlists-alert-rule-form")
    for (const text of [/Tests up to 50/, /Matches still appear/, /Leave blank for no end date/]) {
      const ratio = await contrast(form.getByText(text))
      test.info().annotations.push({ type: "contrast", description: String(text) + " " + ratio.toFixed(2) })
      expect(ratio).toBeGreaterThanOrEqual(4.5)
    }
    await form.getByRole("combobox", { name: "Match mode" }).click()
    const exactLabel = "Whole word / exact token (ignores case)"
    const option = page.getByRole("option", { name: exactLabel, exact: true })
    await expect(option).toBeVisible()
    expect(await option.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true)
    await option.click()
    await expect(form.locator("#alert-match-description")).toHaveText(exactLabel)
    await expect(form.locator("#alert-match-description")).toBeVisible()
    await page.setViewportSize({ width: 320, height: 800 })
    await expect.poll(() => form.evaluate(el => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1)
    await form.getByRole("button", { name: "Cancel", exact: true }).click()
    await expect(form).toBeHidden()
    const tabs = page.getByTestId("watchlists-alerts-subview-toggle")
    await expect.poll(() => tabs.evaluate(el => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1)
    await tabs.scrollIntoViewIfNeeded()
    await expect(tabs.getByText("Tracked topics")).toBeInViewport({ ratio: 0.99 })
  })

  test("resumes a saved rule draft after visiting Reports on mobile", async ({ authedPage: page }) => {
    await page.setViewportSize({ width: 390, height: 844 })
    await setupWatchlistsItemsRoutes(page)
    await page.goto("/watchlists?tab=alerts&watchlist=42")
    await waitForConnection(page)
    await page.getByRole("button", { name: "Create rule" }).click()
    const name = page.getByRole("textbox", { name: "Rule name" })
    const pattern = page.getByRole("textbox", { name: "Pattern", exact: true })
    await name.fill("Cedar releases")
    await pattern.fill("Cedar")
    // The rule editor is now a modal drawer. Save explicitly before leaving it.
    await page.getByRole("button", { name: "Save draft in this tab" }).click()
    await page.getByRole("button", { name: "Cancel", exact: true }).click()
    await expect(name).toBeHidden()
    for (const tab of [/^Reports\b/, /^Alerts\b/]) {
      await page.getByTestId("watchlists-constrained-nav-trigger").click()
      await page.getByTestId("watchlists-constrained-nav-drawer").getByRole("button", { name: tab }).click()
    }
    await page.getByRole("button", { name: "Create rule" }).click()
    await expect(name).toHaveValue("")
    await page.getByRole("button", { name: "Resume draft" }).click()
    await expect(name).toHaveValue("Cedar releases")
    await expect(pattern).toHaveValue("Cedar")
  })

  test("reviews two runs and submits only the checked articles as a private report", async ({ authedPage: page }) => {
    const counters = await setupWatchlistsItemsRoutes(page, true)
    await page.goto("/watchlists?tab=items&watchlist=42")
    await waitForConnection(page)
    await page.getByTestId("watchlists-item-select-9001").check()
    await page.getByTestId("watchlists-item-select-9002").check()
    await expect(page.getByTestId("watchlists-items-report-selected")).toBeInViewport()
    await page.getByTestId("watchlists-items-report-selected").click()
    const builder = page.getByRole("dialog", { name: "Create report" })
    await expect(builder).toContainText("2 runs")
    await expect(builder).toContainText("500")
    await expect(builder).toContainText("501")
    expect(counters.outputCreates).toEqual([])
    await builder.getByRole("button", { name: /Proceed with warnings|Generate report/ }).click()
    await expect.poll(() => counters.outputCreates.length).toBe(1)
    expect(counters.outputCreates[0]).toMatchObject({
      selection_watchlist_id: 42, include_excluded_items: false,
      deliveries: { email: { enabled: false }, chatbook: { enabled: false } },
      generate_audio: false, generate_tts: false
    })
    expect(counters.outputCreates[0].item_ids?.slice().sort()).toEqual([9001, 9002])
    await expect(page.getByRole("button", { name: /Close preview: Queued report #8001/ })).toBeFocused()
    await page.keyboard.press("Escape")
    await expect(page.getByRole("button", { name: "Create report", exact: true }).first()).toBeFocused()
  })

  test("queues an item and generates a run-specific report from queue", async ({
    authedPage,
    diagnostics
  }) => {
    const counters = await setupWatchlistsItemsRoutes(authedPage)

    await authedPage.goto("/watchlists?watchlist=42")
    await waitForConnection(authedPage)

    await authedPage.getByRole("tab", { name: /^Updates\b/ }).click()

    const row1 = authedPage.getByTestId("watchlists-item-row-9001")
    await expect(row1).toBeVisible()
    await row1.getByRole("button", { name: /^Open update:/ }).click()

    const queueButton = authedPage.getByTestId("watchlists-item-include-briefing")
    await expect(queueButton).toContainText("Queue for report")
    await queueButton.click()
    await expect(queueButton).toContainText("Remove from report queue")

    await authedPage.getByRole("button", { name: /^Report queue/i }).click()
    await expect(authedPage.getByTestId("watchlists-item-row-9001")).toBeVisible()
    await expect(authedPage.getByTestId("watchlists-item-row-9002")).toHaveCount(0)

    const runFilter = authedPage.getByTestId("watchlists-items-queue-run-filter")
    await expect(runFilter).toContainText("500")
    await authedPage.getByTestId("watchlists-items-queue-generate-report").click()
    const builder = authedPage.getByRole("dialog", { name: "Create report" })
    await expect(builder.getByText("Showing 1 of 1")).toBeVisible()
    await builder.getByRole("button", { name: "Proceed with warnings" }).click()

    await expect(authedPage.getByRole("tab", { name: /Reports/ })).toHaveAttribute(
      "aria-selected",
      "true"
    )

    expect(counters.outputCreates).toHaveLength(1)
    expect(counters.outputCreates[0]).toMatchObject({
      generate_audio: false,
      generate_tts: false,
      deliveries: { email: { enabled: false }, chatbook: { enabled: false } },
      run_id: 500,
      item_ids: [9001]
    })

    await assertNoCriticalErrors(diagnostics)
  })
})
