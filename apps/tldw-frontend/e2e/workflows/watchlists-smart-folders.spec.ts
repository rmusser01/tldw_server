import type { Locator, Page } from "@playwright/test"
import { test, expect, assertNoCriticalErrors } from "../utils/fixtures"
import { TEST_CONFIG, waitForConnection, fetchWithApiKey } from "../utils/helpers"

const button = (root: Page | Locator, name: string) =>
  root.getByRole("button", { name, exact: true })
const navigation = (page: Page) => page.getByRole("navigation", { name: "Updates reader" })
const folder = (page: Page, name: string) => page.getByRole("region", { name, exact: true })
const link = (page: Page, name: string) =>
  navigation(page).getByRole("button", { name: new RegExp("^" + name + " ") })
const badge = (page: Page, name: string) => link(page, name).locator("span").last()

async function api(path: string) {
  const response = await fetchWithApiKey(TEST_CONFIG.serverUrl + "/api/v1/" + path)
  expect(response.status, path).toBe(200)
  return response.json()
}

async function updates(page: Page, reload = false) {
  if (reload) await page.reload()
  else await page.goto("/watchlists")
  await waitForConnection(page)
  const selector = page.getByTestId("watchlists-container-selector")
  await expect(selector).toBeVisible()
  if (!(await selector.textContent())?.includes("Astronomy desk")) {
    await selector.click()
    await page.locator("[data-watchlist-name]").filter({ hasText: /^Astronomy desk$/ }).click()
  }
  await expect(selector).toContainText("Astronomy desk")
  await expect(page.getByTestId("watchlists-tab-content-shell")).toBeVisible()
  const mobile = page.getByTestId("watchlists-constrained-nav-trigger")
  if (await mobile.isVisible()) {
    await mobile.click()
    const drawer = page.getByTestId("watchlists-constrained-nav-drawer")
    await drawer.getByRole("button", { name: /^Updates\b/ }).click()
    await expect(drawer).toBeHidden()
  } else {
    await page.getByRole("tab", { name: /^Updates\b/ }).click()
  }
  // The first reader visit fetches capabilities, selectors and folder inventory.
  await expect(navigation(page)).toBeVisible({ timeout: 45000 })
  const tour = button(page, "Not now")
  if (await tour.isVisible()) await tour.click()
  await expect(button(navigation(page), "Astronomy desk")).toHaveAttribute("aria-pressed", "true")
}

async function draft(page: Page, name: string, word: string) {
  await button(navigation(page), "New Smart Folder").click()
  const editor = page.getByRole("dialog")
  await editor.getByLabel("Folder name").fill(name)
  await editor.getByLabel("Topic", { exact: true }).fill(word)
  return editor
}

async function confirm(page: Page, action: string, feeds: string[], articles: number) {
  const dialog = page.getByRole("dialog").filter({ hasText: "Feed entries" })
  await expect(dialog).toContainText(
    "Feed entries (" +
      feeds.length +
      ") · Collections articles (" +
      articles +
      ") · Skipped links (0)"
  )
  for (const name of ["Feed A", "Feed B", "Feed C"]) {
    if (feeds.includes(name)) await expect(dialog).toContainText(name)
    else await expect(dialog).not.toContainText(name)
  }
  await button(dialog, action).click()
  await expect(dialog).toBeHidden()
}

// The serverInfo fixture sends authenticated requests before its hook runs.
test.beforeAll(() => {
  for (const [name, address] of [
    ["API", TEST_CONFIG.serverUrl],
    ["WebUI", TEST_CONFIG.webUrl],
    ["WebUI API", process.env.NEXT_PUBLIC_API_URL || TEST_CONFIG.serverUrl]
  ]) {
    const url = new URL(address)
    if (
      !["http:", "https:"].includes(url.protocol) ||
      !["localhost", "127.0.0.1"].includes(url.hostname) ||
      url.username || url.password
    ) {
      throw new Error("Smart Folder tests require a loopback " + name + " origin")
    }
  }
})

test.beforeEach(async ({ serverInfo }) => {
  // Never send a write to a developer's normal Watchlists instance.
  expect(serverInfo.available).toBe(true)
  expect(serverInfo.version).toBe("smart-folder-browser")
})

// The journey includes cold Next.js route compilation and several real asynchronous Jobs.
test.use({ actionTimeout: 15000 })
test("reads across verified sources without approving the briefing", async ({
  authedPage: page,
  diagnostics
}, testInfo) => {
  test.slow()
  await page.setViewportSize({ width: 1440, height: 960 })
  const { fixture } = await api("health")
  const readStates = async () =>
    Promise.all(
      ["Feed A", "Feed B", "Feed C"].map(async (name) => {
        const row = await api("watchlists/items/" + fixture.entries[name])
        return [row.is_read, row.reviewed]
      })
    )
  const article = () => api("reading/items/" + fixture.article)
  if (fixture.profile === "migrated") {
    expect(await api("watchlists/items/" + fixture.archive)).toMatchObject({
      title: "Archive record",
      reviewed: true,
      is_read: true,
      read_origin: "legacy"
    })
  }
  await updates(page)
  const savedViews = await api("watchlists/" + fixture.desk + "/item-views")
  await page.getByTestId("watchlists-items-view-presets-select").click()
  await page.getByText("Briefing checks", { exact: true }).last().click()

  const independent = await draft(page, "Second look", "Orbit")
  await independent.getByLabel("Track reads independently in this folder").check()
  await button(independent, "Save folder").click()
  await expect(badge(page, "Second look")).toHaveText("1")

  const editor = await draft(page, "Orbital news", "Orbit")
  await expect(editor.getByRole("radio", { name: "Selected sources" })).toBeChecked()
  await expect(editor).toContainText("Astronomy desk")
  await button(editor, "Test rule").click()
  await expect(editor).toContainText("Orbit survey")
  await expect(editor).toContainText("No match · Comet observations")
  await button(editor, "Preview changes").click()
  await expect(editor).toContainText("Complete preview")
  await expect(editor).toContainText("2 feed entries · 1 Collections articles")
  await button(editor, "Save folder").click()
  const unreadBadge = badge(page, "Orbital news")
  await expect(unreadBadge).toHaveText("1")
  const region = folder(page, "Orbital news")
  const group = region.getByRole("article").first()
  await expect(region.getByRole("status").first()).toContainText("1 unread")
  await group.press("Space")
  const rows = region.getByRole("article")
  await expect(rows).toHaveCount(3)
  await page.keyboard.press("j")
  await expect(rows.nth(1)).toBeFocused()
  await page.keyboard.press("k")
  await expect(group).toBeFocused()
  for (const name of ["Feed A", "Feed B"]) {
    const entry = region.locator("article[data-entry]").filter({ hasText: name })
    await expect(entry.getByRole("link")).toHaveAttribute(
      "href",
      "https://example.org/orbit?ref=paper-A"
    )
  }
  await region.screenshot({ path: testInfo.outputPath("group-keyboard.png") })
  await button(group, "Mark read").click()
  await confirm(page, "Mark read", ["Feed A", "Feed B"], 1)
  await expect(unreadBadge).toHaveText("0")
  const needsReview = region.getByText("Read · Needs review", { exact: true }).first()
  await expect(needsReview).toBeVisible()
  expect(await readStates()).toEqual([
    [true, false],
    [true, false],
    [false, false]
  ])
  expect(await article()).toMatchObject({ is_read: true, read_version: 1 })
  await expect(badge(page, "Second look")).toHaveText("1")

  await updates(page, true)
  await expect(page.getByTestId("watchlists-items-smart-feed-unread")).toHaveText(/Unread\s*1$/)
  await page.route("**/smart-folders/*/items?*", (route) => route.abort(), { times: 1 })
  await link(page, "Orbital news").click()
  await expect(region.getByRole("alert")).toBeVisible()
  await button(region, "Refresh").click()
  await button(group, "2 copies").click()
  const copyA = region.locator("article[data-entry]").filter({ hasText: "Feed A" })
  await copyA.press("Space")
  await confirm(page, "Mark reviewed", ["Feed A"], 0)
  await expect(copyA).toContainText("Read · Reviewed")
  expect(await readStates()).toEqual([
    [true, true],
    [true, false],
    [false, false]
  ])
  await copyA.getByText("Why matched?").click()
  await button(copyA, "Exclude this article").click()
  await expect(rows).toHaveCount(1)
  await expect(rows).toContainText("Feed B")
  await expect(badge(page, "Second look")).toHaveText("1")
  expect(await api("watchlists/" + fixture.desk + "/item-views")).toEqual(savedViews)
  await page.getByRole("tab", { name: /^Reports\b/ }).click()
  await button(page, "Create report").first().click()
  await expect(page.getByTestId("report-builder-layout")).toContainText(
    "One or more included updates have not been reviewed."
  )

  await page.goto("/collections")
  const card = page
    .locator("div[role=button]")
    .filter({ has: page.getByRole("heading", { name: "Orbit survey" }) })
    .first()
  await card.click()
  const detail = page.locator(".reading-item-detail-drawer")
  await button(detail, "Mark read").click()
  await confirm(page, "Mark read", ["Feed A", "Feed B", "Feed C"], 1)
  await expect.poll(readStates).toEqual([
    [true, true],
    [true, false],
    [true, false]
  ])
  await button(detail, "Close").click()
  await expect(detail).toBeHidden()
  await button(page, "Select").click()
  await card.click()
  await button(page, "Mark unread").click()
  await confirm(page, "Mark unread", ["Feed A", "Feed B", "Feed C"], 1)
  await expect.poll(readStates).toEqual([
    [false, true],
    [false, false],
    [false, false]
  ])
  await updates(page)
  await link(page, "Orbital news").click()
  await button(region, "Edit folder").click()
  await button(editor, "Reading settings").click()
  const sync = editor.getByRole("switch", { name: "Unified reading" })
  await expect(sync).toBeChecked()
  await sync.click()
  await expect(sync).not.toBeChecked()
  await button(editor, "Cancel").click()
  await button(group, "Mark read").click()
  await confirm(page, "Mark read", ["Feed B"], 0)
  await expect(unreadBadge).toHaveText("0")
  expect(await article()).toMatchObject({ is_read: false })
  await expect(badge(page, "Second look")).toHaveText("1")
  await page.goto("/collections")
  const changed = page.waitForResponse(
    (response) =>
      response.url().endsWith("/watchlists/read-actions") && response.request().method() === "POST"
  )
  await button(card, "Mark unread").click()
  expect((await changed).ok()).toBe(true)
  expect(await readStates()).toEqual([
    [false, true],
    [true, false],
    [false, false]
  ])
  await updates(page)
  await link(page, "Orbital news").click()
  await button(region, "Edit folder").click()
  await button(editor, "Reading settings").click()
  await sync.click()
  await expect(sync).toBeChecked()
  await button(editor, "Cancel").click()
  expect(await article()).toMatchObject({ is_read: false })
  await assertNoCriticalErrors(diagnostics)
})

test("applies scoped exceptions and undoes confirmed filing on mobile", async ({
  authedPage: page,
  diagnostics
}, testInfo) => {
  test.slow()
  await page.setViewportSize({ width: 390, height: 844 })
  await updates(page)
  await button(navigation(page), "All sources").click()
  const editor = await draft(page, "Comet desk", "Comet")
  await expect(editor.getByRole("radio", { name: "All sources" })).toBeChecked()
  await editor.getByLabel("Mark the source read on filing").check()
  await button(editor, "Save folder").click()
  const region = folder(page, "Comet desk")
  const count = badge(page, "Comet desk")
  await expect(count).toHaveText("1")
  const entry = region.getByRole("article", { name: "Comet observations" })
  await expect(entry).toContainText("Source · Unread")
  await button(region, "Pause automatic filing").click()
  await expect(count).toContainText("Filing paused")
  await button(region, "Pause processing").click()
  await expect(count).toContainText("Processing paused")
  await expect(button(region, "Rebuild")).toBeDisabled()
  await button(region, "Resume").click()
  await expect(count).toHaveText("1")
  await expect(entry).toContainText("Source · Unread")
  await entry.getByText("Why matched?").click()
  await expect(entry).toContainText("Only this copy from Feed A will change.")
  await region.screenshot({ path: testInfo.outputPath("narrow-reader.png") })
  for (const element of [navigation(page), region]) {
    expect(
      await element.evaluate(
        (node) =>
          node.scrollWidth <= node.clientWidth &&
          node.getBoundingClientRect().right <= window.innerWidth
      )
    ).toBe(true)
  }
  await button(entry, "Exclude this article").click()
  await expect(region).toContainText("No matching updates")
  await button(region, "Exceptions").click()
  const remove = region.getByRole("button", {
    name: /Remove exception.*Comet observations.*Feed A/
  })
  await remove.click()
  await expect(region).toContainText("No exceptions")
  await expect(button(region, "Exceptions")).toBeFocused()
  await expect(count).toHaveText("1")
  await expect(entry).toContainText("Source · Unread")
  await button(region, "Preview existing matches").click()
  await expect(region).toContainText("Complete preview")
  const confirmFiling = button(region, "Confirm filing")
  await expect(confirmFiling).toBeDisabled()
  await region.getByLabel("File existing matches once").check()
  await confirmFiling.click()
  const history = page.getByRole("dialog")
  await button(history, "View affected articles").click()
  await expect(history.getByText("Current undo eligibility")).toBeVisible()
  await expect(history).toContainText("Comet observations")
  await expect(history).toContainText("Eligible for undo")
  await history.getByRole("button", { name: "Close", exact: true }).last().click()
  await expect(entry).toContainText("Source · Read")
  await expect(entry).toContainText("Unread · Needs review")
  await button(region, "Delete folder").click()
  await button(history, "Undo filing").click()
  await expect(history).toContainText("Filing undone")
  await expect(entry).toContainText("Source · Unread")
  await button(history, "Delete and keep reads").click()
  await expect(link(page, "Comet desk")).toHaveCount(0)
  await expect(page.getByText("Comet observations", { exact: true }).first()).toBeVisible()
  await assertNoCriticalErrors(diagnostics)
})

test("retries a provider outage and stops on revoked permission", async ({
  authedPage: page,
  diagnostics
}) => {
  test.slow()
  await updates(page)
  const editor = await draft(page, "By meaning", "Moon survey")
  await button(editor, "Match by meaning").click()
  const provider = editor.getByLabel("Embedding provider")
  await expect(provider).toHaveValue("")
  await provider.selectOption({
    label: "Remote · local · encoder · https://embeddings.invalid/v1/embeddings"
  })
  await expect(editor).toContainText("https://embeddings.invalid/v1/embeddings")
  const consent = editor.getByLabel("Allow ongoing remote processing on save")
  await expect(consent).not.toBeChecked()
  await editor.getByRole("checkbox", { name: "Title", exact: true }).check()
  await expect(button(editor, "Test rule")).toBeDisabled()
  await expect(button(editor, "Save folder")).toBeDisabled()
  expect((await api("health")).calls).toBe(0)
  await consent.check()
  await button(editor, "Save folder").click()
  const region = folder(page, "By meaning")
  const count = badge(page, "By meaning")
  await expect(count).toContainText("Provider unavailable")
  await button(region, "Retry").click()
  await expect(region.getByRole("heading", { name: "By meaning" })).toBeFocused()
  await expect(region).toContainText("Last successful update")
  await expect(region).toContainText("Orbit survey")
  const before = (await api("health")).calls
  expect(before).toBeGreaterThan(1)
  await button(region, "Revoke remote access").click()
  await expect(button(region, "Revoke remote access")).toHaveCount(0)
  await button(region, "Rebuild").click()
  await expect(count).toContainText("Awaiting permission")
  await expect(region).toContainText("Orbit survey")
  expect((await api("health")).calls).toBe(before)
  await assertNoCriticalErrors(diagnostics)
})
