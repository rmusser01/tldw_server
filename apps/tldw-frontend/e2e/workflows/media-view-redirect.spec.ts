import type { Page } from "@playwright/test"
import { test, expect, skipIfServerUnavailable, assertNoCriticalErrors } from "../utils/fixtures"

const mediaTitle = "Selected off-page conference recording"

async function seedMedia(page: Page) {
  const firstRow = { id: 1, title: "First library result", type: "document", keywords: [] }
  const listing = { items: [firstRow], pagination: { page: 1, per_page: 20, total_items: 21, total_pages: 2 } }
  await page.route(url => /^\/api\/v1\/media(?:\/search|\/)?$/.test(url.pathname), route => route.fulfill({ json: listing }))
  await page.route(url => url.pathname === "/api/v1/media/123", route => route.fulfill({
    json: { id: 123, title: mediaTitle, type: "document", content: "Off-page source contents.", keywords: [] }
  }))
  await page.route(url => url.pathname === "/api/v1/media/collections/7", route => route.fulfill({ json: {
    id: 7, name: "Conference recordings", kind: "conference", items: [{
      id: 8, collection_id: 7, ordinal: 1, title: "Session recording", source_kind: "file",
      source_url: "file:///session.pdf", media_id: 123, status: "completed"
    }]
  } }))
}

async function openSelectedMedia(page: Page, navigate: () => Promise<unknown>) {
  await Promise.all([
    page.waitForResponse(response =>
      new URL(response.url()).pathname === "/api/v1/media/123" &&
      response.request().method() === "GET" && response.ok()
    ),
    navigate()
  ])
  await expect(page).toHaveURL(/\/media\?id=123$/)
  await expect(page.getByText(mediaTitle, { exact: true }).first()).toBeVisible({ timeout: 20_000 })
}

test.describe("Media item links", () => {
  test.beforeEach(async ({ authedPage, serverInfo }) => {
    skipIfServerUnavailable(serverInfo)
    await seedMedia(authedPage)
  })

  test("opens the bookmarked item and retains it on reload", async ({ authedPage, diagnostics }) => {
    await openSelectedMedia(authedPage, () =>
      authedPage.goto("/media/123/view", { waitUntil: "domcontentloaded" })
    )
    await openSelectedMedia(authedPage, () =>
      authedPage.reload({ waitUntil: "domcontentloaded" })
    )
    await assertNoCriticalErrors(diagnostics)
  })

  test("opens the selected collection item and returns to the collection with Back", async ({ authedPage, diagnostics }) => {
    await authedPage.goto("/media-collections/7", { waitUntil: "domcontentloaded" })
    await openSelectedMedia(authedPage, () =>
      authedPage.getByRole("button", { name: "Open media" }).click()
    )
    await authedPage.goBack()
    await expect(authedPage).toHaveURL(/\/media-collections\/7$/)
    await expect(authedPage.getByRole("button", { name: "Open media" })).toBeVisible()
    await assertNoCriticalErrors(diagnostics)
  })
})
