import type { Page } from "@playwright/test"
import { test, expect, seedAuth } from "./smoke/smoke.setup"

/**
 * 2026-12-11 /media UX review, F1: the left-rail results list measured 0px tall at
 * every common viewport once the "Find media" filters were expanded, so rows were
 * focusable but never visible or clickable. Results must keep usable height.
 */
const ITEMS = Array.from({ length: 20 }, (_, index) => ({
  id: index + 1,
  title: `Layout fixture item ${index + 1}`,
  type: "document",
  url: `/api/v1/media/${index + 1}`,
  status: "completed",
  created_at: "2026-12-01T00:00:00Z",
  updated_at: "2026-12-01T00:00:00Z"
}))

async function stubMediaList(page: Page) {
  await page.route("**/api/v1/media**", async (route) => {
    const url = new URL(route.request().url())
    if (url.pathname === "/api/v1/media" || url.pathname === "/api/v1/media/") {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          items: ITEMS,
          pagination: { page: 1, results_per_page: 20, total_items: 120, total_pages: 6 }
        })
      })
      return
    }
    if (url.pathname === "/api/v1/media/progress/batch") {
      await route.fulfill({ status: 200, contentType: "application/json", body: '{"items":[]}' })
      return
    }
    await route.fallback()
  })
}

async function firstRowHitTest(page: Page) {
  const row = page.getByRole("button", { name: /^Select \w+: Layout fixture item 1$/ })
  await row.waitFor({ state: "attached", timeout: 30_000 })
  await row.scrollIntoViewIfNeeded()
  return row.evaluate((el) => {
    const box = el.getBoundingClientRect()
    const hit = document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2)
    const scroller = el.closest('[data-testid="media-results-list"]')?.parentElement
    return {
      hittable: Boolean(hit && el.contains(hit)),
      scrollerHeight: Math.round(scroller?.getBoundingClientRect().height ?? 0)
    }
  })
}

const VIEWPORTS = [
  { width: 1440, height: 900 },
  { width: 1280, height: 720 },
  { width: 390, height: 844 }
]

for (const viewport of VIEWPORTS) {
  test(`/media results stay visible at ${viewport.width}x${viewport.height}`, async ({ page }) => {
    test.setTimeout(90_000)
    await page.setViewportSize(viewport)
    await stubMediaList(page)
    await seedAuth(page)
    await page.goto("/media", { waitUntil: "domcontentloaded" })

    const result = await firstRowHitTest(page)
    expect(result.scrollerHeight, "results scroller keeps at least three rows").toBeGreaterThanOrEqual(200)
    expect(result.hittable, "first result row can be scrolled to and clicked").toBe(true)
  })
}

test("/media shows the first result without scrolling at 1440x900", async ({ page }) => {
  test.setTimeout(90_000)
  await page.setViewportSize({ width: 1440, height: 900 })
  await stubMediaList(page)
  await seedAuth(page)
  await page.goto("/media", { waitUntil: "domcontentloaded" })

  const row = page.getByRole("button", { name: /^Select \w+: Layout fixture item 1$/ })
  await expect(row).toBeInViewport({ timeout: 30_000 })
})

test("/media results stay visible in bulk selection mode", async ({ page }) => {
  test.setTimeout(90_000)
  await page.setViewportSize({ width: 1440, height: 900 })
  await stubMediaList(page)
  await seedAuth(page)
  await page.goto("/media", { waitUntil: "domcontentloaded" })
  await page.getByTestId("media-bulk-mode-toggle").click({ timeout: 30_000 })

  const result = await firstRowHitTest(page)
  expect(result.scrollerHeight, "results scroller keeps at least three rows").toBeGreaterThanOrEqual(200)
  expect(result.hittable, "first result row can be scrolled to and clicked").toBe(true)
})
