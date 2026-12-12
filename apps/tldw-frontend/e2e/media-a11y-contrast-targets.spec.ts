import type { Page } from "@playwright/test"
import AxeBuilder from "@axe-core/playwright"
import { test, expect, seedAuth } from "./smoke/smoke.setup"

/**
 * 2026-12-11 /media UX review, F10/F11: in the default dark theme, primary-strong
 * text (active mobile tab, Sections toggle, pressed Bulk toggle) measured 3.1-3.6:1,
 * the S/M/L text-size and clear-search buttons were under 24px, and the Sections
 * panel claimed role="tree" with no tree items.
 */
const RULES = ["color-contrast", "target-size", "aria-required-children"]

const ITEMS = Array.from({ length: 20 }, (_, index) => ({
  id: index + 1,
  title: `Contrast fixture item ${index + 1}`,
  type: "document",
  url: `/api/v1/media/${index + 1}`,
  status: "completed",
  created_at: "2026-12-01T00:00:00Z",
  updated_at: "2026-12-01T00:00:00Z"
}))

async function stubMedia(page: Page) {
  await page.route("**/api/v1/media**", async (route) => {
    const { pathname } = new URL(route.request().url())
    if (pathname === "/api/v1/media" || pathname === "/api/v1/media/") {
      await route.fulfill({
        json: {
          items: ITEMS,
          pagination: { page: 1, results_per_page: 20, total_items: 20, total_pages: 1 }
        }
      })
      return
    }
    if (pathname === "/api/v1/media/progress/batch") {
      await route.fulfill({ json: { items: [] } })
      return
    }
    if (pathname === "/api/v1/media/1") {
      await route.fulfill({
        json: {
          media_id: 1,
          source: { title: "Contrast fixture item 1", type: "document", url: null },
          processing: {},
          content: { metadata: {}, text: "Alpha beta gamma.\n\nDelta epsilon.", word_count: 5 },
          keywords: [],
          timestamps: [],
          versions: [],
          has_original_file: false
        }
      })
      return
    }
    await route.fallback()
  })
}

async function violations(page: Page) {
  const result = await new AxeBuilder({ page }).withRules(RULES).analyze()
  return result.violations.map(
    (v) => `${v.id}: ${v.nodes.map((n) => `${n.target.join(" ")} (${n.failureSummary ?? ""})`).join(", ")}`
  )
}

test("an open item, its search box and bulk mode meet contrast and target size in dark mode", async ({ page }) => {
  test.setTimeout(90_000)
  await seedAuth(page)
  await stubMedia(page)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto("/media?id=1", { waitUntil: "domcontentloaded" })
  await page.getByTestId("content-find-toggle").waitFor({ timeout: 30_000 })
  await page.getByPlaceholder(/Search media/).fill("alpha")

  expect(await violations(page)).toEqual([])

  await page.getByTestId("media-bulk-mode-toggle").click()
  await expect(page.getByTestId("media-bulk-mode-toggle")).toHaveAttribute("aria-pressed", "true")
  expect(await violations(page)).toEqual([])
})

test("the phone Results/Content tabs meet contrast in dark mode", async ({ page }) => {
  test.setTimeout(90_000)
  await seedAuth(page)
  await stubMedia(page)
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto("/media", { waitUntil: "domcontentloaded" })
  await page.getByRole("button", { name: "Results", exact: true }).waitFor({ timeout: 30_000 })

  expect(await violations(page)).toEqual([])
})
