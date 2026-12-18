import AxeBuilder from "@axe-core/playwright"
import { test, expect, seedAuth } from "./smoke/smoke.setup"

/**
 * 2026-12-11 /media UX review, F11 follow-up: in Compare (/media-multi), with
 * items selected, the "(2)" counts in the view-mode switch measured 3.36:1 and
 * the "? for shortcuts" hint 4.04:1 in the default dark theme, and a card's
 * capped content box scrolled without being reachable from the keyboard.
 * Auth + base URL come from the env-driven smoke config (live backend).
 */
test("Compare with two items selected meets contrast and keyboard scrolling", async ({ page }) => {
  test.setTimeout(90_000)
  await seedAuth(page)
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto("/media-multi", { waitUntil: "domcontentloaded" })
  await page.getByTestId("media-review-results-list").first().waitFor({ state: "visible", timeout: 30_000 })

  const rows = page.getByTestId("media-review-result-row")
  // Space on a focused checkbox selects (a click there also hit the row button before #4718).
  for (let i = 0; i < 2; i++) {
    await rows.nth(i).getByRole("checkbox").focus()
    await page.keyboard.press("Space")
  }
  await expect(rows.nth(1).getByRole("checkbox")).toBeChecked()
  await page.getByRole("button", { name: /Review selected \(2\)/ }).click()
  await page.locator("[data-testid^='media-review-content-body-']").first().waitFor({ timeout: 30_000 })
  // The shown item's chip animates to the primary colours; axe mid-transition
  // measures blended colours. Wait for finite animations (not the loading pulse).
  await page.evaluate(() =>
    Promise.all(
      document
        .getAnimations()
        .filter((animation) => animation.effect?.getTiming().iterations !== Infinity)
        .map((animation) => animation.finished.catch(() => undefined))
    )
  )

  const result = await new AxeBuilder({ page })
    .withRules(["color-contrast", "scrollable-region-focusable"])
    .analyze()
  expect(
    result.violations.map((v) => `${v.id}: ${v.nodes.map((n) => `${n.target.join(" ")} (${n.failureSummary ?? ""})`).join(", ")}`)
  ).toEqual([])
})
