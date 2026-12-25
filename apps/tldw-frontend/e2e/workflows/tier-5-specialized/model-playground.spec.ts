/**
 * Model Playground E2E Tests (Tier 5)
 *
 * Tests the /model-playground page:
 * - Page loads with header, chat area, sidebar toggle
 * - Debug panel toggle works
 * - Sidebar toggle works
 * - Simple Chat navigation button present
 *
 * Run: npx playwright test e2e/workflows/tier-5-specialized/model-playground.spec.ts
 */
import {
  test,
  expect,
  skipIfServerUnavailable,
  assertNoCriticalErrors,
} from "../../utils/fixtures"

test.describe("Model Playground", () => {
  test.beforeEach(async ({ serverInfo }) => {
    skipIfServerUnavailable(serverInfo)
  })

  test("page loads with header and chat area", async ({
    authedPage,
    diagnostics,
  }) => {
    await authedPage.goto("/model-playground", {
      waitUntil: "domcontentloaded",
    })

    // Header with "Model Playground" heading
    const heading = authedPage.getByRole("heading", {
      name: /model playground/i,
    })
    await expect(heading).toBeVisible({ timeout: 10_000 })

    // Chat area with role="log"
    const chatLog = authedPage.getByRole("log", { name: /chat messages/i })
    await expect(chatLog).toBeVisible({ timeout: 10_000 })

    await assertNoCriticalErrors(diagnostics)
  })

  test("debug panel toggles on and off", async ({
    authedPage,
    diagnostics,
  }) => {
    await authedPage.goto("/model-playground", {
      waitUntil: "domcontentloaded",
    })
    await expect(
      authedPage.getByRole("heading", { name: /model playground/i })
    ).toBeVisible({ timeout: 10_000 })

    const debugBtn = authedPage
      .locator("main")
      .last()
      .locator('button[aria-pressed]')
      .first()
    await expect(debugBtn).toBeVisible({ timeout: 10_000 })
    await debugBtn.click()
    await expect(
      authedPage.getByText(/no assistant messages yet/i)
    ).toBeVisible({ timeout: 10_000 })
    await debugBtn.click()
    await expect(
      authedPage.getByText(/no assistant messages yet/i)
    ).toHaveCount(0)

    await assertNoCriticalErrors(diagnostics)
  })

  test("Simple Chat button is present", async ({
    authedPage,
    diagnostics,
  }) => {
    await authedPage.goto("/model-playground", {
      waitUntil: "domcontentloaded",
    })

    const simpleChatBtn = authedPage.getByRole("button", {
      name: /simple chat/i,
    })
    await expect(simpleChatBtn).toBeVisible({ timeout: 10_000 })

    await assertNoCriticalErrors(diagnostics)
  })
})

test.describe("Model Playground configuration", () => {
  for (const { width, theme } of [
    { width: 390, theme: "light" },
    { width: 640, theme: "dark" },
  ] as const) {
    test(`edits parameters by keyboard at ${width}px in ${theme} mode`, async ({ authedPage: page }) => {
      await page.setViewportSize({ width, height: 840 })
      await page.emulateMedia({ colorScheme: theme })
      await page.goto("/model-playground", { waitUntil: "domcontentloaded" })
      await expect(page.getByRole("heading", { name: "Model Playground" })).toBeVisible({ timeout: 30_000 })
      const toggle = page.getByRole("button", { name: "Model Parameters", exact: true })
      await expect(toggle).toHaveAttribute("aria-expanded", "false")
      await toggle.focus()
      await page.keyboard.press("Enter")
      const drawer = page.getByRole("dialog", { name: "Configuration" })
      await expect(drawer).toBeVisible()
      await expect(toggle).toHaveAttribute("aria-expanded", "true")
      const temperature = drawer.getByRole("spinbutton", { name: "Temperature" })
      await temperature.focus()
      const before = Number(await temperature.inputValue())
      await page.keyboard.press("ArrowUp")
      await expect.poll(async () => Number(await temperature.inputValue())).toBeCloseTo(before + 0.1)
      const changed = await temperature.inputValue()
      await page.keyboard.press("Escape")
      await expect(drawer).not.toBeVisible()
      await expect(toggle).toBeFocused()
      await page.keyboard.press("Space")
      await expect(temperature).toHaveValue(changed)
    })
  }

  test("retains the desktop sidebar preference across reload and a mobile visit", async ({ authedPage: page }) => {
    await page.setViewportSize({ width: 1280, height: 840 })
    await page.goto("/model-playground", { waitUntil: "domcontentloaded" })
    await expect(page.getByRole("heading", { name: "Model Playground" })).toBeVisible({ timeout: 30_000 })
    const toggle = page.getByRole("button", { name: "Model Parameters", exact: true })
    const sidebar = page.getByRole("complementary", { name: "Configuration" })
    await expect(sidebar).toBeVisible()
    await toggle.click()
    await page.reload()
    await expect(toggle).toHaveAttribute("aria-expanded", "false")
    await page.setViewportSize({ width: 390, height: 840 })
    await toggle.click()
    await expect(page.getByRole("dialog", { name: "Configuration" })).toBeVisible()
    await page.setViewportSize({ width: 1280, height: 840 })
    await expect(page.getByRole("dialog", { name: "Configuration" })).toHaveCount(0)
    await expect(sidebar).toHaveCount(0)
    await toggle.click()
    await expect(sidebar).toBeVisible()
    await expect(sidebar.getByRole("spinbutton", { name: "Temperature" })).toHaveCount(1)
  })
})
