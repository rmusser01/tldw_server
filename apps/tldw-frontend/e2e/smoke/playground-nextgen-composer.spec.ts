import { expect, test, type Page } from "@playwright/test"
import { seedAuth } from "./smoke.setup"

/**
 * Smoke test for the Primer composer wire-up in Playground (`/chat`).
 *
 *   - Without the flag, the new composer is NOT mounted (legacy path)
 *   - With `?nextgenComposer=1`, <ChatComposer> wraps the real
 *     `ComposerTextarea` + `ComposerToolbar` (legacy goes away)
 *   - The active variant's `data-variant` marker is present
 *   - Typing into the chat input still updates the form state
 *   - Variant preference from localStorage drives which variant renders
 */

const bypassOnboarding = async (page: Page) => {
  await page.addInitScript(() => {
    try {
      window.localStorage.setItem("assistant_setup_dismissed", "true")
    } catch {
      /* ignore */
    }
  })
}

/**
 * `/chat` is gated behind a 15-second `ServerReadinessGate` health check.
 * Without a real backend, the gate eventually falls through on timeout
 * and renders Playground. Wait long enough to clear the gate before
 * asserting on Playground content.
 */
const waitForPlaygroundChrome = async (page: Page) => {
  // After the gate falls through, Playground mounts. The form area
  // (where our wrapper sits) appears soon after.
  await page.waitForSelector("body", { state: "attached" })
  await page.waitForLoadState("networkidle", { timeout: 30_000 }).catch(() => {})
}

test.describe("playground · nextgen composer wire-up", () => {
  test("flag OFF: no nextgen composer rendered", async ({ page }) => {
    test.setTimeout(90_000)

    await bypassOnboarding(page)
    await page.goto("/chat")
    await waitForPlaygroundChrome(page)
    await expect(
      page.locator('[data-testid="nextgen-composer-wrapper"]')
    ).toHaveCount(0)
  })

  test("flag ON: nextgen composer mounts with chosen variant", async ({
    page,
  }) => {
    test.setTimeout(90_000)
    await bypassOnboarding(page)
    await page.goto("/chat?nextgenComposer=1")
    await waitForPlaygroundChrome(page)

    const wrapper = page.locator('[data-testid="nextgen-composer-wrapper"]')
    await expect(wrapper).toBeVisible({ timeout: 30_000 })
    await expect(wrapper.locator("[data-variant='v1']")).toBeVisible()
  })

  test("flag ON: variant preference (v3) drives rendering", async ({ page }) => {
    test.setTimeout(90_000)
    await bypassOnboarding(page)
    await page.addInitScript(() => {
      try {
        window.localStorage.setItem("tldw:composerVariant", "v3")
      } catch {
        /* ignore */
      }
    })
    await page.goto("/chat?nextgenComposer=1")
    await waitForPlaygroundChrome(page)

    const wrapper = page.locator('[data-testid="nextgen-composer-wrapper"]')
    await expect(wrapper).toBeVisible({ timeout: 30_000 })
    await expect(wrapper.locator("[data-variant='v3']")).toBeVisible()
  })

  test("V5 slash suggestions preserve an existing draft until a command is chosen", async ({ page }) => {
    test.setTimeout(90_000)
    await seedAuth(page, { authMode: "single-user", allowOffline: true })
    await bypassOnboarding(page)
    await page.addInitScript(() => localStorage.setItem("tldw:composerVariant", "v5"))
    await page.goto("/chat?nextgenComposer=1")
    const composer = page.getByTestId("nextgen-composer-wrapper").locator("[data-variant='v5']")
    const input = composer.getByTestId("chat-input")
    await expect(input).toBeVisible({ timeout: 45_000 })
    const draft = "Keep both lines\nand this slash/"
    await input.fill(draft)
    const button = composer.getByRole("button", { name: "Open command palette", exact: true })
    await button.press("Enter")
    const list = composer.getByRole("listbox", { name: "Commands" })
    await expect(list).toBeVisible()
    await expect(input).toBeFocused()
    await expect(input).toHaveValue(draft)
    await input.press("Escape")
    await expect(list).toBeHidden()
    await expect(input).toHaveValue(draft)
    await button.click()
    await list.getByRole("option", { name: /\/new\b/ }).click()
    await expect(input).toHaveValue(`/new ${draft}`)
    await expect(input).toBeFocused()
  })

  test("typing in nextgen composer updates the textarea value", async ({ page }) => {
    test.setTimeout(90_000)
    await bypassOnboarding(page)
    await page.goto("/chat?nextgenComposer=1")
    await waitForPlaygroundChrome(page)

    const wrapper = page.locator('[data-testid="nextgen-composer-wrapper"]')
    await expect(wrapper).toBeVisible({ timeout: 30_000 })

    // Real ComposerTextarea now lives inside the wrapper via the textareaSlot
    const chatInput = wrapper.locator('[data-testid="chat-input"]')
    await expect(chatInput).toBeVisible()
    await chatInput.fill("hello from nextgen")
    await expect(chatInput).toHaveValue("hello from nextgen")
  })
})
