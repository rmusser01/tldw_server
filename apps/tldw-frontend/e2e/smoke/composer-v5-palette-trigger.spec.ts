import { expect, seedAuth, test } from "./smoke.setup"

test("V5 reopens slash commands after Escape without duplicating the slash", async ({ page }) => {
  test.setTimeout(90_000)
  await seedAuth(page, { authMode: "single-user", apiKey: "test-key-not-placeholder", allowOffline: false })
  await page.addInitScript(() => {
    window.localStorage.setItem("assistant_setup_dismissed", "true")
    window.localStorage.setItem("tldw:composerVariant", "v5")
  })
  await page.goto("/__debug__/sidepanel-chat?nextgenComposer=1", { waitUntil: "domcontentloaded" })

  const wrapper = page.locator('[data-testid="nextgen-composer-wrapper"]')
  await expect(wrapper).toBeVisible({ timeout: 30_000 })
  await expect(wrapper.locator("[data-variant='v5']")).toBeVisible()

  const chatInput = wrapper.locator('[data-testid="chat-input"]')
  await expect(chatInput).toBeVisible()
  await expect(chatInput).toHaveValue("")

  const paletteBtn = wrapper.getByRole("button", { name: "Search commands", exact: true })
  await paletteBtn.click()

  await expect(chatInput).toHaveValue("/")

  await expect(chatInput).toHaveAttribute("aria-controls", /composer-suggestions-/)
  await chatInput.press("Escape")
  await expect(chatInput).toHaveValue("/")
  await expect(chatInput).not.toHaveAttribute("aria-controls")

  await paletteBtn.click()
  await expect(chatInput).toHaveValue("/")
  await expect(chatInput).toHaveAttribute("aria-controls", /composer-suggestions-/)
})
