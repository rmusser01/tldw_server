import { expect, test, type Page } from "@playwright/test"

const bypassChatGates = async (page: Page) => {
  await page.route("**/api/v1/llm/models/metadata**", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ models: [] }),
    })
  })
  await page.route("**/api/v1/llm/providers**", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ providers: [] }),
    })
  })

  await page.addInitScript(() => {
    const authConfig = {
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user",
      apiKey: "THIS-IS-A-SECURE-KEY-123-FAKE-KEY",
    }

    window.localStorage.setItem("assistant_setup_dismissed", "true")
    window.localStorage.setItem("__tldw_first_run_complete", "true")
    window.localStorage.setItem("__tldw_test_bypass", "true")
    // lgtm[js/clear-text-storage-of-sensitive-data]: synthetic E2E auth seed only.
    window.localStorage.setItem("tldwConfig", JSON.stringify(authConfig))
    // lgtm[js/clear-text-storage-of-sensitive-data]: test-only legacy auth compatibility key.
    window.localStorage.setItem("apiKey", authConfig.apiKey)
    window.localStorage.setItem("authMode", authConfig.authMode)
  })
}

test("chat explains the interactive answer control", async ({ page }) => {
  test.setTimeout(90_000)

  await bypassChatGates(page)
  await page.goto("/chat", { waitUntil: "domcontentloaded" })

  const tools = page.getByRole("button", { name: "Tools", exact: true })
  await expect(tools).toBeEnabled({ timeout: 30_000 })
  await tools.click()
  const panel = page.getByRole("region", { name: "Composer tools" })
  const interactiveAnswer = panel.getByRole("switch", {
    name: "Interactive answer",
  })
  await expect(interactiveAnswer).toBeVisible({ timeout: 30_000 })
  await expect(interactiveAnswer).toHaveAccessibleDescription(
    "Reply with buttons and forms where useful",
  )
})
