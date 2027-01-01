import AxeBuilder from "@axe-core/playwright"
import { expect, seedAuth, test } from "./smoke.setup"

for (const { width, height, theme } of [
  { width: 320, height: 760, theme: "light" },
  { width: 1440, height: 900, theme: "dark" }
]) {
  test("Page Help glossary at " + width + " pixels in " + theme + " mode", async ({ page, diagnostics }, info) => {
    test.setTimeout(100_000)
    await page.setViewportSize({ width, height })
    await page.route("http://127.0.0.1:8000/**", route =>
      route.fulfill({ status: 503, contentType: "application/json", body: '{"detail":"Offline fixture"}' })
    )
    await page.route("**/api/v1/llm/models/metadata**", route =>
      route.fulfill({ json: { models: [] } })
    )
    await page.route("**/api/v1/llm/providers**", route =>
      route.fulfill({ json: { providers: [] } })
    )
    await page.route("**/api/v1/llm/models", route =>
      route.fulfill({ json: [] })
    )
    await seedAuth(page, { allowOffline: true })
    await page.addInitScript((theme) => {
      localStorage.setItem("theme", theme)
      localStorage.setItem("playgroundChatLayoutMode", JSON.stringify("cockpit"))
    }, theme)

    await page.goto("/chat", { waitUntil: "domcontentloaded" })
    await expect(page.getByTestId("chat-input")).toBeVisible({ timeout: 60_000 })
    const trigger = page.getByTestId("playground-shortcuts-help-trigger")
    await expect(trigger).toBeVisible()
    await trigger.click()

    const dialog = page.getByRole("dialog", { name: "Page Help" })
    await expect(dialog.getByRole("region", { name: "Shortcut list" })).toBeVisible()
    const tutorialsLabel = dialog.getByRole("button", { name: /^Tutorials/ })
      .getByText("Tutorials", { exact: true })
    expect(await tutorialsLabel.evaluate(element => {
      const range = document.createRange()
      range.selectNodeContents(element)
      return range.getClientRects().length
    })).toBe(1)
    const button = dialog.getByRole("button", { name: "Glossary" })
    await button.click()
    await expect(button).toHaveAttribute("aria-pressed", "true")
    const glossary = dialog.getByRole("region", { name: "Glossary" })
    await expect(glossary.getByText("Temporary chat", { exact: true })).toBeVisible()
    await expect(glossary.getByText("A chat that stays out of your chat history.")).toBeVisible()
    await page.keyboard.press("Tab")
    await expect(glossary).toBeFocused()
    expect(await dialog.evaluate(element => element.scrollWidth <= element.clientWidth)).toBe(true)
    const axe = await new AxeBuilder({ page }).include('[aria-labelledby="help-modal-title"]').analyze()
    expect(axe.violations).toEqual([])
    await dialog.screenshot({ path: info.outputPath("page-help-glossary.png"), animations: "disabled" })

    await dialog.getByRole("button", { name: /^Tutorials/ }).click()
    await expect(dialog.getByRole("region", { name: "Tutorial list" })).toBeVisible()
    await dialog.getByRole("button", { name: "Shortcuts" }).click()
    await expect(dialog.getByRole("region", { name: "Shortcut list" })).toBeVisible()
    await page.keyboard.press("Escape")
    await expect(dialog).toBeHidden()
    await expect(trigger).toBeFocused()
    expect(diagnostics.pageErrors).toEqual([])
  })
}
