import { expect, seedAuth, test } from "./smoke/smoke.setup"

test("the legacy Agent Chat URL and page navigator open server-backed agent sessions", async ({ page }) => {
  test.setTimeout(120_000)
  await seedAuth(page)
  await page.goto("/chat/agent", { waitUntil: "domcontentloaded" })
  await expect(page.getByRole("heading", { name: "Agent Chat" })).toBeVisible()
  const playground = page.getByRole("link", { name: "Open ACP Playground" })
  await expect(playground).toHaveAttribute("href", "/acp-playground")
  await expect(page.getByText("tldw-agent not installed")).toHaveCount(0)
  await playground.click()
  await expect(page).toHaveURL(/\/acp-playground\/?$/)

  await page.goBack()
  await expect(playground).toBeVisible()
  await page.getByRole("button", { name: "Show pages" }).click()
  const pages = page.getByRole("dialog", { name: "Pages" })
  await pages.getByRole("button", { name: "Automation & Agents" }).click()
  await pages.getByRole("option", { name: /ACP Playground/ }).click()
  await expect(page).toHaveURL(/\/acp-playground\/?$/)
})
