import { expect, type Locator, type Page } from "@playwright/test"

import { COMPANION_HOME_PARITY_CARD_ROWS } from "./companion-home.fixtures"

export type CompanionHomeParityPlatform = "web" | "extension"

export interface CompanionHomeParityContext {
  platform: CompanionHomeParityPlatform
  page: Page
  optionsUrl?: string
}

const WEB_CONTROL_CENTER_ZONES = [
  { id: "action-center", title: "Action Center" },
  { id: "companions", title: "Companions" },
  { id: "continue-working", title: "Continue Working" },
  { id: "workspace-hub", title: "Workspace Hub" },
  { id: "system-health", title: "System Health" }
] as const

export class CompanionHomeParityPage {
  readonly page: Page
  readonly shell: Locator
  readonly pageRoot: Locator
  readonly customizeHomeButton: Locator
  readonly refreshButton: Locator

  constructor(page: Page) {
    this.page = page
    this.shell = page.getByTestId("companion-home-shell")
    this.pageRoot = page.getByTestId("companion-home-page")
    this.customizeHomeButton = page.getByRole("button", { name: "Customize Home" })
    this.refreshButton = page.getByRole("button", { name: "Refresh" })
  }

  async goto(platform: CompanionHomeParityPlatform, optionsUrl?: string): Promise<void> {
    if (platform === "extension") {
      if (!optionsUrl) {
        throw new Error("optionsUrl is required for extension parity navigation")
      }
      await this.page.goto(`${optionsUrl}#/`, {
        waitUntil: "domcontentloaded"
      })
      return
    }

    await this.page.goto("/", {
      waitUntil: "domcontentloaded"
    })
  }

  async waitForReady(): Promise<void> {
    await expect(this.shell).toBeVisible({ timeout: 30_000 })
    await expect(this.pageRoot).toBeVisible({ timeout: 30_000 })
    await expect(this.customizeHomeButton).toBeVisible({ timeout: 30_000 })
    await expect(this.refreshButton).toBeVisible({ timeout: 30_000 })
  }

  async assertDashboardVisible(): Promise<void> {
    await expect(this.page.getByRole("heading", { level: 1, name: "Home" })).toBeVisible()
    await expect(this.page.getByRole("heading", { name: "Action Center" })).toBeVisible()
    await expect(this.page.getByRole("heading", { name: "Continue Working" })).toBeVisible()
    await expect(this.page.getByRole("heading", { name: "Companions" })).toBeVisible()
    await expect(this.page.getByRole("heading", { name: "Workspace Hub" })).toBeVisible()
    await expect(this.page.getByRole("heading", { name: "System Health" })).toBeVisible()
  }

  async assertSummaryCounts(): Promise<void> {
    await expect(this.page.getByTestId("home-action-center-count")).toBeVisible()
    await expect(this.page.getByTestId("home-status-summary")).toBeVisible()
  }

  async assertFixtureContent(): Promise<void> {
    await expect(this.page.getByText("Inbox capture").first()).toBeVisible()
    await expect(this.page.getByText("Queue article").first()).toBeVisible()
    await expect(this.page.getByText("Draft outline").first()).toBeVisible()
  }

  async openCustomizeDrawer(): Promise<void> {
    await this.customizeHomeButton.click()
    await expect(this.page.getByRole("dialog", { name: "Customize Home" })).toBeVisible()
  }

  async assertCustomizeDrawerVisible(platform: CompanionHomeParityPlatform = "web"): Promise<void> {
    const dialog = this.page.getByRole("dialog", { name: "Customize Home" })
    await expect(dialog).toBeVisible()
    const rows =
      platform === "web" ? WEB_CONTROL_CENTER_ZONES : COMPANION_HOME_PARITY_CARD_ROWS
    for (const card of rows) {
      const row = this.page.getByTestId(`companion-home-layout-row-${card.id}`)
      await expect(row).toBeVisible()
      await expect(row.getByText(card.title, { exact: true })).toBeVisible()
    }
  }

  async closeCustomizeDrawer(): Promise<void> {
    const dialog = this.page.getByRole("dialog", { name: "Customize Home" })
    await dialog.getByRole("button", { name: "Close", exact: true }).click()
    await expect(dialog).toHaveCount(0)
  }
}
