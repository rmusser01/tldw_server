import React, { Suspense } from "react"
import { render, screen, within } from "@testing-library/react"
import { MemoryRouter, Route, Routes } from "react-router-dom"
import { describe, expect, it, vi } from "vitest"

import FamilyGuardrailsPage from "../../../../../tldw-frontend/pages/settings/family-guardrails"
import { getSettingsNavGroups } from "@/components/Layouts/settings-nav"
import { SETTINGS_ROUTE_NAV_ITEMS } from "@/components/Layouts/settings-nav-config"
import type { ServerCapabilities } from "@/services/tldw/server-capabilities"
import { DeferredOptionsRoute } from "../deferred-options-route"
import { FAMILY_WIZARD_SETTINGS_PATH } from "../route-capabilities"

vi.mock("@/routes/settings-route", async (importOriginal) => ({
  ...await importOriginal<typeof import("../settings-route")>(),
  SettingsRoute: ({ children }: { children: React.ReactNode }) => <main>{children}</main>
}))
vi.mock("@/components/Option/Settings/FamilyGuardrailsWizard", () => ({
  FamilyGuardrailsWizard: () => <h1>Family guardrails wizard</h1>
}))

const capabilities = (hasGuardian: boolean) => ({ hasGuardian } as ServerCapabilities)

function extensionPage(hasGuardian: boolean) {
  return (
    <MemoryRouter initialEntries={[FAMILY_WIZARD_SETTINGS_PATH]}>
      <Routes>
        <Route path="/settings" element={<h1>Settings</h1>} />
        <Route path="*" element={
          <DeferredOptionsRoute
            attemptedRoute={FAMILY_WIZARD_SETTINGS_PATH}
            capabilities={capabilities(hasGuardian)}
            capabilitiesLoading={false}
            label="Loading"
            description="Loading settings"
          />
        } />
      </Routes>
    </MemoryRouter>
  )
}

describe("family guardrails in the shipping clients", () => {
  it.each([
    { name: "Next settings page", page: () => <FamilyGuardrailsPage /> },
    { name: "extension settings route", page: () => extensionPage(true) }
  ])("renders the wizard inside the settings layout for the $name", async ({ page }) => {
    render(<Suspense fallback={null}>{page()}</Suspense>)
    expect(within(await screen.findByRole("main")).getByRole(
      "heading", { name: "Family guardrails wizard" }
    )).toBeVisible()
  })

  it("redirects the extension entry to Settings when Guardian is unavailable", async () => {
    render(<Suspense fallback={null}>{extensionPage(false)}</Suspense>)
    expect(await screen.findByRole("heading", { name: "Settings" })).toBeVisible()
    expect(screen.queryByRole("heading", { name: "Family guardrails wizard" })).toBeNull()
  })

  it("places the labeled wizard in the active Data and administration navigation", () => {
    expect(SETTINGS_ROUTE_NAV_ITEMS.find(item => item.path === FAMILY_WIZARD_SETTINGS_PATH))
      .toMatchObject({ group: "dataAdmin", order: 7, labelToken: "settings:familyGuardrailsWizardNav" })
    const groups = getSettingsNavGroups(capabilities(true))
    expect(groups.find(group => group.key === "dataAdmin")?.items).toContainEqual(
      expect.objectContaining({ to: FAMILY_WIZARD_SETTINGS_PATH, labelToken: "settings:familyGuardrailsWizardNav" })
    )
    const unavailable = getSettingsNavGroups(capabilities(false))
    expect(unavailable.flatMap(group => group.items).some(item => item.to === FAMILY_WIZARD_SETTINGS_PATH)).toBe(false)
  })
})
