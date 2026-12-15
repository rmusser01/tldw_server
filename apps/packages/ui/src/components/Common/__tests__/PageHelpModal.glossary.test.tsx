import React from "react"
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { MemoryRouter } from "react-router-dom"
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import commonEn from "@/assets/locale/en/common.json"
import { useTutorialStore } from "@/store/tutorials"
import { PageHelpModalHost } from "../PageHelpModalHost"

const flags = vi.hoisted(() => ({ compareEnabled: false }))

vi.mock("@/hooks/useFeatureFlags", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/hooks/useFeatureFlags")>()
  return {
    ...actual,
    useFeatureFlag: (flag: Parameters<typeof actual.useFeatureFlag>[0]) => {
      if (flag === actual.FEATURE_FLAGS.COMPARE_MODE) {
        return [flags.compareEnabled, vi.fn(), true] as const
      }
      return actual.useFeatureFlag(flag)
    }
  }
})

vi.mock("@/tutorials", () => ({
  getTutorialsForRoute: () => []
}))

const translations = createInstance()

beforeAll(async () => {
  await translations.init({
    lng: "en",
    fallbackLng: "en",
    resources: {
      en: { common: commonEn },
      fr: { common: { help: { glossary: "Glossaire" } } }
    }
  })
})

beforeEach(async () => {
  useTutorialStore.getState().closeHelpModal()
  flags.compareEnabled = false
  await translations.changeLanguage("en")
})

async function openHelp(scope: "full" | "sidepanel" = "full") {
  render(
    <MemoryRouter initialEntries={["/chat"]}>
      <I18nextProvider i18n={translations}>
        <PageHelpModalHost scope={scope} />
      </I18nextProvider>
    </MemoryRouter>
  )
  act(() => window.dispatchEvent(new CustomEvent("tldw:open-shortcuts-modal")))
  return screen.findByRole("dialog", { name: "Page Help" })
}

describe("Page Help glossary", () => {
  it.each(["full", "sidepanel"] as const)("makes terms and their definitions keyboard-reachable in the %s dialog", async (scope) => {
    const dialog = await openHelp(scope)
    const help = within(dialog)
    const shortcuts = help.getByRole("region", { name: "Shortcut list" })
    shortcuts.scrollTop = 100

    const glossaryButton = help.getByRole("button", { name: "Glossary" })
    glossaryButton.focus()
    fireEvent.click(glossaryButton)

    const glossary = help.getByRole("region", { name: "Glossary" })
    expect(glossaryButton).toHaveAttribute("aria-pressed", "true")
    expect(glossary.scrollTop).toBe(0)
    expect(within(glossary).getByText("Temporary chat").tagName).toBe("DT")
    expect(within(glossary).getByText("A chat that stays out of your chat history.").tagName).toBe("DD")
    fireEvent.keyDown(dialog, { key: "Tab" })
    expect(glossary).toHaveFocus()

    fireEvent.click(help.getByRole("button", { name: "Shortcuts" }))
    expect(help.getByRole("region", { name: "Shortcut list" })).toBeVisible()
  })

  it("uses translated section labels and English fallback for untranslated terms", async () => {
    await translations.changeLanguage("fr")
    const help = within(await openHelp())

    fireEvent.click(help.getByRole("button", { name: "Glossaire" }))

    expect(within(help.getByRole("region", { name: "Glossaire" })).getByText("Search & Context")).toBeVisible()
  })

  it.each([false, true])("follows the Compare models feature flag when enabled is %s", async (enabled) => {
    flags.compareEnabled = enabled
    const help = within(await openHelp())
    fireEvent.click(help.getByRole("button", { name: "Glossary" }))
    const compareTerm = within(help.getByRole("region", { name: "Glossary" })).queryByText("Compare models")

    expect(Boolean(compareTerm)).toBe(enabled)
  })

  it("describes Compare models as a full-page feature in side-panel Help", async () => {
    flags.compareEnabled = true
    const help = within(await openHelp("sidepanel"))
    fireEvent.click(help.getByRole("button", { name: "Glossary" }))

    const glossary = within(help.getByRole("region", { name: "Glossary" }))
    expect(glossary.getByText(
      "On the full chat page, send the same message to several models and compare their replies."
    )).toBeVisible()
  })
})
