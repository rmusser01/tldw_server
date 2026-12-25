import { fireEvent, render, screen } from "@testing-library/react"
import { ConfigProvider } from "antd"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { beforeEach, describe, expect, it, vi } from "vitest"

import commonEn from "@/assets/locale/en/common.json"
import settingsEn from "@/assets/locale/en/settings.json"
import ICUWithInterpolation from "@/i18n/icu-format"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { ProviderKeysSettings } from "../ProviderKeysSettings"

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { listUserProviderKeys: vi.fn() }
}))

const renderSettings = async () => {
  const i18n = createInstance()
  await i18n.use(ICUWithInterpolation).init({
    lng: "en",
    fallbackLng: false,
    ns: ["settings", "common"],
    defaultNS: "settings",
    resources: { en: { common: commonEn, settings: settingsEn } },
    interpolation: { escapeValue: false }
  })
  // virtual={false}: antd's virtual list renders only the first options in jsdom, so a missing late option proves nothing.
  return render(
    <ConfigProvider virtual={false}>
      <I18nextProvider i18n={i18n}>
        <ProviderKeysSettings />
      </I18nextProvider>
    </ConfigProvider>
  )
}

// No embeddings code uses a Voyage key: the server refuses voyage with 400 (TASK-13950.28),
// so the picker stops offering it (owner decision, TASK-13950.228). A stored key stays manageable.
describe("ProviderKeysSettings provider picker", () => {
  beforeEach(() => {
    vi.mocked(tldwClient.listUserProviderKeys).mockReset()
    vi.mocked(tldwClient.listUserProviderKeys).mockResolvedValue({
      items: [
        {
          provider: "voyage",
          has_key: true,
          source: "user",
          key_hint: "9876",
          auth_source: "api_key",
          last_used_at: null
        }
      ]
    })
  })

  it("lists a stored voyage key with its remove button", async () => {
    await renderSettings()
    const cell = await screen.findByText("voyage")
    const row = cell.closest("tr")
    expect(row).not.toBeNull()
    expect(row?.querySelector("button")).not.toBeNull()
    expect(screen.getByText("...9876")).toBeInTheDocument()
  })

  it("does not offer voyage when adding a key", async () => {
    await renderSettings()
    await screen.findByText("...9876")
    fireEvent.click(screen.getByRole("button", { name: "Add Provider Key" }))
    fireEvent.mouseDown(screen.getByRole("combobox"))
    expect(await screen.findByRole("option", { name: "openai" })).toBeInTheDocument()
    // not vacuous: the last options of the list are rendered too
    expect(screen.getByRole("option", { name: "custom-openai-api-2" })).toBeInTheDocument()
    expect(screen.queryByRole("option", { name: "voyage" })).toBeNull()
  })
})
