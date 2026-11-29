import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { createInstance } from "i18next"
import { I18nextProvider } from "react-i18next"
import { expect, it, vi } from "vitest"

import common from "@/assets/locale/en/common.json"
import option from "@/assets/locale/en/option.json"
import settings from "@/assets/locale/en/settings.json"
import ICUWithInterpolation from "@/i18n/icu-format"
import { DataManagementSettings, SystemSettings } from "../system-settings"
import * as backup from "@/libs/export-import"

vi.mock("@/context/FontSizeProvider", () => ({
  useFontSize: () => ({ increase: vi.fn(), decrease: vi.fn(), scale: 1 })
}))
vi.mock("@/hooks/chat/useClearChat", () => ({ useClearChat: () => vi.fn() }))
vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({ error: vi.fn() })
}))
vi.mock("@/hooks/useSetting", () => ({
  useSetting: (setting: { defaultValue: unknown }) => [
    setting.defaultValue,
    vi.fn()
  ]
}))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, fallback: unknown) => [fallback, vi.fn()]
}))

async function englishSettings() {
  const i18n = createInstance()
  await i18n.use(ICUWithInterpolation).init({
    lng: "en",
    fallbackLng: false,
    ns: ["common", "option", "settings"],
    defaultNS: "settings",
    resources: { en: { common, option, settings } },
    interpolation: { escapeValue: false }
  })
  return i18n
}

it("labels background upload with only the System route's loaded English resources", async () => {
  const i18n = await englishSettings()
  render(
    <I18nextProvider i18n={i18n}>
      <SystemSettings />
    </I18nextProvider>
  )
  expect(
    screen.getByLabelText("Upload image", { selector: "input[type=file]" })
  ).toBeInTheDocument()
  expect(screen.queryByText("form.uploadFile.label")).not.toBeInTheDocument()
})

it("shows a failed backup and allows another Export Data action", async () => {
  const save = vi.spyOn(backup, "exportPageAssistData")
    .mockRejectedValueOnce(new Error("Messages unavailable")).mockResolvedValueOnce(undefined)
  const queryClient = new QueryClient()
  try {
    render(
      <QueryClientProvider client={queryClient}>
        <I18nextProvider i18n={await englishSettings()}><DataManagementSettings /></I18nextProvider>
      </QueryClientProvider>
    )
    const button = screen.getByRole("button", { name: "Export Data" })
    fireEvent.click(button)
    expect(await screen.findByRole("alert")).toHaveTextContent("Export Data")
    fireEvent.click(button)
    await waitFor(() => expect(save).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull())
  } finally {
    save.mockRestore()
  }
})
