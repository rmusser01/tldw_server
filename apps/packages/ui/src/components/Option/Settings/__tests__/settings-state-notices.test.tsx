import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { SplashSettings } from "../splash"
import { SSTSettings } from "../SSTSettings"

const { getTranscriptionModels } = vi.hoisted(() => ({
  getTranscriptionModels: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string }) =>
      typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
  })
}))

vi.mock("@/hooks/useSetting", () => ({
  useSetting: <T,>(setting: { defaultValue: T }) =>
    React.useState(setting.defaultValue)
}))

vi.mock("@/components/Common/SplashScreen", () => ({
  SplashOverlay: () => null
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: <T,>(_key: string, initial: T) => React.useState(initial)
}))

vi.mock("@/hooks/useAudioSourceCatalog", () => ({
  useAudioSourceCatalog: () => ({ devices: [] })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { getTranscriptionModels }
}))

describe("Settings product-state notices", () => {
  it("warns with the shared Alert only when every splash card is disabled", () => {
    render(<SplashSettings />)
    const preview = screen.getByRole("button", { name: "Preview random enabled" })
    expect(preview).toBeEnabled()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Disable all" }))

    const warning = screen.getByRole("alert")
    expect(warning).toHaveAttribute("data-ds-component", "Alert")
    expect(warning).toHaveTextContent("No splash cards are enabled.")
    expect(preview).toBeDisabled()

    fireEvent.click(screen.getByRole("button", { name: "Enable all" }))
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(preview).toBeEnabled()
  })

  it("shows the shared STT notice after an empty model response, not while loading", async () => {
    let resolveModels!: (models: { all_models: string[] }) => void
    getTranscriptionModels.mockReturnValueOnce(new Promise((resolve) => {
      resolveModels = resolve
    }))
    render(<SSTSettings />)
    expect(screen.queryByText(/No STT models available/)).not.toBeInTheDocument()

    await act(async () => resolveModels({ all_models: [] }))

    const notice = screen.getByRole("status")
    expect(notice).toHaveAttribute("data-ds-component", "Alert")
    expect(notice).toHaveTextContent("No STT models available on your server.")
  })
})
