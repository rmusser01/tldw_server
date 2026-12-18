import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { AudioProviderNotice } from "../AudioProviderNotice"

const mocks = vi.hoisted(() => ({ state: "unknown", navigate: vi.fn() }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))
vi.mock("react-router-dom", () => ({ useNavigate: () => mocks.navigate }))
vi.mock("@/hooks/useTldwAudioStatus", () => ({
  useTldwAudioStatus: () => ({ ttsHealthState: mocks.state })
}))

describe("AudioProviderNotice", () => {
  beforeEach(() => vi.clearAllMocks())

  it.each(["unknown", "healthy"])("stays quiet when speech is %s", (state) => {
    mocks.state = state
    const { container } = render(<AudioProviderNotice />)
    expect(container).toBeEmptyDOMElement()
  })

  it.each(["unavailable", "unhealthy"])("says what will fail and where to fix it when speech is %s", (state) => {
    mocks.state = state
    render(<AudioProviderNotice />)

    expect(screen.getByText("No speech provider is ready")).toBeInTheDocument()
    expect(screen.getByText(/Written briefings are not affected/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Open speech settings" }))
    expect(mocks.navigate).toHaveBeenCalledWith("/settings/speech")
  })

  it("opens speech settings in a new tab when preserveContext is enabled", () => {
    mocks.state = "unavailable"
    render(<AudioProviderNotice preserveContext />)

    const link = screen.getByRole("link", { name: "Open speech settings" })
    expect(link).toHaveAttribute("href", "/settings/speech")
    expect(link).toHaveAttribute("target", "_blank")
    expect(mocks.navigate).not.toHaveBeenCalled()
  })
})
