import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { AudioProviderNotice } from "../AudioProviderNotice"

const mocks = vi.hoisted(() => ({
  state: "unknown",
  voicesAvailable: true as boolean | null,
  voicesLoading: false,
  ttsHealthLoading: false,
  navigate: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))
vi.mock("react-router-dom", () => ({ useNavigate: () => mocks.navigate }))
vi.mock("@/hooks/useTldwAudioStatus", () => ({
  useTldwAudioStatus: () => ({
    ttsHealthState: mocks.state,
    ttsHealthLoading: mocks.ttsHealthLoading,
    voicesAvailable: mocks.voicesAvailable,
    voicesLoading: mocks.voicesLoading
  })
}))

describe("AudioProviderNotice", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.state = "healthy"
    mocks.voicesAvailable = true
    mocks.voicesLoading = false
    mocks.ttsHealthLoading = false
  })

  it("stays quiet when speech is healthy and voices are available", () => {
    mocks.state = "healthy"
    const { container } = render(<AudioProviderNotice />)
    expect(container).toBeEmptyDOMElement()
  })

  it("surfaces a non-blocking info notice when speech status is unknown", () => {
    mocks.state = "unknown"
    render(<AudioProviderNotice />)
    expect(screen.getByText("Speech provider status could not be verified")).toBeInTheDocument()
    expect(screen.getByText(/Written briefings are not affected/)).toBeInTheDocument()
  })

  it("warns when speech is reachable but zero voices are available", () => {
    mocks.state = "healthy"
    mocks.voicesAvailable = false
    render(<AudioProviderNotice />)
    expect(screen.getByText("No speech voices available")).toBeInTheDocument()
  })

  it.each(["unavailable", "unhealthy"])("says what will fail and where to fix it when speech is %s", (state) => {
    mocks.state = state
    render(<AudioProviderNotice />)

    expect(screen.getByText("No speech provider is ready")).toBeInTheDocument()
    expect(screen.getByText(/Written briefings are not affected/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Open speech settings" }))
    expect(mocks.navigate).toHaveBeenCalledWith("/settings/speech")
  })

  it("opens speech settings in a new tab using a HashRouter-safe URL when preserveContext is enabled", () => {
    mocks.state = "unavailable"
    render(<AudioProviderNotice preserveContext />)

    const link = screen.getByRole("link", { name: "Open speech settings" })
    expect(link).toHaveAttribute("href", "#/settings/speech")
    expect(link).toHaveAttribute("target", "_blank")
    expect(mocks.navigate).not.toHaveBeenCalled()
  })
})
