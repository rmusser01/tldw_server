import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  fetch: vi.fn(),
  probe: vi.fn()
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { fetchWithAuth: mocks.fetch }
}))
vi.mock("../../Common/PersonaBuddy/personaVideoPlayback", () => ({
  probePersonaVideoAlpha: mocks.probe
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_: string, options: { defaultValue: string }) => options.defaultValue
  })
}))

import { PersonaVideoPreview } from "../PersonaVideoPreview"

const png = Uint8Array.of(0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a).buffer
const webm = Uint8Array.of(0x1a, 0x45, 0xdf, 0xa3).buffer
const abortSignals = () => mocks.fetch.mock.calls.map(([, init]) => init.signal as AbortSignal)

beforeEach(() => {
  mocks.probe.mockReset().mockResolvedValue(true)
  mocks.fetch.mockReset().mockImplementation(async (path: string) => ({
    ok: true,
    data: path.endsWith("/clip") ? webm : png
  }))
  let counter = 0
  vi.spyOn(URL, "createObjectURL").mockImplementation(() => "blob:asset-" + (++counter))
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined)
})

afterEach(() => vi.restoreAllMocks())

describe("Persona video preview", () => {
  it("loads both stills through bounded authenticated requests and waits for each to load", async () => {
    const onStillsReady = vi.fn()
    render(<PersonaVideoPreview personaId="persona / 1" jobId={7} onStillsReady={onStillsReady} />)
    const before = await screen.findByRole("img", { name: "Before background removal" })
    const after = await screen.findByRole("img", { name: "After background removal" })

    const path = "/api/v1/persona/profiles/persona%20%2F%201/visual-conversions/jobs/7/assets/"
    expect(mocks.fetch).toHaveBeenCalledTimes(2)
    expect(mocks.fetch).toHaveBeenCalledWith(path + "before", expect.objectContaining({
      responseType: "arrayBuffer",
      maxResponseBytes: 16 * 1024 * 1024,
      signal: expect.any(AbortSignal)
    }))
    expect(mocks.fetch).toHaveBeenCalledWith(path + "after", expect.anything())
    expect(before).toHaveAttribute("src", expect.stringMatching(/^blob:/))
    fireEvent.load(before)
    expect(onStillsReady).not.toHaveBeenCalled()
    fireEvent.load(after)
    expect(onStillsReady).toHaveBeenCalledWith(7)
  })

  it("loads video on request and releases preview URLs on replacement", async () => {
    const { rerender, unmount } =
      render(<PersonaVideoPreview personaId="persona" jobId={7} onStillsReady={vi.fn()} />)
    const after = await screen.findByRole("img", { name: "After background removal" })
    fireEvent.load(after)
    fireEvent.click(screen.getByRole("button", { name: "Play motion preview" }))
    await waitFor(() => expect(screen.getByLabelText("Transparent motion preview"))
      .toHaveAttribute("src", "blob:asset-3"))
    expect(mocks.fetch).toHaveBeenCalledWith(
      "/api/v1/persona/profiles/persona/visual-conversions/jobs/7/assets/clip",
      expect.objectContaining({ maxResponseBytes: 64 * 1024 * 1024 })
    )

    const oldSignals = abortSignals()
    rerender(<PersonaVideoPreview personaId="persona" jobId={8} onStillsReady={vi.fn()} />)
    await waitFor(() => expect(screen.getByRole("img", { name: "After background removal" }))
      .toHaveAttribute("src", "blob:asset-5"))
    expect(oldSignals.every((signal) => signal.aborted)).toBe(true)
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:asset-1")
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:asset-2")
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:asset-3")
    unmount()
    expect(URL.revokeObjectURL).toHaveBeenCalledTimes(5)
  })

  it("keeps the stills available when the browser cannot decode alpha", async () => {
    mocks.probe.mockResolvedValue(false)
    render(<PersonaVideoPreview personaId="persona" jobId={7} onStillsReady={vi.fn()} />)
    fireEvent.load(await screen.findByRole("img", { name: "After background removal" }))
    fireEvent.click(screen.getByRole("button", { name: "Play motion preview" }))
    expect(await screen.findByText("This browser cannot show transparent motion. Use the stills to review the result."))
      .toBeInTheDocument()
    expect(mocks.fetch).toHaveBeenCalledTimes(2)
  })
})
