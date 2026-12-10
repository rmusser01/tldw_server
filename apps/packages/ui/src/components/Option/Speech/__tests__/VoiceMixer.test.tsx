// @vitest-environment jsdom

import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"

import type { TldwTtsVoiceInfo } from "@/services/tldw/audio-providers"
import { VoiceMixer } from "../VoiceMixer"

const mocks = vi.hoisted(() => ({
  synthesizeSpeechDetailed: vi.fn(),
  createAudioPreset: vi.fn(),
  updateAudioPreset: vi.fn(),
  deleteAudioPreset: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string) => fallback ?? key
  })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    synthesizeSpeechDetailed: (...a: unknown[]) => mocks.synthesizeSpeechDetailed(...a),
    createAudioPreset: (...a: unknown[]) => mocks.createAudioPreset(...a),
    updateAudioPreset: (...a: unknown[]) => mocks.updateAudioPreset(...a),
    deleteAudioPreset: (...a: unknown[]) => mocks.deleteAudioPreset(...a)
  }
}))

const voices: TldwTtsVoiceInfo[] = [
  { id: "af_nicole", name: "Nicole" },
  { id: "af_aoede", name: "Aoede" },
  { id: "bm_lewis", name: "Lewis" },
  { id: "af_bella", name: "Bella" },
  { id: "af_heart", name: "Heart" },
  { id: "am_adam", name: "Adam" },
  {
    id: "mix:starter-grace",
    name: "Grace · starter",
    kind: "mix",
    starter: true,
    recipe: "af_nicole+af_aoede(0.2)",
    speed: 0.9
  },
  { id: "mix:p1", name: "Mine", kind: "mix", starter: false, recipe: "bm_lewis", speed: 1 }
]

const renderMixer = (onUseVoice = vi.fn()) => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const view = render(
    <QueryClientProvider client={client}>
      <VoiceMixer model="kokoro" voices={voices} onUseVoice={onUseVoice} />
    </QueryClientProvider>
  )
  return { ...view, onUseVoice }
}

describe("VoiceMixer", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.synthesizeSpeechDetailed.mockResolvedValue({ buffer: new ArrayBuffer(4) })
    mocks.createAudioPreset.mockResolvedValue({})
    mocks.deleteAudioPreset.mockResolvedValue({})
    URL.createObjectURL = vi.fn(() => "blob:preview")
    URL.revokeObjectURL = vi.fn()
  })

  it("preview sends the recipe, not a mix id", async () => {
    const user = userEvent.setup()
    renderMixer()
    await user.click(screen.getByRole("button", { name: "Duplicate Grace · starter" }))
    await user.click(screen.getByRole("button", { name: "Preview" }))
    await waitFor(() =>
      expect(mocks.synthesizeSpeechDetailed).toHaveBeenCalledWith(
        expect.any(String),
        expect.objectContaining({ voice: "af_nicole+af_aoede(0.2)", speed: 0.9 })
      )
    )
  })

  it("save creates a voice_mix preset and invalidates voice lists", async () => {
    const user = userEvent.setup()
    const spy = vi.spyOn(QueryClient.prototype, "invalidateQueries")
    renderMixer()
    await user.click(screen.getByRole("button", { name: "Duplicate Grace · starter" }))
    const name = screen.getByRole("textbox", { name: "Mix name" })
    await user.clear(name)
    await user.type(name, "My blend")
    await user.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() =>
      expect(mocks.createAudioPreset).toHaveBeenCalledWith(
        expect.objectContaining({
          kind: "voice_mix",
          config: expect.objectContaining({ provider: "kokoro" })
        })
      )
    )
    await waitFor(() => expect(spy).toHaveBeenCalled())
  })

  it("add voice is disabled at five voices", async () => {
    const user = userEvent.setup()
    renderMixer()
    await user.click(screen.getByRole("button", { name: "Duplicate Grace · starter" }))
    const select = screen.getByRole("combobox", { name: "Add voice" })
    expect(select).not.toBeDisabled()
    for (const label of ["Lewis", "Bella", "Heart"]) {
      await user.click(select)
      await user.click(await screen.findByText(label))
    }
    expect(screen.getByRole("combobox", { name: "Add voice" })).toBeDisabled()
  })

  it("use calls onUseVoice with the mix id", async () => {
    const user = userEvent.setup()
    const { onUseVoice } = renderMixer()
    await user.click(screen.getByRole("button", { name: "Use Grace · starter" }))
    expect(onUseVoice).toHaveBeenCalledWith("mix:starter-grace")
  })

  it("delete warns that screens may switch voice", async () => {
    const user = userEvent.setup()
    renderMixer()
    await user.click(screen.getByRole("button", { name: "Delete Mine" }))
    expect(await screen.findByText(/may switch to another voice/)).toBeTruthy()
    await user.click(screen.getByRole("button", { name: "Delete" , hidden: false }))
    await waitFor(() => expect(mocks.deleteAudioPreset).toHaveBeenCalledWith("p1"))
  })
})
