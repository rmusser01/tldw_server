import { useState } from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { TtsVoiceTab } from "../TtsVoiceTab"
import { TtsOutputTab } from "../TtsOutputTab"
import { TtsAdvancedTab } from "../TtsAdvancedTab"
import { tldwClient } from "@/services/tldw/TldwApiClient"

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { synthesizeSpeechDetailed: vi.fn().mockRejectedValue(new Error("fixture audio unavailable")) }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string) => fallback || key
  })
}))

describe("TtsVoiceTab", () => {
  it("sends the manually entered voice to the selected gateway unchanged", async () => {
    function Harness() {
      const [voice, setVoice] = useState("Guide")
      return <TtsVoiceTab provider="tldw" backend="openrouter" model="Vendor/Exact" voice={voice} previewFormat="wav"
        allowsManualVoice onVoiceChange={setVoice} onProviderChange={vi.fn()} onModelChange={vi.fn()}
        modelOptions={[]} voiceOptions={[{ label: "Guide", value: "Guide" }]} focusField={null} onFocusHandled={vi.fn()} />
    }
    render(<Harness />)
    fireEvent.click(screen.getByRole("button", { name: "Enter a voice ID" }))
    fireEvent.change(screen.getByRole("textbox", { name: "Voice" }), { target: { value: "Exact/VOICE" } })
    fireEvent.click(screen.getByRole("button", { name: "Preview voice" }))
    await waitFor(() => expect(tldwClient.synthesizeSpeechDetailed).toHaveBeenCalledWith(
      expect.any(String), expect.objectContaining({ backend: "openrouter", model: "Vendor/Exact", voice: "Exact/VOICE", responseFormat: "wav" })
    ))
  })
  it("forwards unavailable-provider guidance to preview", () => {
    render(<TtsVoiceTab provider="tldw" model="kitten" voice="Bella" previewDisabledReason="Configure a provider in Speech Settings." onProviderChange={vi.fn()} onModelChange={vi.fn()} onVoiceChange={vi.fn()} modelOptions={[]} voiceOptions={[]} focusField={null} onFocusHandled={vi.fn()} />)
    expect(screen.getByRole("button", { name: "Preview voice" })).toBeDisabled()
  })

  it("renders provider, model, and voice selectors", () => {
    render(
      <TtsVoiceTab
        provider="tldw"
        model="kokoro"
        voice="af_heart"
        onProviderChange={vi.fn()}
        onModelChange={vi.fn()}
        onVoiceChange={vi.fn()}
        modelOptions={[{ label: "kokoro", value: "kokoro" }]}
        voiceOptions={[{ label: "af_heart", value: "af_heart" }]}
        focusField={null}
        onFocusHandled={vi.fn()}
      />
    )
    expect(screen.getByText("Provider")).toBeInTheDocument()
    expect(screen.getByText("Model")).toBeInTheDocument()
    expect(screen.getByText("Voice")).toBeInTheDocument()
  })

  it("shows Mix a voice only when handler given", () => {
    const base = {
      provider: "tldw",
      model: "kokoro",
      voice: "af_heart",
      onProviderChange: vi.fn(),
      onModelChange: vi.fn(),
      onVoiceChange: vi.fn(),
      modelOptions: [],
      voiceOptions: [],
      focusField: null,
      onFocusHandled: vi.fn()
    }
    const { unmount } = render(<TtsVoiceTab {...base} />)
    expect(screen.queryByRole("button", { name: "Mix a voice" })).toBeNull()
    unmount()
    const onOpen = vi.fn()
    render(<TtsVoiceTab {...base} onOpenVoiceMixer={onOpen} />)
    fireEvent.click(screen.getByRole("button", { name: "Mix a voice" }))
    expect(onOpen).toHaveBeenCalledTimes(1)
  })
})

describe("TtsOutputTab", () => {
  it("renders format, speed, and splitting controls", () => {
    render(
      <TtsOutputTab
        format="mp3"
        synthesisSpeed={1}
        playbackSpeed={1}
        responseSplitting="punctuation"
        streaming={false}
        canStream={true}
        streamFormatSupported={true}
        onFormatChange={vi.fn()}
        onSynthesisSpeedChange={vi.fn()}
        onPlaybackSpeedChange={vi.fn()}
        onResponseSplittingChange={vi.fn()}
        onStreamingChange={vi.fn()}
        formatOptions={[{ label: "mp3", value: "mp3" }]}
        normalize={true}
        onNormalizeChange={vi.fn()}
        normalizeUnits={false}
        onNormalizeUnitsChange={vi.fn()}
        normalizeUrls={true}
        onNormalizeUrlsChange={vi.fn()}
        normalizeEmails={true}
        onNormalizeEmailsChange={vi.fn()}
        normalizePhones={true}
        onNormalizePhonesChange={vi.fn()}
        normalizePlurals={true}
        onNormalizePluralsChange={vi.fn()}
        focusField={null}
        onFocusHandled={vi.fn()}
      />
    )
    expect(screen.getByText("Format")).toBeInTheDocument()
    expect(screen.getByText("Synthesis Speed")).toBeInTheDocument()
    expect(screen.getByText("Playback Speed")).toBeInTheDocument()
    expect(screen.getByText("Response Splitting")).toBeInTheDocument()
  })
})

describe("TtsAdvancedTab", () => {
  it("renders draft editor and SSML toggles", () => {
    render(
      <TtsAdvancedTab
        useDraftEditor={false}
        onDraftEditorChange={vi.fn()}
        useTtsJob={false}
        onTtsJobChange={vi.fn()}
        ssmlEnabled={false}
        onSsmlChange={vi.fn()}
        removeReasoning={true}
        onRemoveReasoningChange={vi.fn()}
        allowFallback={true}
        onAllowFallbackChange={vi.fn()}
        isTldw={true}
        onOpenVoiceCloning={vi.fn()}
      />
    )
    expect(screen.getByText("Draft editor")).toBeInTheDocument()
    expect(screen.getByText(/SSML/)).toBeInTheDocument()
  })

  it("renders voice mixer content when provided", () => {
    render(
      <TtsAdvancedTab
        useDraftEditor={false}
        onDraftEditorChange={vi.fn()}
        useTtsJob={false}
        onTtsJobChange={vi.fn()}
        ssmlEnabled={false}
        onSsmlChange={vi.fn()}
        removeReasoning={true}
        onRemoveReasoningChange={vi.fn()}
        allowFallback={true}
        onAllowFallbackChange={vi.fn()}
        isTldw={true}
        voiceMixerContent={<div>mixer-here</div>}
      />
    )
    expect(screen.getByText("mixer-here")).toBeInTheDocument()
    expect(screen.getByText("Voice mixer")).toBeInTheDocument()
  })
})
