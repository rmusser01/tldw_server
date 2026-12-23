import React from "react"
import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import * as simpleFormHook from "@/hooks/useSimpleForm"
import { useTtsPlaygroundPreferences } from "@/hooks/useTtsPlaygroundPreferences"
import {
  captureTtsPreferenceScope, loadTtsBackendPreferences, rememberTtsBackendSelection, saveTtsBackendPreferences
} from "@/services/settings/tts-backend-preferences"
import { TTSModeSettings } from "../TTSModeSettings"

vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: vi.fn().mockResolvedValue(null)
}))

const {
  getTTSSettingsMock,
  setTTSSettingsMock,
  setElevenLabsApiKeyMock,
  setElevenLabsKeyValidMock,
  setElevenLabsKeyTestedAtMock,
  synthesizeSpeechMock,
  generateSpeechMock,
  generateOpenAITTSMock,
  getVoicesMock,
  getModelsMock,
  messageSuccessMock,
  messageErrorMock,
  setTTSEnabledMock,
  audioPlayMock,
  audioPauseMock,
  revokeObjectURLMock,
  createObjectURLMock,
  speechSynthesisSpeakMock,
  speechSynthesisCancelMock,
  speechSynthesisGetVoicesMock,
  audioInstancesMock,
  fetchTldwVoiceCatalogMock,
  fetchTldwVoicesMock,
  fetchTtsProvidersMock,
  fetchTldwTtsModelsMock,
} = vi.hoisted(() => ({
  getTTSSettingsMock: vi.fn(),
  setTTSSettingsMock: vi.fn(async () => undefined),
  setElevenLabsApiKeyMock: vi.fn(async () => undefined),
  setElevenLabsKeyValidMock: vi.fn(async () => undefined),
  setElevenLabsKeyTestedAtMock: vi.fn(async () => undefined),
  synthesizeSpeechMock: vi.fn(async (..._args: Parameters<typeof import("@/services/tldw/TldwApiClient").tldwClient.synthesizeSpeech>) => new ArrayBuffer(8)),
  generateSpeechMock: vi.fn(async () => new ArrayBuffer(8)),
  generateOpenAITTSMock: vi.fn(async () => new ArrayBuffer(8)),
  getVoicesMock: vi.fn(),
  getModelsMock: vi.fn(),
  messageSuccessMock: vi.fn(),
  messageErrorMock: vi.fn(),
  setTTSEnabledMock: vi.fn(),
  audioPlayMock: vi.fn(async () => undefined),
  audioPauseMock: vi.fn(),
  revokeObjectURLMock: vi.fn(),
  createObjectURLMock: vi.fn((_blob: Blob | MediaSource) => "blob:preview"),
  speechSynthesisSpeakMock: vi.fn(),
  speechSynthesisCancelMock: vi.fn(),
  speechSynthesisGetVoicesMock: vi.fn(() => []),
  audioInstancesMock: [] as Array<{ playbackRate: number; src: string }>,
  fetchTldwVoiceCatalogMock: vi.fn(),
  fetchTldwVoicesMock: vi.fn(),
  fetchTtsProvidersMock: vi.fn(),
  fetchTldwTtsModelsMock: vi.fn(),
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      fallback?: string,
      values?: Record<string, string | number>
    ) => {
      if (!fallback) return _key
      if (!values) return fallback
      return Object.entries(values).reduce(
        (text, [key, value]) => text.replace(`{{${key}}}`, String(value)),
        fallback
      )
    },
  }),
}))

vi.mock("@/services/tts", () => ({
  DEFAULT_TLDW_TTS_MODEL: "KittenML/kitten-tts-nano-0.8",
  SUPPORTED_TLDW_TTS_FORMATS: ["mp3", "wav", "opus"],
  getTTSSettings: getTTSSettingsMock,
  setTTSSettings: setTTSSettingsMock,
  setElevenLabsApiKey: setElevenLabsApiKeyMock,
  setElevenLabsKeyValid: setElevenLabsKeyValidMock,
  setElevenLabsKeyTestedAt: setElevenLabsKeyTestedAtMock,
}))

vi.mock("@/services/elevenlabs", () => ({
  getVoices: getVoicesMock,
  getModels: getModelsMock,
  generateSpeech: generateSpeechMock,
}))

vi.mock("@/services/openai-tts", () => ({
  generateOpenAITTS: generateOpenAITTSMock,
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    synthesizeSpeech: synthesizeSpeechMock,
  },
}))

vi.mock("@/services/tldw/audio-voices", () => ({
  fetchTldwVoiceCatalog: fetchTldwVoiceCatalogMock,
  fetchTldwVoices: fetchTldwVoicesMock,
}))

vi.mock("@/services/tldw/audio-providers", () => ({
  fetchTtsProviders: fetchTtsProvidersMock,
}))

vi.mock("@/services/tldw/audio-models", () => ({
  fetchTldwTtsModels: fetchTldwTtsModelsMock,
}))

vi.mock("@/services/tldw/voice-cloning", () => ({
  listCustomVoices: vi.fn(async () => []),
}))

vi.mock("@/services/tldw/tts-provider-keys", () => ({
  normalizeTtsProviderKey: vi.fn((value?: string) => value || ""),
  toServerTtsProviderKey: vi.fn((value?: string) => value || ""),
}))

vi.mock("@/services/tts-provider", () => ({
  formatToMimeType: vi.fn((format: string) => {
    if (format === "wav") return "audio/wav"
    if (format === "opus") return "audio/opus"
    return "audio/mpeg"
  }),
  inferTldwProviderFromModel: vi.fn(() => null),
}))

vi.mock("@/store/webui", () => ({
  useWebUI: () => ({
    setTTSEnabled: setTTSEnabledMock,
  }),
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({
    success: messageSuccessMock,
    error: messageErrorMock,
  }),
}))

const buildTtsSettings = (overrides: Record<string, unknown> = {}) => ({
  ttsEnabled: true,
  ttsProvider: "elevenlabs",
  browserTTSVoices: [],
  voice: "",
  ssmlEnabled: false,
  removeReasoningTagTTS: true,
  elevenLabsApiKey: "sk_existing",
  elevenLabsVoiceId: "",
  elevenLabsModel: "",
  elevenLabsKeyValid: null,
  elevenLabsKeyTestedAt: "",
  responseSplitting: "punctuation",
  openAITTSBaseUrl: "https://api.openai.com/v1",
  openAITTSApiKey: "",
  openAITTSModel: "tts-1",
  openAITTSVoice: "alloy",
  openAITTSKeyValid: null,
  openAITTSKeyTestedAt: "",
  ttsAutoPlay: false,
  playbackSpeed: 1,
  tldwTtsModel: "KittenML/kitten-tts-nano-0.8",
  tldwTtsVoice: "Bella",
  tldwTtsBackend: "",
  tldwTtsResponseFormat: "mp3",
  tldwTtsSpeed: 1,
  tldwTtsLanguage: "",
  tldwTtsStreaming: false,
  tldwTtsEmotion: "",
  tldwTtsEmotionIntensity: 1,
  tldwTtsNormalize: true,
  tldwTtsNormalizeUnits: false,
  tldwTtsNormalizeUrls: true,
  tldwTtsNormalizeEmails: true,
  tldwTtsNormalizePhones: true,
  tldwTtsNormalizePlurals: true,
  ...overrides,
})

const savedSelection = async () => (await loadTtsBackendPreferences(await captureTtsPreferenceScope(), "settings")).record?.active

const renderSettings = async ({ seed = true } = {}) => {
  const scope = await captureTtsPreferenceScope()
  const values = seed ? await getTTSSettingsMock() : undefined
  if (values?.ttsProvider === "tldw" && values.tldwTtsModel) {
    const snapshot = await loadTtsBackendPreferences(scope, "settings")
    await saveTtsBackendPreferences(snapshot, rememberTtsBackendSelection(snapshot.record, {
      backend: values.tldwTtsBackend || "legacy",
      model: values.tldwTtsModel, voice: values.tldwTtsVoice,
      voiceMode: values.tldwTtsBackend ? "manual" : "catalog",
      format: values.tldwTtsResponseFormat, allowFallback: true
    }))
  }
  const client = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  })

  const view = render(
    <QueryClientProvider client={client}>
      <TTSModeSettings />
    </QueryClientProvider>
  )
  return { ...view, client }
}

describe("TTSModeSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    audioInstancesMock.length = 0
    synthesizeSpeechMock.mockResolvedValue(new ArrayBuffer(8))
    generateSpeechMock.mockResolvedValue(new ArrayBuffer(8))
    generateOpenAITTSMock.mockResolvedValue(new ArrayBuffer(8))
    class MockAudio {
      src: string
      playbackRate = 1
      onended: (() => void) | null = null
      onerror: (() => void) | null = null

      constructor(src: string) {
        this.src = src
        audioInstancesMock.push(this)
      }

      play = audioPlayMock
      pause = audioPauseMock
    }

    vi.stubGlobal("Audio", MockAudio)
    vi.stubGlobal("URL", {
      createObjectURL: createObjectURLMock,
      revokeObjectURL: revokeObjectURLMock,
    })
    vi.stubGlobal(
      "SpeechSynthesisUtterance",
      function SpeechSynthesisUtterance(text: string) {
        return { text, voice: null, rate: 1 }
      }
    )
    const speechSynthesis = {
      speak: speechSynthesisSpeakMock,
      cancel: speechSynthesisCancelMock,
      getVoices: speechSynthesisGetVoicesMock,
    }
    vi.stubGlobal("speechSynthesis", speechSynthesis)
    Object.defineProperty(window, "speechSynthesis", {
      configurable: true,
      value: speechSynthesis,
    })
    getTTSSettingsMock.mockResolvedValue(buildTtsSettings())
    getVoicesMock.mockResolvedValue([{ voice_id: "voice-1", name: "Voice 1" }])
    getModelsMock.mockResolvedValue([{ model_id: "model-1", name: "Model 1" }])
    fetchTldwVoiceCatalogMock.mockResolvedValue([])
    fetchTldwVoicesMock.mockResolvedValue([])
    fetchTtsProvidersMock.mockResolvedValue(null)
    fetchTldwTtsModelsMock.mockResolvedValue([])
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it("uses the shared settings load alert and retries the settings query", async () => {
    getTTSSettingsMock.mockRejectedValueOnce(new Error("Settings unavailable"))
    await renderSettings({ seed: false })

    const notice = await screen.findByRole("alert")
    expect(notice).toHaveAttribute("data-ds-component", "Alert")
    expect(notice).toHaveTextContent("Unable to load TTS settings")
    expect(notice).toHaveTextContent("Check your server connection and try again.")
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))

    expect(await screen.findByRole("button", { name: "Test" })).toBeInTheDocument()
    expect(getTTSSettingsMock).toHaveBeenCalledTimes(2)
  })

  it("uses the shared alert when ElevenLabs voices cannot be loaded", async () => {
    getVoicesMock.mockRejectedValueOnce(new Error("Voice catalog unavailable"))
    await renderSettings()

    const notice = await screen.findByRole("alert")
    expect(notice).toHaveAttribute("data-ds-component", "Alert")
    expect(notice).toHaveTextContent("Failed to fetch voices and models")
    expect(notice).toHaveTextContent("Check your API key and internet connection, then try again.")
  })

  it("uses the shared voice catalog alert and retries tldw provider discovery", async () => {
    getTTSSettingsMock.mockResolvedValue(buildTtsSettings({ ttsProvider: "tldw" }))
    fetchTtsProvidersMock.mockRejectedValueOnce(new Error("Provider discovery unavailable"))
    await renderSettings()

    const notice = await screen.findByRole("alert")
    expect(notice).toHaveAttribute("data-ds-component", "Alert")
    expect(notice).toHaveTextContent("Unable to load tldw voices/models.")
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))

    await waitFor(() => expect(notice).not.toBeInTheDocument())
    expect(fetchTtsProvidersMock).toHaveBeenCalledTimes(2)
  })

  it("shows persisted ElevenLabs validation status and last tested timestamp", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        elevenLabsKeyValid: true,
        elevenLabsKeyTestedAt: "2026-04-30T12:00:00.000Z",
      })
    )

    await renderSettings()

    expect(await screen.findByText("Valid")).toBeInTheDocument()
    expect(screen.getByLabelText("valid")).toBeInTheDocument()
    expect(screen.getByText(/Last tested/)).toBeInTheDocument()
  })

  it("persists validation status when the user tests an ElevenLabs key", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        elevenLabsApiKey: "",
        elevenLabsKeyValid: null,
        elevenLabsKeyTestedAt: "",
      })
    )

    await renderSettings()

    fireEvent.change(await screen.findByPlaceholderText("sk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"), {
      target: { value: "sk_valid" },
    })
    fireEvent.click(screen.getByRole("button", { name: "Test" }))

    await waitFor(() => {
      expect(setElevenLabsApiKeyMock).toHaveBeenCalledWith("sk_valid")
      expect(setElevenLabsKeyValidMock).toHaveBeenCalledWith(true)
      expect(setElevenLabsKeyTestedAtMock).toHaveBeenCalledWith(expect.any(String))
    })
    expect(setTTSSettingsMock).not.toHaveBeenCalled()
    expect(await screen.findByText("Valid")).toBeInTheDocument()
    const result = await screen.findByRole("status")
    expect(result).toHaveAttribute("data-ds-component", "Alert")
    expect(result).toHaveTextContent("API key valid!")
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }))
    expect(result).not.toBeInTheDocument()
  })

  it("auto-revalidates a saved ElevenLabs key without saving unrelated settings", async () => {
    await renderSettings()

    await waitFor(() => {
      expect(setElevenLabsApiKeyMock).toHaveBeenCalledWith("sk_existing")
      expect(setElevenLabsKeyValidMock).toHaveBeenCalledWith(true)
      expect(setElevenLabsKeyTestedAtMock).toHaveBeenCalledWith(expect.any(String))
    })
    expect(setTTSSettingsMock).not.toHaveBeenCalled()
  })

  it("shows persisted OpenAI validation status and last tested timestamp", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "openai",
        openAITTSKeyValid: false,
        openAITTSKeyTestedAt: "2026-04-30T12:00:00.000Z",
      })
    )

    await renderSettings()

    expect(await screen.findByText("Failed")).toBeInTheDocument()
    expect(screen.getByLabelText("failed")).toBeInTheDocument()
    expect(screen.getByText(/Last tested/)).toBeInTheDocument()
  })

  it("previews browser TTS with the selected voice and playback speed", async () => {
    const browserVoice = { name: "System Voice" }
    speechSynthesisGetVoicesMock.mockReturnValue([browserVoice])
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "browser",
        browserTTSVoices: [{ voiceName: "System Voice", lang: "en-US" }],
        voice: "System Voice",
        playbackSpeed: 1.25,
      })
    )

    await renderSettings()

    fireEvent.click(await screen.findByTestId("tts-preview-button"))

    expect(speechSynthesisSpeakMock).toHaveBeenCalledTimes(1)
    expect(speechSynthesisSpeakMock.mock.calls[0][0]).toMatchObject({
      text: expect.stringContaining("preview"),
      voice: browserVoice,
      rate: 1.25,
    })
    expect(setTTSSettingsMock).not.toHaveBeenCalled()
  })

  it("previews tldw TTS with current form values and never opens a websocket", async () => {
    const webSocketSpy = vi.fn()
    vi.stubGlobal("WebSocket", webSocketSpy)
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsModel: "kitten_tts",
        tldwTtsVoice: "Luna",
        tldwTtsResponseFormat: "wav",
        tldwTtsSpeed: 1.15,
        tldwTtsLanguage: "en",
        tldwTtsStreaming: true,
        playbackSpeed: 1.35,
      })
    )

    await renderSettings()

    fireEvent.click(await screen.findByTestId("tts-preview-button"))

    await waitFor(() => {
      expect(synthesizeSpeechMock).toHaveBeenCalledWith(
        expect.stringContaining("preview"),
        expect.objectContaining({
          model: "kitten_tts",
          voice: "Luna",
          responseFormat: "wav",
          speed: 1.15,
          language: "en",
          stream: false,
          signal: expect.any(AbortSignal),
        })
      )
    })
    await waitFor(() => {
      expect(audioPlayMock).toHaveBeenCalled()
    })
    expect(audioInstancesMock.at(-1)?.playbackRate).toBe(1.35)
    expect(webSocketSpy).not.toHaveBeenCalled()
    expect(setTTSSettingsMock).not.toHaveBeenCalled()
  })

  it("labels tldw preview blobs with the selected response format MIME type", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsModel: "kitten_tts",
        tldwTtsVoice: "Luna",
        tldwTtsResponseFormat: "opus",
      })
    )

    await renderSettings()

    fireEvent.click(await screen.findByTestId("tts-preview-button"))

    await waitFor(() => {
      expect(createObjectURLMock).toHaveBeenCalled()
    })
    expect((createObjectURLMock.mock.calls[0][0] as Blob).type).toBe("audio/opus")
  })

  it("previews ElevenLabs with the typed API key instead of the saved key", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        elevenLabsApiKey: "sk_saved",
        elevenLabsVoiceId: "voice-1",
        elevenLabsModel: "model-1",
      })
    )

    await renderSettings()

    fireEvent.change(await screen.findByPlaceholderText("sk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"), {
      target: { value: "sk_unsaved" },
    })
    fireEvent.click(await screen.findByTestId("tts-preview-button"))

    await waitFor(() => {
      expect(generateSpeechMock).toHaveBeenCalledWith(
        "sk_unsaved",
        expect.stringContaining("preview"),
        "voice-1",
        "model-1",
        undefined,
        expect.objectContaining({ signal: expect.any(AbortSignal) })
      )
    })
    expect(setTTSSettingsMock).not.toHaveBeenCalled()
  })

  it("previews OpenAI-compatible TTS through the existing speech helper", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "openai",
        openAITTSModel: "tts-1-hd",
        openAITTSVoice: "nova",
      })
    )

    await renderSettings()

    fireEvent.click(await screen.findByTestId("tts-preview-button"))

    await waitFor(() => {
      expect(generateOpenAITTSMock).toHaveBeenCalledWith({
        text: expect.stringContaining("preview"),
        model: "tts-1-hd",
        voice: "nova",
        signal: expect.any(AbortSignal),
      })
    })
    expect(setTTSSettingsMock).not.toHaveBeenCalled()
  })

  it("shows that OpenAI-compatible previews still depend on server speech credentials", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "openai",
      })
    )

    await renderSettings()

    expect(
      await screen.findByText(/server speech API/i)
    ).toBeInTheDocument()
  })

  it("blocks preview before synthesis when required provider fields are missing", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsModel: "",
        tldwTtsVoice: "",
      })
    )

    await renderSettings()

    fireEvent.change(await screen.findByRole("textbox", { name: "tldw TTS model" }), { target: { value: "" } })
    fireEvent.click(await screen.findByTestId("tts-preview-button"))

    expect(await screen.findByText("Select a tldw TTS model first.")).toBeInTheDocument()
    expect(synthesizeSpeechMock).not.toHaveBeenCalled()
  })

  it("stops active server preview by aborting playback and revoking the object URL", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsModel: "kitten_tts",
        tldwTtsVoice: "Luna",
      })
    )

    await renderSettings()

    fireEvent.click(await screen.findByTestId("tts-preview-button"))
    await screen.findByRole("button", { name: /Stop preview/i })
    fireEvent.click(screen.getByTestId("tts-preview-button"))

    expect(audioPauseMock).toHaveBeenCalled()
    expect(revokeObjectURLMock).toHaveBeenCalledWith("blob:preview")
  })

  it("lets the user stop a pending server preview request", async () => {
    let capturedSignal: AbortSignal | undefined
    synthesizeSpeechMock.mockImplementation((_text, options) => {
      capturedSignal = options?.signal
      return new Promise<ArrayBuffer>(() => {})
    })
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsModel: "kitten_tts",
        tldwTtsVoice: "Luna",
      })
    )

    await renderSettings()

    fireEvent.click(await screen.findByTestId("tts-preview-button"))
    fireEvent.click(await screen.findByRole("button", { name: /Stop preview/i }))

    expect(capturedSignal?.aborted).toBe(true)
  })

  it("cleans up active preview playback on unmount", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsModel: "kitten_tts",
        tldwTtsVoice: "Luna",
      })
    )

    const { unmount } = await renderSettings()

    fireEvent.click(await screen.findByTestId("tts-preview-button"))
    await screen.findByRole("button", { name: /Stop preview/i })
    unmount()

    expect(audioPauseMock).toHaveBeenCalled()
    expect(revokeObjectURLMock).toHaveBeenCalledWith("blob:preview")
  })

  it("cleans up active preview playback when the provider changes", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsModel: "kitten_tts",
        tldwTtsVoice: "Luna",
      })
    )

    await renderSettings()

    fireEvent.click(await screen.findByTestId("tts-preview-button"))
    await screen.findByRole("button", { name: /Stop preview/i })
    fireEvent.mouseDown(
      screen.getByLabelText("generalSettings.tts.ttsProvider.label")
    )
    fireEvent.click(await screen.findByText("Browser TTS (no setup needed)"))

    expect(audioPauseMock).toHaveBeenCalled()
    expect(revokeObjectURLMock).toHaveBeenCalledWith("blob:preview")
  })
})

const explicitBackendCatalog = {
  supports_explicit_backend: true,
  providers: {
    "gateway:company": {
      display_name: "Company Speech",
      models: ["Vendor/Exact-Case", "Vendor/Free-Form"],
      default_model: "Vendor/Exact-Case",
      model_capabilities: {
        "Vendor/Exact-Case": {
          default_voice: "Narrator",
          voices: ["Narrator", "Guide"],
          requires_freeform_voice: false,
          formats: ["wav", "mp3"],
          default_format: "wav",
          native_formats: ["mp3"]
        },
        "Vendor/Free-Form": {
          default_voice: null,
          voices: [],
          requires_freeform_voice: true,
          formats: ["wav"],
          native_formats: ["wav"]
        }
      },
      fallback: {
        available: true,
        targets: ["openrouter", "gateway:backup"]
      },
      base_url: "https://private-gateway.invalid",
      credential_source: "user-api-key"
    },
    "gateway:backup": {
      display_name: "Backup Speech",
      models: ["Backup/Only"],
      default_model: "Backup/Only",
      model_capabilities: {
        "Backup/Only": {
          default_voice: "BackupVoice",
          voices: ["BackupVoice"],
          requires_freeform_voice: false,
          formats: ["flac"],
          native_formats: ["flac"]
        }
      },
      fallback: { available: false, targets: [] }
    }
  },
  voices: {}
}

const selectAntOption = async (label: string, option: string) => {
  fireEvent.mouseDown(await screen.findByRole("combobox", { name: label }))
  fireEvent.click(
    await screen.findByText(option, {
      selector: ".ant-select-item-option-content"
    })
  )
}

describe("TTSModeSettings explicit backend discovery", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsBackend: "",
        tldwTtsModel: "legacy-model",
        tldwTtsVoice: "legacy-voice"
      })
    )
    fetchTldwVoiceCatalogMock.mockResolvedValue([])
    fetchTldwVoicesMock.mockResolvedValue([])
    fetchTtsProvidersMock.mockResolvedValue(explicitBackendCatalog)
    fetchTldwTtsModelsMock.mockImplementation(async (backend?: string) => {
      if (!backend) return [{ id: "legacy-model", label: "legacy-model" }]
      const provider =
        explicitBackendCatalog.providers[
          backend as keyof typeof explicitBackendCatalog.providers
        ]
      return (provider?.models || []).map((id) => ({ id, label: id }))
    })
  })

  it("keeps backend switches in the draft until Save and restores a backend's edited voice", async () => {
    const speech = {
      models: ["Vendor/Exact"], default_model: "Vendor/Exact", discovery: { status: "fresh" },
      model_capabilities: { "Vendor/Exact": {
        voices: ["Narrator", "Guide"], default_voice: "Narrator", formats: ["mp3", "wav"], allows_manual_voice: true
      } },
      fallback: { available: true, targets: ["gateway:backup"] }
    }
    fetchTtsProvidersMock.mockResolvedValue({
      supports_explicit_backend: true, voices: {},
      providers: {
        openrouter: { ...speech, display_name: "OpenRouter" },
        "gateway:backup": { ...speech, display_name: "Backup" }
      }
    })
    const scope = await captureTtsPreferenceScope()
    await renderSettings({ seed: false })
    await selectAntOption("tldw TTS backend", "OpenRouter")
    await selectAntOption("tldw TTS voice", "Guide")
    await selectAntOption("tldw response format", "wav")
    await selectAntOption("tldw TTS backend", "Backup")
    await selectAntOption("tldw TTS backend", "Automatic (legacy model inference)")
    await selectAntOption("tldw TTS backend", "OpenRouter")
    fireEvent.click(screen.getByTestId("tts-preview-button"))
    await waitFor(() => expect(synthesizeSpeechMock).toHaveBeenCalledWith(
      expect.any(String), expect.objectContaining({ voice: "Guide", responseFormat: "wav" })
    ))
    expect((await loadTtsBackendPreferences(scope, "settings")).record).toBeNull()

    fireEvent.click(screen.getByRole("switch", { name: "Allow configured fallback" }))
    fireEvent.click(screen.getByRole("button", { name: /save/i }))
    await waitFor(async () => expect((await loadTtsBackendPreferences(scope, "settings")).record?.active).toMatchObject({
      backend: "openrouter", model: "Vendor/Exact", voice: "Guide", format: "wav", allowFallback: false
    }))
    expect(setTTSSettingsMock).toHaveBeenCalledWith(expect.not.objectContaining({ tldwTtsBackend: expect.anything() }))
  })

  it("loads the current selection on reopen even when an older snapshot is cached", async () => {
    const first = await renderSettings()
    await screen.findByRole("combobox", { name: "tldw TTS backend" })
    first.unmount()

    const snapshot = await loadTtsBackendPreferences(await captureTtsPreferenceScope(), "settings")
    await saveTtsBackendPreferences(snapshot, rememberTtsBackendSelection(snapshot.record, {
      backend: "gateway:company", model: "Vendor/Exact-Case", voice: "Guide",
      voiceMode: "catalog", format: "wav", allowFallback: true
    }))
    render(<QueryClientProvider client={first.client}><TTSModeSettings /></QueryClientProvider>)

    await waitFor(() => expect(screen.getByTestId("tts-preview-button")).toBeEnabled())
    fireEvent.click(screen.getByTestId("tts-preview-button"))
    await waitFor(() => expect(synthesizeSpeechMock).toHaveBeenCalledWith(
      expect.any(String), expect.objectContaining({ backend: "gateway:company", voice: "Guide" })
    ))
    await selectAntOption("tldw TTS voice", "Narrator")
    fireEvent.click(screen.getByRole("button", { name: "save" }))
    await waitFor(async () => expect(await savedSelection()).toMatchObject({
      backend: "gateway:company", voice: "Narrator", format: "wav"
    }))
  })

  it("uses newly saved Settings defaults when returning to an untouched Playground", async () => {
    const { client } = await renderSettings()
    const scope = await captureTtsPreferenceScope()
    const openPlayground = () => renderHook(
      () => useTtsPlaygroundPreferences({ key: scope, ready: true, revision: scope[0] }),
      { wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> }
    )
    const firstVisit = openPlayground()
    await waitFor(() => expect(firstVisit.result.current.selection.model).toBe("legacy-model"))
    firstVisit.unmount()

    await selectAntOption("tldw TTS backend", "Company Speech")
    fireEvent.click(screen.getByRole("button", { name: "save" }))
    await waitFor(async () => expect(await savedSelection()).toMatchObject({ backend: "gateway:company" }))

    const secondVisit = openPlayground()
    await waitFor(() => expect(secondVisit.result.current.selection.backend).toBe("gateway:company"))
  })

  it("keeps legacy automatic mode when the server lacks explicit backend support", async () => {
    fetchTtsProvidersMock.mockResolvedValue({
      supports_explicit_backend: false,
      providers: { openai: { models: ["tts-1"] } },
      voices: {}
    })

    await renderSettings()

    await screen.findByRole("combobox", { name: "tldw TTS model" })
    expect(screen.queryByLabelText("tldw TTS backend")).not.toBeInTheDocument()
    expect(fetchTldwTtsModelsMock).toHaveBeenCalledWith(undefined)
  })

  it("offers suggestions without restricting an exact manual gateway voice in preview", async () => {
    getTTSSettingsMock.mockResolvedValue(buildTtsSettings({
      ttsProvider: "tldw", tldwTtsSpeed: 1.4, tldwTtsLanguage: "en"
    }))
    fetchTtsProvidersMock.mockResolvedValue({
      ...explicitBackendCatalog,
      providers: {
        openrouter: {
          display_name: "OpenRouter", default_model: "Vendor/Exact", models: ["Vendor/Exact"],
          model_capabilities: {
            "Vendor/Exact": {
              voices: ["Default"], default_voice: "Default", suggested_voices: ["Guide"], allows_manual_voice: true,
              supports_speed: false, supports_language: false
            }
          }
        }
      }
    })
    await renderSettings()
    await selectAntOption("tldw TTS backend", "OpenRouter")
    await selectAntOption("tldw TTS voice", "Guide")
    fireEvent.click(screen.getByRole("button", { name: "Enter a voice ID" }))
    fireEvent.change(screen.getByLabelText("tldw TTS voice"), { target: { value: "Voice/MiXeD\u202fID" } })
    fireEvent.click(screen.getByTestId("tts-preview-button"))

    await waitFor(() => expect(synthesizeSpeechMock).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({ backend: "openrouter", model: "Vendor/Exact", voice: "Voice/MiXeD\u202fID" })
    ))
    const previewOptions = synthesizeSpeechMock.mock.calls.at(-1)?.[1]
    expect(previewOptions).not.toHaveProperty("speed")
    expect(previewOptions).not.toHaveProperty("language")
  })

  it("shows a rate and source only for the selected admitted model", async () => {
    getTTSSettingsMock.mockResolvedValue(buildTtsSettings({
      ttsProvider: "tldw", tldwTtsBackend: "gateway:company", tldwTtsModel: "Vendor/Exact"
    }))
    const infoFor = (models: string[]) => ({
      supports_explicit_backend: true, voices: {},
      providers: { "gateway:company": {
        models, discovery: { status: "unavailable" },
        model_capabilities: { "Vendor/Exact": { pricing: {
          currency: "USD", basis: "input_character", rate: "0.016", per: 1000,
          status: "comparable", source: "configuration", freshness: "configured",
          fetched_at: null, fresh_until: null, stale_until: null
        } } }
      } }
    })
    fetchTtsProvidersMock.mockResolvedValue(infoFor(["Vendor/Exact"]))
    const { client } = await renderSettings()
    const info = await screen.findByText(/USD 0\.016 per 1,000 characters/)
    expect(info).toHaveTextContent("Administrator configuration")
    expect(screen.getByLabelText("tldw TTS model")).toHaveAccessibleDescription(/USD\s+0\.016 per 1,000 characters/)

    fetchTtsProvidersMock.mockResolvedValue(infoFor([]))
    await act(async () => { await client.refetchQueries({ queryKey: ["tldw-tts-providers"] }) })
    await waitFor(() => expect(screen.queryByText(/USD 0\.016 per 1,000 characters/)).not.toBeInTheDocument())
  })

  it("does not reroute a saved gateway preview when provider discovery fails", async () => {
    getTTSSettingsMock.mockResolvedValue(buildTtsSettings({
      ttsProvider: "tldw", tldwTtsBackend: "openrouter", tldwTtsModel: "Vendor/Exact", tldwTtsVoice: "ExactVoice"
    }))
    fetchTtsProvidersMock.mockRejectedValue(new Error("catalog temporarily offline"))
    await renderSettings()

    await screen.findByText(/Unable to load tldw voices\/models/)
    fireEvent.click(screen.getByTestId("tts-preview-button"))

    expect(synthesizeSpeechMock).not.toHaveBeenCalled()
  })

  it("keeps a draft through static-only discovery and reconciles after a fresh refresh", async () => {
    getTTSSettingsMock.mockResolvedValue(buildTtsSettings({
      ttsProvider: "tldw", tldwTtsBackend: "openrouter", tldwTtsModel: "Vendor/Remembered", tldwTtsVoice: "CustomVoice"
    }))
    const infoFor = (status: "fresh" | "unavailable", models: string[]) => ({
      supports_explicit_backend: true,
      providers: { openrouter: {
        display_name: "OpenRouter", models, default_model: "Vendor/Default", discovery: { status },
        model_capabilities: {
          "Vendor/Remembered": { allows_manual_voice: true },
          "Vendor/Default": { default_voice: "DefaultVoice", voices: ["DefaultVoice"], allows_manual_voice: false }
        }
      } },
      voices: {}
    })
    fetchTtsProvidersMock.mockResolvedValue(infoFor("fresh", ["Vendor/Default", "Vendor/Remembered"]))
    const { client } = await renderSettings()
    fireEvent.change(await screen.findByRole("textbox", { name: "tldw TTS voice" }), { target: { value: "NewDraft" } })

    fetchTtsProvidersMock.mockResolvedValue(infoFor("unavailable", ["Vendor/Default"]))
    await act(async () => { await client.refetchQueries({ queryKey: ["tldw-tts-providers"] }) })
    expect(screen.getByRole("textbox", { name: "tldw TTS voice" })).toHaveValue("NewDraft")

    fetchTtsProvidersMock.mockResolvedValue(infoFor("fresh", ["Vendor/Default"]))
    await act(async () => { await client.refetchQueries({ queryKey: ["tldw-tts-providers"] }) })
    await waitFor(() => expect(screen.queryByRole("textbox", { name: "tldw TTS voice" })).not.toBeInTheDocument())
    expect(screen.queryByRole("button", { name: "Enter a voice ID" })).not.toBeInTheDocument()
    expect(screen.getByText("DefaultVoice")).toBeInTheDocument()
  })

  it("ignores a saved explicit backend when connected to an older server", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsBackend: "gateway:company",
        tldwTtsModel: "Vendor/Exact-Case",
        tldwTtsVoice: "Narrator"
      })
    )
    fetchTtsProvidersMock.mockResolvedValue({
      supports_explicit_backend: false,
      providers: { openai: { models: ["tts-1"] } },
      voices: {}
    })

    await renderSettings()

    await screen.findByRole("combobox", { name: "tldw TTS model" })
    await waitFor(() => {
      expect(fetchTldwTtsModelsMock).toHaveBeenCalledWith(undefined)
    })
    expect(
      fetchTldwTtsModelsMock.mock.calls.some(
        ([backend]) => backend === "gateway:company"
      )
    ).toBe(false)

    const saveButton = screen.getByRole("button", { name: "saved" })
    expect(saveButton).toBeDisabled()

    fireEvent.click(
      screen.getByLabelText("generalSettings.tts.ttsAutoPlay.label")
    )
    fireEvent.click(screen.getByRole("button", { name: "save" }))

    await waitFor(() => {
      expect(setTTSSettingsMock).toHaveBeenCalledWith(
        expect.objectContaining({ ttsAutoPlay: true })
      )
    })
    expect(await savedSelection()).toMatchObject({ backend: "legacy" })
  })

  it("reconciles an empty authorized catalog once without repeatedly rewriting the form", async () => {
    const realUseSimpleForm = simpleFormHook.useSimpleForm
    const setValuesCalls = vi.fn()
    const useSimpleFormSpy = vi
      .spyOn(simpleFormHook, "useSimpleForm")
      .mockImplementation((options) => {
        const form = realUseSimpleForm(options)
        const setValues = form.setValues
        form.setValues = React.useCallback(
          (next) => {
            setValuesCalls(next)
            setValues(next)
          },
          [setValues]
        )
        return form
      })

    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsBackend: "gateway:empty",
        tldwTtsModel: "Vendor/Removed",
        tldwTtsVoice: "",
        tldwTtsResponseFormat: "mp3"
      })
    )
    fetchTtsProvidersMock.mockResolvedValue({
      supports_explicit_backend: true,
      providers: {
        "gateway:empty": {
          display_name: "Empty Speech",
          models: [],
          default_model: "",
          model_capabilities: {},
          formats: ["mp3"],
          default_format: "mp3",
          fallback: { available: false, targets: [] }
        }
      },
      voices: {}
    })

    try {
      await renderSettings()

      await screen.findByLabelText("tldw TTS backend")
      await waitFor(() => {
        expect(fetchTldwTtsModelsMock).toHaveBeenCalledWith("gateway:empty")
      })
      expect(setValuesCalls).toHaveBeenCalledTimes(2)
    } finally {
      useSimpleFormSpy.mockRestore()
    }
  })

  it("shows display names while retaining canonical backend values", async () => {
    await renderSettings()

    await selectAntOption("tldw TTS backend", "Company Speech")

    expect(screen.getAllByText("Company Speech").length).toBeGreaterThan(0)
    expect(fetchTldwTtsModelsMock).toHaveBeenCalledWith("gateway:company")

    fireEvent.click(screen.getByRole("button", { name: /save/i }))
    await waitFor(async () => expect(await savedSelection()).toMatchObject({
      backend: "gateway:company", model: "Vendor/Exact-Case", voice: "Narrator", format: "mp3"
    }))
  })

  it("does not copy a legacy response format into a newly selected gateway", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsResponseFormat: "ogg"
      })
    )
    await renderSettings()

    await selectAntOption("tldw TTS backend", "Company Speech")
    fireEvent.click(screen.getByRole("button", { name: /save/i }))

    await waitFor(async () => expect(await savedSelection()).toMatchObject({
      backend: "gateway:company", model: "Vendor/Exact-Case", voice: "Narrator", format: "mp3"
    }))
  })

  it("resets an unsupported response format in the model selection update", async () => {
    getTTSSettingsMock.mockResolvedValue(
      buildTtsSettings({
        ttsProvider: "tldw",
        tldwTtsBackend: "gateway:company",
        tldwTtsModel: "Vendor/Exact-Case",
        tldwTtsVoice: "Narrator",
        tldwTtsResponseFormat: "mp3"
      })
    )
    await renderSettings()

    await selectAntOption("tldw TTS model", "Vendor/Free-Form")
    const freeformVoice = await screen.findByLabelText("tldw TTS voice")
    expect(freeformVoice).toBeRequired()
    expect(freeformVoice).toHaveValue("")
    fireEvent.change(freeformVoice, { target: { value: "ManualVoice" } })
    fireEvent.click(screen.getByRole("button", { name: /save/i }))

    await waitFor(async () => expect(await savedSelection()).toMatchObject({
      backend: "gateway:company", model: "Vendor/Free-Form", voice: "ManualVoice", format: "wav", voiceMode: "manual"
    }))
  })

  it("restores the model and manual voice together when returning to a backend", async () => {
    await renderSettings()

    await selectAntOption("tldw TTS backend", "Company Speech")
    await selectAntOption("tldw TTS model", "Vendor/Free-Form")

    const freeformVoice = await screen.findByLabelText("tldw TTS voice")
    expect(freeformVoice).toBeRequired()
    expect(freeformVoice).toHaveValue("")
    fireEvent.change(freeformVoice, { target: { value: "ManualVoice" } })

    await selectAntOption("tldw TTS backend", "Backup Speech")
    await selectAntOption("tldw TTS backend", "Company Speech")

    fireEvent.click(screen.getByRole("button", { name: /save/i }))
    await waitFor(async () => expect(await savedSelection()).toMatchObject({
      backend: "gateway:company", model: "Vendor/Free-Form", voice: "ManualVoice", voiceMode: "manual"
    }))
  })

  it("shows sanitized possible fallback targets without authority details", async () => {
    fetchTtsProvidersMock.mockResolvedValue({
      ...explicitBackendCatalog,
      providers: {
        ...explicitBackendCatalog.providers,
        "gateway:company": {
          ...explicitBackendCatalog.providers["gateway:company"],
          fallback: {
            available: true,
            targets: [
              "openrouter",
              "gateway:backup",
              "https://private-gateway.invalid",
              "credential:user-api-key",
              " gateway:spaced",
              "gateway:spaced ",
              "OpenRouter",
              "gateway:Backup",
              "gateway:bad_slug",
              `gateway:${"a".repeat(64)}`
            ]
          }
        }
      }
    })
    await renderSettings()

    await selectAntOption("tldw TTS backend", "Company Speech")

    const disclosure = await screen.findByText(/^Possible fallback targets:/)
    expect(disclosure).toHaveTextContent(
      /^Possible fallback targets: openrouter, gateway:backup$/
    )
    expect(disclosure).not.toHaveTextContent("private-gateway")
    expect(disclosure).not.toHaveTextContent("credential")
    expect(disclosure).not.toHaveTextContent("spaced")
    expect(disclosure).not.toHaveTextContent("OpenRouter")
    expect(disclosure).not.toHaveTextContent("Backup")
    expect(disclosure).not.toHaveTextContent("bad_slug")
  })

  it("renders normalized malformed discovery without exposing authority fields", async () => {
    const { normalizeTtsProvidersResponse } = await vi.importActual<
      typeof import("@/services/tldw/audio-providers")
    >("@/services/tldw/audio-providers")
    const normalized = normalizeTtsProvidersResponse({
      providers: {
        "gateway:safe": {
          display_name: "Safe Speech",
          models: ["Safe/Model", null, 7],
          default_model: "Safe/Model",
          model_capabilities: {
            "Safe/Model": {
              voices: { unsafe: true },
              formats: "mp3",
              default_voice: { unsafe: true }
            }
          },
          fallback: {
            available: true,
            targets: ["openrouter", 42]
          },
          base_url: "https://private-gateway.invalid",
          credential_source: "user-api-key"
        }
      },
      voices: {},
      supports_explicit_backend: true
    })
    fetchTtsProvidersMock.mockResolvedValue(normalized)

    await renderSettings()
    await selectAntOption("tldw TTS backend", "Safe Speech")

    expect(await screen.findByLabelText("tldw TTS model")).toBeInTheDocument()
    expect(await screen.findByLabelText("tldw TTS voice")).toBeInTheDocument()
    expect(document.body).not.toHaveTextContent("private-gateway")
    expect(document.body).not.toHaveTextContent("user-api-key")
  })

  it("returns to automatic inference and saves the separate legacy entry", async () => {
    await renderSettings()

    await selectAntOption("tldw TTS backend", "Company Speech")
    await selectAntOption(
      "tldw TTS backend",
      "Automatic (legacy model inference)"
    )
    fireEvent.click(screen.getByRole("button", { name: /save/i }))

    await waitFor(async () => expect(await savedSelection()).toMatchObject({ backend: "legacy" }))
  })
})
