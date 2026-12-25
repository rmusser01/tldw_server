// @vitest-environment jsdom

import type { TtsPlaygroundSegment } from "@/hooks/useTtsPlayground"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { resolveServicePromptScope } from "@/services/service-prompts"
import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

type QueryOptions = {
  queryKey?: readonly unknown[]
}

type VoicePickerProps = React.ComponentProps<
  typeof import("../VoicePickerModal").VoicePickerModal
>

const updateStoredValue = (
  storageValues: Map<string, unknown>,
  key: string,
  defaultValue: unknown,
  nextValue: unknown
) => {
  const currentValue = storageValues.has(key)
    ? storageValues.get(key)
    : defaultValue
  const resolvedValue =
    typeof nextValue === "function"
      ? (nextValue as (current: unknown) => unknown)(currentValue)
      : nextValue
  storageValues.set(key, resolvedValue)
}

const createDeferred = <T,>(): {
  promise: Promise<T>
  resolve: (value: T) => void
  reject: (reason?: unknown) => void
} => {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((promiseResolve, promiseReject) => {
    resolve = promiseResolve
    reject = promiseReject
  })
  return { promise, resolve, reject }
}

const {
  invalidateQueriesMock,
  transcribeAudioMock,
  getTranscriptionModelsMock,
  getElevenLabsVoicesMock,
  getElevenLabsModelsMock,
  addRenderMock,
  generateSegmentsMock,
  clearSegmentsMock,
  ttsGeneratingRef,
  streamStartMock,
  streamAppendMock,
  streamFinishMock,
  setTTSSettingsMock,
  inferTldwProviderFromModelMock,
  resolveTtsProviderContextMock,
  isTimeoutLikeErrorMock,
  ttsSettingsRef,
  ttsProviderDataRef,
  ttsSegmentsRef,
  audioPresetControlPropsRef,
  tldwConfigRef,
  ttsAdvancedPropsRef,
  voicePickerPropsRef,
} =
  vi.hoisted(() => ({
    invalidateQueriesMock: vi.fn(),
    transcribeAudioMock: vi.fn(),
    getTranscriptionModelsMock: vi.fn(async () => ({
      all_models: ["whisper-1"],
    })),
    getElevenLabsVoicesMock: vi.fn(),
    getElevenLabsModelsMock: vi.fn(),
    addRenderMock: vi.fn(),
    generateSegmentsMock: vi.fn(async (): Promise<TtsPlaygroundSegment[]> => []),
    clearSegmentsMock: vi.fn(),
    ttsGeneratingRef: { current: false },
    streamStartMock: vi.fn(),
    streamAppendMock: vi.fn(),
    streamFinishMock: vi.fn(),
    setTTSSettingsMock: vi.fn(async () => undefined),
    inferTldwProviderFromModelMock: vi.fn(() => null),
    resolveTtsProviderContextMock: vi.fn(async (text: string) => ({ utterance: text })),
    isTimeoutLikeErrorMock: vi.fn(() => false),
    ttsSettingsRef: {
      current: {
        ttsProvider: "",
        ttsEnabled: true,
        tldwTtsSpeed: 1,
        tldwTtsStreaming: false,
        responseSplitting: "punctuation",
      } as any,
    },
    ttsProviderDataRef: {
      current: {
        hasAudio: true,
        catalogScope: { key: [0, null, null], revision: 0, ready: true },
        providersInfo: {
          providers: {
            browser: {
              supports_streaming: false,
            },
          },
          voices: {},
        },
        tldwTtsModels: [],
        tldwVoiceCatalog: [],
        elevenLabsData: null,
        elevenLabsLoading: false,
        elevenLabsError: null,
        ffmpegAvailable: true,
        refetchElevenLabs: vi.fn(),
      } as any,
    },
    ttsSegmentsRef: {
      current: [] as any[],
    },
    audioPresetControlPropsRef: {
      current: null as null | {
        kind: string
        currentConfig: Record<string, unknown>
        onApply: (config: Record<string, unknown>, preset: any) => void
      },
    },
    tldwConfigRef: {
      current: {
        serverUrl: "http://127.0.0.1:8000",
        authMode: "single-user",
        apiKey: "test-key",
      } as Record<string, unknown>,
    },
    ttsAdvancedPropsRef: { current: null as any },
    voicePickerPropsRef: { current: null as VoicePickerProps | null },
  }))

const { storageValues, setSpeechModeMock, setSpeechHistoryMock, tMock } = vi.hoisted(() => ({
  storageValues: new Map<string, unknown>(),
  setSpeechModeMock: vi.fn(),
  setSpeechHistoryMock: vi.fn(),
  tMock: vi.fn((key: string, fallback = key, values: Record<string, string> = {}) =>
    fallback.replace(/{{(\w+)}}/g, (placeholder, property) => values[property] ?? placeholder)),
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: tMock,
  }),
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, defaultValue: unknown) => {
    if (key === "speechPlaygroundMode") {
      return [
        storageValues.has(key) ? storageValues.get(key) : defaultValue,
        (nextValue: unknown) => {
          setSpeechModeMock(nextValue)
          updateStoredValue(storageValues, key, defaultValue, nextValue)
        },
        { isLoading: false }
      ] as const
    }
    if (key === "speechPlaygroundHistory") {
      return [
        storageValues.has(key) ? storageValues.get(key) : defaultValue,
        (nextValue: unknown) => {
          setSpeechHistoryMock(nextValue)
          updateStoredValue(storageValues, key, defaultValue, nextValue)
        },
        { isLoading: false }
      ] as const
    }
    return [
      storageValues.has(key) ? storageValues.get(key) : defaultValue,
      (nextValue: unknown) =>
        updateStoredValue(storageValues, key, defaultValue, nextValue),
      { isLoading: false }
    ] as const
  },
}))

vi.mock("@tanstack/react-query", () => ({
  useQueryClient: () => ({
    invalidateQueries: invalidateQueriesMock,
    setQueryData: vi.fn()
  }),
  useQuery: vi.fn((options: QueryOptions | undefined) => {
    if (options?.queryKey?.[0] === "fetchTTSSettings") {
      return {
        data: ttsSettingsRef.current,
        isLoading: false,
      }
    }
    if (options?.queryKey?.[0] === "tts-playground-preferences") {
      const settings = ttsSettingsRef.current
      const active = {
        backend: settings.tldwTtsBackend || "legacy",
        model: settings.tldwTtsModel || "KittenML/kitten-tts-nano-0.8",
        voice: settings.tldwTtsVoice || "Bella", voiceMode: "manual",
        format: settings.tldwTtsResponseFormat || "mp3", allowFallback: true
      }
      return { data: {
        playground: { record: null, scope: ttsProviderDataRef.current.catalogScope.key, surface: "playground",
          expected: null, removalEpoch: 0 },
        settings: { record: { version: 1, active, entries: [active] } }
      } }
    }
    return {
      data: [],
      isLoading: false,
    }
  }),
}))

vi.mock("@/hooks/useTtsCatalogScope", async (original) => ({
  ...await original<typeof import("@/hooks/useTtsCatalogScope")>(),
  useTtsCatalogScope: () => ttsProviderDataRef.current.catalogScope
}))

vi.mock("@/components/Common/PageShell", () => ({
  PageShell: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="speech-page-shell">{children}</div>
  ),
}))

vi.mock("react-router-dom", () => ({
  Link: ({
    to,
    children,
    ...props
  }: {
    to: string
    children: React.ReactNode
  }) => (
    <a href={to} {...props}>
      {children}
    </a>
  ),
}))

vi.mock("@/components/Common/WaveformCanvas", () => ({
  default: () => <div data-testid="waveform-canvas" />,
}))

vi.mock("@/components/Common/TtsJobProgress", () => ({
  TtsJobProgress: () => <div data-testid="tts-job-progress" />,
}))

vi.mock("@/components/Common/LongformDraftEditor", () => ({
  LongformDraftEditor: () => <div data-testid="longform-draft-editor" />,
}))

vi.mock("@/components/Common/CharacterProgressBar", () => ({
  CharacterProgressBar: () => <div data-testid="character-progress-bar" />,
}))

vi.mock("@/components/Option/Speech/TtsProviderStrip", () => ({
  TtsProviderStrip: (props: { provider: string }) => (
    <div data-testid="tts-provider-strip" data-provider={props.provider} />
  ),
}))

vi.mock("@/components/Option/Speech/TtsStickyActionBar", () => ({
  TtsStickyActionBar: ({
    onAddRender,
    onPlay,
    onStop,
    isStopDisabled,
    isPlayDisabled,
    playDisabledReason,
    provider,
    inspectorBadge,
    segmentCount,
  }: {
    onAddRender?: () => void
    onPlay?: () => void
    onStop?: () => void
    isStopDisabled?: boolean
    isPlayDisabled?: boolean
    playDisabledReason?: string | null
    provider?: string
    inspectorBadge?: string
    segmentCount?: number
  }) => (
    <div
      data-testid="tts-sticky-action-bar"
      data-provider={provider}
      data-inspector-badge={inspectorBadge}
      data-segment-count={String(segmentCount ?? 0)}
    >
      <button type="button" data-testid="tts-add-render" onClick={onAddRender}>
        Add render
      </button>
      <button
        type="button"
        data-testid="tts-play-button"
        disabled={Boolean(isPlayDisabled)}
        onClick={onPlay}
      >
        Play
      </button>
      <button type="button" disabled={Boolean(isStopDisabled)} onClick={onStop}>
        Stop
      </button>
      {playDisabledReason && (
        <p data-testid="tts-play-disabled-reason">{playDisabledReason}</p>
      )}
    </div>
  ),
}))

vi.mock("@/components/Option/Speech/TtsInspectorPanel", () => ({
  TtsInspectorPanel: ({
    voiceTab,
    outputTab,
    advancedTab,
  }: {
    voiceTab?: React.ReactNode
    outputTab?: React.ReactNode
    advancedTab?: React.ReactNode
  }) => (
    <div data-testid="tts-inspector-panel">
      <div data-testid="tts-inspector-voice-content">{voiceTab}</div>
      <div data-testid="tts-inspector-output-content">{outputTab}</div>
      <div data-testid="tts-inspector-advanced-content">{advancedTab}</div>
    </div>
  ),
}))

vi.mock("@/components/Option/Speech/TtsVoiceTab", () => ({
  TtsVoiceTab: ({
    previewDisabledReason, backend, backendOptions, onBackendChange
  }: React.ComponentProps<typeof import("../TtsVoiceTab").TtsVoiceTab>) => (
    <div data-testid="tts-voice-tab">
      tts-voice-tab
      {backendOptions && (
        <select aria-label="Speech TTS backend" value={backend || ""} onChange={(event) => onBackendChange?.(event.target.value)}>
          {backendOptions.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
        </select>
      )}
      <button data-testid="tts-preview-button" disabled={Boolean(previewDisabledReason)}>Preview</button>
    </div>
  ),
}))

vi.mock("@/components/Option/Speech/TtsOutputTab", () => ({
  TtsOutputTab: () => <div data-testid="tts-output-tab">tts-output-tab</div>,
}))

vi.mock("@/components/Option/Speech/TtsAdvancedTab", () => ({
  TtsAdvancedTab: (props: any) => {
    ttsAdvancedPropsRef.current = props
    return (
      <div data-testid="tts-advanced-tab">
        tts-advanced-tab
        <label>
          Allow configured fallback
          <input
            aria-label="Allow configured fallback"
            type="checkbox"
            checked={props.allowFallback}
            onChange={(event) => props.onAllowFallbackChange(event.target.checked)}
          />
        </label>
      </div>
    )
  },
}))

vi.mock("@/components/Option/Speech/VoiceMixer", () => ({
  VoiceMixer: () => <div data-testid="voice-mixer" />
}))

vi.mock("@/components/Option/TTS/VoiceCloningManager", () => ({
  VoiceCloningManager: () => <div data-testid="voice-cloning-manager" />,
}))

vi.mock("@/components/Option/Speech/RenderStrip", () => ({
  RenderStrip: () => <div data-testid="render-strip" />,
}))

vi.mock("@/components/Option/Audio/AudioPresetControls", () => ({
  AudioPresetControls: (props: {
    kind: string
    currentConfig: Record<string, unknown>
    onApply: (config: Record<string, unknown>, preset: any) => void
  }) => {
    audioPresetControlPropsRef.current = props
    return (
      <button
        type="button"
        data-testid={`${props.kind}-preset-controls`}
        onClick={() =>
          props.onApply(
            {
              provider: " openai ",
              model: " gpt-4o-mini-tts ",
              voice: " verse ",
              response_format: " opus ",
              speed: 1.2,
              response_splitting: "paragraph",
              streaming: false
            },
            { id: "preset-1", name: "OpenAI verse" }
          )
        }
      >
        Apply mock {props.kind} preset
      </button>
    )
  },
}))

vi.mock("@/components/Option/Speech/VoicePickerModal", () => ({
  VoicePickerModal: (props: VoicePickerProps) => {
    voicePickerPropsRef.current = props
    return <div data-testid="voice-picker-modal" />
  },
}))

vi.mock("@/hooks/useTtsPlayground", () => ({
  TTS_PRESETS: {
    balanced: {
      label: "Balanced",
      value: "balanced",
    },
  },
  useTtsPlayground: () => ({
    segments: ttsSegmentsRef.current,
    isGenerating: ttsGeneratingRef.current,
    generateSegments: generateSegmentsMock,
    clearSegments: clearSegmentsMock,
    setSegments: vi.fn(),
  }),
}))

vi.mock("@/hooks/useStreamingAudioPlayer", () => ({
  useStreamingAudioPlayer: () => ({
    start: streamStartMock,
    append: streamAppendMock,
    finish: streamFinishMock,
    stop: vi.fn(),
    state: "idle",
    getBufferedBlob: vi.fn(() => null),
  }),
}))

vi.mock("@/hooks/useTtsProviderData", () => ({
  OPENAI_TTS_MODELS: ["tts-1"],
  OPENAI_TTS_VOICES: {
    "tts-1": [{ label: "Alloy", value: "alloy" }],
  },
  useTtsProviderData: () => ttsProviderDataRef.current,
}))

const resetTtsProviderData = () => {
  const revision = getAuthConnectionRevision()
  ttsProviderDataRef.current = {
    hasAudio: true,
    catalogScope: { key: [revision, null, null], revision, ready: true },
    providersInfo: {
      providers: {
        browser: {
          supports_streaming: false,
        },
      },
      voices: {},
    },
    tldwTtsModels: [],
    tldwVoiceCatalog: [],
    elevenLabsData: null,
    elevenLabsLoading: false,
    elevenLabsError: null,
    ffmpegAvailable: true,
    refetchElevenLabs: vi.fn(),
  }
}

vi.mock("@/hooks/useMultiRenderState", () => ({
  useMultiRenderState: () => ({
    renders: [],
    hasReady: false,
    hasIdle: false,
    playingId: null,
    addRender: addRenderMock,
    updateConfig: vi.fn(),
    generateAll: vi.fn(async () => undefined),
    playAllSequentially: vi.fn(),
    clearAll: vi.fn(),
    generateRender: vi.fn(async () => undefined),
    removeRender: vi.fn(),
    startPlaying: vi.fn(),
    stopPlaying: vi.fn(),
    handleStripEnded: vi.fn(),
  }),
}))

vi.mock("@/services/tts-provider", () => ({
  inferTldwProviderFromModel: inferTldwProviderFromModelMock,
  resolveTtsProviderContext: resolveTtsProviderContextMock,
}))

vi.mock("@/services/tts-providers", () => ({
  getTtsProviderLabel: vi.fn((provider?: string) => provider || "browser"),
}))

vi.mock("@/services/tts", () => ({
  getTTSProvider: vi.fn(async () => "tldw"),
  getTTSSettings: vi.fn(async () => ttsSettingsRef.current),
  setTTSSettings: setTTSSettingsMock,
  SUPPORTED_TLDW_TTS_FORMATS: ["mp3"],
  setTldwTTSSpeed: vi.fn(),
  setTldwTTSResponseFormat: vi.fn(),
  setTldwTTSStreamingEnabled: vi.fn(),
  setResponseSplitting: vi.fn(),
  DEFAULT_TTS_PROVIDER: "tldw",
  DEFAULT_TLDW_TTS_MODEL: "KittenML/kitten-tts-nano-0.8",
  DEFAULT_TLDW_TTS_VOICE: "Bella",
}))

vi.mock("@/services/elevenlabs", () => ({
  getVoices: getElevenLabsVoicesMock,
  getModels: getElevenLabsModelsMock,
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getTranscriptionModels: getTranscriptionModelsMock,
    transcribeAudio: transcribeAudioMock,
    createNote: vi.fn(async () => undefined),
    getConfig: vi.fn(async () => tldwConfigRef.current),
    createTtsJob: vi.fn(),
    streamAudioJobProgress: vi.fn(),
    getTtsJobArtifacts: vi.fn(),
    downloadOutput: vi.fn(),
  },
}))

vi.mock("@/services/service-prompts", async (original) => ({
  ...await original<typeof import("@/services/service-prompts")>(),
  resolveServicePromptScope: vi.fn()
}))

vi.mock("@/utils/clipboard", () => ({
  copyToClipboard: vi.fn(async () => true),
}))

vi.mock("@/utils/tts", () => ({
  estimateTtsDurationSeconds: vi.fn(() => 1),
  splitMessageContent: vi.fn((text: string) => [text]),
}))

vi.mock("@/utils/markdown-to-text", () => ({
  markdownToText: vi.fn((text: string) => text),
}))

vi.mock("@/utils/request-timeout", () => ({
  isTimeoutLikeError: isTimeoutLikeErrorMock,
}))

vi.mock("@/utils/template-guards", () => ({
  withTemplateFallback: vi.fn((_template: string, fallback: string) => fallback),
}))

vi.mock("@/services/tldw/voice-cloning", () => ({
  listCustomVoices: vi.fn(async () => []),
}))

vi.mock("@/services/tldw/tts-provider-keys", () => ({
  normalizeTtsProviderKey: vi.fn((value?: string) => value || ""),
  toServerTtsProviderKey: vi.fn((value?: string) => value || ""),
}))

import SpeechPlaygroundPage from "../SpeechPlaygroundPage"

describe("SpeechPlaygroundPage", () => {
  it.each(["single-user", "multi-user", "cookie-session", "quickstart-manual", "auth-rejected"] as const)("handles TTS socket startup and navigation for %s", async (auth) => {
    const sockets: TestSocket[] = []
    class TestSocket {
      binaryType = "arraybuffer"
      onopen: (() => void) | null = null
      onmessage: ((event: { data: ArrayBuffer | string }) => void) | null = null
      onclose: (() => void) | null = null
      onerror: (() => void) | null = null
      close = vi.fn()
      send = vi.fn()
      constructor(readonly url: string) { sockets.push(this) }
    }
    vi.stubGlobal("WebSocket", TestSocket)
    ttsSettingsRef.current = { ...ttsSettingsRef.current, ttsProvider: "tldw", tldwTtsStreaming: true }
    inferTldwProviderFromModelMock.mockReturnValue("kokoro")
    ttsProviderDataRef.current.providersInfo = { providers: { kokoro: { supports_streaming: true, formats: ["mp3"] } }, voices: { kokoro: [{ id: "Bella", name: "Bella" }] } }
    try {
      if (auth === "cookie-session") {
        vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
        tldwConfigRef.current = {
          serverUrl: window.location.origin,
          authMode: "single-user",
          authSource: "cookie-session",
        }
      } else if (auth === "multi-user") {
        tldwConfigRef.current = {
          serverUrl: "http://127.0.0.1:8000",
          authMode: "multi-user",
          accessToken: "test-access-token",
        }
      } else if (auth === "quickstart-manual") {
        vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "quickstart")
        tldwConfigRef.current = {
          serverUrl: "https://configured-api.example",
          authMode: "single-user",
          apiKey: "test-key",
        }
      }
      const view = render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
      fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), { target: { value: "Speech that is still streaming." } })
      await waitFor(() => expect(screen.getByTestId("tts-play-button")).toBeEnabled())
      fireEvent.click(screen.getByTestId("tts-play-button"))
      await waitFor(() => expect(sockets).toHaveLength(1))
      expect(new URL(sockets[0].url).search).toBe("")
      if (auth === "quickstart-manual") {
        expect(new URL(sockets[0].url).origin).toBe("wss://configured-api.example")
      }
      const context = createDeferred<{ utterance: string }>()
      resolveTtsProviderContextMock.mockReturnValueOnce(context.promise)
      await act(async () => { sockets[0].onopen?.() })
      const sentFrames = () => sockets[0].send.mock.calls.map(([frame]) => JSON.parse(frame))
      expect(sentFrames().map(({ type }) => type)).toEqual(auth === "cookie-session" ? [] : ["auth"])
      if (auth !== "cookie-session") {
        expect(sentFrames()[0]).toEqual({ type: "auth", token: auth === "multi-user" ? "test-access-token" : "test-key" })
      }
      if (auth === "auth-rejected") {
        act(() => sockets[0].onmessage?.({
          data: JSON.stringify({ type: "error", message: "Authentication failed" })
        }))
      }
      await act(async () => { context.resolve({ utterance: "Prepared speech." }) })
      if (auth === "auth-rejected") {
        expect(sentFrames().map(({ type }) => type)).toEqual(["auth"])
        expect(streamStartMock).not.toHaveBeenCalled()
      } else {
        expect(sentFrames().at(-1)).toMatchObject({ type: "prompt", text: "Prepared speech." })
      }
      const lateMessage = sockets[0].onmessage
      const lateClose = sockets[0].onclose
      view.unmount()
      expect(sockets[0].close).toHaveBeenCalledOnce()
      expect(sockets[0].onmessage).toBeNull()
      act(() => { lateMessage?.({ data: new ArrayBuffer(100) }); lateClose?.() })
      expect(streamAppendMock).not.toHaveBeenCalled()
      expect(streamFinishMock).not.toHaveBeenCalled()
    } finally {
      vi.unstubAllGlobals()
      vi.unstubAllEnvs()
    }
  })

  beforeEach((): void => {
    vi.clearAllMocks()
    invalidateQueriesMock.mockReset()
    transcribeAudioMock.mockReset()
    getTranscriptionModelsMock.mockClear()
    getElevenLabsVoicesMock.mockReset()
    getElevenLabsModelsMock.mockReset()
    addRenderMock.mockReset()
    ttsGeneratingRef.current = false
    clearSegmentsMock.mockReset()
    generateSegmentsMock.mockReset()
    generateSegmentsMock.mockResolvedValue([])
    setTTSSettingsMock.mockClear()
    audioPresetControlPropsRef.current = null
    ttsAdvancedPropsRef.current = null
    voicePickerPropsRef.current = null
    inferTldwProviderFromModelMock.mockReset()
    inferTldwProviderFromModelMock.mockReturnValue(null)
    resolveTtsProviderContextMock.mockReset().mockImplementation(async (text: string) => ({ utterance: text }))
    isTimeoutLikeErrorMock.mockReset()
    isTimeoutLikeErrorMock.mockReturnValue(false)
    resetTtsProviderData()
    ttsSegmentsRef.current = []
    ttsSettingsRef.current = {
      ttsProvider: "",
      ttsEnabled: true,
      tldwTtsSpeed: 1,
      tldwTtsStreaming: false,
      responseSplitting: "punctuation",
    }
    tldwConfigRef.current = {
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user",
      apiKey: "test-key",
    }
    storageValues.clear()
    localStorage.clear()
    storageValues.set("speechPlaygroundMode", "roundtrip")
    storageValues.set("speechPlaygroundHistory", [])
    setSpeechModeMock.mockReset()
    setSpeechHistoryMock.mockReset()
    tMock.mockClear()
  })

  it.each([false, true])("B04 Stop cancels pending synthesis with prior audio %s", (hasPriorAudio): void => {
    ttsGeneratingRef.current = true
    ttsSegmentsRef.current = hasPriorAudio
      ? [{ id: "prior", index: 0, text: "Prior", source: "generated" }]
      : []
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    const stop = screen.getByRole("button", { name: "Stop" })
    expect(stop).toBeEnabled()
    fireEvent.click(stop)
    expect(clearSegmentsMock).toHaveBeenCalledOnce()
  })

  it("B04 cancelled caller cannot overwrite settings saved by a later retry", async (): Promise<void> => {
    const cancelled = createDeferred<TtsPlaygroundSegment[]>()
    const retried = createDeferred<TtsPlaygroundSegment[]>()
    generateSegmentsMock.mockImplementationOnce(() => cancelled.promise)
    generateSegmentsMock.mockImplementationOnce(() => retried.promise)
    ttsSettingsRef.current = { ...ttsSettingsRef.current, ttsProvider: "browser", voice: "old" }
    const view = render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), { target: { value: "Cancelled speech" } })
    fireEvent.click(screen.getByTestId("tts-play-button"))
    await waitFor(() => expect(generateSegmentsMock).toHaveBeenCalledTimes(1))
    ttsGeneratingRef.current = true
    clearSegmentsMock.mockClear()
    view.rerender(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    const stop = screen.getByRole("button", { name: "Stop" })
    expect(stop).toBeEnabled()
    fireEvent.click(stop)
    expect(clearSegmentsMock).toHaveBeenCalledOnce()

    ttsGeneratingRef.current = false
    ttsSettingsRef.current = { ...ttsSettingsRef.current, voice: "new" }
    view.rerender(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    fireEvent.click(screen.getByTestId("tts-play-button"))
    await waitFor(() => expect(generateSegmentsMock).toHaveBeenCalledTimes(2))
    await act(async () => { retried.resolve([{ id: "retry", index: 0, text: "Retry", source: "browser" }]) })
    expect(setTTSSettingsMock).toHaveBeenLastCalledWith(expect.objectContaining({ voice: "new" }))
    setTTSSettingsMock.mockClear()
    setSpeechHistoryMock.mockClear()
    await act(async () => { cancelled.resolve([]) })
    expect(setTTSSettingsMock).not.toHaveBeenCalled()
    expect(setSpeechHistoryMock).not.toHaveBeenCalled()
  })

  it("B04 Stop preserves completed audio when generation is idle", (): void => {
    ttsSegmentsRef.current = [{ id: "completed", index: 0, text: "Completed", source: "generated" }]
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.click(screen.getByRole("button", { name: "Stop" }))
    expect(clearSegmentsMock).not.toHaveBeenCalled()
  })

  it("uses only render fields when a voice selection includes credentials", (): void => {
    render(<SpeechPlaygroundPage />)
    const selection = {
      provider: "tldw",
      backend: "kokoro",
      voice: "af_heart",
      model: "kokoro-v1",
      apiKey: "fixture-secret",
      credentials: { token: "fixture-token" },
    }

    act(() => {
      voicePickerPropsRef.current!.onSelect(selection)
    })

    expect(localStorage.getItem("tts-last-render-config")).toBeNull()
    expect(addRenderMock).toHaveBeenCalledWith(expect.objectContaining({
      provider: "tldw", voice: "af_heart", model: "kokoro-v1"
    }))
    expect(JSON.stringify(addRenderMock.mock.calls)).not.toContain("fixture-secret")
    expect(JSON.stringify(addRenderMock.mock.calls)).not.toContain("fixture-token")
  })

  it("renders without triggering a temporal dead zone error", (): void => {
    render(<SpeechPlaygroundPage />)

    expect(screen.getByTestId("speech-page-shell")).toBeInTheDocument()
    expect(
      screen.getByRole("heading", { level: 1, name: "Speech Playground" })
    ).toBeInTheDocument()
  })

  it("shows the missing-token recovery for a stale advanced cookie marker", async (): Promise<void> => {
    const originalDeploymentMode = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
    process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = "advanced"
    tldwConfigRef.current = {
      serverUrl: "https://api.example.test",
      authMode: "single-user",
      authSource: "cookie-session",
    }
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "tldw",
      tldwTtsStreaming: true,
      tldwTtsResponseFormat: "mp3",
    }
    inferTldwProviderFromModelMock.mockReturnValue("kokoro")
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      providersInfo: {
        providers: {
          kokoro: {
            provider_name: "Kokoro",
            supports_streaming: true,
            formats: ["mp3"],
          },
        },
        voices: {
          kokoro: [{ id: "Bella", name: "Bella" }],
        },
      },
    }

    try {
      render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
      fireEvent.change(
        screen.getByLabelText("Enter some text to hear it spoken."),
        { target: { value: "Speak this sentence." } }
      )
      await waitFor(() => {
        expect(screen.getByTestId("tts-play-button")).toBeEnabled()
      })
      fireEvent.click(screen.getByTestId("tts-play-button"))

      expect(
        await screen.findByText(
          "Open Settings -> Speech, check the selected provider credentials, and retry."
        )
      ).toBeInTheDocument()
    } finally {
      if (originalDeploymentMode === undefined) {
        delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE
      } else {
        process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = originalDeploymentMode
      }
    }
  })

  it("passes the resolved provider to the tldw strip when the stored provider is empty", (): void => {
    render(<SpeechPlaygroundPage />)

    expect(screen.getByTestId("tts-provider-strip")).toHaveAttribute(
      "data-provider",
      "tldw"
    )
  })

  it("hides the mode switcher and STT region when locked to listen mode", (): void => {
    storageValues.set("speechPlaygroundMode", "speak")

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.queryByText("Mode")).not.toBeInTheDocument()
    expect(screen.queryByText("Current transcription model")).not.toBeInTheDocument()
    expect(screen.getByTestId("tts-provider-strip")).toBeInTheDocument()
    expect(getTranscriptionModelsMock).not.toHaveBeenCalled()
  })

  it("adds OpenAI render strips with OpenAI model and voice defaults", (): void => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "openai",
      openAITTSModel: "gpt-4o-mini-tts",
      openAITTSVoice: "alloy",
      tldwTtsModel: "KittenML/kitten-tts-nano-0.8",
      tldwTtsVoice: "Bella",
      tldwTtsResponseFormat: "mp3",
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.click(screen.getByTestId("tts-add-render"))

    expect(addRenderMock).toHaveBeenCalledWith(
      expect.objectContaining({
        provider: "openai",
        model: "gpt-4o-mini-tts",
        voice: "alloy",
      })
    )
    expect(addRenderMock).not.toHaveBeenCalledWith(
      expect.objectContaining({
        provider: "openai",
        model: "KittenML/kitten-tts-nano-0.8",
        voice: "Bella",
      })
    )
  })

  it("uses a Kokoro mixer choice in the active playground selection", () => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "tldw",
      tldwTtsModel: "kokoro",
      tldwTtsVoice: "Bella",
    }
    inferTldwProviderFromModelMock.mockReturnValue("kokoro")
    ttsProviderDataRef.current.providersInfo = {
      providers: { kokoro: { formats: ["mp3"] } },
      voices: { kokoro: [{ id: "Bella", name: "Bella" }] },
    }
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    act(() => ttsAdvancedPropsRef.current.voiceMixerContent.props.onUseVoice("mix:starter-grace"))

    expect(audioPresetControlPropsRef.current?.currentConfig).toMatchObject({
      voice: "mix:starter-grace",
    })
  })

  it("persists explicit gateway settings through renders, presets, and buffered generation", async (): Promise<void> => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "tldw",
      tldwTtsBackend: "gateway:primary",
      tldwTtsModel: "SpeechModel",
      tldwTtsVoice: "narrator",
      tldwTtsResponseFormat: "mp3"
    }
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      providersInfo: {
        supports_explicit_backend: true,
        providers: {
          "gateway:primary": {
            display_name: "Primary gateway",
            models: ["SpeechModel"],
            supports_streaming: false
          }
        },
        voices: {
          "gateway:primary": [{ id: "narrator", name: "Narrator" }]
        }
      },
      tldwTtsModels: [{ id: "SpeechModel", label: "SpeechModel" }],
      tldwVoiceCatalog: [{ id: "narrator", name: "Narrator" }]
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.getByLabelText("Allow configured fallback")).toBeChecked()
    expect(audioPresetControlPropsRef.current?.currentConfig).toMatchObject({
      backend: "gateway:primary",
      allow_fallback: true
    })

    fireEvent.click(screen.getByTestId("tts-add-render"))
    expect(addRenderMock).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: "gateway:primary",
        allowFallback: true
      })
    )

    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "Gateway narration" }
    })
    fireEvent.click(screen.getByTestId("tts-play-button"))

    await waitFor(() => {
      expect(generateSegmentsMock).toHaveBeenCalledWith(
        "Gateway narration",
        expect.objectContaining({
          tldwBackend: "gateway:primary",
          tldwAllowFallback: true
        })
      )
    })
  })

  it("shows actual gateway and fallback provenance for generated audio", (): void => {
    ttsSegmentsRef.current = [
      {
        id: "segment-1",
        text: "Gateway narration",
        url: "blob:gateway",
        format: "mp3",
        requestedBackend: "gateway:primary",
        actualBackend: "gateway:backup",
        fallbackUsed: true
      }
    ]

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.getByText("Requested gateway:primary")).toBeInTheDocument()
    expect(screen.getByText("Actual gateway:backup")).toBeInTheDocument()
    expect(screen.getByText("Fallback used")).toBeInTheDocument()
  })

  it("renders a preset's exact listed voice without making it a remembered choice", async () => {
    ttsSettingsRef.current = { ...ttsSettingsRef.current, ttsProvider: "tldw",
      tldwTtsBackend: "openrouter", tldwTtsModel: "Vendor/Exact", tldwTtsVoice: "Narrator" }
    ttsProviderDataRef.current.providersInfo = {
      supports_explicit_backend: true, voices: {}, providers: { openrouter: {
        models: ["Vendor/Exact"], model_capabilities: { "Vendor/Exact": {
          voices: ["Narrator", "Guide"], default_voice: "Narrator", allows_manual_voice: false, formats: ["mp3", "wav"]
        } }
      } }
    }
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    await act(async () => audioPresetControlPropsRef.current?.onApply({
      provider: "tldw", backend: "openrouter", model: "Vendor/Exact", voice: "Guide", response_format: "wav"
    }, { id: "preset-gateway", name: "Guide preset" }))
    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), { target: { value: "Read the guide" } })
    fireEvent.click(screen.getByTestId("tts-play-button"))
    await waitFor(() => expect(generateSegmentsMock).toHaveBeenCalledWith("Read the guide", expect.objectContaining({
      tldwBackend: "openrouter", tldwVoice: "Guide", tldwResponseFormat: "wav"
    })))
    fireEvent.change(screen.getByLabelText("Speech TTS backend"), { target: { value: "" } })
    fireEvent.change(screen.getByLabelText("Speech TTS backend"), { target: { value: "openrouter" } })
    expect(audioPresetControlPropsRef.current?.currentConfig).toMatchObject({ voice: "Narrator" })
  })

  it("does not submit a long render if its account changes during text preparation", async () => {
    ttsSettingsRef.current = { ...ttsSettingsRef.current, ttsProvider: "tldw" }
    ttsProviderDataRef.current.providersInfo = {
      providers: { kitten_tts: { models: ["KittenML/kitten-tts-nano-0.8"] } },
      voices: { kitten_tts: [{ id: "Bella", name: "Bella" }] }
    }
    inferTldwProviderFromModelMock.mockReturnValue("kitten_tts")
    const context = createDeferred<{ utterance: string }>()
    resolveTtsProviderContextMock.mockReturnValueOnce(context.promise)
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    act(() => ttsAdvancedPropsRef.current?.onTtsJobChange(true))
    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), { target: { value: "Account A text" } })
    expect(screen.getByTestId("tts-play-button")).toBeEnabled()
    fireEvent.click(screen.getByTestId("tts-play-button"))
    await waitFor(() => expect(resolveTtsProviderContextMock).toHaveBeenCalledWith("Account A text", expect.anything()))
    await act(async () => {
      window.dispatchEvent(new Event("tldw:auth-principal-changed"))
      context.resolve({ utterance: "Account A text" })
    })
    expect(tldwClient.createTtsJob).not.toHaveBeenCalled()
  })

  it("binds a long render and its artifacts to the same verified account", async () => {
    ttsSettingsRef.current = { ...ttsSettingsRef.current, ttsProvider: "tldw" }
    ttsProviderDataRef.current.providersInfo = {
      providers: { kitten_tts: { models: ["KittenML/kitten-tts-nano-0.8"] } },
      voices: { kitten_tts: [{ id: "Bella", name: "Bella" }] }
    }
    inferTldwProviderFromModelMock.mockReturnValue("kitten_tts")
    const requestScope = { config: { serverUrl: "https://speech.example.test", authMode: "multi-user" as const },
      userId: "alice", scopeKey: "scope-a", clientPrincipalVerified: true }
    vi.mocked(resolveServicePromptScope).mockResolvedValueOnce(requestScope)
    vi.mocked(tldwClient.createTtsJob).mockResolvedValueOnce({ job_id: 17, status: "running" })
    vi.mocked(tldwClient.streamAudioJobProgress).mockImplementationOnce(async function* () { yield { event: "job.progress" } })
    vi.mocked(tldwClient.getTtsJobArtifacts).mockResolvedValueOnce({ job_id: 17, artifacts: [] })
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    act(() => ttsAdvancedPropsRef.current?.onTtsJobChange(true))
    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), { target: { value: "Account A text" } })
    fireEvent.click(screen.getByTestId("tts-play-button"))
    await waitFor(() => expect(tldwClient.getTtsJobArtifacts).toHaveBeenCalledWith(17, expect.objectContaining({ requestScope })))
    expect(tldwClient.createTtsJob).toHaveBeenCalledWith(expect.objectContaining({ input: "Account A text" }), expect.objectContaining({ requestScope }))
    expect(tldwClient.streamAudioJobProgress).toHaveBeenCalledWith(17, expect.objectContaining({ requestScope }))
  })

  it("uses TTS-specific page copy and history controls when locked to listen mode", (): void => {
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(
      screen.getByRole("heading", { level: 1, name: "Text to Speech" })
    ).toBeInTheDocument()
    expect(screen.getByRole("status", { name: "TTS readiness" })).toHaveTextContent(
      "Browser local output: Ready"
    )
    expect(
      screen.getByText("Draft text, choose a voice, and generate audio in one place.")
    ).toBeInTheDocument()
    expect(screen.getByText("TTS history")).toBeInTheDocument()
    expect(screen.getByText("Generate audio to see TTS history here.")).toBeInTheDocument()
    expect(screen.queryByTestId("speech-history-type-filter")).not.toBeInTheDocument()
  })

  it("disables server TTS generation when the audio API is unavailable and preserves typed text", (): void => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "tldw",
      tldwTtsModel: "KittenML/kitten-tts-nano-0.8",
      tldwTtsVoice: "Bella",
    }
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      hasAudio: false,
      providersInfo: null,
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "Draft narration remains editable" },
    })

    expect(screen.getByTestId("tts-play-button")).toBeDisabled()
    expect(screen.getByTestId("tts-play-disabled-reason")).toHaveTextContent(
      "Open Settings -> Speech"
    )
    expect(screen.getByDisplayValue("Draft narration remains editable")).toBeInTheDocument()
  })

  it("renders a shared setup state when server TTS has no provider", (): void => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "tldw",
      tldwTtsModel: "KittenML/kitten-tts-nano-0.8",
      tldwTtsVoice: "Bella",
    }
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      hasAudio: false,
      providersInfo: null,
    }

    const { container } = render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    const statePanel = screen.getByTestId("speech-tts-no-provider-recovery")
    expect(statePanel).toHaveAttribute("data-ds-component", "StatePanel")
    expect(
      screen.getAllByText("No TTS provider detected on your server")
    ).toHaveLength(1)
    expect(within(statePanel).getByText(/Open Speech Settings/)).toBeInTheDocument()
    expect(within(statePanel).getByText(/Browser/)).toBeInTheDocument()
    expect(screen.getByTestId("tts-provider-strip")).toHaveAttribute(
      "data-provider",
      "tldw"
    )
    expect(screen.getByTestId("tts-play-button")).toBeDisabled()
    expect(container.querySelectorAll('[data-ds-component="Alert"]')).toHaveLength(0)
  })

  it.each([null, undefined])(
    "blocks server synthesis when provider data is unavailable (%s)",
    (providersInfo) => {
      inferTldwProviderFromModelMock.mockReturnValue("kitten_tts")
      ttsSettingsRef.current = {
        ...ttsSettingsRef.current,
        ttsProvider: "tldw",
        tldwTtsModel: "KittenML/kitten-tts-nano-0.8",
        tldwTtsVoice: "Bella"
      }
      ttsProviderDataRef.current = {
        ...ttsProviderDataRef.current,
        hasAudio: true,
        providersInfo
      }
      render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
      fireEvent.change(
        screen.getByLabelText("Enter some text to hear it spoken."),
        { target: { value: "Retain this narration." } }
      )
      expect(screen.getByTestId("tts-play-button")).toBeDisabled()
      expect(screen.getByTestId("tts-preview-button")).toBeDisabled()
      expect(screen.getByTestId("tts-play-disabled-reason")).toHaveTextContent(
        /provider/i
      )
      expect(
        screen.getByDisplayValue("Retain this narration.")
      ).toBeInTheDocument()
    }
  )

  it("offers a catalog retry after a failed load without dropping the speech draft", (): void => {
    ttsSettingsRef.current.ttsProvider = "tldw"
    const refetchTtsProviders = vi.fn()
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      providersInfo: undefined,
      providersLoading: false,
      providersError: new Error("Server unavailable"),
      refetchTtsProviders
    }
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "Retain this narration." }
    })

    expect(screen.getByTestId("tts-play-disabled-reason")).toHaveTextContent("Could not load speech providers")
    fireEvent.click(screen.getByRole("button", { name: "Retry speech catalog" }))
    expect(refetchTtsProviders).toHaveBeenCalledOnce()
    expect(screen.getByDisplayValue("Retain this narration.")).toBeInTheDocument()
  })

  it("disables server TTS generation when the selected provider is not reported", (): void => {
    inferTldwProviderFromModelMock.mockReturnValue("kitten_tts")
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "tldw",
      tldwTtsModel: "KittenML/kitten-tts-nano-0.8",
      tldwTtsVoice: "Bella",
    }
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      providersInfo: {
        providers: {},
        voices: {},
      },
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "Configured provider check" },
    })

    expect(screen.getByTestId("tts-play-button")).toBeDisabled()
    expect(screen.getByTestId("tts-play-disabled-reason")).toHaveTextContent(
      "choose a configured provider"
    )
  })

  it("disables server TTS generation when the selected provider has no voice catalog", (): void => {
    inferTldwProviderFromModelMock.mockReturnValue("kitten_tts")
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "tldw",
      tldwTtsModel: "KittenML/kitten-tts-nano-0.8",
      tldwTtsVoice: "Bella",
    }
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      providersInfo: {
        providers: {
          kitten_tts: {
            provider_name: "KittenTTS",
            formats: ["mp3"],
            supports_streaming: false,
          },
        },
        voices: {},
      },
      tldwVoiceCatalog: [],
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "Voice catalog stays in the draft" },
    })

    expect(screen.getByTestId("tts-play-button")).toBeDisabled()
    expect(screen.getByTestId("tts-play-disabled-reason")).toHaveTextContent(
      "No voices reported for KittenTTS"
    )
    expect(screen.getByDisplayValue("Voice catalog stays in the draft")).toBeInTheDocument()
  })

  it.each([
    { title: "manual voice with no suggestions", manual: true, voices: [], expectedVoice: "Manual/MiXeD" },
    { title: "voice outside an admin list", manual: false, voices: ["OnlyListed"], expectedVoice: "OnlyListed" }
  ])("reconciles $title for an explicit gateway", ({ manual, voices, expectedVoice }) => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current, ttsProvider: "tldw", tldwTtsBackend: "openrouter",
      tldwTtsModel: "Vendor/Exact", tldwTtsVoice: "Manual/MiXeD"
    }
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      providersInfo: { supports_explicit_backend: true, voices: {}, providers: {
        openrouter: { models: ["Vendor/Exact"], model_capabilities: {
          "Vendor/Exact": { allows_manual_voice: manual, voices, suggested_voices: [] }
        } }
      } }
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "A draft for a configured gateway" }
    })

    expect(screen.getByTestId("tts-play-button")).toBeEnabled()
    fireEvent.click(screen.getByTestId("tts-add-render"))
    expect(addRenderMock).toHaveBeenCalledWith(expect.objectContaining({ voice: expectedVoice }))
  })

  it.each(["tldw", "browser"])("compares authorized gateway prices with %s as the default", (provider) => {
    ttsSettingsRef.current.ttsProvider = provider
    const refetchTtsProviders = vi.fn()
    ttsProviderDataRef.current.refetchTtsProviders = refetchTtsProviders
    ttsProviderDataRef.current.providersInfo = {
      supports_explicit_backend: true, voices: {}, providers: {
        "gateway:priced": {
          models: ["Vendor/Exact"],
          model_capabilities: {
            "Vendor/Exact": { pricing: {
              currency: "USD", basis: "input_character", rate: "0.016", per: 1000,
              status: "comparable", source: "configuration", freshness: "configured",
              fetched_at: null, fresh_until: null, stale_until: null
            } },
            "Vendor/Denied": { pricing: {
              currency: "USD", basis: "input_character", rate: "0", per: 1000,
              status: "comparable", source: "configuration", freshness: "configured",
              fetched_at: null, fresh_until: null, stale_until: null
            } }
          }
        }
      }
    }

    const { rerender } = render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    const pricing = within(screen.getByRole("table", { name: "Speech pricing comparison" }))
    expect(pricing.getByRole("rowheader", { name: /Vendor\/Exact/ })).toBeInTheDocument()
    expect(pricing.getByText(/USD 0\.016 per 1,000 characters/)).toBeInTheDocument()
    expect(pricing.queryByText("Vendor/Denied")).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Refresh speech catalog" }))
    expect(refetchTtsProviders).toHaveBeenCalledOnce()
    expect(addRenderMock).not.toHaveBeenCalled()
    expect(setTTSSettingsMock).not.toHaveBeenCalled()

    ttsProviderDataRef.current.providersInfo = null
    rerender(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    expect(screen.queryByRole("table", { name: "Speech pricing comparison" })).not.toBeInTheDocument()
  })

  it("uses a Playground backend switch for the next render, without saving Settings", () => {
    ttsSettingsRef.current.ttsProvider = "tldw"
    ttsProviderDataRef.current.providersInfo = {
      supports_explicit_backend: true, voices: {}, providers: {
        "gateway:one": {
          display_name: "Gateway One", models: ["Vendor/One"],
          model_capabilities: { "Vendor/One": { default_voice: "OneVoice", formats: ["wav"] } }
        }
      }
    }
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    fireEvent.change(screen.getByRole("combobox", { name: "Speech TTS backend" }), { target: { value: "gateway:one" } })
    fireEvent.click(screen.getByTestId("tts-add-render"))
    expect(addRenderMock).toHaveBeenCalledWith(expect.objectContaining({
      backend: "gateway:one", model: "Vendor/One", voice: "OneVoice", format: "wav"
    }))
    expect(setTTSSettingsMock).not.toHaveBeenCalled()
  })

  it("keeps Browser TTS playable when a gateway preference is still saved", () => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current, ttsProvider: "browser", tldwTtsBackend: "openrouter"
    }
    ttsProviderDataRef.current.providersInfo = {
      supports_explicit_backend: true,
      providers: { openrouter: { models: ["Vendor/Exact"] } },
      voices: {}
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)
    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), { target: { value: "Local browser speech" } })

    expect(screen.getByTestId("tts-play-button")).toBeEnabled()
  })

  it("disables ElevenLabs playback while voices and models are loading", (): void => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "elevenlabs",
      elevenLabsApiKey: "sk_test_key",
    }
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      elevenLabsData: null,
      elevenLabsLoading: true,
      elevenLabsError: null,
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "ElevenLabs loading should keep this text" },
    })

    expect(screen.getByRole("status", { name: "TTS readiness" })).toHaveTextContent(
      "ElevenLabs catalog: Unknown"
    )
    expect(screen.getByTestId("tts-play-button")).toBeDisabled()
    expect(screen.getByTestId("tts-play-disabled-reason")).toHaveTextContent(
      "Loading ElevenLabs voices and models"
    )
    expect(screen.getByDisplayValue("ElevenLabs loading should keep this text")).toBeInTheDocument()
  })

  it("disables ElevenLabs playback until an API key is present", (): void => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "elevenlabs",
      elevenLabsApiKey: "",
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "ElevenLabs key required" },
    })

    expect(screen.getByTestId("tts-play-button")).toBeDisabled()
    expect(screen.getByTestId("tts-play-disabled-reason")).toHaveTextContent(
      "Enter an ElevenLabs API key"
    )
  })

  it("uses timeout recovery copy when ElevenLabs voice and model loading times out", (): void => {
    isTimeoutLikeErrorMock.mockReturnValue(true)
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "elevenlabs",
      elevenLabsApiKey: "sk_test_key",
    }
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      elevenLabsData: null,
      elevenLabsLoading: false,
      elevenLabsError: "Request timed out",
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("Enter some text to hear it spoken."), {
      target: { value: "ElevenLabs timeout recovery" },
    })

    expect(screen.getByRole("status", { name: "TTS readiness" })).toHaveTextContent(
      "ElevenLabs catalog: Degraded"
    )
    expect(screen.getByTestId("tts-play-button")).toBeDisabled()
    expect(screen.getByTestId("tts-play-disabled-reason")).toHaveTextContent(
      "last request timed out"
    )
  })

  it("surfaces ffmpeg as degraded output capability without blocking the TTS route", (): void => {
    ttsProviderDataRef.current = {
      ...ttsProviderDataRef.current,
      ffmpegAvailable: false,
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.getByRole("status", { name: "TTS readiness" })).toHaveTextContent(
      "Output processing: Degraded"
    )
    expect(screen.getByRole("heading", { level: 1, name: "Text to Speech" })).toBeInTheDocument()
  })

  it("keeps generated audio segments inspectable on the routed TTS page", (): void => {
    ttsSegmentsRef.current = [
      {
        id: "segment-1",
        text: "First generated segment",
        url: "blob:first",
        format: "mp3",
      },
      {
        id: "segment-2",
        text: "Second generated segment",
        url: "blob:second",
        format: "mp3",
      },
    ]

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.getByText("Generated audio segments")).toBeInTheDocument()
    expect(screen.getByRole("tab", { name: /First generated segment/ })).toBeInTheDocument()
    expect(screen.getByRole("tab", { name: /Second generated segment/ })).toBeInTheDocument()
    expect(screen.getByTestId("tts-sticky-action-bar")).toHaveAttribute(
      "data-segment-count",
      "2"
    )
  })

  it("keeps advanced voice and model controls mounted for the routed TTS page", (): void => {
    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.getByTestId("tts-inspector-voice-content")).toHaveTextContent(
      "tts-voice-tab"
    )
    expect(screen.getByTestId("tts-inspector-output-content")).toHaveTextContent(
      "tts-output-tab"
    )
    expect(screen.getByTestId("tts-inspector-advanced-content")).toHaveTextContent(
      "tts-advanced-tab"
    )
  })

  it("renders TTS preset controls and applies a saved preset without starting generation", async (): Promise<void> => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "browser",
      tldwTtsResponseFormat: "mp3",
      tldwTtsSpeed: 1,
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.getByTestId("tts-preset-controls")).toBeInTheDocument()
    expect(audioPresetControlPropsRef.current?.currentConfig).toEqual(
      expect.objectContaining({
        provider: "browser",
        response_format: "mp3",
        speed: 1,
      })
    )

    fireEvent.click(screen.getByRole("button", { name: "Apply mock tts preset" }))

    await waitFor(() => {
      expect(setTTSSettingsMock).toHaveBeenCalledWith(
        expect.objectContaining({
          ttsProvider: "openai",
          openAITTSModel: "gpt-4o-mini-tts",
          openAITTSVoice: "verse",
          tldwTtsSpeed: 1.2,
          responseSplitting: "paragraph",
        })
      )
    })
    expect(setTTSSettingsMock).toHaveBeenCalledWith(expect.not.objectContaining({ tldwTtsResponseFormat: expect.anything() }))
    expect(addRenderMock).not.toHaveBeenCalled()
  })

  it("does not overwrite stored mode when locked mode is provided", (): void => {
    storageValues.set("speechPlaygroundMode", "speak")

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(setSpeechModeMock).not.toHaveBeenCalled()
  })

  it("filters stored history down to TTS entries when locked to listen mode", (): void => {
    storageValues.set("speechPlaygroundHistory", [
      {
        id: "stt-1",
        type: "stt",
        createdAt: "2026-03-11T00:00:00.000Z",
        text: "Recorded transcript",
      },
      {
        id: "tts-1",
        type: "tts",
        createdAt: "2026-03-11T00:01:00.000Z",
        text: "Synthesized narration",
      },
    ])

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.getByText("Synthesized narration")).toBeInTheDocument()
    expect(screen.queryByText("Recorded transcript")).not.toBeInTheDocument()
  })

  it("keeps the mode switcher visible when unlocked", (): void => {
    render(<SpeechPlaygroundPage />)

    expect(screen.getByText("Speech Playground")).toBeInTheDocument()
    expect(screen.getByText("Mode")).toBeInTheDocument()
    expect(screen.getByTestId("speech-history-type-filter")).toBeInTheDocument()
    expect(getTranscriptionModelsMock).toHaveBeenCalled()
  })

  it("shows the shared audio source picker in the speech playground", (): void => {
    render(<SpeechPlaygroundPage />)

    expect(
      screen.getByLabelText("Speech playground input source")
    ).toBeInTheDocument()
  })

  it("offers inline ElevenLabs API key entry when ElevenLabs is selected without a key", (): void => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "elevenlabs",
      elevenLabsApiKey: "",
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    expect(screen.getByLabelText("ElevenLabs API key")).toBeInTheDocument()
    expect(
      screen.getByText(
        "Enter your ElevenLabs API key below to load voices and models. You can also manage it in Settings."
      )
    ).toBeInTheDocument()
    expect(
      screen
        .getByText(
          "Enter your ElevenLabs API key below to load voices and models. You can also manage it in Settings."
        )
        .closest('[data-ds-component="Alert"]')
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Test & Save" })
    ).toBeDisabled()
    expect(screen.queryByText("Set API key in Settings")).not.toBeInTheDocument()
  })

  it("uses the canonical alert when transcription model loading fails", async (): Promise<void> => {
    getTranscriptionModelsMock.mockRejectedValueOnce(new Error("catalog unavailable"))
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined)

    try {
      render(<SpeechPlaygroundPage />)

      const modelError = await screen.findByText(
        "Unable to load transcription models. Retry or check server settings."
      )
      const modelAlert = modelError.closest('[data-ds-component="Alert"]')
      expect(modelAlert).toBeInTheDocument()
      expect(modelAlert).toHaveTextContent("Model load failed")
    } finally {
      warnSpy.mockRestore()
    }
  })

  it("validates and saves the inline ElevenLabs API key to local TTS settings", async (): Promise<void> => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "elevenlabs",
      elevenLabsApiKey: "",
    }
    getElevenLabsVoicesMock.mockResolvedValue([
      { voice_id: "voice-1", name: "Voice 1" },
    ])
    getElevenLabsModelsMock.mockResolvedValue([
      { model_id: "model-1", name: "Model 1" },
    ])

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("ElevenLabs API key"), {
      target: { value: "sk_test_inline" },
    })
    fireEvent.click(screen.getByRole("button", { name: "Test & Save" }))

    await waitFor(() => {
      expect(setTTSSettingsMock).toHaveBeenCalledWith(
        expect.objectContaining({
          ttsProvider: "elevenlabs",
          elevenLabsApiKey: "sk_test_inline",
        })
      )
    })
    expect(getElevenLabsVoicesMock).toHaveBeenCalledWith("sk_test_inline", {
      timeoutMs: 10_000,
    })
    expect(getElevenLabsModelsMock).toHaveBeenCalledWith("sk_test_inline", {
      timeoutMs: 10_000,
    })
    expect(invalidateQueriesMock).toHaveBeenCalledWith({
      queryKey: ["fetchTTSSettings"],
    })
  })

  it("keeps the inline key details collapsed across input rerenders", (): void => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "elevenlabs",
      elevenLabsApiKey: "",
    }

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    const details = screen.getByText("Enter API key").closest("details") as HTMLDetailsElement
    expect(details.open).toBe(true)

    fireEvent.click(screen.getByText("Enter API key"))
    expect(details.open).toBe(false)

    fireEvent.change(screen.getByLabelText("ElevenLabs API key"), {
      target: { value: "sk_test_inline" },
    })
    expect(details.open).toBe(false)
  })

  it("does not force ElevenLabs as the provider if provider changes while validation is pending", async (): Promise<void> => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "elevenlabs",
      elevenLabsApiKey: "",
    }
    const voices = createDeferred<Array<{ voice_id: string; name: string }>>()
    const models = createDeferred<Array<{ model_id: string; name: string }>>()
    getElevenLabsVoicesMock.mockReturnValue(voices.promise)
    getElevenLabsModelsMock.mockReturnValue(models.promise)

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("ElevenLabs API key"), {
      target: { value: "sk_test_inline" },
    })
    fireEvent.click(screen.getByRole("button", { name: "Test & Save" }))
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "browser",
    }
    voices.resolve([{ voice_id: "voice-1", name: "Voice 1" }])
    models.resolve([{ model_id: "model-1", name: "Model 1" }])

    await waitFor(() => {
      expect(setTTSSettingsMock).toHaveBeenCalledWith(
        expect.objectContaining({
          ttsProvider: "browser",
          elevenLabsApiKey: "sk_test_inline",
        })
      )
    })
    expect(setTTSSettingsMock).not.toHaveBeenCalledWith(
      expect.objectContaining({
        ttsProvider: "elevenlabs",
        elevenLabsApiKey: "sk_test_inline",
      })
    )
  })

  it("shows stable validation errors without exposing raw ElevenLabs details", async (): Promise<void> => {
    ttsSettingsRef.current = {
      ...ttsSettingsRef.current,
      ttsProvider: "elevenlabs",
      elevenLabsApiKey: "",
    }
    getElevenLabsVoicesMock.mockRejectedValue(
      Object.assign(new Error("Request failed for sk_secret_inline"), {
        response: { status: 401 },
      })
    )
    getElevenLabsModelsMock.mockResolvedValue([
      { model_id: "model-1", name: "Model 1" },
    ])

    render(<SpeechPlaygroundPage lockedMode="listen" hideModeSwitcher />)

    fireEvent.change(screen.getByLabelText("ElevenLabs API key"), {
      target: { value: "sk_secret_inline" },
    })
    fireEvent.click(screen.getByRole("button", { name: "Test & Save" }))

    expect(
      await screen.findByText("Invalid ElevenLabs API key. Check the key and try again.")
    ).toBeInTheDocument()
    expect(screen.queryByText(/sk_secret_inline/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Request failed/)).not.toBeInTheDocument()
  })
})

vi.mock("@/hooks/useSpeechHistory", () => ({
  useSpeechHistory: () => {
    const key = "speechPlaygroundHistory"
    return [storageValues.get(key) || [], (next: unknown) => {
      setSpeechHistoryMock(next)
      const old = storageValues.get(key) || []
      storageValues.set(key, typeof next === "function" ? next(old) : next)
    }] as const
  }
}))
