import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ConfigProvider, Modal } from "antd"
import { HashRouter, MemoryRouter } from "react-router-dom"
import type { AudioGenerationSettings, GeneratedArtifact, WorkspaceSource } from "@/types/workspace"
import { StudioPane } from "../StudioPane"
import { buildUnknownResearchWorkspaceCapabilities } from "../research-workspace-capabilities"
import { createGroundedClaimVerification } from "./studio-test-fixtures"
import { claimTextHash } from "@/utils/claim-verification"

const {
  mockAddArtifact,
  mockUpdateArtifactStatus,
  mockRemoveArtifact,
  mockSetIsGeneratingOutput,
  mockSetAudioSettings,
  mockMessageSuccess,
  mockMessageError,
  mockMessageInfo,
  mockMessageOpen,
  mockGenerateFlashcardsService,
  mockCreateFlashcardsBulk,
  mockRagSearch,
  mockSynthesizeSpeech,
  mockGenerateSlidesFromMedia,
  mockDownloadOutput,
  mockCreateChatCompletion,
  mockGetMediaDetails,
  mockUpsertWorkspace,
  mockGenerateResearchWorkspaceArtifact,
  mockGetChatModels,
  mockGetModel,
  mockFetchTtsProviders,
  mockFetchTldwTtsModels,
  messageOptionStoreState,
  chatModelSettingsStoreState,
  baseAudioSettings,
  workspaceNotifications,
  workspaceStoreState
} = vi.hoisted(() => {
  const addArtifact = vi.fn()
  const updateArtifactStatus = vi.fn()
  const removeArtifact = vi.fn()
  const restoreArtifact = vi.fn()
  const setIsGeneratingOutput = vi.fn()
  const setAudioSettings = vi.fn()
  const messageSuccess = vi.fn()
  const messageError = vi.fn()
  const messageInfo = vi.fn()
  const messageOpen = vi.fn()
  const generateFlashcardsService = vi.fn()
  const createFlashcardsBulk = vi.fn()
  const ragSearch = vi.fn()
  const synthesizeSpeech = vi.fn()
  const generateSlidesFromMedia = vi.fn()
  const downloadOutput = vi.fn()
  const createChatCompletion = vi.fn()
  const getMediaDetails = vi.fn()
  const upsertWorkspace = vi.fn()
  const generateResearchWorkspaceArtifact = vi.fn()
  const getChatModels = vi.fn()
  const getModel = vi.fn()
  const fetchTtsProviders = vi.fn()
  const fetchTldwTtsModels = vi.fn()
  const defaultAudioSettings: AudioGenerationSettings = {
    provider: "browser",
    model: "kokoro",
    voice: "af_heart",
    speed: 1,
    format: "mp3"
  }
  const defaultSources: WorkspaceSource[] = [
    {
      id: "source-1",
      mediaId: 101,
      title: "DSPy Prompting Talk",
      type: "video" as const,
      status: "ready" as const,
      addedAt: new Date("2026-02-18T00:00:00.000Z")
    }
  ]
  const storeState = {
    workspaceId: null as string | null,
    selectedSourceIds: ["source-1"],
    selectedSourceFolderIds: [] as string[],
    sources: defaultSources,
    getSelectedMediaIds: () => [101],
    getEffectiveSelectedSources: () =>
      storeState.sources.filter((source: { id: string }) =>
        storeState.selectedSourceIds.includes(source.id)
      ),
    getEffectiveSelectedMediaIds: () =>
      storeState
        .getEffectiveSelectedSources()
        .map((source: { mediaId: number }) => source.mediaId),
    generatedArtifacts: [] as Array<any>,
    isGeneratingOutput: false,
    generatingOutputType: null as any,
    workspaceTag: "workspace:test",
    audioSettings: { ...defaultAudioSettings },
    addArtifact,
    updateArtifactStatus,
    removeArtifact,
    restoreArtifact,
    setIsGeneratingOutput,
    setAudioSettings,
    noteFocusTarget: null as { field: "title" | "content"; token: number } | null
  }
  const messageOptionState = {
    selectedModel: "gpt-4o-mini",
    setSelectedModel: vi.fn(),
    ragSearchMode: "hybrid" as "hybrid" | "vector" | "fts",
    setRagSearchMode: vi.fn(),
    ragTopK: 8,
    setRagTopK: vi.fn(),
    ragEnableGeneration: true,
    setRagEnableGeneration: vi.fn(),
    ragEnableCitations: true,
    setRagEnableCitations: vi.fn(),
    ragAdvancedOptions: { min_score: 0.2, enable_reranking: true } as Record<
      string,
      unknown
    >,
    setRagAdvancedOptions: vi.fn()
  }
  const chatModelSettingsState = {
    apiProvider: undefined as string | undefined,
    temperature: 0.7,
    topP: 1,
    numPredict: 800,
    setApiProvider: vi.fn(),
    setTemperature: vi.fn(),
    setTopP: vi.fn(),
    setNumPredict: vi.fn(),
    updateSetting: vi.fn()
  }
  return {
    mockAddArtifact: addArtifact,
    mockUpdateArtifactStatus: updateArtifactStatus,
    mockRemoveArtifact: removeArtifact,
    mockSetIsGeneratingOutput: setIsGeneratingOutput,
    mockSetAudioSettings: setAudioSettings,
    mockMessageSuccess: messageSuccess,
    mockMessageError: messageError,
    mockMessageInfo: messageInfo,
    mockMessageOpen: messageOpen,
    mockGenerateFlashcardsService: generateFlashcardsService,
    mockCreateFlashcardsBulk: createFlashcardsBulk,
    mockRagSearch: ragSearch,
    mockSynthesizeSpeech: synthesizeSpeech,
    mockGenerateSlidesFromMedia: generateSlidesFromMedia,
    mockDownloadOutput: downloadOutput,
    mockCreateChatCompletion: createChatCompletion,
    mockGetMediaDetails: getMediaDetails,
    mockUpsertWorkspace: upsertWorkspace,
    mockGenerateResearchWorkspaceArtifact: generateResearchWorkspaceArtifact,
    mockGetChatModels: getChatModels,
    mockGetModel: getModel,
    mockFetchTtsProviders: fetchTtsProviders,
    mockFetchTldwTtsModels: fetchTldwTtsModels,
    messageOptionStoreState: messageOptionState,
    chatModelSettingsStoreState: chatModelSettingsState,
    baseAudioSettings: defaultAudioSettings,
    workspaceStoreState: storeState,
    workspaceNotifications: { version: 0, listeners: new Set<() => void>() }
  }
})

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => false
}))

vi.mock("../StudioPane/QuickNotesSection", () => ({
  QuickNotesSection: ({ onCollapse }: { onCollapse: () => void }) => (
    <button type="button" onClick={onCollapse}>
      Collapse notes
    </button>
  )
}))

vi.mock("../source-location-copy", () => ({
  getWorkspaceStudioNoSourcesHint: () => "Select sources to start generating outputs"
}))

vi.mock("@/types/workspace", () => ({
  OUTPUT_TYPES: []
}))

vi.mock("@/services/tldw/audio-voices", () => ({
  fetchTldwVoiceCatalog: vi.fn().mockResolvedValue([])
}))

vi.mock("@/services/tldw/audio-providers", () => ({
  fetchTtsProviders: mockFetchTtsProviders
}))

vi.mock("@/services/tldw/audio-models", () => ({
  fetchTldwTtsModels: mockFetchTldwTtsModels
}))

vi.mock("@/services/tts-provider", () => ({
  inferTldwProviderFromModel: vi.fn().mockReturnValue(null)
}))

vi.mock("@/services/quizzes", () => ({
  generateQuiz: vi.fn()
}))

vi.mock("@/services/flashcards", () => ({
  generateFlashcards: mockGenerateFlashcardsService,
  listDecks: vi.fn().mockResolvedValue([]),
  createDeck: vi.fn().mockResolvedValue({ id: 1, name: "Workspace Flashcards" }),
  createFlashcard: vi.fn().mockResolvedValue({ uuid: "card-1" }),
  createFlashcardsBulk: mockCreateFlashcardsBulk.mockResolvedValue({
    cards: [{ uuid: "card-1" }]
  })
}))

vi.mock("@/services/researchWorkspaceArtifacts", () => ({
  generateResearchWorkspaceArtifact: mockGenerateResearchWorkspaceArtifact
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    ragSearch: mockRagSearch,
    synthesizeSpeechDetailed: mockSynthesizeSpeech,
    generateSlidesFromMedia: mockGenerateSlidesFromMedia,
    listVisualStyles: vi.fn().mockResolvedValue([]),
    createChatCompletion: mockCreateChatCompletion,
    getMediaDetails: mockGetMediaDetails,
    upsertWorkspace: mockUpsertWorkspace,
    exportPresentation: vi.fn(),
    downloadOutput: mockDownloadOutput
  }
}))

vi.mock("@/services/tldw", () => ({
  tldwModels: {
    getChatModels: mockGetChatModels,
    clearCache: vi.fn(async () => undefined),
    getModel: mockGetModel,
    getProviderDisplayName: (provider: string) => provider
  }
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (
    selector: (state: typeof messageOptionStoreState) => unknown
  ) => selector(messageOptionStoreState)
}))

vi.mock("@/store/model", () => ({
  useStoreChatModelSettings: (
    selector: (state: typeof chatModelSettingsStoreState) => unknown
  ) => selector(chatModelSettingsStoreState)
}))

vi.mock("@/store/workspace", () => ({
  hasResearchWorkspaceMigrationTombstone: () => false,
  useWorkspaceStore: Object.assign((
    selector: (state: typeof workspaceStoreState) => unknown
  ) => {
    React.useSyncExternalStore(listener => {
      workspaceNotifications.listeners.add(listener)
      return () => { workspaceNotifications.listeners.delete(listener) }
    }, () => workspaceNotifications.version)
    return selector(workspaceStoreState)
  }, { getState: () => workspaceStoreState })
}))

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  return {
    ...actual,
    message: {
      useMessage: () => [
        {
          open: mockMessageOpen,
          warning: vi.fn(),
          destroy: vi.fn(),
          success: mockMessageSuccess,
          error: mockMessageError,
          info: mockMessageInfo
        },
        <></>
      ]
    }
  }
})

const createAbortError = () => {
  const error = new Error("Aborted")
  error.name = "AbortError"
  return error
}

if (!(globalThis as unknown as { ResizeObserver?: unknown }).ResizeObserver) {
  ;(globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

const expandOutputTypesSection = () => {
  const toggle = screen.getByRole("button", { name: /Create output/i })
  if (toggle.getAttribute("aria-expanded") === "false") {
    fireEvent.click(toggle)
  }
}

const expandGeneratedOutputsSection = () => {
  const toggle = screen.getByRole("button", { name: /Saved outputs/i })
  if (toggle.getAttribute("aria-expanded") === "false") {
    fireEvent.click(toggle)
  }
}

const createChatCompletionResponse = (
  content: string,
  usage?: Record<string, unknown>
) =>
  new Response(
    JSON.stringify({
      choices: [
        {
          message: {
            content
          }
        }
      ],
      usage
    }),
    {
      status: 200,
      headers: { "content-type": "application/json" }
    }
  )

const renderStudioPane = (props: React.ComponentProps<typeof StudioPane> = {}) => {
  const renderResult = render(<StudioPane {...props} />)
  expandOutputTypesSection()
  const moreOutputsToggle = screen.queryByRole("button", {
    name: /More outputs/i
  })
  if (moreOutputsToggle?.getAttribute("aria-expanded") === "false") {
    fireEvent.click(moreOutputsToggle)
  }
  expandGeneratedOutputsSection()
  return renderResult
}

const sectionReaderArtifact = (): GeneratedArtifact => ({
  id: "section-reader", type: "summary", title: "Complete chapter summaries", status: "completed",
  content: "RAW_FULL_EXPORT_WITH_ALL_EVIDENCE", createdAt: new Date("2026-11-15T00:00:00Z"),
  sourceLineage: [{ sourceId: "technical-source-uuid", mediaId: 42 }],
  data: { sectionAnalysis: { schemaVersion: 1, title: "Section summaries", synthesis: "Readable whole-book overview.",
    sections: Array.from({ length: 30 }, (_, index) => ({
      title: `Chapter ${index + 1}`, source_id: "source-1", media_id: 42, status: "completed",
      content: `Readable summary for chapter ${index + 1}.`,
      page_spans: [{ page_number: index + 34, printed_page_label: String(index + 1) }],
      batches: [{ status: "completed", evidence: [{ id: `E${index + 1}.1.1`, claim: `Supported claim ${index + 1}`,
        quote: `Exact source quote ${index + 1}`, author: "Named author", limitations: "Proposal, not enacted policy.",
        page_spans: [{ page_number: index + 34, printed_page_label: String(index + 1) }] }] }]
    })) } }
})

const openReader = async (artifact: GeneratedArtifact, extensionRouter = false) => {
  workspaceStoreState.generatedArtifacts = [artifact]
  const Router = extensionRouter ? HashRouter : MemoryRouter
  render(<Router><StudioPane /></Router>)
  expandGeneratedOutputsSection()
  fireEvent.click(screen.getByRole("button", { name: "View" }))
  return within(await screen.findByRole("dialog"))
}

describe("StudioPane Stage 1 generation lifecycle control", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    if (typeof localStorage.removeItem === "function") {
      localStorage.removeItem("tldw:research-workspace:recent-output-types:v1")
    }

    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.workspaceId = null
    workspaceStoreState.selectedSourceFolderIds = []
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]
    workspaceStoreState.getEffectiveSelectedSources = () =>
      workspaceStoreState.sources.filter((source: { id: string }) =>
        workspaceStoreState.selectedSourceIds.includes(source.id)
      )
    workspaceStoreState.getEffectiveSelectedMediaIds = () =>
      workspaceStoreState
        .getEffectiveSelectedSources()
        .map((source: { mediaId: number }) => source.mediaId)
    workspaceStoreState.getSelectedMediaIds = () => [101]
    workspaceStoreState.generatedArtifacts = []
    workspaceStoreState.isGeneratingOutput = false
    workspaceStoreState.generatingOutputType = null
    workspaceStoreState.noteFocusTarget = null
    workspaceStoreState.audioSettings = { ...baseAudioSettings }

    let artifactCounter = 0

    mockAddArtifact.mockImplementation((artifactData: any) => {
      artifactCounter += 1
      const artifact = {
        ...artifactData,
        id: `artifact-${artifactCounter}`,
        createdAt: new Date("2026-02-18T00:00:00.000Z")
      }
      workspaceStoreState.generatedArtifacts = [
        artifact,
        ...workspaceStoreState.generatedArtifacts
      ]
      return artifact
    })

    mockUpdateArtifactStatus.mockImplementation(
      (id: string, status: string, updates: Record<string, unknown> = {}) => {
        workspaceStoreState.generatedArtifacts = workspaceStoreState.generatedArtifacts.map(
          (artifact) =>
            artifact.id === id
              ? {
                  ...artifact,
                  status,
                  ...updates,
                  ...(status === "completed" ? { completedAt: updates.completedAt ?? new Date() } : {})
                }
              : artifact
        )
      }
    )

    mockRemoveArtifact.mockImplementation((id: string) => {
      workspaceStoreState.generatedArtifacts = workspaceStoreState.generatedArtifacts.filter(
        (artifact) => artifact.id !== id
      )
    })

    mockSetIsGeneratingOutput.mockImplementation(
      (isGenerating: boolean, outputType: string | null = null) => {
        workspaceStoreState.isGeneratingOutput = isGenerating
        workspaceStoreState.generatingOutputType = isGenerating ? outputType : null
      }
    )

    messageOptionStoreState.selectedModel = "gpt-4o-mini"
    messageOptionStoreState.ragAdvancedOptions = {
      min_score: 0.2,
      enable_reranking: true
    }
    chatModelSettingsStoreState.apiProvider = undefined
    mockRagSearch.mockResolvedValue({ generation: "Generated summary" })
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse("Generated summary")
    )
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "DSPy helps optimize prompts and compound AI pipelines."
      }
    })
    mockGenerateFlashcardsService.mockResolvedValue({
      flashcards: [{ front: "Term", back: "Definition" }],
      count: 1
    })
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "audio_overview",
      content: "Audio script",
      data: {},
      claim_verification: createGroundedClaimVerification()
    })
    mockSynthesizeSpeech.mockResolvedValue({
      buffer: new ArrayBuffer(8),
      fallbackUsed: false
    })
    mockGenerateSlidesFromMedia.mockResolvedValue({
      id: "presentation-1",
      title: "Generated Slides",
      theme: "default",
      slides: [],
      version: 1,
      created_at: "2026-02-18T00:00:00.000Z"
    })
    mockGetChatModels.mockResolvedValue([])
    mockGetModel.mockResolvedValue(null)
    mockFetchTtsProviders.mockResolvedValue(null)
    mockFetchTldwTtsModels.mockResolvedValue([])
  })

  it("starts a workspace agent task from studio context", () => {
    const onStartWorkspaceTask = vi.fn()
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-1",
        type: "summary",
        title: "Current Summary",
        status: "completed",
        content: "A generated summary.",
        createdAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]

    renderStudioPane({ onStartWorkspaceTask })

    fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))

    expect(onStartWorkspaceTask).toHaveBeenCalledWith(
      expect.objectContaining({
        title: expect.stringContaining("Studio"),
        description: expect.stringContaining("DSPy Prompting Talk"),
        metadata: expect.objectContaining({
          entrypoint: "studio",
          selectedSourceIds: ["source-1"],
          selectedSourceTitles: ["DSPy Prompting Talk"],
          artifactIds: ["artifact-1"],
          artifactTitles: ["Current Summary"]
        })
      })
    )
  })

  it("starts a workspace agent task when generated artifacts are not hydrated", () => {
    const onStartWorkspaceTask = vi.fn()
    workspaceStoreState.generatedArtifacts = undefined as any

    renderStudioPane({ onStartWorkspaceTask })

    fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))

    expect(onStartWorkspaceTask).toHaveBeenCalledWith(
      expect.objectContaining({
        metadata: expect.objectContaining({
          artifactIds: [],
          artifactTitles: []
        })
      })
    )
  })

  it("includes selected sources that are not yet usable in studio workspace task metadata", () => {
    const onStartWorkspaceTask = vi.fn()
    workspaceStoreState.sources = [
      {
        id: "source-ready",
        mediaId: 101,
        title: "Ready Transcript",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      },
      {
        id: "source-processing",
        mediaId: 202,
        title: "Still Indexing Interview",
        type: "audio",
        status: "processing",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-ready", "source-processing"]

    renderStudioPane({ onStartWorkspaceTask })

    fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))

    expect(onStartWorkspaceTask).toHaveBeenCalledWith(
      expect.objectContaining({
        description: expect.stringContaining("Still Indexing Interview"),
        metadata: expect.objectContaining({
          selectedSourceIds: ["source-ready", "source-processing"],
          selectedSourceTitles: ["Ready Transcript", "Still Indexing Interview"]
        })
      })
    )
  })

  it("caps selected source ids in studio workspace task metadata", () => {
    const onStartWorkspaceTask = vi.fn()
    workspaceStoreState.sources = Array.from({ length: 6 }, (_, index) => ({
      id: `source-${index + 1}`,
      mediaId: index + 1,
      title: `Source ${index + 1}`,
      type: "pdf" as const,
      status: "ready" as const,
      addedAt: new Date("2026-02-18T00:00:00.000Z")
    }))
    workspaceStoreState.selectedSourceIds = workspaceStoreState.sources.map(
      (source) => source.id
    )

    renderStudioPane({ onStartWorkspaceTask })

    fireEvent.click(screen.getByRole("button", { name: "Start workspace task" }))

    expect(onStartWorkspaceTask).toHaveBeenCalledWith(
      expect.objectContaining({
        metadata: expect.objectContaining({
          selectedSourceIds: ["source-1", "source-2", "source-3", "source-4", "source-5"],
          selectedSourceTitles: ["Source 1", "Source 2", "Source 3", "Source 4", "Source 5"],
          selectedSourceCount: 6
        })
      })
    )
  })

  it("exposes accessible names for studio option controls", () => {
    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: /Studio Options/i }))

    const modelRuntime = screen.getByRole("region", { name: "Model Runtime" })
    expect(within(modelRuntime).getByLabelText("API Provider")).toBeInTheDocument()
    expect(within(modelRuntime).getByLabelText("Model")).toBeInTheDocument()
    expect(within(modelRuntime).getByLabelText("Claims verifier provider")).toBeInTheDocument()
    expect(within(modelRuntime).getByLabelText("Claims verifier model")).toBeInTheDocument()
    expect(
      within(modelRuntime).getByText(
        "Claims verification uses the Studio generation model unless you choose a verifier or the server config sets one."
      )
    ).toBeInTheDocument()
    expect(
      within(modelRuntime).getByRole("slider", { name: "Temperature" })
    ).toBeInTheDocument()
    expect(within(modelRuntime).getByRole("slider", { name: "Top P" })).toBeInTheDocument()
    expect(within(modelRuntime).getByLabelText("Max Tokens")).toBeInTheDocument()

    // ADR-145: Dead Studio RAG Settings removed so Studio cannot mutate ChatPane retrieval settings.
    expect(screen.queryByRole("region", { name: "RAG Settings" })).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /Audio Settings/i }))
    const audioSettings = screen.getByTestId("studio-audio-settings-accordion")
    expect(within(audioSettings).getByLabelText("TTS Provider")).toBeInTheDocument()
    expect(within(audioSettings).getByRole("slider", { name: "Speed" })).toBeInTheDocument()
    expect(within(audioSettings).getByLabelText("Output Format")).toBeInTheDocument()
    // ADR-145: Flashcard Deck lives outside Audio Settings in its own dedicated card.
    expect(within(audioSettings).queryByLabelText("Flashcard Deck")).not.toBeInTheDocument()
    const flashcardSettings = screen.getByTestId("studio-flashcard-deck-settings")
    expect(within(flashcardSettings).getByLabelText("Flashcard Deck")).toBeInTheDocument()
  })

  it("shows discovered TTS gateway policy controls only when explicitly supported", async () => {
    workspaceStoreState.audioSettings = {
      ...baseAudioSettings,
      provider: "tldw",
      model: "voice-model",
      voice: "alloy",
      backend: "gateway:Company",
      allowFallback: false
    }
    mockFetchTtsProviders.mockResolvedValue({
      supports_explicit_backend: true,
      providers: {
        "gateway:Company": {
          display_name: "Company Voice Gateway",
          models: ["voice-model"],
          default_model: "voice-model"
        },
        "gateway:Backup": {
          display_name: "Backup Voice Gateway",
          models: ["backup-model"],
          default_model: "backup-model",
          model_capabilities: {
            "backup-model": { default_voice: "backup-voice" }
          }
        }
      },
      voices: {}
    })
    mockFetchTldwTtsModels.mockResolvedValue([
      { id: "voice-model", label: "voice-model" }
    ])

    renderStudioPane()
    fireEvent.click(screen.getByRole("button", { name: /Audio Settings/i }))

    await waitFor(() => {
      expect(screen.getByLabelText("TTS Backend")).toBeInTheDocument()
    })
    expect(screen.getByText("Company Voice Gateway")).toBeInTheDocument()
    expect(screen.getByLabelText("Allow configured fallback")).not.toBeChecked()
    expect(mockFetchTldwTtsModels).toHaveBeenCalledWith("gateway:Company")

    fireEvent.mouseDown(screen.getByLabelText("TTS Backend"))
    fireEvent.click(
      await screen.findByText("Backup Voice Gateway", {
        selector: ".ant-select-item-option-content"
      })
    )
    expect(mockSetAudioSettings).toHaveBeenCalledWith({
      backend: "gateway:Backup",
      allowFallback: false,
      model: "backup-model",
      voice: "backup-voice"
    })
  })

  it("hides TTS gateway policy controls without an explicit support signal", async () => {
    workspaceStoreState.audioSettings = {
      ...baseAudioSettings,
      provider: "tldw",
      backend: "gateway:Company"
    }
    mockFetchTtsProviders.mockResolvedValue({
      supports_explicit_backend: false,
      providers: {
        "gateway:Company": { display_name: "Company Voice Gateway" }
      },
      voices: {}
    })

    renderStudioPane()
    fireEvent.click(screen.getByRole("button", { name: /Audio Settings/i }))

    await waitFor(() => {
      expect(mockFetchTtsProviders).toHaveBeenCalled()
    })
    expect(screen.queryByLabelText("TTS Backend")).not.toBeInTheDocument()
    expect(
      screen.queryByLabelText("Allow configured fallback")
    ).not.toBeInTheDocument()
  })

  it("shows cancel control during generation and aborts active run", async () => {
    mockCreateChatCompletion.mockImplementation(
      (_request: unknown, options?: { signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          const abortError = createAbortError()
          const signal = options?.signal
          if (signal?.aborted) {
            reject(abortError)
            return
          }
          signal?.addEventListener(
            "abort",
            () => {
              reject(abortError)
            },
            { once: true }
          )
        })
    )

    const { rerender } = renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))
    rerender(<StudioPane />)
    expandOutputTypesSection()

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))

    await waitFor(() => {
      expect(mockSetIsGeneratingOutput).toHaveBeenLastCalledWith(false)
    })

    expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      "artifact-1",
      "failed",
      expect.objectContaining({
        errorMessage: "Generation canceled before completion."
      })
    )
    expect(mockMessageInfo).toHaveBeenCalledWith("Generation canceled")
  })

  it("treats non-abort cancellation wording as generation failure", async () => {
    mockCreateChatCompletion.mockRejectedValue(
      new Error("Generation cancelled by upstream worker")
    )

    const { rerender } = renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))
    rerender(<StudioPane />)
    expandOutputTypesSection()

    await waitFor(() => {
      expect(mockSetIsGeneratingOutput).toHaveBeenLastCalledWith(false)
    })

    expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      "artifact-1",
      "failed",
      expect.objectContaining({
        errorMessage: "Generation cancelled by upstream worker"
      })
    )
    expect(mockMessageError).toHaveBeenCalledWith(
      expect.stringContaining("Failed to generate")
    )
    expect(mockMessageInfo).not.toHaveBeenCalledWith("Generation canceled")
  })

  it("marks summary artifacts failed when chat completion returns no usable content", async () => {
    mockCreateChatCompletion.mockResolvedValue(createChatCompletionResponse(""))

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable summary")
        })
      )
    })

    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it("marks summary artifacts failed when chat completion returns the local failure sentinel", async () => {
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse("Summary generation failed")
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable summary")
        })
      )
    })

    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it("marks summary artifacts failed when chat completion returns a backend error string", async () => {
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse(
        "Sorry, I encountered an error. Please try again."
      )
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable summary")
        })
      )
    })

    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it("marks summary artifacts failed when chat completion returns a voice assistant backend error string", async () => {
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse(
        "I'm sorry, I encountered an error processing your request."
      )
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable summary")
        })
      )
    })

    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it("still completes valid summary artifacts", async () => {
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse("Generated summary")
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "completed",
        expect.objectContaining({
          content: "Generated summary"
        })
      )
    })

    expect(mockMessageSuccess).toHaveBeenCalledWith(
      expect.stringContaining("generated successfully")
    )
  })

  it("renders work products before secondary output actions", () => {
    renderStudioPane()

    const workProductsLabel = screen.getByText("Work Products")
    const otherOutputsLabel = screen.getByText("Other outputs")

    expect(
      screen.getByRole("button", { name: /executive brief/i })
    ).toBeInTheDocument()
    expect(screen.getByText(/decision-ready summary/i)).toBeInTheDocument()
    expect(
      workProductsLabel.compareDocumentPosition(otherOutputsLabel) &
        Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy()
    expect(screen.getByRole("button", { name: "Summary" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Report" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Slides" })).toBeEnabled()
  })

  it("keeps saved section retry available when the source selection is cleared", () => {
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.generatedArtifacts = [{
      id: "saved-section", workspaceArtifactId: "saved-section", type: "summary", title: "Partial summary",
      status: "failed", content: "Completed evidence", createdAt: new Date(),
      producerMetadata: { origin: "research_workspace_output_job", job_id: 41, source_ids: ["source-1"] },
    }]
    renderStudioPane()
    expect(screen.getByTestId("studio-artifact-retry-saved-section")).toBeEnabled()
  })

  it("shows source readiness instead of unavailable generation actions until sources are selected", () => {
    workspaceStoreState.selectedSourceIds = []

    renderStudioPane()

    expect(screen.getByTestId("studio-source-readiness")).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /executive brief/i })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Summary" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /More outputs/i })
    ).not.toBeInTheDocument()
  })

  it("shows an indexing prerequisite when selected sources are not queryable yet", () => {
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "processing",
        statusMessage: "Extracting transcript",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-1"]

    renderStudioPane()

    expect(
      screen.getByText(/selected source is still indexing/i)
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Summary" })).toBeDisabled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  })

  it("updates Studio enablement when a selected source finishes indexing", () => {
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "processing",
        statusMessage: "Extracting transcript",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]
    workspaceStoreState.selectedSourceIds = ["source-1"]

    const { rerender } = renderStudioPane()

    expect(screen.getByRole("button", { name: "Summary" })).toBeDisabled()
    expect(screen.getByText(/selected source is still indexing/i)).toBeInTheDocument()

    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]

    rerender(<StudioPane />)

    expect(
      screen.queryByText(/selected source is still indexing/i)
    ).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Summary" })).toBeEnabled()
  })

  it("disables generation before creating an artifact when no chat model is selected", () => {
    messageOptionStoreState.selectedModel = null

    renderStudioPane()

    expect(screen.getByText(/select a chat model/i)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Summary" })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Summary" }))
    expect(mockAddArtifact).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  })

  it("shows provider-specific Studio capability blocks before generation", () => {
    const capabilities = buildUnknownResearchWorkspaceCapabilities()
    capabilities.capabilities.artifact_text_generation = {
      status: "unavailable",
      mode: "block",
      dependencies: ["llm"],
      reason_code: "provider_unavailable"
    }

    renderStudioPane({ researchWorkspaceCapabilities: capabilities })

    expect(
      screen.getByText(
        "Summary is unavailable because the model provider is unavailable. Open model settings or retry status."
      )
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Summary" })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Summary" }))
    expect(mockAddArtifact).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  })

  it("uses only ready selected source content while selected sources are still indexing", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1", "source-2"]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "Ready DSPy Talk",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      },
      {
        id: "source-2",
        mediaId: 202,
        title: "Indexing Interview",
        type: "audio",
        status: "processing",
        statusMessage: "Embedding source",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]
    mockGetMediaDetails.mockImplementation(async (mediaId: number) => ({
      source: {
        title: mediaId === 101 ? "Ready DSPy Talk" : "Indexing Interview"
      },
      content: {
        text:
          mediaId === 101
            ? "Ready source content about DSPy optimization."
            : "Processing source content that should not be sent yet."
      }
    }))

    renderStudioPane()

    expect(
      screen.getByText(/1 selected source is still indexing/i)
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Summary" })).toBeEnabled()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    expect(mockGetMediaDetails).toHaveBeenCalledWith(
      101,
      expect.any(Object)
    )
    expect(mockGetMediaDetails).not.toHaveBeenCalledWith(
      202,
      expect.any(Object)
    )
    const summaryRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(summaryRequest.messages?.[1]?.content).toContain(
      "Ready source content about DSPy optimization."
    )
    expect(summaryRequest.messages?.[1]?.content).not.toContain(
      "Processing source content that should not be sent yet."
    )
  })

  it("uses extracted text from selected sources while indexing continues", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "Text Ready Interview",
        type: "audio",
        status: "processing",
        statusMessage: "Text search is available while vector indexing continues.",
        readiness: {
          metadata_ready: true,
          text_extracted: true,
          fts_ready: true,
          vector_ready: false,
          citation_ready: true,
          summary_ready: false,
          tool_accessible: true
        },
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "Text Ready Interview" },
      content: {
        text: "Extracted text is ready before vector indexing finishes."
      }
    })

    renderStudioPane()

    expect(
      screen.getByText(/studio can use.*extracted text/i)
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Summary" })).toBeEnabled()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    expect(mockGetMediaDetails).toHaveBeenCalledWith(
      101,
      expect.any(Object)
    )
    const summaryRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(summaryRequest.messages?.[1]?.content).toContain(
      "Extracted text is ready before vector indexing finishes."
    )
  })

  it("does not depend on the RAG-ready effective selection helper for text-ready Studio sources", () => {
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "Text Ready Interview",
        type: "audio",
        status: "processing",
        statusMessage: "Text search is available while vector indexing continues.",
        readiness: {
          metadata_ready: true,
          text_extracted: true,
          fts_ready: true,
          vector_ready: false,
          citation_ready: true,
          summary_ready: false,
          tool_accessible: true
        },
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]
    workspaceStoreState.getEffectiveSelectedSources = () => []
    workspaceStoreState.getEffectiveSelectedMediaIds = () => []

    renderStudioPane()

    expect(screen.getByRole("button", { name: "Summary" })).toBeEnabled()
    expect(
      screen.getByText(/studio can use.*extracted text/i)
    ).toBeInTheDocument()
  })

  it("generates executive brief artifacts with template review metadata", async () => {
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "Project Falcon improved retention by 18 percent after the March 2026 onboarding update."
      }
    })
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse(
        "## Situation\nProject Falcon improved retention.\n\n## Key Findings\nRetention improved by 18 percent."
      )
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: /executive brief/i }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "completed",
        expect.objectContaining({
          content: expect.stringContaining("Project Falcon"),
          templateId: "executive_brief",
          reviewStatus: "draft",
          sourceLineage: [
            {
              sourceId: "source-1",
              mediaId: 101,
              title: "DSPy Prompting Talk"
            }
          ],
          reviewChecklist: [
            expect.objectContaining({
              id: "executive_brief-review-1",
              checked: false
            }),
            expect.objectContaining({
              id: "executive_brief-review-2",
              checked: false
            }),
            expect.objectContaining({
              id: "executive_brief-review-3",
              checked: false
            })
          ]
        })
      )
    })

    expect(mockAddArtifact).toHaveBeenCalledWith(
      expect.objectContaining({
        type: "report",
        title: "Executive Brief",
        status: "generating",
        templateId: "executive_brief"
      })
    )
  })

  it("preserves executive brief template metadata when regenerating", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-executive-brief",
        type: "report",
        title: "Executive Brief",
        status: "completed",
        content: "Existing executive brief",
        templateId: "executive_brief",
        reviewStatus: "draft",
        sourceLineage: [
          {
            sourceId: "source-1",
            mediaId: 101,
            title: "DSPy Prompting Talk"
          }
        ],
        reviewChecklist: [
          {
            id: "executive_brief-review-1",
            label: "Every material claim has a source or explicit uncertainty.",
            checked: false
          }
        ],
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "Project Falcon improved retention by 18 percent after the March 2026 onboarding update."
      }
    })
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse(
        "## Situation\nProject Falcon improved retention.\n\n## Key Findings\nRetention improved by 18 percent."
      )
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Regenerate options" }))
    fireEvent.click(await screen.findByText("Replace existing"))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-executive-brief",
        "generating",
        expect.objectContaining({
          templateId: "executive_brief",
          sourceLineage: [
            {
              sourceId: "source-1",
              mediaId: 101,
              title: "DSPy Prompting Talk"
            }
          ]
        })
      )
    })

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-executive-brief",
        "completed",
        expect.objectContaining({
          templateId: "executive_brief",
          reviewStatus: "draft",
          reviewChecklist: expect.arrayContaining([
            expect.objectContaining({
              id: "executive_brief-review-1",
              checked: false
            })
          ])
        })
      )
    })
  })

  it("preserves summary usage metrics from chat completion responses", async () => {
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse("Generated summary", {
        total_tokens: 321,
        total_cost_usd: 0.0123
      })
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "completed",
        expect.objectContaining({
          content: "Generated summary",
          totalTokens: 321,
          totalCostUsd: 0.0123
        })
      )
    })
  })

  it("uses the workspace generation_prompt and selected source content for summary generation", async () => {
    messageOptionStoreState.ragAdvancedOptions = {
      min_score: 0.2,
      enable_reranking: true,
      generation_prompt:
        "Write an executive summary focused on failures, tradeoffs, and next steps."
    }
    chatModelSettingsStoreState.apiProvider = "openai"
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "The talk covers DSPy, prompt optimization, and compound AI pipeline tradeoffs."
      }
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    const summaryRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(summaryRequest).toMatchObject({
      model: "gpt-4o-mini",
      api_provider: "openai"
    })
    expect(summaryRequest.messages?.[0]).toMatchObject({
      role: "system"
    })
    expect(summaryRequest.messages?.[0]?.content).toContain(
      "Summarize only the provided source content"
    )
    expect(summaryRequest.messages?.[1]).toMatchObject({
      role: "user"
    })
    expect(summaryRequest.messages?.[1]?.content).toContain(
      "Write an executive summary focused on failures, tradeoffs, and next steps."
    )
    expect(summaryRequest.messages?.[1]?.content).toContain("DSPy Prompting Talk")
    expect(summaryRequest.messages?.[1]?.content).toContain(
      "compound AI pipeline tradeoffs"
    )
    expect(mockRagSearch).not.toHaveBeenCalled()
  })

  it("canonicalizes custom OpenAI provider ids before summary generation", async () => {
    chatModelSettingsStoreState.apiProvider = "custom_openai_api"
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "Custom OpenAI compatible providers should use backend provider ids."
      }
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    const summaryRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(summaryRequest).toMatchObject({
      model: "gpt-4o-mini",
      api_provider: "custom-openai-api"
    })
  })

  it("uses selected source content directly for report generation", async () => {
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "Project Falcon improved retention by 18 percent after the March 2026 onboarding update."
      }
    })
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse(
        "## Executive Summary\nProject Falcon improved retention by 18 percent.\n\n## Key Findings\n- March 2026 onboarding update increased retention."
      )
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Report" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    const reportRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(reportRequest).toMatchObject({
      model: "gpt-4o-mini",
      max_tokens: 800
    })
    expect(reportRequest.messages?.[0]?.content).toContain(
      "source-grounded report writer"
    )
    expect(reportRequest.messages?.[1]?.content).toContain("Executive Summary")
    expect(reportRequest.messages?.[1]?.content).toContain("DSPy Prompting Talk")
    expect(reportRequest.messages?.[1]?.content).toContain("March 2026 onboarding")
    expect(reportRequest.messages?.[1]?.content).toContain("Keep the full report under 500 words")
    expect(mockRagSearch).not.toHaveBeenCalled()
  })

  it("uses selected source content directly for compare sources generation", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1", "source-2"]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "Alpha Findings",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      },
      {
        id: "source-2",
        mediaId: 202,
        title: "Beta Findings",
        type: "document",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ]
    workspaceStoreState.getSelectedMediaIds = () => [101, 202]
    mockGetMediaDetails
      .mockResolvedValueOnce({
        source: { title: "Alpha Findings" },
        content: {
          text: "Alpha reports retention improved by 18 percent after the Falcon rollout."
        }
      })
      .mockResolvedValueOnce({
        source: { title: "Beta Findings" },
        content: {
          text: "Beta reports retention improved by 12 percent and attributes gains to training."
        }
      })
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse(
        "## Agreements\n- Both sources report retention gains.\n\n## Disagreements\n- Alpha reports 18 percent while Beta reports 12 percent."
      )
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Compare Sources" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    const compareRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(compareRequest).toMatchObject({
      model: "gpt-4o-mini"
    })
    expect(compareRequest.messages?.[0]?.content).toContain(
      "source-grounded comparison analyst"
    )
    expect(compareRequest.messages?.[1]?.content).toContain("Alpha Findings")
    expect(compareRequest.messages?.[1]?.content).toContain("Beta Findings")
    expect(compareRequest.messages?.[1]?.content).toContain("18 percent")
    expect(compareRequest.messages?.[1]?.content).toContain("12 percent")
    expect(mockRagSearch).not.toHaveBeenCalled()
  })

  it("uses selected source content directly for timeline generation", async () => {
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "January 2026 baseline survey completed. February 2026 pilot launched. March 2026 rollout improved retention by 18 percent."
      }
    })
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse(
        "- January 2026 - Baseline survey completed.\n- February 2026 - Pilot launched.\n- March 2026 - Rollout improved retention by 18 percent."
      )
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Timeline" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    const timelineRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(timelineRequest).toMatchObject({
      model: "gpt-4o-mini"
    })
    expect(timelineRequest.messages?.[0]?.content).toContain(
      "source-grounded timeline analyst"
    )
    expect(timelineRequest.messages?.[1]?.content).toContain("January 2026")
    expect(timelineRequest.messages?.[1]?.content).toContain("March 2026")
    expect(mockRagSearch).not.toHaveBeenCalled()
  })

  it.each([404, 405, 501])(
  "completes slides artifacts from usable markdown when the API is unsupported (%s)",
  async (status) => {
    mockGenerateSlidesFromMedia.mockRejectedValue(
      Object.assign(new Error("Slides API unavailable"), {
        status,
        details: { detail: "Not Found" },
      }),
    )
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "Project Falcon launched in March 2026 and improved retention by 18 percent.",
      },
    })
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse(
        "# Project Falcon Review\n\n## Slide 1: Overview\n- Project Falcon launched in March 2026.\n\n## Slide 2: Outcomes\n- Retention improved by 18 percent.",
      ),
    )

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Slides" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    const slidesRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(slidesRequest).toMatchObject({
      model: "gpt-4o-mini",
    })
    expect(slidesRequest.messages?.[0]?.content).toContain(
      "source-grounded presentation writer",
    )
    expect(slidesRequest.messages?.[1]?.content).toContain("Project Falcon")
    expect(slidesRequest.messages?.[1]?.content).toContain("March 2026")
    expect(mockRagSearch).not.toHaveBeenCalled()
    expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      expect.stringMatching(/^artifact-/),
      "completed",
      expect.objectContaining({
        content: expect.stringContaining("# Project Falcon"),
        presentationId: undefined,
      }),
    )
  },
)

  it("falls back to the default summary instruction when no custom prompt is set", async () => {
    messageOptionStoreState.ragAdvancedOptions = {
      min_score: 0.2,
      enable_reranking: true,
      generation_prompt: "   "
    }

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    const summaryRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(summaryRequest.messages?.[1]).toMatchObject({
      role: "user"
    })
    expect(summaryRequest.messages?.[1]?.content).toContain(
      "Provide a comprehensive summary of the key points and main ideas."
    )
    expect(mockRagSearch).not.toHaveBeenCalled()
  })

  it("keeps summary generation gated when no model is available", async () => {
    messageOptionStoreState.selectedModel = null
    mockGetChatModels.mockResolvedValue([])

    renderStudioPane()

    expect(screen.getByRole("button", { name: "Summary" })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    expect(mockAddArtifact).not.toHaveBeenCalled()
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  })

  it("gates stale tldw model selections before summary generation", async () => {
    messageOptionStoreState.selectedModel = "tldw:gemma3:1b"
    mockGetChatModels.mockResolvedValue([
      {
        id: "ollama/gemma3:1b",
        name: "gemma3:1b",
        provider: "ollama",
        type: "chat"
      }
    ])
    const capabilities = buildUnknownResearchWorkspaceCapabilities()

    renderStudioPane({ researchWorkspaceCapabilities: capabilities })

    await waitFor(() => {
      expect(mockGetChatModels).toHaveBeenCalled()
    })

    expect(
      screen.getByText(/selected Studio model is no longer available/i)
    ).toBeInTheDocument()
    expect(
      screen.queryByText(/Summary may be degraded\. You can still try it\./i)
    ).not.toBeInTheDocument()

    const summaryButton = screen.getByRole("button", { name: "Summary" })
    expect(summaryButton).toBeDisabled()

    fireEvent.click(summaryButton)

    expect(mockAddArtifact).not.toHaveBeenCalled()
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  })

  it("shows readiness details when the selected Studio model is unavailable", async () => {
    messageOptionStoreState.selectedModel = "ollama/gemma3:1b"
    mockGetChatModels.mockResolvedValue([])
    mockGetModel.mockResolvedValue({
      id: "ollama/gemma3:1b",
      name: "gemma3:1b",
      provider: "ollama",
      type: "chat",
      providerEnabled: false,
      availability: "unavailable",
      readinessReasonCode: "egress_blocked",
      readinessMessage: "Ollama is configured, but the endpoint is blocked by server egress policy: Port not allowed: 11434.",
      chatProvider: "ollama"
    })

    renderStudioPane()

    await waitFor(() => {
      expect(mockGetModel).toHaveBeenCalledWith("ollama/gemma3:1b")
    })

    expect(
      screen.getByText(/endpoint is blocked by server egress policy/i)
    ).toBeInTheDocument()

    const summaryButton = screen.getByRole("button", { name: "Summary" })
    expect(summaryButton).toBeDisabled()

    fireEvent.click(summaryButton)

    expect(mockAddArtifact).not.toHaveBeenCalled()
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  })

  it("keeps provider-qualified unavailable selections blocked while readiness details load", async () => {
    messageOptionStoreState.selectedModel = "ollama/gemma3:1b"
    mockGetChatModels.mockResolvedValue([])
    mockGetModel.mockImplementation(() => new Promise(() => {}))

    renderStudioPane()

    await waitFor(() => {
      expect(mockGetModel).toHaveBeenCalledWith("ollama/gemma3:1b")
    })

    expect(
      screen.getByText(/not available in the current chat model catalog/i)
    ).toBeInTheDocument()

    const summaryButton = screen.getByRole("button", { name: "Summary" })
    expect(summaryButton).toBeDisabled()

    fireEvent.click(summaryButton)

    expect(mockAddArtifact).not.toHaveBeenCalled()
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  })

  it("does not show catalog-missing model warnings while chat models are loading", () => {
    messageOptionStoreState.selectedModel = "ollama/gemma3:1b"
    mockGetChatModels.mockImplementation(() => new Promise(() => {}))

    renderStudioPane()

    expect(
      screen.queryByText(/not available in the current chat model catalog/i)
    ).not.toBeInTheDocument()
  })

  it("keeps configured provider-qualified model selections available for summary generation", async () => {
    messageOptionStoreState.selectedModel = "ollama/gemma3:1b"
    mockGetChatModels.mockResolvedValue([
      {
        id: "ollama/gemma3:1b",
        name: "gemma3:1b",
        provider: "ollama",
        type: "chat"
      }
    ])

    renderStudioPane()

    await waitFor(() => {
      expect(mockGetChatModels).toHaveBeenCalled()
    })

    const summaryButton = screen.getByRole("button", { name: "Summary" })
    expect(summaryButton).not.toBeDisabled()

    fireEvent.click(summaryButton)

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    expect(mockCreateChatCompletion.mock.calls[0]?.[0]).toMatchObject({
      model: "ollama/gemma3:1b",
      api_provider: "ollama"
    })
  })

  it.each(["llama:", "tldw:llama.cpp:"])(
    "allows the configured repo model selected with provider prefix %s",
    async (prefix) => {
      const model = "unsloth/Qwen3.8-27B-GGUF:Q8_0"
      messageOptionStoreState.selectedModel = prefix + model
      mockGetChatModels.mockResolvedValue([
        {
          id: model,
          name: model,
          provider: "llama",
          chatProvider: "llama.cpp",
          type: "chat",
          isConfigured: true,
          providerEnabled: true,
          availability: "enabled"
        }
      ])
      renderStudioPane()
      await act(async () => {
        await Promise.resolve()
      })

      await waitFor(() =>
        expect(screen.getByRole("button", { name: "Slides" })).toBeEnabled()
      )
      fireEvent.click(screen.getByRole("button", { name: "Slides" }))

      await waitFor(() =>
        expect(mockGenerateSlidesFromMedia).toHaveBeenCalledWith(
          101,
          expect.objectContaining({ model, provider: "llama.cpp" })
        )
      )
      expect(
        screen.queryByText(/not available in the current chat model catalog/i)
      ).not.toBeInTheDocument()
    }
  )

  it.each(["unsloth/Qwen3.8-27B-GGUF:Q8_0", "gemma3"])(
    "does not borrow another provider's configured repo model %s",
    async (model) => {
      messageOptionStoreState.selectedModel = "ollama:" + model
      mockGetChatModels.mockResolvedValue([
        {
          id: model,
          name: model,
          provider: "llama",
          chatProvider: "llama.cpp",
          type: "chat",
          isConfigured: true,
          providerEnabled: true,
          availability: "enabled"
        }
      ])
      renderStudioPane()
      await act(async () => {
        await Promise.resolve()
      })
      await waitFor(() =>
        expect(
          screen.getByText(/not available in the current chat model catalog/i)
        ).toBeInTheDocument()
      )

      const slides = screen.getByRole("button", { name: "Slides" })
      expect(slides).toBeDisabled()
      fireEvent.click(slides)
      expect(mockGenerateSlidesFromMedia).not.toHaveBeenCalled()
      expect(mockAddArtifact).not.toHaveBeenCalled()
    }
  )

  it("uses chatProvider and raw model id for provider-qualified llama.cpp selections", async () => {
    messageOptionStoreState.selectedModel =
      "llama.cpp:gemma-4-26B-A4B-it-ultra-uncensored-heretic-Q4_K_M.gguf"
    mockGetChatModels.mockResolvedValue([
      {
        id: "gemma-4-26B-A4B-it-ultra-uncensored-heretic-Q4_K_M.gguf",
        name: "Gemma 4 26B",
        provider: "llama",
        chatProvider: "llama.cpp",
        type: "chat"
      }
    ])

    renderStudioPane()

    await waitFor(() => {
      expect(mockGetChatModels).toHaveBeenCalled()
    })

    const summaryButton = screen.getByRole("button", { name: "Summary" })
    expect(summaryButton).not.toBeDisabled()

    fireEvent.click(summaryButton)

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    expect(mockCreateChatCompletion.mock.calls[0]?.[0]).toMatchObject({
      model: "gemma-4-26B-A4B-it-ultra-uncensored-heretic-Q4_K_M.gguf",
      api_provider: "llama.cpp"
    })
  })

  it("normalizes configured tldw-prefixed model selections before summary generation", async () => {
    messageOptionStoreState.selectedModel = "tldw:ollama/gemma3:1b"
    mockGetChatModels.mockResolvedValue([
      {
        id: "ollama/gemma3:1b",
        name: "gemma3:1b",
        provider: "ollama",
        type: "chat"
      }
    ])

    renderStudioPane()

    await waitFor(() => {
      expect(mockGetChatModels).toHaveBeenCalled()
    })

    const summaryButton = screen.getByRole("button", { name: "Summary" })
    expect(summaryButton).not.toBeDisabled()

    fireEvent.click(summaryButton)

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    expect(mockCreateChatCompletion.mock.calls[0]?.[0]).toMatchObject({
      model: "ollama/gemma3:1b",
      api_provider: "ollama"
    })
  })

  it("passes the selected model runtime and token budget through to slides generation", async () => {
    messageOptionStoreState.selectedModel = "llama-3.1-8b"
    chatModelSettingsStoreState.apiProvider = "ollama"

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Slides" }))

    await waitFor(() => {
      expect(mockGenerateSlidesFromMedia).toHaveBeenCalledWith(
        101,
        expect.objectContaining({
          model: "llama-3.1-8b",
          provider: "ollama",
          temperature: 0.7,
          maxTokens: 800
        })
      )
    })
  })

  it("downloads quiz artifacts locally instead of calling outputs download", async () => {
    mockDownloadOutput.mockResolvedValue(new Blob(["server download"]))

    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:quiz")
    const revokeObjectUrlSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => {})
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {})

    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-quiz",
        type: "quiz",
        title: "Quiz",
        status: "completed",
        serverId: 42,
        content: "Question 1\nA. One\nB. Two",
        data: {
          questions: [
            {
              question: "Question 1",
              options: ["One", "Two"],
              answer: "One"
            }
          ]
        },
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Download" }))

    await waitFor(() => {
      expect(createObjectUrlSpy).toHaveBeenCalled()
    })

    expect(mockDownloadOutput).not.toHaveBeenCalled()
    expect(anchorClickSpy).toHaveBeenCalled()
    expect(revokeObjectUrlSpy).toHaveBeenCalled()

    createObjectUrlSpy.mockRestore()
    revokeObjectUrlSpy.mockRestore()
    anchorClickSpy.mockRestore()
  })

  it("downloads flashcard artifacts locally instead of calling outputs download", async () => {
    mockDownloadOutput.mockResolvedValue(new Blob(["server download"]))

    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:flashcards")
    const revokeObjectUrlSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => {})
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {})

    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-flashcards",
        type: "flashcards",
        title: "Flashcards",
        status: "completed",
        serverId: 7,
        content: "Front: ATP\nBack: Cellular energy",
        data: {
          flashcards: [
            {
              front: "ATP",
              back: "Cellular energy"
            }
          ],
          deckId: 7
        },
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Download" }))

    await waitFor(() => {
      expect(createObjectUrlSpy).toHaveBeenCalled()
    })

    expect(mockDownloadOutput).not.toHaveBeenCalled()
    expect(anchorClickSpy).toHaveBeenCalled()
    expect(revokeObjectUrlSpy).toHaveBeenCalled()

    createObjectUrlSpy.mockRestore()
    revokeObjectUrlSpy.mockRestore()
    anchorClickSpy.mockRestore()
  })

  it("completes browser audio overview generation without server TTS", async () => {
    workspaceStoreState.audioSettings = {
      ...baseAudioSettings,
      provider: "browser"
    }
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "audio_overview",
      content: "Audio script",
      data: {},
      claim_verification: createGroundedClaimVerification()
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Audio Summary" }))

    await waitFor(() => {
      expect(mockGenerateResearchWorkspaceArtifact).toHaveBeenCalled()
    })

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "completed",
        expect.objectContaining({
          content: "Audio script",
          audioFormat: "browser"
        })
      )
    })

    expect(mockGenerateResearchWorkspaceArtifact).toHaveBeenCalledWith(
      expect.objectContaining({
        artifact_type: "audio_overview",
        media_ids: [101],
        model: "gpt-4o-mini"
      }),
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    )
    expect(mockRagSearch).not.toHaveBeenCalled()
    expect(mockSynthesizeSpeech).not.toHaveBeenCalled()
  })

  it("fails non-browser audio overview generation when TTS does not return audio", async () => {
    const consoleErrorSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => {})

    workspaceStoreState.audioSettings = {
      ...baseAudioSettings,
      provider: "tldw",
      model: "kokoro"
    }
    mockRagSearch.mockResolvedValue({ generation: "Audio script" })
    mockSynthesizeSpeech.mockRejectedValue(new Error("TTS service unavailable"))

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Audio Summary" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("audio")
        })
      )
    })

    expect(mockMessageSuccess).not.toHaveBeenCalled()

    consoleErrorSpy.mockRestore()
  })

  it("passes the persisted gateway policy to audio artifact generation", async () => {
    workspaceStoreState.audioSettings = {
      ...baseAudioSettings,
      provider: "tldw",
      backend: "gateway:research",
      allowFallback: false,
      model: "SpeechModel",
      voice: "narrator"
    }
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: { text: "Research evidence for a narrated overview." }
    })
    mockCreateChatCompletion.mockResolvedValue(
      createChatCompletionResponse("Audio script")
    )
    mockSynthesizeSpeech.mockResolvedValue({
      buffer: new ArrayBuffer(8),
      actualBackend: "gateway:research",
      fallbackUsed: false
    })

    renderStudioPane()
    fireEvent.click(screen.getByRole("button", { name: "Audio Summary" }))

    await waitFor(() => {
      expect(mockSynthesizeSpeech).toHaveBeenCalledWith(
        "Audio script",
        expect.objectContaining({
          backend: "gateway:research",
          allowFallback: false,
          model: "SpeechModel",
          voice: "narrator"
        })
      )
    })
  })

  it("fails non-browser audio overview generation when the script is an error response", async () => {
    workspaceStoreState.audioSettings = {
      ...baseAudioSettings,
      provider: "tldw",
      model: "kokoro"
    }
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "audio_overview",
      content: "Sorry, I encountered an error. Please try again.",
      data: {},
      claim_verification: {
        verdict: "grounded",
        metadata: {}
      }
    })
    mockSynthesizeSpeech.mockResolvedValue({
      buffer: new ArrayBuffer(8),
      fallbackUsed: false
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Audio Summary" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-1",
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable audio")
        })
      )
    })

    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it("uses direct source-content chat generation for reports instead of RAG", async () => {
    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Report" }))

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    expect(mockRagSearch).not.toHaveBeenCalled()
  })

  it("uses structured flashcard generation instead of the RAG text path", async () => {
    mockGetMediaDetails.mockResolvedValue({
      content: "ATP powers cellular respiration in cells."
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    await waitFor(() => {
      expect(mockGenerateFlashcardsService).toHaveBeenCalledWith(
        expect.objectContaining({
          text: expect.stringContaining("DSPy Prompting Talk")
        }),
        expect.objectContaining({ signal: expect.any(AbortSignal) })
      )
    })

    expect(mockRagSearch).not.toHaveBeenCalled()
  })

  it("connects canonical section-reader review controls without overwriting the model draft", async () => {
    const artifact = { ...sectionReaderArtifact(), workspaceArtifactId: "canonical-summary", workspaceArtifactVersion: 1 }
    const dialog = await openReader(artifact)
    expect(dialog.getByRole("button", { name: "Save review" })).toBeEnabled()
    fireEvent.change(dialog.getByLabelText("Correction for this section"), { target: { value: "Reviewed correction [E1.1.1]." } })
    expect(workspaceStoreState.generatedArtifacts[0].content).toBe("RAW_FULL_EXPORT_WITH_ALL_EVIDENCE")
  })

  it.each(["slow completion", "deadline", "account change"])("keeps the reader's full-artifact save budget and draft through %s", async outcome => {
    const prompts = await import("@/services/service-prompts")
    const persistence = await import("@/services/workspace-artifact-persistence")
    vi.spyOn(prompts, "loadServicePromptSnapshot").mockImplementation(async (_ids, options) => ({
      scopeKey: "reader-owner", requestScope: { config: { authMode: "multi-user" as const, serverUrl: "https://owned.test" }, userId: "alice" },
      scopeSignal: options!.signal!, scopeInvalidatedSignal: options!.signal!, release: vi.fn(), definitions: {}, capability: "unchecked"
    }))
    const save = vi.spyOn(persistence, "persistWorkspaceArtifactReview").mockImplementation((current, patch, options) => new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (!options.isCurrent() || options.deadline! <= performance.now()) reject(new Error("Save retired; review draft retained."))
        else resolve({ ...current, ...patch, workspaceArtifactVersion: 2 })
      }, outcome === "deadline" ? 180_000 : 20_000)
      options.scope.scopeSignal.addEventListener("abort", () => { clearTimeout(timer); reject(new Error("Save retired; review draft retained.")) }, { once: true })
    }))
    const artifact = { ...sectionReaderArtifact(), workspaceArtifactId: "canonical-summary", workspaceArtifactVersion: 1 }
    workspaceStoreState.workspaceId = "reader-workspace"
    const dialog = await openReader(artifact)
    fireEvent.change(dialog.getByLabelText("Reason or review note"), { target: { value: "Retain this source review" } })
    const original = JSON.stringify(artifact)
    vi.useFakeTimers()
    try {
      fireEvent.click(dialog.getByRole("button", { name: "Save review" }))
      await act(async () => { await vi.advanceTimersByTimeAsync(0) })
      expect(save).toHaveBeenCalledOnce()
      if (outcome === "slow completion") {
        await act(async () => { await vi.advanceTimersByTimeAsync(20_000) })
        expect(dialog.getByText("Review saved. The original draft is retained.")).toBeInTheDocument()
        expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(artifact.id, "completed", expect.objectContaining({ workspaceArtifactVersion: 2 }))
      } else {
        await act(async () => { await vi.advanceTimersByTimeAsync(outcome === "deadline" ? 119_999 : 12_000) })
        expect(dialog.getByRole("button", { name: "Saving review…" })).toBeDisabled()
        await act(async () => {
          if (outcome === "account change") window.dispatchEvent(new Event("tldw:auth-principal-changed"))
          else await vi.advanceTimersByTimeAsync(2)
        })
        expect(dialog.getByRole("alert")).toHaveTextContent("review draft retained")
        expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
        expect(dialog.getByLabelText("Reason or review note")).toHaveValue("Retain this source review")
      }
      expect(JSON.stringify(artifact)).toBe(original)
    } finally { vi.useRealTimers() }
  })

  it("offers checks-only recovery for a completed canonical section output with missing checks", () => {
    const artifact = { ...sectionReaderArtifact(), workspaceArtifactId: "canonical-summary", workspaceArtifactVersion: 1,
      producerMetadata: { origin: "research_workspace_output_job", job_id: 41, source_ids: ["source-1"] }, reviewStatus: "accepted" as const }
    workspaceStoreState.generatedArtifacts = [artifact]
    const before = JSON.stringify(artifact)
    renderStudioPane()
    expect(screen.getByRole("button", { name: "Retry citation checks" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "View" })).toBeEnabled()
    expect(JSON.stringify(artifact)).toBe(before)
  })

  it.each(["cited_evidence_limit", "judge_timeout"])("offers only recoverable completed-output checks for %s", reason => {
    const text = "Proposal [E1.1.1]."
    const checked = { version: 1, text_sha256: claimTextHash(text), verdict: "supported", provider: "openai", model: "test-model",
      coverage: { total: 1, evaluated: 1, supported: 1, uncovered: 0, complete: true },
      findings: [{ id: "C1", text, start: 0, end: text.length, evidence_ids: ["E1.1.1"], status: "supported", reason: "Supported." }],
      evidence: { "E1.1.1": { text_sha256: "a".repeat(64) } }, limits: {}, context: {} }
    const unfinished = { ...checked, verdict: "unverified", coverage: { total: 1, evaluated: 0, supported: 0, uncovered: 1, complete: false },
      findings: [{ ...checked.findings[0], status: "not_checked", reason }] }
    const artifact = { ...sectionReaderArtifact(), workspaceArtifactId: "canonical-summary", workspaceArtifactVersion: 1,
      producerMetadata: { origin: "research_workspace_output_job", job_id: 49, source_ids: ["source-1"] },
      data: { sectionAnalysis: { schemaVersion: 1, synthesis: text, synthesis_verification: checked,
        sections: [{ title: "Chapter", status: "completed", content: text, claim_verification: checked,
          batches: [{ status: "completed", verification_text: text, claim_verification: unfinished }] }] } } }
    workspaceStoreState.generatedArtifacts = [artifact]
    const before = JSON.stringify(artifact)
    renderStudioPane()
    expect(Boolean(screen.queryByRole("button", { name: "Retry citation checks" }))).toBe(reason === "judge_timeout")
    expect(screen.getByRole("button", { name: "View" })).toBeEnabled()
    expect(JSON.stringify(artifact)).toBe(before)
  })

  it("opens complete section outputs with an overview and all chapter titles without dumping raw evidence", async () => {
    const dialog = await openReader(sectionReaderArtifact())
    expect(await dialog.findByText("Readable whole-book overview.")).toBeInTheDocument()
    expect(within(dialog.getByRole("combobox", { name: "Chapter or section" })).getAllByRole("option")).toHaveLength(31)
    expect(dialog.queryByText("RAW_FULL_EXPORT_WITH_ALL_EVIDENCE")).not.toBeInTheDocument()
    expect(dialog.queryByText("Exact source quote 1")).not.toBeInTheDocument()
    expect(dialog.queryByText("technical-source-uuid")).not.toBeInTheDocument()
    fireEvent.change(dialog.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "29" } })
    expect(await dialog.findByText("Readable summary for chapter 30.")).toBeInTheDocument()
    expect(dialog.queryByText("Readable summary for chapter 1.")).not.toBeInTheDocument()
  })

  it("reveals only selected chapter evidence with exact page links and leaves the stored artifact unchanged", async () => {
    const artifact = sectionReaderArtifact()
    const before = JSON.stringify(artifact)
    const dialog = await openReader(artifact)
    fireEvent.change(await dialog.findByRole("combobox", { name: "Chapter or section" }), { target: { value: "0" } })
    fireEvent.click(dialog.getByRole("button", { name: /Show evidence/ }))
    expect(dialog.getByText("Exact source quote 1")).toBeInTheDocument()
    expect(dialog.queryByText("Exact source quote 2")).not.toBeInTheDocument()
    expect(dialog.getAllByRole("link", { name: "Printed 1 · PDF 34" })[0]).toHaveAttribute("href", "/document-workspace?open=42&page=34")
    expect(dialog.getByText("Proposal, not enacted policy.")).toBeInTheDocument()
    fireEvent.click(dialog.getByRole("button", { name: "Technical details" }))
    expect(dialog.getAllByText("technical-source-uuid").length).toBeGreaterThan(0)
    expect(JSON.stringify(artifact)).toBe(before)
  })

  it("reads restored section metadata while honestly displaying incomplete coverage", async () => {
    const artifact = sectionReaderArtifact()
    const analysis = artifact.data!.sectionAnalysis as { synthesis?: string; sections: Array<{ status: string; content?: string; error?: string }> }
    delete analysis.synthesis
    analysis.sections[0].status = "failed"
    delete analysis.sections[0].content
    analysis.sections[0].error = "The selected portion needs retry."
    artifact.versionMetadata = { workspaceClient: { schemaVersion: 1, data: artifact.data } }
    artifact.data = undefined
    const dialog = await openReader(artifact)
    expect(await dialog.findByText("29 of 30 sections completed")).toBeInTheDocument()
    expect(dialog.getByText("Overview is not available yet.")).toBeInTheDocument()
    fireEvent.change(dialog.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "0" } })
    expect(dialog.getByText("The selected portion needs retry.")).toBeInTheDocument()
    expect(dialog.getByText("This section has no completed summary yet. Saved evidence remains available below.")).toBeInTheDocument()
  })

  it.each([[false, false], [true, false], [true, true]])("shows an overview-only warning with restored metadata %s and missing error %s", (restored, missingError) => {
    const artifact = sectionReaderArtifact()
    artifact.status = "failed"
    artifact.errorMessage = missingError ? undefined : "Some sections are incomplete. Retry to continue from saved portions."
    const analysis = artifact.data!.sectionAnalysis as Record<string, unknown>
    delete analysis.synthesis
    analysis.synthesis_error = "The overview cited unavailable evidence."
    if (restored) {
      artifact.versionMetadata = { workspaceClient: { schemaVersion: 1, data: artifact.data } }
      artifact.data = undefined
    }
    const before = JSON.stringify(artifact)
    workspaceStoreState.generatedArtifacts = [artifact]
    renderStudioPane()
    expandGeneratedOutputsSection()
    expect(screen.getByText("All selected sections are complete. The overview could not be completed. Retry to rebuild the overview from saved evidence.")).toBeInTheDocument()
    if (artifact.errorMessage) expect(screen.queryByText(artifact.errorMessage)).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "View" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Retry" })).toBeEnabled()
    expect(JSON.stringify(artifact)).toBe(before)
  })

  it("preserves the actionable overview context-limit warning after canonical restore", () => {
    const artifact = sectionReaderArtifact()
    artifact.status = "failed"
    const analysis = artifact.data!.sectionAnalysis as Record<string, unknown>
    delete analysis.synthesis
    analysis.synthesis_error_code = "author_note_context_too_large"
    const message = "The source author notes exceed the overview context limit. Generate an overview for fewer sections; saved chapters remain available."
    analysis.synthesis_error = message
    artifact.versionMetadata = { workspaceClient: { schemaVersion: 1, data: artifact.data } }
    artifact.data = undefined
    const before = JSON.stringify(artifact)
    workspaceStoreState.generatedArtifacts = [artifact]
    renderStudioPane()
    expandGeneratedOutputsSection()
    expect(screen.getByText(message)).toBeInTheDocument()
    expect(screen.queryByText(/Retry to rebuild the overview/)).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "View" })).toBeEnabled()
    expect(JSON.stringify(artifact)).toBe(before)
  })

  it.each(["failed", "unread", "generating"])("warns about restored incomplete sections with a %s section and no client error", (status) => {
    const artifact = sectionReaderArtifact()
    artifact.status = "failed"
    const analysis = artifact.data!.sectionAnalysis as { sections: Array<{ status: string }> }
    analysis.sections[4].status = status
    artifact.versionMetadata = { workspaceClient: { schemaVersion: 1, data: artifact.data } }
    artifact.data = undefined
    const before = JSON.stringify(artifact)
    workspaceStoreState.generatedArtifacts = [artifact]
    renderStudioPane()
    expandGeneratedOutputsSection()
    expect(screen.getByText("Some sections are incomplete. Retry to continue from saved portions.")).toBeInTheDocument()
    expect(screen.queryByText(/All selected sections are complete/)).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "View" })).toBeEnabled()
    expect(screen.getByRole("button", { name: "Retry" })).toBeEnabled()
    expect(JSON.stringify(artifact)).toBe(before)
  })

  it.each(["completed", "empty", "malformed", "unknown-status", "stopped-error", "stopped-code", "checkpoint", "provider-code", "permission-code"])(
    "does not manufacture a restored incomplete-sections warning for %s", (condition) => {
      const artifact = sectionReaderArtifact()
      artifact.status = "failed"
      const analysis = artifact.data!.sectionAnalysis as Record<string, unknown>
      ;(analysis.sections as Array<{ status: string }>)[4].status = "failed"
      if (condition === "completed") (analysis.sections as Array<{ status: string }>)[4].status = "completed"
      if (condition === "empty") analysis.sections = []
      if (condition === "malformed") analysis.sections = [{ status: "failed" }]
      if (condition === "unknown-status") (analysis.sections as Array<{ status: string }>)[4].status = "unknown"
      if (condition === "stopped-error") analysis.stopped_error = "Source could not be read."
      if (condition === "stopped-code") analysis.stopped_error_code = "section_checkpoint_changed"
      if (condition === "checkpoint") artifact.producerMetadata = { error: "section_checkpoint_changed" }
      if (condition === "provider-code") artifact.producerMetadata = { error: "provider_auth_failed" }
      if (condition === "permission-code") artifact.producerMetadata = { error: "workspace_sources_not_found" }
      artifact.versionMetadata = { workspaceClient: { schemaVersion: 1, data: artifact.data } }
      artifact.data = undefined
      workspaceStoreState.generatedArtifacts = [artifact]
      renderStudioPane()
      expandGeneratedOutputsSection()
      expect(screen.queryByText("Some sections are incomplete. Retry to continue from saved portions.")).not.toBeInTheDocument()
      expect(screen.queryByText(/All selected sections are complete/)).not.toBeInTheDocument()
    }
  )

  it.each(["unfinished", "empty", "malformed", "missing-synthesis-error", "stopped-error", "stopped-code", "checkpoint", "permission", "save", "provider", "provider-code", "permission-code"])(
    "preserves the output warning for %s instead of claiming overview-only failure", (failure) => {
      const artifact = sectionReaderArtifact()
      artifact.status = "failed"
      artifact.errorMessage = "Some sections are incomplete. Retry to continue from saved portions."
      const analysis = artifact.data!.sectionAnalysis as Record<string, unknown>
      analysis.synthesis_error = "The overview could not be completed."
      if (failure === "unfinished") (analysis.sections as Array<{ status: string }>)[0].status = "failed"
      if (failure === "empty") analysis.sections = []
      if (failure === "malformed") analysis.sections = [{ status: "completed" }]
      if (failure === "missing-synthesis-error") analysis.synthesis_error = " "
      if (failure === "stopped-error") analysis.stopped_error = "Source could not be read."
      if (failure === "stopped-code") analysis.stopped_error_code = "section_checkpoint_changed"
      if (failure === "checkpoint") artifact.producerMetadata = { error: "section_checkpoint_changed" }
      if (failure === "permission") artifact.errorMessage = "You do not have permission to save this output."
      if (failure === "save") artifact.errorMessage = "Output is generated but could not be saved. Retry saving without generating again."
      if (failure === "provider") artifact.errorMessage = "The provider rejected the output request."
      if (failure === "provider-code") artifact.producerMetadata = { error: "provider_auth_failed" }
      if (failure === "permission-code") artifact.producerMetadata = { error: "workspace_sources_not_found" }
      workspaceStoreState.generatedArtifacts = [artifact]
      renderStudioPane()
      expandGeneratedOutputsSection()
      expect(screen.getByText(artifact.errorMessage)).toBeInTheDocument()
      expect(screen.queryByText(/All selected sections are complete/)).not.toBeInTheDocument()
    }
  )

  it("lets readers view retained chapters when only the final overview failed", async () => {
    const artifact = sectionReaderArtifact()
    artifact.status = "failed"
    artifact.errorMessage = "The overview could not be completed."
    const analysis = artifact.data!.sectionAnalysis as { synthesis?: string; synthesis_error?: string }
    delete analysis.synthesis
    analysis.synthesis_error = artifact.errorMessage
    const dialog = await openReader(artifact)
    expect(dialog.getByText("30 of 30 sections completed")).toBeInTheDocument()
    expect(dialog.getByText("The overview could not be completed.")).toBeInTheDocument()
    fireEvent.change(dialog.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "29" } })
    expect(await dialog.findByText("Readable summary for chapter 30.")).toBeInTheDocument()
  })

  it("labels the retained overview for review when synthesis failed", async () => {
    const artifact = sectionReaderArtifact()
    const analysis = artifact.data!.sectionAnalysis as { synthesis_error?: string }
    analysis.synthesis_error = "The latest overview could not be completed."
    const dialog = await openReader(artifact)
    expect(await dialog.findByText("Readable whole-book overview.")).toBeInTheDocument()
    expect(dialog.getByText("This overview is retained for review. Completed chapters and evidence remain available.")).toBeInTheDocument()
  })

  it("uses the extension router for authenticated PDF page links", async () => {
    const dialog = await openReader(sectionReaderArtifact(), true)
    fireEvent.change(dialog.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "0" } })
    expect(dialog.getByRole("link", { name: "Printed 1 · PDF 34" })).toHaveAttribute("href", "#/document-workspace?open=42&page=34")
  })

  it("keeps zero-completed running outputs and failed legacy outputs out of the reader", () => {
    const pending = sectionReaderArtifact()
    const analysis = pending.data!.sectionAnalysis as { sections: Array<{ status: string }> }
    analysis.sections.forEach(section => { section.status = "unread" })
    workspaceStoreState.generatedArtifacts = [
      { ...pending, status: "generating" },
      { id: "failed-legacy", type: "summary", title: "Failed legacy", status: "failed", content: "Incomplete text", createdAt: new Date() }
    ]
    renderStudioPane()
    expandGeneratedOutputsSection()
    expect(screen.queryByRole("button", { name: "View" })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "View completed chapters" })).not.toBeInTheDocument()
  })

  it("reads saved chapters during generation and follows checkpoints without losing selection", async () => {
    const artifact = { ...sectionReaderArtifact(), status: "generating" as const,
      workspaceArtifactId: "canonical-summary", workspaceArtifactVersion: 4 }
    const analysis = artifact.data!.sectionAnalysis as { synthesis?: string; sections: Array<{ status: string; content?: string }> }
    delete analysis.synthesis
    analysis.sections.slice(1).forEach(section => { section.status = "unread"; delete section.content })
    const original = JSON.stringify(artifact)
    workspaceStoreState.workspaceId = "reading-workspace"
    workspaceStoreState.generatedArtifacts = [artifact]
    render(<MemoryRouter><StudioPane /></MemoryRouter>)
    expandGeneratedOutputsSection()
    fireEvent.click(screen.getByRole("button", { name: "View completed chapters" }))
    const dialog = within(await screen.findByRole("dialog"))
    expect(dialog.getByText(/overview is pending while generation continues/i)).toBeInTheDocument()
    const selector = dialog.getByRole("combobox", { name: "Chapter or section" })
    fireEvent.change(selector, { target: { value: "0" } })
    fireEvent.click(dialog.getByRole("button", { name: /Show evidence/ }))
    expect(dialog.getByText("Readable summary for chapter 1.")).toBeInTheDocument()
    expect(dialog.getByRole("button", { name: "Save review" })).toBeDisabled()
    const next = { ...artifact, workspaceArtifactVersion: 5, data: { sectionAnalysis: { ...analysis,
      sections: analysis.sections.map((section, index) => index === 1
        ? { ...section, status: "completed", content: "New checkpoint chapter two." } : section) } } }
    act(() => {
      workspaceStoreState.generatedArtifacts = [next]
      workspaceNotifications.version++
      workspaceNotifications.listeners.forEach(listener => listener())
    })
    expect(selector).toHaveValue("0")
    expect(dialog.getByText("Exact source quote 1")).toBeInTheDocument()
    expect(dialog.getByText("2 of 30 sections completed")).toBeInTheDocument()
    fireEvent.change(selector, { target: { value: "1" } })
    expect(dialog.getByText("New checkpoint chapter two.")).toBeInTheDocument()
    expect(dialog.getByRole("button", { name: "Save review" })).toBeDisabled()
    act(() => {
      workspaceStoreState.generatedArtifacts = [{ ...next, status: "failed", workspaceArtifactVersion: 6 }]
      workspaceNotifications.version++
      workspaceNotifications.listeners.forEach(listener => listener())
    })
    expect(selector).toHaveValue("1")
    expect(dialog.getByRole("button", { name: "Save review" })).toBeEnabled()
    expect(dialog.queryByText(/Generation continues\. Completed chapters update here/)).not.toBeInTheDocument()
    fireEvent.change(selector, { target: { value: "2" } })
    expect(dialog.getByText("This section has not been processed yet.")).toBeInTheDocument()
    act(() => {
      workspaceStoreState.generatedArtifacts = []
      workspaceNotifications.version++
      workspaceNotifications.listeners.forEach(listener => listener())
    })
    expect(dialog.queryByRole("combobox", { name: "Chapter or section" })).not.toBeInTheDocument()
    expect(dialog.getByText("This output is no longer available in the current workspace.")).toBeInTheDocument()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
    expect(mockGenerateResearchWorkspaceArtifact).not.toHaveBeenCalled()
    expect(JSON.stringify(artifact)).toBe(original)
  })

  it.each(["account", "workspace"])("retires a running chapter reader on %s change", async boundary => {
    const artifact = { ...sectionReaderArtifact(), status: "generating" as const }
    workspaceStoreState.workspaceId = "reading-workspace"
    workspaceStoreState.generatedArtifacts = [artifact]
    const view = render(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
    expandGeneratedOutputsSection()
    fireEvent.click(screen.getByRole("button", { name: "View completed chapters" }))
    const dialog = within(await screen.findByRole("dialog"))
    fireEvent.change(dialog.getByRole("combobox", { name: "Chapter or section" }), { target: { value: "0" } })
    expect(dialog.getByText("Readable summary for chapter 1.")).toBeInTheDocument()
    if (boundary === "account") act(() => { window.dispatchEvent(new Event("tldw:auth-principal-changed")) })
    else workspaceStoreState.workspaceId = "other-workspace"
    view.rerender(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
    await waitFor(() => expect(screen.queryByText("Readable summary for chapter 1.")).not.toBeInTheDocument())
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
  })

  it.each([undefined, { schemaVersion: 2, sections: [] }, { schemaVersion: 1, sections: [null] }])("keeps legacy or unsupported section payloads in their existing viewer: %j", async sectionAnalysis => {
    const dialog = await openReader({ id: "legacy-reader", type: "summary", title: "Legacy summary", status: "completed",
      content: "Legacy complete content", data: { sectionAnalysis }, createdAt: new Date() })
    expect(dialog.getByText("Legacy complete content")).toBeInTheDocument()
    expect(dialog.queryByRole("combobox", { name: "Chapter or section" })).not.toBeInTheDocument()
  })

  it("confirms before deleting a generated artifact", () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-existing",
        type: "summary",
        title: "Summary",
        status: "completed",
        content: "Summary text",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    const confirmSpy = vi
      .spyOn(Modal, "confirm")
      .mockImplementation((config) => {
        config.onOk?.()
        return {
          destroy: vi.fn(),
          update: vi.fn()
        } as any
      })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Delete" }))

    expect(confirmSpy).toHaveBeenCalledTimes(1)
    expect(mockRemoveArtifact).toHaveBeenCalledWith("artifact-existing")
  })

  it("labels a saved running output's delete action without calling it failed", () => {
    workspaceStoreState.generatedArtifacts = [{
      id: "artifact-running", workspaceArtifactId: "saved-running", type: "summary",
      title: "Running output", status: "generating", createdAt: new Date("2026-02-18T10:00:00.000Z"),
      producerMetadata: { origin: "research_workspace_output_job", job_id: 7 }
    }]

    renderStudioPane()

    expect(screen.getByRole("button", { name: "Delete output" })).toBeEnabled()
    expect(screen.queryByRole("button", { name: "Delete failed output" })).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Check saved generation progress" })).toBeEnabled()
  })

  it("uses failed status x icon to delete failed generated output", () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-failed",
        type: "summary",
        title: "Failed output",
        status: "failed",
        errorMessage: "Generation failed",
        content: "",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    const confirmSpy = vi
      .spyOn(Modal, "confirm")
      .mockImplementation((config) => {
        config.onOk?.()
        return {
          destroy: vi.fn(),
          update: vi.fn()
        } as any
      })

    renderStudioPane()

    fireEvent.click(screen.getByLabelText("Delete failed output"))

    expect(confirmSpy).toHaveBeenCalledTimes(1)
    expect(mockRemoveArtifact).toHaveBeenCalledWith("artifact-failed")

    const openConfig = mockMessageOpen.mock.calls.at(-1)?.[0] as
      | { content: React.ReactNode; btn?: unknown; type?: string }
      | undefined
    expect(openConfig?.type).toBe("warning")

    const undoToast = render(<>{openConfig?.content}</>)
    expect(undoToast.getByText("Output deleted.")).toBeInTheDocument()
    expect(
      undoToast.getByRole("button", { name: "Undo" })
    ).toBeInTheDocument()
    expect(openConfig).not.toHaveProperty("btn")
  })

  it("regenerates in replace mode without creating a new artifact", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-existing",
        type: "summary",
        title: "Summary",
        status: "completed",
        content: "Summary text",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Regenerate options" }))
    fireEvent.click(await screen.findByText("Replace existing"))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-existing",
        "generating",
        expect.objectContaining({
          errorMessage: undefined
        })
      )
    })
    expect(mockAddArtifact).not.toHaveBeenCalled()
  })

  it("regenerates in new-version mode by creating a new artifact", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-existing",
        type: "summary",
        title: "Summary",
        status: "completed",
        content: "Summary text",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Regenerate options" }))
    fireEvent.click(await screen.findByText("Create new version"))

    await waitFor(() => {
      expect(mockAddArtifact).toHaveBeenCalledWith(
        expect.objectContaining({
          type: "summary",
          status: "generating",
          previousVersionId: "artifact-existing"
        })
      )
    })
  })
  it.each(["failure", "cancel", "unmount", "early-cancel"])("retains saved slides when replacement ends in %s", async (outcome) => {
    const original = {
      id: "artifact-saved-slides",
      type: "slides",
      title: "Saved Rowan slides",
      status: "completed",
      content: "# Rowan\nOpened in 2019.",
      presentationId: "saved-presentation",
      presentationVersion: 4,
      exportRefs: [{ format: "json", url: "/saved-export" }],
      data: { saved: "exact original payload" },
      createdAt: new Date("2026-02-18T10:00:00.000Z"),
      completedAt: new Date("2026-02-18T10:01:00.000Z")
    }
    workspaceStoreState.generatedArtifacts = [original]
    let resolve!: (value: unknown) => void
    const pending = new Promise((done) => { resolve = done })
    mockGenerateSlidesFromMedia.mockReturnValueOnce(pending)
    const view = renderStudioPane()
    try {
      fireEvent.click(screen.getByRole("button", { name: "Regenerate options" }))
      fireEvent.click(await screen.findByText("Replace existing"))
      if (outcome !== "early-cancel") {
        await waitFor(() => expect(mockGenerateSlidesFromMedia).toHaveBeenCalledTimes(1))
      } else {
        fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
        await waitFor(() => expect(workspaceStoreState.isGeneratingOutput).toBe(false))
        expect(mockGenerateSlidesFromMedia).not.toHaveBeenCalled()
      }
      if (outcome === "cancel") fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
      if (outcome === "unmount") view.unmount()
      await act(async () => {
        resolve({
          id: "late-presentation",
          title: "Late replacement",
          theme: "black",
          version: 1,
          slides: outcome === "failure" ? [] : [{ order: 0, layout: "title", title: "Late", content: "Replacement" }]
        })
        await pending
      })
      await waitFor(() => expect(workspaceStoreState.generatedArtifacts[0]).toMatchObject(original))
      if (outcome === "unmount") expect(workspaceStoreState.isGeneratingOutput).toBe(false)
      expect(mockMessageSuccess).not.toHaveBeenCalled()
    } finally {
      resolve({ id: "unused", slides: [] })
      view.unmount()
    }
  })

  it.each([401, 403, 422, 429, 500, 0, undefined])(
  "preserves saved slides without another inference after API status %s",
  async (status) => {
    const original = {
      id: "artifact-policy-slides",
      type: "slides",
      title: "Saved Rowan slides",
      status: "completed",
      content: "# Rowan\nOpened in 2019.",
      presentationId: "saved-presentation",
      presentationVersion: 4,
      createdAt: new Date("2026-02-18T10:00:00.000Z"),
      completedAt: new Date("2026-02-18T10:01:00.000Z"),
    }
    workspaceStoreState.generatedArtifacts = [original]
    mockGenerateSlidesFromMedia.mockReset()
    mockGenerateSlidesFromMedia.mockRejectedValue(
      Object.assign(new Error("Refused slide generation"), { status }),
    )
    mockCreateChatCompletion.mockRejectedValue(new Error("Unexpected fallback"))
    const view = renderStudioPane()
    try {
      fireEvent.click(
        screen.getByRole("button", { name: "Regenerate options" }),
      )
      fireEvent.click(await screen.findByText("Replace existing"))
      await waitFor(() => expect(mockMessageError).toHaveBeenCalled())
      expect(workspaceStoreState.generatedArtifacts[0]).toMatchObject(original)
      expect(mockGenerateSlidesFromMedia).toHaveBeenCalledTimes(1)
      expect(mockCreateChatCompletion).not.toHaveBeenCalled()
      expect(mockMessageSuccess).not.toHaveBeenCalled()
    } finally {
      view.unmount()
    }
  },
)

  it.each(["visual_style_not_found", "media_not_found", undefined])(
  "does not turn a domain or unclassified 404 (%s) into a differently styled outline",
  async (detail) => {
    mockGenerateSlidesFromMedia.mockReset()
    mockGenerateSlidesFromMedia.mockRejectedValue(
      Object.assign(new Error("Missing requested presentation input"), {
        status: 404,
        details: detail ? { detail } : undefined,
      }),
    )
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "Readable Rowan source" },
      content: {
        text: "Rowan Observatory opened in 2019. Its telescope is Selene.",
      },
    })
    mockCreateChatCompletion.mockRejectedValue(new Error("Unexpected fallback"))
    const view = renderStudioPane()
    try {
      fireEvent.click(
        screen.getByRole("button", { name: "Slides" }),
      )
      await waitFor(() => expect(mockMessageError).toHaveBeenCalled())
      expect(mockGenerateSlidesFromMedia).toHaveBeenCalledTimes(1)
      expect(mockCreateChatCompletion).not.toHaveBeenCalled()
      expect(mockMessageSuccess).not.toHaveBeenCalled()
    } finally {
      view.unmount()
    }
  },
)

  it("retires the original Generate click when the authenticated account changes during capability refresh", async () => {
    let finish!: (value: unknown) => void
    const refresh = vi.fn(() => new Promise<ReturnType<typeof buildUnknownResearchWorkspaceCapabilities>>((resolve) => { finish = resolve }))
    renderStudioPane({ onRefreshResearchWorkspaceCapabilities: refresh })
    fireEvent.click(screen.getByRole("button", { name: "Summary" }))
    await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1))
    await act(async () => {
      window.dispatchEvent(new Event("tldw:auth-principal-changed"))
      finish(buildUnknownResearchWorkspaceCapabilities())
    })
    expect(mockGetMediaDetails).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
    expect(mockAddArtifact).not.toHaveBeenCalled()
    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it("retires a held Generate capability refresh when Studio unmounts", async () => {
    let finish!: (value: ReturnType<typeof buildUnknownResearchWorkspaceCapabilities>) => void
    const refresh = vi.fn(() => new Promise<ReturnType<typeof buildUnknownResearchWorkspaceCapabilities>>(resolve => { finish = resolve }))
    const view = renderStudioPane({ onRefreshResearchWorkspaceCapabilities: refresh })
    fireEvent.click(screen.getByRole("button", { name: "Summary" }))
    await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1))
    view.unmount()
    await act(async () => { finish(buildUnknownResearchWorkspaceCapabilities()) })
    expect(mockAddArtifact).not.toHaveBeenCalled()
    expect(mockGetMediaDetails).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  })

  it("retires a held Generate click across a workspace A-B-A round trip", async () => {
    let finish!: (value: ReturnType<typeof buildUnknownResearchWorkspaceCapabilities>) => void
    const refresh = vi.fn(() => new Promise<ReturnType<typeof buildUnknownResearchWorkspaceCapabilities>>(resolve => { finish = resolve }))
    Object.assign(workspaceStoreState, { workspaceId: "click-workspace-a" })
    try {
      const props = { onRefreshResearchWorkspaceCapabilities: refresh }
      const view = renderStudioPane(props)
      fireEvent.click(screen.getByRole("button", { name: "Summary" }))
      await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1))
      Object.assign(workspaceStoreState, { workspaceId: "click-workspace-b" })
      view.rerender(<StudioPane {...props} />)
      Object.assign(workspaceStoreState, { workspaceId: "click-workspace-a" })
      view.rerender(<StudioPane {...props} />)
      await act(async () => { finish(buildUnknownResearchWorkspaceCapabilities()) })
      expect(mockAddArtifact).not.toHaveBeenCalled()
      expect(mockGetMediaDetails).not.toHaveBeenCalled()
      expect(mockCreateChatCompletion).not.toHaveBeenCalled()
    } finally {
      Reflect.deleteProperty(workspaceStoreState, "workspaceId")
    }
  })

it('shows long-document timing for a saved section job instead of a per-file estimate', () => {
  workspaceStoreState.isGeneratingOutput = true;
  workspaceStoreState.generatingOutputType = 'summary';
  workspaceStoreState.generatedArtifacts = [{
    id: 'long-output', type: 'summary', title: 'Chapters', status: 'generating', createdAt: new Date(),
    workspaceArtifactId: 'saved-output', producerMetadata: { origin: 'research_workspace_output_job', job_id: 9 }
  }];
  renderStudioPane();
  expect(screen.getAllByText('In observed 922-page, 30-chapter runs before citation checks were added, generation took 52–62 minutes.')).not.toHaveLength(0);
  expect(screen.getAllByText(/This is not an estimate for this run/)).not.toHaveLength(0);
  expect(screen.queryByText(/Usually takes 10/)).not.toBeInTheDocument();
  expect(screen.queryByText(/~\d+s for/)).not.toBeInTheDocument();
});

it.each(['section', 'estimated', 'actual'])('labels %s artifact usage without treating a source estimate as billed usage', mode => {
  workspaceStoreState.generatedArtifacts = [{
    id: 'usage-card', type: 'summary', title: 'Summary', status: 'completed', createdAt: new Date(),
    estimatedTokens: 1200, estimatedCostUsd: 0.004,
    ...(mode === 'section' ? { workspaceArtifactId: 'canonical-summary', producerMetadata: { origin: 'research_workspace_output_job', job_id: 41 } } : {}),
    ...(mode === 'actual' ? { totalTokens: 500, totalCostUsd: 0.01 } : {})
  }];
  renderStudioPane();
  const card = screen.getByTestId('studio-artifact-card-usage-card');
  if (mode === 'section') expect(screen.getByText('Workspace usage unavailable')).toBeInTheDocument();
  expect(within(card).getByText(mode === 'section' ? 'Token usage unavailable • Cost unavailable' : mode === 'estimated'
    ? 'Estimated tokens: 1,200 • Estimated cost: $0.004' : 'Tokens: 500 • Cost: $0.010')).toBeInTheDocument();
});

})
