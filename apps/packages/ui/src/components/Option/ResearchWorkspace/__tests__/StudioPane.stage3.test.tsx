import React from "react"
import { MemoryRouter } from "react-router-dom"
import { ConfigProvider } from "antd"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fetchTldwVoiceCatalog } from "@/services/tldw/audio-voices"
import { inferTldwProviderFromModel } from "@/services/tts-provider"
import { encodeStudioProject, readStudioProject } from "@/services/workspace-artifact-deck"
import { bindWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec"
import type { GeneratedArtifact } from "@/types/workspace"
import { StudioPane, estimateGenerationSeconds } from "../StudioPane"
import { buildUnknownResearchWorkspaceCapabilities } from "../research-workspace-capabilities"
import { createGroundedClaimVerification } from "./studio-test-fixtures"

const storedAudioRead = vi.hoisted(() => vi.fn())
vi.mock("@/services/workspace-artifact-audio", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/services/workspace-artifact-audio")>(),
  readStoredWorkspaceFile: storedAudioRead
}))
const historyRequest = vi.hoisted(() => vi.fn())
vi.mock("@/services/background-proxy", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/services/background-proxy")>(),
  bgRequest: historyRequest
}))
const mediaSave = vi.hoisted(() => vi.fn(async artifact => artifact))
const presentation = vi.hoisted(() => ({
  canonical: vi.fn(() => false),
  load: vi.fn(),
  save: vi.fn()
}))
vi.mock("@/services/workspace-artifact-project", async (importOriginal) => ({
  ...await importOriginal<typeof import("@/services/workspace-artifact-project")>(),
  loadWorkspaceArtifactProject: presentation.load,
  saveWorkspaceArtifactProject: presentation.save
}))
vi.mock("@/services/workspace-artifact-persistence", () => ({
  persistWorkspaceArtifact: mediaSave, hasCanonicalArtifactWorkspace: presentation.canonical,
}))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: async (_ids: unknown, options: { signal: AbortSignal }) => ({
    scopeKey: "stage3:alice", requestScope: { config: { serverUrl: "https://owned.test" }, userId: "alice" },
    scopeSignal: options.signal, scopeInvalidatedSignal: options.signal, release: vi.fn(),
  }),
}))
const {
  mockRagSearch,
  mockSynthesizeSpeech,
  mockGenerateSlidesFromMedia,
  mockSubmitWorkspaceOutput,
  mockGetWorkspaceOutputStatus,
  mockDownloadOutput,
  mockGenerateFlashcardsService,
  mockGenerateResearchWorkspaceArtifact,
  mockListVisualStyles,
  mockAddArtifact,
  mockUpdateArtifactStatus,
  mockRemoveArtifact,
  mockSetIsGeneratingOutput,
  mockSetAudioSettings,
  mockListDecks,
  mockGetChatModels,
  mockGetMediaDetails,
  mockUpsertWorkspace,
  mockCreateDeck,
  mockCreateFlashcard,
  mockCreateFlashcardsBulk,
  mockSetSelectedModel,
  mockSetRagSearchMode,
  mockSetRagTopK,
  mockSetRagEnableGeneration,
  mockSetRagEnableCitations,
  mockSetRagAdvancedOptions,
  mockSetApiProvider,
  mockSetTemperature,
  mockSetTopP,
  mockSetNumPredict,
  mockUpdateModelSetting,
  messageOptionStoreState,
  chatModelSettingsStoreState,
  mockMessageSuccess,
  mockMessageError,
  mockMessageInfo,
  mockMessageWarning,
  workspaceStoreState
} = vi.hoisted(() => {
  const ragSearch = vi.fn()
  const synthesizeSpeech = vi.fn()
  const generateSlidesFromMedia = vi.fn()
  const submitWorkspaceOutput = vi.fn()
  const getWorkspaceOutputStatus = vi.fn()
  const downloadOutput = vi.fn()
  const generateFlashcardsService = vi.fn()
  const generateResearchWorkspaceArtifact = vi.fn()
  const listVisualStyles = vi.fn()
  const addArtifact = vi.fn()
  const updateArtifactStatus = vi.fn()
  const removeArtifact = vi.fn()
  const restoreArtifact = vi.fn()
  const setIsGeneratingOutput = vi.fn()
  const setAudioSettings = vi.fn()
  const listDecks = vi.fn()
  const getChatModels = vi.fn()
  const getMediaDetails = vi.fn()
  const upsertWorkspace = vi.fn()
  const createDeck = vi.fn()
  const createFlashcard = vi.fn()
  const createFlashcardsBulk = vi.fn()
  const messageSuccess = vi.fn()
  const messageError = vi.fn()
  const messageInfo = vi.fn()
  const messageWarning = vi.fn()
  const setSelectedModel = vi.fn()
  const setRagSearchMode = vi.fn()
  const setRagTopK = vi.fn()
  const setRagEnableGeneration = vi.fn()
  const setRagEnableCitations = vi.fn()
  const setRagAdvancedOptions = vi.fn()
  const setApiProvider = vi.fn()
  const setTemperature = vi.fn()
  const setTopP = vi.fn()
  const setNumPredict = vi.fn()
  const updateModelSetting = vi.fn()
  const defaultSources = [
    {
      id: "source-1",
      mediaId: 101,
      title: "DSPy Prompting Talk",
      type: "video",
      status: "ready",
      addedAt: new Date("2026-02-18T00:00:00.000Z")
    }
  ]

  const state = {
    selectedSourceIds: ["source-1"],
    selectedSourceFolderIds: [] as string[],
    sources: defaultSources as Array<any>,
    workspaceId: "workspace-a",
    workspaceName: "Workspace A",
    getSelectedMediaIds: () => [101],
    getEffectiveSelectedSources: () =>
      state.sources.filter((source: { id: string }) =>
        state.selectedSourceIds.includes(source.id)
      ),
    getEffectiveSelectedMediaIds: () =>
      state
        .getEffectiveSelectedSources()
        .map((source: { mediaId: number }) => source.mediaId),
    generatedArtifacts: [] as Array<any>,
    isGeneratingOutput: false,
    generatingOutputType: null as any,
    workspaceTag: "workspace:test",
    studyMaterialsPolicy: "workspace",
    audioSettings: {
      provider: "tldw" as const,
      model: "kokoro",
      voice: "af_heart",
      speed: 1,
      format: "mp3" as const
    },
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
    setSelectedModel,
    ragSearchMode: "hybrid" as "hybrid" | "vector" | "fts",
    setRagSearchMode,
    ragTopK: 8,
    setRagTopK,
    ragEnableGeneration: true,
    setRagEnableGeneration,
    ragEnableCitations: true,
    setRagEnableCitations,
    ragAdvancedOptions: {
      min_score: 0.2,
      enable_reranking: true
    } as Record<string, unknown>,
    setRagAdvancedOptions
  }

  const chatModelSettingsState = {
    apiProvider: undefined as string | undefined,
    temperature: 0.7,
    topP: 1,
    numPredict: 800,
    setApiProvider,
    setTemperature,
    setTopP,
    setNumPredict,
    updateSetting: updateModelSetting
  }

  setSelectedModel.mockImplementation((nextModel: string) => {
    messageOptionState.selectedModel = nextModel
  })
  setRagSearchMode.mockImplementation((nextMode: "hybrid" | "vector" | "fts") => {
    messageOptionState.ragSearchMode = nextMode
  })
  setRagTopK.mockImplementation((nextTopK: number | null) => {
    messageOptionState.ragTopK = nextTopK
  })
  setRagEnableGeneration.mockImplementation((enabled: boolean) => {
    messageOptionState.ragEnableGeneration = enabled
  })
  setRagEnableCitations.mockImplementation((enabled: boolean) => {
    messageOptionState.ragEnableCitations = enabled
  })
  setRagAdvancedOptions.mockImplementation((nextOptions: Record<string, unknown>) => {
    messageOptionState.ragAdvancedOptions = nextOptions
  })
  setApiProvider.mockImplementation((provider: string) => {
    chatModelSettingsState.apiProvider = provider
  })
  setTemperature.mockImplementation((nextTemperature: number) => {
    chatModelSettingsState.temperature = nextTemperature
  })
  setTopP.mockImplementation((nextTopP: number) => {
    chatModelSettingsState.topP = nextTopP
  })
  setNumPredict.mockImplementation((nextNumPredict: number | undefined) => {
    chatModelSettingsState.numPredict = nextNumPredict
  })
  updateModelSetting.mockImplementation(
    (key: keyof typeof chatModelSettingsState, value: unknown) => {
      ;(chatModelSettingsState as Record<string, unknown>)[key] = value
    }
  )

  return {
    mockRagSearch: ragSearch,
    mockSynthesizeSpeech: synthesizeSpeech,
    mockGenerateSlidesFromMedia: generateSlidesFromMedia,
    mockSubmitWorkspaceOutput: submitWorkspaceOutput,
    mockGetWorkspaceOutputStatus: getWorkspaceOutputStatus,
    mockDownloadOutput: downloadOutput,
    mockGenerateFlashcardsService: generateFlashcardsService,
    mockGenerateResearchWorkspaceArtifact: generateResearchWorkspaceArtifact,
    mockListVisualStyles: listVisualStyles,
    mockAddArtifact: addArtifact,
    mockUpdateArtifactStatus: updateArtifactStatus,
    mockRemoveArtifact: removeArtifact,
    mockSetIsGeneratingOutput: setIsGeneratingOutput,
    mockSetAudioSettings: setAudioSettings,
    mockListDecks: listDecks,
    mockGetChatModels: getChatModels,
    mockGetMediaDetails: getMediaDetails,
    mockUpsertWorkspace: upsertWorkspace,
    mockCreateDeck: createDeck,
    mockCreateFlashcard: createFlashcard,
    mockCreateFlashcardsBulk: createFlashcardsBulk,
    mockSetSelectedModel: setSelectedModel,
    mockSetRagSearchMode: setRagSearchMode,
    mockSetRagTopK: setRagTopK,
    mockSetRagEnableGeneration: setRagEnableGeneration,
    mockSetRagEnableCitations: setRagEnableCitations,
    mockSetRagAdvancedOptions: setRagAdvancedOptions,
    mockSetApiProvider: setApiProvider,
    mockSetTemperature: setTemperature,
    mockSetTopP: setTopP,
    mockSetNumPredict: setNumPredict,
    mockUpdateModelSetting: updateModelSetting,
    messageOptionStoreState: messageOptionState,
    chatModelSettingsStoreState: chatModelSettingsState,
    mockMessageSuccess: messageSuccess,
    mockMessageError: messageError,
    mockMessageInfo: messageInfo,
    mockMessageWarning: messageWarning,
    workspaceStoreState: state
  }
})
let isMobile = false

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string },
      interpolationOptions?: Record<string, unknown>
    ) => {
      if (typeof defaultValueOrOptions === "string") {
        if (!interpolationOptions) return defaultValueOrOptions
        return defaultValueOrOptions.replace(
          /\{\{(\w+)\}\}/g,
          (_match, token) => String(interpolationOptions[token] ?? "")
        )
      }
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("@/hooks/useMediaQuery", () => ({
  useMobile: () => isMobile
}))

vi.mock("../StudioPane/QuickNotesSection", () => ({
  QuickNotesSection: () => <div data-testid="quick-notes" />
}))

vi.mock("../source-location-copy", () => ({
  getWorkspaceStudioNoSourcesHint: () => "Select sources first"
}))

vi.mock("@/types/workspace", async () => {
  const actual = await vi.importActual<typeof import("@/types/workspace")>(
    "@/types/workspace"
  )
  return {
    ...actual,
    OUTPUT_TYPES: []
  }
})

vi.mock("@/services/tldw/audio-voices", () => ({
  fetchTldwVoiceCatalog: vi.fn().mockResolvedValue([])
}))

vi.mock("@/services/tts-provider", () => ({
  inferTldwProviderFromModel: vi.fn().mockReturnValue("kokoro")
}))

vi.mock("@/services/quizzes", () => ({
  generateQuiz: vi.fn()
}))

vi.mock("@/services/flashcards", () => ({
  generateFlashcards: mockGenerateFlashcardsService,
  listDecks: mockListDecks,
  createDeck: mockCreateDeck,
  createFlashcard: mockCreateFlashcard,
  createFlashcardsBulk: mockCreateFlashcardsBulk
}))

vi.mock("@/services/researchWorkspaceArtifacts", () => ({
  generateResearchWorkspaceArtifact: mockGenerateResearchWorkspaceArtifact
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    ragSearch: mockRagSearch,
    synthesizeSpeech: mockSynthesizeSpeech,
    generateSlidesFromMedia: mockGenerateSlidesFromMedia,
    getWorkspaceSources: async (workspaceId: string) => workspaceStoreState.sources.map(source => ({
      id: source.id, media_id: source.mediaId, title: source.title, workspace_id: workspaceId,
    })),
    submitWorkspaceOutput: mockSubmitWorkspaceOutput,
    getWorkspaceOutputStatus: mockGetWorkspaceOutputStatus,
    getMediaDetails: mockGetMediaDetails,
    upsertWorkspace: mockUpsertWorkspace,
    listVisualStyles: mockListVisualStyles,
    exportPresentation: vi.fn(),
    downloadOutput: mockDownloadOutput
  }
}))

vi.mock("@/services/tldw", () => ({
  tldwModels: {
    getChatModels: mockGetChatModels,
    getProviderDisplayName: (provider: string) => provider.toUpperCase()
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

const workspaceListeners = vi.hoisted(() => new Set<() => void>())
vi.mock("@/store/workspace", () => ({
  hasResearchWorkspaceMigrationTombstone: () => false,
  useWorkspaceStore: Object.assign((
    selector: (state: typeof workspaceStoreState) => unknown
  ) => selector(workspaceStoreState), {
    getState: () => workspaceStoreState,
    setState: (update: (state: typeof workspaceStoreState) => Partial<typeof workspaceStoreState>) => {
      Object.assign(workspaceStoreState, update(workspaceStoreState))
      workspaceListeners.forEach(listener => listener())
    },
    subscribe: (listener: () => void) => {
      workspaceListeners.add(listener)
      return () => workspaceListeners.delete(listener)
    }
  })
}))

vi.mock("@/components/Common/Mermaid", () => ({
  default: ({ code }: { code: string }) => <div data-testid="mermaid">{code}</div>
}))

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  return {
    ...actual,
    message: {
      useMessage: () => [
        {
          success: mockMessageSuccess,
          error: mockMessageError,
          info: mockMessageInfo,
          warning: mockMessageWarning
        },
        <></>
      ]
    }
  }
})

if (!(globalThis as unknown as { ResizeObserver?: unknown }).ResizeObserver) {
  ;(globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

const expandStudioOptionsSection = () => {
  const toggle = screen.getByRole("button", { name: /Studio Options/i })
  if (toggle.getAttribute("aria-expanded") === "false") {
    fireEvent.click(toggle)
  }
}

const expandOutputTypesSection = () => {
  const toggle = screen.getByRole("button", { name: /Create output/i })
  if (toggle.getAttribute("aria-expanded") === "false") {
    fireEvent.click(toggle)
  }
}

// Lazy viewer content can mount after the dialog opens and before it becomes visible.
const waitForVisibleViewerElement = (query: () => HTMLElement) =>
  waitFor(() => {
    const element = query()
    expect(element).toBeVisible()
    return element
  }, { timeout: 10_000 })

const expandGeneratedOutputsSection = () => {
  const toggle = screen.getByRole("button", { name: /Saved outputs/i })
  if (toggle.getAttribute("aria-expanded") === "false") {
    fireEvent.click(toggle)
  }
}

const renderExpandedStudioPane = (props: Record<string, unknown> = {}) => {
  const renderResult = render(<StudioPane {...props} />, { wrapper: MemoryRouter })
  expandStudioOptionsSection()
  expandOutputTypesSection()
  expandGeneratedOutputsSection()
  return renderResult
}

describe("StudioPane Stage 3 information architecture and UX polish", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    presentation.canonical.mockReturnValue(false)
    localStorage.removeItem("tldw:research-workspace:recent-output-types:v1")
    isMobile = false
    workspaceStoreState.selectedSourceIds = ["source-1"]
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
    workspaceStoreState.getSelectedMediaIds = () => [101]
    workspaceStoreState.generatedArtifacts = []
    workspaceStoreState.isGeneratingOutput = false
    workspaceStoreState.generatingOutputType = null
    workspaceStoreState.noteFocusTarget = null
    workspaceStoreState.workspaceId = "workspace-a"
    workspaceStoreState.workspaceName = "Workspace A"
    workspaceStoreState.studyMaterialsPolicy = "workspace"
    workspaceStoreState.audioSettings = {
      provider: "tldw",
      model: "kokoro",
      voice: "af_heart",
      speed: 1,
      format: "mp3"
    }
    messageOptionStoreState.selectedModel = "gpt-4o-mini"
    messageOptionStoreState.ragSearchMode = "hybrid"
    messageOptionStoreState.ragTopK = 8
    messageOptionStoreState.ragEnableGeneration = true
    messageOptionStoreState.ragEnableCitations = true
    messageOptionStoreState.ragAdvancedOptions = {
      min_score: 0.2,
      enable_reranking: true
    }
    chatModelSettingsStoreState.apiProvider = undefined
    chatModelSettingsStoreState.temperature = 0.7
    chatModelSettingsStoreState.topP = 1
    chatModelSettingsStoreState.numPredict = 800
    vi.mocked(fetchTldwVoiceCatalog).mockResolvedValue([])
    vi.mocked(inferTldwProviderFromModel).mockReturnValue("kokoro")

    let artifactCounter = 0
    mockAddArtifact.mockImplementation((artifactData: any) => {
      artifactCounter += 1
      const artifact = {
        ...artifactData,
        id: `artifact-${artifactCounter}`,
        createdAt: new Date("2026-02-18T00:00:00.000Z")
      }
      workspaceStoreState.generatedArtifacts = [artifact, ...workspaceStoreState.generatedArtifacts]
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
                  ...updates
                }
              : artifact
        )
      }
    )

    mockSetIsGeneratingOutput.mockImplementation(
      (isGenerating: boolean, outputType: string | null = null) => {
        workspaceStoreState.isGeneratingOutput = isGenerating
        workspaceStoreState.generatingOutputType = isGenerating ? outputType : null
      }
    )

    mockListDecks.mockResolvedValue([])
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "ATP powers cellular respiration in cells."
      }
    })
    mockCreateDeck.mockResolvedValue({
      id: 7,
      name: "Workspace A - DSPy Prompting Talk"
    })
    mockUpsertWorkspace.mockResolvedValue({
      id: "workspace-a",
      name: "Workspace A",
      study_materials_policy: "workspace"
    })
    mockCreateFlashcardsBulk.mockResolvedValue({
      items: [{ uuid: "card-1", deck_id: 7 }],
      count: 1,
      total: 1
    })
    mockGetChatModels.mockResolvedValue([
      { id: "gpt-4o-mini", name: "GPT-4o Mini", provider: "openai", type: "chat" },
      { id: "llama-3.1-8b", name: "Llama 3.1 8B", provider: "ollama", type: "chat" }
    ])
    mockRagSearch.mockResolvedValue({ generation: "summary" })
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "audio_overview",
      content: "Audio script",
      data: {},
      claim_verification: createGroundedClaimVerification()
    })
    mockSynthesizeSpeech.mockResolvedValue(new ArrayBuffer(8))
    mockGenerateSlidesFromMedia.mockResolvedValue({
      id: "presentation-1",
      title: "Slides",
      theme: "default",
      slides: [
        {
          order: 0,
          layout: "title",
          title: "ATP Overview",
          content: "Cellular respiration depends on ATP transfer.",
          speaker_notes: "Introduce ATP as the energy currency of the cell."
        },
        {
          order: 1,
          layout: "content",
          title: "Key Mechanism",
          content: "Mitochondria convert chemical energy into ATP through respiration.",
          speaker_notes: "Connect the mechanism back to the selected source."
        }
      ],
      version: 1,
      created_at: "2026-02-18T00:00:00.000Z"
    })
    mockListVisualStyles.mockResolvedValue([
      {
        id: "minimal-academic",
        name: "Minimal Academic",
        scope: "builtin",
        description: "Structured, restrained, study-first slides.",
        generation_rules: {},
        artifact_preferences: [],
        appearance_defaults: { theme: "white" },
        fallback_policy: {},
        version: 1
      },
      {
        id: "timeline",
        name: "Timeline",
        scope: "builtin",
        description: "Chronology-forward deck structure.",
        generation_rules: {},
        artifact_preferences: ["timeline"],
        appearance_defaults: { theme: "beige" },
        fallback_policy: {},
        version: 1
      }
    ])
  })



  it("does not claim indexing continues for idle partial text", () => {
    Object.assign(workspaceStoreState.sources[0], {
      status: "processing",
      readiness: { text_extracted: true, fts_ready: true, citation_ready: true },
      statusDetails: { lifecycleState: "partially_queryable", statusReason: "vector_index_pending" }
    })
    render(<StudioPane />)
    expect(screen.queryByText(/indexing continues|still indexing/i)).not.toBeInTheDocument()
  })

  it("explains an idle selected source that is not ready", () => {
    Object.assign(workspaceStoreState.sources[0], {
      status: "processing",
      readiness: { text_extracted: false, fts_ready: false, citation_ready: false },
      statusDetails: { lifecycleState: "extracting", statusReason: "extraction_pending" }
    })
    render(<StudioPane />)
    expect(screen.getAllByText(/1 selected source is not ready\. Check its status in Sources\./).length).toBeGreaterThan(0)
    expect(screen.queryByText(/still indexing/i)).not.toBeInTheDocument()
  })

  it("counts sources that are not ready beside failed and usable ones", () => {
    const [ready] = workspaceStoreState.sources
    const waiting = { status: "processing", statusDetails: { lifecycleState: "extracting" } }
    workspaceStoreState.sources = [
      ready,
      { ...ready, ...waiting, id: "waiting-1", mediaId: 901 },
      { ...ready, ...waiting, id: "waiting-2", mediaId: 902 },
      { ...ready, status: "error", id: "failed", mediaId: 903 }
    ]
    workspaceStoreState.selectedSourceIds = workspaceStoreState.sources.map(({ id }: { id: string }) => id)
    render(<StudioPane />)
    expect(screen.getByText("Some selected sources are not ready")).toBeInTheDocument()
    expect(screen.getByText(
      "2 selected sources are not ready. Check their status in Sources. Also selected: 1 failed. Studio will use the 1 source with extracted text for now."
    )).toBeInTheDocument()
  })

  it("closes saved ACP provenance when its workspace changes", async () => {
    const originalWorkspace = workspaceStoreState.workspaceId
    workspaceStoreState.generatedArtifacts = [{
      id: "acp-run-1-v1", type: "report", title: "Saved ACP result",
      status: "completed", content: "Selene tours start Friday at 18:00.",
      createdAt: new Date("2026-10-30T00:00:00Z"),
      producerMetadata: { producerType: "acp_agent_task", sessionId: "owned-session", runId: "1" },
    }]
    const tree = () => <ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>
    const view = render(tree())
    try {
      expandGeneratedOutputsSection()
      fireEvent.click(screen.getByRole("button", { name: "View" }))
      const dialog = await screen.findByRole("dialog")
      await waitFor(() => expect(within(dialog).getByText("Selene tours start Friday at 18:00.", { exact: true })).toBeVisible())
      workspaceStoreState.workspaceId = "different-owned-workspace"
      view.rerender(tree())
      await waitFor(() => expect(dialog).not.toBeInTheDocument())
    } finally {
      workspaceStoreState.workspaceId = originalWorkspace
    }
  })

  it.each(["account", "unmount"] as const)("retires saved ACP provenance and watchers on %s", async reason => {
    workspaceStoreState.generatedArtifacts = [{
      id: "acp-run-1-v1", type: "report", title: "Saved ACP result",
      status: "completed", content: "Selene tours start Friday at 18:00.",
      createdAt: new Date("2026-10-30T00:00:00Z"),
      producerMetadata: { producerType: "acp_agent_task", sessionId: "owned-session", runId: "1" },
    }]
    const added = vi.spyOn(window, "addEventListener")
    const removed = vi.spyOn(window, "removeEventListener")
    const view = render(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
    try {
      expandGeneratedOutputsSection()
      const mountedListenerCount = added.mock.calls.length
      fireEvent.click(screen.getByRole("button", { name: "View" }))
      const dialog = await screen.findByRole("dialog")
      await waitFor(() => expect(within(dialog).getByText("Selene tours start Friday at 18:00.", { exact: true })).toBeVisible())
      const watchers = added.mock.calls.slice(reason === "account" ? mountedListenerCount : 0).filter(([name]) => name === "tldw:auth-principal-changed").map(([, listener]) => listener)
      expect(watchers.length).toBeGreaterThan(0)
      if (reason === "account") fireEvent(window, new Event("tldw:auth-principal-changed"))
      else view.unmount()
      await waitFor(() => expect(dialog).not.toBeInTheDocument())
      for (const listener of watchers) expect(removed).toHaveBeenCalledWith("tldw:auth-principal-changed", listener)
    } finally { view.unmount(); added.mockRestore(); removed.mockRestore() }
  })

  it("opens a stored audio file in the contextual viewer and aborts it on close", async () => {
    const audio = {
      id: "saved-audio", type: "audio_overview", title: "Saved audio", status: "completed", content: "Selene tours.",
      createdAt: new Date("2026-10-30T00:00:00Z"), audioFormat: "wav",
      exportRefs: [{ sourceType: "storage_file", fileId: 47, format: "wav", status: "ready" }],
    }
    workspaceStoreState.generatedArtifacts = [audio]
    storedAudioRead.mockResolvedValue(new Blob(["audio"], { type: "audio/wav" }))
    const StandardURL = URL
    const revoke = vi.fn()
    class AudioURL extends StandardURL { static createObjectURL = () => "blob:saved-audio"; static revokeObjectURL = revoke }
    vi.stubGlobal("URL", AudioURL)
    const view = render(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
    try {
      expandGeneratedOutputsSection()
      fireEvent.click(screen.getByRole("button", { name: "View" }))
      const player = await waitForVisibleViewerElement(() => screen.getByLabelText("Saved Audio Summary"))
      expect(player).toHaveAttribute("src", "blob:saved-audio")
      expect(storedAudioRead).toHaveBeenCalledWith(audio, expect.objectContaining({ workspaceId: "workspace-a" }))
      const signal = storedAudioRead.mock.calls[0][1].signal as AbortSignal
      const dialog = screen.getByRole("dialog")
      fireEvent.click(within(dialog).getByRole("button", { name: "OK" }))
      await waitFor(() => expect(dialog).not.toBeInTheDocument())
      expect(signal.aborted).toBe(true)
      expect(revoke).toHaveBeenCalledExactlyOnceWith("blob:saved-audio")
    } finally { view.unmount(); vi.unstubAllGlobals() }
  })

  it("opens a synced image without any local output handle", async () => {
    const image = {
      id: "image", type: "infographic", title: "Synced diagram", status: "completed",
      workspaceArtifactId: "image", workspaceArtifactVersion: 2, createdAt: new Date(),
      versionMetadata: { studioFile: {
        display_name: "Diagram.png", mime_type: "image/png", size_bytes: 3, sha256: "a".repeat(64),
      } },
    }
    workspaceStoreState.generatedArtifacts = [image]
    storedAudioRead.mockResolvedValue(new Blob(["png"], { type: "image/png" }))
    class FileURL extends URL {
      static createObjectURL = () => "blob:diagram"
      static revokeObjectURL = vi.fn()
    }
    vi.stubGlobal("URL", FileURL)
    const view = render(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
    try {
      expandGeneratedOutputsSection()
      fireEvent.click(screen.getByRole("button", { name: "View" }))
      expect(await screen.findByRole("img", { name: image.title })).toHaveAttribute("src", "blob:diagram")
      expect(storedAudioRead).toHaveBeenCalledWith(image, expect.objectContaining({ workspaceId: "workspace-a" }))
      expect(mockDownloadOutput).not.toHaveBeenCalled()
    } finally { view.unmount(); vi.unstubAllGlobals() }
  })

  describe("saved output history", () => {
    const button = (name: string) => screen.getByRole("button", { name })
    const old = {
      title: "Original", artifact_type: "quiz", content: "<img src='https://example.invalid/pixel'>",
      content_type: "text/markdown", source_ids: ["source-1"], summary: null, preview_text: null,
      metadata: { sourceDetails: [{ title: "Field notes" }] },
      data: { questions: [{ question: "Where?", options: ["Paris", "London"], answer: "Paris", explanation: "In France" }] }
    }
    const open = async (first: Record<string, unknown> = {}, latest: Record<string, unknown> = {}) => {
      const current = { ...old, title: "Today", content: "Today's text", data: {}, ...latest }
      const artifact = bindWorkspaceArtifactOrigin<GeneratedArtifact>({
        id: "output", workspaceArtifactId: "output", workspaceArtifactVersion: 9,
        title: current.title, type: current.artifact_type as GeneratedArtifact["type"],
        status: "completed", reviewStatus: "draft", createdAt: new Date(),
        content: current.content, contentType: current.content_type,
        versionMetadata: latest.file ? { studioFile: latest.file } : undefined
      }, "stage3:alice", "workspace-a")
      workspaceStoreState.generatedArtifacts = [artifact]
      historyRequest.mockReset().mockResolvedValueOnce({
        workspace_id: "workspace-a", artifact_id: "output", version: 9,
        versions: [{ ...old, ...first }, current]
      })
      render(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
      fireEvent.click(button("Version history"))
      const picker = await waitForVisibleViewerElement(() => screen.getByLabelText("Saved version"))
      expect(button("Restore version 2")).toBeDisabled()
      fireEvent.change(picker, { target: { value: "1" } })
      expect(historyRequest).toHaveBeenCalledOnce()
      return artifact
    }

    it("previews passive text, sources and quiz data, then restores the selected version on the same card", async () => {
      await open()
      expect(screen.getByText(old.content)).toBeVisible()
      expect(screen.getByRole("dialog").querySelector("img")).toBeNull()
      for (const value of ["Field notes", "Where?", "London", "In France"]) expect(screen.getByText(value)).toBeVisible()
      historyRequest.mockResolvedValueOnce({
        ...old, workspace_id: "workspace-a", id: "output", status: "completed", review_state: "draft",
        version: 10, created_at: "2026-12-11T21:00:00Z",
        version_metadata: { workspaceClient: { schemaVersion: 1, data: old.data } },
        source_lineage: { sources: [{ sourceId: "source-1", title: "Field notes", mediaId: 101 }] }
      })
      fireEvent.click(button("Restore version 1"))
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(workspaceStoreState.generatedArtifacts).toMatchObject([
        { id: "output", workspaceArtifactVersion: 10, title: "Original", data: old.data }
      ])
      expect(historyRequest).toHaveBeenCalledTimes(2)
      expect(mockMessageSuccess).toHaveBeenCalledOnce()
    })

    it("preserves the card and preview after a stale restore and never resubmits", async () => {
      const artifact = await open(
        { artifact_type: "flashcards", data: { flashcards: [{ front: "River", back: "Seine" }] } },
        { artifact_type: "flashcards" }
      )
      historyRequest.mockRejectedValueOnce(Object.assign(new Error("Conflict"), { status: 409 }))
      fireEvent.click(button("Restore version 1"))
      expect(await screen.findByRole("alert")).toHaveTextContent(/restore/i)
      expect(screen.getByText("River")).toBeVisible()
      expect(screen.getByText("Seine")).toBeVisible()
      expect(workspaceStoreState.generatedArtifacts[0]).toBe(artifact)
      expect(historyRequest).toHaveBeenCalledTimes(2)
      expect(mockMessageSuccess).not.toHaveBeenCalled()
    })

    it("shows original file details without downloading and retires a pending restore on account change", async () => {
      isMobile = true
      const file = { display_name: "Talk.pdf", mime_type: "application/pdf", size_bytes: 42, sha256: "f".repeat(64) }
      const artifact = await open(
        { artifact_type: "slides", file, content: "", data: {} },
        { artifact_type: "slides", file: { ...file, display_name: "Lecture.pdf" } }
      )
      expect(screen.getByText("Talk.pdf")).toBeVisible()
      expect(screen.getByText(/42 bytes/)).toBeVisible()
      expect(storedAudioRead).not.toHaveBeenCalled()
      expect(screen.queryByRole("button", { name: "Edit presentation" })).toBeNull()
      let finish!: () => void
      historyRequest.mockReturnValueOnce(new Promise<void>(resolve => { finish = resolve }))
      fireEvent.click(button("Restore version 1"))
      await waitFor(() => expect(historyRequest).toHaveBeenCalledTimes(2))
      expect(button("Restore version 1")).toBeDisabled()
      expect(screen.getByLabelText("Saved version")).toBeDisabled()
      const signal = historyRequest.mock.calls[1][0].abortSignal
      fireEvent(window, new Event("tldw:auth-principal-changed"))
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(signal.aborted).toBe(true)
      await act(async () => finish())
      expect(workspaceStoreState.generatedArtifacts[0]).toBe(artifact)
      expect(mockMessageSuccess).not.toHaveBeenCalled()
    })
  })

  describe("presentation projects", () => {
    const tree = () => (
      <ConfigProvider theme={{ token: { motion: false } }}>
        <MemoryRouter><StudioPane /></MemoryRouter>
      </ConfigProvider>
    )
    const button = (name: string) => screen.getByRole("button", { name })
    const change = (label: string, value: string) =>
      fireEvent.change(screen.getByLabelText(label), { target: { value } })
    const attach = (label: string, file: File) =>
      fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } })
    const draft = (patch: Partial<GeneratedArtifact> = {}) =>
      bindWorkspaceArtifactOrigin<GeneratedArtifact>({
        id: "project", workspaceArtifactId: "project-id", workspaceArtifactVersion: 4,
        title: "Card label", type: "slides", status: "completed", reviewStatus: "draft",
        createdAt: new Date(),
        versionMetadata: { studioFile: {
          display_name: "Project.json", mime_type: "application/json",
          size_bytes: 140, sha256: "e".repeat(64)
        } },
        ...patch
      }, "stage3:alice", "workspace-a")

    beforeEach(() => {
      presentation.canonical.mockReturnValue(true)
      presentation.save.mockResolvedValue(draft())
      workspaceStoreState.selectedSourceIds = []
      messageOptionStoreState.selectedModel = ""
    })

    const map = "sha256:4f774e8df57c95d3897612b4f0d2b34c61d4899bdcc938cc24cff86a2cfd3da7"
    const voice = "sha256:220fa0a0ee1023a3d0308e5d844a9b2c8229a287bdc7b3988fa279983da80d5e"
    const first = {
      title: "Expedition", theme: "ocean",
      slides: [
        {
          order: 1, title: "Route", content: "On foot", speaker_notes: "Show the map",
          metadata: {
            images: [{ asset_ref: map, alt: "Old route" }],
            studio: { audio: { asset_ref: voice } }
          }
        },
        { order: 2, content: "Arrive at camp" }
      ]
    }
    const second = { title: "Survey", slides: [{ content: "By boat" }] }
    const current = { title: "Return", slides: [{ content: "Home" }] }
    const assets = {
      [map]: { mime: "image/gif", data_b64: "R0lGODlhMTIzNDU2" },
      [voice]: { mime: "audio/mpeg", data_b64: "SUQzQUJDREVGR0hJ" }
    }
    const projectFile = () => new Blob([JSON.stringify({
      ...current, history: { versions: [first, second], assets }
    })], { type: "application/json" })

    const editWithHistory = async () => {
      const artifact = draft()
      workspaceStoreState.generatedArtifacts = [artifact]
      presentation.load.mockImplementationOnce((_workspace, _artifact, signal) =>
        readStudioProject(projectFile(), signal))
      render(tree())
      fireEvent.click(button("Edit presentation"))
      const content = await waitForVisibleViewerElement(() => screen.getByLabelText("Slide content"))
      expect(content).toHaveValue("Home")
      return artifact
    }

    it("previews saved versions without a write and restores the selected slides on the pinned card", async () => {
      const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {})
      const artifact = await editWithHistory()
      fireEvent.click(button("Version history"))
      expect(screen.getByRole("option", { name: /Version 3.*current.*Return/i, selected: true })).toBeInTheDocument()
      expect(button("Restore version 3")).toBeDisabled()
      expect(screen.queryByLabelText("Slide content")).toBeNull()
      change("Saved version", "1")
      expect(screen.getByText("On foot")).toBeVisible()
      expect(screen.getByText("Show the map")).toBeInTheDocument()
      expect(screen.getByRole("img", { name: "Old route" }))
        .toHaveAttribute("src", "data:image/gif;base64,R0lGODlhMTIzNDU2")
      expect(screen.getByLabelText("Slide 1 narration"))
        .toHaveAttribute("src", "data:audio/mpeg;base64,SUQzQUJDREVGR0hJ")
      fireEvent.click(button("Next slide"))
      expect(pause).toHaveBeenCalledOnce()
      expect(screen.getByText("Arrive at camp")).toBeVisible()
      change("Saved version", "2")
      expect(screen.getByText("By boat")).toBeVisible()
      expect(presentation.save).not.toHaveBeenCalled()
      change("Saved version", "1")
      fireEvent.click(button("Restore version 1"))
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(presentation.save).toHaveBeenCalledExactlyOnceWith(
        "workspace-a", artifact, expect.any(Object), expect.any(AbortSignal))
      const saved = await encodeStudioProject(presentation.save.mock.calls[0][2], new AbortController().signal)
      expect(JSON.parse(saved)).toEqual({ ...first, assets, history: { versions: [first, second, current] } })
    })

    it("keeps unsaved changes and slide position separate from read-only version previews", async () => {
      isMobile = true
      await editWithHistory()
      fireEvent.click(button("Add slide"))
      change("Slide content", "Still editing")
      fireEvent.click(button("Version history"))
      expect(screen.getByText("Home")).toBeVisible()
      expect(button("Next slide")).toBeDisabled()
      change("Saved version", "2")
      expect(button("Restore version 2")).toBeDisabled()
      fireEvent.click(button("Back to editor"))
      expect(screen.getByLabelText("Slide content")).toHaveValue("Still editing")
      expect(button("Save presentation")).toBeEnabled()
      expect(presentation.save).not.toHaveBeenCalled()
    })

    it("keeps the preview and original deck intact when a newer revision blocks restore", async () => {
      await editWithHistory()
      presentation.save.mockRejectedValueOnce(new Error("Conflict"))
      fireEvent.click(button("Version history"))
      change("Saved version", "2")
      fireEvent.click(button("Restore version 2"))
      expect(await screen.findByRole("alert")).toHaveTextContent(/restore/i)
      expect(screen.getByText("By boat")).toBeVisible()
      fireEvent.click(button("Back to editor"))
      expect(screen.getByLabelText("Slide content")).toHaveValue("Home")
      expect(button("Save presentation")).toBeDisabled()
      expect(mockMessageSuccess).not.toHaveBeenCalled()
      expect(presentation.save).toHaveBeenCalledOnce()
    })

    it("cancels a pending restore on account changes and ignores late success", async () => {
      await editWithHistory()
      let finish!: () => void
      presentation.save.mockReturnValueOnce(new Promise<void>(resolve => { finish = resolve }))
      fireEvent.click(button("Version history"))
      change("Saved version", "2")
      fireEvent.click(button("Restore version 2"))
      expect(button("Restore version 2")).toBeDisabled()
      expect(button("Restore version 2")).toHaveAttribute("aria-busy", "true")
      expect(screen.getByLabelText("Saved version")).toBeDisabled()
      const signal = presentation.save.mock.calls[0][3]
      fireEvent(window, new Event("tldw:auth-principal-changed"))
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(signal.aborted).toBe(true)
      await act(async () => finish())
      expect(mockMessageSuccess).not.toHaveBeenCalled()
    })

    it("downloads only the current presentation, omitting removed slides and media", async () => {
      workspaceStoreState.generatedArtifacts = [draft()]
      storedAudioRead.mockResolvedValueOnce(projectFile())
      const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {})
      class FileURL extends URL {
        static createObjectURL = vi.fn((_blob: Blob | MediaSource) => "blob:copy")
        static revokeObjectURL = vi.fn()
      }
      vi.stubGlobal("URL", FileURL)
      try {
        render(tree())
        fireEvent.click(button("Download"))
        await waitFor(() => expect(click).toHaveBeenCalledOnce())
        const copy = FileURL.createObjectURL.mock.calls[0][0] as Blob
        expect(JSON.parse(await copy.text())).toEqual(current)
      } finally {
        vi.unstubAllGlobals()
      }
    })

    it("creates a project without sources or a model and moves slide text, notes and media together", async () => {
      const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {})
      render(tree())
      fireEvent.click(button("New presentation"))
      await screen.findByLabelText("Project title")
      expect(screen.queryByRole("button", { name: "Version history" })).toBeNull()
      expect(button("Delete slide")).toBeDisabled()
      change("Project title", "Expedition")
      change("Slide title", "Route")
      change("Slide content", "On foot")
      change("Speaker notes", "Show map")
      attach("Add image", new File(["GIF89a123456"], "map.gif", { type: "image/gif" }))
      expect(await screen.findByRole("img", { name: "Slide 1 image 1" }))
        .toHaveAttribute("src", "data:image/gif;base64,R0lGODlhMTIzNDU2")
      attach("Add narration", new File(["ID3ABCDEFGHI"], "route.mp3", { type: "audio/mpeg" }))
      expect(await screen.findByLabelText("Slide 1 narration"))
        .toHaveAttribute("src", "data:audio/mpeg;base64,SUQzQUJDREVGR0hJ")
      fireEvent.click(button("Add slide"))
      expect(pause).toHaveBeenCalledOnce()
      change("Slide content", "Introduction")
      fireEvent.click(button("Move slide up"))
      expect(screen.getByLabelText("Slide content")).toHaveValue("Introduction")
      fireEvent.click(button("Next slide"))
      expect(screen.getByLabelText("Slide 2 narration")).toBeInTheDocument()
      expect(screen.getByLabelText("Speaker notes")).toHaveValue("Show map")
      fireEvent.click(button("Save presentation"))
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(presentation.save).toHaveBeenCalledExactlyOnceWith("workspace-a", null, expect.objectContaining({
        title: "Expedition",
        slides: [
          expect.objectContaining({ content: "Introduction" }),
          expect.objectContaining({
            title: "Route", content: "On foot", speaker_notes: "Show map",
            metadata: expect.objectContaining({
              images: [expect.objectContaining({ asset_ref: expect.stringMatching(/^sha256:/) })],
              studio: expect.objectContaining({ audio: expect.objectContaining({ asset_ref: expect.stringMatching(/^sha256:/) }) })
            })
          })
        ]
      }), expect.any(AbortSignal))
      expect(mockGenerateSlidesFromMedia).not.toHaveBeenCalled()
    })

    it("shows the title limit before a new mobile presentation can be saved", async () => {
      isMobile = true
      render(tree())
      fireEvent.click(button("New presentation"))
      const title = await screen.findByLabelText("Project title")
      expect(button("Save presentation")).toBeEnabled()
      change("Project title", "   ")
      expect(title).toBeInvalid()
      expect(button("Save presentation")).toBeDisabled()
      change("Project title", "a".repeat(1025))
      expect(title).toBeInvalid()
      expect(screen.getByRole("alert")).toHaveTextContent("1,024")
      expect(button("Save presentation")).toBeDisabled()
      change("Project title", "a".repeat(1024))
      expect(title).toBeValid()
      expect(button("Save presentation")).toBeEnabled()
    })

    it.each(["native", "synced"])("edits the pinned %s draft and retains unsaved edits after a conflict", async kind => {
      const artifact = draft(kind === "native"
        ? { versionMetadata: undefined, presentationId: "original", presentationVersion: 6 }
        : {})
      workspaceStoreState.generatedArtifacts = [artifact]
      const file = new Blob([JSON.stringify({
        title: "Project title inside file", theme: "ocean",
        slides: [
          { content: "Discard me" },
          { content: "Original", layout: "two-column", speaker_notes: "Cue" }
        ]
      })], { type: "application/json" })
      presentation.load.mockImplementationOnce((_workspace, _artifact, signal) => readStudioProject(file, signal))
      presentation.save.mockRejectedValueOnce(new Error("Conflict"))
      render(tree())
      fireEvent.click(button("Edit presentation"))
      expect(await screen.findByLabelText("Project title")).toHaveValue("Project title inside file")
      expect(presentation.load).toHaveBeenCalledWith("workspace-a", artifact, expect.any(AbortSignal))
      fireEvent.click(button("Version history"))
      expect(screen.getByLabelText("Saved version")).toHaveValue("1")
      expect(button("Restore version 1")).toBeDisabled()
      fireEvent.click(button("Back to editor"))
      fireEvent.click(button("Delete slide"))
      expect(screen.getByLabelText("Slide content")).toHaveValue("Original")
      change("Slide content", "Revised")
      fireEvent.click(button("Save presentation"))
      expect(await screen.findByRole("alert")).toHaveTextContent(/save/i)
      expect(screen.getByLabelText("Slide content")).toHaveValue("Revised")
      expect(presentation.save).toHaveBeenCalledExactlyOnceWith("workspace-a", artifact,
        expect.objectContaining({
          theme: "ocean",
          slides: [expect.objectContaining({ content: "Revised", layout: "two-column", speaker_notes: "Cue" })]
        }), expect.any(AbortSignal))
      fireEvent.click(button("Cancel"))
      fireEvent.click(button("Keep editing"))
      expect(screen.getByLabelText("Slide content")).toHaveValue("Revised")
      fireEvent.click(button("Cancel"))
      fireEvent.click(button("Discard changes"))
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(presentation.save).toHaveBeenCalledTimes(1)
    })

    it("keeps valid media after a bad replacement and unlinks individual files", async () => {
      vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {})
      render(tree())
      fireEvent.click(button("New presentation"))
      await screen.findByLabelText("Project title")
      change("Slide content", "Test")
      attach("Add image", new File(["GIF89a123456"], "first.gif", { type: "image/gif" }))
      await screen.findByRole("img", { name: "Slide 1 image 1" })
      attach("Add image", new File(["GIF89aSECOND"], "second.gif", { type: "image/gif" }))
      await screen.findByRole("img", { name: "Slide 1 image 2" })
      attach("Add narration", new File(["ID3ABCDEFGHI"], "route.mp3", { type: "audio/mpeg" }))
      await screen.findByLabelText("Slide 1 narration")
      attach("Replace narration", new File(["<html>"], "bad.mp3", { type: "audio/mpeg" }))
      expect(await screen.findByRole("alert")).toHaveTextContent(/audio|narration/i)
      expect(screen.getByLabelText("Slide 1 narration")).toHaveAttribute("src", "data:audio/mpeg;base64,SUQzQUJDREVGR0hJ")
      fireEvent.click(button("Unlink image 1"))
      expect(screen.getByRole("img", { name: "Slide 1 image 1" }))
        .toHaveAttribute("src", "data:image/gif;base64,R0lGODlhU0VDT05E")
      fireEvent.click(button("Unlink narration"))
      expect(screen.queryByLabelText("Slide 1 narration")).toBeNull()
      expect(presentation.save).not.toHaveBeenCalled()
    })

    it.each(["account", "workspace"])("retires a pending project load on %s change", async reason => {
      workspaceStoreState.generatedArtifacts = [draft()]
      presentation.load.mockReturnValueOnce(new Promise(() => {}))
      const view = render(tree())
      fireEvent.click(button("Edit presentation"))
      await waitFor(() => expect(presentation.load).toHaveBeenCalledOnce())
      const signal = presentation.load.mock.calls[0][2] as AbortSignal
      if (reason === "account") fireEvent(window, new Event("tldw:auth-principal-changed"))
      else {
        workspaceStoreState.workspaceId = "workspace-b"
        view.rerender(tree())
      }
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(signal.aborted).toBe(true)
      expect(presentation.save).not.toHaveBeenCalled()
    })

    it("retires a draft even when a workspace switch is reversed before the next render", async () => {
      render(tree())
      const initialListeners = workspaceListeners.size
      fireEvent.click(button("New presentation"))
      await screen.findByLabelText("Project title")
      change("Slide content", "Private draft")
      act(() => {
        workspaceStoreState.workspaceId = "workspace-b"
        workspaceListeners.forEach(notify => notify())
        workspaceStoreState.workspaceId = "workspace-a"
        workspaceListeners.forEach(notify => notify())
      })
      expect(screen.queryByRole("dialog")).toBeNull()
      expect(workspaceListeners.size).toBe(initialListeners)
      expect(presentation.save).not.toHaveBeenCalled()
    })

    it("locks a pending save and aborts it when the account changes", async () => {
      presentation.save.mockReturnValueOnce(new Promise(() => {}))
      render(tree())
      fireEvent.click(button("New presentation"))
      await screen.findByLabelText("Project title")
      change("Slide content", "Private draft")
      const save = button("Save presentation")
      fireEvent.click(save)
      expect(save).toBeDisabled()
      expect(screen.getByLabelText("Slide content")).toBeDisabled()
      const signal = presentation.save.mock.calls[0][3] as AbortSignal
      fireEvent(window, new Event("tldw:auth-principal-changed"))
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(signal.aborted).toBe(true)
    })

    it("never offers to replace an unreadable project with a blank one", async () => {
      workspaceStoreState.generatedArtifacts = [draft()]
      presentation.load.mockRejectedValueOnce(new Error("Invalid file"))
        .mockResolvedValueOnce({ title: "From the server", slides: [{ content: "Verified" }] })
      render(tree())
      fireEvent.click(button("Edit presentation"))
      expect(await screen.findByRole("alert")).toHaveTextContent(/open/i)
      expect(screen.queryByRole("button", { name: "Save presentation" })).toBeNull()
      fireEvent.click(button("Retry"))
      expect(await screen.findByLabelText("Slide content")).toHaveValue("Verified")
      expect(button("Save presentation")).toBeDisabled()
      fireEvent.click(button("Cancel"))
      await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
      expect(presentation.save).not.toHaveBeenCalled()
    })

    it("leaves non-draft, unpinned and PDF outputs read-only and hides creation in local workspaces", () => {
      presentation.canonical.mockReturnValue(false)
      workspaceStoreState.generatedArtifacts = [
        draft({ id: "accepted", reviewStatus: "accepted" }),
        draft({ id: "unpinned", versionMetadata: undefined, presentationId: "unversioned" }),
        draft({ id: "pdf", versionMetadata: { studioFile: {
          display_name: "file.pdf", mime_type: "application/pdf", size_bytes: 42, sha256: "f".repeat(64)
        } } })
      ]
      render(tree())
      expect(screen.queryByRole("button", { name: "New presentation" })).toBeNull()
      expect(screen.queryByRole("button", { name: "Edit presentation" })).toBeNull()
    })
  })

  it("opens plain synced JSON slides as text and keeps the authenticated original download", async () => {
    const deck = {
      id: "slides", type: "slides", title: "Synced talk", status: "completed",
      workspaceArtifactId: "slides", workspaceArtifactVersion: 2, createdAt: new Date(),
      versionMetadata: { studioFile: {
        display_name: "Topic.json", mime_type: "application/json", size_bytes: 123, sha256: "b".repeat(64),
      } },
    }
    workspaceStoreState.generatedArtifacts = [deck]
    const content = '<img src="https://example.invalid/pixel"> Results'
    const blob = new Blob([JSON.stringify({
      title: "Synced talk", slides: [{ content, title: null, speaker_notes: "Read later" }],
    })], { type: "application/json" })
    storedAudioRead.mockResolvedValue(blob)
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {})
    class FileURL extends URL {
      static createObjectURL = vi.fn(() => "blob:deck")
      static revokeObjectURL = vi.fn()
    }
    vi.stubGlobal("URL", FileURL)
    const view = render(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
    try {
      expandGeneratedOutputsSection()
      fireEvent.click(screen.getByRole("button", { name: "View" }))
      const dialog = await screen.findByRole("dialog")
      await waitFor(() => expect(within(dialog).getByText(content)).toBeVisible())
      expect(dialog.querySelector("img, audio")).toBeNull()
      expect(storedAudioRead).toHaveBeenCalledWith(deck, expect.objectContaining({ workspaceId: "workspace-a" }))
      expect(FileURL.createObjectURL).not.toHaveBeenCalled()
      fireEvent.click(within(dialog).getByRole("button", { name: "Download Topic.json" }))
      await waitFor(() => expect(click).toHaveBeenCalledTimes(1))
      expect(storedAudioRead).toHaveBeenCalledTimes(2)
      expect(FileURL.createObjectURL).toHaveBeenCalledExactlyOnceWith(blob)
      expect(mockGenerateSlidesFromMedia).not.toHaveBeenCalled()
      expect(mockDownloadOutput).not.toHaveBeenCalled()
    } finally { view.unmount(); vi.unstubAllGlobals() }
  })

  it("offers a download of the original deck when a synced presentation has no rendered preview", async () => {
    workspaceStoreState.generatedArtifacts = [{
      id: "slides", type: "slides", title: "Synced talk", status: "completed",
      workspaceArtifactId: "slides", workspaceArtifactVersion: 2, createdAt: new Date(),
      versionMetadata: { studioFile: {
        display_name: "Topic.pdf", mime_type: "application/pdf", size_bytes: 3, sha256: "b".repeat(64),
      } },
    }]
    const view = render(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
    try {
      expandGeneratedOutputsSection()
      fireEvent.click(screen.getByRole("button", { name: "View" }))
      await waitForVisibleViewerElement(() =>
        within(screen.getByRole("dialog")).getByRole("button", { name: "Download Topic.pdf" })
      )
      expect(mockDownloadOutput).not.toHaveBeenCalled()
    } finally { view.unmount() }
  })

  it("opens saved ACP provenance in the current router context", async () => {
    workspaceStoreState.generatedArtifacts = [{
      id: "acp-run-1-v1", type: "report", title: "Saved ACP result",
      status: "completed", content: "Selene tours start Friday at 18:00.",
      createdAt: new Date("2026-10-30T00:00:00Z"),
      producerMetadata: { producerType: "acp_agent_task", sessionId: "owned-session", runId: "1" },
      data: { acpRun: { runId: 1, sessionId: "owned-session", status: "completed" } },
    }]
    render(<ConfigProvider theme={{ token: { motion: false } }}><MemoryRouter><StudioPane /></MemoryRouter></ConfigProvider>)
    expandGeneratedOutputsSection()
    fireEvent.click(screen.getByRole("button", { name: "View" }))
    const dialog = await screen.findByRole("dialog")
    expect(dialog.querySelector(".ant-modal-title")).toHaveTextContent("Saved ACP result")
    await waitFor(() => expect(within(dialog).getByText("Selene tours start Friday at 18:00.", { exact: true })).toBeVisible())
    expect(within(dialog).getByRole("link", { name: /session/i })).toHaveAttribute(
      "href", "/acp-playground?session=owned-session"
    )
    fireEvent.click(within(dialog).getByRole("button", { name: "OK" }))
    await waitFor(() => expect(dialog).not.toBeInTheDocument())
  })

  it("shows primary and secondary output actions with description tooltips", async () => {
    renderExpandedStudioPane()

    expect(screen.getByRole("button", { name: "Summary" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Audio Summary" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Video Overview" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Infographic" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Mind Map" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Flashcards" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Quiz" })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Report" })).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Compare Sources" })
    ).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /More outputs/ }))
    expect(screen.getByRole("button", { name: "Report" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Slides" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Data Table" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Compare Sources" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Timeline" })).toBeInTheDocument()

    fireEvent.mouseEnter(screen.getByRole("button", { name: "Summary" }))
    expect(
      await screen.findByText("Create a concise summary of key points")
    ).toBeInTheDocument()
  })

  it("disables blocked media outputs from capability health", () => {
    const capabilities = buildUnknownResearchWorkspaceCapabilities()
    capabilities.capabilities.video_overview_generation = {
      status: "unavailable",
      mode: "block",
      dependencies: ["jobs", "slides", "tts"],
      reason_code: "video_overview_unavailable"
    }

    renderExpandedStudioPane({ researchWorkspaceCapabilities: capabilities })

    expect(
      screen.getByText(
        "Video Overview is unavailable while required services are offline."
      )
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Video Overview" })).toBeDisabled()
  })

  it("submits and polls infographic output jobs through the workspace API", async () => {
    mockSubmitWorkspaceOutput.mockResolvedValue({
      job_id: 22,
      status: "queued",
      workspace_id: "workspace-a",
      artifact_id: "artifact-backend",
      artifact_type: "infographic"
    })
    mockGetWorkspaceOutputStatus.mockResolvedValue({
      job_id: 22,
      status: "completed",
      progress_percent: 100,
      progress_message: "completed",
      workspace_id: "workspace-a",
      artifact_id: "artifact-backend",
      artifact_type: "infographic",
      version: 2,
      artifact: {
        id: "artifact-backend",
        workspace_id: "workspace-a",
        artifact_type: "infographic",
        title: "Workspace A Infographic",
        status: "completed",
        content_type: "image/png",
        content: null,
        preview_text: "Infographic preview",
        summary: "Generated infographic",
        total_tokens: 321,
        total_cost_usd: 0.045,
        producer_metadata: { backend: "image" },
        source_lineage: {
          selected_source_ids: ["source-1"],
          usable_source_ids: ["source-1"],
          skipped_source_ids: [],
          media_ids: [101]
        },
        export_refs: [
          {
            id: "output-artifact-123",
            fileId: "output-file-123",
            format: "png",
            status: "ready",
            url: "/api/v1/outputs/output-file-123/download"
          }
        ],
        created_at: "2026-02-18T10:00:00.000Z",
        completed_at: "2026-02-18T10:01:00.000Z",
        version: 2
      }
    })

    renderExpandedStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Infographic" }))

    await waitFor(() => {
      expect(mockSubmitWorkspaceOutput).toHaveBeenCalledWith(
        "workspace-a",
        expect.objectContaining({
          artifact_type: "infographic",
          source_ids: ["source-1"],
          settings: expect.objectContaining({
            model: "gpt-4o-mini",
            title_hint: "Workspace A"
          })
        }),
        expect.objectContaining({ requestScope: expect.objectContaining({ userId: "alice" }) })
      )
    })
    await waitFor(() => {
      expect(mockGetWorkspaceOutputStatus).toHaveBeenCalledWith("workspace-a", 22,
        expect.objectContaining({ requestScope: expect.objectContaining({ userId: "alice" }) }))
    })
    expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      expect.stringMatching(/^artifact-/),
      "completed",
      expect.objectContaining({
        serverId: "output-file-123",
        contentType: "image/png",
        previewText: "Infographic preview",
        summary: "Generated infographic",
        totalTokens: 321,
        totalCostUsd: 0.045,
        version: 2,
        sourceLineage: [
          expect.objectContaining({
            sourceId: "source-1",
            mediaId: 101
          })
        ],
        exportRefs: [
          expect.objectContaining({
            fileId: "output-file-123",
            format: "png",
            url: "/api/v1/outputs/output-file-123/download"
          })
        ]
      })
    )
    expect(mockRagSearch).not.toHaveBeenCalled()
  })

  it("previews completed media artifacts from export refs and downloads by output artifact id", async () => {
    mockDownloadOutput.mockResolvedValue(new Blob(["png"], { type: "image/png" }))
    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:infographic")
    const revokeObjectUrlSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => {})
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {})

    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-infographic",
        type: "infographic",
        title: "Infographic",
        status: "completed",
        contentType: "image/png",
        exportRefs: [
          {
            id: "output-artifact-123",
            fileId: "output-file-123",
            format: "png",
            status: "ready",
            url: "/api/v1/outputs/output-file-123/download"
          }
        ],
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    const view = render(
      <ConfigProvider theme={{ token: { motion: false } }}>
        <MemoryRouter><StudioPane /></MemoryRouter>
      </ConfigProvider>
    )
    try {
      expandGeneratedOutputsSection()
      fireEvent.click(screen.getByRole("button", { name: "View" }))

      const preview = await waitForVisibleViewerElement(() =>
        screen.getByRole("img", { name: "Infographic" })
      )
      expect(preview).toHaveAttribute("src", "blob:infographic")
      expect(mockDownloadOutput).toHaveBeenCalledWith("output-file-123", "png")

      fireEvent.click(screen.getByRole("button", { name: "Download" }))
      await waitFor(() => expect(anchorClickSpy).toHaveBeenCalled())
      expect(mockDownloadOutput).toHaveBeenCalledWith("output-file-123")
      expect(createObjectUrlSpy).toHaveBeenCalled()
      expect(revokeObjectUrlSpy).toHaveBeenCalled()
    } finally {
      view.unmount()
      createObjectUrlSpy.mockRestore()
      revokeObjectUrlSpy.mockRestore()
      anchorClickSpy.mockRestore()
    }
  })

  it("groups Notebook-style outputs before advanced analysis outputs", async () => {
    renderExpandedStudioPane()

    expect(await screen.findByText("Notebook basics")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Summary" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Audio Summary" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Mind Map" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Flashcards" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Quiz" })).toBeInTheDocument()
  })

  it("shows contextual audio settings when audio overview is selected", async () => {
    renderExpandedStudioPane()

    expect(
      screen.getByText("Select Audio Summary to configure TTS voice and speed.")
    ).toBeInTheDocument()
    expect(screen.queryByText("TTS Provider")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /More outputs/ }))
    fireEvent.mouseEnter(screen.getByRole("button", { name: "Audio Summary" }))

    expect(await screen.findByText("TTS Provider")).toBeInTheDocument()
  })

  it("passes the selected visual style into slides generation", async () => {
    renderExpandedStudioPane()

    const styleSelect = await screen.findByLabelText("Slides visual style")
    fireEvent.change(styleSelect, {
      target: { value: "builtin::timeline" }
    })

    fireEvent.click(screen.getByRole("button", { name: /More outputs/ }))
    fireEvent.click(screen.getByRole("button", { name: "Slides" }))

    await waitFor(() => {
      expect(mockGenerateSlidesFromMedia).toHaveBeenCalledWith(
        101,
        expect.objectContaining({
          visualStyleId: "timeline",
          visualStyleScope: "builtin"
        })
      )
    })
  })

  it("retains presentation metadata on completed slides artifacts", async () => {
    renderExpandedStudioPane()

    fireEvent.click(screen.getByRole("button", { name: /More outputs/ }))
    fireEvent.click(screen.getByRole("button", { name: "Slides" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "completed",
        expect.objectContaining({
          presentationId: "presentation-1",
          presentationVersion: 1,
          content: expect.stringContaining("## Slide 1: ATP Overview")
        })
      )
    })
  })

  it("fails slides artifacts when the API returns placeholder slide content", async () => {
    mockGenerateSlidesFromMedia.mockResolvedValueOnce({
      id: "presentation-placeholder",
      title: "Slides",
      theme: "default",
      slides: [
        {
          order: 0,
          layout: "content",
          title: "Invalid",
          content: "slides go here",
          speaker_notes: "invalid"
        }
      ],
      version: 1,
      created_at: "2026-02-18T00:00:00.000Z"
    })

    renderExpandedStudioPane()

    fireEvent.click(screen.getByRole("button", { name: /More outputs/ }))
    fireEvent.click(screen.getByRole("button", { name: "Slides" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable presentation")
        })
      )
    })
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalledWith(
      expect.any(String),
      "completed",
      expect.objectContaining({ presentationId: "presentation-placeholder" })
    )
  })

  it("fails API-backed slides artifacts when the presentation id is missing", async () => {
    mockGenerateSlidesFromMedia.mockResolvedValueOnce({
      id: "",
      title: "Slides",
      theme: "default",
      slides: [
        {
          order: 0,
          layout: "content",
          title: "ATP Overview",
          content: "Cellular respiration depends on ATP transfer.",
          speaker_notes: "Introduce ATP as the energy currency of the cell."
        }
      ],
      version: 1,
      created_at: "2026-02-18T00:00:00.000Z"
    })

    renderExpandedStudioPane()
    fireEvent.click(screen.getByRole("button", { name: /More outputs/ }))
    fireEvent.click(screen.getByRole("button", { name: "Slides" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable presentation")
        })
      )
    })
  })

  it("disables blocked artifact outputs from capability health", () => {
    const capabilities = buildUnknownResearchWorkspaceCapabilities()
    capabilities.capabilities.slides_generation = {
      status: "unavailable",
      mode: "block",
      dependencies: ["slides"],
      reason_code: "slides_unavailable"
    }

    renderExpandedStudioPane({ researchWorkspaceCapabilities: capabilities })
    fireEvent.click(screen.getByRole("button", { name: /More outputs/i }))

    expect(
      screen.getByText("Slides is unavailable while required services are offline.")
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Slides" })).toBeDisabled()
    expect(mockGenerateSlidesFromMedia).not.toHaveBeenCalled()
  })

  it("refresh-checks capability health before generation and blocks stale actions", async () => {
    const initialCapabilities = buildUnknownResearchWorkspaceCapabilities()
    initialCapabilities.capabilities.artifact_text_generation = {
      status: "ready",
      mode: "allow",
      dependencies: ["llm"],
      reason_code: null
    }
    const refreshedCapabilities = buildUnknownResearchWorkspaceCapabilities()
    refreshedCapabilities.capabilities.artifact_text_generation = {
      status: "unavailable",
      mode: "block",
      dependencies: ["llm"],
      reason_code: "llm_unavailable"
    }
    const refreshCapabilities = vi.fn(async () => refreshedCapabilities)

    renderExpandedStudioPane({
      researchWorkspaceCapabilities: initialCapabilities,
      onRefreshResearchWorkspaceCapabilities: refreshCapabilities
    })

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(refreshCapabilities).toHaveBeenCalledTimes(1)
    })
    expect(mockRagSearch).not.toHaveBeenCalled()
    expect(mockMessageWarning).toHaveBeenCalledWith(
      "Summary is unavailable while required services are offline."
    )
  })

  it("creates one workspace-owned deck and bulk saves flashcards for a run", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.getSelectedMediaIds = () => [101]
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
    workspaceStoreState.workspaceId = "workspace-a"
    workspaceStoreState.workspaceName = "Workspace A"
    workspaceStoreState.studyMaterialsPolicy = "workspace"

    mockGenerateFlashcardsService.mockResolvedValue({
      flashcards: [{ front: "ATP", back: "Cellular energy" }],
      count: 1
    })
    mockCreateDeck.mockResolvedValue({
      id: 7,
      name: "Workspace A - DSPy Prompting Talk"
    })
    mockCreateFlashcardsBulk.mockResolvedValue({
      items: [{ uuid: "card-1", deck_id: 7 }],
      count: 1,
      total: 1
    })

    renderExpandedStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    await waitFor(() => {
      expect(mockGenerateFlashcardsService).toHaveBeenCalledWith(
        expect.objectContaining({
          model: "gpt-4o-mini",
          provider: "openai",
          text: expect.stringContaining("DSPy Prompting Talk")
        }),
        expect.objectContaining({ signal: expect.any(AbortSignal) })
      )
    })

    expect(mockUpsertWorkspace).toHaveBeenCalledWith("workspace-a", {
      name: "Workspace A",
      study_materials_policy: "workspace"
    }, expect.objectContaining({ signal: expect.any(AbortSignal) }))
    expect(mockCreateDeck).toHaveBeenCalledWith(
      expect.objectContaining({
        name: expect.stringContaining("Workspace A"),
        workspace_id: "workspace-a"
      }),
      expect.any(Object)
    )
    expect(mockCreateFlashcardsBulk).toHaveBeenCalledWith([
      expect.objectContaining({
        deck_id: 7,
        front: "ATP",
        back: "Cellular energy",
        source_ref_id: "101"
      })
    ], expect.objectContaining({ signal: expect.any(AbortSignal) }))
    expect(mockCreateFlashcard).not.toHaveBeenCalled()
    expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      expect.stringMatching(/^artifact-/),
      "completed",
      expect.objectContaining({
        serverId: 7,
        data: expect.objectContaining({
          deckId: 7,
          sourceMediaIds: [101]
        })
      })
    )
  }, 15000)

  it("retries flashcard generation once when the first draft response has no usable cards", async () => {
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
    workspaceStoreState.workspaceId = "workspace-a"
    workspaceStoreState.workspaceName = "Workspace A"
    workspaceStoreState.studyMaterialsPolicy = "workspace"

    mockGenerateFlashcardsService
      .mockResolvedValueOnce({
        flashcards: [{ front: "", back: "Missing front" }],
        count: 1
      })
      .mockResolvedValueOnce({
        flashcards: [{ front: "ATP", back: "Cellular energy" }],
        count: 1
      })
    mockCreateDeck.mockResolvedValue({
      id: 7,
      name: "Workspace A - DSPy Prompting Talk"
    })
    mockCreateFlashcardsBulk.mockResolvedValue({
      items: [{ uuid: "card-1", deck_id: 7 }],
      count: 1,
      total: 1
    })

    renderExpandedStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    await waitFor(() => {
      expect(mockGenerateFlashcardsService).toHaveBeenCalledTimes(2)
    })

    expect(mockGenerateFlashcardsService).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        num_cards: 8,
        difficulty: "easy"
      }),
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    )
    expect(mockCreateFlashcardsBulk).toHaveBeenCalledWith([
      expect.objectContaining({
        deck_id: 7,
        front: "ATP",
        back: "Cellular energy",
        source_ref_id: "101"
      })
    ], expect.objectContaining({ signal: expect.any(AbortSignal) }))
  }, 15000)

  it("round-trips studyMaterialsPolicy through workspace snapshots", async () => {
    const workspaceModule = await vi.importActual<typeof import("@/store/workspace")>(
      "@/store/workspace"
    )

    const snapshotState = {
      ...workspaceStoreState,
      workspaceId: "workspace-a",
      workspaceName: "Workspace A",
      workspaceTag: "workspace:workspace-a",
      workspaceCreatedAt: new Date("2026-02-18T00:00:00.000Z"),
      workspaceChatReferenceId: "workspace-a",
      sources: [],
      selectedSourceIds: [],
      sourceFolders: [],
      sourceFolderMemberships: [],
      selectedSourceFolderIds: [],
      activeFolderId: null,
      generatedArtifacts: [],
      notes: "",
      workspaceBanner: {
        title: "Workspace A",
        subtitle: "Study materials",
        image: null
      },
      currentNote: {
        id: undefined,
        title: "",
        content: "",
        keywords: [],
        version: 1,
        isDirty: false
      },
      studyMaterialsPolicy: "workspace" as const
    }

    const builtSnapshot = workspaceModule.buildWorkspaceSnapshot(
      snapshotState as unknown as Parameters<typeof workspaceModule.buildWorkspaceSnapshot>[0]
    )
    expect(builtSnapshot.studyMaterialsPolicy).toBe("workspace")

    const revivedSnapshot = workspaceModule.reviveWorkspaceSnapshot(
      builtSnapshot.workspaceId,
      builtSnapshot
    )
    expect(revivedSnapshot.studyMaterialsPolicy).toBe("workspace")

    const appliedState = workspaceModule.applyWorkspaceSnapshot(revivedSnapshot)
    expect(appliedState.studyMaterialsPolicy).toBe("workspace")
  })

  it("shows dynamic ETA text while generation is running", async () => {
    mockRagSearch.mockImplementation(
      (_query: string, options?: { signal?: AbortSignal }) =>
        new Promise((_resolve, reject) => {
          const abortError = new Error("Aborted")
          abortError.name = "AbortError"
          const signal = options?.signal
          signal?.addEventListener(
            "abort",
            () => {
              reject(abortError)
            },
            { once: true }
          )
        })
    )

    renderExpandedStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Summary" }))

    await waitFor(() => {
      expect(
        screen.getByText("~8s for 1 source")
      ).toBeInTheDocument()
    })
  })

  it("uses adaptive output container sizing and stable ETA heuristic", () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-summary",
        type: "summary",
        title: "Summary",
        status: "completed",
        content: "Summary text",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    const { container } = renderExpandedStudioPane()
    const paneRoot = container.firstElementChild as HTMLElement | null
    expect(paneRoot).not.toBeNull()
    expect(screen.getByRole("tab", { name: /Outputs/i })).toBeInTheDocument()
    expect(screen.getByRole("tab", { name: /Notes/i })).toBeInTheDocument()
    expect(container.querySelector("#studio-generated-outputs-section")).toBeTruthy()

    expect(estimateGenerationSeconds("summary", 1)).toBe(8)
    expect(estimateGenerationSeconds("audio_overview", 3)).toBe(34)
    expect(estimateGenerationSeconds("audio_overview", 3)).toBeGreaterThan(
      estimateGenerationSeconds("summary", 3)
    )
  })

  it("uses larger touch controls for audio settings on mobile", async () => {
    isMobile = true

    const { container } = renderExpandedStudioPane()
    fireEvent.click(screen.getByRole("button", { name: "Audio Settings" }))

    expect(await screen.findByText("TTS Provider")).toBeInTheDocument()
    const selectElements = container.querySelectorAll(".ant-select")
    expect(selectElements.length).toBeGreaterThan(0)
    expect(
      Array.from(selectElements).every((select) =>
        select.classList.contains("ant-select-lg")
      )
    ).toBe(true)

    const speedLabel = screen.getByText("Speed: 1.0x")
    const speedSlider = speedLabel.parentElement?.querySelector(
      ".ant-slider"
    ) as HTMLElement | null
    expect(speedSlider).toBeTruthy()
    expect(speedSlider?.className).toContain("[&_.ant-slider-rail]:!h-2")
    expect(speedSlider?.className).toContain("[&_.ant-slider-track]:!h-2")
    expect(speedSlider?.className).toContain("[&_.ant-slider-handle]:!h-5")
  })

  it("selects the Notes tab when the workspace requests note focus", async () => {
    const view = render(<StudioPane />)
    expect(screen.getByTestId("studio-tab-notes")).toHaveAttribute("aria-selected", "false")

    workspaceStoreState.noteFocusTarget = { field: "content", token: 1 }
    view.rerender(<StudioPane />)

    expect(await screen.findByTestId("quick-notes")).toBeVisible()
    expect(screen.getByTestId("studio-tab-notes")).toHaveAttribute("aria-selected", "true")
  })

  it("offers source recovery and setup while creation is unavailable", () => {
    workspaceStoreState.selectedSourceIds = []
    const onRequestSources = vi.fn()
    render(<StudioPane onRequestSources={onRequestSources} />)

    expect(screen.getByRole("button", { name: "Create output" })).toBeDisabled()
    expect(screen.getByText("No saved outputs yet.")).toBeVisible()
    expect(screen.getByRole("button", { name: "Studio Options" })).toBeEnabled()
    fireEvent.click(screen.getByRole("button", { name: "Open Sources pane" }))
    expect(onRequestSources).toHaveBeenCalledOnce()
  })

  it("shows saved outputs before opening creation and advanced controls", () => {
    workspaceStoreState.generatedArtifacts = [{
      id: "first",
      type: "summary",
      title: "Saved research summary",
      status: "completed",
      content: "Summary",
      createdAt: new Date("2026-02-18T10:00:00.000Z")
    }]
    const { container } = render(<StudioPane />)

    const studioOptionsToggle = screen.getByRole("button", {
      name: /Studio Options/
    })
    expect(studioOptionsToggle).toHaveAttribute("aria-expanded", "false")
    expect(studioOptionsToggle).toHaveAttribute(
      "aria-controls",
      "studio-options-section"
    )

    const outputTypesToggle = screen.getByRole("button", {
      name: /Create output/
    })
    expect(outputTypesToggle).toHaveAttribute("aria-expanded", "false")
    expect(screen.getByText("Saved research summary")).toBeVisible()
    expect(screen.queryByRole("button", { name: "Summary" })).toBeNull()
    expect(outputTypesToggle).toHaveAttribute(
      "aria-controls",
      "studio-output-types-section"
    )

    const outputsToggle = screen.getByRole("button", {
      name: /Saved outputs/
    })
    expect(outputsToggle).toHaveAttribute("aria-expanded", "true")
    expect(outputsToggle).toHaveAttribute(
      "aria-controls",
      "studio-generated-outputs-section"
    )

    fireEvent.click(outputsToggle)
    expect(outputsToggle).toHaveAttribute("aria-expanded", "false")
    expect(
      container.querySelector("#studio-generated-outputs-section")
    ).toHaveAttribute("hidden")

    fireEvent.click(outputsToggle)
    expect(outputsToggle).toHaveAttribute("aria-expanded", "true")
    expect(
      container.querySelector("#studio-generated-outputs-section")
    ).not.toHaveAttribute("hidden")

    fireEvent.click(studioOptionsToggle)
    expect(studioOptionsToggle).toHaveAttribute("aria-expanded", "true")
    expect(
      container.querySelector("#studio-options-section")
    ).not.toHaveAttribute("hidden")

    fireEvent.click(studioOptionsToggle)
    expect(studioOptionsToggle).toHaveAttribute("aria-expanded", "false")
    expect(container.querySelector("#studio-options-section")).toHaveAttribute("hidden")

    fireEvent.click(outputTypesToggle)
    expect(outputTypesToggle).toHaveAttribute("aria-expanded", "true")

    const audioSettingsToggle = screen.getByRole("button", {
      name: /Audio Settings/
    })
    expect(audioSettingsToggle).toHaveAttribute("aria-expanded", "false")
    expect(audioSettingsToggle).toHaveAttribute(
      "aria-controls",
      "studio-audio-settings-panel"
    )
  })

  it("renders audio settings as a connected accordion container", () => {
    renderExpandedStudioPane()

    const accordion = screen.getByTestId("studio-audio-settings-accordion")
    const audioSettingsToggle = screen.getByRole("button", {
      name: /Audio Settings/
    })

    expect(accordion).toContainElement(audioSettingsToggle)
    expect(screen.queryByText("TTS Provider")).not.toBeInTheDocument()

    fireEvent.click(audioSettingsToggle)

    expect(audioSettingsToggle).toHaveAttribute("aria-expanded", "true")
    expect(audioSettingsToggle.className).toContain("border-b")
    expect(screen.getByText("TTS Provider")).toBeInTheDocument()
    expect(accordion).toContainElement(
      screen.getByText("TTS Provider")
    )
  })

  it("switches to KittenTTS voices when a Kitten model is selected", async () => {
    workspaceStoreState.audioSettings = {
      provider: "tldw",
      model: "KittenML/kitten-tts-nano-0.8",
      voice: "af_heart",
      speed: 1,
      format: "mp3"
    }
    vi.mocked(inferTldwProviderFromModel).mockReturnValue("kitten_tts")
    vi.mocked(fetchTldwVoiceCatalog).mockResolvedValue([])

    renderExpandedStudioPane()

    await waitFor(() => {
      expect(fetchTldwVoiceCatalog).toHaveBeenCalledWith("kitten_tts", undefined)
      expect(mockSetAudioSettings).toHaveBeenCalledWith(
        expect.objectContaining({ voice: "Bella" })
      )
    })
  })

  it("does not reset the selected voice while the Kitten voice catalog is still loading", async () => {
    workspaceStoreState.audioSettings = {
      provider: "tldw",
      model: "KittenML/kitten-tts-nano-0.8",
      voice: "custom-kitten-voice",
      speed: 1,
      format: "mp3"
    }
    vi.mocked(inferTldwProviderFromModel).mockReturnValue("kitten_tts")
    vi.mocked(fetchTldwVoiceCatalog).mockReturnValue(new Promise(() => {}))

    renderExpandedStudioPane()
    await Promise.resolve()

    expect(fetchTldwVoiceCatalog).toHaveBeenCalledWith("kitten_tts", undefined)
    expect(mockSetAudioSettings).not.toHaveBeenCalled()
  })

  it("wires Studio Options controls to model store without dead Studio RAG settings (ADR-145)", async () => {
    const { container } = renderExpandedStudioPane()

    await waitFor(() => {
      expect(mockGetChatModels).toHaveBeenCalled()
    })

    expect(screen.getByText("API Provider")).toBeInTheDocument()
    expect(screen.getByText("Model Runtime")).toBeInTheDocument()
    expect(screen.queryByText("RAG Settings")).not.toBeInTheDocument()

    const maxTokensLabel = screen.getByText("Max Tokens")
    const maxTokensInput = maxTokensLabel.parentElement?.querySelector(
      "input"
    ) as HTMLInputElement | null
    expect(maxTokensInput).toBeTruthy()
    if (maxTokensInput) {
      fireEvent.change(maxTokensInput, { target: { value: "1234" } })
    }
    expect(mockSetNumPredict).toHaveBeenCalledWith(1234)
    expect(container.querySelector("[data-testid='studio-options-accordion']")).toBeTruthy()
  })

  it("keeps dead retrieval RAG controls out of Studio regardless of hovered output type", async () => {
    renderExpandedStudioPane()

    await waitFor(() => {
      expect(mockGetChatModels).toHaveBeenCalled()
    })

    fireEvent.mouseEnter(screen.getByRole("button", { name: "Summary" }))
    expect(screen.queryByText("Search Mode")).not.toBeInTheDocument()
    expect(screen.queryByText("Enable generation")).not.toBeInTheDocument()
    expect(screen.queryByText("Enable citations")).not.toBeInTheDocument()
  })

  it("ensures icon-only action buttons include aria-labels", () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-summary-a11y",
        type: "summary",
        title: "A11y Summary",
        status: "completed",
        content: "A11y text",
        createdAt: new Date("2026-02-18T08:00:00.000Z")
      }
    ]

    const { container } = renderExpandedStudioPane()

    const iconOnlyButtons = Array.from(
      container.querySelectorAll("button")
    ).filter((button) => {
      const hasIcon = Boolean(button.querySelector("svg"))
      const hasText = (button.textContent || "").trim().length > 0
      return hasIcon && !hasText
    })

    expect(iconOnlyButtons.length).toBeGreaterThan(0)
    iconOnlyButtons.forEach((button) => {
      expect(button).toHaveAttribute("aria-label")
      expect(button.getAttribute("aria-label")?.trim().length).toBeGreaterThan(0)
    })
  })

  it("keeps grouped artifact actions discoverable and keyboard-operable", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-grouped-actions",
        type: "summary",
        title: "Grouped Actions Summary",
        status: "completed",
        content: "Content for grouped action checks.",
        createdAt: new Date("2026-02-18T08:00:00.000Z")
      }
    ]

    const dispatchSpy = vi.spyOn(window, "dispatchEvent")

    renderExpandedStudioPane()

    expect(
      screen.getByTestId("studio-artifact-primary-actions-artifact-grouped-actions")
    ).toBeInTheDocument()
    expect(
      screen.getByTestId("studio-artifact-secondary-actions-artifact-grouped-actions")
    ).toBeInTheDocument()

    expect(screen.getByRole("button", { name: "View" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Download" })).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Regenerate options" })
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save to notes" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Delete" })).toBeInTheDocument()

    const discussButton = screen.getByRole("button", { name: "Discuss in chat" })
    discussButton.focus()
    expect(discussButton).toHaveFocus()

    fireEvent.keyDown(discussButton, { key: "Enter" })
    expect(dispatchSpy).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole("button", { name: "Regenerate options" }))
    expect(await screen.findByText("Replace existing")).toBeInTheDocument()
  })

  it("opens browser audio summaries with browser speech controls", async () => {
    const speak = vi.fn()
    const pause = vi.fn()
    const resume = vi.fn()
    const cancel = vi.fn()
    const speechSynthesisDescriptor = Object.getOwnPropertyDescriptor(
      window,
      "speechSynthesis"
    )
    const utteranceDescriptor = Object.getOwnPropertyDescriptor(
      globalThis,
      "SpeechSynthesisUtterance"
    )

    try {
      Object.defineProperty(window, "speechSynthesis", {
        configurable: true,
        value: {
          speaking: false,
          paused: false,
          speak,
          pause,
          resume,
          cancel
        }
      })
      Object.defineProperty(globalThis, "SpeechSynthesisUtterance", {
        configurable: true,
        value: class {
          text: string
          rate = 1
          onstart: (() => void) | null = null
          onpause: (() => void) | null = null
          onresume: (() => void) | null = null
          onend: (() => void) | null = null
          onerror: (() => void) | null = null

          constructor(text: string) {
            this.text = text
          }
        }
      })

      workspaceStoreState.generatedArtifacts = [
        {
          id: "artifact-browser-audio",
          type: "audio_overview",
          title: "Browser Audio Summary",
          status: "completed",
          content: "Browser spoken summary text.",
          audioFormat: "browser",
          createdAt: new Date("2026-02-18T08:00:00.000Z")
        }
      ]

      renderExpandedStudioPane()

      fireEvent.click(screen.getByRole("button", { name: "View" }))

      expect(
        await screen.findByText("Use your browser to play this audio summary.")
      ).toBeInTheDocument()
      expect(screen.getByText("Browser spoken summary text.")).toBeInTheDocument()

      fireEvent.click(screen.getByRole("button", { name: "Play" }))
      expect(speak).toHaveBeenCalledTimes(1)

      fireEvent.click(screen.getByRole("button", { name: "Stop" }))
      expect(cancel).toHaveBeenCalled()
    } finally {
      if (speechSynthesisDescriptor) {
        Object.defineProperty(window, "speechSynthesis", speechSynthesisDescriptor)
      } else {
        delete (window as { speechSynthesis?: unknown }).speechSynthesis
      }

      if (utteranceDescriptor) {
        Object.defineProperty(globalThis, "SpeechSynthesisUtterance", utteranceDescriptor)
      } else {
        delete (globalThis as { SpeechSynthesisUtterance?: unknown }).SpeechSynthesisUtterance
      }
    }
  })
})
