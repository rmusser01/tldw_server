import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ConfigProvider, Modal } from "antd"
import { bindWorkspaceArtifactOrigin, readWorkspaceArtifactClientPayload, workspaceArtifactDraftPayload } from "@/store/workspace-artifact-codec"
import type { GeneratedArtifact, WorkspaceSource } from "@/types/workspace"
import { normalizeResearchWorkspaceCapabilities } from "../research-workspace-capabilities"
import { StudioPane } from "../StudioPane"
import { createGroundedClaimVerification } from "./studio-test-fixtures"
const editIO = vi.hoisted(() => ({ save: vi.fn(), release: vi.fn() }))
vi.mock("@/services/workspace-artifact-persistence", () => ({
  persistWorkspaceArtifact: editIO.save, hasCanonicalArtifactWorkspace: () => false,
}))
vi.mock("@/services/service-prompts", () => ({
  loadServicePromptSnapshot: async (_ids: unknown, options: { signal: AbortSignal }) => ({
    scopeKey: "server:alice", requestScope: { config: { serverUrl: "https://owned.test" }, userId: "alice" },
    scopeSignal: options.signal, scopeInvalidatedSignal: options.signal, release: editIO.release,
  }),
}))
const {
  mockScheduleWorkspaceUndoAction,
  mockUndoWorkspaceAction,
  mockMermaidDiagramBlock
} = vi.hoisted(() => ({
  mockScheduleWorkspaceUndoAction: vi.fn(),
  mockUndoWorkspaceAction: vi.fn(),
  mockMermaidDiagramBlock: vi.fn()
}))

const {
  mockGenerateQuiz,
  mockCreateQuiz,
  mockCreateQuestion,
  mockGenerateFlashcardsService,
  mockGenerateResearchWorkspaceArtifact,
  mockListDecks,
  mockCreateDeck,
  mockCreateFlashcard,
  mockCreateFlashcardsBulk,
  mockRagSearch,
  mockSynthesizeSpeech,
  mockGenerateSlidesFromMedia,
  mockCreateChatCompletion,
  mockGetMediaDetails,
  mockUpsertWorkspace,
  mockAddArtifact,
  mockUpdateArtifactStatus,
  mockRemoveArtifact,
  mockSetIsGeneratingOutput,
  mockSetAudioSettings,
  mockCaptureToCurrentNote,
  mockGetChatModels,
  messageOptionStoreState,
  chatModelSettingsStoreState,
  mockMessageSuccess,
  mockMessageError,
  mockMessageInfo,
  workspaceStoreState
} = vi.hoisted(() => {
  const generateQuiz = vi.fn()
  const createQuiz = vi.fn()
  const createQuestion = vi.fn()
  const generateFlashcardsService = vi.fn()
  const generateResearchWorkspaceArtifact = vi.fn()
  const listDecks = vi.fn()
  const createDeck = vi.fn()
  const createFlashcard = vi.fn()
  const createFlashcardsBulk = vi.fn()
  const ragSearch = vi.fn()
  const synthesizeSpeech = vi.fn()
  const generateSlidesFromMedia = vi.fn()
  const createChatCompletion = vi.fn()
  const getMediaDetails = vi.fn()
  const upsertWorkspace = vi.fn()

  const addArtifact = vi.fn()
  const updateArtifactStatus = vi.fn()
  const removeArtifact = vi.fn()
  const restoreArtifact = vi.fn()
  const setIsGeneratingOutput = vi.fn()
  const setAudioSettings = vi.fn()
  const captureToCurrentNote = vi.fn()
  const getChatModels = vi.fn()

  const messageSuccess = vi.fn()
  const messageError = vi.fn()
  const messageInfo = vi.fn()
  const defaultSources: WorkspaceSource[] = [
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
    sources: defaultSources,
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
    captureToCurrentNote,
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
    mockGenerateQuiz: generateQuiz,
    mockCreateQuiz: createQuiz,
    mockCreateQuestion: createQuestion,
    mockGenerateFlashcardsService: generateFlashcardsService,
    mockGenerateResearchWorkspaceArtifact: generateResearchWorkspaceArtifact,
    mockListDecks: listDecks,
    mockCreateDeck: createDeck,
    mockCreateFlashcard: createFlashcard,
    mockCreateFlashcardsBulk: createFlashcardsBulk,
    mockRagSearch: ragSearch,
    mockSynthesizeSpeech: synthesizeSpeech,
    mockGenerateSlidesFromMedia: generateSlidesFromMedia,
    mockCreateChatCompletion: createChatCompletion,
    mockGetMediaDetails: getMediaDetails,
    mockUpsertWorkspace: upsertWorkspace,
    mockAddArtifact: addArtifact,
    mockUpdateArtifactStatus: updateArtifactStatus,
    mockRemoveArtifact: removeArtifact,
    mockSetIsGeneratingOutput: setIsGeneratingOutput,
    mockSetAudioSettings: setAudioSettings,
    mockCaptureToCurrentNote: captureToCurrentNote,
    mockGetChatModels: getChatModels,
    messageOptionStoreState: messageOptionState,
    chatModelSettingsStoreState: chatModelSettingsState,
    mockMessageSuccess: messageSuccess,
    mockMessageError: messageError,
    mockMessageInfo: messageInfo,
    workspaceStoreState: state
  }
})
let isMobile = false

const interpolate = (
  template: string,
  values: Record<string, unknown> | undefined
) =>
  template.replace(/\{\{\s*([^\s}]+)\s*\}\}/g, (_match, key: string) => {
    const value = values?.[key]
    return value == null ? "" : String(value)
  })

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            [key: string]: unknown
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      const defaultValue = defaultValueOrOptions?.defaultValue
      if (typeof defaultValue === "string") {
        return interpolate(defaultValue, defaultValueOrOptions)
      }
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

vi.mock("@/types/workspace", () => ({
  OUTPUT_TYPES: []
}))

vi.mock("@/services/tldw/audio-voices", () => ({
  fetchTldwVoiceCatalog: vi.fn().mockResolvedValue([])
}))

vi.mock("@/services/tts-provider", () => ({
  inferTldwProviderFromModel: vi.fn().mockReturnValue("kokoro")
}))

vi.mock("@/services/quizzes", () => ({
  generateQuiz: mockGenerateQuiz,
  createQuiz: mockCreateQuiz,
  createQuestion: mockCreateQuestion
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
    synthesizeSpeechDetailed: mockSynthesizeSpeech,
    generateSlidesFromMedia: mockGenerateSlidesFromMedia,
    listVisualStyles: vi.fn().mockResolvedValue([]),
    createChatCompletion: mockCreateChatCompletion,
    getMediaDetails: mockGetMediaDetails,
    upsertWorkspace: mockUpsertWorkspace,
    exportPresentation: vi.fn(),
    downloadOutput: vi.fn()
  }
}))

vi.mock("@/services/tldw", () => ({
  tldwModels: {
    getChatModels: mockGetChatModels,
    clearCache: vi.fn(async () => undefined),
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
  ) => selector(workspaceStoreState), { getState: () => workspaceStoreState })
}))

vi.mock("@/components/Common/Mermaid", () => ({
  default: ({ code }: { code: string }) => <div data-testid="mermaid">{code}</div>
}))

vi.mock("@/components/Common/MermaidDiagramBlock", () => ({
  MermaidDiagramBlock: (props: {
    source: string
    enableArtifactAction?: boolean
  }) => {
    mockMermaidDiagramBlock(props)

    return (
      <section data-testid="research-shared-mermaid-block">
        <div role="img" aria-label="Mock research Mermaid diagram">
          {props.source}
        </div>
        {props.enableArtifactAction ? (
          <button type="button">View Mermaid diagram</button>
        ) : null}
        <button type="button">Open Mermaid preview</button>
        <button type="button">Copy Mermaid source</button>
        <button type="button">Download Mermaid SVG</button>
      </section>
    )
  }
}))

vi.mock("../undo-manager", () => ({
  WORKSPACE_UNDO_WINDOW_MS: 10000,
  scheduleWorkspaceUndoAction: mockScheduleWorkspaceUndoAction,
  finalizeWorkspaceUndoAction: vi.fn(() => true),
  undoWorkspaceAction: mockUndoWorkspaceAction
}))

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  return {
    ...actual,
    message: {
      useMessage: () => [
        {
          open: vi.fn(),
          destroy: vi.fn(),
          success: mockMessageSuccess,
          error: mockMessageError,
          info: mockMessageInfo,
          warning: vi.fn()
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

Object.defineProperty(HTMLMediaElement.prototype, "play", {
  configurable: true,
  value: vi.fn().mockResolvedValue(undefined)
})

Object.defineProperty(HTMLMediaElement.prototype, "pause", {
  configurable: true,
  value: vi.fn()
})

const expandOutputTypesSection = (container: HTMLElement) => {
  const toggle = within(container).getByRole("button", { name: /Create output/i });
  if (toggle.getAttribute("aria-expanded") === "false") {
    fireEvent.click(toggle)
  }
}

const expandGeneratedOutputsSection = (container: HTMLElement) => {
  const toggle = within(container).getByRole("button", {
    name: /Saved outputs/i,
  });
  if (toggle.getAttribute("aria-expanded") === "false") {
    fireEvent.click(toggle)
  }
}

const expandMoreOutputsSection = (container: HTMLElement) => {
  const toggle = within(container).queryByRole("button", {
    name: /More outputs/i,
  });
  if (toggle?.getAttribute("aria-expanded") === "false") {
    fireEvent.click(toggle)
  }
}

const renderSavedOutputs = (props: Partial<React.ComponentProps<typeof StudioPane>> = {}) => render(
  <ConfigProvider theme={{ token: { motion: false } }}><StudioPane {...props} /></ConfigProvider>
)

const renderStudioPane = (props?: Partial<React.ComponentProps<typeof StudioPane>>) => {
  const renderResult = renderSavedOutputs(props)
  expandOutputTypesSection(renderResult.container);
  expandGeneratedOutputsSection(renderResult.container);
  return renderResult
}

const clickAntdSelectOption = async (label: string) => {
  const matches = await screen.findAllByText(label)
  const optionContent =
    matches.find((element) =>
      String(element.getAttribute("class") || "").includes(
        "ant-select-item-option-content"
      )
    ) || matches[0]
  fireEvent.click(optionContent)
}

describe("StudioPane Stage 2 workflows", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    Modal.destroyAll()
    localStorage.removeItem("tldw:research-workspace:recent-output-types:v1")
    isMobile = false
    mockUndoWorkspaceAction.mockReturnValue(true)
    mockScheduleWorkspaceUndoAction.mockImplementation(
      ({
        apply
      }: {
        apply: () => void
        undo: () => void
      }) => {
        apply()
        return { id: "undo-1", expiresAt: Date.now() + 10000 }
      }
    )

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
    workspaceStoreState.workspaceId = "workspace-a"
    workspaceStoreState.workspaceName = "Workspace A"
    workspaceStoreState.getSelectedMediaIds = () => [101]
    workspaceStoreState.generatedArtifacts = []
    workspaceStoreState.isGeneratingOutput = false
    workspaceStoreState.generatingOutputType = null
    workspaceStoreState.noteFocusTarget = null
    workspaceStoreState.studyMaterialsPolicy = "workspace"
    mockCaptureToCurrentNote.mockReset()
    messageOptionStoreState.selectedModel = "gpt-4o-mini"
    chatModelSettingsStoreState.apiProvider = undefined
    chatModelSettingsStoreState.temperature = 0.7
    chatModelSettingsStoreState.topP = 1
    chatModelSettingsStoreState.numPredict = 800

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

    mockSetIsGeneratingOutput.mockImplementation((isGenerating: boolean, outputType: string | null = null) => {
      workspaceStoreState.isGeneratingOutput = isGenerating
      workspaceStoreState.generatingOutputType = isGenerating ? outputType : null
    })

    mockGetMediaDetails.mockReset().mockResolvedValue({
      id: 101, title: "DSPy Prompting Talk",
      content: "Selene is the telescope at Rowan Observatory."
    })
    mockListDecks.mockResolvedValue([])
    mockGenerateFlashcardsService.mockResolvedValue({
      flashcards: [{ front: "Term", back: "Definition" }],
      count: 1
    })
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "mindmap",
      content: "```mermaid\nmindmap\n  root((Workspace))\n    Findings\n```",
      data: { mermaid: "mindmap\n  root((Workspace))\n    Findings" },
      claim_verification: createGroundedClaimVerification()
    })
    mockGetChatModels.mockResolvedValue([])
    mockCreateDeck.mockResolvedValue({ id: 1, name: "Workspace Flashcards" })
    mockCreateFlashcard.mockReset().mockResolvedValue({ uuid: "card-1" })
    mockCreateFlashcardsBulk.mockReset().mockResolvedValue({
      items: [{ uuid: "card-1", deck_id: 4 }],
      count: 1,
      total: 1
    })
    mockRagSearch.mockResolvedValue({ generation: "summary" })
    mockSynthesizeSpeech.mockResolvedValue({
      buffer: new ArrayBuffer(8),
      actualBackend: "kokoro",
      fallbackUsed: false
    })
    mockGenerateSlidesFromMedia.mockResolvedValue({
      id: "presentation-1",
      title: "Slides",
      theme: "default",
      slides: [],
      version: 1,
      created_at: "2026-02-18T00:00:00.000Z"
    })
    mockGenerateQuiz.mockResolvedValue({
      quiz: {
        id: 11,
        name: "Workspace Quiz",
        description: "Quiz description",
        workspace_id: "workspace-a",
        workspace_tag: "workspace:test",
        media_id: 101,
        source_bundle_json: [{ source_type: "media", source_id: "101" }],
        total_questions: 1,
        deleted: false,
        client_id: "test",
        version: 1
      },
      questions: [
        {
          id: 21,
          quiz_id: 11,
          question_type: "multiple_choice",
          question_text: "What improved to 82 percent?",
          options: ["Retention", "Rollout", "Revenue"],
          correct_answer: 0,
          explanation: "The source states retention improved to 82 percent.",
          source_citations: [{ source_type: "media", source_id: "101", media_id: 101 }],
          points: 1,
          order_index: 0,
          deleted: false,
          client_id: "test",
          version: 1
        }
      ],
      claim_verification: {
        verdict: "grounded",
        metadata: {
          generation_provider: "openai",
          generation_model: "gpt-4o-mini",
          verification_provider: "openai",
          verification_model: "gpt-4o-mini",
          verification_llm_is_default: true,
          verification_llm_differs_from_generation: false
        }
      }
    })
    mockCreateQuiz.mockResolvedValue({ id: 11, name: "Quiz", description: "" })
    mockUpsertWorkspace.mockResolvedValue({
      id: "workspace-a",
      name: "Workspace A",
      study_materials_policy: "workspace"
    })
    mockCreateQuestion.mockResolvedValue({
      id: 21,
      quiz_id: 11,
      question_type: "multiple_choice",
      question_text: "Q",
      options: ["A", "B"],
      correct_answer: "A",
      explanation: "Because",
      points: 1,
      order_index: 0,
      deleted: false,
      client_id: "test",
      version: 1
    })
  })

  afterEach(() => {
    Modal.destroyAll()
    ConfigProvider.config({ holderRender: undefined })
    cleanup()
  })

  it("dispatches discuss event for completed artifacts", () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-discuss",
        type: "summary",
        title: "Summary",
        status: "completed",
        content: "Discuss this summary",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    const dispatchSpy = vi.spyOn(window, "dispatchEvent")

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Discuss in chat" }))

    expect(dispatchSpy).toHaveBeenCalledTimes(1)
    const dispatchedEvent = dispatchSpy.mock.calls[0]?.[0] as CustomEvent<any>
    expect(dispatchedEvent.type).toBe("research-workspace:discuss-artifact")
    expect(dispatchedEvent.detail).toEqual(
      expect.objectContaining({
        artifactId: "artifact-discuss",
        artifactType: "summary",
        title: "Summary",
        content: "Discuss this summary"
      })
    )
  })

  it("saves artifact content to note draft with append and replace modes", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-note",
        type: "summary",
        title: "Summary",
        status: "completed",
        content: "Artifact content for notes",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Save to notes" }))
    fireEvent.click(await screen.findByText("Append to notes"))

    expect(mockCaptureToCurrentNote).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Summary",
        content: "Artifact content for notes",
        mode: "append"
      })
    )

    fireEvent.click(screen.getByRole("button", { name: "Save to notes" }))
    fireEvent.click(await screen.findByText("Replace note draft"))

    expect(mockCaptureToCurrentNote).toHaveBeenCalledWith(
      expect.objectContaining({
        title: "Summary",
        content: "Artifact content for notes",
        mode: "replace"
      })
    )
  })

  it("generates one quiz from the selected source bundle", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1", "source-2"]
    workspaceStoreState.getSelectedMediaIds = () => [101, 202]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      },
      {
        id: "source-2",
        mediaId: 202,
        title: "E2E DB Media",
        type: "document",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ] as WorkspaceSource[]
    mockGetChatModels.mockResolvedValue([
      {
        id: "gpt-4o-mini",
        name: "GPT-4o mini",
        provider: "openai"
      },
      {
        id: "qwen-claims",
        name: "Qwen Claims",
        provider: "llamacpp"
      }
    ])

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: /Studio Options/i }))
    const modelRuntime = screen.getByRole("region", { name: "Model Runtime" })
    const verifierProvider = within(modelRuntime).getByLabelText(
      "Claims verifier provider"
    )
    fireEvent.mouseDown(
      verifierProvider.closest(".ant-select-selector") || verifierProvider
    )
    await clickAntdSelectOption("llamacpp")

    const verifierModel = within(modelRuntime).getByLabelText(
      "Claims verifier model"
    )
    fireEvent.mouseDown(verifierModel.closest(".ant-select-selector") || verifierModel)
    await clickAntdSelectOption("Qwen Claims")

    fireEvent.click(screen.getByRole("button", { name: "Quiz" }))

    await waitFor(() => {
      expect(mockGenerateQuiz).toHaveBeenCalledTimes(1)
    })

    expect(mockGenerateQuiz).toHaveBeenCalledWith(
      expect.objectContaining({
        sources: [
          { source_type: "media", source_id: "101" },
          { source_type: "media", source_id: "202" }
        ],
        num_questions: 6,
        question_types: ["multiple_choice", "true_false"],
        model: "gpt-4o-mini",
        api_provider: "openai",
        claims_verification_provider: "llamacpp",
        claims_verification_model: "qwen-claims",
        workspace_id: "workspace-a",
        workspace_tag: "workspace:test"
      }),
      expect.objectContaining({
        timeoutMs: expect.any(Number)
      })
    )
    expect(mockGenerateQuiz.mock.calls[0]?.[1]?.timeoutMs).toBeGreaterThanOrEqual(
      120_000
    )

    expect(mockUpsertWorkspace).toHaveBeenCalledWith("workspace-a", {
      name: "Workspace A",
      study_materials_policy: "workspace"
    }, expect.objectContaining({ signal: expect.any(AbortSignal) }))

    expect(mockCreateQuiz).not.toHaveBeenCalled()
    expect(mockCreateQuestion).not.toHaveBeenCalled()

    expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      expect.stringMatching(/^artifact-/),
      "completed",
      expect.objectContaining({
        serverId: 11,
        data: expect.objectContaining({
          quizId: 11,
          sourceMediaIds: [101, 202],
          sourceBundle: [
            { source_type: "media", source_id: "101" },
            { source_type: "media", source_id: "202" }
          ],
          claimVerification: expect.objectContaining({
            verdict: "grounded"
          })
        }),
        producerMetadata: expect.objectContaining({
          claimsVerificationVerdict: "grounded"
        })
      })
    )
  })

  it("keeps quiz source citations aligned after filtering unusable questions", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1", "source-2"]
    workspaceStoreState.getSelectedMediaIds = () => [101, 202]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      },
      {
        id: "source-2",
        mediaId: 202,
        title: "E2E DB Media",
        type: "document",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ] as WorkspaceSource[]
    mockGenerateQuiz.mockResolvedValue({
      quiz: {
        id: 11,
        name: "Workspace Quiz",
        total_questions: 3,
        deleted: false,
        client_id: "test",
        version: 1
      },
      questions: [
        {
          question_type: "multiple_choice",
          question_text: "Which source describes the prompting talk?",
          options: ["The talk", "The document"],
          correct_answer: 0,
          source_citations: [{ source_type: "media", source_id: "101", media_id: 101 }]
        },
        {
          question_type: "multiple_choice",
          question_text: "question goes here",
          options: ["Option A", "Option B"],
          correct_answer: 0,
          source_citations: [{ source_type: "media", source_id: "101", media_id: 101 }]
        },
        {
          question_type: "multiple_choice",
          question_text: "Which source is the E2E DB media?",
          options: ["The talk", "The document"],
          correct_answer: 1,
          source_citations: [{ source_type: "media", source_id: "202", media_id: 202 }]
        }
      ],
      claim_verification: { verdict: "grounded" }
    })

    renderStudioPane()
    fireEvent.click(screen.getByRole("button", { name: "Quiz" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "completed",
        expect.objectContaining({
          data: expect.objectContaining({
            questions: [
              expect.objectContaining({ sourceMediaId: 101 }),
              expect.objectContaining({ sourceMediaId: 202 })
            ]
          })
        })
      )
    })
  })

  it("fails quiz artifacts when generated questions are placeholder-only", async () => {
    mockGenerateQuiz.mockResolvedValue({
      quiz: {
        id: 11,
        name: "Workspace Quiz",
        total_questions: 1,
        deleted: false,
        client_id: "test",
        version: 1
      },
      questions: [
        {
          id: 21,
          quiz_id: 11,
          question_type: "multiple_choice",
          question_text: "question goes here",
          options: ["Option A", "Option B"],
          correct_answer: "Option A",
          points: 1,
          order_index: 0,
          deleted: false,
          client_id: "test",
          version: 1
        }
      ]
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Quiz" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable questions")
        })
      )
    })

    expect(mockCreateQuiz).not.toHaveBeenCalled()
    expect(mockCreateQuestion).not.toHaveBeenCalled()
    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it("keeps quiz ownership general when studyMaterialsPolicy is null", async () => {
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
    ] as WorkspaceSource[]
    workspaceStoreState.studyMaterialsPolicy = null

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Quiz" }))

    await waitFor(() => {
      expect(mockGenerateQuiz).toHaveBeenCalledTimes(1)
    })

    expect(mockUpsertWorkspace).not.toHaveBeenCalled()
    expect(mockGenerateQuiz.mock.calls[0]?.[0]).not.toHaveProperty("workspace_id")
    expect(mockGenerateQuiz.mock.calls[0]?.[0]).not.toHaveProperty("workspace_tag")
    expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      expect.stringMatching(/^artifact-/),
      "completed",
      expect.objectContaining({
        data: expect.objectContaining({
          workspaceId: null
        })
      })
    )
  })

  it("renders mind map diagrams from fenced mermaid content", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-mindmap",
        type: "mindmap",
        title: "Mind Map",
        status: "completed",
        content:
          "```mermaid\nmindmap\n  root((Workspace))\n    Findings\n```",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "View" }))

    expect(
      await screen.findByTestId("research-shared-mermaid-block")
    ).toBeInTheDocument()
    expect(
      screen.getByRole("img", { name: "Mock research Mermaid diagram" })
    ).toHaveTextContent(
      /mindmap\s+root\(\(Workspace\)\)\s+Findings/
    )
    expect(mockMermaidDiagramBlock).toHaveBeenCalledWith(
      expect.objectContaining({
        source: expect.stringContaining("mindmap"),
        enableArtifactAction: false
      })
    )
    expect(
      screen.getByRole("button", { name: "Open Mermaid preview" })
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Copy Mermaid source" })
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Download Mermaid SVG" })
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "View Mermaid diagram" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Export SVG" })
    ).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Export PNG" })
    ).not.toBeInTheDocument()
  })

  it("falls back to raw content for non-mermaid mind map output", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-mindmap-raw",
        type: "mindmap",
        title: "Mind Map",
        status: "completed",
        content: "This output could not be converted into Mermaid markup.",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "View" }))

    expect(
      await screen.findByText(/Unable to render this mind map as a diagram/)
    ).toBeInTheDocument()
    expect(
      await screen.findByText("This output could not be converted into Mermaid markup.")
    ).toBeInTheDocument()
  })

  it("parses markdown tables and exports CSV", async () => {
    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:table")
    const revokeObjectUrlSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => {})
    const anchorClickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {})

    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-table",
        type: "data_table",
        title: "Data Table",
        status: "completed",
        content:
          "| Name | Score |\n|---|---|\n| Alice | 89 |\n| Bob | 95 |",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()
    fireEvent.click(screen.getByRole("button", { name: "View" }))

    fireEvent.change(await screen.findByLabelText("Filter table rows"), {
      target: { value: "Bob" }
    })

    expect(screen.getByText("Bob")).toBeInTheDocument()
    expect(screen.queryByText("Alice")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Export CSV" }))

    await waitFor(() => {
      expect(createObjectUrlSpy).toHaveBeenCalled()
    })
    expect(anchorClickSpy).toHaveBeenCalled()
    expect(revokeObjectUrlSpy).toHaveBeenCalled()

    const csvBlob = createObjectUrlSpy.mock.calls.at(-1)?.[0] as Blob & {
      type?: string
    }
    expect(csvBlob).toBeTruthy()
    expect(csvBlob.type).toContain("text/csv")

    createObjectUrlSpy.mockRestore()
    revokeObjectUrlSpy.mockRestore()
    anchorClickSpy.mockRestore()
  })

  it("saves flashcard edits back into artifact content and structured data", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-flashcards",
        type: "flashcards",
        title: "Flashcards",
        status: "completed",
        content: "Front: Old front\nBack: Old back",
        data: {
          flashcards: [{ front: "Old front", back: "Old back" }]
        },
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()
    fireEvent.click(screen.getByTestId("studio-artifact-edit-artifact-flashcards"))

    fireEvent.change(await screen.findByLabelText("Flashcard front 1"), {
      target: { value: "Updated front" }
    })
    fireEvent.change(await screen.findByLabelText("Flashcard back 1"), {
      target: { value: "Updated back" }
    })
    const flashcardSaveButtons = screen.getAllByRole("button", { name: "Save changes" })
    fireEvent.click(flashcardSaveButtons[flashcardSaveButtons.length - 1]!)

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-flashcards",
        "completed",
        expect.objectContaining({
          content: "Front: Updated front\nBack: Updated back",
          data: expect.objectContaining({
            flashcards: [{ front: "Updated front", back: "Updated back" }]
          })
        })
      )
    })
  }, 15000)

  it("removes a flashcard draft with undo parity in editor", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-flashcards",
        type: "flashcards",
        title: "Flashcards",
        status: "completed",
        content: "Front: First\nBack: First back\n\nFront: Second\nBack: Second back",
        data: {
          flashcards: [
            { front: "First", back: "First back" },
            { front: "Second", back: "Second back" }
          ]
        },
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()
    fireEvent.click(screen.getByTestId("studio-artifact-edit-artifact-flashcards"))

    const firstFrontInput = await screen.findByDisplayValue("First")
    const flashcardsEditor = firstFrontInput.closest(
      ".ant-modal-confirm-content"
    ) as HTMLElement
    fireEvent.click(
      within(
        firstFrontInput.closest(".rounded.border") as HTMLElement
      ).getByRole("button", { name: "Remove" })
    )

    await waitFor(() => {
      expect(
        within(flashcardsEditor).queryByDisplayValue("First")
      ).not.toBeInTheDocument()
    })
    expect(mockScheduleWorkspaceUndoAction).toHaveBeenCalled()

    const scheduledConfig =
      mockScheduleWorkspaceUndoAction.mock.calls.at(-1)?.[0]
    expect(scheduledConfig).toBeDefined()
    ;(scheduledConfig as { undo: () => void }).undo()

    await waitFor(() => {
      expect(within(flashcardsEditor).getByDisplayValue("First")).toBeInTheDocument()
    })
  })

  it("saves quiz edits back into artifact content and structured data", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-quiz",
        type: "quiz",
        title: "Quiz",
        status: "completed",
        content:
          "Quiz: Quiz\nTotal Questions: 1\n\nQ1: Old question\n  A. Old option\nAnswer: Old answer\nExplanation: Old explanation\n",
        data: {
          questions: [
            {
              question: "Old question",
              options: ["Old option"],
              answer: "Old answer",
              explanation: "Old explanation"
            }
          ]
        },
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()
    fireEvent.click(screen.getByTestId("studio-artifact-edit-artifact-quiz"))

    fireEvent.change(await screen.findByLabelText("Question prompt 1"), {
      target: { value: "Updated question" }
    })
    fireEvent.change(await screen.findByLabelText("Question options 1"), {
      target: { value: "Option A\nOption B" }
    })
    fireEvent.change(await screen.findByLabelText("Correct answer 1"), {
      target: { value: "Option A" }
    })
    fireEvent.change(await screen.findByLabelText("Question explanation 1"), {
      target: { value: "Updated explanation" }
    })
    const quizSaveButtons = screen.getAllByRole("button", { name: "Save changes" })
    fireEvent.click(quizSaveButtons[quizSaveButtons.length - 1]!)

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        "artifact-quiz",
        "completed",
        expect.objectContaining({
          content: expect.stringContaining("Q1: Updated question"),
          data: expect.objectContaining({
            questions: [
              {
                question: "Updated question",
                options: ["Option A", "Option B"],
                answer: "Option A",
                explanation: "Updated explanation"
              }
            ]
          })
        })
      )
    })
  }, 15000)

  it("removes a quiz draft question with undo parity in editor", async () => {
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-quiz",
        type: "quiz",
        title: "Quiz",
        status: "completed",
        content:
          "Quiz: Quiz\nTotal Questions: 2\n\nQ1: First question\nAnswer: First answer\n\nQ2: Second question\nAnswer: Second answer\n",
        data: {
          questions: [
            {
              question: "First question",
              options: ["A"],
              answer: "First answer",
              explanation: ""
            },
            {
              question: "Second question",
              options: ["B"],
              answer: "Second answer",
              explanation: ""
            }
          ]
        },
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderStudioPane()
    fireEvent.click(screen.getByTestId("studio-artifact-edit-artifact-quiz"))

    const firstQuestionInput = await screen.findByDisplayValue("First question")
    const quizEditor = firstQuestionInput.closest(
      ".ant-modal-confirm-content"
    ) as HTMLElement
    fireEvent.click(
      within(
        firstQuestionInput.closest(".rounded.border") as HTMLElement
      ).getByRole("button", { name: "Remove" })
    )

    await waitFor(() => {
      expect(
        within(quizEditor).queryByDisplayValue("First question")
      ).not.toBeInTheDocument()
    })
    expect(mockScheduleWorkspaceUndoAction).toHaveBeenCalled()

    const scheduledConfig =
      mockScheduleWorkspaceUndoAction.mock.calls.at(-1)?.[0]
    expect(scheduledConfig).toBeDefined()
    ;(scheduledConfig as { undo: () => void }).undo()

    await waitFor(() => {
      expect(within(quizEditor).getByDisplayValue("First question")).toBeInTheDocument()
    })
  })

  it("uses structured flashcard generation with one scoped deck and bulk saves", async () => {
    mockListDecks.mockResolvedValue([
      { id: 4, name: "Biology Deck", card_count: 0, created_at: null, updated_at: null }
    ])
    mockGetChatModels.mockResolvedValue([
      {
        id: "gpt-4o-mini",
        name: "GPT-4o mini",
        provider: "openai"
      },
      {
        id: "qwen-claims",
        name: "Qwen Claims",
        provider: "llamacpp"
      }
    ])
    mockGetMediaDetails.mockResolvedValue({
      content: "ATP powers cellular respiration in cells."
    })
    mockGenerateFlashcardsService.mockResolvedValue({
      flashcards: [{ front: "ATP", back: "Cellular energy" }],
      count: 1
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Audio Settings" }))
    const autoDeckLabel = await screen.findByText("Auto (create new deck)")
    fireEvent.mouseDown(autoDeckLabel.closest(".ant-select-selector") || autoDeckLabel)
    fireEvent.click(await screen.findByText("Biology Deck"))

    fireEvent.click(screen.getByRole("button", { name: /Studio Options/i }))
    const modelRuntime = screen.getByRole("region", { name: "Model Runtime" })
    const verifierProvider = within(modelRuntime).getByLabelText(
      "Claims verifier provider"
    )
    fireEvent.mouseDown(
      verifierProvider.closest(".ant-select-selector") || verifierProvider
    )
    await clickAntdSelectOption("llamacpp")
    await waitFor(() => {
      expect(
        within(modelRuntime).getByText(
          "Claims verification override active: llamacpp / provider default will verify grounded outputs instead of the generation model."
        )
      ).toBeInTheDocument()
    })

    const verifierModel = within(modelRuntime).getByLabelText(
      "Claims verifier model"
    )
    fireEvent.mouseDown(verifierModel.closest(".ant-select-selector") || verifierModel)
    await clickAntdSelectOption("Qwen Claims")
    expect(
      within(modelRuntime).getByText(
        "Claims verification override active: llamacpp / qwen-claims will verify grounded outputs instead of the generation model."
      )
    ).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    await waitFor(() => {
      expect(mockCreateFlashcardsBulk).toHaveBeenCalledTimes(1)
    })

    expect(mockGenerateFlashcardsService).toHaveBeenCalledWith(
      expect.objectContaining({
        text: expect.stringContaining("DSPy Prompting Talk"),
        num_cards: 6,
        model: "gpt-4o-mini",
        provider: "openai",
        claims_verification_provider: "llamacpp",
        claims_verification_model: "qwen-claims"
      }),
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    )
    expect(mockGenerateFlashcardsService).not.toHaveBeenCalledWith(
      expect.objectContaining({
        text: ""
      }),
      expect.anything()
    )
    expect(mockRagSearch).not.toHaveBeenCalled()
    expect(mockCreateFlashcardsBulk).toHaveBeenCalledWith([
      expect.objectContaining({
        deck_id: 4,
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
        serverId: 4,
        data: expect.objectContaining({
          deckId: 4,
          sourceMediaIds: [101]
        })
      })
    )
  }, 30000)

  it("fails flashcard artifacts when generated cards are placeholder-only", async () => {
    mockGetMediaDetails.mockResolvedValue({
      content: "ATP powers cellular respiration in cells."
    })
    mockGenerateFlashcardsService.mockResolvedValue({
      flashcards: [{ front: "front goes here", back: "back goes here" }],
      count: 1
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable cards")
        })
      )
    })

    expect(mockCreateDeck).not.toHaveBeenCalled()
    expect(mockCreateFlashcardsBulk).not.toHaveBeenCalled()
    expect(mockMessageSuccess).not.toHaveBeenCalled()
  }, 15000)

  it("creates a fresh general deck for auto flashcard generation", async () => {
    workspaceStoreState.studyMaterialsPolicy = null
    mockListDecks.mockResolvedValue([
      { id: 4, name: "Biology Deck" },
      { id: 9, name: "Chemistry Deck" }
    ])
    mockGenerateFlashcardsService.mockResolvedValue({
      flashcards: [{ front: "ATP", back: "Cellular energy" }],
      count: 1
    })
    mockCreateDeck.mockResolvedValue({
      id: 12,
      name: "Workspace A Flashcards - DSPy Prompting Talk"
    })

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    await waitFor(() => {
      expect(mockCreateDeck).toHaveBeenCalledTimes(1)
    })

    expect(mockUpsertWorkspace).not.toHaveBeenCalled()
    expect(mockCreateDeck).toHaveBeenCalledWith(
      {
        name: "Workspace A Flashcards - DSPy Prompting Talk"
      },
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    )
    expect(mockCreateFlashcardsBulk).toHaveBeenCalledWith([
      expect.objectContaining({
        deck_id: 12,
        front: "ATP",
        back: "Cellular energy"
      })
    ], expect.objectContaining({ signal: expect.any(AbortSignal) }))
  }, 15000)

  it("falls back to per-card flashcard saves only when the bulk route is unsupported", async () => {
    mockListDecks.mockResolvedValue([])
    mockGenerateFlashcardsService.mockResolvedValue({
      flashcards: [
        { front: "ATP", back: "Cellular energy" },
        { front: "ADP", back: "Lower energy" }
      ],
      count: 2
    })
    mockCreateDeck.mockResolvedValue({
      id: 9,
      name: "Workspace A Flashcards"
    })
    mockCreateFlashcardsBulk.mockRejectedValueOnce(Object.assign(new Error("Not Implemented"), { status: 501 }))
    mockCreateFlashcard
      .mockResolvedValueOnce({ uuid: "card-a" })
      .mockRejectedValueOnce(new Error("Second card failed"))

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    await waitFor(() => {
    expect(mockCreateFlashcardsBulk).toHaveBeenCalledTimes(1)
    })

    await waitFor(() => {
      expect(mockCreateFlashcard).toHaveBeenCalledTimes(2)
    })

    expect(mockCreateFlashcardsBulk).toHaveBeenCalledWith(
      expect.any(Array),
      expect.objectContaining({ signal: expect.any(AbortSignal) })
    )

    expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      expect.stringMatching(/^artifact-/),
      "completed",
      expect.objectContaining({
        serverId: 9,
        content: expect.stringContaining("Created 1 of 2 flashcards (1 failed)"),
        data: expect.objectContaining({
          deckId: 9,
          sourceMediaIds: [101]
        })
      })
    )
  }, 15000)

  it.each(["network", "postcommit-500", "empty-ack"])(
    "does not duplicate committed flashcards after %s", async (failure) => {
      mockGetMediaDetails.mockResolvedValue({
        id: 101, title: "DSPy Prompting Talk",
        content: "Selene is the telescope at Rowan Observatory."
      });
      mockListDecks.mockResolvedValue([]);
      mockGenerateFlashcardsService.mockResolvedValue({
        flashcards: [{ front: "Selene", back: "Rowan telescope" }], count: 1
      });
      mockCreateDeck.mockResolvedValue({ id: 12, name: "Workspace A Flashcards" });
      const committed: unknown[] = [];
      mockCreateFlashcardsBulk.mockImplementationOnce(async (inputs) => {
        committed.push(...inputs);
        if (failure === "empty-ack") return { items: [] };
        throw Object.assign(new Error("Save acknowledgement unavailable"), {
          ...(failure === "postcommit-500" ? { status: 500 } : {})
        });
      });
      mockCreateFlashcard.mockImplementation(async input => {
        committed.push(input);
        return { uuid: "duplicate" };
      });
      renderStudioPane();
      fireEvent.click(screen.getByRole("button", { name: "Flashcards" }));
      await waitFor(() => expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/), "failed",
        expect.objectContaining({ errorMessage: expect.any(String) })
      ));
      expect(mockCreateFlashcard).not.toHaveBeenCalled();
      expect(committed).toHaveLength(1);
    }, 15000
  );

  it("does not fall back to per-card saves when bulk flashcard save aborts", async () => {
    mockListDecks.mockResolvedValue([])
    mockGenerateFlashcardsService.mockResolvedValue({
      flashcards: [{ front: "ATP", back: "Cellular energy" }],
      count: 1
    })
    mockCreateDeck.mockResolvedValue({
      id: 12,
      name: "Workspace A Flashcards"
    })
    const abortError = new Error("Aborted")
    abortError.name = "AbortError"
    mockCreateFlashcardsBulk.mockRejectedValueOnce(abortError)

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    await waitFor(() => {
      expect(mockCreateFlashcardsBulk).toHaveBeenCalledTimes(1)
    })

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: "Generation canceled before completion."
        })
      )
    })

    expect(mockCreateFlashcard).not.toHaveBeenCalled()
  }, 15000)

  it("gates flashcards when no chat model is selected", () => {
    messageOptionStoreState.selectedModel = null
    mockGetChatModels.mockResolvedValue([
      {
        id: "gpt-4o-mini",
        provider: "openai",
        name: "GPT-4o mini",
        context_window: 128000,
        max_output_tokens: 16000,
        supports_vision: false
      }
    ])
    mockGetMediaDetails.mockResolvedValue({
      content: "ATP powers cellular respiration in cells."
    })

    renderStudioPane()

    expect(screen.getByTestId("studio-prerequisite-warning")).toHaveTextContent(
      "Select a chat model before generating Studio outputs."
    )
    expect(screen.getByRole("button", { name: "Flashcards" })).toBeDisabled()

    fireEvent.click(screen.getByRole("button", { name: "Flashcards" }))

    expect(mockGenerateFlashcardsService).not.toHaveBeenCalled()
    expect(mockAddArtifact).not.toHaveBeenCalled()
  })

  it("disables compare sources generation when fewer than two sources are selected", () => {
    workspaceStoreState.selectedSourceIds = ["source-1"]
    workspaceStoreState.getSelectedMediaIds = () => [101]

    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: /More outputs/ }))
    const compareButton = screen.getByRole("button", { name: "Compare Sources" })
    expect(compareButton).toBeDisabled()
  }, 15000)

  it("generates compare sources output with usage metrics", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1", "source-2"]
    workspaceStoreState.getSelectedMediaIds = () => [101, 202]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      },
      {
        id: "source-2",
        mediaId: 202,
        title: "E2E DB Media",
        type: "document",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ] as WorkspaceSource[]
    mockGetMediaDetails
      .mockResolvedValueOnce({
        source: { title: "DSPy Prompting Talk" },
        content: {
          text: "Alpha reports retention improved by 18 percent after the Falcon rollout."
        }
      })
      .mockResolvedValueOnce({
        source: { title: "E2E DB Media" },
        content: {
          text: "Beta reports retention improved by 12 percent and attributes gains to training."
        }
      })
    mockCreateChatCompletion.mockResolvedValue(
      new Response(
        JSON.stringify({
          choices: [
            {
              message: {
                content:
                  "## Agreements\n- Both sources report retention gains.\n\n## Disagreements\n- Alpha reports 18 percent while Beta reports 12 percent."
              }
            }
          ],
          usage: {
            total_tokens: 321,
            total_cost_usd: 0.12
          }
        }),
        {
          status: 200,
          headers: { "content-type": "application/json" }
        }
      )
    )

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(
      within(container).getByRole("button", { name: "Compare Sources" }),
    );

    await waitFor(() => {
      expect(mockCreateChatCompletion).toHaveBeenCalled()
    })

    const compareRequest = mockCreateChatCompletion.mock.calls[0]?.[0]
    expect(compareRequest).toMatchObject({
      model: "gpt-4o-mini",
      messages: [
        expect.objectContaining({
          role: "system",
          content: expect.stringContaining("source-grounded comparison analyst")
        }),
        expect.objectContaining({
          role: "user",
          content: expect.stringContaining("Alpha reports retention improved by 18 percent")
        })
      ]
    })
    expect(mockRagSearch).not.toHaveBeenCalled()

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "completed",
        expect.objectContaining({
          content: expect.stringContaining("## Agreements"),
          totalTokens: 321,
          totalCostUsd: 0.12
        })
      )
    })
  }, 15000)

  it("generates mind map output through the verified backend artifact service", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1", "source-2"]
    workspaceStoreState.getSelectedMediaIds = () => [101, 202]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      },
      {
        id: "source-2",
        mediaId: 202,
        title: "E2E DB Media",
        type: "document",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ] as WorkspaceSource[]
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "mindmap",
      content:
        "```mermaid\nmindmap\n  root((Workspace Research))\n    Prompting\n      DSPy\n    Documents\n      E2E DB Media\n```",
      data: {
        mermaid: "mindmap\n  root((Workspace Research))\n    Prompting\n      DSPy\n    Documents\n      E2E DB Media"
      },
      claim_verification: createGroundedClaimVerification()
    })
    mockGetChatModels.mockResolvedValue([
      {
        id: "gpt-4o-mini",
        name: "GPT-4o mini",
        provider: "openai"
      }
    ])

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(within(container).getByRole("button", { name: "Mind Map" }));

    await waitFor(() => {
      expect(mockGenerateResearchWorkspaceArtifact).toHaveBeenCalledTimes(1)
    })

    expect(mockGenerateResearchWorkspaceArtifact).toHaveBeenCalledWith(
      expect.objectContaining({
        artifact_type: "mindmap",
        media_ids: [101, 202],
        model: "gpt-4o-mini",
        api_provider: "openai"
      }),
      expect.objectContaining({
        signal: expect.any(AbortSignal)
      })
    )
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
    expect(mockRagSearch).not.toHaveBeenCalled()

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "completed",
        expect.objectContaining({
          content: expect.stringContaining("mindmap"),
          data: expect.objectContaining({
            mermaid: expect.stringContaining("mindmap"),
            claimVerification: expect.objectContaining({ verdict: "grounded" })
          }),
          producerMetadata: expect.objectContaining({
            claimsVerificationVerdict: "grounded"
          })
        })
      )
    })
  }, 15000)

  it("gates mind maps when no chat model is selected", () => {
    messageOptionStoreState.selectedModel = null
    mockGetChatModels.mockResolvedValue([
      {
        id: "gpt-4o-mini",
        name: "GPT-4o mini",
        provider: "openai"
      },
      {
        id: "claude-3-5-sonnet",
        name: "Claude 3.5 Sonnet",
        provider: "anthropic"
      }
    ])
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "DSPy helps optimize prompting workflows and compound AI pipelines."
      }
    })
    mockCreateChatCompletion.mockResolvedValue(
      new Response(
        JSON.stringify({
          choices: [
            {
              message: {
                content: "```mermaid\nmindmap\n  root((Workspace))\n    DSPy\n```"
              }
            }
          ]
        }),
        {
          status: 200,
          headers: { "content-type": "application/json" }
        }
      )
    )

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(within(container).getByRole("button", { name: "Mind Map" }));

    expect(
      within(container).getByTestId("studio-prerequisite-warning"),
    ).toHaveTextContent("Select a chat model before generating Studio outputs.");
    expect(
      within(container).getByRole("button", { name: "Mind Map" }),
    ).toBeDisabled();
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
    expect(mockAddArtifact).not.toHaveBeenCalled()
  })

  it("marks mind map generation failed when completion is not Mermaid syntax", async () => {
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "mindmap",
      content: "Central topic: Workspace Research\n- Prompting workflows\n- Compound AI pipelines",
      data: {},
      claim_verification: {
        verdict: "grounded",
        metadata: {}
      }
    })

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(within(container).getByRole("button", { name: "Mind Map" }));

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable mind map")
        })
      )
    })

    expect(mockGenerateResearchWorkspaceArtifact).toHaveBeenCalledTimes(1)
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
    expect(mockMessageError).toHaveBeenCalled()
  }, 15000)

  it("fails audio overview artifacts when the script is placeholder-only", async () => {
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "audio_overview",
      content: "script goes here",
      data: {},
      claim_verification: {
        verdict: "grounded",
        metadata: {}
      }
    })

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(
      within(container).getByRole("button", { name: "Audio Summary" }),
    );

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable audio")
        })
      )
    })

    expect(mockSynthesizeSpeech).not.toHaveBeenCalled()
    expect(mockMessageSuccess).not.toHaveBeenCalled()
  }, 15000)

  it("generates data table output through verified workspace artifact generation", async () => {
    workspaceStoreState.selectedSourceIds = ["source-1", "source-2"]
    workspaceStoreState.getSelectedMediaIds = () => [101, 202]
    workspaceStoreState.sources = [
      {
        id: "source-1",
        mediaId: 101,
        title: "DSPy Prompting Talk",
        type: "video",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      },
      {
        id: "source-2",
        mediaId: 202,
        title: "E2E DB Media",
        type: "document",
        status: "ready",
        addedAt: new Date("2026-02-18T00:00:00.000Z")
      }
    ] as WorkspaceSource[]
    mockGetChatModels.mockResolvedValue([
      {
        id: "gpt-4o-mini",
        name: "GPT-4o mini",
        provider: "openai"
      }
    ])
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "data_table",
      content:
        "| Source | Fact |\n|---|---|\n| DSPy Prompting Talk | Prompt optimization |\n| E2E DB Media | Hello world |",
      data: {},
      claim_verification: createGroundedClaimVerification()
    })

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(within(container).getByRole("button", { name: "Data Table" }));

    await waitFor(() => {
      expect(mockGenerateResearchWorkspaceArtifact).toHaveBeenCalledTimes(1)
    })

    expect(mockGenerateResearchWorkspaceArtifact).toHaveBeenCalledWith(
      expect.objectContaining({
        artifact_type: "data_table",
        media_ids: [101, 202],
        model: "gpt-4o-mini",
        api_provider: "openai",
        temperature: 0.7,
        top_p: 1,
        max_tokens: 800
      }),
      expect.objectContaining({
        signal: expect.any(AbortSignal)
      })
    )
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
    expect(mockGetMediaDetails).not.toHaveBeenCalled()
    expect(mockRagSearch).not.toHaveBeenCalled()

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "completed",
        expect.objectContaining({
          content: expect.stringContaining("| Source | Fact |"),
          data: expect.objectContaining({
            table: expect.objectContaining({
              headers: ["Source", "Fact"]
            }),
            claimVerification: expect.objectContaining({ verdict: "grounded" })
          }),
          producerMetadata: expect.objectContaining({
            claimsVerificationVerdict: "grounded"
          })
        })
      )
    })
  }, 15000)

  it("reopens a generated table and locates its verified row after a native save", async () => {
    mockGenerateResearchWorkspaceArtifact.mockResolvedValueOnce({
      artifact_type: "data_table",
      content: "| Output |\n| --- |\n| 13% |\n| 27% |",
      data: {},
      claim_verification: {
        verdict: "grounded",
        report: { claims: [
          { claim_id: "a", claim_text: "Output: 13%", status: "verified" },
          { claim_id: "b", claim_text: "Output: 27%", status: "verified" }
        ] },
        unitResults: [
          { unit_id: "data_table:row:1", claim_ids: ["a"] },
          { unit_id: "data_table:row:2", claim_ids: ["b"] }
        ]
      }
    })
    const first = renderStudioPane()
    expandMoreOutputsSection(first.container)
    fireEvent.click(within(first.container).getByRole("button", { name: "Data Table" }))
    await waitFor(() => expect(workspaceStoreState.generatedArtifacts[0]?.status).toBe("completed"))
    const generated = workspaceStoreState.generatedArtifacts[0]
    const saved = JSON.parse(JSON.stringify(workspaceArtifactDraftPayload(generated)))
    first.unmount()
    workspaceStoreState.generatedArtifacts = [{
      ...generated, data: undefined, ...readWorkspaceArtifactClientPayload(saved.version_metadata)
    }]
    renderStudioPane()
    fireEvent.click(screen.getByRole("button", { name: "View" }))
    const filter = await screen.findByLabelText("Filter table rows", {}, { timeout: 15000 })
    fireEvent.change(filter, { target: { value: "27%" } })
    fireEvent.click(screen.getByText("Claims verification, review state & provenance"))
    const ledger = within(screen.getByRole("region", { name: "Claim Ledger" }))
    await waitFor(() => expect(ledger.getByText("Output: 13%")).toBeVisible(), { timeout: 5000 })
    fireEvent.click(ledger.getAllByRole("button", { name: /Row/ })[0])
    await waitFor(() => expect(screen.getByText("13%").closest("tr")).toHaveFocus())
    expect(mockGenerateResearchWorkspaceArtifact).toHaveBeenCalledTimes(1)
  }, 60000)

  it("shows no claim ledger for a saved table while the server has it switched off", async () => {
    workspaceStoreState.generatedArtifacts = [{
      id: "off", type: "data_table", title: "Table", status: "completed", createdAt: new Date(),
      content: "| Output |\n| --- |\n| 13% |"
    }]
    const claim_ledger = { status: "unavailable", mode: "block", dependencies: [], reason_code: "claim_ledger_disabled" }
    renderStudioPane({
      researchWorkspaceCapabilities: normalizeResearchWorkspaceCapabilities({ status: "ready", capabilities: { claim_ledger } })
    })
    fireEvent.click(screen.getByRole("button", { name: "View" }))
    await screen.findByLabelText("Filter table rows", {}, { timeout: 15000 })
    const details = screen.queryByText("Claims verification, review state & provenance")
    if (details) fireEvent.click(details)
    expect(screen.queryByRole("region", { name: "Claim Ledger" })).toBeNull()
  }, 60000)

  it("takes the claim ledger out of an open table when the server's answer comes late", async () => {
    workspaceStoreState.generatedArtifacts = [{
      id: "late", type: "data_table", title: "Table", status: "completed", createdAt: new Date(),
      content: "| Output |\n| --- |\n| 13% |"
    }]
    const pane = render(<StudioPane />)
    fireEvent.click(screen.getByRole("button", { name: "View" }))
    await screen.findByLabelText("Filter table rows", {}, { timeout: 15000 })
    fireEvent.click(screen.getByText("Claims verification, review state & provenance"))
    expect(screen.getByRole("region", { name: "Claim Ledger" })).toBeInTheDocument()
    const claim_ledger = { status: "unavailable", mode: "block", dependencies: [], reason_code: "claim_ledger_disabled" }
    pane.rerender(<StudioPane researchWorkspaceCapabilities={
      normalizeResearchWorkspaceCapabilities({ status: "ready", capabilities: { claim_ledger } })
    } />)
    expect(screen.queryByRole("region", { name: "Claim Ledger" })).toBeNull()
  }, 60000)

  it("explains rejected table claims without saving a completed artifact", async () => {
    mockGenerateResearchWorkspaceArtifact.mockRejectedValueOnce(Object.assign(
      new Error("Request failed"), { status: 422, details: { detail: {
        code: "claim_verification_failed",
        claimVerification: {
          verdict: "failed", report: { claims: [
            { claim_id: "c1", claim_text: "Output: 31%", status: "numerical_error" }
          ] }, unitResults: [{ unit_id: "data_table:row:1", claim_ids: ["c1"] }]
        }
      } } }
    ))
    const { container } = renderStudioPane()
    expandMoreOutputsSection(container)
    fireEvent.click(within(container).getByRole("button", { name: "Data Table" }))
    await waitFor(() => expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      expect.any(String), "failed",
      expect.objectContaining({ errorMessage: expect.stringContaining("verification") })
    ))
    await waitFor(() => expect(screen.getByText("Output: 31%")).toBeVisible(), { timeout: 5000 })
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalledWith(
      expect.any(String), "completed", expect.anything()
    )
  }, 30000)

  it("fails data table artifacts when every parsed cell is placeholder-only", async () => {
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "data_table",
      content: "| Field | Value |\n|---|---|\n| invalid | invalid |",
      data: {},
      claim_verification: {
        verdict: "grounded"
      }
    })

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(within(container).getByRole("button", { name: "Data Table" }));

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable data table")
        })
      )
    })

    expect(mockMessageSuccess).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  }, 15000)

  it("fails data table artifacts when every parsed cell is a test-placeholder", async () => {
    mockGenerateResearchWorkspaceArtifact.mockResolvedValue({
      artifact_type: "data_table",
      content: "| Field | Value |\n|---|---|\n| this is a test | this is a test |",
      data: {},
      claim_verification: {
        verdict: "grounded"
      }
    })

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(within(container).getByRole("button", { name: "Data Table" }));

    await waitFor(() => {
      expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
        expect.stringMatching(/^artifact-/),
        "failed",
        expect.objectContaining({
          errorMessage: expect.stringContaining("usable data table")
        })
      )
    })

    expect(mockMessageSuccess).not.toHaveBeenCalled()
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
  }, 15000)

  it("gates data tables when no chat model is selected", () => {
    messageOptionStoreState.selectedModel = null
    mockGetChatModels.mockResolvedValue([
      {
        id: "gpt-4o-mini",
        name: "GPT-4o mini",
        provider: "openai"
      },
      {
        id: "claude-3-5-sonnet",
        name: "Claude 3.5 Sonnet",
        provider: "anthropic"
      }
    ])
    mockGetMediaDetails.mockResolvedValue({
      source: { title: "DSPy Prompting Talk" },
      content: {
        text: "DSPy helps optimize prompting workflows and compound AI pipelines."
      }
    })
    mockCreateChatCompletion.mockResolvedValue(
      new Response(
        JSON.stringify({
          choices: [
            {
              message: {
                content:
                  "| Source | Fact |\n|---|---|\n| DSPy Prompting Talk | Prompt optimization |"
              }
            }
          ]
        }),
        {
          status: 200,
          headers: { "content-type": "application/json" }
        }
      )
    )

    const { container } = renderStudioPane();
    expandMoreOutputsSection(container);

    fireEvent.click(within(container).getByRole("button", { name: "Data Table" }));

    expect(
      within(container).getByTestId("studio-prerequisite-warning"),
    ).toHaveTextContent("Select a chat model before generating Studio outputs.");
    expect(
      within(container).getByRole("button", { name: "Data Table" }),
    ).toBeDisabled();
    expect(mockCreateChatCompletion).not.toHaveBeenCalled()
    expect(mockAddArtifact).not.toHaveBeenCalled()
  })

  it("renders cumulative workspace usage and per-artifact usage", async () => {
    Modal.destroyAll()
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-usage-a",
        type: "summary",
        title: "Summary",
        status: "completed",
        content: "A",
        totalTokens: 150,
        totalCostUsd: 0.045,
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      },
      {
        id: "artifact-usage-b",
        type: "report",
        title: "Report",
        status: "completed",
        content: "B",
        estimatedTokens: 250,
        estimatedCostUsd: 0.075,
        createdAt: new Date("2026-02-18T10:01:00.000Z")
      }
    ]

    renderStudioPane()

    await waitFor(() => {
      expect(
        screen.getByText((content) => content.includes("Estimated workspace usage:"))
      ).toBeInTheDocument()
      expect(
        screen.getAllByText(/Tokens:/).length
      ).toBeGreaterThanOrEqual(1)
      expect(
        screen.getAllByText(/Cost:/).length
      ).toBeGreaterThanOrEqual(1)
    })
  })

  it("requests voice preview audio from TTS provider", async () => {
    renderStudioPane()

    fireEvent.click(screen.getByRole("button", { name: "Audio Settings" }))
    fireEvent.click(screen.getByRole("button", { name: "Preview" }))

    await waitFor(() => {
      expect(mockSynthesizeSpeech).toHaveBeenCalledWith(
        "This is a quick voice preview from your current audio settings.",
        expect.objectContaining({
          model: "kokoro",
          voice: "af_heart",
          responseFormat: "mp3",
          speed: 1
        })
      )
    })
  }, 15000)

  it("uses fullscreen modal sizing when viewing outputs on mobile", async () => {
    isMobile = true
    workspaceStoreState.generatedArtifacts = [
      {
        id: "artifact-summary-mobile",
        type: "summary",
        title: "Summary",
        status: "completed",
        content: "Mobile view content",
        createdAt: new Date("2026-02-18T10:00:00.000Z")
      }
    ]

    renderSavedOutputs()
    fireEvent.click(screen.getByRole("button", { name: "View" }))

    const content = await screen.findByText("Mobile view content")
    const dialog = content.closest(".ant-modal")
    expect(dialog).toHaveStyle({ width: "100%", top: "0px", paddingBottom: "0px" })
    // Modal.info applies styles.body to the scrollable confirmation content.
    expect(content.closest(".ant-modal-confirm-content")).toHaveStyle({
      maxHeight: "calc(100dvh - 96px)", overflowY: "auto"
    })
  }, 15000)
  it.each(["flashcards", "quiz"] as const)("waits for a canonical edit acknowledgement before replacing the %s card or closing its editor", async (type) => {
    const original = bindWorkspaceArtifactOrigin({
      id: "canonical-edit", workspaceArtifactId: "canonical-edit", workspaceArtifactVersion: 1,
      type, title: "Saved study output", status: "completed", content: "Original saved content",
      data: type === "flashcards" ? { flashcards: [{ front: "Old front", back: "Old back" }] } :
        { questions: [{ question: "Old question", options: ["yes"], answer: "yes" }] },
      createdAt: new Date(),
    } as GeneratedArtifact, "server:alice", "workspace-a")
    workspaceStoreState.generatedArtifacts = [original]
    let acknowledge!: (value: unknown) => void
    editIO.save.mockReset().mockImplementationOnce(() => new Promise(resolve => { acknowledge = resolve }))
    renderSavedOutputs()
    fireEvent.click(screen.getByTestId("studio-artifact-edit-canonical-edit"))
    const label = type === "flashcards" ? "Flashcard front 1" : "Question prompt 1"
    fireEvent.change(await screen.findByLabelText(label), { target: { value: "Revised study text" } })
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }))
    await waitFor(() => expect(editIO.save).toHaveBeenCalledTimes(1))
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
    expect(screen.getByDisplayValue("Revised study text")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Save changes" })).toBeDisabled()
    const [draft, options] = editIO.save.mock.calls[0]
    expect(options).toMatchObject({ workspaceId: "workspace-a", updateOnly: "content" })
    acknowledge({ ...draft, workspaceArtifactVersion: 2 })
    await waitFor(() => expect(mockUpdateArtifactStatus).toHaveBeenCalledWith(
      "canonical-edit", "completed", expect.objectContaining({ workspaceArtifactVersion: 2 })))
  })

  it("retains flashcard edits and its modal after a canonical optimistic conflict", async () => {
    workspaceStoreState.generatedArtifacts = [bindWorkspaceArtifactOrigin({
      id: "edit-conflict", workspaceArtifactId: "edit-conflict", workspaceArtifactVersion: 1,
      type: "flashcards", title: "Saved cards", status: "completed", content: "Original saved content",
      data: { flashcards: [{ front: "Old front", back: "Old back" }] }, createdAt: new Date(),
    } as GeneratedArtifact, "server:alice", "workspace-a")]
    editIO.save.mockReset().mockRejectedValueOnce(new Error("This saved draft changed. Reload it before saving another revision."))
    renderSavedOutputs()
    fireEvent.click(screen.getByTestId("studio-artifact-edit-edit-conflict"))
    fireEvent.change(await screen.findByLabelText("Flashcard front 1"), { target: { value: "Keep my unsaved edit" } })
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }))
    await waitFor(() => expect(editIO.save).toHaveBeenCalledTimes(1))
    expect(await screen.findByRole("alert")).toHaveTextContent("This saved draft changed")
    expect(screen.getByDisplayValue("Keep my unsaved edit")).toBeInTheDocument()
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it.each(["account", "workspace"] as const)("retires a held editor save on %s change without publishing its acknowledgement", async (boundary) => {
    ConfigProvider.config({ holderRender: children =>
      <ConfigProvider theme={{ token: { motion: false } }}>{children}</ConfigProvider> })
    const original = bindWorkspaceArtifactOrigin({
      id: "retired-editor", workspaceArtifactId: "retired-editor", workspaceArtifactVersion: 1,
      type: "flashcards", title: "Private cards", status: "completed", content: "Original saved content",
      data: { flashcards: [{ front: "Old front", back: "Old back" }] }, createdAt: new Date(),
    } as GeneratedArtifact, "server:alice", "workspace-a")
    workspaceStoreState.generatedArtifacts = [original]
    let acknowledge!: (value: unknown) => void
    editIO.save.mockReset().mockImplementationOnce(() => new Promise(resolve => { acknowledge = resolve }))
    const view = renderSavedOutputs()
    fireEvent.click(screen.getByTestId("studio-artifact-edit-retired-editor"))
    fireEvent.change(await screen.findByLabelText("Flashcard front 1"), { target: { value: "Private unsaved edit" } })
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }))
    await waitFor(() => expect(editIO.save).toHaveBeenCalledTimes(1))
    if (boundary === "account") window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    else workspaceStoreState.workspaceId = "other"
    workspaceStoreState.generatedArtifacts = []
    view.rerender(
      <ConfigProvider theme={{ token: { motion: false } }}><StudioPane /></ConfigProvider>
    )
    await waitFor(() => expect(screen.queryByDisplayValue("Private unsaved edit")).not.toBeInTheDocument())
    await act(async () => { acknowledge({ ...editIO.save.mock.calls[0][0], workspaceArtifactVersion: 2 }) })
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
    expect(mockMessageSuccess).not.toHaveBeenCalled()
  })

  it("refuses a cached canonical editor card without a current ownership witness", async () => {
    workspaceStoreState.generatedArtifacts = [{
      id: "unverified-editor", workspaceArtifactId: "unverified-editor", workspaceArtifactVersion: 1,
      type: "flashcards", title: "Cached cards", status: "completed", content: "Cached content",
      data: { flashcards: [{ front: "Old front", back: "Old back" }] }, createdAt: new Date(),
    }]
    editIO.save.mockReset()
    renderSavedOutputs()
    fireEvent.click(screen.getByTestId("studio-artifact-edit-unverified-editor"))
    fireEvent.change(await screen.findByLabelText("Flashcard front 1"), { target: { value: "Keep my draft edit" } })
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }))
    expect(await screen.findByRole("alert")).toHaveTextContent("Reopen this output")
    expect(editIO.save).not.toHaveBeenCalled()
    expect(mockUpdateArtifactStatus).not.toHaveBeenCalled()
    expect(screen.getByDisplayValue("Keep my draft edit")).toBeInTheDocument()
  })

})
