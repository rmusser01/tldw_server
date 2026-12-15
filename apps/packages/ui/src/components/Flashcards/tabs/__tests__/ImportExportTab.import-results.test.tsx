import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { createInstance, type TOptions } from "i18next"
import { MemoryRouter } from "react-router-dom"
import ICU from "@/i18n/icu-format"
import englishOptions from "@/assets/locale/en/option.json"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ImportExportTab } from "../ImportExportTab"
import { FLASHCARDS_HELP_LINKS, FLASHCARDS_LAYOUT_GUARDRAILS } from "../../constants"
import {
  useCreateDeckMutation,
  useCreateFlashcardMutation,
  useCreateFlashcardsBulkMutation,
  useDecksQuery,
  useGenerateFlashcardsMutation,
  useGlobalFlashcardTagSuggestionsQuery,
  useImportFlashcardsMutation,
  useImportFlashcardsApkgMutation,
  useImportFlashcardsJsonMutation,
  useImportLimitsQuery,
  usePreviewStructuredQaImportMutation,
  useStudyPackCreateMutation,
  useStudyPackJobQuery,
  useStudyPackQuery,
  useStudyPackRegenerateMutation
} from "../../hooks"
import {
  deleteFlashcard,
  exportFlashcards,
  exportFlashcardsFile,
  getFlashcard,
  listFlashcards
} from "@/services/flashcards"

const messageSpies = {
  success: vi.fn(),
  error: vi.fn(),
  info: vi.fn(),
  warning: vi.fn(),
  loading: vi.fn(),
  open: vi.fn(),
  destroy: vi.fn()
}
const showUndoNotificationMock = vi.fn()
const invalidateQueriesMock = vi.fn()
const { translationOverrides, translationRuntime, useQueryMock } = vi.hoisted(() => ({
  translationRuntime: { translate: null as ((key: string, options: TOptions) => string) | null },
  translationOverrides: new Map<string, string>(),
  useQueryMock: vi.fn()
}))

vi.mock("@tanstack/react-query", async () => {
  const actual = await vi.importActual<typeof import("@tanstack/react-query")>("@tanstack/react-query")
  return {
    ...actual,
    useQuery: useQueryMock,
    useQueryClient: () => ({
      invalidateQueries: invalidateQueriesMock
    })
  }
})

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => messageSpies
}))

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({
    showUndoNotification: showUndoNotificationMock
  })
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
          }
    ) => {
      const override = translationOverrides.get(key)
      if (override !== undefined) return override
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) {
        return translationRuntime.translate?.(key, defaultValueOrOptions) ?? defaultValueOrOptions.defaultValue
      }
      return key
    }
  })
}))

vi.mock("../../hooks", () => ({
  useCreateDeckMutation: vi.fn(),
  useCreateFlashcardMutation: vi.fn(),
  useCreateFlashcardsBulkMutation: vi.fn(),
  useDecksQuery: vi.fn(),
  useGenerateFlashcardsMutation: vi.fn(),
  useGlobalFlashcardTagSuggestionsQuery: vi.fn(),
  useImportFlashcardsMutation: vi.fn(),
  useImportFlashcardsApkgMutation: vi.fn(),
  useImportFlashcardsJsonMutation: vi.fn(),
  useImportLimitsQuery: vi.fn(),
  usePreviewStructuredQaImportMutation: vi.fn(),
  useStudyPackCreateMutation: vi.fn(),
  useStudyPackJobQuery: vi.fn(),
  useStudyPackQuery: vi.fn(),
  useStudyPackRegenerateMutation: vi.fn()
}))

vi.mock("@/services/flashcards", async () => {
  const actual = await vi.importActual<typeof import("@/services/flashcards")>("@/services/flashcards")
  return {
    ...actual,
    getFlashcard: vi.fn(),
    deleteFlashcard: vi.fn(),
    listFlashcards: vi.fn(),
    exportFlashcards: vi.fn(),
    exportFlashcardsFile: vi.fn()
  }
})

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>("react-router-dom")
  return {
    ...actual,
    useNavigate: () => vi.fn(),
    useInRouterContext: () => false
  }
})

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

if (!(Element.prototype as any).scrollIntoView) {
  ;(Element.prototype as any).scrollIntoView = vi.fn()
}

const createApkgFile = (
  sizeBytes: number,
  name = "deck.apkg"
): File & { arrayBuffer: () => Promise<ArrayBuffer> } => {
  const bytes = new Uint8Array(sizeBytes)
  const file = new File([bytes], name, {
    type: "application/apkg"
  }) as File & { arrayBuffer: () => Promise<ArrayBuffer> }
  file.arrayBuffer = async () => Uint8Array.from(bytes).buffer
  return file
}

const openTransferTask = async (
  label: string,
  panelTestId: "flashcards-import-task-panel" | "flashcards-export-task-panel"
) => {
  const user = userEvent.setup()
  await user.click(screen.getByText(label))
  const panel = screen.getByTestId(panelTestId)
  expect(panel).toBeVisible()
  expect(panel).not.toHaveClass("hidden")
  return panel
}

const openImportTask = () => openTransferTask("Import file", "flashcards-import-task-panel")

const openExportTask = () =>
  openTransferTask("Export backup", "flashcards-export-task-panel")

const configureTestTranslations = async (option = {}) => {
  const i18n = createInstance().use(ICU)
  await i18n.init({ lng: "en", resources: { en: { option } }, interpolation: { escapeValue: false } })
  translationRuntime.translate = (key, options) => String(i18n.t(key, options))
}

describe("ImportExportTab import result details", () => {
  beforeEach(async () => {
    await configureTestTranslations()
    vi.clearAllMocks()
    translationOverrides.clear()
    invalidateQueriesMock.mockReset()
    useQueryMock.mockReturnValue({
      data: 42,
      isLoading: false
    } as any)
    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardsBulkMutation).mockReturnValue({
      mutateAsync: vi.fn().mockResolvedValue({
        items: [],
        count: 0,
        total: 0
      }),
      isPending: false
    } as any)
    vi.mocked(useCreateDeckMutation).mockReturnValue({
      mutateAsync: vi.fn().mockResolvedValue({
        id: 999,
        name: "Generated Flashcards",
        description: null,
        deleted: false,
        client_id: "test",
        version: 1
      }),
      isPending: false
    } as any)
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useImportFlashcardsJsonMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useImportFlashcardsApkgMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(usePreviewStructuredQaImportMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useGlobalFlashcardTagSuggestionsQuery).mockReturnValue({
      data: { items: [] },
      isFetching: false,
      isError: false
    } as any)
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [],
      isLoading: false
    } as any)
    vi.mocked(useImportLimitsQuery).mockReturnValue({
      data: null
    } as any)
    vi.mocked(useStudyPackCreateMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useStudyPackJobQuery).mockReturnValue({
      data: null,
      isLoading: false
    } as any)
    vi.mocked(useStudyPackQuery).mockReturnValue({
      data: null,
      isLoading: false
    } as any)
    vi.mocked(useStudyPackRegenerateMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(listFlashcards).mockResolvedValue({
      items: [],
      count: 0,
      total: 0
    } as any)
    vi.mocked(exportFlashcards).mockResolvedValue("Deck\tFront\tBack\n" as any)
    vi.mocked(exportFlashcardsFile).mockResolvedValue(
      new Blob([new Uint8Array([1, 2, 3])], { type: "application/apkg" }) as any
    )

    ;(URL as any).createObjectURL = vi.fn(() => "blob:mock")
    ;(URL as any).revokeObjectURL = vi.fn()
  })

  it("keeps transfer summary free of top-level primary CTAs", () => {
    render(<ImportExportTab />)

    const topLevelPrimaryButtons = screen
      .getByTestId("flashcards-transfer-summary")
      .querySelectorAll(".ant-btn-primary")
    expect(topLevelPrimaryButtons).toHaveLength(
      FLASHCARDS_LAYOUT_GUARDRAILS.transfer.maxTopbarPrimaryCtas.active
    )
  })

  it("shows expandable import help references for columns/delimiter/json mapping", async () => {
    render(<ImportExportTab />)
    await openImportTask()

    expect(screen.getByTestId("flashcards-import-help-accordion")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-import-help-columns")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-import-doc-link")).toHaveAttribute(
      "href",
      FLASHCARDS_HELP_LINKS.importFormats
    )
    expect(screen.getByTestId("flashcards-import-cloze-doc-link")).toHaveAttribute(
      "href",
      FLASHCARDS_HELP_LINKS.cloze
    )

    fireEvent.click(screen.getByText("Delimiter troubleshooting"))
    expect(await screen.findByTestId("flashcards-import-help-delimiter")).toBeInTheDocument()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("JSON / JSONL"))

    fireEvent.click(screen.getByText("JSON field mapping"))
    expect(await screen.findByTestId("flashcards-import-help-json")).toBeInTheDocument()
  })

  it("shows imported/skipped counts and line-level errors on partial imports", async () => {
    const mutateAsync = vi.fn().mockResolvedValue({
      imported: 2,
      items: [
        { uuid: "u1", deck_id: 1 },
        { uuid: "u2", deck_id: 1 }
      ],
      errors: [{ line: 15, error: "Missing required field: Front" }]
    })
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value: "Deck\tFront\tBack\nBiology\tQuestion\tAnswer"
      }
    })
    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    const lastResultAlert = await screen.findByTestId("flashcards-import-last-result")
    expect(lastResultAlert).toHaveAttribute("data-ds-component", "Alert")
    expect(screen.getByText("Last import: 2 imported, 1 skipped")).toBeInTheDocument()
    expect(screen.getByText("Line 15")).toBeInTheDocument()
    expect(screen.getByText("Missing required field: Front")).toBeInTheDocument()
    expect(
      screen.getByText(
        "Add a non-empty Front value on that row, or map your header to the Front column."
      )
    ).toBeInTheDocument()
    const helpLink = screen.getByTestId("flashcards-import-error-help-0")
    fireEvent.click(helpLink)
    expect(screen.getByTestId("flashcards-import-help-columns")).toBeInTheDocument()
    expect(messageSpies.warning).toHaveBeenCalledWith(
      "Imported 2 cards, skipped 1 rows (1 errors)."
    )
  }, 15000)

  it("matches baseline snapshot for import result state", async () => {
    const mutateAsync = vi.fn().mockResolvedValue({
      imported: 2,
      items: [
        { uuid: "snap-u1", deck_id: 1 },
        { uuid: "snap-u2", deck_id: 1 }
      ],
      errors: [{ line: 9, error: "Missing required field: Front" }]
    })
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value: "Deck\tFront\tBack\nBiology\tQuestion\tAnswer"
      }
    })
    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    expect(await screen.findByTestId("flashcards-import-last-result")).toMatchSnapshot()
    expect(screen.getByTestId("flashcards-transfer-summary-formats")).toMatchSnapshot()
    expect(screen.getByTestId("flashcards-transfer-summary-limits")).toMatchSnapshot()
  }, 15000)

  it("shows preflight warning when selected delimiter does not match sample content", async () => {
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value: "Deck,Front,Back\nBiology,Question,Answer"
      }
    })

    const preflightWarning = screen.getByTestId("flashcards-import-preflight-warning")
    expect(preflightWarning).toBeInTheDocument()
    expect(preflightWarning).toHaveAttribute("data-ds-component", "Alert")
    expect(
      screen.getByText(
        "Selected delimiter (Tab) may be incorrect. This sample looks Comma-delimited."
      )
    ).toBeInTheDocument()
  })

  it("documents current invalid import failure preserving input and exiting loading", async () => {
    const invalidPayload = "invalid import payload"
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync: vi.fn().mockRejectedValue(new Error("Invalid import payload")),
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: { value: invalidPayload }
    })
    fireEvent.click(screen.getByRole("button", { name: /^import$/i }))

    await waitFor(() => {
      expect(messageSpies.error).toHaveBeenCalledWith("Invalid import payload")
    })
    expect(screen.getByRole("button", { name: /^import$/i })).toBeEnabled()
    expect(screen.getByDisplayValue(invalidPayload)).toBeInTheDocument()
  })

  it("requires confirmation before importing very large batches", async () => {
    const mutateAsync = vi.fn().mockResolvedValue({
      imported: 0,
      items: [],
      errors: []
    })
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    const rows = Array.from({ length: 301 }, (_, idx) => `Deck\tFront ${idx}\tBack ${idx}`).join("\n")

    render(<ImportExportTab />)
    await openImportTask()

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value: `Deck\tFront\tBack\n${rows}`
      }
    })
    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    expect(screen.getByText("Confirm large import")).toBeInTheDocument()
    expect(
      screen.getByText(
        "Large imports may take a moment to process. You'll have 30 seconds to undo after import completes."
      )
    ).toBeInTheDocument()
    expect(mutateAsync).not.toHaveBeenCalled()

    fireEvent.click(screen.getByTestId("flashcards-import-confirm-large"))

    await waitFor(() => {
      expect(mutateAsync).toHaveBeenCalledTimes(1)
    })
  })

  it("routes JSON/JSONL imports through the JSON upload mutation", async () => {
    const delimitedMutateAsync = vi.fn()
    const jsonMutateAsync = vi.fn().mockResolvedValue({
      imported: 1,
      items: [{ uuid: "json-u1", deck_id: 1 }],
      errors: []
    })
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync: delimitedMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useImportFlashcardsJsonMutation).mockReturnValue({
      mutateAsync: jsonMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("JSON / JSONL"))

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value:
          '[{"deck":"Biology","front":"Question","back":"Answer","tags":["tag-1"]}]'
      }
    })
    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    await waitFor(() => {
      expect(jsonMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(jsonMutateAsync).toHaveBeenCalledWith({
      content:
        '[{"deck":"Biology","front":"Question","back":"Answer","tags":["tag-1"]}]',
      filename: "flashcards.json"
    })
    expect(delimitedMutateAsync).not.toHaveBeenCalled()
  })

  it("routes APKG imports through the APKG upload mutation", async () => {
    const delimitedMutateAsync = vi.fn()
    const jsonMutateAsync = vi.fn()
    const apkgMutateAsync = vi.fn().mockResolvedValue({
      imported: 2,
      items: [
        { uuid: "apkg-u1", deck_id: 1 },
        { uuid: "apkg-u2", deck_id: 1 }
      ],
      errors: []
    })

    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync: delimitedMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useImportFlashcardsJsonMutation).mockReturnValue({
      mutateAsync: jsonMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useImportFlashcardsApkgMutation).mockReturnValue({
      mutateAsync: apkgMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("APKG (Anki)"))

    const file = createApkgFile(4, "deck.apkg")
    fireEvent.change(screen.getByTestId("flashcards-import-apkg-input"), {
      target: { files: [file] }
    })

    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    await waitFor(() => {
      expect(apkgMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(apkgMutateAsync.mock.calls[0][0]).toMatchObject({
      filename: "deck.apkg"
    })
    expect(apkgMutateAsync.mock.calls[0][0].bytes).toBeInstanceOf(Uint8Array)
    expect(delimitedMutateAsync).not.toHaveBeenCalled()
    expect(jsonMutateAsync).not.toHaveBeenCalled()
  })

  it("previews structured q and a drafts and saves only selected cards", async () => {
    const previewMutateAsync = vi.fn().mockResolvedValue({
      detected_format: "qa_labels",
      skipped_blocks: 0,
      errors: [],
      drafts: [
        {
          front: "What is ATP?",
          back: "Primary energy currency.",
          line_start: 1,
          line_end: 2,
          tags: []
        },
        {
          front: "What is glycolysis?",
          back: "Cytosolic glucose breakdown.",
          line_start: 4,
          line_end: 5,
          tags: []
        }
      ]
    })
    const createBulkMutateAsync = vi.fn().mockResolvedValue({
      items: [{ uuid: "card-1", version: 1 }],
      count: 1,
      total: 1
    })
    vi.mocked(usePreviewStructuredQaImportMutation).mockReturnValue({
      mutateAsync: previewMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardsBulkMutation).mockReturnValue({
      mutateAsync: createBulkMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("Structured Q&A"))

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: { value: "Q: What is ATP?\nA: Primary energy currency." }
    })
    fireEvent.click(screen.getByTestId("flashcards-structured-preview-button"))

    await waitFor(() => {
      expect(screen.getByDisplayValue("What is ATP?")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("flashcards-structured-draft-selected-1"))
    fireEvent.click(screen.getByTestId("flashcards-structured-save-button"))

    await waitFor(() => {
      expect(createBulkMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(createBulkMutateAsync).toHaveBeenCalledWith([
      expect.objectContaining({
        deck_id: 999,
        front: "What is ATP?",
        back: "Primary energy currency.",
        model_type: "basic",
        is_cloze: false,
        reverse: false
      })
    ])
  })

  it("renders structured preview warnings with design-system alerts", async () => {
    const previewMutateAsync = vi.fn().mockResolvedValue({
      detected_format: "qa_labels",
      skipped_blocks: 1,
      errors: [{ line: 3, error: "Skipped unlabeled block" }],
      drafts: [
        {
          front: "What is ATP?",
          back: "Primary energy currency.",
          line_start: 1,
          line_end: 2,
          tags: []
        }
      ]
    })
    vi.mocked(usePreviewStructuredQaImportMutation).mockReturnValue({
      mutateAsync: previewMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("Structured Q&A"))

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: { value: "Q: What is ATP?\nA: Primary energy currency.\nNotes only." }
    })
    fireEvent.click(screen.getByTestId("flashcards-structured-preview-button"))

    const previewWarning = await screen.findByTestId(
      "flashcards-structured-preview-errors"
    )
    expect(previewWarning).toHaveAttribute("data-ds-component", "Alert")
    expect(previewWarning).toHaveTextContent("Preview warnings")
    expect(previewWarning).toHaveTextContent("Line 3")
    expect(previewWarning).toHaveTextContent("Skipped unlabeled block")
  })

  it("keeps selected invalid structured drafts in the editor when saving", async () => {
    const previewMutateAsync = vi.fn().mockResolvedValue({
      detected_format: "qa_labels",
      skipped_blocks: 0,
      errors: [],
      drafts: [
        {
          front: "What is ATP?",
          back: "Primary energy currency.",
          line_start: 1,
          line_end: 2,
          tags: []
        },
        {
          front: "What is glycolysis?",
          back: "Cytosolic glucose breakdown.",
          line_start: 4,
          line_end: 5,
          tags: []
        }
      ]
    })
    const createBulkMutateAsync = vi.fn().mockResolvedValue({
      items: [{ uuid: "card-1", version: 1 }],
      count: 1,
      total: 1
    })
    vi.mocked(usePreviewStructuredQaImportMutation).mockReturnValue({
      mutateAsync: previewMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardsBulkMutation).mockReturnValue({
      mutateAsync: createBulkMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useImportLimitsQuery).mockReturnValue({
      data: {
        max_field_length: 32
      }
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("Structured Q&A"))

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: { value: "Q: What is ATP?\nA: Primary energy currency." }
    })
    fireEvent.click(screen.getByTestId("flashcards-structured-preview-button"))

    await waitFor(() => {
      expect(screen.getByDisplayValue("What is ATP?")).toBeInTheDocument()
    })

    fireEvent.change(screen.getByDisplayValue("What is glycolysis?"), {
      target: { value: "What is glycolysis after repeated repetition?" }
    })
    fireEvent.click(screen.getByTestId("flashcards-structured-save-button"))

    await waitFor(() => {
      expect(createBulkMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(createBulkMutateAsync).toHaveBeenCalledWith([
      expect.objectContaining({
        front: "What is ATP?",
        back: "Primary energy currency."
      })
    ])
    expect(
      screen.getByDisplayValue("What is glycolysis after repeated repetition?")
    ).toBeInTheDocument()
    expect(messageSpies.warning).toHaveBeenCalled()
    expect(screen.getByTestId("flashcards-import-last-result")).toHaveTextContent(
      "Last import: 1 imported, 1 skipped"
    )
  })

  it("keeps structured drafts editable when bulk save returns zero created cards without details", async () => {
    const previewMutateAsync = vi.fn().mockResolvedValue({
      detected_format: "qa_labels",
      skipped_blocks: 0,
      errors: [],
      drafts: [
        {
          front: "What is ATP?",
          back: "Primary energy currency.",
          line_start: 1,
          line_end: 2,
          tags: []
        }
      ]
    })
    const createBulkMutateAsync = vi.fn().mockResolvedValue({
      items: [],
      count: 0,
      total: 0
    })
    vi.mocked(usePreviewStructuredQaImportMutation).mockReturnValue({
      mutateAsync: previewMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardsBulkMutation).mockReturnValue({
      mutateAsync: createBulkMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("Structured Q&A"))

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: { value: "Q: What is ATP?\nA: Primary energy currency." }
    })
    fireEvent.click(screen.getByTestId("flashcards-structured-preview-button"))

    await waitFor(() => {
      expect(screen.getByDisplayValue("What is ATP?")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("flashcards-structured-save-button"))

    await waitFor(() => {
      expect(createBulkMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(screen.getByDisplayValue("What is ATP?")).toBeInTheDocument()
    expect(screen.getByDisplayValue("Primary energy currency.")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-structured-draft-selected-0")).toBeChecked()
    expect(messageSpies.success).not.toHaveBeenCalledWith("Saved 0 structured cards.")
    expect(messageSpies.warning).toHaveBeenCalledWith(
      "No structured cards were saved. Details are unavailable."
    )
    expect(showUndoNotificationMock).not.toHaveBeenCalled()
    const result = screen.getByTestId("flashcards-import-last-result")
    expect(result).toHaveTextContent("No cards imported")
    expect(result).toHaveTextContent("Row-level details are unavailable")
    expect(screen.getByTestId("flashcards-transfer-summary-last-action")).toHaveTextContent(
      "Import Flashcards · No structured cards were saved. Details are unavailable."
    )
  })

  it("keeps structured drafts editable when zero created cards still have local errors", async () => {
    const previewMutateAsync = vi.fn().mockResolvedValue({
      detected_format: "qa_labels",
      skipped_blocks: 1,
      errors: [{ line: 9, error: "Skipped unlabeled block" }],
      drafts: [
        {
          front: "What is ATP?",
          back: "Energy.",
          line_start: 1,
          line_end: 2,
          tags: []
        },
        {
          front: "What is glycolysis after repeated repetition?",
          back: "Cytosolic glucose breakdown.",
          line_start: 4,
          line_end: 5,
          tags: []
        }
      ]
    })
    const createBulkMutateAsync = vi.fn().mockResolvedValue({
      items: [],
      count: 0,
      total: 0
    })
    vi.mocked(usePreviewStructuredQaImportMutation).mockReturnValue({
      mutateAsync: previewMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardsBulkMutation).mockReturnValue({
      mutateAsync: createBulkMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useImportLimitsQuery).mockReturnValue({
      data: {
        max_field_length: 16
      }
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("Structured Q&A"))

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: { value: "Q: What is ATP?\nA: Energy.\n\nNotes without labels" }
    })
    fireEvent.click(screen.getByTestId("flashcards-structured-preview-button"))

    await waitFor(() => {
      expect(screen.getByDisplayValue("What is ATP?")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByTestId("flashcards-structured-save-button"))

    await waitFor(() => {
      expect(createBulkMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(screen.getByDisplayValue("What is ATP?")).toBeInTheDocument()
    expect(screen.getByDisplayValue("Energy.")).toBeInTheDocument()
    expect(
      screen.getByDisplayValue("What is glycolysis after repeated repetition?")
    ).toBeInTheDocument()
    expect(screen.getByDisplayValue("Cytosolic glucose breakdown.")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-structured-draft-selected-0")).toBeChecked()
    expect(screen.getByTestId("flashcards-structured-draft-selected-1")).toBeChecked()
    expect(messageSpies.success).not.toHaveBeenCalledWith(
      "Saved 0 structured cards, skipped 2 drafts."
    )
    expect(messageSpies.warning).toHaveBeenCalledWith(
      "No structured cards were saved. Review 2 errors below and retry."
    )
    expect(showUndoNotificationMock).not.toHaveBeenCalled()
    const result = screen.getByTestId("flashcards-import-last-result")
    expect(result).toHaveTextContent("Import validation failed")
    expect(result).toHaveTextContent("Skipped unlabeled block")
    expect(result).toHaveTextContent("Field too long: Front (> 16 bytes)")
    expect(screen.getByTestId("flashcards-transfer-summary-last-action")).toHaveTextContent(
      "Import Flashcards · No structured cards were saved. Review 2 errors below and retry."
    )
  })

  it("allows clearing the structured target deck without auto-restoring the first deck", async () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [
        {
          id: 7,
          name: "Biology",
          description: null,
          deleted: false,
          client_id: "test",
          version: 1
        }
      ],
      isLoading: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("Structured Q&A"))

    const deckSelect = screen.getByTestId("flashcards-structured-target-deck")
    await waitFor(() => {
      expect(deckSelect).toHaveTextContent("Biology")
    })

    const clearControl =
      deckSelect.querySelector(".ant-select-clear") ??
      within(deckSelect).queryByLabelText(/clear/i)
    expect(clearControl).toBeTruthy()

    fireEvent.mouseDown(clearControl as Element)
    fireEvent.click(clearControl as Element)

    await waitFor(() => {
      expect(deckSelect).not.toHaveTextContent("Biology")
    })
  })

  it("requires confirmation before importing large APKG files", async () => {
    const apkgMutateAsync = vi.fn().mockResolvedValue({
      imported: 2,
      items: [
        { uuid: "apkg-large-u1", deck_id: 1 },
        { uuid: "apkg-large-u2", deck_id: 1 }
      ],
      errors: []
    })
    vi.mocked(useImportFlashcardsApkgMutation).mockReturnValue({
      mutateAsync: apkgMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("APKG (Anki)"))

    const largeFile = createApkgFile(6 * 1024 * 1024, "large.apkg")
    fireEvent.change(screen.getByTestId("flashcards-import-apkg-input"), {
      target: { files: [largeFile] }
    })

    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    expect(screen.getByText("Confirm large import")).toBeInTheDocument()
    expect(screen.getByText("Summary: file large.apkg, size 6291456 bytes, estimated 1536 cards.")).toBeInTheDocument()
    expect(apkgMutateAsync).not.toHaveBeenCalled()

    fireEvent.click(screen.getByTestId("flashcards-import-confirm-large"))

    await waitFor(() => {
      expect(apkgMutateAsync).toHaveBeenCalledTimes(1)
    })
  })

  it("imports small APKG files without confirmation", async () => {
    const apkgMutateAsync = vi.fn().mockResolvedValue({
      imported: 1,
      items: [{ uuid: "apkg-small-u1", deck_id: 1 }],
      errors: []
    })
    vi.mocked(useImportFlashcardsApkgMutation).mockReturnValue({
      mutateAsync: apkgMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("APKG (Anki)"))

    const smallFile = createApkgFile(4, "small.apkg")
    fireEvent.change(screen.getByTestId("flashcards-import-apkg-input"), {
      target: { files: [smallFile] }
    })

    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    await waitFor(() => {
      expect(apkgMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(screen.queryByText("Confirm large import")).not.toBeInTheDocument()
  })

  it("maps export options and normalized tag filters to preview and export params", async () => {
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [
        {
          id: 7,
          name: "Biology",
          description: null,
          deleted: false,
          client_id: "test",
          version: 1
        }
      ],
      isLoading: false
    } as any)
    vi.mocked(listFlashcards).mockResolvedValue({
      items: [],
      count: 0,
      total: 42
    } as any)
    vi.mocked(exportFlashcards).mockResolvedValue("Deck,Front,Back\nBiology,Q,A")

    render(<ImportExportTab />)
    await openExportTask()

    const deckSelect = screen.getByTestId("flashcards-export-deck")
    fireEvent.mouseDown(deckSelect.querySelector(".ant-select-selector") ?? deckSelect)
    const biologyOptions = screen.getAllByText("Biology")
    fireEvent.click(biologyOptions[biologyOptions.length - 1])

    fireEvent.change(screen.getByTestId("flashcards-export-tag"), {
      target: { value: "Chapter-1" }
    })
    fireEvent.change(screen.getByTestId("flashcards-export-query"), {
      target: { value: "mitosis" }
    })
    fireEvent.click(screen.getByTestId("flashcards-export-include-reverse"))

    const delimiterSelect = screen.getByTestId("flashcards-export-delimiter")
    fireEvent.mouseDown(
      delimiterSelect.querySelector(".ant-select-selector") ?? delimiterSelect
    )
    fireEvent.click(screen.getByText(", (Comma)"))

    fireEvent.click(screen.getByTestId("flashcards-export-include-header"))
    fireEvent.click(screen.getByTestId("flashcards-export-extended-header"))

    await waitFor(() => {
      expect(screen.getByTestId("flashcards-export-preview")).toHaveTextContent(
        "42 cards from Biology"
      )
    })
    expect(screen.getByTestId("flashcards-export-preview")).toHaveAttribute(
      "data-ds-component",
      "Alert"
    )
    let exportPreviewQuery: any
    await waitFor(() => {
      exportPreviewQuery = useQueryMock.mock.calls
        .map(([options]) => options as any)
        .findLast((options) => options.queryKey?.[0] === "flashcards:export-preview-count")
      expect(exportPreviewQuery?.queryKey?.[2]).toBe("chapter-1")
    })
    await exportPreviewQuery.queryFn()
    expect(listFlashcards).toHaveBeenCalledWith(
      expect.objectContaining({
        tag: "chapter-1"
      })
    )

    fireEvent.click(screen.getByTestId("flashcards-export-button"))

    await waitFor(() => {
      expect(exportFlashcards).toHaveBeenCalledTimes(1)
    })
    expect(exportFlashcards).toHaveBeenCalledWith(
      expect.objectContaining({
        deck_id: 7,
        tag: "chapter-1",
        q: "mitosis",
        format: "csv",
        include_reverse: true,
        delimiter: ",",
        include_header: true,
        extended_header: true,
        include_workspace_items: true
      })
    )
  })

  it("serializes object payloads before creating JSON export blobs", async () => {
    const jsonPayload = {
      cards: [
        {
          front: "Question",
          back: "Answer"
        }
      ]
    }
    vi.mocked(exportFlashcards).mockResolvedValue(jsonPayload as any)
    const createObjectURLMock = vi.fn((_blob: Blob | MediaSource) => "blob:mock")
    ;(URL as any).createObjectURL = createObjectURLMock

    render(<ImportExportTab />)
    await openExportTask()

    const formatSelect = screen.getByTestId("flashcards-export-format")
    fireEvent.mouseDown(formatSelect.querySelector(".ant-select-selector") ?? formatSelect)
    fireEvent.click(screen.getByText("JSON"))
    fireEvent.click(screen.getByTestId("flashcards-export-button"))

    await waitFor(() => {
      expect(createObjectURLMock).toHaveBeenCalledTimes(1)
    })
    const blob = createObjectURLMock.mock.calls[0][0] as Blob
    await expect(blob.text()).resolves.toBe(JSON.stringify(jsonPayload, null, 2))
  })

  it("renders transfer summary cards for formats, limits, and last action", () => {
    vi.mocked(useImportLimitsQuery).mockReturnValue({
      data: {
        max_lines: 500,
        max_line_length: 32768,
        max_field_length: 1048576
      }
    } as any)

    render(<ImportExportTab />)

    expect(screen.queryByText("Transfer summary")).not.toBeInTheDocument()
    expect(screen.getByText("Import/export summary")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-transfer-summary")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-transfer-summary-formats")).toHaveTextContent(
      "Import: CSV, TSV, JSON, JSONL, Structured Q&A, APKG · Export: TSV, CSV, JSON, APKG"
    )
    const limits = screen.getByTestId("flashcards-transfer-summary-limits")
    expect(limits).toHaveTextContent(`${(500).toLocaleString()} lines`)
    expect(limits).toHaveTextContent(`${(32768).toLocaleString()} bytes per line`)
    expect(limits).toHaveTextContent(`${(1048576).toLocaleString()} bytes per field`)
    expect(limits).not.toHaveTextContent(
      /\{\{(?:cards|bytes|lines|lineBytes|fieldBytes|maxLines|maxLineBytes|maxFieldBytes)\}\}/
    )
    expect(screen.getByTestId("flashcards-transfer-summary-last-action")).toHaveTextContent(
      "No import/export actions yet in this session."
    )
  })

  it("falls back to concrete import limit copy when a translation leaves placeholders unresolved", () => {
    translationOverrides.set(
      "option:flashcards.transferSummaryLimitsValue",
      "{{maxLines}} lines / {{maxLineBytes}} bytes per line / {{maxFieldBytes}} bytes per field"
    )
    vi.mocked(useImportLimitsQuery).mockReturnValue({
      data: {
        max_lines: 500,
        max_line_length: 32768,
        max_field_length: 1048576
      }
    } as any)

    render(<ImportExportTab />)

    const limits = screen.getByTestId("flashcards-transfer-summary-limits")
    expect(limits).toHaveTextContent("500 lines / 32,768 bytes per line / 1,048,576 bytes per field")
    expect(limits).not.toHaveTextContent("{{maxLines}}")
    expect(limits).not.toHaveTextContent("{{maxLineBytes}}")
    expect(limits).not.toHaveTextContent("{{maxFieldBytes}}")
  })

  it("keeps invalid import payloads editable and shows retryable validation recovery", async () => {
    const mutateAsync = vi.fn().mockRejectedValue(
      new Error("Missing required field: Back on line 2")
    )
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const invalidPayload = "Deck\tFront\tBack\nBiology\tQuestion\t"
    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value: invalidPayload
      }
    })
    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    const recoveryAlert = await screen.findByTestId("flashcards-import-last-result")
    expect(recoveryAlert).toHaveAttribute("data-ds-component", "Alert")
    expect(recoveryAlert).toHaveTextContent("Import validation failed")
    expect(recoveryAlert).toHaveTextContent("Missing required field: Back on line 2")
    expect(recoveryAlert).toHaveTextContent("No cards were created.")
    expect(recoveryAlert).toHaveTextContent(
      "Your pasted content is still below. Fix the highlighted issue and import again."
    )
    expect(screen.getByTestId("flashcards-import-textarea")).toHaveValue(invalidPayload)
    expect(screen.getByTestId("flashcards-import-button")).toBeEnabled()
    expect(screen.getByTestId("flashcards-import-button")).not.toHaveClass("ant-btn-loading")
    expect(messageSpies.error).toHaveBeenCalledWith(
      "Missing required field: Back on line 2"
    )
  })

  it.each([400, 422])(
    "classifies HTTP %i import rejection as validation",
    async (status) => {
      const error = Object.assign(
        new Error("Missing required field: Back on line 2"),
        { status }
      )
      const mutateAsync = vi.fn().mockRejectedValue(error)
      vi.mocked(useImportFlashcardsMutation).mockReturnValue({
        mutateAsync,
        isPending: false
      } as any)

      render(<ImportExportTab />)
      await openImportTask()

      const invalidPayload = "Deck\tFront\tBack\nBiology\tQuestion\t"
      fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
        target: {
          value: invalidPayload
        }
      })
      fireEvent.click(screen.getByTestId("flashcards-import-button"))

      const recoveryAlert = await screen.findByTestId("flashcards-import-last-result")
      expect(recoveryAlert).toHaveTextContent("Import validation failed")
      expect(recoveryAlert).toHaveTextContent(
        "Your pasted content is still below. Fix the highlighted issue and import again."
      )
      expect(recoveryAlert).not.toHaveTextContent(
        "Details are unavailable; check connection/API status and retry."
      )
      expect(screen.getByTestId("flashcards-import-textarea")).toHaveValue(invalidPayload)
    }
  )

  it.each([
    [401, "invalid API key"],
    [403, "invalid API key"],
    [500, "invalid response"]
  ])(
    "classifies HTTP %i import rejection as operational",
    async (status, errorText) => {
      const error = Object.assign(new Error(errorText), { status })
      const mutateAsync = vi.fn().mockRejectedValue(error)
      vi.mocked(useImportFlashcardsMutation).mockReturnValue({
        mutateAsync,
        isPending: false
      } as any)

      render(<ImportExportTab />)
      await openImportTask()

      const payload = "Deck\tFront\tBack\nBiology\tQuestion\tAnswer"
      fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
        target: {
          value: payload
        }
      })
      fireEvent.click(screen.getByTestId("flashcards-import-button"))

      const recoveryAlert = await screen.findByTestId("flashcards-import-last-result")
      expect(recoveryAlert).toHaveTextContent("Import failed")
      expect(recoveryAlert).toHaveTextContent(errorText)
      expect(recoveryAlert).toHaveTextContent(
        "Details are unavailable; check connection/API status and retry."
      )
      expect(recoveryAlert).not.toHaveTextContent(
        "Fix the highlighted issue and import again."
      )
      expect(screen.getByTestId("flashcards-import-textarea")).toHaveValue(payload)
    }
  )

  it("classifies status-less JSON endpoint request failures as operational", async () => {
    const error = new Error("Failed to fetch (POST /api/v1/flashcards/import/json)")
    const mutateAsync = vi.fn().mockRejectedValue(error)
    vi.mocked(useImportFlashcardsJsonMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    const payload = JSON.stringify([{ front: "Question", back: "Answer" }])
    const formatSelect = screen.getByTestId("flashcards-import-format")
    fireEvent.mouseDown(
      formatSelect.querySelector(".ant-select-selector") ?? formatSelect
    )
    fireEvent.click(screen.getByText("JSON / JSONL"))
    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value: payload
      }
    })
    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    const recoveryAlert = await screen.findByTestId("flashcards-import-last-result")
    expect(recoveryAlert).toHaveTextContent("Import failed")
    expect(recoveryAlert).toHaveTextContent(
      "Failed to fetch (POST /api/v1/flashcards/import/json)"
    )
    expect(recoveryAlert).toHaveTextContent(
      "Details are unavailable; check connection/API status and retry."
    )
    expect(recoveryAlert).not.toHaveTextContent("Import validation failed")
    expect(recoveryAlert).not.toHaveTextContent(
      "Fix the highlighted issue and import again."
    )
    expect(screen.getByTestId("flashcards-import-textarea")).toHaveValue(payload)
  })

  it("updates transfer summary after import actions", async () => {
    const mutateAsync = vi.fn().mockResolvedValue({
      imported: 3,
      items: [
        { uuid: "u1", deck_id: 1 },
        { uuid: "u2", deck_id: 1 },
        { uuid: "u3", deck_id: 1 }
      ],
      errors: []
    })
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)
    await openImportTask()

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value: "Deck\tFront\tBack\nBiology\tQuestion\tAnswer"
      }
    })
    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    await waitFor(() => {
      expect(screen.getByTestId("flashcards-transfer-summary-last-action")).toHaveTextContent(
        "Import Flashcards · Imported 3 cards."
      )
    })
  })


  describe("localized generated-card feedback", () => {
    const prepareGeneration = async (count: number) => {
      await configureTestTranslations(englishOptions)
      const drafts = Array.from({ length: count }, (_, index) => ({
        front: "Generated front " + index,
        back: "Generated back " + index,
        model_type: "basic"
      }))
      vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
        mutateAsync: vi.fn().mockResolvedValue({
          flashcards: [...drafts, { front: "", back: "Invalid draft" }],
          count: 99
        }),
        isPending: false
      } as unknown as ReturnType<typeof useGenerateFlashcardsMutation>)
    }

    const generate = async (count: number) => {
      render(<MemoryRouter><ImportExportTab /></MemoryRouter>)
      fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
        target: { value: "Rowan source facts" }
      })
      fireEvent.click(screen.getByTestId("flashcards-generate-button"))
      if (count > 0) await screen.findByDisplayValue("Generated front 0")
    }

    it.each([
      { count: 1, text: "Generated 1 card." },
      { count: 2, text: "Generated 2 cards." }
    ])("reports normalized draft count: $text", async ({ count, text }) => {
      await prepareGeneration(count)
      await generate(count)
      expect(messageSpies.success).toHaveBeenCalledWith(text)
      expect(screen.getByTestId("flashcards-transfer-summary-last-action"))
        .toHaveTextContent("Generate Flashcards · " + text)
    })

    it("keeps zero valid drafts as a warning rather than successful generation", async () => {
      await prepareGeneration(0)
      await generate(0)
      await waitFor(() => expect(screen.getByTestId("flashcards-transfer-summary-last-action"))
        .toHaveTextContent("No cards were generated. Try reducing card count, simplifying text, or adjusting provider/model."))
      expect(messageSpies.success).not.toHaveBeenCalled()
      expect(screen.queryByTestId("flashcards-generate-save-button")).not.toBeInTheDocument()
    })

    it.each([
      { count: 1, text: "Saved 1 generated card." },
      { count: 2, text: "Saved 2 generated cards." }
    ])("reports successful saved count: $text", async ({ count, text }) => {
      await prepareGeneration(count)
      const save = vi.fn().mockResolvedValue({})
      vi.mocked(useCreateFlashcardMutation).mockReturnValue({
        mutateAsync: save, isPending: false
      } as unknown as ReturnType<typeof useCreateFlashcardMutation>)
      await generate(count)
      fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))
      await waitFor(() => expect(messageSpies.success).toHaveBeenCalledWith(text))
      expect(screen.getByTestId("flashcards-transfer-summary-last-action"))
        .toHaveTextContent("Generate Flashcards · " + text)
      expect(save).toHaveBeenCalledTimes(count)
      expect(screen.queryByDisplayValue("Generated front 0")).not.toBeInTheDocument()
    })

    it.each([
      { created: 1, text: "Saved 1 card; 1 failed." },
      { created: 2, text: "Saved 2 cards; 1 failed." }
    ])("reports the actual partial saved count: $text", async ({ created, text }) => {
      await prepareGeneration(created + 1)
      const save = vi.fn().mockImplementation(async ({ front }: { front: string }) => {
        if (front === "Generated front " + created) throw new Error("save failed")
        return {}
      })
      vi.mocked(useCreateFlashcardMutation).mockReturnValue({
        mutateAsync: save, isPending: false
      } as unknown as ReturnType<typeof useCreateFlashcardMutation>)
      await generate(created + 1)
      fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))
      await waitFor(() => expect(messageSpies.warning).toHaveBeenCalledWith(text))
      expect(screen.getByTestId("flashcards-transfer-summary-last-action"))
        .toHaveTextContent("Generate Flashcards · " + text)
      expect(screen.getByDisplayValue("Generated front " + created)).toBeInTheDocument()
      expect(screen.queryByDisplayValue("Generated front 0")).not.toBeInTheDocument()
      expect(save).toHaveBeenCalledTimes(created + 1)
    })
  })

  it("supports generate preview, edit, and save flow", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        {
          front: "Generated front",
          back: "Generated back",
          tags: ["tag-1"],
          model_type: "basic",
          generation_type: "basic"
        }
      ],
      count: 1
    })
    const createCardMutateAsync = vi.fn().mockResolvedValue({})
    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "Photosynthesis notes..." }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-button"))

    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })

    const frontEditor = screen.getByDisplayValue("Generated front")
    fireEvent.change(frontEditor, {
      target: { value: "Edited front" }
    })

    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(createCardMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(createCardMutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        front: "Edited front",
        back: "Generated back",
        tags: ["tag-1"],
        model_type: "basic",
        is_cloze: false,
        reverse: false
      })
    )
    expect(createCardMutateAsync.mock.calls[0][0]).not.toHaveProperty("generation_type")
    await waitFor(() => {
      expect(screen.queryByDisplayValue("Edited front")).not.toBeInTheDocument()
    })
  })

  it("sends an advanced generation mix and labels true false previews", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        { front: "Basic 1", back: "Back 1", model_type: "basic", generation_type: "basic" },
        { front: "Basic 2", back: "Back 2", model_type: "basic", generation_type: "basic" },
        {
          front: "Reverse",
          back: "Reverse back",
          model_type: "basic_reverse",
          generation_type: "basic_reverse"
        },
        { front: "{{c1::Cloze}}", back: "Cloze back", model_type: "cloze", generation_type: "cloze" },
        {
          front: "True or false: Water boils at 100C.",
          back: "True.",
          model_type: "basic",
          generation_type: "true_false"
        }
      ],
      count: 5
    })
    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "Thermodynamics notes..." }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-advanced-toggle"))
    fireEvent.change(screen.getByTestId("flashcards-generate-plan-basic-count"), {
      target: { value: "2" }
    })
    fireEvent.change(screen.getByTestId("flashcards-generate-plan-basic-reverse-count"), {
      target: { value: "1" }
    })
    fireEvent.change(screen.getByTestId("flashcards-generate-plan-cloze-count"), {
      target: { value: "1" }
    })

    fireEvent.click(screen.getByTestId("flashcards-generate-button"))

    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(generateMutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        numCards: 5,
        cardPlan: [
          { card_type: "basic", count: 2 },
          { card_type: "basic_reverse", count: 1 },
          { card_type: "cloze", count: 1 },
          { card_type: "true_false", count: 1 }
        ]
      })
    )
    expect(generateMutateAsync.mock.calls[0][0]).not.toHaveProperty("cardType")
    await screen.findByDisplayValue("True or false: Water boils at 100C.")
    expect(screen.getAllByText("True/False").length).toBeGreaterThan(1)
  })

  it("updates advanced generation totals and disables invalid totals", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [],
      count: 0
    })
    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "A source paragraph for advanced totals." }
    })
    fireEvent.click(screen.getByRole("switch", { name: /advanced mix/i }))

    expect(screen.getByTestId("flashcards-generate-plan-total")).toHaveTextContent("10")
    expect(screen.getByTestId("flashcards-generate-button")).not.toBeDisabled()
    expect(screen.queryByText("Total must be 1-100 cards.")).not.toBeInTheDocument()

    for (const testId of [
      "flashcards-generate-plan-basic-count",
      "flashcards-generate-plan-basic-reverse-count",
      "flashcards-generate-plan-cloze-count",
      "flashcards-generate-plan-true-false-count"
    ]) {
      fireEvent.change(screen.getByTestId(testId), {
        target: { value: "0" }
      })
    }
    expect(screen.getByTestId("flashcards-generate-plan-total")).toHaveTextContent("0")
    expect(screen.getByText("Total must be 1-100 cards.")).toBeInTheDocument()
    expect(screen.getByRole("group", { name: /advanced mix/i })).toHaveAttribute("aria-invalid", "true")
    expect(screen.getByTestId("flashcards-generate-button")).toBeDisabled()

    fireEvent.change(screen.getByTestId("flashcards-generate-plan-basic-count"), {
      target: { value: "100" }
    })
    fireEvent.change(screen.getByTestId("flashcards-generate-plan-basic-reverse-count"), {
      target: { value: "1" }
    })
    expect(screen.getByTestId("flashcards-generate-plan-total")).toHaveTextContent("101")
    expect(screen.getByText("Total must be 1-100 cards.")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-generate-button")).toBeDisabled()
  })

  it("retains only failed generated drafts after partial save", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        { front: "Card A", back: "Back A", tags: ["a"], model_type: "basic" },
        { front: "Card B", back: "Back B", tags: ["b"], model_type: "basic" },
        { front: "Card C", back: "Back C", tags: ["c"], model_type: "basic" }
      ],
      count: 3
    })
    const createCardMutateAsync = vi
      .fn()
      .mockResolvedValueOnce({})
      .mockRejectedValueOnce(new Error("save failed"))
      .mockResolvedValueOnce({})

    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "Interleaved save case" }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-button"))

    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(screen.getByDisplayValue("Card A")).toBeInTheDocument()
    expect(screen.getByDisplayValue("Card B")).toBeInTheDocument()
    expect(screen.getByDisplayValue("Card C")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(createCardMutateAsync).toHaveBeenCalledTimes(3)
    })
    expect(messageSpies.warning).toHaveBeenCalledWith("Saved 2 cards; 1 failed.")

    await waitFor(() => {
      expect(screen.queryByDisplayValue("Card A")).not.toBeInTheDocument()
      expect(screen.getByDisplayValue("Card B")).toBeInTheDocument()
      expect(screen.queryByDisplayValue("Card C")).not.toBeInTheDocument()
    })
  })

  it("shows an inline retryable recovery state after partial generated-card saves", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        { front: "Card A", back: "Back A", tags: ["a"], model_type: "basic" },
        { front: "Card B", back: "Back B", tags: ["b"], model_type: "basic" },
        { front: "Card C", back: "Back C", tags: ["c"], model_type: "basic" }
      ],
      count: 3
    })
    const createCardMutateAsync = vi
      .fn()
      .mockResolvedValueOnce({})
      .mockRejectedValueOnce(new Error("save failed"))
      .mockResolvedValueOnce({})
      .mockResolvedValueOnce({})

    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "Interleaved retry case" }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-button"))

    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })

    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(createCardMutateAsync).toHaveBeenCalledTimes(3)
    })
    const status = screen.getByTestId("flashcards-generate-save-status")
    expect(status).toHaveTextContent("Saved 2 cards; 1 failed.")
    expect(status).toHaveTextContent(
      "Only failed drafts remain below. Review them, then retry saving."
    )
    expect(status).toHaveAttribute("data-ds-component", "Alert")
    expect(screen.getByTestId("flashcards-transfer-summary-last-action")).toHaveTextContent(
      "Generate Flashcards · Saved 2 cards; 1 failed."
    )
    expect(screen.getByDisplayValue("Card B")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("flashcards-generate-save-retry"))

    await waitFor(() => {
      expect(createCardMutateAsync).toHaveBeenCalledTimes(4)
    })
    await waitFor(() => {
      expect(screen.queryByDisplayValue("Card B")).not.toBeInTheDocument()
    })
  })

  it("keeps generated drafts when all generated-card saves fail", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        { front: "Fail A", back: "Back A", tags: ["a"], model_type: "basic" },
        { front: "Fail B", back: "Back B", tags: ["b"], model_type: "basic" }
      ],
      count: 2
    })
    const createCardMutateAsync = vi
      .fn()
      .mockRejectedValueOnce(new Error("save failed"))
      .mockRejectedValueOnce(new Error("save failed"))

    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "All fail case" }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-button"))

    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })

    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(createCardMutateAsync).toHaveBeenCalledTimes(2)
    })
    expect(messageSpies.error).toHaveBeenCalledWith("Failed to save generated cards.")

    expect(screen.getByDisplayValue("Fail A")).toBeInTheDocument()
    expect(screen.getByDisplayValue("Fail B")).toBeInTheDocument()
  })

  it("shows an inline retryable recovery state when all generated-card saves fail", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        { front: "Fail A", back: "Back A", tags: ["a"], model_type: "basic" },
        { front: "Fail B", back: "Back B", tags: ["b"], model_type: "basic" }
      ],
      count: 2
    })
    const createCardMutateAsync = vi
      .fn()
      .mockRejectedValueOnce(new Error("save failed"))
      .mockRejectedValueOnce(new Error("save failed"))

    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "All fail retry case" }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-button"))

    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })

    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(createCardMutateAsync).toHaveBeenCalledTimes(2)
    })
    const status = screen.getByTestId("flashcards-generate-save-status")
    expect(status).toHaveTextContent("Failed to save generated cards.")
    expect(status).toHaveTextContent(
      "All generated drafts are still available. Check the deck and draft content, then retry saving."
    )
    expect(screen.getByTestId("flashcards-transfer-summary-last-action")).toHaveTextContent(
      "Generate Flashcards · Failed to save generated cards."
    )
    expect(screen.getByTestId("flashcards-generate-save-retry")).toBeInTheDocument()
    expect(screen.getByDisplayValue("Fail A")).toBeInTheDocument()
    expect(screen.getByDisplayValue("Fail B")).toBeInTheDocument()
  })

  it("shows inline recovery when generated-card deck resolution fails", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        { front: "Needs deck", back: "Back", tags: ["deck"], model_type: "basic" }
      ],
      count: 1
    })
    const createCardMutateAsync = vi.fn()

    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "Deck validation case" }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-button"))

    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })
    fireEvent.change(screen.getByTestId("flashcards-generate-new-deck-name"), {
      target: { value: " " }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(screen.getByTestId("flashcards-generate-save-status")).toHaveTextContent(
        "Enter a deck name."
      )
    })
    expect(messageSpies.error).toHaveBeenCalledWith("Enter a deck name.")
    expect(createCardMutateAsync).not.toHaveBeenCalled()
    expect(screen.getByTestId("flashcards-transfer-summary-last-action")).toHaveTextContent(
      "Generate Flashcards · Enter a deck name."
    )
    expect(screen.getByDisplayValue("Needs deck")).toBeInTheDocument()
  })

  it("clears retryable generated-card save status when the remaining draft is removed", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        { front: "Saved draft", back: "Back A", tags: ["a"], model_type: "basic" },
        { front: "Remaining draft", back: "Back B", tags: ["b"], model_type: "basic" }
      ],
      count: 2
    })
    const createCardMutateAsync = vi
      .fn()
      .mockResolvedValueOnce({})
      .mockRejectedValueOnce(new Error("save failed"))

    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(<ImportExportTab />)

    fireEvent.change(screen.getByTestId("flashcards-generate-text"), {
      target: { value: "Remove retry case" }
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-button"))

    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(screen.getByTestId("flashcards-generate-save-status")).toHaveTextContent(
        "Saved 1 card; 1 failed."
      )
    })
    expect(screen.getByDisplayValue("Remaining draft")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Remove" }))

    await waitFor(() => {
      expect(screen.queryByDisplayValue("Remaining draft")).not.toBeInTheDocument()
      expect(screen.queryByTestId("flashcards-generate-save-status")).not.toBeInTheDocument()
      expect(screen.queryByTestId("flashcards-generate-save-retry")).not.toBeInTheDocument()
    })
  })

  it("attaches source attribution when launched from deep-link intent", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        {
          front: "Generated front",
          back: "Generated back",
          tags: ["tag-1"],
          model_type: "basic"
        }
      ],
      count: 1
    })
    const createCardMutateAsync = vi.fn().mockResolvedValue({})
    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(
      <ImportExportTab
        generateIntent={{
          text: "Cell respiration notes",
          sourceType: "media",
          sourceId: "55",
          sourceTitle: "Lecture 2"
        }}
      />
    )

    expect(screen.getByTestId("flashcards-generate-source-context")).toHaveTextContent(
      "Source context attached"
    )
    expect(screen.getByTestId("flashcards-generate-text")).toHaveValue(
      "Cell respiration notes"
    )

    fireEvent.click(screen.getByTestId("flashcards-generate-button"))
    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(createCardMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(createCardMutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        source_ref_type: "media",
        source_ref_id: "55"
      })
    )
  })

  it("preserves manual source attribution for selected-page generate handoffs", async () => {
    const generateMutateAsync = vi.fn().mockResolvedValue({
      flashcards: [
        {
          front: "Captured front",
          back: "Captured back",
          tags: ["page"],
          model_type: "basic"
        }
      ],
      count: 1
    })
    const createCardMutateAsync = vi.fn().mockResolvedValue({})
    vi.mocked(useGenerateFlashcardsMutation).mockReturnValue({
      mutateAsync: generateMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useCreateFlashcardMutation).mockReturnValue({
      mutateAsync: createCardMutateAsync,
      isPending: false
    } as any)

    render(
      <ImportExportTab
        generateIntent={{
          text: "Highlighted page passage",
          sourceType: "manual",
          sourceId: "https://example.test/source",
          sourceTitle: "Captured Page"
        }}
      />
    )

    expect(screen.getByTestId("flashcards-generate-source-context")).toHaveTextContent(
      "Captured Page"
    )

    fireEvent.click(screen.getByTestId("flashcards-generate-button"))
    await waitFor(() => {
      expect(generateMutateAsync).toHaveBeenCalledTimes(1)
    })
    fireEvent.click(screen.getByTestId("flashcards-generate-save-button"))

    await waitFor(() => {
      expect(createCardMutateAsync).toHaveBeenCalledTimes(1)
    })
    expect(createCardMutateAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        source_ref_type: "manual",
        source_ref_id: "https://example.test/source"
      })
    )
  })

  it("offers undo rollback for the latest import batch", async () => {
    const mutateAsync = vi.fn().mockResolvedValue({
      imported: 2,
      items: [
        { uuid: "undo-u1", deck_id: 1 },
        { uuid: "undo-u2", deck_id: 1 }
      ],
      errors: []
    })
    vi.mocked(useImportFlashcardsMutation).mockReturnValue({
      mutateAsync,
      isPending: false
    } as any)
    vi.mocked(getFlashcard)
      .mockResolvedValueOnce({ uuid: "undo-u1", version: 7 } as any)
      .mockResolvedValueOnce({ uuid: "undo-u2", version: 8 } as any)
    vi.mocked(deleteFlashcard).mockResolvedValue(undefined as any)

    render(<ImportExportTab />)
    await openImportTask()

    fireEvent.change(screen.getByTestId("flashcards-import-textarea"), {
      target: {
        value: "Deck\tFront\tBack\nBiology\tQuestion\tAnswer"
      }
    })
    fireEvent.click(screen.getByTestId("flashcards-import-button"))

    await waitFor(() => {
      expect(showUndoNotificationMock).toHaveBeenCalledTimes(1)
    })
    const undoConfig = showUndoNotificationMock.mock.calls[0][0]
    expect(undoConfig.duration).toBe(30)
    expect(String(undoConfig.description)).toContain("Undo within 30s")

    await undoConfig.onUndo()

    expect(getFlashcard).toHaveBeenCalledTimes(2)
    expect(deleteFlashcard).toHaveBeenCalledWith("undo-u1", 7)
    expect(deleteFlashcard).toHaveBeenCalledWith("undo-u2", 8)
    expect(invalidateQueriesMock).toHaveBeenCalled()
  })
})
