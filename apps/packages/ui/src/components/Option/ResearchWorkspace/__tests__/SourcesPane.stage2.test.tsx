import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { createStore } from "zustand/vanilla"
import type { WorkspaceSource } from "@/types/workspace"
import { SourcesPane } from "../SourcesPane"
import { DEFAULT_SOURCE_LIST_VIEW_STATE } from "../SourcesPane/source-list-view"
import { WORKSPACE_SOURCE_DRAG_TYPE } from "../drag-source"
vi.mock("../SourcesPane/VectorIndexAction", () => ({
  default: ({ source, scopeKey, onSubmit }: {
    source: WorkspaceSource; scopeKey: string; onSubmit: (command: object) => void
  }) => (
    <button onClick={() => onSubmit({ action: "recheck", generation: 2, offer_revision: "a".repeat(64) })}>
      {scopeKey} {source.title}
    </button>
  )
}))
const { mockResolveServicePromptScope } = vi.hoisted(() => ({
  mockResolveServicePromptScope: vi.fn()
}))

vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: mockResolveServicePromptScope,
  loadServicePromptSnapshot: async (_ids: unknown, options: { signal: AbortSignal }) => ({
    requestScope: await mockResolveServicePromptScope(),
    scopeSignal: options.signal,
    scopeInvalidatedSignal: new AbortController().signal,
    release: () => {}
  })
}))
const { mockScheduleWorkspaceUndoAction, mockUndoWorkspaceAction } = vi.hoisted(
  () => ({
    mockScheduleWorkspaceUndoAction: vi.fn(),
    mockUndoWorkspaceAction: vi.fn()
  })
)

const {
  mockAddMedia,
  mockGetWorkspaceSourcePreview,
  mockUpdateWorkspaceSourceReviewState
} = vi.hoisted(() => ({
  mockAddMedia: vi.fn(),
  mockGetWorkspaceSourcePreview: vi.fn(),
  mockUpdateWorkspaceSourceReviewState: vi.fn()
}))

const mockToggleSourceSelection = vi.fn()
const mockSelectAllSources = vi.fn()
const mockDeselectAllSources = vi.fn()
const mockSetSourceSearchQuery = vi.fn()
const mockOpenAddSourceModal = vi.fn()
const mockRemoveSource = vi.fn()
const mockRestoreSource = vi.fn()
const mockReorderSource = vi.fn()
const mockClearSourceFocusTarget = vi.fn()
const mockMergeSourceReviewUpdates = vi.fn()

const defaultSources: WorkspaceSource[] = [
  {
    id: "s1",
    mediaId: 1,
    title: "Source One",
    type: "pdf" as const,
    status: "ready" as const,
    addedAt: new Date("2026-02-18T00:00:00.000Z")
  },
  {
    id: "s2",
    mediaId: 2,
    title: "Source Two",
    type: "video" as const,
    status: "processing" as const,
    addedAt: new Date("2026-02-18T00:00:00.000Z")
  }
]

const workspaceStoreState = {
  workspaceId: "workspace-1",
  sources: [...defaultSources] as WorkspaceSource[],
  selectedSourceIds: [] as string[],
  sourceSearchQuery: "",
  sourceFocusTarget: null as { sourceId: string; token: number } | null,
  toggleSourceSelection: mockToggleSourceSelection,
  selectAllSources: mockSelectAllSources,
  deselectAllSources: mockDeselectAllSources,
  setSourceSearchQuery: mockSetSourceSearchQuery,
  clearSourceFocusTarget: mockClearSourceFocusTarget,
  openAddSourceModal: mockOpenAddSourceModal,
  addSource: vi.fn(),
  removeSource: mockRemoveSource,
  restoreSource: mockRestoreSource,
  reorderSource: mockReorderSource,
  mergeSourceReviewUpdates: mockMergeSourceReviewUpdates,
}
const fixtureWorkspaceStore = createStore(() => workspaceStoreState)

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            [key: string]: unknown
          },
      options?: Record<string, unknown>
    ) => {
      const interpolationValues = {
        ...(typeof defaultValueOrOptions === "object" ? defaultValueOrOptions : {}),
        ...(options || {})
      }
      const interpolate = (value: string) =>
        value.replace(/\{\{(\w+)\}\}/g, (_match, key) =>
          interpolationValues[key] !== undefined
            ? String(interpolationValues[key])
            : `{{${key}}}`
        )
      if (typeof defaultValueOrOptions === "string") {
        return interpolate(defaultValueOrOptions)
      }
      if (defaultValueOrOptions?.defaultValue) {
        return interpolate(defaultValueOrOptions.defaultValue)
      }
      return _key
    }
  })
}))

vi.mock("@/store/workspace", () => ({
  useWorkspaceStore: Object.assign((
    selector: (state: typeof workspaceStoreState) => unknown
  ) => selector(workspaceStoreState), {
    getState: () => fixtureWorkspaceStore.getState(),
    subscribe: (listener: Parameters<typeof fixtureWorkspaceStore.subscribe>[0]) =>
      fixtureWorkspaceStore.subscribe(listener)
  })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    addMedia: mockAddMedia,
    getWorkspaceSourcePreview: mockGetWorkspaceSourcePreview,
    updateWorkspaceSourceReviewState: mockUpdateWorkspaceSourceReviewState
  }
}))

vi.mock("../SourcesPane/AddSourceModal", () => ({
  AddSourceModal: () => <div data-testid="add-source-modal" />
}))

vi.mock("../undo-manager", () => ({
  WORKSPACE_UNDO_WINDOW_MS: 10000,
  scheduleWorkspaceUndoAction: mockScheduleWorkspaceUndoAction,
  undoWorkspaceAction: mockUndoWorkspaceAction
}))

describe("SourcesPane Stage 2 source highlighting", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    window.localStorage.clear()
    mockResolveServicePromptScope.mockResolvedValue({
      config: { serverUrl: "https://workspace.test", authMode: "multi-user", authSource: "manual" },
      scopeKey: "workspace-owner-7", userId: 7, clientPrincipalVerified: true
    })
    mockGetWorkspaceSourcePreview.mockResolvedValue({
      workspace_id: "workspace-1",
      source_id: "s1",
      media_id: 1,
      title: "Source One",
      source_type: "pdf",
      url: null,
      state: "queryable",
      status_reason: "source_queryable",
      readiness: {
        metadata_ready: true,
        text_extracted: true,
        fts_ready: true,
        vector_ready: true,
        citation_ready: true,
        summary_ready: false,
        tool_accessible: true
      },
      content_available: true,
      preview_mode: "available",
      unavailable_reason: null,
      text_preview: "Default captured source preview text.",
      text_total_chars: 37,
      text_truncated: false,
      snippets: [],
      generated_at: "2026-05-25T00:00:00Z"
    })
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
    workspaceStoreState.sources = [...defaultSources]
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.sourceSearchQuery = ""
    workspaceStoreState.sourceFocusTarget = null

    mockSetSourceSearchQuery.mockImplementation((value: string) => {
      workspaceStoreState.sourceSearchQuery = value
    })
    mockClearSourceFocusTarget.mockImplementation(() => {
      workspaceStoreState.sourceFocusTarget = null
    })
    mockMergeSourceReviewUpdates.mockImplementation(
      (updates: Array<Partial<WorkspaceSource> & Pick<WorkspaceSource, "id">>) => {
        const updatesById = new Map(updates.map((update) => [update.id, update]))
        workspaceStoreState.sources = workspaceStoreState.sources.map((source) => ({
          ...source,
          ...(updatesById.get(source.id) || {})
        }))
      }
    )
    mockReorderSource.mockImplementation((sourceId: string, targetIndex: number) => {
      const currentIndex = workspaceStoreState.sources.findIndex((source) => source.id === sourceId)
      if (currentIndex < 0) return
      const next = [...workspaceStoreState.sources]
      const [moved] = next.splice(currentIndex, 1)
      next.splice(targetIndex, 0, moved)
      workspaceStoreState.sources = next
    })
  })

  it("opens the upload workflow from the primary source intake action", () => {
    render(<SourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Add sources" }))

    expect(mockOpenAddSourceModal).toHaveBeenCalledWith("upload")
  })

  it("puts the source list after intake and opens individual actions from the source title", () => {
    render(<SourcesPane />)

    const add = screen.getByRole("button", { name: /add sources/i })
    const title = screen.getByRole("button", { name: "Source One" })
    const organizer = screen.getByRole("button", { name: "Organize sources" })
    expect(add.compareDocumentPosition(title) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(title.compareDocumentPosition(organizer) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(organizer).toHaveAttribute("aria-expanded", "false")
    expect(screen.queryByRole("textbox", { name: "Search sources" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Move source down" })).toBeNull()

    fireEvent.click(organizer)
    expect(screen.getByRole("textbox", { name: "Quick add URL" })).toBeVisible()
    expect(screen.getByRole("textbox", { name: "Search sources" })).toBeVisible()
    fireEvent.click(title)
    expect(screen.getByRole("button", { name: "Move source down" })).toBeEnabled()
  })

  it("opens a citation with its supplied excerpt once and clears the excerpt for manual previews", async () => {
    const opened = vi.fn()
    const request = { sourceId: "s1", excerpt: "The exact cited passage." }
    const { rerender } = render(<SourcesPane citationPreviewRequest={request} onCitationPreviewOpened={opened} />)

    expect(await screen.findByRole("dialog", { name: "Source preview and annotations" })).toBeInTheDocument()
    expect(screen.getByText(request.excerpt).tagName).toBe("BLOCKQUOTE")
    expect(opened).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    rerender(<SourcesPane citationPreviewRequest={request} onCitationPreviewOpened={opened} />)
    expect(opened).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole("button", { name: "Source Two" }))
    expect(screen.queryByText(request.excerpt)).toBeNull()
  })

  it("surfaces partial workspace context errors as a compact source warning", () => {
    render(<SourcesPane statusProjectionError="Jobs service unavailable" />)

    expect(
      screen.getByRole("button", { name: "Source status warning" })
    ).toBeInTheDocument()
  })

  it("adds a pasted URL through the organizer while the notebook is empty", async () => {
    workspaceStoreState.sources = []
    mockAddMedia.mockResolvedValue({ media_id: 43, title: "Field guide" })
    render(<SourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))
    const url = "https://example.com/field-guide"
    fireEvent.paste(screen.getByRole("textbox", { name: "Quick add URL" }), {
      clipboardData: { getData: () => url }
    })
    await waitFor(() => expect(workspaceStoreState.addSource).toHaveBeenCalledWith({
      mediaId: 43, title: "Field guide", type: "website", status: "processing", url
    }))
  })

  it("keeps advanced controls scrollable without replacing the source list region", () => {
    render(
      <SourcesPane
        sourceListViewState={{
          ...DEFAULT_SOURCE_LIST_VIEW_STATE,
          expanded: true
        }}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))
    expect(screen.getByTestId("workspace-sources-pane-root")).toHaveClass(
      "min-h-0",
      "overflow-hidden"
    )
    expect(screen.getByTestId("sources-management-controls")).toHaveClass(
      "shrink-0",
      "overflow-y-auto"
    )
    expect(screen.getByTestId("sources-list-region")).toHaveClass(
      "min-h-0",
      "overflow-y-auto"
    )
    expect(screen.getByText("2 source(s)")).toBeInTheDocument()
  })

  it("scrolls to and highlights a focused source target", () => {
    vi.useFakeTimers()
    const scrollSpy = vi.fn()
    const originalScrollIntoView = HTMLElement.prototype.scrollIntoView
    HTMLElement.prototype.scrollIntoView = scrollSpy

    try {
      workspaceStoreState.sourceFocusTarget = { sourceId: "s2", token: 1 }

      const { container } = render(<SourcesPane />)

      act(() => {
        vi.advanceTimersByTime(0)
      })

      expect(scrollSpy).toHaveBeenCalledTimes(1)
      expect(mockClearSourceFocusTarget).toHaveBeenCalledTimes(1)
      expect(
        container
          .querySelector('[data-source-id="s2"]')
          ?.getAttribute("data-highlighted")
      ).toBe("true")

      act(() => {
        vi.advanceTimersByTime(1800)
      })
    } finally {
      HTMLElement.prototype.scrollIntoView = originalScrollIntoView
      vi.useRealTimers()
    }
  })

  it("clears active source search when focused source is filtered out", () => {
    workspaceStoreState.sourceSearchQuery = "no-match"
    workspaceStoreState.sourceFocusTarget = { sourceId: "s1", token: 2 }

    render(<SourcesPane />)

    expect(mockSetSourceSearchQuery).toHaveBeenCalledWith("")
  })

  it("marks source rows as draggable and sets workspace drag payload", () => {
    render(<SourcesPane />)

    const sourceRow = screen
      .getByText("Source One")
      .closest('[data-source-id="s1"]') as HTMLElement
    expect(sourceRow).toBeTruthy()
    expect(sourceRow).toHaveAttribute("draggable", "true")

    const setData = vi.fn()
    fireEvent.dragStart(sourceRow, {
      dataTransfer: {
        effectAllowed: "",
        setData
      }
    })

    expect(setData).toHaveBeenCalledWith(
      WORKSPACE_SOURCE_DRAG_TYPE,
      expect.stringContaining('"sourceId":"s1"')
    )
    expect(setData).toHaveBeenCalledWith("text/plain", "Source One")
  })

  it("reorders sources by drag-and-drop within the source list", () => {
    workspaceStoreState.sources = [
      {
        ...defaultSources[0],
        status: "ready" as const
      },
      {
        ...defaultSources[1],
        status: "ready" as const
      }
    ]

    render(<SourcesPane />)

    const firstRow = screen
      .getByText("Source One")
      .closest('[data-source-id="s1"]') as HTMLElement
    const secondRow = screen
      .getByText("Source Two")
      .closest('[data-source-id="s2"]') as HTMLElement

    fireEvent.dragStart(firstRow, {
      dataTransfer: {
        effectAllowed: "copyMove",
        setData: vi.fn()
      }
    })
    fireEvent.dragOver(secondRow, {
      dataTransfer: {
        dropEffect: "move"
      }
    })
    fireEvent.drop(secondRow, {
      dataTransfer: {
        dropEffect: "move"
      }
    })

    expect(mockReorderSource).toHaveBeenCalledWith("s1", 1)
  })

  it("applies touch-friendly hit areas for source selection controls", () => {
    render(<SourcesPane />)

    const checkboxHitArea = screen.getByTestId("source-checkbox-hitarea-s1")
    expect(checkboxHitArea.querySelector("label")?.className).toContain("[@media(hover:none)]:min-h-11")
    expect(checkboxHitArea.querySelector("label")?.className).toContain("[@media(hover:none)]:min-w-11")
  })

  it("keeps remove reachable by keyboard in the source preview", () => {
    render(<SourcesPane />)

    fireEvent.click(screen.getByTestId("preview-source-s1"))
    const removeButton = screen.getByRole("button", { name: "Remove" })
    removeButton.focus()
    expect(removeButton).toHaveFocus()
  })

  it("provides keyboard-accessible reorder buttons", () => {
    render(<SourcesPane />)
    fireEvent.click(screen.getByTestId("preview-source-s1"))

    const moveUp = screen.getByTestId("move-source-up-s1")
    const moveDown = screen.getByTestId("move-source-down-s1")
    expect(moveUp).toBeDisabled()
    expect(moveDown).toBeEnabled()

    fireEvent.click(moveDown)
    expect(mockReorderSource).toHaveBeenCalledWith("s1", 1)
  })

  it("offers keyboard users a confirmation path before remove", async () => {
    render(<SourcesPane />)
    fireEvent.click(screen.getByTestId("preview-source-s1"))

    const removeButton = screen.getByTestId("remove-source-s1")
    fireEvent.keyDown(removeButton, { key: "Enter" })

    expect(await screen.findByText("Remove source?")).toBeInTheDocument()
    expect(mockRemoveSource).not.toHaveBeenCalled()

    const confirmButton = screen
      .getAllByRole("button", { name: "Remove" })
      .find((button) => button.className.includes("ant-btn-primary"))
    expect(confirmButton).toBeTruthy()
    if (confirmButton) {
      fireEvent.click(confirmButton)
    }

    await waitFor(() => {
      expect(mockRemoveSource).toHaveBeenCalledWith("s1")
    })
  })

  it("keeps keyboard focus order logical within each source row", () => {
    render(<SourcesPane />)

    const checkbox = screen
      .getByTestId("source-checkbox-hitarea-s1")
      .querySelector("input[type='checkbox']") as HTMLInputElement | null
    const title = screen.getByRole("button", { name: "Source One" })
    expect(checkbox).toBeTruthy()
    expect(title.compareDocumentPosition(checkbox!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    checkbox?.focus()
    expect(checkbox).toHaveFocus()
  })

  it("shows processing status and disables selection for non-ready sources", () => {
    render(<SourcesPane />)

    expect(screen.getAllByText("Processing").length).toBeGreaterThan(0)

    const processingHitArea = screen.getByTestId("source-checkbox-hitarea-s2")
    const checkboxInput = processingHitArea.querySelector(
      "input[type='checkbox']"
    ) as HTMLInputElement | null
    expect(checkboxInput).toBeTruthy()
    expect(checkboxInput?.disabled).toBe(true)
  })

  it("allows selection for text-search-ready partially queryable sources", () => {
    workspaceStoreState.sources = [
      {
        ...defaultSources[1],
        id: "s-partial",
        mediaId: 22,
        title: "Partial Text Source",
        type: "text" as const,
        status: "processing" as const,
        statusMessage: "Text search is available while vector indexing continues.",
        readiness: {
          metadata_ready: true,
          text_extracted: true,
          fts_ready: true,
          vector_ready: false,
          citation_ready: false,
          summary_ready: false,
          tool_accessible: true
        },
        statusDetails: {
          lifecycleState: "partially_queryable",
          statusReason: "vector_index_pending",
          progressPercent: 75,
          progressMessage: "Text search is available while vector indexing continues."
        }
      }
    ]

    render(<SourcesPane />)

    expect(
      screen.queryByText("Text search is available while vector indexing continues.")
    ).not.toBeInTheDocument()
    expect(screen.getByText("Text searchable")).toBeInTheDocument()
    const partialHitArea = screen.getByTestId("source-checkbox-hitarea-s-partial")
    const checkboxInput = partialHitArea.querySelector(
      "input[type='checkbox']"
    ) as HTMLInputElement | null
    expect(checkboxInput).toBeTruthy()
    expect(checkboxInput?.disabled).toBe(false)

    fireEvent.click(checkboxInput as HTMLInputElement)
    expect(mockToggleSourceSelection).toHaveBeenCalledWith("s-partial")
    fireEvent.click(screen.getByRole("button", { name: "View source status details for Partial Text Source" }))
    expect(screen.getByRole("dialog")).not.toHaveTextContent(/75%|indexing continues/)
  })

  it("never describes inactive extraction as ready or running", () => {
    workspaceStoreState.sources = [{
      ...defaultSources[1],
      statusDetails: {
        lifecycleState: "extracting", statusReason: "extraction_pending", job: null,
        vectorIndex: { activity: "idle", availability: "not_configured", reason: "not_configured" }
      }
    }]
    render(<SourcesPane />)
    expect(screen.getByRole("checkbox")).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "View source status details for Source Two" }))
    expect(screen.getByRole("dialog")).toHaveTextContent("Text unavailable")
    expect(screen.getByRole("dialog")).not.toHaveTextContent(/ready|wait for extraction|processing/i)
  })

  it("marks an idle source without text as a warning, not a success", () => {
    workspaceStoreState.sources = [{
      ...defaultSources[1],
      statusDetails: { lifecycleState: "extracting", statusReason: "extraction_pending", job: null }
    }]
    render(<SourcesPane />)
    const badge = screen.getByText("Not ready")
    expect(badge).toHaveClass("text-warning")
    expect(badge).not.toHaveClass("text-success")
  })

  it.each([true, false])("explains the missing index action only without a verified account (%s)", unverified => {
    workspaceStoreState.sources = [{
      ...defaultSources[0],
      statusDetails: {
        lifecycleState: "queryable",
        vectorIndex: { activity: "idle", availability: "needs_indexing", reason: "vector_needs_indexing" }
      }
    }]
    render(<SourcesPane vectorAccountUnverified={unverified} />)
    fireEvent.click(screen.getByRole("button", { name: "View source status details for Source One" }))
    expect(screen.queryAllByText(/could not verify your account/)).toHaveLength(unverified ? 1 : 0)
  })

  it("binds the current source in details only for a live owned projection", () => {
    const source: WorkspaceSource = {
      ...defaultSources[0],
      statusDetails: {
        lifecycleState: "queryable",
        vectorIndex: { activity: "idle", availability: "ready", reason: "verified" }
      }
    }
    workspaceStoreState.sources = [source]
    const submit = vi.fn()
    const vectorCommands = { scopeKey: "owned", isCurrent: vi.fn(() => true), submit, cancel: vi.fn() }
    const view = render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "View source status details for Source One" }))
    expect(screen.queryByText("owned Source One")).toBeNull()
    view.rerender(<SourcesPane vectorCommands={vectorCommands} />)
    fireEvent.click(screen.getByRole("button", { name: "owned Source One" }))
    expect(submit).toHaveBeenCalledWith(source, { action: "recheck", generation: 2, offer_revision: "a".repeat(64) })
    vectorCommands.isCurrent.mockReturnValue(false)
    view.rerender(<SourcesPane vectorCommands={vectorCommands} />)
    expect(screen.queryByText("owned Source One")).toBeNull()
  })

  it("reports failed vector activity without disabling usable text", () => {
    workspaceStoreState.sources = [{
      ...defaultSources[0],
      readiness: {
        metadata_ready: true, text_extracted: true, fts_ready: true, vector_ready: false,
        citation_ready: true, summary_ready: false, tool_accessible: true
      },
      statusDetails: {
        lifecycleState: "partially_queryable",
        vectorIndex: { activity: "failed", availability: "needs_indexing", reason: "index_failed" }
      }
    }]
    render(<SourcesPane />)
    expect(screen.getByRole("checkbox")).toBeEnabled()
    fireEvent.click(screen.getByRole("button", { name: "View source status details for Source One" }))
    expect(screen.getByRole("dialog")).toHaveTextContent("Vector search")
    expect(screen.getByRole("dialog")).toHaveTextContent("Failed")
    expect(screen.queryByRole("button", { name: /index for vector search|retry/i })).toBeNull()
  })

  it("surfaces backend processing detail text when available", () => {
    workspaceStoreState.sources = [
      defaultSources[0],
      {
        ...defaultSources[1],
        status: "processing" as const,
        statusMessage: "Processing... chunks extracted: 45/120"
      }
    ]

    render(<SourcesPane />)

    expect(
      screen.getByText("Processing... chunks extracted: 45/120")
    ).toBeInTheDocument()
  })

  it("opens a compact source status drilldown for processing diagnostics", () => {
    workspaceStoreState.sources = [
      {
        ...defaultSources[1],
        status: "processing" as const,
        statusMessage: "Indexing chunks 45/120",
        reviewState: "reviewed" as const,
        reviewedAt: new Date("2026-05-23T12:02:00.000Z"),
        reviewedByUserId: "reviewer-17",
        readiness: {
          metadata_ready: true,
          text_extracted: true,
          fts_ready: true,
          vector_ready: false,
          citation_ready: false,
          summary_ready: false,
          tool_accessible: true
        },
        statusDetails: {
          lifecycleState: "indexing",
          statusReason: "job_indexing",
          sourceOfTruth: "workspace-status-projection",
          updatedAt: new Date("2026-05-23T12:01:00.000Z"),
          stale: false,
          retryEligible: false,
          progressPercent: 38,
          progressMessage: "Indexing chunks 45/120",
          job: {
            id: 44,
            uuid: "job-index-44",
            status: "running",
            jobType: "workspace_source_index",
            progressPercent: 38,
            progressMessage: "Indexing chunks 45/120",
            errorMessage: null
          }
        }
      } as WorkspaceSource
    ]

    render(<SourcesPane />)

    fireEvent.click(
      screen.getByRole("button", {
        name: "View source status details for Source Two"
      })
    )

    const dialog = screen.getByRole("dialog", {
      name: "Source status details"
    })
    expect(dialog).toHaveTextContent("Source Two")
    expect(dialog).toHaveTextContent("Lifecycle")
    expect(dialog).toHaveTextContent("Indexing")
    expect(dialog).toHaveTextContent("Status reason")
    expect(dialog).toHaveTextContent("job_indexing")
    expect(dialog).toHaveTextContent("Source of truth")
    expect(dialog).toHaveTextContent("Server workspace status projection")
    expect(dialog).toHaveTextContent("Last refresh")
    expect(dialog).toHaveTextContent("Review")
    expect(dialog).toHaveTextContent("Reviewed")
    expect(dialog).toHaveTextContent("Reviewer: reviewer-17")
    expect(dialog).toHaveTextContent(
      new Date("2026-05-23T12:02:00.000Z").toLocaleDateString()
    )
    expect(dialog).toHaveTextContent("Progress")
    expect(dialog).toHaveTextContent("38%")
    expect(dialog).toHaveTextContent("Retry eligibility")
    expect(dialog).toHaveTextContent("Retry not available while processing")
    expect(dialog).toHaveTextContent("Stale state")
    expect(dialog).toHaveTextContent("Fresh status")
    expect(dialog).toHaveTextContent("Media ID")
    expect(dialog).toHaveTextContent("2")
    expect(dialog).toHaveTextContent("Source ID")
    expect(dialog).toHaveTextContent("s2")
    expect(dialog).toHaveTextContent("Next action")
    expect(dialog).toHaveTextContent("Wait for indexing to finish")
    expect(dialog).not.toHaveTextContent("workspace-playground")
  })

  it("surfaces source metadata preview when metadata is available", () => {
    workspaceStoreState.sources = [
      {
        ...defaultSources[0],
        fileSize: 2 * 1024 * 1024,
        duration: 125,
        pageCount: 10
      }
    ]

    render(<SourcesPane />)
    fireEvent.click(screen.getByTestId("preview-source-s1"))

    expect(screen.getByText("2 MB • 2m 5s")).toBeInTheDocument()
  })

  it("renders source thumbnail previews when thumbnail metadata is available", () => {
    workspaceStoreState.sources = [
      {
        ...defaultSources[0],
        thumbnailUrl: "https://example.com/thumb.jpg"
      }
    ]

    render(<SourcesPane />)

    const thumbnail = screen.getByTestId("source-thumbnail-s1")
    expect(thumbnail).toBeInTheDocument()
    expect(thumbnail).toHaveAttribute("src", "https://example.com/thumb.jpg")
  })

  it("prefers API-origin created date metadata when available", () => {
    workspaceStoreState.sources = [
      {
        ...defaultSources[0],
        sourceCreatedAt: new Date("2025-01-01T00:00:00.000Z")
      }
    ]

    render(<SourcesPane />)
    fireEvent.click(screen.getByTestId("preview-source-s1"))

    expect(screen.getByText(/^Created /)).toBeInTheDocument()
    expect(screen.queryByText(/^Added /)).not.toBeInTheDocument()
  })

  it("supports source preview annotations create, edit, and delete with undo parity", async () => {
    render(<SourcesPane />)

    fireEvent.click(screen.getByTestId("preview-source-s1"))
    expect(
      await screen.findByText("Source preview and annotations")
    ).toBeInTheDocument()

    fireEvent.change(
      screen.getByPlaceholderText("Highlighted excerpt (optional)"),
      {
        target: { value: "Key highlighted excerpt" }
      }
    )
    fireEvent.change(screen.getByPlaceholderText("Annotation note"), {
      target: { value: "Initial annotation" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Add annotation" }))

    expect(await screen.findByText("Initial annotation")).toBeInTheDocument()
    expect(screen.getByText(/Key highlighted excerpt/)).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Edit" }))
    fireEvent.change(screen.getByPlaceholderText("Annotation note"), {
      target: { value: "Edited annotation" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Save annotation" }))

    expect(await screen.findByText("Edited annotation")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Delete" }))
    await waitFor(() => {
      expect(screen.getByText("No local annotations yet.")).toBeInTheDocument()
    })

    expect(mockScheduleWorkspaceUndoAction).toHaveBeenCalledTimes(1)
    const scheduledConfig = mockScheduleWorkspaceUndoAction.mock.calls[0]?.[0] as
      | { undo: () => void }
      | undefined
    expect(scheduledConfig).toBeDefined()
    scheduledConfig?.undo()

    await waitFor(() => {
      expect(screen.getByText("Edited annotation")).toBeInTheDocument()
    })
  }, 10000)

  it("loads captured source content and evidence snippets in the source preview", async () => {
    mockGetWorkspaceSourcePreview.mockResolvedValueOnce({
      workspace_id: "workspace-1",
      source_id: "s1",
      media_id: 1,
      title: "Source One",
      source_type: "pdf",
      url: null,
      state: "queryable",
      status_reason: "source_queryable",
      readiness: {
        metadata_ready: true,
        text_extracted: true,
        fts_ready: true,
        vector_ready: true,
        citation_ready: true,
        summary_ready: false,
        tool_accessible: true
      },
      content_available: true,
      preview_mode: "available",
      unavailable_reason: null,
      text_preview: "Captured source text that the user can inspect.",
      text_total_chars: 2400,
      text_truncated: true,
      snippets: [
        {
          id: "chunk-0",
          source_id: "s1",
          media_id: 1,
          kind: "chunk",
          text: "Chunk evidence used for citations.",
          start_char: 0,
          end_char: 34,
          chunk_index: 0,
          chunk_uuid: "chunk-0",
          chunk_type: "text"
        }
      ],
      generated_at: "2026-05-25T00:00:00Z"
    })

    render(<SourcesPane />)

    fireEvent.click(screen.getByTestId("preview-source-s1"))

    expect(await screen.findByText("Captured content")).toBeInTheDocument()
    expect(
      await screen.findByText("Captured source text that the user can inspect.")
    ).toBeInTheDocument()
    expect(
      screen.getByText("Captured source text that the user can inspect.")
    ).toBeInTheDocument()
    expect(screen.getByText("Evidence snippets")).toBeInTheDocument()
    expect(screen.getByText("Chunk evidence used for citations.")).toBeInTheDocument()
    expect(
      screen.getByText("Showing first 47 of 2,400 characters.")
    ).toBeInTheDocument()
    expect(mockGetWorkspaceSourcePreview).toHaveBeenCalledWith("workspace-1", "s1",
      { max_chars: 3000, chunk_limit: 3 },
      { signal: expect.any(AbortSignal), requestScope: {
        config: { serverUrl: "https://workspace.test", authMode: "multi-user", authSource: "manual" },
        scopeKey: "workspace-owner-7", userId: 7, clientPrincipalVerified: true
      } })
    expect(mockGetWorkspaceSourcePreview).toHaveBeenCalledWith(
      "workspace-1",
      "s1",
      {
        max_chars: 3000,
        chunk_limit: 3
      },
      expect.objectContaining({ requestScope: {
        config: { serverUrl: "https://workspace.test", authMode: "multi-user", authSource: "manual" },
        scopeKey: "workspace-owner-7", userId: 7, clientPrincipalVerified: true
      } })
    )
  })

  it("explains when captured content is pending instead of replacing inspection with annotations", async () => {
    mockGetWorkspaceSourcePreview.mockResolvedValueOnce({
      workspace_id: "workspace-1",
      source_id: "s2",
      media_id: 2,
      title: "Source Two",
      source_type: "video",
      url: null,
      state: "extracting",
      status_reason: "extraction_pending",
      readiness: {
        metadata_ready: true,
        text_extracted: false,
        fts_ready: false,
        vector_ready: false,
        citation_ready: false,
        summary_ready: false,
        tool_accessible: true
      },
      content_available: false,
      preview_mode: "pending",
      unavailable_reason: "extraction_pending",
      text_preview: null,
      text_total_chars: null,
      text_truncated: false,
      snippets: [],
      generated_at: "2026-05-25T00:00:00Z"
    })

    render(<SourcesPane />)

    fireEvent.click(screen.getByTestId("preview-source-s2"))

    expect(await screen.findByText("Captured content")).toBeInTheDocument()
    expect(
      await screen.findByText("Text extraction has not completed yet.")
    ).toBeInTheDocument()
    expect(
      screen.getByText("Text extraction has not completed yet.")
    ).toBeInTheDocument()
    expect(screen.getByText("Local highlights & annotations")).toBeInTheDocument()
    expect(
      screen.getByText("Saved in this browser for this workspace.")
    ).toBeInTheDocument()
  })

  it("shows source preview failure details and supports retry", async () => {
    mockGetWorkspaceSourcePreview
      .mockRejectedValueOnce(new Error("Preview endpoint returned 503"))
      .mockResolvedValueOnce({
        workspace_id: "workspace-1",
        source_id: "s1",
        media_id: 1,
        title: "Source One",
        source_type: "pdf",
        url: null,
        state: "queryable",
        status_reason: "source_queryable",
        readiness: {
          metadata_ready: true,
          text_extracted: true,
          fts_ready: true,
          vector_ready: true,
          citation_ready: true,
          summary_ready: false,
          tool_accessible: true
        },
        content_available: true,
        preview_mode: "available",
        unavailable_reason: null,
        text_preview: "Retry loaded captured text.",
        text_total_chars: 27,
        text_truncated: false,
        snippets: [],
        generated_at: "2026-05-25T00:00:00Z"
      })

    render(<SourcesPane />)

    fireEvent.click(screen.getByTestId("preview-source-s1"))

    expect(await screen.findByText("Source preview could not load.")).toBeInTheDocument()
    expect(screen.getByText("Preview endpoint returned 503")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Retry preview" }))

    expect(await screen.findByText("Retry loaded captured text.")).toBeInTheDocument()
    expect(mockGetWorkspaceSourcePreview).toHaveBeenCalledTimes(2)
  })

  it("persists source annotations across modal remounts", async () => {
    const { unmount } = render(<SourcesPane />)

    fireEvent.click(screen.getByTestId("preview-source-s1"))
    await screen.findByText("Source preview and annotations")
    fireEvent.change(screen.getByPlaceholderText("Annotation note"), {
      target: { value: "Persistent annotation" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Add annotation" }))
    expect(await screen.findByText("Persistent annotation")).toBeInTheDocument()

    unmount()
    render(<SourcesPane />)
    fireEvent.click(screen.getByTestId("preview-source-s1"))

    expect(await screen.findByText("Persistent annotation")).toBeInTheDocument()
  })

  it("shows selected-source action strip and previews single selected source", async () => {
    workspaceStoreState.selectedSourceIds = ["s1"]

    render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(screen.getByTestId("sources-selected-actions")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Preview selected" }))

    expect(
      await screen.findByText("Source preview and annotations")
    ).toBeInTheDocument()
    expect(
      screen.getByPlaceholderText("Highlighted excerpt (optional)")
    ).toBeInTheDocument()
  })

  it("renders review-state badges independently from processing status", () => {
    workspaceStoreState.sources = [
      { ...defaultSources[0], reviewState: "needs_review" },
      { ...defaultSources[1], reviewState: "unset" },
      {
        ...defaultSources[0],
        id: "s3",
        mediaId: 3,
        title: "Source Three",
        reviewState: "reviewed"
      }
    ]

    render(<SourcesPane />)

    expect(screen.getByText("Needs review")).toBeInTheDocument()
    expect(screen.getByText("Unreviewed")).toBeInTheDocument()
    expect(screen.getByText("Reviewed")).toBeInTheDocument()
  })

  it("marks one source as needing review from its row action", async () => {
    mockUpdateWorkspaceSourceReviewState.mockResolvedValue([
      {
        id: "s1",
        workspace_id: "workspace-1",
        media_id: 1,
        title: "Source One",
        source_type: "pdf",
        url: null,
        position: 0,
        selected: false,
        added_at: "2026-02-18T00:00:00.000Z",
        review_state: "needs_review",
        review_state_updated_at: "2026-02-19T00:00:00.000Z",
        reviewed_at: null,
        reviewed_by_user_id: null,
        version: 2
      }
    ])

    render(<SourcesPane />)
    fireEvent.click(screen.getByTestId("preview-source-s1"))
    fireEvent.click(screen.getByTestId("source-review-actions-s1"))
    fireEvent.click(await screen.findByText("Needs review"))

    await waitFor(() => {
      expect(mockUpdateWorkspaceSourceReviewState).toHaveBeenCalledWith(
        "workspace-1",
        ["s1"],
        "needs_review"
      )
    })
    expect(mockMergeSourceReviewUpdates).toHaveBeenCalledWith([
      expect.objectContaining({ id: "s1", reviewState: "needs_review" })
    ])
  })

  it("marks selected sources reviewed and merges the returned rows", async () => {
    workspaceStoreState.selectedSourceIds = ["s1"]
    mockUpdateWorkspaceSourceReviewState.mockResolvedValue([
      {
        id: "s1",
        workspace_id: "workspace-1",
        media_id: 1,
        title: "Source One",
        source_type: "pdf",
        url: null,
        position: 0,
        selected: true,
        added_at: "2026-02-18T00:00:00.000Z",
        review_state: "reviewed",
        review_state_updated_at: "2026-02-19T00:00:00.000Z",
        reviewed_at: "2026-02-19T00:00:00.000Z",
        reviewed_by_user_id: "reviewer-7",
        version: 2
      }
    ])

    render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))
    fireEvent.click(screen.getByRole("button", { name: "Mark reviewed" }))

    await waitFor(() => {
      expect(mockUpdateWorkspaceSourceReviewState).toHaveBeenCalledWith(
        "workspace-1",
        ["s1"],
        "reviewed"
      )
    })
    expect(mockMergeSourceReviewUpdates).toHaveBeenCalledWith([
      expect.objectContaining({ id: "s1", reviewState: "reviewed" })
    ])
    expect(workspaceStoreState.selectedSourceIds).toEqual(["s1"])
  })

  it("enables virtualized rendering when source volume crosses threshold", () => {
    workspaceStoreState.sources = Array.from({ length: 70 }, (_, index) => ({
      id: `source-${index + 1}`,
      mediaId: index + 1,
      title: `Source ${index + 1}`,
      type: "pdf" as const,
      status: "ready" as const,
      addedAt: new Date("2026-02-18T00:00:00.000Z")
    }))

    render(<SourcesPane />)

    expect(screen.getByTestId("sources-virtualized-list")).toBeInTheDocument()
  })

  it("focuses the source title when workspace search targets a row outside the virtual window", async () => {
    workspaceStoreState.sources = Array.from({ length: 100 }, (_, index) => ({
      ...defaultSources[0],
      id: `source-${index}`,
      title: `Source ${index}`
    }))
    workspaceStoreState.sourceFocusTarget = { sourceId: "source-89", token: 1 }

    render(<SourcesPane />)

    await waitFor(() => expect(screen.getByRole("button", { name: "Source 89" })).toHaveFocus())
    expect(screen.queryByRole("button", { name: "Source 0" })).toBeNull()
  })
})

it("capture and refresh are explicit actions while pinned previews request the exact Media version", async () => {
  vi.clearAllMocks()
  mockResolveServicePromptScope.mockResolvedValue({
    config: { serverUrl: "https://workspace.test", authMode: "multi-user", authSource: "manual" },
    scopeKey: "workspace-owner-7", userId: 7, clientPrincipalVerified: true
  })
  const capture = vi.fn()
  const pin = {
    clipId: "clip",
    requestedUrl: "https://example.org",
    capturedAt: "2026-10-07T00:00:00Z",
    contentSha256: "digest",
    refreshOf: null,
    mediaId: 1,
    versionNumber: 9,
    versionUuid: "version-nine"
  }
  workspaceStoreState.sources = [
    { ...defaultSources[0], url: pin.requestedUrl, webCapture: pin }
  ]
  mockGetWorkspaceSourcePreview.mockResolvedValue({
    workspace_id: "workspace-1",
    source_id: "s1",
    media_id: 1,
    document_version_number: 9,
    text_preview: "exact article",
    content_available: true,
    snippets: []
  })
  render(<SourcesPane onCaptureArticle={capture} />)
  expect(mockGetWorkspaceSourcePreview).not.toHaveBeenCalled()
  fireEvent.click(screen.getByTestId("preview-source-s1"))
  expect(
    screen.getByText(/Source snapshot: Media version 9/)
  ).toBeInTheDocument()
  await waitFor(() =>
    expect(mockGetWorkspaceSourcePreview).toHaveBeenCalledWith(
      "workspace-1",
      "s1",
      expect.objectContaining({ version_number: 9 }),
      expect.objectContaining({ requestScope: {
        config: { serverUrl: "https://workspace.test", authMode: "multi-user", authSource: "manual" },
        scopeKey: "workspace-owner-7", userId: 7, clientPrincipalVerified: true
      } })
    )
  )
  expect(await screen.findByText("exact article")).toBeInTheDocument()
  fireEvent.click(screen.getByRole("button", { name: "Refresh capture" }))
  expect(capture).toHaveBeenCalledWith(workspaceStoreState.sources[0])
})


it("refuses current preview when recovered capture evidence is unavailable", async () => {
  vi.clearAllMocks();
  workspaceStoreState.sources = [
    {
      ...defaultSources[0],
      status: "error",
      statusDetails: {
        statusReason: "capture_unavailable",
        retryEligible: false,
      },
    },
  ];
  render(<SourcesPane />);
  fireEvent.click(screen.getByTestId("preview-source-s1"));
  expect(
    (await screen.findByText("Exact capture version unavailable")).textContent,
  ).toBe("Exact capture version unavailable");
  expect(mockGetWorkspaceSourcePreview).not.toHaveBeenCalled();
});


it.each([
  ["internal Notes", "/notes?source_ref_id=canonical-note"],
  ["relative URL", "/article"],
  ["unsupported scheme", "ftp://example.org/article"],
  ["script URL", "javascript:alert(1)"],
])("hides Capture article for %s source URLs", (_label, url) => {
  workspaceStoreState.sources = [{ ...defaultSources[0], url }];
  render(<SourcesPane onCaptureArticle={vi.fn()} />);
  fireEvent.click(screen.getByTestId("preview-source-s1"))
  expect(screen.queryByRole("button", { name: "Capture article" })).toBeNull();
});

it.each(["http://example.org/article", "https://example.org/article"])(
  "retains explicit Capture article for %s",
  (url) => {
    const capture = vi.fn();
    workspaceStoreState.sources = [{ ...defaultSources[0], url }];
    render(<SourcesPane onCaptureArticle={capture} />);
    fireEvent.click(screen.getByTestId("preview-source-s1"))
    fireEvent.click(screen.getByRole("button", { name: "Capture article" }));
    expect(capture).toHaveBeenCalledWith(workspaceStoreState.sources[0]);
  },
);

it.each([
  ["/notes?source_ref_id=canonical-note", "https://example.org/article", true],
  ["https://example.org/article", "/notes?source_ref_id=canonical-note", false],
])(
  "uses requested capture target %s -> %s for refresh eligibility",
  (url, requestedUrl, eligible) => {
    const capture = vi.fn();
    const source: WorkspaceSource = {
      ...defaultSources[0],
      url,
      webCapture: {
        clipId: "clip",
        requestedUrl,
        capturedAt: "2026-10-07T00:00:00Z",
        contentSha256: "digest",
        refreshOf: null,
        mediaId: 1,
        versionNumber: 9,
        versionUuid: "version-nine",
      },
    };
    workspaceStoreState.sources = [source];
    render(<SourcesPane onCaptureArticle={capture} />);
    fireEvent.click(screen.getByTestId("preview-source-s1"))
    const action = screen.queryByRole("button", { name: "Refresh capture" });
    if (eligible) {
      expect(action).not.toBeNull();
      fireEvent.click(action!);
      expect(capture).toHaveBeenCalledWith(source);
    } else {
      expect(action).toBeNull();
    }
  },
);
