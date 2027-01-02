import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { createStore } from "zustand/vanilla"
import type { WorkspaceSourceSavedViewResponse } from "@/services/tldw/domains/workspace-api"
import { SourcesPane } from "../SourcesPane"
import {
  DEFAULT_SOURCE_LIST_VIEW_STATE,
  type SourceListViewState
} from "../SourcesPane/source-list-view"
import type { WorkspaceSource } from "@/types/workspace"
import type { SourceSavedViewsController } from "../SourcesPane/use-source-saved-views"
import type { SourceViewOverlayRequest } from "../SourcesPane/SourceViewControls"

const mockToggleSourceSelection = vi.fn()
const mockToggleSourceFolderSelection = vi.fn()
const mockSelectAllSources = vi.fn()
const mockDeselectAllSources = vi.fn()
const mockSetSelectedSourceIds = vi.fn()
const mockSetSourceSearchQuery = vi.fn()
const mockClearSourceFocusTarget = vi.fn()
const mockOpenAddSourceModal = vi.fn()
const mockAddSource = vi.fn()
const mockRemoveSource = vi.fn()
const mockRemoveSources = vi.fn()
const mockRestoreSource = vi.fn()
const mockReorderSource = vi.fn()
const mockSetActiveFolder = vi.fn()
const mockAssignSourceToFolders = vi.fn()
const mockGetEffectiveSelectedSources = vi.fn()

const defaultSources: WorkspaceSource[] = [
  {
    id: "s1",
    mediaId: 101,
    title: "Alpha PDF",
    type: "pdf",
    status: "ready",
    // The server always sends readiness; a partial source is selectable by it.
    readiness: {
      metadata_ready: true,
      text_extracted: true,
      fts_ready: true,
      vector_ready: false,
      citation_ready: true,
      summary_ready: false,
      tool_accessible: true
    },
    statusDetails: { lifecycleState: "partially_queryable" },
    addedAt: new Date("2026-03-11T00:00:00.000Z"),
    pageCount: 12,
    fileSize: 2_048
  },
  {
    id: "s2",
    mediaId: 102,
    title: "Bravo Website",
    type: "website",
    status: "error",
    statusDetails: { lifecycleState: "failed" },
    addedAt: new Date("2026-03-12T00:00:00.000Z"),
    url: "https://example.com",
    duration: 60
  }
]

const workspaceStoreState = {
  workspaceId: "workspace-1",
  sources: [...defaultSources] as WorkspaceSource[],
  selectedSourceIds: [] as string[],
  sourceFolders: [] as Array<{
    id: string
    workspaceId: string
    name: string
    parentFolderId: string | null
    createdAt: Date
    updatedAt: Date
  }>,
  sourceFolderMemberships: [] as Array<{ folderId: string; sourceId: string }>,
  selectedSourceFolderIds: [] as string[],
  activeFolderId: null as string | null,
  sourceSearchQuery: "",
  sourceFocusTarget: null as { sourceId: string; token: number } | null,
  toggleSourceSelection: mockToggleSourceSelection,
  toggleSourceFolderSelection: mockToggleSourceFolderSelection,
  selectAllSources: mockSelectAllSources,
  deselectAllSources: mockDeselectAllSources,
  setSelectedSourceIds: mockSetSelectedSourceIds,
  setSourceSearchQuery: mockSetSourceSearchQuery,
  clearSourceFocusTarget: mockClearSourceFocusTarget,
  openAddSourceModal: mockOpenAddSourceModal,
  addSource: mockAddSource,
  removeSource: mockRemoveSource,
  removeSources: mockRemoveSources,
  restoreSource: mockRestoreSource,
  reorderSource: mockReorderSource,
  setActiveFolder: mockSetActiveFolder,
  assignSourceToFolders: mockAssignSourceToFolders,
  getEffectiveSelectedSources: mockGetEffectiveSelectedSources
}

const fixtureWorkspaceStore = createStore(() => workspaceStoreState)

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      _key: string,
      defaultValueOrOptions?:
        | string
        | {
            count?: number
            defaultValue?: string
          },
      interpolationValues?: {
        count?: number
        filtered?: number
        total?: number
      }
    ) => {
      if (typeof defaultValueOrOptions === "string") {
        return defaultValueOrOptions
          .replace("{{count}}", String(interpolationValues?.count ?? ""))
          .replace("{{filtered}}", String(interpolationValues?.filtered ?? ""))
          .replace("{{total}}", String(interpolationValues?.total ?? ""))
      }
      if (defaultValueOrOptions?.defaultValue) {
        return defaultValueOrOptions.defaultValue.replace(
          "{{count}}",
          String(defaultValueOrOptions.count ?? "")
        )
      }
      return _key
    }
  })
}))

vi.mock("@/store/workspace", () => ({
  useWorkspaceStore: Object.assign(
    (selector: (state: typeof workspaceStoreState) => unknown) => selector(workspaceStoreState),
    {
      getState: () => fixtureWorkspaceStore.getState(),
      subscribe: (listener: Parameters<typeof fixtureWorkspaceStore.subscribe>[0]) =>
        fixtureWorkspaceStore.subscribe(listener)
    }
  )
}))

vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => ({ scopeKey: "workspace-owner-7", userId: 7 })
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getWorkspaceSourcePreview: vi.fn().mockResolvedValue({
      workspace_id: "workspace-1",
      source_id: "s1",
      media_id: 101,
      title: "Alpha PDF",
      source_type: "pdf",
      content_available: false,
      snippets: []
    })
  }
}))

vi.mock("../SourcesPane/AddSourceModal", () => ({
  AddSourceModal: () => <div data-testid="add-source-modal" />
}))

const ControlledSourcesPane = ({
  initialState = DEFAULT_SOURCE_LIST_VIEW_STATE,
  savedViewsController,
  onOpenSourceViewOverlay
}: {
  initialState?: SourceListViewState
  savedViewsController?: SourceSavedViewsController
  onOpenSourceViewOverlay?: (request: SourceViewOverlayRequest) => void
}) => {
  const [sourceListViewState, setSourceListViewState] = React.useState<SourceListViewState>(
    initialState
  )

  return (
    <SourcesPane
      sourceListViewState={sourceListViewState}
      onPatchSourceListViewState={(patch) =>
        setSourceListViewState((current) => ({ ...current, ...patch }))
      }
      onResetAdvancedSourceFilters={() =>
        setSourceListViewState((current) => ({
          ...DEFAULT_SOURCE_LIST_VIEW_STATE,
          expanded: current.expanded
        }))
      }
      sourceSavedViewsController={savedViewsController}
      onApplySourceListViewState={setSourceListViewState}
      onOpenSourceViewOverlay={onOpenSourceViewOverlay}
    />
  )
}

const savedViewsController = (
  overrides: Partial<SourceSavedViewsController> = {}
): SourceSavedViewsController =>
  ({
    available: true,
    generation: 4,
    views: [
      {
        id: "view-pdfs",
        workspace_id: "workspace-1",
        name: "Saved PDFs",
        schema_version: 1,
        version: 1,
        created_at: "2026-07-10T00:00:00Z",
        updated_at: "2026-07-10T00:00:00Z",
        valid: true,
        invalid_reason: null,
        state: {
          type_filters: ["pdf"],
          status_filters: [],
          review_state_filters: [],
          lifecycle_state_filters: [],
          date_field: "added_at",
          date_from: null,
          date_to: null,
          require_url: false,
          require_file_size: false,
          require_duration: false,
          require_page_count: false,
          file_size_min: null,
          file_size_max: null,
          duration_min: null,
          duration_max: null,
          page_count_min: null,
          page_count_max: null,
          sort: "name_asc"
        }
      }
    ],
    loading: false,
    listError: null,
    activeViewId: null,
    activeSnapshot: null,
    currentSignature: "signature",
    modified: false,
    serializationIssues: [],
    duplicateConflict: null,
    limitState: null,
    versionConflict: null,
    mutation: null,
    busy: false,
    mutationError: null,
    announcement: null,
    canRetryMutation: false,
    canRetryVersion: false,
    load: vi.fn(),
    retry: vi.fn(),
    retryMutation: vi.fn(),
    retryVersionConflict: vi.fn(),
    applyView: vi.fn(),
    createView: vi.fn(),
    confirmReplace: vi.fn(),
    dismissDuplicateConflict: vi.fn(),
    replaceView: vi.fn(),
    resetView: vi.fn(),
    deleteView: vi.fn(),
    ...overrides
  }) as SourceSavedViewsController

const getRenderedSourceTitles = (): string[] =>
  Array.from(document.querySelectorAll("[data-source-id]"))
    .map((element) => element.querySelector("[data-testid^='preview-source-']")?.getAttribute("aria-label") || "")
    .filter(Boolean)

describe("SourcesPane stage 4 filters and sort", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    workspaceStoreState.sources = [...defaultSources]
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.sourceFolders = []
    workspaceStoreState.sourceFolderMemberships = []
    workspaceStoreState.selectedSourceFolderIds = []
    workspaceStoreState.activeFolderId = null
    workspaceStoreState.sourceSearchQuery = ""
    workspaceStoreState.sourceFocusTarget = null
    mockSetSourceSearchQuery.mockImplementation((value: string) => {
      workspaceStoreState.sourceSearchQuery = value
    })
    mockSetSelectedSourceIds.mockImplementation((ids: string[]) => {
      workspaceStoreState.selectedSourceIds = ids
    })
    mockGetEffectiveSelectedSources.mockReturnValue([])
  })

  it("keeps the active view, filter and selection visible with the organizer closed", () => {
    const controller = savedViewsController({ activeViewId: "view-pdfs", modified: true })
    workspaceStoreState.selectedSourceIds = ["s1"]
    mockGetEffectiveSelectedSources.mockReturnValue([workspaceStoreState.sources[0]])

    render(
      <ControlledSourcesPane
        savedViewsController={controller}
        initialState={{ ...DEFAULT_SOURCE_LIST_VIEW_STATE, typeFilters: ["pdf"] }}
        onOpenSourceViewOverlay={vi.fn()}
      />
    )

    expect(screen.getByRole("button", { name: "Organize sources" })).toHaveAttribute("aria-expanded", "false")
    const summary = screen.getByRole("status")
    expect(summary).toHaveTextContent("Saved PDFs")
    expect(summary).toHaveTextContent("Modified")
    expect(summary).toHaveTextContent("Type=PDF")
    expect(summary).toHaveTextContent("1 selected")
  })

  it("shows a collapsed summary and reveals advanced controls on demand", () => {
    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(screen.getByRole("button", { name: "Advanced" })).toBeInTheDocument()
    expect(screen.queryByText(/Sort: Added date/)).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Status Ready" }))
    fireEvent.change(screen.getByRole("combobox", { name: "Sort by" }), {
      target: { value: "added_desc" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))

    expect(screen.getByText(/Status=Ready/)).toBeInTheDocument()
    expect(screen.getByText(/Sort: Added date/)).toBeInTheDocument()
  })

  it("exposes the actual Sources pane as a programmatically focusable landmark", () => {
    render(<ControlledSourcesPane />)

    const landmark = screen.getByRole("region", { name: "Sources" })
    expect(landmark).toHaveAttribute("tabindex", "-1")
    landmark.focus()
    expect(document.activeElement).toBe(landmark)
  })

  it("reveals a workspace search target while preserving its matching filters and sort order", () => {
    workspaceStoreState.sourceFocusTarget = { sourceId: "s1", token: 1 }
    render(<ControlledSourcesPane initialState={{
      ...DEFAULT_SOURCE_LIST_VIEW_STATE,
      typeFilters: ["website"],
      statusFilters: ["ready"],
      sort: "name_desc"
    }} />)

    expect(screen.getByRole("button", { name: "Alpha PDF" })).toHaveFocus()
    expect(screen.queryByRole("button", { name: "Bravo Website" })).toBeNull()
    expect(screen.getByRole("status")).toHaveTextContent("Sort: Name (Z-A)")
  })

  it("renders portal-free saved-view controls and preserves search, folder, selection, and expanded state", async () => {
    const user = userEvent.setup()
    const model = savedViewsController()
    const openOverlay = vi.fn()
    workspaceStoreState.sourceSearchQuery = "Alpha"
    workspaceStoreState.activeFolderId = "folder-1"
    workspaceStoreState.selectedSourceIds = ["s1"]

    render(
      <ControlledSourcesPane
        initialState={{ ...DEFAULT_SOURCE_LIST_VIEW_STATE, expanded: true }}
        savedViewsController={model}
        onOpenSourceViewOverlay={openOverlay}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "Source views" }))
    fireEvent.click(await screen.findByRole("menuitem", { name: "PDFs" }))

    expect(screen.getByRole("button", { name: "Advanced" })).toHaveAttribute(
      "aria-expanded",
      "true"
    )
    expect(workspaceStoreState.sourceSearchQuery).toBe("Alpha")
    expect(workspaceStoreState.activeFolderId).toBe("folder-1")
    expect(workspaceStoreState.selectedSourceIds).toEqual(["s1"])
    expect(mockSetSourceSearchQuery).not.toHaveBeenCalled()
    expect(mockSetActiveFolder).not.toHaveBeenCalled()
    expect(mockSetSelectedSourceIds).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole("button", { name: "Save source view" }))
    expect(openOverlay).toHaveBeenCalledWith(
      expect.objectContaining({ generation: 4, kind: "save" })
    )
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()

    await user.click(screen.getByRole("button", { name: "Source views" }))
    const savedView = await screen.findByRole("menuitem", { name: /Saved PDFs/ })
    await user.hover(savedView)
    await user.click(
      await screen.findByRole("menuitem", { name: "Apply saved view Saved PDFs" })
    )
    expect(model.applyView).toHaveBeenCalledWith(model.views[0])
  })

  it("keeps saved-view recovery controls available when the workspace has no sources", async () => {
    const user = userEvent.setup()
    workspaceStoreState.sources = []
    const valid = savedViewsController().views[0]!
    const invalid = {
      ...valid,
      valid: false,
      state: null,
      invalid_reason: "unsupported_schema_version"
    } as WorkspaceSourceSavedViewResponse
    const model = savedViewsController({
      views: [invalid],
      limitState: {
        limit: 100,
        retryable: false,
        guidance: "Delete an existing saved view before creating another."
      }
    })
    const openOverlay = vi.fn()

    render(
      <ControlledSourcesPane
        savedViewsController={model}
        onOpenSourceViewOverlay={openOverlay}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(screen.getByRole("button", { name: "Source views" })).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Source views" }))
    const invalidView = await screen.findByRole("menuitem", {
      name: /Saved PDFs.*Unsupported schema version/i
    })
    await user.hover(invalidView)
    expect(
      await screen.findByRole("menuitem", {
        name: "Delete saved view Saved PDFs"
      })
    ).toBeInTheDocument()
    const reset = await screen.findByRole("menuitem", {
      name: "Reset saved view Saved PDFs"
    })
    reset.focus()
    expect(reset).toHaveFocus()
    fireEvent.keyDown(reset, {
      key: "Enter",
      code: "Enter",
      keyCode: 13,
      which: 13
    })

    expect(openOverlay).toHaveBeenCalledTimes(1)
    expect(openOverlay).toHaveBeenCalledWith(
      expect.objectContaining({ kind: "reset", view: invalid })
    )
  })

  it.each([false, true])(
    "keeps an active lifecycle predicate visible and clearable when expanded is %s",
    (expanded) => {
      render(
        <ControlledSourcesPane
          initialState={{
            ...DEFAULT_SOURCE_LIST_VIEW_STATE,
            expanded,
            lifecycleStateFilters: ["partially_queryable"]
          }}
        />
      )

      fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

      expect(screen.getByText("Alpha PDF")).toBeInTheDocument()
      expect(screen.queryByText("Bravo Website")).not.toBeInTheDocument()

      const clearLifecycle = screen.getByRole("button", {
        name: "Clear lifecycle filter Partially queryable"
      })
      clearLifecycle.focus()
      expect(clearLifecycle).toHaveFocus()
      fireEvent.click(clearLifecycle)

      expect(screen.getByText("Bravo Website")).toBeInTheDocument()
      expect(
        screen.queryByRole("button", {
          name: "Clear lifecycle filter Partially queryable"
        })
      ).not.toBeInTheDocument()
    }
  )

  it("sets a nonnegative minimum on every numeric range input", () => {
    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))

    for (const label of [
      "File size min",
      "File size max",
      "Duration min",
      "Duration max",
      "Page count min",
      "Page count max"
    ]) {
      expect(screen.getByRole("spinbutton", { name: label })).toHaveAttribute(
        "min",
        "0"
      )
    }
  })

  it("labels quick-add and source search fields beyond placeholders", () => {
    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(screen.getByLabelText("Quick add URL")).toBeInTheDocument()
    expect(screen.getByLabelText("Search sources")).toBeInTheDocument()
  })

  it("applies advanced filters after search narrowing", () => {
    workspaceStoreState.sources = [
      {
        id: "s1",
        mediaId: 101,
        title: "Alpha Ready",
        type: "pdf",
        status: "ready",
        addedAt: new Date("2026-03-11T00:00:00.000Z")
      },
      {
        id: "s2",
        mediaId: 102,
        title: "Alpha Error",
        type: "website",
        status: "error",
        addedAt: new Date("2026-03-12T00:00:00.000Z")
      }
    ]

    const { rerender } = render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.change(screen.getByPlaceholderText("Search sources..."), {
      target: { value: "Alpha" }
    })
    rerender(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Status Ready" }))

    expect(screen.getByText("Alpha Ready")).toBeInTheDocument()
    expect(screen.queryByText("Alpha Error")).not.toBeInTheDocument()
  })

  it("shows filtered and total counts with a reset control when no sources match", () => {
    const { rerender } = render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.change(screen.getByPlaceholderText("Search sources..."), {
      target: { value: "delta" }
    })
    rerender(<ControlledSourcesPane />)

    expect(screen.getByText("No sources match the current filters.")).toBeInTheDocument()
    expect(screen.getByText("Showing 0 of 2 sources.")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Clear search and filters" }))

    expect(mockSetSourceSearchQuery).toHaveBeenCalledWith("")
  })

  it("clears the active folder when the no-match state is caused by an empty folder", () => {
    workspaceStoreState.sourceFolders = [
      {
        id: "folder-empty",
        workspaceId: "workspace-1",
        name: "Empty folder",
        parentFolderId: null,
        createdAt: new Date("2026-03-13T00:00:00.000Z"),
        updatedAt: new Date("2026-03-13T00:00:00.000Z")
      }
    ]
    workspaceStoreState.sourceFolderMemberships = []
    workspaceStoreState.activeFolderId = "folder-empty"
    workspaceStoreState.sourceSearchQuery = "Alpha"

    render(<ControlledSourcesPane />)

    expect(screen.getByText("No sources match the current filters.")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Clear search and filters" }))

    expect(mockSetSourceSearchQuery).toHaveBeenCalledWith("")
    expect(mockSetActiveFolder).toHaveBeenCalledWith(null)
  })

  it("restores manual order when returning from a temporary sort", () => {
    workspaceStoreState.sources = [
      {
        id: "s1",
        mediaId: 101,
        title: "Zulu Ready",
        type: "pdf",
        status: "ready",
        addedAt: new Date("2026-03-11T00:00:00.000Z")
      },
      {
        id: "s2",
        mediaId: 102,
        title: "Alpha Error",
        type: "website",
        status: "error",
        addedAt: new Date("2026-03-12T00:00:00.000Z")
      }
    ]

    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(getRenderedSourceTitles()).toEqual(["Zulu Ready", "Alpha Error"])

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.change(screen.getByRole("combobox", { name: "Sort by" }), {
      target: { value: "name_asc" }
    })
    expect(getRenderedSourceTitles()).toEqual(["Alpha Error", "Zulu Ready"])

    fireEvent.change(screen.getByRole("combobox", { name: "Sort by" }), {
      target: { value: "manual" }
    })
    expect(getRenderedSourceTitles()).toEqual(["Zulu Ready", "Alpha Error"])
  })

  it("uses select visible when advanced filters narrow the rendered list", () => {
    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Status Ready" }))

    expect(screen.getByRole("checkbox", { name: "Select visible" })).toBeInTheDocument()

    fireEvent.click(screen.getByRole("checkbox", { name: "Select visible" }))

    expect(mockSetSelectedSourceIds).toHaveBeenCalledWith(["s1"])
  })

  it("preserves hidden direct selections when selecting visible results", () => {
    workspaceStoreState.sources = [
      {
        id: "s1",
        mediaId: 101,
        title: "Alpha PDF",
        type: "pdf",
        status: "ready",
        addedAt: new Date("2026-03-11T00:00:00.000Z")
      },
      {
        id: "s2",
        mediaId: 102,
        title: "Bravo Website",
        type: "website",
        status: "ready",
        addedAt: new Date("2026-03-12T00:00:00.000Z")
      }
    ]
    workspaceStoreState.selectedSourceIds = ["s2"]
    mockGetEffectiveSelectedSources.mockReturnValue([workspaceStoreState.sources[1]])

    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Type PDF" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Select visible" }))

    expect(mockSetSelectedSourceIds).toHaveBeenCalledWith(["s1", "s2"])
  })

  it("clears only visible direct selections when toggling select visible off", () => {
    workspaceStoreState.sources = [
      {
        id: "s1",
        mediaId: 101,
        title: "Alpha PDF",
        type: "pdf",
        status: "ready",
        addedAt: new Date("2026-03-11T00:00:00.000Z")
      },
      {
        id: "s2",
        mediaId: 102,
        title: "Bravo Website",
        type: "website",
        status: "ready",
        addedAt: new Date("2026-03-12T00:00:00.000Z")
      }
    ]
    workspaceStoreState.selectedSourceIds = ["s1", "s2"]
    mockGetEffectiveSelectedSources.mockReturnValue([...workspaceStoreState.sources])

    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Type PDF" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Select visible" }))

    expect(mockSetSelectedSourceIds).toHaveBeenCalledWith(["s2"])
  })

  it("warns when bulk remove includes hidden selected sources", async () => {
    workspaceStoreState.selectedSourceIds = ["s1", "s2"]
    mockGetEffectiveSelectedSources.mockReturnValue([...workspaceStoreState.sources])

    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Status Ready" }))
    fireEvent.click(screen.getByRole("button", { name: "Remove (2)" }))

    expect(
      await screen.findByText(/hidden by current filters/i)
    ).toBeInTheDocument()
  })

  it("disables reorder controls while a temporary sort is active", () => {
    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.change(screen.getByRole("combobox", { name: "Sort by" }), {
      target: { value: "name_asc" }
    })

    fireEvent.click(screen.getByTestId("preview-source-s1"))
    expect(screen.getByTestId("move-source-down-s1")).toBeDisabled()
    expect(
      screen.getByText(/temporary sort is active\. switch back to manual order/i)
    ).toBeInTheDocument()
  })

  it("hides metadata-specific controls when no source exposes that field", () => {
    workspaceStoreState.sources = workspaceStoreState.sources.map((source) => ({
      ...source,
      pageCount: undefined,
      duration: undefined,
      fileSize: undefined
    }))

    render(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))

    expect(screen.queryByLabelText("Page count min")).not.toBeInTheDocument()
    expect(screen.queryByLabelText("Duration min")).not.toBeInTheDocument()
    expect(screen.queryByLabelText("File size min")).not.toBeInTheDocument()
  })

  it("clears only advanced filters without clearing search text", () => {
    const { rerender } = render(
      <ControlledSourcesPane
        initialState={{
          ...DEFAULT_SOURCE_LIST_VIEW_STATE,
          lifecycleStateFilters: ["partially_queryable"]
        }}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.change(screen.getByPlaceholderText("Search sources..."), {
      target: { value: "Alpha" }
    })
    rerender(<ControlledSourcesPane />)

    fireEvent.click(screen.getByRole("button", { name: "Advanced" }))
    fireEvent.click(screen.getByRole("checkbox", { name: "Status Ready" }))
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }))
    rerender(<ControlledSourcesPane />)

    expect(screen.getByDisplayValue("Alpha")).toBeInTheDocument()
    expect(screen.getByRole("checkbox", { name: "Status Ready" })).not.toBeChecked()
    expect(
      screen.queryByRole("button", {
        name: "Clear lifecycle filter Partially queryable"
      })
    ).not.toBeInTheDocument()
  })
})
