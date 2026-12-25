import { fireEvent, render, screen, within } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { createStore } from "zustand/vanilla"
import commonEn from "@/assets/locale/en/common.json"
import { SourcesPane } from "../SourcesPane"
import { SourceFolderTree } from "../SourcesPane/SourceFolderTree"

const mockToggleSourceSelection = vi.fn()
const mockSelectAllSources = vi.fn()
const mockDeselectAllSources = vi.fn()
const mockSetSourceSearchQuery = vi.fn()
const mockClearSourceFocusTarget = vi.fn()
const mockOpenAddSourceModal = vi.fn()
const mockAddSource = vi.fn()
const mockRemoveSource = vi.fn()
const mockRemoveSources = vi.fn()
const mockRestoreSource = vi.fn()
const mockReorderSource = vi.fn()
const mockSetActiveFolder = vi.fn()
const mockToggleSourceFolderSelection = vi.fn()
const mockAssignSourceToFolders = vi.fn()
const mockGetEffectiveSelectedSources = vi.fn()
const mockGetEffectiveSelectedMediaIds = vi.fn()
const mockCreateSourceFolder = vi.fn()
const mockRenameSourceFolder = vi.fn()

const workspaceStoreState = {
  workspaceId: "workspace-1",
  sources: [
    {
      id: "s1",
      mediaId: 101,
      title: "Source One",
      type: "pdf" as const,
      status: "ready" as const,
      addedAt: new Date("2026-03-11T00:00:00.000Z")
    },
    {
      id: "s2",
      mediaId: 102,
      title: "Source Two",
      type: "pdf" as const,
      status: "ready" as const,
      addedAt: new Date("2026-03-11T00:00:00.000Z")
    }
  ],
  selectedSourceIds: ["s1"],
  selectedSourceFolderIds: ["folder-evidence"],
  sourceFolders: [
    {
      id: "folder-evidence",
      workspaceId: "workspace-1",
      name: "Evidence",
      parentFolderId: null,
      createdAt: new Date("2026-03-11T00:00:00.000Z"),
      updatedAt: new Date("2026-03-11T00:00:00.000Z")
    },
    {
      id: "folder-quotes",
      workspaceId: "workspace-1",
      name: "Quotes",
      parentFolderId: "folder-evidence",
      createdAt: new Date("2026-03-11T00:00:00.000Z"),
      updatedAt: new Date("2026-03-11T00:00:00.000Z")
    }
  ],
  sourceFolderMemberships: [
    { folderId: "folder-evidence", sourceId: "s1" },
    { folderId: "folder-quotes", sourceId: "s2" }
  ],
  activeFolderId: null as string | null,
  sourceSearchQuery: "",
  sourceFocusTarget: null as { sourceId: string; token: number } | null,
  toggleSourceSelection: mockToggleSourceSelection,
  selectAllSources: mockSelectAllSources,
  deselectAllSources: mockDeselectAllSources,
  setSourceSearchQuery: mockSetSourceSearchQuery,
  clearSourceFocusTarget: mockClearSourceFocusTarget,
  openAddSourceModal: mockOpenAddSourceModal,
  addSource: mockAddSource,
  removeSource: mockRemoveSource,
  removeSources: mockRemoveSources,
  restoreSource: mockRestoreSource,
  reorderSource: mockReorderSource,
  setActiveFolder: mockSetActiveFolder,
  toggleSourceFolderSelection: mockToggleSourceFolderSelection,
  assignSourceToFolders: mockAssignSourceToFolders,
  createSourceFolder: mockCreateSourceFolder,
  renameSourceFolder: mockRenameSourceFolder,
  getEffectiveSelectedSources: mockGetEffectiveSelectedSources,
  getEffectiveSelectedMediaIds: mockGetEffectiveSelectedMediaIds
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
            title?: string
            defaultValue?: string
          },
      interpolationValues?: {
        count?: number
        title?: string
      }
    ) => {
      if (_key === "common:undo") return commonEn.undo
      if (_key === "common:undo.action") return commonEn.undo.action
      if (typeof defaultValueOrOptions === "string") {
        return defaultValueOrOptions
          .replace("{{count}}", String(interpolationValues?.count ?? ""))
          .replace("{{title}}", String(interpolationValues?.title ?? ""))
      }
      if (defaultValueOrOptions?.defaultValue) {
        return defaultValueOrOptions.defaultValue
          .replace("{{count}}", String(defaultValueOrOptions.count ?? ""))
          .replace("{{title}}", String(defaultValueOrOptions.title ?? ""))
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
      title: "Source One",
      source_type: "pdf",
      content_available: false,
      snippets: []
    })
  }
}))

vi.mock("../SourcesPane/AddSourceModal", () => ({
  AddSourceModal: () => <div data-testid="add-source-modal" />
}))

describe("SourcesPane Stage 3 source folders", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    workspaceStoreState.activeFolderId = null
    workspaceStoreState.sourceFolders = [
      {
        id: "folder-evidence",
        workspaceId: "workspace-1",
        name: "Evidence",
        parentFolderId: null,
        createdAt: new Date("2026-03-11T00:00:00.000Z"),
        updatedAt: new Date("2026-03-11T00:00:00.000Z")
      },
      {
        id: "folder-quotes",
        workspaceId: "workspace-1",
        name: "Quotes",
        parentFolderId: "folder-evidence",
        createdAt: new Date("2026-03-11T00:00:00.000Z"),
        updatedAt: new Date("2026-03-11T00:00:00.000Z")
      }
    ]
    workspaceStoreState.sourceFolderMemberships = [
      { folderId: "folder-evidence", sourceId: "s1" },
      { folderId: "folder-quotes", sourceId: "s2" }
    ]
    workspaceStoreState.selectedSourceIds = ["s1"]
    workspaceStoreState.selectedSourceFolderIds = ["folder-evidence"]
    mockCreateSourceFolder.mockReturnValue(undefined)
    mockGetEffectiveSelectedSources.mockReturnValue([
      workspaceStoreState.sources[0],
      workspaceStoreState.sources[1]
    ])
    mockGetEffectiveSelectedMediaIds.mockReturnValue([101, 102])
  })

  it("renders nested folders with separate focus and selection controls", () => {
    render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(screen.getByText("Evidence")).toBeInTheDocument()
    expect(screen.getByText("Quotes")).toBeInTheDocument()

    fireEvent.click(
      screen.getByRole("button", { name: "Focus folder Evidence" })
    )
    fireEvent.click(
      screen.getByRole("checkbox", { name: "Select folder Evidence" })
    )

    expect(mockSetActiveFolder).toHaveBeenCalledWith("folder-evidence")
    expect(mockToggleSourceFolderSelection).toHaveBeenCalledWith(
      "folder-evidence"
    )
  })

  it("shows direct and inherited selection states separately on source rows", () => {
    render(<SourcesPane />)

    expect(screen.getByText("Direct + folder")).toBeInTheDocument()
    expect(screen.getByText("From folder")).toBeInTheDocument()
  })

  it("adds a source to multiple folders from the membership menu", () => {
    render(<SourcesPane />)
    fireEvent.click(screen.getByTestId("preview-source-s1"))

    fireEvent.click(
      screen.getByRole("button", { name: "Add Source One to folders" })
    )

    const menu = screen.getByRole("menu", { name: "Folders for Source One" })
    fireEvent.click(within(menu).getByRole("menuitemcheckbox", { name: "Quotes" }))

    expect(mockAssignSourceToFolders).toHaveBeenCalledWith("s1", [
      "folder-evidence",
      "folder-quotes"
    ])
  })

  it("shows an empty folder state with a create action for the first folder", () => {
    workspaceStoreState.sourceFolders = []
    workspaceStoreState.sourceFolderMemberships = []
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.selectedSourceFolderIds = []
    mockGetEffectiveSelectedSources.mockReturnValue([])
    mockGetEffectiveSelectedMediaIds.mockReturnValue([])

    render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(screen.getByText("No folders yet")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "New folder" }))

    expect(mockCreateSourceFolder).toHaveBeenCalledWith("New folder", null)
  })

  it("puts a newly created folder into rename mode", () => {
    workspaceStoreState.sourceFolders = []
    workspaceStoreState.sourceFolderMemberships = []
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.selectedSourceFolderIds = []
    mockGetEffectiveSelectedSources.mockReturnValue([])
    mockGetEffectiveSelectedMediaIds.mockReturnValue([])
    mockCreateSourceFolder.mockImplementation((name: string) => {
      const folder = {
        id: "folder-new",
        workspaceId: "workspace-1",
        name,
        parentFolderId: null,
        createdAt: new Date("2026-03-11T00:00:00.000Z"),
        updatedAt: new Date("2026-03-11T00:00:00.000Z")
      }
      workspaceStoreState.sourceFolders = [folder]
      return folder
    })

    const { rerender } = render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "New folder" }))
    rerender(<SourcesPane />)

    const renameInput = screen.getByRole("textbox", {
      name: "Rename folder New folder"
    })
    expect(renameInput).toHaveValue("New folder")

    fireEvent.change(renameInput, { target: { value: "Field notes" } })
    fireEvent.keyDown(renameInput, { key: "Enter" })

    expect(mockRenameSourceFolder).toHaveBeenCalledWith(
      "folder-new",
      "Field notes"
    )
  })

  it("cancels folder rename without committing a blurred draft", () => {
    const onCancelFolderRename = vi.fn()
    const onCommitFolderRename = vi.fn()

    render(
      <SourceFolderTree
        nodes={[
          {
            id: "folder-new",
            name: "New folder",
            sourceCount: 0,
            children: []
          }
        ]}
        activeFolderId={null}
        selectionStateByFolderId={{ "folder-new": "unchecked" }}
        onClearFocus={vi.fn()}
        onCreateFolder={vi.fn()}
        editingFolderId="folder-new"
        editingFolderName="Draft name"
        onEditingFolderNameChange={vi.fn()}
        onCommitFolderRename={onCommitFolderRename}
        onCancelFolderRename={onCancelFolderRename}
        onFocusFolder={vi.fn()}
        onToggleFolderSelection={vi.fn()}
      />
    )

    const renameInput = screen.getByRole("textbox", {
      name: "Rename folder New folder"
    })
    fireEvent.keyDown(renameInput, { key: "Escape" })
    fireEvent.blur(renameInput)

    expect(onCancelFolderRename).toHaveBeenCalledTimes(1)
    expect(onCommitFolderRename).not.toHaveBeenCalled()
  })

  it("clears active folder focus back to all sources", () => {
    workspaceStoreState.activeFolderId = "folder-evidence"

    render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByRole("button", { name: "All sources" }))

    expect(mockSetActiveFolder).toHaveBeenCalledWith(null)
  })

  it("uses effective selection for summary count and clear actions", () => {
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.selectedSourceFolderIds = ["folder-evidence"]
    mockGetEffectiveSelectedSources.mockReturnValue([
      workspaceStoreState.sources[0],
      workspaceStoreState.sources[1]
    ])

    render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(screen.getByText("2 selected")).toBeInTheDocument()
    expect(screen.getByTestId("sources-selected-actions")).toBeInTheDocument()
    expect(
      screen.getByText("2 selected for grounded chat")
    ).toBeInTheDocument()
    expect(screen.getByText("Remove (2)")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Clear" }))

    expect(mockDeselectAllSources).toHaveBeenCalledTimes(1)
    expect(mockToggleSourceFolderSelection).toHaveBeenCalledWith(
      "folder-evidence"
    )
  })

  it("enables preview and remove actions from folder-derived selection", () => {
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.selectedSourceFolderIds = ["folder-quotes"]
    mockGetEffectiveSelectedSources.mockReturnValue([workspaceStoreState.sources[1]])

    render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    expect(
      screen.getByRole("button", { name: "Preview selected" })
    ).not.toBeDisabled()
    expect(screen.getByText("Remove (1)")).toBeInTheDocument()
  })

  it("applies selected-source batch removal and restores folders through undo", async () => {
    render(<SourcesPane />)
    fireEvent.click(screen.getByRole("button", { name: "Organize sources" }))

    fireEvent.click(screen.getByTestId("batch-remove-sources"))

    expect(
      await screen.findByText("Remove 2 selected sources?")
    ).toBeInTheDocument()
    const confirmButton = screen
      .getAllByRole("button", { name: "Remove" })
      .find((button) => button.className.includes("ant-btn-primary"))
    expect(confirmButton).toBeTruthy()
    if (confirmButton) {
      fireEvent.click(confirmButton)
    }

    expect(mockRemoveSources).toHaveBeenCalledWith(["s1", "s2"])
    expect(await screen.findByText("2 sources removed")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Undo" }))

    expect(mockRestoreSource).toHaveBeenCalledWith(workspaceStoreState.sources[0], {
      index: 0,
      select: true
    })
    expect(mockRestoreSource).toHaveBeenCalledWith(workspaceStoreState.sources[1], {
      index: 1,
      select: false
    })
    expect(mockAssignSourceToFolders).toHaveBeenCalledWith("s1", [
      "folder-evidence"
    ])
    expect(mockAssignSourceToFolders).toHaveBeenCalledWith("s2", [
      "folder-quotes"
    ])
  })

  it("names a removed source and restores its folder and direct selection on undo", async () => {
    render(<SourcesPane />)
    fireEvent.click(screen.getByTestId("preview-source-s1"))

    fireEvent.click(screen.getByTestId("remove-source-s1"))
    fireEvent.click(await screen.findByRole("button", { name: "Remove" }))

    expect(
      await screen.findByText("Source One removed. You can undo this for a few seconds.")
    ).toBeInTheDocument()
    expect(mockRemoveSource).toHaveBeenCalledWith("s1")
    fireEvent.click(screen.getByRole("button", { name: "Undo" }))
    expect(mockRestoreSource).toHaveBeenCalledWith(workspaceStoreState.sources[0], { index: 0, select: true })
    expect(mockAssignSourceToFolders).toHaveBeenCalledWith("s1", ["folder-evidence"])
  })

  it("does not add direct selection when clicking a folder-derived source checkbox", () => {
    workspaceStoreState.selectedSourceIds = []
    workspaceStoreState.selectedSourceFolderIds = ["folder-quotes"]
    mockGetEffectiveSelectedSources.mockReturnValue([workspaceStoreState.sources[1]])

    render(<SourcesPane />)

    const checkbox = screen
      .getByTestId("source-checkbox-hitarea-s2")
      .querySelector("input[type='checkbox']")
    expect(checkbox).toBeTruthy()

    if (checkbox) {
      fireEvent.click(checkbox)
    }

    expect(mockToggleSourceSelection).not.toHaveBeenCalled()
  })

  it("still toggles direct selection for direct-plus-folder rows", () => {
    render(<SourcesPane />)

    const checkbox = screen
      .getByTestId("source-checkbox-hitarea-s1")
      .querySelector("input[type='checkbox']")
    expect(checkbox).toBeTruthy()

    if (checkbox) {
      fireEvent.click(checkbox)
    }

    expect(mockToggleSourceSelection).toHaveBeenCalledWith("s1")
  })
})
