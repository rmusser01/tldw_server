import { lazy, Suspense, useState, useCallback, useRef } from "react"
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query"
import {
  Dropdown,
  message,
  Spin,
  Button,
  Select,
  Modal,
  Input,
  Badge
} from "antd"
import type { MenuProps, RefSelectProps } from "antd"
import {
  Plus,
  Kanban,
  Upload,
  Download,
  RefreshCw,
  Archive,
  MoreVertical,
  Sparkles
} from "lucide-react"
import { useTranslation } from "react-i18next"

import { generateClientId } from "@/services/kanban"
import { KanbanScopeProvider, useKanbanScope } from "./KanbanScope"
import { useCanonicalConnectionConfig } from "@/hooks/useCanonicalConnectionConfig"
import { deriveConnectionAuthorityId } from "@/services/chat-surface-scope"
import { BoardView } from "./BoardView"
import { ImportPanel } from "./ImportPanel"
import { ArchivedItemsDrawer } from "./ArchivedItemsDrawer"
import { BoardGallery } from "./BoardGallery"
import { BoardLoadError, BoardPageControls, useBoardPage } from "./BoardBrowser"
import { useKanbanShortcuts } from "./useKanbanShortcuts"

const GenerateBoardDialog = lazy(() => import("./GenerateBoardDialog"))

const BADGE_INDICATOR_STYLE = {
  backgroundColor: "rgb(var(--color-primary))",
  color: "rgb(var(--color-text))"
}

export const KanbanPlayground = () => {
  const { config, authorityLoading } = useCanonicalConnectionConfig()
  if (!config || authorityLoading) return <p role="status">Resolving Kanban connection…</p>
  return (
    <KanbanScopeProvider key={deriveConnectionAuthorityId(config)} config={config}>
      <KanbanWorkspace />
    </KanbanScopeProvider>
  )
}

const KanbanWorkspace = () => {
  const { t } = useTranslation(["settings", "common"])
  const queryClient = useQueryClient()
  const { api, key, isActive } = useKanbanScope()
  const { getBoard, createBoard, deleteBoard, archiveBoard, exportBoard, createList } = api

  // Board selection state
  const [selectedBoardId, setSelectedBoardId] = useState<number | null>(null)

  // Create board modal state
  const [createModalOpen, setCreateModalOpen] = useState(false)
  const [generateModalOpen, setGenerateModalOpen] = useState(false)
  const [newBoardName, setNewBoardName] = useState("")
  const [newBoardDescription, setNewBoardDescription] = useState("")

  // Import modal state
  const [importModalOpen, setImportModalOpen] = useState(false)

  // Archive drawer state
  const [archiveDrawerOpen, setArchiveDrawerOpen] = useState(false)

  // Ref for BoardView shortcut handlers (add-card / add-list)
  const boardShortcutRef = useRef<{
    startAddCard: () => void
    startAddList: () => void
  } | null>(null)

  const browser = useBoardPage()
  const selectRef = useRef<RefSelectProps>(null)

  // Fetch selected board with lists and cards
  const {
    data: boardData,
    isLoading: boardLoading,
    error: boardError,
    refetch: refetchBoard
  } = useQuery({
    queryKey: key("kanban-board", selectedBoardId),
    queryFn: () => getBoard(selectedBoardId!),
    enabled: selectedBoardId !== null,
    retry: false,
    staleTime: 30 * 1000
  })

  // Create board mutation
  const createBoardMutation = useMutation({
    mutationFn: ({ name, description }: { name: string; description?: string }) =>
      createBoard({ name, description, client_id: generateClientId() }),
    onSuccess: (newBoard) => {
      if (!isActive()) return
      message.success("Board created")
      queryClient.invalidateQueries({ queryKey: key("kanban-boards") })
      setSelectedBoardId(newBoard.id)
      setCreateModalOpen(false)
      setNewBoardName("")
      setNewBoardDescription("")
    },
    onError: () => {
      if (!isActive()) return
      message.error("Failed to create board. Please try again.")
    }
  })

  // Delete board mutation
  const deleteBoardMutation = useMutation({
    mutationFn: (boardId: number) => deleteBoard(boardId),
    onSuccess: () => {
      if (!isActive()) return
      message.success("Board deleted")
      queryClient.invalidateQueries({ queryKey: key("kanban-boards") })
      setSelectedBoardId(null)
    },
    onError: () => {
      if (!isActive()) return
      message.error("Failed to delete board. Please try again.")
    }
  })

  // Archive board mutation
  const archiveBoardMutation = useMutation({
    mutationFn: (boardId: number) => archiveBoard(boardId),
    onSuccess: () => {
      if (!isActive()) return
      message.success("Board archived")
      queryClient.invalidateQueries({ queryKey: key("kanban-boards") })
      queryClient.invalidateQueries({ queryKey: key("kanban-boards-archived") })
      setSelectedBoardId(null)
    },
    onError: () => {
      if (!isActive()) return
      message.error("Failed to archive board. Please try again.")
    }
  })

  const handleCreateBoard = useCallback(() => {
    if (!newBoardName.trim()) {
      message.warning("Please enter a board name")
      return
    }
    createBoardMutation.mutate({
      name: newBoardName.trim(),
      description: newBoardDescription.trim() || undefined
    })
  }, [newBoardName, newBoardDescription, createBoardMutation])

  const handleDeleteBoard = useCallback(() => {
    if (!selectedBoardId) return
    deleteBoardMutation.mutate(selectedBoardId)
  }, [selectedBoardId, deleteBoardMutation])

  const handleArchiveBoard = useCallback(() => {
    if (!selectedBoardId) return
    archiveBoardMutation.mutate(selectedBoardId)
  }, [selectedBoardId, archiveBoardMutation])

  const handleExportBoard = useCallback(async () => {
    if (!selectedBoardId || !boardData || !isActive()) return
    try {
      const data = await exportBoard(selectedBoardId)
      if (!isActive()) return
      const blob = new Blob([JSON.stringify(data, null, 2)], {
        type: "application/json"
      })
      const url = URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = `${boardData.name.replace(/[^a-z0-9]/gi, "_")}_export.json`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(url)
      message.success("Board exported")
    } catch (err) {
      if (!isActive()) return
      message.error("Failed to export board. Please try again.")
    }
  }, [selectedBoardId, boardData, isActive, exportBoard])

  const handleBoardImported = useCallback(
    (boardId: number) => {
      if (!isActive()) return
      queryClient.invalidateQueries({ queryKey: key("kanban-boards") })
      setSelectedBoardId(boardId)
      setImportModalOpen(false)
    },
    [isActive, key, queryClient]
  )

  // Quick setup: create To Do / In Progress / Done lists
  const handleQuickSetup = useCallback(async () => {
    if (!selectedBoardId) return
    const names = ["To Do", "In Progress", "Done"]
    try {
      for (const name of names) {
        if (!isActive()) return
        await createList(selectedBoardId, {
          name,
          client_id: generateClientId()
        })
      }
      if (!isActive()) return
      message.success("Lists created")
      queryClient.invalidateQueries({
        queryKey: key("kanban-board", selectedBoardId)
      })
    } catch (err) {
      if (!isActive()) return
      message.error("Failed to create lists. Please try again.")
    }
  }, [selectedBoardId, isActive, queryClient, key, createList])

  // Keyboard shortcuts
  const { helpOpen, setHelpOpen } = useKanbanShortcuts({
    onNewBoard: () => setCreateModalOpen(true),
    onNewCard: () => boardShortcutRef.current?.startAddCard(),
    onNewList: () => boardShortcutRef.current?.startAddList()
  })

  const boards = browser.page?.boards ?? []

  const boardSelectorOptions = boards.map((b) => ({
    value: b.id,
    label: b.name
  }))

  if (boardData && !browser.denied && !boardError &&
      !boards.some((board) => board.id === boardData.id)) {
    boardSelectorOptions.push({ value: boardData.id, label: boardData.name })
  }

  // Actions dropdown menu items
  const actionsMenuItems: MenuProps["items"] = [
    {
      key: "import",
      label: "Import Board...",
      icon: <Upload className="w-4 h-4" />,
      onClick: () => setImportModalOpen(true)
    },
    ...(selectedBoardId
      ? [
          {
            key: "export",
            label: "Export Board...",
            icon: <Download className="w-4 h-4" />,
            onClick: handleExportBoard
          }
        ]
      : []),
    { type: "divider" as const },
    {
      key: "archive",
      label: "Archived Items",
      icon: <Archive className="w-4 h-4" />,
      onClick: () => setArchiveDrawerOpen(true)
    }
  ]

  const renderHeader = () => (
    <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
      <div className="flex items-center gap-3">
        <Kanban className="w-6 h-6 text-primary" />
        <h1 className="text-xl font-semibold">Kanban Playground</h1>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-2 text-sm text-text-muted">
          <span>{browser.name ? "Matching boards" : "Boards"}</span>
          {browser.page && (
            <Badge
              count={browser.page.pagination?.total ?? boards.length}
              overflowCount={Number.MAX_SAFE_INTEGER}
              showZero
              styles={{ indicator: BADGE_INDICATOR_STYLE }}
            />
          )}
        </div>
        <Input.Search
          aria-label="Search boards by name"
          placeholder="Search boards by name"
          maxLength={255}
          allowClear
          style={{ width: 220 }}
          onSearch={browser.search}
        />
        <Select
          ref={selectRef}
          aria-label="Select a board"
          placeholder="Select a board"
          style={{ width: 200 }}
          value={selectedBoardId}
          onChange={(id) => setSelectedBoardId(id ?? null)}
          options={boardSelectorOptions}
          loading={browser.busy}
          allowClear
          onClear={() => setSelectedBoardId(null)}
        />
        <Button
          icon={<Plus className="w-4 h-4" />}
          onClick={() => setCreateModalOpen(true)}
        >
          New Board
        </Button>
        <Button icon={<Sparkles className="w-4 h-4" />} onClick={() => setGenerateModalOpen(true)}>Generate board</Button>
        <Dropdown menu={{ items: actionsMenuItems }} trigger={["click"]}>
          <Button aria-label="Board actions" icon={<MoreVertical className="w-4 h-4" />} />
        </Dropdown>
        <Button
          aria-label="Refresh boards"
          icon={<RefreshCw className="w-4 h-4" />}
          onClick={() => {
            void browser.refetch()
            if (selectedBoardId) refetchBoard()
          }}
        />
      </div>
    </div>
  )

  const renderContent = () => {
    const isLoading = selectedBoardId ? boardLoading : browser.loading

    if (isLoading) {
      return (
        <div className="flex items-center justify-center h-96">
          <Spin size="large" />
        </div>
      )
    }

    if (!selectedBoardId) {
      if (!browser.page || (browser.error && !boards.length)) return null
      if (browser.name && boards.length === 0) {
        return <p role="status">No boards match your search.</p>
      }
      if (browser.page.pagination?.total && !boards.length) return null
      return (
        <BoardGallery
          boards={boards}
          onSelectBoard={setSelectedBoardId}
          onCreateBoard={() => setCreateModalOpen(true)}
        />
      )
    }

    if (boardError) {
      return (
        <BoardLoadError
          error={boardError}
          subject="board"
          retry={() => void refetchBoard()}
          back={() => {
            setSelectedBoardId(null)
            selectRef.current?.focus()
          }}
        />
      )
    }

    if (boardData) {
      return (
        <>
          <BoardView
            board={boardData}
            onRefresh={() => refetchBoard()}
            onDelete={handleDeleteBoard}
            onArchive={handleArchiveBoard}
            onQuickSetup={
              boardData.lists.length === 0 ? handleQuickSetup : undefined
            }
            shortcutHandlersRef={boardShortcutRef}
          />
        </>
      )
    }

    return null
  }

  return (
    <div className="kanban-playground">
      {renderHeader()}
      {browser.error && <BoardLoadError error={browser.error} subject="boards" retry={() => void browser.refetch()} />}
      <BoardPageControls browser={browser} />

      <div className="min-h-[500px]">{renderContent()}</div>

      {generateModalOpen && <Suspense fallback={<p role="status">Loading board generation…</p>}>
        <GenerateBoardDialog onClose={() => setGenerateModalOpen(false)} onSaved={boardId => {
          if (!isActive()) return
          handleBoardImported(boardId)
          setGenerateModalOpen(false)
        }} />
      </Suspense>}

      {/* Archive drawer */}
      <ArchivedItemsDrawer
        open={archiveDrawerOpen}
        onClose={() => setArchiveDrawerOpen(false)}
        boardId={selectedBoardId}
      />

      {/* Import modal */}
      <Modal
        title="Import Board"
        open={importModalOpen}
        onCancel={() => setImportModalOpen(false)}
        footer={null}
        width={600}
      >
        <ImportPanel onImported={handleBoardImported} />
      </Modal>

      {/* Create Board Modal */}
      <Modal
        title="Create New Board"
        open={createModalOpen}
        onCancel={() => {
          setCreateModalOpen(false)
          setNewBoardName("")
          setNewBoardDescription("")
        }}
        onOk={handleCreateBoard}
        okText="Create"
        confirmLoading={createBoardMutation.isPending}
      >
        <div className="py-4 space-y-4">
          <div>
            <label className="block text-sm font-medium mb-2">
              Board Name
            </label>
            <Input
              placeholder="Enter board name"
              value={newBoardName}
              onChange={(e) => setNewBoardName(e.target.value)}
              onPressEnter={handleCreateBoard}
              autoFocus
            />
          </div>
          <div>
            <label className="block text-sm font-medium mb-2">
              Description{" "}
              <span className="text-text-muted font-normal">(optional)</span>
            </label>
            <Input.TextArea
              placeholder="What is this board for?"
              value={newBoardDescription}
              onChange={(e) => setNewBoardDescription(e.target.value)}
              autoSize={{ minRows: 2, maxRows: 4 }}
            />
          </div>
        </div>
      </Modal>

      {/* Keyboard shortcuts help */}
      <Modal
        title="Keyboard Shortcuts"
        open={helpOpen}
        onCancel={() => setHelpOpen(false)}
        footer={null}
        width={360}
      >
        <div className="space-y-2 py-2">
          {[
            { key: "N", desc: "New card" },
            { key: "B", desc: "New board" },
            { key: "L", desc: "New list" },
            { key: "Esc", desc: "Close panel" },
            { key: "?", desc: "Show this help" }
          ].map(({ key, desc }) => (
            <div key={key} className="flex items-center justify-between">
              <span className="text-sm">{desc}</span>
              <kbd className="px-2 py-0.5 rounded bg-surface text-xs font-mono border">
                {key}
              </kbd>
            </div>
          ))}
        </div>
      </Modal>
    </div>
  )
}

export default KanbanPlayground
