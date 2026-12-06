import React from "react"
import { Checkbox, Tooltip } from "antd"
import { ChevronDown, ChevronRight, Pencil, Trash2 } from "lucide-react"
import type { FolderSelectionState } from "@/store/workspace-organization"

export interface SourceFolderTreeNode {
  id: string
  name: string
  sourceCount: number
  children: SourceFolderTreeNode[]
}

interface SourceFolderTreeProps {
  nodes: SourceFolderTreeNode[]
  activeFolderId: string | null
  selectionStateByFolderId: Record<string, FolderSelectionState>
  onClearFocus: () => void
  onCreateFolder: () => void
  editingFolderId?: string | null
  editingFolderName?: string
  onEditingFolderNameChange?: (name: string) => void
  onStartFolderRename?: (folderId: string, currentName: string) => void
  onCommitFolderRename?: (folderId: string) => void
  onCancelFolderRename?: () => void
  onDeleteFolder?: (folderId: string, folderName: string) => void
  onFocusFolder: (folderId: string) => void
  onToggleFolderSelection: (folderId: string) => void
}

export const SourceFolderTree: React.FC<SourceFolderTreeProps> = ({
  nodes,
  activeFolderId,
  selectionStateByFolderId,
  onClearFocus,
  onCreateFolder,
  editingFolderId,
  editingFolderName,
  onEditingFolderNameChange,
  onStartFolderRename,
  onCommitFolderRename,
  onCancelFolderRename,
  onDeleteFolder,
  onFocusFolder,
  onToggleFolderSelection
}) => {
  const [collapsedIds, setCollapsedIds] = React.useState<Set<string>>(() => new Set())
  const cancelingRenameRef = React.useRef(false)
  const cancelingRenameResetRef = React.useRef<number | null>(null)

  React.useEffect(
    () => () => {
      if (cancelingRenameResetRef.current !== null) {
        window.clearTimeout(cancelingRenameResetRef.current)
      }
    },
    []
  )

  const toggleCollapse = React.useCallback((folderId: string) => {
    setCollapsedIds((prev) => {
      const next = new Set(prev)
      if (next.has(folderId)) next.delete(folderId)
      else next.add(folderId)
      return next
    })
  }, [])

  const handleCancelFolderRename = React.useCallback(() => {
    cancelingRenameRef.current = true
    if (cancelingRenameResetRef.current !== null) {
      window.clearTimeout(cancelingRenameResetRef.current)
    }
    cancelingRenameResetRef.current = window.setTimeout(() => {
      cancelingRenameRef.current = false
      cancelingRenameResetRef.current = null
    }, 0)
    onCancelFolderRename?.()
  }, [onCancelFolderRename])

  const handleFolderRenameInputBlur = React.useCallback(
    (folderId: string) => {
      if (cancelingRenameRef.current) {
        cancelingRenameRef.current = false
        if (cancelingRenameResetRef.current !== null) {
          window.clearTimeout(cancelingRenameResetRef.current)
          cancelingRenameResetRef.current = null
        }
        return
      }
      onCommitFolderRename?.(folderId)
    },
    [onCommitFolderRename]
  )

  const renderNode = (
    node: SourceFolderTreeNode,
    depth: number
  ): React.ReactElement => {
    const selectionState = selectionStateByFolderId[node.id] || "unchecked"
    const isActive = activeFolderId === node.id
    const isEditing = editingFolderId === node.id
    const hasChildren = node.children.length > 0
    const isCollapsed = collapsedIds.has(node.id)

    return (
      <div
        key={node.id}
        role="treeitem"
        aria-selected={isActive}
        aria-expanded={hasChildren ? !isCollapsed : undefined}
        className="space-y-1"
      >
        <div
          className={`group flex items-center gap-1.5 rounded-md px-2 py-1 ${
            isActive ? "bg-primary/10" : "hover:bg-surface2"
          }`}
          style={{ paddingLeft: `${depth * 12 + 8}px` }}
        >
          {hasChildren ? (
            <button
              type="button"
              aria-label={isCollapsed ? `Expand folder ${node.name}` : `Collapse folder ${node.name}`}
              onClick={() => toggleCollapse(node.id)}
              className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded text-text-muted hover:bg-surface hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {isCollapsed ? (
                <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
              )}
            </button>
          ) : (
            <span className="inline-block w-5 shrink-0" aria-hidden="true" />
          )}
          <Checkbox
            aria-label={`Select folder ${node.name}`}
            checked={selectionState === "checked"}
            indeterminate={selectionState === "indeterminate"}
            onChange={() => onToggleFolderSelection(node.id)}
          />
          {isEditing ? (
            <input
              autoFocus
              aria-label={`Rename folder ${node.name}`}
              className="min-w-0 flex-1 rounded border border-primary/40 bg-surface px-1.5 py-0.5 text-sm text-text outline-none focus:ring-2 focus:ring-focus"
              value={editingFolderName ?? node.name}
              onChange={(event) => onEditingFolderNameChange?.(event.target.value)}
              onBlur={() => handleFolderRenameInputBlur(node.id)}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault()
                  onCommitFolderRename?.(node.id)
                }
                if (event.key === "Escape") {
                  event.preventDefault()
                  handleCancelFolderRename()
                }
              }}
            />
          ) : (
            <button
              type="button"
              aria-label={`Focus folder ${node.name}`}
              className={`min-w-0 flex-1 truncate text-left text-sm outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                isActive ? "font-medium text-primary" : "text-text"
              }`}
              onClick={() => onFocusFolder(node.id)}
            >
              {node.name}
            </button>
          )}
          {!isEditing && (
            <div className="flex shrink-0 items-center gap-0.5 opacity-60 transition group-hover:opacity-100 focus-within:opacity-100 sm:opacity-0">
              {onStartFolderRename && (
                <Tooltip title={`Rename ${node.name}`}>
                  <button
                    type="button"
                    aria-label={`Rename folder ${node.name}`}
                    onClick={(event) => {
                      event.stopPropagation()
                      onStartFolderRename(node.id, node.name)
                    }}
                    className="rounded p-0.5 text-text-muted hover:bg-surface hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    <Pencil className="h-3 w-3" aria-hidden="true" />
                  </button>
                </Tooltip>
              )}
              {onDeleteFolder && (
                <Tooltip title={`Delete ${node.name}`}>
                  <button
                    type="button"
                    aria-label={`Delete folder ${node.name}`}
                    onClick={(event) => {
                      event.stopPropagation()
                      onDeleteFolder(node.id, node.name)
                    }}
                    className="rounded p-0.5 text-text-muted hover:bg-error/10 hover:text-error focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    <Trash2 className="h-3 w-3" aria-hidden="true" />
                  </button>
                </Tooltip>
              )}
            </div>
          )}
          <span className="shrink-0 text-[11px] text-text-muted">
            {node.sourceCount}
          </span>
        </div>
        {hasChildren && !isCollapsed && (
          <div role="group" className="space-y-1">
            {node.children.map((child) => renderNode(child, depth + 1))}
          </div>
        )}
      </div>
    )
  }

  return (
    <div
      className="rounded-lg border border-border/70 bg-surface/60 p-2"
      aria-label="Source folders"
    >
      <div className="mb-2 flex items-center justify-between gap-2 px-2">
        <span className="text-xs font-semibold uppercase tracking-[0.08em] text-text-muted">
          Folders
        </span>
        <div className="flex items-center gap-2">
          {activeFolderId && (
            <button
              type="button"
              className="rounded border border-border px-2 py-0.5 text-[11px] font-medium text-text-muted transition hover:bg-surface2 hover:text-text"
              onClick={onClearFocus}
            >
              All sources
            </button>
          )}
          <button
            type="button"
            className="rounded border border-primary/30 bg-primary/10 px-2 py-0.5 text-[11px] font-medium text-primary transition hover:bg-primary/15"
            onClick={onCreateFolder}
          >
            New folder
          </button>
        </div>
      </div>
      {nodes.length === 0 ? (
        <div className="rounded-md border border-dashed border-border/70 px-3 py-2 text-xs text-text-muted">
          <p className="font-medium text-text">No folders yet</p>
          <p className="mt-1">Create a folder to organize related sources.</p>
        </div>
      ) : (
        <div role="tree" aria-label="Source folders tree" className="space-y-1">
          {nodes.map((node) => renderNode(node, 0))}
        </div>
      )}
    </div>
  )
}
