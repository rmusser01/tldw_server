import React, { useId, useRef, useEffect } from "react"
import { smoothScrollBehavior } from "@/utils/reduced-motion"
import { useTranslation } from "react-i18next"
import { Tooltip } from "antd"
import { X, FileText, BookOpen, Plus } from "lucide-react"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import type { OpenDocument } from "./types"

interface DocumentTabProps {
  document: OpenDocument
  isActive: boolean
  onSelect: () => void
  onClose: () => void
  onKeyDown: React.KeyboardEventHandler<HTMLButtonElement>
}

const DocumentTab: React.FC<DocumentTabProps> = ({
  document,
  isActive,
  onSelect,
  onClose,
  onKeyDown
}) => {
  const { t } = useTranslation(["option", "common"])
  const id = useId()
  const Icon = document.type === "epub" ? BookOpen : FileText

  return (
    <div
      className={`
        group relative flex items-center pr-2 min-w-0 max-w-[200px]
        border-r border-border select-none
        transition-colors duration-150
        ${isActive
          ? "bg-surface text-text border-b-2 border-b-primary"
          : "bg-surface2 text-text-subtle hover:bg-elevated hover:text-text"
        }
      `}
    >
      <button
        type="button"
        role="tab"
        aria-selected={isActive}
        aria-labelledby={`${id}-title`}
        tabIndex={isActive ? 0 : -1}
        onClick={onSelect}
        onKeyDown={onKeyDown}
        className="flex min-w-0 items-center gap-2 self-stretch py-2 pl-3 pr-1 focus-visible:outline focus-visible:-outline-offset-2 focus-visible:outline-primary"
      >
        <Icon className="h-4 w-4 shrink-0" />
        <Tooltip title={document.title} mouseEnterDelay={0.5}>
          <span id={`${id}-title`} className="truncate text-sm">{document.title}</span>
        </Tooltip>
      </button>
      <Tooltip title={t("option:documentWorkspace.closeDocument", "Close document")}>
        <button
          type="button"
          onClick={onClose}
          className={`
            ml-1 p-1 rounded shrink-0
            opacity-70 sm:opacity-0 group-hover:opacity-100 focus:opacity-100
            hover:bg-elevated focus:outline-none focus:ring-1 focus:ring-primary
            transition-opacity duration-150
          `}
          aria-labelledby={`${id}-close ${id}-title`}
        >
          <span id={`${id}-close`} className="sr-only">{t("common:close", "Close")}</span>
          <X className="h-3.5 w-3.5" />
        </button>
      </Tooltip>
      {/* Reading progress bar */}
      {document.viewerState && (
        <div
          className="pointer-events-none absolute bottom-0 left-0 h-0.5 bg-primary/40 transition-all duration-300"
          style={{
            width: `${
              document.type === "epub"
                ? document.viewerState.currentPercentage
                : document.viewerState.totalPages > 0
                  ? (document.viewerState.currentPage / document.viewerState.totalPages) * 100
                  : 0
            }%`
          }}
        />
      )}
    </div>
  )
}

/**
 * DocumentTabBar - Displays open documents as clickable tabs
 *
 * Features:
 * - Shows all open documents with icons based on type (PDF/EPUB)
 * - Allows switching between documents by clicking tabs
 * - Close button on each tab (visible on hover)
 * - Active tab is visually highlighted
 * - Horizontal scrolling when many documents are open
 * - Keyboard navigation support
 */
export const DocumentTabBar: React.FC<{
  onOpenPicker?: () => void
  onCloseDocument?: (id: number) => void
  openButtonRef?: React.RefObject<HTMLButtonElement | null>
  hideSingle?: boolean
}> = ({
  onOpenPicker,
  onCloseDocument,
  openButtonRef,
  hideSingle = false
}) => {
  const { t } = useTranslation(["option", "common"])
  const tabsContainerRef = useRef<HTMLDivElement>(null)
  const requestedClose = useRef<number | null>(null)

  const openDocuments = useDocumentWorkspaceStore((s) => s.openDocuments)
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)
  const setActiveDocument = useDocumentWorkspaceStore((s) => s.setActiveDocument)
  const closeDocument = useDocumentWorkspaceStore((s) => s.closeDocument)

  // Scroll active tab into view when it changes
  useEffect(() => {
    if (tabsContainerRef.current && activeDocumentId !== null) {
      const activeTab = tabsContainerRef.current.querySelector(
        '[aria-selected="true"]'
      )
      if (activeTab) {
        activeTab.scrollIntoView({ behavior: smoothScrollBehavior(), block: "nearest", inline: "nearest" })
      }
    }
  }, [activeDocumentId])

  // A close can wait for unsaved highlights. Move focus only once the document is gone.
  useEffect(() => {
    if (requestedClose.current === null || openDocuments.some(doc => doc.id === requestedClose.current)) return
    requestedClose.current = null
    const activeTab = tabsContainerRef.current?.querySelector<HTMLButtonElement>('[role="tab"][aria-selected="true"]')
    const focusTarget = activeTab ?? openButtonRef?.current
    focusTarget?.focus()
  }, [openDocuments, openButtonRef])

  const handleCloseDocument = (id: number) => {
    requestedClose.current = id
    const close = onCloseDocument ?? closeDocument
    close(id)
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, index: number) => {
    const count = openDocuments.length
    let nextIndex: number

    if (e.key === "ArrowLeft") {
      nextIndex = (index + count - 1) % count
    } else if (e.key === "ArrowRight") {
      nextIndex = (index + 1) % count
    } else if (e.key === "Home") {
      nextIndex = 0
    } else if (e.key === "End") {
      nextIndex = count - 1
    } else {
      return
    }
    e.preventDefault()
    e.stopPropagation()
    setActiveDocument(openDocuments[nextIndex].id)
    tabsContainerRef.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[nextIndex]?.focus()
  }

  // Don't render if no documents are open (or single doc when hideSingle is set)
  if (openDocuments.length === 0 || (hideSingle && openDocuments.length <= 1)) {
    return null
  }

  return (
    <div className="flex h-9 shrink-0 items-center border-b border-border bg-surface2 overflow-hidden">
      <div
        ref={tabsContainerRef}
        className="flex flex-1 items-stretch overflow-x-auto scrollbar-thin scrollbar-track-transparent scrollbar-thumb-border"
        role="tablist"
        aria-label={t("option:documentWorkspace.openDocuments", "Open documents")}
      >
        {openDocuments.map((doc, index) => (
          <DocumentTab
            key={doc.id}
            document={doc}
            isActive={doc.id === activeDocumentId}
            onSelect={() => setActiveDocument(doc.id)}
            onClose={() => handleCloseDocument(doc.id)}
            onKeyDown={e => handleKeyDown(e, index)}
          />
        ))}
      </div>
      {onOpenPicker && (
        <Tooltip title={t("option:documentWorkspace.openDocument", "Open document")}>
          <button
            type="button"
            onClick={onOpenPicker}
            className="mx-2 flex h-7 w-7 items-center justify-center rounded border border-dashed border-border text-text-subtle hover:bg-elevated hover:text-text"
            aria-label={t("option:documentWorkspace.openDocument", "Open document")}
          >
            <Plus className="h-4 w-4" />
          </button>
        </Tooltip>
      )}
    </div>
  )
}

export default DocumentTabBar
