import React, { useState, useCallback } from "react"
import { useTranslation } from "react-i18next"
import { Button, Modal, Input, Dropdown, Tooltip, message } from "antd"
import type { MenuProps } from "antd"
import { StickyNote } from "lucide-react"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { HIGHLIGHT_COLORS } from "../config"
import type { AnnotationColor } from "../types"

const { TextArea } = Input

interface PageNoteButtonProps {
  pageNumber?: number
  epubCfi?: string | null
  chapterTitle?: string | null
  variant?: "floating" | "toolbar"
}

/**
 * Button to add a page/chapter note without requiring text selection.
 * Works both as a per-page floating control (visible on touch & hover)
 * and as a toolbar control (for EPUB and touch accessibility).
 */
export const PageNoteButton: React.FC<PageNoteButtonProps> = ({
  pageNumber,
  epubCfi,
  chapterTitle,
  variant = "floating"
}) => {
  const { t } = useTranslation(["option", "common"])
  const [modalOpen, setModalOpen] = useState(false)
  const [noteText, setNoteText] = useState("")
  const [selectedColor, setSelectedColor] = useState<AnnotationColor>("yellow")

  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)
  const activeDocumentType = useDocumentWorkspaceStore((s) => s.activeDocumentType)
  const currentPage = useDocumentWorkspaceStore((s) => s.currentPage)
  const currentCfi = useDocumentWorkspaceStore((s) => s.currentCfi)
  const currentPercentage = useDocumentWorkspaceStore((s) => s.currentPercentage)
  const storeChapterTitle = useDocumentWorkspaceStore((s) => s.currentChapterTitle)
  const addAnnotation = useDocumentWorkspaceStore((s) => s.addAnnotation)

  const resolvedPage = pageNumber ?? currentPage
  const resolvedChapter = chapterTitle ?? storeChapterTitle
  const isEpub = activeDocumentType === "epub" || Boolean(epubCfi)

  const handleOpenModal = useCallback((color: AnnotationColor) => {
    setSelectedColor(color)
    setModalOpen(true)
  }, [])

  const handleClose = useCallback(() => {
    setModalOpen(false)
    setNoteText("")
  }, [])

  const handleSave = useCallback(() => {
    if (!activeDocumentId || !noteText.trim()) return

    const location = isEpub
      ? epubCfi || currentCfi || resolvedPage
      : resolvedPage

    addAnnotation({
      documentId: activeDocumentId,
      location,
      text: "", // Page/chapter notes have empty quote text
      color: selectedColor,
      note: noteText.trim(),
      annotationType: "page_note",
      ...(isEpub && resolvedChapter ? { chapterTitle: resolvedChapter } : {}),
      ...(isEpub ? { percentage: currentPercentage } : {})
    })

    message.success(t("option:documentWorkspace.noteAdded", "Note added"))
    handleClose()
  }, [
    activeDocumentId,
    isEpub,
    epubCfi,
    currentCfi,
    resolvedPage,
    resolvedChapter,
    currentPercentage,
    noteText,
    selectedColor,
    addAnnotation,
    handleClose,
    t
  ])

  const label = isEpub
    ? t("option:documentWorkspace.addChapterNote", "Add chapter note")
    : t("option:documentWorkspace.addPageNote", "Add page note")

  // Color menu items for dropdown
  const colorMenuItems: MenuProps["items"] = HIGHLIGHT_COLORS.map((c) => ({
    key: c.key,
    label: (
      <div className="flex items-center gap-2">
        <div
          className="h-4 w-4 rounded border border-border"
          style={{ backgroundColor: c.color }}
        />
        <span>{c.label}</span>
      </div>
    ),
    onClick: () => handleOpenModal(c.key)
  }))

  return (
    <>
      {variant === "toolbar" ? (
        <Tooltip title={label}>
          <button
            type="button"
            onClick={() => handleOpenModal(selectedColor)}
            className="flex min-h-11 min-w-11 items-center justify-center rounded p-1.5 text-text-muted hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-bg sm:min-h-8 sm:min-w-8"
            aria-label={label}
            title={label}
          >
            <StickyNote className="h-4 w-4" />
          </button>
        </Tooltip>
      ) : (
        <Dropdown
          menu={{ items: colorMenuItems }}
          trigger={["click"]}
          placement="bottomRight"
        >
          <Button
            type="text"
            size="small"
            icon={<StickyNote className="h-4 w-4" />}
            className="absolute right-2 top-2 z-10 bg-surface/85 shadow-sm opacity-100 transition-opacity [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 focus-visible:opacity-100 hover:bg-surface"
            title={label}
            aria-label={label}
          />
        </Dropdown>
      )}

      <Modal
        title={label}
        open={modalOpen}
        onCancel={handleClose}
        onOk={handleSave}
        okText={t("common:save", "Save")}
        cancelText={t("common:cancel", "Cancel")}
        okButtonProps={{ disabled: !noteText.trim() }}
      >
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-text-muted">
            <span>
              {isEpub
                ? resolvedChapter ||
                  t("option:documentWorkspace.currentSection", "Current section")
                : `${t("option:documentWorkspace.page", "Page")} ${resolvedPage}`}
            </span>
            <div className="flex items-center gap-1.5">
              {HIGHLIGHT_COLORS.map((c) => (
                <button
                  key={c.key}
                  type="button"
                  onClick={() => setSelectedColor(c.key)}
                  aria-label={c.label}
                  aria-pressed={selectedColor === c.key}
                  className={`h-5 w-5 rounded-full border-2 transition-transform ${
                    selectedColor === c.key ? "scale-110 border-primary" : "border-border"
                  }`}
                  style={{ backgroundColor: c.color }}
                />
              ))}
            </div>
          </div>
          <TextArea
            value={noteText}
            onChange={(e) => setNoteText(e.target.value)}
            placeholder={
              isEpub
                ? t(
                    "option:documentWorkspace.chapterNotePlaceholder",
                    "Write your note about this section..."
                  )
                : t(
                    "option:documentWorkspace.pageNotePlaceholder",
                    "Write your note about this page..."
                  )
            }
            autoSize={{ minRows: 4, maxRows: 10 }}
            autoFocus
          />
        </div>
      </Modal>
    </>
  )
}

export default PageNoteButton
