import React, { useState, useMemo, useCallback, useRef, useEffect } from "react"
import { useTranslation } from "react-i18next"
import {
  Empty,
  Spin,
  Button,
  Dropdown,
  Input,
  Modal,
  Tooltip,
  Segmented
} from "antd"
import type { MenuProps } from "antd"
import {
  Highlighter,
  StickyNote,
  Filter,
  SortAsc,
  SortDesc,
  Edit3,
  Trash2,
  ChevronRight,
  Search,
  X,
  Download,
  MessageSquare,
  ExternalLink,
  FilePlus2
} from "lucide-react"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { ExportAnnotationsModal } from "./ExportAnnotationsModal"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import {
  useAnnotations,
  useUpdateAnnotation,
  useDeleteAnnotation
} from "@/hooks/document-workspace"
import type { Annotation, AnnotationColor, DocumentType } from "../types"
import { useDocumentOperation } from "@/hooks/document-workspace/useDocumentOperation"
import { smoothScrollBehavior } from "@/utils/reduced-motion"
import { COLOR_BADGES, HIGHLIGHT_COLORS } from "../config"

const { TextArea } = Input

type SortOption = "date-desc" | "date-asc" | "page-asc" | "page-desc"
type TypeFilter = "all" | "highlight" | "page_note"

interface AnnotationCardProps {
  annotation: Annotation
  documentType: DocumentType | null
  pending: boolean
  focused?: boolean
  onNavigate: () => void
  onEdit: () => void
  onDelete: () => void
  onAskAI?: () => void
  onPromoteToNote?: () => void
}

const AnnotationCard: React.FC<AnnotationCardProps> = ({
  annotation,
  documentType,
  pending,
  focused = false,
  onNavigate,
  onEdit,
  onDelete,
  onAskAI,
  onPromoteToNote
}) => {
  const { t } = useTranslation(["option", "common"])
  const colorInfo = COLOR_BADGES[annotation.color]
  const cardRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (focused && cardRef.current) {
      cardRef.current.scrollIntoView?.({ behavior: smoothScrollBehavior(), block: "nearest" })
    }
  }, [focused])

  const isEpub = documentType === "epub"
  const pageNumber = typeof annotation.location === "number"
    ? annotation.location
    : parseInt(String(annotation.location), 10) || 0
  const isPageNote = annotation.annotationType === "page_note"

  let locationLabel: string
  if (isEpub) {
    if (annotation.chapterTitle) {
      locationLabel = annotation.chapterTitle
    } else if (annotation.percentage !== undefined) {
      locationLabel = `${Math.round(annotation.percentage)}%`
    } else {
      locationLabel = t("option:documentWorkspace.location", "Location")
    }
  } else {
    locationLabel = t("option:documentWorkspace.page", "Page") + " " + pageNumber
  }

  const pendingHint = t(
    "option:documentWorkspace.waitForSave",
    "Saving… available once sync completes"
  )

  return (
    <div
      ref={cardRef}
      data-annotation-card-id={annotation.id}
      className={`group relative rounded-lg border p-3 transition-colors ${colorInfo.bg} ${colorInfo.border} hover:border-primary/50 ${
        focused ? "ring-2 ring-primary" : ""
      }`}
    >
      {/* Header with location, type badge, and actions */}
      <div className="mb-2 flex items-start justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={onNavigate}
            className="flex items-center gap-1 text-xs text-text-muted hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            <span className="font-medium">
              {locationLabel}
            </span>
            <ChevronRight className="h-3 w-3" />
          </button>
          {isPageNote && (
            <span className="inline-flex items-center gap-1 rounded bg-surface px-1.5 py-0.5 text-[10px] text-text-muted">
              <StickyNote className="h-2.5 w-2.5" />
              {t("option:documentWorkspace.note", "Note")}
            </span>
          )}
          {pending && (
            <span
              role="status"
              className="inline-flex items-center rounded bg-surface px-1.5 py-0.5 text-[10px] font-medium text-text-muted"
            >
              {t("common:saving", "Saving…")}
            </span>
          )}
        </div>
        <div className="flex items-center gap-0.5 text-text-muted transition-colors">
          {onAskAI && (
            <Tooltip title={t("option:documentWorkspace.askAI", "Ask AI")}>
              <button
                type="button"
                aria-label={t("option:documentWorkspace.askAI", "Ask AI")}
                onClick={onAskAI}
                className="rounded p-1 hover:bg-surface2 hover:text-primary"
              >
                <MessageSquare className="h-3.5 w-3.5" />
              </button>
            </Tooltip>
          )}
          {onPromoteToNote && (
            <Tooltip title={pending ? pendingHint : t("option:documentWorkspace.promoteToNote", "Save to Notes")}>
              <button
                type="button"
                aria-label={t("option:documentWorkspace.promoteToNote", "Save to Notes")}
                disabled={pending}
                onClick={onPromoteToNote}
                className="rounded p-1 hover:bg-surface2 hover:text-primary disabled:cursor-not-allowed disabled:opacity-40"
                data-testid={`annotation-promote-note-${annotation.id}`}
              >
                <FilePlus2 className="h-3.5 w-3.5" />
              </button>
            </Tooltip>
          )}
          <Tooltip title={pending ? pendingHint : t("common:edit", "Edit")}>
            <button
              type="button"
              aria-label={t("common:edit", "Edit")}
              disabled={pending}
              onClick={onEdit}
              className="rounded p-1 hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Edit3 className="h-3.5 w-3.5" />
            </button>
          </Tooltip>
          <Tooltip title={pending ? pendingHint : t("common:delete", "Delete")}>
            <button
              type="button"
              aria-label={t("common:delete", "Delete")}
              disabled={pending}
              onClick={onDelete}
              className="rounded p-1 hover:bg-surface2 hover:text-danger disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </Tooltip>
        </div>
      </div>

      {/* Content: For highlights show quoted text, for page notes show the note directly */}
      {isPageNote ? (
        <p className="line-clamp-4 text-sm leading-relaxed">
          {annotation.note || t("option:documentWorkspace.emptyNote", "(No note text)")}
        </p>
      ) : (
        <>
          <p className="line-clamp-3 text-sm leading-relaxed">
            "{annotation.text}"
          </p>

          {annotation.note && (
            <div className="mt-2 flex items-start gap-1.5 rounded bg-surface/60 p-2">
              <StickyNote className="mt-0.5 h-3 w-3 shrink-0 text-text-muted" />
              <p className="line-clamp-2 text-xs text-text-muted">
                {annotation.note}
              </p>
            </div>
          )}
        </>
      )}

      {/* Timestamp */}
      <p className="mt-2 text-[10px] text-text-muted">
        {new Date(annotation.createdAt).toLocaleDateString(undefined, {
          month: "short",
          day: "numeric",
          hour: "2-digit",
          minute: "2-digit"
        })}
      </p>
    </div>
  )
}

interface EditNoteModalProps {
  annotation: Annotation | null
  open: boolean
  onClose: () => void
  onSave: (note: string, color: AnnotationColor) => void
  saving: boolean
  error: string | null
}

const EditNoteModal: React.FC<EditNoteModalProps> = ({
  annotation,
  open,
  onClose,
  onSave,
  saving,
  error
}) => {
  const { t } = useTranslation(["option", "common"])
  const [note, setNote] = useState(annotation?.note || "")
  const [color, setColor] = useState<AnnotationColor>(annotation?.color || "yellow")

  React.useEffect(() => {
    setNote(annotation?.note || "")
    setColor(annotation?.color || "yellow")
  }, [annotation])

  const isPageNote = annotation?.annotationType === "page_note"

  return (
    <Modal
      title={t("option:documentWorkspace.editNote", "Edit Note")}
      open={open}
      onCancel={onClose}
      onOk={() => onSave(note, color)}
      okText={t("common:save", "Save")}
      cancelText={t("common:cancel", "Cancel")}
      confirmLoading={saving}
      cancelButtonProps={{ disabled: saving }}
      closable={!saving}
      maskClosable={!saving}
      keyboard={!saving}
    >
      {error && <p role="alert" className="mb-3 text-sm text-danger">{error}</p>}
      {annotation && (
        <div className="space-y-4">
          {!isPageNote && annotation.text.trim().length > 0 && (
            <div className="rounded-lg border border-border bg-surface2 p-3">
              <p className="line-clamp-3 text-sm italic">"{annotation.text}"</p>
            </div>
          )}
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-text-muted">
              {t("option:documentWorkspace.color", "Color")}:
            </span>
            {HIGHLIGHT_COLORS.map((c) => (
              <button
                key={c.key}
                type="button"
                disabled={saving}
                onClick={() => setColor(c.key)}
                aria-label={c.label}
                aria-pressed={color === c.key}
                className={`h-6 w-6 rounded-full border-2 transition-transform ${
                  color === c.key ? "scale-110 border-primary" : "border-border"
                }`}
                style={{ backgroundColor: c.color }}
              />
            ))}
          </div>
          <div>
            <label className="mb-1.5 block text-sm font-medium">
              {t("option:documentWorkspace.noteLabel", "Note")}
            </label>
            <TextArea
              value={note}
              disabled={saving}
              onChange={(e) => setNote(e.target.value)}
              placeholder={t(
                "option:documentWorkspace.notePlaceholder",
                "Add a note about this highlight..."
              )}
              autoSize={{ minRows: 3, maxRows: 6 }}
            />
          </div>
        </div>
      )}
    </Modal>
  )
}

/**
 * AnnotationsPanel - Displays and manages document annotations.
 *
 * Features:
 * - List all highlights/notes grouped by page
 * - Filter by color
 * - Sort by date or page
 * - Click to navigate to annotation location
 * - Edit/delete annotations
 */
export const AnnotationsPanel: React.FC = () => {
  const { t } = useTranslation(["option", "common"])

  // Store state
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)
  const activeDocumentType = useDocumentWorkspaceStore((s) => s.activeDocumentType)
  const annotations = useDocumentWorkspaceStore((s) => s.annotations)
  const pending = useDocumentWorkspaceStore((s) => s.pendingAnnotations)
  const focusedAnnotationId = useDocumentWorkspaceStore((s) => s.focusedAnnotationId)
  const setFocusedAnnotationId = useDocumentWorkspaceStore((s) => s.setFocusedAnnotationId)
  const annotationsSearchPrefill = useDocumentWorkspaceStore((s) => s.annotationsSearchPrefill)
  const setAnnotationsSearchPrefill = useDocumentWorkspaceStore((s) => s.setAnnotationsSearchPrefill)
  const queueSelectionPrompt = useDocumentWorkspaceStore((s) => s.queueSelectionPrompt)
  const workspaceAuthority = useDocumentWorkspaceStore((s) => s.workspaceAuthority)
  const operation = useDocumentOperation()
  const dialogOwner = useRef(operation)
  const dialogRevision = useRef(0)
  const setCurrentPage = useDocumentWorkspaceStore((s) => s.setCurrentPage)

  // Local state
  const [colorFilter, setColorFilter] = useState<AnnotationColor | "all">("all")
  const [typeFilter, setTypeFilter] = useState<TypeFilter>("all")
  const [sortOption, setSortOption] = useState<SortOption>("date-desc")
  const [searchQuery, setSearchQuery] = useState("")
  const [editingAnnotation, setEditingAnnotation] = useState<Annotation | null>(null)
  const [exportModalOpen, setExportModalOpen] = useState(false)
  const [deletingAnnotation, setDeletingAnnotation] = useState<Annotation | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)

  useEffect(() => {
    if (annotationsSearchPrefill) {
      setSearchQuery(annotationsSearchPrefill)
      setAnnotationsSearchPrefill(null)
    }
  }, [annotationsSearchPrefill, setAnnotationsSearchPrefill])

  useEffect(() => {
    if (!focusedAnnotationId) return
    const timer = window.setTimeout(() => setFocusedAnnotationId(null), 3500)
    return () => window.clearTimeout(timer)
  }, [focusedAnnotationId, setFocusedAnnotationId])

  useEffect(() => {
    dialogRevision.current += 1
    setEditingAnnotation(null)
    setDeletingAnnotation(null)
    setExportModalOpen(false)
    setActionError(null)
  }, [activeDocumentId, operation])

  // Get document title for export
  const openDocuments = useDocumentWorkspaceStore((s) => s.openDocuments)
  const activeDocument = openDocuments.find((d) => d.id === activeDocumentId)
  const documentTitle = activeDocument?.title || "Document"

  // Query hooks
  const { isLoading, error } = useAnnotations(activeDocumentId)
  const updateMutation = useUpdateAnnotation()
  const deleteMutation = useDeleteAnnotation()

  // Filter and sort annotations
  const filteredAnnotations = useMemo(() => {
    let result = annotations.filter(annotation => annotation.documentId === activeDocumentId)

    // Filter by type
    if (typeFilter !== "all") {
      result = result.filter((ann) => {
        const annType = ann.annotationType ?? "highlight"
        return annType === typeFilter
      })
    }

    // Filter by color
    if (colorFilter !== "all") {
      result = result.filter((ann) => ann.color === colorFilter)
    }

    // Filter by search query
    if (searchQuery.trim()) {
      const query = searchQuery.toLowerCase()
      result = result.filter(
        (ann) =>
          ann.text.toLowerCase().includes(query) ||
          (ann.note && ann.note.toLowerCase().includes(query))
      )
    }

    // Sort
    result.sort((a, b) => {
      switch (sortOption) {
        case "date-desc":
          return new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime()
        case "date-asc":
          return new Date(a.createdAt).getTime() - new Date(b.createdAt).getTime()
        case "page-asc": {
          // For EPUB: use percentage for sorting (CFI strings can't be reliably compared)
          // For PDF: use page number
          const isEpubA = typeof a.location === "string"
          const isEpubB = typeof b.location === "string"
          if (isEpubA && isEpubB) {
            // Both EPUB: sort by percentage
            const pctA = a.percentage ?? 0
            const pctB = b.percentage ?? 0
            return pctA - pctB
          }
          const pageA = typeof a.location === "number" ? a.location : parseInt(String(a.location), 10) || 0
          const pageB = typeof b.location === "number" ? b.location : parseInt(String(b.location), 10) || 0
          return pageA - pageB
        }
        case "page-desc": {
          // For EPUB: use percentage for sorting (CFI strings can't be reliably compared)
          // For PDF: use page number
          const isEpubA = typeof a.location === "string"
          const isEpubB = typeof b.location === "string"
          if (isEpubA && isEpubB) {
            // Both EPUB: sort by percentage (descending)
            const pctA = a.percentage ?? 0
            const pctB = b.percentage ?? 0
            return pctB - pctA
          }
          const pageA = typeof a.location === "number" ? a.location : parseInt(String(a.location), 10) || 0
          const pageB = typeof b.location === "number" ? b.location : parseInt(String(b.location), 10) || 0
          return pageB - pageA
        }
        default:
          return 0
      }
    })

    return result
  }, [annotations, activeDocumentId, typeFilter, colorFilter, sortOption, searchQuery])

  // Handlers
  const handleNavigate = useCallback((annotation: Annotation) => {
    if (activeDocumentType === "epub" && typeof annotation.location === "string") {
      // EPUB: navigate to CFI location
      window.dispatchEvent(
        new CustomEvent("epub-navigate-cfi", {
          detail: { cfi: annotation.location, documentId: activeDocumentId }
        })
      )
    } else {
      // PDF: navigate to page
      const page = typeof annotation.location === "number"
        ? annotation.location
        : parseInt(String(annotation.location), 10) || 1
      setCurrentPage(page)
    }
  }, [activeDocumentType, activeDocumentId, setCurrentPage])

  const antdMessage = useAntdMessage()
  const handlePromoteToNote = useCallback(async (annotation: Annotation) => {
    const locationText =
      activeDocumentType === "epub"
        ? annotation.chapterTitle || String(annotation.location || "")
        : `Page ${annotation.location}`
    const title = `Document note (${locationText})`
    const parts: string[] = []
    if (annotation.text?.trim()) parts.push(`> ${annotation.text.trim()}`)
    if (annotation.note?.trim()) parts.push(annotation.note.trim())
    parts.push(`\n*Source: Document #${annotation.documentId} · ${locationText}*`)
    try {
      await tldwClient.createNote(parts.join("\n\n"), {
        title,
        keywords: ["document-annotation"]
      })
      antdMessage.success(t("option:documentWorkspace.promotedToNote", "Saved to Notes"))
    } catch (err: any) {
      antdMessage.error(
        err?.message ||
          t("option:documentWorkspace.promoteToNoteError", "Could not save annotation to Notes.")
      )
    }
  }, [activeDocumentType, antdMessage, t])

  const handleEdit = useCallback((annotation: Annotation) => {
    if (!operation?.isCurrent() || pending.some(item => item.id === annotation.id)) return
    dialogOwner.current = operation
    dialogRevision.current += 1
    setActionError(null)
    setEditingAnnotation(annotation)
  }, [operation, pending])

  const handleSaveNote = useCallback(async (note: string, color: AnnotationColor) => {
    const owner = dialogOwner.current
    const revision = dialogRevision.current
    if (!editingAnnotation || !owner?.isCurrent() || editingAnnotation.documentId !== activeDocumentId) return
    setActionError(null)
    try {
      await updateMutation.mutateAsync({
        mediaId: editingAnnotation.documentId,
        annotationId: editingAnnotation.id,
        updates: { note, color }
      })
      if (owner.isCurrent() && revision === dialogRevision.current) setEditingAnnotation(null)
    } catch {
      if (owner.isCurrent() && revision === dialogRevision.current) setActionError(t("option:documentWorkspace.saveNoteError", "Could not save the note. Your changes are still here."))
    }
  }, [editingAnnotation, activeDocumentId, updateMutation, t])

  const handleAskAI = useCallback((annotation: Annotation) => {
    if (!activeDocumentId) return
    const snippet = annotation.text?.trim() || annotation.note?.trim()
    if (!snippet) return
    const prompt = annotation.note?.trim() && annotation.text?.trim()
      ? `Regarding this passage: "${annotation.text.trim()}" (my note: "${annotation.note.trim()}") — explain and expand on it.`
      : `Explain this passage: "${snippet}"`
    queueSelectionPrompt(activeDocumentId, workspaceAuthority, prompt)
  }, [activeDocumentId, queueSelectionPrompt, workspaceAuthority])

  const handleDelete = useCallback((annotation: Annotation) => {
    if (!operation?.isCurrent() || pending.some(item => item.id === annotation.id)) return
    dialogOwner.current = operation
    dialogRevision.current += 1
    setActionError(null)
    setDeletingAnnotation(annotation)
  }, [operation, pending])

  const confirmDelete = async () => {
    const owner = dialogOwner.current
    const revision = dialogRevision.current
    if (!deletingAnnotation || !owner?.isCurrent() || deletingAnnotation.documentId !== activeDocumentId) return
    setActionError(null)
    try {
      await deleteMutation.mutateAsync({mediaId: deletingAnnotation.documentId, annotationId: deletingAnnotation.id})
      if (owner.isCurrent() && revision === dialogRevision.current) setDeletingAnnotation(null)
    } catch {
      if (owner.isCurrent() && revision === dialogRevision.current) setActionError(t("option:documentWorkspace.deleteNoteError", "Could not delete the annotation. It has been kept."))
    }
  }

  // Color filter menu
  const colorFilterItems: MenuProps["items"] = [
    { key: "all", label: t("option:documentWorkspace.allColors", "All colors") },
    { type: "divider" },
    ...Object.entries(COLOR_BADGES).map(([color, info]) => ({
      key: color,
      label: (
        <span className="flex items-center gap-2">
          <span className={`h-3 w-3 rounded-full ${info.bg} ${info.border} border`} />
          {info.label}
        </span>
      )
    }))
  ]

  // Sort menu (adaptive location label for EPUB vs PDF)
  const sortItems: MenuProps["items"] = [
    { key: "date-desc", label: t("option:documentWorkspace.newestFirst", "Newest first") },
    { key: "date-asc", label: t("option:documentWorkspace.oldestFirst", "Oldest first") },
    { type: "divider" },
    {
      key: "page-asc",
      label:
        activeDocumentType === "epub"
          ? t("option:documentWorkspace.locationAsc", "Location (start to end)")
          : t("option:documentWorkspace.pageAsc", "Page (low to high)")
    },
    {
      key: "page-desc",
      label:
        activeDocumentType === "epub"
          ? t("option:documentWorkspace.locationDesc", "Location (end to start)")
          : t("option:documentWorkspace.pageDesc", "Page (high to low)")
    }
  ]

  // No document selected
  if (!activeDocumentId) {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <Empty
          description={t(
            "option:documentWorkspace.noDocumentSelected",
            "No document selected"
          )}
        />
      </div>
    )
  }

  // Loading state
  if (isLoading) {
    return (
      <div className="flex h-full items-center justify-center">
        <Spin />
      </div>
    )
  }

  // Error state
  if (error) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-2 p-4 text-center">
        <p className="text-sm text-danger">
          {t("option:documentWorkspace.loadAnnotationsError", "Failed to load annotations")}
        </p>
      </div>
    )
  }

  return (
    <div className="flex h-full flex-col">
      {/* Toolbar */}
      <div className="flex flex-col gap-2 border-b border-border p-3">
        {/* Type filter - segmented control */}
        <Segmented
          value={typeFilter}
          onChange={(value) => setTypeFilter(value as TypeFilter)}
          options={[
            { value: "all", label: t("option:documentWorkspace.allTypes", "All") },
            { value: "highlight", label: t("option:documentWorkspace.highlights", "Highlights") },
            { value: "page_note", label: t("option:documentWorkspace.notes", "Notes") }
          ]}
          size="small"
          block
        />

        {/* Search */}
        <div className="relative">
          <Search className="absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-text-muted" />
          <Input
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder={t("option:documentWorkspace.searchAnnotations", "Search annotations...")}
            aria-label={t("option:documentWorkspace.searchAnnotations", "Search annotations")}
            className="pl-8 pr-8"
            size="small"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => setSearchQuery("")}
              aria-label={t("option:documentWorkspace.clearSearch", "Clear search")}
              className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-0.5 text-text-muted hover:text-text"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        {/* Filter and Sort */}
        <div className="flex items-center justify-between gap-1">
          <div className="flex items-center gap-1.5">
            <Dropdown
              menu={{
                items: colorFilterItems,
                onClick: ({ key }) => setColorFilter(key as AnnotationColor | "all")
              }}
              trigger={["click"]}
            >
              <Button
                size="small"
                icon={<Filter className="h-3.5 w-3.5" />}
                className="flex items-center gap-1"
              >
                {colorFilter === "all"
                  ? t("option:documentWorkspace.filter", "Filter")
                  : COLOR_BADGES[colorFilter].label}
              </Button>
            </Dropdown>

            <Dropdown
              menu={{
                items: sortItems,
                onClick: ({ key }) => setSortOption(key as SortOption)
              }}
              trigger={["click"]}
            >
              <Button
                size="small"
                icon={
                  sortOption.includes("desc") ? (
                    <SortDesc className="h-3.5 w-3.5" />
                  ) : (
                    <SortAsc className="h-3.5 w-3.5" />
                  )
                }
                className="flex items-center gap-1"
              >
                {t("option:documentWorkspace.sort", "Sort")}
              </Button>
            </Dropdown>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-xs text-text-muted">
              {filteredAnnotations.length} {t("option:documentWorkspace.annotationsCount", "items")}
            </span>
            <Tooltip title={t("option:documentWorkspace.allHighlights", "View All Highlights")}>
              <a
                href="/collections?tab=highlights"
                aria-label={t("option:documentWorkspace.allHighlights", "View All Highlights")}
                className="inline-flex h-6 w-6 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-primary"
              >
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </Tooltip>
            <Tooltip title={t("option:documentWorkspace.exportAnnotations", "Export")}>
              <Button
                size="small"
                type="text"
                aria-label={t("option:documentWorkspace.exportAnnotations", "Export annotations")}
                icon={<Download className="h-3.5 w-3.5" />}
                onClick={() => setExportModalOpen(true)}
                disabled={!annotations.some(annotation => annotation.documentId === activeDocumentId)}
              />
            </Tooltip>
          </div>
        </div>
      </div>

      {/* Annotations list */}
      <div className="flex-1 overflow-y-auto p-3">
        {filteredAnnotations.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
            <div className="rounded-full bg-surface2 p-4">
              {typeFilter === "page_note" ? (
                <StickyNote className="h-8 w-8 text-text-muted" />
              ) : (
                <Highlighter className="h-8 w-8 text-text-muted" />
              )}
            </div>
            <div>
              <p className="text-sm font-medium">
                {searchQuery || colorFilter !== "all" || typeFilter !== "all"
                  ? t("option:documentWorkspace.noMatchingAnnotations", "No matching highlights or notes")
                  : t("option:documentWorkspace.noAnnotations", "No highlights or notes yet")}
              </p>
              <p className="mt-1 text-xs text-text-muted">
                {searchQuery || colorFilter !== "all" || typeFilter !== "all"
                  ? t("option:documentWorkspace.tryDifferentFilter", "Try a different filter")
                  : t(
                      "option:documentWorkspace.selectTextToHighlight",
                      "Select text in the document to highlight"
                    )}
              </p>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            {filteredAnnotations.map((annotation) => (
              <AnnotationCard
                key={annotation.id}
                annotation={annotation}
                documentType={activeDocumentType}
                pending={pending.some(item => item.id === annotation.id)}
                focused={focusedAnnotationId === annotation.id}
                onNavigate={() => handleNavigate(annotation)}
                onEdit={() => handleEdit(annotation)}
                onDelete={() => handleDelete(annotation)}
                onAskAI={() => handleAskAI(annotation)}
                onPromoteToNote={() => {
                  void handlePromoteToNote(annotation)
                }}
              />
            ))}
          </div>
        )}
      </div>

      <Modal
        title={t("option:documentWorkspace.deleteAnnotation", "Delete annotation")}
        open={Boolean(deletingAnnotation)}
        onCancel={() => { if (!deleteMutation.isPending) {dialogRevision.current += 1; setDeletingAnnotation(null)} }}
        onOk={confirmDelete}
        okText={t("common:delete", "Delete")}
        okButtonProps={{ danger: true }}
        cancelText={t("common:cancel", "Cancel")}
        confirmLoading={deleteMutation.isPending}
        cancelButtonProps={{disabled: deleteMutation.isPending}}
        closable={!deleteMutation.isPending}
        maskClosable={!deleteMutation.isPending}
        keyboard={!deleteMutation.isPending}
      >
        {actionError && <p role="alert" className="mb-3 text-sm text-danger">{actionError}</p>}
        <p>{t("option:documentWorkspace.deleteAnnotationConfirm", "Delete this annotation from the saved document?")}</p>
      </Modal>
      {/* Edit note modal */}
      <EditNoteModal
        annotation={editingAnnotation}
        open={!!editingAnnotation}
        onClose={() => {if (!updateMutation.isPending) {dialogRevision.current += 1; setEditingAnnotation(null)}}}
        onSave={handleSaveNote}
        saving={updateMutation.isPending}
        error={actionError}
      />

      {/* Export annotations modal */}
      <ExportAnnotationsModal
        key={activeDocumentId ?? "none"}
        open={exportModalOpen}
        documentId={activeDocumentId}
        hasPendingWrites={updateMutation.isPending || deleteMutation.isPending || editingAnnotation !== null}
        onClose={() => setExportModalOpen(false)}
        annotations={annotations.filter(annotation => annotation.documentId === activeDocumentId)}
        documentTitle={documentTitle}
        documentType={activeDocumentType}
      />
    </div>
  )
}
