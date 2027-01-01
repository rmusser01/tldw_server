import React, { useEffect, useState } from "react"
import { useTranslation } from "react-i18next"
import { Dropdown, Input, Select, Tooltip, Progress, type MenuProps } from "antd"
import {
  ChevronLeft,
  ChevronRight,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  LayoutGrid,
  FileText,
  List,
  MoreHorizontal,
  Search,
  Sun,
  Moon,
  BookOpen
} from "lucide-react"
import type { ViewMode, DocumentType, PdfZoomMode, PdfAppearance } from "../types"
import {
  DEFAULT_ZOOM_LEVEL,
  MIN_ZOOM_LEVEL,
  MAX_ZOOM_LEVEL,
  ZOOM_STEP
} from "../types"
import { useMobile } from "@/hooks/useMediaQuery"
import { EpubSettingsPanel } from "./EpubViewer/EpubSettingsPanel"
import { TTSPanel } from "./TTSPanel"
import { PageNoteButton } from "./PageNoteButton"

interface ViewerToolbarProps {
  currentPage: number
  totalPages: number
  zoomLevel: number
  pdfZoomMode?: PdfZoomMode
  pdfAppearance?: PdfAppearance
  viewMode: ViewMode
  documentType?: DocumentType | null
  /** For EPUB: percentage complete (0-100) */
  percentage?: number
  /** For EPUB: current chapter title */
  chapterTitle?: string | null
  getDefaultText?: () => string | null
  onPageChange: (page: number) => void
  onZoomChange: (zoom: number) => void
  onPdfZoomModeChange?: (mode: PdfZoomMode) => void
  onPdfAppearanceChange?: (appearance: PdfAppearance) => void
  onViewModeChange: (mode: ViewMode) => void
  onPreviousPage: () => void
  onNextPage: () => void
  onOpenSearch?: () => void
}

const ZOOM_PRESETS = [25, 50, 75, 100, 125, 150, 200, 300, 400]
const TOOLBAR_ICON_BUTTON_CLASS =
  "flex min-h-11 min-w-11 sm:min-h-8 sm:min-w-8 items-center justify-center rounded p-1.5 text-text-muted hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-bg"

const PDF_APPEARANCE_CYCLE: PdfAppearance[] = ["original", "dark", "sepia"]

export const ViewerToolbar: React.FC<ViewerToolbarProps> = ({
  currentPage,
  totalPages,
  zoomLevel,
  pdfZoomMode = "custom",
  pdfAppearance = "original",
  viewMode,
  documentType,
  percentage = 0,
  chapterTitle,
  getDefaultText,
  onPageChange,
  onZoomChange,
  onPdfZoomModeChange,
  onPdfAppearanceChange,
  onViewModeChange,
  onPreviousPage,
  onNextPage,
  onOpenSearch
}) => {
  const { t } = useTranslation(["option", "common"])
  const [pageDraft, setPageDraft] = useState(String(currentPage))

  useEffect(() => {
    setPageDraft(String(currentPage))
  }, [currentPage])

  const isEpub = documentType === "epub"

  const commitPageDraft = (raw: string) => {
    const value = parseInt(raw, 10)
    if (isNaN(value)) {
      setPageDraft(String(currentPage))
      return
    }
    const maxPage = totalPages || 1
    const clamped = Math.max(1, Math.min(value, maxPage))
    setPageDraft(String(clamped))
    if (clamped !== currentPage) {
      onPageChange(clamped)
    }
  }

  const handleZoomIn = () => {
    onPdfZoomModeChange?.("custom")
    const newZoom = Math.min(zoomLevel + ZOOM_STEP, MAX_ZOOM_LEVEL)
    onZoomChange(newZoom)
  }

  const handleZoomOut = () => {
    onPdfZoomModeChange?.("custom")
    const newZoom = Math.max(zoomLevel - ZOOM_STEP, MIN_ZOOM_LEVEL)
    onZoomChange(newZoom)
  }

  const handleResetZoom = () => {
    onPdfZoomModeChange?.("custom")
    onZoomChange(DEFAULT_ZOOM_LEVEL)
  }

  const handleZoomSelectChange = (value: string | number) => {
    if (value === "fit-width" || value === "fit-page") {
      onPdfZoomModeChange?.(value)
      return
    }
    onPdfZoomModeChange?.("custom")
    onZoomChange(Number(value))
  }

  const handleCycleAppearance = () => {
    const idx = PDF_APPEARANCE_CYCLE.indexOf(pdfAppearance)
    const next = PDF_APPEARANCE_CYCLE[(idx + 1) % PDF_APPEARANCE_CYCLE.length]
    onPdfAppearanceChange?.(next)
  }

  const appearanceLabel =
    pdfAppearance === "dark"
      ? t("option:documentWorkspace.pdfAppearanceDark", "Page theme: Dark")
      : pdfAppearance === "sepia"
        ? t("option:documentWorkspace.pdfAppearanceSepia", "Page theme: Sepia")
        : t("option:documentWorkspace.pdfAppearanceOriginal", "Page theme: Original")

  const viewModeOptions = [
    {
      value: "single" as ViewMode,
      label: (
        <span className="flex items-center gap-1.5">
          <FileText className="h-4 w-4" />
          {t("option:documentWorkspace.singlePage", "Single")}
        </span>
      )
    },
    {
      value: "continuous" as ViewMode,
      label: (
        <span className="flex items-center gap-1.5">
          <List className="h-4 w-4" />
          {t("option:documentWorkspace.continuous", "Continuous")}
        </span>
      )
    },
    {
      value: "thumbnails" as ViewMode,
      label: (
        <span className="flex items-center gap-1.5">
          <LayoutGrid className="h-4 w-4" />
          {t("option:documentWorkspace.thumbnails", "Thumbnails")}
        </span>
      )
    }
  ]

  const isMobile = useMobile()

  // Build overflow menu items for secondary controls on mobile
  const overflowItems: NonNullable<MenuProps["items"]> = []
  if (!isEpub) {
    viewModeOptions.forEach((opt) => {
      overflowItems.push({
        key: `view-${opt.value}`,
        label: (
          <span className={`flex items-center gap-2 ${viewMode === opt.value ? "text-primary font-medium" : ""}`}>
            {opt.label}
          </span>
        ),
        onClick: () => onViewModeChange(opt.value)
      })
    })
    overflowItems.push({ key: "divider-1", type: "divider" })
    overflowItems.push({
      key: "fit-width",
      label: t("option:documentWorkspace.fitWidth", "Fit Width"),
      onClick: () => onPdfZoomModeChange?.("fit-width")
    })
    overflowItems.push({
      key: "fit-page",
      label: t("option:documentWorkspace.fitPage", "Fit Page"),
      onClick: () => onPdfZoomModeChange?.("fit-page")
    })
    overflowItems.push({
      key: "appearance",
      label: appearanceLabel,
      onClick: handleCycleAppearance
    })
    overflowItems.push({
      key: "reset-zoom",
      label: (
        <span className="flex items-center gap-2">
          <RotateCcw className="h-4 w-4" />
          {t("option:documentWorkspace.resetZoom", "Reset zoom")}
        </span>
      ),
      onClick: handleResetZoom
    })
  }

  const zoomSelectValue: string | number =
    pdfZoomMode === "fit-width" || pdfZoomMode === "fit-page"
      ? pdfZoomMode
      : zoomLevel

  return (
    <div className="flex h-11 sm:h-10 shrink-0 items-center justify-between gap-1 border-b border-border bg-surface px-2">
      {/* Left: EPUB chapter title or PDF view mode */}
      {isEpub ? (
        <div className="flex min-w-0 max-w-[200px] items-center">
          <span className="truncate text-sm text-text-muted" title={chapterTitle || undefined}>
            {chapterTitle || ""}
          </span>
        </div>
      ) : !isMobile ? (
        <div className="flex items-center gap-1">
          <Select
            aria-label={t("option:documentWorkspace.viewMode", "View mode")}
            value={viewMode}
            onChange={onViewModeChange}
            size="small"
            className="w-32"
            options={viewModeOptions}
          />
          {onPdfAppearanceChange && (
            <Tooltip title={appearanceLabel}>
              <button
                type="button"
                onClick={handleCycleAppearance}
                className={TOOLBAR_ICON_BUTTON_CLASS}
                aria-label={appearanceLabel}
                data-testid="pdf-appearance-toggle"
              >
                {pdfAppearance === "dark" ? (
                  <Moon className="h-4 w-4" />
                ) : pdfAppearance === "sepia" ? (
                  <BookOpen className="h-4 w-4" />
                ) : (
                  <Sun className="h-4 w-4" />
                )}
              </button>
            </Tooltip>
          )}
        </div>
      ) : (
        <div />
      )}

      {/* Center: Zoom controls (PDF) */}
      {!isEpub && (
        <div className="flex items-center gap-1">
          <Tooltip title={t("option:documentWorkspace.zoomOut", "Zoom out")}>
            <button
              type="button"
              onClick={handleZoomOut}
              disabled={zoomLevel <= MIN_ZOOM_LEVEL}
              className={TOOLBAR_ICON_BUTTON_CLASS}
              aria-label={t("option:documentWorkspace.zoomOut", "Zoom out")}
            >
              <ZoomOut className="h-4 w-4" />
            </button>
          </Tooltip>

          {!isMobile ? (
            <Select
              aria-label={t("option:documentWorkspace.zoomLevel", "Zoom level")}
              value={zoomSelectValue}
              onChange={handleZoomSelectChange}
              size="small"
              className="w-24"
              options={[
                {
                  value: "fit-width",
                  label: t("option:documentWorkspace.fitWidth", "Fit Width")
                },
                {
                  value: "fit-page",
                  label: t("option:documentWorkspace.fitPage", "Fit Page")
                },
                ...ZOOM_PRESETS.map((z) => ({
                  value: z,
                  label: `${z}%`
                }))
              ]}
              showSearch={false}
            />
          ) : (
            <span className="min-w-[38px] text-center text-xs tabular-nums text-text-muted">
              {zoomLevel}%
            </span>
          )}

          <Tooltip title={t("option:documentWorkspace.zoomIn", "Zoom in")}>
            <button
              type="button"
              onClick={handleZoomIn}
              disabled={zoomLevel >= MAX_ZOOM_LEVEL}
              className={TOOLBAR_ICON_BUTTON_CLASS}
              aria-label={t("option:documentWorkspace.zoomIn", "Zoom in")}
            >
              <ZoomIn className="h-4 w-4" />
            </button>
          </Tooltip>

          {!isMobile && (
            <Tooltip title={t("option:documentWorkspace.resetZoom", "Reset zoom")}>
              <button
                type="button"
                onClick={handleResetZoom}
                className={TOOLBAR_ICON_BUTTON_CLASS}
                aria-label={t("option:documentWorkspace.resetZoom", "Reset zoom")}
              >
                <RotateCcw className="h-4 w-4" />
              </button>
            </Tooltip>
          )}
        </div>
      )}

      {/* Right: Search + Note + TTS + Settings + Navigation */}
      <div className="flex items-center gap-0.5 sm:gap-1">
        {onOpenSearch && (
          <Tooltip title={t("option:documentWorkspace.searchInDocument", "Search (Cmd+F)")}>
            <button
              type="button"
              onClick={onOpenSearch}
              className={TOOLBAR_ICON_BUTTON_CLASS}
              aria-label={t("option:documentWorkspace.searchInDocument", "Search in document")}
              data-testid="viewer-search-button"
            >
              <Search className="h-4 w-4" />
            </button>
          </Tooltip>
        )}

        <PageNoteButton
          variant="toolbar"
          pageNumber={currentPage}
          chapterTitle={chapterTitle}
        />

        <TTSPanel getDefaultText={getDefaultText} />
        {isEpub && <EpubSettingsPanel />}

        <div className="flex items-center gap-0.5 sm:gap-1" data-testid="document-navigation">
          <Tooltip title={t("option:documentWorkspace.previousPage", "Previous")}>
            <button
              type="button"
              onClick={onPreviousPage}
              disabled={!isEpub && currentPage <= 1}
              className={TOOLBAR_ICON_BUTTON_CLASS}
              aria-label={t("option:documentWorkspace.previousPage", "Previous")}
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
          </Tooltip>

          {isEpub ? (
            <div className="flex min-w-[92px] items-center gap-2 sm:min-w-[120px]">
              <Progress
                percent={Math.round(percentage)}
                size="small"
                showInfo={false}
                className="w-12 sm:w-16"
              />
              <span className="text-xs sm:text-sm text-muted tabular-nums">
                {Math.round(percentage)}%
              </span>
            </div>
          ) : (
            <div className="flex items-center gap-1 text-sm">
              <Input
                type="number"
                min={1}
                max={totalPages || undefined}
                value={pageDraft}
                onChange={(e) => setPageDraft(e.target.value)}
                onBlur={() => commitPageDraft(pageDraft)}
                onPressEnter={() => commitPageDraft(pageDraft)}
                aria-label={t("option:documentWorkspace.pageNumber", "Page number")}
                className="w-14 text-center"
                size="small"
                data-testid="document-page-input"
              />
              <span className="whitespace-nowrap shrink-0 text-xs sm:text-sm text-text-muted tabular-nums">
                / {totalPages || "-"}
              </span>
            </div>
          )}

          <Tooltip title={t("option:documentWorkspace.nextPage", "Next")}>
            <button
              type="button"
              onClick={onNextPage}
              disabled={!isEpub && totalPages > 0 && currentPage >= totalPages}
              className={TOOLBAR_ICON_BUTTON_CLASS}
              aria-label={t("option:documentWorkspace.nextPage", "Next")}
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </Tooltip>
        </div>

        {/* Overflow menu on mobile for secondary controls */}
        {isMobile && overflowItems.length > 0 && (
          <Dropdown
            menu={{ items: overflowItems }}
            trigger={["click"]}
          >
            <button
              type="button"
              className={TOOLBAR_ICON_BUTTON_CLASS}
              aria-label={t("common:more", "More")}
            >
              <MoreHorizontal className="h-4 w-4" />
            </button>
          </Dropdown>
        )}
      </div>
    </div>
  )
}

export default ViewerToolbar
