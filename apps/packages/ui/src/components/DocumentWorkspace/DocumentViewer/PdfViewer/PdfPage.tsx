import React, { useCallback, useMemo, useState, useRef, useEffect } from "react"
import { Page, type PageProps } from "react-pdf"
import { Spin } from "antd"
import { useTranslation } from "react-i18next"
import { PageNoteButton } from "../PageNoteButton"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import type { AnnotationColor, PdfAppearance } from "../../types"

// Note: react-pdf text/annotation layer styles should be imported at the app level
// In Next.js: add to pages/_app.tsx or use next.config.js transpilePackages

// theme-exempt: user highlight overlay tints over PDF canvas
const PDF_HIGHLIGHT_TINTS: Record<AnnotationColor, string> = {
  yellow: "rgba(250, 204, 21, 0.34)",
  green: "rgba(74, 222, 128, 0.30)",
  blue: "rgba(96, 165, 250, 0.30)",
  pink: "rgba(244, 114, 182, 0.30)",
}

const PDF_APPEARANCE_FILTER: Record<PdfAppearance, string | undefined> = {
  original: undefined,
  dark: "invert(0.88) hue-rotate(180deg) contrast(0.95)",
  sepia: "sepia(0.32) contrast(0.96) brightness(0.98)",
}

type LoadedPage = Parameters<NonNullable<PageProps["onLoadSuccess"]>>[0]

/**
 * react-pdf's <Page>, releasing pdf.js's per-page render data.
 *
 * pdf.js keeps a page's operator list and decoded images on its PDFPageProxy
 * until cleanup() runs (by itself only for images over 10 MB), and react-pdf
 * calls cleanup() only before its next draw of the page. So every page ever
 * viewed stayed decoded until the document closed, ~10 MB per scanned page.
 * That next draw discards the data anyway, so release it as soon as the canvas
 * is painted, and on unmount for a render cancelled mid-paint. cleanup() is
 * public pdf.js API and defers itself while any render of the page is running;
 * a later render() of the page cancels that deferred release. On unmount
 * mid-render the release therefore lands up to ~5 s later, through pdf.js's own
 * delayed-cleanup timer once the cancelled render or its operator list settles.
 */
export const ReleasingPage: React.FC<PageProps> = ({ onLoadSuccess, onRenderSuccess, ...props }) => {
  const loadedPageRef = useRef<LoadedPage | null>(null)
  useEffect(() => () => {
    loadedPageRef.current?.cleanup()
    loadedPageRef.current = null
  }, [props.pageNumber])
  return (
    <Page
      {...props}
      onLoadSuccess={page => { loadedPageRef.current = page; onLoadSuccess?.(page) }}
      onRenderSuccess={page => { page.cleanup(); onRenderSuccess?.(page) }}
    />
  )
}

interface PdfPageProps {
  pageNumber: number
  scale: number
  documentId?: number
  pdfAppearance?: PdfAppearance
  onSetRef?: (element: HTMLDivElement | null) => void
  /** Hide the page note button & highlight overlays (e.g., in thumbnail view) */
  hidePageNote?: boolean
  lazy?: boolean
  placeholderSize?: { width: number; height: number }
}

export const PdfPage: React.FC<PdfPageProps> = ({
  pageNumber,
  scale,
  documentId,
  pdfAppearance = "original",
  onSetRef,
  hidePageNote = false,
  lazy = false,
  placeholderSize
}) => {
  const { t } = useTranslation(["option"])
  const pageRef = useRef<HTMLDivElement | null>(null)
  const [visible, setVisible] = useState(!lazy)
  const annotations = useDocumentWorkspaceStore((s) => s.annotations)
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)
  const focusedAnnotationId = useDocumentWorkspaceStore((s) => s.focusedAnnotationId)
  const setFocusedAnnotationId = useDocumentWorkspaceStore((s) => s.setFocusedAnnotationId)
  const setActiveRightTab = useDocumentWorkspaceStore((s) => s.setActiveRightTab)

  const targetDocId = documentId ?? activeDocumentId

  const { geometryHighlights, legacyHighlightCount } = useMemo(() => {
    if (hidePageNote || !targetDocId) {
      return { geometryHighlights: [], legacyHighlightCount: 0 }
    }
    const pageAnnotations = annotations.filter(
      (ann) =>
        ann.documentId === targetDocId &&
        typeof ann.location === "number" &&
        ann.location === pageNumber
    )
    const withGeometry = pageAnnotations.filter(
      (ann) => ann.rects && ann.rects.length > 0
    )
    const legacyCount = pageAnnotations.filter(
      (ann) =>
        ann.annotationType === "highlight" && (!ann.rects || ann.rects.length === 0)
    ).length
    return {
      geometryHighlights: withGeometry,
      legacyHighlightCount: legacyCount,
    }
  }, [annotations, targetDocId, pageNumber, hidePageNote])

  useEffect(() => {
    if (!lazy || !pageRef.current) return
    const observer = new IntersectionObserver(entries => {
      setVisible(entries.some(entry => entry.isIntersecting))
    }, { rootMargin: '400px' })
    observer.observe(pageRef.current)
    return () => observer.disconnect()
  }, [lazy])

  const [loading, setLoading] = useState(true)

  const handleRenderSuccess = useCallback(() => {
    setLoading(false)
  }, [])

  const handleRenderError = useCallback(() => {
    setLoading(false)
  }, [])

  const handleTextLayerReady = useCallback(() => {
    pageRef.current?.dispatchEvent(new Event("pdf-text-layer-rendered", { bubbles: true }))
  }, [])

  const appearanceFilter = PDF_APPEARANCE_FILTER[pdfAppearance]

  return (
    <div
      ref={element => { pageRef.current = element; onSetRef?.(element) }}
      style={visible ? undefined : placeholderSize ?? { width: 800 * scale, height: 1100 * scale }}
      data-page-number={pageNumber}
      className="group relative bg-surface shadow-lg"
    >
      {visible && loading && (
        <div className="absolute inset-0 z-10 flex items-center justify-center bg-surface/80">
          <Spin size="small" />
        </div>
      )}
      {/* Page note button - visible on touch and hover */}
      {visible && !hidePageNote && !loading && (
        <PageNoteButton pageNumber={pageNumber} />
      )}
      {/* Compact badge for legacy highlights without persisted rect coordinates */}
      {visible && !hidePageNote && !loading && legacyHighlightCount > 0 && (
        <button
          type="button"
          onClick={() => setActiveRightTab("annotations")}
          className="absolute left-2 top-2 z-20 rounded-full border border-border bg-surface/90 px-2 py-0.5 text-[11px] font-medium text-text shadow-sm hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          title={t(
            "option:documentWorkspace.legacyHighlightsOnPage",
            "{{count}} saved highlight(s) on this page",
            { count: legacyHighlightCount }
          )}
        >
          {legacyHighlightCount}{" "}
          {t("option:documentWorkspace.highlightsShort", "highlights")}
        </button>
      )}
      {/* Rendered PDF page (wrap only when Dark / Sepia filter is active to preserve DOM nesting) */}
      {visible &&
        (appearanceFilter ? (
          <div style={{ filter: appearanceFilter }}>
            <ReleasingPage
              pageNumber={pageNumber}
              scale={scale}
              onRenderSuccess={handleRenderSuccess}
              onRenderError={handleRenderError}
              onRenderTextLayerSuccess={handleTextLayerReady}
              loading=""
              renderTextLayer={true}
              renderAnnotationLayer={true}
              className="pdf-page"
            />
          </div>
        ) : (
          <ReleasingPage
            pageNumber={pageNumber}
            scale={scale}
            onRenderSuccess={handleRenderSuccess}
            onRenderError={handleRenderError}
            onRenderTextLayerSuccess={handleTextLayerReady}
            loading=""
            renderTextLayer={true}
            renderAnnotationLayer={true}
            className="pdf-page"
          />
        ))}
      {/* Interactive PDF highlight geometry overlays (ADR-146) */}
      {visible && !hidePageNote && !loading && geometryHighlights.length > 0 && (
        <div
          className="pointer-events-none absolute inset-0 z-[5]"
          data-testid={`pdf-highlight-layer-${pageNumber}`}
        >
          {geometryHighlights.map((ann) =>
            (ann.rects ?? []).map((rect, rectIdx) => {
              const isFocused = focusedAnnotationId === ann.id
              return (
                <button
                  key={`${ann.id}-${rectIdx}`}
                  type="button"
                  data-testid="pdf-highlight-rect"
                  data-annotation-id={ann.id}
                  onClick={(e) => {
                    e.stopPropagation()
                    setFocusedAnnotationId(ann.id)
                    setActiveRightTab("annotations")
                  }}
                  aria-label={t(
                    "option:documentWorkspace.viewHighlightInPanel",
                    "View highlight: {{excerpt}}",
                    { excerpt: ann.text.slice(0, 60) }
                  )}
                  style={{
                    left: `${rect.x * 100}%`,
                    top: `${rect.y * 100}%`,
                    width: `${rect.width * 100}%`,
                    height: `${rect.height * 100}%`,
                    backgroundColor:
                      PDF_HIGHLIGHT_TINTS[ann.color] ?? PDF_HIGHLIGHT_TINTS.yellow,
                  }}
                  className={`pointer-events-auto absolute cursor-pointer rounded-[2px] mix-blend-multiply transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                    isFocused ? "ring-2 ring-primary" : "hover:brightness-95"
                  }`}
                />
              )
            })
          )}
        </div>
      )}
    </div>
  )
}

export default PdfPage
