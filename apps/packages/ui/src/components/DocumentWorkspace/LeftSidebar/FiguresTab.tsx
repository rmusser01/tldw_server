import React, { useState } from "react"
import { useTranslation } from "react-i18next"
import { Empty, Modal, Skeleton } from "antd"
import { Image as ImageIcon, ZoomIn } from "lucide-react"
import { Alert as DesignSystemAlert } from "@/components/ui/primitives"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { useDocumentFigures, type DocumentFigure } from "@/hooks/document-workspace/useDocumentFigures"

/**
 * FiguresTab - Displays figures/images extracted from the active PDF (GET /api/v1/media/{id}/figures).
 * Clicking any figure jumps to its page; clicking the zoom button opens a full-resolution lightbox.
 */
export const FiguresTab: React.FC = () => {
  const { t } = useTranslation(["option", "common"])
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)
  const activeDocumentType = useDocumentWorkspaceStore((s) => s.activeDocumentType)
  const currentPage = useDocumentWorkspaceStore((s) => s.currentPage)
  const setCurrentPage = useDocumentWorkspaceStore((s) => s.setCurrentPage)

  const [lightboxFigure, setLightboxFigure] = useState<DocumentFigure | null>(null)

  const { data, isLoading, error } = useDocumentFigures(
    activeDocumentType === "pdf" ? activeDocumentId : null
  )

  if (!activeDocumentId) {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <Empty
          image={<ImageIcon className="mx-auto h-10 w-10 text-text-muted" />}
          description={t(
            "option:documentWorkspace.figuresNoDocument",
            "Open a PDF document to browse extracted figures and charts."
          )}
        />
      </div>
    )
  }

  if (activeDocumentType !== "pdf") {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <Empty
          image={<ImageIcon className="mx-auto h-10 w-10 text-text-muted" />}
          description={t(
            "option:documentWorkspace.figuresPdfOnly",
            "Figure extraction is available for PDF documents."
          )}
        />
      </div>
    )
  }

  if (isLoading) {
    return (
      <div className="space-y-3 p-3">
        <Skeleton.Image active className="!h-28 !w-full" />
        <Skeleton.Image active className="!h-28 !w-full" />
        <Skeleton.Image active className="!h-28 !w-full" />
      </div>
    )
  }

  if (error) {
    return (
      <div className="p-3">
        <DesignSystemAlert
          variant="error"
          title={t("option:documentWorkspace.figuresError", "Failed to load figures")}
        >
          {error instanceof Error ? error.message : t("common:unknownError", "An unknown error occurred")}
        </DesignSystemAlert>
      </div>
    )
  }

  const figures = data?.figures ?? []
  if (figures.length === 0) {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <Empty
          image={<ImageIcon className="mx-auto h-10 w-10 text-text-muted" />}
          description={t(
            "option:documentWorkspace.noFiguresFound",
            "No embedded figures detected in this PDF."
          )}
        />
      </div>
    )
  }

  return (
    <div className="h-full overflow-y-auto p-3">
      <div className="mb-2 text-xs text-text-muted">
        {t("option:documentWorkspace.figuresCount", "{{count}} figures", {
          count: figures.length
        })}
      </div>

      <div className="space-y-3">
        {figures.map((fig, index) => {
          const isCurrentPage = fig.page === currentPage
          const label = fig.caption || t("option:documentWorkspace.figureNumber", "Figure {{number}}", { number: index + 1 })
          return (
            <div
              key={fig.id}
              className={`overflow-hidden rounded-lg border bg-surface transition-colors ${
                isCurrentPage ? "border-primary" : "border-border hover:border-primary/50"
              }`}
            >
              {fig.data_url ? (
                <div className="relative bg-surface2">
                  <button
                    type="button"
                    onClick={() => setCurrentPage(fig.page)}
                    className="block w-full focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus"
                    aria-label={t("option:documentWorkspace.jumpToFigurePage", "Jump to page {{page}}: {{label}}", {
                      page: fig.page,
                      label
                    })}
                  >
                    <img
                      src={fig.data_url}
                      alt={label}
                      loading="lazy"
                      className="max-h-44 w-full object-contain p-1.5"
                    />
                  </button>
                  <button
                    type="button"
                    onClick={() => setLightboxFigure(fig)}
                    className="absolute right-1.5 top-1.5 flex h-7 w-7 items-center justify-center rounded bg-surface/90 text-text shadow-sm hover:bg-surface focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus"
                    aria-label={t("option:documentWorkspace.enlargeFigure", "Enlarge figure")}
                    title={t("option:documentWorkspace.enlargeFigure", "Enlarge figure")}
                  >
                    <ZoomIn className="h-3.5 w-3.5" />
                  </button>
                </div>
              ) : null}

              <div className="flex items-start justify-between gap-2 p-2">
                <p className="line-clamp-2 text-xs text-text">{label}</p>
                <button
                  type="button"
                  onClick={() => setCurrentPage(fig.page)}
                  className="shrink-0 rounded bg-surface2 px-1.5 py-0.5 text-[11px] font-medium text-primary hover:bg-elevated"
                >
                  {t("option:documentWorkspace.pageShort", "p.{{page}}", { page: fig.page })}
                </button>
              </div>
            </div>
          )
        })}
      </div>

      <Modal
        open={Boolean(lightboxFigure)}
        onCancel={() => setLightboxFigure(null)}
        footer={null}
        width={780}
        title={
          lightboxFigure
            ? lightboxFigure.caption ||
              t("option:documentWorkspace.figureOnPage", "Figure on page {{page}}", {
                page: lightboxFigure.page
              })
            : ""
        }
      >
        {lightboxFigure?.data_url && (
          <div className="flex flex-col items-center gap-3">
            <img
              src={lightboxFigure.data_url}
              alt={lightboxFigure.caption || "Document figure"}
              className="max-h-[65vh] w-auto object-contain rounded border border-border bg-surface2"
            />
            <div className="flex w-full items-center justify-between text-xs text-text-muted">
              <span>
                {lightboxFigure.width} × {lightboxFigure.height} ({lightboxFigure.format.toUpperCase()})
              </span>
              <button
                type="button"
                onClick={() => {
                  setCurrentPage(lightboxFigure.page)
                  setLightboxFigure(null)
                }}
                className="rounded bg-primary px-2.5 py-1 text-xs font-medium text-primary-foreground hover:opacity-90"
              >
                {t("option:documentWorkspace.goToPageNumber", "Go to page {{page}}", {
                  page: lightboxFigure.page
                })}
              </button>
            </div>
          </div>
        )}
      </Modal>
    </div>
  )
}

export default FiguresTab
