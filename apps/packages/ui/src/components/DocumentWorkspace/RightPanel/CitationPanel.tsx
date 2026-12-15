import React, { useState, useCallback, useRef, useEffect } from "react"
import { useTranslation } from "react-i18next"
import { Empty, Spin, Select, Button, Tooltip, message } from "antd"
import { Copy, Check, Quote, Download } from "lucide-react"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { downloadBlob } from "@/utils/download-blob"
import {
  useCitation,
  CITATION_FORMAT_INFO,
  type CitationFormat
} from "@/hooks/document-workspace/useCitation"

/**
 * CitationPanel - Generate, copy, and download document citations.
 */
export const CitationPanel: React.FC = () => {
  const { t } = useTranslation(["option", "common"])
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)

  const [format, setFormat] = useState<CitationFormat>("apa")
  const [copied, setCopied] = useState(false)
  const copyTimerRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) {
        window.clearTimeout(copyTimerRef.current)
      }
    }
  }, [])

  const { getCitation, isLoading, error, metadata } = useCitation(activeDocumentId)

  const citation = getCitation(format)

  const handleCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(citation)
      setCopied(true)
      message.success(t("option:documentWorkspace.citationCopied", "Citation copied to clipboard"))
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current)
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 2000)
    } catch {
      message.error(t("option:documentWorkspace.copyFailed", "Failed to copy"))
    }
  }, [citation, t])

  const handleDownloadBib = useCallback(() => {
    const bibtex = getCitation("bibtex")
    const safeTitle = (metadata?.title || `document-${activeDocumentId}`)
      .replace(/[^a-zA-Z0-9_-]+/g, "_")
      .slice(0, 48)
    const blob = new Blob([bibtex + "\n"], { type: "application/x-bibtex;charset=utf-8" })
    downloadBlob(blob, `${safeTitle}.bib`)
  }, [activeDocumentId, getCitation, metadata?.title])

  const handleFormatChange = (value: CitationFormat) => {
    setFormat(value)
    setCopied(false)
  }

  // No document selected
  if (!activeDocumentId) {
    return (
      <div className="flex h-full items-center justify-center p-4">
        <Empty
          image={<Quote className="mx-auto mb-2 h-12 w-12 text-muted" />}
          description={t(
            "option:documentWorkspace.noDocumentForCitation",
            "Generate formatted citations (APA, MLA, Chicago, and more) from your document's metadata."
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
          {t("option:documentWorkspace.loadMetadataError", "Failed to load document metadata")}
        </p>
      </div>
    )
  }

  return (
    <div className="flex h-full flex-col">
      {/* Format selector */}
      <div className="border-b border-border p-3">
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-text-muted">
            {t("option:documentWorkspace.citationFormat", "Citation Format")}
          </span>
          <Button
            size="small"
            type="text"
            icon={<Download className="h-3.5 w-3.5" />}
            onClick={handleDownloadBib}
            aria-label={t("option:documentWorkspace.downloadBibTeX", "Download .bib file")}
          >
            .bib
          </Button>
        </div>
        <Select
          aria-label={t("option:documentWorkspace.citationFormat", "Citation Format")}
          value={format}
          onChange={handleFormatChange}
          options={Object.entries(CITATION_FORMAT_INFO).map(([key, info]) => ({
            value: key as CitationFormat,
            label: `${info.label} — ${info.description}`
          }))}
          size="small"
          className="w-full"
        />
      </div>

      {/* Citation display */}
      <div className="flex-1 overflow-y-auto p-3">
        <div className="space-y-3">
          {/* Document info */}
          {metadata && (
            <div className="rounded-lg border border-border bg-surface2 p-3">
              <p className="text-sm font-medium text-text">{metadata.title}</p>
              {metadata.authors && metadata.authors.length > 0 && (
                <p className="mt-1 text-xs text-text-muted">
                  {metadata.authors.join(", ")}
                </p>
              )}
              {metadata.doi && (
                <p className="mt-1 text-xs text-text-muted">
                  DOI: {metadata.doi}
                </p>
              )}
            </div>
          )}

          {/* Citation text */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-xs font-medium text-text-muted">
                {CITATION_FORMAT_INFO[format].label} {t("option:documentWorkspace.citation", "Citation")}
              </span>
              <Tooltip title={copied ? t("common:copied", "Copied!") : t("common:copy", "Copy")}>
                <Button
                  size="small"
                  type="text"
                  aria-label={t("option:documentWorkspace.copyCitation", "Copy citation")}
                  icon={
                    copied ? (
                      <Check className="h-3.5 w-3.5 text-success" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )
                  }
                  onClick={() => void handleCopy()}
                />
              </Tooltip>
            </div>
            <div
              role="button"
              tabIndex={0}
              aria-label={t("option:documentWorkspace.clickToCopyCitation", "Copy citation to clipboard")}
              onClick={() => void handleCopy()}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault()
                  void handleCopy()
                }
              }}
              className={`cursor-pointer rounded-lg border border-border bg-surface p-3 leading-relaxed transition-colors hover:border-primary/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                format === "bibtex" ? "whitespace-pre-wrap font-mono text-xs" : "text-sm"
              }`}
            >
              {citation}
            </div>
            <p className="mt-2 text-center text-[10px] text-text-muted">
              {t("option:documentWorkspace.clickToCopy", "Click or press Enter to copy")}
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}

export default CitationPanel
