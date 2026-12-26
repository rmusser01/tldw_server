import { KnowledgeIcon } from "@/components/Option/Knowledge/KnowledgeIcon"
import { resolveOptionsHref } from "@/utils/browser-runtime"
import { buildDocumentPagePath } from "@/routes/route-paths"
import { parseHttpOrigin } from "@/utils/absolute-url-guard"
import { safeExternalUrl } from "@/utils/safe-external-url"
import { projectPdfPageSpans } from "@/utils/knowledge-note-provenance"
import { useTranslation } from "react-i18next"
import React from "react"

type Props = {
  source: {
    name?: string
    url?: string
    mode?: string
    type?: string
    score?: number
    relevance?: number
    chunk_id?: string
    revision_id?: string
    verification_status?: "verified" | "drifted" | "deleted" | "locked" | "external" | "unverified"
    verification_reason?: string | null
    current_revision?: string | null
    strategy?: string
    retrieval_strategy?: string
    search_mode?: string
    source_type?: string
    rationale?: string
    reason?: string
    why_selected?: string
    pageContent?: string
    content?: string
    text?: string
    snippet?: string
    metadata?: {
      source?: string
      title?: string
      score?: number
      relevance?: number
      rerank_score?: number
      bm25_norm?: number
      chunk_id?: string
      search_mode?: string
      retrieval_strategy?: string
      reranking_strategy?: string
      source_type?: string
      type?: string
      reason?: string
      rationale?: string
      selection_reason?: string
      why_selected?: string
      media_id?: string | number
      media_type?: string
      page_number?: number
      citation_index?: number
      printed_page_label?: string
      page_spans?: Array<{ page_number: number; start_char?: number; end_char?: number; printed_page_label?: string }>
      page?: number
      loc?: {
        lines?: {
          from?: number
          to?: number
        }
      }
    }
  }
  sourceIndex?: number
  onSourceClick?: (source: any) => void
  onSourceNavigate?: (source: any) => void
  onSourceDwell?: (source: any, dwellMs: number) => void
  onOpenKnowledgePanel?: () => void
}

export const MessageSource: React.FC<Props> = ({
  source,
  sourceIndex,
  onSourceClick,
  onSourceNavigate,
  onSourceDwell,
  onOpenKnowledgePanel
}) => {
  const { t } = useTranslation("common")
  const detailsRef = React.useRef<HTMLDetailsElement | null>(null)
  const dwellStartRef = React.useRef<number | null>(null)
  const isKnowledge = source?.mode === "rag" || source?.mode === "chat"
  const label =
    source?.name ||
    source?.metadata?.source ||
    source?.metadata?.title ||
    source?.url ||
    t("sourceLabel", "Source")
  const content =
    source?.pageContent ||
    source?.content ||
    source?.text ||
    source?.snippet ||
    ""
  const url = source?.url
  const page = source?.metadata?.page_number ?? source?.metadata?.page
  const citationIndex = source.metadata?.citation_index ?? (sourceIndex != null ? sourceIndex + 1 : null)
  const pageSpans = source.metadata?.page_spans
  const printedPage = source.metadata?.printed_page_label || (Array.isArray(pageSpans)
    ? pageSpans.find(span => span && typeof span === "object" && span.page_number === page)?.printed_page_label : undefined)
  const locations = projectPdfPageSpans(pageSpans) || [{ pageNumber: page, printedPageLabel: printedPage }]
  const isPdf = source.type === "pdf" || source.metadata?.media_type === "pdf" || source.metadata?.type === "pdf"
  const pdfLinks = isPdf ? locations.flatMap(location => {
    const path = buildDocumentPagePath(source.metadata?.media_id, location.pageNumber)
    return path ? [{ ...location, href: resolveOptionsHref(path) }] : []
  }) : []
  const candidateUrl = safeExternalUrl(url)
  const externalUrl =
    candidateUrl && /^https?:\/\//i.test(candidateUrl) && parseHttpOrigin(candidateUrl)
      ? candidateUrl
      : null
  const safeUrl = pdfLinks[0]?.href || externalUrl
  const rangeLabel = (values: string[]) => values.length > 1 && values.every((value, index) => /^\d+$/.test(value) && Number(value) === Number(values[0]) + index)
    ? `${values[0]}–${values[values.length - 1]}` : values.join(", ")
  const pagePrefix = pdfLinks.length > 1 ? "pp." : "p."
  const pageLabel = pdfLinks.length ? [
    ...(pdfLinks.every(location => location.printedPageLabel) ? [`Printed ${pagePrefix} ${rangeLabel(pdfLinks.map(location => location.printedPageLabel!))}`] : []),
    `PDF ${pagePrefix} ${rangeLabel(pdfLinks.map(location => String(location.pageNumber)))}`,
  ].join(" · ") : null
  const openLinks = pdfLinks.length ? pdfLinks.map(location => ({ href: location.href, label: `Open PDF page ${location.pageNumber}` }))
    : safeUrl ? [{ href: safeUrl, label: t("sourceOpen", "Open source") }] : []
  const verificationStatus = source?.verification_status
  const isBlockedSource =
    verificationStatus === "deleted" || verificationStatus === "locked"
  const verificationBadgeLabel =
    verificationStatus === "verified"
      ? t("sourceStatusVerified", "Verified")
      : verificationStatus === "drifted"
        ? t("sourceStatusDrifted", "Revision changed")
        : verificationStatus === "deleted"
          ? t("sourceStatusDeleted", "Source deleted")
          : verificationStatus === "locked"
            ? t("sourceStatusLocked", "Access restricted")
            : null
  const lineFrom = source?.metadata?.loc?.lines?.from
  const lineTo = source?.metadata?.loc?.lines?.to
  const isExpandable = Boolean(content)
  const resolveScoreLabel = React.useCallback((value: unknown): string | null => {
    if (typeof value !== "number" || !Number.isFinite(value)) return null
    if (value >= 0 && value <= 1) {
      return `${Math.round(value * 100)}%`
    }
    if (value > 1 && value <= 100) {
      return `${Math.round(value)}%`
    }
    return value.toFixed(2)
  }, [])
  const transparencyDetails = React.useMemo(
    () => {
      const metadata = source?.metadata || {}
      const details: Array<{ key: string; value: string }> = []
      const scoreLabel =
        resolveScoreLabel(source?.score) ||
        resolveScoreLabel(source?.relevance) ||
        resolveScoreLabel(metadata?.score) ||
        resolveScoreLabel(metadata?.relevance) ||
        resolveScoreLabel(metadata?.rerank_score) ||
        resolveScoreLabel(metadata?.bm25_norm)
      if (scoreLabel) {
        details.push({
          key: t("sourceWhyScore", "Relevance"),
          value: scoreLabel
        })
      }
      const chunkId =
        source?.chunk_id ||
        (source as any)?.chunkId ||
        metadata?.chunk_id ||
        (metadata as any)?.chunkId
      if (typeof chunkId === "string" && chunkId.trim().length > 0) {
        details.push({
          key: t("sourceWhyChunk", "Chunk"),
          value: chunkId.trim()
        })
      }
      const strategy =
        source?.strategy ||
        source?.retrieval_strategy ||
        source?.search_mode ||
        metadata?.retrieval_strategy ||
        metadata?.reranking_strategy ||
        metadata?.search_mode
      if (typeof strategy === "string" && strategy.trim().length > 0) {
        details.push({
          key: t("sourceWhyStrategy", "Strategy"),
          value: strategy.trim()
        })
      }
      const sourceType =
        source?.source_type ||
        source?.type ||
        metadata?.source_type ||
        metadata?.type
      if (typeof sourceType === "string" && sourceType.trim().length > 0) {
        details.push({
          key: t("sourceWhyType", "Source type"),
          value: sourceType.trim()
        })
      }
      const rationale =
        source?.rationale ||
        source?.reason ||
        source?.why_selected ||
        metadata?.selection_reason ||
        metadata?.rationale ||
        metadata?.reason ||
        metadata?.why_selected
      if (typeof rationale === "string" && rationale.trim().length > 0) {
        details.push({
          key: t("sourceWhyReason", "Reason"),
          value: rationale.trim()
        })
      }
      return details
    },
    [resolveScoreLabel, source, t]
  )

  const emitDwell = React.useCallback(() => {
    if (!onSourceDwell || dwellStartRef.current == null) return
    const dwellMs = Date.now() - dwellStartRef.current
    dwellStartRef.current = null
    onSourceDwell(source, dwellMs)
  }, [onSourceDwell, source])

  React.useEffect(() => {
    return () => {
      emitDwell()
    }
  }, [emitDwell])

  if (!isExpandable) {
    if (safeUrl && !isBlockedSource) {
      return (
        <a
          href={safeUrl}
          target="_blank"
          rel="noopener noreferrer"
          onClick={() => {
            onSourceNavigate && onSourceNavigate(source)
          }}
          className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-surface2 px-2 py-1 text-caption text-text opacity-80 transition-shadow duration-200 ease-in-out hover:bg-surface hover:opacity-100 hover:shadow-md">
          <span className="text-caption">{label}</span>
          {verificationBadgeLabel && (
            <span
              data-testid={`source-verification-badge-${verificationStatus}`}
              className="rounded border border-border bg-surface px-1 py-0.5 text-caption text-text-muted">
              {verificationBadgeLabel}
              {verificationStatus === "drifted" && source?.current_revision
                ? ` (${source.current_revision})`
                : ""}
            </span>
          )}
        </a>
      )
    }

    return (
      <span
        data-testid={isBlockedSource ? "source-blocked-compact" : undefined}
        className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface2 px-2 py-1 text-caption text-text opacity-80">
        <span>{label}</span>
        {verificationBadgeLabel && (
          <span
            data-testid={`source-verification-badge-${verificationStatus}`}
            className="rounded border border-border bg-surface px-1 py-0.5 text-caption text-text-muted">
            {verificationBadgeLabel}
            {verificationStatus === "drifted" && source?.current_revision
              ? ` (${source.current_revision})`
              : ""}
          </span>
        )}
      </span>
    )
  }

  return (
    <details
      ref={detailsRef}
      className="w-full min-w-0 grow basis-40 rounded-md border border-border bg-surface2 px-2 py-1"
      onToggle={(event) => {
        const detailsElement = event.currentTarget as HTMLDetailsElement
        if (detailsElement.open) {
          dwellStartRef.current = Date.now()
          return
        }
        emitDwell()
      }}>
      <summary
        onClick={() => {
          if (isBlockedSource) return
          onSourceClick && onSourceClick(source)
        }}
        className="flex cursor-pointer items-center gap-2 text-caption text-text opacity-80 hover:opacity-100"
      >
        {isKnowledge && (
          <KnowledgeIcon type={source.type} className="h-3 w-3" />
        )}
        {citationIndex != null && <span className="font-medium">[{citationIndex}]</span>}
        <span className="text-caption">{label}</span>
        {pageLabel && <span className="text-text-muted">{pageLabel}</span>}
        {verificationBadgeLabel && (
          <span
            data-testid={`source-verification-badge-${verificationStatus}`}
            className="rounded border border-border bg-surface px-1.5 py-0.5 text-caption font-medium text-text-muted"
          >
            {verificationBadgeLabel}
            {verificationStatus === "drifted" && source?.current_revision
              ? ` (${source.current_revision})`
              : ""}
          </span>
        )}
      </summary>
      <div className="mt-2 rounded-md border border-border bg-surface px-2 py-2 text-caption text-text-muted">
        {(source?.verification_reason ||
          (verificationStatus === "drifted" && source?.current_revision)) && (
          <p className="mb-1.5 rounded border border-border bg-surface2 px-2 py-1 text-caption text-text-muted">
            {source?.verification_reason}
            {verificationStatus === "drifted" && source?.current_revision ? (
              <span data-testid="source-current-revision">
                {source?.verification_reason ? " · " : ""}
                {`${t("sourceCurrentRevision", "Current revision")}: ${source.current_revision}`}
              </span>
            ) : null}
          </p>
        )}
        <p className="whitespace-pre-wrap">{content}</p>
        {transparencyDetails.length > 0 && (
          <div className="mt-2 rounded-md border border-border bg-surface2 px-2 py-1.5">
            <p className="mb-1 text-label font-semibold uppercase text-text-subtle">
              {t("sourceWhyTitle", "Why this source")}
            </p>
            <div className="flex flex-wrap gap-1.5">
              {transparencyDetails.map((detail) => (
                <span
                  key={`${detail.key}:${detail.value}`}
                  className="rounded-md border border-border bg-surface px-1.5 py-0.5"
                >
                  <span className="font-medium">{detail.key}:</span>{" "}
                  <span>{detail.value}</span>
                </span>
              ))}
            </div>
          </div>
        )}
        {(page != null || lineFrom != null || url) && (
          <div className="mt-2 flex flex-wrap gap-2 text-text-subtle">
            {page != null && (
              <span className="rounded-md border border-border bg-surface2 px-2 py-0.5">
                {pdfLinks.length > 1 ? `Pages ${rangeLabel(pdfLinks.map(location => String(location.pageNumber)))}` : `Page ${page}`}
              </span>
            )}
            {lineFrom != null && lineTo != null && (
              <span className="rounded-md border border-border bg-surface2 px-2 py-0.5">
                {`Line ${lineFrom} - ${lineTo}`}
              </span>
            )}
            {!isBlockedSource && openLinks.map(link => (
              <a
                key={link.href}
                href={link.href}
                target="_blank"
                rel="noopener noreferrer"
                onClick={() => {
                  onSourceNavigate && onSourceNavigate(source)
                }}
                className="rounded-lg border border-border bg-surface2 px-2 py-0.5 text-text-subtle hover:text-text"
              >
                {link.label}
              </a>
            ))}
          </div>
        )}
        {onOpenKnowledgePanel && (
          <div className="mt-2">
            <button
              type="button"
              onClick={onOpenKnowledgePanel}
              className="rounded-lg border border-border bg-surface2 px-2 py-0.5 text-text-subtle hover:text-text"
            >
              {t("sourceOpenKnowledgePanel", "Open Search & Context")}
            </button>
          </div>
        )}
      </div>
    </details>
  )
}
