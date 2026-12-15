import React from "react"
import { useTranslation } from "react-i18next"
import { Empty, Tag, Tooltip, Input, message, Button, Select } from "antd"
import {
  BookOpen,
  ExternalLink,
  Download,
  Quote,
  User,
  Calendar,
  FileText,
  Search,
  Copy,
} from "lucide-react"
import { useDocumentWorkspaceStore } from "@/store/document-workspace"
import { exportReferencesBibTeX } from "../utils/bibtexExport"
import {
  useDocumentReferences,
  getReferenceUrl,
  formatCitationCount,
  type ReferenceEntry,
} from "@/hooks/document-workspace"
import { useConnectionStore } from "@/store/connection"
import { tldwClient } from "@/services/tldw"
import { useQueryClient } from "@tanstack/react-query"
import { EmptyState } from "@/components/ui/feedback/EmptyState"
import { LoadingState as SharedLoadingState } from "@/components/ui/feedback/LoadingState"

/** FNV-1a 32-bit hash for generating stable, short identifiers from reference text. */
const hashReferenceText = (value: string): string => {
  let hash = 2166136261
  for (let i = 0; i < value.length; i += 1) {
    hash ^= value.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(36)
}

const getReferenceKey = (reference: ReferenceEntry, index: number): string => {
  const stableId =
    reference.doi || reference.arxiv_id || reference.semantic_scholar_id
  if (stableId) {
    return stableId
  }

  const rawText = reference.raw_text?.trim()
  if (rawText) {
    return `ref-${hashReferenceText(rawText)}`
  }

  return `ref-${index}`
}

/**
 * Single reference card display.
 */
const ReferenceCard: React.FC<{
  reference: ReferenceEntry
  index: number
  onEnrich?: () => void
  isEnriching?: boolean
}> = ({ reference, index, onEnrich, isEnriching }) => {
  const { t } = useTranslation(["option", "common"])
  const [messageApi, contextHolder] = message.useMessage()
  const url = getReferenceUrl(reference)

  // Use title if available, otherwise use first part of raw_text
  const displayTitle = reference.title || reference.raw_text.slice(0, 150)
  const isRawText = !reference.title
  const showCitations = reference.citation_count !== undefined && reference.citation_count > 0
  const isEnriched =
    reference.citation_count !== undefined ||
    Boolean(reference.open_access_pdf) ||
    Boolean(reference.semantic_scholar_id)
  const copyText = reference.raw_text || displayTitle

  const handleCopy = async (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault()
    event.stopPropagation()
    try {
      await navigator.clipboard.writeText(copyText)
      messageApi.success(
        t("option:documentWorkspace.referenceCopied", "Reference copied")
      )
    } catch {
      messageApi.error(
        t("option:documentWorkspace.referenceCopyFailed", "Copy failed")
      )
    }
  }

  const cardContent = (
    <div className="rounded-lg border border-border bg-surface2/60 p-3 text-sm transition-shadow hover:shadow-sm">
      {contextHolder}
      {/* Reference number */}
      <div className="flex items-start gap-2">
        <span className="shrink-0 rounded bg-surface px-1.5 py-0.5 text-xs font-medium text-text-muted">
          [{index + 1}]
        </span>
        <div className="min-w-0 flex-1">
          {onEnrich && !isEnriched && (
            <div className="mb-1 flex items-center justify-end">
              <Tooltip
                title={t("option:documentWorkspace.enrichReference", "Enrich reference")}
              >
                <Button
                  size="small"
                  type="text"
                  onClick={onEnrich}
                  loading={isEnriching}
                >
                  {t("option:documentWorkspace.enrichReferenceButton", "Enrich")}
                </Button>
              </Tooltip>
            </div>
          )}
          {/* Title */}
          <div
            className={`font-medium leading-snug ${
              isRawText ? "text-xs text-text-muted" : "text-text"
            }`}
          >
            {url ? (
              <a
                href={url}
                target="_blank"
                rel="noopener noreferrer"
                className="text-current hover:text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {displayTitle}
                {isRawText && displayTitle.length >= 150 && "..."}
              </a>
            ) : (
              <>
                {displayTitle}
                {isRawText && displayTitle.length >= 150 && "..."}
              </>
            )}
          </div>

          {/* Authors */}
          {reference.authors && (
            <div className="mt-1 flex items-center gap-1 text-xs text-text-muted">
              <User className="h-3 w-3 shrink-0" />
              <span className="truncate">{reference.authors}</span>
            </div>
          )}

          {/* Year and Venue */}
          {(reference.year || reference.venue) && (
            <div className="mt-1 flex items-center gap-2 text-xs text-text-muted">
              {reference.year && (
                <span className="flex items-center gap-1">
                  <Calendar className="h-3 w-3" />
                  {reference.year}
                </span>
              )}
              {reference.venue && (
                <span className="truncate text-text-muted">
                  {reference.venue}
                </span>
              )}
            </div>
          )}

          {/* Links and badges */}
          <div className="mt-2 flex flex-wrap items-center gap-2">
            {/* Citation count */}
            {showCitations && (
              <Tooltip title={t("option:documentWorkspace.citations", "Citations")}>
                <span className="inline-flex items-center gap-1 rounded bg-surface px-1.5 py-0.5 text-xs font-medium text-text">
                  <Quote className="h-3 w-3 text-primary" />
                  {formatCitationCount(reference.citation_count)}{" "}
                  {t("option:documentWorkspace.citesShort", "cites")}
                </span>
              </Tooltip>
            )}

            {/* DOI link */}
            {reference.doi && (
              <a
                href={`https://doi.org/${reference.doi}`}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center gap-1 text-xs text-primary hover:underline"
              >
                DOI
                <ExternalLink className="h-3 w-3" />
              </a>
            )}

            {/* arXiv link */}
            {reference.arxiv_id && (
              <a
                href={`https://arxiv.org/abs/${reference.arxiv_id}`}
                target="_blank"
                rel="noopener noreferrer"
                className="rounded border border-border bg-surface px-1.5 py-0.5 text-xs text-primary hover:bg-surface2"
              >
                arXiv
              </a>
            )}

            {reference.semantic_scholar_id && (
              <a
                href={`https://www.semanticscholar.org/paper/${reference.semantic_scholar_id}`}
                target="_blank"
                rel="noopener noreferrer"
                className="rounded border border-border bg-surface px-1.5 py-0.5 text-xs text-text-muted hover:bg-surface2 hover:text-text"
              >
                S2
              </a>
            )}

            {/* Open Access PDF */}
            {reference.open_access_pdf && (
              <Tooltip
                title={t("option:documentWorkspace.openAccessPdf", "Open Access PDF")}
              >
                <a
                  href={reference.open_access_pdf}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center gap-1 text-xs text-success hover:underline"
                >
                  <Download className="h-3 w-3" />
                  PDF
                </a>
              </Tooltip>
            )}

            {/* General URL if no specific links */}
            {url && !reference.doi && !reference.arxiv_id && !reference.semantic_scholar_id && (
              <a
                href={url}
                target="_blank"
                rel="noopener noreferrer"
                className="flex items-center gap-1 text-xs text-primary hover:underline"
              >
                {t("common:link", "Link")}
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        </div>
        <div className="mt-0.5 flex shrink-0 items-center gap-1">
          <Tooltip title={t("option:documentWorkspace.copyReference", "Copy reference")}>
            <button
              type="button"
              onClick={handleCopy}
              className="rounded p-1.5 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              aria-label={t("option:documentWorkspace.copyReference", "Copy reference")}
            >
              <Copy className="h-4 w-4" />
            </button>
          </Tooltip>
          {url && (
            <Tooltip title={t("option:documentWorkspace.openReference", "Open reference")}>
              <a
                href={url}
                target="_blank"
                rel="noopener noreferrer"
                className="rounded p-1.5 text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                aria-label={t(
                  "option:documentWorkspace.referenceOpenAriaLabel",
                  "Open reference: {{title}}",
                  { title: displayTitle }
                )}
              >
                <ExternalLink className="h-4 w-4" />
              </a>
            </Tooltip>
          )}
        </div>
      </div>
    </div>
  )

  return cardContent
}

/**
 * Empty state when no document is selected.
 */
const NoDocumentState: React.FC = () => {
  const { t } = useTranslation(["option", "common"])
  return (
    <div className="flex h-full items-center justify-center p-4">
      <Empty
        image={<BookOpen className="h-12 w-12 text-muted mx-auto mb-2" />}
        description={t(
          "option:documentWorkspace.noDocumentForReferences",
          "Bibliography and citations extracted from your document. Open an academic paper to see references."
        )}
      />
    </div>
  )
}

/**
 * Empty state when document has no references.
 */
const NoReferencesState: React.FC = () => {
  const { t } = useTranslation(["option", "common"])
  return (
    <div className="flex h-full items-center justify-center p-4">
      <Empty
        image={<FileText className="h-10 w-10 text-muted mx-auto mb-2" />}
        description={t(
          "option:documentWorkspace.noReferencesFound",
          "No references found in this document"
        )}
      />
    </div>
  )
}

/**
 * Empty state when server is not available.
 */
const ServerUnavailableState: React.FC = () => {
  const { t } = useTranslation(["option", "common"])
  return (
    <div className="flex h-full items-center justify-center p-4">
      <EmptyState
        variant="inline"
        size="md"
        icon={BookOpen}
        title={t(
          "option:documentWorkspace.serverUnavailable",
          "Connect to your server in Settings to use this feature"
        )}
      />
    </div>
  )
}

/**
 * Empty state when filters hide all references.
 */
const NoFilteredReferencesState: React.FC<{ onClear?: () => void }> = ({
  onClear,
}) => {
  const { t } = useTranslation(["option", "common"])
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-8 text-center">
      <Empty
        image={<FileText className="mx-auto mb-2 h-10 w-10 text-muted" />}
        description={t(
          "option:documentWorkspace.noReferencesMatchFilters",
          "No references match your search"
        )}
      />
      {onClear && (
        <Button size="small" onClick={onClear}>
          {t("option:documentWorkspace.clearSearch", "Clear search")}
        </Button>
      )}
    </div>
  )
}

/**
 * Loading state.
 */
const ReferencePlaceholders: React.FC = () => {
  return (
    <div className="space-y-3 p-4">
      <SharedLoadingState
        mode="skeleton"
        rows={2}
        className="!items-start !p-0"
      />
      <SharedLoadingState
        mode="skeleton"
        rows={2}
        className="!items-start !p-0"
      />
      <SharedLoadingState
        mode="skeleton"
        rows={2}
        className="!items-start !p-0"
      />
      <SharedLoadingState
        mode="skeleton"
        rows={2}
        className="!items-start !p-0"
      />
    </div>
  )
}

/**
 * Error state.
 */
const ErrorState: React.FC<{ error: Error }> = ({ error }) => {
  const { t } = useTranslation(["option", "common"])
  return (
    <div className="flex h-full items-center justify-center p-4">
      <EmptyState
        variant="inline"
        size="md"
        icon={FileText}
        iconClassName="text-danger text-error"
        title={t(
          "option:documentWorkspace.referencesError",
          "Failed to load references"
        )}
        description={
          error.message || t("common:unknownError", "An unknown error occurred")
        }
      />
    </div>
  )
}

/**
 * ReferencesTab - Display document bibliography/references.
 *
 * Features:
 * - Extract and display references from document content
 * - Enrich with citation counts from Semantic Scholar
 * - Show DOI, arXiv, and open access PDF links
 * - Loading and error states
 */
export const ReferencesTab: React.FC = () => {
  const { t } = useTranslation(["option", "common"])
  const activeDocumentId = useDocumentWorkspaceStore((s) => s.activeDocumentId)
  const [searchQuery, setSearchQuery] = React.useState("")
  const [debouncedSearchQuery, setDebouncedSearchQuery] = React.useState("")
  const [enrich, setEnrich] = React.useState(false)
  const [offset, setOffset] = React.useState(0)
  const [pageSize, setPageSize] = React.useState(50)
  const [parseCap, setParseCap] = React.useState<number | undefined>(undefined)
  const isConnected = useConnectionStore((s) => s.state.isConnected)
  const mode = useConnectionStore((s) => s.state.mode)
  const isServerAvailable = isConnected && mode !== "demo"
  const queryClient = useQueryClient()
  const [enrichingRefs, setEnrichingRefs] = React.useState<Record<string, boolean>>({})

  React.useEffect(() => {
    const trimmed = searchQuery.trim()
    if (!trimmed) {
      setDebouncedSearchQuery("")
      return
    }
    const timer = window.setTimeout(() => {
      setDebouncedSearchQuery(searchQuery)
    }, 220)
    return () => window.clearTimeout(timer)
  }, [searchQuery])

  React.useEffect(() => {
    setEnrich(false)
    setEnrichingRefs({})
    setSearchQuery("")
    setDebouncedSearchQuery("")
    setOffset(0)
    setPageSize(50)
    setParseCap(undefined)
  }, [activeDocumentId])

  // Fetch references with enrichment enabled
  const { data, isLoading, error, isFetching } = useDocumentReferences(
    activeDocumentId,
    {
      enrich,
      offset,
      limit: pageSize,
      parseCap,
      search: debouncedSearchQuery,
    }
  )

  const references = data?.references ?? []
  const referencesWithIndex = React.useMemo(
    () =>
      references.map((ref, index) => ({
        ref,
        globalIndex: offset + index,
      })),
    [offset, references]
  )
  const handleExportBibTeX = React.useCallback(() => {
    const openDocs = useDocumentWorkspaceStore.getState().openDocuments
    const activeDoc = openDocs.find((d) => d.id === activeDocumentId)
    const docTitle = activeDoc?.title || "Document"
    const bibRefs = references.map((ref) => ({
      title: ref.title || ref.raw_text.slice(0, 150),
      authors: ref.authors
        ? ref.authors.split(",").map((a) => a.trim())
        : undefined,
      year: ref.year,
      venue: ref.venue,
      doi: ref.doi,
      url:
        ref.url ||
        (ref.open_access_pdf ? ref.open_access_pdf : undefined),
      arxivId: ref.arxiv_id,
    }))
    exportReferencesBibTeX(bibRefs, docTitle)
  }, [activeDocumentId, references])

  const normalizedSearchQuery = debouncedSearchQuery.trim()
  const hasAnySearchText = searchQuery.trim().length > 0

  // No document selected
  if (!activeDocumentId) {
    return <NoDocumentState />
  }

  // Server not available
  if (!isServerAvailable) {
    return <ServerUnavailableState />
  }

  // Loading state
  if (isLoading) {
    return <ReferencePlaceholders />
  }

  // Error state
  if (error) {
    return <ErrorState error={error as Error} />
  }

  const totalCount = data.returned_count ?? references.length
  const totalAvailable = data.total_available ?? totalCount
  const detectedCount = data.total_detected ?? totalAvailable

  // No references at all in the document (keep UI mounted when a search query is active!)
  if (totalAvailable === 0 && !hasAnySearchText && detectedCount === 0) {
    return <NoReferencesState />
  }

  const arxivCount = references.filter((ref) => ref.arxiv_id).length
  const s2Count = references.filter((ref) => ref.semantic_scholar_id).length
  const enrichedCount = data.enriched_count ?? 0
  const enrichmentLimited = Boolean(data.enrichment_limited)
  const isTruncated = Boolean(data.truncated && detectedCount > totalAvailable)
  const currentPage = totalAvailable > 0 ? Math.floor(offset / pageSize) + 1 : 1
  const totalPages = Math.max(1, Math.ceil(Math.max(1, totalAvailable) / pageSize))
  const hasPrevPage = offset > 0
  const hasNextPage = Boolean(data.has_more)
  const isSearchActive = normalizedSearchQuery.length > 0
  const pageStart = totalCount > 0 ? offset + 1 : 0
  const pageEnd = offset + totalCount

  const currentQueryKey = [
    "document-references",
    activeDocumentId,
    enrich,
    offset,
    pageSize,
    parseCap ?? null,
    normalizedSearchQuery || null,
  ] as const

  const handleEnrichReference = async (globalIndex: number, key: string) => {
    if (!activeDocumentId) return
    setEnrichingRefs((prev) => ({ ...prev, [key]: true }))
    try {
      const response = await tldwClient.getDocumentReferences(activeDocumentId, {
        enrich: true,
        referenceIndex: globalIndex,
        offset,
        limit: pageSize,
        parseCap,
        ...(normalizedSearchQuery.length > 0 ? { search: normalizedSearchQuery } : {}),
      })
      queryClient.setQueryData(currentQueryKey, response)
      queryClient.setQueryData(
        [
          "document-references",
          activeDocumentId,
          true,
          offset,
          pageSize,
          parseCap ?? null,
          normalizedSearchQuery || null,
        ],
        response
      )
      queryClient.setQueryData(
        [
          "document-references",
          activeDocumentId,
          false,
          offset,
          pageSize,
          parseCap ?? null,
          normalizedSearchQuery || null,
        ],
        response
      )
    } catch (err) {
      console.error("Failed to enrich reference:", err)
      message.error(
        t(
          "option:documentWorkspace.enrichReferenceFailed",
          "Failed to enrich reference"
        )
      )
    } finally {
      setEnrichingRefs((prev) => ({ ...prev, [key]: false }))
    }
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="p-3">
        {/* Header */}
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2 text-xs text-text-muted">
            <span className="text-sm font-medium text-text">
              {t("option:documentWorkspace.references", "References")}
            </span>
            <Tag className="m-0 rounded-full px-2 py-0.5 text-xs">
              {totalAvailable}
            </Tag>
          </div>
          <div className="flex items-center gap-2">
            <Select
              size="small"
              aria-label={t(
                "option:documentWorkspace.referencesParseCap",
                "Reference parse limit"
              )}
              value={parseCap === undefined ? "all" : String(parseCap)}
              options={[
                { value: "all", label: t("option:documentWorkspace.referencesCapAll", "All") },
                { value: "100", label: "100" },
                { value: "250", label: "250" },
                { value: "500", label: "500" },
                { value: "1000", label: "1000" },
              ]}
              onChange={(value) => {
                setParseCap(value === "all" ? undefined : Number(value))
                setOffset(0)
              }}
              className="w-20"
            />
            {isTruncated && (
              <Tooltip
                title={t(
                  "option:documentWorkspace.referencesTruncatedHint",
                  "Showing first {{shown}} of {{detected}} detected references after cap",
                  { shown: totalAvailable, detected: detectedCount }
                )}
              >
                <Tag className="m-0 text-xs" color="gold">
                  {t("option:documentWorkspace.referencesTruncated", "truncated")}
                </Tag>
              </Tooltip>
            )}
            {enrich && enrichedCount > 0 && (
              <Tooltip
                title={t(
                  "option:documentWorkspace.referencesEnrichedCountHint",
                  "{{count}} references updated from external sources",
                  { count: enrichedCount }
                )}
              >
                <Tag className="m-0 text-xs" color="blue">
                  {enrichedCount} {t("option:documentWorkspace.enriched", "enriched")}
                </Tag>
              </Tooltip>
            )}
            {enrichmentLimited && (
              <Tooltip
                title={t(
                  "option:documentWorkspace.referencesEnrichmentLimitedHint",
                  "Enrichment is capped to keep response times fast"
                )}
              >
                <Tag className="m-0 text-xs" color="default">
                  {t("option:documentWorkspace.limited", "limited")}
                </Tag>
              </Tooltip>
            )}
            {data.enrichment_source && (
              <span className="text-xs text-text-muted">
                {t("option:documentWorkspace.enriched", "enriched")}
              </span>
            )}
            {!enrich && (
              <Tooltip
                title={t(
                  "option:documentWorkspace.enrichReferencesHint",
                  "Fetch citation counts and links (limited)"
                )}
              >
                <Button
                  size="small"
                  type="default"
                  onClick={() => setEnrich(true)}
                  disabled={isFetching}
                >
                  {t("option:documentWorkspace.enrichReferences", "Enrich")}
                </Button>
              </Tooltip>
            )}
            {enrich && isFetching && (
              <span className="text-xs text-text-muted">
                {t("option:documentWorkspace.enriching", "Enriching...")}
              </span>
            )}
            <Tooltip
              title={t(
                "option:documentWorkspace.exportBibTeX",
                "Export references as BibTeX"
              )}
            >
              <Button
                size="small"
                type="text"
                icon={<Download className="h-3.5 w-3.5" />}
                onClick={handleExportBibTeX}
                disabled={references.length === 0}
              >
                BibTeX
              </Button>
            </Tooltip>
          </div>
        </div>

        {/* Search */}
        <Input
          placeholder={t(
            "option:documentWorkspace.searchReferences",
            "Search references..."
          )}
          value={searchQuery}
          onChange={(e) => {
            setSearchQuery(e.target.value)
            setOffset(0)
          }}
          size="small"
          prefix={<Search className="h-4 w-4 text-muted" />}
          className="mb-3"
          allowClear
        />

        {/* Counts */}
        <div className="mb-3 flex flex-wrap items-center gap-2 text-xs text-text-muted">
          <span>
            {isTruncated
              ? t(
                  "option:documentWorkspace.referencesCountTruncated",
                  "{{shown}} / {{detected}} references (cap applied)",
                  { shown: totalAvailable, detected: detectedCount }
                )
              : t("option:documentWorkspace.referencesCount", "{{count}} references", {
                  count: totalAvailable,
                })}
          </span>
          <span>
            {t(
              "option:documentWorkspace.referencesPageWindow",
              "Showing {{start}}-{{end}}",
              { start: pageStart, end: pageEnd }
            )}
          </span>
          {arxivCount > 0 && (
            <span>
              {arxivCount}{" "}
              {t("option:documentWorkspace.arxivShort", "arXiv")}
            </span>
          )}
          {s2Count > 0 && (
            <span>
              {s2Count} {t("option:documentWorkspace.s2Short", "S2")}
            </span>
          )}
        </div>
        {isSearchActive && (
          <div className="mb-2 text-xs text-text-muted">
            {t(
              "option:documentWorkspace.referencesSearchScope",
              "Search runs across all parsed references; this page shows {{start}}-{{end}} of {{total}} matches.",
              { start: pageStart, end: pageEnd, total: totalAvailable }
            )}
          </div>
        )}
        {isSearchActive && hasNextPage && (
          <div className="mb-2 text-xs text-text-muted">
            {t(
              "option:documentWorkspace.referencesSearchMoreMatches",
              "More matching references are available. Use Next to continue."
            )}
          </div>
        )}
        <div className="mb-3 flex items-center justify-between gap-2">
          <div className="text-xs text-text-muted">
            {t(
              "option:documentWorkspace.referencesPageIndicator",
              "Page {{current}} / {{total}}",
              { current: currentPage, total: totalPages }
            )}
          </div>
          <div className="flex items-center gap-2">
            <Select
              size="small"
              aria-label={t(
                "option:documentWorkspace.referencesPerPage",
                "References per page"
              )}
              value={String(pageSize)}
              options={[
                { value: "25", label: "25" },
                { value: "50", label: "50" },
                { value: "100", label: "100" },
                { value: "200", label: "200" },
              ]}
              onChange={(value) => {
                setPageSize(Number(value))
                setOffset(0)
              }}
              className="w-20"
            />
            <Button
              size="small"
              onClick={() => setOffset((prev) => Math.max(0, prev - pageSize))}
              disabled={!hasPrevPage || isFetching}
            >
              {t("common:previous", "Previous")}
            </Button>
            <Button
              size="small"
              onClick={() =>
                setOffset((data?.next_offset ?? offset + pageSize))
              }
              disabled={!hasNextPage || isFetching}
            >
              {t("common:next", "Next")}
            </Button>
          </div>
        </div>

        {/* References list */}
        {referencesWithIndex.length === 0 ? (
          <NoFilteredReferencesState
            onClear={
              hasAnySearchText
                ? () => {
                    setSearchQuery("")
                    setDebouncedSearchQuery("")
                    setOffset(0)
                  }
                : undefined
            }
          />
        ) : (
          <div className="space-y-2">
            {referencesWithIndex.map(({ ref, globalIndex }) => {
              const key = getReferenceKey(ref, globalIndex)
              return (
                <ReferenceCard
                  key={key}
                  reference={ref}
                  index={globalIndex}
                  isEnriching={Boolean(enrichingRefs[key])}
                  onEnrich={() => handleEnrichReference(globalIndex, key)}
                />
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}

export default ReferencesTab
