import React from "react"
import { AcademicMonitorAction } from "../../Watchlists/SetupWizard/AcademicMonitorEditor"
import { useTranslation } from "react-i18next"
import { Button, Checkbox, Input, Spin } from "antd"
import { BookOpen, Search } from "lucide-react"
import { ProductStateAlert as Alert } from "@/components/Option/productStatePrimitives"
import {
  fetchResearchDiscoverySources,
  ingestArxivPaper,
  ingestPaperByDoi,
  searchResearchDiscoveryPapers
} from "@/services/research-discovery"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { WorkspaceSourceType } from "@/types/workspace"

export interface DiscoveredPaperCandidate {
  mediaId: number
  title: string
  type: WorkspaceSourceType
  status: "ready" | "processing"
  url?: string
}

interface DiscoverySourceEntry {
  id: string
  name: string
  description?: string
  default_enabled?: boolean
}

interface DiscoveryPaperResult {
  id: string
  title: string
  authors: string[]
  year?: number | string | null
  venue?: string | null
  doi?: string | null
  arxiv_id?: string | null
  pmid?: string | null
  url?: string | null
  pdf_url?: string | null
  abstract?: string | null
  source?: string | null
}

interface DiscoverPapersTabProps {
  onAddSources: (
    candidates: DiscoveredPaperCandidate[],
    options?: { closeModal?: boolean }
  ) => Promise<void>
  setProcessing: (value: boolean) => void
  setError: (error: string | null) => void
}

const DEFAULT_ACADEMIC_SOURCES: DiscoverySourceEntry[] = [
  { id: "openalex", name: "OpenAlex", default_enabled: true },
  { id: "semantic_scholar", name: "Semantic Scholar", default_enabled: true },
  { id: "crossref", name: "Crossref", default_enabled: true },
  { id: "arxiv", name: "arXiv", default_enabled: true },
  { id: "pubmed", name: "PubMed", default_enabled: false },
  { id: "zenodo", name: "Zenodo", default_enabled: false },
  { id: "figshare", name: "Figshare", default_enabled: false },
  { id: "osf", name: "OSF", default_enabled: false }
]

const extractMediaId = (response: unknown): number | null => {
  if (!response || typeof response !== "object") return null
  const rec = response as Record<string, unknown>
  const direct = Number(rec.media_id ?? rec.db_id ?? rec.id)
  if (Number.isFinite(direct) && direct > 0) return direct
  const nested = (rec.result ?? (Array.isArray(rec.results) ? rec.results[0] : null)) as
    | Record<string, unknown>
    | null
  if (nested && typeof nested === "object") {
    const id = Number(nested.media_id ?? nested.db_id ?? nested.id)
    if (Number.isFinite(id) && id > 0) return id
  }
  return null
}

export const DiscoverPapersTab: React.FC<DiscoverPapersTabProps> = ({
  onAddSources,
  setProcessing,
  setError
}) => {
  const { t } = useTranslation(["playground", "common", "watchlists"])
  const [catalog, setCatalog] = React.useState<DiscoverySourceEntry[]>(DEFAULT_ACADEMIC_SOURCES)
  const [selectedSourceIds, setSelectedSourceIds] = React.useState<string[]>([
    "openalex",
    "semantic_scholar",
    "crossref",
    "arxiv"
  ])
  const [query, setQuery] = React.useState("")
  const [quickIdentifier, setQuickIdentifier] = React.useState("")
  const [searching, setSearching] = React.useState(false)
  const [ingestingQuick, setIngestingQuick] = React.useState(false)
  const [results, setResults] = React.useState<DiscoveryPaperResult[]>([])
  const [selectedIndexes, setSelectedIndexes] = React.useState<Set<number>>(new Set())
  const [ingestedIndexes, setIngestedIndexes] = React.useState<Set<number>>(new Set())

  React.useEffect(() => {
    let cancelled = false
    const loadCatalog = async () => {
      try {
        const res = await fetchResearchDiscoverySources()
        if (!res.ok || cancelled) return
        const payload = await res.json()
        const rawSources = Array.isArray(payload?.sources)
          ? payload.sources
          : Array.isArray(payload)
            ? payload
            : []
        if (rawSources.length > 0 && !cancelled) {
          const normalized: DiscoverySourceEntry[] = rawSources.map((s: any) => ({
            id: String(s.id ?? s.source_id ?? ""),
            name: String(s.display_name ?? s.name ?? s.label ?? s.source_id ?? s.id ?? ""),
            description:
              typeof s.description === "string"
                ? s.description
                : typeof s.trust_notes === "string"
                  ? s.trust_notes
                  : undefined,
            default_enabled: Boolean(s.default_enabled ?? s.enabled)
          })).filter((s: DiscoverySourceEntry) => s.id.length > 0)
          if (normalized.length > 0) {
            setCatalog(normalized)
          }
        }
      } catch {
        // Keep built-in default catalog fallback when offline.
      }
    }
    void loadCatalog()
    return () => {
      cancelled = true
    }
  }, [])

  const toggleCatalogSource = (sourceId: string) => {
    setSelectedSourceIds((prev) => {
      if (prev.includes(sourceId)) {
        return prev.length > 1 ? prev.filter((id) => id !== sourceId) : prev
      }
      return [...prev, sourceId].slice(0, 8)
    })
  }

  const handleSearchPapers = async () => {
    const trimmed = query.trim()
    if (!trimmed) return
    setSearching(true)
    setError(null)
    setResults([])
    setSelectedIndexes(new Set())
    setIngestedIndexes(new Set())

    try {
      const res = await searchResearchDiscoveryPapers({
        query: trimmed,
        source_ids: selectedSourceIds,
        total_limit: 15
      })
      if (!res.ok) {
        throw new Error(`Discovery search failed (${res.status})`)
      }
      const payload = await res.json()
      const items = Array.isArray(payload?.results)
        ? payload.results
        : Array.isArray(payload?.items)
          ? payload.items
          : []
      const extractYear = (value: unknown): number | string | null => {
        if (typeof value === "number" && Number.isFinite(value)) return value
        if (typeof value === "string") {
          const match = value.match(/\b(19|20)\d{2}\b/)
          if (match) return Number(match[0])
        }
        return null
      }
      const selectSafeOaCandidateUrl = (item: any): string | null => {
        const candidates = Array.isArray(item?.oa_candidates) ? item.oa_candidates : []
        const usable = candidates.filter(
          (candidate: any) =>
            candidate &&
            typeof candidate.safe_url === "string" &&
            candidate.safe_url.trim().length > 0
        )
        if (usable.length === 0) return null
        if (typeof item?.recommended_candidate_id === "string") {
          const recommended = usable.find(
            (candidate: any) => candidate.candidate_id === item.recommended_candidate_id
          )
          if (recommended) return recommended.safe_url.trim()
        }
        const sorted = [...usable].sort((a: any, b: any) => {
          const rankA = typeof a.rank === "number" ? a.rank : Number.MAX_SAFE_INTEGER
          const rankB = typeof b.rank === "number" ? b.rank : Number.MAX_SAFE_INTEGER
          return rankA - rankB
        })
        return sorted[0]?.safe_url?.trim() || null
      }
      const normalized: DiscoveryPaperResult[] = items.map((item: any, idx: number) => {
        const oaSafeUrl = selectSafeOaCandidateUrl(item)
        return {
          id: String(item.result_id ?? item.id ?? item.doi ?? item.arxiv_id ?? `paper-${idx}`),
          title: String(item.title ?? "Untitled paper"),
          authors: Array.isArray(item.authors)
            ? item.authors.map((a: any) => (typeof a === "string" ? a : String(a?.name || ""))).filter(Boolean)
            : [],
          year: item.year ?? item.publication_year ?? extractYear(item.published_at),
          venue: item.venue ?? item.journal ?? item.safe_metadata?.venue ?? null,
          doi: item.doi ?? null,
          arxiv_id: item.arxiv_id ?? null,
          pmid: item.pmid ?? null,
          url: item.canonical_url ?? item.url ?? item.landing_page_url ?? null,
          pdf_url: oaSafeUrl ?? item.pdf_url ?? item.open_access_pdf_url ?? null,
          abstract: item.abstract ?? item.snippet ?? null,
          source: item.primary_source_id ?? item.primary_provider ?? item.source ?? item.source_id ?? null
        }
      })
      setResults(normalized)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : t("playground:sources.discoverPapersFailed", "Could not search academic sources.")
      )
    } finally {
      setSearching(false)
    }
  }

  const ingestSinglePaper = async (paper: DiscoveryPaperResult): Promise<DiscoveredPaperCandidate | null> => {
    if (paper.arxiv_id) {
      const res = await ingestArxivPaper(paper.arxiv_id, true)
      if (res.ok) {
        const data = await res.json()
        const mediaId = extractMediaId(data)
        if (mediaId) {
          return {
            mediaId,
            title: paper.title,
            type: "pdf",
            status: "processing",
            url: paper.pdf_url || paper.url || `https://arxiv.org/abs/${paper.arxiv_id}`
          }
        }
      }
    }

    if (paper.doi) {
      const res = await ingestPaperByDoi(paper.doi, true)
      if (res.ok) {
        const data = await res.json()
        const mediaId = extractMediaId(data)
        if (mediaId) {
          return {
            mediaId,
            title: paper.title,
            type: "pdf",
            status: "processing",
            url: paper.pdf_url || paper.url || `https://doi.org/${paper.doi}`
          }
        }
      }
    }

    const fallbackUrl = paper.pdf_url || paper.url
    if (fallbackUrl) {
      const response = await tldwClient.addMedia(fallbackUrl, {
        perform_chunking: "true",
        generate_embeddings: "true",
        embedding_dispatch_mode: "background"
      })
      const mediaId = extractMediaId(response)
      if (mediaId) {
        return {
          mediaId,
          title: paper.title,
          type: paper.pdf_url ? "pdf" : "website",
          status: "processing",
          url: fallbackUrl
        }
      }
    }
    return null
  }

  const handleQuickIngestIdentifier = async () => {
    const trimmed = quickIdentifier.trim()
    if (!trimmed) return
    setIngestingQuick(true)
    setError(null)
    try {
      const isArxiv = /^(\d{4}\.\d{4,5}(v\d+)?|arxiv:)/i.test(trimmed)
      const cleanedArxiv = trimmed.replace(/^arxiv:/i, "")
      const candidate = await ingestSinglePaper(
        isArxiv
          ? { id: cleanedArxiv, title: `arXiv:${cleanedArxiv}`, authors: [], arxiv_id: cleanedArxiv }
          : { id: trimmed, title: `DOI:${trimmed}`, authors: [], doi: trimmed.replace(/^https?:\/\/doi\.org\//i, "") }
      )
      if (candidate) {
        await onAddSources([candidate], { closeModal: false })
        setQuickIdentifier("")
      } else {
        setError(
          t(
            "playground:sources.quickIdentifierFailed",
            "Could not ingest an open-access PDF for that DOI or arXiv ID."
          )
        )
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : t("playground:sources.quickIdentifierFailed", "Could not ingest paper.")
      )
    } finally {
      setIngestingQuick(false)
    }
  }

  const handleIngestSelected = async () => {
    if (selectedIndexes.size === 0) return
    setProcessing(true)
    setError(null)
    const added: DiscoveredPaperCandidate[] = []
    const succeeded = new Set<number>(ingestedIndexes)
    let failedCount = 0

    try {
      for (const idx of Array.from(selectedIndexes)) {
        const paper = results[idx]
        if (!paper) continue
        try {
          const candidate = await ingestSinglePaper(paper)
          if (candidate) {
            added.push(candidate)
            succeeded.add(idx)
          } else {
            failedCount += 1
          }
        } catch {
          failedCount += 1
        }
      }
      setIngestedIndexes(succeeded)
      setSelectedIndexes((prev) => {
        const next = new Set(prev)
        succeeded.forEach((idx) => next.delete(idx))
        return next
      })
      if (added.length > 0) {
        await onAddSources(added, { closeModal: false })
      }
      if (failedCount > 0) {
        setError(
          t(
            "playground:sources.discoverIngestPartialError",
            "Added {{added}} paper(s); {{failed}} lacked an ingestable open-access PDF or failed.",
            { added: added.length, failed: failedCount }
          )
        )
      }
    } finally {
      setProcessing(false)
    }
  }

  return (
    <div data-testid="discover-papers-tab" className="space-y-4">
      <Alert
        type="info"
        showIcon
        title={t(
          "playground:sources.discoverEgressDisclosure",
          "Metadata-only preview across selected scholarly backends ({{sources}}). URLs are inert until you explicitly ingest selected papers.",
          {
            sources: catalog
              .filter((c) => selectedSourceIds.includes(c.id))
              .map((c) => c.name)
              .join(", ")
          }
        )}
      />

      <div className="flex flex-wrap gap-1.5" role="group" aria-label={t("playground:sources.scholarlyBackends", "Scholarly backends")}>
        {catalog.map((src) => {
          const active = selectedSourceIds.includes(src.id)
          return (
            <button
              key={src.id}
              type="button"
              aria-pressed={active}
              onClick={() => toggleCatalogSource(src.id)}
              className={`rounded-full border px-2.5 py-0.5 text-xs font-medium transition ${
                active
                  ? "border-primary/40 bg-primary/10 text-primary"
                  : "border-border bg-surface text-text-muted hover:bg-surface2"
              }`}
            >
              {src.name}
            </button>
          )
        })}
      </div>

      <div className="flex gap-2">
        <Input
          prefix={<Search className="h-4 w-4 text-text-muted" />}
          aria-label={t("playground:sources.discoverPapersInput", "Search academic papers")}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onPressEnter={() => void handleSearchPapers()}
          placeholder={t(
            "playground:sources.discoverPapersPlaceholder",
            "Search OpenAlex, Semantic Scholar, Crossref, arXiv, PubMed..."
          )}
          className="flex-1"
        />
        <Button
          type="primary"
          onClick={() => void handleSearchPapers()}
          loading={searching}
          disabled={!query.trim()}
        >
          {t("common:search", "Search")}
        </Button>
      </div>

      {query.trim() && (
        <AcademicMonitorAction topic={query.trim()} sourceIds={selectedSourceIds}
          label={t("watchlists:radar.watch", "Watch this search")} />
      )}

      <div className="flex items-center gap-2 rounded-md border border-border bg-surface2/40 p-2">
        <BookOpen className="h-4 w-4 shrink-0 text-text-muted" aria-hidden="true" />
        <Input
          size="small"
          aria-label={t("playground:sources.quickDoiArxivLabel", "Quick ingest by DOI or arXiv ID")}
          value={quickIdentifier}
          onChange={(e) => setQuickIdentifier(e.target.value)}
          onPressEnter={() => void handleQuickIngestIdentifier()}
          placeholder={t(
            "playground:sources.quickDoiArxivPlaceholder",
            "Quick add by DOI (10.1038/...) or arXiv ID (2401.12345)"
          )}
          className="flex-1"
        />
        <Button
          size="small"
          onClick={() => void handleQuickIngestIdentifier()}
          loading={ingestingQuick}
          disabled={!quickIdentifier.trim()}
        >
          {t("playground:sources.ingestPaperButton", "Ingest PDF")}
        </Button>
      </div>

      {searching && (
        <div className="flex items-center justify-center py-6">
          <Spin />
        </div>
      )}

      {!searching && results.length > 0 && (
        <>
          <div
            role="listbox"
            aria-multiselectable="true"
            aria-label={t("playground:sources.discoveredPapersList", "Discovered papers")}
            className="max-h-64 space-y-1 overflow-y-auto rounded border border-border p-1"
          >
            {results.map((paper, idx) => {
              const isSelected = selectedIndexes.has(idx)
              const isIngested = ingestedIndexes.has(idx)
              return (
                <div
                  key={`${paper.id}-${idx}`}
                  role="option"
                  aria-selected={isSelected}
                  tabIndex={0}
                  onClick={() => {
                    if (isIngested) return
                    setSelectedIndexes((prev) => {
                      const next = new Set(prev)
                      if (next.has(idx)) next.delete(idx)
                      else next.add(idx)
                      return next
                    })
                  }}
                  onKeyDown={(e) => {
                    if ((e.key === "Enter" || e.key === " ") && !isIngested) {
                      e.preventDefault()
                      setSelectedIndexes((prev) => {
                        const next = new Set(prev)
                        if (next.has(idx)) next.delete(idx)
                        else next.add(idx)
                        return next
                      })
                    }
                  }}
                  className={`flex items-start gap-2 rounded p-2.5 text-xs transition ${
                    isSelected ? "bg-primary/10" : "hover:bg-surface2"
                  }`}
                >
                  <Checkbox
                    aria-label={`Select ${paper.title}`}
                    checked={isSelected}
                    disabled={isIngested}
                    onClick={(e) => e.stopPropagation()}
                    onChange={() => {
                      if (isIngested) return
                      setSelectedIndexes((prev) => {
                        const next = new Set(prev)
                        if (next.has(idx)) next.delete(idx)
                        else next.add(idx)
                        return next
                      })
                    }}
                  />
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex items-center gap-2">
                      <span className="font-medium text-text">{paper.title}</span>
                      {isIngested && (
                        <span className="rounded bg-success/10 px-1.5 py-0.5 text-[10px] font-medium text-success">
                          {t("playground:sources.ingestedBadge", "Added")}
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-text-muted">
                      {[
                        paper.authors.slice(0, 3).join(", "),
                        paper.year ? String(paper.year) : null,
                        paper.venue,
                        paper.source ? `[${paper.source}]` : null
                      ]
                        .filter(Boolean)
                        .join(" · ")}
                    </p>
                    {paper.abstract && (
                      <p className="line-clamp-2 text-[11px] text-text-subtle">
                        {paper.abstract}
                      </p>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
          <div className="flex justify-end">
            <Button
              type="primary"
              disabled={selectedIndexes.size === 0}
              onClick={() => void handleIngestSelected()}
            >
              {t("playground:sources.addSelectedPapers", "Ingest {{count}} paper(s)", {
                count: selectedIndexes.size
              })}
            </Button>
          </div>
        </>
      )}
    </div>
  )
}

export default DiscoverPapersTab
