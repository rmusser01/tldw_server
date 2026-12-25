/**
 * Grounded Citation Revision Provenance & Verification helpers (X06 / X09 / ADR-138).
 */

import { tldwClient } from "@/services/tldw/TldwApiClient"

export const CITATION_PROVENANCE_KEY = "citation_provenance_v1" as const
export const RESEARCH_PROVENANCE_KEY = "research_provenance_v1" as const

export type CitationSourceKind = "media" | "note" | "chat" | "web" | "unknown"
export type CitationVerificationStatus =
  | "verified"
  | "drifted"
  | "deleted"
  | "locked"
  | "external"
  | "unverified"

export type CitationProvenanceEntry = {
  citation_id: string
  source_type: CitationSourceKind
  source_id: string | null
  chunk_id: string | null
  revision_id: string | null
  content_hash: string | null
  title: string
  url?: string
  score?: number
  status: CitationVerificationStatus
  current_revision?: string | null
  reason?: string | null
  can_open?: boolean
}

export type CitationProvenanceBundle = {
  version: 1
  entries: CitationProvenanceEntry[]
  citations?: unknown[]
  academic_citations?: unknown[]
  chunk_citations?: unknown[]
  knowledge_trust?: unknown
  hard_citations?: unknown[]
}

const isRecord = (v: unknown): v is Record<string, unknown> =>
  Boolean(v) && typeof v === "object" && !Array.isArray(v)

const asNonEmptyString = (v: unknown): string | null => {
  if (typeof v === "number" && Number.isFinite(v)) return String(v)
  if (typeof v === "string" && v.trim().length > 0) return v.trim()
  return null
}

export const inferCitationSourceKind = (
  source: Record<string, unknown>
): CitationSourceKind => {
  const meta = isRecord(source.metadata) ? source.metadata : {}
  const rawType = (
    asNonEmptyString(source.source_type) ??
    asNonEmptyString(meta.source_type) ??
    asNonEmptyString(source.type) ??
    asNonEmptyString(meta.type) ??
    ""
  ).toLowerCase()
  if (rawType.includes("note")) return "note"
  if (rawType.includes("chat") || rawType.includes("conversation")) return "chat"
  if (rawType.includes("web") || rawType === "url" || rawType === "website") {
    return "web"
  }
  if (
    asNonEmptyString(source.media_id ?? meta.media_id ?? meta.mediaId) ||
    ["media", "pdf", "video", "audio", "document", "text"].includes(rawType)
  ) {
    return "media"
  }
  if (asNonEmptyString(source.url ?? meta.url)) return "web"
  return "unknown"
}

export const buildCitationProvenanceBundle = (
  sources: Array<Record<string, unknown>>,
  rawResponse?: Record<string, unknown> | null
): CitationProvenanceBundle | null => {
  if (!Array.isArray(sources) || sources.length === 0) return null

  const entries: CitationProvenanceEntry[] = sources.map((src, idx) => {
    const meta = isRecord(src.metadata) ? src.metadata : {}
    const sourceKind = inferCitationSourceKind(src)
    const sourceId =
      asNonEmptyString(src.source_id) ??
      asNonEmptyString(src.media_id) ??
      asNonEmptyString(src.id) ??
      asNonEmptyString(meta.source_id) ??
      asNonEmptyString(meta.media_id) ??
      asNonEmptyString(meta.mediaId) ??
      asNonEmptyString(meta.note_id) ??
      asNonEmptyString(meta.conversation_id)
    const chunkId =
      asNonEmptyString(src.chunk_id) ??
      asNonEmptyString(meta.chunk_id) ??
      asNonEmptyString(meta.chunkId)
    const revisionId =
      asNonEmptyString(src.revision_id) ??
      asNonEmptyString(meta.revision_id) ??
      asNonEmptyString(meta.version)
    const contentHash =
      asNonEmptyString(src.content_hash) ?? asNonEmptyString(meta.content_hash)
    const title =
      asNonEmptyString(src.name) ??
      asNonEmptyString(meta.title) ??
      asNonEmptyString(meta.source) ??
      `Source ${idx + 1}`
    const url = asNonEmptyString(src.url) ?? asNonEmptyString(meta.url) ?? undefined
    const score =
      typeof src.score === "number"
        ? src.score
        : typeof meta.score === "number"
          ? meta.score
          : undefined

    return {
      citation_id: chunkId ?? sourceId ?? `cit-${idx}`,
      source_type: sourceKind,
      source_id: sourceId,
      chunk_id: chunkId,
      revision_id: revisionId,
      content_hash: contentHash,
      title,
      ...(url ? { url } : {}),
      ...(score !== undefined ? { score } : {}),
      status: sourceKind === "web" ? "external" : "unverified"
    }
  })

  const bundle: CitationProvenanceBundle = {
    version: 1,
    entries
  }
  if (rawResponse && isRecord(rawResponse)) {
    if (Array.isArray(rawResponse.citations)) bundle.citations = rawResponse.citations
    if (Array.isArray(rawResponse.academic_citations)) {
      bundle.academic_citations = rawResponse.academic_citations
    }
    if (Array.isArray(rawResponse.chunk_citations)) {
      bundle.chunk_citations = rawResponse.chunk_citations
    }
    if (rawResponse.knowledge_trust !== undefined) {
      bundle.knowledge_trust = rawResponse.knowledge_trust
    }
    if (Array.isArray(rawResponse.hard_citations)) {
      bundle.hard_citations = rawResponse.hard_citations
    }
  }
  return bundle
}

const MAX_CITATION_VERIFY_BATCH_SIZE = 128

export const verifyCitationProvenanceEntries = async (
  entries: CitationProvenanceEntry[],
  signal?: AbortSignal
): Promise<CitationProvenanceEntry[]> => {
  if (entries.length === 0) return []
  const merged: CitationProvenanceEntry[] = []

  for (
    let offset = 0;
    offset < entries.length;
    offset += MAX_CITATION_VERIFY_BATCH_SIZE
  ) {
    if (signal?.aborted) {
      const error = new Error("Citation verification aborted")
      error.name = "AbortError"
      throw error
    }
    const batch = entries.slice(offset, offset + MAX_CITATION_VERIFY_BATCH_SIZE)
    const res = await tldwClient.request<{
      results: Array<{
        citation_id?: string | null
        status: CitationVerificationStatus
        current_revision?: string | null
        reason?: string | null
        can_open: boolean
      }>
    }>({
      path: "/api/v1/rag/citations/verify",
      method: "POST",
      abortSignal: signal,
      body: {
        citations: batch.map((entry) => ({
          citation_id: entry.citation_id,
          source_type: entry.source_type,
          source_id: entry.source_id,
          chunk_id: entry.chunk_id,
          revision_id: entry.revision_id,
          content_hash: entry.content_hash,
          url: entry.url ?? null
        }))
      }
    })

    for (let idx = 0; idx < batch.length; idx += 1) {
      const entry = batch[idx]
      const verified = res.results?.[idx]
      if (!verified) {
        merged.push(entry)
        continue
      }
      merged.push({
        ...entry,
        status: verified.status,
        current_revision: verified.current_revision ?? null,
        reason: verified.reason ?? null,
        can_open: verified.can_open
      })
    }
  }

  return merged
}
