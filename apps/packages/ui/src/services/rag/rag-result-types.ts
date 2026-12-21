// Retrieved document with citation info
export type EvidenceOrigin =
  | "local_library"
  | "web_fallback"
  | "mixed"
  | "unknown_origin"

export type RagResult = {
  id?: string
  content?: string
  text?: string
  chunk?: string
  sourceId?: string
  sourceType?: string
  chunkId?: string
  evidenceOrigin?: EvidenceOrigin
  sourceStatus?: string
  unavailableReason?: string | null
  metadata?: {
    title?: string
    source?: string
    url?: string
    page_number?: number
    chunk_id?: string | number
    source_type?: string
    [key: string]: unknown
  }
  score?: number
  // Untyped retrieval scores are ranking values, not measured relevance.
  score_kind?: "ranking" | "relevance_probability"
  excerpt?: string
}

// Citation reference in generated answer
export type CitationRef = {
  index: number // 1-based index as shown in answer [1], [2], etc.
  documentId: string
  excerpt?: string
  startOffset?: number
  endOffset?: number
}
