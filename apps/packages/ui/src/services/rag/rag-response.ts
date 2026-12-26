import type { CitationRef, RagResult } from "@/services/rag/rag-result-types"
import { getOriginalResultIndex } from "@/utils/knowledge-qa-result-index"

// Moved unchanged from KnowledgeQAProvider so the Notes Ask panel can reuse them.

// Parse citation indices from generated answer [1], [2], etc.
export function parseCitations(answer: string, results: RagResult[], useOriginalIndexes = false): CitationRef[] {
  const citationMatches = answer.match(/\[(\d+)\]/g) || []
  const indices = citationMatches
    .map((m) => parseInt(m.replace(/[\[\]]/g, ""), 10))
    .filter((i) => i >= 1)

  const uniqueIndices = [...new Set(indices)]
  return uniqueIndices.flatMap((index) => {
    const matches = useOriginalIndexes
      ? results.filter((result, position) => getOriginalResultIndex(result, position) + 1 === index)
      : results.slice(index - 1, index)
    if (matches.length !== 1) return []
    const [result] = matches
    return [{ index, documentId: result.id || `doc_${index}`, excerpt: result.content || result.text }]
  })
}

export function normalizeAnswerText(value: unknown): string | null {
  if (typeof value !== "string") return null
  return value.trim().length > 0 ? value : null
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any -- moved unchanged; the response shape varies by backend
export function extractRagResponse(response: any): {
  results: RagResult[]
  answer: string | null
  expandedQueries: string[]
  metadata: Record<string, unknown>
} {
  const results: RagResult[] =
    response?.results || response?.documents || response?.docs || []
  const answer =
    normalizeAnswerText(response?.generated_answer) ??
    normalizeAnswerText(response?.answer) ??
    normalizeAnswerText(response?.response)
  const expandedQueries = Array.isArray(response?.expanded_queries)
    ? response.expanded_queries.filter(
        (value: unknown): value is string =>
          typeof value === "string" && value.trim().length > 0
      )
    : []
  const metadata =
    response?.metadata && typeof response.metadata === "object"
      ? ({ ...(response.metadata as Record<string, unknown>) } as Record<string, unknown>)
      : {}
  if (response?.faithfulness && typeof response.faithfulness === "object" && !metadata.faithfulness) {
    metadata.faithfulness = response.faithfulness
  }
  if (
    response?.verification_report &&
    typeof response.verification_report === "object" &&
    !metadata.verification_report
  ) {
    metadata.verification_report = response.verification_report
  }
  if (
    response?.retrieval_metrics &&
    typeof response.retrieval_metrics === "object" &&
    !metadata.retrieval_metrics
  ) {
    metadata.retrieval_metrics = response.retrieval_metrics
  }
  if (typeof response?.feedback_id === "string" && !metadata.feedback_id) {
    metadata.feedback_id = response.feedback_id
  }
  return { results, answer, expandedQueries, metadata }
}
