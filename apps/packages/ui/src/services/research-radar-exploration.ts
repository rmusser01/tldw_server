import { bgRequest } from "@/services/background-proxy"
import { PREVIEW_TIMEOUT_MS } from "@/services/research-radar"
import { getRadarObservation } from "@/services/research-radar-handoff"
import { requestScopeFields } from "@/services/tldw/domains/service-prompts"
import type { RadarSelection } from "@/types/research-radar"

export type ExplorationMode = "similar" | "citers" | "references"

type Suggestion = {
  paper_id: string
  title: string
  primary_id: string
  url: string
  score: number | null
}

export type Exploration = RadarSelection & {
  provider: "firecrawl"
  seed_id: string | null
  mode: ExplorationMode
  status: "ok" | "unsupported_seed" | "not_indexed"
  items: Suggestion[]
  pool_size: number
  unlinked_count?: number
  truncated: boolean
}

/** Resolve the current account only on submit. The server owns seed choice and deduplication. */
export async function exploreRadarPaper(
  matchId: string, observationId: string, mode: ExplorationMode, intent: string, signal: AbortSignal
) {
  const { resolveServicePromptScope } = await import("@/services/service-prompts")
  const scope = await resolveServicePromptScope({ signal })
  signal.throwIfAborted()
  const result = await bgRequest<Exploration>({
    ...requestScopeFields(scope),
    path: `/api/v1/watchlists/academic/matches/${encodeURIComponent(matchId)}/observations/${encodeURIComponent(observationId)}/explore`,
    method: "POST",
    body: { mode, intent },
    abortSignal: signal,
    timeoutMs: PREVIEW_TIMEOUT_MS
  })
  if (result.provider !== "firecrawl" || result.match_id !== matchId ||
      result.observation_id !== observationId || result.mode !== mode || !Array.isArray(result.items)) {
    throw new Error("Unexpected Radar exploration response")
  }
  // Recheck read access after the provider call, without reloading the latest card.
  signal.throwIfAborted()
  await getRadarObservation(scope, result, signal)
  return result
}

/** Only link to the publication resolvers used by the server. */
export function publicationLink({ primary_id, url }: Suggestion) {
  if (!primary_id || !url) return
  const separator = primary_id.indexOf(":")
  const value = primary_id.slice(separator + 1)
  if (separator < 1 || !value) return
  switch (primary_id.slice(0, separator)) {
    case "doi": return url === "https://doi.org/" + value ? url : undefined
    case "arxiv": return url === "https://arxiv.org/abs/" + value ? url : undefined
    case "pmid": return url === "https://pubmed.ncbi.nlm.nih.gov/" + value + "/" ? url : undefined
    case "pmcid": return url === "https://pmc.ncbi.nlm.nih.gov/articles/" + value + "/" ? url : undefined
  }
}
