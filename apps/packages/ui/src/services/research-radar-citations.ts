import { bgRequest } from "@/services/background-proxy"
import { PREVIEW_TIMEOUT_MS } from "@/services/research-radar"
import { getRadarObservation } from "@/services/research-radar-handoff"
import { requestScopeFields } from "@/services/tldw/domains/service-prompts"
import type { RadarMonitor, RadarSearch, RadarSelection } from "@/types/research-radar"

export type CitationSeed = { matchId: string; observationId: string; watchlistId: number; openalex: string }
export type CitationOptions = { schedule: RadarSearch["schedule"]; initial_days: number; works_per_run: number }
export type CitationPreview = CitationOptions & RadarSelection & {
  watchlist_id: number
  provider: "openalex"
  seed_id: string
  direction: "citers"
  depth: 1
  requests_per_run: 1
  next_run_at: string
  status: string
  truncated: boolean
  results: { title: string }[]
  preview_token: string | null
}

async function citationRequest({ matchId, observationId }: CitationSeed, signal: AbortSignal) {
  const { resolveServicePromptScope } = await import("@/services/service-prompts")
  const scope = await resolveServicePromptScope({ signal })
  signal.throwIfAborted()
  const path = `/api/v1/watchlists/academic/matches/${encodeURIComponent(matchId)}/observations/${encodeURIComponent(observationId)}/citation-watch` as const
  return { scope, path, request: { ...requestScopeFields(scope), method: "POST" as const, abortSignal: signal } }
}

function sameOptions(options: CitationOptions, { schedule, initial_days, works_per_run }: CitationOptions) {
  return schedule.local_time === options.schedule.local_time && schedule.timezone === options.schedule.timezone &&
    initial_days === options.initial_days && works_per_run === options.works_per_run
}

/** Reject a different seed, direction or budget before exposing a confirmation. */
export async function previewCitationWatch(seed: CitationSeed, options: CitationOptions, signal: AbortSignal) {
  const { scope, path, request } = await citationRequest(seed, signal)
  const result = await bgRequest<CitationPreview>({ ...request, path: `${path}/preview`, body: options, timeoutMs: PREVIEW_TIMEOUT_MS })
  signal.throwIfAborted()
  if (result.match_id !== seed.matchId || result.observation_id !== seed.observationId ||
      result.seed_id !== seed.openalex || result.watchlist_id !== seed.watchlistId ||
      result.provider !== "openalex" || result.direction !== "citers" || result.depth !== 1 ||
      result.requests_per_run !== 1 || !sameOptions(options, result) || !Number.isFinite(Date.parse(result.next_run_at)) ||
      typeof result.truncated !== "boolean" || !Array.isArray(result.results) || result.results.length > options.works_per_run ||
      !result.results.every(item => typeof item.title === "string")) {
    throw new Error("Unexpected citation preview")
  }
  await getRadarObservation(scope, result, signal)
  return result
}

/** Only resubmit the schedule and limits the reader chose, with the server's preview token. */
export async function confirmCitationWatch(seed: CitationSeed, options: CitationOptions, token: string, signal: AbortSignal) {
  const { path, request } = await citationRequest(seed, signal)
  const result = await bgRequest<RadarMonitor>({
    ...request, path, body: { ...options, preview_token: token, confirm: true }
  })
  signal.throwIfAborted()
  const { citation, query, schedule, limits } = result.spec
  if (!["active", "paused", "pending", "deleted"].includes(result.status) ||
      result.watchlist_id !== seed.watchlistId || citation?.match_id !== seed.matchId ||
      citation.observation_id !== seed.observationId || citation.openalex_id !== seed.openalex ||
      citation.direction !== "citers" || citation.depth !== 1 || query.cites !== seed.openalex ||
      query.providers.length !== 1 || query.providers[0] !== "openalex" || !sameOptions(options, { ...limits, schedule })) {
    throw new Error("Unexpected citation monitor")
  }
  return result.status
}
