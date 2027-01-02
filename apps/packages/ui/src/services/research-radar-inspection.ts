import { bgRequest } from "@/services/background-proxy"
import { getRadarObservation } from "@/services/research-radar-handoff"
import type { ClientPathRuntime } from "@/services/tldw/openapi-guard"
import { requestScopeFields } from "@/services/tldw/domains/service-prompts"
import type { RadarSelection } from "@/types/research-radar"

type Locator = {
  media_id: number
  version_number: number
  start: number
  end: number
  digest: string
}

export type Passage = {
  rank: number
  excerpt: string
  verified: boolean
  locator: Locator | null
}

export type Inspection = RadarSelection & {
  source: "local" | "firecrawl"
  status: "ok" | "no_match" | "unavailable"
  seed_id: string | null
  paper_id: string | null
  retrieved_at: string
  verified_count: number
  truncated: boolean
  items: Passage[]
}

export type InspectionRequest = { source: Inspection["source"]; question: string } | { recheck: Passage }

function validPassage(item: Passage, local: boolean) {
  if (!Number.isSafeInteger(item.rank) || item.rank < 1 || typeof item.excerpt !== "string" || !item.excerpt.trim()) return false
  const length = Array.from(item.excerpt).length
  if (length > 480) return false
  if (!local) return item.verified === false && item.locator === null
  if (item.verified !== true || !item.locator) return false
  const { media_id, version_number, start, end, digest } = item.locator
  return [media_id, version_number, start, end].every(Number.isSafeInteger) &&
    media_id > 0 && version_number > 0 && start >= 0 && end <= 500000 && end - start === length &&
    typeof digest === "string" && /^[a-f0-9]{64}$/.test(digest)
}

function locatorBody({ media_id, version_number, start, end, digest }: Locator) {
  return { media_id, version_number, start, end, digest }
}

function samePassage(original: Passage, current: Passage) {
  const a = original.locator
  const b = current.locator
  return a && b && original.excerpt === current.excerpt && a.media_id === b.media_id &&
    a.version_number === b.version_number && a.start === b.start && a.end === b.end && a.digest === b.digest
}

/** Bind every response to the selected observation and recheck access before displaying text. */
export async function inspectRadarPaper(
  matchId: string, observationId: string, request: InspectionRequest, signal: AbortSignal
) {
  const { resolveServicePromptScope } = await import("@/services/service-prompts")
  const scope = await resolveServicePromptScope({ signal })
  signal.throwIfAborted()
  const recheck = "recheck" in request
  if (recheck && !validPassage(request.recheck, true)) throw new Error("Invalid Radar locator")
  const source = recheck ? "local" : request.source
  const local = source === "local"
  const path = `/api/v1/watchlists/academic/matches/${encodeURIComponent(matchId)}/observations/${encodeURIComponent(observationId)}/inspect` as const
  const result = await bgRequest<Inspection>({
    ...requestScopeFields(scope),
    path: (recheck ? `${path}/resolve` : path) satisfies ClientPathRuntime,
    method: "POST",
    body: recheck ? locatorBody(request.recheck.locator!) : { source, question: request.question },
    abortSignal: signal
  })
  signal.throwIfAborted()
  if (result.match_id !== matchId || result.observation_id !== observationId || result.source !== source ||
      !["ok", "no_match", "unavailable"].includes(result.status) || !Number.isFinite(Date.parse(result.retrieved_at)) ||
      !Array.isArray(result.items) || result.items.length > 4 || !result.items.every(item => validPassage(item, local)) ||
      result.verified_count !== (local ? result.items.length : 0) || (result.items.length > 0 && result.status !== "ok") ||
      (!local && result.items.length && !result.paper_id) ||
      (recheck && result.status === "ok" && (result.items.length !== 1 || !samePassage(request.recheck, result.items[0])))) {
    throw new Error("Unexpected Radar passage response")
  }
  await getRadarObservation(scope, result, signal)
  return result
}
