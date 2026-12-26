import { bgRequest } from "@/services/background-proxy"

type Claim = {
  field: string
  text: string
  excerpt: string
  start: number
  end: number
  evidence_version: string
  locator: string
}

export type Observation = {
  id: string
  provider: string
  url?: string | null
  title?: string
  authors?: string[]
  metadata?: { journal?: string }
  aliases?: Record<string, string>
  published_at?: string | null
  abstract?: string | null
}

/** Only present HTTPS links without credentials on retained papers. */
export function paperUrl(value?: string | null) {
  if (!value) return
  try {
    const url = new URL(value)
    if (url.protocol === "https:" && !url.username && !url.password) return url.href
  } catch {
    return undefined
  }
}

export type Paper = {
  id: string
  work_id: string
  monitor_id: string
  reason: string
  title: string
  first_seen: string
  observation: Observation
  card: {
    observation_id: string
    status: string
    version?: string | null
    reason?: string | null
    next_eligible_at?: string | null
    provider?: string | null
    model?: string | null
    prompt_version?: string | null
    analyzed_at?: string | null
    claims: Claim[]
    suggestions: string[]
  }
}

export type RadarBriefing = {
  id: string
  monitor_id: string
  watchlist_id: number
  job_id?: number
  run_id: number
  status: string
  artifact_status?: string | null
  delivery_status?: string | null
  occurrence: { slot: string }
  providers: Record<string, { status: string }>
  selected: Paper[]
  omitted_count: number
}

export type Rating = "relevant" | "irrelevant" | null
export type PaperRow = Pick<Paper, "id" | "title" | "first_seen"> & { feedback?: Rating; feedback_allowed?: boolean }

type Page = {
  items: PaperRow[]
  pagination: { next_cursor: string | null }
}
type Counts = { pending: number; failed: number; deferred: number; oldest_pending_at?: string | null }
type Match = Omit<Paper, "observation"> & { observations: Observation[] }
const root = "/api/v1/watchlists/academic"
const read = <T>(path: string, abortSignal: AbortSignal) =>
  bgRequest<T>({ method: "GET", path: `${root}${path}`, abortSignal })

export const getSelection = (id: string, signal: AbortSignal) =>
  read<RadarBriefing | null>(`/monitors/${encodeURIComponent(id)}/briefing`, signal)

export const getCardSummary = (id: number, signal: AbortSignal) =>
  read<Counts>(`/cards?watchlist_id=${id}`, signal)

export const getPapers = (id: number, cursor: string | null, signal: AbortSignal) =>
  read<Page>(`/matches?watchlist_id=${id}&limit=10${cursor ? "&cursor=" + encodeURIComponent(cursor) : ""}`, signal)

export const getPaper = (id: string, signal: AbortSignal) =>
  read<Match>(`/matches/${encodeURIComponent(id)}`, signal)

export const retryAnalysis = (id: string) =>
  bgRequest<Paper["card"]>({ method: "POST", path: `${root}/matches/${encodeURIComponent(id)}/retry` })

export type PublicationPeriod = {
  start: string
  end: string
  count: number
  corpus: number
  share: number | null
}

export type PublicationTrends = {
  monitor_id: string
  days: number
  minimum_sample: number
  previous: PublicationPeriod
  current: PublicationPeriod
  relative_change: number | null
  warnings: string[]
  incomplete_providers: string[]
  excluded: number
  papers: { match_id: string; observation_id: string; title: string; published_at: string }[]
  next_offset: number | null
}

/** Load one live comparison in the same account as its retained evidence. */
export async function getPublicationTrends(id: string, days: number, offset: number, signal: AbortSignal) {
  const { resolveServicePromptScope } = await import("@/services/service-prompts")
  const { requestScopeFields } = await import("@/services/tldw/domains/service-prompts")
  const scope = await resolveServicePromptScope({ signal })
  signal.throwIfAborted()
  const result = await bgRequest<PublicationTrends>({
    ...requestScopeFields(scope),
    path: `/api/v1/watchlists/academic/monitors/${encodeURIComponent(id)}/trends?days=${days}&offset=${offset}`,
    method: "GET", abortSignal: signal
  })
  signal.throwIfAborted()
  if (result.monitor_id !== id || result.days !== days) throw new Error("Unexpected publication comparison")
  return result
}
