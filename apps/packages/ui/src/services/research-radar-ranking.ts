import { bgRequest } from "@/services/background-proxy"
import { requestScopeFields, type ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"
import type { PaperRow, Rating } from "./research-radar-reading"

export type RankedPaper = PaperRow & {
  feedback: null
  score: number
  feedback_score: number
  novelty_score: number
  workspace_score: number | null
}

export type Ranking = {
  watchlist_id: number
  workspace_id: string | null
  status: "ranked" | "insufficient" | "regressed" | "unavailable" | "no_candidates"
  training_count: number
  held_out_count: number
  candidate_count: number
  workspace_count: number
  precision_at_10: number | null
  chronological_precision_at_10: number | null
  items: RankedPaper[]
}

export type Feedback = { match_id: string; rating: Rating }

async function post<T>(route: "ranking" | "feedback" | "feedback/reset", body: object, signal: AbortSignal,
  scope?: ServicePromptRequestScope) {
  if (!scope) {
    const { resolveServicePromptScope } = await import("@/services/service-prompts")
    scope = await resolveServicePromptScope({ signal })
  }
  signal.throwIfAborted()
  const result = await bgRequest<T>({
    ...requestScopeFields(scope), method: "POST", path: `/api/v1/watchlists/academic/${route}`,
    body, abortSignal: signal, timeoutMs: route === "ranking" ? 120000 : undefined
  })
  signal.throwIfAborted()
  return result
}

/** A null rating clears one paper. Only the separate reset endpoint can clear a list. */
export async function ratePaper(watchlist_id: number, feedback: Feedback, signal: AbortSignal) {
  const body = { watchlist_id, ...feedback }
  const saved = await post<typeof body>("feedback", body, signal)
  if (saved.watchlist_id !== watchlist_id || saved.match_id !== feedback.match_id || saved.rating !== feedback.rating) {
    throw new Error("Unexpected feedback receipt")
  }
}

export async function resetFeedback(watchlist_id: number, signal: AbortSignal) {
  const result = await post<{ watchlist_id: number; cleared: number }>("feedback/reset", { watchlist_id, confirm: true }, signal)
  if (result.watchlist_id !== watchlist_id || !Number.isSafeInteger(result.cleared) || result.cleared < 0) {
    throw new Error("Unexpected feedback reset receipt")
  }
  return result.cleared
}

const unit = (n: number | null): n is number => n !== null && Number.isFinite(n) && n >= 0 && n <= 1
const count = (n: number, limit: number) => Number.isInteger(n) && n >= 0 && n <= limit

/** Only expose results for the requested context and a passing held-out comparison. */
export async function rankPapers(watchlist_id: number, signal: AbortSignal, workspace?: { id: string; scope: ServicePromptRequestScope }) {
  const body = { watchlist_id, confirm: true, ...(workspace && { workspace_id: workspace.id }) }
  const result = await post<Ranking>("ranking", body, signal, workspace?.scope)
  const { status, items, precision_at_10: precision, chronological_precision_at_10: baseline } = result
  if (result.watchlist_id !== watchlist_id || result.workspace_id !== (workspace?.id ?? null) ||
      !count(result.training_count, 30) || !count(result.held_out_count, 20) ||
      !count(result.candidate_count, 50) || !count(result.workspace_count, workspace ? 10 : 0) ||
      (precision !== null && !unit(precision)) || (baseline !== null && !unit(baseline)) || !Array.isArray(items)) {
    throw new Error("Unexpected ranking response")
  }
  if (status !== "ranked") {
    if (!["insufficient", "regressed", "unavailable", "no_candidates"].includes(status) || items.length) {
      throw new Error("Unexpected ranking fallback")
    }
    return result
  }
  if (!unit(precision) || !unit(baseline) || precision < baseline || result.training_count < 5 || result.held_out_count !== 20 ||
      !items.length || items.length > Math.min(result.candidate_count, 10) || new Set(items.map(item => item.id)).size !== items.length ||
      items.some(item => !/^[a-f0-9]{64}$/.test(item.id) || typeof item.title !== "string" || typeof item.first_seen !== "string" ||
        item.feedback_allowed === false || item.feedback !== null || !unit(item.score) || !unit(item.feedback_score) || !unit(item.novelty_score) ||
        (result.workspace_count ? !unit(item.workspace_score) : item.workspace_score !== null))) {
    throw new Error("Unexpected ranked papers")
  }
  return result
}
