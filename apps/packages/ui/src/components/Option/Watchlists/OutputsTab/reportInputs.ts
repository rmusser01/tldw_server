import { fetchScrapedItems } from "@/services/watchlists"
import type { ScrapedItem, WatchlistOutput, WatchlistOutputEvidenceResponse } from "@/types/watchlists"

export const reportsOnly = {
  deliveries: { email: { enabled: false }, chatbook: { enabled: false } },
  generate_audio: false,
  generate_tts: false
} as const

export class ReportInputsChanged extends Error {}

/** Resolve both the selection and exclusion trail from the same complete run. */
export async function loadReportInputs(
  runId: number,
  watchlistId?: number,
  selection?: number[],
  signal?: AbortSignal
) {
  const items = new Map<number, ScrapedItem>()
  let total: number | undefined
  for (let page = 1; ; page++) {
    signal?.throwIfAborted()
    const result = await fetchScrapedItems({
      watchlist_id: watchlistId, run_id: runId, include_alert_summary: true, page, size: 200
    }, signal)
    total ??= result.total
    if (!Number.isSafeInteger(total) || total !== result.total || (result.page != null && result.page !== page)) {
      throw new ReportInputsChanged()
    }
    for (const item of result.items) {
      if (item.run_id !== runId || !Number.isSafeInteger(item.id) || item.id <= 0 || items.has(item.id)) {
        throw new ReportInputsChanged()
      }
      items.set(item.id, item)
    }
    if (items.size === total && !result.has_more) break
    if (items.size >= total || result.has_more === false || !result.items.length) throw new ReportInputsChanged()
  }

  const included = selection
    ? selection.map(id => {
        const item = items.get(id)
        if (!item) throw new ReportInputsChanged()
        return item
      })
    : Array.from(items.values()).filter(item => item.queued_for_briefing)
  if (new Set(included.map(item => item.id)).size !== included.length) throw new ReportInputsChanged()
  return { included, excluded: items.size - included.length }
}

export function originalReportInputs(output: WatchlistOutput | null, evidence?: WatchlistOutputEvidenceResponse) {
  const snapshot = evidence?.snapshot
  if (!output || !snapshot || !evidence.immutable_snapshot || evidence.output_id !== output.id ||
      (snapshot.output_id != null && snapshot.output_id !== output.id) ||
      snapshot.run_id !== output.run_id || snapshot.job_id !== output.job_id ||
      !Array.isArray(snapshot.included_items) || !snapshot.included_count ||
      snapshot.included_count !== snapshot.included_items.length) return null
  const ids = snapshot.included_items.map(item => item.id)
  if (ids.some(id => !Number.isSafeInteger(id) || id <= 0) || new Set(ids).size !== ids.length) return null
  const original = { item_ids: ids, report_preset: snapshot.preset, format: output.format }
  if (snapshot.included_items.every(item => item.run_id == null || item.run_id === output.run_id)) return original
  if (!snapshot.watchlist_id || !snapshot.included_items.every(item => item.run_id && item.job_id) ||
      !snapshot.included_items.some(item => item.run_id === output.run_id && item.job_id === output.job_id)) return null
  return { ...original, selection_watchlist_id: snapshot.watchlist_id, include_excluded_items: false }
}

export function reportFailure(error: unknown) {
  const detail = error as { detail?: unknown, message?: unknown, data?: { detail?: unknown }, details?: { detail?: unknown } }
  const code = String(detail?.detail ?? detail?.data?.detail ?? detail?.details?.detail ?? detail?.message ?? error)
  if (/template_(version_)?not_found|invalid_template_name|template_version_not_supported/i.test(code)) return "template"
  if (error instanceof ReportInputsChanged || /items_not_found|items_must_belong_to_run|invalid_report_selection/i.test(code)) return "inputs"
  return "unknown"
}
