import { bgRequest } from "@/services/background-proxy"
import type { RadarMonitor, RadarMonitors, RadarPreview, RadarSearch, RadarSpec } from "@/types/research-radar"

const monitors = "/api/v1/watchlists/academic/monitors"

type Page = RadarMonitors & { pagination: { next_offset: number | null } }

/** A disabled or older server has no Radar surface. Never probe with a write. */
export async function fetchRadarMonitors(signal: AbortSignal): Promise<RadarMonitors | null> {
  const items: RadarMonitor[] = []
  let offset = 0
  try {
    for (;;) {
      const page = await bgRequest<Page>({
        path: `${monitors}?limit=100&offset=${offset}`,
        method: "GET",
        expectedStatuses: [400, 403, 404, 405],
        abortSignal: signal
      })
      if (!page?.settings || !Array.isArray(page.items)) return null
      items.push(...page.items)
      const next = page.pagination.next_offset
      if (next == null) return { items, settings: page.settings }
      if (!Number.isSafeInteger(next) || next <= offset) throw new Error("Invalid monitor pagination")
      offset = next
    }
  } catch (error) {
    if ([403, 404, 405].includes(Number((error as { status?: number })?.status))) return null
    throw error
  }
}

/** The server asks each provider in turn, with its own time limit. Outlast them to show partial coverage. */
export const PREVIEW_TIMEOUT_MS = 60000

export const previewRadarSearch = (body: RadarSearch, signal: AbortSignal) =>
  bgRequest<RadarPreview>({
    path: "/api/v1/watchlists/academic/preview",
    method: "POST",
    body,
    abortSignal: signal,
    timeoutMs: PREVIEW_TIMEOUT_MS
  })

type Confirmation = RadarSpec & { identity_token?: string }
type Edit = Omit<Confirmation, "watchlist_id"> | { paused: boolean } | { restore: true }

export const createRadarMonitor = (body: Confirmation, key: string) =>
  bgRequest<RadarMonitor>({ path: monitors, method: "POST", body: { ...body, confirmation_key: key } })

export const patchRadarMonitor = (monitor: RadarMonitor, changes: Edit) =>
  bgRequest<RadarMonitor>({
    path: `${monitors}/${encodeURIComponent(monitor.id)}`,
    method: "PATCH",
    body: { ...changes, revision: monitor.revision }
  })

export const deleteRadarMonitor = (monitor: RadarMonitor) =>
  bgRequest<RadarMonitor>({
    path: `${monitors}/${encodeURIComponent(monitor.id)}?revision=${monitor.revision}`,
    method: "DELETE"
  })

export const purgeRadarMonitor = (monitor: RadarMonitor) =>
  bgRequest<{ id: string; purged: boolean }>({
    path: `${monitors}/${encodeURIComponent(monitor.id)}/purge`,
    method: "POST",
    body: { revision: monitor.revision, confirm: true }
  })

export const checkRadarMonitor = (monitor: RadarMonitor, key: string) =>
  bgRequest<{ id: number; status: string }>({
    path: `/api/v1/watchlists/jobs/${monitor.job_id}/run`,
    method: "POST",
    headers: { "Idempotency-Key": key },
    timeoutMs: 600000
  })
