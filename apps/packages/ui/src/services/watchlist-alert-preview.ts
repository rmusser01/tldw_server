import { bgRequest } from "@/services/background-proxy"
import type { WatchlistContentAlertRuleCreate } from "@/types/watchlists"

export interface ContentAlertPreview {
  checked: number
  eligible: number
  matched: number
  examples: Array<{ item_id: number; title: string | null; snippet: string }>
}

export const previewContentAlertRule = (watchlistId: number, rule: WatchlistContentAlertRuleCreate) =>
  bgRequest<ContentAlertPreview>({
    path: `/api/v1/watchlists/${watchlistId}/content-alert-rules/preview`,
    method: "POST",
    body: rule
  })
