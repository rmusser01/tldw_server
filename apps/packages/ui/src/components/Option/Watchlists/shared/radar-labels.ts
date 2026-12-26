import type { TFunction } from "i18next"
import type { RadarProvider } from "@/types/research-radar"

export const providerNames = { openalex: "OpenAlex", arxiv: "arXiv" }
export const isRadarProvider = (name: string): name is RadarProvider =>
  name === "openalex" || name === "arxiv"

export function radarStatus(status: string, t: TFunction) {
  switch (status) {
    case "seed_unavailable": return t("watchlists:radarCitation.missing", "Original paper unavailable. Restore access before checking for citations.")
    case "disabled": return t("watchlists:radarCitation.disabled", "Checks disabled by the server")
    case "complete": return t("watchlists:radar.complete", "Complete")
    case "more": return t("watchlists:radar.more", "More results available")
    case "catching_up": return t("watchlists:radar.catchingUp", "Catching up")
    case "budget": return t("watchlists:radar.budget", "Run limit reached")
    case "rate_limited": return t("watchlists:radar.limited", "Rate limited")
    case "timeout": return t("watchlists:radar.timeout", "Provider timed out")
    case "ambiguous_identity": return t("watchlists:radar.ambiguous", "Ambiguous identity. Check the ORCID or ISSN.")
    case "unresolved_identity": return t("watchlists:radar.unresolved", "No verified identity. Check the ID or extend the window.")
    case "policy_blocked": return t("watchlists:radar.blocked", "Blocked by server policy")
    case "provider_not_configured":
    case "credentials_missing": return t("watchlists:radar.unconfigured", "Provider not configured")
    case "stalled":
    case "incomplete":
    case "expired":
    case "overflow": return t("watchlists:radar.incomplete", "Incomplete window")
    default: return t("watchlists:radar.failed", "Provider unavailable")
  }
}

export function radarError(error: unknown, t: TFunction) {
  const status = Number((error as { status?: number })?.status)
  switch (status) {
    case 401:
    case 403:
    case 404:
    case 412: return t("watchlists:radar.denied", "Access expired or unavailable. Check your account and Watchlist.")
    case 409: return t("watchlists:radar.conflict", "The monitor or Watchlist changed. Reopen it to review the current revision.")
    case 413: return t("watchlists:radar.full", "Your storage is full. Free some space, then retry.")
    case 422: return t("watchlists:radar.invalid", "Check your filters, time zone and limits, then preview again.")
    case 429: return t("watchlists:radar.busy", "Too many requests. Wait a moment and retry.")
    default: return status >= 500
      ? t("watchlists:radar.serverError", "The server could not complete this. Retry in a moment.")
      : t("watchlists:radar.offline", "Could not reach the server. Check your connection and retry.")
  }
}
