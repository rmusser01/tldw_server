import React from "react"
import type { TFunction } from "i18next"
import { useTranslation } from "react-i18next"
import type { FolderHealth, FolderPage, FolderPause, FolderSummary } from "@/types/smart-folders"

/** Pending grouping has no live job. A later publication can still be running over those results. */
export const liveOperation = (health: FolderHealth) =>
  !health.complete && ["dispatching", "queued", "running", "retrying"].includes(health.state)

/** Between correction batches a pending summary may still name the completed job. */
export const updating = (health: FolderHealth) =>
  liveOperation(health) || (!health.complete && health.state === "pending" && !health.reason_code)

export const stoppedReason = (t: TFunction, reason?: string | null) => {
  if (reason === "folder_permission_required") return t("watchlists:folders.permission", "Awaiting permission")
  if (reason === "folder_provider_unavailable") return t("watchlists:folders.provider", "Provider unavailable")
  if (reason === "evaluation_pending") return t("watchlists:folders.evaluationPending", "Evaluation incomplete")
  if (reason === "grouping_incomplete") return t("watchlists:semantic.partial", "Partial grouping")
  return t("watchlists:folders.stopped", "Update stopped")
}

export const badge = (
  t: TFunction, { health, unread }: Pick<FolderSummary, "health" | "unread">, pause: FolderPause
): string => {
  const labels = []
  if (pause === "filing") labels.push(t("watchlists:filing.paused", "Filing paused"))
  if (pause === "processing" || health.state === "paused") {
    labels.push(t("watchlists:filing.processingPaused", "Processing paused"))
  } else if (!health.complete) {
    labels.push(updating(health) ? t("watchlists:folders.updating", "Updating") : stoppedReason(t, health.reason_code))
  }
  if (health.complete && (unread > 0 || !labels.length)) {
    labels.push(t("watchlists:items.unreadCount", "{{count}} unread", { count: unread }))
  } else if (unread > 0) {
    return t("watchlists:folders.partial", "{{status}} · {{count}} unread so far", { status: labels.join(" · "), count: unread })
  }
  return labels.join(" · ")
}

export const FolderHealthDetails = ({ folder, page, progress }: {
  folder: FolderSummary; page?: FolderPage; progress: FolderHealth
}) => {
  const { t } = useTranslation("watchlists")
  const articles = page?.unread_articles ?? folder.unread_articles
  const reason = progress.reason_code
  const stopped = !progress.complete && !updating(progress) && progress.state !== "paused"
  const incomplete = page?.grouping_incomplete || folder.grouping_incomplete
  const manual = page?.manual_exact_groups ?? folder.manual_exact_groups
  return <div role="status" aria-live="polite" aria-atomic="true" className="space-y-1 break-words text-sm tabular-nums">
    <p>
      {badge(t, { health: progress, unread: page?.unread ?? folder.unread }, folder.pause)}
      {!progress.complete && progress.total > 0 && " · " + t("watchlists:folders.processed", "{{done}} of {{total}} checked", {
        done: progress.processed, total: progress.total
      })}
      {folder.grouping === "similar" && (articles > 0 || (progress.complete && folder.pause === "none")) &&
        " · " + t("watchlists:semantic.articles", "{{count}} unread articles", { count: articles })}
    </p>
    {progress.last_success_at && <p className="text-xs text-text-muted">
      {!progress.complete && t("watchlists:folders.stale", "Previous results") + " · "}
      {t("watchlists:folders.lastSuccess", "Last successful update {{when}}", {
        when: new Date(progress.last_success_at).toLocaleString()
      })}
    </p>}
    {stopped && reason === "folder_permission_required" &&
      <p>{t("watchlists:semantic.permission", "Edit this folder to renew remote permission.")}</p>}
    {stopped && reason === "folder_provider_unavailable" &&
      <p>{t("watchlists:semantic.pending", "Some matches are pending. Check the provider and retry.")}</p>}
    {manual > 0 && <p>{t("watchlists:semantic.manual", "Manually included articles keep exact grouping.")}</p>}
    {incomplete && <p>
      {t("watchlists:semantic.incomplete", "Similarity grouping is incomplete. Exact groups remain available.")}
      {stopped && " " + t("watchlists:semantic.rebuild", "Rebuild to try grouping again.")}
    </p>}
  </div>
}
