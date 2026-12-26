import type { WorkspaceSource, WorkspaceSourceStatusDetails } from "@/types/workspace"

export const hasWorkspaceSourceWork = (details: WorkspaceSourceStatusDetails): boolean => {
  const activity = details.vectorIndex?.activity
  if (activity === "queued" || activity === "processing" || activity === "verifying") return true
  const job = details.job?.status?.trim().toLowerCase()
  return !details.stale && (job === "queued" || job === "processing" || job === "running" || job === "retrying")
}

export const isWorkspaceSourceActive = (source: WorkspaceSource): boolean => {
  const details = source.statusDetails
  if (details && hasWorkspaceSourceWork(details)) return true
  // Only a local upload can be active without a confirmed job or vector phase.
  return source.status === "processing" && !details?.vectorIndex && !details?.stale &&
    !details?.lifecycleState && !details?.job && !details?.statusReason &&
    details?.sourceOfTruth !== "workspace-status-projection"
}

const BLOCKED_VECTOR_REASONS = [
  "vector_worker_unavailable", "vector_queue_paused", "vector_route_unavailable"
]

/** Index work that waits on the server: queued, or started but without a worker, queue or route. */
export const isWorkspaceSourceIndexDelayed = ({ statusDetails }: WorkspaceSource): boolean => {
  const { activity, reason } = statusDetails?.vectorIndex ?? {}
  if (activity !== "queued" && activity !== "processing" && activity !== "verifying") return false
  if (BLOCKED_VECTOR_REASONS.includes(reason ?? "")) return true
  const job = statusDetails?.job?.status?.trim().toLowerCase()
  return activity === "queued" && job !== "processing" && job !== "running"
}

export const isWorkspaceSourcePartiallyQueryable = (
  source: WorkspaceSource
): boolean => {
  const readiness = source.readiness
  return (
    source.status !== "error" &&
    source.statusDetails?.lifecycleState === "partially_queryable" &&
    Boolean(readiness?.text_extracted) &&
    Boolean(readiness?.fts_ready) &&
    Boolean(readiness?.tool_accessible)
  )
}

export const isWorkspaceSourceSelectable = (
  source: WorkspaceSource
): boolean =>
  source.statusDetails?.lifecycleState === "partially_queryable"
    ? isWorkspaceSourcePartiallyQueryable(source)
    : (source.status || "ready") === "ready"
