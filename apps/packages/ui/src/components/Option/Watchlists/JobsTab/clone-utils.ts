import type { WatchlistJob, WatchlistJobCreate } from "@/types/watchlists"

const cloneValue = <T>(value: T): T => {
  if (value == null) return value
  if (typeof structuredClone === "function") {
    return structuredClone(value)
  }
  return JSON.parse(JSON.stringify(value)) as T
}

const cloneOutputPrefs = (job: WatchlistJob) => {
  if (!job.output_prefs) return undefined
  const prefs = cloneValue(job.output_prefs)
  delete prefs.email_recipients
  delete prefs.email_enabled
  if (prefs.delivery_config) {
    delete prefs.delivery_config.email_recipients
    if ("email_enabled" in prefs.delivery_config) prefs.delivery_config.email_enabled = false
    if (prefs.delivery_config.create_chatbook) prefs.delivery_config.create_chatbook = false
  }
  for (const delivery of [prefs.deliveries, prefs.briefing_pipeline?.delivery]) {
    if (delivery?.email) delivery.email = { enabled: false, recipients: [] }
    if (delivery?.chatbook) {
      delivery.chatbook.enabled = false
      if ("conversation_id" in delivery.chatbook) delete delivery.chatbook.conversation_id
    }
  }
  return prefs
}

export const buildClonedWatchlistJobPayload = (
  job: WatchlistJob
): WatchlistJobCreate => ({
  name: `${job.name} copy`,
  description: job.description || undefined,
  watchlist_id: job.watchlist_id ?? undefined,
  scope: cloneValue(job.scope),
  schedule_expr: job.schedule_expr || undefined,
  timezone: job.timezone || undefined,
  active: false,
  max_concurrency: job.max_concurrency ?? undefined,
  per_host_delay_ms: job.per_host_delay_ms ?? undefined,
  retry_policy: job.retry_policy ? cloneValue(job.retry_policy) : undefined,
  output_prefs: cloneOutputPrefs(job),
  job_filters: job.job_filters ? cloneValue(job.job_filters) : undefined
})
