import React from "react"
import { useTranslation } from "react-i18next"

export const storedExpiry = (metadata?: Record<string, unknown> | null) => {
  const value = metadata?.alert_expires_at
  return typeof value === "string" && Number.isFinite(Date.parse(value)) ? new Date(value) : null
}

const localTime = (value: Date) => value.toLocaleString(undefined, {
  dateStyle: "medium", timeStyle: "long"
})

export const RuleExpiry = ({ value, expired }: { value: Date; expired: boolean }) => {
  const { t } = useTranslation("watchlists")
  const time = localTime(value)
  return (
    <time dateTime={value.toISOString()} className="text-sm font-medium">
      {expired
        ? t("alerts.expired", "Expired · {{time}}", { time })
        : t("alerts.expires", "Expires · {{time}}", { time })}
    </time>
  )
}

export const ExpiryInput = ({ value, onChange }: { value: string; onChange: (value: string) => void }) => {
  const { t } = useTranslation("watchlists")
  const label = t("alerts.stopMatching", "Stop matching (UTC)")
  const date = new Date(value + "Z")
  return (
    <div className="mt-3 flex flex-wrap items-center gap-2 text-sm">
      <label htmlFor="alert-expiry">{label}</label>
      <input id="alert-expiry" type="datetime-local" aria-describedby="alert-expiry-help"
        className="min-w-0 max-w-full rounded border border-border bg-surface p-2 text-text"
        value={value} onChange={event => onChange(event.currentTarget.value)} />
      <span id="alert-expiry-help">
        {Number.isFinite(date.getTime()) && (
          <time dateTime={date.toISOString()}>{localTime(date)}</time>
        )}
        {" "}{t("alerts.stopHint", "Leave blank for no end date. Expiry stops both inbox matches and notifications.")}
      </span>
    </div>
  )
}

export const NotificationOutcome = ({ value }: { value: unknown }) => {
  const { t } = useTranslation("watchlists")
  const entry = value && typeof value === "object" ? value as Record<string, unknown> : null
  const labels: Record<string, string> = {
    logged: t("alerts.notifier.logged", "Logged locally"),
    failed: t("alerts.notifier.failed", "Local logging failed"),
    skipped: t("alerts.notifier.skipped", "Skipped by severity threshold"),
    batched: t("alerts.notifier.batched", "Queued for digest"),
    error: t("alerts.notifier.error", "Notification service error"),
    snoozed: t("alerts.notifier.snoozed", "Snoozed at match time")
  }
  const status = entry?.outcome
  const label = typeof status === "string" && Object.hasOwn(labels, status)
    ? labels[status] : t("alerts.notifier.unknown", "Outcome unknown")
  const time = entry?.recorded_at
  return (
    <p className="text-sm text-text-muted">
      {t("alerts.notifier.label", "Notification")} · <strong>{label}</strong>
      {typeof time === "string" && Number.isFinite(Date.parse(time)) && (
        <> · <time dateTime={time}>{localTime(new Date(time))}</time></>
      )}
    </p>
  )
}
