import React from "react"
import { Link } from "react-router-dom"

type SystemHealthPanelProps = {
  isConnected: boolean
  modelCount: number | null
  automationErrorCount: number
  automationDegraded: boolean
  personalizationEnabled: boolean
  hasPersonalization: boolean
  activeBuddyName?: string | null
  onManageBuddy?: () => void
}

type StatusTone = "ok" | "warn" | "error" | "muted"

const toneDotClass: Record<StatusTone, string> = {
  ok: "bg-success",
  warn: "bg-warn",
  error: "bg-danger",
  muted: "bg-border"
}

export function SystemHealthPanel({
  isConnected,
  modelCount,
  automationErrorCount,
  automationDegraded,
  personalizationEnabled,
  hasPersonalization,
  activeBuddyName,
  onManageBuddy
}: SystemHealthPanelProps) {
  const rows: Array<{
    id: string
    label: string
    value: string
    tone: StatusTone
    href?: string
    action?: { label: string; onClick: () => void }
  }> = [
    {
      id: "server",
      label: "Server",
      value: isConnected ? "Connected" : "Disconnected",
      tone: isConnected ? "ok" : "error",
      href: "/settings/tldw"
    },
    {
      id: "models",
      label: "Chat models",
      value:
        modelCount == null
          ? "Checking…"
          : modelCount > 0
            ? `${modelCount} ready`
            : "Setup needed",
      tone: modelCount == null ? "muted" : modelCount > 0 ? "ok" : "warn",
      href: "/settings/model"
    },
    {
      id: "automations",
      label: "Automations",
      value:
        automationErrorCount > 0
          ? `${automationErrorCount} need attention`
          : automationDegraded
            ? "Partial"
            : "Healthy",
      tone:
        automationErrorCount > 0
          ? "error"
          : automationDegraded
            ? "warn"
            : "ok",
      href: "/scheduled-tasks"
    },
    {
      id: "companion-memory",
      label: "Companion Memory",
      value: !hasPersonalization
        ? "Not enabled"
        : personalizationEnabled
          ? "Active"
          : "Off",
      tone: personalizationEnabled ? "ok" : "muted",
      href: "/companion"
    },
    {
      id: "floating-buddy",
      label: "Floating Buddy",
      value: activeBuddyName ? activeBuddyName : "None pinned",
      tone: activeBuddyName ? "ok" : "muted",
      action: onManageBuddy
        ? { label: "Manage", onClick: onManageBuddy }
        : undefined
    }
  ]

  return (
    <section
      className="flex min-w-0 flex-col gap-3 rounded-xl border border-border bg-surface p-4"
      data-testid="home-system-health"
      aria-labelledby="home-system-health-heading"
    >
      <div className="flex items-center justify-between gap-2">
        <h2
          id="home-system-health-heading"
          className="m-0 text-base font-semibold text-text"
        >
          System Health
        </h2>
        <Link
          to="/settings/health"
          className="text-xs font-medium text-primary no-underline hover:underline"
        >
          Diagnostics →
        </Link>
      </div>

      <dl className="m-0 divide-y divide-border rounded-lg border border-border bg-bg px-3">
        {rows.map((row) => (
          <div
            key={row.id}
            data-testid={`system-health-row-${row.id}`}
            className="flex items-center justify-between gap-2 py-2 text-xs"
          >
            <dt className="flex items-center gap-2 text-text-muted">
              <span
                aria-hidden="true"
                className={`size-2 shrink-0 rounded-full ${toneDotClass[row.tone]}`}
              />
              <span>{row.label}</span>
            </dt>
            <dd className="m-0 flex items-center gap-2 font-medium text-text">
              {row.href ? (
                <Link
                  to={row.href}
                  className="text-text no-underline hover:text-primary hover:underline"
                >
                  {row.value}
                </Link>
              ) : (
                <span>{row.value}</span>
              )}
              {row.action ? (
                <button
                  type="button"
                  onClick={row.action.onClick}
                  className="rounded border border-border bg-surface px-1.5 py-0.5 text-[11px] font-medium text-text-muted hover:bg-surface2 hover:text-text"
                >
                  {row.action.label}
                </button>
              ) : null}
            </dd>
          </div>
        ))}
      </dl>
    </section>
  )
}
