import { Link } from "react-router-dom"
import { useTranslation } from "react-i18next"

import type { CompanionHomeItem } from "@/services/companion-home"
import { formatRelativeHomeTimestamp } from "../utils/time"

export type CompanionHomeCardState = {
  label: string
  description: string
  canRetry?: boolean
}

type CompanionHomeCardShellProps = {
  title: string
  items: CompanionHomeItem[]
  emptyLabel: string
  emptyDescription: string
  state?: CompanionHomeCardState
  maxItems?: number
  viewAllHref?: string
  viewAllLabel?: string
  onRetry?: () => void
}

export function CompanionHomeCardShell({
  title,
  items,
  emptyLabel,
  emptyDescription,
  state,
  maxItems = 4,
  viewAllHref,
  viewAllLabel,
  onRetry
}: CompanionHomeCardShellProps) {
  const { t } = useTranslation(["option", "common"])
  const visibleItems = items.slice(0, maxItems)
  const hasMore = items.length > visibleItems.length
  const subtitle =
    items.length > 0
      ? t("option:companionHome.itemCount", {
          count: items.length,
          defaultValue: `${items.length} item${items.length === 1 ? "" : "s"}`
        })
      : state?.label ??
        t("option:companionHome.nothingUrgent", {
          defaultValue: "Nothing urgent right now."
        })

  return (
    <section className="flex min-w-0 flex-col rounded-xl border border-border bg-surface p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h2 className="text-base font-semibold text-text">{title}</h2>
          <p className="mt-0.5 text-xs text-text-muted">{subtitle}</p>
        </div>
        <span className="shrink-0 rounded-full border border-border bg-surface2 px-2.5 py-0.5 text-xs font-semibold tabular-nums text-text-muted">
          {state && items.length === 0 ? "—" : items.length}
        </span>
      </div>

      {visibleItems.length > 0 ? (
        <ul className="mt-3 space-y-2">
          {visibleItems.map((item) => {
            const ts = formatRelativeHomeTimestamp(item.updatedAt)
            const content = (
              <>
                <div className="flex min-w-0 items-start justify-between gap-3">
                  <div className="min-w-0 flex-1 break-words [overflow-wrap:anywhere] line-clamp-2 text-sm font-medium text-text">
                    {item.title}
                  </div>
                  <time
                    dateTime={ts.dateTime}
                    title={ts.title}
                    className="shrink-0 whitespace-nowrap text-xs text-text-subtle"
                  >
                    {ts.label}
                  </time>
                </div>
                <p className="mt-1 break-words [overflow-wrap:anywhere] line-clamp-2 text-xs leading-5 text-text-muted">
                  {item.summary}
                </p>
              </>
            )

            return (
              <li
                key={item.id}
                className="overflow-hidden rounded-lg border border-border/80 bg-bg/60 p-3 transition-colors hover:border-border-strong"
              >
                {item.href ? (
                  <Link
                    className="block min-w-0 rounded-md text-inherit no-underline focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    to={item.href}
                  >
                    {content}
                  </Link>
                ) : (
                  content
                )}
              </li>
            )
          })}
        </ul>
      ) : (
        <div className="mt-3 rounded-lg border border-dashed border-border bg-bg/50 p-4">
          <div className="text-sm font-medium text-text">
            {state?.label ?? emptyLabel}
          </div>
          <p className="mt-1 text-xs leading-5 text-text-muted">
            {state?.description ?? emptyDescription}
          </p>
          {state?.canRetry && onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="mt-3 inline-flex items-center rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {t("common:retry", { defaultValue: "Retry" })}
            </button>
          ) : null}
        </div>
      )}

      {viewAllHref && (hasMore || items.length > 0) ? (
        <div className="mt-3 border-t border-border/70 pt-2.5">
          <Link
            to={viewAllHref}
            className="inline-flex items-center text-xs font-medium text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {hasMore
              ? t("option:companionHome.viewAllCount", {
                  count: items.length,
                  label: viewAllLabel || title,
                  defaultValue: `View all ${items.length} in ${viewAllLabel || title}`
                })
              : t("option:companionHome.openSection", {
                  label: viewAllLabel || title,
                  defaultValue: `Open ${viewAllLabel || title}`
                })}
          </Link>
        </div>
      ) : null}
    </section>
  )
}
