import React from "react"

export interface WatchlistSubView {
  key: string
  label: string
  badge?: React.ReactNode
}

interface WatchlistSubViewsProps {
  label: string
  active: string
  views: WatchlistSubView[]
  onSelect: (key: string) => void
}

/** Switches between the views that share one tab, such as Feeds and Monitors. */
export const WatchlistSubViews: React.FC<WatchlistSubViewsProps> = ({ label, active, views, onSelect }) => (
  <div
    role="group"
    aria-label={label}
    className="mb-4 flex max-w-full flex-nowrap gap-1 overflow-x-auto rounded-lg border border-border bg-surface p-1 sm:inline-flex sm:flex-wrap"
  >
    {views.map((view) => (
      <button
        key={view.key}
        type="button"
        aria-pressed={view.key === active}
        data-testid={`watchlists-sub-view-${view.key}`}
        className={`inline-flex min-h-9 shrink-0 items-center gap-2 whitespace-nowrap rounded-md px-3 text-sm font-medium focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary ${
          view.key === active ? "bg-primary/15 text-text" : "text-text-muted hover:bg-surface2 hover:text-text"
        }`}
        onClick={() => onSelect(view.key)}
      >
        {view.label}
        {view.badge}
      </button>
    ))}
  </div>
)
