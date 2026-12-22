import React, { useMemo, useState } from "react"
import { Button, Drawer } from "antd"
import { Menu } from "lucide-react"
import { Badge, type BadgeVariant } from "@/components/ui/primitives/Badge"
import type { WatchlistTab } from "@/types/watchlists"
import { useRestoreFocusOnClose } from "./focus-management"

export interface WatchlistsMobileNavigationItem {
  key: WatchlistTab
  label: string
  description?: string
  count?: number
  badgeVariant?: BadgeVariant
}

export interface WatchlistsMobileNavigationGroup {
  key: string
  label: string
  items: WatchlistsMobileNavigationItem[]
}

interface WatchlistsMobileNavigationProps {
  activeKey: WatchlistTab
  attentionCount?: number
  fallbackLabel: string
  groups: WatchlistsMobileNavigationGroup[]
  navigationLabel: string
  onNavigate: (tab: WatchlistTab) => void
  title: string
}

export const WatchlistsMobileNavigation: React.FC<WatchlistsMobileNavigationProps> = ({
  activeKey,
  attentionCount = 0,
  fallbackLabel,
  groups,
  navigationLabel,
  onNavigate,
  title
}) => {
  const [open, setOpen] = useState(false)
  useRestoreFocusOnClose(open)
  const activeItem = useMemo(
    () => groups.flatMap((group) => group.items).find((item) => item.key === activeKey),
    [activeKey, groups]
  )

  const handleNavigate = (tab: WatchlistTab) => {
    onNavigate(tab)
    setOpen(false)
  }

  return (
    <div className="mb-4">
      <Button
        block
        className="min-h-11"
        icon={<Menu className="h-4 w-4" aria-hidden />}
        onClick={() => setOpen(true)}
        aria-haspopup="dialog"
        aria-expanded={open}
        data-testid="watchlists-constrained-nav-trigger"
      >
        <span className="inline-flex items-center gap-2">
          <span>{activeItem?.label || fallbackLabel}</span>
          {attentionCount > 0 && (
            <Badge
              variant="warning"
              size="sm"
              data-testid="watchlists-constrained-nav-attention-badge"
            >
              {attentionCount > 99 ? "99+" : attentionCount}
            </Badge>
          )}
        </span>
      </Button>
      <Drawer
        rootClassName="watchlists-portal"
        title={title}
        open={open}
        onClose={() => setOpen(false)}
        destroyOnHidden
        placement="bottom"
        size="min(86dvh, 680px)"
        data-testid="watchlists-constrained-nav-drawer"
      >
        <nav
          className="space-y-5"
          aria-label={navigationLabel}
        >
          {groups.map((group) => (
            <section key={group.key} className="space-y-2">
              <h2 className="m-0 text-xs font-semibold uppercase tracking-wide text-text-subtle">
                {group.label}
              </h2>
              <div className="space-y-2">
                {group.items.map((item) => {
                  const selected = item.key === activeKey
                  const hasCount = typeof item.count === "number" && item.count > 0
                  const badgeVariant: BadgeVariant =
                    item.badgeVariant || (item.key === "runs" || item.key === "sources" ? "danger" : "warning")
                  const accessibleLabel = [
                    item.label,
                    hasCount ? `${item.count}` : null,
                    item.description
                  ]
                    .filter(Boolean)
                    .join(" — ")
                  return (
                    <button
                      key={item.key}
                      type="button"
                      className={`flex min-h-11 w-full items-start justify-between gap-3 rounded-lg border px-3 py-2.5 text-left transition-colors ${
                        selected
                          ? "border-primary bg-primary/10 text-text"
                          : "border-border bg-surface text-text-muted hover:bg-surface2 hover:text-text"
                      }`}
                      aria-label={accessibleLabel}
                      aria-current={selected ? "page" : undefined}
                      onClick={() => handleNavigate(item.key)}
                    >
                      <span className="min-w-0">
                        <span className="block font-medium text-text">{item.label}</span>
                        {item.description ? (
                          <span className={`mt-0.5 block text-xs ${selected ? "text-text" : "text-text-subtle"}`}>
                            {item.description}
                          </span>
                        ) : null}
                      </span>
                      {hasCount ? (
                        <Badge variant={badgeVariant} className="shrink-0">
                          {item.count}
                        </Badge>
                      ) : null}
                    </button>
                  )
                })}
              </div>
            </section>
          ))}
        </nav>
      </Drawer>
    </div>
  )
}
