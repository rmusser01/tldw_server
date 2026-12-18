import React from "react"
import { RotateCcw, X } from "lucide-react"

import {
  moveCompanionHomeCard,
  setCompanionHomeCardVisibility
} from "@/store/companion-home-layout"

export type CustomizableHomeCard = {
  id: string
  title: string
  kind: "system" | "core"
  fixed: boolean
  visible: boolean
}

type CustomizeHomeDrawerProps<T extends CustomizableHomeCard> = {
  open: boolean
  layout: T[]
  onClose: () => void
  onLayoutChange: (nextLayout: T[]) => void
  onResetToDefault?: () => void
}

const FOCUSABLE_SELECTOR = [
  "button:not([disabled]):not([tabindex='-1'])",
  "[href]:not([tabindex='-1'])",
  "input:not([disabled]):not([tabindex='-1'])",
  "select:not([disabled]):not([tabindex='-1'])",
  "textarea:not([disabled]):not([tabindex='-1'])",
  "[tabindex]:not([tabindex='-1'])"
].join(",")

const getFocusableElements = (container: HTMLElement): HTMLElement[] =>
  Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
    (element) =>
      !element.hasAttribute("disabled") &&
      element.getAttribute("aria-hidden") !== "true"
  )

export function CustomizeHomeDrawer<T extends CustomizableHomeCard>({
  open,
  layout,
  onClose,
  onLayoutChange,
  onResetToDefault
}: CustomizeHomeDrawerProps<T>) {
  const drawerRef = React.useRef<HTMLDivElement | null>(null)

  React.useEffect(() => {
    if (!open) {
      return
    }

    const container = drawerRef.current
    if (!container) {
      return
    }

    const previousActiveElement =
      document.activeElement instanceof HTMLElement ? document.activeElement : null
    container.focus()

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        onClose()
        return
      }

      if (event.key !== "Tab") {
        return
      }

      const focusableElements = getFocusableElements(container)
      if (focusableElements.length === 0) {
        event.preventDefault()
        container.focus()
        return
      }

      const first = focusableElements[0]
      const last = focusableElements[focusableElements.length - 1]
      const activeElement =
        document.activeElement instanceof HTMLElement ? document.activeElement : null
      const isOutsideContainer = !activeElement || !container.contains(activeElement)

      if (event.shiftKey) {
        if (isOutsideContainer || activeElement === first || activeElement === container) {
          event.preventDefault()
          last.focus()
        }
        return
      }

      if (isOutsideContainer || activeElement === container) {
        event.preventDefault()
        first.focus()
        return
      }

      if (activeElement === last) {
        event.preventDefault()
        first.focus()
      }
    }

    document.addEventListener("keydown", handleKeyDown)
    return () => {
      document.removeEventListener("keydown", handleKeyDown)
      previousActiveElement?.focus()
    }
  }, [onClose, open])

  if (!open) {
    return null
  }

  return (
    <div
      aria-labelledby="customize-home-drawer-title"
      aria-modal="true"
      className="fixed inset-0 z-50"
      ref={drawerRef}
      role="dialog"
      tabIndex={-1}
    >
      <button
        aria-label="Close customize home"
        className="absolute inset-0 h-full w-full cursor-default bg-black/40"
        onClick={onClose}
        tabIndex={-1}
        type="button"
      />
      <aside className="absolute right-0 top-0 flex h-full w-full max-w-md flex-col border-l border-border bg-surface shadow-xl">
        <div className="flex items-start justify-between gap-3 border-b border-border px-5 py-4">
          <div>
            <h2
              className="m-0 text-base font-semibold text-text"
              id="customize-home-drawer-title"
            >
              Customize Home
            </h2>
            <p className="mb-0 mt-1 text-xs text-text-muted">
              Keep system zones pinned, then hide or reorder the remaining sections.
            </p>
          </div>
          <button
            className="inline-flex items-center gap-1 rounded-md border border-border bg-bg px-2.5 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            onClick={onClose}
            type="button"
          >
            <X className="size-3.5" aria-hidden="true" />
            <span>Close</span>
          </button>
        </div>

        <div className="flex-1 space-y-2.5 overflow-y-auto px-5 py-4">
          {layout.map((card, index) => {
            const previousMovable = layout
              .slice(0, index)
              .some((entry) => !entry.fixed)
            const nextMovable = layout
              .slice(index + 1)
              .some((entry) => !entry.fixed)

            return (
              <div
                key={card.id}
                className="rounded-xl border border-border bg-bg p-3.5"
                data-testid={`companion-home-layout-row-${card.id}`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="text-sm font-semibold text-text">{card.title}</div>
                    <p className="mb-0 mt-0.5 text-xs text-text-muted">
                      {card.fixed
                        ? "Always shown"
                        : card.visible
                          ? "Shown on this surface"
                          : "Hidden on this surface"}
                    </p>
                  </div>
                  <span className="shrink-0 rounded border border-border bg-surface px-2 py-0.5 text-[11px] font-medium text-text-muted">
                    {card.fixed ? "Pinned" : "Optional"}
                  </span>
                </div>

                {!card.fixed ? (
                  <div className="mt-3 flex flex-wrap gap-1.5">
                    <button
                      aria-label={`${card.visible ? "Hide" : "Show"} ${card.title}`}
                      className="rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      onClick={() =>
                        onLayoutChange(
                          setCompanionHomeCardVisibility(layout, card.id, !card.visible)
                        )
                      }
                      type="button"
                    >
                      {card.visible ? "Hide" : "Show"}
                    </button>
                    <button
                      aria-label={`Move ${card.title} up`}
                      className="rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      disabled={!previousMovable}
                      onClick={() =>
                        onLayoutChange(moveCompanionHomeCard(layout, card.id, "up"))
                      }
                      type="button"
                    >
                      Move up
                    </button>
                    <button
                      aria-label={`Move ${card.title} down`}
                      className="rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text transition-colors hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                      disabled={!nextMovable}
                      onClick={() =>
                        onLayoutChange(moveCompanionHomeCard(layout, card.id, "down"))
                      }
                      type="button"
                    >
                      Move down
                    </button>
                  </div>
                ) : null}
              </div>
            )
          })}
        </div>

        {onResetToDefault ? (
          <div className="flex items-center justify-between gap-2 border-t border-border px-5 py-3">
            <button
              type="button"
              onClick={onResetToDefault}
              data-testid="customize-home-reset"
              className="inline-flex items-center gap-1.5 rounded-md border border-border bg-bg px-3 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <RotateCcw className="size-3.5" aria-hidden="true" />
              <span>Reset to default</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-md bg-primaryStrong px-3 py-1.5 text-xs font-medium text-primary-strong-foreground transition-opacity hover:opacity-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              Done
            </button>
          </div>
        ) : null}
      </aside>
    </div>
  )
}
