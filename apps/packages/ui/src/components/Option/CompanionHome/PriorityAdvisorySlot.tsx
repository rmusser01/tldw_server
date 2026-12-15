import React from "react"
import { ChevronDown, ChevronUp } from "lucide-react"

export type PriorityAdvisoryItem = {
  id: string
  /** Lower number = higher priority (1 = critical/error, 2 = warning/setup, 3 = info/milestone). */
  priority: number
  node: React.ReactNode
}

type PriorityAdvisorySlotProps = {
  advisories: PriorityAdvisoryItem[]
  testId?: string
}

/**
 * Displays at most one top-priority advisory banner inline, collapsing
 * secondary advisories behind an explicit disclosure toggle so Home never
 * stacks multiple competing full-width banners above the fold.
 */
export function PriorityAdvisorySlot({
  advisories,
  testId = "home-priority-advisory-slot"
}: PriorityAdvisorySlotProps) {
  const [expanded, setExpanded] = React.useState(false)

  const sorted = React.useMemo(
    () => [...advisories].sort((a, b) => a.priority - b.priority),
    [advisories]
  )

  if (sorted.length === 0) return null

  const [primary, ...secondary] = sorted

  return (
    <div className="flex flex-col gap-2" data-testid={testId}>
      <div data-testid={`home-advisory-${primary.id}`}>{primary.node}</div>
      {secondary.length > 0 ? (
        <div className="flex flex-col gap-2">
          <button
            type="button"
            onClick={() => setExpanded((prev) => !prev)}
            aria-expanded={expanded}
            data-testid="home-advisory-more-toggle"
            className="inline-flex w-fit items-center gap-1.5 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium text-text-muted transition-colors hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {expanded ? (
              <>
                <ChevronUp className="size-3.5" aria-hidden="true" />
                <span>Hide additional notices ({secondary.length})</span>
              </>
            ) : (
              <>
                <ChevronDown className="size-3.5" aria-hidden="true" />
                <span>
                  +{secondary.length} more{" "}
                  {secondary.length === 1 ? "notice" : "notices"}
                </span>
              </>
            )}
          </button>
          {expanded ? (
            <div className="flex flex-col gap-2" data-testid="home-advisory-secondary-list">
              {secondary.map((item) => (
                <div key={item.id} data-testid={`home-advisory-${item.id}`}>
                  {item.node}
                </div>
              ))}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
