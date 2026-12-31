import React from "react"
import { Button, Checkbox } from "antd"
import { CheckCircle2, ChevronDown, ChevronUp } from "lucide-react"
import type { TFunction } from "i18next"
import { Badge, type BadgeVariant } from "@/components/ui/primitives"
import { canUseReader } from "../shared/ReaderActions"
import type {
  ScrapedItem,
  ScrapedItemAlertSummary,
  WatchlistContentAlertSeverity
} from "@/types/watchlists"

export interface ItemsListRowProps {
  item: ScrapedItem
  rowId: string
  selected: boolean
  checked: boolean
  isStoryMember: boolean
  storyFeeds?: number
  storyMembers?: ScrapedItem[]
  isStoryCollapsed: boolean
  sourceLabel: string
  description?: string
  imageUrl?: string
  timestampLabel: string
  descriptionRows: number
  alertSeverity: WatchlistContentAlertSeverity | null
  alertSummaryLabel: string | null
  severityBadgeVariant: (severity: WatchlistContentAlertSeverity | null) => BadgeVariant
  onToggleStoryCollapsed: (itemId: number) => void
  onMarkStoryRead: (members: ScrapedItem[]) => void
  onToggleSelected: (itemId: number, checked: boolean) => void
  onOpenItem: (itemId: number) => void
  t: TFunction<["watchlists", "common"]>
}

const ItemsListRowInner: React.FC<ItemsListRowProps> = ({
  item,
  rowId,
  selected,
  checked,
  isStoryMember,
  storyFeeds,
  storyMembers,
  isStoryCollapsed,
  sourceLabel,
  description,
  imageUrl,
  timestampLabel,
  descriptionRows,
  alertSeverity,
  alertSummaryLabel,
  severityBadgeVariant,
  onToggleStoryCollapsed,
  onMarkStoryRead,
  onToggleSelected,
  onOpenItem,
  t
}) => {
  const rowTitle = item.title || t("watchlists:items.untitled", "Untitled item")
  const noSummary = t("watchlists:items.noSummary", "No summary available")
  const available = canUseReader(item)
  const readStateLabel = item.is_read
    ? t("watchlists:reader.readState", "Read")
    : t("watchlists:items.rowStatusUnread", "Unread")
  const reviewStateLabel = item.reviewed
    ? t("watchlists:reader.reviewedState", "Reviewed")
    : t("watchlists:reader.needsReview", "Needs review")
  const attribution = item.automatic_filings?.map((row) =>
    t("watchlists:filing.attribution", "Automatically filed · {{folder}}", { folder: row.folder_name })
  ).join(", ")
  const stateLabel = available
    ? [readStateLabel, reviewStateLabel, attribution].filter(Boolean).join(", ")
    : t("watchlists:reader.unavailableState", "Reading unavailable")
  const rowAriaLabel = t(
    "watchlists:accessibilityHardening.item.open",
    "Open update: {{title}}",
    { title: rowTitle }
  )
  const rowDescription = t(
    "watchlists:accessibilityHardening.item.description",
    "{{state}}. Source: {{source}}.",
    {
      source: sourceLabel,
      state: stateLabel
    }
  )
  const rowDescriptionId = `watchlists-item-row-description-${item.id}`
  const alertSummary: ScrapedItemAlertSummary | null | undefined = item.alert_summary
  const storyReadable = storyMembers?.some(canUseReader)

  return (
    <>
      {storyFeeds !== undefined && storyMembers && (
        <div
          className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface2/60 px-2.5 py-1.5 text-xs"
          data-testid={`watchlists-story-header-${item.id}`}
        >
          <button
            type="button"
            className="inline-flex items-center gap-1.5 font-semibold text-text-muted hover:text-text"
            aria-expanded={!isStoryCollapsed}
            onClick={() => onToggleStoryCollapsed(item.id)}
            data-testid={`watchlists-story-toggle-${item.id}`}
          >
            {isStoryCollapsed ? (
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>
              {t("watchlists:items.stories.heading", "Same story in {{count}} feeds", {
                count: storyFeeds
              })}
            </span>
            <Badge variant="secondary" size="sm">
              {t("watchlists:items.stories.articleCount", "{{count}} articles", {
                count: storyMembers.length
              })}
            </Badge>
          </button>
          {storyReadable && (
            <Button
              size="small"
              type="link"
              onClick={() => onMarkStoryRead(storyMembers)}
              data-testid={`watchlists-story-mark-read-${item.id}`}
            >
              {t("watchlists:items.stories.markStoryRead", "Mark story read")}
            </Button>
          )}
        </div>
      )}
      <div
        id={rowId}
        data-testid={`watchlists-item-row-${item.id}`}
        className={`flex w-full items-start gap-3 rounded-xl border px-3 py-3 text-left transition-colors ${
          isStoryMember ? "border-s border-s-border ps-4 " : ""
        }${
          selected
            ? "border-primary bg-primary/15"
            : "border-transparent hover:border-border hover:bg-surface2"
        }`}
      >
        <div className="pt-0.5">
          <Checkbox
            checked={checked}
            aria-label={t(
              "watchlists:accessibilityHardening.item.select",
              "Select update: {{title}}",
              { title: rowTitle }
            )}
            onChange={(event) => onToggleSelected(item.id, event.target.checked)}
            data-testid={`watchlists-item-select-${item.id}`}
          />
        </div>

        <div className="min-w-0 flex-1">
          <button
            type="button"
            aria-label={rowAriaLabel}
            aria-describedby={rowDescriptionId}
            aria-pressed={selected}
            className="flex w-full items-start gap-3 rounded-lg text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
            onClick={() => onOpenItem(item.id)}
          >
            <div className="mt-1.5 shrink-0" aria-hidden="true">
              {!available ? null : item.is_read ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-text-subtle/70" />
              ) : (
                <span className="block h-2.5 w-2.5 rounded-full bg-primary" />
              )}
            </div>

            {imageUrl ? (
              <img
                src={imageUrl}
                alt={item.title || t("watchlists:items.articleImageAlt", "Article image")}
                loading="lazy"
                decoding="async"
                className="h-12 w-12 shrink-0 rounded-md object-cover"
              />
            ) : (
              <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-md bg-surface2 text-sm font-semibold uppercase text-text-subtle">
                {sourceLabel.charAt(0) || "?"}
              </div>
            )}

            <div className="min-w-0 flex-1 space-y-1">
              <span id={rowDescriptionId} className="sr-only">
                {rowDescription}
              </span>
              <div className="flex items-start justify-between gap-2">
                <h3
                  className={`line-clamp-2 text-base ${
                    !available || item.is_read
                      ? "font-normal text-text-muted"
                      : "font-semibold text-text"
                  }`}
                >
                  {rowTitle}
                </h3>
                <div className="flex shrink-0 flex-col items-end gap-1">
                  <span
                    className="text-xs font-medium text-text-muted"
                    data-testid={`watchlists-item-row-review-state-${item.id}`}
                  >
                    {available ? `${readStateLabel} · ${reviewStateLabel}` : stateLabel}
                  </span>
                  <span className="text-xs font-medium text-text-subtle">
                    {timestampLabel}
                  </span>
                </div>
              </div>
              <p
                className="line-clamp-2 break-words text-sm text-text-muted"
                style={{ WebkitLineClamp: descriptionRows }}
              >
                {description || noSummary}
              </p>
              {attribution && <p className="text-xs text-text-muted">{attribution}</p>}
              {alertSummaryLabel && (
                <div
                  className="flex flex-wrap items-center gap-1.5 text-xs text-text-subtle"
                  data-testid={`watchlists-item-row-alert-summary-${item.id}`}
                >
                  <Badge variant={severityBadgeVariant(alertSeverity)} size="sm">
                    {alertSummaryLabel}
                  </Badge>
                  {alertSummary?.latest_matched_text && (
                    <span className="line-clamp-1">
                      {alertSummary.latest_matched_text}
                    </span>
                  )}
                </div>
              )}
              <p className="truncate text-xs font-medium text-text-subtle">
                {sourceLabel}
              </p>
            </div>
          </button>
        </div>
      </div>
    </>
  )
}

export const ItemsListRow = React.memo(ItemsListRowInner)
