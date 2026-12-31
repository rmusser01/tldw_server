import React, { useEffect, useLayoutEffect, useRef, useState } from "react"
import { Button, Empty, Tooltip } from "antd"
import {
  AlertTriangle,
  BellPlus,
  BookMarked,
  Check,
  ChevronRight,
  ExternalLink,
  MessageSquare,
  MoreHorizontal,
  NotebookPen,
  RotateCcw,
  Star,
  Trash2
} from "lucide-react"
import type { TFunction } from "i18next"
import { Badge, type BadgeVariant } from "@/components/ui/primitives"
import type { ScrapedItem, WatchlistContentAlertSeverity } from "@/types/watchlists"

export interface ItemsReaderPaneProps {
  articleItem: ScrapedItem
  inDrawer: boolean
  rowId: string
  sourceName: string
  domain: string | null
  formattedDate: string
  statusBadge: { label: string; variant: BadgeVariant } | null
  isStarred: boolean
  isSavedToReadingList: boolean
  isSavedToNotes: boolean
  summaryOnly: boolean
  retryingSource: boolean
  updatingItemId: number | null
  savingToReadingListId: number | null
  savingToNotesId: number | null
  hasAlert: boolean
  alertSeverity: WatchlistContentAlertSeverity | null
  alertSummaryLabel: string
  severityBadgeVariant: (severity: WatchlistContentAlertSeverity | null) => BadgeVariant
  previewImage: string | null
  rawBody: string
  bodyIsHtml: boolean
  sanitizedBodyHtml: string
  onToggleBriefingQueue: (item: ScrapedItem) => void
  onSaveToReadingList: (item: ScrapedItem) => void
  onSaveToNotes: (item: ScrapedItem) => void
  onSeedAlert: (item: ScrapedItem) => void
  onOpenOriginal: () => void
  onChatAboutItem: (item: ScrapedItem) => void
  onToggleReviewed: (item: ScrapedItem) => void
  onDeleteItem?: (item: ScrapedItem) => void
  deletingItemId?: number | null
  onRetrySource: (sourceId: number) => void
  onOpenAlertsTab: () => void
  onJumpMonitor: () => void
  onJumpRun: () => void
  onJumpOutputs: () => void
  t: TFunction<["watchlists", "common"]>
}

export const ItemsReaderPane: React.FC<ItemsReaderPaneProps> = ({
  articleItem,
  inDrawer,
  rowId,
  sourceName,
  domain,
  formattedDate,
  statusBadge,
  isStarred,
  isSavedToReadingList,
  isSavedToNotes,
  summaryOnly,
  retryingSource,
  updatingItemId,
  savingToReadingListId,
  savingToNotesId,
  hasAlert,
  alertSeverity,
  alertSummaryLabel,
  severityBadgeVariant,
  previewImage,
  rawBody,
  bodyIsHtml,
  sanitizedBodyHtml,
  onToggleBriefingQueue,
  onSaveToReadingList,
  onSaveToNotes,
  onSeedAlert,
  onOpenOriginal,
  onChatAboutItem,
  onToggleReviewed,
  onDeleteItem,
  deletingItemId,
  onRetrySource,
  onOpenAlertsTab,
  onJumpMonitor,
  onJumpRun,
  onJumpOutputs,
  t
}) => {
  const [moreActionsOpenForItemId, setMoreActionsOpenForItemId] = useState<number | null>(null)
  const moreActionsOpen = moreActionsOpenForItemId === articleItem.id
  const setMoreActionsOpen = (next: boolean | ((prev: boolean) => boolean)) => {
    setMoreActionsOpenForItemId((prevId) => {
      const prevOpen = prevId === articleItem.id
      const nextOpen = typeof next === "function" ? next(prevOpen) : next
      return nextOpen ? articleItem.id : null
    })
  }
  const articleRef = useRef<HTMLElement | null>(null)
  // The parent (desktop pane or drawer body) scrolls and outlives each item, so
  // a new item would otherwise open at the previous item's scroll position.
  useLayoutEffect(() => {
    const scroller = articleRef.current?.parentElement
    if (scroller) scroller.scrollTop = 0
  }, [articleItem.id])

  const moreActionsContainerRef = useRef<HTMLDivElement | null>(null)
  const moreActionsMenuRef = useRef<HTMLDivElement | null>(null)
  const moreActionsTriggerRef = useRef<HTMLButtonElement | null>(null)

  useEffect(() => {
    if (!moreActionsOpen) return
    const handlePointerDown = (event: MouseEvent) => {
      if (
        moreActionsContainerRef.current &&
        !moreActionsContainerRef.current.contains(event.target as Node)
      ) {
        setMoreActionsOpenForItemId(null)
      }
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault()
        event.stopPropagation()
        setMoreActionsOpenForItemId(null)
        moreActionsTriggerRef.current?.focus()
      }
    }
    document.addEventListener("mousedown", handlePointerDown)
    document.addEventListener("keydown", handleKeyDown)
    return () => {
      document.removeEventListener("mousedown", handlePointerDown)
      document.removeEventListener("keydown", handleKeyDown)
    }
  }, [moreActionsOpen])

  const handleMoreMenuKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(
      moreActionsMenuRef.current?.querySelectorAll<HTMLElement>(
        '[role="menuitem"]:not([disabled])'
      ) ?? []
    )
    if (items.length === 0) return
    const currentIndex = items.indexOf(document.activeElement as HTMLElement)
    if (event.key === "ArrowDown") {
      event.preventDefault()
      items[(currentIndex + 1) % items.length]?.focus()
    } else if (event.key === "ArrowUp") {
      event.preventDefault()
      items[(currentIndex - 1 + items.length) % items.length]?.focus()
    } else if (event.key === "Home") {
      event.preventDefault()
      items[0]?.focus()
    } else if (event.key === "End") {
      event.preventDefault()
      items[items.length - 1]?.focus()
    } else if (event.key === "Tab") {
      setMoreActionsOpen(false)
    }
  }

  return (
  <article
    ref={articleRef}
    className="mx-auto max-w-[68ch] space-y-5"
    data-testid="watchlists-item-reader"
  >
    <header className="space-y-3 border-b border-border pb-4">
      {!inDrawer && (
        <div className="lg:hidden">
          <Button
            size="small"
            onClick={() =>
              document.getElementById(rowId)?.scrollIntoView?.({
                block: "nearest"
              })
            }
          >
            {t("watchlists:items.backToList", "Back to list")}
          </Button>
        </div>
      )}
      <h2 className="text-2xl font-semibold leading-tight text-text">
        {articleItem.title || t("watchlists:items.untitled", "Untitled item")}
      </h2>
      <div className="flex flex-wrap items-center gap-2 text-sm text-text-muted">
        <span className="font-medium text-text">{sourceName}</span>
        {domain && <span>{domain}</span>}
        <span>{formattedDate}</span>
        <Badge variant={articleItem.reviewed ? "secondary" : "primary"} size="sm">
          {articleItem.reviewed
            ? t("watchlists:items.reviewed", "Read")
            : t("watchlists:items.rowStatusUnread", "Unread")}
        </Badge>
        {statusBadge && (
          <Badge
            variant={statusBadge.variant}
            size="sm"
            data-testid="watchlists-item-status-badge"
          >
            {statusBadge.label}
          </Badge>
        )}
        {isStarred && (
          <Badge variant="info" size="sm">
            {t("watchlists:items.queuedTag", "Queued")}
          </Badge>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-1.5" data-testid="watchlists-item-reader-actions">
        <Tooltip
          title={
            articleItem.reviewed
              ? t("watchlists:items.markUnreadHint", "Mark as unread (m)")
              : t("watchlists:items.markReadHint", "Mark as read (m)")
          }
        >
          <Button
            size="small"
            type={articleItem.reviewed ? "default" : "primary"}
            icon={
              articleItem.reviewed ? (
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
              )
            }
            loading={updatingItemId === articleItem.id}
            onClick={() => onToggleReviewed(articleItem)}
          >
            {articleItem.reviewed
              ? t("watchlists:items.markUnreviewed", "Mark as unread")
              : t("watchlists:items.markReviewed", "Mark as read")}
          </Button>
        </Tooltip>
        <Tooltip
          title={
            isStarred
              ? t("watchlists:items.removeFromReportQueueHint", "Remove from report queue (s)")
              : t("watchlists:items.queueForReportHint", "Queue for report (s)")
          }
        >
          <Button
            size="small"
            icon={
              <Star
                className={`h-3.5 w-3.5 ${isStarred ? "fill-current text-warn" : ""}`}
                aria-hidden="true"
              />
            }
            loading={updatingItemId === articleItem.id}
            onClick={() => onToggleBriefingQueue(articleItem)}
            aria-pressed={isStarred}
            data-testid="watchlists-item-include-briefing"
          >
            {isStarred
              ? t("watchlists:items.removeFromReportQueue", "Remove from report queue")
              : t("watchlists:items.queueForReport", "Queue for report")}
          </Button>
        </Tooltip>
        <Tooltip title={t("watchlists:items.chatAbout", "Chat about this article (c)")}>
          <Button
            size="small"
            icon={<MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={() => onChatAboutItem(articleItem)}
            disabled={!articleItem.content && !articleItem.summary && !articleItem.title}
            data-testid="watchlists-item-chat-about"
          >
            {t("watchlists:items.chatAboutButton", "Chat")}
          </Button>
        </Tooltip>
        <div ref={moreActionsContainerRef} className="relative">
          <Button
            ref={moreActionsTriggerRef}
            size="small"
            icon={<MoreHorizontal className="h-3.5 w-3.5" aria-hidden="true" />}
            aria-label={t("watchlists:items.moreActions", "More actions")}
            aria-haspopup="menu"
            aria-expanded={moreActionsOpen}
            data-testid="watchlists-item-more-actions"
            onClick={() => setMoreActionsOpen((open) => !open)}
            onKeyDown={(event) => {
              if (event.key === "ArrowDown") {
                event.preventDefault()
                setMoreActionsOpen(true)
                requestAnimationFrame(() => {
                  moreActionsMenuRef.current
                    ?.querySelector<HTMLElement>('[role="menuitem"]:not([disabled])')
                    ?.focus()
                })
              }
            }}
          >
            {t("watchlists:items.moreActions", "More actions")}
          </Button>
          {moreActionsOpen && (
            <div
              ref={moreActionsMenuRef}
              role="menu"
              aria-label={t("watchlists:items.moreActions", "More actions")}
              onKeyDown={handleMoreMenuKeyDown}
              className="absolute end-0 top-full z-30 mt-1 min-w-52 rounded-lg border border-border bg-surface p-1 shadow-lg"
              data-testid="watchlists-item-more-actions-menu"
            >
              {articleItem.url && (
                <button
                  type="button"
                  role="menuitem"
                  className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-sm text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
                  onClick={() => {
                    setMoreActionsOpen(false)
                    onOpenOriginal()
                  }}
                >
                  <ExternalLink className="h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
                  <span>{t("watchlists:items.openOriginal", "Open Original")}</span>
                </button>
              )}
              <button
                type="button"
                role="menuitem"
                disabled={!articleItem.url || savingToReadingListId === articleItem.id}
                data-testid="watchlists-item-save-reading-list"
                className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-sm text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50 disabled:cursor-not-allowed disabled:opacity-50"
                onClick={() => {
                  setMoreActionsOpen(false)
                  onSaveToReadingList(articleItem)
                }}
              >
                <BookMarked className="h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
                <span>
                  {isSavedToReadingList
                    ? t("watchlists:items.savedToReadingListButton", "Saved")
                    : t("watchlists:items.saveToReadingList", "Save to Reading List")}
                </span>
              </button>
              <button
                type="button"
                role="menuitem"
                disabled={
                  (!articleItem.content && !articleItem.summary && !articleItem.title) ||
                  savingToNotesId === articleItem.id
                }
                data-testid="watchlists-item-save-note"
                className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-sm text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50 disabled:cursor-not-allowed disabled:opacity-50"
                onClick={() => {
                  setMoreActionsOpen(false)
                  onSaveToNotes(articleItem)
                }}
              >
                <NotebookPen className="h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
                <span>
                  {isSavedToNotes
                    ? t("watchlists:items.savedToNotesButton", "Saved to Notes")
                    : t("watchlists:items.saveToNotes", "Save to Notes")}
                </span>
              </button>
              <button
                type="button"
                role="menuitem"
                className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-sm text-text transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
                onClick={() => {
                  setMoreActionsOpen(false)
                  onSeedAlert(articleItem)
                }}
              >
                <BellPlus className="h-3.5 w-3.5 shrink-0 text-text-muted" aria-hidden="true" />
                <span>{t("watchlists:items.seedAlert", "Create alert from article")}</span>
              </button>
              {onDeleteItem && (
                <>
                  <div role="separator" className="my-1 border-t border-border" />
                  <button
                    type="button"
                    role="menuitem"
                    disabled={deletingItemId === articleItem.id}
                    data-testid="watchlists-item-delete"
                    className="flex w-full items-center gap-2 rounded-md px-2.5 py-2 text-left text-sm text-danger transition-colors hover:bg-danger/10 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-danger/50 disabled:cursor-not-allowed disabled:opacity-50"
                    onClick={() => {
                      setMoreActionsOpen(false)
                      onDeleteItem(articleItem)
                    }}
                  >
                    <Trash2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>{t("watchlists:items.deleteUpdate", "Delete update")}</span>
                  </button>
                </>
              )}
            </div>
          )}
        </div>
      </div>
    </header>

    {summaryOnly && (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-surface2 px-3 py-2 text-sm text-text">
        <span>
          {t(
            "watchlists:items.summaryOnly.explain",
            "The full article could not be read, so this is the feed's summary. The site may block automated reading."
          )}
        </span>
        <Button
          size="small"
          loading={retryingSource}
          onClick={() => onRetrySource(articleItem.source_id)}
        >
          {t("watchlists:items.summaryOnly.retry", "Check {{feed}} again", {
            feed: sourceName
          })}
        </Button>
      </div>
    )}

    {hasAlert && (
      <div
        className="rounded-lg border border-warn/30 bg-warn/10 px-3 py-3 text-sm text-text"
        data-testid="watchlists-item-alert-summary-panel"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-warn" />
            <span className="font-semibold">
              {alertSummaryLabel}
            </span>
            <Badge variant={severityBadgeVariant(alertSeverity)} size="sm">
              {t("watchlists:items.alertSummary.total", "{{count}} matches", {
                count: articleItem.alert_summary?.total || 0
              })}
            </Badge>
          </div>
          <Button
            size="small"
            onClick={onOpenAlertsTab}
            data-testid="watchlists-item-open-alerts"
          >
            {t("watchlists:items.alertSummary.openAlerts", "Open Alerts")}
          </Button>
        </div>
        {articleItem.alert_summary?.latest_matched_text && (
          <p className="mt-2 text-text-muted">
            {articleItem.alert_summary.latest_matched_text}
          </p>
        )}
      </div>
    )}

    {previewImage && !sanitizedBodyHtml.includes("<img") && (
      <img
        src={previewImage}
        alt={articleItem.title || t("watchlists:items.articleImageAlt", "Article image")}
        loading="lazy"
        decoding="async"
        className="max-h-[420px] w-full rounded-xl object-cover"
      />
    )}

    {rawBody ? (
      bodyIsHtml ? (
        <div
          className="space-y-4 text-[15px] leading-7 text-text [&_a]:text-primary [&_a]:underline [&_h1]:text-3xl [&_h1]:font-semibold [&_h2]:text-2xl [&_h2]:font-semibold [&_img]:my-4 [&_img]:max-h-[460px] [&_img]:w-full [&_img]:rounded-lg [&_img]:object-cover [&_p]:my-3"
          dangerouslySetInnerHTML={{ __html: sanitizedBodyHtml }}
        />
      ) : (
        <div className="whitespace-pre-wrap text-[15px] leading-7 text-text">
          {rawBody}
        </div>
      )
    ) : (
      <Empty
        image={Empty.PRESENTED_IMAGE_SIMPLE}
        description={t("watchlists:items.noSummary", "No summary available")}
      />
    )}

    {!articleItem.url && (
      <Badge variant="secondary">
        {t(
          "watchlists:items.noUrlHint",
          "This item does not include an original URL."
        )}
      </Badge>
    )}

    <footer className="border-t border-border pt-3">
      <details
        className="group rounded-lg border border-border bg-surface/60 px-3 py-2 text-xs text-text-muted"
        data-testid="watchlists-item-operator-meta"
      >
        <summary className="flex cursor-pointer list-none select-none items-center gap-1.5 font-medium text-text-muted hover:text-text [&::-webkit-details-marker]:hidden">
          <ChevronRight
            className="h-3.5 w-3.5 shrink-0 text-text-subtle transition-transform group-open:rotate-90"
            aria-hidden="true"
          />
          <span>{t("watchlists:items.operatorLinks", "Monitor, run & report links")}</span>
        </summary>
        <div className="mt-2 flex flex-wrap items-center gap-1">
          <Button
            size="small"
            type="text"
            onClick={onJumpMonitor}
            data-testid="watchlists-item-jump-monitor"
          >
            {t("watchlists:items.openMonitor", "Open Monitor")}
          </Button>
          <Button
            size="small"
            type="text"
            onClick={onJumpRun}
            data-testid="watchlists-item-jump-run"
          >
            {t("watchlists:items.openRunActivity", "Open Run")}
          </Button>
          <Button
            size="small"
            type="text"
            onClick={onJumpOutputs}
            data-testid="watchlists-item-jump-outputs"
          >
            {t("watchlists:items.openRunOutputs", "View Reports")}
          </Button>
        </div>
      </details>
    </footer>
  </article>
  )
}
