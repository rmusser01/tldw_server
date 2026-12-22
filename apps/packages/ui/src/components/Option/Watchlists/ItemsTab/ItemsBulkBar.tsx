import React from "react"
import { Button, Checkbox, Progress } from "antd"
import { ChevronRight, MessageSquare } from "lucide-react"
import type { TFunction } from "i18next"
import { Badge } from "@/components/ui/primitives"

export interface ItemsBulkProgressState {
  phase: "running" | "complete" | "partial" | "failed"
  processed: number
  total: number
  failedItemIds: number[]
}

export interface ItemsBulkBarProps {
  toolsOpen: boolean
  onToggleToolsOpen: () => void
  allPageItemsSelected: boolean
  somePageItemsSelected: boolean
  selectedCount: number
  isConstrained: boolean
  reportAction: React.ReactNode
  canReport: boolean
  selectedUnreviewedCount: number
  selectedReviewedCount: number
  selectedUnqueuedCount: number
  pageUnreviewedCount: number
  allFilteredUnreadEstimate: number
  batchReviewScope: "selected" | "page" | "allFiltered" | null
  collectingAllFiltered: boolean
  batchReviewProgress: ItemsBulkProgressState | null
  batchProgressPercent: number
  batchProgressSummary: string
  onToggleSelectPage: (checked: boolean) => void
  onMarkSelectedReviewed: () => void
  onMarkSelectedUnread: () => void
  onQueueSelectedForBriefing: () => void
  onMarkPageReviewed: () => void
  onMarkAllFilteredReviewed: () => void
  onChatAboutSelected: () => void
  onRetryFailedBatchReview: () => void
  onDismissBatchProgress: () => void
  t: TFunction<["watchlists", "common"]>
}

export const ItemsBulkBar: React.FC<ItemsBulkBarProps> = ({
  toolsOpen,
  onToggleToolsOpen,
  allPageItemsSelected,
  somePageItemsSelected,
  selectedCount,
  isConstrained,
  reportAction,
  canReport,
  selectedUnreviewedCount,
  selectedReviewedCount,
  selectedUnqueuedCount,
  pageUnreviewedCount,
  allFilteredUnreadEstimate,
  batchReviewScope,
  collectingAllFiltered,
  batchReviewProgress,
  batchProgressPercent,
  batchProgressSummary,
  onToggleSelectPage,
  onMarkSelectedReviewed,
  onMarkSelectedUnread,
  onQueueSelectedForBriefing,
  onMarkPageReviewed,
  onMarkAllFilteredReviewed,
  onChatAboutSelected,
  onRetryFailedBatchReview,
  onDismissBatchProgress,
  t
}) => (
  <details
    className="group sticky top-0 z-10 rounded-lg border border-border bg-surface/95 backdrop-blur-sm"
    open={toolsOpen}
    data-testid="watchlists-items-tools"
  >
    <summary
      className="flex cursor-pointer list-none items-center justify-between gap-2 px-2.5 py-1.5 text-sm text-text-muted [&::-webkit-details-marker]:hidden"
      onClick={(event) => {
        event.preventDefault()
        onToggleToolsOpen()
      }}
    >
      <span className="flex items-center gap-1.5">
        <ChevronRight
          className="h-3.5 w-3.5 shrink-0 text-text-subtle transition-transform group-open:rotate-90"
          aria-hidden="true"
        />
        <span>{t("watchlists:items.bulkToolsToggle", "Bulk actions")}</span>
        {selectedCount > 0 && !toolsOpen && (
          <Badge variant="primary" size="sm">
            {t("watchlists:items.batch.selectedCount", "{{count}} selected", {
              count: selectedCount
            })}
          </Badge>
        )}
      </span>
    </summary>

    <div className="border-t border-border p-2.5">
      <div className="flex flex-wrap items-center gap-2">
        <Checkbox
          checked={allPageItemsSelected}
          indeterminate={somePageItemsSelected}
          onChange={(event) => onToggleSelectPage(event.target.checked)}
          data-testid="watchlists-items-select-page"
        >
          {t("watchlists:items.batch.selectPage", "Select page")}
        </Checkbox>

        <span
          className="text-xs text-text-muted"
          role="status"
          data-testid="watchlists-items-selected-count"
        >
          {t("watchlists:items.batch.selectedCount", "{{count}} selected", {
            count: selectedCount
          })}
        </span>
        {!isConstrained && reportAction}
      </div>

      <div className="mt-2 space-y-1.5">
        {selectedCount > 0 && (
          <p role="status" className="m-0 text-xs text-text-muted">
            {canReport
              ? t("watchlists:items.batch.pageOnly", "Changing page or filters clears checks. Your report queue stays saved.")
              : t("watchlists:items.batch.chooseScope", "Choose a Watchlist before combining updates across runs.")}
          </p>
        )}
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            size="small"
            onClick={onMarkSelectedReviewed}
            disabled={selectedUnreviewedCount === 0 || batchReviewScope !== null || collectingAllFiltered}
            loading={batchReviewScope === "selected"}
            data-testid="watchlists-items-mark-selected"
          >
            {t("watchlists:items.batch.markSelected", "Mark selected as reviewed")}
          </Button>

          <Button
            size="small"
            onClick={onMarkSelectedUnread}
            disabled={selectedReviewedCount === 0 || batchReviewScope !== null || collectingAllFiltered}
            data-testid="watchlists-items-mark-selected-unread"
          >
            {t("watchlists:items.batch.markSelectedUnread", "Mark selected unread")}
          </Button>

          <Button
            size="small"
            onClick={onQueueSelectedForBriefing}
            disabled={selectedUnqueuedCount === 0 || batchReviewScope !== null || collectingAllFiltered}
            data-testid="watchlists-items-queue-selected"
          >
            {t("watchlists:items.batch.queueSelected", "Queue for report")}
          </Button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 border-t border-border/60 pt-1.5">
          <Button
            size="small"
            onClick={onMarkPageReviewed}
            disabled={pageUnreviewedCount === 0 || batchReviewScope !== null || collectingAllFiltered}
            loading={batchReviewScope === "page"}
            data-testid="watchlists-items-mark-page"
          >
            {t("watchlists:items.batch.markPage", "Mark page as reviewed")}
          </Button>

          <Button
            size="small"
            type="text"
            onClick={onMarkAllFilteredReviewed}
            disabled={
              (allFilteredUnreadEstimate === 0 && pageUnreviewedCount === 0) ||
              batchReviewScope !== null ||
              collectingAllFiltered
            }
            loading={batchReviewScope === "allFiltered" || collectingAllFiltered}
            data-testid="watchlists-items-mark-all-filtered"
          >
            {t("watchlists:items.batch.markAllFiltered", "Mark all filtered updates")}
          </Button>

          <Button
            size="small"
            type="text"
            icon={<MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={onChatAboutSelected}
            disabled={selectedCount === 0}
            data-testid="watchlists-items-chat-selected"
          >
            {t("watchlists:items.batch.chatSelected", "Chat about selected ({{count}})", {
              count: selectedCount
            })}
          </Button>
        </div>
      </div>

      {collectingAllFiltered && (
        <p
          className="mt-2 text-xs text-text-subtle"
          data-testid="watchlists-items-batch-collecting-all-filtered"
        >
          {t(
            "watchlists:items.batch.collectingAllFiltered",
            "Collecting unread items that match current filters..."
          )}
        </p>
      )}

      {batchReviewProgress && (
        <div
          className="mt-2 space-y-2 rounded-lg border border-border bg-surface px-3 py-2"
          role="status"
          aria-live="polite"
          data-testid="watchlists-items-batch-progress"
        >
          <span className="sr-only" data-testid="watchlists-items-batch-progress-panel" />
          <div className="flex items-center justify-between gap-2 text-xs font-semibold uppercase tracking-wide text-text-subtle">
            <span>
              {t("watchlists:items.batch.progressLabel", "Batch review progress")}
            </span>
            <span data-testid="watchlists-items-batch-progress-count">
              {batchReviewProgress.processed} / {batchReviewProgress.total}
            </span>
          </div>
          <Progress
            percent={batchProgressPercent}
            size="small"
            status={batchReviewProgress.phase === "failed" ? "exception" : "active"}
            showInfo={false}
          />
          <p
            className="text-xs text-text-muted"
            data-testid="watchlists-items-batch-progress-summary"
          >
            {batchProgressSummary}
          </p>
          <div className="flex flex-wrap items-center gap-2">
            {batchReviewScope === null && batchReviewProgress.failedItemIds.length > 0 && (
              <Button
                size="small"
                onClick={onRetryFailedBatchReview}
                data-testid="watchlists-items-batch-retry-failed"
              >
                {t("watchlists:items.batch.retryFailed", "Retry {{count}} failed", {
                  count: batchReviewProgress.failedItemIds.length
                })}
              </Button>
            )}
            {batchReviewScope === null && (
              <Button
                size="small"
                type="text"
                onClick={onDismissBatchProgress}
                data-testid="watchlists-items-batch-progress-dismiss"
              >
                {t("watchlists:items.batch.dismissProgress", "Dismiss")}
              </Button>
            )}
          </div>
        </div>
      )}

      <p
        className="mt-2 text-xs text-text-subtle"
        data-testid="watchlists-items-batch-scope-summary"
      >
        {t(
          "watchlists:items.batch.scopeSummary",
          "Selected: {{selected}} unread • This page: {{page}} unread • All filtered: {{allFiltered}} unread.",
          {
            selected: selectedUnreviewedCount,
            page: pageUnreviewedCount,
            allFiltered: allFilteredUnreadEstimate
          }
        )}
      </p>
    </div>
  </details>
)
