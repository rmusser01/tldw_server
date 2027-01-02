import React from "react"
import { Button, Progress } from "antd"
import { MessageSquare, Trash2 } from "lucide-react"
import type { TFunction } from "i18next"

export interface ItemsBulkProgressState {
  phase: "running" | "complete" | "partial" | "failed"
  processed: number
  total: number
  failedItemIds: number[]
}

export interface ItemsBulkBarProps {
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
  deletingSelected: boolean
  batchReviewProgress: ItemsBulkProgressState | null
  batchProgressPercent: number
  batchProgressSummary: string
  onMarkSelectedReviewed: () => void
  onMarkSelectedUnread: () => void
  onQueueSelectedForBriefing: () => void
  onDeleteSelected: () => void
  onChatAboutSelected: () => void
  onClearSelection: () => void
  onRetryFailedBatchReview: () => void
  onDismissBatchProgress: () => void
  t: TFunction<["watchlists", "common"]>
}

export const ItemsBulkBar: React.FC<ItemsBulkBarProps> = ({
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
  deletingSelected,
  batchReviewProgress,
  batchProgressPercent,
  batchProgressSummary,
  onMarkSelectedReviewed,
  onMarkSelectedUnread,
  onQueueSelectedForBriefing,
  onDeleteSelected,
  onChatAboutSelected,
  onClearSelection,
  onRetryFailedBatchReview,
  onDismissBatchProgress,
  t
}) => {
  if (selectedCount === 0 && batchReviewProgress === null && !collectingAllFiltered) {
    return null
  }

  const busy = batchReviewScope !== null || collectingAllFiltered || deletingSelected

  return (
    <div
      className="sticky top-0 z-10 rounded-lg border border-border bg-surface/95 p-2.5 backdrop-blur-sm"
      data-testid="watchlists-items-selection-bar"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span
          className="text-xs font-medium text-text"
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
              ? t(
                  "watchlists:items.batch.pageOnly",
                  "Changing page or filters clears checks. Your report queue stays saved."
                )
              : t(
                  "watchlists:items.batch.chooseScope",
                  "Choose a Watchlist before combining updates across runs."
                )}
          </p>
        )}
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            size="small"
            onClick={onMarkSelectedReviewed}
            disabled={selectedUnreviewedCount === 0 || busy}
            loading={batchReviewScope === "selected"}
            data-testid="watchlists-items-mark-selected"
          >
            {t("watchlists:items.actionBar.markRead", "Mark read")}
          </Button>

          <Button
            size="small"
            onClick={onMarkSelectedUnread}
            disabled={selectedReviewedCount === 0 || busy}
            data-testid="watchlists-items-mark-selected-unread"
          >
            {t("watchlists:items.actionBar.markUnread", "Mark unread")}
          </Button>

          <Button
            size="small"
            onClick={onQueueSelectedForBriefing}
            disabled={selectedUnqueuedCount === 0 || busy}
            data-testid="watchlists-items-queue-selected"
          >
            {t("watchlists:items.batch.queueSelected", "Queue for report")}
          </Button>

          <Button
            size="small"
            danger
            icon={<Trash2 className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={onDeleteSelected}
            disabled={selectedCount === 0 || busy}
            loading={deletingSelected}
            data-testid="watchlists-items-delete-selected"
          >
            {t("watchlists:items.batch.deleteSelected", "Delete selected")}
          </Button>

          <Button
            size="small"
            type="text"
            icon={<MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />}
            onClick={onChatAboutSelected}
            disabled={selectedCount === 0}
            data-testid="watchlists-items-chat-selected"
          >
            {t("watchlists:items.actionBar.chatShort", "Chat")}
          </Button>

          <Button
            size="small"
            type="text"
            onClick={onClearSelection}
            disabled={selectedCount === 0 || busy}
            data-testid="watchlists-items-clear-selected"
          >
            {t("common:clear", "Clear")}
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
  )
}
