import React from "react"
import { Button, Checkbox, Progress, Select } from "antd"
import { ChevronRight, MessageSquare } from "lucide-react"
import type { TFunction } from "i18next"
import { Badge } from "@/components/ui/primitives"
import type { ReaderAction } from "@/types/watchlists"
import { readerLabels } from "../shared/ReaderActions"

export interface ItemsBulkProgressState {
  phase: "running" | "complete" | "partial" | "failed"
  processed: number
  total: number
  failedItemIds: string[]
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
  batchAction: ReaderAction
  onBatchAction: (action: ReaderAction) => void
  readerAvailable: boolean
  selectedTargetCount: number
  selectedUnqueuedCount: number
  pageTargetCount: number
  itemsTotal: number
  batchReviewScope: "selected" | "page" | "allFiltered" | null
  collectingAllFiltered: boolean
  batchReviewProgress: ItemsBulkProgressState | null
  batchProgressPercent: number
  batchProgressSummary: string | null
  onToggleSelectPage: (checked: boolean) => void
  onApplySelected: () => void
  onQueueSelectedForBriefing: () => void
  onApplyPage: () => void
  onApplyAllFiltered: () => void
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
  batchAction,
  onBatchAction,
  readerAvailable,
  selectedTargetCount,
  selectedUnqueuedCount,
  pageTargetCount,
  itemsTotal,
  batchReviewScope,
  collectingAllFiltered,
  batchReviewProgress,
  batchProgressPercent,
  batchProgressSummary,
  onToggleSelectPage,
  onApplySelected,
  onQueueSelectedForBriefing,
  onApplyPage,
  onApplyAllFiltered,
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
          <Select<ReaderAction>
            aria-label={t("watchlists:reader.batchAction", "Batch action")}
            size="small"
            className="min-w-44"
            value={batchAction}
            disabled={!readerAvailable || batchReviewScope !== null || collectingAllFiltered}
            onChange={onBatchAction}
            options={Object.entries(readerLabels(t)).map(([value, label]) => ({ value, label }))}
            data-testid="watchlists-items-batch-action"
          />
          <Button
            size="small"
            onClick={onApplySelected}
            disabled={!selectedTargetCount || batchReviewScope !== null || collectingAllFiltered}
            loading={batchReviewScope === "selected"}
            data-testid="watchlists-items-mark-selected"
          >
            {t("watchlists:reader.selected", "Apply to selection")}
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
            onClick={onApplyPage}
            disabled={!pageTargetCount || batchReviewScope !== null || collectingAllFiltered}
            loading={batchReviewScope === "page"}
            data-testid="watchlists-items-mark-page"
          >
            {t("watchlists:reader.page", "Apply to page")}
          </Button>
          <Button
            size="small"
            onClick={onApplyAllFiltered}
            disabled={!readerAvailable || batchReviewScope !== null || collectingAllFiltered || !itemsTotal}
            loading={batchReviewScope === "allFiltered" || collectingAllFiltered}
            data-testid="watchlists-items-mark-all-filtered"
          >
            {t("watchlists:reader.all", "Apply to all filtered")}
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
          "watchlists:reader.collecting",
          "Collecting updates that match the current filters..."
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
          "watchlists:reader.scopeSummary",
          "Selected targets {{selected}} · Page targets {{page}} · Filtered updates {{allFiltered}}",
          {
            selected: selectedTargetCount,
            page: pageTargetCount,
            allFiltered: itemsTotal
          }
        )}
      </p>
    </div>
  </details>
)
