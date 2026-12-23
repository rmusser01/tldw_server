import React from "react"
import { Button, Empty, Input, Select, Skeleton, Switch } from "antd"
import { Bell, Layers, RefreshCw } from "lucide-react"
import type { TFunction } from "i18next"
import { Alert } from "@/components/ui/primitives"
import { formatRelativeTime } from "@/utils/dateFormatters"
import type { ClaimCluster, WatchlistJob } from "@/types/watchlists"

export interface TrackedTopicsPanelProps {
  topicJobs: WatchlistJob[]
  topicJobsTotal?: number
  topicJobsLoadedCount: number
  topicJobsLoading: boolean
  selectedTopicJobId: number | null
  onSelectTopicJobId: (jobId: number | null) => void
  topicSearch: string
  onTopicSearchChange: (value: string) => void
  topicClusters: ClaimCluster[]
  topicClustersLoading: boolean
  topicClustersError: string | null
  onRefreshClusters: () => void
  onOpenNotifications: (event: React.MouseEvent<HTMLAnchorElement>) => void
  subscribedTopicIds: ReadonlySet<number>
  updatingTopicIds: readonly number[]
  onToggleTopicSubscription: (cluster: ClaimCluster, checked: boolean) => void
  t: TFunction<["watchlists", "common"]>
}

export const TrackedTopicsPanel: React.FC<TrackedTopicsPanelProps> = ({
  topicJobs,
  topicJobsTotal,
  topicJobsLoadedCount,
  topicJobsLoading,
  selectedTopicJobId,
  onSelectTopicJobId,
  topicSearch,
  onTopicSearchChange,
  topicClusters,
  topicClustersLoading,
  topicClustersError,
  onRefreshClusters,
  onOpenNotifications,
  subscribedTopicIds,
  updatingTopicIds,
  onToggleTopicSubscription,
  t
}) => (
  <section
    className="rounded-lg border border-border bg-surface p-4"
    aria-label={t("watchlists:alerts.subViews.topics", "Tracked topics")}
    data-testid="watchlists-alerts-topics-section"
  >
    <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
      <div>
        <h3 className="m-0 inline-flex items-center gap-2 text-base font-semibold text-text">
          <Layers className="h-4 w-4" aria-hidden />
          {t("watchlists:settings.clusters.trackedTopicsTitle", "Tracked topics")}
        </h3>
        <p className="mt-1 max-w-3xl text-sm text-text-muted">
          {t(
            "watchlists:settings.clusters.help",
            "A tracked topic groups similar statements found across your feeds. Turn a tracked topic on for a monitor to include it in that monitor's briefings."
          )}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <a
          href="#/notifications"
          onClick={onOpenNotifications}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-sm font-medium !text-text hover:bg-surface2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
          data-testid="alerts-topics-notifications-link"
        >
          <Bell className="h-4 w-4" aria-hidden="true" />
          {t("watchlists:settings.notificationsLink", "Notification preferences")}
        </a>
        <Button
          icon={<RefreshCw className="h-4 w-4" />}
          onClick={onRefreshClusters}
          loading={topicClustersLoading}
        >
          {t("common:refresh", "Refresh")}
        </Button>
      </div>
    </div>

    <div className="mt-4 flex flex-wrap items-center gap-3">
      <Select
        data-testid="alerts-topics-monitor-select"
        aria-label={t("watchlists:settings.clusters.jobPlaceholder", "Select monitor")}
        placeholder={t("watchlists:settings.clusters.jobPlaceholder", "Select monitor")}
        showSearch
        optionFilterProp="label"
        value={selectedTopicJobId ?? undefined}
        onChange={(value: number | string | null | undefined) => {
          const parsed = value == null || value === "" ? null : Number(value)
          onSelectTopicJobId(parsed != null && Number.isFinite(parsed) ? parsed : null)
        }}
        onClear={() => onSelectTopicJobId(null)}
        loading={topicJobsLoading}
        allowClear
        className="w-60"
        options={topicJobs.map((job) => ({ label: job.name, value: job.id }))}
      />
      <Input
        data-testid="alerts-topics-search"
        aria-label={t("watchlists:settings.clusters.searchPlaceholder", "Search tracked topics")}
        placeholder={t("watchlists:settings.clusters.searchPlaceholder", "Search tracked topics")}
        value={topicSearch}
        onChange={(event) => onTopicSearchChange(event.currentTarget.value)}
        className="w-64"
      />
      {typeof topicJobsTotal === "number" && topicJobsTotal > topicJobsLoadedCount && (
        <span
          className="text-xs text-text-muted"
          data-testid="alerts-topics-jobs-truncation-notice"
        >
          {t(
            "watchlists:settings.clusters.showingMonitorsOfTotal",
            "Showing {{shown}} of {{total}} monitors.",
            {
              shown: topicJobsLoadedCount,
              total: topicJobsTotal
            }
          )}
        </span>
      )}
    </div>

    {!selectedTopicJobId && (
      <Alert
        className="mt-3"
        variant="info"
        title={t(
          "watchlists:settings.clusters.selectJob",
          "Choose a monitor to turn tracked topics on or off."
        )}
      />
    )}

    <div className="mt-4 grid gap-2">
      {topicClustersError ? (
        <Alert variant="warning" title={topicClustersError} />
      ) : topicClustersLoading && topicClusters.length === 0 ? (
        <Skeleton active paragraph={{ rows: 3 }} />
      ) : topicClusters.length === 0 ? (
        <Empty
          image={Empty.PRESENTED_IMAGE_SIMPLE}
          description={t(
            "watchlists:settings.clusters.empty",
            "No tracked topics yet. They appear as your monitors collect updates."
          )}
        />
      ) : (
        topicClusters.map((cluster) => {
          const label = cluster.summary || cluster.canonical_claim_text || `#${cluster.id}`
          return (
            <div
              key={cluster.id}
              className="flex items-start justify-between gap-3 rounded-md border border-border bg-bg p-3"
              data-testid={`alerts-topic-row-${cluster.id}`}
              title={t("watchlists:settings.clusters.idLabel", "ID {{id}}", { id: cluster.id })}
            >
              <div className="min-w-0">
                <div className="text-sm font-medium text-text">{label}</div>
                <div className="mt-1 flex flex-wrap gap-3 text-xs text-text-muted">
                  <span>
                    {t("watchlists:settings.clusters.columns.members", "Members")}:{" "}
                    {cluster.member_count ?? "-"}
                  </span>
                  <span>
                    {t("watchlists:settings.clusters.columns.updated", "Updated")}:{" "}
                    {cluster.updated_at ? formatRelativeTime(cluster.updated_at, t) : "-"}
                  </span>
                </div>
              </div>
              <Switch
                size="small"
                checked={subscribedTopicIds.has(cluster.id)}
                onChange={(checked) => onToggleTopicSubscription(cluster, checked)}
                disabled={!selectedTopicJobId}
                loading={updatingTopicIds.includes(cluster.id)}
                aria-label={t(
                  "watchlists:settings.clusters.toggleAria",
                  "Toggle subscription for {{cluster}}",
                  { cluster: label }
                )}
                checkedChildren={t("common:yes", "Yes")}
                unCheckedChildren={t("common:no", "No")}
              />
            </div>
          )
        })
      )}
    </div>
  </section>
)
