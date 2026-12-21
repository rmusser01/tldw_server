import React, { useEffect, useMemo, useState } from "react"
import {
  Button,
  Card,
  Descriptions,
  Empty,
  Input,
  Select,
  Skeleton,
  Switch,
  Table
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import type { ColumnsType } from "antd/es/table"
import { Bell, Clock, RefreshCw } from "lucide-react"
import { useTranslation } from "react-i18next"
import { useNavigate } from "react-router-dom"
import { Alert } from "@/components/ui/primitives/Alert"
import { useDebounce } from "@/hooks/useDebounce"
import { useInvalidateWatchlists, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import {
  fetchClaimClusters,
  fetchJobClaimClusters,
  fetchWatchlistJobs,
  getWatchlistSettings,
  subscribeJobToCluster,
  unsubscribeJobFromCluster
} from "@/services/watchlists"
import { useWatchlistsStore } from "@/store/watchlists"
import type { ClaimCluster, WatchlistJob, WatchlistClusterSubscription } from "@/types/watchlists"
import { formatRetention } from "./retention-label"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { useWatchlistsViewport, WatchlistsHelpTooltip } from "../shared"
import { WATCHLISTS_HELP_DOCS } from "../shared/help-docs"

const CLUSTER_SEARCH_DEBOUNCE_MS = 300
const EMPTY_JOBS: WatchlistJob[] = []
const EMPTY_CLUSTERS: ClaimCluster[] = []
const EMPTY_SUBSCRIPTIONS: WatchlistClusterSubscription[] = []

type MonitorSelection = number | null | "auto"

const useSafeNavigate = () => {
  try {
    return useNavigate()
  } catch {
    return null
  }
}

export const SettingsTab: React.FC = () => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const navigate = useSafeNavigate()
  const showInternalDiagnostics = process.env.NEXT_PUBLIC_WATCHLISTS_SHOW_INTERNAL_DIAGNOSTICS === "true"
  const { isConstrained } = useWatchlistsViewport()
  const selectedWatchlistId = useWatchlistsStore((s) => s.selectedWatchlistId ?? null)

  const [monitorSelection, setMonitorSelection] = useState<MonitorSelection>("auto")
  const [clusterSearch, setClusterSearch] = useState("")
  const [clusterUpdates, setClusterUpdates] = useState<number[]>([])
  const debouncedClusterSearch = useDebounce(clusterSearch, CLUSTER_SEARCH_DEBOUNCE_MS)

  useEffect(() => {
    setMonitorSelection("auto")
  }, [selectedWatchlistId])

  const settingsQuery = useWatchlistsQuery("settings", {}, ({ signal }) => getWatchlistSettings(signal))
  const settings = settingsQuery.data
  const settingsLoading = settingsQuery.isFetching

  const jobsParams = useMemo(
    () => ({
      watchlist_id: selectedWatchlistId ?? undefined,
      page: 1,
      size: 200
    }),
    [selectedWatchlistId]
  )
  const jobsQuery = useWatchlistsQuery("jobs", jobsParams, ({ signal }) => fetchWatchlistJobs(jobsParams, signal))
  const rawJobs = Array.isArray(jobsQuery.data?.items) ? jobsQuery.data.items : EMPTY_JOBS
  const jobs = useMemo(() => {
    if (selectedWatchlistId == null) return rawJobs
    return rawJobs.filter(
      (job) => job.watchlist_id == null || job.watchlist_id === selectedWatchlistId
    )
  }, [rawJobs, selectedWatchlistId])
  const jobsLoading = jobsQuery.isFetching

  const selectedJobId = useMemo(() => {
    if (monitorSelection === null) return null
    if (typeof monitorSelection === "number") {
      return jobs.some((job) => job.id === monitorSelection)
        ? monitorSelection
        : jobs[0]?.id ?? null
    }
    return jobs[0]?.id ?? null
  }, [jobs, monitorSelection])

  const trimmedClusterSearch = debouncedClusterSearch.trim()
  const clusterParams = useMemo(
    () => ({ limit: 200, offset: 0, keyword: trimmedClusterSearch || undefined }),
    [trimmedClusterSearch]
  )
  const clustersQuery = useWatchlistsQuery("claim-clusters", clusterParams,
    ({ signal }) => fetchClaimClusters(clusterParams, signal))
  const clusters = Array.isArray(clustersQuery.data) ? clustersQuery.data : EMPTY_CLUSTERS
  const clustersLoading = clustersQuery.isFetching
  const clustersError = clustersQuery.isError
    ? clustersQuery.error?.message || t("watchlists:settings.clusters.fetchError", "Failed to load tracked topics")
    : null
  const jobClustersQuery = useWatchlistsQuery("job-clusters", selectedJobId,
    ({ signal }) => selectedJobId == null ? Promise.resolve(EMPTY_SUBSCRIPTIONS) : fetchJobClaimClusters(selectedJobId, signal),
    { enabled: selectedJobId != null })
  const jobClusters = Array.isArray(jobClustersQuery.data) ? jobClustersQuery.data : EMPTY_SUBSCRIPTIONS
  const invalidate = useInvalidateWatchlists()
  const loadClusters = () => { void clustersQuery.refetch() }

  useEffect(() => {
    if (settingsQuery.errorUpdatedAt) {
      message.error(t("watchlists:settings.fetchError", "Failed to load settings"))
    }
  }, [settingsQuery.errorUpdatedAt, t])

  const subscribedClusterIds = useMemo(() => {
    return new Set(jobClusters.map((entry) => entry.cluster_id))
  }, [jobClusters])

  const getClusterLabel = (cluster: ClaimCluster): string =>
    cluster.summary || cluster.canonical_claim_text || `#${cluster.id}`

  const handleToggleCluster = async (cluster: ClaimCluster, enabled: boolean) => {
    if (!selectedJobId || clusterUpdates.includes(cluster.id)) return
    setClusterUpdates((prev) => [...prev, cluster.id])
    try {
      if (enabled) {
        await subscribeJobToCluster(selectedJobId, cluster.id)
      } else {
        await unsubscribeJobFromCluster(selectedJobId, cluster.id)
      }
      await invalidate("job-clusters")
    } catch (err) {
      console.error("Failed to update tracked topic subscription:", err)
      message.error(t("watchlists:settings.clusters.updateError", "Failed to update tracked topic subscription"))
    } finally {
      setClusterUpdates((prev) => prev.filter((id) => id !== cluster.id))
    }
  }

  const handleOpenNotifications = (event: React.MouseEvent<HTMLAnchorElement>) => {
    if (navigate) {
      event.preventDefault()
      navigate("/notifications")
    }
  }

  const clusterColumns: ColumnsType<ClaimCluster> = [
    {
      title: t("watchlists:settings.clusters.columns.topic", "Tracked topic"),
      dataIndex: "id",
      key: "id",
      render: (_: number, record) => (
        <div className="space-y-1">
          <div className="font-medium text-sm">
            {record.summary || record.canonical_claim_text || `#${record.id}`}
          </div>
          <div className="text-xs text-text-muted">
            {t("watchlists:settings.clusters.idLabel", "ID {{id}}", { id: record.id })}
          </div>
        </div>
      )
    },
    {
      title: t("watchlists:settings.clusters.columns.members", "Members"),
      dataIndex: "member_count",
      key: "member_count",
      width: 90,
      render: (count: number | undefined) => count ?? "-"
    },
    {
      title: t("watchlists:settings.clusters.columns.updated", "Updated"),
      dataIndex: "updated_at",
      key: "updated_at",
      width: 140,
      render: (date: string | null | undefined) =>
        date ? (
          <span className="text-sm text-text-muted">
            {formatRelativeTime(date, t)}
          </span>
        ) : (
          <span className="text-sm text-text-subtle">-</span>
        )
    },
    {
      title: t("watchlists:settings.clusters.columns.subscribed", "Subscribed"),
      key: "subscribed",
      width: 120,
      render: (_: unknown, record) => (
        <Switch
          size="small"
          checked={subscribedClusterIds.has(record.id)}
          onChange={(checked) => handleToggleCluster(record, checked)}
          disabled={!selectedJobId}
          loading={clusterUpdates.includes(record.id)}
          aria-label={t(
            "watchlists:settings.clusters.toggleAria",
            "Toggle subscription for {{cluster}}",
            {
              cluster:
                getClusterLabel(record)
            }
          )}
          checkedChildren={t("common:yes", "Yes")}
          unCheckedChildren={t("common:no", "No")}
        />
      )
    }
  ]

  const renderClusterSubscriptions = () => {
    if (isConstrained) {
      if (clustersLoading) {
        return (
          <div
            className="space-y-2"
            data-testid="settings-clusters-constrained-loading"
          >
            <Skeleton active paragraph={{ rows: 2 }} title={false} />
            <Skeleton active paragraph={{ rows: 2 }} title={false} />
          </div>
        )
      }

      return (
        <div
          className="space-y-2"
          data-testid="settings-clusters-constrained-list"
        >
          {clusters.map((cluster) => (
            <div
              key={cluster.id}
              className="rounded-md border border-border bg-surface p-3"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="line-clamp-2 text-sm font-medium">
                    {getClusterLabel(cluster)}
                  </div>
                  <div className="mt-1 flex flex-wrap gap-2 text-xs text-text-muted">
                    <span>{t("watchlists:settings.clusters.idLabel", "ID {{id}}", { id: cluster.id })}</span>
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
                  checked={subscribedClusterIds.has(cluster.id)}
                  onChange={(checked) => handleToggleCluster(cluster, checked)}
                  disabled={!selectedJobId}
                  loading={clusterUpdates.includes(cluster.id)}
                  aria-label={t(
                    "watchlists:settings.clusters.toggleAria",
                    "Toggle subscription for {{cluster}}",
                    { cluster: getClusterLabel(cluster) }
                  )}
                  checkedChildren={t("common:yes", "Yes")}
                  unCheckedChildren={t("common:no", "No")}
                />
              </div>
            </div>
          ))}
        </div>
      )
    }

    return (
      <Table
        data-testid="settings-clusters-table"
        dataSource={clusters}
        columns={clusterColumns}
        rowKey="id"
        loading={clustersLoading}
        pagination={{ pageSize: 6 }}
        scroll={{ x: "max-content" }}
        size="small"
      />
    )
  }

  return (
    <div className="space-y-6">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="text-sm text-text-muted">
          {t("watchlists:settings.description", "How long reports are kept, notification preferences, and tracked topics your briefings follow.")}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <a
            href="/notifications"
            onClick={handleOpenNotifications}
            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-sm font-medium text-primary hover:bg-surface2"
            data-testid="settings-notifications-link"
          >
            <Bell className="h-4 w-4" aria-hidden="true" />
            {t("watchlists:settings.notificationsLink", "Delivery & notification preferences")}
          </a>
          <Button
            icon={<RefreshCw className="h-4 w-4" />}
            onClick={() => {
              void invalidate("settings", "jobs", "claim-clusters", "job-clusters")
            }}
            loading={settingsLoading}
          >
            {t("common:refresh", "Refresh")}
          </Button>
        </div>
      </div>

      <div className="grid gap-6">
        {/* Server Retention & Diagnostics */}
        {settingsLoading && !settings ? (
          <Card>
            <Skeleton active />
          </Card>
        ) : settings ? (
          <>
            <Card
              title={
                <span className="flex items-center gap-2">
                  <Clock className="h-4 w-4" />
                  {t("watchlists:settings.ttl.title", "How long reports are kept")}
                </span>
              }
            >
              <Descriptions column={1} size="small">
                <Descriptions.Item label={t("watchlists:settings.ttl.defaultOutput", "Reports")}>
                  {formatRetention(settings.default_output_ttl_seconds, t)}
                </Descriptions.Item>
                <Descriptions.Item label={t("watchlists:settings.ttl.temporaryOutput", "Temporary reports and previews")}>
                  {formatRetention(settings.temporary_output_ttl_seconds, t)}
                </Descriptions.Item>
              </Descriptions>
              <Alert
                className="mt-4"
                variant="info"
                title={t("watchlists:settings.ttl.note", "Set on the server by an administrator.")}
              />
            </Card>

            {showInternalDiagnostics && (
              <Card
                title={t("watchlists:settings.diagnostics.title", "Internal diagnostics")}
              >
                <Descriptions column={1} size="small">
                  <Descriptions.Item label={t("watchlists:settings.diagnostics.forumsEnabled", "Forums enabled")}>
                    {settings.forums_enabled ? t("common:yes", "Yes") : t("common:no", "No")}
                  </Descriptions.Item>
                  <Descriptions.Item label={t("watchlists:settings.diagnostics.forumsDefaultTopN", "Forum default top N")}>
                    {typeof settings.forum_default_top_n === "number" ? settings.forum_default_top_n : 20}
                  </Descriptions.Item>
                  <Descriptions.Item label={t("watchlists:settings.diagnostics.sharingMode", "Sharing mode")}>
                    {settings.sharing_mode || t("watchlists:settings.diagnostics.adminCrossUser", "admin_cross_user")}
                  </Descriptions.Item>
                  <Descriptions.Item label={t("watchlists:settings.diagnostics.backend", "Watchlists backend")}>
                    {settings.watchlists_backend || "sqlite"}
                  </Descriptions.Item>
                </Descriptions>
                <Alert
                  className="mt-4"
                  variant="info"
                  title={t(
                    "watchlists:settings.diagnostics.note",
                    "Internal diagnostics are enabled for this environment."
                  )}
                />
              </Card>
            )}
          </>
        ) : (
          <Alert
            variant="warning"
            title={t("watchlists:settings.unavailable", "Settings unavailable")}
          >
            {t("watchlists:settings.unavailableDesc", "Could not load server settings. Make sure the server is running.")}
          </Alert>
        )}

        {/* Tracked Topics (Claim Clusters) — rendered independently of /settings */}
        <Card
          title={t("watchlists:settings.clusters.trackedTopicsTitle", "Tracked topics")}
          data-testid="settings-tracked-topics-card"
        >
          <div className="space-y-3">
            <div className="text-sm text-text-muted">
              <div className="flex flex-wrap items-center gap-2">
                <span>
                  {t(
                    "watchlists:settings.clusters.help",
                    "A tracked topic groups similar statements found across your feeds. Turn a tracked topic on for a monitor to include it in that monitor's briefings."
                  )}
                </span>
                <a
                  href={WATCHLISTS_HELP_DOCS.claimClusters}
                  target="_blank"
                  rel="noreferrer"
                  className="text-primary hover:underline"
                >
                  {t("watchlists:help.learnMore", "Learn more")}
                </a>
                <WatchlistsHelpTooltip topic="claimClusters" />
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <Select
                data-testid="settings-monitor-select"
                aria-label={t("watchlists:settings.clusters.jobPlaceholder", "Select monitor")}
                placeholder={t("watchlists:settings.clusters.jobPlaceholder", "Select monitor")}
                value={selectedJobId ?? undefined}
                onChange={(value: number | string | null | undefined) => {
                  const parsed = value == null || value === "" ? null : Number(value)
                  setMonitorSelection(parsed != null && Number.isFinite(parsed) ? parsed : null)
                }}
                onClear={() => setMonitorSelection(null)}
                loading={jobsLoading}
                allowClear
                className={isConstrained ? "w-full" : "w-56"}
                options={jobs.map((job) => ({ label: job.name, value: job.id }))}
              />
              <Input.Search
                data-testid="settings-clusters-search"
                aria-label={t("watchlists:settings.clusters.searchPlaceholder", "Search tracked topics")}
                placeholder={t("watchlists:settings.clusters.searchPlaceholder", "Search tracked topics")}
                value={clusterSearch}
                onChange={(e) => setClusterSearch(e.target.value)}
                onSearch={loadClusters}
                allowClear
                className={isConstrained ? "w-full" : "w-64"}
              />
              <Button
                icon={<RefreshCw className="h-4 w-4" />}
                onClick={loadClusters}
                loading={clustersLoading}
              >
                {t("common:refresh", "Refresh")}
              </Button>
            </div>

            {!selectedJobId && (
              <Alert
                variant="info"
                title={t(
                  "watchlists:settings.clusters.selectJob",
                  "Choose a monitor to turn tracked topics on or off."
                )}
              />
            )}

            {clustersError ? (
              <Alert variant="warning" title={clustersError} />
            ) : clusters.length === 0 && !clustersLoading ? (
              <Empty
                description={t("watchlists:settings.clusters.empty", "No tracked topics yet. They appear as your monitors collect updates.")}
                image={Empty.PRESENTED_IMAGE_SIMPLE}
              />
            ) : (
              renderClusterSubscriptions()
            )}
          </div>
        </Card>
      </div>
    </div>
  )
}
