import React, { useEffect, useState } from "react"
import {
  Button,
  Descriptions,
  Drawer,
  InputNumber,
  Popconfirm,
  Space,
  Spin
} from "antd"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { RefreshCw } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Alert, Badge, type BadgeVariant } from "@/components/ui/primitives"
import {
  clearSourceSeen,
  getFeedWebSubStatus,
  getSourceSeenStats,
  subscribeFeedWebSub,
  unsubscribeFeedWebSub
} from "@/services/watchlists"
import { useInvalidateWatchlists, useIsCurrentWatchlistsAccount, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import type { WatchlistSource, WebSubStatus } from "@/types/watchlists"
import { formatRelativeTime } from "@/utils/dateFormatters"
import { useWatchlistsViewport } from "../shared/useWatchlistsViewport"
import { useRestoreFocusOnClose } from "../shared/focus-management"
import { mapWatchlistsError } from "../shared/watchlists-error"
import { SourceHealthSummary } from "./SourceHealthSummary"

interface SourceSeenDrawerProps {
  open: boolean
  onClose: () => void
  sourceId: number | null
  source?: WatchlistSource
  onResume?: (source: WatchlistSource) => void
  onEdit?: (sourceId: number) => void
  isAdmin?: boolean
}

const getWebSubBadgeVariant = (state: string | null | undefined): BadgeVariant => {
  const normalized = String(state || "").toLowerCase()
  if (normalized === "active" || normalized === "verified" || normalized === "subscribed") return "success"
  if (normalized === "pending") return "info"
  if (normalized.includes("fail") || normalized === "error") return "danger"
  if (normalized === "expired") return "warning"
  return "secondary"
}

const formatWebSubErrorMessage = (err: unknown): string => {
  const raw = err instanceof Error ? err.message : String(err || "")
  if (raw.toLowerCase().includes("no_websub_hub_found")) {
    return "This feed does not advertise a WebSub push hub."
  }
  return raw || "Failed to update WebSub push delivery"
}

const isWebSubSubscribed = (status: WebSubStatus | null | undefined): boolean => {
  const normalized = String(status?.state || "").toLowerCase()
  return normalized === "active" || normalized === "verified" || normalized === "subscribed" || normalized === "pending"
}

export const SourceSeenDrawer: React.FC<SourceSeenDrawerProps> = ({
  open,
  onClose,
  sourceId,
  source,
  onResume,
  onEdit,
  isAdmin
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const message = useAntdMessage()
  const { isConstrained } = useWatchlistsViewport()
  useRestoreFocusOnClose(open)
  const [resetting, setResetting] = useState(false)
  const [webSubMutating, setWebSubMutating] = useState(false)
  const [targetUserId, setTargetUserId] = useState<number | null>(null)

  const invalidateWatchlists = useInvalidateWatchlists()
  const isCurrentAccount = useIsCurrentWatchlistsAccount()
  const targetUser = targetUserId || undefined
  const statsParams = { keys_limit: 50, target_user_id: targetUser }
  const statsQuery = useWatchlistsQuery(
    "source-seen",
    { sourceId, ...statsParams },
    ({ signal }) => sourceId == null ? Promise.resolve(null) : getSourceSeenStats(sourceId, statsParams, signal),
    { enabled: open && Boolean(sourceId) }
  )
  const stats = statsQuery.data
  const loading = statsQuery.isFetching
  const error = statsQuery.error
    ? mapWatchlistsError(statsQuery.error, {
        t,
        context: t("watchlists:sources.seen.context", "seen stats"),
        fallbackMessage: t("watchlists:sources.seen.loadError", "Failed to load seen stats"),
        operationLabel: t("watchlists:errors.operation.load", "load")
      }).description
    : null
  const loadStats = () => void statsQuery.refetch()

  const webSubEligible = open && Boolean(sourceId) && (!source || source.source_type === "rss")
  const webSubQuery = useWatchlistsQuery(
    "source-websub",
    { sourceId },
    async ({ signal }) => {
      if (sourceId == null || typeof getFeedWebSubStatus !== "function") return null
      return getFeedWebSubStatus(sourceId, signal)
    },
    { enabled: webSubEligible }
  )
  const webSubStatus = webSubQuery.data ?? null
  const webSubSubscribed = isWebSubSubscribed(webSubStatus)

  useEffect(() => {
    if (!open || !sourceId) setTargetUserId(null)
  }, [open, sourceId])

  const handleReset = async (clearBackoff: boolean) => {
    if (!sourceId || !isCurrentAccount()) return
    setResetting(true)
    try {
      const params: { target_user_id?: number; clear_backoff?: boolean } = {
        clear_backoff: clearBackoff
      }
      if (targetUserId) params.target_user_id = targetUserId
      const result = await clearSourceSeen(sourceId, params)
      message.success(
        t("watchlists:sources.seen.resetSuccess", "Cleared {{count}} seen items", {
          count: result.cleared
        })
      )
      await invalidateWatchlists("source-seen", "sources", "overview")
    } catch (err: any) {
      console.error("Failed to reset seen:", err)
      message.error(
        t("watchlists:sources.seen.resetError", "Failed to reset seen data")
      )
    } finally {
      setResetting(false)
    }
  }

  const handleToggleWebSub = async () => {
    if (!sourceId || !isCurrentAccount() || webSubMutating) return
    setWebSubMutating(true)
    try {
      if (webSubSubscribed) {
        await unsubscribeFeedWebSub(sourceId)
        message.success("Unsubscribed from WebSub push delivery")
      } else {
        await subscribeFeedWebSub(sourceId)
        message.success("Subscribed to WebSub push delivery")
      }
      await invalidateWatchlists("source-websub", "sources")
    } catch (err: any) {
      console.error("Failed to update WebSub subscription:", err)
      message.error(formatWebSubErrorMessage(err))
    } finally {
      setWebSubMutating(false)
    }
  }

  const consecErrors = stats?.consec_errors ?? source?.consec_errors ?? 0
  const lastSuccessAt = stats?.last_success_at ?? source?.last_success_at ?? null

  const backoffStatus = (): { variant: BadgeVariant; label: string } => {
    if (!stats) return { variant: "secondary", label: "-" }
    const sourceStatusNorm = String(source?.status || "").trim().toLowerCase()
    const consec = stats.consec_not_modified ?? 0
    if (sourceStatusNorm.startsWith("paused")) {
      return { variant: "warning", label: t("watchlists:sources.seen.pausedBackoff", "Paused after errors") }
    }
    if (consecErrors > 0 && (stats.defer_until || sourceStatusNorm.startsWith("error"))) {
      return {
        variant: "danger",
        label: t("watchlists:sources.seen.errorBackoff", "Error backoff ({{n}})", { n: consecErrors })
      }
    }
    if (!stats.defer_until && consec === 0) {
      return { variant: "success", label: t("watchlists:sources.seen.noBackoff", "None") }
    }
    if (consec >= 5) {
      return { variant: "info", label: `Quiet feed (304 × ${consec})` }
    }
    if (consec > 0) {
      return { variant: "warning", label: t("watchlists:sources.seen.activeBackoff", "Active ({{n}})", { n: consec }) }
    }
    return { variant: "info", label: t("watchlists:sources.seen.deferredBackoff", "Deferred") }
  }

  const title = source
    ? t("watchlists:sources.health.titleNamed", "Feed health: {{name}}", { name: source.name })
    : t("watchlists:sources.seenInfo", "Feed health")
  const drawerWidth = isConstrained ? "100%" : 520
  const statusInfo = backoffStatus()
  const showHeaderEditButton = Boolean(onEdit && sourceId != null && !(source && onResume))

  return (
    <Drawer
      rootClassName="watchlists-portal"
      title={title}
      placement="right"
      onClose={onClose}
      open={open}
      size={drawerWidth}
      styles={{ wrapper: { width: drawerWidth } }}
      extra={
        showHeaderEditButton && onEdit && sourceId != null ? (
          <Button size="small" onClick={() => onEdit(sourceId)}>
            {t("watchlists:runs.sources.edit", "Edit feed")}
          </Button>
        ) : undefined
      }
    >
      {source && onResume && (
        <SourceHealthSummary
          source={source}
          onResume={onResume}
          onEdit={onEdit ? (s) => onEdit(s.id) : undefined}
        />
      )}
      {loading ? (
        <div className="flex items-center justify-center py-12">
          <Spin size="large" />
        </div>
      ) : error ? (
        <Alert
          variant="error"
          title={error}
          className="mb-4"
          data-testid="alert-error"
        />
      ) : stats ? (
        <div className="space-y-6">
          {/* Stats section */}
          <Descriptions column={1} size="small" bordered>
            <Descriptions.Item label={t("watchlists:sources.seen.seenCount", "Seen Count")}>
              {stats.seen_count}
            </Descriptions.Item>
            <Descriptions.Item label={t("watchlists:sources.seen.latestSeen", "Latest Seen")}>
              {stats.latest_seen_at
                ? formatRelativeTime(stats.latest_seen_at, t)
                : t("watchlists:sources.seen.never", "Never")}
            </Descriptions.Item>
            <Descriptions.Item label={t("watchlists:sources.health.lastSuccess", "Last successful check")}>
              {lastSuccessAt
                ? formatRelativeTime(lastSuccessAt, t)
                : t("watchlists:sources.seen.never", "Never")}
            </Descriptions.Item>
            <Descriptions.Item label={t("watchlists:sources.health.failedChecks", "Failed checks in a row")}>
              {consecErrors > 0 ? (
                <Badge variant="danger" data-testid="source-seen-consec-errors">
                  {consecErrors}
                </Badge>
              ) : (
                <span data-testid="source-seen-consec-errors">0</span>
              )}
            </Descriptions.Item>
            <Descriptions.Item label={t("watchlists:sources.seen.backoffStatus", "Backoff Status")}>
              <Badge variant={statusInfo.variant} data-testid="source-seen-backoff-badge">
                {statusInfo.label}
              </Badge>
            </Descriptions.Item>
          </Descriptions>

          {/* Backoff details */}
          {(stats.defer_until || (stats.consec_not_modified ?? 0) > 0) && (
            <Descriptions
              column={1}
              size="small"
              bordered
              title={t("watchlists:sources.seen.backoffDetails", "Backoff Details")}
            >
              <Descriptions.Item label={t("watchlists:sources.seen.deferUntil", "Defer Until")}>
                {stats.defer_until
                  ? formatRelativeTime(stats.defer_until, t)
                  : "-"}
              </Descriptions.Item>
              <Descriptions.Item label={t("watchlists:sources.seen.consecNotModified", "Consecutive Not Modified")}>
                {stats.consec_not_modified ?? 0}
              </Descriptions.Item>
            </Descriptions>
          )}

          {/* WebSub Push Delivery */}
          {webSubEligible && (
            <div
              className="rounded-lg border border-border bg-surface p-3 space-y-2"
              data-testid="source-websub-section"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-sm font-medium">WebSub Push Delivery</div>
                <Badge
                  variant={getWebSubBadgeVariant(webSubStatus?.state)}
                  data-testid="source-websub-state"
                >
                  {webSubStatus?.state || "Not subscribed"}
                </Badge>
              </div>
              <div className="text-xs text-text-muted">
                Push updates deliver to Reading List only; scheduled Watchlists monitors continue polling normally.
              </div>
              {webSubQuery.error ? (
                <div className="text-xs text-text-muted">
                  WebSub status unavailable for this feed.
                </div>
              ) : (
                <>
                  {webSubStatus?.hub_url && (
                    <div className="text-xs text-text-muted break-all">
                      Hub: {webSubStatus.hub_url}
                    </div>
                  )}
                  {webSubStatus?.expires_at && (
                    <div className="text-xs text-text-muted">
                      Lease expires: {formatRelativeTime(webSubStatus.expires_at, t)}
                    </div>
                  )}
                  {webSubStatus?.last_push_at && (
                    <div className="text-xs text-text-muted">
                      Last push: {formatRelativeTime(webSubStatus.last_push_at, t)}
                    </div>
                  )}
                  <div className="pt-1">
                    <Button
                      size="small"
                      type={webSubSubscribed ? "default" : "primary"}
                      danger={webSubSubscribed}
                      loading={webSubMutating || webSubQuery.isFetching}
                      onClick={() => void handleToggleWebSub()}
                      data-testid="source-websub-toggle-btn"
                    >
                      {webSubSubscribed ? "Unsubscribe" : "Subscribe"}
                    </Button>
                  </div>
                </>
              )}
            </div>
          )}

          {/* Recent keys */}
          {stats.recent_keys.length > 0 && (
            <div>
              <div className="text-sm font-medium mb-2">
                {t("watchlists:sources.seen.recentKeys", "Recent Keys ({{count}})", {
                  count: stats.recent_keys.length
                })}
              </div>
              <div className="max-h-48 overflow-auto rounded border border-border p-2">
                {stats.recent_keys.map((key, idx) => (
                  <div
                    key={idx}
                    className="text-xs font-mono py-0.5 border-b border-border last:border-b-0 truncate"
                    title={key}
                  >
                    {key}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Reset controls */}
          <div className="space-y-3">
            <div className="text-sm font-medium">
              {t("watchlists:sources.seen.resetControls", "Reset Controls")}
            </div>
            <Space>
              <Popconfirm
                title={t("watchlists:sources.seen.clearConfirm", "Clear all seen items for this source?")}
                onConfirm={() => handleReset(false)}
                okText={t("common:yes", "Yes")}
                cancelText={t("common:no", "No")}
              >
                <Button loading={resetting} data-testid="clear-seen-btn">
                  {t("watchlists:sources.seen.clearSeen", "Clear Seen Items")}
                </Button>
              </Popconfirm>
              <Popconfirm
                title={t("watchlists:sources.seen.clearAllConfirm", "Clear seen items AND reset backoff state?")}
                onConfirm={() => handleReset(true)}
                okText={t("common:yes", "Yes")}
                cancelText={t("common:no", "No")}
              >
                <Button danger loading={resetting} data-testid="clear-all-btn">
                  {t("watchlists:sources.seen.clearAll", "Clear All + Reset Backoff")}
                </Button>
              </Popconfirm>
              <Button
                icon={<RefreshCw className="h-4 w-4" aria-hidden />}
                aria-label={t("common:refresh", "Refresh")}
                onClick={loadStats}
                loading={loading}
              />
            </Space>
          </div>

          {/* Admin section */}
          {isAdmin && (
            <div className="border-t border-border pt-4 space-y-3">
              <div className="text-sm font-medium">
                {t("watchlists:sources.seen.adminSection", "Admin: Inspect Other User")}
              </div>
              <Space>
                <InputNumber
                  aria-label={t("watchlists:sources.seen.targetUserId", "User ID")}
                  placeholder={t("watchlists:sources.seen.targetUserId", "User ID")}
                  value={targetUserId}
                  onChange={(val) => setTargetUserId(val)}
                  min={1}
                  data-testid="target-user-input"
                />
                <Button onClick={loadStats} data-testid="load-target-btn">
                  {t("watchlists:sources.seen.loadUser", "Load")}
                </Button>
              </Space>
            </div>
          )}
        </div>
      ) : null}
    </Drawer>
  )
}
