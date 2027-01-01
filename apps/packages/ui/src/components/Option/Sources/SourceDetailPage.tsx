import React from "react"
import { Button, Space, Spin, Tag, Typography } from "antd"
import { useTranslation } from "react-i18next"
import { Link } from "react-router-dom"

import { PageShell } from "@/components/Common/PageShell"
import { Alert } from "@/components/ui/primitives"
import { buildCapabilityState, getCapabilityErrorStatus, RecoveryCallout } from "@/components/ui/state"
import {
  useIngestionSourceDetailQuery,
  useIngestionSourceItemsQuery,
  useReattachIngestionSourceItemMutation,
  useSyncIngestionSourceMutation,
  useUploadIngestionSourceArchiveMutation
} from "@/hooks/use-ingestion-sources"
import { SourceForm } from "./SourceForm"
import { SourceItemsTable, type SourceItemsFilter } from "./SourceItemsTable"
import { SourceCursorPagination, useSourcePageHistory } from "./SourceCursorPagination"
import { SourceStatusPanels } from "./SourceStatusPanels"

type SourceDetailPageProps = {
  sourceId: string
  mode?: "user" | "admin"
}

const matchesFilter = (syncStatus: string, filter: SourceItemsFilter): boolean => {
  if (filter === "detached") {
    return syncStatus === "conflict_detached"
  }
  if (filter === "degraded") {
    return syncStatus.includes("degraded")
  }
  return true
}

type SourceQueryErrorProps = {
  error: Error
  items?: boolean
  cached: boolean
  onRetry: () => void
}

function SourceQueryError({ error, items = false, cached, onRetry }: SourceQueryErrorProps) {
  const { t } = useTranslation(["sources", "common"])
  const missing = getCapabilityErrorStatus(error) === 404
  const state = buildCapabilityState({
    featureName: items ? t("sources:items.title", "Tracked items") : t("sources:detail.title", "Source details"),
    capabilityName: "ingestion source management",
    method: "GET",
    error,
  })
  let message = state.message
  if (missing) {
    message = t("sources:detail.notFoundMessage", "This source is no longer available to this account.")
  } else if (cached) {
    message = t("sources:detail.refreshError", "Showing the last loaded data. Try again to refresh it.")
  } else if (state.state === "error") {
    message = t("sources:detail.retryMessage", "Try again to load the latest data from the server.")
  }
  return (
    <RecoveryCallout
      {...state}
      title={missing ? t("sources:detail.notFound", "Source not found") : state.title}
      message={message}
      primaryAction={{ label: t("common:actions.retry", "Try again"), onClick: onRetry }}
    />
  )
}

function TrackedItems({ sourceId }: { sourceId: string }) {
  const { t } = useTranslation(["sources"])
  const [filter, setFilter] = React.useState<SourceItemsFilter>("all")
  const history = useSourcePageHistory()
  const [serverFilter, setServerFilter] = React.useState<string>()
  const query = useIngestionSourceItemsQuery(
    sourceId,
    history.cursor || serverFilter ? { cursor: history.cursor, sync_status: serverFilter } : undefined
  )
  const selectFilter = (next: SourceItemsFilter) => {
    if (query.data?.next_cursor !== undefined) {
      history.reset()
      setServerFilter(next === "detached" ? "conflict_detached" : next === "degraded" ? "degraded" : undefined)
    }
    setFilter(next)
  }
  const reattach = useReattachIngestionSourceItemMutation(sourceId)
  const data = query.data
  const items = React.useMemo(
    () => data?.items.filter(item => matchesFilter(item.sync_status, filter)) ?? [],
    [data, filter]
  )
  return (
    <div className="space-y-3">
      <Typography.Title level={4} className="!mb-0">
        {t("sources:items.title", "Tracked items")}
      </Typography.Title>
      {query.error && (
        <SourceQueryError items error={query.error} cached={Boolean(data)} onRetry={() => void query.refetch()} />
      )}
      {!data && !query.error && (
        <div role="status" aria-label={t("sources:items.loading", "Loading tracked items")}><Spin /></div>
      )}
      {data && (
        <SourceItemsTable
          items={items}
          filter={filter}
          onFilterChange={selectFilter}
          serverPaged={data.next_cursor !== undefined}
          onReattach={itemId => reattach.mutate(itemId)}
          isReattaching={reattach.isPending}
        />
      )}
      <SourceCursorPagination
          history={history}
          nextCursor={data?.next_cursor}
          empty={data?.items.length === 0}
        />
      {reattach.isError && (
        <Alert variant="error" title={t("sources:items.reattachError", "Could not reattach this item. Try again.")} />
      )}
    </div>
  )
}

export const SourceDetailPage: React.FC<SourceDetailPageProps> = ({
  sourceId,
  mode = "user"
}) => {
  const { t } = useTranslation(["sources", "common"])
  const fileInputRef = React.useRef<HTMLInputElement | null>(null)

  const detailQuery = useIngestionSourceDetailQuery(sourceId, undefined, {
    refetchInterval: 2000
  })
  const syncMutation = useSyncIngestionSourceMutation()
  const uploadMutation = useUploadIngestionSourceArchiveMutation(sourceId)
  const detail = detailQuery.data
  const detailError = detailQuery.error && (
    <SourceQueryError error={detailQuery.error} cached={Boolean(detail)} onRetry={() => void detailQuery.refetch()} />
  )

  if (!detail) {
    return (
      <PageShell className="py-6" maxWidthClassName="max-w-6xl">
        {detailError || (sourceId && (
          <div className="flex justify-center py-10" role="status" aria-label={t("sources:detail.loading", "Loading source details")}>
            <Spin />
          </div>
        ))}
        <Link to="/sources">{t("sources:actions.back", "Back to sources")}</Link>
      </PageShell>
    )
  }

  return (
    <PageShell className="space-y-6 py-6" maxWidthClassName="max-w-6xl">
      {detailError}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
        <div className="space-y-2">
          <div className="flex items-center gap-2">
            <Typography.Title level={2} className="!mb-0">
              {typeof detail.config?.label === "string" &&
              detail.config.label.length > 0
                ? detail.config.label
                : `${detail.source_type} ${detail.id}`}
            </Typography.Title>
            {mode === "admin" ? <Tag color="gold">Admin view</Tag> : null}
          </div>
          <Typography.Text type="secondary">
            {`${detail.source_type} -> ${detail.sink_type} (${detail.policy})`}
          </Typography.Text>
          <SourceStatusPanels source={detail} />
        </div>

        <Space wrap>
          <Button
            type="primary"
            onClick={() => {
              void syncMutation.mutateAsync(sourceId)
            }}
            loading={Boolean(
              (syncMutation as { isPending?: boolean }).isPending
            )}>
            {t("sources:actions.sync", "Sync now")}
          </Button>
          {detail.source_type === "archive_snapshot" ? (
            <>
              <Button onClick={() => fileInputRef.current?.click()}>
                {t("sources:actions.uploadArchive", "Upload archive")}
              </Button>
              <input
                ref={fileInputRef}
                type="file"
                className="hidden"
                onChange={(event) => {
                  const file = event.target.files?.[0]
                  if (file) {
                    void uploadMutation.mutateAsync(file)
                    event.currentTarget.value = ""
                  }
                }}
              />
            </>
          ) : null}
        </Space>
      </div>

      {detail.last_error ? (
        <Alert variant="error" title={detail.last_error} />
      ) : null}

      {detail.last_successful_snapshot_id ? (
        <Alert
          variant="info"
          title="Source identity is locked after the first successful sync."
        />
      ) : null}

      <div className="rounded-2xl border border-border/70 bg-surface/80 p-4">
        <SourceForm mode="edit" source={detail} />
      </div>

      <TrackedItems key={sourceId} sourceId={sourceId} />
    </PageShell>
  )
}
