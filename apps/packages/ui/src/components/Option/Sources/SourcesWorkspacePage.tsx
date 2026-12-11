import React from "react"
import { Button, Empty, Spin, Tag, Typography } from "antd"
import { useNavigate } from "react-router-dom"
import { useTranslation } from "react-i18next"

import { PageShell } from "@/components/Common/PageShell"
import {
  RecoveryCallout,
  StatePanel,
  buildCapabilityState
} from "@/components/ui/state"
import { useIngestionSourcesQuery } from "@/hooks/use-ingestion-sources"
import { useServerCapabilities } from "@/hooks/useServerCapabilities"
import { SourcesAvailabilityGate } from "./SourcesAvailabilityGate"
import { SourceCursorPagination, useSourcePageHistory } from "./SourceCursorPagination"
import { SourceListTable } from "./SourceListTable"

type SourcesWorkspacePageProps = {
  mode?: "user" | "admin"
}

export const SourcesWorkspacePage: React.FC<SourcesWorkspacePageProps> = ({
  mode = "user"
}) => {
  const { t } = useTranslation(["sources", "common", "option"])
  const navigate = useNavigate()
  const capabilityState = useServerCapabilities()
  const history = useSourcePageHistory()
  const sourcesQuery = useIngestionSourcesQuery(undefined, {
    cursor: history.cursor,
    enabled:
      !capabilityState.loading &&
      capabilityState.capabilities?.hasIngestionSources !== false
  })
  const loadErrorState = sourcesQuery.error
    ? buildCapabilityState({
        featureName: t("sources:title", "Sources"),
        capabilityName: "ingestion source management",
        endpoint: "/api/v1/ingestion-sources",
        method: "GET",
        error: sourcesQuery.error
      })
    : null
  const emptyState = {
    state: "empty" as const,
    title: t("sources:states.empty.title", "No sources yet"),
    message: t(
      "sources:states.empty.message",
      "Create a source to sync local folders or archive snapshots into tldw."
    ),
    primaryAction: {
      label: t("sources:actions.new", "New source"),
      onClick: () => navigate("/sources/new")
    }
  }

  return (
    <SourcesAvailabilityGate capabilityState={capabilityState}>
      <PageShell className="space-y-6 py-6" maxWidthClassName="max-w-6xl">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <Typography.Title level={1} className="!mb-0 !text-2xl">
                {t("sources:title", "Sources")}
              </Typography.Title>
              {mode === "admin" && <Tag color="gold">Admin view</Tag>}
            </div>
            <Typography.Paragraph type="secondary" className="!mb-0">
              {t(
                "sources:description",
                "Sync local directories, Git repositories, and archive snapshots into your notes or media library."
              )}
            </Typography.Paragraph>
            <div className="text-xs text-text-muted">
              <Button
                type="link"
                size="small"
                className="h-auto px-0 text-xs"
                data-testid="sources-watchlists-crosslink"
                onClick={() => navigate("/watchlists?tab=feeds")}
              >
                {t(
                  "sources:watchlistsCrosslink",
                  "Monitoring RSS feeds or websites? Use Watchlists"
                )}
              </Button>
            </div>
          </div>
          <Button
            type="primary"
            onClick={() => {
              navigate("/sources/new")
            }}>
            {t("sources:actions.new", "New source")}
          </Button>
        </div>

        {sourcesQuery.isLoading ? (
          <div
            className="flex justify-center py-10"
            data-testid="sources-loading-state"
            role="status"
            aria-label={t("sources:states.loading", "Loading sources")}
          >
            <Spin />
          </div>
        ) : null}

        {!sourcesQuery.isLoading && sourcesQuery.error ? (
          <RecoveryCallout
            state={loadErrorState?.state ?? "error"}
            title={loadErrorState?.title ?? "Unable to load sources"}
            message={
              loadErrorState?.message ??
              "The ingestion source overview could not be loaded."
            }
            diagnostics={loadErrorState?.diagnostics}
            primaryAction={{
              label: t("common:actions.retry", "Try again"),
              onClick: () => {
                void sourcesQuery.refetch()
              }
            }}
            secondaryActions={[
              {
                label: t("option:healthDiagnostics", "Health & diagnostics"),
                onClick: () => navigate("/settings/health")
              }
            ]}
          />
        ) : null}

        {!sourcesQuery.isLoading &&
        !sourcesQuery.error &&
        (sourcesQuery.data?.total ?? 0) === 0 ? (
          <StatePanel
            state={emptyState.state}
            title={emptyState.title}
            message={emptyState.message}
            primaryAction={emptyState.primaryAction}
          />
        ) : null}

        {!sourcesQuery.isLoading &&
        !sourcesQuery.error &&
        (sourcesQuery.data?.sources?.length ?? 0) > 0 ? (
          <SourceListTable sources={sourcesQuery.data?.sources ?? []} />
        ) : null}
        <SourceCursorPagination
          history={history}
          nextCursor={sourcesQuery.data?.next_cursor}
          empty={sourcesQuery.data?.sources.length === 0}
        />
      </PageShell>
    </SourcesAvailabilityGate>
  )
}
