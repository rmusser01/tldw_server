import React from "react"
import { InputNumber, Select, Switch } from "antd"
import type { TFunction } from "i18next"
import type { ClaimCluster } from "@/types/watchlists"
import { WatchlistsHelpTooltip } from "../shared"
import type { DurationInputValue, DurationUnit } from "./duration-utils"

export interface MonitorTrackedTopicsSectionProps {
  t: TFunction
  availableClaimClusters: ClaimCluster[]
  subscribedClusterIds: number[]
  clusterMutatingIds: number[]
  onToggleClusterSubscription: (clusterId: number, subscribe: boolean) => void
}

export const MonitorTrackedTopicsSection: React.FC<MonitorTrackedTopicsSectionProps> = ({
  t,
  availableClaimClusters,
  subscribedClusterIds,
  clusterMutatingIds,
  onToggleClusterSubscription
}) => (
  <div className="space-y-3" data-testid="job-form-tracked-topics">
    <div className="text-xs text-text-muted">
      {t(
        "watchlists:settings.clusters.help",
        "A tracked topic groups similar statements found across your feeds. Turn a tracked topic on for a monitor to include it in that monitor's briefings."
      )}
    </div>
    {availableClaimClusters.length === 0 ? (
      <div className="rounded-md border border-dashed border-border p-3 text-xs text-text-muted">
        {t(
          "watchlists:settings.clusters.empty",
          "No tracked topics yet. They appear as your monitors collect updates."
        )}
      </div>
    ) : (
      <div className="space-y-2 max-h-56 overflow-y-auto pr-1">
        {availableClaimClusters.map((cluster) => {
          const isSubscribed = subscribedClusterIds.includes(cluster.id)
          const busy = clusterMutatingIds.includes(cluster.id)
          const label =
            cluster.summary?.trim() ||
            cluster.canonical_claim_text?.trim() ||
            `#${cluster.id}`
          return (
            <div
              key={cluster.id}
              className="flex items-start justify-between gap-3 rounded-md border border-border bg-surface p-2.5"
            >
              <div className="min-w-0 flex-1">
                <div className="text-sm font-medium text-text break-words">{label}</div>
                <div className="text-xs text-text-muted">
                  {typeof cluster.member_count === "number"
                    ? `${cluster.member_count} related claims`
                    : `Topic #${cluster.id}`}
                </div>
              </div>
              <Switch
                size="small"
                checked={isSubscribed}
                loading={busy}
                aria-label={`Track topic: ${label}`}
                onChange={(checked) => onToggleClusterSubscription(cluster.id, checked)}
              />
            </div>
          )
        })}
      </div>
    )}
  </div>
)

export interface MonitorRetentionSectionProps {
  t: TFunction
  retentionDefaultDuration: DurationInputValue
  onRetentionDefaultDurationChange: React.Dispatch<React.SetStateAction<DurationInputValue>>
  retentionDefaultSeconds: number | null
  retentionTemporaryDuration: DurationInputValue
  onRetentionTemporaryDurationChange: React.Dispatch<React.SetStateAction<DurationInputValue>>
  retentionTemporarySeconds: number | null
  retentionUnitOptions: Array<{ value: DurationUnit; label: string }>
}

export const MonitorRetentionSection: React.FC<MonitorRetentionSectionProps> = ({
  t,
  retentionDefaultDuration,
  onRetentionDefaultDurationChange,
  retentionDefaultSeconds,
  retentionTemporaryDuration,
  onRetentionTemporaryDurationChange,
  retentionTemporarySeconds,
  retentionUnitOptions
}) => (
  <div className="rounded-lg border border-border p-3">
    <div className="mb-3 flex items-center gap-1 text-sm font-medium">
      {t("watchlists:jobs.form.retentionDefaults", "Retention defaults")}
      <WatchlistsHelpTooltip topic="ttl" />
    </div>
    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
      <div>
        <div className="mb-1 text-xs text-text-muted">
          {t("watchlists:jobs.form.retentionDefault", "Default retention")}
        </div>
        <div className="grid grid-cols-[1fr_140px] gap-2">
          <InputNumber
            min={0}
            precision={0}
            aria-label={t("watchlists:jobs.form.retentionDefault", "Default retention")}
            value={retentionDefaultDuration.value}
            onChange={(value) =>
              onRetentionDefaultDurationChange((prev) => ({
                ...prev,
                value: typeof value === "number" && value >= 0 ? Math.floor(value) : null
              }))
            }
            className="w-full"
            placeholder={t("watchlists:jobs.form.retentionDefaultPlaceholder", "Server default")}
          />
          <Select
            aria-label={t("watchlists:jobs.form.retentionDefaultUnit", "Default retention unit")}
            value={retentionDefaultDuration.unit}
            onChange={(unit: DurationUnit) =>
              onRetentionDefaultDurationChange((prev) => ({ ...prev, unit }))
            }
            options={retentionUnitOptions}
          />
        </div>
        {typeof retentionDefaultSeconds === "number" && (
          <div className="mt-1 text-xs text-text-muted">
            {t(
              "watchlists:jobs.form.retentionDefaultPreview",
              "Saved internally as {{seconds}} seconds",
              { seconds: retentionDefaultSeconds }
            )}
          </div>
        )}
      </div>
      <div>
        <div className="mb-1 text-xs text-text-muted">
          {t("watchlists:jobs.form.retentionTemporary", "Temporary retention")}
        </div>
        <div className="grid grid-cols-[1fr_140px] gap-2">
          <InputNumber
            min={0}
            precision={0}
            aria-label={t("watchlists:jobs.form.retentionTemporary", "Temporary retention")}
            value={retentionTemporaryDuration.value}
            onChange={(value) =>
              onRetentionTemporaryDurationChange((prev) => ({
                ...prev,
                value: typeof value === "number" && value >= 0 ? Math.floor(value) : null
              }))
            }
            className="w-full"
            placeholder={t(
              "watchlists:jobs.form.retentionTemporaryPlaceholder",
              "Server temporary default"
            )}
          />
          <Select
            aria-label={t("watchlists:jobs.form.retentionTemporaryUnit", "Temporary retention unit")}
            value={retentionTemporaryDuration.unit}
            onChange={(unit: DurationUnit) =>
              onRetentionTemporaryDurationChange((prev) => ({ ...prev, unit }))
            }
            options={retentionUnitOptions}
          />
        </div>
        {typeof retentionTemporarySeconds === "number" && (
          <div className="mt-1 text-xs text-text-muted">
            {t(
              "watchlists:jobs.form.retentionTemporaryPreview",
              "Saved internally as {{seconds}} seconds",
              { seconds: retentionTemporarySeconds }
            )}
          </div>
        )}
      </div>
    </div>
    <div className="mt-2 text-xs text-text-muted">
      {t(
        "watchlists:jobs.form.retentionHint",
        "Set 0 for no expiry. Leave blank to use server defaults. Values are converted safely to seconds when saved."
      )}
    </div>
  </div>
)
