import React from "react"
import { Button, Collapse } from "antd"
import type { CollapseProps } from "antd"
import { ChevronRight } from "lucide-react"
import type { TFunction } from "i18next"
import type { WatchlistFilter } from "@/types/watchlists"
import { Badge } from "@/components/ui/primitives/Badge"
import { tagColorToBadgeVariant } from "../shared/StatusTag"
import { CronDisplay } from "../shared"
import { FilterBuilder } from "./FilterBuilder"
import type { FilterPreviewOutcome } from "./filter-preview"

export type MonitorBasicStepId = "scope" | "schedule" | "output" | "review"

export interface MonitorConfidenceRisk {
  id: string
  level: "blocking" | "warning"
  message: string
}

export interface MonitorLiveSummaryCardProps {
  t: TFunction
  watchedName: string | undefined
  scopeSummary: string
  schedule: string | null | undefined
  filtersCount: number
  scopeSummaryLines: string[]
  filterPreviewSummaryText: string
  outputScheduleSummaryText: string
  outputTemplateName: string | undefined
  deliverySummaryText: string
  audioSummaryText: string
  hasHiddenAdvancedInBasic: boolean
}

export const MonitorLiveSummaryCard: React.FC<MonitorLiveSummaryCardProps> = ({
  t,
  watchedName,
  scopeSummary,
  schedule,
  filtersCount,
  scopeSummaryLines,
  filterPreviewSummaryText,
  outputScheduleSummaryText,
  outputTemplateName,
  deliverySummaryText,
  audioSummaryText,
  hasHiddenAdvancedInBasic
}) => (
  <details
    className="group mt-3 rounded-lg border border-border bg-surface/80"
    data-testid="job-form-live-summary"
  >
    <summary className="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs [&::-webkit-details-marker]:hidden">
      <span className="inline-flex items-center gap-1.5 font-medium text-text">
        <ChevronRight
          className="h-3.5 w-3.5 shrink-0 text-text-subtle transition-transform group-open:rotate-90"
          aria-hidden="true"
        />
        <span>{t("watchlists:jobs.form.liveSummaryTitle", "Live setup summary")}</span>
      </span>
      <span className="truncate text-text-muted">
        {scopeSummary}
        {" · "}
        {deliverySummaryText}
      </span>
    </summary>
    <div className="space-y-2 border-t border-border px-3 py-2.5">
      <div className="text-xs text-text-muted" data-testid="job-form-summary-name">
        {t("watchlists:jobs.form.liveSummary.name", "Monitor")}:{" "}
        {String(watchedName || "").trim() || t("watchlists:jobs.form.liveSummary.unnamed", "Untitled monitor")}
      </div>
      <div className="grid grid-cols-1 gap-2 text-xs text-text-muted md:grid-cols-3">
        <div>
          <div className="font-medium text-text">{t("watchlists:jobs.form.liveSummary.scope", "Scope")}</div>
          <div data-testid="job-form-summary-scope">{scopeSummary}</div>
        </div>
        <div>
          <div className="font-medium text-text">{t("watchlists:jobs.form.liveSummary.schedule", "Schedule")}</div>
          <div data-testid="job-form-summary-schedule">
            {schedule ? (
              <CronDisplay expression={schedule} showIcon={false} />
            ) : (
              t("watchlists:jobs.form.liveSummary.notScheduled", "Not scheduled")
            )}
          </div>
        </div>
        <div>
          <div className="font-medium text-text">{t("watchlists:jobs.form.liveSummary.filters", "Filters")}</div>
          <div data-testid="job-form-summary-filters">
            {filtersCount > 0
              ? t("watchlists:jobs.form.liveSummary.filtersConfigured", "{{count}} filters configured", {
                  count: filtersCount
                })
              : t("watchlists:jobs.form.liveSummary.noFilters", "No filters configured")}
          </div>
        </div>
      </div>
      <div className="text-xs text-text-muted" data-testid="job-form-summary-scope-lines">
        {scopeSummaryLines.join(" · ")}
      </div>
      <div className="text-xs text-text-muted" data-testid="job-form-summary-preview">
        {filterPreviewSummaryText}
      </div>
      <div className="text-xs text-text-muted" data-testid="job-form-summary-output">
        {t("watchlists:jobs.form.liveSummary.output", "Output")}:{" "}
        {outputScheduleSummaryText}
        {" • "}
        {t("watchlists:jobs.form.liveSummary.outputTemplate", "Template")}:{" "}
        {outputTemplateName || t("watchlists:jobs.form.defaultTemplateVersionAuto", "Latest")}
      </div>
      <div className="text-xs text-text-muted" data-testid="job-form-summary-delivery">
        {t("watchlists:jobs.form.liveSummary.delivery", "Delivery")}: {deliverySummaryText}
      </div>
      <div className="text-xs text-text-muted" data-testid="job-form-summary-audio">
        {t("watchlists:jobs.form.liveSummary.audio", "Audio briefing")}: {audioSummaryText}
      </div>
      {hasHiddenAdvancedInBasic && (
        <div className="text-xs text-text-muted" data-testid="job-form-summary-hidden-advanced">
          {t(
            "watchlists:jobs.form.liveSummary.hiddenAdvanced",
            "Advanced settings are active and hidden in Basic mode."
          )}
        </div>
      )}
    </div>
  </details>
)

export interface MonitorConfidencePanelProps {
  t: TFunction
  confidenceStatusColor: string
  confidenceStatusLabel: string
  confidenceCompletedChecks: number
  totalConfidenceChecks: number
  confidenceRisks: MonitorConfidenceRisk[]
}

export const MonitorConfidencePanel: React.FC<MonitorConfidencePanelProps> = ({
  t,
  confidenceStatusColor,
  confidenceStatusLabel,
  confidenceCompletedChecks,
  totalConfidenceChecks,
  confidenceRisks
}) => (
  <div
    className="mt-2.5 rounded-lg border border-border bg-surface px-3 py-2 space-y-1.5"
    data-testid="job-form-confidence-panel"
  >
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="font-medium text-text">
          {t("watchlists:jobs.form.confidenceTitle", "Configuration confidence")}
        </span>
        <span className="text-text-muted" data-testid="job-form-confidence-checks">
          {t(
            "watchlists:jobs.form.confidenceChecks",
            "{{complete}}/{{total}} checks complete",
            {
              complete: confidenceCompletedChecks,
              total: totalConfidenceChecks
            }
          )}
        </span>
        {confidenceRisks.length === 0 && (
          <span className="text-text-muted" data-testid="job-form-confidence-no-risks">
            · {t("watchlists:jobs.form.confidenceNoRisks", "No unresolved risks.")}
          </span>
        )}
      </div>
      <Badge variant={tagColorToBadgeVariant(confidenceStatusColor)} size="sm" data-testid="job-form-confidence-status">
        {confidenceStatusLabel}
      </Badge>
    </div>
    {confidenceRisks.length > 0 && (
      <div className="space-y-1 border-t border-border/70 pt-1.5">
        {confidenceRisks.map((risk) => (
          <div
            key={risk.id}
            className="text-xs text-text-muted"
            data-testid={`job-form-confidence-risk-${risk.id}`}
          >
            {risk.message}
          </div>
        ))}
      </div>
    )}
  </div>
)

export interface MonitorBasicStepperProps {
  t: TFunction
  basicStep: MonitorBasicStepId
  basicStepIndex: number
  basicStepOptions: Array<{ id: MonitorBasicStepId; label: string }>
  activeBasicCollapseItem: NonNullable<CollapseProps["items"]>[number] | null
  onGoToBasicStep: (step: MonitorBasicStepId) => void
  onBasicBack: () => void
  onBasicNext: () => void
  showBasicFilters: boolean
  onToggleBasicFilters: () => void
  filters: WatchlistFilter[]
  onFiltersChange: (filters: WatchlistFilter[]) => void
  requireInclude: boolean | null
  inheritedRequireInclude: boolean | null
  onRequireIncludeChange: (val: boolean | null) => void
  previewLoading: boolean
  filterPreviewUnavailableReason: string | null
  filterPreviewOutcome: FilterPreviewOutcome
  scopeSummary: string
  schedule: string | null | undefined
  outputScheduleSummaryText: string
  outputTemplateName: string | undefined
  audioBriefingEnabled: boolean
  deliverySummaryText: string
  hasHiddenAdvancedInBasic: boolean
}

export const MonitorBasicStepper: React.FC<MonitorBasicStepperProps> = ({
  t,
  basicStep,
  basicStepIndex,
  basicStepOptions,
  activeBasicCollapseItem,
  onGoToBasicStep,
  onBasicBack,
  onBasicNext,
  showBasicFilters,
  onToggleBasicFilters,
  filters,
  onFiltersChange,
  requireInclude,
  inheritedRequireInclude,
  onRequireIncludeChange,
  previewLoading,
  filterPreviewUnavailableReason,
  filterPreviewOutcome,
  scopeSummary,
  schedule,
  outputScheduleSummaryText,
  outputTemplateName,
  audioBriefingEnabled,
  deliverySummaryText,
  hasHiddenAdvancedInBasic
}) => (
  <div className="mt-4 space-y-3" data-testid="job-form-basic-stepper">
    <div className="flex flex-wrap gap-2">
      {basicStepOptions.map((step, index) => (
        <Button
          key={step.id}
          size="small"
          type={basicStep === step.id ? "primary" : "default"}
          onClick={() => onGoToBasicStep(step.id)}
          data-testid={`job-form-basic-step-${step.id}`}
        >
          {index + 1}. {step.label}
        </Button>
      ))}
    </div>

    {activeBasicCollapseItem && activeBasicCollapseItem.key != null ? (
      <>
        <Collapse
          items={[activeBasicCollapseItem]}
          activeKey={[String(activeBasicCollapseItem.key)]}
          className="mt-1"
          expandIconPlacement="end"
        />
        {basicStep === "scope" && (
          <div className="rounded-lg border border-border bg-surface p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-sm font-medium text-text">
                  {t("watchlists:jobs.form.basicFiltersTitle", "Optional content filters")}
                  {filters.length > 0 ? ` (${filters.length})` : ""}
                </div>
                <div className="text-xs text-text-muted">
                  {t(
                    "watchlists:jobs.form.basicFiltersHint",
                    "Include, exclude, or flag matching items without leaving Basic setup."
                  )}
                </div>
              </div>
              <Button
                size="small"
                type="default"
                aria-expanded={showBasicFilters}
                data-testid="job-form-basic-filters-toggle"
                onClick={onToggleBasicFilters}
              >
                {showBasicFilters
                  ? t("watchlists:jobs.form.basicFiltersHide", "Hide filters")
                  : t("watchlists:jobs.form.basicFiltersShow", "Configure filters")}
              </Button>
            </div>
            {showBasicFilters && (
              <div className="pt-2" data-testid="job-form-basic-filters-panel">
                <FilterBuilder
                  value={filters}
                  onChange={onFiltersChange}
                  requireInclude={requireInclude}
                  inheritedRequireInclude={inheritedRequireInclude}
                  onRequireIncludeChange={onRequireIncludeChange}
                  preview={{
                    loading: previewLoading,
                    unavailableReason: filterPreviewUnavailableReason,
                    outcome: filterPreviewOutcome
                  }}
                />
              </div>
            )}
          </div>
        )}
      </>
    ) : (
      <div
        className="rounded-lg border border-border bg-surface p-3 text-sm text-text-muted"
        data-testid="job-form-basic-review"
      >
        <div className="font-medium text-text mb-2">
          {t("watchlists:jobs.form.steps.reviewTitle", "Review monitor setup")}
        </div>
        <div>
          {t("watchlists:jobs.form.steps.reviewScope", "Scope")}: {scopeSummary}
        </div>
        <div>
          {t("watchlists:jobs.form.steps.reviewSchedule", "Schedule")}:{" "}
          {schedule ? (
            <CronDisplay expression={schedule} showIcon={false} />
          ) : (
            t("watchlists:jobs.form.liveSummary.notScheduled", "Not scheduled")
          )}
        </div>
        <div>
          {t("watchlists:jobs.form.steps.reviewOutput", "Output")}:{" "}
          {outputScheduleSummaryText}
          {" • "}
          {outputTemplateName || t("watchlists:jobs.form.defaultTemplatePlaceholder", "Select a template")}
        </div>
        <div>
          {t("watchlists:jobs.form.steps.reviewAudio", "Audio briefing")}:{" "}
          {audioBriefingEnabled
            ? t("common:enabled", "Enabled")
            : t("common:disabled", "Disabled")}
        </div>
        <div>
          {t("watchlists:jobs.form.steps.reviewDelivery", "Delivery")}: {deliverySummaryText}
        </div>
        {hasHiddenAdvancedInBasic && (
          <div className="text-xs text-text-muted mt-1">
            {t(
              "watchlists:jobs.form.liveSummary.hiddenAdvanced",
              "Advanced settings are active and hidden in Basic mode."
            )}
          </div>
        )}
      </div>
    )}

    <div className="flex items-center justify-between gap-2">
      <Button
        onClick={onBasicBack}
        disabled={basicStepIndex === 0}
        data-testid="job-form-basic-back"
      >
        {t("watchlists:jobs.form.steps.back", "Back")}
      </Button>
      {basicStep !== "review" ? (
        <Button
          type="primary"
          onClick={onBasicNext}
          data-testid="job-form-basic-next"
        >
          {t("watchlists:jobs.form.steps.next", "Next")}
        </Button>
      ) : (
        <div className="text-xs text-text-muted">
          {t(
            "watchlists:jobs.form.steps.reviewHint",
            "Use Create/Save to finalize this monitor."
          )}
        </div>
      )}
    </div>
  </div>
)
