import React from "react"
import { Card, Skeleton, Tooltip, Typography } from "antd"
import { Info } from "lucide-react"
import { useTranslation } from "react-i18next"
import type { FlashcardAnalyticsSummary } from "@/services/flashcards"

const { Text } = Typography

interface ReviewAnalyticsSummaryProps {
  summary: FlashcardAnalyticsSummary | null | undefined
  isLoading?: boolean
  selectedDeckId?: number | null
}

const formatPercent = (value?: number | null): string => {
  if (typeof value !== "number" || Number.isNaN(value)) return "—"
  return `${value.toFixed(1)}%`
}

const formatAnswerTime = (value?: number | null): string => {
  if (typeof value !== "number" || Number.isNaN(value)) return "—"
  return `${(value / 1000).toFixed(1)}s`
}

export const ReviewAnalyticsSummary: React.FC<ReviewAnalyticsSummaryProps> = ({
  summary,
  isLoading = false
}) => {
  const { t } = useTranslation(["option"])

  if (isLoading && !summary) {
    return (
      <Card size="small" className="mb-4">
        <Skeleton active paragraph={{ rows: 2 }} />
      </Card>
    )
  }

  if (!summary) return null

  const utcNotice = t("option:flashcards.analyticsDayBoundary", {
    defaultValue:
      "Daily statistics and study streak use UTC days, starting at midnight UTC. Recent sessions show dates in your local time."
  })

  return (
    <Card size="small" className="mb-4" data-testid="flashcards-review-analytics-summary">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <div className="rounded border border-border p-2">
          <div className="flex items-center justify-between gap-1">
            <Text type="secondary" className="block text-xs">
              {t("option:flashcards.reviewedToday", { defaultValue: "Reviewed today" })}
            </Text>
            <Tooltip title={utcNotice}>
              <button
                type="button"
                aria-label={utcNotice}
                className="inline-flex items-center text-text-muted hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus rounded"
              >
                <Info className="size-3.5" aria-hidden="true" />
              </button>
            </Tooltip>
          </div>
          <Text strong className="text-lg">
            {summary.reviewed_today}
          </Text>
        </div>
        <div className="rounded border border-border p-2">
          <Text type="secondary" className="block text-xs">
            {t("option:flashcards.retentionRate", { defaultValue: "Retention rate" })}
          </Text>
          <Text strong className="text-lg">
            {formatPercent(summary.retention_rate_today)}
          </Text>
        </div>
        <div className="rounded border border-border p-2">
          <Text type="secondary" className="block text-xs">
            {t("option:flashcards.lapseRate", { defaultValue: "Lapse rate" })}
          </Text>
          <Text strong className="text-lg">
            {formatPercent(summary.lapse_rate_today)}
          </Text>
        </div>
        <div className="rounded border border-border p-2">
          <Text type="secondary" className="block text-xs">
            {t("option:flashcards.averageAnswerTime", {
              defaultValue: "Avg answer time"
            })}
          </Text>
          <Text strong className="text-lg">
            {formatAnswerTime(summary.avg_answer_time_ms_today)}
          </Text>
        </div>
        <div className="rounded border border-border p-2">
          <Text type="secondary" className="block text-xs">
            {t("option:flashcards.studyStreak", { defaultValue: "Study streak" })}
          </Text>
          <Text strong className="text-lg">
            {t("option:flashcards.studyStreakDays", {
              defaultValue: "{count, plural, one {# day} other {# days}}",
              count: summary.study_streak_days
            })}
          </Text>
        </div>
      </div>
    </Card>
  )
}

export default ReviewAnalyticsSummary
