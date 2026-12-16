import React from "react"
import { X } from "lucide-react"
import { Button } from "@/components/Common/Button"
import type {
  ModelRecommendation,
  ModelRecommendationAction
} from "./model-recommendations"

type Props = {
  t: (key: string, defaultValue: string) => string
  recommendations: ModelRecommendation[]
  showOpenInsights: boolean
  onOpenInsights: () => void
  onRunAction: (action: ModelRecommendationAction) => void
  onDismiss: (id: string) => void
  getActionLabel: (action: ModelRecommendationAction) => string
}

export const ModelRecommendationsPanel: React.FC<Props> = ({
  t,
  recommendations,
  showOpenInsights,
  onOpenInsights,
  onRunAction,
  onDismiss,
  getActionLabel
}) => {
  if (recommendations.length === 0) return null

  return (
    <div
      role="status"
      aria-live="polite"
      data-testid="model-recommendations-panel"
      className="mt-1 space-y-2 rounded-md border border-primary/30 bg-primary/10 px-2 py-2 [overflow-wrap:anywhere]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="min-w-0 text-label font-semibold uppercase text-text-muted">
          {t("playground:composer.recommendationsTitle", "Model recommendations")}
        </span>
        {showOpenInsights && (
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onOpenInsights}
            className="min-w-0 max-w-full"
          >
            <span className="min-w-0 text-caption">
              {t("playground:composer.recommendationsOpenInsights", "Open insights")}
            </span>
          </Button>
        )}
      </div>
      {recommendations.map((recommendation) => (
        <div
          key={recommendation.id}
          data-testid={`model-recommendation-${recommendation.id}`}
          className="flex flex-wrap items-start gap-2 rounded border border-primary/20 bg-surface/80 px-2 py-1.5"
        >
          <div className="min-w-0 flex-1 basis-36">
            <p className="text-body font-medium text-text">{recommendation.title}</p>
            <p className="mt-0.5 text-caption text-text-muted">
              {recommendation.reason}
            </p>
          </div>
          <div className="flex min-w-0 max-w-full flex-wrap items-center gap-1">
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => onRunAction(recommendation.action)}
              className="min-w-0 max-w-full"
            >
              <span className="min-w-0 text-caption">
                {getActionLabel(recommendation.action)}
              </span>
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              iconOnly
              onClick={() => onDismiss(recommendation.id)}
              ariaLabel={t(
                "playground:composer.recommendationDismiss",
                "Dismiss recommendation"
              )}
              className="shrink-0"
            >
              <X className="h-3 w-3" aria-hidden="true" />
            </Button>
          </div>
        </div>
      ))}
    </div>
  )
}
