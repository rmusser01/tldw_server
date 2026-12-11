import { CheckCircle2 } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Link } from "react-router-dom"
import { useMissionCards } from "./hooks/useMissionCards"

export function GettingStartedSection() {
  const { t } = useTranslation()
  const { gettingStartedCards, completedCount, totalCount, allComplete } = useMissionCards()

  // Auto-hide when all milestones complete
  if (allComplete || gettingStartedCards.length === 0) return null

  return (
    <section data-testid="getting-started-section" className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-2">
        <h2 className="m-0 text-base font-semibold text-text">
          {t("companionHome.gettingStarted.title", "Getting Started")}
        </h2>
        <span className="text-xs font-medium text-text-muted">
          {t("companionHome.gettingStarted.progress", "{{completed}} of {{total}} complete", {
            completed: completedCount,
            total: totalCount
          })}
        </span>
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {gettingStartedCards.map((card) => {
          const Icon = card.icon
          return (
            <Link
              key={card.id}
              to={card.href}
              data-testid={`mission-card-${card.id}`}
              className={`flex items-start gap-3 rounded-xl border border-border bg-surface p-3.5 no-underline transition-colors hover:border-primary/40 hover:bg-surface2/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                card.isCompleted ? "opacity-65" : ""
              }`}
            >
              <div className={`mt-0.5 shrink-0 ${card.isCompleted ? "text-success" : "text-primary"}`}>
                {card.isCompleted ? <CheckCircle2 size={18} aria-hidden="true" /> : <Icon size={18} aria-hidden="true" />}
              </div>
              <div className="min-w-0 flex-1">
                <div className={`text-sm font-medium ${card.isCompleted ? "line-through text-text-muted" : "text-text"}`}>
                  {card.title}
                </div>
                <div className="mt-0.5 line-clamp-2 text-xs text-text-muted">
                  {card.description}
                </div>
              </div>
            </Link>
          )
        })}
      </div>
    </section>
  )
}
