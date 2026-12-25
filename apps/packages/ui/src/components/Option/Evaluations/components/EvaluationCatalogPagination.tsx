import { useRef } from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"

interface EvaluationCatalogPaginationProps {
  label: string
  page: number
  hasNext: boolean
  onPrevious: () => void
  onNext: () => void
}

export function EvaluationCatalogPagination({
  label,
  page,
  hasNext,
  onPrevious,
  onNext
}: EvaluationCatalogPaginationProps) {
  const { t } = useTranslation(["evaluations", "common"])
  const status = useRef<HTMLSpanElement>(null)
  if (page === 1 && !hasNext) return null
  const navigate = (change: () => void) => {
    status.current?.focus()
    change()
  }
  return (
    <nav aria-label={label} className="mt-3 flex flex-wrap items-center gap-2">
      <Button size="small" disabled={page === 1} onClick={() => navigate(onPrevious)}>
        {t("common:previous", { defaultValue: "Previous" })}
      </Button>
      <span ref={status} tabIndex={-1} aria-live="polite" className="text-sm text-text-subtle">
        {t("evaluations:catalogPage", { defaultValue: "Page {{page}}", page })}
      </span>
      <Button size="small" disabled={!hasNext} onClick={() => navigate(onNext)}>
        {t("common:next", { defaultValue: "Next" })}
      </Button>
    </nav>
  )
}
