import React from "react"
import { Button, Tag } from "antd"
import { useTranslation } from "react-i18next"
import { getSourceStatusVisual } from "../SourcesTab/sourceStatus"

interface RunSourceResultsProps {
  /** `stats.source_statuses` from a run; stored as free-form JSON, so it is validated here. */
  statuses: unknown
  onEditSource: (sourceId: number) => void
}

interface SourceResult {
  id: number | null
  name: string | null
  status: string
  error: string | null
  found: number
  ingested: number
}

const toCount = (value: unknown): number => {
  const count = Number(value)
  return Number.isFinite(count) && count > 0 ? count : 0
}

const toResult = (value: unknown): SourceResult => {
  const entry = (typeof value === "object" && value !== null ? value : {}) as Record<string, unknown>
  const id = Number(entry.source_id)
  return {
    id: Number.isInteger(id) && id > 0 ? id : null,
    name: typeof entry.name === "string" && entry.name.trim() ? entry.name : null,
    status: typeof entry.status === "string" ? entry.status : "",
    error: typeof entry.error === "string" && entry.error.trim() ? entry.error : null,
    found: toCount(entry.items_found),
    ingested: toCount(entry.items_ingested)
  }
}

const SEVERITY: Record<string, number> = { red: 0, gold: 1 }
const severity = (result: SourceResult): number =>
  SEVERITY[getSourceStatusVisual(result.status, true).color] ?? 2

/** What each source did in one run, problems first. */
export const RunSourceResults: React.FC<RunSourceResultsProps> = ({ statuses, onEditSource }) => {
  const { t } = useTranslation(["watchlists"])
  if (!Array.isArray(statuses) || statuses.length === 0) return null

  const results = statuses.map(toResult).sort((left, right) => severity(left) - severity(right))
  const ingested = results.reduce((total, result) => total + result.ingested, 0)
  const working = results.filter(
    (result) => severity(result) > 0 && !result.status.startsWith("paused")
  ).length

  return (
    <section className="space-y-2" data-testid="watchlists-run-source-results">
      <h3 className="text-sm font-medium text-text">
        {t("watchlists:runs.sources.title", "Feeds in this run")}
      </h3>
      <p className="text-sm text-text-muted">
        {t("watchlists:runs.sources.summary", "{{items}} updates from {{working}} of {{total}} sources.", {
          items: ingested,
          working,
          total: results.length
        })}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full text-start text-sm">
          <thead className="text-xs text-text-muted">
            <tr>
              <th scope="col" className="py-1 pe-3 text-start font-medium">
                {t("watchlists:runs.sources.feed", "Feed")}
              </th>
              <th scope="col" className="py-1 pe-3 text-start font-medium">
                {t("watchlists:runs.sources.result", "Result")}
              </th>
              <th scope="col" className="py-1 pe-3 text-end font-medium">
                {t("watchlists:runs.sources.collected", "Collected")}
              </th>
              <th scope="col" className="py-1">
                <span className="sr-only">{t("watchlists:runs.sources.actions", "Actions")}</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {results.map((result, index) => {
              const visual = getSourceStatusVisual(result.status, true, t)
              const name = result.name ?? t("watchlists:runs.sources.unknown", "Unknown feed")
              const sourceId = result.id
              return (
                <tr key={`${sourceId ?? "unknown"}-${index}`} className="border-t border-border align-top">
                  <td className="py-2 pe-3 text-text">{name}</td>
                  <td className="py-2 pe-3">
                    <Tag color={visual.color}>{visual.label}</Tag>
                    {result.error && <div className="mt-1 text-xs text-text-muted">{result.error}</div>}
                  </td>
                  <td className="whitespace-nowrap py-2 pe-3 text-end tabular-nums text-text-muted">
                    {t("watchlists:runs.sources.count", "{{ingested}} of {{found}}", {
                      ingested: result.ingested,
                      found: result.found
                    })}
                  </td>
                  <td className="py-2 text-end">
                    {sourceId != null && severity(result) < 2 && (
                      <Button
                        size="small"
                        aria-label={t("watchlists:runs.sources.editAria", "Edit feed: {{name}}", { name })}
                        onClick={() => onEditSource(sourceId)}
                      >
                        {t("watchlists:runs.sources.edit", "Edit feed")}
                      </Button>
                    )}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}
