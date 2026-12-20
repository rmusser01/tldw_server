import React from "react"
import { useTranslation } from "react-i18next"
import type { RadarPreview, RadarSpec } from "@/types/research-radar"
import { providerNames, radarStatus } from "../shared/radar-labels"

export function AcademicPreview({ preview, spec, onApprove }: {
  preview: RadarPreview
  spec: Omit<RadarSpec, "watchlist_id">
  onApprove: (approved: boolean) => void
}) {
  const { t } = useTranslation("watchlists")
  const samples = spec.query.providers.map(name => preview.providers[name])
  const available = samples.filter(sample => sample && ["complete", "more"].includes(sample.status)).length
  const identities = Object.entries(preview.providers.openalex?.identities ?? {})
  return (
    <section aria-live="polite" className="space-y-3 rounded-lg border border-border bg-surface2/40 p-3">
      <strong>{t("watchlists:radar.sample", "Search preview")}</strong>
      {available < samples.length && (
        <p role="alert">{available
          ? t("watchlists:radar.partialPreview", "Partial coverage. Saving keeps every selected provider.")
          : t("watchlists:radar.noCoverage", "No provider completed a preview. Check the settings and retry.")}</p>
      )}
      {spec.query.providers.map(name => {
        const sample = preview.providers[name]
        return (
          <div key={name}>
            <strong>{providerNames[name]}</strong> · {radarStatus(sample?.status ?? "", t)}
            {sample?.status === "complete" && !sample.results.length && (
              <p>{t("watchlists:radar.noSample", "No papers in this window.")}</p>
            )}
            <ul className="list-disc pl-5">
              {sample?.results.map((paper, index) => (
                <li key={index} className="break-words">
                  <span>{paper.title}</span>{" "}
                  <span className="text-xs text-text-muted">
                    {paper.aliases.doi || paper.aliases[name]} · {paper.abstract
                      ? t("watchlists:radar.abstract", "Abstract only")
                      : t("watchlists:radar.metadata", "Metadata only")}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )
      })}
      {identities.length > 0 && (
        <label className="flex items-center gap-2">
          <input type="checkbox" onChange={e => onApprove(e.target.checked)} />
          {t("watchlists:radar.approve", "Confirm exact identities")} · {identities.map(([id, label]) => `${label} (${id})`).join(", ")}
        </label>
      )}
      <p>{t("watchlists:radar.history", "The first {{days}} days populate Updates as history, up to {{works}} records per check. No historical alerts or PDF downloads.", {
        days: spec.limits.initial_days, works: spec.limits.works_per_run
      })}</p>
      <p>{spec.analysis_enabled
        ? t("watchlists:radar.cost", "Up to {{cards}} model cards daily. Provider fees may apply.", { cards: spec.limits.cards_per_day })
        : t("watchlists:radar.modelOff", "Model analysis off")}</p>
      {preview.next_run_at && (
        <p>{t("watchlists:radar.next", "Next check")} · {new Date(preview.next_run_at).toLocaleString(undefined, {
          timeZone: spec.schedule.timezone, dateStyle: "medium", timeStyle: "short"
        })} {spec.schedule.timezone}</p>
      )}
    </section>
  )
}
