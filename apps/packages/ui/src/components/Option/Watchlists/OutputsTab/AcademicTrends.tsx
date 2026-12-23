import React, { useState } from "react"
import { useTranslation } from "react-i18next"
import { useResearchRadar } from "@/hooks/useResearchRadar"
import { useWatchlistsAccountGeneration, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { getRadarObservation } from "@/services/research-radar-handoff"
import { getPublicationTrends, paperUrl, type PublicationPeriod, type PublicationTrends } from "@/services/research-radar-reading"
import type { RadarMonitor } from "@/types/research-radar"
import { isRadarProvider, providerNames } from "../shared/radar-labels"

const control = "rounded border border-border bg-surface px-2 py-1 text-sm disabled:opacity-50"
const percent = (value: number) => value.toLocaleString(undefined, { style: "percent", maximumFractionDigits: 2 })

function Contribution({ paper }: { paper: PublicationTrends["papers"][number] }) {
  const { t } = useTranslation("watchlists")
  const [open, setOpen] = useState(false)
  const evidence = useWatchlistsQuery("radarTrendObservation", {
    match: paper.match_id, observation: paper.observation_id
  }, async ({ signal }) => {
    const { resolveServicePromptScope } = await import("@/services/service-prompts")
    const scope = await resolveServicePromptScope({ signal })
    signal.throwIfAborted()
    return getRadarObservation(scope, paper, signal)
  }, { enabled: open, gcTime: 0 })
  const source = evidence.isSuccess ? paperUrl(evidence.data.url) : undefined
  return (
    <li className="py-1">
      <time className="me-3 text-xs tabular-nums text-text-muted">{paper.published_at}</time>
      <button type="button" className="break-words text-start text-primary underline" aria-expanded={open}
        onClick={() => setOpen(!open)}>{paper.title}</button>
      {open && (
        <p role="status" className="my-2 whitespace-pre-wrap break-words text-sm">
          {evidence.isError ? t("watchlists:radarTrends.unavailable", "Paper unavailable.")
            : evidence.isPending ? t("watchlists:radarTrends.loadingPaper", "Loading paper…")
              : evidence.data.abstract || t("watchlists:radarTrends.metadata", "Only the title and date are available.")}
          {source && (
            <a href={source} target="_blank" rel="noopener noreferrer" className="mt-1 block underline">
              {t("watchlists:radarTrends.original", "Open original paper")}
            </a>
          )}
        </p>
      )}
    </li>
  )
}

function Period({ label, value }: { label: string; value: PublicationPeriod }) {
  return (
    <tr className="border-t border-border">
      <th scope="row" className="py-2 text-start font-medium">{label}
        <span className="block text-xs font-normal text-text-muted">{value.start} – {value.end}</span>
      </th>
      <td>{value.count}</td><td>{value.corpus}</td><td>{value.share == null ? "—" : percent(value.share)}</td>
    </tr>
  )
}

function Comparison({ id }: { id: string }) {
  const { t } = useTranslation("watchlists")
  const [days, setDays] = useState(7)
  const [offset, setOffset] = useState(0)
  const query = useWatchlistsQuery("radarTrends", { id, days, offset },
    ({ signal }) => getPublicationTrends(id, days, offset, signal), { gcTime: 0 })
  const data = query.data
  return (
    <>
      <label className="flex items-center gap-2 text-sm">
        {t("watchlists:radarTrends.days", "Days per period")}
        <select className={control + " pr-10"} value={days} onChange={e => { setDays(Number(e.target.value)); setOffset(0) }}>
          <option value={7}>7</option><option value={30}>30</option>
        </select>
      </label>
      {query.isError ? (
        <div role="alert">
          {t("watchlists:radarTrends.failed", "Could not load this comparison.")}
          <button className={control} type="button" onClick={() => void query.refetch()}>
            {t("watchlists:radarTrends.retry", "Retry")}
          </button>
        </div>
      ) : !data ? <p role="status">{t("watchlists:radarTrends.loading", "Comparing publications…")}</p> : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full text-end text-sm tabular-nums">
              <caption className="pb-2 text-start text-text-muted">
                {t("watchlists:radarTrends.scope", "Completed UTC days. Share is the topic’s fraction of distinct papers across active topics in this Watchlist.")}
              </caption>
              <thead><tr>
                <th scope="col" className="text-start">{t("watchlists:radarTrends.period", "Publication period")}</th>
                <th scope="col">{t("watchlists:radarTrends.topic", "Topic")}</th>
                <th scope="col">{t("watchlists:radarTrends.total", "Watchlist")}</th>
                <th scope="col">{t("watchlists:radarTrends.share", "Share")}</th>
              </tr></thead>
              <tbody>
                <Period label={t("watchlists:radarTrends.current", "Latest")} value={data.current} />
                <Period label={t("watchlists:radarTrends.previous", "Previous")} value={data.previous} />
              </tbody>
            </table>
          </div>
          <div role="status" className="text-sm">
            {data.warnings.length || data.relative_change == null ? (
              <>
                <strong>{t("watchlists:radarTrends.withheld", "Change withheld")}</strong>
                {data.warnings.includes("coverage") && <p>{t("watchlists:radarTrends.coverage", "Incomplete coverage or backfill for {{providers}}.", {
                  providers: data.incomplete_providers.map(p => isRadarProvider(p) ? providerNames[p] : p).join(", ")
                })}</p>}
                {data.warnings.includes("zero_baseline") && <p>{t("watchlists:radarTrends.zero", "No topic papers in the previous period.")}</p>}
                {data.warnings.includes("small_sample") && <p>{t("watchlists:radarTrends.small", "Each period needs at least {{minimum}} papers.", { minimum: data.minimum_sample })}</p>}
                {data.excluded > 0 && <p>{t("watchlists:radarTrends.excluded", "Excluded for uncertain dates or identity · {{total}}", { total: data.excluded })}</p>}
              </>
            ) : (
              <p>{t("watchlists:radarTrends.change", "Change in topic papers")} <strong>{data.relative_change > 0 ? "+" : ""}{percent(data.relative_change)}</strong></p>
            )}
          </div>
          <h4 className="font-medium">{t("watchlists:radarTrends.papers", "Contributing papers")}</h4>
          <ul>{data.papers.map(p => <Contribution key={p.observation_id} paper={p} />)}</ul>
          {(offset > 0 || data.next_offset != null) && (
            <div className="flex gap-2">
              <button type="button" className={control} disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 20))}>
                {t("watchlists:radarTrends.prev", "Previous papers")}
              </button>
              <button type="button" className={control} disabled={data.next_offset == null} onClick={() => setOffset(data.next_offset ?? offset)}>
                {t("watchlists:radarTrends.next", "Next papers")}
              </button>
            </div>
          )}
        </>
      )}
    </>
  )
}

function TopicPicker({ topics }: { topics: RadarMonitor[] }) {
  const { t } = useTranslation("watchlists")
  const [open, setOpen] = useState(false)
  const [selected, setSelected] = useState(topics[0].id)
  const topic = topics.find(m => m.id === selected) ?? topics[0]
  return (
    <section className="space-y-3 rounded-lg border border-border p-4">
      <button type="button" aria-expanded={open} className="flex w-full justify-between font-medium" onClick={() => setOpen(!open)}>
        {t("watchlists:radarTrends.heading", "Publication trends")} <span aria-hidden="true">{open ? "−" : "+"}</span>
      </button>
      {open && <>
        <label className="flex flex-wrap items-center gap-2 text-sm">
          {t("watchlists:radarTrends.topic", "Topic")}
          <select className={control + " max-w-full pr-10"} value={topic.id} onChange={e => setSelected(e.target.value)}>
            {topics.map(m => <option key={m.id} value={m.id}>{m.spec.query.text} · #{m.job_id}</option>)}
          </select>
        </label>
        <Comparison key={topic.id + ":" + topic.revision} id={topic.id} />
      </>}
    </section>
  )
}

export function AcademicTrends({ watchlistId }: { watchlistId: number }) {
  const catalog = useResearchRadar()
  const generation = useWatchlistsAccountGeneration()
  if (!catalog.data?.settings.trends_enabled || catalog.isError) return null
  const topics = catalog.data.items.filter(m => m.watchlist_id === watchlistId && m.status === "active" && !m.spec.citation)
  return topics.length ? <TopicPicker key={generation + ":" + watchlistId} topics={topics} /> : null
}
