import React, { useState } from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import { useWatchlistsStore } from "@/store/watchlists"
import { useWatchlistsAccountGeneration, useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { useResearchRadar } from "@/hooks/useResearchRadar"
import {
  getCardSummary, getPaper, getPapers, getSelection, paperUrl, retryAnalysis,
  type Observation, type Paper, type RadarBriefing
} from "@/services/research-radar-reading"
import type { RadarMonitor } from "@/types/research-radar"
import { AcademicCitationWatch } from "./AcademicCitationWatch"
import { useAcademicRanking } from "./AcademicRanking"
import { AcademicInspection } from "./AcademicInspection"
import { AcademicExploration } from "./AcademicExploration"
import { usePaperSelection } from "./AcademicHandoffDialog"
import { RadarLoadError } from "../shared/RadarLoadError"
import { isRadarProvider, providerNames, radarError, radarStatus } from "../shared/radar-labels"

function verified(claim: Paper["card"]["claims"][number], source: Observation) {
  // Python evidence offsets count Unicode code points, including astral characters.
  const text = Array.from(source.abstract ?? "")
  return Number.isInteger(claim.start) && Number.isInteger(claim.end) && claim.end <= text.length &&
    claim.evidence_version === source.id && claim.locator && claim.start >= 0 &&
    claim.end > claim.start && claim.text === claim.excerpt && !!source.abstract &&
    text.slice(claim.start, claim.end).join("") === claim.excerpt
}

function highlightedAbstract(abstract: string, claims: Paper["card"]["claims"]) {
  const text = Array.from(abstract)
  const parts: React.ReactNode[] = []
  let cursor = 0
  for (const { start, end } of [...claims].sort((a, b) => a.start - b.start)) {
    if (end <= cursor) continue
    if (start > cursor) parts.push(text.slice(cursor, start).join(""))
    parts.push(<mark key={end}>{text.slice(Math.max(cursor, start), end).join("")}</mark>)
    cursor = end
  }
  parts.push(text.slice(cursor).join(""))
  return parts
}

const providerName = (id: string) => isRadarProvider(id) ? providerNames[id] : id

export function AcademicPaperCard({ paper, watchlistId, live = false }: { paper: Paper; watchlistId?: number; live?: boolean }) {
  const { t } = useTranslation("watchlists")
  const { observation, card } = paper
  const [showAbstract, setShowAbstract] = useState(false)
  const source = paperUrl(observation.url)
  const seed = { matchId: paper.id, observationId: observation.id, title: observation.title ?? paper.title }
  const labels: Record<string, string> = {
    research_question: t("watchlists:radarReading.question", "Research question"),
    method: t("watchlists:radarReading.method", "Method"),
    principal_finding: t("watchlists:radarReading.finding", "Principal finding"),
    limitations: t("watchlists:radarReading.limitations", "Limitations")
  }
  const states: Record<string, string> = {
    pending: t("watchlists:radarReading.pending", "Analysis pending"),
    failed: t("watchlists:radarReading.failed", "Analysis failed"),
    deferred: t("watchlists:radarReading.deferred", "Daily analysis limit reached"),
    ready: t("watchlists:radarReading.ready", "Verified excerpts"),
    metadata: t("watchlists:radarReading.metadata", "Metadata only")
  }
  const claims = card.status === "ready" && observation.id === card.observation_id
    ? card.claims.filter(c => labels[c.field] && verified(c, observation)) : []
  const missing = Object.keys(labels).filter(field => !claims.some(c => c.field === field))
  const identifiers = Object.entries(observation.aliases ?? {}).map(([name, value]) => name.toUpperCase() + " " + value)
  return (
    <article className="min-w-0 space-y-2 py-3 text-sm [overflow-wrap:anywhere]">
      <div className="flex flex-wrap gap-x-3 text-xs text-text-muted">
        <span>{live ? t("watchlists:radarReading.live", "Live card") : t("watchlists:radarReading.frozen", "Saved at briefing time")}</span>
        <span>{providerName(observation.provider)}</span>
        <span>{t("watchlists:radarReading.discovered", "Discovered {{date}}", { date: paper.first_seen.slice(0, 10) })}</span>
        {observation.published_at && <span>{t("watchlists:radarReading.published", "Published {{date}}", { date: observation.published_at.slice(0, 10) })}</span>}
      </div>
      <h4 className="font-semibold">{source
        ? <a href={source} target="_blank" rel="noopener noreferrer" className="underline">{observation.title ?? paper.title}</a>
        : observation.title ?? paper.title}</h4>
      {observation.authors?.length ? <p>{observation.authors.join(", ")}</p> : null}
      <p className="text-xs text-text-muted">
        {[observation.metadata?.journal, ...identifiers].filter(Boolean).join(" · ")}
      </p>
      <p>{t("watchlists:radarReading.match", "Matched search “{{query}}”", { query: paper.reason })}</p>
      <p className="text-text-muted" role="status">
        {observation.abstract && t("watchlists:radarReading.abstractOnly", "Abstract only · ")}
        {card.status !== "metadata" || !observation.abstract
          ? states[card.status] : t("watchlists:radarReading.unanalyzed", "No analysis")}
        {card.next_eligible_at && " · " + new Date(card.next_eligible_at).toLocaleString()}
        {card.reason === "abstract_unavailable" && t("watchlists:radarReading.restricted", " · No permitted abstract")}
        {card.reason === "analysis_target_unconfirmed" && t("watchlists:radarReading.confirm", " · Confirm the model in Setup")}
      </p>
      {card.status === "ready" && claims.length === 0 &&
        <p>{t("watchlists:radarReading.unavailable", "Evidence unavailable")}</p>}
      {claims.map(claim => (
        <div key={claim.field} className="border-s-2 border-border ps-3">
          <h5 className="font-medium">{labels[claim.field]}</h5>
          <blockquote>{claim.excerpt}</blockquote>
          <p className="text-xs text-text-muted">{claim.locator} · {claim.start}–{claim.end} · {claim.evidence_version.slice(0, 12)}</p>
        </div>
      ))}
      {claims.length > 0 && missing.length > 0 && (
        <p className="text-xs text-text-muted">{t("watchlists:radarReading.unknown", "Unknown · {{fields}}", {
          fields: missing.map(key => labels[key]).join(", ")
        })}</p>
      )}
      {claims.length > 0 && (
        <p className="text-xs text-text-muted">{[card.provider, card.model, card.prompt_version, card.analyzed_at].filter(Boolean).join(" · ")}</p>
      )}
      {claims.length > 0 && card.suggestions.length > 0 && (
        <aside>
          <h5 className="font-medium">{t("watchlists:radarReading.suggestions", "Suggested questions")}</h5>
          <ul>{card.suggestions.map((q, index) => <li key={index}>{q}</li>)}</ul>
        </aside>
      )}
      {observation.abstract && observation.id === card.observation_id && <details onToggle={e => setShowAbstract(e.currentTarget.open)}>
        <summary className="cursor-pointer">{t("watchlists:radarReading.abstract", "Source abstract")}</summary>
        {showAbstract && <p className="whitespace-pre-wrap">{highlightedAbstract(observation.abstract, claims)}</p>}
      </details>}
      {observation.id === card.observation_id &&
        <div key={paper.id + ":" + observation.id} className="flex flex-wrap gap-2 empty:hidden">
          <AcademicInspection {...seed} />
          <AcademicExploration {...seed} />
          {watchlistId && <AcademicCitationWatch {...seed} watchlistId={watchlistId} openalex={observation.aliases?.openalex} />}
        </div>}
    </article>
  )
}

export function FrozenSelection({ briefing }: { briefing: RadarBriefing }) {
  const { t } = useTranslation("watchlists")
  const generation = useWatchlistsAccountGeneration()
  const setActiveTab = useWatchlistsStore(s => s.setActiveTab)
  const select = useWatchlistsStore(s => s.setSelectedWatchlistId)
  const filterRuns = useWatchlistsStore(s => s.setRunsJobFilter)
  return (
    <div className="space-y-2">
      <h3 className="font-semibold">{t("watchlists:radarReading.date", "Academic briefing · {{date}}", { date: briefing.occurrence.slot })}</h3>
      {briefing.status === "partial" && <p role="status">{t("watchlists:radarReading.partial", "Partial coverage")}</p>}
      <p className="text-sm text-text-muted">{Object.entries(briefing.providers)
        .map(([provider, coverage]) => providerName(provider) + " · " + radarStatus(coverage.status, t)).join(" / ")}</p>
      {briefing.delivery_status === "unknown" && <p role="alert">{t("watchlists:radarReading.uncertain", "Delivery uncertain. Check the destination before resending.")}</p>}
      {["failed", "partially_delivered"].includes(briefing.delivery_status ?? "") &&
        <p role="alert">{t("watchlists:radarReading.delivery", "Delivery incomplete. Review delivery in Activity.")}</p>}
      {briefing.artifact_status === "failed" && <p role="alert">{t("watchlists:radarReading.artifact", "Report creation failed. Review the run in Activity.")}</p>}
      {briefing.selected.length === 0 && <p>{t("watchlists:radarReading.empty", "No new papers in this selection.")}</p>}
      <FrozenPapers key={generation + ":" + briefing.id} watchlistId={briefing.watchlist_id} papers={briefing.selected} />
      {briefing.omitted_count > 0 && <p>{t("watchlists:radarReading.omitted", "Additional papers in Updates · {{total}}", { total: briefing.omitted_count })}</p>}
      <Button onClick={() => { select(briefing.watchlist_id); setActiveTab("items") }}>
        {t("watchlists:radarReading.view", "View all academic updates")}
      </Button>
      {briefing.job_id && <Button type="link" onClick={() => {
        select(briefing.watchlist_id)
        filterRuns(briefing.job_id!)
        setActiveTab("runs")
      }}>
        {t("watchlists:radarReading.activity", "View monitor activity")}
      </Button>}
    </div>
  )
}

function FrozenPapers({ papers, watchlistId }: { papers: Paper[]; watchlistId: number }) {
  const selection = usePaperSelection()
  return <>
    <div className="divide-y divide-border">
      {papers.map(paper => <div key={paper.id} className="flex items-start">
        {paper.observation.id === paper.card.observation_id &&
          selection.checkbox(paper.id, paper.observation.title ?? paper.title, paper.observation.id)}
        <AcademicPaperCard paper={paper} watchlistId={watchlistId} />
      </div>)}
    </div>
    {selection.controls}
  </>
}

function useLivePaper(id: string | null) {
  return useWatchlistsQuery("radarPaper", id, ({ signal }) => getPaper(id!, signal), {
    enabled: !!id,
    refetchInterval: query => query.state.data?.card?.status === "pending" ? 30000 : false
  })
}

function LivePaper({ id, watchlistId, refresh, result }: { id: string; watchlistId: number; refresh: () => void; result: ReturnType<typeof useLivePaper> }) {
  const { t } = useTranslation("watchlists")
  const [retrying, setRetrying] = useState(false)
  const [failure, setFailure] = useState("")
  const paper = result.data
  const observation = paper?.observations.find(o => o.id === paper.card?.observation_id)
  if (result.isLoading) return <p role="status">{t("watchlists:radarReading.loading", "Loading evidence…")}</p>
  // Keep an open paper through a failed background refresh, but not once access to it has ended.
  const ended = [401, 403, 404, 412].includes(Number((result.error as { status?: number } | null)?.status))
  if (ended || !paper || !observation) return <p role="alert">{t("watchlists:radarReading.unavailable", "Evidence unavailable")}</p>
  const retry = async () => {
    setRetrying(true)
    setFailure("")
    try {
      await retryAnalysis(id)
      await result.refetch()
      refresh()
    } catch (error) {
      setFailure(radarError(error, t))
    } finally {
      setRetrying(false)
    }
  }
  return <>
    <AcademicPaperCard paper={{ ...paper, observation }} watchlistId={watchlistId} live />
    {paper.card.status === "failed" && <Button onClick={retry} loading={retrying}>
      {t("watchlists:radarReading.retry", "Retry analysis")}
    </Button>}
    {failure && <p role="alert">{failure}</p>}
  </>
}

function PaperList({ id, rankingEnabled }: { id: number; rankingEnabled: boolean }) {
  const { t } = useTranslation("watchlists")
  const selection = usePaperSelection()
  const [cursors, setCursors] = useState<string[]>([])
  const [open, setOpen] = useState<string | null>(null)
  const live = useLivePaper(open)
  const cursor = cursors.at(-1) ?? null
  const counts = useWatchlistsQuery("radarSummary", id, ({ signal }) => getCardSummary(id, signal), {
    refetchInterval: query => query.state.data?.pending ? 30000 : false
  })
  const page = useWatchlistsQuery("radarPapers", { id, cursor }, ({ signal }) => getPapers(id, cursor, signal))
  const ranking = useAcademicRanking(id, rankingEnabled)
  const rows = ranking.ranked ?? (page.isError ? undefined : page.data?.items)
  const next = page.data?.pagination.next_cursor
  const summary = counts.data
  return <>
    {summary && <p role="status" className="text-sm text-text-muted">{t("watchlists:radarReading.counts", "Pending {{pending}} · Deferred {{deferred}} · Failed {{failed}}", {
      pending: summary.pending, failed: summary.failed, deferred: summary.deferred
    })}</p>}
    {summary?.oldest_pending_at && <p className="text-xs text-text-muted">
      {t("watchlists:radarReading.oldest", "Oldest pending since {{date}}", {
        date: new Date(summary.oldest_pending_at).toLocaleString()
      })}
    </p>}
    {!ranking.ranked && page.isError && <p role="alert">{radarError(page.error, t)}
      <Button onClick={() => void page.refetch()}>{t("watchlists:radarHandoff.retryPapers", "Retry loading papers")}</Button>
    </p>}
    {ranking.controls}
    {rows?.length === 0 && <p>{t("watchlists:radarReading.noPapers", "No papers discovered yet.")}</p>}
    <ul className="divide-y divide-border">
      {rows?.map(item => <li key={item.id}>
        <div className="flex items-center">
          {selection.checkbox(item.id, item.title, live.isSuccess && live.data?.id === item.id ? live.data.card?.observation_id : undefined)}
          <button type="button" className="flex min-h-11 min-w-0 flex-1 items-center justify-between gap-3 text-start text-sm"
            aria-expanded={open === item.id} aria-label={item.title} onClick={() => setOpen(open === item.id ? null : item.id)}>
            <span className="min-w-0 break-words font-medium">{item.title}</span>
            <span className="shrink-0 text-xs text-text-muted">{item.first_seen.slice(0, 10)}</span>
          </button>
        </div>
        {ranking.feedback(item)}
        {open === item.id && <LivePaper key={item.id} watchlistId={id} id={item.id} result={live} refresh={() => void counts.refetch()} />}
      </li>)}
    </ul>
    {selection.controls}
    <div className="flex gap-2">
      {!ranking.ranked && cursor && <Button disabled={ranking.busy} onClick={() => setCursors(cursors.slice(0, -1))}>{t("watchlists:radarReading.previous", "Previous papers")}</Button>}
      {!ranking.ranked && next && <Button disabled={ranking.busy} onClick={() => setCursors([...cursors, next])}>{t("watchlists:radarReading.next", "More papers")}</Button>}
    </div>
  </>
}

function RadarReading({ watchlistId, updates }: { watchlistId: number | null; updates: boolean }) {
  const { t } = useTranslation("watchlists")
  const monitors = useResearchRadar()
  const [choice, setChoice] = useState("")
  const options = (monitors.data?.items ?? []).filter(m => watchlistId == null || m.watchlist_id === watchlistId)
  // Updates list a whole Watchlist, deleted monitors included. A briefing belongs to one live monitor.
  const choices = updates
    ? options.filter((m, i) => options.findIndex(x => x.watchlist_id === m.watchlist_id) === i)
    : options.filter(m => m.status !== "deleted")
      .sort((a, b) => Number(b.status === "active") - Number(a.status === "active"))
  const topic = (monitor: RadarMonitor) => updates
    ? options.filter(m => m.watchlist_id === monitor.watchlist_id).map(m => m.spec.query.text).join(", ")
    : monitor.spec.query.text
  const selected = choices.find(m => m.id === choice) ?? choices[0]
  const selection = useWatchlistsQuery("radarBriefing", selected?.id,
    ({ signal }) => getSelection(selected!.id, signal), { enabled: !!selected && !updates })
  if (monitors.isError && !monitors.data) return <RadarLoadError query={monitors} />
  if (!selected) return null
  const rankingEnabled = monitors.isSuccess && monitors.data?.settings.ranking_enabled === true
  return <section className="space-y-3 rounded-xl border border-border bg-surface p-4">
    <header className="flex flex-wrap items-center justify-between gap-2">
      <h2 className="text-base font-semibold">{updates
        ? t("watchlists:radarReading.updates", "Academic updates")
        : t("watchlists:radarReading.papers", "Research Radar")}</h2>
      {choices.length > 1
        ? <select className="min-h-11 max-w-full rounded-md border border-border bg-surface pl-2 pr-10 text-sm"
            aria-label={t("watchlists:radarReading.search", "Academic search")} value={selected.id}
            onChange={e => setChoice(e.target.value)}>
            {choices.map(m => <option key={m.id} value={m.id}>{topic(m)} · {m.watchlist_name ?? `#${m.watchlist_id}`}</option>)}
          </select>
        : <span className="text-sm text-text-muted">{topic(selected)}</span>}
    </header>
    {updates ? <PaperList key={selected.watchlist_id + ":" + rankingEnabled} id={selected.watchlist_id} rankingEnabled={rankingEnabled} />
      : selection.isError ? <p role="alert">{radarError(selection.error, t)}</p>
        : selection.data ? <FrozenSelection briefing={selection.data} />
          : <p role="status">{selection.isLoading
              ? t("watchlists:radarReading.loading", "Loading evidence…")
              : t("watchlists:radarReading.waiting", "Waiting for the first daily selection.")}</p>}
  </section>
}

export function AcademicUpdates({ watchlistId }: { watchlistId: number | null }) {
  const generation = useWatchlistsAccountGeneration()
  return <RadarReading key={generation} watchlistId={watchlistId} updates />
}

export function AcademicBriefings({ watchlistId }: { watchlistId: number | null }) {
  const generation = useWatchlistsAccountGeneration()
  return <RadarReading key={generation} watchlistId={watchlistId} updates={false} />
}
