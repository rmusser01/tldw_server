import React, { useEffect, useRef, useState } from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import { useAssertCurrentWatchlistsAccount, useRefreshWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { getRadarDestinations } from "@/services/research-radar-handoff"
import { rankPapers, ratePaper, resetFeedback, type Feedback, type RankedPaper, type Ranking } from "@/services/research-radar-ranking"
import type { PaperRow, Rating } from "@/services/research-radar-reading"
import { radarError } from "../shared/radar-labels"

type Destinations = Awaited<ReturnType<typeof getRadarDestinations>>
type Action = "workspaces" | "rank" | "reset" | Feedback
const percent = (value: number) => Math.round(value * 100) + "%"

function RankingStatus({ result }: { result: Ranking }) {
  const { t } = useTranslation("watchlists")
  const messages = {
    ranked: t("watchlists:radarRanking.ranked", "Showing {{shown}} of {{total}} recent unrated papers by relevance.", {
      shown: result.items.length, total: result.candidate_count
    }),
    insufficient: t("watchlists:radarRanking.insufficient", "More ratings needed. Showing papers by date."),
    unavailable: t("watchlists:radarRanking.unavailable", "Ranking is unavailable. Showing papers by date."),
    no_candidates: t("watchlists:radarRanking.none", "No unrated papers to rank. Showing papers by date."),
    regressed: t("watchlists:radarRanking.regressed", "Relevance was less precise than date order. Keeping date order.")
  }
  return <div role="status">
    <p className="font-medium">{messages[result.status]}</p>
    <p>{t("watchlists:radarRanking.samples", "Training ratings {{trained}} · Held out {{tested}} · Workspace titles {{titles}}", {
      trained: result.training_count, tested: result.held_out_count, titles: result.workspace_count
    })}</p>
    {result.precision_at_10 != null && result.chronological_precision_at_10 != null &&
      <p>{t("watchlists:radarRanking.precision", "Precision at 10 on held-out ratings · Relevance {{ranked}} · Date {{baseline}}", {
        ranked: percent(result.precision_at_10), baseline: percent(result.chronological_precision_at_10)
      })}</p>}
  </div>
}

function Reasons({ item }: { item: RankedPaper }) {
  const { t } = useTranslation("watchlists")
  return <p className="text-xs text-text-muted">
    {t("watchlists:radarRanking.reasons", "Score {{score}} · Feedback match {{feedback}} · Novelty {{novelty}}", {
      score: percent(item.score), feedback: percent(item.feedback_score), novelty: percent(item.novelty_score)
    })}
    {item.workspace_score !== null &&
      t("watchlists:radarRanking.workspaceMatch", " · Workspace match {{score}}", { score: percent(item.workspace_score) })}
  </p>
}

/** Keep scores and scoped workspace choices in this Updates list only, never in the query cache. */
export function useAcademicRanking(id: number, enabled: boolean) {
  const { t } = useTranslation("watchlists")
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const refresh = useRefreshWatchlistsQuery()
  const [result, setResult] = useState<Ranking>()
  const [destinations, setDestinations] = useState<Destinations>()
  const [workspace, setWorkspace] = useState("")
  const [error, setError] = useState("")
  const [notice, setNotice] = useState("")
  const [busy, setBusy] = useState<Action>()
  const active = useRef<AbortController | null>(null)
  useEffect(() => () => active.current?.abort(), [])

  const clear = () => {
    setError("")
    setNotice("")
    setResult(undefined)
  }
  const submit = async (action: Action) => {
    if (!enabled || active.current) return
    if (action === "reset" && !window.confirm(t("watchlists:radarRanking.confirm", "Clear all paper ratings in this Watchlist across every page? This cannot be undone."))) return
    const controller = new AbortController()
    const { signal } = controller
    active.current = controller
    setBusy(action)
    setNotice("")
    setError("")
    try {
      assertCurrent(signal)
      if (action === "workspaces") {
        const choices = await getRadarDestinations(signal)
        assertCurrent(signal)
        setDestinations(choices)
      } else if (action === "rank") {
        setResult(undefined)
        const selection = destinations?.workspaces.find(w => w.id === workspace)
        if (workspace && !selection) throw new Error("Workspace unavailable")
        const ranking = await rankPapers(id, signal, selection && destinations ? { id: selection.id, scope: destinations.scope } : undefined)
        assertCurrent(signal)
        setResult(ranking)
      } else {
        const cleared = action === "reset" ? await resetFeedback(id, signal) : await ratePaper(id, action, signal)
        assertCurrent(signal)
        setResult(undefined)
        await refresh("radarPapers", { id }, { exact: false })
        assertCurrent(signal)
        setNotice(typeof cleared === "number"
          ? t("watchlists:radarRanking.cleared", "Feedback cleared · {{total}} ratings", { total: cleared })
          : t("watchlists:radarRanking.saved", "Feedback updated. Showing papers by date."))
      }
    } catch (cause) {
      if (!signal.aborted) {
        setResult(undefined)
        setError(radarError(cause, t))
      }
    } finally {
      active.current = null
      if (!signal.aborted) setBusy(undefined)
    }
  }

  const ranked = enabled && result?.status === "ranked" ? result.items : undefined
  const rankLabel = t("watchlists:radarRanking.rank", "Rank by relevance")
  const controls = enabled && <div className="space-y-2 border-b border-border pb-3 text-sm">
    <p className="text-text-muted">{t("watchlists:radarRanking.explain", "Use local title embeddings to rank up to 10 of 50 recent unrated papers. Optionally include up to 10 source titles from a private Research Workspace.")}</p>
    <p className="text-xs text-text-muted">{t("watchlists:radarRanking.gate", "The 20 most recently discovered rated papers test the ranking. Training uses 5–30 older ratings. Both sets need relevant and irrelevant papers.")}</p>
    <div className="flex flex-wrap items-center gap-2">
      <Button aria-label={rankLabel} aria-busy={busy === "rank"} disabled={!!busy} loading={busy === "rank"} onClick={() => void submit("rank")}>
        {rankLabel}
      </Button>
      {ranked && <Button disabled={!!busy} onClick={clear}>{t("watchlists:radarRanking.date", "Back to date order")}</Button>}
      {!destinations ? <Button type="link" disabled={!!busy} loading={busy === "workspaces"} onClick={() => void submit("workspaces")}>
        {t("watchlists:radarRanking.choose", "Choose a private Research Workspace")}
      </Button> : destinations.workspaces.length ? <select
        aria-label={t("watchlists:radarRanking.workspace", "Private Research Workspace")}
        className="min-h-10 max-w-full rounded-md border border-border bg-surface pl-2 pr-10"
        disabled={!!busy} value={workspace} onChange={event => { clear(); setWorkspace(event.target.value) }}>
        <option value="">{t("watchlists:radarRanking.without", "Without workspace titles")}</option>
        {destinations.workspaces.map(w => <option key={w.id} value={w.id}>{w.name || w.id}</option>)}
      </select> : <span role="status">{t("watchlists:radarRanking.empty", "No active Research Workspaces.")}</span>}
      <Button type="text" danger disabled={!!busy} onClick={() => void submit("reset")}>
        {t("watchlists:radarRanking.reset", "Reset all feedback")}
      </Button>
    </div>
    {notice && <p role="status">{notice}</p>}
    {error && <p role="alert">{error}</p>}
    {result && <RankingStatus result={result} />}
    {ranked && <p className="text-xs text-text-muted">{t("watchlists:radarRanking.why", "Higher scores favor titles closer to relevant than irrelevant papers, different from training titles and similar to any workspace titles used.")}</p>}
  </div>

  const feedback = (item: PaperRow | RankedPaper) => {
    if (!enabled) return null
    if (item.feedback_allowed === false) return <p className="pb-2 ps-11 text-xs text-text-muted">
      {t("watchlists:radarRanking.conflict", "Unresolved identity conflict. This paper cannot be rated and does not count toward ranking.")}
    </p>
    const vote = (rating: Rating) => void submit({ match_id: item.id, rating })
    return <div className="space-y-1 pb-2 ps-11">
      {"score" in item && <Reasons item={item} />}
      <div role="group" aria-label={t("watchlists:radarRanking.forPaper", "Feedback for {{title}}", { title: item.title })} className="flex flex-wrap gap-2">
        <Button disabled={!!busy} aria-pressed={item.feedback === "relevant"} type={item.feedback === "relevant" ? "primary" : "default"}
          onClick={() => vote("relevant")}>{t("watchlists:radarRanking.relevant", "Relevant")}</Button>
        <Button disabled={!!busy} aria-pressed={item.feedback === "irrelevant"} type={item.feedback === "irrelevant" ? "primary" : "default"}
          onClick={() => vote("irrelevant")}>{t("watchlists:radarRanking.irrelevant", "Not relevant")}</Button>
        {item.feedback && <Button type="text" disabled={!!busy} onClick={() => vote(null)}>
          {t("watchlists:radarRanking.clear", "Clear feedback")}
        </Button>}
      </div>
    </div>
  }
  return { ranked, controls, feedback, busy: !!busy }
}
