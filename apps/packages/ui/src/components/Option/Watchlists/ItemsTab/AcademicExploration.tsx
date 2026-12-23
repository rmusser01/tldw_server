import React, { useEffect, useId, useRef, useState } from "react"
import { Button, Modal } from "antd"
import { useTranslation } from "react-i18next"
import { useResearchRadar } from "@/hooks/useResearchRadar"
import { useAssertCurrentWatchlistsAccount } from "@/hooks/useWatchlistsQuery"
import {
  exploreRadarPaper, publicationLink, type Exploration, type ExplorationMode
} from "@/services/research-radar-exploration"
import { fieldStyle } from "../SetupWizard/AcademicOptions"
import { restoreFocusToElement } from "../shared/focus-management"
import { radarError } from "../shared/radar-labels"

type Seed = { title: string; matchId: string; observationId: string }

export function AcademicExploration(seed: Seed) {
  const { t } = useTranslation("watchlists")
  const monitors = useResearchRadar()
  const [trigger, setTrigger] = useState<HTMLElement>()
  if (!monitors.isSuccess || monitors.data?.settings.exploration_enabled !== true) return null
  return <>
    <Button aria-haspopup="dialog" onClick={event => setTrigger(event.currentTarget)}>
      {t("watchlists:radarExplore.action", "Explore papers")}
    </Button>
    {trigger && <ExplorationDialog {...seed} close={() => {
      setTrigger(undefined)
      restoreFocusToElement(trigger)
    }} />}
  </>
}

function ExplorationDialog({ title, matchId, observationId, close }: Seed & { close: () => void }) {
  const { t } = useTranslation("watchlists")
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const disclosure = useId()
  const question = useRef<HTMLInputElement>(null)
  const enteredForm = useRef(false)
  const active = useRef<AbortController | null>(null)
  const [intent, setIntent] = useState("")
  const [mode, setMode] = useState<ExplorationMode>("similar")
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<Exploration>()
  const [error, setError] = useState("")
  const labels = {
    similar: t("watchlists:radarExplore.similar", "Similar papers"),
    citers: t("watchlists:radarExplore.citers", "Citing papers"),
    references: t("watchlists:radarExplore.references", "References")
  }
  const hints = {
    similar: t("watchlists:radarExplore.related", "These papers may cover similar topics without citing each other."),
    citers: t("watchlists:radarExplore.incoming", "Find papers that cite this paper."),
    references: t("watchlists:radarExplore.outgoing", "Find papers cited by this paper.")
  }
  useEffect(() => () => active.current?.abort(), [])

  const clear = () => {
    setResult(undefined)
    setError("")
  }
  const dismiss = () => {
    active.current?.abort()
    close()
  }
  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    if (active.current || !intent.trim() || intent.length > 256) return
    const controller = new AbortController()
    active.current = controller
    setBusy(true)
    clear()
    try {
      assertCurrent(controller.signal)
      const data = await exploreRadarPaper(matchId, observationId, mode, intent.trim(), controller.signal)
      assertCurrent(controller.signal)
      setResult(data)
    } catch (cause) {
      if (controller.signal.aborted) return
      const status = (cause as { status?: number })?.status
      setError(status && status >= 500
        ? t("watchlists:radarExplore.offline", "Paper exploration is temporarily unavailable. Try again later.")
        : status === 422 ? t("watchlists:radarExplore.invalid", "Check your question. Use up to 256 characters and remove any control characters.") : radarError(cause, t))
    } finally {
      active.current = null
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  return <Modal open rootClassName="watchlists-portal" title={t("watchlists:radarExplore.action", "Explore papers")} footer={null}
    onCancel={dismiss} afterOpenChange={open => { if (open && !enteredForm.current) question.current?.focus() }}>
    <form className="space-y-3 [overflow-wrap:anywhere]" onSubmit={submit}
      onFocusCapture={() => { enteredForm.current = true }}>
      <p className="font-medium">{title}</p>
      <p id={disclosure} className="text-sm text-text-muted">
        {t("watchlists:radarExplore.disclosure", "Firecrawl Research Index receives the paper identifier, your question and the selected direction when you search. Results stay in this dialog.")}
      </p>
      <label className="block">{t("watchlists:radarExplore.intent", "Research question")}
        <input ref={question} className={fieldStyle} aria-describedby={disclosure}
          autoComplete="off" required maxLength={256} value={intent} disabled={busy}
          onChange={e => { setIntent(e.target.value); clear() }} />
      </label>
      <label className="block">{t("watchlists:radarExplore.direction", "Direction")}
        <select className={fieldStyle + " pr-10"} value={mode} disabled={busy}
          onChange={e => { setMode(e.target.value as ExplorationMode); clear() }}>
          {Object.entries(labels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>
      </label>
      <p className="text-xs text-text-muted">{hints[mode]}</p>
      <div className="flex flex-wrap justify-end gap-2">
        <Button onClick={dismiss}>{result
          ? t("watchlists:radarHandoff.done", "Done") : t("watchlists:radarHandoff.cancel", "Cancel")}</Button>
        <Button type="primary" htmlType="submit" disabled={busy || !intent.trim()}>{error
          ? t("watchlists:radarExplore.retry", "Try again") : t("watchlists:radarExplore.find", "Find papers")}</Button>
      </div>
      {busy && <p role="status">{t("watchlists:radarExplore.loading", "Finding papers…")}</p>}
      {error && <p role="alert">{error}</p>}
      <div aria-live="polite">
        {result && <ExplorationResults result={result} direction={labels[result.mode]} />}
      </div>
    </form>
  </Modal>
}

function ExplorationResults({ result, direction }: { result: Exploration; direction: string }) {
  const { t } = useTranslation("watchlists")
  const unlinked = result.unlinked_count ?? 0
  const partial = result.truncated || unlinked > 0
  if (result.status === "unsupported_seed") return <p>
    {t("watchlists:radarExplore.unsupported", "This paper has no supported identifier. A DOI, arXiv ID, PMID or PMCID is required.")}
  </p>
  return <>
    <h4 className="font-medium">{direction} · {result.seed_id}</h4>
    {result.status === "not_indexed" ? <p>
      {t("watchlists:radarExplore.notIndexed", "Firecrawl has not indexed this paper.")}
    </p> : <>
      {partial && <p>{t("watchlists:radarExplore.partial", "Partial results. Some papers may be missing.")}</p>}
      {unlinked > 0 && <p>{t("watchlists:radarExplore.unlinked", "{{count}} papers were omitted because they have no supported identifier.", { count: unlinked })}</p>}
      {!result.items.length && !partial && <p>{t("watchlists:radarExplore.empty", "No papers found for this question.")}</p>}
      {result.items.length > 0 && <>
        <p className="text-xs text-text-muted">{t("watchlists:radarExplore.caution", "Check the original papers before drawing conclusions. A citation alone does not establish a finding.")}</p>
        <ol className="max-h-[35vh] divide-y divide-border overflow-y-auto">
          {result.items.map(item => {
            const href = publicationLink(item)
            return <li key={item.paper_id} className="py-2">
              {href ? <a className="underline" target="_blank" rel="noopener noreferrer" href={href}>{item.title}</a> : item.title}
              <p className="text-xs text-text-muted">{href ? item.primary_id :
                t("watchlists:radarExplore.noLink", "Publication link unavailable. Check the paper identifier.")}</p>
            </li>
          })}
        </ol>
      </>}
    </>}
  </>
}
