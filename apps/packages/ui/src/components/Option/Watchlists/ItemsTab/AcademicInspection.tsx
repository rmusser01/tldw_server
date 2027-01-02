import React, { useEffect, useId, useRef, useState } from "react"
import { Button, Modal } from "antd"
import { useTranslation } from "react-i18next"
import { useResearchRadar } from "@/hooks/useResearchRadar"
import { useAssertCurrentWatchlistsAccount } from "@/hooks/useWatchlistsQuery"
import {
  inspectRadarPaper, type Inspection, type InspectionRequest, type Passage
} from "@/services/research-radar-inspection"
import { fieldStyle } from "../SetupWizard/AcademicOptions"
import { restoreFocusToElement } from "../shared/focus-management"
import { radarError } from "../shared/radar-labels"

type Seed = { title: string; matchId: string; observationId: string }

export function AcademicInspection(seed: Seed) {
  const { t } = useTranslation("watchlists")
  const monitors = useResearchRadar()
  const [trigger, setTrigger] = useState<HTMLElement>()
  const settings = monitors.data?.settings
  if (!monitors.isSuccess || settings?.inspection_enabled !== true) return null
  const external = settings.external_passages_enabled === true
  return <>
    <Button aria-haspopup="dialog" onClick={event => setTrigger(event.currentTarget)}>
      {t("watchlists:radarInspect.action", "Inspect a passage")}
    </Button>
    {trigger && <InspectionDialog key={String(external)} {...seed} external={external} close={() => {
      setTrigger(undefined)
      restoreFocusToElement(trigger)
    }} />}
  </>
}

function InspectionDialog({ title, matchId, observationId, external, close }: Seed & {
  external: boolean; close: () => void
}) {
  const { t } = useTranslation("watchlists")
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const localInfo = useId()
  const disclosure = useId()
  const input = useRef<HTMLInputElement>(null)
  const enteredForm = useRef(false)
  const active = useRef<AbortController | null>(null)
  const [question, setQuestion] = useState("")
  const [busy, setBusy] = useState(false)
  const [answer, setAnswer] = useState<{ result: Inspection; rechecked: boolean }>()
  const [error, setError] = useState("")
  const allowExternal = external && !!answer
  useEffect(() => () => active.current?.abort(), [])

  const dismiss = () => {
    active.current?.abort()
    close()
  }
  const clear = () => {
    setAnswer(undefined)
    setError("")
  }
  const run = async (request: InspectionRequest) => {
    if (active.current || !question.trim() || question.length > 256) return
    if ("source" in request && request.source === "firecrawl" && !allowExternal) return
    const controller = new AbortController()
    active.current = controller
    setBusy(true)
    clear()
    try {
      assertCurrent(controller.signal)
      const result = await inspectRadarPaper(matchId, observationId, request, controller.signal)
      assertCurrent(controller.signal)
      setAnswer({ result, rechecked: "recheck" in request && result.status === "ok" })
    } catch (cause) {
      if (controller.signal.aborted) return
      const status = (cause as { status?: number })?.status
      if (status === 422 && !("recheck" in request)) {
        setError(t("watchlists:radarExplore.invalid", "Check your question. Use up to 256 characters and remove any control characters."))
      } else if (status && [401, 403, 404, 412, 429].includes(status)) {
        setError(radarError(cause, t))
      } else {
        setError(t("watchlists:radarInspect.error", "Could not check this passage. Search your Media again."))
      }
    } finally {
      active.current = null
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  return <Modal open rootClassName="watchlists-portal" title={t("watchlists:radarInspect.action", "Inspect a passage")} footer={null}
    onCancel={dismiss} afterOpenChange={open => { if (open && !enteredForm.current) input.current?.focus() }}>
    <div className="space-y-3 [overflow-wrap:anywhere]" onFocusCapture={() => { enteredForm.current = true }}>
      <p className="font-medium">{title}</p>
      <form className="space-y-2" onSubmit={event => {
        event.preventDefault()
        void run({ source: "local", question: question.trim() })
      }}>
        <label className="block">{t("watchlists:radarExplore.intent", "Research question")}
          <input ref={input} className={fieldStyle} aria-describedby={localInfo} autoComplete="off"
            spellCheck={false} required maxLength={256} value={question} readOnly={busy}
            onChange={event => { setQuestion(event.target.value); clear() }} />
        </label>
        <p id={localInfo} className="text-sm text-text-muted">
          {t("watchlists:radarInspect.local", "Searching your Media stays on this server. Results stay in this dialog.")}
        </p>
        <div className="flex flex-wrap justify-end gap-2">
          <Button onClick={dismiss}>{answer
            ? t("watchlists:radarHandoff.done", "Done") : t("watchlists:radarHandoff.cancel", "Cancel")}</Button>
          <Button type="primary" htmlType="submit" disabled={busy || !question.trim()}>
            {t("watchlists:radarInspect.search", "Search my Media")}
          </Button>
        </div>
      </form>
      {busy && <p role="status">{t("watchlists:radarInspect.loading", "Checking passages…")}</p>}
      {error && <p role="alert">{error}</p>}
      <div aria-live="polite">
        {answer?.rechecked && <p>{t("watchlists:radarInspect.checked", "Passage rechecked against the same version.")}</p>}
        {answer && <InspectionResults result={answer.result} recheck={passage => void run({ recheck: passage })} />}
      </div>
      {allowExternal && <div className="space-y-2 border-t border-border pt-3">
        <p id={disclosure} className="text-sm text-text-muted">
          {t("watchlists:radarInspect.disclosure", "Search Firecrawl to send the paper identifier, your question and a result limit to Firecrawl. It may retain this information. Results are unverified leads.")}
        </p>
        <Button aria-describedby={disclosure} onClick={() => void run({ source: "firecrawl", question: question.trim() })}>
          {t("watchlists:radarInspect.external", "Search Firecrawl")}
        </Button>
      </div>}
    </div>
  </Modal>
}

function InspectionResults({ result, recheck }: { result: Inspection; recheck: (item: Passage) => void }) {
  const { t } = useTranslation("watchlists")
  const local = result.source === "local"
  const source = local ? t("watchlists:radarInspect.media", "My Media") : result.paper_id
    ? t("watchlists:radarInspect.paper", "Firecrawl · Paper {{id}}", { id: result.paper_id }) : "Firecrawl"
  return <>
    <h4 className="font-medium">{source}{result.seed_id && " · " + result.seed_id}</h4>
    <p>{t("watchlists:radarInspect.yield", "Verified passages for this question · {{total}}", { total: result.verified_count })}</p>
    <p className="text-xs text-text-muted">
      <time dateTime={result.retrieved_at}>{t("watchlists:radarInspect.time", "Retrieved {{time}}", {
        time: new Date(result.retrieved_at).toLocaleString()
      })}</time>
    </p>
    {result.truncated && <p>{t("watchlists:radarInspect.partial", "Partial results. Some passages may be missing.")}</p>}
    {!result.items.length ? <p>
      {result.status === "unavailable"
        ? t("watchlists:radarInspect.unavailable", "The source or passage is unavailable.")
        : t("watchlists:radarInspect.missing", "No matching passage was found.")}{" "}
      {t("watchlists:radarInspect.caution", "Missing evidence does not rule out a finding.")}
    </p> : <ol className="max-h-[35vh] divide-y divide-border overflow-y-auto" tabIndex={0}>
      {result.items.map(item => <li key={item.rank} className="space-y-2 py-2">
        <p className="text-xs text-text-muted">{item.locator
          ? t("watchlists:radarInspect.location", "Media {{id}} · Version {{version}} · Offsets {{start}}–{{end}}", {
            id: item.locator.media_id, version: item.locator.version_number, start: item.locator.start, end: item.locator.end
          })
          : t("watchlists:radarInspect.lead", "Unverified lead · Version and location unavailable")}</p>
        <blockquote className="whitespace-pre-wrap border-s-2 border-border ps-3">{item.excerpt}</blockquote>
        {item.locator && <Button size="small" onClick={() => recheck(item)}>
          {t("watchlists:radarInspect.recheck", "Recheck passage {{rank}}", { rank: item.rank })}
        </Button>}
      </li>)}
    </ol>}
  </>
}
