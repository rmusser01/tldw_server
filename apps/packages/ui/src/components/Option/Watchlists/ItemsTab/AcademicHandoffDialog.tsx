import React, { useEffect, useRef, useState } from "react"
import { Button, Modal } from "antd"
import { Link } from "react-router-dom"
import { useTranslation } from "react-i18next"
import { useAssertCurrentWatchlistsAccount, useFetchWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { buildResearchWorkspacePath } from "@/routes/route-paths"
import { getPaper } from "@/services/research-radar-reading"
import { getRadarDestinations, getRadarObservation, importRadarPapers } from "@/services/research-radar-handoff"
import type { RadarOutcome, RadarSelection } from "@/types/research-radar"
import { fieldStyle } from "../SetupWizard/AcademicOptions"
import { restoreFocusToElement } from "../shared/focus-management"
import { radarError } from "../shared/radar-labels"

type Destinations = Awaited<ReturnType<typeof getRadarDestinations>>
type Selection = RadarSelection & { title: string }
type Pending = Selection & { error?: string }
const attached = (result: RadarOutcome) => !!result.source_id && ["existing", "added", "processing", "failed"].includes(result.status)
const retryable = (result: RadarOutcome) => result.status === "failed" && !result.source_id

export function usePaperSelection() {
  const { t } = useTranslation("watchlists")
  const [papers, setPapers] = useState<Pending[]>([])
  const [trigger, setTrigger] = useState<HTMLElement>()
  const lastSelected = useRef<HTMLInputElement | null>(null)
  const fetch = useFetchWatchlistsQuery()
  const limit = papers.length >= 20
  const pending = papers.some(paper => !paper.observation_id && !paper.error)
  const action = t("watchlists:radarHandoff.add", "Add to Research Workspace")

  // Updates list rows omit versions. Pin the selected detail now, across pages and retries.
  const resolve = async (entry: Pending) => {
    const id = entry.match_id
    try {
      const paper = await fetch("radarPaper", id, ({ signal }) => getPaper(id, signal))
      const observation = paper.observations.find(o => o.id === paper.card?.observation_id)
      if (!observation || paper.id !== id) throw new Error("Observation unavailable")
      setPapers(rows => rows.map(row => row !== entry ? row : {
        ...entry, title: observation.title ?? paper.title, observation_id: observation.id
      }))
    } catch (error) {
      setPapers(rows => rows.map(row => row !== entry ? row : { ...entry, error: radarError(error, t) }))
    }
  }

  const checkbox = (id: string, title: string, version = "") => {
    const selected = papers.some(row => row.match_id === id)
    return <label className="inline-flex min-h-11 min-w-11 shrink-0 cursor-pointer items-center justify-center">
      <input type="checkbox" className="size-4" checked={selected} disabled={!selected && limit}
        aria-label={t("watchlists:radarHandoff.select", "Select {{title}}", { title })}
        onChange={event => {
          if (selected) return setPapers(rows => rows.filter(row => row.match_id !== id))
          lastSelected.current = event.currentTarget
          const entry = { match_id: id, title, observation_id: version }
          setPapers(rows => [...rows, entry])
          if (!version) void resolve(entry)
        }} />
    </label>
  }

  const controls = papers.length > 0 && <>
    {papers.map(row => row.error && <p role="alert" key={row.match_id}>
      {row.title} · {row.error}
      <Button onClick={() => {
        const next = { ...row, error: undefined }
        setPapers(rows => rows.map(item => item === row ? next : item))
        void resolve(next)
      }}>{t("watchlists:radarHandoff.retry", "Retry {{title}}", { title: row.title })}</Button>
    </p>)}
    <div className="flex flex-wrap items-center gap-3">
      <Button onClick={event => setTrigger(event.currentTarget)} disabled={papers.some(row => !row.observation_id)}>{action}</Button>
      <span role="status" className="text-xs text-text-muted">{pending
        ? t("watchlists:radarReading.loading", "Loading evidence…")
        : t("watchlists:radarHandoff.selected", "Selected {{total}} of 20", { total: papers.length })}</span>
    </div>
    {trigger && <AcademicHandoffDialog papers={papers} close={results => {
      const completed = results.filter(attached).map(row => row.match_id)
      setTrigger(undefined)
      setPapers(rows => rows.filter(row => !completed.includes(row.match_id)))
      restoreFocusToElement(completed.length === papers.length ? lastSelected.current : trigger)
    }} />}
  </>
  return { checkbox, controls }
}

function EvidencePassage({ scope, row }: { scope: Destinations["scope"]; row: RadarOutcome }) {
  const { t } = useTranslation("watchlists")
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const [passage, setPassage] = useState<string | null>()
  // Keep the quote only while expanded. Reopening must check the current grant.
  useEffect(() => {
    const controller = new AbortController()
    void getRadarObservation(scope, row, controller.signal).then(record => {
      assertCurrent(controller.signal)
      setPassage(record.abstract || record.title)
    }).catch(() => {
      if (!controller.signal.aborted) setPassage(null)
    })
    return () => controller.abort()
  }, [assertCurrent, scope, row])
  if (passage === null) return <p role="alert">{t("watchlists:radarReading.unavailable", "Evidence unavailable")}</p>
  if (passage === undefined) return <p role="status">{t("watchlists:radarReading.loading", "Loading evidence…")}</p>
  return <p>{passage}</p>
}

function OriginalEvidence({ scope, row, title }: { scope: Destinations["scope"]; row: RadarOutcome; title: string }) {
  const { t } = useTranslation("watchlists")
  const [open, setOpen] = useState(false)
  const passageId = React.useId()
  return <div>
    <button type="button" className="min-h-10 text-start underline" aria-expanded={open} aria-controls={passageId} onClick={() => setOpen(!open)}>
      {t("watchlists:radarHandoff.view", "View evidence for {{title}}", { title })}
    </button>
    <div id={passageId}>{open && <EvidencePassage scope={scope} row={row} />}</div>
  </div>
}

function AcademicHandoffDialog({ papers, close }: { papers: Selection[]; close: (results: RadarOutcome[]) => void }) {
  const { t } = useTranslation("watchlists")
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const [destinations, setDestinations] = useState<Destinations>()
  const [loadError, setLoadError] = useState<{ cause: unknown }>()
  const [attempt, setAttempt] = useState(0)
  const [destination, setDestination] = useState("")
  const [download, setDownload] = useState(false)
  const [results, setResults] = useState<RadarOutcome[]>([])
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)
  const submitting = useRef(false)
  const feedback = useRef<HTMLParagraphElement>(null)
  const resultList = useRef<HTMLUListElement>(null)

  // Disabling or removing the submit button otherwise sends focus back to the page.
  useEffect(() => {
    if (busy || error) feedback.current?.focus()
    else if (results.length) resultList.current?.focus()
  }, [busy, error, results])

  // Keep the captured request scope in this dialog only, outside shared query caches.
  useEffect(() => {
    const controller = new AbortController()
    void getRadarDestinations(controller.signal).then(data => {
      assertCurrent(controller.signal)
      setDestinations(data)
    }).catch(cause => {
      if (!controller.signal.aborted) setLoadError({ cause })
    })
    return () => controller.abort()
  }, [attempt, assertCurrent])

  const submit = async (rows: Selection[]) => {
    if (submitting.current || !destinations?.workspaces.some(w => w.id === destination)) return
    submitting.current = true
    setBusy(true)
    setError("")
    try {
      assertCurrent()
      const outcomes = await importRadarPapers(destinations.scope, destination, download, rows)
      assertCurrent()
      setResults(current => current.length
        ? current.map(row => outcomes.find(item => item.match_id === row.match_id) ?? row)
        : outcomes)
    } catch (cause) {
      const status = (cause as { status?: number })?.status
      setError(status === 403 || status === 404
        ? t("watchlists:radarHandoff.denied", "Access expired or unavailable. Choose a private workspace and check your permissions.")
        : radarError(cause, t))
    } finally {
      submitting.current = false
      setBusy(false)
    }
  }

  const labels = {
    existing: t("watchlists:radarHandoff.existing", "Existing · Ready"),
    added: t("watchlists:radarHandoff.added", "Added · Ready"),
    processing: t("watchlists:radarHandoff.processing", "Processing"),
    metadata_only: t("watchlists:radarHandoff.metadata", "Metadata only"),
    restricted: t("watchlists:radarHandoff.restricted", "Restricted"),
    failed: t("watchlists:radarHandoff.failed", "Failed")
  }
  const causes: Record<string, string | undefined> = {
    media_changed: t("watchlists:radarHandoff.mediaChanged", "The saved copy was edited or replaced since this paper was matched. Add that copy from Media instead."),
    media_removed: t("watchlists:radarHandoff.mediaRemoved", "The saved copy was deleted. Allow downloads to import it again."),
    media_in_trash: t("watchlists:radarHandoff.mediaInTrash", "The saved copy is in Trash. Restore it from there, then try again."),
    multiple_copies: t("watchlists:radarHandoff.multipleCopies", "You have more than one copy of this paper. Add the one you want from Media, or remove the extra copy."),
    lease_expired: t("watchlists:radarHandoff.leaseExpired", "The import took too long. Try again.")
  }
  const done = results.length > 0
  const dismiss = () => { if (!submitting.current) close(results) }
  return <Modal open rootClassName="watchlists-portal" title={t("watchlists:radarHandoff.add", "Add to Research Workspace")}
    onCancel={dismiss} closable={!busy} footer={null} maskClosable={false}>
    <div className="space-y-4">
      {loadError ? <div role="alert">{radarError(loadError.cause, t)}
        <Button onClick={() => { setLoadError(undefined); setAttempt(value => value + 1) }}>{t("watchlists:radarHandoff.reload", "Retry loading workspaces")}</Button>
      </div> : !destinations
        ? <p role="status">{t("watchlists:radarHandoff.loading", "Loading workspaces…")}</p>
        : !destinations.workspaces.length
          ? <p role="status">{t("watchlists:radarHandoff.empty", "Create a private Research Workspace first.")}</p>
          : <label className="block">{t("watchlists:radarHandoff.destination", "Destination workspace")}
            <select value={destination} className={fieldStyle + " pr-10"} disabled={busy || done} onChange={e => setDestination(e.target.value)}>
              <option value="">{t("watchlists:radarHandoff.choose", "Choose a workspace")}</option>
              {destinations.workspaces.map(w => <option key={w.id} value={w.id}>{w.name || w.id}</option>)}
            </select>
          </label>}
      <div>
        <label className="flex min-h-11 items-center gap-2">
          <input type="checkbox" checked={download} disabled={busy || (done && !results.some(retryable))}
            onChange={e => setDownload(e.target.checked)} />
          {t("watchlists:radarHandoff.download", "Download eligible full text")}
        </label>
        <p className="text-xs text-text-muted">{t("watchlists:radarHandoff.explain", "Choose a private workspace. Without downloads, only existing Media can be added. Downloads send identifiers to OpenAlex or arXiv to find permitted PDFs.")}</p>
      </div>
      <ul ref={resultList} tabIndex={-1} aria-live="polite" className="max-h-[35vh] divide-y divide-border overflow-y-auto [overflow-wrap:anywhere]">
        {papers.map((paper, index) => {
          const result = results[index]
          const cause = causes[result?.reason ?? ""]
          const needsConsent = result?.reason === "confirmation_required" || result?.reason === "media_removed"
          return <li key={paper.match_id} className="py-2">
            <p className="font-medium">{paper.title}</p>
            {result && <span>{labels[result.status]}</span>}
            {cause && <p>{cause}</p>}
            {result?.status === "restricted" && !cause && <p>{t("watchlists:radarHandoff.blocked", "Access or provider policy prevents this import.")}</p>}
            {result?.status === "metadata_only" && <p>{t("watchlists:radarHandoff.noPdf", "No eligible PDF was found. The paper remains in Updates.")}</p>}
            {result?.reason === "attachment_failed" && <p>{t("watchlists:radarHandoff.attach", "Could not attach the source. Retry to finish the import.")}</p>}
            {result?.reason === "evidence_unavailable" && <p>{t("watchlists:radarReading.unavailable", "Evidence unavailable")}</p>}
            {result?.reason === "version_conflict" && <p>{t("watchlists:radarHandoff.versionConflict", "Another version of this paper was selected. Retry this version separately.")}</p>}
            {result?.reason === "import_in_progress" && <p>{t("watchlists:radarHandoff.active", "Another import is in progress. Check the workspace before trying again.")}</p>}
            {needsConsent && !cause && <p>{t("watchlists:radarHandoff.consent", "Allow full-text retrieval to import this paper.")}</p>}
            {result?.status === "failed" && result.source_id && <p>{t("watchlists:radarHandoff.sourceFailed", "Source attached. Retry processing in Research Workspace.")}</p>}
            {result && retryable(result) &&
              <Button size="small" className="ms-2" disabled={busy || (needsConsent && !download)}
                onClick={() => void submit([paper])}>{t("watchlists:radarHandoff.retry", "Retry {{title}}", { title: paper.title })}</Button>}
            {destinations && result?.observation_href && <OriginalEvidence scope={destinations.scope} row={result} title={paper.title} />}
          </li>
        })}
      </ul>
      {busy && <p ref={feedback} tabIndex={-1} role="status">{t("watchlists:radarHandoff.working", "Importing papers…")}</p>}
      {error && <p ref={feedback} tabIndex={-1} role="alert" aria-label={error}>{error}</p>}
      <div className="flex flex-wrap items-center justify-end gap-3">
        {results.some(attached) && <Link className="underline" to={buildResearchWorkspacePath(destination)}>
          {t("watchlists:radarHandoff.open", "Open Research Workspace")}
        </Link>}
        <Button disabled={busy} onClick={dismiss}>{done
          ? t("watchlists:radarHandoff.done", "Done") : t("watchlists:radarHandoff.cancel", "Cancel")}</Button>
        {!done && <Button type="primary" disabled={!destination || busy} onClick={() => void submit(papers)}>
          {t("watchlists:radarHandoff.confirm", "Confirm import")}
        </Button>}
      </div>
    </div>
  </Modal>
}
