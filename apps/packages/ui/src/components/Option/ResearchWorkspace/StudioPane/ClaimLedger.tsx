import React, { useEffect, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import type { GeneratedArtifact, WorkspaceSource } from "@/types/workspace"
import { reviewableTable } from "@/services/workspace-claim-ledger"
import { type CompareRow, ReviewToolbar, RowReview } from "./ClaimReview"
import { type ClaimReview, useClaimReview } from "./hooks/useClaimReview"
import EvidenceDrawer from "../EvidenceDrawer"
import { claimLabels, issueLabels, normalizeClaimReport, tableClaimUnits } from "./claim-report"
import type { ClaimView } from "./claim-report"

type Table = Pick<GeneratedArtifact, "content" | "data" | "sourceLineage">

type Props = {
  artifact: GeneratedArtifact | Table
  workspaceId: string
  scopeKey?: string
  sources: WorkspaceSource[]
  onJump?: (row: number) => void
  onCompare?: CompareRow
}

function artifactReport(artifact: Table) {
  const data = artifact.data
  return data?.claimVerification ?? data?.claim_verification ??
    data?.verificationReport ?? data?.verification_report
}

type Evidence = ClaimView["rows"][number]["evidence"][number]

function ledgerRows(artifact: Table) {
  const units = tableClaimUnits(artifact.content ?? "")
  const view = normalizeClaimReport(artifactReport(artifact), units?.map(unit => unit.id) ?? null)
  const locations = new Map(units?.map((unit, index) => [unit.id, { ...unit, row: index + 1 }]))
  const matched = new Set<string>()
  const rows = view.rows.map(item => {
    const location = item.unitId ? locations.get(item.unitId) : undefined
    const aligned = location?.text === item.text
    if (aligned && item.issues.length === 0) matched.add(location.id)
    const issues = location && !aligned ? [...item.issues, "mismatch" as const] : item.issues
    return { ...item, issues, row: aligned ? location.row : null }
  })
  const unmapped = new Set(view.unmappedUnits)
  const missing = units?.flatMap((unit, i) => unmapped.has(unit.id) ? [{
    unitId: unit.id, claimId: null, text: unit.text, status: "unchecked" as const,
    evidence: [], rationale: null, issues: [view.unitIssues.get(unit.id) ?? "missing" as const], row: i + 1
  }] : []) ?? []
  return { view, rows: [...rows, ...missing], checked: matched.size, total: units?.length }
}

export function tableCoverageComplete(artifact: Table) {
  const { view, checked, total } = ledgerRows(artifact)
  return view.complete && checked === total
}

export function ClaimLedger(props: Props) {
  const { artifact, workspaceId, scopeKey } = props
  const units = useMemo(() => tableClaimUnits(artifact.content ?? ""), [artifact.content])
  if (units && scopeKey && "type" in artifact && reviewableTable(artifact, workspaceId, scopeKey)) {
    return <OwnerLedger key={JSON.stringify([scopeKey, workspaceId, artifact.workspaceArtifactId, artifact.artifactVersionId])}
      {...props} artifact={artifact} scopeKey={scopeKey} units={units} />
  }
  return <LedgerView {...props} />
}

type Units = NonNullable<ReturnType<typeof tableClaimUnits>>

function OwnerLedger(props: Props & { artifact: GeneratedArtifact; scopeKey: string; units: Units }) {
  const review = useClaimReview(props.artifact, props.workspaceId, props.scopeKey, props.units)
  return <LedgerView {...props} review={review} />
}

function LedgerView({ artifact, workspaceId, scopeKey, sources, onJump, onCompare, review, units }: Props & {
  review?: ClaimReview; units?: Units
}) {
  const { t, i18n } = useTranslation(["playground"])
  const heading = useRef<HTMLHeadingElement>(null)
  // An action disables or replaces its own button. Give the focus back once the ledger can be used again.
  const pressed = useRef<{ button: HTMLButtonElement; row: HTMLElement | null }>()
  const busy = !!review?.busy
  const confirm = review?.confirm
  useEffect(() => {
    const from = pressed.current
    if (!from || confirm) return
    if (!busy) pressed.current = undefined
    const at = document.activeElement
    if (at && at !== document.body && at !== heading.current && at !== from.button) return
    const usable = from.button.isConnected && !from.button.disabled
    if (usable && at === from.button) return
    const next = usable ? from.button : from.row?.querySelector<HTMLButtonElement>("[data-row-review] button:not(:disabled)")
    if (!busy) (next?.isConnected ? next : heading.current)?.focus({ preventScroll: true })
    else if (at !== from.button) heading.current?.focus({ preventScroll: true })
  }, [busy, confirm])
  const original = useMemo(() => ledgerRows(artifact), [artifact])
  const { view, total } = original
  const snapshot = review?.snapshot
  const live = snapshot?.state === "current" ? snapshot : undefined
  const checked = live?.checked_units ?? original.checked
  // Never merge a client report with an owner occurrence, even if the text matches.
  const rows = live && units ? live.occurrences.map((item, i) => ({
    row: item.unit_ordinal, text: units[i].text, status: item.machine_status,
    issues: item.issues.length ? ["incomplete" as const] : [], rationale: null,
    evidence: item.evidence.map(p => ({ docId: p.source_id, snippet: p.snippet }))
  })) : original.rows
  const [query, setQuery] = useState("")
  const [status, setStatus] = useState("")
  const [issue, setIssue] = useState("")
  const [sourceId, setSourceId] = useState("")
  const [selection, setSelection] = useState<{ source: WorkspaceSource; evidence: Evidence } | null>(null)
  const trigger = React.useRef<HTMLButtonElement | null>(null)
  const allowed = useMemo(() => {
    const ids = artifact.data?.sourceMediaIds
    const map = new Map<string, WorkspaceSource>()
    if (live) {
      for (const source of sources) {
        if (live.occurrences.some(row => row.evidence.some(p => p.source_id === source.id)))
          map.set(source.id, source)
      }
      return map
    }
    const seen = new Set<number>()
    for (const source of sources) {
      if (!source.id || !Number.isSafeInteger(source.mediaId) || source.mediaId <= 0) continue
      const linked = artifact.sourceLineage?.length
        ? artifact.sourceLineage.some(ref => ref.sourceId === source.id && ref.mediaId === source.mediaId)
        : Array.isArray(ids) && ids.includes(source.mediaId)
      if (linked) {
        if (seen.has(source.mediaId)) {
          map.delete("media:" + source.mediaId)
          continue
        }
        seen.add(source.mediaId)
        map.set("media:" + source.mediaId, source)
      }
    }
    return map
  }, [artifact, sources, live])
  const needle = query.trim().toLowerCase()
  const filtered = rows.filter(row =>
    (!status || row.status === status) &&
    (!issue || row.issues.some(value => value === issue)) &&
    (!sourceId || row.evidence.some(e => e.docId === sourceId)) &&
    (!needle || row.text.toLowerCase().includes(needle)))
  const field = "min-w-0 rounded border border-border bg-surface p-2 text-xs text-text"
  const selectedSource = !live && selection && allowed.get(selection.evidence.docId ?? "")
  const target = useMemo(() => selectedSource && selection ? {
    title: selectedSource.title, sourceId: selectedSource.id, excerpt: selection.evidence.snippet
  } : null, [selectedSource, selection])
  const issueLabel = (value: keyof typeof issueLabels) => t("playground:ledger." + value, issueLabels[value])
  const label = (value: keyof typeof claimLabels) => t("playground:ledger." + value, claimLabels[value])

  return (
    <section aria-label={t("playground:ledger.title", "Claim Ledger")} className="min-w-0 space-y-2 text-xs"
      onClickCapture={review && (event => {
        const button = (event.target as Element).closest("button")
        // A confirmation ends where it began: keep the button that opened it.
        if (button && !confirm) pressed.current = { button, row: button.closest("li") }
      })}>
      <h4 ref={heading} tabIndex={-1} className="font-semibold">{t("playground:ledger.title", "Claim Ledger")}</h4>
      {view.verdict && <p>{t("playground:ledger.verdict", "Original verdict")} · {view.verdict}</p>}
      {review && <ReviewToolbar review={review} />}
      {(!review || (snapshot && snapshot.state !== "stale")) && <>
      <p>
        {total ? t("playground:ledger.coverage", "{{checked}} of {{total}} rows checked", { checked, total })
          : t("playground:ledger.unknown", "Row coverage unknown")}
        {!review && <>{" · "}{t("playground:ledger.noReview", "Human review unavailable")}</>}
      </p>
      {live ? <p className="text-text-muted">{t("playground:ledger.latest", "Latest check · Whole rows against selected sources")}</p> : <p className="text-text-muted">
        {view.generatedAt && <time dateTime={view.generatedAt}>{new Date(view.generatedAt).toLocaleString(i18n?.language)} · </time>}
        {t("playground:ledger.scope", "Checks apply to whole rows. Source freshness unknown.")}
      </p>}
      {!live && (!view.complete || checked !== total) && (
        <p className="text-warn">{view.capped
          ? t("playground:ledger.capped", "Verification limit reached. Coverage is incomplete.")
          : !view.rows.length
            ? t("playground:ledger.unavailable", "Claim details unavailable for this version.")
            : t("playground:ledger.incompleteNotice", "Some checks are incomplete or could not be matched to a row.")}</p>
      )}
      <fieldset disabled={!!review?.confirm} className="grid min-w-0 gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <input type="search" className={field} value={query}
          aria-label={t("playground:ledger.search", "Search claims")}
          placeholder={t("playground:ledger.search", "Search claims")}
          onChange={event => setQuery(event.target.value)} />
        <select className={field} value={status} onChange={event => setStatus(event.target.value)}
          aria-label={t("playground:ledger.filter", "Filter by result")}>
          <option value="">{t("playground:ledger.all", "All results")}</option>
          {[...new Set(rows.map(row => row.status))].map(value =>
            <option value={value} key={value}>{label(value)}</option>)}
        </select>
        <select className={field} value={issue} onChange={event => setIssue(event.target.value)}
          aria-label={t("playground:ledger.issue", "Filter by issue")}>
          <option value="">{t("playground:ledger.allIssues", "All issues")}</option>
          {[...new Set(rows.flatMap(row => row.issues))].map(value =>
            <option value={value} key={value}>{issueLabel(value)}</option>)}
        </select>
        <select className={field} value={sourceId} onChange={event => setSourceId(event.target.value)}
          aria-label={t("playground:ledger.source", "Filter by source")}>
          <option value="">{t("playground:ledger.sources", "All sources")}</option>
          {Array.from(allowed, ([key, source]) => <option key={key} value={key}>{source.title}</option>)}
        </select>
      </fieldset>
      <p role="status">{t("playground:ledger.shown", "{{shown}} of {{total}} entries", {
        shown: filtered.length, total: rows.length
      })}</p>
      <ul className="max-h-80 space-y-2 overflow-auto" data-testid="artifact-claim-verification-list">
        {filtered.map((row, index) => (
          <li key={live && row.row ? live.occurrences[row.row - 1].occurrence_id : index} className="space-y-1 rounded border border-border bg-surface p-2 [overflow-wrap:anywhere]">
            <div className="flex flex-wrap items-center gap-2">
              {row.row && onJump
                ? <button type="button" className="min-h-9 font-medium text-primary underline" onClick={() => { if (row.row) onJump(row.row) }}>
                    {t("playground:ledger.row", "Row {{n}}", { n: row.row })}
                  </button>
                : <span>{t("playground:ledger.unmapped", "Location unavailable")}</span>}
              <strong>{label(row.status)}</strong>
              {row.issues.map(value => <span key={value}>{issueLabel(value)}</span>)}
              <span>{t("playground:ledger.evidence", "Evidence ({{n}})", { n: row.evidence.length })}</span>
            </div>
            <p>{row.text}</p>
            {row.rationale && <p className="text-text-muted">{row.rationale}</p>}
            {live && review && row.row ?
              <RowReview review={review} row={live.occurrences[row.row - 1]} text={row.text} sources={sources} onCompare={onCompare} />
              : row.evidence.map((evidence, i) => {
              const source = allowed.get(evidence.docId ?? "")
              return source ? (
                <button key={i} type="button" className="mr-2 min-h-9 text-primary underline"
                  onClick={event => { trigger.current = event.currentTarget; setSelection({ source, evidence }) }}>
                  {source.title}
                </button>
              ) : <span key={i}>{t("playground:ledger.locked", "Source unavailable")}</span>
            })}
          </li>
        ))}
      </ul>
      {selection && selectedSource && selection.source.id === selectedSource.id &&
        selection.source.webCapture?.versionUuid === selectedSource.webCapture?.versionUuid && (
        <EvidenceDrawer open workspaceOnly expectedScopeKey={scopeKey} workspaceId={workspaceId} workspaceTag={null}
          matchedSource={selectedSource}
          target={target}
          onClose={() => { setSelection(null); trigger.current?.focus() }} />
      )}
      </>}
    </section>
  )
}
