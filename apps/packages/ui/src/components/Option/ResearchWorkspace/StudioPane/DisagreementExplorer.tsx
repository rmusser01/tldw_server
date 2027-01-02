import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Drawer } from "antd"
import { useTranslation } from "react-i18next"
import { buildResearchLaunchPath } from "@/routes/route-paths"
import {
  DIMENSIONS,
  LABELS,
  MAX_SOURCES,
  isResult,
  type ComparisonPosition,
  type ComparisonResult,
  type ComparisonSnapshot,
  type Dimension,
  type Draft,
  type Edit,
  type Label
} from "@/services/workspace-comparisons"
import { useWorkspaceStore } from "@/store/workspace"
import type { WorkspaceSource } from "@/types/workspace"
import EvidenceDrawer from "../EvidenceDrawer"
import { SafeRouterLink as Link } from "../SafeRouterLink"
import { type WorkspaceComparison, useWorkspaceComparison } from "./hooks/useWorkspaceComparison"
import { buildComparisonResearchQuery } from "./literature-deep-research-launch"

const button =
  "min-h-9 rounded-md border border-border bg-surface px-2.5 py-1 text-xs font-medium hover:bg-surface2 disabled:cursor-not-allowed disabled:opacity-50"
const primary = button + " border-primary text-primary"
const field = "w-full min-w-0 rounded border border-border bg-surface p-2 text-sm text-text"
const box = "min-w-0 rounded-md border border-border bg-surface p-3"
const chip = "rounded-full border border-border bg-surface2 px-2 py-0.5 text-xs"

const text = {
  label: {
    direct_conflict: "Direct conflict",
    context_difference: "Different context",
    unresolved: "Not settled",
    agreement: "Agreement"
  },
  dimension: {
    population: "Population",
    setting: "Setting",
    period: "Period",
    comparator: "Comparison group",
    measure: "Measure",
    unit: "Unit",
    denominator: "Denominator",
    definition: "Definition",
    method: "Method"
  },
  tag: {
    population: "Different population",
    setting: "Different setting",
    period: "Different period",
    comparator: "Different comparison group",
    measure: "Different measure",
    unit: "Different unit",
    denominator: "Different denominator",
    definition: "Different definition",
    method: "Different method"
  },
  gap: {
    not_stated: "not stated in the source",
    not_confirmed: "could not be confirmed",
    not_checked: "not checked"
  },
  direction: {
    increase: "Increase",
    decrease: "Decrease",
    no_change: "No change",
    yes: "Yes",
    no: "No",
    unknown: "Unclear"
  },
  skipped: {
    duplicate: "same document as another source",
    empty: "no readable text",
    unavailable: "unavailable",
    unsupported: "this kind of source cannot be read",
    over_budget: "over the size limit"
  },
  explanation: {
    same_source: "Both findings come from the same source.",
    different_question: "The findings answer different questions.",
    unsupported: "At least one finding could not be confirmed in its source.",
    scope_differs: "The findings cover different things, so they can both be true.",
    scope_unknown: "An important detail is missing, could not be confirmed, or may not mean the same in both sources, so this cannot be decided.",
    not_compared:
      "The sources word an important detail differently, and the check that compares the words did not finish. Compare again to retry.",
    direction_unclear: "The direction of a finding is unclear.",
    opposite_findings: "Comparable findings point in opposite directions.",
    compatible_findings: "Comparable findings point the same way. Their size may still differ."
  },
  state: {
    ready: "Ready",
    outdated: "This result was made with earlier rules or settings. Compare again to refresh it.",
    stale: "A source changed or is no longer available, so its findings are hidden. Compare again to see them.",
    pending: "The comparison has no result yet.",
    ended: "The last run ended without a result. Compare again to retry.",
    closed: "This comparison was closed when the workspace was restored. Compare again to check its sources."
  },
  event: {
    install: "New result",
    split: "Group split",
    merge: "Groups merged",
    relabel: "Label changed",
    dismiss: "Group dismissed",
    undo: "Change undone",
    settlement_note: "Note changed"
  },
  notice: {
    retired: "The workspace or account changed. Reopen this to continue.",
    unavailable: "Comparisons are unavailable here right now.",
    changed: "Something changed. Check the latest version, then decide again.",
    refused: "This change was refused. Check what you entered.",
    occupied: "Another comparison is still running, or your quota is used up. Try again later.",
    cannotStart: "Comparisons cannot start right now. Your question is still here.",
    unconfirmed: "The request could not be confirmed. Press the same button to check its outcome.",
    failed: "The comparison did not finish. No result was saved.",
    canceled: "The comparison was stopped. No result was saved.",
    expired: "The comparison took too long. Start it again to retry.",
    superseded: "The comparison or its sources changed during the run. No result was saved.",
    offline: "The server did not answer. What you see may be out of date.",
    ready: "The comparison is ready.",
    finished: "Another comparison finished. Go back to the list to open it."
  }
} as const

function useText() {
  const { t, i18n } = useTranslation(["playground"])
  return useMemo(() => {
    const say = (key: string, fallback: string, values: Record<string, unknown> = {}) =>
      t("playground:comparison." + key, fallback, values) as string
    const number = new Intl.NumberFormat(i18n?.language)
    return {
      say,
      number: (value: number) => number.format(value),
      date: (value: string) => new Date(value).toLocaleString(i18n?.language),
      of: <K extends keyof typeof text>(kind: K, value: string) =>
        say(kind + "." + value, (text[kind] as Record<string, string>)[value] ?? value)
    }
  }, [t, i18n?.language])
}

/** Two sources can share a title, so later ones get a number. */
function useNames(ids: string[], sources: WorkspaceSource[]) {
  const { say } = useText()
  return useMemo(() => {
    const seen = new Map<string, number>()
    const names = new Map<string, string>()
    for (const id of ids) {
      const title = sources.find((source) => source.id === id)?.title || say("source", "Unavailable source")
      const count = (seen.get(title) ?? 0) + 1
      seen.set(title, count)
      names.set(id, count > 1 ? `${title} (${count})` : title)
    }
    return (id: string) => names.get(id) ?? say("source", "Unavailable source")
  }, [ids, sources, say])
}

type Relation = ComparisonResult["relations"][number]
type Seed = { question: string; sourceIds: string[] }
type Setup = Draft & { key: string }
type Reading = { sourceId: string; excerpt?: string; start?: number }
type Click = React.MouseEvent<HTMLElement>
type OpenSource = (reading: Reading, event: Click) => void
type Props = {
  workspaceId: string
  scopeKey: string
  seed?: Seed
  modelAvailable?: boolean
  /** This server does not run comparisons itself. */
  workerOff?: boolean
  onClose: () => void
}

/** Compare what the chosen sources say. Opening and filtering never call a model. */
export default function DisagreementExplorer({
  workspaceId,
  scopeKey,
  seed,
  modelAvailable = true,
  workerOff = false,
  onClose
}: Props) {
  const { say, of, number } = useText()
  const comparison = useWorkspaceComparison(workspaceId, scopeKey)
  const all = useWorkspaceStore((state) => state.sources)
  const selected = useWorkspaceStore((state) => state.selectedSourceIds)
  const sources = useMemo(() => all.filter((source) => selected.includes(source.id)), [all, selected])
  const blank = (start?: Seed): Setup => ({
    key: String(Date.now()),
    question: start?.question ?? "",
    scope: {},
    sourceIds: start && start.sourceIds.length > 1 ? start.sourceIds : sources.map((source) => source.id),
    target: null
  })
  const [setup, setSetup] = useState<Setup | undefined>(() => seed && blank(seed))
  const [reading, setReading] = useState<Reading>()
  const reader = useRef<HTMLElement | null>(null)
  const { view, list, run, busy, notice } = comparison
  const retired = notice === "retired"
  // What the owner was on is gone when the screen changes, so move the focus along. The setup form does that itself.
  const place = setup ? "" : (view?.comparison_id ?? "list")
  const shownPlace = useRef(place)
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    if (shownPlace.current === place) return
    shownPlace.current = place
    heading.current?.focus()
  }, [place])
  const readable = reading && sources.find((source) => source.id === reading.sourceId)
  const target = useMemo(
    () =>
      readable && reading
        ? { title: readable.title, sourceId: readable.id, excerpt: reading.excerpt, start: reading.start }
        : null,
    [readable, reading]
  )
  const openSource = useCallback<OpenSource>((next, event) => {
    reader.current = event.currentTarget
    setReading(next)
  }, [])

  return (
    <Drawer
      open
      onClose={onClose}
      placement="right"
      size="min(1200px, 100vw)"
      destroyOnHidden
      title={say("title", "Compare evidence")}
    >
      <section
        aria-label={say("title", "Compare evidence")}
        className="min-w-0 space-y-4 text-sm text-text [overflow-wrap:anywhere]"
      >
        <p className="text-text-muted">
          {say("private", "Private to you. A suggestion is never an approval of a finding.")}
        </p>
        {/* It stays in view, because a refusal can belong to a form far down the page. */}
        <div role="status" className={"sticky top-0 z-10 space-y-1 bg-surface" + (run || notice ? " py-2" : "")}>
          {run && <p>{say("running", "Comparing sources…")}</p>}
          {notice ? (
            <p className={notice === "finished" || notice === "ready" ? "" : "text-warn"}>{of("notice", notice)}</p>
          ) : (
            (busy || !(list || view)) && !run && <p className="text-text-muted">{say("loading", "Loading…")}</p>
          )}
        </div>
        {run && (
          <button type="button" className={button + " mr-2"} disabled={busy} onClick={comparison.stop}>
            {say("stop", "Stop comparison")}
          </button>
        )}
        {retired ? null : setup ? (
          <SetupForm
            key={setup.key}
            initial={setup}
            comparison={comparison}
            sources={sources}
            modelAvailable={modelAvailable}
            workerOff={workerOff}
            openSource={openSource}
            onClose={() => {
              comparison.dropPreview()
              setSetup(undefined)
            }}
          />
        ) : view ? (
          <>
            <button type="button" className={button} disabled={busy} onClick={comparison.close}>
              {say("back", "All comparisons")}
            </button>
            <Opened
              key={view.comparison_id}
              heading={heading}
              comparison={comparison}
              view={view}
              sources={sources}
              workspaceId={workspaceId}
              openSource={openSource}
              again={() => {
                const here = view.source_ids.filter((id) => selected.includes(id))
                const known = Object.entries(view.scope).filter(([, value]) => value)
                setSetup({
                  key: view.comparison_id + view.revision,
                  question: view.question,
                  scope: Object.fromEntries(known) as Draft["scope"],
                  sourceIds: here,
                  target: { comparison_id: view.comparison_id, expected_revision: view.revision }
                })
              }}
            />
          </>
        ) : (
          <>
            <h3 ref={heading} tabIndex={-1} className="text-base font-semibold">
              {say("saved", "Saved comparisons")}
            </h3>
            <button type="button" className={primary} disabled={busy} onClick={() => setSetup(blank())}>
              {say("new", "New comparison")}
            </button>
            {list && !list.items.length && !run && <p>{say("none", "No saved comparisons yet.")}</p>}
            <ul className="space-y-2">
              {list?.items.map((item) => (
                <li key={item.comparison_id}>
                  <button
                    type="button"
                    className={box + " w-full text-left hover:bg-surface2"}
                    disabled={busy}
                    onClick={() => comparison.open(item)}
                  >
                    <span className="block font-medium">{item.question}</span>
                    <span className="block text-xs text-text-muted">
                      {say("sourceCount", "{{n}} sources", { n: number(item.source_count) })} ·{" "}
                      {of("state", item.state)}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
            {list?.more && (
              <button type="button" className={button} disabled={busy} onClick={comparison.moreComparisons}>
                {say("more", "Show more")}
              </button>
            )}
          </>
        )}
      </section>
      {target && !retired && (
        <EvidenceDrawer
          open
          workspaceOnly
          expectedScopeKey={scopeKey}
          workspaceId={workspaceId}
          workspaceTag={null}
          matchedSource={readable}
          target={target}
          onClose={() => {
            setReading(undefined)
            reader.current?.focus()
          }}
        />
      )}
    </Drawer>
  )
}

function SetupForm({
  initial,
  comparison,
  sources,
  modelAvailable,
  workerOff,
  openSource,
  onClose
}: {
  initial: Setup
  comparison: WorkspaceComparison
  sources: WorkspaceSource[]
  modelAvailable: boolean
  workerOff: boolean
  openSource: OpenSource
  onClose: () => void
}) {
  const { say, of, number } = useText()
  const [question, setQuestion] = useState(initial.question)
  const [scope, setScope] = useState(initial.scope)
  const [chosen, setChosen] = useState(initial.sourceIds)
  const ids = useMemo(() => sources.map((source) => source.id), [sources])
  const name = useNames(ids, sources)
  const picked = ids.filter((id) => chosen.includes(id))
  const { preview, busy, run, view } = comparison
  const [target, setTarget] = useState(initial.target)
  const [refused, setRefused] = useState(false)
  // Only after a refusal has the owner been told that something changed, so the next start is a decision on the new
  // version. After a lost reply the same request must go out again: a newer version may be its own result.
  if (refused && target && view?.comparison_id === target.comparison_id) {
    setRefused(false)
    setTarget({ ...target, expected_revision: view.revision })
  }
  // A preview counts only for the exact sources it was made for.
  const seen = preview?.coverage.map((item) => item.source_id).join() === picked.join() ? preview : undefined
  const usable = seen?.coverage.filter((item) => item.state === "usable").length ?? 0
  const pick = (next: string[]) => {
    setChosen(next)
    comparison.dropPreview()
  }
  return (
    <form
      className="space-y-3"
      onSubmit={(event) => {
        event.preventDefault()
        void comparison.check(picked)
      }}
    >
      <h3 className="text-base font-semibold">
        {initial.target ? say("again", "Compare again") : say("new", "New comparison")}
      </h3>
      <label className="block space-y-1">
        <span className="font-medium">{say("question", "Question")}</span>
        <textarea
          autoFocus
          required
          rows={2}
          maxLength={1000}
          className={field}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
        />
      </label>
      <details open={Object.keys(initial.scope).length > 0}>
        <summary className="cursor-pointer font-medium">
          {say("scope", "Limit the question (optional)")}
        </summary>
        <p className="py-1 text-text-muted">
          {say("scopeHint", "Leave open what you do not know. Write “not applicable” if a detail does not matter.")}
        </p>
        <div className="grid gap-2 sm:grid-cols-3">
          {DIMENSIONS.map((dimension) => (
            <label key={dimension} className="block space-y-1">
              <span>{of("dimension", dimension)}</span>
              <input
                className={field}
                maxLength={200}
                value={scope[dimension] ?? ""}
                onChange={(event) => setScope({ ...scope, [dimension]: event.target.value })}
              />
            </label>
          ))}
        </div>
      </details>
      <fieldset className="space-y-1">
        <legend className="font-medium">
          {say("pick", "Sources: {{n}} of {{total}} chosen", {
            n: number(picked.length),
            total: number(ids.length)
          })}
        </legend>
        {picked.length > MAX_SOURCES && (
          <p className="text-warn">
            {say("tooMany", "Choose at most {{limit}} sources.", { limit: number(MAX_SOURCES) })}
          </p>
        )}
        {!ids.length && <p>{say("noSources", "Select sources in this workspace first.")}</p>}
        <ul className="max-h-64 space-y-1 overflow-auto">
          {ids.map((id) => (
            <li key={id} className="flex items-center justify-between gap-2">
              <label className="flex min-w-0 items-center gap-2 py-1">
                <input
                  type="checkbox"
                  checked={picked.includes(id)}
                  onChange={(event) =>
                    pick(event.target.checked ? [...picked, id] : picked.filter((other) => other !== id))
                  }
                />
                <span>{name(id)}</span>
              </label>
              <button
                type="button"
                className={button}
                aria-label={say("openSource", "Open {{title}}", { title: name(id) })}
                onClick={(event) => openSource({ sourceId: id }, event)}
              >
                {say("open", "Open")}
              </button>
            </li>
          ))}
        </ul>
        <p className="text-text-muted">
          {say("manual", "You can also compare by hand: open each source and read what it says.")}
        </p>
      </fieldset>
      {seen && (
        <div className={box + " space-y-1"}>
          <p className="font-medium">
            {say("covered", "{{total}} sources chosen: {{usable}} can be compared, {{skipped}} skipped", {
              total: number(seen.coverage.length),
              usable: number(usable),
              skipped: number(seen.coverage.length - usable)
            })}
          </p>
          {seen.coverage.map((item) =>
            item.state !== "usable" ? (
              <p key={item.source_id}>{`${name(item.source_id)}: ${of("skipped", item.state)}`}</p>
            ) : item.truncated ? (
              <p key={item.source_id}>
                {say("cut", "{{title}}: only the first part will be read", { title: name(item.source_id) })}
              </p>
            ) : null
          )}
          {!seen.can_run && <p className="text-warn">{say("tooFew", "Choose at least two different readable sources.")}</p>}
          {!modelAvailable && (
            <p className="text-warn">{say("noModel", "No model is available, so a comparison cannot start.")}</p>
          )}
          {workerOff && (
            <p className="text-warn">
              {say(
                "workerOff",
                "This server is not running comparisons itself, so a new one may stay queued. Its administrator can turn on the Research Workspace worker."
              )}
            </p>
          )}
          <p>
            {say(
              "cost",
              "Starting this makes {{reading}} model calls to read and at most {{checking}} to check. Your provider may charge for them.",
              {
                reading: number(seen.model_calls.reading),
                checking: number(seen.model_calls.checking_at_most)
              }
            )}
          </p>
        </div>
      )}
      <div className="flex flex-wrap gap-2">
        {seen ? (
          <button
            type="button"
            className={primary}
            disabled={busy || !!run || !seen.can_run || !modelAvailable || !question.trim()}
            onClick={async () => {
              const outcome = await comparison.start({ question, scope, sourceIds: picked, target })
              if (outcome === "started") onClose()
              else setRefused(outcome === "changed")
            }}
          >
            {say("start", "Start comparison")}
          </button>
        ) : (
          <button
            type="submit"
            className={primary}
            disabled={busy || !picked.length || picked.length > MAX_SOURCES || !question.trim()}
          >
            {say("check", "Check sources")}
          </button>
        )}
        <button type="button" className={button} onClick={onClose}>
          {say("cancel", "Cancel")}
        </button>
      </div>
    </form>
  )
}

type Action =
  | { kind: "split" | "dismiss"; at: string; revision: number }
  | { kind: "relabel"; at: string; pair: [string, string]; revision: number }
  | { kind: "merge" | "undo" | "delete"; at: "all"; revision: number }
  | { kind: "research"; at: "research"; content: string }

/** What a research draft is about. The owner's note is not part of it, so saving one does not end the draft. */
const contentOf = (view: ComparisonSnapshot) =>
  isResult(view) ? JSON.stringify([view.run_id, view.groups, view.relations]) : ""

function Opened({
  heading,
  comparison,
  view,
  sources,
  workspaceId,
  openSource,
  again
}: {
  heading: React.RefObject<HTMLHeadingElement>
  comparison: WorkspaceComparison
  view: ComparisonSnapshot
  sources: WorkspaceSource[]
  workspaceId: string
  openSource: OpenSource
  again: () => void
}) {
  const { say, of, date } = useText()
  const { busy, run, history } = comparison
  const [requested, setAction] = useState<Action>()
  const [reason, setReason] = useState("")
  const [marked, setMarked] = useState<string[]>([])
  const [note, setNote] = useState<{ text: string; over: string }>()
  const [query, setQuery] = useState<string>()
  const trigger = useRef<HTMLElement | null>(null)
  const returning = useRef(false)
  // A newer version ends an unfinished change. The typed reason stays for the next decision.
  const action =
    requested?.kind === "research"
      ? requested.content === contentOf(view)
        ? requested
        : undefined
      : requested?.revision === view.revision
        ? requested
        : undefined
  const begin = useCallback((next: Action, event: Click) => {
    trigger.current = event.currentTarget
    setMarked([])
    setAction(next)
  }, [])
  const end = () => setAction(undefined)
  // However a form closes, the focus goes back to its button, once that button works again.
  useEffect(() => {
    if (action) returning.current = true
    if (action || busy || !returning.current) return
    returning.current = false
    const back = trigger.current
    // A filter can hide the changed pair, and its button with it.
    ;(back?.isConnected && !back.closest("[hidden]") ? back : heading.current)?.focus()
  }, [action, busy, heading])
  const save = async (edit: Edit) => {
    if (!(await comparison.edit(edit))) return
    setReason("")
    end()
  }
  const change = { action, begin, end, save, reason, setReason, marked, setMarked, busy }
  const typed = { note, setNote, query, setQuery }

  return (
    <div className="space-y-4">
      <h3 ref={heading} tabIndex={-1} className="text-base font-semibold">
        {view.question}
      </h3>
      {view.state !== "current" && !(run && view.state === "pending") && (
        <p className="text-warn">{of("state", view.state)}</p>
      )}
      <div className="flex flex-wrap gap-2">
        <button type="button" className={button} disabled={busy || !!run} onClick={again}>
          {say("again", "Compare again")}
        </button>
        {isResult(view) && (
          <>
            {view.groups.filter((group) => !group.dismissed).length > 1 && (
              <button
                type="button"
                className={button}
                disabled={busy}
                onClick={(event) => begin({ kind: "merge", at: "all", revision: view.revision }, event)}
              >
                {say("merge", "Merge groups")}
              </button>
            )}
            {view.undo_event_id && (
              <button
                type="button"
                className={button}
                disabled={busy}
                onClick={(event) => begin({ kind: "undo", at: "all", revision: view.revision }, event)}
              >
                {say("undo", "Undo last change")}
              </button>
            )}
            <button
              type="button"
              className={button}
              disabled={busy}
              aria-expanded={!!history}
              onClick={history ? comparison.closeHistory : comparison.loadHistory}
            >
              {history ? say("hideHistory", "Hide history") : say("history", "Show history")}
            </button>
          </>
        )}
        <button
          type="button"
          className={button}
          disabled={busy}
          onClick={(event) => begin({ kind: "delete", at: "all", revision: view.revision }, event)}
        >
          {say("delete", "Delete comparison")}
        </button>
      </div>
      {action?.kind === "delete" && (
        <div role="group" aria-label={say("delete", "Delete comparison")} className={box + " space-y-2"}>
          <p>{say("deleteHint", "This erases the comparison, its changes and your note. It cannot be undone.")}</p>
          <div className="flex flex-wrap gap-2">
            <button type="button" className={primary} disabled={busy} onClick={comparison.remove}>
              {say("deleteConfirm", "Delete for good")}
            </button>
            <button type="button" autoFocus className={button} onClick={end}>
              {say("cancel", "Cancel")}
            </button>
          </div>
        </div>
      )}
      {history && (
        <ol className={box + " space-y-2"}>
          {!history.events.length && <li>{say("noHistory", "No changes yet.")}</li>}
          {history.events.map((event) => (
            <li key={event.event_id}>
              <span className="font-medium">{of("event", event.kind)}</span>{" "}
              <time className="text-text-muted" dateTime={event.created_at}>
                {date(event.created_at)}
              </time>
              {event.reason && <p className="whitespace-pre-wrap">{event.reason}</p>}
            </li>
          ))}
          {history.more && (
            <li>
              <button type="button" className={button} disabled={busy} onClick={comparison.loadHistory}>
                {say("more", "Show more")}
              </button>
            </li>
          )}
        </ol>
      )}
      {isResult(view) && (
        <Result
          comparison={comparison}
          view={view}
          sources={sources}
          workspaceId={workspaceId}
          openSource={openSource}
          change={change}
          typed={typed}
        />
      )}
    </div>
  )
}

/** Kept while the comparison is open, also when a source change hides the findings for a moment. */
type Typed = {
  note?: { text: string; over: string }
  setNote: (value?: { text: string; over: string }) => void
  query?: string
  setQuery: (value?: string) => void
}
type Change = {
  action?: Action
  begin: (next: Action, event: Click) => void
  end: () => void
  save: (edit: Edit) => Promise<void>
  reason: string
  setReason: (value: string) => void
  marked: string[]
  setMarked: (value: string[]) => void
  busy: boolean
}

/** Every structural change needs a reason. `edit` is undefined until the change itself is complete. */
function ChangeForm({
  change,
  edit,
  children
}: {
  change: Change
  edit?: Edit
  children?: React.ReactNode
}) {
  const { say } = useText()
  const { reason, setReason, busy } = change
  return (
    <form
      className={box + " space-y-2 bg-surface2"}
      onSubmit={(event) => {
        event.preventDefault()
        if (edit) void change.save(edit)
      }}
    >
      {children}
      <label className="block space-y-1">
        <span className="font-medium">{say("reason", "Reason")}</span>
        <input
          autoFocus
          className={field}
          maxLength={1000}
          value={reason}
          onChange={(event) => setReason(event.target.value)}
        />
      </label>
      <div className="flex flex-wrap gap-2">
        <button type="submit" className={primary} disabled={busy || !edit || !reason.trim()}>
          {say("save", "Save change")}
        </button>
        <button type="button" className={button} onClick={change.end}>
          {say("cancel", "Cancel")}
        </button>
      </div>
    </form>
  )
}

function Checks({
  legend,
  options,
  value,
  onChange
}: {
  legend: string
  options: { id: string; label: string }[]
  value: string[]
  onChange: (next: string[]) => void
}) {
  return (
    <fieldset className="space-y-1">
      <legend className="font-medium">{legend}</legend>
      {options.map(({ id, label }) => (
        <label key={id} className="flex items-start gap-2">
          <input
            type="checkbox"
            className="mt-1"
            checked={value.includes(id)}
            onChange={(event) =>
              onChange(event.target.checked ? [...value, id] : value.filter((other) => other !== id))
            }
          />
          <span>{label}</span>
        </label>
      ))}
    </fieldset>
  )
}

function Result({
  comparison,
  view,
  sources,
  workspaceId,
  openSource,
  change,
  typed
}: {
  comparison: WorkspaceComparison
  view: ComparisonResult
  sources: WorkspaceSource[]
  workspaceId: string
  openSource: OpenSource
  change: Change
  typed: Typed
}) {
  const { say, of, number } = useText()
  const name = useNames(view.source_ids, sources)
  const { action, begin, busy, reason, marked, setMarked } = change
  const [wanted, setFilter] = useState({ source: "", label: "", period: "", method: "" })
  const [label, setLabel] = useState<Label | "">("")
  const at = (id: string) => view.positions.find((position) => position.id === id)!

  const rows = useMemo(() => {
    const visible = new Set(view.groups.flatMap((group) => (group.dismissed ? [] : group.position_ids)))
    const positions = view.positions.filter((position) => visible.has(position.id))
    const relations = view.relations.filter((relation) => relation.position_ids.every((id) => visible.has(id)))
    return { positions, relations }
  }, [view])
  const [periods, methods] = useMemo(
    () =>
      (["period", "method"] as const).map((dimension) =>
        [...new Set(rows.positions.flatMap((position) => position.scope[dimension].value ?? []))].sort()
      ),
    [rows]
  )
  // A change can take away the last finding with a chosen value. Its filter must not keep hiding the rest.
  const filter = useMemo(
    () => ({
      ...wanted,
      period: periods.includes(wanted.period) ? wanted.period : "",
      method: methods.includes(wanted.method) ? wanted.method : ""
    }),
    [wanted, periods, methods]
  )
  const shown = useMemo(() => {
    const fits = new Set(
      rows.positions
        .filter(
          (position) =>
            (!filter.period || position.scope.period.value === filter.period) &&
            (!filter.method || position.scope.method.value === filter.method)
        )
        .map((position) => position.id)
    )
    const ofSource = new Set(
      rows.positions
        .filter((position) => !filter.source || position.source_id === filter.source)
        .map((position) => position.id)
    )
    const relations = rows.relations.filter(
      (relation) =>
        (!filter.label || relation.label === filter.label) &&
        relation.position_ids.every((id) => fits.has(id)) &&
        relation.position_ids.some((id) => ofSource.has(id))
    )
    const paired = new Set(relations.flatMap((relation) => relation.position_ids))
    const positions = rows.positions.filter(
      ({ id }) => fits.has(id) && ofSource.has(id) && (!filter.label || paired.has(id))
    )
    return { relations: new Set(relations), ids: new Set(positions.map((position) => position.id)) }
  }, [rows, filter])
  // The server's order of a pair means nothing, so show it in the order of the sources.
  const pairs = useMemo(() => {
    const found = new Map(rows.positions.map((position) => [position.id, position]))
    const place = (position: ComparisonPosition) => view.source_ids.indexOf(position.source_id)
    return rows.relations.map((relation) => {
      const [left, right] = relation.position_ids.map((id) => found.get(id)!).sort((a, b) => place(a) - place(b))
      const names = { left: name(left.source_id), right: name(right.source_id) }
      return { relation, left, right, title: say("pair", "{{left}} and {{right}}", names) }
    })
  }, [rows, view.source_ids, name, say])
  const relabel = useCallback(
    (relation: Relation, event: Click) => {
      setLabel("")
      const pair = relation.position_ids
      begin({ kind: "relabel", at: pair.join(), pair, revision: view.revision }, event)
    },
    [begin, view.revision]
  )
  const count = (value: Label) => rows.relations.filter((relation) => relation.label === value).length

  const searches = new Map(view.searches.map((search) => [search.source_id, search]))
  const skipped = view.coverage.filter((item) => item.state !== "usable")
  const total = (state: string) => view.searches.filter((search) => search.state === state).length
  const groups = view.groups.filter((group) => !group.dismissed)
  const dismissed = view.groups.length - groups.length
  const select = (key: keyof typeof filter, title: string, all: string, options: [string, string][]) => (
    <select
      aria-label={title}
      className={field}
      value={filter[key]}
      onChange={(event) => setFilter({ ...filter, [key]: event.target.value })}
    >
      <option value="">{all}</option>
      {options.map(([value, option]) => (
        <option key={value} value={value}>
          {option}
        </option>
      ))}
    </select>
  )

  return (
    <>
      <div className={box + " space-y-2"}>
        <p className="font-medium">
          {say(
            "coverage",
            "{{total}} sources chosen: {{searched}} searched, {{skipped}} skipped, {{incomplete}} incomplete, {{silent}} without a position",
            {
              total: number(view.coverage.length),
              searched: number(view.searches.length),
              skipped: number(skipped.length),
              incomplete: number(total("incomplete")),
              silent: number(total("no_position"))
            }
          )}
        </p>
        <ul className="grid gap-1 sm:grid-cols-2">
          {view.coverage.map(({ source_id, state }) => {
            const search = searches.get(source_id)
            return (
              <li key={source_id} className="flex flex-wrap gap-x-2">
                <span className="font-medium">{name(source_id)}</span>
                <span className="text-text-muted">
                  {!search
                    ? say("skippedSource", "Skipped: {{why}}", { why: of("skipped", state) })
                    : search.state === "no_position"
                      ? say("noPosition", "No position found")
                      : search.state === "incomplete"
                        ? search.omitted === 1
                          ? say("incompleteOne", "Search incomplete: 1 possible finding left out")
                          : say("incomplete", "Search incomplete: {{n}} possible findings left out", {
                              n: number(search.omitted)
                            })
                        : say("found", "{{n}} found", {
                            n: number(view.positions.filter((p) => p.source_id === source_id).length)
                          })}
                </span>
              </li>
            )
          })}
        </ul>
        <p className="text-text-muted">
          {say("independence", "Whether these sources are independent of each other is unknown.")}
        </p>
        {view.skipped_pairs > 0 && (
          <p className="text-warn">
            {view.skipped_pairs === 1
              ? say("pairLimitOne", "1 pair was not compared because of the limit.")
              : say("pairLimit", "{{n}} pairs were not compared because of the limit.", {
                  n: number(view.skipped_pairs)
                })}
          </p>
        )}
      </div>

      {action?.kind === "undo" && view.undo_event_id && (
        <ChangeForm change={change} edit={{ kind: "undo", event_id: view.undo_event_id, reason }} />
      )}
      {action?.kind === "merge" && (
        <ChangeForm
          change={change}
          edit={marked.length > 1 ? { kind: "merge", group_ids: marked, reason } : undefined}
        >
          <Checks
            legend={say("mergeHint", "Choose the groups to merge")}
            options={groups.map((group, i) => ({
              id: group.id,
              label: say("mergeGroup", "Merge Group {{n}}", { n: number(i + 1) })
            }))}
            value={marked}
            onChange={setMarked}
          />
        </ChangeForm>
      )}

      {!view.positions.length ? (
        <p>{say("nothing", "No comparable positions in this selection.")}</p>
      ) : (
        <>
          <div className="grid min-w-0 gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {select(
              "source",
              say("filterSource", "Filter by source"),
              say("allSources", "All sources"),
              view.searches.map(({ source_id }) => [source_id, name(source_id)])
            )}
            {select(
              "label",
              say("filterLabel", "Filter by result"),
              say("allLabels", "All results"),
              LABELS.map((value) => [value, `${of("label", value)} (${number(count(value))})`])
            )}
            {select(
              "period",
              say("filterPeriod", "Filter by period"),
              say("allPeriods", "All periods"),
              periods.map((value) => [value, value])
            )}
            {select(
              "method",
              say("filterMethod", "Filter by method"),
              say("allMethods", "All methods"),
              methods.map((value) => [value, value])
            )}
          </div>
          <p role="status">
            {say("shown", "Showing {{n}} of {{total}} findings and {{pairs}} of {{allPairs}} pairs", {
              n: number(shown.ids.size),
              total: number(rows.positions.length),
              pairs: number(shown.relations.size),
              allPairs: number(rows.relations.length)
            })}
          </p>
          {groups.map((group, i) => {
            const title = say("group", "Group {{n}}", { n: number(i + 1) })
            const open = action?.at === group.id ? action.kind : undefined
            return (
              <div key={group.id} role="group" aria-label={title} className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h4 className="font-semibold">{title}</h4>
                  <div className="flex flex-wrap gap-2">
                    {group.position_ids.length > 1 && (
                      <button
                        type="button"
                        className={button}
                        disabled={busy}
                        onClick={(event) => begin({ kind: "split", at: group.id, revision: view.revision }, event)}
                      >
                        {say("split", "Split group")}
                      </button>
                    )}
                    <button
                      type="button"
                      className={button}
                      disabled={busy}
                      onClick={(event) => begin({ kind: "dismiss", at: group.id, revision: view.revision }, event)}
                    >
                      {say("dismiss", "Dismiss group")}
                    </button>
                  </div>
                </div>
                {open === "dismiss" && (
                  <ChangeForm change={change} edit={{ kind: "dismiss", group_id: group.id, reason }} />
                )}
                {open === "split" && (
                  <ChangeForm
                    change={change}
                    edit={
                      marked.length && marked.length < group.position_ids.length
                        ? {
                            kind: "split",
                            group_id: group.id,
                            parts: [
                              group.position_ids.filter((id) => !marked.includes(id)),
                              group.position_ids.filter((id) => marked.includes(id))
                            ],
                            reason
                          }
                        : undefined
                    }
                  >
                    <Checks
                      legend={say("splitHint", "Choose the findings for a new group")}
                      options={group.position_ids.map((id) => ({
                        id,
                        label: say("move", "Move {{title}}: {{finding}}", {
                          title: name(at(id).source_id),
                          finding: at(id).assertion
                        })
                      }))}
                      value={marked}
                      onChange={setMarked}
                    />
                  </ChangeForm>
                )}
                <div className="grid gap-2 [grid-template-columns:repeat(auto-fit,minmax(min(100%,16rem),1fr))]">
                  {/* Filters only hide: building hundreds of rows again on every change is slow. */}
                  {group.position_ids.map((id) => (
                    <div key={id} hidden={!shown.ids.has(id)} className="min-w-0">
                      <Finding position={at(id)} title={name(at(id).source_id)} openSource={openSource} />
                    </div>
                  ))}
                </div>
              </div>
            )
          })}
          {dismissed > 0 && (
            <p className="text-text-muted">
              {dismissed === 1
                ? say("dismissedOne", "1 dismissed group")
                : say("dismissedMany", "{{n}} dismissed groups", { n: number(dismissed) })}
            </p>
          )}
          <h4 className="font-semibold">{say("pairs", "Compared pairs")}</h4>
          <ul className="space-y-2">
            {pairs.map(({ relation, left, right, title }) => {
              const key = relation.position_ids.join()
              return (
                <li key={key} hidden={!shown.relations.has(relation)}>
                  <div role="group" aria-label={title} className={box + " space-y-1"}>
                    <Pair relation={relation} left={left} right={right} name={name} busy={busy} relabel={relabel} />
                    {action?.kind === "relabel" && action.at === key && (
                      <ChangeForm
                        change={change}
                        edit={
                          !label || label === relation.label
                            ? undefined
                            : { kind: "relabel", position_ids: action.pair, label, reason }
                        }
                      >
                        <label className="block space-y-1">
                          <span className="font-medium">{say("newLabel", "New label")}</span>
                          <select
                            className={field}
                            value={label}
                            onChange={(event) => setLabel(event.target.value as Label)}
                          >
                            <option value="">{say("chooseLabel", "Choose a label")}</option>
                            {LABELS.map((value) => (
                              <option key={value} value={value} disabled={value === relation.label}>
                                {say("useLabel", "Use: {{label}}", { label: of("label", value) })}
                              </option>
                            ))}
                          </select>
                        </label>
                      </ChangeForm>
                    )}
                  </div>
                </li>
              )
            })}
          </ul>
        </>
      )}
      <Next
        comparison={comparison}
        view={view}
        name={name}
        workspaceId={workspaceId}
        change={change}
        typed={typed}
      />
    </>
  )
}

const Pair = React.memo(function Pair({
  relation,
  left,
  right,
  name,
  busy,
  relabel
}: {
  relation: Relation
  left: ComparisonPosition
  right: ComparisonPosition
  name: (id: string) => string
  busy: boolean
  relabel: (relation: Relation, event: Click) => void
}) {
  const { say, of } = useText()
  const list = (names: Relation["unknown"]) => names.map((d) => of("dimension", d).toLocaleLowerCase()).join(", ")
  const what = list(relation.unknown)
  const decided = ["opposite_findings", "compatible_findings"].includes(relation.explanation)
  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <strong>{of("label", relation.label)}</strong>
        {relation.tags.map((tag) => (
          <span key={tag} className={chip}>
            {of("tag", tag)}
          </span>
        ))}
      </div>
      <p>
        <span className="font-medium">{name(left.source_id)}:</span> {left.assertion}
      </p>
      <p>
        <span className="font-medium">{name(right.source_id)}:</span> {right.assertion}
      </p>
      <p className="text-text-muted">{of("explanation", relation.explanation)}</p>
      {what &&
        (decided ? (
          <p className="text-warn">
            {say(
              "leftOut",
              "Neither source states: {{what}}. Check that both findings mean the same thing.",
              { what }
            )}
          </p>
        ) : (
          <p>{say("unknown", "Unknown: {{what}}", { what })}</p>
        ))}
      {decided && relation.settled.length > 0 && (
        <p className="text-warn">
          {say(
            "settled",
            "Worded differently, but the model took it to mean the same: {{what}}. Compare both findings before you rely on this label.",
            { what: list(relation.settled) }
          )}
        </p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-text-muted">
          {relation.label === relation.machine_label
            ? say("suggested", "Suggested by the check. Not reviewed.")
            : say("decided", "Your label: {{label}}. Suggested: {{suggested}}.", {
                label: of("label", relation.label),
                suggested: of("label", relation.machine_label)
              })}
        </p>
        <button type="button" className={button} disabled={busy} onClick={(event) => relabel(relation, event)}>
          {say("relabel", "Change label")}
        </button>
      </div>
    </>
  )
})

const Finding = React.memo(function Finding({
  position,
  title,
  openSource
}: {
  position: ComparisonPosition
  title: string
  openSource: OpenSource
}) {
  const { say, of, number } = useText()
  const quote = (passage: ComparisonPosition["passages"][number], key: React.Key) => (
    <blockquote key={key} className="border-l-2 border-primary pl-2">
      <p className="whitespace-pre-wrap">{`“${passage.snippet}”`}</p>
      <p className="text-xs text-text-muted">
        <span>
          {say("location", "Characters {{start}}–{{end}}", {
            start: number(passage.start),
            end: number(passage.end)
          })}
        </span>{" "}
        <button
          type="button"
          className="min-h-6 text-primary underline"
          aria-label={say("openSource", "Open {{title}}", { title })}
          onClick={(event) => openSource({ sourceId: position.source_id, excerpt: passage.snippet, start: passage.start }, event)}
        >
          {say("open", "Open")}
        </button>
      </p>
    </blockquote>
  )
  const known = DIMENSIONS.filter((dimension) => position.scope[dimension].value !== null)
  const unknown = DIMENSIONS.filter((dimension) => position.scope[dimension].value === null)
  return (
    <article aria-label={title} className={box + " h-full space-y-2"}>
      <h5 className="font-semibold">{title}</h5>
      <p>{position.assertion}</p>
      <p>
        {of("direction", position.direction)}
        {position.magnitude && ` · ${position.magnitude}`}
      </p>
      {position.passages.length ? (
        position.passages.map(quote)
      ) : (
        <p className="text-warn">{say("noQuote", "No confirmed passage supports this finding.")}</p>
      )}
      <div>
        <p className="font-medium">{say("limitations", "Limitations")}</p>
        <p>{position.limitations ?? say("noLimitations", "None found in the text that was read.")}</p>
      </div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5">
        {known.map((dimension) => (
          <React.Fragment key={dimension}>
            <dt className="text-text-muted">{of("dimension", dimension)}</dt>
            <dd>{position.scope[dimension].value}</dd>
          </React.Fragment>
        ))}
      </dl>
      {unknown.length > 0 && (
        <ul className="text-text-muted">
          {unknown.map((dimension) => (
            <li key={dimension}>
              {`${of("dimension", dimension)}: ${of("gap", position.scope[dimension].unknown_because ?? "not_checked")}`}
            </li>
          ))}
        </ul>
      )}
      {known.some((dimension) => position.scope[dimension].passages.length) && (
        <details>
          <summary className="cursor-pointer">{say("where", "Where the details are stated")}</summary>
          <div className="space-y-2 pt-1">
            {known.map((dimension) =>
              position.scope[dimension].passages.length ? (
                <div key={dimension}>
                  <p className="text-text-muted">{of("dimension", dimension)}</p>
                  {position.scope[dimension].passages.map(quote)}
                </div>
              ) : null
            )}
          </div>
        </details>
      )}
    </article>
  )
})

/** What the owner thinks would settle the question, and an optional research run they confirm themselves. */
function Next({
  comparison,
  view,
  name,
  workspaceId,
  change,
  typed
}: {
  comparison: WorkspaceComparison
  view: ComparisonResult
  name: (sourceId: string) => string
  workspaceId: string
  change: Change
  typed: Typed
}) {
  const { say, of } = useText()
  const { busy, launched } = comparison
  const saved = view.note?.text ?? ""
  const { note, setNote, setQuery } = typed
  const text = note?.text ?? saved
  const drafting = change.action?.kind === "research"
  // Untouched, the draft follows the comparison. Once edited, it is the owner's own text.
  const draft = useMemo(
    () => (drafting ? buildComparisonResearchQuery(view, name, { say, of }) : ""),
    [drafting, view, name, say, of]
  )
  const query = typed.query ?? draft
  const endDraft = () => {
    setQuery(undefined)
    change.end()
  }
  return (
    <div className={box + " space-y-3"}>
      <form
        className="space-y-2"
        onSubmit={async (event) => {
          event.preventDefault()
          if (await comparison.edit({ kind: "settlement_note", text })) setNote(undefined)
        }}
      >
        <label className="block space-y-1">
          <span className="font-medium">{say("settle", "What would settle this?")}</span>
          <textarea
            rows={2}
            maxLength={2000}
            className={field}
            value={text}
            onChange={(event) => setNote({ text: event.target.value, over: note?.over ?? saved })}
          />
        </label>
        {view.note && <p className="text-xs text-text-muted">{say("yours", "Written by you")}</p>}
        {note && saved && saved !== note.over && saved !== note.text && (
          <p role="status" className="whitespace-pre-wrap text-warn">
            {say("newerNote", "This note was changed elsewhere. Saving yours replaces it: {{note}}", { note: saved })}
          </p>
        )}
        <button type="submit" className={button} disabled={busy || text.trim() === saved.trim()}>
          {say("saveNote", "Save note")}
        </button>
      </form>
      <button
        type="button"
        className={button}
        disabled={busy}
        onClick={(event) => change.begin({ kind: "research", at: "research", content: contentOf(view) }, event)}
      >
        {say("research", "Preview research")}
      </button>
      {drafting && (
        <form
          className="space-y-2"
          onSubmit={async (event) => {
            event.preventDefault()
            if (await comparison.research(query)) endDraft()
          }}
        >
          <label className="block space-y-1">
            <span className="font-medium">{say("researchQuestion", "Research question")}</span>
            <textarea
              autoFocus
              required
              rows={8}
              maxLength={4000}
              className={field}
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
          <p>
            {say(
              "researchHint",
              "Nothing has been sent yet. Everything in this box goes to your research provider, so remove what should stay private. Your sources are passed as references. This may cost money."
            )}
          </p>
          <div className="flex flex-wrap gap-2">
            <button type="submit" className={primary} disabled={busy || !query.trim()}>
              {say("startResearch", "Start research")}
            </button>
            <button type="button" className={button} onClick={endDraft}>
              {say("cancel", "Cancel")}
            </button>
          </div>
        </form>
      )}
      {launched && (
        <p role="status">
          {say(
            "launched",
            "Research started. This comparison stays as it is. When the run is done, import what you want to keep and start a new comparison."
          )}{" "}
          <Link
            className="text-primary underline"
            to={buildResearchLaunchPath({
              run: launched,
              from: "research-workspace",
              sourceWorkspaceId: workspaceId
            })}
          >
            {say("openRun", "Open the research run")}
          </Link>
        </p>
      )}
    </div>
  )
}
