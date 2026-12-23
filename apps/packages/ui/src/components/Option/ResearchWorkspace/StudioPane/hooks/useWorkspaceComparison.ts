import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import {
  comparisonClient,
  isResult,
  type ComparisonEvent,
  type ComparisonPreflight,
  type ComparisonResult,
  type ComparisonSnapshot,
  type ComparisonSummary,
  type Draft,
  type Edit
} from "@/services/workspace-comparisons"
import { useWorkspaceStore } from "@/store/workspace"
import { buildResearchWorkspaceServerSourceSignature } from "@/store/workspace-api"
import { newUuid } from "@/utils/uuid"
import { pause } from "./useClaimReview"

export type ComparisonNotice =
  | "retired"
  | "unavailable"
  | "changed"
  | "refused"
  | "occupied"
  | "cannotStart"
  | "unconfirmed"
  | "failed"
  | "canceled"
  | "expired"
  | "superseded"
  | "finished"
type Job = (signal: AbortSignal) => Promise<void>
type History = { revision: number; events: ComparisonEvent[]; more: boolean }

const RUNNING = ["awaiting_admission", "queued", "running", "retrying", "awaiting_installation"]
const LOST = [401, 403, 404, 412]
const REFUSED: Record<number, ComparisonNotice> = {
  409: "changed",
  422: "refused",
  429: "occupied",
  503: "cannotStart"
}
const ENDED: Record<string, ComparisonNotice> = {
  canceled: "canceled",
  expired: "expired",
  superseded: "superseded"
}

/** The server can lag behind a local source change. Never show findings from a source that is gone here. */
function current(view: ComparisonSnapshot): ComparisonSnapshot {
  const { sources, selectedSourceIds } = useWorkspaceStore.getState()
  const here = new Set(sources.map((source) => source.id).filter((id) => selectedSourceIds.includes(id)))
  if (!isResult(view) || view.source_ids.every((id) => here.has(id))) return view
  const { comparison_id, revision, question, scope, source_ids } = view
  return { comparison_id, revision, question, scope, source_ids, state: "stale" }
}

/** Private results live only while this screen is open. Nothing here is saved in the browser. */
export function useWorkspaceComparison(workspace: string, scope: string) {
  const client = useMemo(() => comparisonClient(workspace, scope), [workspace, scope])
  const sources = useWorkspaceStore((state) => state.sources)
  const selected = useWorkspaceStore((state) => state.selectedSourceIds)
  const membership = useMemo(
    () => JSON.stringify([buildResearchWorkspaceServerSourceSignature(sources), selected]),
    [sources, selected]
  )
  const [list, setList] = useState<{ items: ComparisonSummary[]; more: boolean }>()
  const [view, setView] = useState<ComparisonSnapshot>()
  const [preview, setPreview] = useState<ComparisonPreflight>()
  const [run, setRun] = useState<{ operation: string; state: string }>()
  const [history, setHistory] = useState<History>()
  const [launched, setLaunched] = useState<string>()
  const [notice, setNotice] = useState<ComparisonNotice>()
  const [busy, setBusy] = useState(false)
  const session = useRef<AbortController | null>(null)
  const running = useRef(false)
  const refresh = useRef<Promise<unknown> | undefined>(undefined)
  const opened = useRef<string | undefined>(undefined)
  const followed = useRef<{ operation: string } | undefined>(undefined)
  const attempt = useRef<{ key: string; id: string; at: string } | undefined>(undefined)

  /** The same request keeps its ID, so pressing the button again after a lost reply cannot act twice. */
  function attemptFor(...request: unknown[]) {
    const key = JSON.stringify(request)
    if (attempt.current?.key !== key)
      attempt.current = { key, id: newUuid(), at: new Date().toISOString() }
    return attempt.current
  }

  const hide = useCallback(() => {
    setView(undefined)
    setPreview(undefined)
    setHistory(undefined)
    setLaunched(undefined)
  }, [])

  const read = useCallback<Job>(
    async (signal) => {
      const id = opened.current
      if (!id) return
      const next = await client.open(id, signal)
      if (!signal.aborted && opened.current === id) setView(current(next))
    },
    [client]
  )
  const readList = useCallback<Job>(
    async (signal) => {
      const page = await client.list(0, signal)
      if (!signal.aborted) setList({ items: page.comparisons, more: page.has_more })
    },
    [client]
  )

  const attemptJob = useCallback(
    async (job: Job, signal: AbortSignal) => {
      try {
        await job(signal)
        return !signal.aborted
      } catch (error) {
        if (signal.aborted) return false
        const status = (error as { status?: number })?.status ?? 0
        setNotice(LOST.includes(status) ? "unavailable" : (REFUSED[status] ?? "unconfirmed"))
        if (LOST.includes(status)) {
          opened.current = undefined
          setList(undefined)
          hide()
        }
        if (status === 409) {
          setPreview(undefined)
          await read(signal).catch(() => {
            if (!signal.aborted) hide()
          })
        }
        return false
      }
    },
    [hide, read]
  )

  /** One action at a time. It waits for a background read, so a press is never lost. */
  const perform = useCallback(
    async (job: Job) => {
      const signal = session.current?.signal
      if (!signal || signal.aborted || running.current) return false
      running.current = true
      setBusy(true)
      if (refresh.current) await refresh.current
      if (signal.aborted) return false
      setNotice(undefined)
      const done = await attemptJob(job, signal)
      if (!signal.aborted) {
        running.current = false
        setBusy(false)
      }
      return done
    },
    [attemptJob]
  )

  const follow = useCallback(
    async (operation: string, first?: string) => {
      const signal = session.current?.signal
      if (!signal) return
      const mine = { operation }
      followed.current = mine
      const active = () => !signal.aborted && followed.current === mine
      let state = first ?? "queued"
      try {
        for (let turn = 0; active(); turn++) {
          if (!RUNNING.includes(state)) {
            followed.current = undefined
            setRun(undefined)
            if (state !== "installed") setNotice(ENDED[state] ?? "failed")
            await Promise.all([read(signal), readList(signal)])
            return
          }
          setRun({ operation, state })
          if (turn || first) await pause(signal, turn < 5 ? 1000 : turn < 30 ? 3000 : 10_000)
          const seen = await client.status(operation, signal)
          if (!active()) return
          state = seen.state
          if (state === "installed") {
            opened.current ??= seen.comparison_id
            if (opened.current !== seen.comparison_id) setNotice("finished")
          }
        }
      } catch {
        if (!active()) return
        followed.current = undefined
        setRun(undefined)
        setNotice("unconfirmed")
      }
    },
    [client, read, readList]
  )

  useEffect(() => {
    const controller = new AbortController()
    session.current = controller
    running.current = false
    refresh.current = undefined
    setBusy(false)
    hide()
    const retire = () => {
      controller.abort()
      opened.current = followed.current = attempt.current = undefined
      hide()
      setList(undefined)
      setRun(undefined)
      setBusy(false)
      setNotice("retired")
    }
    const stopAccount = watchChatAccountChanges((changed) => {
      if (changed) retire()
    })
    const stopWorkspace = useWorkspaceStore.subscribe((state) => {
      if (state.workspaceId !== workspace || state.serverWorkspace?.scopeKey !== scope) retire()
    })
    // In the background: nothing is disabled, so the owner keeps their place on the screen.
    const load = () => {
      if (running.current || refresh.current || controller.signal.aborted) return
      const mine = attemptJob((signal) => (opened.current ? read(signal) : readList(signal)), controller.signal)
      refresh.current = mine
      void mine.then(() => {
        if (refresh.current === mine) refresh.current = undefined
      })
    }
    window.addEventListener("focus", load)
    load()
    if (followed.current) void follow(followed.current.operation)
    return () => {
      controller.abort()
      stopAccount()
      stopWorkspace()
      window.removeEventListener("focus", load)
    }
  }, [workspace, scope, membership, hide, read, readList, attemptJob, follow])

  // Checked while drawing too, so a removed source takes its findings away in the same frame.
  const shown = view && current(view)
  return {
    list,
    view: shown,
    preview,
    run,
    history: history && history.revision === view?.revision ? history : undefined,
    launched,
    notice,
    busy,
    open: (item: ComparisonSummary) =>
      perform(async (signal) => {
        opened.current = item.comparison_id
        hide()
        const pending = item.pending_operation_id
        if (pending && pending !== followed.current?.operation) void follow(pending)
        await read(signal)
      }),
    close: () =>
      perform(async (signal) => {
        opened.current = undefined
        hide()
        await readList(signal)
      }),
    moreComparisons: () =>
      perform(async (signal) => {
        const page = await client.list(list?.items.length ?? 0, signal)
        if (!signal.aborted)
          setList((seen) => ({ items: [...(seen?.items ?? []), ...page.comparisons], more: page.has_more }))
      }),
    dropPreview: () => setPreview(undefined),
    check: (sourceIds: string[]) =>
      perform(async (signal) => {
        const seen = await client.preflight(sourceIds, signal)
        if (!signal.aborted) setPreview(seen)
      }),
    start: (draft: Draft) =>
      perform(async (signal) => {
        if (!preview) return
        const fingerprint = preview.selection_fingerprint
        const seen = await client.submit(draft, fingerprint, attemptFor("run", draft, fingerprint).id, signal)
        if (signal.aborted) return
        opened.current = undefined
        hide()
        void follow(seen.operation_id, seen.state)
      }),
    stop: () =>
      perform(async (signal) => {
        if (!run) return
        const seen = await client.cancel(run.operation, signal)
        if (!signal.aborted) void follow(run.operation, seen.state)
      }),
    edit: (change: Edit) =>
      perform(async (signal) => {
        if (!isResult(view)) return
        const id = attemptFor("edit", view.comparison_id, view.revision, change).id
        await client.edit(view, change, id, signal)
        await read(signal)
      }),
    loadHistory: () =>
      perform(async (signal) => {
        if (!view) return
        const prior = history?.revision === view.revision ? history.events : []
        const page = await client.history(view.comparison_id, prior.at(-1)?.revision ?? 0, signal)
        if (!signal.aborted)
          setHistory({ revision: view.revision, events: [...prior, ...page.events], more: page.has_more })
      }),
    closeHistory: () => setHistory(undefined),
    remove: () =>
      perform(async (signal) => {
        if (!view) return
        const target = { comparison_id: view.comparison_id, expected_revision: view.revision }
        await client.remove(target, attemptFor("remove", target).id, signal)
        if (signal.aborted) return
        opened.current = undefined
        hide()
        await readList(signal)
      }),
    /** Look at the comparison again first. A run must not start from groups or sources the owner no longer sees. */
    research: (query: string) =>
      perform(async (signal) => {
        if (!isResult(view)) return
        const latest = current(await client.open(view.comparison_id, signal))
        if (latest.revision !== view.revision || latest.state !== view.state)
          throw Object.assign(new Error("The comparison changed."), { status: 409 })
        const { id, at } = attemptFor("research", view.comparison_id, view.revision, query)
        const usable = (latest as ComparisonResult).searches.map((search) => search.source_id)
        const started = await client.research(usable, { id, query, createdAt: at }, signal)
        if (!signal.aborted) setLaunched(started)
      })
  }
}

export type WorkspaceComparison = ReturnType<typeof useWorkspaceComparison>
