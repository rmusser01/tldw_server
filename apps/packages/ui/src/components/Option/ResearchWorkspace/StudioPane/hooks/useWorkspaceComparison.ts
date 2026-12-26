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
  | "offline"
  | "ready"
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
  superseded: "superseded",
  gone: "changed"
}
const statusOf = (error: unknown) => (error as { status?: number })?.status ?? 0

type Workspace = Pick<ReturnType<typeof useWorkspaceStore.getState>, "sources" | "selectedSourceIds">

/** The document behind each source of a comparison, or null once the source has left the selection. */
function documents(view: ComparisonSnapshot, { sources, selectedSourceIds }: Workspace) {
  const media = new Map(sources.map((source) => [source.id, source.mediaId]))
  return view.source_ids.map((id) => (selectedSourceIds.includes(id) ? (media.get(id) ?? null) : null))
}

/** The server can lag behind a local source change. Never show findings from a source that is gone or replaced here. */
function current(view: ComparisonSnapshot, read: Workspace, now: Workspace): ComparisonSnapshot {
  const before = documents(view, read)
  const same = documents(view, now).every((media, i) => media !== null && media === before[i])
  if (!isResult(view) || same) return view
  const { comparison_id, revision, question, scope, source_ids } = view
  return { comparison_id, revision, question, scope, source_ids, state: "stale" }
}

/** Private results live only while this screen is open. Nothing here is saved in the browser. */
export function useWorkspaceComparison(workspace: string, scope: string) {
  const client = useMemo(() => comparisonClient(workspace, scope), [workspace, scope])
  const sources = useWorkspaceStore((state) => state.sources)
  const selected = useWorkspaceStore((state) => state.selectedSourceIds)
  const [list, setList] = useState<{ items: ComparisonSummary[]; more: boolean }>()
  /** The open comparison, with the workspace as it was when the server was asked. */
  const [held, setHeld] = useState<{ view: ComparisonSnapshot; read: Workspace }>()
  const [preview, setPreview] = useState<ComparisonPreflight>()
  const [run, setRun] = useState<{ operation: string; state: string }>()
  const [history, setHistory] = useState<History>()
  const [launched, setLaunched] = useState<string>()
  const [notice, setNotice] = useState<ComparisonNotice>()
  const [busy, setBusy] = useState(false)
  const session = useRef<AbortController | null>(null)
  const running = useRef(false)
  const refresh = useRef<Promise<unknown> | undefined>(undefined)
  const reload = useRef<() => void>(undefined)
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
    setHeld(undefined)
    setPreview(undefined)
    setHistory(undefined)
    setLaunched(undefined)
  }, [])

  const read = useCallback<Job>(
    async (signal) => {
      const id = opened.current
      if (!id) return
      const asked = useWorkspaceStore.getState()
      const next = await client.open(id, signal)
      if (!signal.aborted && opened.current === id) setHeld({ view: next, read: asked })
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

  /** `quiet` is for reads the owner did not ask for, so there is no button to press again. */
  const attemptJob = useCallback(
    async (job: Job, signal: AbortSignal, quiet = false) => {
      try {
        await job(signal)
        if (!signal.aborted) setNotice((notice) => (notice === "offline" ? undefined : notice))
        return !signal.aborted
      } catch (error) {
        if (signal.aborted) return false
        const status = statusOf(error)
        const failed = quiet ? "offline" : (REFUSED[status] ?? "unconfirmed")
        setNotice(LOST.includes(status) ? "unavailable" : failed)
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
      for (let turn = 0; active(); turn++) {
        if (!RUNNING.includes(state)) {
          followed.current = undefined
          setRun(undefined)
          if (state !== "installed") setNotice(ENDED[state] ?? "failed")
          await attemptJob(async (signal) => void (await Promise.all([read(signal), readList(signal)])), signal, true)
          return
        }
        setRun({ operation, state })
        try {
          if (turn || first) await pause(signal, turn < 5 ? 1000 : turn < 30 ? 3000 : 10_000)
          const seen = await client.status(operation, signal)
          if (!active()) return
          setNotice((notice) => (notice === "offline" ? undefined : notice))
          state = seen.state
          if (state === "installed") {
            opened.current ??= seen.comparison_id
            setNotice(opened.current === seen.comparison_id ? "ready" : "finished")
          }
        } catch (error) {
          if (!active()) return
          // A missed answer says nothing about the run, which may cost money. Keep it on screen and ask again.
          if (LOST.includes(statusOf(error))) state = "gone"
          else setNotice("offline")
        }
      }
    },
    [attemptJob, client, read, readList]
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
      const mine = attemptJob((signal) => (opened.current ? read(signal) : readList(signal)), controller.signal, true)
      refresh.current = mine
      void mine.then(() => {
        if (refresh.current === mine) refresh.current = undefined
      })
    }
    reload.current = load
    window.addEventListener("focus", load)
    load()
    if (followed.current) void follow(followed.current.operation)
    return () => {
      controller.abort()
      stopAccount()
      stopWorkspace()
      window.removeEventListener("focus", load)
    }
  }, [workspace, scope, hide, read, readList, attemptJob, follow])

  // Checked while drawing, so a removed or replaced source takes its findings away in the same frame.
  const view = useMemo(
    () => held && current(held.view, held.read, { sources, selectedSourceIds: selected }),
    [held, sources, selected]
  )
  const changed = held && String(documents(held.view, { sources, selectedSourceIds: selected }))
  const known = held && String(documents(held.view, held.read))
  // Other sources do not matter here. Reading again for them would only disturb the owner.
  useEffect(() => {
    if (changed !== known) reload.current?.()
  }, [changed, known])
  return {
    list,
    view,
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
    /** "changed" only when the server refused the version: after a lost reply the run may well exist. */
    start: async (draft: Draft): Promise<"started" | "changed" | "failed"> => {
      let changed = false
      const started = await perform(async (signal) => {
        if (!preview) return
        const fingerprint = preview.selection_fingerprint
        const seen = await client
          .submit(draft, fingerprint, attemptFor("run", draft, fingerprint).id, signal)
          .catch((error) => {
            changed = statusOf(error) === 409
            throw error
          })
        if (signal.aborted) return
        // Answered. The next press is a new run, even for the same question.
        attempt.current = undefined
        opened.current = undefined
        hide()
        void follow(seen.operation_id, seen.state)
      })
      return started ? "started" : changed ? "changed" : "failed"
    },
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
        const asked = useWorkspaceStore.getState()
        const answer = await client.open(view.comparison_id, signal)
        const latest = current(answer, asked, useWorkspaceStore.getState())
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
