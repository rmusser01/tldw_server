import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { downloadBlob } from "@/utils/download-blob"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import {
  CANNOT_CHECK,
  type CannotCheck,
  claimLedgerClient,
  type LedgerRow,
  type LedgerSnapshot,
  type ReviewAction,
  type ReviewEvent,
  type WorksheetFormat
} from "@/services/workspace-claim-ledger"
import { useWorkspaceStore } from "@/store/workspace"
import { buildResearchWorkspaceServerSourceSignature } from "@/store/workspace-api"
import type { GeneratedArtifact } from "@/types/workspace"
import { newUuid } from "@/utils/uuid"

type Client = ReturnType<typeof claimLedgerClient>
type Job = Awaited<ReturnType<Client["poll"]>>
type Notice =
  | CannotCheck
  | "retired"
  | "offline"
  | "changed"
  | "unavailable"
  | "failed"
  | "cancelled"
  | "superseded"
  | "expired"
  | "quota"
  | "invalid"
  | "checking"
  | "still"
  | "installing"
  | "retry"
  | "installed"
type Request = (signal: AbortSignal) => Promise<void>
type History = { id: string; revision: number; earlier: boolean; events: ReviewEvent[]; more: boolean }
type Workspace = Pick<ReturnType<typeof useWorkspaceStore.getState>, "sources" | "selectedSourceIds">
type Held = { view: LedgerSnapshot; read: Workspace }

/** A read of a checked table repeats these while they hold. It never reports a table that is too long. */
const SOURCE_REASONS = CANNOT_CHECK.filter((code) => code !== "too_many_rows" && code !== "row_too_long")
const LOST = [401, 403, 404, 412]
const revisionOf = (view?: LedgerSnapshot) => (view && "revision" in view ? view.revision : -1)

/** Only a missing answer may leave private passages on screen. Every other failure takes them away. */
export function unanswered(error: unknown) {
  const { status, name } = (error ?? {}) as { status?: number; name?: string }
  if (status === undefined) return error instanceof TypeError || name === "TimeoutError"
  return status === 0 || status === 408 || status === 429 || status >= 500
}

/** A server read can race a local source change. Never show a passage whose source is gone or replaced here. */
function shown({ view, read }: Held, now: Workspace): LedgerSnapshot {
  if (view.state !== "current") return view
  const media = (id: string, { sources, selectedSourceIds }: Workspace) =>
    selectedSourceIds.includes(id) ? sources.find((source) => source.id === id)?.mediaId : undefined
  const same = view.occurrences.every((row) =>
    row.evidence.every(
      (p) => media(p.source_id, now) !== undefined && media(p.source_id, now) === media(p.source_id, read)
    )
  )
  if (same) return view
  const { artifact_version_id, ledger_id, run_id, revision } = view
  return { artifact_version_id, ledger_id, run_id, revision, state: "stale", occurrences: [] }
}

/** The owner projection lives only for this open table, never in the persisted workspace. */
export function useClaimReview(
  artifact: GeneratedArtifact,
  workspace: string,
  scope: string,
  units: readonly { id: string }[]
) {
  const client = useMemo(
    () => claimLedgerClient(artifact, workspace, scope, units),
    [artifact, workspace, scope, units]
  )
  const sources = useWorkspaceStore((state) => state.sources)
  const selected = useWorkspaceStore((state) => state.selectedSourceIds)
  const revision = useWorkspaceStore((state) => state.serverWorkspace?.metadata?.source_revision)
  const membership = useMemo(
    () => JSON.stringify([buildResearchWorkspaceServerSourceSignature(sources), selected, revision]),
    [sources, selected, revision]
  )
  const [held, setHeld] = useState<Held>()
  // Checked while drawing, so a removed source takes its passages away in the same frame.
  const snapshot = useMemo(
    () => held && shown(held, { sources, selectedSourceIds: selected }),
    [held, sources, selected]
  )
  const [notice, setNotice] = useState<Notice>()
  const [busy, setBusy] = useState(true)
  const [history, setHistory] = useState<History>()
  const [asked, setAsked] = useState<{ what: string; revision: number }>()
  // A newer ledger ends an open question and an open history: both were about the old one.
  const confirm = asked?.revision === revisionOf(snapshot) ? asked.what : undefined
  const session = useRef<AbortController | null>(null)
  const running = useRef(false)
  const reading = useRef<Promise<void> | undefined>(undefined)
  const retry = useRef<Request | undefined>(undefined)

  function clear() {
    setHeld(undefined)
    setAsked(undefined)
    setHistory(undefined)
  }

  /** Every read of the ledger goes through here, so none can skip the check against the local sources. */
  const read = useCallback(
    async (signal: AbortSignal) => {
      const before = useWorkspaceStore.getState()
      const next = { view: await client.read(signal), read: before }
      if (signal.aborted) return
      setHeld(next)
      return shown(next, useWorkspaceStore.getState())
    },
    [client]
  )

  const refresh = useCallback(
    async (signal: AbortSignal, message?: Notice, background = false) => {
      try {
        const latest = await read(signal)
        if (signal.aborted) return
        // The outcome of the owner's last action outlives a read they did not ask for, while it still fits.
        const over = (kept?: Notice) =>
          kept === "offline" ||
          kept === "unavailable" ||
          (kept === "installed" && latest?.state !== "current") ||
          (SOURCE_REASONS.some((code) => code === kept) &&
            (latest?.state === "current" || (latest?.state === "stale" && latest.reason !== kept)))
        setNotice((kept) => (background && !over(kept) ? kept : message))
      } catch (error) {
        if (signal.aborted) return
        const waiting = unanswered(error)
        if (!waiting) clear()
        setNotice(waiting ? "offline" : "unavailable")
      }
    },
    [read]
  )

  const run = useCallback(
    async (request: Request, recover?: Request) => {
      const signal = session.current?.signal
      if (!signal || signal.aborted || running.current) return
      running.current = true
      setBusy(true)
      // The question is answered. If it stayed open during the wait below, Cancel would look like it stops this.
      setAsked(undefined)
      // Wait for a background read, so a press is never lost.
      if (reading.current) await reading.current
      if (signal.aborted) return
      setNotice(undefined)
      retry.current = recover
      try {
        await request(signal)
        if (!signal.aborted) retry.current = undefined
      } catch (error) {
        if (signal.aborted) return
        const { status, details } = (error ?? {}) as { status?: number; details?: { code?: string } }
        if (status === 409 || status === 422 || status === 429) {
          retry.current = undefined
          const why = CANNOT_CHECK.find((code) => code === details?.code) ?? "invalid"
          // The next read may get no answer, and the server has just refused these passages.
          if (why === "source_unavailable") clear()
          await refresh(signal, status === 409 ? "changed" : status === 429 ? "quota" : why)
        } else {
          if (status && LOST.includes(status)) retry.current = undefined
          if (!unanswered(error)) clear()
          setNotice(retry.current ? "retry" : unanswered(error) ? "offline" : "unavailable")
        }
      } finally {
        if (!signal.aborted) {
          running.current = false
          setBusy(false)
        }
      }
    },
    [refresh]
  )

  useEffect(() => {
    const controller = new AbortController()
    session.current = controller
    running.current = false
    reading.current = undefined
    const invalidate = () => {
      controller.abort()
      retry.current = undefined
      clear()
      setNotice("retired")
      setBusy(false)
    }
    const stopAccount = watchChatAccountChanges((changed) => {
      if (changed) invalidate()
    })
    const stopWorkspace = useWorkspaceStore.subscribe((state) => {
      if (state.workspaceId !== workspace || !state.generatedArtifacts.includes(artifact)) invalidate()
    })
    // In the background: nothing is disabled or taken down, so the owner keeps their place.
    const focus = () => {
      if (retry.current || running.current || reading.current || controller.signal.aborted) return
      const mine = refresh(controller.signal, undefined, true).then(() => {
        if (reading.current === mine) reading.current = undefined
      })
      reading.current = mine
    }
    window.addEventListener("focus", focus)
    void run(refresh)
    return () => {
      controller.abort()
      stopAccount()
      stopWorkspace()
      window.removeEventListener("focus", focus)
    }
  }, [artifact, workspace, membership, refresh, run])

  function decide(row: LedgerRow, choice: ReviewAction, reason: string) {
    if (snapshot?.state !== "current") return
    const operation = newUuid()
    const submit: Request = async (signal) => {
      await client.decide(snapshot, row, choice, reason, operation, signal)
      if (!signal.aborted) await refresh(signal)
    }
    void run(submit, submit)
  }

  /** Read the row again first. A comparison starts only from a row that is still contested. */
  function compare(row: LedgerRow, open: (sourceIds: string[]) => void) {
    void run(async (signal) => {
      const latest = await read(signal)
      if (!latest) return
      const found =
        latest.state === "current" &&
        latest.occurrences.find((item) => item.occurrence_id === row.occurrence_id)
      if (found && found.machine_status === "contested")
        open([...new Set(found.evidence.map((passage) => passage.source_id))])
      else setNotice("changed")
    })
  }

  function downloadWorksheet(format: WorksheetFormat) {
    if (snapshot?.state !== "current") return
    void run(async (signal) => {
      const blob = await client.worksheet(snapshot, format, signal)
      if (!signal.aborted) downloadBlob(blob, "claim-worksheet." + format)
    })
  }

  function recheck() {
    if (!snapshot || !confirm) return
    const operation = newUuid()
    const target = confirm === "full" ? null : confirm
    let base: Awaited<ReturnType<Client["enroll"]>> | undefined =
      snapshot.state === "uninitialized" ? undefined : snapshot
    let admitted = false
    const submit: Request = async (signal) => {
      setNotice("checking")
      const pinned = base ?? (await client.enroll(signal))
      base = pinned
      signal.throwIfAborted()
      const poll = () => client.poll(pinned.ledger_id, operation, signal)
      let job: Job = admitted ? await poll() : await client.recheck(pinned, target, operation, signal)
      admitted = true
      for (let attempts = 0; !signal.aborted; attempts++) {
        if (job.state === "installed") return refresh(signal, "installed")
        if (job.state === "superseded" || job.state === "expired") return refresh(signal, job.state)
        if (job.state === "cancelled" || job.state === "canceled") return refresh(signal, "cancelled")
        if (!["queued", "processing", "running", "retrying", "awaiting_installation"].includes(job.state))
          return refresh(signal, "failed")
        const waiting = attempts < 30 ? "checking" : "still"
        setNotice(job.state === "awaiting_installation" ? "installing" : waiting)
        await pause(signal, attempts < 5 ? 1000 : attempts < 30 ? 3000 : 10_000)
        job = await poll()
      }
    }
    void run(submit, submit)
  }

  function loadHistory(row: LedgerRow, earlier = false, next = false) {
    if (snapshot?.state !== "current") return
    const runId = earlier ? row.origin_run_id : snapshot.run_id
    const occurrence = earlier ? row.origin_occurrence_id : row.occurrence_id
    if (!runId || !occurrence) return
    const prior = next && history?.revision === snapshot.revision ? history.events : []
    void run(async (signal) => {
      const page = await client.history(
        snapshot.ledger_id,
        runId,
        occurrence,
        prior.at(-1)?.review_version ?? 0,
        signal
      )
      if (!signal.aborted)
        setHistory({
          id: row.occurrence_id,
          revision: snapshot.revision,
          earlier,
          events: [...prior, ...page],
          more: page.length === 100
        })
    })
  }

  return {
    snapshot,
    busy,
    notice,
    confirm,
    setConfirm: (what?: string) =>
      setAsked(what === undefined ? undefined : { what, revision: revisionOf(snapshot) }),
    recheck,
    downloadWorksheet,
    decide,
    compare,
    history: history?.revision === revisionOf(snapshot) ? history : undefined,
    loadHistory,
    closeHistory: () => setHistory(undefined),
    refresh: () => void run(refresh),
    retry: () => {
      if (retry.current) void run(retry.current, retry.current)
    }
  }
}

export type ClaimReview = ReturnType<typeof useClaimReview>

export function pause(signal: AbortSignal, ms: number) {
  return new Promise<void>((resolve, reject) => {
    const cancel = () => {
      clearTimeout(timer)
      reject(signal.reason)
    }
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", cancel)
      resolve()
    }, ms)
    signal.addEventListener("abort", cancel, { once: true })
  })
}
