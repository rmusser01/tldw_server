import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { downloadBlob } from "@/utils/download-blob"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import {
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
  | "retired"
  | "changed"
  | "unavailable"
  | "failed"
  | "cancelled"
  | "superseded"
  | "expired"
  | "quota"
  | "invalid"
  | "checking"
  | "installing"
  | "retry"
  | "installed"
type Request = (signal: AbortSignal) => Promise<void>
type History = { id: string; earlier: boolean; events: ReviewEvent[]; more: boolean }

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
  const [snapshot, setSnapshot] = useState<LedgerSnapshot>()
  const [notice, setNotice] = useState<Notice>()
  const [busy, setBusy] = useState(true)
  const [history, setHistory] = useState<History>()
  const [confirm, setConfirm] = useState<"full" | LedgerRow>()
  const session = useRef<AbortController | null>(null)
  const running = useRef(false)
  const retry = useRef<Request | undefined>(undefined)

  function clear() {
    setSnapshot(undefined)
    setConfirm(undefined)
    setHistory(undefined)
  }

  const refresh = useCallback(
    async (signal: AbortSignal, message?: Notice) => {
      clear()
      try {
        const data = await client.read(signal)
        if (signal.aborted) return
        // A server read can race a local source removal or deselection. Never restore that passage.
        const state = useWorkspaceStore.getState()
        const available = new Set(state.sources.map((source) => source.id))
        const selectedIds = new Set(state.selectedSourceIds)
        if (
          data.state === "current" &&
          data.occurrences.some((row) =>
            row.evidence.some((p) => !available.has(p.source_id) || !selectedIds.has(p.source_id))
          )
        ) {
          setSnapshot({ ...data, state: "stale", occurrences: [] })
          setNotice(undefined)
          return
        }
        setSnapshot(data)
        setNotice(message)
      } catch {
        if (!signal.aborted) setNotice("unavailable")
      }
    },
    [client]
  )

  const run = useCallback(
    async (request: Request, recover?: Request) => {
      const signal = session.current?.signal
      if (!signal || signal.aborted || running.current) return
      running.current = true
      setBusy(true)
      setConfirm(undefined)
      setNotice(undefined)
      retry.current = recover
      try {
        await request(signal)
        if (!signal.aborted) retry.current = undefined
      } catch (error) {
        if (signal.aborted) return
        const status = (error as { status?: number })?.status
        if (status === 409 || status === 422 || status === 429) {
          retry.current = undefined
          await refresh(signal, status === 409 ? "changed" : status === 429 ? "quota" : "invalid")
        } else {
          clear()
          if (status === 401 || status === 403 || status === 404 || status === 412) retry.current = undefined
          setNotice(retry.current ? "retry" : "unavailable")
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
    const focus = () => {
      if (!retry.current) void run(refresh)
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
      const latest = await client.read(signal)
      if (signal.aborted) return
      const found =
        latest.state === "current" &&
        latest.occurrences.find((item) => item.occurrence_id === row.occurrence_id)
      setSnapshot(latest)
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
    const target = confirm === "full" ? null : confirm.occurrence_id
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
        if (attempts >= 60) throw new Error("Check status again.")
        setNotice(job.state === "awaiting_installation" ? "installing" : "checking")
        await pause(signal, attempts < 5 ? 1000 : 3000)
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
    const prior = next && history ? history.events : []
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
    setConfirm,
    recheck,
    downloadWorksheet,
    decide,
    compare,
    history,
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
