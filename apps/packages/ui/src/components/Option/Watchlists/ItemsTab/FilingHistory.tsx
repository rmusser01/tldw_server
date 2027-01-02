import React, { useEffect, useRef, useState } from "react"
import { Button, Checkbox, Modal, Spin } from "antd"
import { useTranslation } from "react-i18next"
import type { TFunction } from "i18next"
import {
  confirmFiling, deleteFolder, filingDetail, filingHistory, pauseFolder, previewFiling, undoFiling
} from "@/services/smart-folders"
import { getReadingSync } from "@/services/watchlists"
import { useWatchlistsStore } from "@/store/watchlists"
import type {
  FilingAttribution, FilingBatch, FolderOperation, FolderPause, FolderSelectors, FolderSummary, ScanPage
} from "@/types/smart-folders"
import type { ReadingSync, ReadResult } from "@/types/watchlists"
import { folderError, PreviewResults } from "./SmartFolderEditor"
import { FolderProviderConsent, needsModel, savedDefinition, useFolderConsent } from "./FolderProviderConsent"
import { useFolderPreview, usePreviewCleanup } from "./FolderPreview"

const refreshReaders = () => window.dispatchEvent(new Event("tldw:reader-changed"))

// The owner boundary remounts this subtree on a connection change. Cancel any
// request, including the second half of a multi-step operation, on unmount.
const useFilingRequest = () => {
  const { t } = useTranslation("watchlists")
  const pending = useRef<AbortController>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  useEffect(() => () => pending.current?.abort(), [])
  const run = async (work: (signal: AbortSignal) => Promise<void>) => {
    if (pending.current && !pending.current.signal.aborted) return
    const controller = new AbortController()
    pending.current = controller
    setBusy(true)
    setError("")
    try {
      await work(controller.signal)
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(folderError(t, cause))
        if ((cause as { status?: number })?.status === 409) refreshReaders()
      }
    } finally {
      if (!controller.signal.aborted) {
        pending.current = undefined
        setBusy(false)
      }
    }
  }
  return { run, busy, error }
}

const reasonLabel = (t: TFunction, reason: string) => {
  const labels: Record<string, string> = {
    protected: t("watchlists:filing.protected", "Protected unread"),
    disconnected: t("watchlists:filing.disconnected", "Link no longer verified"),
    manual_pending: t("watchlists:filing.manualPending", "Manual change pending"),
    newer_decision: t("watchlists:filing.newer", "A newer read decision applies"),
    history: t("watchlists:filing.missed", "Needs historical confirmation"),
    already_filed: t("watchlists:filing.already", "Already filed"),
    preference_changed: t("watchlists:filing.preference", "Reading preference changed"),
    expired: t("watchlists:filing.expired", "Feed entry expired"),
    deleted: t("watchlists:filing.deleted", "Collections article deleted"),
    stale_handoff: t("watchlists:filing.stale", "The linked change was no longer valid")
  }
  return labels[reason] ?? reason
}

const BatchRow = ({ name, batch, busy, undo }: {
  name: string
  batch: FilingBatch
  busy: boolean
  undo: () => void
}) => {
  const { t } = useTranslation("watchlists")
  const [expanded, setExpanded] = useState(false)
  const [pages, setPages] = useState([batch])
  const more = useFilingRequest()
  const offset = pages.at(-1)?.next_offset
  const load = () => more.run(async (signal) => {
    if (offset == null) return
    const next = await filingDetail(batch.folder_uid, batch.uid, offset, signal)
    if (!signal.aborted) setPages((current) => [...current, next])
  })
  return (
    <div className="space-y-1 rounded-lg border border-border p-3 text-sm">
      <strong className="break-words">{name}</strong>
      <span className="text-text-muted"> · {new Date(batch.created_at).toLocaleString()} · {
        t("watchlists:filing.revision", "Revision {{version}}", { version: batch.revision })
      }</span>
      <div className="tabular-nums">
        {t("watchlists:filing.changes", "{{sources}} feed entries · {{articles}} Collections articles", {
          sources: batch.source_count, articles: batch.article_count
        })}
      </div>
      <div className="tabular-nums">
        {t("watchlists:filing.totals", "{{targets}} targets · recorded skips ({{skipped}}) · {{pending}} pending", {
          targets: batch.target_count, skipped: batch.skipped_count, pending: batch.pending_count
        })}
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button size="small" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {t("watchlists:filing.view", "View affected articles")}
        </Button>
        {batch.undone ? <span role="status">{t("watchlists:filing.undone", "Filing undone")}</span> : (
          <Button size="small" disabled={busy || !batch.source_count && !batch.article_count} onClick={undo}>
            {t("watchlists:filing.undo", "Undo filing")}
          </Button>
        )}
      </div>
      {expanded && <>
        {!batch.undone && <p>{t("watchlists:filing.current", "Current undo eligibility")}</p>}
        <ul className="max-h-60 divide-y divide-border overflow-y-auto">
          {pages.flatMap((page) => page.affected.map((row) => {
            const reason = page.skipped[row.uid]
            const state = reason ? reasonLabel(t, reason)
              : page.pending.includes(row.uid) ? t("watchlists:filing.pending", "Pending")
                : page.undone ? t("watchlists:filing.removed", "Contribution removed")
                  : t("watchlists:filing.eligible", "Eligible for undo")
            const source = row.kind === "article" ? t("watchlists:filing.article", "Collections")
              : row.source_name || t("watchlists:filing.unavailable", "Unavailable")
            return <li key={row.uid} className="break-words py-1">{row.title || row.uid} · {source} · {state}</li>
          }))}
        </ul>
        {more.error && <p role="alert">{more.error}</p>}
        {offset != null && <Button size="small" loading={more.busy} onClick={() => void load()}>
          {t("watchlists:filing.more", "Show more articles")}
        </Button>}
      </>}
    </div>
  )
}

interface HistoryProps {
  uid: string
  name: string
  batchUid?: string
  recent?: FilingBatch
  deleting?: FolderSummary
  close: () => void
  deleted?: () => void
}

const HistoryDialog = ({ uid, name, batchUid, recent, deleting, close, deleted }: HistoryProps) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [batches, setBatches] = useState<FilingBatch[] | undefined>(recent && [recent])
  const [result, setResult] = useState<ReadResult>()
  const [attempt, setAttempt] = useState(0)
  const [loadError, setLoadError] = useState("")
  const [hasMore, setHasMore] = useState(false)
  const { run, busy, error } = useFilingRequest()
  useEffect(() => {
    if (recent) return
    const controller = new AbortController()
    const { signal } = controller
    const load = batchUid ? filingDetail(uid, batchUid, 0, signal).then((row) => [row])
      : filingHistory(uid, 0, signal)
    void load.then((items) => {
      if (signal.aborted) return
      setLoadError("")
      setBatches(items)
      setHasMore(items.length === 20)
    }).catch((cause) => { if (!signal.aborted) setLoadError(folderError(t, cause)) })
    return () => controller.abort()
  }, [uid, batchUid, recent, attempt, t])

  const undo = (batch: FilingBatch) => run(async (signal) => {
    const outcome = await undoFiling(uid, batch.uid, signal)
    if (signal.aborted) return
    setResult(outcome)
    refreshReaders()
    const current = await filingDetail(uid, batch.uid, 0, signal)
    if (!signal.aborted) setBatches((items) => items?.map((row) => row.uid === batch.uid ? current : row))
  })
  const reload = () => {
    setLoadError("")
    setBatches(undefined)
    setResult(undefined)
    setAttempt((n) => n + 1)
  }
  const restoring = !!result?.pending.length || batches?.some((batch) => batch.undone && batch.pending_count > 0)
  const remove = () => run(async (signal) => {
    if (!deleting || !batches || restoring) return
    try {
      await deleteFolder(deleting, signal, batches[0]?.uid)
    } catch (cause) {
      if (!signal.aborted && (cause as { status?: number })?.status === 409) reload()
      throw cause
    }
    if (!signal.aborted) {
      deleted?.()
      refreshReaders()
    }
  })
  return (
    <Modal rootClassName="watchlists-portal" open title={deleting ? t("watchlists:folders.deleteTitle", "Delete {{name}}?", { name })
      : t("watchlists:filing.history", "Filing history")}
      onCancel={close} closable={!busy} keyboard={!busy} mask={{ closable: !busy }}
      styles={{ body: { maxHeight: "65vh", overflowY: "auto" } }}
      footer={<div className="flex flex-wrap justify-end gap-2">
        <Button onClick={close} disabled={busy}>{t("common:close", "Close")}</Button>
        {deleting && <Button danger disabled={!batches || busy || restoring} onClick={() => void remove()}>
          {t("watchlists:filing.delete", "Delete and keep reads")}
        </Button>}
      </div>}>
      <div className="space-y-3">
        {deleting && <p>{t("watchlists:filing.deleteHelp", "Deleting this folder keeps the articles, prior read decisions and reviews. Undo any filing you want to reverse now. You cannot undo it after deletion.")}</p>}
        {deleting && restoring && <div role="status">
          {t("watchlists:filing.restoring", "Wait for undo to finish before deleting this folder.")}
          <Button disabled={busy} onClick={reload}>{t("watchlists:filing.refresh", "Refresh history")}</Button>
        </div>}
        {loadError ? <div role="alert">{loadError}
          <Button onClick={reload}>{t("common:retry", "Retry")}</Button>
        </div> : !batches ? <Spin /> : null}
        {error && <p role="alert">{error}</p>}
        {result && <p role="status">{t("watchlists:filing.result", "{{changed}} restored · {{unchanged}} kept · {{skipped}} skipped · {{pending}} pending · {{failed}} failed", {
          changed: result.changed.length, unchanged: result.unchanged.length, skipped: result.skipped.length,
          pending: result.pending.length, failed: result.failed.length
        })}</p>}
        {batches?.length === 0 && <p>{t("watchlists:filing.none", "No filing history yet.")}</p>}
        {batches?.map((batch) => <BatchRow key={batch.uid + String(batch.undone)} name={name} batch={batch}
          busy={busy} undo={() => void undo(batch)} />)}
        {hasMore && batches && <Button disabled={busy} onClick={() => void run(async (signal) => {
          const next = await filingHistory(uid, batches.length, signal)
          if (signal.aborted) return
          setBatches([...batches, ...next.filter((row) => !batches.some((prior) => prior.uid === row.uid))])
          setHasMore(next.length === 20)
        })}>{t("watchlists:filing.older", "Show older filings")}</Button>}
      </div>
    </Modal>
  )
}

const InspectFiling = React.createContext<((row: FilingAttribution) => void) | undefined>(undefined)

/** Refreshing after an undo can remove the initiating row. Keep its result in the same owner boundary. */
export const FilingInspector = ({ children }: { children: React.ReactNode }) => {
  const [selected, setSelected] = useState<FilingAttribution>()
  return <InspectFiling.Provider value={setSelected}>
    {children}
    {selected && <HistoryDialog key={selected.folder_uid + ":" + selected.batch_uid}
      uid={selected.folder_uid} name={selected.folder_name} batchUid={selected.batch_uid}
      close={() => setSelected(undefined)} />}
  </InspectFiling.Provider>
}

export const AutomaticFiling = ({ filings }: { filings?: FilingAttribution[] }) => {
  const { t } = useTranslation("watchlists")
  const inspect = React.useContext(InspectFiling)
  return <>
    {filings?.map((row) => <div key={row.batch_uid} className="flex flex-wrap items-center gap-2 text-sm">
      <span>{t("watchlists:filing.attribution", "Automatically filed · {{folder}}", { folder: row.folder_name })}</span>
      {inspect && <Button size="small" onClick={() => inspect(row)}>{t("watchlists:filing.inspect", "Review and undo filing")}</Button>}
    </div>)}
  </>
}

const Approval = ({ page, confirm }: { page: ScanPage; confirm: (includeProtected: boolean) => void }) => {
  const { t } = useTranslation("watchlists")
  const [approved, setApproved] = useState(false)
  const [include, setInclude] = useState(false)
  const expired = () => !(Date.parse(page.expires_at) > Date.now())
  const [stale, setStale] = useState(expired)
  useEffect(() => {
    const timer = setTimeout(() => setStale(true), Math.min(2147483647, Date.parse(page.expires_at) - Date.now()))
    return () => clearTimeout(timer)
  }, [page.expires_at])
  if (stale) return <p>{t("watchlists:filing.expiredPreview", "This preview expired. Preview existing matches again.")}</p>
  return <div className="grid justify-items-start gap-2">
    <Checkbox checked={approved} onChange={({ target }) => { setApproved(target.checked); setInclude(false) }}>
      {t("watchlists:filing.once", "File existing matches once")}
    </Checkbox>
    {(page.protected_sources > 0 || page.protected_articles > 0) && <Checkbox disabled={!approved} checked={include}
      onChange={({ target }) => setInclude(target.checked)}>
      {t("watchlists:filing.include", "Include protected unread entries and articles")}
    </Checkbox>}
    <Button type="primary" disabled={!approved} onClick={() => expired() ? setStale(true) : confirm(include)}>
      {t("watchlists:filing.confirm", "Confirm filing")}
    </Button>
  </div>
}

export const FilingControls = ({ folder, complete, leave, semantic, selectors }: {
  folder: FolderSummary
  semantic: boolean
  selectors: FolderSelectors
  complete: boolean
  leave: () => void
}) => {
  const { t } = useTranslation("watchlists")
  const [dialog, setDialog] = useState<"history" | "delete" | FilingBatch>()
  const [preview, setPreview] = useState<{ operation: FolderOperation; preference: ReadingSync; remote: boolean }>()
  const [configure, setConfigure] = useState(false)
  const job = useFolderPreview()
  const { discard } = job
  const stop = usePreviewCleanup()
  const preference = useWatchlistsStore((state) => state.readingPreference)
  const setPreference = useWatchlistsStore((state) => state.setReadingPreference)
  const { run, busy, error } = useFilingRequest()
  const usesModel = needsModel(folder)
  const canPreview = (!usesModel || semantic) && folder.file_on_match && folder.pause === "none" && complete &&
    folder.health.complete && folder.active_revision === folder.rule_revision
  const consent = useFolderConsent(!!canPreview && configure, folder.grant_uid, selectors)
  // Drop approvals before rendering a different preference or an unavailable folder.
  if (preview && (!canPreview || preference?.version !== preview.preference.version)) setPreview(undefined)
  if (configure && !canPreview) setConfigure(false)
  useEffect(() => {
    // A request can own a grant or job before its preview has arrived.
    if (!canPreview || (!busy && !preview)) discard()
  }, [canPreview, busy, preview, discard])

  const pause = (mode: FolderPause) => run(async (signal) => {
    discard()
    setPreview(undefined)
    await pauseFolder(folder, mode, signal)
    if (!signal.aborted) refreshReaders()
  })
  const start = () => run(async (signal) => {
    if (!canPreview || (usesModel && (!configure || !consent.canUse("preview")))) return
    discard()
    setPreview(undefined)
    const sync = await getReadingSync(signal)
    if (signal.aborted) return
    setPreference(sync)
    const grantUid = usesModel && consent.remote
      ? await consent.issue("preview", savedDefinition(folder), folder) : undefined
    if (signal.aborted) {
      if (grantUid) stop({ action: "revoke", uid: grantUid })
      return
    }
    const operation = await job.start(grantUid, (ownerSignal) => previewFiling(folder, ownerSignal, grantUid))
    if (!signal.aborted && operation) {
      setConfigure(false)
      setPreview({ operation, preference: sync, remote: !!grantUid })
    }
  })
  const confirm = (page: ScanPage, include: boolean) => run(async (signal) => {
    setPreview(undefined)
    const batch = await confirmFiling(folder.uid, page.snapshot_uid, include, signal)
    if (!signal.aborted) {
      setDialog(batch)
      refreshReaders()
    }
  })

  return <div className="space-y-2 text-sm">
    <div className="flex flex-wrap items-center gap-2">
      {folder.file_on_match && folder.pause !== "filing" && <Button size="small" disabled={busy} onClick={() => void pause("filing")}>
        {folder.pause === "processing" ? t("watchlists:filing.resumeProcessing", "Resume processing only")
          : t("watchlists:filing.pause", "Pause automatic filing")}
      </Button>}
      {folder.pause !== "processing" && <Button size="small" disabled={busy} onClick={() => void pause("processing")}>
        {t("watchlists:filing.pauseProcessing", "Pause processing")}
      </Button>}
      {folder.pause !== "none" && <Button size="small" disabled={busy} onClick={() => void pause("none")}>
        {t("watchlists:filing.resume", "Resume")}
      </Button>}
      {canPreview && <Button size="small" disabled={busy} aria-expanded={usesModel ? configure : undefined}
        onClick={() => {
          if (usesModel) { discard(); setConfigure(!configure); setPreview(undefined) }
          else void start()
        }}>
        {t("watchlists:filing.preview", "Preview existing matches")}
      </Button>}
      <Button size="small" disabled={busy} onClick={() => setDialog("history")}>
        {t("watchlists:filing.history", "Filing history")}
      </Button>
      <Button size="small" danger disabled={busy} onClick={() => setDialog("delete")}>
        {t("watchlists:folders.delete", "Delete folder")}
      </Button>
    </div>
    {canPreview && configure && <>
      <FolderProviderConsent consent={consent} draft={folder} selectors={selectors} previewOnly disabled={busy}
        changed={() => setPreview(undefined)} />
      <Button disabled={busy || !consent.canUse("preview")} onClick={() => void start()}>
        {t("watchlists:semantic.start", "Start preview")}
      </Button>
    </>}
    {folder.pending_historical_confirmation && <p>{t("watchlists:filing.notice", "Missed matches stay unchanged unless you preview and confirm them.")}</p>}
    {error && <p role="alert">{error}</p>}
    {preview && canPreview && preview.preference.version === preference?.version && <>
      <p>{preference.mode === "unified" ? t("watchlists:folders.syncHelp", "Read decisions also sync with verified Collections articles.")
        : t("watchlists:reader.isolated", "Watchlists only")}</p>
      <PreviewResults key={preview.operation.operation_uid} job={job} initial={preview.operation} rule={folder.rule}
        similar={folder.grouping === "similar"} remote={preview.remote}>
        {(operation) => {
          const page = operation.preview
          return operation.mode === "preview" && operation.folder_uid === folder.uid &&
            page?.snapshot_uid && page.scan_uid === operation.operation_uid &&
            <Approval key={page.snapshot_uid} page={page} confirm={(include) => void confirm(page, include)} />
        }}
      </PreviewResults>
    </>}
    {dialog && <HistoryDialog uid={folder.uid} name={folder.name}
      recent={typeof dialog === "object" ? dialog : undefined} deleting={dialog === "delete" ? folder : undefined}
      close={() => setDialog(undefined)} deleted={leave} />}
  </div>
}
