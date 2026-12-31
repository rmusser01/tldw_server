import React, { useCallback, useEffect, useRef, useState } from "react"
import { Button, Checkbox, Empty, Segmented, Select, Spin } from "antd"
import { ChevronDown, ChevronRight, FolderOpen, Plus, RefreshCw } from "lucide-react"
import { useAntdModal } from "@/hooks/useAntdModal"
import { useTranslation } from "react-i18next"
import {
  deleteFolder, folderCapabilities, folderOperation, folderSelectors, listFolders,
  loadFolderCopies, loadFolderPage, rebuildFolder, setFolderException
} from "@/services/smart-folders"
import { useWatchlistsStore } from "@/store/watchlists"
import type {
  ArticleCluster, ArticleGroup, ArticleSummary, FolderCapabilities, FolderPage,
  FolderSelectors, FolderSummary, FolderTarget, ReaderContext
} from "@/types/smart-folders"
import type { ReaderAction } from "@/types/watchlists"
import { openExternalUrl, safeExternalUrl } from "@/utils/safe-external-url"
import { formatRelativeTime } from "@/utils/dateFormatters"
import {
  ReaderActions, ReaderRowContent, readerLabels, runReaderAction, useReaderRefresh
} from "../shared/ReaderActions"
import { restoreFocusToElement } from "../shared/focus-management"
import { useWatchlistsOwnerSignal, WatchlistsOwnerBoundary } from "../shared/WatchlistsOwnerBoundary"
import { stripHtmlToText } from "./items-utils"
import { folderError, RuleReasons, SmartFolderEditor } from "./SmartFolderEditor"
import { AutomaticFiling, FilingControls, FilingInspector } from "./FilingHistory"
import { labelSelectors, SavedFolderGrant, scopeLabel } from "./FolderProviderConsent"
import { PreviewCleanup, PreviewCleanupErrors } from "./FolderPreview"
import { badge, FolderHealthDetails, liveOperation, updating } from "./FolderHealth"
import { CopyExceptions, FolderExceptions, type Correct } from "./FolderExceptions"

type FolderBadge = Pick<FolderSummary, "uid" | "health" | "unread">

interface ReaderProps {
  globalOnly: boolean
  upgradeVersion?: number
  children: (context: ReaderContext, editing: boolean) => React.ReactNode
}

/** Navigation is separate from the source reader, including its Saved View and pagination. */
export const SmartFolderReader = (props: ReaderProps) => (
  <WatchlistsOwnerBoundary>
    <PreviewCleanup><FilingInspector><ReaderNavigation {...props} /></FilingInspector></PreviewCleanup>
  </WatchlistsOwnerBoundary>
)

const ReaderNavigation = ({ globalOnly, upgradeVersion, children }: ReaderProps) => {
  const { t } = useTranslation(["watchlists", "common"])
  const selectedId = useWatchlistsStore((s) => s.selectedWatchlistId)
  const context = useWatchlistsStore((s) => s.readerContext)
  const navigate = useWatchlistsStore((s) => s.setReaderContext)
  const [capabilities, setCapabilities] = useState<FolderCapabilities>()
  const [selectors, setSelectors] = useState<FolderSelectors>()
  const [folders, setFolders] = useState<FolderSummary[]>([])
  const [observed, setObserved] = useState<FolderBadge>()
  const [exceptionsUid, setExceptionsUid] = useState<string>()
  const [editor, setEditor] = useState<{ folder?: FolderSummary }>()
  const [error, setError] = useState("")
  const [generation, setGeneration] = useState(0)
  const refresh = useCallback(() => setGeneration((current) => current + 1), [])
  const sourceButton = useRef<HTMLButtonElement>(null)
  const allButton = useRef<HTMLButtonElement>(null)
  const editorTrigger = useRef<HTMLElement | null>(null)
  useReaderRefresh(refresh)
  useEffect(() => {
    const controller = new AbortController()
    let retryDiscovery = false
    const discover = async () => {
      retryDiscovery = false
      try {
        const result = await folderCapabilities(controller.signal)
        if (!controller.signal.aborted) setCapabilities(result.enabled && result.reader_ready ? result : undefined)
      } catch (cause) {
        if (controller.signal.aborted) return
        // Older servers have no folder route. Keep the source reader available.
        retryDiscovery = (cause as { status?: number })?.status !== 404
        setCapabilities(undefined)
      }
    }
    const reconnect = () => retryDiscovery ? void discover() : refresh()
    void discover()
    window.addEventListener("online", reconnect)
    return () => { controller.abort(); window.removeEventListener("online", reconnect) }
  }, [selectedId, refresh, upgradeVersion])

  useEffect(() => {
    if (!capabilities) return
    const controller = new AbortController()
    const { signal } = controller
    let timer: ReturnType<typeof setTimeout>
    const load = async (poll = false) => {
      try {
        const [choices, result] = await Promise.all([poll ? undefined : folderSelectors(signal), listFolders(signal)])
        if (signal.aborted) return
        if (choices) setSelectors(labelSelectors(choices))
        setFolders(result.folders)
        setError("")
        if (result.folders.some((item) => updating(item.health))) {
          timer = setTimeout(() => void load(true), 3000)
        }
      } catch (cause) {
        if (!signal.aborted) setError(folderError(t, cause))
      }
    }
    void load()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [capabilities, generation, t])

  const ready = !!capabilities && !!selectors
  const current = selectors?.watchlists.find((item) => item.id === selectedId)
  const global = globalOnly || selectedId == null
  const reader: ReaderContext = !ready ? { kind: "source" }
    : global && context.kind === "source" ? { kind: "all" } : context
  const selected = reader.kind === "folder" ? folders.find((item) => item.uid === reader.uid) : undefined
  const editing = editor?.folder
  const latest = editing && folders.find((item) => item.uid === editing.uid)
  const stale = !!editing && (latest?.revision !== editing.revision || latest.scope_version !== editing.scope_version ||
    latest.grant_uid !== editing.grant_uid)
  const returnTo = global ? "all" : reader.kind === "folder" ? reader.returnTo : reader.kind
  const leave = () => {
    setExceptionsUid(undefined)
    navigate({ kind: returnTo })
    restoreFocusToElement(returnTo === "source" ? sourceButton.current : allButton.current)
  }
  const select = (uid: string) => {
    setExceptionsUid(undefined)
    navigate({ kind: "folder", uid, returnTo })
  }
  const openEditor = (trigger: HTMLElement, folder?: FolderSummary) => {
    editorTrigger.current = trigger
    setEditor({ folder })
  }

  return (
    <>
      {!editor && <PreviewCleanupErrors />}
      {error && (
        <div role="alert" className="mb-2 flex flex-wrap items-center gap-2">
          {error}
          <Button size="small" onClick={refresh}>{t("common:retry", "Retry")}</Button>
        </div>
      )}
      {ready && (
        <nav aria-label={t("watchlists:folders.nav", "Updates reader")}
          className="mb-3 flex flex-wrap items-center gap-2 rounded-xl border border-border bg-surface p-3">
          {!global && (
            <Button ref={sourceButton} aria-pressed={reader.kind === "source"}
              type={reader.kind === "source" ? "primary" : "default"}
              onClick={() => navigate({ kind: "source" })}>
              {current?.name ?? t("watchlists:folders.current", "Current Watchlist")}
            </Button>
          )}
          <Button ref={allButton} aria-pressed={reader.kind === "all"}
            type={reader.kind === "all" ? "primary" : "default"}
            onClick={() => navigate({ kind: "all" })}>
            {t("watchlists:folders.all", "All sources")}
          </Button>
          <span className="inline-flex items-center gap-1.5 px-1 text-sm font-semibold text-text">
            <FolderOpen size={16} aria-hidden />{t("watchlists:folders.title", "Smart Folders")}
          </span>
          {folders.map((item) => {
            const summary = item.health.complete && observed?.uid === item.uid ? observed : item
            const status = badge(t, summary, item.pause)
            return (
              <button key={item.uid} type="button" aria-pressed={selected?.uid === item.uid}
                aria-label={item.name + " " + status}
                className="inline-flex max-w-full items-center gap-2 rounded-lg border border-border px-3 py-1.5 text-sm text-text hover:bg-surface-hover aria-pressed:border-primary aria-pressed:bg-primary/10"
                onClick={() => select(item.uid)}>
                <span className="truncate">{item.name}</span>
                <span className="min-w-0 rounded-lg bg-surface-hover px-2 text-xs tabular-nums">
                  {summary.health.complete && item.pause === "none" ? summary.unread : status}
                </span>
              </button>
            )
          })}
          <Button type="link" icon={<Plus size={15} aria-hidden />} disabled={returnTo === "source" && !current}
            onClick={(event) => openEditor(event.currentTarget)}>
            {t("watchlists:folders.new", "New Smart Folder")}
          </Button>
        </nav>
      )}
      {(!globalOnly || ready) && children(reader, !!editor)}
      {ready && reader.kind === "folder" && (
        selected ? (
          <FolderView key={[selected.uid, selected.revision, selected.scope_version].join(":")} folder={selected} selectors={selectors} filing={capabilities.filing}
            semantic={capabilities.semantic}
            exceptionsOpen={exceptionsUid === selected.uid}
            toggleExceptions={() => setExceptionsUid(exceptionsUid === selected.uid ? undefined : selected.uid)}
            onCorrected={(saved) => {
              setFolders((items) => items.map((item) => item.uid === saved.uid ? saved : item))
              refresh()
            }}
            onEdit={(trigger) => openEditor(trigger, selected)} refresh={refresh} leave={leave} onObserved={setObserved} />
        ) : (
          <div role="alert">
            {t("watchlists:folders.unavailable", "This folder is unavailable.")}
            <Button onClick={leave}>{t("common:back", "Back")}</Button>
          </div>
        )
      )}
      {capabilities && selectors && editor && (
        <SmartFolderEditor
          folder={editor.folder} stale={stale} selectors={selectors} capabilities={capabilities}
          defaultScope={returnTo === "all" ? { mode: "all" }
            : { mode: "selected", watchlist_uids: current ? [current.uid] : [] }}
          close={() => { setEditor(undefined); restoreFocusToElement(editorTrigger.current) }}
          onSaved={(saved) => {
            setEditor(undefined)
            setFolders((items) => [saved, ...items.filter((item) => item.uid !== saved.uid)])
            select(saved.uid)
            refresh()
          }}
        />
      )}
    </>
  )
}

interface FolderViewProps {
  folder: FolderSummary
  filing: boolean
  semantic: boolean
  selectors: FolderSelectors
  onEdit: (trigger: HTMLElement) => void
  leave: () => void
  refresh: () => void
  onObserved: (badge?: FolderBadge) => void
  exceptionsOpen: boolean
  toggleExceptions: () => void
  onCorrected: (saved: FolderSummary) => void
}

const FolderView = ({
  folder, selectors, filing, semantic, onEdit, leave, refresh, onObserved, exceptionsOpen, toggleExceptions, onCorrected
}: FolderViewProps) => {
  const { t } = useTranslation(["watchlists", "common"])
  const modal = useAntdModal()
  const owner = useWatchlistsOwnerSignal()
  const [page, setPage] = useState<FolderPage>()
  const [query, setQuery] = useState({ unread: false, cursors: [] as string[] })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [actionError, setActionError] = useState("")
  const action = useRef<AbortController>()
  const exceptionsButton = useRef<HTMLButtonElement>(null)
  const [exceptionGeneration, setExceptionGeneration] = useState(0)
  const [selected, setSelected] = useState<string[]>([])
  const [target, setTarget] = useState<"page" | "folder" | "filtered">("page")
  const heading = useRef<HTMLHeadingElement>(null)
  const list = useRef<HTMLDivElement>(null)
  const activeToken = useRef<string>()
  const restoreEntry = useRef<{ entry?: string; group?: string; visible: number; depth: number }>()
  const [reopen, setReopen] = useState<string>()
  const labels = readerLabels(t)
  const { uid, revision, scope_version, health } = folder
  const { unread, cursors } = query
  const navigate = useCallback((next: typeof query) => {
    activeToken.current = undefined
    setSelected([])
    setPage(undefined)
    setError("")
    setQuery(next)
  }, [])
  const restart = useCallback(() => {
    setExceptionGeneration((value) => value + 1)
    navigate({ unread, cursors: [] })
  }, [navigate, unread])
  useReaderRefresh(restart)
  useEffect(() => {
    window.addEventListener("online", restart)
    return () => window.removeEventListener("online", restart)
  }, [restart])

  useEffect(() => {
    const trigger = exceptionsButton.current
    if (trigger?.getAttribute("aria-expanded") === "true") trigger.focus()
    else heading.current?.focus()
    return () => action.current?.abort()
  }, [])

  // Jobs can stop outside the reader before a worker records a receipt.
  useEffect(() => {
    if (!folder.operation_uid || !liveOperation(folder.health)) return
    const controller = new AbortController()
    void folderOperation(folder.operation_uid, undefined, controller.signal).then((result) => {
      if (!controller.signal.aborted && result.operation_uid === folder.operation_uid &&
        ["completed", "failed", "cancelled"].includes(result.state)) refresh()
    }).catch((cause) => {
      if (!controller.signal.aborted) setActionError(folderError(t, cause))
    })
    return () => controller.abort()
  }, [folder, refresh, t])
  useEffect(() => {
    const controller = new AbortController()
    void loadFolderPage(uid, cursors.at(-1), unread, controller.signal).then(async (data) => {
      if (controller.signal.aborted) return
      if (data.revision !== revision || data.scope_version !== scope_version) {
        setError(t("watchlists:folders.changed", "Folder changed. Refresh to see the latest version."))
        refresh()
        return
      }
      const target = restoreEntry.current
      // A decision expires every cursor. Follow fresh continuations only as
      // far as the inspected page, falling back to the last remaining page.
      if (target && cursors.length < target.depth && data.next_cursor) {
        navigate({ unread, cursors: [...cursors, data.next_cursor] })
        return
      }
      // Use the same exact groups for copy pagination, focus restoration and cluster display.
      if (data.clusters?.length) data.groups = data.clusters.flatMap((cluster) => cluster.groups)
      const row = data.groups.find((group) => group.uid === target?.group)
      // Reload at most the previously inspected range using only the fresh version's cursors.
      if (row && target?.entry) {
        while (row.next_cursor && row.copies.length < target.visible &&
          !row.copies.some((copy) => copy.uid === target.entry)) {
          const more = await loadFolderCopies(uid, row.uid, row.version, row.next_cursor, controller.signal)
          if (controller.signal.aborted) return
          if (more.uid !== row.uid || more.version !== row.version || !more.copies.length) {
            setError(t("watchlists:folders.changed", "Folder changed. Refresh to see the latest version."))
            return
          }
          row.copies = [...row.copies, ...more.copies]
          row.next_cursor = more.next_cursor
        }
      }
      setReopen(row?.uid)
      setSelected([])
      setError("")
      setPage(data)
      onObserved({ uid, unread: data.unread, health: data.health })
      // An article page can be the first observation of a new job. Fetch
      // its current operation ID before offering cancellation or retry.
      if (data.health.state !== health.state) refresh()
      activeToken.current = data.page_token
    }).catch((cause) => {
      if (!controller.signal.aborted) setError(folderError(t, cause))
    })
    return () => {
      controller.abort()
      activeToken.current = undefined
      onObserved()
    }
  }, [uid, revision, scope_version, folder.unread, health.complete, health.last_success_at, health.state, cursors, unread, onObserved, navigate, refresh, t])

  useEffect(() => {
    if (!page || !restoreEntry.current) return
    const { entry, group } = restoreEntry.current
    const rows = Array.from(list.current?.querySelectorAll<HTMLElement>("article") ?? [])
    const match = entry && rows.find((row) => row.dataset.entry === entry)
    restoreFocusToElement(match || rows.find((row) => row.dataset.group === group) || heading.current)
    restoreEntry.current = undefined
  }, [page])

  const apply = async (decision: { action: ReaderAction; selection: "entry"; ids: string[] }
    | (FolderTarget & { action: "read" | "unread" })) => {
    if (!page || busy || activeToken.current !== page.page_token) return
    setBusy(true)
    try {
      await runReaderAction(t, { ...decision, origin: "folder", folder_uid: uid, revision: page.revision }, {
        modal,
        owner,
        scope: folder.name,
        onStart: () => {
          const entry = decision.selection === "entry" ? decision.ids[0] : undefined
          const rows = Array.from(list.current?.querySelectorAll<HTMLElement>("article") ?? [])
          const group = decision.selection === "group" ? decision.group_uid
            : entry && rows.find((row) => row.dataset.entry === entry)?.dataset.group
          const visible = rows.filter((row) => row.dataset.group === group && row.dataset.entry).length
          restoreEntry.current = { entry, group, visible, depth: group ? cursors.length : 0 }
        },
        isCurrent: () => activeToken.current === page.page_token
      })
    } finally {
      setBusy(false)
    }
  }
  const entryAction = (ids: string[], action: ReaderAction) => void apply({ selection: "entry", ids, action })
  const manage = async (operation: "delete" | "rebuild" | "retry" | "cancel") => {
    const controller = new AbortController()
    action.current = controller
    setBusy(true)
    setActionError("")
    try {
      if (operation === "delete") {
        await deleteFolder(folder)
        if (!controller.signal.aborted) leave()
      } else if (operation === "rebuild") await rebuildFolder(uid)
      else if (folder.operation_uid) await folderOperation(folder.operation_uid, operation)
      if (controller.signal.aborted) return
      if (operation !== "delete") heading.current?.focus()
      refresh()
    } catch (cause) {
      if (!controller.signal.aborted) setActionError(folderError(t, cause))
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }
  const correct: Correct = async (target_uid, kind) => {
    if (busy) return
    const controller = new AbortController()
    action.current = controller
    setBusy(true)
    setActionError("")
    try {
      const saved = await setFolderException(uid, { expected_revision: revision, target_uid, kind })
      if (controller.signal.aborted) return
      if (saved.uid !== uid || saved.revision < revision) {
        setActionError(t("watchlists:folders.changed", "Folder changed. Refresh to see the latest version."))
        return
      }
      onCorrected(saved)
    } catch (cause) {
      if (!controller.signal.aborted) setActionError(folderError(t, cause))
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }
  const readButtons = (selection: FolderTarget) => (["read", "unread"] as const).map((action) => (
    <Button key={action} size="small" disabled={busy}
      onClick={() => void apply({ ...selection, action })}>{labels[action]}</Button>
  ))
  // A scan can start between loading the list and opening the page.
  const progress = page && (health.complete ||
    (page.health.state === health.state && page.health.processed > health.processed))
    ? page.health : health
  const renderGroup = (group: ArticleGroup) => (
    <GroupRow key={group.uid + group.version} group={group} folder={folder}
      initiallyExpanded={reopen === group.uid} readButtons={readButtons} busy={busy} selected={selected}
      toggle={(id, check) => setSelected((ids) => check ? [...ids, id] : ids.filter((item) => item !== id))}
      entryAction={entryAction} correct={correct} />
  )
  return (
    <section className="min-w-0 space-y-3" aria-label={folder.name}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 space-y-1">
          <h3 ref={heading} tabIndex={-1} className="break-words text-xl font-semibold text-text">{folder.name}</h3>
          <p className="break-words text-sm text-text-muted">{scopeLabel(t, folder.scope, selectors)}</p>
          <FolderHealthDetails folder={folder} page={page} progress={progress} />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button size="small" onClick={leave}>{t("common:back", "Back")}</Button>
          <Button size="small" icon={<RefreshCw size={14} aria-hidden />} disabled={busy}
            onClick={() => { setActionError(""); restart(); refresh() }}>{t("common:refresh", "Refresh")}</Button>
          <Button size="small" disabled={busy} onClick={(event) => onEdit(event.currentTarget)}>
            {t("watchlists:folders.edit", "Edit folder")}
          </Button>
          <Button ref={exceptionsButton} size="small" aria-expanded={exceptionsOpen} onClick={toggleExceptions}>
            {t("watchlists:exceptions.title", "Exceptions")}
          </Button>
          {health.retryable && folder.operation_uid && folder.pause !== "processing" && (
            <Button size="small" disabled={busy} onClick={() => void manage("retry")}>{t("common:retry", "Retry")}</Button>
          )}
          {liveOperation(health) && folder.operation_uid ? (
            <Button size="small" disabled={busy} onClick={() => void manage("cancel")}>
              {t("watchlists:folders.cancel", "Cancel update")}
            </Button>
          ) : (
            <Button size="small" disabled={busy || folder.pause === "processing" || updating(progress)} onClick={() => void manage("rebuild")}>
              {t("watchlists:folders.rebuild", "Rebuild")}
            </Button>
          )}
          {!filing && <Button size="small" danger disabled={busy} onClick={() => modal.confirm({
            rootClassName: "watchlists-portal",
            title: t("watchlists:folders.deleteTitle", "Delete {{name}}?", { name: folder.name }),
            content: t("watchlists:folders.deleteHelp", "Articles, reads and reviews will be kept."),
            okText: t("watchlists:folders.delete", "Delete folder"),
            okButtonProps: { danger: true },
            onOk: () => manage("delete")
          })}>{t("watchlists:folders.delete", "Delete folder")}</Button>}
        </div>
      </div>
      {actionError && <p role="alert">{actionError}</p>}
      {exceptionsOpen && <FolderExceptions key={exceptionGeneration} folder={folder} busy={busy} change={correct} refresh={refresh} />}
      {semantic && folder.grant && <SavedFolderGrant key={folder.grant.uid} grant={folder.grant} renew={onEdit} refresh={refresh} />}
      {filing && <FilingControls folder={folder} complete={!!page?.health.complete && !error}
        selectors={selectors} semantic={semantic} leave={leave} />}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Segmented value={unread ? "unread" : "all"} disabled={busy} options={[
          { value: "all", label: t("watchlists:items.filters.all", "All") },
          { value: "unread", label: t("watchlists:items.rowStatusUnread", "Unread") }
        ]} onChange={(value) => navigate({ unread: value === "unread", cursors: [] })} />
        {page && page.groups.length > 0 && !error && (
          <div className="flex flex-wrap items-center gap-2">
            {selected.length ? (
              <>
                <Button size="small" onClick={() => setSelected([])}>
                  {t("watchlists:folders.clear", "Clear selection ({{count}})", { count: selected.length })}
                </Button>
                {Object.entries(labels).map(([key, label]) => (
                  <Button key={key} size="small" disabled={busy}
                    onClick={() => entryAction(selected, key as ReaderAction)}>{label}</Button>
                ))}
              </>
            ) : (
              <>
                <Select size="small" aria-label={t("watchlists:folders.applyTo", "Apply to")} value={target}
                  onChange={setTarget} options={[
                    { value: "page", label: t("watchlists:folders.page", "This page") },
                    { value: "filtered", label: t("watchlists:folders.filtered", "All filtered results") },
                    { value: "folder", label: t("watchlists:folders.entire", "Entire folder") }
                  ]} />
                {readButtons(target === "page" ? { selection: target, page_token: page.page_token }
                  : target === "filtered" ? { selection: target, unread_only: unread } : { selection: target })}
              </>
            )}
          </div>
        )}
      </div>
      {error ? <p role="alert">{error}</p> : !page ? <Spin /> : (
        <>
          {page.groups.length === 0 ? (
            <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description={progress.complete
              ? t("watchlists:folders.empty", "No matching updates")
              : t("watchlists:folders.incomplete", "Results are incomplete.")} />
          ) : (
            <div ref={list} className="space-y-2" onKeyDown={(event) => {
              if (event.target !== document.activeElement || !(event.target instanceof HTMLElement) ||
                !event.target.matches("article") || event.ctrlKey || event.metaKey || event.altKey) return
              const rows = Array.from(event.currentTarget.querySelectorAll("article"))
              const delta = event.key === "j" ? 1 : event.key === "k" ? -1 : 0
              if (!delta) return
              event.preventDefault()
              rows[rows.indexOf(event.target) + delta]?.focus()
            }}>
              {page.clusters?.length ? page.clusters.map((cluster) => cluster.groups.length === 1
                ? renderGroup(cluster.groups[0])
                : <ClusterRow key={cluster.uid} cluster={cluster} renderGroup={renderGroup}
                  initiallyExpanded={cluster.groups.some((group) => group.uid === reopen)} />)
                : page.groups.map(renderGroup)}
            </div>
          )}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs text-text-muted">
              {t("watchlists:folders.keys", "Focus an article to use J/K to move, O to open and Space to review one copy.")}
            </span>
            <div className="flex items-center gap-2">
              <Button size="small" disabled={busy || !cursors.length}
                onClick={() => navigate({ unread, cursors: cursors.slice(0, -1) })}>{t("common:previous", "Previous")}</Button>
              <span className="text-sm tabular-nums">{cursors.length + 1}</span>
              <Button size="small" disabled={busy || !page.next_cursor}
                onClick={() => page.next_cursor && navigate({ unread, cursors: [...cursors, page.next_cursor] })}>
                {t("common:next", "Next")}
              </Button>
            </div>
          </div>
        </>
      )}
    </section>
  )
}

/** Similarity is presentation only. Never treat a cluster as a read or review target. */
const ClusterRow = ({ cluster, renderGroup, initiallyExpanded }: {
  cluster: ArticleCluster
  renderGroup: (group: ArticleGroup) => React.ReactNode
  initiallyExpanded: boolean
}) => {
  const { t } = useTranslation("watchlists")
  const [open, setOpen] = useState(initiallyExpanded)
  const Icon = open ? ChevronDown : ChevronRight
  const representative = cluster.representative.representative
  return <div className="rounded-xl border border-border bg-surface">
    <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}
      className="flex w-full items-center gap-2 rounded-xl p-3 text-left text-sm hover:bg-surface-hover focus-visible:ring-2 focus-visible:ring-primary">
      <Icon size={16} aria-hidden className="shrink-0" />
      <span className="min-w-0 break-words">
        <strong className="block">{representative.title || t("watchlists:items.untitled", "Untitled item")}</strong>
        {representative.source_name} · {t("watchlists:semantic.cluster", "{{count}} similar articles", { count: cluster.groups.length })}
        {" · "}{t("watchlists:items.unreadCount", "{{count}} unread", { count: cluster.unread_articles })}
      </span>
    </button>
    {open && <div className="space-y-2 px-2 pb-2 sm:pl-6">{cluster.groups.map(renderGroup)}</div>}
  </div>
}

interface GroupProps {
  group: ArticleGroup
  initiallyExpanded: boolean
  folder: FolderSummary
  readButtons: (target: FolderTarget) => React.ReactNode
  busy: boolean
  selected: string[]
  toggle: (uid: string, checked: boolean) => void
  entryAction: (ids: string[], action: ReaderAction) => void
  correct: Correct
}

const GroupRow = ({ group, initiallyExpanded, folder, readButtons, busy, selected, toggle, entryAction, correct }: GroupProps) => {
  const { t } = useTranslation("watchlists")
  const [expanded, setExpanded] = useState(initiallyExpanded)
  const [copies, setCopies] = useState(group.copies)
  const [cursor, setCursor] = useState(group.next_cursor)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState("")
  const grouped = group.copy_count > 1
  const expansion = useRef<AbortController>()
  useEffect(() => () => expansion.current?.abort(), [])
  const loadMore = async () => {
    if (!cursor) return
    expansion.current?.abort()
    const controller = new AbortController()
    expansion.current = controller
    setLoading(true)
    setError("")
    try {
      const result = await loadFolderCopies(folder.uid, group.uid, group.version, cursor, controller.signal)
      if (controller.signal.aborted) return
      if (result.uid !== group.uid || result.version !== group.version) {
        setError(t("watchlists:folders.changed", "Folder changed. Refresh to see the latest version."))
        return
      }
      setCopies((items) => [...items, ...result.copies])
      setCursor(result.next_cursor)
    } catch (cause) {
      if (!controller.signal.aborted) setError(folderError(t, cause))
    } finally {
      if (!controller.signal.aborted) setLoading(false)
    }
  }
  const readState = (read: boolean) => read ? t("watchlists:reader.readState", "Read")
    : t("watchlists:items.rowStatusUnread", "Unread")
  const renderArticle = (entry: ArticleSummary, overview: boolean) => {
    const title = entry.title || t("watchlists:items.untitled", "Untitled item")
    const url = safeExternalUrl(entry.url)
    const review = entry.reviewed ? t("watchlists:reader.reviewedState", "Reviewed")
      : t("watchlists:reader.needsReview", "Needs review")
    const read = entry.local_read ?? entry.shared_read
    const action = (choice: ReaderAction) => entryAction([entry.uid], choice)
    return (
      <article key={entry.uid} tabIndex={0} data-group={group.uid} data-entry={overview ? undefined : entry.uid} aria-label={title}
        className="space-y-2 rounded-lg p-3 outline-primary focus-visible:ring-2 focus-visible:ring-primary"
        onKeyDown={(event) => {
          if (event.target !== event.currentTarget || event.ctrlKey || event.altKey || event.metaKey || event.repeat) return
          if (event.key === "o" && url) openExternalUrl(url)
          if (event.key !== " " || busy) return
          event.preventDefault()
          if (overview) setExpanded(true)
          else action(entry.reviewed ? "unreview" : "review")
        }}>
        <ReaderRowContent title={title}
          source={overview ? copies.map((copy) => copy.source_name).join(" · ") : entry.source_name}
          preview={stripHtmlToText(entry.summary ?? "") || t("watchlists:items.noSummary", "No summary available")}
          timestamp={entry.published_at ? formatRelativeTime(entry.published_at, t) : ""}
          state={overview ? readState(!group.unread) : readState(read) + " · " + review}
          needsReview={!overview && !entry.reviewed}
        />
        <div className="flex flex-wrap items-center gap-2 text-sm">
          {overview ? (
            <>
              <Button size="small" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
                {t("watchlists:folders.copies", "{{count}} copies", { count: group.copy_count })}
              </Button>
              {readButtons({ selection: "group", group_uid: group.uid, group_version: group.version })}
            </>
          ) : (
            <>
              <Checkbox checked={selected.includes(entry.uid)} disabled={busy}
                aria-label={t("watchlists:folders.select", "Select {{title}} from {{source}}", {
                  title, source: entry.source_name
                })} onChange={(event) => toggle(entry.uid, event.target.checked)} />
              <ReaderActions item={entry} busy={busy} onAction={action} />
              <span className="text-xs text-text-muted">
                {t("watchlists:folders.sourceState", "Source · {{state}}", { state: readState(entry.source_read ?? entry.is_read) })}
              </span>
            </>
          )}
          {url && <a className="text-primary hover:underline" target="_blank" rel="noreferrer" href={url}>
            {t("watchlists:folders.original", "Open original")}
          </a>}
          {entry.stale && <span>{t("watchlists:folders.stale", "Previous results")}</span>}
        </div>
        {!overview && <AutomaticFiling filings={entry.automatic_filings} />}
        <details className="text-sm">
          <summary className="cursor-pointer text-text-muted">{t("watchlists:folders.why", "Why matched?")}</summary>
          <RuleReasons reasons={overview ? group.reasons : entry.reasons} rule={entry.stale ? undefined : folder.rule} />
          {!overview && <CopyExceptions entry={entry} busy={busy} change={correct} />}
        </details>
      </article>
    )
  }
  return (
    <div className="rounded-xl border border-border bg-surface">
      {renderArticle(group.representative, grouped)}
      {grouped && expanded && (
        <div className="mx-3 mb-3 divide-y divide-border rounded-lg bg-surface-hover/50">
          {copies.map((item) => renderArticle(item, false))}
          {error && <div role="alert">{error}</div>}
          {cursor && <Button size="small" loading={loading} onClick={loadMore}>
            {t("watchlists:folders.more", "Load more copies")}
          </Button>}
        </div>
      )}
    </div>
  )
}
