import React, { useEffect, useMemo, useState } from "react"
import { Button, Spin } from "antd"
import { useTranslation } from "react-i18next"
import { folderExceptions } from "@/services/smart-folders"
import type { ArticleSummary, ExceptionKind, ExceptionPage, FolderSummary } from "@/types/smart-folders"
import { folderError } from "./SmartFolderEditor"

export type Correct = (target: string, kind: ExceptionKind | null) => void

/** Use only occurrence and source identities, even inside a similarity cluster or an expanded exact group. */
export const CopyExceptions = ({ entry, busy, change }: {
  entry: ArticleSummary; busy: boolean; change: Correct
}) => {
  const { t } = useTranslation("watchlists")
  const included = entry.reasons.some((reason) => reason.operator === "include_entry")
  return <div className="mt-2 space-y-2 border-t border-border pt-2">
    <p className="break-words">{t("watchlists:exceptions.copy", "Only this copy from {{source}} will change.", {
      source: entry.source_name
    })}</p>
    <div className="flex flex-wrap gap-2">
      {!included && <Button size="small" disabled={busy} onClick={() => change(entry.uid, "include_entry")}>
        {t("watchlists:exceptions.include", "Always include this article")}
      </Button>}
      <Button size="small" disabled={busy} onClick={() => change(entry.uid, "exclude_entry")}>
        {t("watchlists:exceptions.exclude", "Exclude this article")}
      </Button>
    </div>
    <p className="break-words">{t("watchlists:exceptions.sourceEffect", "Source exclusion hides all current and future copies from {{source}} in this folder.", {
      source: entry.source_name
    })}</p>
    <Button size="small" disabled={busy} onClick={() => change(entry.source_uid, "exclude_source")}>
      {t("watchlists:exceptions.source", "Exclude this source")}
    </Button>
  </div>
}

/** Read a bounded page of live labels, including removable dormant choices. */
export const FolderExceptions = ({ folder, busy, change, refresh }: {
  folder: FolderSummary; busy: boolean; change: Correct; refresh: () => void
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [cursors, setCursors] = useState<string[]>([])
  const { uid, revision, scope_version } = folder
  // Retention can invalidate labels even on a retry of the same cursor and revision.
  const lookup = useMemo(() => ({ uid, revision, scope_version, cursors, t, refresh }),
    [uid, revision, scope_version, cursors, t, refresh])
  const [response, setResponse] = useState<{ lookup: typeof lookup; page?: ExceptionPage; error?: string }>()
  const current = response?.lookup === lookup ? response : undefined
  const loading = !current
  const error = current?.error
  const items = current?.page?.items ?? []
  const next = current?.page?.next_cursor
  useEffect(() => {
    const controller = new AbortController()
    const { uid, revision, scope_version, cursors, t, refresh } = lookup
    void folderExceptions(uid, cursors.at(-1) ?? null, controller.signal).then((result) => {
      if (controller.signal.aborted) return
      if (result.revision !== revision || result.scope_version !== scope_version) {
        setResponse({ lookup, error: t("watchlists:folders.changed", "Folder changed. Refresh to see the latest version.") })
        refresh()
      } else {
        setResponse({ lookup, page: result })
      }
    }).catch((cause) => {
      if (controller.signal.aborted) return
      if ([404, 409].includes((cause as { status?: number })?.status ?? 0)) {
        refresh()
      }
      setResponse({ lookup, error: folderError(t, cause) })
    })
    return () => controller.abort()
  }, [lookup])
  return <section className="min-w-0 space-y-2 rounded-xl border border-border bg-surface p-3 text-sm">
    <p>{t("watchlists:exceptions.help", "Exceptions apply only in this folder. Removing one checks the rule again without filing past articles.")}</p>
    <p className="text-text-muted">{t("watchlists:exceptions.tip", "To include a missing article, open Edit folder and use Test rule on the saved settings.")}</p>
    {!loading && !error && !items.length && !cursors.length && <p role="status">{t("watchlists:exceptions.none", "No exceptions")}</p>}
    <ul className="divide-y divide-border">{items.map((item) => {
      const source = item.kind === "exclude_source"
      const name = item.source_name ?? t("watchlists:folders.missing", "Unavailable source")
      const target = source ? name : (item.title ?? t("watchlists:items.untitled", "Untitled item")) + " · " + name
      const label = target + " · " + item.target_uid.slice(0, 8)
      return <li key={item.target_uid} className="flex flex-wrap items-center justify-between gap-2 py-2">
        <div className="min-w-0 break-words">
          <strong>{source ? t("watchlists:exceptions.excludedSource", "Source excluded")
            : item.kind === "include_entry" ? t("watchlists:exceptions.included", "Manually included")
              : t("watchlists:exceptions.excluded", "Article excluded")}</strong>
          <p>{label}</p>
          {item.dormant_reason && <p className="text-text-muted">{item.dormant_reason === "source_excluded"
            ? t("watchlists:exceptions.behindSource", "Dormant while the source is excluded")
            : item.dormant_reason === "outside_history"
              ? t("watchlists:exceptions.history", "Dormant outside the selected history")
              : t("watchlists:exceptions.unavailable", "Dormant because this target is unavailable")}</p>}
        </div>
        <Button size="small" disabled={busy} aria-label={t("watchlists:exceptions.remove", "Remove exception") + " · " + label}
          onClick={() => change(item.target_uid, null)}>
          {t("watchlists:exceptions.remove", "Remove exception")}
        </Button>
      </li>
    })}</ul>
    {loading ? <Spin size="small" /> : error ? <div role="alert">{error}{" "}
      <Button size="small" onClick={() => setCursors([])}>{t("common:retry", "Retry")}</Button>
    </div> : <div className="flex flex-wrap gap-2">
      {cursors.length > 0 && <Button size="small" onClick={() => setCursors(cursors.slice(0, -1))}>
        {t("watchlists:exceptions.previous", "Previous exceptions")}
      </Button>}
      {next && <Button size="small" onClick={() => setCursors([...cursors, next])}>
        {t("watchlists:exceptions.more", "Load more exceptions")}
      </Button>}
    </div>}
  </section>
}
