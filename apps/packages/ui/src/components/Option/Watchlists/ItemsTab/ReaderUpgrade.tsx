import React, { useCallback, useEffect, useRef, useState } from "react"
import { Button, Pagination, Spin } from "antd"
import { useTranslation } from "react-i18next"
import { fetchReaderUpgrade, reviewReaderUpgrade } from "@/services/watchlists"
import type { ReaderUpgradeDecision, ReaderUpgradeInventory } from "@/services/watchlists"
import { useWatchlistsOwnerSignal } from "../shared/WatchlistsOwnerBoundary"

const pageSize = 50

/** The owner can inspect uncertain history without making it eligible for reader actions. */
export const ReaderUpgrade = ({ onResolved }: { onResolved: () => void }) => {
  const { t } = useTranslation("watchlists")
  const owner = useWatchlistsOwnerSignal()
  const [data, setData] = useState<ReaderUpgradeInventory>()
  const [page, setPage] = useState(1)
  const [busy, setBusy] = useState(true)
  const [failed, setFailed] = useState(false)
  const current = useRef<symbol>()

  const load = useCallback(async (next: number, decision?: ReaderUpgradeDecision) => {
    if (owner.aborted) return
    const attempt = Symbol()
    current.current = attempt
    setFailed(false)
    setBusy(true)
    try {
      const result = decision
        ? await reviewReaderUpgrade(decision, owner)
        : await fetchReaderUpgrade((next - 1) * pageSize, pageSize, owner)
      if (owner.aborted || attempt !== current.current) return
      if (!result.blocked) {
        onResolved()
        return
      }
      setData(result)
      setPage(next)
    } catch {
      if (!owner.aborted && attempt === current.current) setFailed(true)
    } finally {
      if (!owner.aborted && attempt === current.current) setBusy(false)
    }
  }, [owner, onResolved])

  useEffect(() => {
    void load(1)
    return () => { current.current = undefined }
  }, [load])

  const renderLinks = (links: ReaderUpgradeInventory["groups"] | ReaderUpgradeInventory["watchlists"]) => (
    <ul className="divide-y divide-border">
      {links.map((link) => {
        const { source_uid, source_url } = link
        const target = "group_uid" in link
          ? { group_uid: link.group_uid } : { watchlist_uid: link.watchlist_uid }
        const name = "group_name" in link ? link.group_name : link.watchlist_name
        return (
          <li key={source_uid + (target.group_uid ?? target.watchlist_uid)} className="flex flex-wrap items-center gap-2 py-2">
            <div className="min-w-0 flex-1 break-words">
              <strong>{name ?? t("watchlists:upgrade.missing", "Unavailable")}</strong>
              <div>{source_url ?? t("watchlists:upgrade.missing", "Unavailable")}</div>
            </div>
            <Button disabled={busy || !source_url || !name}
              onClick={() => void load(1, { decision: "bind", source_uid, ...target })}>
              {t("watchlists:upgrade.bind", "Link feed")}
            </Button>
            <Button disabled={busy}
              onClick={() => void load(1, { decision: "discard", source_uid, ...target })}>
              {t("watchlists:upgrade.discard", "Discard link")}
            </Button>
          </li>
        )
      })}
    </ul>
  )

  return (
    <section aria-labelledby="upgrade-title" aria-busy={busy} className="mx-auto max-w-3xl space-y-4 p-4 text-text">
      <h2 id="upgrade-title" className="text-lg font-semibold">{t("watchlists:upgrade.title", "Review historical Updates")}</h2>
      <p>{t("watchlists:upgrade.description", "Monitor runs and WebSub deliveries are paused. Check the feed, group and Watchlist links before confirming them. Historical Updates stay read-only because their original ingestion status is unknown.")}</p>
      {failed && (
        <div role="alert" className="space-y-2">
          <p>{t("watchlists:upgrade.error", "Could not load the latest review. Refresh the list and try again.")}</p>
          <Button onClick={() => void load(1)}>{t("watchlists:upgrade.retry", "Refresh review")}</Button>
        </div>
      )}
      {busy && <Spin aria-label={t("watchlists:upgrade.loading", "Loading historical Updates")} />}
      {data && !failed && (
        <>
          <h3 className="font-semibold">{t("watchlists:upgrade.groups", "Group links to review ({{total}})", { total: data.unresolved_groups })}</h3>
          {renderLinks(data.groups)}
          <h3 className="font-semibold">{t("watchlists:upgrade.watchlists", "Watchlist links to review ({{total}})", { total: data.unresolved_watchlists ?? 0 })}</h3>
          {renderLinks(data.watchlists ?? [])}
          <h3 className="font-semibold">{t("watchlists:upgrade.history", "Historical Updates ({{total}})", { total: data.unresolved_items })}</h3>
          <ul className="divide-y divide-border">
            {data.history.map((item) => (
              <li key={item.uid} className="break-words py-2">
                <p>{item.title || item.url || t("watchlists:upgrade.missing", "Unavailable")}</p>
                <p className="text-sm text-text-muted">
                  {item.created_at} · {item.status} · {item.reviewed ? t("watchlists:upgrade.reviewed", "Reviewed") : t("watchlists:upgrade.unreviewed", "Not reviewed")}
                </p>
              </li>
            ))}
          </ul>
          <Pagination current={page} pageSize={pageSize} showSizeChanger={false}
            total={Math.max(data.unresolved_items, data.unresolved_groups, data.unresolved_watchlists ?? 0)} hideOnSinglePage
            disabled={busy} onChange={(next) => void load(next)} />
          {!data.history_acknowledged && (
            <Button type="primary" disabled={busy}
              onClick={() => void load(1, { decision: "acknowledge_history", count: data.unresolved_items })}>
              {t("watchlists:upgrade.ack", "Keep history read-only")}
            </Button>
          )}
        </>
      )}
    </section>
  )
}
