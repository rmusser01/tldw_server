import React, { useRef, useState } from "react"
import { Button, Popconfirm } from "antd"
import { newUuid } from "@/utils/uuid"
import { useTranslation } from "react-i18next"
import { useResearchRadar } from "@/hooks/useResearchRadar"
import { useAssertCurrentWatchlistsAccount, useInvalidateWatchlists, useWatchlistsAccountGeneration } from "@/hooks/useWatchlistsQuery"
import { checkRadarMonitor, deleteRadarMonitor, patchRadarMonitor, purgeRadarMonitor } from "@/services/research-radar"
import { useWatchlistsStore } from "@/store/watchlists"
import type { RadarMonitor } from "@/types/research-radar"
import { AcademicMonitorAction, AcademicMonitorEditor } from "../SetupWizard/AcademicMonitorEditor"
import { AcademicHealthSummary } from "../SourcesTab/SourceHealthSummary"
import { RadarLoadError } from "../shared/RadarLoadError"
import { radarError } from "../shared/radar-labels"

function MonitorRow({ monitor }: { monitor: RadarMonitor }) {
  const { t } = useTranslation("watchlists")
  const invalidate = useInvalidateWatchlists()
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const setTab = useWatchlistsStore(s => s.setActiveTab)
  const openRun = useWatchlistsStore(s => s.openRunDetail)
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)
  const pending = useRef(false)
  const requestId = useRef<string | null>(null)
  const deleted = monitor.status === "deleted"
  const paused = monitor.status === "paused"
  const check = monitor.health.last_check

  const run = async (action: () => Promise<unknown>) => {
    if (pending.current) return
    pending.current = true
    setBusy(true)
    setError("")
    try {
      assertCurrent()
      await action()
      await invalidate("radarMonitors", "jobs", "runs", "overview", "radarPapers", "radarPaper", "radarBriefing", "radarSummary")
    } catch (cause) {
      setError(radarError(cause, t))
      if ((cause as { status?: number })?.status === 409) void invalidate("radarMonitors")
    } finally {
      pending.current = false
      setBusy(false)
    }
  }

  const checkNow = async () => {
    requestId.current ??= newUuid()
    await checkRadarMonitor(monitor, requestId.current)
    requestId.current = null
  }

  const remove = deleted ? t("watchlists:radar.purge", "Purge history") : t("watchlists:radar.delete", "Delete monitor")
  return (
    <article className="space-y-2 border-t border-border py-3" aria-busy={busy}>
      <h4 className="m-0 break-words font-medium">{monitor.spec.query.text}</h4>
      <AcademicHealthSummary monitor={monitor} />
      <div className="flex flex-wrap items-center gap-2">
        {monitor.status === "active" && <Button disabled={busy} onClick={() => void run(checkNow)}>
          {t("watchlists:radar.now", "Check now")}
        </Button>}
        {deleted ? (
          <Button disabled={busy} onClick={() => void run(() => patchRadarMonitor(monitor, { restore: true }))}>
            {t("watchlists:radar.restore", "Restore")}
          </Button>
        ) : (
          <>
            <Button disabled={busy} onClick={() => void run(() => patchRadarMonitor(monitor, { paused: !paused }))}>
              {paused ? t("watchlists:radar.resume", "Resume") : t("watchlists:radar.pause", "Pause")}
            </Button>
            {!monitor.spec.citation && <AcademicMonitorAction monitor={monitor} label={t("common:edit", "Edit")} beforeOpen={() => !busy} />}
          </>
        )}
        {check && <Button disabled={busy} onClick={() => { setTab("runs"); openRun(check.run_id) }}>
          {t("watchlists:radar.viewRun", "View last check")}
        </Button>}
        <Popconfirm key={monitor.revision} title={remove} okText={remove} cancelText={t("common:cancel", "Cancel")}
          description={deleted
            ? t("watchlists:radar.purgeWarning", "Permanently remove this monitor’s history. Shared papers and imports are kept.")
            : t("watchlists:radar.deleteWarning", "Stop checks and cancel delivery of outstanding papers. Updates stay available until you purge history.")}
          onConfirm={() => run(() => deleted ? purgeRadarMonitor(monitor) : deleteRadarMonitor(monitor))}>
          <Button danger disabled={busy}>{remove}</Button>
        </Popconfirm>
      </div>
      {busy && <p role="status">{t("watchlists:radar.working", "Updating monitor…")}</p>}
      {error && <p role="alert">{error}</p>}
    </article>
  )
}

export function AcademicMonitors({ watchlistId, editId, closeEdit }: {
  watchlistId?: number | null
  editId?: string
  closeEdit?: () => void
}) {
  const { t } = useTranslation("watchlists")
  const query = useResearchRadar()
  const generation = useWatchlistsAccountGeneration()
  if (!query.data) return query.isError ? <RadarLoadError query={query} /> : null
  const { settings, items } = query.data
  const monitors = items.filter(monitor => watchlistId == null || monitor.watchlist_id === watchlistId)
  const editing = items.find(monitor => monitor.id === editId && monitor.status !== "deleted" && !monitor.spec.citation)
  return (
    <section className="space-y-3 rounded-lg border border-border bg-surface p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="m-0 font-semibold">{t("watchlists:radar.title", "Research Radar")}</h3>
        <AcademicMonitorAction watchlistId={watchlistId} label={t("watchlists:radar.add", "Watch academic papers")} />
      </div>
      {query.isError && <Button onClick={() => void query.refetch()}>{t("watchlists:radar.reload", "Retry loading monitors")}</Button>}
      {!monitors.length && <p className="text-sm text-text-muted">{t("watchlists:radar.start", "Follow a topic on OpenAlex or arXiv with a daily check.")}</p>}
      {monitors.map(monitor => <MonitorRow key={`${generation}-${monitor.id}`} monitor={monitor} />)}
      {monitors.length > 0 && (
        <p className="text-sm text-text-muted">{t("watchlists:radar.pagination", "Paper monitors are managed here and counted in the monitor totals below.")}</p>
      )}
      {editing && closeEdit && <AcademicMonitorEditor key={`${generation}-${editing.id}`} settings={settings} monitor={editing} close={closeEdit} />}
    </section>
  )
}
