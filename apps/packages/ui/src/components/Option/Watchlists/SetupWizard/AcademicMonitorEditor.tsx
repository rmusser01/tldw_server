import React, { useRef, useState } from "react"
import { Button, Modal } from "antd"
import { newUuid } from "@/utils/uuid"
import { useTranslation } from "react-i18next"
import { useResearchRadar } from "@/hooks/useResearchRadar"
import {
  useAssertCurrentWatchlistsAccount,
  useInvalidateWatchlists,
  useWatchlistsAccountGeneration,
  useWatchlistsQuery
} from "@/hooks/useWatchlistsQuery"
import { fetchWatchlists } from "@/services/watchlists"
import { createRadarMonitor, patchRadarMonitor, previewRadarSearch } from "@/services/research-radar"
import type { RadarMonitor, RadarPreview, RadarQuery, RadarSettings, RadarSpec } from "@/types/research-radar"
import { isRadarProvider, providerNames, radarError } from "../shared/radar-labels"
import { restoreFocusToElement } from "../shared/focus-management"
import { AcademicOptions, fieldStyle } from "./AcademicOptions"
import { AcademicPreview } from "./AcademicPreview"

interface Target {
  name: string
  create: () => Promise<number>
}

interface EditorProps {
  topic?: string
  sourceIds?: string[]
  watchlistId?: number | null
  target?: Target
  monitor?: RadarMonitor
  onSaved?: (monitor: RadarMonitor) => void
}

interface Review {
  preview: RadarPreview
  spec: Omit<RadarSpec, "watchlist_id">
  destination: number
  key: string
}

export function AcademicMonitorAction(props: EditorProps & { label: string; beforeOpen?: () => boolean }) {
  const { t } = useTranslation("watchlists")
  const { data } = useResearchRadar()
  const [saved, setSaved] = useState<{ generation: number; topic?: string }>()
  const generation = useWatchlistsAccountGeneration()
  const [trigger, setTrigger] = useState<{ generation: number; button: HTMLElement }>()
  if (!data) return null
  return (
    <>
      <Button onClick={event => {
        if (props.beforeOpen?.() !== false) setTrigger({ generation, button: event.currentTarget })
      }}>{props.label}</Button>
      {props.topic && saved?.generation === generation && saved.topic === props.topic && <p role="status">
        {t("watchlists:setup.savedSuccess", "Monitor saved. Run or edit it in Monitors.")}
      </p>}
      {trigger?.generation === generation && (
        <AcademicMonitorEditor {...props} settings={data.settings} onSaved={result => {
          setSaved({ generation, topic: props.topic })
          props.onSaved?.(result)
        }} close={() => {
          setTrigger(undefined)
          restoreFocusToElement(trigger.button)
        }} />
      )}
    </>
  )
}

export function AcademicMonitorEditor({
  monitor: initialMonitor, topic, sourceIds, watchlistId, target, onSaved, close, settings: initialSettings
}: EditorProps & { settings: RadarSettings; close: () => void }) {
  const { t } = useTranslation("watchlists")
  // An intervening background refresh must never silently change a revision or model grant.
  const [monitor] = useState(initialMonitor)
  const [settings] = useState(initialSettings)
  const original = monitor?.spec
  const [sources, setSources] = useState<string[]>(original?.query.providers ?? sourceIds ?? ["openalex", "arxiv"])
  const [filters, setFilters] = useState({
    orcid: original?.query.orcid ?? "", issn: original?.query.issn ?? "", category: original?.query.category ?? ""
  })
  const [busy, setBusy] = useState<"saving" | "previewing">()
  const [error, setError] = useState("")
  const [review, setReview] = useState<Review>()
  const [approved, setApproved] = useState(false)
  const operation = useRef<AbortController | null>(null)
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const invalidate = useInvalidateWatchlists()
  const choices = useWatchlistsQuery("radarDestinations", null, async ({ signal }) => {
    const rows = []
    for (let page = 1; ; page++) {
      const result = await fetchWatchlists({ status: "active", page, size: 100 }, signal)
      rows.push(...result.items)
      if (!result.items.length || rows.length >= result.total) return rows
    }
  }, { enabled: !target })
  const unsupported = sources.filter(name => !isRadarProvider(name))
  const providers = sources.filter(isRadarProvider)
  const incompatible = (providers.includes("arxiv") && (filters.orcid.trim() || filters.issn.trim())) ||
    (providers.includes("openalex") && filters.category.trim())
  const permitted = !busy && !unsupported.length && !incompatible && providers.length > 0
  const clear = () => {
    setReview(undefined)
    setApproved(false)
    setError("")
  }

  const preview = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (operation.current || !permitted) return
    const fields = new FormData(event.currentTarget)
    const value = (key: string) => String(fields.get(key) ?? "").trim()
    const query: RadarQuery = { text: value("topic"), providers }
    for (const key of ["orcid", "issn", "category"] as const) {
      if (filters[key].trim()) query[key] = filters[key].trim()
    }
    const search = {
      query,
      schedule: { local_time: value("time"), timezone: value("zone") },
      limits: { initial_days: Number(value("days")), works_per_run: Number(value("works")),
        // The field is hidden while the server has no model. Keep a budget for when it does.
        cards_per_day: fields.has("cards") ? Number(value("cards")) : original?.limits.cards_per_day ?? 20 }
    }
    const controller = new AbortController()
    operation.current = controller
    clear()
    setBusy("previewing")
    try {
      assertCurrent()
      const result = await previewRadarSearch(search, controller.signal)
      assertCurrent(controller.signal)
      const analysis = fields.has("analysis")
      const identity = result.providers.openalex
      const spec = {
        ...search, query: result.query,
        analysis_enabled: analysis,
        ...(analysis && { analysis_target: { provider: settings.provider, model: settings.model } }),
        delivery: {
          max_items: Number(value("maxItems")), email: fields.has("email"),
          audio: fields.has("audio"), chatbook: fields.has("chatbook")
        },
        confirmed_ids: Object.keys(identity?.identities ?? {}).sort(),
        ...(identity?.identity_token && { identity_token: identity.identity_token })
      }
      setReview({ spec, destination: Number(value("destination")), preview: result, key: newUuid() })
    } catch (cause) {
      if (!controller.signal.aborted) setError(radarError(cause, t))
    } finally {
      operation.current = null
      setBusy(undefined)
    }
  }

  const ready = review && review.spec.query.providers.some(p =>
    ["complete", "more"].includes(review.preview.providers[p]?.status ?? "")
  ) && (!(review.spec.query.orcid || review.spec.query.issn) ||
      (approved && review.preview.providers.openalex?.identity_token))

  const save = async () => {
    if (!review || !ready || operation.current) return
    operation.current = new AbortController()
    setBusy("saving")
    setError("")
    try {
      assertCurrent()
      const id = target ? await target.create() : review.destination
      assertCurrent()
      const result = monitor
        ? await patchRadarMonitor(monitor, review.spec)
        : await createRadarMonitor({ ...review.spec, watchlist_id: id }, review.key)
      assertCurrent()
      void invalidate("radarMonitors", "radarDestinations", "jobs", "overview")
      close()
      onSaved?.(result)
    } catch (cause) {
      const status = (cause as { status?: number })?.status
      if (status === 409) void invalidate("radarMonitors")
      if (status === 409 || status === 422) clear()
      setError(radarError(cause, t))
    } finally {
      operation.current = null
      setBusy(undefined)
    }
  }

  const cancel = () => {
    if (busy === "saving") return
    operation.current?.abort()
    close()
  }

  return (
    <Modal open rootClassName="watchlists-portal" title={monitor ? t("watchlists:radar.edit", "Edit paper monitor") : t("watchlists:radar.create", "Watch a paper search")}
      width={620} footer={null} onCancel={cancel} closable={busy !== "saving"} maskClosable={false}>
      <form onSubmit={event => void preview(event)} className="space-y-4">
        <fieldset disabled={Boolean(busy)} onChange={clear} className="space-y-3">
          {monitor || target ? (
            <p>{t("watchlists:radar.destination", "Watchlist")} · {target?.name ?? choices.data?.find(w => w.id === monitor?.watchlist_id)?.name ?? `#${monitor?.watchlist_id}`}</p>
          ) : (
            <label className="block">{t("watchlists:radar.destination", "Watchlist")}
              <select className={fieldStyle + " pr-10"} name="destination" required key={choices.data?.length}
                defaultValue={watchlistId ?? ""}>
                <option value="">{choices.isLoading
                  ? t("watchlists:radar.loading", "Loading Watchlists…")
                  : t("watchlists:radar.choose", "Choose a Watchlist")}</option>
                {choices.data?.map(w => <option key={w.id} value={w.id}>{w.name}</option>)}
              </select>
            </label>
          )}
          {choices.isError && <Button onClick={() => void choices.refetch()}>{t("watchlists:radar.retryLists", "Retry loading Watchlists")}</Button>}
          {choices.data?.length === 0 && <p role="status">{t("watchlists:radar.empty", "Create an active Watchlist in Setup & Health first.")}</p>}
          <label className="block">{t("watchlists:radar.topic", "Topic")}
            <input name="topic" className={fieldStyle} defaultValue={original?.query.text ?? topic} maxLength={256} required />
          </label>
          <div className="flex flex-wrap gap-4">
            {(["openalex", "arxiv"] as const).map(p => (
              <label key={p}><input type="checkbox" checked={providers.includes(p)}
                onChange={e => setSources(e.target.checked ? [...sources, p] : sources.filter(s => s !== p))} /> {providerNames[p]}</label>
            ))}
          </div>
          {unsupported.length > 0 && (
            <div role="alert">
              <p>{t("watchlists:radar.unsupported", "Daily monitoring is unavailable for {{sources}}.", { sources: unsupported.join(", ") })}</p>
              <Button onClick={() => { clear(); setSources(providers) }}>{t("watchlists:radar.remove", "Remove unsupported sources")}</Button>
            </div>
          )}
          <div className="grid gap-2 sm:grid-cols-3">
            {(["orcid", "issn", "category"] as const).map(key => (
              <label key={key}>{key === "category" ? t("watchlists:radar.category", "arXiv category") : key.toUpperCase()}
                <input className={fieldStyle} value={filters[key]} maxLength={{ orcid: 64, issn: 10, category: 28 }[key]}
                  onChange={e => setFilters({ ...filters, [key]: e.target.value })} />
              </label>
            ))}
          </div>
          {Boolean(incompatible) && <p role="alert">{t("watchlists:radar.filters", "ORCID and ISSN require OpenAlex alone. Categories require arXiv alone.")}</p>}
          <p className="text-sm text-text-muted">{t("watchlists:radar.disclosure", "Preview sends the topic and filters to the checked providers. Up to five papers per provider are shown. Licensing or missing abstracts can limit results to metadata.")}</p>
          <AcademicOptions spec={original} settings={settings} />
        </fieldset>
        {review && <AcademicPreview preview={review.preview} spec={review.spec} onApprove={setApproved} />}
        {busy && <p role="status">{busy === "saving"
          ? t("watchlists:radar.saving", "Saving monitor…")
          : t("watchlists:radar.previewing", "Checking providers…")}</p>}
        {error && <p role="alert" className="text-danger">{error}</p>}
        <div className="sticky bottom-0 flex flex-wrap justify-end gap-2 bg-surface py-2">
          <Button onClick={cancel} disabled={busy === "saving"}>{t("common:cancel", "Cancel")}</Button>
          <Button htmlType="submit" type={review ? "default" : "primary"} disabled={!permitted}>
            {t("watchlists:radar.preview", "Preview search")}
          </Button>
          {review && <Button type="primary" disabled={!ready || Boolean(busy)} onClick={() => void save()}>
            {t("watchlists:radar.save", "Save monitor")}
          </Button>}
        </div>
      </form>
    </Modal>
  )
}
