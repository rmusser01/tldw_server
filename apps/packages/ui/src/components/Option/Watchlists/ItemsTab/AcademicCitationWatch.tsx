import React, { useEffect, useRef, useState } from "react"
import { Button, Modal } from "antd"
import { useTranslation } from "react-i18next"
import { useResearchRadar } from "@/hooks/useResearchRadar"
import { useAssertCurrentWatchlistsAccount, useInvalidateWatchlists } from "@/hooks/useWatchlistsQuery"
import {
  confirmCitationWatch, previewCitationWatch, type CitationOptions, type CitationPreview, type CitationSeed
} from "@/services/research-radar-citations"
import type { RadarMonitor } from "@/types/research-radar"
import { AcademicSchedule } from "../SetupWizard/AcademicOptions"
import { restoreFocusToElement } from "../shared/focus-management"
import { radarError, radarStatus } from "../shared/radar-labels"

type Props = Omit<CitationSeed, "openalex"> & { openalex?: string; title: string }

export function AcademicCitationWatch({ title, openalex, ...ids }: Props) {
  const { t } = useTranslation("watchlists")
  const monitors = useResearchRadar()
  const [trigger, setTrigger] = useState<HTMLElement>()
  const [saved, setSaved] = useState<RadarMonitor["status"]>()
  if (!monitors.isSuccess || monitors.data?.settings.citations_enabled !== true) return null
  if (typeof openalex !== "string" || !/^W[0-9]{1,20}$/.test(openalex)) return <p className="text-sm text-text-muted">
    {t("watchlists:radarCitation.ineligible", "Watching citations requires an OpenAlex work ID on this version of the paper.")}
  </p>
  return <>
    <Button aria-haspopup="dialog" onClick={event => { setSaved(undefined); setTrigger(event.currentTarget) }}>
      {t("watchlists:radarCitation.action", "Watch citations")}
    </Button>
    {saved && <p role="status">
      {saved === "paused" ? t("watchlists:radarCitation.paused", "Citation watch paused. Choose Resume in Monitors to restart it.")
        : saved === "deleted" ? t("watchlists:radarCitation.deleted", "Citation watch deleted. Choose Restore in Monitors to bring it back.")
        : saved === "pending" ? t("watchlists:radarCitation.pending", "Citation watch waiting for a schedule. Check its status in Monitors.")
        : t("watchlists:radarCitation.saved", "Citation watch saved. Manage it in Monitors.")}
    </p>}
    {trigger && <CitationDialog title={title} seed={{ ...ids, openalex }} close={success => {
      setSaved(success)
      setTrigger(undefined)
      restoreFocusToElement(trigger)
    }} />}
  </>
}

type Review = { preview: CitationPreview; options: CitationOptions; token: string }

function CitationDialog({ title, seed, close }: { title: string; seed: CitationSeed; close: (saved?: RadarMonitor["status"]) => void }) {
  const { t } = useTranslation("watchlists")
  const assertCurrent = useAssertCurrentWatchlistsAccount()
  const invalidate = useInvalidateWatchlists()
  const time = useRef<HTMLInputElement>(null)
  const enteredForm = useRef(false)
  const active = useRef<AbortController | null>(null)
  const [busy, setBusy] = useState<"preview" | "save">()
  const [review, setReview] = useState<Review>()
  const [error, setError] = useState("")
  useEffect(() => () => active.current?.abort(), [])

  const dismiss = () => {
    if (busy === "save") return
    active.current?.abort()
    close()
  }
  const clear = () => {
    setReview(undefined)
    setError("")
  }
  const submit = async (options: CitationOptions, token?: string) => {
    if (active.current) return
    const controller = new AbortController()
    const { signal } = controller
    active.current = controller
    setBusy(token ? "save" : "preview")
    clear()
    try {
      assertCurrent(signal)
      if (token) {
        const status = await confirmCitationWatch(seed, options, token, signal)
        assertCurrent(signal)
        void invalidate("radarMonitors", "jobs", "overview")
        close(status)
      } else {
        const preview = await previewCitationWatch(seed, options, signal)
        assertCurrent(signal)
        if (!["complete", "more"].includes(preview.status)) {
          setError(radarStatus(preview.status, t))
        } else if (typeof preview.preview_token !== "string" || !preview.preview_token.trim()) {
          setError(t("watchlists:radarCitation.expired", "Preview unavailable. Preview again before confirming."))
        } else {
          setReview({ preview, options, token: preview.preview_token })
        }
      }
    } catch (cause) {
      if (signal.aborted) return
      if ((cause as { status?: number })?.status === 409) {
        void invalidate("radarMonitors", "jobs")
        setError(t("watchlists:radarCitation.conflict", "Check Monitors for an existing citation watch before trying again."))
      } else {
        setError(radarError(cause, t))
      }
    } finally {
      active.current = null
      if (!signal.aborted) setBusy(undefined)
    }
  }
  const preview = review?.preview
  return <Modal open rootClassName="watchlists-portal" title={t("watchlists:radarCitation.action", "Watch citations")} footer={null}
    closable={busy !== "save"} onCancel={dismiss}
    afterOpenChange={open => { if (open && !enteredForm.current) time.current?.focus() }}>
    <form className="space-y-3 [overflow-wrap:anywhere]" onFocusCapture={() => { enteredForm.current = true }}
      onChange={clear} onSubmit={event => {
        event.preventDefault()
        const data = new FormData(event.currentTarget)
        void submit({
          schedule: { local_time: String(data.get("time")), timezone: String(data.get("zone")).trim() },
          initial_days: Number(data.get("days")), works_per_run: Number(data.get("works"))
        })
      }}>
      <p className="font-medium">{title} · OpenAlex {seed.openalex}</p>
      <p>{t("watchlists:radarCitation.direction", "Watch only papers that cite this work directly (depth 1). Results never start new watches.")}</p>
      <p className="text-sm text-text-muted">{t("watchlists:radarCitation.cost", "Preview and each daily check send the work ID to OpenAlex in one request. The first window records history without alerts. Later checks overlap by 2 days of publication dates. Late citations can be missed.")}</p>
      <fieldset disabled={!!busy}><AcademicSchedule citation timeRef={time} /></fieldset>
      {busy && <p role="status">{busy === "save"
        ? t("watchlists:radarCitation.saving", "Saving citation watch…")
        : t("watchlists:radarCitation.loading", "Checking OpenAlex…")}</p>}
      {error && <p role="alert">{error}</p>}
      <div aria-live="polite" className="space-y-2">
        {preview && <>
          <h4 className="font-medium">{t("watchlists:radarCitation.source", "Watchlist #{{list}} · OpenAlex {{seed}} · Evidence {{version}}", {
            list: preview.watchlist_id, seed: preview.seed_id, version: preview.observation_id.slice(0, 12)
          })}</h4>
          <p>{t("watchlists:radar.next", "Next check")} · {new Date(preview.next_run_at).toLocaleString(undefined, {
            timeZone: preview.schedule.timezone
          })} {preview.schedule.timezone}</p>
          {preview.truncated || preview.status === "more"
            ? <p>{t("watchlists:radarCitation.incomplete", "Incomplete coverage. More papers may remain after this check.")}</p>
            : <p>{preview.results.length ? radarStatus(preview.status, t)
                : t("watchlists:radarCitation.empty", "No citing papers found in this window.")}</p>}
          {preview.results.length > 0 && <ul className="max-h-36 list-disc overflow-y-auto ps-5">
            {preview.results.map(({ title }, i) => <li key={i}>{title}</li>)}
          </ul>}
        </>}
      </div>
      <div className="flex flex-wrap justify-end gap-2">
        <Button disabled={busy === "save"} onClick={dismiss}>{t("watchlists:radarHandoff.cancel", "Cancel")}</Button>
        <Button type={review ? "default" : "primary"} disabled={!!busy} htmlType="submit">
          {t("watchlists:radarCitation.preview", "Preview citations")}
        </Button>
        {review && <Button type="primary" onClick={() => void submit(review.options, review.token)}>
          {t("watchlists:radarCitation.confirm", "Confirm citation watch")}
        </Button>}
      </div>
    </form>
  </Modal>
}
