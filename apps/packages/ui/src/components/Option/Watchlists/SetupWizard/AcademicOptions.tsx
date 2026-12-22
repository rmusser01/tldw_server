import React from "react"
import { useTranslation } from "react-i18next"
import type { RadarSettings, RadarSpec } from "@/types/research-radar"

export const fieldStyle = "mt-1 block min-h-10 w-full rounded-md border border-border bg-surface px-2 text-sm text-text focus:border-primary"

export function AcademicSchedule({ spec, citation = false, timeRef }: {
  spec?: RadarSpec
  citation?: boolean
  timeRef?: React.Ref<HTMLInputElement>
}) {
  const { t } = useTranslation("watchlists")
  const zones = React.useId()
  const zone = spec?.schedule.timezone ?? (citation ? "UTC" : Intl.DateTimeFormat().resolvedOptions().timeZone)
  return (
    <div className="grid grid-cols-2 gap-3">
      <label>{t("watchlists:radar.time", "Daily check")}
        <input ref={timeRef} name="time" type="time" required className={fieldStyle} defaultValue={spec?.schedule.local_time ?? (citation ? "08:00" : "07:30")} />
      </label>
      <label>{t("watchlists:radar.zone", "Time zone")}
        <input name="zone" list={zones} maxLength={128} required className={fieldStyle} defaultValue={zone} />
        <datalist id={zones}>{Intl.supportedValuesOf?.("timeZone").map(z => <option key={z} value={z} />)}</datalist>
      </label>
      <label>{t("watchlists:radar.days", "History in days (1–31)")}
        <input name="days" type="number" required className={fieldStyle} min={1} max={31} defaultValue={spec?.limits.initial_days ?? 7} />
      </label>
      <label>{citation ? t("watchlists:radarCitation.limit", "Records per check (1–50)") : t("watchlists:radar.works", "New records per check (1–500)")}
        <input name="works" type="number" required className={fieldStyle} min={1} max={citation ? 50 : 500}
          defaultValue={spec?.limits.works_per_run ?? (citation ? 20 : 200)} />
      </label>
    </div>
  )
}

export function AcademicOptions({ settings, spec }: { settings: RadarSettings; spec?: RadarSpec }) {
  const { t } = useTranslation("watchlists")
  const cap = Math.min(100, Math.max(0, settings.cards_per_day))
  const canAnalyze = Boolean(cap && settings.provider && settings.model)
  const targetMatches = settings.provider === spec?.analysis_target?.provider && settings.model === spec?.analysis_target?.model
  return (
    <>
      <AcademicSchedule spec={spec} />
      <fieldset className="space-y-2">
        <legend className="font-medium">{t("watchlists:radar.analysis", "Model analysis")}</legend>
        {canAnalyze ? (
          <>
            <label className="flex gap-2">
              <input type="checkbox" name="analysis" defaultChecked={Boolean(spec?.analysis_enabled && targetMatches)} />
              {t("watchlists:radar.consent", "Send eligible abstracts to {{provider}} ({{model}}) for analysis", { provider: settings.provider, model: settings.model })}
            </label>
            <label>{t("watchlists:radar.cards", "Daily card budget (maximum {{cap}})", { cap })}
              <input name="cards" type="number" required className={fieldStyle} min={0} max={cap}
                defaultValue={Math.min(cap, spec?.limits.cards_per_day ?? 20)} />
            </label>
          </>
        ) : <p>{t("watchlists:radar.unavailable", "Model analysis is unavailable on this server.")}</p>}
      </fieldset>
      <fieldset className="space-y-2">
        <legend className="font-medium">{t("watchlists:radar.briefing", "Daily in-app briefing")}</legend>
        <label className="block">{t("watchlists:radar.maxItems", "Papers per briefing (1–20)")}
          <input name="maxItems" type="number" required className={fieldStyle} min={1} max={20} defaultValue={spec?.delivery?.max_items ?? 10} />
        </label>
        <label className="block"><input type="checkbox" name="email" defaultChecked={spec?.delivery?.email} />{" "}
          {t("watchlists:radar.email", "Email the briefing to my account address")}</label>
        <label className="block"><input type="checkbox" name="chatbook" defaultChecked={spec?.delivery?.chatbook} />{" "}
          {t("watchlists:radar.chatbook", "Save a copy to my Chatbooks")}</label>
        <label className="block"><input type="checkbox" name="audio" defaultChecked={spec?.delivery?.audio} />{" "}
          {t("watchlists:radar.audio", "Send briefing text to the server’s configured speech provider for audio")}</label>
      </fieldset>
    </>
  )
}
