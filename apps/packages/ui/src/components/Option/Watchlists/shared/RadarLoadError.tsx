import React from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import type { useResearchRadar } from "@/hooks/useResearchRadar"
import { radarError } from "./radar-labels"

/** Paper monitors are left out of the ordinary lists, so say when they could not be loaded. */
export function RadarLoadError({ query }: { query: ReturnType<typeof useResearchRadar> }) {
  const { t } = useTranslation("watchlists")
  return (
    <section className="space-y-2 rounded-lg border border-border bg-surface p-4">
      <p role="alert">{t("watchlists:radar.title", "Research Radar")}: {radarError(query.error, t)}</p>
      <Button loading={query.isFetching} onClick={() => void query.refetch()}>{t("watchlists:radar.reload", "Retry loading monitors")}</Button>
    </section>
  )
}
