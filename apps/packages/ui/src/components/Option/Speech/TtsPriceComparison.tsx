import { useId, useMemo, useState } from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import type { TldwTtsProvidersInfo } from "@/services/tldw/audio-providers"
import { isTtsGatewayBackend } from "@/services/tldw/tts-catalog-voices"
import { describeTtsPrice, formatTtsPriceAmount, getComparableTtsRate, useTtsPricingClock } from "@/utils/tts-pricing"

const ROWS_PER_PAGE = 10
const byId = (left: string, right: string) => left < right ? -1 : left > right ? 1 : 0

export function TtsPriceComparison({
  catalog, text, refresh, refreshing
}: {
  catalog: TldwTtsProvidersInfo | null | undefined
  text: string
  refresh?: () => void
  refreshing?: boolean
}) {
  const { t, i18n } = useTranslation("playground")
  const locale = i18n?.resolvedLanguage
  const headingId = useId()
  const [visibleCount, setVisibleCount] = useState(ROWS_PER_PAGE)
  const models = useMemo(() => catalog?.supports_explicit_backend === true
    ? Object.entries(catalog.providers).flatMap(([backend, provider]) =>
        isTtsGatewayBackend(backend)
          ? (provider.models ?? []).map((model) => ({
              backend, model, name: provider.display_name || backend,
              pricing: provider.model_capabilities?.[model]?.pricing
            }))
          : [])
    : [], [catalog])
  const now = useTtsPricingClock(models.map((model) => model.pricing))
  const characterCount = useMemo(() => Array.from(text).length, [text])

  if (!models.length) return null
  const ranked = models.map((model) => ({ ...model, rate: getComparableTtsRate(model.pricing, now) }))
    .sort((left, right) => {
      if (left.rate === null && right.rate !== null) return 1
      if (left.rate !== null && right.rate === null) return -1
      return (left.rate ?? 0) - (right.rate ?? 0) ||
        byId(left.backend, right.backend) || byId(left.model, right.model)
    })

  return (
    <div className="mt-3 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id={headingId} className="text-sm font-semibold text-text">
          {t("playground:tts.pricing.heading", "Speech pricing comparison")}
        </h3>
        {refresh && (
          <Button size="small" disabled={refreshing} loading={refreshing} onClick={refresh}>
            {t("playground:tts.pricing.refresh", "Refresh speech catalog")}
          </Button>
        )}
      </div>
      <p className="text-xs text-text-subtle">
        {t("playground:tts.pricing.explainer", "Current character rates are sorted lowest first. Estimates cover one attempt; routing, fallback, and provider billing can change the actual cost.")}
      </p>
      <div className="overflow-x-auto rounded-md border border-border">
        <table aria-labelledby={headingId} className="w-full text-sm text-text">
          <thead className="border-b border-border text-text-muted">
            <tr>
              <th scope="col" className="px-3 py-2 text-start">
                {t("playground:tts.pricing.model", "Backend / model")}
              </th>
              <th scope="col" className="px-3 py-2 text-start">
                {t("playground:tts.pricing.rate", "Published rate")}
              </th>
              {characterCount > 0 && (
                <th scope="col" className="px-3 py-2 text-start">
                  {t("playground:tts.pricing.estimate", "Single-attempt estimate")}
                </th>
              )}
              <th scope="col" className="px-3 py-2 text-start">
                {t("playground:tts.pricing.source", "Source and freshness")}
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {ranked.slice(0, visibleCount).map(({ backend, model, name, pricing, rate }) => {
              const details = describeTtsPrice(pricing, now, t, locale)
              return (
                <tr key={JSON.stringify([backend, model])}>
                  <th scope="row" className="px-3 py-2 text-start align-top font-medium">
                    <bdi className="block break-all">{name}</bdi>
                    {name !== backend && <bdi className="block break-all text-xs text-text-subtle">{backend}</bdi>}
                    <bdi className="block break-all text-xs text-text-subtle">{model}</bdi>
                  </th>
                  <td className="px-3 py-2 align-top tabular-nums">{details.rate}</td>
                  {characterCount > 0 && (
                    <td className="px-3 py-2 align-top tabular-nums">
                      {rate === null
                        ? t("playground:tts.pricing.noEstimate", "Not estimated")
                        : formatTtsPriceAmount(rate * characterCount, locale)}
                    </td>
                  )}
                  <td className="px-3 py-2 align-top text-xs text-text-subtle">
                    {details.source}
                    {details.freshness && <div>{details.freshness}</div>}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      {ranked.length > visibleCount && (
        <Button size="small" onClick={() => setVisibleCount((count) => count + ROWS_PER_PAGE)}>
          {t("playground:tts.pricing.showMore", "Show more rates")}
        </Button>
      )}
    </div>
  )
}
