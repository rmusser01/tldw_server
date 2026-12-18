import { useEffect, useState } from "react"
import type { TFunction } from "i18next"
import type { TldwTtsPricing } from "@/services/tldw/audio-providers"

export function getTtsPricingFreshness(pricing: TldwTtsPricing | undefined, now: number) {
  if (!pricing) return "unavailable"
  if (pricing.source !== "openrouter") return pricing.freshness
  if (pricing.freshness === "fresh" && pricing.fresh_until !== null && now < pricing.fresh_until) {
    return "fresh"
  }
  // An administrator can set the stale deadline earlier than the fresh one
  // to disable stale fallback without changing the fresh window.
  return pricing.stale_until !== null && now < pricing.stale_until ? "stale" : "unavailable"
}

export function getComparableTtsRate(pricing: TldwTtsPricing | undefined, now: number): number | null {
  const freshness = getTtsPricingFreshness(pricing, now)
  if (
    pricing?.status !== "comparable" || pricing.basis !== "input_character" ||
    pricing.rate === undefined || !pricing.per ||
    (freshness !== "fresh" && freshness !== "configured")
  ) return null
  // Rates are validated to 12 per-unit decimal places. Round to that precision
  // so equivalent denominators do not introduce a floating-point sort tie-break.
  return Number((Number(pricing.rate) / pricing.per).toFixed(12))
}

/** Re-render at cache deadlines and while the age label is visible. */
export function useTtsPricingClock(quotes: Iterable<TldwTtsPricing | undefined>) {
  const [now, setNow] = useState(() => Date.now() / 1000)
  let wakeAt = Infinity
  for (const quote of quotes) {
    if (!quote) continue
    const freshness = getTtsPricingFreshness(quote, now)
    if (freshness === "fresh" && quote.fresh_until !== null) {
      wakeAt = Math.min(wakeAt, quote.fresh_until)
    } else if (freshness === "stale" && quote.stale_until !== null) {
      wakeAt = Math.min(wakeAt, quote.stale_until)
      if (quote.fetched_at !== null) {
        const minutes = Math.max(0, Math.floor((now - quote.fetched_at) / 60))
        wakeAt = Math.min(wakeAt, quote.fetched_at + (minutes + 1) * 60)
      }
    }
  }
  useEffect(() => {
    if (!Number.isFinite(wakeAt)) return
    const delay = Math.min(2_147_483_647, Math.max(1, Math.ceil(wakeAt * 1000 - Date.now())))
    const timer = setTimeout(() => setNow(Date.now() / 1000), delay)
    return () => clearTimeout(timer)
  }, [now, wakeAt])
  return now
}

export function formatTtsPriceAmount(amount: number, locale?: string, maximumFractionDigits = 12) {
  return new Intl.NumberFormat(locale, {
    style: "currency", currency: "USD", currencyDisplay: "code",
    minimumFractionDigits: 0, maximumFractionDigits
  }).format(amount)
}

export function describeTtsPrice(
  pricing: TldwTtsPricing | undefined, now: number, t: TFunction, locale?: string
) {
  const state = getTtsPricingFreshness(pricing, now)
  if (!pricing || state === "unavailable") {
    return {
      rate: t("playground:tts.pricing.unknown", "Price unknown"),
      source: t("playground:tts.pricing.unavailable", "Unavailable"),
      freshness: undefined
    }
  }

  let rate = t("playground:tts.pricing.unknown", "Price unknown")
  if (pricing.rate !== undefined && pricing.per) {
    const unitRate = Number(pricing.rate)
    const quantity = new Intl.NumberFormat(locale).format(pricing.per)
    const amount = formatTtsPriceAmount(unitRate, locale)
    if (pricing.basis === "input_character") {
      const unit = formatTtsPriceAmount(Number((unitRate / pricing.per).toFixed(12)) * 1000, locale, 9)
      rate = t("playground:tts.pricing.characters", "{{amount}} per {{quantity}} characters", {
        amount: unit, quantity: new Intl.NumberFormat(locale).format(1000)
      })
    } else if (pricing.basis === "audio_second") {
      rate = pricing.per === 1
        ? t("playground:tts.pricing.audioSecond", "{{amount}} per audio second", { amount })
        : t("playground:tts.pricing.audioSeconds", "{{amount}} per {{quantity}} audio seconds", { amount, quantity })
    } else {
      rate = pricing.per === 1
        ? t("playground:tts.pricing.inputToken", "{{amount}} per input token", { amount })
        : t("playground:tts.pricing.inputTokens", "{{amount}} per {{quantity}} input tokens", { amount, quantity })
    }
    if (unitRate === 0) {
      rate = t("playground:tts.pricing.zero", "Published zero rate: {{rate}}", { rate })
    }
  } else if (pricing.status === "incomparable") {
    rate = t("playground:tts.pricing.additionalCharge", "Not comparable: additional or conditional charges")
  } else if (pricing.reason === "ambiguous_unit") {
    rate = t("playground:tts.pricing.unconfirmed", "Price unknown: billing unit unconfirmed")
  }

  const source = pricing.source === "configuration"
    ? t("playground:tts.pricing.admin", "Administrator configuration")
    : t("playground:tts.pricing.openrouter", "OpenRouter published top-provider rate")
  if (state === "stale" && pricing.fetched_at !== null) {
    const minutes = Math.max(0, Math.floor((now - pricing.fetched_at) / 60))
    return {
      rate, source,
      freshness: t("playground:tts.pricing.staleAge", "Stale · {{age}} min old", {
        age: new Intl.NumberFormat(locale).format(minutes)
      })
    }
  }
  return {
    rate, source,
    freshness: state === "configured"
      ? t("playground:tts.pricing.configured", "Configured")
      : t("playground:tts.pricing.fresh", "Fresh")
  }
}
