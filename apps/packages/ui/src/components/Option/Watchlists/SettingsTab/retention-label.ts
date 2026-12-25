import type { TFunction } from "i18next"

const UNITS = [["day", 86_400], ["hour", 3_600], ["minute", 60], ["second", 1]] as const

/** How long reports are kept. The server stores "no limit" as 0 or nothing. */
export const formatRetention = (seconds: number | null | undefined, t: TFunction): string => {
  if (!seconds || seconds < 0) return t("watchlists:settings.ttl.keepForever", "Until you delete them")
  const [unit, size] = UNITS.find(([, length]) => seconds >= length) ?? UNITS[3]
  return new Intl.NumberFormat(undefined, { style: "unit", unit, unitDisplay: "long", maximumFractionDigits: 1 })
    .format(seconds / size)
}
