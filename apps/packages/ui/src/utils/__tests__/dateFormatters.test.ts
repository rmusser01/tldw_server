import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { TFunction } from "i18next"
import { formatRelativeTime } from "../dateFormatters"

const t = ((_key: string, fallback?: string | { defaultValue?: string }) =>
  typeof fallback === "string" ? fallback : fallback?.defaultValue ?? "") as unknown as TFunction

const at = (offsetMs: number) => new Date(Date.now() + offsetMs).toISOString()
const MINUTE = 60_000
const HOUR = 60 * MINUTE
const DAY = 24 * HOUR

describe("formatRelativeTime", () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date("2026-11-28T12:00:00Z"))
  })
  afterEach(() => vi.useRealTimers())

  it("describes past times", () => {
    expect(formatRelativeTime(at(-10_000), t)).toBe("Just now")
    expect(formatRelativeTime(at(-5 * MINUTE), t)).toBe("5 minutes ago")
    expect(formatRelativeTime(at(-HOUR), t)).toBe("1 hour ago")
  })

  it("describes future times instead of calling them just now", () => {
    expect(formatRelativeTime(at(45 * MINUTE), t)).toBe("in 45 minutes")
    expect(formatRelativeTime(at(HOUR), t)).toBe("in 1 hour")
    expect(formatRelativeTime(at(3 * DAY), t)).toBe("in 3 days")
  })

  it("describes future times compactly", () => {
    expect(formatRelativeTime(at(45 * MINUTE), t, { compact: true })).toBe("in 45m")
    expect(formatRelativeTime(at(2 * HOUR), t, { compact: true })).toBe("in 2h")
    expect(formatRelativeTime(at(2 * DAY), t, { compact: true })).toBe("in 2d")
  })

  it("tolerates small clock differences between client and server", () => {
    expect(formatRelativeTime(at(40_000), t)).toBe("Just now")
  })
})

describe("formatRelativeTime with a page's own namespace", () => {
  it("reads the shared relative-time copy from common, in the reader's language", async () => {
    const { createInstance } = await import("i18next")
    const { default: ICUWithInterpolation } = await import("@/i18n/icu-format")
    const { default: commonDe } = await import("@/assets/locale/de/common.json")
    const i18n = createInstance()
    await i18n.use(ICUWithInterpolation).init({
      lng: "de",
      fallbackLng: false,
      resources: { de: { common: commonDe, watchlists: {} } },
      interpolation: { escapeValue: false }
    })
    // useTranslation(["watchlists", "common"]) binds unprefixed keys to the first namespace.
    const pageT = i18n.getFixedT("de", "watchlists")
    const now = Date.now()

    expect(formatRelativeTime(new Date(now - 5 * MINUTE).toISOString(), pageT)).toBe("vor 5 Minuten")
    expect(formatRelativeTime(new Date(now - DAY - MINUTE).toISOString(), pageT)).toBe("vor 1 Tag")
  })
})
