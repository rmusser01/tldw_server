import { describe, expect, it } from "vitest"
import type { TldwTtsPricing } from "@/services/tldw/audio-providers"
import { getComparableTtsRate, getTtsPricingFreshness } from "../tts-pricing"

const live = {
  currency: "USD", basis: "input_character", rate: "0.000016", per: 1,
  status: "comparable", source: "openrouter", freshness: "fresh",
  fetched_at: 100, fresh_until: 160, stale_until: 220
} satisfies TldwTtsPricing

describe("speech rate comparison", () => {
  it("normalizes rates for comparison consistently across denominators", () => {
    expect(getComparableTtsRate(live, 150)).toBe(0.000016)
    expect(getComparableTtsRate({ ...live, rate: "0.016", per: 1000 }, 150)).toBe(0.000016)
    expect(getComparableTtsRate({ ...live, rate: "16", per: 1_000_000 }, 150)).toBe(0.000016)
  })

  it("keeps published zero and the smallest positive tariff distinct", () => {
    expect(getComparableTtsRate({ ...live, rate: "0" }, 150)).toBe(0)
    expect(getComparableTtsRate({ ...live, rate: "0.000000000001" }, 150)).toBe(1e-12)
    expect(getComparableTtsRate(undefined, 150)).toBeNull()
  })

  it("retires quotes at the cache deadlines even before a refetch", () => {
    expect(getTtsPricingFreshness(live, 159)).toBe("fresh")
    expect(getTtsPricingFreshness(live, 160)).toBe("stale")
    expect(getComparableTtsRate(live, 160)).toBeNull()
    expect(getTtsPricingFreshness(live, 220)).toBe("unavailable")
  })

  it("does not upgrade a server-marked stale quote on a slower clock", () => {
    expect(getTtsPricingFreshness({ ...live, freshness: "stale" }, 120)).toBe("stale")
    expect(getComparableTtsRate({ ...live, freshness: "stale" }, 120)).toBeNull()
  })

  it("preserves the full fresh window when the server disables stale fallback", () => {
    const noStale = { ...live, stale_until: live.fetched_at }
    expect(getTtsPricingFreshness(noStale, 150)).toBe("fresh")
    expect(getTtsPricingFreshness(noStale, 160)).toBe("unavailable")
  })
})
