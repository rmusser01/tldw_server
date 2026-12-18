// @vitest-environment jsdom

import { act, render, screen, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { TldwTtsPricing, TldwTtsProvidersInfo } from "@/services/tldw/audio-providers"
import { TtsPriceComparison } from "../TtsPriceComparison"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    i18n: { resolvedLanguage: "en" },
    t: (key: string, fallback = key, values: Record<string, string> = {}) =>
      fallback.replace(/{{(\w+)}}/g, (_, property) => values[property] ?? "")
  })
}))

const configured = {
  currency: "USD", basis: "input_character", rate: "16", per: 1_000_000,
  status: "comparable", source: "configuration", freshness: "configured",
  fetched_at: null, fresh_until: null, stale_until: null
} satisfies TldwTtsPricing

const live = {
  ...configured, source: "openrouter", freshness: "fresh",
  fetched_at: 100, fresh_until: 160, stale_until: 220
} satisfies TldwTtsPricing

const row = (model: string) =>
  screen.getByRole("rowheader", { name: new RegExp(model) }).closest("tr")!

describe("TtsPriceComparison", () => {
  afterEach(() => vi.useRealTimers())

  it("ranks only fresh comparable rates and identifies unknown, zero, and different units", () => {
    vi.useFakeTimers().setSystemTime(170_000)
    const catalog: TldwTtsProvidersInfo = {
      supports_explicit_backend: true, voices: {}, providers: {
        "gateway:studio": {
          display_name: "Studio gateway",
          models: ["Vendor/Unknown", "Vendor/Tiny", "Vendor/Zero", "Vendor/Second", "Vendor/Regular"],
          model_capabilities: {
            "Vendor/Tiny": { pricing: { ...configured, rate: "0.000001" } },
            "Vendor/Zero": { pricing: { ...configured, rate: "0" } },
            "Vendor/Second": { pricing: {
              ...configured, basis: "audio_second", rate: "0.04", per: 1, status: "incomparable"
            } },
            "Vendor/Regular": { pricing: configured },
            "Vendor/Denied": { pricing: configured }
          }
        },
        openrouter: {
          models: ["Vendor/Older"],
          model_capabilities: { "Vendor/Older": { pricing: { ...live, rate: "0" } } }
        },
        openai: { models: ["legacy"] }
      }
    }

    render(<TtsPriceComparison catalog={catalog} text="A😀" />)

    const table = screen.getByRole("table", { name: "Speech pricing comparison" })
    const headers = within(table).getAllByRole("rowheader")
    expect(headers[0]).toHaveTextContent("Vendor/Zero")
    expect(headers[1]).toHaveTextContent("Vendor/Tiny")
    expect(headers[2]).toHaveTextContent("Vendor/Regular")
    expect(row("Vendor/Regular")).toHaveTextContent("gateway:studio")
    expect(row("Vendor/Zero")).toHaveTextContent("Published zero rate")
    expect(row("Vendor/Tiny")).toHaveTextContent("USD 0.000000001 per 1,000 characters")
    expect(row("Vendor/Regular")).toHaveTextContent("USD 0.016 per 1,000 characters")
    expect(row("Vendor/Regular")).toHaveTextContent("USD 0.000032")
    expect(row("Vendor/Second")).toHaveTextContent("USD 0.04 per audio second")
    expect(row("Vendor/Unknown")).toHaveTextContent("Price unknown")
    expect(row("Vendor/Unknown")).not.toHaveTextContent(/USD|free/i)
    expect(row("Vendor/Older")).toHaveTextContent("Stale")
    expect(row("Vendor/Older")).toHaveTextContent("OpenRouter published top-provider rate")
    expect(within(table).queryByText(/Vendor\/Denied|legacy/)).not.toBeInTheDocument()
  })

  it("ages a previously fresh rate while the comparison is open without refetching", () => {
    vi.useFakeTimers().setSystemTime(159_000)
    render(<TtsPriceComparison text="A" catalog={{
      supports_explicit_backend: true, voices: {},
      providers: { openrouter: { models: ["Model"], model_capabilities: { Model: { pricing: live } } } }
    }} />)

    expect(row("Model")).toHaveTextContent("Fresh")
    act(() => vi.advanceTimersByTime(1_000))
    expect(row("Model")).toHaveTextContent("Stale")
    expect(row("Model")).toHaveTextContent("1 min old")
    act(() => vi.advanceTimersByTime(60_000))
    expect(row("Model")).toHaveTextContent("Price unknown")
    expect(row("Model")).not.toHaveTextContent(/USD|OpenRouter published top-provider rate/)
  })
})
