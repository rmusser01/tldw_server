// @vitest-environment jsdom

import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { FILTER_PRESETS, FilterBuilder } from "../FilterBuilder"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string },
      maybeOptions?: Record<string, unknown>
    ) => {
      if (typeof fallbackOrOptions === "string") {
        if (!maybeOptions) return fallbackOrOptions
        return fallbackOrOptions.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
          const value = maybeOptions[token]
          return value == null ? "" : String(value)
        })
      }
      if (fallbackOrOptions && typeof fallbackOrOptions === "object") {
        const maybeDefault = fallbackOrOptions.defaultValue
        if (typeof maybeDefault === "string") return maybeDefault
      }
      return key
    }
  })
}))

describe("FilterBuilder preview panel", () => {
  beforeEach(() => {
    if (!window.matchMedia) {
      Object.defineProperty(window, "matchMedia", {
        writable: true,
        value: vi.fn().mockImplementation((query: string) => ({
          matches: false,
          media: query,
          onchange: null,
          addListener: vi.fn(),
          removeListener: vi.fn(),
          addEventListener: vi.fn(),
          removeEventListener: vi.fn(),
          dispatchEvent: vi.fn()
        }))
      })
    }
  })

  it("renders loading and unavailable fallback states", () => {
    const { rerender } = render(
      <FilterBuilder
        value={[]}
        onChange={vi.fn()}
        preview={{ loading: true }}
      />
    )

    expect(screen.getByTestId("filter-preview-panel")).toBeInTheDocument()
    expect(screen.getByText("Loading sample candidates...")).toBeInTheDocument()

    rerender(
      <FilterBuilder
        value={[]}
        onChange={vi.fn()}
        preview={{ unavailableReason: "Save this monitor first." }}
      />
    )

    expect(screen.getByText("Save this monitor first.")).toBeInTheDocument()
  })

  it("renders empty preview outcome state when no sample candidates are available", () => {
    render(
      <FilterBuilder
        value={[]}
        onChange={vi.fn()}
        preview={{
          outcome: {
            items: [],
            total: 0,
            ingestable: 0,
            filtered: 0
          }
        }}
      />
    )

    expect(screen.getByText("Found 0 articles (0 skipped) out of 0 sample items.")).toBeInTheDocument()
    expect(screen.getByText("No sample candidates available.")).toBeInTheDocument()
  })

  it("shows per-rule summaries and regex validation hints", () => {
    render(
      <FilterBuilder
        value={[
          {
            type: "regex",
            action: "exclude",
            value: { pattern: "(", field: "title", flags: "i" },
            is_active: true
          }
        ]}
        onChange={vi.fn()}
      />
    )

    expect(screen.getByTestId("filter-rule-summary-0")).toHaveTextContent("exclude")
    expect(screen.getByTestId("filter-regex-error-0")).toHaveTextContent("Regex pattern is invalid")
    expect(screen.getByText("Examples: sponsored|promo, (?i)breaking, \\bAI\\b")).toBeInTheDocument()
  })

  it("exposes preview impact action when preview data is available", () => {
    render(
      <FilterBuilder
        value={[]}
        onChange={vi.fn()}
        preview={{
          outcome: {
            items: [],
            total: 0,
            ingestable: 0,
            filtered: 0
          }
        }}
      />
    )

    const previewButton = screen.getByTestId("filter-preview-impact-button")
    expect(previewButton).toBeInTheDocument()
    fireEvent.click(previewButton)
    expect(screen.getByTestId("filter-preview-panel")).toBeInTheDocument()
  })

  it("uses valid JavaScript regex patterns without inline (?i) in all presets", () => {
    for (const preset of FILTER_PRESETS) {
      for (const filter of preset.filters) {
        if (filter.type === "regex") {
          const pattern = String((filter.value as Record<string, unknown>).pattern || "")
          const flags = String((filter.value as Record<string, unknown>).flags || "i")
          expect(pattern).not.toContain("(?i)")
          expect(() => new RegExp(pattern, flags)).not.toThrow()
        }
      }
    }
  })

  it("exposes tri-state include-only gating segmented control and live sample tester on unsaved monitors", () => {
    const onRequireIncludeChange = vi.fn()
    render(
      <FilterBuilder
        value={[
          {
            type: "regex",
            action: "exclude",
            value: { pattern: "sponsored|promo", field: "title", flags: "i" },
            is_active: true
          }
        ]}
        onChange={vi.fn()}
        requireInclude={null}
        inheritedRequireInclude={true}
        onRequireIncludeChange={onRequireIncludeChange}
      />
    )

    expect(screen.getByTestId("filter-require-include-section")).toBeInTheDocument()
    expect(screen.getByTestId("filter-require-include-inherit")).toHaveTextContent(
      "Inherit (currently: On)"
    )
    fireEvent.click(screen.getByTestId("filter-require-include-off"))
    expect(onRequireIncludeChange).toHaveBeenCalledWith(false)
    fireEvent.click(screen.getByTestId("filter-require-include-on"))
    expect(onRequireIncludeChange).toHaveBeenCalledWith(true)

    const sampleInput = screen.getByTestId("filter-sample-title-input")
    fireEvent.change(sampleInput, { target: { value: "Sponsored post: Best deals" } })
    expect(screen.getByTestId("filter-sample-result")).toHaveTextContent("Filtered")

    fireEvent.change(sampleInput, { target: { value: "Quarterly security report" } })
    expect(screen.getByTestId("filter-sample-result")).toHaveTextContent("Ingest")
  })

  it("supports testing author and date_range filters in the sample tester", () => {
    render(
      <FilterBuilder
        value={[
          {
            type: "author",
            action: "exclude",
            value: { names: ["Bot Account"], match: "any" },
            is_active: true
          },
          {
            type: "date_range",
            action: "include",
            value: { since: "2026-01-01", until: "2026-12-31" },
            is_active: true
          }
        ]}
        onChange={vi.fn()}
        requireInclude={true}
      />
    )

    fireEvent.change(screen.getByTestId("filter-sample-author-input"), {
      target: { value: "Bot Account" }
    })
    expect(screen.getByTestId("filter-sample-result")).toHaveTextContent("Filtered")

    fireEvent.change(screen.getByTestId("filter-sample-author-input"), {
      target: { value: "Jane Doe" }
    })
    fireEvent.change(screen.getByTestId("filter-sample-date-input"), {
      target: { value: "2026-06-15" }
    })
    expect(screen.getByTestId("filter-sample-result")).toHaveTextContent("Ingest")
  })

  it("shows uncertainty instead of a false exclusion for an inherited include policy", () => {
    render(
      <FilterBuilder
        value={[{ type: "keyword", action: "include", value: { keywords: ["science"] } }]}
        onChange={vi.fn()}
        requireInclude={null}
      />
    )
    fireEvent.change(screen.getByTestId("filter-sample-title-input"), { target: { value: "Local news" } })
    expect(screen.getByTestId("filter-sample-result")).toHaveTextContent("Depends on inherited policy")
  })
})
