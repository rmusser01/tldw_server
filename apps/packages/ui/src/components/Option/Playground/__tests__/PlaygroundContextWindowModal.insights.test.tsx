import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { PlaygroundContextWindowModal } from "../PlaygroundContextWindowModal"

vi.mock("../SessionInsightsPanel", () => ({ SessionInsightsPanel: () => null }))

const t = (_key: string, fallback?: string) => fallback ?? _key

const props = (overrides: Partial<React.ComponentProps<typeof PlaygroundContextWindowModal>> = {}) => ({
  contextWindowModalOpen: true,
  onCloseContextWindow: vi.fn(),
  onSaveContextWindow: vi.fn(),
  onResetContextWindow: vi.fn(),
  contextWindowDraftValue: undefined,
  onContextWindowDraftChange: vi.fn(),
  resolvedMaxContext: 8192,
  requestedContextWindowOverride: undefined,
  modelContextLength: 8192,
  isContextWindowOverrideActive: false,
  isContextWindowOverrideClamped: false,
  nonMessageContextPercent: null,
  showNonMessageContextWarning: false,
  tokenBudgetRiskLabel: "Low",
  tokenBudgetRisk: { overflowTokens: 0 },
  contextFootprintRows: [],
  formatContextWindowValue: (value: number | undefined) => String(value ?? ""),
  onClearPromptContext: vi.fn(),
  onClearPinnedSourceContext: vi.fn(),
  onClearHistoryContext: vi.fn(),
  onCreateSummaryCheckpoint: vi.fn(),
  onReviewCharacterContext: vi.fn(),
  onTrimLargestContextContributor: vi.fn(),
  sessionInsightsOpen: false,
  onCloseSessionInsights: vi.fn(),
  sessionInsights: null,
  t,
  ...overrides
})

describe("Context window", () => {
  it("opens Session insights from the context window", () => {
    const onOpenSessionInsights = vi.fn()
    render(<PlaygroundContextWindowModal {...props({ onOpenSessionInsights })} />)
    fireEvent.click(screen.getByRole("button", { name: "Session insights" }))
    expect(onOpenSessionInsights).toHaveBeenCalledOnce()
  })

  it("offers no Session insights button without the handler", () => {
    render(<PlaygroundContextWindowModal {...props()} />)
    expect(screen.queryByRole("button", { name: "Session insights" })).toBeNull()
  })
})
