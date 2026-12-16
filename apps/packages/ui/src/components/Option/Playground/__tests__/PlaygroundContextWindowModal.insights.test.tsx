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

const renderModal = (overrides: Parameters<typeof props>[0] = {}) =>
  render(<PlaygroundContextWindowModal {...props(overrides)} />)

describe("Context window", () => {
  it("names the token limit and explains how to restore the model default", () => {
    renderModal()
    expect(screen.getByRole("dialog")).toHaveAccessibleName("Context window size")
    const field = screen.getByRole("spinbutton", { name: "Context window size" })
    expect(field).toHaveAccessibleDescription("Set the token limit for this chat. Leave it blank to use the model default.")
    expect(field).toHaveAttribute("placeholder", "e.g. 4096")
  })

  it("names the insights dialog after the chat", () => {
    renderModal({ contextWindowModalOpen: false, sessionInsightsOpen: true })
    expect(screen.getByRole("dialog")).toHaveAccessibleName("Chat insights")
  })

  it("opens Chat insights from the context window", () => {
    const onOpenSessionInsights = vi.fn()
    renderModal({ onOpenSessionInsights })
    fireEvent.click(screen.getByRole("button", { name: "Chat insights" }))
    expect(onOpenSessionInsights).toHaveBeenCalledOnce()
  })

  it("offers no Chat insights button without the handler", () => {
    renderModal()
    expect(screen.queryByRole("button", { name: "Chat insights" })).toBeNull()
  })
})
