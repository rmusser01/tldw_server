import React from "react"
import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { TokenProgressBar } from "../TokenProgressBar"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback?: string) => fallback || _key })
}))
// Renders the tooltip's text so the lines can be read.
vi.mock("antd", () => ({
  Tooltip: ({ title, children }: { title: React.ReactNode; children: React.ReactNode }) => (
    <>
      {children}
      <div data-testid="meter-tooltip">{title}</div>
    </>
  )
}))

const renderMeter = (costLine?: string | null) =>
  render(
    <TokenProgressBar conversationTokens={1200} draftTokens={80} maxTokens={4096} compact onClick={vi.fn()} costLine={costLine} />
  )

describe("TokenProgressBar cost line", () => {
  it("adds the cost to the token meter's tooltip when given", () => {
    renderMeter("Cost: $0.01")
    const lines = screen.getByTestId("meter-tooltip").textContent?.split("\n") ?? []
    expect(lines.at(-1)).toBe("Cost: $0.01")
  })

  it("shows no cost line without one", () => {
    renderMeter(null)
    expect(screen.getByTestId("meter-tooltip").textContent).not.toMatch(/Cost/)
  })
})
