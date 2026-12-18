import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { ConfigProvider } from "antd"
import { describe, expect, it, vi } from "vitest"

import { CompareToggle } from "../CompareToggle"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string | Record<string, unknown>, vars?: Record<string, unknown>) => {
      const text = typeof fallback === "string" ? fallback : String(fallback?.defaultValue ?? _key)
      const values = typeof fallback === "object" ? fallback : vars
      return text.replace(/\{\{(\w+)\}\}/g, (_m, name: string) => String(values?.[name]))
    }
  })
}))
vi.mock("@/components/Common/ProviderIcon", () => ({ ProviderIcons: () => null }))

const props = (overrides: Partial<React.ComponentProps<typeof CompareToggle>> = {}) => ({
  featureEnabled: true,
  active: true,
  onToggle: vi.fn(),
  selectedModels: ["a", "b"],
  availableModels: [{ model: "a" }, { model: "b" }, { model: "c" }],
  maxModels: 3,
  onAddModel: vi.fn(),
  onRemoveModel: vi.fn(),
  ...overrides
})

const tree = (overrides: Partial<React.ComponentProps<typeof CompareToggle>> = {}) => (
  <ConfigProvider theme={{ token: { motion: false } }}>
    <CompareToggle {...props(overrides)} />
  </ConfigProvider>
)

const renderToggle = (overrides: Partial<React.ComponentProps<typeof CompareToggle>> = {}) => render(tree(overrides))

const addModelsShown = () => {
  const popover = document.querySelector(".ant-popover")
  return Boolean(popover && !popover.classList.contains("ant-popover-hidden"))
}

describe("CompareToggle compact and auto-open", () => {
  it("shows a compact Compare pill that opens Add models", async () => {
    renderToggle({ compact: true })
    const buttons = screen.getAllByRole("button")
    expect(buttons).toHaveLength(1)
    expect(buttons[0]).toHaveAccessibleName("2 models")
    fireEvent.click(buttons[0])
    expect(await screen.findByText("Selected models")).toBeInTheDocument()
  })

  it("opens Add models when started from the picker", async () => {
    renderToggle({ openAddModelsRequest: 1 })
    expect(await screen.findByText("Selected models")).toBeInTheDocument()
  })

  it("opens Add models again when asked while Compare is on", async () => {
    const onOpenSettings = vi.fn()
    const view = renderToggle({ compact: true, openAddModelsRequest: 1, onOpenSettings })
    fireEvent.click(await screen.findByRole("button", { name: "More settings" }))
    await waitFor(() => expect(addModelsShown()).toBe(false))
    view.rerender(tree({ compact: true, openAddModelsRequest: 2, onOpenSettings }))
    await waitFor(() => expect(addModelsShown()).toBe(true))
  })

  it("keeps today's controls without the new props", () => {
    renderToggle()
    expect(screen.getByRole("button", { name: /Compare/ })).toHaveAttribute("aria-pressed", "true")
    expect(screen.queryByText("Selected models")).toBeNull()
  })
})
