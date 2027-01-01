import { fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_key: string, fallback: string) => fallback })
}))

import { ToolsStyleRow } from "../ToolsStyleRow"
import type { ChatStyle } from "@/hooks/playground/useChatStyle"

const style = (overrides: Partial<ChatStyle> = {}): ChatStyle => ({
  preset: null,
  isSet: false,
  valueLine: "Model default · temperature 0.7 · top-p 1",
  ready: true,
  choose: vi.fn(),
  reset: vi.fn(),
  ...overrides
})

describe("ToolsStyleRow", () => {
  it("presses no preset and reads Model default in a new chat", () => {
    render(<ToolsStyleRow style={style()} />)
    const group = screen.getByRole("group", { name: "Style" })
    for (const name of ["Creative", "Balanced", "Precise"])
      expect(within(group).getByRole("button", { name })).toHaveAttribute("aria-pressed", "false")
    expect(screen.getByText("Model default · temperature 0.7 · top-p 1")).toBeInTheDocument()
  })

  it("presses Balanced and sets its values when it is picked", () => {
    const choose = vi.fn()
    const { rerender } = render(<ToolsStyleRow style={style({ choose })} />)
    fireEvent.click(screen.getByRole("button", { name: "Balanced" }))
    expect(choose).toHaveBeenCalledWith("balanced")
    rerender(<ToolsStyleRow style={style({ choose, preset: "balanced", isSet: true, valueLine: "Temperature 0.7 · top-p 0.9" })} />)
    expect(screen.getByRole("button", { name: "Balanced" })).toHaveAttribute("aria-pressed", "true")
  })

  it("disables the presets until the chat's settings load", () => {
    render(<ToolsStyleRow style={style({ ready: false })} />)
    for (const name of ["Creative", "Balanced", "Precise"])
      expect(screen.getByRole("button", { name })).toBeDisabled()
  })
})
