import React from "react"
import { fireEvent, render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { ConnectionStatusIndicator } from "../ConnectionStatusIndicator"
import { ContextChips } from "../ContextChips"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string) => fallback ?? key
  })
}))

describe("Side panel composer typography", () => {
  it("uses shared captions for removable context chips", () => {
    const onRemove = vi.fn()
    const item = {
      id: "notes",
      label: "Project notes",
      onRemove,
      removeLabel: "Remove project notes"
    }
    render(<ContextChips items={[item]} />)

    expect(screen.getByText("Project notes").parentElement).toHaveClass("text-caption")
    fireEvent.click(screen.getByRole("button", { name: "Remove project notes" }))
    expect(onRemove).toHaveBeenCalledOnce()
  })

  it("gives the connection status and its action a shared caption size", () => {
    const onOpenSettings = vi.fn()
    render(
      <ConnectionStatusIndicator
        isConnectionReady={false}
        uxState="error_unreachable"
        onOpenSettings={onOpenSettings}
      />
    )

    const status = screen.getByText("Not connected").parentElement
    const settings = screen.getByRole("button", { name: "Open Settings" })
    expect(status).toHaveClass("text-caption")
    expect(status).toContainElement(settings)
    fireEvent.click(settings)
    expect(onOpenSettings).toHaveBeenCalledOnce()
  })
})
