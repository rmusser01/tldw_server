import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { ConfigProvider } from "antd"
import { describe, expect, it, vi } from "vitest"

import { ChatModelSelectorDropdown } from "../ChatModelSelectorDropdown"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, fallback?: string) => fallback ?? key })
}))
vi.mock("react-router-dom", () => ({
  Link: ({ children, to, ...rest }: React.AnchorHTMLAttributes<HTMLAnchorElement> & { to: string }) => (
    <a href={to} {...rest}>{children}</a>
  )
}))
vi.mock("@/components/Common/ProviderIcon", () => ({ ProviderIcons: () => null }))

type Action = React.ComponentProps<typeof ChatModelSelectorDropdown>["footerAction"]

function Selector({ footerAction }: { footerAction?: Action }) {
  const [open, setOpen] = React.useState(true)
  return (
    <ConfigProvider theme={{ token: { motion: false } }}>
      <ChatModelSelectorDropdown
        apiModelLabel="Llama.cpp / Gemma"
        connectionStatusLabel="Healthy"
        modelDropdownOpen={open}
        modelDropdownMenuItems={[{ key: "next", label: "Next model" }]}
        resolvedProviderKey="llamacpp"
        selectedModel="llamacpp:Gemma"
        setModelDropdownOpen={setOpen}
        setModelSearchQuery={() => undefined}
        footerAction={footerAction}
      />
    </ConfigProvider>
  )
}

describe("Compare from the model picker", () => {
  it("offers Compare with another model at the foot of the picker", async () => {
    const onClick = vi.fn()
    render(<Selector footerAction={{ label: "Compare with another model…", onClick }} />)
    const action = await screen.findByRole("button", { name: "Compare with another model…" })
    fireEvent.click(action)
    expect(onClick).toHaveBeenCalledTimes(1)
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Llama.cpp / Gemma" })).toHaveAttribute("aria-expanded", "false")
    )
  })

  it("adds no footer action without the prop", async () => {
    render(<Selector />)
    await screen.findByText("Help me choose a model")
    expect(screen.queryByRole("button", { name: "Compare with another model…" })).toBeNull()
  })

  it("disables Compare with another model with its reason", async () => {
    const onClick = vi.fn()
    render(
      <Selector
        footerAction={{
          label: "Compare with another model…",
          onClick,
          disabled: true,
          reason: "A saved role-play chat can't send this. Start a new chat to use it."
        }}
      />
    )
    const action = await screen.findByRole("button", { name: "Compare with another model…" })
    expect(action).toBeDisabled()
    expect(action).toHaveAccessibleDescription("A saved role-play chat can't send this. Start a new chat to use it.")
    fireEvent.click(action)
    expect(onClick).not.toHaveBeenCalled()
  })
})
