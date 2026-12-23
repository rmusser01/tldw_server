// @vitest-environment jsdom
import { useState } from "react"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"

import { PlaygroundSendControl } from "../PlaygroundSendControl"

const t = (_key: string, fallback?: string) => fallback ?? _key

const baseProps = {
  isProMode: false,
  isMobileViewport: true,
  isSending: false,
  isConnectionReady: true,
  sendWhenEnter: true,
  onSendWhenEnterChange: vi.fn(),
  sendLabel: "Send",
  compareNeedsMoreModels: false,
  onStopStreaming: vi.fn(),
  onStopListening: vi.fn(),
  onSubmitForm: vi.fn(),
  sendMenuOpen: false,
  onSendMenuChange: vi.fn(),
  t
}

describe("PlaygroundSendControl accessibility", () => {
  it("keeps the ready send action distinct from its adjacent delivery-options trigger", () => {
    render(<PlaygroundSendControl {...baseProps} />)

    expect(
      screen.getByRole("button", { name: "Send message" })
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Open message delivery options" })
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Open send options" })
    ).not.toBeInTheDocument()
    expect(screen.queryAllByRole("button", { name: /send/i })).toHaveLength(1)
  })

  it("activates the Enter setting with Space and returns focus to the delivery trigger", async () => {
    const user = userEvent.setup()
    const onSubmitForm = vi.fn()
    const onSendWhenEnterChange = vi.fn()
    function SendControl() {
      const [open, setOpen] = useState(false)
      const [sendWhenEnter, setSendWhenEnter] = useState(true)

      return (
        <PlaygroundSendControl
          {...baseProps}
          onSubmitForm={onSubmitForm}
          sendMenuOpen={open}
          onSendMenuChange={setOpen}
          sendWhenEnter={sendWhenEnter}
          onSendWhenEnterChange={(checked) => {
            onSendWhenEnterChange(checked)
            setSendWhenEnter(checked)
          }}
        />
      )
    }
    render(<SendControl />)

    const name = "Open message delivery options"
    const trigger = screen.getByRole("button", { name })
    trigger.focus()
    await user.keyboard("{Enter}")

    const menu = await screen.findByRole("menu", { name })
    const setting = within(menu).getByRole("menuitemcheckbox", { checked: true })
    expect(trigger).toHaveAttribute("aria-controls", menu.id)
    await waitFor(() => expect(setting).toHaveFocus())

    await user.keyboard(" ")
    expect(onSendWhenEnterChange.mock.calls).toEqual([[false]])
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    expect(trigger).toHaveFocus()
    expect(onSubmitForm).not.toHaveBeenCalled()

    await user.keyboard("{Enter}")
    expect(trigger).toHaveAttribute("aria-expanded", "true")
    await waitFor(() => {
      expect(screen.getByRole("menuitemcheckbox", { checked: false })).toHaveFocus()
    })
  })

  it("disables Send and explains why while a fresh chat's history selection is not idle (CS-01, #3106)", () => {
    const { rerender } = render(
      <PlaygroundSendControl {...baseProps} isHistorySelectionPending />
    )

    const send = screen.getByRole("button", { name: "Send message" })
    expect(send).toBeDisabled()
    expect(send).toHaveAttribute(
      "title",
      "Conversation history isn't ready yet. Wait for it to load, or start a new chat."
    )

    rerender(<PlaygroundSendControl {...baseProps} isHistorySelectionPending={false} />)
    expect(screen.getByRole("button", { name: "Send message" })).toBeEnabled()
  })
})

describe("unavailable delivery", () => {
  it("shows a disabled Send instead of offering an offline queue", () => {
    render(<PlaygroundSendControl {...baseProps} isConnectionReady={false} />)
    expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled()
    expect(screen.queryByRole("button", { name: "Send after this reply" })).not.toBeInTheDocument()
  })
})

describe("sending while a reply streams (CM-02)", () => {
  it("keeps the Send label and says it sends after this reply, like the side panel", () => {
    render(<PlaygroundSendControl {...baseProps} isSending />)
    const send = screen.getByRole("button", { name: "Send after this reply" })
    expect(send).toHaveTextContent("Send")
    expect(send).not.toHaveTextContent(/queue/i)
    expect(send).toHaveAttribute("title", "Sends your message after the current reply finishes.")
  })
})
