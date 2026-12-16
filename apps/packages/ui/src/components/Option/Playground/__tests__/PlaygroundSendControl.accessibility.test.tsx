// @vitest-environment jsdom
import { useState } from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"

import { PlaygroundAttachmentButton, PlaygroundSendControl } from "../PlaygroundSendControl"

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

describe("More attachments", () => {
  it("links the trigger, navigates actions, restores focus and lets Tab continue", async () => {
    const user = userEvent.setup()
    const upload = vi.fn()
    const recipe = vi.fn()
    function Attachments() {
      const [open, setOpen] = useState(false)
      return (
        <>
          <PlaygroundAttachmentButton
            isProMode={false}
            chatMode="rag"
            onImageUpload={vi.fn()}
            onDocumentUpload={upload}
            onInsertSavedPrompt={vi.fn()}
            onBuildFromRecipe={recipe}
            onOpenKnowledgePanel={vi.fn()}
            attachmentMenuOpen={open}
            onAttachmentMenuChange={setOpen}
            t={t}
          />
          <button type="button">Next</button>
        </>
      )
    }
    render(<Attachments />)
    expect(screen.getByRole("button", { name: "Attach image" })).toBeDisabled()
    const name = "More attachments"
    const trigger = screen.getByRole("button", { name })
    trigger.focus()
    const open = async () => {
      await user.keyboard("{Enter}")
      const menu = await screen.findByRole("menu", { name })
      expect(trigger).toHaveAttribute("aria-controls", menu.id)
      const items = within(menu).getAllByRole("menuitem")
      // rc-menu filters out items with no layout. jsdom has no layout engine.
      for (const item of items) Object.defineProperty(item, "offsetParent", { value: menu })
      expect(items).toHaveLength(4)
      expect(items[0]).toHaveAccessibleName(/Attach document/)
      await waitFor(() => expect(items[0]).toHaveFocus())
      return items
    }
    const items = await open()
    fireEvent.keyDown(items[0], { key: "ArrowDown", keyCode: 40, which: 40 })
    await waitFor(() => expect(items[1]).toHaveFocus())
    await user.keyboard("{Escape}")
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    const reopened = await open()
    fireEvent.keyDown(reopened[0], { key: "End", keyCode: 35, which: 35 })
    await waitFor(() => expect(reopened[3]).toHaveFocus())
    fireEvent.keyDown(reopened[3], { key: "ArrowUp", keyCode: 38, which: 38 })
    await waitFor(() => expect(reopened[2]).toHaveFocus())
    fireEvent.keyDown(reopened[2], { key: "Enter", keyCode: 13, which: 13 })
    expect(recipe).toHaveBeenCalledTimes(1)
    expect(trigger).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    const [first] = await open()
    expect(fireEvent.keyDown(first, { key: "Tab" })).toBe(true)
    expect(trigger).toHaveFocus()
    await user.tab()
    expect(screen.getByRole("button", { name: "Next" })).toHaveFocus()
    expect(trigger).toHaveAttribute("aria-expanded", "false")
    expect(upload).not.toHaveBeenCalled()
  })
})
