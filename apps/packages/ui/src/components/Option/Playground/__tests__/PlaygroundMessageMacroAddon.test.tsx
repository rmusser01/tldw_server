// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import {
  extractChatMacroMetadata,
  PlaygroundMessageMacroAddon
} from "../PlaygroundMessageMacroAddon"

const cancel = vi.hoisted(() => vi.fn())
vi.mock("@/services/chat-macros", () => ({
  cancelChatMacroRun: cancel,
  getChatMacroRun: vi.fn(async () => ({ ok: false, status: 404 }))
}))

describe("Horizon 2.1: PlaygroundMessageMacroAddon", () => {
  afterEach(() => {
    cleanup()
  })

  it("extracts valid chat_macro metadata and ignores unrelated metadata", () => {
    expect(extractChatMacroMetadata(null)).toBeNull()
    expect(extractChatMacroMetadata({ foo: "bar" })).toBeNull()
    expect(
      extractChatMacroMetadata({
        chat_macro: {
          run_id: "macro-run-42",
          command: "summarize",
          status: "running",
          branch_count: 2
        }
      })
    ).toEqual({
      run_id: "macro-run-42",
      name: null,
      command: "summarize",
      status: "running",
      detail_url: null,
      output_profile: null,
      branch_count: 2
    })
  })

  it("renders MacroStatusCard in /chat and invokes onOpenDetail when Details is clicked", () => {
    const onOpenDetail = vi.fn()
    render(
      <PlaygroundMessageMacroAddon
        metadataExtra={{
          chat_macro: {
            run_id: "macro-run-42",
            command: "summarize",
            status: "running",
            branch_count: 2
          }
        }}
        onOpenDetail={onOpenDetail}
      />
    )
    expect(
      screen.getByTestId("playground-macro-card-macro-run-42")
    ).toBeInTheDocument()
    expect(screen.getByText("/summarize")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "View macro run detail" }))
    expect(onOpenDetail).toHaveBeenCalledWith("macro-run-42")
  })
})

const viewRun = (runId: string, status = "running") => (
  <PlaygroundMessageMacroAddon
    metadataExtra={{ chat_macro: { run_id: runId, command: "wrapup", status } }}
    onOpenDetail={vi.fn()}
  />
)

describe("Chat macro cancellation", () => {
  afterEach(() => {
    cleanup()
    cancel.mockReset()
  })

  it("prevents duplicate cancellation and keeps the requested state distinct from completion", async () => {
    let finish!: () => void
    cancel.mockImplementationOnce(() => new Promise(resolve => {
      finish = () => resolve({ ok: true, data: { run_id: "one", status: "cancel_requested" } })
    }))
    const { rerender } = render(viewRun("one"))
    const button = screen.getByRole("button", { name: "Cancel macro run" })
    button.focus()
    fireEvent.click(button)
    fireEvent.click(button)
    expect(cancel).toHaveBeenCalledTimes(1)
    expect(button).toHaveAttribute("aria-disabled", "true")
    await act(async () => finish())
    expect(screen.getByRole("status")).toHaveTextContent("Cancellation requested")
    expect(screen.getByRole("button", { name: "View macro run detail" })).toHaveFocus()
    rerender(viewRun("one", "completed"))
    expect(screen.getByText("completed")).toBeVisible()
    expect(screen.queryByText("Cancellation requested")).toBeNull()
  })

  it("keeps retry available on failed requests and ignores mismatched responses", async () => {
    cancel.mockResolvedValueOnce({ ok: false, status: 403, error: "private response" })
      .mockRejectedValueOnce(Object.assign(new Error("private detail"), { status: 412, code: "request_config_scope_changed" }))
      .mockResolvedValueOnce({ ok: true, data: { run_id: "other", status: "cancelled" } })
    render(viewRun("one"))
    const button = screen.getByRole("button", { name: "Cancel macro run" })
    button.focus()
    for (const hint of ["does not have permission", "active server or account changed", "Check the run details"]) {
      fireEvent.click(button)
      expect(await screen.findByRole("alert")).toHaveTextContent(hint)
      expect(button).toHaveFocus()
      expect(screen.queryByText(/private|request_config_scope_changed|cancelled/)).toBeNull()
    }
  })

  it("ignores a late response when the card changes runs", async () => {
    let finish!: () => void
    cancel.mockImplementationOnce(() => new Promise(resolve => {
      finish = () => resolve({ ok: true, data: { run_id: "one", status: "cancelled" } })
    }))
    const { rerender } = render(viewRun("one"))
    fireEvent.click(screen.getByRole("button", { name: "Cancel macro run" }))
    rerender(viewRun("two"))
    await act(async () => finish())
    expect(screen.getByRole("article")).toHaveAccessibleName("/wrapup macro run running")
    expect(screen.getByRole("button", { name: "Cancel macro run" })).toBeEnabled()
  })
})
