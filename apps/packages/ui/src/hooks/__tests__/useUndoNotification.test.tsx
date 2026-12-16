import React from "react"
import { App, ConfigProvider } from "antd"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useUndoNotification, type UndoNotificationOptions } from "../useUndoNotification"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { UndoOutcomeError } from "@/utils/server-error-message"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue: string }) =>
      (typeof fallback === "string" ? fallback : fallback?.defaultValue) ?? key
  })
}))

function UndoHarness(options: Pick<UndoNotificationOptions, "onUndo" | "onDismiss">) {
  const { showUndoNotification } = useUndoNotification()
  return <button onClick={() => showUndoNotification({ title: "Media deleted", duration: 0, ...options })}>Delete media</button>
}
const renderUndo = (options: Pick<UndoNotificationOptions, "onUndo" | "onDismiss">) => render(
  <ConfigProvider theme={{ token: { colorPrimary: "#123456" } }}>
    <App><UndoHarness {...options} /></App>
  </ConfigProvider>
)

describe("useUndoNotification with the application context", () => {
  afterEach(() => vi.restoreAllMocks())

  it("uses supported actions and restores exactly once even before the notification unmounts", async () => {
    const errors = vi.spyOn(console, "error").mockImplementation(() => {})
    let resolveRestore!: () => void
    const onUndo = vi.fn(() => new Promise<void>((resolve) => { resolveRestore = resolve }))
    const onDismiss = vi.fn()
    renderUndo({ onUndo, onDismiss })
    fireEvent.click(screen.getByRole("button", { name: "Delete media" }))
    const undo = await screen.findByRole("button", { name: "Undo" })
    expect(screen.getByText("Media deleted").closest('[role="alert"]')).toBeInTheDocument()
    act(() => { fireEvent.click(undo); fireEvent.click(undo) })
    expect(onUndo).toHaveBeenCalledTimes(1)
    expect(screen.queryByText("Restored successfully")).not.toBeInTheDocument()
    await act(async () => resolveRestore())
    expect((await screen.findByText("Restored successfully")).closest('[role="status"]')).toBeInTheDocument()
    expect(onDismiss).not.toHaveBeenCalled()
    expect(errors.mock.calls.flat().map(String).join("\n")).not.toMatch(/deprecated|cannot consume context/i)
  })

  it("dismisses without restoring when the visible Close action is used", async () => {
    const onUndo = vi.fn()
    const onDismiss = vi.fn()
    renderUndo({ onUndo, onDismiss })
    fireEvent.click(screen.getByRole("button", { name: "Delete media" }))
    fireEvent.click(await screen.findByRole("button", { name: /Close/i }))
    await waitFor(() => expect(onDismiss).toHaveBeenCalledTimes(1))
    expect(onUndo).not.toHaveBeenCalled()
  })

  it.each([
    [new Error("Restore request failed with private details"), "Check what was restored before trying again."],
    [Object.assign(new Error("Private server response"), { status: 403 }), "Your account does not have permission for this action."],
    [createServicePromptScopeChangedError("Private workspace details"), "The active server or account changed. Reopen the page and try again."]
  ] as const)("shows shared recovery for a rejected Undo (%s)", async (error, recovery) => {
    const onUndo = vi.fn(async () => { throw error })
    renderUndo({ onUndo })
    fireEvent.click(screen.getByRole("button", { name: "Delete media" }))
    fireEvent.click(await screen.findByRole("button", { name: "Undo" }))
    expect(await screen.findByText(`Could not confirm the undo. ${recovery}`)).toBeInTheDocument()
    expect(screen.queryByText(error.message)).not.toBeInTheDocument()
    expect(screen.queryByText("Restored successfully")).not.toBeInTheDocument()
    expect(onUndo).toHaveBeenCalledTimes(1)
  })

  it("keeps the acknowledged details of a partial restore", async () => {
    const onUndo = vi.fn(async () => {
      throw new UndoOutcomeError("Restored one note. The other note had changed.", true)
    })
    renderUndo({ onUndo })
    fireEvent.click(screen.getByRole("button", { name: "Delete media" }))
    fireEvent.click(await screen.findByRole("button", { name: "Undo" }))

    expect(await screen.findByText("Undo partly complete")).toBeInTheDocument()
    expect(screen.getByText("Restored one note. The other note had changed.")).toBeInTheDocument()
    expect(screen.queryByText("Restored successfully")).not.toBeInTheDocument()
  })
})
