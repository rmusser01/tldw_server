import { renderHook, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import { useSidepanelReplyActions } from "../sidepanel-reply-actions"

const t = (_key: string, fallback: string) => fallback

type HistorySelection = Parameters<typeof useSidepanelReplyActions>[0]["historySelection"]
const renderActions = (onSubmit: ReturnType<typeof vi.fn>, historySelection: HistorySelection = null) => {
  const notification = { error: vi.fn() }
  const { result } = renderHook(() =>
    useSidepanelReplyActions({
      historySelection,
      onSubmit: onSubmit as never,
      actionsMountedRef: { current: true },
      retrySource: { model: "model-1", selectedSystemPrompt: null },
      t,
      notification
    })
  )
  return { actions: result.current, notification }
}

describe("side-panel Continue errors (review follow-up)", () => {
  it("says a refused Continue in Continue wording instead of failing silently", async () => {
    const { actions, notification } = renderActions(vi.fn(async () => {
      throw new Error("unsupported_history_continuation")
    }))
    await expect(actions.continueLastMessage()).resolves.toEqual(
      expect.objectContaining({ status: "failed" })
    )
    expect(notification.error).toHaveBeenCalledOnce()
    expect(String(notification.error.mock.calls[0][0].description)).toMatch(/continu/i)
  })

  it.each([
    [new Error("Model unavailable"), "Try again."],
    [Object.assign(new Error("Unauthorized /api/v1/chats/synthetic-id"), { status: 401 }), "Sign in again or check your API key in Settings."],
    [new TypeError("Failed to fetch"), "Check the server connection and try again."],
    [createServicePromptScopeChangedError(), "The active server or account changed. Reopen the page and try again."]
  ])("shows shared recovery guidance for %s", async (error, hint) => {
    const { actions, notification } = renderActions(vi.fn(async () => {
      throw error
    }))
    const description = `Could not confirm the continued reply. ${hint}`
    await expect(actions.continueLastMessage()).resolves.toEqual({
      status: "failed", errorMessage: error.message, recoveryMessage: description
    })
    expect(notification.error).toHaveBeenCalledExactlyOnceWith({ message: "Error", description })
  })

  it("stays quiet when the view changes while Continue is pending", async () => {
    let current = true
    let rejectRequest!: (error: Error) => void
    const onSubmit = vi.fn(() => new Promise<never>((_, reject) => { rejectRequest = reject }))
    const historySelection = {
      getCurrent: () => null,
      fence: () => () => current
    } as HistorySelection
    const { actions, notification } = renderActions(onSubmit, historySelection)
    const result = actions.continueLastMessage()
    await waitFor(() => expect(onSubmit).toHaveBeenCalledOnce())
    current = false
    rejectRequest(new Error("Old conversation request failed"))
    await expect(result).resolves.toEqual({ status: "skipped", reason: "Conversation changed" })
    expect(notification.error).not.toHaveBeenCalled()
  })

  it("stays quiet when Continue is cancelled", async () => {
    const { actions, notification } = renderActions(vi.fn(async () => {
      throw new DOMException("Stopped", "AbortError")
    }))
    await expect(actions.continueLastMessage()).resolves.toEqual({ status: "skipped", reason: "Request cancelled" })
    expect(notification.error).not.toHaveBeenCalled()
  })

  it("keeps a failure already reported by the submit action", async () => {
    const failure = { status: "failed", errorMessage: "failed", recoveryMessage: "Try again." }
    const { actions, notification } = renderActions(vi.fn(async () => failure))
    await expect(actions.continueLastMessage()).resolves.toBe(failure)
    expect(notification.error).not.toHaveBeenCalled()
  })

  it("stays quiet when Continue was submitted", async () => {
    const { actions, notification } = renderActions(vi.fn(async () => ({ status: "submitted" })))
    expect(await actions.continueLastMessage()).toEqual({ status: "submitted" })
    expect(notification.error).not.toHaveBeenCalled()
  })
})
