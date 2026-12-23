import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ACPChatPanel } from "../ACPChatPanel"
import { useACPSessionsStore } from "@/store/acp-sessions"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string },
      maybeOptions?: Record<string, unknown>
    ) => {
      if (typeof fallbackOrOptions === "string") {
        return fallbackOrOptions
      }
      if (
        fallbackOrOptions &&
        typeof fallbackOrOptions === "object" &&
        typeof fallbackOrOptions.defaultValue === "string"
      ) {
        return fallbackOrOptions.defaultValue
      }
      return maybeOptions?.defaultValue || key
    },
  }),
}))

describe("ACPChatPanel", () => {
  beforeEach(() => {
    useACPSessionsStore.getState().reset()
    Element.prototype.scrollIntoView = vi.fn()
  })

  it("shows empty state when no session is active", () => {
    render(
      <ACPChatPanel
        state="disconnected"
        isConnected={false}
        updates={[]}
        connect={vi.fn().mockResolvedValue(undefined)}
        sendPrompt={vi.fn()}
        cancel={vi.fn()}
      />
    )

    expect(screen.getByText("Select or create a session to start")).toBeInTheDocument()
  })

  it("offers reconnect action and renders runtime error text", async () => {
    useACPSessionsStore.getState().createSession({ cwd: "/tmp/project" })
    const connect = vi.fn().mockResolvedValue(undefined)

    render(
      <ACPChatPanel
        state="disconnected"
        isConnected={false}
        updates={[]}
        connect={connect}
        sendPrompt={vi.fn()}
        cancel={vi.fn()}
        error="WebSocket connection error"
      />
    )

    expect(screen.getByText("Not connected to session")).toBeInTheDocument()
    expect(screen.getByText("WebSocket connection error")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Reconnect" }))
    await waitFor(() => {
      expect(connect).toHaveBeenCalledTimes(1)
    })
  })

  it("submits prompt on Enter when connected", () => {
    useACPSessionsStore.getState().createSession({ cwd: "/tmp/project" })
    const sendPrompt = vi.fn()

    render(
      <ACPChatPanel
        state="connected"
        isConnected={true}
        updates={[]}
        connect={vi.fn().mockResolvedValue(undefined)}
        sendPrompt={sendPrompt}
        cancel={vi.fn()}
      />
    )

    fireEvent.change(screen.getByRole("textbox"), { target: { value: "Hello ACP" } })
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Enter", code: "Enter" })

    expect(sendPrompt).toHaveBeenCalledWith([{ role: "user", content: "Hello ACP" }])
  })

  it("shows history-only banner for linked sessions and disables input with cleared updates when expired", () => {
    const state = useACPSessionsStore.getState()
    state.applySessionDetail({
      session_id: "linked-active",
      user_id: 1,
      agent_type: "custom",
      name: "Linked Active",
      status: "active",
      created_at: "2026-09-27T00:00:00.000Z",
      message_count: 1,
      usage: { prompt_tokens: 1, completion_tokens: 0, total_tokens: 1 },
      tags: [],
      has_websocket: true,
      has_macro_origin: true,
      linked_generation: 2,
      linked_history_status: "saved",
      fork_lineage: [],
      messages: [{ role: "assistant", content: "Saved answer" }],
      cwd: "/tmp/project",
    })
    state.setActiveSession("linked-active")

    const { rerender } = render(
      <ACPChatPanel
        state="connected"
        isConnected={true}
        updates={useACPSessionsStore.getState().getSession("linked-active")!.updates}
        connect={vi.fn().mockResolvedValue(undefined)}
        sendPrompt={vi.fn()}
        cancel={vi.fn()}
        pendingPromptState="recovery_required"
      />
    )
    expect(screen.getByText(/history and lineage only/i)).toBeInTheDocument()
    expect(screen.getByText(/recovery required/i)).toBeInTheDocument()

    state.invalidateExpiredSessionCache("linked-active")
    rerender(
      <ACPChatPanel
        state="disconnected"
        isConnected={false}
        updates={[{ timestamp: new Date(), type: "assistant_text", data: { text: "Stale leak" } }]}
        connect={vi.fn().mockResolvedValue(undefined)}
        sendPrompt={vi.fn()}
        cancel={vi.fn()}
      />
    )
    expect(screen.getByRole("alert")).toHaveTextContent(/history has expired/i)
    expect(screen.queryByText("Stale leak")).toBeNull()
    expect(screen.getByRole("textbox")).toBeDisabled()
    expect(screen.queryByRole("button", { name: "Reconnect" })).toBeNull()
  })

  it("blocks input while pendingPromptState is non-idle and keeps draft when sendPrompt returns false", () => {
    useACPSessionsStore.getState().createSession({ cwd: "/tmp/project" })
    const sendPrompt = vi.fn().mockReturnValue(false)

    const { rerender } = render(
      <ACPChatPanel
        state="connected"
        isConnected={true}
        updates={[]}
        connect={vi.fn().mockResolvedValue(undefined)}
        sendPrompt={sendPrompt}
        cancel={vi.fn()}
        pendingPromptState="pending"
      />
    )
    expect(screen.getByRole("textbox")).toBeDisabled()

    rerender(
      <ACPChatPanel
        state="connected"
        isConnected={true}
        updates={[]}
        connect={vi.fn().mockResolvedValue(undefined)}
        sendPrompt={sendPrompt}
        cancel={vi.fn()}
        pendingPromptState="idle"
      />
    )
    const textbox = screen.getByRole("textbox")
    fireEvent.change(textbox, { target: { value: "Keep this draft" } })
    fireEvent.keyDown(textbox, { key: "Enter", code: "Enter" })
    expect(sendPrompt).toHaveBeenCalledTimes(1)
    expect(textbox).toHaveValue("Keep this draft")
  })
})
