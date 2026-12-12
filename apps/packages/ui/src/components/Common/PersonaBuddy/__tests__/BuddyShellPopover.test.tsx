import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"

import { BuddyShellPopover } from "../BuddyShellPopover"

const buildBuddySummary = () => ({
  has_buddy: true,
  persona_name: "Research Buddy",
  role_summary: "Keeps the route on track",
  visual: {
    species_id: "owl",
    silhouette_id: "perch",
    palette_id: "dawn"
  }
})

const buildLiveSession = (overrides: Record<string, unknown> = {}) => ({
  sessionId: "live-session-1",
  personaId: "persona-1",
  personaName: "Research Buddy",
  lifecycle: "connected",
  status: "active",
  isFocused: true,
  focusedAt: null,
  focusGeneration: 1,
  lastActivityAt: null,
  pendingApprovalCount: 0,
  activeToolName: null,
  errorState: null,
  recoveryHint: null,
  suggestedVisualState: null,
  allowedActions: ["send_text_ws", "focus", "stop"],
  capabilities: {
    text: true,
    voice: false,
    browserMicrophoneRequired: false
  },
  ...overrides
})

const renderPopover = (props: Partial<React.ComponentProps<typeof BuddyShellPopover>> = {}) =>
  render(
    <MemoryRouter>
      <BuddyShellPopover
        buddySummary={buildBuddySummary()}
        personaId="persona-1"
        {...props}
      />
    </MemoryRouter>
  )

describe("BuddyShellPopover", () => {
  it("opens page help from the web avatar without sending a message", () => {
    const open = vi.fn()
    window.addEventListener("tldw:open-help-modal", open)
    try {
      renderPopover()
      fireEvent.click(screen.getByRole("button", { name: "Help with this page" }))
      expect(open).toHaveBeenCalledOnce()
    } finally {
      window.removeEventListener("tldw:open-help-modal", open)
    }
  })
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("offers a named standard close action", () => {
    const onClose = vi.fn()
    renderPopover({ onClose })

    fireEvent.click(screen.getByRole("button", { name: "Close avatar controls" }))

    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it("opens a compact popover with start stop and composer controls", () => {
    renderPopover({
      liveControl: {
        sessions: [buildLiveSession(), buildLiveSession({ sessionId: "live-session-2" })],
        focusedSession: buildLiveSession(),
        focusedSessionId: "live-session-1",
        streamState: "open",
        canSendText: true,
        pendingFocusSessionId: null,
        startTextSession: vi.fn(),
        stopSession: vi.fn(),
        focusSession: vi.fn(),
        sendText: vi.fn()
      }
    })

    expect(screen.getByTestId("persona-buddy-session-select")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Start" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Stop" })).toBeInTheDocument()
    expect(screen.getByTestId("persona-buddy-text-input")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Send" })).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Open Full Live View" })).toHaveAttribute(
      "href",
      "/persona?persona_id=persona-1&tab=live&session_id=live-session-1"
    )
    expect(screen.getByRole("link", { name: "Choose/Change avatar" })).toHaveAttribute(
      "href",
      "/persona?persona_id=persona-1&tab=visuals"
    )
  })

  it("starts a session before sending text when no focused session exists", async () => {
    const startTextSession = vi.fn(async () => buildLiveSession())
    const sendText = vi.fn(async () => ({
      ok: true,
      clientMessageId: "client-1"
    }))

    renderPopover({
      liveControl: {
        sessions: [],
        focusedSession: null,
        focusedSessionId: null,
        streamState: "closed",
        canSendText: false,
        pendingFocusSessionId: null,
        startTextSession,
        stopSession: vi.fn(),
        focusSession: vi.fn(),
        sendText
      }
    })

    fireEvent.change(screen.getByTestId("persona-buddy-text-input"), {
      target: { value: "hello buddy" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await waitFor(() => {
      expect(startTextSession).toHaveBeenCalledWith("persona-1")
    })
    await waitFor(() => {
      expect(sendText).toHaveBeenCalledWith(
        "hello buddy",
        expect.objectContaining({
          clientMessageId: expect.stringMatching(/^persona-buddy-draft:/)
        })
      )
    })
    expect(screen.getByTestId("persona-buddy-text-input")).toHaveValue("")
  })

  it("preserves composer text when sendText fails", async () => {
    const sendText = vi.fn(async () => ({
      ok: false,
      clientMessageId: "client-fail",
      error: "socket closed"
    }))

    renderPopover({
      liveControl: {
        sessions: [buildLiveSession()],
        focusedSession: buildLiveSession(),
        focusedSessionId: "live-session-1",
        streamState: "open",
        canSendText: true,
        pendingFocusSessionId: null,
        startTextSession: vi.fn(),
        stopSession: vi.fn(),
        focusSession: vi.fn(),
        sendText
      }
    })

    fireEvent.change(screen.getByTestId("persona-buddy-text-input"), {
      target: { value: "retry this" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))

    await screen.findByText("socket closed")
    expect(screen.getByTestId("persona-buddy-text-input")).toHaveValue("retry this")
  })

  it("routes approval-needed state to full Live view without approve buttons", () => {
    renderPopover({
      liveControl: {
        sessions: [buildLiveSession({ pendingApprovalCount: 2 })],
        focusedSession: buildLiveSession({ pendingApprovalCount: 2 }),
        focusedSessionId: "live-session-1",
        streamState: "open",
        canSendText: true,
        pendingFocusSessionId: null,
        startTextSession: vi.fn(),
        stopSession: vi.fn(),
        focusSession: vi.fn(),
        sendText: vi.fn()
      }
    })

    expect(screen.getByText("Needs approval")).toBeInTheDocument()
    expect(screen.getByRole("link", { name: "Open Full Live View" })).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /approve/i })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: /reject/i })).not.toBeInTheDocument()
  })

  it("routes voice-capable sessions to the full Live listening surface", () => {
    renderPopover({
      liveControl: {
        sessions: [
          buildLiveSession({
            capabilities: {
              text: true,
              voice: true,
              browserMicrophoneRequired: true
            }
          })
        ],
        focusedSession: buildLiveSession({
          capabilities: {
            text: true,
            voice: true,
            browserMicrophoneRequired: true
          }
        }),
        focusedSessionId: "live-session-1",
        streamState: "open",
        canSendText: true,
        voiceAvailable: true,
        voiceState: "idle",
        pendingFocusSessionId: null,
        startTextSession: vi.fn(),
        stopSession: vi.fn(),
        focusSession: vi.fn(),
        sendText: vi.fn()
      }
    })

    expect(screen.getByRole("link", { name: "Listen" })).toHaveAttribute(
      "href",
      "/persona?persona_id=persona-1&tab=live&session_id=live-session-1"
    )
    expect(screen.queryByRole("link", { name: "Stop listening" })).not.toBeInTheDocument()
  })

  it("routes active voice sessions to the full Live stop-listening surface", () => {
    renderPopover({
      liveControl: {
        sessions: [
          buildLiveSession({
            capabilities: {
              text: true,
              voice: true,
              browserMicrophoneRequired: true
            }
          })
        ],
        focusedSession: buildLiveSession({
          capabilities: {
            text: true,
            voice: true,
            browserMicrophoneRequired: true
          }
        }),
        focusedSessionId: "live-session-1",
        streamState: "open",
        canSendText: true,
        voiceAvailable: true,
        voiceState: "listening",
        pendingFocusSessionId: null,
        startTextSession: vi.fn(),
        stopSession: vi.fn(),
        focusSession: vi.fn(),
        sendText: vi.fn()
      }
    })

    expect(screen.getByRole("link", { name: "Stop listening" })).toHaveAttribute(
      "href",
      "/persona?persona_id=persona-1&tab=live&session_id=live-session-1"
    )
    expect(screen.queryByRole("link", { name: "Listen" })).not.toBeInTheDocument()
  })

  it("treats pending voice starts as listening before route state changes", () => {
    renderPopover({
      liveControl: {
        sessions: [
          buildLiveSession({
            capabilities: {
              text: true,
              voice: true,
              browserMicrophoneRequired: true
            }
          })
        ],
        focusedSession: buildLiveSession({
          capabilities: {
            text: true,
            voice: true,
            browserMicrophoneRequired: true
          }
        }),
        focusedSessionId: "live-session-1",
        streamState: "open",
        canSendText: true,
        voiceAvailable: true,
        voiceIsListening: true,
        voiceState: "idle",
        pendingFocusSessionId: null,
        startTextSession: vi.fn(),
        stopSession: vi.fn(),
        focusSession: vi.fn(),
        sendText: vi.fn()
      }
    })

    expect(screen.getByRole("link", { name: "Stop listening" })).toHaveAttribute(
      "href",
      "/persona?persona_id=persona-1&tab=live&session_id=live-session-1"
    )
    expect(screen.queryByRole("link", { name: "Listen" })).not.toBeInTheDocument()
  })

  it("offers exact-session voice setup when the focused session is not voice-capable", () => {
    renderPopover({
      liveControl: {
        sessions: [buildLiveSession()],
        focusedSession: buildLiveSession(),
        focusedSessionId: "live-session-1",
        streamState: "open",
        canSendText: true,
        voiceAvailable: false,
        voiceState: "idle",
        pendingFocusSessionId: null,
        startTextSession: vi.fn(),
        stopSession: vi.fn(),
        focusSession: vi.fn(),
        sendText: vi.fn()
      }
    })

    expect(screen.getByRole("link", { name: "Set up voice" })).toHaveAttribute(
      "href", "/persona?persona_id=persona-1&tab=live&session_id=live-session-1"
    )
    expect(screen.queryByRole("link", { name: "Listen" })).not.toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Stop listening" })).not.toBeInTheDocument()
  })
})


it("shows a reply safely and routes review to the focused session", () => {
  renderPopover({ liveControl: {
    sessions: [buildLiveSession()], focusedSession: buildLiveSession(), focusedSessionId: "live-session-1",
    streamState: "open", canSendText: true, pendingFocusSessionId: null,
    startTextSession: vi.fn(), stopSession: vi.fn(), focusSession: vi.fn(), sendText: vi.fn(),
    feedback: { sessionId: "live-session-1", personaId: "persona-1", clientMessageId: "m1", status: "reply", text: "<b>Hello friend</b>" }
  } })
  expect(screen.getByRole("status")).toHaveTextContent("<b>Hello friend</b>")
  expect(screen.getByRole("status").querySelector("b")).toBeNull()
  expect(screen.getByRole("link", { name: "Open Full Live View" }).getAttribute("href")).toContain("session_id=live-session-1")
})

it("shows review and stream errors but hides feedback from another session", () => {
  const liveControl = {
    sessions: [buildLiveSession()], focusedSession: buildLiveSession(), focusedSessionId: "live-session-1",
    streamState: "open", canSendText: true, pendingFocusSessionId: null,
    startTextSession: vi.fn(), stopSession: vi.fn(), focusSession: vi.fn(), sendText: vi.fn(),
    feedback: { sessionId: "live-session-1", personaId: "persona-1", clientMessageId: "m1", status: "review" as const, text: "Review this plan" }
  }
  const { rerender } = renderPopover({ liveControl })
  expect(screen.getByTestId("persona-buddy-approval-needed")).toBeInTheDocument()
  expect(screen.getByRole("status")).toHaveTextContent("Review this plan")
  rerender(<MemoryRouter><BuddyShellPopover buddySummary={buildBuddySummary()} personaId="persona-1" liveControl={{ ...liveControl, feedback: { ...liveControl.feedback, status: "error", text: "Provider unavailable" } }} /></MemoryRouter>)
  expect(screen.getByRole("alert")).toHaveTextContent("Provider unavailable")
  rerender(<MemoryRouter><BuddyShellPopover buddySummary={buildBuddySummary()} personaId="persona-1" liveControl={{ ...liveControl, feedback: { ...liveControl.feedback, sessionId: "other-session" } }} /></MemoryRouter>)
  expect(screen.queryByText("Review this plan")).not.toBeInTheDocument()
})


it("renders navigation when no live control or persona is available", () => {
  renderPopover({ personaId: null, liveControl: null })
  expect(screen.getByRole("link", { name: "Open Full Live View" })).toHaveAttribute("href", "/persona?tab=live")
})


it("preserves a new draft typed while an earlier send is pending", async () => {
  let finish!: (value: { ok: boolean; clientMessageId: string }) => void
  const pending = new Promise<{ ok: boolean; clientMessageId: string }>(resolve => { finish = resolve })
  renderPopover({ liveControl: {
    sessions: [buildLiveSession()], focusedSession: buildLiveSession(), focusedSessionId: "live-session-1",
    streamState: "open", canSendText: true, pendingFocusSessionId: null,
    startTextSession: vi.fn(), stopSession: vi.fn(), focusSession: vi.fn(), sendText: () => pending
  } })
  fireEvent.change(screen.getByTestId("persona-buddy-text-input"), { target: { value: "First draft" } })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  fireEvent.change(screen.getByTestId("persona-buddy-text-input"), { target: { value: "Next draft" } })
  finish({ ok: true, clientMessageId: "first" })
  await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).not.toBeDisabled())
  expect(screen.getByTestId("persona-buddy-text-input")).toHaveValue("Next draft")
})
