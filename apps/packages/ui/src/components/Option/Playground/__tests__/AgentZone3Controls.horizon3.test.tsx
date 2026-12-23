import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { describe, expect, it, vi, beforeEach } from "vitest"
import { render, screen, fireEvent } from "@testing-library/react"
import { renderHook, act } from "@testing-library/react"
import { AgentZone3Dock } from "../AgentZone3Dock"
import { AgentPlanStrip } from "../AgentPlanStrip"
import { AgentPinnedDecisionSlot } from "../AgentPinnedDecisionSlot"
import { AgentLiveRunBar } from "../AgentLiveRunBar"
import { useSlashCommands, executeSlashCommand } from "@/hooks/playground/useSlashCommands"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"

describe("Horizon 3.6 Zone 3 Agent Controls & Hyphenated Slash Grammar", () => {
  beforeEach(() => {
    useAgentWorkbenchStore.getState().reset()
    vi.restoreAllMocks()
  })

  it("renders zero Zone 3 DOM when no agent session, plan, decision, lesson, or epoch banner is active (calm default)", () => {
    const { container } = render(<AgentZone3Dock />)
    expect(container.firstChild).toBeNull()
  })

  it("renders collapsible Plan strip distinct from thinking disclosures and hidden when empty", () => {
    const { container: emptyContainer } = render(<AgentPlanStrip tasks={[]} />)
    expect(emptyContainer.firstChild).toBeNull()

    render(
      <AgentPlanStrip
        tasks={[
          { id: "1", title: "Inspect backend", status: "completed" },
          { id: "2", title: "Write tests", status: "in_progress", detail: "Vitest unit suite" },
        ]}
      />
    )
    expect(screen.getByTestId("agent-plan-strip")).toHaveClass("text-caption")
    expect(screen.getByText(/Plan: 1\/2/)).toHaveClass("tabular-nums")
    expect(screen.queryByTestId("agent-plan-task-list")).toBeNull()

    const disclosure = screen.getByRole("button")
    expect(disclosure).toHaveClass("min-h-8")
    fireEvent.click(disclosure)
    expect(screen.getByTestId("agent-plan-task-list")).toBeTruthy()
    expect(screen.getByText("Vitest unit suite")).toBeTruthy()
  })

  it("shows exact tool args on Scoped Approval card, warns steering cannot satisfy approval, and disables actions when stale/expired", () => {
    const onApprove = vi.fn()
    const onRevoke = vi.fn()

    const { rerender } = render(
      <AgentPinnedDecisionSlot
        activeAttemptId="att-2"
        activeGeneration={2}
        hasActiveSteerDraft={true}
        nowMs={1000}
        pendingPermissions={[
          {
            request_id: "perm-1",
            attempt_id: "att-2",
            generation: 2,
            tool_name: "write_file",
            tool_arguments: { path: "src/app.ts", content: "ok" },
            tier: "individual",
            policy_snapshot_fingerprint: "sha256:abc123",
            timeout_seconds: 60,
            expires_at: new Date(61000).toISOString(),
            requestedAt: new Date(1000),
          },
        ]}
        pendingAskUsers={[]}
        onApprovePermission={onApprove}
        onRevokeSessionGrants={onRevoke}
      />
    )

    expect(screen.getByTestId("agent-approval-card")).toHaveClass("text-caption")
    expect(screen.getByText(/Approval required: write_file/)).toHaveClass("text-body")
    expect(screen.getByText(/sha256:abc123/)).toBeTruthy()
    expect(screen.getByText(/"src\/app\.ts"/)).toHaveClass("font-mono", "leading-normal")
    expect(screen.getByText(/Steering messages cannot satisfy/)).toBeTruthy()

    const approveForSession = screen.getByRole("button", { name: "Approve exact for session" })
    expect(approveForSession).toHaveClass("min-h-8")
    fireEvent.click(approveForSession)
    expect(onApprove).toHaveBeenCalledWith(
      expect.objectContaining({
        requestId: "perm-1",
        approved: true,
        scope: "session_exact",
      })
    )

    fireEvent.click(screen.getByRole("button", { name: "Revoke session grants" }))
    expect(onRevoke).toHaveBeenCalledTimes(1)

    // Rerender with expired timestamp -> Approve buttons disabled!
    rerender(
      <AgentPinnedDecisionSlot
        activeAttemptId="att-2"
        activeGeneration={2}
        nowMs={90000}
        pendingPermissions={[
          {
            request_id: "perm-1",
            attempt_id: "att-2",
            generation: 2,
            tool_name: "write_file",
            tool_arguments: { path: "src/app.ts" },
            tier: "individual",
            timeout_seconds: 60,
            expires_at: new Date(61000).toISOString(),
            requestedAt: new Date(1000),
          },
        ]}
        pendingAskUsers={[]}
        onApprovePermission={onApprove}
      />
    )
    expect(
      (screen.getByRole("button", { name: "Approve once" }) as HTMLButtonElement).disabled
    ).toBe(true)
    expect(screen.getByText(/Approval request expired/)).toBeTruthy()
  })

  it("keeps Ask-User card strictly un-preselected, requires explicit selection/text, and blocks submission when stale/expired", () => {
    const onAnswer = vi.fn()
    const { rerender } = render(
      <AgentPinnedDecisionSlot
        activeAttemptId="att-5"
        activeGeneration={1}
        nowMs={1000}
        pendingPermissions={[]}
        pendingAskUsers={[
          {
            request_id: "ask-1",
            session_id: "sess-1",
            attempt_id: "att-5",
            generation: 1,
            question: "Which test runner should I use?",
            options: [
              { id: "vitest", label: "Vitest" },
              { id: "jest", label: "Jest" },
            ],
            allow_free_text: true,
            multi_select: false,
            timeout_seconds: 120,
            expires_at: new Date(121000).toISOString(),
            requestedAt: new Date(1000),
          },
        ]}
        onAnswerAskUser={onAnswer}
      />
    )

    expect(screen.getByTestId("agent-ask-user-card")).toHaveClass("text-caption")
    expect(screen.getByText("Which test runner should I use?")).toHaveClass("text-body")
    // Zero preselection -> Submit disabled initially
    const submitBtn = screen.getByRole("button", { name: "Submit response" }) as HTMLButtonElement
    expect(submitBtn).toHaveClass("min-h-8")
    expect(submitBtn.disabled).toBe(true)
    const radios = screen.getAllByRole("radio") as HTMLInputElement[]
    expect(radios.every((r) => !r.checked)).toBe(true)

    // Selecting option enables Submit
    fireEvent.click(radios[0])
    expect(submitBtn.disabled).toBe(false)
    fireEvent.click(submitBtn)
    expect(onAnswer).toHaveBeenCalledWith(
      expect.objectContaining({
        requestId: "ask-1",
        selectedOptionIds: ["vitest"],
      })
    )

    // Stale attempt disables Ask-User submission
    rerender(
      <AgentPinnedDecisionSlot
        activeAttemptId="att-6"
        activeGeneration={2}
        nowMs={2000}
        pendingPermissions={[]}
        pendingAskUsers={[
          {
            request_id: "ask-1",
            session_id: "sess-1",
            attempt_id: "att-5",
            generation: 1,
            question: "Which test runner should I use?",
            options: [{ id: "vitest", label: "Vitest" }],
            allow_free_text: false,
            multi_select: false,
            timeout_seconds: 120,
            expires_at: new Date(121000).toISOString(),
            requestedAt: new Date(1000),
          },
        ]}
        onAnswerAskUser={onAnswer}
      />
    )
    expect(
      (screen.getByRole("button", { name: "Submit response" }) as HTMLButtonElement).disabled
    ).toBe(true)
  })

  it("renders Live Run Bar delivery switches (Steer/Redirect/Queue), Stop, Hold, and D6 context-epoch banner", () => {
    const onSendModeChange = vi.fn()
    const onStop = vi.fn()
    const onToggleHold = vi.fn()
    const onAdopt = vi.fn()

    render(
      <AgentLiveRunBar
        sessionId="sess-run"
        state="running"
        dispatchHeld={false}
        capabilityMode="shared_worker"
        sendMode="steer"
        onSendModeChange={onSendModeChange}
        onStop={onStop}
        onToggleDispatchHold={onToggleHold}
        contextEpochBannerReason="branch switched"
        onAdoptContextEpoch={onAdopt}
      />
    )

    expect(screen.getByTestId("agent-live-run-container")).toHaveClass("text-caption")
    expect(screen.getByTestId("agent-context-epoch-banner")).toBeTruthy()
    expect(screen.getByText("Cross-tab host")).toBeTruthy()

    const redirect = screen.getByRole("button", { name: "Redirect" })
    expect(redirect).toHaveClass("min-h-7")
    fireEvent.click(redirect)
    expect(onSendModeChange).toHaveBeenCalledWith("redirect")

    fireEvent.click(screen.getByRole("button", { name: "Hold" }))
    expect(onToggleHold).toHaveBeenCalledWith(true)

    fireEvent.click(screen.getByRole("button", { name: "Stop" }))
    expect(onStop).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole("button", { name: "Adopt new context" }))
    expect(onAdopt).toHaveBeenCalledTimes(1)
  })

  it("parses hyphenated Console slash commands locally without leaking prompts and enforces two-Enter literal send for unknown commands (C03)", () => {
    const onSteer = vi.fn()
    const onToggleDispatchHold = vi.fn()
    const onOpenCli = vi.fn()

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    )

    const { result, rerender } = renderHook(
      ({ currentMessage }) =>
        useSlashCommands({
          chatMode: "normal",
          setChatMode: vi.fn(),
          webSearch: false,
          setWebSearch: vi.fn(),
          handleImageUpload: vi.fn(),
          imageBackendDefaultTrimmed: "",
          imageBackendLabel: "",
          setOpenModelSettings: vi.fn(),
          currentMessage,
          onSteer,
          onToggleDispatchHold,
          onOpenCli,
        }),
      { initialProps: { currentMessage: "/dispatch-hold" }, wrapper }
    )

    // Hyphenated local control command works cleanly and returns empty prompt message
    const holdIntent = result.current.resolveSubmissionIntent("/dispatch-hold")
    expect(holdIntent.handled).toBe(true)
    expect(holdIntent.localOnly).toBe(true)
    expect(holdIntent.message).toBe("")
    act(() => executeSlashCommand(holdIntent))
    expect(onToggleDispatchHold).toHaveBeenCalledTimes(1)

    // /steer and /cli carry commandArgs locally without leaking to LLM message
    const steerIntent = result.current.resolveSubmissionIntent("/steer focus on unit tests")
    expect(steerIntent.handled).toBe(true)
    expect(steerIntent.localOnly).toBe(true)
    expect(steerIntent.message).toBe("")
    act(() => executeSlashCommand(steerIntent))
    expect(onSteer).toHaveBeenCalledWith("focus on unit tests")

    const cliIntent = result.current.resolveSubmissionIntent("/cli git status")
    act(() => executeSlashCommand(cliIntent))
    expect(onOpenCli).toHaveBeenCalledWith("git status")

    // Unknown hyphenated command: 1st Enter retains draft & blocks literal send; 2nd unchanged Enter allows literal send!
    rerender({ currentMessage: "/unknown-cmd hello" })
    let firstAttempt: { allowLiteralSend: boolean; unknownCommand?: string } = {
      allowLiteralSend: true,
    }
    act(() => {
      firstAttempt = result.current.confirmOrRejectUnknownSlash("/unknown-cmd hello")
    })
    expect(firstAttempt.allowLiteralSend).toBe(false)
    expect(firstAttempt.unknownCommand).toBe("unknown-cmd")

    let secondAttempt: { allowLiteralSend: boolean; unknownCommand?: string } = {
      allowLiteralSend: false,
    }
    act(() => {
      secondAttempt = result.current.confirmOrRejectUnknownSlash("/unknown-cmd hello")
    })
    expect(secondAttempt.allowLiteralSend).toBe(true)
  })

  it("renders a pending Lesson Review card with shared typography and dismisses it from the composer", () => {
    useAgentWorkbenchStore.getState().setLessonProposals([
      {
        proposal_id: "lesson-1",
        actor_role: "subagent",
        title: "Use concise labels",
        markdown: "Keep note titles short.",
        payload_sha256: "fixture-hash",
        status: "pending_review",
        created_at: "2026-12-05T00:00:00Z",
      },
    ])

    render(<AgentZone3Dock />)

    expect(screen.getByTestId("agent-lesson-review-card")).toHaveClass("text-caption")
    expect(screen.getByText("Lesson proposal: Use concise labels")).toHaveClass("text-body")
    const dismiss = screen.getByRole("button", { name: "Dismiss" })
    expect(dismiss).toHaveClass("min-h-8")

    fireEvent.click(dismiss)
    expect(screen.queryByTestId("agent-lesson-review-card")).not.toBeInTheDocument()
  })
})
