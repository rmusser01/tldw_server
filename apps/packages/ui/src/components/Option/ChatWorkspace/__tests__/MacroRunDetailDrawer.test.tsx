import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  getChatMacroRun: vi.fn(),
  openChatMacroACPBranch: vi.fn(),
  owner: {
    ownerKey: "user:1" as string | null,
    serverScopeKey: "scope:1" as string | null,
    isCurrent: () => true
  }
}))

vi.mock("@/services/chat-macros", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/chat-macros")>()
  return {
    ...actual,
    getChatMacroRun: (...args: unknown[]) => mocks.getChatMacroRun(...args),
    openChatMacroACPBranch: (...args: unknown[]) => mocks.openChatMacroACPBranch(...args)
  }
})

vi.mock("@/hooks/useChatDraftOwner", () => ({
  useVerifiedChatOwner: () => mocks.owner
}))

import { MacroRunDetailDrawer } from "../MacroRunDetailDrawer"

const makeBranch = (overrides: Record<string, unknown> = {}) => ({
  branch_id: "b1",
  step_id: "summary",
  label: "Summary",
  output_name: "summary",
  status: "completed",
  attempt_count: 1,
  output: "Useful summary",
  retained: true,
  execution_strategy: "acp_fork",
  fallback_reason: null,
  retention_intent: true,
  retention_source: "explicit",
  acp_child_session_id: "acp-child-1",
  acp_root_session_id: "acp-child-1",
  acp_latest_session_id: "acp-child-1",
  acp_generation: 1,
  acp_history_revision: 2,
  acp_history_status: "saved",
  acp_runtime_status: "stopped",
  acp_history_expires_at: "2026-10-27T12:00:00Z",
  lifecycle_state: "saved",
  replay_eligible: true,
  permitted_actions: ["open_acp"],
  restore_boundary: "history_only",
  active_operation: null,
  ...overrides
})

const nativeRunDetail = {
  run: {
    run_id: "run-1",
    macro_name: "wrapup",
    macro_command: "wrapup",
    status: "completed",
    output_profile: "default"
  },
  branches: [
    makeBranch({
      branch_id: "b-native",
      execution_strategy: "chat_native",
      fallback_reason: "no_eligible_profile",
      acp_child_session_id: null,
      acp_root_session_id: null,
      acp_latest_session_id: null,
      acp_history_status: "none",
      acp_runtime_status: "not_created",
      lifecycle_state: "none",
      replay_eligible: false,
      permitted_actions: [],
      restore_boundary: null
    })
  ]
}

describe("MacroRunDetailDrawer", () => {
  beforeEach(() => {
    mocks.getChatMacroRun.mockReset()
    mocks.openChatMacroACPBranch.mockReset()
    mocks.owner = {
      ownerKey: "user:1",
      serverScopeKey: "scope:1",
      isCurrent: () => true
    }
    mocks.getChatMacroRun.mockResolvedValue({
      ok: true,
      status: 200,
      data: {
        run: {
          run_id: "run-1",
          macro_name: "wrapup",
          macro_command: "wrapup",
          status: "completed",
          output_profile: "default"
        },
        branches: [
          {
            branch_id: "b1",
            label: "Summary",
            status: "completed",
            output_name: "summary",
            output: "Useful summary"
          }
        ]
      }
    })
  })

  it("fetches run detail lazily when opened", async () => {
    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)

    await waitFor(() => expect(mocks.getChatMacroRun).toHaveBeenCalledWith("run-1"))
    expect(screen.getByRole("dialog", { name: "Macro run detail" })).toHaveClass("bg-surface")
    expect(screen.getByRole("button", { name: "Close macro run detail" })).toHaveClass("hover:bg-surface2")
    expect(await screen.findByText("Macro run detail")).toBeInTheDocument()
    expect(screen.getByText("completed")).toBeInTheDocument()
    expect(screen.getByText("Summary")).toBeInTheDocument()
    expect(screen.getByText("Useful summary")).toBeInTheDocument()
  })

  it("does not fetch when closed", () => {
    render(<MacroRunDetailDrawer runId="run-1" open={false} onClose={vi.fn()} />)

    expect(mocks.getChatMacroRun).not.toHaveBeenCalled()
  })

  it("redacts API and branch errors before rendering", async () => {
    mocks.getChatMacroRun.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: {
        run: {
          run_id: "run-1",
          macro_name: "wrapup",
          macro_command: "wrapup",
          status: "failed"
        },
        branches: [
          {
            branch_id: "b1",
            step_id: "summary",
            status: "failed",
            error: "provider rejected api_key=sk-live-secret-value"
          }
        ]
      }
    })

    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)

    expect(await screen.findByText(/provider rejected/)).toHaveTextContent(
      "provider rejected api_key=[redacted-secret]"
    )
    expect(screen.queryByText(/sk-live-secret-value/)).not.toBeInTheDocument()
  })

  it("redacts API failure text before storing it in UI state", async () => {
    mocks.getChatMacroRun.mockResolvedValueOnce({
      ok: false,
      status: 500,
      error: "Authorization: Bearer secret-token-value"
    })

    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "[redacted bearer token]"
    )
    expect(screen.queryByText(/secret-token-value/)).not.toBeInTheDocument()
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it("does not offer retained actions for native branches", async () => {
    mocks.getChatMacroRun.mockResolvedValue({
      ok: true,
      status: 200,
      data: nativeRunDetail
    })
    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)
    await screen.findByText("Branches")
    expect(screen.queryByRole("button", { name: "Open in ACP" })).toBeNull()
    expect(screen.getByText(/chat_native/)).toBeInTheDocument()
    expect(screen.getByText(/no_eligible_profile/)).toBeInTheDocument()
    expect(screen.queryByText("Saved")).toBeNull()
  })

  it("does not treat legacy retained=true with history none or non-terminal runs as openable", async () => {
    mocks.getChatMacroRun.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: {
        run: {
          run_id: "run-1",
          macro_name: "wrapup",
          macro_command: "wrapup",
          status: "running"
        },
        branches: [
          makeBranch({
            branch_id: "b-legacy",
            retained: true,
            acp_child_session_id: null,
            acp_latest_session_id: null,
            acp_history_status: "none",
            lifecycle_state: "none",
            permitted_actions: ["open_acp"]
          }),
          makeBranch({
            branch_id: "b-running",
            permitted_actions: ["open_acp"]
          })
        ]
      }
    })
    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)
    await screen.findByText("Branches")
    expect(screen.queryByRole("button", { name: "Open in ACP" })).toBeNull()
  })

  it("renders separate retention and cleanup/recovery indicators and disables unsafe open", async () => {
    mocks.getChatMacroRun.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: {
        run: {
          run_id: "run-1",
          macro_name: "wrapup",
          macro_command: "wrapup",
          status: "completed"
        },
        branches: [
          makeBranch({
            branch_id: "b-cleanup",
            label: "Cleanup Branch",
            acp_history_status: "saved",
            lifecycle_state: "cleanup_pending",
            active_operation: {
              operation_id: "op-stop",
              kind: "stop",
              state: "pending",
              runtime_state: "stopping",
              generation: 2
            }
          }),
          makeBranch({
            branch_id: "b-reopen",
            label: "Reopening Branch",
            acp_history_status: "saved",
            lifecycle_state: "cleanup_pending",
            active_operation: {
              operation_id: "op-reopen",
              kind: "reopen",
              state: "pending",
              runtime_state: "creating",
              generation: 3
            }
          }),
          makeBranch({
            branch_id: "b-expired",
            label: "Expired Branch",
            acp_history_status: "expired",
            lifecycle_state: "expired",
            replay_eligible: false
          }),
          makeBranch({
            branch_id: "b-recovery",
            label: "Recovery Branch",
            acp_history_status: "saved",
            lifecycle_state: "recovery_required",
            active_operation: {
              operation_id: "op-rec",
              kind: "reopen",
              state: "recovery_required",
              runtime_state: "unknown",
              generation: 4
            }
          })
        ]
      }
    })

    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)
    await screen.findByText("Cleanup Branch")

    expect(screen.getAllByText("Saved").length).toBeGreaterThanOrEqual(3)
    expect(screen.getByText("Cleanup Pending")).toBeInTheDocument()
    expect(screen.getByText("Opening in ACP…")).toBeInTheDocument()
    expect(screen.getByText("Expired")).toBeInTheDocument()
    expect(screen.getByText("Recovery Required")).toBeInTheDocument()
    const openButtons = screen.getAllByRole("button", { name: "Open in ACP" })
    expect(openButtons).toHaveLength(4)
    for (const btn of openButtons) {
      expect(btn).toBeDisabled()
    }
  })

  it("opens a saved branch using server session_id and shows history-only disclosure", async () => {
    const onOpenACPSession = vi.fn()
    mocks.getChatMacroRun.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: {
        run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
        branches: [makeBranch()]
      }
    })
    mocks.openChatMacroACPBranch.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: {
        status: "ready",
        operation_id: "op-1",
        run_id: "run-1",
        branch_id: "b1",
        session_id: "acp-restored-99",
        generation: 2,
        history_revision: 2,
        poll_url: "/api/v1/chat/macros/runs/run-1",
        restore_boundary: "history_only"
      }
    })

    render(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    expect(
      await screen.findByText(/history and lineage only/i)
    ).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Open in ACP" }))

    await waitFor(() => expect(onOpenACPSession).toHaveBeenCalledWith("acp-restored-99"))
    expect(mocks.openChatMacroACPBranch).toHaveBeenCalledTimes(1)
    expect(mocks.openChatMacroACPBranch).toHaveBeenCalledWith("run-1", "b1", {
      idempotency_key: expect.any(String),
      expected_generation: 1,
      expected_history_revision: 2
    })
  })

  it("reuses the exact same idempotency_key on uncertain failure retry", async () => {
    const onOpenACPSession = vi.fn()
    mocks.getChatMacroRun.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: {
        run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
        branches: [makeBranch()]
      }
    })
    mocks.openChatMacroACPBranch
      .mockResolvedValueOnce({
        ok: false,
        status: 503,
        error: "service unavailable"
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          status: "ready",
          operation_id: "op-2",
          run_id: "run-1",
          branch_id: "b1",
          session_id: "acp-restored-100",
          generation: 2,
          history_revision: 2,
          poll_url: "/api/v1/chat/macros/runs/run-1",
          restore_boundary: "history_only"
        }
      })

    render(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    fireEvent.click(await screen.findByRole("button", { name: "Open in ACP" }))

    const retryButton = await screen.findByRole("button", { name: "Retry Open" })
    fireEvent.click(retryButton)

    await waitFor(() => expect(onOpenACPSession).toHaveBeenCalledWith("acp-restored-100"))
    expect(mocks.openChatMacroACPBranch).toHaveBeenCalledTimes(2)
    const firstKey = mocks.openChatMacroACPBranch.mock.calls[0][2].idempotency_key
    const secondKey = mocks.openChatMacroACPBranch.mock.calls[1][2].idempotency_key
    expect(firstKey).toBeTruthy()
    expect(secondKey).toBe(firstKey)
  })

  it("polls run detail on 202 pending without calling open-acp again until ready", async () => {
    vi.useFakeTimers()
    const onOpenACPSession = vi.fn()
    mocks.getChatMacroRun
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [makeBranch()]
        }
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [
            makeBranch({
              acp_runtime_status: "creating",
              lifecycle_state: "cleanup_pending",
              active_operation: {
                operation_id: "op-pend",
                kind: "reopen",
                state: "pending",
                runtime_state: "creating",
                generation: 2
              }
            })
          ]
        }
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [
            makeBranch({
              acp_generation: 2,
              acp_latest_session_id: "acp-restored-polled",
              acp_runtime_status: "active",
              lifecycle_state: "active",
              active_operation: {
                operation_id: "op-pend",
                kind: "reopen",
                state: "completed",
                runtime_state: "active",
                generation: 2
              }
            })
          ]
        }
      })
    mocks.openChatMacroACPBranch.mockResolvedValueOnce({
      ok: true,
      status: 202,
      data: {
        status: "pending",
        operation_id: "op-pend",
        run_id: "run-1",
        branch_id: "b1",
        session_id: null,
        generation: 2,
        history_revision: 2,
        poll_url: "/api/v1/chat/macros/runs/run-1",
        restore_boundary: "history_only"
      }
    })

    render(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    await act(async () => {
      await Promise.resolve()
    })
    fireEvent.click(screen.getByRole("button", { name: "Open in ACP" }))
    await act(async () => {
      await Promise.resolve()
    })
    expect(screen.getByText("Opening in ACP…")).toBeInTheDocument()
    expect(onOpenACPSession).not.toHaveBeenCalled()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1100)
    })
    expect(onOpenACPSession).not.toHaveBeenCalled()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1100)
    })
    expect(onOpenACPSession).toHaveBeenCalledWith("acp-restored-polled")
    expect(mocks.openChatMacroACPBranch).toHaveBeenCalledTimes(1)
  })

  it("refreshes on 409 conflict, clears spent key, and requires an explicit fresh action", async () => {
    const onOpenACPSession = vi.fn()
    mocks.getChatMacroRun
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [makeBranch({ acp_generation: 1 })]
        }
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [makeBranch({ acp_generation: 2, acp_history_revision: 3 })]
        }
      })
    mocks.openChatMacroACPBranch.mockResolvedValueOnce({
      ok: false,
      status: 409,
      error: "stale_branch_generation",
      data: { detail: { code: "stale_branch_generation", message: "stale_branch_generation" } }
    })

    render(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    fireEvent.click(await screen.findByRole("button", { name: "Open in ACP" }))

    expect(await screen.findByText(/stale_branch_generation|updated on the server/i)).toBeInTheDocument()
    await waitFor(() => expect(mocks.getChatMacroRun).toHaveBeenCalledTimes(2))
    expect(mocks.openChatMacroACPBranch).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole("button", { name: "Retry Open" })).toBeNull()
    expect(onOpenACPSession).not.toHaveBeenCalled()
  })

  it("cancels pending polling and skips navigation when owner or workspace changes", async () => {
    vi.useFakeTimers()
    const onOpenACPSession = vi.fn()
    mocks.getChatMacroRun.mockResolvedValue({
      ok: true,
      status: 200,
      data: {
        run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
        branches: [
          makeBranch({
            acp_runtime_status: "active",
            acp_latest_session_id: "acp-stale-owner",
            active_operation: {
              operation_id: "op-race",
              kind: "reopen",
              state: "completed",
              runtime_state: "active",
              generation: 2
            }
          })
        ]
      }
    })
    mocks.openChatMacroACPBranch.mockResolvedValueOnce({
      ok: true,
      status: 202,
      data: {
        status: "pending",
        operation_id: "op-race",
        run_id: "run-1",
        branch_id: "b1",
        session_id: null,
        generation: 2,
        history_revision: 2,
        poll_url: "/api/v1/chat/macros/runs/run-1",
        restore_boundary: "history_only"
      }
    })

    const { rerender } = render(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    await act(async () => {
      await Promise.resolve()
    })
    fireEvent.click(screen.getByRole("button", { name: "Open in ACP" }))
    await act(async () => {
      await Promise.resolve()
    })

    mocks.owner = {
      ownerKey: "user:2",
      serverScopeKey: "scope:2",
      isCurrent: () => true
    }
    rerender(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000)
    })

    expect(onOpenACPSession).not.toHaveBeenCalled()
  })

  it("keeps disabled Open in ACP button and conflict alert visible when Stage 4 returns permitted_actions=[]", async () => {
    mocks.getChatMacroRun
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [
            makeBranch({
              branch_id: "b-cleanup",
              label: "Cleanup Branch",
              acp_history_status: "saved",
              lifecycle_state: "cleanup_pending",
              permitted_actions: []
            }),
            makeBranch({
              branch_id: "b-expired",
              label: "Expired Branch",
              acp_history_status: "expired",
              lifecycle_state: "expired",
              permitted_actions: []
            }),
            makeBranch({
              branch_id: "b-recovery",
              label: "Recovery Branch",
              acp_history_status: "saved",
              lifecycle_state: "recovery_required",
              permitted_actions: []
            }),
            makeBranch({
              branch_id: "b-open",
              label: "Openable Branch",
              acp_history_status: "saved",
              lifecycle_state: "saved",
              permitted_actions: ["open_acp"]
            })
          ]
        }
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [
            makeBranch({
              branch_id: "b-open",
              label: "Openable Branch",
              acp_history_status: "expired",
              lifecycle_state: "expired",
              permitted_actions: []
            })
          ]
        }
      })
    mocks.openChatMacroACPBranch.mockResolvedValueOnce({
      ok: false,
      status: 409,
      error: "history_expired",
      data: { detail: { code: "history_expired", message: "history_expired" } }
    })

    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)
    await screen.findByText("Openable Branch")

    const buttons = screen.getAllByRole("button", { name: "Open in ACP" })
    expect(buttons).toHaveLength(4)
    expect(buttons[0]).toBeDisabled()
    expect(buttons[1]).toBeDisabled()
    expect(buttons[2]).toBeDisabled()
    expect(buttons[3]).not.toBeDisabled()

    fireEvent.click(buttons[3])
    expect(await screen.findByRole("alert")).toHaveTextContent(/expired/i)
    expect(screen.getByRole("button", { name: "Open in ACP" })).toBeDisabled()
  })

  it("disables primary Open in ACP during uncertain_error and ignores stale lower-generation active poll rows", async () => {
    vi.useFakeTimers()
    const onOpenACPSession = vi.fn()
    mocks.getChatMacroRun
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [makeBranch({ acp_generation: 1 })]
        }
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [
            makeBranch({
              acp_generation: 1,
              acp_runtime_status: "active",
              acp_latest_session_id: "acp-stale-gen-1",
              lifecycle_state: "active",
              active_operation: {
                operation_id: "op-pend",
                kind: "reopen",
                state: "pending",
                runtime_state: "creating",
                generation: 2
              }
            })
          ]
        }
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [
            makeBranch({
              acp_generation: 2,
              acp_runtime_status: "active",
              acp_latest_session_id: "acp-fresh-gen-2",
              lifecycle_state: "active",
              active_operation: {
                operation_id: "op-pend",
                kind: "reopen",
                state: "completed",
                runtime_state: "active",
                generation: 2
              }
            })
          ]
        }
      })
    mocks.openChatMacroACPBranch
      .mockResolvedValueOnce({ ok: false, status: 503, error: "unavailable" })
      .mockResolvedValueOnce({
        ok: true,
        status: 202,
        data: {
          status: "pending",
          operation_id: "op-pend",
          run_id: "run-1",
          branch_id: "b1",
          session_id: null,
          generation: 2,
          history_revision: 2,
          poll_url: "/api/v1/chat/macros/runs/run-1",
          restore_boundary: "history_only"
        }
      })

    render(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    await act(async () => { await Promise.resolve() })
    fireEvent.click(screen.getByRole("button", { name: "Open in ACP" }))
    await act(async () => { await Promise.resolve() })

    expect(screen.getByRole("button", { name: "Open in ACP" })).toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Retry Open" }))
    await act(async () => { await Promise.resolve() })

    expect(mocks.openChatMacroACPBranch.mock.calls[0][2].idempotency_key).toBe(
      mocks.openChatMacroACPBranch.mock.calls[1][2].idempotency_key
    )

    // Poll #1 returns stale generation 1 even though active — must NOT navigate yet!
    await act(async () => { await vi.advanceTimersByTimeAsync(1100) })
    expect(onOpenACPSession).not.toHaveBeenCalled()

    // Poll #2 returns generation 2 — now navigates!
    await act(async () => { await vi.advanceTimersByTimeAsync(1100) })
    expect(onOpenACPSession).toHaveBeenCalledWith("acp-fresh-gen-2")
  })

  it("stops polling immediately on 403/404 run detail responses", async () => {
    vi.useFakeTimers()
    mocks.getChatMacroRun
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [makeBranch()]
        }
      })
      .mockResolvedValueOnce({
        ok: false,
        status: 403,
        error: "permission_denied",
        data: { detail: { code: "permission_denied", message: "permission_denied" } }
      })
    mocks.openChatMacroACPBranch.mockResolvedValueOnce({
      ok: true,
      status: 202,
      data: {
        status: "pending",
        operation_id: "op-403",
        run_id: "run-1",
        branch_id: "b1",
        session_id: null,
        generation: 2,
        history_revision: 2,
        poll_url: "/api/v1/chat/macros/runs/run-1",
        restore_boundary: "history_only"
      }
    })

    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)
    await act(async () => { await Promise.resolve() })
    fireEvent.click(screen.getByRole("button", { name: "Open in ACP" }))
    await act(async () => { await Promise.resolve() })
    await act(async () => { await vi.advanceTimersByTimeAsync(1100) })
    expect(screen.getByRole("alert")).toHaveTextContent(/permission/i)
    await act(async () => { await vi.advanceTimersByTimeAsync(5000) })
    expect(mocks.getChatMacroRun).toHaveBeenCalledTimes(2)
  })

  it("cancels pending open and clears stale detail when account switches during initial null owner resolution", async () => {
    const onOpenACPSession = vi.fn()
    let resolveOpen!: (value: unknown) => void
    let isOwnerCurrent = true
    mocks.owner = {
      ownerKey: null,
      serverScopeKey: null,
      isCurrent: () => isOwnerCurrent
    }
    mocks.getChatMacroRun.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: {
        run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
        branches: [makeBranch({ label: "Owner 1 Secret Branch" })]
      }
    })
    mocks.openChatMacroACPBranch.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveOpen = resolve
      })
    )

    const { rerender } = render(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    fireEvent.click(await screen.findByRole("button", { name: "Open in ACP" }))

    isOwnerCurrent = false
    mocks.owner = {
      ownerKey: "user:2",
      serverScopeKey: "scope:2",
      isCurrent: () => isOwnerCurrent
    }
    rerender(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    await act(async () => {
      resolveOpen({
        ok: true,
        status: 200,
        data: {
          status: "ready",
          operation_id: "op-late",
          run_id: "run-1",
          branch_id: "b1",
          session_id: "acp-owner-1",
          generation: 2,
          history_revision: 2,
          poll_url: "/api/v1/chat/macros/runs/run-1",
          restore_boundary: "history_only"
        }
      })
      await Promise.resolve()
    })
    expect(onOpenACPSession).not.toHaveBeenCalled()

    // Switching from established user:2 to user:3 clears stale detail immediately.
    mocks.getChatMacroRun.mockReturnValueOnce(new Promise(() => {}))
    mocks.owner = {
      ownerKey: "user:3",
      serverScopeKey: "scope:3",
      isCurrent: () => true
    }
    rerender(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    await waitFor(() => expect(screen.queryByText("Owner 1 Secret Branch")).toBeNull())
  })

  it("surfaces history_not_restorable conflict instead of navigating when 202 poll returns active + unavailable", async () => {
    vi.useFakeTimers()
    const onOpenACPSession = vi.fn()
    mocks.getChatMacroRun
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [makeBranch({ acp_generation: 1 })]
        }
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        data: {
          run: { run_id: "run-1", macro_name: "wrapup", macro_command: "wrapup", status: "completed" },
          branches: [
            makeBranch({
              acp_generation: 2,
              acp_latest_session_id: "acp-unavail-gen-2",
              acp_runtime_status: "active",
              acp_history_status: "unavailable",
              lifecycle_state: "unavailable",
              active_operation: {
                operation_id: "op-unavail",
                kind: "reopen",
                state: "completed",
                runtime_state: "active",
                generation: 2
              }
            })
          ]
        }
      })
    mocks.openChatMacroACPBranch.mockResolvedValueOnce({
      ok: true,
      status: 202,
      data: {
        status: "pending",
        operation_id: "op-unavail",
        run_id: "run-1",
        branch_id: "b1",
        session_id: null,
        generation: 2,
        history_revision: 2,
        poll_url: "/api/v1/chat/macros/runs/run-1",
        restore_boundary: "history_only"
      }
    })

    render(
      <MacroRunDetailDrawer
        runId="run-1"
        open
        onClose={vi.fn()}
        onOpenACPSession={onOpenACPSession}
      />
    )
    await act(async () => { await Promise.resolve() })
    fireEvent.click(screen.getByRole("button", { name: "Open in ACP" }))
    await act(async () => { await Promise.resolve() })
    await act(async () => { await vi.advanceTimersByTimeAsync(1100) })

    expect(onOpenACPSession).not.toHaveBeenCalled()
    expect(screen.getByRole("alert")).toHaveTextContent(/not restorable/i)
  })
})
