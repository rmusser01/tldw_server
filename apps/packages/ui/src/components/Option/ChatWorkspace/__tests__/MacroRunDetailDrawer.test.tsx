import { act, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  getChatMacroRun: vi.fn()
}))

vi.mock("@/services/chat-macros", () => ({
  getChatMacroRun: (...args: unknown[]) => mocks.getChatMacroRun(...args)
}))

import { MacroRunDetailDrawer } from "../MacroRunDetailDrawer"

describe("MacroRunDetailDrawer", () => {
  beforeEach(() => {
    mocks.getChatMacroRun.mockReset()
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

  it("ignores late responses and refuses details from a different run", async () => {
    let finish!: () => void
    mocks.getChatMacroRun.mockImplementationOnce(() => new Promise(resolve => {
      finish = () => resolve({ ok: false, status: 403, error: "private response" })
    }))
    const { rerender } = render(<MacroRunDetailDrawer runId="previous" open onClose={vi.fn()} />)
    rerender(<MacroRunDetailDrawer runId="new" open onClose={vi.fn()} />)
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load the macro run.")
    await act(async () => finish())
    expect(screen.getByRole("alert")).not.toHaveTextContent("permission")
    expect(screen.queryByText("Useful summary")).toBeNull()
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
          status: "failed", error_code: "token_cap_exceeded"
        },
        branches: [
          {
            branch_id: "b1",
            step_id: "summary",
            status: "failed",
            error_code: "private_branch_detail",
            error: "provider rejected api_key=sk-live-secret-value"
          }
        ]
      }
    })

    render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)

    expect(await screen.findByText(/shorter input/)).toBeVisible()
    expect(screen.getByText(/This branch did not finish/)).toBeVisible()
    expect(screen.queryByText(/private_branch_detail|provider rejected|token_cap_exceeded/)).toBeNull()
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
      "Could not load the macro run."
    )
    expect(screen.queryByText(/secret-token-value/)).not.toBeInTheDocument()
  })
})
