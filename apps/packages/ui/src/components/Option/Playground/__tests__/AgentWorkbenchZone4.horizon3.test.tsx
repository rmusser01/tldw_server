import React from "react"
import { describe, expect, it, vi, beforeEach } from "vitest"
import { render, screen, fireEvent, waitFor } from "@testing-library/react"
import { WorkbenchChangesPanel } from "../WorkbenchChangesPanel"
import { WorkbenchTerminalPanel } from "../WorkbenchTerminalPanel"
import { WorkbenchFleetPanel } from "../WorkbenchFleetPanel"
import { PlaygroundWorkspaceBindingBar } from "../PlaygroundWorkspaceBindingBar"
import { PlaygroundWorkbenchSlot } from "../PlaygroundWorkbenchSlot"
import { ConnectedFleetPanel } from "../PlaygroundAgentWorkbenchPanels"
import { buildChatWorkspaceRedirectTarget } from "@/routes/option-chat-workspace"
import { browserExecutionHost } from "@/services/execution-host/BrowserExecutionHostClient"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"

describe("Horizon 3.7 Zone 4 Agent Workbench Tabs & Route Consolidation", () => {
  beforeEach(() => {
    useAgentWorkbenchStore.getState().reset()
    browserExecutionHost.resetForTests()
    vi.restoreAllMocks()
  })

  it("hides Changes, Terminal, and Fleet tabs in calm default mode and reveals them when agent workbench is active", () => {
    const { rerender } = render(
      <PlaygroundWorkbenchSlot
        activeTab="inspect"
        onTabChange={vi.fn()}
        isDesktopViewport={true}
        hasCanvas={false}
        hasSideChat={false}
        hasAgentWorkbench={false}
        inspectContent={<div>Inspect body</div>}
        canvasContent={null}
        sideChatContent={null}
        changesContent={<div>Changes body</div>}
        terminalContent={<div>Terminal body</div>}
        fleetContent={<div>Fleet body</div>}
      />
    )
    expect(screen.getByTestId("playground-workbench-tab-inspect")).toBeTruthy()
    expect(screen.queryByTestId("playground-workbench-tab-changes")).toBeNull()
    expect(screen.queryByTestId("playground-workbench-tab-terminal")).toBeNull()
    expect(screen.queryByTestId("playground-workbench-tab-fleet")).toBeNull()

    rerender(
      <PlaygroundWorkbenchSlot
        activeTab="changes"
        onTabChange={vi.fn()}
        widthMode="wide"
        isDesktopViewport={true}
        hasCanvas={false}
        hasSideChat={false}
        hasAgentWorkbench={true}
        changesCount={2}
        inspectContent={<div>Inspect body</div>}
        canvasContent={null}
        sideChatContent={null}
        changesContent={<div>Changes body</div>}
        terminalContent={<div>Terminal body</div>}
        fleetContent={<div>Fleet body</div>}
      />
    )
    expect(screen.getByTestId("playground-workbench-tab-changes")).toBeTruthy()
    expect(screen.getByTestId("playground-workbench-tab-terminal")).toBeTruthy()
    expect(screen.getByTestId("playground-workbench-tab-fleet")).toBeTruthy()
    expect(screen.getByText("Changes body")).toBeTruthy()
    // Wide mode preserves >= 520px center-stage floor via max-w-[calc(100vw-520px)]
    expect(screen.getByTestId("playground-workbench-slot").className).toContain(
      "max-w-[calc(100vw-520px)]"
    )
  })

  it("renders per-turn diff, posts anchored hunk feedback, and surfaces 409 guarded undo conflict banner", async () => {
    const onAddFeedback = vi.fn()
    const onGuardedUndo = vi.fn().mockResolvedValue({
      conflict: true,
      conflictMessage: "File 'src/index.ts' was modified since the turn completed",
    })

    render(
      <WorkbenchChangesPanel
        turnDiffs={[
          {
            id: "diff-1",
            workspace_id: "ws-1",
            attempt_id: "att-1",
            root_path: "/repo",
            reverted: false,
            created_at: "2026-12-05T00:00:00Z",
            files: [
              {
                path: "src/index.ts",
                old_sha256: "oldsha",
                new_sha256: "newsha",
                patch:
                  "--- a/src/index.ts\n+++ b/src/index.ts\n@@ -1,1 +1,2 @@\n const a = 1\n+const b = 2\n",
                hunks: [{ index: 0, old_start: 1, old_count: 1, new_start: 1, new_count: 2 }],
                reverted: false,
              },
            ],
            feedback: [],
          },
        ]}
        onAddFeedback={onAddFeedback}
        onGuardedUndo={onGuardedUndo}
      />
    )

    expect(screen.getByTestId("workbench-changes-panel")).toHaveClass("text-caption")
    expect(screen.getByText("Turn changes")).toHaveClass("text-body")

    fireEvent.change(screen.getByLabelText("Hunk feedback comment"), {
      target: { value: "Export b as well" },
    })
    fireEvent.click(screen.getByRole("button", { name: "Comment" }))
    await waitFor(() =>
      expect(onAddFeedback).toHaveBeenCalledWith(
        expect.objectContaining({
          filePath: "src/index.ts",
          hunkIndex: 0,
          comment: "Export b as well",
        })
      )
    )

    fireEvent.click(screen.getByRole("button", { name: "Undo turn" }))
    await waitFor(() =>
      expect(screen.getByTestId("workbench-undo-conflict-banner")).toBeTruthy()
    )
    expect(onGuardedUndo).toHaveBeenCalledWith({
      workspaceId: "ws-1",
      attemptId: "att-1",
      paths: undefined,
      expectedNewSha256ByPath: { "src/index.ts": "newsha" },
    })
    expect(screen.getByText(/was modified since the turn completed/)).toBeTruthy()
  })

  it("preserves persistent PTY terminal scrollback across unmount/remount and shows User CLI owner authority", () => {
    useAgentWorkbenchStore.getState().upsertTerminal({
      terminalId: "pty-99",
      workspaceId: "ws-1",
      cwd: "/repo",
      authorityLane: "user_cli",
      cols: 120,
      rows: 32,
      running: true,
      exitCode: null,
      lastSeq: 1,
      scrollback: [
        {
          terminalId: "pty-99",
          workspaceId: "ws-1",
          seq: 1,
          data: "pytest: 58 passed\n",
          timestamp: 1000,
        },
      ],
    })

    const { unmount } = render(<WorkbenchTerminalPanel workspaceId="ws-1" />)
    expect(screen.getByTestId("workbench-terminal-panel")).toHaveClass("text-caption")
    expect(screen.getByText("Persistent Terminal")).toHaveClass("text-body")
    expect(screen.getByTestId("workbench-terminal-authority-badge").textContent).toContain(
      "User CLI (owner-only)"
    )
    const output = screen.getByTestId("workbench-terminal-output")
    expect(output).toHaveClass("font-mono", "leading-normal")
    expect(output.textContent).toContain("pytest: 58 passed")

    // Unmount simulating Zone 4 tab switch -> terminal stays alive in store & remounts cleanly!
    unmount()
    expect(useAgentWorkbenchStore.getState().terminalsById["pty-99"]?.running).toBe(true)

    render(<WorkbenchTerminalPanel workspaceId="ws-1" />)
    expect(screen.getByTestId("workbench-terminal-output").textContent).toContain(
      "pytest: 58 passed"
    )
  })

  it("displays Unknown for unpriced fleet spend, cancels individual children, and confirms worktree apply/discard", () => {
    const onCancelChild = vi.fn()
    const onApplyWorktree = vi.fn()
    const onDiscardWorktree = vi.fn()

    render(
      <WorkbenchFleetPanel
        parentSessionId="acp-parent-1"
        usage={{
          input_tokens: 1000,
          output_tokens: 500,
          cache_read_tokens: 300,
          cache_write_tokens: 100,
          child_tokens: 450,
          total_tokens: 1950,
          estimated_cost_usd: null,
        }}
        childrenRuns={[
          {
            child_id: "c1",
            parent_session_id: "acp-parent-1",
            child_session_id: "acp-c1",
            label: "Tests worker",
            status: "running",
            consent_scope: "child_isolated",
            used_tokens: 200,
            result_summary: "",
            created_at: "2026-12-05T00:00:00Z",
          },
          {
            child_id: "c2",
            parent_session_id: "acp-parent-1",
            child_session_id: "acp-c2",
            label: "Docs worker",
            status: "running",
            consent_scope: "child_isolated",
            used_tokens: 250,
            result_summary: "",
            created_at: "2026-12-05T00:00:00Z",
          },
        ]}
        worktrees={[
          {
            worktree_id: "wt-1",
            workspace_id: "ws-1",
            parent_session_id: "acp-parent-1",
            child_session_id: "acp-c1",
            branch_name: "tldw-subagent/wt-1",
            worktree_path: "/tmp/wt-1",
            base_commit: "abcdef1234567890",
            status: "active",
            patch: "+new line\n",
          },
        ]}
        onCancelChild={onCancelChild}
        onApplyWorktree={onApplyWorktree}
        onDiscardWorktree={onDiscardWorktree}
      />
    )

    expect(screen.getByTestId("workbench-fleet-panel")).toHaveClass("text-caption")
    expect(screen.getByText("Subagent Fleet & Worktrees")).toHaveClass("text-body")
    expect(screen.getByText("+new line")).toHaveClass("font-mono", "leading-normal")

    // Unknown cost (never $0.00!)
    expect(screen.getByTestId("workbench-fleet-cost").textContent).toBe("Unknown")

    // Cancel child 1 independently
    const cancelButtons = screen.getAllByRole("button", { name: "Cancel" })
    fireEvent.click(cancelButtons[0])
    expect(onCancelChild).toHaveBeenCalledWith("c1")

    // Two-step confirmed Apply to Workspace
    fireEvent.click(screen.getByRole("button", { name: "Apply to Workspace" }))
    expect(onApplyWorktree).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole("button", { name: "Confirm Apply" }))
    expect(onApplyWorktree).toHaveBeenCalledWith("wt-1", "abcdef1234567890")

    fireEvent.click(screen.getByRole("button", { name: "Discard" }))
    expect(onDiscardWorktree).toHaveBeenCalledWith("wt-1")
  })

  it("supports workspace binding, private scratch promotion, source staging, and /chat-workspace redirect target", () => {
    const onStartScratch = vi.fn()
    const onToggleSourceStage = vi.fn()
    render(
      <PlaygroundWorkspaceBindingBar
        workspaces={[{ id: "ws-alpha", name: "Alpha Repo", rootReady: true }]}
        activeWorkspaceId="ws-alpha"
        activeScratchId={null}
        sources={[
          { id: "src-1", title: "Architecture Spec.md", sourceType: "markdown", staged: true },
          { id: "src-2", title: "Benchmarks.csv", sourceType: "csv", staged: false },
        ]}
        onStartScratch={onStartScratch}
        onToggleSourceStage={onToggleSourceStage}
      />
    )

    expect(
      screen.getByRole("region", { name: "Workspace binding and staged sources" })
    ).toHaveClass("text-caption")
    expect(screen.getByText("Workspace Binding")).toHaveClass("text-body")
    expect(screen.getByTestId("workspace-binding-readiness").textContent).toBe("Bound & ready")
    fireEvent.click(screen.getByRole("button", { name: /Benchmarks\.csv/ }))
    expect(onToggleSourceStage).toHaveBeenCalledWith("src-2")

    // Route consolidation query preservation
    expect(buildChatWorkspaceRedirectTarget("?workspace=ws-alpha&chat=c-9")).toBe(
      "/chat?workspace=ws-alpha&chat=c-9&mode=workspace"
    )
    expect(buildChatWorkspaceRedirectTarget("")).toBe("/chat?mode=agent")
  })

  it("renders ConnectedFleetPanel without Zustand selector infinite loop when no session/workspace is active", () => {
    render(<ConnectedFleetPanel />)
    expect(screen.getByTestId("workbench-fleet-panel")).toBeTruthy()
    expect(screen.getByTestId("workbench-fleet-cost").textContent).toBe("Unknown")
  })
})
