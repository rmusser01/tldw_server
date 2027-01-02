import React from "react"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import { describe, expect, it, vi, beforeEach } from "vitest"
import { act, render, screen, fireEvent, waitFor } from "@testing-library/react"
import { WorkbenchChangesPanel } from "../WorkbenchChangesPanel"
import { WorkbenchTerminalPanel } from "../WorkbenchTerminalPanel"
import { WorkbenchFleetPanel } from "../WorkbenchFleetPanel"
import { PlaygroundWorkspaceBindingBar } from "../PlaygroundWorkspaceBindingBar"
import { PlaygroundWorkbenchSlot } from "../PlaygroundWorkbenchSlot"
import { AgentWorkbenchApiClient, AgentWorkbenchApiError } from "@/services/tldw/domains/agent-workbench-api"
import { ConnectedChangesPanel, ConnectedFleetPanel, ConnectedWorkspaceBindingBar, ConnectedTerminalPanel } from "../PlaygroundAgentWorkbenchPanels"
import { buildChatWorkspaceRedirectTarget } from "@/routes/option-chat-workspace"
import { browserExecutionHost } from "@/services/execution-host/BrowserExecutionHostClient"
import { useAgentWorkbenchStore } from "@/store/agent-workbench"

const connection = vi.hoisted(() => ({ available: true, config: { serverUrl: "https://example.invalid" } }))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    config: connection.available ? connection.config : null
  })
}))

const snapshot = {
  id: "diff", workspace_id: "ws", attempt_id: "att", root_path: "/repo",
  reverted: false, created_at: "2026-12-05T00:00:00Z", feedback: [],
  files: ["a.ts", "b.ts"].map(path => ({
    path, old_sha256: "old", new_sha256: "new", patch: "", hunks: [], reverted: false
  }))
}

describe("Horizon 3.7 Zone 4 Agent Workbench Tabs & Route Consolidation", () => {
  it("waits for the workspace selector to be enabled before moving focus after promotion", () => {
    const props = {
      workspaces: [{ id: "ws", name: "Project" }],
      activeWorkspaceId: null, activeScratchId: "s", onPromoteScratch: vi.fn()
    }
    const { rerender } = render(<PlaygroundWorkspaceBindingBar {...props} />)
    const promote = screen.getByText("Promote")
    promote.focus()
    fireEvent.click(promote)
    const bound = { ...props, activeWorkspaceId: "ws", activeScratchId: null }
    rerender(<PlaygroundWorkspaceBindingBar {...bound} scratchPending />)
    expect(screen.getByRole("combobox")).toBeDisabled()
    rerender(<PlaygroundWorkspaceBindingBar {...bound} />)
    expect(screen.getByRole("combobox")).toHaveFocus()
  })

  it("keeps the current workspace when creation returns an incomplete binding", async () => {
    useAgentWorkbenchStore.getState().setActiveWorkspaceBinding({ workspaceId: "current" })
    vi.spyOn(AgentWorkbenchApiClient.prototype, "createScratchWorkspace").mockResolvedValue({
      scratch_id: "", root_path: "", session_key: "chat", expires_at: "", status: "active"
    })
    render(<ConnectedWorkspaceBindingBar sessionKey="chat" />)
    fireEvent.click(screen.getByText("Private Scratch"))
    expect(await screen.findByRole("alert")).toHaveTextContent("Check your workspaces")
    expect(screen.getByRole("combobox")).toHaveValue("current")
    expect(useAgentWorkbenchStore.getState().activeScratchId).toBeNull()
  })

  it("keeps scratch creation offline until the server can confirm a binding", () => {
    connection.available = false
    render(<ConnectedWorkspaceBindingBar sessionKey="chat" />)
    expect(screen.getByText("Private Scratch")).toBeDisabled()
    expect(screen.getByRole("status")).toHaveTextContent(/connect/i)
    expect(useAgentWorkbenchStore.getState().activeScratchId).toBeNull()
  })

  it("announces confirmed bindings and keeps the promotion name after a rejection", async () => {
    const api = AgentWorkbenchApiClient.prototype
    const create = vi.spyOn(api, "createScratchWorkspace")
      .mockRejectedValueOnce(new AgentWorkbenchApiError("private", 403))
      .mockResolvedValueOnce({
        scratch_id: "s", root_path: "/tmp/s", session_key: "chat", expires_at: "", status: "active"
      })
    const promote = vi.spyOn(api, "promoteScratchWorkspace")
      .mockRejectedValueOnce(new AgentWorkbenchApiError("private", 429))
      .mockResolvedValueOnce({
        scratch_id: "s", workspace_id: "ws", root_id: "r", root_path: "/tmp/s", status: "promoted"
      })
    render(<LiveAnnouncer><ConnectedWorkspaceBindingBar sessionKey="chat" /></LiveAnnouncer>)
    const start = screen.getByText("Private Scratch")
    start.focus()
    fireEvent.click(start)
    fireEvent.click(start)
    expect(start).toHaveAttribute("aria-busy", "true")
    expect(create).toHaveBeenCalledOnce()
    expect(await screen.findByRole("alert")).toHaveTextContent("permission")
    expect(useAgentWorkbenchStore.getState().agentModeEnabled).toBe(false)
    fireEvent.click(start)
    const input = await screen.findByLabelText("Promoted workspace name")
    expect(input).toHaveFocus()
    expect(screen.getByTestId("live-announcer-polite")).toHaveTextContent("Private scratch workspace ready")
    fireEvent.change(input, { target: { value: "  Project  " } })
    const save = screen.getByText("Promote")
    save.focus()
    fireEvent.click(save)
    fireEvent.click(save)
    expect(promote).toHaveBeenCalledOnce()
    expect(promote).toHaveBeenCalledWith("s", "Project")
    expect(await screen.findByRole("alert")).toHaveTextContent("Wait a moment")
    expect(screen.getByRole("alert")).not.toHaveTextContent("private")
    expect(input).toHaveValue("  Project  ")
    expect(save).toHaveFocus()
    fireEvent.click(save)
    await waitFor(() => expect(screen.getByRole("combobox")).toHaveValue("ws"))
    expect(screen.getByRole("combobox")).toHaveFocus()
    expect(screen.getByTestId("live-announcer-polite")).toHaveTextContent("Workspace promoted")
    expect(useAgentWorkbenchStore.getState().activeScratchId).toBeNull()
  })

  it("ignores scratch creation after switching chats", async () => {
    vi.spyOn(AgentWorkbenchApiClient.prototype, "createScratchWorkspace").mockResolvedValue({
      scratch_id: "old", root_path: "/tmp/s", session_key: "old", expires_at: "", status: "active"
    })
    const { rerender } = render(<ConnectedWorkspaceBindingBar sessionKey="old" />)
    fireEvent.click(screen.getByText("Private Scratch"))
    rerender(<ConnectedWorkspaceBindingBar sessionKey="new" />)
    await act(async () => {})
    expect(useAgentWorkbenchStore.getState().activeScratchId).toBeNull()
    expect(screen.getByText("Private Scratch")).toBeEnabled()
  })

  it.each([
    ["Cancel", "cancelFleetChild"],
    ["View Diff", "diffWorkspaceWorktree"],
    ["Discard", "discardWorkspaceWorktree"],
    ["Confirm Apply", "applyWorkspaceWorktree"]
  ] as const)("makes a rejected %s retryable without leaking server text", async (label, method) => {
    seedFleet()
    vi.spyOn(AgentWorkbenchApiClient.prototype, method).mockRejectedValue(new AgentWorkbenchApiError("private", 403))
    render(<ConnectedFleetPanel />)
    if (label === "Confirm Apply") fireEvent.click(screen.getByText("Apply to Workspace"))
    fireEvent.click(screen.getByText(label))
    expect(await screen.findByRole("alert")).toHaveTextContent("permission")
    expect(screen.getByRole("alert")).not.toHaveTextContent("private")
    expect(screen.getByText(label)).not.toHaveAttribute("aria-disabled", "true")
  })

  it("does not restore a stale worktree after a late comparison", async () => {
    seedFleet()
    const original = useAgentWorkbenchStore.getState().worktreesByWorkspaceId.ws[0]
    vi.spyOn(AgentWorkbenchApiClient.prototype, "diffWorkspaceWorktree").mockResolvedValue(original)
    render(<ConnectedFleetPanel />)
    fireEvent.click(screen.getByText("View Diff"))
    useAgentWorkbenchStore.getState().setWorktrees("ws", [{ ...original, status: "discarded" }])
    await waitFor(() => expect(screen.getByText(/Status: discarded/)).toBeVisible())
    expect(screen.queryByText("View Diff")).toBeNull()
  })

  function seedFleet() {
    const store = useAgentWorkbenchStore.getState()
    store.setActiveSessionId("s")
    store.setActiveWorkspaceBinding({ workspaceId: "ws" })
    store.setFleetChildren("s", [{
      child_id: "c", parent_session_id: "s", child_session_id: "child",
      label: "Worker", status: "running", consent_scope: "child_isolated",
      used_tokens: 0, result_summary: "", created_at: "2026-12-05T00:00:00Z"
    }])
    store.setWorktrees("ws", [{
      worktree_id: "w", workspace_id: "ws", parent_session_id: "s",
      child_session_id: "child", branch_name: "branch", worktree_path: "/tmp/w",
      base_commit: "abc", status: "active"
    }])
  }

  it("retains rejected instructions and preserves edits during a successful retry", async () => {
    seedFleet()
    let finish!: () => void
    const steer = vi.spyOn(AgentWorkbenchApiClient.prototype, "steerFleetChild")
      .mockRejectedValueOnce(new AgentWorkbenchApiError("private", 429))
      .mockImplementationOnce(() => new Promise(resolve => { finish = () => resolve({}) }))
    render(<ConnectedFleetPanel />)
    const input = screen.getByRole("textbox")
    const send = screen.getByRole("button", { name: "Steer" })
    fireEvent.change(input, { target: { value: "check tests" } })
    fireEvent.click(send)
    expect(input).toHaveValue("check tests")
    expect(await screen.findByRole("alert")).toHaveTextContent("Wait a moment")
    expect(screen.getByRole("alert")).not.toHaveTextContent("private")
    fireEvent.click(send)
    fireEvent.click(send)
    expect(send).toHaveAttribute("aria-busy", "true")
    expect(steer).toHaveBeenCalledTimes(2)
    fireEvent.change(input, { target: { value: "next" } })
    finish()
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("queued"))
    expect(input).toHaveValue("next")
  })

  it("keeps confirmed worktree state when the list cannot refresh", async () => {
    seedFleet()
    vi.spyOn(AgentWorkbenchApiClient.prototype, "applyWorkspaceWorktree")
      .mockResolvedValue({ worktree_id: "w", status: "applied", patch_bytes: 12 })
    vi.spyOn(AgentWorkbenchApiClient.prototype, "listWorkspaceWorktrees")
      .mockRejectedValue(new Error("private"))
    render(<ConnectedFleetPanel />)
    fireEvent.click(screen.getByText("Apply to Workspace"))
    fireEvent.click(screen.getByText("Confirm Apply"))
    expect(await screen.findByRole("alert")).toHaveTextContent(/applied.*refresh/i)
    expect(screen.getByText(/Status: applied/)).toBeVisible()
    expect(screen.queryByText("Apply to Workspace")).toBeNull()
  })

  it("disables disconnected actions and explains how to reconnect", () => {
    seedFleet()
    connection.available = false
    render(<ConnectedFleetPanel />)
    expect(screen.getByText("Cancel")).toBeDisabled()
    expect(screen.getByText("Discard")).toBeDisabled()
    expect(screen.getByRole("status")).toHaveTextContent(/connect/i)
  })

  beforeEach(() => {
    useAgentWorkbenchStore.getState().reset()
    browserExecutionHost.resetForTests()
    vi.restoreAllMocks()
    connection.available = true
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
    expect(screen.getByText("File changes")).toHaveClass("text-body")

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

    fireEvent.click(screen.getByRole("button", { name: "Undo edits from this attempt" }))
    await waitFor(() =>
      expect(screen.getByTestId("workbench-undo-conflict-banner")).toBeTruthy()
    )
    expect(onGuardedUndo).toHaveBeenCalledWith({
      workspaceId: "ws-1",
      attemptId: "att-1",
      paths: undefined,
      expectedNewSha256ByPath: { "src/index.ts": "newsha" },
    })
    expect(screen.getByText(/A file changed after the agent finished/)).toBeTruthy()
  })

  it("replaces raw undo details with recovery specific to the selected file", async () => {
    const undo = vi.fn()
      .mockRejectedValueOnce(new AgentWorkbenchApiError("private path", 409, "file_modified_since_turn"))
      .mockRejectedValueOnce(new AgentWorkbenchApiError("private account", 403))
    render(<WorkbenchChangesPanel turnDiffs={[snapshot]} onGuardedUndo={undo} />)
    fireEvent.click(screen.getByRole("button", { name: "Undo file" }))
    expect(await screen.findByRole("alert")).toHaveTextContent(/Review/)
    expect(screen.getByRole("alert")).not.toHaveTextContent(/private|409|file_modified/)
    fireEvent.click(screen.getByRole("button", { name: "b.ts" }))
    expect(screen.queryByRole("alert")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Undo file" }))
    expect(await screen.findByRole("alert")).toHaveTextContent(/permission/)
    expect(screen.getByRole("alert")).not.toHaveTextContent("private")
  })

  it("retains failed feedback for retry and distinguishes a saved comment from a failed refresh", async () => {
    useAgentWorkbenchStore.getState().setTurnDiff(snapshot)
    const api = AgentWorkbenchApiClient.prototype
    const send = vi.spyOn(api, "addTurnDiffFeedback")
      .mockRejectedValueOnce(new AgentWorkbenchApiError("private", 429))
      .mockResolvedValueOnce({ id: "comment" })
    vi.spyOn(api, "getTurnDiff").mockRejectedValue(new Error("private refresh error"))
    render(<ConnectedChangesPanel />)
    const input = screen.getByLabelText("Hunk feedback comment")
    fireEvent.change(input, { target: { value: "Review this" } })
    const submit = screen.getByRole("button", { name: "Comment" })
    fireEvent.click(submit)
    expect(await screen.findByRole("alert")).toHaveTextContent("Wait a moment")
    expect(input).toHaveValue("Review this")
    expect(screen.getByRole("alert")).not.toHaveTextContent("private")
    fireEvent.click(submit)
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/Comment saved.*refresh/))
    expect(screen.queryByRole("alert")).toBeNull()
    expect(input).toHaveValue("")
    expect(send).toHaveBeenCalledTimes(2)
  })

  it("keeps a pending draft with its file and ignores duplicate submissions", async () => {
    let finish!: () => void
    const send = vi.fn(() => new Promise<void>(resolve => { finish = resolve }))
    render(<WorkbenchChangesPanel turnDiffs={[snapshot]} onAddFeedback={send} />)
    const input = screen.getByLabelText("Hunk feedback comment")
    const submit = screen.getByRole("button", { name: "Comment" })
    fireEvent.change(input, { target: { value: "First" } })
    fireEvent.click(submit)
    fireEvent.click(submit)
    expect(send).toHaveBeenCalledOnce()
    fireEvent.click(screen.getByRole("button", { name: "b.ts" }))
    expect(input).toHaveValue("")
    fireEvent.change(input, { target: { value: "Second" } })
    finish()
    await waitFor(() => expect(submit).not.toHaveAttribute("aria-disabled", "true"))
    expect(input).toHaveValue("Second")
    expect(screen.queryByText("Comment saved.")).toBeNull()
  })

  it("keeps focus available and leaves a newer edit intact while posting", async () => {
    let finish!: () => void
    const send = vi.fn(() => new Promise<void>(resolve => { finish = resolve }))
    render(<WorkbenchChangesPanel turnDiffs={[snapshot]} onAddFeedback={send} />)
    const input = screen.getByLabelText("Hunk feedback comment")
    fireEvent.change(input, { target: { value: "First" } })
    const submit = screen.getByRole("button", { name: "Comment" })
    submit.focus()
    fireEvent.click(submit)
    expect(submit).toHaveAttribute("aria-busy", "true")
    expect(submit).toHaveFocus()
    fireEvent.change(input, { target: { value: "Next" } })
    finish()
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Comment saved."))
    expect(input).toHaveValue("Next")
    expect(submit).not.toHaveAttribute("aria-busy", "true")
  })

  it("does not accept writes without a connection", () => {
    connection.available = false
    useAgentWorkbenchStore.getState().setTurnDiff(snapshot)
    render(<ConnectedChangesPanel />)
    fireEvent.change(screen.getByLabelText("Hunk feedback comment"), { target: { value: "Draft" } })
    expect(screen.getByRole("button", { name: "Comment" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Undo edits from this attempt" })).toBeDisabled()
    expect(screen.getByText(/Connect to the server/)).toBeTruthy()
  })

  it("reports an accepted undo even if reloading the diff fails", async () => {
    useAgentWorkbenchStore.getState().setTurnDiff(snapshot)
    const api = AgentWorkbenchApiClient.prototype
    vi.spyOn(api, "undoTurnDiff").mockResolvedValue({ attempt_id: "att", reverted_paths: ["a.ts"] })
    vi.spyOn(api, "getTurnDiff").mockRejectedValue(new Error("private"))
    render(<ConnectedChangesPanel />)
    fireEvent.click(screen.getByRole("button", { name: "Undo file" }))
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/Undo completed.*refresh/))
    expect(screen.queryByRole("alert")).toBeNull()
    expect(screen.getByRole("button", { name: "Undo file" })).toBeDisabled()
  })

  it("offers retry instead of reporting an empty workspace after terminal discovery fails", async () => {
    useAgentWorkbenchStore.getState().setActiveWorkspaceBinding({ workspaceId: "ws" })
    const list = vi.spyOn(AgentWorkbenchApiClient.prototype, "listWorkspaceTerminals")
      .mockRejectedValueOnce(new AgentWorkbenchApiError("private", 403))
      .mockResolvedValueOnce({ workspace_id: "ws", terminals: [] })
    render(<ConnectedTerminalPanel />)
    expect(screen.getByRole("status")).toHaveTextContent("Loading terminals")
    expect(await screen.findByRole("alert")).toHaveTextContent("permission")
    expect(screen.queryByText(/No active terminal/)).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(await screen.findByText(/No active terminal/)).toBeTruthy()
    expect(list).toHaveBeenCalledTimes(2)
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("does not offer a disconnected workspace as an empty terminal list", () => {
    connection.available = false
    useAgentWorkbenchStore.getState().setActiveWorkspaceBinding({ workspaceId: "ws" })
    render(<ConnectedTerminalPanel />)
    expect(screen.getByRole("button", { name: "New Terminal" })).toBeDisabled()
    expect(screen.getByRole("status")).toHaveTextContent(/Connect to the server/)
    expect(screen.queryByText(/No active terminal/)).toBeNull()
  })

  it("guards pending terminal creation and announces a rejection without backend details", async () => {
    let fail!: () => void
    const create = vi.fn(() => new Promise<null>((_, reject) => {
      fail = () => reject(new AgentWorkbenchApiError("private", 429))
    }))
    render(<WorkbenchTerminalPanel workspaceId="ws" onCreateTerminal={create} />)
    const start = screen.getByRole("button", { name: "New Terminal" })
    fireEvent.click(start)
    fireEvent.click(start)
    expect(create).toHaveBeenCalledOnce()
    expect(start).toHaveAttribute("aria-busy", "true")
    fail()
    expect(await screen.findByRole("alert")).toHaveTextContent("Wait a moment")
    expect(screen.getByRole("alert")).not.toHaveTextContent("private")
    expect(start).not.toHaveAttribute("aria-disabled", "true")
  })

  it("keeps a rejected close attached and reports incomplete cleanup without leaking warnings", async () => {
    const hostClose = vi.spyOn(browserExecutionHost, "closeTerminal").mockImplementation(() => {})
    vi.spyOn(browserExecutionHost, "attachTerminal").mockReturnValue(() => {})
    useAgentWorkbenchStore.getState().upsertTerminal({ workspaceId: "ws", terminalId: "one" })
    const close = vi.fn()
      .mockRejectedValueOnce(new AgentWorkbenchApiError("private", 401))
      .mockResolvedValueOnce({ closed: true, cleanup_complete: false, warning: "private warning" })
    render(<WorkbenchTerminalPanel workspaceId="ws" onCloseTerminal={close} />)
    const button = screen.getByRole("button", { name: "Close Terminal" })
    fireEvent.click(button)
    expect(await screen.findByRole("alert")).toHaveTextContent("Sign in again")
    expect(hostClose).not.toHaveBeenCalled()
    expect(screen.getByLabelText("Terminal command input")).toBeEnabled()
    fireEvent.click(button)
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/check running processes/i))
    expect(screen.getByRole("alert")).not.toHaveTextContent("private")
    expect(screen.getByLabelText("Terminal command input")).toBeDisabled()
    expect(screen.queryByText(/Connected \(/)).toBeNull()
  })

  it("returns keyboard focus after a confirmed close and reports failed interrupts", async () => {
    vi.spyOn(browserExecutionHost, "attachTerminal").mockReturnValue(() => {})
    vi.spyOn(browserExecutionHost, "closeTerminal").mockImplementation(() => {})
    vi.spyOn(browserExecutionHost, "sendTerminalSignal").mockReturnValue(false)
    useAgentWorkbenchStore.getState().upsertTerminal({ workspaceId: "ws", terminalId: "one" })
    render(<WorkbenchTerminalPanel workspaceId="ws" onCreateTerminal={vi.fn()}
      onCloseTerminal={async () => ({ closed: true, cleanup_complete: true })} />)
    fireEvent.click(screen.getByRole("button", { name: "SIGINT" }))
    expect(screen.getByRole("alert")).toHaveTextContent("Interrupt not sent")
    const close = screen.getByRole("button", { name: "Close Terminal" })
    close.focus()
    fireEvent.click(close)
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Terminal closed."))
    expect(screen.getByRole("button", { name: "New Terminal" })).toHaveFocus()
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("keeps unsent drafts and warnings on their original terminal", () => {
    vi.spyOn(browserExecutionHost, "attachTerminal").mockReturnValue(() => {})
    vi.spyOn(browserExecutionHost, "sendTerminalInput").mockReturnValue(false)
    const store = useAgentWorkbenchStore.getState()
    for (const terminalId of ["one", "two"]) store.upsertTerminal({ workspaceId: "ws", terminalId })
    render(<WorkbenchTerminalPanel workspaceId="ws" />)
    const input = screen.getByLabelText("Terminal command input")
    fireEvent.change(input, { target: { value: "draft" } })
    fireEvent.click(screen.getByRole("button", { name: "Run" }))
    expect(input).toHaveValue("draft")
    expect(screen.getByRole("alert")).toHaveTextContent(/not sent/i)
    fireEvent.click(screen.getByRole("button", { name: /two/ }))
    expect(input).toHaveValue("")
    expect(screen.queryByRole("alert")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: /one/ }))
    expect(input).toHaveValue("draft")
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
