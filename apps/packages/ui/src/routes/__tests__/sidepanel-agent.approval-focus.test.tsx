import React from "react"
import { act, render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, expect, it, vi } from "vitest"
import type { AgentEvent, PendingApproval } from "@/services/agent/types"
import SidepanelAgent from "../sidepanel-agent"

const fixture = vi.hoisted(() => ({
  sendNativeMessage: vi.fn(),
  approve: vi.fn(),
  reject: vi.fn(),
  emit: null as ((event: AgentEvent) => void) | null
}))
vi.mock("wxt/browser", () => ({
  browser: { runtime: { sendNativeMessage: fixture.sendNativeMessage } }
}))
vi.mock("react-i18next", () => {
  const t = (_key: string, fallback: string) => fallback
  return { useTranslation: () => ({ t }) }
})
vi.mock("@plasmohq/storage/hook", async () => {
  const { useState } = await import("react")
  return { useStorage: (key: string, fallback: unknown) => useState(key === "agent:workspaces"
    ? [{ id: "sample", name: "Sample workspace", path: "/fixture/sample" }] : fallback) }
})
vi.mock("@/hooks/useWorkspaceHistory", () => ({
  useWorkspaceHistory: () => ({ recentWorkspaces: [], recordUsage: async () => {} }),
  useAutoSelectWorkspace: () => {}
}))
vi.mock("@/hooks/useSessionPersistence", () => ({
  useSessionPersistence: () => ({ sessions: [], saveCurrentSession: vi.fn(), saveCurrentSessionImmediate: async () => {} })
}))
vi.mock("@/services/agent/agent-loop", () => ({
  AgentLoop: class {
    constructor(_id: string, _task: string, _settings: unknown, emit: (event: AgentEvent) => void) {
      fixture.emit = emit
    }
    run() {}
    cancel() {}
    approvePending = fixture.approve
    rejectPending = fixture.reject
  }
}))

const approvals: PendingApproval[] = ["first", "second", "third"].map(toolCallId => ({
  toolCallId, toolName: "fs.write", args: { path: toolCallId }, tier: "individual", status: "pending"
}))

async function startSession() {
  const user = userEvent.setup()
  render(<SidepanelAgent />)
  await user.click(await screen.findByRole("button", { name: "Select Workspace" }))
  await user.click(await screen.findByText("Sample workspace"))
  await user.type(screen.getByRole("textbox"), "Review the workspace")
  await user.click(screen.getByRole("button", { name: "Send" }))
  expect(fixture.sendNativeMessage).toHaveBeenCalledWith("com.tldw.agent", expect.objectContaining({
    type: "mcp_request", payload: expect.objectContaining({ tool_name: "workspace.chdir", arguments: { path: "/fixture/sample" } })
  }))
  act(() => fixture.emit!({ type: "approval_needed", approvals }))
  return user
}

beforeEach(() => {
  vi.clearAllMocks()
  fixture.emit = null
  fixture.sendNativeMessage.mockImplementation(async (_host: string, request: { type: string }) =>
    request.type === "ping" ? { ok: true } : { ok: true, data: { ok: true } })
})

it("offers native setup on the extension when its host cannot answer", async () => {
  fixture.sendNativeMessage.mockRejectedValue(new Error("Native host not found"))
  render(<SidepanelAgent />)
  expect(await screen.findByRole("link", { name: "Setup" })).toBeVisible()
  expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
})

it("moves keyboard focus to the next approval, previous approval, then an enabled session control", async () => {
  const user = await startSession()
  const banner = within(screen.getByRole("region", { name: /pending approvals/i }))
  banner.getAllByRole("button", { name: "Reject", exact: true })[1].focus()
  await user.keyboard("{Enter}")
  expect(fixture.reject).toHaveBeenCalledWith(["second"])
  expect(banner.getAllByRole("button", { name: "Reject", exact: true })[1]).toHaveFocus()
  await user.keyboard("{Enter}")
  expect(fixture.reject).toHaveBeenCalledWith(["third"])
  expect(banner.getByRole("button", { name: "Reject", exact: true })).toHaveFocus()
  banner.getByRole("button", { name: "Approve", exact: true }).focus()
  await user.keyboard("{Enter}")
  expect(fixture.approve).toHaveBeenCalledWith(["first"])
  expect(screen.getByRole("textbox")).toBeDisabled()
  expect(screen.getByRole("button", { name: "Session History" })).toHaveFocus()
})

it("leaves unrelated focus alone on a background removal and does not move pointer focus to another approval", async () => {
  const user = await startSession()
  const history = screen.getByRole("button", { name: "Session History" })
  history.focus()
  act(() => fixture.emit!({ type: "approval_needed", approvals: approvals.slice(1) }))
  expect(history).toHaveFocus()
  await user.click(screen.getAllByRole("button", { name: "Approve", exact: true })[0])
  expect(fixture.approve).toHaveBeenCalledWith(["second"])
  expect(screen.getByRole("button", { name: "Approve", exact: true })).not.toHaveFocus()
})
