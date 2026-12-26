// @vitest-environment jsdom
import React from "react"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"
import { ApprovalBanner } from "@/components/Agent/ApprovalBanner"
import { ToolCallLog } from "@/components/Agent/ToolCallLog"
import { ToolCallBlock } from "../ToolCallBlock"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string }) =>
      typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
  })
}))

const prefix = (length: number) => "**literal**".padEnd(length - 1, "x") + "👩🏽‍💻"
const call = (name: string, args: Record<string, string>) => ({
  id: "tool-1", type: "function" as const, function: { name, arguments: JSON.stringify(args) }
})

it.each([
  ["git_commit", "message", 40],
  ["exec_run", "command", 50]
] as const)("keeps %s literal and exposes the complete arguments on Enter", async (name, key, limit) => {
  const user = userEvent.setup()
  const args = { [key]: prefix(limit) + "tail" }
  const tool = call(name, args)
  render(<ToolCallBlock toolCalls={[tool]} results={[{ tool_call_id: tool.id, content: prefix(200) + "end" }]} />)
  const trigger = screen.getByRole("button")
  expect(trigger).toHaveTextContent(prefix(limit) + "…")
  await user.tab()
  await user.keyboard("{Enter}")
  expect(trigger).toHaveAttribute("aria-expanded", "true")
  expect(screen.getByText(/tail/).textContent).toBe(JSON.stringify(args, null, 2))
  expect(screen.getByText(prefix(200) + "…")).toBeInTheDocument()
})

it("clips commit and JSON result previews in the log without changing expanded data", () => {
  const args = { message: prefix(50) + "tail" }
  const result = { text: prefix(100 - '{"text":"'.length) + "end" }
  render(<ToolCallLog expandedIds={new Set(["one"])} entries={[{
    id: "one", toolCall: call("git_commit", args), status: "complete", timestamp: new Date(0), result
  }]} />)
  const trigger = screen.getByRole("button")
  expect(trigger).toHaveTextContent('"' + prefix(50) + '…"')
  expect(trigger).toHaveTextContent('{"text":"' + prefix(91) + "…")
  expect(screen.getByText(/tail/).textContent).toBe(JSON.stringify(args, null, 2))
  expect(screen.getByText(/end/).textContent).toBe(JSON.stringify(result, null, 2))
})

it("keeps approval previews readable for commits and other tool arguments", () => {
  const pending = { tier: "batch", status: "pending" } as const
  render(<ApprovalBanner expanded onApprove={vi.fn()} onReject={vi.fn()} approvals={[
    { ...pending, toolCallId: "a", toolName: "git.commit", args: { message: prefix(40) + "tail" } },
    { ...pending, toolCallId: "b", toolName: "other", args: { text: prefix(41) + "tail" } }
  ]} />)
  expect(screen.getByText('"' + prefix(40) + '…"')).toBeInTheDocument()
  expect(screen.getByText('{"text":"' + prefix(41) + "…")).toBeInTheDocument()
})
