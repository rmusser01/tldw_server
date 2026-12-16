// @vitest-environment jsdom
import React from "react"
import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import { createDefaultActorSettings } from "@/types/actor"
import { ActorTokens } from "../ActorTokens"
import { LorebookDebugPanel } from "../LorebookDebugPanel"

const { writeText, exportLog, message } = vi.hoisted(() => ({
  writeText: vi.fn<(text: string) => Promise<void>>(),
  exportLog: vi.fn(),
  message: { success: vi.fn(), error: vi.fn() }
}))

vi.mock("antd", () => ({ message }))
vi.mock("@tanstack/react-query", () => ({ useQuery: () => ({ isFetching: false }) }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { getChatLorebookDiagnostics: exportLog }
}))

beforeEach(() => {
  vi.clearAllMocks()
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } })
})

afterEach(() => {
  Reflect.deleteProperty(navigator, "clipboard")
})

function renderToken() {
  const settings = createDefaultActorSettings()
  settings.aspects = settings.aspects.slice(0, 1)
  render(<LiveAnnouncer><ActorTokens settings={settings} /></LiveAnnouncer>)
  return screen.getByRole("button", { name: "Copy" })
}

it("reports a copy only once the clipboard accepts the token", async () => {
  let finish!: () => void
  writeText.mockReturnValueOnce(new Promise<void>(resolve => { finish = resolve }))
  const button = renderToken()
  fireEvent.click(button)
  expect(writeText).toHaveBeenCalledWith("[[actor_user_role]]")
  expect(button).toHaveTextContent("Copy")
  expect(message.success).not.toHaveBeenCalled()
  finish()
  const region = screen.getByTestId("live-announcer-polite")
  expect(await within(region).findByText("Token copied to clipboard")).toBeInTheDocument()
  expect(message.success).toHaveBeenCalledExactlyOnceWith(region.textContent)
  expect(button).toHaveTextContent("Copied")
  expect(screen.getByTestId("live-announcer-assertive")).toBeEmptyDOMElement()
})

it("keeps Copy available and announces a failed write once", async () => {
  writeText.mockRejectedValueOnce(new Error("private clipboard detail"))
  const button = renderToken()
  fireEvent.click(button)
  const region = screen.getByTestId("live-announcer-assertive")
  expect(await within(region).findByText("Failed to copy token")).toBeInTheDocument()
  expect(message.error).toHaveBeenCalledExactlyOnceWith(region.textContent)
  expect(button).toHaveTextContent("Copy")
  expect(message.success).not.toHaveBeenCalled()
})

it("ignores a late write after a newer copy fails", async () => {
  let finish!: () => void
  writeText.mockReturnValueOnce(new Promise<void>(resolve => { finish = resolve }))
    .mockRejectedValueOnce(new Error("denied"))
  const button = renderToken()
  fireEvent.click(button)
  fireEvent.click(button)
  await screen.findByText("Failed to copy token")
  await act(async () => { finish() })
  expect(button).toHaveTextContent("Copy")
  expect(message.success).not.toHaveBeenCalled()
  expect(screen.getByTestId("live-announcer-polite")).toBeEmptyDOMElement()
})

it.each([
  ["request_config_scope_changed", "The active server or account changed. Reopen the page and try again."],
  ["private backend detail", "Try again."]
])("announces safe recovery for a failed lorebook export (%s)", async (reason, hint) => {
  exportLog.mockRejectedValueOnce(new Error(reason))
  render(
    <LiveAnnouncer>
      <LorebookDebugPanel serverChatId="chat" settingsFingerprint="test" />
    </LiveAnnouncer>
  )
  fireEvent.click(screen.getByRole("button", { name: /Lorebook debug/i }))
  const button = screen.getByRole("button", { name: "Export log" })
  fireEvent.click(button)
  const region = screen.getByTestId("live-announcer-assertive")
  const copy = "Could not export the lorebook log. " + hint
  expect(await within(region).findByText(copy)).toBeInTheDocument()
  expect(message.error).toHaveBeenCalledExactlyOnceWith(copy)
  expect(button).toBeEnabled()
})
