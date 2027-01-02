import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { MemoryRouter } from "react-router-dom"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import scene from "./lighthouse.jsonl?raw"
import { TranscriptImport } from "../TranscriptImport"

const state = vi.hoisted(() => ({
  request: vi.fn(), list: vi.fn(), current: true, scope: { config: { serverUrl: "https://test.invalid", authMode: "multi-user" }, userId: "7" }
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: state.request }))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: { listAllCharacters: state.list } }))
vi.mock("@/hooks/useChatDraftOwner", () => ({
  useVerifiedChatOwner: () => ({ requestScope: state.scope, ownerKey: "account-seven", isCurrent: () => state.current })
}))
const models = [{ model: "local-test", provider: "local-llm", is_configured: true }]
const renderImport = () => render(<MemoryRouter><TranscriptImport models={models} autoOpen onSaved={vi.fn()} /></MemoryRouter>)
beforeEach(() => {
  state.current = true
  state.list.mockResolvedValue([{ id: 5, name: "Captain Rowan" }])
})
afterEach(() => { vi.clearAllMocks() })

async function review() {
  renderImport()
  await screen.findByRole("option", { name: "Captain Rowan" })
  fireEvent.change(screen.getByLabelText("Character for this copy"), { target: { value: "5" } })
  fireEvent.change(screen.getByLabelText("Model for future replies"), { target: { value: (screen.getByRole("option", { name: /local-test/ }) as HTMLOptionElement).value } })
  fireEvent.change(screen.getByLabelText("SillyTavern JSONL file"), { target: { files: [new File([scene], "Lighthouse.jsonl")] } })
  await screen.findByText(/chat_metadata\.authors_note/)
}
it("previews exact speaker mapping and losses before saving, reuses ids after failure, and offers the native return link", async () => {
  await review()
  expect(screen.getByText(/Kit.*future.*user/i)).toBeInTheDocument()
  expect(screen.getByText(/Rowan.*Captain Rowan/)).toBeInTheDocument()
  fireEvent.click(screen.getByRole("button", { name: "Read transcript" }))
  expect(screen.getByText("The beacon is dark.")).toBeInTheDocument()
  expect(screen.getByText("Nothing stirs.")).toBeInTheDocument()
  const save = screen.getByRole("button", { name: "Import a new copy" })
  expect(save).toBeDisabled()
  expect(state.request).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole("checkbox"))
  state.request.mockRejectedValueOnce(new Error("Connection interrupted"))
  fireEvent.click(save)
  await screen.findByRole("alert")
  expect(screen.queryByRole("link", { name: "Open imported chat" })).toBeNull()
  const request = state.request.mock.calls[0][0]
  expect(request.path).toBe("/api/v1/chats/import")
  expect(request.headers["X-TLDW-Expected-User-ID"]).toBe("7")
  expect(request.body.roleplay_setup).toEqual({ provider: "local-llm", model: "local-test", player_name: "Kit" })
  expect(request.body.character_id).toBe(5)
  state.request.mockResolvedValueOnce({ id: request.body.id, resume_eligible: true, character_id: 5, tail: { message_id: request.body.messages.at(-1).id } })
  fireEvent.click(save)
  const link = await screen.findByRole("link", { name: "Open imported chat" })
  expect(link).toHaveAttribute("href", "/chat?chat=" + request.body.id)
  expect(state.request.mock.calls[1][0].body).toEqual(request.body)
  expect(screen.queryByRole("button", { name: "Import a new copy" })).toBeNull()
})

it("does not write when a verified account changes after the file review", async () => {
  await review()
  fireEvent.click(screen.getByRole("checkbox"))
  state.current = false
  fireEvent.click(screen.getByRole("button", { name: "Import a new copy" }))
  await waitFor(() => expect(state.request).not.toHaveBeenCalled())
})

it("keeps the reviewed copy open while the server can still commit it", async () => {
  let resolve!: (result: unknown) => void
  state.request.mockImplementationOnce(() => new Promise(r => { resolve = r }))
  await review()
  fireEvent.click(screen.getByRole("checkbox"))
  fireEvent.click(screen.getByRole("button", { name: "Import a new copy" }))
  await waitFor(() => expect(state.request).toHaveBeenCalledTimes(1))
  expect(screen.queryByRole("button", { name: "Close" })).toBeNull()
  fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape", keyCode: 27 })
  expect(screen.getByRole("dialog")).toBeInTheDocument()
  const copy = state.request.mock.calls[0][0].body
  resolve({ id: copy.id, character_id: 5, tail: { message_id: copy.messages.at(-1).id }, resume_eligible: true })
  expect(await screen.findByRole("link", { name: "Open imported chat" })).toBeInTheDocument()
})
