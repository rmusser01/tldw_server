import React from "react"
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { HistorySelectionController } from "@/hooks/chat/useHistorySelection"
import { GuidedRewriteDialog } from "../GuidedRewriteDialog"
import { captureRewrite, rewriteTargets } from "@/services/guided-rewrite"

const api = vi.hoisted(() => ({
  generate: vi.fn(),
  save: vi.fn(),
  follow: vi.fn(),
  current: vi.fn(),
  epoch: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { createChatCompletion: api.generate }
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: api.save }))
vi.mock("@/services/tldw/domains/service-prompts", () => ({
  requestScopeFields: () => ({ headers: { "X-TLDW-Expected-User-ID": "7" } })
}))
vi.mock("@/services/chat-history-selection", () => ({
  prepareHistoryContext: vi.fn(),
  finalizeHistorySelection: () => ({ selection_digest: "selected", messages: [{ id: "a" }] })
}))

function example(parent: string | null = null) {
  const view = { conversation_id: "story", interpretation: { kind: "parent_graph_v1" } }
  const owner = {
    kind: "native",
    conversation_id: "story",
    request_scope: { userId: 7 },
    validate_lease: api.current
  }
  const rows = [
    { id: "a", revision: "one", role: "assistant", parent_id: parent, settled: true },
    { id: "later", role: "user", parent_id: "a", settled: true }
  ]
  const capture = {
    status: "captured",
    purpose: "send",
    view,
    rows,
    selected_content: [
      { id: "a", revision: "one", message: "Welcome {{user}}", images: [] as string[] },
      { id: "later", message: "Secret future twist", images: [] }
    ]
  }
  const current = { owner, view, capture, status: "ready", settingsQualified: true }
  const controller = {
    ...current,
    getCurrent: () => current,
    fence: () => api.epoch,
    followResult: api.follow
  } as unknown as HistorySelectionController
  return { controller, current, owner }
}
const mount = (parent: string | null = null) => {
  const { controller, owner } = example(parent)
  const close = vi.fn()
  const target = captureRewrite(controller, "a", { model: "local-test", provider: "local-llm" })
  render(<GuidedRewriteDialog target={target} onClose={close} />)
  fireEvent.change(screen.getByRole("textbox", { name: "Direction" }), {
    target: { value: "Make it quieter" }
  })
  fireEvent.click(screen.getByRole("button", { name: "Preview rewrite" }))
  return { close, owner }
}
const candidate = "Come in quietly, {{user}}."
const complete = () => ({
  json: async () => ({ choices: [{ message: { content: candidate }, finish_reason: "stop" }] })
})
beforeEach(() => {
  vi.resetAllMocks()
  api.current.mockReturnValue(true)
  api.epoch.mockReturnValue(true)
  api.generate.mockResolvedValue(complete())
  api.save.mockImplementation(async ({ body }) => ({ id: body.id, parent_message_id: null }))
  api.follow.mockResolvedValue(true)
})
afterEach(cleanup)

it("previews only the reviewed text and direction and leaves the greeting alone on cancellation", async () => {
  const { close, owner } = mount()
  expect(await screen.findByText(candidate)).toBeInTheDocument()
  expect(screen.getByText("Welcome {{user}}")).toBeInTheDocument()
  const [body, scope] = api.generate.mock.calls[0]
  expect(scope.requestScope).toBe(owner.request_scope)
  expect(body).toMatchObject({
    save_to_db: false,
    stream: false,
    model: "local-test",
    api_provider: "local-llm"
  })
  expect(JSON.stringify(body)).toContain("Make it quieter")
  expect(JSON.stringify(body)).not.toMatch(/Secret future twist|conversation_id|selection_digest/)
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
  expect(close).toHaveBeenCalled()
  expect(api.save).not.toHaveBeenCalled()
  expect(api.follow).not.toHaveBeenCalled()
})
it("selects a new greeting only after a matching root receipt", async () => {
  const { close } = mount()
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  await waitFor(() => expect(api.follow).toHaveBeenCalledOnce())
  const { path, body, headers } = api.save.mock.calls[0][0]
  expect(path).toBe("/api/v1/chats/story/messages/a/alternatives")
  expect(body).toEqual({
    content: candidate,
    id: expect.any(String),
    selection: { selection_digest: "selected", messages: [{ id: "a" }] }
  })
  expect(headers["X-TLDW-Expected-User-ID"]).toBe("7")
  expect(api.follow.mock.calls[0][1]).toBe(body.id)
  expect(close).toHaveBeenCalled()
})
it("does not switch on a mismatched receipt and retries the same reply exactly once", async () => {
  mount("q")
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  await screen.findByRole("alert")
  expect(api.follow).not.toHaveBeenCalled()
  api.save.mockImplementationOnce(async ({ body }) => ({ id: body.id, parent_message_id: "q" }))
  fireEvent.click(screen.getByRole("button", { name: "Retry save" }))
  await waitFor(() => expect(api.follow).toHaveBeenCalledOnce())
  expect(api.save.mock.calls[1][0].body).toEqual(api.save.mock.calls[0][0].body)
  expect(api.generate).toHaveBeenCalledOnce()
})
it("discards the preview when the direction changes", async () => {
  mount()
  await screen.findByText(candidate)
  fireEvent.change(screen.getByRole("textbox"), { target: { value: "Change the pacing" } })
  expect(screen.queryByText(candidate)).toBeNull()
  expect(screen.queryByRole("button", { name: "Save and use alternative" })).toBeNull()
})
it("keeps the original on a failed preview", async () => {
  api.generate.mockRejectedValueOnce(new Error("failed"))
  mount()
  await screen.findByRole("alert")
  expect(screen.getByText("Welcome {{user}}")).toBeInTheDocument()
  expect(api.save).not.toHaveBeenCalled()
  expect(api.follow).not.toHaveBeenCalled()
})
it("refuses to save after an owner change", async () => {
  mount()
  const button = await screen.findByRole("button", { name: "Save and use alternative" })
  api.current.mockReturnValue(false)
  fireEvent.click(button)
  expect(api.save).not.toHaveBeenCalled()
  expect(api.follow).not.toHaveBeenCalled()
})
it("does not offer a rewrite on a later user, attachment or workspace", () => {
  const { controller, current, owner } = example()
  expect([...rewriteTargets(controller)]).toEqual(["a"])
  current.capture.selected_content[0].images = ["image"]
  expect(rewriteTargets(controller).size).toBe(0)
  current.capture.selected_content[0].images = []
  Object.assign(owner, { scope: { type: "workspace", workspaceId: "2" } })
  expect(rewriteTargets(controller).size).toBe(0)
})

it("permits scoped alternative saves only on the expected POST route", () => {
  const path = "/api/v1/chats/story/messages/a/alternatives"
  expect(isServicePromptRequestPath(path, "POST")).toBe(true)
  expect(isServicePromptRequestPath(path, "GET")).toBe(false)
  expect(isServicePromptRequestPath(path + "/more", "POST")).toBe(false)
})

it("keeps the original view mounted during the selection refresh", async () => {
  const { controller } = example()
  const target = captureRewrite(controller, "a", { model: "local-test" })
  api.follow.mockImplementation(async (_view, _id, canInstall) => {
    api.epoch.mockReturnValue(false)
    expect(target.active()).toBe(false)
    expect(target.stillHere()).toBe(true)
    return canInstall()
  })
  expect(await target.accept({ id: "b", content: candidate }, new AbortController().signal)).toBe(
    true
  )
})

it("aborts an outstanding preview when dismissed", () => {
  api.generate.mockReturnValue(new Promise(() => {}))
  const { close } = mount()
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
  expect(api.generate.mock.calls[0][1].signal.aborted).toBe(true)
  expect(close).toHaveBeenCalledOnce()
  expect(api.save).not.toHaveBeenCalled()
})

it("moves focus to the alternative for keyboard review after preview", async () => {
  mount()
  const alternative = await screen.findByText(candidate)
  await waitFor(() => expect(alternative).toHaveFocus())
})
