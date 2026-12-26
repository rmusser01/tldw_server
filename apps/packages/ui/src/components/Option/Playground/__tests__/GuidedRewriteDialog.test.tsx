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
  epoch: vi.fn(),
  prepare: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { createChatCompletion: api.generate }
}))
vi.mock("@/services/background-proxy", () => ({ bgRequest: api.save }))
vi.mock("@/services/tldw/domains/service-prompts", () => ({
  requestScopeFields: () => ({ headers: { "X-TLDW-Expected-User-ID": "7" } })
}))
vi.mock("@/services/chat-history-selection", () => ({
  prepareHistoryContext: api.prepare,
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
  const { controller, current, owner } = example(parent)
  const close = vi.fn()
  const target = captureRewrite(controller, "a", { model: "local-test", provider: "local-llm" })
  render(<GuidedRewriteDialog target={target} onClose={close} />)
  fireEvent.change(screen.getByRole("textbox", { name: "Direction" }), {
    target: { value: "Make it quieter" }
  })
  fireEvent.click(screen.getByRole("button", { name: "Preview rewrite" }))
  return { close, current, owner }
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

const reply = (content: unknown, finish_reason = "stop") => ({
  json: async () => ({ choices: [{ message: { content }, finish_reason }] })
})
const refusal = (status: number, code?: string) =>
  Object.assign(new Error("refused"), { status, details: code ? { detail: { code } } : undefined })

it("keeps hidden reasoning out of the request, the preview and the saved text", async () => {
  const { controller, current } = example()
  current.capture.selected_content[0].message = "<think>Old secret &#x00003c;b></think>Welcome {{user}}"
  api.generate.mockResolvedValue(reply("<think>New secret</think>\n" + candidate))
  const target = captureRewrite(controller, "a", { model: "local-test", provider: "local-llm" })
  expect(target.original).toBe("Welcome {{user}}")
  const draft = await target.preview("Make it quieter", new AbortController().signal)
  expect(JSON.stringify(api.generate.mock.calls[0][0])).not.toMatch(/secret/i)
  expect(draft.content).toBe(candidate)
})
it.each([
  ["only reasoning", "<think>Nothing else</think>"],
  ["unfinished reasoning", "<think>Still going"],
  ["reasoning closed without an opening tag", "Plan: be quiet.</think>"],
  ["the original after reasoning", "<think>Hm</think>Welcome {{user}}"]
])("refuses a rewrite that is %s", async (_name, content) => {
  api.generate.mockResolvedValue(reply(content))
  mount()
  expect(await screen.findByRole("alert")).toHaveTextContent("complete, different version")
  expect(screen.queryByRole("button", { name: "Save and use alternative" })).toBeNull()
})
it("does not offer a rewrite of a reply that is only reasoning", () => {
  const { controller, current } = example()
  current.capture.selected_content[0].message = "<think>Nothing else</think>"
  expect(rewriteTargets(controller).size).toBe(0)
})
it("says the model request failed instead of blaming the direction", async () => {
  api.generate.mockRejectedValueOnce(refusal(429))
  mount()
  const alert = await screen.findByRole("alert")
  expect(alert).toHaveTextContent("The model request failed. Your original is unchanged.")
  expect(alert).toHaveTextContent("Wait a moment and try again.")
})
it.each([
  [409, "stale_selection", "This chat or message has changed"],
  [409, "sync_v2_alternatives_unsupported", "Sync"],
  [403, undefined, "message limit"]
])("does not offer a retry for a refused save (%s %s)", async (status, code, text) => {
  api.save.mockRejectedValue(refusal(status, code))
  mount()
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  expect(await screen.findByRole("alert")).toHaveTextContent(text)
  expect(screen.getByText(candidate)).toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Retry save" })).toBeNull()
  expect(screen.queryByRole("button", { name: "Try again" })).toBeNull()
  expect(api.follow).not.toHaveBeenCalled()
})
it.each([0, 401, 429, 503])("keeps the retry after status %s", async (status) => {
  api.save.mockRejectedValueOnce(refusal(status))
  mount()
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  await screen.findByRole("alert")
  expect(screen.getByRole("button", { name: "Retry save" })).toBeEnabled()
})
it("explains before saving how to continue the original", async () => {
  mount()
  expect(screen.queryByText(/New Branch/)).toBeNull()
  await screen.findByText(candidate)
  expect(screen.getByText(/New Branch/)).toHaveTextContent("this chat continues from the alternative")
})
it("keeps a typed direction when the backdrop is clicked", async () => {
  const { close } = mount()
  await screen.findByText(candidate)
  fireEvent.click(document.querySelector(".ant-modal-wrap")!)
  expect(close).not.toHaveBeenCalled()
})
it("starts in the direction field and returns focus to the opener", async () => {
  const { controller } = example()
  const target = captureRewrite(controller, "a", { model: "local-test", provider: "local-llm" })
  const Host = () => {
    const [open, setOpen] = React.useState(false)
    return (
      <>
        <button onClick={() => setOpen(true)}>More actions</button>
        {open && <GuidedRewriteDialog target={target} onClose={() => setOpen(false)} />}
      </>
    )
  }
  render(<Host />)
  const opener = screen.getByRole("button", { name: "More actions" })
  opener.focus()
  fireEvent.click(opener)
  await waitFor(() => expect(screen.getByRole("textbox", { name: "Direction" })).toHaveFocus())
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
  await waitFor(() => expect(opener).toHaveFocus())
})
it("moves focus to the newest reply when the opener is gone", async () => {
  const { controller } = example()
  const target = captureRewrite(controller, "a", { model: "local-test", provider: "local-llm" })
  const { rerender } = render(
    <>
      <button autoFocus>More actions</button>
      <GuidedRewriteDialog target={target} onClose={vi.fn()} />
    </>
  )
  rerender(<div data-testid="chat-message" tabIndex={0}>Alternative</div>)
  await waitFor(() => expect(screen.getByTestId("chat-message")).toHaveFocus())
})
it("drops reasoning whose opening tag the model left out", async () => {
  const { controller, current } = example()
  current.capture.selected_content[0].message = "Old secret.</thought>Welcome {{user}}"
  api.generate.mockResolvedValue(reply("New secret.</think>\n\n" + candidate))
  const target = captureRewrite(controller, "a", { model: "local-test", provider: "local-llm" })
  expect(target.original).toBe("Welcome {{user}}")
  const draft = await target.preview("Make it quieter", new AbortController().signal)
  expect(draft.content).toBe(candidate)
})
it("still retries the same save after the chat is marked stale by it", async () => {
  api.save.mockRejectedValueOnce(refusal(0))
  const { current } = mount()
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  const retry = await screen.findByRole("button", { name: "Retry save" })
  current.status = "stale_selection"
  fireEvent.click(retry)
  expect(await screen.findByText(/The alternative was saved/)).toBeInTheDocument()
  expect(api.save.mock.calls[1][0].body).toEqual(api.save.mock.calls[0][0].body)
  expect(api.follow).not.toHaveBeenCalled()
})
it("reports a confirmed save when the chat went stale before the answer", async () => {
  const { current, close } = mount()
  api.save.mockImplementationOnce(async ({ body }) => {
    current.status = "stale_selection"
    return { id: body.id, parent_message_id: null }
  })
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  expect(await screen.findByText(/The alternative was saved/)).toBeInTheDocument()
  expect(close).not.toHaveBeenCalled()
})
it("says the alternative was saved when it cannot be opened", async () => {
  api.follow.mockResolvedValue(false)
  mount()
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  expect(await screen.findByText(/The alternative was saved/)).toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Retry save" })).toBeNull()
})
it("does not claim the text was not saved when a retry is refused", async () => {
  api.save.mockRejectedValueOnce(refusal(0))
  api.save.mockRejectedValueOnce(refusal(409, "sync_v2_alternatives_unsupported"))
  mount()
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  fireEvent.click(await screen.findByRole("button", { name: "Retry save" }))
  const alert = await screen.findByText(/Could not confirm whether the alternative was saved/)
  expect(alert).not.toHaveTextContent("was not saved")
  expect(screen.queryByRole("button", { name: "Retry save" })).toBeNull()
})
it.each([
  [401, "Sign in again"],
  [429, "Wait a moment"]
])("says what to do before retrying a save after status %s", async (status, hint) => {
  api.save.mockRejectedValueOnce(refusal(status))
  mount()
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  expect(await screen.findByRole("alert")).toHaveTextContent(hint)
})
it("handles Escape itself while the menu that opened it is still closing", async () => {
  // The library gives Escape to the last popup it tracks, on window. Keep that listener out of it.
  const block = (event: Event) => event.stopPropagation()
  document.addEventListener("keydown", block)
  try {
    const { close } = mount()
    await screen.findByText(candidate)
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Escape", isComposing: true })
    expect(close).not.toHaveBeenCalled()
    fireEvent.keyDown(screen.getByRole("textbox"), { key: "Escape" })
    expect(close).toHaveBeenCalledOnce()
  } finally {
    document.removeEventListener("keydown", block)
  }
})
it("leaves focus alone when the player has already moved on", () => {
  const { controller } = example()
  const target = captureRewrite(controller, "a", { model: "local-test", provider: "local-llm" })
  const composer = <input key="composer" aria-label="Composer" />
  const opener = <button key="opener">More actions</button>
  const { rerender } = render(<>{opener}{composer}</>)
  screen.getByRole("button", { name: "More actions" }).focus()
  rerender(<>{opener}{composer}<GuidedRewriteDialog target={target} onClose={vi.fn()} /></>)
  screen.getByRole("textbox", { name: "Composer", hidden: true }).focus()
  rerender(<>{opener}{composer}</>)
  expect(screen.getByRole("textbox", { name: "Composer" })).toHaveFocus()
})
it("reports a confirmed save even when the view changed before the answer", async () => {
  const { controller, current } = example()
  const target = captureRewrite(controller, "a", { model: "local-test" })
  api.save.mockImplementationOnce(async ({ body }) => {
    current.view = { ...current.view }
    return { id: body.id, parent_message_id: null }
  })
  expect(await target.accept({ id: "b", content: candidate }, new AbortController().signal)).toBe(
    false
  )
  expect(api.follow).not.toHaveBeenCalled()
})
it("offers no retry when the save could not even be prepared", async () => {
  api.prepare.mockImplementation(() => {
    throw new Error("stale_selection")
  })
  mount()
  fireEvent.click(await screen.findByRole("button", { name: "Save and use alternative" }))
  expect(await screen.findByRole("alert")).toHaveTextContent("The active chat changed")
  expect(screen.queryByRole("button", { name: "Retry save" })).toBeNull()
  expect(api.save).not.toHaveBeenCalled()
})
