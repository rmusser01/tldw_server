import React from "react"
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  within,
  waitFor
} from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { BuddyInteraction } from "../BuddyInteraction"
import type { BuddyConversationSummary } from "@/services/buddies"
const mocks = vi.hoisted(() => ({
  locale: "en-US",
  t: (_key: string, options: { defaultValue: string } | string, values: Record<string, string> = {}) =>
    typeof options === "string"
      ? options.replace(/{{(\w+)}}/g, (_, key) => values[key])
      : options.defaultValue,
  getBuddyAttachment: vi.fn(),
  listBuddyTurns: vi.fn(),
  listBuddyActivity: vi.fn(),
  readBuddyConversation: vi.fn(),
  acceptBuddyTurn: vi.fn(),
  stopBuddyTurn: vi.fn(),
  acknowledgeBuddyResult: vi.fn(),
  start: vi.fn(),
  stop: vi.fn(),
  speak: vi.fn(),
  cancel: vi.fn()
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: mocks.t,
    i18n: { resolvedLanguage: mocks.locale }
  })
}))
vi.mock("@/services/buddies", () => mocks)
vi.mock("@/hooks/useTTS", () => ({
  useTTS: () => ({
    speak: mocks.speak,
    cancel: mocks.cancel,
    isSpeaking: false
  })
}))
vi.mock("@/hooks/useSttSettings", () => ({ useSttSettings: () => ({}) }))
vi.mock("@/hooks/useServerDictation", () => ({
  useServerDictation: () => ({
    startServerDictation: mocks.start,
    stopServerDictation: mocks.stop,
    isServerDictating: false
  })
}))
const first: BuddyConversationSummary = {
  id: "one",
  title: "Research one",
  scope_type: "workspace",
  workspace_id: "ws"
}
const second: BuddyConversationSummary = {
  id: "two",
  title: "Research two",
  scope_type: "workspace",
  workspace_id: "ws"
}
const attachment = {
  buddy_id: "duck",
  scope_type: "workspace",
  scope_id: "ws"
} as const
const props = {
  attachment,
  attachmentVersion: 1,
  conversation: first,
  conversations: [first, second],
  visible: true
}
beforeEach(() => {
  vi.clearAllMocks()
  mocks.locale = "en-US"
  mocks.getBuddyAttachment.mockResolvedValue({ version: 1, attachment })
  mocks.listBuddyTurns.mockResolvedValue({ turns: [] })
  mocks.listBuddyActivity.mockResolvedValue({
    items: [{ conversation_id: "one", result: null, acknowledged: false }]
  })
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: first,
    replySettings: { provider: "custom-openai-api", model: "saved-model" },
    messages: [
      {
        id: "result",
        role: "assistant",
        content: "Only belongs to one",
        created_at: "2026-09-08"
      }
    ]
  })
})
afterEach(cleanup)
it("navigates only visible messages and names the model that answered", async () => {
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: first,
    replySettings: { provider: "openai", model: "next-model" },
    messages: [
      { id: "setup", role: "system", content: "Hidden instructions" },
      { id: "u", role: "user", content: "Question", created_at: "bad date" },
      { id: "a", role: "assistant", content: "Answer", created_at: "2026-09-08T17:00:00Z",
        metadata_extra: { model_id: "openai:earlier-model" } }
    ]
  })
  const { rerender } = render(<BuddyInteraction {...props} />)
  await screen.findByText("Answer")
  const log = screen.getByRole("log", { name: "Chat history: Research one" })
  expect(log).toHaveAttribute("tabindex", "0")
  expect(log).toHaveAttribute("aria-keyshortcuts", "Alt+ArrowUp Alt+ArrowDown")
  expect(log).toHaveAttribute("aria-relevant", "additions")
  expect(log).not.toHaveTextContent(/Hidden instructions|Invalid Date|next-model|openai:/)
  expect(within(log).getAllByRole("heading", { level: 2 })).toHaveLength(2)
  const [question, answer] = within(log).getAllByRole("article")
  expect(question).toHaveAccessibleName("You, Chat item 1 of 2")
  expect(answer).toHaveAccessibleName(/Reply from Assistant.*earlier-model.*2 of 2/)
  log.focus()
  fireEvent.keyDown(log, { altKey: true, key: "ArrowDown" })
  expect(question).toHaveFocus()
  fireEvent.keyDown(question, { altKey: true, key: "ArrowDown" })
  expect(answer).toHaveFocus()
  rerender(<BuddyInteraction {...props} conversations={[first, second]} />)
  await waitFor(() => expect(mocks.readBuddyConversation).toHaveBeenCalledTimes(2))
  expect(answer).toHaveFocus()
  fireEvent.keyDown(answer, { altKey: true, key: "ArrowUp" })
  expect(question).toHaveFocus()
})

it("keeps the reading position during a background refresh even when the editor has focus", async () => {
  const { rerender } = render(<BuddyInteraction {...props} />)
  const log = await screen.findByRole("log")
  const scroll = vi.fn()
  log.scrollTo = scroll
  const draft = screen.getByLabelText("Reply to Research one")
  draft.focus()
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: first,
    messages: [{ id: "result", role: "assistant", content: "Updated reply", created_at: "2026-09-08" }]
  })
  rerender(<BuddyInteraction {...props} conversations={[first, second]} />)
  await screen.findByText("Updated reply")
  expect(screen.getByRole("log")).toBe(log)
  expect(scroll).not.toHaveBeenCalled()
  expect(draft).toHaveFocus()
})

it("keeps a system-only chat out of keyboard navigation", async () => {
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: first, messages: [{ id: "system", role: "system", content: "Hidden instructions" }]
  })
  render(<BuddyInteraction {...props} />)
  await waitFor(() => expect(mocks.readBuddyConversation).toHaveBeenCalled())
  const log = await screen.findByRole("log")
  expect(log).toHaveTextContent("No messages loaded yet.")
  expect(log).not.toHaveAttribute("tabindex")
  expect(log).not.toHaveAttribute("aria-keyshortcuts")
})

it("keeps failed reply diagnostics out of the panel", async () => {
  mocks.listBuddyTurns.mockResolvedValue({ turns: [{
    id: "failed", status: "failed", conversation_id: "one", conversation_title: first.title,
    error_code: "provider_internal_secret"
  }] })
  render(<BuddyInteraction {...props} />)
  const status = await screen.findByText(/The reply did not complete/)
  expect(status).not.toHaveTextContent(/provider|secret/)
})

it("explains stop and mark-read failures without reading raw service errors", async () => {
  mocks.listBuddyTurns.mockResolvedValue({ turns: [{
    id: "run", status: "running", conversation_id: "one", conversation_title: first.title
  }] })
  mocks.listBuddyActivity.mockResolvedValue({ items: [{
    conversation_id: "one", title: first.title, result: { id: "r1" }, acknowledged: false
  }] })
  mocks.stopBuddyTurn.mockRejectedValueOnce({ status: 403, message: "private detail" })
  mocks.acknowledgeBuddyResult.mockRejectedValueOnce(new Error("request_config_scope_changed"))
  render(<BuddyInteraction {...props} />)
  fireEvent.click(await screen.findByRole("button", { name: "Stop" }))
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Could not confirm that the reply stopped. Your account does not have permission for this action."
  )
  fireEvent.click(screen.getByRole("button", { name: "Mark read" }))
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(
    "Could not mark the reply as read. The active server or account changed."
  ))
  expect(screen.getByRole("alert")).not.toHaveTextContent(/private detail|request_config_scope_changed/)
})

it("keeps hidden Buddy activity and turn polling failures local", async () => {
  render(<BuddyInteraction {...props} visible={false} />)
  const quiet = { suppressBackendUnavailableEvent: true }
  await waitFor(() => expect(mocks.listBuddyActivity).toHaveBeenCalledWith({ conversationPages: 1 }, quiet))
  expect(mocks.getBuddyAttachment).toHaveBeenCalledWith(quiet)
  expect(mocks.listBuddyTurns).toHaveBeenCalledWith({ pages: 1 }, quiet)
  expect(mocks.listBuddyTurns).toHaveBeenCalledWith({ status: "active" }, quiet)
  expect(mocks.readBuddyConversation).not.toHaveBeenCalled()
})
it("distinguishes duplicate result titles while replies and acknowledgements retain exact IDs", async () => {
  const duplicateOne = { ...first, title: "Research", created_at: "" }
  const duplicateTwo = { ...second, title: "Research", created_at: "" }
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: duplicateTwo,
    messages: [],
    replySettings: { provider: "custom-openai-api", model: "saved-model" }
  })
  mocks.listBuddyActivity.mockResolvedValue({
    items: [
      {
        conversation_id: "one",
        title: "Research",
        result: { id: "r1", content: "First result" },
        acknowledged: false
      },
      {
        conversation_id: "two",
        title: "Research",
        result: { id: "r2", content: "Second result" },
        acknowledged: false
      }
    ]
  })
  mocks.acknowledgeBuddyResult.mockResolvedValue({})
  mocks.acceptBuddyTurn.mockResolvedValue({
    id: "new-turn",
    conversation_id: "two",
    status: "queued"
  })
  render(
    <BuddyInteraction
      {...props}
      conversation={duplicateTwo}
      conversations={[duplicateOne, duplicateTwo]}
    />
  )
  const results = await screen.findAllByRole("button", { name: /New response/ })
  expect(new Set(results.map((result) => result.textContent)).size).toBe(2)
  const reply = screen.getByRole("textbox", { name: /Reply to/ })
  expect(reply).toHaveAccessibleName(/two.*Research/)
  fireEvent.click(screen.getAllByRole("button", { name: "Mark read" })[1])
  await waitFor(() =>
    expect(mocks.acknowledgeBuddyResult).toHaveBeenCalledWith({
      conversation_id: "two",
      result_message_id: "r2"
    })
  )
  fireEvent.change(reply, { target: { value: "Reply only to this target" } })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  await waitFor(() =>
    expect(mocks.acceptBuddyTurn).toHaveBeenCalledWith(
      expect.objectContaining({
        conversation_id: "two",
        text: "Reply only to this target"
      })
    )
  )
})
it("preserves an encoded error quoted in a user message verbatim", async () => {
  const content =
    '__tldw_error__:{"summary":"Quoted summary","hint":"Quoted hint","detail":"Quoted diagnostic"}'
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: first,
    replySettings: { provider: "custom-openai-api", model: "saved-model" },
    messages: [
      { id: "quoted-error", role: "user", content, created_at: "2026-09-08" }
    ]
  })
  render(<BuddyInteraction {...props} />)
  expect(await screen.findByText(content)).toHaveTextContent(content)
})
it("presents a saved chat failure without its encoded envelope or diagnostic details", async () => {
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: first,
    replySettings: { provider: "custom-openai-api", model: "saved-model" },
    messages: [
      {
        id: "failure",
        role: "assistant",
        content:
          '__tldw_error__:{"summary":"The reply timed out.","hint":"Try again in a moment.","detail":"Internal upstream timeout diagnostic"}',
        created_at: "2026-09-08"
      },
      {
        id: "ordinary",
        role: "user",
        content: "Keep this ordinary message.\nIncluding its second line.",
        created_at: "2026-09-08"
      }
    ]
  })
  render(<BuddyInteraction {...props} />)
  await screen.findByText("The reply timed out. Try again in a moment.")
  const history = screen.getByRole("log", {
    name: "Chat history: Research one"
  })
  expect(history).not.toHaveTextContent("__tldw_error__:")
  expect(history).not.toHaveTextContent("Internal upstream timeout diagnostic")
  expect(
    screen.getByText("Keep this ordinary message. Including its second line.")
      .textContent
  ).toBe("Keep this ordinary message.\nIncluding its second line.")
})
it("never relabels old transcript content as a newly selected conversation", async () => {
  const { rerender } = render(<BuddyInteraction {...props} />)
  await screen.findByText("Only belongs to one")
  mocks.readBuddyConversation.mockReturnValue(new Promise(() => {}))
  rerender(<BuddyInteraction {...props} conversation={second} />)
  expect(screen.queryByText("Only belongs to one")).not.toBeInTheDocument()
  expect(screen.getByLabelText("Reply to Research two")).toHaveValue("")
  expect(
    screen.queryByRole("button", { name: "Dictate a reply" })
  ).not.toBeInTheDocument()
})
it("preserves an ambiguous send's request identity on retry", async () => {
  mocks.acceptBuddyTurn
    .mockRejectedValueOnce(new Error("Acceptance response lost"))
    .mockResolvedValueOnce({
      id: "turn",
      status: "queued",
      conversation_id: "one",
      conversation_title: "Research one"
    })
  render(<BuddyInteraction {...props} />)
  await screen.findByText("Only belongs to one")
  fireEvent.change(screen.getByLabelText("Reply to Research one"), {
    target: { value: "Explain this" }
  })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not confirm your reply. Your draft is still here.")
  expect(screen.queryByText("Acceptance response lost")).toBeNull()
  expect(screen.getByLabelText("Reply to Research one")).toHaveValue("Explain this")
  fireEvent.click(await screen.findByRole("button", { name: "Send" }))
  await waitFor(() => expect(mocks.acceptBuddyTurn).toHaveBeenCalledTimes(2))
  expect(mocks.acceptBuddyTurn.mock.calls[0][0]).toEqual(
    mocks.acceptBuddyTurn.mock.calls[1][0]
  )
  expect(mocks.acceptBuddyTurn.mock.calls[0][0].conversation_id).toBe("one")
})
it("hides stale content on access failure and clears the fetch error after recovery", async () => {
  const { rerender } = render(<BuddyInteraction {...props} />)
  await screen.findByText("Only belongs to one")
  mocks.getBuddyAttachment.mockRejectedValue(new Error("request_config_scope_changed"))
  rerender(<BuddyInteraction {...props} conversations={[first, second]} />)
  expect(await screen.findByRole("alert")).toHaveTextContent("The active server or account changed.")
  expect(screen.queryByText("request_config_scope_changed")).toBeNull()
  expect(screen.queryByText("Only belongs to one")).not.toBeInTheDocument()
  mocks.getBuddyAttachment.mockResolvedValue({ version: 1, attachment })
  rerender(<BuddyInteraction {...props} conversations={[first, second]} />)
  await screen.findByText("Only belongs to one")
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})

it("reads a newly arrived assistant failure with its conversation title and friendly text only", async () => {
  const { rerender } = render(<BuddyInteraction {...props} visible={false} />)
  await waitFor(() => expect(mocks.listBuddyActivity).toHaveBeenCalled())
  fireEvent.click(
    screen.getByRole("checkbox", { name: "Read new responses aloud" })
  )
  await waitFor(() => expect(mocks.listBuddyActivity).toHaveBeenCalledTimes(2))
  const content =
    '__tldw_error__:{"summary":"The reply timed out.","hint":"Try again in a moment.","detail":"Internal upstream timeout diagnostic"}'
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: first,
    replySettings: { provider: "custom-openai-api", model: "saved-model" },
    messages: [
      { id: "late-error", role: "assistant", content, created_at: "2026-09-08" }
    ]
  })
  mocks.listBuddyActivity.mockResolvedValue({
    items: [
      {
        conversation_id: "one",
        title: "Research one",
        result: { id: "late-error", content },
        acknowledged: false
      }
    ]
  })
  rerender(
    <BuddyInteraction
      {...props}
      visible={false}
      conversations={[first, second]}
    />
  )
  await waitFor(() =>
    expect(mocks.speak).toHaveBeenCalledWith({
      utterance: "Research one. The reply timed out.\n\nTry again in a moment.",
      saveClip: false
    })
  )
  const { utterance } = mocks.speak.mock.calls[0][0]
  expect(utterance).not.toContain("__tldw_error__:")
  expect(utterance).not.toContain("Internal upstream timeout diagnostic")
})

it("does not start speech after unmount while its authorized transcript read is pending", async () => {
  const { rerender, unmount } = render(
    <BuddyInteraction {...props} visible={false} />
  )
  await waitFor(() => expect(mocks.listBuddyActivity).toHaveBeenCalled())
  fireEvent.click(
    screen.getByRole("checkbox", { name: "Read new responses aloud" })
  )
  await waitFor(() => expect(mocks.listBuddyActivity).toHaveBeenCalledTimes(2))
  let resolve!: (value: {
    conversation: BuddyConversationSummary
    messages: { id: string; content: string }[]
  }) => void
  mocks.readBuddyConversation.mockReturnValue(
    new Promise((r) => {
      resolve = r
    })
  )
  mocks.listBuddyActivity.mockResolvedValue({
    items: [
      {
        conversation_id: "one",
        title: "Research one",
        result: { id: "late", content: "Private reply" },
        acknowledged: false
      }
    ]
  })
  rerender(
    <BuddyInteraction
      {...props}
      visible={false}
      conversations={[first, second]}
    />
  )
  await waitFor(() => expect(mocks.readBuddyConversation).toHaveBeenCalled())
  unmount()
  await act(async () =>
    resolve({
      conversation: first,
      messages: [{ id: "late", content: "Private reply" }]
    })
  )
  expect(mocks.speak).not.toHaveBeenCalled()
})

it("shows missing reply settings before Send and preserves the draft while recovering", async () => {
  mocks.readBuddyConversation.mockResolvedValue({
    conversation: first,
    messages: [],
    replySettings: { model: null, provider: null }
  })
  mocks.acceptBuddyTurn.mockResolvedValue({
    id: "turn",
    status: "queued",
    conversation_id: "one"
  })
  render(<BuddyInteraction {...props} />)
  const reply = screen.getByLabelText("Reply to Research one")
  fireEvent.change(reply, { target: { value: "Keep this draft" } })
  expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
  await screen.findByText(/Choose a provider and model below before sending/)
  const model = screen.getByLabelText("Model (required)")
  const provider = screen.getByLabelText("Provider (required)")
  expect(model.closest("details")).toHaveAttribute("open")
  fireEvent.change(model, { target: { value: "recovery-model" } })
  expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
  fireEvent.change(provider, { target: { value: "custom-openai-api" } })
  expect(reply).toHaveValue("Keep this draft")
  expect(screen.getByRole("button", { name: "Send" })).toBeEnabled()
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  await waitFor(() =>
    expect(mocks.acceptBuddyTurn).toHaveBeenCalledWith(
      expect.objectContaining({
        conversation_id: "one",
        text: "Keep this draft",
        model: "recovery-model",
        provider: "custom-openai-api"
      })
    )
  )
})

it("uses saved conversation settings without sending overrides and blocks a newly selected target until checked", async () => {
  const { rerender } = render(<BuddyInteraction {...props} />)
  await screen.findByText(/custom-openai-api.*saved-model/)
  fireEvent.change(screen.getByLabelText("Reply to Research one"), {
    target: { value: "Use my saved model" }
  })
  expect(screen.getByRole("button", { name: "Send" })).toBeEnabled()
  mocks.acceptBuddyTurn.mockResolvedValue({
    id: "turn",
    status: "queued",
    conversation_id: "one"
  })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  await waitFor(() => expect(mocks.acceptBuddyTurn).toHaveBeenCalledTimes(1))
  expect(mocks.acceptBuddyTurn.mock.calls[0][0]).not.toHaveProperty("model")
  expect(mocks.acceptBuddyTurn.mock.calls[0][0]).not.toHaveProperty("provider")
  mocks.readBuddyConversation.mockReturnValue(new Promise(() => {}))
  rerender(<BuddyInteraction {...props} conversation={second} />)
  fireEvent.change(screen.getByLabelText("Reply to Research two"), {
    target: { value: "Different target" }
  })
  expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
  expect(
    screen.queryByText(/custom-openai-api.*saved-model/)
  ).not.toBeInTheDocument()
})

it("uses current labels after a pending speech read and for the next queued response without restarting playback", async () => {
  const dated = [
    { ...first, title: "Research", created_at: "2026-09-08T12:00:00Z" },
    { ...second, title: "Research", created_at: "2026-09-09T12:00:00Z" }
  ]
  const { rerender } = render(
    <BuddyInteraction {...props} conversations={dated} visible={false} />
  )
  await waitFor(() => expect(mocks.listBuddyActivity).toHaveBeenCalledTimes(1))
  fireEvent.click(
    screen.getByRole("checkbox", { name: "Read new responses aloud" })
  )
  await waitFor(() => expect(mocks.listBuddyActivity).toHaveBeenCalledTimes(2))
  let finishRead!: (value: {
    conversation: typeof first
    messages: { id: string; role: string; content: string }[]
  }) => void
  const pendingRead = new Promise((resolve) => {
    finishRead = resolve
  })
  mocks.readBuddyConversation
    .mockReturnValueOnce(pendingRead)
    .mockResolvedValue({
      conversation: dated[1],
      messages: [{ id: "late-two", role: "assistant", content: "Second reply" }]
    })
  let finishSpeech!: () => void
  const playing = new Promise<void>((resolve) => {
    finishSpeech = resolve
  })
  mocks.speak.mockReturnValueOnce(playing).mockResolvedValue(undefined)
  mocks.listBuddyActivity.mockResolvedValue({
    items: [
      {
        conversation_id: "one",
        title: "Research",
        result: { id: "late-one", content: "First reply" },
        acknowledged: false
      },
      {
        conversation_id: "two",
        title: "Research",
        result: { id: "late-two", content: "Second reply" },
        acknowledged: false
      }
    ]
  })
  rerender(
    <BuddyInteraction {...props} conversations={[...dated]} visible={false} />
  )
  await waitFor(() =>
    expect(mocks.readBuddyConversation).toHaveBeenCalledTimes(1)
  )
  const renamed = dated.map((chat) => ({ ...chat, title: "Renamed research" }))
  mocks.locale = "de-DE"
  rerender(
    <BuddyInteraction {...props} conversations={renamed} visible={false} />
  )
  const cancellations = mocks.cancel.mock.calls.length
  await act(async () => {
    finishRead({
      conversation: dated[0],
      messages: [{ id: "late-one", role: "assistant", content: "First reply" }]
    })
    await pendingRead
  })
  const dateLabel = (locale: string, createdAt: string) =>
    new Intl.DateTimeFormat(locale, {
      year: "numeric",
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit"
    }).format(new Date(createdAt))
  await waitFor(() =>
    expect(mocks.speak).toHaveBeenNthCalledWith(1, {
      utterance: `${dateLabel("de-DE", dated[0].created_at)} — Renamed research. First reply`,
      saveClip: false
    })
  )
  mocks.locale = "fr-FR"
  rerender(
    <BuddyInteraction {...props} conversations={[...renamed]} visible={false} />
  )
  expect(mocks.speak).toHaveBeenCalledTimes(1)
  expect(mocks.readBuddyConversation).toHaveBeenCalledTimes(1)
  expect(mocks.cancel).toHaveBeenCalledTimes(cancellations)
  await act(async () => {
    finishSpeech()
    await playing
  })
  await waitFor(() =>
    expect(mocks.speak).toHaveBeenNthCalledWith(2, {
      utterance: `${dateLabel("fr-FR", dated[1].created_at)} — Renamed research. Second reply`,
      saveClip: false
    })
  )
  expect(mocks.readBuddyConversation.mock.calls.map((call) => call[1])).toEqual(
    ["one", "two"]
  )
  expect(mocks.cancel).toHaveBeenCalledTimes(cancellations)
})

it("distinguishes pending Buddy work from main chat thinking while closed", async () => {
  const { useStoreMessageOption } = await import("@/store/option")
  const Activity = ({ version }: { version: number }) => {
    const [state, setState] = React.useState("")
    const [busy, setBusy] = React.useState(false)
    return (
      <>
        <output>{state} {busy ? "busy" : "available"}</output>
        <BuddyInteraction
          {...props}
          visible={false}
          conversationPages={version}
          onVisualStateChange={setState}
          onBuddyBusyChange={setBusy}
        />
      </>
    )
  }
  useStoreMessageOption.setState({ streaming: true })
  try {
    const view = render(<Activity version={1} />)
    await screen.findByText("thinking available")
    mocks.listBuddyTurns.mockResolvedValue({
      turns: [{ id: "pending", conversation_id: "one", status: "queued" }]
    })
    view.rerender(<Activity version={2} />)
    await screen.findByText("thinking busy")
  } finally {
    act(() => useStoreMessageOption.setState({ streaming: false }))
  }
})
