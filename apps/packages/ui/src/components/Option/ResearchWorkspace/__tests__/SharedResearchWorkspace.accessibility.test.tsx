import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { MemoryRouter } from "react-router-dom"
import { I18nextProvider } from "react-i18next"
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import { SharedResearchWorkspace } from "../SharedResearchWorkspace"
import {
  buildBootstrap,
  chatResponse,
  createSharedWorkspaceTestI18n,
  preview,
  sourcePage
} from "./shared-research-workspace-test-utils"

let testI18n: Awaited<ReturnType<typeof createSharedWorkspaceTestI18n>>

const { api, fetchChatModels } = vi.hoisted(() => ({
  api: {
    bootstrap: vi.fn(),
    listSources: vi.fn(),
    previewSource: vi.fn(),
    listMessages: vi.fn(),
    ask: vi.fn()
  },
  fetchChatModels: vi.fn()
}))

vi.mock(
  "@/services/tldw/domains/shared-workspaces",
  async (importOriginal) => {
    const actual =
      await importOriginal<
        typeof import("@/services/tldw/domains/shared-workspaces")
      >()
    return { ...actual, sharedWorkspacesApi: api }
  }
)
vi.mock("@/services/tldw-server", () => ({ fetchChatModels }))

const renderWorkspace = () =>
  render(
    <MemoryRouter>
      <I18nextProvider i18n={testI18n}>
        <SharedResearchWorkspace shareId={42} />
      </I18nextProvider>
    </MemoryRouter>
  )

describe("SharedResearchWorkspace accessibility", () => {
  beforeAll(async () => {
    testI18n = await createSharedWorkspaceTestI18n()
  })

  beforeEach(() => {
    vi.clearAllMocks()
    window.innerWidth = 390
    api.bootstrap.mockResolvedValue(buildBootstrap())
    api.listSources.mockResolvedValue(sourcePage)
    api.previewSource.mockResolvedValue(preview)
    api.listMessages.mockResolvedValue({
      conversation_id: "conversation-1",
      messages: [],
      next_before: null
    })
    api.ask.mockImplementation((_shareId, request) =>
      Promise.resolve({ ...chatResponse, request_id: request.request_id })
    )
    fetchChatModels.mockResolvedValue([])
  })

  it("focuses the route heading and exposes semantic mobile tabs and labels", async () => {
    renderWorkspace()
    const heading = await screen.findByRole("heading", {
      name: "Election evidence review"
    })
    await waitFor(() => expect(heading).toHaveFocus())

    const tabs = screen.getByRole("tablist", { name: "Shared workspace panes" })
    expect(tabs).toBeInTheDocument()
    const sourcesTab = screen.getByRole("tab", { name: "Sources" })
    expect(sourcesTab).toHaveAttribute(
      "aria-selected",
      "true"
    )
    expect(
      screen.getByRole("checkbox", { name: "Select Queryable report" })
    ).toBeInTheDocument()
    const panels = screen.getAllByRole("tabpanel", { hidden: true })
    expect(panels).toHaveLength(2)
    expect(panels[0]).not.toHaveAttribute("hidden")
    expect(panels[1]).toHaveAttribute("hidden")

    sourcesTab.focus()
    fireEvent.keyDown(sourcesTab, { key: "ArrowRight" })
    expect(screen.getByRole("tab", { name: "Chat" })).toHaveFocus()
    expect(screen.getByRole("tab", { name: "Chat" })).toHaveAttribute(
      "aria-selected",
      "true"
    )
    expect(screen.getByLabelText("Ask about shared sources")).toBeInTheDocument()
    expect(screen.getByRole("log", { name: "Shared workspace messages" })).toBeInTheDocument()
  })

  it("skips to the active mobile log and nests message headings under the speaker", async () => {
    const user = userEvent.setup()
    const bootstrap = buildBootstrap()
    bootstrap.conversation.messages[0].content = "# Summary\n\n## Evidence\n\n### Detail"
    api.bootstrap.mockResolvedValue(bootstrap)
    renderWorkspace()
    const tab = await screen.findByRole("tab", { name: "Chat" })
    expect(screen.queryByRole("link", { name: "Skip to messages" })).toBeNull()
    await user.click(tab)
    await user.tab()
    expect(screen.getByRole("link", { name: "Skip to messages" })).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(screen.getByRole("log")).toHaveFocus()
    expect(screen.getByRole("heading", { level: 2, name: "Chat" })).toBeVisible()
    expect(screen.getByRole("heading", { level: 3, name: /Assistant/ })).toBeInTheDocument()
    expect(screen.getByRole("heading", { level: 4, name: "Summary" })).toBeVisible()
    expect(screen.getByRole("heading", { level: 5, name: "Evidence" })).toBeVisible()
    expect(screen.getByRole("heading", { level: 6, name: "Detail" })).toBeVisible()
  })

  it("registers the desktop skip link only once a message arrives", async () => {
    window.innerWidth = 1440
    const bootstrap = buildBootstrap()
    bootstrap.conversation.messages = []
    bootstrap.conversation.next_before = null
    api.bootstrap.mockResolvedValue(bootstrap)
    renderWorkspace()
    const composer = await screen.findByLabelText("Ask about shared sources")
    expect(screen.queryByRole("link", { name: "Skip to messages" })).toBeNull()
    fireEvent.change(composer, { target: { value: "Explain" } })
    fireEvent.click(screen.getByRole("button", { name: "Ask shared workspace" }))
    const skip = await screen.findByRole("link", { name: "Skip to messages" })
    expect(skip.compareDocumentPosition(screen.getByTestId("shared-workspace-sources-pane")) &
      Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    fireEvent.click(skip)
    expect(screen.getByRole("log")).toHaveFocus()
  })

  it("keeps pagination outside keyboard-navigable, named transcript turns", async () => {
    const user = userEvent.setup()
    renderWorkspace()
    await user.click(await screen.findByRole("tab", { name: "Chat" }))
    const log = screen.getByRole("log", { name: "Shared workspace messages" })
    expect(log).not.toContainElement(screen.getByRole("button", { name: "Load older messages" }))
    expect(log).toHaveAttribute("aria-live", "off")
    expect(log).toHaveAttribute("aria-keyshortcuts", "Alt+ArrowUp Alt+ArrowDown")
    log.focus()
    await user.keyboard("{Alt>}{ArrowDown}{/Alt}")
    const time = new Date("2026-08-21T11:30:00Z").toLocaleTimeString([], {
      hour: "numeric", minute: "2-digit"
    })
    expect(screen.getByRole("article", {
      name: `Assistant, ${time}, Chat item 1 of 1`
    })).toHaveFocus()
    await user.type(screen.getByLabelText("Ask about shared sources"), "Explain")
    await user.click(screen.getByRole("button", { name: "Ask shared workspace" }))
    const answer = await screen.findByRole("article", { name: /Assistant, .*Chat item 3 of 3/ })
    log.focus()
    await user.keyboard("{Alt>}{ArrowUp}{/Alt}")
    expect(answer).toHaveFocus()
    await user.keyboard("{Alt>}{ArrowUp}{/Alt}")
    expect(screen.getByRole("article", { name: /You, .*Chat item 2 of 3/ })).toHaveFocus()
  })

  it("keeps keyboard focus through history failure, retry and the last page", async () => {
    const user = userEvent.setup()
    const older = { ...buildBootstrap().conversation.messages[0], message_id: "older" }
    api.listMessages.mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce({
      messages: [older], next_before: null
    })
    renderWorkspace()
    await user.click(await screen.findByRole("tab", { name: "Chat" }))
    screen.getByRole("button", { name: "Load older messages" }).focus()
    await user.keyboard("{Enter}")
    expect(await screen.findByRole("button", { name: "Retry older messages" })).toHaveFocus()
    await user.keyboard("{Enter}")
    await waitFor(() => expect(document.activeElement).toHaveAttribute("data-message-id", "older"))
    await user.keyboard("{Alt>}{ArrowDown}{/Alt}")
    expect(document.activeElement).toHaveAttribute("data-message-id", "message-existing")
    expect(api.listMessages).toHaveBeenCalledTimes(2)
  })

  it.each(["composer", "body"])("ignores repeated requests and respects focus moved to %s during a history fetch", async (destination) => {
    const user = userEvent.setup()
    let resolvePage!: (value: unknown) => void
    api.listMessages.mockImplementation(() => new Promise(resolve => { resolvePage = resolve }))
    renderWorkspace()
    await user.click(await screen.findByRole("tab", { name: "Chat" }))
    const load = screen.getByRole("button", { name: "Load older messages" })
    load.focus()
    await user.keyboard("{Enter}{Enter}")
    expect(api.listMessages).toHaveBeenCalledTimes(1)
    expect(load).toHaveAttribute("aria-busy", "true")
    const composer = screen.getByLabelText("Ask about shared sources")
    if (destination === "composer") composer.focus()
    else load.blur()
    resolvePage({ messages: [], next_before: null })
    await waitFor(() => expect(load).not.toBeInTheDocument())
    expect(destination === "composer" ? composer : document.body).toHaveFocus()
  })

  it("hands focus to Show older when the fetched page falls outside the render window", async () => {
    const user = userEvent.setup()
    const bootstrap = buildBootstrap()
    const existing = bootstrap.conversation.messages[0]
    bootstrap.conversation.messages = Array.from({ length: 200 }, (_, i) => ({
      ...existing, message_id: String(i)
    }))
    api.bootstrap.mockResolvedValue(bootstrap)
    api.listMessages.mockResolvedValue({ messages: [existing], next_before: null })
    renderWorkspace()
    await user.click(await screen.findByRole("tab", { name: "Chat" }))
    screen.getByRole("button", { name: "Load older messages" }).focus()
    await user.keyboard("{Enter}")
    expect(await screen.findByRole("button", { name: "Show older messages" })).toHaveFocus()
    await user.keyboard("{Enter}")
    expect(document.activeElement).toHaveAttribute("data-message-id", existing.message_id)
  })

  it("opens sources and citations from the keyboard and returns preview focus", async () => {
    const user = userEvent.setup()
    renderWorkspace()
    const source = await screen.findByRole("button", {
      name: "Preview Queryable report"
    })
    source.focus()
    await user.keyboard("{Enter}")
    const dialog = await screen.findByRole("dialog", { name: "Source preview" })
    expect(dialog).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Close source preview" }))
    await waitFor(() => expect(source).toHaveFocus())

    fireEvent.click(screen.getByRole("tab", { name: "Chat" }))
    fireEvent.change(screen.getByLabelText("Ask about shared sources"), {
      target: { value: "What does the report conclude?" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Ask shared workspace" }))
    const citation = await screen.findByRole("button", {
      name: "Open citation 1 from Queryable report"
    })
    citation.focus()
    await user.keyboard(" ")
    expect(await screen.findByRole("dialog", { name: "Source preview" })).toBeInTheDocument()
  })

  it("announces loading and exposes a dynamic submit label", async () => {
    let resolveAsk: (value: typeof chatResponse) => void = () => undefined
    api.ask.mockImplementation(
      (_shareId, request) =>
        new Promise((resolve) => {
          resolveAsk = (value) =>
            resolve({ ...value, request_id: request.request_id })
        })
    )
    renderWorkspace()
    await screen.findByText("Queryable report")
    fireEvent.click(screen.getByRole("tab", { name: "Chat" }))
    fireEvent.change(screen.getByLabelText("Ask about shared sources"), {
      target: { value: "Pending question" }
    })
    const send = screen.getByRole("button", { name: "Ask shared workspace" })
    fireEvent.click(send)
    expect(screen.getByRole("status")).toHaveTextContent("Asking shared workspace")
    expect(
      screen.getByRole("button", { name: "Asking shared workspace" })
    ).toBeDisabled()

    resolveAsk(chatResponse)
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Answer added")
    )
    expect(
      screen.getByRole("button", { name: "Ask shared workspace" })
    ).toBeInTheDocument()
  })

  it("announces and scrolls only for the assistant message completed by the submission", async () => {
    const scrollIntoView = vi.fn()
    Element.prototype.scrollIntoView = scrollIntoView
    let resolveAsk: (value: typeof chatResponse) => void = () => undefined
    let resolveHistory: (
      value: Awaited<ReturnType<typeof api.listMessages>>
    ) => void = () => undefined
    api.ask.mockImplementation(
      (_shareId, request) =>
        new Promise((resolve) => {
          resolveAsk = (value) =>
            resolve({ ...value, request_id: request.request_id })
        })
    )
    api.listMessages.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveHistory = resolve
        })
    )
    renderWorkspace()
    await screen.findByText("Queryable report")
    fireEvent.click(screen.getByRole("tab", { name: "Chat" }))
    fireEvent.change(screen.getByLabelText("Ask about shared sources"), {
      target: { value: "Pending question" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Ask shared workspace" }))
    expect(screen.getByRole("status")).toHaveTextContent(
      "Asking shared workspace"
    )

    fireEvent.click(screen.getByRole("button", { name: "Load older messages" }))
    resolveHistory({
      conversation_id: "conversation-1",
      messages: [
        {
          message_id: "older-assistant",
          role: "assistant",
          content: "An older answer",
          created_at: "2026-08-20T10:00:00Z",
          citations: []
        }
      ],
      next_before: null
    })
    expect(await screen.findByText("An older answer")).toBeInTheDocument()
    expect(screen.getByRole("status")).toHaveTextContent(
      "Asking shared workspace"
    )
    expect(scrollIntoView).not.toHaveBeenCalled()

    resolveAsk(chatResponse)

    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("Answer added")
    )
    expect(scrollIntoView).toHaveBeenCalledTimes(1)
  })
})
