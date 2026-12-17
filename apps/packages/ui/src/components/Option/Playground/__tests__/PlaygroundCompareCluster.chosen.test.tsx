// @vitest-environment jsdom
import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeAll, beforeEach, expect, it, vi } from "vitest"
import { PlaygroundCompareCluster } from "../PlaygroundCompareCluster"

const notices = vi.hoisted(() => ({ success: vi.fn(), warning: vi.fn() }))
const current = vi.hoisted(() => vi.fn(() => true))
vi.mock("@/hooks/chat/useHistorySelection", () => ({ useHistorySelectionContext: () => ({ fence: () => current }) }))
vi.mock("@/hooks/useAntdNotification", () => ({ useAntdNotification: () => notices }))
vi.mock("@/components/Common/Playground/Message", () => ({ PlaygroundMessage: () => null }))
vi.mock("@/components/Common/ProviderIcon", () => ({ ProviderIcons: () => null }))
vi.mock("@/services/tldw", () => ({ tldwModels: { getProviderDisplayName: () => "Local" } }))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [
    key === "chatUserTextSize" ? "sm" : key === "chatAssistantTextSize" ? "lg" : fallback
  ]
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string, fallback?: string | { defaultValue: string }, options?: Record<string, unknown>) =>
    typeof fallback === "string" ? fallback.replace(/{{(\w+)}}/g, (_, name: string) => String(options?.[name] ?? "")) : fallback?.defaultValue ?? key })
}))

beforeAll(async () => { await import("@/components/Common/Markdown") })

beforeEach(() => {
  vi.clearAllMocks()
  current.mockReturnValue(true)
})

const fixture = () => {
  const answer = "<think>private draft</think># Result\n\nUse `total`.\n\n" +
    "More details. ".repeat(35) + "\n\n**Final line**"
  const messages = [
    { message: "**Question**", messageType: "compare:user", clusterId: "c" },
    { id: "a", message: answer, modelName: "Local", clusterId: "c", isBot: true },
    { id: "b", message: "<think>other draft</think>Another answer.", modelName: "Other", clusterId: "c", isBot: true }
  ]
  const unexpectedAction = (): never => { throw new Error("Rendering a choice should not trigger an action") }
  const props: React.ComponentProps<typeof PlaygroundCompareCluster> = {
    openReasoning: false,
    isProcessing: false,
    isSearchingInternet: false,
    ttsEnabled: false,
    streaming: false,
    temporaryChat: false,
    serverChatId: null,
    actionInfo: null,
    isEmbedding: false,
    selectedCharacter: null,
    characterIdentityEnabled: false,
    messageSteeringEnabled: false,
    normalizedSearchQuery: "",
    historyId: null,
    stableHistoryId: null,
    conversationInstanceId: "chat",
    messageSteeringMode: null,
    messageSteeringForceNarrate: false,
    compareFeatureEnabled: true,
    compareModeActive: true,
    regenerateLastMessage: unexpectedAction,
    handleRegenerateGeneratedImage: unexpectedAction,
    handleDeleteGeneratedImage: unexpectedAction,
    handleSelectGeneratedImageVariant: unexpectedAction,
    handleKeepGeneratedImageVariant: unexpectedAction,
    handleDeleteGeneratedImageVariant: unexpectedAction,
    handleDeleteAllGeneratedImageVariants: unexpectedAction,
    editMessage: unexpectedAction,
    deleteMessage: unexpectedAction,
    toggleMessagePinned: unexpectedAction,
    createChatBranch: unexpectedAction,
    stopStreamingRequest: unexpectedAction,
    runSteeredContinue: unexpectedAction,
    handleVariantSwipe: unexpectedAction,
    setMessageSteeringMode: unexpectedAction,
    setMessageSteeringForceNarrate: unexpectedAction,
    clearMessageSteering: unexpectedAction,
    setCompareSelectionForCluster: unexpectedAction,
    setCompareActiveModelsForCluster: unexpectedAction,
    setCompareSelectedModels: unexpectedAction,
    setSelectedModel: unexpectedAction,
    setCompareMode: unexpectedAction,
    sendPerModelReply: unexpectedAction,
    setCompareCanonicalForCluster: unexpectedAction,
    setCompareContinuationModeForCluster: unexpectedAction,
    setCompareParentForHistory: unexpectedAction,
    setCompareSplitChat: unexpectedAction,
    createCompareBranch: unexpectedAction,
    block: { kind: "compare", userIndex: 0, assistantIndices: [1, 2], clusterId: "c" },
    blockIndex: 0,
    messages,
    compareSelectionByCluster: {},
    compareActiveModelsByCluster: {},
    compareCanonicalByCluster: { c: "a" },
    compareContinuationModeByCluster: {},
    compareSplitChats: {},
    modelMetaById: new Map(),
    getTokenCount: () => null,
    getPreviousUserMessage: () => null,
    resolveMessageType: () => undefined,
    resolveSearchMatch: () => null,
    buildMessageResearchActions: () => null
  }
  return { props, messages, answer }
}

it.each([1, 2])("does not compare or promote an encoded error in slot %i", index => {
  const { props, messages } = fixture()
  messages[index].message = "__tldw_error__:" + JSON.stringify({
    summary: "Chat failed.", hint: "Try again.", detail: "private_trace /api/v1/files"
  })
  const { container } = render(<PlaygroundCompareCluster {...props} />)
  fireEvent.click(screen.getByRole("button", { name: "Diff highlights" }))
  fireEvent.click(screen.getByRole("button", { name: "Normalized previews" }))
  expect(container).not.toHaveTextContent(/private_trace|tldw_error|api\/v1/)
  expect(screen.queryByTestId("compare-diff-preview-c-Other")).toBeNull()
  expect(screen.getAllByRole("button", { name: /^(Chosen|Choose as answer)$/ })).toHaveLength(1)
  if (index === 1) expect(screen.queryByRole("article", { name: /Chosen answer/ })).toBeNull()
})

it("keeps the chosen response complete and nests its Markdown below the turn", async () => {
  const { props, messages, answer } = fixture()
  const { container, rerender } = render(<PlaygroundCompareCluster {...props} />)
  const questions = screen.getAllByText("Question")
  expect(questions).toHaveLength(2)
  expect(questions[0]).toBeVisible()
  expect(container).not.toHaveTextContent("private draft")
  expect(await screen.findByRole("heading", { name: "Result", level: 3 }, { timeout: 5000 })).toBeVisible()
  expect(screen.getByText("total", { selector: "code" })).toBeVisible()
  expect(screen.getByText("Final line", { selector: "strong" })).toBeVisible()
  expect(container).not.toHaveTextContent("private draft")
  fireEvent.click(screen.getByRole("button", { name: "Diff highlights" }))
  const diff = screen.getByTestId("compare-diff-preview-c-Other")
  expect(diff).not.toHaveTextContent(/draft|<think>/)
  expect(screen.getByText("+ Another answer.")).toHaveClass("text-xl")
  expect(questions[0]).toHaveClass("text-body")
  expect(screen.getByText("Another answer.")).toHaveClass("text-xl")
  expect(screen.getByText("Final line", { selector: "strong" }).closest(".prose")).toHaveClass("text-xl")
  fireEvent.click(screen.getByRole("button", { name: "Normalized previews" }))
  expect(screen.getByTestId("compare-normalized-preview-c-Other").querySelector("p")).toHaveClass("text-xl")
  expect(container).not.toHaveTextContent(/private draft|other draft/)
  expect(messages[1].message).toBe(answer)
  const chosen = screen.getByRole("article", { name: "Chosen answer Local, Chat item 2 of 3" })
  expect(screen.getByRole("heading", { level: 2, name: "Chosen answer Local" })).toBeVisible()
  const active = screen.getByRole("button", { name: "Chosen", pressed: true })
  const available = screen.getByRole("button", { name: "Choose as answer", pressed: false })
  expect(active).toBeVisible()
  expect(available).toBeVisible()
  expect(active).toHaveClass("bg-primary", "text-primary-foreground", "focus-visible:ring-focus")
  expect(available).toHaveClass("text-primary", "focus-visible:ring-focus")
  expect(chosen).not.toHaveAttribute("data-transcript-message")
  const filter = screen.getByRole("button", { name: "Local", pressed: true })
  fireEvent.click(filter)
  expect(chosen).toHaveAttribute("data-transcript-message")
  chosen.focus()
  expect(chosen).toHaveFocus()
  fireEvent.click(filter)
  expect(chosen).not.toHaveAttribute("data-transcript-message")
  rerender(<PlaygroundCompareCluster {...props}
    messages={[...messages, { ...messages[1], id: "foreign", clusterId: "other" }]}
    compareCanonicalByCluster={{ c: "foreign" }} />)
  expect(screen.queryByRole("heading", { name: "Result" })).toBeNull()
  rerender(<PlaygroundCompareCluster {...props} compareCanonicalByCluster={{}} />)
  expect(screen.queryByRole("heading", { name: "Result" })).toBeNull()
})

it("keeps alternatives visible when a saved answer fails and restores the disclosure on recovery", () => {
  const { props, messages, answer } = fixture()
  const saved = { c: ["Local"] }
  const renderCluster = (response: string) => (
    <PlaygroundCompareCluster {...props}
      messages={messages.map((message, i) => i === 1 ? { ...message, message: response } : message)}
      compareModeActive={false}
      compareCanonicalByCluster={{}}
      compareSelectionByCluster={saved}
      compareActiveModelsByCluster={saved} />
  )
  const view = render(renderCluster('__tldw_error__:{"summary":"Failed","hint":"Retry"}'))
  expect(screen.getByText("Another answer.")).toBeVisible()
  expect(screen.queryByRole("button", { name: /Expand all alternatives/ })).toBeNull()
  expect(screen.queryByText("Chosen answer:")).toBeNull()
  expect(screen.queryByText("Selected models:")).toBeNull()

  view.rerender(renderCluster(answer))
  const toggle = screen.getByRole("button", { name: /Expand all alternatives/, expanded: false })
  expect(screen.getByText("Selected models:")).toBeVisible()
  expect(screen.queryByText("Another answer.")).toBeNull()
  fireEvent.click(toggle)
  expect(screen.getByRole("button", { name: /Collapse all alternatives/, expanded: true })).toBe(toggle)
  expect(screen.getByText("Another answer.")).toBeVisible()
  expect(saved.c).toEqual(["Local"])
})

it("keeps failed and missing saved answers out of bulk actions and continuation", () => {
  const { props, messages } = fixture()
  messages[1].message = '__tldw_error__:{"summary":"Failed","hint":"Retry"}'
  const saved = { c: ["Local", "Other", "Missing"] }
  const select = vi.fn()
  render(<PlaygroundCompareCluster {...props}
    compareSelectionByCluster={saved}
    compareActiveModelsByCluster={saved}
    setSelectedModel={select}
    setCompareMode={vi.fn()}
    setCompareSelectedModels={vi.fn()}
    setCompareActiveModelsForCluster={vi.fn()}
    setCompareContinuationModeForCluster={vi.fn()} />)
  expect(screen.queryByRole("button", { name: "Open each selected answer as its own chat" })).toBeNull()
  expect(screen.queryByText("Missing")).toBeNull()
  fireEvent.click(screen.getByRole("button", { name: "Continue with winner" }))
  expect(select).toHaveBeenCalledExactlyOnceWith("Other")
  expect(saved.c).toEqual(["Local", "Other", "Missing"])
})

it("summarizes confirmed copies once and warns before retrying an uncertain branch", async () => {
  const { props } = fixture()
  const split = vi.fn().mockResolvedValueOnce({ state: "committed", child_id: "child" })
    .mockResolvedValueOnce({ state: "unknown", code: "internal_error" })
  const save = vi.fn()
  render(<PlaygroundCompareCluster {...props} historyId="parent"
    compareSelectionByCluster={{ c: ["Local", "Other"] }} createCompareBranch={split}
    setCompareSplitChat={save} setCompareParentForHistory={vi.fn()} />)
  fireEvent.click(screen.getByRole("button", { name: "Open each selected answer as its own chat" }))
  await waitFor(() => expect(notices.warning).toHaveBeenCalledOnce())
  expect(save).toHaveBeenCalledExactlyOnceWith("c", "Local", "child")
  expect(notices.success).not.toHaveBeenCalled()
  expect(notices.warning).toHaveBeenCalledWith({
    message: "Confirmed 1 of 2 new chats",
    description: "Check History before creating another branch."
  })
})

it("stops a bulk split after leaving the original chat", async () => {
  const { props } = fixture()
  const split = vi.fn(async () => {
    current.mockReturnValue(false)
    return { state: "unknown" as const, operation_id: "op", owner_key: "owner", code: "response_lost" }
  })
  render(<PlaygroundCompareCluster {...props} historyId="parent"
    compareSelectionByCluster={{ c: ["Local", "Other"] }} createCompareBranch={split} />)
  fireEvent.click(screen.getByRole("button", { name: "Open each selected answer as its own chat" }))
  await split.mock.results[0].value
  expect(split).toHaveBeenCalledOnce()
  expect(notices.warning).not.toHaveBeenCalled()
  expect(notices.success).not.toHaveBeenCalled()
})
