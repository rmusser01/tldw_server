import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest"
import type { useMessageOption as useMessageOptionHook } from "@/hooks/useMessageOption"
import type { StagedWorkspaceSource } from "../types"
import type { EffectiveWorkspaceAssistantDefault } from "@/types/workspace"

type UseMessageOptionHook = typeof useMessageOptionHook
type UseMessageOptionState = ReturnType<UseMessageOptionHook>
type SubmitPayload = Parameters<UseMessageOptionState["onSubmit"]>[0]

const chatHookState = vi.hoisted(() => {
  const onSubmit = vi.fn<UseMessageOptionState["onSubmit"]>(
    async (): Promise<Awaited<ReturnType<UseMessageOptionState["onSubmit"]>>> => ({
      status: "submitted"
    })
  )
  const stopStreamingRequest = vi.fn()
  const value = {
    messages: [],
    onSubmit,
    streaming: false,
    isLoading: false,
    isProcessing: false,
    stopStreamingRequest,
    selectedModel: "gpt-test",
    selectedAssistant: { kind: "persona", id: "p1", name: "Analyst" },
    selectedAssistantSource: "explicit",
    serverChatId: null,
    serverChatAssistantKind: null,
    serverChatAssistantId: null,
    serverChatMetaLoaded: false
  } as unknown as UseMessageOptionState
  const useMessageOption = vi.fn<UseMessageOptionHook>(() => value)

  return { onSubmit, stopStreamingRequest, useMessageOption, value }
})

const macroServiceMocks = vi.hoisted(() => ({
  cancelChatMacroRun: vi.fn(),
  getChatMacroRun: vi.fn()
}))

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: (...args: Parameters<UseMessageOptionHook>) =>
    chatHookState.useMessageOption(...args)
}))

vi.mock("@/hooks/chat/chat-action-utils", () => ({
  isChatSubmitSuccess: (result: { status: string }) => result.status === "submitted",
  normalizeChatSubmitResult: (result?: { status: string }) =>
    result ?? { status: "submitted" }
}))

vi.mock("@/services/chat-macros", () => ({
  cancelChatMacroRun: (...args: unknown[]) =>
    macroServiceMocks.cancelChatMacroRun(...args),
  getChatMacroRun: (...args: unknown[]) => macroServiceMocks.getChatMacroRun(...args)
}))

vi.mock("../MacroRunDetailDrawer", () => ({
  MacroRunDetailDrawer: () => null
}))

vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: (props: { conversationInstanceId: string; message: string }) => (
    <article
      data-testid="workspace-panel-message"
      data-conversation-instance-id={props.conversationInstanceId}
    >
      {props.message}
    </article>
  )
}))

let WorkspaceChatPanel: typeof import("../WorkspaceChatPanel").WorkspaceChatPanel

beforeAll(async () => {
  WorkspaceChatPanel = (await import("../WorkspaceChatPanel")).WorkspaceChatPanel
})

const staged: StagedWorkspaceSource[] = [
  {
    sourceId: "source-1",
    mediaId: 101,
    title: "Operator Notes",
    type: "document",
    scopeLabel: "Default workspace",
    availability: "ready"
  }
]

const stagedWithoutReadyMedia: StagedWorkspaceSource[] = [
  {
    sourceId: "source-processing",
    mediaId: 202,
    title: "Indexing Notes",
    type: "document",
    scopeLabel: "Default workspace",
    availability: "processing"
  }
]

const stagedWithMixedAvailability: StagedWorkspaceSource[] = [
  staged[0],
  {
    sourceId: "source-processing",
    mediaId: 202,
    title: "Indexing Notes",
    type: "document",
    scopeLabel: "Default workspace",
    availability: "processing"
  }
]

const getSubmitPayload = (): SubmitPayload => {
  const payload = chatHookState.onSubmit.mock.calls[0]?.[0]
  if (!payload) {
    throw new Error("Expected workspace chat submit payload")
  }
  return payload
}

const availableWorkspaceDefault: EffectiveWorkspaceAssistantDefault = {
  status: "available",
  source: "workspace",
  assistantKind: "persona",
  assistantId: "workspace-persona",
  label: "Workspace Analyst",
  personaMemoryMode: "read_write",
  degradedReason: null
}

const unavailableWorkspaceDefault: EffectiveWorkspaceAssistantDefault = {
  status: "unavailable",
  source: "workspace",
  assistantKind: "persona",
  assistantId: "workspace-persona",
  label: "Workspace Analyst",
  personaMemoryMode: "read_write",
  degradedReason: "persona_deleted"
}

describe("WorkspaceChatPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    chatHookState.value.messages = []
    chatHookState.value.streaming = false
    chatHookState.value.isLoading = false
    chatHookState.value.isProcessing = false
    chatHookState.value.selectedModel = "gpt-test"
    chatHookState.value.selectedAssistant = {
      kind: "persona",
      id: "p1",
      name: "Analyst"
    }
    chatHookState.value.selectedAssistantSource = "explicit"
    chatHookState.value.serverChatId = null
    chatHookState.value.serverChatAssistantKind = null
    chatHookState.value.serverChatAssistantId = null
    chatHookState.value.serverChatMetaLoaded = false
    chatHookState.onSubmit.mockResolvedValue({ status: "submitted" })
    macroServiceMocks.cancelChatMacroRun.mockResolvedValue({
      ok: true,
      status: 200,
      data: { run_id: "run-1", status: "cancel_requested" }
    })
  })

  it("renders an active macro response as a status card", () => {
    chatHookState.value.messages = [
      {
        id: "macro-status-1",
        role: "assistant",
        message: "Started /wrapup.",
        metadataExtra: {
          chat_macro: {
            run_id: "run-1",
            command: "wrapup",
            status: "pending",
            detail_url: "/api/v1/chat/macros/runs/run-1",
            output_profile: "default"
          }
        }
      }
    ] as unknown as UseMessageOptionState["messages"]

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    expect(screen.getByRole("article", { name: "/wrapup macro run pending" })).toBeVisible()
    expect(screen.queryByTestId("workspace-panel-message")).not.toBeInTheDocument()
  })

  it("applies a successful macro cancellation to the status card", async () => {
    chatHookState.value.messages = [
      {
        id: "macro-status-1",
        role: "assistant",
        message: "Started /wrapup.",
        metadataExtra: {
          chat_macro: { run_id: "run-1", command: "wrapup", status: "running" }
        }
      }
    ] as unknown as UseMessageOptionState["messages"]
    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Cancel macro run" }))

    await waitFor(() =>
      expect(macroServiceMocks.cancelChatMacroRun).toHaveBeenCalledWith("run-1")
    )
    expect(
      screen.getByRole("article", { name: "/wrapup macro run cancel_requested" })
    ).toBeVisible()
    expect(screen.queryByRole("button", { name: "Cancel macro run" }))
      .not.toBeInTheDocument()
  })

  it("shows an error when macro cancellation fails", async () => {
    macroServiceMocks.cancelChatMacroRun.mockResolvedValueOnce({
      ok: false,
      status: 503,
      error: "Jobs manager unavailable"
    })
    chatHookState.value.messages = [
      {
        id: "macro-status-1",
        role: "assistant",
        message: "Started /wrapup.",
        metadataExtra: {
          chat_macro: { run_id: "run-1", command: "wrapup", status: "running" }
        }
      }
    ] as unknown as UseMessageOptionState["messages"]
    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Cancel macro run" }))

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Jobs manager unavailable"
    )
    expect(screen.getByRole("button", { name: "Cancel macro run" })).toBeVisible()
  })

  it("renders completed macro output as a normal assistant message", () => {
    chatHookState.value.messages = [
      {
        id: "macro-result-1",
        role: "assistant",
        message: "## Summary\nFinal wrapup.",
        metadataExtra: {
          chat_macro: {
            run_id: "run-1",
            command: "wrapup",
            status: "completed"
          }
        }
      }
    ] as unknown as UseMessageOptionState["messages"]

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    expect(screen.getByTestId("workspace-panel-message")).toHaveTextContent("Final wrapup.")
    expect(screen.queryByRole("article", { name: /macro run/ })).not.toBeInTheDocument()
  })

  it("inserts staged source summary into the composer without sending and clears structured staging", () => {
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Insert context summary" }))

    expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue(
      "Context sources:\n1. Operator Notes [document, scope: Default workspace]\n\n"
    )
    expect(chatHookState.onSubmit).not.toHaveBeenCalled()
    expect(onClearStagedSources).toHaveBeenCalledTimes(1)
  })

  it("clears inserted draft context when the workspace changes", () => {
    const onClearStagedSources = vi.fn()

    const { rerender } = render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Insert context summary" }))
    expect(
      (screen.getByRole("textbox", {
        name: "Chat workspace message"
      }) as HTMLTextAreaElement).value
    ).toContain("Operator Notes")

    rerender(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-2"
      />
    )

    expect(screen.getByRole("textbox", { name: "Chat workspace message" }))
      .toHaveValue("")
  })

  it("sends with staged context through the shared chat path", async () => {
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Summarize this" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload()).toMatchObject({
      message: expect.stringContaining("Summarize this"),
      image: "",
      requestOverrides: expect.objectContaining({
        ragMediaIds: [101],
        fileRetrievalEnabled: true
      })
    })
    expect(onClearStagedSources).toHaveBeenCalledTimes(1)
  })

  it("sends the composer draft with Ctrl+Enter", async () => {
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    const composer = screen.getByRole("textbox", { name: "Chat workspace message" })
    fireEvent.change(composer, { target: { value: "Keyboard send" } })
    fireEvent.keyDown(composer, { key: "Enter", ctrlKey: true })

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload()).toMatchObject({
      message: "Keyboard send",
      requestOverrides: expect.objectContaining({
        ragMediaIds: [],
        fileRetrievalEnabled: false,
        chatMode: "normal"
      })
    })
  })

  const beginPendingSend = () => {
    type Result = Awaited<ReturnType<UseMessageOptionState["onSubmit"]>>
    let settle!: (result: Result) => void
    const pending = new Promise<Result>((resolve) => { settle = resolve })
    chatHookState.onSubmit.mockReturnValueOnce(pending)
    const clearSources = vi.fn()
    const panel = (workspaceId: string) => (
      <WorkspaceChatPanel workspaceId={workspaceId} stagedSources={staged}
        onClearStagedSources={clearSources} backendAvailable />
    )
    const { rerender, unmount } = render(panel("workspace-a"))
    const composer = screen.getByRole("textbox", { name: "Chat workspace message" })
    const type = (value: string) => fireEvent.change(composer, { target: { value } })
    const send = () => fireEvent.click(screen.getByRole("button", { name: "Send message" }))
    type("First")
    send()
    return {
      composer, type, send, clearSources, unmount,
      switchWorkspace: (id: string) => rerender(panel(id)),
      settle: (result: Result) => act(async () => { settle(result); await pending })
    }
  }

  it("keeps the next multiline draft and submits it exactly once after the first send succeeds", async () => {
    const chat = beginPendingSend()
    chat.type("Second\nline")
    await chat.settle({ status: "submitted" })
    expect(chat.composer).toHaveValue("Second\nline")
    fireEvent.keyDown(chat.composer, { key: "Enter", ctrlKey: true, isComposing: true })
    expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1)
    fireEvent.keyDown(chat.composer, { key: "Enter", metaKey: true })
    await waitFor(() => expect(chat.composer).toHaveValue(""))
    expect(chatHookState.onSubmit.mock.calls.map(([payload]) => payload.message))
      .toEqual(["First", "Second\nline"])
  })

  it("keeps a draft the user retyped with the original text", async () => {
    const chat = beginPendingSend()
    chat.type("")
    chat.type("First")
    await chat.settle({ status: "submitted" })
    expect(chat.composer).toHaveValue("First")
  })

  it.each(["submitted", "failed"] as const)(
    "ignores a stale %s result after leaving and returning to a workspace",
    async (status) => {
      const chat = beginPendingSend()
      chat.switchWorkspace("workspace-b")
      chat.type("Workspace B")
      chat.switchWorkspace("workspace-a")
      chat.type("New workspace A draft")
      await chat.settle(status === "submitted" ? { status } : { status, errorMessage: "Old failure" })
      expect(chat.composer).toHaveValue("New workspace A draft")
      expect(chat.clearSources).not.toHaveBeenCalled()
      expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    }
  )

  it("removes only the sources sent when more context is staged during a send", async () => {
    let finish!: () => void
    chatHookState.onSubmit.mockImplementationOnce(() => new Promise((resolve) => {
      finish = () => resolve({ status: "submitted" })
    }))
    const removeSource = vi.fn()
    const clearSources = vi.fn()
    const panel = (sources: StagedWorkspaceSource[]) => (
      <WorkspaceChatPanel workspaceId="workspace-a" stagedSources={sources}
        onClearStagedSources={clearSources} onRemoveStagedSource={removeSource} backendAvailable />
    )
    const { rerender } = render(panel(staged))
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))
    rerender(panel(stagedWithMixedAvailability))
    await act(async () => finish())
    expect(removeSource.mock.calls).toEqual([["source-1"]])
    expect(clearSources).not.toHaveBeenCalled()
  })

  it("does not clear staged sources after the workspace panel unmounts", async () => {
    const chat = beginPendingSend()
    chat.unmount()
    await chat.settle({ status: "submitted" })
    expect(chat.clearSources).not.toHaveBeenCalled()
  })

  it("includes staged source summary in the submitted message when no ready media ids can carry it", async () => {
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={stagedWithoutReadyMedia}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Draft instruction" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload()).toMatchObject({
      message: expect.stringContaining("Draft instruction"),
      requestOverrides: expect.objectContaining({
        ragMediaIds: [],
        fileRetrievalEnabled: false,
        chatMode: "normal"
      })
    })
    expect(getSubmitPayload().message).toEqual(
      expect.stringContaining("Indexing Notes")
    )
    expect(onClearStagedSources).toHaveBeenCalledTimes(1)
  })

  it("includes staged source summary when mixed staged sources cannot all be sent as ready media ids", async () => {
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={stagedWithMixedAvailability}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Draft instruction" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload()).toMatchObject({
      requestOverrides: expect.objectContaining({
        ragMediaIds: [101],
        fileRetrievalEnabled: true,
        chatMode: "rag"
      })
    })
    expect(getSubmitPayload().message).toEqual(
      expect.stringContaining("Draft instruction")
    )
    expect(getSubmitPayload().message).toEqual(
      expect.stringContaining("Indexing Notes")
    )
    expect(onClearStagedSources).toHaveBeenCalledTimes(1)
  })

  it("sends staged-only context when the composer is empty", async () => {
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload()).toMatchObject({
      message: expect.stringContaining("Operator Notes"),
      requestOverrides: expect.objectContaining({
        ragMediaIds: [101],
        fileRetrievalEnabled: true,
        chatMode: "rag"
      })
    })
    expect(onClearStagedSources).toHaveBeenCalledTimes(1)
  })

  it("does not submit while a stream is active", () => {
    chatHookState.value.streaming = true
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Do not send yet" }
    })

    const sendButton = screen.getByRole("button", { name: "Send message" })
    expect(sendButton).toBeDisabled()
    fireEvent.click(sendButton)
    expect(chatHookState.onSubmit).not.toHaveBeenCalled()
  })

  it("does not submit while the backend is unavailable", () => {
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={onClearStagedSources}
        backendAvailable={false}
        workspaceId="workspace-1"
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Do not send offline" }
    })

    const sendButton = screen.getByRole("button", { name: "Send message" })
    expect(sendButton).toBeDisabled()
    fireEvent.click(sendButton)

    expect(chatHookState.onSubmit).not.toHaveBeenCalled()
    expect(onClearStagedSources).not.toHaveBeenCalled()
  })

  it("treats an empty workspace id as loading and does not submit under a global scope", () => {
    chatHookState.value.messages = [
      {
        id: "message-1",
        isBot: true,
        name: "Analyst",
        role: "assistant",
        message: "Hydrating",
        sources: []
      }
    ]
    const onClearStagedSources = vi.fn()
    const onRuntimeStateChange = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId=""
        onRuntimeStateChange={onRuntimeStateChange}
      />
    )

    expect(chatHookState.useMessageOption).toHaveBeenCalledWith({
      hydrateServerChat: true,
      scope: { type: "global" }
    })
    expect(screen.getByTestId("workspace-panel-message")).toHaveAttribute(
      "data-conversation-instance-id",
      "workspace-chat"
    )

    const composer = screen.getByRole("textbox", { name: "Chat workspace message" })
    fireEvent.change(composer, { target: { value: "Do not send during hydration" } })

    const sendButton = screen.getByRole("button", { name: "Send message" })
    expect(sendButton).toBeDisabled()
    fireEvent.click(sendButton)
    expect(screen.getByRole("button", { name: "Send with staged context" }))
      .toBeDisabled()
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))
    expect(chatHookState.onSubmit).not.toHaveBeenCalled()
    expect(onClearStagedSources).not.toHaveBeenCalled()
    expect(onRuntimeStateChange).toHaveBeenCalledWith(
      expect.objectContaining({ backendAvailable: false })
    )
    expect(screen.getByText("Loading workspace context")).toBeInTheDocument()
  })

  it("preserves draft and staged context when submit returns a failed result", async () => {
    chatHookState.onSubmit.mockResolvedValueOnce({
      status: "failed",
      errorMessage: "network"
    })
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Keep this draft" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))

    await screen.findByText("network")
    expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue("Keep this draft")
    expect(onClearStagedSources).not.toHaveBeenCalled()
  })

  it("reports failed sends through runtime state", async () => {
    chatHookState.onSubmit.mockResolvedValueOnce({
      status: "failed",
      errorMessage: "network"
    })
    const onRuntimeStateChange = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        onRuntimeStateChange={onRuntimeStateChange}
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Keep this draft" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))

    await screen.findByText("network")
    expect(onRuntimeStateChange).toHaveBeenCalledWith(
      expect.objectContaining({ sendError: "network" })
    )
  })

  it("preserves draft and staged context without an error when submit is skipped", async () => {
    chatHookState.onSubmit.mockResolvedValueOnce({
      status: "skipped",
      reason: "empty"
    })
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Keep this draft" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue("Keep this draft")
    expect(onClearStagedSources).not.toHaveBeenCalled()
  })

  it("also preserves draft and staged context when submit rejects unexpectedly", async () => {
    chatHookState.onSubmit.mockRejectedValueOnce(new Error("network"))
    const onClearStagedSources = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={onClearStagedSources}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Keep this draft" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send with staged context" }))

    await screen.findByText("Send failed")
    expect(screen.getByRole("textbox", { name: "Chat workspace message" })).toHaveValue("Keep this draft")
    expect(onClearStagedSources).not.toHaveBeenCalled()
  })

  it("shows loading state and wires stop streaming to the shared abort handler", () => {
    chatHookState.value.streaming = true
    chatHookState.value.isProcessing = true

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
      />
    )

    expect(screen.getByText("Streaming")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Stop generating" }))
    expect(chatHookState.stopStreamingRequest).toHaveBeenCalledTimes(1)
    expect(chatHookState.stopStreamingRequest).toHaveBeenCalledWith()
  })

  it("uses workspace chat scope and reports runtime state", () => {
    const onRuntimeStateChange = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        onRuntimeStateChange={onRuntimeStateChange}
      />
    )

    expect(chatHookState.useMessageOption).toHaveBeenCalledWith(
      expect.objectContaining({
        scope: { type: "workspace", workspaceId: "workspace-1" }
      })
    )
    expect(onRuntimeStateChange).toHaveBeenCalledWith(
      expect.objectContaining({
        streaming: false,
        selectedModelLabel: "gpt-test",
        hasModelSelected: true,
        selectedPersonaLabel: "Analyst",
        assistantSource: "explicit"
      })
    )
  })

  it("reports missing model selection without relying on display text", () => {
    chatHookState.value.selectedModel = ""
    const onRuntimeStateChange = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={staged}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        onRuntimeStateChange={onRuntimeStateChange}
      />
    )

    expect(onRuntimeStateChange).toHaveBeenCalledWith(
      expect.objectContaining({
        selectedModelLabel: "No model selected",
        hasModelSelected: false
      })
    )
  })

  it("inherits the available workspace persona default on first submit", async () => {
    chatHookState.value.selectedAssistant = {
      kind: "persona",
      id: "workspace-persona",
      name: "Workspace Analyst"
    }
    chatHookState.value.selectedAssistantSource = "workspace"
    const onRuntimeStateChange = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        effectiveAssistantDefault={availableWorkspaceDefault}
        onRuntimeStateChange={onRuntimeStateChange}
      />
    )

    expect(chatHookState.useMessageOption).toHaveBeenCalledWith(
      expect.objectContaining({
        scope: { type: "workspace", workspaceId: "workspace-1" },
        inheritedAssistant: expect.objectContaining({
          kind: "persona",
          id: "workspace-persona",
          name: "Workspace Analyst",
          metadata: expect.objectContaining({
            selectionMode: "tracked",
            source: "workspace",
            personaMemoryMode: "read_write"
          })
        })
      })
    )
    expect(onRuntimeStateChange).toHaveBeenCalledWith(
      expect.objectContaining({
        selectedPersonaLabel: "Workspace Analyst",
        assistantSource: "workspace"
      })
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Use the default persona" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send message" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload()).toMatchObject({
      requestOverrides: expect.objectContaining({
        assistant_kind: "persona",
        assistant_id: "workspace-persona",
        persona_memory_mode: "read_write"
      })
    })
  })

  it("keeps workspace provenance after the inherited persona chat is created", () => {
    chatHookState.value.selectedAssistant = {
      kind: "persona",
      id: "workspace-persona",
      name: "Workspace Analyst"
    }
    chatHookState.value.selectedAssistantSource = "workspace"
    chatHookState.value.serverChatId = "workspace-persona-chat"
    chatHookState.value.serverChatAssistantKind = "persona"
    chatHookState.value.serverChatAssistantId = "workspace-persona"
    const onRuntimeStateChange = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        effectiveAssistantDefault={availableWorkspaceDefault}
        onRuntimeStateChange={onRuntimeStateChange}
      />
    )

    expect(onRuntimeStateChange).toHaveBeenCalledWith(
      expect.objectContaining({
        selectedPersonaLabel: "Workspace Analyst",
        assistantSource: "workspace"
      })
    )
  })

  it("keeps workspace provenance when reopening an inherited persona chat", () => {
    chatHookState.value.selectedAssistant = null
    chatHookState.value.selectedAssistantSource = "none"
    chatHookState.value.serverChatId = "workspace-persona-chat"
    chatHookState.value.serverChatAssistantKind = "persona"
    chatHookState.value.serverChatAssistantId = "workspace-persona"
    const onRuntimeStateChange = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        effectiveAssistantDefault={availableWorkspaceDefault}
        onRuntimeStateChange={onRuntimeStateChange}
      />
    )

    expect(onRuntimeStateChange).toHaveBeenCalledWith(
      expect.objectContaining({
        selectedPersonaLabel: "Workspace Analyst",
        assistantSource: "workspace"
      })
    )
  })

  it("keeps an explicit selected persona ahead of the workspace default", async () => {
    chatHookState.value.selectedAssistant = {
      kind: "persona",
      id: "explicit-persona",
      name: "Explicit Analyst",
      metadata: {
        selectionMode: "tracked"
      }
    }

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        effectiveAssistantDefault={availableWorkspaceDefault}
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Use explicit persona" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send message" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload().requestOverrides).not.toMatchObject({
      assistant_id: "workspace-persona"
    })
  })

  it("does not inherit an unavailable workspace default", async () => {
    chatHookState.value.selectedAssistant = null
    chatHookState.value.selectedAssistantSource = "none"
    const onRuntimeStateChange = vi.fn()

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        effectiveAssistantDefault={unavailableWorkspaceDefault}
        onRuntimeStateChange={onRuntimeStateChange}
      />
    )

    expect(onRuntimeStateChange).toHaveBeenCalledWith(
      expect.objectContaining({
        selectedPersonaLabel: null,
        assistantSource: "unavailable",
        workspaceAssistantDegradedReason: "persona_deleted"
      })
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "No default persona" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send message" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload().requestOverrides).not.toMatchObject({
      assistant_kind: "persona",
      assistant_id: "workspace-persona"
    })
  })

  it("does not mutate existing chat assistant metadata when the workspace default changes", async () => {
    chatHookState.value.selectedAssistant = null
    chatHookState.value.selectedAssistantSource = "none"
    chatHookState.value.serverChatAssistantKind = "persona"
    chatHookState.value.serverChatAssistantId = "session-persona"
    chatHookState.value.serverChatMetaLoaded = true

    render(
      <WorkspaceChatPanel
        stagedSources={[]}
        onClearStagedSources={vi.fn()}
        backendAvailable
        workspaceId="workspace-1"
        effectiveAssistantDefault={availableWorkspaceDefault}
      />
    )

    fireEvent.change(screen.getByRole("textbox", { name: "Chat workspace message" }), {
      target: { value: "Continue existing chat" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Send message" }))

    await waitFor(() => expect(chatHookState.onSubmit).toHaveBeenCalledTimes(1))
    expect(getSubmitPayload().requestOverrides).not.toMatchObject({
      assistant_id: "workspace-persona"
    })
  })
})
