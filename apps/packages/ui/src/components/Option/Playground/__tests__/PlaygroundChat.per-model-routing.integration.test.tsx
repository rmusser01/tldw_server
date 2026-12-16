// @vitest-environment jsdom
import React from "react"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"

import type { NativeForkCapabilitiesV1 } from "@/services/native-fork-client"
import { PlaygroundChat } from "../PlaygroundChat"

const forkCapabilities = vi.hoisted(() => vi.fn<() => NativeForkCapabilitiesV1 | null>(() => null))

const deleteCallbacks = vi.hoisted(() => new Map<string, () => unknown>())

const useMessageOptionState = vi.hoisted(() => ({
  value: {
    messages: [
      {
        id: "c1-user",
        role: "user",
        isBot: false,
        name: "You",
        message: "Compare these two answers",
        messageType: "compare:user",
        clusterId: "cluster-1"
      },
      {
        id: "c1-a",
        role: "assistant",
        isBot: true,
        name: "Model A",
        modelId: "model-a",
        modelName: "Model A",
        message: "Model A response",
        messageType: "compare:reply",
        clusterId: "cluster-1"
      },
      {
        id: "c1-b",
        role: "assistant",
        isBot: true,
        name: "Model B",
        modelId: "model-b",
        modelName: "Model B",
        message: "Model B response",
        messageType: "compare:reply",
        clusterId: "cluster-1"
      }
    ],
    setMessages: vi.fn(),
    streaming: false,
    isProcessing: false,
    regenerateLastMessage: vi.fn(),
    isSearchingInternet: false,
    editMessage: vi.fn(),
    deleteMessage: vi.fn(),
    toggleMessagePinned: vi.fn(),
    ttsEnabled: false,
    onSubmit: vi.fn(),
    actionInfo: null,
    messageSteeringMode: "none",
    setMessageSteeringMode: vi.fn(),
    messageSteeringForceNarrate: false,
    setMessageSteeringForceNarrate: vi.fn(),
    clearMessageSteering: vi.fn(),
    createChatBranch: vi.fn(),
    createCompareBranch: vi.fn(),
    temporaryChat: false,
    serverChatId: "chat-1",
    serverChatCharacterId: null,
    stopStreamingRequest: vi.fn(),
    isEmbedding: false,
    compareMode: true,
    compareFeatureEnabled: true,
    compareSelectionByCluster: {
      "cluster-1": ["model-a", "model-b"]
    },
    setCompareSelectionForCluster: vi.fn(),
    compareActiveModelsByCluster: {
      "cluster-1": ["model-a", "model-b"]
    },
    setCompareActiveModelsForCluster: vi.fn(),
    setCompareSelectedModels: vi.fn(),
    historyId: "history-1",
    setSelectedModel: vi.fn(),
    setCompareMode: vi.fn(),
    sendPerModelReply: vi.fn(),
    compareCanonicalByCluster: {},
    setCompareCanonicalForCluster: vi.fn(),
    compareContinuationModeByCluster: {
      "cluster-1": "compare"
    },
    setCompareContinuationModeForCluster: vi.fn(),
    setCompareParentForHistory: vi.fn(),
    compareSplitChats: {},
    setCompareSplitChat: vi.fn(),
    compareMaxModels: 3
  }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValue?: string,
      options?: Record<string, unknown>
    ) => {
      const template = defaultValue || key
      if (!options) {
        return template
      }
      return template.replace(/\{\{\s*(\w+)\s*\}\}/g, (_, name: string) => {
        const value = options[name]
        return value == null ? "" : String(value)
      })
    }
  })
}))

vi.mock("@tanstack/react-query", async (original) => {
  const actual = await original<typeof import("@tanstack/react-query")>()
  const queryClient = new actual.QueryClient()
  return {
    ...actual,
    useQueryClient: () => queryClient,
    useQuery: ({ queryKey }: { queryKey: readonly unknown[] }) => ({
      data: queryKey[0] === "native-fork-capabilities" ? forkCapabilities() : []
    })
  }
})

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: () => [false]
}))

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => useMessageOptionState.value
}))

vi.mock("@/hooks/useSelectedCharacter", () => ({
  useSelectedCharacter: () => [null]
}))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({
    success: vi.fn(),
    error: vi.fn(),
    info: vi.fn(),
    warning: vi.fn()
  })
}))

vi.mock("@/components/Common/ChatGreetingPicker", () => ({
  ChatGreetingPicker: () => <div data-testid="chat-greeting-picker" />
}))

vi.mock("./PlaygroundEmpty", () => ({
  PlaygroundEmpty: () => <div data-testid="playground-empty" />
}))

vi.mock("@/components/Common/Playground/Message", () => ({
  PlaygroundMessage: (props: {
    message: string
    onNewBranch?: () => void
    onDeleteMessage?: () => unknown
  }) => {
    if (props.onDeleteMessage)
      deleteCallbacks.set(props.message, props.onDeleteMessage)
    return (
      <div data-testid="playground-message-mock">
        {props.message}
        {props.onNewBranch && (
          <button onClick={props.onNewBranch}>Fork this message</button>
        )}
      </div>
    )
  }
}))

const getCardElements = async (modelKey: "model-a" | "model-b") => {
  // The compare cluster is a lazy chunk; its first cold import can outlast
  // findBy's 1s default on a loaded machine.
  const identity = await screen.findByTestId(
    `compare-model-identity-cluster-1-${modelKey}`,
    {},
    { timeout: 5_000 }
  )
  const card = identity.closest('[role="article"]') as HTMLElement | null
  if (!card) {
    throw new Error(`Missing compare card for ${modelKey}`)
  }
  const input = within(card).getByRole("textbox") as HTMLInputElement
  const send = within(card).getByRole("button", { name: "Send" })
  return { card, input, send }
}

describe("PlaygroundChat per-model mini composer routing", () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it("uses shared typography for the result header, filters, and actions", async () => {
    const user = userEvent.setup()
    render(<PlaygroundChat />)

    const label = await screen.findByText("Filter models", {}, { timeout: 5_000 })
    expect(label).toHaveClass("text-label", "uppercase")
    expect(label.parentElement).toHaveClass("text-caption")
    expect(
      screen.getByText("Multi-model answers").closest(".mb-1")
    ).toHaveClass("text-caption")
    expect(
      screen.getByRole("button", {
        name: "Open each selected answer as its own chat"
      }).parentElement
    ).toHaveClass("text-caption")

    const filters = within(label.parentElement!)
    await user.click(filters.getByRole("button", { name: "Model A" }))
    expect(filters.getByText("Showing 1 / 2")).toBeInTheDocument()
    await user.click(filters.getByRole("button", { name: "Show all" }))
    expect(filters.getByText("Showing 2 / 2")).toBeInTheDocument()

    await user.click(filters.getByRole("button", { name: "Normalized previews" }))
    await user.click(filters.getByRole("button", { name: "Diff highlights" }))
    expect(filters.getByRole("button", { name: "Full responses" })).toBeVisible()
    expect(filters.getByRole("button", { name: "Hide differences" })).toBeVisible()
  })

  it("routes follow-up prompts to the selected compare model", async () => {
    const user = userEvent.setup()

    render(<PlaygroundChat />)

    const { input, send } = await getCardElements("model-a")

    await user.type(input, "follow-up for model a")
    await user.click(send)

    expect(useMessageOptionState.value.sendPerModelReply).toHaveBeenCalledTimes(
      1
    )
    expect(useMessageOptionState.value.sendPerModelReply).toHaveBeenCalledWith({
      clusterId: "cluster-1",
      modelId: "model-a",
      message: "follow-up for model a"
    })
    expect(input.value).toBe("")
  })

  it("keeps per-model drafts isolated so sends do not leak between cards", async () => {
    const user = userEvent.setup()

    render(<PlaygroundChat />)

    const modelA = await getCardElements("model-a")
    const modelB = await getCardElements("model-b")

    await user.type(modelA.input, "alpha")
    await user.type(modelB.input, "beta")

    await user.click(modelA.send)

    expect(
      useMessageOptionState.value.sendPerModelReply
    ).toHaveBeenNthCalledWith(1, {
      clusterId: "cluster-1",
      modelId: "model-a",
      message: "alpha"
    })
    expect(modelA.input.value).toBe("")
    expect(modelB.input.value).toBe("beta")

    await user.click(modelB.send)

    expect(
      useMessageOptionState.value.sendPerModelReply
    ).toHaveBeenNthCalledWith(2, {
      clusterId: "cluster-1",
      modelId: "model-b",
      message: "beta"
    })
    expect(useMessageOptionState.value.sendPerModelReply).toHaveBeenCalledTimes(
      2
    )
    expect(modelB.input.value).toBe("")
  })
})

it("keeps comparison forks unavailable without server support", async () => {
  render(<PlaygroundChat />)
  const { card } = await getCardElements("model-a")
  expect(within(card).queryByRole("button", { name: "Fork this message" })).toBeNull()
})

it("individual comparison response forks carry stable model-qualified boundaries", async () => {
  const capabilities: NativeForkCapabilitiesV1 = {
    protocol: "native_atomic_v1",
    projection_version: "native-fork-v1",
    owner_key: "owner",
    rich_assets: true,
    character_snapshot: true,
    fork_of_fork: true,
    temporary_fork_promotion: true,
    supported_fidelities: ["strict", "allow_unavailable"]
  }
  await forkCapabilities.withImplementation(() => capabilities, async () => {
    const user = userEvent.setup()
    render(<PlaygroundChat />)
    const { card } = await getCardElements("model-a")
    await user.click(
      within(card).getByRole("button", { name: "Fork this message" })
    )
    expect(useMessageOptionState.value.createChatBranch).toHaveBeenCalledWith(
      "c1-a",
      { model_id: "model-a", cluster_id: "cluster-1" },
      expect.any(Function),
      capabilities
    )
  })
})

it.each(["blocked", "partial", "unknown"])(
  "%s comparison result does not leave compare mode or adopt a candidate child",
  async (state) => {
    useMessageOptionState.value.createCompareBranch.mockResolvedValue({
      state,
      operation_id: "op",
      owner_key: "owner",
      code: "failed",
      candidate_child_id: "candidate"
    })
    useMessageOptionState.value.setCompareMode.mockClear()
    useMessageOptionState.value.setCompareSplitChat.mockClear()
    const user = userEvent.setup()
    render(<PlaygroundChat />)
    const { card } = await getCardElements("model-a")
    await user.click(
      within(card).getByRole("button", { name: "Open as full chat" })
    )
    expect(useMessageOptionState.value.setCompareMode).not.toHaveBeenCalled()
    expect(
      useMessageOptionState.value.setCompareSplitChat
    ).not.toHaveBeenCalled()
  }
)
it("child receipt callback leaves comparison mode without changing source split records", async () => {
  useMessageOptionState.value.createCompareBranch.mockImplementation(
    async ({ onOpened }: any) => {
      onOpened("child")
      return {
        state: "committed",
        operation_id: "op",
        owner_key: "owner",
        child_id: "child",
        message_map: { "c1-a": "child-a" }
      }
    }
  )
  useMessageOptionState.value.setCompareSplitChat.mockClear()
  useMessageOptionState.value.setCompareMode.mockClear()
  const user = userEvent.setup()
  render(<PlaygroundChat />)
  const { card } = await getCardElements("model-a")
  await user.click(
    within(card).getByRole("button", { name: "Open as full chat" })
  )
  expect(useMessageOptionState.value.setCompareMode).toHaveBeenCalledWith(false)
  expect(useMessageOptionState.value.setCompareSplitChat).not.toHaveBeenCalled()
})

it("creates a silent child for each selected model and keeps the comparison open", async () => {
  vi.clearAllMocks()
  const actions = useMessageOptionState.value
  actions.createCompareBranch.mockImplementation(async ({ modelId }) => ({
    state: "committed",
    child_id: `child-${modelId}`
  }))
  const user = userEvent.setup()
  render(<PlaygroundChat />)

  await user.click(await screen.findByRole("button", { name: "Open each selected answer as its own chat" }))

  await waitFor(() => expect(actions.setCompareSplitChat).toHaveBeenCalledTimes(2))
  for (const modelId of ["model-a", "model-b"]) {
    expect(actions.createCompareBranch).toHaveBeenCalledWith({ clusterId: "cluster-1", modelId, open: false })
    expect(actions.setCompareParentForHistory).toHaveBeenCalledWith(`child-${modelId}`, {
      parentHistoryId: "history-1", clusterId: "cluster-1"
    })
    expect(actions.setCompareSplitChat).toHaveBeenCalledWith("cluster-1", modelId, `child-${modelId}`)
  }
  expect(actions.setCompareMode).not.toHaveBeenCalled()
})


it.each(["Compare these two answers", "Model A response", "Model B response"])(
  "message confirmation retains the pending Delete outcome for %s",
  async (text) => {
    vi.clearAllMocks()
    deleteCallbacks.clear()
    let release!: (value: boolean) => void
    useMessageOptionState.value.deleteMessage.mockImplementation(
      () =>
        new Promise<boolean>((resolve) => {
          release = resolve
        })
    )
    render(<PlaygroundChat />)
    await waitFor(() =>
      expect(deleteCallbacks.get(text)).toBeTypeOf("function")
    )
    const callback = deleteCallbacks.get(text)
    const pending = callback!()
    expect(pending).toBeInstanceOf(Promise)
    release(false)
    await expect(pending).resolves.toBe(false)
  }
)
