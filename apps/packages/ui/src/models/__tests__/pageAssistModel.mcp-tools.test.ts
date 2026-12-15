import { beforeEach, describe, expect, it, vi } from "vitest"

import { pageAssistModel } from "../index"
import { tldwModels, tldwChat, type ModelInfo } from "@/services/tldw"
import { useMcpToolsStore } from "@/store/mcp-tools"
import { useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import { buildChatToolFilterState } from "@/utils/chat-tools"

vi.mock("@/services/model-settings", () => ({
  getAllDefaultModelSettings: vi.fn(async () => ({})),
  getModelSettings: vi.fn(async () => ({}))
}))

vi.mock("@/services/tldw-server", () => ({
  getDefaultApiProvider: vi.fn(async () => "openai")
}))

vi.mock("@/services/tldw", () => ({
  tldwModels: {
    getModel: vi.fn(async () => ({ capabilities: ["tools"] }))
  },
  tldwChat: {
    sendMessage: vi.fn(),
    streamMessage: vi.fn()
  }
}))

vi.mock("@/utils/resolve-api-provider", async () => ({
  ...await vi.importActual<typeof import("@/utils/resolve-api-provider")>("@/utils/resolve-api-provider"),
  resolveApiProviderForModel: vi.fn(async () => "openai")
}))

const buildResolvedTools = (tools: Record<string, unknown>[]) =>
  buildChatToolFilterState({ tools }).chatTools

const modelInfo = (capabilities: string[] = ["tools"]): ModelInfo => ({
  id: "tool-model",
  name: "Tool Model",
  provider: "openai",
  type: "chat",
  capabilities
})

describe("pageAssistModel MCP tools", () => {
  beforeEach(() => {
    vi.mocked(tldwModels.getModel).mockResolvedValue(modelInfo(["tools"]))
    useStoreChatModelSettings.getState().reset()
    useStoreMessageOption.setState({
      toolChoice: "auto",
      serverChatId: null,
      temporaryChat: true
    })
    useMcpToolsStore.setState({
      tools: [],
      discoveredTools: [],
      availableTools: [],
      chatTools: [],
      healthState: "healthy",
      toolsLoading: false,
      disabledToolPreferences: { version: 1, scopes: {} },
      activeToolPreferenceScope: "default",
      disabledToolNames: [],
      collisionToolNames: [],
      toolCounts: {
        discovered: 0,
        executable: 0,
        disabled: 0,
        colliding: 0,
        chatEnabled: 0
      }
    })
  })

  it("persists the first saved conversation without requiring an existing server id", async () => {
    useStoreMessageOption.setState({ temporaryChat: false, serverChatId: null })
    const chat = await pageAssistModel({ model: "tool-model" })
    expect(chat.saveToDb).toBe(true)
  })

  it("forwards failed-turn retry intent through the real model without changing messages", async () => {
    vi.mocked(tldwChat.streamMessage).mockImplementation(async function* () { yield "Recovered" })
    const chat = await pageAssistModel({ model: "tool-model", conversationId: "saved", saveToDb: true, retryFailedTurn: true, clientMessageId: "local-user" })
    for await (const _token of await chat.stream([])) { /* consume */ }
    expect(vi.mocked(tldwChat.streamMessage).mock.calls.at(-1)?.[1]).toMatchObject({ retryFailedTurn: true, clientMessageId: "local-user", conversationId: "saved" })
    vi.mocked(tldwChat.sendMessage).mockResolvedValue("Recovered")
    await chat.invoke([])
    expect(vi.mocked(tldwChat.sendMessage).mock.calls.at(-1)?.[1]).toMatchObject({ retryFailedTurn: true, clientMessageId: "local-user", conversationId: "saved" })
  })

  it("keeps temporary conversations unpersisted even with a stale server id", async () => {
    useStoreMessageOption.setState({ temporaryChat: true, serverChatId: "old-chat" })
    const chat = await pageAssistModel({ model: "tool-model" })
    expect({ saved: chat.saveToDb, id: chat.conversationId }).toEqual({ saved: false, id: undefined })
  })

  it("uses stored chatTools instead of all executable MCP tools", async () => {
    const notesTool = {
      name: "notes.search",
      description: "Search notes",
      parameters: { type: "object", properties: { q: { type: "string" } } },
      canExecute: true
    }
    const slidesTool = {
      name: "slides.list",
      description: "List slides",
      canExecute: true
    }

    useMcpToolsStore.setState({
      tools: [notesTool, slidesTool],
      chatTools: buildResolvedTools([notesTool])
    })

    const chat = await pageAssistModel({ model: "tool-model" })

    expect(chat.toolChoice).toBe("auto")
    expect(chat.extraHeaders).toEqual({
      "X-TLDW-Loop-Compat": "1"
    })
    expect(chat.chatDebugMetadata).toMatchObject({
      toolChoice: "auto",
      toolCounts: {
        discovered: 1,
        executable: 1,
        disabled: 0,
        colliding: 0,
        chatEnabled: 1
      }
    })
    expect(chat.tools).toEqual([
      {
        type: "function",
        function: {
          name: "notes_search",
          description: "Search notes",
          parameters: {
            type: "object",
            properties: { q: { type: "string" } }
          }
        }
      }
    ])
  })

  it("preserves the captured Service Prompt request scope on the model", async () => {
    const requestScope = {
      config: {
        serverUrl: "https://research-one.test",
        authMode: "multi-user" as const
      },
      userId: 42
    }

    const chat = await pageAssistModel({ model: "tool-model", requestScope })

    expect(chat.requestScope).toBe(requestScope)
  })

  it("omits tool choice and tools when no chat tools remain", async () => {
    useMcpToolsStore.setState({
      tools: [
        {
          name: "notes.search",
          description: "Search notes",
          canExecute: true
        }
      ],
      chatTools: []
    })

    const chat = await pageAssistModel({ model: "tool-model" })

    expect(chat.toolChoice).toBeUndefined()
    expect(chat.tools).toBeUndefined()
    expect(chat.extraHeaders).toBeUndefined()
    expect(chat.chatDebugMetadata?.toolOmissionReason).toBe(
      "no_enabled_executable_tools"
    )
  })

  it("omits tools and loop compatibility when the selected model does not support tools", async () => {
    vi.mocked(tldwModels.getModel).mockResolvedValueOnce(modelInfo([]))
    useMcpToolsStore.setState({
      chatTools: buildResolvedTools([
        {
          name: "notes.search",
          description: "Search notes",
          canExecute: true
        }
      ])
    })

    const chat = await pageAssistModel({ model: "plain-model" })

    expect(chat.toolChoice).toBeUndefined()
    expect(chat.tools).toBeUndefined()
    expect(chat.extraHeaders).toBeUndefined()
    expect(chat.chatDebugMetadata?.toolOmissionReason).toBe(
      "model_lacks_tool_capability"
    )
  })

  it("omits tools and loop compatibility when MCP is unhealthy", async () => {
    useMcpToolsStore.setState({
      healthState: "unhealthy",
      chatTools: buildResolvedTools([
        {
          name: "notes.search",
          description: "Search notes",
          canExecute: true
        }
      ])
    })

    const chat = await pageAssistModel({ model: "tool-model" })

    expect(chat.toolChoice).toBeUndefined()
    expect(chat.tools).toBeUndefined()
    expect(chat.extraHeaders).toBeUndefined()
    expect(chat.chatDebugMetadata?.toolOmissionReason).toBe("mcp_unhealthy")
  })

  it("reports absent MCP when the MCP capability is unavailable", async () => {
    useMcpToolsStore.setState({
      healthState: "unavailable",
      chatTools: buildResolvedTools([
        {
          name: "notes.search",
          description: "Search notes",
          canExecute: true
        }
      ])
    })

    const chat = await pageAssistModel({ model: "tool-model" })

    expect(chat.toolChoice).toBeUndefined()
    expect(chat.tools).toBeUndefined()
    expect(chat.extraHeaders).toBeUndefined()
    expect(chat.chatDebugMetadata?.toolOmissionReason).toBe("mcp_absent")
  })

  it("omits tools and loop compatibility when tool choice is none", async () => {
    useStoreMessageOption.setState({ toolChoice: "none" })
    useMcpToolsStore.setState({
      chatTools: buildResolvedTools([
        {
          name: "notes.search",
          description: "Search notes",
          canExecute: true
        }
      ])
    })

    const chat = await pageAssistModel({ model: "tool-model" })

    expect(chat.toolChoice).toBeUndefined()
    expect(chat.tools).toBeUndefined()
    expect(chat.extraHeaders).toBeUndefined()
    expect(chat.chatDebugMetadata?.toolOmissionReason).toBe("tool_choice_none")
  })

  it("omits collision-only tools and reports the resolver counts", async () => {
    const collisionState = buildChatToolFilterState({
      tools: [
        { name: "docs.search", canExecute: true },
        { name: "docs_search", canExecute: true }
      ]
    })
    useMcpToolsStore.setState({
      tools: collisionState.availableTools.map((tool) => tool.tool as any),
      chatTools: collisionState.chatTools,
      toolCounts: collisionState.counts
    })

    const chat = await pageAssistModel({ model: "tool-model" })

    expect(chat.toolChoice).toBeUndefined()
    expect(chat.tools).toBeUndefined()
    expect(chat.extraHeaders).toBeUndefined()
    expect(chat.chatDebugMetadata).toMatchObject({
      toolOmissionReason: "no_enabled_executable_tools",
      toolCounts: {
        discovered: 2,
        executable: 2,
        disabled: 0,
        colliding: 2,
        chatEnabled: 0
      }
    })
  })
})

it("freezes resolved model options into a stateless prepared body before ambient state changes", async () => {
  useStoreChatModelSettings.getState().reset()
  useStoreChatModelSettings.getState().setTemperature(0.23)
  useStoreChatModelSettings.setState({ slashCommandInjectionMode: "preface" })
  useStoreMessageOption.setState({
    serverChatId: "ambient-chat",
    temporaryChat: false,
    toolChoice: "none"
  })
  const model = await pageAssistModel({
    model: "tool-model",
    clientManagedHistory: true
  })
  const { HumanMessage } = await import("@/types/messages")
  const body = model.prepareClientManagedRequest([new HumanMessage("question")])
  useStoreChatModelSettings.getState().setTemperature(1.9)
  useStoreMessageOption.setState({ serverChatId: "other-chat" })
  expect(body).toMatchObject({
    temperature: 0.23,
    slash_command_injection_mode: "preface",
    save_to_db: false,
    messages: [{ role: "user", content: "question" }]
  })
  expect(body.conversation_id).toBeUndefined()
  expect(body.history_message_limit).toBeUndefined()
  expect(body.history_message_order).toBeUndefined()
})

it("rejects ambiguous credential-bearing provider extensions before creating provenance", async () => {
  const model = await pageAssistModel({
    model: "tool-model",
    clientManagedHistory: true,
    extraBody: '{"api_key":"private-token"}'
  })
  const { HumanMessage } = await import("@/types/messages")
  expect(() =>
    model.prepareClientManagedRequest([new HumanMessage("question")])
  ).toThrow("unsupported_history_custom_provider_body")
})

it("forwards default and custom max_tool_calls on tool-enabled chat requests", async () => {
  const { HumanMessage } = await import("@/types/messages")
  useStoreMessageOption.setState({ toolChoice: "auto" })

  const defaultToolModel = await pageAssistModel({
    model: "tool-model",
    clientManagedHistory: true,
    toolChoice: "auto",
    tools: [
      {
        type: "function",
        function: { name: "watchlists.list", parameters: { type: "object", properties: {} } }
      }
    ]
  })
  const defaultBody = defaultToolModel.prepareClientManagedRequest([new HumanMessage("hi")])
  expect(defaultBody.max_tool_calls).toBe(250)

  const customToolModel = await pageAssistModel({
    model: "tool-model",
    clientManagedHistory: true,
    maxToolCalls: 420
  })
  const customBody = customToolModel.prepareClientManagedRequest([new HumanMessage("hi")])
  expect(customBody.max_tool_calls).toBe(420)
})
