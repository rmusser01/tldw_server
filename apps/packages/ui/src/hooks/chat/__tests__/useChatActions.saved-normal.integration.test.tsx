import { useResearchActorScene } from "@/components/Option/ResearchWorkspace/ChatPane/useResearchActorScene"
import { useWorkspaceStore } from "@/store/workspace"
import type { MessageHistory } from "@/db/dexie/types"
import React from "react"
import i18n from "i18next"
import { ConfigProvider, notification } from "antd"
import {
  act,
  fireEvent,
  renderHook,
  screen,
  waitFor
} from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { ChatTldw } from "@/models/ChatTldw"
import { chatRagMethods } from "@/services/tldw/domains/chat-rag"
import { useChatActions as useRawChatActions } from "../useChatActions"
import { captureActorSceneSendForTarget } from "../actor-scene-source"
import { captureChatDraftSource } from "../chat-draft-transition"
import { captureActorSettingsTarget } from "@/utils/actor-settings-target"
import { createDefaultActorSettings } from "@/types/actor"
import { useServerChatLoader } from "../useServerChatLoader"
import { useServerChatHistoryId } from "../useServerChatHistoryId"
import { useActorStore } from "@/store/actor"
import type { ChatScope } from "@/types/chat-scope"
import { usePlaygroundPersistence } from "@/components/Option/Playground/hooks/usePlaygroundPersistence"
import type { Message } from "@/store/option"
import { useStoreMessageOption } from "@/store/option"
import { usePlaygroundSessionStore } from "@/store/playground-session"
import { reconcileServerChatMessages, serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror"
import { useComposerQueue } from "@/components/Chat/composer/hooks/useComposerQueue"
import { decodeChatErrorPayload } from "@/utils/chat-error-message"
import { deriveSingleUserApiKeyCredentialScope } from "@/services/chat-surface-scope"
import { resolveServicePromptScope } from "@/services/service-prompts"
import { generateHistory } from "@/utils/generate-history"

const mocks = vi.hoisted(() => {
  // Creation-ordered deterministic ids (TASK-13523, W3 Task 7). The
  // searchTokens-era mirror paths return rows in primary-key order, so random
  // uuid row ids scramble conversation order differently every run. Real
  // servers issue monotonic message ids, so primary-key order collates with
  // creation order in production; these generators mirror that property.
  // Receipt ids sort before this suite's fixed local ids (for example
  // "original-greeting") and client ids after, keeping captured-row order
  // deterministic.
  let serverIdCounter = 0
  let clientIdCounter = 0
  const nextServerReceiptId = () => `m${String(++serverIdCounter).padStart(12, "0")}`
  const nextClientMessageId = () => `z${String(++clientIdCounter).padStart(12, "0")}`
  return {
  researchAccount: null as null | { requestScope: import("@/services/tldw/domains/service-prompts").ServicePromptRequestScope; isCurrent: () => boolean },
  capability: true as boolean | "error",
  bgRequest: vi.fn(),
  removeMessageById: vi.fn(),
  deleteMessage: vi.fn(),
  createChat: vi.fn(),
  getChat: vi.fn(),
  addChatMessage: vi.fn(),
  listChatMessages: vi.fn(),
  initialize: vi.fn(),
  pageAssistModel: vi.fn(),
  getModel: vi.fn(),
  getModels: vi.fn(),
  realProviderResolution: false,
  ocr: vi.fn(),
  realFormatter: false,
  realPersistence: false,
  greetingEnabled: undefined as boolean | undefined,
  ragSearch: vi.fn(),
  request: vi.fn(),
  streamMessage: vi.fn(),
  saveHistory: vi.fn(),
  saveMessage: vi.fn(),
  ensureHistory: vi.fn(),
  getActorScene: vi.fn<typeof import("@/services/actor-settings").getActorSceneForChat>(),
  linkMirror: vi.fn<typeof import("@/db/dexie/server-chat-mirror").linkServerChatMirror>(),
  injectActor: vi.fn<typeof import("@/utils/actor").maybeInjectActorMessage>(),
  notifyError: vi.fn(),
  rows: [] as MessageHistory,
  mirrorHistories: new Map<string, Record<string, unknown>>(),
  withLoader: false,
  selectionRevision: 0,
  assistantLoading: false,
  serverRows: new Map<
    string,
    Array<{ id?: string; role: string; content: string; metadata_extra?: Record<string, unknown>; images?: string[]; version?: number; parent_message_id?: string | null }>
  >(),
  watches: new Set<{ tldwConfig: (change: { newValue: unknown }) => void }>(),
  config: {
    serverUrl: "https://chat.test",
    authMode: "single-user",
    apiKey: "synthetic-a"
  },
  nextServerReceiptId,
  nextClientMessageId
}})

vi.mock("@/hooks/useChatDraftOwner", () => ({
  useChatDraftOwner: () => ({
    requestScope: mocks.researchAccount?.requestScope ?? null,
    isCurrent: mocks.researchAccount?.isCurrent ?? (() => false)
  })
}))

vi.mock("@/services/background-proxy", () => ({ bgRequest: (...args: unknown[]) => mocks.bgRequest(...args), bgStream: vi.fn(), bgUpload: vi.fn() }))

// useChatActions loads the connection store, which constructs the config service with this serde.
vi.mock("@/utils/safe-storage", () => ({
  safeStorageSerde: {
    serializer: JSON.stringify,
    deserializer: (value: unknown) => (typeof value === "string" ? JSON.parse(value) : value)
  },
  createSafeStorage: () => ({
    get: async () => undefined,
    set: vi.fn(),
    remove: vi.fn(),
    watch: (watch: { tldwConfig: (change: { newValue: unknown }) => void }) =>
      mocks.watches.add(watch),
    unwatch: (watch: { tldwConfig: (change: { newValue: unknown }) => void }) =>
      mocks.watches.delete(watch)
  })
}))
vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: () => false
}))
vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: { getCurrentUser: vi.fn() }
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getMessage: vi.fn(),
    deleteMessage: mocks.deleteMessage,
    initialize: mocks.initialize,
    getConfig: async () => mocks.config,
    ensureConfigForRequest: async () => mocks.config,
    createChat: mocks.createChat,
    getChat: mocks.getChat,
    addChatMessage: mocks.addChatMessage,
    listChatMessages: mocks.listChatMessages,
    ragSearch: mocks.ragSearch,
    request: mocks.request,
    listServicePrompts: async () => {
      const { ServicePromptApiError } = await import("@/services/tldw/domains/service-prompts")
      throw new ServicePromptApiError("Legacy server", { status: 404 })
    }
  }
}))
vi.mock("@/services/tldw", async () => {
  const actual = await vi.importActual<typeof import("@/services/tldw")>("@/services/tldw")
  return { ...actual, tldwModels: { ...actual.tldwModels, getModel: async (model: string) => {
    const info = await mocks.getModel(model)
    return info ? { id: model, provider: "openai", ...info } : info
  }, getModels: mocks.getModels }, tldwChat: { ...actual.tldwChat, streamMessage: mocks.streamMessage } }
})
vi.mock("@/models", () => ({ pageAssistModel: mocks.pageAssistModel }))
vi.mock("@/services/title", () => ({
  generateTitle: async () => "First question"
}))
vi.mock("@/services/tldw-server", () => ({
  LEGACY_SERVICE_PROMPT_DEFAULTS: {
    "chat.rag.answer": { template: "Context: {context}\nQuestion: {question}" },
    "chat.rag.question_rewrite": { template: "History: {chat_history}\nQuestion: {question}" }
  },
  promptForRag: async () => ({ ragPrompt: "Context: {context}\nQuestion: {question}", ragQuestionPrompt: "History: {chat_history}\nQuestion: {question}" }),
  systemPromptForNonRagOption: async () => "",
  getDefaultApiProvider: async () => "openai"
}))
vi.mock("@/services/model-settings", async () => ({
  ...await vi.importActual<typeof import("@/services/model-settings")>("@/services/model-settings"),
  getAllDefaultModelSettings: async () => ({}),
  getModelSettings: async () => ({})
}))
vi.mock("@/utils/resolve-api-provider", async () => {
  const actual = await vi.importActual<typeof import("@/utils/resolve-api-provider")>("@/utils/resolve-api-provider")
  return { ...actual, resolveApiProviderForModel: async (options: Parameters<typeof actual.resolveApiProviderForModel>[0]) =>
    mocks.realProviderResolution ? actual.resolveApiProviderForModel(options) : "openai" }
})
vi.mock("@/utils/ocr", () => ({ processImageForOCR: mocks.ocr }))
// Existing transport-independent cases retain their simple fixture; image-input
// controls use the real formatter and model factory, with only OCR disabled.
vi.mock("@/utils/human-message", async () => {
  const { HumanMessage } = await vi.importActual<typeof import("@/types/messages")>("@/types/messages")
  const actual = await vi.importActual<typeof import("@/utils/human-message")>("@/utils/human-message")
  return { humanMessageFormatter: async (options: Parameters<typeof actual.humanMessageFormatter>[0]) =>
    mocks.realFormatter ? actual.humanMessageFormatter(options) : Array.isArray(options.content) && options.content.some(part => part.type === "image_url")
      ? new HumanMessage({ content: options.content })
      : { role: "user", content: Array.isArray(options.content) ? options.content[0]?.type === "text" ? options.content[0].text : "" : options.content }
  }
})
vi.mock("@/utils/actor", async original => ({
  ...await original<typeof import("@/utils/actor")>(),
  maybeInjectActorMessage: mocks.injectActor
}))
vi.mock("@/db/dexie/server-chat-mirror", async original => ({
  ...await original<typeof import("@/db/dexie/server-chat-mirror")>(),
  linkServerChatMirror: mocks.linkMirror
}))
vi.mock("@/services/actor-settings", async original => ({
  ...await original<typeof import("@/services/actor-settings")>(),
  getActorSceneForChat: mocks.getActorScene
}))
vi.mock("@/db/dexie/schema", () => ({ db: {
  chatHistories: {
    get: async (id: string) => mocks.mirrorHistories.get(id),
    update: async (id: string, patch: Record<string, unknown>) => {
      const row = mocks.mirrorHistories.get(id)
      if (row) mocks.mirrorHistories.set(id, { ...row, ...patch })
    }
  },
  messages: {
    get: async (id: string) => mocks.rows.find(row => row.id === id),
    where: (field: string) => ({ equals: (value: unknown) => ({ toArray: async () => mocks.rows.filter(row => row[field] === value) }) }),
    add: async (row: MessageHistory[number]) => { mocks.rows.push(row); return row.id },
    put: async (row: MessageHistory[number]) => {
      const index = mocks.rows.findIndex(item => item.id === row.id)
      if (index < 0) mocks.rows.push(row)
      else mocks.rows[index] = row
      return row.id
    },
    bulkGet: async (ids: string[]) => ids.map(id => mocks.rows.find(row => row.id === id)),
    bulkPut: async (rows: MessageHistory) => {
      for (const row of rows) {
        const index = mocks.rows.findIndex(item => item.id === row.id)
        if (index < 0) mocks.rows.push(row)
        else mocks.rows[index] = row
      }
    },
    delete: async (id: string) => {
      const index = mocks.rows.findIndex(row => row.id === id)
      if (index >= 0) mocks.rows.splice(index, 1)
    }
  },
  searchTokens: {
    bulkPut: async () => undefined
  }
} }))
vi.mock("@/hooks/useSelectedAssistant", () => ({
  getSelectedAssistantOperationRevision: () => mocks.selectionRevision,
  useSelectedAssistant: () => [null, setLoaderSelection, { isLoading: mocks.assistantLoading }]
}))
function setLoaderSelection() { mocks.selectionRevision++ }

vi.mock("@/db/dexie/helpers", async () => {
  const actual = await vi.importActual<typeof import("@/db/dexie/helpers")>("@/db/dexie/helpers")
  return {
  ...actual,
  acknowledgeSavedUserMessage: async (historyId: string, id: string, serverMessageId: string) => {
    const row = mocks.rows.find(row => row.history_id === historyId && row.id === id && row.role === "user")
    if (row) {
      if (row.serverMessageId && row.serverMessageId !== serverMessageId) throw new Error("The saved user message changed. Reload the conversation before retrying.")
      row.serverMessageId = serverMessageId
    }
  },
  generateID: () => mocks.nextClientMessageId(),
  saveHistory: mocks.saveHistory,
  saveMessage: (...args: Parameters<typeof actual.saveMessage>) => mocks.realPersistence ? actual.saveMessage(...args) : mocks.saveMessage(...args),
  updateHistory: vi.fn(),
  updateMessage: vi.fn(),
  updateMessageMedia: vi.fn(),
  removeMessageByIndex: vi.fn(),
  removeMessageById: mocks.removeMessageById,
  formatToChatHistory: (items: Parameters<typeof actual.formatToChatHistory>[0]) => mocks.realPersistence ? actual.formatToChatHistory(items) : items,
  formatToMessage: (items: MessageHistory) => mocks.realPersistence ? actual.formatToMessage(items) : mocks.withLoader ? items.map(row => ({
    ...row, id: row.id, serverMessageId: row.serverMessageId, message: row.content,
    isBot: row.role !== "user", name: row.name || "You", sources: row.sources || [],
    parentMessageId: row.parent_message_id
  })) : items,
  getSessionFiles: async () => [],
  getPromptById: async () => null,
  updateLastUsedModel: vi.fn(),
  updateLastUsedPrompt: vi.fn(),
  updateChatHistoryCreatedAt: vi.fn(),
  addFileToSession: vi.fn()
} })
vi.mock("@/db/dexie/chat-persistence-transaction", () => ({
  runChatPersistenceTransaction: async (
    signal: AbortSignal | undefined,
    work: () => Promise<unknown>
  ) => {
    if (signal?.aborted)
      throw new DOMException("Request scope changed", "AbortError")
    const result = await work()
    if (signal?.aborted)
      throw new DOMException("Request scope changed", "AbortError")
    return result
  }
}))
vi.mock("@/db/dexie/nickname", () => ({
  getModelNicknameByID: async () => null
}))
vi.mock("@/db/dexie/branch", () => ({ generateBranchFromMessageIds: vi.fn() }))
vi.mock("@/services/chat-settings", () => ({
  syncChatSettingsForServerChat: vi.fn()
}))
vi.mock("@/services/tldw/server-capabilities", () => ({
  getServerCapabilities: async () => {
    if (mocks.capability === "error") throw new Error("Capabilities unavailable")
    return { hasChatSaveToDb: mocks.capability }
  }
}))
vi.mock("@/hooks/chat/useChatSettingsRecord", () => ({
  useChatSettingsRecord: () => {
    // Keep the real hook's draft subscriptions while isolating settings storage.
    useStoreMessageOption((state) => state.chatDraftAddress)
    useStoreMessageOption((state) => state.chatDraftRevision)
    return { settings: { greetingEnabled: mocks.greetingEnabled }, updateSettings: vi.fn() }
  }
}))
vi.mock("@/hooks/playground", () => ({
  usePersistenceMode: () => ({
    persistenceTooltip: "Saved",
    focusConnectionCard: vi.fn(),
    getPersistenceModeLabel: () => "Saved"
  })
}))
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => [defaultValue, vi.fn()]
}))

const deferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (reason: unknown) => void
  const promise = new Promise<T>((done, fail) => {
    resolve = done
    reject = fail
  })
  return { promise, resolve, reject }
}

const createHookOptions = () => ({
  t: ((_key: string, fallback?: string) => fallback || _key) as Parameters<typeof useChatActions>[0]["t"],
  notification: {
    error: mocks.notifyError,
    warning: vi.fn(),
    info: vi.fn(),
    success: vi.fn(),
    open: vi.fn(),
    destroy: vi.fn()
  },
  abortController: null,
  setAbortController: vi.fn(),
  messages: [],
  setMessages: vi.fn(),
  history: [],
  setHistory: vi.fn(),
  historyId: "history-persona",
  setHistoryId: vi.fn(),
  temporaryChat: false,
  selectedModel: "deepseek-chat",
  useOCR: false,
  selectedSystemPrompt: null,
  selectedKnowledge: null,
  toolChoice: "auto" as const,
  webSearch: false,
  currentChatModelSettings: {
    apiProvider: "openai",
    setSystemPrompt: vi.fn()
  },
  setIsSearchingInternet: vi.fn(),
  setIsProcessing: vi.fn(),
  setStreaming: vi.fn(),
  setActionInfo: vi.fn(),
  fileRetrievalEnabled: false,
  ragMediaIds: null,
  ragSearchMode: "hybrid" as const,
  ragTopK: 8,
  ragEnableGeneration: true,
  ragEnableCitations: true,
  ragSources: [],
  ragAdvancedOptions: {},
  serverChatId: null,
  serverChatTitle: null,
  serverChatCharacterId: null,
  serverChatAssistantKind: null,
  serverChatAssistantId: null,
  serverChatPersonaMemoryMode: null,
  serverChatMetaLoaded: false,
  serverChatState: "in-progress" as const,
  serverChatTopic: null,
  serverChatClusterId: null,
  serverChatSource: null,
  serverChatExternalRef: null,
  setServerChatId: vi.fn(),
  setServerChatTitle: vi.fn(),
  setServerChatCharacterId: vi.fn(),
  setServerChatAssistantKind: vi.fn(),
  setServerChatAssistantId: vi.fn(),
  setServerChatPersonaMemoryMode: vi.fn(),
  setServerChatMetaLoaded: vi.fn(),
  setServerChatState: vi.fn(),
  setServerChatVersion: vi.fn(),
  setServerChatTopic: vi.fn(),
  setServerChatClusterId: vi.fn(),
  setServerChatSource: vi.fn(),
  setServerChatExternalRef: vi.fn(),
  ensureServerChatHistoryId: vi.fn(async () => "history-persona"),
  contextFiles: [],
  setContextFiles: vi.fn(),
  documentContext: null,
  setDocumentContext: vi.fn(),
  uploadedFiles: [],
  compareModeActive: false,
  compareSelectedModels: [],
  compareMaxModels: 3,
  compareFeatureEnabled: false,
  markCompareHistoryCreated: vi.fn(),
  replyTarget: null,
  clearReplyTarget: vi.fn(),
  messageSteeringPrompts: null,
  setSelectedQuickPrompt: vi.fn(),
  setSelectedSystemPrompt: vi.fn(),
  invalidateServerChatHistory: vi.fn(),
  selectedCharacter: null,
  selectedAssistant: null,
  messageSteeringMode: "none" as const,
  messageSteeringForceNarrate: false,
  clearMessageSteering: vi.fn()
})

const NotificationContext = React.createContext<
  ReturnType<typeof notification.useNotification>[0] | null
>(null)
const NotificationHost = ({ children }: React.PropsWithChildren) => {
  const [api, holder] = notification.useNotification()
  return (
    <ConfigProvider theme={{ token: { motion: false } }}>
      <NotificationContext.Provider value={api}>
        {holder}
        {children}
      </NotificationContext.Provider>
    </ConfigProvider>
  )
}

const loaderTranslate = ((_key: string, options?: { defaultValue?: string }) => options?.defaultValue || _key) as Parameters<typeof useServerChatLoader>[0]["t"]
const loaderNotification = { error: mocks.notifyError }
const ServerLoaderHost = ({ children }: React.PropsWithChildren) => {
  useServerChatLoader({ ensureServerChatHistoryId: mocks.ensureHistory, notification: loaderNotification, t: loaderTranslate })
  return <>{children}</>
}

// These legacy SDK transport cases receive an original private scene, without H1 capability.
const useChatActions = (options: Parameters<typeof useRawChatActions>[0]) => {
  const actions = useRawChatActions(options)
  const captureOriginalScene = () => {
    const original = useStoreMessageOption.getState()
    const originalConfig = mocks.config
    // The declared single-user fixture uses the same credential-free scope
    // projection as the real resolver, without adding an initialization await
    // before legacy tests' original dispatch boundary.
    const requestScope = { config: { serverUrl: originalConfig.serverUrl, authMode: "single-user" as const,
      expectedSingleUserApiKeyScope: deriveSingleUserApiKeyCredentialScope(originalConfig.authMode, originalConfig.apiKey)! }, userId: null }
    const account = { requestScope, isCurrent: () => mocks.config === originalConfig }
    const captured = captureChatDraftSource(account.isCurrent)
    const address = original.chatDraftAddress
    // Issued server/mirror IDs do not replace the original private Scene or
    // manufacture an H1 owner/view receipt for this SDK fixture.
    const target = captureActorSettingsTarget({ address,
      requestScope, accountIsCurrent: account.isCurrent, isCurrent: captured.isCurrent })
    return captureActorSceneSendForTarget(target, account, captured.isCurrent, account.isCurrent)
  }
  return {
    ...actions,
    onSubmit: async (input: Parameters<typeof actions.onSubmit>[0]) => {
      const originalCapture = input.actorSceneSend ? null : captureOriginalScene()
      return actions.onSubmit({ ...input,
        actorSceneSend: input.actorSceneSend ?? await originalCapture?.read() })
    },
    regenerateLastMessage: async (dispatch?: Parameters<typeof actions.regenerateLastMessage>[0]) => {
      const originalCapture = dispatch?.actorSceneSend ? null : captureOriginalScene()
      const scopedDispatch = { ...dispatch,
        actorSceneSend: dispatch?.actorSceneSend ?? await originalCapture?.read() }
      return actions.regenerateLastMessage(scopedDispatch)
    }
  }
}

const renderWorkspace = (realNotifications = false, withLoader = false, options: Partial<ReturnType<typeof createHookOptions>> = {}) =>
  renderHook(
    ({ ready }) => {
      const notificationApi = React.useContext(NotificationContext)
      const state = useStoreMessageOption()
      const [abortController, setAbortController] = React.useState<AbortController | null>(null)
      const actions = useChatActions({
        ...createHookOptions(),
        ...state,
        abortController,
        setAbortController,
        ...options,
        ensureServerChatHistoryId: mocks.ensureHistory,
        selectedCharacter: null,
        selectedAssistant: null
      })
      const persistence = usePlaygroundPersistence({
        ...state,
        isConnectionReady: ready,
        isFireFoxPrivateMode: false,
        setTemporaryChat: (temporaryChat) =>
          useStoreMessageOption.setState({ temporaryChat }),
        clearChat: vi.fn(),
        selectedCharacter: null,
        selectedAssistantMode: null,
        assistantOverlayActive: false,
        serverPersistenceHintSeen: true,
        setServerPersistenceHintSeen: vi.fn(),
        invalidateServerChatHistory: vi.fn(),
        navigate: vi.fn(),
        notificationApi: notificationApi || createHookOptions().notification,
        t: createHookOptions().t
      } as Parameters<typeof usePlaygroundPersistence>[0])
      const queue = useComposerQueue({
        isConnectionReady: ready,
        isStreaming: state.streaming,
        queuedMessages: state.queuedMessages,
        setQueuedMessages: state.setQueuedMessages,
        sendQueuedRequest: async (item) => {
          await actions.onSubmit({
            message: item.promptText,
            image: item.image
          })
        },
        stopStreamingRequest: vi.fn(),
        resolveConversationId: () => state.historyId,
        buildQueuedDocuments: () => [],
        buildQueuedRequestSnapshot: () => ({
          selectedModel: state.selectedModel
        }),
        isQueuedDispatchBlocked: false,
        cancelCurrentAndRunDisabledReasonText: null
      })
      return { actions, persistence, state, queue }
    },
    {
      initialProps: { ready: true },
      wrapper: withLoader ? ServerLoaderHost : realNotifications ? NotificationHost : undefined
    }
  )

const replaceAuthority = (apiKey: string) => {
  mocks.config = { ...mocks.config, apiKey }
  window.dispatchEvent(new Event("tldw:auth-credentials-changed"))
  for (const watch of mocks.watches)
    if (typeof watch.tldwConfig === "function")
      watch.tldwConfig({ newValue: mocks.config })
}

const seedLocalDraft = () =>
  useStoreMessageOption.setState({
    historyId: "local-draft",
    history: [
      { role: "user", content: "Own draft" },
      { role: "assistant", content: "Own answer" }
    ],
    messages: [
      {
        id: "draft-user",
        isBot: false,
        name: "You",
        message: "Own draft",
        sources: []
      },
      {
        id: "draft-assistant",
        isBot: true,
        name: "Assistant",
        message: "Own answer",
        sources: []
      }
    ]
  })

describe("saved normal Chat pipeline with autosave", () => {
  it.each([
    { name: "both ACKs / capability false", ack: "both", capability: false, expectedFallback: [] },
    { name: "both ACKs / capability error", ack: "both", capability: "error", expectedFallback: [] },
    { name: "both ACKs / capability true control", ack: "both", capability: true, expectedFallback: [] },
    { name: "user ACK only / persist genuinely unsaved assistant", ack: "user", capability: false, expectedFallback: ["assistant"] },
    { name: "assistant ACK only / persist genuinely unsaved user", ack: "assistant", capability: false, expectedFallback: ["user"] },
    { name: "no ACK / ordinary unpersisted text fallback", ack: "none", capability: false, expectedFallback: ["user", "assistant"] },
    { name: "no ACK / ordinary fallback on capability error", ack: "none", capability: "error", expectedFallback: ["user", "assistant"] }
  ])("UAT157 $name", async ({ ack, capability, expectedFallback }) => {
    mocks.capability = capability as boolean | "error"
    mocks.realFormatter = true
    mocks.realPersistence = true
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const image = ack === "none" ? "" : "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg=="
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModel.mockResolvedValue({ id: "vision-test", name: "Vision model", capabilities: ["vision"] })
    mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
      expect(options.saveToDb).toBe(true)
      expect(options.clientMessageId).toBeTruthy()
      const stored = mocks.serverRows.get(options.conversationId)!
      const chunk: Record<string, unknown> = { tldw_conversation_id: options.conversationId }
      if (ack === "both" || ack === "user") {
        stored.push({ id: "canonical-user", role: "user", content: "Image question", images: image ? [image] : [], metadata_extra: { client_message_id: options.clientMessageId } })
        chunk.tldw_user_message_id = "canonical-user"
      }
      if (ack === "both" || ack === "assistant") {
        stored.push({ id: "canonical-answer", role: "assistant", content: "A red square." })
        chunk.tldw_message_id = "canonical-answer"
      }
      onChunk(chunk)
      yield "A red square."
    })
    const view = renderWorkspace()
    act(() => useStoreMessageOption.setState({ selectedModel: "vision-test" }))
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Image question", image }) })
    // These are current stream ACKs; no server loader runs in this fixture.
    if (ack === "both" || ack === "user") {
      expect(mocks.rows.find(row => row.role === "user")?.serverMessageId).toBe("canonical-user")
    }
    if (ack === "both" || ack === "assistant") {
      expect(mocks.rows.find(row => row.role === "assistant")?.serverMessageId).toBe("canonical-answer")
    }
    const roles = mocks.addChatMessage.mock.calls.map(call => call[1].role)
    view.unmount()
    expect(roles).toEqual(expectedFallback)
    expect([...mocks.serverRows.values()].flat().map(row => row.role).sort()).toEqual(["assistant", "user"])
  })

  it.each(["local", "server"])(
    "refuses server mirror deletion without canonical ownership for its %s Reply target",
    async (replyKind) => {
      const localId = "history-A:server:answer"
      const serverId = "canonical-answer"
      mocks.mirrorHistories.set("mirror", {
        id: "mirror",
        server_chat_id: "cedar",
        server_scope_key: serverChatMirrorOwnerKey({
          requestScope: {
            config: {
              serverUrl: mocks.config.serverUrl,
              authMode: "single-user"
            },
            userId: null
          }
        })
      })
      const stored = {
        id: localId,
        history_id: "mirror",
        serverMessageId: serverId,
        serverMessageVersion: 2,
        role: "assistant",
        name: "Cedar",
        content: "Cedar reply",
        createdAt: 1
      }
      const draft = {
        ...stored,
        id: "same-text-draft",
        serverMessageId: undefined
      }
      const otherHistory = {
        ...stored,
        id: "other-history:server:answer",
        history_id: "other-history"
      }
      mocks.rows.push(stored, draft, otherHistory)
      useStoreMessageOption.setState({
        historyId: "mirror",
        serverChatId: "cedar",
        temporaryChat: false,
        messages: [
          {
            id: localId,
            serverMessageId: serverId,
            serverMessageVersion: 2,
            role: "assistant",
            isBot: true,
            name: "Cedar",
            message: "Cedar reply",
            sources: []
          }
        ],
        history: [{ role: "assistant", content: "Cedar reply" }],
        replyTarget: {
          id: replyKind === "local" ? localId : serverId,
          isBot: true,
          preview: "Cedar reply"
        }
      })
      const { result } = renderWorkspace()
      const original = useStoreMessageOption.getState()
      await act(async () => {
        await expect(result.current.actions.deleteMessage(0)).rejects.toThrow(
          "native_history_mutation_unavailable"
        )
      })
      expect(mocks.deleteMessage).not.toHaveBeenCalled()
      expect(
        (await import("@/services/tldw/TldwApiClient")).tldwClient.getMessage
      ).not.toHaveBeenCalled()
      expect(mocks.removeMessageById).not.toHaveBeenCalled()
      expect(mocks.rows).toEqual([stored, draft, otherHistory])
      expect(useStoreMessageOption.getState().messages).toEqual(original.messages)
      expect(useStoreMessageOption.getState().history).toEqual(original.history)
      expect(useStoreMessageOption.getState().replyTarget).toEqual(
        original.replyTarget
      )
    }
  )

  it.each(["immediate", "delayed ACK", "ambiguous ACK"])("UAT131 promotes exact greeting identity through loader, send and reload: %s", async boundary => {
    mocks.withLoader = true
    const greeting = { id: "original-greeting", role: "assistant" as const, isBot: true, name: "Default Assistant", message: "Hello! How can I help you today?", messageType: "character:greeting", images: [], sources: [], createdAt: 1 }
    useStoreMessageOption.setState({ historyId: null, messages: [greeting], history: [{ role: "system", content: "Speak like a pirate. Say ARRR." }, { role: "assistant", content: greeting.message, messageType: greeting.messageType }] })
    const ack = deferred<void>()
    const originalAdd = mocks.addChatMessage.getMockImplementation()!
    mocks.addChatMessage.mockImplementationOnce(async (...args) => {
      const row = await originalAdd(...args)
      if (boundary !== "immediate") await ack.promise
      if (boundary === "ambiguous ACK") throw new Error("Acknowledgement lost after commit")
      return row
    })
    let view = renderWorkspace(false, true)
    await waitFor(() => expect(mocks.addChatMessage).toHaveBeenCalled())
    if (boundary !== "immediate") {
      await act(async () => { await new Promise(resolve => setTimeout(resolve, 300)) })
      expect(mocks.listChatMessages).not.toHaveBeenCalled()
      expect(view.result.current.state.messages.map(row => row.id)).toEqual([greeting.id])
      await act(async () => ack.resolve())
    }
    if (boundary === "ambiguous ACK") {
      await waitFor(() => expect(mocks.notifyError).toHaveBeenCalled())
      await act(async () => view.result.current.persistence.handleSaveChatToServer())
    }
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    const savedSystem = mocks.serverRows.get("chat-1")![0]
    const savedGreeting = mocks.serverRows.get("chat-1")![1]
    expect(view.result.current.state.messages.filter(row => row.role === "assistant")).toMatchObject([{ id: greeting.id, serverMessageId: savedGreeting.id, message: greeting.message }])
    expect(view.result.current.state.messages).toHaveLength(2)
    expect(savedSystem.content).toBe("Speak like a pirate. Say ARRR.")
    expect(mocks.rows.filter(row => row.serverMessageId === savedGreeting.id)).toMatchObject([{ id: greeting.id, content: greeting.message }])
    const sent: Array<Array<{ content: string }>> = []
    mocks.pageAssistModel.mockImplementation(async ({ conversationId }) => new ChatTldw({ model: "test", saveToDb: true, conversationId }))
    mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
      sent.push(messages)
      const stored = mocks.serverRows.get(options.conversationId)!
      stored.push({ id: "next-user", role: "user", content: "Weather?", version: 1 }, { id: "next-reply", role: "assistant", content: "ARRR clear skies", version: 1 })
      onChunk({ tldw_user_message_id: "next-user", tldw_message_id: "next-reply" })
      yield "ARRR clear skies"
    })
    await act(async () => view.result.current.actions.onSubmit({ message: "Weather?", image: "" }))
    expect(sent[0].filter(row => (typeof row.content === "string" ? row.content : JSON.stringify(row.content)).includes(greeting.message))).toHaveLength(1)
    expect(mocks.serverRows.get("chat-1")!.map(row => row.id)).toEqual([savedSystem.id, savedGreeting.id, "next-user", "next-reply"])
    view.unmount()
    act(() => useStoreMessageOption.setState({ messages: [], history: [], serverChatMetaLoaded: false, serverChatLoadState: "idle" }))
    view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(view.result.current.state.messages.filter(row => row.serverMessageId === savedGreeting.id)).toMatchObject([{ id: greeting.id }])
    // The mirror returns rows ordered by primary key (TASK-13523 W3): the
    // optimistic assistant-side row id is minted before the user-side id of
    // the same turn, so the loaded order for the new exchange is
    // [system, greeting, next-reply, next-user] with this suite's
    // creation-ordered ids. Pin that exact order plus the exact membership.
    const expectedMirrorOrder = [...mocks.rows]
      .sort((left, right) => (left.id < right.id ? -1 : left.id > right.id ? 1 : 0))
      .map(row => row.serverMessageId)
    expect(view.result.current.state.messages.map(row => row.serverMessageId)).toEqual(expectedMirrorOrder)
    expect([...expectedMirrorOrder].sort()).toEqual([savedSystem.id, savedGreeting.id, "next-user", "next-reply"].sort())
    expect(mocks.addChatMessage).toHaveBeenCalledTimes(2)
    view.unmount()
  })

  it.each(["late edit", "equal rows", "authority", "new history", "route roundtrip"])("UAT131 preserves captured source identity across %s", async boundary => {
    mocks.withLoader = true
    const original = { id: "source-one", role: "assistant" as const, isBot: true, name: "Assistant", message: "Same greeting", images: [], sources: [] }
    const rows = boundary === "equal rows" ? [original, { ...original, id: "source-two" }] : [original]
    useStoreMessageOption.setState({ historyId: "local-draft", messages: rows, history: rows.map(row => ({ role: row.role, content: row.message })) })
    mocks.mirrorHistories.set("local-draft", { id: "local-draft" })
    mocks.rows.push(...rows.map((row, index) => ({
      id: row.id, role: row.role, name: row.name, content: row.message, history_id: "local-draft", images: [], createdAt: index + 1
    })))
    const ack = deferred<void>()
    const originalAdd = mocks.addChatMessage.getMockImplementation()!
    mocks.addChatMessage.mockImplementationOnce(async (...args) => { const saved = await originalAdd(...args); await ack.promise; return saved })
    const view = renderWorkspace(false, true)
    await waitFor(() => expect(mocks.addChatMessage).toHaveBeenCalledTimes(1))
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 300)) })
    expect(mocks.listChatMessages).not.toHaveBeenCalled()
    await act(async () => {
      if (boundary === "late edit") {
        useStoreMessageOption.getState().setMessages(current => current.map(row => ({ ...row, message: "New local edit" })))
        mocks.rows[0].content = "New local edit"
      } else if (boundary === "authority" || boundary === "new history" || boundary === "route roundtrip") {
        if (boundary === "authority") { replaceAuthority("synthetic-b"); replaceAuthority("synthetic-a") }
        if (boundary === "route roundtrip") {
          usePlaygroundSessionStore.getState().cancelPendingRestore()
          usePlaygroundSessionStore.getState().cancelPendingRestore()
          useStoreMessageOption.setState({ serverChatId: null, messages: [], history: [{ role: "assistant", content: "Replacement context" }] })
        } else useStoreMessageOption.setState({ historyId: "replacement", serverChatId: null, messages: [], history: [] })
      }
      ack.resolve()
    })
    if (boundary === "authority" || boundary === "new history" || boundary === "route roundtrip") {
      expect(mocks.rows[0].serverMessageId).toBeUndefined()
      expect(view.result.current.state.messages).toEqual([])
    } else {
      await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
      const canonical = mocks.serverRows.get("chat-1")!
      expect(view.result.current.state.messages.map(row => [row.id, row.serverMessageId])).toEqual(rows.map((row, index) => [row.id, canonical[index].id]))
      expect(mocks.rows.map(row => [row.id, row.serverMessageId])).toEqual(rows.map((row, index) => [row.id, canonical[index].id]))
      if (boundary === "late edit") {
        expect(view.result.current.state.messages[0].message).toBe("New local edit")
        expect(mocks.rows[0].content).toBe("New local edit")
        expect(canonical[0].content).toBe("Same greeting")
      }
    }
    view.unmount()
  })

  it.each([0, 1])(
    "retains incomplete promotion across same-authority reconnect after %s copies",
    async (copied) => {
      const originalAdd = mocks.addChatMessage.getMockImplementation()!
      if (copied) mocks.addChatMessage.mockImplementationOnce(originalAdd)
      mocks.addChatMessage.mockRejectedValueOnce(new Error("Copy interrupted"))
      seedLocalDraft()
      const { result, rerender } = renderWorkspace(true)
      await screen.findByRole("button", { name: "Retry saving chat" })
      rerender({ ready: false })
      rerender({ ready: true })
      await act(async () => {
        await result.current.actions.onSubmit({
          message: "Blocked follow-up",
          image: ""
        })
      })
      expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      expect(mocks.watches.size).toBe(1)
      fireEvent.click(screen.getByRole("button", { name: "Retry saving chat" }))
      await waitFor(() =>
        expect(mocks.serverRows.get("chat-1")).toHaveLength(2)
      )
      await act(async () => {
        await result.current.actions.onSubmit({
          message: "Follow-up question",
          image: ""
        })
      })
      expect(mocks.createChat).toHaveBeenCalledTimes(1)
      expect(mocks.serverRows.get("chat-1")?.map((row) => row.content)).toEqual(
        [
          "Own draft",
          "Own answer",
          "Follow-up question",
          "Answer: Follow-up question"
        ]
      )
    }
  )

  it.each(["create", "first copy"])(
    "pauses rather than completes when readiness is lost during %s",
    async (boundary) => {
      const blocked = deferred<void>()
      if (boundary === "create") {
        mocks.createChat.mockImplementationOnce(async () => {
          await blocked.promise
          mocks.serverRows.set("chat-1", [])
          return { id: "chat-1" }
        })
      } else {
        const originalAdd = mocks.addChatMessage.getMockImplementation()!
        mocks.addChatMessage.mockImplementationOnce(async (...args) => {
          await blocked.promise
          return originalAdd(...args)
        })
      }
      seedLocalDraft()
      const { result, rerender } = renderWorkspace(true)
      await waitFor(() =>
        expect(
          boundary === "create" ? mocks.createChat : mocks.addChatMessage
        ).toHaveBeenCalledTimes(1)
      )
      rerender({ ready: false })
      await act(async () => {
        blocked.resolve()
      })
      await screen.findByRole("button", { name: "Retry saving chat" })
      expect(result.current.state.serverChatId).toBe("chat-1")
      expect(mocks.serverRows.get("chat-1")).toHaveLength(
        boundary === "create" ? 0 : 1
      )
      expect(mocks.listChatMessages).not.toHaveBeenCalled()
      expect(screen.getByText("Reconnect to the server, then retry saving this chat.")).toBeInTheDocument()
      rerender({ ready: true })
      fireEvent.click(screen.getByRole("button", { name: "Retry saving chat" }))
      await waitFor(() =>
        expect(mocks.serverRows.get("chat-1")).toHaveLength(2)
      )
      expect(mocks.createChat).toHaveBeenCalledTimes(1)
      expect(mocks.listChatMessages).toHaveBeenCalledWith(
        "chat-1",
        { limit: 200, offset: 0, render_placeholders: false },
        expect.objectContaining({ fresh: true })
      )
    }
  )

  it.each(["create", "acknowledged copy"])(
    "blocks changed server history after a readiness pause during %s",
    async (boundary) => {
      const blocked = deferred<void>()
      if (boundary === "create") {
        mocks.createChat.mockImplementationOnce(async () => {
          await blocked.promise
          mocks.serverRows.set("chat-1", [])
          return { id: "chat-1" }
        })
      } else {
        const originalAdd = mocks.addChatMessage.getMockImplementation()!
        mocks.addChatMessage.mockImplementationOnce(async (...args) => {
          await blocked.promise
          return originalAdd(...args)
        })
      }
      seedLocalDraft()
      const { result, rerender } = renderWorkspace(true)
      await waitFor(() =>
        expect(
          boundary === "create" ? mocks.createChat : mocks.addChatMessage
        ).toHaveBeenCalledTimes(1)
      )
      rerender({ ready: false })
      await act(async () => blocked.resolve())
      await screen.findByRole("button", { name: "Retry saving chat" })
      const stored = mocks.serverRows.get("chat-1")!
      if (boundary === "create") {
        stored.push({
          id: "another-tab-row",
          role: "user",
          content: "Another tab changed this history"
        })
      } else {
        stored[0].id = "replaced-by-another-tab"
      }
      rerender({ ready: true })
      fireEvent.click(screen.getByRole("button", { name: "Retry saving chat" }))
      await act(async () => {})
      await act(async () => {
        await result.current.actions.onSubmit({
          message: "Must remain blocked",
          image: ""
        })
      })
      expect(mocks.addChatMessage).toHaveBeenCalledTimes(
        boundary === "create" ? 0 : 1
      )
      expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      expect(mocks.createChat).toHaveBeenCalledTimes(1)
      expect(
        screen.getByRole("button", { name: "Retry saving chat" })
      ).toBeInTheDocument()
      expect(screen.getByText(
        "The saved chat history changed. Keep this chat and check the history on the server before trying again."
      )).toBeInTheDocument()
    }
  )

  it("reconciles literal placeholder text using raw listing content", async () => {
    const originalAdd = mocks.addChatMessage.getMockImplementation()!
    mocks.addChatMessage.mockImplementationOnce(originalAdd)
    mocks.addChatMessage.mockRejectedValueOnce(new Error("Copy interrupted"))
    mocks.listChatMessages.mockImplementation(async (id, params) =>
      mocks.serverRows.get(id)!.map((row) => ({
        ...row,
        content:
          params.render_placeholders === false
            ? row.content
            : row.content
                .replace("{{user}}", "User")
                .replace("<CHAR>", "Assistant")
      }))
    )
    seedLocalDraft()
    const text = "Explain {{user}} and <CHAR>"
    useStoreMessageOption.setState((state) => ({
      messages: state.messages.map((row, index) =>
        index === 0 ? { ...row, message: text } : row
      ),
      history: [
        { role: "user", content: text },
        { role: "assistant", content: "Own answer" }
      ]
    }))
    const { result } = renderWorkspace(true)
    fireEvent.click(
      await screen.findByRole("button", { name: "Retry saving chat" })
    )
    await waitFor(() => expect(mocks.serverRows.get("chat-1")).toHaveLength(2))
    expect(result.current.state.history[0].content).toBe(text)
    expect(mocks.serverRows.get("chat-1")?.[0].content).toBe(text)
  })

  beforeEach(() => {
    mocks.assistantLoading = false
    mocks.capability = true
    vi.clearAllMocks()
    mocks.rows.length = 0
    mocks.mirrorHistories.clear()
    mocks.withLoader = false
    mocks.realFormatter = false
    mocks.realPersistence = false
    mocks.greetingEnabled = undefined
    mocks.realProviderResolution = false
    mocks.injectActor.mockImplementation(async history => history)
    mocks.getModels.mockResolvedValue([])
    mocks.ragSearch.mockReset()
    mocks.request.mockReset()
    mocks.getModel.mockResolvedValue({ id: "test-model", name: "Test model", capabilities: [] })
    mocks.researchAccount = null
    mocks.ocr.mockResolvedValue("Explicit OCR text")
    mocks.selectionRevision = 0
    mocks.serverRows.clear()
    mocks.watches.clear()
    mocks.config = {
      serverUrl: "https://chat.test",
      authMode: "single-user",
      apiKey: "synthetic-a"
    }
    useStoreMessageOption.setState(
      {
        ...useStoreMessageOption.getInitialState(),
        temporaryChat: false,
        selectedModel: "llama/test-model"
      },
      true
    )
    mocks.initialize.mockResolvedValue(undefined)
    useStoreMessageOption.getState().startNewChatDraft(false)
    mocks.getActorScene.mockImplementation(async ({ target }) => ({ target: target!, settings: createDefaultActorSettings(), originalRecord: null, origin: "default", profileUnavailable: false }))
    mocks.createChat.mockImplementation(async (payload) => {
      const id = `chat-${mocks.serverRows.size + 1}`
      mocks.serverRows.set(id, [])
      return { id, title: payload.title, source: payload.source, version: 1 }
    })
    mocks.getChat.mockImplementation(async (id) => ({
      id,
      scope_type: "global"
    }))
    mocks.addChatMessage.mockImplementation(async (id, row) => {
      const stored = { ...row, id: mocks.nextServerReceiptId(), version: 1 }
      mocks.serverRows.get(id)!.push(stored)
      return stored
    })
    mocks.listChatMessages.mockImplementation(async (id, params) =>
      mocks.serverRows
        .get(id)!
        .slice(params.offset, params.offset + params.limit)
    )
    mocks.saveHistory.mockResolvedValue({ id: "local-1" })
    mocks.saveMessage.mockImplementation(async (row) => {
      mocks.rows.push(row)
    })
    mocks.ensureHistory.mockImplementation(async (chatId, title, _signal, snapshot, sceneSend) => {
      const localId = useStoreMessageOption.getState().historyId || "local-1"
      if (snapshot) mocks.mirrorHistories.set(localId, { id: localId, title, server_chat_id: chatId, server_scope_key: serverChatMirrorOwnerKey(snapshot) })
      if (sceneSend && sceneSend.acceptHistoryMirror?.(localId) !== true) throw new Error("actor_settings_scope_changed")
      useStoreMessageOption
        .getState()
        .setHistoryId(localId, { preserveServerChatId: true })
      if (sceneSend && !sceneSend.isCurrent()) throw new Error("actor_settings_scope_changed")
      return localId
    })
    mocks.pageAssistModel.mockImplementation(async ({ conversationId }) => {
      const saved = !useStoreMessageOption.getState().temporaryChat
      // The transport creates an implicit default-character chat only when the
      // application fails to provide the canonical saved conversation.
      const id = saved ? (conversationId ?? "implicit-chat") : undefined
      if (id && !mocks.serverRows.has(id)) mocks.serverRows.set(id, [])
      return {
        saveToDb: saved,
        conversationId: id,
        stream: async function* (
          messages: Array<{ role: string; content: string }>
        ) {
          const question = messages[messages.length - 1].content
          if (id)
            mocks.serverRows
              .get(id)!
              .push(
                { role: "user", content: question },
                { role: "assistant", content: `Answer: ${question}` }
              )
          yield `Answer: ${question}`
        }
      }
    })
  })

  it.each([false, true])("preserves imported request history when the workspace restores after hook mount (StrictMode=%s)", async strict => {
    const restoredMessages: Message[] = [
      { id: "import-user", role: "user", isBot: false, name: "You", message: "Remember the Education proposal.", sources: [], images: [] },
      { id: "import-answer", role: "assistant", isBot: true, name: "Assistant", message: "The proposal is on printed page 319.", sources: [], images: [] }
    ]
    const restoredHistory = restoredMessages.map(row => ({ role: row.role!, content: row.message }))
    const hook = renderHook(() => {
      const state = useStoreMessageOption()
      const actions = useChatActions({ ...createHookOptions(), ...state })
      const restored = React.useRef(false)
      // ChatPane restores its workspace once; StrictMode replays the child hook's effects.
      React.useEffect(() => {
        if (restored.current) return
        restored.current = true
        const current = useStoreMessageOption.getState()
        current.setMessages(restoredMessages)
        current.setHistory(restoredHistory)
        current.setHistoryId("imported-local-history", { preserveServerChatId: true })
        current.setServerChatId(null)
      }, [])
      return { state, actions }
    }, { wrapper: strict ? React.StrictMode : React.Fragment })
    await waitFor(() => expect(hook.result.current.state.messages).toEqual(restoredMessages))
    expect(hook.result.current.state.history).toEqual(restoredHistory)
    expect(hook.result.current.state.serverChatId).toBeNull()
    expect(mocks.createChat).not.toHaveBeenCalled()
    // Both ordinary Chat and RAG format this restored history for inference.
    const inferenceMessages = generateHistory(hook.result.current.state.history, hook.result.current.state.selectedModel!)
    expect(JSON.stringify(inferenceMessages)).toContain(restoredMessages[0].message)
    expect(JSON.stringify(inferenceMessages)).toContain(restoredMessages[1].message)
    hook.unmount()
  })

  it("still projects greeting settings on mount and after explicit changes", async () => {
    const greeting: Message = { id: "greeting", role: "assistant", isBot: true, name: "Assistant", message: "Welcome", messageType: "character:greeting", sources: [], images: [] }
    const question: Message = { id: "question", role: "user", isBot: false, name: "You", message: "Keep my question", sources: [], images: [] }
    useStoreMessageOption.setState({ messages: [greeting, question] })
    mocks.greetingEnabled = false
    const hook = renderHook(() => {
      const state = useStoreMessageOption()
      useChatActions({ ...createHookOptions(), ...state })
      return state
    }, { wrapper: React.StrictMode })
    await waitFor(() => expect(hook.result.current.history.map(row => row.content)).toEqual([question.message]))
    mocks.greetingEnabled = true
    hook.rerender()
    await waitFor(() => expect(hook.result.current.history.map(row => row.content)).toEqual([greeting.message, question.message]))
    mocks.greetingEnabled = false
    hook.rerender()
    await waitFor(() => expect(hook.result.current.history.map(row => row.content)).toEqual([question.message]))
    expect(hook.result.current.messages).toEqual([greeting, question])
    hook.unmount()
  })

  it("publishes a current Temporary full-chat reply after an address-only draft change", async () => {
    useStoreMessageOption.setState({ temporaryChat: true })
    useStoreMessageOption.getState().startNewChatDraft()
    const source = useStoreMessageOption.getState()
    const fixedOptions = { ...createHookOptions(), ...source }
    const hook = renderHook(() => {
      const [abortController, setAbortController] =
        React.useState<AbortController | null>(null)
      return useChatActions({
        ...fixedOptions,
        abortController,
        setAbortController
      } as Parameters<typeof useChatActions>[0])
    })
    try {
      act(() => useStoreMessageOption.getState().startNewChatDraft())
      hook.rerender()
      expect(useStoreMessageOption.getState().messages).toBe(source.messages)
      expect(useStoreMessageOption.getState().historyId).toBe(source.historyId)
      await act(async () => {
        await hook.result.current.onSubmit({
          message: "Fresh Temporary request",
          image: ""
        })
      })
      expect(useStoreMessageOption.getState().historyId).toBe("temp")
      expect(useStoreMessageOption.getState().messages.at(-1)?.message).toBe(
        "Answer: Fresh Temporary request"
      )
      expect(mocks.createChat).not.toHaveBeenCalled()
    } finally {
      hook.unmount()
    }
  })

  it("UAT103 deleting a local diagnostic does not remove equal genuine prompt text", async () => {
    const generationInfo = { mode: "rag" as const, grounded: false, reason: "selected_source_retrieval_failed" }
    const messages = [
      { id: "diagnostic-user", isBot: false, name: "You", message: "Repeated question", sources: [], generationInfo },
      { id: "diagnostic-answer", isBot: true, name: "Assistant", message: "Repeated answer", sources: [], generationInfo, parentMessageId: "diagnostic-user" },
      { id: "real-user", isBot: false, name: "You", message: "Repeated question", sources: [] },
      { id: "real-answer", isBot: true, name: "Assistant", message: "Repeated answer", sources: [], parentMessageId: "real-user" }
    ]
    useStoreMessageOption.setState({ temporaryChat: true, messages,
      history: [{ role: "user", content: "Repeated question" }, { role: "assistant", content: "Repeated answer" }] })
    const view = renderWorkspace()
    await act(async () => { await view.result.current.actions.deleteMessage(0) })
    expect(view.result.current.state.history).toEqual([{ role: "user", content: "Repeated question" }, { role: "assistant", content: "Repeated answer" }])
    expect(view.result.current.state.messages.map(row => row.id)).toEqual(["diagnostic-answer", "real-user", "real-answer"])
    view.unmount()
  })

  it("UAT103 diagnostic deletion preserves a canonical system row's prompt role", async () => {
    const generationInfo = { mode: "rag", grounded: false, reason: "selected_source_retrieval_failed" }
    useStoreMessageOption.setState({ temporaryChat: true })
    const view = renderWorkspace()
    act(() => useStoreMessageOption.setState({ messages: [
      { id: "system", serverMessageId: "server-system", role: "system", isBot: false, name: "System", message: "Speak like a pirate.", sources: [] },
      { id: "diagnostic-user", role: "user", isBot: false, name: "You", message: "Local question", sources: [], generationInfo },
      { id: "diagnostic-answer", role: "assistant", isBot: true, name: "Assistant", message: "Local diagnostic", sources: [], generationInfo, parentMessageId: "diagnostic-user" }
    ], history: [{ role: "system", content: "Speak like a pirate." }] }))
    await act(async () => { await view.result.current.actions.deleteMessage(1) })
    expect(view.result.current.state.messages.find(row => row.id === "system")).toMatchObject({ serverMessageId: "server-system", role: "system" })
    expect(view.result.current.state.history).toEqual([{ role: "system", content: "Speak like a pirate." }])
    view.unmount()
  })

  it("UAT103 deleting only the diagnostic assistant keeps its exact draft eligible immediately and after reload", async () => {
    mocks.realPersistence = true
    const { formatToMessage, formatToChatHistory } = await import("@/db/dexie/helpers")
    const generationInfo = { mode: "rag", grounded: false, reason: "selected_source_retrieval_failed" }
    const rows: MessageHistory = [
      { name: undefined, id: "diagnostic-user", role: "user", content: "Repeated question", history_id: "local", images: [], generationInfo, createdAt: 1 },
      { name: undefined, id: "diagnostic-answer", role: "assistant", content: "Repeated answer", history_id: "local", images: [], generationInfo, parent_message_id: "diagnostic-user", createdAt: 2 },
      { name: undefined, id: "real-user", role: "user", content: "Repeated question", history_id: "local", images: [], createdAt: 3 },
      { name: undefined, id: "real-answer", role: "assistant", content: "Repeated answer", history_id: "local", images: [], parent_message_id: "real-user", createdAt: 4 }
    ]
    mocks.rows.push(...rows)
    mocks.removeMessageById.mockImplementationOnce(async (historyId, id) => {
      mocks.rows = mocks.rows.filter(row => row.history_id !== historyId || row.id !== id)
    })
    useStoreMessageOption.setState({ temporaryChat: true, historyId: "local", messages: formatToMessage(rows), history: formatToChatHistory(rows) })
    const view = renderWorkspace()
    await act(async () => { await view.result.current.actions.deleteMessage(1) })
    const reloadMessages = formatToMessage(mocks.rows)
    const reloadHistory = formatToChatHistory(mocks.rows)
    expect(mocks.removeMessageById).toHaveBeenCalledWith(
      "local", "diagnostic-answer", undefined,
      { validate_lease: expect.any(Function) }
    )
    expect(view.result.current.state.messages.map(row => row.id)).toEqual(["diagnostic-user", "real-user", "real-answer"])
    expect(reloadMessages.map(row => row.id)).toEqual(["diagnostic-user", "real-user", "real-answer"])
    const promptRows = (history: typeof reloadHistory) => history.map(({ role, content }) => ({ role, content }))
    expect(promptRows(view.result.current.state.history)).toEqual(promptRows(reloadHistory))
    expect(reloadHistory.map(row => row.content)).toEqual(["Repeated question", "Repeated question", "Repeated answer"])
    view.unmount()
  })

  it("UAT103 excludes the local diagnostic from a later global RAG question rewrite", async () => {
    useStoreMessageOption.setState({ temporaryChat: true,
      messages: [
        { id: "prior-user", isBot: false, name: "You", message: "Earlier question", sources: [] },
        { id: "prior-answer", isBot: true, name: "Assistant", message: "Earlier answer", sources: [] }
      ], history: [{ role: "user", content: "Earlier question" }, { role: "assistant", content: "Earlier answer" }] })
    mocks.ragSearch.mockResolvedValue({ documents: [] })
    const view = renderWorkspace(false, false, { ragMediaIds: [42], fileRetrievalEnabled: true })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Local failed source question", image: "" }) })
    const invoke = vi.fn(async () => ({ content: "Rewritten real question" }))
    mocks.pageAssistModel.mockImplementation(async () => ({ invoke, saveToDb: false, stream: async function* () { yield "Real global answer" } }))
    mocks.ragSearch.mockResolvedValue({ documents: [{ content: "Real evidence", metadata: {} }] })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Follow-up question", image: "",
      requestOverrides: { ragMediaIds: [], selectedKnowledge: { id: "knowledge", title: "All sources" } } }) })
    expect(invoke).toHaveBeenCalledTimes(1)
    expect(JSON.stringify(invoke.mock.calls[0])).toContain("Earlier answer")
    expect(JSON.stringify(invoke.mock.calls[0])).not.toContain("Local failed source question")
    expect(JSON.stringify(invoke.mock.calls[0])).not.toContain("did not send this as general chat")
    expect(view.result.current.state.messages.at(-1)?.message).toBe("Real global answer")
    view.unmount()
  })

  it("UAT103 Continue retries an exact pending source diagnostic instead of extending its prose", async () => {
    useStoreMessageOption.setState({ temporaryChat: true,
      messages: [{ id: "prior-user", isBot: false, name: "You", message: "Earlier question", sources: [] }, { id: "prior-answer", isBot: true, name: "Assistant", message: "Earlier answer", sources: [] }],
      history: [{ role: "user", content: "Earlier question" }, { role: "assistant", content: "Earlier answer" }] })
    mocks.ragSearch.mockResolvedValue({ documents: [] })
    const view = renderWorkspace(false, false, { ragMediaIds: [42], fileRetrievalEnabled: true })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Retry source question", image: "" }) })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "", image: "", isContinue: true }) })
    expect(mocks.ragSearch.mock.calls.map(call => call[0])).toEqual(["Retry source question", "Retry source question"])
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    expect(view.result.current.state.history.map(row => row.content)).toEqual(["Earlier question", "Earlier answer"])
    expect(view.result.current.state.messages.filter(row => !row.isBot && row.message === "Retry source question")).toHaveLength(1)
    view.unmount()
  })

  it.each(["validation skipped", "provider failed"])("UAT103 Continue reports the exact diagnostic Retry outcome: %s", async outcome => {
    const generationInfo = { mode: "rag", grounded: false, reason: "selected_source_retrieval_failed" }
    const messages = [
      { id: "diagnostic-user", isBot: false, name: "You", message: "Source question", sources: [], generationInfo },
      { id: "diagnostic-answer", isBot: true, name: "Assistant", message: "Diagnostic", sources: [], generationInfo, parentMessageId: "diagnostic-user" }
    ]
    useStoreMessageOption.setState({ temporaryChat: true, messages, history: [],
      ...(outcome === "validation skipped" ? { selectedModel: "" } : {}) })
    mocks.ragSearch.mockResolvedValue({ documents: [{ content: "Actual evidence", metadata: {} }] })
    mocks.pageAssistModel.mockRejectedValue(new Error("Provider unavailable"))
    const view = renderWorkspace(false, false, { ragMediaIds: [42], fileRetrievalEnabled: true,
      ...(outcome === "validation skipped" ? { selectedModel: "" } : {}) })
    let result: Awaited<ReturnType<typeof view.result.current.actions.onSubmit>> | undefined
    await act(async () => { result = await view.result.current.actions.onSubmit({ message: "", image: "", isContinue: true }) })
    expect(result).toMatchObject({ status: outcome === "validation skipped" ? "skipped" : "failed" })
    if (outcome === "validation skipped") {
      expect(mocks.ragSearch).not.toHaveBeenCalled()
      expect(view.result.current.state.messages).toEqual(messages)
    } else {
      expect(mocks.pageAssistModel).toHaveBeenCalledTimes(1)
    }
    view.unmount()
  })

  it.each(["Complete answer", "Partial answer"])("UAT103 preserves ordinary Continue of %s", async answer => {
    useStoreMessageOption.setState({ temporaryChat: true,
      messages: [{ id: "user", isBot: false, name: "You", message: "Question", sources: [] }, { id: "answer", isBot: true, name: "Assistant", message: answer, sources: [], generationInfo: { interrupted: answer.startsWith("Partial") } }],
      history: [{ role: "user", content: "Question" }, { role: "assistant", content: answer }] })
    mocks.pageAssistModel.mockResolvedValue({ saveToDb: false, stream: async function* () { yield " continued" } })
    const view = renderWorkspace()
    await act(async () => { await view.result.current.actions.onSubmit({ message: "", image: "", isContinue: true }) })
    expect(mocks.ragSearch).not.toHaveBeenCalled()
    expect(view.result.current.state.messages.at(-1)?.message).toBe(answer + " continued")
    expect(view.result.current.state.history.at(-1)?.content).toBe(answer + " continued")
    view.unmount()
  })

  it.each(["retrieval failure", "no evidence"])("UAT103 keeps a %s local through actual action, reload and next completion", async failure => {
    mocks.realPersistence = true
    mocks.withLoader = true
    const { formatToMessage, formatToChatHistory } = await import("@/db/dexie/helpers")
    const initial = [
      { id: "earlier-user", serverMessageId: "earlier-user", role: "user", content: "Earlier real question", history_id: "local-1", name: "You", images: [], createdAt: 1 },
      { id: "earlier-answer", serverMessageId: "earlier-answer", role: "assistant", content: "Earlier real answer", history_id: "local-1", name: "Assistant", images: [], createdAt: 2 }
    ]
    mocks.rows.push(...initial)
    mocks.serverRows.set("source-chat", initial)
    useStoreMessageOption.setState({ historyId: "local-1", serverChatId: "source-chat", serverChatMetaLoaded: true,
      messages: formatToMessage(initial), history: formatToChatHistory(initial) })
    mocks.ragSearch.mockImplementation(async () => {
      if (failure === "retrieval failure") throw new Error("Retrieval unavailable")
      return { documents: [] }
    })
    let view = renderWorkspace(false, false, { ragMediaIds: [42], fileRetrievalEnabled: true })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Local failed source question", image: "" }) })
    expect(mocks.ragSearch).toHaveBeenCalledTimes(1)
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    expect(mocks.addChatMessage).not.toHaveBeenCalled()
    const diagnosticIds = view.result.current.state.messages.slice(2).map(row => row.id)
    expect(diagnosticIds).toHaveLength(2)
    expect(mocks.rows.slice(2)).toMatchObject([
      { role: "user", generationInfo: { mode: "rag", grounded: false } },
      { role: "assistant", generationInfo: { mode: "rag", grounded: false } }
    ])
    view.unmount()
    act(() => useStoreMessageOption.setState({ messages: [], history: [], serverChatLoadState: "idle", serverChatMetaLoaded: false }))
    view = renderWorkspace(false, true, { ragMediaIds: [42], fileRetrievalEnabled: true })
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(view.result.current.state.messages.filter(row => diagnosticIds.includes(row.id))).toHaveLength(2)
    const projected: unknown[][] = []
    mocks.ragSearch.mockResolvedValue({ documents: [{ content: "Rowan opens east on Friday.", metadata: { title: "Rowan" } }] })
    mocks.pageAssistModel.mockImplementation(async ({ conversationId, clientMessageId, retryFailedTurn }) =>
      new ChatTldw({ model: "test", saveToDb: true, conversationId: conversationId ?? useStoreMessageOption.getState().serverChatId, clientMessageId, retryFailedTurn }))
    mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
      projected.push(messages)
      mocks.serverRows.get(options.conversationId)!.push(
        { id: "source-user", role: "user", content: "Real source question" },
        { id: "source-answer", role: "assistant", content: "Rowan opens east on Friday." })
      onChunk({ tldw_user_message_id: "source-user", tldw_message_id: "source-answer" })
      yield "Rowan opens east on Friday."
    })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Real source question", image: "" }) })
    expect(view.result.current.state.messages.at(-1)?.message).toBe("Rowan opens east on Friday.")
    expect(mocks.ragSearch).toHaveBeenCalledTimes(2)
    expect(projected).toHaveLength(1)
    expect(JSON.stringify(projected[0])).toContain("Earlier real answer")
    expect(JSON.stringify(projected[0])).not.toContain("Local failed source question")
    expect(JSON.stringify(projected[0])).not.toContain("did not send this as general chat")
    view.unmount()
    act(() => useStoreMessageOption.setState({ serverChatLoadState: "idle", serverChatMetaLoaded: false }))
    view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(view.result.current.state.messages).toHaveLength(6)
    expect(mocks.serverRows.get("source-chat")).toHaveLength(4)
    expect(view.result.current.state.messages.filter(row => diagnosticIds.includes(row.id))).toHaveLength(2)
    view.unmount()
  })

  it.each([false, true])("UAT103 retries the exact local source question and restores real context (temporary %s)", async temporary => {
    mocks.realPersistence = true
    mocks.serverRows.set("source-chat", [])
    useStoreMessageOption.setState({ temporaryChat: temporary, historyId: temporary ? "temp" : "local-1",
      serverChatId: temporary ? null : "source-chat", serverChatMetaLoaded: true,
      history: [{ role: "user", content: "Earlier question" }, { role: "assistant", content: "Earlier answer" }],
      messages: [
        { id: "older-user", isBot: false, name: "You", message: "Earlier question", sources: [] },
        { id: "older-answer", isBot: true, name: "Assistant", message: "Earlier answer", sources: [] }
      ] })
    mocks.ragSearch.mockResolvedValue({ documents: [] })
    const view = renderWorkspace(false, false, { ragMediaIds: [42], fileRetrievalEnabled: true })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Retry this exact question", image: "" }) })
    const userId = view.result.current.state.messages.find(row => row.message === "Retry this exact question")!.id
    for (let attempt = 0; attempt < 2; attempt++) {
      await act(async () => { await view.result.current.actions.regenerateLastMessage() })
      expect(mocks.ragSearch.mock.calls.at(-1)?.[0]).toBe("Retry this exact question")
      expect(view.result.current.state.history.map(row => row.content)).toEqual(["Earlier question", "Earlier answer"])
    }
    mocks.ragSearch.mockResolvedValue({ documents: [{ content: "Evidence", metadata: {} }] })
    const projected: unknown[][] = []
    mocks.pageAssistModel.mockImplementation(async options => ({
      saveToDb: !temporary, conversationId: options.conversationId,
      userServerMessageId: temporary ? undefined : "retried-user",
      serverMessageId: temporary ? undefined : "retried-answer",
      stream: async function* (messages: unknown[]) { projected.push(messages); yield "Real answer" }
    }))
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(mocks.pageAssistModel.mock.calls.at(-1)?.[0]).toMatchObject({ clientMessageId: userId, retryFailedTurn: false })
    expect(JSON.stringify(projected[0])).toContain("Earlier answer")
    expect(view.result.current.state.messages.filter(row => row.id === userId)).toHaveLength(1)
    expect(view.result.current.state.history.map(row => row.content)).toEqual(["Earlier question", "Earlier answer", "Retry this exact question", "Real answer"])
    view.unmount()
  })

  it.each([undefined, { mode: "rag", grounded: true, reason: "selected_source_retrieval_failed" }, { mode: "normal", grounded: false, reason: "selected_source_retrieval_failed" }])("UAT103 preserves ordinary handled text fallback: %j", async generationInfo => {
    const { __testing__ } = await import("@/hooks/chat-modes/ragMode")
    const preflight = vi.spyOn(__testing__.ragModeDefinition, "preflight").mockResolvedValue({ handled: true, fullText: "Same plain response", saveToDb: false, generationInfo })
    mocks.serverRows.set("source-chat", [])
    useStoreMessageOption.setState({ historyId: "local-1", serverChatId: "source-chat", serverChatMetaLoaded: true })
    const view = renderWorkspace(false, false, { ragMediaIds: [42], fileRetrievalEnabled: true })
    try {
      for (let turn = 0; turn < 2; turn++) {
        await act(async () => { await view.result.current.actions.onSubmit({ message: "Same plain question", image: "" }) })
      }
      expect(mocks.serverRows.get("source-chat")?.map(row => row.content)).toEqual(["Same plain question", "Same plain response", "Same plain question", "Same plain response"])
      expect(view.result.current.state.history.map(row => row.content)).toEqual(["Same plain question", "Same plain response", "Same plain question", "Same plain response"])
      expect(view.result.current.state.messages).toHaveLength(4)
    } finally {
      preflight.mockRestore()
      view.unmount()
    }
  })

  it("UAT103 promotes genuine temporary history with exact receipts while keeping its local diagnostic", async () => {
    mocks.ragSearch.mockResolvedValue({ documents: [] })
    useStoreMessageOption.setState({ temporaryChat: true })
    const view = renderWorkspace(false, false, { ragMediaIds: [42], fileRetrievalEnabled: true })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Unanswered source question", image: "" }) })
    const diagnosticIds = view.result.current.state.messages.map(row => row.id)
    mocks.ragSearch.mockResolvedValue({ documents: [{ content: "Evidence", metadata: {} }] })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Genuine answered question", image: "" }) })
    const realIds = view.result.current.state.messages.filter(row => !diagnosticIds.includes(row.id)).map(row => row.id)
    await act(async () => { useStoreMessageOption.setState({ temporaryChat: false }) })
    await waitFor(() => expect(view.result.current.state.serverChatId).toBe("chat-1"))
    expect(mocks.serverRows.get("chat-1")?.map(row => row.role)).toEqual(["user", "assistant"])
    expect(mocks.serverRows.get("chat-1")?.some(row => row.content.includes("Unanswered source question"))).toBe(false)
    expect(view.result.current.state.messages.filter(row => diagnosticIds.includes(row.id))).toHaveLength(2)
    expect(view.result.current.state.messages.filter(row => realIds.includes(row.id)).every(row => Boolean(row.serverMessageId))).toBe(true)
    view.unmount()
  })

  it.each([
    { fixture: "without receipts", receipts: false },
    { fixture: "with receipts", receipts: true }
  ])("uses the selected provider once for source-grounded completion and keeps evidence unverified if verification fails ($fixture)", async ({ receipts }) => {
    mocks.realProviderResolution = true
    mocks.request.mockRejectedValueOnce(new Error("Citation verification unavailable"))
    const actualModels =
      await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModels.mockResolvedValue([
      { id: "shared-model", provider: "openai", capabilities: [] },
      { id: "shared-model", provider: "custom_openai_api", capabilities: [] }
    ])
    mocks.ragSearch.mockResolvedValue({
      documents: [
        {
          content: "Evidence",
          metadata: {
            media_id: 42,
            source: "media_db",
            title: "Distinctive media 42 evidence",
            type: "text",
            url: "https://sources.test/media-42-evidence"
          }
        }
      ]
    })
    mocks.streamMessage.mockImplementation(
      async function* (_messages, options, onChunk) {
        if (receipts) {
          const id = options.conversationId || "source-chat"
          if (!mocks.serverRows.has(id)) mocks.serverRows.set(id, [])
          const rows = mocks.serverRows.get(id)!
          rows.push(
            { id: "source-user", role: "user", content: "Use this source" },
            { id: "source-answer", role: "assistant", content: "Grounded answer" }
          )
          onChunk({
            tldw_conversation_id: id,
            tldw_user_message_id: "source-user",
            tldw_message_id: "source-answer"
          })
        }
        yield "Grounded answer"
      }
    )
    const view = renderWorkspace(false, false, {
      ragMediaIds: [42],
      fileRetrievalEnabled: true,
      ragEnableGeneration: true
    })
    act(() =>
      useStoreMessageOption
        .getState()
        .setSelectedModel("custom-openai-api:shared-model")
    )
    await act(async () => {
      await view.result.current.actions.onSubmit({
        message: "Use this source",
        image: ""
      })
    })
    expect(mocks.ragSearch).toHaveBeenCalledTimes(1)
    expect(mocks.pageAssistModel).toHaveBeenCalledTimes(1)
    expect(mocks.pageAssistModel).toHaveBeenCalledWith(expect.objectContaining({
      apiProvider: "custom-openai-api", model: "custom-openai-api:shared-model"
    }))
    expect(mocks.ragSearch.mock.invocationCallOrder[0]).toBeLessThan(mocks.pageAssistModel.mock.invocationCallOrder[0])
    // Retrieval supplies evidence; the selected provider generates the one streamed answer.
    expect(mocks.ragSearch).toHaveBeenCalledWith(
      "Use this source",
      expect.objectContaining({
        enable_generation: false,
        include_media_ids: [42],
        sources: ["media_db"]
      })
    )
    expect(mocks.ragSearch.mock.calls[0][1]).not.toHaveProperty(
      "generation_model"
    )
    expect(mocks.ragSearch.mock.calls[0][1]).not.toHaveProperty(
      "generation_provider"
    )
    expect(mocks.ragSearch.mock.calls[0][1]).not.toHaveProperty("generation_prompt")
    expect(mocks.streamMessage).toHaveBeenCalledTimes(1)
    expect(mocks.streamMessage.mock.calls[0][1]).toMatchObject({
      apiProvider: "custom-openai-api",
      model: "shared-model"
    })
    expect(mocks.streamMessage.mock.calls[0][0].at(-1).content).toContain(
      "Evidence"
    )
    expect(view.result.current.state.messages.at(-1)?.message).toBe(
      "Grounded answer"
    )
    expect(mocks.request).toHaveBeenCalledWith(expect.objectContaining({
      method: "POST",
      path: "/api/v1/rag/citations/verify"
    }))
    expect(view.result.current.state.messages.at(-1)?.sources).toEqual([
      {
        name: "Distinctive media 42 evidence",
        type: "text",
        mode: "rag",
        verification_status: "unverified",
        url: "https://sources.test/media-42-evidence",
        pageContent: "Evidence",
        metadata: {
          citation_index: 1,
          media_id: 42,
          source: "media_db",
          title: "Distinctive media 42 evidence",
          type: "text",
          url: "https://sources.test/media-42-evidence"
        }
      }
    ])
    view.unmount()
  })

  it.each([
    { selected: "custom-openai-api:shared-model", provider: "custom-openai-api" },
    { selected: "tldw:llama:shared-model", provider: "llama.cpp" }
  ])("retains selected provider through saved Send, remount and Regenerate: $selected", async ({ selected, provider }) => {
    mocks.realProviderResolution = true
    mocks.withLoader = true
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModels.mockResolvedValue([
      { id: "shared-model", provider: "openai", capabilities: [] },
      { id: "shared-model", provider: "custom_openai_api", capabilities: [] },
      { id: "shared-model", provider: "llama", capabilities: [] }
    ])
    let answer = 0
    mocks.streamMessage.mockImplementation(async function* (_messages, options, onChunk) {
      const rows = mocks.serverRows.get(options.conversationId)!
      if (!options.regenerateFromMessageId) rows.push({ id: "selected-user", role: "user", content: "Hello" })
      const id = `selected-answer-${++answer}`
      rows.push({ id, role: "assistant", content: "Selected reply" })
      onChunk({ tldw_user_message_id: "selected-user", tldw_message_id: id })
      yield "Selected reply"
    })
    let view = renderWorkspace(false, true)
    act(() => useStoreMessageOption.setState({ selectedModel: selected }))
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Hello", image: "" }) })
    expect(mocks.streamMessage.mock.calls[0][1]).toMatchObject({ apiProvider: provider, model: "shared-model" })
    view.unmount()
    act(() => useStoreMessageOption.setState({ serverChatLoadState: "idle", serverChatMetaLoaded: false }))
    view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(mocks.streamMessage.mock.calls.at(-1)?.[1]).toMatchObject({
      apiProvider: provider, model: "shared-model", regenerateFromMessageId: "selected-answer-1"
    })
    view.unmount()
  })

  it.each([false, true].flatMap(prior => ["", "  Keep this image  "].map(text => ({ prior, text }))))("keeps unsupported image work through blocked Retry, actual vision-model selection and canonical remount: $text / prior $prior", async ({ text, prior }) => {
    mocks.withLoader = true
    mocks.realFormatter = true
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg=="
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModel.mockImplementation(async model => ({ id: model, name: model, capabilities: model === "vision-test" ? ["vision"] : [] }))
    let accepted = 0
    mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
      if (options.model !== "vision-test") throw new Error("Unsupported model reached transport")
      const users = messages.filter((row: { role: string }) => row.role === "user")
      expect(users).toHaveLength(prior && accepted ? 2 : 1)
      expect(users.at(-1)).toEqual({ role: "user", content: [{ type: "text", text }, { type: "image_url", image_url: { url: image } }] })
      // This is a new, never-dispatched user even if an earlier answered user
      // happens to have identical text and image. Backend Retry=true rejects it.
      expect(options.retryFailedTurn).toBe(false)
      const userId = prior && accepted === 0 ? "prior-image-user" : "accepted-image-user"
      const answerId = prior && accepted === 0 ? "prior-image-answer" : "accepted-image-answer"
      accepted++
      mocks.serverRows.get(options.conversationId)!.push(
        { id: userId, role: "user", content: text || "<Image attachment x1>", images: [image], version: 1, metadata_extra: { client_message_id: options.clientMessageId, ...(!text ? { content_placeholder_reason: "image_attachment" } : {}) } },
        { id: answerId, role: "assistant", content: "Image accepted", images: [], version: 1 })
      onChunk({ tldw_user_message_id: userId, tldw_message_id: answerId })
      yield "Image accepted"
    })
    let view = renderWorkspace(false, true)
    if (prior) {
      act(() => useStoreMessageOption.setState({ selectedModel: "vision-test" }))
      await act(async () => { await view.result.current.actions.onSubmit({ message: text, image }) })
      await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
      act(() => useStoreMessageOption.setState({ selectedModel: "unconfirmed-test" }))
    }
    await act(async () => { await view.result.current.actions.onSubmit({ message: text, image }) })
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(mocks.streamMessage).toHaveBeenCalledTimes(prior ? 1 : 0)
    const user = view.result.current.state.messages.findLast(row => !row.isBot)!
    expect(user).toMatchObject({ message: text, images: [image] })
    expect(user.serverMessageId).toBeUndefined()
    expect(mocks.serverRows.get(view.result.current.state.serverChatId!)?.filter(row => row.role === "user")).toHaveLength(prior ? 1 : 0)
    // The failed turn's rows arrive PK-ordered by row id (TASK-13523 W3);
    // the diagnostic's row id is minted before the failed user's, so the
    // diagnostic is no longer the positional last message. Locate it by its
    // payload and keep the exact payload assertion.
    const blockedImageDiagnostic = view.result.current.state.messages.find(row => decodeChatErrorPayload(row.message)?.recoveryAction === "open-model-selector")!
    expect(blockedImageDiagnostic).toBeTruthy()
    expect(decodeChatErrorPayload(blockedImageDiagnostic.message)).toMatchObject({ recoveryAction: "open-model-selector", summary: "Image support is not confirmed for this model.", serverRetryRequired: false })
    view.unmount()
    act(() => useStoreMessageOption.setState({ serverChatLoadState: "idle", serverChatMetaLoaded: false }))
    view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(mocks.streamMessage).toHaveBeenCalledTimes(prior ? 1 : 0)
    expect(decodeChatErrorPayload(view.result.current.state.messages.at(-1)!.message)).toMatchObject({ serverRetryRequired: false })
    expect(view.result.current.state.messages.find(row => row.id === user.id)).toMatchObject({ id: user.id, message: text, images: [image] })
    expect(mocks.rows.filter(row => row.role === "user")).toHaveLength(prior ? 2 : 1)
    act(() => useStoreMessageOption.setState({ selectedModel: "vision-test" }))
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(mocks.streamMessage).toHaveBeenCalledTimes(prior ? 2 : 1)
    expect(mocks.streamMessage.mock.calls.at(-1)![1]).toMatchObject({ retryFailedTurn: false, clientMessageId: user.id })
    expect(view.result.current.state.messages.find(row => row.id === user.id)).toMatchObject({ id: user.id, serverMessageId: "accepted-image-user", images: [image] })
    view.unmount()
    act(() => useStoreMessageOption.setState({ serverChatLoadState: "idle", serverChatMetaLoaded: false }))
    view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(view.result.current.state.messages.filter(row => row.serverMessageId === "accepted-image-user")).toMatchObject([{ id: user.id, message: text, images: [image], serverMessageId: "accepted-image-user" }])
    expect(view.result.current.state.messages.filter(row => row.serverMessageId === "accepted-image-answer")).toMatchObject([{ message: "Image accepted" }])
    view.unmount()
  })

  it.each([false, true])("refreshes same-model image capability on Retry while preserving the failed user: dispatched %s", async dispatched => {
    mocks.realFormatter = true
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModel.mockResolvedValue({ id: "vision-test", capabilities: dispatched ? ["vision"] : [] })
    mocks.getModels.mockResolvedValue([{ id: "vision-test", provider: "openai", capabilities: ["vision"] }])
    const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg=="
    let shouldFail = dispatched
    mocks.streamMessage.mockImplementation(async function* (_messages, options, onChunk) {
      if (shouldFail) { shouldFail = false; throw new Error("Provider unavailable") }
      expect(options.retryFailedTurn).toBe(dispatched)
      onChunk({ tldw_user_message_id: "same-image-user", tldw_message_id: "same-image-answer" })
      yield "Recovered same model"
    })
    act(() => useStoreMessageOption.setState({ selectedModel: "vision-test" }))
    const view = renderWorkspace()
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Keep image", image }) })
    const user = view.result.current.state.messages.find(row => !row.isBot)!
    mocks.getModel.mockResolvedValue({ id: "vision-test", capabilities: [] })
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(view.result.current.state.messages.at(-1)?.message).toBe("Recovered same model")
    expect(view.result.current.state.messages.filter(row => !row.isBot)).toMatchObject([{ id: user.id, message: "Keep image", images: [image], serverMessageId: "same-image-user" }])
    expect(mocks.streamMessage.mock.calls.at(-1)![1]).toMatchObject({ clientMessageId: user.id, retryFailedTurn: dispatched })
    expect(mocks.streamMessage.mock.calls.at(-1)![0].at(-1)?.content).toContainEqual({ type: "image_url", image_url: { url: image } })
    view.unmount()
  })

  it.each([false, true])("keeps text-only Retry cached after explicit OCR %s", async useOCR => {
    mocks.realFormatter = true
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModel.mockResolvedValue({ id: "vision-test", capabilities: [] })
    mocks.getModels.mockResolvedValue([{ id: "vision-test", provider: "openai", capabilities: ["vision"] }])
    let failed = false
    mocks.streamMessage.mockImplementation(async function* () {
      if (!failed) { failed = true; throw new Error("Provider unavailable") }
      yield "Recovered text"
    })
    const view = renderWorkspace(false, false, { useOCR })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Read this", image: useOCR ? "data:image/png;base64,aW1hZ2U=" : "" }) })
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(view.result.current.state.messages.at(-1)?.message).toBe("Recovered text")
    expect(mocks.getModels).not.toHaveBeenCalledWith(true, { requireFresh: true })
    view.unmount()
  })

  it("refreshes on Retry when only restored history contains an image", async () => {
    mocks.realFormatter = true
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModel.mockResolvedValue({ id: "vision-test", provider: "openai", capabilities: ["vision"] })
    mocks.streamMessage.mockImplementation(async function* () { yield "Answer" })
    act(() => useStoreMessageOption.setState({ selectedModel: "vision-test" }))
    const view = renderWorkspace()
    await act(async () => { await view.result.current.actions.onSubmit({ message: "An image", image: "data:image/png;base64,aW1hZ2U=" }) })
    mocks.getModel.mockResolvedValue({ id: "vision-test", capabilities: [] })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Follow-up", image: "" }) })
    mocks.getModels.mockResolvedValue([{ id: "vision-test", provider: "openai", capabilities: ["vision"] }])
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(view.result.current.state.messages.at(-1)?.message).toBe("Answer")
    expect(mocks.getModels).toHaveBeenCalledWith(true, { requireFresh: true })
    expect(mocks.streamMessage).toHaveBeenCalledTimes(2)
    view.unmount()
  })

  it.each(["stop", "B", "A"])("does not dispatch an image Retry after a held capability refresh is cancelled by %s", async destination => {
    mocks.realFormatter = true
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModel.mockResolvedValue({ id: "vision-test", capabilities: [] })
    act(() => useStoreMessageOption.setState({ selectedModel: "vision-test" }))
    const view = renderWorkspace()
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Keep image", image: "data:image/png;base64,aW1hZ2U=" }) })
    const fresh = deferred<Array<{ id: string; provider: string; capabilities: string[] }>>()
    mocks.getModels.mockReturnValue(fresh.promise)
    let pending!: Promise<unknown>
    act(() => { pending = view.result.current.actions.regenerateLastMessage() })
    await waitFor(() => expect(mocks.getModels).toHaveBeenCalledWith(true, { requireFresh: true }))
    const replacement = { id: "new-draft", isBot: false, name: "You", message: "Replacement work", sources: [] }
    await act(async () => {
      if (destination === "stop") view.result.current.actions.stopStreamingRequest()
      else {
        replaceAuthority("synthetic-b")
        if (destination === "A") replaceAuthority("synthetic-a")
        useStoreMessageOption.setState({ messages: [replacement], history: [], historyId: null, serverChatId: null })
      }
      fresh.resolve([{ id: "vision-test", provider: "openai", capabilities: ["vision"] }])
      await pending
    })
    expect(mocks.streamMessage).not.toHaveBeenCalled()
    if (destination !== "stop") expect(view.result.current.state.messages).toEqual([replacement])
    view.unmount()
  })

  it.each([false, true])("retains server Retry after an ambiguous transport failure and a later capability refusal: initial refusal %s", async initialRefusal => {
    mocks.realFormatter = true
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModel.mockImplementation(async model => ({ id: model, capabilities: model === "vision-test" ? ["vision"] : [] }))
    const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg=="
    const attempts: boolean[] = []
    mocks.streamMessage.mockImplementation(async function* (_messages, options, onChunk) {
      attempts.push(options.retryFailedTurn)
      if (attempts.length === 1) {
        mocks.serverRows.get(options.conversationId)!.push({ id: "ambiguous-image-user", role: "user", content: "Image question", images: [image], metadata_extra: { client_message_id: options.clientMessageId } })
        throw new Error("Provider failed before acknowledgement")
      }
      mocks.serverRows.get(options.conversationId)!.push({ id: "recovered-image-answer", role: "assistant", content: "Recovered" })
      onChunk({ tldw_user_message_id: "ambiguous-image-user", tldw_message_id: "recovered-image-answer" })
      yield "Recovered"
    })
    act(() => useStoreMessageOption.setState({ selectedModel: initialRefusal ? "unconfirmed" : "vision-test" }))
    const view = renderWorkspace()
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Image question", image }) })
    if (initialRefusal) {
      expect(attempts).toEqual([])
      expect(decodeChatErrorPayload(view.result.current.state.messages.at(-1)!.message)?.serverRetryRequired).toBe(false)
      act(() => useStoreMessageOption.setState({ selectedModel: "vision-test" }))
      await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    }
    expect(attempts).toEqual([false])
    const user = view.result.current.state.messages.find(row => !row.isBot)!
    expect(user.serverMessageId).toBeUndefined()
    expect(decodeChatErrorPayload(view.result.current.state.messages.at(-1)!.message)?.serverRetryRequired).toBeUndefined()
    act(() => useStoreMessageOption.setState({ selectedModel: "unconfirmed" }))
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(attempts).toEqual([false])
    expect(decodeChatErrorPayload(view.result.current.state.messages.at(-1)!.message)?.serverRetryRequired).toBe(true)
    act(() => useStoreMessageOption.setState({ selectedModel: "vision-test" }))
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(attempts).toEqual([false, true])
    expect(mocks.serverRows.get(view.result.current.state.serverChatId!)?.filter(row => row.role === "user")).toHaveLength(1)
    expect(view.result.current.state.messages.filter(row => !row.isBot)).toMatchObject([{ id: user.id, images: [image], serverMessageId: "ambiguous-image-user" }])
    expect(mocks.rows.filter(row => row.role === "user")).toHaveLength(1)
    view.unmount()
  })

  it("allows explicit current-image OCR but refuses unconverted prior images on the next text-only turn", async () => {
    mocks.realFormatter = true
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg=="
    mocks.streamMessage.mockImplementation(async function* (_messages, _options, onChunk) {
      onChunk({ tldw_user_message_id: "ocr-user", tldw_message_id: "ocr-answer" })
      yield "OCR answer"
    })
    const view = renderWorkspace(false, false, { useOCR: true })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Read receipt", image }) })
    expect(mocks.streamMessage).toHaveBeenCalledTimes(1)
    expect(mocks.streamMessage.mock.calls[0][0].at(-1)?.content).toBe("Read receipt\n\n[IMAGE OCR TEXT]\nExplicit OCR text")
    expect(view.result.current.state.history[0]).toMatchObject({ content: "Read receipt", image })
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Follow-up", image: "" }) })
    expect(mocks.streamMessage).toHaveBeenCalledTimes(1)
    expect(mocks.ocr).toHaveBeenCalledTimes(1)
    expect(view.result.current.state.messages.find(row => row.serverMessageId === "ocr-user")?.images).toEqual([image])
    expect(decodeChatErrorPayload(view.result.current.state.messages.at(-1)!.message)).toMatchObject({
      summary: "Image support is not confirmed for this model.",
      hint: "Choose a model that supports images, or start a new text-only conversation."
    })
    view.unmount()
  })

  it.each(["B", "A"])("does not publish delayed image capability errors after A to B to %s", async destination => {
    mocks.realFormatter = true
    const modelInfo = deferred<{ capabilities: string[] }>()
    const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
    mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
    mocks.getModel.mockReturnValue(modelInfo.promise)
    const view = renderWorkspace()
    let pending!: Promise<unknown>
    act(() => { pending = view.result.current.actions.onSubmit({ message: "Alice image", image: "data:image/png;base64,aW1hZ2U=" }) })
    await waitFor(() => expect(mocks.getModel).toHaveBeenCalled())
    const draft = { id: "new-owner-draft", isBot: false, name: "You", message: "New owner work", sources: [] }
    await act(async () => {
      replaceAuthority("synthetic-b")
      if (destination === "A") replaceAuthority("synthetic-a")
      useStoreMessageOption.setState({ messages: [draft], history: [], historyId: null, serverChatId: null })
      modelInfo.resolve({ capabilities: [] })
      await pending
    })
    expect(mocks.streamMessage).not.toHaveBeenCalled()
    expect(view.result.current.state.messages).toEqual([draft])
    expect(mocks.rows).toEqual([])
    view.unmount()
  })

  it("hydrates a failed saved turn before Retry without duplicating the canonical user", async () => {
    mocks.withLoader = true
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const projected: unknown[][] = []
    mocks.pageAssistModel.mockImplementation(async ({ conversationId, clientMessageId, retryFailedTurn }) =>
      new ChatTldw({ model: "test", saveToDb: true, conversationId, clientMessageId, retryFailedTurn }))
    mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
      projected.push(messages)
      if (projected.length === 1) {
        mocks.serverRows.get(options.conversationId)!.push({ id: "saved-failed-user", role: "user", content: "Retry question", metadata_extra: { client_message_id: options.clientMessageId } })
        throw new Error("Provider failed before response metadata")
      }
      mocks.serverRows.get(options.conversationId)!.push({ id: "saved-answer", role: "assistant", content: "Recovered final answer" })
      onChunk({ tldw_user_message_id: "saved-failed-user", tldw_message_id: "saved-answer" })
      yield "Recovered final answer"
    })
    let view = renderWorkspace(false, true)
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Retry question", image: "" }) })
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(view.result.current.state.messages.filter(row => !row.isBot)).toHaveLength(1)
    expect(view.result.current.state.messages.find(row => !row.isBot)?.serverMessageId).toBe("saved-failed-user")
    expect(mocks.rows.filter(row => row.role === "user")).toHaveLength(1)
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(JSON.stringify(projected[1]).match(/Retry question/g)).toHaveLength(1)
    expect(view.result.current.state.messages.at(-1)?.message).toBe("Recovered final answer")
    const localId = view.result.current.state.messages.find(row => !row.isBot)?.id
    view.unmount()
    act(() => useStoreMessageOption.setState({ serverChatLoadState: "idle", serverChatMetaLoaded: false }))
    view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(view.result.current.state.messages.filter(row => !row.isBot).map(row => row.id)).toEqual([localId])
    expect(view.result.current.state.messages.filter(row => row.serverMessageId === "saved-answer")).toMatchObject([{ message: "Recovered final answer" }])
    view.unmount()
  })

  it("loads both user images into the transcript and conversation history", async () => {
    mocks.withLoader = true
    const images = ["data:image/png;base64,aW1hZ2U=", "data:image/png;base64,b3RoZXI="]
    mocks.serverRows.set("chat-multi-image", [
      { id: "multi-image-user", role: "user", content: "Two images", images }
    ])
    useStoreMessageOption.setState({ serverChatId: "chat-multi-image", serverChatMetaLoaded: false })
    const view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(view.result.current.state.messages).toMatchObject([
      { serverMessageId: "multi-image-user", role: "user", message: "Two images", images }
    ])
    expect(view.result.current.state.history).toMatchObject([
      { role: "user", content: "Two images", image: images[0], images }
    ])
    view.unmount()
  })

  it("rejects oversized image history before changing the active draft or local mirror", async () => {
    mocks.withLoader = true
    seedLocalDraft()
    const original = useStoreMessageOption.getState()
    const messages = original.messages
    const history = original.history
    // Each attachment fits individually, but together they exceed the 64 MiB history limit.
    const image = "data:image/png;base64," + "A".repeat(32 * 1024 * 1024)
    mocks.serverRows.set("chat-oversized", [
      { id: "large-image-user", role: "user", content: "Two images", images: [image, image] }
    ])
    useStoreMessageOption.setState({ serverChatId: "chat-oversized", serverChatMetaLoaded: false })
    const view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("failed"))
    expect(view.result.current.state.serverChatLoadError).toMatch(/image history limit/i)
    expect(view.result.current.state.messages).toEqual(messages)
    expect(view.result.current.state.history).toEqual(history)
    expect(mocks.ensureHistory).not.toHaveBeenCalled()
    expect(mocks.saveMessage).not.toHaveBeenCalled()
    expect(mocks.rows).toEqual([])
    view.unmount()
  })

  it.each([false, true].flatMap(prior => ["Image question", ""].map(text => ({ prior, text }))))("recovers actual image transport through the domain adapter, mounted mirror, Retry and remount: $text / prior $prior", async ({ text, prior }) => {
    mocks.withLoader = true
    const image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP8z8DAwMDAxMDAwMDAAAANHQEDasKb6QAAAABJRU5ErkJggg=="
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const projected: Array<Array<{ role: string; content: unknown }>> = []
    mocks.listChatMessages.mockImplementation((id, params, options) => chatRagMethods.listChatMessages.call(
      { getChatMessagesCacheKey: (key: string, query: string) => key + query } as never, id, params, options))
    mocks.bgRequest.mockImplementation(async request => {
      const url = new URL(request.path, "https://chat.test")
      expect(url.searchParams.get("include_images")).toBe("true")
      expect(request.servicePromptConfig).toMatchObject({ serverUrl: "https://chat.test", authMode: "single-user" })
      const rows = mocks.serverRows.get(url.pathname.split("/")[4]) || []
      const offset = Number(url.searchParams.get("offset"))
      const limit = Number(url.searchParams.get("limit"))
      return { messages: rows.slice(offset, offset + limit).map(row => ({ ...row, sender: row.role, timestamp: "2026-09-16T00:00:00Z" })) }
    })
    mocks.pageAssistModel.mockImplementation(async ({ conversationId, clientMessageId, retryFailedTurn }) =>
      new ChatTldw({ model: "test", supportsMultimodal: true, saveToDb: true, conversationId, clientMessageId, retryFailedTurn }))
    mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
      projected.push(messages)
      if (prior && projected.length === 1) {
        mocks.serverRows.get(options.conversationId)!.push(
          { id: "prior-image-user", role: "user", content: "Prior image", images: [image], version: 1, metadata_extra: { client_message_id: options.clientMessageId } },
          { id: "prior-image-answer", role: "assistant", content: "Prior answer", images: [], version: 1 })
        onChunk({ tldw_user_message_id: "prior-image-user", tldw_message_id: "prior-image-answer" })
        yield "Prior answer"
        return
      }
      if (projected.length === (prior ? 2 : 1)) {
        mocks.serverRows.get(options.conversationId)!.push({ id: "image-user", role: "user", content: text || "<Image attachment x1>", images: [image], version: 1,
          metadata_extra: { client_message_id: options.clientMessageId, ...(!text ? { content_placeholder_reason: "image_attachment" } : {}) } })
        throw new Error("Provider failed before response metadata")
      }
      mocks.serverRows.get(options.conversationId)!.push({ id: "image-answer", role: "assistant", content: "Recovered image answer", images: [], version: 1 })
      onChunk({ tldw_user_message_id: "image-user", tldw_message_id: "image-answer" })
      yield "Recovered image answer"
    })
    let view = renderWorkspace(false, true)
    if (prior) {
      await act(async () => { await view.result.current.actions.onSubmit({ message: "Prior image", image }) })
      await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    }
    await act(async () => { await view.result.current.actions.onSubmit({ message: text, image }) })
    if (prior) {
      // Existing loaded chats fetch new canonical rows on the next normal reload.
      view.unmount()
      act(() => useStoreMessageOption.setState({ serverChatLoadState: "idle", serverChatMetaLoaded: false }))
      view = renderWorkspace(false, true)
    }
    await waitFor(() => {
      expect(view.result.current.state.serverChatLoadError).toBeNull()
      expect(view.result.current.state.serverChatLoadState).toBe("loaded")
    })
    expect(view.result.current.state.messages.filter(row => row.serverMessageId === "image-user")).toMatchObject([{ message: text, images: [image], serverMessageId: "image-user" }])
    expect(mocks.rows.filter(row => row.role === "user")).toHaveLength(prior ? 2 : 1)
    await act(async () => { await view.result.current.actions.regenerateLastMessage() })
    expect(projected).toHaveLength(prior ? 3 : 2)
    const retryUsers = projected.at(-1)!.filter(row => row.role === "user")
    expect(retryUsers).toHaveLength(prior ? 2 : 1)
    for (const user of retryUsers) {
      expect(user.content).toEqual(expect.arrayContaining([{ type: "image_url", image_url: { url: image } }]))
    }
    if (prior) expect(retryUsers[0].content).toEqual([{ type: "image_url", image_url: { url: image } }, { type: "text", text: "Prior image" }])
    const localId = view.result.current.state.messages.find(row => row.serverMessageId === "image-user")?.id
    view.unmount()
    act(() => useStoreMessageOption.setState({ serverChatLoadState: "idle", serverChatMetaLoaded: false }))
    view = renderWorkspace(false, true)
    await waitFor(() => expect(view.result.current.state.serverChatLoadState).toBe("loaded"))
    expect(view.result.current.state.messages.filter(row => row.serverMessageId === "image-user")).toMatchObject([{ id: localId, serverMessageId: "image-user", message: text, images: [image] }])
    expect(view.result.current.state.messages.filter(row => row.serverMessageId === "image-answer")).toMatchObject([{ message: "Recovered image answer" }])
    view.unmount()
  })

  it.each(["B", "A"])("does not apply delayed failed-user correlation after A to B to %s", async destination => {
    mocks.withLoader = true
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const response = deferred<Array<{ id: string; role: string; content: string; metadata_extra: Record<string, unknown> }>>()
    mocks.listChatMessages.mockReturnValueOnce(response.promise)
    mocks.pageAssistModel.mockImplementation(async ({ conversationId }) => ({
      saveToDb: true, conversationId, stream: async function* () { yield await Promise.reject(new Error("Provider failed")) }
    }))
    const view = renderWorkspace(false, true)
    await act(async () => { await view.result.current.actions.onSubmit({ message: "Alice pending question", image: "" }) })
    const original = view.result.current.state.messages.find(row => !row.isBot)!
    await waitFor(() => expect(mocks.listChatMessages).toHaveBeenCalled())
    const draft = { id: "new-owner-draft", isBot: false, name: "You", message: "New owner work", sources: [] }
    await act(async () => {
      replaceAuthority("synthetic-b")
      if (destination === "A") replaceAuthority("synthetic-a")
      useStoreMessageOption.setState({ serverChatId: null, historyId: "new-owned-history", messages: [draft], history: [{ role: "user", content: draft.message }] })
      response.resolve([{ id: "late-canonical-user", role: "user", content: original.message, metadata_extra: { client_message_id: original.id } }])
      await response.promise
    })
    expect(view.result.current.state.messages).toMatchObject([draft])
    expect(view.result.current.state.messages).toHaveLength(1)
    const ownReceipt = mocks.serverRows.get(view.result.current.state.serverChatId!)?.find(row => row.content === draft.message)
    expect(view.result.current.state.messages[0].serverMessageId).toBe(ownReceipt?.id)
    expect(view.result.current.state.messages[0].serverMessageId).not.toBe("late-canonical-user")
    expect(mocks.rows.find(row => row.id === original.id)?.serverMessageId).toBeUndefined()
    view.unmount()
  })

  it("successful regeneration does not re-ACK the already acknowledged user", async () => {
    let calls = 0
    mocks.pageAssistModel.mockImplementation(async ({ conversationId }) => ({
      saveToDb: true,
      conversationId,
      userServerMessageId: `server-user-${++calls}`,
      serverMessageId: `server-answer-${calls}`,
      stream: async function* () { yield "Ordinary final answer" }
    }))
    const { result } = renderWorkspace()
    await act(async () => { await result.current.actions.onSubmit({ message: "Ordinary question", image: "" }) })
    const original = result.current.state.messages.find(row => !row.isBot)?.serverMessageId
    expect(original).toBe("server-user-1")
    await act(async () => { await result.current.actions.regenerateLastMessage() })
    expect(mocks.pageAssistModel.mock.calls.map(([options]) => options.retryFailedTurn)).toEqual([false, false])
    expect(mocks.pageAssistModel.mock.calls.map(([options]) => options.regenerateFromMessageId)).toEqual([undefined, "server-answer-1"])
    expect(result.current.state.messages.find(row => !row.isBot)?.serverMessageId).toBe(original)
    expect(mocks.rows.filter(row => row.role === "user").map(row => row.serverMessageId)).toEqual([original])
  })

  it("real failed-turn regeneration sends the intended user once without its display error", async () => {
    vi.spyOn(i18n, "t").mockImplementation((...args) => { const [key, fallback] = args; return typeof fallback === "string" ? fallback : String(key) })
    const projected: unknown[][] = []
    mocks.pageAssistModel.mockImplementation(async ({ conversationId }) => ({
      saveToDb: true, conversationId,
      userServerMessageId: projected.length ? "retry-user" : undefined,
      stream: async function* (messages: unknown[]) {
        projected.push(messages)
        if (projected.length === 1) throw new Error("Provider failed")
        yield "Recovered final answer"
      }
    }))
    const { result } = renderWorkspace()
    await act(async () => { await result.current.actions.onSubmit({ message: "Retry question", image: "" }) })
    expect(result.current.state.messages.at(-1)?.message).toContain("__tldw_error__:")
    await act(async () => { await result.current.actions.regenerateLastMessage() })
    const request = JSON.stringify(projected[1])
    expect(request).not.toContain("__tldw_error__:")
    expect(request.match(/Retry question/g)).toHaveLength(1)
    expect(result.current.state.messages.filter(row => !row.isBot)).toHaveLength(1)
    expect(result.current.state.messages.at(-1)?.message).toBe("Recovered final answer")
    expect(mocks.pageAssistModel.mock.calls.map(([options]) => options.retryFailedTurn)).toEqual([false, true])
    expect(result.current.state.messages.find(row => !row.isBot)?.serverMessageId).toBe("retry-user")
    expect(mocks.rows.filter(row => row.role === "user").map(row => row.serverMessageId)).toEqual(["retry-user"])
  })

  it("persists a real acknowledged reasoning-only stream as one recoverable saved pair", async () => {
    mocks.pageAssistModel.mockImplementation(async ({ conversationId }) => new ChatTldw({ model: "test", saveToDb: true, conversationId }))
    mocks.streamMessage.mockImplementation(async function* (_messages, options, onChunk) {
      onChunk({ tldw_conversation_id: options.conversationId, tldw_user_message_id: "reasoning-user" })
      yield "<think>Still working</think>"
      onChunk({ tldw_message_id: "reasoning-assistant" })
    })
    const { result } = renderWorkspace()
    await act(async () => { await result.current.actions.onSubmit({ message: "Question", image: "" }) })
    expect(mocks.rows.map(row => [row.role, row.serverMessageId, row.content])).toEqual([
      ["user", "reasoning-user", "Question"],
      ["assistant", "reasoning-assistant", "<think>Still working</think>"]
    ])
    expect(result.current.state.messages.at(-1)).toMatchObject({
      serverMessageId: "reasoning-assistant",
      generationInfo: { interrupted: true, interruptionReason: expect.stringContaining("final answer") }
    })
    expect(result.current.state.history.map(row => row.content)).toEqual(["Question", "<think>Still working</think>"])
    expect(mocks.addChatMessage).not.toHaveBeenCalled()
  })

  it("waits for the selection account before loading a saved chat", async () => {
    mocks.withLoader = true
    mocks.assistantLoading = true
    mocks.serverRows.set("owned-chat", [{ id: "owned-user", role: "user", content: "Owned question" }])
    useStoreMessageOption.setState({ serverChatId: "owned-chat" })
    const view = renderHook(() => useServerChatLoader({
      ensureServerChatHistoryId: mocks.ensureHistory, notification: loaderNotification, t: loaderTranslate
    }))
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 250)) })
    expect(useStoreMessageOption.getState().messages).toEqual([])
    expect(mocks.getChat).not.toHaveBeenCalled()
    mocks.assistantLoading = false
    view.rerender()
    await waitFor(() => expect(useStoreMessageOption.getState().messages[0]?.message).toBe("Owned question"))
  })

  it("acknowledges both saved turns before backlink eligibility and reload without consuming an identical unsent draft", async () => {
    mocks.pageAssistModel.mockImplementation(async ({ conversationId }) => new ChatTldw({
      model: "test", saveToDb: true, conversationId
    }))
    mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
      const rows = mocks.serverRows.get(options.conversationId)!
      if (!rows.length) rows.push({ id: "system", role: "system", content: "System" })
      const userId = `user-${rows.length}`
      const assistantId = `assistant-${rows.length}`
      const content = messages.at(-1)!.content
      rows.push({ id: userId, role: "user", content },
        { id: assistantId, role: "assistant", content: `Answer: ${content}` })
      onChunk({ tldw_conversation_id: options.conversationId, tldw_user_message_id: userId })
      yield `Answer: ${content}`
      onChunk({ tldw_message_id: assistantId })
    })
    const { result } = renderWorkspace()
    for (const message of ["Same question", "Same question"]) {
      await act(async () => { await result.current.actions.onSubmit({ message, image: "" }) })
    }
    const visible = useStoreMessageOption.getState().messages
    expect(visible.filter(row => row.message?.trim() && !row.serverMessageId)).toEqual([])
    const local = mocks.rows.map(row => ({
      id: String(row.id), serverMessageId: row.serverMessageId as string | undefined,
      message: String(row.content), isBot: row.role !== "user", name: String(row.name || ""),
      sources: [], parentMessageId: row.parent_message_id as string | null
    }))
    expect(local.map(row => row.serverMessageId)).toEqual(["user-1", "assistant-1", "user-3", "assistant-3"])
    const remote = mocks.serverRows.get("chat-1")!.map(row => ({
      id: row.id!, serverMessageId: row.id!, message: row.content,
      isBot: row.role !== "user", role: row.role as Message["role"], name: "", sources: []
    }))
    expect(reconcileServerChatMessages(local, remote)).toHaveLength(5)
    const draft = { id: "unsent", message: "Same question", isBot: false, name: "You", sources: [] }
    expect(reconcileServerChatMessages([...local, draft], remote)).toEqual([
      ...reconcileServerChatMessages(local, remote), draft
    ])
    expect(mocks.createChat).toHaveBeenCalledTimes(1)
  })

  it.each(["B", "A"])("does not apply late stream acknowledgements after switching A to B to %s", async (destination) => {
    const held = deferred<void>()
    mocks.pageAssistModel.mockImplementation(async ({ conversationId }) => new ChatTldw({ model: "test", saveToDb: true, conversationId }))
    mocks.streamMessage.mockImplementation(async function* (_messages, options, onChunk) {
      await held.promise
      onChunk({ tldw_conversation_id: options.conversationId, tldw_user_message_id: "old-user", tldw_message_id: "old-assistant" })
      yield "Old reply"
    })
    const { result } = renderWorkspace()
    let pending!: Promise<unknown>
    act(() => { pending = result.current.actions.onSubmit({ message: "Old question", image: "" }) })
    await waitFor(() => expect(mocks.streamMessage).toHaveBeenCalled())
    const draft = { id: "new-draft", isBot: false, name: "You", message: "New draft", sources: [] }
    await act(async () => {
      replaceAuthority("synthetic-b")
      if (destination === "A") replaceAuthority("synthetic-a")
      useStoreMessageOption.setState({ historyId: "new-local", serverChatId: "new-chat", messages: [draft], history: [] })
      held.resolve()
      await pending
    })
    expect(result.current.state.messages).toEqual([draft])
    expect(mocks.rows).toEqual([])
    expect(result.current.state.serverChatId).toBe("new-chat")
  })

  it("establishes one neutral conversation and local history before inference, including a queued second turn", async () => {
    const linking = deferred<string>()
    mocks.ensureHistory.mockImplementationOnce(async (chatId, title, _signal, snapshot, sceneSend) => {
      const id = await linking.promise
      if (snapshot) mocks.mirrorHistories.set(id, { id, title, server_chat_id: chatId,
        server_scope_key: serverChatMirrorOwnerKey(snapshot) })
      if (sceneSend && sceneSend.acceptHistoryMirror?.(id) !== true)
        throw new Error("actor_settings_scope_changed")
      useStoreMessageOption
        .getState()
        .setHistoryId(id, { preserveServerChatId: true })
      if (sceneSend && !sceneSend.isCurrent()) throw new Error("actor_settings_scope_changed")
      return id
    })
    const { result } = renderWorkspace()
    let first!: Promise<unknown>
    act(() => {
      first = result.current.actions.onSubmit({
        message: "First question",
        image: ""
      })
    })
    await waitFor(() => expect(mocks.ensureHistory).toHaveBeenCalledTimes(1))
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    act(() => {
      result.current.queue.enqueue({ promptText: "Second question", image: "" })
    })
    expect(result.current.state.queuedMessages).toHaveLength(1)
    await act(async () => {
      linking.resolve("local-1")
      await first
    })
    await waitFor(() =>
      expect(result.current.state.queuedMessages).toHaveLength(0)
    )
    await waitFor(() => {
      expect(mocks.notifyError.mock.calls).toEqual([])
      expect(mocks.pageAssistModel).toHaveBeenCalledTimes(2)
    })
    expect(mocks.serverRows.size).toBe(1)
    expect(mocks.createChat).toHaveBeenCalledTimes(1)
    expect(mocks.createChat.mock.calls[0][0]).not.toHaveProperty("character_id")
    expect(result.current.state.serverChatCharacterId).toBeNull()
    expect(result.current.state.serverChatAssistantKind).toBeNull()
    expect(
      mocks.pageAssistModel.mock.calls.map(
        ([request]) => request.conversationId
      )
    ).toEqual(["chat-1", "chat-1"])
    expect(mocks.serverRows.get("chat-1")?.map((row) => row.content)).toEqual([
      "First question",
      "Answer: First question",
      "Second question",
      "Answer: Second question"
    ])
    expect(mocks.rows.map((row) => row.history_id)).toEqual([
      "local-1",
      "local-1",
      "local-1",
      "local-1"
    ])
  })

  it("cannot autosave a second conversation while the completed first pair is waiting for local persistence", async () => {
    const saving = deferred<void>()
    mocks.saveMessage.mockImplementationOnce(async (row) => {
      await saving.promise
      mocks.rows.push(row)
    })
    const { result } = renderWorkspace()
    let first!: Promise<unknown>
    act(() => {
      first = result.current.actions.onSubmit({
        message: "First question",
        image: ""
      })
    })
    await waitFor(() => expect(result.current.state.history).toHaveLength(2))
    await act(async () => {
      await Promise.resolve()
    })
    expect(mocks.serverRows.size).toBe(1)
    expect(mocks.createChat).toHaveBeenCalledTimes(1)
    await act(async () => {
      saving.resolve()
      await first
    })
    expect(result.current.state.serverChatId).toBe("chat-1")
  })

  it("keeps temporary inference unsaved and promotes its existing pair only once", async () => {
    useStoreMessageOption.setState({ temporaryChat: true })
    const { result } = renderWorkspace()
    await act(async () => {
      await result.current.actions.onSubmit({
        message: "Temporary question",
        image: ""
      })
    })
    expect(mocks.serverRows.size).toBe(0)
    expect(mocks.createChat).not.toHaveBeenCalled()
    act(() => useStoreMessageOption.setState({ temporaryChat: false }))
    await waitFor(() => expect(mocks.serverRows.get("chat-1")).toHaveLength(2))
    expect(mocks.createChat).toHaveBeenCalledTimes(1)
    expect(mocks.serverRows.get("chat-1")?.map((row) => row.content)).toEqual([
      "Temporary question",
      "Answer: Temporary question"
    ])
  })

  it("keeps resolved ordinary metadata after saving the first completed turn", async () => {
    const { result } = renderWorkspace()
    await act(async () => { await result.current.actions.onSubmit({ message: "Bob's ordinary question", image: "" }) })
    expect(result.current.state.serverChatId).toBe("chat-1")
    expect(result.current.state.serverChatMetaLoaded).toBe(true)
    expect(result.current.state.serverChatCharacterId).toBeNull()
    expect(result.current.state.serverChatAssistantKind).toBeNull()
    expect(mocks.createChat).toHaveBeenCalledTimes(1)
  })

  it("returns a recoverable creation failure and retries without a duplicate pair", async () => {
    mocks.createChat.mockRejectedValueOnce(new Error("Creation unavailable"))
    const { result } = renderWorkspace()
    let outcome!: Awaited<ReturnType<typeof result.current.actions.onSubmit>>
    await act(async () => {
      outcome = await result.current.actions.onSubmit({
        message: "First question",
        image: ""
      })
    })
    expect(outcome.status).toBe("failed")
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    expect(result.current.state.serverChatId).toBeNull()
    expect(result.current.state.streaming).toBe(false)
    await act(async () => {
      await result.current.actions.onSubmit({
        message: "First question",
        image: ""
      })
    })
    expect(mocks.serverRows.get("chat-1")).toHaveLength(2)
    expect(mocks.serverRows.size).toBe(1)
  })

  it("cancels a waiting follow-up without cancelling the owning promotion", async () => {
    const creating = deferred<void>()
    mocks.createChat.mockImplementationOnce(async () => {
      mocks.serverRows.set("promoted-chat", [])
      await creating.promise
      return { id: "promoted-chat" }
    })
    seedLocalDraft()
    const { result } = renderWorkspace()
    await waitFor(() => expect(mocks.createChat).toHaveBeenCalledTimes(1))
    const controller = new AbortController()
    let followUp!: Promise<unknown>
    act(() => {
      followUp = result.current.actions.onSubmit({
        message: "Cancelled follow-up",
        image: "",
        controller
      })
    })
    await waitFor(() => expect(mocks.initialize).toHaveBeenCalledTimes(2))
    await act(async () => {
      controller.abort()
      await followUp
    })
    expect(mocks.createChat.mock.calls[0][1].signal.aborted).toBe(false)
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    await act(async () => {
      creating.resolve()
    })
    await waitFor(() =>
      expect(mocks.serverRows.get("promoted-chat")).toHaveLength(2)
    )
    await act(async () => {
      await result.current.actions.onSubmit({
        message: "Retry follow-up",
        image: ""
      })
    })
    expect(mocks.createChat).toHaveBeenCalledTimes(1)
    expect(
      mocks.serverRows.get("promoted-chat")?.map((row) => row.content)
    ).toEqual([
      "Own draft",
      "Own answer",
      "Retry follow-up",
      "Answer: Retry follow-up"
    ])
  })

  it("cleans up a failed promotion so retry saves the original pair before the next turn", async () => {
    const creating = deferred<{ id: string }>()
    mocks.createChat.mockReturnValueOnce(creating.promise)
    seedLocalDraft()
    const { result } = renderWorkspace()
    await waitFor(() => expect(mocks.createChat).toHaveBeenCalledTimes(1))
    let followUp!: Promise<unknown>
    act(() => {
      followUp = result.current.actions.onSubmit({
        message: "Follow-up question",
        image: ""
      })
    })
    await waitFor(() => expect(mocks.initialize).toHaveBeenCalledTimes(2))
    await act(async () => {
      creating.reject(new Error("Creation unavailable"))
      await followUp
    })
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    expect(result.current.state.history.map((row) => row.content)).toEqual([
      "Own draft",
      "Own answer"
    ])
    await act(async () => {
      await result.current.persistence.handleSaveChatToServer()
    })
    await act(async () => {
      await result.current.actions.onSubmit({
        message: "Follow-up question",
        image: ""
      })
    })
    expect(mocks.serverRows.size).toBe(1)
    expect(mocks.serverRows.get("chat-1")?.map((row) => row.content)).toEqual([
      "Own draft",
      "Own answer",
      "Follow-up question",
      "Answer: Follow-up question"
    ])
    expect(mocks.watches.size).toBe(0)
  })

  it.each([0, 1, "ambiguous commit"])(
    "retries incomplete promotion through the visible notification after %s acknowledged copies",
    async (copied) => {
      const originalAdd = mocks.addChatMessage.getMockImplementation()!
      if (copied === 1) mocks.addChatMessage.mockImplementationOnce(originalAdd)
      mocks.addChatMessage.mockImplementationOnce(async (id, row) => {
        if (copied === "ambiguous commit") await originalAdd(id, row)
        throw new Error("Copy temporarily unavailable")
      })
      seedLocalDraft()
      const { result } = renderWorkspace(true)
      await screen.findByRole("button", { name: "Retry saving chat" })
      const acknowledgedIds = mocks.serverRows
        .get("chat-1")!
        .map((row) => row.id)
      // Dismissal must not strand recovery: a blocked send reopens the action.
      fireEvent.click(screen.getByRole("button", { name: "Close" }))
      await act(async () => {
        await result.current.actions.onSubmit({
          message: "Blocked follow-up",
          image: ""
        })
      })
      expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      const retry = await screen.findByRole("button", {
        name: "Retry saving chat"
      })
      const reading = deferred<void>()
      const originalRead = mocks.listChatMessages.getMockImplementation()!
      mocks.listChatMessages.mockImplementationOnce(async (...args) => {
        await reading.promise
        return originalRead(...args)
      })
      fireEvent.click(retry)
      await waitFor(() =>
        expect(
          screen.getByRole("button", { name: "Retry saving chat" })
        ).toBeDisabled()
      )
      await act(async () => {
        reading.resolve()
      })
      await waitFor(() =>
        expect(mocks.serverRows.get("chat-1")).toHaveLength(2)
      )
      await waitFor(() =>
        expect(
          screen.queryByRole("button", { name: "Retry saving chat" })
        ).toBeNull()
      )
      await act(async () => {
        await result.current.actions.onSubmit({
          message: "Follow-up question",
          image: ""
        })
      })
      expect(mocks.createChat).toHaveBeenCalledTimes(1)
      expect(mocks.serverRows.get("chat-1")?.map((row) => row.content)).toEqual(
        [
          "Own draft",
          "Own answer",
          "Follow-up question",
          "Answer: Follow-up question"
        ]
      )
      expect(
        mocks.serverRows
          .get("chat-1")!
          .slice(0, acknowledgedIds.length)
          .map((row) => row.id)
      ).toEqual(acknowledgedIds)
      expect(mocks.listChatMessages).toHaveBeenCalledWith(
        "chat-1",
        expect.any(Object),
        expect.objectContaining({
          fresh: true,
          requestScope: expect.any(Object)
        })
      )
      expect(mocks.watches.size).toBe(0)
    }
  )

  it.each([
    "changed identity",
    "additional row",
    "reordered rows",
    "deleted acknowledgement",
    "read failure"
  ])(
    "keeps incomplete promotion blocked when reconciliation finds %s",
    async (conflict) => {
      mocks.addChatMessage.mockImplementationOnce(
        mocks.addChatMessage.getMockImplementation()!
      )
      mocks.addChatMessage.mockRejectedValueOnce(
        new Error("Copy temporarily unavailable")
      )
      seedLocalDraft()
      const { result } = renderWorkspace()
      await waitFor(() => expect(mocks.notifyError).toHaveBeenCalled())
      const rows = mocks.serverRows.get("chat-1")!
      if (conflict === "changed identity") rows[0].id = "different-id"
      if (conflict === "additional row")
        rows.push({ id: "extra", role: "user", content: "Other writer" })
      if (conflict === "reordered rows")
        rows.unshift({ id: "answer", role: "assistant", content: "Own answer" })
      if (conflict === "deleted acknowledgement") rows.length = 0
      if (conflict === "read failure")
        mocks.listChatMessages.mockRejectedValueOnce(
          new Error("Read unavailable")
        )
      await act(async () => {
        await result.current.persistence.handleSaveChatToServer()
      })
      await act(async () => {
        await result.current.actions.onSubmit({
          message: "Blocked follow-up",
          image: ""
        })
      })
      expect(mocks.addChatMessage).toHaveBeenCalledTimes(2)
      expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      expect(result.current.state.history.map((row) => row.content)).toEqual([
        "Own draft",
        "Own answer"
      ])
      expect(mocks.notifyError.mock.calls.at(-1)?.[0].description).toBe(
        conflict === "read failure"
          ? "Earlier messages still need to be saved. Try again."
          : "The saved chat history changed. Keep this chat and check the history on the server before trying again."
      )
    }
  )

  it.each(["new history", "A to B to A", "unmount"])(
    "releases incomplete promotion and removes its retry action on %s",
    async (boundary) => {
      mocks.addChatMessage.mockRejectedValueOnce(
        new Error("Copy temporarily unavailable")
      )
      seedLocalDraft()
      const { result, unmount } = renderWorkspace(true)
      await screen.findByRole("button", { name: "Retry saving chat" })
      expect(mocks.watches.size).toBe(1)
      act(() => {
        if (boundary === "unmount") unmount()
        else if (boundary === "A to B to A") {
          replaceAuthority("synthetic-b")
          replaceAuthority("synthetic-a")
        } else
          useStoreMessageOption.setState({
            historyId: "other-local",
            serverChatId: "other-chat",
            messages: [],
            history: []
          })
      })
      await waitFor(() => expect(mocks.watches.size).toBe(0))
      await waitFor(() =>
        expect(
          screen.queryByRole("button", { name: "Retry saving chat" })
        ).toBeNull()
      )
      expect(mocks.addChatMessage).toHaveBeenCalledTimes(1)
      if (boundary === "A to B to A")
        expect(result.current.state.serverChatId).toBeNull()
      else if (boundary === "new history")
        expect(result.current.state.serverChatId).toBe("other-chat")
    }
  )

  it("discards a delayed retry read after an A to B to A boundary", async () => {
    mocks.addChatMessage.mockRejectedValueOnce(
      new Error("Copy temporarily unavailable")
    )
    seedLocalDraft()
    const { result } = renderWorkspace()
    await waitFor(() => expect(mocks.notifyError).toHaveBeenCalled())
    const reading = deferred<unknown[]>()
    mocks.listChatMessages.mockReturnValueOnce(reading.promise)
    let retry!: Promise<void>
    act(() => {
      retry = result.current.persistence.handleSaveChatToServer()
    })
    await waitFor(() => expect(mocks.listChatMessages).toHaveBeenCalled())
    await act(async () => {
      replaceAuthority("synthetic-b")
      replaceAuthority("synthetic-a")
      useStoreMessageOption.setState({
        historyId: "new-local",
        serverChatId: "new-chat",
        history: [],
        messages: []
      })
      reading.resolve([])
      await retry
    })
    expect(mocks.addChatMessage).toHaveBeenCalledTimes(1)
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    expect(result.current.state.serverChatId).toBe("new-chat")
    expect(mocks.watches.size).toBe(0)
  })

  it.each(["new history", "A to B to A"])(
    "does not join or publish an older promotion after %s on the same surface",
    async (boundary) => {
      const creating = deferred<void>()
      mocks.createChat.mockImplementationOnce(async () => {
        mocks.serverRows.set("old-chat", [])
        await creating.promise
        return { id: "old-chat" }
      })
      seedLocalDraft()
      const { result } = renderWorkspace()
      await waitFor(() => expect(mocks.createChat).toHaveBeenCalledTimes(1))
      act(() => {
        if (boundary === "A to B to A") {
          replaceAuthority("synthetic-b")
          replaceAuthority("synthetic-a")
          useStoreMessageOption.getState().startNewChatDraft(false)
        }
        useStoreMessageOption.setState({
          historyId: boundary === "new history" ? "new-local" : "local-draft",
          messages: [],
          history: [],
          serverChatId: null
        })
      })
      await act(async () => {
        await result.current.actions.onSubmit({
          message: "New conversation question",
          image: ""
        })
      })
      expect(result.current.state.serverChatId).toBe("chat-2")
      await act(async () => {
        creating.resolve()
      })
      await waitFor(() => expect(mocks.watches.size).toBe(0))
      expect(result.current.state.serverChatId).toBe("chat-2")
      expect(mocks.serverRows.get("old-chat")).toEqual([])
      expect(mocks.serverRows.get("chat-2")?.map((row) => row.content)).toEqual(
        ["New conversation question", "Answer: New conversation question"]
      )
    }
  )

  it("does not publish a cancelled creation response or invoke inference", async () => {
    const creating = deferred<{ id: string }>()
    mocks.createChat.mockReturnValueOnce(creating.promise)
    const { result } = renderWorkspace()
    const controller = new AbortController()
    let pending!: Promise<unknown>
    act(() => {
      pending = result.current.actions.onSubmit({
        message: "First question",
        image: "",
        controller
      })
    })
    await waitFor(() => expect(mocks.createChat).toHaveBeenCalledTimes(1))
    await act(async () => {
      controller.abort()
      creating.resolve({ id: "late-chat" })
      await pending
    })
    expect(result.current.state.serverChatId).toBeNull()
    expect(mocks.ensureHistory).not.toHaveBeenCalled()
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    expect(mocks.watches.size).toBe(0)
  })

  it("does not attach a pending first-turn creation to a different local history", async () => {
    const creating = deferred<{ id: string }>()
    mocks.createChat.mockReturnValueOnce(creating.promise)
    const { result } = renderWorkspace()
    let pending!: Promise<unknown>
    act(() => {
      pending = result.current.actions.onSubmit({
        message: "Old question",
        image: ""
      })
    })
    await waitFor(() => expect(mocks.createChat).toHaveBeenCalledTimes(1))
    await act(async () => {
      useStoreMessageOption.setState({
        historyId: "other-local",
        serverChatId: "other-chat"
      })
      creating.resolve({ id: "late-chat" })
      await pending
    })
    expect(mocks.ensureHistory).not.toHaveBeenCalled()
    expect(mocks.pageAssistModel).not.toHaveBeenCalled()
    expect(result.current.state.serverChatId).toBe("other-chat")
    expect(result.current.state.historyId).toBe("other-local")
  })

  it.each(["initialize", "create", "link"])(
    "rejects an A to B to A response during %s before inference",
    async (boundary) => {
      const blocked = deferred<unknown>()
      if (boundary === "initialize")
        mocks.initialize.mockReturnValueOnce(blocked.promise)
      if (boundary === "create")
        mocks.createChat.mockReturnValueOnce(blocked.promise)
      if (boundary === "link")
        mocks.ensureHistory.mockReturnValueOnce(blocked.promise)
      const { result } = renderWorkspace()
      let pending!: Promise<unknown>
      act(() => {
        pending = result.current.actions.onSubmit({
          message: "First question",
          image: ""
        })
      })
      const target =
        boundary === "initialize"
          ? mocks.initialize
          : boundary === "create"
            ? mocks.createChat
            : mocks.ensureHistory
      await waitFor(() => expect(target).toHaveBeenCalled())
      await act(async () => {
        replaceAuthority("synthetic-b")
        replaceAuthority("synthetic-a")
        blocked.resolve(
          boundary === "create" ? { id: "late-chat" } : "late-history"
        )
        await pending
      })
      expect(result.current.state.serverChatId).toBeNull()
      expect(result.current.state.messages).toHaveLength(0)
      expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      expect(mocks.watches.size).toBe(0)
    }
  )

  it("rechecks an autosave after initialization when the send path has established a conversation", async () => {
    const initializing = deferred<void>()
    mocks.initialize.mockReturnValueOnce(initializing.promise)
    seedLocalDraft()
    const { result } = renderWorkspace()
    await waitFor(() => expect(mocks.initialize).toHaveBeenCalledTimes(1))
    await act(async () => {
      useStoreMessageOption.getState().setServerChatId("canonical-chat")
      initializing.resolve()
    })
    expect(mocks.createChat).not.toHaveBeenCalled()
    expect(result.current.state.serverChatId).toBe("canonical-chat")
  })

  it.each(["stream", "local persistence"])(
    "keeps the new account's state when an old %s completes",
    async (boundary) => {
      const blocked = deferred<void>()
      if (boundary === "stream") {
        mocks.pageAssistModel.mockImplementationOnce(
          async ({ conversationId }) => ({
            saveToDb: true,
            conversationId,
            stream: async function* () {
              await blocked.promise
              yield "Old account reply"
            }
          })
        )
      } else {
        mocks.saveMessage.mockImplementationOnce(async () => {
          await blocked.promise
        })
      }
      const { result } = renderWorkspace()
      let pending!: Promise<unknown>
      act(() => {
        pending = result.current.actions.onSubmit({
          message: "First question",
          image: ""
        })
      })
      await waitFor(() =>
        expect(
          boundary === "stream" ? mocks.pageAssistModel : mocks.saveMessage
        ).toHaveBeenCalled()
      )
      const bobMessage = {
        id: "bob-message",
        isBot: false,
        name: "You",
        message: "Bob's own draft",
        sources: []
      }
      await act(async () => {
        replaceAuthority("synthetic-b")
        useStoreMessageOption.setState({
          historyId: "bob-local",
          serverChatId: "bob-chat",
          messages: [bobMessage],
          history: [{ role: "user", content: "Bob's own draft" }]
        })
        blocked.resolve()
        await pending
      })
      expect(result.current.state.messages).toEqual([bobMessage])
      expect(result.current.state.history.map((row) => row.content)).toEqual([
        "Bob's own draft"
      ])
      expect(result.current.state.serverChatId).toBe("bob-chat")
    }
  )

  it.each(["initialize", "create", "message"])(
    "stops old autosave writes after A to B to A during %s",
    async (boundary) => {
      const blocked = deferred<unknown>()
      if (boundary === "initialize")
        mocks.initialize.mockReturnValueOnce(blocked.promise)
      if (boundary === "create")
        mocks.createChat.mockReturnValueOnce(blocked.promise)
      if (boundary === "message")
        mocks.addChatMessage.mockReturnValueOnce(blocked.promise)
      seedLocalDraft()
      const { result } = renderWorkspace()
      const target =
        boundary === "initialize"
          ? mocks.initialize
          : boundary === "create"
            ? mocks.createChat
            : mocks.addChatMessage
      await waitFor(() => {
        expect(mocks.notifyError.mock.calls).toEqual([])
        expect(target).toHaveBeenCalled()
      })
      await act(async () => {
        replaceAuthority("synthetic-b")
        useStoreMessageOption.setState({
          historyId: null,
          history: [],
          serverChatId: null
        })
        replaceAuthority("synthetic-a")
        blocked.resolve(boundary === "create" ? { id: "late-chat" } : undefined)
      })
      await waitFor(() => expect(mocks.watches.size).toBe(0))
      expect(mocks.addChatMessage).toHaveBeenCalledTimes(
        boundary === "message" ? 1 : 0
      )
      expect(result.current.state.serverChatId).toBeNull()
    }
  )

  describe("qualified SDK promotion ACK", () => {
    let copyScene: ReturnType<typeof vi.spyOn>
    let promotionWait: ReturnType<typeof vi.spyOn>

    beforeEach(async () => {
      useActorStore.getState().reset()
      const actor = await vi.importActual<typeof import("@/utils/actor")>("@/utils/actor")
      mocks.injectActor.mockImplementation(actor.maybeInjectActorMessage)
      copyScene = vi.spyOn(await import("@/services/actor-settings"), "copyActorSceneToBoundChat")
      promotionWait = vi.spyOn(await import("@/services/pending-chat-promotion"), "waitForChatPromotion")
    })
    afterEach(() => { copyScene.mockRestore(); promotionWait.mockRestore() })

    // Legacy transcript IDs are metadata only. This fixture owns one private
    // fresh Scene; no H1 capability or ID-derived native/local target exists.
    const mountPromotion = async () => {
      seedLocalDraft()
      const originalAddress = useStoreMessageOption.getState().chatDraftAddress!
      if (originalAddress.kind !== "fresh") throw new Error("Expected original private Scene")
      const originalConfig = mocks.config
      const verifiedScope = await resolveServicePromptScope()
      const requestScope = { config: verifiedScope.config, userId: verifiedScope.userId }
      const account = { requestScope, isCurrent: () => mocks.config === originalConfig }
      const settings = { ...createDefaultActorSettings(), isEnabled: true,
        notes: "Frozen original promotion Scene" }
      const record = { value: settings, updatedAt: 1700000000000 }
      mocks.getActorScene.mockImplementation(async ({ target }) => ({
        target: target!, settings: structuredClone(settings), originalRecord: record,
        origin: "scene", profileUnavailable: false
      }))
      const captureScene = async () => {
        const source = captureChatDraftSource(() => account.isCurrent() &&
          useStoreMessageOption.getState().chatDraftAddress === originalAddress)
        const target = captureActorSettingsTarget({ address: originalAddress,
          requestScope, accountIsCurrent: account.isCurrent, isCurrent: source.isCurrent })
        if (!target) throw new Error("Original private Scene retired")
        return captureActorSceneSendForTarget(target, account, source.isCurrent, account.isCurrent)!.read()
      }
      const originalScene = await captureScene()
      mocks.linkMirror.mockImplementation(async ({ chatId, title, ownerKey }) => {
        expect(ownerKey).toBe(serverChatMirrorOwnerKey({ requestScope }))
        expect(mocks.serverRows.has(chatId)).toBe(true)
        mocks.mirrorHistories.set("local-draft", { id: "local-draft", title,
          server_chat_id: chatId, server_scope_key: ownerKey })
        return "local-draft"
      })
      const hook = renderHook(({ ready }) => {
        const state = useStoreMessageOption()
        const [controller, updateController] = React.useState<AbortController | null>(null)
        const controllerRef = React.useRef<AbortController | null>(null)
        const setController = React.useCallback((next: AbortController | null) => {
          controllerRef.current = next
          updateController(next)
        }, [])
        const getController = React.useCallback(() => controllerRef.current, [])
        const mirror = useServerChatHistoryId({ serverChatId: state.serverChatId,
          historyId: state.historyId, setHistoryId: state.setHistoryId,
          temporaryChat: false, t: loaderTranslate })
        const actions = useRawChatActions({ ...createHookOptions(), ...state,
          abortController: controller, setAbortController: setController,
          getAbortController: getController,
          ensureServerChatHistoryId: mirror.ensureServerChatHistoryId
        } as Parameters<typeof useRawChatActions>[0])
        const persistence = usePlaygroundPersistence({ ...state,
          isConnectionReady: ready, isFireFoxPrivateMode: false,
          setTemporaryChat: (temporaryChat) => useStoreMessageOption.setState({ temporaryChat }),
          clearChat: vi.fn(), selectedCharacter: null, selectedAssistantMode: null,
          assistantOverlayActive: false, serverPersistenceHintSeen: true,
          setServerPersistenceHintSeen: vi.fn(), invalidateServerChatHistory: vi.fn(),
          navigate: vi.fn(), notificationApi: createHookOptions().notification,
          t: createHookOptions().t
        } as Parameters<typeof usePlaygroundPersistence>[0])
        const queue = useComposerQueue({ isConnectionReady: ready,
          isStreaming: state.streaming, queuedMessages: state.queuedMessages,
          setQueuedMessages: state.setQueuedMessages,
          sendQueuedRequest: async (item, assertDispatchReady) => {
            const scene = await captureScene()
            assertDispatchReady()
            const outcome = await actions.onSubmit({ message: item.promptText,
              image: item.image, actorSceneSend: scene })
            if (outcome.status !== "submitted") throw new Error("Queued SDK send did not submit")
          },
          stopStreamingRequest: vi.fn(), resolveConversationId: () => state.historyId,
          buildQueuedDocuments: () => [],
          buildQueuedRequestSnapshot: () => ({ selectedModel: state.selectedModel }),
          isQueuedDispatchBlocked: false, cancelCurrentAndRunDisabledReasonText: null })
        return { actions, persistence, queue, state }
      }, { initialProps: { ready: true } })
      const send = (scene = originalScene, controller?: AbortController) =>
        hook.result.current.actions.onSubmit({ message: "Follow-up question", image: "",
          actorSceneSend: scene, ...(controller ? { controller } : {}) })
      return { ...hook, send, captureScene, originalScene, originalAddress, record, requestScope }
    }

    it.each(["create", "message"] as const)(
      "waits for the entire local promotion during %s before a follow-up and queued turn",
      async boundary => {
        const blocked = deferred<void>()
        if (boundary === "create") {
          mocks.createChat.mockImplementationOnce(async () => {
            mocks.serverRows.set("promoted-chat", [])
            await blocked.promise
            return { id: "promoted-chat" }
          })
        } else {
          mocks.addChatMessage.mockImplementationOnce(async (id, row) => {
            await blocked.promise
            mocks.serverRows.get(id)!.push({ ...row, id: "promoted-user", version: 1 })
            return { id: "promoted-user", version: 1 }
          })
        }
        const view = await mountPromotion()
        let followUp: ReturnType<typeof view.send> | undefined
        try {
          await waitFor(() => expect(boundary === "create" ? mocks.createChat : mocks.addChatMessage).toHaveBeenCalledOnce())
          const scene = boundary === "create" ? view.originalScene : await view.captureScene()
          act(() => { followUp = view.send(scene) })
          await waitFor(() => expect(promotionWait).toHaveBeenCalledOnce())
          expect(promotionWait.mock.calls[0][0]).toBe(useStoreMessageOption.getState().setServerChatId)
          expect(promotionWait.mock.calls[0][1]).toBe("local-draft")
          expect(promotionWait.mock.calls[0][2].requestScope).toEqual(view.requestScope)
          act(() => { view.result.current.queue.enqueue({ promptText: "Queued question", image: "" }) })
          expect(view.result.current.state.queuedMessages).toHaveLength(1)
          expect(mocks.pageAssistModel).not.toHaveBeenCalled()
          let outcome: unknown
          await act(async () => { blocked.resolve(); outcome = await followUp })
          expect(outcome, JSON.stringify(outcome)).toMatchObject({ status: "submitted" })
          await waitFor(() => expect(view.result.current.state.queuedMessages).toHaveLength(0))
          expect(mocks.createChat).toHaveBeenCalledOnce()
          expect(mocks.serverRows.size).toBe(1)
          const chatId = view.result.current.state.serverChatId!
          expect(mocks.serverRows.get(chatId)?.map(row => row.content)).toEqual([
            "Own draft", "Own answer", "Follow-up question", "Answer: Follow-up question",
            "Queued question", "Answer: Queued question" ])
          expect(mocks.pageAssistModel.mock.calls.map(([request]) => request.conversationId)).toEqual([chatId, chatId])
          expect(mocks.createChat.mock.calls[0][1].requestScope).toEqual(view.requestScope)
          expect(view.result.current.state.historyId).toBe("local-draft")
          expect(view.result.current.state.chatDraftAddress).toBe(view.originalAddress)
          expect(view.originalScene.scene.originalRecord).toBe(view.record)
          expect(mocks.injectActor.mock.calls.map(([, sceneSettings]) => sceneSettings.notes)).toEqual([
            "Frozen original promotion Scene", "Frozen original promotion Scene" ])
          expect(copyScene).not.toHaveBeenCalled()
          expect(useActorStore.getState().applied).toBeNull()
        } finally {
          blocked.resolve()
          await followUp
          view.unmount()
        }
      }
    )

    it("rechecks the current conversation after promotion finishes during send initialization", async () => {
      const creating = deferred<void>(), sending = deferred<void>()
      mocks.createChat.mockImplementationOnce(async () => {
        mocks.serverRows.set("promoted-before-ensure", [])
        await creating.promise
        return { id: "promoted-before-ensure" }
      })
      const view = await mountPromotion()
      let followUp: ReturnType<typeof view.send> | undefined
      try {
        await waitFor(() => expect(mocks.createChat).toHaveBeenCalledOnce())
        mocks.initialize.mockReturnValueOnce(sending.promise)
        const initializeCalls = mocks.initialize.mock.calls.length
        act(() => { followUp = view.send() })
        await waitFor(() => expect(mocks.initialize).toHaveBeenCalledTimes(initializeCalls + 1))
        expect(view.result.current.state.serverChatId).toBeNull()
        await act(async () => { creating.resolve() })
        await waitFor(() => expect(mocks.addChatMessage).toHaveBeenCalledTimes(2))
        expect(mocks.pageAssistModel).not.toHaveBeenCalled()
        expect(promotionWait).not.toHaveBeenCalled()
        let outcome: unknown
        await act(async () => { sending.resolve(); outcome = await followUp })
        expect(outcome, JSON.stringify(outcome)).toMatchObject({ status: "submitted" })
        expect(mocks.createChat).toHaveBeenCalledOnce()
        expect(mocks.serverRows.get("promoted-before-ensure")?.map(row => row.content)).toEqual([
          "Own draft", "Own answer", "Follow-up question", "Answer: Follow-up question" ])
        expect(mocks.pageAssistModel.mock.calls[0][0].conversationId).toBe("promoted-before-ensure")
        expect(view.result.current.state.chatDraftAddress).toBe(view.originalAddress)
        expect(view.originalScene.scene.originalRecord).toBe(view.record)
        expect(copyScene).not.toHaveBeenCalled()
        expect(useActorStore.getState().applied).toBeNull()
      } finally {
        creating.resolve(); sending.resolve()
        await followUp
        view.unmount()
      }
    })

    it.each(["New with same history ID", "source selection", "account ABA", "foreign server ID"] as const)(
      "refuses SDK promotion ACK after original %s retirement and preserves replacement work",
      async boundary => {
        const creating = deferred<void>()
        mocks.createChat.mockImplementationOnce(async () => {
          mocks.serverRows.set("retired-promotion-chat", [])
          await creating.promise
          return { id: "retired-promotion-chat", source: "old-source", version: 1 }
        })
        const view = await mountPromotion()
        let followUp: ReturnType<typeof view.send> | undefined
        try {
          await waitFor(() => expect(mocks.createChat).toHaveBeenCalledOnce())
          act(() => { followUp = view.send() })
          await waitFor(() => expect(promotionWait).toHaveBeenCalledOnce())
          expect(promotionWait.mock.calls[0][0]).toBe(useStoreMessageOption.getState().setServerChatId)
          expect(promotionWait.mock.calls[0][1]).toBe("local-draft")
          expect(promotionWait.mock.calls[0][2].requestScope).toEqual(view.requestScope)
          let replacementAddress: unknown
          act(() => {
            if (boundary === "New with same history ID") {
              useStoreMessageOption.getState().startNewChatDraft(false)
              useStoreMessageOption.setState({ historyId: "local-draft" })
            }
            if (boundary === "source selection") usePlaygroundSessionStore.setState(state => ({ sourceSelectionRevision: state.sourceSelectionRevision + 1 }))
            if (boundary === "account ABA") { replaceAuthority("synthetic-b"); replaceAuthority("synthetic-a") }
            if (boundary === "foreign server ID") useStoreMessageOption.getState().setServerChatId("foreign-chat")
            replacementAddress = useStoreMessageOption.getState().chatDraftAddress
            useStoreMessageOption.setState({ serverChatSource: "Keep replacement source", serverChatVersion: 77 })
          })
          const replacement = useStoreMessageOption.getState()
          const expectedReplacement = { historyId: replacement.historyId,
            serverChatId: replacement.serverChatId,
            serverChatSource: replacement.serverChatSource,
            serverChatVersion: replacement.serverChatVersion }
          let outcome: unknown
          await act(async () => { creating.resolve(); outcome = await followUp })
          expect(outcome).not.toMatchObject({ status: "submitted" })
          expect(mocks.pageAssistModel).not.toHaveBeenCalled()
          expect(view.result.current.state.chatDraftAddress).toBe(replacementAddress)
          expect(view.result.current.state).toMatchObject(expectedReplacement)
          expect(mocks.addChatMessage).not.toHaveBeenCalled()
          expect(copyScene).not.toHaveBeenCalled()
          expect(useActorStore.getState().applied).toBeNull()
        } finally {
          creating.resolve()
          await followUp
          view.unmount()
        }
      }
    )

    it.each(["New", "source ABA"] as const)(
      "does not acknowledge the promotion's issued ID after synchronous subscriber %s",
      async boundary => {
        const creating = deferred<void>()
        mocks.createChat.mockImplementationOnce(async () => {
          mocks.serverRows.set("subscriber-promotion-chat", [])
          await creating.promise
          return { id: "subscriber-promotion-chat", source: "old-source", version: 1 }
        })
        const view = await mountPromotion()
        let followUp: ReturnType<typeof view.send> | undefined
        let replacementAddress: unknown
        const unsubscribe = useStoreMessageOption.subscribe(state => {
          if (state.serverChatId !== "subscriber-promotion-chat") return
          unsubscribe()
          state.startNewChatDraft(false)
          if (boundary === "source ABA") useStoreMessageOption.getState().setChatDraftAddress(view.originalAddress)
          replacementAddress = useStoreMessageOption.getState().chatDraftAddress
          useStoreMessageOption.setState({ historyId: "local-draft", serverChatId: "replacement-chat",
            serverChatSource: "Keep subscriber source", serverChatVersion: 77 })
        })
        try {
          await waitFor(() => expect(mocks.createChat).toHaveBeenCalledOnce())
          act(() => { followUp = view.send() })
          await waitFor(() => expect(promotionWait).toHaveBeenCalledOnce())
          expect(promotionWait.mock.calls[0][0]).toBe(useStoreMessageOption.getState().setServerChatId)
          expect(promotionWait.mock.calls[0][1]).toBe("local-draft")
          expect(promotionWait.mock.calls[0][2].requestScope).toEqual(view.requestScope)
          await act(async () => { creating.resolve(); await followUp })
          expect(mocks.pageAssistModel).not.toHaveBeenCalled()
          expect(view.result.current.state.chatDraftAddress).toBe(replacementAddress)
          expect(view.result.current.state).toMatchObject({ historyId: "local-draft", serverChatId: "replacement-chat",
            serverChatSource: "Keep subscriber source", serverChatVersion: 77 })
          expect(mocks.addChatMessage).not.toHaveBeenCalled()
          expect(copyScene).not.toHaveBeenCalled()
          expect(useActorStore.getState().applied).toBeNull()
        } finally {
          unsubscribe(); creating.resolve()
          await followUp
          view.unmount()
        }
      }
    )

    it("cancels the original SDK promotion waiter without cancelling its owning save", async () => {
      const creating = deferred<void>()
      mocks.createChat.mockImplementationOnce(async () => {
        mocks.serverRows.set("uncancelled-promotion", [])
        await creating.promise
        return { id: "uncancelled-promotion" }
      })
      const view = await mountPromotion()
      const controller = new AbortController()
      let followUp: ReturnType<typeof view.send> | undefined
      try {
        await waitFor(() => expect(mocks.createChat).toHaveBeenCalledOnce())
        act(() => { followUp = view.send(view.originalScene, controller) })
        await waitFor(() => expect(promotionWait).toHaveBeenCalledOnce())
        await act(async () => { controller.abort(); await followUp })
        expect(mocks.createChat.mock.calls[0][1].signal.aborted).toBe(false)
        expect(mocks.pageAssistModel).not.toHaveBeenCalled()
        await act(async () => { creating.resolve() })
        await waitFor(() => expect(mocks.serverRows.get("uncancelled-promotion")).toHaveLength(2))
        const retryScene = await view.captureScene()
        let outcome: unknown
        await act(async () => { outcome = await view.send(retryScene) })
        expect(outcome, JSON.stringify(outcome)).toMatchObject({ status: "submitted" })
        expect(mocks.createChat).toHaveBeenCalledOnce()
        expect(mocks.serverRows.get("uncancelled-promotion")?.map(row => row.content)).toEqual([
          "Own draft", "Own answer", "Follow-up question", "Answer: Follow-up question" ])
      } finally {
        creating.resolve()
        await followUp
        view.unmount()
      }
    })
  })

  describe("legacy SDK scene dispatch continuation", () => {
    let copyScene: ReturnType<typeof vi.spyOn>

    beforeEach(async () => {
      useActorStore.getState().reset()
      const actor = await vi.importActual<typeof import("@/utils/actor")>("@/utils/actor")
      mocks.injectActor.mockImplementation(actor.maybeInjectActorMessage)
      copyScene = vi.spyOn(await import("@/services/actor-settings"), "copyActorSceneToBoundChat")
      mocks.linkMirror.mockImplementation(async ({ chatId, title, ownerKey }) => {
        const id = "sdk-certified-mirror"
        mocks.mirrorHistories.set(id, {
          id, title, server_chat_id: chatId, server_scope_key: ownerKey
        })
        return id
      })
    })
    afterEach(() => copyScene.mockRestore())

    // No H1 provider is installed: these are legacy save_to_db/stream ACK cases.
    // Only SDK create/link and scene-read I/O are declared doubles. The real
    // mirror hook publishes the local alias into the actual option store.
    const mountSdkScene = async (scope: ChatScope = { type: "global" }, research = false) => {
      const state = useStoreMessageOption.getState()
      const address = state.chatDraftAddress!
      if (!research) {
        if (address?.kind !== "fresh") throw new Error("Expected a fresh SDK source")
        state.setChatDraftAddress({ ...address, scope })
      }
      const originalAddress = useStoreMessageOption.getState().chatDraftAddress!
      const originalConfig = mocks.config
      const verifiedScope = await resolveServicePromptScope()
      const requestScope = { config: verifiedScope.config, userId: verifiedScope.userId }
      const account = { requestScope, isCurrent: () => mocks.config === originalConfig }
      if (research) {
        if (scope.type !== "workspace") throw new Error("Research requires a workspace")
        mocks.researchAccount = account
        useWorkspaceStore.setState({ workspaceId: scope.workspaceId, workspaceChatReferenceId: "research-reference" })
        mocks.getChat.mockImplementation(async id => ({ id, scope_type: "workspace", workspace_id: scope.workspaceId }))
      }
      const source = captureChatDraftSource(account.isCurrent)
      const target = research ? null : captureActorSettingsTarget({
        address: originalAddress, requestScope, accountIsCurrent: account.isCurrent,
        isCurrent: source.isCurrent
      })!
      const settings = { ...createDefaultActorSettings(), isEnabled: true,
        notes: "Frozen original SDK scene" }
      const record = { value: settings, updatedAt: 1700000000000 }
      mocks.getActorScene.mockImplementation(async ({ target: readTarget }) => ({
        target: readTarget!, settings: structuredClone(settings), originalRecord: record,
        origin: "scene", profileUnavailable: false
      }))
      const scene = research ? undefined : await captureActorSceneSendForTarget(target, account, source.isCurrent, account.isCurrent)!.read()
      const captureSdkScene = async () => {
        const currentSource = captureChatDraftSource(() => account.isCurrent() &&
          useStoreMessageOption.getState().chatDraftAddress === originalAddress)
        const currentTarget = captureActorSettingsTarget({
          address: originalAddress, requestScope, accountIsCurrent: account.isCurrent,
          isCurrent: currentSource.isCurrent
        })
        if (!currentTarget) throw new Error("Original SDK Scene retired")
        return captureActorSceneSendForTarget(currentTarget, account,
          currentSource.isCurrent, account.isCurrent)!.read()
      }
      const hook = renderHook(() => {
        const { capturePrivateScene } = useResearchActorScene(scope.type === "workspace" ? scope.workspaceId : null, "research-reference")
        const current = useStoreMessageOption()
        const [controller, updateController] = React.useState<AbortController | null>(null)
        const controllerRef = React.useRef<AbortController | null>(null)
        const setController = React.useCallback((next: AbortController | null) => {
          controllerRef.current = next
          updateController(next)
        }, [])
        const getController = React.useCallback(() => controllerRef.current, [])
        const mirror = useServerChatHistoryId({
          serverChatId: current.serverChatId, historyId: current.historyId,
          setHistoryId: current.setHistoryId, temporaryChat: false, t: loaderTranslate
        })
        const actions = useRawChatActions({
          ...createHookOptions(), ...current, scope,
          capturePrivateScene: research ? capturePrivateScene : undefined,
          abortController: controller, setAbortController: setController,
          getAbortController: getController,
          ensureServerChatHistoryId: mirror.ensureServerChatHistoryId
        } as Parameters<typeof useRawChatActions>[0])
        return { actions, state: current }
      })
      const send = () => hook.result.current.actions.onSubmit({
        message: "SDK original question", image: "", ...(research ? {} : { actorSceneSend: scene })
      })
      return { ...hook, send, captureSdkScene, scene, target, record, originalAddress, requestScope }
    }

    it.each(["missing", "foreign"] as const)("S04 standalone Research retains its real private Scene across first Send, next turn and cold reload with %s draft state", async cold => {
      const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
      mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
      mocks.realFormatter = true
      mocks.ragSearch.mockResolvedValue({ documents: [{ content: "Selene is the telescope.", metadata: { media_id: 42, title: "Rowan", type: "text" } }] })
      mocks.streamMessage.mockImplementation(async function* () { yield "The telescope is Selene." })
      const scope = { type: "workspace", workspaceId: "sdk-original-workspace" } as const
      act(() => useStoreMessageOption.setState({ chatDraftAddress: null }))
      let view = await mountSdkScene(scope, true)
      expect(mocks.getActorScene).not.toHaveBeenCalled()
      act(() => useStoreMessageOption.setState({ ragMediaIds: [42], fileRetrievalEnabled: true, chatMode: "rag" }))
      try {
        let outcome: unknown
        await act(async () => { outcome = await view.send() })
        expect(outcome, JSON.stringify(outcome)).toMatchObject({ status: "submitted" })
        const originalKey = mocks.getActorScene.mock.calls.at(-1)![0].target!.key
        await act(async () => { expect(await view.send()).toMatchObject({ status: "submitted" }) })
        expect(mocks.getActorScene.mock.calls.at(-1)![0].target!.key).toBe(originalKey)
        view.unmount()
        act(() => useStoreMessageOption.setState({ chatDraftAddress: cold === "missing" ? null : { kind: "native", id: "foreign-chat", ownerKey: "foreign-owner", scope: { type: "global" } } }))
        view = await mountSdkScene(scope, true)
        expect(view.result.current.state.serverChatId).toBe("chat-1")
        await act(async () => { expect(await view.send()).toMatchObject({ status: "submitted" }) })
        expect(mocks.getActorScene.mock.calls.at(-1)![0].target!.key).toBe(originalKey)
        expect(mocks.createChat).toHaveBeenCalledOnce()
        expect(mocks.ragSearch).toHaveBeenCalledTimes(3)
        expect(mocks.streamMessage).toHaveBeenCalledTimes(3)
        expect(mocks.serverRows.get("chat-1")).toHaveLength(6)
      } finally { view.unmount() }
    })

    it.each(["unchanged source status polling", "unselected source becoming ready", "unselected source failing", "unselected folder membership"])("continues a Research RAG answer across %s", async refresh => {
      const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
      mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
      mocks.realFormatter = true
      mocks.streamMessage.mockImplementation(async function* () { yield "The department proposal is described here [1]." })
      const evidence = { documents: [{ content: "Education proposal evidence", metadata: { media_id: 42, title: "Education", type: "pdf" } }] }
      const held = deferred<typeof evidence>()
      mocks.ragSearch.mockImplementation(() => held.promise)
      useWorkspaceStore.setState({ sources: [
        { id: "education", mediaId: 42, title: "Education", type: "pdf", status: "ready", addedAt: new Date() },
        { id: "unselected", mediaId: 43, title: "Other upload", type: "pdf", status: "processing", addedAt: new Date() }
      ], selectedSourceIds: ["education"], selectedSourceFolderIds: [], sourceFolders: [], sourceFolderMemberships: [] })
      const view = await mountSdkScene({ type: "workspace", workspaceId: "sdk-original-workspace" }, true)
      act(() => useStoreMessageOption.setState({ ragMediaIds: [42], fileRetrievalEnabled: true, chatMode: "rag" }))
      let pending!: ReturnType<typeof view.send>
      try {
        act(() => { pending = view.send() })
        await waitFor(() => expect(mocks.ragSearch).toHaveBeenCalledOnce())
        await act(async () => {
          if (refresh === "unselected folder membership") useWorkspaceStore.setState({ sourceFolderMemberships: [{ sourceId: "unselected", folderId: "other" }] })
          else useWorkspaceStore.getState().setSourceStatusByMediaId(refresh === "unchanged source status polling" ? 42 : 43,
            refresh === "unselected source failing" ? "error" : "ready", "Keyword search status refreshed")
        })
        await act(async () => {
          held.resolve(evidence)
          expect(await pending).toMatchObject({ status: "submitted" })
        })
        expect(mocks.streamMessage).toHaveBeenCalledOnce()
        await waitFor(() => expect(view.result.current.state.messages.at(-1)?.message).toContain("department proposal"))
      } finally { held.resolve(evidence); await pending; view.unmount() }
    })

    it.each(["media", "capture", "readiness", "note evidence", "folder hierarchy"] as const)("retires a Research RAG turn when its %s changes and identifies its abandoned rows", async boundary => {
      const evidence = { documents: [{ content: "Original evidence", metadata: { media_id: 42 } }] }
      const held = deferred<typeof evidence>()
      mocks.ragSearch.mockImplementation(() => held.promise)
      useWorkspaceStore.setState({ sources: [{ id: "education", mediaId: 42, title: "Education", type: "pdf", status: "ready", addedAt: new Date() }],
        selectedSourceIds: boundary === "folder hierarchy" ? [] : ["education"], selectedSourceFolderIds: boundary === "folder hierarchy" ? ["group"] : [],
        sourceFolders: [{ id: "group", workspaceId: "sdk-original-workspace", name: "Group", parentFolderId: null, createdAt: new Date(), updatedAt: new Date() }, { id: "child", workspaceId: "sdk-original-workspace", name: "Child", parentFolderId: "group", createdAt: new Date(), updatedAt: new Date() }],
        sourceFolderMemberships: [{ sourceId: "education", folderId: "child" }] })
      const view = await mountSdkScene({ type: "workspace", workspaceId: "sdk-original-workspace" }, true)
      act(() => useStoreMessageOption.setState({ ragMediaIds: [42], fileRetrievalEnabled: true, chatMode: "rag" }))
      let pending!: ReturnType<typeof view.send>
      try {
        act(() => { pending = view.send() })
        await waitFor(() => expect(mocks.ragSearch).toHaveBeenCalledOnce())
        const provisionalIds = view.result.current.state.messages.map(row => row.id)
        await act(async () => { useWorkspaceStore.setState(state => boundary === "folder hierarchy"
          ? { sourceFolders: state.sourceFolders.map(folder => ({ ...folder, parentFolderId: null })) }
          : { sources: state.sources.map(source => {
          if (boundary === "media") return { ...source, mediaId: 43 }
          if (boundary === "readiness") return { ...source, status: "processing" as const }
          if (boundary === "note evidence") return { ...source, knowledgeQaEvidence: { importId: "changed-import", threadId: null, snapshot: true, sources: [] } }
          return { ...source, webCapture: { clipId: "new", requestedUrl: "https://example.test", capturedAt: "2026-11-15", contentSha256: "changed", refreshOf: null, mediaId: 42, versionNumber: 2, versionUuid: "new-version" } }
        }) }) })
        await act(async () => {
          held.resolve(evidence)
          expect(await pending).toMatchObject({ status: "skipped", discardedMessageIds: expect.arrayContaining(provisionalIds) })
        })
        expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      } finally { held.resolve(evidence); await pending; view.unmount() }
    })

    it.each(["New reference", "workspace", "account", "selection", "unmount"] as const)("S04 retires a held Research scene before inference on %s", async boundary => {
      const view = await mountSdkScene({ type: "workspace", workspaceId: "sdk-original-workspace" }, true)
      act(() => useStoreMessageOption.setState({ ragMediaIds: [42], fileRetrievalEnabled: true, chatMode: "rag" }))
      const held = deferred<void>()
      mocks.getActorScene.mockClear()
      mocks.getActorScene.mockImplementationOnce(async ({ target }) => {
        await held.promise
        return { target: target!, settings: createDefaultActorSettings(), originalRecord: null, origin: "default", profileUnavailable: false }
      })
      let pending!: ReturnType<typeof view.send>
      try {
        act(() => { pending = view.send() })
        await waitFor(() => expect(mocks.getActorScene).toHaveBeenCalledOnce())
        act(() => {
          if (boundary === "New reference") useWorkspaceStore.setState({ workspaceChatReferenceId: "replacement-reference" })
          if (boundary === "workspace") useWorkspaceStore.setState({ workspaceId: "replacement-workspace" })
          if (boundary === "selection") useWorkspaceStore.setState({ selectedSourceIds: ["replacement-source"] })
          if (boundary === "account") replaceAuthority("synthetic-b")
          if (boundary === "unmount") view.unmount()
        })
        await act(async () => { held.resolve(); expect(await pending).not.toMatchObject({ status: "submitted" }) })
        expect(mocks.ragSearch).not.toHaveBeenCalled()
        expect(mocks.pageAssistModel).not.toHaveBeenCalled()
        expect(mocks.createChat).not.toHaveBeenCalled()
      } finally { held.resolve(); await pending; view.unmount() }
    })

    it.each([false, true])(
      'S04 retries a failed workspace query with raw question and retained citations; prior user ACK %s',
      async (alreadyAcknowledged) => {
        vi.spyOn(i18n, 't').mockImplementation((...args) => {
          const [key, fallback] = args;
          return typeof fallback === 'string' ? fallback : String(key);
        });
        const actualModels = await vi.importActual<typeof import('@/models')>('@/models');
        mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel);
        mocks.realFormatter = true;
        mocks.realPersistence = true;
        mocks.ragSearch.mockResolvedValue({
          documents: [
            {
              content: 'Visitors enter through the east gate.',
              metadata: { media_id: 42, title: 'Rowan report', type: 'text' },
            },
          ],
        });
        let attempt = 0;
        mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
          attempt += 1;
          if (attempt === 2) throw new Error('Provider temporarily unavailable');
          const answer = attempt === 1 ? 'Prior cited answer.' : 'Visitors use the east gate.';
          if (options.saveToDb) {
            const userId = `native-user-${attempt}`,
              answerId = `native-answer-${attempt}`;
            mocks.serverRows
              .get(options.conversationId)!
              .push(
                { id: userId, role: 'user', content: String(messages.at(-1)!.content) },
                { id: answerId, role: 'assistant', content: answer }
              );
            onChunk({
              tldw_conversation_id: options.conversationId,
              tldw_user_message_id: userId,
              tldw_message_id: answerId,
            });
          }
          yield answer;
        });
        const originalNotes = useWorkspaceStore.getState().notes;
        useWorkspaceStore.setState({ notes: 'Retained S04 report.' });
        const view = await mountSdkScene(
          { type: 'workspace', workspaceId: 'sdk-original-workspace' },
          true
        );
        act(() =>
          useStoreMessageOption.setState({
            ragMediaIds: [42],
            fileRetrievalEnabled: true,
            chatMode: 'rag',
          })
        );
        try {
          await act(async () => {
            await view.send();
          });
          const priorRows = structuredClone(mocks.serverRows.get('chat-1')!);
          const priorMessage = structuredClone(view.result.current.state.messages.at(-1));
          await act(async () => {
            await view.result.current.actions.onSubmit({ message: 'Which entrance?', image: '' });
          });
          const question = view.result.current.state.messages.filter((row) => !row.isBot).at(-1)!;
          expect(view.result.current.state.messages.at(-1)?.message).toContain('__tldw_error__:');
          expect(
            decodeChatErrorPayload(view.result.current.state.messages.at(-1)!.message)
          ).not.toBeNull();
          if (alreadyAcknowledged) {
            // A reconciled failed turn may already own its canonical user row.
            const ack = await mocks.addChatMessage('chat-1', {
              role: 'user',
              content: question.message,
            });
            act(() =>
              useStoreMessageOption
                .getState()
                .setMessages((rows) =>
                  rows.map((row) =>
                    row.id === question.id ? { ...row, serverMessageId: ack.id } : row
                  )
                )
            );
            const local = mocks.rows.find((row) => row.id === question.id)!;
            local.serverMessageId = ack.id;
          }
          const writesBeforeRetry = mocks.addChatMessage.mock.calls.length;
          await act(async () => {
            await view.result.current.actions.regenerateLastMessage();
          });
          expect(
            mocks.addChatMessage.mock.calls.slice(writesBeforeRetry).map((call) => call[1].role)
          ).toEqual(alreadyAcknowledged ? ['assistant'] : ['user', 'assistant']);
          expect(mocks.streamMessage).toHaveBeenCalledTimes(3);
          expect(mocks.ragSearch).toHaveBeenCalledTimes(3);
          expect(mocks.pageAssistModel.mock.calls.at(-1)![0]).toMatchObject({
            saveToDb: false,
            retryFailedTurn: true,
          });
          expect(mocks.streamMessage.mock.calls.at(-1)![1]).toMatchObject({ saveToDb: false });
          const saved = mocks.serverRows.get('chat-1')!;
          expect(saved.slice(0, priorRows.length)).toEqual(priorRows);
          expect(saved.slice(priorRows.length).map((row) => [row.role, row.content])).toEqual([
            ['user', 'Which entrance?'],
            ['assistant', 'Visitors use the east gate.'],
          ]);
          expect(saved.at(-1)?.metadata_extra).toMatchObject({
            workspace_rag_sources_v1: {
              origin: 'knowledge_qa',
              sources: [
                {
                  mediaId: 42,
                  title: 'Rowan report',
                  excerpt: 'Visitors enter through the east gate.',
                },
              ],
            },
          });
          expect(
            view.result.current.state.messages.find((row) => row.id === question.id)?.serverMessageId
          ).toBe(saved[priorRows.length].id);
          expect(view.result.current.state.messages.find((row) => row.id === priorMessage?.id)).toEqual(
            priorMessage
          );
          expect(useWorkspaceStore.getState().notes).toBe('Retained S04 report.');
        } finally {
          view.unmount();
          useWorkspaceStore.setState({ notes: originalNotes });
        }
      }
    );

    it.each(['account', 'workspace'] as const)(
      'S04 retires a held manual user acknowledgement after %s replacement',
      async (boundary) => {
        const actualModels = await vi.importActual<typeof import('@/models')>('@/models');
        mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel);
        mocks.realFormatter = true;
        mocks.ragSearch.mockResolvedValue({
          documents: [
            {
              content: 'Selene is the telescope.',
              metadata: { media_id: 42, title: 'Rowan', type: 'text' },
            },
          ],
        });
        mocks.streamMessage.mockImplementation(async function* () {
          yield 'The telescope is Selene.';
        });
        const held = deferred<void>();
        const add = mocks.addChatMessage.getMockImplementation()!;
        mocks.addChatMessage.mockImplementationOnce(async (...args) => {
          const ack = await add(...args);
          await held.promise;
          return ack;
        });
        const view = await mountSdkScene(
          { type: 'workspace', workspaceId: 'sdk-original-workspace' },
          true
        );
        act(() =>
          useStoreMessageOption.setState({
            ragMediaIds: [42],
            fileRetrievalEnabled: true,
            chatMode: 'rag',
          })
        );
        let pending: ReturnType<typeof view.send> | undefined;
        try {
          act(() => {
            pending = view.send();
          });
          await waitFor(() => expect(mocks.addChatMessage).toHaveBeenCalledOnce());
          act(() => {
            if (boundary === 'account') replaceAuthority('synthetic-b');
            else {
              useStoreMessageOption.getState().startNewChatDraft(false);
              useStoreMessageOption.setState({
                messages: [
                  {
                    id: 'replacement-user',
                    isBot: false,
                    name: 'You',
                    message: 'Keep replacement',
                    sources: [],
                  },
                ],
              });
            }
          });
          await act(async () => {
            held.resolve();
            await pending;
          });
          expect(mocks.addChatMessage).toHaveBeenCalledOnce();
          expect(mocks.serverRows.get('chat-1')!.map((row) => row.role)).toEqual(['user']);
          expect(view.result.current.state.messages).toEqual(
            boundary === 'account'
              ? []
              : [
                  {
                    id: 'replacement-user',
                    isBot: false,
                    name: 'You',
                    message: 'Keep replacement',
                    sources: [],
                  },
                ]
          );
        } finally {
          held.resolve();
          await pending;
          view.unmount();
        }
      }
    );

    it('S04 leaves healthy workspace regeneration on its existing server persistence policy', async () => {
      const actualModels = await vi.importActual<typeof import('@/models')>('@/models');
      mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel);
      mocks.realFormatter = true;
      mocks.ragSearch.mockResolvedValue({
        documents: [
          {
            content: 'Selene is the telescope.',
            metadata: { media_id: 42, title: 'Rowan', type: 'text' },
          },
        ],
      });
      mocks.streamMessage.mockImplementation(async function* () {
        yield 'The telescope is Selene.';
      });
      const view = await mountSdkScene(
        { type: 'workspace', workspaceId: 'sdk-original-workspace' },
        true
      );
      act(() =>
        useStoreMessageOption.setState({
          ragMediaIds: [42],
          fileRetrievalEnabled: true,
          chatMode: 'rag',
        })
      );
      try {
        await act(async () => {
          await view.send();
        });
        const saved = structuredClone(mocks.serverRows.get('chat-1')!);
        await act(async () => {
          await view.result.current.actions.regenerateLastMessage();
        });
        expect(mocks.streamMessage.mock.calls.map((call) => call[1].saveToDb)).toEqual([false, true]);
        expect(mocks.pageAssistModel.mock.calls.at(-1)![0]).toMatchObject({
          retryFailedTurn: false,
          regenerateFromMessageId: saved[1].id,
        });
        expect(mocks.addChatMessage).toHaveBeenCalledTimes(2);
        expect(mocks.serverRows.get('chat-1')).toEqual(saved);
      } finally {
        view.unmount();
      }
    });

    it("publishes both RAG assistant save receipts to the live workspace after successive turns", async () => {
      const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
      mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
      mocks.realFormatter = true
      mocks.realPersistence = true
      mocks.ragSearch.mockResolvedValue({ documents: [{
        content: "Visitors enter through the east gate.",
        metadata: { media_id: 42, title: "Rowan report", type: "text" }
      }] })
      mocks.streamMessage.mockImplementation(async function* () {
        yield "<think>Check the supplied source.</think>"
        yield "Visitors use the east gate [1]."
      })
      const view = await mountSdkScene({ type: "workspace", workspaceId: "sdk-original-workspace" }, true)
      act(() => useStoreMessageOption.setState({ ragMediaIds: [42], fileRetrievalEnabled: true, chatMode: "rag" }))
      try {
        for (let turn = 0; turn < 2; turn += 1) {
          await act(async () => { expect(await view.send()).toMatchObject({ status: "submitted" }) })
          const local = view.result.current.state.messages.at(-1)!
          const canonical = mocks.serverRows.get("chat-1")!.at(-1)!
          expect(mocks.rows.find(row => row.id === local.id)).toMatchObject({ serverMessageId: canonical.id })
          expect(local).toMatchObject({ serverMessageId: canonical.id })
        }
      } finally { view.unmount() }
    })

    it.each(["first", "prior-local", "duplicate-ack", "server-alias", "unknown-parent"])("S04 retains cited workspace source references through the actual SDK model and manual server save (%s)", async parentCase => {
      const actualModels =
        await vi.importActual<typeof import("@/models")>("@/models");
      mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel);
      mocks.realFormatter = true;
      mocks.ragSearch.mockResolvedValue({
        documents: [
          {
            content: "Selene is the telescope.",
            metadata: {
              media_id: 42,
              title: "Rowan field report",
              type: "text",
              secret_unknown: "must-not-persist",
            },
          },
        ],
      });
      mocks.streamMessage.mockImplementation(
        async function* (messages, options, onChunk) {
          if (options.saveToDb) {
            mocks.serverRows
              .get(options.conversationId)!
              .push(
                {
                  id: "native-source-user",
                  role: "user",
                  content: String(messages.at(-1)!.content),
                },
                {
                  id: "native-source-answer",
                  role: "assistant",
                  content: "The telescope is Selene.",
                },
              );
            onChunk({
              tldw_conversation_id: options.conversationId,
              tldw_user_message_id: "native-source-user",
              tldw_message_id: "native-source-answer",
            });
          }
          yield "The telescope is Selene.";
        },
      );
      const view = await mountSdkScene({
        type: "workspace",
        workspaceId: "sdk-original-workspace",
      }, parentCase !== "first");
      act(() =>
        useStoreMessageOption.setState({
          ragMediaIds: [42],
          fileRetrievalEnabled: true,
          chatMode: "rag",
        }),
      );
      try {
        let result: unknown;
        await act(async () => {
          result = await view.send();
        });
        expect(result, JSON.stringify(result)).toMatchObject({
          status: "submitted",
        });
        expect(mocks.streamMessage).toHaveBeenCalledOnce();
        expect(mocks.pageAssistModel.mock.calls[0][0]).toMatchObject({
          conversationId: "chat-1",
          saveToDb: false,
        });
        expect(mocks.streamMessage.mock.calls[0][1]).toMatchObject({
          saveToDb: false,
        });
        expect(mocks.addChatMessage).toHaveBeenCalledTimes(2);
        const saved = mocks.serverRows.get("chat-1")!;
        expect(saved.map((row) => [row.role, row.content])).toEqual([
          ["user", "SDK original question"],
          ["assistant", "The telescope is Selene."],
        ]);
        expect(saved.map(row => row.parent_message_id ?? null)).toEqual([null, saved[0].id]);
        expect(saved[1].metadata_extra).toMatchObject({
          workspace_rag_sources_v1: {
            origin: "knowledge_qa",
            sources: [
              {
                mediaId: 42,
                title: "Rowan field report",
                excerpt: "Selene is the telescope.",
              },
            ],
          },
        });
        expect(JSON.stringify(saved[1].metadata_extra)).not.toContain(
          "must-not-persist",
        );
        if (parentCase !== "first") {
          const state = useStoreMessageOption.getState();
          const prior = state.messages.find(row => row.isBot && row.serverMessageId === saved[1].id)!;
          expect(prior).toBeDefined();
          act(() => useStoreMessageOption.setState({
            ...(["duplicate-ack", "server-alias"].includes(parentCase) ? { messages: [...state.messages, { ...prior,
              id: parentCase === "server-alias" ? prior.serverMessageId! : "duplicate-local-parent",
              ...(parentCase === "server-alias" ? { serverMessageId: "different-server-parent" } : {}),
            }] } : {}),
            replyTarget: { id: parentCase === "unknown-parent" ? "missing-local-parent" : prior.id!,
              preview: "The telescope is Selene.", isBot: true },
          }));
          await act(async () => { await view.send(); });
          const rows = mocks.serverRows.get("chat-1")!;
          if (parentCase === "prior-local") {
            expect(rows).toHaveLength(4);
            expect(rows.slice(2).map(row => row.parent_message_id)).toEqual([saved[1].id, rows[2].id]);
          } else {
            expect(rows).toHaveLength(2);
            expect(mocks.addChatMessage).toHaveBeenCalledTimes(2);
          }
        }
      } finally {
        view.unmount();
      }
    });

    it.each(["current", "account retired", "workspace retired"] as const)(
      "S04 keeps a partial server save truthful when %s",
      async (boundary) => {
        const { getServerChatSaveStatus, resetServerChatSaveStatus } =
          await import("@/store/server-chat-save-status");
        resetServerChatSaveStatus();
        const actualModels =
          await vi.importActual<typeof import("@/models")>("@/models");
        mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel);
        mocks.realFormatter = true;
        mocks.ragSearch.mockResolvedValue({
          documents: [
            {
              content: "Selene is the telescope.",
              metadata: { media_id: 42, title: "Rowan", type: "text" },
            },
          ],
        });
        mocks.streamMessage.mockImplementation(async function* () {
          yield "The telescope is Selene.";
        });
        const held = deferred<void>();
        const client = {
          invalidateChatMessagesCache: vi.fn(),
        } as unknown as import("@/services/tldw/TldwApiClient").TldwApiClientCore;
        mocks.addChatMessage.mockImplementation((id, row, options) =>
          chatRagMethods.addChatMessage.call(client, id, row, options),
        );
        mocks.bgRequest.mockImplementation(async (request) => {
          if (request.body.role === "assistant") {
            await held.promise;
            throw new Error("Assistant save acknowledgement lost");
          }
          const row = { ...request.body, id: "confirmed-user", version: 1 };
          mocks.serverRows.get("chat-1")!.push(row);
          return row;
        });
        const view = await mountSdkScene({
          type: "workspace",
          workspaceId: "sdk-original-workspace",
        });
        act(() =>
          useStoreMessageOption.setState({
            ragMediaIds: [42],
            fileRetrievalEnabled: true,
            chatMode: "rag",
          }),
        );
        let pending!: ReturnType<typeof view.send>;
        try {
          act(() => {
            pending = view.send();
          });
          await waitFor(() => expect(mocks.bgRequest).toHaveBeenCalledTimes(2));
          expect(getServerChatSaveStatus("chat-1")).toBe("saving");
          expect(view.result.current.state.messages.find(row => !row.isBot)?.serverMessageId).toBe("confirmed-user")
          if (boundary === "account retired")
            act(() => replaceAuthority("synthetic-b"));
          if (boundary === "workspace retired")
            act(() => {
              useStoreMessageOption.getState().startNewChatDraft(false);
              useStoreMessageOption.setState({
                messages: [
                  {
                    id: "new-draft",
                    isBot: false,
                    name: "You",
                    message: "Keep replacement",
                    sources: [],
                  },
                ],
              });
            });
          await act(async () => {
            held.resolve();
            await pending;
          });
          expect(getServerChatSaveStatus("chat-1")).toBe("failed");
          expect(mocks.bgRequest).toHaveBeenCalledTimes(2);
          expect(mocks.streamMessage).toHaveBeenCalledOnce();
          expect(mocks.serverRows.get("chat-1")!.map((row) => row.role)).toEqual([
            "user",
          ]);
          if (boundary === "current") {
            expect(mocks.rows.find(row => row.role === "user")?.serverMessageId).toBe("confirmed-user")
            const answer = view.result.current.state.messages.find(
              (row) => row.isBot,
            )!;
            expect(answer.message).toBe("The telescope is Selene.");
            expect(answer.metadataExtra).toMatchObject({
              workspace_rag_sources_v1: { sources: [{ mediaId: 42 }] },
            });
            expect(answer.sources).toHaveLength(1);
          } else if (boundary === "workspace retired")
            expect(
              view.result.current.state.messages.map((row) => row.message),
            ).toEqual(["Keep replacement"]);
          else expect(view.result.current.state.messages).toEqual([]);
        } finally {
          held.resolve();
          await pending;
          view.unmount();
        }
      },
    );

    it.each([
      { type: "global" } as const,
      { type: "workspace", workspaceId: "sdk-original-workspace" } as const
    ])("keeps original scene through exact $type SDK create and actual mirror publication without granting H1 bind", async scope => {
      const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
      mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
      mocks.realFormatter = true
      // The actual model factory and ChatTldw reach the service stream boundary.
      // This declared wire double supplies server receipts; initialization and
      // physical transport dispatch are outside this fixture's boundary.
      mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
        const rows = mocks.serverRows.get(options.conversationId)!
        const question = messages.at(-1)!.content
        rows.push({ id: "sdk-wire-user", role: "user", content: question },
          { id: "sdk-wire-answer", role: "assistant", content: "SDK wire answer" })
        onChunk({ tldw_conversation_id: options.conversationId,
          tldw_user_message_id: "sdk-wire-user", tldw_message_id: "sdk-wire-answer" })
        yield "SDK wire answer"
      })
      const view = await mountSdkScene(scope)
      let result: unknown
      await act(async () => { result = await view.send() })
      expect(result, JSON.stringify(result)).toMatchObject({ status: "submitted" })
      expect(mocks.createChat).toHaveBeenCalledOnce()
      expect(mocks.createChat.mock.calls[0][1]).toMatchObject({ scope, requestScope: view.requestScope })
      expect(mocks.linkMirror).toHaveBeenCalledWith(expect.objectContaining({
        chatId: "chat-1", ownerKey: serverChatMirrorOwnerKey({ requestScope: view.requestScope })
      }))
      expect(mocks.pageAssistModel).toHaveBeenCalledOnce()
      expect(mocks.pageAssistModel.mock.calls[0][0]).toMatchObject({ conversationId: "chat-1" })
      expect(mocks.streamMessage).toHaveBeenCalledOnce()
      expect(mocks.streamMessage.mock.calls[0][1]).toMatchObject({ conversationId: "chat-1", saveToDb: true,
        requestScope: view.requestScope })
      expect(mocks.injectActor.mock.calls[0][1]).toMatchObject({ notes: "Frozen original SDK scene" })
      expect(mocks.serverRows.get("chat-1")?.[0].content).toContain("SDK original question")
      expect(mocks.getActorScene).toHaveBeenCalledOnce()
      expect(view.result.current.state.historyId).toBe("sdk-certified-mirror")
      expect(view.result.current.state.serverChatId).toBe("chat-1")
      expect(view.result.current.state.chatDraftAddress).toBe(view.originalAddress)
      expect(view.scene.scene.originalRecord).toBe(view.record)
      expect(copyScene).not.toHaveBeenCalled()
      expect(useActorStore.getState().applied).toBeNull()
    })

    it.each(["unchanged original", "same-ID reselection", "New then original reopen"] as const)(
      "consumes only the original SDK Reply intent after held completion: %s",
      async boundary => {
        const actualModels = await vi.importActual<typeof import("@/models")>("@/models")
        mocks.pageAssistModel.mockImplementation(actualModels.pageAssistModel)
        mocks.realFormatter = true
        mocks.withLoader = true
        const held = deferred<void>()
        let dispatched = 0
        mocks.streamMessage.mockImplementation(async function* (messages, options, onChunk) {
          const index = ++dispatched
          // Actual factory/ChatTldw dispatch reaches this declared service I/O
          // boundary; the proxy and physical provider are outside this fixture.
          options.onDispatch?.()
          const wire = options.preparedRequest?.messages ?? messages
          const question = wire.at(-1)!.content
          if (index === 2) await held.promise
          const rows = mocks.serverRows.get(options.conversationId)!
          rows.push({ id: `reply-wire-user-${index}`, role: "user", content: question },
            { id: `reply-wire-answer-${index}`, role: "assistant", content: `Reply answer ${index}` })
          onChunk({ tldw_conversation_id: options.conversationId,
            tldw_user_message_id: `reply-wire-user-${index}`,
            tldw_message_id: `reply-wire-answer-${index}` })
          yield `Reply answer ${index}`
        })
        const view = await mountSdkScene()
        let unmountLoader: (() => void) | undefined
        let pending: ReturnType<typeof view.send> | undefined
        try {
          await act(async () => { expect(await view.send()).toMatchObject({ status: "submitted" }) })
          const seeded = useStoreMessageOption.getState()
          expect(seeded).toMatchObject({ historyId: "sdk-certified-mirror", serverChatId: "chat-1" })
          expect(seeded.chatDraftAddress).toBe(view.originalAddress)
          const targetMessage = seeded.messages.find(row => row.serverMessageId === "reply-wire-answer-1")!
          expect(targetMessage?.message).toBe("Reply answer 1")
          const originalTarget = { id: targetMessage.id!, preview: targetMessage.message,
            name: targetMessage.name, isBot: true }
          act(() => useStoreMessageOption.getState().setReplyTarget(originalTarget))
          const originalReplySource = useStoreMessageOption.getState()
          const replyScene = await view.captureSdkScene()
          expect(replyScene.isCurrent()).toBe(true)
          expect(replyScene.scene.originalRecord).toBe(view.record)
          act(() => {
            pending = view.result.current.actions.onSubmit({
              message: "Held SDK reply question", image: "", actorSceneSend: replyScene
            })
          })
          await waitFor(() => expect(dispatched).toBe(2))
          const replyWire = mocks.streamMessage.mock.calls[1]
          expect(replyWire[1]).toMatchObject({ conversationId: "chat-1", saveToDb: true,
            requestScope: view.requestScope })
          expect(JSON.stringify(replyWire[1].preparedRequest?.messages ?? replyWire[0])).toContain("Held SDK reply question")
          expect(useStoreMessageOption.getState().replyTarget).toBe(originalTarget)
          expect(useStoreMessageOption.getState().messages.find(row => row.message === "Held SDK reply question")?.parentMessageId).toBe(originalTarget.id)
          let expectedTarget = originalTarget
          if (boundary === "same-ID reselection") {
            expectedTarget = { ...originalTarget }
            act(() => useStoreMessageOption.getState().setReplyTarget(expectedTarget))
            expect(expectedTarget).not.toBe(originalTarget)
            expect(expectedTarget).toEqual(originalTarget)
          }
          if (boundary === "New then original reopen") {
            act(() => {
              const current = useStoreMessageOption.getState()
              current.startNewChatDraft(false)
              current.clearReplyTarget()
              current.setHistoryId(null)
              current.setServerChatId(null)
              current.setMessages([])
              current.setHistory([])
              current.setStreaming(false)
              current.setIsProcessing(false)
              current.setServerChatMetaLoaded(false)
              current.setServerChatLoadState("idle")
            })
            expect(replyScene.isCurrent()).toBe(false)
            act(() => {
              const current = useStoreMessageOption.getState()
              // Reopen the original typed private source and its SDK-certified
              // cached metadata. IDs alone issue no H1 owner or bind receipt.
              expect(current.setChatDraftAddress(view.originalAddress)).toBe(true)
              current.setHistoryId(seeded.historyId, { preserveServerChatId: true })
              current.setServerChatId(seeded.serverChatId)
              current.setMessages(seeded.messages)
              current.setHistory(seeded.history)
            })
            const loader = renderHook(() => {
              const state = useStoreMessageOption()
              const mirror = useServerChatHistoryId({ serverChatId: state.serverChatId,
                historyId: state.historyId, setHistoryId: state.setHistoryId,
                temporaryChat: false, t: loaderTranslate })
              useServerChatLoader({ ensureServerChatHistoryId: mirror.ensureServerChatHistoryId,
                notification: loaderNotification, t: loaderTranslate })
            })
            unmountLoader = loader.unmount
            await waitFor(() => expect(useStoreMessageOption.getState().serverChatLoadState).toBe("loaded"))
            expect(mocks.listChatMessages).toHaveBeenCalledWith("chat-1", expect.any(Object),
              expect.objectContaining({ requestScope: view.requestScope }))
            const reopened = useStoreMessageOption.getState()
            expect(reopened.messages.find(row => row.serverMessageId === "reply-wire-answer-1")).toMatchObject({ id: originalTarget.id })
            expect(reopened.chatDraftAddress).toBe(view.originalAddress)
            expect(reopened.chatDraftRevision).toBeGreaterThan(originalReplySource.chatDraftRevision)
            expect(replyScene.isCurrent()).toBe(false)
            // Restoring a cached target can retain object identity; original
            // view ownership must still retire across New and source ABA.
            act(() => useStoreMessageOption.getState().setReplyTarget(originalTarget))
          }
          expect(useStoreMessageOption.getState().replyTarget).toBe(expectedTarget)
          await act(async () => { held.resolve(); expect(await pending).toMatchObject({ status: "submitted" }) })
          expect(mocks.streamMessage).toHaveBeenCalledTimes(2)
          expect(mocks.serverRows.get("chat-1")?.map(row => row.content)).toEqual([
            "SDK original question", "Reply answer 1", "Held SDK reply question", "Reply answer 2"
          ])
          if (boundary === "unchanged original") expect(useStoreMessageOption.getState().replyTarget).toBeNull()
          else expect(useStoreMessageOption.getState().replyTarget).toBe(expectedTarget)
          expect(copyScene).not.toHaveBeenCalled()
          expect(useActorStore.getState().applied).toBeNull()
        } finally {
          held.resolve()
          await pending
          unmountLoader?.()
          view.unmount()
        }
      }
    )

    it.each(["create", "mirror"] as const)("refuses the held SDK %s after actual New and preserves replacement work", async boundary => {
      const held = boundary === "create"
        ? { kind: "create" as const, ...deferred<{ id: string; title: string }>() }
        : { kind: "mirror" as const, ...deferred<string>() }
      if (held.kind === "create") mocks.createChat.mockReturnValueOnce(held.promise)
      else mocks.linkMirror.mockReturnValueOnce(held.promise)
      const view = await mountSdkScene()
      let pending!: ReturnType<typeof view.send>
      act(() => { pending = view.send() })
      await waitFor(() => expect(boundary === "create" ? mocks.createChat : mocks.linkMirror).toHaveBeenCalledOnce())
      let replacement: unknown
      await act(async () => {
        useStoreMessageOption.getState().startNewChatDraft(false)
        replacement = useStoreMessageOption.getState().chatDraftAddress
        useStoreMessageOption.setState({ historyId: null, serverChatId: null,
          messages: [{ id: "replacement-user", isBot: false, name: "You", message: "Keep replacement draft", sources: [] }],
          history: [{ role: "user", content: "Keep replacement draft" }] })
        if (held.kind === "create") held.resolve({ id: "late-sdk-chat", title: "Late title" })
        else held.resolve("late-sdk-mirror")
        expect(await pending).not.toMatchObject({ status: "submitted" })
      })
      expect(view.result.current.state.chatDraftAddress).toBe(replacement)
      expect(view.result.current.state.historyId).toBeNull()
      expect(view.result.current.state.serverChatId).toBeNull()
      expect(view.result.current.state.messages[0].message).toBe("Keep replacement draft")
      expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      if (boundary === "create") expect(mocks.linkMirror).not.toHaveBeenCalled()
    })

    it.each(["same-ID restore", "account ABA", "foreign IDs", "model", "tools"] as const)(
      "does not adopt the held SDK mirror after %s retires the original command", async boundary => {
        const held = deferred<string>()
        mocks.linkMirror.mockReturnValueOnce(held.promise)
        const view = await mountSdkScene()
        let pending!: ReturnType<typeof view.send>
        act(() => { pending = view.send() })
        await waitFor(() => expect(mocks.linkMirror).toHaveBeenCalledOnce())
        await act(async () => {
          if (boundary === "same-ID restore") usePlaygroundSessionStore.setState(state => ({ restoreRevision: state.restoreRevision + 1 }))
          if (boundary === "account ABA") { replaceAuthority("synthetic-b"); replaceAuthority("synthetic-a") }
          if (boundary === "foreign IDs") useStoreMessageOption.setState({ serverChatId: "replacement-chat", historyId: "replacement-history" })
          if (boundary === "model") useStoreMessageOption.getState().setSelectedModel("replacement-model")
          if (boundary === "tools") useStoreMessageOption.getState().setToolChoice("required")
          held.resolve("late-sdk-mirror")
          expect(await pending).not.toMatchObject({ status: "submitted" })
        })
        expect(mocks.pageAssistModel).not.toHaveBeenCalled()
        expect(view.result.current.state.historyId).not.toBe("late-sdk-mirror")
        if (boundary === "foreign IDs") expect(view.result.current.state).toMatchObject({ serverChatId: "replacement-chat", historyId: "replacement-history" })
        expect(copyScene).not.toHaveBeenCalled()
      }
    )

    it.each(["historyId", "serverChatId"] as const)("retires its SDK publication tail after synchronous New during %s", async field => {
      const view = await mountSdkScene()
      let replacement: unknown
      const unsubscribe = useStoreMessageOption.subscribe(state => {
        if (state[field] !== (field === "historyId" ? "sdk-certified-mirror" : "chat-1")) return
        unsubscribe()
        state.startNewChatDraft(false)
        replacement = useStoreMessageOption.getState().chatDraftAddress
        useStoreMessageOption.setState({ serverChatId: "replacement-chat", historyId: "replacement-history",
          serverChatTitle: "Keep replacement title", serverChatMetaLoaded: true,
          messages: [{ id: "replacement-user", isBot: false, name: "You", message: "Keep replacement draft", sources: [] }] })
      })
      try {
        await act(async () => { expect(await view.send()).not.toMatchObject({ status: "submitted" }) })
        expect(view.result.current.state.chatDraftAddress).toBe(replacement)
        expect(view.result.current.state).toMatchObject({ serverChatId: "replacement-chat", historyId: "replacement-history",
          serverChatTitle: "Keep replacement title", serverChatMetaLoaded: true })
        expect(view.result.current.state.messages[0].message).toBe("Keep replacement draft")
        expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      } finally { unsubscribe() }
    })

    it("refuses an expired original scene proof before any SDK create, mirror, or provider call", async () => {
      const view = await mountSdkScene()
      act(() => useStoreMessageOption.getState().startNewChatDraft(false))
      await act(async () => { expect(await view.send()).not.toMatchObject({ status: "submitted" }) })
      expect(mocks.createChat).not.toHaveBeenCalled()
      expect(mocks.linkMirror).not.toHaveBeenCalled()
      expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      expect(copyScene).not.toHaveBeenCalled()
    })
  })
  it.each(["pending", "failed"] as const)("B03 saved identity %s cannot dispatch as ordinary Chat", async boundary => {
    mocks.withLoader = true
    const metadata = deferred<ReturnType<typeof chatRagMethods.normalizeChatSummary>>()
    const greeting = { id: "b03-greeting", role: "assistant", content: "What would you like to ask?" }
    mocks.serverRows.set("b03-character", [greeting])
    mocks.getChat.mockImplementation(() => boundary === "failed" ? Promise.reject(new Error("Metadata temporarily unavailable")) : metadata.promise)
    useStoreMessageOption.setState({
      historyId: null, serverChatId: "b03-character", serverChatMetaLoaded: false,
      serverChatAssistantKind: null, serverChatAssistantId: null, serverChatCharacterId: null,
      messages: [{ id: greeting.id, serverMessageId: greeting.id, role: "assistant", isBot: true,
        name: "Archivist", message: greeting.content, sources: [] }],
      history: [{ role: "assistant", content: greeting.content }]
    })
    const view = renderWorkspace(false, true)
    try {
      await waitFor(() => expect(mocks.getChat).toHaveBeenCalledWith("b03-character", expect.anything()))
      await act(async () => { await view.result.current.actions.onSubmit({ message: "B03-RAW-742", image: "" }) })
      expect(mocks.pageAssistModel).not.toHaveBeenCalled()
      expect(mocks.streamMessage).not.toHaveBeenCalled()
      expect(mocks.addChatMessage).not.toHaveBeenCalled()
      expect(mocks.createChat).not.toHaveBeenCalled()
      expect(useStoreMessageOption.getState().serverChatId).toBe("b03-character")
    } finally {
      metadata.resolve(chatRagMethods.normalizeChatSummary({ id: "b03-character", character_id: 3, scope_type: "global" }))
      view.unmount()
    }
  })

})
