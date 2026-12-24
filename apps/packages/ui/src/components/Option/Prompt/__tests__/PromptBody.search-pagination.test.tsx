import React from "react"
import type { Prompt } from "@/db/dexie/types"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { notification } from "antd"
import { MemoryRouter, useLocation, useSearchParams } from "react-router-dom"
import { CLEAR_TASK_RECIPE } from "@/components/Common/PromptAssist/recipes/built-in-recipes"
import { buildChatSurfaceScopeKeyFromConfig } from "@/services/chat-surface-scope"
import {
  PromptBody,
  PROMPTS_COPILOT_HELP_STORAGE_KEY as COPILOT_HELP_STORAGE_KEY
} from "../index"

const state = vi.hoisted(() => ({
  realStudio: false,
  isOnline: true,
  privateMode: false,
  prompts: [] as any[],
  canonicalConnectionConfig: {
    serverUrl: "https://backend-a.test",
    authMode: "single-user",
    apiKey: "key-a"
  } as any,
  canonicalConnectionLoading: false
}))

const FILTER_PRESETS_STORAGE_KEY = "tldw-prompt-filter-presets-v1"
const FILTER_PRESET_HINT_DISMISSED_KEY =
  "tldw-prompt-hint-dismissed-filter-presets"
const FILTER_PRESET_HINT_SHOWN_KEY = "tldw-prompt-hint-shown-filter-presets"
const recipeOwner = {
  ownerId: `recipe-owner:sha256:${"a".repeat(64)}`,
  authorizationRevision: `recipe-authorization:sha256:${"a".repeat(64)}`
}
// These tests arrange an authenticated inventory and exercise the separate
// recipe-authority resolver. Account-switch integration uses the real hook.
vi.mock("@/hooks/usePromptLocalAuthority", () => ({
  usePromptLocalAuthority: () => ({ ownerId: recipeOwner.ownerId, ready: true, boundaryKey: "authenticated-inventory-fixture" })
}))

const inventoryFixture = (prompts: Prompt[]) => prompts.map(prompt =>
  prompt.serverId != null || prompt.studioPromptId != null || prompt.studioProjectId != null || prompt.serverLibraryId != null || prompt.serverLibraryUuid != null
    ? { ...prompt, ownerId: prompt.ownerId ?? recipeOwner.ownerId }
    : prompt
)

type PromptSyncMockResult = {
  success: boolean
  syncStatus?: string
  localId?: string
  error?: string
  failureKind?: string
}

const promptStudioStore = vi.hoisted(() => ({
  setActiveSubTab: vi.fn(),
  setSelectedProjectId: vi.fn(),
  setSelectedPromptId: vi.fn(),
  setExecutePlaygroundOpen: vi.fn()
}))

const mocks = vi.hoisted(() => ({
  getAllPrompts: vi.fn(),
  getAllCopilotPrompts: vi.fn(),
  setAllCopilotPrompts: vi.fn(async () => []),
  getDeletedPrompts: vi.fn(),
  searchPromptsServer: vi.fn(),
  exportPromptsServer: vi.fn(),
  listPromptCollectionsServer: vi.fn(),
  createPromptCollectionServer: vi.fn(),
  updatePromptCollectionServer: vi.fn(),
  exportPrompts: vi.fn(),
  importPromptsV2: vi.fn(),
  deletePromptById: vi.fn(),
  restorePrompt: vi.fn(async (_id?: string | number) => undefined),
  permanentlyDeletePrompt: vi.fn(async () => undefined),
  emptyTrash: vi.fn(async () => 0),
  fetchPromptCapabilities: vi.fn(),
  savePrompt: vi.fn(async (payload: any) => ({ id: "saved-id", ...payload })),
  shouldAutoSyncWorkspacePrompts: vi.fn(async () => false),
  autoSyncPrompt: vi.fn(
    async (_id?: string | number) =>
      ({ success: true, syncStatus: "synced" }) as {
        success: boolean
        syncStatus: string
        error?: string
        failureKind?: string
      }
  ),
  pushToStudio: vi.fn(async (): Promise<PromptSyncMockResult> => ({ success: true })),
  pullFromStudio: vi.fn(
    async (_id?: string | number) =>
      ({ success: true, localId: "local-1", syncStatus: "synced" }) as {
        success: boolean
        localId?: string
        syncStatus: string
        error?: string
      }
  ),
  getStudioPromptById: vi.fn(),
  getLlmProviders: vi.fn(),
  updatePrompt: vi.fn(async (_payload?: any) => "updated-id"),
  incrementPromptUsage: vi.fn(async () => ({
    usageCount: 1,
    lastUsedAt: Date.now()
  })),
  tldwInitialize: vi.fn(async () => undefined),
  createChatCompletion: vi.fn(),
  hasPromptStudio: vi.fn(),
  navigate: vi.fn(),
  setSelectedQuickPrompt: vi.fn(),
  setSelectedSystemPrompt: vi.fn(),
  setChatDraftPrompt: vi.fn(),
  resolveRecipePersistenceOwnerView: vi.fn()
}))

vi.mock("@/services/recipe-persistence-uncertainty", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/recipe-persistence-uncertainty")>()),
  resolveRecipePersistenceOwnerView: () =>
    mocks.resolveRecipePersistenceOwnerView()
}))

vi.mock("react-i18next", async () => {
  const { createInstance } = await import("i18next")
  const i18n = createInstance()
  await i18n.init({ lng: "en", resources: {}, interpolation: { escapeValue: false } })
  return { useTranslation: () => ({ t: i18n.t.bind(i18n) }) }
})

vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>(
    "react-router-dom"
  )
  return {
    ...actual,
    useNavigate: () => mocks.navigate
  }
})

vi.mock("antd", async () => {
  const actual = await vi.importActual<typeof import("antd")>("antd")
  return {
    ...actual,
    // Keep notification payload assertions without mounting auto-close timers.
    notification: {
      ...actual.notification,
      open: vi.fn(),
      success: vi.fn(),
      info: vi.fn(),
      warning: vi.fn(),
      error: vi.fn()
    },
    Skeleton: () => <div data-testid="prompts-loading-skeleton" />,
    Table: (props: any) => {
      const rows = Array.isArray(props?.dataSource) ? props.dataSource : []
      const currentPage = props?.pagination?.current || 1
      const pageSize = props?.pagination?.pageSize || 20
      const columns = Array.isArray(props?.columns) ? props.columns : []
      const selectedRowKeys = Array.isArray(props?.rowSelection?.selectedRowKeys)
        ? props.rowSelection.selectedRowKeys
        : []
      return (
        <div data-testid={props["data-testid"] || "mock-table"}>
          <div data-testid="table-row-count">{rows.length}</div>
          <div data-testid="table-total">{props?.pagination?.total ?? rows.length}</div>
          <div data-testid="table-selected-count">{selectedRowKeys.length}</div>
          {rows.map((row: any, index: number) => {
            const rowId = row?.id || row?.key || `row-${index}`
            const rowProps =
              typeof props?.onRow === "function" ? props.onRow(row, index) || {} : {}
            return (
              <div
                key={rowId}
                {...rowProps}
                data-testid={rowProps?.["data-testid"] || `table-row-${rowId}`}
              >
                <div data-testid="table-row-name">{row?.name || row?.title || row?.key}</div>
                {columns.map((column: any, columnIndex: number) => {
                  const columnKey = column?.key || column?.dataIndex || columnIndex
                  const value = column?.dataIndex ? row?.[column.dataIndex] : undefined
                  if (typeof column?.render === "function") {
                    return (
                      <div key={`col-${columnKey}`} data-testid={`table-cell-${columnKey}`}>
                        {column.render(value, row, index)}
                      </div>
                    )
                  }
                  return (
                    <div key={`col-${columnKey}`} data-testid={`table-cell-${columnKey}`}>
                      {value}
                    </div>
                  )
                })}
              </div>
            )
          })}
          <button
            type="button"
            data-testid="table-next-page"
            onClick={() =>
              props?.onChange?.({
                current: currentPage + 1,
                pageSize
              })
            }
          >
            next page
          </button>
          <button
            type="button"
            data-testid="table-select-all"
            onClick={() =>
              props?.rowSelection?.onChange?.(rows.map((row: any) => row.id))
            }
          >
            select all
          </button>
          <button
            type="button"
            data-testid="table-sort-title-asc"
            onClick={() =>
              props?.onChange?.(
                { current: currentPage, pageSize },
                {},
                { columnKey: "title", order: "ascend" }
              )
            }
          >
            sort title asc
          </button>
          <button
            type="button"
            data-testid="table-sort-title-desc"
            onClick={() =>
              props?.onChange?.(
                { current: currentPage, pageSize },
                {},
                { columnKey: "title", order: "descend" }
              )
            }
          >
            sort title desc
          </button>
          <button
            type="button"
            data-testid="table-sort-modified-desc"
            onClick={() =>
              props?.onChange?.(
                { current: currentPage, pageSize },
                {},
                { columnKey: "modifiedAt", order: "descend" }
              )
            }
          >
            sort modified desc
          </button>
        </div>
      )
    }
  }
})

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => state.isOnline
}))

vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    config: state.canonicalConnectionConfig,
    loading: state.canonicalConnectionLoading
  })
}))

vi.mock("@/utils/is-private-mode", () => ({
  get isFireFoxPrivateMode() {
    return state.privateMode
  },
  get isFireFox() {
    return state.privateMode
  }
}))

vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => ({
    setSelectedQuickPrompt: mocks.setSelectedQuickPrompt,
    setSelectedSystemPrompt: mocks.setSelectedSystemPrompt
  })
}))

vi.mock("@/store/model", () => ({
  useStoreChatModelSettings: (
    selector: (state: {
      setChatDraftPrompt: typeof mocks.setChatDraftPrompt
    }) => unknown
  ) => selector({ setChatDraftPrompt: mocks.setChatDraftPrompt })
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => vi.fn(async () => true)
}))

vi.mock("@/services/application", () => ({
  getAllCopilotPrompts: (...args: unknown[]) =>
    (mocks.getAllCopilotPrompts as (...args: unknown[]) => unknown)(...args),
  upsertCopilotPrompts: (...args: unknown[]) =>
    (mocks.setAllCopilotPrompts as (...args: unknown[]) => unknown)(...args)
}))

vi.mock("@/services/prompts-api", () => ({
  fetchPromptCapabilities: (...args: unknown[]) =>
    (mocks.fetchPromptCapabilities as (...args: unknown[]) => unknown)(...args),
  exportPromptsServer: (...args: unknown[]) =>
    (mocks.exportPromptsServer as (...args: unknown[]) => unknown)(...args),
  searchPromptsServer: (...args: unknown[]) =>
    (mocks.searchPromptsServer as (...args: unknown[]) => unknown)(...args),
  listPromptCollectionsServer: (...args: unknown[]) =>
    (mocks.listPromptCollectionsServer as (...args: unknown[]) => unknown)(...args),
  createPromptCollectionServer: (...args: unknown[]) =>
    (mocks.createPromptCollectionServer as (...args: unknown[]) => unknown)(...args),
  updatePromptCollectionServer: (...args: unknown[]) =>
    (mocks.updatePromptCollectionServer as (...args: unknown[]) => unknown)(...args)
}))

vi.mock("@/services/prompt-studio", () => ({
  getPromptStudioStatus: async () => ({ data: { data: {} } }),
  listProjects: async () => ({ data: { data: [{ id: 77, name: "Owned Studio project" }] } }),
  listPrompts: async () => ({ data: { data: [{ id: 501, project_id: 77, name: "Owned Studio prompt", version_number: 1 }] } }),
  hasPromptStudio: (...args: unknown[]) =>
    (mocks.hasPromptStudio as (...args: unknown[]) => unknown)(...args),
  getPrompt: (...args: unknown[]) =>
    (mocks.getStudioPromptById as (...args: unknown[]) => unknown)(...args),
  getLlmProviders: (...args: unknown[]) =>
    (mocks.getLlmProviders as (...args: unknown[]) => unknown)(...args)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getConfig: async () => null,
    initialize: (...args: unknown[]) =>
      (mocks.tldwInitialize as (...args: unknown[]) => unknown)(...args),
    createChatCompletion: (...args: unknown[]) =>
      (mocks.createChatCompletion as (...args: unknown[]) => unknown)(...args)
  }
}))

vi.mock("@/store/prompt-studio", async importOriginal => {
  const actual = await importOriginal<typeof import("@/store/prompt-studio")>()
  return {
    ...actual,
    usePromptStudioStore: (selector: (store: ReturnType<typeof actual.usePromptStudioStore.getState> | typeof promptStudioStore) => unknown) =>
      state.realStudio ? actual.usePromptStudioStore(selector) : selector(promptStudioStore)
  }
})

vi.mock("@/services/prompt-sync", () => ({
  autoSyncPrompt: (...args: unknown[]) =>
    (mocks.autoSyncPrompt as (...args: unknown[]) => unknown)(...args),
  pushToStudio: (...args: unknown[]) =>
    (mocks.pushToStudio as (...args: unknown[]) => unknown)(...args),
  pullFromStudio: (...args: unknown[]) =>
    (mocks.pullFromStudio as (...args: unknown[]) => unknown)(...args),
  shouldAutoSyncWorkspacePrompts: (...args: unknown[]) =>
    (mocks.shouldAutoSyncWorkspacePrompts as (...args: unknown[]) => unknown)(
      ...args
    ),
  unlinkPrompt: vi.fn(async () => ({ success: true })),
  getConflictInfo: vi.fn(async () => null),
  resolveConflict: vi.fn(async () => ({ success: true })),
  getAllPromptsWithSyncStatus: vi.fn(async () => [])
}))

vi.mock("@/db/dexie/helpers", () => ({
  autoCleanupTrash: vi.fn(async () => 0),
  deletePromptById: (...args: unknown[]) =>
    (mocks.deletePromptById as (...args: unknown[]) => unknown)(...args),
  getAllPrompts: async (...args: unknown[]) =>
    inventoryFixture(await (mocks.getAllPrompts as (...args: unknown[]) => Promise<Prompt[]>)(...args)),
  getSharedLocalPrompts: async () => (await mocks.getAllPrompts()).filter((prompt: Prompt) => prompt.ownerId == null && !prompt.serverId && !prompt.studioProjectId && !prompt.studioPromptId && !prompt.serverLibraryId && !prompt.serverLibraryUuid),
  savePrompt: (...args: unknown[]) =>
    (mocks.savePrompt as (...args: unknown[]) => unknown)(...args),
  updatePrompt: (...args: unknown[]) =>
    (mocks.updatePrompt as (...args: unknown[]) => unknown)(...args),
  incrementPromptUsage: (...args: unknown[]) =>
    (mocks.incrementPromptUsage as (...args: unknown[]) => unknown)(...args),
  exportPrompts: (...args: unknown[]) =>
    (mocks.exportPrompts as (...args: unknown[]) => unknown)(...args),
  importPromptsV2: (...args: unknown[]) =>
    (mocks.importPromptsV2 as (...args: unknown[]) => unknown)(...args),
  getDeletedPrompts: (...args: unknown[]) =>
    (mocks.getDeletedPrompts as (...args: unknown[]) => unknown)(...args),
  restorePrompt: (...args: unknown[]) =>
    (mocks.restorePrompt as (...args: unknown[]) => unknown)(...args),
  permanentlyDeletePrompt: (...args: unknown[]) =>
    (mocks.permanentlyDeletePrompt as (...args: unknown[]) => unknown)(...args),
  emptyTrash: (...args: unknown[]) =>
    (mocks.emptyTrash as (...args: unknown[]) => unknown)(...args)
}))

vi.mock("../PromptDrawer", () => ({
  PromptDrawer: (props: any) =>
    props.open ? (
      <div data-testid="mock-prompt-drawer">
        {props?.initialValues?.name || props?.initialValues?.id || "open"}
      </div>
    ) : null
}))

vi.mock("../PromptActionsMenu", () => ({
  PromptActionsMenu: (props: any) => (
    <div data-testid="mock-prompt-actions-menu">
      <button
        type="button"
        data-testid={`${props?.isRecipe ? "mock-open-recipe" : "mock-use-in-chat"}-${props?.promptId || "unknown"}`}
        onClick={() => props?.onUseInChat?.()}
      >
        {props?.isRecipe ? "open recipe editor" : "use in chat"}
      </button>
      {props?.onQuickTest && (
        <button
          type="button"
          data-testid={`mock-quick-test-${props?.promptId || "unknown"}`}
          onClick={() => props.onQuickTest()}
        >
          quick test
        </button>
      )}
      <button
        type="button"
        data-testid={`mock-duplicate-${props?.promptId || "unknown"}`}
        onClick={() => props?.onDuplicate?.()}
      >
        duplicate
      </button>
      <button
        type="button"
        data-testid={`mock-share-link-${props?.promptId || "unknown"}`}
        onClick={() => props?.onShareLink?.()}
      >
        share link
      </button>
      <button
        type="button"
        data-testid={`mock-view-history-${props?.promptId || "unknown"}`}
        onClick={() => props?.onViewHistory?.()}
      >
        view history
      </button>
      {props?.onRetrySync && (
        <button
          type="button"
          data-testid={`mock-retry-sync-${props?.promptId || "unknown"}`}
          onClick={() => props.onRetrySync()}
        >
          retry sync
        </button>
      )}
    </div>
  )
}))

vi.mock("../SyncStatusBadge", () => ({
  SyncStatusBadge: (props: any) => (
    <span data-testid="mock-sync-status-badge">
      {props?.onRetry && (
        <button
          type="button"
          data-testid="mock-sync-status-retry"
          onClick={() => props.onRetry()}
        >
          retry status
        </button>
      )}
    </span>
  )
}))

vi.mock("../ConflictResolutionModal", () => ({
  ConflictResolutionModal: () => null
}))

vi.mock("../ProjectSelector", () => ({
  ProjectSelector: () => null
}))

vi.mock("../Studio/StudioTabContainer", async importOriginal => {
  const actual = await importOriginal<typeof import("../Studio/StudioTabContainer")>()
  return { StudioTabContainer: () => state.realStudio ? <actual.StudioTabContainer /> : <div data-testid="mock-studio-tab-container" /> }
})
vi.mock("../Studio/Prompts/PromptEditorDrawer", () => ({ PromptEditorDrawer: () => null }))
vi.mock("@/services/prompt-studio-settings", () => ({
  getPromptStudioDefaults: async () => ({ defaultProjectId: null, autoSyncWorkspacePrompts: false }),
  getPromptStudioDefaultsForOwner: async () => ({ defaultProjectId: null, autoSyncWorkspacePrompts: false }),
  setPromptStudioDefaults: vi.fn()
}))

vi.mock("../Studio/Prompts/VersionHistoryDrawer", () => ({
  VersionHistoryDrawer: (props: any) =>
    props.open ? (
      <div data-testid="mock-version-history-drawer">
        {String(props.promptId ?? "no-prompt")}
      </div>
    ) : null
}))

const LocationProbe = () => {
  const location = useLocation()
  return <div data-testid="prompt-location-search">{location.search}</div>
}

const renderPromptBody = (
  initialEntries: string[] = ["/prompts"],
  extraChildren?: React.ReactNode
) => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        gcTime: 0
      }
    }
  })

  const tree = () => (
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={initialEntries}>
        {extraChildren}
        <LocationProbe />
        <PromptBody />
      </MemoryRouter>
    </QueryClientProvider>
  )
  const rendered = render(tree())
  return {
    ...rendered,
    queryClient,
    rerenderPromptBody: () => rendered.rerender(tree())
  }
}

const savedRecipeRecord = (overrides: Partial<Prompt> = {}): Prompt => ({
  id: "recipe-system",
  name: "Clear task recipe",
  title: "Clear task recipe",
  promptFormat: "structured",
  promptSchemaVersion: 2,
  structuredPromptDefinition: structuredClone(CLEAR_TASK_RECIPE.definition),
  content: "compiled recipe sentinel",
  system_prompt: "compiled recipe sentinel",
  user_prompt: "",
  is_system: true,
  createdAt: 120,
  keywords: ["recipe"],
  ...overrides
})

describe("PromptBody inventory search and pagination", () => {
  const setViewportWidth = (width: number) => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      writable: true,
      value: width
    })
    window.dispatchEvent(new Event("resize"))
  }

  const getVisibleRowNames = () =>
    screen
      .getAllByTestId("table-row-name")
      .map((node) => node.textContent?.trim() || "")

  it("renders tab-selected routes without crashing during initial URL sync", () => {
    renderPromptBody(["/prompts?tab=trash"])

    expect(screen.getByTestId("prompt-location-search")).toHaveTextContent("?tab=trash")
  })

  it("opens the home library from the desktop workspace navigation", async () => {
    state.isOnline = false
    setViewportWidth(1300)
    renderPromptBody()
    fireEvent.click(screen.getByTestId("sidebar-ws-home"))
    await waitFor(() => expect(screen.getByTestId("prompt-location-search")).toHaveTextContent("?tab=home"))
    expect(screen.getByText(/Connect to your server and sign in/)).toBeInTheDocument()
  })

  it.each(["studio", "copilot", "home"])(
    "preserves the requested %s tab while connection verification is pending",
    async (tab) => {
      state.isOnline = false
      const { rerenderPromptBody } = renderPromptBody([`/prompts?tab=${tab}`])
      expect(screen.getByTestId("prompt-location-search")).toHaveTextContent(`?tab=${tab}`)
      state.isOnline = true
      rerenderPromptBody()
      await waitFor(() =>
        expect(screen.getByTestId("prompt-location-search")).toHaveTextContent(`?tab=${tab}`)
      )
    }
  )

  it("keeps the selected remote tab across a temporary connection loss", async () => {
    const { rerenderPromptBody } = renderPromptBody(["/prompts?tab=studio"])
    state.isOnline = false
    rerenderPromptBody()
    expect(screen.getByTestId("prompt-location-search")).toHaveTextContent("?tab=studio")
    state.isOnline = true
    rerenderPromptBody()
    await waitFor(() =>
      expect(screen.getByTestId("prompt-location-search")).toHaveTextContent("?tab=studio")
    )
  })

  beforeEach(() => {
    vi.clearAllMocks()
    window.sessionStorage.clear()
    window.localStorage.clear()
    mocks.navigate.mockReset()
    mocks.setSelectedQuickPrompt.mockReset()
    mocks.setSelectedSystemPrompt.mockReset()
    mocks.setChatDraftPrompt.mockReset()
    state.realStudio = false
    state.privateMode = false
    state.isOnline = true
    state.canonicalConnectionConfig = {
      serverUrl: "https://backend-a.test",
      authMode: "single-user",
      apiKey: "key-a"
    }
    state.canonicalConnectionLoading = false
    mocks.resolveRecipePersistenceOwnerView.mockResolvedValue(recipeOwner)
    mocks.shouldAutoSyncWorkspacePrompts.mockResolvedValue(false)
    mocks.fetchPromptCapabilities.mockResolvedValue({
      availability: "available",
      prompt_improvement_v1: { supported: true, limits: null },
      single_text_recipe_v2: { supported: true }
    })
    mocks.savePrompt.mockImplementation(async (payload: any) => ({
      id: "saved-id",
      ...payload
    }))
    mocks.autoSyncPrompt.mockResolvedValue({
      success: true,
      syncStatus: "synced"
    })
    mocks.updatePrompt.mockResolvedValue("updated-id")
    setViewportWidth(1280)
    state.prompts = [
      {
        id: "local-1",
        name: "Alpha One",
        title: "Alpha One",
        content: "alpha content",
        is_system: false,
        createdAt: 100,
        serverId: 101,
        keywords: ["alpha"]
      },
      {
        id: "local-2",
        name: "Alpha Two",
        title: "Alpha Two",
        content: "alpha content two",
        is_system: false,
        createdAt: 90,
        serverId: 102,
        keywords: ["alpha"]
      },
      {
        id: "local-3",
        name: "Alpha Three",
        title: "Alpha Three",
        content: "alpha content three",
        is_system: false,
        createdAt: 80,
        serverId: 103,
        keywords: ["alpha"]
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.getDeletedPrompts.mockResolvedValue([])
    mocks.getAllCopilotPrompts.mockResolvedValue([])
    mocks.hasPromptStudio.mockResolvedValue(false)
    mocks.pullFromStudio.mockResolvedValue({
      success: true,
      localId: "local-1",
      syncStatus: "synced"
    })
    mocks.getStudioPromptById.mockResolvedValue({
      data: {
        data: {
          id: 101,
          project_id: 10
        }
      }
    })
    mocks.getLlmProviders.mockResolvedValue({
      providers: [
        {
          name: "openai",
          display_name: "OpenAI",
          default_model: "gpt-4o-mini",
          models: ["gpt-4o-mini"]
        }
      ],
      default_provider: "openai"
    })
    mocks.createChatCompletion.mockResolvedValue(
      new Response(
        JSON.stringify({
          choices: [{ message: { content: "Quick test output" } }]
        })
      )
    )
    mocks.exportPrompts.mockResolvedValue([])
    mocks.incrementPromptUsage.mockResolvedValue({
      usageCount: 1,
      lastUsedAt: Date.now()
    })
    mocks.listPromptCollectionsServer.mockResolvedValue([])
    mocks.createPromptCollectionServer.mockResolvedValue({ collection_id: 1 })
    mocks.updatePromptCollectionServer.mockImplementation(async (_id: number, payload: any) => ({
      collection_id: 1,
      name: "Collection",
      description: null,
      prompt_ids: payload?.prompt_ids || []
    }))
    mocks.importPromptsV2.mockResolvedValue({
      imported: 0,
      skipped: 0,
      failed: 0
    })
    mocks.deletePromptById.mockResolvedValue(undefined)
    mocks.searchPromptsServer.mockImplementation(async (params: any) => {
      if (params.page === 2) {
        return {
          items: [{ id: 103, uuid: "s-103", name: "Alpha Three" }],
          total_matches: 3,
          page: 2,
          per_page: 20
        }
      }
      return {
        items: [
          { id: 101, uuid: "s-101", name: "Alpha One" },
          { id: 102, uuid: "s-102", name: "Alpha Two" }
        ],
        total_matches: 3,
        page: 1,
        per_page: 20
      }
    })
  })

  afterEach(async () => {
    await waitFor(() =>
      expect(document.querySelector(".ant-notification-notice")).toBeNull()
    )
    setViewportWidth(1280)
    vi.clearAllMocks()
    vi.restoreAllMocks()
  })

  it("exposes the screen-reader status live region", async () => {
    renderPromptBody()

    const announcer = await screen.findByRole("status")
    expect(announcer).toHaveAttribute("id", "prompts-status-announcer")
    expect(announcer).toHaveAttribute("aria-live", "polite")
    expect(announcer).toHaveAttribute("aria-atomic", "true")
  })

  it("preserves favorite toggle semantics and keyboard row activation for inspector", async () => {
    renderPromptBody()

    const favoriteButton = await screen.findByTestId("prompt-favorite-local-1")
    expect(favoriteButton).toHaveAttribute("aria-pressed", "false")

    const firstRow = screen.getByTestId("prompt-row-local-1")
    expect(firstRow).toHaveAttribute("tabindex", "0")
    fireEvent.keyDown(firstRow, { key: "Enter", code: "Enter" })

    await waitFor(() => {
      expect(
        screen.getByTestId("prompts-inspector-panel-scaffold")
      ).toBeInTheDocument()
    })
    expect(screen.queryByTestId("mock-prompt-drawer")).not.toBeInTheDocument()
  })

  it("uses full-width responsive controls and defaults to gallery on compact viewports", async () => {
    setViewportWidth(480)
    renderPromptBody()

    const searchInput = await screen.findByTestId("prompts-search")
    const searchWrapper = searchInput.closest(".ant-input-affix-wrapper")
    expect(searchWrapper).not.toBeNull()
    expect((searchWrapper as HTMLElement).style.width).toBe("100%")

    // ADR-147: compact viewports default to Gallery + Filters drawer trigger
    expect(await screen.findByTestId("prompts-gallery-view")).toBeInTheDocument()
    expect(screen.getByTestId("prompts-filters-drawer-trigger")).toBeInTheDocument()
  })

  it("shows mobile overflow affordance and collapses lower-priority columns when table view is selected", async () => {
    setViewportWidth(480)
    window.localStorage.setItem("tldw-prompts-view-mode-v1", "table")
    renderPromptBody()

    await screen.findByTestId("prompts-table")
    expect(
      screen.getByTestId("prompts-table-overflow-indicator")
    ).toBeInTheDocument()
    expect(screen.queryByTestId("table-cell-keywords")).not.toBeInTheDocument()
    expect(screen.queryByTestId("table-cell-type")).not.toBeInTheDocument()
    expect(screen.queryByTestId("table-cell-modifiedAt")).not.toBeInTheDocument()
    expect(screen.queryByTestId("table-cell-syncStatus")).not.toBeInTheDocument()
  })

  it("applies touch-friendly bulk action target sizes on compact viewports", async () => {
    setViewportWidth(480)
    window.localStorage.setItem("tldw-prompts-view-mode-v1", "table")
    renderPromptBody()

    await screen.findByTestId("prompts-table")
    fireEvent.click(screen.getByTestId("table-select-all"))

    const bulkExportButton = await screen.findByTestId("prompts-bulk-export")
    expect(bulkExportButton.className).toContain("min-h-[44px]")
  })

  it.each(["Pirate", "ARRR", "water wet"])(
    "searches hydrated synced Studio inventory for %s while the unrelated library is empty",
    async (query) => {
      state.prompts = [{
        id: "123e4567-e89b-12d3-a456-426614174001",
        title: "uat-C01-Pirate",
        name: "uat-C01-Pirate",
        content: "You are a pirate. Say ARRR.",
        system_prompt: "You are a pirate. Say ARRR.",
        user_prompt: "Explain why water wet in one sentence.",
        is_system: true,
        createdAt: 100,
        serverId: 1,
        studioPromptId: 1,
        studioProjectId: 1,
        syncStatus: "synced"
      }]
      mocks.getAllPrompts.mockResolvedValue(state.prompts)
      mocks.searchPromptsServer.mockResolvedValue({
        items: [], total_matches: 0, page: 1, per_page: 20
      })
      renderPromptBody()
      fireEvent.change(await screen.findByRole("textbox", { name: "Search prompts..." }), {
        target: { value: query }
      })
      await new Promise((resolve) => setTimeout(resolve, 350))
      await waitFor(() => expect(getVisibleRowNames()).toEqual(["uat-C01-Pirate"]))
      expect(screen.getByTestId("table-total")).toHaveTextContent("1")
      expect(mocks.searchPromptsServer).not.toHaveBeenCalled()
    }
  )

  it("does not match a Studio row through a colliding unrelated library numeric ID", async () => {
    state.prompts = [{
      id: "123e4567-e89b-12d3-a456-426614174001",
      title: "Pirate", name: "Pirate", content: "ARRR", is_system: true,
      createdAt: 100, serverId: 1, studioPromptId: 1, syncStatus: "synced"
    }]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.searchPromptsServer.mockResolvedValue({
      items: [{ id: 1, uuid: "unrelated-library-uuid", name: "NOT_PRESENT_714" }],
      total_matches: 1, page: 1, per_page: 20
    })
    renderPromptBody()
    const search = await screen.findByRole("textbox", { name: "Search prompts..." })
    fireEvent.change(search, { target: { value: "NOT_PRESENT_714" } })
    await new Promise((resolve) => setTimeout(resolve, 350))
    await waitFor(() => expect(screen.getByTestId("table-row-count")).toHaveTextContent("0"))
    expect(screen.getByTestId("table-total")).toHaveTextContent("0")
    fireEvent.change(search, { target: { value: "" } })
    await new Promise((resolve) => setTimeout(resolve, 350))
    await waitFor(() => expect(getVisibleRowNames()).toEqual(["Pirate"]))
  })

  it("debounces online inventory search and paginates every matching local row", async () => {
    state.prompts = Array.from({ length: 23 }, (_, index) => ({
      id: `alpha-uuid-${index + 1}`,
      name: `Alpha ${index + 1}`, title: `Alpha ${index + 1}`,
      content: "alpha content", is_system: false, createdAt: 100 - index,
      serverId: index + 1, syncStatus: "synced",
      ...(index === 0 ? { serverLibraryId: 1, serverLibraryUuid: "imported-library-uuid" } : {})
    }))
    state.prompts.push({ id: "beta-uuid", title: "Beta", name: "Beta", content: "beta", is_system: false, createdAt: 1 })
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    renderPromptBody()

    const search = await screen.findByRole("textbox", {
      name: "Search prompts..."
    })

    fireEvent.change(search, { target: { value: "alpha" } })

    await new Promise((resolve) => setTimeout(resolve, 150))
    expect(mocks.searchPromptsServer).not.toHaveBeenCalled()
    expect(screen.getByTestId("table-total")).toHaveTextContent("24")

    await new Promise((resolve) => setTimeout(resolve, 220))

    await waitFor(() => expect(screen.getByTestId("table-total")).toHaveTextContent("23"))
    expect(screen.getByTestId("table-row-count")).toHaveTextContent("20")
    const firstPage = getVisibleRowNames()

    fireEvent.click(screen.getByTestId("table-next-page"))

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })
    expect(new Set([...firstPage, ...getVisibleRowNames()]).size).toBe(23)
    expect(mocks.searchPromptsServer).not.toHaveBeenCalled()
  })

  it("searches ordinary and local-only, pending, and synced recipe inventory without duplicates", async () => {
    state.prompts = [
      savedRecipeRecord({
        id: "recipe-synced",
        name: "Synced title-only recipe",
        title: "Synced title-only recipe",
        serverId: 201,
        syncStatus: "synced",
        content: "pending-content synced"
      }),
      savedRecipeRecord({
        id: "recipe-local-only",
        name: "Local title-only recipe",
        title: "Local title-only recipe",
        serverId: null,
        syncStatus: "local"
      }),
      savedRecipeRecord({
        id: "recipe-pending",
        name: "Pending recipe",
        title: "Pending recipe",
        serverId: null,
        syncStatus: "pending",
        content: "pending-content only"
      }),
      {
        id: "ordinary-local-only",
        name: "Ordinary title-only prompt",
        title: "Ordinary title-only prompt",
        content: "pending-content ordinary",
        is_system: false,
        syncStatus: "local"
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.searchPromptsServer.mockImplementation(async (params: any) => ({
      items: [{ id: 201, uuid: "s-201", name: `Synced ${params.searchQuery}` }],
      total_matches: 1,
      page: 1,
      per_page: 20
    }))

    renderPromptBody()
    const search = await screen.findByRole("textbox", {
      name: "Search prompts..."
    })
    fireEvent.change(search, { target: { value: "title-only" } })
    await new Promise((resolve) => setTimeout(resolve, 320))
    await waitFor(() =>
      expect(getVisibleRowNames()).toEqual([
        "Synced title-only recipe",
        "Local title-only recipe",
        "Ordinary title-only prompt"
      ])
    )

    fireEvent.change(search, { target: { value: "pending-content" } })
    await new Promise((resolve) => setTimeout(resolve, 320))
    await waitFor(() =>
      expect(getVisibleRowNames()).toEqual([
        "Synced title-only recipe",
        "Pending recipe",
        "Ordinary title-only prompt"
      ])
    )
  })

  it("paginates the complete mixed ordinary and recipe inventory", async () => {
    const ordinarySynced = Array.from({ length: 20 }, (_, index) => ({
      id: `ordinary-synced-${index + 1}`,
      name: `Mixed overlay match ${String(index + 1).padStart(2, "0")}`,
      title: `Mixed overlay match ${String(index + 1).padStart(2, "0")}`,
      content: "ordinary synced result",
      is_system: false,
      serverId: 301 + index,
      syncStatus: "synced",
      createdAt: 1_000 - index
    }))
    const syncedRecipe = savedRecipeRecord({
      id: "recipe-overlay-synced",
      name: "Mixed overlay match synced recipe",
      title: "Mixed overlay match synced recipe",
      serverId: 321,
      syncStatus: "synced",
      createdAt: 980
    })
    const localOnly = savedRecipeRecord({
      id: "recipe-overlay-local",
      name: "Mixed overlay match local only",
      title: "Mixed overlay match local only",
      serverId: null,
      syncStatus: "local",
      createdAt: 2
    })
    const pending = savedRecipeRecord({
      id: "recipe-overlay-pending",
      name: "Mixed overlay match pending edit",
      title: "Mixed overlay match pending edit",
      serverId: 399,
      syncStatus: "pending",
      createdAt: 1
    })
    const syncedRecords = [...ordinarySynced, syncedRecipe]
    state.prompts = [...syncedRecords, localOnly, pending]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.searchPromptsServer.mockImplementation(async (params: any) => ({
      items:
        params.page === 1
          ? syncedRecords.slice(0, 20).map((prompt) => ({
              id: prompt.serverId,
              uuid: `server-${prompt.serverId}`,
              name: prompt.name
            }))
          : syncedRecords.slice(20).map((prompt) => ({
              id: prompt.serverId,
              uuid: `server-${prompt.serverId}`,
              name: prompt.name
            })),
      total_matches: 21,
      page: params.page,
      per_page: 20
    }))

    renderPromptBody()
    fireEvent.change(
      await screen.findByRole("textbox", { name: "Search prompts..." }),
      { target: { value: "mixed overlay match" } }
    )
    await new Promise((resolve) => setTimeout(resolve, 320))

    await waitFor(() =>
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("20")
    )
    expect(screen.getByTestId("table-total")).toHaveTextContent("23")
    const firstPage = getVisibleRowNames()
    expect(new Set(firstPage).size).toBe(20)

    fireEvent.click(screen.getByTestId("table-next-page"))
    await new Promise((resolve) => setTimeout(resolve, 50))
    await waitFor(() =>
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    )
    const secondPage = getVisibleRowNames()
    expect(secondPage).toEqual([
      "Mixed overlay match synced recipe",
      "Mixed overlay match local only",
      "Mixed overlay match pending edit"
    ])
    expect(new Set([...firstPage, ...secondPage]).size).toBe(23)
    expect(mocks.searchPromptsServer).not.toHaveBeenCalled()
  })

  it("falls back to local filtering when offline", async () => {
    state.isOnline = false
    state.prompts = [
      {
        id: "local-a",
        name: "Alpha Prompt",
        title: "Alpha Prompt",
        content: "first content",
        is_system: false,
        createdAt: 100,
        keywords: ["alpha"]
      },
      {
        id: "local-b",
        name: "Beta Prompt",
        title: "Beta Prompt",
        content: "second content",
        is_system: false,
        createdAt: 90,
        keywords: ["beta"]
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    const search = await screen.findByRole("textbox", {
      name: "Search prompts..."
    })
    fireEvent.change(search, { target: { value: "beta" } })

    await new Promise((resolve) => setTimeout(resolve, 320))

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })
    expect(getVisibleRowNames()).toEqual(["Beta Prompt"])
    expect(mocks.searchPromptsServer).not.toHaveBeenCalled()
  })

  it("groups, filters, searches, and opens recipes in the builder while offline", async () => {
    state.isOnline = false
    state.prompts = [
      savedRecipeRecord(),
      {
        id: "ordinary-quick",
        name: "Ordinary quick prompt",
        title: "Ordinary quick prompt",
        content: "ordinary content",
        is_system: false,
        createdAt: 100,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    expect(await screen.findByText("Recipe")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("mock-duplicate-recipe-system"))
    expect(mocks.savePrompt).not.toHaveBeenCalled()
    fireEvent.click(screen.getByTestId("facet-type-recipe_system"))
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    const search = screen.getByRole("textbox", { name: "Search prompts..." })
    fireEvent.change(search, { target: { value: "Clear task recipe" } })
    await new Promise((resolve) => setTimeout(resolve, 320))
    expect(getVisibleRowNames()).toEqual(["Clear task recipe"])

    fireEvent.change(search, { target: { value: "compiled recipe sentinel" } })
    await new Promise((resolve) => setTimeout(resolve, 320))
    expect(getVisibleRowNames()).toEqual(["Clear task recipe"])

    fireEvent.click(screen.getByTestId("prompt-row-recipe-system"))
    expect(
      await screen.findByTestId("single-field-recipe-editor")
    ).toBeInTheDocument()
    expect(screen.queryByTestId("prompts-inspector-panel-scaffold")).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Update recipe" })).toBeDisabled()
    expect(screen.getByText(/Recipe saving is unavailable offline/)).toBeInTheDocument()
    expect(mocks.savePrompt).not.toHaveBeenCalled()
  })

  it("applies compiled recipes through the real target-aware chat handoff", async () => {
    const userDefinition = structuredClone(CLEAR_TASK_RECIPE.definition)
    userDefinition.assembly_config.target_role = "user"
    userDefinition.blocks = userDefinition.blocks?.map((block) => ({
      ...block,
      role: "user"
    }))
    state.prompts = [
      savedRecipeRecord(),
      savedRecipeRecord({
        id: "recipe-user",
        name: "User recipe",
        title: "User recipe",
        structuredPromptDefinition: userDefinition,
        content: "compiled user recipe sentinel",
        system_prompt: "",
        user_prompt: "compiled user recipe sentinel",
        is_system: false
      })
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()
    fireEvent.click(await screen.findByTestId("prompt-row-recipe-system"))
    fireEvent.change(
      await screen.findByRole("textbox", {
        name: "Current value for Task (not saved)"
      }),
      { target: { value: "System task" } }
    )
    const systemPreview = (
      screen.getByRole("textbox", {
        name: "Compiled prompt preview"
      }) as HTMLTextAreaElement
    ).value
    fireEvent.click(
      screen.getByRole("button", { name: "Apply to system prompt" })
    )

    expect(mocks.setChatDraftPrompt).toHaveBeenCalledWith(systemPreview)
    expect(mocks.setSelectedSystemPrompt).not.toHaveBeenCalled()
    expect(mocks.setSelectedQuickPrompt).not.toHaveBeenCalled()
    expect(mocks.navigate).toHaveBeenCalledWith("/chat")

    fireEvent.click(await screen.findByTestId("prompt-row-recipe-user"))
    fireEvent.change(
      await screen.findByRole("textbox", {
        name: "Current value for Task (not saved)"
      }),
      { target: { value: "User task" } }
    )
    const userPreview = (
      screen.getByRole("textbox", {
        name: "Compiled prompt preview"
      }) as HTMLTextAreaElement
    ).value
    fireEvent.click(
      screen.getByRole("button", { name: "Apply to user message" })
    )

    expect(mocks.setSelectedQuickPrompt).toHaveBeenCalledWith(userPreview)
    expect(mocks.setSelectedSystemPrompt).not.toHaveBeenCalled()
    expect(mocks.setChatDraftPrompt).toHaveBeenCalledTimes(1)
    expect(mocks.navigate).toHaveBeenLastCalledWith("/chat")
  })

  it("routes recipe row actions to the builder without legacy insert or quick test", async () => {
    state.prompts = [savedRecipeRecord()]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    fireEvent.click(await screen.findByTestId("mock-open-recipe-recipe-system"))
    expect(
      await screen.findByTestId("single-field-recipe-editor")
    ).toBeInTheDocument()
    expect(
      screen.queryByTestId("mock-quick-test-recipe-system")
    ).not.toBeInTheDocument()
    expect(mocks.setSelectedQuickPrompt).not.toHaveBeenCalled()
    expect(mocks.setSelectedSystemPrompt).not.toHaveBeenCalled()
    expect(mocks.createChatCompletion).not.toHaveBeenCalled()
  })

  it("fails closed when the normalized backend identity changes", async () => {
    let resolveBackendB!: (value: any) => void
    const backendB = new Promise((resolve) => {
      resolveBackendB = resolve
    })
    mocks.fetchPromptCapabilities
      .mockResolvedValueOnce({
        availability: "available",
        prompt_improvement_v1: { supported: true, limits: null },
        single_text_recipe_v2: { supported: true }
      })
      .mockReturnValueOnce(backendB)
    state.prompts = [savedRecipeRecord()]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    const rendered = renderPromptBody()
    fireEvent.click(await screen.findByTestId("prompt-row-recipe-system"))
    await screen.findByTestId(
      "single-field-recipe-editor",
      {},
      { timeout: 3000 }
    )
    const save = await screen.findByRole("button", {
      name: "Save as new recipe"
    })
    await waitFor(() => expect(save).toBeEnabled())

    state.canonicalConnectionConfig = {
      serverUrl: "https://backend-b.test",
      authMode: "single-user",
      apiKey: "key-b"
    }
    rendered.rerenderPromptBody()

    await waitFor(() =>
      expect(mocks.fetchPromptCapabilities).toHaveBeenCalledTimes(2)
    )
    expect(save).toBeDisabled()
    expect(
      rendered.queryClient.getQueryCache().find({
        queryKey: [
          "promptCapabilities",
          buildChatSurfaceScopeKeyFromConfig(state.canonicalConnectionConfig)
        ]
      })
    ).toBeDefined()

    resolveBackendB({
      availability: "available",
      prompt_improvement_v1: { supported: true, limits: null },
      single_text_recipe_v2: { supported: true }
    })
    await waitFor(() => expect(save).toBeEnabled())
  })

  it("saves new recipes and updates the exact saved source with strict snapshots", async () => {
    state.prompts = [
      savedRecipeRecord({
        favorite: true,
        author: "Recipe author",
        details: "Recipe details"
      })
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()
    fireEvent.click(await screen.findByTestId("prompt-row-recipe-system"))

    const updateButton = await screen.findByRole("button", {
      name: "Update recipe"
    })
    await waitFor(() => expect(updateButton).toBeEnabled())
    fireEvent.click(updateButton)

    await waitFor(() => expect(mocks.updatePrompt).toHaveBeenCalledTimes(1))
    const updated = mocks.updatePrompt.mock.calls[0]?.[0]
    expect(updated).toMatchObject({
      id: "recipe-system",
      promptFormat: "structured",
      promptSchemaVersion: 2,
      is_system: true,
      user_prompt: "",
      keywords: ["recipe"],
      favorite: true,
      author: "Recipe author",
      details: "Recipe details"
    })
    expect(updated.system_prompt).toBe(updated.content)
    expect(updated.content).toContain("{{task}}")
    expect(JSON.stringify(updated)).not.toMatch(
      /runtimeValues|runtime_values|variable_values|resolved_values/
    )

    const saveButton = screen.getByRole("button", {
      name: "Save as new recipe"
    })
    await waitFor(() => expect(saveButton).toBeEnabled())
    fireEvent.click(saveButton)

    await waitFor(() => expect(mocks.savePrompt).toHaveBeenCalledTimes(1))
    const saved = mocks.savePrompt.mock.calls[0]?.[0]
    expect(saved).toMatchObject({
      title: "Clear task recipe (Copy)",
      promptFormat: "structured",
      promptSchemaVersion: 2,
      is_system: true,
      user_prompt: ""
    })
    expect(saved.system_prompt).toBe(saved.content)
    expect(saved.content).toContain("{{task}}")
    expect(JSON.stringify(saved)).not.toMatch(
      /runtimeValues|runtime_values|variable_values|resolved_values/
    )
  })

  it("updates a same-target saved recipe selected from starter mode", async () => {
    state.prompts = []
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    const rendered = renderPromptBody()
    await screen.findByTestId("prompt-starter-cards")
    fireEvent.click(screen.getByTestId("starter-use-structured-recipe"))

    const savedSystemRecipe = savedRecipeRecord({
      id: "recipe-saved-system",
      name: "Saved system recipe",
      title: "Saved system recipe"
    })
    const userDefinition = structuredClone(CLEAR_TASK_RECIPE.definition)
    userDefinition.assembly_config.target_role = "user"
    userDefinition.blocks = userDefinition.blocks?.map((block) => ({
      ...block,
      role: "user"
    }))
    rendered.queryClient.setQueryData(
      ["fetchAllPrompts", recipeOwner.ownerId, "resolved"],
      [
        savedSystemRecipe,
        savedRecipeRecord({
          id: "recipe-opposite-target",
          name: "Opposite target recipe",
          title: "Opposite target recipe",
          structuredPromptDefinition: userDefinition,
          system_prompt: "",
          user_prompt: "compiled user recipe sentinel",
          is_system: false
        })
      ]
    )

    const source = await screen.findByRole("combobox", {
      name: "Recipe source"
    })
    expect(
      screen.getByRole("option", { name: "Saved system recipe" })
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("option", { name: "Opposite target recipe" })
    ).not.toBeInTheDocument()
    fireEvent.change(source, {
      target: { value: "saved:recipe-saved-system" }
    })
    const updateButton = screen.getByRole("button", { name: "Update recipe" })
    await waitFor(() => expect(updateButton).toBeEnabled())
    fireEvent.click(updateButton)

    await waitFor(() => expect(mocks.updatePrompt).toHaveBeenCalledTimes(1))
    expect(mocks.updatePrompt.mock.calls[0]?.[0]).toMatchObject({
      id: "recipe-saved-system",
      name: "Saved system recipe"
    })
  })

  it("updates recipe B after selecting it while recipe A was opened", async () => {
    state.prompts = [
      savedRecipeRecord({
        id: "recipe-a",
        name: "Recipe A",
        title: "Recipe A"
      }),
      savedRecipeRecord({
        id: "recipe-b",
        name: "Recipe B",
        title: "Recipe B"
      })
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()
    fireEvent.click(await screen.findByTestId("prompt-row-recipe-a"))
    fireEvent.change(
      await screen.findByRole("combobox", { name: "Recipe source" }),
      {
        target: { value: "saved:recipe-b" }
      }
    )
    const updateButton = screen.getByRole("button", { name: "Update recipe" })
    await waitFor(() => expect(updateButton).toBeEnabled())
    fireEvent.click(updateButton)

    await waitFor(() => expect(mocks.updatePrompt).toHaveBeenCalledTimes(1))
    expect(mocks.updatePrompt.mock.calls[0]?.[0]).toMatchObject({
      id: "recipe-b",
      name: "Recipe B"
    })
  })

  it("keeps a positively supported recipe locally pending after transient sync failure", async () => {
    const warningSpy = vi.spyOn(notification, "warning")
    state.prompts = [savedRecipeRecord()]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.shouldAutoSyncWorkspacePrompts.mockResolvedValue(true)
    mocks.autoSyncPrompt.mockResolvedValue({
      success: false,
      syncStatus: "pending",
      failureKind: "transient",
      error: "temporary sync failure"
    })

    renderPromptBody()
    fireEvent.click(await screen.findByTestId("prompt-row-recipe-system"))
    const saveButton = await screen.findByRole("button", {
      name: "Save as new recipe"
    })
    await waitFor(() => expect(saveButton).toBeEnabled())
    fireEvent.click(saveButton)

    await waitFor(() => {
      expect(mocks.savePrompt).toHaveBeenCalledTimes(1)
      expect(mocks.autoSyncPrompt).toHaveBeenCalledWith("saved-id", undefined, {
        expectedOwnerId: recipeOwner.ownerId
      })
      expect(warningSpy).toHaveBeenCalled()
    })
    const warning = warningSpy.mock.calls.at(-1)?.[0] as
      | { description?: string }
      | undefined
    expect(warning?.description).toContain("saved locally")
  })

  it.each([
    {
      label: "validation",
      result: {
        success: false,
        syncStatus: "local",
        failureKind: "validation",
        error: "invalid prompt definition"
      }
    },
    {
      label: "invalid server payload",
      result: {
        success: false,
        syncStatus: "pending",
        failureKind: "invalid_server_payload",
        error: "invalid server payload"
      }
    },
    {
      label: "unclassified authorization or unsupported response",
      result: {
        success: false,
        syncStatus: "pending",
        error: "server rejected recipe sync"
      }
    }
  ])("surfaces $label recipe sync failures as errors", async ({ result }) => {
    const warningSpy = vi.spyOn(notification, "warning")
    state.prompts = [savedRecipeRecord()]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.shouldAutoSyncWorkspacePrompts.mockResolvedValue(true)
    mocks.autoSyncPrompt.mockResolvedValue(result)

    renderPromptBody()
    fireEvent.click(await screen.findByTestId("prompt-row-recipe-system"))
    const saveButton = await screen.findByRole("button", {
      name: "Save as new recipe"
    })
    await waitFor(() => expect(saveButton).toBeEnabled())
    fireEvent.click(saveButton)

    expect(
      await screen.findByText("Could not save the recipe. Try again.")
    ).toBeInTheDocument()
    expect(warningSpy).not.toHaveBeenCalled()
    expect(screen.getByTestId("single-field-recipe-editor")).toBeInTheDocument()
  })

  it("keeps conflict recipes in the conflict flow without an Update affordance", async () => {
    state.prompts = [
      savedRecipeRecord({ syncStatus: "conflict", serverId: 201 })
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()
    fireEvent.click(await screen.findByTestId("prompt-row-recipe-system"))
    await screen.findByTestId("single-field-recipe-editor")

    expect(
      screen.queryByRole("button", { name: "Update recipe" })
    ).not.toBeInTheDocument()
    expect(mocks.updatePrompt).not.toHaveBeenCalled()
    expect(mocks.autoSyncPrompt).not.toHaveBeenCalled()
  })

  it("saves the current custom filters from the toolbar", async () => {
    renderPromptBody()

    await screen.findByTestId("prompts-table")
    fireEvent.click(screen.getByTestId("prompts-filter-preset-save-toolbar"))
    fireEvent.change(screen.getByTestId("prompts-filter-preset-toolbar-name"), {
      target: { value: "Working set" }
    })
    fireEvent.click(screen.getByTestId("prompts-filter-preset-toolbar-confirm"))

    const saved = JSON.parse(
      window.localStorage.getItem(FILTER_PRESETS_STORAGE_KEY) || "[]"
    )
    expect(saved).toHaveLength(1)
    expect(saved[0]).toMatchObject({
      name: "Working set",
      typeFilter: "all",
      syncFilter: "all",
      usageFilter: "all",
      tagFilter: [],
      tagMatchMode: "any",
      savedView: "all"
    })
    expect(screen.getByTestId("prompts-filter-preset-chips")).toHaveTextContent(
      "Working set"
    )
  })

  it("rejects duplicate toolbar filter preset names", async () => {
    const warningSpy = vi.spyOn(notification, "warning")
    window.localStorage.setItem(
      FILTER_PRESETS_STORAGE_KEY,
      JSON.stringify([
        {
          id: "working-set",
          name: "Working set",
          typeFilter: "all",
          syncFilter: "all",
          usageFilter: "all",
          tagFilter: [],
          tagMatchMode: "any",
          savedView: "all"
        }
      ])
    )

    renderPromptBody()

    await screen.findByTestId("prompts-filter-preset-chip-working-set")
    fireEvent.click(screen.getByTestId("prompts-filter-preset-save-toolbar"))

    const nameInput = screen.getByTestId("prompts-filter-preset-toolbar-name")
    await waitFor(() => {
      expect(nameInput).toHaveFocus()
    })
    expect(nameInput).toHaveAttribute("maxlength", "50")

    fireEvent.change(nameInput, { target: { value: " working SET " } })
    fireEvent.click(screen.getByTestId("prompts-filter-preset-toolbar-confirm"))

    await waitFor(() => {
      expect(warningSpy).toHaveBeenCalled()
    })
    const latestWarning = warningSpy.mock.calls.at(-1)?.[0] as
      | { message?: string }
      | undefined
    expect(latestWarning?.message).toBe("A preset with this name already exists.")

    const saved = JSON.parse(
      window.localStorage.getItem(FILTER_PRESETS_STORAGE_KEY) || "[]"
    )
    expect(saved).toHaveLength(1)
    expect(saved[0]).toMatchObject({ id: "working-set", name: "Working set" })
  })

  it("loads saved filter presets from quick chips above the prompt table", async () => {
    state.prompts = [
      {
        id: "system-unused",
        name: "System Unused",
        title: "System Unused",
        content: "system",
        is_system: true,
        createdAt: 100,
        usageCount: 0,
        keywords: []
      },
      {
        id: "system-used",
        name: "System Used",
        title: "System Used",
        content: "system used",
        is_system: true,
        createdAt: 90,
        usageCount: 3,
        keywords: []
      },
      {
        id: "quick-unused",
        name: "Quick Unused",
        title: "Quick Unused",
        content: "quick",
        is_system: false,
        createdAt: 80,
        usageCount: 0,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    window.localStorage.setItem(
      FILTER_PRESETS_STORAGE_KEY,
      JSON.stringify([
        {
          id: "unused-system",
          name: "Unused systems",
          typeFilter: "system",
          syncFilter: "all",
          usageFilter: "unused",
          tagFilter: [],
          tagMatchMode: "any",
          savedView: "all"
        }
      ])
    )

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })
    fireEvent.click(screen.getByTestId("prompts-filter-preset-chip-unused-system"))

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })
    expect(getVisibleRowNames()).toEqual(["System Unused"])
  })

  it("resets pagination when a preset narrows the local result set", async () => {
    state.isOnline = false
    state.prompts = [
      ...Array.from({ length: 20 }, (_, index) => ({
        id: `used-${index + 1}`,
        name: `Used Prompt ${index + 1}`,
        title: `Used Prompt ${index + 1}`,
        content: `used content ${index + 1}`,
        is_system: false,
        createdAt: 1_000 - index,
        usageCount: index + 1,
        keywords: []
      })),
      {
        id: "unused-only",
        name: "Unused Only",
        title: "Unused Only",
        content: "unused content",
        is_system: false,
        createdAt: 1,
        usageCount: 0,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    window.localStorage.setItem(
      FILTER_PRESETS_STORAGE_KEY,
      JSON.stringify([
        {
          id: "used-only",
          name: "Used only",
          typeFilter: "all",
          syncFilter: "all",
          usageFilter: "used",
          tagFilter: [],
          tagMatchMode: "any",
          savedView: "all"
        }
      ])
    )

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("20")
    })
    fireEvent.click(screen.getByTestId("table-next-page"))
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })
    expect(getVisibleRowNames()).toEqual(["Unused Only"])

    fireEvent.click(screen.getByTestId("prompts-filter-preset-chip-used-only"))

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("20")
    })
    expect(getVisibleRowNames()[0]).toBe("Used Prompt 1")
  })

  it("shows the filter preset hint after repeated filter changes", async () => {
    const { unmount } = renderPromptBody()

    await screen.findByTestId("prompts-table")
    fireEvent.click(screen.getByTestId("facet-type-system"))
    fireEvent.click(screen.getByTestId("facet-sync-local"))
    fireEvent.click(screen.getByTestId("smart-collection-favorites"))

    expect(await screen.findByTestId("hint-filter-presets")).toHaveTextContent(
      "Save this filter combination as a preset to reuse it later."
    )
    await waitFor(() => {
      expect(window.localStorage.getItem(FILTER_PRESET_HINT_SHOWN_KEY)).toBe("1")
      expect(window.localStorage.getItem(FILTER_PRESET_HINT_DISMISSED_KEY)).toBe(
        "true"
      )
    })

    unmount()
    renderPromptBody()

    await screen.findByTestId("prompts-table")
    fireEvent.click(screen.getByTestId("facet-type-system"))
    fireEvent.click(screen.getByTestId("facet-sync-local"))
    fireEvent.click(screen.getByTestId("smart-collection-favorites"))

    await waitFor(() => {
      expect(screen.queryByTestId("hint-filter-presets")).not.toBeInTheDocument()
    })
  })

  it("applies title sort override and persists sort state in session storage", async () => {
    state.prompts = [
      {
        id: "prompt-c",
        name: "Charlie",
        title: "Charlie",
        content: "c",
        is_system: false,
        favorite: true,
        createdAt: 1,
        keywords: []
      },
      {
        id: "prompt-b",
        name: "Bravo",
        title: "Bravo",
        content: "b",
        is_system: false,
        createdAt: 3,
        keywords: []
      },
      {
        id: "prompt-a",
        name: "Alpha",
        title: "Alpha",
        content: "a",
        is_system: false,
        createdAt: 2,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })
    expect(getVisibleRowNames()).toEqual(["Charlie", "Bravo", "Alpha"])

    fireEvent.click(screen.getByTestId("table-sort-title-asc"))

    await waitFor(() => {
      expect(getVisibleRowNames()).toEqual(["Alpha", "Bravo", "Charlie"])
    })
    await waitFor(() => {
      const saved = window.sessionStorage.getItem(
        "tldw-prompts-custom-sort-v1"
      )
      expect(saved).toContain('"key":"title"')
      expect(saved).toContain('"order":"ascend"')
    })
  })

  it("sorts by modified timestamp when modified column sort is selected", async () => {
    const now = Date.now()
    state.prompts = [
      {
        id: "prompt-old",
        name: "Old Prompt",
        title: "Old Prompt",
        content: "old",
        is_system: false,
        createdAt: now - 60_000,
        updatedAt: now - 30_000,
        keywords: []
      },
      {
        id: "prompt-new",
        name: "New Prompt",
        title: "New Prompt",
        content: "new",
        is_system: false,
        createdAt: now - 5_000,
        updatedAt: now - 1_000,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("2")
    })

    fireEvent.click(screen.getByTestId("table-sort-modified-desc"))

    await waitFor(() => {
      expect(getVisibleRowNames()).toEqual(["New Prompt", "Old Prompt"])
    })
  })

  it("shows bulk actions after selection and runs bulk push", async () => {
    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.click(screen.getByTestId("table-select-all"))

    expect(screen.getByTestId("prompts-bulk-add-keyword")).toBeInTheDocument()
    expect(screen.getByTestId("prompts-bulk-toggle-favorite")).toBeInTheDocument()
    expect(screen.getByTestId("prompts-bulk-push-server")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("prompts-bulk-push-server"))

    await waitFor(() => {
      expect(mocks.autoSyncPrompt).toHaveBeenCalledTimes(3)
    })
  })

  it("exports JSON locally by default", async () => {
    mocks.exportPrompts.mockResolvedValue([
      {
        id: "prompt-export",
        name: "Export Me",
        title: "Export Me",
        content: "content",
        is_system: false,
        createdAt: 123
      }
    ])

    renderPromptBody()
    fireEvent.click(await screen.findByTestId("prompts-export"))

    await waitFor(() => {
      expect(mocks.exportPrompts).toHaveBeenCalledTimes(1)
    })
    expect(mocks.exportPromptsServer).not.toHaveBeenCalled()
  })

  it("keeps only failed rows selected when bulk favorite has partial failures", async () => {
    mocks.updatePrompt.mockImplementation(async (payload: any) => {
      if (payload?.id === "local-2") {
        throw new Error("update failed")
      }
      return payload?.id || "updated-id"
    })

    renderPromptBody()
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.click(screen.getByTestId("table-select-all"))
    expect(screen.getByTestId("table-selected-count")).toHaveTextContent("3")

    fireEvent.click(screen.getByTestId("prompts-bulk-toggle-favorite"))

    await waitFor(() => {
      expect(mocks.updatePrompt).toHaveBeenCalledTimes(3)
    })
    await waitFor(() => {
      expect(screen.getByTestId("table-selected-count")).toHaveTextContent("1")
    })
  })

  it("applies bulk keyword updates with partial failure handling", async () => {
    state.prompts = [
      {
        id: "local-1",
        name: "Alpha One",
        title: "Alpha One",
        content: "alpha content",
        is_system: false,
        createdAt: 100,
        keywords: ["alpha"]
      },
      {
        id: "local-2",
        name: "Alpha Two",
        title: "Alpha Two",
        content: "alpha content two",
        is_system: false,
        createdAt: 90,
        keywords: ["alpha"]
      },
      {
        id: "local-3",
        name: "Alpha Three",
        title: "Alpha Three",
        content: "alpha content three",
        is_system: false,
        createdAt: 80,
        keywords: ["bulk-tag"]
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.updatePrompt.mockImplementation(async (payload: any) => {
      if (payload?.id === "local-2") {
        throw new Error("keyword update failed")
      }
      return payload?.id || "updated-id"
    })

    renderPromptBody()
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.click(screen.getByTestId("table-select-all"))
    fireEvent.click(screen.getByTestId("prompts-bulk-add-keyword"))

    const input = await screen.findByTestId("prompts-bulk-keyword-input")
    fireEvent.change(input, { target: { value: "bulk-tag" } })
    fireEvent.keyDown(input, { key: "Enter", code: "Enter" })

    await waitFor(() => {
      expect(mocks.updatePrompt).toHaveBeenCalledTimes(2)
    })
    await waitFor(() => {
      expect(screen.getByTestId("table-selected-count")).toHaveTextContent("1")
    })
  })

  it("keeps failed rows selected when bulk push has partial failures", async () => {
    mocks.autoSyncPrompt.mockImplementation(async (id?: string | number) => {
      if (id === "local-2") {
        return {
          success: false,
          error: "project resolution failed",
          syncStatus: "local"
        }
      }
      return {
        success: true,
        syncStatus: "synced"
      }
    })

    renderPromptBody()
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.click(screen.getByTestId("table-select-all"))
    expect(screen.getByTestId("table-selected-count")).toHaveTextContent("3")
    fireEvent.click(screen.getByTestId("prompts-bulk-push-server"))

    await waitFor(() => {
      expect(mocks.autoSyncPrompt).toHaveBeenCalledTimes(3)
    })
    await waitFor(() => {
      expect(screen.getByTestId("table-selected-count")).toHaveTextContent("1")
    })
  })

  it("wires per-prompt retry from pending sync badges and row actions", async () => {
    state.prompts = [
      {
        id: "pending-retry",
        name: "Pending Retry Prompt",
        title: "Pending Retry Prompt",
        content: "Needs sync retry",
        is_system: false,
        createdAt: 100,
        updatedAt: 150,
        serverId: 201,
        studioProjectId: 77,
        syncStatus: "pending",
        sourceSystem: "workspace"
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.pushToStudio.mockResolvedValue({ success: true })

    renderPromptBody()
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("mock-sync-status-retry"))

    await waitFor(() => {
      expect(mocks.pushToStudio).toHaveBeenCalledWith("pending-retry", 77, {
        expectedOwnerId: recipeOwner.ownerId
      })
    })
    await waitFor(() => {
      expect(screen.queryByTestId("prompts-batch-sync-status")).not.toBeInTheDocument()
    })

    mocks.pushToStudio.mockClear()
    fireEvent.click(screen.getByTestId("mock-retry-sync-pending-retry"))

    await waitFor(() => {
      expect(mocks.pushToStudio).toHaveBeenCalledWith("pending-retry", 77, {
        expectedOwnerId: recipeOwner.ownerId
      })
    })
  })

  it("does not start overlapping per-prompt retry runs", async () => {
    state.prompts = [
      {
        id: "pending-retry",
        name: "Pending Retry Prompt",
        title: "Pending Retry Prompt",
        content: "Needs sync retry",
        is_system: false,
        createdAt: 100,
        updatedAt: 150,
        serverId: 201,
        studioProjectId: 77,
        syncStatus: "pending",
        sourceSystem: "workspace"
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    let resolvePush: (() => void) | undefined
    mocks.pushToStudio.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePush = () => resolve({ success: true })
        })
    )

    renderPromptBody()
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    const retryButton = screen.getByTestId("mock-sync-status-retry")
    fireEvent.click(retryButton)
    fireEvent.click(retryButton)

    await waitFor(() => {
      expect(mocks.pushToStudio).toHaveBeenCalledTimes(1)
    })

    resolvePush?.()
    await waitFor(() => {
      expect(screen.queryByTestId("prompts-batch-sync-status")).not.toBeInTheDocument()
    })
  })

  it("does not expose per-prompt retry for pending copilot prompts", async () => {
    state.prompts = [
      {
        id: "copilot-pending",
        name: "Copilot Pending Prompt",
        title: "Copilot Pending Prompt",
        content: "Managed prompt",
        is_system: false,
        createdAt: 100,
        updatedAt: 150,
        serverId: 301,
        studioProjectId: 77,
        syncStatus: "pending",
        sourceSystem: "copilot"
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    expect(screen.queryByTestId("mock-sync-status-retry")).not.toBeInTheDocument()
    expect(screen.queryByTestId("mock-retry-sync-copilot-pending")).not.toBeInTheDocument()
  })

  it("preserves use-in-chat modal behavior and navigates with both prompt parts", async () => {
    state.prompts = [
      {
        id: "local-1",
        name: "Dual Prompt",
        title: "Dual Prompt",
        content: "fallback",
        is_system: false,
        createdAt: 100,
        system_prompt: "System instruction body",
        user_prompt: "User template body",
        keywords: ["alpha"]
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("mock-use-in-chat-local-1"))
    expect(await screen.findByTestId("prompt-insert-both")).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("prompt-insert-both"))

    await waitFor(() => {
      expect(mocks.incrementPromptUsage).toHaveBeenCalledWith("local-1")
    })
    expect(mocks.setSelectedSystemPrompt).toHaveBeenCalledWith("local-1")
    expect(mocks.setSelectedQuickPrompt).toHaveBeenCalledWith("User template body")
    expect(mocks.navigate).toHaveBeenCalledWith("/chat")
  })

  it("tracks usage when quick prompt inserts directly without opening modal", async () => {
    state.prompts = [
      {
        id: "local-quick",
        name: "Quick Prompt",
        title: "Quick Prompt",
        content: "Quick insert content",
        is_system: false,
        createdAt: 100,
        user_prompt: "Quick insert content",
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("mock-use-in-chat-local-quick"))

    await waitFor(() => {
      expect(mocks.incrementPromptUsage).toHaveBeenCalledWith("local-quick")
    })
    expect(mocks.setSelectedQuickPrompt).toHaveBeenCalledWith("Quick insert content")
    expect(mocks.setSelectedSystemPrompt).not.toHaveBeenCalled()
    expect(mocks.navigate).toHaveBeenCalledWith("/chat")
  })

  it("opens local quick test modal for unsynced prompts and renders response output", async () => {
    state.prompts = [
      {
        id: "local-only",
        name: "Local Prompt",
        title: "Local Prompt",
        content: "Summarize {{text}}",
        user_prompt: "Summarize {{text}}",
        is_system: false,
        createdAt: 100,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("mock-quick-test-local-only"))

    const input = await screen.findByTestId("prompts-local-quick-test-input")
    fireEvent.change(input, { target: { value: "draft the release note" } })
    fireEvent.click(screen.getByTestId("prompts-local-quick-test-run"))

    await waitFor(() => {
      expect(mocks.createChatCompletion).toHaveBeenCalledTimes(1)
    })
    await waitFor(() => {
      expect(screen.getByTestId("prompts-local-quick-test-output")).toHaveTextContent(
        "Quick test output"
      )
    })
  })

  it("carries the real Prompt Quick Test handoff into the mounted Studio execute drawer", async () => {
    state.realStudio = true
    state.prompts = [{ id: "synced-live-studio", name: "Owned linked prompt", title: "Owned linked prompt", content: "Synthetic instructions", is_system: false, createdAt: 100, serverId: 501, studioProjectId: 77, keywords: [] }]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.hasPromptStudio.mockResolvedValue(true)
    mocks.getStudioPromptById.mockResolvedValue({ data: { data: { id: 501, project_id: 77, name: "Owned Studio prompt", system_prompt: "Owned system", user_prompt: "{{input}}", version_number: 1 } } })
    renderPromptBody()
    fireEvent.click(await screen.findByTestId("mock-quick-test-synced-live-studio"))
    const drawer = await screen.findByRole("dialog")
    expect(within(drawer).getByText(/Owned Studio prompt/)).toBeVisible()
    expect(mocks.getStudioPromptById).toHaveBeenCalledWith(501)
    expect(screen.getByTestId("prompt-location-search")).toHaveTextContent("subtab=prompts")
  })

  it("opens studio execute context for synced prompts when quick test is clicked", async () => {
    state.prompts = [
      {
        id: "synced-1",
        name: "Synced Prompt",
        title: "Synced Prompt",
        content: "content",
        is_system: false,
        createdAt: 100,
        serverId: 501,
        studioProjectId: 77,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)
    mocks.hasPromptStudio.mockResolvedValue(true)

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("mock-quick-test-synced-1"))

    await waitFor(() => {
      expect(promptStudioStore.setSelectedProjectId).toHaveBeenCalledWith(77)
    })
    expect(promptStudioStore.setSelectedPromptId).toHaveBeenCalledWith(501)
    expect(promptStudioStore.setActiveSubTab).toHaveBeenCalledWith("prompts")
    expect(promptStudioStore.setExecutePlaygroundOpen).toHaveBeenCalledWith(true)
  })

  it("copies a share link from custom prompt actions for synced prompts", async () => {
    const writeText = vi.fn(async (_text: string) => undefined)
    Object.defineProperty(window.navigator, "clipboard", {
      configurable: true,
      value: { writeText }
    })

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.click(screen.getByTestId("mock-share-link-local-1"))

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledTimes(1)
    })
    const copiedUrl = String(writeText.mock.calls[0]?.[0] ?? "")
    expect(copiedUrl).toContain("prompt=101")
    expect(copiedUrl).toContain("source=studio")
  })

  it("opens version history in place from custom prompt actions", async () => {
    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.click(screen.getByTestId("mock-view-history-local-1"))

    expect(screen.getByTestId("mock-version-history-drawer")).toHaveTextContent(
      "101"
    )
    expect(mocks.navigate).not.toHaveBeenCalled()
  })

  it("opens the edit drawer from prompt deep-link query parameter", async () => {
    state.prompts = [
      {
        id: "local-2",
        name: "Linked Prompt",
        title: "Linked Prompt",
        content: "linked content",
        is_system: false,
        createdAt: 100,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody(["/prompts?prompt=local-2"])

    await waitFor(() => {
      expect(screen.getByTestId("prompt-full-page-editor")).toBeInTheDocument()
    })
    expect(screen.getByTestId("prompt-full-page-editor")).toHaveTextContent(
      "Linked Prompt"
    )
  })

  it("pulls and opens a shared prompt deep-link when only server id is provided", async () => {
    const importedPrompt = {
      id: "imported-1",
      name: "Imported Shared Prompt",
      title: "Imported Shared Prompt",
      content: "imported content",
      is_system: false,
      createdAt: 200,
      serverId: 101,
      keywords: []
    }
    mocks.getAllPrompts
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([importedPrompt])
    mocks.pullFromStudio.mockResolvedValue({
      success: true,
      localId: "imported-1",
      syncStatus: "synced"
    })

    renderPromptBody(["/prompts?prompt=101&source=studio"])

    await waitFor(() => {
      expect(mocks.pullFromStudio).toHaveBeenCalledWith(101)
    })

    await waitFor(() => {
      expect(screen.getByTestId("prompt-full-page-editor")).toBeInTheDocument()
    })
    expect(screen.getByTestId("prompt-full-page-editor")).toHaveTextContent(
      "Imported Shared Prompt"
    )
  })

  it("does not open a shared prompt deep-link drawer after switching segments during import", async () => {
    const infoSpy = vi.spyOn(notification, "info")
    let resolvePull!: () => void
    const importedPrompt = {
      id: "imported-1",
      name: "Imported Shared Prompt",
      title: "Imported Shared Prompt",
      content: "imported content",
      is_system: false,
      createdAt: 200,
      serverId: 101,
      keywords: []
    }

    state.prompts = []
    mocks.getAllPrompts.mockImplementation(async () => state.prompts)
    mocks.pullFromStudio.mockImplementation(async () => {
      await new Promise<void>((resolve) => {
        resolvePull = () => {
          state.prompts = [importedPrompt]
          resolve()
        }
      })
      return {
        success: true,
        localId: importedPrompt.id,
        syncStatus: "synced"
      }
    })

    renderPromptBody(["/prompts?prompt=101&source=studio"])

    await waitFor(() => {
      expect(mocks.pullFromStudio).toHaveBeenCalledWith(101)
    })

    fireEvent.click(screen.getByTestId("sidebar-ws-copilot"))
    await waitFor(() => {
      expect(screen.getByTestId("prompt-location-search")).toHaveTextContent(
        "?tab=copilot"
      )
    })

    resolvePull()

    await waitFor(() => {
      expect(infoSpy).toHaveBeenCalled()
    })
    const latestInfo = infoSpy.mock.calls.at(-1)?.[0] as
      | { message?: string; description?: string }
      | undefined
    expect(latestInfo?.message).toBe("Shared prompt imported")
    expect(latestInfo?.description).toBe(
      "The prompt was imported but you navigated away. Switch back to the Custom tab to view it."
    )
    expect(screen.queryByTestId("mock-prompt-drawer")).not.toBeInTheDocument()
    infoSpy.mockRestore()
  })

  it("handles later shared prompt deep-links after the first link is cleared", async () => {
    const importedFirst = {
      id: "imported-101",
      name: "Imported Shared Prompt 101",
      title: "Imported Shared Prompt 101",
      content: "imported content 101",
      is_system: false,
      createdAt: 200,
      serverId: 101,
      keywords: []
    }
    const importedSecond = {
      id: "imported-202",
      name: "Imported Shared Prompt 202",
      title: "Imported Shared Prompt 202",
      content: "imported content 202",
      is_system: false,
      createdAt: 201,
      serverId: 202,
      keywords: []
    }

    const PromptLinkControls = () => {
      const [, setSearchParams] = useSearchParams()
      return (
        <button
          type="button"
          data-testid="set-shared-prompt-202"
          onClick={() => {
            const next = new URLSearchParams()
            next.set("prompt", "202")
            next.set("source", "studio")
            setSearchParams(next)
          }}
        >
          open shared prompt 202
        </button>
      )
    }

    state.prompts = []
    mocks.getAllPrompts.mockImplementation(async () => state.prompts)
    mocks.pullFromStudio.mockImplementation(async (serverId?: string | number) => {
      if (serverId === 101) {
        state.prompts = [importedFirst]
        return {
          success: true,
          localId: importedFirst.id,
          syncStatus: "synced"
        }
      }

      if (serverId === 202) {
        state.prompts = [importedFirst, importedSecond]
        return {
          success: true,
          localId: importedSecond.id,
          syncStatus: "synced"
        }
      }

      return {
        success: false,
        error: "unexpected prompt id",
        syncStatus: "local"
      }
    })

    renderPromptBody(
      ["/prompts?prompt=101&source=studio"],
      <PromptLinkControls />
    )

    await waitFor(() => {
      expect(mocks.pullFromStudio).toHaveBeenCalledWith(101)
    })
    await waitFor(() => {
      expect(screen.getByTestId("prompt-full-page-editor")).toHaveTextContent(
        "Imported Shared Prompt 101"
      )
    })

    fireEvent.click(screen.getByTestId("set-shared-prompt-202"))

    await waitFor(() => {
      expect(mocks.pullFromStudio).toHaveBeenNthCalledWith(2, 202)
    })
    await waitFor(() => {
      expect(screen.getByTestId("prompt-full-page-editor")).toHaveTextContent(
        "Imported Shared Prompt 202"
      )
    })
  })

  it("warns when a shared prompt deep-link cannot be pulled from server", async () => {
    const warningSpy = vi.spyOn(notification, "warning")
    mocks.getAllPrompts.mockResolvedValue([])
    mocks.pullFromStudio.mockResolvedValue({
      success: false,
      error: "Server prompt not found",
      syncStatus: "local"
    })

    renderPromptBody(["/prompts?prompt=404&source=studio"])

    await waitFor(() => {
      expect(mocks.pullFromStudio).toHaveBeenCalledWith(404)
    })
    await waitFor(() => {
      expect(warningSpy).toHaveBeenCalled()
    })
    expect(screen.queryByTestId("mock-prompt-drawer")).not.toBeInTheDocument()
    await waitFor(() => {
      expect(screen.getByTestId("prompt-location-search").textContent).toBe("")
    })
    warningSpy.mockRestore()
  })

  it("warns when a shared prompt import succeeds but local refresh fails", async () => {
    const warningSpy = vi.spyOn(notification, "warning")
    mocks.getAllPrompts
      .mockResolvedValueOnce([])
      .mockRejectedValueOnce(new Error("refresh failed"))
    mocks.pullFromStudio.mockResolvedValue({
      success: true,
      localId: "imported-1",
      syncStatus: "synced"
    })

    renderPromptBody(["/prompts?prompt=101&source=studio"])

    await waitFor(() => {
      expect(mocks.pullFromStudio).toHaveBeenCalledWith(101)
    })
    await waitFor(() => {
      expect(warningSpy).toHaveBeenCalled()
    })

    const latestWarning = warningSpy.mock.calls.at(-1)?.[0] as
      | { message?: string; description?: string }
      | undefined
    expect(latestWarning?.message).toBe("Prompt imported but couldn't be opened")
    expect(latestWarning?.description).toBe(
      "The shared prompt was imported, but local prompts could not be refreshed. Refresh the page and try again."
    )
    expect(screen.queryByTestId("mock-prompt-drawer")).not.toBeInTheDocument()
    warningSpy.mockRestore()
  })

  it("shows access guidance when a shared prompt deep-link fails with authorization errors", async () => {
    const warningSpy = vi.spyOn(notification, "warning")
    mocks.getAllPrompts.mockResolvedValue([])
    mocks.pullFromStudio.mockResolvedValue({
      success: false,
      error: "HTTP 403 Forbidden",
      syncStatus: "local"
    })

    renderPromptBody(["/prompts?prompt=402&source=studio"])

    await waitFor(() => {
      expect(warningSpy).toHaveBeenCalled()
    })
    const latestWarning = warningSpy.mock.calls.at(-1)?.[0] as
      | { message?: string; description?: string }
      | undefined
    expect(latestWarning?.message).toBe("Prompt not found")
    expect(latestWarning?.description).toBe(
      "You don't have permission to open this shared prompt. Check your server login and project access."
    )
    await waitFor(() => {
      expect(screen.getByTestId("prompt-location-search").textContent).toBe("")
    })
    warningSpy.mockRestore()
  })

  it("retains row selection while paging through large local datasets", async () => {
    state.isOnline = false
    state.prompts = Array.from({ length: 45 }, (_, index) => ({
      id: `prompt-${index + 1}`,
      name: `Prompt ${index + 1}`,
      title: `Prompt ${index + 1}`,
      content: `content ${index + 1}`,
      is_system: false,
      createdAt: 1_000 - index,
      keywords: []
    }))
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("20")
    })
    fireEvent.click(screen.getByTestId("table-select-all"))
    expect(screen.getByTestId("table-selected-count")).toHaveTextContent("20")

    fireEvent.click(screen.getByTestId("table-next-page"))
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("20")
    })
    expect(screen.getByTestId("table-selected-count")).toHaveTextContent("20")
  })

  it("handles search, sort, and pagination on large prompt fixtures without crashing", async () => {
    state.isOnline = false
    state.prompts = Array.from({ length: 500 }, (_, index) => ({
      id: `perf-${index + 1}`,
      name: `Performance Prompt ${index + 1}`,
      title: `Performance Prompt ${index + 1}`,
      content: `Prompt performance content ${index + 1}`,
      is_system: false,
      createdAt: 10_000 - index,
      updatedAt: 20_000 - index,
      keywords: [`tag-${index % 7}`]
    }))
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody()

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("20")
    })

    const search = screen.getByRole("textbox", {
      name: "Search prompts..."
    })
    fireEvent.change(search, { target: { value: "Performance Prompt 49" } })

    await new Promise((resolve) => setTimeout(resolve, 320))
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("11")
    })

    fireEvent.click(screen.getByTestId("table-sort-title-asc"))
    await waitFor(() => {
      expect(getVisibleRowNames()[0]).toContain("Performance Prompt 49")
    })

    fireEvent.click(screen.getByTestId("table-next-page"))
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("0")
    })
  })

  it("shows source-specific partial-load alerts when prompt and copilot data fail", async () => {
    mocks.getAllPrompts.mockRejectedValue(new Error("prompt load failed"))
    mocks.getAllCopilotPrompts.mockRejectedValue(new Error("copilot load failed"))

    renderPromptBody()

    expect(
      await screen.findByText("Some prompt data isn't available")
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Custom prompts couldn/)
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Copilot prompts couldn/)
    ).toBeInTheDocument()
  })

  it("blocks mutating actions in Firefox private mode", async () => {
    state.privateMode = true
    const errorSpy = vi.spyOn(notification, "error")

    renderPromptBody()

    expect(
      await screen.findByText(/Firefox Private Mode doesn't support IndexedDB/)
    ).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("prompts-add"))
    expect(screen.queryByTestId("mock-prompt-drawer")).not.toBeInTheDocument()

    const importFile = new File(["[]"], "prompts.json", {
      type: "application/json"
    })
    fireEvent.change(screen.getByTestId("prompts-import-file"), {
      target: { files: [importFile] }
    })

    await waitFor(() => {
      expect(mocks.importPromptsV2).not.toHaveBeenCalled()
    })
    expect(errorSpy).toHaveBeenCalled()
    errorSpy.mockRestore()
  })

  it("warns on missing deep-link prompt and clears the prompt query parameter", async () => {
    const warningSpy = vi.spyOn(notification, "warning")
    state.prompts = [
      {
        id: "existing-prompt",
        name: "Existing Prompt",
        title: "Existing Prompt",
        content: "x",
        is_system: false,
        createdAt: 1,
        keywords: []
      }
    ]
    mocks.getAllPrompts.mockResolvedValue(state.prompts)

    renderPromptBody(["/prompts?prompt=missing-prompt"])

    await waitFor(() => {
      expect(warningSpy).toHaveBeenCalled()
    })
    const latestWarning = warningSpy.mock.calls.at(-1)?.[0] as
      | { message?: string; description?: string }
      | undefined
    expect(latestWarning?.message).toBe("Prompt not found")
    expect(latestWarning?.description).toBe(
      "The requested prompt could not be found. It may have been deleted."
    )
    expect(screen.queryByTestId("mock-prompt-drawer")).not.toBeInTheDocument()

    await waitFor(() => {
      expect(screen.getByTestId("prompt-location-search").textContent).toBe("")
    })
    warningSpy.mockRestore()
  })

  it("retains failed bulk-delete rows for retry and clears selection after successful retry", async () => {
    mocks.deletePromptById.mockImplementation(async (id: string) => {
      if (id === "local-2") {
        throw new Error("delete failed")
      }
      return undefined
    })

    renderPromptBody()
    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.click(screen.getByTestId("table-select-all"))
    fireEvent.click(screen.getByTestId("prompts-bulk-delete"))

    await waitFor(() => {
      expect(mocks.deletePromptById).toHaveBeenCalledTimes(3)
    })
    await waitFor(() => {
      expect(screen.getByTestId("table-selected-count")).toHaveTextContent("1")
    })

    mocks.deletePromptById.mockResolvedValue(undefined)
    fireEvent.click(screen.getByTestId("prompts-bulk-delete"))

    await waitFor(() => {
      expect(mocks.deletePromptById).toHaveBeenCalledTimes(4)
    })
    await waitFor(() => {
      expect(screen.getByTestId("table-selected-count")).toHaveTextContent("0")
    })
  })

  it("filters trash prompts by name and renders content preview", async () => {
    const now = Date.now()
    mocks.getDeletedPrompts.mockResolvedValue([
      {
        id: "trash-1",
        name: "Deprecated Summary Prompt",
        content: "Summarize meeting notes with action items.",
        deletedAt: now - 2 * 24 * 60 * 60 * 1000
      },
      {
        id: "trash-2",
        name: "Old Translation Prompt",
        content: "Translate this text into Spanish.",
        deletedAt: now - 5 * 24 * 60 * 60 * 1000
      }
    ])

    renderPromptBody(["/prompts?tab=trash"])

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("2")
    })
    expect(
      screen.getByText("Summarize meeting notes with action items.")
    ).toBeInTheDocument()

    fireEvent.change(screen.getByTestId("prompts-trash-search"), {
      target: { value: "translation" }
    })

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })
    expect(getVisibleRowNames()).toEqual(["Old Translation Prompt"])
  })

  it("shows trash remaining-days indicators with severity styling", async () => {
    const now = Date.now()
    const dayMs = 24 * 60 * 60 * 1000
    mocks.getDeletedPrompts.mockResolvedValue([
      {
        id: "trash-danger",
        name: "Expiring Prompt",
        content: "x",
        deletedAt: now - 25 * dayMs
      },
      {
        id: "trash-warning",
        name: "Soon Prompt",
        content: "x",
        deletedAt: now - 18 * dayMs
      },
      {
        id: "trash-normal",
        name: "Recent Prompt",
        content: "x",
        deletedAt: now - 3 * dayMs
      }
    ])

    renderPromptBody(["/prompts?tab=trash"])

    const danger = await screen.findByTestId("prompts-trash-remaining-trash-danger")
    const warning = await screen.findByTestId("prompts-trash-remaining-trash-warning")
    const normal = await screen.findByTestId("prompts-trash-remaining-trash-normal")

    expect(danger).toHaveTextContent("5 days left")
    expect(danger.className).toContain("text-danger")
    expect(warning).toHaveTextContent("12 days left")
    expect(warning.className).toContain("text-warn")
    expect(normal).toHaveTextContent("27 days left")
    expect(normal.className).toContain("text-text-muted")
  })

  it("restores selected trash prompts in bulk and keeps failed items selected for retry", async () => {
    mocks.getDeletedPrompts.mockResolvedValue([
      { id: "trash-1", name: "Trash 1", content: "one", deletedAt: Date.now() - 1000 },
      { id: "trash-2", name: "Trash 2", content: "two", deletedAt: Date.now() - 1000 },
      { id: "trash-3", name: "Trash 3", content: "three", deletedAt: Date.now() - 1000 }
    ])
    mocks.restorePrompt.mockImplementation(async (id: string) => {
      if (id === "trash-2") {
        throw new Error("restore failed")
      }
      return undefined
    })

    renderPromptBody(["/prompts?tab=trash"])

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.click(screen.getByTestId("table-select-all"))
    expect(screen.getByTestId("table-selected-count")).toHaveTextContent("3")

    fireEvent.click(screen.getByTestId("prompts-trash-bulk-restore"))

    await waitFor(() => {
      expect(mocks.restorePrompt).toHaveBeenCalledTimes(3)
    })
    await waitFor(() => {
      expect(screen.getByTestId("table-selected-count")).toHaveTextContent("1")
    })

    mocks.restorePrompt.mockResolvedValue(undefined)
    fireEvent.click(screen.getByTestId("prompts-trash-bulk-restore"))

    await waitFor(() => {
      expect(mocks.restorePrompt).toHaveBeenCalledTimes(4)
    })
    await waitFor(() => {
      expect(screen.getByTestId("table-selected-count")).toHaveTextContent("0")
    })
  })

  it("keeps row-level trash restore action functional with row selection enabled", async () => {
    mocks.getDeletedPrompts.mockResolvedValue([
      { id: "trash-row", name: "Row Restore Prompt", content: "abc", deletedAt: Date.now() - 1000 }
    ])

    renderPromptBody(["/prompts?tab=trash"])

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("table-select-all"))
    fireEvent.click(screen.getByTestId("prompts-trash-restore-trash-row"))

    await waitFor(() => {
      expect(mocks.restorePrompt).toHaveBeenCalled()
      expect(mocks.restorePrompt.mock.calls.at(-1)?.[0]).toBe("trash-row")
    })
  })

  it("requires typing DELETE before emptying all trashed prompts", async () => {
    const deletedAt = 1_700_000_000_000
    mocks.getDeletedPrompts.mockResolvedValue([
      { id: "trash-1", name: "Trash 1", content: "one", deletedAt },
      { id: "trash-2", name: "Trash 2", content: "two", deletedAt }
    ])
    mocks.emptyTrash.mockResolvedValue(2)

    renderPromptBody(["/prompts?tab=trash"])

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("2")
    })

    fireEvent.click(screen.getByRole("button", { name: "Empty Trash" }))

    const confirmBody = await screen.findByTestId("prompts-empty-trash-confirm")
    expect(confirmBody).toHaveTextContent("This permanently deletes every prompt in trash")
    const confirmButton = screen.getAllByRole("button", { name: "Empty Trash" }).at(-1)
    expect(confirmButton).toBeDisabled()
    expect(mocks.emptyTrash).not.toHaveBeenCalled()

    fireEvent.change(within(confirmBody).getByTestId("prompts-empty-trash-confirm-input"), {
      target: { value: "delete" }
    })
    expect(confirmButton).toBeDisabled()

    fireEvent.change(within(confirmBody).getByTestId("prompts-empty-trash-confirm-input"), {
      target: { value: "DELETE" }
    })
    expect(confirmButton).not.toBeDisabled()

    fireEvent.click(confirmButton!)
    fireEvent.click(confirmButton!)

    await waitFor(() => {
      expect(mocks.emptyTrash).toHaveBeenCalledTimes(1)
    })
  })

  it("shows a specific error for empty import files", async () => {
    const errorSpy = vi.spyOn(notification, "error")

    renderPromptBody()
    const emptyFile = {
      name: "empty.json",
      text: vi.fn(async () => "   ")
    } as unknown as File

    fireEvent.change(screen.getByTestId("prompts-import-file"), {
      target: { files: [emptyFile] }
    })

    await waitFor(() => {
      expect(mocks.importPromptsV2).not.toHaveBeenCalled()
    })
    await waitFor(() => {
      expect(errorSpy).toHaveBeenCalled()
    })
    const errorCalls = errorSpy.mock.calls.map((call) =>
      JSON.stringify(call?.[0] || {})
    )
    expect(
      errorCalls.some((call) => call.includes("File is empty"))
    ).toBe(true)
    errorSpy.mockRestore()
  })

  it("shows a specific error for malformed JSON imports", async () => {
    const errorSpy = vi.spyOn(notification, "error")

    renderPromptBody()
    const badJsonFile = {
      name: "broken.json",
      text: vi.fn(async () => '{"prompts":[}')
    } as unknown as File

    fireEvent.change(screen.getByTestId("prompts-import-file"), {
      target: { files: [badJsonFile] }
    })

    await waitFor(() => {
      expect(mocks.importPromptsV2).not.toHaveBeenCalled()
    })
    await waitFor(() => {
      expect(errorSpy).toHaveBeenCalled()
    })
    const errorCalls = errorSpy.mock.calls.map((call) =>
      JSON.stringify(call?.[0] || {})
    )
    expect(
      errorCalls.some((call) => call.includes("Invalid JSON"))
    ).toBe(true)
    errorSpy.mockRestore()
  })

  it("shows a specific error for invalid import schema", async () => {
    const errorSpy = vi.spyOn(notification, "error")

    renderPromptBody()
    const wrongSchemaFile = {
      name: "wrong-schema.json",
      text: vi.fn(async () => '{"foo":"bar"}')
    } as unknown as File

    fireEvent.change(screen.getByTestId("prompts-import-file"), {
      target: { files: [wrongSchemaFile] }
    })

    await waitFor(() => {
      expect(mocks.importPromptsV2).not.toHaveBeenCalled()
    })
    await waitFor(() => {
      expect(errorSpy).toHaveBeenCalled()
    })
    const errorCalls = errorSpy.mock.calls.map((call) =>
      JSON.stringify(call?.[0] || {})
    )
    expect(
      errorCalls.some((call) => call.includes("File format not recognized"))
    ).toBe(true)
    errorSpy.mockRestore()
  })

  it("filters copilot prompts by search text", async () => {
    state.privateMode = false
    mocks.getAllCopilotPrompts.mockResolvedValue([
      { key: "summary", prompt: "Summarize text: {text}" },
      { key: "translate", prompt: "Translate to French: {text}" },
      { key: "custom", prompt: "Rewrite as concise bullets: {text}" }
    ])

    renderPromptBody(["/prompts?tab=copilot"])

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("3")
    })

    fireEvent.change(screen.getByTestId("copilot-search"), {
      target: { value: "french" }
    })

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })
  })

  it("shows dismissible help on the copilot prompts tab", async () => {
    renderPromptBody(["/prompts?tab=copilot"])

    const help = await screen.findByTestId("prompts-copilot-help")
    expect(help).toHaveTextContent("Copilot prompts")
    expect(help).toHaveTextContent(
      "browser-local quick-action templates"
    )

    fireEvent.click(screen.getByTestId("prompts-copilot-help-dismiss"))

    expect(screen.queryByTestId("prompts-copilot-help")).not.toBeInTheDocument()
    expect(window.localStorage.getItem(COPILOT_HELP_STORAGE_KEY)).toBe("true")
  })

  it("keeps copilot help dismissed after reload", async () => {
    window.localStorage.setItem(COPILOT_HELP_STORAGE_KEY, "true")

    renderPromptBody(["/prompts?tab=copilot"])

    await screen.findByTestId("prompt-location-search")
    expect(screen.queryByTestId("prompts-copilot-help")).not.toBeInTheDocument()
  })

  it("copies a copilot prompt into custom drawer defaults", async () => {
    state.privateMode = false
    mocks.getAllCopilotPrompts.mockResolvedValue([
      { key: "summary", prompt: "Summarize this text: {text}" }
    ])

    renderPromptBody(["/prompts?tab=copilot"])

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("copilot-action-copy-custom-summary"))

    await waitFor(() => {
      expect(screen.getByTestId("prompt-full-page-editor")).toBeInTheDocument()
    })
    expect(screen.getByTestId("full-editor-name")).toHaveValue(
      "Copilot: summary"
    )
  })

  it("copies copilot prompt text to clipboard", async () => {
    state.privateMode = false
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(globalThis.navigator, "clipboard", {
      configurable: true,
      value: { writeText }
    })

    mocks.getAllCopilotPrompts.mockResolvedValue([
      { key: "translate", prompt: "Translate to English: {text}" }
    ])

    renderPromptBody(["/prompts?tab=copilot"])

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("copilot-action-copy-clipboard-translate"))

    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith("Translate to English: {text}")
    })
  })

  it("shows copilot placeholder helper state and enforces validator before save", async () => {
    state.privateMode = false
    mocks.getAllCopilotPrompts.mockResolvedValue([
      { key: "custom", prompt: "Prompt without placeholder" }
    ])

    renderPromptBody(["/prompts?tab=copilot"])

    await waitFor(() => {
      expect(screen.getByTestId("table-row-count")).toHaveTextContent("1")
    })

    fireEvent.click(screen.getByTestId("copilot-action-edit-custom"))
    expect(screen.getByTestId("copilot-text-placeholder-status")).toHaveTextContent(
      "missing placeholder"
    )

    fireEvent.click(screen.getByTestId("copilot-edit-save"))

    await waitFor(() => {
      expect(mocks.setAllCopilotPrompts).not.toHaveBeenCalled()
    })

    fireEvent.change(screen.getByTestId("copilot-edit-prompt-input"), {
      target: { value: "Now includes {text}" }
    })

    await waitFor(() => {
      expect(screen.getByTestId("copilot-text-placeholder-status")).toHaveTextContent(
        "placeholder detected"
      )
    })

    fireEvent.click(screen.getByTestId("copilot-edit-save"))

    await waitFor(() => {
      expect(mocks.setAllCopilotPrompts).toHaveBeenCalledWith([
        {
          key: "custom",
          prompt: "Now includes {text}"
        }
      ])
    })
  })

  it("keeps copilot edit control focus styles and minimum touch target classes", async () => {
    state.privateMode = false
    mocks.getAllCopilotPrompts.mockResolvedValue([
      { key: "custom", prompt: "Prompt with {text}" }
    ])

    renderPromptBody(["/prompts?tab=copilot"])

    const editButton = await screen.findByTestId("copilot-action-edit-custom")
    expect(editButton.className).toContain("focus:ring-2")
    expect(editButton.className).toContain("focus:ring-primary")
    expect(editButton.className).toContain("min-h-8")
    expect(editButton.className).toContain("min-w-8")
  })

  it("saves a new prompt as a clean editor and Back returns to the library", async () => {
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(false)
    renderPromptBody(["/prompts?new=1"])
    const editor = await screen.findByTestId("prompt-full-page-editor")
    fireEvent.change(screen.getByTestId("full-editor-name"), { target: { value: "Pirate helper" } })
    fireEvent.change(screen.getByTestId("full-editor-system-prompt"), { target: { value: "Talk like a pirate." } })
    fireEvent.click(screen.getByTestId("full-editor-save"))
    await waitFor(() => expect(screen.getByTestId("prompt-location-search")).toHaveTextContent("edit=saved-id"))
    expect(editor).not.toBeInTheDocument()
    fireEvent.click(within(screen.getByTestId("prompt-full-page-editor")).getByRole("button", { name: "Back to Prompts" }))
    await waitFor(() => expect(screen.queryByTestId("prompt-full-page-editor")).not.toBeInTheDocument())
    expect(confirm).not.toHaveBeenCalled()
    expect(screen.getByTestId("prompt-location-search")).toBeEmptyDOMElement()
    confirm.mockRestore()
  })

  it("opens keyboard shortcuts help from button and from '?' shortcut", async () => {
    renderPromptBody()

    fireEvent.click(screen.getByTestId("prompts-shortcuts-help-button"))
    expect(
      await screen.findByText("Keyboard shortcuts")
    ).toBeInTheDocument()
    expect(screen.getByText("Create new prompt")).toBeInTheDocument()
    expect(screen.getByText("Open shortcut help")).toBeInTheDocument()

    fireEvent.keyDown(document, { key: "Escape", code: "Escape" })
    fireEvent.keyDown(document, { key: "?", code: "Slash", shiftKey: true })
    expect(await screen.findByText("Keyboard shortcuts")).toBeInTheDocument()
  })
})
