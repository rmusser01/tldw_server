import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import NotesManagerPage from "../NotesManagerPage"
import { openNotesViewSelect } from "./notes-view-select-test-utils"

const clickSaveAndNew = async () => {
  fireEvent.click(screen.getByTestId("notes-overflow-menu-button"))
  fireEvent.click(await screen.findByRole("menuitem", { name: "Save & new" }))
}

const {
  mockBgRequest,
  mockMessageSuccess,
  mockMessageError,
  mockMessageWarning,
  mockMessageInfo,
  mockNavigate,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting,
  ownerFixture
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockMessageSuccess: vi.fn(),
  mockMessageError: vi.fn(),
  mockMessageWarning: vi.fn(),
  mockMessageInfo: vi.fn(),
  mockNavigate: vi.fn(),
  mockConfirmDanger: vi.fn(),
  mockGetSetting: vi.fn(),
  mockClearSetting: vi.fn(),
  ownerFixture: { real: false, token: `test.${btoa(JSON.stringify({ sub: "7" }))}.signature` }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?:
        | string
        | {
            defaultValue?: string
            [key: string]: unknown
          }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("react-router-dom", () => ({
  useNavigate: () => mockNavigate
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/context/demo-mode", () => ({
  useDemoMode: () => ({ demoEnabled: false })
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasNotes: true },
    loading: false
  })
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => mockConfirmDanger
}))

vi.mock("@/hooks/useAntdMessage", async (importOriginal) => {
  const { useAnnouncingMessage } = await importOriginal<typeof import("@/hooks/useAntdMessage")>()
  const messages = {
    success: mockMessageSuccess,
    error: mockMessageError,
    warning: mockMessageWarning,
    info: mockMessageInfo,
    loading: vi.fn(),
    open: vi.fn(),
    destroy: vi.fn()
  }
  return { useAntdMessage: () => useAnnouncingMessage(messages) }
})

vi.mock("@/services/note-keywords", () => ({
  getAllNoteKeywordStats: vi.fn(async () => []),
  searchNoteKeywords: vi.fn(async () => [])
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setHistory: vi.fn(),
      setMessages: vi.fn(),
      setHistoryId: vi.fn(),
      setServerChatId: vi.fn(),
      setServerChatState: vi.fn(),
      setServerChatTopic: vi.fn(),
      setServerChatClusterId: vi.fn(),
      setServerChatSource: vi.fn(),
      setServerChatExternalRef: vi.fn()
    })
}))

vi.mock("@/services/settings/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/settings/registry")>()
  return {
    ...actual,
    getSetting: mockGetSetting,
    clearSetting: mockClearSetting
  }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    getChat: vi.fn(async () => null),
    listChatMessages: vi.fn(async () => []),
    getCharacter: vi.fn(async () => null)
  }
}))

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: ({ onSelectNote }: { onSelectNote: (id: string) => void }) => (
    <button data-testid="notes-list-panel" onClick={() => onSelectNote("11")}>Open saved note</button>
  )
}))


// This page fixture starts with a verified owner; the interacting hook suite
// separately exercises pending discovery, identity changes, and permission loss.
vi.mock("@/hooks/useCanonicalConnectionConfig", () => {
  let config = { serverUrl: "https://notes.test", authMode: "multi-user", accessToken: ownerFixture.token }
  return { useCanonicalConnectionConfig: () => {
    if (config.accessToken !== ownerFixture.token) config = { ...config, accessToken: ownerFixture.token }
    return { config, loading: false }
  } }
})
vi.mock("../hooks/useNotesGraphAuthorityScope", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../hooks/useNotesGraphAuthorityScope")>()
  return { ...actual, useNotesGraphAuthorityScope: (options: Parameters<typeof actual.useNotesGraphAuthorityScope>[0]) =>
    ownerFixture.real ? actual.useNotesGraphAuthorityScope(options) : actual.createNotesGraphAuthorityScope("https://notes.test", 7) }
})
vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: { getCurrentUser: vi.fn(async () => ({ id: 7, is_active: true })) }
}))
vi.mock("@/hooks/useCallerCapabilities", () => {
  const capabilities = { monitoringAlerts: "allowed", userId: 7,
    refreshAfterForbidden: vi.fn(async () => undefined) }
  return { useCallerCapabilities: () => capabilities }
})

const renderPage = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  const page = () => (
    <LiveAnnouncer>
      <QueryClientProvider client={queryClient}>
        <NotesManagerPage />
      </QueryClientProvider>
    </LiveAnnouncer>
  )
  const view = render(page())
  return { ...view, rerenderPage: () => view.rerender(page()) }
}

const createCalls = () =>
  mockBgRequest.mock.calls.filter(([request]) => {
    const path = String(request?.path || "")
    const method = String(request?.method || "GET").toUpperCase()
    return path === "/api/v1/notes/" && method === "POST"
  })

const updateCalls = () =>
  mockBgRequest.mock.calls.filter(([request]) => {
    const path = String(request?.path || "")
    const method = String(request?.method || "GET").toUpperCase()
    return path === "/api/v1/notes/11" && method === "PUT"
  })

const seedBaseNotesMock = () => {
  mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
    const path = String(request.path || "")
    const method = String(request.method || "GET").toUpperCase()

    if (path.startsWith("/api/v1/notes/?")) {
      return {
        items: [],
        pagination: { total_items: 0, total_pages: 1 }
      }
    }

    if (path === "/api/v1/notes/" && method === "POST") {
      return {
        id: 11,
        version: 1,
        last_modified: "2026-02-18T11:00:00.000Z"
      }
    }

    if (path === "/api/v1/notes/11" && method === "GET") {
      return {
        id: 11,
        title: "Saved note",
        content: "Saved body",
        metadata: { keywords: [] },
        version: 1,
        last_modified: "2026-02-18T11:00:00.000Z"
      }
    }

    if (path === "/api/v1/notes/11" && method === "PUT") {
      return {
        id: 11,
        version: 2,
        last_modified: "2026-02-18T11:05:00.000Z"
      }
    }

    return {}
  })
}

describe("NotesManagerPage stage 47 save state and recovery", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    ownerFixture.real = false
    ownerFixture.token = `test.${btoa(JSON.stringify({ sub: "7" }))}.signature`
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
    seedBaseNotesMock()
  })

  it("preserves a dirty editor when the same verified account rotates its access token", async () => {
    ownerFixture.real = true
    const view = renderPage()
    await act(async () => {})
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), { target: { value: "Unsaved draft before refresh" } })
    ownerFixture.token = `test.${btoa(JSON.stringify({ sub: "7", exp: 2000000000 }))}.refreshed`
    act(() => window.dispatchEvent(new CustomEvent("tldw:config-updated", { detail: { authorityChanged: false } })))
    view.rerenderPage()
    await act(async () => {})
    expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Unsaved draft before refresh")
    expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "dirty")
    expect(createCalls()).toHaveLength(0)
  })

  it.each([false, true])("keeps a committed create through a benign event with token rotation=%s in the mounted Page", async rotateToken => {
    ownerFixture.real = true
    const original = mockBgRequest.getMockImplementation()!
    let acknowledge!: (value: unknown) => void
    const pending = new Promise(resolve => { acknowledge = resolve })
    mockBgRequest.mockImplementation(request => request.method === "POST" ? pending : original(request))
    const view = renderPage()
    await act(async () => {})
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), { target: { value: "Own draft" } })
    fireEvent.click(screen.getByTestId("notes-save-button"))
    await waitFor(() => expect(createCalls()).toHaveLength(1))
    if (rotateToken) ownerFixture.token = `test.${btoa(JSON.stringify({ sub: "7", exp: 2000000000 }))}.refreshed`
    act(() => window.dispatchEvent(new CustomEvent("tldw:config-updated", { detail: { authorityChanged: false } })))
    view.rerenderPage()
    await act(async () => { acknowledge({ id: 11, version: 1, last_modified: "2026-09-15T12:00:00Z" }) })
    await waitFor(() => expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "saved"))
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), { target: { value: "Updated own draft" } })
    fireEvent.click(screen.getByTestId("notes-save-button"))
    await waitFor(() => expect(updateCalls()).toHaveLength(1))
    expect(createCalls()).toHaveLength(1)
  })

  it("announces Saved for a loaded versioned Note and Unsaved changes after editing", async () => {
    renderPage()
    fireEvent.click(screen.getByText("Open saved note"))
    await waitFor(() => expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "saved"))
    expect(screen.getByTestId("notes-save-status")).toHaveTextContent("Saved")
    // Outcomes are announced from one polite region; the pill itself is not live (NS-06).
    expect(screen.getByTestId("notes-save-status-announcement")).toHaveAttribute("aria-live", "polite")
    expect(screen.getByTestId("notes-save-status-announcement")).toHaveTextContent("Saved")
    expect(screen.getByTestId("notes-editor-revision-meta")).toHaveTextContent("Version 1")
    expect(createCalls()).toHaveLength(0)
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: { value: "A new unsaved edit" }
    })
    expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "dirty")
    expect(screen.getByTestId("notes-save-status")).toHaveTextContent("Unsaved changes")
  })

  it.each([
    { action: "Save", status: "saved" },
    { action: "Edit during save", status: "dirty" },
    { action: "Open graph during save", status: null },
    { action: "Save & new", status: "idle" }
  ])("announces a completed save once after $action", async ({ action, status }) => {
    let resolveCreate: (value: unknown) => void = () => undefined
    const pendingCreate = new Promise((resolve) => {
      resolveCreate = resolve
    })

    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()

      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [],
          pagination: { total_items: 0, total_pages: 1 }
        }
      }

      if (path === "/api/v1/notes/" && method === "POST") {
        return pendingCreate
      }

      if (path === "/api/v1/notes/11" && method === "GET") {
        return {
          id: 11,
          title: "Pending save",
          content: "Body while save is pending",
          metadata: { keywords: [] },
          version: 1,
          last_modified: "2026-02-18T11:00:00.000Z"
        }
      }

      return {}
    })

    renderPage()

    fireEvent.change(screen.getByPlaceholderText("Title"), {
      target: { value: "Pending save" }
    })
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: { value: "Body while save is pending" }
    })

    // The pill is the one status (NS-06); there is no second feedback line.
    expect(screen.getByTestId("notes-save-status")).toHaveTextContent("Unsaved changes")
    expect(screen.queryByTestId("notes-save-feedback")).not.toBeInTheDocument()

    if (action === "Save & new") await clickSaveAndNew()
    else fireEvent.click(screen.getByTestId("notes-save-button"))

    await waitFor(() => {
      expect(screen.getByTestId("notes-save-status")).toHaveTextContent("Saving...")
    })
    expect(screen.getByTestId("notes-save-button")).toBeDisabled()

    fireEvent.click(screen.getByTestId("notes-save-button"))
    expect(createCalls()).toHaveLength(1)
    if (action === "Edit during save") {
      fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
        target: { value: "Newer edit while save is pending" }
      })
    }
    if (action === "Open graph during save") {
      await openNotesViewSelect()
      fireEvent.click(screen.getByTestId("notes-view-mode-graph"))
      expect(screen.queryByTestId("notes-save-status-announcement")).not.toBeInTheDocument()
    }

    resolveCreate({
      id: 11,
      version: 1,
      last_modified: "2026-02-18T11:00:00.000Z"
    })

    const appStatus = screen.getByTestId("live-announcer-polite")
    await waitFor(() => expect(appStatus).toHaveTextContent("Note created"))
    expect(appStatus.children).toHaveLength(1)
    if (status !== null) {
      await waitFor(() => expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", status))
      expect(screen.getByTestId("notes-save-status-announcement")).toBeEmptyDOMElement()
    }
  })

  it("keeps failed-save drafts editable and exposes a retry action", async () => {
    let createAttempt = 0
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()

      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [],
          pagination: { total_items: 0, total_pages: 1 }
        }
      }

      if (path === "/api/v1/notes/" && method === "POST") {
        createAttempt += 1
        if (createAttempt === 1) {
          throw new Error("Network unavailable")
        }
        return {
          id: 11,
          version: 1,
          last_modified: "2026-02-18T11:00:00.000Z"
        }
      }

      if (path === "/api/v1/notes/11" && method === "GET") {
        return {
          id: 11,
          title: "Recoverable draft",
          content: "Draft should stay visible",
          metadata: { keywords: [] },
          version: 1,
          last_modified: "2026-02-18T11:00:00.000Z"
        }
      }

      return {}
    })

    renderPage()

    fireEvent.change(screen.getByPlaceholderText("Title"), {
      target: { value: "Recoverable draft" }
    })
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: { value: "Draft should stay visible" }
    })
    fireEvent.click(screen.getByTestId("notes-save-button"))

    expect(await screen.findByTestId("notes-save-retry")).toBeInTheDocument()
    expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue(
      "Draft should stay visible"
    )
    // A network failure keeps a copy on this device and says so (NS-05).
    expect(screen.getByTestId("notes-save-issue")).toHaveAttribute("data-kind", "retrying")
    expect(screen.getByTestId("notes-save-issue")).toHaveTextContent(
      "Could not reach the server. A copy is kept on this device and saving will retry automatically."
    )

    fireEvent.click(screen.getByTestId("notes-save-retry"))

    await waitFor(() => {
      expect(createCalls()).toHaveLength(2)
    })
    await waitFor(() => {
      expect(screen.getByTestId("notes-save-status")).toHaveAttribute("data-state", "saved")
    })
    expect(screen.queryByTestId("notes-save-issue")).not.toBeInTheDocument()
  })

  it("shows a persistent conflict recovery action without replacing the local draft", async () => {
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()

      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [],
          pagination: { total_items: 0, total_pages: 1 }
        }
      }

      if (path === "/api/v1/notes/" && method === "POST") {
        return {
          id: 11,
          version: 1,
          last_modified: "2026-02-18T11:00:00.000Z"
        }
      }

      if (path === "/api/v1/notes/11" && method === "GET") {
        return {
          id: 11,
          title: "Conflict note",
          content: "Server body",
          metadata: { keywords: [] },
          version: 1,
          last_modified: "2026-02-18T11:00:00.000Z"
        }
      }

      if (path === "/api/v1/notes/11" && method === "PUT") {
        throw { status: 409, message: "Version conflict" }
      }

      return {}
    })

    renderPage()

    fireEvent.change(screen.getByPlaceholderText("Title"), {
      target: { value: "Conflict note" }
    })
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: { value: "Server body" }
    })
    fireEvent.click(screen.getByTestId("notes-save-button"))

    await waitFor(() => {
      expect(createCalls()).toHaveLength(1)
    })

    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
      target: { value: "Local conflicting edit" }
    })
    fireEvent.click(screen.getByTestId("notes-save-button"))

    // One conflict surface with explicit choices (NS-03).
    expect(await screen.findByTestId("notes-conflict-take-theirs")).toBeInTheDocument()
    expect(screen.getByTestId("notes-conflict-keep-mine")).toBeInTheDocument()
    expect(screen.getByTestId("notes-conflict-copy-mine")).toBeInTheDocument()
    expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue(
      "Local conflicting edit"
    )
    expect(updateCalls()).toHaveLength(1)
  })
})
