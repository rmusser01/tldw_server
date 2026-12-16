import React from "react"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { NotesDockPanel } from "../NotesDockPanel"
import { useNotesDockStore } from "@/store/notes-dock"
import { getQueryClient } from "@/services/query-client"
import { resolveServicePromptScope } from "@/services/service-prompts"

const {
  mockBgRequest,
  mockNavigate,
  stableTranslate,
  stableMessageApi
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockNavigate: vi.fn(),
  stableTranslate: (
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
  },
  stableMessageApi: {
    error: vi.fn(),
    success: vi.fn(),
    warning: vi.fn(),
    info: vi.fn()
  }
}))

const dockAuthority = vi.hoisted(() => ({
  userId: 1,
  serverUrl: "https://notes.example.test",
  initialize: vi.fn(async () => undefined),
  ensureConfig: vi.fn<() => Promise<import("@/services/tldw/TldwApiClient").TldwConfig>>(),
  currentUser: vi.fn<() => Promise<{ id: number; is_active: boolean }>>(),
  watches: new Set<{ tldwConfig: (value: { newValue?: unknown }) => void }>()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: {
  initialize: dockAuthority.initialize, ensureConfigForRequest: dockAuthority.ensureConfig
} }))
vi.mock("@/services/tldw/TldwAuth", () => ({ tldwAuth: { getCurrentUser: dockAuthority.currentUser } }))
vi.mock("@/services/tldw/deployment-mode", () => ({ isHostedTldwDeployment: () => false }))
vi.mock("@/utils/safe-storage", () => ({ createSafeStorage: () => ({
  get: vi.fn(async () => null), set: vi.fn(async () => undefined), remove: vi.fn(async () => undefined),
  watch: (watcher: { tldwConfig: (value: { newValue?: unknown }) => void }) => { dockAuthority.watches.add(watcher) },
  unwatch: (watcher: { tldwConfig: (value: { newValue?: unknown }) => void }) => { dockAuthority.watches.delete(watcher) }
}) }))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: stableTranslate
  })
}))

vi.mock("react-router-dom", () => ({
  useNavigate: () => mockNavigate
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasNotes: true },
    loading: false
  })
}))

vi.mock("@/services/background-proxy", () => ({
  bgRequest: mockBgRequest
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => stableMessageApi
}))

class ResizeObserverMock {
  observe() {}
  unobserve() {}
  disconnect() {}
}

describe("NotesDockPanel stage 4 cross-surface cache sync", () => {
  beforeEach(async () => {
    vi.clearAllMocks()
    dockAuthority.watches.clear()
    dockAuthority.ensureConfig.mockResolvedValue({ serverUrl: dockAuthority.serverUrl, authMode: "multi-user", accessToken: "fixture-token" })
    dockAuthority.currentUser.mockResolvedValue({ id: dockAuthority.userId, is_active: true })
    const requestScope = await resolveServicePromptScope()
    vi.stubGlobal("ResizeObserver", ResizeObserverMock as any)

    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string; headers?: Record<string, string> }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/?limit=")) {
        return { items: [], pagination: { total_items: 0, total_pages: 1 } }
      }
      // PUT /notes/{id} takes the version as the expected-version header (R2-XS-03).
      if (path === "/api/v1/notes/101" && method === "PUT" && request.headers?.["expected-version"] === "2") {
        return {
          id: 101,
          title: "Dock note",
          content: "Updated dock content",
          keywords: ["research"],
          version: 3
        }
      }
      return {}
    })

    useNotesDockStore.setState({
      isOpen: true,
      position: { x: 24, y: 80 },
      size: { width: 640, height: 520 },
      notes: [
        {
          localId: "local-1",
          requestScope,
          id: 101,
          title: "Dock note",
          content: "Updated dock content",
          keywords: ["research"],
          version: 2,
          snapshot: {
            title: "Dock note",
            content: "Old content",
            keywords: ["research"],
            version: 2
          },
          isDirty: true
        }
      ],
      activeNoteId: "local-1"
    })
  })

  afterEach(() => {
    useNotesDockStore.setState({
      isOpen: false,
      notes: [],
      activeNoteId: null
    })
    vi.unstubAllGlobals()
  })

  it("explains an archive scope change without exposing server details", async () => {
    mockBgRequest.mockRejectedValue({
      status: 412,
      details: { detail: { code: "request_config_scope_changed", message: "private detail" } }
    })
    render(<NotesDockPanel />)
    await waitFor(() => expect(stableMessageApi.error).toHaveBeenCalledWith(
      "Could not load notes. The active server or account changed. Reopen the page and try again."
    ))
  })

  it("keeps the draft and suggests checking Notes after an uncertain save", async () => {
    mockBgRequest.mockImplementation(async ({ method }) => {
      if (method === "PUT") throw new Error("private detail")
      return { items: [] }
    })
    render(<NotesDockPanel />)
    fireEvent.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(stableMessageApi.error).toHaveBeenCalledWith(
      "Could not confirm the note was saved. Check Notes before trying again."
    ))
    expect(useNotesDockStore.getState().notes[0].isDirty).toBe(true)
    expect(stableMessageApi.success).not.toHaveBeenCalled()
  })

  it("invalidates notes queries after successful dock save", async () => {
    const invalidateSpy = vi
      .spyOn(getQueryClient(), "invalidateQueries")
      .mockResolvedValue(undefined as any)

    render(<NotesDockPanel />)
    fireEvent.click(screen.getByRole("button", { name: "Update" }))

    await waitFor(() => {
      expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ["notes"] })
    })
    invalidateSpy.mockRestore()
  })

  it("sends the note version as the expected-version header the server requires (R2-XS-03)", async () => {
    render(<NotesDockPanel />)
    fireEvent.click(screen.getByRole("button", { name: "Update" }))

    await waitFor(() => {
      expect(mockBgRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          path: "/api/v1/notes/101",
          method: "PUT",
          headers: expect.objectContaining({ "expected-version": "2" })
        })
      )
    })
  })

  it("shows and clears a sync indicator while cache invalidation is in flight", async () => {
    let resolveInvalidate: (() => void) | null = null
    const invalidateSpy = vi
      .spyOn(getQueryClient(), "invalidateQueries")
      .mockImplementation(
        () =>
          new Promise<void>((resolve) => {
            resolveInvalidate = resolve
          }) as any
      )

    render(<NotesDockPanel />)
    expect(screen.getByText("research", { exact: true })).toHaveClass("text-caption")
    expect(screen.getByText("Unsaved changes")).toHaveClass("text-caption")
    fireEvent.click(screen.getByRole("button", { name: "Update" }))

    const indicator = await screen.findByTestId("notes-dock-sync-indicator")
    expect(indicator).toHaveTextContent("Syncing notes list...")
    expect(indicator).toHaveClass("text-caption")

    resolveInvalidate?.()
    await waitFor(() => {
      expect(screen.queryByTestId("notes-dock-sync-indicator")).not.toBeInTheDocument()
    })
    invalidateSpy.mockRestore()
  })
})
