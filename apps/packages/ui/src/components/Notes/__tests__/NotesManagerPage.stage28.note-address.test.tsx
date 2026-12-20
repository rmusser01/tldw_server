/**
 * XP-05 (#3101, G18): the open note has an address, /notes?note=<id>.
 * Opening notes records them in browser history so Back and Forward move
 * between them, links open the note they name, /notes without a note
 * reopens the last note opened, and the page title names the note.
 */
import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from "react-router-dom"
import OptionNotes from "@/routes/option-notes"
import { createNotesGraphAuthorityScope } from "@/components/Notes/hooks/useNotesGraphAuthorityScope"
import { NOTES_OFFLINE_DRAFT_QUEUE_STORAGE_KEY, NOTES_OFFLINE_NEW_DRAFT_KEY } from "@/components/Notes/notes-manager-utils"
import { setTestViewportWidth } from "@/test-utils/viewportWidth"
import { tldwAuth, type UserInfo } from "@/services/tldw/TldwAuth"

// The web build's Next shim keys each location by router.asPath (pathname +
// search), so two visits to the same address share a key. Tests opt in.
const routerKeys = vi.hoisted(() => ({ shim: false }))
const draftPreparation = vi.hoisted(() => ({ confirm: null as null | (() => Promise<boolean>) }))
vi.mock("react-router-dom", async () => {
  const actual = await vi.importActual<typeof import("react-router-dom")>("react-router-dom")
  return {
    ...actual,
    useLocation: () => {
      const location = actual.useLocation()
      const shim = routerKeys.shim
      return React.useMemo(
        () => (shim ? { ...location, key: `${location.pathname}${location.search}` } : location),
        [location, shim]
      )
    }
  }
})

const {
  mockBgRequest,
  mockConfirmDanger,
  mockGetSetting,
  mockClearSetting,
  mockGetCurrentUser,
  canonicalBoundary
} = vi.hoisted(() => ({
  mockBgRequest: vi.fn(),
  mockConfirmDanger: vi.fn(),
  mockGetSetting: vi.fn(),
  mockClearSetting: vi.fn(),
  mockGetCurrentUser: vi.fn(async () => ({ id: 7, is_active: true })),
  canonicalBoundary: {
    storage: {} as Record<string, unknown>,
    getConfig: vi.fn(),
    useRealNotesList: false
  }
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValueOrOptions?: string | { defaultValue?: string; [key: string]: unknown }
    ) => {
      if (typeof defaultValueOrOptions === "string") return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue) return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("~/components/Layouts/Layout", () => ({
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>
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
  useServerCapabilities: () => ({ capabilities: { hasNotes: true }, loading: false })
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => mockConfirmDanger
}))

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({ success: vi.fn(), error: vi.fn(), warning: vi.fn(), info: vi.fn() })
}))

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
  return { ...actual, getSetting: mockGetSetting, clearSetting: mockClearSetting }
})

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: vi.fn(async () => undefined),
    getConfig: (...args: unknown[]) => canonicalBoundary.getConfig(...args),
    getChat: vi.fn(async () => null),
    listChatMessages: vi.fn(async () => []),
    getCharacter: vi.fn(async () => null)
  }
}))

vi.mock("@/components/Notes/NotesListPanel", async (importOriginal) => {
  const { default: NotesListPanel } = await importOriginal<typeof import("@/components/Notes/NotesListPanel")>()
  return { default: (props: React.ComponentProps<typeof NotesListPanel>) => canonicalBoundary.useRealNotesList ? (
    <NotesListPanel {...props} />
  ) : (
    <>
      <button type="button" data-testid="notes-list-panel" onClick={() => props.onSelectNote("11")}>
        Open Alpha
      </button>
      <button type="button" onClick={() => props.onSelectNote("12")}>Open Beta</button>
    </>
  ) }
})

// Canonical config, Notes owner and editor hooks are real; only I/O or confirmation completion is held.
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [canonicalBoundary.storage[key] ?? fallback, vi.fn()]
}))
vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: { getCurrentUser: mockGetCurrentUser }
}))

vi.mock("@/components/Notes/hooks/useNotesEditorState", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/Notes/hooks/useNotesEditorState")>()
  return {
    ...actual,
    useNotesEditorState: (...args: Parameters<typeof actual.useNotesEditorState>) => {
      const editor = actual.useNotesEditorState(...args)
      return {
        ...editor,
        confirmDiscardIfDirty: (...confirmationArgs: Parameters<typeof editor.confirmDiscardIfDirty>) =>
          draftPreparation.confirm ? draftPreparation.confirm() : editor.confirmDiscardIfDirty(...confirmationArgs)
      }
    }
  }
})

const token = (id: number, revision: number) =>
  `test.${btoa(JSON.stringify({ sub: String(id), revision }))}.signature`

const activeUser = (id: number): UserInfo => ({ id, username: `user-${id}`, is_active: true })

const NOTES: Record<string, { title: string; content: string }> = {
  "11": { title: "Alpha note", content: "Alpha body" },
  "12": { title: "Beta note", content: "Beta body" }
}

/** Shows the router's address and offers the browser's Back and Forward. */
const BrowserChrome = () => {
  const location = useLocation()
  const navigate = useNavigate()
  return (
    <>
      <output data-testid="harness-address">{`${location.pathname}${location.search}`}</output>
      <button type="button" onClick={() => navigate(-1)}>Browser Back</button>
      <button type="button" onClick={() => navigate(1)}>Browser Forward</button>
      <button type="button" onClick={() => navigate("/notes?new=1")}>Palette New note</button>
      <button
        type="button"
        onClick={() => {
          const params = new URLSearchParams(location.search)
          params.set("note", "12")
          navigate(`/notes?${params.toString()}`)
        }}>
        Open Beta via address
      </button>
    </>
  )
}

const renderNotesRoute = (initialEntries: string[]) => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, refetchOnWindowFocus: false }, mutations: { retry: false } }
  })
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={initialEntries} initialIndex={initialEntries.length - 1}>
        <BrowserChrome />
        <Routes>
          <Route path="/chat" element={<p>Chat page</p>} />
          <Route path="/notes" element={<OptionNotes />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>
  )
}

const address = () => screen.getByTestId("harness-address").textContent
/** Wait until the Notes owner is known and the list has been requested. */
const waitForNotesReady = async () => {
  await waitFor(() =>
    expect(
      mockBgRequest.mock.calls.some(([request]) => String(request?.path).startsWith("/api/v1/notes/?"))
    ).toBe(true)
  )
  await act(async () => {})
}
const editor = () =>
  screen.getByPlaceholderText("Write your note here... (Markdown supported)") as HTMLTextAreaElement

const seedLeftBehindDraft = () => {
  const draftKey = `${NOTES_OFFLINE_NEW_DRAFT_KEY}:left-behind`
  localStorage.setItem(
    `${NOTES_OFFLINE_DRAFT_QUEUE_STORAGE_KEY}:${createNotesGraphAuthorityScope("https://notes.test", 7)}`,
    JSON.stringify({
      [draftKey]: {
        key: draftKey, noteId: null, baseVersion: null, title: "", content: "Left-behind draft",
        keywords: [], metadata: null, backlinkConversationId: null, backlinkMessageId: null,
        // "conflict" keeps the queue from syncing it, so only the editor restore is under test.
        updatedAt: "2026-12-11T12:00:00Z", syncState: "conflict", lastError: null
      }
    })
  )
}

describe("Notes addresses (XP-05)", { timeout: 60_000 }, () => {
  beforeEach(() => {
    vi.clearAllMocks()
    draftPreparation.confirm = null
    mockGetCurrentUser.mockReset().mockResolvedValue(activeUser(7))
    canonicalBoundary.useRealNotesList = false
    localStorage.clear()
    document.title = "Options | tldw"
    canonicalBoundary.storage = {
      serverUrl: "https://notes.test",
      authMode: "multi-user",
      accessToken: token(7, 1),
      tldwConfig: {
        serverUrl: "https://notes.test",
        authMode: "multi-user",
        accessToken: token(7, 1),
        refreshToken: "refresh-one"
      }
    }
    canonicalBoundary.getConfig
      .mockReset()
      .mockImplementation(async () => canonicalBoundary.storage.tldwConfig)
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/?")) {
        return { items: [], pagination: { total_items: 0, total_pages: 1 } }
      }
      const detail = path.match(/^\/api\/v1\/notes\/(\d+)$/)
      if (detail && method === "GET" && NOTES[detail[1]]) {
        return {
          id: Number(detail[1]),
          ...NOTES[detail[1]],
          metadata: { keywords: [] },
          version: 1,
          last_modified: "2026-10-19T10:00:00.000Z"
        }
      }
      return {}
    })
  })

  it.each(["same account", "expired session", "different account"] as const)(
    "handles tab return when the result is %s",
    async (outcome) => {
      canonicalBoundary.useRealNotesList = true
      canonicalBoundary.storage = {
        serverUrl: "https://notes.test",
        authMode: "single-user",
        tldwConfig: { serverUrl: "https://notes.test", authMode: "single-user", authSource: "cookie-session" }
      }
      const originalRequest = mockBgRequest.getMockImplementation()!
      let accountId = 7
      const browseRequests = () => mockBgRequest.mock.calls.filter(([request]) =>
        String(request?.path).startsWith("/api/v1/notes/?")
      )
      mockBgRequest.mockImplementation(async (request) => {
        if (String(request.path).startsWith("/api/v1/notes/?") && accountId === 7) {
          return { items: [{ id: 11, ...NOTES["11"] }], pagination: { total_items: 1, total_pages: 1 } }
        }
        return originalRequest(request)
      })
      renderNotesRoute(["/notes?note=11"])
      const scroll = await screen.findByTestId("notes-results-scroll")
      const row = await within(scroll).findByText("Alpha note")
      await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
      const openEditor = editor()
      scroll.scrollTop = 125
      fireEvent.change(openEditor, { target: { value: "Alpha draft" } })
      const initialBrowseCount = browseRequests().length

      let finishCheck!: () => void
      const sessionCheck = new Promise<UserInfo>((resolve, reject) => {
        finishCheck = () => {
          if (outcome === "expired session") {
            reject(Object.assign(new Error("Session expired"), { status: 401 }))
            return
          }
          if (outcome === "different account") accountId = 8
          resolve(activeUser(accountId))
        }
      })
      const revalidate = vi.fn(() => sessionCheck)
      vi.mocked(tldwAuth.getCurrentUser).mockImplementation(async (options) =>
        options?.reuseRecentVerification === false
          ? revalidate()
          : activeUser(accountId)
      )
      if (outcome === "same account") {
        const visibility = vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden")
        act(() => document.dispatchEvent(new Event("visibilitychange")))
        visibility.mockReturnValue("visible")
        act(() => document.dispatchEvent(new Event("visibilitychange")))
        visibility.mockRestore()
      } else {
        act(() => window.dispatchEvent(new Event("focus")))
      }
      await waitFor(() => expect(revalidate).toHaveBeenCalledTimes(1))

      if (outcome === "same account") {
        expect(row).toBeInTheDocument()
        expect(editor()).toBe(openEditor)
      }
      await act(async () => finishCheck())

      if (outcome === "same account") {
        expect(within(scroll).getByText("Alpha note")).toBe(row)
        expect(screen.getByTestId("notes-results-scroll")).toBe(scroll)
        expect(scroll.scrollTop).toBe(125)
        expect(editor()).toBe(openEditor)
        expect(editor()).toHaveValue("Alpha draft")
        expect(address()).toBe("/notes?note=11")
        expect(browseRequests()).toHaveLength(initialBrowseCount)
      } else {
        await waitFor(() => expect(row).not.toBeInTheDocument())
        expect(screen.queryByDisplayValue("Alpha draft")).not.toBeInTheDocument()
        expect(screen.queryByDisplayValue("Alpha note")).not.toBeInTheDocument()
        expect(address()).toBe("/notes")
      }
    }
  )

  it("records each opened note in the address so Back and Forward move between them", async () => {
    renderNotesRoute(["/chat", "/notes"])
    await waitForNotesReady()

    fireEvent.click(screen.getByRole("button", { name: "Open Alpha" }))
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
    await waitFor(() => expect(address()).toBe("/notes?note=11"))

    fireEvent.click(screen.getByRole("button", { name: "Open Beta" }))
    await waitFor(() => expect(editor()).toHaveValue("Beta body"))
    await waitFor(() => expect(address()).toBe("/notes?note=12"))

    fireEvent.click(screen.getByRole("button", { name: "Browser Back" }))
    await waitFor(() => {
      expect(address()).toBe("/notes?note=11")
      expect(editor()).toHaveValue("Alpha body")
    })

    fireEvent.click(screen.getByRole("button", { name: "Browser Forward" }))
    await waitFor(() => {
      expect(address()).toBe("/notes?note=12")
      expect(editor()).toHaveValue("Beta body")
    })

    // The first note replaced the bare /notes entry, so Back from it leaves Notes.
    fireEvent.click(screen.getByRole("button", { name: "Browser Back" }))
    await waitFor(() => expect(address()).toBe("/notes?note=11"))
    fireEvent.click(screen.getByRole("button", { name: "Browser Back" }))
    await waitFor(() => expect(address()).toBe("/chat"))
  })

  it("opens the Tasks workspace a /notes?view=tasks link names (R2-TSK-01)", async () => {
    renderNotesRoute(["/notes?view=tasks"])

    expect(await screen.findByRole("region", { name: "Note tasks workspace" })).toBeInTheDocument()
    await waitForNotesReady()
    expect(address()).toContain("view=tasks")
    expect(screen.getByRole("region", { name: "Note tasks workspace" })).toBeInTheDocument()

    fireEvent.click(screen.getByTestId("notes-tasks-back"))
    await waitFor(() => expect(address()).not.toContain("view=tasks"))
  })

  it("opens the note a /notes?note=<id> link names", async () => {
    renderNotesRoute(["/notes?note=12"])

    await waitFor(() => expect(editor()).toHaveValue("Beta body"))
    expect(address()).toBe("/notes?note=12")
  })

  it("still opens source_ref_id links, and names the note with ?note= afterwards", async () => {
    renderNotesRoute(["/notes?source_ref_id=11"])

    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
    await waitFor(() => expect(address()).toBe("/notes?note=11"))
  })

  it("reopens the last note opened when /notes names no note", async () => {
    mockGetSetting.mockImplementation(async (setting: { key?: string }) =>
      String(setting?.key || "").startsWith("tldw:notesRecentOpened:")
        ? [{ id: "12", title: "Beta note" }, { id: "11", title: "Alpha note" }]
        : null
    )

    renderNotesRoute(["/notes"])

    await waitFor(() => expect(editor()).toHaveValue("Beta body"))
    await waitFor(() => expect(address()).toBe("/notes?note=12"))
  })

  it("drops the note from the address when a new note is started", async () => {
    renderNotesRoute(["/notes?note=11"])
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))

    fireEvent.keyDown(document.body, { key: "n", altKey: true })

    await waitFor(() => expect(editor()).toHaveValue(""))
    await waitFor(() => expect(address()).toBe("/notes"))
  })

  it("does not strand the new-note editor while initial owner verification completes", async () => {
    let releaseUser!: (user: { id: number; is_active: boolean }) => void
    const pendingUser = new Promise<{ id: number; is_active: boolean }>((resolve) => {
      releaseUser = resolve
    })
    mockGetCurrentUser.mockReturnValue(pendingUser)
    renderNotesRoute(["/notes"])
    const title = await screen.findByRole("textbox", { name: "Note title" })
    fireEvent.click(screen.getByRole("button", { name: "New note", exact: true }))

    await act(async () => {
      releaseUser({ id: 7, is_active: true })
      await pendingUser
    })
    await waitForNotesReady()
    await waitFor(() => expect(title).toBeEnabled())
    fireEvent.change(title, { target: { value: "Verified owner draft" } })
    expect(title).toHaveValue("Verified owner draft")
  })

  it("retires a pending draft preparation when its initially unverified owner changes", async () => {
    let releaseUser!: (user: { id: number; is_active: boolean }) => void
    let releaseConfirmation!: (allow: boolean) => void
    const pendingUser = new Promise<{ id: number; is_active: boolean }>((resolve) => {
      releaseUser = resolve
    })
    const pendingConfirmation = new Promise<boolean>((resolve) => {
      releaseConfirmation = resolve
    })
    mockGetCurrentUser.mockReturnValue(pendingUser)
    draftPreparation.confirm = () => pendingConfirmation
    renderNotesRoute(["/notes"])
    const title = await screen.findByRole("textbox", { name: "Note title" })
    fireEvent.click(screen.getByRole("button", { name: "New note", exact: true }))
    await waitFor(() => expect(title).toBeDisabled())
    try {
      await act(async () => {
        releaseUser({ id: 7, is_active: true })
        await pendingUser
      })
      await waitForNotesReady()
      await waitFor(() => expect(title).toBeEnabled())
      fireEvent.change(title, { target: { value: "Verified owner sentinel" } })
    } finally {
      draftPreparation.confirm = null
      await act(async () => releaseConfirmation(true))
    }
    expect(title).toHaveValue("Verified owner sentinel")
    expect(mockBgRequest.mock.calls.filter(([request]) =>
      String(request?.method || "GET").toUpperCase() !== "GET"
    )).toEqual([])
    draftPreparation.confirm = async () => true
    try {
      act(() => editor().focus())
      expect(title).not.toHaveFocus()
      fireEvent.click(screen.getByRole("button", { name: "New note", exact: true }))
      await waitFor(() => expect(title).toHaveFocus())
      expect(title).toBeEnabled()
      expect(title).toHaveValue("")
    } finally {
      draftPreparation.confirm = null
    }
  })

  it("keeps typing in the new note when /notes?new=1 is handled after the user started (R2-WRI-10)", async () => {
    let releaseUser!: (user: { id: number; is_active: boolean }) => void
    const pendingUser = new Promise<{ id: number; is_active: boolean }>((resolve) => {
      releaseUser = resolve
    })
    mockGetCurrentUser.mockReturnValue(pendingUser)
    renderNotesRoute(["/notes?new=1"])
    await waitFor(() => expect(editor()).toBeEnabled())
    fireEvent.change(editor(), { target: { value: "Typed before the owner was known" } })

    await act(async () => {
      releaseUser({ id: 7, is_active: true })
      await pendingUser
    })
    await waitForNotesReady()
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 100))
    })

    expect(editor()).toHaveValue("Typed before the owner was known")
    await waitFor(() => expect(address()).toBe("/notes"))
  })

  it("leaves focus in the note body the user clicked before /notes?new=1 is handled (R2-WRI-10)", async () => {
    let releaseUser!: (user: { id: number; is_active: boolean }) => void
    const pendingUser = new Promise<{ id: number; is_active: boolean }>((resolve) => {
      releaseUser = resolve
    })
    mockGetCurrentUser.mockReturnValue(pendingUser)
    renderNotesRoute(["/notes?new=1"])
    await waitFor(() => expect(editor()).toBeEnabled())
    act(() => editor().focus())

    await act(async () => {
      releaseUser({ id: 7, is_active: true })
      await pendingUser
    })
    await waitForNotesReady()
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 100))
    })

    expect(editor()).toHaveFocus()
    await waitFor(() => expect(address()).toBe("/notes"))
  })

  it("still starts another new note when asked again while typing an unsaved one (R2-WRI-10)", async () => {
    renderNotesRoute(["/notes?new=1"])
    await waitForNotesReady()
    await waitFor(() => expect(address()).toBe("/notes"))
    fireEvent.change(editor(), { target: { value: "First draft text" } })

    fireEvent.click(screen.getByRole("button", { name: "Palette New note" }))

    await waitFor(() => expect(editor()).toHaveValue(""))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Note title" })).toHaveFocus())
  })

  it("returns focus to the inspector toggle when the inspector closes itself (R2-VIS-02)", async () => {
    renderNotesRoute(["/notes?note=11"])
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
    fireEvent.click(screen.getByRole("button", { name: "Toggle note inspector" }))

    fireEvent.click(screen.getByRole("button", { name: "Hide inspector" }))

    await waitFor(() => expect(screen.getByRole("button", { name: "Toggle note inspector" })).toHaveFocus())
  })

  it("keeps the Inspector closed on a plain note and remembers it once opened (R2-WRI-04)", async () => {
    const view = renderNotesRoute(["/notes?note=11"])
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
    expect(screen.queryByTestId("notes-inspector-rail")).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Toggle note inspector" }))
    expect(screen.getByTestId("notes-inspector-rail")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Reconcile now" })).not.toBeInTheDocument()
    expect(screen.queryByTestId("notes-inspector-tab-sources")).not.toBeInTheDocument()

    view.unmount()
    renderNotesRoute(["/notes?note=12"])
    await waitFor(() => expect(editor()).toHaveValue("Beta body"))
    expect(screen.getByTestId("notes-inspector-rail")).toBeInTheDocument()
  })

  const seedOpenTask = () => {
    const base = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      if (/^\/api\/v1\/notes\/11\/tasks/.test(String(request.path || ""))) {
        return {
          tasks: [{ id: "t1", note_id: "11", text: "Call back", status: "open", metadata: {}, projection_status: "unprojected", version: 1 }],
          reconciliation: { status: "clean" }
        }
      }
      return base(request)
    })
  }

  describe("Inspector auto-open at 1440 (RN-MOB-01)", () => {
    setTestViewportWidth(1440)
    it("opens beside the body for a note with tasks", async () => {
      seedOpenTask()
      renderNotesRoute(["/notes?note=11"])
      expect(await screen.findByTestId("notes-inspector-rail")).toBeInTheDocument()
    })
  })

  describe("Inspector auto-open at 1024 (RN-MOB-01)", () => {
    setTestViewportWidth(1024)
    it("stays closed for a note with tasks until the user opens it", async () => {
      seedOpenTask()
      renderNotesRoute(["/notes?note=11"])
      await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
      await waitFor(() => expect(mockBgRequest.mock.calls.some(([r]) => /notes\/11\/tasks/.test(String(r.path)))).toBe(true))
      await act(async () => {})
      expect(screen.queryByTestId("notes-inspector-rail")).not.toBeInTheDocument()
      fireEvent.click(screen.getByRole("button", { name: "Toggle note inspector" }))
      expect(await screen.findByTestId("notes-inspector-rail")).toBeInTheDocument()
    })
  })

  it.each([
    ["/notes?new=1", ""],
    ["/notes?note=12", "Beta body"]
  ])("opens what %s asks for, not a new draft left from the last visit (R2-WRI-07)", async (url, expected) => {
    seedLeftBehindDraft()

    renderNotesRoute([url])
    await waitForNotesReady()
    if (expected) await waitFor(() => expect(editor()).toHaveValue(expected))
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 100))
    })

    expect(editor()).toHaveValue(expected)
  })

  it("starts a new note at /notes?new=1 instead of reopening the last note (XP-06)", async () => {
    mockGetSetting.mockImplementation(async (setting: { key?: string }) => {
      const key = String(setting?.key || "")
      if (key.startsWith("tldw:notesRecentOpened:")) return [{ id: "12", title: "Beta note" }]
      if (key === "tldw:lastNoteId") return "11"
      return null
    })

    renderNotesRoute(["/chat", "/notes?new=1"])
    await waitForNotesReady()

    await waitFor(() => expect(address()).toBe("/notes"))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Note title" })).toHaveFocus())
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50))
    })
    expect(editor()).toHaveValue("")
    const openedNotes = mockBgRequest.mock.calls
      .map(([request]) => String(request?.path || ""))
      .filter((path) => /^\/api\/v1\/notes\/\d+$/.test(path))
    expect(openedNotes).toEqual([])
    // The request is consumed: Back returns to the chat page.
    fireEvent.click(screen.getByRole("button", { name: "Browser Back" }))
    await waitFor(() => expect(address()).toBe("/chat"))
  })

  it("starts a new note when the palette asks while a note is open (XP-06)", async () => {
    renderNotesRoute(["/notes?note=11"])
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))

    fireEvent.click(screen.getByRole("button", { name: "Palette New note" }))

    await waitFor(() => expect(editor()).toHaveValue(""))
    await waitFor(() => expect(address()).toBe("/notes"))
    await waitFor(() => expect(screen.getByRole("textbox", { name: "Note title" })).toHaveFocus())
  })

  it("names the open note in the page title", async () => {
    renderNotesRoute(["/notes?note=11"])

    await waitFor(() => expect(document.title).toBe("Alpha note · Notes | tldw"))
  })
})

describe.each([
  ["router keys", false],
  ["web shim keys (pathname + search)", true]
])("New note requests (XP-06) with %s", { timeout: 60_000 }, (_label, shim) => {
  beforeEach(() => {
    routerKeys.shim = shim
    vi.clearAllMocks()
    draftPreparation.confirm = null
    mockGetCurrentUser.mockReset().mockResolvedValue({ id: 7, is_active: true })
    localStorage.clear()
    canonicalBoundary.storage = {
      serverUrl: "https://notes.test",
      authMode: "multi-user",
      accessToken: token(7, 1),
      tldwConfig: {
        serverUrl: "https://notes.test",
        authMode: "multi-user",
        accessToken: token(7, 1),
        refreshToken: "refresh-one"
      }
    }
    canonicalBoundary.getConfig
      .mockReset()
      .mockImplementation(async () => canonicalBoundary.storage.tldwConfig)
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()
      if (path.startsWith("/api/v1/notes/?")) {
        return { items: [], pagination: { total_items: 0, total_pages: 1 } }
      }
      const detail = path.match(/^\/api\/v1\/notes\/(\d+)$/)
      if (detail && method === "GET" && NOTES[detail[1]]) {
        return {
          id: Number(detail[1]),
          ...NOTES[detail[1]],
          metadata: { keywords: [] },
          version: 1,
          last_modified: "2026-10-19T10:00:00.000Z"
        }
      }
      return {}
    })
  })
  afterEach(() => {
    routerKeys.shim = false
  })

  const settle = () =>
    act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 300))
    })
  const writes = () =>
    mockBgRequest.mock.calls
      .map(([request]) => request as { method?: string; path?: string })
      .filter((request) => String(request?.method || "GET").toUpperCase() !== "GET")

  it("starts a second new note during the same visit", async () => {
    renderNotesRoute(["/notes?note=11"])
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))

    fireEvent.click(screen.getByRole("button", { name: "Palette New note" }))
    await waitFor(() => expect(address()).toBe("/notes"))
    await waitFor(() => expect(editor()).toHaveValue(""))

    const title = screen.getByRole("textbox", { name: "Note title" })
    await waitFor(() => expect(title).toHaveFocus())
    act(() => editor().focus())
    fireEvent.click(screen.getByRole("button", { name: "Palette New note" }))

    // The second request starts another draft (its title takes focus) and leaves the address.
    await waitFor(() => expect(title).toHaveFocus())
    await waitFor(() => expect(address()).toBe("/notes"))
    expect(editor()).toHaveValue("")
  })

  it("opens a note after New note instead of starting another draft", async () => {
    renderNotesRoute(["/notes?note=11"])
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
    fireEvent.click(screen.getByRole("button", { name: "Palette New note" }))
    await waitFor(() => expect(address()).toBe("/notes"))
    fireEvent.click(screen.getByRole("button", { name: "Palette New note" }))
    await settle()
    expect(address()).toBe("/notes")

    fireEvent.click(screen.getByRole("button", { name: "Open Beta via address" }))

    await waitFor(() => expect(editor()).toHaveValue("Beta body"))
    await settle()
    expect(editor()).toHaveValue("Beta body")
    expect(address()).toBe("/notes?note=12")
  })

  it("never carries a new-note request into the address of an opened note", async () => {
    renderNotesRoute(["/notes?new=1&note=12"])

    await waitFor(() => expect(editor()).toHaveValue("Beta body"))
    await waitFor(() => expect(address()).toBe("/notes?note=12"))
    await settle()
    expect(editor()).toHaveValue("Beta body")
  })

  it("keeps the open note in the address when the user stays on unsaved changes", async () => {
    const answerGet = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(async (request: { path?: string; method?: string }) => {
      if (String(request.method || "GET").toUpperCase() !== "GET" && String(request.path).startsWith("/api/v1/notes/11")) {
        throw Object.assign(new Error("Service unavailable"), { status: 503 })
      }
      return answerGet(request)
    })
    renderNotesRoute(["/notes?note=11"])
    await waitFor(() => expect(editor()).toHaveValue("Alpha body"))
    await waitFor(() => expect(address()).toBe("/notes?note=11"))
    fireEvent.change(editor(), { target: { value: "Alpha body, edited" } })

    fireEvent.click(screen.getByRole("button", { name: "Palette New note" }))
    // The save fails, so the page asks; the user stays on the note. The ask
    // comes about 2 s after the click locally (the page's renders are slow in
    // jsdom), past the 1 s default on slower CI runners.
    fireEvent.click(await screen.findByRole("button", { name: "Stay on this note" }, { timeout: 5000 }))

    await waitFor(() => expect(address()).toBe("/notes?note=11"))
    await settle()
    expect(editor()).toHaveValue("Alpha body, edited")
    expect(address()).toBe("/notes?note=11")
    expect(writes().every((request) => String(request.path).startsWith("/api/v1/notes/11"))).toBe(true)
  })
})
