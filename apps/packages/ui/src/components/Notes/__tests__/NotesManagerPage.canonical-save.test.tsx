import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import NotesManagerPage from "../NotesManagerPage"
import { applyRefreshRotation } from "@/services/tldw/single-user-credential"
import type { TldwConfig } from "@/services/tldw/TldwApiClient"
import { Link, MemoryRouter, Route, Routes } from "react-router-dom"
import OptionNotes from "@/routes/option-notes"
import { getFlashcardSourceMeta } from "@/components/Flashcards/utils/source-reference"
import { Modal } from "antd"
import { tldwAuth } from "@/services/tldw/TldwAuth"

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
  canonicalBoundary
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
  canonicalBoundary: {
    storage: {} as Record<string, unknown>,
    getConfig: vi.fn(),
    userId: 7,
    editor: null as ReturnType<
      typeof import("../hooks/useNotesEditorState").useNotesEditorState
    > | null,
    editorRenders: 0,
  }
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
      if (typeof defaultValueOrOptions === "string")
        return defaultValueOrOptions
      if (defaultValueOrOptions?.defaultValue)
        return defaultValueOrOptions.defaultValue
      return key
    }
  })
}))

vi.mock("react-router-dom", async (importOriginal) => ({
  ...await importOriginal<typeof import("react-router-dom")>(),
  useNavigate: () => mockNavigate
}))

vi.mock("~/components/Layouts/Layout", () => ({
  default: ({ children }: { children: React.ReactNode }) => <>{children}</>
}))

vi.mock("../hooks/useNotesEditorState", async (original) => {
  const actual =
    await original<typeof import("../hooks/useNotesEditorState")>();
  return {
    ...actual,
    useNotesEditorState: (
      deps: import("../hooks/useNotesEditorState").UseNotesEditorStateDeps,
    ) => {
      const owner = actual.useNotesEditorState(deps);
      canonicalBoundary.editor = owner;
      canonicalBoundary.editorRenders += 1;
      return owner;
    },
  };
});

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

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({
    success: mockMessageSuccess,
    error: mockMessageError,
    warning: mockMessageWarning,
    info: mockMessageInfo
  })
}))

vi.mock("@/services/note-keywords", () => ({
  getAllNoteKeywordStats: vi.fn(async () => []),
  searchNoteKeywords: vi.fn(async () => [])
}))

vi.mock("@/store/option", () => ({
  useStoreMessageOption: (
    selector: (state: Record<string, unknown>) => unknown
  ) =>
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
  const actual =
    await importOriginal<typeof import("@/services/settings/registry")>()
  return {
    ...actual,
    getSetting: mockGetSetting,
    clearSetting: mockClearSetting
  }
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

vi.mock("@/components/Notes/NotesListPanel", () => ({
  default: ({ onSelectNote }: { onSelectNote: (id: string) => void }) => (
    <><button data-testid="notes-list-panel" onClick={() => onSelectNote("11")}>
      Open saved note
    </button><button onClick={() => onSelectNote("12")}>Open next note</button></>
  )
}))

// The canonical config, Notes owner, and editor hooks are real. Only I/O is held.
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (key: string, fallback: unknown) => [
    canonicalBoundary.storage[key] ?? fallback,
    vi.fn()
  ]
}))
vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: {
    getCurrentUser: vi.fn(async () => ({
      id: canonicalBoundary.userId,
      is_active: true
    }))
  }
}))

const renderPage = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false }
    }
  })
  const page = () => (
    <QueryClientProvider client={queryClient}>
      <NotesManagerPage />
    </QueryClientProvider>
  )
  const view = render(page())
  return { ...view, rerenderPage: () => view.rerender(page()) }
}

const renderSourceRoute = (initialEntry = "/flashcards") => {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const source = (id: string) => getFlashcardSourceMeta({ source_ref_type: "note", source_ref_id: id })!.href!
  const page = () => <QueryClientProvider client={queryClient}>
    <MemoryRouter initialEntries={[initialEntry]}>
      <Link to={source("11")}>Open source eleven</Link>
      <Link to={source("12")}>Open source twelve</Link>
      <Link to="/notes">Close source</Link>
      <Routes><Route path="/flashcards" element={<p>Saved cards</p>} /><Route path="/notes" element={<OptionNotes />} /></Routes>
    </MemoryRouter>
  </QueryClientProvider>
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
  mockBgRequest.mockImplementation(
    async (request: {
      path?: string;
      method?: string;
      body?: Record<string, unknown>;
    }) => {
      const path = String(request.path || "")
      const method = String(request.method || "GET").toUpperCase()

      if (path.startsWith("/api/v1/notes/?")) {
        return {
          items: [],
          pagination: { total_items: 0, total_pages: 1 }
        }
      }

      if (path === "/api/v1/notes/capabilities")
        return { content_language: true };

      if (path === "/api/v1/notes/" && method === "POST") {
        return {
          ...request.body,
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
          ...request.body,
          id: 11,
          version: 2,
          last_modified: "2026-02-18T11:05:00.000Z"
        }
      }

      return {}
    }
  )
}

const token = (id: number, revision: number) =>
  `test.${btoa(JSON.stringify({ sub: String(id), revision }))}.signature`
const sourceConfig = (): TldwConfig => ({
  serverUrl: "https://notes.test",
  authMode: "multi-user",
  accessToken: token(7, 1),
  refreshToken: "refresh-one"
})
const rotation = (revision: number, overrides = {}) => ({
  version: 1,
  serverUrl: "https://notes.test",
  authMode: "multi-user",
  sourceAccessToken: token(7, 1),
  sourceRefreshToken: "refresh-one",
  accessToken: token(7, revision),
  refreshToken: `refresh-${revision}`,
  ...overrides
})
const currentConfig = () =>
  applyRefreshRotation(
    canonicalBoundary.storage.tldwConfig as TldwConfig,
    canonicalBoundary.storage.tldwRefreshRotation
  )
const deferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (error: Error) => void
  const promise = new Promise<T>((yes, no) => {
    resolve = yes
    reject = no
  })
  return { promise, resolve, reject }
}
const beginCreate = async () => {
  const original = mockBgRequest.getMockImplementation()!
  const create = deferred<unknown>()
  mockBgRequest.mockImplementation((request) =>
    request.method === "POST"
      ? createCalls().length === 1
        ? create.promise
        : Promise.reject(new Error("Separate queued retry unavailable"))
      : original(request),
  );
  const view = renderPage()
  await act(async () => {})
  fireEvent.change(
    screen.getByPlaceholderText("Write your note here... (Markdown supported)"),
    { target: { value: "Own draft" } }
  )
  fireEvent.click(screen.getByTestId("notes-save-button"))
  await waitFor(() => expect(createCalls()).toHaveLength(1))
  return { view, create }
}
const startHydration = (
  view: ReturnType<typeof renderPage>,
  record: unknown
) => {
  const configRead = deferred<TldwConfig>()
  canonicalBoundary.getConfig.mockReturnValueOnce(configRead.promise)
  canonicalBoundary.storage = {
    ...canonicalBoundary.storage,
    tldwRefreshRotation: record
  }
  act(() =>
    window.dispatchEvent(
      new CustomEvent("tldw:config-updated", {
        detail: { authorityChanged: false }
      })
    )
  )
  view.rerenderPage()
  return configRead
}
const acknowledgeCreate = async (
  create: ReturnType<typeof deferred<unknown>>
) => {
  await act(async () =>
    create.resolve({
      ...createCalls()[0][0].body,
      id: 11,
      version: 1,
      last_modified: "2026-09-15T12:00:00Z"
    })
  )
}

describe("Notes pending saves through actual canonical storage hydration", () => {
  afterEach(() => vi.restoreAllMocks())
  beforeEach(() => {
    vi.clearAllMocks()
    // Unsaved drafts now survive an unmount in the offline queue (#3102
    // NS-01); start every test without the previous test's drafts.
    localStorage.clear()
    canonicalBoundary.userId = 7
    vi.mocked(tldwAuth.getCurrentUser).mockReset().mockImplementation(async () => ({
      id: canonicalBoundary.userId,
      is_active: true
    } as Awaited<ReturnType<typeof tldwAuth.getCurrentUser>>))
    canonicalBoundary.storage = {
      serverUrl: "https://notes.test",
      authMode: "multi-user",
      accessToken: token(7, 1),
      tldwConfig: sourceConfig()
    }
    canonicalBoundary.getConfig
      .mockReset()
      .mockImplementation(async () => currentConfig())
    mockConfirmDanger.mockResolvedValue(true)
    mockGetSetting.mockResolvedValue(null)
    mockClearSetting.mockResolvedValue(undefined)
    seedBaseNotesMock()
  })

  it("keeps a draft editable but Save unavailable until its initial owner is verified", async () => {
    const owner = deferred<Awaited<ReturnType<typeof tldwAuth.getCurrentUser>>>()
    vi.spyOn(tldwAuth, "getCurrentUser").mockImplementation(() => owner.promise)
    renderPage()
    await act(async () => {})
    const content = screen.getByPlaceholderText("Write your note here... (Markdown supported)")
    fireEvent.change(content, { target: { value: "Draft awaiting its verified owner" } })

    expect(content).not.toHaveAttribute("readonly")
    expect(screen.getByTestId("notes-save-button")).toBeDisabled()
    expect(screen.getByTestId("notes-save-and-new-button")).toBeDisabled()
    expect(createCalls()).toHaveLength(0)
    expect(screen.getByTestId("notes-save-button")).toHaveAccessibleDescription("Saving is unavailable until your account is verified")
    expect(screen.getByTestId("notes-save-and-new-button")).toHaveAccessibleDescription("Saving is unavailable until your account is verified")

    await act(async () => {
      owner.resolve({ id: 7, is_active: true } as Awaited<ReturnType<typeof tldwAuth.getCurrentUser>>)
      await owner.promise
    })
    await waitFor(() => expect(screen.getByTestId("notes-save-button")).toBeEnabled())
    expect(content).toHaveValue("Draft awaiting its verified owner")
    fireEvent.click(screen.getByTestId("notes-save-button"))
    await waitFor(() => expect(createCalls()).toHaveLength(1))
    expect(createCalls()[0][0]).toMatchObject({
      body: expect.objectContaining({ content: "Draft awaiting its verified owner" }),
      headers: expect.objectContaining({ "X-TLDW-Expected-User-ID": "7" })
    })
  })

  it.each(["unavailable", "inactive"])("keeps Save unavailable when the initial owner is %s", async (state) => {
    const lookup = vi.spyOn(tldwAuth, "getCurrentUser")
    if (state === "unavailable") lookup.mockRejectedValue(new Error("Owner lookup unavailable"))
    else lookup.mockResolvedValue({ id: 7, is_active: false } as Awaited<ReturnType<typeof tldwAuth.getCurrentUser>>)
    renderPage()
    await act(async () => {})
    const content = screen.getByPlaceholderText("Write your note here... (Markdown supported)")
    fireEvent.change(content, { target: { value: "Keep this unowned draft" } })

    expect(screen.getByTestId("notes-save-button")).toBeDisabled()
    expect(screen.getByTestId("notes-save-and-new-button")).toBeDisabled()
    expect(content).toHaveValue("Keep this unowned draft")
    expect(createCalls()).toHaveLength(0)
  })

  it("opens an owned saved Flashcard Note source through the actual route even outside the list page", async () => {
    renderSourceRoute()
    fireEvent.click(screen.getByRole("link", { name: "Open source eleven" }))
    await waitFor(() => expect(mockBgRequest.mock.calls.map(([request]) => request.path)).toContain("/api/v1/notes/11"))
    await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Saved body"))
    const detail = mockBgRequest.mock.calls.find(([request]) => request.path === "/api/v1/notes/11" && request.method === "GET")![0]
    expect(detail.servicePromptConfig).toMatchObject({ serverUrl: "https://notes.test", expectedUserId: 7 })
    expect(detail.headers).toMatchObject({ "X-TLDW-Expected-User-ID": "7" })
    expect(createCalls()).toHaveLength(0)
  })

  it("disables the old editor and Save until a newly selected note loads", async () => {
    const original = mockBgRequest.getMockImplementation()!
    const next = deferred<unknown>()
    mockBgRequest.mockImplementation(request => request.path === '/api/v1/notes/12' ? next.promise : original(request))
    renderPage()
    await act(async () => {})
    fireEvent.click(screen.getByTestId('notes-list-panel'))
    const content = screen.getByPlaceholderText('Write your note here... (Markdown supported)')
    await waitFor(() => expect(content).toHaveValue('Saved body'))
    fireEvent.click(screen.getByRole('button', { name: 'Open next note' }))
    await waitFor(() => expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/v1/notes/12' })))
    expect(content).toHaveAttribute('readonly')
    expect(screen.getByTestId('notes-save-button')).toBeDisabled()
    await act(async () => { next.resolve({ id: 12, title: 'Next note', content: 'Next body', version: 1, last_modified: '2026-10-03T01:00:00Z' }); await next.promise })
    await waitFor(() => expect(content).toHaveValue('Next body'))
    expect(content).not.toHaveAttribute('readonly')
    fireEvent.change(content, { target: { value: 'Edit belongs to next note' } })
    fireEvent.click(screen.getByTestId('notes-save-button'))
    await waitFor(() => expect(mockBgRequest).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/v1/notes/12', method: 'PUT', body: expect.objectContaining({ content: 'Edit belongs to next note' }) })))
    expect(updateCalls()).toHaveLength(0)
  })

  it("reopens a direct Note source after reload and ignores the unrelated legacy last-note hint", async () => {
    mockGetSetting.mockResolvedValue("91")
    const first = renderSourceRoute("/notes?source_ref_id=11")
    await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Saved body"))
    first.unmount()
    renderSourceRoute("/notes?source_ref_id=11")
    await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Saved body"))
    expect(mockBgRequest.mock.calls.map(([request]) => request.path)).not.toContain("/api/v1/notes/91")
    expect(createCalls()).toHaveLength(0)
  })

  it("preserves the current dirty Note when source navigation cannot retain recovery", async () => {
    renderSourceRoute("/notes?source_ref_id=11");
    const input = await screen.findByPlaceholderText(
      "Write your note here... (Markdown supported)",
    );
    await waitFor(() => expect(input).toHaveValue("Saved body"));
    fireEvent.change(input, { target: { value: "Keep my unsaved edit" } });
    const storage = vi
      .spyOn(Object.getPrototypeOf(window.localStorage), "setItem")
      .mockImplementation(() => {
        throw new Error("Quota exceeded");
      });
    try {
      fireEvent.click(screen.getByRole("link", { name: "Open source twelve" }));
      await waitFor(() =>
        expect(canonicalBoundary.editor?.saveRecoveryNotice?.message).toContain(
          "Local draft storage failed",
        ),
      );
      expect(input).toHaveValue("Keep my unsaved edit");
      expect(canonicalBoundary.editor?.selectedId).toBe("11");
      expect(
        mockBgRequest.mock.calls.map(([request]) => request.path),
      ).not.toContain("/api/v1/notes/12");
    } finally {
      storage.mockRestore();
    }
  });

  it.each([
    ['a&b <tag> 😀 \n{"n":900719925474099312345,"s":"\\u0001"}  ', null],
    ["", "json"],
    [
      "---\n# comment\nroot: &r\n  block: |\n    a&b <tag> 😀  \ncopy: *r\n",
      "yaml",
    ],
    ['{"n":900719925474099312345}\n{"control":"\\u0001"}\n', "jsonl"],
    ["future source  ", " Future Mode "],
  ])(
    "waits for current save settlement and retains exact source through navigation/restart (%s, %s)",
    async (source, language) => {
      const original = mockBgRequest.getMockImplementation()!;
      let remote: Record<string, unknown> = { id: 11, title: 'Saved note', content: 'Saved body', content_language: null, version: 1 };
      const pendingSave = deferred<unknown>();
      let puts = 0;
      mockBgRequest.mockImplementation((request) => {
        if (request.path === '/api/v1/notes/11' && request.method === 'GET') return Promise.resolve(remote);
        if (request.path === '/api/v1/notes/11' && request.method === 'PUT') {
          puts += 1;
          if (puts === 1) return pendingSave.promise;
          remote = {...request.body, id: 11, version: 3};
          return Promise.resolve(remote);
        }
        if (request.path === '/api/v1/notes/12') return Promise.resolve({id: 12, content: 'Requested source body', content_language: null, version: 1});
        return original(request);
      });
      const view = renderSourceRoute('/notes?source_ref_id=11');
      await waitFor(() => expect(canonicalBoundary.editor?.content).toBe('Saved body'));
      const input = screen.getByPlaceholderText('Write your note here... (Markdown supported)');
      fireEvent.change(input, {target: {value: 'Saved at click time'}});
      fireEvent.click(screen.getByTestId('notes-save-button'));
      await waitFor(() => expect(puts).toBe(1));
      act(() => {
        canonicalBoundary.editor!.setContent(source);
        canonicalBoundary.editor!.setContentLanguage(language);
        canonicalBoundary.editor!.setIsDirty(true);
      });
      fireEvent.click(screen.getByRole('link', {name: 'Open source twelve'}));
      await waitFor(() => expect(canonicalBoundary.editor!.offlineDraftQueue['note:11']?.content).toBe(source));
      const recovery = canonicalBoundary.editor!.offlineDraftQueue['note:11'];
      expect(recovery).toMatchObject({content: source, content_language: language, baseVersion: 1});
      expect(recovery.revision).toBeGreaterThan(0);
      expect(canonicalBoundary.editor!.content).toBe(source);
      expect(mockBgRequest.mock.calls.some(([r]) => r.path === '/api/v1/notes/12')).toBe(false);
      expect(screen.getByTestId('notes-save-status')).not.toHaveAttribute('data-state', 'saved');
      remote = {...remote, content: 'Saved at click time', version: 2};
      await act(async () => pendingSave.resolve(remote));
      if (source === '') {
        const stay = await screen.findByRole('button', {name: 'Stay on this note'});
        fireEvent.click(stay);
        expect(canonicalBoundary.editor!.content).toBe('');
        expect(canonicalBoundary.editor!.offlineDraftQueue['note:11']).toMatchObject({content: '', content_language: language, baseVersion: 2});
        expect(puts).toBe(1);
      } else {
        await waitFor(() => expect(canonicalBoundary.editor?.content).toBe('Requested source body'));
        expect(puts).toBe(2);
        expect(remote).toMatchObject({content: source, content_language: language, version: 3});
      }
      view.unmount();
      renderSourceRoute('/notes?source_ref_id=11');
      await waitFor(() => {
        expect(canonicalBoundary.editor?.selectedId).toBe("11");
        expect(canonicalBoundary.editor?.content).toBe(source);
        expect(canonicalBoundary.editor?.contentLanguage).toBe(language);
      });
      if (source === '') expect(canonicalBoundary.editor!.offlineDraftQueue['note:11']).toMatchObject({content: '', baseVersion: 2});
    },
  );

  it("opens the requested source after retaining a new draft for queued publication", async () => {
    const original = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(request => request.path === "/api/v1/notes/12"
      ? Promise.resolve({ id: 12, content: "Requested source body", version: 1 }) : original(request))
    renderSourceRoute("/notes")
    await act(async () => {})
    fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), { target: { value: "Draft before source navigation" } })
    fireEvent.click(screen.getByRole("link", { name: "Open source twelve" }))
    await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Requested source body"))
    expect(createCalls()).toHaveLength(1)
  })

  it.each([403, 404])("shows an unavailable source after %s without leaving the previous Note or creating a draft", async (status) => {
    const original = mockBgRequest.getMockImplementation()!
    mockBgRequest.mockImplementation(request => request.path === "/api/v1/notes/12"
      ? Promise.reject(Object.assign(new Error("Source unavailable"), { status })) : original(request))
    renderSourceRoute("/notes?source_ref_id=11")
    await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Saved body"))
    fireEvent.click(screen.getByRole("link", { name: "Open source twelve" }))
    expect(await screen.findByRole("region", { name: "Linked note unavailable" })).toHaveTextContent("may have been deleted")
    expect(screen.queryByPlaceholderText("Write your note here... (Markdown supported)")).not.toBeInTheDocument()
    expect(createCalls()).toHaveLength(0)
  })

  it("allows an explicit retry of an unavailable linked Note", async () => {
    const original = mockBgRequest.getMockImplementation()!
    let available = false
    mockBgRequest.mockImplementation(request => request.path === "/api/v1/notes/11" && !available
      ? Promise.reject(Object.assign(new Error("Unavailable"), { status: 404 })) : original(request))
    renderSourceRoute("/notes?source_ref_id=11")
    await screen.findByRole("region", { name: "Linked note unavailable" })
    available = true
    fireEvent.click(screen.getByRole("button", { name: "Retry source" }))
    await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Saved body"))
  })

  it("ignores a late source response after the route selects a different Note", async () => {
    const original = mockBgRequest.getMockImplementation()!
    const pending = deferred<unknown>()
    mockBgRequest.mockImplementation(request => request.path === "/api/v1/notes/11" ? pending.promise
      : request.path === "/api/v1/notes/12" ? Promise.resolve({ id: 12, title: "New source", content: "New source body", version: 1 }) : original(request))
    renderSourceRoute("/notes?source_ref_id=11")
    await waitFor(() => expect(mockBgRequest.mock.calls.some(([request]) => request.path === "/api/v1/notes/11")).toBe(true))
    const staleRequest = mockBgRequest.mock.calls.find(([request]) => request.path === "/api/v1/notes/11")![0]
    fireEvent.click(screen.getByRole("link", { name: "Open source twelve" }))
    await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("New source body"))
    await act(async () => pending.resolve({ id: 11, title: "Stale source", content: "Stale source body", version: 1 }))
    expect(staleRequest.abortSignal.aborted).toBe(true)
    expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("New source body")
  })

  it("keeps a pending linked Note read across a proven same-owner credential rotation", async () => {
    const original = mockBgRequest.getMockImplementation()!
    const pending = deferred<unknown>()
    mockBgRequest.mockImplementation(request => request.path === "/api/v1/notes/11" ? pending.promise : original(request))
    const view = renderSourceRoute("/notes?source_ref_id=11")
    await waitFor(() => expect(mockBgRequest.mock.calls.some(([request]) => request.path === "/api/v1/notes/11")).toBe(true))
    const read = startHydration(view, rotation(2))
    await act(async () => read.resolve(currentConfig()))
    await act(async () => pending.resolve({ id: 11, title: "Same owner", content: "Retained source", version: 1 }))
    await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Retained source"))
  })

  it("cancels a pending source without leaving the loading state stuck when the query is removed", async () => {
    const original = mockBgRequest.getMockImplementation()!
    const pending = deferred<unknown>()
    mockBgRequest.mockImplementation(request => request.path === "/api/v1/notes/11" ? pending.promise : original(request))
    renderSourceRoute("/notes?source_ref_id=11")
    await waitFor(() => expect(mockBgRequest.mock.calls.some(([request]) => request.path === "/api/v1/notes/11")).toBe(true))
    fireEvent.click(screen.getByRole("link", { name: "Close source" }))
    await act(async () => pending.resolve({ id: 11, content: "Cancelled source", version: 1 }))
    expect(screen.queryByText("Loading note details...")).not.toBeInTheDocument()
    expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).not.toHaveValue("Cancelled source")
  })

  it("does not revive an old linked Note response through an A-to-B-to-A account transition", async () => {
    const original = mockBgRequest.getMockImplementation()!
    const pending = deferred<unknown>()
    let first = true
    mockBgRequest.mockImplementation(request => {
      if (request.path !== "/api/v1/notes/11") return original(request)
      if (first) { first = false; return pending.promise }
      return Promise.resolve({ id: 11, title: "Current owned source", content: `Current owner ${request.servicePromptConfig.expectedUserId}`, version: 1 })
    })
    const view = renderSourceRoute("/notes?source_ref_id=11")
    await waitFor(() => expect(mockBgRequest.mock.calls.some(([request]) => request.path === "/api/v1/notes/11")).toBe(true))
    const oldRequest = mockBgRequest.mock.calls.find(([request]) => request.path === "/api/v1/notes/11")![0]
    for (const userId of [8, 7]) {
      canonicalBoundary.userId = userId
      const next = { ...sourceConfig(), accessToken: token(userId, 4), refreshToken: `owner-${userId}` }
      canonicalBoundary.storage = { ...canonicalBoundary.storage, accessToken: next.accessToken, tldwConfig: next }
      act(() => window.dispatchEvent(new CustomEvent("tldw:config-updated", { detail: { authorityChanged: true } })))
      view.rerenderPage()
      await waitFor(() => expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue(`Current owner ${userId}`))
    }
    await act(async () => pending.resolve({ id: 11, title: "Stale owner", content: "Old private source", version: 1 }))
    expect(oldRequest.abortSignal.aborted).toBe(true)
    expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("Current owner 7")
    expect(createCalls()).toHaveLength(0)
  })

  it("retains a pending create across repeated lineage-valid rotations and follows with a versioned PUT", async () => {
    const { view, create } = await beginCreate()
    for (const revision of [2, 3]) {
      const read = startHydration(view, rotation(revision))
      await act(async () => {})
      await act(async () => read.resolve(currentConfig()))
    }
    await acknowledgeCreate(create)
    expect(screen.getByTestId("notes-save-status")).toHaveAttribute(
      "data-state",
      "saved"
    )
    fireEvent.change(
      screen.getByPlaceholderText(
        "Write your note here... (Markdown supported)"
      ),
      { target: { value: "Updated own draft" } }
    )
    fireEvent.click(screen.getByTestId("notes-save-button"))
    await waitFor(() => expect(updateCalls()).toHaveLength(1))
    expect(createCalls()).toHaveLength(1)
    expect(updateCalls()[0][0].headers["expected-version"]).toBe("1")
  })

  it("retains an acknowledgement arriving while a proved canonical refresh is still loading", async () => {
    const { view, create } = await beginCreate()
    const read = startHydration(view, rotation(2))
    await act(async () => {})
    await acknowledgeCreate(create)
    expect(screen.getByTestId("notes-save-status")).toHaveAttribute(
      "data-state",
      "saved"
    )
    await act(async () => read.resolve(currentConfig()))
    expect(screen.getByTestId("notes-editor-revision-meta")).toHaveTextContent(
      "Version 1"
    )
    expect(createCalls()).toHaveLength(1)
  })

  it("preserves a dirty versioned draft throughout proved canonical loading", async () => {
    const view = renderPage()
    await act(async () => {})
    fireEvent.click(screen.getByTestId("notes-list-panel"))
    await waitFor(() =>
      expect(
        screen.getByTestId("notes-editor-revision-meta")
      ).toHaveTextContent("Version 1")
    )
    const editor = screen.getByPlaceholderText(
      "Write your note here... (Markdown supported)"
    )
    fireEvent.change(editor, { target: { value: "Unsaved local changes" } })
    const read = startHydration(view, rotation(2))
    await act(async () => {})
    expect(editor).toHaveValue("Unsaved local changes")
    expect(screen.getByTestId("notes-save-status")).not.toHaveAttribute(
      "data-state",
      "saved"
    )
    await act(async () => read.resolve(currentConfig()))
    expect(editor).toHaveValue("Unsaved local changes")
    expect(screen.getByTestId("notes-editor-revision-meta")).toHaveTextContent(
      "Version 1"
    )
    expect(createCalls()).toHaveLength(0)
    expect(updateCalls()).toHaveLength(0)
  })

  it.each([
    "malformed",
    "source-access",
    "source-refresh",
    "unknown-token",
    "record-target",
    "account",
    "server",
    "api-key",
    "raw-token-only",
    "org",
    "auth-source"
  ])(
    "masks an unproved or changed %s boundary during the actual deferred read",
    async (boundary) => {
      if (boundary === "api-key") {
        canonicalBoundary.storage = {
          serverUrl: "https://notes.test",
          authMode: "single-user",
          apiKey: "old-key",
          tldwConfig: {
            serverUrl: "https://notes.test",
            authMode: "single-user",
            apiKey: "old-key"
          }
        }
      }
      const { view, create } = await beginCreate()
      let record: unknown = rotation(2)
      if (boundary === "malformed") record = token(7, 2)
      if (boundary === "source-access")
        record = rotation(2, { sourceAccessToken: token(7, 99) })
      if (boundary === "source-refresh")
        record = rotation(2, { sourceRefreshToken: "other-session" })
      if (boundary === "unknown-token")
        record = rotation(2, { accessToken: "unverifiable-token" })
      if (boundary === "record-target")
        record = rotation(2, { serverUrl: "https://other.test" })
      if (boundary === "account")
        record = rotation(2, { accessToken: token(8, 2) })
      if (boundary === "server")
        canonicalBoundary.storage = {
          ...canonicalBoundary.storage,
          serverUrl: "https://other.test",
          tldwConfig: { ...sourceConfig(), serverUrl: "https://other.test" }
        }
      if (boundary === "api-key")
        canonicalBoundary.storage = {
          ...canonicalBoundary.storage,
          apiKey: "new-key",
          tldwConfig: {
            serverUrl: "https://notes.test",
            authMode: "single-user",
            apiKey: "new-key"
          }
        }
      if (boundary === "raw-token-only") {
        canonicalBoundary.storage = {
          ...canonicalBoundary.storage,
          tldwConfig: { ...sourceConfig(), accessToken: token(7, 99) }
        }
        record = undefined
      }
      if (boundary === "org")
        canonicalBoundary.storage = {
          ...canonicalBoundary.storage,
          tldwConfig: { ...sourceConfig(), orgId: 9 }
        }
      if (boundary === "auth-source")
        canonicalBoundary.storage = {
          ...canonicalBoundary.storage,
          tldwConfig: { ...sourceConfig(), authSource: "cookie-session" }
        }
      const read = startHydration(view, record)
      await act(async () => {})
      await acknowledgeCreate(create)
      expect(screen.getByTestId("notes-save-status")).not.toHaveAttribute(
        "data-state",
        "saved"
      )
      expect(mockMessageSuccess).not.toHaveBeenCalledWith("Note created")
      await act(async () => read.resolve(currentConfig()))
      expect(
        screen.getByTestId("notes-editor-revision-meta")
      ).not.toHaveTextContent("Version 1")
    }
  )

  it("withdraws continuity when the canonical read fails, retaining existing fallback behavior", async () => {
    const { view, create } = await beginCreate()
    const read = startHydration(view, rotation(2))
    await act(async () => {})
    await act(async () =>
      read.reject(new Error("Canonical configuration unavailable"))
    )
    await acknowledgeCreate(create)
    expect(mockMessageSuccess).not.toHaveBeenCalledWith("Note created")
    expect(
      screen.getByTestId("notes-editor-revision-meta")
    ).not.toHaveTextContent("Version 1")
  })

  it.each(["session", "logout"])(
    "retires a pending save on explicit %s invalidation during proved hydration",
    async (kind) => {
      const { view, create } = await beginCreate()
      const read = startHydration(view, rotation(2))
      await act(async () => {})
      act(() =>
        window.dispatchEvent(
          kind === "session"
            ? new CustomEvent("tldw:config-updated", {
                detail: {
                  authorityChanged: false,
                  refreshSessionInvalidated: true
                }
              })
            : new CustomEvent("tldw:auth-principal-changed", {
                detail: { kind: "logout" }
              })
        )
      )
      await act(async () => read.resolve(currentConfig()))
      await acknowledgeCreate(create)
      expect(mockMessageSuccess).not.toHaveBeenCalledWith("Note created")
      expect(
        screen.getByTestId("notes-editor-revision-meta")
      ).not.toHaveTextContent("Version 1")
    }
  )

  it("does not revive a save or stale canonical response after A-to-B-to-A storage changes", async () => {
    const { view, create } = await beginCreate()
    const configB = {
      ...sourceConfig(),
      accessToken: token(8, 1),
      refreshToken: "refresh-B"
    }
    canonicalBoundary.storage = {
      ...canonicalBoundary.storage,
      tldwConfig: configB
    }
    const oldRead = startHydration(view, undefined)
    await act(async () => {})
    canonicalBoundary.storage = {
      ...canonicalBoundary.storage,
      tldwConfig: sourceConfig()
    }
    const currentRead = startHydration(view, rotation(2))
    await act(async () => currentRead.resolve(currentConfig()))
    await act(async () => oldRead.resolve(configB))
    await acknowledgeCreate(create)
    expect(mockMessageSuccess).not.toHaveBeenCalledWith("Note created")
    expect(
      screen.getByTestId("notes-editor-revision-meta")
    ).not.toHaveTextContent("Version 1")
  })

  it.each(["yaml", "text", "temporary-yaml", "markdown"])(
    "handles a pending Markdown attachment under effective %s mode",
    async (mode) => {
      localStorage.clear();
      const base = mockBgRequest.getMockImplementation()!;
      const upload = deferred<unknown>();
      const noteId = mode === "temporary-yaml" ? "12" : "11";
      mockBgRequest.mockImplementation(async (request) => {
        if (request.path === "/api/v1/notes/capabilities")
          return { content_language: mode !== "temporary-yaml" };
        if (
          request.path === `/api/v1/notes/${noteId}` &&
          request.method === "GET"
        ) {
          const note = await base({ ...request, path: "/api/v1/notes/11" });
          return mode === "temporary-yaml"
            ? note
            : { ...note, content_language: "markdown" };
        }
        if (request.path === `/api/v1/notes/${noteId}/attachments`)
          return upload.promise;
        if (
          request.path === `/api/v1/notes/${noteId}` &&
          request.method === "PUT"
        )
          return {
            id: noteId,
            version: 2,
            last_modified: "2026-01-01T00:00:00Z",
            ...(Object.hasOwn(request.body, "content_language")
              ? { content_language: request.body.content_language }
              : {}),
          };
        return base(request);
      });
      renderSourceRoute(`/notes?source_ref_id=${noteId}`);
      await waitFor(() =>
        expect(
          screen.getByPlaceholderText(
            "Write your note here... (Markdown supported)",
          ),
        ).toHaveValue("Saved body"),
      );
      await waitFor(() =>
        expect(
          screen.getByRole("combobox", { name: "Language" }),
        ).not.toBeDisabled(),
      );
      if (mode === "temporary-yaml") {
        fireEvent.mouseDown(
          screen.getByRole("combobox", { name: "Language" }),
        );
        fireEvent.click(
          await screen.findByText("MARKDOWN", {
            selector: ".ant-select-item-option-content",
          }),
        );
      }
      fireEvent.click(screen.getByTestId("notes-input-mode-wysiwyg"));
      fireEvent.change(screen.getByTestId("notes-attachment-input"), {
        target: {
          files: [new File(["harmless"], "source.txt", { type: "text/plain" })],
        },
      });
      await waitFor(() =>
        expect(
          mockBgRequest.mock.calls.some(
            ([r]) => r.path === `/api/v1/notes/${noteId}/attachments`,
          ),
        ).toBe(true),
      );
      // Temporary choice exercises the effective view independently of canonical absence.
      if (mode !== "markdown") {
        fireEvent.mouseDown(
          screen.getByRole("combobox", { name: "Language" }),
        );
        fireEvent.click(
          await screen.findByText(mode === "text" ? "Plain text" : "YAML", {
            selector: ".ant-select-item-option-content",
          }),
        );
      }
      await act(async () =>
        upload.resolve({
          url: "/api/v1/notes/11/attachments/source",
          file_name: "source.txt",
          content_type: "text/plain",
        }),
      );
      fireEvent.click(screen.getByTestId("notes-save-button"));
      const writes = () =>
        mockBgRequest.mock.calls.filter(
          ([r]) => r.path === `/api/v1/notes/${noteId}` && r.method === "PUT",
        );
      await waitFor(() => expect(writes().length).toBeGreaterThan(0));
      expect(writes().at(-1)![0].body.content).toBe(
        mode === "markdown"
          ? "Saved body\n[source.txt](/api/v1/notes/11/attachments/source)"
          : "Saved body",
      );
      if (mode === "temporary-yaml")
        expect(writes().at(-1)![0].body).not.toHaveProperty("content_language");
    },
  );

  it.each(["language-change", "markdown-current", "markdown-reload-failed"])(
    "admits a deferred Studio regeneration only for its current Markdown owner (%s)",
    async (scenario) => {
      localStorage.clear();
      const base = mockBgRequest.getMockImplementation()!,
        pending = deferred<unknown>();
      const studio = {
        note_id: "11",
        template_type: "lined",
        handwriting_mode: "off",
        render_version: 1,
        payload_json: { sections: [] },
        created_at: "2026-01-01",
        last_modified: "2026-01-01",
      };
      let generated = false;
      mockBgRequest.mockImplementation(async (request) => {
        if (request.path === "/api/v1/notes/capabilities")
          return { content_language: true };
        if (request.path === "/api/v1/notes/11" && request.method === "GET") {
          if (generated && scenario === "markdown-reload-failed")
            throw Error("Owned read unavailable");
          return {
            ...(await base(request)),
            content: generated ? "generated body" : "Saved body",
            content_language: "markdown",
            studio,
          };
        }
        if (request.path === "/api/v1/notes/11/studio")
          return {
            note: { id: "11", content: "Saved body" },
            studio_document: studio,
            is_stale: true,
            stale_reason: "source_changed",
          };
        if (request.path === "/api/v1/notes/11/studio/regenerate")
          return pending.promise;
        if (request.path === "/api/v1/notes/11" && request.method === "PUT")
          return {
            ...(await base(request)),
            content_language: request.body.content_language,
          };
        return base(request);
      });
      renderSourceRoute("/notes?source_ref_id=11");
      await waitFor(() =>
        expect(
          mockBgRequest.mock.calls.some(
            ([r]) => r.path === "/api/v1/notes/11/studio",
          ),
        ).toBe(true),
      );
      fireEvent.click(
        (
          await screen.findAllByRole("button", {
            name: "Continue editing plain note",
          })
        )[0],
      );
      fireEvent.click(
        screen.getByRole("button", { name: "Preview" }),
      );
      fireEvent.click(
        await screen.findByRole("button", {
          name: "Regenerate Studio view from current Markdown",
        }),
      );
      await waitFor(() =>
        expect(
          mockBgRequest.mock.calls.some(([r]) =>
            r.path.endsWith("/studio/regenerate"),
          ),
        ).toBe(true),
      );
      if (scenario === "language-change") {
        fireEvent.click(
          screen.getAllByRole("button", {
            name: "Continue editing plain note",
          })[0],
        );
        await waitFor(() =>
          expect(
            screen.getByRole("combobox", { name: "Language" }),
          ).not.toBeDisabled(),
        );
        fireEvent.mouseDown(
          screen.getByRole("combobox", { name: "Language" }),
        );
        fireEvent.click(
          await screen.findByText("YAML", {
            selector: ".ant-select-item-option-content",
          }),
        );
      }
      generated = true;
      await act(async () =>
        pending.resolve({
          note: {
            id: "11",
            title: "Generated title",
            content: "generated body",
          },
          studio_document: studio,
          is_stale: false,
          stale_reason: null,
        }),
      );
      if (scenario !== "language-change")
        await waitFor(() => {
          const heading = screen.queryByTestId("notes-studio-heading");
          const textarea = screen.queryByPlaceholderText(
            "Write your note here... (Markdown supported)",
          ) as HTMLTextAreaElement | null;
          expect(
            heading?.textContent === "Generated title" ||
              textarea?.value === "generated body",
          ).toBe(true);
        });
      fireEvent.click(screen.getByTestId("notes-save-button"));
      await waitFor(() => expect(updateCalls().length).toBeGreaterThan(0));
      expect(updateCalls().at(-1)![0].body.content).toBe(
        scenario === "language-change" ? "Saved body" : "generated body",
      );
    },
    10000,
  );
  it.each([
    "source",
    "portable-mode",
    "temporary-mode",
    "selection",
    "authority",
    "current-markdown",
  ])(
    "retires a pending attachment before the next owner render (%s)",
    async (transition) => {
      localStorage.clear();
      const original = mockBgRequest.getMockImplementation()!;
      const pending = deferred<unknown>();
      const noteId = transition === "temporary-mode" ? "12" : "11";
      mockBgRequest.mockImplementation(async (request) => {
        if (request.path === "/api/v1/notes/capabilities")
          return { content_language: transition !== "temporary-mode" };
        if (
          request.path === `/api/v1/notes/${noteId}` &&
          request.method === "GET"
        ) {
          const note = await original({ ...request, path: "/api/v1/notes/11" });
          return transition === "temporary-mode"
            ? note
            : { ...note, content_language: "markdown" };
        }
        if (request.path.endsWith("/attachments")) return pending.promise;
        return original(request);
      });
      renderSourceRoute(`/notes?source_ref_id=${noteId}`);
      await waitFor(() =>
        expect(canonicalBoundary.editor?.content).toBe("Saved body"),
      );
      await waitFor(() =>
        expect(
          screen.getByRole("combobox", { name: "Language" }),
        ).not.toBeDisabled(),
      );
      if (transition === "temporary-mode") {
        await waitFor(() =>
          expect(canonicalBoundary.editor?.languagePersistence).toBe(
            "temporary",
          ),
        );
        act(() => canonicalBoundary.editor!.selectContentLanguage("markdown"));
      }
      await waitFor(() =>
        expect(canonicalBoundary.editor?.markdownAllowed).toBe(true),
      );
      fireEvent.click(screen.getByTestId("notes-input-mode-wysiwyg"));
      fireEvent.change(screen.getByTestId("notes-attachment-input"), {
        target: {
          files: [new File(["harmless"], "source.txt", { type: "text/plain" })],
        },
      });
      await waitFor(() =>
        expect(
          mockBgRequest.mock.calls.some(([r]) =>
            r.path.endsWith("/attachments"),
          ),
        ).toBe(true),
      );
      const renderedOwner = canonicalBoundary.editor!;
      const renders = canonicalBoundary.editorRenders;
      await act(async () => {
        if (transition === "source")
          renderedOwner.setContentDirty("New native source");
        if (transition === "portable-mode" || transition === "temporary-mode")
          renderedOwner.selectContentLanguage("yaml");
        if (transition === "selection") renderedOwner.resetEditor();
        if (transition === "authority")
          window.dispatchEvent(new Event("tldw:auth-principal-changed"));
        expect(canonicalBoundary.editorRenders).toBe(renders);
        pending.resolve({
          url: "/owned/source",
          file_name: "source.txt",
          content_type: "text/plain",
        });
        for (let i = 0; i < 8; i += 1) await Promise.resolve();
        expect(canonicalBoundary.editorRenders).toBe(renders);
      });
      expect(canonicalBoundary.editor!.content).toBe(
        transition === "source"
          ? "New native source"
          : transition === "selection"
            ? ""
            : transition === "current-markdown"
              ? "Saved body\n[source.txt](/owned/source)"
              : "Saved body",
      );
    },
  );

})
