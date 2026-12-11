import { readSurfaceOfflineDraftQueue, retainSurfaceOfflineDraft, type OfflineDraftEntry } from "../notes-manager-utils";
vi.mock("@plasmohq/storage", () => import("../../../../../../tldw-frontend/extension/shims/plasmo-storage"));
import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import NotesManagerPage from "../NotesManagerPage";
const { mockBgRequest, mockMessageSuccess, mockMessageError, mockMessageWarning, mockMessageInfo, mockNavigate, mockConfirmDanger, mockGetSetting, mockClearSetting, mockOnlineState, mockRemoteVersion, mockAuthority, } = vi.hoisted(() => {
    return {
        mockBgRequest: vi.fn(),
        mockMessageSuccess: vi.fn(),
        mockMessageError: vi.fn(),
        mockMessageWarning: vi.fn(),
        mockMessageInfo: vi.fn(),
        mockNavigate: vi.fn(),
        mockConfirmDanger: vi.fn(),
        mockGetSetting: vi.fn(),
        mockClearSetting: vi.fn(),
        mockOnlineState: { value: true },
        mockRemoteVersion: { value: 1 },
        mockAuthority: { value: "alice" as string | null },
    };
});
vi.mock("@/components/Notes/hooks/useNotesGraphAuthorityScope", () => ({
    useNotesGraphAuthorityScope: () => mockAuthority.value,
    createNotesGraphAuthorityScope: (_origin: string, principal: string) => principal,
}));
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
    useCanonicalConnectionConfig: () => ({
        config: {
            serverUrl: "https://notes.example.test",
            authMode: "single-user",
            apiKey: "test-key",
        },
        loading: false,
    }),
}));
vi.mock("@/services/tldw/TldwAuth", () => ({
    tldwAuth: {
        getCurrentUser: vi.fn(async () => ({
            id: mockAuthority.value,
            is_active: true,
        })),
    },
}));
vi.mock("react-i18next", () => ({
    useTranslation: () => ({
        t: (key: string, defaultValueOrOptions?: string | {
            defaultValue?: string;
            [key: string]: unknown;
        }) => {
            if (typeof defaultValueOrOptions === "string")
                return defaultValueOrOptions;
            if (defaultValueOrOptions?.defaultValue)
                return defaultValueOrOptions.defaultValue;
            return key;
        },
    }),
}));
vi.mock("react-router-dom", () => ({
    useNavigate: () => mockNavigate,
}));
vi.mock("@/services/background-proxy", () => ({
    bgRequest: mockBgRequest,
}));
vi.mock("@/hooks/useServerOnline", () => ({
    useServerOnline: () => mockOnlineState.value,
}));
vi.mock("@/context/demo-mode", () => ({
    useDemoMode: () => ({ demoEnabled: false }),
}));
vi.mock("@/hooks/useServerCapabilities", () => ({
    useServerCapabilities: () => ({
        capabilities: { hasNotes: true },
        loading: false,
    }),
}));
vi.mock("@/components/Common/confirm-danger", () => ({
    useConfirmDanger: () => mockConfirmDanger,
}));
vi.mock("@/hooks/useAntdMessage", () => ({
    useAntdMessage: () => ({
        success: mockMessageSuccess,
        error: mockMessageError,
        warning: mockMessageWarning,
        info: mockMessageInfo,
    }),
}));
vi.mock("@/services/note-keywords", () => ({
    getAllNoteKeywordStats: vi.fn(async () => []),
    searchNoteKeywords: vi.fn(async () => []),
}));
vi.mock("@/store/option", () => ({
    useStoreMessageOption: (selector: (state: Record<string, unknown>) => unknown) => selector({
        setHistory: vi.fn(),
        setMessages: vi.fn(),
        setHistoryId: vi.fn(),
        setServerChatId: vi.fn(),
        setServerChatState: vi.fn(),
        setServerChatTopic: vi.fn(),
        setServerChatClusterId: vi.fn(),
        setServerChatSource: vi.fn(),
        setServerChatExternalRef: vi.fn(),
    }),
}));
vi.mock("@/services/settings/registry", async (importOriginal) => {
    const actual = await importOriginal<typeof import("@/services/settings/registry")>();
    return {
        ...actual,
        getSetting: mockGetSetting,
        clearSetting: mockClearSetting,
    };
});
vi.mock("@/services/tldw/TldwApiClient", () => ({
    tldwClient: {
        initialize: vi.fn(async () => undefined),
        getChat: vi.fn(async () => null),
        listChatMessages: vi.fn(async () => []),
        getCharacter: vi.fn(async () => null),
    },
}));
vi.mock("@/components/Common/MarkdownPreview", () => ({
    MarkdownPreview: ({ content }: {
        content: string;
    }) => (<div data-testid="markdown-preview-content">{content}</div>),
}));
vi.mock("@/components/Notes/NotesListPanel", () => ({
    default: () => <div data-testid="notes-list-panel"/>,
}));
const OFFLINE_QUEUE_KEY = "tldw:notesOfflineDraftQueue:v1:alice";
const ensureLocalStorage = () => {
    if (typeof window.localStorage !== "undefined")
        return;
    const storage = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
        configurable: true,
        value: {
            clear: () => storage.clear(),
            getItem: (key: string) => storage.get(key) ?? null,
            key: (index: number) => Array.from(storage.keys())[index] ?? null,
            removeItem: (key: string) => {
                storage.delete(key);
            },
            setItem: (key: string, value: string) => {
                storage.set(key, String(value));
            },
            get length() {
                return storage.size;
            },
        },
    });
};
const renderPage = () => {
    const queryClient = new QueryClient({
        defaultOptions: {
            queries: { retry: false },
            mutations: { retry: false },
        },
    });
    return render(<NotesManagerPage />, {
        wrapper: ({ children }) => (<QueryClientProvider client={queryClient}>{children}</QueryClientProvider>),
    });
};
const titleInput = () => screen.getByPlaceholderText("Title") as HTMLInputElement;
const contentInput = () => screen.getByPlaceholderText("Write your note here... (Markdown supported)") as HTMLTextAreaElement;
const changeDraft = (title: string, content: string) => {
    fireEvent.change(titleInput(), { target: { value: title } });
    fireEvent.change(contentInput(), { target: { value: content } });
};
const queued = (): OfflineDraftEntry[] => {
    const raw = window.localStorage.getItem(OFFLINE_QUEUE_KEY);
    return Object.values(JSON.parse(raw || "{}"));
};
const postCreateCalls = () => mockBgRequest.mock.calls.filter(([request]) => {
    const path = String(request?.path || "");
    const method = String(request?.method || "GET").toUpperCase();
    return path === "/api/v1/notes/" && method === "POST";
});
const putUpdateCalls = () => mockBgRequest.mock.calls.filter(([request]) => {
    const path = String(request?.path || "");
    const method = String(request?.method || "GET").toUpperCase();
    return path === "/api/v1/notes/11" && method === "PUT";
});
describe("NotesManagerPage stage 41 offline drafting and sync", () => {
    beforeEach(() => {
        vi.clearAllMocks();
        ensureLocalStorage();
        window.localStorage.clear();
        mockOnlineState.value = true;
        mockAuthority.value = "alice";
        mockRemoteVersion.value = 1;
        mockConfirmDanger.mockResolvedValue(true);
        mockGetSetting.mockResolvedValue(null);
        mockClearSetting.mockResolvedValue(undefined);
        mockBgRequest.mockImplementation(async (request: {
            path?: string;
            method?: string;
            body?: Record<string, unknown>;
        }) => {
            const path = String(request.path || "");
            const method = String(request.method || "GET").toUpperCase();
            if (path.startsWith("/api/v1/notes/?")) {
                return {
                    items: [],
                    pagination: { total_items: 0, total_pages: 1 },
                };
            }
            if (path === "/api/v1/notes/capabilities")
                return { content_language: true };
            if (path === "/api/v1/notes/" && method === "POST") {
                return {
                    id: 11,
                    content: request.body?.content,
                    content_language: request.body?.content_language ?? null,
                    version: 1,
                    last_modified: "2026-02-18T11:00:00.000Z",
                };
            }
            if (path === "/api/v1/notes/11" && method === "GET") {
                return {
                    id: 11,
                    title: "Existing note",
                    content: "Server body",
                    content_language: null,
                    metadata: { keywords: [] },
                    version: mockRemoteVersion.value,
                    last_modified: "2026-02-18T11:00:00.000Z",
                };
            }
            if (path === "/api/v1/notes/11" && method === "PUT") {
                return {
                    id: 11,
                    content: request.body?.content,
                    content_language: request.body?.content_language ?? null,
                    version: mockRemoteVersion.value + 1,
                    last_modified: "2026-02-18T11:10:00.000Z",
                };
            }
            return {};
        });
    });
    it("recovers a malformed ordinary queue during offline save without touching legacy readable or per-record surface recovery", async () => {
        const surface: OfflineDraftEntry = {
            key: "surface:knowledge-export:malformed-neighbor",
            noteId: null,
            baseVersion: null,
            title: "Retained export",
            content: "Immutable answer",
            keywords: [],
            metadata: null,
            backlinkConversationId: null,
            backlinkMessageId: null,
            updatedAt: "2026-02-18T11:00:00.000Z",
            syncState: "queued",
            lastError: null,
            pendingWrite: {
                key: "immutable-neighbor",
                body: { content: "Immutable answer" },
                expectedVersion: null,
            },
        };
        await retainSurfaceOfflineDraft("alice", surface);
        window.localStorage.setItem(OFFLINE_QUEUE_KEY, "{invalid JSON");
        mockOnlineState.value = false;
        renderPage();
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), { target: { value: "Recovered offline draft" } });
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(window.localStorage.getItem(OFFLINE_QUEUE_KEY)).toContain("Recovered offline draft"));
        expect(queued().map(draft => draft.content)).toEqual(["Recovered offline draft"]);
        expect((await readSurfaceOfflineDraftQueue("alice"))[surface.key]).toEqual(surface);
        expect(postCreateCalls()).toHaveLength(0);
    });
    it("creates an untouched ordinary default on a legacy server through the page", async () => {
        const original = mockBgRequest.getMockImplementation()!;
        mockBgRequest.mockImplementation(async (request) => {
            if (request.path === "/api/v1/notes/capabilities")
                return {};
            if (request.path === "/api/v1/notes/" && request.method === "POST") {
                return { id: 11, content: request.body.content, version: 1 };
            }
            return original(request);
        });
        renderPage();
        fireEvent.change(screen.getByPlaceholderText("Title"), {
            target: { value: "Legacy ordinary" },
        });
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
            target: { value: "<>& ordinary" },
        });
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(postCreateCalls()).toHaveLength(1));
        expect(postCreateCalls()[0][0].body).not.toHaveProperty("content_language");
        await waitFor(() => expect(JSON.parse(window.localStorage.getItem(OFFLINE_QUEUE_KEY) || "{}")["draft:new"]).toBeUndefined());
    });
    it.each([false, true])("duplicates the source mode and default provenance (implicit=%s)", async (implicit) => {
        mockOnlineState.value = false;
        window.localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify({
            "draft:new": {
                draftVersion: 3,
                implicitDefaultLanguage: implicit,
                key: "draft:new",
                noteId: null,
                baseVersion: null,
                title: "Source",
                content: "<>& exact",
                ...(implicit ? { content_language: null } : {}),
                revision: 3,
                keywords: [],
                syncState: "queued",
            },
        }));
        const original = mockBgRequest.getMockImplementation()!;
        mockBgRequest.mockImplementation(async (request) => {
            if (request.path === "/api/v1/notes/capabilities")
                return {};
            if (request.method === "POST")
                return { id: 11, content: request.body.content, version: 1 };
            return original(request);
        });
        renderPage();
        await waitFor(() => expect(screen.getByPlaceholderText("Title")).toHaveValue("Source"));
        fireEvent.click(screen.getByRole("button", { name: "More actions" }));
        fireEvent.click(await screen.findByText("Duplicate"));
        await waitFor(() => expect(screen.getByPlaceholderText("Title")).toHaveValue("Source (Copy)"));
        if (!implicit) {
            expect(screen.queryByRole("button", { name: "Bold" })).not.toBeInTheDocument();
            expect(screen.queryByTestId("notes-input-mode-toggle")).not.toBeInTheDocument();
        }
        else {
            expect(screen.getByRole("button", { name: "Bold" })).toBeInTheDocument();
        }
        expect(screen.getByPlaceholderText("Write your note here... (Markdown supported)")).toHaveValue("<>& exact");
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => {
            const draft = JSON.parse(window.localStorage.getItem(OFFLINE_QUEUE_KEY) || "{}")["draft:new"];
            expect(draft.content).toBe("<>& exact");
            expect(draft.title).toBe("Source (Copy)");
            expect(draft.implicitDefaultLanguage).toBe(implicit);
            expect(draft.content_language).toBe(implicit ? null : undefined);
        });
        if (implicit) {
            mockOnlineState.value = true;
            fireEvent.change(screen.getByPlaceholderText("Title"), {
                target: { value: "Legacy duplicate" },
            });
            await waitFor(() => expect(postCreateCalls()).toHaveLength(1));
            expect(postCreateCalls()[0][0].body).not.toHaveProperty("content_language");
        }
    });
    it("duplicates recovered structured source and language through the real page action", async () => {
        mockOnlineState.value = false;
        window.localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify({
            "draft:new": {
                key: "draft:new",
                noteId: null,
                baseVersion: null,
                title: "Source",
                content: "<>&\n\u96EA",
                content_language: "yaml",
                revision: 3,
                draftVersion: 2,
                keywords: [],
                metadata: null,
                backlinkConversationId: null,
                backlinkMessageId: null,
                updatedAt: new Date().toISOString(),
                syncState: "queued",
                lastError: null,
            },
        }));
        renderPage();
        await waitFor(() => expect(screen.getByPlaceholderText("Title")).toHaveValue("Source"));
        fireEvent.click(screen.getByRole("button", { name: "More actions" }));
        fireEvent.click(await screen.findByText("Duplicate"));
        await waitFor(() => expect(screen.getByPlaceholderText("Title")).toHaveValue("Source (Copy)"));
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(JSON.parse(window.localStorage.getItem(OFFLINE_QUEUE_KEY) || "{}")["draft:new"]).toMatchObject({
            content: "<>&\n\u96EA",
            content_language: "yaml",
            title: "Source (Copy)",
        }));
    });
    it("queues an offline save locally without hitting create/update endpoints", async () => {
        mockOnlineState.value = false;
        renderPage();
        fireEvent.change(screen.getByPlaceholderText("Title"), {
            target: { value: "Offline draft title" },
        });
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
            target: { value: "Offline draft content" },
        });
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => {
            expect(screen.getByTestId("notes-offline-sync-status")).toHaveTextContent("Offline: changes stored locally and queued for sync.");
        });
        expect(screen.getByTestId("notes-save-status")).not.toHaveAttribute("data-state", "saved");
        expect(screen.queryByText("All changes saved")).not.toBeInTheDocument();
        expect(screen.getByTestId("notes-editor-revision-meta")).toHaveTextContent("Not saved yet");
        expect(mockMessageInfo).toHaveBeenCalledWith("Saved locally. Sync will resume when connection returns.");
        expect(postCreateCalls()).toHaveLength(0);
        expect(putUpdateCalls()).toHaveLength(0);
        expect(queued().map(draft => draft.content)).toEqual(["Offline draft content"]);
    });
    it("leaves a blank focused editor after queuing Save & new, including when opened again offline", async () => {
        mockOnlineState.value = false;
        const first = renderPage();
        changeDraft("Alpha", "First body");
        fireEvent.click(screen.getByTestId("notes-save-and-new-button"));
        await waitFor(() => expect(queued().map(draft => draft.content)).toEqual(["First body"]));
        await waitFor(() => expect(titleInput()).toHaveFocus());
        expect(titleInput()).toHaveValue("");
        expect(contentInput()).toHaveValue("");
        first.unmount();
        renderPage();
        await waitFor(() => expect(screen.getByTestId("notes-offline-sync-status")).toBeInTheDocument());
        expect(titleInput()).toHaveValue("");
        expect(queued()).toHaveLength(1);
        expect(postCreateCalls()).toHaveLength(0);
    });
    it("retains separate drafts through offline reopening and creates each once without changing the active editor to its sibling", async () => {
        const standardRequest = mockBgRequest.getMockImplementation()!;
        let releaseFirst!: () => void;
        const firstReply = new Promise<void>(resolve => { releaseFirst = resolve; });
        let releaseSecond!: () => void;
        const secondReply = new Promise<void>(resolve => { releaseSecond = resolve; });
        const accepted: Record<number, {
            title: string;
            content: string;
        }> = {};
        mockBgRequest.mockImplementation(async (request) => {
            if (request.path === "/api/v1/notes/" && request.method === "POST") {
                const id = request.body.title === "Alpha" ? 101 : 102;
                await (id === 101 ? firstReply : secondReply);
                accepted[id] = { title: request.body.title, content: request.body.content };
                return { id, ...accepted[id], version: 1 };
            }
            const id = Number(String(request.path).split("/").pop());
            if (accepted[id] && (!request.method || request.method === "GET")) {
                return { id, ...accepted[id], metadata: {}, version: 1 };
            }
            return standardRequest(request);
        });
        mockOnlineState.value = false;
        const first = renderPage();
        changeDraft("Alpha", "First body");
        fireEvent.click(screen.getByTestId("notes-save-and-new-button"));
        await waitFor(() => expect(queued()).toHaveLength(1));
        await waitFor(() => expect(titleInput()).toHaveFocus());
        changeDraft("Beta", "Second body");
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(queued().map(draft => draft.title).sort()).toEqual(["Alpha", "Beta"]));
        const betaKey = queued().find(draft => draft.title === "Beta")!.key;
        changeDraft("Beta revised", "Final second body");
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(queued().find(draft => draft.key === betaKey)?.content).toBe("Final second body"));
        expect(queued()).toHaveLength(2);
        expect(postCreateCalls()).toHaveLength(0);
        first.unmount();
        const reopened = renderPage();
        await waitFor(() => expect(titleInput()).toHaveValue("Beta revised"));
        expect(contentInput()).toHaveValue("Final second body");
        expect(queued()).toHaveLength(2);
        mockOnlineState.value = true;
        reopened.rerender(<NotesManagerPage />);
        await waitFor(() => expect(postCreateCalls()).toHaveLength(1));
        expect(postCreateCalls()[0][0].body.title).toBe("Alpha");
        expect(titleInput()).toHaveValue("Beta revised");
        await act(async () => { releaseFirst(); });
        await waitFor(() => expect(postCreateCalls()).toHaveLength(2));
        expect(queued().map(draft => draft.title)).toEqual(["Beta revised"]);
        expect(titleInput()).toHaveValue("Beta revised");
        await act(async () => { releaseSecond(); });
        await waitFor(() => expect(queued()).toHaveLength(0));
        const creates = postCreateCalls().map(([request]) => request);
        expect(creates.map(request => [request.body.title, request.body.content])).toEqual([
            ["Alpha", "First body"], ["Beta revised", "Final second body"]
        ]);
        const keys = creates.map(request => request.headers["Idempotency-Key"]);
        expect(keys).toEqual([expect.any(String), expect.any(String)]);
        expect(new Set(keys).size).toBe(2);
        expect(titleInput()).toHaveValue("Beta revised");
        act(() => window.dispatchEvent(new Event("online")));
        await act(async () => { });
        expect(postCreateCalls()).toHaveLength(2);
    });
    it("retries a legacy create with its original key after a second new note has already synced", async () => {
        const body = { title: "Legacy", content: "First body", keywords: [] };
        window.localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify({
            "draft:new": {
                ...body, noteId: null, key: "draft:new", updatedAt: "2026-02-01T09:00:00Z",
                pendingWrite: { key: "original-create-key", body, expectedVersion: null }
            }
        }));
        const standardRequest = mockBgRequest.getMockImplementation()!;
        let legacyAttempts = 0;
        mockBgRequest.mockImplementation(async (request) => {
            if (request.path === "/api/v1/notes/" && request.method === "POST") {
                if (request.body.title === "Legacy" && ++legacyAttempts === 1) {
                    throw Object.assign(new Error("Service unavailable"), { status: 503 });
                }
                return { id: request.body.title === "Legacy" ? 101 : 102, ...request.body, version: 1 };
            }
            if (request.path === "/api/v1/notes/102") {
                return { id: 102, title: "Second", content: "Second body", version: 1 };
            }
            return standardRequest(request);
        });
        mockOnlineState.value = false;
        const view = renderPage();
        await waitFor(() => expect(titleInput()).toHaveValue("Legacy"));
        fireEvent.click(screen.getByTestId("notes-save-and-new-button"));
        await waitFor(() => expect(titleInput()).toHaveFocus());
        changeDraft("Second", "Second body");
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(queued()).toHaveLength(2));
        mockOnlineState.value = true;
        view.rerender(<NotesManagerPage />);
        await waitFor(() => expect(queued().map(draft => [draft.key, draft.syncState])).toEqual([["draft:new", "error"]]));
        expect(titleInput()).toHaveValue("Second");
        act(() => window.dispatchEvent(new Event("online")));
        await waitFor(() => expect(queued()).toHaveLength(0));
        const creates = postCreateCalls().map(([request]) => request);
        expect(creates.map(request => request.body.title)).toEqual(["Legacy", "Second", "Legacy"]);
        expect(creates[0].headers["Idempotency-Key"]).toBe("original-create-key");
        expect(creates[2].headers["Idempotency-Key"]).toBe("original-create-key");
        expect(creates[2].body).toEqual(body);
    });
    it("recovers a persisted queued draft and syncs it once online", async () => {
        window.localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify({
            "draft:new": {
                key: "draft:new",
                noteId: null,
                baseVersion: null,
                title: "Recovered queue draft",
                content: "Recovered queue content",
                keywords: [],
                metadata: null,
                backlinkConversationId: null,
                backlinkMessageId: null,
                updatedAt: "2026-02-18T11:00:00.000Z",
                syncState: "queued",
                lastError: null,
            },
        }));
        renderPage();
        await waitFor(() => {
            expect(postCreateCalls()).toHaveLength(1);
        });
        await waitFor(() => {
            const rawQueue = window.localStorage.getItem(OFFLINE_QUEUE_KEY);
            expect(rawQueue).toBe("{}");
        });
        expect(mockMessageSuccess).toHaveBeenCalledWith("Synced {{count}} queued offline draft(s).");
    });
    it("preserves surface pending operations while hydrating, syncing and editing ordinary drafts", async () => {
        const surfaceKey = "surface:knowledge-export:thread-1";
        const surface: OfflineDraftEntry = {
            key: surfaceKey,
            noteId: null,
            baseVersion: null,
            title: "Export pending",
            content: "Original answer",
            keywords: [],
            metadata: null,
            backlinkConversationId: null,
            backlinkMessageId: null,
            updatedAt: "2026-02-18T11:00:00.000Z",
            syncState: "queued",
            lastError: null,
            pendingWrite: {
                key: "immutable-export-key",
                expectedVersion: null,
                body: {
                    id: "46e83da7-44ca-49df-9e40-78b106d76050",
                    content: "Original answer",
                },
            },
        };
        const ordinary = {
            ...surface,
            key: "draft:new",
            title: "Ordinary draft",
            content: "Ordinary body",
            pendingWrite: undefined,
        };
        window.localStorage.setItem(OFFLINE_QUEUE_KEY, JSON.stringify({ "draft:new": ordinary }));
        await retainSurfaceOfflineDraft("alice", surface);
        renderPage();
        await waitFor(() => expect(postCreateCalls()).toHaveLength(1));
        expect((await readSurfaceOfflineDraftQueue("alice"))[surfaceKey]).toEqual(surface);
        expect(postCreateCalls()[0][0].body.content).toBe("Ordinary body");
        mockOnlineState.value = false;
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), { target: { value: "Later ordinary draft" } });
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(window.localStorage.getItem(OFFLINE_QUEUE_KEY)).toContain("Later ordinary draft"));
        expect((await readSurfaceOfflineDraftQueue("alice"))[surfaceKey]).toEqual(surface);
        expect(postCreateCalls()).toHaveLength(1);
    });
    it("keeps queued updates when reconnect detects newer server versions", async () => {
        renderPage();
        fireEvent.change(screen.getByPlaceholderText("Title"), {
            target: { value: "Versioned note" },
        });
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
            target: { value: "Original online content" },
        });
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => {
            expect(postCreateCalls()).toHaveLength(1);
        });
        mockOnlineState.value = false;
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
            target: { value: "Offline update to conflict later" },
        });
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => {
            expect(screen.getByTestId("notes-offline-sync-status")).toHaveTextContent("Offline: changes stored locally and queued for sync.");
        });
        mockRemoteVersion.value = 5;
        mockOnlineState.value = true;
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
            target: { value: "Offline update to conflict later (online tick)" },
        });
        await waitFor(() => {
            expect(screen.getByTestId("notes-offline-sync-status")).toHaveTextContent("Offline sync conflict: server has a newer version. Your local draft is still saved; copy it before reloading.");
        });
        expect(putUpdateCalls()).toHaveLength(0);
        const rawQueue = window.localStorage.getItem(OFFLINE_QUEUE_KEY);
        const parsedQueue = JSON.parse(String(rawQueue)) as Record<string, {
            syncState?: string;
        }>;
        expect(parsedQueue["note:11"]?.syncState).toBe("conflict");
    });
    it("never syncs unowned legacy browser drafts as the signed-in user", async () => {
        window.localStorage.setItem("tldw:notesOfflineDraftQueue:v1", JSON.stringify({
            "draft:new": {
                key: "draft:new",
                noteId: null,
                baseVersion: null,
                title: "Another account private draft",
                content: "Private content",
                keywords: [],
                metadata: null,
                backlinkConversationId: null,
                backlinkMessageId: null,
                updatedAt: "2026-02-18T11:00:00.000Z",
                syncState: "queued",
                lastError: null,
            },
        }));
        renderPage();
        await act(async () => { });
        expect(postCreateCalls()).toHaveLength(0);
        expect(screen.getByPlaceholderText("Title")).not.toHaveValue("Another account private draft");
    });
    it("leaves Alice offline draft in her storage when Bob signs in online", async () => {
        mockOnlineState.value = false;
        const view = renderPage();
        fireEvent.change(screen.getByPlaceholderText("Title"), {
            target: { value: "Alice private draft" },
        });
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
            target: { value: "Alice private content" },
        });
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(window.localStorage.getItem(OFFLINE_QUEUE_KEY)).toContain("Alice private content"));
        mockAuthority.value = "bob";
        mockOnlineState.value = true;
        view.rerender(<NotesManagerPage />);
        await act(async () => { });
        expect(postCreateCalls()).toHaveLength(0);
        expect(screen.getByPlaceholderText("Title")).not.toHaveValue("Alice private draft");
        expect(window.localStorage.getItem(OFFLINE_QUEUE_KEY)).toContain("Alice private content");
        expect(window.localStorage.getItem("tldw:notesOfflineDraftQueue:v1:bob")).not.toContain("Alice private content");
    });
    it("binds and aborts an in-flight offline save when the authority changes", async () => {
        let resolveSave!: (value: unknown) => void;
        const save = new Promise((resolve) => {
            resolveSave = resolve;
        });
        const original = mockBgRequest.getMockImplementation()!;
        mockBgRequest.mockImplementation((request) => request.path === "/api/v1/notes/" && request.method === "POST"
            ? save
            : original(request));
        mockOnlineState.value = false;
        const view = renderPage();
        fireEvent.change(screen.getByPlaceholderText("Title"), {
            target: { value: "Alice private draft" },
        });
        fireEvent.change(screen.getByPlaceholderText("Write your note here... (Markdown supported)"), {
            target: { value: "Alice private content" },
        });
        fireEvent.click(screen.getByTestId("notes-save-button"));
        await waitFor(() => expect(window.localStorage.getItem(OFFLINE_QUEUE_KEY)).toContain("Alice private content"));
        mockOnlineState.value = true;
        view.rerender(<NotesManagerPage />);
        await waitFor(() => expect(postCreateCalls()).toHaveLength(1));
        const request = postCreateCalls()[0][0];
        expect(request).toMatchObject({
            servicePromptConfig: {
                serverUrl: "https://notes.example.test",
                authMode: "single-user",
                expectedUserId: "alice",
            },
            headers: { "X-TLDW-Expected-User-ID": "alice" },
        });
        mockAuthority.value = "bob";
        view.rerender(<NotesManagerPage />);
        expect(request.abortSignal.aborted).toBe(true);
        await act(async () => {
            resolveSave({ id: 11, version: 1 });
        });
        expect(window.localStorage.getItem(OFFLINE_QUEUE_KEY)).toContain("Alice private content");
        expect(mockMessageSuccess).not.toHaveBeenCalledWith("Synced {{count}} queued offline draft(s).");
    });
});
