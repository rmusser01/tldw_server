import {
  readSurfaceOfflineDraftQueue,
  retainSurfaceOfflineDraft,
} from "@/components/Notes/notes-manager-utils";
import { createNotesGraphAuthorityScope } from "@/components/Notes/hooks/useNotesGraphAuthorityScope";
import { WORKSPACE_STORAGE_KEY } from "@/store/workspace-events";
import { Storage as PlasmoStorage } from "@plasmohq/storage";
vi.mock(
  "@plasmohq/storage",
  () =>
    import("../../../../../../../tldw-frontend/extension/shims/plasmo-storage"),
);
import type { BgRequestInit } from "@/services/background-proxy";
import React from "react";
import { Modal } from "antd";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MemoryRouter } from "react-router-dom";
import { QuickNotesSection } from "../StudioPane/QuickNotesSection";
import { useWorkspaceStore, buildWorkspaceSnapshot, flushWorkspacePersistence } from "@/store/workspace";
import userEvent from "@testing-library/user-event"
import type { WorkspaceNote } from "@/types/workspace"
import { knowledgeNoteHead, readKnowledgeNoteProvenance, retainKnowledgeNoteProvenance, type KnowledgeNoteSource } from "@/utils/knowledge-note-provenance"

const mocks = vi.hoisted(() => ({
  serverUrl: "https://research-a.example",
  userId: "alice",
  authMode: "multi-user" as "multi-user" | "single-user",
  apiKey: "private-key-a",
  orgId: null as number | null,
  authSource: "cookie-session" as "cookie-session" | "manual",
  request: vi.fn(),
  success: vi.fn(),
  error: vi.fn(),
  open: vi.fn(),
  destroy: vi.fn(),
  messages: new Map<string, { onClose?: () => void }>()
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string) => fallback || key
  })
}))
vi.mock("@/services/background-proxy", () => ({
  bgRequest: (...args: unknown[]) => mocks.request(...args)
}))
vi.mock("@/services/note-keywords", () => ({ getNoteKeywords: async () => [] }))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    initialize: async () => {},
    ensureConfigForRequest: async () => ({
      serverUrl: mocks.serverUrl,
      authMode: mocks.authMode,
      apiKey: mocks.apiKey,
      authSource: mocks.authSource,
      orgId: mocks.orgId,
    }),
  },
}));
vi.mock("@/services/tldw/TldwAuth", () => ({
  tldwAuth: {
    getCurrentUser: async () => ({ id: mocks.userId, is_active: true }),
  },
}));
vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: () => false
}))
vi.mock("@/components/Common/MarkdownPreview", () => ({
  MarkdownPreview: () => null
}))
vi.mock("antd", async () => ({
  ...(await vi.importActual<typeof import("antd")>("antd")),
  message: {
    useMessage: () => [
      {
        success: mocks.success,
        error: mocks.error,
        open: mocks.open,
        destroy: mocks.destroy,
        warning: vi.fn()
      },
      null,
    ],
  },
}));

const noteId = "9f0a165c-6f62-4b76-8cfb-e5d1a719f13b"
const otherId = "cb438f03-d609-4b4b-9f64-32bc769a55cb"
const draft = (id: string | undefined = noteId): WorkspaceNote => ({
  id,
  title: "Alice draft",
  content: "Original draft body",
  keywords: ["evidence"],
  isDirty: true
})
const deferred = () => {
  let resolve!: () => void
  const promise = new Promise<void>((done) => {
    resolve = done
  })
  return { promise, resolve }
}
const writes = () =>
  mocks.request.mock.calls.filter(([request]) =>
    ["PUT", "POST"].includes(request.method)
  )
const beginSave = async (boundary: "GET" | "PUT" | "POST") => {
  const gate = deferred()
  const initial = draft()
  if (boundary === "POST") {
    initial.id = undefined;
    const queueId = crypto.randomUUID();
    vi.spyOn(crypto, "randomUUID")
      .mockReturnValueOnce(queueId)
      .mockReturnValueOnce(noteId);
  }
  if (boundary === "PUT") initial.version = 3
  useWorkspaceStore.setState({ currentNote: initial })
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return []
    if (request.method === "GET") {
      if (boundary === "GET") await gate.promise
      return { ...initial, version: 3 }
    }
    if (request.method === boundary) await gate.promise
    return { ...request.body, id: noteId, version: 4 }
  })
  const view = render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: /^(Save|Update)$/ }))
  await waitFor(() =>
    expect(
      mocks.request.mock.calls.some(
        ([request]) =>
          request.method === boundary && !request.path.includes("/search/")
      )
    ).toBe(true)
  )
  return { gate, view }
}
const finishSave = async (gate: ReturnType<typeof deferred>) => {
  await act(async () => {
    gate.resolve()
    await gate.promise
  })
  await waitFor(() =>
    expect(document.querySelector("button.ant-btn-loading")).toBeNull()
  )
}
function changeContext(change: string) {
  const state = useWorkspaceStore.getState()
  if (change.startsWith("workspace")) {
    useWorkspaceStore.setState({
      workspaceId: "workspace-b",
      workspaceTag: "workspace:b"
    })
    if (change === "workspace-return")
      useWorkspaceStore.setState({
        workspaceId: "workspace-a",
        workspaceTag: "workspace:a"
      })
  } else if (change.startsWith("note")) {
    state.loadNote({ ...draft(otherId), id: otherId })
    if (change === "note-return") state.setCurrentNote(draft())
  } else if (change.startsWith("clear")) {
    state.clearCurrentNote()
    if (change === "clear-then-type")
      state.updateNoteContent("A different unsaved note")
  } else if (change === "newer-edits") {
    state.updateNoteTitle("Newer human title")
    state.updateNoteContent("Newer human body")
    state.updateNoteKeywords(["newer-human-tag"])
  } else if (change.startsWith("account")) {
    mocks.userId = "bob"
    window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    if (change === "account-return") {
      mocks.userId = "alice"
      window.dispatchEvent(new Event("tldw:auth-principal-changed"))
    }
  } else {
    mocks.serverUrl = "https://research-b.example"
    window.dispatchEvent(
      new CustomEvent("tldw:config-updated", {
        detail: { authorityChanged: true }
      })
    )
    if (change === "server-return") {
      mocks.serverUrl = "https://research-a.example"
      window.dispatchEvent(new CustomEvent("tldw:config-updated", {
        detail: { authorityChanged: true }
      }))
    }
  }
}
beforeEach(() => {
  const tails = new Map<string, Promise<unknown>>();
  vi.stubGlobal(
    "navigator",
    Object.create(window.navigator, {
      locks: {
        value: {
          request: (key: string, operation: () => unknown) => {
            const next = (tails.get(key) ?? Promise.resolve()).then(operation);
            tails.set(
              key,
              next.catch(() => undefined),
            );
            return next;
          },
        },
      },
    }),
  );
  vi.clearAllMocks();
  window.localStorage.clear();
  mocks.messages.clear()
  mocks.open.mockImplementation((config: { key?: string; onClose?: () => void }) => {
    if (config.key) {
      mocks.messages.set(config.key, config)
    }
  })
  mocks.destroy.mockImplementation((key?: string) => {
    if (!key) {
      mocks.messages.clear()
      return
    }
    const config = mocks.messages.get(key)
    mocks.messages.delete(key)
    config?.onClose?.()
  })
  mocks.serverUrl = "https://research-a.example"
  mocks.userId = "alice"
  mocks.authMode = "multi-user";
  mocks.apiKey = "private-key-a";
  mocks.orgId = null;
  mocks.authSource = "cookie-session";
  useWorkspaceStore.setState({
    workspaceId: "workspace-a",
    workspaceTag: "workspace:a",
    currentNote: draft()
  })
})
describe("Quick Notes save ownership across requests and acknowledgment", () => {
  it.each([
    "server",
    "account",
    "workspace",
    "note",
    "clear",
    "workspace-return",
    "note-return"
  ] as const)(
    "does not write after %s changes during version GET",
    async (change) => {
      const { gate } = await beginSave("GET")
      act(() => changeContext(change))
      const replacement = useWorkspaceStore.getState().currentNote
      await finishSave(gate)
      expect(writes()).toEqual([])
      expect(useWorkspaceStore.getState().currentNote).toBe(replacement)
      expect(mocks.success).not.toHaveBeenCalled()
    }
  )
  it.each(["GET", "PUT", "POST"] as const)(
    "pins the entire %s operation to the captured account and server",
    async (boundary) => {
      const { gate } = await beginSave(boundary)
      await finishSave(gate)
      const request = writes()[0][0]
      expect(request.servicePromptConfig).toMatchObject({
        serverUrl: "https://research-a.example",
        expectedUserId: "alice"
      })
      expect(request.headers).toMatchObject({
        "X-TLDW-Expected-User-ID": "alice",
        "Content-Type": "application/json"
      })
      if (boundary !== "POST")
        expect(request.headers["expected-version"]).toBe("3")
      expect(request.abortSignal).toBeInstanceOf(AbortSignal)
      if (boundary === "GET") {
        const read = mocks.request.mock.calls.find(
          ([request]) =>
            request.method === "GET" &&
            request.path === `/api/v1/notes/${noteId}`
        )![0]
        expect(read.servicePromptConfig).toEqual(request.servicePromptConfig)
        expect(read.abortSignal).toBe(request.abortSignal)
      }
      expect(useWorkspaceStore.getState().currentNote).toMatchObject({
        id: noteId,
        version: 4,
        isDirty: false
      })
    }
  )
  for (const boundary of ["PUT", "POST"] as const) {
    it.each([
      "workspace",
      "note",
      "clear",
      "account",
      "server",
      "clear-then-type"
    ] as const)(
      `retains %s instead of a late ${boundary} acknowledgment`,
      async (change) => {
        const { gate } = await beginSave(boundary)
        act(() => changeContext(change))
        const replacement = useWorkspaceStore.getState().currentNote
        await finishSave(gate)
        expect(useWorkspaceStore.getState().currentNote).toBe(replacement)
        expect(mocks.success).not.toHaveBeenCalled()
      }
    )
  }
  it.each(["GET", "PUT", "POST"] as const)(
    "retains later human edits during %s and uses acknowledged identity/version on the next save",
    async (boundary) => {
      const { gate } = await beginSave(boundary)
      act(() => {
        useWorkspaceStore.getState().updateNoteTitle("Newer title")
        useWorkspaceStore.getState().updateNoteContent("Newer body")
        useWorkspaceStore.getState().updateNoteKeywords(["newer"])
      })
      await finishSave(gate)
      expect(useWorkspaceStore.getState().currentNote).toEqual({
        id: noteId,
        version: 4,
        title: "Newer title",
        content: "Newer body",
        keywords: ["newer"],
        pendingNoteWriteKey: expect.stringContaining(
          'surface:quick-notes:["workspace-a","workspace:a"]:',
        ),
        isDirty: true,
      });
      expect(screen.queryByText(/^Saved$/)).not.toBeInTheDocument();
      fireEvent.click(screen.getByRole("button", { name: /^(Save|Update)$/ }));
      await waitFor(() => expect(writes()).toHaveLength(2));
      expect(writes()[1][0]).toMatchObject({
        path: `/api/v1/notes/${noteId}`,
        method: "PUT",
        headers: { "expected-version": "4" },
        body: {
          title: "Newer title",
          content: "Newer body",
          keywords: ["newer", "workspace:a", "workspace:workspace-a"]
        }
      })
      await waitFor(() =>
        expect(useWorkspaceStore.getState().currentNote.isDirty).toBe(false)
      )
    }
  )
  it("does not acknowledge after unmount", async () => {
    const { gate, view } = await beginSave("PUT")
    const original = useWorkspaceStore.getState().currentNote
    view.unmount()
    await act(async () => {
      gate.resolve()
      await gate.promise
    })
    expect(useWorkspaceStore.getState().currentNote).toBe(original)
    expect(mocks.success).not.toHaveBeenCalled()
  })
})

it("backfills only the exact absent child and retries a lost acknowledgment unchanged", async () => {
  const history = { origin: "knowledge_qa", question: "Original question" }
  const marker = `<!-- tldw-knowledge:v1:${encodeURIComponent(JSON.stringify(history))} -->`
  useWorkspaceStore.setState({
    currentNote: {
      ...draft(),
      content: `Body\n\n${marker}`,
      version: 3,
      knowledge_provenance_state: "absent",
      knowledge_provenance_version: 0
    } as WorkspaceNote
  })
  let first = true
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return []
    if (request.method === "GET") return { ...draft(), version: 4 }
    if (first) {
      first = false
      throw new Error("Lost acknowledgment")
    }
    return {
      ...request.body,
      id: noteId,
      version: 4,
      knowledge_provenance_state: "active",
      knowledge_provenance_version: 1,
      knowledge_provenance_hash: `sha256:${"a".repeat(64)}`,
      knowledge_provenance: history
    }
  })
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.error).toHaveBeenCalled())
  expect(writes()[0][0].body).toMatchObject({
    knowledge_provenance: history,
    expected_provenance_version: 0
  })
  act(() => {
    useWorkspaceStore.getState().updateNoteContent("Newer unsaved draft")
  })
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.success).toHaveBeenCalled())
  expect(writes()[1][0].body).toEqual(writes()[0][0].body)
  expect(writes()[0][0].headers["Idempotency-Key"]).toBeTruthy()
  expect(writes()[1][0].headers).toEqual(writes()[0][0].headers)
  expect(useWorkspaceStore.getState().currentNote).toMatchObject({
    content: "Newer unsaved draft",
    version: 4,
    isDirty: true,
    knowledge_provenance_version: 1
  })
})

it.each(["active", "deleted"] as const)(
  "displays only the %s retained source history",
  async (state) => {
    const history = {
      origin: "knowledge_qa" as const,
      question: "Original evidence question",
      sources: [
        {
          originalId: "foreign-note",
          mediaId: null,
          title: "Original source",
          type: "text" as const,
          sourceType: "notes",
          excerpt: "Retained excerpt",
          url: "javascript:alert(1)"
        }
      ]
    }
    useWorkspaceStore.setState({
      currentNote: {
        ...draft(),
        content: "Edited answer",
        knowledge_provenance_state: state,
        knowledge_provenance: state === "active" ? history : null,
        knowledge_provenance_version: 3
      }
    })
    mocks.request.mockResolvedValue([])
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    if (state === "active") {
      expect(screen.getByText("Original evidence question")).toBeInTheDocument()
      expect(screen.getByText("Retained excerpt")).toBeInTheDocument()
      expect(
        screen.queryByRole("link", { name: "Original source" })
      ).not.toBeInTheDocument()
    } else
      expect(screen.queryByText("Retained excerpt")).not.toBeInTheDocument()
    expect(
      mocks.request.mock.calls.every(
        ([request]) => !request.path.includes("foreign-note")
      )
    ).toBe(true)
  }
)

it("releases a definitively rejected request so corrected Quick Notes input gets a new identity", async () => {
  useWorkspaceStore.setState({
    currentNote: { ...draft(), version: 3, content: "Invalid body" }
  })
  mocks.request.mockImplementation(async (request) => {
    if (request.path.includes("/search/")) return []
    if (request.body?.content === "Invalid body")
      throw Object.assign(new Error("validation rejected"), { status: 422 })
    return { ...request.body, id: noteId, version: 4 }
  })
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.error).toHaveBeenCalled())
  act(() => {
    useWorkspaceStore.getState().updateNoteContent("Corrected body")
  })
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.success).toHaveBeenCalled())
  expect(writes()[1][0].body.content).toBe("Corrected body")
  expect(writes()[1][0].headers["Idempotency-Key"]).not.toBe(
    writes()[0][0].headers["Idempotency-Key"]
  )
})

it.each([
  {
    status: 409,
    detail: { error_code: "notes_provenance_encryption_unsupported" },
    message: "Policy unavailable"
  },
  {
    status: 429,
    detail: "Rate limit exceeded for notes.create",
    message: "Rate limit exceeded for notes.create"
  },
  {
    status: 409,
    detail: { error_code: "notes_organization_sync_not_ready" },
    message: "Notes organization Sync is not ready for writes."
  }
])(
  "preserves a lost-ack create through normalized $status $message",
  async ({ status, detail, message }) => {
    const history = { origin: "knowledge_qa", question: "Original question" }
    const marker = `<!-- tldw-knowledge:v1:${encodeURIComponent(JSON.stringify(history))} -->`
    useWorkspaceStore.setState({
      currentNote: {
        ...draft(),
        id: undefined,
        content: `Original answer\n\n${marker}`
      }
    })
    mocks.request.mockImplementation(async (request) => {
      if (request.path.includes("/search/")) return []
      const attempts = writes().length
      if (attempts === 1) throw new Error("Lost acknowledgment")
      if (attempts === 2)
        throw Object.assign(new Error(message), {
          status,
          details: { detail },
        });
      return { ...request.body, id: request.body.id, version: 1 };
    });
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(writes()).toHaveLength(2));
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Save" })).not.toBeDisabled()
    )
    act(() => {
      useWorkspaceStore.getState().updateNoteContent("Later draft")
    })
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() => expect(mocks.success).toHaveBeenCalled())
    expect(writes()[2][0].headers).toEqual(writes()[0][0].headers)
    expect(writes()[2][0].body).toEqual(writes()[0][0].body)
    expect(writes()[0][0].body.knowledge_provenance).toEqual(history)
    expect(useWorkspaceStore.getState().currentNote.content).toBe("Later draft")
  }
)
it.each(["unchanged", "body", "new-history", "failed", "stale"])(
  "explicit captured provenance replacement preserves independent versions and %s drafts",
  async (change) => {
    const old = {
      origin: "knowledge_qa" as const,
      question: "original",
      sources: []
    }
    const replacement = {
      ...old,
      sources: [
        {
          originalId: "clip",
          excerpt: "",
          mediaId: 71,
          title: "Article",
          type: "website" as const,
          sourceType: "server_article",
          url: "https://example.org",
          snapshotMediaId: 71,
          originalVersion: 9
        }
      ]
    }
    const gate = deferred()
    useWorkspaceStore.setState({
      currentNote: {
        ...draft(),
        version: 40,
        knowledge_provenance_state: "active",
        knowledge_provenance_version: 2,
        knowledge_provenance: old,
        pendingKnowledgeProvenance: replacement
      } as WorkspaceNote
    })
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return []
      if (request.method === "GET")
        return {
          ...draft(),
          version: 41,
          knowledge_provenance_state: "active",
          knowledge_provenance_version: 3,
          knowledge_provenance: old
        }
      await gate.promise
      if (change === "failed") throw Error("offline")
      if (change === "stale") throw { status: 409, message: "version conflict" }
      return {
        ...request.body,
        id: noteId,
        version: 41,
        knowledge_provenance_state: "active",
        knowledge_provenance_version: 3,
        knowledge_provenance: replacement
      }
    })
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    fireEvent.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(writes()).toHaveLength(1))
    expect(writes()[0][0]).toMatchObject({
      headers: { "expected-version": "40" },
      body: {
        expected_provenance_version: 2,
        knowledge_provenance: replacement
      }
    })
    if (change === "body")
      act(() => {
        useWorkspaceStore.getState().updateNoteContent("later human edit")
      })
    if (change === "new-history")
      act(() => {
        useWorkspaceStore.setState({
          currentNote: {
            ...useWorkspaceStore.getState().currentNote,
            pendingKnowledgeProvenance: {
              ...replacement,
              question: "later citation"
            }
          }
        })
      })
    await finishSave(gate)
    const current = useWorkspaceStore.getState().currentNote
    if (change === "failed" || change === "stale")
      expect(current.pendingKnowledgeProvenance).toEqual(replacement)
    else if (change === "new-history")
      expect(current.pendingKnowledgeProvenance?.question).toBe(
        "later citation"
      )
    else expect(current.pendingKnowledgeProvenance).toBeUndefined()
    if (change === "unchanged") expect(current.isDirty).toBe(false)
    if (change === "body") {
      expect(current.content).toBe("later human edit")
      expect(current.isDirty).toBe(true)
    }
  }
)
it("marks an unchanged real cited capture saved after its canonical acknowledgement", async () => {
  useWorkspaceStore.setState({
    currentNote: { title: "", content: "", keywords: [], isDirty: false }
  })
  act(() => {
    useWorkspaceStore.getState().captureToCurrentNote({
      title: "Captured cited answer",
      content:
        "Example Domain is for documentation examples without permission [0].",
      provenance: {
        origin: "knowledge_qa",
        sources: [
          {
            originalId: 5,
            mediaId: 5,
            title: "Example Domain",
            excerpt:
              "This domain is for use in documentation examples without needing permission.",
            type: "document",
            sourceType: "document",
            url: "https://example.com/"
          }
        ]
      }
    })
  })
  mocks.request.mockImplementation(async (request: BgRequestInit) =>
    request.path.includes("/search/")
      ? []
      : {
          ...request.body,
          id: request.body.id,
          version: 1,
          knowledge_provenance_state: "active",
          knowledge_provenance_version: 1,
          knowledge_provenance: request.body.knowledge_provenance
        }
  )
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: "Save" }))
  await waitFor(() => expect(mocks.success).toHaveBeenCalled())
  expect(writes()).toHaveLength(1)
  expect(writes()[0][0].body.keywords).toContain("workspace:workspace-a")
  expect(useWorkspaceStore.getState().currentNote.isDirty).toBe(false)
  expect(screen.getByTestId("quick-notes-saved-indicator")).toBeVisible()
  const currentId = String(useWorkspaceStore.getState().currentNote.id)
  const queue = await readSurfaceOfflineDraftQueue(
    createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId)
  )
  const retained = Object.values(queue).filter(
    (entry) => entry.noteId === currentId
  )
  expect(retained).toHaveLength(1)
  expect(retained[0]).toMatchObject({
    noteId: currentId,
    baseVersion: 1,
    metadata: { quickNotesDirty: false }
  })
  expect(retained[0].pendingWrite).toBeUndefined()
})

it("marks a cited replacement saved after refreshing its missing Note version", async () => {
  const replacement = {
    origin: "knowledge_qa" as const,
    question: "captured",
    sources: []
  }
  useWorkspaceStore.setState({
    currentNote: {
      ...draft(),
      knowledge_provenance_state: "active",
      knowledge_provenance_version: 2,
      knowledge_provenance: { ...replacement, question: "old" },
      pendingKnowledgeProvenance: replacement
    }
  })
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return []
    if (request.method === "GET")
      return {
        ...draft(),
        version: 40,
        knowledge_provenance_state: "active",
        knowledge_provenance_version: 3,
        knowledge_provenance: { ...replacement, question: "remote" }
      }
    return {
      ...request.body,
      id: noteId,
      version: 41,
      knowledge_provenance_state: "active",
      knowledge_provenance_version: 4,
      knowledge_provenance: request.body.knowledge_provenance
    }
  })
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.success).toHaveBeenCalled())
  await waitFor(() =>
    expect(document.querySelector("button.ant-btn-loading")).toBeNull()
  )
  expect(writes()).toHaveLength(1)
  expect(writes()[0][0].body.expected_provenance_version).toBe(3)
  expect(writes()[0][0].headers["expected-version"]).toBe("40")
  expect(useWorkspaceStore.getState().currentNote.isDirty).toBe(false)
  expect(screen.getByTestId("quick-notes-saved-indicator")).toBeVisible()
  const queue = await readSurfaceOfflineDraftQueue(
    createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId)
  )
  const retained = Object.values(queue).filter(
    (entry) => entry.noteId === noteId
  )
  expect(retained).toHaveLength(1)
  expect(retained[0]).toMatchObject({
    noteId,
    baseVersion: 41,
    metadata: { quickNotesDirty: false, knowledge_provenance_version: 4 }
  })
  expect(retained[0].pendingWrite).toBeUndefined()
})

it("version read discovering removed provenance cannot resend a pending replacement", async () => {
  const history = { origin: "reviewed_sources" as const, sources: [] }
  useWorkspaceStore.setState({
    currentNote: {
      ...draft(),
      version: undefined,
      knowledge_provenance_state: "active",
      knowledge_provenance_version: 2,
      knowledge_provenance: history,
      pendingKnowledgeProvenance: { ...history, question: "capture" }
    }
  })
  mocks.request.mockImplementation(async (request: BgRequestInit) =>
    request.path.includes("/search/")
      ? []
      : request.method === "GET"
        ? {
            ...draft(),
            version: 41,
            knowledge_provenance_state: "deleted",
            knowledge_provenance_version: 3
          }
        : { ...request.body, id: noteId, version: 42 }
  )
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(writes()).toHaveLength(1))
  expect(writes()[0][0].body.knowledge_provenance).toBeUndefined()
  expect(writes()[0][0].body.expected_provenance_version).toBeUndefined()
})
it("retains explicit capture history when the acknowledgment does not confirm it", async () => {
  const replacement = {
    origin: "reviewed_sources" as const,
    question: "capture"
  }
  useWorkspaceStore.setState({
    currentNote: {
      ...draft(),
      version: 4,
      knowledge_provenance_state: "active",
      knowledge_provenance_version: 2,
      knowledge_provenance: { origin: "reviewed_sources" },
      pendingKnowledgeProvenance: replacement
    }
  })
  mocks.request.mockImplementation(async (request: BgRequestInit) =>
    request.path.includes("/search/")
      ? []
      : {
          ...request.body,
          id: noteId,
          version: 5,
          knowledge_provenance_state: "active",
          knowledge_provenance_version: 2,
          knowledge_provenance: { origin: "reviewed_sources" }
        }
  )
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(writes()).toHaveLength(1))
  await waitFor(() =>
    expect(document.querySelector("button.ant-btn-loading")).toBeNull()
  )
  expect(
    useWorkspaceStore.getState().currentNote.pendingKnowledgeProvenance
  ).toEqual(replacement)
  expect(mocks.success).not.toHaveBeenCalled()
})

const sourceHistory = (id: string): KnowledgeNoteSource => ({
  originalId: id, excerpt: `Excerpt ${id}`, mediaId: 71,
  title: id, type: "website", sourceType: "web_capture",
  url: "https://article.example/story", snapshotMediaId: 71, originalVersion: 9
})
const originalHistory = {
  origin: "knowledge_qa" as const, question: "Original question",
  trust_state: "uncited_degraded_answer", trust_reason_codes: ["missing_citations"],
  sources: [sourceHistory("A"), sourceHistory("removed")]
}
const pendingHistory = { ...originalHistory, sources: [...originalHistory.sources, sourceHistory("C")] }
const remoteHistory = {
  ...originalHistory, question: "Remote question", trust_reason_codes: ["remote_review"],
  sources: [sourceHistory("A"), sourceHistory("B")]
}
const reconciledHistory = { ...remoteHistory, sources: [...remoteHistory.sources, sourceHistory("C")] }
const prepareCaptureConflict = async () => {
  useWorkspaceStore.setState({ currentNote: {
    ...draft(), content: "Unsaved captured message", version: 40,
    knowledge_provenance_state: "active", knowledge_provenance_version: 2,
    knowledge_provenance: originalHistory, pendingKnowledgeProvenance: pendingHistory
  } })
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return []
    if (request.method === "GET") return {
      ...draft(), title: "Remote title", content: "Remote body", version: 41,
      knowledge_provenance_state: "active", knowledge_provenance_version: 3,
      knowledge_provenance: remoteHistory
    }
    if (writes().length === 1) throw { status: 409, message: "version conflict" }
    return { ...request.body, id: noteId, version: 42,
      knowledge_provenance_state: "active", knowledge_provenance_version: 4,
      knowledge_provenance: request.body.knowledge_provenance || remoteHistory }
  })
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.open).toHaveBeenCalled())
  await waitFor(() => expect(screen.getByRole("button", { name: "Update" })).not.toBeDisabled())
}
const reloadCaptureConflict = () => {
  render(mocks.open.mock.calls.at(-1)![0].content)
  fireEvent.click(screen.getByRole("button", { name: "Reload latest" }))
}
it("capture conflict retry reconciles whole canonical history without resurrecting removed references", async () => {
  await prepareCaptureConflict()
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.success).toHaveBeenCalled())
  const retry = writes()[1][0]
  expect(retry.body.knowledge_provenance).toEqual(reconciledHistory)
  expect(retry.body.expected_provenance_version).toBe(3)
  expect(retry.headers["expected-version"]).toBe("41")
  expect(retry.headers["Idempotency-Key"]).not.toBe(writes()[0][0].headers["Idempotency-Key"])
  expect(readKnowledgeNoteProvenance(retry.body.content)).toEqual(reconciledHistory)
})
it("reload latest retains unsaved capture provenance through the next explicit save", async () => {
  await prepareCaptureConflict()
  reloadCaptureConflict()
  await waitFor(() => expect(mocks.success).toHaveBeenCalled())
  const current = useWorkspaceStore.getState().currentNote
  expect(current.content).toContain("Remote body")
  expect(current.content).toContain("Unsaved captured message")
  expect(current.pendingKnowledgeProvenance).toEqual(reconciledHistory)
  expect(current.isDirty).toBe(true)
  const reload = mocks.request.mock.calls.filter(([request]) => request.method === "GET" && request.path === `/api/v1/notes/${noteId}`).at(-1)![0]
  expect(reload.servicePromptConfig).toMatchObject({ serverUrl: "https://research-a.example", expectedUserId: "alice" })
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(writes()).toHaveLength(2))
  expect(writes()[1][0].body.knowledge_provenance).toEqual(reconciledHistory)
  await waitFor(() => expect(useWorkspaceStore.getState().currentNote.pendingKnowledgeProvenance).toBeUndefined())
})
it.each(["workspace", "workspace-return", "note", "note-return", "clear", "account", "server", "edit"])(
  "reload latest cannot replace a retired %s capture draft",
  async (change) => {
    await prepareCaptureConflict()
    const gate = deferred()
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return []
      await gate.promise
      return { ...draft(), content: "Late remote body", version: 42,
        knowledge_provenance_state: "active", knowledge_provenance_version: 3,
        knowledge_provenance: remoteHistory }
    })
    const callsBefore = mocks.request.mock.calls.length
    reloadCaptureConflict()
    await waitFor(() => expect(mocks.request.mock.calls.length).toBeGreaterThan(callsBefore))
    await act(async () => {
      if (change === "edit")
        useWorkspaceStore.getState().updateNoteContent("Newer local capture draft")
      else changeContext(change)
    })
    const replacement = useWorkspaceStore.getState().currentNote
    await act(async () => { gate.resolve(); await gate.promise })
    expect(useWorkspaceStore.getState().currentNote).toBe(replacement)
    expect(mocks.success).not.toHaveBeenCalled()
  }
)

it.each([
  ["GET", "body"], ["PUT", "body"],
  ["GET", "capture-D"], ["PUT", "capture-D"]
] as const)(
  "rebased save acknowledgment retains remote history through a %s %s edit and second save",
  async (boundary, change) => {
    const localHistory = { ...originalHistory, sources: [sourceHistory("A")] }
    const localPending = { ...localHistory, sources: [...localHistory.sources, sourceHistory("C")] }
    const freshHistory = { ...remoteHistory, sources: [sourceHistory("B")] }
    const acceptedHistory = { ...freshHistory, sources: [...freshHistory.sources, sourceHistory("C")] }
    const nextHistory = change === "body" ? acceptedHistory
      : { ...acceptedHistory, sources: [...acceptedHistory.sources, sourceHistory("D")] }
    const getGate = deferred()
    const putGate = deferred()
    if (boundary === "PUT") getGate.resolve()
    useWorkspaceStore.setState({ currentNote: {
      ...draft(), version: undefined,
      knowledge_provenance_state: "active", knowledge_provenance_version: 2,
      knowledge_provenance: localHistory, pendingKnowledgeProvenance: localPending
    } })
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return []
      if (request.method === "GET") {
        await getGate.promise
        return { ...draft(), version: 41, knowledge_provenance_state: "active",
          knowledge_provenance_version: 3, knowledge_provenance: freshHistory }
      }
      const first = writes().length === 1
      if (first) await putGate.promise
      return { ...request.body, id: noteId, version: first ? 42 : 43,
        knowledge_provenance_state: "active", knowledge_provenance_version: first ? 4 : 5,
        knowledge_provenance: request.body.knowledge_provenance || acceptedHistory }
    })
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    fireEvent.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(mocks.request.mock.calls.some(([request]) =>
      request.method === boundary && request.path === `/api/v1/notes/${noteId}`
    )).toBe(true))
    await act(async () => {
      const state = useWorkspaceStore.getState()
      if (change === "body") state.updateNoteContent("Later human body")
      else state.captureToCurrentNote({
        content: "New capture D", title: "New capture D",
        provenance: { ...localPending, sources: [...localPending.sources, sourceHistory("D")] }
      })
    })
    const newerBody = useWorkspaceStore.getState().currentNote.content
    await act(async () => { getGate.resolve(); await getGate.promise })
    await waitFor(() => expect(writes()).toHaveLength(1))
    const firstBody = structuredClone(writes()[0][0].body)
    expect(firstBody.knowledge_provenance).toEqual(acceptedHistory)
    expect(firstBody.expected_provenance_version).toBe(3)
    expect(writes()[0][0].headers["expected-version"]).toBe("41")
    await act(async () => { putGate.resolve(); await putGate.promise })
    await waitFor(() => expect(mocks.success).toHaveBeenCalledTimes(1))
    const afterAck = structuredClone(useWorkspaceStore.getState().currentNote)
    expect(afterAck.content).toBe(newerBody)
    expect(afterAck.knowledge_provenance).toEqual(acceptedHistory)
    expect(afterAck.knowledge_provenance_version).toBe(4)
    expect(afterAck.version).toBe(42)
    expect(afterAck.isDirty).toBe(true)
    expect(writes()[0][0].body).toEqual(firstBody)
    await waitFor(() => expect(screen.getByRole("button", { name: "Update" })).not.toBeDisabled())
    fireEvent.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(mocks.success).toHaveBeenCalledTimes(2))
    const second = writes()[1][0]
    if (change === "body") expect(second.body.knowledge_provenance).toBeUndefined()
    else expect(second.body.knowledge_provenance).toEqual(nextHistory)
    expect(readKnowledgeNoteProvenance(second.body.content)).toEqual(nextHistory)
    expect(second.headers["expected-version"]).toBe("42")
    expect(second.headers["Idempotency-Key"]).not.toBe(writes()[0][0].headers["Idempotency-Key"])
    expect(afterAck.pendingKnowledgeProvenance).toEqual(change === "body" ? undefined : nextHistory)
    expect(useWorkspaceStore.getState().currentNote.knowledge_provenance).toEqual(nextHistory)
    expect(useWorkspaceStore.getState().currentNote.pendingKnowledgeProvenance).toBeUndefined()
    expect(useWorkspaceStore.getState().currentNote.knowledge_provenance?.sources?.map(source => source.originalId))
      .toEqual(change === "body" ? ["B", "C"] : ["B", "C", "D"])
  }
)

function CollapsibleQuickNotes() {
  const [expanded, setExpanded] = React.useState(true)
  return expanded ? <QuickNotesSection onCollapse={() => setExpanded(false)} /> :
    <button onClick={() => setExpanded(true)}>Reopen Quick Notes</button>
}

it("keeps the content base after a conflict until explicit reload and merge", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), version: 40 } })
  let remoteBody = "Remote edited body"
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return []
    if (request.method === "GET") return { ...draft(), content: remoteBody, version: 41 }
    if (request.headers?.["expected-version"] !== "41")
      throw Object.assign(new Error("version conflict"), { status: 409 })
    remoteBody = String(request.body.content)
    return { ...request.body, id: noteId, version: 42 }
  })
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.open).toHaveBeenCalledTimes(1))
  expect(useWorkspaceStore.getState().currentNote.version).toBe(40)
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(mocks.open).toHaveBeenCalledTimes(2))
  expect(remoteBody).toBe("Remote edited body")
  expect(writes()[1][0].headers["expected-version"]).toBe("40")
  render(mocks.open.mock.calls[1][0].content)
  fireEvent.click(screen.getByRole("button", { name: "Reload latest" }))
  await waitFor(() => expect(useWorkspaceStore.getState().currentNote.version).toBe(41))
  expect(useWorkspaceStore.getState().currentNote.content).toContain("Remote edited body")
  expect(useWorkspaceStore.getState().currentNote.content).toContain("Original draft body")
  fireEvent.click(screen.getByRole("button", { name: "Update" }))
  await waitFor(() => expect(useWorkspaceStore.getState().currentNote.version).toBe(42))
})

it.each(["unchanged", "newer", "versioned-new"])("reconciles a committed create after collapse with %s edits", async (change) => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined, version: change === "versioned-new" ? 1 : undefined } })
  const notes = new Map<string, Record<string, unknown>>()
  const receipts = new Map<string, Record<string, unknown>>()
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return []
    const key = String(request.headers?.["Idempotency-Key"])
    if (receipts.has(key)) return receipts.get(key)
    const id = String(request.body.id || crypto.randomUUID())
    const saved = { ...request.body, id, version: 1 }
    notes.set(id, saved)
    receipts.set(key, saved)
    throw new Error("Committed, response dropped")
  })
  render(<CollapsibleQuickNotes />)
  fireEvent.click(screen.getByRole("button", { name: "Save" }))
  await waitFor(() => expect(mocks.error).toHaveBeenCalled())
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }))
  if (change === "newer") act(() => { useWorkspaceStore.getState().updateNoteContent("Newer local body") })
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }))
  fireEvent.click(await screen.findByRole("button", { name: "Save" }))
  await waitFor(() => expect(writes()).toHaveLength(2))
  expect(notes.size).toBe(1)
  await waitFor(() => expect(mocks.success).toHaveBeenCalled())
  expect(writes()[1][0].body).toEqual(writes()[0][0].body)
  expect(writes()[1][0].headers).toEqual(writes()[0][0].headers)
  expect(writes()[0][0].body.id).toMatch(/^[a-f0-9-]{36}$/)
  expect(useWorkspaceStore.getState().currentNote).toMatchObject({
    id: writes()[0][0].body.id,
    content: change === "newer" ? "Newer local body" : "Original draft body",
    isDirty: change === "newer"
  })
})

it("does not dispatch when persistent operation retention fails", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } })
  mocks.request.mockResolvedValue([])
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  await screen.findByRole("button", { name: "Save" })
  const prototype = Object.getPrototypeOf(window.localStorage) as Storage
  const original = prototype.setItem
  const write = vi.spyOn(prototype, "setItem").mockImplementation(function (key, value) {
    if (key.startsWith("tldw:notesOfflineDraftQueue:v1")) throw new Error("Storage full")
    return original.call(this, key, value)
  })
  fireEvent.click(screen.getByRole("button", { name: "Save" }))
  await waitFor(() => expect(mocks.error).toHaveBeenCalled())
  expect(writes()).toHaveLength(0)
  write.mockRestore()
})

it.each(["workspace", "account", "clear-then-type"])("does not recover an uncertain operation into another %s after collapse", async (change) => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } })
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return []
    if (writes().length === 1) throw new Error("Response lost")
    return { ...request.body, id: request.body.id, version: 1 }
  })
  render(<CollapsibleQuickNotes />)
  fireEvent.click(screen.getByRole("button", { name: "Save" }))
  await waitFor(() => expect(mocks.error).toHaveBeenCalled())
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }))
  act(() => { changeContext(change) })
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }))
  fireEvent.click(await screen.findByRole("button", { name: "Save" }))
  await waitFor(() => expect(mocks.success).toHaveBeenCalled())
  expect(writes()[1][0].headers["Idempotency-Key"]).not.toBe(writes()[0][0].headers["Idempotency-Key"])
  expect(writes()[1][0].body.id).not.toBe(writes()[0][0].body.id)
})

it("publishes the canonical create identity before collapse interrupts asynchronous checkpoint retirement", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } })
  const notes = new Map<string, Record<string, unknown>>()
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    const id = String(request.body.id || crypto.randomUUID());
    const saved = { ...request.body, id, version: 1 };
    notes.set(id, saved);
    return saved;
  });
  const gate = deferred();
  const set = PlasmoStorage.prototype.set;
  const retiring = vi
    .spyOn(PlasmoStorage.prototype, "set")
    .mockImplementation(async function (key, value) {
      if (value?.value?.metadata?.quickNotesAcceptedKey) await gate.promise;
      return set.call(this, key, value);
    });
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() =>
    expect(
      retiring.mock.calls.some(
        ([, value]) => value?.value?.metadata?.quickNotesAcceptedKey,
      ),
    ).toBe(true),
  );
  expect(useWorkspaceStore.getState().currentNote.id).toBe(
    writes()[0][0].body.id,
  );
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  await act(async () => {
    gate.resolve();
    await gate.promise;
  });
  retiring.mockRestore();
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  expect(
    document.body.contains(
      await screen.findByRole("button", { name: "Update" }),
    ),
  ).toBe(true);
  expect(notes.size).toBe(1);
});

it.each(["base-path", "org", "auth-source"])(
  "refuses retained Quick Notes adoption after a same-owner %s service change",
  async (change) => {
    mocks.serverUrl = "https://shared.example/server-a";
    useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      throw new Error("Committed, response dropped");
    });
    render(<CollapsibleQuickNotes />);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
    const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
    const retained = await readSurfaceOfflineDraftQueue(owner);
    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    if (change === "base-path")
      mocks.serverUrl = "https://shared.example/server-b";
    if (change === "org") mocks.orgId = 2;
    if (change === "auth-source") mocks.authSource = "manual";
    expect(createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId)).toBe(
      owner,
    );
    fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(2));
    expect(writes()).toHaveLength(1);
    expect(await readSurfaceOfflineDraftQueue(owner)).toEqual(retained);
  },
);

it("flushes the real coalesced recovery pointer before a fresh Note is dispatched", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } })
  await act(async () => {
    await flushWorkspacePersistence()
  })
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return []
    if (request.method === "POST") {
      const persistence = useWorkspaceStore.persist.getOptions()
      const stored = await persistence.storage!.getItem(persistence.name)
      expect(
        stored?.state.workspaceSnapshots?.["workspace-a"]?.currentNote
          .pendingNoteWriteKey
      ).toBe(useWorkspaceStore.getState().currentNote.pendingNoteWriteKey)
      expect(
        useWorkspaceStore.getState().currentNote.pendingNoteWriteKey
      ).toMatch(/^surface:quick-notes:/)
    }
    return { ...request.body, id: request.body.id, version: 1 }
  })
  vi.useFakeTimers()
  // Chrome can defer idle delivery; keep the real coalescer buffered until its explicit drain.
  vi.stubGlobal("requestIdleCallback", () => 0)
  vi.stubGlobal("cancelIdleCallback", vi.fn())
  const view = render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
  try {
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Save" }))
    })
    expect(writes()).toHaveLength(1)
    expect(mocks.error).not.toHaveBeenCalled()
    expect(writes()[0][0].body.content).toBe("Original draft body")
    expect(writes()[0][0].servicePromptConfig.expectedUserId).toBe("alice")
  } finally {
    view.unmount()
    await flushWorkspacePersistence()
    vi.unstubAllGlobals()
    vi.useRealTimers()
  }
})

it("refuses dispatch if the operation record succeeds but the real Workspace pointer persistence fails", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  // The coalescing persist writer defers the setup write above; drain it so
  // the captured baseline envelope reflects the id-less draft BEFORE the
  // quota spy goes up (otherwise the spy swallows the setup write too).
  await act(async () => {
    await flushWorkspacePersistence();
  });
  const originalEnvelope = localStorage.getItem(WORKSPACE_STORAGE_KEY);
  const prototype = Object.getPrototypeOf(localStorage) as Storage;
  const write = prototype.setItem;
  const failed = vi
    .spyOn(prototype, "setItem")
    .mockImplementation(function (key, value) {
      if (key.startsWith(WORKSPACE_STORAGE_KEY))
        throw new DOMException("Quota full", "QuotaExceededError");
      return write.call(this, key, value);
    });
  const notes = new Map<string, Record<string, unknown>>();
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    notes.set(String(request.body.id), request.body);
    throw new Error("Committed, response dropped");
  });
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
  expect(
    Object.keys(
      await readSurfaceOfflineDraftQueue(
        createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId),
      ),
    ),
  ).toHaveLength(1);
  expect(localStorage.getItem(WORKSPACE_STORAGE_KEY)).toBe(originalEnvelope);
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  expect(
    useWorkspaceStore.getState().currentNote.pendingNoteWriteKey,
  ).toBeUndefined();
  failed.mockRestore();
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(2));
  expect(notes.size).toBe(1);
  expect(writes()).toHaveLength(1);
});

it("refuses dispatch while the existing Workspace adapter delays pointer persistence without replacing newer edits", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  const storage = useWorkspaceStore.persist.getOptions().storage!;
  const originalSet = storage.setItem.bind(storage);
  const gate = deferred();
  const delayed = vi
    .spyOn(storage, "setItem")
    .mockImplementation(async (name, value) => {
      await gate.promise;
      return originalSet(name, value);
    });
  mocks.request.mockImplementation(async (request: BgRequestInit) =>
    request.path.includes("/search/")
      ? []
      : { ...request.body, id: request.body.id, version: 1 },
  );
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(delayed).toHaveBeenCalled());
  act(() => {
    useWorkspaceStore
      .getState()
      .updateNoteContent("Newer edit during delayed persistence");
  });
  await waitFor(() => expect(mocks.error).toHaveBeenCalled());
  expect(writes()).toHaveLength(0);
  expect(useWorkspaceStore.getState().currentNote.content).toBe(
    "Newer edit during delayed persistence",
  );
  await act(async () => {
    gate.resolve();
    await gate.promise;
  });
  delayed.mockRestore();
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  expect(useWorkspaceStore.getState().currentNote.content).toBe(
    "Newer edit during delayed persistence",
  );
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.success).toHaveBeenCalled());
  expect(writes()).toHaveLength(1);
  expect(writes()[0][0].body.content).toBe("Original draft body");
  expect(useWorkspaceStore.getState().currentNote.content).toBe(
    "Newer edit during delayed persistence",
  );
});

it("refuses dispatch when the real persisted Workspace snapshot cannot be read", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  const storage = useWorkspaceStore.persist.getOptions().storage!;
  const read = vi
    .spyOn(storage, "getItem")
    .mockRejectedValue(new Error("Workspace storage unavailable"));
  mocks.request.mockResolvedValue([]);
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.error).toHaveBeenCalled());
  expect(writes()).toHaveLength(0);
  expect(
    Object.keys(
      await readSurfaceOfflineDraftQueue(
        createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId),
      ),
    ),
  ).toHaveLength(1);
  read.mockRestore();
});

it.each(["quota", "migration"])(
  "recovers a pointerless canonical UUID update after %s without replacing newer edits",
  async (boundary) => {
    useWorkspaceStore.setState({ currentNote: { ...draft(), version: 3 } });
    const serverSnapshot = buildWorkspaceSnapshot(useWorkspaceStore.getState());
    if (boundary === "migration")
      localStorage.setItem(
        "tldw:research-workspace:migration:tombstone:workspace-a",
        JSON.stringify({
          legacyWorkspaceId: "workspace-a",
          serverWorkspaceId: "workspace-a",
          migrationId: "migration-a",
          contentRetained: false,
          deletedAt: "2026-10-08T00:00:00Z",
        }),
      );
    const prototype = Object.getPrototypeOf(localStorage) as Storage;
    const originalWrite = prototype.setItem;
    const failing = vi
      .spyOn(prototype, "setItem")
      .mockImplementation(function (key, value) {
        if (boundary === "quota" && key.startsWith(WORKSPACE_STORAGE_KEY))
          throw new DOMException("Quota full", "QuotaExceededError");
        return originalWrite.call(this, key, value);
      });
    const receipts = new Map<string, Record<string, unknown>>();
    let version = 3;
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      const key = String(request.headers?.["Idempotency-Key"]);
      if (receipts.has(key)) return receipts.get(key);
      expect(request.path).toBe(`/api/v1/notes/${noteId}`);
      expect(request.method).toBe("PUT");
      expect(request.headers?.["expected-version"]).toBe("3");
      version += 1;
      const saved = { ...request.body, id: noteId, version };
      receipts.set(key, saved);
      throw new Error("Committed update, response dropped");
    });
    render(<CollapsibleQuickNotes />);
    fireEvent.click(screen.getByRole("button", { name: "Update" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
    expect(writes()).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    await act(async () => {
      await useWorkspaceStore.persist.rehydrate();
    });
    failing.mockRestore();
    if (boundary === "migration")
      act(() => {
        useWorkspaceStore.getState().restoreServerWorkspace(serverSnapshot);
      });
    expect(
      useWorkspaceStore.getState().currentNote.pendingNoteWriteKey,
    ).toBeUndefined();
    act(() => {
      useWorkspaceStore
        .getState()
        .updateNoteContent("Newer edit after restoring the canonical Note");
    });
    fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
    fireEvent.click(screen.getByRole("button", { name: "Update" }));
    await waitFor(() => expect(mocks.success).toHaveBeenCalled());
    expect(writes()[1][0]).toMatchObject({
      body: writes()[0][0].body,
      headers: writes()[0][0].headers,
      path: writes()[0][0].path,
      method: "PUT",
    });
    expect(version).toBe(4);
    expect(useWorkspaceStore.getState().currentNote.content).toBe(
      "Newer edit after restoring the canonical Note",
    );
    expect(useWorkspaceStore.getState().currentNote.isDirty).toBe(true);
  },
);

it("allows a genuinely unbound new Quick Note in a migrated server Workspace", async () => {
  localStorage.setItem(
    "tldw:research-workspace:migration:tombstone:workspace-a",
    JSON.stringify({
      legacyWorkspaceId: "workspace-a",
      serverWorkspaceId: "workspace-a",
      migrationId: "migration-a",
      contentRetained: false,
      deletedAt: "2026-10-08T00:00:00Z",
    }),
  );
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  mocks.request.mockImplementation(async (request: BgRequestInit) =>
    request.path.includes("/search/")
      ? []
      : { ...request.body, id: request.body.id, version: 1 },
  );
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.success).toHaveBeenCalled());
  expect(writes()).toHaveLength(1);
  expect(mocks.error).not.toHaveBeenCalled();
  expect(
    Object.values(
      await readSurfaceOfflineDraftQueue(
        createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId),
      ),
    )[0].noteId,
  ).toBe(writes()[0][0].body.id);
});

it.each(["newer", "cleared", "replaced", "authority", "workspace", "multiple"])(
  "explicitly retries a migrated create after remount without adopting it into a %s draft",
  async (boundary) => {
    localStorage.setItem(
      "tldw:research-workspace:migration:tombstone:workspace-a",
      JSON.stringify({
        legacyWorkspaceId: "workspace-a",
        serverWorkspaceId: "workspace-a",
        migrationId: "migration-a",
        contentRetained: false,
        deletedAt: "2026-10-08T00:00:00Z",
      }),
    );
    useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
    const serverSnapshot = buildWorkspaceSnapshot(useWorkspaceStore.getState());
    const receipts = new Map<string, Record<string, unknown>>();
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      const key = String(request.headers?.["Idempotency-Key"]);
      if (receipts.has(key)) return receipts.get(key);
      receipts.set(key, { ...request.body, id: request.body.id, version: 1 });
      throw new Error("Committed create, response dropped");
    });
    render(<CollapsibleQuickNotes />);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
    expect(writes()).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    await act(async () => {
      await useWorkspaceStore.persist.rehydrate();
    });
    act(() => {
      useWorkspaceStore.getState().restoreServerWorkspace(serverSnapshot);
    });
    expect(
      useWorkspaceStore.getState().currentNote.pendingNoteWriteKey,
    ).toBeUndefined();
    act(() => {
      if (boundary === "cleared") {
        useWorkspaceStore.getState().clearCurrentNote();
        useWorkspaceStore
          .getState()
          .updateNoteContent("Different draft after Clear");
      } else if (boundary === "replaced")
        useWorkspaceStore
          .getState()
          .loadNote({ ...draft(otherId), id: otherId, version: 8 });
      else
        useWorkspaceStore
          .getState()
          .updateNoteContent("Newer live draft after remount");
    });
    fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
    fireEvent.click(screen.getByRole("button", { name: /^(Save|Update)$/ }));
    await waitFor(() => expect(mocks.open).toHaveBeenCalled());
    expect(writes()).toHaveLength(1);
    const action = mocks.open.mock.calls.at(-1)![0];
    const recovery = render(action.content);
    expect(screen.getByText(/Alice draft/)).toBeTruthy();
    if (boundary === "authority") mocks.serverUrl += "/other-service";
    if (boundary === "workspace")
      act(() => {
        useWorkspaceStore.setState({
          workspaceId: "workspace-b",
          workspaceTag: "workspace:b",
        });
      });
    if (boundary === "multiple") {
      const owner = createNotesGraphAuthorityScope(
        mocks.serverUrl,
        mocks.userId,
      );
      const entry = Object.values(await readSurfaceOfflineDraftQueue(owner))[0];
      await retainSurfaceOfflineDraft(owner, {
        ...entry,
        key: entry.key + ":other",
        pendingWrite: {
          ...entry.pendingWrite!,
          key: "other-key",
          body: { ...entry.pendingWrite!.body, id: otherId },
        },
      });
    }
    const liveDraft = useWorkspaceStore.getState().currentNote;
    fireEvent.click(
      screen.getByRole("button", { name: "Retry previous save" }),
    );
    if (["authority", "workspace", "multiple"].includes(boundary)) {
      await waitFor(() =>
        expect(mocks.error.mock.calls.length).toBeGreaterThan(1),
      );
      expect(writes()).toHaveLength(1);
    } else {
      await waitFor(() => expect(writes()).toHaveLength(2));
      expect(writes()[1][0]).toMatchObject({
        body: writes()[0][0].body,
        headers: writes()[0][0].headers,
        method: "POST",
      });
      expect(writes()[1][0].abortSignal).not.toBe(writes()[0][0].abortSignal);
      await waitFor(async () => {
        const rows = Object.values(
          await readSurfaceOfflineDraftQueue(
            createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId),
          ),
        );
        expect(rows).toHaveLength(1);
        expect(rows[0]).toMatchObject({
          noteId: writes()[0][0].body.id,
          baseVersion: 1,
          metadata: {
            quickNotesAcceptedKey: writes()[0][0].headers["Idempotency-Key"],
            quickNotesDirty: false,
          },
        });
        expect(rows[0].pendingWrite).toBeUndefined();
        expect(rows[0].metadata?.quickNotesAuthorityId).toBeTruthy();
      });
      expect(receipts.size).toBe(1);
    }
    expect(useWorkspaceStore.getState().currentNote).toBe(liveDraft);
    recovery.unmount();
  },
);

it.each(["ambiguous", "different-body-id"])(
  "refuses a pointerless canonical update with %s recovery",
  async (boundary) => {
    useWorkspaceStore.setState({ currentNote: { ...draft(), version: 3 } });
    const serverSnapshot = buildWorkspaceSnapshot(useWorkspaceStore.getState());
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      throw new Error("Committed update, response dropped");
    });
    render(<CollapsibleQuickNotes />);
    fireEvent.click(screen.getByRole("button", { name: "Update" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    await act(async () => {
      await useWorkspaceStore.persist.rehydrate();
    });
    act(() => {
      useWorkspaceStore.getState().restoreServerWorkspace(serverSnapshot);
    });
    const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
    const entry = Object.values(await readSurfaceOfflineDraftQueue(owner))[0];
    await retainSurfaceOfflineDraft(owner, {
      ...entry,
      key: entry.key + ":other",
      pendingWrite: {
        ...entry.pendingWrite!,
        key: "competing-update",
        body: {
          ...entry.pendingWrite!.body,
          ...(boundary === "different-body-id" ? { id: otherId } : {}),
        },
      },
    });
    if (boundary === "different-body-id") {
      const { retireSurfaceOfflineDraft } =
        await import("@/components/Notes/notes-manager-utils");
      await retireSurfaceOfflineDraft(
        owner,
        entry.key,
        entry.pendingWrite!.key,
      );
    }
    const retained = await readSurfaceOfflineDraftQueue(owner);
    fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
    fireEvent.click(screen.getByRole("button", { name: "Update" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(2));
    expect(writes()).toHaveLength(1);
    expect(await readSurfaceOfflineDraftQueue(owner)).toEqual(retained);
    expect(useWorkspaceStore.getState().currentNote).toEqual(
      serverSnapshot.currentNote,
    );
  },
);


it("refuses a rotated single-user key through the real captured Quick Notes snapshot after remount", async () => {
  mocks.authMode = "single-user";
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    throw new Error("Committed create, response dropped");
  });
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
  const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
  const retained = await readSurfaceOfflineDraftQueue(owner);
  expect(writes()).toHaveLength(1);
  expect(JSON.stringify(retained)).not.toContain(mocks.apiKey);
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  mocks.apiKey = "private-key-b";
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(2));
  expect(writes()).toHaveLength(1);
  expect(await readSurfaceOfflineDraftQueue(owner)).toEqual(retained);
});

it.each(["422", "409", "policy", "uncertain"])(
  "handles explicit migrated recovery %s using only its rejected operation",
  async (boundary) => {
    localStorage.setItem(
      "tldw:research-workspace:migration:tombstone:workspace-a",
      JSON.stringify({
        legacyWorkspaceId: "workspace-a",
        serverWorkspaceId: "workspace-a",
        migrationId: "migration-a",
        contentRetained: false,
        deletedAt: "2026-10-08T00:00:00Z",
      }),
    );
    useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
    const serverSnapshot = buildWorkspaceSnapshot(useWorkspaceStore.getState());
    const readback = deferred();
    let definitive = false;
    let deliberate = false;
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      if (request.method === "GET") {
        await readback.promise;
        return {
          ...draft(otherId),
          version: 19,
          knowledge_provenance_state: "active",
          knowledge_provenance_version: 19,
        };
      }
      if (deliberate)
        return { ...request.body, id: request.body.id, version: 1 };
      if (!definitive)
        throw new Error("Response lost before execution can be confirmed");
      if (boundary === "uncertain") throw new Error("Still uncertain");
      if (boundary === "policy")
        throw Object.assign(
          new Error("notes_provenance_encryption_unsupported"),
          { status: 409, code: "notes_provenance_encryption_unsupported" },
        );
      throw Object.assign(new Error("Rejected previous operation"), {
        status: Number(boundary),
      });
    });
    render(<CollapsibleQuickNotes />);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
    const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
    const retained = await readSurfaceOfflineDraftQueue(owner);
    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    await act(async () => {
      await useWorkspaceStore.persist.rehydrate();
    });
    act(() => {
      useWorkspaceStore.getState().restoreServerWorkspace(serverSnapshot);
      useWorkspaceStore
        .getState()
        .setCurrentNote({
          ...draft(boundary === "409" ? otherId : undefined),
          id: boundary === "409" ? otherId : undefined,
          content: "An unrelated deliberate new draft",
          version: boundary === "409" ? 8 : undefined,
        });
    });
    fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
    fireEvent.click(screen.getByRole("button", { name: /^(Save|Update)$/ }));
    await waitFor(() => expect(mocks.open).toHaveBeenCalled());
    const recovery = render(mocks.open.mock.calls.at(-1)![0].content);
    const live = useWorkspaceStore.getState().currentNote;
    definitive = true;
    fireEvent.click(
      screen.getByRole("button", { name: "Retry previous save" }),
    );
    await waitFor(() => expect(writes()).toHaveLength(2));
    if (boundary === "409") {
      // Replace while the old shared catch would have a canonical head GET pending.
      await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
      });
      act(() => {
        useWorkspaceStore
          .getState()
          .setCurrentNote({
            ...draft(noteId),
            id: noteId,
            content: "Replacement while readback would be pending",
            version: 11,
          });
      });
      const replacement = useWorkspaceStore.getState().currentNote;
      await act(async () => {
        readback.resolve();
        await readback.promise;
      });
      await waitFor(() =>
        expect(document.querySelector("button.ant-btn-loading")).toBeNull(),
      );
      expect(
        mocks.request.mock.calls.filter(
          ([r]) => r.method === "GET" && !r.path.includes("/search/"),
        ),
      ).toHaveLength(0);
      expect(useWorkspaceStore.getState().currentNote).toBe(replacement);
      expect(
        mocks.open.mock.calls.some(
          ([m]) => m.key === "workspace-note-version-conflict",
        ),
      ).toBe(false);
    } else {
      await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(2));
      expect(useWorkspaceStore.getState().currentNote).toBe(live);
    }
    if (boundary === "422" || boundary === "409") {
      expect(await readSurfaceOfflineDraftQueue(owner)).toEqual({});
      if (boundary === "422") {
        deliberate = true;
        fireEvent.click(screen.getByRole("button", { name: "Save" }));
        await waitFor(() => expect(mocks.success).toHaveBeenCalled());
        expect(mocks.error).toHaveBeenCalledTimes(2);
        const accepted = Object.values(await readSurfaceOfflineDraftQueue(owner))[0];
        expect(accepted.noteId).toBe(writes()[2][0].body.id);
        expect(accepted.pendingWrite).toBeUndefined();
        expect(writes()).toHaveLength(3);
        expect(writes()[2][0].body.content).toBe(
          "An unrelated deliberate new draft",
        );
        expect(writes()[2][0].body.id).not.toBe(writes()[0][0].body.id);
        expect(writes()[2][0].headers["Idempotency-Key"]).not.toBe(
          writes()[0][0].headers["Idempotency-Key"],
        );
      }
    } else expect(await readSurfaceOfflineDraftQueue(owner)).toEqual(retained);
    recovery.unmount();
  },
);

it("retains accepted create identity when canonical acknowledgement cannot persist to the real Workspace adapter", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
  const prototype = Object.getPrototypeOf(localStorage) as Storage;
  const originalWrite = prototype.setItem;
  let acceptedId: string | undefined;
  const serverNotes = new Map<string, Record<string, unknown>>();
  const failed = vi
    .spyOn(prototype, "setItem")
    .mockImplementation(function (key, value) {
      if (acceptedId && key.startsWith(WORKSPACE_STORAGE_KEY))
        throw new DOMException(
          "Quota full during acknowledgement",
          "QuotaExceededError",
        );
      return originalWrite.call(this, key, value);
    });
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    acceptedId = String(request.body.id);
    serverNotes.set(acceptedId, request.body);
    return { ...request.body, id: request.body.id, version: 1 };
  });
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() =>
    expect(
      mocks.success.mock.calls.length + mocks.error.mock.calls.length,
    ).toBeGreaterThan(0),
  );
  expect(serverNotes.size).toBe(1);
  const accepted = acceptedId;
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  failed.mockRestore();
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  const restored = useWorkspaceStore.getState().currentNote;
  const retained = await readSurfaceOfflineDraftQueue(owner);
  expect({
    canonical: restored.id === accepted,
    recoverable: Object.keys(retained).length > 0,
  }).not.toEqual({ canonical: false, recoverable: false });
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  fireEvent.click(screen.getByRole("button", { name: /^(Save|Update)$/ }));
  await waitFor(() => expect(writes()).toHaveLength(2));
  expect(serverNotes.size).toBe(1);
});

it("does not create a second generated Note after acknowledged Workspace persistence loss and rehydrate", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
  const prototype = Object.getPrototypeOf(localStorage) as Storage;
  const originalWrite = prototype.setItem;
  let acceptedId: string | undefined;
  const serverNotes = new Map<string, Record<string, unknown>>();
  const failed = vi
    .spyOn(prototype, "setItem")
    .mockImplementation(function (key, value) {
      if (acceptedId && key.startsWith(WORKSPACE_STORAGE_KEY))
        throw new DOMException(
          "Quota full during acknowledgement",
          "QuotaExceededError",
        );
      return originalWrite.call(this, key, value);
    });
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    acceptedId = String(request.body.id);
    serverNotes.set(acceptedId, request.body);
    return { ...request.body, id: request.body.id, version: 1 };
  });
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() =>
    expect(
      mocks.success.mock.calls.length + mocks.error.mock.calls.length,
    ).toBeGreaterThan(0),
  );
  expect(serverNotes.size).toBe(1);
  const accepted = acceptedId;
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  failed.mockRestore();
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  const restored = useWorkspaceStore.getState().currentNote;
  const retained = await readSurfaceOfflineDraftQueue(owner);
  expect(
    restored.id === accepted ||
      Object.values(retained).some(
        (entry) => entry.pendingWrite?.body.id === accepted,
      ),
  ).toBe(true);
  act(() => {
    useWorkspaceStore
      .getState()
      .updateNoteContent("Newer edit after acknowledgement storage loss");
  });
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  fireEvent.click(screen.getByRole("button", { name: /^(Save|Update)$/ }));
  await waitFor(() => expect(writes()).toHaveLength(2));
  await waitFor(() => expect(mocks.success).toHaveBeenCalled());
  expect(writes()[1][0]).toMatchObject({
    body: writes()[0][0].body,
    headers: writes()[0][0].headers,
    method: "POST",
  });
  expect(serverNotes.size).toBe(1);
  expect(useWorkspaceStore.getState().currentNote).toMatchObject({
    id: accepted,
    content: "Newer edit after acknowledgement storage loss",
    isDirty: true,
  });
});

it.each(["delayed", "unreadable", "replacement"])(
  "preserves the accepted operation through %s canonical acknowledgement readback",
  async (boundary) => {
    useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
    const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
    const storage = useWorkspaceStore.persist.getOptions().storage!;
    const gate = deferred();
    const getItem = storage.getItem.bind(storage);
    const setItem = storage.setItem.bind(storage);
    let acceptedId: string | undefined;
    const serverNotes = new Map<string, Record<string, unknown>>();
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      acceptedId = String(request.body.id);
      serverNotes.set(acceptedId, request.body);
      return { ...request.body, id: request.body.id, version: 1 };
    });
    const delayed = vi
      .spyOn(storage, "setItem")
      .mockImplementation(async (key, value) => {
        if (
          boundary === "delayed" &&
          acceptedId &&
          value.state.workspaceSnapshots?.["workspace-a"]?.currentNote.id ===
            acceptedId
        )
          await gate.promise;
        return setItem(key, value);
      });
    const reading = vi
      .spyOn(storage, "getItem")
      .mockImplementation(async (key) => {
        if (acceptedId && boundary === "unreadable")
          throw new Error("Acknowledgement snapshot unreadable");
        if (acceptedId && boundary === "replacement") await gate.promise;
        return getItem(key);
      });
    render(<CollapsibleQuickNotes />);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    if (boundary === "replacement") {
      await waitFor(() => expect(reading.mock.calls.length).toBeGreaterThan(1));
      act(() => {
        useWorkspaceStore
          .getState()
          .loadNote({ ...draft(otherId), id: otherId, version: 8 });
      });
      const replacement = useWorkspaceStore.getState().currentNote;
      await act(async () => {
        gate.resolve();
        await gate.promise;
      });
      await waitFor(() =>
        expect(document.querySelector("button.ant-btn-loading")).toBeNull(),
      );
      expect(useWorkspaceStore.getState().currentNote).toBe(replacement);
      expect(
        Object.values(await readSurfaceOfflineDraftQueue(owner))[0].pendingWrite
          ?.body.id,
      ).toBe(acceptedId);
    } else {
      await waitFor(() => expect(mocks.error).toHaveBeenCalled());
      expect(
        Object.values(await readSurfaceOfflineDraftQueue(owner))[0].pendingWrite
          ?.body.id,
      ).toBe(acceptedId);
      act(() => {
        useWorkspaceStore
          .getState()
          .updateNoteContent(
            "Newer edit while the acknowledged identity is pending",
          );
      });
      await act(async () => {
        gate.resolve();
        await gate.promise;
      });
      delayed.mockRestore();
      reading.mockRestore();
      fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
      await act(async () => {
        await useWorkspaceStore.persist.rehydrate();
      });
      fireEvent.click(
        screen.getByRole("button", { name: "Reopen Quick Notes" }),
      );
      fireEvent.click(screen.getByRole("button", { name: /^(Save|Update)$/ }));
      await waitFor(() => expect(mocks.success).toHaveBeenCalled());
      expect(writes()[1][0]).toMatchObject({
        body: writes()[0][0].body,
        headers: writes()[0][0].headers,
      });
      expect(serverNotes.size).toBe(1);
      expect(useWorkspaceStore.getState().currentNote).toMatchObject({
        id: acceptedId,
        content: "Newer edit while the acknowledged identity is pending",
        isDirty: true,
      });
    }
    delayed.mockRestore();
    reading.mockRestore();
  },
);

it("keeps a migrated acknowledged new create recoverable until explicit previous-save confirmation without adopting its ID", async () => {
  localStorage.setItem(
    "tldw:research-workspace:migration:tombstone:workspace-a",
    JSON.stringify({
      legacyWorkspaceId: "workspace-a",
      serverWorkspaceId: "workspace-a",
      migrationId: "migration-a",
      contentRetained: false,
      deletedAt: "2026-10-08T00:00:00Z",
    }),
  );
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  const serverSnapshot = buildWorkspaceSnapshot(useWorkspaceStore.getState());
  const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
  const serverNotes = new Map<string, Record<string, unknown>>();
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    const id = String(request.body.id);
    serverNotes.set(id, request.body);
    return { ...request.body, id, version: 1 };
  });
  let failCheckpoint = true;
  const set = PlasmoStorage.prototype.set;
  vi.spyOn(PlasmoStorage.prototype, "set").mockImplementation(async function (key, value) {
    const retained = value as { value?: { metadata?: Record<string, unknown> } };
    if (failCheckpoint && retained?.value?.metadata?.quickNotesAcceptedKey)
      throw new Error("Accepted checkpoint unavailable");
    return set.call(this, key, value);
  });
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.error).toHaveBeenCalled());
  expect(
    Object.values(await readSurfaceOfflineDraftQueue(owner))[0].pendingWrite
      ?.body.id,
  ).toBe(writes()[0][0].body.id);
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  act(() => {
    useWorkspaceStore.getState().restoreServerWorkspace(serverSnapshot);
    useWorkspaceStore.getState().clearCurrentNote();
    useWorkspaceStore
      .getState()
      .updateNoteContent("Unrelated new migrated draft");
  });
  const unrelated = useWorkspaceStore.getState().currentNote;
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.open).toHaveBeenCalled());
  failCheckpoint = false;
  const recovery = render(mocks.open.mock.calls.at(-1)![0].content);
  fireEvent.click(screen.getByRole("button", { name: "Retry previous save" }));
  await waitFor(async () => {
    const rows = Object.values(await readSurfaceOfflineDraftQueue(owner));
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({
      noteId: writes()[0][0].body.id,
      baseVersion: 1,
      metadata: {
        quickNotesAcceptedKey: writes()[0][0].headers["Idempotency-Key"],
        quickNotesDirty: false,
      },
    });
    expect(rows[0].pendingWrite).toBeUndefined();
    expect(rows[0].metadata?.quickNotesAuthorityId).toBeTruthy();
  });
  expect(writes()[1][0]).toMatchObject({
    body: writes()[0][0].body,
    headers: writes()[0][0].headers,
  });
  expect(serverNotes.size).toBe(1);
  expect(useWorkspaceStore.getState().currentNote).toBe(unrelated);
  recovery.unmount();
});

it("keeps the durable create operation through migrated in-memory UUID edits and acknowledgement before real rehydrate", async () => {
  localStorage.setItem(
    "tldw:research-workspace:migration:tombstone:workspace-a",
    JSON.stringify({
      legacyWorkspaceId: "workspace-a",
      serverWorkspaceId: "workspace-a",
      migrationId: "migration-a",
      contentRetained: false,
      deletedAt: "2026-10-08T00:00:00Z",
    }),
  );
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  const serverSnapshot = buildWorkspaceSnapshot(useWorkspaceStore.getState());
  const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
  const serverNotes = new Map<string, Record<string, unknown>>();
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    const id = String(request.body.id);
    serverNotes.set(id, request.body);
    return { ...request.body, id, version: 1 };
  });
  let failCheckpoint = true;
  const set = PlasmoStorage.prototype.set;
  vi.spyOn(PlasmoStorage.prototype, "set").mockImplementation(async function (key, value) {
    const retained = value as { value?: { metadata?: Record<string, unknown> } };
    if (failCheckpoint && retained?.value?.metadata?.quickNotesAcceptedKey)
      throw new Error("Accepted checkpoint unavailable");
    return set.call(this, key, value);
  });
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1));
  const acceptedId = writes()[0][0].body.id;
  expect(useWorkspaceStore.getState().currentNote.id).toBe(acceptedId);
  act(() => {
    useWorkspaceStore.getState().updateNoteContent("Later migrated edit");
  });
  fireEvent.click(screen.getByRole("button", { name: "Update" }));
  await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(2));
  expect(writes()[1][0]).toMatchObject({
    method: "POST",
    body: writes()[0][0].body,
    headers: writes()[0][0].headers,
  });
  expect(
    Object.values(await readSurfaceOfflineDraftQueue(owner))[0].pendingWrite
      ?.body.id,
  ).toBe(acceptedId);
  expect(useWorkspaceStore.getState().currentNote.content).toBe(
    "Later migrated edit",
  );
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  act(() => {
    useWorkspaceStore.getState().restoreServerWorkspace(serverSnapshot);
    useWorkspaceStore
      .getState()
      .updateNoteContent("Next migrated edit after rehydrate");
  });
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(mocks.open).toHaveBeenCalled());
  expect(writes()).toHaveLength(2);
  expect(serverNotes.size).toBe(1);
  expect(
    Object.values(await readSurfaceOfflineDraftQueue(owner))[0].pendingWrite
      ?.body.id,
  ).toBe(acceptedId);
  const recovery = render(mocks.open.mock.calls.at(-1)![0].content);
  expect(
    screen.getByRole("button", { name: "Retry previous save" }),
  ).toBeTruthy();
  recovery.unmount();
});

afterEach(() => {
  Modal.destroyAll();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("recovers later local text after a tombstoned reload through explicit retry and dirty resume", async () => {
  localStorage.setItem(
    "tldw:research-workspace:migration:tombstone:workspace-a",
    JSON.stringify({
      legacyWorkspaceId: "workspace-a",
      serverWorkspaceId: "workspace-a",
      migrationId: "migration-a",
      contentRetained: false,
      deletedAt: "2026-10-08T00:00:00Z",
    }),
  );
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  const serverSnapshot = buildWorkspaceSnapshot(useWorkspaceStore.getState());
  const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
  const gate = deferred();
  const serverNotes = new Map<string, unknown>();
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    if (request.method === "POST") {
      serverNotes.set(String(request.body.id), request.body);
      if (writes().length === 1) {
        await gate.promise;
        throw new Error("Lost response");
      }
      return { ...request.body, id: request.body.id, version: 2 };
    }
    if (request.method === "PUT") throw { status: 409 };
    return {
      id: [...serverNotes.keys()][0],
      title: "Remote newer",
      content: "Remote version 3",
      version: 3,
    };
  });
  render(<CollapsibleQuickNotes />);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(writes()).toHaveLength(1));
  fireEvent.change(screen.getByLabelText("Note title"), {
    target: { value: "Later local title" },
  });
  fireEvent.change(screen.getByLabelText("Note content"), {
    target: { value: "Later local body" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  await act(async () => {
    gate.resolve();
    await gate.promise;
  });
  await waitFor(async () =>
    expect(
      Object.values(await readSurfaceOfflineDraftQueue(owner))[0],
    ).toMatchObject({
      title: "Later local title",
      content: "Later local body",
      pendingWrite: { body: writes()[0][0].body },
    }),
  );
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  act(() => {
    useWorkspaceStore.getState().restoreServerWorkspace(serverSnapshot);
    useWorkspaceStore.getState().clearCurrentNote();
  });
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  const retry = await screen.findByRole("button", {
    name: "Retry previous save",
  });
  expect(screen.queryByRole("button", { name: "Save" })).toBeNull();
  fireEvent.click(retry);
  const resume = await screen.findByRole("button", {
    name: "Resume local unsaved draft",
  });
  expect(useWorkspaceStore.getState().currentNote.content).toBe("");
  expect(writes()[1][0]).toMatchObject({
    method: "POST",
    body: writes()[0][0].body,
    headers: writes()[0][0].headers,
  });
  expect(serverNotes.size).toBe(1);
  fireEvent.click(resume);
  await waitFor(() =>
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      id: [...serverNotes.keys()][0],
      title: "Later local title",
      content: "Later local body",
      version: 2,
      isDirty: true,
    }),
  );
  fireEvent.click(screen.getByRole("button", { name: "Update" }));
  await waitFor(() => expect(writes()).toHaveLength(3));
  expect(writes()[2][0].headers["expected-version"]).toBe("2");
  await waitFor(() =>
    expect(
      mocks.open.mock.calls.some(
        ([entry]) => entry.key === "workspace-note-version-conflict",
      ),
    ).toBe(true),
  );
  const rejected = Object.values(await readSurfaceOfflineDraftQueue(owner))[0];
  expect(rejected).toMatchObject({
    content: "Later local body",
    noteId: [...serverNotes.keys()][0],
    baseVersion: 2,
    metadata: {
      quickNotesRejectedKey: writes()[2][0].headers["Idempotency-Key"],
      quickNotesDirty: true,
    },
  });
  expect(rejected.pendingWrite).toBeUndefined();
  fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
  await act(async () => {
    await useWorkspaceStore.persist.rehydrate();
  });
  act(() => {
    useWorkspaceStore.getState().restoreServerWorkspace(serverSnapshot);
    useWorkspaceStore.getState().clearCurrentNote();
  });
  fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
  fireEvent.click(
    await screen.findByRole("button", { name: "Resume local unsaved draft" }),
  );
  await waitFor(() =>
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      content: "Later local body",
      version: 2,
      isDirty: true,
    }),
  );
});

it("retains edits made during delayed ACK checkpoint readback without an absent-row window", async () => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
  const gate = deferred();
  let entered = false;
  let accepted = false;
  const get = PlasmoStorage.prototype.get;
  const delayed = vi
    .spyOn(PlasmoStorage.prototype, "get")
    .mockImplementation(async function (key: string) {
      const value = await get.call(this, key);
      if (
        accepted &&
        key.startsWith("tldw:notesOfflineDraftQueue:v1:") &&
        !entered
      ) {
        entered = true;
        await gate.promise;
      }
      return value;
    });
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/")) return [];
    accepted = true;
    return { ...request.body, id: request.body.id, version: 2 };
  });
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() => expect(entered).toBe(true));
  fireEvent.change(screen.getByLabelText("Note content"), {
    target: { value: "Edited during ACK readback" },
  });
  await act(async () => {
    gate.resolve();
    await gate.promise;
  });
  await waitFor(() => expect(mocks.success).toHaveBeenCalled());
  delayed.mockRestore();
  await waitFor(async () =>
    expect(
      Object.values(await readSurfaceOfflineDraftQueue(owner))[0],
    ).toMatchObject({
      content: "Edited during ACK readback",
      noteId: writes()[0][0].body.id,
      baseVersion: 2,
    }),
  );
  expect(
    Object.values(await readSurfaceOfflineDraftQueue(owner))[0].pendingWrite,
  ).toBeUndefined();
});

it("confirms dirty saved-note selection before requesting or replacing the current draft", async () => {
  mocks.request.mockImplementation(async (request: BgRequestInit) =>
    request.path.includes("/search/")
      ? [
          {
            id: otherId,
            title: "Saved chip",
            content: "Canonical body",
            version: 3,
            keywords: ["workspace:a"],
          },
        ]
      : {
          id: otherId,
          title: "Saved chip",
          content: "Canonical body",
          version: 3,
        },
  );
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
  fireEvent.click(await screen.findByRole("button", { name: "Saved chip" }));
  expect(useWorkspaceStore.getState().currentNote.content).toBe(
    "Original draft body",
  );
  expect(
    mocks.request.mock.calls.filter(
      ([request]) => request.path === `/api/v1/notes/${otherId}`,
    ),
  ).toHaveLength(0);
  const confirm = await screen.findByRole("dialog");
  expect(confirm.textContent).toContain("Unsaved Changes");
  fireEvent.click(screen.getByRole("button", { name: "OK" }));
  await waitFor(() =>
    expect(useWorkspaceStore.getState().currentNote.id).toBe(otherId),
  );
});

it.each([
  "server",
  "account",
  "workspace-return",
  "note-return",
  "clear-then-type",
  "edit",
])("rejects a late saved-note GET after %s changes", async (change) => {
  useWorkspaceStore.setState({ currentNote: { ...draft(), isDirty: false } });
  const gate = deferred();
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/search/"))
      return [{ id: otherId, title: "Saved chip", keywords: ["workspace:a"] }];
    await gate.promise;
    return {
      id: otherId,
      title: "Saved chip",
      content: "Canonical body",
      version: 3,
    };
  });
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
  fireEvent.click(await screen.findByRole("button", { name: "Saved chip" }));
  await waitFor(() =>
    expect(
      mocks.request.mock.calls.some(
        ([request]) => request.path === `/api/v1/notes/${otherId}`,
      ),
    ).toBe(true),
  );
  act(() => {
    if (change === "edit")
      useWorkspaceStore.getState().updateNoteContent("Later text");
    else changeContext(change);
  });
  const expected = useWorkspaceStore.getState().currentNote;
  await act(async () => {
    gate.resolve();
    await gate.promise;
  });
  expect(useWorkspaceStore.getState().currentNote).toBe(expected);
});

it.each([
  "server",
  "account",
  "workspace-return",
  "note-return",
  "clear-then-type",
  "edit",
])(
  "rejects a late explicit conflict reload after %s changes",
  async (change) => {
    useWorkspaceStore.setState({ currentNote: { ...draft(), version: 2 } });
    const gate = deferred();
    let readCount = 0;
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      if (request.method === "PUT")
        throw { status: 409, message: "version conflict" };
      readCount += 1;
      await gate.promise;
      return { ...draft(), content: "Remote newer", version: 3 };
    });
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
    fireEvent.click(screen.getByRole("button", { name: "Update" }));
    await waitFor(() =>
      expect(
        mocks.open.mock.calls.some(
          ([entry]) => entry.key === "workspace-note-version-conflict",
        ),
      ).toBe(true),
    );
    const message = render(
      mocks.open.mock.calls.find(
        ([entry]) => entry.key === "workspace-note-version-conflict",
      )![0].content,
    );
    expect(readCount).toBe(0);
    fireEvent.click(screen.getByRole("button", { name: "Reload latest" }));
    await waitFor(() => expect(readCount).toBe(1));
    act(() => {
      if (change === "edit")
        useWorkspaceStore.getState().updateNoteContent("Later text");
      else changeContext(change);
    });
    const expected = useWorkspaceStore.getState().currentNote;
    await act(async () => {
      gate.resolve();
      await gate.promise;
    });
    expect(useWorkspaceStore.getState().currentNote).toBe(expected);
    message.unmount();
  },
);

it.each([
  "cancel",
  "workspace",
  "workspace-return",
  "account",
  "server",
  "clear",
  "edit",
  "unmount",
  "confirm",
])(
  "keeps explicit local draft resume separate from a dirty replacement through %s",
  async (boundary) => {
    const { servicePromptAuthorityKey } =
      await import("@/services/tldw/domains/service-prompts");
    const { loadServicePromptSnapshot } =
      await import("@/services/service-prompts");
    const { checkpointQuickNotesOfflineDraft } =
      await import("@/components/Notes/notes-manager-utils");
    const scope = await loadServicePromptSnapshot([]);
    const authorityId = servicePromptAuthorityKey(scope.requestScope);
    scope.release();
    const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
    const entry = {
      key: 'surface:quick-notes:["workspace-a","workspace:a"]:retained-a',
      noteId: null,
      baseVersion: null,
      title: "Retained title",
      content: "Later retained text",
      keywords: [],
      metadata: {
        quickNotesAuthorityId: authorityId,
        quickNotesWorkspaceId: "workspace-a",
        quickNotesWorkspaceTag: "workspace:a",
      },
      backlinkConversationId: null,
      backlinkMessageId: null,
      updatedAt: "2026-10-08T00:00:00Z",
      syncState: "queued" as const,
      lastError: null,
      pendingWrite: {
        authorityId,
        key: "retained-key",
        body: {
          id: noteId,
          title: "Old",
          content: "Old body",
          keywords: ["workspace:a"],
        },
        expectedVersion: null,
      },
    };
    await retainSurfaceOfflineDraft(owner, entry);
    await checkpointQuickNotesOfflineDraft(
      owner,
      entry.key,
      "retained-key",
      () => null,
      { id: noteId, version: 2 },
    );
    localStorage.setItem(
      "tldw:research-workspace:migration:tombstone:workspace-a",
      JSON.stringify({
        legacyWorkspaceId: "workspace-a",
        serverWorkspaceId: "workspace-a",
        migrationId: "migration-a",
        contentRetained: false,
        deletedAt: "2026-10-08T00:00:00Z",
      }),
    );
    useWorkspaceStore.getState().clearCurrentNote();
    mocks.request.mockResolvedValue([]);
    let confirmation: Parameters<typeof Modal.confirm>[0] | undefined;
    vi.spyOn(Modal, "confirm").mockImplementation((config) => {
      confirmation = config;
      return { destroy: vi.fn(), update: vi.fn() };
    });
    const view = render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
    await screen.findByRole("button", { name: "Resume local unsaved draft" });
    fireEvent.change(screen.getByLabelText("Note content"), {
      target: { value: "Unrelated replacement" },
    });
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      content: "Unrelated replacement",
      isDirty: true,
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Resume local unsaved draft" }),
    );
    expect(confirmation?.title).toBe("Unsaved Changes");
    if (boundary === "unmount") view.unmount();
    else if (boundary === "edit")
      act(() => {
        useWorkspaceStore.getState().updateNoteContent("Later edit");
      });
    else if (boundary !== "cancel" && boundary !== "confirm")
      act(() => changeContext(boundary));
    const expected = useWorkspaceStore.getState().currentNote;
    if (boundary === "cancel") confirmation?.onCancel?.();
    if (boundary !== "cancel")
      await act(async () => {
        await confirmation?.onOk?.();
      });
    if (boundary === "confirm")
      expect(useWorkspaceStore.getState().currentNote).toMatchObject({
        id: noteId,
        version: 2,
        content: "Later retained text",
        isDirty: true,
      });
    else expect(useWorkspaceStore.getState().currentNote).toBe(expected);
    expect(writes()).toHaveLength(0);
  },
);

it("reports missing record-lock persistence and dispatches no unsafe save", async () => {
  vi.stubGlobal(
    "navigator",
    Object.create(window.navigator, { locks: { value: undefined } }),
  );
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
  mocks.request.mockResolvedValue([]);
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await waitFor(() =>
    expect(mocks.error).toHaveBeenCalledWith(
      expect.stringContaining("Could not retain the current local note draft"),
    ),
  );
  expect(writes()).toHaveLength(0);
});

it.each([
  "server",
  "account",
  "unmount",
  "workspace-return",
  "clear",
  "edit",
  "account-return",
  "server-return",
  "cancel",
  "confirm",
])("cancels saved selection while confirmation awaits %s", async (boundary) => {
  let confirmation: Parameters<typeof Modal.confirm>[0] | undefined;
  vi.spyOn(Modal, "confirm").mockImplementation((config) => {
    confirmation = config;
    return { destroy: vi.fn(), update: vi.fn() };
  });
  mocks.request.mockImplementation(async (request: BgRequestInit) =>
    request.path.includes("/search/")
      ? [{ id: otherId, title: "Probe saved chip", keywords: ["workspace:a"] }]
      : {
          id: otherId,
          title: "Probe saved chip",
          content: "Canonical replacement",
          version: 3,
        },
  );
  const view = render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
  fireEvent.click(
    await screen.findByRole("button", { name: "Probe saved chip" }),
  );
  expect(confirmation).toBeTruthy();
  if (boundary === "unmount") view.unmount();
  else if (boundary === "edit")
    act(() => {
      useWorkspaceStore.getState().updateNoteContent("Later edit");
    });
  else if (boundary !== "cancel" && boundary !== "confirm")
    act(() => {
      changeContext(boundary.replace("-return", ""));
      if (boundary === "account-return") {
        mocks.userId = "alice";
        window.dispatchEvent(new Event("tldw:auth-principal-changed"));
      }
      if (boundary === "server-return") {
        mocks.serverUrl = "https://research-a.example";
        window.dispatchEvent(
          new CustomEvent("tldw:config-updated", {
            detail: { authorityChanged: true },
          }),
        );
      }
      if (boundary === "workspace-return")
        useWorkspaceStore.setState({
          workspaceId: "workspace-a",
          workspaceTag: "workspace:a",
        });
    });
  const expected = useWorkspaceStore.getState().currentNote;
  if (boundary === "cancel") confirmation?.onCancel?.();
  else
    await act(async () => {
      await confirmation?.onOk?.();
    });
  if (boundary === "confirm")
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      id: otherId,
      content: "Canonical replacement",
      version: 3,
    });
  else expect(useWorkspaceStore.getState().currentNote).toBe(expected);
});
it.each(["lost-response", "accepted", "rejected-update"])(
  "preserves later edits after collapse and reopen without another save: %s",
  async (outcome) => {
    localStorage.setItem(
      "tldw:research-workspace:migration:tombstone:workspace-a",
      JSON.stringify({
        legacyWorkspaceId: "workspace-a",
        serverWorkspaceId: "workspace-a",
        migrationId: "migration-a",
        contentRetained: false,
        deletedAt: "2026-10-08T00:00:00Z",
      }),
    );
    useWorkspaceStore.setState({
      currentNote: {
        ...draft(),
        id: outcome === "lost-response" ? undefined : noteId,
        version: outcome === "lost-response" ? undefined : 2,
      },
    });
    const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      if (outcome === "accepted")
        return { ...request.body, id: noteId, version: 3 };
      if (outcome === "rejected-update") throw { status: 409 };
      throw new Error("Lost response");
    });
    render(<CollapsibleQuickNotes />);
    fireEvent.click(screen.getByRole("button", { name: /^(Save|Update)$/ }));
    await waitFor(() => expect(writes()).toHaveLength(1));
    await waitFor(() =>
      expect(document.querySelector("button.ant-btn-loading")).toBeNull(),
    );
    if (outcome !== "accepted")
      fireEvent.change(screen.getByLabelText("Note content"), {
        target: { value: "Before collapse" },
      });
    await waitFor(async () =>
      expect(
        Object.values(await readSurfaceOfflineDraftQueue(owner))[0].content,
      ).toBe(
        outcome === "accepted" ? "Original draft body" : "Before collapse",
      ),
    );
    const before = Object.values(await readSurfaceOfflineDraftQueue(owner))[0];
    if (outcome === "accepted") {
      expect(before.pendingWrite).toBeUndefined();
      expect(before.metadata?.quickNotesDirty).toBe(false);
      expect(before.baseVersion).toBe(3);
    } else if (outcome === "rejected-update") {
      expect(before.pendingWrite).toBeUndefined();
      expect(before.baseVersion).toBe(2);
    } else
      expect(before.pendingWrite?.body.content).toBe("Original draft body");
    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
    fireEvent.change(screen.getByLabelText("Note content"), {
      target: { value: "After reopen" },
    });
    await act(async () => {
      window.dispatchEvent(new Event("pagehide"));
    });
    await waitFor(async () =>
      expect(
        Object.values(await readSurfaceOfflineDraftQueue(owner))[0].content,
      ).toBe("After reopen"),
    );
    const after = Object.values(await readSurfaceOfflineDraftQueue(owner))[0];
    expect(after.pendingWrite).toEqual(before.pendingWrite);
    expect(after.noteId).toBe(before.noteId);
    expect(after.baseVersion).toBe(before.baseVersion);
    expect(writes()).toHaveLength(1);
  },
);

it.each(["clear", "workspace-return", "account", "server", "unmount", "note"])(
  "does not bind a reopened draft when %s changes during the retained-row read",
  async (boundary) => {
    useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined } });
    const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [];
      throw new Error("Lost response");
    });
    const view = render(<CollapsibleQuickNotes />);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(mocks.error).toHaveBeenCalled());
    const before = Object.values(await readSurfaceOfflineDraftQueue(owner))[0];
    fireEvent.click(screen.getByRole("button", { name: "Collapse" }));
    const gate = deferred();
    const original = PlasmoStorage.prototype.getAll;
    const reading = vi
      .spyOn(PlasmoStorage.prototype, "getAll")
      .mockImplementationOnce(async function () {
        await gate.promise;
        return original.call(this);
      });
    fireEvent.click(screen.getByRole("button", { name: "Reopen Quick Notes" }));
    await waitFor(() => expect(reading).toHaveBeenCalled());
    if (boundary === "unmount") view.unmount();
    else
      act(() => {
        changeContext(boundary);
      });
    await act(async () => {
      gate.resolve();
      await gate.promise;
    });
    act(() => {
      useWorkspaceStore.getState().updateNoteContent("Unrelated later text");
    });
    await act(async () => {
      window.dispatchEvent(new Event("pagehide"));
    });
    expect(Object.values(await readSurfaceOfflineDraftQueue(owner))[0]).toEqual(
      before,
    );
  },
);


async function prepareCanonicalHandoffRecovery() {
  const { checkpointQuickNotesOfflineDraft } =
    await import("@/components/Notes/notes-manager-utils");
  const { servicePromptAuthorityKey } =
    await import("@/services/tldw/domains/service-prompts");
  const { loadServicePromptSnapshot } =
    await import("@/services/service-prompts");
  const { retainKnowledgeNoteProvenance } =
    await import("@/utils/knowledge-note-provenance");
  const scope = await loadServicePromptSnapshot([]);
  const authorityId = servicePromptAuthorityKey(scope.requestScope);
  scope.release();
  const owner = createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId);
  const reference = {
    originalId: otherId,
    originalVersion: 1,
    snapshotMediaId: 4,
    mediaId: null,
    excerpt: "Full original note text. Source reference ORBIT-742.",
    title: "Original full note",
    type: "document" as const,
    sourceType: "notes",
    url: `/notes?source_ref_id=${otherId}`,
    citationIndex: 1,
  };
  const history = {
    origin: "knowledge_qa" as const,
    question: "What does the complete note say?",
    sources: [reference],
    research: {
      workspace_id: "workspace-a",
      import_id: noteId,
      sources: [
        {
          mediaId: 4,
          evidence: {
            importId: noteId,
            threadId: "thread-a",
            snapshot: true,
            sources: [reference],
          },
        },
      ],
    },
  };
  const head = {
    knowledge_provenance_state: "active" as const,
    knowledge_provenance_version: 1,
    knowledge_provenance_hash: `sha256:${"a".repeat(64)}`,
    knowledge_provenance: history,
  };
  const canonical = {
    ...draft(),
    id: noteId,
    ...head,
    version: 2,
    content: "Canonical sourced body.",
    isDirty: false,
  };
  const later = retainKnowledgeNoteProvenance(
    "Canonical sourced body.\nLater sourced dirty edit.",
    head,
  );
  const key =
    'surface:quick-notes:["workspace-a","workspace:a"]:canonical-handoff';
  await retainSurfaceOfflineDraft(owner, {
    key,
    noteId,
    baseVersion: 1,
    title: canonical.title,
    content: later,
    keywords: canonical.keywords,
    metadata: {
      ...head,
      quickNotesAuthorityId: authorityId,
      quickNotesWorkspaceId: "workspace-a",
      quickNotesWorkspaceTag: "workspace:a",
    },
    backlinkConversationId: null,
    backlinkMessageId: null,
    updatedAt: "2026-10-09T00:00:00Z",
    syncState: "queued",
    lastError: null,
    pendingWrite: {
      authorityId,
      key: "canonical-update",
      expectedVersion: 1,
      body: {
        title: canonical.title,
        content: retainKnowledgeNoteProvenance(canonical.content, head),
        keywords: ["evidence", "workspace:a"],
      },
    },
  });
  await checkpointQuickNotesOfflineDraft(
    owner,
    key,
    "canonical-update",
    () => null,
    canonical,
  );
  localStorage.setItem(
    "tldw:research-workspace:migration:tombstone:workspace-a",
    JSON.stringify({
      legacyWorkspaceId: "workspace-a",
      serverWorkspaceId: "workspace-a",
      migrationId: "handoff-migration",
      contentRetained: false,
      deletedAt: "2026-10-09T00:00:00Z",
    }),
  );
  useWorkspaceStore.getState().clearCurrentNote();
  await useWorkspaceStore.persist.rehydrate();
  useWorkspaceStore.setState({
    workspaceId: "workspace-a",
    workspaceTag: "workspace:a",
  });
  mocks.request.mockResolvedValue([]);
  return { canonical, later, owner, key, head, history };
}

it.each(["before-mount", "after-mount", "newer-server-head"])(
  "offers explicit canonical handoff recovery after clean hydration %s with full source references",
  async (timing) => {
    const fixture = await prepareCanonicalHandoffRecovery();
    if (timing !== "after-mount")
      useWorkspaceStore
        .getState()
        .loadNote({
          ...fixture.canonical,
          version: timing === "newer-server-head" ? 3 : 2,
        });
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
    if (timing === "after-mount")
      act(() => {
        useWorkspaceStore.getState().loadNote(fixture.canonical);
      });
    const hydrated = useWorkspaceStore.getState().currentNote;
    expect(hydrated).toMatchObject({
      id: noteId,
      version: timing === "newer-server-head" ? 3 : 2,
      isDirty: false,
    });
    expect(hydrated.pendingNoteWriteKey).toBeUndefined();
    const resume = await screen.findByRole("button", {
      name: "Resume local unsaved draft",
    });
    expect(useWorkspaceStore.getState().currentNote).toBe(hydrated);
    fireEvent.click(resume);
    await waitFor(() =>
      expect(useWorkspaceStore.getState().currentNote).toMatchObject({
        id: noteId,
        version: 2,
        isDirty: true,
        content: fixture.later,
        ...fixture.head,
      }),
    );
    const resumed = useWorkspaceStore.getState().currentNote;
    expect(resumed.knowledge_provenance?.sources).toEqual(
      fixture.history.sources,
    );
    expect(resumed.knowledge_provenance?.research?.sources[0]).toMatchObject({
      mediaId: 4,
      evidence: {
        snapshot: true,
        sources: [
          {
            originalId: otherId,
            originalVersion: 1,
            snapshotMediaId: 4,
            excerpt: "Full original note text. Source reference ORBIT-742.",
            title: "Original full note",
            type: "document",
            sourceType: "notes",
            mediaId: null,
            url: `/notes?source_ref_id=${otherId}`,
            citationIndex: 1,
          },
        ],
      },
    });
    expect(
      (await readSurfaceOfflineDraftQueue(fixture.owner))[fixture.key],
    ).toMatchObject({ noteId, baseVersion: 2, content: fixture.later });
    expect(writes()).toHaveLength(0);
  },
);

it.each(["other-note", "account", "workspace"])(
  "does not offer canonical handoff recovery for a different %s",
  async (boundary) => {
    const fixture = await prepareCanonicalHandoffRecovery();
    useWorkspaceStore
      .getState()
      .loadNote({
        ...fixture.canonical,
        id: boundary === "other-note" ? otherId : noteId,
      });
    if (boundary !== "other-note") changeContext(boundary);
    const hydrated = useWorkspaceStore.getState().currentNote;
    await act(async () => {
      render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
    });
    expect(
      screen.queryByRole("button", { name: "Resume local unsaved draft" }),
    ).toBeNull();
    expect(useWorkspaceStore.getState().currentNote).toBe(hydrated);
  },
);

it.each(["note", "account", "workspace-return", "unmount", "confirm"])(
  "fences canonical handoff Resume confirmation through %s",
  async (boundary) => {
    const fixture = await prepareCanonicalHandoffRecovery();
    useWorkspaceStore.getState().loadNote(fixture.canonical);
    let confirmation: Parameters<typeof Modal.confirm>[0] | undefined;
    vi.spyOn(Modal, "confirm").mockImplementation((config) => {
      confirmation = config;
      return { destroy: vi.fn(), update: vi.fn() };
    });
    const view = render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
    await screen.findByRole("button", { name: "Resume local unsaved draft" });
    fireEvent.change(screen.getByLabelText("Note content"), {
      target: { value: "New unsaved replacement" },
    });
    fireEvent.click(
      screen.getByRole("button", { name: "Resume local unsaved draft" }),
    );
    expect(confirmation).toBeTruthy();
    if (boundary === "unmount") view.unmount();
    else if (boundary !== "confirm")
      act(() => {
        changeContext(boundary);
      });
    const expected = useWorkspaceStore.getState().currentNote;
    await act(async () => {
      await confirmation?.onOk?.();
    });
    if (boundary === "confirm")
      expect(useWorkspaceStore.getState().currentNote).toMatchObject({
        id: noteId,
        content: fixture.later,
        version: 2,
        isDirty: true,
        ...fixture.head,
      });
    else expect(useWorkspaceStore.getState().currentNote).toBe(expected);
    expect(writes()).toHaveLength(0);
  },
);

it("hides canonical handoff recovery when a different canonical note replaces the offered note", async () => {
  const fixture = await prepareCanonicalHandoffRecovery();
  useWorkspaceStore.getState().loadNote(fixture.canonical);
  render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
  await screen.findByRole("button", { name: "Resume local unsaved draft" });
  act(() => {
    useWorkspaceStore
      .getState()
      .loadNote({ ...fixture.canonical, id: otherId });
  });
  expect(
    screen.queryByRole("button", { name: "Resume local unsaved draft" }),
  ).toBeNull();
  expect(
    (await readSurfaceOfflineDraftQueue(fixture.owner))[fixture.key],
  ).toMatchObject({ noteId, baseVersion: 2, content: fixture.later });
});

describe("Quick Notes conflict base and owned detail reads", () => {
  const confirmReplacement = async () => {
    const dialogs = await screen.findAllByRole("dialog")
    const dialog = dialogs.at(-1)!
    expect(dialog).toHaveTextContent("Unsaved Changes")
    fireEvent.click(within(dialog).getByRole("button", { name: "OK" }))
  }
  const localHistory = { origin: "knowledge_qa" as const, question: "Original evidence question" }
  const remoteHistory = { origin: "knowledge_qa" as const, question: "Concurrent evidence question" }
  const localDraft = (): WorkspaceNote => ({
    ...draft(),
    version: 1,
    knowledge_provenance_state: "active",
    knowledge_provenance_version: 2,
    knowledge_provenance_hash: `sha256:${"a".repeat(64)}`,
    knowledge_provenance: localHistory
  })
  const remoteNote = (): WorkspaceNote => ({
    id: noteId,
    title: "Server title",
    content: "Concurrent server paragraph",
    keywords: ["server-tag", "workspace:a"],
    version: 2,
    isDirty: false,
    knowledge_provenance_state: "active",
    knowledge_provenance_version: 5,
    knowledge_provenance_hash: `sha256:${"b".repeat(64)}`,
    knowledge_provenance: remoteHistory
  })
  const detailCalls = () => mocks.request.mock.calls
    .map(([request]) => request as BgRequestInit)
    .filter((request) => request.method === "GET" && request.path === `/api/v1/notes/${noteId}`)
  const conflict = () => Object.assign(new Error("Note version conflict"), { status: 409 })
  const finishRead = async (gate: ReturnType<typeof deferred>) => {
    await act(async () => {
      gate.resolve()
      await gate.promise
      // Drain the resolved request and the component's continuation, including
      // implementations that perform owner verification before the detail GET.
      await new Promise((resolve) => setTimeout(resolve, 0))
    })
  }
  const prepareReload = async () => {
    const initial = localDraft()
    const remote = remoteNote()
    const gate = deferred()
    const explicitReads: BgRequestInit[] = []
    let explicitReload = false
    useWorkspaceStore.setState({ currentNote: initial })
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.method === "PUT") throw conflict()
      if (request.method === "GET" && request.path === `/api/v1/notes/${noteId}`) {
        if (explicitReload) {
          explicitReads.push(request)
          // Deliberately deliver late responses even when the transport is
          // aborted: the component must also refuse stale publication.
          await gate.promise
        }
        return remote
      }
      return []
    })
    const view = render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    const user = userEvent.setup()
    await user.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(mocks.open).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(document.querySelector("button.ant-btn-loading")).toBeNull())
    const config = mocks.open.mock.calls[0][0] as { content: React.ReactNode }
    const toast = render(<>{config.content}</>)
    const startReload = async () => {
      explicitReload = true
      await user.click(toast.getByRole("button", { name: "Reload latest" }))
    }
    return { view, toast, initial, remote, gate, explicitReads, startReload }
  }
  const changes = [
    "note", "workspace", "account", "server", "note-return", "workspace-return",
    "account-return", "server-return", "newer-edits", "clear", "clear-then-type"
  ] as const

  it("keeps the original version and source history through an ordinary retry after 409", async () => {
    const initial = localDraft()
    let server = remoteNote()
    useWorkspaceStore.setState({ currentNote: initial })
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.method === "GET" && request.path === `/api/v1/notes/${noteId}`) return server
      if (request.method === "PUT") {
        const body = request.body as Record<string, unknown>
        if (Number(request.headers?.["expected-version"]) !== server.version) throw conflict()
        server = { ...server, title: String(body.title), content: String(body.content), version: server.version! + 1 }
        return server
      }
      return []
    })
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    const user = userEvent.setup()
    await user.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(mocks.open).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(document.querySelector("button.ant-btn-loading")).toBeNull())
    await user.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(writes()).toHaveLength(2))
    await waitFor(() => expect(document.querySelector("button.ant-btn-loading")).toBeNull())

    expect({
      expectedVersions: writes().map(([request]) => request.headers["expected-version"]),
      server: { content: server.content, version: server.version, provenanceVersion: server.knowledge_provenance_version }
    }).toEqual({
      expectedVersions: ["1", "1"],
      server: { content: "Concurrent server paragraph", version: 2, provenanceVersion: 5 }
    })
    for (const [request] of writes()) {
      expect(request.body).not.toHaveProperty("knowledge_provenance")
      expect(request.body).not.toHaveProperty("expected_provenance_version")
      expect(request.headers["Idempotency-Key"]).toBeTruthy()
    }
    expect(writes()[1][0].headers["Idempotency-Key"]).not.toBe(writes()[0][0].headers["Idempotency-Key"])
    expect(useWorkspaceStore.getState().currentNote).toEqual({
      ...initial,
      pendingNoteWriteKey: expect.stringMatching(/^surface:quick-notes:/)
    })
    expect(server).toMatchObject({ content: "Concurrent server paragraph", version: 2, knowledge_provenance_version: 5 })
    expect(detailCalls()).toEqual([])
    expect(mocks.success).not.toHaveBeenCalled()
    expect(screen.queryByTestId("quick-notes-saved-indicator")).not.toBeInTheDocument()
  })

  it.each(changes)("retains %s instead of publishing a delayed explicit reload", async (change) => {
    const pending = await prepareReload()
    await pending.startReload()
    await waitFor(() => expect(pending.explicitReads).toHaveLength(1))
    expect(pending.explicitReads[0].abortSignal?.aborted).toBe(false)
    act(() => changeContext(change))
    expect(pending.explicitReads[0].abortSignal?.aborted).toBe(true)
    const replacement = useWorkspaceStore.getState().currentNote
    await finishRead(pending.gate)

    expect(useWorkspaceStore.getState().currentNote).toBe(replacement)
    expect(mocks.success).not.toHaveBeenCalled()
    expect(mocks.error).not.toHaveBeenCalled()
    expect(writes()).toHaveLength(1)
  })

  it.each([
    "note", "workspace", "account", "server", "note-return", "workspace-return",
    "account-return", "server-return"
  ] as const)("rejects the original conflict action after %s before its click", async (change) => {
    const pending = await prepareReload()
    act(() => changeContext(change))
    const replacement = useWorkspaceStore.getState().currentNote
    await pending.startReload()
    await finishRead(pending.gate)

    expect(useWorkspaceStore.getState().currentNote).toBe(replacement)
    expect(pending.explicitReads).toEqual([])
    expect(mocks.success).not.toHaveBeenCalled()
    expect(mocks.error).not.toHaveBeenCalled()
  })

  it("does not publish an explicit reload after the component unmounts", async () => {
    const pending = await prepareReload()
    await pending.startReload()
    await waitFor(() => expect(pending.explicitReads).toHaveLength(1))
    const replacement = useWorkspaceStore.getState().currentNote
    pending.view.unmount()
    pending.toast.unmount()
    expect(pending.explicitReads[0].abortSignal?.aborted).toBe(true)
    await finishRead(pending.gate)

    expect(useWorkspaceStore.getState().currentNote).toBe(replacement)
    expect(mocks.success).not.toHaveBeenCalled()
    expect(mocks.error).not.toHaveBeenCalled()
  })

  it("merges the full remote note and local draft under the original owner", async () => {
    const pending = await prepareReload()
    await pending.startReload()
    await waitFor(() => expect(pending.explicitReads).toHaveLength(1))
    // Keyed toast destruction must leave the transferred read lease alive.
    expect(mocks.destroy).toHaveBeenCalledWith("workspace-note-version-conflict")
    expect(pending.explicitReads[0].abortSignal?.aborted).toBe(false)
    await finishRead(pending.gate)
    expect(pending.explicitReads[0].abortSignal?.aborted).toBe(true)

    expect(pending.explicitReads[0]).toMatchObject({
      path: `/api/v1/notes/${noteId}`,
      method: "GET",
      servicePromptConfig: { serverUrl: "https://research-a.example", expectedUserId: "alice" },
      headers: { "X-TLDW-Expected-User-ID": "alice" },
      abortSignal: expect.any(AbortSignal)
    })
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      id: noteId,
      title: "Alice draft",
      keywords: ["server-tag", "evidence"],
      version: 2,
      isDirty: true,
      knowledge_provenance_state: "active",
      knowledge_provenance_version: 5,
      knowledge_provenance_hash: `sha256:${"b".repeat(64)}`,
      knowledge_provenance: remoteHistory
    })
    expect(useWorkspaceStore.getState().currentNote.content).toContain("Concurrent server paragraph")
    expect(useWorkspaceStore.getState().currentNote.content).toContain("## Local Draft (Unsaved)")
    expect(useWorkspaceStore.getState().currentNote.content).toContain("Original draft body")
    expect(mocks.success).toHaveBeenCalledWith("Loaded latest note and preserved your unsaved draft.")
    expect(writes()).toHaveLength(1)
  })

  it.each([
    "note", "workspace", "account", "server", "note-return", "workspace-return",
    "account-return", "server-return", "newer-edits", "unmount"
  ] as const)("retains %s instead of publishing a delayed workspace-chip selection", async (change) => {
    const gate = deferred()
    const selected = { ...remoteNote(), id: otherId, title: "Other saved note" }
    const selectionReads: BgRequestInit[] = []
    useWorkspaceStore.setState({ currentNote: localDraft() })
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [selected]
      if (request.method === "GET" && request.path === `/api/v1/notes/${otherId}`) {
        selectionReads.push(request)
        await gate.promise
        return selected
      }
      return []
    })
    const view = render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    const user = userEvent.setup()
    await user.click(await screen.findByRole("button", { name: "Other saved note" }))
    await confirmReplacement()
    await waitFor(() => expect(selectionReads).toHaveLength(1))
    expect(selectionReads[0].abortSignal?.aborted).toBe(false)
    if (change === "unmount") view.unmount()
    else act(() => changeContext(change))
    expect(selectionReads[0].abortSignal?.aborted).toBe(true)
    const replacement = useWorkspaceStore.getState().currentNote
    await finishRead(gate)

    expect(useWorkspaceStore.getState().currentNote).toBe(replacement)
    expect(mocks.success).not.toHaveBeenCalled()
    expect(mocks.error).not.toHaveBeenCalled()
    expect(writes()).toEqual([])
  })

  it("releases a keyed dismissed conflict and refuses its retained callback", async () => {
    const pending = await prepareReload()
    const request = writes()[0][0] as BgRequestInit
    expect(request.abortSignal?.aborted).toBe(false)
    act(() => mocks.destroy("workspace-note-version-conflict"))
    expect(request.abortSignal?.aborted).toBe(true)
    const replacement = useWorkspaceStore.getState().currentNote
    await pending.startReload()
    await finishRead(pending.gate)
    expect(pending.explicitReads).toEqual([])
    expect(useWorkspaceStore.getState().currentNote).toBe(replacement)
    expect(mocks.success).not.toHaveBeenCalled()
  })

  it("releases the displaced conflict without its old callback destroying the replacement", async () => {
    const pending = await prepareReload()
    const displaced = writes()[0][0] as BgRequestInit
    await userEvent.setup().click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(mocks.open).toHaveBeenCalledTimes(2))
    expect(displaced.abortSignal?.aborted).toBe(true)
    const replacement = writes()[1][0] as BgRequestInit
    expect(replacement.abortSignal?.aborted).toBe(false)
    await pending.startReload()
    expect(pending.explicitReads).toEqual([])
    expect(mocks.destroy).not.toHaveBeenCalled()
    expect(replacement.abortSignal?.aborted).toBe(false)
    pending.view.unmount()
    expect(replacement.abortSignal?.aborted).toBe(true)
  })

  it("merges the current human edits made before clicking the owned conflict action", async () => {
    const pending = await prepareReload()
    act(() => changeContext("newer-edits"))
    await pending.startReload()
    await waitFor(() => expect(pending.explicitReads).toHaveLength(1))
    await finishRead(pending.gate)
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      title: "Newer human title", keywords: ["server-tag", "newer-human-tag"],
      version: 2, knowledge_provenance_version: 5, isDirty: true
    })
    expect(useWorkspaceStore.getState().currentNote.content).toContain("Concurrent server paragraph")
    expect(useWorkspaceStore.getState().currentNote.content).toContain("Newer human body")
    expect(mocks.success).toHaveBeenCalledTimes(1)
  })

  it("loads the full workspace-chip note under its captured owner and cleans up", async () => {
    const gate = deferred()
    const selected = { ...remoteNote(), id: otherId, title: "Other saved note" }
    let request: BgRequestInit | undefined
    useWorkspaceStore.setState({ currentNote: localDraft() })
    mocks.request.mockImplementation(async (input: BgRequestInit) => {
      if (input.path.includes("/search/")) return [selected]
      if (input.path === `/api/v1/notes/${otherId}`) {
        request = input
        await gate.promise
        return selected
      }
      return []
    })
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    await userEvent.setup().click(await screen.findByRole("button", { name: "Other saved note" }))
    await confirmReplacement()
    await waitFor(() => expect(request).toBeDefined())
    expect(request).toMatchObject({
      method: "GET", path: `/api/v1/notes/${otherId}`,
      servicePromptConfig: { serverUrl: "https://research-a.example", expectedUserId: "alice" },
      headers: { "X-TLDW-Expected-User-ID": "alice" }, abortSignal: expect.any(AbortSignal)
    })
    expect(request!.abortSignal?.aborted).toBe(false)
    await finishRead(gate)
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      id: otherId, title: "Other saved note", content: retainKnowledgeNoteProvenance(selected.content, selected),
      keywords: ["server-tag"], version: 2, isDirty: false,
      knowledge_provenance_version: 5, knowledge_provenance: remoteHistory
    })
    expect(mocks.success).toHaveBeenCalledWith("Note loaded")
    expect(request!.abortSignal?.aborted).toBe(true)
    expect(writes()).toEqual([])
  })

  it("cancels an older chip read and publishes only the newer selected full note", async () => {
    const olderGate = deferred()
    const newerGate = deferred()
    const older = { ...remoteNote(), id: otherId, title: "Older selection" }
    const newerId = "dea60b7b-a04f-4808-8ed0-92c1d8571e7a"
    const newer = { ...remoteNote(), id: newerId, title: "Newer selection", content: "Newer full body" }
    const reads: BgRequestInit[] = []
    useWorkspaceStore.setState({ currentNote: localDraft() })
    const initial = useWorkspaceStore.getState().currentNote
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [older, newer]
      if (request.path === `/api/v1/notes/${otherId}` || request.path === `/api/v1/notes/${newerId}`) {
        reads.push(request)
        await (request.path.endsWith(otherId) ? olderGate.promise : newerGate.promise)
        return request.path.endsWith(otherId) ? older : newer
      }
      return []
    })
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    const user = userEvent.setup()
    await user.click(await screen.findByRole("button", { name: "Older selection" }))
    await confirmReplacement()
    await waitFor(() => expect(reads).toHaveLength(1))
    await user.click(screen.getByRole("button", { name: "Newer selection" }))
    await confirmReplacement()
    await waitFor(() => expect(reads).toHaveLength(2))
    expect(reads[0].abortSignal?.aborted).toBe(true)
    expect(reads[1].abortSignal?.aborted).toBe(false)
    await finishRead(olderGate)
    expect(useWorkspaceStore.getState().currentNote).toBe(initial)
    expect(mocks.success).not.toHaveBeenCalled()
    await finishRead(newerGate)
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      id: newerId, content: retainKnowledgeNoteProvenance(newer.content, newer)
    })
    expect(mocks.success).toHaveBeenCalledTimes(1)
    expect(reads[1].abortSignal?.aborted).toBe(true)
  })


  it("retains a lost-ack Save receipt when newer typing cancels a pending chip read", async () => {
    const gate = deferred()
    const selected = { ...remoteNote(), id: otherId, title: "Other saved note" }
    let read: BgRequestInit | undefined
    useWorkspaceStore.setState({ currentNote: localDraft() })
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.path.includes("/search/")) return [selected]
      if (request.path === `/api/v1/notes/${otherId}`) {
        read = request
        await gate.promise
        return selected
      }
      if (request.method === "PUT") {
        if (writes().length === 1) throw new Error("Response lost after Save")
        return { ...request.body, id: noteId, version: 2 }
      }
      return []
    })
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    const user = userEvent.setup()
    await user.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(mocks.error).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(document.querySelector("button.ant-btn-loading")).toBeNull())
    const original = writes()[0][0]
    await user.click(await screen.findByRole("button", { name: "Other saved note" }))
    await confirmReplacement()
    await waitFor(() => expect(read).toBeDefined())
    const content = screen.getByRole("textbox", { name: "Note content" })
    await user.clear(content)
    await user.type(content, "Newer human body")
    expect(content).toHaveValue("Newer human body")
    const typedDraft = useWorkspaceStore.getState().currentNote
    expect(read!.abortSignal?.aborted).toBe(true)
    await user.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(mocks.success).toHaveBeenCalledWith("Note updated"))
    expect(writes()).toHaveLength(2)
    expect(writes()[1][0].headers["Idempotency-Key"]).toBe(original.headers["Idempotency-Key"])
    expect(writes()[1][0].body).toEqual(original.body)
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      ...typedDraft, id: noteId, version: 2, isDirty: true
    })
    const acknowledged = useWorkspaceStore.getState().currentNote
    await finishRead(gate)
    expect(useWorkspaceStore.getState().currentNote).toBe(acknowledged)
    expect(mocks.success).toHaveBeenCalledTimes(1)
  })

})


it("keeps a linked Note's observed tags within the account that supplied its list", async () => {
  const current = { ...draft(), isDirty: false };
  useWorkspaceStore.setState({ currentNote: current });
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/notes/research-workspace/")) return [{
      id: otherId, title: "Listed by Alice", workspace_note_id: 14,
      membership_version: 7, workspace_tags: ["Alice tag"], workspace_link_version: 3,
    }];
    return { id: otherId, title: "Bob's Note", content: "Bob's body", version: 2 };
  });
  render(<QuickNotesSection serverWorkspaceId="workspace-a" />);
  const chip = await screen.findByRole("button", { name: "Listed by Alice" });
  mocks.userId = "bob";
  await act(async () => { fireEvent.click(chip); });
  expect(mocks.request).not.toHaveBeenCalledWith(expect.objectContaining({ path: `/api/v1/notes/${otherId}` }));
  expect(useWorkspaceStore.getState().currentNote).toBe(current);
});

it.each(["account", "capability"])("retains an open linked draft when its %s changes before Save", async boundary => {
  const workspaceId = "workspace-a";
  const row = { ...draft(), id: otherId, title: "Alice's linked Note", version: 2 };
  useWorkspaceStore.setState({ currentNote: { ...draft(), isDirty: false } });
  mocks.request.mockImplementation(async (request: BgRequestInit) => request.path.includes("/notes/research-workspace/")
    ? [{ ...row, workspace_note_id: 14, membership_version: 4, workspace_tags: ["evidence"], workspace_link_version: 3 }] : row);
  const view = render(<QuickNotesSection serverWorkspaceId={workspaceId} />);
  fireEvent.click(await screen.findByRole("button", { name: row.title }));
  await waitFor(() => expect(useWorkspaceStore.getState().currentNote.id).toBe(otherId));
  if (boundary === "account") mocks.userId = "bob";
  else view.rerender(<QuickNotesSection serverWorkspaceId={null} noteWriteWorkspaceId={workspaceId} />);
  fireEvent.change(screen.getByRole("textbox", { name: "Note content" }), { target: { value: "Alice's local edit" } });
  await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Update" })); });
  await waitFor(() => expect(mocks.error).toHaveBeenCalled());
  expect(writes()).toEqual([]);
  expect(useWorkspaceStore.getState().currentNote).toMatchObject({ content: "Alice's local edit", isDirty: true });
});

it.each([false, true])("unlinks an open Quick Note and retains only its unsaved draft (dirty=%s)", async dirty => {
  const workspaceId = "workspace-a";
  const saved = { ...draft(), id: noteId, version: 2, isDirty: false };
  useWorkspaceStore.setState({ currentNote: saved });
  const gate = deferred();
  let removed = false;
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.method === "DELETE") { await gate.promise; removed = true; return undefined; }
    if (!removed && request.path.includes("/notes/research-workspace/")) return [{
      ...saved, workspace_note_id: 14, workspace_tags: ["evidence"], workspace_link_version: 3, membership_version: 4
    }];
    return [];
  });
  render(<QuickNotesSection serverWorkspaceId={workspaceId} />);
  fireEvent.click(await screen.findByRole("button", { name: "Remove Alice draft from workspace" }));
  fireEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Remove from workspace" }));
  await waitFor(() => expect(mocks.request).toHaveBeenCalledWith(expect.objectContaining({ method: "DELETE" })));
  if (dirty) fireEvent.change(screen.getByRole("textbox", { name: "Note content" }), { target: { value: "Unsaved edits" } });
  await act(async () => { gate.resolve(); await gate.promise; });
  await waitFor(() => expect(useWorkspaceStore.getState().currentNote.id).toBeUndefined());
  expect(useWorkspaceStore.getState().currentNote).toMatchObject(dirty
    ? { title: saved.title, content: "Unsaved edits", keywords: ["evidence"], isDirty: true }
    : { title: "", content: "", isDirty: false });
  expect(writes()).toEqual([]);
});

it("preserves exactly the shared relation tags on a body-only linked save", async () => {
  const tags = ["mineral", "workspace:geology"];
  const full = { id: noteId, title: "Basalt", content: "Initial body", keywords: ["library-only"], version: 7 };
  const workspaceId = "workspace-a";
  useWorkspaceStore.setState({ currentNote: { ...draft(), id: undefined, isDirty: false } });
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.path.includes("/notes/research-workspace/")) return [{
      ...full, workspace_note_id: 14, workspace_tags: tags, workspace_link_version: 4, membership_version: 10
    }];
    if (request.method === "GET" && request.path === `/api/v1/notes/${noteId}`) return full;
    if (request.method === "PUT") return {
      ...full, version: 8, content: "Revised body", research_workspace_link: { workspace_id: workspaceId, version: 4, tags },
    };
    return [];
  });
  render(<QuickNotesSection serverWorkspaceId={workspaceId} />);
  fireEvent.click(await screen.findByRole("button", { name: "Basalt" }));
  await waitFor(() => expect(useWorkspaceStore.getState().currentNote.id).toBe(noteId));
  fireEvent.change(screen.getByRole("textbox", { name: "Note content" }), { target: { value: "Revised body" } });
  fireEvent.click(screen.getByRole("button", { name: "Update" }));
  await waitFor(() => expect(writes()).toHaveLength(1));
  const request = writes()[0][0];
  expect(request.body).toMatchObject({
    content: "Revised body", research_workspace_tags: tags, expected_workspace_link_version: 4,
  });
  expect(request.body).not.toHaveProperty("keywords");
  await waitFor(() => expect(useWorkspaceStore.getState().currentNote.keywords).toEqual(tags));
});

describe("Quick Notes native provenance typing", () => {
  it.each(["canonical", "legacy-marker"] as const)("preserves spaced multiline typing and %s history through Save", async (kind) => {
    const history = { origin: "knowledge_qa" as const, question: "Retained typing evidence" }
    const initial: WorkspaceNote = {
      ...draft(), version: 1, isDirty: false,
      ...(kind === "canonical" ? {
        knowledge_provenance_state: "active" as const,
        knowledge_provenance_version: 2,
        knowledge_provenance_hash: `sha256:${"a".repeat(64)}`,
        knowledge_provenance: history
      } : {
        content: retainKnowledgeNoteProvenance("Original draft body", { knowledge_provenance: history })
      })
    }
    useWorkspaceStore.setState({ currentNote: initial })
    mocks.request.mockImplementation(async (request: BgRequestInit) => {
      if (request.method === "PUT") return {
        ...request.body, id: noteId, version: 2, ...knowledgeNoteHead(initial)
      }
      return []
    })
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>)
    const user = userEvent.setup()
    const content = screen.getByRole("textbox", { name: "Note content" })
    await user.clear(content)
    await user.type(content, "Alpha beta{enter}Gamma delta")
    const expected = "Alpha beta\nGamma delta"
    expect(content).toHaveValue(expected)
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      knowledge_provenance: history,
      ...(kind === "canonical" ? {
        knowledge_provenance_state: "active", knowledge_provenance_version: 2,
        knowledge_provenance_hash: `sha256:${"a".repeat(64)}`
      } : {})
    })
    await user.click(screen.getByRole("button", { name: "Update" }))
    await waitFor(() => expect(mocks.success).toHaveBeenCalledWith("Note updated"))
    expect(writes()).toHaveLength(1)
    const request = writes()[0][0]
    expect(request.headers["expected-version"]).toBe("1")
    expect(request.body.content).toBe(retainKnowledgeNoteProvenance(expected, { knowledge_provenance: history }))
    expect(readKnowledgeNoteProvenance(request.body.content)).toEqual(history)
    expect(content).toHaveValue(expected)
    expect(useWorkspaceStore.getState().currentNote.knowledge_provenance).toEqual(history)
  })
})

it.each(["single-user", "multi-user"] as const)(
  "confirms a cited create in a migrated %s Workspace without reviving legacy snapshots",
  async (mode) => {
    mocks.authMode = mode;
    localStorage.setItem(
      "tldw:research-workspace:migration:tombstone:workspace-a",
      JSON.stringify({
        legacyWorkspaceId: "workspace-a",
        serverWorkspaceId: "workspace-a",
        migrationId: "migration-a",
        contentRetained: false,
        deletedAt: "2026-10-08T00:00:00Z",
      }),
    );
    useWorkspaceStore.setState({
      currentNote: { title: "", content: "", keywords: [], isDirty: false },
    });
    act(() => {
      useWorkspaceStore.getState().captureToCurrentNote({
        title: "Migrated cited capture",
        content: "The telescope is Selene [0].",
        provenance: {
          origin: "knowledge_qa",
          sources: [
            {
              originalId: 1,
              mediaId: 1,
              title: "Rowan Observatory",
              excerpt: "The telescope is named Selene.",
              type: "document",
              sourceType: "document",
            },
          ],
        },
      });
    });
    mocks.request.mockImplementation(async (request: BgRequestInit) =>
      request.path.includes("/search/")
        ? []
        : {
            ...request.body,
            id: request.body.id,
            version: 1,
            knowledge_provenance_state: "active",
            knowledge_provenance_version: 1,
            knowledge_provenance: request.body.knowledge_provenance,
          },
    );
    render(<MemoryRouter><QuickNotesSection /></MemoryRouter>);
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(mocks.success).toHaveBeenCalled());
    expect(mocks.error).not.toHaveBeenCalled();
    expect(screen.getByTestId("quick-notes-saved-indicator")).toBeVisible();
    const current = useWorkspaceStore.getState().currentNote;
    expect(current.isDirty).toBe(false);
    expect(writes()).toHaveLength(1);
    expect(writes()[0][0].body.keywords).toContain("workspace:workspace-a");
    const queue = Object.values(
      await readSurfaceOfflineDraftQueue(
        createNotesGraphAuthorityScope(mocks.serverUrl, mocks.userId),
      ),
    );
    expect(queue).toHaveLength(1);
    expect(queue[0]).toMatchObject({
      noteId: current.id,
      baseVersion: 1,
      metadata: { quickNotesDirty: false },
    });
    expect(queue[0].pendingWrite).toBeUndefined();
    await flushWorkspacePersistence();
    const persisted = await useWorkspaceStore.persist
      .getOptions()
      .storage!.getItem(useWorkspaceStore.persist.getOptions().name);
    expect(
      persisted?.state?.workspaceSnapshots?.["workspace-a"],
    ).toBeUndefined();
  },
);

it.each([
  "checkpoint",
  "checkpoint-missing",
  "later-edits",
  "account",
  "workspace",
] as const)(
  "retains migrated create safety through %s at acknowledgement",
  async (boundary) => {
    localStorage.setItem(
      "tldw:research-workspace:migration:tombstone:workspace-a",
      JSON.stringify({
        legacyWorkspaceId: "workspace-a",
        serverWorkspaceId: "workspace-a",
        migrationId: "migration-a",
        contentRetained: false,
        deletedAt: "2026-10-08T00:00:00Z",
      }),
    );
    const { gate } = await beginSave("POST");
    let restoreCheckpointRead: (() => void) | undefined;
    if (boundary === "checkpoint-missing") {
      const get = PlasmoStorage.prototype.get;
      const reading = vi
        .spyOn(PlasmoStorage.prototype, "get")
        .mockImplementation(async function (key: string) {
          if (key.startsWith("tldw:notesOfflineDraftQueue:v1:"))
            return undefined;
          return get.call(this, key);
        });
      restoreCheckpointRead = () => reading.mockRestore();
    } else if (boundary === "checkpoint") {
      const set = PlasmoStorage.prototype.set;
      vi.spyOn(PlasmoStorage.prototype, "set").mockImplementation(
        async function (key, value) {
          const retained = value as {
            value?: { metadata?: Record<string, unknown> };
          };
          if (retained?.value?.metadata?.quickNotesAcceptedKey)
            throw new Error("Accepted checkpoint unavailable");
          return set.call(this, key, value);
        },
      );
    } else {
      act(() =>
        changeContext(boundary === "later-edits" ? "newer-edits" : boundary),
      );
    }
    const beforeAck = useWorkspaceStore.getState().currentNote;
    await finishSave(gate);
    restoreCheckpointRead?.();
    const queue = Object.values(
      await readSurfaceOfflineDraftQueue(
        createNotesGraphAuthorityScope("https://research-a.example", "alice"),
      ),
    );
    expect(writes()).toHaveLength(1);
    expect(queue).toHaveLength(1);
    if (boundary === "later-edits") {
      expect(mocks.success).toHaveBeenCalled();
      expect(useWorkspaceStore.getState().currentNote).toMatchObject({
        content: "Newer human body",
        isDirty: true,
      });
      expect(screen.queryByTestId("quick-notes-saved-indicator")).toBeNull();
      expect(queue[0]).toMatchObject({
        noteId,
        baseVersion: 4,
        content: "Newer human body",
        metadata: { quickNotesDirty: true },
      });
      expect(queue[0].pendingWrite).toBeUndefined();
    } else {
      expect(mocks.success).not.toHaveBeenCalled();
      expect(queue[0].pendingWrite?.body.id).toBe(noteId);
      expect(screen.queryByTestId("quick-notes-saved-indicator")).toBeNull();
      if (boundary.startsWith("checkpoint"))
        expect(mocks.error).toHaveBeenCalled();
      else expect(useWorkspaceStore.getState().currentNote).toBe(beforeAck);
    }
  },
);

it("appends each server message reference once on the current workspace link", async () => {
  const workspaceId = "workspace-a"
  useWorkspaceStore.setState({ workspaceId, currentNote: { ...draft(), id: undefined, isDirty: false } })
  mocks.request.mockImplementation(async (request: BgRequestInit) => {
    if (request.method !== "POST") return []
    return {
      ...draft(), id: noteId, version: 1, ...request.body as object,
      research_workspace_link: {
        workspace_id: workspaceId, tags: ["evidence"], version: 1, message_ids: ["first", "second"]
      }
    }
  })
  for (const messageId of ["first", "first", "second"]) {
    useWorkspaceStore.getState().captureToCurrentNote({
      content: "Captured text", messageRef: { workspaceId, messageId }
    })
  }
  render(<QuickNotesSection serverWorkspaceId={workspaceId} />)
  fireEvent.click(await screen.findByRole("button", { name: "Save" }))
  await waitFor(() => expect(writes()).toHaveLength(1))
  expect(writes()[0][0].body).toMatchObject({
    research_workspace_id: workspaceId, research_workspace_message_ids: ["first", "second"]
  })
  await waitFor(() => expect(useWorkspaceStore.getState().currentNote.pendingMessageRefs).toBeUndefined())
})
