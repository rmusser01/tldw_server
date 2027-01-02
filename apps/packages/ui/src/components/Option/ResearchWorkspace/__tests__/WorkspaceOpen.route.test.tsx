import React from "react";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { Message } from "@/store/option";
import type { ServerChatMessage } from "@/services/tldw/TldwApiClient";

// Replace only IndexedDB storage; production linking, reconciliation and restore stay connected.
const mirror = vi.hoisted(() => ({
  histories: new Map<string, Record<string, unknown>>(), messages: new Map<string, Record<string, unknown>>(),
  compare: new Map<string, Record<string, unknown>>(), selections: new Map<string, Record<string, unknown>>(), files: new Map<string, Record<string, unknown>>(),
  searchTokens: new Map<string, Record<string, unknown>>(),
  transactions: [] as string[],
}));
vi.mock("@/db/dexie/schema", () => {
  const table = (rows: Map<string, Record<string, unknown>>) => ({
    get: async (id: string) => structuredClone(rows.get(id)),
    bulkGet: async (ids: string[]) => ids.map(id => structuredClone(rows.get(id))),
    bulkPut: async (list: Record<string, unknown>[]) => {
      for (const row of list) rows.set(String(row.id), structuredClone(row));
      return list.map(row => row.id);
    },
    add: async (row: Record<string, unknown>) => { if (rows.has(String(row.id))) throw new Error("duplicate"); rows.set(String(row.id), structuredClone(row)); },
    put: async (row: Record<string, unknown>) => { rows.set(String(row.id), structuredClone(row)); },
    update: async (id: string, patch: Record<string, unknown>) => { rows.set(id, { ...rows.get(id), ...structuredClone(patch) }); },
    where: (field: string) => ({ equals: (value: string) => ({
      toArray: async () => structuredClone([...rows.values()].filter(row => row[field] === value)),
    }) }),
  });
  return { db: {
    chatHistories: table(mirror.histories), messages: table(mirror.messages),
    searchTokens: {
      bulkPut: async (rows: Array<{ token: string; history_id: string }>) => {
        for (const row of rows) mirror.searchTokens.set(JSON.stringify([row.token, row.history_id]), structuredClone(row));
      },
    },
    compareStates: table(mirror.compare), chatToolStates: table(new Map()), historySelections: table(mirror.selections), sessionFiles: table(mirror.files),
    transaction: async (mode: string, _tables: unknown[], fn: (tx: { abort: () => void }) => unknown) => {
      mirror.transactions.push(mode);
      return fn({ abort: () => { throw new Error("aborted"); } });
    },
  } };
});

const boundary = vi.hoisted(() => ({
  request: vi.fn(),
  api: { listWorkspaces: vi.fn(), getWorkspaceContext: vi.fn() },
  controller: new AbortController(),
  release: vi.fn(),
  userId: "1",
  scopeKey: "alice-open-scope",
}));
vi.mock("@/hooks/useTldwApiClient", () => ({
  useTldwApiClient: () => boundary.api,
}));
vi.mock("@/services/background-proxy", () => ({ bgRequest: boundary.request }));
vi.mock("@/services/service-prompts", () => {
  const captured = () => ({
    config: {
      serverUrl: "https://open.example.test",
      authMode: "multi-user" as const,
    },
    userId: boundary.userId,
  });
  return {
    resolveServicePromptScope: async () => ({
      ...captured(),
      scopeKey: boundary.scopeKey,
    }),
    loadServicePromptSnapshot: async () => ({
      scopeKey: boundary.scopeKey,
      requestScope: captured(),
      scopeSignal: boundary.controller.signal,
      scopeInvalidatedSignal: boundary.controller.signal,
      release: boundary.release,
    }),
  };
});
vi.mock("@/utils/research-workspace-prefill", async (original) => ({
  ...(await original<typeof import("@/utils/research-workspace-prefill")>()),
  readResearchWebCaptures: async () => [],
}));
// Inspect the real store at the production route boundary; full pane rendering is a separate live check.
vi.mock("../index", async () => {
  const { useWorkspaceStore } = await import("@/store/workspace");
  const { useLocation } = await import("react-router-dom");
  return {
    ResearchWorkspace: () => {
      const state = useWorkspaceStore();
      const location = useLocation();
      return (
        <>
          <h1>{state.workspaceName || "No active workspace"}</h1>
          <output data-testid="opened-sources">
            {state.sources.map((source) => source.id).join(",")}
          </output>
          <output data-testid="open-location">{location.search}</output>
        </>
      );
    },
  };
});

import {
  createEmptyWorkspaceSnapshot,
  flushWorkspacePersistence,
  useWorkspaceStore,
} from "@/store/workspace";
import { buildResearchWorkspaceServerSourceSignature } from "@/store/workspace-api";
import type { WorkspaceApiResponse } from "@/services/tldw/domains/workspace-api";
import { tldwClient } from "@/services/tldw/TldwApiClient";
import { materializeWorkspaceOutputs } from "@/services/workspace-artifact-catalog";
import type { WorkspaceArtifactRevision } from "@/services/tldw/domains/workspace-api";
import { mapServerChatMessagesToPlaygroundMessages } from "@/hooks/chat/useServerChatLoader";
import { WorkspacesManagerPage } from "../../Workspaces/WorkspacesManagerPage";
import { ResearchWorkspaceRouteGate } from "../ResearchWorkspaceRouteGate";
import { readSavedResearchWorkspaceChatReference } from "@/store/workspace-migration";
import { claimTextHash, type ClaimVerification } from "@/utils/claim-verification";

const TARGET = "workspace-A";
const PREVIOUS = "workspace-B";
const serverWorkspace: WorkspaceApiResponse = {
  id: TARGET,
  name: "Alpha",
  archived: false,
  deleted: false,
  workspace_profile: "research",
  study_materials_policy: "workspace",
  created_at: "2026-10-01T00:00:00Z",
  last_modified: "2026-10-02T00:00:00Z",
  version: 1,
  banner_title: null,
  banner_subtitle: null,
  banner_color: null,
  audio_provider: null,
  audio_model: null,
  audio_voice: null,
  audio_speed: null,
};
const canonical = () => ({
  workspace_id: TARGET,
  workspace: { ...serverWorkspace },
  workspace_profile: "research",
  workspace_kind: "research_workspace",
  schema_version: 2,
  generated_at: "2026-10-03T00:00:00Z",
  attention_state: "ready",
  resolution: { status: "complete", partial_errors: [] },
  project_root: {
    state: "not_configured",
    root_id: null,
    backend: null,
    display_name: null,
    path_hint: null,
    git_state: null,
    file_inventory_state: "not_started",
    file_inventory: {
      state: "not_started",
      indexed_file_count: null,
      total_file_count: null,
      updated_at: null,
      available: false,
    },
    indexing_state: null,
    sandbox_mount_state: null,
    mcp_trust_state: null,
  },
  sources: {
    items: [
      {
        id: "source-A",
        workspace_id: TARGET,
        media_id: 11,
        title: "Alpha source",
        source_type: "text",
        selected: true,
        added_at: "2026-10-01T00:00:00Z",
        version: 1,
        state: "queryable",
        readiness: { fts_ready: true, text_extracted: true },
      },
    ],
    summary: {
      total: 1,
      selected: 1,
      queryable: 1,
      partially_queryable: 0,
      processing: 0,
      failed: 0,
      missing: 0,
    },
  },
  capabilities: {},
  services: {},
  allowed_actions: {},
  active_jobs: [],
  active_operations: [],
  partial_errors: [] as Array<{ code: string }>,
});
const reply = async ({ path }: { path: string }) => {
  if (path.startsWith("/api/v1/chats/?")) return { chats: [], total: 0 };
  if (path === `/api/v1/workspaces/${TARGET}`) return serverWorkspace;
  if (path === `/api/v1/workspaces/${TARGET}/sources`) return canonical().sources.items;
  if (path === `/api/v1/workspaces/${TARGET}/context`) return canonical();
  if (
    path === `/api/v1/workspaces/${TARGET}/artifacts` ||
    path === `/api/v1/workspaces/${TARGET}/artifact-revisions` ||
    path === `/api/v1/workspaces/${TARGET}/notes`
  )
    return [];
  if (path.startsWith("/api/v1/notes/search/")) return { notes: [] };
  throw new Error("Unexpected canonical workspace request");
};
const snapshot = (id: string, name: string) =>
  createEmptyWorkspaceSnapshot({
    id,
    name,
    tag: `workspace:${name.toLowerCase()}`,
    createdAt: new Date("2026-10-01T00:00:00Z"),
  });
const prepare = (cached: boolean, scopeKey?: string) => {
  if (cached) {
    const alpha = snapshot(TARGET, "Alpha");
    alpha.sources = [
      {
        id: "source-A",
        mediaId: 11,
        title: "Alpha source",
        type: "text",
        status: "ready",
        addedAt: new Date(),
      },
    ];
    alpha.selectedSourceIds = ["source-A"];
    if (scopeKey) {
      alpha.serverWorkspace = {
        scopeKey,
        sourceSignature: buildResearchWorkspaceServerSourceSignature(alpha.sources),
        selectedSourceSignature: "source-A",
        metadata: serverWorkspace,
        notes: [],
      };
    }
    useWorkspaceStore.getState().restoreServerWorkspace(alpha);
  }
  useWorkspaceStore
    .getState()
    .restoreServerWorkspace(snapshot(PREVIOUS, "Beta"));
  useWorkspaceStore.getState().setCurrentNote({
    title: "Beta draft",
    content: "Keep unsaved Beta",
    keywords: [],
    isDirty: true,
  });
};
const mount = async (entry = "/workspaces") => {
  const view = render(
    <MemoryRouter initialEntries={[entry]}>
      <Routes>
        <Route path="/workspaces" element={<WorkspacesManagerPage />} />
        <Route
          path="/research-workspace"
          element={<ResearchWorkspaceRouteGate />}
        />
      </Routes>
    </MemoryRouter>,
  );
  await act(async () => {
    await vi.dynamicImportSettled();
  });
  return view;
};

beforeEach(() => {
  mirror.histories.clear(); mirror.messages.clear(); mirror.compare.clear(); mirror.selections.clear(); mirror.files.clear(); mirror.searchTokens.clear(); mirror.transactions = [];
  localStorage.clear();
  useWorkspaceStore.getState().reset();
  useWorkspaceStore.setState({ storeHydrated: true });
  boundary.userId = "1";
  boundary.scopeKey = "alice-open-scope";
  boundary.controller = new AbortController();
  boundary.release.mockReset();
  boundary.request.mockReset().mockImplementation(reply);
  boundary.api.listWorkspaces
    .mockReset()
    .mockResolvedValue({ items: [serverWorkspace], total: 1 });
  boundary.api.getWorkspaceContext.mockReset().mockResolvedValue(canonical());
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  useWorkspaceStore.getState().reset();
});

it.each([true, false])(
  "opens requested canonical workspace through manager with cached target=%s",
  async (cached) => {
    prepare(cached, boundary.scopeKey);
    await mount();
    fireEvent.click(await screen.findByRole("button", { name: "Open Alpha" }));
    await act(async () => {
      await vi.dynamicImportSettled();
    });
    await waitFor(() =>
      expect(useWorkspaceStore.getState().workspaceId).toBe(TARGET),
    );
    expect(await screen.findByTestId("open-location")).toHaveTextContent(
      `?workspace=${TARGET}`,
    );
    expect(await screen.findByRole("heading", { name: "Alpha" })).toBeVisible();
    expect(await screen.findByTestId("opened-sources")).toHaveTextContent(
      "source-A",
    );
    expect(useWorkspaceStore.getState().selectedSourceIds).toEqual([
      "source-A",
    ]);
    expect(
      useWorkspaceStore.getState().workspaceSnapshots[PREVIOUS].currentNote
        .content,
    ).toBe("Keep unsaved Beta");
    expect(
      boundary.request.mock.calls.every(
        ([request]) => request.method === "GET",
      ),
    ).toBe(true);
    for (const suffix of ["", "/sources", "/artifacts", "/notes"]) {
      expect(boundary.request).toHaveBeenCalledWith(expect.objectContaining({
        path: `/api/v1/workspaces/${TARGET}${suffix}`,
        method: "GET",
        headers: { "X-TLDW-Expected-User-ID": "1" }
      }));
    }
  },
);

it("opens a direct server-only target without initializing another workspace", async () => {
  prepare(false);
  await mount(`/research-workspace?source_workspace_id=${TARGET}`);
  await waitFor(() =>
    expect(useWorkspaceStore.getState().workspaceId).toBe(TARGET),
  );
  expect(await screen.findByTestId("opened-sources")).toHaveTextContent(
    "source-A",
  );
  expect(
    useWorkspaceStore.getState().workspaceSnapshots[PREVIOUS].currentNote
      .content,
  ).toBe("Keep unsaved Beta");
});

it("opens the target from its catalog and fetches only the selected output", async () => {
  prepare(false);
  const base = `/api/v1/workspaces/${TARGET}`;
  const rows: WorkspaceArtifactRevision[] = ["first", "second"].map(id => ({
    id, workspace_id: TARGET, display_id: id, version: 1, display_version: 1,
    artifact_type: "summary", title: id, status: "complete", defer_detail: true,
    created_at: "2026-10-01T00:00:00Z", imported: false, model: null, provider: null,
  }));
  boundary.request.mockImplementation(async request => {
    if (request.path === `${base}/artifact-revisions`) return rows;
    if (request.path === `${base}/artifacts/second`) return { ...rows[1], content: "Saved second output" };
    return reply(request);
  });
  const artifactRequests = () => boundary.request.mock.calls
    .map(([request]) => request.path).filter(path => path.startsWith(`${base}/artifact`));

  await mount(`/research-workspace?source_workspace_id=${TARGET}`);
  await screen.findByTestId("opened-sources");
  const [first, second] = useWorkspaceStore.getState().generatedArtifacts;
  expect([first.id, second.id]).toEqual(["first", "second"]);
  expect(artifactRequests()).toEqual([`${base}/artifact-revisions`]);

  await act(async () => { await materializeWorkspaceOutputs(TARGET, second); });
  expect(artifactRequests()).toEqual([`${base}/artifact-revisions`, `${base}/artifacts/second`]);
  const saved = useWorkspaceStore.getState().generatedArtifacts;
  expect(saved[0]).toBe(first);
  expect(saved[1].content).toBe("Saved second output");
});

it.each([
  ["canonical UUID only", [`workspace:${TARGET}`]],
  ["historical name and canonical UUID", ["workspace:alpha", `workspace:${TARGET}`]],
])("keeps canonical Notes discoverable after fresh restore with %s tags", async (_label, keywords) => {
  prepare(false);
  const note = { id: "owned-note", title: "Retained research", content: "Exact saved note", version: 2, keywords };
  boundary.request.mockImplementation(async (input) => {
    if (input.path.startsWith("/api/v1/notes/search/")) return { notes: [note] };
    if (input.path === "/api/v1/notes/owned-note") return note;
    return reply(input);
  });

  await mount(`/research-workspace?source_workspace_id=${TARGET}`);
  await screen.findByTestId("opened-sources");
  const state = useWorkspaceStore.getState();
  expect(state.workspaceTag).toBe(`workspace:${TARGET}`);
  expect(state.currentNote).toMatchObject({ id: note.id, content: note.content, isDirty: false });
  expect(boundary.request).toHaveBeenCalledWith(expect.objectContaining({
    path: `/api/v1/notes/search/?tokens=${encodeURIComponent(state.workspaceTag)}&limit=100&include_keywords=true`,
  }));
});

it.each(["context", "artifact-revisions"])("keeps the current workspace and draft when the target %s is unavailable", async (resource) => {
  prepare(false);
  boundary.request.mockImplementation(async request => {
    if (request.path === `/api/v1/workspaces/${TARGET}/${resource}`) {
      throw Object.assign(new Error("Unavailable"), { status: resource === "context" ? 404 : 503 });
    }
    return reply(request);
  });
  await mount(`/research-workspace?source_workspace_id=${TARGET}`);
  await screen.findByRole("alert");
  expect(useWorkspaceStore.getState().workspaceId).toBe(PREVIOUS);
  expect(useWorkspaceStore.getState().currentNote.content).toBe(
    "Keep unsaved Beta",
  );
  expect(
    useWorkspaceStore.getState().workspaceSnapshots[TARGET],
  ).toBeUndefined();
  expect(boundary.request).not.toHaveBeenCalledWith(expect.objectContaining({
    path: `/api/v1/workspaces/${TARGET}/artifacts`,
  }));
});

it.each(["account", "workspace", "unmount"] as const)(
  "retires held canonical target after %s changes",
  async (kind) => {
    prepare(false);
    let finish!: () => void;
    boundary.request.mockImplementation((request: { path: string }) =>
      request.path.endsWith("/context")
        ? new Promise((resolve) => {
            finish = () => resolve(canonical());
          })
        : reply(request),
    );
    const view = await mount(
      `/research-workspace?source_workspace_id=${TARGET}`,
    );
    await waitFor(() => expect(finish).toBeTypeOf("function"));
    if (kind === "account") boundary.controller.abort();
    else if (kind === "workspace")
      useWorkspaceStore
        .getState()
        .restoreServerWorkspace(snapshot("workspace-C", "Gamma"));
    else view.unmount();
    await act(async () => {
      finish();
      await Promise.resolve();
    });
    await waitFor(() => expect(boundary.release).toHaveBeenCalledOnce());
    expect(useWorkspaceStore.getState().workspaceId).toBe(
      kind === "workspace" ? "workspace-C" : PREVIOUS,
    );
    expect(
      useWorkspaceStore.getState().workspaceSnapshots[TARGET],
    ).toBeUndefined();
  },
);

it.each([
  "",
  "workspace-A&source_workspace_id=workspace-B",
  "%20",
  "x".repeat(129),
])(
  "rejects an invalid target without mounting or loading a workspace: %s",
  async (target) => {
    prepare(false);
    await mount("/research-workspace?source_workspace_id=" + target);
    await screen.findByRole("alert");
    expect(boundary.request).not.toHaveBeenCalled();
    expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
    expect(useWorkspaceStore.getState().currentNote.content).toBe(
      "Keep unsaved Beta",
    );
  },
);

it("opens the target through Retry after a temporary refusal, without losing the previous draft", async () => {
  prepare(false);
  boundary.request.mockRejectedValueOnce(
    Object.assign(new Error("Unavailable"), { status: 403 }),
  );
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByRole("alert");
  fireEvent.click(screen.getByRole("button", { name: "Retry" }));
  expect(await screen.findByTestId("opened-sources")).toHaveTextContent(
    "source-A",
  );
  expect(
    useWorkspaceStore.getState().workspaceSnapshots[PREVIOUS].currentNote
      .content,
  ).toBe("Keep unsaved Beta");
});

it.each(["partial", "foreign", "archived", "deleted"])(
  "does not apply an incomplete or inaccessible canonical target: %s",
  async (kind) => {
    prepare(true);
    const value = canonical();
    if (kind === "partial")
      value.partial_errors = [{ code: "sources_unavailable" }];
    else if (kind === "foreign") value.workspace_id = "workspace-foreign";
    else value.workspace[kind as "archived" | "deleted"] = true;
    boundary.request.mockImplementation((request: { path: string }) =>
      request.path.endsWith("/context")
        ? Promise.resolve(value)
        : reply(request),
    );
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    await screen.findByRole("alert");
    expect(useWorkspaceStore.getState().workspaceId).toBe(PREVIOUS);
    expect(useWorkspaceStore.getState().currentNote.content).toBe(
      "Keep unsaved Beta",
    );
    expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  },
);

it.each(["cached", "active", "other-account"])(
  "uses canonical target fields instead of unbound %s data",
  async (kind) => {
    prepare(true);
    useWorkspaceStore.getState().switchWorkspace(TARGET);
    useWorkspaceStore.getState().setCurrentNote({
      title: "Old saved note",
      content: "Old private content",
      keywords: [],
      isDirty: false,
    });
    if (kind !== "active")
      useWorkspaceStore.getState().switchWorkspace(PREVIOUS);
    if (kind === "other-account") {
      boundary.userId = "2";
      boundary.scopeKey = "bob-open-scope";
    }
    const value = canonical();
    value.workspace.name = "Fresh canonical Alpha";
    value.sources.items = [];
    boundary.request.mockImplementation((request: { path: string }) =>
      request.path.endsWith("/context")
        ? Promise.resolve(value)
        : reply(request),
    );
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    expect(
      await screen.findByRole("heading", { name: "Fresh canonical Alpha" }),
    ).toBeVisible();
    expect(useWorkspaceStore.getState().sources).toEqual([]);
    expect(useWorkspaceStore.getState().selectedSourceIds).toEqual([]);
    expect(useWorkspaceStore.getState().currentNote.content).not.toContain(
      "Old private content",
    );
  },
);

it.each(["cached", "active"])(
  "keeps an unbound dirty %s target intact instead of replacing its draft",
  async (kind) => {
    prepare(true);
    useWorkspaceStore.getState().switchWorkspace(TARGET);
    useWorkspaceStore.getState().setCurrentNote({
      title: "Alpha draft",
      content: "Keep unsaved Alpha",
      keywords: [],
      isDirty: true,
    });
    if (kind === "cached")
      useWorkspaceStore.getState().switchWorkspace(PREVIOUS);
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    await screen.findByRole("alert");
    const state = useWorkspaceStore.getState();
    expect(state.workspaceId).toBe(kind === "active" ? TARGET : PREVIOUS);
    expect(
      (kind === "active"
        ? state.currentNote
        : state.workspaceSnapshots[TARGET].currentNote
      ).content,
    ).toBe("Keep unsaved Alpha");
    expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  },
);

it.each(["retained-hint", "pre-hint"])("opens a saved canonical Chat after real persistence rehydration through the requested route (%s)", async (hint) => {
  prepare(true);
  useWorkspaceStore.getState().switchWorkspace(TARGET);
  const serverMessages = [{
    id: "canonical-answer", role: "assistant" as const, sender: "AI",
    content: "Canonical cited answer", created_at: "2026-10-31T00:00:00Z", version: 1,
  }];
  const messages = mapServerChatMessagesToPlaygroundMessages({ serverMessages, assistantName: "AI", characterId: null });
  useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, {
    messages, history: [], historyId: null, serverChatId: "verified-chat",
  }, { scopeKey: boundary.scopeKey, isCurrent: () => !boundary.controller.signal.aborted });
  await flushWorkspacePersistence();
  await useWorkspaceStore.persist.rehydrate();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.messages).toEqual(messages);
  if (hint === "pre-hint") {
    const savedHint = readSavedResearchWorkspaceChatReference(localStorage, TARGET, boundary.scopeKey);
    expect(savedHint.raw).not.toBeNull();
    localStorage.removeItem(savedHint.key);
  }
  boundary.request.mockImplementation((request: { path: string }) =>
    request.path.startsWith("/api/v1/chats/verified-chat/messages")
      ? Promise.resolve({ messages: serverMessages, total: 1 })
      : request.path.startsWith("/api/v1/chats/verified-chat?")
        ? Promise.resolve({ id: "verified-chat", scope_type: "workspace", workspace_id: TARGET, deleted: false })
        : reply(request));
  const list = vi.spyOn(tldwClient, "listChatMessages");
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await waitFor(() => expect(list).toHaveBeenCalledWith("verified-chat",
    expect.objectContaining({ include_metadata: "true", include_images: "true", render_placeholders: "false" }),
    expect.objectContaining({ fresh: true,
      scope: { type: "workspace", workspaceId: TARGET },
      requestScope: expect.objectContaining({ userId: "1" }) })));
  expect(boundary.request.mock.calls.some(([request]) => {
    const url = new URL(request.path, "https://open.example.test");
    return url.pathname === "/api/v1/chats/verified-chat/messages" &&
      url.searchParams.get("scope_type") === "workspace" && url.searchParams.get("workspace_id") === TARGET;
  })).toBe(true);
  const loaded = await list.mock.results[0].value;
  expect(mapServerChatMessagesToPlaygroundMessages({ serverMessages: loaded, assistantName: "AI", characterId: null })).toEqual(messages);
  expect(await screen.findByTestId("opened-sources")).toHaveTextContent("source-A");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.serverChatId).toBe("verified-chat");
});

it("verifies a cached branched Chat against its newest path, not every saved alternative (CM-N2)", async () => {
  prepare(true);
  useWorkspaceStore.getState().switchWorkspace(TARGET);
  const serverMessages = [
    { id: "question", role: "user" as const, content: "Saved question",
      created_at: "2026-10-31T00:00:00Z", version: 1, parent_message_id: null },
    { id: "older-answer", role: "assistant" as const, sender: "AI", content: "Older answer",
      created_at: "2026-10-31T00:00:01Z", version: 1, parent_message_id: "question" },
    { id: "newer-answer", role: "assistant" as const, sender: "AI", content: "Newer answer",
      created_at: "2026-10-31T00:00:02Z", version: 1, parent_message_id: "question" },
  ];
  const messages = mapServerChatMessagesToPlaygroundMessages({
    serverMessages: [serverMessages[0], serverMessages[2]], assistantName: "AI", characterId: null });
  useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, {
    messages, history: [], historyId: null, serverChatId: "verified-chat",
  }, { scopeKey: boundary.scopeKey, isCurrent: () => !boundary.controller.signal.aborted });
  await flushWorkspacePersistence();
  await useWorkspaceStore.persist.rehydrate();
  boundary.request.mockImplementation((request: { path: string }) =>
    request.path.startsWith("/api/v1/chats/verified-chat/messages")
      ? Promise.resolve({ messages: serverMessages, total: 3 })
      : request.path.startsWith("/api/v1/chats/verified-chat?")
        ? Promise.resolve({ id: "verified-chat", scope_type: "workspace", workspace_id: TARGET, deleted: false })
        : reply(request));
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  // Before CM-N2 the older answer made the cache look edited, and the restore stopped.
  expect(await screen.findByTestId("opened-sources")).toHaveTextContent("source-A");
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.serverChatId).toBe("verified-chat");
});

it("still verifies an older cache of a branched Chat that holds every saved message (CM-N2 transition)", async () => {
  prepare(true);
  useWorkspaceStore.getState().switchWorkspace(TARGET);
  const serverMessages = [
    { id: "question", role: "user" as const, content: "Saved question",
      created_at: "2026-10-31T00:00:00Z", version: 1, parent_message_id: null },
    { id: "older-answer", role: "assistant" as const, sender: "AI", content: "Older answer",
      created_at: "2026-10-31T00:00:01Z", version: 1, parent_message_id: "question" },
    { id: "newer-answer", role: "assistant" as const, sender: "AI", content: "Newer answer",
      created_at: "2026-10-31T00:00:02Z", version: 1, parent_message_id: "question" },
  ];
  // Cached before CM-N2, when the flat list showed every alternative.
  const messages = mapServerChatMessagesToPlaygroundMessages({ serverMessages, assistantName: "AI", characterId: null });
  useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, {
    messages, history: [], historyId: null, serverChatId: "verified-chat",
  }, { scopeKey: boundary.scopeKey, isCurrent: () => !boundary.controller.signal.aborted });
  await flushWorkspacePersistence();
  await useWorkspaceStore.persist.rehydrate();
  boundary.request.mockImplementation((request: { path: string }) =>
    request.path.startsWith("/api/v1/chats/verified-chat/messages")
      ? Promise.resolve({ messages: serverMessages, total: 3 })
      : request.path.startsWith("/api/v1/chats/verified-chat?")
        ? Promise.resolve({ id: "verified-chat", scope_type: "workspace", workspace_id: TARGET, deleted: false })
        : reply(request));
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  expect(await screen.findByTestId("opened-sources")).toHaveTextContent("source-A");
  expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.serverChatId).toBe("verified-chat");
});

it.each([
  "body", "role", "version", "metadata", "sources", "images", "variants",
  "unknown", "order", "duplicate", "history", "history-id",
  "concurrent-cache", "concurrent-reference", "concurrent-account", "outage",
  "absent-clear", "absent-new-reference", "absent-tombstone-clear",
])("retains local Workspace Chat work after %s differs from canonical data", async (change) => {
  prepare(true);
  useWorkspaceStore.getState().switchWorkspace(TARGET);
  const serverMessages = [
    { id: "canonical-user", role: "user" as const, content: "Saved question",
      created_at: "2026-10-31T00:00:00Z", version: 1 },
    { id: "canonical-answer", role: "assistant" as const, sender: "AI",
      content: "Saved answer", created_at: "2026-10-31T00:00:01Z", version: 1,
      metadata_extra: { audit: "canonical" } },
  ];
  const messages = mapServerChatMessagesToPlaygroundMessages({ serverMessages, assistantName: "AI", characterId: null });
  if (change === "body") messages[1].message = "Keep edited answer";
  if (change === "role") messages[1].isBot = false;
  if (change === "version") messages[1].serverMessageVersion = 2;
  if (change === "metadata") messages[1].metadataExtra = { audit: "Keep local metadata" };
  if (change === "sources") Object.assign(messages[1], { sources: [{ title: "Keep local citation", content: "Private" }] });
  if (change === "images") messages[1].images = ["data:image/png;base64,bG9jYWw="];
  if (change === "variants") Object.assign(messages[1], { variants: [{ message: "Keep alternate answer" }] });
  if (change === "unknown") Object.assign(messages[1], { id: "unknown-local", serverMessageId: undefined });
  if (change === "order") messages.reverse();
  if (change === "duplicate") messages[1].serverMessageId = messages[0].serverMessageId;
  const session = { messages, history: [], historyId: null, serverChatId: "verified-chat" };
  if (change === "history-id") Object.assign(session, { historyId: "unverified-local-mirror" });
  const save = useWorkspaceStore.getState().saveWorkspaceChatSession;
  save(TARGET, session, { scopeKey: boundary.scopeKey, isCurrent: () => !boundary.controller.signal.aborted });
  await flushWorkspacePersistence();
  await useWorkspaceStore.persist.rehydrate();
  let preserved = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  const savedHint = readSavedResearchWorkspaceChatReference(localStorage, TARGET, boundary.scopeKey);
  expect(savedHint.raw).not.toBeNull();
  const hintKey = savedHint.key;
  if (change.startsWith("absent-")) localStorage.removeItem(hintKey);
  if (change === "history") {
    preserved = { ...preserved!, history: [{ role: "system", content: "Keep local instruction" }] };
    save(TARGET, preserved);
  }
  boundary.request.mockImplementation((request: { path: string }) => {
    if (request.path.startsWith("/api/v1/chats/verified-chat/messages")) {
      if (change === "outage") throw new Error("Controlled canonical read failure");
      if (change.startsWith("absent-")) return Promise.resolve().then(() => {
        if (change === "absent-tombstone-clear") localStorage.setItem(
          "tldw:research-workspace:migration:tombstone:" + TARGET,
          JSON.stringify({ legacyWorkspaceId: TARGET, serverWorkspaceId: TARGET,
            migrationId: "new-acknowledged-migration", serverScopeKey: boundary.scopeKey,
            contentRetained: false, deletedAt: "2026-10-31T00:00:00Z",
            chatReference: { referenceId: TARGET, serverChatId: null } }));
        else localStorage.setItem(hintKey, JSON.stringify({ referenceId: TARGET,
          serverChatId: change === "absent-clear" ? null : "newer-selected-chat" }));
        return { messages: serverMessages, total: 2 };
      });
      if (change === "concurrent-cache") {
        preserved = { ...preserved!, messages: preserved!.messages.map((message, index) =>
          index === 1 ? { ...message, message: "Keep newer concurrent edit" } : message) };
        save(TARGET, preserved);
      }
      if (change === "concurrent-reference") {
        useWorkspaceStore.setState({ workspaceChatReferenceId: "newer-reference" });
        save(TARGET + "::newer-reference", preserved!);
      }
      if (change === "concurrent-account") boundary.controller.abort();
      return Promise.resolve({ messages: serverMessages, total: 2 });
    }
    if (request.path.startsWith("/api/v1/chats/verified-chat?"))
      return Promise.resolve({ id: "verified-chat", scope_type: "workspace", workspace_id: TARGET, deleted: false });
    return reply(request);
  });
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByRole("alert");
  expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(preserved);
});

it("keeps an unverified cached Chat instead of replacing or displaying it", async () => {
  prepare(true);
  useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, {
    messages: [],
    history: [],
    historyId: null,
    serverChatId: "unverified-chat",
  });
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByRole("alert");
  expect(useWorkspaceStore.getState().workspaceId).toBe(PREVIOUS);
  expect(
    useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.serverChatId,
  ).toBe("unverified-chat");
  expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
});

it.each([true, false, "history-id"])(
  "validates receipt Chat ownership without discarding local work=%s",
  async (hasLocalMessage) => {
    prepare(true);
    const cachedChat = {
      messages:
        hasLocalMessage === true
          ? [
              {
                isBot: true,
                name: "AI",
                message: "Keep unacknowledged answer",
                sources: [],
              },
            ]
          : [],
      history: [],
      historyId: hasLocalMessage === "history-id" ? "keep-local-history" : null,
      serverChatId: "verified-chat",
    };
    useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, cachedChat);
    localStorage.setItem(
      "tldw:research-workspace:migration:tombstone:workspace-A",
      JSON.stringify({
        serverWorkspaceId: TARGET,
        migrationId: "valid-migration",
        serverScopeKey: "alice-open-scope",
        contentRetained: false,
        deletedAt: "2026-10-01T00:00:00Z",
        chatReference: { referenceId: TARGET, serverChatId: "verified-chat" },
      }),
    );
    boundary.request.mockImplementation((request: { path: string }) =>
      request.path.startsWith("/api/v1/chats/")
        ? Promise.resolve({
            id: "verified-chat",
            scope_type: "workspace",
            workspace_id: TARGET,
            deleted: false,
          })
        : reply(request),
    );
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    if (hasLocalMessage) {
      await screen.findByRole("alert");
      expect(useWorkspaceStore.getState().workspaceId).toBe(PREVIOUS);
      expect(
        useWorkspaceStore.getState().getWorkspaceChatSession(TARGET),
      ).toEqual(cachedChat);
      expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
    } else {
      expect(await screen.findByTestId("opened-sources")).toHaveTextContent(
        "source-A",
      );
      expect(
        useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)
          ?.serverChatId,
      ).toBe("verified-chat");
    }
  },
);

it("keeps the existing Deep Research return route and active Chat intact", async () => {
  prepare(true);
  useWorkspaceStore.getState().switchWorkspace(TARGET);
  const session = {
    messages: [
      { isBot: true, name: "AI", message: "Keep current answer", sources: [] },
    ],
    history: [],
    historyId: "current-local-history",
    serverChatId: "current-chat",
  };
  useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, session);
  await mount(
    "/research-workspace?source_workspace_id=" +
      TARGET +
      "&research_run_id=run-123",
  );
  expect(await screen.findByRole("heading", { name: "Alpha" })).toBeVisible();
  expect(await screen.findByTestId("open-location")).toHaveTextContent(
    "research_run_id=run-123",
  );
  expect(boundary.request).not.toHaveBeenCalled();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(
    session,
  );
});

it("does not treat an invalid Deep Research flag as an ordinary Open bypass", async () => {
  prepare(false);
  boundary.request.mockRejectedValue(
    Object.assign(new Error("Unavailable"), { status: 403 }),
  );
  await mount(
    "/research-workspace?source_workspace_id=" + TARGET + "&research_run_id=",
  );
  await screen.findByRole("alert");
  expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  expect(useWorkspaceStore.getState().workspaceId).toBe(PREVIOUS);
});


const prepareOwnedMirror = async (legacyParent = false, cited = false, nullLocalParent = false, verification?: ClaimVerification) => {
  prepare(true);
  useWorkspaceStore.getState().switchWorkspace(TARGET);
  const { linkServerChatMirror, reconcileServerChatMirror, serverChatMirrorOwnerKey } = await import("@/db/dexie/server-chat-mirror");
  const serverMessages: ServerChatMessage[] = [
    { id: "server-user", role: "user" as const, content: "Saved question", parent_message_id: null,
      created_at: "2026-10-31T00:00:00Z", version: 1 },
    { id: "server-answer", role: "assistant" as const, sender: "assistant", content: "Saved cited answer", parent_message_id: "server-user",
      created_at: "2026-10-31T00:00:01Z", version: 1 },
  ];
  if (legacyParent) serverMessages[1].parent_message_id = null;
  if (cited) Object.assign(serverMessages[1], { metadata_extra: { workspace_rag_sources_v1: {
    origin: "knowledge_qa", sources: [{ originalId: 42, mediaId: 42, title: "Rowan",
      excerpt: "Selene is the telescope.", type: "text", sourceType: "file" }],
  }, ...(verification ? { claim_verification: verification } : {}) } });
  if (verification) serverMessages[1].content = verification.findings[0].text;
  const messages = mapServerChatMessagesToPlaygroundMessages({ serverMessages, assistantName: "AI", characterId: null })
    .map((row, index) => ({ ...row, id: index ? "local-answer" : "local-user",
      name: index ? "Qwen" : "You", createdAt: index + 17, modelId: index ? "local-qwen" : undefined,
      modelName: index ? "Qwen" : undefined, reasoning_time_taken: index ? 0.15 : undefined,
      parentMessageId: index && !nullLocalParent ? "local-user" : null }));
  if (cited) Object.assign(messages[1], { sources: [{
    name: "Rowan", type: "file", pageContent: "Selene is the telescope.", mode: "rag",
    metadata: { media_id: "42", title: "Rowan", type: "file", displayOnly: "retained" },
  }] });
  const ownerKey = serverChatMirrorOwnerKey({ requestScope: {
    config: { serverUrl: "https://open.example.test", authMode: "multi-user" }, userId: boundary.userId,
  } } as Parameters<typeof serverChatMirrorOwnerKey>[0]);
  const historyId = await linkServerChatMirror({ chatId: "verified-chat", title: "Cited answer", ownerKey,
    scope: { type: "workspace", workspaceId: TARGET } });
  await reconcileServerChatMirror({ historyId, chatId: "verified-chat", ownerKey,
    messages, localMessages: messages });
  const save = useWorkspaceStore.getState().saveWorkspaceChatSession;
  save(TARGET, { messages, history: [], historyId, serverChatId: "verified-chat" },
    { scopeKey: boundary.scopeKey, isCurrent: () => !boundary.controller.signal.aborted });
  await flushWorkspacePersistence();
  await useWorkspaceStore.persist.rehydrate();
  // The original producer predates the independent Chat hint.
  const savedHint = readSavedResearchWorkspaceChatReference(localStorage, TARGET, boundary.scopeKey);
  expect(savedHint.raw).not.toBeNull();
  localStorage.removeItem(savedHint.key);
  boundary.request.mockImplementation((request: { path: string }) =>
    request.path.startsWith("/api/v1/chats/verified-chat/messages")
      ? Promise.resolve({ messages: serverMessages, total: 2 })
      : request.path.startsWith("/api/v1/chats/verified-chat?")
        ? Promise.resolve({ id: "verified-chat", scope_type: "workspace", workspace_id: TARGET, deleted: false })
        : reply(request));
  return { historyId, messages, save, serverMessages };
};

it.each(["matching", "missing", "changed"])("preserves saved citation checks through canonical reload with %s report metadata", async condition => {
  const text = "The chapter proposes abolishing the agency [1, PDF p. 872; printed p. 839].";
  const verification: ClaimVerification = { version: 1, text_sha256: claimTextHash(text), verdict: "unverified", provider: "openai", model: "saved-model",
    coverage: { total: 1, evaluated: 0, supported: 0, uncovered: 1, complete: false },
    findings: [{ id: "claim-1", text, start: 0, end: text.length, evidence_ids: ["1", "PDF p. 872; printed p. 839"], status: "not_checked", reason: "citation_not_resolved" }],
    evidence: { "1": { text_sha256: "a".repeat(64), source_id: "source-A", media_id: 42, start_char: 10, end_char: 34 } },
    limits: { max_units: 256, max_text_chars: 100000, max_evidence_chars: 16000, concurrency: 4, timeout_seconds: 120 }, context: { workspace_id: TARGET } };
  const { serverMessages } = await prepareOwnedMirror(false, true, false, verification);
  const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  const rows = structuredClone([...mirror.messages]);
  if (condition !== "matching") {
    const metadata = (serverMessages[1] as unknown as { metadata_extra: Record<string, unknown> }).metadata_extra;
    if (condition === "missing") delete metadata.claim_verification;
    else metadata.claim_verification = { ...verification, context: { changed: true } };
  }
  mirror.transactions = [];
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  if (condition === "matching") await screen.findByTestId("opened-sources");
  else {
    await screen.findByRole("alert");
    expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  }
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(session);
  expect(session?.messages[1].metadataExtra?.claim_verification).toEqual(verification);
  expect([...mirror.messages]).toEqual(rows);
  expect(mirror.transactions.every(mode => mode === "r")).toBe(true);
});

it("opens the producer's acknowledged Workspace mirror after cold persistence without changing its session or rows", async () => {
  const { historyId } = await prepareOwnedMirror();
  const before = structuredClone([...mirror.messages]);
  expect([...mirror.searchTokens.values()]).toEqual([
    { token: "saved", history_id: historyId },
    { token: "question", history_id: historyId },
    { token: "cited", history_id: historyId },
    { token: "answer", history_id: historyId },
  ]);
  const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  mirror.transactions = [];
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(session);
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.historyId).toBe(historyId);
  expect([...mirror.messages]).toEqual(before);
  expect(mirror.transactions.length).toBeGreaterThanOrEqual(2);
  expect(mirror.transactions.every(mode => mode === "r")).toBe(true);
});

const prepareEmptyCachedMirror = async (serverChatId: string | null = null) => {
  const prepared = await prepareOwnedMirror(false, true);
  prepared.save(TARGET, useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!,
    { scopeKey: boundary.scopeKey, isCurrent: () => true });
  const empty = { messages: [], history: [], historyId: prepared.historyId, serverChatId };
  prepared.save(TARGET, empty);
  return { ...prepared, empty };
};

it.each([null, "verified-chat"])("recovers an empty cache only from its saved reference and exact owned mirror (cached chat %s)", async serverChatId => {
  const { historyId, messages } = await prepareEmptyCachedMirror(serverChatId);
  const rows = structuredClone([...mirror.messages]);
  mirror.transactions = [];
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  const recovered = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
  expect(recovered).toMatchObject({ historyId, serverChatId: "verified-chat",
    messages: [{ id: "local-user", serverMessageId: "server-user", message: "Saved question" },
      { id: "local-answer", serverMessageId: "server-answer", message: "Saved cited answer" }],
    history: [{ role: "user", content: "Saved question" }, { role: "assistant", content: "Saved cited answer" }] });
  expect(recovered.messages[1].sources).toEqual(messages[1].sources);
  expect([...mirror.messages]).toEqual(rows);
  expect(mirror.transactions.length).toBeGreaterThanOrEqual(2);
  expect(mirror.transactions.every(mode => mode === "r")).toBe(true);
  expect(boundary.request.mock.calls.some(([request]) => request.path.startsWith("/api/v1/chats/?"))).toBe(false);
});

it.each([false, true])("requires all canonical pages before recovering an empty cache (second page fails %s)", async failSecondPage => {
  const { historyId, messages, serverMessages, empty } = await prepareEmptyCachedMirror();
  const additional = Array.from({ length: 199 }, (_, index) => ({
    id: `server-page-${index}`, role: "assistant" as const, content: `Recorded reply ${index}`,
    parent_message_id: index ? `server-page-${index - 1}` : "server-answer", version: 1,
    created_at: new Date(Date.parse("2026-11-01T00:00:00Z") + index * 1000).toISOString(),
  }));
  const allServerMessages = [...serverMessages, ...additional];
  const allMessages = [...messages, ...mapServerChatMessagesToPlaygroundMessages({
    serverMessages: additional, assistantName: "AI", characterId: null,
  }).map((row, index) => ({ ...row, id: `local-page-${index}` }))];
  const { reconcileServerChatMirror } = await import("@/db/dexie/server-chat-mirror");
  await reconcileServerChatMirror({ historyId, chatId: "verified-chat",
    ownerKey: String(mirror.histories.get(historyId)!.server_scope_key),
    messages: allMessages, localMessages: allMessages });
  const rows = structuredClone([...mirror.messages]);
  const request = boundary.request.getMockImplementation()!;
  const offsets: number[] = [];
  boundary.request.mockImplementation(args => {
    if (!args.path.startsWith("/api/v1/chats/verified-chat/messages")) return request(args);
    const offset = Number(new URL(args.path, "https://test").searchParams.get("offset"));
    offsets.push(offset);
    if (offset && failSecondPage) return Promise.reject(new Error("Second page unavailable"));
    return Promise.resolve({ messages: allServerMessages.slice(offset, offset + 200), total: 201 });
  });
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  if (failSecondPage) {
    await screen.findByRole("alert");
    expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(empty);
  } else {
    await screen.findByTestId("opened-sources");
    expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.messages).toHaveLength(201);
  }
  expect(offsets).toEqual([0, 200]);
  expect([...mirror.messages]).toEqual(rows);
});

it.each([
  "conflicting-chat", "missing-reference", "cleared-reference", "different-reference", "foreign-owner", "wrong-workspace",
  "pending-settings", "pending-turn", "files", "hidden-history", "canonical-content", "canonical-citation", "incomplete-page",
  "mirror-race", "header-race", "cache-race", "hint-race", "account-race",
])("keeps an empty cache with %s untouched", async kind => {
  const { historyId, empty, save, serverMessages } = await prepareEmptyCachedMirror();
  const hint = readSavedResearchWorkspaceChatReference(localStorage, TARGET, boundary.scopeKey);
  const header = mirror.histories.get(historyId)!;
  if (kind === "conflicting-chat") save(TARGET, { ...empty, serverChatId: "another-chat" });
  if (kind === "missing-reference") localStorage.removeItem(hint.key);
  if (kind === "cleared-reference") localStorage.setItem(hint.key, JSON.stringify({ referenceId: TARGET, serverChatId: null }));
  if (kind === "different-reference") localStorage.setItem(hint.key, JSON.stringify({ referenceId: "another-reference", serverChatId: "verified-chat" }));
  if (kind === "foreign-owner") header.server_scope_key = "another-owner";
  if (kind === "wrong-workspace") header.server_workspace_id = PREVIOUS;
  if (kind === "pending-settings") header.local_settings_guard = { revision: "r", pending: ["held-write"] };
  if (kind === "pending-turn") mirror.selections.set("pending", { conversation_id: historyId, pending_turns: { turn: { state: "unknown" } } });
  if (kind === "files") mirror.files.set(historyId, { sessionId: historyId, files: [{ id: "draft-file" }], retrievalEnabled: true });
  if (kind === "hidden-history") save(TARGET, { ...empty, history: [{ role: "system", content: "Keep hidden context" }] });
  if (kind === "canonical-content") serverMessages[1].content = "A changed canonical answer";
  if (kind === "canonical-citation") Object.assign(serverMessages[1], { metadata_extra: { workspace_rag_sources_v1: {
    origin: "knowledge_qa", sources: [{ originalId: 99, mediaId: 99, title: "Different source", excerpt: "Other evidence", type: "text", sourceType: "file" }],
  } } });
  let preserved = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  const request = boundary.request.getMockImplementation()!;
  boundary.request.mockImplementation(args => {
    if (args.path.startsWith("/api/v1/chats/verified-chat/messages")) {
      if (kind === "incomplete-page") return Promise.resolve({ messages: serverMessages.slice(0, 1), total: 2 });
      if (kind === "mirror-race") mirror.messages.get("local-answer")!.content = "Keep concurrent mirror edit";
      if (kind === "header-race") header.title = "Keep changed title";
      if (kind === "cache-race") {
        save(TARGET, { ...empty, history: [{ role: "system", content: "New hidden context" }] });
        preserved = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
      }
      if (kind === "hint-race") localStorage.setItem(hint.key, JSON.stringify({ referenceId: TARGET, serverChatId: null }));
      if (kind === "account-race") boundary.controller.abort();
    }
    return request(args);
  });
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByRole("alert");
  expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(preserved);
});

it("recovers an empty global alias only through the unique owned workspace mirror and exact canonical messages", async () => {
  const { historyId, save } = await prepareOwnedMirror(false, true);
  const current = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
  mirror.histories.set("wrong-global", { ...mirror.histories.get(historyId), id: "wrong-global", server_scope_type: "global", server_workspace_id: undefined });
  save(TARGET, { ...current, historyId: "wrong-global" }, { scopeKey: boundary.scopeKey, isCurrent: () => true });
  const rows = structuredClone([...mirror.messages]);
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual({ ...current, historyId });
  expect([...mirror.messages]).toEqual(rows);
  expect(mirror.histories.has("wrong-global")).toBe(true);
});

it.each(["foreign-owner", "nonempty-alias", "multiple-mirrors", "changed-source"])("keeps unsafe global alias recovery %s untouched", async kind => {
  const { historyId, save } = await prepareOwnedMirror();
  const current = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
  const header = mirror.histories.get(historyId)!;
  mirror.histories.set("wrong-global", { ...header, id: "wrong-global", server_scope_type: "global", server_workspace_id: undefined, ...(kind === "foreign-owner" ? { server_scope_key: "other" } : {}) });
  if (kind === "nonempty-alias") mirror.messages.set("local-work", { id: "local-work", history_id: "wrong-global", role: "user", content: "Keep me" });
  if (kind === "multiple-mirrors") mirror.histories.set("another-workspace-mirror", { ...header, id: "another-workspace-mirror" });
  if (kind === "changed-source") mirror.messages.get("local-answer")!.content = "A local edited answer";
  const preserved = { ...current, historyId: "wrong-global" };
  save(TARGET, preserved, { scopeKey: boundary.scopeKey, isCurrent: () => true });
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByRole("alert");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(preserved);
});

it.each([
  "foreign-owner", "wrong-workspace", "legacy-namespace", "missing-header", "pending-settings",
  "edited-row", "extra-row", "hidden-context", "compare", "pending-turn", "pending-confirmation", "files",
  "parent", "ambiguous-parent", "unknown-parent", "mirror-race", "header-race", "cache-race", "account-race",
])("keeps an acknowledged mirror with %s unverified work intact", async kind => {
  const { historyId, save } = await prepareOwnedMirror();
  const header = mirror.histories.get(historyId)!;
  if (kind === "foreign-owner") header.server_scope_key = "bob";
  if (kind === "wrong-workspace") header.server_workspace_id = PREVIOUS;
  if (kind === "legacy-namespace") delete header.server_scope_type;
  if (kind === "missing-header") mirror.histories.delete(historyId);
  if (kind === "pending-settings") header.local_settings_guard = { revision: "r", pending: ["uncertain-write"] };
  const row = mirror.messages.get("local-answer")!;
  if (kind === "edited-row") row.content = "Keep edited row";
  if (kind === "extra-row") mirror.messages.set("extra", { ...row, id: "extra", serverMessageId: "extra" });
  if (kind === "hidden-context") row.history_admission = { retain: "unknown context" };
  if (kind === "compare") mirror.compare.set(historyId, { history_id: historyId, compareMode: true });
  if (kind === "pending-turn") mirror.selections.set("pending", { conversation_id: historyId, pending_turns: { run: { state: "unknown" } } });
  if (kind === "pending-confirmation") mirror.selections.set("pending", { conversation_id: historyId, pending_confirmation: { keep: true } });
  if (kind === "files") mirror.files.set(historyId, { sessionId: historyId, files: [{ id: "private-file" }], retrievalEnabled: true });
  let preserved = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
  if (kind === "parent" || kind === "unknown-parent" || kind === "ambiguous-parent") {
    const messages = structuredClone(preserved.messages);
    if (kind === "ambiguous-parent") messages[0].id = "server-answer";
    messages[1].parentMessageId = kind === "parent" ? "server-answer" : kind === "unknown-parent" ? "missing" : "server-answer";
    save(TARGET, { ...preserved, messages });
    preserved = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
  }
  if (kind.endsWith("-race")) {
    const request = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation((args: { path: string }) => {
      if (args.path.startsWith("/api/v1/chats/verified-chat/messages")) {
        if (kind === "mirror-race") row.content = "Keep concurrent mirror edit";
        if (kind === "header-race") header.title = "Keep newer title";
        if (kind === "account-race") boundary.controller.abort();
        if (kind === "cache-race") {
          save(TARGET, { ...preserved, messages: preserved.messages.map((m, i) => i ? { ...m, message: "Keep newer edit" } : m) });
          preserved = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
        }
      }
      return request(args);
    });
  }
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByRole("alert");
  expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(preserved);
  if (kind === "edited-row") expect(mirror.messages.get("local-answer")!.content).toBe("Keep edited row");
});


it("retains the verified two-message mirror's legacy linear parent without inventing a canonical parent", async () => {
  await prepareOwnedMirror(true);
  const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(session);
  expect(boundary.request.mock.calls.every(([row]) => !row.method || row.method === "GET")).toBe(true);
});


const prepareMissingAssistantAcknowledgment = async (duplicate = false) => {
  const { historyId, messages: first, save, serverMessages } = await prepareOwnedMirror(false, true);
  serverMessages.push(
    { id: "server-user-2", role: "user", content: "Follow-up question", parent_message_id: null,
      created_at: "2026-10-31T00:00:02Z", version: 1 },
    { id: "server-answer-2", role: "assistant", sender: "assistant", content: "Follow-up answer", parent_message_id: "server-user-2",
      created_at: "2026-10-31T00:00:03Z", version: 1 },
  );
  const canonical = mapServerChatMessagesToPlaygroundMessages({ serverMessages, assistantName: "AI", characterId: null });
  const messages = [...first, ...canonical.slice(2).map((row, index) => ({ ...row,
    id: index ? "local-answer-2" : "local-user-2", parentMessageId: index ? "local-user-2" : null,
  }))];
  const { reconcileServerChatMirror } = await import("@/db/dexie/server-chat-mirror");
  await reconcileServerChatMirror({ historyId, chatId: "verified-chat",
    ownerKey: String(mirror.histories.get(historyId)!.server_scope_key), messages, localMessages: messages });
  const cached: Message[] = messages.map(row => row.id === "local-answer-2" ? { ...row, serverMessageId: undefined } : row);
  if (duplicate) cached.splice(2, 0, canonical[3]);
  const { deriveHistoryFromMessages } = await import("@/store/workspace");
  save(TARGET, { messages: cached, history: deriveHistoryFromMessages(cached), historyId, serverChatId: "verified-chat" });
  const request = boundary.request.getMockImplementation()!;
  boundary.request.mockImplementation(args => args.path.startsWith("/api/v1/chats/verified-chat/messages")
    ? Promise.resolve({ messages: serverMessages, total: serverMessages.length }) : request(args));
  return { historyId, messages, cached, serverMessages };
};

const prepareInterruptedMirrorSave = async () => {
  const prepared = await prepareMissingAssistantAcknowledgment(true);
  const { messages, serverMessages } = prepared;
  // The server accepted the turn before the view retired, but the owned mirror
  // still contains only the preceding turn. Hydration retained the optimistic
  // answer and added its canonical copy around the acknowledged local user.
  mirror.messages.delete("local-user-2");
  mirror.messages.delete("local-answer-2");
  Object.assign(serverMessages[3], { metadata_extra: messages[1].metadataExtra });
  Object.assign(messages[3], { metadataExtra: messages[1].metadataExtra, sources: messages[1].sources });
  const canonical = mapServerChatMessagesToPlaygroundMessages({ serverMessages, assistantName: "AI", characterId: null });
  // Match the captured producer's sparse optimistic shape, including absent
  // server receipt/presentation defaults rather than a full canonical clone.
  for (const key of ["role", "serverMessageVersion", "images", "pinned", "speakerCharacterId", "moodConfidence", "moodTopic",
    "visualActorKind", "visualActorId", "visualPackId", "visualPackVersionId", "visualExpressionKey", "visualAssetId",
    "visualAssetUrl", "visualPreviewUrl", "visualFallbackReason", "visualIsAnimated"] as const) delete messages[3][key];
  delete messages[2].role;
  const cached = [...messages.slice(0, 2), { ...messages[3], serverMessageId: undefined }, messages[2], canonical[3]];
  const { deriveHistoryFromMessages } = await import("@/store/workspace");
  useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, {
    messages: cached, history: deriveHistoryFromMessages(cached), historyId: prepared.historyId, serverChatId: "verified-chat",
  });
  return prepared;
};

it.each([false, true])("recovers an interrupted mirror save through a unique acknowledged parent after cold reopen %s", async cold => {
  const { historyId, messages } = await prepareInterruptedMirrorSave();
  const rows = structuredClone([...mirror.messages]);
  if (cold) {
    await flushWorkspacePersistence();
    await useWorkspaceStore.persist.rehydrate();
  }
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  const restored = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
  const identities = new Map(messages.map(row => [row.id, row.serverMessageId]));
  expect(restored.messages).toEqual(messages.map(row => ({ ...row,
    parentMessageId: identities.get(row.parentMessageId!) || row.parentMessageId })));
  expect(restored.history).toEqual(messages.map(row => ({ role: row.isBot ? "assistant" : "user", content: row.message })));
  expect(restored.historyId).toBe(historyId);
  expect([...mirror.messages]).toEqual(rows);
  expect(boundary.request.mock.calls.every(([row]) => !row.method || row.method === "GET")).toBe(true);
});

it.each([
  "edited-answer", "edited-duplicate", "changed-citation", "changed-metadata", "missing-answer", "missing-citation", "missing-metadata",
  "duplicate-citation", "duplicate-metadata", "unacknowledged-parent", "unknown-parent",
  "parent-metadata", "parent-images", "assistant-images", "prefix-metadata",
  "parent-ancestor-link", "duplicate-parent-link",
  "aliased-parent-children",
  "visual-projection", "mood-projection", "system-role", "changed-role", "local-only-context",
  "future-null", "future-false", "future-zero", "future-empty-string", "future-empty-array", "future-empty-object", "future-content",
  "missing-duplicate", "unacknowledged-duplicate", "second-local-child", "second-canonical-child",
  "divergent-prefix", "missing-prefix-ack", "empty-prefix", "non-prefix", "cache-race", "account-race",
])("preserves interrupted local work when parent proof cannot establish %s", async kind => {
  const { serverMessages } = await prepareInterruptedMirrorSave();
  const session = structuredClone(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!);
  const orphan = session.messages[2];
  if (kind === "edited-answer") orphan.message = "Keep edited answer";
  if (kind === "edited-duplicate") session.messages[4].message = "Keep edited duplicate";
  if (kind === "changed-citation") orphan.sources![0].pageContent = "Keep changed evidence";
  if (kind === "changed-metadata") orphan.metadataExtra = { ...orphan.metadataExtra, local_context: "Keep private context" };
  if (kind === "missing-answer") delete orphan.message;
  if (kind === "missing-citation") delete orphan.sources;
  if (kind === "missing-metadata") delete orphan.metadataExtra;
  if (kind === "duplicate-citation") delete session.messages[4].sources;
  if (kind === "duplicate-metadata") delete session.messages[4].metadataExtra;
  if (kind === "parent-metadata") {
    Object.assign(serverMessages[2], { metadata_extra: { local_context: "Saved parent context" } });
    delete session.messages[3].metadataExtra;
  }
  if (kind === "parent-images") {
    Object.assign(serverMessages[2], { images: ["data:image/png;base64,AAAA"] });
    delete session.messages[3].images;
  }
  if (kind === "assistant-images") {
    Object.assign(serverMessages[3], { images: ["data:image/png;base64,AAAA"] });
    delete orphan.images;
    delete session.messages[4].images;
  }
  if (kind === "prefix-metadata") delete mirror.messages.get("local-answer")!.metadataExtra;
  if (kind === "parent-ancestor-link") {
    serverMessages[2].parent_message_id = "server-answer";
    delete session.messages[3].parentMessageId;
  }
  if (kind === "duplicate-parent-link") delete session.messages[4].parentMessageId;
  if (kind === "visual-projection" || kind === "mood-projection") {
    const field = kind === "visual-projection" ? "visualActorId" : "moodConfidence";
    const metadata = { ...orphan.metadataExtra, ...(kind === "visual-projection"
      ? { visual_actor_id: "saved-actor" } : { mood_confidence: 0.75 }) };
    Object.assign(serverMessages[3], { metadata_extra: metadata });
    orphan.metadataExtra = metadata;
    session.messages[4].metadataExtra = metadata;
    delete orphan[field];
    delete session.messages[4][field];
  }
  if (kind === "system-role") {
    serverMessages.push({ ...serverMessages[2], id: "server-system", role: "system", content: "Saved system instruction" });
    session.messages.push({ ...session.messages[3], id: "server-system", serverMessageId: "server-system",
      message: "Saved system instruction", role: undefined });
  }
  if (kind === "changed-role") orphan.role = "user";
  if (kind === "local-only-context") Object.assign(orphan, { futurePayload: "Keep local context" });
  if (kind.startsWith("future-")) {
    const value = ({ "future-null": null, "future-false": false, "future-zero": 0, "future-empty-string": "",
      "future-empty-array": [], "future-empty-object": {}, "future-content": { saved: "context" } })[kind];
    // A future mapper projection must not become silently discardable just
    // because this recovery implementation predates that new canonical key.
    const mapper = await import("@/hooks/chat/useServerChatLoader");
    const original = mapper.mapServerChatMessagesToPlaygroundMessages;
    vi.spyOn(mapper, "mapServerChatMessagesToPlaygroundMessages").mockImplementation(args => original(args)
      .map(row => row.serverMessageId === "server-answer-2" ? { ...row, futurePayload: value } : row));
  }
  if (kind === "aliased-parent-children") session.messages.push(
    { ...session.messages[3], id: "another-local-user" },
    { ...orphan, id: "another-local-answer", parentMessageId: "another-local-user" },
  );
  if (kind === "unacknowledged-parent") session.messages[3].serverMessageId = undefined;
  if (kind === "unknown-parent") orphan.parentMessageId = "another-local-user";
  if (kind === "missing-duplicate") session.messages.pop();
  if (kind === "unacknowledged-duplicate") session.messages[4].serverMessageId = undefined;
  if (kind === "second-local-child") session.messages.push({ ...orphan, id: "another-local-answer" });
  if (kind === "second-canonical-child") {
    serverMessages.push({ ...serverMessages[3], id: "another-server-answer" });
    session.messages.push({ ...session.messages[4], id: "another-server-answer", serverMessageId: "another-server-answer" });
  }
  if (kind === "divergent-prefix") mirror.messages.get("local-answer")!.content = "Keep changed mirror";
  if (kind === "missing-prefix-ack") delete mirror.messages.get("local-answer")!.serverMessageId;
  if (kind === "empty-prefix") mirror.messages.clear();
  if (kind === "non-prefix") mirror.messages.delete("local-user");
  const { deriveHistoryFromMessages } = await import("@/store/workspace");
  session.history = deriveHistoryFromMessages(session.messages);
  useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, session);
  let before = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  const rows = structuredClone([...mirror.messages]);
  const request = boundary.request.getMockImplementation()!;
  boundary.request.mockImplementation(args => {
    if (args.path.startsWith("/api/v1/chats/verified-chat/messages")) {
      if (kind === "account-race") boundary.controller.abort();
      if (kind === "cache-race") {
        useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, { ...session,
          messages: session.messages.map(row => row === orphan ? { ...row, message: "Keep newer edit" } : row) });
        before = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
      }
    }
    return request(args);
  });
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByRole("alert");
  expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(before);
  expect([...mirror.messages]).toEqual(rows);
});

it("discovers the sole owned workspace chat in a fresh browser without a local hint", async () => {
  prepare(false);
  boundary.request.mockImplementation(args => args.path.startsWith("/api/v1/chats/?")
    ? Promise.resolve({ chats: [{ id: "imported-chat", scope_type: "workspace", workspace_id: TARGET }], total: 1, has_more: false })
    : args.path.startsWith("/api/v1/chats/imported-chat?")
      ? Promise.resolve({ id: "imported-chat", scope_type: "workspace", workspace_id: TARGET }) : reply(args));
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.serverChatId).toBe("imported-chat");
  const discovery = boundary.request.mock.calls.find(([args]) => args.path.startsWith("/api/v1/chats/?"))![0];
  expect(new URL(discovery.path, "https://test").searchParams.get("workspace_id")).toBe(TARGET);
});

it.each(["foreign-scope", "multiple", "unknown-total", "more-pages", "changed-account"])("does not select a chat when discovery is %s", async kind => {
  prepare(false);
  boundary.request.mockImplementation(async args => {
    if (!args.path.startsWith("/api/v1/chats/?")) return reply(args);
    if (kind === "changed-account") boundary.controller.abort();
    return { chats: [{ id: "imported-chat", scope_type: kind === "foreign-scope" ? "global" : "workspace", workspace_id: TARGET }],
      total: kind === "unknown-total" ? undefined : kind === "multiple" ? 2 : 1,
      pagination: { has_more: kind === "more-pages" } };
  });
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  if (["foreign-scope", "changed-account"].includes(kind)) await screen.findByRole("alert");
  else await screen.findByTestId("opened-sources");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)?.serverChatId).not.toBe("imported-chat");
});

it.each(["none", "canonical-id", "same-local-id"])("recovers the exact scoped mirror acknowledgment after a second turn (duplicate %s)", async duplicate => {
  const { historyId, messages } = await prepareMissingAssistantAcknowledgment(duplicate !== "none");
  if (duplicate === "same-local-id") {
    const session = structuredClone(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!);
    session.messages[2].id = "local-answer-2";
    useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, session);
  }
  const rows = structuredClone([...mirror.messages]);
  await flushWorkspacePersistence();
  await useWorkspaceStore.persist.rehydrate();
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  const restored = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
  const identities = new Map(messages.map(row => [row.id, row.serverMessageId]));
  expect(restored.messages).toEqual(messages.map(row => ({ ...row,
    parentMessageId: identities.get(row.parentMessageId!) || row.parentMessageId })));
  expect(restored.history).toEqual(messages.map(row => ({ role: row.isBot ? "assistant" : "user", content: row.message })));
  expect(restored.historyId).toBe(historyId);
  expect([...mirror.messages]).toEqual(rows);
  expect(boundary.request.mock.calls.every(([row]) => !row.method || row.method === "GET")).toBe(true);
});

it("resolves a child's parent before dropping a verified duplicate's local alias", async () => {
  const { serverMessages } = await prepareMissingAssistantAcknowledgment();
  serverMessages[2].parent_message_id = "server-answer";
  mirror.messages.get("local-user-2")!.parent_message_id = "server-answer";
  const session = structuredClone(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!);
  session.messages[2].parentMessageId = "duplicate-answer-alias";
  session.messages.splice(2, 0, { ...session.messages[1], id: "duplicate-answer-alias" });
  const { deriveHistoryFromMessages } = await import("@/store/workspace");
  session.history = deriveHistoryFromMessages(session.messages);
  useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, session);
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  const restored = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
  expect(restored.messages).toHaveLength(4);
  expect(restored.messages[2].parentMessageId).toBe("server-answer");
  expect(restored.messages.some(row => row.id === "duplicate-answer-alias")).toBe(false);
});

it.each(["edited-answer", "edited-duplicate", "changed-parent", "unknown-local-id", "conflicting-ack", "missing-mirror-ack", "hidden-history"])(
  "keeps cached work when acknowledgment recovery cannot prove %s", async kind => {
    await prepareMissingAssistantAcknowledgment(true);
    const session = structuredClone(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!);
    const answer = session.messages.find(row => row.id === "local-answer-2")!;
    if (kind === "edited-answer") answer.message = "Keep my edit";
    if (kind === "edited-duplicate") session.messages[2].message = "Keep duplicate edit";
    if (kind === "changed-parent") answer.parentMessageId = "local-user";
    if (kind === "unknown-local-id") answer.id = "unverified-local";
    if (kind === "conflicting-ack") answer.serverMessageId = "other-server";
    if (kind === "missing-mirror-ack") delete mirror.messages.get("local-answer-2")!.serverMessageId;
    if (kind === "hidden-history") session.history.push({ role: "system", content: "Keep private instructions" });
    useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, session);
    const before = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    await screen.findByRole("alert");
    expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
    expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(before);
  });

it("verifies the producer's citation projection while retaining its exact display metadata", async () => {
  await prepareOwnedMirror(false, true);
  const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(session);
});

it.each(["legacy-version", "legacy-explicit-parent", "legacy-mirror-parent", "citation-media", "citation-excerpt"])(
  "preserves local work when %s prevents legacy/projection proof", async kind => {
    await prepareOwnedMirror(kind.startsWith("legacy"), kind.startsWith("citation"));
    const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)!;
    if (kind === "legacy-mirror-parent") mirror.messages.get("local-answer")!.parent_message_id = "local-answer";
    if (kind.startsWith("citation")) {
      const messages = structuredClone(session.messages);
      const sources = messages[1].sources!;
      if (kind === "citation-media") sources[0].metadata.media_id = "43";
      else sources[0].pageContent = "Keep changed excerpt.";
      useWorkspaceStore.getState().saveWorkspaceChatSession(TARGET, { ...session, messages });
    }
    const preserved = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
    const request = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation(async (args: { path: string }) => {
      const result = await request(args);
      if (args.path.startsWith("/api/v1/chats/verified-chat/messages") && kind === "legacy-version")
        return { ...result, messages: result.messages.map((row: Record<string, unknown>) => ({ ...row, version: 2 })) };
      if (args.path.startsWith("/api/v1/chats/verified-chat/messages") && kind === "legacy-explicit-parent")
        return { ...result, messages: result.messages.map((row: Record<string, unknown>, index: number) =>
          index ? { ...row, parent_message_id: "server-answer" } : row) };
      return result;
    });
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    await screen.findByRole("alert");
    expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
    expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(preserved);
  });


it("keeps the strict proof for a canonical null-parent mirror and cache", async () => {
  await prepareOwnedMirror(true, false, true);
  const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByTestId("opened-sources");
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(session);
});
it("refuses mixed null and legacy linear local graphs", async () => {
  await prepareOwnedMirror(true);
  mirror.messages.get("local-answer")!.parent_message_id = null;
  const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
  await mount("/research-workspace?source_workspace_id=" + TARGET);
  await screen.findByRole("alert");
  expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
  expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(session);
});


it.each(["blank-image", "empty-documents", "both"])(
  "opens an exact mirror written by the real local saver with %s placeholders", async kind => {
    const { historyId } = await prepareOwnedMirror();
    const { saveMessage } = await import("@/db/dexie/helpers");
    mirror.messages.delete("local-user");
    await saveMessage({
      id: "local-user", history_id: historyId, name: "You", role: "user", content: "Saved question",
      images: kind === "empty-documents" ? [] : [""],
      documents: kind === "blank-image" ? undefined : [],
      parent_message_id: null, serverMessageId: "server-user", createdAt: 17,
    });
    const raw = structuredClone([...mirror.messages]);
    const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    await screen.findByTestId("opened-sources");
    expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(session);
    expect([...mirror.messages]).toEqual(raw);
  });

it.each(["image", "documents", "malformed-image"])(
  "retains a real %s attachment absent from the canonical transcript", async kind => {
    const { historyId } = await prepareOwnedMirror();
    const { saveMessage } = await import("@/db/dexie/helpers");
    mirror.messages.delete("local-user");
    await saveMessage({
      id: "local-user", history_id: historyId, name: "You", role: "user", content: "Saved question",
      images: kind === "image" ? ["data:image/png;base64,aGVsbG8="] : [""],
      documents: kind === "documents" ? [{ type: "file", filename: "keep.txt" }] : [],
      parent_message_id: null, serverMessageId: "server-user", createdAt: 17,
    });
    if (kind === "malformed-image") mirror.messages.get("local-user")!.images = [null];
    const raw = structuredClone([...mirror.messages]);
    const session = useWorkspaceStore.getState().getWorkspaceChatSession(TARGET);
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    await screen.findByRole("alert");
    expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
    expect(useWorkspaceStore.getState().getWorkspaceChatSession(TARGET)).toEqual(session);
    expect([...mirror.messages]).toEqual(raw);
  });

it.each([false, true])(
  "waits for persisted hydration before opening a requested workspace with local target draft=%s",
  async (dirtyTarget) => {
    useWorkspaceStore.setState({ workspaceId: "", storeHydrated: false });
    await mount("/research-workspace?source_workspace_id=" + TARGET);
    expect(boundary.request).not.toHaveBeenCalled();
    expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();

    await act(async () => {
      useWorkspaceStore
        .getState()
        .restoreServerWorkspace(
          snapshot(
            dirtyTarget ? TARGET : PREVIOUS,
            dirtyTarget ? "Alpha" : "Beta",
          ),
        );
      useWorkspaceStore.getState().setCurrentNote({
        title: "Hydrated draft",
        content: "Keep the persisted local draft",
        keywords: [],
        isDirty: true,
      });
      useWorkspaceStore.setState({ storeHydrated: true });
    });

    if (dirtyTarget) {
      expect(await screen.findByRole("alert")).toHaveTextContent(
        "Your local draft or saved Chat has been kept.",
      );
      expect(useWorkspaceStore.getState().currentNote.content).toBe(
        "Keep the persisted local draft",
      );
      expect(screen.queryByTestId("opened-sources")).not.toBeInTheDocument();
    } else {
      expect(await screen.findByTestId("opened-sources")).toHaveTextContent(
        "source-A",
      );
      expect(
        useWorkspaceStore.getState().workspaceSnapshots[PREVIOUS].currentNote
          .content,
      ).toBe("Keep the persisted local draft");
    }
  },
);
