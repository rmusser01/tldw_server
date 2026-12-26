import { materializeWorkspaceOutputs } from "@/services/workspace-artifact-catalog";
import { bindWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec";
import { createElement } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const boundary = vi.hoisted(() => ({
  request: vi.fn(),
  captures: [] as unknown[],
  captureRead: vi.fn(),
  controller: new AbortController(),
  release: vi.fn(),
  scopeKey: "original-alice",
  userId: "alice" as string | null,
  captureOwner: "original-alice",
  config: { serverUrl: "https://original.test", authMode: "multi-user" as "single-user" | "multi-user" },
}));
vi.mock("@/utils/research-workspace-prefill", async (original) => ({
  ...(await original<typeof import("@/utils/research-workspace-prefill")>()),
  readResearchWebCaptures: boundary.captureRead,
}));
vi.mock("@/services/background-proxy", () => ({ bgRequest: boundary.request }));
vi.mock("@/services/service-prompts", () => ({
  resolveServicePromptScope: async () => ({
    config: boundary.config,
    userId: boundary.userId,
    scopeKey: boundary.scopeKey,
  }),
  loadServicePromptSnapshot: async () => ({
    scopeKey: boundary.scopeKey,
    requestScope: {
      config: boundary.config,
      userId: boundary.userId,
    },
    scopeSignal: boundary.controller.signal,
    scopeInvalidatedSignal: boundary.controller.signal,
    release: boundary.release,
  }),
}));

import { buildChatSurfaceScopeKeyFromConfig } from "@/services/chat-surface-scope";
import {
  buildResearchWorkspaceMigrationTombstone,
  buildResearchWorkspaceMigrationTombstoneKey,
} from "@/store/workspace-migration";
import { flushWorkspacePersistence, useWorkspaceStore } from "@/store/workspace";
import { retainKnowledgeNoteProvenance } from "@/utils/knowledge-note-provenance";
import {
  readMigratedResearchWorkspaceId,
  restoreMigratedResearchWorkspace,
} from "../workspace-server-restore";
import {
  restoreMigratedResearchWorkspace as restoreReenteredWorkspace,
} from "@/services/workspace-server-restore";
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error";
import { persistWorkspaceArtifact, hasCanonicalArtifactWorkspace } from "@/services/workspace-artifact-persistence";
import { loadServicePromptSnapshot } from "@/services/service-prompts";
import { tldwRequest } from "@/services/tldw/request-core";

const receiptKey = "tldw:research-workspace:migration:tombstone:original";
const context = () => ({
  workspace_id: "original",
  workspace: {
    id: "original",
    name: "Saved Research",
    created_at: "2026-10-01T00:00:00Z",
    version: 1,
    deleted: false,
    archived: false,
    workspace_profile: "research",
    study_materials_policy: "workspace",
    banner_title: "Research",
    banner_subtitle: "Two sources",
  },
  sources: {
    items: [
      {
        id: "source-1",
        workspace_id: "original",
        media_id: 7,
        title: "Larch",
        source_type: "text",
        selected: true,
        added_at: "2026-10-01T00:00:00Z",
        state: "queryable",
        readiness: { fts_ready: true },
      },
    ],
  },
  partial_errors: [] as Array<{ scope: string; code: string; message: string }>,
});
const restore = (apply?: Parameters<typeof restoreMigratedResearchWorkspace>[0]["apply"]) => {
  const origin = useWorkspaceStore.getState().workspaceId;
  return restoreMigratedResearchWorkspace({
    signal: new AbortController().signal,
    apply: apply ?? ((workspace, scopeKey) => useWorkspaceStore.getState().installServerWorkspace(
      workspace, { scopeKey, expectedWorkspaceId: origin },
    )),
  });
};
const reenter = (apply = useWorkspaceStore.getState().restoreServerWorkspace) =>
  restoreReenteredWorkspace({ signal: new AbortController().signal, apply });

beforeEach(() => {
  localStorage.clear();
  boundary.captures = [];
  useWorkspaceStore.getState().reset();
  boundary.controller = new AbortController();
  boundary.scopeKey = "original-alice";
  boundary.userId = "alice";
  boundary.config = { serverUrl: "https://original.test", authMode: "multi-user" };
  boundary.captureOwner = buildChatSurfaceScopeKeyFromConfig(boundary.config, { userId: "alice" });
  boundary.captureRead.mockReset().mockImplementation(async (owner: string, workspace: string) =>
    owner === boundary.captureOwner && workspace === "original" ? boundary.captures : []);
  boundary.release.mockReset();
  boundary.request
    .mockReset()
    .mockImplementation(async ({ path }: { path: string }) =>
      path === "/api/v1/workspaces/"
        ? { items: [context().workspace] }
        : path.endsWith("/context")
          ? context()
          : path.endsWith("/notes")
            ? [
                {
                  id: 1,
                  workspace_id: "original",
                  title: "Saved note",
                  content: "Keep this note",
                  keywords_json: '["larch"]',
                  version: 1,
                },
              ]
            : [],
    );
  localStorage.setItem(
    receiptKey,
    JSON.stringify({
      legacyWorkspaceId: "original",
      serverWorkspaceId: "original",
      migrationId: "migration-original",
      serverScopeKey: "original-alice",
      contentRetained: false,
      deletedAt: "2026-10-03T00:00:00Z",
    }),
  );
});

describe("migrated Research Workspace restoration", () => {
  it("opens a history of terminal section outputs using only catalog records", async () => {
    const original = boundary.request.getMockImplementation()!;
    const rows = Array.from({length: 13}, (_, i) => ({
      id: `report-${i}`, display_id: `report-${i}`, display_version: 4, workspace_id: "original", version: 4, artifact_type: "summary",
      title: `Chapter report ${i}`, created_at: "2026-11-17T00:00:00Z",
      status: "complete", review_state: "needs_revision", defer_detail: true,
    }));
    boundary.request.mockImplementation(async input => {
      if (input.path.endsWith("/artifact-revisions")) return rows;
      if (input.path.includes("/artifacts")) throw new Error("unexpected full history download");
      return original(input);
    });
    await expect(reenter()).resolves.toBe(true);
    const state = useWorkspaceStore.getState();
    expect(state.generatedArtifacts).toHaveLength(13);
    expect(state.generatedArtifacts[12]).toMatchObject({ id: "report-12", detailDeferred: {workspaceId: "original", scopeKey: "original-alice"} });
    expect(state.exportWorkspaceBundle("original")).toBeNull();
    expect(state.duplicateWorkspace("original")).toBeNull();
  });


  it("retains legacy output IDs that cannot be addressed by the scoped detail route", async () => {
    const original = boundary.request.getMockImplementation()!;
    const rows = ["section", "old/id"].map(id => ({id, display_id: id, title: id, version: 1,
      workspace_id: "original", artifact_type: "summary", defer_detail: id === "section", content: "Saved evidence"}));
    boundary.request.mockImplementation(async input => {
      if (input.path.endsWith("/artifact-revisions") || input.path.endsWith("/artifacts")) return rows;
      if (input.path.includes("/artifacts/")) throw new Error("Unaddressable legacy detail");
      return original(input);
    });
    await reenter();
    expect(useWorkspaceStore.getState().generatedArtifacts.map(a => a.content)).toEqual(["Saved evidence", "Saved evidence"]);
  });

  it.each(["restore", "stale version", "different workspace", "account switch", "partial export", "imported history"])(
    "loads selected evidence and preserves unopened outputs during export (%s)", async outcome => {
      const original = boundary.request.getMockImplementation()!;
      const rows = [1, 2].map(n => ({
        id: `row-${n}`, display_id: `card-${n}`, display_version: outcome === "imported history" ? 311 : 4, imported: outcome === "imported history", workspace_id: "original", version: 4,
        artifact_type: "summary", title: `Chapter ${n}`, created_at: "2026-11-17T00:00:00Z",
        status: "complete", review_state: "needs_revision", defer_detail: true,
      }));
      const getDetail = vi.fn((id: string) => {
        const row = rows.find(r => r.id === id)!;
        if (outcome === "partial export" && id === "row-2") throw new Error("Second output unavailable");
        return { ...row, content: `Draft ${id}`, review_metadata: {reason: `Review ${id}`},
          workspace_id: outcome === "different workspace" ? "foreign" : row.workspace_id,
          version: outcome === "stale version" ? row.version + 1 : row.version,
          version_metadata: {workspaceClient: {schemaVersion: 1, id: row.display_id, version: row.display_version, data: {evidence: [id]}}} };
      });
      boundary.request.mockImplementation(async input => {
        if (input.path.endsWith("/artifact-revisions")) return rows;
        if (input.path.includes("/artifacts/")) return getDetail(input.path.split("/").at(-1)!);
        return original(input);
      });
      await reenter();
      const state = () => useWorkspaceStore.getState();
      const card = state().generatedArtifacts[1];
      if (outcome === "partial export") {
        const before = state().generatedArtifacts;
        await expect(materializeWorkspaceOutputs("original")).rejects.toThrow("Second output unavailable");
        expect(state().generatedArtifacts).toBe(before);
        expect(state().exportWorkspaceBundle("original")).toBeNull();
        return;
      }
      if (outcome !== "restore" && outcome !== "imported history") {
        if (outcome === "account switch") boundary.scopeKey = "other-user";
        await expect(materializeWorkspaceOutputs("original", card)).rejects.toThrow();
        expect(state().generatedArtifacts[1]).toBe(card);
        expect(state().exportWorkspaceBundle("original")).toBeNull();
        if (outcome === "account switch") expect(getDetail).not.toHaveBeenCalled();
        return;
      }
      expect(await materializeWorkspaceOutputs("original", card)).toMatchObject({id: "card-2", content: "Draft row-2"});
      expect(getDetail.mock.calls).toEqual([["row-2"]]);
      if (outcome === "imported history") expect(state().generatedArtifacts[1]).toMatchObject({version: 311, workspaceArtifactVersion: 4});
      expect(state().exportWorkspaceBundle("original")).toBeNull();
      await materializeWorkspaceOutputs("original");
      expect(getDetail.mock.calls).toEqual([["row-2"], ["row-1"]]);
      const bundle = state().exportWorkspaceBundle("original");
      expect(bundle?.workspace.snapshot.generatedArtifacts.map(a => [a.content, a.data?.evidence, a.reviewMetadata?.reason]))
        .toEqual([["Draft row-1", ["row-1"], "Review row-1"], ["Draft row-2", ["row-2"], "Review row-2"]]);
    },
  );

  it.each(["slow body", "deadline", "account cancellation"])(
    "bounds a full artifact response while preserving %s behavior", async outcome => {
      vi.useFakeTimers();
      const originalRequest = boundary.request.getMockImplementation()!;
      const apply = vi.fn();
      const artifacts = [{ id: "saved-report", workspace_id: "original", artifact_type: "summary",
        title: "Saved report", status: "completed", content: "Exact saved evidence", version: 1 }];
      let bodyStarted = false;
      boundary.request.mockImplementation(async input => {
        if (input.path.endsWith("/artifact-revisions")) throw Object.assign(new Error("Older server"), {status: 404});
        if (!input.path.endsWith("/artifacts")) return originalRequest(input);
        const response = await tldwRequest(input, {
          getConfig: async () => ({ ...boundary.config, authMode: "single-user", apiKey: "test-key" }),
          fetchFn: async (_url, init) => {
            const response = Response.json(artifacts);
            vi.spyOn(response, "text").mockImplementation(() => new Promise((resolve, reject) => {
              bodyStarted = true;
              const timer = setTimeout(() => resolve(JSON.stringify(artifacts)), outcome === "slow body" ? 15_000 : 180_000);
              init?.signal?.addEventListener("abort", () => {
                clearTimeout(timer);
                reject(new DOMException("Body read aborted", "AbortError"));
              }, { once: true });
            }));
            return response;
          },
        });
        if (!response.ok) throw Object.assign(new Error(response.error), { code: response.code });
        return response.data;
      });
      const pending = reenter(apply).then(value => ({ value }), error => ({ error }));
      let settled = false;
      void pending.then(() => { settled = true; });
      try {
        await vi.advanceTimersByTimeAsync(0);
        expect(bodyStarted).toBe(true);
        if (outcome === "slow body") {
          await vi.advanceTimersByTimeAsync(15_000);
          expect(await pending).toEqual({ value: true });
          expect(apply).toHaveBeenCalledWith(expect.objectContaining({ generatedArtifacts: [expect.objectContaining({
            id: "saved-report", content: "Exact saved evidence", workspaceArtifactVersion: 1,
          })] }), undefined, undefined);
        } else {
          await vi.advanceTimersByTimeAsync(outcome === "deadline" ? 119_999 : 12_000);
          expect(settled).toBe(false);
          if (outcome === "account cancellation") boundary.controller.abort();
          else await vi.advanceTimersByTimeAsync(2);
          expect(await pending).toMatchObject({ error: { code: outcome === "deadline" ? "REQUEST_TIMEOUT" : "REQUEST_ABORTED" } });
          expect(apply).not.toHaveBeenCalled();
        }
      } finally {
        boundary.controller.abort();
        await pending;
        vi.useRealTimers();
      }
    },
  );
  it("restores a scoped UUID note without granting provenance source membership", async () => {
    const evidence = { importId: "knowledge-import", threadId: null, snapshot: false, sources: [] };
    const content = retainKnowledgeNoteProvenance("Canonical UUID note", {
      origin: "knowledge_qa",
      research: {
        workspace_id: "original", import_id: "knowledge-import",
        sources: [{ mediaId: 7, evidence }, { mediaId: 99, evidence }],
      },
    });
    const originalRequest = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation(async (request: { path: string }) =>
      request.path.startsWith("/api/v1/notes/search/")
        ? { notes: [{ id: "12345678-1234-4123-8123-123456789abc", title: "Knowledge note", content, version: 4, keywords: ["workspace:original", "larch"] }] }
        : request.path === "/api/v1/notes/12345678-1234-4123-8123-123456789abc"
          ? { id: "12345678-1234-4123-8123-123456789abc", title: "Knowledge note", content, version: 4, keywords: ["workspace:original", "larch"] }
        : originalRequest(request),
    );
    await expect(restore()).resolves.toBe(true);
    const state = useWorkspaceStore.getState();
    expect(state.currentNote).toMatchObject({
      id: "12345678-1234-4123-8123-123456789abc", content, version: 4,
      serverWorkspaceId: "original", serverScopeKey: "original-alice", isDirty: false,
    });
    expect(state.sources).toMatchObject([{ id: "source-1", mediaId: 7, knowledgeQaEvidence: evidence }]);
    expect(state.sources).toHaveLength(1);
    expect(state.selectedSourceIds).toEqual(["source-1"]);
    expect(state.serverWorkspace?.notes).toMatchObject([{ id: 1, workspace_id: "original" }]);
    expect(boundary.request).toHaveBeenCalledWith(expect.objectContaining({
      path: expect.stringContaining("/api/v1/notes/search/"),
      servicePromptConfig: expect.objectContaining({ expectedUserId: "alice" }),
      headers: { "X-TLDW-Expected-User-ID": "alice" },
      abortSignal: boundary.controller.signal,
      method: "GET",
    }));
  });

  it("retains canonical account provenance, complete notes and reconciliation baseline", async () => {
    await restore();
    expect(useWorkspaceStore.getState().serverWorkspace).toMatchObject({
      scopeKey: "original-alice",
      metadata: { id: "original", workspace_profile: "research" },
      notes: [{ id: 1, workspace_id: "original", content: "Keep this note" }],
      selectedSourceSignature: "source-1",
    });
  });

  it("refuses restoration over a retained empty-ID draft without replacing it", async () => {
    useWorkspaceStore.getState().updateNoteContent("Retained unsaved draft");
    await expect(restore()).rejects.toThrow(/install|draft/i);
    expect(useWorkspaceStore.getState().workspaceId).toBe("");
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      content: "Retained unsaved draft", isDirty: true,
    });
  });

  it("does not report success when the final installation is refused", async () => {
    await expect(restore(() => false)).rejects.toThrow(/install/i);
    expect(useWorkspaceStore.getState().workspaceId).toBe("");
  });

  it("retains a newly imported report through a tombstoned cold restore", async () => {
    const originalRequest = boundary.request.getMockImplementation()!;
    let saved: Record<string, unknown> | undefined;
    boundary.request.mockImplementation(async (input) => {
      if (input.path.endsWith("/artifact-revisions")) throw Object.assign(new Error("Older server"), {status: 404});
      if (input.method === "POST" && input.path === "/api/v1/workspaces/original/artifacts") {
        saved = { ...input.body, workspace_id: "original", version: 1,
          created_at: "2026-10-30T00:00:00Z", completed_at: null, total_tokens: null, total_cost_usd: null };
        return saved;
      }
      if (input.path === "/api/v1/workspaces/original/artifacts") return saved ? [saved] : [];
      return originalRequest(input);
    });
    await expect(reenter()).resolves.toBe(true);
    const draft = useWorkspaceStore.getState().addArtifact({
      type: "report",
      status: "completed",
      title: "Deep Research: rs_owned",
      content: "The telescope is Selene. Friday tours start at 18:00.",
      producerMetadata: { producerType: "deep_research_bundle_import", runId: "rs_owned" },
      data: { deepResearch: { researchRunId: "rs_owned", selectedImportedSources: [{ sourceId: "src_1" }] } },
    });
    const scope = await loadServicePromptSnapshot([]);
    try {
      bindWorkspaceArtifactOrigin(draft, scope.scopeKey, "original");
      const retained = await persistWorkspaceArtifact(draft, {
        workspaceId: "original", scope,
        isCurrent: () => useWorkspaceStore.getState().workspaceId === "original",
      });
      useWorkspaceStore.getState().updateArtifactStatus(draft.id, draft.status, retained);
    } finally { scope.release(); }
    await flushWorkspacePersistence();
    useWorkspaceStore.setState({ generatedArtifacts: [], workspaceSnapshots: {} });
    await expect(reenter()).resolves.toBe(true);
    expect(useWorkspaceStore.getState().generatedArtifacts).toContainEqual(
      expect.objectContaining({ id: draft.id, title: draft.title, content: draft.content,
        producerMetadata: draft.producerMetadata, data: draft.data }),
    );
    expect(JSON.parse(localStorage.getItem(receiptKey)!)).toMatchObject({ contentRetained: false });
  });
  it.each([
    "jobs_unavailable",
    "media_db_unavailable",
    "membership_summary_unavailable",
  ])("restores retained sources despite informational %s", async (code) => {
    const retained = context();
    retained.partial_errors = [
      { scope: "sources", code, message: "Optional service is unavailable" },
    ];
    boundary.request.mockImplementation(async ({ path }: { path: string }) =>
      path.endsWith("/context") ? retained : [],
    );
    await expect(restore()).resolves.toBe(true);
    expect(
      useWorkspaceStore.getState().sources.map((source) => source.id),
    ).toEqual(["source-1"]);
  });

  it.each(["deleted", "archived"] as const)(
    "invalidates a %s receipt without installing or deleting server state",
    async (state) => {
      const retained = context();
      retained.workspace[state] = true;
      retained.partial_errors = [
        {
          scope: "sources",
          code: "sources_unavailable",
          message: "Retired workspace sources unavailable",
        },
      ];
      boundary.request.mockResolvedValue(retained);
      const apply = vi.fn();
      await expect(restore(apply)).resolves.toBe(false);
      expect(readMigratedResearchWorkspaceId(localStorage)).toBeNull();
      expect(apply).not.toHaveBeenCalled();
    },
  );

  it("invalidates a receipt for a server workspace that is no longer found", async () => {
    boundary.request.mockRejectedValue(
      Object.assign(new Error("Workspace not found"), { status: 404 }),
    );
    await expect(restore()).resolves.toBe(false);
    expect(readMigratedResearchWorkspaceId(localStorage)).toBeNull();
  });

  it("retains a valid identity on a transient context failure", async () => {
    boundary.request.mockRejectedValue(
      Object.assign(new Error("Temporary outage"), { status: 503 }),
    );
    await expect(restore()).rejects.toMatchObject({ status: 503 });
    expect(readMigratedResearchWorkspaceId(localStorage)).toBe("original");
  });

  it("retains a valid identity when a source-level context error prevents complete restoration", async () => {
    const retained = context();
    retained.partial_errors = [
      {
        scope: "sources",
        code: "sources_unavailable",
        message: "Source rows unavailable",
      },
    ];
    boundary.request.mockResolvedValue(retained);
    await expect(restore()).rejects.toThrow("restored completely");
    expect(readMigratedResearchWorkspaceId(localStorage)).toBe("original");
  });

  it("retains full canonical note content even when keywords JSON is malformed", async () => {
    boundary.request.mockImplementation(async ({ path }: { path: string }) =>
      path.endsWith("/context")
        ? context()
        : path.endsWith("/notes")
          ? [
              {
                id: 1,
                workspace_id: "original",
                title: "Saved note",
                content: "Keep this note",
                keywords_json: "bad JSON",
                version: 1,
              },
            ]
          : [],
    );
    await expect(restore()).resolves.toBe(true);
    expect(useWorkspaceStore.getState().serverWorkspace?.notes[0]).toMatchObject({
      content: "Keep this note", keywords_json: "bad JSON",
    });
    expect(useWorkspaceStore.getState().currentNote.id).toBeUndefined();
    await expect(reenter()).resolves.toBe(true);
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({
      content: "Keep this note",
      keywords: [],
    });
  });

  it("confirms an unbound legacy identity in the scoped server list before binding and restoring it", async () => {
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    delete receipt.serverScopeKey;
    localStorage.setItem(receiptKey, JSON.stringify(receipt));
    await expect(restore()).resolves.toBe(true);
    expect(boundary.request.mock.calls[0][0]).toMatchObject({
      path: "/api/v1/workspaces/",
      servicePromptConfig: { expectedUserId: "alice" },
    });
    expect(JSON.parse(localStorage.getItem(receiptKey)!)).toMatchObject({
      serverScopeKey: "original-alice",
    });
    expect(useWorkspaceStore.getState().workspaceId).toBe("original");
  });

  it("ignores Alice's scope-bound receipt after switching to Bob", async () => {
    boundary.scopeKey = "original-bob";
    boundary.userId = "bob";
    const apply = vi.fn();
    await expect(restore(apply)).resolves.toBe(false);
    expect(boundary.request).not.toHaveBeenCalled();
    expect(apply).not.toHaveBeenCalled();
  });

  it("does not treat an unbound legacy receipt as Bob's mandatory workspace", async () => {
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    delete receipt.serverScopeKey;
    localStorage.setItem(receiptKey, JSON.stringify(receipt));
    boundary.scopeKey = "original-bob";
    boundary.userId = "bob";
    boundary.request.mockResolvedValue({ items: [] });
    const apply = vi.fn();
    await expect(restore(apply)).resolves.toBe(false);
    expect(boundary.request).toHaveBeenCalledOnce();
    expect(boundary.request).toHaveBeenCalledWith(
      expect.objectContaining({ path: "/api/v1/workspaces/" }),
    );
    expect(apply).not.toHaveBeenCalled();
  });

  it("uses the receipt hint and restores the authorized server state atomically", async () => {
    await restore();
    expect(useWorkspaceStore.getState()).toMatchObject({
      workspaceId: "original",
      workspaceName: "Saved Research",
      workspaceChatReferenceId: "original",
      sources: [
        {
          id: "source-1",
          mediaId: 7,
          status: "ready",
          readiness: { fts_ready: true },
        },
      ],
      selectedSourceIds: ["source-1"],
      serverWorkspace: { scopeKey: "original-alice", notes: [{ title: "Saved note", content: "Keep this note" }] },
    });
    expect(readMigratedResearchWorkspaceId(localStorage)).toBe("original");
    expect(
      boundary.request.mock.calls.every(
        ([request]) =>
          request.servicePromptConfig.expectedUserId === "alice" &&
          request.headers["X-TLDW-Expected-User-ID"] === "alice" &&
          request.abortSignal === boundary.controller.signal,
      ),
    ).toBe(true);
    expect(boundary.release).toHaveBeenCalledOnce();
  });

  it("reenters with the authorized membership and saved legacy note", async () => {
    await expect(reenter()).resolves.toBe(true);
    expect(useWorkspaceStore.getState()).toMatchObject({
      workspaceId: "original",
      selectedSourceIds: ["source-1"],
      currentNote: { title: "Saved note", content: "Keep this note", isDirty: false },
    });
  });

  it("retains the server identity hint when deleted legacy persistence is rehydrated again", async () => {
    await restore();
    await useWorkspaceStore.persist.rehydrate();
    const restoredId = readMigratedResearchWorkspaceId(localStorage);
    expect(restoredId).toBe("original");
    await restore();
    expect(
      useWorkspaceStore.getState().sources.map((source) => source.id),
    ).toEqual(["source-1"]);
  });

  it("does not install a server response after its account lease is invalidated", async () => {
    const apply = vi.fn();
    boundary.request.mockImplementation(async ({ path }: { path: string }) => {
      if (path.endsWith("/context")) return context();
      boundary.controller.abort();
      return [];
    });
    await expect(restore(apply)).rejects.toMatchObject({ status: 412 });
    expect(apply).not.toHaveBeenCalled();
    expect(boundary.release).toHaveBeenCalledOnce();
  });

  it("does not install sources belonging to another workspace", async () => {
    const apply = vi.fn();
    const foreign = context();
    foreign.sources.items[0].workspace_id = "another";
    boundary.request.mockResolvedValue(foreign);
    await expect(restore(apply)).rejects.toThrow("restored completely");
    expect(apply).not.toHaveBeenCalled();
  });

  it("ignores malformed receipt hints", () => {
    localStorage.setItem(receiptKey, "invalid JSON");
    expect(readMigratedResearchWorkspaceId(localStorage)).toBeNull();
  });

  it.each(["context", "artifacts", "artifact-revisions", "notes"])(
    "permits scoped restoration GET for %s with only the explicit artifact-create mutation",
    (resource) => {
      const path = `/api/v1/workspaces/original/${resource}`;
      expect(isServicePromptRequestPath(path, "GET")).toBe(true);
      expect(isServicePromptRequestPath(path, "POST")).toBe(resource === "artifacts");
      expect(isServicePromptRequestPath(path, "PUT")).toBe(false);
      expect(
        isServicePromptRequestPath(
          `/api/v1/workspaces/original%2Fanother/${resource}`,
          "GET",
        ),
      ).toBe(false);
    },
  );
});

it("restores editable relation tags at the observed link version after a canonical body changes", async () => {
  const originalRequest = boundary.request.getMockImplementation()!;
  boundary.request.mockImplementation(async (request) => {
    if (request.path.endsWith("/context")) return { ...context(), capabilities: { versioned_quick_note_unlink: true } };
    if (request.path.includes("/notes/research-workspace/")) return [{
      id: "canonical", workspace_note_id: 14, workspace_tags: ["mineral"], workspace_link_version: 4, membership_version: 10
    }];
    if (request.path === "/api/v1/notes/canonical") return {
      id: "canonical", title: "Basalt", content: "Fresh body", version: 8, keywords: ["library-only"]
    };
    return originalRequest(request);
  });
  await expect(restore()).resolves.toBe(true);
  expect(useWorkspaceStore.getState().currentNote).toMatchObject({
    id: "canonical", version: 8, keywords: ["mineral"],
    workspaceTagBase: { workspaceId: "original", tags: ["mineral"], version: 4 },
  });
});
it.each(["active", "deleted"])("resolves exact owned %s history after a lightweight search", async state => {
  const history = { origin: "knowledge_qa", research: { workspace_id: "original", import_id: "import-a", sources: [] } }
  boundary.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path.endsWith("/context")) return context()
    if (path.endsWith("/notes")) return [{ id: 1, workspace_id: "original", title: "Legacy", content: `Legacy body\n\n<!-- tldw-knowledge:v1:${encodeURIComponent(JSON.stringify(history))} -->`, keywords_json: "[]", version: 1 }]
    if (path.includes("/notes/search/")) return { notes: [{ id: "canonical-note", title: "Research" }] }
    if (path === "/api/v1/notes/canonical-note") return { id: "canonical-note", title: "Research", content: `Edited body\n\n<!-- tldw-knowledge:v1:${encodeURIComponent(JSON.stringify(history))} -->`, version: 8,
      keywords: ["workspace:original"], knowledge_provenance_state: state,
      knowledge_provenance_version: 4, knowledge_provenance_hash: `sha256:${"a".repeat(64)}`,
      knowledge_provenance: state === "active" ? history : null,
    }
    return []
  })
  await expect(restore()).resolves.toBe(true)
  expect(boundary.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/notes/canonical-note", servicePromptConfig: expect.objectContaining({ serverUrl: "https://original.test" }) }))
  if (state === "active") expect(useWorkspaceStore.getState().currentNote).toMatchObject({ id: "canonical-note", knowledge_provenance_version: 4 })
  else {
    expect(useWorkspaceStore.getState().currentNote).toMatchObject({ id: "canonical-note", content: "Edited body", knowledge_provenance_state: "deleted", knowledge_provenance_version: 4 })
    expect(useWorkspaceStore.getState().sources[0].knowledgeQaEvidence).toBeUndefined()
    expect(useWorkspaceStore.getState().notes).toBe("Edited body")
  }
})
it("allows only an owned explicit source-history restore route", () => {
  expect(isServicePromptRequestPath("/api/v1/notes/owned/provenance/restore", "POST")).toBe(true)
  expect(isServicePromptRequestPath("/api/v1/notes/owned%2Fforeign/provenance/restore", "POST")).toBe(false)
})

it.each(["single-user", "multi-user"] as const)("restores exact pins from the unchanged public namespace for %s", async (mode) => {
  boundary.config = { serverUrl: "https://original.test", authMode: mode };
  boundary.userId = mode === "single-user" ? null : "alice";
  const config = { ...boundary.config, apiKey: "synthetic-test-key" };
  boundary.scopeKey = buildChatSurfaceScopeKeyFromConfig(config, { userId: boundary.userId });
  boundary.captureOwner = buildChatSurfaceScopeKeyFromConfig({ ...config, apiKey: undefined }, { userId: boundary.userId });
  if (mode === "single-user") expect(boundary.scopeKey).not.toBe(boundary.captureOwner);
  localStorage.setItem(receiptKey, JSON.stringify({ ...JSON.parse(localStorage.getItem(receiptKey)!), serverScopeKey: boundary.scopeKey }));
  const pin = {
    clipId: "clip",
    requestedUrl: "https://example.org",
    capturedAt: "2026-10-07T00:00:00Z",
    contentSha256: "digest",
    refreshOf: "prior",
    mediaId: 7,
    versionNumber: 9,
    versionUuid: "version-nine",
  };
  boundary.captures = [{ pin }];
  const ctx = context();
  Object.assign(ctx.sources.items[0], {
    id: "web-clipper:clip",
    url: pin.requestedUrl,
  });
  boundary.request.mockImplementation(async ({ path }: { path: string }) =>
    path.endsWith("/context") ? ctx : [],
  );
  await restore();
  expect(useWorkspaceStore.getState().sources[0].webCapture).toEqual(pin);
  ctx.sources.items = [];
  await restore();
  expect(useWorkspaceStore.getState().sources).toEqual([]);
});

const restoreCaptureFixture = async () => {
  const pin = {
    clipId: "capture-clip",
    requestedUrl: "https://example.org/article",
    capturedAt: "2026-10-07T00:00:00Z",
    contentSha256: "digest",
    refreshOf: null,
    mediaId: 7,
    versionNumber: 1,
    versionUuid: "version-one",
  };
  boundary.captures = [{ pin }];
  const ctx = context();
  Object.assign(ctx.sources.items[0], {
    id: "web-clipper:capture-clip",
    url: pin.requestedUrl,
  });
  boundary.request.mockImplementation(async ({ path }: { path: string }) =>
    path.endsWith("/context") ? ctx : [],
  );
  await restore();
  useWorkspaceStore
    .getState()
    .setSourceStatusById(
      "web-clipper:capture-clip",
      "error",
      "Snapshot changed outside refresh",
      undefined,
      { statusReason: "capture_head_changed", retryEligible: false },
    );
  return { pin, ctx };
};

it.each(["current", "persisted", "inactive"])(
  "canonical restore retains a known capture refusal from %s display state",
  async (display) => {
    const { pin } = await restoreCaptureFixture();
    if (display === "persisted") {
      // The canonical workspace is distinct from the intentionally tombstoned legacy cache.
      const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
      localStorage.removeItem(receiptKey);
      localStorage.setItem(
        buildResearchWorkspaceMigrationTombstoneKey("legacy"),
        JSON.stringify({
          ...receipt,
          ...buildResearchWorkspaceMigrationTombstone({
            ...receipt,
            legacyWorkspaceId: "legacy",
          }),
        }),
      );
      // Await the public native persistence write; the earlier identical-ID tombstone suppressed it.
      const persistence = useWorkspaceStore.persist.getOptions();
      await persistence.storage!.setItem(persistence.name, {
        state: persistence.partialize!(useWorkspaceStore.getState()),
        version: persistence.version,
      });
      await useWorkspaceStore.persist.rehydrate();
    }
    if (display === "inactive") {
      useWorkspaceStore.getState().saveCurrentWorkspace();
      useWorkspaceStore.setState({ workspaceId: "another", sources: [] });
    }
    await restore();
    const state = useWorkspaceStore.getState();
    expect(state.sources[0]).toMatchObject({
      webCapture: pin,
      status: "error",
      statusMessage: "Snapshot changed outside refresh",
      statusDetails: { statusReason: "capture_head_changed" },
    });
    expect(state.selectedSourceIds).toEqual([]);
    expect(state.getSelectedMediaIds()).toEqual([]);
    state.toggleSourceSelection("web-clipper:capture-clip");
    expect(useWorkspaceStore.getState().selectedSourceIds).toEqual([]);
  },
);

it.each([
  "workspace",
  "snapshot-workspace",
  "pin",
  "ordinary",
  "transient",
  "removed",
])(
  "canonical restore does not transfer refusal across %s boundaries",
  async (change) => {
    const { pin, ctx } = await restoreCaptureFixture();
    if (change === "workspace")
      useWorkspaceStore.setState({
        workspaceId: "another",
        workspaceSnapshots: {},
      });
    if (change === "snapshot-workspace") {
      useWorkspaceStore.getState().saveCurrentWorkspace();
      const snapshot = useWorkspaceStore.getState().workspaceSnapshots.original;
      useWorkspaceStore.setState({
        workspaceId: "another",
        sources: [],
        workspaceSnapshots: {
          original: { ...snapshot, workspaceId: "another" },
        },
      });
    }
    if (change === "pin")
      boundary.captures = [
        { pin: { ...pin, versionNumber: 2, versionUuid: "version-two" } },
      ];
    if (change === "ordinary") {
      boundary.captures = [];
      Object.assign(ctx.sources.items[0], {
        id: "web-clipper:ordinary-clip",
        url: "https://example.org/ordinary",
      });
    }
    if (change === "transient")
      useWorkspaceStore
        .getState()
        .setSourceStatusById("web-clipper:capture-clip", "ready");
    if (change === "removed") ctx.sources.items = [];
    await restore();
    const state = useWorkspaceStore.getState();
    if (change === "removed") expect(state.sources).toEqual([]);
    else {
      expect(state.sources[0].status).toBe("ready");
      expect(state.sources[0].statusMessage).toBeUndefined();
      expect(state.getSelectedMediaIds()).toEqual([7]);
      if (change === "ordinary")
        expect(state.sources[0].webCapture).toBeUndefined();
      if (change === "pin")
        expect(state.sources[0].webCapture?.versionNumber).toBe(2);
    }
  },
);

it("refuses Bob installation over Alice's protected same-ID cache, then activates after retirement", async () => {
  await restoreCaptureFixture();
  const cached = useWorkspaceStore.getState();
  boundary.userId = "bob";
  boundary.scopeKey = "original-bob";
  localStorage.setItem(receiptKey, JSON.stringify({
    ...JSON.parse(localStorage.getItem(receiptKey)!), serverScopeKey: boundary.scopeKey,
  }));
  const persistence = useWorkspaceStore.persist.getOptions();
  await persistence.storage!.setItem(persistence.name, {
    state: persistence.partialize!(cached), version: persistence.version,
  });
  await useWorkspaceStore.persist.rehydrate();
  const retained = useWorkspaceStore.getState();
  expect(retained.serverWorkspace?.scopeKey).toBe("original-alice");
  expect(retained.sources).toEqual(cached.sources);
  expect(retained.currentNote).toEqual(cached.currentNote);
  await expect(restore()).rejects.toThrow(/install/i);
  expect(useWorkspaceStore.getState().sources).toEqual(retained.sources);
  expect(useWorkspaceStore.getState().currentNote).toEqual(retained.currentNote);
  expect(useWorkspaceStore.getState().workspaceSnapshots).toEqual(retained.workspaceSnapshots);
  expect(useWorkspaceStore.getState().serverWorkspace).toEqual(retained.serverWorkspace);
  useWorkspaceStore.getState().deleteWorkspace("original");
  expect(useWorkspaceStore.getState().workspaceSnapshots.original).toBeUndefined();
  await expect(restore()).resolves.toBe(true);
  expect(useWorkspaceStore.getState().serverWorkspace?.scopeKey).toBe("original-bob");
  expect(useWorkspaceStore.getState().sources[0]).toMatchObject({ status: "ready" });
  expect(useWorkspaceStore.getState().sources[0].webCapture).toBeUndefined();
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([7]);
});

it("canonical restore never revives refusal display from a deleted legacy same-ID cache", async () => {
  await restoreCaptureFixture();
  // A retired legacy cache has no installed canonical ownership baseline.
  useWorkspaceStore.setState({ serverWorkspace: null });
  useWorkspaceStore.getState().saveCurrentWorkspace();
  const persistence = useWorkspaceStore.persist.getOptions();
  await persistence.storage!.setItem(persistence.name, {
    state: persistence.partialize!(useWorkspaceStore.getState()),
    version: persistence.version,
  });
  await useWorkspaceStore.persist.rehydrate();
  expect(
    useWorkspaceStore
      .getState()
      .sources.every(
        (source) =>
          source.statusDetails?.statusReason !== "capture_head_changed",
      ),
  ).toBe(true);
  await restore();
  expect(useWorkspaceStore.getState().sources[0].status).toBe("ready");
  expect(useWorkspaceStore.getState().sources[0].statusMessage).toBeUndefined();
  expect(JSON.parse(localStorage.getItem(receiptKey)!).contentRetained).toBe(
    false,
  );
});

it("preserves a verified canonical same-ID cache and refusal despite a legacy tombstone", async () => {
  const { pin } = await restoreCaptureFixture();
  const persistence = useWorkspaceStore.persist.getOptions();
  await persistence.storage!.setItem(persistence.name, {
    state: persistence.partialize!(useWorkspaceStore.getState()), version: persistence.version,
  });
  await useWorkspaceStore.persist.rehydrate();
  expect(useWorkspaceStore.getState().serverWorkspace?.scopeKey).toBe("original-alice");
  expect(useWorkspaceStore.getState().sources[0]).toMatchObject({
    webCapture: pin, statusDetails: { statusReason: "capture_head_changed" },
  });
  await expect(restore()).resolves.toBe(true);
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([]);
});

it.each(["account-aba", "workspace-aba"])("migration cannot install after %s during capture hydration", async change => {
  await restoreCaptureFixture();
  let resolve!: (records: unknown[]) => void;
  boundary.captureRead.mockReturnValue(new Promise<unknown[]>(done => { resolve = done; }));
  const signal = new AbortController();
  const origin = useWorkspaceStore.getState().workspaceId;
  const stopWorkspace = useWorkspaceStore.subscribe((state, previous) => {
    if (state.workspaceId !== previous.workspaceId) signal.abort();
  });
  const apply = vi.fn();
  const pending = restoreMigratedResearchWorkspace({ signal: signal.signal, apply })
    .then(() => null, error => error);
  await vi.waitFor(() => expect(boundary.captureRead).toHaveBeenCalledTimes(2));
  if (change === "account-aba") {
    boundary.controller.abort(); boundary.userId = "bob"; boundary.userId = "alice";
  } else {
    useWorkspaceStore.getState().createNewWorkspace("Intervening");
    useWorkspaceStore.getState().switchWorkspace(origin);
  }
  resolve(boundary.captures);
  expect(await pending).toMatchObject({
    message: change === "workspace-aba" ? "Workspace restoration cancelled" : expect.stringMatching(/scope|account/i),
  });
  expect(apply).not.toHaveBeenCalled();
  expect(useWorkspaceStore.getState().workspaceId).toBe(origin);
  expect(useWorkspaceStore.getState().sources[0].statusDetails?.statusReason).toBe("capture_head_changed");
  stopWorkspace();
});

const intactCapture = async () => {
  const clipId = "9c442db9-65b4-409a-b4f7-3cfe80cc963b";
  const text = "Original accepted article";
  const { sha256Text } = await import("@/store/workspace-migration");
  const descriptor = {
    mode: "server_article",
    requested_url: "https://example.org/article",
    captured_at: "2026-10-07T00:00:00Z",
    content_sha256: await sha256Text(text),
    refresh_of: null,
  };
  const version = {
    media_id: 7,
    version_number: 1,
    uuid: "44d2295a-7165-4e28-bbb0-b488a2bc404e",
    created_at: descriptor.captured_at,
    content: text,
    safe_metadata: {
      source: "web_clipper",
      clip_type: "article",
      clip_id: clipId,
      workspace_id: "original",
      source_url: descriptor.requested_url,
      capture_metadata: { web_capture_v1: descriptor },
    },
  };
  const ctx = context();
  Object.assign(ctx.sources.items[0], {
    id: `web-clipper:${clipId}`,
    url: descriptor.requested_url,
  });
  const status = {
    clip_id: clipId,
    status: "saved" as const,
    note: { id: "canonical", title: "Article", version: 1 },
    workspace_placements: [
      {
        workspace_id: "original",
        source_note_id: "canonical",
        workspace_note_id: 1,
      },
    ],
    attachments: [],
    analysis: {},
    content_budget: {},
  };
  const { tldwClient } = await import("@/services/tldw/TldwApiClient");
  vi.spyOn(tldwClient, "getWebClipStatus").mockResolvedValue(status);
  vi.spyOn(tldwClient, "listMediaDocumentVersions").mockResolvedValue([
    version,
  ]);
  vi.spyOn(tldwClient, "getMediaDocumentVersion").mockResolvedValue(version);
  vi.spyOn(tldwClient, "getWorkspaceSources").mockResolvedValue(
    ctx.sources.items as never,
  );
  boundary.request.mockImplementation(async ({ path }: { path: string }) =>
    path.endsWith("/context") ? ctx : [],
  );
  return { ctx, version, descriptor, tldwClient, status };
};

it("restores the accepted version from owned history without a local checkpoint or current workspace", async () => {
  const { version, tldwClient } = await intactCapture();
  expect(useWorkspaceStore.getState().workspaceId).toBe("");
  await reenter();
  const source = useWorkspaceStore.getState().sources[0];
  expect(source.webCapture).toMatchObject({
    versionNumber: 1,
    versionUuid: version.uuid,
    contentSha256:
      version.safe_metadata.capture_metadata.web_capture_v1.content_sha256,
  });
  expect(tldwClient.getMediaDocumentVersion).toHaveBeenCalledWith(
    7,
    1,
    expect.objectContaining({
      requestScope: expect.objectContaining({ userId: "alice" }),
    }),
  );
  expect(
    boundary.request.mock.calls.every(([request]) => request.method === "GET"),
  ).toBe(true);
  vi.mocked(tldwClient.listMediaDocumentVersions).mockResolvedValue([
    { ...version, version_number: 2, content: "Edited current body" },
    version,
  ]);
  const { assertWebCaptureHeadCurrent } =
    await import("@/utils/research-web-capture");
  await expect(
    assertWebCaptureHeadCurrent(source, "original", {
      requestScope: { config: boundary.config, userId: "alice" },
    }),
  ).rejects.toThrow("no longer current");
});

it.each([
  "ambiguous",
  "digest",
  "binding",
  "missing-exact",
  "changed-uuid",
  "pagination",
  "status-binding",
])("blocks checkpointless capture with %s evidence", async (change) => {
  const { version, tldwClient, status } = await intactCapture();
  if (change === "ambiguous")
    vi.mocked(tldwClient.listMediaDocumentVersions).mockResolvedValue([
      {
        ...version,
        version_number: 2,
        uuid: "66d2295a-7165-4e28-bbb0-b488a2bc404e",
      },
      version,
    ]);
  if (change === "digest") version.content = "Tampered";
  if (change === "binding") version.safe_metadata.workspace_id = "foreign";
  if (change === "missing-exact")
    vi.mocked(tldwClient.getMediaDocumentVersion).mockRejectedValue(
      new Error("Deleted"),
    );
  if (change === "changed-uuid")
    vi.mocked(tldwClient.getMediaDocumentVersion).mockResolvedValue({
      ...version,
      uuid: "66d2295a-7165-4e28-bbb0-b488a2bc404e",
    });
  if (change === "pagination")
    vi.mocked(tldwClient.listMediaDocumentVersions).mockRejectedValue(
      new Error("Page unavailable"),
    );
  if (change === "status-binding")
    status.workspace_placements[0].workspace_id = "foreign";
  await reenter();
  expect(useWorkspaceStore.getState().sources[0]).toMatchObject({
    status: "error",
    statusDetails: { statusReason: "capture_unavailable" },
  });
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([]);
});

it("does not apply a recovered pin after owner scope invalidation", async () => {
  const { tldwClient, version } = await intactCapture();
  vi.mocked(tldwClient.getMediaDocumentVersion).mockImplementation(async () => {
    boundary.controller.abort();
    return version;
  });
  const apply = vi.fn();
  await expect(reenter(apply)).rejects.toThrow();
  expect(apply).not.toHaveBeenCalled();
});

it("retains a known owned pin after checkpoint loss even when its exact version becomes unavailable", async () => {
  const { tldwClient } = await intactCapture();
  await reenter();
  const pin = useWorkspaceStore.getState().sources[0].webCapture;
  expect(pin).toBeDefined();
  vi.mocked(tldwClient.getMediaDocumentVersion).mockRejectedValue(
    new Error("Deleted version"),
  );
  await reenter();
  expect(useWorkspaceStore.getState().sources[0]).toMatchObject({
    webCapture: pin,
    status: "error",
    statusDetails: { statusReason: "capture_unavailable" },
  });
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([]);
});

it("reads every history page without treating a later edit as accepted", async () => {
  const { version, tldwClient } = await intactCapture();
  const page = Array.from({ length: 10 }, (_, i) => ({
    ...version,
    version_number: 11 - i,
    safe_metadata: null,
    content: "Later edit",
  }));
  vi.mocked(tldwClient.listMediaDocumentVersions)
    .mockResolvedValueOnce(page)
    .mockResolvedValueOnce([version]);
  await reenter();
  expect(
    useWorkspaceStore.getState().sources[0].webCapture?.versionNumber,
  ).toBe(1);
  expect(tldwClient.listMediaDocumentVersions).toHaveBeenCalledWith(
    7,
    expect.anything(),
    { limit: 10, page: 2 },
  );
});

it("keeps an authoritative ordinary clip usable without inventing capture semantics", async () => {
  const { version } = await intactCapture();
  delete (version.safe_metadata as Record<string, unknown>).capture_metadata;
  await reenter();
  expect(useWorkspaceStore.getState().sources[0].webCapture).toBeUndefined();
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([7]);
});

it("keeps unavailable capture blocked after ordinary Media readiness reconciliation", async () => {
  const { tldwClient } = await intactCapture();
  vi.mocked(tldwClient.getMediaDocumentVersion).mockRejectedValue(
    new Error("Deleted"),
  );
  await reenter();
  useWorkspaceStore.getState().setSourceStatusByMediaId(7, "ready");
  expect(useWorkspaceStore.getState().sources[0]).toMatchObject({
    status: "error",
    statusDetails: { statusReason: "capture_unavailable" },
  });
  useWorkspaceStore
    .getState()
    .toggleSourceSelection(useWorkspaceStore.getState().sources[0].id);
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([]);
});

it.each(["owner", "workspace", "source", "media", "url"])(
  "never retains a previous pin across %s identity changes after checkpoint loss",
  async (change) => {
    const { ctx, version } = await intactCapture();
    await reenter();
    const previous = useWorkspaceStore.getState().sources[0];
    if (change === "owner")
      useWorkspaceStore.setState({
        sources: [{ ...previous, captureOwnerScope: "foreign" }],
      });
    if (change === "workspace")
      useWorkspaceStore.setState({
        workspaceId: "foreign",
        workspaceSnapshots: {},
      });
    if (change === "source")
      useWorkspaceStore.setState({ sources: [{ ...previous, id: "foreign" }] });
    if (change === "media")
      useWorkspaceStore.setState({ sources: [{ ...previous, mediaId: 900 }] });
    if (change === "url")
      useWorkspaceStore.setState({
        sources: [{ ...previous, url: "https://example.org/foreign" }],
      });
    delete (version.safe_metadata as Record<string, unknown>).capture_metadata;
    await reenter();
    expect(useWorkspaceStore.getState().sources[0].webCapture).toBeUndefined();
    expect(useWorkspaceStore.getState().sources[0].id).toBe(
      ctx.sources.items[0].id,
    );
  },
);

it.each(["missing-metadata", "malformed-descriptor", "overlapping-pages"])(
  "blocks a known capture when %s cannot establish its history",
  async (change) => {
    const { version, tldwClient } = await intactCapture();
    if (change === "missing-metadata")
      (version as { safe_metadata: unknown }).safe_metadata = null;
    if (change === "malformed-descriptor")
      version.safe_metadata.capture_metadata.web_capture_v1.content_sha256 =
        "invalid";
    if (change === "overlapping-pages")
      vi.mocked(tldwClient.listMediaDocumentVersions).mockResolvedValue(
        Array.from({ length: 10 }, (_, i) => ({
          ...version,
          version_number: 10 - i,
          safe_metadata: null,
        })),
      );
    await reenter();
    expect(
      useWorkspaceStore.getState().sources[0].statusDetails?.statusReason,
    ).toBe("capture_unavailable");
    expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([]);
  },
);

it("retains known unavailable capture semantics when later history loses its descriptor", async () => {
  const { version } = await intactCapture();
  version.content = "Tampered";
  await reenter();
  expect(
    useWorkspaceStore.getState().sources[0].statusDetails?.statusReason,
  ).toBe("capture_unavailable");
  delete (version.safe_metadata as Record<string, unknown>).capture_metadata;
  await reenter();
  expect(
    useWorkspaceStore.getState().sources[0].statusDetails?.statusReason,
  ).toBe("capture_unavailable");
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([]);
});


it("allows ordinary clip recovery after a transient history lookup failure", async () => {
  const { tldwClient, version } = await intactCapture();
  delete (version.safe_metadata as Record<string, unknown>).capture_metadata;
  vi.mocked(tldwClient.listMediaDocumentVersions).mockRejectedValueOnce(
    new Error("Unavailable"),
  );
  await reenter();
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([]);
  await reenter();
  expect(useWorkspaceStore.getState().sources[0].webCapture).toBeUndefined();
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([7]);
});


it.each(["queryable", "missing_media"])(
  "clears stale capture unavailability after exact recovery using authoritative %s status",
  async (state) => {
    const { ctx, version, tldwClient } = await intactCapture();
    vi.mocked(tldwClient.getMediaDocumentVersion).mockRejectedValueOnce(
      new Error("Temporarily unavailable"),
    );
    await reenter();
    expect(useWorkspaceStore.getState().sources[0]).toMatchObject({
      status: "error",
      statusDetails: { statusReason: "capture_unavailable" },
      captureOwnerScope: boundary.captureOwner,
    });
    expect(useWorkspaceStore.getState().sources[0].webCapture).toBeUndefined();
    ctx.sources.items[0].state = state;
    await reenter();
    const recovered = useWorkspaceStore.getState().sources[0];
    expect(recovered.webCapture).toMatchObject({
      versionNumber: 1,
      versionUuid: version.uuid,
    });
    expect(recovered.status).toBe(state === "queryable" ? "ready" : "error");
    expect(recovered.statusDetails).toBeUndefined();
    expect(recovered.statusMessage).toBeUndefined();
    expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual(
      state === "queryable" ? [7] : [],
    );
    if (state === "queryable") {
      const preview = vi
        .spyOn(tldwClient, "getWorkspaceSourcePreview")
        .mockResolvedValue({
          workspace_id: "original",
          source_id: recovered.id,
          media_id: recovered.mediaId,
          document_version_number: 1,
          text_preview: "Original accepted article",
          content_available: true,
          snippets: [],
        } as Awaited<ReturnType<typeof tldwClient.getWorkspaceSourcePreview>>);
      const { SourcesPane } = await import("../SourcesPane");
      render(createElement(SourcesPane));
      fireEvent.click(screen.getByTestId(`preview-source-${recovered.id}`));
      expect(
        (await screen.findByText("Original accepted article")).textContent,
      ).toBe("Original accepted article");
      expect(preview).toHaveBeenCalledWith(
        "original",
        recovered.id,
        expect.objectContaining({ version_number: 1 }),
        expect.objectContaining({
          requestScope: expect.objectContaining({ userId: "alice" }),
        }),
      );
    }
  },
);

it("preserves intentional changed-head refusal when canonical recovery verifies the existing pin", async () => {
  await intactCapture();
  await reenter();
  const source = useWorkspaceStore.getState().sources[0];
  useWorkspaceStore
    .getState()
    .setSourceStatusById(
      source.id,
      "error",
      "Snapshot changed outside refresh",
      undefined,
      { statusReason: "capture_head_changed", retryEligible: false },
    );
  await reenter();
  expect(useWorkspaceStore.getState().sources[0]).toMatchObject({
    webCapture: source.webCapture,
    status: "error",
    statusMessage: "Snapshot changed outside refresh",
    statusDetails: { statusReason: "capture_head_changed" },
  });
  expect(useWorkspaceStore.getState().getSelectedMediaIds()).toEqual([]);
});


it("leaves multiple canonical Quick Notes for visible selection instead of choosing a search result", async () => {
  const originalRequest = boundary.request.getMockImplementation()!;
  boundary.request.mockImplementation(async (request) => {
    if (request.path.endsWith("/notes")) return [];
    if (request.path.includes("/notes/search/"))
      return { notes: [{ id: "note-one" }, { id: "note-two" }] };
    if (request.path === "/api/v1/notes/note-one" || request.path === "/api/v1/notes/note-two")
      return { id: request.path.split("/").at(-1), title: "Research", content: "Saved body",
        version: 1, keywords: ["workspace:original"] };
    return originalRequest(request);
  });
  const apply = vi.fn();
  await reenter(apply);
  expect(apply.mock.calls[0][0].currentNote.id).toBeUndefined();
  expect(apply.mock.calls[0][0].currentNote.content).toBe("");
  const migrated = vi.fn<NonNullable<Parameters<typeof restore>[0]>>();
  migrated.mockReturnValue(true);
  await expect(restore(migrated)).resolves.toBe(true);
  expect(migrated).toHaveBeenCalledOnce();
  // The migration installer receives the staged payload before store defaults.
  expect(migrated.mock.calls[0][0].currentNote).toBeUndefined();
});

describe("post-migration saved chat identity", () => {
  const chatId = "11111111-2222-4333-8444-555555555555";
  const empty = {
    messages: [],
    history: [],
    historyId: null,
    serverChatId: chatId
  };
  const owner = () => {
    const controller = boundary.controller;
    return {
      scopeKey: boundary.scopeKey,
      isCurrent: () => !controller.signal.aborted
    };
  };

  it("retains an acknowledged chat identity without restoring local transcript payloads", async () => {
    useWorkspaceStore.setState({
      workspaceId: "original",
      workspaceChatReferenceId: "original"
    });
    useWorkspaceStore.getState().saveWorkspaceChatSession(
      "original",
      {
        ...empty,
        messages: [
          { isBot: true, name: "AI", message: "Private answer", sources: [] }
        ]
      },
      owner()
    );
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    expect(receipt.chatReference).toEqual({
      referenceId: "original",
      serverChatId: chatId
    });
    expect(JSON.stringify(receipt)).not.toContain("Private answer");
  });

  it("does not let initial null state erase the hint, but remembers explicit Clear and Undo", () => {
    useWorkspaceStore.setState({
      workspaceId: "original",
      workspaceChatReferenceId: "original"
    });
    const save = useWorkspaceStore.getState().saveWorkspaceChatSession;
    save("original", empty, owner());
    save("original", { ...empty, serverChatId: null }, owner());
    expect(
      JSON.parse(localStorage.getItem(receiptKey)!).chatReference.serverChatId
    ).toBe(chatId);
    save(
      "original",
      { ...empty, serverChatId: null },
      { ...owner(), clear: true }
    );
    expect(
      JSON.parse(localStorage.getItem(receiptKey)!).chatReference.serverChatId
    ).toBeNull();
    save("original", empty, owner());
    expect(
      JSON.parse(localStorage.getItem(receiptKey)!).chatReference.serverChatId
    ).toBe(chatId);
  });

  it.each(["account", "workspace", "reference", "bound-owner"])(
    "rejects a retired %s hint writer",
    (change) => {
      useWorkspaceStore.setState({
        workspaceId: "original",
        workspaceChatReferenceId: "original"
      });
      const captured = owner();
      const before = localStorage.getItem(receiptKey);
      if (change === "account") boundary.controller.abort();
      if (change === "workspace")
        useWorkspaceStore.setState({ workspaceId: "other" });
      if (change === "reference")
        useWorkspaceStore.setState({ workspaceChatReferenceId: "other" });
      if (change === "bound-owner") captured.scopeKey = "other-account";
      useWorkspaceStore
        .getState()
        .saveWorkspaceChatSession("original", empty, captured);
      expect(localStorage.getItem(receiptKey)).toBe(before);
    }
  );

  it("keeps an unbound marker unbound until canonical membership and chat validation", async () => {
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    delete receipt.serverScopeKey;
    localStorage.setItem(receiptKey, JSON.stringify(receipt));
    useWorkspaceStore.setState({
      workspaceId: "original",
      workspaceChatReferenceId: "original"
    });
    useWorkspaceStore
      .getState()
      .saveWorkspaceChatSession("original", empty, owner());
    expect(
      JSON.parse(localStorage.getItem(receiptKey)!).serverScopeKey
    ).toBeUndefined();
    const originalRequest = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation(async (request) =>
      request.path.startsWith("/api/v1/chats/")
        ? {
            id: chatId,
            scope_type: "workspace",
            workspace_id: "original",
            deleted: false
          }
        : originalRequest(request)
    );
    useWorkspaceStore.setState({
      workspaceId: "",
      workspaceChatReferenceId: "",
      workspaceChatSessions: {}
    });
    await useWorkspaceStore.persist.rehydrate();
    expect(useWorkspaceStore.getState().workspaceId).toBe("");
    await reenter();
    expect(
      useWorkspaceStore.getState().getWorkspaceChatSession("original")
    ).toEqual(empty);
    expect(JSON.parse(localStorage.getItem(receiptKey)!).serverScopeKey).toBe(
      "original-alice"
    );
    expect(boundary.request).toHaveBeenCalledWith(
      expect.objectContaining({ path: "/api/v1/workspaces/" })
    );
  });

  it("retains the acknowledged in-memory ID and answer if hint storage fails", () => {
    useWorkspaceStore.setState({
      workspaceId: "original",
      workspaceChatReferenceId: "original"
    });
    const setItem = vi
      .spyOn(Object.getPrototypeOf(localStorage), "setItem")
      .mockImplementation(() => {
        throw new Error("Quota exceeded");
      });
    const session = {
      ...empty,
      messages: [
        { isBot: true, name: "AI", message: "Keep this answer", sources: [] }
      ]
    };
    try {
      expect(() =>
        useWorkspaceStore
          .getState()
          .saveWorkspaceChatSession("original", session, owner())
      ).toThrow("Quota exceeded");
      expect(
        useWorkspaceStore.getState().getWorkspaceChatSession("original")
      ).toEqual(session);
    } finally {
      setItem.mockRestore();
    }
  });

  it.each([
    { id: "foreign" },
    { scope_type: "global" },
    { workspace_id: "foreign" },
    { deleted: true }
  ])(
    "refuses a mismatched saved chat head %j before publishing",
    async (wrong) => {
      const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
      delete receipt.serverScopeKey;
      localStorage.setItem(
        receiptKey,
        JSON.stringify({
          ...receipt,
          chatReference: { referenceId: "original", serverChatId: chatId }
        })
      );
      const before = localStorage.getItem(receiptKey);
      const originalRequest = boundary.request.getMockImplementation()!;
      boundary.request.mockImplementation(async (request) =>
        request.path.startsWith("/api/v1/chats/")
          ? {
              id: chatId,
              scope_type: "workspace",
              workspace_id: "original",
              deleted: false,
              ...wrong
            }
          : originalRequest(request)
      );
      const apply = vi.fn();
      await expect(reenter(apply)).rejects.toThrow("Saved workspace chat");
      expect(apply).not.toHaveBeenCalled();
      expect(localStorage.getItem(receiptKey)).toBe(before);
    }
  );

  it("does not publish a chat head after account invalidation", async () => {
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    localStorage.setItem(
      receiptKey,
      JSON.stringify({
        ...receipt,
        chatReference: { referenceId: "original", serverChatId: chatId }
      })
    );
    const originalRequest = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation(async (request) => {
      if (!request.path.startsWith("/api/v1/chats/"))
        return originalRequest(request);
      boundary.controller.abort();
      return {
        id: chatId,
        scope_type: "workspace",
        workspace_id: "original",
        deleted: false
      };
    });
    const apply = vi.fn();
    await expect(reenter(apply)).rejects.toMatchObject({ status: 412 });
    expect(apply).not.toHaveBeenCalled();
  });

  it("updates the actual legacy-key receipt when its server workspace ID differs", () => {
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    localStorage.removeItem(receiptKey);
    const legacyKey =
      "tldw:research-workspace:migration:tombstone:legacy-original";
    localStorage.setItem(
      legacyKey,
      JSON.stringify({ ...receipt, legacyWorkspaceId: "legacy-original" })
    );
    useWorkspaceStore.setState({
      workspaceId: "original",
      workspaceChatReferenceId: "original"
    });
    useWorkspaceStore
      .getState()
      .saveWorkspaceChatSession("original", empty, owner());
    expect(
      JSON.parse(localStorage.getItem(legacyKey)!).chatReference.serverChatId
    ).toBe(chatId);
    expect(localStorage.getItem(receiptKey)).toBeNull();
  });

  it("does not overwrite a newer hint that arrives during restoration", async () => {
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    localStorage.setItem(
      receiptKey,
      JSON.stringify({
        ...receipt,
        chatReference: { referenceId: "original", serverChatId: chatId }
      })
    );
    let latest = "";
    const originalRequest = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation(async (request) => {
      if (!request.path.startsWith("/api/v1/chats/"))
        return originalRequest(request);
      latest = JSON.stringify({
        ...receipt,
        chatReference: { referenceId: "new-selection", serverChatId: null }
      });
      localStorage.setItem(receiptKey, latest);
      return {
        id: chatId,
        scope_type: "workspace",
        workspace_id: "original",
        deleted: false
      };
    });
    const apply = vi.fn();
    await expect(reenter(apply)).rejects.toThrow("changed during restoration");
    expect(apply).not.toHaveBeenCalled();
    expect(localStorage.getItem(receiptKey)).toBe(latest);
  });

  it("checks synchronous selection retirement before binding and publication", async () => {
    let current = true;
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    delete receipt.serverScopeKey;
    localStorage.setItem(
      receiptKey,
      JSON.stringify({
        ...receipt,
        chatReference: { referenceId: "original", serverChatId: chatId }
      })
    );
    const before = localStorage.getItem(receiptKey);
    const originalRequest = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation(async (request) => {
      if (!request.path.startsWith("/api/v1/chats/"))
        return originalRequest(request);
      current = false;
      return {
        id: chatId,
        scope_type: "workspace",
        workspace_id: "original",
        deleted: false
      };
    });
    const apply = vi.fn();
    await expect(
      restoreReenteredWorkspace({
        signal: new AbortController().signal,
        isCurrent: () => current,
        apply
      })
    ).rejects.toMatchObject({ name: "AbortError" });
    expect(apply).not.toHaveBeenCalled();
    expect(localStorage.getItem(receiptKey)).toBe(before);
  });

  it.each([
    null,
    [],
    { referenceId: "original", serverChatId: {} },
    { referenceId: "x".repeat(257), serverChatId: chatId }
  ])(
    "refuses malformed reference %j without creating a replacement",
    async (chatReference) => {
      const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
      localStorage.setItem(
        receiptKey,
        JSON.stringify({ ...receipt, chatReference })
      );
      const apply = vi.fn();
      await expect(reenter(apply)).rejects.toThrow("reference is invalid");
      expect(apply).not.toHaveBeenCalled();
      expect(
        boundary.request.mock.calls.every(
          ([request]) => request.method === "GET"
        )
      ).toBe(true);
    }
  );

  it("restores a retained empty chat through the exact account-scoped server head", async () => {
    const receipt = JSON.parse(localStorage.getItem(receiptKey)!);
    localStorage.setItem(
      receiptKey,
      JSON.stringify({
        ...receipt,
        chatReference: { referenceId: "original", serverChatId: chatId }
      })
    );
    const originalRequest = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation(async (request) =>
      request.path.startsWith("/api/v1/chats/")
        ? {
            id: chatId,
            scope_type: "workspace",
            workspace_id: "original",
            deleted: false
          }
        : originalRequest(request)
    );
    await expect(reenter()).resolves.toBe(true);
    expect(
      useWorkspaceStore.getState().getWorkspaceChatSession("original")
    ).toEqual(empty);
    expect(boundary.request).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "GET",
        path: `/api/v1/chats/${chatId}?scope_type=workspace&workspace_id=original`,
        servicePromptConfig: expect.objectContaining({
          ...boundary.config,
          expectedUserId: "alice"
        }),
        headers: { "X-TLDW-Expected-User-ID": "alice" }
      })
    );
  });
  it("restores an acknowledged Chat in a fresh canonical Workspace without legacy payloads", async () => {
    localStorage.clear();
    await restoreReenteredWorkspace({
      workspaceId: "original", signal: new AbortController().signal,
      apply: useWorkspaceStore.getState().restoreServerWorkspace,
    });
    useWorkspaceStore.getState().saveWorkspaceChatSession("original", empty, owner());
    const originalRequest = boundary.request.getMockImplementation()!;
    boundary.request.mockImplementation(async (request) =>
      request.path.startsWith("/api/v1/chats/")
        ? { id: chatId, scope_type: "workspace", workspace_id: "original", deleted: false }
        : originalRequest(request));
    useWorkspaceStore.setState({ workspaceChatSessions: {} });
    const apply = vi.fn();
    await restoreReenteredWorkspace({
      workspaceId: "original", signal: new AbortController().signal, apply,
    });
    expect(apply.mock.calls[0][1]).toMatchObject({ serverChatId: chatId, messages: [] });
    expect(localStorage.getItem(receiptKey)).toBeNull();
  });

  it.each(["clear", "undo", "other-account", "changed-hint", "wrong-workspace"])(
    "keeps fresh canonical Chat restoration safe after %s",
    async (change) => {
      localStorage.clear();
      await restoreReenteredWorkspace({
        workspaceId: "original", signal: new AbortController().signal,
        apply: useWorkspaceStore.getState().restoreServerWorkspace,
      });
      const save = useWorkspaceStore.getState().saveWorkspaceChatSession;
      save("original", empty, owner());
      if (change === "clear" || change === "undo")
        save("original", { ...empty, serverChatId: null }, { ...owner(), clear: true });
      if (change === "undo") save("original", empty, owner());
      if (change === "other-account") {
        boundary.scopeKey = "original-bob";
        boundary.userId = "bob";
      }
      const originalRequest = boundary.request.getMockImplementation()!;
      boundary.request.mockImplementation(async (request) => {
        if (!request.path.startsWith("/api/v1/chats/")) return originalRequest(request);
        if (change === "changed-hint")
          save("original", { ...empty, serverChatId: "newer-chat" }, owner());
        return { id: chatId, scope_type: "workspace",
          workspace_id: change === "wrong-workspace" ? "foreign" : "original", deleted: false };
      });
      const apply = vi.fn();
      const restored = restoreReenteredWorkspace({
        workspaceId: "original", signal: new AbortController().signal, apply,
      });
      if (change === "changed-hint" || change === "wrong-workspace") {
        await expect(restored).rejects.toThrow(
          change === "changed-hint" ? "changed during restoration" : "Saved workspace chat");
        expect(apply).not.toHaveBeenCalled();
      } else {
        await expect(restored).resolves.toBe(true);
        expect(apply.mock.calls[0][1]?.serverChatId).toBe(
          change === "clear" ? null : change === "other-account" ? undefined : chatId);
      }
      expect(localStorage.getItem(receiptKey)).toBeNull();
    }
  );

  it.each(["malformed", "oversized", "missing-id"])(
    "refuses a %s canonical Chat hint",
    async (kind) => {
      localStorage.clear();
      await restoreReenteredWorkspace({
        workspaceId: "original", signal: new AbortController().signal,
        apply: useWorkspaceStore.getState().restoreServerWorkspace,
      });
      useWorkspaceStore.getState().saveWorkspaceChatSession("original", empty, owner());
      const key = Object.keys(localStorage).find(key => key.startsWith("tldw:research-workspace:chat-reference:"))!;
      localStorage.setItem(key, kind === "malformed" ? "{" :
        kind === "oversized" ? " ".repeat(4097) : JSON.stringify({ referenceId: "original" }));
      const apply = vi.fn();
      await expect(restoreReenteredWorkspace({
        workspaceId: "original", signal: new AbortController().signal, apply,
      })).rejects.toThrow();
      expect(apply).not.toHaveBeenCalled();
    }
  );

  it("refuses conflicting canonical and migration Chat hints", async () => {
    useWorkspaceStore.setState({ workspaceId: "original", workspaceChatReferenceId: "original" });
    useWorkspaceStore.getState().saveWorkspaceChatSession("original", empty, owner());
    const marker = JSON.parse(localStorage.getItem(receiptKey)!);
    localStorage.setItem(receiptKey, JSON.stringify({
      ...marker, chatReference: { referenceId: "different-reference", serverChatId: null },
    }));
    const apply = vi.fn();
    await expect(reenter(apply)).rejects.toThrow("references conflict");
    expect(apply).not.toHaveBeenCalled();
  });

  it("enrolls an explicitly requested canonical workspace without manufacturing a migration tombstone", async () => {
    localStorage.clear();
    const applied = vi.fn();
    await expect(restoreReenteredWorkspace({
      workspaceId: "original", signal: new AbortController().signal, apply: applied,
    })).resolves.toBe(true);
    expect(applied).toHaveBeenCalledTimes(1);
    expect(hasCanonicalArtifactWorkspace("original", boundary.scopeKey)).toBe(true);
    expect(localStorage.getItem(receiptKey)).toBeNull();
  });

});
