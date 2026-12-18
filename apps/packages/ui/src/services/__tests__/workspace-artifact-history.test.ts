import { beforeEach, describe, expect, it, vi } from "vitest";
import type { WorkspaceArtifactApiResponse } from "@/services/tldw/domains/workspace-api";
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error";
import { useWorkspaceStore } from "@/store/workspace";
import { mapServerArtifactToLocal } from "@/store/workspace-api";
import {
  bindWorkspaceArtifactOrigin,
  canViewStudioHistory,
  hasWorkspaceArtifactOrigin,
} from "@/store/workspace-artifact-codec";
import { loadWorkspaceArtifactHistory } from "../workspace-artifact-history";

const io = vi.hoisted(() => ({ request: vi.fn(), scope: vi.fn() }));
vi.mock("@/services/background-proxy", () => ({
  bgRequest: io.request,
  sanitizeResponseData: (data: unknown) => data,
}));
vi.mock("@/services/service-prompts", () => ({ loadServicePromptSnapshot: io.scope }));

const path = "/api/v1/workspaces/owned/artifacts/server-id/studio-history";
const initial = {
  title: "First",
  content: "First question",
  artifact_type: "quiz",
  content_type: "text/markdown",
  summary: null,
  preview_text: null,
  metadata: {},
  source_ids: ["one"],
  data: { questions: [{ question: "What color?", answer: "Red", sourceMediaId: 11 }] },
};
const current = {
  ...initial,
  title: "Second",
  content: "Second question",
  data: { questions: [{ question: "Where?", answer: "Here", sourceMediaId: 11 }] },
};
const reply = {
  workspace_id: "owned",
  artifact_id: "server-id",
  version: 6,
  versions: [initial, current],
};
const row = (snapshot: typeof current, version: number): WorkspaceArtifactApiResponse => ({
  id: "server-id",
  workspace_id: "owned",
  version,
  title: snapshot.title,
  content: snapshot.content,
  content_type: snapshot.content_type,
  artifact_type: snapshot.artifact_type,
  status: "completed",
  review_state: "draft",
  owner_scope: "user",
  owner_id: "alice",
  created_at: "2026-12-11T20:00:00Z",
  completed_at: null,
  total_cost_usd: null,
  total_tokens: null,
  source_lineage: { sources: [{ sourceId: "one", mediaId: 11 }] },
  version_metadata: {
    workspaceClient: { schemaVersion: 1, id: "display", data: { quizId: 99, ...snapshot.data } },
  },
});
function visible(saved = row(current, 6)) {
  const artifact = bindWorkspaceArtifactOrigin(
    mapServerArtifactToLocal(saved),
    "server:alice",
    "owned",
  );
  useWorkspaceStore.setState({ workspaceId: "owned", generatedArtifacts: [artifact] });
  return artifact;
}

function scope(userId: string) {
  const signal = new AbortController().signal;
  return {
    scopeKey: "server:" + userId,
    requestScope: { config: { serverUrl: "https://owned.test" }, userId },
    scopeSignal: signal,
    scopeInvalidatedSignal: signal,
    release: vi.fn(),
  };
}

describe("conditional Studio history", () => {
  beforeEach(() => {
    io.scope.mockReset().mockResolvedValue(scope("alice"));
    io.request.mockReset();
  });

  it("admits only the scoped read and one-based conditional restore routes", () => {
    expect(isServicePromptRequestPath(path + "?version=6", "GET")).toBe(true);
    expect(isServicePromptRequestPath(path + "/1/restore?version=6", "POST")).toBe(true);
    for (const suffix of [
      "",
      "?version=0",
      "?version=6#x",
      "?version=1&version=2",
      "?version=-1",
      "?version=9007199254740992",
    ]) {
      expect(isServicePromptRequestPath(path + suffix, "GET")).toBe(false);
      expect(isServicePromptRequestPath(path + "/1/restore" + suffix, "POST")).toBe(false);
    }
    expect(isServicePromptRequestPath(path + "?version=1", "POST")).toBe(false);
    expect(isServicePromptRequestPath(path + "/1/restore?version=1", "GET")).toBe(false);
    expect(isServicePromptRequestPath(path + "/0/restore?version=1", "POST")).toBe(false);
    expect(isServicePromptRequestPath(path + "/9007199254740992/restore?version=1", "POST")).toBe(
      false,
    );
  });

  it.each([
    ["mindmap", { mermaid: "mindmap\n  Rock" }],
    ["data_table", { table: { headers: ["Name"], rows: [["Granite"]] } }],
    ["timeline", {}],
  ] as const)("restores the saved %s text and data", async (artifact_type, data) => {
    const earlier = { ...initial, artifact_type, data };
    const latest = { ...current, artifact_type, data: {} };
    const native = (version: number, content: string, payload: object) => ({
      ...row(current, version),
      title: version === 6 ? current.title : initial.title,
      artifact_type,
      content,
      version_metadata: { workspaceClient: { schemaVersion: 1, id: "display", data: payload } },
    });
    const artifact = visible(native(6, latest.content, {}));
    io.request
      .mockResolvedValueOnce({ ...reply, versions: [earlier, latest] })
      .mockResolvedValueOnce(native(7, earlier.content, data));
    const history = await loadWorkspaceArtifactHistory("owned", artifact);
    const restored = await history.restore(1);
    expect(restored.content).toBe(initial.content);
    expect(restored.data ?? {}).toEqual(data);
  });

  it("restores by saved position on the original native revision without rewriting study records", async () => {
    const artifact = visible();
    io.request.mockResolvedValueOnce(reply).mockResolvedValueOnce(row(initial, 7));
    const history = await loadWorkspaceArtifactHistory("owned", artifact);
    expect(history.versions).toEqual([initial, current]);
    const scoped = {
      headers: { "X-TLDW-Expected-User-ID": "alice" },
      servicePromptConfig: { serverUrl: "https://owned.test", expectedUserId: "alice" },
    };
    expect(io.request.mock.calls[0][0]).toMatchObject({
      ...scoped,
      method: "GET",
      path: path + "?version=6",
    });
    for (const invalid of [0, 1.5, 2, 3, NaN])
      await expect(history.restore(invalid)).rejects.toThrow();
    expect(io.request).toHaveBeenCalledOnce();
    const restored = await history.restore(1);
    expect(io.request.mock.calls[1][0]).toMatchObject({
      ...scoped,
      method: "POST",
      path: path + "/1/restore?version=6",
    });
    expect(io.request.mock.calls[1][0]).not.toHaveProperty("body");
    expect(restored).toMatchObject({
      id: "display",
      workspaceArtifactId: "server-id",
      workspaceArtifactVersion: 7,
      title: "First",
      sourceLineage: [{ sourceId: "one", mediaId: 11 }],
      data: { quizId: 99, questions: [{ question: "What color?", answer: "Red" }] },
    });
    expect(hasWorkspaceArtifactOrigin(restored, "server:alice", "owned")).toBe(true);
    expect(useWorkspaceStore.getState().generatedArtifacts).toEqual([restored]);
    await expect(history.restore(1)).rejects.toThrow();
    expect(io.request).toHaveBeenCalledTimes(2);
  });

  it("restricts history to saved personal drafts with verified origins", async () => {
    const draft = visible();
    for (const invalid of [
      JSON.parse(JSON.stringify(draft)),
      { ...draft, reviewStatus: "accepted" },
      { ...draft, removedFromStudio: true },
      { ...draft, redaction: { redactedFields: ["content"] } },
      { ...draft, ownerScope: "team" },
      { ...draft, projectId: "project" },
      { ...draft, workspaceArtifactVersion: 0 },
      { ...draft, workspaceArtifactId: undefined },
      { ...draft, errorMessage: "Unsaved" },
      { ...draft, status: "failed" },
      { ...draft, type: "slides", presentationId: "native", presentationVersion: 5 },
      { ...draft, type: "mindmap", content: "" },
      { ...draft, type: "audio_overview", audioFormat: "browser" },
    ]) {
      expect(canViewStudioHistory(invalid)).toBe(false);
    }
    for (const artifact_type of [
      "summary",
      "report",
      "compare_sources",
      "flashcards",
      "quiz",
      "mindmap",
      "timeline",
      "data_table",
    ]) {
      expect(canViewStudioHistory(visible({ ...row(current, 6), artifact_type }))).toBe(true);
    }
    await expect(
      loadWorkspaceArtifactHistory("owned", visible({ ...row(current, 6), owner_id: "bob" })),
    ).rejects.toThrow();
    await expect(loadWorkspaceArtifactHistory("elsewhere", visible())).rejects.toThrow();
    expect(io.request).not.toHaveBeenCalled();
  });

  it("offers history for ready native media jobs before a synced file replaces them", () => {
    const draft = visible();
    const ready = { status: "ready", id: 2, fileId: 2 };
    expect(
      canViewStudioHistory({
        ...draft,
        type: "video_overview",
        exportRefs: [{ ...ready, format: "mp4" }],
      }),
    ).toBe(true);
    expect(
      canViewStudioHistory({
        ...draft,
        type: "infographic",
        exportRefs: [{ ...ready, format: "png" }],
      }),
    ).toBe(true);
    expect(
      canViewStudioHistory({
        ...draft,
        type: "audio_overview",
        audioFormat: "wav",
        exportRefs: [{ ...ready, sourceType: "storage_file", format: "wav" }],
      }),
    ).toBe(true);
    expect(
      canViewStudioHistory({
        ...draft,
        type: "video_overview",
        exportRefs: [{ ...ready, id: 3, format: "mp4" }],
      }),
    ).toBe(false);
  });

  it("does not issue a second write for an earlier version identical to the current draft", async () => {
    io.request.mockResolvedValueOnce({ ...reply, versions: [current, initial, current] });
    const history = await loadWorkspaceArtifactHistory("owned", visible());
    await expect(history.restore(1)).rejects.toThrow();
    expect(io.request).toHaveBeenCalledOnce();
  });

  it("does not restore into another account after a successful preview", async () => {
    io.request.mockResolvedValueOnce(reply);
    const history = await loadWorkspaceArtifactHistory("owned", visible());
    io.scope.mockResolvedValueOnce(scope("bob"));
    await expect(history.restore(1)).rejects.toThrow();
    expect(io.request).toHaveBeenCalledOnce();
  });

  it.each([
    { workspace_id: "other" },
    { artifact_id: "other" },
    { version: 7 },
    { versions: [] },
    { versions: [initial, { ...current, title: "Changed" }] },
    { versions: [{ ...initial, artifact_type: "flashcards" }, current] },
    { versions: [{ ...initial, data: { questions: [{ question: "Missing answer" }] } }, current] },
    {
      versions: [
        { ...initial, metadata: { sourceDetails: [{ title: "A" }, { title: "B" }] } },
        current,
      ],
    },
    { versions: [{ ...initial, source_ids: ["one", "one"] }, current] },
    { versions: [{ ...initial, content_type: "text/html" }, current] },
    { versions: [initial, initial, current] },
  ])("does not show unrelated or malformed history %#", async (patch) => {
    io.request.mockResolvedValueOnce({ ...reply, ...patch });
    await expect(loadWorkspaceArtifactHistory("owned", visible())).rejects.toThrow();
  });

  it.each([
    { id: "other" },
    { workspace_id: "other" },
    { version: 6 },
    { owner_id: "bob" },
    { review_state: "accepted" },
    { content: "Wrong answer" },
    { source_lineage: {} },
    { version_metadata: row(current, 6).version_metadata },
  ])("leaves the open card untouched on mismatched restore receipt %#", async (patch) => {
    const artifact = visible();
    io.request.mockResolvedValueOnce(reply).mockResolvedValueOnce({ ...row(initial, 7), ...patch });
    const history = await loadWorkspaceArtifactHistory("owned", artifact);
    await expect(history.restore(1)).rejects.toThrow();
    expect(useWorkspaceStore.getState().generatedArtifacts[0]).toBe(artifact);
  });

  it("ignores a late response after an intervening edit, even if the local ID is reused", async () => {
    io.request.mockResolvedValueOnce(reply);
    const history = await loadWorkspaceArtifactHistory("owned", visible());
    io.request.mockImplementationOnce(async () => {
      visible(row(current, 8));
      return row(initial, 7);
    });
    await expect(history.restore(1)).rejects.toThrow();
    expect(io.request.mock.calls[1][0].abortSignal.aborted).toBe(true);
    expect(useWorkspaceStore.getState().generatedArtifacts[0].workspaceArtifactVersion).toBe(8);
  });

  it.each([
    ["audio_overview", "mp3", "audio/mpeg"],
    ["video_overview", "mp4", "video/mp4"],
    ["infographic", "png", "image/png"],
    ["slides", "pdf", "application/pdf"],
    ["slides", "pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"],
  ])(
    "replaces the %s %s descriptor only after the server confirms the original",
    async (artifact_type, extension, mime_type) => {
      const file = {
        display_name: "Output." + extension,
        mime_type,
        size_bytes: 54,
        sha256: "a".repeat(64),
      };
      const changed = { ...file, sha256: "b".repeat(64) };
      const snapshot = {
        ...initial,
        artifact_type,
        content: "",
        content_type: mime_type,
        data: {},
        file,
      };
      const saved = (studioFile: typeof file, version: number) => ({
        ...row(initial, version),
        artifact_type,
        content: null,
        content_type: mime_type,
        version_metadata: {
          studioFile,
          workspaceClient: { schemaVersion: 1, id: "display", data: {} },
        },
      });
      const artifact = visible(saved(changed, 6));
      expect(canViewStudioHistory(artifact)).toBe(true);
      io.request
        .mockResolvedValueOnce({ ...reply, versions: [snapshot, { ...snapshot, file: changed }] })
        .mockResolvedValueOnce(saved(changed, 7))
        .mockResolvedValueOnce(saved(file, 7));
      const history = await loadWorkspaceArtifactHistory("owned", artifact);
      await expect(history.restore(1)).rejects.toThrow();
      expect(useWorkspaceStore.getState().generatedArtifacts[0]).toBe(artifact);
      expect((await history.restore(1)).versionMetadata?.studioFile).toEqual(file);
    },
  );
});
