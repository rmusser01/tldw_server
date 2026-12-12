import { createHash } from "node:crypto";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { isServicePromptRequestPath } from "@/services/tldw/service-prompt-scope-error";
import type { WorkspaceArtifactApiResponse } from "@/services/tldw/domains/workspace-api";
import { useWorkspaceStore } from "@/store/workspace";
import {
  bindWorkspaceArtifactOrigin,
  hasWorkspaceArtifactOrigin,
} from "@/store/workspace-artifact-codec";
import { mapServerArtifactToLocal } from "@/store/workspace-api";
import { rememberCanonicalArtifactWorkspace } from "../workspace-artifact-persistence";
import {
  canEditStudioProject,
  loadWorkspaceArtifactProject,
  saveWorkspaceArtifactProject,
} from "../workspace-artifact-project";

import * as deck from "../workspace-artifact-deck";

const imageFile = new File(["GIF89aimage"], "map.gif", { type: "image/gif" });
const audioFile = new File(["RIFF1234WAVEaudio"], "voice.wav", { type: "audio/x-wav" });
const digest = (data: string) => createHash("sha256").update(data).digest("hex");
const imageId = "sha256:" + digest("GIF89aimage");
const audioId = "sha256:" + digest("RIFF1234WAVEaudio");
const signal = new AbortController().signal;

describe("editable slide files", () => {
  it("moves all links with the slide, retains metadata and discards media after its last use", async () => {
    const image = await deck.prepareStudioMedia(imageFile, "image");
    const audio = await deck.prepareStudioMedia(audioFile, "audio");
    const project = deck.newStudioProject("Field day");
    project.theme = "mist";
    project.description = "Trip";
    project.slides.push({ ...deck.newStudioSlide(), content: "Second" });
    let linked = deck.changeStudioSlideMedia(project, 0, "image", image);
    linked = deck.changeStudioSlideMedia(linked, 0, "audio", audio);
    linked = deck.changeStudioSlideMedia(linked, 1, "image", image);
    expect(project.assets).toBeUndefined();
    expect(Object.keys(linked.assets!)).toEqual([imageId, audioId]);
    expect(deck.studioMediaUrl(linked, 0, "image", 0)).toBe(
      "data:image/gif;base64,R0lGODlhaW1hZ2U=",
    );
    expect(deck.studioMediaUrl(linked, 0, "audio")).toBe(
      "data:audio/wav;base64,UklGRjEyMzRXQVZFYXVkaW8=",
    );
    const first = linked.slides[0];
    first.layout = "cover";
    first.speaker_notes = "Now listen";
    Object.assign(first.metadata!.images![0], { width: 25, height: 22, alt: "Map" });
    Object.assign(first.metadata!.studio!, {
      transition: "zoom",
      timing_mode: "manual",
      manual_duration_ms: 8800,
    });
    first.metadata!.studio!.audio!.duration_ms = 500;
    const unlinked = deck.changeStudioSlideMedia(linked, 1, "image", null, 0);
    expect(unlinked.assets![imageId]).toBeDefined();
    const moved = { ...unlinked, slides: [...unlinked.slides].reverse() };
    const body = await deck.encodeStudioProject(moved, signal);
    const file = new Blob([body], { type: "application/json" });
    const reopened = await deck.readStudioProject(file, signal);
    expect(reopened).toMatchObject({
      theme: "mist",
      description: "Trip",
      slides: [
        { order: 0, content: "Second" },
        { ...first, order: 1 },
      ],
    });
    expect((await deck.readStoredDeck(file, signal)).media.size).toBe(2);
    const sameImage = deck.changeStudioSlideMedia(reopened, 1, "image", image, 0);
    const unchanged = deck.changeStudioSlideMedia(sameImage, 1, "audio", audio);
    expect(unchanged.slides[1].metadata).toEqual(first.metadata);
    const silent = deck.changeStudioSlideMedia(reopened, 1, "audio", null);
    expect(silent.assets![audioId]).toBeUndefined();
    expect(silent.slides[1].metadata!.studio).toEqual({
      transition: "zoom",
      timing_mode: "manual",
      manual_duration_ms: 8800,
    });
    const trimmed = { ...silent, slides: silent.slides.slice(0, 1) };
    expect(JSON.parse(await deck.encodeStudioProject(trimmed, signal))).not.toHaveProperty(
      "assets",
    );
  });

  it("changes only the selected image and refuses an eleventh image", async () => {
    const image = await deck.prepareStudioMedia(imageFile, "image");
    const other = await deck.prepareStudioMedia(new File(["GIF87anew"], "new.gif"), "image");
    let project = deck.newStudioProject();
    for (let i = 0; i < 10; i++) project = deck.changeStudioSlideMedia(project, 0, "image", image);
    expect(() => deck.changeStudioSlideMedia(project, 0, "image", other)).toThrow();
    const changed = deck.changeStudioSlideMedia(project, 0, "image", other, 3);
    const after = deck.changeStudioSlideMedia(changed, 0, "image", null, 0);
    expect(after.slides[0].metadata!.images).toHaveLength(9);
    expect(deck.studioMediaUrl(after, 0, "image", 2)).toBe("data:image/gif;base64,R0lGODdhbmV3");
    expect(deck.studioMediaUrl(after, 0, "image", 3)).toBe(
      deck.studioMediaUrl(project, 0, "image", 0),
    );
  });

  it("assigns contiguous positions after moving slides whose original order was implicit", async () => {
    const file = new Blob(
      [JSON.stringify({ title: "A", slides: [{ content: "a" }, { content: "b" }] })],
      { type: "application/json" },
    );
    const project = await deck.readStudioProject(file, signal);
    project.slides.reverse();
    const body = await deck.encodeStudioProject(project, signal);
    expect(JSON.parse(body).slides).toEqual([
      { content: "b", order: 0 },
      { content: "a", order: 1 },
    ]);
  });

  it("blocks invalid, mislabeled, wrong-kind and oversized files before linking", async () => {
    await expect(
      deck.prepareStudioMedia(new File(["fake"], "map.gif", { type: "image/gif" }), "image"),
    ).rejects.toThrow();
    await expect(
      deck.prepareStudioMedia(new File(["GIF89a"], "map.png", { type: "image/png" }), "image"),
    ).rejects.toThrow();
    await expect(deck.prepareStudioMedia(audioFile, "image")).rejects.toThrow();
    await expect(
      deck.prepareStudioMedia(
        new File(["GIF89a", new Uint8Array(5 * 1024 * 1024)], "big.gif"),
        "image",
      ),
    ).rejects.toThrow();
  });

  it("revalidates the complete deck before transmission", async () => {
    const project = deck.changeStudioSlideMedia(
      deck.newStudioProject(),
      0,
      "image",
      await deck.prepareStudioMedia(imageFile, "image"),
    );
    await expect(deck.encodeStudioProject({ ...project, assets: {} }, signal)).rejects.toThrow();
    await expect(deck.encodeStudioProject({ ...project, slides: [] }, signal)).rejects.toThrow();
    await expect(
      deck.encodeStudioProject({ ...project, description: "é".repeat(2100000) }, signal),
    ).rejects.toThrow();
    project.assets![imageId].data_b64 = "R0lGODdhbmV3";
    await expect(deck.encodeStudioProject(project, signal)).rejects.toThrow(/checksum/);
  });
});

describe("scoped file updates", () => {
  const base = "/api/v1/workspaces/owned/artifacts/deck/file";
  it("allows only a versioned JSON file write", () => {
    expect(isServicePromptRequestPath(base + "?version=0&filename=Presentation.json", "PUT")).toBe(
      true,
    );
    expect(isServicePromptRequestPath(base + "?version=9&filename=Saved%20draft.json", "PUT")).toBe(
      true,
    );
    for (const query of [
      "filename=Draft.json",
      "version=4",
      "version=1&version=2&filename=Draft.json",
      "version=-1&filename=Draft.json",
      "version=2&filename=audio.wav",
      "version=2&filename=..%2Fx.json",
      "version=2&filename=x.json&filename=y.json",
      "version=1&filename=x.json#extra",
    ]) {
      expect(isServicePromptRequestPath(base + "?" + query, "PUT")).toBe(false);
    }
  });
});

const io = vi.hoisted(() => ({
  request: vi.fn(),
  scope: vi.fn(),
  account: new Set<(retired: boolean) => void>(),
}));
vi.mock("@/services/background-proxy", () => ({
  bgRequest: io.request,
  sanitizeResponseData: (data: unknown) => data,
}));
vi.mock("@/services/service-prompts", () => ({ loadServicePromptSnapshot: io.scope }));
vi.mock("@/services/chat-account-boundary", () => ({
  watchChatAccountChanges: (listener: (retired: boolean) => void) => {
    io.account.add(listener);
    return () => io.account.delete(listener);
  },
}));

const pinned: WorkspaceArtifactApiResponse = {
  id: "canonical",
  workspace_id: "owned",
  artifact_type: "slides",
  version: 6,
  title: "Card label",
  status: "completed",
  review_state: "draft",
  content: "Companion text",
  created_at: "2026-12-11T20:00:00Z",
  completed_at: null,
  total_cost_usd: null,
  total_tokens: null,
  source_lineage: { sources: [{ sourceId: "one", mediaId: 1 }] },
  version_metadata: {
    workspaceClient: {
      schemaVersion: 1,
      id: "display",
      presentationId: "native",
      presentationVersion: 3,
    },
  },
};
const uploaded = (
  body: string,
  row = pinned,
  name = "Presentation.json",
): WorkspaceArtifactApiResponse => ({
  ...row,
  version: row.version + 1,
  version_metadata: {
    workspaceClient: {
      schemaVersion: 1,
      id: row.id === "canonical" ? "display" : row.id,
      data: {},
    },
    studioFile: {
      mime_type: "application/json",
      display_name: name,
      size_bytes: new TextEncoder().encode(body).length,
      sha256: digest(body),
    },
  },
});
const visible = (row = pinned) => {
  const artifact = bindWorkspaceArtifactOrigin(
    mapServerArtifactToLocal(row),
    "server:alice",
    "owned",
  );
  useWorkspaceStore.setState({ workspaceId: "owned", generatedArtifacts: [artifact] });
  return artifact;
};
const file = (body: string) => ({
  ok: true,
  headers: { "Content-Type": "application/json" },
  data: Uint8Array.from(new TextEncoder().encode(body)).buffer,
});
const deckText = JSON.stringify({ title: "Talk", slides: [{ order: 2, content: "Content" }] });

describe("workspace presentation revisions", () => {
  beforeEach(() => {
    rememberCanonicalArtifactWorkspace("owned", "server:alice");
    io.request.mockReset();
    io.scope.mockReset().mockResolvedValue({
      scopeKey: "server:alice",
      requestScope: { config: { serverUrl: "https://owned.test" }, userId: "alice" },
      scopeSignal: signal,
      scopeInvalidatedSignal: signal,
      release: vi.fn(),
    });
    useWorkspaceStore.setState({ workspaceId: "owned", generatedArtifacts: [] });
  });

  it("creates an authenticated card atomically and reopens the acknowledged revision from the store", async () => {
    const project = deck.newStudioProject("Résumé");
    project.slides[0].content = "A";
    io.request.mockImplementationOnce(async ({ body, path }) =>
      uploaded(body, { ...pinned, id: path.split("/")[6], version: 0, title: "Résumé" }),
    );
    const saved = await saveWorkspaceArtifactProject("owned", null, project);
    expect(saved.workspaceArtifactId).toMatch(
      /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/,
    );
    const { body } = io.request.mock.calls[0][0];
    expect(JSON.parse(body)).toEqual({
      title: "Résumé",
      slides: [{ order: 0, title: "", content: "A", speaker_notes: "" }],
    });
    expect(io.request.mock.calls[0][0]).toMatchObject({
      method: "PUT",
      path:
        "/api/v1/workspaces/owned/artifacts/" +
        saved.id +
        "/file?version=0&filename=Presentation.json",
      headers: { "Content-Type": "application/octet-stream", "X-TLDW-Expected-User-ID": "alice" },
      servicePromptConfig: { serverUrl: "https://owned.test", expectedUserId: "alice" },
    });
    expect(useWorkspaceStore.getState().generatedArtifacts[0]).toBe(saved);
    expect(hasWorkspaceArtifactOrigin(saved, "server:alice", "owned")).toBe(true);
    io.request.mockResolvedValueOnce(file(body));
    const reopened = await loadWorkspaceArtifactProject("owned", saved);
    expect(reopened).toMatchObject({ title: "Résumé", slides: [{ content: "A" }] });
    expect(io.request.mock.calls[1][0].path).toBe(
      "/api/v1/workspaces/owned/artifacts/" + saved.id + "/file?version=1",
    );
    io.request.mockResolvedValueOnce(file(body.replace("Résumé", "résumé")));
    await expect(loadWorkspaceArtifactProject("owned", saved)).rejects.toThrow(/checksum/);
  });

  it("loads the pinned source through its card and replaces it without retaining stale specialist handles", async () => {
    const original = visible();
    expect(canEditStudioProject(original)).toBe(true);
    io.request.mockResolvedValueOnce(file(deckText));
    const project = await loadWorkspaceArtifactProject("owned", original);
    expect(io.request.mock.calls[0][0]).toMatchObject({
      method: "GET",
      path: "/api/v1/workspaces/owned/artifacts/canonical/file?version=6",
      maxResponseBytes: 134217728,
      headers: { "X-TLDW-Expected-User-ID": "alice" },
    });
    project.slides[0].content = "Revised";
    io.request.mockImplementationOnce(async ({ body }) => uploaded(body));
    const updated = await saveWorkspaceArtifactProject("owned", original, project);
    expect(JSON.parse(io.request.mock.calls[1][0].body).slides[0]).toEqual({
      order: 2,
      content: "Revised",
    });
    expect(updated).toMatchObject({
      id: "display",
      workspaceArtifactId: "canonical",
      workspaceArtifactVersion: 7,
      title: "Card label",
      content: "Companion text",
      sourceLineage: [{ sourceId: "one", mediaId: 1 }],
    });
    expect(updated.presentationId).toBeUndefined();
    expect(useWorkspaceStore.getState().generatedArtifacts).toEqual([updated]);
    await expect(saveWorkspaceArtifactProject("owned", original, project)).rejects.toThrow();
    expect(io.request).toHaveBeenCalledTimes(2);
  });

  it("rejects attachments, stale copies and unverified workspaces without network access", async () => {
    const original = visible();
    io.request.mockResolvedValueOnce(file(deckText));
    const project = await loadWorkspaceArtifactProject("owned", original);
    io.request.mockClear();
    const pdf = {
      ...original,
      versionMetadata: {
        studioFile: {
          mime_type: "application/pdf",
          display_name: "Slide.pdf",
          size_bytes: 1,
          sha256: digest("a"),
        },
      },
    };
    for (const item of [
      pdf,
      { ...original, presentationVersion: 0 },
      { ...original, reviewStatus: "accepted" as const },
      JSON.parse(JSON.stringify(original)),
    ])
      expect(canEditStudioProject(item)).toBe(false);
    await expect(loadWorkspaceArtifactProject("owned", { ...original })).rejects.toThrow();
    rememberCanonicalArtifactWorkspace("owned", "server:bob");
    await expect(
      saveWorkspaceArtifactProject("owned", null, deck.newStudioProject()),
    ).rejects.toThrow();
    await expect(saveWorkspaceArtifactProject("owned", original, project)).rejects.toThrow();
    expect(io.request).not.toHaveBeenCalled();
  });

  it.each(["account", "workspace", "replacement", "version", "unmount"] as const)(
    "discards a late acknowledgment following %s changes",
    async (kind) => {
      const original = visible();
      io.request.mockResolvedValueOnce(file(deckText));
      const project = await loadWorkspaceArtifactProject("owned", original);
      io.request.mockClear();
      const controller = new AbortController();
      io.request.mockImplementationOnce(async ({ body }) => {
        if (kind === "account") io.account.forEach((stop) => stop(true));
        if (kind === "workspace") {
          useWorkspaceStore.setState({ workspaceId: "other" });
          useWorkspaceStore.setState({ workspaceId: "owned" });
        }
        if (kind === "replacement") visible();
        if (kind === "version") {
          original.workspaceArtifactVersion = 9;
          useWorkspaceStore.setState({ generatedArtifacts: [original] });
        }
        if (kind === "unmount") controller.abort();
        return uploaded(body);
      });
      await expect(
        saveWorkspaceArtifactProject("owned", original, project, controller.signal),
      ).rejects.toThrow();
      expect(io.request.mock.calls[0][0].abortSignal.aborted).toBe(true);
      expect(useWorkspaceStore.getState().generatedArtifacts[0].workspaceArtifactVersion).not.toBe(
        7,
      );
      expect(io.account.size).toBe(0);
    },
  );

  it("preserves the version and filename and never publishes a mismatched acknowledgment", async () => {
    const original = visible(uploaded(deckText, pinned, "My talk.json"));
    io.request.mockResolvedValueOnce(file(deckText));
    const project = await loadWorkspaceArtifactProject("owned", original);
    project.title = "Revised";
    io.request.mockImplementationOnce(async ({ body }) =>
      uploaded(body + " ", { ...pinned, version: 7 }, "My talk.json"),
    );
    await expect(saveWorkspaceArtifactProject("owned", original, project)).rejects.toThrow();
    expect(io.request.mock.calls[1][0].path).toBe(
      "/api/v1/workspaces/owned/artifacts/canonical/file?version=7&filename=My%20talk.json",
    );
    expect(useWorkspaceStore.getState().generatedArtifacts[0]).toBe(original);
  });

  it("keeps the version read by the editor even if the visible card is mutated in place", async () => {
    const original = visible();
    io.request.mockResolvedValueOnce(file(deckText));
    const project = await loadWorkspaceArtifactProject("owned", original);
    useWorkspaceStore.setState({ generatedArtifacts: [] });
    await expect(saveWorkspaceArtifactProject("owned", null, project)).rejects.toThrow();
    useWorkspaceStore.setState({ generatedArtifacts: [original] });
    original.workspaceArtifactVersion = 7;
    await expect(
      saveWorkspaceArtifactProject("owned", original, { ...project, title: "Revised" }),
    ).rejects.toThrow();
    expect(io.request).toHaveBeenCalledTimes(1);
  });

  it("recovers a lost acknowledgment using the exact workspace, identifier, version and checksum", async () => {
    const project = deck.newStudioProject("Field trip");
    let stored: WorkspaceArtifactApiResponse;
    io.request.mockImplementationOnce(async ({ path, body }) => {
      stored = uploaded(body, {
        ...pinned,
        id: path.split("/")[6],
        version: 0,
        title: "Field trip",
      });
      throw new Error("Network unavailable");
    });
    io.request.mockImplementationOnce(async () => [stored]);
    const saved = await saveWorkspaceArtifactProject("owned", null, { ...project });
    expect(saved.workspaceArtifactId).toBe(stored!.id);
    expect(io.request.mock.calls.map(([request]) => request.method)).toEqual(["PUT", "GET"]);
    expect(useWorkspaceStore.getState().generatedArtifacts[0]).toBe(saved);
  });

  it("does not overwrite a newer server revision after a conflict", async () => {
    const original = visible();
    io.request.mockResolvedValueOnce(file(deckText));
    const project = await loadWorkspaceArtifactProject("owned", original);
    io.request.mockRejectedValueOnce(Object.assign(new Error("stale"), { status: 409 }));
    io.request.mockResolvedValueOnce([uploaded(deckText + " ")]);
    await expect(saveWorkspaceArtifactProject("owned", original, project)).rejects.toThrow();
    expect(io.request.mock.calls.filter(([request]) => request.method === "PUT")).toHaveLength(1);
    expect(useWorkspaceStore.getState().generatedArtifacts[0]).toBe(original);
  });
});
