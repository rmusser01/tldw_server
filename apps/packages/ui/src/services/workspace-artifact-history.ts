import { z } from "zod";
import { bgRequest } from "@/services/background-proxy";
import { requestScopeFields } from "@/services/tldw/domains/service-prompts";
import type { WorkspaceArtifactApiResponse } from "@/services/tldw/domains/workspace-api";
import { useWorkspaceStore } from "@/store/workspace";
import { mapServerArtifactToLocal } from "@/store/workspace-api";
import {
  bindWorkspaceArtifactOrigin,
  canViewStudioHistory,
  getStoredWorkspaceFileRef,
  sameWorkspaceArtifactPayload,
} from "@/store/workspace-artifact-codec";
import type { GeneratedArtifact } from "@/types/workspace";
import { withWorkspaceFileAccess } from "./workspace-artifact-audio";

// The server bounds prior snapshots separately from the live draft.
const MAX_PRIOR_VERSIONS = 4096;
const HISTORY_TIMEOUT_MS = 120_000;
const text = z.string().min(1);
const sourceDetail = z.strictObject({
  title: z.string().optional(),
  label: z.string().optional(),
  sourceType: z.string().optional(),
  coverageNotes: z.string().optional(),
  citationCount: z.int().nonnegative().optional(),
});
const snapshot = z.strictObject({
  artifact_type: text,
  title: text,
  content: z.string(),
  content_type: text,
  preview_text: z.string().nullable(),
  summary: z.string().nullable(),
  source_ids: z.array(text),
  metadata: z.strictObject({
    sourceDetails: z.array(sourceDetail).optional(),
    sourceCoverage: z.record(z.string(), z.unknown()).optional(),
  }),
  data: z.strictObject({
    sourceMediaIds: z.array(z.int().positive()).optional(),
    mermaid: text.optional(),
    table: z
      .strictObject({
        headers: z.array(text).min(1).max(4096),
        rows: z.array(z.array(z.string()).max(4096)).min(1).max(4096),
      })
      .refine(({ headers, rows }) => rows.every((row) => row.length === headers.length))
      .optional(),
    flashcards: z
      .array(z.strictObject({ front: text, back: text }))
      .min(1)
      .optional(),
    questions: z
      .array(
        z.strictObject({
          question: text,
          answer: text,
          options: z.array(text).optional(),
          explanation: z.string().nullish(),
          sourceMediaId: z.int().positive().nullish(),
        }),
      )
      .min(1)
      .optional(),
  }),
  file: z
    .strictObject({
      display_name: text,
      mime_type: text,
      size_bytes: z.int().positive(),
      sha256: text,
    })
    .optional(),
});

export type StudioSnapshot = z.infer<typeof snapshot>;

export interface StudioHistory {
  versions: readonly StudioSnapshot[];
  restore: (number: number, signal?: AbortSignal) => Promise<GeneratedArtifact>;
}

function parseVersions(raw: unknown, artifact: GeneratedArtifact) {
  const versions = z
    .array(snapshot)
    .min(1)
    .max(MAX_PRIOR_VERSIONS + 1)
    .parse(raw);
  const { type } = artifact;
  const fileExpected = ["audio_overview", "video_overview", "infographic", "slides"].includes(type);
  for (const [index, item] of versions.entries()) {
    const { source_ids, metadata, file } = item;
    if (
      item.artifact_type !== type ||
      Boolean(file) !== fileExpected ||
      (item.data.mermaid && type !== "mindmap") ||
      (item.data.table && type !== "data_table") ||
      (item.data.flashcards && type !== "flashcards") ||
      (item.data.questions && type !== "quiz") ||
      (!file && !item.content.trim()) ||
      !["text/markdown", "text/plain", "application/json", file?.mime_type].includes(
        item.content_type,
      ) ||
      new Set(source_ids).size !== source_ids.length ||
      (metadata.sourceDetails && metadata.sourceDetails.length !== source_ids.length) ||
      (index > 0 && sameWorkspaceArtifactPayload(item, versions[index - 1]))
    )
      throw new Error("Invalid Studio version.");
    if (
      file &&
      getStoredWorkspaceFileRef({ ...artifact, versionMetadata: { studioFile: file } }).format ===
        "json"
    )
      throw new Error("Open a structured presentation in the editor.");
  }
  const current = versions[versions.length - 1];
  if (
    !matchesDraft(current, artifact) ||
    (artifact.versionMetadata?.studioFile &&
      !sameWorkspaceArtifactPayload(current.file, artifact.versionMetadata.studioFile))
  )
    throw new Error("The saved draft changed. Reopen the output.");
  return versions;
}

function matchesDraft(item: StudioSnapshot, artifact: GeneratedArtifact) {
  return (
    item.artifact_type === artifact.type &&
    item.title === artifact.title &&
    item.content === (artifact.content ?? "") &&
    item.content_type === artifact.contentType &&
    (item.summary || undefined) === artifact.summary &&
    (item.preview_text || undefined) === artifact.previewText &&
    (["questions", "flashcards", "sourceMediaIds", "mermaid", "table"] as const).every((key) =>
      sameWorkspaceArtifactPayload(item.data[key], artifact.data?.[key]),
    )
  );
}

/** Bind the ordinal to the original server revision, even after browsing an older snapshot. */
export async function loadWorkspaceArtifactHistory(
  workspaceId: string,
  artifact: GeneratedArtifact,
  signal?: AbortSignal,
): Promise<StudioHistory> {
  const { workspaceArtifactId: id, workspaceArtifactVersion: version, type } = artifact;
  if (!workspaceId || workspaceId !== workspaceId.trim() || !id || !version || !canViewStudioHistory(artifact))
    throw new Error("Open a saved Studio draft to view its history.");
  const path =
    `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/artifacts/${encodeURIComponent(id)}/studio-history` as const;
  const isCurrent = () =>
    canViewStudioHistory(artifact) &&
    artifact.workspaceArtifactId === id &&
    artifact.workspaceArtifactVersion === version &&
    artifact.type === type &&
    !useWorkspaceStore
      .getState()
      .generatedArtifacts.some(
        (other) =>
          other !== artifact && (other.workspaceArtifactId === id || other.id === artifact.id),
      );

  const versions = await withWorkspaceFileAccess(
    artifact,
    { workspaceId, signal, isCurrent },
    HISTORY_TIMEOUT_MS,
    async ({ scope, signal, assertCurrent, timeoutMs }) => {
      const { userId } = scope.requestScope;
      if (userId != null && artifact.ownerId && artifact.ownerId !== String(userId))
        throw new Error("Open this draft in the owner's account.");
      const result = await bgRequest<{
        workspace_id: string;
        artifact_id: string;
        version: number;
        versions: unknown;
      }>({
        path: `${path}?version=${version}`,
        method: "GET",
        ...requestScopeFields(scope.requestScope),
        abortSignal: signal,
        timeoutMs: timeoutMs(),
      });
      assertCurrent();
      if (
        result.workspace_id !== workspaceId ||
        result.artifact_id !== id ||
        result.version !== version
      )
        throw new Error("The saved draft changed. Reopen the output.");
      const versions = parseVersions(result.versions, artifact);
      assertCurrent();
      return versions;
    },
  );

  return {
    versions,
    async restore(number, signal) {
      if (
        !Number.isInteger(number) ||
        number < 1 ||
        number >= versions.length ||
        sameWorkspaceArtifactPayload(versions[number - 1], versions[versions.length - 1])
      )
        throw new Error("Select an earlier saved version.");
      const selected = versions[number - 1];
      return withWorkspaceFileAccess(
        artifact,
        { workspaceId, signal, isCurrent },
        HISTORY_TIMEOUT_MS,
        async ({ scope, signal, assertCurrent, timeoutMs }) => {
          const row = await bgRequest<WorkspaceArtifactApiResponse>({
            path: `${path}/${number}/restore?version=${version}`,
            method: "POST",
            ...requestScopeFields(scope.requestScope),
            abortSignal: signal,
            timeoutMs: timeoutMs(),
          });
          assertCurrent();
          const saved = bindWorkspaceArtifactOrigin(
            mapServerArtifactToLocal(row),
            scope.scopeKey,
            workspaceId,
          );
          if (
            row.workspace_id !== workspaceId ||
            row.id !== id ||
            row.version !== version + 1 ||
            row.artifact_type !== type ||
            row.review_state !== "draft" ||
            !canViewStudioHistory(saved) ||
            saved.id !== artifact.id ||
            saved.ownerId !== artifact.ownerId ||
            !matchesDraft(selected, saved) ||
            !sameWorkspaceArtifactPayload(selected.file, saved.versionMetadata?.studioFile) ||
            !sameWorkspaceArtifactPayload(
              selected.source_ids,
              saved.sourceLineage?.map((source) => source.sourceId) ?? [],
            ) ||
            !sameWorkspaceArtifactPayload(selected.metadata.sourceCoverage, saved.sourceCoverage)
          )
            throw new Error("The restored output does not match the selected version.");
          useWorkspaceStore.setState(({ generatedArtifacts }) => ({
            generatedArtifacts: generatedArtifacts.map((item) =>
              item === artifact ? saved : item,
            ),
          }));
          return saved;
        },
      );
    },
  };
}
