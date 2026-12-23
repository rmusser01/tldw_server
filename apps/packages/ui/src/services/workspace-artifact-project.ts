import { bgRequest } from "@/services/background-proxy";
import { requestScopeFields } from "@/services/tldw/domains/service-prompts";
import type { WorkspaceArtifactApiResponse } from "@/services/tldw/domains/workspace-api";
import { useWorkspaceStore } from "@/store/workspace";
import { mapServerArtifactToLocal } from "@/store/workspace-api";
import {
  bindWorkspaceArtifactOrigin,
  getWorkspaceProjectRef,
  sameWorkspaceArtifactPayload,
} from "@/store/workspace-artifact-codec";
import type { GeneratedArtifact } from "@/types/workspace";
import { decodeStoredWorkspaceFile, withWorkspaceFileAccess } from "./workspace-artifact-audio";
import {
  encodeStudioProject,
  readStudioProject,
  selectStudioVersion,
  studioCreationId,
  studioDigest,
  type StudioProject,
} from "./workspace-artifact-deck";
import { loadWorkspaceArtifacts } from "./workspace-artifact-persistence";

export {
  changeStudioSlideMedia,
  newStudioProject,
  newStudioSlide,
  prepareStudioMedia,
  studioMediaUrl,
  studioProjectVersions,
  type StoredSlide,
  type StudioMedia,
  type StudioProject,
} from "./workspace-artifact-deck";

export const STUDIO_PROJECT_TITLE_LIMIT = 1024;

// Runtime-only evidence links edited copies to the exact card the editor opened.
const opened = Symbol("workspace-project-source");
type OpenProject = StudioProject & {
  [opened]?: { artifact: GeneratedArtifact; ref: ReturnType<typeof getWorkspaceProjectRef> };
};

/** Restoring replaces the originally opened revision, even when previewing an older deck. */
export function studioProjectVersion(project: StudioProject, version: number): StudioProject {
  const selected = selectStudioVersion(project, version);
  return Object.assign(selected, { [opened]: (project as OpenProject)[opened] });
}

export function canEditStudioProject(artifact: GeneratedArtifact): boolean {
  try {
    getWorkspaceProjectRef(artifact);
    return true;
  } catch {
    return false;
  }
}

export async function loadWorkspaceArtifactProject(
  workspaceId: string,
  artifact: GeneratedArtifact,
  signal?: AbortSignal,
): Promise<StudioProject> {
  const ref = getWorkspaceProjectRef(artifact);
  const project = await decodeStoredWorkspaceFile(
    artifact,
    {
      workspaceId,
      signal,
      isCurrent: () => sameWorkspaceArtifactPayload(getWorkspaceProjectRef(artifact), ref),
    },
    readStudioProject,
  );
  return Object.assign(project, { [opened]: { artifact, ref } });
}

/** Replace the exact card in the workspace only after verifying the entire server receipt. */
export async function saveWorkspaceArtifactProject(
  workspaceId: string,
  artifact: GeneratedArtifact | null,
  project: StudioProject,
  signal?: AbortSignal,
): Promise<GeneratedArtifact> {
  const source = (project as OpenProject)[opened];
  if ((source?.artifact ?? null) !== artifact)
    throw new Error("Reopen the correct presentation before saving.");
  const ref = source?.ref;
  const id = ref?.id ?? studioCreationId(project);
  const version = ref?.version ?? 0;
  const filename = ref?.name ?? "Presentation.json";
  const label = artifact?.title ?? project.title;
  if (!id || !workspaceId.trim() || workspaceId !== workspaceId.trim())
    throw new Error("Reopen this presentation in its workspace.");
  if (
    !project.title.trim() ||
    project.title.includes("\0") ||
    (!artifact && Array.from(project.title).length > STUDIO_PROJECT_TITLE_LIMIT)
  )
    throw new Error("Choose a valid presentation title.");
  const isCurrent = () => {
    if (artifact && !sameWorkspaceArtifactPayload(getWorkspaceProjectRef(artifact), ref))
      return false;
    return !useWorkspaceStore
      .getState()
      .generatedArtifacts.some(
        (item) =>
          item !== artifact &&
          (item.workspaceArtifactId === id || item.id === (artifact?.id ?? id)),
      );
  };
  return withWorkspaceFileAccess(
    artifact,
    { workspaceId, isCurrent, signal },
    120000,
    async ({ scope, signal: accessSignal, assertCurrent, timeoutMs }) => {
      const body = await encodeStudioProject(project, accessSignal);
      const bytes = new TextEncoder().encode(body);
      const checksum = await studioDigest(bytes);
      const path =
        `/api/v1/workspaces/${encodeURIComponent(workspaceId)}/artifacts/${encodeURIComponent(id)}/file?version=${version}&filename=${encodeURIComponent(filename)}` as const;
      const request = { ...requestScopeFields(scope.requestScope), abortSignal: accessSignal };
      assertCurrent();
      let row: WorkspaceArtifactApiResponse;
      try {
        row = await bgRequest<WorkspaceArtifactApiResponse>({
          ...request,
          path,
          method: "PUT",
          headers: { ...request.headers, "Content-Type": "application/octet-stream" },
          timeoutMs: timeoutMs(),
          body,
        });
      } catch (error) {
        assertCurrent();
        // A dropped response may have committed the revision. Read back once, never repeat a write.
        const status = (error as { status?: number })?.status;
        if (status && status < 500 && status !== 409) throw error;
        const rows = await loadWorkspaceArtifacts(workspaceId, {
          ...request,
          timeoutMs: timeoutMs(),
        });
        assertCurrent();
        const matches = rows.filter((item) => item.id === id);
        if (matches.length !== 1) throw error;
        row = matches[0];
      }
      assertCurrent();
      if (
        row.id !== id ||
        row.workspace_id !== workspaceId ||
        row.version !== version + 1 ||
        row.artifact_type !== "slides" ||
        row.title !== label ||
        row.review_state !== "draft"
      )
        throw new Error("The presentation revision changed. Reopen the project before saving.");
      const saved = bindWorkspaceArtifactOrigin(
        mapServerArtifactToLocal(row),
        scope.scopeKey,
        workspaceId,
      );
      const receipt = getWorkspaceProjectRef(saved);
      if (
        saved.id !== (artifact?.id ?? id) ||
        receipt.name !== filename ||
        receipt.size !== bytes.length ||
        receipt.sha256 !== checksum
      )
        throw new Error("The saved presentation does not match this revision.");
      useWorkspaceStore.setState(({ generatedArtifacts }) => ({
        generatedArtifacts: artifact
          ? generatedArtifacts.map((item) => (item === artifact ? saved : item))
          : [saved, ...generatedArtifacts],
      }));
      return saved;
    },
  );
}
