import type { GeneratedArtifact, ArtifactSourceCoverage } from '@/types/workspace';
import type { WorkspaceArtifactCreateRequest } from '@/services/tldw/domains/workspace-api';
import { WORK_PRODUCT_TEMPLATES } from '@/workspace-templates/work-product-templates';

const record = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value);
const finite = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value);
const strings = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((item) => typeof item === 'string');
const coverageEntry = (value: unknown) =>
  record(value) &&
  typeof value.sourceId === 'string' &&
  (value.mediaId === undefined || finite(value.mediaId)) &&
  (value.title === undefined || typeof value.title === 'string');
const coverage = (value: unknown): value is ArtifactSourceCoverage =>
  record(value) &&
  strings(value.selectedSourceIds) &&
  typeof value.minimumUsableSourcesMet === 'boolean' &&
  ['usableSources', 'skippedSources', 'truncatedSources'].every(
    (key) =>
      Array.isArray(value[key]) &&
      value[key].every(
        (item) =>
          coverageEntry(item) &&
          (key !== 'skippedSources' ||
            (record(item) &&
              ['missing_text', 'unready', 'context_limit', 'unknown'].includes(
                String(item.reason)
              )))
      )
  ) &&
  (value.sourceContextCharLimit === undefined ||
    (record(value.sourceContextCharLimit) &&
      finite(value.sourceContextCharLimit.perSource) &&
      finite(value.sourceContextCharLimit.total)));

const CLIENT_FIELDS = [
  'removedFromStudio',
  'data',
  'templateId',
  'sourceCoverage',
  'reviewChecklist',
  'serverId',
  'presentationId',
  'presentationVersion',
  'audioFormat',
  'estimatedTokens',
  'estimatedCostUsd',
  'totalTokens',
  'totalCostUsd',
  'rootArtifactId',
  'artifactVersionId',
  'previousVersionId',
  'version',
] as const;

export const readWorkspaceArtifactClientPayload = (
  metadata: unknown
): Partial<GeneratedArtifact> => {
  if (!record(metadata) || metadata.workspaceClient === undefined) return {};
  if (!record(metadata.workspaceClient) || metadata.workspaceClient.schemaVersion !== 1)
    throw new Error('Saved artifact client metadata version is unsupported.');
  const payload = metadata.workspaceClient;
  const output: Record<string, unknown> = {};
  for (const key of CLIENT_FIELDS) {
    const value = payload[key];
    if (value === undefined) continue;
    const valid =
      key === 'removedFromStudio'
        ? typeof value === 'boolean'
        : key === 'data'
          ? record(value)
          : key === 'templateId'
            ? WORK_PRODUCT_TEMPLATES.some((template) => template.id === value)
            : key === 'sourceCoverage'
              ? coverage(value)
              : key === 'reviewChecklist'
                ? Array.isArray(value) &&
                  value.every(
                    (item) =>
                      record(item) &&
                      typeof item.id === 'string' &&
                      typeof item.label === 'string' &&
                      typeof item.checked === 'boolean'
                  )
                : key === 'serverId'
                  ? typeof value === 'string' || finite(value)
                  : [
                        'presentationVersion',
                        'estimatedTokens',
                        'estimatedCostUsd',
                        'totalTokens',
                        'totalCostUsd',
                        'version',
                      ].includes(key)
                    ? finite(value) && value >= 0
                    : typeof value === 'string';
    if (!valid) throw new Error('Saved artifact client metadata is malformed.');
    output[key] = value;
  }
  // The local card ID is display identity; requests always use the separate canonical ID.
  if (payload.id !== undefined) {
    if (typeof payload.id !== 'string' || !/^[A-Za-z0-9._:-]{1,128}$/.test(payload.id))
      throw new Error('Saved artifact display identity is malformed.');
    output.id = payload.id;
  }
  return output as Partial<GeneratedArtifact>;
};

export const workspaceArtifactDraftPayload = (
  artifact: GeneratedArtifact
): WorkspaceArtifactCreateRequest => {
  if (artifact.detailDeferred) throw new Error("Open the saved output before changing it.");
  const client: Record<string, unknown> = { schemaVersion: 1, id: artifact.id };
  for (const key of CLIENT_FIELDS) if (artifact[key] !== undefined) client[key] = artifact[key];
  const payload: WorkspaceArtifactCreateRequest = {
    id: artifact.workspaceArtifactId ?? artifact.id,
    artifact_type: artifact.type,
    title: artifact.title,
    status: artifact.status,
    content: artifact.content ?? null,
    content_type: artifact.contentType ?? 'text/markdown',
    preview_text: artifact.previewText ?? null,
    summary: artifact.summary ?? null,
    review_state: artifact.reviewStatus ?? 'draft',
    owner_scope: artifact.ownerScope ?? 'user',
    owner_id: artifact.ownerId ?? null,
    project_id: artifact.projectId ?? null,
    task_id: artifact.taskId ?? null,
    source_collection_id: artifact.sourceCollectionId ?? null,
    producer_metadata: artifact.producerMetadata ?? {},
    source_lineage: { sources: artifact.sourceLineage ?? [] },
    review_metadata: artifact.reviewMetadata ?? {},
    version_metadata: { ...artifact.versionMetadata, workspaceClient: client },
    export_refs: artifact.exportRefs ?? [],
    redaction: {
      ...artifact.redaction,
      support_safe: artifact.redaction?.supportSafe ?? true,
      redacted: artifact.redaction?.redacted ?? false,
      retention_class: artifact.redaction?.retentionClass ?? null,
      redacted_fields: artifact.redaction?.redactedFields ?? [],
    },
    schema_version: artifact.schemaVersion ?? 1,
  };
  // Refuse values JSON would silently erase or corrupt before submitting a durable draft.
  const serialized = JSON.stringify(payload, (_key, value) => {
    if (
      ['function', 'symbol', 'bigint'].includes(typeof value) ||
      (typeof value === 'number' && !Number.isFinite(value))
    )
      throw new Error('Generated artifact is not JSON serializable.');
    return value;
  });
  const result = JSON.parse(serialized) as WorkspaceArtifactCreateRequest;
  readWorkspaceArtifactClientPayload(result.version_metadata);
  return result;
};

export const sameWorkspaceArtifactPayload = (left: unknown, right: unknown): boolean => {
  const canonical = (value: unknown): unknown =>
    Array.isArray(value)
      ? value.map(canonical)
      : record(value)
        ? Object.fromEntries(
            Object.keys(value)
              .sort()
              .map((key) => [key, canonical(value[key])])
          )
        : value;
  return JSON.stringify(canonical(left)) === JSON.stringify(canonical(right));
};

/** Export one copy of identical structured data; persistence rebuilds the client projection. */
export const compactWorkspaceArtifactForExport = (artifact: GeneratedArtifact): GeneratedArtifact => {
  if (artifact.detailDeferred) throw new Error("Load the saved output before exporting it.");
  const client = artifact.versionMetadata?.workspaceClient;
  if (!record(client) || client.schemaVersion !== 1 || !record(client.data) ||
      !record(artifact.data)) return artifact;
  // Compare the exported JSON values, including Date/toJSON normalization.
  const serialized = (data: unknown) => JSON.stringify({ data }, (_key, item) => record(item)
    ? Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]])) : item);
  if (serialized(client.data) !== serialized(artifact.data)) return artifact;
  const compactClient = { ...client };
  delete compactClient.data;
  return { ...artifact, versionMetadata: { ...artifact.versionMetadata, workspaceClient: compactClient } };
};

// Runtime-only evidence: JSON/localStorage cannot mint or carry an authenticated draft origin.
const ARTIFACT_ORIGIN = Symbol('workspace-artifact-origin');
type BoundArtifact = GeneratedArtifact & {
  [ARTIFACT_ORIGIN]?: Readonly<{ scopeKey: string; workspaceId: string }>;
};
export const hasWorkspaceArtifactOriginEvidence = (artifact: GeneratedArtifact): boolean =>
  Boolean((artifact as BoundArtifact)[ARTIFACT_ORIGIN]);
export const hasWorkspaceArtifactOrigin = (
  artifact: GeneratedArtifact,
  scopeKey: string,
  workspaceId: string
): boolean => {
  const origin = (artifact as BoundArtifact)[ARTIFACT_ORIGIN];
  return origin?.scopeKey === scopeKey && origin.workspaceId === workspaceId;
};
export const bindWorkspaceArtifactOrigin = <T extends GeneratedArtifact>(
  artifact: T,
  scopeKey: string,
  workspaceId: string
): T => {
  const prior = (artifact as BoundArtifact)[ARTIFACT_ORIGIN];
  if (prior && !hasWorkspaceArtifactOrigin(artifact, scopeKey, workspaceId))
    throw new Error('This draft belongs to another account or workspace.');
  if (!prior)
    Object.defineProperty(artifact, ARTIFACT_ORIGIN, {
      enumerable: true,
      value: Object.freeze({ scopeKey, workspaceId }),
    });
  return artifact;
};

const AUDIO_MIME_TYPES: Readonly<Record<string, string>> = {
  mp3: "audio/mpeg", wav: "audio/wav", opus: "audio/opus", aac: "audio/aac", flac: "audio/flac",
}

export const getStoredWorkspaceAudioRef = (
  artifact: Pick<GeneratedArtifact, "type" | "audioFormat" | "exportRefs">
): { fileId: number; format: string; mimeType: string } => {
  const refs = artifact.exportRefs?.filter(ref => ref.sourceType === "storage_file") ?? []
  const ref = refs[0]
  if (artifact.type !== "audio_overview" || refs.length !== 1 || ref.status !== "ready" ||
      typeof ref.fileId !== "number" || !Number.isSafeInteger(ref.fileId) || ref.fileId <= 0 ||
      ref.format !== artifact.audioFormat || !Object.prototype.hasOwnProperty.call(AUDIO_MIME_TYPES, ref.format)) {
    throw new Error("This output has no saved audio file. Its script is retained; generate the audio again.")
  }
  return { fileId: ref.fileId, format: ref.format, mimeType: AUDIO_MIME_TYPES[ref.format] }
}

const STUDIO_FORMATS: Record<string, Record<string, string>> = {
  audio_overview: { ...AUDIO_MIME_TYPES, ogg: "audio/ogg", m4a: "audio/mp4" },
  video_overview: { mp4: "video/mp4", webm: "video/webm" },
  infographic: { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp" },
  slides: {
    json: "application/json", pdf: "application/pdf",
    pptx: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  },
}

/** A synced marker supersedes every local output ID, storage reference and URL. */
export const getStoredWorkspaceFileRef = (artifact: GeneratedArtifact) => {
  const file = artifact.versionMetadata?.studioFile
  if (file === undefined) return getStoredWorkspaceAudioRef(artifact)
  const id = artifact.workspaceArtifactId
  const version = artifact.workspaceArtifactVersion
  if (!id || typeof version !== "number" || !Number.isSafeInteger(version) || version < 1 ||
      !record(file) || typeof file.display_name !== "string" ||
      !file.display_name.trim() || file.display_name.trim() !== file.display_name ||
      new TextEncoder().encode(file.display_name).length > 255 ||
      /^[.]|[<>:"/\\|?*\p{C}]/u.test(file.display_name) ||
      typeof file.mime_type !== "string" || typeof file.size_bytes !== "number" ||
      !Number.isSafeInteger(file.size_bytes) || file.size_bytes < 1 || file.size_bytes > 128 * 1024 * 1024 ||
      typeof file.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(file.sha256)) {
    throw new Error("Invalid saved Studio file.")
  }
  const format = file.display_name.match(/\.([a-z0-9]+)$/i)?.[1].toLowerCase()
  if (!format || STUDIO_FORMATS[artifact.type]?.[format] !== file.mime_type)
    throw new Error("Unsupported saved Studio file type.")
  return {
    id, version, format, name: file.display_name, mimeType: file.mime_type,
    size: file.size_bytes, sha256: file.sha256,
  }
}

/** History is for saved owner drafts. Structured decks use their own editor. */
export const canViewStudioHistory = (artifact: GeneratedArtifact): boolean => {
  const { workspaceArtifactVersion: version, type, exportRefs } = artifact
  if (!artifact.workspaceArtifactId || !version || !Number.isSafeInteger(version) || version < 1 ||
      artifact.status !== "completed" || artifact.errorMessage || artifact.removedFromStudio ||
      (artifact.reviewStatus ?? "draft") !== "draft" || (artifact.ownerScope ?? "user") !== "user" ||
      (artifact.schemaVersion ?? 1) !== 1 || artifact.projectId || artifact.taskId || artifact.sourceCollectionId ||
      artifact.redaction?.redacted || artifact.redaction?.redactedFields?.length ||
      !hasWorkspaceArtifactOriginEvidence(artifact)) return false
  if (artifact.versionMetadata?.studioFile !== undefined) {
    try {
      return getStoredWorkspaceFileRef(artifact).format !== "json"
    } catch {
      return false
    }
  }
  if (["summary", "report", "compare_sources", "flashcards", "quiz", "mindmap", "timeline", "data_table"].includes(type))
    return !!artifact.content?.trim()
  const ref = exportRefs?.[0]
  if (!ref || exportRefs.length !== 1 || ref.status !== "ready" ||
      typeof ref.fileId !== "number" || !Number.isSafeInteger(ref.fileId) || ref.fileId < 1) return false
  if (type === "audio_overview") return ref.sourceType === "storage_file" &&
    ref.format === artifact.audioFormat && Object.hasOwn(STUDIO_FORMATS.audio_overview, ref.format)
  return (type === "video_overview" || type === "infographic") && ref.id === ref.fileId &&
    ref.format === (type === "video_overview" ? "mp4" : "png")
}

/** Before the first edit a generated card resolves its exact saved Slides revision. */
export const getWorkspaceProjectRef = (artifact: GeneratedArtifact) => {
  if (artifact.type !== "slides" || artifact.status !== "completed" ||
      (artifact.reviewStatus ?? "draft") !== "draft" || artifact.removedFromStudio ||
      !hasWorkspaceArtifactOriginEvidence(artifact))
    throw new Error("Open a saved presentation draft in this workspace.")
  if (artifact.versionMetadata?.studioFile !== undefined) {
    const file = getStoredWorkspaceFileRef(artifact)
    if (!("sha256" in file) || file.format !== "json")
      throw new Error("Only structured presentations can be edited.")
    return file
  }
  const { workspaceArtifactId: id, workspaceArtifactVersion: version, presentationId, presentationVersion } = artifact
  if (!id || !Number.isSafeInteger(version) || !version || version < 1 ||
      !presentationId?.trim() || !Number.isSafeInteger(presentationVersion) || !presentationVersion || presentationVersion < 1)
    throw new Error("The original presentation revision is unavailable.")
  return {
    id, version, presentationId, presentationVersion,
    name: "Presentation.json", mimeType: "application/json", sha256: null,
    size: 128 * 1024 * 1024,
  }
}
