import { researchQuickNotesPath, researchQuickNoteTagBase, type ResearchQuickNoteLinkFields } from "@/services/research-quick-notes";
import { projectWorkspaceRagSources, readWorkspaceRagSourceProvenance, WORKSPACE_RAG_SOURCES_KEY } from "@/utils/workspace-rag-sources";
import { formatToMessage } from "@/db/dexie/helpers";
import { readWorkspaceServerChatMirror, serverChatMirrorOwnerKey } from "@/db/dexie/server-chat-mirror";
import { canonicalHistoryJson } from "@/db/dexie/history-selection";
import { fetchAllServerChatMessages, mapServerChatMessagesToPlaygroundMessages } from "@/hooks/chat/useServerChatLoader";
import { serverChatActivePath } from "@/utils/newest-leaf-path";
import { tldwClient } from "@/services/tldw/TldwApiClient";
import type { Message } from "@/store/option";
import { readWorkspaceArtifactCatalog } from "./workspace-artifact-catalog";
import { rememberCanonicalArtifactWorkspace } from "@/services/workspace-artifact-persistence";
import { bindWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec";
import { recoverWebCapturePin, WebCaptureNotCurrentError } from "@/utils/research-web-capture";
import {
  getResearchWorkspaceOwner,
  readResearchWebCaptures,
  retainResearchWebCapturePins,
} from "@/utils/research-workspace-prefill";
import { normalizeNoteKeyword } from "@/services/note-keywords";
import { resolveKnowledgeNoteProvenance, knowledgeNoteHead, retainKnowledgeNoteProvenance, type KnowledgeNoteHead } from "@/utils/knowledge-note-provenance";
import { bgRequest } from "@/services/background-proxy";
import { loadServicePromptSnapshot } from "@/services/service-prompts";
import { requestScopeFields, servicePromptAuthorityKey } from "@/services/tldw/domains/service-prompts";
import type {

  WorkspaceContextResponse,
  WorkspaceListApiResponse,
  WorkspaceNoteApiResponse,
} from "@/services/tldw/domains/workspace-api";
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error";
import {
  createEmptyWorkspaceSnapshot,
  deriveHistoryFromMessages,
  useWorkspaceStore,
  type WorkspaceState,
  type WorkspaceChatSession,
} from "@/store/workspace";
import { hydrateWorkspaceFromServer } from "@/store/workspace-api";
import { RESEARCH_WORKSPACE_MIGRATION_TOMBSTONE_PREFIX, readResearchWorkspaceChatReference, readSavedResearchWorkspaceChatReference } from "@/store/workspace-migration";
import { normalizeWorkspaceAssistantDefaults } from "@/types/workspace-assistant-defaults";
import type { WorkspaceSourceStatus } from "@/types/workspace";

type WorkspaceSnapshot = WorkspaceState["workspaceSnapshots"][string];
const INFORMATIONAL_CONTEXT_ERRORS = new Set([
  "jobs_unavailable",
  "media_db_unavailable",
  "membership_summary_unavailable",
]);

type CachedWorkspaceChat = { referenceId: string; session: WorkspaceChatSession };

type MigrationReceipt = {
  id: string;
  deletedAt: number;
  key: string;
  scopeKey?: string;
  value: Record<string, unknown>;
  raw: string;
};

const readMigrationReceipts = (storage: Storage): MigrationReceipt[] => {
  const receipts: MigrationReceipt[] = [];
  for (let index = 0; index < storage.length; index += 1) {
    const key = storage.key(index);
    if (!key?.startsWith(`${RESEARCH_WORKSPACE_MIGRATION_TOMBSTONE_PREFIX}:`))
      continue;
    try {
      const raw = storage.getItem(key) || "null";
      const receipt = JSON.parse(raw);
      if (
        receipt?.contentRetained !== false ||
        receipt.restoreInvalidated === true ||
        typeof receipt.serverWorkspaceId !== "string" ||
        !receipt.serverWorkspaceId.trim() ||
        typeof receipt.migrationId !== "string" ||
        !receipt.migrationId.trim()
      )
        continue;
      const deletedAt = Date.parse(receipt.deletedAt);
      if (Number.isFinite(deletedAt))
        receipts.push({
          id: receipt.serverWorkspaceId,
          deletedAt,
          key,
          value: receipt,
          raw,
          scopeKey:
            typeof receipt.serverScopeKey === "string"
              ? receipt.serverScopeKey
              : undefined,
        });
    } catch {
      // A malformed local receipt grants no authority and cannot identify a server workspace.
    }
  }
  return receipts.sort((a, b) => b.deletedAt - a.deletedAt);
};

/** Untrusted location hint only; callers must resolve it within their captured account. */
export const readMigratedResearchWorkspaceId = (
  storage: Storage,
): string | null => readMigrationReceipts(storage)[0]?.id ?? null;

const cachedMessagesMatchCanonical = (
  cached: Message[], canonical: Message[], retainLegacyLinearParent = false, requireCanonicalPayload = false,
): boolean => {
  const ids = cached.map(message => message.serverMessageId || message.id);
  if (cached.length !== canonical.length || ids.some(id => !id) ||
      new Set(ids).size !== ids.length) return false;
  try {
    const localIds = new Map<string, string>();
    cached.forEach((message, index) => {
      if (!message.id || localIds.has(message.id)) throw new Error("Ambiguous local message identity");
      localIds.set(message.id, ids[index]!);
    });
    const parentId = (value: unknown) => {
      if (value == null) return null;
      if (typeof value !== "string") throw new Error("Unknown message parent");
      const candidates = new Set([localIds.get(value), ids.includes(value) ? value : undefined].filter(Boolean));
      if (candidates.size !== 1) throw new Error("Unverified message parent");
      return [...candidates][0];
    };
    return cached.every((message, index) => {
      const saved = retainLegacyLinearParent && index === 1
        ? { ...canonical[index], parentMessageId: canonical[0].serverMessageId }
        : canonical[index];
      if (ids[index] !== saved.serverMessageId || message.isBot !== saved.isBot) return false;
      // Optimistic display labels and timing are retained, not canonical payload.
      const display = ["id", "name", "createdAt", "modelId", "modelName", "modelImage", "reasoning_time_taken"];
      // Parent-derived recovery must also detect deleted canonical content in
      // every copy and its mirror prefix. Server receipts and derived display
      // fields may legitimately be absent from the optimistic message.
      const nullableDefaults = ["parentMessageId", "speakerCharacterId", "moodConfidence", "moodTopic",
        "visualActorKind", "visualActorId", "visualPackId", "visualPackVersionId", "visualExpressionKey",
        "visualAssetId", "visualAssetUrl", "visualPreviewUrl", "visualFallbackReason", "visualIsAnimated"];
      const required = requireCanonicalPayload ? Object.keys(saved).filter(key => {
        const value = saved[key as keyof Message];
        if (value === undefined || display.includes(key) || key === "serverMessageVersion") return false;
        if (["sources", "images", "documents"].includes(key) && Array.isArray(value) && !value.length) return false;
        if (key === "pinned" && value === false) return false;
        // Unknown future keys remain required, including null/false/empty data.
        return !(value === null && nullableDefaults.includes(key));
      }) : [];
      const fields = [...new Set([...Object.keys(message).filter(key =>
        !display.includes(key) && message[key as keyof Message] !== undefined), ...required])];
      const payload = (row: Message, local: boolean) => Object.fromEntries(fields.map(key => {
        // Text-only local saves retain an empty image marker and document list.
        if (key === "images") {
          if (row.images !== undefined && (!Array.isArray(row.images) || row.images.some(image => typeof image !== "string")))
            throw new Error("Unverified local image context");
          return [key, row.images?.filter(image => image !== "")];
        }
        if (key === "documents" && Array.isArray(row.documents) && row.documents.length === 0)
          return [key, undefined];
        if (key === "sources" && (message.sources?.length || saved.sources?.length)) {
          const provenance = local ? projectWorkspaceRagSources(row.sources)
            : readWorkspaceRagSourceProvenance(saved.metadataExtra?.[WORKSPACE_RAG_SOURCES_KEY]);
          if (!provenance) throw new Error("Unverified saved citation projection");
          return [key, provenance];
        }
        if (key === "role" && local && requireCanonicalPayload)
          return [key, row.role ?? (row.isBot ? "assistant" : "user")];
        return [key, key === "parentMessageId" && local ? parentId(row.parentMessageId) : row[key as keyof Message]];
      }));
      return canonicalHistoryJson(payload(message, true)) === canonicalHistoryJson(payload(saved, false));
    });
  } catch {
    return false; // Opaque or unverified local work must remain untouched.
  }
};

/** Recover a lost ACK through an owned mirror or an explicit unique parent, never equal text. */
const recoverCachedMirrorAcknowledgments = (
  cached: Message[], mirror: Message[], canonical: Message[],
): Message[] | null => {
  const incompleteMirror = mirror.length < canonical.length;
  if (!mirror.length || !cachedMessagesMatchCanonical(mirror, canonical.slice(0, mirror.length), false, incompleteMirror)) return null;
  const canonicalIds = new Set(canonical.map(row => row.serverMessageId!));
  const mirrorById = new Map(mirror.map(row => [row.id, row]));
  const recoverChildAcknowledgment = (row: Message): string | undefined => {
    if (!incompleteMirror || !row.isBot || row.serverMessageId || !row.parentMessageId) return;
    const parents = cached.filter(parent => !parent.isBot && parent.serverMessageId &&
      (parent.id === row.parentMessageId || parent.serverMessageId === row.parentMessageId));
    if (parents.length !== 1) return;
    const parent = parents[0];
    if (cached.filter(copy => copy.serverMessageId === parent.serverMessageId).length !== 1) return;
    if (canonical.find(saved => saved.serverMessageId === parent.serverMessageId)?.role !== "user") return;
    const children = canonical.filter(saved => saved.parentMessageId === parent.serverMessageId);
    if (children.length !== 1 || !children[0].isBot) return;
    const id = children[0].serverMessageId!;
    if (mirror.some(saved => saved.serverMessageId === id)) return;
    // The interrupted save must already have an acknowledged canonical copy.
    // No identity is inferred for an isolated optimistic answer or a branch.
    const duplicates = cached.filter(copy => copy.id === id && copy.serverMessageId === id);
    const orphans = cached.filter(copy => copy.isBot && !copy.serverMessageId && typeof copy.id === "string" &&
      !canonicalIds.has(copy.id) && !mirrorById.get(copy.id)?.serverMessageId &&
      (copy.parentMessageId === parent.id || copy.parentMessageId === parent.serverMessageId));
    return duplicates.length === 1 && orphans.length === 1 ? id : undefined;
  };
  const localIds = new Map<string, string>();
  const groups = new Map<string, Message[]>();
  for (const row of cached) {
    if (!row.id) return null;
    const acknowledged = mirrorById.get(row.id)?.serverMessageId;
    const id = row.serverMessageId || (canonicalIds.has(row.id) ? row.id : acknowledged) || recoverChildAcknowledgment(row);
    if (!id || !canonicalIds.has(id) || (acknowledged && acknowledged !== id) ||
        (localIds.has(row.id) && localIds.get(row.id) !== id)) return null;
    localIds.set(row.id, id);
    groups.set(id, [...(groups.get(id) || []), { ...row, serverMessageId: id }]);
  }
  if (groups.size !== canonical.length) return null;
  const normalizeParent = (row: Message): Message | null => {
    if (row.parentMessageId == null) return row;
    const parent = row.parentMessageId;
    const ids = new Set([localIds.get(parent), canonicalIds.has(parent) ? parent : undefined].filter(Boolean));
    return ids.size === 1 ? { ...row, parentMessageId: [...ids][0] } : null;
  };
  const preferred = canonical.map(row => {
    const copies = groups.get(row.serverMessageId!)!;
    return copies.find(copy => mirrorById.get(copy.id)?.serverMessageId === row.serverMessageId) || copies[0];
  });
  const projected = preferred.map(normalizeParent);
  if (projected.some(row => !row)) return null;
  // Validate every copy before collapsing a hydration duplicate. A changed draft
  // or citation blocks the entire repair, even when another copy is canonical.
  for (let index = 0; index < canonical.length; index++) {
    for (const copy of groups.get(canonical[index].serverMessageId!)!) {
      const normalized = normalizeParent(copy);
      if (!normalized) return null;
      const candidate = [...projected] as Message[];
      candidate[index] = normalized;
      if (!cachedMessagesMatchCanonical(candidate, canonical, false, incompleteMirror)) return null;
    }
  }
  // Parents may name an alias just collapsed above. Keep the validated canonical
  // parent identity so no surviving child points at a removed local copy.
  return projected as Message[];
};

/** Restore an owned target or the latest migration while its captured account lease remains live. */
export const restoreMigratedResearchWorkspace = async (options: {
  workspaceId?: string;
  signal: AbortSignal;
  isCurrent?: () => boolean;
  apply: (snapshot: WorkspaceSnapshot, chatSession?: WorkspaceChatSession, verifiedCachedChat?: CachedWorkspaceChat) => void;
  getCachedChat?: () => CachedWorkspaceChat | null;
  storage?: Storage;
}): Promise<boolean> => {
  const requestedId = options.workspaceId;
  if (
    requestedId !== undefined &&
    (!requestedId.trim() || requestedId !== requestedId.trim() || requestedId.length > 128)
  )
    throw new Error("Invalid requested workspace");
  const storage = options.storage ?? window.localStorage;
  const receipts = readMigrationReceipts(storage).filter(
    (receipt) => !requestedId || receipt.id === requestedId,
  );
  if (!receipts.length && !requestedId) return false;
  const scope = await loadServicePromptSnapshot([], { signal: options.signal });
  const assertCurrent = () => {
    if (scope.scopeInvalidatedSignal.aborted)
      throw createServicePromptScopeChangedError();
    if (options.signal.aborted || scope.scopeSignal.aborted || options.isCurrent?.() === false)
      throw new DOMException("Workspace restoration cancelled", "AbortError");
  };
  const request = {
    method: "GET" as const,
    abortSignal: scope.scopeSignal,
    ...requestScopeFields(scope.requestScope),
  };
  try {
    assertCurrent();
    let receipt = receipts.find((value) => value.scopeKey === scope.scopeKey);
    if (!receipt) {
      const unbound = receipts.filter((value) => !value.scopeKey);
      if (unbound.length) {
        const listed = await bgRequest<WorkspaceListApiResponse>({
          ...request,
          path: "/api/v1/workspaces/",
        });
        assertCurrent();
        if (!Array.isArray(listed.items))
          throw new Error("The current account's workspaces could not be listed");
        receipt = unbound.find((value) =>
          listed.items.some(
            (workspace) => workspace.id === value.id && !workspace.deleted && !workspace.archived,
          ),
        );
      }
      if (!receipt && !requestedId) return false;
    }
    const workspaceId = requestedId ?? receipt!.id;
    const invalidateReceipt = () => {
      assertCurrent();
      if (!receipt) return false;
      if (storage.getItem(receipt.key) !== receipt.raw)
        throw new Error("Saved workspace changed during restoration. Retry to load the current chat.");
      // Retain the migration tombstone so deleted legacy content cannot reappear.
      storage.setItem(
        receipt.key,
        JSON.stringify({ ...receipt.value, restoreInvalidated: true }),
      );
      return false;
    };
    const path =
      `/api/v1/workspaces/${encodeURIComponent(workspaceId)}` as const;
    let context: WorkspaceContextResponse;
    try {
      context = await bgRequest<WorkspaceContextResponse>({
        ...request,
        path: `${path}/context`,
      });
    } catch (error) {
      assertCurrent();
      if ((error as { status?: number } | null)?.status === 404)
        return invalidateReceipt();
      throw error;
    }
    assertCurrent();
    if (
      context.workspace_id !== workspaceId ||
      context.workspace.id !== workspaceId
    ) {
      throw new Error("Workspace restoration returned a different workspace");
    }
    if (context.workspace.deleted || context.workspace.archived)
      return invalidateReceipt();
    if (
      context.partial_errors?.some(
        (error) => !INFORMATIONAL_CONTEXT_ERRORS.has(error.code),
      ) ||
      !Array.isArray(context.sources?.items) ||
      context.sources.items.some(
        (source) => source.workspace_id !== workspaceId,
      )
    ) {
      throw new Error("The server workspace could not be restored completely");
    }
    const [artifacts, notes] = await Promise.all([
      readWorkspaceArtifactCatalog(workspaceId, scope.scopeKey, request),
      bgRequest<WorkspaceNoteApiResponse[]>({
        ...request,
        path: `${path}/notes`,
      }),
    ]);
    assertCurrent();
    if (
      notes.some((note) => note.workspace_id !== workspaceId)
    ) {
      throw new Error("Workspace restoration returned a different workspace");
    }
    const local = await hydrateWorkspaceFromServer(workspaceId, {
      fetch: async () => ({
        ...context.workspace,
        sources: context.sources.items,
        notes,
      }),
    });
    assertCurrent();
    const workspace = context.workspace;
    const snapshot = createEmptyWorkspaceSnapshot({
      id: workspaceId,
      name: local.name || "Research Workspace",
      tag: `workspace:${workspaceId}`,
      createdAt: new Date(workspace.created_at),
      studyMaterialsPolicy: workspace.study_materials_policy,
      assistantDefaults: normalizeWorkspaceAssistantDefaults(
        workspace.assistant_defaults,
      ),
    });
    snapshot.sources = local.sources.map((source, index) => {
      const authoritative = context.sources.items[index];
      const status: WorkspaceSourceStatus =
        authoritative.state === "queryable" ||
        authoritative.state === "partially_queryable"
          ? "ready"
          : ["failed", "missing_media", "blocked_by_permissions"].includes(
                authoritative.state,
              )
            ? "error"
            : "processing";
      return { ...source, status, readiness: authoritative.readiness };
    });
    const owner = await getResearchWorkspaceOwner(scope.requestScope);
    const captureRecords = await readResearchWebCaptures(owner, workspaceId);
    assertCurrent();
    const displayState = useWorkspaceStore.getState();
    const previousSnapshot = displayState.workspaceSnapshots[workspaceId];
    const authoritativeSources = snapshot.sources;
    snapshot.sources = retainResearchWebCapturePins(
      authoritativeSources,
      captureRecords,
      displayState.workspaceId === workspaceId
        ? displayState.sources
        : previousSnapshot?.workspaceId === workspaceId
          ? previousSnapshot.sources
          : [],
      owner,
    );
    for (const [index, source] of snapshot.sources.entries()) {
      if (!source.id.startsWith("web-clipper:")) continue;
      const checkpoint = captureRecords.some(
        (record) =>
          record.pin &&
          record.pin.clipId === source.webCapture?.clipId &&
          record.pin.mediaId === source.mediaId &&
          record.pin.requestedUrl === source.url,
      );
      if (checkpoint) continue;
      try {
        const pin = await recoverWebCapturePin(
          context.sources.items[index],
          {
            requestScope: scope.requestScope,
            signal: scope.scopeSignal,
          },
          assertCurrent,
          source.webCapture,
        );
        assertCurrent();
        if (
          !pin &&
          (source.statusDetails?.statusReason === "capture_unavailable" ||
            captureRecords.some(
              (record) =>
                record.body?.clip_id === source.id.slice("web-clipper:".length),
            ))
        )
          throw new Error("Known capture history unavailable");
        if (pin)
          snapshot.sources[index] = {
            ...(source.statusDetails?.statusReason === "capture_unavailable"
              ? authoritativeSources[index]
              : source),
            webCapture: pin,
            captureOwnerScope: owner,
          };
      } catch (reason) {
        assertCurrent();
        snapshot.sources[index] = {
          ...source,
          // Unknown lookup failure blocks this attempt but cannot label an ordinary clip forever.
          captureOwnerScope:
            source.captureOwnerScope ??
            (reason instanceof WebCaptureNotCurrentError &&
            reason.captureEvidenceKnown
              ? owner
              : undefined),
          status: "error",
          statusMessage:
            "Capture evidence is unavailable. Retry or recapture before Ask.",
          statusDetails: {
            statusReason: "capture_unavailable",
            retryEligible: false,
          },
        };
      }
    }
    snapshot.selectedSourceIds = local.selectedSourceIds.filter(
      (id) =>
        !snapshot.sources.some(
          (source) =>
            source.id === id &&
            ["capture_head_changed", "capture_unavailable"].includes(
              source.statusDetails?.statusReason ?? "",
            ),
        ),
    );
    snapshot.generatedArtifacts = artifacts.filter(artifact => !(artifact.reviewStatus === "archived" && artifact.removedFromStudio)).map(artifact => bindWorkspaceArtifactOrigin(artifact, scope.scopeKey, workspaceId));
    snapshot.workspaceBanner = {
      ...snapshot.workspaceBanner,
      title: workspace.banner_title || "",
      subtitle: workspace.banner_subtitle || "",
    };
    const note = notes.find((row) => !row.canonical_note_id);
    if (note) {
      let keywords: unknown = [];
      try {
        keywords = JSON.parse(note.keywords_json || "[]");
      } catch {
        // Keywords are optional metadata; retain the note's title and content.
      }
      snapshot.currentNote = {
        // An independent integer Workspace row has no canonical Notes identity.
        title: note.title,
        content: note.content,
        keywords: Array.isArray(keywords)
          ? keywords.filter(
              (keyword): keyword is string => typeof keyword === "string",
            )
          : [],
        isDirty: false,
      };
      snapshot.notes = note.content;
    }
    // Canonical Quick Notes survive the legacy snapshot tombstone. The marker is
    // descriptive evidence only; server membership and selection stay authoritative.
    const supportsLinks = context.capabilities?.versioned_quick_note_unlink === true;
    type RestoredNote = KnowledgeNoteHead & ResearchQuickNoteLinkFields & {
      id: string; title: string; content: string; keywords?: unknown[]; version: number;
      workspace_note_id?: number | null;
    };
    const found = await bgRequest<RestoredNote[] | {
      notes?: RestoredNote[];
    }>({
      ...request,
      path: supportsLinks ? researchQuickNotesPath(workspaceId, snapshot.workspaceTag, 100)
        : `/api/v1/notes/search/?tokens=${encodeURIComponent(`workspace:${workspaceId}`)}&limit=100&include_keywords=true`,
    });
    assertCurrent();
    let canonical: RestoredNote | undefined;
    const seenNotes = new Set<string>();
    for (const candidate of Array.isArray(found) ? found : found.notes || []) {
      if (typeof candidate.id !== "string" || seenNotes.has(candidate.id)) continue;
      seenNotes.add(candidate.id);
      // Search rows may omit metadata or truncate content. Resolve the exact owned head.
      const full = await bgRequest<RestoredNote>({
        ...request, path: `/api/v1/notes/${encodeURIComponent(candidate.id)}`,
      });
      assertCurrent();
      if (full.id !== candidate.id) throw new Error("Research note identity changed");
      const belongsToWorkspace = (full.keywords || []).map(normalizeNoteKeyword).includes(`workspace:${workspaceId}`);
      if (candidate.workspace_note_id != null || belongsToWorkspace || resolveKnowledgeNoteProvenance(full).provenance?.research?.workspace_id === workspaceId) {
        // Several associated Notes require the visible Load choice.
        if (canonical) { canonical = undefined; break; }
        canonical = { ...full, workspace_tags: candidate.workspace_tags, workspace_link_version: candidate.workspace_link_version };
      }
    }
    if (canonical) {
      const provenance = resolveKnowledgeNoteProvenance(canonical).provenance;
      const workspaceTagBase = researchQuickNoteTagBase(workspaceId, canonical, servicePromptAuthorityKey(scope.requestScope));
      snapshot.currentNote = {
        id: canonical.id,
        title: canonical.title,
        content: retainKnowledgeNoteProvenance(canonical.content, canonical),
        ...knowledgeNoteHead(canonical),
        keywords: workspaceTagBase?.tags ?? (canonical.keywords || [])
          .map(normalizeNoteKeyword)
          .filter(
            (keyword): keyword is string =>
              keyword !== null &&
              keyword !== snapshot.workspaceTag &&
              keyword !== `workspace:${workspaceId}`,
          ),
        version: canonical.version,
        workspaceTagBase,
        isDirty: false,
      };
      snapshot.notes = snapshot.currentNote.content;
      snapshot.sources = snapshot.sources.map((source) => {
        const retained = provenance?.research?.workspace_id === workspaceId
          ? provenance.research.sources.find((item) => item.mediaId === source.mediaId)
          : undefined;
        return retained
          ? { ...source, knowledgeQaEvidence: retained.evidence }
          : source;
      });
    }
    const savedChat = readSavedResearchWorkspaceChatReference(storage, workspaceId, scope.scopeKey);
    const markerReference = readResearchWorkspaceChatReference(receipt?.value.chatReference);
    if (savedChat.value && markerReference &&
        canonicalHistoryJson(savedChat.value) !== canonicalHistoryJson(markerReference))
      throw new Error("Saved workspace chat references conflict. Your local work has been kept.");
    const cachedSelection = options.getCachedChat?.();
    const cachedChat = cachedSelection?.session;
    const provisional = !savedChat.value && !markerReference && cachedChat?.messages.length &&
      cachedChat.serverChatId
      ? readResearchWorkspaceChatReference({
          referenceId: cachedSelection!.referenceId, serverChatId: cachedChat.serverChatId,
        }) : undefined;
    let chatReference = savedChat.value ?? markerReference ?? provisional;
    if (!chatReference && !cachedChat?.messages.length && !cachedChat?.history.length && !cachedChat?.historyId && !cachedChat?.serverChatId) {
      // A new browser has no local hint. Select only a proven sole live chat;
      // a truncated page or several conversations never implies a selection.
      const query = new URLSearchParams({ scope_type: "workspace", workspace_id: workspaceId, limit: "2", offset: "0", include_deleted: "false" });
      const listed = await bgRequest<{ chats?: Array<{ id: string; scope_type?: string; workspace_id?: string; deleted?: boolean }>; total?: number; has_more?: boolean; pagination?: { has_more?: boolean; total?: number } }>({ ...request,
        path: `/api/v1/chats/?${query.toString()}` });
      assertCurrent();
      if (listed?.chats?.length === 1 && (listed.total ?? listed.pagination?.total) === 1 &&
          listed.has_more !== true && listed.pagination?.has_more !== true) {
        const sole = listed.chats[0];
        if (sole.scope_type !== "workspace" || sole.workspace_id !== workspaceId || sole.deleted)
          throw new Error("Workspace conversation discovery returned a different scope.");
        chatReference = readResearchWorkspaceChatReference({ referenceId: workspaceId, serverChatId: sole.id });
      }
    }
    let chatSession: WorkspaceChatSession | undefined;
    if (chatReference) {
      if (chatReference.serverChatId) {
        const head = await bgRequest<{ id: string; scope_type: string; workspace_id: string | null; deleted?: boolean }>({
          ...request,
          path: `/api/v1/chats/${encodeURIComponent(chatReference.serverChatId)}?scope_type=workspace&workspace_id=${encodeURIComponent(workspaceId)}`,
        });
        assertCurrent();
        if (head.id !== chatReference.serverChatId || head.scope_type !== "workspace" ||
            head.workspace_id !== workspaceId || head.deleted === true)
          throw new Error("Saved workspace chat is unavailable in this account and workspace");
      }
      if (!provisional) {
        snapshot.workspaceChatReferenceId = chatReference.referenceId;
        chatSession = { messages: [], history: [], historyId: null, serverChatId: chatReference.serverChatId };
      }
    }
    let verifiedCachedChat: CachedWorkspaceChat | undefined;
    let recoveredCachedMessages: Message[] | null = null;
    const mirrorBinding = chatReference?.serverChatId && cachedChat?.historyId ? {
      historyId: cachedChat.historyId, chatId: chatReference.serverChatId,
      ownerKey: serverChatMirrorOwnerKey(scope), workspaceId,
      recoverEmptyGlobalAlias: true,
    } : undefined;
    const mirror = mirrorBinding ? await readWorkspaceServerChatMirror(mirrorBinding) : undefined;
    assertCurrent();
    const recoverEmptyCache = !!mirror?.rows.length && !!(savedChat.value ?? markerReference)?.serverChatId &&
      cachedSelection?.referenceId === chatReference?.referenceId &&
      cachedChat?.messages.length === 0 && cachedChat.history.length === 0 &&
      (cachedChat.serverChatId === null || cachedChat.serverChatId === chatReference?.serverChatId);
    if (chatReference?.serverChatId && cachedChat &&
        ((cachedChat.serverChatId === chatReference.serverChatId && cachedChat.messages.length) || recoverEmptyCache)) {
      const signal = AbortSignal.any([scope.scopeSignal, AbortSignal.timeout(15000)]);
      const listedMessages = await fetchAllServerChatMessages(
        ({ limit, offset }) => tldwClient.listChatMessages(chatReference.serverChatId!, {
          limit, offset, include_metadata: "true", include_images: "true",
          include_deleted: "false", render_placeholders: "false",
        }, { signal, fresh: true, requestScope: scope.requestScope,
          scope: { type: "workspace", workspaceId } }),
        { signal },
      );
      assertCurrent();
      // CM-N2: a branched chat shows its newest path, so that is what a cache can match.
      const serverMessages = serverChatActivePath(listedMessages).messages;
      const canonical = mapServerChatMessagesToPlaygroundMessages({ serverMessages, assistantName: "AI", characterId: null });
      const mirrorMessages = mirror ? formatToMessage(mirror.rows) : undefined;
      // Older manual two-message saves omitted parents. Retain that exact local
      // linear graph; it is not a canonical parent or permission to rewrite it.
      const retainLegacyLinearParent = !!mirror && serverMessages.length === 2 &&
        serverMessages[0].role === "user" && serverMessages[1].role === "assistant" &&
        serverMessages.every(row => row.parent_message_id === null && row.version === 1);
      const matchesView = (view: Message[], legacy = false) =>
        cachedMessagesMatchCanonical(cachedChat.messages, view, legacy) &&
        (!mirrorMessages || (mirror!.rows.length === mirrorMessages.length &&
          cachedMessagesMatchCanonical(mirrorMessages, view, legacy))) &&
        (cachedChat.history.length === 0 ||
          canonicalHistoryJson(cachedChat.history) === canonicalHistoryJson(deriveHistoryFromMessages(view)));
      // Transition: a cache written before CM-N2 holds every saved message of
      // a branched chat, as the flat list showed it; it is still the user's own.
      const flatCanonical = serverMessages.length !== listedMessages.length
        ? mapServerChatMessagesToPlaygroundMessages({ serverMessages: listedMessages, assistantName: "AI", characterId: null })
        : null;
      if (matchesView(canonical) || (retainLegacyLinearParent && matchesView(canonical, true)) ||
          (flatCanonical && matchesView(flatCanonical)))
        verifiedCachedChat = cachedSelection!;
      if (recoverEmptyCache && mirrorMessages && mirror!.rows.length === mirrorMessages.length &&
          cachedMessagesMatchCanonical(mirrorMessages, canonical)) {
        recoveredCachedMessages = mirrorMessages;
        verifiedCachedChat = cachedSelection!;
      }
      if (!verifiedCachedChat && mirrorMessages && mirror!.rows.length === mirrorMessages.length) {
        const recovered = recoverCachedMirrorAcknowledgments(cachedChat.messages, mirrorMessages, canonical);
        if (recovered && (cachedChat.history.length === 0 ||
            canonicalHistoryJson(cachedChat.history) === canonicalHistoryJson(deriveHistoryFromMessages(canonical)) ||
            canonicalHistoryJson(cachedChat.history) === canonicalHistoryJson(deriveHistoryFromMessages(cachedChat.messages)))) {
          recoveredCachedMessages = recovered;
          verifiedCachedChat = cachedSelection!;
        }
      }
    }
    if (provisional && verifiedCachedChat) {
      snapshot.workspaceChatReferenceId = provisional.referenceId;
      chatSession = { messages: [], history: [], historyId: null, serverChatId: provisional.serverChatId };
    }
    if (mirror && verifiedCachedChat) {
      if (canonicalHistoryJson(await readWorkspaceServerChatMirror(mirrorBinding!)) !== canonicalHistoryJson(mirror))
        throw new Error("Workspace Chat mirror changed during restoration");
      // Keep its exact local settings association and optimistic display data.
      chatSession = { ...cachedChat!, historyId: mirror.header.id };
      if (recoveredCachedMessages) chatSession = { ...chatSession,
        messages: recoveredCachedMessages, history: deriveHistoryFromMessages(recoveredCachedMessages),
        serverChatId: chatReference!.serverChatId };
    }
    assertCurrent();
    const relevantReceipts = (rows: MigrationReceipt[]) => rows
      .filter(row => row.id === workspaceId && (!row.scopeKey || row.scopeKey === scope.scopeKey))
      .map(row => [row.key, row.raw]);
    if (canonicalHistoryJson(relevantReceipts(readMigrationReceipts(storage))) !==
        canonicalHistoryJson(relevantReceipts(receipts)))
      throw new Error("Saved workspace changed during restoration. Retry to load the current chat.");
    if (storage.getItem(savedChat.key) !== savedChat.raw)
      throw new Error("Saved workspace changed during restoration. Retry to load the current chat.");
    if (receipt) {
      if (storage.getItem(receipt.key) !== receipt.raw)
        throw new Error("Saved workspace changed during restoration. Retry to load the current chat.");
      storage.setItem(
        receipt.key,
        JSON.stringify({ ...receipt.value, serverScopeKey: scope.scopeKey }),
      );
    }
    assertCurrent();
    rememberCanonicalArtifactWorkspace(workspaceId, scope.scopeKey);
    options.apply(snapshot, chatSession, verifiedCachedChat);
    return true;
  } finally {
    scope.release();
  }
};
