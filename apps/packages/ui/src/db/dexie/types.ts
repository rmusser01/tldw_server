import type { HistoryAdmissionV1, HistoryViewSelectionV1, LegacyHistoryProjectionConfirmV1 } from "@/types/history-selection";
import { ChatDocuments } from '@/models/ChatTypes';
import type { DiscoSkillComment } from '@/types/disco-skills';

export type LastUsedModelType = { prompt_id?: string; prompt_content?: string }

export type LegacyChatSource = {
  history: string;
  messages?: string;
  files?: string;
}

export type HistoryInfo = {
  id: string;
  title: string;
  is_rag: boolean;
  message_source?: "copilot" | "web-ui" | "branch" | "server";
  is_pinned?: boolean;
  createdAt: number;
  doc_id?: string;
  document_media_uuid?: string;
  document_chat_import?: import("./document-chat-import").DocumentChatImportReservation;
  last_used_prompt?: LastUsedModelType;
  model_id?: string;
  server_chat_id?: string;
  server_scope_key?: string;
  /** Captured chat namespace of a verified mirror; absent on older copies. */
  server_scope_type?: "global" | "workspace";
  server_workspace_id?: string;
  local_owner_key?: string;
  tldw_history_legacy_source?: LegacyChatSource;
  // External settings writers register before writing; abandoned tokens block fork certification.
  local_settings_guard?: {
    revision: string;
    pending: string[];
    initialized?: boolean;
  };
  // Timeline/branching fields (server-compatible with ChaChaDB)
  root_id?: string; // All forks share same root_id
  parent_conversation_id?: string; // Parent in fork tree
  forked_from_message_id?: string; // Message that spawned this fork
  character_id?: number; // Associated character/assistant
};

export type WebSearch = {
  search_engine: string;
  search_url: string;
  search_query: string;
  search_results: {
    title: string;
    link: string;
  }[];
};

export type DocumentProcessingMode =
  | 'add_to_chat'
  | 'ocr_pages'
  | 'ingest_to_library';

export type DocumentProcessingStatus =
  | 'preflighting'
  | 'pending'
  | 'processing'
  | 'ready'
  | 'blocked'
  | 'failed'
  | 'cancelled';

export type DocumentProcessingCapabilityStatus =
  | 'available'
  | 'unavailable'
  | 'blocked';

export type DocumentProcessingCapability = {
  available: boolean;
  status: DocumentProcessingCapabilityStatus;
  reason?: string | null;
};

export type DocumentProcessingRecoveryAction =
  | 'retry'
  | 'cancel'
  | 'switch_to_add_to_chat'
  | 'switch_to_ocr'
  | 'switch_to_ingest'
  | 'use_chat_scoped_retrieval'
  | 'remove';

export type DocumentProcessingResultRef = {
  kind: 'chat_context' | 'draft' | 'ingest_job';
  id: string | number;
};

export type DocumentProcessingTurnMetadata = {
  status: DocumentProcessingStatus | 'waiting_for_files' | 'sending_prompt';
  files: {
    id: string;
    filename: string;
    mode?: DocumentProcessingMode;
    status: DocumentProcessingStatus;
    summary?: string;
    error?: string;
  }[];
  ragMediaIds?: Array<string | number>;
  fileRetrievalEnabled?: boolean;
  recoveryActions?: DocumentProcessingRecoveryAction[];
};

export type UploadedFile = {
  id: string;
  filename: string;
  type: string;
  content: string;
  size: number;
  uploadedAt: number;
  embedding?: number[];
  processed: boolean;
  processingMode?: DocumentProcessingMode;
  processingStatus?: DocumentProcessingStatus;
  processingCapabilities?: Partial<Record<DocumentProcessingMode, DocumentProcessingCapability>>;
  processingSummary?: string;
  processingError?: string;
  processingBlockedReason?: string;
  processingRecoveryActions?: DocumentProcessingRecoveryAction[];
  processingResultRef?: DocumentProcessingResultRef;
  processingPageEstimate?: number | null;
  processingTokenEstimate?: number | null;
  documentDraftId?: string;
  ingestJobId?: number | string;
  ingestBatchId?: string;
  ingestIdempotencyKey?: string;
};

export type SessionFiles = {
  id?: any
  sessionId: string;
  files: UploadedFile[];
  retrievalEnabled: boolean;
  createdAt: number;
};

export type Message = {
  history_admission?: HistoryAdmissionV1;
  history_provenance?: { version: 1; owner_key: string; projection_id: string | null };
  history_settlement?: { input_message_id: string; selection_digest: string; result_revision: string };
  history_existing_settlement?: { selection: import("@/types/history-selection").HistorySelectionV1; intent_digest: string; result_revision: string };
  id: string;
  history_id: string;
  name: string;
  role: string;
  content: string;
  images?: string[];
  image?: string; // Historical singular inline image; selection normalizes to images.
  sources?: string[];
  search?: WebSearch;
  createdAt: number;
  reasoning_time_taken?: number;
  messageType?: string;
  clusterId?: string;
  modelId?: string;
  generationInfo?: any;
  metadataExtra?: Record<string, unknown>;
  modelName?: string;
  modelImage?: string;
  documents?: ChatDocuments;
  discoSkillComment?: DiscoSkillComment;
  // Server-sync fields
  serverMessageId?: string | null;     // Canonical server-side message ID
  serverMessageVersion?: number;       // Server-side message version
  // Timeline/branching fields (server-compatible with ChaChaDB)
  parent_message_id?: string | null;   // Parent message for threading/swipes
  depth?: number;                       // Computed depth in conversation tree
};

export type CompareParentMeta = {
  parentHistoryId: string;
  clusterId?: string;
};
export type CompareContinuationMode = "winner" | "compare";

/**
 * Message-content search side-table row (WP-23 / TASK-13523): one distinct
 * word of a history's messages. Compound primary key `[token+history_id]`
 * makes writes idempotent; `token` is indexed for candidate lookups.
 */
export type SearchTokenRow = {
  token: string;
  history_id: string;
};

/** The six sampling settings Style owns; an empty object means the model default. */
export type ChatStyleValues = {
  temperature?: number;
  topP?: number;
  topK?: number;
  frequencyPenalty?: number;
  presencePenalty?: number;
  repeatPenalty?: number;
};

/** What one chat keeps for its life: web search, model tools, instructions and style. */
export type ChatToolStateRecord = {
  history_id: string;
  webSearch: boolean;
  toolChoice: "none" | "auto" | "required";
  instructions: { systemPrompt: string; templateId: string | null; selectedSystemPrompt: string | null };
  style: ChatStyleValues;
  updatedAt: number;
};

export type CompareState = {
  history_id: string;
  compareMode: boolean;
  compareSelectedModels: string[];
  compareSelectionByCluster: Record<string, string[]>;
  compareCanonicalByCluster: Record<string, string | null>;
  compareContinuationModeByCluster: Record<string, CompareContinuationMode>;
  compareSplitChats: Record<string, Record<string, string>>;
  compareActiveModelsByCluster: Record<string, string[]>;
  compareParent?: CompareParentMeta | null;
  updatedAt: number;
};

export type Webshare = {
  id: string;
  title: string;
  url: string;
  api_url: string;
  share_id: string;
  createdAt: number;
};

// ─────────────────────────────────────────────────────────────────────────────
// Prompt Studio Types (for sync)
// ─────────────────────────────────────────────────────────────────────────────

export type PromptModule = {
  type: string;
  enabled?: boolean;
  config?: Record<string, any> | null;
};

export type FewShotExample = {
  inputs: Record<string, any>;
  outputs: Record<string, any>;
  explanation?: string | null;
};

export type PromptSyncStatus = 'local' | 'synced' | 'pending' | 'conflict' | 'error';
export type PromptSourceSystem = 'workspace' | 'studio' | 'copilot';
export type PromptFormat = 'legacy' | 'structured';
export type StructuredPromptDefinition = Record<string, any>;

// ─────────────────────────────────────────────────────────────────────────────
// Unified Prompt Type
// ─────────────────────────────────────────────────────────────────────────────

export type Prompt = {
  // Identity - Local
  /** Opaque server/account identity; absent only for shared, unlinked legacy data. */
  ownerId?: string | null;
  id: string;
  title: string;
  content: string;
  is_system: boolean;

  // API-aligned fields
  name?: string;
  author?: string;
  details?: string;
  system_prompt?: string | null;
  user_prompt?: string | null;
  keywords?: string[];
  createdBy?: string;
  createdAt: number;
  updatedAt?: number;

  // Optional metadata
  tags?: string[];
  favorite?: boolean;
  usageCount?: number;
  lastUsedAt?: number | null;

  // Soft delete support
  deletedAt?: number | null;

  // ─── Server Sync Fields (Prompt Studio integration) ───
  serverId?: number | null;           // Server ID if synced to Prompt Studio
  studioProjectId?: number | null;    // Prompt Studio project link
  studioPromptId?: number | null;     // Prompt Studio prompt link (same as serverId usually)

  // Sync state
  syncStatus?: PromptSyncStatus;      // 'local' | 'synced' | 'pending' | 'conflict' | 'error'
  sourceSystem?: PromptSourceSystem;  // 'workspace' | 'studio' | 'copilot'
  lastSyncedAt?: number | null;       // Timestamp of last successful sync
  serverUpdatedAt?: string | null;    // Server's updated_at for conflict detection

  // ─── Server prompt library link (/api/v1/prompts, not Prompt Studio) ───
  serverLibraryId?: number | null;    // Library prompt id this local copy was made from
  serverLibraryUuid?: string | null;  // Library prompt uuid; the stable link used for de-duplication

  // ─── Studio-specific Fields (progressive disclosure) ───
  promptFormat?: PromptFormat;
  promptSchemaVersion?: number | null;
  structuredPromptDefinition?: StructuredPromptDefinition | null;
  syncPayloadVersion?: number | null;
  fewShotExamples?: FewShotExample[] | null;
  modulesConfig?: PromptModule[] | null;
  versionNumber?: number | null;
  changeDescription?: string | null;
  parentVersionId?: string | null;    // Local ID of parent version (for local branching)
  serverParentVersionId?: number | null; // Server's parent_version_id
};

export type HistoryBookmarkScope = { profile_id: string; client_session_id: string };
export type HistoryTurnOutcome = "complete" | "interrupted" | "stopped";
/** A retained turn is scoped data; its settlement payload has no runtime owner capability. */
export type HistoryTurnRecovery = {
  /**
   * Explicit alternatives remain in review until the user opens their result.
   * `continue` reuses the saved question like `regenerate` (CM-01).
   */
  action?: 'edit_resend' | 'regenerate' | 'continue';
  operation_id: string;
  origin_view: HistoryViewSelectionV1;
  selection_digest: string;
  request_context_digest: string;
  owner_key: string;
  conversation_id: string;
  created_at: number;
  input_text: string;
  input_images: string[];
  result_text: string;
  /** Earlier returned replies remain copyable across an explicit original-request retry. */
  retained_result_texts?: string[];
  recovery_storage?: "memory";
  state:
    | "dispatching"
    | "unknown"
    | "accepted_unsent"
    | "generated_unsaved"
    | "refused";
  admission?: import("@/types/history-selection").HistoryAdmissionReferenceV1;
  roleplay_resume?: import("@/services/tldw/roleplay-resume").RoleplayResumeRecovery;
  existing_selection?: import("@/types/history-selection").HistorySelectionV1;
  /** Exact credential-free assistant write, retained before its first settlement. */
  settlement_payload?: Message;
  /**
   * Set when the reply belongs back in the transcript rather than in review
   * (CS-04, #3104): "complete" (it finished but its view was gone),
   * "interrupted" (cut off: reload, dropped connection, navigation) or
   * "stopped" (the user stopped it). Absent for failures that need review.
   */
  outcome?: HistoryTurnOutcome;
  interruption_reason?: string;
  /** Friendly failure guidance only; raw provider diagnostics are excluded. */
  failure_reason?: string;
  /** Provider identifier only (never an endpoint URL); resolved live for display. */
  failure_provider?: string;
  /** The recovery the failure points to, e.g. choosing another model or opening settings (CC-02). */
  failure_action?: "open-model-selector" | "open-model-settings";
  /** The user stopped the turn before any text arrived; its question is kept (CM-02). */
  stopped_before_reply?: true;
  /** The reply was already written to the owner; only the view must follow it. */
  settled_message_id?: string;
  /** Display identity of the model that wrote the reply. */
  model_name?: string;
  model_id?: string;
} & (
  | { persistence?: "client"; input_id: string; assistant_id: string }
  | {
      persistence: "server"; input_id?: string; assistant_id?: string;
      /** Credential-free observations, not server input or inference authority. */
      logical_user_message_id?: string;
      finalized_selection?: import("@/types/history-selection").HistorySelectionV1;
      observed_result?: import("@/types/history-durable-turn").HistoryDurableResultReceiptV1;
    }
);

export type HistoryBookmark = HistoryBookmarkScope & {
  pending_turns?: Record<string, HistoryTurnRecovery>
  history_turn_outcomes?: Record<string, "completed" | "dismissed">
  owner_key: string
  conversation_id: string
  view: HistoryViewSelectionV1
  pending_view_session_id?: string
  // Only explicit false proves no attempt started; missing legacy state is unknown.
  pending_dispatch_started?: boolean
  pending_confirmation?: LegacyHistoryProjectionConfirmV1
}

export type UserSettings = {
  history_profile_id?: string;
  id: string;
  user_id: string;
};

export type Model = {
  id: string
  model_id: string
  name: string
  model_name?: string,
  model_image?: string,
  provider_id: string
  lookup: string
  model_type: string
  db_type: string
}

export type ModelNickname = {
  id: string,
  model_id: string,
  model_name: string,
  model_avatar?: string
}


export type MessageHistory = Message[];
export type ChatHistory = HistoryInfo[];
export type Prompts = Prompt[];
export type Models = Model[]
export type ModelNicknames = ModelNickname[]

// Processed media (local-only store for 'process' results)
export type ProcessedMedia = {
  id: string
  url: string
  title?: string
  content?: string
  metadata?: Record<string, any>
  createdAt: number
}

// ─────────────────────────────────────────────────────────────────────────────
// Folder System Types (mirrors tldw_server keyword_collections)
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Folder entity - mirrors server's `keyword_collections` table.
 * Folders organize keywords hierarchically via parent_id.
 */
export type Folder = {
  id: number
  name: string
  parent_id: number | null
  created_at: string
  last_modified: string
  version: number
  client_id?: string
  deleted: boolean
}

/**
 * Keyword entity - mirrors server's `keywords` table.
 * Keywords are tags that can be attached to conversations/prompts.
 */
export type Keyword = {
  id: number
  keyword: string
  created_at: string
  last_modified: string
  version: number
  client_id?: string
  deleted: boolean
}

/**
 * Link between a folder and its keywords.
 * Mirrors server's `collection_keywords` junction table.
 */
export type FolderKeywordLink = {
  folder_id: number
  keyword_id: number
}

/**
 * Link between a conversation and its keywords.
 * Mirrors server's `conversation_keywords` junction table.
 */
export type ConversationKeywordLink = {
  conversation_id: string
  keyword_id: number
}

export type Folders = Folder[]
export type Keywords = Keyword[]

export type DraftStatus =
  | "pending"
  | "in_progress"
  | "reviewed"
  | "committed"
  | "discarded"

export type DraftRevision = {
  id: string
  content: string
  metadata?: Record<string, any>
  timestamp: number
  changeDescription?: string
}

export type DraftSection = {
  id: string
  label: string
  kind: "heading" | "paragraph" | "speaker_turn" | "page" | "chapter"
  startOffset: number
  endOffset: number
  content: string
  level?: number
  source: "server" | "heuristic"
  meta?: Record<string, any>
}

export type DraftSource = {
  kind: "url" | "file"
  url?: string
  fileName?: string
  mimeType?: string
  sizeBytes?: number
  lastModified?: number
}

export type DraftAsset = {
  /** Absent on legacy rows, which remain hidden until their owner is known. */
  ownerScope?: string
  id: string
  draftId: string
  kind: "file"
  fileName: string
  mimeType: string
  sizeBytes: number
  blob: Blob
  createdAt: number
}

export type ContentDraft = {
  /** Absent on legacy rows, which remain hidden until their owner is known. */
  ownerScope?: string
  id: string
  batchId: string
  source: DraftSource
  sourceAssetId?: string
  mediaType: "html" | "pdf" | "document" | "audio" | "video"
  title: string
  originalTitle?: string
  content: string
  originalContent: string
  contentFormat: "plain" | "markdown"
  originalContentFormat?: "plain" | "markdown"
  metadata: Record<string, any>
  originalMetadata?: Record<string, any>
  keywords: string[]
  sections?: DraftSection[]
  excludedSectionIds?: string[]
  sectionStrategy?: "server" | "headings" | "paragraphs" | "timestamps"
  revisions: DraftRevision[]
  processingOptions: {
    perform_analysis: boolean
    perform_chunking: boolean
    overwrite_existing: boolean
    advancedValues: Record<string, any>
  }
  status: DraftStatus
  reviewNotes?: string
  createdAt: number
  updatedAt: number
  reviewedAt?: number
  committedAt?: number
  /** Canonical admission retained until local commit finalization succeeds. */
  pendingMediaId?: string
  expiresAt?: number
  analysis?: string
  prompt?: string
  originalAnalysis?: string
  originalPrompt?: string
}

export type DraftBatch = {
  /** Absent on legacy rows, which remain hidden until their owner is known. */
  ownerScope?: string
  id: string
  name?: string
  source: "url_list" | "file_upload" | "quick_ingest" | "manual"
  sourceDetails?: Record<string, any>
  totalItems?: number
  readyToSubmitCount?: number
  committedCount?: number
  discardedCount?: number
  createdAt: number
  updatedAt: number
  completedAt?: number
}

// ─────────────────────────────────────────────────────────────────────────────
// Audiobook Project Types
// ─────────────────────────────────────────────────────────────────────────────

export type AudiobookProjectStatus = "draft" | "in_progress" | "completed"

export type SerializedAudioChapter = {
  id: string
  title: string
  content: string
  order: number
  voiceConfig: Record<string, any>
  status: "pending" | "generating" | "completed" | "error"
  audioDuration?: number
  errorMessage?: string
  requestedBackend?: string
  actualBackend?: string
  fallbackUsed?: boolean
}

export type AudiobookProject = {
  id: string
  title: string
  author: string
  description?: string
  coverImageAssetId?: string
  coverImageUrl?: string
  rawContent: string
  chapters: SerializedAudioChapter[]
  chapterAudioAssetIds: Record<string, string> // chapterId -> AudiobookChapterAsset.id
  defaultVoiceConfig: Record<string, any>
  status: AudiobookProjectStatus
  totalDuration?: number
  createdAt: number
  updatedAt: number
  lastOpenedAt?: number
}

export type AudiobookChapterAsset = {
  id: string
  projectId: string
  chapterId: string
  mimeType: string
  sizeBytes: number
  blob: Blob
  createdAt: number
}

// ─────────────────────────────────────────────────────────────────────────────
// STT Recording Types
// ─────────────────────────────────────────────────────────────────────────────

export type SttRecordingRow = {
  id: string
  ownerKey?: string // Legacy unassigned rows remain preserved but inaccessible.
  blob: Blob
  mimeType: string
  durationMs: number
  createdAt: number
}

// ─────────────────────────────────────────────────────────────────────────────
// Media Read-Along Audio Cache Types
// ─────────────────────────────────────────────────────────────────────────────

export type MediaReadAlongAudioCacheEntry = {
  id: string
  createdAt: number
  lastUsedAt: number
  mediaId: string
  mediaKind: string
  segmentId: string
  settingsSignature: string
  textHash: string
  mimeType: string
  format: string
  blob: Blob
  sizeBytes: number
}

// ─────────────────────────────────────────────────────────────────────────────
// TTS Clip Types
// ─────────────────────────────────────────────────────────────────────────────

export type TtsClipSegment = {
  id: string
  index: number
  text: string
  format: string
  mimeType: string
  blob: Blob
  sizeBytes: number
  actualBackend?: string
  fallbackUsed?: boolean
}

export type TtsClip = {
  id: string
  createdAt: number
  provider: string
  model?: string | null
  voice?: string | null
  format?: string
  mimeType?: string
  playbackSpeed?: number
  requestedBackend?: string
  actualBackends?: string[]
  fallbackUsed?: boolean
  utterance: string
  textPreview: string
  totalBytes: number
  segments: TtsClipSegment[]
  source?: "chat" | "selection"
  role?: "user" | "assistant" | "system"
  historyId?: string | null
  serverChatId?: string | null
  messageId?: string | null
  serverMessageId?: string | null
}

/** Credential-free namespace of a fork; workspace is independent of authenticated owner. */
export type ForkOperationContext = {
  readonly kind: "local" | "native" | "temporary"
  readonly scope: import("@/types/chat-scope").ChatScope
}
export type ForkOperation = {
  readonly owner_key: string
  readonly operation_id: string
  readonly conversation_id: string
  readonly source_key: string
  readonly context: ForkOperationContext
  readonly request: import("@/types/history-selection").ForkRequestV1
  active_intent?: string
  state: "prepared" | "dispatching" | "unknown" | "partial" | "completed" | "rejected"
  candidate_child_id?: string
  candidate_key?: string
  result?: import("@/types/history-selection").ForkResultV1
}

// ─────────────────────────────────────────────────────────────────────────────
// Horizon 2 Local-Only Tables (ADR-098: Canvas Revisions, Annotations, Traces)
// ─────────────────────────────────────────────────────────────────────────────

export type ChatCanvasDocumentRow = {
  id: string
  conversationKey: string
  title: string
  kind: "code" | "table" | "diagram" | "markdown" | "html" | "openui"
  language?: string
  pinMode: "follow_latest" | "pinned_revision"
  pinnedRevisionId: string | null
  activeRevisionId: string
  latestRevisionId: string
  createdAt: number
  updatedAt: number
}

export type ChatCanvasRevisionRow = {
  id: string
  documentId: string
  versionNumber: number
  parentRevisionId: string | null
  content: string
  language?: string
  table?: { headers: string[]; rows: string[][] }
  sourceStatus: "saved"
  previewStatus: "ok" | "failed"
  previewError?: string | null
  origin: "assistant" | "user_edit" | "branch"
  createdAt: number
}

export type ChatReviewAnnotationRow = {
  id: string
  targetKey: string
  messageId: string | null
  documentId: string | null
  revisionId: string | null
  quote: string
  prefix: string
  suffix: string
  startOffset: number
  endOffset: number
  sha256: string
  comment: string
  status: "open" | "resolved"
  createdAt: number
  updatedAt: number
}

export type ChatSemanticTraceRow = {
  id: string
  conversationKey: string
  mode: "safe" | "full"
  transitionKind: string
  messageId?: string | null
  attemptId?: string | null
  endpoint: string
  method: string
  requestSummary: Record<string, unknown>
  responseSummary?: Record<string, unknown> | null
  createdAt: number
}

// Horizon 4 Sync v2 H4 client tables (Dexie v20 / ADR-138)
export type SyncConsentStateRow = {
  scopeKey: string
  consentRevision: number
  syncEnabled: boolean
  detachedEpochs: Record<string, number>
  lastCursorByDataset: Record<string, number>
  updatedAt: number
}

export type SyncOutboxRow = {
  clientEnvelopeId: string
  scopeKey: string
  datasetId: string
  consentRevision: number
  domain: "chat.conversation" | "chat.message"
  objectId: string
  operation: "upsert" | "append" | "edit" | "tombstone" | "restore"
  baseRevision?: number | null
  baseContentHash?: string | null
  manifestId?: string | null
  payload: Record<string, unknown>
  status: "pending" | "acked" | "conflict" | "discarded_detached"
  createdAt: number
}

export type SyncConflictRow = {
  conflictId: string
  scopeKey: string
  datasetId: string
  domain: "chat.conversation" | "chat.message"
  objectId: string
  clientEnvelopeId: string
  serverRevision: number
  localPayload: Record<string, unknown>
  remotePayload: Record<string, unknown>
  status: "unresolved" | "resolved"
  resolutionAction?: "overwrite" | "duplicate_rename" | "skip"
  createdAt: number
}

export type SyncAttachmentManifestRow = {
  manifestId: string
  scopeKey: string
  datasetId: string
  conversationId: string
  state: "staging" | "ready"
  requiredBlobs: Array<{
    blob_hash: string
    size_bytes: number
    mime_type: string
    role: string
  }>
  stagedBlobs: string[]
  tombstones: Array<Record<string, unknown>>
  updatedAt: number
}
