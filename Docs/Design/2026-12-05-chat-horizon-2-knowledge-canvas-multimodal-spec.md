# WebUI `/chat` Horizon 2 Design Specification — Knowledge, Personal Context, Canvas, Multimodal & Semantic Traces

**Date:** 2026-12-05
**Status:** Active Specification
**Governing ADRs:** [ADR-151](../ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md), [ADR-139](../ADR/139-chat-horizon-2-local-canvas-traces-and-voice-turn-contract.md), [ADR-049](../ADR/049-chat-history-selection-ownership.md), [ADR-050](../ADR/050-native-chat-fork-storage-lifecycle.md), [ADR-065](../ADR/065-independent-notes-knowledge-provenance.md)
**Backlog Tasks:** `TASK-16002` (H2.0), `TASK-16003` (H2.1), `TASK-16004` (H2.2), `TASK-16005` (H2.3), `TASK-16006` (H2.4), `TASK-16007` (H2.5), `TASK-16008` (H2.6)

---

## 1. Overview & Architectural Guardrails

Horizon 2 deepens `/chat`'s research, memory, artifact-authoring, multimodal, and diagnostic workflows inside the 3-Zone Adaptive Workbench shipped in Horizon 0 (`7031f0aa3b`) and Horizon 1 (`c30661cc5c`):
- **Zero new outer rails:** All Horizon 2 panels mount inside Zone 4 (`PlaygroundWorkbenchSlot`: `Inspect`, `Canvas`, `Side-Chat`) or Zone 3 inline rules (`CompactionBoundaryRule`, composer multi-attachment tray).
- **Zero `ChaChaNotes_DB` schema bumps:** All backend endpoints reuse existing tables (`personal_context_*`, `conversations`/`messages`, `message_images`, `chat_workflow_runs`). Local-first Canvas revisions, review annotations, and Semantic Traces live in owner-scoped client Dexie tables per [ADR-139](../ADR/139-chat-horizon-2-local-canvas-traces-and-voice-turn-contract.md).
- **Extension Sidepanel compatibility:** Multi-attachment staging (`H2.4`) and voice turn correlation (`H2.5`) preserve full parity across both WebUI `/chat` and Extension Sidepanel (`Sidepanel/Chat/form.tsx`).

---

## 2. Slice Contracts

### 2.1 Slice `H2.1` — Personal Context, Project Instructions & Workspace Source/Macro Fold-In (`TASK-16003`)
- **Backend:**
  - `GET /api/v1/personal-context/snapshot` (`workspace_id` optional): returns bounded `AGENT_VISIBLE`, active, non-locked, non-expired, non-conflicted records with `snapshot_version`, `runtime_policy_version`, `runtime_enabled`, and `excluded_counts`.
  - `POST /api/v1/personal-context/proposals/{proposal_id}/review`: supports optional edited fields (`title`, `content`, `category`) when `action == "accept"`, preserving explicit review authority (`X08`).
  - `GET /api/v1/workspaces/{workspace_id}/instructions`: bounded read-only provenance metadata for workspace root instructions (`AGENTS.md`, `CLAUDE.md`, `INSTRUCTIONS.md`) validated strictly within workspace root (`X04`).
- **Frontend:**
  - `services/tldw/domains/personal-context.ts` wired into `TldwApiClient`.
  - `PersonalContextInspectorSection` inside Zone 4 `Inspect → Context` showing snapshot preview, runtime toggle (strictly separate from `/api/v1/personalization/opt-in`), pending proposal Accept/Edit+Accept/Reject controls, and Project Instructions provenance when a workspace is active.
  - Fold `ChatWorkspace` source staging (`staging.ts` + `ContextStagingCard`, fixed to semantic `text-primary-foreground`) into Zone 4 `Context` and composer overrides, and render `MacroStatusCard` + `MacroRunDetailDrawer` in `PlaygroundChat.tsx` for `message.metadataExtra?.chat_macro`.

### 2.2 Slice `H2.2` — Repaired `/chat-workflows` Handoff & Branch-Fenced Compaction (`TASK-16004`)
- **Workflow Handoff (`F09`, `X10`):**
  - `POST /api/v1/chat-workflows/runs/{run_id}/continue-chat` materializes a real persisted ChaChaNotes conversation + ordered transcript messages from `_project_transcript_messages` idempotently (reusing existing `free_chat_conversation_id` when the conversation already exists).
  - `ChatWorkflowsPage.tsx` navigates via canonical `/chat?chat=<conversation_id>` (`withServerChatRouteId`).
  - Watchlist handoff (`ItemsTab.tsx`) uses `tldw:set-composer-message` with `append: true` so existing drafts are never overwritten.
- **Branch-Fenced Compaction (`B07`, `X02–X03`, `D2`):**
  - `CompactionPreviewModal` previews exact summarized vs. kept turn ranges, estimated token reduction, and optional auxiliary model selection (`X03`), running a cancellable summarization request.
  - Persisted compaction boundaries (`{ anchorMessageId, branchRootId, summarizedCount, summaryText, modelId, createdAt }`) are classified in `PROMPT_COMPLETION_SETTING_CLASSIFICATION` (`character_conversation_factory.py`) and `chat-settings.ts`, and **cleared on fork (`D2`)** in `native_fork_projection.py`.
  - `CompactionBoundaryRule` renders inline inside `VirtualChatTimeline` (`{ kind: "compaction-boundary" }`) as a calm horizontal rule (`── Context compacted · N earlier turns summarized · Inspect / Reset ──`) while keeping visible transcript turns readable and feeding the compacted prefix into next-send provider history.

### 2.3 Slice `H2.3` — Canvas Revision Workspace & Revision-Anchored Annotations (`TASK-16005`)
- **Dexie Tables (`PageAssistDexieDB`):** `chatCanvasDocuments`, `chatCanvasRevisions`, `chatReviewAnnotations` indexed by `[ownerKey+conversationId]` and `documentId`.
- **Immutable Revisions (`R07–R09`, `D4`):**
  - `useArtifactsStore` manages stable `documentId`s (`code | table | diagram | markdown | html | openui`) with append-only `revisions[]` (`v1, v2, ...`, `parentRevisionId`), enforcing `expectedParentRevisionId` stale-parent rejection (`stale_parent_revision`).
  - `ArtifactsPanel` in Zone 4 `Canvas` gains Document Switcher, Revision Switcher, `Follow latest / Pinned` toggle, Rename, Edit/Branch from parent, separate **`Source saved`** vs **`Preview failed`** badges, explicit **`On this device · Not synced`** (`D4`) disclosure, JSON archive export, and OpenUI `"Open in Canvas"` with draft-revision fencing in `useDynamicUIActionBridge`.
- **Review Annotations (`R06`):**
  - `utils/canvas-anchor.ts` mirrors `manuscript_annotations.py` SHA-256 + 240-char prefix/suffix re-anchoring (`attached | reattached | needs_review`).
  - `TranscriptSelectionPill` gains a 4th action **`Annotate`** (`LGTM` / `Comment` / `Request change`) opening `ReviewAnnotationDrawer`; queued review items disclose stale anchors after edits and never overwrite the composer draft.

### 2.4 Slice `H2.4` — Multi-Attachment Staging & Multi-Image Cold Reopen (`TASK-16006`)
- **Backend:** `MessageCreate` (`chat_session_schemas.py` + `character_messages.py`) accepts optional `images_base64: list[str]` alongside scalar `image_base64`, writing ordered rows to `message_images`.
- **Frontend:** Replace scalar `form.image` with ID-keyed `stagedImages: StagedImageAttachment[]` (preserving backward-compatible `image` shims) across `useComposerText`, `useComposerAttachments`, `AttachmentsSummary`, `PlaygroundForm`, `Sidepanel/Chat/form`, `usePlaygroundSubmit`, `useChatActions`, and `normalChatMode`; enable `multiple` file picker & multi-file paste/drop; preserve staged images on vision-mismatch with explicit recovery actions; lift the blanket multi-image refusal in `useServerChatLoader.ts:1148` while keeping full `images[]` history projection and the 32 MiB cap intact.

### 2.5 Slice `H2.5` — Voice Chat Continuity & Immutable `turn_id` Finalization (`TASK-16007`)
- **Backend (`audio_streaming.py`):** Emit `turn_id` on `full_transcript`, `llm_delta`, `llm_message`, `tts_start`, `tts_done`, and `interrupted`; accept optional rich chat context (`conversation_id`, `history`, `system_prompt`, `character_id`, `llm.temperature`, `llm.max_tokens`) on v1 `config`; retain partial assistant text on `interrupted`.
- **Frontend:** Refactor `useVoiceChatMessages` to `Map<turnId, VoiceTurnState>` with immutable turn IDs, duplicate-final deduplication, `onInterrupted(turnId, reason)` partial-turn settlement (`generationInfo.interrupted = true`), and chat-owner lease fencing; forward rich chat context from `PlaygroundForm` and `Sidepanel/Chat/form`; pin dictation origin session + caret (`M06`) and add message-revision invalidation in `useTTS` (`M07`).

### 2.6 Slice `H2.6` — Safe/Full Semantic Trace Capture, `/acp-playground` Axe Gate & Final Verification (`TASK-16008`)
- **Semantic Traces (`D04–D06`):** Dexie `chatSemanticTraces` store with mandatory credential scrubbing in **both** Safe and Full projections, optional PII masking + body redaction in Safe mode, interactive Full confirmation modal (Cancel changes nothing), Safe/Full JSON export, bounded purge, and transition attribution (`edit`/`retry`/`regenerate`/`compaction`/`fork`) in Zone 4 `Inspect → Exchange History`.
- **Route A11y Gate:** Add `/acp-playground` to `HIGH_RISK_ROUTES` in `stage4-axe-high-risk-routes.spec.ts`.

---

## 3. Verification Matrix

- Backend `pytest` across Personalization, Chat Workflows, Chat multi-image/fork projection, and Audio streaming WS suites + **Bandit** (`bandit -r` on all touched `.py` files, 0 medium/high issues).
- Frontend Vitest across all H2.1–H2.6 suites + full Extension Sidepanel regression suite + `tailwind-semantic-tokens.guard.test.ts` + `stage4-axe-high-risk-routes.helpers.test.ts`.
- `tsc --noEmit` (0 errors), scoped ESLint (0 errors), `backlog-py task normalize --check` (0 issues), and live multi-viewport Light/Dark browser audit (`1440×900`, `1024×768`, `390×844`) on `/chat` and `/acp-playground`.
