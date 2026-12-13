# ADR-139: Horizon 2 Local-First Canvas Revisions, Client Semantic Traces, and Voice `turn_id` Wire Contract

**Status:** Accepted
**Date:** 2026-12-05
**Backfilled from:** not backfilled
**Decision owner:** Repository owner (approved in Horizon 2 implementation plan review)
**Related task:** [TASK-16002](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-16002%20-%20Horizon-2.0-Draft-ADR-098-and-consolidated-Horizon-2-WebUI-chat-design-spec.md)
**Related spec/plan:** [Docs/Design/2026-12-05-chat-horizon-2-knowledge-canvas-multimodal-spec.md](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Design/2026-12-05-chat-horizon-2-knowledge-canvas-multimodal-spec.md), [ADR-151](151-webui-chat-workbench-consolidation-and-offline-shell.md)

## Decision

WebUI `/chat` Horizon 2 establishes three durable cross-boundary contracts without bumping `ChaChaNotes_DB` (`v85` SQLite / `v90` PostgreSQL): (1) conversation-scoped Canvas immutable revision graphs and revision-anchored review annotations persist in client-local Dexie (`PageAssistDexieDB`) with explicit `D4` `"On this device · Not synced"` disclosure; (2) Semantic Trace Capture (`D04–D06`) persists in owner-scoped client-local Dexie with mandatory credential scrubbing in **both** Safe and Full projections plus interactive confirmation before enabling Full capture; and (3) `/api/v1/audio/chat/stream` protocol v1 adds backward-compatible `turn_id` on every turn-scoped server frame plus optional rich chat context hydration and partial-interrupted turn retention.

## Context

Horizon 2 brings knowledge workflows (`X01–X08`, `X10`, `B07`), Canvas revision editing (`R06–R09`), multi-attachment staging (`M01–M03`), voice continuity (`M06–M09`, `D6`), and semantic trace debugging (`D04–D06`) into the 3-Zone Adaptive Workbench established by [ADR-151](151-webui-chat-workbench-consolidation-and-offline-shell.md).

Inspecting the repository revealed three structural constraints:
1. `ChaChaNotes_DB` carries strict schema-version lock tests at `v85` (SQLite) and `v90` (PostgreSQL) plus an independent `ADR-050` H2 `v68` reconciliation track. Introducing new Canvas, annotation, or trace SQLite+PostgreSQL+RLS tables inside a UI-driven Horizon 2 milestone would couple user-facing workbench ergonomics to high-risk dual-DB migrations.
2. Existing `chat-request-debug.ts` holds an unredacted in-memory request-only buffer that wipes on unmount, whereas `D04–D06` requires durable attributable traces, strict credential filtering in *both* Safe and Full views, optional PII redaction in Safe mode, and explicit interactive user consent before Full capture.
3. Existing `/api/v1/audio/chat/stream` (`audio_streaming.py`) already generates `turn_id` internally on line 3341 but omits it from `full_transcript`, `llm_delta`, `llm_message`, `tts_start`, and `tts_done`, initializes `chat_history = []` per connection, and drops partial replies on `interrupted` — causing overlapping-turn corruption, duplicate finals, and amnesiac replies on both WebUI and Extension Sidepanel.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Add `chat_canvas_documents`, `chat_canvas_revisions`, `chat_review_annotations`, and `chat_semantic_traces` tables to `ChaChaNotes_DB` (`v86`/`v91`) | Couples Horizon 2 workbench ergonomics to dual SQLite+PostgreSQL+RLS schema migrations and breaks existing `v85`/`v90` schema-version lock tests; Chatbook parity closure `D4` already marks Canvas as non-server-synced today. |
| Reuse `workspace_artifacts` (`workspace_artifact_versions`) for all `/chat` Canvas documents | FK-bound to `workspaces(id)` (cannot store global/personal/temporary chats), strictly linear `expected_version -> +1` (no branching from older parent revisions), and lacks turn-atomic settlement. |
| Store Semantic Traces on the server or keep them purely in memory | Server storage adds cross-tenant PII/secret retention risk before dedicated trace-purge governance; pure in-memory storage loses traces across tab switches and reloads, violating `D04–D06`. |
| Bump `/api/v1/audio/chat/stream` to breaking `protocol_version: 2` | Breaks existing WebUI/Extension/SDK audio clients; `validate_audio_stream_config` already tolerates additive optional keys on `protocol_version: 1`, allowing backward-compatible hydration and `turn_id` emission. |

## Consequences

- **Canvas & Review Annotations (`R06–R09`, `D4`):** Client Dexie tables (`chatCanvasDocuments`, `chatCanvasRevisions`, `chatReviewAnnotations`) are scoped by `ownerKey`, `conversationId`, and `branchHeadId`. Every revision is immutable (`v1, v2, ...` with `parentRevisionId` and `expectedParentRevisionId` stale-parent guard). UI **must** display an explicit `"On this device · Not synced"` badge and separate `Source saved` vs `Preview failed` indicators; Sync v2 never uploads or silently drops local Canvas rows.
- **Semantic Trace Capture (`D04–D06`):** Client Dexie table (`chatSemanticTraces`) stores bounded, owner-scoped request/response summaries with transition provenance (`conversationId`, `messageId`, `attemptId`, `transitionKind`). Credential scrubbing (`Authorization`, `X-API-KEY`, cookies, bearer/sk-* tokens, secret keys) runs unconditionally before persistence and before export in **both** Safe and Full modes. Switching policy to `Full` requires an interactive confirmation dialog (Cancel changes nothing). Opening a trace never replays tool calls.
- **Voice Continuity (`M06–M09`, `D6`):** `/api/v1/audio/chat/stream` emits `turn_id` on all turn-scoped frames and accepts optional rich context (`conversation_id`, `history`, `system_prompt`, `character_id`, `llm.temperature`, `llm.max_tokens`) without breaking existing v1 callers. Client voice message state uses a `Map<turnId, VoiceTurnState>` with terminal settlement deduplication, `onInterrupted` partial-turn retention, and chat-owner lease checks.
- **Personal Context Boundary:** Personal Context runtime enablement (`/api/v1/personal-context/runtime`) remains strictly separate from legacy Companion Personalization opt-in (`/api/v1/personalization/opt-in`), honoring the non-gating principle recorded for the Home Control Center (`ADR-137` / sibling `ADR-096` branch).
- **Accepted Tradeoff:** Canvas revisions, review annotations, and semantic traces are per-device until a future server-sync ADR + dual-DB migration promotes them across devices.

## Follow-up

- Implement Horizon 2 slices `TASK-16003`–`TASK-16008` governed by this ADR and [ADR-151](151-webui-chat-workbench-consolidation-and-offline-shell.md).
- Track server-synced Canvas/Archive durability, `ADR-050` H2 public native Fork HTTP routes + `v68` schema reconciliation, `M04–M05` chat video, and `M10` speculative voice in dedicated backend-led follow-up tasks.
