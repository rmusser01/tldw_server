# ADR-138: WebUI `/chat` Horizon 4 — Retained Thinking & Continuation Metadata, Public Native Fork, Declared-Fidelity Graph Backup, Sync v2 Consent Fencing & Manifests, Citation Verification, Video Tombstones, and Gated Speculative Voice

**Status:** Accepted
**Date:** 2026-12-05
**Backfilled from:** not backfilled
**Decision owner:** User directive to complete remaining Chatbook Console parity (`TASK-16040`–`TASK-16048`)
**Related task:** [TASK-16040](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-16040%20-%20Horizon-4.0-Draft-ADR-138-and-Horizon-4-Final-Console-Parity-Spec.md)
**Related spec/plan:** `Docs/Design/2026-12-05-chat-horizon-4-final-console-parity-spec.md`, `Docs/ADR/050-native-chat-fork-storage-lifecycle.md`, `Docs/ADR/097-webui-chat-workbench-consolidation-and-offline-shell.md`, `Docs/ADR/139-chat-horizon-2-local-canvas-traces-and-voice-turn-contract.md`, `Docs/ADR/140-chat-horizon-3-acp-d5-transport-execution-host-and-agent-workbench.md`

## Decision

Establish seven durable cross-layer architecture rules to close the final 16 Chatbook Console parity rows (`74/90 -> 90/90`) without touching `ChaChaNotes_DB` DDL (`v85` SQLite / `v90` PostgreSQL locked):

1. **Zero `ChaChaNotes_DB` Schema Drift:** Persist all Horizon 4 message-level metadata (`retained_thinking_v1`, `provider_continuation_v1`, `video_tombstone_v1`, `citation_provenance_v1`, `research_provenance_v1`) strictly in existing allow-listed `message_metadata.extra_json` (and browser Dexie `metadataExtra`), native fork state in existing `ADR-050` `NATIVE_CHAT_TABLES`, Sync v2 H4 continuity state in an isolated per-user operational SQLite database (`sync_v2_chat_h4.db` managed by `tldw_Server_API/app/core/Sync/v2/chat_h4_continuity.py` under `DatabasePaths.get_user_base_directory(user_id)`), durable saved chat video copies in an isolated per-user operational SQLite database (`chat_videos_durable.db` managed by `tldw_Server_API/app/core/Chat/video_generation_store.py`), and browser sync/staging state in additive Dexie `v20` tables (`syncConsentState`, `syncOutbox`, `syncConflicts`, `syncAttachmentManifests`).
2. **Structured Retained Thinking & Fork-Safe Continuation (`D03`):** Persist reasoning/thinking blocks in `retained_thinking_v1` and run-bound provider handles in `provider_continuation_v1`. Replay `retained_thinking_v1` into outbound provider messages **only** when the active turn matches the original `(provider, model)` family and any required signature/continuity token is intact. Classify both keys explicitly in `native_fork_projection.py`: carry `retained_thinking_v1` across native forks for audit/compatible replay, and **strip `provider_continuation_v1` unconditionally on fork, export, and sync handoff** so a child branch never hijacks or leaks a parent run's provider state.
3. **Public `ADR-050` H2 Native Fork Protocol (`B01`–`B03`):** Expose owner-fenced `/api/v1/chat/native-forks/{capabilities,capture,resolve}`, `POST /api/v1/chat/native-forks`, and asset context updates over the existing `NativeForkStore` + `NativeChatAssetStore`. `commit_fork` must adopt/clone independent child asset candidates, claims, quota intents, and references, support fork-of-a-fork `native_bundle_json` sources, freeze character/persona snapshot behavior (`assistant_binding_mode = "snapshot_v1"` persisted in `conversation_behavior_snapshots` and `native_bundle_json`), record `parent_conversation_id`/`forked_from_message_id`/`root_id` lineage, and enforce burned-receipt replay protection. Temporary forks promote cleanly into independent roots only on explicit user save.
4. **Declared-Fidelity Full Graph Backup & Import (`C13`):** Separate lightweight **Transcript Export** (human-readable Markdown/JSON/TXT) from **Full Graph Backup** (Chatbooks v1.1 + UI Dexie graph manifest). Both backend (`chatbook_service.py`) and frontend (`export-import.ts`) must emit an explicit `fidelity_manifest` declaring included/omitted domains, support plain characterless chats, preserve fork lineage, settings, `behavior_snapshot`, `tool_calls`, `extra_json`, non-image assets, and Dexie Canvas/session state, detect canonical-ID vs content-hash divergence before overwrite, and enforce Chatbooks v1.1 `warn_and_skip | warn_lossy_import | reject_import` policy honestly.
5. **Sync v2 Consent Revision Fence, CAS Edits, & Manifest-Gated Handoff (`F04`, `F06`, `F07`):**
   - Enforce a monotonic durable `consent_revision` (and dataset detach epoch) plus active non-revoked device authorization across `/api/v1/sync/v2/chat/{consent,devices/*,push,pull,manifests,manifests/*/stage-blob,conflicts/*/resolve}` (`chat_h4_continuity.py` + `sync_v2_chat_h4.db`) as well as in the browser Sync v2 client (`services/sync-v2/`). Stale or held transport responses from an older `consent_revision` must be rejected/ignored and can never re-enable sync or flush detached backlog.
   - Support CAS-guarded versioned `chat.message` edits (`base_revision` / `base_content_hash`) and `chat.conversation` restore in `ChatSyncH4Service` (`chat_h4_continuity.py`) so concurrent edits/deletes surface structured conflicts (`overwrite | duplicate_rename | skip`) instead of silent overwrite, while refusing Sync mutations on workspace or native-fork conversations.
   - Stage chat attachment & structured-state manifests (`fork_lineage`, settings, `extra_json`, required blobs, tombstones) in `sync_v2_chat_h4.db` behind an atomic receiver readiness gate so manifest-bound envelopes are neither pulled past nor materialized into `ChaChaNotes_DB` until every required non-tombstoned blob is digest-verified and staged.
6. **Exact Citation Revision Verification & Source-Defined Video Tombstones (`X06`, `M04`–`M05`):**
   - Grounded RAG and Research citations must carry canonical `(source_type, source_id, chunk_id, revision_id, content_hash)` provenance and verify live access/revision state via backend inspection, rendering explicit `verified | drifted | deleted | locked` disclosure without ever silently redirecting a broken citation to another source.
   - Chat video generation (`/api/v1/videos/generations`) and live video controls (`/api/v1/videos/live/*`) keep generated previews ephemeral until explicit `save_copy` durable promotion, never persist ephemeral live-frame bytes, and emit a source-defined `video_tombstone_v1` payload preserved across fork, export, and Sync v2 wherever media transfer is unavailable or expired.
7. **Rollout-Gated Speculative Voice Promotion (`M10`):** Gate speculative voice turn pre-generation strictly behind an explicit cohort rollout switch (`voice_speculative_turn_v1`, default `0%` / off unless enabled by server capability and client opt-in). Speculative `attempt_id` execution is strictly forbidden whenever retrieval/RAG, citation grounding, or tool/action authority is active (inert tool schemas grant zero execution authority). Only the winning commit-matching `attempt_id` promotes into canonical chat history and playback; superseded or cancelled attempts retract cleanly with zero leaked canonical messages or duplicate audio.

## Context

Horizons 0–3 (`PR #4395`: `ADR-097`, `ADR-139`, `ADR-140`) delivered `74 / 90` (`82.2%`) of the Chatbook Console parity matrix inside WebUI `/chat`'s calm 3-Zone Adaptive Workbench. Auditing the remaining 16 rows (`D03`, `B01–B03`, `C13`, `F04`, `F06`, `F07`, `X06`, `X09`, `R01–R03`, `M04–M05`, `M10`) confirmed that every remaining gap has concrete seams in existing storage/transport layers and requires zero `ChaChaNotes_DB` schema changes, while introducing cross-layer durability, privacy, authority, and rollout invariants that must be locked down in an ADR.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Add new SQL columns/tables to `ChaChaNotes_DB` (`v86`/`v91`) for thinking blocks, video tombstones, or citation provenance | Unnecessarily churns the locked dual-backend SQLite/PostgreSQL schema when `message_metadata.extra_json`, `NATIVE_CHAT_TABLES`, isolated per-user operational SQLite stores (`sync_v2_chat_h4.db`, `chat_videos_durable.db`), and Dexie `v20` already provide validated, owner-scoped storage. |
| Strip `<think>` blocks universally in `generateHistory` or copy `provider_continuation_v1` into forked children | Stripping universally breaks same-provider multi-turn reasoning quality (`D03`); copying continuation handles across forks leaks or corrupts provider-side run state between sibling branches. |
| Expose client-side multi-request N+1 copy loops as "Native Fork" | Violates `ADR-050`: loses atomic commit receipts, fails duplicate-free replay recovery on network drop, drops assets/character snapshots, and creates orphaned half-copied branches. |
| Silently ignore missing attachments, broken citations, or un-transferable videos during fork/export/sync | Violates honest-degradation and provenance invariants (`C13`, `F07`, `X06`, `M04–M05`): users must see explicit declared fidelity, revision/access status, or source-defined tombstones rather than silent corruption. |
| Enable speculative voice generation by default or allow speculative tool/RAG turns | Violates `M10` safety and authority boundaries: speculative hypotheses must never execute tools, produce ungrounded authoritative citations, or leak superseded audio/messages into canonical history. |

## Consequences

- **100% Console parity inside calm `/chat`:** Closes all remaining 16 rows (`74/90 -> 90/90`) without re-introducing clutter into everyday chats (`ADR-097`).
- **Strict schema stability:** `ChaChaNotes_DB.py` stays completely untouched; Dexie advances cleanly from `v19` to `v20` with additive-only sync tables.
- **Explicit safety fences everywhere:** `consent_revision` blocks stale sync revivals, CAS guards block silent edit overwrites, `native_fork_projection` strips run-bound continuation tokens, citation verification blocks silent redirect, and `voice_speculative_turn_v1` defaults to `0%`.

## Follow-up

- `TASK-16040` (`H4.0`): `ADR-138`, Horizon 4 spec, Backlog task suite (`TASK-16040`–`TASK-16048`).
- `TASK-16041` (`H4.1`): `D03` Retained Thinking & Provider Continuation Replay.
- `TASK-16042` (`H4.2`): `B01`–`B03` Public `ADR-050` H2 Native Fork with Assets, Character Snapshots & Recovery.
- `TASK-16043` (`H4.3`): `C13` Full Graph Backup & Import with Declared Fidelity.
- `TASK-16044` (`H4.4`): `F04`, `F06`, `F07` Sync v2 Consent Fence, CAS Edits/Conflicts, Chat Attachment Manifests & Client Engine.
- `TASK-16045` (`H4.5`): `X06`, `X09` Grounded Citation Provenance Verification & Research Handoff Continuity.
- `TASK-16046` (`H4.6`): `R01`–`R03` Roleplay Persona Continuity, Dictionaries/World Books Debugger & Buddy Presentation.
- `TASK-16047` (`H4.7`): `M04`–`M05` Video Generation/Playback, Live Controls & Tombstones + `M10` Rollout-Gated Speculative Voice.
- `TASK-16048` (`H4.8`): Full Horizon 4 Verification, Bandit, Schema Lock, and Live Multi-Viewport Audit.
