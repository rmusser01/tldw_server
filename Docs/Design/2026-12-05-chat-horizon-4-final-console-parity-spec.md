# WebUI `/chat` Horizon 4 — Final Chatbook Console Parity Specification

**Date:** 2026-12-05
**Status:** Approved for Implementation (`TASK-16040`–`TASK-16048`)
**Governing ADRs:** `ADR-050`, `ADR-097`, `ADR-139`, `ADR-140`, `ADR-138`
**Parity Coverage:** Closes remaining **16 / 90** rows (`74 / 90` → **`90 / 90` = 100%**)

## ADR Check

- **ADR required:** yes
- **ADR path:** `Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md`
- **Reason:** Locks down cross-layer persistence, fork safety, Sync v2 detach/CAS/manifest fences, citation verification, video tombstones, and rollout-gated speculative voice promotion without changing `ChaChaNotes_DB` DDL.

## Scope & Parity Row Mapping (16 Rows)

| Slice | Task | Parity Rows | Core Deliverable |
| --- | --- | --- | --- |
| `H4.0` | `TASK-16040` | Governance | `ADR-138`, this specification, Backlog tasks `TASK-16040`–`TASK-16048`. |
| `H4.1` | `TASK-16041` | `D03` | Structured `retained_thinking_v1` & `provider_continuation_v1` in `message_metadata.extra_json` / Dexie `metadataExtra`; streaming capture; same-provider/intact-signature replay; unconditional continuation stripping on fork/export/sync. |
| `H4.2` | `TASK-16042` | `B01`, `B02`, `B03` | Public `/api/v1/chat/native-forks/{capabilities,capture,resolve}`, `POST /api/v1/chat/native-forks`, asset context PATCH; `NativeForkStore.commit_fork` asset adoption, fork-of-fork `native_bundle_json`, frozen character/persona snapshot (`frozen_history_behavior.py`), lineage; frontend `native_atomic_v1` protocol + temporary fork → explicit independent root save. |
| `H4.3` | `TASK-16043` | `C13` | Chatbooks v1.1 full-graph export/import (plain characterless chats, lineage, settings, `behavior_snapshot`, `tool_calls`, `extra_json`, non-image assets, Canvas sidecars, canonical-ID + content-hash divergence detection, declared fidelity manifest); frontend explicit `Transcript Export` vs `Full Graph Backup` including `sessionFiles`, `compareStates`, settings, Canvas revisions, and annotations. |
| `H4.4` | `TASK-16044` | `F04`, `F06`, `F07` | Sync v2 backend `consent_revision` detach fence on `/profile`/`/push`/`/pull`, CAS versioned `chat.message` edit + `chat.conversation` restore, full chat metadata + chat attachment manifests with atomic receiver readiness gate; browser Sync v2 client (`services/sync-v2/`) + Dexie v20 (`syncConsentState`, `syncOutbox`, `syncConflicts`, `syncAttachmentManifests`) + Conflict Resolution UI. |
| `H4.5` | `TASK-16045` | `X06`, `X09` | Backend citation provenance verification (`verified | drifted | deleted | locked` without silent redirect); full provenance preservation across `ragMode.ts`, `format-docs.ts`, `chatModePipeline.ts`, `workspace-rag-sources.ts` (media/note/chat/web); validated `onSourceClick` & disclosure badges in `MessageSource`/`PlaygroundChat`; initial linked Research launch from `/chat`, resilient staged context persistence without resurrecting dismissed active context, stable `ResearchRunStatusStack` + duplicate `run_id` guard + persisted `research_provenance_v1`. |
| `H4.6` | `TASK-16046` | `R01`, `R02`, `R03` | `R01` tracked persona continuity & clean impersonation scoping without contaminating ordinary chats; `R02` real conversation `worldBookIds`/`dictionaryIds` wiring in `Playground.tsx` + `ConversationContextPopover`, live server `lorebook_diagnostics` in `LorebookDebugPanel.tsx`, inline Dictionary activation/replacement debugger; `R03` Buddy `"listening"` state tied to dictation + main `/chat` live streaming/voice, and removing `config?.accessToken` from `IndependentBuddyHost` remount key. |
| `H4.7` | `TASK-16047` | `M04`, `M05`, `M10` | Video generation/playback (`/api/v1/videos/generations`), live video session controls (`/api/v1/videos/live/*`), explicit `save_copy` durable promotion, source-defined `video_tombstone_v1` preserved across fork/export/sync, inline `/chat` video player/controls/tombstone card; rollout-gated speculative voice (`voice_speculative_turn_v1` default `0%`), blocked on retrieval/citation/tool-authority turns, atomic commit-matching `attempt_id` promotion & full superseded retraction. |
| `H4.8` | `TASK-16048` | Verification | Backend pytest, Bandit `0`, `ChaChaNotes_DB.py` untouched lock, Frontend Vitest + Sidepanel regression + semantic token guard, `tsc --noEmit`, scoped ESLint, `backlog-py task normalize --check`, live multi-viewport Light/Dark audit (`1440×900`, `1024×768`, `390×844`). |

## Non-Negotiable Architecture & UI Constraints

1. **Zero `ChaChaNotes_DB.py` DDL changes:** Verified via `git diff --stat -- tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py` returning empty.
2. **Calm-by-default `/chat` (`ADR-097`):** New controls (Sync Conflicts, Dictionary/World Book debuggers, Live Video controls, Speculative Voice toggle, Native Fork recovery) stay tucked inside drawers, popovers, inline message disclosure cards, or conditional Zone 4 panels—never adding ambient chrome to ordinary chats.
3. **Semantic Tailwind tokens only:** Pass `tailwind-semantic-tokens.guard.test.ts`; pair `bg-primary` with `text-primary-foreground`, never `text-white` or raw hex/palette classes.
4. **Honest failure & rollout states:** Never fake video persistence, never silently redirect broken citations, never overwrite divergent IDs/edits silently, and keep speculative voice strictly opt-in (`0%` default).
