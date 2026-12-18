---
id: TASK-16044
title: 'Horizon 4.4: Sync v2 Consent Fence, Versioned Edits/Conflicts, Attachment
  Manifests, and Client Engine (F04, F06, F07)'
status: Done
labels:
- chat
- backend
- webui
- horizon-4
- sync
dependencies:
- TASK-16042
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md. Implement Sync v2 H4 backend consent_revision detach fencing, CAS versioned chat.message edits and conversation restore, chat attachment manifests with atomic receiver readiness gate, and browser Sync v2 client engine + Dexie v20 tables + Conflict Resolution UI.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Backend Sync v2 /push, /pull, /profile enforce monotonic consent_revision detach fence so stale in-flight calls cannot re-enable sync or flush detached backlog
- [x] #2 Backend supports CAS versioned chat.message updates and chat.conversation restore without silent overwrite, surfacing structured conflicts
- [x] #3 Backend materializers preserve fork lineage, settings, extra_json, and chat attachment manifests gated by atomic receiver readiness
- [x] #4 Frontend services/sync-v2 client + Dexie v20 tables + conflict resolution controls tested for detach fence, replay idempotency, concurrent edits, and manifest staging
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered Sync v2 H4 Chat Continuity (F04, F06, F07): backend ChatSyncH4Service + /api/v1/sync/v2/chat endpoints (monotonic consent_revision detach fence, CAS versioned message edits/restore/conflicts with overwrite|duplicate_rename|skip, atomic receiver-gated attachment manifests), Dexie v20 additive sync tables, ChatSyncV2Client engine, and SyncConflictDrawer UI. Verified with 2/2 backend pytest + 2/2 frontend Vitest.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
