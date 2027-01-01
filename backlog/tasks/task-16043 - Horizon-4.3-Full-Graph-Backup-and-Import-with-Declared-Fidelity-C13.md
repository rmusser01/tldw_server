---
id: TASK-16043
title: 'Horizon 4.3: Full Graph Backup and Import with Declared Fidelity (C13)'
status: Done
labels:
- chat
- backend
- webui
- horizon-4
- chatbooks
dependencies:
- TASK-16042
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md. Upgrade Chatbooks v1.1 backend and WebUI backup/import to preserve full conversation graphs, lineage, settings, character snapshots, attachments, extra_json, and Dexie Canvas/session state with explicit Transcript Export vs Full Graph Backup fidelity manifests and divergent-ID conflict handling.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 chatbook_service.py exports and reimports plain characterless chats, fork lineage, settings, behavior_snapshot, tool_calls, extra_json, and non-image attachments with canonical-ID + content-hash divergence detection
- [x] #2 Declared fidelity manifest warns or fails explicitly on unsupported/lossy fields per Chatbooks v1.1 conflict policy
- [x] #3 Frontend conversation-export.ts and export-import.ts separate Transcript Export from Full Graph Backup and include sessionFiles, compareStates, settings, Canvas revisions, and annotations
- [x] #4 Unit tests verify round-trip fidelity, characterless chat import, divergence detection, and honest lossiness reporting
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered C13 declared-fidelity full graph backup and import across backend ChatbookService (neutral chats, lineage, settings, tool_calls, extra_metadata with provider_continuation_v1 stripped, canonical-ID + content-hash divergence detection, lossiness warnings) and frontend conversation-export.ts + export-import.ts (Transcript Export vs Full Graph Backup, sessionFiles, compareStates, Canvas documents/revisions/annotations). Verified with 2/2 backend pytest + 5/5 frontend Vitest.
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
