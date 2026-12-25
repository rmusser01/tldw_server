---
id: TASK-16042
title: 'Horizon 4.2: Public Native Fork with Assets, Character Snapshot, and Atomic
  Recovery (B01-B03)'
status: Done
labels:
- chat
- backend
- webui
- horizon-4
- fork
dependencies:
- TASK-16041
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/050-native-chat-fork-storage-lifecycle.md and Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md. Complete ADR-050 H2 public native fork protocol with rich asset adoption, fork-of-fork bundles, frozen character/persona snapshots, burned-receipt replay protection, and atomic WebUI fork + temporary fork promotion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Public /api/v1/chat/native-forks endpoints (capabilities, capture, execute, resolve, asset context) live and owner-fenced
- [x] #2 NativeForkStore.commit_fork adopts candidate assets, supports fork-of-fork native bundles, freezes character/persona snapshot behavior, and records parent/root lineage
- [x] #3 Frontend chat-history-selection.ts uses atomic native_atomic_v1 protocol with burned-receipt recovery and temporary fork save-as-independent-root
- [x] #4 Backend pytest and frontend Vitest verify duplicate-free replay, asset retention, snapshot behavior, and failure recovery
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered ADR-050 H2 public native fork protocol (B01-B03): frozen_history_behavior.py, NativeForkStore.commit_rich_fork/promote_temporary_fork/update_asset_context_flag, public /api/v1/chat/native-forks endpoints mounted in core.py, and WebUI native-fork-client.ts + PlaygroundChat.tsx capability unlock. Verified with 56/56 backend pytest + 113/113 frontend Vitest.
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
