---
id: TASK-16047
title: 'Horizon 4.7: Video Generation/Playback, Live Video Controls, Tombstones, and
  Rollout-Gated Speculative Voice (M04-M05, M10)'
status: Done
labels:
- chat
- backend
- webui
- horizon-4
- media
- voice
dependencies:
- TASK-16042
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md. Add chat video generation/playback and live video session controls with explicit save_copy promotion and source-defined video_tombstone_v1 durability across fork/export/sync, plus rollout-gated speculative voice turn promotion.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Backend /api/v1/videos/generations and /api/v1/videos/live/* support ephemeral preview, explicit save_copy durable promotion, and source-defined video_tombstone_v1 preserved across fork/export/sync
- [x] #2 WebUI /chat renders inline video playback, explicit Save copy, live video controls, and honest video tombstone cards
- [x] #3 Speculative voice turn promotion gated behind voice_speculative_turn_v1 (default 0% / opt-in), restricted away from retrieval/citation/tool-authority turns, promoting only winning commit-matching attempts and retracting superseded audio/messages
- [x] #4 Backend pytest and frontend Vitest verify video persistence/tombstones and speculative voice promotion/retraction invariants
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered M04-M05 chat video generation/ephemeral playback, explicit save_copy promotion, zero-persistence live video controls, source-defined video_tombstone_v1 (allow-listed in native_fork_projection.py), and ChatVideoCard UI; plus M10 rollout-gated speculative voice coordinator/promoter (voice_speculative_turn_v1 default 0%, blocked on RAG/citations/executable tools, single-winner promotion + full superseded retraction). Verified with 2/2 backend pytest + 6/6 frontend Vitest.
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
