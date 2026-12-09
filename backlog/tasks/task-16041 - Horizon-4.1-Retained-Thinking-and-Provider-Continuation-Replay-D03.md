---
id: TASK-16041
title: 'Horizon 4.1: Retained Thinking and Provider Continuation Replay (D03)'
status: Done
labels:
- chat
- backend
- webui
- horizon-4
- thinking
dependencies:
- TASK-16040
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR check: ADR required: yes; ADR path: Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md. Preserve structured thinking/reasoning blocks and provider continuation handles on canonical messages, replay retained thinking only on compatible same-provider branch continuity, and strip run-bound continuation handles across fork/export boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 retained_thinking_v1 and provider_continuation_v1 allow-listed in generation_metadata, ChaChaNotes metadata_extra, Dexie metadataExtra, and native_fork_projection
- [x] #2 streaming_utils.py, chat_service.py, and streaming-chunks.ts preserve structured thinking blocks without losing provider continuation metadata
- [x] #3 generate-history.ts and backend history replay preserve retained thinking only when provider/model/signature continuity matches and strip continuation handles on fork
- [x] #4 Unit tests cover backend + frontend retained thinking persistence, replay eligibility, and fork stripping
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Delivered D03 retained thinking (retained_thinking_v1) and run-bound provider continuation (provider_continuation_v1) across backend persistence, streaming/non-streaming settlement, native_fork_projection stripping, and WebUI streaming-chunks/generate-history/chatModePipeline. Verified with 28/28 backend pytest + 110/110 native_fork_projection pytest + 14/14 frontend Vitest.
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
