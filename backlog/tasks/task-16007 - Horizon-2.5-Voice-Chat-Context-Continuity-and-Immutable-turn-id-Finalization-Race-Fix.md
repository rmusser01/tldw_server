---
id: TASK-16007
title: 'Horizon 2.5: Voice Chat Context Continuity and Immutable turn_id Finalization
  Race Fix'
status: Done
labels:
- webui
- chat
- backend
- voice
dependencies:
- TASK-16002
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implement H2.5 (M06-M09, D6, ADR-098): emit turn_id on all /api/v1/audio/chat/stream server frames (full_transcript, llm_delta, llm_message, tts_start, tts_done, interrupted), hydrate optional rich chat context (conversation_id, history, system_prompt, character_id, sampling overrides), retain interrupted partial text; refactor useVoiceChatMessages to Map<turnId, VoiceTurnState> with duplicate-final dedup, onInterrupted partial settlement, and chat-owner lease checks; pin dictation origin/caret (M06) and TTS revision invalidation (M07).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Backend audio_streaming.py emits turn_id on all turn frames, hydrates rich context, retains interrupted partials, and passes pytest + Bandit
- [ ] #2 All 5 D6/M08/M09 voice race & continuity scenarios pass across WebUI /chat and Extension Sidepanel
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed H2.5: Added correlated turn_id on all audio_streaming.py voice frames, backward-compatible v1 chat context hydration and partial interrupted turn retention, refactored useVoiceChatMessages to Map<turnKey, VoiceTurnState> with duplicate-final dedup, interruptTurn partial settlement, and owner-lease fencing, forwarded turnId/onInterrupted/chatContext in useVoiceChatStream, PlaygroundForm, and Sidepanel/Chat/form, and added dictation caret pinning + TTS revision invalidation. Verified with pytest (13/13), bandit (0 issues), and Vitest (35/35).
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
