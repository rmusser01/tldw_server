---
id: TASK-17867
title: 'Fix VoiceAssistant LLM user-context quota/moderation bypass (#5221), session
  concurrency/cancel ownership (#5225, #5217), WS cancel/STT races (#5232), and regex
  ReDoS (#5220)'
status: Done
labels:
- bug
- security
- voice-assistant
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Retroactive review follow-up remediating Critical and Important defects in VoiceAssistant (#5221, #5225, #5217, #5232, #5220). ADR required: no (bugfixes within existing VoiceAssistant and LLM gateway context contracts).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Bind llm_call_context(user_id=...) in VoiceAssistant/llm.py request_reply and bind_llm_call_user in WS /assistant; catch VoiceProviderError in dry_run; align Stage 2/4 persona scope
- [x] #2 Mutate local session object across router.py turn processing; guard session.py cancel_pending on owner and PROCESSING state; release DB lock when _persist_session fails; sync WS session_id on replacement
- [x] #3 Guard router.py refresh-failure clear on AWAITING_CONFIRMATION; scope persona.py voice command delete to persona_id; parameterize integer flags in db_helpers.get_voice_command_counts
- [x] #4 Preserve workflow_cancel ack on timeout/error race, prevent post-terminal unwind, bound STT executor; bound multi-slot regex compilation and reject whitespace-only slots in registry.py
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed VoiceAssistant LLM llm_call_context(user_id=...) and WS bind_llm_call_user (#5221 C1), dry-run VoiceProviderError mapping (#5221 I2), local session mutation across turn execution and _persist_session lock release (#5225 C1/I1), cancel_pending owner/PROCESSING guards (#5225 C2), WS replacement session_id sync (#5225 I2), refresh-failure AWAITING_CONFIRMATION guard (#5217 I1), persona.py scoped delete (#5217 I2), get_voice_command_counts integer params (#5217 I3), workflow_cancel ack race and STT concurrency semaphore (#5232 I1/I3), and multi-slot ReDoS/whitespace slot guards (#5220). Verified with VoiceAssistant test suites + 0 new ruff/mypy/guard/bandit findings. ADR required: no.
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
