---
id: TASK-16494
title: RPG - Handle AI GM completions that outlast the standard browser request deadline
status: To Do
labels:
- rpg
- webui
- performance
references:
- Docs/superpowers/evidence/TASK-16492/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16492 used the existing llama.cpp model on port 9931. A real GM completion took 30.624 seconds including 28.334 seconds of inference. The GM browser aborted at 10.034 seconds and required Retry turn to recover a saved reply. Normal reads continued. Investigate completion-specific progress and automatic safe recovery without changing the standard deadline for unrelated requests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Test an inference lasting beyond the normal browser deadline. Distinguish pending, saved and failed outcomes with no duplicate generation, input or event.
- [ ] #2 Verify recovery with a real linked chat and two accounts while preserving default request and pool settings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
After server completion the existing Retry turn returned a saved receipt with Idempotency-Replayed true in 272 ms. Two GM turns advanced history from 1 to 5 with two total application calls to port 9931. No second model call on retry.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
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
