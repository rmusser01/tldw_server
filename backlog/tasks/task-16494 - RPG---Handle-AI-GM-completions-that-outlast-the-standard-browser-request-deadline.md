---
id: TASK-16494
title: RPG - Handle AI GM completions that outlast the standard browser request deadline
status: Done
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
- [x] #1 Test an inference lasting beyond the normal browser deadline. Distinguish pending, saved and failed outcomes with no duplicate generation, input or event.
- [x] #2 Verify recovery with a real linked chat and two accounts while preserving default request and pool settings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
After server completion the existing Retry turn returned a saved receipt with Idempotency-Replayed true in 272 ms. Two GM turns advanced history from 1 to 5 with two total application calls to port 9931. No second model call on retry.
After the cold-install regression passed, investigate recovery with the saved roleplay fence, owner-scoped reads and the original receipt. Plan in Docs/superpowers/evidence/TASK-16495/README.md. No new ADR. Preserve explicit context and GM publication under proposed ADR-346 and ADR-347.
All 25 composer tests and the 134-test frontend selection passed. ESLint clean. Bandit applies to Python only. Chrome timed out at 10.010 s and observed progress. After the exact saved tail appeared the original identifiers recovered the receipt automatically in 177 ms, 42.464 s total. The server generated once in 39.315 s. Two total inputs, two generations and history version 5. Rejoining showed the approved line exactly once. No browser or pool overrides. Evidence and plan results in Docs/superpowers/evidence/TASK-16495/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The GM waits for the original saved reply using scoped chat reads after timeout. Only a matching successor can trigger receipt replay. Divergence stops recovery and a bounded wait offers Check for reply without generating a second turn.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
