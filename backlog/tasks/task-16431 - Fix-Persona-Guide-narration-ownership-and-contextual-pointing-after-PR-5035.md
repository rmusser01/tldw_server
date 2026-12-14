---
id: TASK-16431
title: Fix Persona Guide narration ownership and contextual pointing after PR 5035
status: Done
labels:
- webui
- tutorials
references:
- https://github.com/rmusser01/tldw_server/pull/5069
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep opt-in narration scoped to its tour and browser speech owner. Offer matching controls to the guide and retire pointers that no longer match.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Account changes and tab hiding stop narration even between steps.
- [x] #2 Unrelated speech hook cleanup leaves playback intact and foreground speech still takes priority.
- [x] #3 Chat questions use real available controls without walkthrough fallbacks.
- [x] #4 Reused nodes lose stale guide pointers.
- [x] #5 Regression tests and focused UI checks pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up to #5035. Plan in IMPLEMENTATION_PLAN_persona_guide_5035_followup.md. No new ADR required. Existing Chat, speech and Buddy boundaries from ADR-009, ADR-046 and ADR-137 are unchanged.
Reproduced all four review findings on dev with seven failing cases. Two further tests exposed foreground handoff and clip-to-browser cleanup failures. Added nine cases across the launcher, real Joyride and useTTS suites. Updated both copies of the Tutorial System Developer Guide. The temporary three-stage implementation plan was completed and removed.
Verified 402 passing tests across 28 Vitest files, focused TypeScript, ESLint, docs parity, unique task IDs and git diff --check. Bandit found no Python in scope and reported zero findings. Tests use jsdom and simulated provider boundaries. No live provider or browser session was run for this follow-up.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The tour now revokes narration consent across step transitions. Only active speech owners stop native playback during cleanup. Contextual questions identify available Chat controls, and a pointer closes when its element ceases to match.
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
