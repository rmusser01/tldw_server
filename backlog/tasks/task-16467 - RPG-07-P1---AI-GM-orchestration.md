---
id: TASK-16467
title: RPG 07 P1 - AI GM orchestration
status: Done
labels:
- rpg
- P1
dependencies:
- TASK-16466
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Turn a player action into narration and reviewable consequences.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use current state and rules evidence to interpret actions and request checks when needed.
- [x] #2 Present narration with dice and evidence, then propose changes under session authority.
- [x] #3 Test a multi-turn flow, invalid model output, retries and rejection with mocked providers.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 7 of 12. Dependencies track the requested delivery order.
ADR assessment: No new architecture rule. Use explicit linked roleplay and pending changes under ADR-346, immutable event history under ADR-345 and frontend checks under ADR-325. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md. Design: Docs/Design/RPG-gameplay.md.
ADR-346 governs consent, saved replies and pending suggestions. No new decision. Verification: 21 Vitest cases passed. Two-turn FastAPI test with mock provider and real check, retry, saved proposal and rejection passed. Scoped TypeScript and lint passed. No runtime Python changed, so Bandit was not applicable.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Optional GM turns combine rules evidence, saved character conversations and human-confirmed checks. Suggested notes, scenes and quests stay pending until reviewed.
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
