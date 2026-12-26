---
id: TASK-17734
title: Choose which missing scope details may block a conflict
status: Done
created_date: 2026-12-23 00:16
labels:
- research-workspace
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two findings are a direct conflict only when all nine scope details are stated in both texts. Several of the ten true conflicts in the frozen evaluation never state some of them, so the release gate of nine out of ten cannot be met. Yes and no pairs already ignore unit and denominator. The owner decides whether other missing details should still block, be shown as a warning, or be fixed per question in the evaluation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Record the owner's choice and its reason in the design.
- [x] #2 The pair rules and the frozen evaluation follow that choice, with no conflict label on the other 20 pairs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The owner chose a warning over a block on 2026-12-23. The rule and its reason are in the design (Docs/Design/research-workspace-structured-drafts.md, D3).

The rule:
- A detail that neither source states no longer blocks a conflict or an agreement. The screen names it: "Neither source states: definition. Check that both findings mean the same thing."
- A detail that only one source states still blocks, and so does one that could not be confirmed or checked. Warning about every gap would have labeled pairs 08, 11 and 18 of the frozen set as conflicts.
- Two findings that share no stated detail at all are still not settled.

Changes that the rule made necessary:
- "Not stated" is now recorded only when the whole source was read. In a source longer than one 24,000-character window the detail may stand elsewhere, so it is "not checked" and blocks. TASK-17743 covers this limit.
- An answer that cannot be read is "not confirmed", not "not stated".
- The rules version is comparison-v4, so results made with the old rules are shown as outdated.

Tests: 11 cases failed before the change, one of them on a first version that counted "not applicable" as something in common. A hand-made reading of all 30 frozen pairs now goes through the rules, with measured and with yes or no directions: 10 of 10 conflicts and no conflict label on the other 20. Before the change it was 0 of 10. This shows what the rules allow. How well a real model reads the pairs is still open (plan step 4.6).

Verification:
- Pair rules and extraction 212 passed, store and pair rules 67 passed, API, jobs and extraction 288 passed. Screen 35 of 35, browser tests 12 of 12 on a production build.
- Real server and worker with a stand-in model: a detail left out by every report gives a direct conflict with the warning (1440 px), and one left out by a single report gives Not settled (360 px).
- Ruff, mypy, Bandit and ESLint report nothing new.

ADR required: no. This is a pair rule inside the design. ADR-360 covers storage and authority, which do not change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A detail that neither source states is now a warning on a conflict or an agreement. A detail that only one source states, or that could not be confirmed or checked, still blocks. On a correct reading the rules find all ten true conflicts of the frozen set and label none of the other 20. Long sources keep blocking until TASK-17743.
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
