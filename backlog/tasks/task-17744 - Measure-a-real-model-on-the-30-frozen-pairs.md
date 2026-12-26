---
id: TASK-17744
title: Measure a real model on the 30 frozen pairs
status: Done
labels:
- research-workspace
dependencies:
- TASK-17734
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plan step 4.6 of the Disagreement Explorer: put the 30 frozen pairs through the real comparison with a real model and score them. The release gate is at least 9 of 10 true conflicts and no conflict label on the other 20. The switch stays off until a model passes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A script runs the real extraction, checks and pair rules on each pair. The model sees only the question and the two texts.
- [x] #2 The prompt names every field of the reply, because most providers never receive the schema.
- [x] #3 One complete run is recorded with provider, model, rules version, fixture hash, confusion counts and every error.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Two runs on 2026-12-23 with Muse-Glimmer 1.5 30B Q8_0 on this Mac. Run 1 (rules v4) was stopped at 16 of 30 pairs, because the gate could no longer be met: 1 of 6 conflicts, no false one. Run 2 (rules v5, TASK-17748) is complete: 8 of 10 conflicts, no conflict label on the other 20. Every error is in the plan's release record.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A script runs the real comparison on the frozen pairs and scores it. The first prompt never named its reply fields, which made every direction unknown. That is fixed and tested. The best complete run found 8 of 10 conflicts with no false conflict. The gate needs 9, so the switch stays off. TASK-17749 covers new pairs and a model that passes.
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
