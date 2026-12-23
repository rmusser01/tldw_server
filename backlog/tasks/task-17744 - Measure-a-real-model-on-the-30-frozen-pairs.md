---
id: TASK-17744
title: Measure a real model on the 30 frozen pairs
status: In Progress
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
- [ ] #1 A script runs the real extraction, checks and pair rules on each pair. The model sees only the question and the two texts.
- [ ] #2 The prompt names every field of the reply, because most providers never receive the schema.
- [ ] #3 One complete run is recorded with provider, model, rules version, fixture hash, confusion counts and every error.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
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
