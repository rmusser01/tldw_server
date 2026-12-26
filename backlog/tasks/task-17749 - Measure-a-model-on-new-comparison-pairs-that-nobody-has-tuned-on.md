---
id: TASK-17749
title: Measure a model on new comparison pairs that nobody has tuned on
status: To Do
labels:
- research-workspace
- comparison
dependencies:
- TASK-17748
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 30 frozen pairs showed which rules to change (TASK-17748), so they are no longer an independent test. The best run found 8 of 10 conflicts with no false one, and 9 are required. A release decision needs new pairs and a model that passes on them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 At least 10 conflicts, 10 context differences and 10 unresolved cases on new topics, written without looking at the current errors, with a recorded fixture hash.
- [ ] #2 Each question can be answered from one document alone. Frozen pair 30 could not.
- [ ] #3 One complete run is recorded with provider, model, rules version, confusion counts and every error, with the call limits that the app really uses.
- [ ] #4 The owner chooses the model. A pass is at least 9 of 10 conflicts and no conflict label on the other pairs.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Measure the rules comparison-v6. The branch review of 2026-12-23 changed them after run 2, so run 2 (comparison-v5, 8 of 10 conflicts) says nothing certain about them.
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
