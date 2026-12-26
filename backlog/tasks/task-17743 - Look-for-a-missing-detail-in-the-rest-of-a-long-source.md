---
id: TASK-17743
title: Look for a missing detail in the rest of a long source
status: To Do
labels:
- research-workspace
dependencies:
- TASK-17734
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Compare evidence looks for the nine scope details only in the 24,000-character window that holds the finding. A longer source may give a detail elsewhere, so a detail that is missing near the finding is recorded as not checked and still blocks a conflict (TASK-17734). Pairs with long papers will therefore often stay not settled. A second pass over the other windows could find the detail or show that the source leaves it out. It costs more model calls, so measure first how many long pairs are affected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The share of long-source pairs that stay not settled only because of this limit is measured with a real model.
- [ ] #2 A detail given in another window of the same source is found and confirmed there, or the source is shown to leave it out.
- [ ] #3 The number of model calls shown before a run includes the extra pass.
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
