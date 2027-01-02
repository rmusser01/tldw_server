---
id: TASK-17736
title: Check a saved table against more than the first five documents
status: To Do
created_date: 2026-12-23 00:24
labels:
- research-workspace
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Older limit found in the review of TASK-17058, not caused by it. The ledger passes every selected document to the claims engine, which looks at the first five and shows the judge three. A cell supported only by a later document looks unsupported.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A cell supported only by the sixth document is found, or the owner sees which documents were not checked.
- [ ] #2 Flashcard and table verification stay within their call budget.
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
