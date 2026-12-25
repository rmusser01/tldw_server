---
id: TASK-17847
title: Make the nightly RAG quality evaluation search a library and skip unverified
  answers
status: To Do
labels:
- rag
- evaluations
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
services/quality_eval_scheduler.py runs its questions without a user or database, so it searches nothing. A question without a verification result also counts as fully faithful (1.0), so the published faithfulness gauge looks perfect when nothing was checked. Found in TASK-17848. The evaluation is off by default. Whose library it should search is a product decision: for example a named evaluation user, or a small corpus shipped with the dataset.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner decides which library the evaluation searches, and the monitoring guide says so
- [ ] #2 With the evaluation enabled, its questions retrieve documents from that library only
- [ ] #3 A question without a verification result is left out of the faithfulness average instead of counting as 1.0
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
