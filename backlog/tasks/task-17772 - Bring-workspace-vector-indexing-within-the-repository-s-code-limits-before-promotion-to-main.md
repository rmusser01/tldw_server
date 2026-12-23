---
id: TASK-17772
title: Bring workspace vector indexing within the repository's code limits before
  promotion to main
status: To Do
labels:
- ci
- rag
- jobs
dependencies:
- TASK-12020.45
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The tests/lint ratchets run only for PRs that do not target dev. TASK-12020.45 added 27 violations there, inside tests that already failed at its merge base: 16 direct settings reads, 6 layering imports (DB_Management to Embeddings and RAG, Workspaces to API_Deps), 2 oversized functions (_complete_job and _retrieve_vector), 2 endpoint monkeypatches and 1 undocumented setting. TASK-16564 reset those limits on dev afterwards, so do this together with merging current dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 With current dev merged, tests/lint reports no violation caused by TASK-12020.45 files, without raising a limit
- [ ] #2 guard_python_suppressions_and_todos.py reports no suppression without a reason in the vector indexing tests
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
