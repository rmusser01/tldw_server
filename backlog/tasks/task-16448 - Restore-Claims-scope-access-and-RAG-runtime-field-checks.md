---
id: TASK-16448
title: Restore Claims scope access and RAG runtime field checks
status: In Progress
labels:
- rag
- regression
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The pipeline structure suite on dev bd40cb93a2 reports two regressions independently of PRs #4867 and #4949. Route the Claims stage through the shared pipeline scope accessor and account for evaluation_query_embedder in the runtime inventory.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The claims path observes the shared scope accessor, including a substituted scope in the managed database test.
- [x] #2 The pipeline inventory names the evaluation embedder and checks all 250 fields across the existing 17 groups.
- [x] #3 Run the structure and focused claims tests, static checks and Bandit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced two failures with 23 passing structure checks on unchanged dev. ADR assessment against Docs/ADR/README.md found no new decision required. Restore the existing TASK-13950.24 stage conventions and retain the field introduced by b81615e09b.
On bd40cb93a2 the scoped test saw only the media ID and limit with a substituted pipeline scope. Kept the no-scope control and checked all three scope filters. The field count now covers the evaluation embedder explicitly. All 256 pipeline, structure and generation tests passed. All 407 combined checks passed with the latest #4867 and #4949 changes. Ruff and mypy passed. Bandit reported no production issues and one extra test assertion.
Rebased unchanged onto dev 7df9a0e8c2 for the separately authorized repair. All 256 checks passed again with no skips. Ruff and mypy passed. Bandit results match the reviewed patch. No API or documentation change is required. Verification covers both scope variants and all runtime groups. Awaiting the merge queue.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Claims uses the shared pipeline scope accessor. The structural check now requires evaluation_query_embedder and the matching 250 fields in 17 groups.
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
