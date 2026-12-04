---
id: TASK-16019
title: Include the RAG retrieval owner regression in the required CI suite
status: In Progress
labels:
- ci
- rag
- github
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/3735
- https://github.com/rmusser01/tldw_server/pull/4333
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The required workflow contract fails on dev and in #3735, the copy-lint PR for #3132. The existing RAG retrieval owner test imports the unified pipeline but is missing from the required RAG job and its path registry.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The existing RAG retrieval owner integration test is listed in the required pipeline job and the Python gate registry.
- [x] #2 The existing workflow parity and registry coverage checks pass, and the newly registered owner regression passes under the CI pytest settings.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The fix keeps the repository’s existing required RAG gate and its explicit test registry. It adds an existing integration test to the two inventories governed by TASK-13950.24. Plan: IMPLEMENTATION_PLAN_rag_retrieval_owner_ci_gate.md.
Reproduced the missing-file contract on origin/dev 9eb144821c. Registered the existing owner regression in the Python gate inventory, the required workflow command, and the workflow JUnit verification list. 304 relevant workflow contract, path classifier, and owner regression tests passed with CI pytest settings. The JUnit module matching found all 10 owner cases with no failures or skips. Bandit and git diff --check passed. Independently reproduced the existing Embeddings shard inventory assertion, which reads unchanged .github/workflows/ci.yml and expects test_dedup_banding.py in a full-suite shard.
Draft PR #4333. Trial merges succeeded with #3735, #4332, and #4240, and both workflow lists retained the registered owner regression in the trial trees.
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
