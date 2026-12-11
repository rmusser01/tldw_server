---
id: TASK-16182
title: Keep legacy CI below the GitHub workflow file size limit
status: In Progress
labels:
- ci
- github-actions
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
GitHub Actions rejects .github/workflows/ci.yml before creating jobs when it exceeds the 500 KiB workflow file limit. The first dev zero-job push started at 512253 bytes; the previous head was 511818 bytes. Restore startup without changing CI coverage or routing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The legacy workflow stays below the GitHub file size limit and a CI contract test detects a regression.
- [x] #2 All parsed workflow jobs, shard rows, triggers, permissions and release outputs are unchanged.
- [ ] #3 The repair is published as a separate draft PR without merge or auto-merge.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment: no new ADR. ADR-096 governs release qualification and ADR-106 governs dev sanity checks; neither changes. Plan: confirm the size boundary, add a failing size test, reuse identical native matrices, then validate workflow contracts and publish.
Verified dev zero-job run 48232018982 crossed from 511818 to 512253 bytes; run 48755318724 has zero jobs at 523426 bytes. The repair is 354751 bytes with all 26 parsed jobs and top-level policy identical. The existing actionlint job now checks the limit. Its Bash guard rejected the exact base workflow, accepted the repair, accepted 512000 bytes, and rejected 512001 bytes. Pinned actionlint 1.7.12, scoped Ruff, Bandit and git diff --check passed. Workflow contract suite: 411 passed, one exact-dev-reproduced pre-existing failure for four unassigned Admin test files, left out of this startup fix.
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
