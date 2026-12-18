---
id: TASK-16775
title: 'Resolve four #3132 backlog collisions after integrating dev'
status: Done
labels:
- backlog
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The repository ID gate reports duplicate numbers for four branch-local Chat and Notes tasks. Preserve dev records and make this branch reviewable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Identify the dev owner for every duplicate and check references.
- [x] #2 Renumber only branch records with backlog-py and retain old numbers for traceability.
- [x] #3 Verify the required ID and format gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Restore task uniqueness under ADR-084 using the existing ADR-059 editor. Confirmed origin/dev owns the documentation, queue and PostgreSQL records. Existing external references concern queue changes and remain untouched.
Required ID scan initially reported four duplicates. Renumbered 16471, 16474, 16476 and 16548 to 16776 through 16779 respectively. Remote dev and open PR maximum verified as 16554. python Helper_Scripts/ci/check_backlog_task_ids.py . now passes and backlog_py task normalize --check passed for all five records. The pytest format check uses committed HEAD so it initially tried to open deleted paths. Rerun after commit. Markdown only, no Bandit or runtime UI changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserved the four upstream tasks and the original numbers in each renumbered local record. Open PRs may still change ID availability before merge.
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
