---
id: TASK-16548
title: Read the full dev merge queue beyond 1000 open pull requests
status: Done
labels:
- ci
- merge-queue
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Queue run 49839764852 failed after 40 GraphQL pages with more than 1000 open PRs into dev. Keep small pages and make queue decisions only after reading the complete line.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Read through the final page beyond 1000 open PRs without increasing the 25 PR request size.
- [x] #2 Preserve ordering and transient retries and fail before acting on an incomplete line.
- [x] #3 Add regressions for queues exceeding 1000 PRs and verify the merge queue suites.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This restores the complete queue read in ADR-063 and ADR-111 without changing eligibility, actions, batching, or workflow permissions.

On dev c56e1e7fdd7 the original reader passed at 1,000 but failed at 1,001 and 1,027, reproducing run 49839764852. It also reread invalid cursors until the cap. Tests now cover the oldest armed PR on the last page, missing or cyclic cursors, empty continuation pages, and a page 41 outage with retries and no writes.

python -m pytest -q -p pytest_asyncio.plugin tldw_Server_API/tests/CI/test_merge_queue*.py -rs: 798 passed, one existing Bash 4+ license-dispatch test skipped on macOS Bash 3. A read-only read_prs(Gh()) via gh api returned all 1,027 distinct PRs in 42 pages. GitHub reported 1,027 both before and after the read. No queue action ran. Bandit on Helper_Scripts/ci/merge_queue.py and git diff --check passed. Whole-file Ruff reproduced two existing findings on unchanged test lines 3 and 88. python Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev --jobs 0 passed all seven phases, including 265 changed-file tests. The mypy ratchet found no files in its scope.
Rebased on f77db8f97ae and renumbered this task to preserve the upstream PostgreSQL fixture task. The upstream 80-page limit failed the new cases at 2,001 and 2,027 PRs and prevented the page 81 retry test from reaching the outage. Retained draft backlog coverage and verified that an unreadable page 41 or 81 exhausts retries before any writes. On the reconciled tree, python -m pytest -q -p pytest_asyncio.plugin tldw_Server_API/tests/CI/test_merge_queue*.py -rs passed 803 tests with one existing Bash 4+ skip. python Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev --jobs 0 passed all seven phases, including Bandit. The diff check passed.
After rebasing on 9a44d267acf, independent review found no blockers and suggested expanding the draft case. Added a single armed PR behind 2,026 drafts. The full merge queue suite passed 804 tests with the same one Bash 4+ skip.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The queue follows GraphQL cursors through the last page at 25 PRs per request. An invalid continuation or unreadable page aborts the pass before any queue writes. The separate REST limits and retry policy are unchanged.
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
