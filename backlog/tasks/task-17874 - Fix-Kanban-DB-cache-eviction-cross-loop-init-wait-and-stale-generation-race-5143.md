---
id: TASK-17874
title: Fix Kanban DB cache eviction, cross-loop init wait, and stale-generation race
  (#5143)
status: Done
labels:
- kanban
- bugfix
- concurrency
- retro-review
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remediate critical and important findings from retroactive review of PR #5143 in kanban_deps.py: guard maxsize attribute and <=0 cache eviction, handle cross-event-loop waiter cancellation and loop liveness, avoid stale failed-future reuse and lock-reentrant add_done_callback deadlock, and reject stale-generation DB publishes with 503.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Guarded cache eviction handles dict caches and maxsize<=0 without leaking instances
- [x] #2 Cross-event-loop waiter cancellation retries safely without hanging or cancelling unrelated waiters
- [x] #3 Stale failed pending futures are not reused and done callbacks register outside _kanban_db_lock
- [x] #4 Stale-generation initializations close the DB and raise 503 without corrupting health counters
- [x] #5 Regression tests and static gates pass with zero new findings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #6009 review fixes: folded owner loop into _kanban_db_pending tuple (keeps api_deps state at 5/5), handled executor RuntimeError -> 503 with single dispose_late_result helper, guarded cancelled health probe, replaced sleep/except-pass in concurrency tests with deterministic Event gate + contextlib.suppress. Verified 19 concurrency tests passing, guard/ruff/TQT clean.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed Kanban DB cache eviction for dict and maxsize<=0 caches, cross-event-loop waiter cancellation retry, stale failed-future reuse, lock-reentrant add_done_callback deadlock, stale-generation 503 enforcement, health counter ordering, and test fixture isolation (#5143). Verified 23 passed (16 concurrency + 7 FTS including dict cache HTTP test), 0 new ruff/mypy/guard/bandit findings. ADR required: no.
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
