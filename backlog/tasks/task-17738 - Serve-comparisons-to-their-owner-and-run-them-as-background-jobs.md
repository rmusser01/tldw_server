---
id: TASK-17738
title: Serve comparisons to their owner and run them as background jobs
status: Done
created_date: 2026-12-23 01:18
dependencies:
- TASK-17818
labels:
- research-workspace
- studio
references:
- Docs/superpowers/plans/2026-12-17-disagreement-explorer.md
- Docs/ADR/360-workspace-private-comparison-drafts.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Stage 3 of the Disagreement Explorer plan: owner API, exact Jobs admission, the comparison job and its guarded installation. The service stays off by default until Stage 4 is evaluated.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Only the workspace owner can preview, request, read, correct or delete a comparison, and a denied read makes no model or Jobs call.
- [x] #2 Only the exact successful attempt installs, once, and only if sources, policy, access and revision still match.
- [x] #3 A canceled, failed or superseded attempt leaves the previous version unchanged.
- [x] #4 No question, source text, rationale or provider error reaches Jobs, status responses or logs, on SQLite and PostgreSQL.
- [x] #5 The service is off by default, and turning it off stops new requests, running jobs and installation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Follow Stage 3 in the plan. Tests first in test_comparison_api.py and test_comparison_jobs.py. Reuse the ledger API, its Jobs admission and its recovery scan. ADR required: no new one, ADR-360 covers it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Tests on the final code. SQLite: 172 API, job, store, ledger and worker tests, 197 evidence and rule tests, and 32 other Research Workspace tests passed. PostgreSQL: all 28 cases passed. One of them also reported "out of shared memory" while its test database was being removed, which is a limit of the shared test container. Shared Claims tests: 260 passed and 1 failed. The failure, test_aps_extraction_deadline_keeps_event_loop_responsive_and_degrades, is a timing test that also fails on the code from before this work (3 of 5 runs on a loaded machine).

Gates: Ruff and mypy ratchets, suppressions guard and API contract pass. Bandit has 0 findings.

An independent review found nothing critical and six important problems. All six are fixed, each with a test that failed first. The smaller ones left are in TASK-17740.

Found on the way: on PostgreSQL the worker could not save a result, because closing its connection ended its database operation. Claim Ledger rechecks failed the same way, and both are fixed. Also on PostgreSQL, a savepoint transaction after a plain read in the same operation is never committed, so its write is lost. The private stores no longer use it. Other modules still do: TASK-17739.

Not covered: no real model was used, and Jobs ran on SQLite in every test.
Branch review 2026-12-23 (Fable): the ten server findings are fixed. The comparison rules are now comparison-v6.
Second review: the Research Workspace output worker now starts by default. Startup and the capability answer ask one rule (research_workspace_output_worker_enabled). In sidecar mode it runs only where RESEARCH_WORKSPACE_OUTPUT_JOBS_WORKER_ENABLED is true, because no sidecar entry runs it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Owners can preview, request, read, correct, cancel and delete comparisons through six private routes, and a background job builds them. Only the exact successful attempt installs, once, if sources, policy, access and revision still match. A run that learned nothing fails instead of replacing earlier findings. Canceling stops the model calls within seconds. Comparisons run in their own worker loop, one per account at a time. The service is off by default behind RESEARCH_WORKSPACE_COMPARISONS_ENABLED.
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
