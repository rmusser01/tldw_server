---
id: TASK-16181
title: Restore Jobs regression probes after admission and lifecycle changes
status: In Progress
labels:
- jobs
- testing
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The TASK-15696 planning run on dev ab73ed676af9793b5995bf67066a5ed75e66e910 found 12 reproducible failures before any routing edits. Restore the stale probes in a separate test-only PR without weakening identity, lease, counter or lock assertions. Stop and split out any newly exposed product defect.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Repair the shared release parity setup on SQLite and PostgreSQL. Signed rescheduling now clears newly due queued deadlines (TASK-15721.1300). Exercise a genuinely non-null eligible timestamp before release so field clearing remains observable.
- [x] #2 Pass a real job identity to both direct SLA metrics tests. Retain metric labels and cardinality and do not change the production job_uuid requirement.
- [x] #3 Check owner-scoped idempotency (TASK-15721.1006) in SQLite Slides and both workflow backends: separate rows/UUIDs and stable replay for distinct owners, original row unchanged, same-owner collision and legacy null UUID protection intact.
- [x] #4 Patch clock and sleep where pg_migration_lock now uses them, preserving the real advisory-lock timeout scenario. Forward the existing conn in the lease recovery double for acquire and sweep without losing the injected missed reconciliation.
- [ ] #5 Run all 12 nodes, related Jobs modules and both complete Jobs splits with real PostgreSQL. Do not suppress tests, widen production behavior, or bundle changes with completion routing.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-10 diagnosis, paths under tldw_Server_API/tests/Jobs: parity/scenarios.py:483 fails twice before the release under test; test_jobs_metrics_flags_and_breaches_{sqlite,postgres}.py omit the required job_uuid after #4497. test_jobs_slides_generation_coordination_sqlite.py:2234 and four active other-owner/unowned cases in test_workflow_review_regressions.py:210 still expect global key collisions. Independent owner probes showed different IDs and stable replay, with the workflow legacy rows unchanged. test_job_retry_admission_index.py:528 targets jobs_failed_requeue instead of DB_Management/jobs_transaction_helpers.py; two test_jobs_lease_reclaim_budget_postgres.py:1031 cases reject the conn keyword. Serial reproduction and owner/signed-reschedule controls: /private/tmp/jobs-15696-baseline.0MrXne/{release,optin,focus,control}.xml. ADR assessment: test-only, no new decision; preserve ADR-058 and ADR-094. TASK-13938 already tracks the two unrelated encryption fixture skips.
Former local Jobs TASK-16179 in routing planning commit e964a92b3c. Renumbered because PR #4561 holds TASK-16179; TASK-16180 was the separate portability follow-up at planning time. This PR contains only the regression probe repairs.
Plan: Docs/superpowers/plans/2026-12-11-jobs-regression-probes.md. Confirmed red at origin/dev eac863246851aaa7b1a4ad7dde537e87d2a62016: all 12 affected nodes failed for the diagnosed reasons on the unchanged source; no skips or errors (/private/tmp/jobs-16179.RgKoOKQQ/probeRed.xml). ADR required: no, test-only restoration under ADR-058 and ADR-094. No TASK-15696 routing or separate portability changes.
2026-12-11: Repaired only seven test files. The twelve original nodes failed on the base and passed with no skips after repair (probeRed.xml, probeGreen.xml in /private/tmp/jobs-16179.RgKoOKQQ). Use a scheduled retry backdated by the shared helper so release must clear available_at. Verify exact SLA samples and UUID-scoped tags, stable per-owner replay and unchanged workflow legacy rows. Patch the clock at pg_migration_lock and forward conn while deliberately missing only post-recovery reconciliation. Independent local Superpowers review found no critical or important issues. Verified its one minor finding on both backends: JOBS_QUARANTINE_THRESHOLD=1 quarantined the setup job. Exempted only that call via quarantine=False; both cases passed retaining failure-streak assertions (thresholdRed.xml / thresholdGreen.xml).
Ruff, scoped Black, compile, whitespace and public/private boundary checks passed. Project-venv Bandit on the same seven files (B101 excluded) reported the same 3 existing findings on dev and candidate, no new findings or errors (bandit-base.json and bandit-head.json). First full runs were interrupted after host disk exhaustion caused PostgreSQL and SQLite I/O errors. Do not count those as passing. The 66-case prepared-disposition module passed separately without xdist (pgSingle.xml), avoiding the known random parameter ID in parallel collection.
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
