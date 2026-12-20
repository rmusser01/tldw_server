---
id: TASK-16935
title: Phase 4 owner isolation review for 275 remaining table names
status: In Progress
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review TASK-16933 residual stores with emphasis on credentials, shared media and background workers. Repair confirmed gaps and record the remaining scope.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reconcile all 217 open and 58 SQLite entries with scope evidence
- [x] #2 Regression test and correct confirmed ownership failures
- [ ] #3 Run focused tests and security validation and record remaining risks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply existing owner boundaries including Docs/ADR/047-per-user-audio-preset-ownership.md. Related TASK-13950.87 for credential storage. Plan IMPLEMENTATION_PLAN_phase4_owner_isolation.md.
Docs/Operations/phase4_table_review.csv reconciles 275 names. Restricted PostgreSQL role, queue and media suite passed 43 tests including owner collision tests on memory, SQLite and PostgreSQL. Sandbox migration tests rerun with pg_temp_db fixture. No deployed data touched.
Connector endpoint now supplies the account owner through insert. Token update checks ownership at write time. All 51 selected endpoint, ownership, token and SQLite checks plus 8 isolated PostgreSQL connector cases passed. Bandit and Ruff delta clean.
SQLite ACP deletion now requires user_id at the persistence layer. The stale lookup, service ownership, and inventory tests passed with the ACP suites (28 passed). Follow-up count 195 plus 57 SQLite. RLS ratchet passed with 278 baseline names and 28 computed declarations.
PostgreSQL owner bootstrap now requires five credential migrations. Fresh PostgreSQL credential, bootstrap and media checks passed 9 tests. OAuth refresh capacity and cleanup passed 4 tests after the fake connection learned to verify the owner grant. Membership deletion checks passed 7.
Additional checks passed: provider scoped repositories 66, provider override/organization repository tests 33, provider scope including catalog checks 5, restricted AuthNZ serving and policy drift 3, access registers and RLS CI suite 25. Bandit on all touched Python showed 82 non-assert findings before and after with no additions. Ruff 65 to 49 with no additions. Compilation succeeded. No full suite or deployment. Old configurations and legacy records need operator verification.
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
