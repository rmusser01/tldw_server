---
id: TASK-17814
title: Connect Claim Ledger owner APIs, live evidence and Jobs rechecks
status: Done
labels:
- backend
- jobs
dependencies:
- TASK-17813
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Phase 2B backend under TASK-16534 and ADR-359, following TASK-17813. Keep publication, worksheets and Studio controls separate.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Write failing owner API, evidence and real Jobs lifecycle tests before implementation.
- [x] #2 Guard endpoints and bind evidence to authorized current Media, native versions and source membership.
- [x] #3 Admit idempotent rechecks, stage exact attempts and install only completed current results. Verify recovery, cancellation and stale cases.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check. ADR required: no new ADR. Docs/ADR/359-workspace-claim-review-authority.md governs the private store and worker, alongside ADR-018, ADR-058, ADR-080 and ADR-094. Follow Docs/Design/research-workspace-claim-review.md.
Tests first. The initial API and worker cases failed on absent routes, worker registration and Jobs integration. Subsequent failures reproduced PDF association rejection, stale completion status, obsolete admission replay, capped verifier reports and locked owners. See tldw_Server_API/tests/Research_Workspace/test_claim_ledger_api.py.
Implemented six owner routes under /artifacts/{artifact_id}/ledger, selected Media checks, exact passage matching, private candidate staging, full and targeted rechecks and lost callback recovery on the existing output worker. See Docs/Design/research-workspace-claim-review.md for limits and setup.
Verification covered 117 distinct passing tests, including 102 Claims, workspace Jobs, SQLite and PostgreSQL store, property and Studio exchange cases and 15 new owner API and worker cases. Jobs used SQLite with real lease and completion receipts. The native library ran on SQLite and the repository PostgreSQL fixture. Media included a real SQLite trash case. No external model calls. Coverage 87% on six new production modules. Route map, compileall, formatting on new files, ADR links and whitespace passed. Ruff showed 11 baseline issues and no additions. Project-venv Bandit found zero application findings and six existing test findings with test assertions excluded. No blocked checks.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Connected the Phase 2B backend under ADR-359. Owner reviews and rechecks validate saved tables and authorized sources. Only a current, completed Jobs attempt may install findings. Studio controls, worksheet export and publication remain separate.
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
