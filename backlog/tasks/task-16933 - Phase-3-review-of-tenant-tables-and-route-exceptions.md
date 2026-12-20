---
id: TASK-16933
title: Phase 3 review of tenant tables and route exceptions
status: Done
labels:
- security
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Review the Phase 2 baseline of 343 owner-bearing table names and 130 route entries. Fix confirmed gaps and document intentional and unresolved cases.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Account for every original table and route with source evidence and disposition
- [x] #2 Test and enforce confirmed ownership and access controls
- [x] #3 Verify baseline checks and record deploy steps and residual risks
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Apply Docs/ADR/018-resource-governance-endpoint-policy-and-route-map.md and existing owner-scoped database architecture. Related TASK-13950.134 and TASK-13950.65. Plan IMPLEMENTATION_PLAN_phase3_scope_review.md.
Linked the 343 names to DDL and the 130 original exceptions to mounted FastAPI handlers. Validate study data with the repository restricted PostgreSQL role. Separate intentional capabilities and unverified stores from proven enforcement.
Protected MCP catalog connection tests with the catalog authentication dependency. Setup writes require administrator credentials in production and explicit proxy trust for forwarded local bootstrap. Five regression checks failed before the changes. All 37 focused setup and MCP checks passed afterwards.
Installed and verified forced owner policies for 50 ChaCha baseline names plus flashcard_keywords. Restricted-role tests cover owner reads and writes, cross-user denial, workspace inheritance and drift repair. The workspace regression failed on the old policy set. The database guard fell to 293. Connection failures now discard their checkout. Five restricted-role tests, 82 connection and policy tests and 186 WebSocket checks passed. Updated two older migration test doubles for the owner repair flag.
All 18 PostgreSQL migration, workspace and runtime privilege checks passed after updating the probe mocks. Ruff and Bandit found no additional issues compared with 410fc93a8e3 (excluding expected pytest assertions). The route guard reports exactly 129 entries on the clean HTTP commit. The working tree also mounts a separate pre-existing GET media stream change.
Docs/Operations/Phase_3_access_review.md links the two CSV registers. Checked all 343 original table and 130 original route identities against their baseline checksums, source paths, and the current 293/129 sets. Confirmed the additional flashcard_keywords test denies either missing parent and an unbound owner. The register distinguishes dynamic policies, migration names, SQLite storage and open verification. Normal deployment and database grant validation remain operator work.
608 distinct focused tests passed across runs including 37 HTTP setup/catalog, 82 policy/connection, 186 WebSocket, 6 restricted-role, 18 migrations/runtime, 2 register and 277 compatibility checks. The latter initially had 274 passes and 3 subprocess import failures. Re-ran both router mounting tests with workspace packages on PYTHONPATH and the route baseline test against an isolated Phase 3 snapshot with those paths. Both guards pass there. Full working-tree route guard still flags a pre-existing media stream change. No deployment, live grants, or full-suite verification. No new Bandit or Ruff findings. Plan retired after verification.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Forced PostgreSQL isolation on 50 baseline names and a parent-owned join. Hardened pooled checkouts, setup writes and MCP catalog access. Documented all 473 entries, deployment steps and outstanding checks in Docs/Operations/Phase_3_access_review.md. No new exemptions. Remaining guard counts are 293 table names and 129 routes.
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
