---
id: TASK-16137
title: 'Remediate remaining PR #4397 Watchlists Qodo findings'
status: Done
labels:
- watchlists
- webui
- qodo
- bugfix
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address unresolved Qodo finding #10 (server-side pagination/filtering for Jobs active status, Alerts item_id, and Outputs delivery_status) and residual finding #9 (exact all-history source_error_runs count without LIMIT 500 truncation) on PR #4397 under ADR-141. ADR assessment: No new ADR required; governed by Docs/ADR/141-watchlists-cadence-ia-server-overview-and-ecosystem-boundaries.md.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Jobs, Alerts, and Outputs endpoints support server-side active, item_id, and delivery_status filtering before limit/offset with accurate server totals
- [x] #2 JobsTab, AlertsTab, and OutputsTab delegate filtering and pagination totals to the server instead of single-page client filtering
- [x] #3 Watchlists overview runs.source_error_runs computes an exact count across all scoped runs without LIMIT 500 truncation while preserving recent_source_error_runs
- [x] #4 Backend pytest, frontend tests, and Bandit security scan pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remediated PR #4397 Qodo finding #10 (server-side active, item_id, and delivery_status filtering + pagination totals across Jobs, Alerts, and Outputs) and residual finding #9 (exact all-history runs.source_error_runs count without LIMIT 500 truncation) under ADR-141. Verified: 40 backend pytest tests passed, 436 frontend Vitest tests + static typecheck guard passed, 0 TS errors in touched files, 0 new Bandit findings.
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
