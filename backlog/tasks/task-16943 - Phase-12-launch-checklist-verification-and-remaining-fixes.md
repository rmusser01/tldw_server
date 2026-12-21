---
id: TASK-16943
title: Phase 12 launch checklist verification and remaining fixes
status: In Progress
labels:
- security
- launch
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reconcile the 20 prelaunch controls with current code, test and fix confirmed issues and document operator checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Review all 20 controls and identify applicability
- [ ] #2 Fix and test remaining confirmed repository gaps
- [ ] #3 Publish production checklist and evidence
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no for applying existing controls. ADR-019 security middleware, ADR-056 rate limiting, ADR-064 and ADR-083 admin-assigned quotas apply. Plan: IMPLEMENTATION_PLAN_phase12_launch.md.
Plan IMPLEMENTATION_PLAN_phase12_launch.md. Review launch evidence, test expiry, fonts and direct startup, then document verified scope and operator checks.
Launch tests reproduced production reload and Google Fonts requests in bundled exports. Removed 11 remote imports in eight themes and gated reload. Slides and startup suites 116 passed. Baseline suite 431 passed, frontend 58 passed. Local restore with libpq 18.3 passed. Manual remote ID check highest 16941.
Status-only and stale cache tests failed before fixes. Apply UTC deadlines on normal, transactional and batch billing reads, keep undated local active grants, preserve usage caching only. Billing and MCP 357 passed with 13 Postgres cases being rerun via official fixtures, 12 transaction and budget integration checks passed. Differential Bandit and Ruff show no new non-assertion security or lint issues.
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
