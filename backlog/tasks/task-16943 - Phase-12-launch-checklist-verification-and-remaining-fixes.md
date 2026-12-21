---
id: TASK-16943
title: Phase 12 launch checklist verification and remaining fixes
status: Done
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
- [x] #1 Review all 20 controls and identify applicability
- [x] #2 Fix and test remaining confirmed repository gaps
- [x] #3 Publish production checklist and evidence
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no for applying existing controls. ADR-019 security middleware, ADR-056 rate limiting, ADR-064 and ADR-083 admin-assigned quotas apply. Plan: IMPLEMENTATION_PLAN_phase12_launch.md.
Plan IMPLEMENTATION_PLAN_phase12_launch.md. Review launch evidence, test expiry, fonts and direct startup, then document verified scope and operator checks.
Launch tests reproduced production reload and Google Fonts requests in bundled exports. Removed 11 remote imports in eight themes and gated reload. Slides and startup suites 116 passed. Baseline suite 431 passed, frontend 58 passed. Local restore with libpq 18.3 passed. Manual remote ID check highest 16941.
Status-only and stale cache tests failed before fixes. Apply UTC deadlines on normal, transactional and batch billing reads, keep undated local active grants, preserve usage caching only. Billing and MCP 357 passed with 13 Postgres cases being rerun via official fixtures, 12 transaction and budget integration checks passed. Differential Bandit and Ruff show no new non-assertion security or lint issues.
Commits 0cda373a776 and dbd01e40d97. 859 distinct backend cases verified in targeted runs including the 13 PostgreSQL reruns and two additional boundary tests. WebUI 58 and admin 33 passed. Clean committed backend export passed both CI ratchets. Working tree has one additional uncommitted token-protected media stream route flagged by route-auth. Its separate contract test passed and baseline remains untouched. No production modifications.
Docs/Operations/Phase_12_launch_checklist.md maps all 20 controls and records operator procedures, limitations and ADR assessment. Both Bun lockfiles clear. Python 3.12 macOS and Linux each report 10 unique unpatched advisory IDs in four packages. Two historical provider keys require operator revocation review. No provider access or live data changes. Differential Bandit and Ruff clean for new issues, existing diagnostics recorded. Plan completed and temporary file removed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Production reload and remote theme requests removed. Entitlement reads enforce recorded deadlines without stale cached grants. 859 backend and 91 frontend tests passed in scoped runs. Committed backend passes both ratchets. Production checks, dependency risks and the separate local media route warning are documented in Docs/Operations/Phase_12_launch_checklist.md.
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
